"""Shared utilities: data plan / packing, model loading, FSDP2 wrapping, export."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(HERE)
SRC = os.path.join(EXP_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from looped_qwen import LoopedQwen2Config, LoopedQwen2ForCausalLM, register_auto  # noqa: E402

register_auto()
QWEN_SRC = "/gpfs/work/p26037/p26037shrm/phd/looped_models/models/Qwen2.5-3B-Instruct"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
CODE_FILES = ["configuration_looped_qwen2.py", "modeling_looped_qwen2.py"]
AUTO_MAP = {"AutoConfig": "configuration_looped_qwen2.LoopedQwen2Config",
            "AutoModelForCausalLM": "modeling_looped_qwen2.LoopedQwen2ForCausalLM"}


# =============================================================================================== data
class PackedData:
    """Flat token store from prepare_data.py; index rows = (offset, length, prompt_len)."""

    def __init__(self, data_dir: str, split: str, max_len: int):
        self.tokens = np.load(f"{data_dir}/{split}_tokens.npy", mmap_mode="r")
        idx = np.load(f"{data_dir}/{split}_index.npy")
        self.ids_all = json.load(open(f"{data_dir}/{split}_ids.json"))
        keep = idx[:, 1] <= max_len
        self.n_total = len(idx)
        self.n_excluded = int((~keep).sum())
        self.sel = np.where(keep)[0]
        self.index = idx[keep]
        self.lengths = self.index[:, 1].astype(np.int64)
        self.n_sup = (self.index[:, 1] - self.index[:, 2]).astype(np.int64)
        self.ids = [self.ids_all[i] for i in self.sel]

    def __len__(self):
        return len(self.index)

    def example(self, i: int):
        off, ln, pl = self.index[i]
        return np.asarray(self.tokens[off:off + ln], dtype=np.int64), int(pl)


def ffd_bins(idx: np.ndarray, lengths: np.ndarray, cap: int, window: int = 4096) -> list[list[int]]:
    """First-fit-decreasing packing inside windows of the (shuffled) order."""
    bins: list[list[int]] = []
    for w in range(0, len(idx), window):
        chunk = idx[w:w + window]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        rem: list[int] = []
        wb: list[list[int]] = []
        for i in chunk:
            L = int(lengths[i])
            for b in range(len(wb)):
                if rem[b] >= L:
                    wb[b].append(int(i))
                    rem[b] -= L
                    break
            else:
                wb.append([int(i)])
                rem.append(cap - L)
        bins.extend(wb)
    return bins


def build_plan(lengths: np.ndarray, n_sup: np.ndarray, micro_tokens: int, world: int, accum: int, epochs: int,
               seed: int) -> list[dict]:
    """Deterministic list of optimizer steps. step = {"epoch", "ranks": [[bin, ...] per rank], "n_sup"}.

    Every example appears exactly once per epoch. All ranks run the same number of micro-batches per step
    (required by FSDP collectives); a final partial step has fewer micro-batches but stays rank-balanced.
    """
    n = len(lengths)
    per_step = world * accum
    plan = []
    for ep in range(epochs):
        rng = np.random.default_rng(seed + 1000 * ep)
        order = rng.permutation(n)
        bins = ffd_bins(order, lengths, micro_tokens)
        perm = rng.permutation(len(bins))
        bins = [bins[i] for i in perm]
        for s in range(0, len(bins), per_step):
            group = bins[s:s + per_step]
            while len(group) % world != 0:  # split the bin with most examples to make it divisible
                j = max(range(len(group)), key=lambda k: len(group[k]))
                if len(group[j]) < 2:
                    break
                b = group.pop(j)
                group += [b[: len(b) // 2], b[len(b) // 2:]]
            while len(group) % world != 0:  # still unbalanced: pad with DUMMY micro-batches (no supervised
                group.append([])           # tokens, zero gradient) so every rank runs the same collectives
            tok = [int(lengths[b].sum()) for b in group]
            order_g = np.argsort(-np.asarray(tok), kind="stable")
            ranks = [[] for _ in range(world)]
            for k, gi in enumerate(order_g):  # snake deal: balanced tokens per rank and per micro index
                r = k % world if (k // world) % 2 == 0 else world - 1 - (k % world)
                ranks[r].append(group[gi])
            plan.append({"epoch": ep, "ranks": ranks, "n_sup": int(sum(int(n_sup[b].sum()) for b in group))})
    return plan


def plan_hash(plan) -> str:
    h = hashlib.sha256()
    for st in plan:
        h.update(json.dumps(st["ranks"]).encode())
    return h.hexdigest()[:16]


DUMMY_LEN = 16
PAD_ID = 151643


def make_micro_batch(data: PackedData, bin_: list[int], device):
    if not bin_:  # dummy micro-batch: keeps FSDP collectives aligned across ranks, contributes nothing
        L = DUMMY_LEN
        return {"input_ids": torch.full((1, L), PAD_ID, dtype=torch.long, device=device),
                "position_ids": torch.arange(L, device=device)[None],
                "target_ids": torch.full((1, L), -100, dtype=torch.long, device=device),
                "cu_seqlens": torch.tensor([0, L], dtype=torch.int32, device=device), "max_seqlen": L}
    toks, pos, tgt, cu = [], [], [], [0]
    for i in bin_:
        x, p = data.example(i)
        L = len(x)
        t = np.full(L, -100, dtype=np.int64)
        t[p - 1:L - 1] = x[p:L]  # next-token targets for assistant tokens incl. <|im_end|>
        toks.append(x)
        tgt.append(t)
        pos.append(np.arange(L, dtype=np.int64))
        cu.append(cu[-1] + L)
    ids = torch.from_numpy(np.concatenate(toks))[None]
    return {
        "input_ids": ids.to(device, non_blocking=True),
        "position_ids": torch.from_numpy(np.concatenate(pos))[None].to(device, non_blocking=True),
        "target_ids": torch.from_numpy(np.concatenate(tgt))[None].to(device, non_blocking=True),
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
        "max_seqlen": int(max(np.diff(cu))),
    }


# ============================================================================================== model
def load_looped(path: str, dtype=torch.float32, device="cpu", attn="sdpa") -> LoopedQwen2ForCausalLM:
    m = LoopedQwen2ForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation=attn)
    for n, p in m.named_parameters():
        if ".loop_" in n and p.dtype != torch.float32:
            p.data = p.data.float()
    return m.to(device)


def is_loop_param(name: str) -> bool:
    return ".loop_attn." in name or ".loop_mlp." in name


def param_groups(model, lr, loop_lr, wd):
    seen, decay, no_decay, loop = set(), [], [], []
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if not p.requires_grad:
            raise RuntimeError(f"{n} is frozen; this is FULL fine-tuning")
        if is_loop_param(n):
            loop.append(p)
        elif p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay, "lr": lr, "weight_decay": wd, "name": "backbone_decay"},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0, "name": "backbone_no_decay"},
        {"params": loop, "lr": loop_lr, "weight_decay": 0.0, "name": "loop"},
    ]


def apply_fsdp(model, compute_dtype=torch.bfloat16, mesh=None):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    mp = MixedPrecisionPolicy(param_dtype=compute_dtype, reduce_dtype=torch.float32, cast_forward_inputs=False)
    # ORDER MATTERS: the replicated loop grads are flattened and all-reduced as one buffer, so the list must
    # be in the same (name) order on every rank -- never order by id()/address.
    named_loop = [(n, p) for n, p in model.named_parameters() if is_loop_param(n)]
    loop = {p for _, p in named_loop}
    for layer in model.model.layers:
        ign = {p for p in layer.parameters() if p in loop}
        fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=True, ignored_params=ign or None)
    fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=False, ignored_params=loop)
    after = [(n, p) for n, p in model.named_parameters() if is_loop_param(n)]
    assert [n for n, _ in after] == [n for n, _ in named_loop] and all(a is b for (_, a), (_, b) in zip(after, named_loop))
    _assert_same_across_ranks([f"{n}:{tuple(p.shape)}" for n, p in after])
    return model, [p for _, p in after]


def _assert_same_across_ranks(items: list[str]):
    import torch.distributed as dist
    if not dist.is_initialized():
        return
    h = hashlib.sha256("|".join(items).encode()).hexdigest()
    allh = [None] * dist.get_world_size()
    dist.all_gather_object(allh, h)
    if len(set(allh)) != 1:
        raise RuntimeError(f"replicated-parameter order differs across ranks: {allh}")


# ============================================================================================= export
def write_export(out_dir: str, state: dict, config: LoopedQwen2Config, extra_meta: dict | None = None,
                 tokenizer_src: str = QWEN_SRC):
    """Standalone HF checkpoint: bf16 backbone + fp32 loop params, tokenizer, custom code, gen config."""
    from safetensors.torch import save_file
    tmp = out_dir.rstrip("/") + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    sd = {}
    for k, v in state.items():
        if k == "lm_head.weight" and config.tie_word_embeddings:
            continue  # tied to model.embed_tokens.weight
        v = v.detach().cpu()
        sd[k] = v.float().contiguous() if is_loop_param(k) else v.to(torch.bfloat16).contiguous()
    save_file(sd, f"{tmp}/model.safetensors", metadata={"format": "pt"})
    cfg = config.to_dict()
    cfg["architectures"] = ["LoopedQwen2ForCausalLM"]
    cfg["auto_map"] = AUTO_MAP
    cfg["dtype"] = "bfloat16"
    cfg.pop("torch_dtype", None)
    cfg["use_cache"] = True
    json.dump(cfg, open(f"{tmp}/config.json", "w"), indent=2)
    gen = {"bos_token_id": 151643, "pad_token_id": 151643, "eos_token_id": [151645, 151643],
           "do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 0, "repetition_penalty": 1.0,
           "max_new_tokens": 16384}
    json.dump(gen, open(f"{tmp}/generation_config.json", "w"), indent=2)
    for f in TOKENIZER_FILES:
        shutil.copy(os.path.join(tokenizer_src, f), tmp)
    for f in CODE_FILES:
        shutil.copy(os.path.join(SRC, "looped_qwen", f), tmp)
    if extra_meta:
        json.dump(extra_meta, open(f"{tmp}/training_meta.json", "w"), indent=2)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.rename(tmp, out_dir)
