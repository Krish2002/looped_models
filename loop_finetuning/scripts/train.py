#!/usr/bin/env python
"""Full SFT of the looped Qwen2.5-3B (FSDP2, BF16 compute, FP32 master weights / loop params).

Launch (one node, 4 GPUs):  torchrun --nproc_per_node 4 scripts/train.py --config configs/main_looped.json
Resume is automatic: the latest COMPLETE checkpoint in <out>/checkpoints is loaded and the deterministic
step plan continues from the next step (no example is repeated or skipped).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import signal
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict, get_state_dict,
                                                     set_state_dict)
from torch.distributed.tensor import DTensor
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PackedData, apply_fsdp, build_plan, ffd_bins, is_loop_param, load_looped,  # noqa: E402
                    make_micro_batch, param_groups, plan_hash, write_export)

DEFAULTS = dict(
    model="checkpoints/looped_qwen2.5-3b_init", data="data/processed/openthoughts_math_v1", out="runs/debug",
    max_seq_len=16384, micro_tokens=32768, grad_accum=5, epochs=3, lr=2e-5, loop_lr=2e-4, min_lr_ratio=0.1,
    warmup_frac=0.03, weight_decay=0.01, beta1=0.9, beta2=0.95, adam_eps=1e-8, clip=1.0, seed=42,
    num_passes=3, grad_ckpt=True, compute_dtype="bfloat16", save_every=100, keep_last=2, eval_every=100,
    val_subset=384, max_steps=-1, log_every=1, profile=False, export_epochs=True, loss_chunk=4096,
    time_limit_min=-1.0, stop_after_steps=-1,
)

STOP = {"flag": False}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def mem_gb(kind="alloc"):
    if DEV != "cuda":
        return 0.0
    return (torch.cuda.max_memory_allocated() if kind == "alloc" else torch.cuda.max_memory_reserved()) / 2**30


def _on_signal(signum, frame):
    STOP["flag"] = True


def log0(*a):
    if dist.get_rank() == 0:
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}]", *a, flush=True)


def lr_lambda_factory(total, warmup, min_ratio):
    def f(step):  # step = number of completed optimizer steps
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


# ------------------------------------------------------------------------------------- grad utils
@torch.no_grad()
def finalize_grads(model, loop_params, clip):
    """All-reduce replicated loop-param grads (AVG, like FSDP), global grad norm, clip. Returns norm."""
    world = dist.get_world_size()
    lg = [p.grad for p in loop_params if p.grad is not None]
    if lg:
        flat = torch.cat([g.reshape(-1) for g in lg])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat /= world
        o = 0
        for g in lg:
            g.copy_(flat[o:o + g.numel()].view_as(g))
            o += g.numel()
    dev = next(model.parameters()).device
    sq_sharded = torch.zeros((), device=dev, dtype=torch.float32)
    sq_rep = torch.zeros((), device=dev, dtype=torch.float32)
    seen = set()
    for p in model.parameters():
        if p.grad is None or id(p) in seen:
            continue
        seen.add(id(p))
        g = p.grad
        if isinstance(g, DTensor):
            sq_sharded += g.to_local().float().pow(2).sum()
        else:
            sq_rep += g.float().pow(2).sum()
    dist.all_reduce(sq_sharded, op=dist.ReduceOp.SUM)
    norm = torch.sqrt(sq_sharded + sq_rep)
    if clip > 0:
        coef = torch.clamp(clip / (norm + 1e-6), max=1.0)
        for p in model.parameters():
            if p.grad is not None:
                if isinstance(p.grad, DTensor):
                    p.grad.to_local().mul_(coef)
                else:
                    p.grad.mul_(coef)
    return norm.item()


def micro_forward(model, mb, scale, num_passes, identity=False, loss_chunk=4096):
    out = model(input_ids=mb["input_ids"], position_ids=mb["position_ids"], target_ids=mb["target_ids"],
                cu_seqlens=mb["cu_seqlens"], max_seqlen=mb["max_seqlen"], use_cache=False,
                loop_num_passes=num_passes, loop_force_identity_gates=identity, loss_chunk_size=loss_chunk)
    return out.loss, out.loss * scale


@torch.no_grad()
def evaluate(model, data, bins, num_passes, identity=False, desc="val"):
    """Token-mean CE over the given bins (split across ranks). Returns (loss, n_tokens)."""
    rank, world = dist.get_rank(), dist.get_world_size()
    was = model.training
    model.eval()
    # pad bin list so every rank runs the same number of forwards (FSDP collectives)
    my = bins[rank::world]
    n_iter = math.ceil(len(bins) / world)
    tot = torch.zeros(2, device=DEV, dtype=torch.float64)
    it = range(n_iter)
    if rank == 0:
        it = tqdm(it, desc=desc, leave=False, dynamic_ncols=True, mininterval=30)
    for k in it:
        b = my[k] if k < len(my) else my[0] if my else bins[0]
        mb = make_micro_batch(data, b, DEV)
        loss, _ = micro_forward(model, mb, 1.0, num_passes, identity)
        if k < len(my):
            tot[0] += loss.double()
            tot[1] += (mb["target_ids"] != -100).sum()
    dist.all_reduce(tot)
    model.train(was)
    return (tot[0] / tot[1]).item(), int(tot[1].item())


class GateStats:
    """Collect mean keep, |gain| and reader block-A weight per site kind during an eval pass."""

    def __init__(self, model):
        from looped_qwen.modeling_looped_qwen2 import LoopMessageGate, LoopReadSite
        self.mods = []
        for n, mod in model.named_modules():
            if isinstance(mod, (LoopMessageGate, LoopReadSite)):
                kind = n.split(".loop_")[1].split(".")[1]  # q / k / v / mlp
                self.mods.append((kind, mod))

    def __enter__(self):
        for _, mod in self.mods:
            mod.stats = {"keep": 0.0, "gain_abs": 0.0, "w_blockA": 0.0, "n": 0}
        return self

    def __exit__(self, *exc):
        agg = {}
        for kind, mod in self.mods:
            st = mod.stats
            mod.stats = None
            if st["n"] == 0:
                continue
            keys = ("keep", "gain_abs") if hasattr(mod, "keep_proj") else ("w_blockA",)
            for key in keys:
                agg.setdefault(f"gates/{key}_{kind}", []).append(st[key] / st["n"])
        t = torch.tensor([float(np.mean(v)) for v in agg.values()], device=DEV, dtype=torch.float64)
        if t.numel():
            dist.all_reduce(t)
            t /= dist.get_world_size()
        self.result = {k: float(x) for k, x in zip(agg.keys(), t.tolist())}
        return False


def loop_stats(model):
    """Cheap diagnostics: mean |F|,|G| weight norms and reader norms over middle layers."""
    s = {"gain_w": [], "keep_w": [], "reader": [], "down_w": []}
    for n, p in model.named_parameters():
        if not is_loop_param(n):
            continue
        v = p.detach().float().norm().item()
        if n.endswith("gain_proj.weight"):
            s["gain_w"].append(v)
        elif n.endswith("keep_proj.weight"):
            s["keep_w"].append(v)
        elif n.endswith("reader"):
            s["reader"].append(v)
        elif n.endswith("down_proj.weight"):
            s["down_w"].append(v)
    return {f"loop/{k}_norm_mean": float(np.mean(v)) for k, v in s.items() if v}


# ------------------------------------------------------------------------------------- checkpoints
def ckpt_dirs(out):
    d = os.path.join(out, "checkpoints")
    if not os.path.isdir(d):
        return []
    res = []
    for x in os.listdir(d):
        if x.startswith("step_") and os.path.exists(os.path.join(d, x, "COMPLETE")):
            res.append((int(x.split("_")[1]), os.path.join(d, x)))
    return sorted(res)


def save_checkpoint(out, step, model, optim, sched, meta, keep_last):
    rank = dist.get_rank()
    final = os.path.join(out, "checkpoints", f"step_{step:06d}")
    tmp = final + ".tmp"
    if rank == 0:
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp)
    dist.barrier()
    msd, osd = get_state_dict(model, optim)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=tmp)
    dist.barrier()
    if rank == 0:
        json.dump({**meta, "step": step, "sched": sched.state_dict(),
                   "rng_torch": torch.get_rng_state().tolist()[:8]}, open(f"{tmp}/meta.json", "w"), indent=1)
        if os.path.exists(final):
            shutil.rmtree(final)
        os.rename(tmp, final)
        open(os.path.join(final, "COMPLETE"), "w").write(datetime.datetime.now().isoformat())
        for s, d in ckpt_dirs(out)[:-keep_last]:
            if not os.path.exists(os.path.join(d, "KEEP")):
                shutil.rmtree(d, ignore_errors=True)
    dist.barrier()


def load_checkpoint(path, model, optim, sched):
    msd, osd = get_state_dict(model, optim)
    state = {"model": msd, "optim": osd}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(model, optim, model_state_dict=state["model"], optim_state_dict=state["optim"])
    meta = json.load(open(os.path.join(path, "meta.json")))
    sched.load_state_dict(meta["sched"])
    return meta


def export_hf(model, out_dir, meta):
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        write_export(out_dir, sd, model.config, extra_meta=meta)
    dist.barrier()


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    for k, v in DEFAULTS.items():
        t = (lambda s: s.lower() in ("1", "true", "yes")) if isinstance(v, bool) else type(v)
        ap.add_argument(f"--{k}", type=t, default=None)
    cli = ap.parse_args()
    cfg = dict(DEFAULTS)
    if cli.config:
        cfg.update(json.load(open(cli.config)))
    cfg.update({k: v for k, v in vars(cli).items() if v is not None and k != "config"})

    dist.init_process_group("nccl" if DEV == "cuda" else "gloo", timeout=datetime.timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    mesh = None
    if DEV == "cuda":
        torch.cuda.set_device(local)
    else:
        from torch.distributed.device_mesh import init_device_mesh
        mesh = init_device_mesh("cpu", (world,))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    t_start = time.time()
    out = cfg["out"]
    if rank == 0:
        os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
        json.dump(cfg, open(os.path.join(out, f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json"), "w"), indent=1)
    dist.barrier()

    # ---------------- data + deterministic plan
    train = PackedData(cfg["data"], "train", cfg["max_seq_len"])
    val = PackedData(cfg["data"], "val", cfg["max_seq_len"])
    if cfg["micro_tokens"] < cfg["max_seq_len"]:
        raise SystemExit("micro_tokens must be >= max_seq_len (complete examples only)")
    plan = build_plan(train.lengths, train.n_sup, cfg["micro_tokens"], world, cfg["grad_accum"], cfg["epochs"],
                      cfg["seed"])
    phash = plan_hash(plan)
    total_steps = len(plan) if cfg["max_steps"] < 0 else min(len(plan), cfg["max_steps"])
    warmup = max(1, int(round(cfg["warmup_frac"] * total_steps)))
    val_bins_all = ffd_bins(np.arange(len(val)), val.lengths, cfg["micro_tokens"])
    rs = np.random.default_rng(0)
    sub_idx = np.sort(rs.choice(len(val), size=min(cfg["val_subset"], len(val)), replace=False))
    val_bins_sub = ffd_bins(sub_idx, val.lengths, cfg["micro_tokens"])
    data_meta = {
        "train_examples": len(train), "train_excluded_over_max_len": train.n_excluded, "train_total": train.n_total,
        "val_examples": len(val), "val_excluded_over_max_len": val.n_excluded,
        "train_tokens_per_epoch": int(train.lengths.sum()), "train_supervised_tokens_per_epoch": int(train.n_sup.sum()),
        "steps_total": total_steps, "steps_per_epoch": [sum(1 for s in plan if s["epoch"] == e) for e in range(cfg["epochs"])],
        "warmup_steps": warmup, "plan_hash": phash,
        "mean_examples_per_step": float(np.mean([sum(len(b) for r in s["ranks"] for b in r) for s in plan])),
        "mean_tokens_per_step": float(np.mean([sum(int(train.lengths[b].sum()) for r in s["ranks"] for b in r) for s in plan])),
        "mean_supervised_tokens_per_step": float(np.mean([s["n_sup"] for s in plan])),
        "val_subset_examples": int(len(sub_idx)),
    }
    log0("data/plan:", json.dumps(data_meta))
    if rank == 0:
        json.dump(data_meta, open(os.path.join(out, "data_plan_meta.json"), "w"), indent=1)
        if not os.path.exists(os.path.join(out, "plan_example_ids.jsonl")):
            with open(os.path.join(out, "plan_example_ids.jsonl"), "w") as f:
                for si, s in enumerate(plan[:total_steps]):
                    f.write(json.dumps({"step": si + 1, "epoch": s["epoch"],
                                        "ids": [[[train.ids[i] for i in b] for b in r] for r in s["ranks"]]}) + "\n")

    # ---------------- model
    cdt = {"bfloat16": torch.bfloat16, "float32": torch.float32}[cfg["compute_dtype"]]
    model = load_looped(cfg["model"], dtype=torch.float32, device=DEV, attn="sdpa")
    model.config.loop_num_passes = cfg["num_passes"]
    model.enable_loop_gradient_checkpointing(cfg["grad_ckpt"])
    model.config.use_cache = False
    n_params = sum(p.numel() for p in model.parameters())
    n_loop = sum(p.numel() for n, p in model.named_parameters() if is_loop_param(n))
    model, loop_params = apply_fsdp(model, compute_dtype=cdt, mesh=mesh)
    assert model.lm_head.weight is model.model.embed_tokens.weight, "tied embedding lost after sharding"
    model.train()
    groups = param_groups(model, cfg["lr"], cfg["loop_lr"], cfg["weight_decay"])
    n_opt = sum(p.numel() for g in groups for p in g["params"])
    assert n_opt == n_params, (n_opt, n_params)
    optim = torch.optim.AdamW(groups, betas=(cfg["beta1"], cfg["beta2"]), eps=cfg["adam_eps"], foreach=True)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda_factory(total_steps, warmup, cfg["min_lr_ratio"]))
    log0(f"params: total {n_params:,} (loop {n_loop:,}); optimizer {n_opt:,}; world {world}; "
         f"groups {[(g['name'], len(g['params'])) for g in groups]}")

    # ---------------- resume
    step = 0
    best_val = float("inf")
    ck = ckpt_dirs(out)
    if ck:
        meta = load_checkpoint(ck[-1][1], model, optim, sched)
        if meta["plan_hash"] != phash:
            raise SystemExit(f"plan hash mismatch on resume: {meta['plan_hash']} vs {phash}")
        step = meta["step"]
        best_val = meta.get("best_val", best_val)
        torch.manual_seed(cfg["seed"] + step)
        log0(f"resumed from {ck[-1][1]} at step {step}")

    metrics_f = open(os.path.join(out, "metrics.jsonl"), "a") if rank == 0 else None

    def write_metrics(d):
        if metrics_f:
            metrics_f.write(json.dumps(d) + "\n")
            metrics_f.flush()

    pbar = tqdm(total=total_steps, initial=step, desc="train", dynamic_ncols=True, mininterval=30) if rank == 0 else None
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stopped_early = False
    tok_hist = []
    while step < total_steps:
        st = plan[step]
        my_bins = st["ranks"][rank]
        t0 = time.time()
        scale = world / st["n_sup"]  # => sum over ranks/micro-batches of CE / N_sup(global step)
        loss_sum = torch.zeros((), device=DEV, dtype=torch.float64)
        n_tok = 0
        for mbin in my_bins:
            mb = make_micro_batch(train, mbin, DEV)
            raw, scaled = micro_forward(model, mb, scale, cfg["num_passes"], loss_chunk=cfg["loss_chunk"])
            scaled.backward()
            loss_sum += raw.detach().double()
            n_tok += mb["input_ids"].shape[1]
        gnorm = finalize_grads(model, loop_params, cfg["clip"])
        lrs = [g["lr"] for g in optim.param_groups]
        optim.step()
        sched.step()
        optim.zero_grad(set_to_none=True)
        step += 1
        stats = torch.tensor([loss_sum.item(), n_tok], device=DEV, dtype=torch.float64)
        dist.all_reduce(stats)
        dt = time.time() - t0
        loss = stats[0].item() / st["n_sup"]
        if not math.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        tok_hist.append((stats[1].item(), st["n_sup"], dt))
        rec = {"step": step, "epoch": st["epoch"], "loss": loss, "grad_norm": gnorm, "lr": lrs[0], "loop_lr": lrs[2],
               "step_time_s": dt, "tokens": int(stats[1].item()), "supervised_tokens": st["n_sup"],
               "tok_per_s": stats[1].item() / dt, "sup_tok_per_s": st["n_sup"] / dt,
               "peak_mem_gb": mem_gb(), "peak_reserved_gb": mem_gb("reserved")}
        if step % 10 == 0 or step <= 3:
            rec.update(loop_stats(model))
        write_metrics(rec)
        if pbar:
            pbar.set_postfix(loss=f"{loss:.4f}", gn=f"{gnorm:.2f}", tps=f"{rec['tok_per_s']:.0f}",
                             mem=f"{rec['peak_mem_gb']:.1f}G")
            pbar.update(1)
        if rank == 0 and (step <= 5 or step % 25 == 0):
            print(json.dumps(rec), flush=True)

        end_of_epoch = step == total_steps or plan[step]["epoch"] != st["epoch"]
        do_eval = (cfg["eval_every"] > 0 and step % cfg["eval_every"] == 0) or end_of_epoch
        if do_eval and not cfg["profile"]:
            bins = val_bins_all if end_of_epoch else val_bins_sub
            tag = "val_full" if end_of_epoch else "val_sub"
            v, nt = evaluate(model, val, bins, cfg["num_passes"], desc=tag)
            vrec = {"step": step, "epoch": st["epoch"], f"{tag}_loss": v, f"{tag}_tokens": nt}
            # identity gates == 1 pass exactly (every pass restarts from the prelude output), so one
            # comparison measures the whole benefit of cross-pass communication
            vi, _ = evaluate(model, val, val_bins_sub, cfg["num_passes"], identity=True, desc="val_identity")
            if end_of_epoch:
                vs = evaluate(model, val, val_bins_sub, cfg["num_passes"], desc="val_sub")[0]
            else:
                vs = v
            with GateStats(model) as gs:  # gate openness on a few validation bins
                evaluate(model, val, val_bins_sub[: 2 * world], cfg["num_passes"], desc="gate_stats")
            vrec.update({"val_sub_loss": vs, "val_sub_identity_gates_loss": vi,
                         "loop_benefit_nats(identity-normal)": vi - vs, **gs.result})
            write_metrics(vrec)
            log0("eval:", json.dumps(vrec))
            if end_of_epoch:
                is_best = v < best_val
                best_val = min(best_val, v)
                if cfg["export_epochs"]:
                    meta = {"step": step, "epoch": st["epoch"] + 1, "val_full_loss": v, "config": cfg,
                            "data": data_meta, "selection": "best val_full_loss over epoch ends (no benchmark data)"}
                    ed = os.path.join(out, "export", f"epoch{st['epoch'] + 1}_step{step}")
                    export_hf(model, ed, meta)
                    if rank == 0:
                        if is_best:
                            lnk = os.path.join(out, "export", "best")
                            if os.path.islink(lnk):
                                os.remove(lnk)
                            os.symlink(os.path.basename(ed), lnk)
                        log0(f"exported {ed} (best={is_best})")

        need_save = (not cfg["profile"]) and (step % cfg["save_every"] == 0 or step == total_steps or end_of_epoch)
        elapsed_min = (time.time() - t_start) / 60
        stop_now = STOP["flag"] or (cfg["time_limit_min"] > 0 and elapsed_min > cfg["time_limit_min"]) or \
            (cfg["stop_after_steps"] > 0 and step >= cfg["stop_after_steps"])
        flag = torch.tensor([1.0 if stop_now else 0.0], device=DEV)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        stop_now = flag.item() > 0
        if (need_save or stop_now) and not cfg["profile"]:
            save_checkpoint(out, step, model, optim, sched, {"plan_hash": phash, "best_val": best_val,
                                                             "total_steps": total_steps}, cfg["keep_last"])
            if end_of_epoch:  # keep epoch-boundary checkpoints
                if rank == 0:
                    open(os.path.join(out, "checkpoints", f"step_{step:06d}", "KEEP"), "w").write("epoch end")
            log0(f"checkpoint saved at step {step}")
        if stop_now and step < total_steps:
            log0(f"stopping early at step {step} (signal/time limit); resume will continue from here")
            stopped_early = True
            break

    if pbar:
        pbar.close()
    if tok_hist and rank == 0:
        h = np.array(tok_hist[min(3, len(tok_hist) - 1):] or tok_hist)
        summ = {"steps_run": len(tok_hist), "mean_tok_per_s": float(h[:, 0].sum() / h[:, 2].sum()),
                "mean_sup_tok_per_s": float(h[:, 1].sum() / h[:, 2].sum()), "mean_step_time_s": float(h[:, 2].mean()),
                "peak_mem_gb": mem_gb(), "peak_reserved_gb": mem_gb("reserved")}
        print("SUMMARY", json.dumps(summ), flush=True)
        json.dump(summ, open(os.path.join(out, f"throughput_{os.environ.get('SLURM_JOB_ID', 'local')}.json"), "w"))
    if not stopped_early and step >= total_steps and rank == 0 and not cfg["profile"]:
        open(os.path.join(out, "DONE"), "w").write(datetime.datetime.now().isoformat())
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
