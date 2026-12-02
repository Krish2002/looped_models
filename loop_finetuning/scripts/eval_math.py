#!/usr/bin/env python
"""Benchmark a looped-Qwen checkpoint (AIME 2024/2025/2026, MATH-500, GSM8K, held-out val) with HF generate.

Runs the REAL looped forward (trust_remote_code model code shipped in the checkpoint) with a per-(layer, pass)
KV cache. Data-parallel: one process per GPU (torchrun --nproc_per_node 4). Resumable: finished generations
are appended to <out>/<bench>/gen_rank*.jsonl and skipped on re-runs. Scoring is done by rank 0.

Evaluation switches (same trained weights):
  --passes N          number of loop passes (default: checkpoint config, 3)
  --identity_gates    force keep=1, gain=0 at every read site (cross-pass communication disabled)

Examples
  torchrun --nproc_per_node 4 scripts/eval_math.py --ckpt runs/main/export/best --bench aime24 aime25 math500 gsm8k
  torchrun --nproc_per_node 4 scripts/eval_math.py --ckpt ... --bench aime25 --identity_gates --tag nocomm
  python scripts/eval_math.py --score_only --out <dir>          # re-score existing generations
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
BENCH_DIR = os.path.join(EXP, "data/processed/openthoughts_math_v1/benchmarks")
VAL_FILE = os.path.join(EXP, "data/processed/openthoughts_math_v1/val_problems.jsonl")
sys.path.insert(0, os.path.join(EXP, "env/eval-overlay"))  # math-verify (pure python)

PROMPTS = {
    # training format: the raw problem as the only user turn (default Qwen system prompt from the template)
    "raw": "{problem}",
    "boxed": "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
}


# ----------------------------------------------------------------------------------- answers
def last_boxed(text: str) -> str | None:
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def final_part(text: str) -> tuple[str, bool]:
    """Text after </think> (the final solution). Returns (text, think_closed)."""
    if "</think>" in text:
        return text.split("</think>")[-1], True
    return text, False


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def to_number(s: str | None):
    if s is None:
        return None
    s = s.replace("\\$", "").replace("\\!", "").replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s).replace("^\\circ", "").replace("^{\\circ}", "").strip()
    s = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s).rstrip(".")
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    if m:
        return float(s)
    m = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", s) or re.fullmatch(r"-?\\frac\{(-?\d+)\}\{(\d+)\}", s)
    if m:
        return float(m.group(1)) / float(m.group(2)) * (-1 if s.startswith("-\\frac") else 1)
    return None


def extract(text: str, bench: str) -> dict:
    fin, closed = final_part(text)
    box = last_boxed(fin) or (last_boxed(text) if not closed else None)
    pred = box
    if pred is None and bench in ("gsm8k", "aime24", "aime25", "aime26"):
        nums = _NUM.findall(fin)
        pred = nums[-1] if nums else None
    return {"pred": pred, "boxed": box is not None, "think_closed": closed}


def is_correct(pred: str | None, gold: str, bench: str) -> bool:
    if pred is None:
        return False
    if bench.startswith("aime"):
        v = to_number(pred)
        return v is not None and float(v).is_integer() and int(v) == int(gold)
    if bench == "gsm8k":
        v, g = to_number(pred), to_number(gold)
        if v is None:  # e.g. \text{18 dollars}: fall back to the last number inside the prediction
            nums = _NUM.findall(pred)
            v = to_number(nums[-1]) if nums else None
        return v is not None and g is not None and abs(v - g) < 1e-6
    try:  # math500 / val: symbolic equivalence
        from math_verify import parse, verify
        return bool(verify(parse(f"${gold}$"), parse(f"\\boxed{{{pred}}}")))
    except Exception:
        norm = lambda s: re.sub(r"\s+|\\left|\\right|\\!|\\,|\$", "", s).replace("\\dfrac", "\\frac")  # noqa: E731
        return norm(pred) == norm(gold)


# --------------------------------------------------------------------------------------- data
def load_bench(name: str, limit: int | None):
    if name == "val":
        rows = [json.loads(l) for l in open(VAL_FILE)]
        items = [{"id": r["id"], "problem": r["problem"], "answer": last_boxed(r["reference_solution"])} for r in rows]
        items = [x for x in items if x["answer"]]
    else:
        items = [json.loads(l) for l in open(os.path.join(BENCH_DIR, f"{name}.jsonl"))]
    return items[:limit] if limit else items


# ------------------------------------------------------------------------------------- scoring
def score(out_dir: str, benches: list[str], n_samples: int):
    metrics = {}
    for b in benches:
        rows = []
        for f in glob.glob(os.path.join(out_dir, b, "gen_rank*.jsonl")):
            rows += [json.loads(l) for l in open(f)]
        if not rows:
            continue
        by_id = {}
        for r in rows:
            ex = extract(r["completion"], b)
            r.update(ex, correct=is_correct(ex["pred"], str(r["answer"]), b))
            by_id.setdefault(r["id"], []).append(r)
        with open(os.path.join(out_dir, b, "scored.jsonl"), "w") as f:
            for r in sorted(rows, key=lambda r: (r["id"], r["sample"])):
                f.write(json.dumps({k: r[k] for k in ("id", "sample", "answer", "pred", "correct", "boxed",
                                                       "think_closed", "n_gen_tokens")}) + "\n")
        acc = [sum(x["correct"] for x in v) / len(v) for v in by_id.values()]
        metrics[b] = {"problems": len(by_id), "samples": len(rows),
                      "mean_accuracy(avg@k)": sum(acc) / len(acc),
                      "pass@k": sum(any(x["correct"] for x in v) for v in by_id.values()) / len(by_id),
                      "boxed_rate": sum(r["boxed"] for r in rows) / len(rows),
                      "think_closed_rate": sum(r["think_closed"] for r in rows) / len(rows),
                      "mean_gen_tokens": sum(r["n_gen_tokens"] for r in rows) / len(rows),
                      "truncated_rate": sum(r.get("hit_max_tokens", False) for r in rows) / len(rows)}
    json.dump(metrics, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
    print(json.dumps(metrics, indent=1))
    return metrics


# ----------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=False)
    ap.add_argument("--bench", nargs="+", default=["aime24", "aime25", "aime26", "math500", "gsm8k"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--identity_gates", action="store_true")
    ap.add_argument("--n_samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=24576)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prompt", default="raw", choices=list(PROMPTS))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--score_only", action="store_true")
    args = ap.parse_args()
    if args.out is None:
        passes = args.passes if args.passes is not None else "cfg"
        args.out = os.path.join(args.ckpt, "..", "..", "eval",
                                f"{os.path.basename(os.path.realpath(args.ckpt))}_p{passes}"
                                f"{'_identity' if args.identity_gates else ''}_t{args.temperature}_n{args.n_samples}"
                                f"_max{args.max_new_tokens}_{args.prompt}{args.tag}")
    args.out = os.path.abspath(args.out)
    if args.score_only:
        score(args.out, args.bench, args.n_samples)
        return

    import torch
    import torch.distributed as dist
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    tok = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.ckpt, trust_remote_code=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    if args.passes is not None:
        model.config.loop_num_passes = args.passes
    model.config.loop_force_identity_gates = bool(args.identity_gates)
    assert type(model).__name__ == "LoopedQwen2ForCausalLM", type(model)
    run_cfg = dict(vars(args), model_class=f"{type(model).__module__}.{type(model).__name__}",
                   loop_num_passes=model.config.loop_num_passes,
                   loop_force_identity_gates=model.config.loop_force_identity_gates,
                   checkpoint_realpath=os.path.realpath(args.ckpt), world=world)
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        json.dump(run_cfg, open(os.path.join(args.out, "eval_config.json"), "w"), indent=1)
        print(json.dumps(run_cfg), flush=True)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    for b in args.bench:
        items = load_bench(b, args.limit)
        work = [(it, s) for it in items for s in range(args.n_samples)]
        mine = work[rank::world]
        bdir = os.path.join(args.out, b)
        os.makedirs(bdir, exist_ok=True)
        fpath = os.path.join(bdir, f"gen_rank{rank}.jsonl")
        done = set()
        if os.path.exists(fpath):
            done = {(r["id"], r["sample"]) for r in map(json.loads, open(fpath))}
        mine = [(it, s) for it, s in mine if (it["id"], s) not in done]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPTS[args.prompt].format(problem=it["problem"])}],
                                           tokenize=False, add_generation_prompt=True) for it, _ in mine]
        order = sorted(range(len(mine)), key=lambda i: -len(prompts[i]))
        f = open(fpath, "a")
        pbar = tqdm(total=len(order), desc=f"{b} r{rank}", position=rank, dynamic_ncols=True)
        for k in range(0, len(order), args.batch_size):
            idx = order[k:k + args.batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            torch.manual_seed(args.seed + 7919 * k + rank)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                     do_sample=args.temperature > 0, temperature=args.temperature if args.temperature > 0 else None,
                                     top_p=args.top_p if args.temperature > 0 else None, top_k=0,
                                     eos_token_id=eos, pad_token_id=tok.pad_token_id, use_cache=True)
            new = gen[:, enc["input_ids"].shape[1]:]
            for j, i in enumerate(idx):
                it, s = mine[i]
                ids = new[j].tolist()
                n = next((p for p, t in enumerate(ids) if t in eos), len(ids))
                text = tok.decode(ids[:n], skip_special_tokens=False)
                f.write(json.dumps({"id": it["id"], "sample": s, "answer": it["answer"], "completion": text,
                                    "n_gen_tokens": n, "hit_max_tokens": n >= args.max_new_tokens,
                                    "batch_time_s": time.time() - t0}) + "\n")
            f.flush()
            pbar.update(len(idx))
        pbar.close()
        f.close()
    if distributed:
        dist.barrier()
    if rank == 0:
        score(args.out, args.bench, args.n_samples)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
