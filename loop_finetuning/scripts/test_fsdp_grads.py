#!/usr/bin/env python
"""FSDP2 correctness test (torchrun, >= 2 GPUs).

Same global batch (real data, open gates), same global supervised-token normalisation:
  reference  = unsharded model on rank 0, all micro-batches sequentially, FP32
  candidate  = the exact training code path (apply_fsdp + micro_forward + finalize_grads), FP32 and BF16 compute
Checks per-tensor relative gradient error (FP32: must be ~1e-5) and BF16 cosine similarity. This validates
gradients through the 3x-reused middle layers under FSDP, tied embeddings, the replicated loop params'
all-reduce and the world-size / grad-accumulation loss normalisation.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PackedData, apply_fsdp, is_loop_param, load_looped, make_micro_batch  # noqa: E402
from train import finalize_grads, micro_forward  # noqa: E402


def open_gates(m, seed=7, mode="open"):
    """mode 'open': well-conditioned open gates (keep ~ 1 +- 0.03, |gain| <~ 0.3); 'closed': init (== Qwen)."""
    if mode == "closed":
        return
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("keep_proj.weight"):
                p.copy_((torch.randn(p.shape, generator=g) * 0.003).to(p.device))
            elif n.endswith("gain_proj.weight"):
                p.copy_((torch.randn(p.shape, generator=g) * 0.03).to(p.device))
            elif n.endswith("reader"):
                p.copy_(torch.randn(p.shape, generator=g).to(p.device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/looped_qwen2.5-3b_init")
    ap.add_argument("--data", default="data/processed/openthoughts_math_v1")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--out", default="runs/verify/fsdp_grad_test.json")
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--offset", type=int, default=200)
    ap.add_argument("--gates", default="open", choices=["open", "closed"])
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dist.init_process_group("nccl" if dev == "cuda" else "gloo", timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    mesh = None
    if dev == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        from torch.distributed.device_mesh import init_device_mesh
        mesh = init_device_mesh("cpu", (world,))
    torch.backends.cuda.matmul.allow_tf32 = False
    val = PackedData(args.data, "val", args.max_len)
    # real examples of moderate length; one bin per (rank, micro)
    order = np.argsort(val.lengths)
    off = min(args.offset, len(order) - 2 * world * args.accum)
    pick = order[off:off + 2 * world * args.accum]
    bins = [[int(pick[2 * k]), int(pick[2 * k + 1])] for k in range(world * args.accum)]
    plan_ranks = [bins[r::world] for r in range(world)]
    n_sup = int(sum(val.n_sup[b].sum() for b in bins))

    # ---------------- reference (rank 0, unsharded, fp32)
    ref = {}
    if rank == 0:
        m = load_looped(args.ckpt, dtype=torch.float32, device=dev)
        open_gates(m, mode=args.gates)
        m.train()
        m.enable_loop_gradient_checkpointing(True)
        for b in bins:
            mb = make_micro_batch(val, b, dev)
            raw, _ = micro_forward(m, mb, 1.0, 3)
            (raw / n_sup).backward()
        ref = {n: p.grad.detach().float().cpu() for n, p in m.named_parameters()}
        del m
    dist.barrier()

    results = {}
    for tag, cdt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        m = load_looped(args.ckpt, dtype=torch.float32, device=dev)
        open_gates(m, mode=args.gates)
        m.enable_loop_gradient_checkpointing(True)
        m, loop_params = apply_fsdp(m, compute_dtype=cdt, mesh=mesh)
        m.train()
        assert m.lm_head.weight is m.model.embed_tokens.weight
        scale = world / n_sup
        for b in plan_ranks[rank]:
            mb = make_micro_batch(val, b, dev)
            _, scaled = micro_forward(m, mb, scale, 3)
            scaled.backward()
        gnorm = finalize_grads(m, loop_params, clip=0.0)
        errs, coss = {}, {}
        for n, p in m.named_parameters():
            g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
            if rank == 0:
                g = g.detach().float().cpu()
                r = ref[n]
                errs[n] = ((g - r).norm() / (r.norm() + 1e-30)).item()
                coss[n] = ((g * r).sum().item(), g.pow(2).sum().item(), r.pow(2).sum().item(),
                           (g - r).pow(2).sum().item())
        if rank == 0:
            def grp(n):
                if is_loop_param(n):
                    return "loop"
                if "embed_tokens" in n:
                    return "embed(tied)"
                if ".layers." in n:
                    i = int(n.split(".layers.")[1].split(".")[0])
                    return "prelude" if i < 9 else "middle(shared x3)" if i < 27 else "final"
                return "other"
            agg = {}
            for n in errs:
                k = grp(n)
                agg.setdefault(k, {"max_rel_err_tensor": 0.0, "n": 0, "_d": 0.0, "_g": 0.0, "_r": 0.0, "_e": 0.0})
                agg[k]["max_rel_err_tensor"] = max(agg[k]["max_rel_err_tensor"], errs[n])
                agg[k]["n"] += 1
                for key, v in zip(("_d", "_g", "_r", "_e"), coss[n]):
                    agg[k][key] += v
            for k, a in agg.items():
                a["group_cos"] = a["_d"] / (a["_g"] ** 0.5 * a["_r"] ** 0.5 + 1e-30)
                a["group_rel_err"] = a["_e"] ** 0.5 / (a["_r"] ** 0.5 + 1e-30)
                a["group_ref_norm"] = a["_r"] ** 0.5
                for key in ("_d", "_g", "_r", "_e"):
                    a.pop(key)
            ref_norm = float(np.sqrt(sum(float(v.float().pow(2).sum()) for v in ref.values())))
            results[tag] = {"by_group": agg, "fsdp_grad_norm": gnorm, "ref_grad_norm": ref_norm,
                            "worst": sorted(errs.items(), key=lambda kv: -kv[1])[:3]}
            print(tag, json.dumps(results[tag], indent=1), flush=True)
        del m, loop_params
        dist.barrier()
    if rank == 0:
        ok32 = all(v["group_rel_err"] < 1e-4 for v in results["fp32"]["by_group"].values())
        ok16 = all(v["group_cos"] > 0.98 for v in results["bf16"]["by_group"].values())  # informative
        results["PASS_fp32_exactness"] = bool(ok32)
        results["bf16_cos_ok"] = bool(ok16)
        results["PASS"] = bool(ok32)  # correctness; bf16 agreement is a numerics diagnostic
        results["setup"] = {"world": world, "accum": args.accum, "examples": len(bins) * 2, "n_sup": n_sup,
                            "gates": args.gates}
        json.dump(results, open(args.out, "w"), indent=1)
        print("FSDP_GRAD_TEST PASS =", results["PASS"], flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
