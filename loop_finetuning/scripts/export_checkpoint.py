#!/usr/bin/env python
"""Export a resumable DCP training checkpoint (runs/<run>/checkpoints/step_N) to a standalone HF checkpoint.

No GPU / process group needed:
  python scripts/export_checkpoint.py --ckpt runs/main_looped_3pass/checkpoints/step_000900 \
         --out runs/main_looped_3pass/export/step900
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.distributed.checkpoint as dcp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_looped, write_export  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None, help="checkpoint that defines the architecture (default: run config 'model')")
    args = ap.parse_args()
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.ckpt)))
    base = args.base
    cfgs = sorted(f for f in os.listdir(run_dir) if f.startswith("config_") and f.endswith(".json"))
    run_cfg = json.load(open(os.path.join(run_dir, cfgs[-1]))) if cfgs else {}
    if base is None:
        base = run_cfg["model"]
    model = load_looped(base, dtype=torch.float32, device="cpu")
    if "num_passes" in run_cfg:
        model.config.loop_num_passes = run_cfg["num_passes"]
    sd = model.state_dict()
    sd.pop("lm_head.weight", None)  # tied; restored from embed_tokens
    state = {"model": sd}
    dcp.load(state, checkpoint_id=args.ckpt, no_dist=True)
    model.load_state_dict(state["model"], strict=False)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    meta = json.load(open(os.path.join(args.ckpt, "meta.json")))
    write_export(args.out, model.state_dict(), model.config,
                 extra_meta={"source_checkpoint": os.path.abspath(args.ckpt), "step": meta["step"], "config": run_cfg})
    print("exported", args.out, "step", meta["step"])


if __name__ == "__main__":
    main()
