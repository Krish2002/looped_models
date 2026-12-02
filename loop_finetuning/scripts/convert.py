#!/usr/bin/env python
"""Convert the local (read-only) Qwen2.5-3B-Instruct checkpoint into an initialised 3-pass looped checkpoint.

* checks the source config is the expected 36-layer Qwen2.5-3B
* loads every pretrained tensor unchanged (verified bit-exact against the source safetensors)
* initialises ONLY the new loop parameters: P ~ N(0, std) from a seeded generator, F = G = 0, u = 0
* writes a standalone HF checkpoint (custom code + tokenizer + generation config)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import QWEN_SRC, LoopedQwen2Config, LoopedQwen2ForCausalLM, is_loop_param, write_export  # noqa: E402

EXPECTED = dict(model_type="qwen2", num_hidden_layers=36, hidden_size=2048, intermediate_size=11008,
                num_attention_heads=16, num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=True,
                use_sliding_window=False, hidden_act="silu", rope_theta=1000000.0, rms_norm_eps=1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=QWEN_SRC)
    ap.add_argument("--out", default="checkpoints/looped_qwen2.5-3b_init")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gate_rank", type=int, default=64)
    ap.add_argument("--gate_init_std", type=float, default=0.02)
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()

    src_cfg = json.load(open(f"{args.src}/config.json"))
    bad = {k: (src_cfg.get(k), v) for k, v in EXPECTED.items() if src_cfg.get(k) != v}
    if bad:
        raise SystemExit(f"unexpected source config: {bad}")
    print("source config OK:", {k: src_cfg[k] for k in EXPECTED})

    from transformers import Qwen2Config
    qcfg = Qwen2Config.from_pretrained(args.src)  # handles legacy fields (rope_theta -> rope_parameters)
    cfg_kwargs = {k: v for k, v in qcfg.to_dict().items() if k not in (
        "architectures", "model_type", "transformers_version", "torch_dtype", "dtype", "auto_map")}
    cfg = LoopedQwen2Config(**cfg_kwargs, loop_prelude_end=9, loop_blocks=[[9, 18], [18, 27]],
                            loop_num_passes=args.passes, loop_gate_rank=args.gate_rank,
                            loop_gate_init_std=args.gate_init_std, loop_force_identity_gates=False)
    model, info = LoopedQwen2ForCausalLM.from_pretrained(args.src, config=cfg, dtype=torch.bfloat16,
                                                         output_loading_info=True)
    loop_names = sorted(n for n, _ in model.named_parameters() if is_loop_param(n))
    missing = sorted(info["missing_keys"])
    print(f"loading info: missing={len(missing)} unexpected={info['unexpected_keys']} mismatched={info['mismatched_keys']}")
    if set(missing) - set(loop_names) or info["unexpected_keys"] or info["mismatched_keys"]:
        raise SystemExit(f"unexpected load result; non-loop missing: {sorted(set(missing) - set(loop_names))[:10]}")

    # explicit, seeded initialisation of the NEW parameters only
    g = torch.Generator().manual_seed(args.seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if not is_loop_param(n):
                continue
            assert p.dtype == torch.float32, (n, p.dtype)
            if n.endswith("down_proj.weight") and ".gate." in n:
                p.copy_(torch.randn(p.shape, generator=g) * args.gate_init_std)
            else:  # keep_proj / gain_proj (F, G) and reader u
                p.zero_()

    # verify every pretrained tensor is bit-identical to the source
    sd = model.state_dict()
    n_checked = 0
    for f in sorted(glob.glob(f"{args.src}/*.safetensors")):
        with safe_open(f, "pt") as fh:
            for k in fh.keys():
                t = fh.get_tensor(k)
                if not torch.equal(sd[k], t):
                    raise SystemExit(f"tensor mismatch after load: {k}")
                n_checked += 1
    assert model.lm_head.weight is model.model.embed_tokens.weight
    n_loop = sum(p.numel() for n, p in model.named_parameters() if is_loop_param(n))
    n_all = sum(p.numel() for p in model.parameters())
    print(f"verified {n_checked} pretrained tensors bit-exact; loop params {len(loop_names)} tensors / {n_loop:,}; "
          f"total unique params {n_all:,}")
    write_export(args.out, sd, model.config, extra_meta={
        "kind": "initialised conversion (no training)", "source": args.src, "init_seed": args.seed,
        "gate_init_std": args.gate_init_std, "n_loop_params": n_loop, "n_params": n_all})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
