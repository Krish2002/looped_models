#!/usr/bin/env python
"""Executable pre-training checks on the REAL converted checkpoint (one GPU). Writes a JSON report.

  1. parity: original Qwen vs converted@1 pass vs converted@3 passes (closed gates), hidden entering
     layer 28 (= input of layers[27]) and final logits, several prompts incl. a left-padded batch;
     noise floor from backend (sdpa vs eager) and dtype (bf16 vs fp32); training path (packed varlen)
     vs inference path (sdpa)
  2. structure: shared-parameter identity (call counts), tied embeddings, unique/optimizer param counts,
     everything trainable
  3. optimizer steps on a tiny real batch: finite loss, backbone updates, gate-output grads at init,
     reader/P grads exactly zero at init, reader learning once gates open
  4. KV cache with OPEN gates: cached next-token logits vs full-prefix recomputation over several steps
     (+ mutation test with aliased pass caches, + generate() cache on/off)
  5. save -> reload in a FRESH OFFLINE process via trust_remote_code: logits, tokenizer, loop config,
     tied weights, generate(), evaluation switches
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (QWEN_SRC, PackedData, is_loop_param, load_looped, make_micro_batch, param_groups,  # noqa: E402
                    write_export)

REPORT: dict = {}


def say(*a):
    print(*a, flush=True)


def err_stats(a, b, mask=None):
    a, b = a.double(), b.double()
    d = (a - b).abs()
    if mask is not None:
        d = d[mask]
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item()}


def agree(a, b, mask):
    return (a.argmax(-1)[mask] == b.argmax(-1)[mask]).float().mean().item()


def cast_backbone(model, dtype):
    """Inference precision: backbone in `dtype`, loop params stay FP32 (as when loading the export)."""
    for n, p in model.named_parameters():
        p.data = p.data.to(torch.promote_types(dtype, torch.float32)) if is_loop_param(n) else p.data.to(dtype)
    return model


def capture_l27(model):
    store = {}

    def hook(mod, args, kwargs):
        store["h"] = (args[0] if args else kwargs["hidden_states"]).detach().float().clone()
    h = model.model.layers[27].register_forward_pre_hook(hook, with_kwargs=True)
    return store, h


def prompts_batch(tok, problems, device):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in problems]
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


@torch.no_grad()
def run(model, ids, am, **kw):
    store, h = capture_l27(model)
    out = model(input_ids=ids, attention_mask=am, use_cache=False, **kw)
    h.remove()
    return out.logits.float(), store["h"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/looped_qwen2.5-3b_init")
    ap.add_argument("--data", default="data/processed/openthoughts_math_v1")
    ap.add_argument("--out", default="runs/verify")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--parts", default="12345")
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    if dev == "cpu":
        torch.cuda.empty_cache = lambda: None
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    from transformers import AutoTokenizer, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(QWEN_SRC)  # identical files are copied into every export
    val = PackedData(args.data, "val", 16384)
    vp = [json.loads(l) for l in open(f"{args.data}/val_problems.jsonl")][:3]
    problems = [vp[0]["problem"], "What is 17 * 23?", vp[1]["problem"] + " Explain briefly.",
                "Find all real x such that x^2 - 5x + 6 = 0."]
    ids, am = prompts_batch(tok, problems, dev)
    mask = am.bool()
    say("batch", tuple(ids.shape), "lengths", am.sum(1).tolist())

    # =========================================================================== 1. parity
    t0 = time.time()
    if "1" not in args.parts:
        pass
    else:
        parity_section(args, tok, val, ids, am, mask, dev)
    if "2" in args.parts:
        structure_section(args, ids, dev)
    m = optimizer_section(args, val, dev) if "3" in args.parts else None
    if m is None:
        m = load_looped(args.ckpt, dtype=torch.float32, device=dev, attn="sdpa").eval()
    open_gates_for_tests(m, dev)
    if "4" in args.parts:
        cache_section(args, m, tok, ids, am, mask, dev)
    if "5" in args.parts:
        reload_section(args, m, ids, am, dev)
    REPORT["ALL_PASS"] = all(v.get("PASS", False) for k, v in REPORT.items() if isinstance(v, dict))
    name = "verify_report.json" if args.parts == "12345" else f"verify_report_parts{args.parts}.json"
    json.dump(REPORT, open(os.path.join(args.out, name), "w"), indent=1)
    say("ALL_PASS", REPORT["ALL_PASS"], {k: v.get("PASS") for k, v in REPORT.items() if isinstance(v, dict)})


def parity_section(args, tok, val, ids, am, mask, dev):
    from transformers import Qwen2ForCausalLM
    t0 = time.time()
    q = Qwen2ForCausalLM.from_pretrained(QWEN_SRC, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    ref_logits, ref_h = run(q, ids, am)
    q.config._attn_implementation = "eager"
    eager_logits, eager_h = run(q, ids, am)
    q.config._attn_implementation = "sdpa"
    q = q.float()
    fp32_logits, fp32_h = run(q, ids, am)
    del q
    torch.cuda.empty_cache()
    m = load_looped(args.ckpt, dtype=torch.bfloat16, device=dev, attn="sdpa").eval()
    l1, h1 = run(m, ids, am, loop_num_passes=1)
    l3, h3 = run(m, ids, am, loop_num_passes=3)
    li, hi = run(m, ids, am, loop_num_passes=3, loop_force_identity_gates=True)
    par = {
        "noise_floor_backend(qwen sdpa vs eager, bf16)": {"logits": err_stats(ref_logits, eager_logits, mask),
                                                          "h_in_layer28": err_stats(ref_h, eager_h, mask),
                                                          "next_token_agreement": agree(ref_logits, eager_logits, mask)},
        "noise_floor_dtype(qwen bf16 vs fp32)": {"logits": err_stats(ref_logits, fp32_logits, mask),
                                                 "h_in_layer28": err_stats(ref_h, fp32_h, mask),
                                                 "next_token_agreement": agree(ref_logits, fp32_logits, mask)},
        "qwen_vs_looped_1pass": {"logits": err_stats(ref_logits, l1, mask), "h_in_layer28": err_stats(ref_h, h1, mask),
                                 "next_token_agreement": agree(ref_logits, l1, mask)},
        "qwen_vs_looped_3pass_init_gates": {"logits": err_stats(ref_logits, l3, mask),
                                            "h_in_layer28": err_stats(ref_h, h3, mask),
                                            "next_token_agreement": agree(ref_logits, l3, mask)},
        "qwen_vs_looped_3pass_identity_switch": {"logits": err_stats(ref_logits, li, mask),
                                                 "next_token_agreement": agree(ref_logits, li, mask)},
    }
    # training path (packed varlen flash attention) vs inference path (sdpa), same sequences, no padding
    sel = [int(i) for i in np.argsort(val.lengths)[:4]]  # 4 short real examples
    bins = [sel]
    mb = make_micro_batch(val, bins[0], dev)
    with torch.no_grad():
        for tag, kw in (("closed_gates", {}),):
            pk = m(input_ids=mb["input_ids"], position_ids=mb["position_ids"], cu_seqlens=mb["cu_seqlens"],
                   max_seqlen=mb["max_seqlen"], use_cache=False).logits.float()
            cu = mb["cu_seqlens"].tolist()
            errs, agr = [], []
            for j in range(len(sel)):
                seg = mb["input_ids"][:, cu[j]:cu[j + 1]]
                sd = m(input_ids=seg, use_cache=False).logits.float()
                errs.append(err_stats(pk[:, cu[j]:cu[j + 1]], sd))
                agr.append(agree(pk[:, cu[j]:cu[j + 1]], sd, torch.ones_like(seg, dtype=torch.bool)))
            par[f"packed_varlen_vs_sdpa_{tag}"] = {"max_abs": max(e["max_abs"] for e in errs),
                                                   "mean_abs": float(np.mean([e["mean_abs"] for e in errs])),
                                                   "next_token_agreement": float(np.mean(agr)),
                                                   "tokens": int(cu[-1])}
    tol = max(par["noise_floor_backend(qwen sdpa vs eager, bf16)"]["logits"]["max_abs"], 1e-6)
    par["tolerance_logits_max_abs (backend noise floor)"] = tol
    par["PASS"] = bool(par["qwen_vs_looped_1pass"]["logits"]["max_abs"] <= tol and
                       par["qwen_vs_looped_3pass_init_gates"]["logits"]["max_abs"] <= tol and
                       par["qwen_vs_looped_3pass_init_gates"]["h_in_layer28"]["max_abs"] <= max(
                           par["noise_floor_backend(qwen sdpa vs eager, bf16)"]["h_in_layer28"]["max_abs"], 1e-6))
    REPORT["1_parity"] = par
    say(json.dumps(par, indent=1))
    say(f"[1] parity done {time.time()-t0:.0f}s")



def structure_section(args, ids, dev):
    m = load_looped(args.ckpt, dtype=torch.bfloat16, device=dev, attn="sdpa").eval()
    calls = {}
    hooks = [l.register_forward_pre_hook(lambda mod, a, k, i=i: calls.__setitem__(i, calls.get(i, 0) + 1),
                                         with_kwargs=True) for i, l in enumerate(m.model.layers)]
    with torch.no_grad():
        m(input_ids=ids[:1, -8:], use_cache=False)
    for h in hooks:
        h.remove()
    n_apps = sum(calls.values())
    n_unique = sum(p.numel() for p in m.parameters())
    n_loop = sum(p.numel() for n, p in m.named_parameters() if is_loop_param(n))
    qwen_params = n_unique - n_loop
    groups = param_groups(m, 1e-5, 1e-4, 0.01)
    opt_ids = [id(p) for g in groups for p in g["params"]]
    struct = {
        "layer_applications": n_apps, "distinct_layers_called": len(calls),
        "calls_per_layer": {"prelude(0-8)": sorted({calls[i] for i in range(9)}),
                            "middle(9-26)": sorted({calls[i] for i in range(9, 27)}),
                            "final(27-35)": sorted({calls[i] for i in range(27, 36)})},
        "lm_head_is_embed_tokens": m.lm_head.weight is m.model.embed_tokens.weight,
        "lm_head_data_ptr_equal": m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr(),
        "unique_params_total": n_unique, "pretrained_params": qwen_params, "new_loop_params": n_loop,
        "optimizer_unique_tensors": len(set(opt_ids)), "optimizer_tensors_listed": len(opt_ids),
        "optimizer_params": sum(p.numel() for g in groups for p in g["params"]),
        "all_requires_grad": all(p.requires_grad for p in m.parameters()),
        "loop_param_dtypes": sorted({str(p.dtype) for n, p in m.named_parameters() if is_loop_param(n)}),
    }
    struct["PASS"] = bool(n_apps == 72 and len(calls) == 36 and struct["calls_per_layer"]["middle(9-26)"] == [3]
                          and struct["lm_head_is_embed_tokens"] and struct["optimizer_params"] == n_unique
                          and len(set(opt_ids)) == len(opt_ids) and struct["all_requires_grad"]
                          and qwen_params == 3_085_938_688)
    REPORT["2_structure"] = struct
    say(json.dumps(struct, indent=1))
    del m
    torch.cuda.empty_cache()



def optimizer_section(args, val, dev):
    t0 = time.time()
    m = load_looped(args.ckpt, dtype=torch.float32, device=dev, attn="sdpa").train()
    m.enable_loop_gradient_checkpointing(True)
    groups = param_groups(m, 1e-5, 3e-3, 0.01)  # large loop LR only for this test so gates open in a few steps
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    short = np.argsort(val.lengths)[:8]
    bins = [list(map(int, short[:4])), list(map(int, short[4:]))]
    init = {n: p.detach().clone() for n, p in m.named_parameters()}
    probe = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.12.mlp.up_proj.weight",
             "model.layers.30.self_attn.v_proj.bias", "model.norm.weight"]
    steps = []
    for s in range(args.steps):
        nsup = sum(int(val.n_sup[b].sum()) for b in bins)
        tot = 0.0
        for b in bins:
            mb = make_micro_batch(val, b, dev)
            with torch.autocast(dev, dtype=torch.bfloat16):
                out = m(input_ids=mb["input_ids"], position_ids=mb["position_ids"], target_ids=mb["target_ids"],
                        cu_seqlens=mb["cu_seqlens"], max_seqlen=mb["max_seqlen"], use_cache=False)
            (out.loss / nsup).backward()
            tot += out.loss.item()
        g = {}
        for n, p in m.named_parameters():
            if p.grad is None:
                continue
            key = ("reader" if n.endswith("reader") else "P" if n.endswith("down_proj.weight") and ".gate." in n
                   else "F" if n.endswith("keep_proj.weight") else "G" if n.endswith("gain_proj.weight") else "backbone")
            g[key] = g.get(key, 0.0) + p.grad.float().pow(2).sum().item()
        g = {k: v ** 0.5 for k, v in g.items()}
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        gain = np.mean([p.norm().item() for n, p in m.named_parameters() if n.endswith("gain_proj.weight")])
        steps.append({"step": s + 1, "loss": tot / nsup, "grad_norms": g, "mean_gain_W_norm": gain})
        say(json.dumps(steps[-1]))
    deltas = {n: (dict(m.named_parameters())[n].detach() - init[n]).abs().max().item() for n in probe}
    rd = max((p.detach() - init[n]).abs().max().item() for n, p in m.named_parameters() if n.endswith("reader"))
    opt_res = {
        "steps": steps, "backbone_max_abs_update": deltas, "reader_max_abs_update": rd,
        "PASS": bool(all(np.isfinite(s["loss"]) for s in steps)
                     and steps[0]["grad_norms"]["G"] > 0 and steps[0]["grad_norms"]["F"] > 0
                     and steps[0]["grad_norms"]["reader"] == 0.0 and steps[0]["grad_norms"]["P"] == 0.0
                     and steps[-1]["grad_norms"]["reader"] > 0 and steps[-1]["grad_norms"]["P"] > 0
                     and all(v > 0 for v in deltas.values()) and rd > 0),
    }
    REPORT["3_optimizer_steps"] = opt_res
    say(f"[3] optimizer steps PASS={opt_res['PASS']} {time.time()-t0:.0f}s")
    del opt
    m.zero_grad(set_to_none=True)
    return m.eval()


def open_gates_for_tests(m, dev):
    """Open the gates in a WELL-CONDITIONED way (keep ~ 1 +- 0.03, |gain| up to ~0.3, random readers).

    Large random keep weights (keep in [0.5, 1.5] per channel) distort Qwen2.5's massive-activation channels and
    make the network chaotic (fp32 rounding amplified ~1e4x), which hides bugs behind noise. Exactness is
    therefore asserted in FP64; FP32/BF16 numbers are reported against closed-gate noise floors.
    """
    gen = torch.Generator(device="cpu").manual_seed(7)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("keep_proj.weight"):
                p.add_(torch.randn(p.shape, generator=gen).to(dev) * 0.003)
            elif n.endswith("gain_proj.weight"):
                p.add_(torch.randn(p.shape, generator=gen).to(dev) * 0.03)
            elif n.endswith("reader"):
                p.add_(torch.randn(p.shape, generator=gen).to(dev) * 1.0)


def cache_section(args, m, tok, ids, am, mask, dev):
    def cache_test(model, dtype, n_steps=8, alias=False):
        model = cast_backbone(model, dtype)
        orig = model.model.cache_index
        if alias:
            model.model.cache_index = lambda i, p: i  # BUG on purpose: all passes share one cache
        res = []
        try:
            with torch.no_grad():
                cur, cam = ids.clone(), am.clone()
                out = model(input_ids=cur, attention_mask=cam, use_cache=True)
                cache, last = out.cache, out.logits[:, -1].double()  # keep fp64 precision in the comparison
                for t in range(n_steps):
                    full = model(input_ids=cur, attention_mask=cam, use_cache=False).logits[:, -1].double()
                    res.append({"t": t, **err_stats(last, full),
                                "argmax_agree": (last.argmax(-1) == full.argmax(-1)).float().mean().item()})
                    nxt = full.argmax(-1, keepdim=True)
                    cur = torch.cat([cur, nxt], 1)
                    cam = torch.cat([cam, torch.ones_like(nxt)], 1)
                    o = model(input_ids=nxt, attention_mask=cam, cache=cache, use_cache=True)
                    cache, last = o.cache, o.logits[:, -1].double()
                ncache = len(cache.layers)
        except Exception as e:  # an aliased cache may simply crash -> detected
            return {"error": repr(e)[:200]}
        finally:
            model.model.cache_index = orig
        return {"per_step": res, "max_abs": max(r["max_abs"] for r in res),
                "min_argmax_agree": min(r["argmax_agree"] for r in res), "cache_layers": ncache}

    with torch.no_grad():
        lo, _ = run(cast_backbone(m, torch.float64), ids, am)
        lid, _ = run(m, ids, am, loop_force_identity_gates=True)
        l1p, _ = run(m, ids, am, loop_num_passes=1)
    gates_effect = {"open_vs_identity_logits": err_stats(lo, lid, mask),
                    "identity_vs_1pass_logits": err_stats(lid, l1p, mask),
                    "open_vs_identity_next_token_agreement": agree(lo, lid, mask)}
    c64 = cache_test(m, torch.float64)
    c32 = cache_test(m, torch.float32)
    calias = cache_test(m, torch.float64, alias=True)
    c16 = cache_test(m, torch.bfloat16)
    # BF16 noise floor: the same cached-vs-recompute comparison on the closed-gate (== original Qwen) model
    ref = load_looped(args.ckpt, dtype=torch.bfloat16, device=dev, attn="sdpa").eval()
    c16_ref = cache_test(ref, torch.bfloat16)
    del ref
    # generate() with and without cache: greedy tokens must be identical in FP32
    gens = {}
    for dt in (torch.float32, torch.bfloat16):
        cast_backbone(m, dt)
        with torch.no_grad():
            g1 = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=24, do_sample=False, use_cache=True,
                            pad_token_id=tok.pad_token_id)
            g0 = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=24, do_sample=False, use_cache=False,
                            pad_token_id=tok.pad_token_id)
        gens[str(dt)] = {"identical": bool(torch.equal(g1, g0)), "token_agreement": (g1 == g0).double().mean().item()}
    cast_backbone(m, torch.float32)
    cache_res = {"gates_effect": gates_effect, "fp64": c64, "fp32": c32, "bf16": c16, "bf16_noise_floor_closed_gates": c16_ref,
                 "mutation_aliased_cache_fp32": calias, "generate_cache_vs_nocache_token_agreement": gens}
    alias_detected = "error" in calias or calias["max_abs"] > 1e-3
    cache_res["PASS"] = bool(gates_effect["open_vs_identity_logits"]["max_abs"] > 1.0
                             and gates_effect["identity_vs_1pass_logits"]["max_abs"] == 0.0
                             and c64["max_abs"] < 1e-6 and c64["min_argmax_agree"] == 1.0
                             and c64["cache_layers"] == 72 and alias_detected
                             and gens["torch.float32"]["identical"])
    cache_res["mutation_detected"] = bool(alias_detected)
    REPORT["4_kv_cache_open_gates"] = cache_res
    say(json.dumps({k: v for k, v in cache_res.items() if k not in ("fp32", "bf16")}, indent=1))
    say("fp64 cache", c64["max_abs"], "fp32 cache", c32["max_abs"], "bf16 cache", c16["max_abs"], c16["min_argmax_agree"],
        "bf16 closed-gate noise floor", c16_ref["max_abs"], c16_ref["min_argmax_agree"])


def reload_section(args, m, ids, am, dev):
    exp = os.path.join(args.out, "smoke_export")
    sd = {k: v for k, v in m.state_dict().items()}
    write_export(exp, sd, m.config, extra_meta={"kind": "smoke export with perturbed gates (verification only)"})
    m2 = load_looped(exp, dtype=torch.float32, device=dev)  # in-process reload through our package
    with torch.no_grad():
        ref_lg = m2(input_ids=ids, attention_mask=am, use_cache=False).logits.float().cpu()
    torch.save({"ids": ids.cpu(), "am": am.cpu(), "logits": ref_lg}, os.path.join(args.out, "smoke_ref.pt"))
    exported_equal = all(torch.equal(dict(m2.named_parameters())[n].detach().cpu(),
                                     (v.float() if is_loop_param(n) else v.to(torch.bfloat16).float()).cpu())
                         for n, v in sd.items() if n != "lm_head.weight")
    del m2
    torch.cuda.empty_cache()
    child = textwrap.dedent(f"""
        import json, torch, sys
        from transformers import AutoModelForCausalLM, AutoTokenizer
        d = {exp!r}
        tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
        m = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, dtype=torch.float32).to({dev!r}).eval()
        r = torch.load({os.path.join(args.out, 'smoke_ref.pt')!r})
        ids, am = r["ids"].to({dev!r}), r["am"].to({dev!r})
        with torch.no_grad():
            lg = m(input_ids=ids, attention_mask=am, use_cache=False).logits.float().cpu()
            li = m(input_ids=ids, attention_mask=am, use_cache=False, loop_force_identity_gates=True).logits.float().cpu()
            l1 = m(input_ids=ids, attention_mask=am, use_cache=False, loop_num_passes=1).logits.float().cpu()
            m.config.loop_force_identity_gates = True
            lic = m(input_ids=ids, attention_mask=am, use_cache=False).logits.float().cpu()
            m.config.loop_force_identity_gates = False
            g = m.generate(input_ids=ids[:1], attention_mask=am[:1], max_new_tokens=16, do_sample=False)
        msk = am.bool().cpu()
        res = dict(
            cls=type(m).__name__, module=type(m).__module__,
            logits_max_abs_vs_parent=(lg - r["logits"]).abs()[msk].max().item(),
            identity_equals_1pass=bool(torch.equal(li[msk], l1[msk])),
            identity_config_switch_equals_kwarg=bool(torch.equal(li, lic)),
            open_vs_identity_max_abs=(lg - li).abs()[msk].max().item(),
            loop_config=dict(passes=m.config.loop_num_passes, blocks=m.config.loop_blocks,
                             prelude_end=m.config.loop_prelude_end, rank=m.config.loop_gate_rank,
                             identity=m.config.loop_force_identity_gates),
            tied=m.lm_head.weight is m.model.embed_tokens.weight,
            tokenizer_ok=tok.convert_tokens_to_ids("<|im_end|>") == 151645 and tok.chat_template is not None,
            eos=m.generation_config.eos_token_id,
            generated=tok.decode(g[0, ids.shape[1]:]),
            loop_dtypes=sorted({{str(p.dtype) for n, p in m.named_parameters() if ".loop_" in n}}),
        )
        print("CHILD_RESULT", json.dumps(res))
    """)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               PYTHONPATH="")  # no access to our src/ package: must load via remote code
    p = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, env=env, cwd="/tmp")
    line = [l for l in p.stdout.splitlines() if l.startswith("CHILD_RESULT")]
    if not line:
        say(p.stdout[-3000:], p.stderr[-5000:])
        reload_res = {"error": p.stderr[-2000:], "PASS": False}
    else:
        reload_res = json.loads(line[0][len("CHILD_RESULT "):])
        reload_res["exported_tensors_equal_parent"] = exported_equal
        reload_res["PASS"] = bool(reload_res["logits_max_abs_vs_parent"] <= 1e-3 and reload_res["tied"]
                                  and reload_res["tokenizer_ok"] and reload_res["identity_equals_1pass"]
                                  and reload_res["identity_config_switch_equals_kwarg"]
                                  and reload_res["open_vs_identity_max_abs"] > 0 and exported_equal
                                  and reload_res["module"].startswith("transformers_modules"))
    REPORT["5_save_reload_fresh_process"] = reload_res
    say(json.dumps(reload_res, indent=1))



if __name__ == "__main__":
    main()
