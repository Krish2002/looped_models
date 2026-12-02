#!/usr/bin/env python
"""Prepare OpenThoughts-114k (config "metadata", split "train", math domain) for looped-Qwen SFT.

Pipeline (all decisions are recorded in <out>/dataset_stats.json and audit files):
  1. load the pinned metadata parquet shards; keep domain == "math"
  2. drop malformed rows (missing/empty fields, chat special tokens or think tags inside the text)
  3. deduplicate by normalised problem text (first occurrence wins)
  4. screen against benchmark test questions (MATH-500, GSM8K test, AIME 2024/2025/2026):
     normalised exact matches + high-confidence near duplicates are removed (audit jsonl)
  5. split by problem, seed 42: 98% train / 2% validation
  6. format with the local Qwen chat template:
       user      = problem
       assistant = "<think>\n" + deepseek_reasoning + "\n</think>\n\n" + deepseek_solution + <|im_end|>
     supervise assistant content + <|im_end|>; mask system/user/assistant header with -100
  7. tokenize; record token lengths after chat formatting (no truncation here: the training loader
     keeps only complete examples that fit the selected context budget, and reports exclusions)
Outputs (numpy): {train,val}_tokens.npy (int32 flat), {train,val}_index.npy ([n,3] int64: offset, length,
prompt_len), {train,val}_ids.json, benchmark jsonl files, dataset_stats.json, audits.
"""
from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
FORBIDDEN = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", THINK_OPEN, THINK_CLOSE,
             "<|begin_of_thought|>", "<|end_of_thought|>", "<|begin_of_solution|>", "<|end_of_solution|>"]


# ----------------------------------------------------------------------------------- normalisation
_LATEX_SPACING = re.compile(r"\\(?:,|;|!|:|quad|qquad|\s)")
_WS = re.compile(r"\s+")


def normalize_problem(s: str) -> str:
    """Formatting-insensitive key that PRESERVES signs, digits, operators and exponents."""
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ").replace("$", " ")
    s = _LATEX_SPACING.sub(" ", s)
    s = s.replace("{", " { ").replace("}", " } ")
    s = _WS.sub(" ", s).strip()
    # drop spaces next to non-alphanumerics, keep a separator between two alphanumeric tokens (2 3 != 23)
    s = re.sub(r"\s*([^\w\s])\s*", r"\1", s)
    s = s.rstrip(".?!:;, ")
    return s


def shingles(s: str, n: int = 5) -> set:
    toks = re.findall(r"[a-z]+|\d+|[^\sa-z\d]", s)
    return {" ".join(toks[i:i + n]) for i in range(max(1, len(toks) - n + 1))}


# ------------------------------------------------------------------------------------- benchmarks
def load_benchmarks(root: str, project_root: str) -> dict:
    b = {}
    m5 = [json.loads(l) for l in open(f"{root}/MATH-500/test.jsonl")]
    b["math500"] = [dict(id=r["unique_id"], problem=r["problem"], answer=r["answer"], subject=r["subject"],
                         level=r["level"]) for r in m5]
    g = pd.read_parquet(f"{root}/gsm8k/main/test-00000-of-00001.parquet")
    b["gsm8k"] = [dict(id=f"gsm8k-test-{i}", problem=r.question, answer=r.answer.split("####")[-1].strip().replace(",", ""),
                       solution=r.answer) for i, r in enumerate(g.itertuples())]
    a24 = pd.read_parquet(f"{project_root}/data/aime24/aime24.parquet")
    b["aime24"] = [dict(id=f"aime24-{r.id}", problem=r.problem, answer=str(r.answer), url=r.url) for r in a24.itertuples()]
    a25 = pd.read_parquet(f"{root}/aime_2025_matharena/data/train-00000-of-00001.parquet")
    b["aime25"] = [dict(id=f"aime25-{r.problem_idx}", problem=r.problem, answer=str(r.answer)) for r in a25.itertuples()]
    a25l = pd.read_parquet(f"{project_root}/data/aime25/aime25.parquet")  # project-local copy (same edition)
    b["aime25_local"] = [dict(id=f"aime25local-{r.problem_idx}", problem=r.problem, answer=str(r.answer)) for r in a25l.itertuples()]
    a26 = pd.read_parquet(f"{root}/aime_2026/data/train-00000-of-00001.parquet")
    b["aime26"] = [dict(id=f"aime26-{r.problem_idx}", problem=r.problem, answer=str(r.answer)) for r in a26.itertuples()]
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/OpenThoughts-114k")
    ap.add_argument("--revision", default="bd093c3994fd54d2390985b66988ddf282a55eb6")
    ap.add_argument("--bench_root", default="data/benchmarks")
    ap.add_argument("--project_root", default="/gpfs/work/p26037/p26037shrm/phd/looped_models")
    ap.add_argument("--tokenizer", default="/gpfs/work/p26037/p26037shrm/phd/looped_models/models/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default="data/processed/openthoughts_math_v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--near_dup_ratio", type=float, default=0.80)
    ap.add_argument("--near_dup_containment", type=float, default=0.80)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    stats: dict = {"dataset": "open-thoughts/OpenThoughts-114k", "config": "metadata", "split": "train",
                   "revision": args.revision, "seed": args.seed, "val_frac": args.val_frac}

    # ---------------- 1. load
    files = sorted(glob.glob(f"{args.raw}/metadata/train-*.parquet"))
    stats["files"] = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
    cols = ["problem", "domain", "source", "deepseek_reasoning", "deepseek_solution"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    df["row_id"] = np.arange(len(df))
    stats["n_rows_total"] = int(len(df))
    stats["domain_counts_all"] = {str(k): int(v) for k, v in df["domain"].value_counts(dropna=False).items()}
    df = df[df["domain"] == "math"].copy()
    stats["n_math"] = int(len(df))
    stats["math_source_counts"] = {str(k): int(v) for k, v in df["source"].value_counts(dropna=False).items()}
    print(f"[load] {stats['n_rows_total']} rows, {len(df)} math  ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- 2. malformed
    reasons = Counter()
    keep = []
    for r in df.itertuples():
        why = None
        for k in ("problem", "deepseek_reasoning", "deepseek_solution"):
            v = getattr(r, k)
            if not isinstance(v, str) or not v.strip():
                why = f"empty_{k}"
                break
        if why is None:
            for k in ("problem", "deepseek_reasoning", "deepseek_solution"):
                if any(t in getattr(r, k) for t in FORBIDDEN):
                    why = f"special_token_in_{k}"
                    break
        if why is None and "\ufffd" in r.problem:
            why = "replacement_char_in_problem"
        reasons[why or "ok"] += 1
        keep.append(why is None)
    df = df[np.array(keep)].copy()
    stats["malformed_removed"] = {k: v for k, v in reasons.items() if k != "ok"}
    print(f"[malformed] removed {sum(stats['malformed_removed'].values())}: {stats['malformed_removed']}", flush=True)

    # ---------------- 3. dedup
    df["norm"] = [normalize_problem(p) for p in df["problem"]]
    dup_mask = df.duplicated("norm", keep="first")
    dup_groups = df[df["norm"].isin(set(df.loc[dup_mask, "norm"]))].groupby("norm")["row_id"].apply(list)
    with open(f"{args.out}/audit_duplicates.jsonl", "w") as f:
        for norm, ids in dup_groups.items():
            f.write(json.dumps({"kept_row_id": int(ids[0]), "removed_row_ids": [int(i) for i in ids[1:]],
                                "normalized_problem": norm[:300]}) + "\n")
    stats["duplicates_removed"] = int(dup_mask.sum())
    df = df[~dup_mask].copy()
    print(f"[dedup] removed {stats['duplicates_removed']} -> {len(df)}", flush=True)

    # ---------------- 4. benchmark screening
    bench = load_benchmarks(args.bench_root, args.project_root)
    bdir = f"{args.out}/benchmarks"
    os.makedirs(bdir, exist_ok=True)
    for name, rows in bench.items():
        with open(f"{bdir}/{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    stats["benchmark_editions"] = {
        "math500": "HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be test (500)",
        "gsm8k": "openai/gsm8k@740312add88f781978c0658806c59bc2815b9866 main/test (1319)",
        "aime24": "AIME 2024 I+II, project data/aime24/aime24.parquet (30)",
        "aime25": "MathArena/aime_2025@c94da77eb22bbd6439e62a323bec18493a421302 (30) + project data/aime25 copy",
        "aime26": "MathArena/aime_2026@d61f486805306e6e6b5913504c07763a99e1b112 (30)",
        "counts": {k: len(v) for k, v in bench.items()},
    }
    norm_to_row = dict(zip(df["norm"], df["row_id"]))
    train_norms = df["norm"].tolist()
    train_rows = df["row_id"].tolist()
    # inverted index over 5-gram shingles for candidate generation
    inv = defaultdict(list)
    train_sh = []
    for j, s in enumerate(tqdm(train_norms, desc="shingles", mininterval=10)):
        sh = shingles(s)
        train_sh.append(sh)
        for g in sh:
            inv[g].append(j)
    exclude: dict[int, dict] = {}
    audit_rows = []
    for name, rows in bench.items():
        for r in tqdm(rows, desc=f"screen {name}", mininterval=10):
            bn = normalize_problem(r["problem"])
            if bn in norm_to_row:
                rid = int(norm_to_row[bn])
                exclude.setdefault(rid, {"row_id": rid, "matches": []})["matches"].append(
                    {"bench": name, "bench_id": r["id"], "kind": "exact", "ratio": 1.0, "containment": 1.0})
            bsh = shingles(bn)
            cnt = Counter()
            for g in bsh:
                for j in inv.get(g, ()):
                    cnt[j] += 1
            for j, c in cnt.items():
                cont = c / max(1, len(bsh))
                if cont < 0.3:
                    continue
                ratio = difflib.SequenceMatcher(None, bn, train_norms[j], autojunk=False).ratio()
                high = ratio >= args.near_dup_ratio or (cont >= args.near_dup_containment and len(bsh) >= 10)
                if ratio >= 0.6 or cont >= 0.6:
                    audit_rows.append({"bench": name, "bench_id": r["id"], "row_id": int(train_rows[j]),
                                       "ratio": round(ratio, 4), "containment": round(cont, 4),
                                       "removed": bool(high), "bench_problem": r["problem"][:400],
                                       "train_problem": df["problem"].iloc[j][:400]})
                if high:
                    rid = int(train_rows[j])
                    exclude.setdefault(rid, {"row_id": rid, "matches": []})["matches"].append(
                        {"bench": name, "bench_id": r["id"], "kind": "near", "ratio": round(ratio, 4),
                         "containment": round(cont, 4)})
    with open(f"{args.out}/audit_contamination_candidates.jsonl", "w") as f:
        for a in sorted(audit_rows, key=lambda a: -a["ratio"]):
            f.write(json.dumps(a) + "\n")
    with open(f"{args.out}/audit_contamination_removed.jsonl", "w") as f:
        for e in exclude.values():
            f.write(json.dumps(e) + "\n")
    by_bench = Counter()
    for e in exclude.values():
        for b in {m["bench"] for m in e["matches"]}:
            by_bench[b] += 1
    stats["contamination_removed"] = {"total_rows": len(exclude), "rows_by_benchmark": dict(by_bench),
                                      "exact": sum(any(m["kind"] == "exact" for m in e["matches"]) for e in exclude.values())}
    df = df[~df["row_id"].isin(set(exclude))].copy()
    print(f"[screen] removed {len(exclude)} rows {dict(by_bench)} -> {len(df)}", flush=True)

    # ---------------- 5. split by problem (problems are unique after dedup)
    df = df.sort_values("row_id").reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(df))
    n_val = int(round(args.val_frac * len(df)))
    is_val = np.zeros(len(df), bool)
    is_val[perm[:n_val]] = True
    df["split"] = np.where(is_val, "val", "train")
    stats["n_eligible"] = int(len(df))
    stats["split_counts"] = {"train": int((~is_val).sum()), "val": int(is_val.sum())}

    # ---------------- 6./7. format + tokenize
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
               for p in df["problem"]]
    answers = ["<think>\n" + r.strip() + "\n</think>\n\n" + s.strip()
               for r, s in zip(df["deepseek_reasoning"], df["deepseek_solution"])]
    # template consistency check on a sample: prompt + answer + <|im_end|> + "\n" == full chat template
    for i in range(0, len(df), max(1, len(df) // 50)):
        full = tok.apply_chat_template([{"role": "user", "content": df["problem"].iloc[i]},
                                        {"role": "assistant", "content": answers[i]}], tokenize=False)
        assert full == prompts[i] + answers[i] + "<|im_end|>\n", f"chat template mismatch at {i}"
    stats["format"] = {"system_prompt": "local Qwen2.5 template default (no explicit system message)",
                       "assistant": "<think>\\n{deepseek_reasoning}\\n</think>\\n\\n{deepseek_solution}<|im_end|>",
                       "supervised": "assistant content tokens + <|im_end|>",
                       "masked": "system, user, '<|im_start|>assistant\\n' header (labels -100)",
                       "trailing_newline_after_im_end": "dropped (nothing to predict after the terminator)"}
    texts = [p + a + "<|im_end|>" for p, a in zip(prompts, answers)]
    B = 2048
    full_ids, prompt_lens, bad = [], [], Counter()
    for s in tqdm(range(0, len(texts), B), desc="tokenize", mininterval=10):
        enc_full = tok(texts[s:s + B], add_special_tokens=False)["input_ids"]
        enc_prompt = tok(prompts[s:s + B], add_special_tokens=False)["input_ids"]
        for fi, pi in zip(enc_full, enc_prompt):
            ok = fi[:len(pi)] == pi and fi[-1] == im_end and fi[len(pi):].count(im_end) == 1
            if not ok:
                bad["boundary_or_terminator"] += 1
            full_ids.append(np.asarray(fi, dtype=np.int32) if ok else None)
            prompt_lens.append(len(pi))
    stats["tokenization_failures"] = dict(bad)
    df["ok"] = [x is not None for x in full_ids]
    lens = np.array([len(x) if x is not None else 0 for x in full_ids])
    plen = np.array(prompt_lens)
    df["n_tokens"], df["prompt_len"] = lens, plen
    df["n_supervised"] = lens - plen

    # think-tag sanity: exactly one reasoning trace / one solution / one terminator
    n_open = sum(a.count(THINK_OPEN) for a in answers)
    n_close = sum(a.count(THINK_CLOSE) for a in answers)
    assert n_open == n_close == len(answers), (n_open, n_close, len(answers))

    ok = df["ok"].to_numpy()
    L = lens[ok]
    pct = [50, 75, 90, 95, 98, 99, 99.5, 100]
    stats["token_length_percentiles_after_chat_format"] = {str(p): float(np.percentile(L, p)) for p in pct}
    stats["supervised_token_percentiles"] = {str(p): float(np.percentile(df["n_supervised"][ok], p)) for p in pct}
    stats["context_budget_retention"] = {}
    for budget in (4096, 8192, 12288, 16384, 24576, 32768):
        keep_b = L <= budget
        stats["context_budget_retention"][str(budget)] = {
            "examples_kept_frac": float(keep_b.mean()), "examples_kept": int(keep_b.sum()),
            "examples_excluded": int((~keep_b).sum()),
            "tokens_kept": int(L[keep_b].sum()),
            "supervised_tokens_kept": int(df["n_supervised"][ok][keep_b].sum())}
    print(json.dumps(stats["context_budget_retention"], indent=1), flush=True)

    # ---------------- save
    for split in ("train", "val"):
        sel = np.where(ok & (df["split"].to_numpy() == split))[0]
        lengths = lens[sel]
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
        flat = np.concatenate([full_ids[i] for i in sel]).astype(np.int32)
        np.save(f"{args.out}/{split}_tokens.npy", flat)
        np.save(f"{args.out}/{split}_index.npy", np.stack([offsets, lengths, plen[sel]], 1).astype(np.int64))
        ids = [f"ot114k-meta-row{int(r)}" for r in df["row_id"].iloc[sel]]
        json.dump(ids, open(f"{args.out}/{split}_ids.json", "w"))
        # keep problem / reference solution for held-out smoke evaluation
        if split == "val":
            with open(f"{args.out}/val_problems.jsonl", "w") as f:
                for i in sel:
                    f.write(json.dumps({"id": f"ot114k-meta-row{int(df['row_id'].iloc[i])}",
                                        "problem": df["problem"].iloc[i],
                                        "reference_solution": df["deepseek_solution"].iloc[i]}) + "\n")
        stats[f"{split}_saved"] = {"examples": int(len(sel)), "tokens": int(lengths.sum()),
                                   "supervised_tokens": int((lengths - plen[sel]).sum())}
    stats["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(stats, open(f"{args.out}/dataset_stats.json", "w"), indent=2)

    # ---------------- one decoded example with loss-mask boundaries
    i = int(np.where(ok & (df["split"].to_numpy() == "train"))[0][np.argmin(lens[ok & (df['split'].to_numpy() == 'train')])])
    ids_ = full_ids[i]
    p = plen[i]
    show = []
    show.append("=== MASKED (labels=-100) prompt tokens [0, %d) ===" % p)
    show.append(tok.decode(ids_[:p]))
    show.append("=== SUPERVISED tokens [%d, %d) (%d tokens) ===" % (p, len(ids_), len(ids_) - p))
    show.append(tok.decode(ids_[p:]))
    show.append("=== boundary tokens: last masked %r | first supervised %r | last supervised %r ===" % (
        tok.convert_ids_to_tokens(int(ids_[p - 1])), tok.convert_ids_to_tokens(int(ids_[p])),
        tok.convert_ids_to_tokens(int(ids_[-1]))))
    open(f"{args.out}/example_decoded.txt", "w").write("\n".join(show))
    print("\n".join(show)[:6000])
    print(json.dumps({k: stats[k] for k in ("n_math", "malformed_removed", "duplicates_removed",
                                            "contamination_removed", "split_counts", "train_saved", "val_saved")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
