"""Experiment: ensembling LMs that use different tokenizers, at the byte level.

Token-level ensembles need a shared vocabulary. With exact byte-level
probabilities any set of models can be mixed. For each sentence and each
model we compute ``log P_i(text starts with s[:k])`` at every character
boundary ``k`` (exact, from covers), hence per-character conditionals
``p_i(c_k | s[:k])``, and compare:

* each model alone;
* the Bayesian mixture ``Σ_i w_i P_i(text)`` (needs only whole-text scores);
* a fixed per-character linear mixture ``Π_k Σ_i λ_i p_i(c_k | s[:k])``;
* fixed share (Herbster & Warmuth): Bayesian weights that leak a fraction
  ``α`` toward uniform after each character, tracking which model is best
  locally.

The last two need per-position conditionals, which only an exact byte-level
view provides across tokenizers. Results are bits per UTF-8 byte of the raw
text; the end of text is not scored.

Usage:
    python experiments/byte_ensemble.py --lang en de --n 30 \
        --model gpt2=openai-community/gpt2,data/tokenizers/gpt2.json,50256 \
        --model smollm2=HuggingFaceTB/SmolLM2-135M,data/tokenizers/smollm2.json,0 \
        --out experiments/results/ensemble.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import bytewise
from bytewise.torch import ByteLM


def char_prefix_logprobs(lm: ByteLM, text: str) -> np.ndarray | None:
    """``log P(text starts with text[:k])`` for every char boundary k, or
    None if normalization does not commute with taking prefixes here."""
    tok = lm.tok
    full = tok.normalize(text)
    norms = [tok.normalize(text[:k]) for k in range(len(text) + 1)]
    if any(not full.startswith(n) for n in norms):
        return None
    lm.clear_cache()
    lm.prime(tok.encode_normalized(full))
    return np.array([lm.prefix_logprob(n.encode()) for n in norms])


def mixtures(L: np.ndarray, lam: np.ndarray, alpha: float) -> dict:
    """L[i, k]: log P_i(prefix of k chars). Returns total nats per method."""
    cond = np.diff(L, axis=1)  # [models, chars]
    m = L.shape[0]
    out = {f"model{i}": float(-L[i, -1]) for i in range(m)}
    out["bayes"] = float(-(np.logaddexp.reduce(L[:, -1] + np.log(1.0 / m))))
    out["linear"] = float(-np.sum(np.logaddexp.reduce(cond + np.log(lam)[:, None], axis=0)))
    # Fixed share.
    logw = np.full(m, -math.log(m))
    total = 0.0
    for k in range(cond.shape[1]):
        step = np.logaddexp.reduce(logw + cond[:, k])
        total -= step
        logw = logw + cond[:, k] - step  # posterior
        logw = np.logaddexp(math.log(1 - alpha) + logw, math.log(alpha / m))
    out["fixed_share"] = float(total)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=hf_id,tokenizer.json,bos")
    ap.add_argument("--lang", nargs="+", default=["en"])
    ap.add_argument("--ud", default="/home/user/tokcache/ud")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--threads", type=int, default=None, help="torch threads; use 1 when running several jobs at once"
    )
    ap.add_argument("--max-chars", type=int, default=160)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    lms, names = [], []
    for spec in args.model:
        name, rest = spec.split("=", 1)
        hf, tokpath, bos = rest.split(",")
        tok = bytewise.Tokenizer.from_file(tokpath)
        model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32).eval()
        lms.append(ByteLM(model, tok, prompt=[int(bos)]))
        names.append(name)
    m = len(lms)
    lam = np.full(m, 1.0 / m)

    rows = []
    for lang in args.lang:
        rng = random.Random(args.seed)
        lines = [l.strip() for l in Path(args.ud, f"{lang}.txt").read_text().splitlines() if l.strip()]
        rng.shuffle(lines)
        done = 0
        for s in lines:
            if done == args.n:
                break
            if len(s) > args.max_chars or not all(lm.tok.is_plain(s) for lm in lms):
                continue
            t0 = time.time()
            Ls = [char_prefix_logprobs(lm, s) for lm in lms]
            if any(L is None for L in Ls):
                continue
            L = np.stack(Ls)
            res = mixtures(L, lam, args.alpha)
            row = {"lang": lang, "text": s, "bytes": len(s.encode()), "seconds": time.time() - t0, "L": L.tolist()}
            row.update({k.replace("model", "") if k.startswith("model") else k: v for k, v in res.items()})
            rows.append(row)
            done += 1
            print(lang, done, f"{row['seconds']:.1f}s", file=sys.stderr, flush=True)

    def bpb(rs, key):
        return sum(r[key] for r in rs) / sum(r["bytes"] for r in rs) / math.log(2)

    summary = {"models": names, "alpha": args.alpha, "langs": {}}
    for lang in args.lang:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        d = {names[i]: bpb(rs, str(i)) for i in range(m)}
        d.update({k: bpb(rs, k) for k in ["bayes", "linear", "fixed_share"]})
        d["n"] = len(rs)
        summary["langs"][lang] = d
    print(json.dumps(summary, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            f.write(json.dumps(summary) + "\n")
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
