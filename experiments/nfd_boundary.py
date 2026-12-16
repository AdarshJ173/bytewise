"""Next-character prediction across the NFC normalization boundary.

Text often arrives decomposed (NFD): macOS file names, some input methods,
copy-paste from PDFs. A Qwen2.5 tokenizer normalizes to NFC, so a raw
prompt that ends in a base letter or a Hangul leading jamo can still be
recomposed by what follows. ``normalize(prompt)`` is then not a prefix of
``normalize(prompt + next_char)``, and the "naive" conditional

    log P(N(s + c)) - log P(N(s))

compares two events that are not nested. The value can even be positive,
i.e. a "probability" above one. The exact conditional uses
``ByteLM.prompt_logprob``, which sums over every normalized prefix the raw
prompt allows.

For each UD sentence (decomposed with NFD) this scores up to ``--cuts``
affected character positions (where the naive prefix is wrong) and as many
unaffected ones.

    python experiments/nfd_boundary.py --lang ko fr --n 10 --out results/qwen25_nfd.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import bytewise
from bytewise.torch import ByteLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--tokenizer", default="data/tokenizers/qwen25.json")
    ap.add_argument("--bos", type=int, default=151643)
    ap.add_argument("--lang", nargs="+", default=["ko", "fr", "el", "tr", "de"])
    ap.add_argument("--ud", default="/home/user/tokcache/ud")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--cuts", type=int, default=3)
    ap.add_argument("--max-chars", type=int, default=120)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = bytewise.Tokenizer.from_file(args.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    lm = ByteLM(model, tok, prompt=[args.bos])

    out = open(args.out, "a")
    for lang in args.lang:
        rng = random.Random(args.seed)
        lines = [l.strip() for l in Path(args.ud, f"{lang}.txt").read_text().splitlines() if l.strip()]
        rng.shuffle(lines)
        done = 0
        for line in lines:
            if done == args.n:
                break
            if len(line) > args.max_chars or not tok.is_plain(line):
                continue
            s = unicodedata.normalize("NFD", line)
            full = tok.normalize(s)
            affected = [k for k in range(1, len(s)) if not full.startswith(tok.normalize(s[:k]))]
            others = [k for k in range(1, len(s)) if k not in set(affected)]
            if not affected:
                continue
            picks = [(k, True) for k in rng.sample(affected, min(args.cuts, len(affected)))]
            picks += [(k, False) for k in rng.sample(others, min(len(picks), len(others)))]
            lm.clear_cache()
            for k, aff in picks:
                t0 = time.time()
                prompt, nxt = s[:k], s[: k + 1]
                lp0, ex0 = lm.prompt_logprob(prompt)
                lp1, ex1 = lm.prompt_logprob(nxt)
                naive = lm.prefix_logprob(tok.normalize(nxt)) - lm.prefix_logprob(tok.normalize(prompt))
                row = {
                    "lang": lang,
                    "affected": aff,
                    "char": f"U+{ord(s[k]):04X}",
                    "category": unicodedata.category(s[k]),
                    "alternatives": len(tok.prompt_prefixes(prompt)[0]),
                    "exact": ex0 and ex1,
                    "exact_bits": -(lp1 - lp0) / math.log(2),
                    "naive_bits": -naive / math.log(2),
                    "seconds": time.time() - t0,
                }
                out.write(json.dumps(row) + "\n")
                out.flush()
            done += 1
            print(lang, done, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
