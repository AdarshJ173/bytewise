"""Experiment: next-byte prediction at arbitrary prompt boundaries.

For sentences cut at random character boundaries, compare the probability
the model gives the true next byte under

* naive conditioning: tokenize the prompt, run the model, and sum the
  next-token probabilities by first byte (what an application gets when it
  tokenizes a prompt that ends mid-word);
* exact conditioning: the byte-level model from bytewise covers.

Usage:
    python experiments/pbp_next_byte.py --model openai-community/gpt2 \
        --tokenizer data/tokenizers/gpt2.json --bos 50256 --lang en --n 100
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


def first_byte_table(tok: bytewise.Tokenizer) -> np.ndarray:
    fb = np.full(tok.vocab_size, -1, dtype=np.int64)
    for t in range(tok.vocab_size):
        b = tok.token_bytes(t)
        if b:
            fb[t] = b[0]
    return fb


def naive_next_byte(model, ids, fb, n_vocab) -> np.ndarray:
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0, -1].float()
    p = torch.softmax(logits, -1).numpy()[:n_vocab]
    out = np.zeros(256)
    mask = fb >= 0
    np.add.at(out, fb[mask], p[mask])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bos", type=int, required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--ud", default="/home/user/tokcache/ud")
    ap.add_argument("--n", type=int, default=50, help="sentences")
    ap.add_argument("--cuts", type=int, default=3, help="cuts per sentence")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tok = bytewise.Tokenizer.from_file(args.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    n_vocab = min(tok.vocab_size, model.config.vocab_size)
    fb = first_byte_table(tok)[:n_vocab]
    blm = ByteLM(model, tok, prompt=[args.bos], batch_size=8)

    lines = [l.strip() for l in Path(args.ud, f"{args.lang}.txt").read_text().splitlines() if l.strip()]
    rng.shuffle(lines)
    rows = []
    t0 = time.time()
    for s in lines[: args.n]:
        if not tok.is_plain(s):
            continue
        norm = tok.normalize(s)
        nb = norm.encode()
        ids = tok.encode_normalized(norm)
        # Byte offsets of token boundaries in the true encoding.
        bounds, acc = set(), 0
        for t in ids:
            acc += len(tok.token_bytes(t))
            bounds.add(acc)
        cuts = [i for i in range(1, len(nb)) if (nb[i] & 0xC0) != 0x80]
        for cut in rng.sample(cuts, min(args.cuts, len(cuts))):
            prefix = nb[:cut]
            true_b = nb[cut]
            naive = naive_next_byte(model, [args.bos] + tok.encode_normalized(prefix.decode()), fb, n_vocab)
            exact = np.exp(blm.next_byte_logprobs(prefix)[:256])
            rows.append(
                {
                    "lang": args.lang,
                    "cut": cut,
                    "at_token_boundary": cut in bounds,
                    "byte": true_b,
                    "naive_p": float(naive[true_b]),
                    "exact_p": float(exact[true_b]),
                    "naive_top": int(naive.argmax()) == true_b,
                    "exact_top": int(exact.argmax()) == true_b,
                    "exact_mass": float(exact.sum()),
                }
            )
        blm.clear_cache()
    dt = time.time() - t0

    def summary(rs):
        if not rs:
            return {}
        bits = lambda k: float(np.mean([-math.log2(max(r[k], 1e-12)) for r in rs]))
        return {
            "n": len(rs),
            "naive_bits": bits("naive_p"),
            "exact_bits": bits("exact_p"),
            "naive_acc": float(np.mean([r["naive_top"] for r in rs])),
            "exact_acc": float(np.mean([r["exact_top"] for r in rs])),
        }

    res = {
        "model": args.model,
        "lang": args.lang,
        "seconds": dt,
        "all": summary(rows),
        "mid_token": summary([r for r in rows if not r["at_token_boundary"]]),
        "token_boundary": summary([r for r in rows if r["at_token_boundary"]]),
    }
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(res) + "\n")
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    sys.exit(main())
