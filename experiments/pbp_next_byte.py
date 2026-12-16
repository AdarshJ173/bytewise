"""Experiment: next-byte prediction at arbitrary prompt boundaries.

For sentences cut at random character boundaries, compare the probability
the model gives the true next byte under

* naive conditioning: tokenize the prompt, run the model, and sum the
  next-token probabilities by first byte (what an application gets when it
  tokenizes a prompt that ends mid-word);
* token healing (the common heuristic fix): back off the prompt's last
  token and constrain the next token to start with its text. We give the
  heuristic its strongest form: a token equal to the backed-off text is
  followed by one more model step, so all one-token-backoff paths count;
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


# Model forward passes, to compare the cost of the methods.
CALLS = [0]


def naive_next_byte(model, ids, fb, n_vocab) -> np.ndarray:
    CALLS[0] += 1
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0, -1].float()
    p = torch.softmax(logits, -1).numpy()[:n_vocab]
    out = np.zeros(256)
    mask = fb >= 0
    np.add.at(out, fb[mask], p[mask])
    return out


def next_token_probs(model, ids, n_vocab) -> np.ndarray:
    CALLS[0] += 1
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0, -1].float()
    return torch.softmax(logits, -1).numpy()[:n_vocab]


def healed_next_byte(model, ctx, last, surfaces, fb, n_vocab) -> np.ndarray:
    """Token healing: drop the last prompt token and condition on text."""
    r = surfaces[last]
    p = next_token_probs(model, ctx, n_vocab)
    out = np.zeros(256)
    for t in range(n_vocab):
        s = surfaces[t]
        if len(s) > len(r) and s.startswith(r):
            out[s[len(r)]] += p[t]
    # The token equal to the backed-off text, followed by any token.
    out += p[last] * naive_next_byte(model, ctx + [last], fb, n_vocab)
    z = out.sum()
    return out / z if z > 0 else out


def path_logprob(model, ids, start) -> float:
    """log P(ids[start:] | ids[:start]) in one forward pass."""
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    return float(sum(lp[i - 1, ids[i]] for i in range(start, len(ids))))


def backoff_next_byte(model, ctx, r, surfaces, by_surface, fb, n_vocab, prune=1e-7, w=1.0) -> np.ndarray:
    """Multi-token healing (token alignment): the prompt's last k tokens were
    removed, leaving the text ``r``. Generation must reproduce ``r`` with any
    token path (not only the canonical one) and the next byte is the first
    one past ``r``. Paths whose probability falls below ``prune`` are
    dropped; callers set ``prune`` relative to the canonical path's
    probability, since an absolute floor drops the true path of a long
    removed text. Returns unnormalized next-byte masses."""
    p = next_token_probs(model, ctx, n_vocab)
    out = np.zeros(256)
    for t in range(n_vocab):
        s = surfaces[t]
        if len(s) > len(r) and s[: len(r)] == r:
            out[s[len(r)]] += p[t]
    for j in range(1, len(r) + 1):
        for t in by_surface.get(r[:j], ()):
            if p[t] * w < prune:
                continue
            if j == len(r):
                out += p[t] * naive_next_byte(model, ctx + [t], fb, n_vocab)
            else:
                out += p[t] * backoff_next_byte(
                    model, ctx + [t], r[j:], surfaces, by_surface, fb, n_vocab, prune, w * p[t]
                )
    return out


def summary(rs) -> dict:
    if not rs:
        return {}
    bits = lambda k: float(np.mean([-math.log2(max(r[k], 1e-12)) for r in rs]))
    return {
        "n": len(rs),
        "naive_bits": bits("naive_p"),
        "healed_bits": bits("healed_p"),
        "exact_bits": bits("exact_p"),
        "naive_acc": float(np.mean([r["naive_top"] for r in rs])),
        "healed_acc": float(np.mean([r["healed_top"] for r in rs])),
        "exact_acc": float(np.mean([r["exact_top"] for r in rs])),
    }


def summarize(rows) -> dict:
    """Summary over cuts whose prefix the model can produce. A prefix holding
    a character no token covers (XGLM encodes it as <unk>) has probability 0,
    so its next byte is undefined; naive prompting hides this behind <unk>."""
    ok = [r for r in rows if r["exact_mass"] > 0]
    return {
        "unproducible_prefix": len(rows) - len(ok),
        "all": summary(ok),
        "mid_token": summary([r for r in ok if not r["at_token_boundary"]]),
        "token_boundary": summary([r for r in ok if r["at_token_boundary"]]),
    }


def resummarize(path: str) -> None:
    """Recompute the summary line of a result file from its rows."""
    lines = Path(path).read_text().splitlines()
    head, rows = json.loads(lines[0]), [json.loads(l) for l in lines[1:]]
    head = {k: head[k] for k in ("model", "lang", "seconds")} | summarize(rows)
    Path(path).write_text("\n".join([json.dumps(head)] + [json.dumps(r) for r in rows]) + "\n")


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--resummarize":
        for p in sys.argv[2:]:
            resummarize(p)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bos", type=int, required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--ud", default="/home/user/tokcache/ud")
    ap.add_argument("--n", type=int, default=50, help="sentences")
    ap.add_argument("--cuts", type=int, default=3, help="cuts per sentence")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--threads", type=int, default=None, help="torch threads; use 1 when running several jobs at once"
    )
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--heal-k",
        type=int,
        nargs="*",
        default=[],
        help="also score multi-token healing backing off k tokens (any token path)",
    )
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    rng = random.Random(args.seed)
    tok = bytewise.Tokenizer.from_file(args.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    n_vocab = min(tok.vocab_size, model.config.vocab_size)
    fb = first_byte_table(tok)[:n_vocab]
    surfaces = [tok.token_bytes(t) for t in range(n_vocab)]
    blm = ByteLM(model, tok, prompt=[args.bos], batch_size=8)
    tok_cov = bytewise.Coverer(tok)
    by_surface: dict = {}
    for t, sf in enumerate(surfaces):
        if sf:
            by_surface.setdefault(sf, []).append(t)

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
            pids = [args.bos] + tok.encode_normalized(prefix.decode())
            # Prompt tokens that are not a prefix of the text's own encoding:
            # one-token healing can only repair a divergence of at most 1.
            common = 0
            while common < min(len(pids) - 1, len(ids)) and pids[1 + common] == ids[common]:
                common += 1
            diverge = len(pids) - 1 - common
            naive = naive_next_byte(model, pids, fb, n_vocab)
            healed = healed_next_byte(model, pids[:-1], pids[-1], surfaces, fb, n_vocab)
            exact = np.exp(blm.next_byte_logprobs(prefix)[:256])
            # One forward pass per branch of the joint next-byte cover.
            extra = {"exact_calls": len(tok_cov.cover_next_bytes(prefix))}
            for k in args.heal_k:
                # Back off at most the whole prompt (keeping BOS).
                kk = min(k, len(pids) - 1)
                r = b"".join(surfaces[t] for t in pids[len(pids) - kk :])
                # Keep paths at least 1e-4 times as likely as the canonical one.
                floor = 1e-4 * math.exp(path_logprob(model, pids, len(pids) - kk))
                CALLS[0] = 0
                hk = backoff_next_byte(
                    model, pids[: len(pids) - kk], r, surfaces, by_surface, fb, n_vocab, prune=floor
                )
                hk = hk / hk.sum() if hk.sum() > 0 else hk
                extra[f"heal{k}_calls"] = CALLS[0]
                extra[f"heal{k}_p"] = float(hk[true_b])
                extra[f"heal{k}_top"] = int(hk.argmax()) == true_b
            rows.append(
                {
                    "lang": args.lang,
                    "cut": cut,
                    "at_token_boundary": cut in bounds,
                    "diverge": diverge,
                    "byte": true_b,
                    "naive_p": float(naive[true_b]),
                    "healed_p": float(healed[true_b]),
                    "exact_p": float(exact[true_b]),
                    "naive_top": int(naive.argmax()) == true_b,
                    "healed_top": int(healed.argmax()) == true_b,
                    "exact_top": int(exact.argmax()) == true_b,
                    "exact_mass": float(exact.sum()),
                    **extra,
                }
            )
        blm.clear_cache()
    dt = time.time() - t0

    res = {"model": args.model, "lang": args.lang, "seconds": dt, **summarize(rows)}
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(res) + "\n")
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    sys.exit(main())
