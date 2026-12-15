"""Measure the normalization boundary problem.

A tokenizer's normalizer (NFKC, NFC, precompiled SentencePiece maps, ...)
can rewrite characters across the end of a prompt: a prompt ending in a base
letter is recomposed with a combining mark that comes next, Hangul jamo join
into a syllable, and so on. Then ``normalize(prompt)`` is not a prefix of
``normalize(prompt + continuation)``, and conditioning on the normalized
prompt is wrong even with exact covers.

For each tokenizer and language, this counts the character-boundary cuts of
Universal Dependencies sentences where that happens.

Usage:
    python experiments/norm_boundary.py [--nfd] data/tokenizers/xglm.json ... > out.md
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import bytewise

UD = Path("/home/user/tokcache/ud")


def main() -> None:
    # --nfd decomposes the input first, as text from macOS file systems or
    # some input methods arrives.
    nfd = "--nfd" in sys.argv
    paths = [a for a in sys.argv[1:] if a != "--nfd"]
    toks = {Path(p).stem: bytewise.Tokenizer.from_file(p) for p in paths}
    langs = sorted(f.stem for f in UD.glob("*.txt"))
    print("| language | cuts | " + " | ".join(toks) + " |")
    print("|---|---|" + "---|" * len(toks))
    totals = {n: 0 for n in toks}
    all_cuts = 0
    for lang in langs:
        lines = [l.strip() for l in (UD / f"{lang}.txt").read_text().splitlines() if l.strip()][:200]
        cuts = 0
        bad = {n: 0 for n in toks}
        for s in lines:
            if nfd:
                s = unicodedata.normalize("NFD", s)
            for n, tok in toks.items():
                full = tok.normalize(s)
                for k in range(1, len(s)):
                    if not full.startswith(tok.normalize(s[:k])):
                        bad[n] += 1
            cuts += len(s) - 1
        all_cuts += cuts
        for n in toks:
            totals[n] += bad[n]
        cells = [f"{100 * bad[n] / cuts:.2f}%" if bad[n] else "0" for n in toks]
        print(f"| {lang} | {cuts} | " + " | ".join(cells) + " |")
    cells = [f"{100 * totals[n] / all_cuts:.3f}%" for n in toks]
    print(f"| **all** | {all_cuts} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
