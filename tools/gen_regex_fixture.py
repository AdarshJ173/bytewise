"""Generate a differential-test fixture for the pretokenizer regex engine.

Uses the third-party `regex` module (backtracking, leftmost-first, Unicode
properties, lookahead), which agrees with Oniguruma on tokenizer patterns.
Writes JSON lines: {"pattern": ..., "text": ..., "pieces": [...]}.
"""
import json
import random
import sys

import regex

PATTERNS = {
    "gpt2": r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    "llama3": r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
    "qwen2": r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
    "o200k": r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
}

ALPHABET = list("aAbZ ") + [" ", " ", "\n", "\r", "\t", "'", "s", "t", "1", "2", "9", "!", ".", "/", "-"] + list(
    "éÉßñ日本語中文ไทยकखािअ한국어Ωω٣") + ["́", " ", "　", "🤗"]


def split(pat, text):
    out = []
    pos = 0
    while pos < len(text):
        m = pat.match(text, pos)
        if m and m.end() > pos:
            out.append(text[pos:m.end()])
            pos = m.end()
        else:
            out.append(text[pos])
            pos += 1
    return out


def main():
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    for name, p in PATTERNS.items():
        pat = regex.compile(p)
        for _ in range(n):
            k = rng.randint(1, 14)
            text = "".join(rng.choice(ALPHABET) for _ in range(k))
            print(json.dumps({"pattern": name, "regex": p, "text": text, "pieces": split(pat, text)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
