"""Generate tokenizer parity fixtures with HuggingFace `tokenizers`.

Writes tests/fixtures/multilingual.jsonl (texts: Universal Dependencies test
sentences in many languages, character-boundary fragments of them, and edge
cases) and tests/fixtures/encode/<name>.jsonl (the reference token ids for
each text, one JSON list per line, without special tokens).
"""
import glob
import json
import os
import random
import sys

from tokenizers import Tokenizer

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIX = os.path.join(ROOT, "crates", "bytewise", "tests", "fixtures")
TOK = os.environ.get("BYTEWISE_TOKCACHE", os.path.join(ROOT, "data", "tokenizers"))
UD = os.environ.get("BYTEWISE_UD", "/home/user/tokcache/ud")

EDGE = [
    "", " ", "  ", "   x", "a  ", "\n", "\n\n ", " \n", "\r\n", "\t\tdef f(x):\n    return x+1",
    "I'm", "I'M", "we'll", "123456789", "1,234.56", "x²", "ﬁﬂ", "é", "Ｈｅｌｌｏ",
    "日本語のテキスト", "ภาษาไทย", "한국어", "नमस्ते", "مرحبا", "🤗🤗", "a b", "　x",
    "``quoted''", "naïve café", "Straße", "ΑΒΓ", "東京は日本の首都です。", "document.getElementById",
]


def texts():
    rng = random.Random(1234)
    out = list(EDGE)
    for f in sorted(glob.glob(os.path.join(UD, "*.txt"))):
        lines = [l.rstrip("\n") for l in open(f, encoding="utf-8") if l.strip()]
        rng.shuffle(lines)
        for l in lines[:20]:
            out.append(l)
            cut = rng.randint(1, len(l))
            out.append(l[:cut])
    return out


def main():
    """With `--only NAME...`, writes fixtures for those tokenizers against the
    existing text file instead of regenerating everything."""
    only = sys.argv[sys.argv.index("--only") + 1 :] if "--only" in sys.argv else None
    os.makedirs(os.path.join(FIX, "encode"), exist_ok=True)
    ml = os.path.join(FIX, "multilingual.jsonl")
    if only:
        ts = [json.loads(l) for l in open(ml, encoding="utf-8")]
    else:
        ts = texts()
        with open(ml, "w", encoding="utf-8") as f:
            for t in ts:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    for path in sorted(glob.glob(os.path.join(TOK, "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if only and name not in only:
            continue
        tok = Tokenizer.from_file(path)
        with open(os.path.join(FIX, "encode", f"{name}.jsonl"), "w") as f:
            for t in ts:
                f.write(json.dumps(tok.encode(t, add_special_tokens=False).ids) + "\n")
        print(name, len(ts))


if __name__ == "__main__":
    main()
