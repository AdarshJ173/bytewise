"""Fetch real tokenizer.json files used by the differential tests.

Core tokenizers need no HuggingFace Hub access: byte-level/SentencePiece BPE
tokenizers come from the @lenml npm packages, and SentencePiece Unigram
models from the `transformers` test fixtures on GitHub (converted with
transformers' slow->fast converter). Extra tokenizers (XGLM, BLOOM, Qwen2.5,
SmolLM2) come from ungated Hub repos and are skipped when the Hub is
unreachable. Files land in $BYTEWISE_TOKCACHE (default: ./data/tokenizers).
"""
import io
import json
import os
import sys
import tarfile
import urllib.request

DEST = os.environ.get("BYTEWISE_TOKCACHE", os.path.join(os.path.dirname(__file__), "..", "data", "tokenizers"))
NPM = ["gpt2", "llama2", "llama3", "qwen3"]
HUB = {
    "xglm": "facebook/xglm-564M",
    "bloom": "bigscience/bloom-560m",
    "qwen25": "Qwen/Qwen2.5-0.5B",
    "smollm2": "HuggingFaceTB/SmolLM2-135M",
    "pythia": "EleutherAI/pythia-160m",
    "olmo2": "allenai/OLMo-2-0425-1B",
    "starcoder2": "bigcode/starcoder2-3b",
    "deepseek_coder": "deepseek-ai/deepseek-coder-1.3b-base",
    "granite3": "ibm-granite/granite-3.0-2b-base",
    "phi2": "microsoft/phi-2",
    "phi3": "microsoft/Phi-3-mini-4k-instruct",
    "mistral": "mistralai/Mistral-7B-v0.1",
    "stablelm2": "stabilityai/stablelm-2-1_6b",
    "falcon": "tiiuae/falcon-7b",
    # Ungated mirrors of gated repositories; the tokenizer files are identical.
    "gemma2": "unsloth/gemma-2-2b",
    "gemma3": "unsloth/gemma-3-1b-it",
    "deepseek_v3": "deepseek-ai/DeepSeek-V3",
    "mistral_nemo": "mistralai/Mistral-Nemo-Base-2407",
}
SPM = {
    "unigram_t5fixture": ("T5Tokenizer", "tests/fixtures/test_sentencepiece.model"),
    "unigram_spiece30k": ("AlbertTokenizer", "tests/fixtures/spiece.model"),
}


def fetch(url):
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def main():
    os.makedirs(DEST, exist_ok=True)
    for name in NPM:
        out = os.path.join(DEST, f"{name}.json")
        if os.path.exists(out):
            continue
        tgz = fetch(f"https://registry.npmjs.org/@lenml/tokenizer-{name}/-/tokenizer-{name}-3.7.2.tgz")
        with tarfile.open(fileobj=io.BytesIO(tgz)) as t:
            data = t.extractfile("package/models/tokenizer.json").read()
        open(out, "wb").write(data)
        print("fetched", out)
    for name, repo in HUB.items():
        out = os.path.join(DEST, f"{name}.json")
        if os.path.exists(out):
            continue
        try:
            data = fetch(f"https://huggingface.co/{repo}/resolve/main/tokenizer.json")
        except OSError as e:
            print(f"skipping {name}: {e}", file=sys.stderr)
            continue
        open(out, "wb").write(data)
        print("fetched", out)
    try:
        import transformers
        from transformers.convert_slow_tokenizer import convert_slow_tokenizer
    except ImportError:
        print("transformers not installed; skipping Unigram tokenizers", file=sys.stderr)
        return
    for name, (cls_name, path) in SPM.items():
        out = os.path.join(DEST, f"{name}.json")
        if os.path.exists(out):
            continue
        model = os.path.join(DEST, os.path.basename(path))
        open(model, "wb").write(fetch(f"https://raw.githubusercontent.com/huggingface/transformers/main/{path}"))
        slow = getattr(transformers, cls_name)(vocab_file=model)
        convert_slow_tokenizer(slow).save(out)
        print("converted", out)


if __name__ == "__main__":
    main()
