# bytewise

**Exact byte-level probabilities from any tokenized language model.**

Language models are trained on one canonical token sequence per string, but
people and programs hand them text. When a prompt ends partway through what
would have been a token (`"The capital of Fra"`), tokenizing the prompt
conditions the model on a sequence it has never seen in training. The model's
predictions then go badly wrong. This is the *prompt-boundary problem*:

| GPT-2, prompt cut mid-token | true next byte, mean bits | top-1 accuracy |
|---|---|---|
| naive tokenization (English) | 7.70 | 10% |
| **bytewise (English)** | **1.43** | **64%** |
| naive tokenization (German) | 8.22 | 8% |
| **bytewise (German)** | **2.82** | **46%** |

bytewise removes the problem exactly, not heuristically. For a byte prefix
`p`, it enumerates the **cover**: every token sequence that is the shortest
canonical-encoding prefix reaching past `p`. The probability that the text
starts with `p` is then a sum over the cover:

```text
P(text starts with p) = Σ_{t ∈ cover(p)} q(token sequence starts with t)
```

From that sum come next-byte distributions, conditional probabilities of
arbitrary byte strings, and exact *prompt healing*: sampling the canonical
tokenization of the prompt's end together with the continuation.

## What is new

* **Unigram models.** Published exact implementations target BPE models
  (ByteSampler supports HuggingFace byte-level BPE; Phan et al. evaluate BPE
  models). bytewise also covers SentencePiece Unigram (T5, XGLM, ALBERT…),
  using the fact that Viterbi segmentation is prefix-closed.
* **Real pretokenizers, streamed.** Regex splits with lookaheads, Metaspace,
  Digits and multi-stage sequences are run on prefixes as a set of
  hypotheses. Each hypothesis records which piece boundaries could still move.
* **Every BPE variant in use.** Byte-level BPE (GPT-2, Llama 3, Qwen,
  BLOOM, SmolLM2), SentencePiece BPE with byte fallback (Llama 2), and
  `ignore_merges`.
* **The normalization boundary.** Under NFC (Qwen, Pythia), text after a
  prompt can compose with its last character: `e` + U+0301 becomes `é`, and
  Hangul jamo join into syllables. Then `normalize(prompt)` is not a prefix of
  the normalized text, and no prior method accounts for it. bytewise returns
  the exact set of normalized prefixes a raw prompt allows (588 for a Hangul
  leading consonant), checked by brute force.
* **When token healing fails.** Backing off one token repairs a prompt whose
  tokens diverge from the text's own encoding by one token. In 21% of
  English mid-token cuts they diverge by two or more; there healing costs
  2.88 bits per next byte against 0.49 exact (GPT-2).
* **Multi-token healing, measured.** Backing off k tokens and summing over
  every token path matches the exact answer once k reaches the divergence,
  at 4 to 13 times the model calls, and k must be guessed in advance.
* **What a vocabulary cannot say.** Characters without a token give
  probability 0, exactly; prompting hides them behind `<unk>`. 31% of Korean
  and 40% of Chinese UD sentences contain one for XGLM. `bytewise audit`
  reports such characters, missing bytes and normalizer hazards per
  tokenizer.
* **A native core.** Rust, with Python (PyO3), C, command-line and
  WebAssembly interfaces, so inference engines and web pages can embed it.

**Try it in the browser:** [huggingface.co/spaces/AAJ007/bytewise](https://huggingface.co/spaces/AAJ007/bytewise)
runs the WebAssembly core next to GPT-2 (transformers.js) and shows naive and
exact next-byte predictions side by side. Nothing runs on a server.
* **Verified.** Covers are checked against a brute-force oracle on synthetic
  tokenizers (no missing and no extra sequences) and for soundness on 24 real
  tokenizers. Next-byte distributions sum to 1 within 2e-8.

Theory: [`docs/research/covering.md`](docs/research/covering.md).
Related work: [`docs/research/literature.md`](docs/research/literature.md).

## Supported tokenizers

| tokenizer | family | notes |
|---|---|---|
| GPT-2, Phi-2 | byte-level BPE | |
| Llama 3, OLMo 2, Granite 3, StableLM 2 | byte-level BPE | `ignore_merges` (Llama 3) |
| Qwen 2.5 / Qwen 3, Pythia | byte-level BPE + NFC | exact normalization boundary |
| StarCoder2, DeepSeek Coder | byte-level BPE, digit splits | |
| SmolLM2 | byte-level BPE, two-stage pretokenizer | |
| BLOOM, Falcon | byte-level BPE, missing base bytes | unproducible bytes get probability 0 |
| Mistral-Nemo, DeepSeek-V3 | byte-level BPE (Tekken; digit and CJK splits) | |
| Llama 2, Phi-3, Mistral 7B | SentencePiece BPE + byte fallback | |
| Gemma 2, Gemma 3 | SentencePiece BPE + byte fallback, no pretokenizer split | 256k–262k vocabularies |
| XGLM | SentencePiece Unigram, precompiled charsmap | characters without a piece get probability 0 |
| T5 / ALBERT fixtures | SentencePiece Unigram | |

For all 24, encoding matches HuggingFace `tokenizers` and covers pass a
soundness check on every prefix of a multilingual text set (each sequence
in the cover is canonical, reaches past the prefix, and is minimal).

Not supported: the `WhitespaceSplit` pretokenizer (T5 itself; encoder-decoder
models are out of scope), and continuations that contain added tokens which
match ordinary text (DeepSeek-style added tokens such as `ü` are encoded
correctly but not proposed inside covers).

## Use it

### Python (PyTorch)

```python
from transformers import AutoModelForCausalLM
import bytewise
from bytewise.torch import ByteLM

tok = bytewise.Tokenizer.from_file("tokenizer.json")
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
lm = ByteLM(model, tok, prompt=[50256])

lp = lm.next_byte_logprobs(b"The capital of Fra")   # 257 entries: bytes + end
lm.conditional_logprob("The capital of Fra", "nce")
ids = lm.heal(b"The capital of Fra")                # samples a canonical leaf
lm.prompt_logprob("The cafe")  # (log P, exact): includes "café", "cafẹ", ...
```

Build the extension with `maturin build --release -m crates/bytewise-py/Cargo.toml`.

### Command line

```console
$ bytewise cover -t gpt2.json "The capital of Fra" --limit 3
1037 sequences in 3 branches
["The", " capital", " of"] + " Franc"
["The", " capital", " of"] + " France"
["The", " capital", " of"] + " Frank"
... (1034 more)
computed in 7.96 ms
```

`bytewise info` describes a tokenizer; `bytewise encode -v` shows tokens.

### Rust

```rust
use bytewise::{cover::Coverer, tokenizer::Tokenizer};

let tok = Tokenizer::from_file("tokenizer.json")?;
let cov = Coverer::new(&tok)?;
let cover = cov.cover_normalized(tok.normalize("The capital of Fra").as_bytes())?;
for b in &cover.branches {
    // one LM call scores every `context + [t]` for t in b.next
}
```

`bytewise::lm::ByteLm` wraps any `TokenLm` with next-byte distributions,
prefix probabilities and healing.

### JavaScript (browser or Node)

```js
import { Bytewise, ByteLM } from "./web/bytewise.js";

const bw = await Bytewise.load(wasmBytes, tokenizerJsonText);   // web/bytewise.wasm
// forward(ids) -> Float32Array of logits, [ids.length, vocab], e.g. transformers.js
const lm = new ByteLM(bw, forward, 50256, 50257);
const { probs } = await lm.nextByte("The capital of Fra");      // Float64Array(256)
const text = await lm.generate("The capital of Fra", 32, 0.7);  // bytes
```

`web/build.sh` rebuilds the module; `web/index.html` is the demo page.

## Layout

```text
crates/bytewise      core: tokenizers, streaming pretokenizers, covers, byte LM
crates/bytewise-cli  the `bytewise` command
crates/bytewise-py   Python bindings (PyO3) and bytewise.torch
crates/bytewise-capi C ABI (include/bytewise.h)
crates/bytewise-wasm WebAssembly build (plain linear-memory ABI)
web/                 JavaScript ByteLM and the browser demo
demo/                Gradio demo (server-side)
experiments/         prompt-boundary experiments and results
docs/research/       theory and literature notes
tools/               fixture and tokenizer fetchers
```

## Tests

```console
python tools/fetch_tokenizers.py      # real tokenizers into data/tokenizers
cargo test --workspace --release
pytest crates/bytewise-py/tests       # after maturin build + pip install
web/build.sh                          # WebAssembly build and its Node test
```

## License

MIT or Apache-2.0, at your option.
