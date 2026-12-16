# Contributing to bytewise

Thanks for looking. bytewise is a small project with one promise: the
probabilities it returns are exact. Every contribution is welcome as long as
it keeps that promise, and the tests below are how we check it.

## Ways to help

* **Report a tokenizer that breaks.** If `bytewise info`, `encode` or
  `cover` fails or disagrees with HuggingFace `tokenizers` on some
  `tokenizer.json`, open an issue with the model name and the smallest text
  that shows it. That is the most useful bug report there is.
* **Fix something on the list below.** Each item says where to start.
* **Run the experiments on a model or language we have not covered**, and
  send the result files.
* **Improve the docs or the paper.** Unclear sentences, wrong numbers,
  missing citations.
* **Package it.** Wheels, an npm package, a crates.io release.

For anything bigger than a small fix, open an issue first and say what you
plan to do. It saves both of us time.

## Setup

You need Rust (stable), Python 3.10+, and optionally Node 18+ and LaTeX.

```console
git clone https://github.com/AdarshJ173/bytewise
cd bytewise
python tools/fetch_tokenizers.py          # real tokenizers into data/tokenizers
cargo build --release
cargo test --workspace --release
```

Python bindings:

```console
pip install maturin
maturin build --release -m crates/bytewise-py/Cargo.toml -o dist
pip install dist/*.whl
pytest crates/bytewise-py/tests
```

WebAssembly and the browser demo:

```console
rustup target add wasm32-unknown-unknown
web/build.sh                              # builds web/bytewise.wasm and runs web/test.mjs
python -m http.server -d web 8000         # then open http://localhost:8000
```

Paper and site:

```console
pip install matplotlib
python paper/figures/make_figures.py      # charts from experiments/results
(cd paper && latexmk -pdf bytewise.tex)   # needs texlive with IEEEtran
python site/build.py                      # web version into _site/ (needs pandoc 3)
```

## What every change must pass

```console
cargo fmt --all --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --workspace --release
```

CI runs these plus the Python and WebAssembly tests on every push.

If your change touches covers, segmenters, pretokenizers or normalizers, also
run the two suites that define correctness:

```console
cargo test --release --test cover_oracle                 # brute force, synthetic tokenizers
cargo test --release --test cover_soundness -- --test-threads 1 --nocapture
```

The oracle compares covers against enumerating every string up to a length
bound. The soundness suite checks every prefix of a multilingual text set on
24 real tokenizers. It is slow (about 20 minutes on 4 cores); you can pass
tokenizer names to run a subset while you work, but run all of it before you
open a pull request. A cover that is missing a sequence or has an extra one
is a bug even if every other test passes.

Performance changes should say how they were measured. We use instruction
counts from `valgrind --tool=callgrind` on the CLI's `cover --next-bytes`
(see the commit history for examples), because wall-clock time on a shared
machine is too noisy to compare small changes.

## Style

* Rust: `rustfmt` defaults, no `unsafe` outside the C and WebAssembly ABIs, doc
  comments on public items. Prefer clear code over clever code; comment *why*,
  not *what*.
* Python: standard library style, type hints on public functions.
* Commits: one logical change each, with a subject line that says what
  changed (`cover: skip bases that do not spell the prefix`) and a body that
  says why, with numbers if it is a performance or accuracy change.
* Numbers in documentation come from result files in `experiments/results/`
  or from a command anyone can rerun. Do not round in your favour, and report
  where the method loses as clearly as where it wins.

## Adding a tokenizer

1. Add its Hub id to `tools/fetch_tokenizers.py` and fetch it.
2. Add it to the list in `crates/bytewise/tests/common/mod.rs`.
3. Run `encode_parity` and `cover_soundness` for it. If parity fails, the
   loader or a normalizer/pretokenizer is missing something; start in
   `tokenizer.rs`, `normalizer.rs` or `pretokenizer.rs`.
4. Add a row to the table in `README.md`.

## Open problems

In rough priority order. Each is self-contained.

1. **Cold next-byte cover cost.** About a third of the time is regex stream
   splits in hold checks (`piece_can_hold_with` in `cover.rs`). An exact
   speedup: walk the signature trie depth-first carrying the regex VM state,
   instead of one split per signature string. The monotonicity argument and
   the trie are already in `cover.rs`.
2. **Mark-ending NFC tails** (`boundary.rs`). A prompt ending in a combining
   mark gets a lower bound today. An exact alternative set needs the
   canonical-ordering closure of the trailing marks.
3. **Head-to-head comparison with ByteSampler** on the same prompts and
   hardware: model calls, wall time, and agreement of distributions.
4. **Packaging.** Wheels on GitHub releases (maturin-action), an npm package
   for `web/`, the core on crates.io.
5. **Bigger models in the browser** (SmolLM2 via transformers.js) and a
   cross-tokenizer ensemble in the demo.
6. **WordPiece** and the `WhitespaceSplit` pretokenizer, for completeness.

## Licensing

bytewise is dual-licensed under MIT and Apache-2.0. By contributing you
agree that your contribution is licensed the same way.
