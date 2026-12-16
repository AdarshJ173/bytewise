# Status and next steps

A running handoff note: where the project stands, what is measured, and
what to do next, in priority order. Update it with each milestone.

## Where it stands

* **Core** (`crates/bytewise`, Rust): exact covers for byte-level BPE,
  SentencePiece BPE with byte fallback, `ignore_merges`, and Unigram; streamed
  regex/Metaspace/Digits/Sequence pretokenizers; NFC normalization boundary;
  unproducible bytes and `<unk>`-only characters give probability 0.
* **Verified** on 24 real tokenizers (soundness on every prefix of a
  multilingual set, encoding parity with HF `tokenizers`) and against a
  brute-force oracle on synthetic tokenizers.
* **Interfaces**: Python/PyTorch (`bytewise.torch.ByteLM`), C ABI, CLI
  (`cover`, `audit`), WebAssembly + JavaScript (`web/`), Gradio app (`demo/`).
* **Browser demo**: https://huggingface.co/spaces/AAJ007/bytewise (static
  Space; loads `web/bytewise.js` and `web/bytewise.wasm` from jsDelivr at a
  pinned commit, so republish `index.html` with a new SHA after changing them).
* **Report**: `docs/report.md`; experiments and results in `experiments/`.
* **Paper**: `paper/bytewise.tex` (IEEE format) and `paper/bytewise.pdf`;
  web version built by `site/build.py` and published on the `gh-pages`
  branch (https://adarshj173.github.io/bytewise/). Rebuild both after
  changing results: `python paper/figures/make_figures.py`, `latexmk -pdf`,
  `python site/build.py`, then push `_site/` to `gh-pages`.

## Measured

* GPT-2, mid-token prompt cuts: naive 7.70 bits/next byte, healed 2.19,
  exact 1.43 (English); similar gaps in 10 more languages and on XGLM.
* Multi-token healing equals exact once it backs off as many tokens as the
  prompt diverges, at 4 to 13 times the model calls.
* XGLM cannot produce 31% of Korean and 40% of Chinese UD sentences.
* Cold joint next-byte cover, GPT-2, "Hello world, this is a": 1.68e9
  instructions at the start of the performance work, 0.60e9 now (callgrind;
  `ir.sh`-style measurement in the commit messages). Warm: about 20 ms.

## Next, in order

1. **Cold next-byte cover cost.** What remains (callgrind, GPT-2):
   `regex_stream_split` about a third (one Pike VM run per start position
   per hold check), BPE pair checks a fifth (`apply_merges` on p·t for each
   candidate), allocation a fifth. Ideas, exact:
   * BPE pair validity from merge trees (walk the right spine of `p` and the
     left spine of `t`, comparing ranks) instead of re-merging bytes.
   * Hold checks as one DFS over the token-signature trie that carries the
     regex VM state, instead of one split per signature (the signature trie
     and the monotonicity argument are already in `cover.rs`).
   * Reuse `stream_match` results across hold checks that share a head.
2. **Finish the multilingual runs** still pending: XGLM ar/tr/fi (hi is done)
   (`experiments/run_pbp.sh xglm facebook/xglm-564M data/tokenizers/xglm.json 2 hi ar tr fi`)
   and GPT-2 heal-k for de/fr (`--heal-k 1 2 3`, output in
   `experiments/results/healk/`). Then `python experiments/summarize.py` and
   update `docs/report.md` §5.1, §5.2.
3. **Mark-ending NFC tails** (`boundary.rs`): today a prompt ending in a
   combining mark gives a lower bound; an exact alternative set needs the
   canonical-ordering closure of the trailing marks.
4. **Packaging**: wheels on GitHub releases (maturin-action), an npm
   package for `web/`, crates.io for the core.
5. **Larger models in the browser** (SmolLM2-135M/360M via transformers.js),
   and a cross-tokenizer ensemble in the demo.
