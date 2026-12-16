---
title: bytewise
emoji: 🔤
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Exact next-byte predictions from GPT-2, in the browser
---

# bytewise in the browser

`index.html` runs the bytewise core (Rust, compiled to WebAssembly from
`crates/bytewise-wasm`) next to GPT-2 in transformers.js. For a prompt that
ends mid-word it shows what the model predicts with naive tokenization and
with exact covers, and samples a continuation both ways. Nothing runs on a
server.

* `bytewise.js`: the module wrapper (`Bytewise`) and an exact byte-level
  `ByteLM` over any `forward(ids) -> logits` function.
* `bytewise.wasm`: built by `web/build.sh`.
* `test.mjs`: `node web/test.mjs` checks the joint next-byte distribution
  against separate prefix covers with a stand-in model.

Locally: `web/build.sh`, then serve the repository root
(`python3 -m http.server`) and open `/web/`.

Source and report: https://github.com/AdarshJ173/bytewise
