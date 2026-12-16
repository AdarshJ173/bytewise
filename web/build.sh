#!/usr/bin/env bash
# Builds web/bytewise.wasm from crates/bytewise-wasm and checks it.
set -euo pipefail
cd "$(dirname "$0")/.."
rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
cargo build -p bytewise-wasm --target wasm32-unknown-unknown --profile wasm
cp target/wasm32-unknown-unknown/wasm/bytewise_wasm.wasm web/bytewise.wasm
ls -l web/bytewise.wasm
if [ -f data/tokenizers/gpt2.json ]; then node web/test.mjs data/tokenizers/gpt2.json; fi
