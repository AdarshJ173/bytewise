// Checks the WebAssembly build and the JS ByteLM without a real model:
// with a fixed pseudo-random "model", the joint next-byte distribution must
// equal P(prefix · b) over b from separate prefix covers.
//
//   node web/test.mjs data/tokenizers/gpt2.json
import { readFileSync } from "fs";
import { Bytewise, ByteLM } from "./bytewise.js";

const tokPath = process.argv[2] || new URL("../data/tokenizers/gpt2.json", import.meta.url).pathname;
const bw = await Bytewise.load(readFileSync(new URL("./bytewise.wasm", import.meta.url)), readFileSync(tokPath, "utf8"));
const V = bw.vocabSize;

// Logits depend on the last two ids only: cheap and deterministic.
function forward(ids) {
  const out = new Float32Array(ids.length * V);
  for (let i = 0; i < ids.length; i++) {
    let h = (ids[i] * 2654435761 + (i > 0 ? ids[i - 1] : 7) * 40503) >>> 0;
    for (let t = 0; t < V; t++) {
      h = (h ^ (h << 13)) >>> 0; h = (h ^ (h >>> 17)) >>> 0; h = (h ^ (h << 5)) >>> 0;
      out[i * V + t] = (h % 1000) / 200;
    }
  }
  return Promise.resolve(out);
}
const lm = new ByteLM(bw, forward, 0, V);
const logsumexp = (xs) => { const m = Math.max(...xs); return m === -Infinity ? m : m + Math.log(xs.reduce((a, x) => a + Math.exp(x - m), 0)); };

async function prefixLogprob(p) {
  const cov = bw.cover(p);
  if (cov.empty) return 0;
  const terms = [];
  for (const { context, next } of cov.branches) {
    const { lp, next: lq } = await lm.score(context);
    for (const t of next) terms.push(lp + lq[t]);
  }
  return terms.length ? logsumexp(terms) : -Infinity;
}

let worst = 0;
for (const text of ["Hello wor", "The capital of Fra", "naïve caf"]) {
  const p = bw.normalize(text);
  const { probs } = await lm.nextByteNormalized(p);
  const lps = [];
  for (let b = 0; b < 256; b++) {
    const pb = new Uint8Array(p.length + 1); pb.set(p); pb[p.length] = b;
    try { lps.push(await prefixLogprob(pb)); } catch { lps.push(-Infinity); }
  }
  const z = logsumexp(lps);
  for (let b = 0; b < 256; b++) worst = Math.max(worst, Math.abs(Math.exp(lps[b] - z) - probs[b]));
}
const sum = Array.from((await lm.nextByte("Hello wor")).probs).reduce((a, b) => a + b, 0);
console.log(`max |difference| ${worst.toExponential(2)}, sum ${sum.toFixed(12)}`);
if (!(worst < 1e-9) || Math.abs(sum - 1) > 1e-9) process.exit(1);
