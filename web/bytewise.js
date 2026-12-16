// bytewise in the browser: the Rust core compiled to WebAssembly
// (crates/bytewise-wasm) and an exact byte-level view of any causal LM
// that can return logits for a token sequence.
//
//   const bw = await Bytewise.load(wasmBytes, tokenizerJsonText);
//   const lm = new ByteLM(bw, forward, bos);      // forward(ids) -> logits
//   const p = await lm.nextByte("The capital of Fra");  // Float64Array(256)

const enc = new TextEncoder();
const dec = new TextDecoder();

export class Bytewise {
  constructor(instance) {
    this.x = instance.exports;
  }

  /** Instantiates the module and loads a tokenizer.json (text). */
  static async load(wasm, tokenizerJson) {
    const { instance } = await WebAssembly.instantiate(wasm, {});
    const bw = new Bytewise(instance);
    bw.vocabSize = bw.call("bw_load", enc.encode(tokenizerJson));
    bw.surfaces = bw.readVocab();
    return bw;
  }

  // Runs an exported function on `input` bytes; returns the output length.
  call(name, input) {
    const x = this.x;
    let n;
    if (input === undefined) {
      n = x[name]();
    } else {
      const ptr = x.bw_alloc(input.length);
      new Uint8Array(x.memory.buffer, ptr, input.length).set(input);
      try {
        n = x[name](ptr, input.length);
      } finally {
        x.bw_free(ptr, input.length);
      }
    }
    // On error the output buffer holds a message of length -n - 1.
    if (n < 0) throw new Error("bytewise: " + dec.decode(this.out(-n - 1)));
    return n;
  }

  out(n) {
    return new Uint8Array(this.x.memory.buffer, this.x.bw_out(), n).slice();
  }

  u32(n) {
    const b = this.out(n);
    return new Uint32Array(b.buffer, b.byteOffset, n / 4);
  }

  readVocab() {
    const n = this.call("bw_vocab");
    const b = this.out(n);
    const v = new DataView(b.buffer);
    const count = v.getUint32(0, true);
    const base = 4 * (count + 2);
    const surfaces = new Array(count);
    for (let t = 0; t < count; t++) {
      const s = v.getUint32(4 * (t + 1), true);
      const e = v.getUint32(4 * (t + 2), true);
      surfaces[t] = b.subarray(base + s, base + e);
    }
    return surfaces;
  }

  /** Normalized text as UTF-8 bytes. */
  normalize(text) {
    return this.out(this.call("bw_normalize", enc.encode(text)));
  }

  encode(text) {
    return Array.from(this.u32(this.call("bw_encode", enc.encode(text))));
  }

  static parseCover(u) {
    const branches = [];
    let i = 2;
    for (let k = 0; k < u[1]; k++) {
      const c = u[i++];
      const context = Array.from(u.subarray(i, i + c));
      i += c;
      const m = u[i++];
      const next = u.subarray(i, i + m);
      i += m;
      branches.push({ context, next });
    }
    return { empty: u[0] === 1, branches };
  }

  /** Cover of a prefix of normalized bytes. */
  cover(prefix) {
    return Bytewise.parseCover(this.u32(this.call("bw_cover", prefix)));
  }

  /** Joint next-byte cover of a prefix of normalized bytes. */
  coverNextBytes(prefix) {
    return Bytewise.parseCover(this.u32(this.call("bw_cover_next_bytes", prefix)));
  }
}

function logSoftmaxRow(logits, offset, v) {
  let m = -Infinity;
  for (let i = 0; i < v; i++) m = Math.max(m, logits[offset + i]);
  let z = 0;
  for (let i = 0; i < v; i++) z += Math.exp(logits[offset + i] - m);
  const lz = m + Math.log(z);
  const out = new Float64Array(v);
  for (let i = 0; i < v; i++) out[i] = logits[offset + i] - lz;
  return out;
}

function logAddExp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

export class ByteLM {
  /**
   * @param bw a loaded Bytewise
   * @param forward async (ids: number[]) => Float32Array of logits for every
   *   position, row-major [ids.length, vocab]
   * @param bos the token every sequence starts with
   * @param vocab the model's vocabulary size (logit row length)
   */
  constructor(bw, forward, bos, vocab) {
    this.bw = bw;
    this.forward = forward;
    this.bos = bos;
    this.vocab = vocab;
    this.cache = new Map();
    this.calls = 0;
  }

  /** log q(context | bos) and the log next-token distribution after it. */
  async score(context) {
    const key = context.join(",");
    const hit = this.cache.get(key);
    if (hit) return hit;
    const ids = [this.bos, ...context];
    const logits = await this.forward(ids);
    this.calls++;
    const v = this.vocab;
    let lp = 0;
    for (let i = 1; i < ids.length; i++) {
      lp += logSoftmaxRow(logits, (i - 1) * v, v)[ids[i]];
    }
    const res = { lp, next: logSoftmaxRow(logits, (ids.length - 1) * v, v) };
    if (this.cache.size > 256) this.cache.clear();
    this.cache.set(key, res);
    return res;
  }

  /** Exact P(next byte | the text starts with prefix), from normalized
   * bytes. Bytes that cannot follow get 0; the end of text is left out and
   * the rest renormalized. */
  async nextByteNormalized(prefix) {
    const cov = this.bw.coverNextBytes(prefix);
    const acc = new Float64Array(256).fill(-Infinity);
    for (const { context, next } of cov.branches) {
      const { lp, next: lq } = await this.score(context);
      let start = 0;
      for (const t of context) start += this.bw.surfaces[t].length;
      const off = prefix.length - start;
      for (const t of next) {
        if (t >= this.vocab) continue;
        const b = this.bw.surfaces[t][off];
        acc[b] = logAddExp(acc[b], lp + lq[t]);
      }
    }
    return { probs: normalize(acc), branches: cov.branches.length };
  }

  async nextByte(prompt) {
    return this.nextByteNormalized(this.bw.normalize(prompt));
  }

  /** What prompting with the prompt's tokens predicts for the next byte:
   * the first bytes of the next token. */
  async naiveNextByte(prompt) {
    const ids = this.bw.encode(prompt);
    const { next } = await this.score(ids);
    const acc = new Float64Array(256).fill(-Infinity);
    for (let t = 0; t < this.vocab; t++) {
      const s = this.bw.surfaces[t];
      if (s && s.length) acc[s[0]] = logAddExp(acc[s[0]], next[t]);
    }
    return normalize(acc);
  }

  /** Samples `n` bytes after the prompt from the exact byte distribution. */
  async generate(prompt, n, temperature = 1, rand = Math.random, onByte = () => {}) {
    let text = this.bw.normalize(prompt);
    const out = [];
    for (let k = 0; k < n; k++) {
      const { probs } = await this.nextByteNormalized(text);
      const b = sample(probs, temperature, rand);
      if (b < 0) break;
      out.push(b);
      const t2 = new Uint8Array(text.length + 1);
      t2.set(text);
      t2[text.length] = b;
      text = t2;
      onByte(new Uint8Array(out));
    }
    return new Uint8Array(out);
  }
}

function normalize(logp) {
  let m = -Infinity;
  for (const x of logp) m = Math.max(m, x);
  const p = new Float64Array(logp.length);
  if (m === -Infinity) return p;
  let z = 0;
  for (let i = 0; i < p.length; i++) z += p[i] = Math.exp(logp[i] - m);
  for (let i = 0; i < p.length; i++) p[i] /= z;
  return p;
}

export function sample(probs, temperature, rand) {
  const w = Array.from(probs, (p) => (p > 0 ? Math.pow(p, 1 / temperature) : 0));
  const z = w.reduce((a, b) => a + b, 0);
  if (!(z > 0)) return -1;
  let r = rand() * z;
  for (let i = 0; i < w.length; i++) {
    r -= w[i];
    if (r <= 0) return i;
  }
  return w.length - 1;
}
