# Literature map: why `bytewise` exists

This note records the literature sweep (done through the alphaXiv index, December 2026)
that led to the project, and the specific gap it targets. Paper IDs are arXiv /
alphaXiv identifiers.

## 1. The problem: tokenized models, byte-level users

Language models are trained on the *canonical* tokenization `encode(text)` of their
training data. Among the exponentially many token sequences that decode to a string,
the model has only ever seen one. Users, however, give models **bytes**: a prompt is a
string, and it can end anywhere, including in the middle of what would have been a
token.

* **Partial-token problem, measured.** *Are you going to finish that? A Practical Study
  of the Partial Token Problem* (2601.23223) builds natural prompts that end mid-token
  and finds frontier LMs place **about three orders of magnitude less probability on the
  correct continuation** than when the prompt is backed off to a token boundary. The
  effect *does not shrink with scale* and often gets worse. In Chinese, up to **25% of
  word boundaries** do not align with token boundaries, so even word-complete prompts
  trigger it. Highly compounding languages and code are the other two hot spots.
* **Prompt Boundary Problem (PBP).** *Sampling from Your Language Model One Byte at a
  Time* (2506.14123) formalises the PBP and gives *ByteSampler*: the Valid Covering
  Tree (VCT), which is provably small (Prop. 3.2), and a streaming update rule.
  Its implementation is Python/PyTorch and supports HuggingFace **byte-level BPE only**
  (Table 1). The authors leave non-deterministic/Unigram tokenizers explicitly open
  (Appendix A, "Nondeterministic tokenizers").
* **Earlier exact methods.** Vieira et al. (prefix covering; exponential, plus a beam
  approximation), Phan et al. (exact byte-level, SentencePiece only, assumes prefix
  closure of valid sequences, which fails for real pretokenizers), Turaga (back
  tokenization, worst-case exponential).
* **Transducing Language Models** (2603.05193; code: `genlm-bytes`): a general
  FST-composition framework with exact and approximate (beam) algorithms. General but
  heavy, and Python.
* **Canonicality.** *Language Models over Canonical Byte-Pair Encodings* (2506.07956),
  *Broken Tokens? Your LM can secretly handle non-canonical tokenizations*
  (2506.19004), *LMs are not equally robust to non-canonical tokenization across
  languages* (2607.26831): models leak probability to non-canonical sequences, and the
  leak varies by language. Any exact method must state precisely what it does with that
  mass.

## 2. The same primitive is rebuilt over and over

An exact byte-level view of a tokenized LM is needed by many separate lines of work.
Each re-implements it ad hoc, usually approximately:

| Use | Examples (IDs) |
|---|---|
| Cross-tokenizer distillation | 2604.07466 (byte-level interface), 2607.22334 (byte-prefix marginalisation, an *approximate lower bound* when a prefix spans multiple teacher tokens), 2512.14954, 2503.20083, 2612.16905, 2610.28895, 2609.33816, 2610.13257, 2608.29662 |
| Ensembling / proxy-tuning across tokenizers | 2506.14123 §4.3–4.4 |
| Tokenizer-agnostic evaluation (bits per byte) | 2611.04215, 2608.18062, 2608.25089, 2610.21679 |
| Constrained / grammar decoding (token misalignment) | 2605.07698, 2611.38514, 2608.28229 |
| Streaming / incremental tokenization | 2605.30813 (incremental BPE), 2610.19139 (online tokenization, optimal delay), 2609.40016 |
| Byte models distilled from token models | 2602.01007, 2609.12303 |

## 3. The gap

1. **No exact method for Unigram (SentencePiece-unigram) or WordPiece tokenizers.**
   These power major multilingual models (mT5, XLM-R, mBART families) that serve
   lower-resource languages. Hence the PBP is unsolved exactly where it hurts most.
2. **No engine-agnostic, production-grade core.** Existing exact implementations are
   research code tied to PyTorch and one tokenizer family. Inference engines
   (llama.cpp in C++, vLLM in Python, HF `tokenizers` in Rust) have nothing to call.
3. **Pretokenizer and normalizer lookahead are handled case by case.** Regex
   pretokenizers with lookahead (`\s+(?!\S)`) break prefix closure of valid sequences
   (ByteSampler, Appendix C.7). Unicode normalisation (NFC/NFKC) adds a second boundary
   problem: a prompt ending in a base letter can be re-composed by a combining mark that
   comes next. This matters for Vietnamese, Indic scripts and Hangul. We found no paper
   treating this *normalisation boundary problem* explicitly.
4. **Verification.** Claims of exactness are checked empirically on samples. There is
   no shared brute-force oracle or differential-testing harness for covering-set
   correctness across tokenizer families.

## 4. What `bytewise` contributes

* A Rust core that turns any tokenized LM (an `LanguageModel` trait) into an exact
  byte-level LM: prefix probability, next-byte distribution, byte sampling, and
  PBP-free completion.
* Exact covering algorithms for **byte-level BPE, SentencePiece-BPE with byte
  fallback, and Unigram**: the Unigram algorithm is new (it rests on Viterbi optimal
  substructure; see `docs/research/unigram-covering.md`).
* A streaming pretokenizer built on a priority (Pike) VM with explicit *ambiguity
  states*. It gives exact split hypotheses for any tokenizer regex, including
  lookahead.
* Brute-force oracles and differential tests against HF `tokenizers`.
* Bindings so inference engines can adopt it.

## 5. Adjacent areas surveyed and rejected (already saturated or well served)

* Deterministic and batch-invariant inference: Detent 2611.10611, BlockLock
  2611.06977, Certunda 2612.12468, BitExact 2612.14014 (code), tritify 2611.13730
  (code), SamePath 2612.11575, Canonifier 2612.08359. Several have released code.
* Model provenance and fingerprinting (≥15 papers, 2026), model-substitution auditing
  (API-TAIL, IRIS, KBF, …), KV-cache quantisation (≥20), rotation quantisation (≥20),
  watermarking, unlearning evaluation, dedup, energy measurement.
* Token-tax audits (≥10 audits across Indic, African, Cyrillic, French …) measure
  cost. `bytewise` targets the *quality* half of the tokenization tax instead.
