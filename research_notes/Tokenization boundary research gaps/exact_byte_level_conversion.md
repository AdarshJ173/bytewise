# Exact byte/character-level conversion of tokenized LMs, the prompt boundary problem, and token healing (survey through Dec 2026)

Method note: arXiv full texts were read through the alphaXiv API (`api.alphaxiv.org/papers/v3/...`), because arxiv.org and Semantic Scholar were blocked from this session. Citations point to the canonical arXiv abstract URL. The "first posted" dates come from alphaXiv metadata. GitHub metadata (language, license, created/last-push dates, stars, archived flag) comes from the GitHub search API, read on 2026-12-16. Statements of the form "Paper X says Y" are taken from the paper text.

## Q1. Which methods give exact (or approximate) byte/character-level probabilities, and which tokenizer families does each handle?

### Takeaway
Through December 2026 there are four exact or near-exact lines of work: Phan et al. (linear-time cover encodings), Vieira et al. (exact prefix covering, which is exponential, plus beam summing), Turaga's back tokenization (blog only), and Hayase et al.'s ByteSampler (a constant-overhead Valid Covering Tree). Every evaluated exact method targets deterministic BPE. ByteSampler is the only one that handles real HuggingFace ByteLevel BPE pipelines (lookahead pretokenizer regexes, added/special tokens, `ignore_merges`, non-normal-form merge lists). No paper gives or evaluates an exact method for Unigram or WordPiece. Several papers name Unigram explicitly as open or as likely to be expensive.

### Cited Findings
**Phan, Amos, Gat, Havasi, Muckley, Ullrich: "Exact Byte-Level Probabilities from Tokenized LMs for FIM-Tasks and Model Ensembles"** (arXiv 2410.09303; first posted 2024-10-11, v2 2025-04-11; ICLR 2025; University of Toronto and Meta)
- They define "cover encodings" and give "an O(1) next-byte prediction algorithm", where O(1) counts model runs. They report an 18% improvement on FIM coding benchmarks over token-level sampling ("consistently outperforming the standard token healing fix") and ensemble gains of up to 3.7%. — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303)
- Their Proposition 1 assumes that invalid (non-canonical) encodings get zero probability. Appendix A.6 adds a truncate-renormalize step so that real LMs obey this. — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303)
- Pretokenization is used only as a shortcut. When P(t1) is unavailable (the Yi models have no BOS), they back off to the last whitespace and rely on the pretokenizer forcing a split there (Appendix A.1). — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303)
- Models evaluated: CodeLlama-7b (FIM), Llama2-7B, Mistral-7B-v0.3, Yi-1.5-6B, CodeLlama2-7b/13b, Yi-Coder-1.5B (ensembles). All are SentencePiece-BPE-style models. — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303)
- Hayase et al. classify Phan et al. as supporting only SentencePiece BPE ("S"), exact modulo mass on invalid sequences. They also say Phan et al. and Turaga assume "any prefix of a valid token sequence is also a valid token sequence", which "HuggingFace tokenizers almost universally" violate because of their pretokenizers. Their OLMo2 counterexample: `[220,220]` (two single spaces) is invalid, but `[220,220,15]` is valid. — [arXiv 2506.14123 App. C.7](https://arxiv.org/abs/2506.14123)

**Vieira, LeBrun, Giulianelli, Gastaldi, DuSell et al.: "From Language Models over Tokens to Language Models over Characters"** (arXiv 2412.03719; first posted 2024-12-04, v2 2025-06-09)
- Exact character-level prefix probability via the "covering" of a character prefix. They state that the covering "is exponential in |σ|" for BPE, so they also give a beam-summing approximation with beam K. — [arXiv 2412.03719](https://arxiv.org/abs/2412.03719)
- The theory is stated for "strict-prefix monotone" decoders: "Both BPE and WordPiece are multiplicative and non-erasing". The framework therefore covers WordPiece on paper, but the experiments use only BPE models (Llama-3.2-1B, Llama-3.1-8B, DeepSeek-R1-Distill-Llama-8B, phi-4). — [arXiv 2412.03719](https://arxiv.org/abs/2412.03719)
- They formalize the prompt boundary problem and show with a GPT-2 example (`Hello,␣worl`) that token healing's one-token backoff cannot fix it in general. — [arXiv 2412.03719](https://arxiv.org/abs/2412.03719)

**Turaga: "Character prefix conditioning with back tokenization"** (blog, 2025; anilturaga.github.io/cpc)
- Hayase et al.'s Table 1 lists it as SentencePiece BPE only, exact (modulo invalid sequences), with O(n) CPU and O(1) GPU cost per character. Their prose, however, says it "still requires exponential overhead" while cutting LM calls compared with Vieira et al. These two statements are inconsistent within the same paper. — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- The primary blog could not be fetched: anilturaga.github.io was not reachable from this session.

**Hayase, Liu, Smith, Oh: "Sampling from Your Language Model One Byte at a Time" (ByteSampler)** (arXiv 2506.14123; first posted 2025-06-17, v3 2026-05-07; PMLR v306, ICML 2026)
- The Valid Covering Tree (VCT) is provably compact (Proposition 3.2, which builds on the bounded-lookahead result of Berglund & van der Merwe 2023). Validity is checked pairwise with a constant-time merge-trajectory test (Proposition 3.4, after van Antwerpen & Neubeck). The paper states that "the analogs of Proposition 3.4 do not hold for either Unigram ... or Wordpiece". — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- Table 1 lists ByteSampler as supporting "H" (HuggingFace ByteLevel BPE). App. C.7 says it was tested on GPT-OSS, Llama 3/4, DeepSeek V1–V3/R1, Qwen 1–3, GPT-NeoX/Pythia, Mistral NeMo, OLMo 1/2, SmolLM 1–3, Phi 1–4, GLM 4 and Nemotron H, "using at least 1 GB of randomly sampled fragments from The Pile". It classes Gemma 1/2/3, Kimi K2 and Nemotron 3/4 as "Neither" category. — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- Feature handling:
  - Streaming pretokenization branches over unresolved splits. This covers the whitespace lookahead rule (`\s+(?!\S)`) and contractions, where `'ve` matches but `'v` does not (C.3).
  - Special tokens end the tree (C.4).
  - Non-normal-form merge lists, such as Llama 3's, are rewritten into a "normal form" (C.5).
  - `ignore_merges` tokens are added wherever a split is possible (C.6.1).
  - Normalizers: "we invoke the normalizer on the prompt and also normalize characters dynamically as they are generated" (C.6.2).
  - Added tokens are matched with an Aho-Corasick automaton (C.6.3).
  - Byte fallback: the paper says the tree must be "reset" at byte-fallback characters and that a "byte fallback" branch must be added.

  — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- On regex generality, they say lookaheads make automaton compilation "impossible in the general case". They instead use a direct streaming approach that suffices for "all pretokenizers we are aware of". — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)

**Snæbjarnarson, Kiegeland, Liu, Boumasmoud, Cotterell, Vieira: "Transducing Language Models"** (arXiv 2603.05193; first posted 2026-03-05)
- A general framework that composes an LM with a functional finite-state transducer and marginalizes over source strings. It gives an exact algorithm and a pruning approximation, applied to tokens→bytes, tokens→words (Penn Treebank) and DNA→amino acids, on GPT-2, LLaMA 3 and Phi-4. — [arXiv 2603.05193](https://arxiv.org/abs/2603.05193)

**Chijiwa et al. (NTT): "Lossless Vocabulary Reduction for Auto-Regressive LMs"** (arXiv 2510.08102; first posted 2025-10-09, v2 2026-02-18; ICLR 2026)
- Generalizes byte-level reduction to any sub-vocabulary, for example the maximal common vocabulary of two models, so that ensembles can step several bytes at once. For the intersection construction, "we further assume that each tokenizer is given by Byte-Pair Encoding". They add that "other deterministic tokenizations such as the Unigram tokenization ... can also be employed with appropriate modifications", but this is not demonstrated. Models: OLMo2-1B, Llama3.2-3B, Qwen2.5-0.5B/3B, Falcon3-7B. — [arXiv 2510.08102](https://arxiv.org/abs/2510.08102)

**Chan, Liu, Kiegeland, Pasti, Hoover Vigly, O'Donnell, Cotterell, Vieira: "Ensembling LMs with Sequential Monte Carlo"** (arXiv 2603.05432; first posted 2026-03-05, v2 2026-11-07)
- Defines string-level f-ensembles and samples them with SMC "in a shared byte space", because exact ensemble next-symbol probabilities are intractable. The method is approximate: consistent in the limit of particles. It builds on byte-level views of each tokenized LM. — [arXiv 2603.05432](https://arxiv.org/abs/2603.05432)

**Phan, Khisti, Ullrich: "Cross-Tokenizer Likelihood Scoring Algorithms for LM Distillation"** (arXiv 2512.14954; first posted 2025-12-16, v2 2026-05-06; ICLR 2026)
- Uses "an implicit recursive structure in the commonly deployed BPE algorithm". Likelihoods are exact when the student vocabulary is a subset of the teacher's. The case of an arbitrary vocabulary is handled approximately, partly by "exploiting pre-tokenization patterns". BPE only. — [arXiv 2512.14954](https://arxiv.org/abs/2512.14954)

**Earlier and adjacent exact-probability work**
- Phan et al. 2024, "Understanding and Mitigating Tokenization Bias in Language Models" (arXiv 2406.16829, first posted 2024-06-24). Hayase et al. credit it with presenting the prompt boundary problem for maximum prefix encoding (MPE). — [arXiv 2406.16829](https://arxiv.org/abs/2406.16829); [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- Word-level and character-level surprisal from tokenized LMs: Pimentel & Meister, "How to Compute the Probability of a Word" (arXiv 2406.14561, 2024-06-20), which handles beginning-of-word whitespace tokenizers, and Giulianelli et al., "On the Proper Treatment of Tokenization in Psycholinguistics" (arXiv 2410.02691, 2024-10-03). — [arXiv 2406.14561](https://arxiv.org/abs/2406.14561); [arXiv 2410.02691](https://arxiv.org/abs/2410.02691)
- Byte-level consumers that use only approximate conversions:
  - Byte-Level Distillation (BLD, MediaTek; arXiv 2604.07466, 2026-04-08).
  - Byte-Prefix Marginalization (BPM, arXiv 2607.22334, 2026-07-24). It "uses a mass-preserving, chain-factorized lower bound" at positions that span teacher tokens, and states that "Equation (6) is a lower bound on the full byte" probability because other teacher segmentations give the same bytes.
  - Approximate Likelihood Matching (Minixhofer et al., arXiv 2503.20083, 2025-03-25).

  — [arXiv 2604.07466](https://arxiv.org/abs/2604.07466); [arXiv 2607.22334](https://arxiv.org/abs/2607.22334); [arXiv 2503.20083](https://arxiv.org/abs/2503.20083)
- Canonicality:
  - "Broken Tokens?" (arXiv 2506.19004, 2025-06-23) finds LMs are surprisingly robust to non-canonical tokenizations.
  - "LMs are not Equally Robust to Non-Canonical Tokenization across Languages" (arXiv 2607.26831, 2026-07-29) studies 27 languages.
  - "Language Models over Canonical Byte-Pair Encodings" (arXiv 2506.07956, 2025-06-09). Its alphaXiv abstract says LMs put nonzero mass on exponentially many non-canonical encodings and proposes enforcing canonicality.

  — [arXiv 2506.19004](https://arxiv.org/abs/2506.19004); [arXiv 2607.26831](https://arxiv.org/abs/2607.26831); [arXiv 2506.07956](https://arxiv.org/abs/2506.07956)
- Streaming tokenization, which is needed for incremental covers:
  - "Incremental BPE Tokenization" (arXiv 2605.30813, 2026-05-29; ICML 2026) runs in O(log² t) per byte. Its Figure 1 places special-token splitting, then "Normalization (NFC, …)", then regex pretokenization, then BPE in the pipeline. It states "Our work focuses on making the BPE stage incremental" and does not stream normalization.
  - "Online Tokenization with Optimal Delay in Linear Time" (arXiv 2610.19139, 2026-10-13) covers special tokens, pretokenization and BPE.

  — [arXiv 2605.30813](https://arxiv.org/abs/2605.30813); [arXiv 2610.19139](https://arxiv.org/abs/2610.19139)

**Support matrix (from the papers' own statements)**

| Method | Byte-level BPE (HF) | SentencePiece BPE (+byte fallback) | Unigram | WordPiece | Multi-stage regex pretokenizer with lookahead | Added/special tokens | Unicode normalizer |
|---|---|---|---|---|---|---|---|
| Phan et al. 2024/25 | Not per Hayase Table 1 (assumes prefix-closure) | Yes ("S") | No | No | Whitespace shortcut only | Not discussed | Not discussed |
| Vieira et al. 2024/25 | Yes (experiments on Llama 3, phi-4) | In theory | Flagged as expensive (Limitations) | In theory (strict-prefix monotone) | Not discussed | Not discussed | Not discussed |
| Turaga 2025 | No ("S" per Hayase) | Yes | No | No | No | ? | ? |
| ByteSampler 2025/26 | Yes ("H"), ≥1 GB Pile validation | Byte-fallback handling described; Table 1 lists H only | Explicitly open | Explicitly open | Yes, by streaming branching | Yes (C.4, C.6.3) | Prompt normalized once and output normalized dynamically (C.6.2) |
| Transducing LMs 2026 | Yes (GPT-2, Llama 3, Phi-4) | Possible via FST | Not shown | Not shown | Only if FST-representable | ? | Possible via FST, not shown |
| LVR 2025/26 | BPE assumed | BPE assumed | "with appropriate modifications" (not shown) | No | ? | ? | ? |

Sources for the matrix: [2410.09303](https://arxiv.org/abs/2410.09303), [2412.03719](https://arxiv.org/abs/2412.03719), [2506.14123](https://arxiv.org/abs/2506.14123), [2603.05193](https://arxiv.org/abs/2603.05193), [2510.08102](https://arxiv.org/abs/2510.08102)

### Inferences
- The field has converged on one object, the set of canonical token sequences whose decoding extends the prefix. Each paper names it differently: "cover encodings", "covering", "Valid Covering Tree". The disagreements are about efficiency and pipeline fidelity, not about the definition.
- Unigram (T5/mT5, XGLM, ALBERT and other SentencePiece-unigram models) and WordPiece (BERT-family models) have no exact, evaluated method in the literature found. ByteSampler's pairwise-validity shortcut does not carry over to them (its footnote 5 says so). Vieira et al. expect beam summing to be expensive for stochastic Unigram-trained models.
- Gemma, Kimi K2 and Nemotron 3/4 tokenizers are explicitly outside ByteSampler's tested categories. These are significant open-weight families with no published exact converter.

### Gaps
- Turaga's blog could not be read directly, because the host was blocked. Its exact algorithm and cost are known only from Hayase et al.'s inconsistent summary.
- The alphaXiv full text for arXiv 2506.07956 is a placeholder page, not the paper, so the canonical-BPE method could not be checked beyond its abstract.
- No source was found that confirms whether genlm-bytes (the code for Vieira et al.) implements the exact exponential algorithm as well as beam summing. Its README shows only the beam API.

## Q2. Reported costs (cover size, LM calls, latency) and released code

### Takeaway
ByteSampler reports the lowest overhead: +0.72 inference tokens over plain BPE, compared with +49.47 for Phan et al. (+2.09 with prefix caching) and about 2×10³⁰ for exact prefix covering. Beam-summing and transducer methods run at single to low triple digits of bytes/sec. All released code is research Python. The Phan et al. repository is archived. genlm-bytes, which implements the Vieira et al. method, is the most actively maintained.

### Cited Findings
- Hayase et al., Table 2 (average inference tokens per byte-level step): plain BPE 23.51; prefix covering (Vieira) 2.12×10³⁰; Phan et al. 72.99 (+49.47); Phan with prefix caching 25.61 (+2.09); ByteSampler 24.24 (+0.72). The text says "the tree has only 0.72 extra non-leaf nodes on average". — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- Hayase et al., Table 1 (per-character complexity, CPU orchestration / GPU inference tokens):
  - Backtracking (token healing): O(1)/O(1), not exact.
  - K-beam summing: O(Kn)/O(Kn).
  - Prefix covering: 2^O(n)/2^O(n).
  - Back tokenization: O(n)/O(1).
  - Phan et al.: O(n)/O(1).
  - ByteSampler: O(1)/O(1).

  — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- Xu et al. (2026) measured ByteSampler on realistic partial-token prompts and found it needs "on average 0.12 – 1.17 additional forward passes compared to regular sampling". — [arXiv 2601.23223](https://arxiv.org/abs/2601.23223)
- Vieira et al., App. A (beam summing, first 4000 bytes of wikitext-103):
  - Llama-3.2-1B: 115.18 bytes/s at K=2 (JSD 0.00025/byte), 9.77 bytes/s at K=64, 4.91 bytes/s at K=128.
  - Llama-3.1-8B: 36.03 bytes/s at K=2, 2.97 bytes/s at K=128.
  - phi-4 (14B): 21.17 bytes/s at K=2.
  - Surprisal falls below the canonically tokenized baseline, for example 0.635 vs 0.76 bits/byte for Llama-3.2-1B and 0.533 vs 0.66 for Llama-3.1-8B.

  — [arXiv 2412.03719](https://arxiv.org/abs/2412.03719)
- Transducing LMs: "Obtaining the full distribution ... currently requires speeds of around 10–20 bytes/sec." — [arXiv 2603.05193](https://arxiv.org/abs/2603.05193)
- Phan et al. report "notable memory consumption in its current implementation" and "additional linear computational costs (one token = multiple bytes)". — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303)
- Token alignment (Athiwaratkun et al.) adds latency of about B backtracked tokens plus constrained steps. B=3 costs "not much more" than B=1. — [arXiv 2403.08688](https://arxiv.org/abs/2403.08688)

**Released code (GitHub API, read 2026-12-16)**

| Repository | Language | License (GitHub SPDX) | Created → last push | Stars | Status |
|---|---|---|---|---|---|
| [facebookresearch/Exact-Byte-Level-Probabilities-from-Tokenized-LMs](https://github.com/facebookresearch/Exact-Byte-Level-Probabilities-from-Tokenized-LMs) (Phan et al.) | Python | NOASSERTION (custom) | 2024-12-02 → 2026-01-22 | 19 | **Archived** |
| [genlm/genlm-bytes](https://github.com/genlm/genlm-bytes) (Vieira et al.) | Python ≥3.11 | Apache-2.0 | 2025-05-01 → 2026-09-26 | 25 | Active; README warns "expect bugs, missing features, and breaking changes"; README documents a beam API (`ByteBeamState`, `BeamParams`) |
| [SewoongLab/byte-sampler](https://github.com/SewoongLab/byte-sampler) (ByteSampler) | Python (uv) | MIT | 2025-06-16 → 2026-02-26 | 14 | README example uses only Llama-3.1-8B; no list of supported tokenizers; 2 open issues |
| [rycolab/transducing-language-models](https://github.com/rycolab/transducing-language-models) | Python | NOASSERTION | 2025-07-08 → 2026-05-30 | 5 | Uses genlm-backend/genlm-bytes |
| [genlm/ensemble-neurips-2026](https://github.com/genlm/ensemble-neurips-2026) (SMC ensembles) | Python | Apache-2.0 | 2026-11-06 → 2026-11-06 | 1 | Experiment code |
| github.com/truongbuu/cross-tokenizer-scoring (Phan et al. 2026) | not checked | not checked | — | — | Link given in the paper ([arXiv 2512.14954](https://arxiv.org/abs/2512.14954)) |
| [guidance-ai/guidance](https://github.com/guidance-ai/guidance) (token healing) | Python/Notebook | MIT | 2022-11-10 → 2026-05-21 | 21,831 | Token healing is documented as supported only for the LlamaCpp and Transformers backends ([guidance docs](https://guidance.readthedocs.io/en/stable/example_notebooks/tutorials/token_healing.html)) |
| [ModelTC/mtc-token-healing](https://github.com/ModelTC/mtc-token-healing) | Rust | Apache-2.0 | 2024-04-24 → 2026-10-20 | 4 | Token healing in Rust |

- Repository metadata in the table comes from the GitHub search API. The README summaries are from [github.com/SewoongLab/byte-sampler](https://github.com/SewoongLab/byte-sampler) and [github.com/genlm/genlm-bytes](https://github.com/genlm/genlm-bytes).
- HuggingFace Transformers exposes `token_healing` as a `GenerationConfig` flag: "Heal tail tokens of prompts by replacing them with their appropriate extensions". — [Transformers docs](https://huggingface.co/docs/transformers/v5.13.0/main_classes/text_generation)
- The LVR paper (arXiv 2510.08102) gives no code URL in its text; a grep of the full text found no GitHub link. — [arXiv 2510.08102](https://arxiv.org/abs/2510.08102)

### Inferences
- No released implementation is native (C++/Rust) or designed as a library for inference engines. All of them are Python research code tied to PyTorch or HF. The Rust token-healing crate implements only the heuristic.
- The cost reported for Phan et al. depends heavily on prefix caching: +49.47 tokens drops to +2.09 with caching. Cost comparisons between methods therefore depend on the implementation, not only on the algorithm.

### Gaps
- No method reports wall-clock latency per byte for ByteSampler in an interactive serving setting. The overheads above count model tokens or forward passes. Hayase et al. cite Sections E.1/E.2 for speed, which were not extracted here.
- The exact license text of the Phan et al. repository (NOASSERTION) was not read. GitHub API access to individual repositories was blocked; only search metadata was available.
- The merge status of llama.cpp token-healing PR #7187 and of Transformers PR #30081 was not verified. They are known only from secondary pages ([Groq forum](https://community.groq.com/t/feature-request-token-healing/382); a transformers mirror).

## Q3. Explicitly stated limitations and future work

### Takeaway
The limitations the papers state themselves fall into four groups: non-BPE tokenizers (Unigram, WordPiece, BPE-dropout) are unsolved; beam and SMC methods get expensive when probability mass is spread over many tokenizations; regex and FST expressiveness bounds what can be handled automatically; and memory and per-byte compute costs are high.

### Cited Findings
- **Phan et al.** List the memory consumption and the "additional linear computational costs" covered in Q2. The method "can not explain or mitigate all related phenomena such as poor performance on arithmetic tasks". Future work: analysis of greedy evaluation and of cumulative bias over many tokens ("our analysis is limited to single-token predictions"), distillation, prompt optimization, and broader ensembles. They choose simple averaging for ensembles and leave "more complex methods for future work". — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303)
- **Vieira et al.** "The primary limitation of our beam summing method is that it requires a very large beam size K if the language model does not favor a small number of tokenizations." Limitations section: for models trained with "a stochastic tokenizer, such as UnigramLM ... or BPE-Dropout ... these models may require a large beam size, making our approach expensive. Sampling-based methods may provide a better speed–accuracy tradeoff." — [arXiv 2412.03719](https://arxiv.org/abs/2412.03719)
- **Hayase et al. (ByteSampler).**
  - Future work lists "automatic support for arbitrary pretokenizers" and "generalization to other tokenization schemes (such as Unigram, Wordpiece, and other variants of BPE (Provilkov et al., 2020; Chizhov et al., 2024))".
  - App. A, "Nondeterministic tokenizers": "Our analysis crucially relies on the determinism of BPE ... It is possible that more advanced techniques may be able to fully correct the PBP for these tokenizers as well."
  - Mappings between the special tokens of different models in ensembles must be "manually specified" apart from BOS/EOS.

  — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- **Transducing LMs (App. J).**
  - Empirical scope is limited to GPT-2, LLaMA 3 and Phi-4.
  - FSTs cannot express "unbounded matching or counting".
  - Pruning degrades "when the mass is dispersed across many source prefixes".
  - Speed is about 10–20 bytes/sec, leaving "ample room for improvement".
  - Future work: dynamically built transducers and non-functional (stochastic) maps.

  — [arXiv 2603.05193](https://arxiv.org/abs/2603.05193)
- **SMC ensembles (App. D).** Cost "is amplified at the byte level, since sequences require more SMC steps and computing byte-level next-symbol probabilities from tokenized LMs requires marginalizing over admissible tokenizations". Evaluation covers only 7–14B instruction-tuned models and tasks with binary correctness. — [arXiv 2603.05432](https://arxiv.org/abs/2603.05432)
- **LVR.** There is no limitations section. The Unigram extension is asserted, not shown, and BPE is assumed for the intersection vocabulary. — [arXiv 2510.08102](https://arxiv.org/abs/2510.08102)
- **Phan, Khisti, Ullrich 2026.** "Future work will focus on optimizing the general-case algorithm", meaning the case of an arbitrary, non-subset vocabulary. — [arXiv 2512.14954](https://arxiv.org/abs/2512.14954)
- **Token alignment (Athiwaratkun et al.).** "It may require additional attention to details to implement, especially with tokenizers that are not lossless". The added latency can be "a larger portion of overall budget if the generation is short". — [arXiv 2403.08688](https://arxiv.org/abs/2403.08688)
- **BPM (byte-prefix marginalization distillation).** "BPM discards part of the gradient". It masks about 3.5% of aligned code rows, and positions that reach no sync point "leave the loss entirely". — [arXiv 2607.22334](https://arxiv.org/abs/2607.22334)
- **Gastaldi et al. (theory).** Normalizing operations "such as lowercasing, stripping accents ... or uniformizing whitespaces" make the encoder noninjective, which "compromises the consistency of estimators". — [arXiv 2407.11606](https://arxiv.org/abs/2407.11606)

### Inferences
- All three exact-method papers list support for Unigram, WordPiece or stochastic tokenizers as unsolved. This is the most consistently stated open gap in the area.
- None of the exact-method papers lists verification as a limitation: there is no shared brute-force oracle or differential test of cover correctness across tokenizer families. ByteSampler's validation is empirical (≥1 GB of Pile fragments).

### Gaps
- No paper evaluates exactness on WordPiece models (BERT-family MLMs are not autoregressive, which may explain why).
- No paper quantifies how much probability mass the exact methods drop by excluding non-canonical sequences in multilingual settings. 2607.26831 shows that robustness to non-canonical tokenization varies by language, but it does not measure this in the context of covers.

## Q4. Is there any work on the Unicode normalization boundary (a prompt-final character that can compose with following combining marks, e.g. NFC "e"+U+0301, or Hangul jamo composing into syllables) for exact byte-level probabilities?

### Takeaway
None was found. No paper, code README or documentation treats the interaction between a tokenizer's Unicode normalizer (NFC, NFKC, SentencePiece precompiled charsmaps) and a prompt that ends before a composing character, for exact or approximate byte-level probabilities or for token healing. The closest treatments are ByteSampler's one-paragraph App. C.6.2, which normalizes the prompt and the generated characters separately, and two papers that note normalization is non-invertible or inconsistently implemented. This result is negative after targeted searching.

### Cited Findings
- ByteSampler, App. C.6.2 "Normalization", in full: "Some tokenizers also feature a normalizer, which converts multiple byte encodings of the same character into a canonical form. For these models, we invoke the normalizer on the prompt and also normalize characters dynamically as they are generated to ensure the input distribution matches the one the LM expects." Nothing is said about a prompt-final base character recomposing with a combining mark that arrives later, about Hangul jamo, or about whether the cover stays exact in that case. — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- The Incremental BPE paper places "Normalization (NFC, …)" before pretokenization in the standard pipeline, but "focuses on making the BPE stage incremental" and does not make normalization incremental. A grep of the Online Tokenization paper's full text finds no mention of normalization or NFC. — [arXiv 2605.30813](https://arxiv.org/abs/2605.30813); [arXiv 2610.19139](https://arxiv.org/abs/2610.19139)
- An inference-engine fingerprinting paper shows that engines disagree on normalization. Qwen's tokenizer config requests NFC; vLLM, SGLang and TensorRT-LLM apply it, while llama.cpp and ollama "do not parse the normalization field". An NFD-decomposed Korean prompt becomes 102 tokens in ollama/llama.cpp and 38 in SGLang/vLLM/TensorRT-LLM (Qwen3-Coder-30B-A3B). This concerns whole-prompt consistency, not boundaries or exact probabilities. — [arXiv 2609.20614](https://arxiv.org/abs/2609.20614)
- BLD (byte-level distillation) notes in a footnote that "tokenizers involve some pre-tokenization steps which are not reversible, like for example normalizing Unicode characters", but does not treat it further. — [arXiv 2604.07466](https://arxiv.org/abs/2604.07466)
- Gastaldi et al. identify normalization as a source of encoder noninjectivity and of statistical inconsistency, at the theory level, without any boundary analysis. — [arXiv 2407.11606](https://arxiv.org/abs/2407.11606)
- HF tokenizers documentation defines NFC as composing base characters with combining marks where possible. This is the mechanism by which a later byte can change the normalized form of earlier prompt text. — [HF Normalizers docs](https://huggingface.co/docs/tokenizers/v0.23.3/en/api/normalizers)
- Full-text greps of every paper fetched found no mentions of "Hangul", "jamo", "combining" (as a Unicode term) or "precompiled charsmap": Phan 2024/2025, Vieira, ByteSampler, Xu et al., Transducing LMs, LVR, SMC, Token Alignment, Dagan et al., the canonicality papers, the cross-tokenizer distillation papers and the streaming tokenizer papers. Three web searches combining normalization or combining-mark terms with token healing, prompt boundary or partial token found nothing relevant. — [web search results incl. arXiv 2412.03719, 2506.14123, 2512.20757](https://arxiv.org/abs/2512.20757)
- Internal project note (not a publication): the project's literature map states "We found no paper treating this *normalisation boundary problem* explicitly" and lists Vietnamese, Indic scripts and Hangul as affected. — `/home/user/bytewise/docs/research/literature.md`

### Inferences
- ByteSampler's approach, normalizing the prompt once and then normalizing generated characters dynamically, cannot in general give exact prefix probabilities at a normalization boundary. Under NFC, the normalized form of the prompt's final character depends on bytes that have not been seen yet: "e" followed by U+0301 becomes "é" (U+00E9). Hangul conjoining jamo L+V(+T) likewise compose into a precomposed syllable. A cover computed on the normalized prompt then conditions on a string that may not be a prefix of the normalized full text. This inference comes from Unicode semantics and is not tested in any paper found.
- The affected scripts are underserved by current methods: Vietnamese stacked diacritics, Indic scripts with nuktas and vowel signs, and Korean when text arrives decomposed. The fingerprinting paper shows that decomposed Korean input reaches engines in practice.

### Gaps
- No published empirical measurement exists of how often prompts end at a composable position, or of how large the probability error is when this is ignored.
- Whether SewoongLab/byte-sampler or genlm-bytes handle this case in code could not be checked. Their READMEs do not mention normalization, and GitHub API access to individual repositories was blocked.

## Q5. Is there work measuring when token healing (one-token backoff) fails, e.g. when the prompt's tokenization diverges from the full text's tokenization by more than one token?

### Takeaway
Several papers show that one-token healing is insufficient, through examples, ablations and aggregate accuracy. None measures the distribution of the divergence depth: how many trailing tokens of encode(prompt) differ from the corresponding prefix of encode(full text), and how healing error grows with that depth. The closest evidence is:
- Vieira et al.'s GPT-2 counterexample.
- Dagan et al.'s N-step healing variant.
- Athiwaratkun et al.'s ablation of backtracking depth (B=1 vs B=3).
- Xu et al.'s finding that token healing sometimes hurts.

### Cited Findings
- **Origin.** Lundberg (with Ribeiro), "The Art of Prompt Design: Prompt Boundaries and Token Healing", Towards Data Science, 2023-05-08, also in the guidance docs. Token healing "backs up" one token and constrains the first generated token to start with the removed text. About 70% of the 10k most common StableLM tokens are prefixes of longer tokens. — [Guidance docs notebook](https://guidance.readthedocs.io/en/stable/example_notebooks/art_of_prompt_design/prompt_boundaries_and_token_healing.html); [TDS article](https://towardsdatascience.com/the-art-of-prompt-design-prompt-boundaries-and-token-healing-3b2448b0be38)
- **Vieira et al.** "Unfortunately, backing up one token is insufficient for the general case". For GPT-2 with the prompt `Hello,␣worl`, healing regenerates `l` and ends up back at `[Hello][,][␣wor][l]`, producing "worlwide". — [arXiv 2412.03719](https://arxiv.org/abs/2412.03719)
- **Dagan, Synnaeve, Rozière** ("Getting the most out of your tokenizer", arXiv 2402.01035, 2024-02-01).
  - They define an N-step variant that backs off "until there does not exist a token in the vocabulary which can cover the observation", and note that it "can therefore lead to different decoding outcomes than the single step backtracking".
  - Empirically, token healing has "very little impact" for Llama and GPT-4 style tokenizers on HumanEval/MBPP.
  - For an "Identity" tokenizer (tokens may cross word boundaries), HumanEval pass@1 goes from 0.1% without healing to 18.8% with it.

  — [arXiv 2402.01035](https://arxiv.org/abs/2402.01035)
- **Athiwaratkun et al.** ("Token Alignment via Character Matching for Subword Completion", AWS; arXiv 2403.08688, 2024-03-13). They backtrack B tokens, with B=3 as the default. B=1 performs "slightly worse than B = 3 with a difference of −3.7% on average", "indicating that B = 1 is less accurate since it may not backtrack" far enough. For SentencePiece tokenizers they suggest choosing B dynamically from word-start markers. — [arXiv 2403.08688](https://arxiv.org/abs/2403.08688)
- **Xu, Liu, Hayase, Choi, Smith** ("Are you going to finish that?", arXiv 2601.23223, 2026-01-30).
  - "While token healing backs off the prompt by exactly one token, in general it is not known in advance how far to back off."
  - On word-aligned prompts that end mid-token, frontier LMs put about 1000× less probability on the correct continuation. Up to 25% of Chinese word boundaries are not token boundaries.
  - Qwen3-32B, exact-match continuation accuracy:

    | Domain | Word-aligned | + token healing | + ByteSampler |
    |---|---|---|---|
    | Chinese | 15.36% | 99.08% | 100% |
    | German | 16.43% | 83.16% (below the 89.45% token-aligned reference, Δ −6.29) | 100% |
    | Code | 5.05% | 94.09% | 100% |

  - Token healing is also negative for German on Llama-3.1-8B (−3.40) and OLMo2-7B (−1.48).

  — [arXiv 2601.23223](https://arxiv.org/abs/2601.23223)
- **Phan et al.** report that the byte-level method "consistently outperform[s] the standard token healing fix" on FIM. — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303)
- **Hayase et al.** classify token healing and its generalizations (Ribeiro 2023; Dagan et al. 2024; Athiwaratkun et al. 2024) as "Backtracking": any tokenizer, not exact, O(1). — [arXiv 2506.14123](https://arxiv.org/abs/2506.14123)
- **Internal project measurement (unpublished, GPT-2).** On 130 English mid-token cuts, token healing gives 2.2 bits per true next byte against 1.4 bits for exact covers; German is 3.1 vs 2.8. 21% of English mid-token cuts have a divergence of two or more tokens between the retokenized prompt and the text's own encoding. On those cuts healing gives 2.9 bits and exact covers 0.5. With a one-token divergence, healing is close to exact (2.0 vs 1.7 English; 3.05 vs 3.02 German). — `/home/user/bytewise/docs/research/log.md` (project's own log, not peer reviewed)

### Inferences
- The published evidence supports the claim that one-token healing fails when the divergence is two or more tokens. It gives no rate, by language or tokenizer, for how often that happens. The project's internal figure (21% of English mid-token cuts for GPT-2) would be new if published. It needs a larger sample and more tokenizers and languages; Chinese, German compounds and code are the hot spots Xu et al. identify.
- Healing can make accuracy worse than the unhealed baseline (German in Xu et al.), so "healing as a safe default" is itself contradicted by the evidence.

### Gaps
- No paper reports the distribution of divergence depth, i.e. how many trailing tokens of encode(prompt) differ from encode(full text), across tokenizers and languages. No paper gives healing error as a function of that depth.
- No study compares N-step healing (Dagan) or B=3 alignment (Athiwaratkun) against exact covers on the same cut set.
