# Multilingual and Unicode issues in LLM tokenization: normalization, byte fallback, unrepresentable bytes, cross-language disparity, and probability evaluation

Research date: 2026-12-16. Scope: 2022 to Dec 2026.

How this was researched. Hugging Face Hub `tokenizer.json` files were downloaded and inspected directly (normalizer field, `byte_fallback` flag, `<0xXX>` byte tokens, and coverage of the 256 GPT-2 byte-to-unicode symbols). Round-trip tests were run with `tokenizers` 0.23.3 (Python). I also used web search.

Network limits. arxiv.org, nature.com, google.github.io and hkunlp.github.io were blocked in this session, so I could not fetch several primary papers. Claims about those papers come from search-result snippets, or from bibliographic knowledge marked **[not fetched]**. Gated repositories could not be read: google/gemma-*, CohereLabs/aya-*, and meta-llama/* (ungated mirrors were used instead: unsloth/gemma-2-2b, unsloth/gemma-3-1b-it, NousResearch/Llama-2-7b-hf, NousResearch/Meta-Llama-3-8B).

## Q1. Which popular tokenizers apply which normalizers, and what problems does normalization cause?

### Takeaway
Most modern byte-level BPE tokenizers do no Unicode normalization: Llama 3, OLMo 2, Mistral-Nemo/Tekken, DeepSeek-V3, Falcon, BLOOM, GPT-2 and Phi-2. Llama 2, Mistral v0.1, Phi-3 and Gemma 2/3 only rewrite spaces. The clear exceptions are:
- **Qwen2.5/Qwen3** and **GPT-NeoX/Pythia**, which apply NFC;
- **T5/mT5** and **XGLM**, which apply SentencePiece's precompiled `nmt_nfkc` charsmap (NFKC plus whitespace collapsing).

With these normalizers, `decode(encode(x)) != x`. The model's probability is really the probability of normalize(x), not of x. For decomposed (NFD) Korean or Vietnamese, the NFC tokenizers silently score the composed form. The non-normalizing tokenizers instead score a much longer and rarer jamo or combining-mark sequence: 12x more tokens for Korean under Llama 3.

### Cited findings

Normalizer survey. The `normalizer` field was read directly from each `tokenizer.json`, under `https://huggingface.co/<repo>/resolve/main/tokenizer.json`:

| Tokenizer | Normalizer | Byte fallback |
|---|---|---|
| Qwen2.5-7B | `{"type":"NFC"}` | false (byte-level BPE) |
| Qwen3-8B | `{"type":"NFC"}` | false (byte-level BPE) |
| EleutherAI/pythia-160m (GPT-NeoX-20B tokenizer) | `{"type":"NFC"}` | n/a (byte-level BPE) |
| google-t5/t5-small | `Precompiled` charsmap (316,720-char base64 blob) | none (Unigram, 32,100 vocabulary) |
| facebook/xglm-564M | `Sequence[Precompiled, Replace(" {2,}" -> " ")]` | none (Unigram, 256,008 vocabulary) |
| Llama-2-7b | `Sequence[Prepend("▁"), Replace(" " -> "▁")]`, whitespace only | true, 256 `<0xXX>` tokens |
| Meta-Llama-3-8B | `null` | byte-level BPE, 128,000 vocabulary |
| Mistral-7B-v0.1 | `null` | true, 256 `<0xXX>` tokens |
| Mistral-Nemo-Base-2407 | `null` | byte-level BPE |
| Phi-3-mini | Prepend + Replace, whitespace only | true |
| Gemma 2 and Gemma 3 | `Replace(" " -> "▁")` only | true |
| DeepSeek-V3 | empty `Sequence[]` | byte-level BPE |
| OLMo-2-1124-7B | `null` | byte-level BPE |
| Falcon-7B | `null` | byte-level BPE |
| BLOOM | `null` | byte-level BPE |
| GPT-2 | `null` | byte-level BPE |
| Phi-2 | `null` | byte-level BPE |

Sources for the table: [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B/resolve/main/tokenizer.json); [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/resolve/main/tokenizer.json); [Pythia](https://huggingface.co/EleutherAI/pythia-160m/resolve/main/tokenizer.json); [T5](https://huggingface.co/google-t5/t5-small/resolve/main/tokenizer.json); [XGLM](https://huggingface.co/facebook/xglm-564M/resolve/main/tokenizer.json); [Llama 2](https://huggingface.co/NousResearch/Llama-2-7b-hf/resolve/main/tokenizer.json); [Llama 3](https://huggingface.co/NousResearch/Meta-Llama-3-8B/resolve/main/tokenizer.json); [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-v0.1/resolve/main/tokenizer.json); [Mistral-Nemo](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407/resolve/main/tokenizer.json); [Phi-3](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/resolve/main/tokenizer.json); [Gemma 2 (mirror)](https://huggingface.co/unsloth/gemma-2-2b/resolve/main/tokenizer.json); [Gemma 3 (mirror)](https://huggingface.co/unsloth/gemma-3-1b-it/resolve/main/tokenizer.json); [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/main/tokenizer.json); [OLMo 2](https://huggingface.co/allenai/OLMo-2-1124-7B/resolve/main/tokenizer.json); [Falcon](https://huggingface.co/tiiuae/falcon-7b/resolve/main/tokenizer.json); [BLOOM](https://huggingface.co/bigscience/bloom/resolve/main/tokenizer.json); [GPT-2](https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json); [Phi-2](https://huggingface.co/microsoft/phi-2/resolve/main/tokenizer.json).

SentencePiece's own documentation and paper:
- The default rule `nmt_nfkc` is "NFKC normalization with some additional normalization around spaces". Other built-in rules are `nfkc`, `nmt_nfkc_cf` and `nfkc_cf` (case-folded variants), and `identity`, which leaves raw text unchanged. — [SentencePiece normalization doc (search-snippet summary; page fetch blocked)](https://google.github.io/sentencepiece/doc/normalization/); [Debian copy of normalization.md](https://sources.debian.org/src/sentencepiece/0.2.1-2/doc/normalization.md)
- The same doc says SentencePiece "does not implement the entirety of Unicode NFKC normalization" because of algorithm limitations. It points to `diff -u data/nfkc.tsv data/nmt_nfkc.tsv` to see the differences, so the precompiled charsmap is "NFKC-like", not true NFKC. — [SentencePiece normalization doc (search-snippet)](https://google.github.io/sentencepiece/doc/normalization/)
- The SentencePiece paper (Kudo and Richardson, EMNLP 2018 demo) states that decoding inverts encoding of normalized text: Decode(Encode(Normalize(text))) = Normalize(text). Decoding therefore cannot recover the raw input when the normalizer is not the identity. — [SentencePiece paper, ACL Anthology D18-2012](https://preview.aclanthology.org/fix_video/D18-2012.pdf)

Round-trip tests (`tokenizers` 0.23.3, my own run):
- **Qwen2.5 (NFC).** NFD inputs decode to NFC, not to the input:
  - NFD "한국어" (8 code points, jamo) produced the same 3 tokens as NFC and decoded to the 3-code-point NFC string.
  - NFD "Tiếng Việt" and NFD "café" also decoded to their NFC forms.
  - Pythia (GPT-NeoX tokenizer, NFC) behaves the same way.
  - Source: tokenizer files above (my own test).
- **T5 (precompiled `nmt_nfkc`, English-centric vocabulary, no byte fallback).** These inputs are lossy:
  - "ﬁle ①２" decodes to "file 12" (NFKC folds the ligature, the circled digit and the fullwidth digit).
  - "a  b" (two spaces) decodes to "a b".
  - "{x}" decodes to "x", because `{` and `}` are `<unk>`.
  - "Tiếng" decodes to "Ting", because "ế" is `<unk>`.
  - Halfwidth "ｶﾀｶﾅ" is normalized to fullwidth "カタカナ", which is `<unk>` and decodes to "".
  - Korean, Arabic, Hindi, tab and control characters all fail to round-trip.
  - Source: [T5 tokenizer.json](https://huggingface.co/google-t5/t5-small/resolve/main/tokenizer.json) (my own test).
- **XGLM (precompiled map plus space collapsing).**
  - NFC Korean, NFC Vietnamese, Arabic and Hindi round-trip.
  - NFD Korean, NFD Vietnamese, compatibility characters, tab, double spaces and control characters do not. Their decoded output differed from both the input and its NFC form.
  - The ligature "ﬁ" and the character "①" are not in its vocabulary, but the Korean compatibility jamo "ㅎ" is.
  - Source: [XGLM tokenizer.json](https://huggingface.co/facebook/xglm-564M/resolve/main/tokenizer.json) (my own test).
- **Llama 2, Llama 3, Gemma 2.** No Unicode normalizer, so every sample round-tripped exactly, but token counts grow a lot for NFD input:

  | Text | Llama 3 | Llama 2 | Gemma 2 |
  |---|---|---|---|
  | "한국어", NFC | 2 tokens | 4 | 2 |
  | "한국어", NFD | 24 tokens | 25 | 8 |
  | "Tiếng Việt", NFC | 4 tokens | 6 | 3 |
  | "Tiếng Việt", NFD | 9 tokens | 9 | 7 |

  Source: tokenizer files above (my own test).
- UAX #15 defines NFC, NFD, NFKC and NFKD. The compatibility forms (NFKC/NFKD) are lossy by design: they fold ligatures, fullwidth forms and circled numbers, and can change meaning. NFC and NFD are canonical-equivalence-preserving but still change the code points and bytes. — [UAX #15, Unicode Normalization Forms](https://www.unicode.org/reports/tr15/) [not fetched; standard reference]

### Inferences
- For a byte-level evaluator, three regimes exist:
  1. **No normalizer** (Llama 3, DeepSeek-V3, OLMo, Mistral-Nemo, Gemma, Llama 2). The tokenizer is a bijection on valid UTF-8, if all bytes are covered (see Q5). Exact byte-level probabilities of the literal input are well-defined.
  2. **NFC** (Qwen, GPT-NeoX/Pythia). The model only ever sees NFC text, so canonically non-NFC byte strings are outside the image of decode. Strictly, p(x) = 0 for any x != NFC(x), unless one defines the evaluated string as NFC(x). An evaluator must either declare "probability of NFC(x)" or treat the normalizer as a deterministic many-to-one channel and report that.
  3. **NFKC-like charsmaps** (T5, mT5, XGLM, and other SentencePiece `nmt_nfkc` models). These are many-to-one maps that also collapse whitespace. Probabilities of raw text are not defined. Only probabilities of the normalized text are, and offsets map back non-trivially.
- For non-normalizing tokenizers, an NFD Korean or Vietnamese text is a legitimate but very unusual byte string. Its likelihood (bits per byte) will be far worse than that of the canonically equivalent NFC text. Per-byte evaluation should therefore report the normalization form of the evaluation data, or normalize to NFC before scoring.
- Neither normalizing (Qwen) nor non-normalizing (Llama 3) behaviour is "correct". They answer different questions: the probability of the canonical-equivalence class, versus the probability of the exact byte string.

### Gaps
- I could not read the Gemma (google/), Aya and official meta-llama `tokenizer.json` files directly because they are gated. The mirrors used are assumed identical.
- I did not inspect mT5 or Mistral's Tekken `tekken.json` format (mT5 has no `tokenizer.json` on the main branch).
- I did not find a GitHub issue that systematically documents Qwen's NFC causing user-visible decode mismatches. The behaviour is reproducible locally (above), but I found no write-up.
- I found no primary-source list of which SentencePiece-based LLMs (for example Llama 1/2 and Gemma) use `identity` normalization in their `.model` protos, beyond what the HF conversion shows.

## Q2. What research measures tokenization disparity, and what does it imply for per-token versus per-byte evaluation?

### Takeaway
Since 2023 it has been well established that the same content costs up to about 15x more tokens in some languages than in English. This creates price, context-length and quality penalties, especially for non-Latin scripts, and it holds even for tokenizers built for multilingual use. Per-token metrics (perplexity per token, cost per token) are therefore not comparable across languages or tokenizers. Normalizing by bytes or characters, or by content via parallel text, is the standard fix. Even per-byte metrics still differ across languages, because UTF-8 byte lengths differ by script (1 to 3 bytes per character).

### Cited findings

Petrov, La Malfa, Torr and Bibi, "Language Model Tokenizers Introduce Unfairness Between Languages" (NeurIPS 2023; arXiv May 2023, v2 Oct 2023). [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/74bb24dca8334adce292883b4b651eda-Abstract.html); [arXiv 2305.15425](https://arxiv.org/abs/2305.15425)
- Defines the "tokenization premium" as |t(s_A)|/|t(s_B)| on parallel FLORES-200 sentences.
- Finds length differences of up to 15x across languages. The disparity persists across all 17 tokenizers evaluated, including ones intentionally trained to be multilingual.
- Notes Arabic users would pay about 3x English for the same task under per-token billing.
- Recommends multilingually fair tokenizers.

Ahia, Kumar, Gonen, Kasai, Mortensen, Smith and Tsvetkov, "Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models" (EMNLP 2023, pp. 9904–9923). [ACL Anthology 2023.emnlp-main.614](https://aclanthology.org/2023.emnlp-main.614); [arXiv 2305.13707](https://arxiv.org/pdf/2305.13707)
- Studies OpenAI APIs on 22 typologically diverse languages.
- Finds that speakers of many supported languages are overcharged while getting poorer results, and that these speakers are often in regions where the APIs are less affordable.

Foroutan, Meister et al., "Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization" (arXiv Aug 2025; listed as ACL 2026). [arXiv 2508.04796](https://arxiv.org/abs/2508.04796v1); [Microsoft Research page](https://www.microsoft.com/en-us/research/publication/parity-aware-byte-pair-encoding-improving-cross-lingual-fairness-in-tokenization/)
- Calls the disparity a "tokenization tax" on underrepresented languages.
- Changes BPE so that each merge maximizes the compression gain of the worst-compressed language.
- Reports an 89% reduction in the Gini tokenizer-inequality coefficient, with downstream performance matched across 12 multilingual benchmarks. These are the authors' own numbers; I did not verify them independently.

Further work:
- 2025–2026 papers continue this line, for example "Equity with Efficiency: An Empirical Study of Tokenizers for Multilingual LLMs" ([arXiv 2606.15044](https://arxiv.org/pdf/2606.15044)) and IPA/phoneme-based multilingual tokenization ([arXiv 2606.20993](https://arxiv.org/pdf/2606.20993)). I only saw search snippets, not the content.
- "BPE Stays on SCRIPT" (May 2025) reports that common pretokenizers separate diacritics/matras from their base characters in Tamil, Sinhala and Hindi. It proposes grapheme- or script-aware encoding instead of code points. — [arXiv 2505.24689](https://arxiv.org/html/2505.24689v1)
- Korean-specific work:
  - extending TinyLlama's tokenizer for Korean, which yields fewer, larger Korean pieces ([Seo et al. 2025, arXiv 2502.12560](https://arxiv.org/html/2502.12560v1));
  - jamo-level subword methods, for example JamoPair Encoding, which reduces about 11,172 syllables to about 100 sub-units ([Moon and Okazaki, LREC 2020](https://preview.aclanthology.org/fix_video/2020.lrec-1.429.pdf); [Moon thesis 2025](https://t2r2.star.titech.ac.jp/rrws/file/CTT100929488/ATD100000413/));
  - Thunder-Tok (minimizing tokens per word for Korean, [arXiv 2506.15138](https://arxiv.org/html/2506.15138v1)).

My own token counts for the same short phrase:
- Falcon-7B uses 9 tokens for "한국어" against 2 for Llama 3.
- Hindi "हिन्दी" takes 11 tokens on Falcon, 1 on BLOOM, 4 on Llama 3 and 6 on Qwen2.5.
- These show how strongly the cost of a script depends on the tokenizer's training mix.
- Source: tokenizer files in Q1 (my own test).

Related work [not fetched; bibliographic knowledge]:
- Rust et al., "How Good is Your Tokenizer?" (ACL 2021) introduced fertility and continued-word metrics for multilingual tokenizers.
- Limisiewicz et al., "MYTE: Morphology-Driven Byte Encoding" (ACL 2024, arXiv 2403.10691) proposes a UTF-8 alternative that equalizes byte lengths across languages. It targets the fact that UTF-8 itself charges non-Latin scripts 2–3 bytes per character.

### Inferences
- **Per-token metrics** (token-level perplexity, cross-entropy per token) are not comparable across tokenizers or languages. A tokenizer that splits Hindi into many tokens gets lower per-token perplexity for free.
- **Bits per byte (BPB)** or bits per character removes the tokenizer from the denominator, so it is the right tokenizer-agnostic metric for one string.
- BPB still depends on the encoding. UTF-8 Devanagari, Hangul and CJK use 3 bytes per character, Arabic and Cyrillic 2, Latin mostly 1. So cross-language comparisons should use parallel data, with total bits per parallel sentence, or "bits per English-equivalent byte" (the premium idea applied to information content).
- Normalization interacts with this. An NFD string has more bytes than its NFC form: "한글" is 6 bytes in NFC and 18 in NFD. Per-byte metrics on NFD data look artificially good per byte, but bad in total bits, under non-normalizing models.
- Exact byte-level conversion (Q4) is what makes BPB a true likelihood rather than a tokenization-dependent approximation.

### Gaps
- I could not fetch the 2026 papers, so their exact metrics and conclusions are unverified.
- I found no study that measures the "premium" in bits (information-theoretic cost) rather than token counts, for large multilingual models with exact byte marginalization.

## Q3. How common is decomposed (NFD) Unicode text in the wild?

### Takeaway
I found no large-scale measurement of the share of NFD text in web corpora or on macOS file systems. The evidence is qualitative but consistent: macOS (HFS+, and APFS through Finder and the frameworks) produces NFD filenames, and many 2024–2026 bug reports concern Korean jamo "scattering" when these names reach Windows, Linux tools, search indexes or zip files. Web text is predominantly NFC, because W3C guidance and most input methods emit NFC, but I found no quantified source for this.

### Cited findings
- macOS uses NFD for filenames (HFS+ and APFS), while Windows Explorer uses NFC. Receiving apps therefore have to normalize on arrival.
  - LocalSend issue #3676: Korean filenames from macOS show jamo separation on Windows. — [LocalSend issue #3676](https://github.com/localsend/localsend/issues/3676)
  - The fix normalizes to NFC on receive and calls macOS "the outlier (HFS+/APFS uses NFD internally)". — [LocalSend PR #3683](https://github.com/localsend/localsend/pull/3683)
- A hands-on 2025/2026 test on APFS (macOS 26.6) reports NFD names on disk for both "café" and "한글". NFD "한글" is 18 bytes against 6 in NFC. — [DEV Community: NFC vs NFD, Mac files and zips](https://dev.to/tlaboratory/nfc-vs-nfd-unicode-normalization-mac-files-and-zips-5hmo)
- The findr project reports that name searches miss about 74–97% of Korean-named files on macOS because names are stored in NFD and queries in NFC. This is a single project's observation and has not been independently verified. — [findr issue #12](https://github.com/quantumaikr/findr/issues/12)
- Other NFD Hangul rendering and measuring bugs:
  - cmux renders NFD Korean filenames as unrelated symbols. — [cmux issue #12753](https://github.com/manaflow-ai/cmux/issues/12753)
  - frename truncates NFD Japanese and Korean names early, because fonts lack conjoining-jamo metrics. — [frename issue #551](https://github.com/Zelenov/frename/issues/551); [frename issue #573](https://github.com/Zelenov/frename/issues/573)
- A dedicated tool exists to fix macOS NFD Korean in text, filenames and git `user.name`, which suggests NFD leaks into git metadata and text, not just filenames. — [nkcroft/unorm](https://github.com/nkcroft/unorm)
- UAX #15 notes that NFC is the form generally recommended for interchange on the web. — [UAX #15](https://www.unicode.org/reports/tr15/) [not fetched; standard reference]

### Inferences
- NFD text enters LM inputs mainly through filenames and paths: code repositories, zip archives, logs, and agent tool outputs on macOS. Text copied from file managers, and data scraped from Mac-created archives, are further routes.
- These are exactly the contexts where agents and code models score or generate text. A byte-exact evaluator should therefore expect occasional NFD Hangul, Japanese kana with dakuten, and Latin or Vietnamese with combining marks.
- Vietnamese is a notable risk. Several Vietnamese input methods and legacy encodings can emit decomposed tone marks (combining characters). I found no primary measurement of this in this session, so the claim is unverified.

### Gaps
- No corpus-level statistic was found for the share of NFD or non-NFC text in Common Crawl, FineWeb, mC4 or similar web corpora. A direct measurement would be needed: for example, count `unicodedata.is_normalized('NFC', doc)` over a FineWeb-2 sample, per language.
- There was no primary source on Vietnamese IME decomposition rates, and no Apple primary documentation fetched on APFS normalization behaviour (APFS is normalization-insensitive but preserving; HFS+ forces NFD). This should be verified against Apple's File System Programming Guide or APFS reference.

## Q4. Tokenizer-free and byte-level models: status as of 2026, and do they make byte-level conversion of tokenized models unnecessary?

### Takeaway
By late 2025 and 2026, byte-level models have reached rough parity with subword models at 1B–8B scale: BLT (Dec 2024), EvaByte (early 2025), H-Net (Jul 2025), Bolmo (Dec 2025) and "byteified" or retrofitted models (2026). Several, such as Bolmo and retrofitting, are built by converting subword models. However:
- frontier and most deployed open models remain subword-tokenized;
- byte models mostly still trail their source subword models on many benchmarks;
- batched inference for dynamic-patch models is immature.

Exact byte-level probabilities from existing tokenized models (Phan et al., ICLR 2025; Vieira et al., ICML 2025) therefore remain necessary to evaluate and ensemble the deployed tokenized models on a byte-level footing. Byte models reduce that need for new models but do not remove it.

### Cited findings

Bolmo (Ai2 with Cambridge, UW and Edinburgh; Minixhofer, Murray, Limisiewicz, Korhonen, Zettlemoyer, Smith, Ponti, Soldaini, Hofmann; arXiv 2512.15586, Dec 2025). [HF paper page](https://huggingface.co/papers/2512.15586)
- "Byteifies" existing subword models: Bolmo 7B starts from Olmo 3 7B, Bolmo 1B from OLMo 2 1B.
- Training is two-stage: 9.8B tokens to distill, with the global model frozen, then 39.3B tokens end-to-end. The authors put this at under 1% of pretraining.
- Bolmo 7B is the best publicly known byte model in every category of the paper's suite, but generally below Olmo 3 7B. It is much better on character understanding (75.1 against 56.0) and worse on math and multiple-choice STEM.
- Bolmo 1B slightly trails BLT 1B and beats H-Net.
- Inference runs at about 125 bytes/s, against about 150 for the subword model at equal compression.
- Stated limitations: a remaining gap to the source model, an imperfect non-causal boundary predictor, and unoptimized batched inference.

EvaByte (HKU NLP, early 2025):
- Claims to be "the first open-source byte-level model without tokenization that yet matches the performance of modern tokenizer-based LMs".
- Reports 5–10x faster decoding than vanilla byte architectures.
- Source: [EvaByte blog (search snippet; fetch blocked)](https://hkunlp.github.io/blog/2025/evabyte/). From bibliographic knowledge [not fetched]: a 6.5B model trained on about 0.5T tokens, released Jan 2025.

Byte Latent Transformer (BLT; Pagnoni et al., Meta, arXiv 2412.09871, Dec 2024; ACL 2025):
- Uses entropy-based dynamic byte patching from a small auxiliary byte LM.
- Reported as the first tokenizer-free architecture to match tokenization-based models at scale.
- The EvaByte authors note that BLT needs the auxiliary entropy model to be retrained or swapped.
- Sources: [search snippets incl. ACL 2025 long 453](https://aclanthology.org/2025.acl-long.453.pdf); BLT arXiv 2412.09871 [not fetched].

H-Net (Hwang, Wang, Gu; CMU/Cartesia; arXiv 2507.07955, Jul 2025):
- Learns chunk boundaries end to end with dynamic chunking.
- A secondary source says a 1-stage H-Net matched a strong BPE Transformer at about 1B parameters. — [Substack, secondary](https://bretkerr.substack.com/p/the-last-hand-built-layer); [Bolmo comparison](https://huggingface.co/papers/2512.15586)

2026 work found by search but not readable here:
- A Nature article, "Retrofitting language models to operate over bytes". The snippet says it groups BLT, H-Net and DTP as "latent tokenizer language models". — [Nature s41586-026-11111-4](https://www.nature.com/articles/s41586-026-11111-4) [fetch blocked; content unverified]
- "Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation" (arXiv 2610.05978, Oct 2026). Argues flat byte Transformers learn local abstractions internally. — [arXiv 2610.05978](https://arxiv.org/pdf/2610.05978) [fetch blocked]
- Aleph Alpha "TFree-HAT" converted Llama 3.1 to tokenizer-free models, per a secondary Substack only; unverified. — [Substack](https://bretkerr.substack.com/p/the-last-hand-built-layer)
- MrT5, a dynamic token-merging variant of ByT5. — [arXiv 2410.20771](https://arxiv.org/pdf/2410.20771)

Earlier byte and character models [not fetched; bibliographic knowledge]:
- ByT5 (Xue et al., TACL 2022, arXiv 2105.13626): byte-level mT5 variant, robust to noise and spelling, slower.
- CANINE (Clark et al., TACL 2022, arXiv 2103.06874): character/code-point encoder with downsampling.
- MegaByte (Yu et al., NeurIPS 2023, arXiv 2305.07185): multiscale patch transformer.
- MambaByte (Wang et al., COLM 2024, arXiv 2401.13660): token-free selective state space model.
- SpaceByte (Slagle, NeurIPS 2024, arXiv 2404.14408): patches split at space-like bytes. This is a known weakness for scripts without spaces, such as CJK and Thai.

Converting tokenized models to byte probabilities:
- Phan et al., "Exact Byte-Level Probabilities from Tokenized Language Models for FIM-Tasks and Model Ensembles" (ICLR 2025; arXiv 2410.09303). [ICLR 2025 poster](https://iclr.cc/virtual/2025/poster/27677); [paper PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/5ed5c3c846f684a54975ad7a2525199f-Paper-Conference.pdf)
  - Defines "tokenization bias" and a Byte-Token Representation Lemma.
  - Gives exact next-byte probabilities at inference time with no retraining, at O(1) model runs.
  - Reports 18% better FIM results against tokenized models with the same cross-entropy.
  - Applies the method to fill-in-the-middle tasks and ensembles.
- Vieira, LeBrun, Giulianelli, ..., Cotterell, O'Donnell, "From Language Models over Tokens to Language Models over Characters" (ICML 2025; arXiv 2412.03719). [ar5iv](https://ar5iv.labs.arxiv.org/html/2412.03719); [NSF PAR copy](https://par.nsf.gov//servlets/purl/10631863)
  - Gives exact and approximate algorithms for character-level conditional probabilities, which addresses the prompt-boundary problem.
  - Reports accurate approximations with small compute budgets, and better bits per byte.
- A 2026 cross-tokenizer distillation paper builds on both, computing byte-sequence probability as a sum over all token coverings. — [arXiv 2604.07466](https://arxiv.org/pdf/2604.07466) [snippet only]

### Inferences
- Byte-level conversion of tokenized models remains useful in 2026 for four reasons:
  1. Deployed frontier and open-weight models are still overwhelmingly subword-based: Llama, Qwen, DeepSeek, Gemma and Mistral all ship BPE or SentencePiece tokenizers (Q1).
  2. Fair cross-model comparison (BPB) and ensembling across tokenizers need a common byte interface.
  3. Byte models built by byteification (Bolmo) inherit their source model's training distribution, normalization assumptions included. Comparing them to their source requires exact byte probabilities from the source.
  4. Normalizing tokenizers (Qwen NFC, T5 NFKC) cannot be made byte-exact by marginalization alone. The normalizer's many-to-one map must be handled explicitly. Byte-native models have no such issue unless their training data was normalized.
- Byte-native models also do not remove multilingual disparity. UTF-8 still costs 3 bytes per character for Indic, Hangul and CJK. Dynamic patching (BLT, H-Net) can compensate, but space-based patching (SpaceByte) is biased against scripts without spaces.

### Gaps
- I could not verify the 2026 Nature article, arXiv 2610.05978, or the TFree-HAT claims.
- I found no 2026 evidence of a frontier-scale (>70B) byte-native model trained from scratch being released.
- Multilingual-specific evaluations of BLT, H-Net and Bolmo (for example premium-style parity in bytes per patch per language) were not found in what I could access.

## Q5. Which models have bytes their vocabulary cannot produce, and is this documented?

### Takeaway
Yes, several popular byte-level BPE tokenizers lack some of the 256 base byte symbols:
- **Falcon-7B** is missing 28 bytes, including 14 C0 control bytes that are valid UTF-8 (0x03–0x05, 0x0B, 0x11, 0x13–0x17, 0x19, 0x1C–0x1E).
- **BLOOM** is missing 0x0B (vertical tab).
- **Pythia/GPT-NeoX** is missing only bytes that never occur in valid UTF-8 (0xC0, 0xC1, 0xF5–0xFF).

Characters made of missing bytes are silently dropped by the HF `tokenizers` encoder, so those strings get no probability. T5-style SentencePiece models without byte fallback map whole characters, including `{`, `}`, Korean and Vietnamese "ế", to `<unk>`.

I found no documentation of the byte gaps. They are discoverable only by inspecting vocabularies.

### Cited findings

My own check against the GPT-2 bytes-to-unicode alphabet:

| Tokenizer | Missing byte symbols |
|---|---|
| Falcon-7B | 28: 0x03, 0x04, 0x05, 0x0B, 0x11, 0x13, 0x14, 0x15, 0x16, 0x17, 0x19, 0x1C, 0x1D, 0x1E, 0xC0, 0xC1, 0xF2, 0xF5–0xFF |
| BLOOM | 14: 0x0B, 0xC0, 0xC1, 0xF5–0xFF |
| Pythia-160m (GPT-NeoX-20B) | 13: 0xC0, 0xC1, 0xF5–0xFF |
| GPT-2, Llama 3, Qwen2.5, Qwen3, DeepSeek-V3, OLMo 2, Mistral-Nemo, Phi-2 | none |

Sources: [Falcon tokenizer.json](https://huggingface.co/tiiuae/falcon-7b/resolve/main/tokenizer.json); [BLOOM tokenizer.json](https://huggingface.co/bigscience/bloom/resolve/main/tokenizer.json); [Pythia tokenizer.json](https://huggingface.co/EleutherAI/pythia-160m/resolve/main/tokenizer.json); other files as in Q1.

Round-trip test on "a\x0bb\x03c" (`tokenizers` 0.23.3):
- Falcon and BLOOM fail. Falcon gives 3 tokens and BLOOM 4, so characters were dropped without error.
- Llama 3, Qwen, Pythia, Llama 2 and Gemma round-trip it.

SentencePiece byte fallback:
- Llama 2, Mistral 7B v0.1, Phi-3 and Gemma 3 each have all 256 `<0xXX>` tokens with `byte_fallback: true`.
- Gemma 2 (unsloth mirror) has 255. `<0x09>` is absent, but tab exists as a normal token "\t", so tab is still representable.
- Source: [Gemma 2 mirror](https://huggingface.co/unsloth/gemma-2-2b/resolve/main/tokenizer.json) (my own test).

No byte fallback:
- T5 and XGLM (Unigram, no byte fallback) map out-of-vocabulary characters to `<unk>`.
- T5's vocabulary lacks `{`, `}`, `~`, `\`, Hangul, "ế" and "中".
- XGLM covers Hangul syllables, CJK and Vietnamese, but lacks "ﬁ" and "①" (these are normally removed by NFKC first) and many control characters.
- Source: [T5](https://huggingface.co/google-t5/t5-small/resolve/main/tokenizer.json), [XGLM](https://huggingface.co/facebook/xglm-564M/resolve/main/tokenizer.json) (my own test).

The SentencePiece issue tracker documents a related but distinct problem: multiple tokens with identical decoded strings, which creates ambiguity in decode. — [google/sentencepiece issue #881](https://www.github.com/google/sentencepiece/issues/881)

### Inferences
- **Missing 0xC0, 0xC1, 0xF5–0xFF** (Pythia, BLOOM, Falcon) only matters for invalid UTF-8 input. These models cannot produce arbitrary byte strings, so a byte-level LM derived from them should put zero mass on those bytes. That should be documented as a support restriction, not a bug.
- **Falcon's missing C0 controls and 0x0B** are real gaps for valid text, such as terminal and log output and text containing vertical tabs. Their probability is exactly zero under a faithful byte-level conversion.
- 0xF2 is a valid UTF-8 lead byte, but only for U+80000–U+BFFFF (unassigned planes 8–11), so Falcon's gap there is harmless in practice.
- An evaluator should check the byte alphabet of each tokenizer at load time and report "unrepresentable bytes".
- HF `tokenizers` drops such characters silently during encoding. Naive scoring through `encode()` therefore reports a probability for a different, shorter string. This is a correctness hazard for any per-byte evaluation harness.

### Gaps
- I found no model card, paper or GitHub issue documenting the missing byte symbols in Falcon or BLOOM. That absence is itself a finding, but it is not exhaustive.
- I did not check Falcon 2/3, Mistral Tekken (tekken.json), Gemma official files, Command-R/Aya (gated), Yi, InternLM or Baichuan for byte coverage.
- I did not determine how mT5 and ByT5 handle invalid UTF-8: ByT5 should cover all 256 bytes by construction, but this was not verified here.
