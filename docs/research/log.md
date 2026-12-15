# Research log

Dated notes on findings, dead ends and decisions, newest last.

## Gap

Exact byte-level conditioning for tokenized LMs exists for byte-level BPE
(ByteSampler, 2506.14123; genlm-bytes, 2603.05193), and canonicality of BPE
is characterized pairwise (2506.07956). 2601.23223 measures the damage of the
prompt-boundary problem: up to ~1000× probability distortion and up to 25%
of Chinese word boundaries falling inside tokens. No exact method covered
SentencePiece Unigram, real multi-stage pretokenizers, or byte fallback.

## Covers

* Prefix-closedness is the property that makes covers enumerable from the
  open piece alone. BPE (merges only) has it; Unigram has it by Viterbi
  optimal substructure; `ignore_merges` breaks it only through whole-piece
  tokens, which are added separately.
* The pairwise BPE check (merge table lookups at the junction) is wrong for
  byte-fallback tokens: `[<E2>, <96>, <81>]` passes the local check but is not
  canonical. Byte-fallback sequences now go through full re-encoding.
* Streaming pretokenization needs an *anchor*: the start of the earliest
  piece whose boundary depended on the continuation. Without it, a cover
  over "a\xC3" lost 0.2% of its mass: the hypothesis "a is closed and é
  follows" assumed the closed piece could not grow.

## Real tokenizers

* BLOOM and SmolLM2 vocabularies omit base tokens for bytes that never occur
  in their training data (0xC0, 0xC1, 0xF5..=0xFF and a few control bytes).
  The reference implementation drops such bytes; we do the same, and covers
  give prefixes that contain them probability 0.
* Streaming splits stay small: at most 4 hypotheses per prefix across all 10
  tokenizers, about 2 on average.

## Experiments

* GPT-2, next byte after a prompt cut mid-token: naive tokenization gives
  7.7 (en), 8.2 (de), 8.7 (fr) bits; exact covers give 1.4, 2.8, 2.7 bits.
* At true token boundaries naive is slightly better (1.05 vs 1.41 bits on
  English). The naive prompt implicitly knows the boundary is a token
  boundary, information an application with an arbitrary prompt does not
  have.
* Token healing (back off one token) recovers much of the loss but not all:
  2.4 bits vs 1.3 exact on 20 English mid-token cuts. One token of backoff
  misses canonical encodings whose last token starts before the prompt's
  last token does; how often that is the cause is still to be measured.
