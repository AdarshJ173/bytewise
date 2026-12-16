# Exact covers for every tokenizer family

This note covers the theory behind `bytewise::cover`: how to compute the
exact set of token sequences that can begin a string with a given byte
prefix. The tokenizer can be any HuggingFace `tokenizer.json` with a BPE or
Unigram model, a regex or Metaspace pretokenizer, normalizers, and added
tokens.

## 1. Problem

A tokenizer maps text `s` to a token sequence `E(s)`. A language model `q`
gives probabilities to token sequences. Applications want probabilities over
*bytes*:

* `P(s starts with p)` for a byte string `p` (prompt scoring, constrained
  decoding, comparing models with different tokenizers);
* `P(next byte = b | p)` (byte-level sampling: no "prompt boundary problem").

Tokenizing the prompt `p` and conditioning on `E(p)` is wrong whenever the
canonical encoding of the full text does not start with `E(p)`. Example: in
GPT-2, `E("Hello wor")` ends in `" wor"`, but texts that continue
`"Hello world"` use the single token `" world"`, which the model has learned
never follows `" wor"`. The resulting distortion is large. Recent
measurements (arXiv 2601.23223) find frontier models assign about 1000× less
probability to the right continuation when a prompt ends mid-token, and up to
25% of Chinese word boundaries do not align with token boundaries.

## 2. Covers

For `p` and a string `s` that starts with `p`, the *minimal covering prefix*
of `E(s)` is its shortest prefix whose decoded bytes reach the end of `p`.
The **cover** `C(p)` is the set of minimal covering prefixes over all such
`s`.

*Lemma 1 (partition).* `C(p)` is prefix-free, and every `s ⊒ p` has exactly
one minimal covering prefix in `C(p)`.

*Proof.* If `t ∈ C(p)` were a proper prefix of `t' ∈ C(p)`, the tokens of
`t'` before its last one would already cover `p`, so `t'` would not be
minimal. ∎

Therefore, if `q` puts mass only on canonical encodings,

```
P(s ⊒ p) = Σ_{t ∈ C(p)} q(sequence starts with t).
```

Each term is a product of next-token probabilities along `t`. Sequences that
share all but their last token share one model call. `bytewise` stores a
cover as *branches* `(context, {last tokens})`.

Extra elements of `C(p)` that no canonical encoding uses ("non-canonical
leaves") add only the mass `q` wrongly puts on non-canonical sequences.
Missing elements lose real mass. So we want an exact cover: no missing
elements, and as few extra ones as possible.

## 3. Prefix-closed segmenters

A segmenter `E` is **prefix-closed** if every prefix of an encoding is the
encoding of the text it covers: `E(s)[..k] = E(decode(E(s)[..k]))`.

*Theorem 2 (open-piece cover).* Let `E` be prefix-closed, and let `u` be a
non-empty byte string that may be continued by any `x`. The minimal covering
prefixes of `E(u·x)` (covering `u`), over all `x`, are exactly

```
{ E(u[..i]) · [t] : 0 ≤ i < |u|, surface(t) starts with u[i..],
                    E(u[..i] · surface(t)) = E(u[..i]) · [t] }.
```

*Proof.* (⊆) Let `[t₁…t_m]` be the minimal covering prefix of `E(u·x)`, and
let `i` be the length of `decode(t₁…t_{m−1})`, so `i < |u|`. Prefix-closure
gives `t₁…t_{m−1} = E(u[..i])`. Since `t_m` covers the rest of `u`,
`surface(t_m)` starts with `u[i..]`. Prefix-closure applied to
`[t₁…t_m]` gives the equation. (⊇) For such `(i, t)`, take
`x = surface(t)[|u|−i..]`. Then `E(u·x) = E(u[..i])·[t]`, and the minimal
covering prefix is all of it because `E(u[..i])` covers fewer than `|u|`
bytes. ∎

Only `i ≥ |u| − max_token_len` matter, so there are at most `max_token_len`
bases. Each base needs one trie walk over the tokens that extend `u[i..]`.

### 3.1 Which models are prefix-closed

* **BPE (merges only).** Every prefix of a BPE encoding is the encoding of
  its text. Merges that cross the cut are never applied, because the merged
  token would span the cut. A known result (Berglund et al.; Vieira et al.,
  2506.07956) is that canonicality is *local*: a token sequence is canonical
  iff every token is, and every adjacent pair is. This turns the check in
  Theorem 2 into `E(surface(last(base)) · surface(t)) = [last(base), t]`, a
  re-encoding of two tokens. We verify this against full re-encoding on all
  test tokenizers. **Exception:** SentencePiece byte-fallback tokens depend on
  the whole character, so pairs involving them use the full check.
* **BPE with `ignore_merges`** (Llama 3) is *not* prefix-closed: a piece
  that is itself a vocabulary entry becomes one token, whatever the merges
  would do. We apply Theorem 2 to the merges-only encoder and add every
  vocabulary token that extends the whole open piece. This is a superset of
  the true cover. The extra leaves are sequences whose text happens to be a
  vocabulary entry under merges. The brute-force oracle finds none in
  practice.
* **Unigram (Viterbi).** `best[e]`, the best segmentation of `s[..e]`,
  depends only on `s[..e]`, and backtracking from `e` yields it (optimal
  substructure). With HF's deterministic tie-breaking (strictly better
  replaces; earlier start, then shorter piece wins ties) the backtrack is a
  function of `s[..e]`, so Unigram is prefix-closed. This is the first exact
  covering method for Unigram tokenizers: ByteSampler (2506.14123) handles
  byte-level BPE only.

  *Fast check.* The lattice of `u` gives `best[k]` for every `k ≤ i`.
  Checking `E(u[..i]·w) = E(u[..i])·[t]` only needs the lattice positions in
  `(i, i+|w|]`. These come from starts `k ∈ [i − max_piece_len, i + |w|)`,
  replayed in the original order to keep the tie-breaking. The cost is
  `O(|w| · max_piece_len)` per candidate instead of a full Viterbi pass.

## 4. Pretokenization

Pieces are encoded independently, so `E(s) = E(w₁)…E(w_k)` for the pieces
`w_j` of `s`. Within a prefix `p`, the split may depend on the continuation:

* greedy matches can grow (`\p{L}+`);
* lookaheads look past the end (`\s+(?!\S)` in GPT-2/Llama 3/Qwen patterns);
* Metaspace starts a new piece at the next `▁`.

We enumerate **prefix splits**: `(closed pieces, open start)` pairs that some
continuation can produce. For regex splits we run a Pike VM with
leftmost-first (Oniguruma) priorities over the known chars. Assertions that
need unseen text evaluate to *unknown*. A match at a position is *certain*
when an unconditional match exists. Otherwise the search may also skip that
position, which creates a gap piece. The enumeration branches only near the
end of the prefix. On real text there are about 2 splits on average and at
most 4 (`tests/stream_split.rs`, 80k prefixes per tokenizer).

The cover is the union over splits of
`E(closed pieces) · open-piece cover`, with two refinements.

1. **Piece containment.** A leaf `E(u[..i])·[t]` is only realizable if the
   pretokenizer can keep `u[..i]·surface(t)` inside one piece. Otherwise a
   token such as `"a "` would be proposed after the GPT-2 piece `" a"`. We
   check this by re-splitting a short string from the split's **anchor**: a
   position at or before the open piece from which re-splitting reproduces
   all later pieces. For single-stage pretokenizers every piece start is an
   anchor, because regexes here have no lookbehind. For sequences, the first
   stage's open piece is one. With this check, the oracle finds no extra
   leaves.
2. **The empty continuation.** `s = p` is a valid string, so splits of `p`
   as complete text are included too, except when `p` ends inside a UTF-8
   character, which must continue.

## 5. Bytes inside characters

`p` may end inside a multi-byte character. The pretokenizer runs on the
complete characters only (the partial one must continue the open piece), and
the open piece `u` keeps the partial bytes. Byte-level BPE works on bytes
anyway. For SentencePiece models, an incomplete trailing character becomes
byte-fallback tokens, which matches what happens to an *unknown* complete
character. A leaf that ends in the middle of byte-fallback tokens is valid
exactly when some completion of the character is not in the vocabulary.
Over the full Unicode alphabet this is almost always true. The oracle
therefore checks exactness only for prefixes that end on character
boundaries, and checks soundness everywhere.

## 5b. Bytes no token can produce

Some byte-level vocabularies (BLOOM, SmolLM2) have no base token for a few
bytes that never occur in training data: the invalid UTF-8 lead bytes `0xC0`,
`0xC1`, `0xF5..=0xFF` and some control bytes. The reference tokenizer drops
such a byte (or maps it to `<unk>`), so `decode(encode(s)) ≠ s` for strings
that contain it, and no token sequence decodes to them. Their probability is
zero: a prefix containing such a byte has an empty cover, and no next-byte
cover offers one.

## 5c. All one-byte extensions at once

The next-byte distribution needs `P(p·b)` for every byte `b`. Instead of 256
covers, we compute one *joint* cover: the sequences whose text reaches past
`p`, i.e. the union of the covers of all `p·b`. It is the open-piece cover
with the boundary case `i = |u|` included (a token may start exactly at the
end of `p`), and without the string equal to `p`. Grouping its leaves by the
byte at offset `|p|` gives every `cover(p·b)`; the prefix-free property holds
within each group. Sequences whose next byte would make the text invalid
UTF-8 are dropped.

## 5d. The normalization boundary

Covers live in the normalized space. For a raw prompt `s` the event to score
is `E(s) = {N(s·x) : x}`, the normalized texts some raw text starting with `s`
maps to. If `N(s·x)` always starts with `N(s)` (the normalizer is
*prefix-stable* for `s`) then `E(s)` is the prefix event of `N(s)` and covers
apply directly. Prepend, single-character Replace, left Strip and
StripAccents are prefix-stable; so are NFD and NFKD when `N(s)` ends in a
starter; Lowercase is unless the prompt contains a sigma (final-sigma
context).

**NFC is not.** Write `s = head · tail` where `tail` starts at the last
character `c` with canonical combining class 0 and `NFC_QC(c) = Yes`. Nothing
before `c` composes with or reorders around it, so
`NFC(s·x) = NFC(head) · NFC(tail·x)`. Let `d = NFC(tail)`.

*Exact case.* If `d` is one character whose canonical decomposition `D(d)`
contains no combining marks (every character of it is a starter), then the
first character of `NFC(tail·x)` is `d` or an NFC-stable character `e` with
`D(e)` a proper extension of `D(d)`; marks after `D(d)` cannot reorder past
its last starter, and composition only grows the first character. Every such
`e` occurs, for `x = D(e)` minus `D(d)`. The first characters are distinct, so
the events "normalized text starts with `NFC(head)·e`" are disjoint and

```text
P(E(s)) = Σ_{e ∈ {d} ∪ ext(d)} P(normalized text starts with NFC(head) · e)
```

For `d = e` the alternatives are about 40 accented letters; for a Hangul
leading jamo, the 588 syllables it starts; for an LV syllable, the 27 LVT
syllables that extend it; for punctuation, CJK and most letters, `d` alone.

*Lower bound.* If `D(d)` contains marks (the prompt ends in an accented
letter), later marks of lower combining class can reorder before them, and
the first character can absorb a different subset of marks (`é` followed by
U+0323 normalizes to `ẹ` + U+0301). Then `E(s)` is not a finite union of
prefix events. `NFC(s)` alone is a subset of it, so its probability is a
lower bound; the missing mass is that of texts where an accented letter is
directly followed by a combining mark that does not compose with it.

*Which event.* `E(s)` lets the raw continuation be anything, including
combining marks; that is the right event when the raw text's form is unknown
or decomposed. When the raw text is known to be NFC, a continuation never
starts with a character that composes with the prompt (it would have been
composed in the raw text too), and the plain prefix event of `NFC(s)` is
exact. The library offers both: `prefix_logprob` and `prompt_logprob`.

*Computing the sum.* The alternatives are prefix-free byte strings sharing
the prefix `NFC(head)`. Walking their trie costs one next-byte distribution
per branching node, about 8 for `e` and 12 for a leading jamo, instead of one
cover per alternative (`ByteLM.prefix_set_logprob`).

*Checks.* `boundary::tests::brute_force_partition` enumerates prompts and
continuations of up to three characters over an alphabet of starters,
combining marks of different classes, Hangul jamo and Oriya two-part vowels,
and checks that the alternatives are prefix-free, that every `NFC(s·x)`
starts with exactly one of them when the result is flagged exact (at most
one otherwise), and that each alternative is reached.
`tests/prompt_boundary.rs` repeats the partition check through the full
pipeline of eight real tokenizers.

## 6. Verification

* `tests/cover_oracle.rs`: brute force over every string of up to 7 chars
  from 4–5 letter alphabets, on nine synthetic tokenizers (byte-level BPE
  with and without a regex split and with `ignore_merges`; SentencePiece BPE
  with byte fallback; Unigram with and without Metaspace split). The cover
  must contain every true leaf (about 600k prefixes). Every extra leaf must
  have a witness string longer than the enumeration bound. Fast paths must
  equal full re-encoding.
* `tests/cover_soundness.rs`: on ten real tokenizers (GPT-2, Llama 2,
  Llama 3, Qwen 2.5, Qwen 3, BLOOM, SmolLM2, XGLM and two Unigram fixtures)
  and 1,193 multilingual texts from 29 languages, the true encoding's
  minimal covering prefix is always in the cover, and fast paths agree with
  re-encoding.
* `tests/byte_lm.rs`: with a model that only produces canonical sequences,
  next-byte distributions sum to 1 (error about 2e-8), the chain rule holds,
  the joint next-byte cover equals the 256 single covers, and healing
  samples the exact posterior.
