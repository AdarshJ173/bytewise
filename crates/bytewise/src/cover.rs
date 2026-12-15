//! Exact covers of byte prefixes by token sequences.
//!
//! Let `E` be a tokenizer's encoding and `p` a byte string in the normalized
//! space. For every string `s` that starts with `p`, the *minimal covering
//! prefix* of `E(s)` is its shortest prefix whose decoded bytes reach past
//! the end of `p`. The **cover** of `p` is the set of minimal covering
//! prefixes over all such `s`. Because every string has exactly one, and no
//! member of the cover is a prefix of another, a language model `q` over
//! token sequences that only produces canonical encodings gives
//!
//! ```text
//! P(byte string starts with p) = Σ_{t ∈ cover(p)} q(token sequence starts with t)
//! ```
//!
//! which is the quantity a byte-level interface needs.
//!
//! # Computing the cover
//!
//! The pretokenizer cuts `s` into pieces that are encoded independently. Its
//! split of `p` is not always determined by `p` alone (lookaheads, greedy
//! matches that may grow), so we enumerate every split some continuation
//! could produce ([`PreTokenizer::split_prefix`]). Each split has *closed*
//! pieces, whose encodings are fixed, and one *open* piece `u` that may
//! continue. For the open piece we need the minimal covering prefixes of
//! `E(u·x)` over all continuations `x`.
//!
//! If `E` is *prefix-closed* (every prefix of an encoding is the encoding of
//! the text it covers), a minimal covering prefix `[t₁ … t_m]` of `E(u·x)`
//! satisfies `[t₁ … t_{m−1}] = E(u[..i])` for the `i` where `t_m` starts, and
//! `E(u[..i] · surface(t_m)) = E(u[..i]) · [t_m]`. Conversely every token
//! sequence of that form is realized by `x` = the rest of `surface(t_m)`.
//! So the open-piece cover is exactly
//!
//! ```text
//! { E(u[..i]) · [t] : surface(t) starts with u[i..], E(u[..i]·surface(t)) = E(u[..i])·[t] }
//! ```
//!
//! BPE (merges only) and Unigram (Viterbi, by optimal substructure) are
//! prefix-closed; BPE with `ignore_merges` is handled by adding whole-piece
//! tokens.

use crate::pretokenizer::PrefixSplit;
use crate::tokenizer::{Model, Tokenizer};
use crate::TokenId;
use std::collections::HashMap;

/// The cover of a byte prefix: a prefix-free set of token sequences, grouped
/// by all but their last token. A language model scores a whole branch with
/// one next-token distribution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cover {
    /// Branches, sorted by context.
    pub branches: Vec<Branch>,
    /// The prefix is empty: the cover is the empty sequence alone.
    pub empty: bool,
}

/// Sequences `context · [t]` for every `t` in `next`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Branch {
    /// Tokens before the last.
    pub context: Vec<TokenId>,
    /// Possible last tokens, sorted and distinct.
    pub next: Vec<TokenId>,
}

impl Cover {
    /// The cover of the empty prefix.
    pub fn empty_prefix() -> Self {
        Cover {
            branches: Vec::new(),
            empty: true,
        }
    }

    /// Builds a cover from (context, last tokens) pairs.
    pub fn from_branches(map: HashMap<Vec<TokenId>, Vec<TokenId>>) -> Self {
        let mut branches: Vec<Branch> = map
            .into_iter()
            .filter(|(_, n)| !n.is_empty())
            .map(|(context, mut next)| {
                next.sort_unstable();
                next.dedup();
                Branch { context, next }
            })
            .collect();
        branches.sort_by(|a, b| a.context.cmp(&b.context));
        Cover {
            branches,
            empty: false,
        }
    }

    /// Builds a cover from full, non-empty token sequences.
    pub fn from_sequences(seqs: impl IntoIterator<Item = Vec<TokenId>>) -> Self {
        let mut map: HashMap<Vec<TokenId>, Vec<TokenId>> = HashMap::new();
        for mut s in seqs {
            let last = s.pop().expect("non-empty sequence");
            map.entry(s).or_default().push(last);
        }
        Self::from_branches(map)
    }

    /// Number of sequences.
    pub fn len(&self) -> usize {
        self.branches.iter().map(|b| b.next.len()).sum::<usize>() + self.empty as usize
    }

    /// Whether there are no sequences (the prefix cannot be produced).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterates over the full sequences.
    pub fn sequences(&self) -> impl Iterator<Item = Vec<TokenId>> + '_ {
        let empty = self.empty.then(Vec::new);
        empty.into_iter().chain(self.branches.iter().flat_map(|b| {
            b.next.iter().map(move |&t| {
                let mut v = b.context.clone();
                v.push(t);
                v
            })
        }))
    }

    /// Whether `seq` (a full sequence) is in the cover.
    pub fn contains(&self, seq: &[TokenId]) -> bool {
        let Some((&last, ctx)) = seq.split_last() else {
            return self.empty;
        };
        match self.branches.binary_search_by(|b| b.context[..].cmp(ctx)) {
            Ok(i) => self.branches[i].next.binary_search(&last).is_ok(),
            Err(_) => false,
        }
    }
}

/// Errors from covering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoverError {
    /// The prefix is not a prefix of valid UTF-8 text.
    InvalidUtf8,
    /// The pretokenizer has no streaming implementation.
    Unsupported(String),
}

impl std::fmt::Display for CoverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CoverError::InvalidUtf8 => write!(f, "prefix is not a prefix of valid UTF-8"),
            CoverError::Unsupported(s) => write!(f, "unsupported: {s}"),
        }
    }
}

impl std::error::Error for CoverError {}

/// Per-open-piece data shared by candidate checks.
struct OpenCtx<'u> {
    u: &'u [u8],
    lattice: Option<crate::unigram::Lattice>,
}

/// Computes covers for one tokenizer.
#[derive(Clone, Copy, Debug)]
pub struct Coverer<'a> {
    tok: &'a Tokenizer,
    reference: bool,
}

impl<'a> Coverer<'a> {
    /// A coverer for `tok`.
    pub fn new(tok: &'a Tokenizer) -> Result<Self, CoverError> {
        if let Some(p) = tok.pretokenizer() {
            if !p.supports_streaming() {
                return Err(CoverError::Unsupported(format!("pretokenizer {p:?}")));
            }
        }
        Ok(Self {
            tok,
            reference: false,
        })
    }

    /// Uses the slow reference checks (full re-encoding of every candidate)
    /// instead of the model-specific fast paths. For testing.
    pub fn reference(mut self) -> Self {
        self.reference = true;
        self
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &'a Tokenizer {
        self.tok
    }

    fn encode_pc(&self, piece: &[u8]) -> Vec<TokenId> {
        self.tok.model().encode_piece_prefix_closed(piece)
    }

    /// Whether `E(text · surface(t)) == base · [t]`, where `base = E(text)`.
    /// `buf` holds `text · surface(t)`.
    fn extends(&self, ctx: &OpenCtx, i: usize, base: &[TokenId], t: TokenId, buf: &[u8]) -> bool {
        if !self.reference {
            match self.tok.model() {
                // BPE canonicality is local: a sequence is canonical iff each
                // token is, and each adjacent pair is.
                // Byte-fallback tokens depend on the whole character, not
                // just the neighboring token.
                Model::Bpe(m)
                    if !self.tok.vocab().is_byte_fallback(t)
                        && !base
                            .last()
                            .is_some_and(|&p| self.tok.vocab().is_byte_fallback(p)) =>
                {
                    let v = self.tok.vocab();
                    let st = v.surface(t);
                    return match base.last() {
                        None => m.encode_piece_merges(st) == [t],
                        Some(&p) => {
                            let mut pair = v.surface(p).to_vec();
                            pair.extend_from_slice(st);
                            m.encode_piece_merges(&pair) == [p, t]
                        }
                    };
                }
                Model::Bpe(_) => {}
                Model::Unigram(m) => {
                    if let Some(lat) = &ctx.lattice {
                        let ext = &buf[i..];
                        if let Some(ok) = m.extends_with(ctx.u, lat, i, ext, t) {
                            return ok;
                        }
                    }
                }
            }
        }
        let enc = self.encode_pc(buf);
        enc.len() == base.len() + 1 && enc[..base.len()] == base[..] && enc[base.len()] == t
    }

    /// Whether the open piece of `h` can extend to contain `tail` (bytes
    /// after `h.open`) entirely: some continuation keeps `prefix[h.open..]`
    /// and `tail` in one piece, with the other pieces of `h` unchanged.
    fn piece_can_hold(&self, prefix: &[u8], h: &PrefixSplit, tail: &[u8]) -> bool {
        let Some(pre) = self.tok.pretokenizer() else {
            return true;
        };
        let mut ext = prefix[h.anchor..h.open].to_vec();
        ext.extend_from_slice(tail);
        let (complete, partial) = match std::str::from_utf8(&ext) {
            Ok(s) => (s, false),
            Err(e) if e.error_len().is_none() => (
                std::str::from_utf8(&ext[..e.valid_up_to()]).expect("valid prefix"),
                true,
            ),
            Err(_) => return false,
        };
        let hyps = if partial {
            pre.split_prefix_continuing(complete)
        } else {
            pre.split_prefix(complete)
        };
        let want: Vec<_> = h
            .closed
            .iter()
            .filter(|r| r.start >= h.anchor)
            .map(|r| r.start - h.anchor..r.end - h.anchor)
            .collect();
        let o = h.open - h.anchor;
        let end = complete.len();
        hyps.iter().any(|g| {
            (g.open == o && g.closed == want)
                || (!partial
                    && g.open == end
                    && g.closed.len() == want.len() + 1
                    && g.closed[..want.len()] == want[..]
                    && g.closed[want.len()] == (o..end))
        })
    }

    /// Adds the cover of the open piece of `h` to `out`, as (tokens before
    /// the last, last token) pairs; the tokens before are relative to the
    /// start of the open piece. Returns whether the open piece is empty.
    fn open_piece_cover(
        &self,
        prefix: &[u8],
        h: &PrefixSplit,
        out: &mut HashMap<Vec<TokenId>, Vec<TokenId>>,
    ) {
        let u = &prefix[h.open..];
        let ctx = OpenCtx {
            u,
            lattice: match self.tok.model() {
                Model::Unigram(m) if !self.reference => Some(m.lattice_of(u)),
                _ => None,
            },
        };
        let vocab = self.tok.vocab();
        let lo = u.len().saturating_sub(vocab.max_surface_len());
        let mut buf = Vec::with_capacity(u.len() + vocab.max_surface_len());
        for i in lo..u.len() {
            let base = self.encode_pc(&u[..i]);
            if i > 0 && base.is_empty() {
                continue;
            }
            let mut next = Vec::new();
            vocab.trie().extensions_of(&u[i..], |t, _| {
                buf.clear();
                buf.extend_from_slice(&u[..i]);
                buf.extend_from_slice(vocab.surface(t));
                if self.extends(&ctx, i, &base, t, &buf) && self.piece_can_hold(prefix, h, &buf) {
                    next.push(t);
                }
            });
            if !next.is_empty() {
                out.entry(base).or_default().extend(next);
            }
        }
        if self.tok.model().whole_piece_shortcut() {
            // The whole (continued) piece may be a single vocabulary entry.
            let mut next = Vec::new();
            vocab.trie().extensions_of(u, |t, _| {
                if self.piece_can_hold(prefix, h, vocab.surface(t)) {
                    next.push(t);
                }
            });
            out.entry(Vec::new()).or_default().extend(next);
        }
    }

    /// The cover of a prefix of normalized text (one text segment: no added
    /// tokens inside). The prefix may end inside a character.
    pub fn cover_normalized(&self, prefix: &[u8]) -> Result<Cover, CoverError> {
        if prefix.is_empty() {
            return Ok(Cover::empty_prefix());
        }
        let complete = match std::str::from_utf8(prefix) {
            Ok(s) => s,
            Err(e) if e.error_len().is_none() => {
                std::str::from_utf8(&prefix[..e.valid_up_to()]).expect("valid prefix")
            }
            Err(_) => return Err(CoverError::InvalidUtf8),
        };
        // Strings that continue past the prefix...
        let splits = match self.tok.pretokenizer() {
            Some(p) => p.split_prefix_continuing(complete),
            None => vec![PrefixSplit::new(Vec::new(), 0)],
        };
        let mut branches: HashMap<Vec<TokenId>, Vec<TokenId>> = HashMap::new();
        // ...and the string equal to the prefix, whose cover is its encoding.
        if complete.len() == prefix.len() {
            let mut ids = self.tok.encode_normalized(complete);
            if let Some(last) = ids.pop() {
                branches.entry(ids).or_default().push(last);
            }
        }
        for h in splits {
            let mut stem = Vec::new();
            for r in &h.closed {
                stem.extend(self.tok.model().encode_piece(&prefix[r.clone()]));
            }
            if h.open == prefix.len() {
                // The prefix ends exactly at a piece boundary.
                if let Some(last) = stem.pop() {
                    branches.entry(stem).or_default().push(last);
                }
                continue;
            }
            let mut open = HashMap::new();
            self.open_piece_cover(prefix, &h, &mut open);
            for (base, next) in open {
                let mut ctx = stem.clone();
                ctx.extend(base);
                branches.entry(ctx).or_default().extend(next);
            }
        }
        Ok(Cover::from_branches(branches))
    }
}

/// The minimal prefix of `ids` whose surfaces reach `n` bytes, or `None` if
/// all of `ids` covers fewer than `n` bytes.
pub fn minimal_covering_prefix<'t>(
    tok: &Tokenizer,
    ids: &'t [TokenId],
    n: usize,
) -> Option<&'t [TokenId]> {
    if n == 0 {
        return Some(&ids[..0]);
    }
    let mut len = 0;
    for (k, &t) in ids.iter().enumerate() {
        len += tok.vocab().surface(t).len();
        if len >= n {
            return Some(&ids[..=k]);
        }
    }
    None
}
