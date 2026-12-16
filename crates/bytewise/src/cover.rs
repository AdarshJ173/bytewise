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
use rustc_hash::FxHashMap;
use std::cell::RefCell;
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
#[derive(Clone, Debug)]
pub struct Coverer<'a> {
    tok: &'a Tokenizer,
    reference: bool,
    cache: RefCell<Cache>,
}

/// Memoized checks. All entries are pure functions of the tokenizer.
#[derive(Clone, Debug, Default)]
struct Cache {
    /// BPE pair canonicality; `(NONE, t)` for a single token.
    pairs: FxHashMap<(TokenId, TokenId), bool>,
    /// Character -> pretokenizer signature id.
    char_sig: FxHashMap<char, u32>,
    sig_ids: FxHashMap<Vec<u32>, u32>,
    /// (signature string, partial, piece structure) -> can the open piece
    /// hold the string.
    hold: FxHashMap<(Vec<u32>, bool, Vec<usize>), bool>,
    /// Unigram: does a piece equal to the token's surface encode as the
    /// token alone? The open-piece check at offset 0 depends on nothing else.
    alone: FxHashMap<TokenId, bool>,
    /// Token -> interned signature of its surface; `SIG_UNSET` until
    /// computed, `SIG_NONE` if the surface is not valid UTF-8.
    tok_sig: Vec<u32>,
    /// Signature strings of token surfaces and of all their prefixes, as a
    /// trie: string -> id, and per id the id of the string one character
    /// shorter (`SIG_NONE` for one character).
    tok_sig_ids: FxHashMap<Vec<u32>, u32>,
    sig_parent: Vec<u32>,
    /// (signature of the open piece's text before a token, piece structure)
    /// -> interned id, for [`Coverer::head_id`].
    heads: FxHashMap<(Vec<u32>, Vec<usize>), u32>,
    /// (head id, token signature id) -> can the open piece hold the token.
    /// Persists across calls, so a warm next-byte cover does one lookup per
    /// candidate token instead of a pretokenizer run per signature.
    hold_tok: FxHashMap<(u32, u32), bool>,
}

/// Entries the memo tables may hold before they are cleared. A warm
/// next-byte cover adds up to one entry per vocabulary entry to `pairs` and
/// `hold_tok`; this keeps memory to a few hundred MB on long texts.
const CACHE_LIMIT: usize = 8_000_000;

const SIG_UNSET: u32 = u32::MAX;
const SIG_NONE: u32 = u32::MAX - 1;

const NONE: TokenId = TokenId::MAX;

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
            cache: RefCell::new(Cache::default()),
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

    /// Whether the surfaces of `ids` spell `len` bytes. They spell fewer
    /// when the encoding holds an unknown token (a character no token
    /// covers): such a sequence decodes to other text, so it is in no cover.
    fn spells(&self, ids: &[TokenId], len: usize) -> bool {
        let v = self.tok.vocab();
        ids.iter().map(|&t| v.surface(t).len()).sum::<usize>() == len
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
                    let p = base.last().copied().unwrap_or(NONE);
                    if let Some(&ok) = self.cache.borrow().pairs.get(&(p, t)) {
                        return ok;
                    }
                    let v = self.tok.vocab();
                    let alone = |x: TokenId| {
                        if let Some(&ok) = self.cache.borrow().pairs.get(&(NONE, x)) {
                            return ok;
                        }
                        let ok = m.encode_piece_merges(v.surface(x)) == [x];
                        self.cache.borrow_mut().pairs.insert((NONE, x), ok);
                        ok
                    };
                    let ok = if p == NONE {
                        alone(t)
                    } else {
                        // [p, t] is canonical only if t is alone; for tokens
                        // that are, walk the merge trees instead of merging.
                        let fast = if !alone(t) {
                            Some(false)
                        } else if alone(p) {
                            m.pair_valid(p, t)
                        } else {
                            None
                        };
                        fast.unwrap_or_else(|| {
                            let mut pair = v.surface(p).to_vec();
                            pair.extend_from_slice(v.surface(t));
                            m.encode_piece_merges(&pair) == [p, t]
                        })
                    };
                    self.cache.borrow_mut().pairs.insert((p, t), ok);
                    return ok;
                }
                Model::Bpe(_) => {}
                Model::Unigram(m) if i == 0 => {
                    if let Some(&ok) = self.cache.borrow().alone.get(&t) {
                        return ok;
                    }
                    let ok = self.encode_pc(buf) == [t];
                    self.cache.borrow_mut().alone.insert(t, ok);
                    return ok;
                }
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

    /// Signature ids of the characters of `text` under `pre`.
    fn signature(&self, pre: &crate::pretokenizer::PreTokenizer, text: &str) -> Vec<u32> {
        let mut cache = self.cache.borrow_mut();
        let Cache {
            char_sig, sig_ids, ..
        } = &mut *cache;
        let mut buf = Vec::new();
        let mut sig = Vec::with_capacity(text.len());
        sig.extend(text.chars().map(|c| {
            *char_sig.entry(c).or_insert_with(|| {
                buf.clear();
                pre.char_signature(c, &mut buf);
                let n = sig_ids.len() as u32;
                *sig_ids.entry(buf.clone()).or_insert(n)
            })
        }));
        sig
    }

    /// Whether the open piece of `h` can extend to contain `tail` (bytes
    /// after `h.open`) entirely: some continuation keeps `prefix[h.open..]`
    /// and `tail` in one piece, with the other pieces of `h` unchanged.
    fn piece_can_hold(&self, prefix: &[u8], h: &PrefixSplit, tail: &[u8]) -> bool {
        self.piece_can_hold_with(prefix, h, tail, true)
    }

    /// [`Self::piece_can_hold`], optionally without the `hold` memo (for
    /// callers that memoize on a smaller key).
    fn piece_can_hold_with(&self, prefix: &[u8], h: &PrefixSplit, tail: &[u8], memo: bool) -> bool {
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
        let want: Vec<_> = h
            .closed
            .iter()
            .filter(|r| r.start >= h.anchor)
            .map(|r| r.start - h.anchor..r.end - h.anchor)
            .collect();
        let o = h.open - h.anchor;
        // Splitting only depends on character signatures, so memoize on the
        // signature string and the piece structure (in char indices).
        let key = memo.then(|| {
            let char_at = |byte: usize| complete[..byte].chars().count();
            let mut structure = vec![char_at(o)];
            for r in &want {
                structure.push(char_at(r.start));
                structure.push(char_at(r.end));
            }
            (self.signature(pre, complete), partial, structure)
        });
        if let Some(key) = &key {
            if let Some(&ok) = self.cache.borrow().hold.get(key) {
                return ok;
            }
        }
        let fast = if want.is_empty() && o == 0 {
            pre.piece_can_hold(complete, partial)
        } else {
            None
        };
        let ok = fast.unwrap_or_else(|| {
            let end = complete.len();
            let fits = |g: &PrefixSplit| {
                (g.open == o && g.closed == want)
                    || (!partial
                        && g.open == end
                        && g.closed.len() == want.len() + 1
                        && g.closed[..want.len()] == want[..]
                        && g.closed[want.len()] == (o..end))
            };
            // The splits for a text that ends here are needed only when no
            // continuing split fits, and cost a full split of the text.
            pre.split_prefix_continuing(complete).iter().any(fits)
                || (!partial && pre.split_prefix_ended(complete).iter().any(fits))
        });
        if let Some(key) = key {
            self.cache.borrow_mut().hold.insert(key, ok);
        }
        ok
    }

    /// Interned pretokenizer signature of a token's surface, or `None` if
    /// the surface is not valid UTF-8 (or there is no pretokenizer).
    fn token_sig(&self, t: TokenId) -> Option<u32> {
        let pre = self.tok.pretokenizer()?;
        {
            let c = self.cache.borrow();
            match c.tok_sig.get(t as usize) {
                Some(&SIG_NONE) => return None,
                Some(&SIG_UNSET) | None => {}
                Some(&id) => return Some(id),
            }
        }
        let id = match std::str::from_utf8(self.tok.vocab().surface(t)) {
            Ok(s) if !s.is_empty() => {
                let sig = self.signature(pre, s);
                let mut c = self.cache.borrow_mut();
                let mut parent = SIG_NONE;
                for k in 1..=sig.len() {
                    parent = match c.tok_sig_ids.get(&sig[..k]) {
                        Some(&id) => id,
                        None => {
                            let n = c.sig_parent.len() as u32;
                            c.tok_sig_ids.insert(sig[..k].to_vec(), n);
                            c.sig_parent.push(parent);
                            n
                        }
                    };
                }
                parent
            }
            _ => SIG_NONE,
        };
        let mut c = self.cache.borrow_mut();
        let n = self.tok.vocab().len();
        if c.tok_sig.len() < n {
            c.tok_sig.resize(n, SIG_UNSET);
        }
        c.tok_sig[t as usize] = id;
        (id != SIG_NONE).then_some(id)
    }

    /// Clears the memo tables that grow with the text once they exceed
    /// [`CACHE_LIMIT`] entries. Per-token and per-character tables stay.
    fn trim_cache(&self) {
        let mut c = self.cache.borrow_mut();
        if c.pairs.len() + c.hold.len() + c.hold_tok.len() > CACHE_LIMIT {
            c.pairs = FxHashMap::default();
            c.hold = FxHashMap::default();
            c.hold_tok = FxHashMap::default();
            c.heads = FxHashMap::default();
        }
    }

    /// Interned id of the text of the open piece of `h` before offset `i`
    /// of the open part, with the piece structure: together with a token's
    /// signature it determines [`Self::piece_can_hold`] for
    /// `tail = u[..i] · surface(t)`. `None` if that text is not valid UTF-8
    /// or there is no pretokenizer.
    fn head_id(&self, prefix: &[u8], h: &PrefixSplit, i: usize) -> Option<u32> {
        let pre = self.tok.pretokenizer()?;
        let head = std::str::from_utf8(&prefix[h.anchor..h.open + i]).ok()?;
        let char_at = |byte: usize| head[..byte].chars().count();
        let mut structure = vec![char_at(h.open - h.anchor)];
        for r in h.closed.iter().filter(|r| r.start >= h.anchor) {
            structure.push(char_at(r.start - h.anchor));
            structure.push(char_at(r.end - h.anchor));
        }
        let key = (self.signature(pre, head), structure);
        let mut c = self.cache.borrow_mut();
        let n = c.heads.len() as u32;
        Some(*c.heads.entry(key).or_insert(n))
    }

    /// [`Self::piece_can_hold`] for `tail = u[..i] · surface(t)`, memoized
    /// across calls on `(head, signature of t)` (see [`Self::head_id`]).
    fn token_can_hold(
        &self,
        prefix: &[u8],
        h: &PrefixSplit,
        head: Option<u32>,
        t: TokenId,
        tail: &[u8],
    ) -> bool {
        let key = match head {
            Some(hid) => self.token_sig(t).map(|sig| (hid, sig)),
            None => None,
        };
        let Some((hid, sig)) = key else {
            return self.piece_can_hold(prefix, h, tail);
        };
        let s = self.tok.vocab().surface(t);
        let i = tail.len() - s.len();
        let depth = std::str::from_utf8(s).map_or(0, |x| x.chars().count());
        self.sig_can_hold(prefix, h, hid, sig, &tail[..i], s, depth)
    }

    /// [`Self::token_can_hold`] for the first `depth` characters of the
    /// token surface `s`, whose signature string has id `sig`. Holding is
    /// monotone (if the piece cannot hold a string it cannot hold any
    /// extension), so the string's first character is checked first: most
    /// failures happen there, and settle every token that starts with a
    /// character of that signature with a single pretokenizer run.
    #[allow(clippy::too_many_arguments)]
    fn sig_can_hold(
        &self,
        prefix: &[u8],
        h: &PrefixSplit,
        hid: u32,
        sig: u32,
        before: &[u8],
        s: &[u8],
        depth: usize,
    ) -> bool {
        if let Some(&ok) = self.cache.borrow().hold_tok.get(&(hid, sig)) {
            return ok;
        }
        let check = |sig: u32, depth: usize| {
            let text = std::str::from_utf8(s).expect("signed surfaces are UTF-8");
            let end = text.char_indices().nth(depth).map_or(s.len(), |(b, _)| b);
            let mut tail = before.to_vec();
            tail.extend_from_slice(&s[..end]);
            let ok = self.piece_can_hold_with(prefix, h, &tail, false);
            self.cache.borrow_mut().hold_tok.insert((hid, sig), ok);
            ok
        };
        if depth > 1 {
            let first = {
                let c = self.cache.borrow();
                let mut a = sig;
                while c.sig_parent[a as usize] != SIG_NONE {
                    a = c.sig_parent[a as usize];
                }
                a
            };
            let known = self.cache.borrow().hold_tok.get(&(hid, first)).copied();
            if !known.unwrap_or_else(|| check(first, 1)) {
                self.cache.borrow_mut().hold_tok.insert((hid, sig), false);
                return false;
            }
        }
        check(sig, depth)
    }

    /// Adds the cover of the open piece of `h` to `out`, as (tokens before
    /// the last, last token) pairs; the tokens before are relative to the
    /// start of the open piece. Returns whether the open piece is empty.
    ///
    /// With `beyond`, only sequences whose text extends past the prefix are
    /// produced, including those whose last token starts exactly at its end:
    /// the union of the covers of all one-byte extensions of the prefix.
    fn open_piece_cover(
        &self,
        prefix: &[u8],
        h: &PrefixSplit,
        beyond: bool,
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
        let hi = if beyond { u.len() + 1 } else { u.len() };
        for i in lo..hi {
            let base = self.encode_pc(&u[..i]);
            if i > 0 && (base.is_empty() || !self.spells(&base, i)) {
                continue;
            }
            let head = self.head_id(prefix, h, i);
            let mut next = Vec::new();
            vocab.trie().extensions_of(&u[i..], |t, len| {
                if beyond && i + len == u.len() {
                    return;
                }
                buf.clear();
                buf.extend_from_slice(&u[..i]);
                buf.extend_from_slice(vocab.surface(t));
                if self.extends(&ctx, i, &base, t, &buf)
                    && self.token_can_hold(prefix, h, head, t, &buf)
                {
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
            let head = self.head_id(prefix, h, 0);
            vocab.trie().extensions_of(u, |t, len| {
                if !(beyond && len == u.len())
                    && self.token_can_hold(prefix, h, head, t, vocab.surface(t))
                {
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
        self.cover_impl(prefix, false)
    }

    /// The union of the covers of `prefix · b` over all bytes `b` such that
    /// `prefix · b` is a prefix of valid UTF-8, computed in one pass. Every
    /// sequence's text extends past `prefix`; grouping its sequences by the
    /// byte at `prefix.len()` gives each one-byte extension's cover.
    pub fn cover_next_bytes(&self, prefix: &[u8]) -> Result<Cover, CoverError> {
        let mut cover = self.cover_impl(prefix, true)?;
        // Drop sequences whose next byte would make the text invalid UTF-8.
        let v = self.tok.vocab();
        let mut ext = prefix.to_vec();
        for b in cover.branches.iter_mut() {
            let start: usize = b.context.iter().map(|&t| v.surface(t).len()).sum();
            b.next.retain(|&t| {
                let s = v.surface(t);
                ext.truncate(prefix.len());
                ext.push(s[prefix.len() - start]);
                crate::lm::valid_utf8_prefix(&ext)
            });
        }
        cover.branches.retain(|b| !b.next.is_empty());
        Ok(cover)
    }

    fn cover_impl(&self, prefix: &[u8], beyond: bool) -> Result<Cover, CoverError> {
        self.trim_cache();
        let complete = match std::str::from_utf8(prefix) {
            Ok(s) => s,
            Err(e) if e.error_len().is_none() => {
                std::str::from_utf8(&prefix[..e.valid_up_to()]).expect("valid prefix")
            }
            Err(_) => return Err(CoverError::InvalidUtf8),
        };
        // No token sequence decodes to a string holding a byte the model
        // cannot produce, so such a prefix has an empty cover (probability 0).
        if !prefix.iter().all(|&b| self.tok.model().represents_byte(b)) {
            return Ok(Cover::from_branches(HashMap::new()));
        }
        // Strings that continue past the prefix...
        let splits = match self.tok.pretokenizer() {
            Some(p) => p.split_prefix_continuing(complete),
            None => vec![PrefixSplit::new(Vec::new(), 0)],
        };
        let mut branches: HashMap<Vec<TokenId>, Vec<TokenId>> = HashMap::new();
        // ...and the string equal to the prefix, whose cover is its encoding.
        if !beyond && complete.len() == prefix.len() {
            let mut ids = self.tok.encode_normalized(complete);
            if !self.spells(&ids, complete.len()) {
                ids.clear();
            }
            if let Some(last) = ids.pop() {
                branches.entry(ids).or_default().push(last);
            }
        }
        for h in splits {
            let mut stem = Vec::new();
            for r in &h.closed {
                stem.extend(self.tok.model().encode_piece(&prefix[r.clone()]));
            }
            if !self.spells(&stem, h.closed.iter().map(|r| r.len()).sum()) {
                continue;
            }
            if h.open == prefix.len() && !beyond {
                // The prefix ends exactly at a piece boundary.
                if let Some(last) = stem.pop() {
                    branches.entry(stem).or_default().push(last);
                }
                continue;
            }
            let mut open = HashMap::new();
            self.open_piece_cover(prefix, &h, beyond, &mut open);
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
