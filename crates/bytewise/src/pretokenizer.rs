//! Pretokenizers: split normalized text into pieces that BPE/Unigram encode
//! independently.
//!
//! A HuggingFace pretokenizer can both *transform* text (Metaspace replaces
//! spaces with `▁` and may prepend one; ByteLevel may add a prefix space) and
//! *split* it. We separate the two: [`PreTokenizer::transform`] produces the
//! final normalized text, and [`PreTokenizer::split`] returns piece
//! boundaries over it. This separation is what lets the covering engine work
//! on one byte string with a set of possible piece boundaries.

use crate::regex::{MatchEnd, Regex};
use std::ops::Range;

/// GPT-2's pretokenization pattern (used by `ByteLevel` with `use_regex`).
pub const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// What happens to the regex matches when splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitBehavior {
    /// Matches and the text between them become separate pieces.
    Isolated,
    /// Matches are dropped.
    Removed,
    /// Each match is appended to the preceding piece.
    MergedWithPrevious,
    /// Each match is prepended to the following piece.
    MergedWithNext,
    /// Consecutive matches are merged into one piece.
    Contiguous,
}

/// When Metaspace prepends the replacement character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrependScheme {
    /// Always.
    Always,
    /// Only to the first piece.
    First,
    /// Never.
    Never,
}

/// A pretokenizer.
#[derive(Clone, Debug)]
pub enum PreTokenizer {
    /// Apply in order.
    Sequence(Vec<PreTokenizer>),
    /// Regex split.
    Split {
        /// Compiled pattern.
        regex: Regex,
        /// Behavior of matches.
        behavior: SplitBehavior,
    },
    /// GPT-2 byte-level pretokenizer.
    ByteLevel {
        /// Add a space before the text if it does not start with one.
        add_prefix_space: bool,
        /// Split with [`GPT2_PATTERN`].
        regex: Option<Regex>,
    },
    /// SentencePiece-style whitespace handling.
    Metaspace {
        /// Replacement character, usually `▁`.
        replacement: char,
        /// Prepend scheme.
        prepend: PrependScheme,
        /// Split before each replacement character.
        split: bool,
    },
    /// Split digits from other characters.
    Digits {
        /// Every digit is its own piece.
        individual: bool,
    },
}

/// One way the pretokenizer may have split a text *prefix*, consistent with
/// some continuation of the text (including the empty one).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PrefixSplit {
    /// Pieces that end within the prefix, as byte ranges, in order.
    pub closed: Vec<Range<usize>>,
    /// Start of the piece that contains the end of the prefix and may continue
    /// past it. Equal to the prefix length when the next piece starts exactly
    /// at the end of the prefix.
    pub open: usize,
    /// A position at or before `open`, and not inside a closed piece, from
    /// which splitting the rest of the text again reproduces this split: the
    /// split of `text[anchor..]` depends on nothing before `anchor`.
    pub anchor: usize,
}

impl PrefixSplit {
    /// A split whose open piece starts at a restart point.
    pub fn new(closed: Vec<Range<usize>>, open: usize) -> Self {
        Self {
            closed,
            open,
            anchor: open,
        }
    }
}

/// Streaming Isolated regex split of `text[range]`, where the text continues
/// past `range.end` in an unknown way. Returns every split some continuation
/// could produce (a superset of the reachable ones).
fn regex_stream_split(re: &Regex, text: &str, range: Range<usize>) -> Vec<PrefixSplit> {
    let sub = &text[range.clone()];
    let mut chars: Vec<char> = Vec::with_capacity(sub.len());
    let mut offs: Vec<usize> = Vec::with_capacity(sub.len() + 1);
    for (i, c) in sub.char_indices() {
        chars.push(c);
        offs.push(i + range.start);
    }
    offs.push(range.end);
    let n = chars.len();
    let mut info: Vec<Option<(Vec<MatchEnd>, bool)>> = vec![None; n];
    let mut out: Vec<PrefixSplit> = Vec::new();
    let to_bytes =
        |c: &[(usize, usize)]| c.iter().map(|&(s, e)| offs[s]..offs[e]).collect::<Vec<_>>();
    // Depth-first over (scan position, start of the current gap, closed
    // pieces, anchor). The anchor is the start of the earliest piece whose
    // boundary depended on the continuation: every piece before it is forced.
    let none = usize::MAX;
    let split = |closed: &[(usize, usize)], open: usize, anchor: usize| PrefixSplit {
        closed: to_bytes(closed),
        open: offs[open],
        anchor: offs[anchor.min(open)],
    };
    type State = (usize, usize, Vec<(usize, usize)>, usize);
    let mut stack: Vec<State> = vec![(0, 0, Vec::new(), none)];
    while let Some((pos, prev, closed, anchor)) = stack.pop() {
        if pos == n {
            // The gap [prev, n) continues, or a non-empty match starts exactly
            // at n (if one can).
            let can_close = prev < n && re.stream_match(&chars, n).0.contains(&MatchEnd::Beyond);
            let a = if can_close { anchor.min(prev) } else { anchor };
            out.push(split(&closed, prev, a));
            if can_close {
                let mut c = closed.clone();
                c.push((prev, n));
                out.push(split(&c, n, a));
            }
            continue;
        }
        let (ends, certain) = info[pos]
            .get_or_insert_with(|| re.stream_match(&chars, pos))
            .clone();
        let options =
            ends.iter().filter(|e| **e != MatchEnd::At(pos)).count() + usize::from(!certain);
        let anchor = if options > 1 {
            anchor.min(prev)
        } else {
            anchor
        };
        let mut with_gap = closed.clone();
        if prev < pos {
            with_gap.push((prev, pos));
        }
        for e in ends {
            match e {
                MatchEnd::At(e) if e > pos => {
                    let mut c = with_gap.clone();
                    c.push((pos, e));
                    stack.push((e, e, c, anchor));
                }
                MatchEnd::At(_) => {}
                MatchEnd::Beyond => out.push(split(&with_gap, pos, anchor)),
            }
        }
        if !certain {
            stack.push((pos + 1, prev, closed, anchor));
        }
    }
    dedup_splits(&mut out);
    out
}

/// See [`PreTokenizer::piece_can_hold`], for one Isolated regex split.
fn regex_piece_can_hold(re: &Regex, text: &str, partial: bool) -> bool {
    let mut chars: Vec<char> = Vec::with_capacity(text.len());
    chars.extend(text.chars());
    let n = chars.len();
    let (ends, certain) = re.stream_match(&chars, 0);
    // A match piece that continues, or ends exactly at the end.
    if ends.contains(&MatchEnd::Beyond) || (!partial && n > 0 && ends.contains(&MatchEnd::At(n))) {
        return true;
    }
    // A gap piece: no match may be forced to start inside it.
    !certain && (1..n).all(|k| !re.stream_match(&chars, k).1)
}

/// Removes splits with the same pieces, keeping the earliest anchor. The
/// lists are short (a handful of hypotheses), so a quadratic scan beats
/// hashing the piece lists.
fn dedup_splits(v: &mut Vec<PrefixSplit>) {
    if v.len() < 2 {
        return;
    }
    let mut out: Vec<PrefixSplit> = Vec::with_capacity(v.len());
    for x in v.drain(..) {
        match out
            .iter_mut()
            .find(|y| y.open == x.open && y.closed == x.closed)
        {
            Some(y) => y.anchor = y.anchor.min(x.anchor),
            None => out.push(x),
        }
    }
    *v = out;
}

/// Whether `re` matches a non-empty prefix of every one-character string,
/// checked on characters from every general category we could name. Used to
/// accept inverted `Removed` splits, which drop text only between matches.
fn matches_every_char(re: &Regex) -> bool {
    let probes = (0u32..0x250).filter_map(char::from_u32).chain(
        "ßжЖ中あア한ि्ँ٣²½€—“”«»‐…\u{3000}\u{200B}\u{FEFF}\u{0301}\u{2028}🤗🎉𝔸ﬁＡ１।۔،".chars(),
    );
    probes
        .into_iter()
        .all(|c| re.match_full(&[c], 0).is_some_and(|e| e > 0))
}

/// Splits `text` (as chars, with byte offsets) by `re` according to `behavior`.
fn regex_split(
    re: &Regex,
    behavior: SplitBehavior,
    text: &str,
    range: Range<usize>,
) -> Vec<Range<usize>> {
    let sub = &text[range.clone()];
    let chars: Vec<char> = sub.chars().collect();
    let mut offs: Vec<usize> = sub.char_indices().map(|(i, _)| i + range.start).collect();
    offs.push(range.end);
    // Non-overlapping leftmost matches, as (start char, end char).
    let mut matches = Vec::new();
    let mut pos = 0;
    while pos < chars.len() {
        match re.match_full(&chars, pos) {
            Some(e) if e > pos => {
                matches.push((pos, e));
                pos = e;
            }
            _ => pos += 1,
        }
    }
    // Pieces as (start, end, is_match) covering the whole range.
    let mut parts: Vec<(usize, usize, bool)> = Vec::new();
    let mut prev = 0;
    for &(s, e) in &matches {
        if s > prev {
            parts.push((prev, s, false));
        }
        parts.push((s, e, true));
        prev = e;
    }
    if prev < chars.len() {
        parts.push((prev, chars.len(), false));
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    match behavior {
        SplitBehavior::Isolated => out = parts.iter().map(|&(s, e, _)| (s, e)).collect(),
        SplitBehavior::Removed => {
            out = parts
                .iter()
                .filter(|p| !p.2)
                .map(|&(s, e, _)| (s, e))
                .collect()
        }
        SplitBehavior::MergedWithPrevious => {
            let mut prev_match = false;
            for &(s, e, m) in &parts {
                if m && !out.is_empty() && !prev_match {
                    out.last_mut().unwrap().1 = e;
                } else {
                    out.push((s, e));
                }
                prev_match = m;
            }
        }
        SplitBehavior::MergedWithNext => {
            let mut pending: Option<usize> = None;
            for &(s, e, m) in &parts {
                if m {
                    if let Some(ps) = pending {
                        out.push((ps, s));
                    }
                    pending = Some(s);
                } else {
                    out.push((pending.take().unwrap_or(s), e));
                }
            }
            if let Some(ps) = pending {
                out.push((ps, chars.len()));
            }
        }
        SplitBehavior::Contiguous => {
            let mut prev_match = false;
            for &(s, e, m) in &parts {
                if m && prev_match {
                    out.last_mut().unwrap().1 = e;
                } else {
                    out.push((s, e));
                }
                prev_match = m;
            }
        }
    }
    out.into_iter()
        .filter(|(s, e)| e > s)
        .map(|(s, e)| offs[s]..offs[e])
        .collect()
}

impl PreTokenizer {
    /// Text transformation applied before splitting.
    pub fn transform(&self, text: &str) -> String {
        self.transform_with(text, true)
    }

    /// Text transformation for a segment; `first` tells whether the segment
    /// starts the input (relevant for Metaspace's `first` prepend scheme).
    pub fn transform_with(&self, text: &str, first: bool) -> String {
        match self {
            PreTokenizer::Sequence(v) => {
                let mut t = text.to_string();
                for p in v {
                    t = p.transform_with(&t, first);
                }
                t
            }
            PreTokenizer::ByteLevel {
                add_prefix_space: true,
                ..
            } => {
                if text.is_empty() || text.starts_with(' ') {
                    text.to_string()
                } else {
                    format!(" {text}")
                }
            }
            PreTokenizer::Metaspace {
                replacement,
                prepend,
                ..
            } => {
                let r = replacement.to_string();
                let mut t = text.replace(' ', &r);
                let wants = match prepend {
                    PrependScheme::Always => true,
                    PrependScheme::First => first,
                    PrependScheme::Never => false,
                };
                if wants && !t.is_empty() && !t.starts_with(&r) {
                    t.insert_str(0, &r);
                }
                t
            }
            _ => text.to_string(),
        }
    }

    /// Piece boundaries over already-transformed text.
    pub fn split(&self, text: &str) -> Vec<Range<usize>> {
        if text.is_empty() {
            return Vec::new();
        }
        self.split_ranges(text, vec![0..text.len()])
    }

    fn split_ranges(&self, text: &str, pieces: Vec<Range<usize>>) -> Vec<Range<usize>> {
        match self {
            PreTokenizer::Sequence(v) => {
                let mut p = pieces;
                for x in v {
                    p = x.split_ranges(text, p);
                }
                p
            }
            PreTokenizer::Split { regex, behavior } => pieces
                .into_iter()
                .flat_map(|r| regex_split(regex, *behavior, text, r))
                .collect(),
            PreTokenizer::ByteLevel {
                regex: Some(re), ..
            } => pieces
                .into_iter()
                .flat_map(|r| regex_split(re, SplitBehavior::Isolated, text, r))
                .collect(),
            PreTokenizer::ByteLevel { regex: None, .. } => pieces,
            PreTokenizer::Metaspace {
                replacement, split, ..
            } => {
                if !*split {
                    return pieces;
                }
                let mut out = Vec::new();
                for r in pieces {
                    let mut start = r.start;
                    for (i, c) in text[r.clone()].char_indices() {
                        let at = r.start + i;
                        if c == *replacement && at > start {
                            out.push(start..at);
                            start = at;
                        }
                    }
                    if r.end > start {
                        out.push(start..r.end);
                    }
                }
                out
            }
            PreTokenizer::Digits { individual } => {
                let re = Regex::new(if *individual { r"\p{N}" } else { r"\p{N}+" })
                    .expect("static pattern");
                pieces
                    .into_iter()
                    .flat_map(|r| regex_split(&re, SplitBehavior::Isolated, text, r))
                    .collect()
            }
        }
    }

    /// Every way the pretokenizer may split `text` when `text` is a prefix of
    /// a longer (or equal) string: a superset of the splits of the prefix
    /// reachable by some continuation. `text` must be in the transformed
    /// space and end on a character boundary.
    pub fn split_prefix(&self, text: &str) -> Vec<PrefixSplit> {
        let mut out = self.split_prefix_continuing(text);
        out.extend(self.split_prefix_ended(text));
        dedup_splits(&mut out);
        out
    }

    /// The splits of [`PreTokenizer::split_prefix`] for the empty
    /// continuation alone: the text ends here, its last piece either open
    /// or closed.
    pub fn split_prefix_ended(&self, text: &str) -> Vec<PrefixSplit> {
        let mut out = Vec::with_capacity(2);
        let full = self.split(text);
        if let Some(last) = full.last() {
            let anchor = if self.restartable() { last.start } else { 0 };
            out.push(PrefixSplit {
                closed: full[..full.len() - 1].to_vec(),
                open: last.start,
                anchor,
            });
        }
        let anchor = if self.restartable() { text.len() } else { 0 };
        out.push(PrefixSplit {
            closed: full,
            open: text.len(),
            anchor,
        });
        out
    }

    /// Like [`PreTokenizer::split_prefix`], for a `text` known to continue
    /// (non-empty continuation).
    pub fn split_prefix_continuing(&self, text: &str) -> Vec<PrefixSplit> {
        self.stream_range(text, 0..text.len())
    }

    /// Streaming split of `text[range]` where the text continues past
    /// `range.end`.
    fn stream_range(&self, text: &str, range: Range<usize>) -> Vec<PrefixSplit> {
        match self {
            PreTokenizer::Sequence(v) => {
                // The anchor of the first stage's open piece is a restart point
                // for all later stages, which split inside it.
                let mut hyps = vec![PrefixSplit {
                    closed: Vec::new(),
                    open: range.start,
                    anchor: usize::MAX,
                }];
                for x in v {
                    let mut next = Vec::new();
                    for h in hyps {
                        let closed = x.split_ranges(text, h.closed);
                        for s in x.stream_range(text, h.open..range.end) {
                            let mut c = closed.clone();
                            c.extend(s.closed);
                            next.push(PrefixSplit {
                                closed: c,
                                open: s.open,
                                anchor: h.anchor.min(s.anchor),
                            });
                        }
                    }
                    dedup_splits(&mut next);
                    hyps = next;
                }
                hyps
            }
            PreTokenizer::Split { regex, behavior } => {
                assert!(
                    *behavior == SplitBehavior::Isolated,
                    "streaming split supports only the Isolated behavior"
                );
                regex_stream_split(regex, text, range)
            }
            PreTokenizer::ByteLevel {
                regex: Some(re), ..
            } => regex_stream_split(re, text, range),
            PreTokenizer::ByteLevel { regex: None, .. } => {
                vec![PrefixSplit::new(Vec::new(), range.start)]
            }
            PreTokenizer::Metaspace {
                replacement, split, ..
            } => {
                if !*split || range.is_empty() {
                    return vec![PrefixSplit::new(Vec::new(), range.start)];
                }
                let mut closed = Vec::new();
                let mut start = range.start;
                for (i, c) in text[range.clone()].char_indices() {
                    let at = range.start + i;
                    if c == *replacement && at > start {
                        closed.push(start..at);
                        start = at;
                    }
                }
                let mut ended = closed.clone();
                ended.push(start..range.end);
                vec![
                    PrefixSplit::new(closed, start),
                    // The next character is the replacement character.
                    PrefixSplit {
                        closed: ended,
                        open: range.end,
                        anchor: start,
                    },
                ]
            }
            PreTokenizer::Digits { individual } => {
                let re = Regex::new(if *individual { r"\p{N}" } else { r"\p{N}+" })
                    .expect("static pattern");
                regex_stream_split(&re, text, range)
            }
        }
    }

    /// Fast check: can a piece that starts at the beginning of `text` contain
    /// all of it (and continue past it, if `partial`: the text continues
    /// inside a character)? Equivalent to looking for a split of `text` with
    /// the piece at 0 open, or closed exactly at the end. `None` when no fast
    /// path applies (several splitting stages).
    pub fn piece_can_hold(&self, text: &str, partial: bool) -> Option<bool> {
        match self {
            PreTokenizer::Sequence(v) => {
                let mut splitting = v.iter().filter(|x| x.splits());
                match (splitting.next(), splitting.next()) {
                    (None, _) => Some(true),
                    (Some(x), None) => x.piece_can_hold(text, partial),
                    _ => None,
                }
            }
            PreTokenizer::Split {
                regex,
                behavior: SplitBehavior::Isolated,
            } => Some(regex_piece_can_hold(regex, text, partial)),
            PreTokenizer::Split { .. } => None,
            PreTokenizer::ByteLevel {
                regex: Some(re), ..
            } => Some(regex_piece_can_hold(re, text, partial)),
            PreTokenizer::ByteLevel { regex: None, .. } => Some(true),
            PreTokenizer::Metaspace {
                replacement, split, ..
            } => Some(!*split || !text.chars().skip(1).any(|c| c == *replacement)),
            PreTokenizer::Digits { individual } => {
                let re = Regex::new(if *individual { r"\p{N}" } else { r"\p{N}+" })
                    .expect("static pattern");
                Some(regex_piece_can_hold(&re, text, partial))
            }
        }
    }

    /// Appends a signature of `c`: characters with equal signatures are
    /// interchangeable for splitting (see [`Regex::char_signature`]). Stages
    /// are separated by a marker.
    pub fn char_signature(&self, c: char, out: &mut Vec<u32>) {
        const SEP: u32 = u32::MAX;
        match self {
            PreTokenizer::Sequence(v) => {
                for x in v {
                    x.char_signature(c, out);
                    out.push(SEP);
                }
            }
            PreTokenizer::Split { regex, .. }
            | PreTokenizer::ByteLevel {
                regex: Some(regex), ..
            } => regex.char_signature(c, out),
            PreTokenizer::ByteLevel { regex: None, .. } => {}
            PreTokenizer::Metaspace { replacement, .. } => {
                if c == *replacement {
                    out.push(0);
                }
            }
            PreTokenizer::Digits { .. } => {
                if Regex::new(r"\p{N}")
                    .expect("static pattern")
                    .match_full(&[c], 0)
                    .is_some()
                {
                    out.push(0);
                }
            }
        }
    }

    /// Whether every piece start is a restart point: at most one stage splits.
    fn restartable(&self) -> bool {
        match self {
            PreTokenizer::Sequence(v) => v.iter().filter(|x| x.splits()).count() <= 1,
            _ => true,
        }
    }

    fn splits(&self) -> bool {
        match self {
            PreTokenizer::Sequence(v) => v.iter().any(Self::splits),
            PreTokenizer::ByteLevel { regex, .. } => regex.is_some(),
            PreTokenizer::Metaspace { split, .. } => *split,
            _ => true,
        }
    }

    /// Whether [`PreTokenizer::split_prefix`] supports this pretokenizer.
    pub fn supports_streaming(&self) -> bool {
        match self {
            PreTokenizer::Sequence(v) => v.iter().all(Self::supports_streaming),
            PreTokenizer::Split { behavior, .. } => *behavior == SplitBehavior::Isolated,
            _ => true,
        }
    }

    /// Drops `Split` stages whose pattern is exactly the character `c`. They
    /// are no-ops when the normalizer never outputs `c`: Gemma replaces every
    /// space with `▁` and then splits on spaces. Returns `None` when nothing
    /// is left.
    pub fn without_literal_split(self, c: char) -> Option<Self> {
        let lit = regex_syntax::escape(&c.to_string());
        match self {
            PreTokenizer::Split { ref regex, .. } if regex.as_str() == lit => None,
            PreTokenizer::Sequence(v) => {
                let v: Vec<_> = v
                    .into_iter()
                    .filter_map(|p| p.without_literal_split(c))
                    .collect();
                (!v.is_empty()).then_some(PreTokenizer::Sequence(v))
            }
            p => Some(p),
        }
    }

    /// Parses the `pre_tokenizer` field of a `tokenizer.json`.
    pub fn from_json(v: &serde_json::Value) -> Result<Option<Self>, String> {
        if v.is_null() {
            return Ok(None);
        }
        let ty = v["type"].as_str().ok_or("pre_tokenizer without type")?;
        let p = match ty {
            "Sequence" => {
                let mut out = Vec::new();
                for x in v["pretokenizers"]
                    .as_array()
                    .ok_or("Sequence without pretokenizers")?
                {
                    if let Some(p) = Self::from_json(x)? {
                        out.push(p);
                    }
                }
                PreTokenizer::Sequence(out)
            }
            "Split" => {
                let pat = if let Some(r) = v["pattern"]["Regex"].as_str() {
                    r.to_string()
                } else if let Some(s) = v["pattern"]["String"].as_str() {
                    regex_syntax::escape(s)
                } else {
                    return Err("Split without pattern".into());
                };
                let mut behavior = match v["behavior"].as_str().unwrap_or("Isolated") {
                    "Isolated" => SplitBehavior::Isolated,
                    "Removed" => SplitBehavior::Removed,
                    "MergedWithPrevious" => SplitBehavior::MergedWithPrevious,
                    "MergedWithNext" => SplitBehavior::MergedWithNext,
                    "Contiguous" => SplitBehavior::Contiguous,
                    b => return Err(format!("unknown split behavior {b}")),
                };
                let regex = Regex::new(&pat).map_err(|e| e.0)?;
                if v["invert"].as_bool().unwrap_or(false) {
                    // Inverting swaps the roles of matches and gaps. Isolated
                    // keeps both as pieces either way. Removed then drops the
                    // gaps, which never exist when every character starts a
                    // match (true of the tiktoken-style patterns of OLMo 2
                    // and StableLM 2): then it is Isolated too.
                    behavior = match behavior {
                        SplitBehavior::Isolated => SplitBehavior::Isolated,
                        SplitBehavior::Removed if matches_every_char(&regex) => {
                            SplitBehavior::Isolated
                        }
                        _ => {
                            return Err(
                                "inverted Split that can drop or merge text is not supported"
                                    .into(),
                            )
                        }
                    };
                }
                PreTokenizer::Split { regex, behavior }
            }
            "Punctuation" => {
                // HF: ASCII punctuation or Unicode general category P*.
                let class = r"[\p{P}\x21-\x2F\x3A-\x40\x5B-\x60\x7B-\x7E]";
                let (pat, behavior) = match v["behavior"].as_str().unwrap_or("Isolated") {
                    // Runs of punctuation are one piece.
                    "Contiguous" => (format!("{class}+"), SplitBehavior::Isolated),
                    "Isolated" => (class.to_string(), SplitBehavior::Isolated),
                    "Removed" => (class.to_string(), SplitBehavior::Removed),
                    "MergedWithPrevious" => (class.to_string(), SplitBehavior::MergedWithPrevious),
                    "MergedWithNext" => (class.to_string(), SplitBehavior::MergedWithNext),
                    b => return Err(format!("unknown split behavior {b}")),
                };
                PreTokenizer::Split {
                    regex: Regex::new(&pat).expect("static pattern"),
                    behavior,
                }
            }
            "ByteLevel" => PreTokenizer::ByteLevel {
                add_prefix_space: v["add_prefix_space"].as_bool().unwrap_or(false),
                regex: if v["use_regex"].as_bool().unwrap_or(true) {
                    Some(Regex::new(GPT2_PATTERN).expect("static pattern"))
                } else {
                    None
                },
            },
            "Metaspace" => {
                let replacement = v["replacement"]
                    .as_str()
                    .and_then(|s| s.chars().next())
                    .unwrap_or('▁');
                let prepend = match v["prepend_scheme"].as_str() {
                    Some("always") => PrependScheme::Always,
                    Some("first") => PrependScheme::First,
                    Some("never") => PrependScheme::Never,
                    _ => {
                        if v["add_prefix_space"].as_bool().unwrap_or(true) {
                            PrependScheme::Always
                        } else {
                            PrependScheme::Never
                        }
                    }
                };
                PreTokenizer::Metaspace {
                    replacement,
                    prepend,
                    split: v["split"].as_bool().unwrap_or(true),
                }
            }
            "Digits" => PreTokenizer::Digits {
                individual: v["individual_digits"].as_bool().unwrap_or(false),
            },
            other => return Err(format!("unsupported pre_tokenizer {other}")),
        };
        Ok(Some(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces<'a>(t: &'a str, r: &[Range<usize>]) -> Vec<&'a str> {
        r.iter().map(|x| &t[x.clone()]).collect()
    }

    #[test]
    fn byte_level_gpt2_split() {
        let p = PreTokenizer::ByteLevel {
            add_prefix_space: false,
            regex: Some(Regex::new(GPT2_PATTERN).unwrap()),
        };
        let t = p.transform("Hello  world!");
        assert_eq!(pieces(&t, &p.split(&t)), vec!["Hello", " ", " world", "!"]);
    }

    #[test]
    fn metaspace_transform_and_split() {
        let p = PreTokenizer::Metaspace {
            replacement: '▁',
            prepend: PrependScheme::Always,
            split: true,
        };
        let t = p.transform("Hello world");
        assert_eq!(t, "▁Hello▁world");
        assert_eq!(pieces(&t, &p.split(&t)), vec!["▁Hello", "▁world"]);
    }

    #[test]
    fn split_behaviors() {
        let re = Regex::new("-").unwrap();
        let t = "a-b--c";
        let r = |b| pieces(t, &regex_split(&re, b, t, 0..t.len()));
        assert_eq!(
            r(SplitBehavior::Isolated),
            vec!["a", "-", "b", "-", "-", "c"]
        );
        assert_eq!(r(SplitBehavior::Removed), vec!["a", "b", "c"]);
        assert_eq!(
            r(SplitBehavior::MergedWithPrevious),
            vec!["a-", "b-", "-", "c"]
        );
        assert_eq!(r(SplitBehavior::MergedWithNext), vec!["a", "-b", "-", "-c"]);
        assert_eq!(r(SplitBehavior::Contiguous), vec!["a", "-", "b", "--", "c"]);
    }

    #[test]
    fn digits() {
        let p = PreTokenizer::Digits { individual: true };
        assert_eq!(pieces("a12b", &p.split("a12b")), vec!["a", "1", "2", "b"]);
    }
}
