//! A small leftmost-first regex engine for tokenizer pretokenization patterns,
//! with an exact *streaming* mode.
//!
//! Tokenizer pretokenizers split text with patterns such as
//!
//! ```text
//! 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//! ```
//!
//! and HuggingFace `tokenizers` evaluates them with Oniguruma's backtracking
//! (leftmost-first, greedy) semantics. When the text is only a *prefix* of
//! what the user will eventually write, the split of its tail is not yet
//! determined: `" wor"` may grow into `" world"`, and whether `"\n "` is one
//! piece depends on the next character because of `(?!\S)`.
//!
//! This engine is a Pike VM over Unicode scalar values in which threads keep
//! their priority order, which reproduces backtracking leftmost-first results
//! for patterns without backreferences. [`Regex::match_at`] additionally
//! supports `eof = false`: instead of one answer it returns *every* match end
//! that some continuation of the text could produce (a sound
//! over-approximation), including [`MatchEnd::Beyond`] when the match could
//! extend past the known text.
//!
//! Parsing and Unicode class resolution are delegated to `regex-syntax`.
//! Lookahead groups `(?=...)`/`(?!...)`, which `regex-syntax` rejects, are cut
//! out beforehand, replaced by private-use placeholder characters, and compiled
//! as separate anchored sub-programs.

use regex_syntax::hir::{Class, Hir, HirKind, Look};
use std::fmt;

/// Error raised for unsupported or malformed patterns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexError(pub String);

impl fmt::Display for RegexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "regex error: {}", self.0)
    }
}

impl std::error::Error for RegexError {}

/// First code point of the private-use range used for lookaround placeholders.
const PLACEHOLDER_BASE: u32 = 0xF0000;

#[derive(Clone, Debug)]
enum Inst {
    Char(char),
    Class(u32),
    Split(u32, u32),
    Jmp(u32),
    /// Lookahead sub-program `id`; `negate` for `(?!...)`.
    Look {
        id: u32,
        negate: bool,
    },
    Assert(Anchor),
    Match,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Anchor {
    Start,
    End,
}

#[derive(Clone, Debug, Default)]
struct Prog {
    insts: Vec<Inst>,
}

/// A compiled pattern.
#[derive(Clone, Debug)]
pub struct Regex {
    pattern: String,
    main: Prog,
    looks: Vec<Prog>,
    classes: Vec<Vec<(char, char)>>,
}

/// A possible end of a match that starts at a given position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MatchEnd {
    /// The match ends at this char index (within the known text).
    At(usize),
    /// The match could continue past the end of the known text.
    Beyond,
}

/// Three-valued logic for assertions evaluated on incomplete text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tri {
    True,
    False,
    Unknown,
}

impl Regex {
    /// Compiles `pattern`.
    pub fn new(pattern: &str) -> Result<Self, RegexError> {
        let (main_src, look_srcs) = extract_lookarounds(pattern)?;
        let mut re = Regex {
            pattern: pattern.to_string(),
            main: Prog::default(),
            looks: Vec::new(),
            classes: Vec::new(),
        };
        for (src, _neg) in &look_srcs {
            let hir = parse(src)?;
            let mut p = Prog::default();
            re.compile(&hir, &mut p, look_srcs.len())?;
            p.insts.push(Inst::Match);
            re.looks.push(p);
        }
        let hir = parse(&main_src)?;
        let mut p = Prog::default();
        re.compile(&hir, &mut p, look_srcs.len())?;
        p.insts.push(Inst::Match);
        // regex-syntax may fold single-character alternatives into a class; a
        // placeholder swallowed that way would silently drop a lookaround.
        let nlook_insts = p
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Look { .. }))
            .count();
        if nlook_insts < look_srcs.len() {
            return Err(RegexError("lookaround could not be placed".into()));
        }
        re.main = p;
        // Record polarity of each lookaround in its Look instructions.
        for inst in re.main.insts.iter_mut() {
            if let Inst::Look { id, negate } = inst {
                *negate = look_srcs[*id as usize].1;
            }
        }
        Ok(re)
    }

    /// The source pattern.
    pub fn as_str(&self) -> &str {
        &self.pattern
    }

    fn compile(&mut self, hir: &Hir, p: &mut Prog, nlooks: usize) -> Result<(), RegexError> {
        match hir.kind() {
            HirKind::Empty => {}
            HirKind::Literal(lit) => {
                let s = std::str::from_utf8(&lit.0)
                    .map_err(|_| RegexError("non-UTF-8 literal".into()))?;
                for c in s.chars() {
                    let cp = c as u32;
                    if cp >= PLACEHOLDER_BASE && cp < PLACEHOLDER_BASE + nlooks as u32 {
                        p.insts.push(Inst::Look {
                            id: cp - PLACEHOLDER_BASE,
                            negate: false,
                        });
                    } else {
                        p.insts.push(Inst::Char(c));
                    }
                }
            }
            HirKind::Class(Class::Unicode(cls)) => {
                let ranges: Vec<(char, char)> =
                    cls.ranges().iter().map(|r| (r.start(), r.end())).collect();
                let id = self.classes.len() as u32;
                self.classes.push(ranges);
                p.insts.push(Inst::Class(id));
            }
            HirKind::Class(Class::Bytes(_)) => {
                return Err(RegexError("byte classes are not supported".into()))
            }
            HirKind::Look(look) => match look {
                Look::Start => p.insts.push(Inst::Assert(Anchor::Start)),
                Look::End => p.insts.push(Inst::Assert(Anchor::End)),
                other => return Err(RegexError(format!("unsupported assertion {other:?}"))),
            },
            HirKind::Capture(cap) => self.compile(&cap.sub, p, nlooks)?,
            HirKind::Concat(subs) => {
                for s in subs {
                    self.compile(s, p, nlooks)?;
                }
            }
            HirKind::Alternation(subs) => {
                // split L1, next ; L1: sub0 ; jmp end ; next: split L2, next2 ...
                let mut jumps = Vec::new();
                for (i, s) in subs.iter().enumerate() {
                    if i + 1 < subs.len() {
                        let split = p.insts.len();
                        p.insts.push(Inst::Split(0, 0));
                        let l1 = p.insts.len() as u32;
                        self.compile(s, p, nlooks)?;
                        jumps.push(p.insts.len());
                        p.insts.push(Inst::Jmp(0));
                        let next = p.insts.len() as u32;
                        p.insts[split] = Inst::Split(l1, next);
                    } else {
                        self.compile(s, p, nlooks)?;
                    }
                }
                let end = p.insts.len() as u32;
                for j in jumps {
                    p.insts[j] = Inst::Jmp(end);
                }
            }
            HirKind::Repetition(rep) => {
                for _ in 0..rep.min {
                    self.compile(&rep.sub, p, nlooks)?;
                }
                match rep.max {
                    None => {
                        // L: split body, out ; body ; jmp L ; out:
                        let l = p.insts.len();
                        p.insts.push(Inst::Split(0, 0));
                        let body = p.insts.len() as u32;
                        self.compile(&rep.sub, p, nlooks)?;
                        p.insts.push(Inst::Jmp(l as u32));
                        let out = p.insts.len() as u32;
                        p.insts[l] = if rep.greedy {
                            Inst::Split(body, out)
                        } else {
                            Inst::Split(out, body)
                        };
                    }
                    Some(max) => {
                        let extra = max.saturating_sub(rep.min);
                        let mut splits = Vec::new();
                        for _ in 0..extra {
                            let s = p.insts.len();
                            p.insts.push(Inst::Split(0, 0));
                            splits.push(s);
                            self.compile(&rep.sub, p, nlooks)?;
                        }
                        let out = p.insts.len() as u32;
                        for s in splits {
                            let body = s as u32 + 1;
                            p.insts[s] = if rep.greedy {
                                Inst::Split(body, out)
                            } else {
                                Inst::Split(out, body)
                            };
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn class_matches(&self, id: u32, c: char) -> bool {
        let r = &self.classes[id as usize];
        let i = r.partition_point(|&(_, hi)| hi < c);
        i < r.len() && r[i].0 <= c
    }

    /// Evaluates lookahead `id` anchored at `pos`.
    fn eval_look(&self, id: u32, text: &[char], pos: usize, eof: bool) -> Tri {
        let ends = self.run(&self.looks[id as usize], text, pos, eof);
        if ends.definite.is_some() {
            Tri::True
        } else if ends.possible.is_empty() && !ends.beyond {
            Tri::False
        } else {
            Tri::Unknown
        }
    }

    /// Finds the leftmost-first match anchored at `start` (a char index).
    ///
    /// With `eof = true` the text is complete and the result has at most one
    /// element. With `eof = false` the text is a prefix of an unknown string,
    /// and the result lists every end that some continuation could produce:
    /// a superset of the truly reachable outcomes. An empty result means no
    /// continuation can produce a match at `start`.
    pub fn match_at(&self, text: &[char], start: usize, eof: bool) -> Vec<MatchEnd> {
        let r = self.run(&self.main, text, start, eof);
        let mut out: Vec<MatchEnd> = r.possible.iter().map(|&e| MatchEnd::At(e)).collect();
        if let Some(e) = r.definite {
            out.push(MatchEnd::At(e));
        }
        if r.beyond {
            out.push(MatchEnd::Beyond);
        }
        out.sort();
        out.dedup();
        out
    }

    /// Appends to `out` an identifier of every character test in the pattern
    /// (literal or class, in the main program and in lookaheads) that `c`
    /// passes. Two strings whose characters have equal signatures behave
    /// identically under the pattern.
    pub fn char_signature(&self, c: char, out: &mut Vec<u32>) {
        let mut k = 0u32;
        for prog in std::iter::once(&self.main).chain(self.looks.iter()) {
            for inst in &prog.insts {
                let hit = match inst {
                    Inst::Char(x) => *x == c,
                    Inst::Class(id) => self.class_matches(*id, c),
                    _ => continue,
                };
                if hit {
                    out.push(k);
                }
                k += 1;
            }
        }
    }

    /// Like [`Regex::match_at`] with `eof = false`, also reporting whether a
    /// match at `start` is certain whatever the continuation: the second
    /// element is `true` when some match (possibly empty) is guaranteed and
    /// it is non-empty for every continuation in which it wins.
    pub fn stream_match(&self, text: &[char], start: usize) -> (Vec<MatchEnd>, bool) {
        let r = self.run(&self.main, text, start, false);
        let certain = r.definite.is_some_and(|e| e > start) && !r.possible.contains(&start);
        let mut out: Vec<MatchEnd> = r.possible.iter().map(|&e| MatchEnd::At(e)).collect();
        if let Some(e) = r.definite {
            out.push(MatchEnd::At(e));
        }
        if r.beyond {
            out.push(MatchEnd::Beyond);
        }
        out.sort();
        out.dedup();
        (out, certain)
    }

    /// Like [`Regex::match_at`] with `eof = true`, returning the end index.
    pub fn match_full(&self, text: &[char], start: usize) -> Option<usize> {
        self.run(&self.main, text, start, true).definite
    }

    fn run(&self, prog: &Prog, text: &[char], start: usize, eof: bool) -> RunResult {
        // Thread lists and the visited table are reused across runs: the
        // pretokenizer checks of a cover make many short runs.
        type Scratch = (Vec<Thread>, Vec<Thread>, Vec<u32>);
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<Scratch>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let (mut clist, mut nlist, mut seen) =
            SCRATCH.with(|s| s.borrow_mut().pop()).unwrap_or_default();
        clist.clear();
        seen.clear();
        seen.resize(prog.insts.len(), u32::MAX);
        let res = self.run_with(prog, text, start, eof, &mut clist, &mut nlist, &mut seen);
        SCRATCH.with(|s| s.borrow_mut().push((clist, nlist, seen)));
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with(
        &self,
        prog: &Prog,
        text: &[char],
        start: usize,
        eof: bool,
        clist: &mut Vec<Thread>,
        nlist: &mut Vec<Thread>,
        seen: &mut [u32],
    ) -> RunResult {
        let n = text.len();
        let mut res = RunResult::default();
        let mut gen = 0u32;
        self.add(prog, clist, seen, gen, 0, false, text, start, eof);
        let mut pos = start;
        loop {
            gen += 1;
            nlist.clear();
            for th in clist.iter() {
                match &prog.insts[th.pc as usize] {
                    Inst::Match => {
                        if th.cond {
                            res.possible.push(pos);
                        } else {
                            // Leftmost-first: this thread beats every
                            // lower-priority thread; cut them.
                            res.definite = Some(pos);
                            break;
                        }
                    }
                    Inst::Char(_) | Inst::Class(_) => {
                        if pos < n {
                            let c = text[pos];
                            let ok = match &prog.insts[th.pc as usize] {
                                Inst::Char(x) => *x == c,
                                Inst::Class(id) => self.class_matches(*id, c),
                                _ => unreachable!(),
                            };
                            if ok {
                                self.add(
                                    prog,
                                    nlist,
                                    seen,
                                    gen,
                                    th.pc + 1,
                                    th.cond,
                                    text,
                                    pos + 1,
                                    eof,
                                );
                            }
                        } else if !eof {
                            res.beyond = true;
                        }
                    }
                    _ => unreachable!("closure leaves only consuming states"),
                }
            }
            if nlist.is_empty() || pos >= n {
                break;
            }
            std::mem::swap(clist, nlist);
            pos += 1;
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        prog: &Prog,
        list: &mut Vec<Thread>,
        seen: &mut [u32],
        gen: u32,
        pc: u32,
        cond: bool,
        text: &[char],
        pos: usize,
        eof: bool,
    ) {
        if seen[pc as usize] == gen {
            return;
        }
        seen[pc as usize] = gen;
        match prog.insts[pc as usize] {
            Inst::Jmp(t) => self.add(prog, list, seen, gen, t, cond, text, pos, eof),
            Inst::Split(a, b) => {
                self.add(prog, list, seen, gen, a, cond, text, pos, eof);
                self.add(prog, list, seen, gen, b, cond, text, pos, eof);
            }
            Inst::Look { id, negate } => {
                let mut t = self.eval_look(id, text, pos, eof);
                if negate {
                    t = match t {
                        Tri::True => Tri::False,
                        Tri::False => Tri::True,
                        Tri::Unknown => Tri::Unknown,
                    };
                }
                match t {
                    Tri::True => self.add(prog, list, seen, gen, pc + 1, cond, text, pos, eof),
                    Tri::Unknown => self.add(prog, list, seen, gen, pc + 1, true, text, pos, eof),
                    Tri::False => {}
                }
            }
            Inst::Assert(a) => {
                let t = match a {
                    Anchor::Start => {
                        if pos == 0 {
                            Tri::True
                        } else {
                            Tri::False
                        }
                    }
                    Anchor::End => {
                        if pos < text.len() {
                            Tri::False
                        } else if eof {
                            Tri::True
                        } else {
                            Tri::Unknown
                        }
                    }
                };
                match t {
                    Tri::True => self.add(prog, list, seen, gen, pc + 1, cond, text, pos, eof),
                    Tri::Unknown => self.add(prog, list, seen, gen, pc + 1, true, text, pos, eof),
                    Tri::False => {}
                }
            }
            Inst::Char(_) | Inst::Class(_) | Inst::Match => list.push(Thread { pc, cond }),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Thread {
    pc: u32,
    /// The thread passed an assertion whose truth depends on unseen text.
    cond: bool,
}

#[derive(Default, Debug)]
struct RunResult {
    /// End of the best unconditional match found so far.
    definite: Option<usize>,
    /// Ends of conditional matches that may win.
    possible: Vec<usize>,
    /// Some thread was still consuming at the end of non-final text.
    beyond: bool,
}

fn parse(src: &str) -> Result<Hir, RegexError> {
    regex_syntax::ParserBuilder::new()
        .unicode(true)
        .utf8(true)
        .build()
        .parse(src)
        .map_err(|e| RegexError(e.to_string()))
}

/// Cuts `(?=...)` and `(?!...)` groups out of `pattern`, replacing each with a
/// placeholder escape. Returns the rewritten pattern and the lookaround bodies
/// with their polarity (`true` = negative).
fn extract_lookarounds(pattern: &str) -> Result<(String, Vec<(String, bool)>), RegexError> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::new();
    let mut looks = Vec::new();
    let mut i = 0;
    let mut in_class = false;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' {
            out.push(c);
            if i + 1 < chars.len() {
                out.push(chars[i + 1]);
            }
            i += 2;
            continue;
        }
        if in_class {
            if c == ']' {
                in_class = false;
            }
            out.push(c);
            i += 1;
            continue;
        }
        if c == '[' {
            in_class = true;
            out.push(c);
            // A ']' right after '[' or '[^' is a literal.
            if i + 1 < chars.len() && chars[i + 1] == '^' {
                out.push('^');
                i += 1;
            }
            if i + 1 < chars.len() && chars[i + 1] == ']' {
                out.push(']');
                i += 1;
            }
            i += 1;
            continue;
        }
        if c == '(' && i + 2 < chars.len() && chars[i + 1] == '?' {
            if chars[i + 2] == '<' && i + 3 < chars.len() && matches!(chars[i + 3], '=' | '!') {
                return Err(RegexError("lookbehind is not supported".into()));
            }
            if matches!(chars[i + 2], '=' | '!') {
                let negate = chars[i + 2] == '!';
                let body_start = i + 3;
                let end = find_group_end(&chars, body_start)?;
                let body: String = chars[body_start..end].iter().collect();
                // Nested lookarounds inside the body are not supported.
                if body.contains("(?=") || body.contains("(?!") {
                    return Err(RegexError("nested lookaround is not supported".into()));
                }
                let id = looks.len() as u32;
                looks.push((body, negate));
                out.push_str(&format!("\\x{{{:X}}}", PLACEHOLDER_BASE + id));
                i = end + 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    Ok((out, looks))
}

/// Given the index just after `(?=`, returns the index of the matching `)`.
fn find_group_end(chars: &[char], mut i: usize) -> Result<usize, RegexError> {
    let mut depth = 1usize;
    let mut in_class = false;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' {
            i += 2;
            continue;
        }
        if in_class {
            if c == ']' {
                in_class = false;
            }
        } else if c == '[' {
            in_class = true;
            if i + 1 < chars.len() && chars[i + 1] == '^' {
                i += 1;
            }
            if i + 1 < chars.len() && chars[i + 1] == ']' {
                i += 1;
            }
        } else if c == '(' {
            depth += 1;
        } else if c == ')' {
            depth -= 1;
            if depth == 0 {
                return Ok(i);
            }
        }
        i += 1;
    }
    Err(RegexError("unbalanced lookaround group".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPT2: &str =
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    fn split_full(re: &Regex, s: &str) -> Vec<String> {
        let t = chars(s);
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < t.len() {
            match re.match_full(&t, pos) {
                Some(e) if e > pos => {
                    out.push(t[pos..e].iter().collect());
                    pos = e;
                }
                _ => {
                    out.push(t[pos].to_string());
                    pos += 1;
                }
            }
        }
        out
    }

    #[test]
    fn gpt2_full_splits() {
        let re = Regex::new(GPT2).unwrap();
        assert_eq!(split_full(&re, "Hello world"), vec!["Hello", " world"]);
        assert_eq!(split_full(&re, "I'm 42!"), vec!["I", "'m", " 42", "!"]);
        // `\s+(?!\S)` leaves the last space to attach to the next word.
        assert_eq!(split_full(&re, "a   b"), vec!["a", "  ", " b"]);
        assert_eq!(split_full(&re, "a  "), vec!["a", "  "]);
    }

    #[test]
    fn alternation_is_leftmost_first_not_longest() {
        let re = Regex::new("a|ab").unwrap();
        assert_eq!(re.match_full(&chars("ab"), 0), Some(1));
        let re = Regex::new("ab|a").unwrap();
        assert_eq!(re.match_full(&chars("ab"), 0), Some(2));
    }

    #[test]
    fn bounded_repetition() {
        let re = Regex::new(r"\p{N}{1,3}").unwrap();
        assert_eq!(re.match_full(&chars("12345"), 0), Some(3));
        assert_eq!(re.match_full(&chars("12345"), 3), Some(5));
    }

    #[test]
    fn case_insensitive_group() {
        let re = Regex::new(r"(?i:'s|'t)").unwrap();
        assert_eq!(re.match_full(&chars("'S"), 0), Some(2));
        assert_eq!(re.match_full(&chars("'x"), 0), None);
    }

    #[test]
    fn streaming_word_may_continue() {
        let re = Regex::new(GPT2).unwrap();
        // " wor" could become " world".
        assert_eq!(
            re.match_at(&chars(" wor"), 0, false),
            vec![MatchEnd::At(4), MatchEnd::Beyond]
        );
        // With the text final, it ends here.
        assert_eq!(re.match_at(&chars(" wor"), 0, true), vec![MatchEnd::At(4)]);
        // A word followed by a space is settled.
        assert_eq!(
            re.match_at(&chars("hi there"), 0, false),
            vec![MatchEnd::At(2)]
        );
    }

    #[test]
    fn streaming_lookahead_is_ambiguous_at_the_end() {
        let re = Regex::new(GPT2).unwrap();
        // Two trailing spaces: if a letter follows, the first space is a piece
        // on its own (`\s+(?!\S)`) and the second joins the word; if more
        // spaces or the end follow, both spaces group together.
        let ends = re.match_at(&chars("  "), 0, false);
        assert!(ends.contains(&MatchEnd::At(1)), "{ends:?}");
        assert!(ends.contains(&MatchEnd::At(2)), "{ends:?}");
        assert!(ends.contains(&MatchEnd::Beyond), "{ends:?}");
        assert_eq!(re.match_at(&chars("  "), 0, true), vec![MatchEnd::At(2)]);
    }

    #[test]
    fn lookaround_extraction() {
        let (s, looks) = extract_lookarounds(r"\s+(?!\S)|[(?!x)]").unwrap();
        assert_eq!(looks, vec![(r"\S".to_string(), true)]);
        assert!(s.ends_with("|[(?!x)]"));
        assert!(Regex::new(r"(?<=a)b").is_err());
    }
}
