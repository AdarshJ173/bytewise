//! A tokenizer pipeline loaded from a HuggingFace `tokenizer.json`:
//! normalizer -> pretokenizer (transform + split) -> model (BPE or Unigram).
//!
//! Everything downstream works in the *normalized space*: the string produced
//! by the normalizer and the pretokenizer's transforms. Token surfaces
//! ([`Vocab`]) are byte strings in that space, so the concatenated surfaces of
//! `encode(text)` always equal `normalize(text)`.

use crate::added::{AddedVocab, Segment};
use crate::boundary::{nfc_tail_alternatives, Alternatives};
use crate::bpe::{Bpe, BpeOptions};
use crate::normalizer::{Normalizer, Stability};
use crate::pretokenizer::PreTokenizer;
use crate::unigram::Unigram;
use crate::vocab::{SurfaceKind, Vocab};
use crate::TokenId;
use std::collections::HashMap;
use std::ops::Range;

/// The segmentation model.
#[derive(Clone, Debug)]
pub enum Model {
    /// Byte-pair encoding.
    Bpe(Bpe),
    /// Unigram language model.
    Unigram(Unigram),
}

impl Model {
    /// Whether the model can produce the byte `b` at all. Byte-level BPE
    /// vocabularies may lack base tokens for bytes absent from training data.
    pub fn represents_byte(&self, b: u8) -> bool {
        match self {
            Model::Bpe(m) => m.represents_byte(b),
            Model::Unigram(_) => true,
        }
    }

    /// Encodes one piece of normalized text.
    pub fn encode_piece(&self, piece: &[u8]) -> Vec<TokenId> {
        match self {
            Model::Bpe(m) => m.encode_piece(piece),
            Model::Unigram(m) => m.encode_piece(piece),
        }
    }

    /// A prefix-closed encoding of one piece, which agrees with
    /// [`Model::encode_piece`] except for whole-piece vocabulary shortcuts
    /// (BPE `ignore_merges`).
    pub fn encode_piece_prefix_closed(&self, piece: &[u8]) -> Vec<TokenId> {
        match self {
            Model::Bpe(m) => m.encode_piece_merges(piece),
            Model::Unigram(m) => m.encode_piece(piece),
        }
    }

    /// Whether a piece that is a vocabulary entry is always encoded as that
    /// single token.
    pub fn whole_piece_shortcut(&self) -> bool {
        matches!(self, Model::Bpe(m) if m.ignores_merges())
    }
}

/// A complete tokenizer.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    normalizer: Option<Normalizer>,
    pretokenizer: Option<PreTokenizer>,
    model: Model,
    vocab: Vocab,
    bos: Option<TokenId>,
    eos: Option<TokenId>,
    added_raw: AddedVocab,
    added_norm: AddedVocab,
}

/// A segment of normalized text, as produced by splitting raw text on added
/// tokens and normalizing the text in between.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NormSegment {
    /// Normalized (and pretokenizer-transformed) text, encoded by the model.
    Text(String),
    /// An added token, emitted as is.
    Added(TokenId),
}

/// Errors when loading a tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadError(pub String);

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tokenizer load error: {}", self.0)
    }
}

impl std::error::Error for LoadError {}

impl From<String> for LoadError {
    fn from(s: String) -> Self {
        LoadError(s)
    }
}

impl From<&str> for LoadError {
    fn from(s: &str) -> Self {
        LoadError(s.to_string())
    }
}

fn contains_byte_level(p: &Option<PreTokenizer>) -> bool {
    fn rec(p: &PreTokenizer) -> bool {
        match p {
            PreTokenizer::ByteLevel { .. } => true,
            PreTokenizer::Sequence(v) => v.iter().any(rec),
            _ => false,
        }
    }
    p.as_ref().is_some_and(rec)
}

fn parse_merges(v: &serde_json::Value) -> Result<Vec<(String, String)>, LoadError> {
    let arr = v.as_array().ok_or("BPE model without merges")?;
    arr.iter()
        .map(|m| {
            if let Some(s) = m.as_str() {
                let (a, b) = s
                    .split_once(' ')
                    .ok_or_else(|| format!("bad merge {s:?}"))?;
                Ok((a.to_string(), b.to_string()))
            } else if let Some(pair) = m.as_array() {
                match (
                    pair.first().and_then(|x| x.as_str()),
                    pair.get(1).and_then(|x| x.as_str()),
                ) {
                    (Some(a), Some(b)) => Ok((a.to_string(), b.to_string())),
                    _ => Err(LoadError(format!("bad merge {m}"))),
                }
            } else {
                Err(LoadError(format!("bad merge {m}")))
            }
        })
        .collect()
}

impl Tokenizer {
    /// Loads from the text of a `tokenizer.json`.
    pub fn from_json_str(src: &str) -> Result<Self, LoadError> {
        let v: serde_json::Value = serde_json::from_str(src).map_err(|e| e.to_string())?;
        Self::from_json(&v)
    }

    /// Loads from a `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, LoadError> {
        let s = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_json_str(&s)
    }

    /// Loads from a parsed `tokenizer.json`.
    pub fn from_json(v: &serde_json::Value) -> Result<Self, LoadError> {
        let normalizer = Normalizer::from_json(&v["normalizer"])?;
        let pretokenizer = PreTokenizer::from_json(&v["pre_tokenizer"])?;
        // A split on spaces after a normalizer that removes every space never
        // splits (Gemma 2 and 3).
        let pretokenizer = match (pretokenizer, &normalizer) {
            (Some(p), Some(n)) if n.never_outputs(' ') => p.without_literal_split(' '),
            (p, _) => p,
        };
        let m = &v["model"];
        // Older files (GPT-2's on the Hub) omit the type; `tokenizers`
        // infers it from the fields, as here.
        let ty = match m["type"].as_str() {
            Some(t) => t,
            None if m.get("merges").is_some() => "BPE",
            None if m["vocab"].is_array() => "Unigram",
            None if m.get("max_input_chars_per_word").is_some() => "WordPiece",
            None => return Err("model without type".into()),
        };

        // Token strings by id, including added tokens.
        let mut strings: Vec<Option<String>> = Vec::new();
        let put = |id: usize, s: String, strings: &mut Vec<Option<String>>| {
            if strings.len() <= id {
                strings.resize(id + 1, None);
            }
            strings[id] = Some(s);
        };
        let mut model_vocab: HashMap<String, TokenId> = HashMap::new();
        let model = match ty {
            "BPE" => {
                let vocab = m["vocab"].as_object().ok_or("BPE vocab is not an object")?;
                for (s, id) in vocab {
                    let id = id.as_u64().ok_or("bad id")? as usize;
                    put(id, s.clone(), &mut strings);
                    model_vocab.insert(s.clone(), id as TokenId);
                }
                let merges = parse_merges(&m["merges"])?;
                let opts = BpeOptions {
                    byte_level: contains_byte_level(&pretokenizer),
                    byte_fallback: m["byte_fallback"].as_bool().unwrap_or(false),
                    unk_token: m["unk_token"].as_str().map(str::to_string),
                    fuse_unk: m["fuse_unk"].as_bool().unwrap_or(false),
                    ignore_merges: m["ignore_merges"].as_bool().unwrap_or(false),
                };
                if m["continuing_subword_prefix"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
                    || m["end_of_word_suffix"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty())
                {
                    return Err("BPE with subword prefixes/suffixes is not supported".into());
                }
                Model::Bpe(Bpe::new(model_vocab.clone(), &merges, opts).map_err(|e| e.0)?)
            }
            "Unigram" => {
                let arr = m["vocab"]
                    .as_array()
                    .ok_or("Unigram vocab is not an array")?;
                let mut pieces = Vec::with_capacity(arr.len());
                for (i, e) in arr.iter().enumerate() {
                    let p = e[0].as_str().ok_or("bad unigram piece")?.to_string();
                    let s = e[1].as_f64().ok_or("bad unigram score")?;
                    put(i, p.clone(), &mut strings);
                    pieces.push((p, s));
                }
                let unk = m["unk_id"].as_u64().map(|x| x as TokenId);
                Model::Unigram(Unigram::new(
                    pieces,
                    unk,
                    m["byte_fallback"].as_bool().unwrap_or(false),
                ))
            }
            other => return Err(LoadError(format!("unsupported model type {other}"))),
        };

        let mut special_ids = Vec::new();
        if let Some(added) = v["added_tokens"].as_array() {
            for a in added {
                let id = a["id"].as_u64().ok_or("added token without id")? as usize;
                let content = a["content"].as_str().ok_or("added token without content")?;
                if strings.get(id).and_then(|x| x.as_ref()).is_none() {
                    put(id, content.to_string(), &mut strings);
                }
                if a["special"].as_bool().unwrap_or(false) {
                    special_ids.push(id);
                }
            }
        }
        let n = strings.len();
        let strings: Vec<String> = strings.into_iter().map(|s| s.unwrap_or_default()).collect();
        let mut special = vec![false; n];
        for id in special_ids {
            special[id] = true;
        }
        // Unknown tokens never cover text exactly.
        if let Model::Unigram(_) = &model {
            if let Some(u) = m["unk_id"].as_u64() {
                special[u as usize] = true;
            }
        }
        if let Some(u) = m["unk_token"].as_str() {
            if let Some(i) = strings.iter().position(|s| s == u) {
                special[i] = true;
            }
        }
        let kind = if matches!(model, Model::Bpe(ref b) if b.is_byte_level()) {
            SurfaceKind::ByteLevel
        } else {
            SurfaceKind::Utf8
        };
        let vocab = Vocab::new(strings, special, kind);

        // BOS/EOS from a TemplateProcessing post-processor.
        let mut bos = None;
        let mut eos = None;
        let pp = &v["post_processor"];
        let template = if pp["type"] == "TemplateProcessing" {
            Some(pp)
        } else if pp["type"] == "Sequence" {
            pp["processors"]
                .as_array()
                .and_then(|a| a.iter().find(|p| p["type"] == "TemplateProcessing"))
        } else {
            None
        };
        if let Some(t) = template {
            if let Some(single) = t["single"].as_array() {
                let names: Vec<(usize, &str)> = single
                    .iter()
                    .enumerate()
                    .filter_map(|(i, x)| x["SpecialToken"]["id"].as_str().map(|s| (i, s)))
                    .collect();
                let seq_pos = single.iter().position(|x| x.get("Sequence").is_some());
                for (i, name) in names {
                    let id = vocab.id_of(name);
                    match seq_pos {
                        Some(p) if i < p => bos = id,
                        Some(_) => eos = id,
                        None => {}
                    }
                }
            }
        }
        let added = AddedVocab::parse_json(&v["added_tokens"]);
        let (norm, raw): (Vec<_>, Vec<_>) = added.into_iter().partition(|t| t.normalized);
        Ok(Self {
            normalizer,
            pretokenizer,
            model,
            vocab,
            bos,
            eos,
            added_raw: AddedVocab::new(raw),
            added_norm: AddedVocab::new(norm),
        })
    }

    /// The vocabulary.
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// The segmentation model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The pretokenizer, if any.
    pub fn pretokenizer(&self) -> Option<&PreTokenizer> {
        self.pretokenizer.as_ref()
    }

    /// The normalizer, if any.
    pub fn normalizer(&self) -> Option<&Normalizer> {
        self.normalizer.as_ref()
    }

    /// Token prepended by the post-processor (e.g. `<s>`), if any.
    pub fn bos(&self) -> Option<TokenId> {
        self.bos
    }

    /// Token appended by the post-processor, if any.
    pub fn eos(&self) -> Option<TokenId> {
        self.eos
    }

    /// Added tokens, matched on raw text and on normalized text.
    pub fn added_tokens(&self) -> impl Iterator<Item = &crate::added::AddedToken> {
        self.added_raw
            .tokens()
            .iter()
            .chain(self.added_norm.tokens())
    }

    /// Splits raw text on added tokens and normalizes the text in between.
    pub fn segments(&self, text: &str) -> Vec<NormSegment> {
        let mut out = Vec::new();
        let mut first = true;
        for seg in self.added_raw.split(text) {
            match seg {
                Segment::Added(id, _) => {
                    out.push(NormSegment::Added(id));
                    first = false;
                }
                Segment::Text(r) => {
                    let n = match &self.normalizer {
                        Some(n) => n.apply(&text[r]),
                        None => text[r].to_string(),
                    };
                    for seg2 in self.added_norm.split(&n) {
                        match seg2 {
                            Segment::Added(id, _) => {
                                out.push(NormSegment::Added(id));
                                first = false;
                            }
                            Segment::Text(r2) => {
                                let t = match &self.pretokenizer {
                                    Some(p) => p.transform_with(&n[r2], first),
                                    None => n[r2].to_string(),
                                };
                                if !t.is_empty() {
                                    out.push(NormSegment::Text(t));
                                }
                                first = false;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Maps raw text into the normalized space: the concatenation of the
    /// normalized segments and the surfaces of added tokens.
    pub fn normalize(&self, text: &str) -> String {
        let mut out = String::new();
        for seg in self.segments(text) {
            match seg {
                NormSegment::Text(t) => out.push_str(&t),
                NormSegment::Added(id) => {
                    out.push_str(&String::from_utf8_lossy(self.vocab.surface(id)))
                }
            }
        }
        out
    }

    /// The normalized prefixes a raw prompt allows: the event "the raw text
    /// starts with `prompt`" is the union of the events "the normalized text
    /// starts with `a`" over the returned (prefix-free) alternatives. Usually
    /// that is just `normalize(prompt)`; an NFC normalizer can compose the
    /// prompt's last character with what follows (see [`crate::boundary`]).
    pub fn prompt_prefixes(&self, prompt: &str) -> Alternatives {
        let single = |exact| Alternatives {
            alternatives: vec![self.normalize(prompt)],
            exact,
        };
        let Some(n) = &self.normalizer else {
            return single(true);
        };
        match n.stability(prompt) {
            Stability::Stable => single(true),
            Stability::Unstable => single(false),
            Stability::Nfc => {
                // Only the last raw text segment can compose with what follows.
                let start = match self.added_raw.split(prompt).last() {
                    Some(Segment::Text(r)) => r.start,
                    _ => return single(true),
                };
                let tail = nfc_tail_alternatives(&prompt[start..]);
                Alternatives {
                    alternatives: tail
                        .alternatives
                        .iter()
                        .map(|a| self.normalize(&format!("{}{a}", &prompt[..start])))
                        .collect(),
                    exact: tail.exact,
                }
            }
        }
    }

    /// Piece boundaries of normalized text.
    pub fn pieces(&self, normalized: &str) -> Vec<Range<usize>> {
        match &self.pretokenizer {
            Some(p) => p.split(normalized),
            None => vec![0..normalized.len()],
        }
    }

    /// Encodes normalized text (no special tokens).
    pub fn encode_normalized(&self, normalized: &str) -> Vec<TokenId> {
        let mut out = Vec::new();
        for r in self.pieces(normalized) {
            out.extend(self.model.encode_piece(&normalized.as_bytes()[r]));
        }
        out
    }

    /// Encodes raw text (no special tokens added by the post-processor).
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        let mut out = Vec::new();
        for seg in self.segments(text) {
            match seg {
                NormSegment::Text(t) => out.extend(self.encode_normalized(&t)),
                NormSegment::Added(id) => out.push(id),
            }
        }
        out
    }
}
