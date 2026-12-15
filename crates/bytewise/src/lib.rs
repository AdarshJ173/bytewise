//! # bytewise
//!
//! Exact byte-level language modeling for any tokenizer.
//!
//! Tokenized language models are trained on *one* canonical token sequence per
//! string, but users speak in bytes. When a prompt ends in the middle of what
//! would have been a token (the *partial-token* or *prompt-boundary* problem),
//! naive tokenization conditions the model on a token sequence it has never
//! seen, distorting predictions by orders of magnitude. `bytewise` converts
//! any tokenized LM into an exact distribution over bytes by enumerating the
//! (provably small) set of valid token sequences that cover a byte prefix.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod added;
pub mod bpe;
pub mod bytelevel;
pub mod cover;
pub mod lm;
pub mod normalizer;
pub mod precompiled;
pub mod pretokenizer;
pub mod regex;
pub mod tokenizer;
pub mod trie;
pub mod unigram;
pub mod vocab;

/// Identifier of a token in a tokenizer vocabulary.
pub type TokenId = u32;
