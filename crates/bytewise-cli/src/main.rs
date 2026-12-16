//! `bytewise`: command-line access to tokenizers and exact prefix covers.
//!
//! ```text
//! bytewise info   -t tokenizer.json
//! bytewise encode -t tokenizer.json "Hello world"
//! bytewise cover  -t tokenizer.json "The capital of Fra"
//! ```

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use bytewise::cover::{Cover, Coverer};
use bytewise::tokenizer::{Model, Tokenizer};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "bytewise",
    version,
    about = "Exact byte-level views of tokenized language models"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Describe a tokenizer: model family, vocabulary, pretokenizer.
    Info {
        /// Path to a HuggingFace tokenizer.json.
        #[arg(short, long)]
        tokenizer: String,
    },
    /// Report what the tokenizer cannot represent: unproducible bytes, text
    /// the normalizer rewrites, lossy round trips, boundary behavior.
    Audit {
        /// Paths to HuggingFace tokenizer.json files.
        #[arg(required = true)]
        tokenizers: Vec<String>,
    },
    /// Encode text and print token ids (and surfaces with --verbose).
    Encode {
        #[arg(short, long)]
        tokenizer: String,
        /// Text to encode.
        text: String,
        /// Print one token per line with its bytes.
        #[arg(short, long)]
        verbose: bool,
    },
    /// Print the cover of a prompt prefix: every token sequence whose text
    /// is the shortest to reach past the prefix in some canonical encoding.
    Cover {
        #[arg(short, long)]
        tokenizer: String,
        /// The prefix (raw text; it is normalized like the tokenizer does).
        prefix: String,
        /// Interpret the prefix as hex bytes of normalized text, which may
        /// end inside a character.
        #[arg(long)]
        hex: bool,
        /// Emit JSON: {"empty": bool, "branches": [[context, next], ...]}.
        #[arg(long)]
        json: bool,
        /// Print at most this many sequences in text mode.
        #[arg(long, default_value_t = 50)]
        limit: usize,
        /// Print the joint next-byte cover instead: the sequences that reach
        /// at least one byte past the prefix (one LM call per branch gives
        /// the whole next-byte distribution).
        #[arg(long)]
        next_bytes: bool,
        /// Compute the cover this many times and report the mean time.
        #[arg(long, default_value_t = 1)]
        repeat: usize,
    },
}

fn load(path: &str) -> Result<Tokenizer, String> {
    Tokenizer::from_file(path).map_err(|e| format!("{path}: {e}"))
}

fn show(bytes: &[u8]) -> String {
    format!("{:?}", String::from_utf8_lossy(bytes))
}

fn parse_hex(s: &str) -> Result<Vec<u8>, String> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if s.len() % 2 != 0 {
        return Err("hex prefix has an odd number of digits".into());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

fn info(tok: &Tokenizer) {
    let family = match tok.model() {
        Model::Bpe(m) if m.is_byte_level() => "BPE (byte-level)",
        Model::Bpe(_) => "BPE (SentencePiece-style)",
        Model::Unigram(_) => "Unigram",
    };
    println!("model:         {family}");
    println!("vocabulary:    {} tokens", tok.vocab().len());
    println!("longest token: {} bytes", tok.vocab().max_surface_len());
    println!(
        "normalizer:    {}",
        if tok.normalizer().is_some() {
            "yes"
        } else {
            "none"
        }
    );
    match tok.pretokenizer() {
        Some(p) => println!(
            "pretokenizer:  yes (streaming {})",
            if p.supports_streaming() {
                "supported"
            } else {
                "unsupported"
            }
        ),
        None => println!("pretokenizer:  none"),
    }
    let name = |t: Option<u32>| {
        t.map_or("none".to_string(), |t| {
            format!("{t} {:?}", tok.vocab().string(t))
        })
    };
    println!("bos:           {}", name(tok.bos()));
    println!("eos:           {}", name(tok.eos()));
    if let Some(c) = Coverer::new(tok).err() {
        println!("covers:        unsupported ({c})");
    } else {
        println!("covers:        supported");
    }
}

fn print_cover(tok: &Tokenizer, cover: &Cover, json: bool, limit: usize) {
    let mut out = std::io::stdout().lock();
    if json {
        let branches: Vec<_> = cover
            .branches
            .iter()
            .map(|b| serde_json::json!([b.context, b.next]))
            .collect();
        let v = serde_json::json!({"empty": cover.empty, "branches": branches});
        let _ = writeln!(out, "{v}");
        return;
    }
    let _ = writeln!(
        out,
        "{} sequences in {} branches",
        cover.len(),
        cover.branches.len()
    );
    let v = tok.vocab();
    let mut shown = 0;
    'outer: for b in &cover.branches {
        let ctx: Vec<String> = b.context.iter().map(|&t| show(v.surface(t))).collect();
        for &t in &b.next {
            if shown == limit {
                let _ = writeln!(out, "... ({} more)", cover.len() - shown);
                break 'outer;
            }
            let _ = writeln!(out, "[{}] + {}", ctx.join(", "), show(v.surface(t)));
            shown += 1;
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.cmd {
        Cmd::Info { tokenizer } => info(&load(&tokenizer)?),
        Cmd::Encode {
            tokenizer,
            text,
            verbose,
        } => {
            let tok = load(&tokenizer)?;
            let ids = tok.encode(&text);
            if verbose {
                for &t in &ids {
                    println!("{t:>8}  {}", show(tok.vocab().surface(t)));
                }
            } else {
                println!("{ids:?}");
            }
        }
        Cmd::Audit { tokenizers } => {
            for (i, path) in tokenizers.iter().enumerate() {
                let tok = load(path)?;
                if i > 0 {
                    println!();
                }
                println!("== {path}");
                print!("{}", tok.audit());
            }
        }
        Cmd::Cover {
            tokenizer,
            prefix,
            hex,
            json,
            limit,
            next_bytes,
            repeat,
        } => {
            let tok = load(&tokenizer)?;
            let cov = Coverer::new(&tok).map_err(|e| e.to_string())?;
            let bytes = if hex {
                parse_hex(&prefix)?
            } else {
                tok.normalize(&prefix).into_bytes()
            };
            let compute = || {
                if next_bytes {
                    cov.cover_next_bytes(&bytes)
                } else {
                    cov.cover_normalized(&bytes)
                }
            };
            let t0 = Instant::now();
            let mut cover = compute().map_err(|e| e.to_string())?;
            for _ in 1..repeat {
                cover = compute().map_err(|e| e.to_string())?;
            }
            let dt = t0.elapsed() / repeat.max(1) as u32;
            print_cover(&tok, &cover, json, limit);
            if !json {
                eprintln!("computed in {:.2} ms", dt.as_secs_f64() * 1e3);
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
