//! The C API agrees with the Rust API on a real tokenizer.

use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::ptr;

use bytewise::cover::Coverer;
use bytewise::tokenizer::Tokenizer;
use bytewise_c::*;

fn gpt2_path() -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/tokenizers/gpt2.json");
    p.exists().then_some(p)
}

#[test]
fn cover_matches_rust_api() {
    let Some(path) = gpt2_path() else {
        eprintln!("skipping: gpt2.json not found (run tools/fetch_tokenizers.py)");
        return;
    };
    let cpath = CString::new(path.to_str().unwrap()).unwrap();
    let rust_tok = Tokenizer::from_file(&path).unwrap();
    let rust_cov = Coverer::new(&rust_tok).unwrap();
    unsafe {
        let tok = bw_tokenizer_from_file(cpath.as_ptr());
        assert!(!tok.is_null());
        assert_eq!(bw_tokenizer_vocab_size(tok), rust_tok.vocab().len());

        let text = "The capital of Fra";
        let n = bw_encode(tok, text.as_ptr(), text.len(), ptr::null_mut(), 0);
        let mut ids = vec![0u32; n];
        assert_eq!(
            bw_encode(tok, text.as_ptr(), text.len(), ids.as_mut_ptr(), n),
            n
        );
        assert_eq!(ids, rust_tok.encode(text));

        let cov = bw_coverer_new(tok);
        assert!(!cov.is_null());
        for (prefix, next) in [
            (&b"The capital of Fra"[..], 0),
            (b"caf\xC3", 0),
            (b"x y", 1),
            (b"", 0),
        ] {
            let c = bw_cover_compute(cov, prefix.as_ptr(), prefix.len(), next);
            assert!(!c.is_null());
            let want = if next != 0 {
                rust_cov.cover_next_bytes(prefix).unwrap()
            } else {
                rust_cov.cover_normalized(prefix).unwrap()
            };
            assert_eq!(bw_cover_is_empty_prefix(c) != 0, want.empty);
            assert_eq!(bw_cover_num_sequences(c), want.len());
            assert_eq!(bw_cover_num_branches(c), want.branches.len());
            for (i, b) in want.branches.iter().enumerate() {
                let mut len = 0;
                let p = bw_cover_context(c, i, &mut len);
                assert_eq!(std::slice::from_raw_parts(p, len), &b.context[..]);
                let p = bw_cover_next(c, i, &mut len);
                assert_eq!(std::slice::from_raw_parts(p, len), &b.next[..]);
            }
            let mut len = 1;
            assert!(bw_cover_next(c, want.branches.len(), &mut len).is_null());
            assert_eq!(len, 0);
            bw_cover_free(c);
        }
        // Invalid UTF-8 is an error with a message.
        let bad = b"\xFF";
        assert!(bw_cover_compute(cov, bad.as_ptr(), 1, 0).is_null());
        assert!(!CStr::from_ptr(bw_last_error()).to_bytes().is_empty());

        bw_coverer_free(cov);
        bw_tokenizer_free(tok);
    }
}

#[test]
fn load_error_is_reported() {
    let p = CString::new("/nonexistent/tokenizer.json").unwrap();
    unsafe {
        assert!(bw_tokenizer_from_file(p.as_ptr()).is_null());
        let msg = CStr::from_ptr(bw_last_error()).to_str().unwrap();
        assert!(msg.contains("No such file"), "{msg}");
        assert!(bw_tokenizer_from_file(ptr::null()).is_null());
    }
}
