//! bytewise for the browser, built for `wasm32-unknown-unknown`.
//!
//! The ABI is plain functions over linear memory, so the module needs no
//! generated glue (`web/bytewise.js` is the hand-written wrapper):
//!
//! * inputs: the caller copies bytes into memory from [`bw_alloc`] and passes
//!   pointer and length; it frees them with [`bw_free`];
//! * outputs: a call writes its result into one shared buffer and returns
//!   its length; on error the buffer holds a message of length `-r - 1`
//!   for the returned `r < 0`. [`bw_out`] points at the buffer, valid until
//!   the next call.
//!
//! One tokenizer is loaded at a time ([`bw_load`]).

use bytewise::cover::{Cover, Coverer};
use bytewise::tokenizer::Tokenizer;
use std::cell::RefCell;

struct State {
    cov: Coverer<'static>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn put(bytes: Vec<u8>) -> i32 {
    let n = bytes.len() as i32;
    OUT.with(|o| *o.borrow_mut() = bytes);
    n
}

/// Puts an error message in the output buffer; returns `-(length + 1)`.
fn fail(msg: impl ToString) -> i32 {
    -put(msg.to_string().into_bytes()) - 1
}

/// # Safety
/// `ptr` must point at `len` readable bytes.
unsafe fn input<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

fn with_state(f: impl FnOnce(&State) -> i32) -> i32 {
    STATE.with(|s| match &*s.borrow() {
        Some(st) => f(st),
        None => fail("no tokenizer loaded"),
    })
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Encodes a cover as little-endian u32s: `empty`, the number of branches,
/// then per branch the context length, the context, the number of next
/// tokens and the next tokens.
fn cover_bytes(c: &Cover) -> Vec<u8> {
    let mut v = vec![u32::from(c.empty), c.branches.len() as u32];
    for b in &c.branches {
        v.push(b.context.len() as u32);
        v.extend_from_slice(&b.context);
        v.push(b.next.len() as u32);
        v.extend_from_slice(&b.next);
    }
    u32s(&v)
}

/// Allocates `len` bytes for an input.
#[no_mangle]
pub extern "C" fn bw_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// Frees memory from [`bw_alloc`].
///
/// # Safety
/// `ptr` and `len` must come from one [`bw_alloc`] call.
#[no_mangle]
pub unsafe extern "C" fn bw_free(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, 0, len.max(1)));
}

/// The output buffer of the last call.
#[no_mangle]
pub extern "C" fn bw_out() -> *const u8 {
    OUT.with(|o| o.borrow().as_ptr())
}

/// Loads a `tokenizer.json`. Returns the vocabulary size (or an error). The
/// previous tokenizer is leaked (a page loads one or two).
///
/// # Safety
/// `ptr` must point at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bw_load(ptr: *const u8, len: usize) -> i32 {
    let src = match std::str::from_utf8(input(ptr, len)) {
        Ok(s) => s,
        Err(e) => return fail(e),
    };
    let tok: &'static Tokenizer = match Tokenizer::from_json_str(src) {
        Ok(t) => Box::leak(Box::new(t)),
        Err(e) => return fail(e),
    };
    let cov = match Coverer::new(tok) {
        Ok(c) => c,
        Err(e) => return fail(e),
    };
    let n = tok.vocab().len() as i32;
    STATE.with(|s| *s.borrow_mut() = Some(State { cov }));
    put(Vec::new());
    n
}

/// The token surfaces: u32 count `n`, `n + 1` u32 offsets, then the bytes.
#[no_mangle]
pub extern "C" fn bw_vocab() -> i32 {
    with_state(|st| {
        let v = st.cov.tokenizer().vocab();
        let n = v.len() as u32;
        let mut offs = vec![n, 0];
        let mut bytes = Vec::new();
        for t in 0..n {
            bytes.extend_from_slice(v.surface(t));
            offs.push(bytes.len() as u32);
        }
        let mut out = u32s(&offs);
        out.extend_from_slice(&bytes);
        put(out)
    })
}

/// Normalizes UTF-8 text; the output is UTF-8.
///
/// # Safety
/// `ptr` must point at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bw_normalize(ptr: *const u8, len: usize) -> i32 {
    let text = match std::str::from_utf8(input(ptr, len)) {
        Ok(s) => s.to_string(),
        Err(e) => return fail(e),
    };
    with_state(|st| put(st.cov.tokenizer().normalize(&text).into_bytes()))
}

/// Encodes UTF-8 text (normalizing it); the output is u32 token ids.
///
/// # Safety
/// `ptr` must point at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bw_encode(ptr: *const u8, len: usize) -> i32 {
    let text = match std::str::from_utf8(input(ptr, len)) {
        Ok(s) => s.to_string(),
        Err(e) => return fail(e),
    };
    with_state(|st| put(u32s(&st.cov.tokenizer().encode(&text))))
}

/// The cover of a prefix of normalized text (it may end inside a
/// character), encoded as described at [`cover_bytes`].
///
/// # Safety
/// `ptr` must point at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bw_cover(ptr: *const u8, len: usize) -> i32 {
    let prefix = input(ptr, len).to_vec();
    with_state(|st| match st.cov.cover_normalized(&prefix) {
        Ok(c) => put(cover_bytes(&c)),
        Err(e) => fail(e),
    })
}

/// The joint next-byte cover of a prefix of normalized text: grouping its
/// sequences by the byte at `len` gives every one-byte extension's cover.
///
/// # Safety
/// `ptr` must point at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bw_cover_next_bytes(ptr: *const u8, len: usize) -> i32 {
    let prefix = input(ptr, len).to_vec();
    with_state(|st| match st.cov.cover_next_bytes(&prefix) {
        Ok(c) => put(cover_bytes(&c)),
        Err(e) => fail(e),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_u32s(n: i32) -> Vec<u32> {
        OUT.with(|o| {
            o.borrow()[..n as usize]
                .chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        })
    }

    #[test]
    fn round_trip() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/tokenizers/gpt2.json"
        );
        let Ok(src) = std::fs::read(path) else {
            return;
        };
        unsafe {
            assert_eq!(bw_load(src.as_ptr(), src.len()), 50257);
            let n = bw_encode(b"Hello world".as_ptr(), 11);
            assert_eq!(read_u32s(n), vec![15496, 995]);
            let n = bw_cover_next_bytes(b"Hello wor".as_ptr(), 9);
            let v = read_u32s(n);
            assert_eq!(v[0], 0);
            assert!(v[1] >= 1);
        }
        assert!(bw_vocab() > 50257 * 4);
        unsafe {
            let n = bw_load(b"{".as_ptr(), 1);
            assert!(n < 0);
            let msg = OUT.with(|o| o.borrow().clone());
            assert_eq!(msg.len() as i32, -n - 1);
        }
    }
}
