//! C ABI for bytewise. The header is `include/bytewise.h`.
//!
//! Ownership: every `*_new`/`*_from_file`/`*_compute` result is freed with
//! the matching `*_free`. A coverer borrows its tokenizer, which must outlive
//! it. Functions that fail return NULL (or `SIZE_MAX`) and set a thread-local
//! message readable with [`bw_last_error`]. Handles are not thread-safe;
//! use one per thread.

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::ptr;

use bytewise::cover::{Cover, Coverer};
use bytewise::tokenizer::Tokenizer;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl ToString) {
    let s = CString::new(msg.to_string().replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = s);
}

/// A loaded tokenizer.
pub struct BwTokenizer(Tokenizer);

/// A cover computer bound to one tokenizer.
pub struct BwCoverer(Coverer<'static>);

/// A computed cover.
pub struct BwCover(Cover);

/// The message of the last error on this thread ("" if none). Valid until
/// the next failing call on this thread.
#[no_mangle]
pub extern "C" fn bw_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Loads a HuggingFace `tokenizer.json`. NULL on error.
///
/// # Safety
/// `path` must be a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn bw_tokenizer_from_file(path: *const c_char) -> *mut BwTokenizer {
    if path.is_null() {
        set_error("path is NULL");
        return ptr::null_mut();
    }
    let Ok(path) = CStr::from_ptr(path).to_str() else {
        set_error("path is not UTF-8");
        return ptr::null_mut();
    };
    match Tokenizer::from_file(path) {
        Ok(t) => Box::into_raw(Box::new(BwTokenizer(t))),
        Err(e) => {
            set_error(e);
            ptr::null_mut()
        }
    }
}

/// Frees a tokenizer. NULL is a no-op.
///
/// # Safety
/// `tok` must come from [`bw_tokenizer_from_file`] and not be used after.
#[no_mangle]
pub unsafe extern "C" fn bw_tokenizer_free(tok: *mut BwTokenizer) {
    if !tok.is_null() {
        drop(Box::from_raw(tok));
    }
}

/// Number of tokens in the vocabulary.
///
/// # Safety
/// `tok` must be a live tokenizer.
#[no_mangle]
pub unsafe extern "C" fn bw_tokenizer_vocab_size(tok: *const BwTokenizer) -> usize {
    (*tok).0.vocab().len()
}

/// The bytes a token decodes to; `*len` receives their count. NULL for an
/// out-of-range id. The bytes live as long as the tokenizer.
///
/// # Safety
/// `tok` must be a live tokenizer and `len` a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn bw_token_bytes(
    tok: *const BwTokenizer,
    id: u32,
    len: *mut usize,
) -> *const u8 {
    let v = (*tok).0.vocab();
    if id as usize >= v.len() {
        set_error(format!("token id {id} out of range"));
        *len = 0;
        return ptr::null();
    }
    let s = v.surface(id);
    *len = s.len();
    s.as_ptr()
}

fn copy_out<T: Copy>(src: &[T], out: *mut T, cap: usize) -> usize {
    if !out.is_null() && src.len() <= cap {
        // SAFETY: the caller guarantees `out` holds `cap` elements.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), out, src.len()) };
    }
    src.len()
}

unsafe fn text<'a>(s: *const u8, len: usize) -> Option<&'a str> {
    if s.is_null() && len > 0 {
        set_error("text is NULL");
        return None;
    }
    let b = if len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(s, len)
    };
    match std::str::from_utf8(b) {
        Ok(t) => Some(t),
        Err(e) => {
            set_error(format!("text is not UTF-8: {e}"));
            None
        }
    }
}

/// Encodes UTF-8 text. Returns the number of ids; they are written to `out`
/// only when it holds at least that many (call with `cap = 0` to size).
/// `SIZE_MAX` on error.
///
/// # Safety
/// `tok` must be live, `s` must point to `len` bytes, `out` to `cap` ids.
#[no_mangle]
pub unsafe extern "C" fn bw_encode(
    tok: *const BwTokenizer,
    s: *const u8,
    len: usize,
    out: *mut u32,
    cap: usize,
) -> usize {
    match text(s, len) {
        Some(t) => copy_out(&(*tok).0.encode(t), out, cap),
        None => usize::MAX,
    }
}

/// Normalizes UTF-8 text the way the tokenizer does before splitting.
/// Returns the byte length, writing to `out` only if it fits. `SIZE_MAX` on
/// error. Covers take normalized prefixes.
///
/// # Safety
/// As for [`bw_encode`], with `out` holding `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn bw_normalize(
    tok: *const BwTokenizer,
    s: *const u8,
    len: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    match text(s, len) {
        Some(t) => copy_out((*tok).0.normalize(t).as_bytes(), out, cap),
        None => usize::MAX,
    }
}

/// A coverer for `tok`, which must outlive it. NULL if the tokenizer's
/// pretokenizer cannot be streamed.
///
/// # Safety
/// `tok` must be live until [`bw_coverer_free`] is called on the result.
#[no_mangle]
pub unsafe extern "C" fn bw_coverer_new(tok: *const BwTokenizer) -> *mut BwCoverer {
    let t: &'static Tokenizer = &(*tok).0;
    match Coverer::new(t) {
        Ok(c) => Box::into_raw(Box::new(BwCoverer(c))),
        Err(e) => {
            set_error(e);
            ptr::null_mut()
        }
    }
}

/// Frees a coverer. NULL is a no-op.
///
/// # Safety
/// `cov` must come from [`bw_coverer_new`] and not be used after.
#[no_mangle]
pub unsafe extern "C" fn bw_coverer_free(cov: *mut BwCoverer) {
    if !cov.is_null() {
        drop(Box::from_raw(cov));
    }
}

/// The cover of a normalized byte prefix (which may end inside a
/// character). With `next_bytes` nonzero, instead the joint cover of every
/// one-byte extension of the prefix: each sequence's text reaches past it.
/// NULL on error.
///
/// # Safety
/// `cov` must be live and `prefix` point to `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn bw_cover_compute(
    cov: *const BwCoverer,
    prefix: *const u8,
    len: usize,
    next_bytes: i32,
) -> *mut BwCover {
    if prefix.is_null() && len > 0 {
        set_error("prefix is NULL");
        return ptr::null_mut();
    }
    let p = if len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(prefix, len)
    };
    let c = &(*cov).0;
    let r = if next_bytes != 0 {
        c.cover_next_bytes(p)
    } else {
        c.cover_normalized(p)
    };
    match r {
        Ok(c) => Box::into_raw(Box::new(BwCover(c))),
        Err(e) => {
            set_error(e);
            ptr::null_mut()
        }
    }
}

/// Frees a cover. NULL is a no-op.
///
/// # Safety
/// `c` must come from [`bw_cover_compute`] and not be used after.
#[no_mangle]
pub unsafe extern "C" fn bw_cover_free(c: *mut BwCover) {
    if !c.is_null() {
        drop(Box::from_raw(c));
    }
}

/// 1 if the prefix was empty: the cover is the empty sequence alone.
///
/// # Safety
/// `c` must be a live cover.
#[no_mangle]
pub unsafe extern "C" fn bw_cover_is_empty_prefix(c: *const BwCover) -> i32 {
    (*c).0.empty as i32
}

/// Number of branches. Branch `i` stands for the sequences
/// `context(i) + [t]` for every `t` in `next(i)`.
///
/// # Safety
/// `c` must be a live cover.
#[no_mangle]
pub unsafe extern "C" fn bw_cover_num_branches(c: *const BwCover) -> usize {
    (*c).0.branches.len()
}

/// Total number of sequences.
///
/// # Safety
/// `c` must be a live cover.
#[no_mangle]
pub unsafe extern "C" fn bw_cover_num_sequences(c: *const BwCover) -> usize {
    (*c).0.len()
}

/// The context tokens of branch `i`; `*len` receives their count. NULL if
/// `i` is out of range. Valid while the cover lives.
///
/// # Safety
/// `c` must be a live cover and `len` a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn bw_cover_context(
    c: *const BwCover,
    i: usize,
    len: *mut usize,
) -> *const u32 {
    match (*c).0.branches.as_slice().get(i) {
        Some(b) => {
            *len = b.context.len();
            b.context.as_ptr()
        }
        None => {
            *len = 0;
            ptr::null()
        }
    }
}

/// The possible last tokens of branch `i`, sorted; `*len` receives their
/// count. NULL if `i` is out of range. Valid while the cover lives.
///
/// # Safety
/// `c` must be a live cover and `len` a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn bw_cover_next(c: *const BwCover, i: usize, len: *mut usize) -> *const u32 {
    match (*c).0.branches.as_slice().get(i) {
        Some(b) => {
            *len = b.next.len();
            b.next.as_ptr()
        }
        None => {
            *len = 0;
            ptr::null()
        }
    }
}
