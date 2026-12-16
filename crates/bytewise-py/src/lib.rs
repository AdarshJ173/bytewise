//! Python bindings: tokenizers and covers. Language-model glue lives in
//! the pure-Python package (`bytewise.torch`).

use ::bytewise::cover::{Cover, Coverer as RsCoverer};
use ::bytewise::tokenizer::{NormSegment, Tokenizer as RsTokenizer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// A cover as Python sees it: `(empty, [(context, next), ...])`.
type PyCover = (bool, Vec<(Vec<u32>, Vec<u32>)>);

/// A HuggingFace `tokenizer.json` tokenizer (BPE or Unigram).
#[pyclass(frozen)]
struct Tokenizer {
    /// Leaked so coverers can borrow it for `'static`; tokenizers are
    /// long-lived objects.
    inner: &'static RsTokenizer,
}

#[pymethods]
impl Tokenizer {
    /// Loads a `tokenizer.json` file.
    #[staticmethod]
    fn from_file(path: &str) -> PyResult<Self> {
        let t = RsTokenizer::from_file(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Box::leak(Box::new(t)),
        })
    }

    /// Loads a tokenizer from the text of a `tokenizer.json`.
    #[staticmethod]
    fn from_str(json: &str) -> PyResult<Self> {
        let t =
            RsTokenizer::from_json_str(json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Box::leak(Box::new(t)),
        })
    }

    /// Token ids of `text` (no BOS/EOS added).
    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    /// Token ids of already-normalized text.
    fn encode_normalized(&self, text: &str) -> Vec<u32> {
        self.inner.encode_normalized(text)
    }

    /// `text` in the normalized space where covers live.
    fn normalize(&self, text: &str) -> String {
        self.inner.normalize(text)
    }

    /// Normalized prefixes a raw prompt allows, and whether they are exact:
    /// `P(raw text starts with prompt)` is the total probability of the
    /// (prefix-free) alternatives. See `bytewise::boundary`.
    fn prompt_prefixes(&self, prompt: &str) -> (Vec<String>, bool) {
        let a = self.inner.prompt_prefixes(prompt);
        (a.alternatives, a.exact)
    }

    /// Load-time report (see `bytewise::audit`): a dict with
    /// `unproducible_utf8`, `unproducible_invalid` (lists of bytes),
    /// `normalizer`, `boundary` ("stable", "mostly_stable", "nfc",
    /// "unstable"), `normalized` and `lossy` (lists of string pairs) and
    /// `textual_added` (list of strings), `unknown_alnum` (count of letters
    /// and digits that only encode to the unknown token) and
    /// `unknown_examples` (string). `str(audit)` in Rust is the CLI text.
    fn audit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        use ::bytewise::audit::Boundary;
        let a = self.inner.audit();
        let d = PyDict::new(py);
        let ints = |v: Vec<u8>| v.into_iter().map(u16::from).collect::<Vec<_>>();
        d.set_item("unproducible_utf8", ints(a.unproducible_utf8))?;
        d.set_item("unproducible_invalid", ints(a.unproducible_invalid))?;
        d.set_item("normalizer", a.normalizer)?;
        let b = match a.boundary {
            Boundary::Stable => "stable",
            Boundary::MostlyStable => "mostly_stable",
            Boundary::Nfc => "nfc",
            Boundary::Unstable => "unstable",
        };
        d.set_item("boundary", b)?;
        d.set_item("normalized", a.normalized)?;
        d.set_item("lossy", a.lossy)?;
        d.set_item("textual_added", a.textual_added)?;
        d.set_item("unknown_alnum", a.unknown_alnum)?;
        d.set_item(
            "unknown_examples",
            a.unknown_examples.iter().collect::<String>(),
        )?;
        Ok(d)
    }

    /// Whether `text` normalizes to a single text segment (no added tokens).
    fn is_plain(&self, text: &str) -> bool {
        matches!(&self.inner.segments(text)[..], [] | [NormSegment::Text(_)])
    }

    /// Bytes of a token in the normalized space (empty for special tokens).
    fn token_bytes<'py>(&self, py: Python<'py>, id: u32) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.vocab().surface(id))
    }

    /// Decodes ids to normalized-space bytes.
    fn decode_bytes<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.vocab().decode(&ids))
    }

    /// Number of token ids.
    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab().len()
    }

    /// BOS token added by the post-processor, if any.
    #[getter]
    fn bos(&self) -> Option<u32> {
        self.inner.bos()
    }

    /// EOS token added by the post-processor, if any.
    #[getter]
    fn eos(&self) -> Option<u32> {
        self.inner.eos()
    }

    /// Id of a token string.
    fn token_to_id(&self, s: &str) -> Option<u32> {
        self.inner.vocab().id_of(s)
    }
}

fn branches(c: Cover) -> PyCover {
    (
        c.empty,
        c.branches
            .into_iter()
            .map(|b| (b.context, b.next))
            .collect(),
    )
}

/// Computes covers: the token sequences that can begin a text with a given
/// byte prefix, grouped as `(context, next_tokens)` branches.
#[pyclass(unsendable)]
struct Coverer {
    inner: RsCoverer<'static>,
    tok: Py<Tokenizer>,
}

#[pymethods]
impl Coverer {
    #[new]
    fn new(tok: Py<Tokenizer>, py: Python<'_>) -> PyResult<Self> {
        let t: &'static RsTokenizer = tok.get().inner;
        let _ = py;
        let inner = RsCoverer::new(t).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner, tok })
    }

    /// The tokenizer.
    #[getter]
    fn tokenizer(&self, py: Python<'_>) -> Py<Tokenizer> {
        self.tok.clone_ref(py)
    }

    /// Cover of a normalized byte prefix: `(empty, [(context, next), ...])`.
    /// `empty` is true only for the empty prefix.
    fn cover(&self, prefix: &[u8]) -> PyResult<PyCover> {
        let c = self
            .inner
            .cover_normalized(prefix)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(branches(c))
    }

    /// Union of the covers of every one-byte extension of `prefix`.
    fn cover_next_bytes(&self, prefix: &[u8]) -> PyResult<Vec<(Vec<u32>, Vec<u32>)>> {
        let c = self
            .inner
            .cover_next_bytes(prefix)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(branches(c).1)
    }
}

#[pymodule]
fn _bytewise(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()?;
    m.add_class::<Coverer>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
