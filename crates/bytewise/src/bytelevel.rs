//! The GPT-2 "byte-level" alphabet.
//!
//! Byte-level BPE tokenizers (GPT-2, RoBERTa, Llama 3, Qwen, OLMo, ...) store
//! tokens as strings over a 256-character alphabet in which every byte is
//! mapped to a printable Unicode character. Printable ASCII and two Latin-1
//! ranges map to themselves; the remaining bytes are mapped, in order, to
//! U+0100, U+0101, ... This module provides both directions of the mapping.

/// Returns `true` if byte `b` is mapped to the character with the same code point.
fn is_direct(b: u8) -> bool {
    matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// The 256-entry table `byte -> char`.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u8 {
        table[b as usize] = if is_direct(b) {
            b as char
        } else {
            let c = char::from_u32(256 + n).expect("valid code point");
            n += 1;
            c
        };
    }
    table
}

/// Maps a byte-level character back to its byte, if it is in the alphabet.
pub fn char_to_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    if cp < 256 && is_direct(cp as u8) {
        return Some(cp as u8);
    }
    if (256..256 + 68).contains(&cp) {
        let k = cp - 256;
        // The k-th non-direct byte.
        let mut seen = 0u32;
        for b in 0..=255u8 {
            if !is_direct(b) {
                if seen == k {
                    return Some(b);
                }
                seen += 1;
            }
        }
    }
    None
}

/// Encodes raw bytes as a byte-level string.
pub fn encode_bytes(bytes: &[u8]) -> String {
    let t = bytes_to_unicode();
    bytes.iter().map(|&b| t[b as usize]).collect()
}

/// Decodes a byte-level string back to raw bytes. Returns `None` if the string
/// contains a character outside the byte-level alphabet.
pub fn decode_str(s: &str) -> Option<Vec<u8>> {
    s.chars().map(char_to_byte).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_is_a_bijection() {
        let t = bytes_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for b in 0..=255u8 {
            assert!(seen.insert(t[b as usize]));
            assert_eq!(char_to_byte(t[b as usize]), Some(b));
        }
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn known_gpt2_characters() {
        let t = bytes_to_unicode();
        assert_eq!(t[b' ' as usize], 'Ġ');
        assert_eq!(t[b'\n' as usize], 'Ċ');
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(decode_str("Ġhello").unwrap(), b" hello");
        // U+00E9 is a direct character: it stands for the single byte 0xE9.
        assert_eq!(decode_str("é"), Some(vec![0xE9]));
        // Characters outside the alphabet are rejected.
        assert_eq!(decode_str("日"), None);
    }

    #[test]
    fn roundtrip_utf8() {
        let s = "héllo 日本 🤗\n";
        assert_eq!(
            decode_str(&encode_bytes(s.as_bytes())).unwrap(),
            s.as_bytes()
        );
    }
}
