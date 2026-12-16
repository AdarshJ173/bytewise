//! `Bpe::pair_valid` (merge-tree walk) agrees with re-merging the bytes of
//! two tokens, on random pairs of tokens that encode to themselves alone.

mod common;

use bytewise::tokenizer::Model;

#[test]
fn pair_valid_matches_merging() {
    for name in [
        "gpt2",
        "llama3",
        "qwen25",
        "llama2",
        "mistral_nemo",
        "smollm2",
        "phi3",
    ] {
        let Some(tok) = common::load(name) else {
            continue;
        };
        let Model::Bpe(m) = tok.model() else {
            panic!("{name} is not BPE")
        };
        let v = tok.vocab();
        let alone: Vec<u32> = (0..v.len() as u32)
            .filter(|&t| !v.is_byte_fallback(t) && m.encode_piece_merges(v.surface(t)) == [t])
            .collect();
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let (mut checked, mut valid, mut fallback) = (0, 0, 0);
        for _ in 0..200_000 {
            let (a, b) = (alone[rnd(alone.len())], alone[rnd(alone.len())]);
            let mut pair = v.surface(a).to_vec();
            pair.extend_from_slice(v.surface(b));
            let want = m.encode_piece_merges(&pair) == [a, b];
            match m.pair_valid(a, b) {
                Some(got) => {
                    assert_eq!(got, want, "{name}: {a} {b}");
                    checked += 1;
                    valid += usize::from(got);
                }
                None => fallback += 1,
            }
        }
        // Hard pairs: split a longer token's surface into two tokens, which
        // merging usually rejoins.
        let by_surface: std::collections::HashMap<&[u8], u32> =
            alone.iter().map(|&t| (v.surface(t), t)).collect();
        for _ in 0..200_000 {
            let w = v.surface(alone[rnd(alone.len())]);
            if w.len() < 2 {
                continue;
            }
            let cut = 1 + rnd(w.len() - 1);
            let (Some(&a), Some(&b)) = (by_surface.get(&w[..cut]), by_surface.get(&w[cut..]))
            else {
                continue;
            };
            let want = m.encode_piece_merges(w) == [a, b];
            if let Some(got) = m.pair_valid(a, b) {
                assert_eq!(got, want, "{name}: {a} {b}");
                checked += 1;
                valid += usize::from(got);
            }
        }
        eprintln!(
            "{name}: {checked} pairs checked ({valid} valid), {fallback} without merge trees"
        );
        assert!(checked > 0, "{name}");
    }
}
