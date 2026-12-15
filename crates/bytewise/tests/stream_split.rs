//! Soundness of streaming pretokenization: for every prefix of a real text,
//! the split the pretokenizer makes of the *full* text, restricted to the
//! prefix, must be among the hypotheses `split_prefix` returns for the prefix.

mod common;

use bytewise::pretokenizer::PrefixSplit;

fn restrict(full: &[std::ops::Range<usize>], p: usize) -> PrefixSplit {
    let closed: Vec<_> = full.iter().filter(|r| r.end <= p).cloned().collect();
    let open = full.iter().find(|r| r.end > p).map_or(p, |r| r.start);
    PrefixSplit::new(closed, open)
}

fn check(name: &str) {
    let Some(tok) = common::load(name) else {
        return;
    };
    let Some(pre) = tok.pretokenizer() else {
        eprintln!("{name}: no pretokenizer");
        return;
    };
    let mut nhyp = 0usize;
    let mut nprefix = 0usize;
    let mut worst = 0usize;
    for text in common::texts() {
        let t = tok.normalize(&text);
        let full = pre.split(&t);
        for p in (0..=t.len()).filter(|&p| t.is_char_boundary(p)) {
            // A proper prefix continues; the full text may also end.
            let hyps = if p < t.len() {
                pre.split_prefix_continuing(&t[..p])
            } else {
                pre.split_prefix(&t[..p])
            };
            let want = restrict(&full, p);
            assert!(
                hyps.iter()
                    .any(|h| h.closed == want.closed && h.open == want.open),
                "{name}: prefix {:?} of {:?}: true split {:?} not in {:?}",
                &t[..p],
                t,
                want,
                hyps
            );
            // Re-splitting from the anchor reproduces the pieces after it.
            for h in hyps
                .iter()
                .filter(|h| h.closed == want.closed && h.open == want.open)
            {
                let tail: Vec<_> = full
                    .iter()
                    .filter(|r| r.start >= h.anchor)
                    .cloned()
                    .collect();
                let again: Vec<_> = pre
                    .split(&t[h.anchor..])
                    .into_iter()
                    .map(|r| r.start + h.anchor..r.end + h.anchor)
                    .collect();
                assert_eq!(tail, again, "{name}: anchor {} of {t:?}", h.anchor);
            }
            nhyp += hyps.len();
            nprefix += 1;
            worst = worst.max(hyps.len());
        }
    }
    eprintln!(
        "{name}: {nprefix} prefixes, {:.2} hypotheses on average, at most {worst}",
        nhyp as f64 / nprefix as f64
    );
}

#[test]
fn real_pretokenizers() {
    for name in common::REAL.iter().chain(common::HUB) {
        check(name);
    }
}
