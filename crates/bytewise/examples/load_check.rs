//! Loads tokenizer files and reports load errors: `load_check FILE...`.
fn main() {
    for p in std::env::args().skip(1) {
        match bytewise::tokenizer::Tokenizer::from_file(&p) {
            Ok(t) => println!("{p}: ok, {} tokens", t.vocab().len()),
            Err(e) => println!("{p}: {e}"),
        }
    }
}
