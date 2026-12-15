/*
 * bytewise C API: tokenizers and exact prefix covers.
 *
 * Link with libbytewise_c (cdylib or staticlib from crates/bytewise-capi).
 *
 * Ownership: free every handle with its *_free function. A coverer borrows
 * its tokenizer, which must outlive it. Failing calls return NULL (or
 * SIZE_MAX) and set a per-thread message: bw_last_error(). Handles are not
 * thread-safe; use one per thread.
 *
 * A cover of a byte prefix p is the set of token sequences that are the
 * shortest prefix of some canonical encoding to reach past p. It is
 * returned as branches: branch i stands for context(i) + [t] for every t in
 * next(i), so one LM call on context(i) scores the whole branch, and
 *
 *   P(text starts with p) = sum_i P(context(i)) * sum_{t in next(i)} P(t | context(i))
 */
#ifndef BYTEWISE_H
#define BYTEWISE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BwTokenizer bw_tokenizer;
typedef struct BwCoverer bw_coverer;
typedef struct BwCover bw_cover;

/* Message of the last error on this thread ("" if none). */
const char *bw_last_error(void);

/* Tokenizers (HuggingFace tokenizer.json). */
bw_tokenizer *bw_tokenizer_from_file(const char *path);
void bw_tokenizer_free(bw_tokenizer *tok);
size_t bw_tokenizer_vocab_size(const bw_tokenizer *tok);
/* Bytes token `id` decodes to; valid while `tok` lives. */
const uint8_t *bw_token_bytes(const bw_tokenizer *tok, uint32_t id, size_t *len);
/* Return the output length; write to `out` only if it fits in `cap`.
 * SIZE_MAX on error (e.g. text not UTF-8). */
size_t bw_encode(const bw_tokenizer *tok, const uint8_t *text, size_t len,
                 uint32_t *out, size_t cap);
size_t bw_normalize(const bw_tokenizer *tok, const uint8_t *text, size_t len,
                    uint8_t *out, size_t cap);

/* Covers. Prefixes are normalized bytes (see bw_normalize) and may end
 * inside a UTF-8 character. With next_bytes != 0, returns the joint cover
 * of all one-byte extensions of the prefix instead. */
bw_coverer *bw_coverer_new(const bw_tokenizer *tok);
void bw_coverer_free(bw_coverer *cov);
bw_cover *bw_cover_compute(const bw_coverer *cov, const uint8_t *prefix,
                           size_t len, int32_t next_bytes);
void bw_cover_free(bw_cover *c);
int32_t bw_cover_is_empty_prefix(const bw_cover *c);
size_t bw_cover_num_branches(const bw_cover *c);
size_t bw_cover_num_sequences(const bw_cover *c);
const uint32_t *bw_cover_context(const bw_cover *c, size_t i, size_t *len);
const uint32_t *bw_cover_next(const bw_cover *c, size_t i, size_t *len);

#ifdef __cplusplus
}
#endif

#endif /* BYTEWISE_H */
