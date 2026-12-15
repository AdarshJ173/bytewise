/* Prints the cover of a prompt prefix through the C API.
 *
 *   cc -O2 -Icrates/bytewise-capi/include crates/bytewise-capi/examples/cover.c \
 *      -Ltarget/release -lbytewise_c -o cover_c
 *   LD_LIBRARY_PATH=target/release ./cover_c tokenizer.json "The capital of Fra"
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bytewise.h"

static void print_token(const bw_tokenizer *tok, uint32_t id) {
    size_t n;
    const uint8_t *b = bw_token_bytes(tok, id, &n);
    printf("\"%.*s\"", (int)n, (const char *)b);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s tokenizer.json prefix\n", argv[0]);
        return 2;
    }
    bw_tokenizer *tok = bw_tokenizer_from_file(argv[1]);
    if (!tok) {
        fprintf(stderr, "error: %s\n", bw_last_error());
        return 1;
    }
    bw_coverer *cov = bw_coverer_new(tok);
    if (!cov) {
        fprintf(stderr, "error: %s\n", bw_last_error());
        bw_tokenizer_free(tok);
        return 1;
    }
    const uint8_t *raw = (const uint8_t *)argv[2];
    size_t need = bw_normalize(tok, raw, strlen(argv[2]), NULL, 0);
    uint8_t *norm = malloc(need ? need : 1);
    bw_normalize(tok, raw, strlen(argv[2]), norm, need);

    bw_cover *c = bw_cover_compute(cov, norm, need, 0);
    if (!c) {
        fprintf(stderr, "error: %s\n", bw_last_error());
        return 1;
    }
    printf("%zu sequences in %zu branches\n", bw_cover_num_sequences(c), bw_cover_num_branches(c));
    for (size_t i = 0; i < bw_cover_num_branches(c); i++) {
        size_t nc, nn;
        const uint32_t *ctx = bw_cover_context(c, i, &nc);
        const uint32_t *next = bw_cover_next(c, i, &nn);
        printf("[");
        for (size_t j = 0; j < nc; j++) {
            if (j) printf(", ");
            print_token(tok, ctx[j]);
        }
        printf("] + %zu tokens, e.g. ", nn);
        print_token(tok, next[0]);
        printf("\n");
    }
    bw_cover_free(c);
    free(norm);
    bw_coverer_free(cov);
    bw_tokenizer_free(tok);
    return 0;
}
