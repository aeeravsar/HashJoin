#ifndef HASHJOIN_CLI_H
#define HASHJOIN_CLI_H

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hashjoin.h"

static inline int hex_digit(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static inline int parse_u64(const char *s, uint64_t *out)
{
    if (s == NULL || *s < '0' || *s > '9') {
        return 0;
    }
    int base = s[0] == '0' && (s[1] == 'x' || s[1] == 'X') ? 16 : 10;
    char *end;
    errno = 0;
    uintmax_t n = strtoumax(s, &end, base);
    if (errno == ERANGE || *end != '\0' || n > UINT64_MAX) {
        return 0;
    }
    *out = (uint64_t)n;
    return 1;
}

static inline int decode_hex(const char *s, uint8_t *out, size_t len)
{
    if (s == NULL || len > SIZE_MAX / 2 || strlen(s) != 2 * len) {
        return 0;
    }
    for (size_t i = 0; i < len; ++i) {
        int hi = hex_digit(s[2 * i]), lo = hex_digit(s[2 * i + 1]);
        if (hi < 0 || lo < 0) {
            return 0;
        }
        out[i] = (uint8_t)(16 * hi + lo);
    }
    return 1;
}

/* Returns 1 on success, 0 for malformed hex, and -1 on allocation failure. */
static inline int decode_header(const char *s, uint8_t **header, size_t *len)
{
    size_t digits = strlen(s);
    if (digits % 2 || strspn(s, "0123456789abcdefABCDEF") != digits) {
        return 0;
    }
    size_t bytes = digits / 2;
    *header = malloc(bytes ? bytes : 1);
    if (*header == NULL) {
        return -1;
    }
    decode_hex(s, *header, bytes);
    *len = bytes;
    return 1;
}

static inline int cli_make_target(uint8_t target[HASHJOIN_LABEL_BYTES], unsigned b, uint64_t s)
{
    if (b < 10 || b > 30 || s > 8u * HASHJOIN_LABEL_BYTES - b) {
        return 0;
    }
    unsigned bit = b + (unsigned)s - 1;
    memset(target, 0, HASHJOIN_LABEL_BYTES);
    target[bit / 8] = (uint8_t)(0x80u >> (bit % 8));
    return 1;
}

static inline int cli_target_valid(const uint8_t target[HASHJOIN_LABEL_BYTES], unsigned b)
{
    const uint8_t zero[HASHJOIN_LABEL_BYTES] = {0};
    uint8_t maximum[HASHJOIN_LABEL_BYTES];
    return cli_make_target(maximum, b, 0) &&
           hashjoin_root_meets_target(zero, target) &&
           !hashjoin_root_meets_target(maximum, target);
}

static inline int setup_mining_target(uint8_t target[HASHJOIN_LABEL_BYTES],
                                      unsigned b, uint64_t s, const char *target_hex)
{
    if (target_hex == NULL) {
        return cli_make_target(target, b, s);
    }
    return decode_hex(target_hex, target, HASHJOIN_LABEL_BYTES) && cli_target_valid(target, b);
}

static inline int cli_print_help(const char *help, const char *program)
{
    if (fputs(help, stdout) == EOF || fflush(stdout) == EOF) {
        fprintf(stderr, "%s: could not write help\n", program);
        return 1;
    }
    return 0;
}

static inline void print_hex(const uint8_t *bytes, size_t len)
{
    for (size_t i = 0; i < len; ++i) {
        printf("%02x", (unsigned)bytes[i]);
    }
}

static inline int print_proof(unsigned b, const uint8_t *header,
                              size_t header_len, uint64_t nonce,
                              const uint8_t target[HASHJOIN_LABEL_BYTES],
                              const uint8_t proof[HASHJOIN_PROOF_BYTES])
{
    printf("b=%u\nheader=", b);
    print_hex(header, header_len);
    printf("\nnonce=%" PRIu64 "\ntarget=", nonce);
    print_hex(target, HASHJOIN_LABEL_BYTES);
    fputs("\nproof=", stdout);
    print_hex(proof, HASHJOIN_PROOF_BYTES);
    fputs("\n\n", stdout);
    return fflush(stdout) == 0 && !ferror(stdout);
}

#endif
