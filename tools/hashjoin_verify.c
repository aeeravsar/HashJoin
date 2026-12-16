#include "cli.h"

enum { B, HEADER, NONCE, TARGET, PROOF, FIELDS, SHIFT = FIELDS };
static const char *const fields[] = {"b", "header", "nonce", "target", "proof"};
static const char *const flags[] = {"-b", "-H", "-n", "--target", "--proof", "-s"};

typedef struct {
    hashjoin_params_t params;
    uint8_t *header;
    size_t header_len;
    uint64_t nonce;
    int has_nonce;
    uint8_t target[HASHJOIN_LABEL_BYTES];
    uint8_t proof[HASHJOIN_PROOF_BYTES];
} record_t;

static int parse_field(record_t *record, int field, const char *value)
{
    uint64_t b;
    switch (field) {
    case B:
        if (!parse_u64(value, &b) || b < 10 || b > 30) return 0;
        record->params.b = (uint8_t)b;
        return 1;
    case HEADER:
        return decode_header(value, &record->header, &record->header_len);
    case NONCE:
        if (!parse_u64(value, &record->nonce)) return 0;
        record->has_nonce = 1;
        return 1;
    case TARGET:
        return decode_hex(value, record->target, sizeof(record->target));
    case PROOF:
        return decode_hex(value, record->proof, sizeof(record->proof));
    default:
        return 0;
    }
}

static int verdict(const record_t *record, const char *error, int quiet)
{
    static const char *const reasons[] = {
        [HASHJOIN_ERR_PARAMS] = "params",
        [HASHJOIN_ERR_INDEX_RANGE] = "index-range",
        [HASHJOIN_ERR_ORDER] = "order",
        [HASHJOIN_ERR_DUPLICATE] = "duplicate-leaf",
        [HASHJOIN_ERR_PREFIX_1] = "prefix-1",
        [HASHJOIN_ERR_PREFIX_2] = "prefix-2",
        [HASHJOIN_ERR_PREFIX_3] = "prefix-3",
        [HASHJOIN_ERR_PREFIX_4] = "prefix-4",
        [HASHJOIN_ERR_PREFIX_5] = "prefix-5",
        [HASHJOIN_ERR_ROOT_TARGET] = "root-target"
    };
    uint8_t root[HASHJOIN_LABEL_BYTES], id[HASHJOIN_ID_BYTES];
    if (error == NULL) {
        hashjoin_status_t status = hashjoin_verify(record->params, record->header, record->header_len,
                                                   record->nonce, record->proof, record->target,
                                                   0, quiet ? NULL : root, quiet ? NULL : id);
        if (status != HASHJOIN_OK) error = reasons[status];
    }
    if (!quiet) {
        if (error) {
            if (record->has_nonce) printf("FAIL %s nonce=%" PRIu64 "\n", error, record->nonce);
            else printf("FAIL %s\n", error);
        } else {
            fputs("OK pow_id=", stdout);
            print_hex(id, sizeof(id));
            fputs(" root=", stdout);
            print_hex(root, sizeof(root));
            printf(" nonce=%" PRIu64 "\n", record->nonce);
        }
        if (fflush(stdout) == EOF || ferror(stdout)) {
            return -1;
        }
    }
    return error == NULL;
}

enum { LINE_EOF, LINE_OK, LINE_MALFORMED, LINE_MEMORY, LINE_IO };

static int read_line(char **buf, size_t *capacity)
{
    size_t len = 0;
    int c;
    while ((c = getc(stdin)) != EOF) {
        if (c == '\0') {
            while ((c = getc(stdin)) != EOF && c != '\n') {}
            return ferror(stdin) ? LINE_IO : LINE_MALFORMED;
        }
        if (len + 1 >= *capacity) {
            if (*capacity > SIZE_MAX / 2) return LINE_MEMORY;
            size_t next = *capacity ? 2 * *capacity : 256;
            char *grown = realloc(*buf, next);
            if (!grown) return LINE_MEMORY;
            *buf = grown;
            *capacity = next;
        }
        if (c == '\n') break;
        (*buf)[len++] = (char)c;
    }
    if (ferror(stdin)) return LINE_IO;
    if (c == EOF && !len) return LINE_EOF;
    if (c == '\n' && len && (*buf)[len - 1] == '\r') --len;
    (*buf)[len] = '\0';
    return LINE_OK;
}

static int verify_stream(int quiet)
{
    record_t record = {.params = {HASHJOIN_K, 0}};
    char *buf = NULL;
    size_t capacity = 0;
    const char *error = NULL;
    int result, next = B, previous = FIELDS, checked = 0, ok = 1;
    while ((result = read_line(&buf, &capacity)) == LINE_OK || result == LINE_MALFORMED) {
        if (result == LINE_MALFORMED) {
            if (!error) error = "malformed line";
            previous = FIELDS;
            continue;
        }
        int field = 0;
        char *value = strchr(buf, '=');
        if (value != NULL) {
            *value++ = '\0';
            while (field < FIELDS && strcmp(buf, fields[field]) != 0) ++field;
        } else {
            field = FIELDS;
        }
        int blank = value == NULL && buf[strspn(buf, " \t")] == '\0';
        /* A new b line can restart an incomplete stanza. Consecutive b lines
           are a duplicate field in the same stanza. */
        int restart = field == B && previous != B;
        previous = field;
        if (blank || restart) {
            if (next != B || error) {
                checked = 1;
                int v = verdict(&record, error ? error : "incomplete stanza", quiet);
                if (v < 0) {
                    ok = 0;
                    goto done;
                }
                ok &= v;
                free(record.header);
                record = (record_t){.params = {HASHJOIN_K, 0}};
                next = B;
                error = NULL;
            }
            if (blank) continue;
        }
        if (!error) {
            if (field != next) {
                error = "unexpected field";
            } else {
                int decimal = field == B || field == NONCE;
                int parsed = decimal && value[strspn(value, "0123456789")] != '\0'
                           ? 0 : parse_field(&record, field, value);
                if (parsed < 0) {
                    result = LINE_MEMORY;
                    break;
                }
                if (parsed == 0) error = fields[field];
                ++next;
            }
        }
        if (field == PROOF) {
            checked = 1;
            int v = verdict(&record, error, quiet);
            if (v < 0) {
                ok = 0;
                goto done;
            }
            ok &= v;
            free(record.header);
            record = (record_t){.params = {HASHJOIN_K, 0}};
            next = B;
            error = NULL;
        }
    }
    if (result == LINE_MEMORY || result == LINE_IO) {
        fputs(result == LINE_MEMORY ? "hashjoin-verify: out of memory\n"
                                   : "hashjoin-verify: input error\n", stderr);
        ok = 0;
    } else if (next != B || error) {
        int v = verdict(&record, error ? error : "incomplete stanza", quiet);
        ok &= v > 0;
    } else if (!checked) {
        ok = verdict(&record, "empty input", quiet) > 0;
    }
done:
    free(record.header);
    free(buf);
    return ok;
}

int main(int argc, char **argv)
{
    static const char help[] =
        "usage: hashjoin-verify [-q]\n"
        "       hashjoin-verify [-q] [-b B] -H HEX -n N (-s N | --target HEX) --proof HEX\n"
        "       hashjoin-verify --help\n"
        "\n"
        "Without proof options, read five-field proof stanzas from stdin.\n"
        "\n"
        "options:\n"
        "  -b B          Prefix bits, 10..30 (default 28)\n"
        "  -n N          Nonce, unsigned 64-bit integer\n"
        "  -H HEX        Header bytes in hex (empty allowed)\n"
        "  -s N          Extra difficulty bits, 0..128-B\n"
        "  --target HEX  Target as 32 hex digits\n"
        "  --proof HEX   Proof as 256 hex digits\n"
        "  -q            Suppress verdicts\n"
        "  --help        Show this help\n";
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        return cli_print_help(help, "hashjoin-verify");
    }

    const char *values[sizeof(flags) / sizeof(*flags)] = {0};
    int quiet = 0, direct = 0, ok;
    const char *error = "invalid or duplicate option";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-q") == 0) {
            if (quiet) goto invalid;
            quiet = 1;
            continue;
        }
        int field = 0;
        while (field <= SHIFT && strcmp(argv[i], flags[field]) != 0) ++field;
        if (field > SHIFT || values[field] || i + 1 == argc) goto invalid;
        values[field] = argv[++i];
        direct = 1;
    }
    if (direct) {
        error = "direct mode requires -H, -n, --proof and exactly one of -s or --target";
        if (!values[HEADER] || !values[NONCE] || !values[PROOF] ||
            ((values[SHIFT] != NULL) == (values[TARGET] != NULL))) goto invalid;

        record_t record = {.params = {HASHJOIN_K, 28}};
        for (int field = B; field < FIELDS; ++field) {
            if (field == HEADER || values[field] == NULL) continue;
            if (!parse_field(&record, field, values[field])) {
                error = flags[field];
                goto bad_value;
            }
        }
        if (values[SHIFT] != NULL) {
            uint64_t s;
            if (!parse_u64(values[SHIFT], &s) ||
                !cli_make_target(record.target, record.params.b, s)) {
                error = flags[SHIFT];
                goto bad_value;
            }
        }
        int parsed = parse_field(&record, HEADER, values[HEADER]);
        if (parsed < 0) {
            fputs("hashjoin-verify: out of memory\n", stderr);
            return 1;
        }
        if (parsed == 0) {
            error = flags[HEADER];
            goto bad_value;
        }
        ok = verdict(&record, NULL, quiet) > 0;
        free(record.header);
    } else {
        ok = verify_stream(quiet);
    }
    if (fflush(stdout) == EOF || ferror(stdout)) {
        fputs("hashjoin-verify: could not write verdict\n", stderr);
        return 1;
    }
    return ok ? 0 : 1;

bad_value:
    fprintf(stderr, "hashjoin-verify: invalid value for %s\n", error);
    return 2;
invalid:
    fprintf(stderr, "hashjoin-verify: %s. See --help.\n", error);
    return 2;
}
