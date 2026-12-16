#ifndef HASHJOIN_SOLVER_CPU_H
#define HASHJOIN_SOLVER_CPU_H

#include <stddef.h>

#include "hashjoin.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t bytes[HASHJOIN_PROOF_BYTES];
} hashjoin_proof_t;

typedef struct {
    hashjoin_proof_t *proofs;
    size_t count;
    size_t duplicate_leaves;
} hashjoin_solutions_t;

/* Reference CPU solver for b <= 20.
   Returns 1 on success, or 0 with an empty result. Free proofs with free(). */
int hashjoin_solve_cpu(hashjoin_params_t params, const void *header,
                    size_t header_len, uint64_t nonce, const uint8_t *target,
                    hashjoin_solutions_t *out);

#ifdef __cplusplus
}
#endif

#endif
