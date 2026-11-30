/*
 * sa_cuda.h -- simulated annealing on the GPU (platforms "cuda" and "cuda_warp").
 *
 * The same swap-move SA as sa_scalar.c, run as many independent chains at once:
 *
 *   SA_CUDA_THREAD_PER_CHAIN (v1, platform "cuda")
 *       one thread runs one chain. g, the team order and the best team live in global
 *       memory, chain-interleaved (g[v * chains + t]) so neighbouring threads touch
 *       neighbouring addresses.
 *   SA_CUDA_WARP_PER_CHAIN (v2, platform "cuda_warp")
 *       one warp (32 lanes) runs one chain, 4 chains per 128-thread block. Every lane
 *       draws the same Philox numbers and makes the same decision (no divergence, no
 *       shuffles); on an accepted swap the 32 lanes update g together, lane l handling
 *       entries l, l+32, ..., so reads of the lambda*P rows are coalesced. g sits in
 *       shared memory when 4 * n floats fit, else in global memory.
 *
 * Both versions do the same float operations in the same order as sa_scalar.c (built
 * with --fmad=false, so no fused multiply-add), with the same Philox stream, the same
 * accept table and the same refresh of g every 1,000 accepted swaps. For a fixed seed
 * they therefore make the same accept/reject decisions as the scalar backend, chain for
 * chain (paper test T7), and return the same best team.
 */
#ifndef SA_CUDA_H
#define SA_CUDA_H

#include "sa_scalar.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SA_CUDA_THREAD_PER_CHAIN = 1, /* v1 */
    SA_CUDA_WARP_PER_CHAIN = 2    /* v2 */
} SaCudaVersion;

/* Timing and launch details of the most recent sa_cuda_solve() call on this thread. */
typedef struct {
    double t_h2d;          /* seconds, CUDA events: inputs to the device */
    double t_kernel;       /* seconds, CUDA events: the annealing kernel */
    double t_d2h;          /* seconds, CUDA events: results back to the host */
    int blocks;            /* grid size */
    int threads;           /* block size */
    int shared_bytes;      /* dynamic shared memory per block (v2 with g in shared) */
    int g_in_shared;       /* 1 if v2 kept g in shared memory */
    char device[96];       /* GPU name */
} SaCudaTiming;

/* Same contract as sa_scalar_solve(): the same arguments are rejected, the same best
   team (chosen by its exact double energy, lowest chain id on ties) is returned, and
   trace (chains x trace_steps bytes, 1 = accepted) is filled when trace_steps > 0.
   Returns SA_ERR_DEVICE on any CUDA error (no GPU, out of device memory, ...). */
SaStatus sa_cuda_solve(const SaProblem *problem, const SaSettings *settings,
                       SaResult *result, uint8_t *trace, SaCudaVersion version);

/* sa_cuda_solve fixed to one version, with sa_scalar_solve's signature. */
SaStatus sa_cuda_solve_v1(const SaProblem *problem, const SaSettings *settings,
                          SaResult *result, uint8_t *trace);
SaStatus sa_cuda_solve_v2(const SaProblem *problem, const SaSettings *settings,
                          SaResult *result, uint8_t *trace);

/* Copies the timing of the last sa_cuda_solve() on the calling thread. */
void sa_cuda_last_timing(SaCudaTiming *out);

/* The text of the last CUDA error on the calling thread ("" if none). */
const char *sa_cuda_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* SA_CUDA_H */
