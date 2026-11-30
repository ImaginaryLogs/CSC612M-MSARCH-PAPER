/*
 * sa_mem.h -- how much heap memory the C annealers hold, for the evaluation's peak-memory
 * figures.
 *
 * src/sa_scalar.c and src/sa_avx2.c are compiled with src/sa_mem_hooks.h force-included
 * (see CMakeLists.txt), which sends their malloc, calloc, free, _aligned_malloc and
 * _aligned_free (outside Windows, posix_memalign) through here, without any code for it
 * in those sources. The counters are per thread: reset them, solve on the same thread,
 * then read the peak.
 *
 * What is counted: the bytes those allocations ask for. Not counted: the stack (the scalar
 * Model keeps its 16 KB L table there; the AVX2 one allocates it), the caller's w and P,
 * and allocator overhead.
 */
#ifndef SA_MEM_H
#define SA_MEM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Starts a new measurement: the peak becomes what is held now. */
void sa_mem_reset_peak(void);
/* Bytes held now by this thread's tracked allocations. */
size_t sa_mem_current_bytes(void);
/* The most bytes held at once since sa_mem_reset_peak(). */
size_t sa_mem_peak_bytes(void);

/* The tracked allocation functions, with the contracts of the ones they replace. */
void *sa_mem_malloc(size_t size);
void *sa_mem_calloc(size_t count, size_t size);
void sa_mem_free(void *pointer);
void *sa_mem_aligned_malloc(size_t size, size_t alignment); /* alignment: a power of two */
void sa_mem_aligned_free(void *pointer);
/* posix_memalign()'s contract (0, or ENOMEM); free the result with sa_mem_free(). */
int sa_mem_posix_memalign(void **memptr, size_t alignment, size_t size);

#ifdef __cplusplus
}
#endif

#endif /* SA_MEM_H */
