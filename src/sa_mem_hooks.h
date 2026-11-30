/*
 * sa_mem_hooks.h -- force-included (CMakeLists.txt) into src/sa_scalar.c and
 * src/sa_avx2.c, so their heap allocations are counted (include/sa_mem.h) without editing
 * them. The system headers come first, so their own declarations are not renamed.
 */
#ifndef SA_MEM_HOOKS_H
#define SA_MEM_HOOKS_H

#include <stdlib.h>
#ifdef _WIN32
#include <malloc.h>
#endif

#include "sa_mem.h"

#define malloc(size) sa_mem_malloc(size)
#define calloc(count, size) sa_mem_calloc(count, size)
#define free(pointer) sa_mem_free(pointer)
#define _aligned_malloc(size, alignment) sa_mem_aligned_malloc(size, alignment)
#define _aligned_free(pointer) sa_mem_aligned_free(pointer)
#ifndef _WIN32 /* sa_avx2.c allocates with posix_memalign there, and frees with free() */
#define posix_memalign(memptr, alignment, size) sa_mem_posix_memalign(memptr, alignment, size)
#endif

#endif /* SA_MEM_HOOKS_H */
