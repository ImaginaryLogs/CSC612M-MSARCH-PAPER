/*
 * sa_mem.c -- the tracked allocator behind include/sa_mem.h. Every block is a plain
 * malloc() with a small header just before the pointer handed out, so one free function
 * serves both the plain and the aligned allocations.
 */
#include "sa_mem.h"

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _MSC_VER
#define SA_THREAD_LOCAL __declspec(thread)
#else
#define SA_THREAD_LOCAL __thread
#endif

/* Plain malloc() blocks are 16-byte aligned on x86-64. */
#define SA_PLAIN_ALIGNMENT 16

typedef struct {
    void *base;  /* what malloc() returned */
    size_t size; /* what the caller asked for */
} SaMemHeader;

static SA_THREAD_LOCAL size_t current_bytes;
static SA_THREAD_LOCAL size_t peak_bytes;

void sa_mem_reset_peak(void)
{
    peak_bytes = current_bytes;
}

size_t sa_mem_current_bytes(void)
{
    return current_bytes;
}

size_t sa_mem_peak_bytes(void)
{
    return peak_bytes;
}

void *sa_mem_aligned_malloc(size_t size, size_t alignment)
{
    if (alignment < sizeof(void *)) {
        alignment = sizeof(void *);
    }
    const size_t extra = alignment + sizeof(SaMemHeader);
    if (size > SIZE_MAX - extra) {
        return NULL;
    }
    unsigned char *base = malloc(size + extra);
    if (base == NULL) {
        return NULL;
    }
    const uintptr_t first = (uintptr_t)(base + sizeof(SaMemHeader));
    unsigned char *pointer = (unsigned char *)((first + alignment - 1) & ~(uintptr_t)(alignment - 1));
    SaMemHeader header = {base, size};
    memcpy(pointer - sizeof header, &header, sizeof header);
    current_bytes += size;
    if (current_bytes > peak_bytes) {
        peak_bytes = current_bytes;
    }
    return pointer;
}

void *sa_mem_malloc(size_t size)
{
    return sa_mem_aligned_malloc(size, SA_PLAIN_ALIGNMENT);
}

void *sa_mem_calloc(size_t count, size_t size)
{
    if (size != 0 && count > SIZE_MAX / size) {
        return NULL;
    }
    void *pointer = sa_mem_malloc(count * size);
    if (pointer != NULL) {
        memset(pointer, 0, count * size);
    }
    return pointer;
}

void sa_mem_free(void *pointer)
{
    if (pointer == NULL) {
        return;
    }
    SaMemHeader header;
    memcpy(&header, (unsigned char *)pointer - sizeof header, sizeof header);
    current_bytes -= header.size;
    free(header.base);
}

void sa_mem_aligned_free(void *pointer)
{
    sa_mem_free(pointer);
}

int sa_mem_posix_memalign(void **memptr, size_t alignment, size_t size)
{
    void *pointer = sa_mem_aligned_malloc(size, alignment);
    if (pointer == NULL) {
        return ENOMEM;
    }
    *memptr = pointer;
    return 0;
}
