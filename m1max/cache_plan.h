#ifndef DS4_CACHE_PLAN_H
#define DS4_CACHE_PLAN_H
#include <stdbool.h>
#include <stdint.h>

enum { CACHE_PLAN_MAX_SLABS = 256, CACHE_PLAN_MAX_SLOTS = 16384, CACHE_PLAN_MAX_COPIES = 64 };
typedef struct {
    int expert;
    uint32_t worth;
    uint64_t recent;
    bool protected_slot;
} cache_slot;
typedef struct {
    int victims[CACHE_PLAN_MAX_SLABS], moves_from[CACHE_PLAN_MAX_SLABS], moves_to[CACHE_PLAN_MAX_SLABS];
    int src[CACHE_PLAN_MAX_COPIES], dst[CACHE_PLAN_MAX_COPIES];
    int n_victims, n_moves, n_copy;
    /* Scratch belongs to the caller and can be allocated before memory pressure. */
    uint64_t totals[CACHE_PLAN_MAX_SLABS];
    bool victim[CACHE_PLAN_MAX_SLABS], unsafe[CACHE_PLAN_MAX_SLABS];
} cache_plan;
bool cache_make_plan(cache_plan *p, const cache_slot *slots, int count, int target,
                     int slab, bool remap, bool compact, int budget);
#endif
