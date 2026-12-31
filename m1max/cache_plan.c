#include "cache_plan.h"
#include <string.h>

/* Better source first, weaker destination first. Empty destinations always win. */
static bool source_before(const cache_slot *s, int a, int b) {
    if (s[a].worth != s[b].worth) return s[a].worth > s[b].worth;
    if (s[a].recent != s[b].recent) return s[a].recent > s[b].recent;
    return a < b;
}
static bool dest_before(const cache_slot *s, int a, int b) {
    if ((s[a].expert < 0) != (s[b].expert < 0)) return s[a].expert < 0;
    if (s[a].expert >= 0 && s[a].worth != s[b].worth) return s[a].worth < s[b].worth;
    if (s[a].recent != s[b].recent) return s[a].recent < s[b].recent;
    return a < b;
}
static void insert(const cache_slot *s, int *a, int *n, int limit, int v,
                   bool (*before)(const cache_slot *, int, int)) {
    int i = 0;
    while (i < *n && !before(s, v, a[i])) ++i;
    if (i >= limit) return;
    int end = *n < limit ? (*n)++ : limit - 1;
    for (; end > i; --end) a[end] = a[end-1];
    a[i] = v;
}
bool cache_make_plan(cache_plan *p, const cache_slot *s, int count, int target,
                     int slab, bool remap, bool compact, int budget) {
    if (!p) return false;
    memset(p, 0, sizeof *p);
    if (!s || slab <= 0 || count < 0 || count > CACHE_PLAN_MAX_SLOTS ||
        target < 0 || target > count || count % slab || target % slab ||
        count / slab > CACHE_PLAN_MAX_SLABS || budget < 0 || budget > CACHE_PLAN_MAX_COPIES) return false;
    int n = count / slab, keep = target / slab, leaving = n - keep;
    for (int k = 0; k < n; ++k) for (int i = k * slab; i < (k + 1) * slab; ++i) {
        if (s[i].protected_slot) p->unsafe[k] = true;
        if (s[i].expert >= 0) p->totals[k] += s[i].worth;
    }
    /* A protected tail survivor cannot be renumbered, so it must stay at its
       index. Such a plan is impossible when that index lies beyond target. */
    for (int k = keep; k < n; ++k) if (p->unsafe[k]) return false;
    for (int j = 0; j < leaving; ++j) {
        int best = -1;
        if (!remap) best = keep + j;
        else for (int k = 0; k < n; ++k) {
            if (p->unsafe[k] || p->victim[k]) continue;
            if (best < 0 || p->totals[k] < p->totals[best] ||
                (p->totals[k] == p->totals[best] && k > best)) best = k;
        }
        if (best < 0 || p->unsafe[best]) { p->n_victims = 0; return false; }
        p->victim[best] = true; p->victims[p->n_victims++] = best;
    }
    int tail = keep;
    for (int k = 0; k < keep; ++k) if (p->victim[k]) {
        while (tail < n && p->victim[tail]) ++tail;
        if (tail == n) { p->n_victims = p->n_moves = 0; return false; }
        p->moves_from[p->n_moves] = tail++;
        p->moves_to[p->n_moves++] = k;
    }
    if (compact && budget && keep) {
        int ns = 0, nd = 0, sources[CACHE_PLAN_MAX_COPIES], dests[CACHE_PLAN_MAX_COPIES];
        for (int i = 0; i < count; ++i) {
            if (s[i].protected_slot) continue;
            if (p->victim[i / slab]) {
                if (s[i].expert >= 0) insert(s, sources, &ns, budget, i, source_before);
            } else insert(s, dests, &nd, budget, i, dest_before);
        }
        int pairs = ns < nd ? ns : nd;
        for (int i = 0; i < pairs; ++i) {
            if (s[dests[i]].expert >= 0 && s[sources[i]].worth <= s[dests[i]].worth) break;
            p->src[p->n_copy] = sources[i]; p->dst[p->n_copy++] = dests[i];
        }
    }
    return true;
}
