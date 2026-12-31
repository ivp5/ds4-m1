#include "cache_pressure.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    const int least = 1152;
    assert(cache_decide(3000, least, false, true, 3, 1.75, 1, 4, true) == CACHE_EXIT);
    assert(cache_decide(3000, least, false, false, 2, 1.75, 1, 0, false) == CACHE_CRITICAL);
    assert(cache_decide(1152, least, false, false, 2.1, 1.75, 1, 0, false) == CACHE_WAIT);
    assert(cache_decide(3000, least, true, false, .5, 1.75, 1, 4, true) == CACHE_NONE);
    assert(cache_decide(3000, least, false, false, .5, 1.75, 1, 0, false) == CACHE_GROW);
    assert(cache_decide(2077, least, false, false, .5, 1.75, 1, 2, false) == CACHE_NONE);
    assert(cache_decide(2112, least, false, false, .5, 1.75, 1, 2, false) == CACHE_MODERATE);
    assert(cache_decide(3000, least, false, false, 1, 1.75, 1, 2, false) == CACHE_HIGH);
    assert(cache_decide(3000, least, false, false, 1, 1.75, 1, 4, false) == CACHE_CRITICAL);
    assert(cache_decide(1152, least, false, false, 1, 1.75, 1, 4, false) == CACHE_NONE);
    assert(cache_budget(CACHE_MODERATE, 64, 8, 0) == 64);
    assert(cache_budget(CACHE_HIGH, 64, 8, 0) == 8);
    assert(cache_budget(CACHE_CRITICAL, 64, 8, 3) == 3);
    assert(cache_budget(CACHE_WAIT, 64, 8, 3) == 0);
    assert(cache_jump(3000, least, 2, 1.75));
    assert(!cache_jump(least, least, 2, 1.75));
    puts("cache pressure tests passed");
    return 0;
}
