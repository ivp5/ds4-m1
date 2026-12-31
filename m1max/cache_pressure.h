#ifndef DS4_CACHE_PRESSURE_H
#define DS4_CACHE_PRESSURE_H
#include <stdbool.h>
#include <math.h>
enum cache_action { CACHE_EXIT, CACHE_WAIT, CACHE_CRITICAL, CACHE_HIGH, CACHE_MODERATE, CACHE_GROW, CACHE_NONE };
static inline bool cache_jump(int places, int least, double grew, double jumped) {
    return places > least && grew >= fmax(2, jumped + .1);
}
static inline enum cache_action cache_decide(int places, int least, bool busy, bool cliff,
                                              double grew, double jumped, double asked_back,
                                              int pressure, bool low_room) {
    if (!cliff && cache_jump(places, least, grew, jumped)) return CACHE_CRITICAL;
    if (cliff) return CACHE_EXIT;
    if (grew >= fmax(2, jumped + .25)) return CACHE_WAIT;
    if (busy && grew < asked_back) return CACHE_NONE;
    bool tight = busy || pressure >= 2 || grew >= asked_back || low_room;
    if (!tight) return CACHE_GROW;
    bool now = grew >= asked_back || pressure >= 4;
    if (places <= (now ? least : 2077)) return CACHE_NONE;
    if (pressure >= 4) return CACHE_CRITICAL;
    return now ? CACHE_HIGH : CACHE_MODERATE;
}
static inline int cache_budget(enum cache_action a, int moderate, int high, int critical) {
    return a == CACHE_MODERATE ? moderate : a == CACHE_HIGH ? high : a == CACHE_CRITICAL ? critical : 0;
}
#endif
