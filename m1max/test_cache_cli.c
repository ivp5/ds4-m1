#include "ds4_ssd.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    ds4_cache_options o = {0}, r = ds4_cache_resolve(&o);
    assert(r.remap == 1 && r.compact == 1 && r.moderate == 64 && r.high == 8 && r.critical == 0);
    const char *flags[] = {"--cache-rescue-moderate", "--cache-rescue-high", "--cache-rescue-critical"};
    const char *values[] = {"0", "1", "8", "64", "off"};
    const unsigned expected[] = {0, 1, 8, 64, 0};
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 5; ++j) {
        assert(ds4_cache_parse(&o, flags[i], values[j]) == 1);
        r = ds4_cache_resolve(&o);
        unsigned actual[] = {r.moderate, r.high, r.critical};
        assert(actual[i] == expected[j]);
    }
    const char *bad[] = {"", "-1", "+1", "65", "1.0", "1x", "99999999999999999999", "OFF"};
    for (int i = 0; i < 3; ++i) for (unsigned j = 0; j < sizeof bad / sizeof *bad; ++j)
        assert(ds4_cache_parse(&o, flags[i], bad[j]) == -1);
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        assert(ds4_cache_parse(&o, "--cache-remap", a ? "on" : "off") == 1);
        assert(ds4_cache_parse(&o, "--cache-compact", b ? "on" : "off") == 1);
        r = ds4_cache_resolve(&o);
        assert(r.remap == (unsigned)a && r.compact == (unsigned)b);
    }
    assert(ds4_cache_parse(&o, "--cache-remap", "1") == -1);
    assert(ds4_cache_parse(&o, "--unknown", "on") == 0);
    puts("cache CLI tests passed");
}
