// Exercise the engine's startup budget without loading a model or reserving RAM.
#include "engine.m"
#include <assert.h>

int main(void) {
    const double experts = (double)LEAST * EXPERT;
    const int native = LONGEST + CTX_PAD, floor_size = CTX_FLOOR + CTX_PAD;
    const uint64_t full = talk_bytes(native), minimum = talk_bytes(floor_size);
    int selected;

    assert(startup_fit(1, 0, LONGEST, experts + full, 0, INFINITY, &selected) == LEAST);
    assert(selected == native);
    assert(startup_fit(1, 0, 200000, experts + full, 0, INFINITY, &selected) >= LEAST);
    assert(selected == 200000 + CTX_PAD);

    // A byte short of native should cost just one 1,024-token step.
    assert(startup_fit(1, 0, LONGEST, experts + full - 1, 0, INFINITY, &selected) == LEAST);
    assert(selected == native - 1024);
    assert(startup_fit(1, 0, LONGEST, experts + minimum - 1, 0, INFINITY, &selected) < LEAST);

    // Even a fully retained expert cache cannot supply RAM for a new KV buffer.
    assert(startup_fit(1, 0, LONGEST, minimum, 2 * experts, INFINITY, &selected) >= LEAST);
    assert(selected == floor_size);
    assert(startup_fit(1, 0, LONGEST, minimum - 1, 2 * experts, INFINITY, &selected) < LEAST);

    // Metal can be the limiting resource even with ample host memory.
    assert(startup_fit(1, 0, LONGEST, experts + full, 0, experts + minimum, &selected) == LEAST);
    assert(selected == floor_size);

    for (int n = 1; n <= TALKS; n++) {
        const int window = 131072 + CTX_PAD;
        const double room = experts + (n - 1) * sizeof(talk) + n * talk_bytes(window);
        assert(startup_fit(n, 0, LONGEST, room, 0, INFINITY, &selected) == LEAST);
        assert(selected == window);
        // Explicit size already includes the first KV buffer in the shared layout.
        assert(startup_fit(n, window, LONGEST, room - talk_bytes(window), 0, INFINITY, &selected) == LEAST);
        assert(startup_fit(n, window, LONGEST, room - talk_bytes(window) - 1, 0, INFINITY, &selected) < LEAST);
        assert(selected == window);
    }
    puts("context sizing tests passed");
}
