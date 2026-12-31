// Standalone fixture. Exercise the real private commit path without a model.
#define DS4_CACHE_FIXTURE 1
#define DS4_CACHE_TEST 1
#include "engine.m"
#include <assert.h>
#include <sys/wait.h>

// Low total with one hot expert vs a valuable tail with one weak expert.
// Check all four modes against the real commit path, including displacement.
static void mode_fixture(void) {
    const ds4_cache_options saved = policy;
    for (int remap = 0; remap <= 1; remap++) for (int compact = 0; compact <= 1; compact++) {
        policy = (ds4_cache_options){.remap=remap, .compact=compact, .critical=1};
        assert(slab_comes() && slab_comes());
        for (int p = 0; p < places; ++p) {
            holds[p] = place_of[p] = p;
            used_at[p] = 1;
            habit[p] = p < SLAB ? (p ? .01f : .9f) : (p == SLAB+1 ? .02f : .8f);
            lies_at(p, p); persist_slot(p, p);
        }
        memset(payload(0), 0x35, EXPERT);
        memset(payload(SLAB), 0x56, EXPERT);
        uint64_t survivor = slab_gpu[remap];
        assert(shrink_cache(SLAB, CACHE_CRITICAL, -1));
        check_cache(false);
        assert(slab_gpu[0] == survivor && holds[0] == (remap ? SLAB : 0));
        int rescued = remap ? 0 : SLAB, weak = remap ? SLAB+1 : 1;
        assert(place_of[rescued] == (compact ? 1 : -1));
        assert(place_of[weak] == (compact ? -1 : 1));
        if (compact) assert(payload(1)[EXPERT-1] == (remap ? 0x35 : 0x56));
        assert(shrink_cache(0, CACHE_WAIT, -1));
        assert(![(id<MTLResidencySet>)stay allocationCount]);
    }
    policy = saved;
}

static void generation_fixture(void) {
    // A sleeping old watcher still holds this mapping after unlink.
    typeof(kept) old = kept_room(SLABS, sizeof *kept);
    assert(old);
    old->runs = 17;
    assert(retire_generation(kept_name(SLABS)));
    assert(!shm_unlink(kept_name(SLABS)));
    typeof(kept) next = kept_room(SLABS, sizeof *kept);
    assert(next && old->runs == 18 && next->runs == 0);
    munmap(old, sizeof *kept);
    munmap(next, sizeof *kept);
    kept_gone();
}

static void persistence_fixture(void) {
    // A crash can leave a header without its trailing slot records.
    int fd = shm_open(kept_name(SLABS), O_RDWR | O_CREAT | O_EXCL, 0600);
    assert(fd >= 0 && !ftruncate(fd, sizeof(uint64_t)));
    close(fd);
    kept = kept_room(SLABS, sizeof *kept);
    assert(kept && kept->lies[0] == -1 && kept->lies[PLACES-1] == -1);
    id<MTLResidencySet> set = stay;
    assert(!restore_slabs(3*SLAB, set));
    [set commit];
    for (int k = 0; k < 3; k++) {
        int p = k*SLAB;
        place_of[p] = holds[p] = p; used_at[p] = 1;
        habit[p] = .1f + .1f*k;
        memset(payload(p), k+1, EXPERT);
        persist_slot(p, p); lies_at(p, p);
    }
    hand = 0;
    assert(shrink_cache(2*SLAB, CACHE_MODERATE, -1));
    assert(backing_id[0] == 2 && !backing_live[0]);
    check_cache(false);
    // Simulate an interrupted replacement. This slot must not be restored.
    const int interrupted = SLAB + 2;
    persist_slot(interrupted, 7);
    setenv("DS4_CACHE_INTERRUPT", "1", 1);
    pid_t child = fork();
    assert(child >= 0);
    if (!child) { persist_slot(interrupted, -1); _exit(1); }
    unsetenv("DS4_CACHE_INTERRUPT");
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86);
    // Reject a duplicate record and stale metadata for a missing allocation.
    persist_slot(3, SLAB);
    kept->lies[0] = 6;
    backing_present[0] = true;
    assert(!kept_room(0, (size_t)SLAB * EXPERT));
    // Close every mapping, retain the named objects and restore across a hole.
    for (int k = 0; k < 2; k++) {
        [set removeAllocation:slab[k]]; [set commit]; slab[k] = nil;
        munmap(slab_at[k], SLAB*(size_t)EXPERT);
        slab_at[k] = NULL; slab_gpu[k] = 0;
        backing_live[backing_id[k]] = false;
        empties(k);
    }
    places = hand = 0;
    munmap(kept, sizeof *kept);
    kept = kept_room(SLABS, sizeof *kept);
    assert(kept && !restore_slabs(2*SLAB, set));
    [set commit]; check_cache(false);
    assert(place_of[7] < 0 && place_of[6] < 0 && kept->lies[2*SLAB + 3] == -1);
    for (int k = 0; k < 3; k++) {
        int p = place_of[k*SLAB];
        assert(p >= 0);
        for (size_t j = 0; j < EXPERT; j++) assert(payload(p)[j] == k+1);
    }
    assert(slab_comes() && backing_id[2] == 0);
    assert(shrink_cache(0, CACHE_WAIT, -1));
    assert(!set.allocationCount);
    mode_fixture();
    munmap(kept, sizeof *kept); kept = NULL;
    kept_gone();
}

static int fixture_file(void) {
    char name[] = "test-cache-aio-XXXXXX";
    int fd = mkstemp(name);
    assert(fd >= 0 && !unlink(name) && !ftruncate(fd, EXPERT));
    assert(pwrite(fd, "read", 4, EXPERT - 4) == 4);
    return fd;
}

static void predict_after_purge(void) {
    const uint16_t first[36] = {[6] = 127 << 9};
    expert_file[1] = fixture_file();
    look_set = 1; wait_for_all = false; sight_first = first;
    dear[NAMES] = 1; open_layer = LAYERS;
    lend();
    [slab[0] setPurgeableState:MTLPurgeableStateEmpty];
    // Decode predicts before the next memory_look, while the slab is volatile.
    first_ahead(0);
    take_back();
    assert(place_of[0] == -1 && !((uint64_t *)at_(gate_table))[0]);
    assert(flying[0].expert == NAMES && flying[0].place == 0 && holds[0] == NAMES);
    // An unrelated protected read in the prefix survives a release.
    assert(slab_comes() && shrink_cache(2*SLAB, CACHE_MODERATE, -1));
    assert(flying[0].expert == NAMES && flying[0].place == 0);
    check_cache(false);
    while (flying[0].expert >= 0) { hear_drive(); bring(); usleep(50); }
    assert(place_of[NAMES] == 0 && !memcmp(payload(0) + EXPERT - 4, "read", 4));
    check_cache(false);
    close(expert_file[1]); sight_first = NULL; look_set = 0; wait_for_all = true;
}

static void retry_fixture(void) {
    // Only the two retiring slabs need storage. A reserved tail read
    // blocks the second release until the next controller checkpoint.
    const ds4_cache_options saved = policy;
    policy = (ds4_cache_options){0};
    places = LEAST;
    assert(slab_comes() && slab_comes());
    hand = LEAST;
    open_line(0, LATE);
    freeze_memory = true;
    mem = (typeof(mem)){.all=64, .free=20, .wired=8, .swapped=1.1};
    swap_first = 0; asked_back = 1; looked_at = 0;
    memory_look(-1);
    assert(places == LEAST + SLAB && asked_back == 1);
    line_back(0);
    // The original request must survive even if the pressure subsides.
    mem.swapped = 0; looked_at = 0;
    memory_look(-1);
    assert(places == LEAST && ![(id<MTLResidencySet>)stay allocationCount]);
    places = hand = 0;
    freeze_memory = false;
    memory_now(); swap_first = mem.swapped;
    policy = saved;
}

// A concurrent startup may fail before adopting this cache, or take it over.
static void cleanup_fixture(bool takeover) {
    lock_file = fixture_file();
    kept = kept_room(SLABS, sizeof *kept);
    assert(kept);
    kept->runs = 17;
    int ready[2];
    assert(!pipe(ready));
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        close(ready[0]);
        struct flock lock = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
        if (fcntl(lock_file, F_SETLK, &lock) || write(ready[1], "x", 1) != 1) _exit(1);
        usleep(250000);
        if (takeover) __atomic_add_fetch(&kept->runs, 1, __ATOMIC_RELEASE);
        _exit(0);
    }
    close(ready[1]);
    char c;
    assert(read(ready[0], &c, 1) == 1);
    close(ready[0]);
    kept_cleanup(17);
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status));
    int fd = shm_open(kept_name(SLABS), O_RDONLY, 0);
    bool correct = takeover ? fd >= 0 : fd < 0 && errno == ENOENT;
    if (fd >= 0) { close(fd); shm_unlink(kept_name(SLABS)); }
    munmap(kept, sizeof *kept);
    kept = NULL;
    close(lock_file);
    lock_file = -1;
    assert(correct);
}

int main(void) {
    cleanup_fixture(false);
    cleanup_fixture(true);
    @autoreleasepool {
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) die("Metal device unavailable");
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = 3;
        stay = [gpu newResidencySetWithDescriptor:desc error:NULL];
        assert(stay);
        [(id<MTLResidencySet>)stay requestResidency];
        gate_table = room(PLACES*8); up_table = room(PLACES*8); down_table = room(PLACES*8);
        work_at = calloc(1, work_used);
        memset(holds, -1, sizeof holds);
        memset(place_of, -1, sizeof place_of);
        for (int i = 0; i < FLYING; ++i) flying[i].expert = -1;
        busy_since = 100;
        cache_trace = true;
        policy = (ds4_cache_options){.remap=1, .compact=1, .moderate=1, .high=1};
        memory_now(); swap_first = mem.swapped;
        assert(slab_comes() && slab_comes() && slab_comes());
        // A single hot outlier in the weakest slab, one hole in the tail.
        for (int p = 0; p < places - 1; p++) {
            place_of[p] = holds[p] = p;
            habit[p] = p == 0 ? .9f : p < SLAB ? .01f : .5f;
            lies_at(p, p);
        }

        assert(plan_shrink(2*SLAB, 1, false) && snapshot_valid());
        used_at[0]++;
        assert(!snapshot_valid());
        used_at[0]--;
        place_of[0] = ON_ITS_WAY;
        assert(!snapshot_valid());
        place_of[0] = 0;
        assert(snapshot_valid());
        uint64_t tail = slab_gpu[2];
        hand = places - 1;
        open_line(places - 1, LATE);
        assert(!shrink_cache(2*SLAB, CACHE_MODERATE, -1));
        check_cache(false);
        line_back(0);
        // The unretained command writes the source. Shrinking must wait for it.
        id<MTLCommandQueue> queue = [gpu newCommandQueue];
        id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit fillBuffer:slab[0] range:NSMakeRange(0, EXPERT) value:0x37];
        [blit endEncoding]; tile_done[0] = cmd; [cmd commit];
        assert(shrink_cache(2*SLAB, CACHE_MODERATE, 0));
        assert(cmd.status == MTLCommandBufferStatusCompleted);
        tile_done[0] = nil;
        assert(slab_gpu[0] == tail && place_of[0] == SLAB - 1);
        for (size_t i = 0; i < EXPERT; i++) assert(payload(SLAB - 1)[i] == 0x37);
        check_cache(false);
        predict_after_purge();
        assert(slab_comes());
        for (int p = 2*SLAB; p < places; p++) assert(holds[p] < 0);
        // Submit a real POSIX read into the departing tail. Keep the request
        // private until hear_drive observes completion, even if already done.
        expert_file[2] = fixture_file();
        // Simulate a refill after purge.
        for (int p = 1; p < SLAB; p++) {
            int e = NAMES + 1 + p;
            holds[p] = e; place_of[e] = p; lies_at(e, p);
        }
        hand = 2*SLAB;
        open_line(2*NAMES, LATE);
        assert(line_goes(0, 64));
        assert(!shrink_cache(2*SLAB, CACHE_MODERATE, -1));
        // Urgent release has to service the rest of the read before retirement.
        assert(shrink_cache(SLAB, CACHE_HIGH, -1));
        assert(flying[0].expert < 0 && place_of[2*NAMES] == -1);
        close(expert_file[2]);
        check_cache(false);
        assert(shrink_cache(0, CACHE_WAIT, -1));
        assert(slab_comes() && slab_comes());
        first_at = first_n = 16;
        assert(shrink_cache(SLAB, CACHE_HIGH, -1));
        assert(first_at == first_n && hand == 0);
        first_at = first_n = 0;
        assert(shrink_cache(0, CACHE_WAIT, -1));
        assert(![(id<MTLResidencySet>)stay allocationCount]);
        for (int i = 0; i < 3; i++) assert(!slab[i] && !slab_gpu[i] && !slab_at[i]);
        mode_fixture();
        retry_fixture();
        generation_fixture();
        persistence_fixture();
        [(id<MTLResidencySet>)stay endResidency];
        free(work_at);
        puts("native cache fixture passed");
    }
}
