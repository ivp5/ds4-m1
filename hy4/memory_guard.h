/* macOS Hy4 Metal worker. Count the whole machine, including old swap.
 * Keep half a decimal GB of reaction room below the 4 GB user ceiling. */
#include <mach/mach.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#include <pwd.h>
#include <limits.h>
#include <errno.h>
#include <sys/stat.h>

#define HY4_GIB (UINT64_C(1) << 30)
#define HY4_SWAP_STOP (13 * HY4_GIB / 4)

typedef struct {
    uint64_t physical, wired, swap, anonymous, compressed, compressions, swapouts;
} hy4_vm_reading;

typedef struct {
    dispatch_source_t timer;
    dispatch_queue_t queue;
    int m1_lock;
    uint64_t initial_swap, initial_swapouts, history[4];
    unsigned next;
    bool test_wired, test_swap, watch_static;
    uint64_t initial_compressions;
} hy4_memory_watch;

static bool hy4_vm_sample(hy4_vm_reading *r) {
    vm_statistics64_data_t vm;
    struct xsw_usage sw;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t rc = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    size_t n = sizeof(r->physical);
    if (rc != KERN_SUCCESS || count < HOST_VM_INFO64_COUNT ||
        sysctlbyname("hw.memsize", &r->physical, &n, NULL, 0)
        || !r->physical) return false;
    n = sizeof(sw);
    if (sysctlbyname("vm.swapusage", &sw, &n, NULL, 0)) return false;
    r->wired = (uint64_t)vm.wire_count * vm_kernel_page_size;
    r->anonymous = (uint64_t)vm.internal_page_count * vm_kernel_page_size;
    r->compressed = (uint64_t)vm.compressor_page_count * vm_kernel_page_size;
    r->compressions = vm.compressions;
    r->swapouts = vm.swapouts;
    r->swap = sw.xsu_used;
    return true;
}

static bool hy4_wired_fits(hy4_vm_reading r, uint64_t planned) {
    const uint64_t reserve = 4 * HY4_GIB;
    return r.physical > reserve && r.wired < r.physical - reserve &&
           planned <= r.physical - reserve - r.wired;
}

static bool hy4_swap_grew(uint64_t initial, uint64_t current) {
    return current >= initial && current - initial >= 3 * HY4_GIB / 2;
}

/* Do not budget the SSD table or double charge the file cache. Debit the
 * physical compressor, not the nominal size of its uncompressed pages.
 * At runtime the worker already contributes to the counters. */
static bool hy4_physical_fits(hy4_vm_reading r, uint64_t additional) {
    if (!hy4_wired_fits(r, additional)) return false;
    uint64_t room = r.physical - 4 * HY4_GIB - r.wired - additional;
    return r.anonymous <= room && r.compressed <= room - r.anonymous;
}

static bool hy4_vm_fits(hy4_vm_reading r, uint64_t additional) {
    return r.swap < HY4_SWAP_STOP && hy4_physical_fits(r, additional);
}

/* Old swap can survive a workload for hours. An opt-in trial admits it
 * only after a quiet interval. No new swap or compression budget is borrowed. */
static bool hy4_quiet(hy4_vm_reading a, hy4_vm_reading b, uint64_t plan) {
    return a.swapouts == b.swapouts && a.compressions == b.compressions &&
           b.swap <= a.swap && hy4_physical_fits(a, plan) && hy4_physical_fits(b, plan);
}

/* The amount currently stored may fall even while pages are being evicted.
 * Compare work counters, using four successive 250 ms ticks. The timer's
 * serial queue is the only writer. Counter resets are unsafe to interpret. */
static bool hy4_pressure(hy4_memory_watch *w, hy4_vm_reading r) {
    uint64_t first = w->history[w->next];
    w->history[w->next] = r.compressions;
    w->next = (w->next+1) & 3;
    return r.swapouts != w->initial_swapouts || r.compressions < first ||
           r.compressions-first >= (64*1024*1024)/vm_kernel_page_size;
}

/* A full diagnostic pipe must never delay releasing the model. */
static void hy4_memory_exit(const char *message, int code) {
    int flags = fcntl(STDERR_FILENO, F_GETFL, 0);
    if (flags >= 0 && fcntl(STDERR_FILENO, F_SETFL, flags | O_NONBLOCK) >= 0) {
        (void)write(STDERR_FILENO, message, strlen(message));
    }
    _exit(code);
}

static void hy4_memory_tick(void *context) {
    hy4_memory_watch *watch = context;
    hy4_vm_reading r;
    if (!hy4_vm_sample(&r))
        hy4_memory_exit("hy4 memory: cannot read runtime VM counters\n", 76);
    /* Canaries only add pressure to an actual successful reading. */
    if (watch->test_wired) r.wired = r.physical;
    if (watch->test_swap && r.swap < watch->initial_swap + 2 * HY4_GIB)
        r.swap = watch->initial_swap + 2 * HY4_GIB;
    if (!hy4_wired_fits(r, 0))
        hy4_memory_exit("hy4 memory: wired memory reached the 4 GiB reserve\n", 76);
    if (hy4_swap_grew(watch->initial_swap, r.swap))
        hy4_memory_exit("hy4 memory: swap grew by at least 1.5 GiB since admission\n", 76);
    if (watch->watch_static && (r.swap > watch->initial_swap ||
        r.compressions < watch->initial_compressions ||
        r.compressions - watch->initial_compressions >= (16*1024*1024)/vm_kernel_page_size))
        hy4_memory_exit("hy4 memory: swap rose or 16 MiB compressed during quiet-swap run\n", 76);
    if (watch->watch_static ? !hy4_physical_fits(r, 0) : !hy4_vm_fits(r, 0))
        hy4_memory_exit("hy4 memory: system reserve exhausted or swap >= 3.25 GiB\n", 76);
    if (hy4_pressure(watch, r))
        hy4_memory_exit("hy4 memory: active swap-out or compressor burst\n", 76);
}

/* Keep the upstream flock. DeepSeek M1 also uses an fcntl record lock,
 * independent of flock even if both users point at the same inode. */
static int hy4_take_m1_lock(void) {
    const struct passwd *pw = getpwuid(getuid());
    char path[PATH_MAX];
    if (!pw || !pw->pw_dir) return -1;
    int n = snprintf(path, sizeof path, "%s/Library/Caches/ds4m1", pw->pw_dir);
    if (n < 0 || (size_t)n + sizeof "/engine.lock" > sizeof path) return -1;
    if (mkdir(path, 0755) != 0 && errno != EEXIST) return -1;
    memcpy(path+n, "/engine.lock", sizeof "/engine.lock");
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    struct flock fl = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
    if (fd < 0) return -1;
    if (fcntl(fd, F_SETLK, &fl) < 0) {
        close(fd);
        return -1;
    }
    if (ftruncate(fd, 0) == 0) dprintf(fd, "pid %d Hy4-flash\n", (int)getpid());
    return fd;
}

static hy4_memory_watch *hy4_memory_start(uint64_t planned) {
    int lock = hy4_take_m1_lock();
    if (lock < 0)
        hy4_memory_exit("hy4 memory: DeepSeek M1 lock busy or unavailable\n", 75);
    hy4_vm_reading r;
    if (!hy4_vm_sample(&r))
        hy4_memory_exit("hy4 memory: cannot read admission VM counters\n", 77);
    const char *test = getenv("HY4_MEMGUARD_CANARY");
    if (test && strcmp(test, "admit") == 0) planned = UINT64_MAX;
    if (!hy4_wired_fits(r, planned))
        hy4_memory_exit("hy4 memory: plan would consume the 4 GiB wired reserve\n", 77);
    const char *trial = getenv("DS4_M1_QUIET_SWAP");
    const bool quiet = trial && !strcmp(trial, "1");
    if (quiet) {
        hy4_vm_reading first = r;
        if (usleep(500000) || !hy4_vm_sample(&r) || !hy4_quiet(first, r, planned))
            hy4_memory_exit("hy4 memory: quiet interval failed or physical RAM insufficient\n", 77);
    } else if (!hy4_vm_fits(r, planned))
        hy4_memory_exit("hy4 memory: plan exceeds available RAM or swap >= 3.25 GiB\n", 77);
    hy4_memory_watch *w = calloc(1, sizeof(*w));
    if (!w || !(w->queue = dispatch_queue_create("ds4.hy4.memory", DISPATCH_QUEUE_SERIAL)) ||
        !(w->timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, w->queue)))
        hy4_memory_exit("hy4 memory: cannot start monitor\n", 77);
    w->m1_lock = lock;
    w->watch_static = quiet;
    w->initial_compressions = r.compressions;
    w->initial_swap = r.swap;
    w->initial_swapouts = r.swapouts;
    for (int i=0; i<4; ++i) w->history[i] = r.compressions;
    w->test_wired = test && strcmp(test, "running-wired") == 0;
    w->test_swap = test && strcmp(test, "running-swap") == 0;
    dispatch_set_context(w->timer, w);
    dispatch_source_set_event_handler_f(w->timer, hy4_memory_tick);
    dispatch_source_set_cancel_handler_f(w->timer, free);
    dispatch_source_set_timer(w->timer, dispatch_time(DISPATCH_TIME_NOW, 250 * NSEC_PER_MSEC),
                              250 * NSEC_PER_MSEC, 10 * NSEC_PER_MSEC);
    dispatch_resume(w->timer);
    fprintf(stderr, "hy4 memory: admitted %.2f GiB, %.2f GiB wired, %.2f GiB initial swap\n",
            (double)planned / HY4_GIB, (double)r.wired / HY4_GIB, (double)r.swap / HY4_GIB);
    return w;
}

static void hy4_memory_cancel(void *context) {
    hy4_memory_watch *w = context;
    dispatch_source_cancel(w->timer);
}

static void hy4_memory_stop(hy4_memory_watch *w) {
    if (!w) return;
    /* Serialize with an in-flight reading. The cancel handler owns the context. */
    dispatch_source_t timer = w->timer;
    dispatch_queue_t queue = w->queue;
    int lock = w->m1_lock;
    dispatch_sync_f(queue, w, hy4_memory_cancel);
    close(lock);
    dispatch_release(timer);
    dispatch_release(queue);
}
