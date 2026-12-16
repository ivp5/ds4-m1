/* The lock and the physical reserve protect the machine. Distinguish
 * total swap occupancy, growth in use, and page I/O by other processes. */
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <pwd.h>
#include <limits.h>
#include <errno.h>
#include <sys/stat.h>

#define HY4_GIB (UINT64_C(1) << 30)
#define HY4_SWAP_HIGH (13 * HY4_GIB / 4)
#define HY4_SWAP_STOP UINT64_C(4000000000)
#define HY4_SWAP_GROWTH UINT64_C(2000000000)

typedef struct {
    uint64_t physical, wired, swap, anonymous, compressed, available;
    uint64_t inactive, file;
} hy4_vm_reading;

typedef struct {
    int m1_lock;
    uint64_t initial_swap, resized_at;
} hy4_memory_state;

static hy4_memory_state g_hy4_memory={.m1_lock=-1};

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
    r->available = (uint64_t)vm.free_count * vm_kernel_page_size;
    r->inactive = (uint64_t)vm.inactive_count * vm_kernel_page_size;
    r->file = (uint64_t)vm.external_page_count * vm_kernel_page_size;
    r->anonymous = (uint64_t)vm.internal_page_count * vm_kernel_page_size;
    r->compressed = (uint64_t)vm.compressor_page_count * vm_kernel_page_size;
    r->swap = sw.xsu_used;
    return true;
}

static bool hy4_wired_fits(hy4_vm_reading r, uint64_t planned) {
    const uint64_t reserve = 4 * HY4_GIB;
    return r.physical > reserve && r.wired < r.physical - reserve &&
           planned <= r.physical - reserve - r.wired;
}

static bool hy4_swap_grew(uint64_t initial, uint64_t current) {
    return current >= initial && current - initial >= HY4_SWAP_GROWTH;
}

/* Do not budget the SSD table or double charge the file cache. Debit the
 * physical compressor, not the nominal size of its uncompressed pages.
 * At runtime the worker already contributes to the counters. */
static uint64_t hy4_used(hy4_vm_reading r) {
    return r.wired + r.anonymous + r.compressed;
}

static bool hy4_physical_fits(hy4_vm_reading r, uint64_t additional) {
    if (!hy4_wired_fits(r, additional)) return false;
    uint64_t room = r.physical - 4 * HY4_GIB - r.wired - additional;
    return r.anonymous <= room && r.compressed <= room - r.anonymous;
}

/* Above the high-water mark stop spending RAM on optional expansion.
 * A file-cache page need not be free at launch to be reclaimable. */
static bool hy4_can_grow(hy4_vm_reading r, uint64_t unit) {
    return r.swap < HY4_SWAP_HIGH && r.available >= unit && hy4_physical_fits(r, 2*unit);
}

static const char *hy4_vm_violation(const hy4_memory_state *w, hy4_vm_reading r) {
    /* VM swapouts counts writes by every process, including churn at
     * constant occupancy. Bound net growth from admission, independently
     * of the absolute ceiling and of the physical RAM reserve. */
    if (r.swap >= HY4_SWAP_STOP)
        return "hy4 memory: total system swap reached 4 GB\n";
    if (hy4_swap_grew(w->initial_swap, r.swap))
        return "hy4 memory: swap grew by at least 2 GB since admission\n";
    if (!hy4_physical_fits(r, 0))
        return "hy4 memory: physical reserve exhausted after cache relief\n";
    return NULL;
}

/* A full diagnostic pipe must never delay releasing the model. */
static void hy4_memory_exit(const char *message, int code) {
    int flags = fcntl(STDERR_FILENO, F_GETFL, 0);
    if (flags >= 0 && fcntl(STDERR_FILENO, F_SETFL, flags | O_NONBLOCK) >= 0) {
        (void)write(STDERR_FILENO, message, strlen(message));
    }
    _exit(code);
}

/* Explain a refusal from the sample that caused it. Do not sample again or
 * subtract a file cache. All counts here are physical bytes, including the
 * compressor's actual footprint. The policy above still decides admission. */
static void hy4_plan_refused(hy4_vm_reading r, uint64_t planned, const char *phase) {
    char msg[384];
    const double g = (double)HY4_GIB;
    double room = (r.physical/g) - 4.0 - r.wired/g - r.anonymous/g - r.compressed/g;
    snprintf(msg, sizeof msg,
             "hy4 memory: %s plan %.3f GiB, available %.3f GiB "
             "(physical %.3f, reserve 4, wired %.3f, anonymous %.3f, compressor %.3f), "
             "swap %.3f GiB\n", phase, planned/g, room < 0 ? 0 : room,
             r.physical/g, r.wired/g, r.anonymous/g, r.compressed/g, r.swap/g);
    hy4_memory_exit(msg, 77);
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

/* Hold the lock while choosing the cache. Price and check that choice
 * against the same VM reading. A one-page change between two reads used
 * to reject an entire request instead of selecting one bank less. */
static int hy4_memory_claim(hy4_vm_reading *r, uint64_t minimum) {
    int lock = hy4_take_m1_lock();
    if (lock < 0)
        hy4_memory_exit("hy4 memory: DeepSeek M1 lock busy or unavailable\n", 75);
    /* The last worker can exit before its wired pages disappear from
     * HOST_VM_INFO64. Retry only an unaffordable minimum, never wait
     * for optional banks. Keep the lock and charge each actual sample. */
    for (unsigned poll=0;;poll++) {
        if (!hy4_vm_sample(r))
            hy4_memory_exit("hy4 memory: cannot read admission VM counters\n", 77);
        if (r->swap >= HY4_SWAP_STOP || hy4_physical_fits(*r,minimum) || poll==7) {
            if (poll) fprintf(stderr,"hy4 handoff: %u rechecks, wired %llu MiB\n",poll,
                              (unsigned long long)(r->wired>>20));
            return lock;
        }
        usleep(12500u<<poll);
    }
}

static hy4_memory_state *hy4_memory_start(int lock, hy4_vm_reading r, uint64_t planned) {
    if (!hy4_physical_fits(r,planned)) hy4_plan_refused(r,planned,"insufficient RAM,");
    if (r.swap>=HY4_SWAP_STOP)
        hy4_memory_exit("hy4 memory: total system swap reached 4 GB\n",77);
    g_hy4_memory=(hy4_memory_state){.m1_lock=lock,.initial_swap=r.swap};
    fprintf(stderr, "hy4 memory: admitted %.2f GiB, %.2f GiB wired, %.2f GiB initial swap\n",
            (double)planned / HY4_GIB, (double)r.wired / HY4_GIB, (double)r.swap / HY4_GIB);
    return &g_hy4_memory;
}

static void hy4_memory_stop(hy4_memory_state *w) {
    if (!w) return;
    close(w->m1_lock);
    *w=(hy4_memory_state){.m1_lock=-1};
}
