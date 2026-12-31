#define ONE_THREAD_ITSELF
#include "one_thread.h"
#include <fcntl.h>
#include <stdbool.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>

enum { TASKS = 512, FDS = 2 * TASKS, STACK = 8 << 20 };
enum { FREE, READY, WAITING, ENDED };

typedef struct {
    void *sp, *stack, *arg;
    void *(*run)(void *);
    struct pollfd *fds;
    uint64_t until;
    int nfds, waits_on;
    int state, detached, next, woken, broken;
} task;

static task tasks[TASKS] = {{.state = READY}};
static int now_runs, highest = 1;
static struct pollfd asked[FDS + 1];
static int who[FDS + 1], asked_n;
extern int ds4_idle_fd;
extern int (*ds4_me)(void);
extern void (*ds4_sleep)(void);
extern void (*ds4_wake)(int);
extern void (*ds4_yield)(void);
extern void (*ds4_idle_soon)(void);
extern int (*ds4_spare)(void);
extern bool ds4_keys;
static int gpu_pipe[2] = {-1, -1};

void one_switch(void **keep, void *take);
__asm__(".text\n.align 4\n.globl _one_switch\n_one_switch:\n"
        "sub sp, sp, #160\n"
        "stp x19, x20, [sp]\n stp x21, x22, [sp, #16]\n stp x23, x24, [sp, #32]\n stp x25, x26, [sp, #48]\n"
        "stp x27, x28, [sp, #64]\n stp x29, x30, [sp, #80]\n"
        "stp d8, d9, [sp, #96]\n stp d10, d11, [sp, #112]\n stp d12, d13, [sp, #128]\n stp d14, d15, [sp, #144]\n"
        "mov x9, sp\n str x9, [x0]\n mov sp, x1\n"
        "ldp x19, x20, [sp]\n ldp x21, x22, [sp, #16]\n ldp x23, x24, [sp, #32]\n ldp x25, x26, [sp, #48]\n"
        "ldp x27, x28, [sp, #64]\n ldp x29, x30, [sp, #80]\n"
        "ldp d8, d9, [sp, #96]\n ldp d10, d11, [sp, #112]\n ldp d12, d13, [sp, #128]\n ldp d14, d15, [sp, #144]\n"
        "add sp, sp, #160\n ret\n");

static uint64_t clock_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static void look(int ms) {
    uint64_t next = UINT64_MAX, now = clock_ns();
    asked_n = 0;
    for (int i = 0; i < highest; i++) {
        task *t = tasks + i;
        if (t->state != WAITING) continue;
        if (t->until && t->until < next) next = t->until;
        for (int k = 0; k < t->nfds && asked_n < FDS; k++) if (t->fds[k].fd >= 0) { asked[asked_n] = t->fds[k]; who[asked_n++] = i; }
    }
    const int gpu = asked_n;
    if (gpu_pipe[0] >= 0) asked[asked_n++] = (struct pollfd){.fd = gpu_pipe[0], .events = POLLIN};
    if (next != UINT64_MAX) {
        const int left = next <= now ? 0 : (int)((next - now + 999999) / 1000000);
        if (ms < 0 || left < ms) ms = left;
    }
    const int got = poll(asked, (nfds_t)asked_n, ms);
    if (got < 0 && errno == EINTR) for (int k = 0; k < gpu; k++) { tasks[who[k]].broken = 1; tasks[who[k]].state = READY; }
    now = clock_ns();
    for (int k = 0; got > 0 && k < gpu; k++) if (asked[k].revents) tasks[who[k]].state = READY;
    if (got > 0 && gpu < asked_n && asked[gpu].revents) { char b[256]; while (read(gpu_pipe[0], b, sizeof b) == (ssize_t)sizeof b) {} }
    for (int i = 0; i < highest; i++) if (tasks[i].state == WAITING && tasks[i].until && tasks[i].until <= now) tasks[i].state = READY;
}

static void go(int to) {
    const int from = now_runs;
    if (to == from) return;
    now_runs = to;
    one_switch(&tasks[from].sp, tasks[to].sp);
}

static void give_way(void) {
    for (;;) {
        for (int k = 1; k <= highest; k++) {
            const int i = (now_runs + k) % highest;
            if (tasks[i].state == READY) { go(i); return; }
        }
        look(ds4_spare ? ds4_spare() : -1);
    }
}

static void begin(void) {
    task *t = tasks + now_runs;
    t->run(t->arg);
    t->state = ENDED;
    for (int i = 0; i < highest; i++) if (tasks[i].state == WAITING && tasks[i].waits_on == now_runs + 1) { tasks[i].waits_on = 0; tasks[i].state = READY; }
    give_way();
}

int one_create(one_task *id, void *(*run)(void *), void *arg) {
    int i = 1;
    while (i < TASKS && !(tasks[i].state == FREE || (tasks[i].state == ENDED && tasks[i].detached))) i++;
    if (i == TASKS) return EAGAIN;
    task *t = tasks + i;
    void *stack = t->stack;
    if (!stack) {
        stack = mmap(NULL, STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (stack == MAP_FAILED) return EAGAIN;
        mprotect(stack, (size_t)getpagesize(), PROT_NONE);
    }
    *t = (task){.stack = stack, .run = run, .arg = arg, .state = READY};
    uint64_t *top = (uint64_t *)((char *)stack + STACK) - 20;
    memset(top, 0, 160);
    top[11] = (uint64_t)(uintptr_t)begin;
    t->sp = top;
    if (i >= highest) highest = i + 1;
    if (id) *id = i;
    if (gpu_pipe[0] < 0 && !pipe(gpu_pipe)) {
        for (int k = 0; k < 2; k++) { fcntl(gpu_pipe[k], F_SETFL, O_NONBLOCK); fcntl(gpu_pipe[k], F_SETFD, FD_CLOEXEC); }
        ds4_idle_fd = gpu_pipe[1];
        ds4_me = one_self;
        ds4_sleep = one_wait_here;
        ds4_wake = one_wake_him;
        ds4_idle_soon = one_soon;
        ds4_yield = one_yield;
    }
    return 0;
}

int one_join(one_task i) {
    if (i <= 0 || i >= highest || tasks[i].state == FREE) return ESRCH;
    while (tasks[i].state != ENDED) { tasks[now_runs].waits_on = i + 1; tasks[now_runs].state = WAITING; give_way(); }
    tasks[i].state = FREE;
    return 0;
}

int one_detach(one_task i) { if (i <= 0 || i >= highest) return ESRCH; tasks[i].detached = 1; return 0; }
one_task one_self(void) { return now_runs; }

void one_enter(one_door *d) {
    const int me = now_runs + 1;
    if (d->inside && d->inside != me) {
        int *last = &d->first;
        while (*last) last = &tasks[*last - 1].next;
        *last = me;
        tasks[now_runs].next = 0;
        while (d->inside != me) { tasks[now_runs].state = WAITING; give_way(); }
    }
    d->inside = me;
    d->depth++;
}
void one_leave(one_door *d) {
    if (--d->depth) return;
    d->inside = d->first;
    if (!d->first) return;
    task *t = tasks + d->first - 1;
    d->first = t->next;
    t->next = 0;
    t->state = READY;
}

static int wait_for(one_event *c, uint64_t until) {
    task *t = tasks + now_runs;
    int *last = &c->first;
    while (*last) last = &tasks[*last - 1].next;
    *last = now_runs + 1;
    t->next = 0;
    t->woken = 0;
    t->until = until;
    t->state = WAITING;
    give_way();
    t->until = 0;
    if (!t->woken) for (int *p = &c->first; *p; p = &tasks[*p - 1].next) if (*p == now_runs + 1) { *p = t->next; break; }
    t->next = 0;
    return t->woken ? 0 : ETIMEDOUT;
}
int one_wait(one_event *c) { return wait_for(c, 0); }
int one_wait_until(one_event *c, const struct timespec *when) {
    struct timespec n;
    clock_gettime(CLOCK_REALTIME, &n);
    const int64_t left = (int64_t)(when->tv_sec - n.tv_sec) * 1000000000 + when->tv_nsec - n.tv_nsec;
    return wait_for(c, clock_ns() + (left > 0 ? (uint64_t)left : 1));
}
int one_wake(one_event *c, int all) {
    while (c->first) {
        task *t = tasks + c->first - 1;
        c->first = t->next;
        t->next = 0;
        t->woken = 1;
        t->state = READY;
        if (!all) break;
    }
    return 0;
}

void one_wait_here(void) { tasks[now_runs].state = WAITING; give_way(); }
void one_wake_him(int i) { if (tasks[i].state == WAITING) tasks[i].state = READY; }

void one_yield(void) {
    look(0);
    for (int k = 1; k < highest; k++) {
        const int i = (now_runs + k) % highest;
        if (tasks[i].state == READY) { go(i); return; }
    }
}

void one_soon(void) {
    static uint64_t last;
    const uint64_t now = clock_ns();
    if (now - last < 4000000) return;
    last = now;
    look(0);
    for (int k = 1; k < highest; k++) {
        const int i = (now_runs + k) % highest;
        if (tasks[i].state == READY) { go(i); return; }
    }
}

int one_poll(struct pollfd *fds, nfds_t n, int ms) {
    int got = poll(fds, n, 0);
    task *t = tasks + now_runs;
    if (got || !ms) {
        if (!got) { t->until = clock_ns(); t->state = WAITING; give_way(); t->until = 0; got = poll(fds, n, 0); }
        return got;
    }
    t->fds = fds;
    t->nfds = (int)n;
    t->until = ms < 0 ? 0 : clock_ns() + (uint64_t)ms * 1000000u;
    t->state = WAITING;
    give_way();
    t->nfds = 0;
    t->fds = NULL;
    t->until = 0;
    if (t->broken) { t->broken = 0; errno = EINTR; return -1; }
    return poll(fds, n, 0);
}

int one_sleep(uint64_t ns) {
    task *t = tasks + now_runs;
    t->until = clock_ns() + (ns ? ns : 1);
    t->state = WAITING;
    give_way();
    t->until = 0;
    return 0;
}

static int until_it_can(int fd, short what, int option) {
    struct timeval v = {0};
    socklen_t n = sizeof v;
    const int limit = option && !getsockopt(fd, SOL_SOCKET, option, &v, &n) && (v.tv_sec || v.tv_usec) ? (int)(v.tv_sec * 1000 + v.tv_usec / 1000) : -1;
    struct pollfd p = {.fd = fd, .events = what};
    if (one_poll(&p, 1, limit) > 0) return 1;
    errno = EAGAIN;
    return 0;
}
static int blocks(int fd) { const int f = fcntl(fd, F_GETFL); struct stat s; return f >= 0 && !(f & O_NONBLOCK) && !fstat(fd, &s) && !S_ISREG(s.st_mode) && !S_ISDIR(s.st_mode); }

ssize_t one_read(int fd, void *to, size_t n) { if (!fd) ds4_keys = true; if ((highest > 1 || ds4_spare) && blocks(fd)) { struct pollfd p = {.fd = fd, .events = POLLIN}; if (!poll(&p, 1, 0)) (void)until_it_can(fd, POLLIN, 0); } return read(fd, to, n); }
ssize_t one_write(int fd, const void *from, size_t n) { return write(fd, from, n); }
ssize_t one_recv(int fd, void *to, size_t n, int flags) {
    for (;;) {
        const ssize_t k = recv(fd, to, n, flags | MSG_DONTWAIT);
        if (k >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK) || (flags & MSG_DONTWAIT) || !until_it_can(fd, POLLIN, SO_RCVTIMEO)) return k;
    }
}
ssize_t one_send(int fd, const void *from, size_t n, int flags) {
    for (;;) {
        const ssize_t k = send(fd, from, n, flags | MSG_DONTWAIT);
        if (k >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK) || (flags & MSG_DONTWAIT) || !until_it_can(fd, POLLOUT, SO_SNDTIMEO)) return k;
    }
}
int one_accept(int fd, struct sockaddr *a, socklen_t *n) {
    struct pollfd p = {.fd = fd, .events = POLLIN};
    while (one_poll(&p, 1, -1) < 0) if (errno == EINTR) return -1;
    ds4_keys = true;
    return accept(fd, a, n);
}
