
#ifndef ONE_THREAD_H
#define ONE_THREAD_H
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef struct { int owner, depth, first; } one_mutex;
typedef struct { int first; } one_cond;
typedef int one_task;

int one_create(one_task *t, const void *attr, void *(*run)(void *), void *arg);
int one_join(one_task t, void **result);
int one_detach(one_task t);
one_task one_self(void);
int one_lock(one_mutex *m);
int one_unlock(one_mutex *m);
int one_wait(one_cond *c, one_mutex *m);
int one_wait_until(one_cond *c, one_mutex *m, const struct timespec *when);
int one_wake(one_cond *c, int all);
int one_poll(struct pollfd *fds, nfds_t n, int ms);
int one_sleep(uint64_t ns);
ssize_t one_read(int fd, void *to, size_t n);
ssize_t one_write(int fd, const void *from, size_t n);
ssize_t one_recv(int fd, void *to, size_t n, int flags);
ssize_t one_send(int fd, const void *from, size_t n, int flags);
int one_accept(int fd, struct sockaddr *a, socklen_t *n);
void one_turn(void);
void one_soon(void);

#ifndef ONE_THREAD_ITSELF
#define pthread_t one_task
#define pthread_mutex_t one_mutex
#define pthread_cond_t one_cond
#define pthread_mutexattr_t int
#undef PTHREAD_MUTEX_INITIALIZER
#undef PTHREAD_COND_INITIALIZER
#define PTHREAD_MUTEX_INITIALIZER {0, 0}
#define PTHREAD_COND_INITIALIZER {0}
#define pthread_create(t, attr, run, arg) one_create(t, attr, run, arg)
#define pthread_join(t, r) one_join(t, r)
#define pthread_detach(t) one_detach(t)
#define pthread_self() one_self()
#define pthread_equal(a, b) ((a) == (b))
#define pthread_mutexattr_init(a) ((void)(a), 0)
#define pthread_mutexattr_settype(a, k) ((void)(a), 0)
#define pthread_mutexattr_destroy(a) ((void)(a), 0)
#define pthread_mutex_init(m, attr) (*(m) = (one_mutex){0, 0}, (void)(attr), 0)
#define pthread_mutex_destroy(m) ((void)(m), 0)
#define pthread_mutex_lock(m) one_lock(m)
#define pthread_mutex_unlock(m) one_unlock(m)
#define pthread_cond_init(c, attr) (*(c) = (one_cond){0}, (void)(attr), 0)
#define pthread_cond_destroy(c) ((void)(c), 0)
#define pthread_cond_wait(c, m) one_wait(c, m)
#define pthread_cond_timedwait(c, m, when) one_wait_until(c, m, when)
#define pthread_cond_signal(c) one_wake(c, 0)
#define pthread_cond_broadcast(c) one_wake(c, 1)
#define poll(f, n, ms) one_poll(f, n, ms)
#define usleep(us) one_sleep((uint64_t)(us) * 1000u)
#define nanosleep(want, left) one_sleep((uint64_t)(want)->tv_sec * 1000000000u + (uint64_t)(want)->tv_nsec)
#define read(fd, p, n) one_read(fd, p, n)
#define write(fd, p, n) one_write(fd, p, n)
#define recv(fd, p, n, f) one_recv(fd, p, n, f)
#define send(fd, p, n, f) one_send(fd, p, n, f)
#define accept(fd, a, n) one_accept(fd, a, n)
#endif
#endif
