
#ifndef ONE_THREAD_H
#define ONE_THREAD_H
#include <errno.h>
#include <poll.h>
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

typedef struct { int first; } one_event;
typedef struct { int inside, depth, first; } one_door;
typedef int one_task;

int one_create(one_task *t, void *(*run)(void *), void *arg);
int one_join(one_task t);
int one_detach(one_task t);
one_task one_self(void);
void one_enter(one_door *d);
void one_leave(one_door *d);
int one_wait(one_event *c);
int one_wait_until(one_event *c, const struct timespec *when);
int one_wake(one_event *c, int all);
int one_poll(struct pollfd *fds, nfds_t n, int ms);
int one_sleep(uint64_t ns);
ssize_t one_read(int fd, void *to, size_t n);
ssize_t one_write(int fd, const void *from, size_t n);
ssize_t one_recv(int fd, void *to, size_t n, int flags);
ssize_t one_send(int fd, const void *from, size_t n, int flags);
int one_accept(int fd, struct sockaddr *a, socklen_t *n);
void one_wait_here(void);
void one_wake_him(int task);
void one_soon(void);
void one_yield(void);

#ifndef ONE_THREAD_ITSELF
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
