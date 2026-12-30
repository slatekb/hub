/*
 * tcp_bench.c - Loopback TCP echo load generator with per-request latency percentiles.
 *
 * Keeps N connections active in parallel (one in-flight RPC per connection),
 * pinned to a separate CPU core from the server under test.
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

struct client {
    int      fd;
    size_t   got;
    uint64_t sent_ns;
};

int main(int argc, char **argv)
{
    uint16_t port = 9001;
    int conns = 1;
    size_t msg_sz = 64;
    size_t total_reqs = 50000;
    int cpu = 2;

    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--port") == 0) port = (uint16_t)atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--conns") == 0) conns = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--size") == 0) msg_sz = (size_t)atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--reqs") == 0) total_reqs = (size_t)strtoull(argv[i + 1], NULL, 10);
        else if (strcmp(argv[i], "--cpu") == 0) cpu = atoi(argv[i + 1]);
    }

    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        (void)sched_setaffinity(0, sizeof(set), &set);
    }

    uint8_t *tx = malloc(msg_sz);
    uint8_t *rx = malloc(msg_sz);
    uint64_t *lats = malloc(total_reqs * sizeof(uint64_t));
    struct client *cs = calloc((size_t)conns, sizeof(*cs));
    if (!tx || !rx || !lats || !cs) return 1;
    memset(tx, 'A', msg_sz);

    int ep = epoll_create1(EPOLL_CLOEXEC);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    int one = 1;
    for (int i = 0; i < conns; i++) {
        int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) { perror("socket"); return 1; }
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
            perror("connect");
            return 1;
        }
        int fl = fcntl(fd, F_GETFL, 0);
        fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        cs[i].fd = fd;
        struct epoll_event ev = { .events = EPOLLIN, .data.u32 = (uint32_t)i };
        epoll_ctl(ep, EPOLL_CTL_ADD, fd, &ev);
    }

    /* Warmup (with blocking read timeout so a server error never hangs) */
    struct timeval tv = { .tv_sec = 2, .tv_usec = 0 };
    setsockopt(cs[0].fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    for (int w = 0; w < 200; w++) {
        ssize_t n = write(cs[0].fd, tx, msg_sz);
        if (n != (ssize_t)msg_sz) { perror("warmup write"); return 1; }
        size_t got = 0;
        while (got < msg_sz) {
            struct pollfd pfd = { .fd = cs[0].fd, .events = POLLIN };
            if (poll(&pfd, 1, 2000) <= 0) {
                fprintf(stderr, "tcp_bench: warmup timeout\n");
                return 1;
            }
            ssize_t r = read(cs[0].fd, rx, msg_sz - got);
            if (r > 0) got += (size_t)r;
            else if (r == 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) {
                fprintf(stderr, "tcp_bench: warmup read failed\n");
                return 1;
            }
        }
    }

    size_t sent = 0, done = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < conns && sent < total_reqs; i++) {
        cs[i].sent_ns = now_ns();
        cs[i].got = 0;
        ssize_t w = write(cs[i].fd, tx, msg_sz);
        if (w != (ssize_t)msg_sz) { perror("initial write"); return 1; }
        sent++;
    }

    struct epoll_event evs[1024];
    while (done < total_reqs) {
        int n = epoll_wait(ep, evs, 1024, 5000);
        if (n <= 0) {
            fprintf(stderr, "tcp_bench: timeout at done=%zu/%zu\n", done, total_reqs);
            return 1;
        }
        for (int i = 0; i < n; i++) {
            struct client *c = &cs[evs[i].data.u32];
            for (;;) {
                ssize_t r = read(c->fd, rx, msg_sz - c->got);
                if (r > 0) {
                    c->got += (size_t)r;
                    if (c->got == msg_sz) {
                        uint64_t dt = now_ns() - c->sent_ns;
                        if (done < total_reqs)
                            lats[done] = dt;
                        done++;
                        c->got = 0;
                        if (sent < total_reqs) {
                            c->sent_ns = now_ns();
                            ssize_t w = write(c->fd, tx, msg_sz);
                            if (w != (ssize_t)msg_sz) { perror("write"); return 1; }
                            sent++;
                        }
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }
    uint64_t t1 = now_ns();

    qsort(lats, total_reqs, sizeof(uint64_t), cmp_u64);
    double secs = (double)(t1 - t0) / 1e9;
    double rps = (double)total_reqs / secs;
    double p50 = (double)lats[total_reqs / 2] / 1000.0;
    double p95 = (double)lats[(total_reqs * 95) / 100] / 1000.0;
    double p99 = (double)lats[(total_reqs * 99) / 100] / 1000.0;
    printf("BENCH conns=%d size=%zu reqs=%zu rps=%.0f p50_us=%.2f p95_us=%.2f p99_us=%.2f\n",
           conns, msg_sz, total_reqs, rps, p50, p95, p99);

    for (int i = 0; i < conns; i++) close(cs[i].fd);
    close(ep);
    free(cs); free(lats); free(rx); free(tx);
    return 0;
}
