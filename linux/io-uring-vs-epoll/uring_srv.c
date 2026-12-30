/*
 * uring_srv.c - Single-threaded io_uring TCP echo server in three modes:
 *
 *   --mode naive   flags=0, single-shot RECV + SEND (the common first port)
 *   --mode tuned   SINGLE_ISSUER | DEFER_TASKRUN + multishot RECV + PBUF_RING
 *   --mode sqpoll  IORING_SETUP_SQPOLL + multishot RECV + PBUF_RING
 *
 * Zero external libraries (raw <linux/io_uring.h> via uring_min.h).
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include "uring_min.h"

#define RING_ENTRIES 4096
#define MAX_FD       8192
#define BUF_SIZE     4096
#define PBUF_COUNT   4096
#define PBUF_BGID    1

enum op_kind { OP_ACCEPT = 1, OP_RECV = 2, OP_SEND = 3, OP_CLOSE = 4 };
enum srv_mode { MODE_NAIVE = 0, MODE_TUNED = 1, MODE_SQPOLL = 2 };

struct conn_buf {
    uint8_t data[BUF_SIZE];
};

static struct conn_buf *g_naive_bufs = NULL;
static volatile sig_atomic_t g_stop = 0;

static void on_sig(int s)
{
    (void)s;
    g_stop = 1;
}

static inline uint64_t pack_ud(uint8_t op, int fd, uint16_t bid)
{
    return ((uint64_t)op << 56) | ((uint64_t)bid << 32) | (uint32_t)fd;
}

static inline uint8_t  ud_op(uint64_t u)  { return (uint8_t)(u >> 56); }
static inline uint16_t ud_bid(uint64_t u) { return (uint16_t)((u >> 32) & 0xFFFF); }
static inline int      ud_fd(uint64_t u)  { return (int)(u & 0xFFFFFFFFU); }

static void pin_cpu(int cpu)
{
    if (cpu < 0)
        return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
}

static void queue_accept(struct uring *r, int lfd, bool multishot)
{
    struct io_uring_sqe *sqe = uring_get_sqe(r);
    if (!sqe) return;
    sqe->opcode = IORING_OP_ACCEPT;
    sqe->fd = lfd;
    if (multishot)
        sqe->ioprio = IORING_ACCEPT_MULTISHOT;
    sqe->user_data = pack_ud(OP_ACCEPT, lfd, 0);
}

static void queue_recv_naive(struct uring *r, int fd)
{
    struct io_uring_sqe *sqe = uring_get_sqe(r);
    if (!sqe) return;
    sqe->opcode = IORING_OP_RECV;
    sqe->fd = fd;
    sqe->addr = (uint64_t)(uintptr_t)g_naive_bufs[fd].data;
    sqe->len = BUF_SIZE;
    sqe->user_data = pack_ud(OP_RECV, fd, 0);
}

static void queue_recv_multishot(struct uring *r, int fd)
{
    struct io_uring_sqe *sqe = uring_get_sqe(r);
    if (!sqe) return;
    sqe->opcode = IORING_OP_RECV;
    sqe->fd = fd;
    sqe->flags = IOSQE_BUFFER_SELECT;
    sqe->buf_group = PBUF_BGID;
    sqe->ioprio = IORING_RECV_MULTISHOT;
    sqe->user_data = pack_ud(OP_RECV, fd, 0);
}

static void queue_send(struct uring *r, int fd, const void *buf, uint32_t len, uint16_t bid)
{
    struct io_uring_sqe *sqe = uring_get_sqe(r);
    if (!sqe) return;
    sqe->opcode = IORING_OP_SEND;
    sqe->fd = fd;
    sqe->addr = (uint64_t)(uintptr_t)buf;
    sqe->len = len;
    sqe->msg_flags = MSG_NOSIGNAL;
    sqe->user_data = pack_ud(OP_SEND, fd, bid);
}

static void queue_close(struct uring *r, int fd)
{
    struct io_uring_sqe *sqe = uring_get_sqe(r);
    if (!sqe) { close(fd); return; }
    sqe->opcode = IORING_OP_CLOSE;
    sqe->fd = fd;
    sqe->user_data = pack_ud(OP_CLOSE, fd, 0);
}

int main(int argc, char **argv)
{
    uint16_t port = 9002;
    int cpu = 0;
    enum srv_mode mode = MODE_TUNED;

    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--port") == 0)
            port = (uint16_t)atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--cpu") == 0)
            cpu = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--mode") == 0) {
            if (strcmp(argv[i + 1], "naive") == 0) mode = MODE_NAIVE;
            else if (strcmp(argv[i + 1], "tuned") == 0) mode = MODE_TUNED;
            else if (strcmp(argv[i + 1], "sqpoll") == 0) mode = MODE_SQPOLL;
            else { fprintf(stderr, "unknown mode: %s\n", argv[i + 1]); return 2; }
        }
    }

    if (mode != MODE_SQPOLL)
        pin_cpu(cpu);
    /*
     * In SQPOLL mode, pinning the process before io_uring_setup() forces the
     * kernel iou-sqp poller thread onto the same CPU core, starving the
     * userspace loop. Let the kernel place the poller on another core, then
     * pin userspace after setup.
     */
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sig;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    int lfd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    setsockopt(lfd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); return 1; }
    if (listen(lfd, 4096) < 0) { perror("listen"); return 1; }

    unsigned setup_flags = 0;
    bool use_pbuf = false;
    if (mode == MODE_TUNED) {
        setup_flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        use_pbuf = true;
    } else if (mode == MODE_SQPOLL) {
        setup_flags = IORING_SETUP_SQPOLL;
        use_pbuf = true;
    }

    struct uring ring;
    if (uring_init(&ring, RING_ENTRIES, setup_flags) < 0) {
        perror("io_uring_setup");
        return 1;
    }
    if (mode == MODE_SQPOLL)
        pin_cpu(cpu);

    struct uring_pbuf pbuf;
    if (use_pbuf) {
        if (uring_pbuf_init(&ring, &pbuf, PBUF_BGID, PBUF_COUNT, BUF_SIZE) < 0) {
            perror("IORING_REGISTER_PBUF_RING");
            return 1;
        }
    } else {
        g_naive_bufs = calloc(MAX_FD, sizeof(struct conn_buf));
        if (!g_naive_bufs) return 1;
    }

    queue_accept(&ring, lfd, use_pbuf);

    uint64_t enter_calls = 0, ops = 0;
    uint32_t head = *ring.cq_head;
    uint32_t cq_mask = *ring.cq_mask;

    while (!g_stop) {
        int r = uring_submit_and_wait(&ring, 1, &enter_calls);
        if (r < 0 && errno == EINTR)
            continue;
        if (r < 0)
            break;

        uint32_t tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
        bool recycled = false;

        while (head != tail) {
            struct io_uring_cqe *cqe = &ring.cqes[head & cq_mask];
            uint8_t op = ud_op(cqe->user_data);
            int fd = ud_fd(cqe->user_data);
            int32_t res = cqe->res;
            uint32_t cflags = cqe->flags;
            uint16_t bid = ud_bid(cqe->user_data);
            head++;

            if (op == OP_ACCEPT) {
                if (res >= 0 && res < MAX_FD) {
                    setsockopt(res, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    if (use_pbuf)
                        queue_recv_multishot(&ring, res);
                    else
                        queue_recv_naive(&ring, res);
                } else if (res >= MAX_FD) {
                    close(res);
                }
                if (!(cflags & IORING_CQE_F_MORE))
                    queue_accept(&ring, lfd, use_pbuf);
            } else if (op == OP_RECV) {
                if (res > 0) {
                    if (use_pbuf) {
                        uint16_t rbid = (uint16_t)(cflags >> IORING_CQE_BUFFER_SHIFT);
                        uint8_t *ptr = pbuf.slab + (size_t)rbid * BUF_SIZE;
                        queue_send(&ring, fd, ptr, (uint32_t)res, rbid);
                        if (!(cflags & IORING_CQE_F_MORE))
                            queue_recv_multishot(&ring, fd);
                    } else {
                        queue_send(&ring, fd, g_naive_bufs[fd].data, (uint32_t)res, 0);
                    }
                    ops++;
                } else {
                    if (use_pbuf && (cflags & IORING_CQE_F_BUFFER)) {
                        uring_pbuf_recycle(&pbuf, (uint16_t)(cflags >> IORING_CQE_BUFFER_SHIFT));
                        recycled = true;
                    }
                    if (res == -ENOBUFS && use_pbuf) {
                        queue_recv_multishot(&ring, fd);
                    } else {
                        queue_close(&ring, fd);
                    }
                }
            } else if (op == OP_SEND) {
                if (use_pbuf) {
                    uring_pbuf_recycle(&pbuf, bid);
                    recycled = true;
                } else if (res > 0) {
                    queue_recv_naive(&ring, fd);
                }
                if (res <= 0)
                    queue_close(&ring, fd);
            }
        }

        __atomic_store_n(ring.cq_head, head, __ATOMIC_RELEASE);
        if (recycled)
            uring_pbuf_commit(&pbuf);
    }

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double u_ms = ru.ru_utime.tv_sec * 1000.0 + ru.ru_utime.tv_usec / 1000.0;
    double s_ms = ru.ru_stime.tv_sec * 1000.0 + ru.ru_stime.tv_usec / 1000.0;
    const char *mname = mode == MODE_NAIVE ? "uring-naive"
                      : mode == MODE_TUNED ? "uring-tuned" : "uring-sqpoll";
    printf("STATS mode=%s ops=%llu syscalls=%llu user_ms=%.2f sys_ms=%.2f\n",
           mname, (unsigned long long)ops, (unsigned long long)enter_calls, u_ms, s_ms);
    fflush(stdout);

    uring_close(&ring);
    close(lfd);
    free(g_naive_bufs);
    return 0;
}
