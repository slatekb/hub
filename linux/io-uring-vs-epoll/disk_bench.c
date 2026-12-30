/*
 * disk_bench.c - Random 4 KiB O_DIRECT NVMe read benchmark:
 *   - pread(2) single-threaded (QD=1)
 *   - pread(2) pthread pool (N threads, QD=N)
 *   - io_uring single-threaded (SINGLE_ISSUER | DEFER_TASKRUN + registered fd, QD=1..64)
 *
 * epoll_ctl(2) returns EPERM on regular files, so regular-file I/O is where
 * io_uring replaces a thread pool rather than epoll.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "uring_min.h"

#define BLK_SZ 4096

static inline uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t xorshift64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void print_row(const char *label, size_t ops, uint64_t elapsed_ns,
                      uint64_t *lats, uint64_t syscalls)
{
    qsort(lats, ops, sizeof(uint64_t), cmp_u64);
    double secs = (double)elapsed_ns / 1e9;
    double iops = (double)ops / secs;
    double mibs = (iops * BLK_SZ) / (1024.0 * 1024.0);
    double p50 = (double)lats[ops / 2] / 1000.0;
    double p99 = (double)lats[(ops * 99) / 100] / 1000.0;
    printf("%-28s IOPS=%8.0f  MiB/s=%6.1f  p50=%6.1f us  p99=%7.1f us  syscalls=%llu\n",
           label, iops, mibs, p50, p99, (unsigned long long)syscalls);
}

static void bench_pread_1t(int fd, uint64_t nblocks, size_t ops)
{
    void *buf = NULL;
    if (posix_memalign(&buf, BLK_SZ, BLK_SZ) != 0) exit(1);
    uint64_t *lats = malloc(ops * sizeof(uint64_t));
    uint64_t rng = 0x9e3779b97f4a7c15ULL;

    uint64_t t0 = now_ns();
    for (size_t i = 0; i < ops; i++) {
        off_t off = (off_t)((xorshift64(&rng) % nblocks) * BLK_SZ);
        uint64_t s0 = now_ns();
        ssize_t r = pread(fd, buf, BLK_SZ, off);
        if (r != BLK_SZ) { perror("pread"); exit(1); }
        lats[i] = now_ns() - s0;
    }
    uint64_t t1 = now_ns();
    print_row("pread (1 thread, QD=1)", ops, t1 - t0, lats, ops);
    free(lats);
    free(buf);
}

struct pool_arg {
    int fd;
    uint64_t nblocks;
    size_t ops;
    uint64_t seed;
    uint64_t *lats;
};

static void *pool_worker(void *p)
{
    struct pool_arg *a = (struct pool_arg *)p;
    void *buf = NULL;
    if (posix_memalign(&buf, BLK_SZ, BLK_SZ) != 0) return NULL;
    uint64_t rng = a->seed;
    for (size_t i = 0; i < a->ops; i++) {
        off_t off = (off_t)((xorshift64(&rng) % a->nblocks) * BLK_SZ);
        uint64_t s0 = now_ns();
        ssize_t r = pread(a->fd, buf, BLK_SZ, off);
        if (r != BLK_SZ) { perror("pread pool"); exit(1); }
        a->lats[i] = now_ns() - s0;
    }
    free(buf);
    return NULL;
}

static void bench_pread_pool(int fd, uint64_t nblocks, size_t ops, int nthreads)
{
    size_t per = ops / (size_t)nthreads;
    size_t actual = per * (size_t)nthreads;
    uint64_t *lats = malloc(actual * sizeof(uint64_t));
    pthread_t *ths = malloc((size_t)nthreads * sizeof(*ths));
    struct pool_arg *args = malloc((size_t)nthreads * sizeof(*args));

    uint64_t t0 = now_ns();
    for (int t = 0; t < nthreads; t++) {
        args[t] = (struct pool_arg){
            .fd = fd, .nblocks = nblocks, .ops = per,
            .seed = 0x123456789abcdefULL ^ ((uint64_t)t * 0x9e3779b97f4a7c15ULL),
            .lats = lats + (size_t)t * per,
        };
        pthread_create(&ths[t], NULL, pool_worker, &args[t]);
    }
    for (int t = 0; t < nthreads; t++)
        pthread_join(ths[t], NULL);
    uint64_t t1 = now_ns();

    char label[64];
    snprintf(label, sizeof(label), "pread (%d threads, QD=%d)", nthreads, nthreads);
    print_row(label, actual, t1 - t0, lats, actual);
    free(args); free(ths); free(lats);
}

static void bench_uring(int fd, uint64_t nblocks, size_t ops, unsigned qd)
{
    struct uring ring;
    if (uring_init(&ring, 256, IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN) < 0) {
        perror("uring_init");
        exit(1);
    }
    int fds[1] = { fd };
    if (sys_io_uring_register(ring.fd, IORING_REGISTER_FILES, fds, 1) < 0) {
        perror("IORING_REGISTER_FILES");
        exit(1);
    }

    uint8_t *slab = NULL;
    if (posix_memalign((void **)&slab, BLK_SZ, (size_t)qd * BLK_SZ) != 0) exit(1);
    uint64_t *slot_ts = calloc(qd, sizeof(uint64_t));
    uint64_t *lats = malloc(ops * sizeof(uint64_t));
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    uint64_t enters = 0;

    size_t issued = 0, done = 0;
    uint32_t head = *ring.cq_head;
    uint32_t mask = *ring.cq_mask;

    uint64_t t0 = now_ns();
    for (unsigned s = 0; s < qd && issued < ops; s++) {
        struct io_uring_sqe *sqe = uring_get_sqe(&ring);
        sqe->opcode = IORING_OP_READ;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = 0;
        sqe->addr = (uint64_t)(uintptr_t)(slab + (size_t)s * BLK_SZ);
        sqe->len = BLK_SZ;
        sqe->off = (xorshift64(&rng) % nblocks) * BLK_SZ;
        sqe->user_data = s;
        slot_ts[s] = now_ns();
        issued++;
    }

    while (done < ops) {
        if (uring_submit_and_wait(&ring, 1, &enters) < 0) {
            if (errno == EINTR) continue;
            perror("io_uring_enter");
            exit(1);
        }
        uint32_t tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
        while (head != tail) {
            struct io_uring_cqe *cqe = &ring.cqes[head & mask];
            unsigned s = (unsigned)cqe->user_data;
            if (cqe->res != BLK_SZ) {
                fprintf(stderr, "uring read failed: %d\n", cqe->res);
                exit(1);
            }
            head++;
            lats[done++] = now_ns() - slot_ts[s];
            if (issued < ops) {
                struct io_uring_sqe *sqe = uring_get_sqe(&ring);
                sqe->opcode = IORING_OP_READ;
                sqe->flags = IOSQE_FIXED_FILE;
                sqe->fd = 0;
                sqe->addr = (uint64_t)(uintptr_t)(slab + (size_t)s * BLK_SZ);
                sqe->len = BLK_SZ;
                sqe->off = (xorshift64(&rng) % nblocks) * BLK_SZ;
                sqe->user_data = s;
                slot_ts[s] = now_ns();
                issued++;
            }
        }
        __atomic_store_n(ring.cq_head, head, __ATOMIC_RELEASE);
    }
    uint64_t t1 = now_ns();

    char label[64];
    snprintf(label, sizeof(label), "io_uring (1 thread, QD=%u)", qd);
    print_row(label, ops, t1 - t0, lats, enters);

    uring_close(&ring);
    free(lats); free(slot_ts); free(slab);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: disk_bench <path-to-test-file> [ops]\n");
        return 2;
    }
    const char *path = argv[1];
    size_t ops = (argc >= 3) ? (size_t)strtoull(argv[2], NULL, 10) : 50000;

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);

    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); return 1; }
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < BLK_SZ * 1024) {
        fprintf(stderr, "file too small\n");
        return 1;
    }
    uint64_t nblocks = (uint64_t)st.st_size / BLK_SZ;
    printf("Random 4 KiB O_DIRECT reads on %s (%llu MiB, %zu ops):\n",
           path, (unsigned long long)(st.st_size / (1024 * 1024)), ops);

    bench_pread_1t(fd, nblocks, ops);
    bench_pread_pool(fd, nblocks, ops, 8);
    bench_uring(fd, nblocks, ops, 1);
    bench_uring(fd, nblocks, ops, 32);
    bench_uring(fd, nblocks, ops, 64);

    close(fd);
    return 0;
}
