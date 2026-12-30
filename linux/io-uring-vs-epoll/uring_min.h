/*
 * uring_min.h - Zero-dependency minimal io_uring wrapper over <linux/io_uring.h>.
 *
 * Maps SQ/CQ rings directly via io_uring_setup(2) and mmap(2) with explicit
 * C11 acquire/release atomics, plus optional provided buffer ring registration
 * (IORING_REGISTER_PBUF_RING) and fixed-file registration.
 *
 * License: MIT
 */

#ifndef URING_MIN_H
#define URING_MIN_H

#define _GNU_SOURCE
#include <errno.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params *p)
{
    return (int)syscall(SYS_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, unsigned to_submit,
                                     unsigned min_complete, unsigned flags)
{
    return (int)syscall(SYS_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static inline int sys_io_uring_register(int fd, unsigned opcode, const void *arg,
                                        unsigned nr_args)
{
    return (int)syscall(SYS_io_uring_register, fd, opcode, arg, nr_args);
}

struct uring {
    int fd;
    unsigned flags;

    void *sq_ptr;
    size_t sq_size;
    void *cq_ptr;
    size_t cq_size;
    struct io_uring_sqe *sqes;
    size_t sqes_size;

    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_mask;
    uint32_t *sq_flags;
    uint32_t *sq_array;
    uint32_t  sq_pending;
    uint32_t  sq_cached_tail;

    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_mask;
    struct io_uring_cqe *cqes;
};

static inline int uring_init(struct uring *r, unsigned entries, unsigned flags)
{
    memset(r, 0, sizeof(*r));
    r->fd = -1;
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    p.flags = flags;
    if (flags & IORING_SETUP_SQPOLL)
        p.sq_thread_idle = 2000;

    int fd = sys_io_uring_setup(entries, &p);
    if (fd < 0)
        return -1;
    r->fd = fd;
    r->flags = p.flags;

    r->sq_size = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    r->cq_size = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (r->cq_size > r->sq_size)
            r->sq_size = r->cq_size;
        r->cq_size = r->sq_size;
    }

    r->sq_ptr = mmap(NULL, r->sq_size, PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (r->sq_ptr == MAP_FAILED)
        return -1;

    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        r->cq_ptr = r->sq_ptr;
    } else {
        r->cq_ptr = mmap(NULL, r->cq_size, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (r->cq_ptr == MAP_FAILED)
            return -1;
    }

    r->sqes_size = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = mmap(NULL, r->sqes_size, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED)
        return -1;

    uint8_t *sq = (uint8_t *)r->sq_ptr;
    uint8_t *cq = (uint8_t *)r->cq_ptr;
    r->sq_head  = (uint32_t *)(sq + p.sq_off.head);
    r->sq_tail  = (uint32_t *)(sq + p.sq_off.tail);
    r->sq_mask  = (uint32_t *)(sq + p.sq_off.ring_mask);
    r->sq_flags = (uint32_t *)(sq + p.sq_off.flags);
    r->sq_array = (uint32_t *)(sq + p.sq_off.array);
    r->sq_cached_tail = *r->sq_tail;

    r->cq_head = (uint32_t *)(cq + p.cq_off.head);
    r->cq_tail = (uint32_t *)(cq + p.cq_off.tail);
    r->cq_mask = (uint32_t *)(cq + p.cq_off.ring_mask);
    r->cqes    = (struct io_uring_cqe *)(cq + p.cq_off.cqes);
    return 0;
}

static inline void uring_close(struct uring *r)
{
    if (r->sqes && r->sqes != MAP_FAILED)
        munmap(r->sqes, r->sqes_size);
    if (r->cq_ptr && r->cq_ptr != MAP_FAILED && r->cq_ptr != r->sq_ptr)
        munmap(r->cq_ptr, r->cq_size);
    if (r->sq_ptr && r->sq_ptr != MAP_FAILED)
        munmap(r->sq_ptr, r->sq_size);
    if (r->fd >= 0)
        close(r->fd);
    r->fd = -1;
}

static inline struct io_uring_sqe *uring_get_sqe(struct uring *r)
{
    uint32_t head = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
    uint32_t next = r->sq_cached_tail + 1;
    if (next - head > *r->sq_mask + 1)
        return NULL;
    uint32_t idx = r->sq_cached_tail & *r->sq_mask;
    r->sq_array[idx] = idx;
    r->sq_cached_tail = next;
    r->sq_pending++;
    struct io_uring_sqe *sqe = &r->sqes[idx];
    memset(sqe, 0, sizeof(*sqe));
    return sqe;
}

static inline int uring_submit_and_wait(struct uring *r, unsigned min_complete,
                                        uint64_t *enter_calls)
{
    unsigned to_submit = r->sq_pending;
    if (to_submit > 0) {
        __atomic_store_n(r->sq_tail, r->sq_cached_tail, __ATOMIC_RELEASE);
        r->sq_pending = 0;
    }

    unsigned flags = 0;
    if (min_complete > 0)
        flags |= IORING_ENTER_GETEVENTS;

    if (r->flags & IORING_SETUP_SQPOLL) {
        uint32_t sqf = __atomic_load_n(r->sq_flags, __ATOMIC_ACQUIRE);
        if (sqf & IORING_SQ_NEED_WAKEUP)
            flags |= IORING_ENTER_SQ_WAKEUP;
        if (min_complete == 0 && !(flags & IORING_ENTER_SQ_WAKEUP))
            return (int)to_submit;
        to_submit = 0;
    } else if (to_submit == 0 && min_complete == 0) {
        return 0;
    }

    if (enter_calls)
        (*enter_calls)++;
    return sys_io_uring_enter(r->fd, to_submit, min_complete, flags);
}

/* Provided buffer ring (Linux 5.19+, IORING_REGISTER_PBUF_RING) */
struct uring_pbuf {
    struct io_uring_buf_ring *br;
    uint8_t *slab;
    uint32_t nbufs;
    uint32_t buf_size;
    uint32_t mask;
    uint16_t bgid;
    uint16_t tail;
};

static inline int uring_pbuf_init(struct uring *r, struct uring_pbuf *pb,
                                  uint16_t bgid, uint32_t nbufs, uint32_t buf_size)
{
    memset(pb, 0, sizeof(*pb));
    pb->bgid = bgid;
    pb->nbufs = nbufs;
    pb->buf_size = buf_size;
    pb->mask = nbufs - 1;

    size_t ring_bytes = nbufs * sizeof(struct io_uring_buf);
    if (ring_bytes < 4096)
        ring_bytes = 4096;
    if (posix_memalign((void **)&pb->br, 4096, ring_bytes) != 0)
        return -1;
    memset(pb->br, 0, ring_bytes);

    if (posix_memalign((void **)&pb->slab, 4096, (size_t)nbufs * buf_size) != 0)
        return -1;

    struct io_uring_buf_reg reg;
    memset(&reg, 0, sizeof(reg));
    reg.ring_addr = (uint64_t)(uintptr_t)pb->br;
    reg.ring_entries = nbufs;
    reg.bgid = bgid;
    if (sys_io_uring_register(r->fd, IORING_REGISTER_PBUF_RING, &reg, 1) < 0)
        return -1;

    for (uint32_t i = 0; i < nbufs; i++) {
        struct io_uring_buf *b = &pb->br->bufs[i];
        b->addr = (uint64_t)(uintptr_t)(pb->slab + (size_t)i * buf_size);
        b->len = buf_size;
        b->bid = (uint16_t)i;
    }
    pb->tail = (uint16_t)nbufs;
    __atomic_store_n(&pb->br->tail, pb->tail, __ATOMIC_RELEASE);
    return 0;
}

static inline void uring_pbuf_recycle(struct uring_pbuf *pb, uint16_t bid)
{
    struct io_uring_buf *b = &pb->br->bufs[pb->tail & pb->mask];
    b->addr = (uint64_t)(uintptr_t)(pb->slab + (size_t)bid * pb->buf_size);
    b->len = pb->buf_size;
    b->bid = bid;
    pb->tail++;
}

static inline void uring_pbuf_commit(struct uring_pbuf *pb)
{
    __atomic_store_n(&pb->br->tail, pb->tail, __ATOMIC_RELEASE);
}

#endif /* URING_MIN_H */
