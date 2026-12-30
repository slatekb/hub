# io_uring vs epoll on Linux 7.0 — Zero-Dependency C11 Benchmarks

Companion code for the article on [hub.slatekb.com/linux](https://hub.slatekb.com/linux).

Builds four zero-dependency C11 binaries directly against `<linux/io_uring.h>` (no `liburing` required):

- `epoll_srv` — single-threaded non-blocking `epoll` TCP echo server
- `uring_srv` — single-threaded `io_uring` TCP echo server (`--mode naive|tuned|sqpoll`)
- `tcp_bench` — loopback TCP load generator reporting req/s and p50/p95/p99 latency
- `disk_bench` — random 4 KiB `O_DIRECT` NVMe read benchmark (`pread` vs thread pool vs `io_uring` QD=1/32/64)

## Build & Run

```sh
make
chmod +x bench.sh
./bench.sh
```

## License

MIT
