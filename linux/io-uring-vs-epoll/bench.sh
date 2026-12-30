#!/usr/bin/env bash
# Reproducible epoll vs io_uring benchmark suite on Linux 6.x / 7.0
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

DISK_FILE="${DISK_FILE:-$PWD/disk_test_256m.bin}"
PORT_BASE="${PORT_BASE:-19100}"

echo "Kernel: $(uname -r) ($(uname -m))"
echo "CPU:    $(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2); print $2; exit}')"
echo ""

run_tcp() {
  local label="$1"
  local srv_cmd="$2"
  local port="$3"
  local conns="$4"
  local size="$5"
  local reqs="$6"

  local log
  log="$(mktemp)"
  $srv_cmd --port "$port" --cpu 0 > "$log" 2>&1 &
  local spid=$!
  sleep 0.15

  local out
  out="$(./tcp_bench --port "$port" --conns "$conns" --size "$size" --reqs "$reqs" --cpu 2)"
  kill -TERM "$spid" 2>/dev/null || true
  wait "$spid" 2>/dev/null || true
  local stats
  stats="$(cat "$log")"
  rm -f "$log"
  printf "%-18s %s  |  %s\n" "$label" "$out" "$stats"
}

echo "=== 1. TCP Echo: 1 connection, 64 B ping-pong (50,000 RPCs) ==="
run_tcp "epoll"        "./epoll_srv"              $((PORT_BASE + 1)) 1   64 50000
run_tcp "uring-naive"  "./uring_srv --mode naive" $((PORT_BASE + 2)) 1   64 50000
run_tcp "uring-tuned"  "./uring_srv --mode tuned" $((PORT_BASE + 3)) 1   64 50000
run_tcp "uring-sqpoll" "./uring_srv --mode sqpoll" $((PORT_BASE + 4)) 1  64 50000
echo ""

echo "=== 2. TCP Echo: 256 concurrent connections, 64 B (200,000 RPCs) ==="
run_tcp "epoll"        "./epoll_srv"              $((PORT_BASE + 5)) 256 64 200000
run_tcp "uring-naive"  "./uring_srv --mode naive" $((PORT_BASE + 6)) 256 64 200000
run_tcp "uring-tuned"  "./uring_srv --mode tuned" $((PORT_BASE + 7)) 256 64 200000
echo ""

echo "=== 3. TCP Echo: 1,024 concurrent connections, 64 B (200,000 RPCs) ==="
run_tcp "epoll"        "./epoll_srv"              $((PORT_BASE + 8)) 1024 64 200000
run_tcp "uring-naive"  "./uring_srv --mode naive" $((PORT_BASE + 9)) 1024 64 200000
run_tcp "uring-tuned"  "./uring_srv --mode tuned" $((PORT_BASE + 10)) 1024 64 200000
echo ""

echo "=== 4. Random 4 KiB O_DIRECT NVMe Reads (256 MiB file, 50,000 ops) ==="
if [ ! -f "$DISK_FILE" ]; then
  dd if=/dev/urandom of="$DISK_FILE" bs=1M count=256 status=none
  sync
fi
./disk_bench "$DISK_FILE" 50000
rm -f "$DISK_FILE"
