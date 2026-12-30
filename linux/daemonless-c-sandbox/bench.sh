#!/usr/bin/env bash
# Reproducible head-to-head benchmark: nscage vs bubblewrap vs Docker
set -euo pipefail

N="${1:-50}"
NSCAGE="${NSCAGE_BIN:-/usr/local/bin/nscage}"
if [ ! -x "$NSCAGE" ]; then
  NSCAGE="$(cd "$(dirname "$0")" && pwd)/nscage"
fi

echo "Kernel: $(uname -r) ($(uname -m))"
echo "Iterations: $N"
echo ""

exec python3 - "$N" "$NSCAGE" <<'PY'
import statistics, subprocess, sys, time, shutil, os

N = int(sys.argv[1])
nscage = sys.argv[2]

def bench(name, cmd, warmup=3):
    for _ in range(warmup):
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode != 0:
            print(f"{name:32s} SKIP ({r.stderr.decode(errors='replace').strip()[:80]})")
            return None
    times = []
    for _ in range(N):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t1 = time.perf_counter()
        assert r.returncode == 0, f"{name} failed with {r.returncode}"
        times.append((t1 - t0) * 1000.0)
    times.sort()
    med = statistics.median(times)
    p95 = times[int(0.95 * (len(times) - 1))]
    print(f"{name:32s} median={med:7.2f} ms   p95={p95:7.2f} ms   min={times[0]:6.2f} ms   max={times[-1]:7.2f} ms")
    return (med, p95)

if shutil.which("nscage") or os.path.exists(nscage):
    # If running inside a delegated cgroup scope, move this bench driver into
    # supervisor/ first so nscage can enable +memory/+pids on the scope root.
    try:
        cg = open("/proc/self/cgroup").read().strip()
        if cg.startswith("0::"):
            base = "/sys/fs/cgroup" + cg[3:]
            if not base.endswith("/supervisor") and os.stat(base).st_uid == os.geteuid():
                sup = base + "/supervisor"
                os.makedirs(sup, exist_ok=True)
                open(sup + "/cgroup.procs", "w").write(f"{os.getpid()}\n")
    except OSError:
        pass

bench("nscage (no-cgroup)", [nscage, "--no-cgroup", "--tmpfs", "/tmp:4m", "--", "/usr/bin/true"])
bench("nscage (full + cgroup v2)", [nscage, "--tmpfs", "/tmp:4m", "--mem", "64M", "--pids", "32", "--", "/usr/bin/true"])
if shutil.which("bwrap"):
    bench("bwrap (--unshare-all)", [
        "bwrap", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev",
        "--unshare-all", "--", "/usr/bin/true"
    ])
if shutil.which("docker"):
    bench("docker run (alpine:3)", ["docker", "run", "--rm", "--network", "none", "alpine:3", "/bin/true"], warmup=2)

print("\nBinary sizes:")
for label, path in [
    ("nscage", nscage),
    ("bwrap", shutil.which("bwrap")),
    ("crun", shutil.which("crun")),
    ("runc", shutil.which("runc")),
    ("containerd", shutil.which("containerd")),
    ("dockerd", shutil.which("dockerd")),
]:
    if path and os.path.exists(path):
        sz = os.path.getsize(path)
        print(f"  {label:14s} {sz / 1024.0:9.1f} KiB  ({path})")
PY
