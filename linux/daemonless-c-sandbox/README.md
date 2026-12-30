# nscage — Daemonless Linux Sandbox & Syscall Auditor in C11

Companion code for the article on [hub.slatekb.com/linux](https://hub.slatekb.com/linux): isolating Linux services and untrusted workloads directly with modern kernel primitives (`clone3`, `open_tree`/`mount_setattr`/`move_mount`, `pivot_root`, `proc` `subset=pid`, Landlock ABI 8, seccomp-bpf, and delegated cgroups v2) without a root daemon.

## Binaries

```sh
make
```

Builds three zero-dependency C11 binaries (`-O2 -Wall -Wextra -Werror`):

- `nscage` (~39 KiB) — unprivileged daemonless sandbox runtime
- `nstrace` (~21 KiB) — `ptrace`-based syscall auditor that composes outside `nscage` and emits JSONL alerts for host-recon and loopback-control probes
- `test_escape` (~17 KiB) — 25-check adversarial isolation probe run inside `nscage`

## Ubuntu 24.04+ / 26.04+ AppArmor Profile

On distributions that set `kernel.apparmor_restrict_unprivileged_userns=1`, install `nscage` and its AppArmor profile once (same mechanism Ubuntu ships for `crun` and `runc`):

```sh
sudo install -m 0755 nscage /usr/local/bin/nscage
sudo install -m 0644 packaging/apparmor/nscage /etc/apparmor.d/nscage
sudo apparmor_parser -r /etc/apparmor.d/nscage
```

## Run Isolation Verification

Runs all 25 checks in both `--net none` (seccomp `AF_UNIX`-only) and `--net host --connect-tcp 443` (Landlock TCP allowlist) inside a delegated cgroup v2 scope:

```sh
make test
```

## Trace a Sandboxed Workload

```sh
./nstrace -o audit.jsonl -- /usr/local/bin/nscage \
  --no-cgroup --ro "$PWD/test_escape:/opt/test_escape" --tmpfs /tmp:8m \
  --net host --connect-tcp 443 -- /opt/test_escape --host-net
cat audit.jsonl
```

## Run Benchmarks

```sh
systemd-run --quiet --user --scope -p Delegate=yes ./bench.sh 50
```

## License

MIT
