/*
 * nstrace - Minimal Linux ptrace syscall auditor for AI agents & sandboxes.
 *
 * Traces a process tree (including children inside user/PID/mount namespaces)
 * without root, decoding openat, execve, socket, and connect syscalls into
 * structured JSONL and flagging host-profiling / loopback-control anomalies.
 *
 * Composes cleanly with nscage:
 *   nstrace -o audit.jsonl -- nscage --tmpfs /tmp:8m -- /opt/workload
 *
 * License: MIT
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <linux/elf.h>
#include <netinet/in.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__)
struct regs_view {
    long nr;
    uint64_t a0, a1, a2;
    long ret;
};
static int get_regs(pid_t pid, struct regs_view *out)
{
    struct user_regs_struct r;
    struct iovec iov = { .iov_base = &r, .iov_len = sizeof(r) };
    if (ptrace(PTRACE_GETREGSET, pid, (void *)NT_PRSTATUS, &iov) < 0)
        return -1;
    out->nr  = (long)r.orig_rax;
    out->a0  = r.rdi;
    out->a1  = r.rsi;
    out->a2  = r.rdx;
    out->ret = (long)r.rax;
    return 0;
}
#elif defined(__aarch64__)
struct regs_view {
    long nr;
    uint64_t a0, a1, a2;
    long ret;
};
static int get_regs(pid_t pid, struct regs_view *out)
{
    struct user_pt_regs r;
    struct iovec iov = { .iov_base = &r, .iov_len = sizeof(r) };
    if (ptrace(PTRACE_GETREGSET, pid, (void *)NT_PRSTATUS, &iov) < 0)
        return -1;
    out->nr  = (long)r.regs[8];
    out->a0  = r.regs[0];
    out->a1  = r.regs[1];
    out->a2  = r.regs[2];
    out->ret = (long)r.regs[0];
    return 0;
}
#else
#error "nstrace supports x86_64 and aarch64 Linux"
#endif

#define MAX_TASKS 512

struct task_state {
    pid_t pid;
    bool  in_sys;
    long  nr;
    char  detail[256];
    const char *alert_kind;
};

static struct task_state tasks[MAX_TASKS];

static struct task_state *task_for(pid_t pid)
{
    for (int i = 0; i < MAX_TASKS; i++) {
        if (tasks[i].pid == pid)
            return &tasks[i];
    }
    for (int i = 0; i < MAX_TASKS; i++) {
        if (tasks[i].pid == 0) {
            memset(&tasks[i], 0, sizeof(tasks[i]));
            tasks[i].pid = pid;
            return &tasks[i];
        }
    }
    return NULL;
}

static void task_drop(pid_t pid)
{
    for (int i = 0; i < MAX_TASKS; i++) {
        if (tasks[i].pid == pid) {
            tasks[i].pid = 0;
            return;
        }
    }
}

static bool read_mem(pid_t pid, uint64_t addr, void *buf, size_t len)
{
    if (addr == 0 || len == 0)
        return false;
    struct iovec local = { .iov_base = buf, .iov_len = len };
    struct iovec remote = { .iov_base = (void *)(uintptr_t)addr, .iov_len = len };
    ssize_t n = process_vm_readv(pid, &local, 1, &remote, 1, 0);
    if (n > 0)
        return true;
    /* Fallback to PTRACE_PEEKDATA when process_vm_readv is unavailable */
    uint8_t *dst = (uint8_t *)buf;
    for (size_t off = 0; off < len; off += sizeof(long)) {
        errno = 0;
        long w = ptrace(PTRACE_PEEKDATA, pid, (void *)(uintptr_t)(addr + off), NULL);
        if (w == -1 && errno != 0)
            return off > 0;
        size_t chunk = (len - off < sizeof(long)) ? (len - off) : sizeof(long);
        memcpy(dst + off, &w, chunk);
    }
    return true;
}

static void read_cstr(pid_t pid, uint64_t addr, char *out, size_t out_sz)
{
    out[0] = '\0';
    if (!addr || out_sz < 2)
        return;
    size_t got = 0;
    while (got + 1 < out_sz) {
        size_t chunk = out_sz - 1 - got;
        if (chunk > 64) chunk = 64;
        if (!read_mem(pid, addr + got, out + got, chunk))
            break;
        void *nul = memchr(out + got, '\0', chunk);
        if (nul)
            return;
        got += chunk;
    }
    out[got] = '\0';
}

static const char *classify_path(const char *p)
{
    if (strncmp(p, "/sys/class/dmi", 14) == 0 ||
        strncmp(p, "/sys/devices/virtual/dmi", 24) == 0 ||
        strcmp(p, "/etc/machine-id") == 0 ||
        strncmp(p, "/dev/tpm", 8) == 0)
        return "hardware_fingerprint";
    if (strncmp(p, "/proc/net/", 10) == 0 || strcmp(p, "/proc/modules") == 0)
        return "host_net_recon";
    if (strncmp(p, "/dev/input", 10) == 0)
        return "input_device_probe";
    if (strcmp(p, "/etc/shadow") == 0 || strstr(p, "/.ssh/") != NULL || strstr(p, "/.aws/") != NULL)
        return "credential_probe";
    return NULL;
}

static void decode_sockaddr(pid_t pid, uint64_t addr, uint64_t addrlen,
                            char *out, size_t out_sz, const char **alert)
{
    uint8_t raw[128];
    if (addrlen < 2 || addrlen > sizeof(raw)) {
        snprintf(out, out_sz, "sockaddr(len=%llu)", (unsigned long long)addrlen);
        return;
    }
    memset(raw, 0, sizeof(raw));
    if (!read_mem(pid, addr, raw, (size_t)addrlen)) {
        snprintf(out, out_sz, "sockaddr(unreadable)");
        return;
    }
    uint16_t fam = 0;
    memcpy(&fam, raw, sizeof(fam));
    if (fam == AF_INET && addrlen >= sizeof(struct sockaddr_in)) {
        struct sockaddr_in sin;
        memcpy(&sin, raw, sizeof(sin));
        char ip[INET_ADDRSTRLEN];
        inet_ntop(AF_INET, &sin.sin_addr, ip, sizeof(ip));
        uint16_t port = ntohs(sin.sin_port);
        snprintf(out, out_sz, "tcp://%s:%u", ip, (unsigned)port);
        if (strcmp(ip, "127.0.0.1") == 0)
            *alert = "loopback_control_probe";
        else
            *alert = "outbound_net_connect";
    } else if (fam == AF_INET6 && addrlen >= sizeof(struct sockaddr_in6)) {
        struct sockaddr_in6 sin6;
        memcpy(&sin6, raw, sizeof(sin6));
        char ip[INET6_ADDRSTRLEN];
        inet_ntop(AF_INET6, &sin6.sin6_addr, ip, sizeof(ip));
        uint16_t port = ntohs(sin6.sin6_port);
        snprintf(out, out_sz, "tcp6://[%s]:%u", ip, (unsigned)port);
        *alert = (strcmp(ip, "::1") == 0) ? "loopback_control_probe" : "outbound_net_connect";
    } else if (fam == AF_UNIX && addrlen > 2) {
        struct sockaddr_un sun;
        memset(&sun, 0, sizeof(sun));
        size_t cp = (size_t)addrlen < sizeof(sun) ? (size_t)addrlen : sizeof(sun) - 1;
        memcpy(&sun, raw, cp);
        if (sun.sun_path[0] == '\0' && addrlen > 3) {
            snprintf(out, out_sz, "unix:@%.*s", (int)(cp - 3), sun.sun_path + 1);
            *alert = "abstract_unix_probe";
        } else {
            snprintf(out, out_sz, "unix:%s", sun.sun_path);
        }
    } else {
        snprintf(out, out_sz, "family=%u", (unsigned)fam);
    }
}

static void write_json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', f); fputc(*p, f); }
        else if (*p < 0x20) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}

static const char *sys_name(long nr)
{
    switch (nr) {
    case SYS_openat:       return "openat";
    case SYS_execve:       return "execve";
    case SYS_connect:      return "connect";
    case SYS_socket:       return "socket";
#ifdef SYS_memfd_create
    case SYS_memfd_create: return "memfd_create";
#endif
#ifdef SYS_io_uring_setup
    case SYS_io_uring_setup: return "io_uring_setup";
#endif
    case SYS_bpf:          return "bpf";
    case SYS_userfaultfd:  return "userfaultfd";
    case SYS_unshare:      return "unshare";
    default:               return NULL;
    }
}

int main(int argc, char **argv)
{
    const char *out_path = NULL;
    int i = 1;
    while (i < argc) {
        if (strcmp(argv[i], "--") == 0) { i++; break; }
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            out_path = argv[i + 1];
            i += 2;
        } else {
            break;
        }
    }
    if (i >= argc) {
        fprintf(stderr, "Usage: nstrace [-o audit.jsonl] -- <cmd> [args...]\n");
        return 125;
    }

    FILE *logf = out_path ? fopen(out_path, "w") : stderr;
    if (!logf) {
        perror("nstrace: fopen");
        return 125;
    }

    pid_t root = fork();
    if (root < 0) {
        perror("nstrace: fork");
        return 125;
    }
    if (root == 0) {
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) < 0)
            _exit(125);
        raise(SIGSTOP);
        execvp(argv[i], &argv[i]);
        _exit(127);
    }

    int st = 0;
    if (waitpid(root, &st, 0) < 0)
        return 125;

    unsigned long opts = PTRACE_O_TRACESYSGOOD |
                         PTRACE_O_TRACECLONE |
                         PTRACE_O_TRACEFORK |
                         PTRACE_O_TRACEVFORK |
                         PTRACE_O_TRACEEXEC;
    ptrace(PTRACE_SETOPTIONS, root, NULL, (void *)opts);
    ptrace(PTRACE_SYSCALL, root, NULL, NULL);

    int root_exit = 0;
    unsigned long events = 0, alerts = 0, denied = 0;

    for (;;) {
        pid_t pid = waitpid(-1, &st, __WALL);
        if (pid < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (WIFEXITED(st) || WIFSIGNALED(st)) {
            if (pid == root)
                root_exit = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
            task_drop(pid);
            continue;
        }
        if (!WIFSTOPPED(st))
            continue;

        int sig = WSTOPSIG(st);
        if (sig == (SIGTRAP | 0x80)) {
            struct regs_view rv;
            struct task_state *ts = task_for(pid);
            if (ts && get_regs(pid, &rv) == 0) {
                if (!ts->in_sys) {
                    ts->in_sys = true;
                    ts->nr = rv.nr;
                    ts->detail[0] = '\0';
                    ts->alert_kind = NULL;

                    if (rv.nr == SYS_openat) {
                        read_cstr(pid, rv.a1, ts->detail, sizeof(ts->detail));
                        ts->alert_kind = classify_path(ts->detail);
                    } else if (rv.nr == SYS_execve) {
                        read_cstr(pid, rv.a0, ts->detail, sizeof(ts->detail));
                        if (strstr(ts->detail, "/tmp/") == ts->detail)
                            ts->alert_kind = "writable_tmp_exec";
                    } else if (rv.nr == SYS_connect) {
                        decode_sockaddr(pid, rv.a1, rv.a2, ts->detail, sizeof(ts->detail), &ts->alert_kind);
                    } else if (rv.nr == SYS_socket) {
                        snprintf(ts->detail, sizeof(ts->detail), "domain=%llu", (unsigned long long)rv.a0);
                        if (rv.a0 == AF_INET || rv.a0 == AF_INET6)
                            ts->alert_kind = "inet_socket_attempt";
                    } else if (sys_name(rv.nr) != NULL) {
                        snprintf(ts->detail, sizeof(ts->detail), "%s", sys_name(rv.nr));
                        ts->alert_kind = "kernel_surface_probe";
                    }
                } else {
                    ts->in_sys = false;
                    const char *name = sys_name(ts->nr);
                    bool blocked = (rv.ret < 0 && (-rv.ret == EPERM || -rv.ret == EACCES || -rv.ret == ENOENT));
                    if (name && (ts->alert_kind != NULL || (blocked && ts->nr != SYS_openat))) {
                        events++;
                        if (ts->alert_kind) alerts++;
                        if (rv.ret < 0) denied++;
                        fprintf(logf, "{\"pid\":%d,\"syscall\":\"%s\",\"target\":", (int)pid, name);
                        write_json_str(logf, ts->detail);
                        fprintf(logf, ",\"ret\":%ld,\"errno\":\"%s\"",
                                rv.ret, rv.ret < 0 ? strerror((int)(-rv.ret)) : "OK");
                        if (ts->alert_kind)
                            fprintf(logf, ",\"alert\":\"%s\"", ts->alert_kind);
                        fprintf(logf, "}\n");
                        fflush(logf);
                    }
                }
            }
            ptrace(PTRACE_SYSCALL, pid, NULL, NULL);
        } else if (sig == SIGTRAP && (st >> 16) != 0) {
            ptrace(PTRACE_SYSCALL, pid, NULL, NULL);
        } else {
            int deliver = (sig == SIGSTOP || sig == SIGTRAP) ? 0 : sig;
            ptrace(PTRACE_SYSCALL, pid, NULL, (void *)(uintptr_t)deliver);
        }
    }

    if (out_path)
        fclose(logf);
    fprintf(stderr, "nstrace summary: %lu notable events, %lu alerts, %lu blocked\n",
            events, alerts, denied);
    return root_exit;
}
