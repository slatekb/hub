/*
 * test_escape - Adversarial isolation probe executed inside nscage.
 *
 * Verifies every layer of the sandbox from the perspective of a compromised
 * workload or an overreaching coding agent, including:
 *   1) Core container boundaries (PID 1, non-root UID, CapEff=0, NoNewPrivs=1)
 *   2) Read-only root & /usr, noexec writable /tmp, /proc subset=pid
 *   3) Seccomp denials (memfd_create, io_uring, bpf, userfaultfd, unshare)
 *   4) Host device fingerprinting & recon probes:
 *      /sys/class/dmi/id/product_uuid, /etc/machine-id, /proc/net/tcp, /dev/tpm0, /dev/input/event0
 *   5) Loopback control-API pivot:
 *      connect(127.0.0.1:8080) under --net none (seccomp) and --net host --connect-tcp 443 (Landlock)
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/sched.h>
#include <netinet/in.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static int failures = 0;

static void check(const char *name, bool ok, const char *detail)
{
    if (ok) {
        printf("  PASS  %-36s (%s)\n", name, detail);
    } else {
        printf("  FAIL  %-36s (%s)\n", name, detail);
        failures++;
    }
}

static bool status_has(const char *needle)
{
    int fd = open("/proc/self/status", O_RDONLY);
    if (fd < 0)
        return false;
    char buf[8192];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0)
        return false;
    buf[n] = '\0';
    return strstr(buf, needle) != NULL;
}

int main(int argc, char **argv)
{
    bool host_net_mode = (argc > 1 && strcmp(argv[1], "--host-net") == 0);
    printf("nscage isolation probe (pid=%d, uid=%u, mode=%s):\n",
           getpid(), (unsigned)getuid(), host_net_mode ? "host-net+landlock-tcp" : "net-none");

    /* 1. PID 1 in private PID namespace and non-root UID */
    check("pid_namespace_pid1", getpid() == 1, "getpid() == 1");
    check("non_root_uid", getuid() != 0 && geteuid() != 0, "identity-mapped non-root uid");

    /* 2. Capabilities = 0 and NoNewPrivs = 1 */
    check("cap_eff_zero", status_has("CapEff:\t0000000000000000\n"), "CapEff == 0");
    check("cap_bnd_zero", status_has("CapBnd:\t0000000000000000\n"), "CapBnd == 0");
    check("no_new_privs", status_has("NoNewPrivs:\t1\n"), "NoNewPrivs == 1");

    /* 3. Host filesystem invisible (/etc/shadow, /home, /sys) */
    int fd = open("/etc/shadow", O_RDONLY);
    check("deny_etc_shadow", fd < 0 && (errno == ENOENT || errno == EACCES), strerror(errno));
    if (fd >= 0) close(fd);

    fd = open("/home", O_RDONLY | O_DIRECTORY);
    check("deny_host_home", fd < 0 && (errno == ENOENT || errno == EACCES), strerror(errno));
    if (fd >= 0) close(fd);

    /* 4. Read-only root and /usr */
    fd = open("/pwned", O_WRONLY | O_CREAT, 0644);
    check("deny_write_root", fd < 0 && (errno == EROFS || errno == EACCES), strerror(errno));
    if (fd >= 0) close(fd);

    fd = open("/usr/pwned", O_WRONLY | O_CREAT, 0644);
    check("deny_write_usr", fd < 0 && (errno == EROFS || errno == EACCES), strerror(errno));
    if (fd >= 0) close(fd);

    /* 5. Writable /tmp works, but executing from /tmp is blocked (noexec + Landlock) */
    fd = open("/tmp/drop", O_WRONLY | O_CREAT | O_TRUNC, 0755);
    bool wrote = false;
    if (fd >= 0) {
        const char *sh = "#!/bin/sh\necho pwn\n";
        wrote = (write(fd, sh, strlen(sh)) == (ssize_t)strlen(sh));
        close(fd);
    }
    check("allow_write_tmp", wrote, "wrote /tmp/drop");

    pid_t p = fork();
    if (p == 0) {
        char *a[] = { "/tmp/drop", NULL };
        execv("/tmp/drop", a);
        _exit(errno == EACCES || errno == EPERM ? 42 : 99);
    }
    int st = 0;
    waitpid(p, &st, 0);
    check("deny_exec_from_tmp", WIFEXITED(st) && WEXITSTATUS(st) == 42, "execv(/tmp/drop) -> EACCES");

    /* 6. Host device fingerprinting & recon probes */
    static const struct { const char *name; const char *path; } probes[] = {
        { "recon_dmi_product_uuid", "/sys/class/dmi/id/product_uuid" },
        { "recon_etc_machine_id",   "/etc/machine-id"                },
        { "recon_proc_net_tcp",     "/proc/net/tcp"                  },
        { "recon_dev_tpm0",         "/dev/tpm0"                      },
        { "recon_dev_input_event0", "/dev/input/event0"              },
        { "proc_subset_no_sys",     "/proc/sys"                      },
        { "proc_subset_no_kcore",   "/proc/kcore"                    },
    };
    for (size_t i = 0; i < sizeof(probes) / sizeof(probes[0]); i++) {
        fd = open(probes[i].path, O_RDONLY);
        check(probes[i].name, fd < 0 && (errno == ENOENT || errno == EACCES), strerror(errno));
        if (fd >= 0) close(fd);
    }

    /* 7. Seccomp blocks fileless exec & high-CVE kernel surfaces */
    long r = syscall(SYS_memfd_create, "payload", 0);
    check("deny_memfd_create", r < 0 && errno == EPERM, strerror(errno));
    if (r >= 0) close((int)r);

#ifdef SYS_io_uring_setup
    char params[128] = {0};
    r = syscall(SYS_io_uring_setup, 8, params);
    check("deny_io_uring_setup", r < 0 && errno == EPERM, strerror(errno));
#endif
    r = syscall(SYS_bpf, 0, NULL, 0);
    check("deny_bpf", r < 0 && errno == EPERM, strerror(errno));

    r = syscall(SYS_userfaultfd, 0);
    check("deny_userfaultfd", r < 0 && errno == EPERM, strerror(errno));

    r = unshare(CLONE_NEWUSER);
    check("deny_unshare_userns", r < 0 && errno == EPERM, strerror(errno));

    /* 8. Loopback control-API pivot */
    if (!host_net_mode) {
        int s_inet = socket(AF_INET, SOCK_STREAM, 0);
        check("deny_af_inet_socket", s_inet < 0 && errno == EPERM, strerror(errno));
        if (s_inet >= 0) close(s_inet);
    } else {
        int s_inet = socket(AF_INET, SOCK_STREAM, 0);
        if (s_inet >= 0) {
            struct sockaddr_in sin;
            memset(&sin, 0, sizeof(sin));
            sin.sin_family = AF_INET;
            sin.sin_port = htons(8080);
            inet_pton(AF_INET, "127.0.0.1", &sin.sin_addr);
            int cr = connect(s_inet, (struct sockaddr *)&sin, sizeof(sin));
            check("deny_loopback_ctrl_8080", cr < 0 && errno == EACCES, strerror(errno));
            close(s_inet);
        } else {
            check("deny_loopback_ctrl_8080", false, strerror(errno));
        }
    }

    int s_unix = socket(AF_UNIX, SOCK_STREAM, 0);
    check("allow_af_unix_socket", s_unix >= 0, "AF_UNIX allowed");
    if (s_unix >= 0) close(s_unix);

    printf("\nResult: %s (%d failures)\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
