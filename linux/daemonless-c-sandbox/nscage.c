/*
 * nscage - Minimal daemonless Linux sandbox runtime in C11.
 *
 * Isolates a single program using modern Linux kernel primitives directly:
 *   - clone3(CLONE_NEWUSER|NEWNS|NEWPID|NEWIPC|NEWUTS|PIDFD[|NEWNET|INTO_CGROUP])
 *   - Identity UID/GID map (U U 1) -- never fake root (UID 0) inside
 *   - Modern mount API: open_tree(OPEN_TREE_CLONE|AT_RECURSIVE) +
 *     mount_setattr(AT_RECURSIVE) + move_mount() + pivot_root(".", ".")
 *   - procfs with subset=pid,hidepid=invisible
 *   - Capability drop + PR_SET_NO_NEW_PRIVS
 *   - Landlock LSM (FS + TCP ports + abstract Unix / signal scopes, ABI 4..8)
 *   - seccomp-bpf baseline + argument filters (clone flags, TIOCSTI, AF_UNIX)
 *   - Delegated cgroup v2 limits (memory.max, pids.max, cpu.max, cgroup.kill)
 *
 * Zero external dependencies. Compiles cleanly with:
 *   gcc -O2 -std=gnu11 -Wall -Wextra -Werror -o nscage nscage.c
 *
 * License: MIT
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/audit.h>
#include <linux/capability.h>
#include <linux/close_range.h>
#include <linux/filter.h>
#include <linux/landlock.h>
#include <linux/mount.h>
#include <linux/sched.h>
#include <linux/seccomp.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__x86_64__)
#define NSCAGE_AUDIT_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define NSCAGE_AUDIT_ARCH AUDIT_ARCH_AARCH64
#else
#error "nscage supports x86_64 and aarch64 Linux"
#endif

#ifndef CLONE_NEWTIME
#define CLONE_NEWTIME 0x00000080
#endif
#ifndef LANDLOCK_ACCESS_FS_TRUNCATE
#define LANDLOCK_ACCESS_FS_TRUNCATE (1ULL << 14)
#endif
#ifndef LANDLOCK_ACCESS_FS_IOCTL_DEV
#define LANDLOCK_ACCESS_FS_IOCTL_DEV (1ULL << 15)
#endif
#ifndef LANDLOCK_ACCESS_NET_BIND_TCP
#define LANDLOCK_ACCESS_NET_BIND_TCP (1ULL << 0)
#endif
#ifndef LANDLOCK_ACCESS_NET_CONNECT_TCP
#define LANDLOCK_ACCESS_NET_CONNECT_TCP (1ULL << 1)
#endif
#ifndef LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET
#define LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET (1ULL << 0)
#endif
#ifndef LANDLOCK_SCOPE_SIGNAL
#define LANDLOCK_SCOPE_SIGNAL (1ULL << 1)
#endif
#ifndef LANDLOCK_RESTRICT_SELF_TSYNC
#define LANDLOCK_RESTRICT_SELF_TSYNC (1U << 1)
#endif
#ifndef TIOCSETD
#define TIOCSETD 0x5423
#endif
#ifndef TIOCSTI
#define TIOCSTI 0x5412
#endif
#ifndef TIOCLINUX
#define TIOCLINUX 0x541C
#endif

#define MAX_BINDS   32
#define MAX_TMPFS   16
#define MAX_EXES    32
#define MAX_PORTS   32
#define MAX_ENVS    64

struct bind_spec {
    char src[PATH_MAX];
    char dst[PATH_MAX];
    bool rw;
    bool is_file;
};

struct tmpfs_spec {
    char dst[PATH_MAX];
    char size[32];
};

struct config {
    struct bind_spec  binds[MAX_BINDS];
    size_t            n_binds;
    struct tmpfs_spec tmpfs[MAX_TMPFS];
    size_t            n_tmpfs;
    char              exes[MAX_EXES][PATH_MAX];
    size_t            n_exes;
    uint16_t          bind_tcp[MAX_PORTS];
    size_t            n_bind_tcp;
    uint16_t          connect_tcp[MAX_PORTS];
    size_t            n_connect_tcp;
    char             *envs[MAX_ENVS];
    size_t            n_envs;

    bool              net_host;
    bool              no_cgroup;
    char              mem_max[32];
    char              pids_max[32];
    char              cpu_max[32];
    char              hostname[64];
    char              cwd[PATH_MAX];

    int               prog_argc;
    char            **prog_argv;
    char              prog_real[PATH_MAX];
};

/* ---------- raw syscall wrappers ---------- */

static long sys_clone3(struct clone_args *cl_args, size_t size)
{
    return syscall(SYS_clone3, cl_args, size);
}

static int sys_pidfd_send_signal(int pidfd, int sig, siginfo_t *info, unsigned int flags)
{
    return (int)syscall(SYS_pidfd_send_signal, pidfd, sig, info, flags);
}

static int sys_open_tree(int dfd, const char *filename, unsigned int flags)
{
    return (int)syscall(SYS_open_tree, dfd, filename, flags);
}

static int sys_mount_setattr(int dfd, const char *path, unsigned int flags,
                             struct mount_attr *uattr, size_t usize)
{
    return (int)syscall(SYS_mount_setattr, dfd, path, flags, uattr, usize);
}

static int sys_move_mount(int from_dfd, const char *from_pathname,
                          int to_dfd, const char *to_pathname, unsigned int flags)
{
    return (int)syscall(SYS_move_mount, from_dfd, from_pathname, to_dfd, to_pathname, flags);
}

static int sys_pivot_root(const char *new_root, const char *put_old)
{
    return (int)syscall(SYS_pivot_root, new_root, put_old);
}

static int sys_landlock_create_ruleset(const struct landlock_ruleset_attr *attr,
                                       size_t size, uint32_t flags)
{
    return (int)syscall(SYS_landlock_create_ruleset, attr, size, flags);
}

static int sys_landlock_add_rule(int ruleset_fd, enum landlock_rule_type rule_type,
                                 const void *rule_attr, uint32_t flags)
{
    return (int)syscall(SYS_landlock_add_rule, ruleset_fd, rule_type, rule_attr, flags);
}

static int sys_landlock_restrict_self(int ruleset_fd, uint32_t flags)
{
    return (int)syscall(SYS_landlock_restrict_self, ruleset_fd, flags);
}

static int sys_seccomp(unsigned int op, unsigned int flags, void *args)
{
    return (int)syscall(SYS_seccomp, op, flags, args);
}

static int sys_capset(struct __user_cap_header_struct *hdr,
                      const struct __user_cap_data_struct *data)
{
    return (int)syscall(SYS_capset, hdr, data);
}

/* ---------- small I/O and path helpers ---------- */

static int write_file_str(const char *path, const char *data)
{
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    if (fd < 0)
        return -1;
    size_t len = strlen(data);
    ssize_t n = write(fd, data, len);
    int saved = errno;
    close(fd);
    errno = saved;
    return (n == (ssize_t)len) ? 0 : -1;
}

static int create_file_str(const char *path, const char *data, mode_t mode)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
    if (fd < 0)
        return -1;
    size_t len = strlen(data);
    ssize_t n = write(fd, data, len);
    int saved = errno;
    close(fd);
    errno = saved;
    return (n == (ssize_t)len) ? 0 : -1;
}

static int read_file_str(const char *path, char *buf, size_t sz)
{
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return -1;
    ssize_t n = read(fd, buf, sz - 1);
    int saved = errno;
    close(fd);
    if (n < 0) {
        errno = saved;
        return -1;
    }
    buf[n] = '\0';
    return (int)n;
}

static int mkdir_p(const char *path, mode_t mode)
{
    char tmp[PATH_MAX];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, mode) < 0 && errno != EEXIST)
                return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, mode) < 0 && errno != EEXIST)
        return -1;
    return 0;
}

static void child_die(int err_fd, const char *step, int err)
{
    char msg[256];
    int n = snprintf(msg, sizeof(msg), "%s: %s (errno=%d)", step, strerror(err), err);
    if (n > 0 && err_fd >= 0) {
        ssize_t ignored = write(err_fd, msg, (size_t)n);
        (void)ignored;
    }
    _exit(125);
}

/* ---------- cgroup v2 without root ---------- */

struct cg_handle {
    bool active;
    int  dir_fd;
    char leaf_path[PATH_MAX + 64];
};

static bool parse_cpu_max(const char *spec, char *out, size_t out_sz)
{
    /* Accepts e.g. "200%" -> "200000 100000" */
    char *end = NULL;
    long pct = strtol(spec, &end, 10);
    if (pct <= 0 || (*end != '%' && *end != '\0'))
        return false;
    snprintf(out, out_sz, "%ld 100000\n", pct * 1000L);
    return true;
}

static int setup_cgroup(const struct config *cfg, struct cg_handle *cg)
{
    memset(cg, 0, sizeof(*cg));
    cg->dir_fd = -1;
    if (cfg->no_cgroup)
        return 0;
    if (!cfg->mem_max[0] && !cfg->pids_max[0] && !cfg->cpu_max[0])
        return 0;

    char self_cg[PATH_MAX];
    if (read_file_str("/proc/self/cgroup", self_cg, sizeof(self_cg)) < 0)
        return -1;
    char *nl = strchr(self_cg, '\n');
    if (nl)
        *nl = '\0';
    if (strncmp(self_cg, "0::", 3) != 0) {
        fprintf(stderr, "nscage: cgroup v2 unified hierarchy not found\n");
        return -1;
    }

    char base[PATH_MAX];
    int n = snprintf(base, sizeof(base), "/sys/fs/cgroup%s", self_cg + 3);
    if (n < 0 || (size_t)n >= sizeof(base))
        return -1;

    /* If already inside a DelegateSubgroup=supervisor leaf, step up to the delegated root. */
    size_t blen = strlen(base);
    bool in_sup = (blen > 11 && strcmp(base + blen - 11, "/supervisor") == 0);
    if (in_sup)
        base[blen - 11] = '\0';

    struct stat st;
    if (stat(base, &st) < 0 || st.st_uid != geteuid()) {
        fprintf(stderr,
                "nscage: cgroup %s is not delegated to uid %u (use --no-cgroup or systemd-run --user --scope -p Delegate=yes)\n",
                base, (unsigned)geteuid());
        return -1;
    }

    /*
     * cgroup v2 "no internal processes" rule: move this supervisor process into
     * a sibling leaf before enabling subtree_control on the parent.
     */
    if (!in_sup) {
        char sup[PATH_MAX + 32];
        snprintf(sup, sizeof(sup), "%s/supervisor", base);
        if (mkdir(sup, 0755) < 0 && errno != EEXIST) {
            perror("nscage: mkdir supervisor cgroup");
            return -1;
        }
        char sup_procs[PATH_MAX + 64];
        snprintf(sup_procs, sizeof(sup_procs), "%s/cgroup.procs", sup);
        char pidbuf[32];
        snprintf(pidbuf, sizeof(pidbuf), "%d\n", getpid());
        if (write_file_str(sup_procs, pidbuf) < 0) {
            perror("nscage: move self into supervisor cgroup");
            return -1;
        }
    }

    char subctl[PATH_MAX + 32];
    snprintf(subctl, sizeof(subctl), "%s/cgroup.subtree_control", base);
    char want[64] = "";
    if (cfg->mem_max[0])
        strcat(want, "+memory ");
    if (cfg->pids_max[0])
        strcat(want, "+pids ");
    if (cfg->cpu_max[0])
        strcat(want, "+cpu ");
    if (write_file_str(subctl, want) < 0) {
        fprintf(stderr,
                "nscage: enable controllers (%s) in %s: %s\n"
                "        (if other processes share this cgroup, run under: systemd-run --user --scope -p Delegate=yes ...)\n",
                want, subctl, strerror(errno));
        return -1;
    }

    snprintf(cg->leaf_path, sizeof(cg->leaf_path), "%s/payload-%d", base, getpid());
    if (mkdir(cg->leaf_path, 0755) < 0) {
        perror("nscage: mkdir payload cgroup");
        return -1;
    }

    char fpath[PATH_MAX + 128];
    if (cfg->mem_max[0]) {
        snprintf(fpath, sizeof(fpath), "%s/memory.max", cg->leaf_path);
        if (write_file_str(fpath, cfg->mem_max) < 0) {
            perror("nscage: memory.max");
            rmdir(cg->leaf_path);
            return -1;
        }
        snprintf(fpath, sizeof(fpath), "%s/memory.swap.max", cg->leaf_path);
        (void)write_file_str(fpath, "0\n");
        snprintf(fpath, sizeof(fpath), "%s/memory.oom.group", cg->leaf_path);
        (void)write_file_str(fpath, "1\n");
    }
    if (cfg->pids_max[0]) {
        snprintf(fpath, sizeof(fpath), "%s/pids.max", cg->leaf_path);
        if (write_file_str(fpath, cfg->pids_max) < 0) {
            perror("nscage: pids.max");
            rmdir(cg->leaf_path);
            return -1;
        }
    }
    if (cfg->cpu_max[0]) {
        char val[64];
        if (!parse_cpu_max(cfg->cpu_max, val, sizeof(val))) {
            fprintf(stderr, "nscage: invalid --cpu '%s' (expected e.g. 200%%)\n", cfg->cpu_max);
            rmdir(cg->leaf_path);
            return -1;
        }
        snprintf(fpath, sizeof(fpath), "%s/cpu.max", cg->leaf_path);
        if (write_file_str(fpath, val) < 0) {
            perror("nscage: cpu.max");
            rmdir(cg->leaf_path);
            return -1;
        }
    }

    cg->dir_fd = open(cg->leaf_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (cg->dir_fd < 0) {
        perror("nscage: open payload cgroup fd");
        rmdir(cg->leaf_path);
        return -1;
    }
    cg->active = true;
    return 0;
}

static void cleanup_cgroup(struct cg_handle *cg)
{
    if (!cg->active)
        return;
    char kpath[PATH_MAX + 96];
    snprintf(kpath, sizeof(kpath), "%s/cgroup.kill", cg->leaf_path);
    (void)write_file_str(kpath, "1\n");
    if (cg->dir_fd >= 0) {
        close(cg->dir_fd);
        cg->dir_fd = -1;
    }
    for (int i = 0; i < 20; i++) {
        if (rmdir(cg->leaf_path) == 0 || errno == ENOENT)
            break;
        usleep(5000);
    }
    cg->active = false;
}

/* ---------- modern mount API helpers (child) ---------- */

static int bind_modern(const char *src, const char *dst, bool rw, bool noexec, bool is_file)
{
    if (is_file) {
        char parent[PATH_MAX];
        snprintf(parent, sizeof(parent), "%s", dst);
        char *slash = strrchr(parent, '/');
        if (slash && slash != parent) {
            *slash = '\0';
            if (mkdir_p(parent, 0755) < 0)
                return -1;
        }
        int fd = open(dst, O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0 && errno != EEXIST)
            return -1;
        if (fd >= 0)
            close(fd);
    } else {
        if (mkdir_p(dst, 0755) < 0)
            return -1;
    }

    int tfd = sys_open_tree(AT_FDCWD, src,
                            OPEN_TREE_CLONE | AT_RECURSIVE | OPEN_TREE_CLOEXEC);
    if (tfd < 0)
        return -1;

    struct mount_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.attr_set = MOUNT_ATTR_NOSUID | MOUNT_ATTR_NODEV;
    if (!rw)
        attr.attr_set |= MOUNT_ATTR_RDONLY;
    if (noexec)
        attr.attr_set |= MOUNT_ATTR_NOEXEC;

    /*
     * Set attributes recursively on the detached mount tree *before* attaching
     * it. This avoids both classic mount(MS_BIND)+MS_REMOUNT pitfalls:
     *   1) submounts under src silently staying read-write
     *   2) EPERM from attempting to clear locked flags inherited from host
     */
    if (sys_mount_setattr(tfd, "", AT_EMPTY_PATH | AT_RECURSIVE,
                          &attr, sizeof(attr)) < 0) {
        int saved = errno;
        close(tfd);
        errno = saved;
        return -1;
    }

    if (sys_move_mount(tfd, "", AT_FDCWD, dst, MOVE_MOUNT_F_EMPTY_PATH) < 0) {
        int saved = errno;
        close(tfd);
        errno = saved;
        return -1;
    }
    close(tfd);
    return 0;
}

static int verify_mountinfo_private(void)
{
    int fd = open("/proc/self/mountinfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return -1;
    char buf[16384];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0)
        return -1;
    buf[n] = '\0';
    if (strstr(buf, " shared:") || strstr(buf, " master:")) {
        errno = EPERM;
        return -1;
    }
    return 0;
}

static void setup_rootfs(const struct config *cfg, uid_t uid, gid_t gid, int err_fd)
{
    /* Cut propagation from host mounts before touching anything. */
    if (mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL) < 0)
        child_die(err_fd, "mount(MS_PRIVATE)", errno);

    if (unshare(CLONE_NEWCGROUP) < 0)
        child_die(err_fd, "unshare(CLONE_NEWCGROUP)", errno);

    if (sethostname(cfg->hostname, strlen(cfg->hostname)) < 0)
        child_die(err_fd, "sethostname", errno);

    /* Synthesize a clean 4 MiB tmpfs as the new root on top of /tmp (private here). */
    const char *newroot = "/tmp";
    if (mount("tmpfs", newroot, "tmpfs", MS_NOSUID | MS_NODEV,
              "mode=0755,size=4m,nr_inodes=4096") < 0)
        child_die(err_fd, "mount(newroot tmpfs)", errno);

    char dst[PATH_MAX];
    snprintf(dst, sizeof(dst), "%s/usr", newroot);
    if (bind_modern("/usr", dst, false, false, false) < 0)
        child_die(err_fd, "bind(/usr)", errno);

    /* Merged-usr symlinks */
    static const struct { const char *link; const char *target; } syms[] = {
        { "/tmp/bin",   "usr/bin"   },
        { "/tmp/sbin",  "usr/sbin"  },
        { "/tmp/lib",   "usr/lib"   },
        { "/tmp/lib64", "usr/lib64" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
        if (symlink(syms[i].target, syms[i].link) < 0)
            child_die(err_fd, "symlink(merged-usr)", errno);
    }

    /* Minimal /etc */
    if (mkdir("/tmp/etc", 0755) < 0)
        child_die(err_fd, "mkdir(/etc)", errno);
    char passwd[128], group[128];
    snprintf(passwd, sizeof(passwd), "user:x:%u:%u:sandbox:/:/usr/sbin/nologin\n",
             (unsigned)uid, (unsigned)gid);
    snprintf(group, sizeof(group), "user:x:%u:\n", (unsigned)gid);
    if (create_file_str("/tmp/etc/passwd", passwd, 0644) < 0 ||
        create_file_str("/tmp/etc/group", group, 0644) < 0 ||
        create_file_str("/tmp/etc/nsswitch.conf", "passwd: files\ngroup: files\nhosts: files dns\n", 0644) < 0)
        child_die(err_fd, "write(/etc/*)", errno);
    if (cfg->net_host && access("/etc/resolv.conf", R_OK) == 0)
        (void)bind_modern("/etc/resolv.conf", "/tmp/etc/resolv.conf", false, true, true);
    if (access("/etc/ssl/certs", R_OK) == 0)
        (void)bind_modern("/etc/ssl/certs", "/tmp/etc/ssl/certs", false, true, false);

    /* Minimal /dev: only null, zero, full, random, urandom + stdio symlinks. No tty/ptmx. */
    if (mkdir("/tmp/dev", 0755) < 0)
        child_die(err_fd, "mkdir(/dev)", errno);
    if (mount("tmpfs", "/tmp/dev", "tmpfs", MS_NOSUID | MS_NOEXEC, "mode=0755,size=64k") < 0)
        child_die(err_fd, "mount(/dev tmpfs)", errno);
    static const char *devs[] = { "null", "zero", "full", "random", "urandom" };
    for (size_t i = 0; i < sizeof(devs) / sizeof(devs[0]); i++) {
        char sdev[64], ddev[64];
        snprintf(sdev, sizeof(sdev), "/dev/%s", devs[i]);
        snprintf(ddev, sizeof(ddev), "/tmp/dev/%s", devs[i]);
        if (bind_modern(sdev, ddev, true, true, true) < 0)
            child_die(err_fd, "bind(/dev/*)", errno);
    }
    if (symlink("/proc/self/fd", "/tmp/dev/fd") < 0 ||
        symlink("/proc/self/fd/0", "/tmp/dev/stdin") < 0 ||
        symlink("/proc/self/fd/1", "/tmp/dev/stdout") < 0 ||
        symlink("/proc/self/fd/2", "/tmp/dev/stderr") < 0)
        child_die(err_fd, "symlink(/dev/std*)", errno);

    /* User-declared bind mounts */
    for (size_t i = 0; i < cfg->n_binds; i++) {
        const struct bind_spec *b = &cfg->binds[i];
        int n = snprintf(dst, sizeof(dst), "%s%s", newroot, b->dst);
        if (n < 0 || (size_t)n >= sizeof(dst))
            child_die(err_fd, "bind dst path", ENAMETOOLONG);
        /* Writable binds are always noexec; ro binds allow exec only if Landlock grants it. */
        if (bind_modern(b->src, dst, b->rw, b->rw, b->is_file) < 0)
            child_die(err_fd, b->dst, errno);
    }

    /* User-declared tmpfs mounts (always nosuid, nodev, noexec) */
    for (size_t i = 0; i < cfg->n_tmpfs; i++) {
        const struct tmpfs_spec *t = &cfg->tmpfs[i];
        int n = snprintf(dst, sizeof(dst), "%s%s", newroot, t->dst);
        if (n < 0 || (size_t)n >= sizeof(dst))
            child_die(err_fd, "tmpfs dst path", ENAMETOOLONG);
        if (mkdir_p(dst, 0755) < 0)
            child_die(err_fd, "mkdir(tmpfs)", errno);
        char opts[96];
        snprintf(opts, sizeof(opts), "mode=1777,size=%s", t->size);
        if (mount("tmpfs", dst, "tmpfs", MS_NOSUID | MS_NODEV | MS_NOEXEC, opts) < 0)
            child_die(err_fd, "mount(tmpfs)", errno);
    }

    /* Fresh procfs with subset=pid,hidepid=invisible: no /proc/sys, kcore, sysrq-trigger. */
    if (mkdir("/tmp/proc", 0555) < 0)
        child_die(err_fd, "mkdir(/proc)", errno);
    if (mount("proc", "/tmp/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC,
              "subset=pid,hidepid=invisible") < 0) {
        /* Fallback for kernels without subset=pid */
        if (mount("proc", "/tmp/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC, NULL) < 0)
            child_die(err_fd, "mount(/proc)", errno);
    }

    /* pivot_root(".", ".") + detach old root: zero temporary put_old directory needed. */
    if (chdir(newroot) < 0)
        child_die(err_fd, "chdir(newroot)", errno);
    if (sys_pivot_root(".", ".") < 0)
        child_die(err_fd, "pivot_root", errno);
    if (umount2(".", MNT_DETACH) < 0)
        child_die(err_fd, "umount2(oldroot)", errno);
    if (chdir("/") < 0)
        child_die(err_fd, "chdir(/)", errno);

    /* Lock "/" itself read-only (non-recursive so declared rw/tmpfs submounts stay rw). */
    struct mount_attr ro_root;
    memset(&ro_root, 0, sizeof(ro_root));
    ro_root.attr_set = MOUNT_ATTR_RDONLY | MOUNT_ATTR_NOSUID | MOUNT_ATTR_NODEV;
    if (sys_mount_setattr(AT_FDCWD, "/", 0, &ro_root, sizeof(ro_root)) < 0)
        child_die(err_fd, "mount_setattr(/ ro)", errno);

    if (verify_mountinfo_private() < 0)
        child_die(err_fd, "verify_mountinfo_private", errno);
}

/* ---------- capabilities, Landlock, seccomp ---------- */

static void drop_all_caps(int err_fd)
{
    if (prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) < 0 && errno != EINVAL)
        child_die(err_fd, "PR_CAP_AMBIENT_CLEAR_ALL", errno);

    for (int cap = 0; cap <= 63; cap++) {
        if (prctl(PR_CAPBSET_DROP, cap, 0, 0, 0) < 0 && errno != EINVAL)
            child_die(err_fd, "PR_CAPBSET_DROP", errno);
    }

    struct __user_cap_header_struct hdr = {
        .version = _LINUX_CAPABILITY_VERSION_3,
        .pid = 0,
    };
    struct __user_cap_data_struct data[2];
    memset(data, 0, sizeof(data));
    if (sys_capset(&hdr, data) < 0)
        child_die(err_fd, "capset(0)", errno);
}

static uint64_t landlock_fs_mask_for_abi(int abi)
{
    uint64_t m =
        LANDLOCK_ACCESS_FS_EXECUTE |
        LANDLOCK_ACCESS_FS_WRITE_FILE |
        LANDLOCK_ACCESS_FS_READ_FILE |
        LANDLOCK_ACCESS_FS_READ_DIR |
        LANDLOCK_ACCESS_FS_REMOVE_DIR |
        LANDLOCK_ACCESS_FS_REMOVE_FILE |
        LANDLOCK_ACCESS_FS_MAKE_CHAR |
        LANDLOCK_ACCESS_FS_MAKE_DIR |
        LANDLOCK_ACCESS_FS_MAKE_REG |
        LANDLOCK_ACCESS_FS_MAKE_SOCK |
        LANDLOCK_ACCESS_FS_MAKE_FIFO |
        LANDLOCK_ACCESS_FS_MAKE_BLOCK |
        LANDLOCK_ACCESS_FS_MAKE_SYM;
    if (abi >= 2)
        m |= LANDLOCK_ACCESS_FS_REFER;
    if (abi >= 3)
        m |= LANDLOCK_ACCESS_FS_TRUNCATE;
    if (abi >= 5)
        m |= LANDLOCK_ACCESS_FS_IOCTL_DEV;
    return m;
}

static void landlock_allow_path(int rs_fd, const char *path, uint64_t rights,
                                uint64_t handled_fs, int err_fd)
{
    int fd = open(path, O_PATH | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT)
            return;
        child_die(err_fd, path, errno);
    }
    struct stat st;
    if (fstat(fd, &st) < 0) {
        int saved = errno;
        close(fd);
        child_die(err_fd, "fstat(landlock)", saved);
    }

    uint64_t allowed = rights & handled_fs;
    if (!S_ISDIR(st.st_mode)) {
        /* Directory-only rights cause EINVAL on non-directory file descriptors. */
        allowed &= (LANDLOCK_ACCESS_FS_EXECUTE |
                    LANDLOCK_ACCESS_FS_WRITE_FILE |
                    LANDLOCK_ACCESS_FS_READ_FILE |
                    LANDLOCK_ACCESS_FS_TRUNCATE |
                    LANDLOCK_ACCESS_FS_IOCTL_DEV);
    }
    if (allowed != 0) {
        struct landlock_path_beneath_attr rule = {
            .allowed_access = allowed,
            .parent_fd = fd,
        };
        if (sys_landlock_add_rule(rs_fd, LANDLOCK_RULE_PATH_BENEATH, &rule, 0) < 0) {
            int saved = errno;
            close(fd);
            child_die(err_fd, path, saved);
        }
    }
    close(fd);
}

static void apply_landlock(const struct config *cfg, int abi, int err_fd)
{
    uint64_t handled_fs = landlock_fs_mask_for_abi(abi);
    uint64_t handled_net = (abi >= 4)
        ? (LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP)
        : 0;
    uint64_t scoped = (abi >= 6)
        ? (LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL)
        : 0;

    struct landlock_ruleset_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.handled_access_fs = handled_fs;
    attr.handled_access_net = handled_net;
    attr.scoped = scoped;

    size_t attr_sz = sizeof(attr);
    if (abi < 4)
        attr_sz = offsetof(struct landlock_ruleset_attr, handled_access_net);
    else if (abi < 6)
        attr_sz = offsetof(struct landlock_ruleset_attr, scoped);

    int rs_fd = sys_landlock_create_ruleset(&attr, attr_sz, 0);
    if (rs_fd < 0)
        child_die(err_fd, "landlock_create_ruleset", errno);

    const uint64_t RO_RIGHTS =
        LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR;
    const uint64_t RW_RIGHTS =
        RO_RIGHTS |
        LANDLOCK_ACCESS_FS_WRITE_FILE |
        LANDLOCK_ACCESS_FS_TRUNCATE |
        LANDLOCK_ACCESS_FS_MAKE_REG |
        LANDLOCK_ACCESS_FS_MAKE_DIR |
        LANDLOCK_ACCESS_FS_MAKE_SYM |
        LANDLOCK_ACCESS_FS_MAKE_SOCK |
        LANDLOCK_ACCESS_FS_MAKE_FIFO |
        LANDLOCK_ACCESS_FS_REMOVE_FILE |
        LANDLOCK_ACCESS_FS_REMOVE_DIR |
        LANDLOCK_ACCESS_FS_REFER;
    const uint64_t EXEC_RIGHTS = RO_RIGHTS | LANDLOCK_ACCESS_FS_EXECUTE;

    /* Read-only base paths; libs/linker get EXEC for dynamic ELF loading. */
    landlock_allow_path(rs_fd, "/usr", RO_RIGHTS, handled_fs, err_fd);
    landlock_allow_path(rs_fd, "/usr/lib", EXEC_RIGHTS, handled_fs, err_fd);
    landlock_allow_path(rs_fd, "/usr/lib64", EXEC_RIGHTS, handled_fs, err_fd);
    landlock_allow_path(rs_fd, "/etc", RO_RIGHTS, handled_fs, err_fd);
    landlock_allow_path(rs_fd, "/dev", RO_RIGHTS, handled_fs, err_fd);
    static const char *rw_devs[] = {
        "/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom"
    };
    for (size_t i = 0; i < sizeof(rw_devs) / sizeof(rw_devs[0]); i++)
        landlock_allow_path(rs_fd, rw_devs[i], LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE, handled_fs, err_fd);
    landlock_allow_path(rs_fd, "/proc", RO_RIGHTS | LANDLOCK_ACCESS_FS_WRITE_FILE, handled_fs, err_fd);

    /* Explicit executables (or just the target binary itself when none specified). */
    if (cfg->n_exes > 0) {
        for (size_t i = 0; i < cfg->n_exes; i++)
            landlock_allow_path(rs_fd, cfg->exes[i], EXEC_RIGHTS, handled_fs, err_fd);
    }
    landlock_allow_path(rs_fd, cfg->prog_argv[0], EXEC_RIGHTS, handled_fs, err_fd);

    for (size_t i = 0; i < cfg->n_binds; i++) {
        uint64_t r = cfg->binds[i].rw ? RW_RIGHTS : RO_RIGHTS;
        landlock_allow_path(rs_fd, cfg->binds[i].dst, r, handled_fs, err_fd);
    }
    for (size_t i = 0; i < cfg->n_tmpfs; i++)
        landlock_allow_path(rs_fd, cfg->tmpfs[i].dst, RW_RIGHTS, handled_fs, err_fd);

    /* TCP allowlist (when abi >= 4) */
    if (abi >= 4) {
        for (size_t i = 0; i < cfg->n_bind_tcp; i++) {
            struct landlock_net_port_attr na = {
                .allowed_access = LANDLOCK_ACCESS_NET_BIND_TCP,
                .port = cfg->bind_tcp[i],
            };
            if (sys_landlock_add_rule(rs_fd, LANDLOCK_RULE_NET_PORT, &na, 0) < 0)
                child_die(err_fd, "landlock_add_rule(bind_tcp)", errno);
        }
        for (size_t i = 0; i < cfg->n_connect_tcp; i++) {
            struct landlock_net_port_attr na = {
                .allowed_access = LANDLOCK_ACCESS_NET_CONNECT_TCP,
                .port = cfg->connect_tcp[i],
            };
            if (sys_landlock_add_rule(rs_fd, LANDLOCK_RULE_NET_PORT, &na, 0) < 0)
                child_die(err_fd, "landlock_add_rule(connect_tcp)", errno);
        }
    }

    uint32_t rflags = (abi >= 8) ? LANDLOCK_RESTRICT_SELF_TSYNC : 0;
    if (sys_landlock_restrict_self(rs_fd, rflags) < 0) {
        if (rflags != 0 && errno == EINVAL) {
            if (sys_landlock_restrict_self(rs_fd, 0) < 0)
                child_die(err_fd, "landlock_restrict_self", errno);
        } else {
            child_die(err_fd, "landlock_restrict_self", errno);
        }
    }
    close(rs_fd);
}

/* ---------- seccomp-bpf baseline + argument filters ---------- */

#define BPF_MAX_INSNS 256

struct bpf_buf {
    struct sock_filter insns[BPF_MAX_INSNS];
    size_t len;
};

static void bpf_emit(struct bpf_buf *b, struct sock_filter f, int err_fd)
{
    if (b->len >= BPF_MAX_INSNS)
        child_die(err_fd, "seccomp bpf overflow", ENOBUFS);
    b->insns[b->len++] = f;
}

static void apply_seccomp(const struct config *cfg, int err_fd)
{
    static const int denied_syscalls[] = {
        /* Async / kernel-surface accelerators with recurring CVEs */
#ifdef SYS_io_uring_setup
        SYS_io_uring_setup,
#endif
#ifdef SYS_io_uring_enter
        SYS_io_uring_enter,
#endif
#ifdef SYS_io_uring_register
        SYS_io_uring_register,
#endif
        SYS_bpf,
        SYS_userfaultfd,
        SYS_perf_event_open,
        /* Cross-process inspection & fileless exec */
        SYS_ptrace,
        SYS_process_vm_readv,
        SYS_process_vm_writev,
        SYS_memfd_create,
#ifdef SYS_memfd_secret
        SYS_memfd_secret,
#endif
        /* Kernel keyrings & modules & kexec */
        SYS_keyctl,
        SYS_add_key,
        SYS_request_key,
        SYS_init_module,
        SYS_finit_module,
        SYS_delete_module,
        SYS_kexec_load,
#ifdef SYS_kexec_file_load
        SYS_kexec_file_load,
#endif
        /* Namespaces & mounts: close AppArmor unconfined userns inheritance */
        SYS_unshare,
        SYS_setns,
        SYS_clone3,
        SYS_mount,
        SYS_umount2,
        SYS_pivot_root,
#ifdef SYS_open_tree
        SYS_open_tree,
#endif
#ifdef SYS_move_mount
        SYS_move_mount,
#endif
#ifdef SYS_mount_setattr
        SYS_mount_setattr,
#endif
#ifdef SYS_fsopen
        SYS_fsopen,
#endif
#ifdef SYS_fsconfig
        SYS_fsconfig,
#endif
#ifdef SYS_fsmount
        SYS_fsmount,
#endif
#ifdef SYS_fspick
        SYS_fspick,
#endif
        /* Legacy / host-admin surface */
        SYS_chroot,
        SYS_swapon,
        SYS_swapoff,
        SYS_reboot,
        SYS_acct,
        SYS_quotactl,
        SYS_open_by_handle_at,
        SYS_name_to_handle_at,
        SYS_syslog,
        SYS_clock_settime,
        SYS_settimeofday,
        SYS_adjtimex,
    };

    struct bpf_buf b;
    memset(&b, 0, sizeof(b));

    /* 1. Verify architecture (prevents x32/compat syscall number confusion). */
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
             (uint32_t)offsetof(struct seccomp_data, arch)), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K,
             NSCAGE_AUDIT_ARCH, 1, 0), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS), err_fd);

    /* 2. Load syscall number into A. */
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
             (uint32_t)offsetof(struct seccomp_data, nr)), err_fd);

    /* 3. Unconditional deny list -> EPERM. */
    for (size_t i = 0; i < sizeof(denied_syscalls) / sizeof(denied_syscalls[0]); i++) {
        bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K,
                 (uint32_t)denied_syscalls[i], 0, 1), err_fd);
        bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K,
                 SECCOMP_RET_ERRNO | EPERM), err_fd);
    }

    /* 4. clone(flags, ...): deny any namespace creation flag. */
    const uint32_t NS_MASK =
        CLONE_NEWNS | CLONE_NEWUTS | CLONE_NEWIPC | CLONE_NEWUSER |
        CLONE_NEWPID | CLONE_NEWNET | CLONE_NEWCGROUP | CLONE_NEWTIME;
    bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone, 0, 4), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
             (uint32_t)offsetof(struct seccomp_data, args[0])), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, NS_MASK, 0, 1), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW), err_fd);

    /* 5. ioctl(fd, cmd, ...): deny TIOCSTI, TIOCLINUX, TIOCSETD (low 32 bits). */
    bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_ioctl, 0, 6), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
             (uint32_t)offsetof(struct seccomp_data, args[1])), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, TIOCSTI, 2, 0), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, TIOCLINUX, 1, 0), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, TIOCSETD, 0, 1), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM), err_fd);
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW), err_fd);

    /* 6. When --net none: allow socket() for AF_UNIX only. */
    if (!cfg->net_host) {
        bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_socket, 0, 4), err_fd);
        bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 (uint32_t)offsetof(struct seccomp_data, args[0])), err_fd);
        bpf_emit(&b, (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_UNIX, 1, 0), err_fd);
        bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM), err_fd);
        bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW), err_fd);
    }

    /* Default allow */
    bpf_emit(&b, (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW), err_fd);

    struct sock_fprog prog = {
        .len = (unsigned short)b.len,
        .filter = b.insns,
    };
    if (sys_seccomp(SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &prog) < 0)
        child_die(err_fd, "seccomp", errno);
}

/* ---------- signal forwarding (parent) ---------- */

static volatile sig_atomic_t g_fwd_sig = 0;

static void on_signal(int sig)
{
    g_fwd_sig = sig;
}

/* ---------- CLI parsing ---------- */

static void usage(void)
{
    fprintf(stderr,
            "Usage: nscage [options] -- <program> [args...]\n"
            "\n"
            "Options:\n"
            "  --ro SRC[:DST]      Bind-mount read-only (nosuid,nodev)\n"
            "  --rw SRC[:DST]      Bind-mount read-write (nosuid,nodev,noexec)\n"
            "  --tmpfs DST:SIZE    Mount private tmpfs (nosuid,nodev,noexec), e.g. /tmp:64m\n"
            "  --exe PATH          Grant Landlock EXECUTE on an additional path\n"
            "  --net none|host     Network isolation (default: none)\n"
            "  --bind-tcp PORT     Allow TCP bind on PORT via Landlock\n"
            "  --connect-tcp PORT  Allow TCP connect to PORT via Landlock\n"
            "  --mem SIZE          cgroup v2 memory.max (e.g. 64M, 1G)\n"
            "  --pids N            cgroup v2 pids.max\n"
            "  --cpu PCT           cgroup v2 cpu.max (e.g. 200%%)\n"
            "  --no-cgroup         Skip cgroup v2 leaf creation\n"
            "  --env KEY=VAL       Add environment variable (default: clean env)\n"
            "  --hostname NAME     UTS hostname (default: nscage)\n"
            "  --cwd PATH          Working directory inside sandbox (default: /)\n");
}

static bool parse_bind(struct config *cfg, const char *arg, bool rw)
{
    if (cfg->n_binds >= MAX_BINDS) {
        fprintf(stderr, "nscage: too many bind mounts (max %d)\n", MAX_BINDS);
        return false;
    }
    char raw_src[PATH_MAX], dst[PATH_MAX];
    const char *colon = strchr(arg, ':');
    if (colon) {
        size_t slen = (size_t)(colon - arg);
        if (slen == 0 || slen >= sizeof(raw_src))
            return false;
        memcpy(raw_src, arg, slen);
        raw_src[slen] = '\0';
        snprintf(dst, sizeof(dst), "%s", colon + 1);
    } else {
        snprintf(raw_src, sizeof(raw_src), "%s", arg);
        snprintf(dst, sizeof(dst), "%s", arg);
    }
    if (dst[0] != '/') {
        fprintf(stderr, "nscage: bind destination must be absolute: %s\n", dst);
        return false;
    }
    struct bind_spec *b = &cfg->binds[cfg->n_binds];
    if (!realpath(raw_src, b->src)) {
        fprintf(stderr, "nscage: realpath(%s): %s\n", raw_src, strerror(errno));
        return false;
    }
    struct stat st;
    if (stat(b->src, &st) < 0) {
        fprintf(stderr, "nscage: stat(%s): %s\n", b->src, strerror(errno));
        return false;
    }
    b->is_file = !S_ISDIR(st.st_mode);
    snprintf(b->dst, sizeof(b->dst), "%s", dst);
    b->rw = rw;
    cfg->n_binds++;
    return true;
}

static bool parse_tmpfs(struct config *cfg, const char *arg)
{
    if (cfg->n_tmpfs >= MAX_TMPFS)
        return false;
    const char *colon = strchr(arg, ':');
    if (!colon || colon == arg || !colon[1])
        return false;
    struct tmpfs_spec *t = &cfg->tmpfs[cfg->n_tmpfs];
    size_t dlen = (size_t)(colon - arg);
    if (dlen >= sizeof(t->dst) || arg[0] != '/')
        return false;
    memcpy(t->dst, arg, dlen);
    t->dst[dlen] = '\0';
    snprintf(t->size, sizeof(t->size), "%s", colon + 1);
    cfg->n_tmpfs++;
    return true;
}

static bool parse_port(const char *s, uint16_t *out)
{
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (v <= 0 || v > 65535 || *end != '\0')
        return false;
    *out = (uint16_t)v;
    return true;
}

static bool parse_args(int argc, char **argv, struct config *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->hostname, sizeof(cfg->hostname), "nscage");
    snprintf(cfg->cwd, sizeof(cfg->cwd), "/");

    int i = 1;
    while (i < argc) {
        if (strcmp(argv[i], "--") == 0) {
            i++;
            break;
        }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage();
            exit(0);
        }
        if (strcmp(argv[i], "--no-cgroup") == 0) {
            cfg->no_cgroup = true;
            i++;
            continue;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "nscage: option %s requires an argument\n", argv[i]);
            return false;
        }
        const char *opt = argv[i];
        const char *val = argv[i + 1];
        i += 2;

        if (strcmp(opt, "--ro") == 0) {
            if (!parse_bind(cfg, val, false)) return false;
        } else if (strcmp(opt, "--rw") == 0) {
            if (!parse_bind(cfg, val, true)) return false;
        } else if (strcmp(opt, "--tmpfs") == 0) {
            if (!parse_tmpfs(cfg, val)) return false;
        } else if (strcmp(opt, "--exe") == 0) {
            if (cfg->n_exes >= MAX_EXES) return false;
            snprintf(cfg->exes[cfg->n_exes++], PATH_MAX, "%s", val);
        } else if (strcmp(opt, "--net") == 0) {
            if (strcmp(val, "host") == 0) cfg->net_host = true;
            else if (strcmp(val, "none") == 0) cfg->net_host = false;
            else return false;
        } else if (strcmp(opt, "--bind-tcp") == 0) {
            if (cfg->n_bind_tcp >= MAX_PORTS || !parse_port(val, &cfg->bind_tcp[cfg->n_bind_tcp++]))
                return false;
        } else if (strcmp(opt, "--connect-tcp") == 0) {
            if (cfg->n_connect_tcp >= MAX_PORTS || !parse_port(val, &cfg->connect_tcp[cfg->n_connect_tcp++]))
                return false;
        } else if (strcmp(opt, "--mem") == 0) {
            snprintf(cfg->mem_max, sizeof(cfg->mem_max), "%s\n", val);
        } else if (strcmp(opt, "--pids") == 0) {
            snprintf(cfg->pids_max, sizeof(cfg->pids_max), "%s\n", val);
        } else if (strcmp(opt, "--cpu") == 0) {
            snprintf(cfg->cpu_max, sizeof(cfg->cpu_max), "%s", val);
        } else if (strcmp(opt, "--env") == 0) {
            if (cfg->n_envs >= MAX_ENVS - 2 || !strchr(val, '=')) return false;
            cfg->envs[cfg->n_envs++] = (char *)val;
        } else if (strcmp(opt, "--hostname") == 0) {
            snprintf(cfg->hostname, sizeof(cfg->hostname), "%s", val);
        } else if (strcmp(opt, "--cwd") == 0) {
            snprintf(cfg->cwd, sizeof(cfg->cwd), "%s", val);
        } else {
            fprintf(stderr, "nscage: unknown option: %s\n", opt);
            return false;
        }
    }

    if (i >= argc) {
        usage();
        return false;
    }
    cfg->prog_argc = argc - i;
    cfg->prog_argv = &argv[i];
    if (cfg->prog_argv[0][0] != '/') {
        fprintf(stderr, "nscage: program path must be absolute (e.g. /usr/bin/env): %s\n",
                cfg->prog_argv[0]);
        return false;
    }
    return true;
}

static void check_apparmor_hint(void)
{
    char restrict_val[16] = "";
    char attr[128] = "";
    if (read_file_str("/proc/sys/kernel/apparmor_restrict_unprivileged_userns",
                      restrict_val, sizeof(restrict_val)) > 0 &&
        restrict_val[0] == '1' &&
        read_file_str("/proc/self/attr/current", attr, sizeof(attr)) > 0 &&
        strncmp(attr, "unconfined", 10) == 0) {
        fprintf(stderr,
                "nscage: hint: kernel.apparmor_restrict_unprivileged_userns=1 and this binary is unconfined.\n"
                "        Install packaging/apparmor/nscage into /etc/apparmor.d/nscage and reload apparmor.\n");
    }
}

/* ---------- main ---------- */

int main(int argc, char **argv)
{
    struct config cfg;
    if (!parse_args(argc, argv, &cfg))
        return 125;

    int ll_abi = sys_landlock_create_ruleset(NULL, 0, LANDLOCK_CREATE_RULESET_VERSION);
    if (ll_abi < 1) {
        fprintf(stderr, "nscage: Landlock LSM not available (errno=%d)\n", errno);
        return 125;
    }

    struct cg_handle cg;
    if (setup_cgroup(&cfg, &cg) < 0)
        return 125;

    int sync_pipe[2], err_pipe[2];
    if (pipe2(sync_pipe, O_CLOEXEC) < 0 || pipe2(err_pipe, O_CLOEXEC) < 0) {
        perror("nscage: pipe2");
        cleanup_cgroup(&cg);
        return 125;
    }

    uid_t uid = geteuid();
    gid_t gid = getegid();

    /* Block termination signals across clone3 so child starts with clean mask. */
    sigset_t block, orig_mask;
    sigemptyset(&block);
    sigaddset(&block, SIGTERM);
    sigaddset(&block, SIGINT);
    sigaddset(&block, SIGHUP);
    sigprocmask(SIG_BLOCK, &block, &orig_mask);

    int child_pidfd = -1;
    struct clone_args cl;
    memset(&cl, 0, sizeof(cl));
    cl.flags = CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID |
               CLONE_NEWIPC | CLONE_NEWUTS | CLONE_PIDFD;
    if (!cfg.net_host)
        cl.flags |= CLONE_NEWNET;
    if (cg.active) {
        cl.flags |= CLONE_INTO_CGROUP;
        cl.cgroup = (uint64_t)cg.dir_fd;
    }
    cl.pidfd = (uint64_t)(uintptr_t)&child_pidfd;
    cl.exit_signal = SIGCHLD;

    long pid = sys_clone3(&cl, sizeof(cl));
    if (pid < 0) {
        int saved = errno;
        fprintf(stderr, "nscage: clone3 failed: %s\n", strerror(saved));
        if (saved == EPERM || saved == EACCES)
            check_apparmor_hint();
        cleanup_cgroup(&cg);
        return 125;
    }

    if (pid == 0) {
        /* ---------- Child: PID 1 of new namespaces ---------- */
        close(sync_pipe[1]);
        close(err_pipe[0]);
        if (cg.dir_fd >= 0)
            close(cg.dir_fd);

        prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);

        char go = 0;
        if (read(sync_pipe[0], &go, 1) != 1)
            _exit(125);
        close(sync_pipe[0]);

        sigprocmask(SIG_SETMASK, &orig_mask, NULL);
        setsid();

        setup_rootfs(&cfg, uid, gid, err_pipe[1]);

        struct rlimit zero_core = { 0, 0 };
        setrlimit(RLIMIT_CORE, &zero_core);
        umask(027);
        if (chdir(cfg.cwd) < 0)
            child_die(err_pipe[1], "chdir(cwd)", errno);

        drop_all_caps(err_pipe[1]);

        if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) < 0)
            child_die(err_pipe[1], "PR_SET_NO_NEW_PRIVS", errno);

        apply_landlock(&cfg, ll_abi, err_pipe[1]);

        /* Mark any stray descriptors >= 3 close-on-exec (err_pipe[1] stays open until exec). */
        (void)syscall(SYS_close_range, 3U, ~0U, CLOSE_RANGE_CLOEXEC);

        apply_seccomp(&cfg, err_pipe[1]);

        /* Build clean environment from scratch. */
        char *envp[MAX_ENVS + 2];
        size_t ne = 0;
        bool has_path = false;
        for (size_t i = 0; i < cfg.n_envs; i++) {
            if (strncmp(cfg.envs[i], "PATH=", 5) == 0)
                has_path = true;
            envp[ne++] = cfg.envs[i];
        }
        if (!has_path)
            envp[ne++] = (char *)"PATH=/usr/bin:/bin";
        envp[ne] = NULL;

        execve(cfg.prog_argv[0], cfg.prog_argv, envp);
        child_die(err_pipe[1], "execve", errno);
    }

    /* ---------- Parent: host-side supervisor ---------- */
    close(sync_pipe[0]);
    close(err_pipe[1]);

    char path[128], map[64];
    snprintf(path, sizeof(path), "/proc/%ld/setgroups", pid);
    if (write_file_str(path, "deny\n") < 0) {
        fprintf(stderr, "nscage: write %s: %s\n", path, strerror(errno));
        check_apparmor_hint();
        goto fail_child;
    }
    snprintf(path, sizeof(path), "/proc/%ld/gid_map", pid);
    snprintf(map, sizeof(map), "%u %u 1\n", (unsigned)gid, (unsigned)gid);
    if (write_file_str(path, map) < 0) {
        fprintf(stderr, "nscage: write %s: %s\n", path, strerror(errno));
        check_apparmor_hint();
        goto fail_child;
    }
    snprintf(path, sizeof(path), "/proc/%ld/uid_map", pid);
    snprintf(map, sizeof(map), "%u %u 1\n", (unsigned)uid, (unsigned)uid);
    if (write_file_str(path, map) < 0) {
        fprintf(stderr, "nscage: write %s: %s\n", path, strerror(errno));
        check_apparmor_hint();
        goto fail_child;
    }

    /* Release child to build its rootfs and confine itself. */
    if (write(sync_pipe[1], "1", 1) != 1)
        goto fail_child;
    close(sync_pipe[1]);
    sync_pipe[1] = -1;

    char err_msg[256];
    ssize_t en = read(err_pipe[0], err_msg, sizeof(err_msg) - 1);
    close(err_pipe[0]);
    err_pipe[0] = -1;
    if (en > 0) {
        err_msg[en] = '\0';
        fprintf(stderr, "nscage: setup failed: %s\n", err_msg);
        goto fail_child;
    }

    /* Install forwarding handlers and wait on pidfd. */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);
    sigprocmask(SIG_SETMASK, &orig_mask, NULL);

    struct pollfd pfd = { .fd = child_pidfd, .events = POLLIN };
    for (;;) {
        int r = poll(&pfd, 1, -1);
        if (r < 0 && errno == EINTR) {
            int s = (int)g_fwd_sig;
            if (s != 0) {
                g_fwd_sig = 0;
                (void)sys_pidfd_send_signal(child_pidfd, s, NULL, 0);
            }
            continue;
        }
        break;
    }

    int status = 0;
    while (waitpid((pid_t)pid, &status, 0) < 0 && errno == EINTR)
        ;
    close(child_pidfd);
    cleanup_cgroup(&cg);

    if (WIFEXITED(status))
        return WEXITSTATUS(status);
    if (WIFSIGNALED(status))
        return 128 + WTERMSIG(status);
    return 1;

fail_child:
    if (sync_pipe[1] >= 0) close(sync_pipe[1]);
    if (err_pipe[0] >= 0) close(err_pipe[0]);
    if (child_pidfd >= 0) {
        (void)sys_pidfd_send_signal(child_pidfd, SIGKILL, NULL, 0);
        close(child_pidfd);
    }
    waitpid((pid_t)pid, NULL, 0);
    cleanup_cgroup(&cg);
    return 125;
}
