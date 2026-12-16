/* The coordinator polls the reader. A wake byte may be coalesced.
 * A child writing stdout or stderr must instead get a blocking writer.
 * Keep both ends out of the stdio range, even if the caller closed it. */
static int agent_pipe(int fd[2], bool nonblocking_writer) {
    if (pipe(fd)) return -1;
    for (int i=0; i<2; ++i) {
        if (fd[i]<=STDERR_FILENO) {
            int moved=fcntl(fd[i], F_DUPFD_CLOEXEC, STDERR_FILENO+1);
            if (moved<0) goto fail;
            close(fd[i]);
            fd[i]=moved;
        } else if (fcntl(fd[i], F_SETFD, FD_CLOEXEC)<0) goto fail;
        if ((!i || nonblocking_writer) && fcntl(fd[i], F_SETFL, O_NONBLOCK)<0)
            goto fail;
    }
    return 0;
fail: {
        int saved=errno;
        close(fd[0]);
        close(fd[1]);
        errno=saved;
        return -1;
    }
}

/* Both native worker builds use the same cursor, revision table and commit path. */
static void agent_worker_set_more(agent_worker *w, const char *path,
                                  int next_line, bool bare) {
    if (path != w->files.more_path)
        snprintf(w->files.more_path, sizeof(w->files.more_path), "%s", path ? path : "");
    w->files.more_next_line = next_line;
    w->files.more_bare = bare;
    w->files.more_valid = path && path[0] && next_line > 0;
    w->files.more_byte_offset = 0;
    w->files.more_mid_line = false;
}

static void agent_clear_versions(agent_worker *w) {
    agent_worker_set_more(w, NULL, 0, false);
    free(w->files.trial.previous_failure);
    w->files.trial.previous_failure=NULL;
    w->files.trial.previous_len=0;
    w->files.repeated=false;
    while (w->files.trial.front) {
        agent_partial *old=w->files.trial.front;
        w->files.trial.front=old->next;
        free(old);
    }
    for (unsigned i = 0; i < AGENT_VERSION_BUCKETS; ++i) {
        while (w->files.failed[i]) {
            agent_partial *v=w->files.failed[i];
            w->files.failed[i]=v->next;
            free(v);
        }
        while (w->files.versions[i]) {
            agent_version *v = w->files.versions[i];
            w->files.versions[i] = v->next;
            free(v);
        }
    }
}

/* Keep the final name stable across deletion, rename and symlink retargeting.
 * Search hits may establish a first observation. Only reads refresh one. */
static agent_version *agent_version_for(agent_worker *w, const char *path, bool create) {
    if (!w) return NULL;
    char dir[PATH_MAX], key[PATH_MAX];
    const char *leaf = strrchr(path, '/');
    size_t n = leaf ? (size_t)(leaf - path) : 0;
    if (n >= sizeof(dir)) return NULL;
    memcpy(dir, path, n);
    dir[n] = '\0';
    if (!realpath(n ? dir : (leaf ? "/" : "."), key)) return NULL;
    const char *name = leaf ? leaf + 1 : path;
    n = strlen(key);
    size_t size = strlen(name);
    if (n > 1) key[n++] = '/';
    if (size >= sizeof(key) - n) return NULL;
    memcpy(key + n, name, size + 1);
    unsigned h = 0;
    for (const unsigned char *s = (unsigned char *)key; *s; ++s) h = h * 31 + *s;
    agent_version **at = &w->files.versions[h % AGENT_VERSION_BUCKETS];
    while (*at && strcmp((*at)->path, key)) at = &(*at)->next;
    if (!*at && create) {
        *at = xmalloc(sizeof(**at) + n + size + 1);
        (*at)->next = NULL;
        memcpy((*at)->path, key, n + size + 1);
    }
    return *at;
}

static void agent_observe(agent_worker *w, const char *path, const struct stat *st) {
    agent_version *v = agent_version_for(w, path, true);
    if (v) v->stamp = *st;
}

static bool agent_same_file_version(const struct stat *a, const struct stat *b) {
#ifdef __APPLE__
    struct timespec am = a->st_mtimespec, bm = b->st_mtimespec;
    struct timespec ac = a->st_ctimespec, bc = b->st_ctimespec;
#else
    struct timespec am = a->st_mtim, bm = b->st_mtim;
    struct timespec ac = a->st_ctim, bc = b->st_ctim;
#endif
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino &&
           a->st_size == b->st_size && a->st_nlink == b->st_nlink &&
           am.tv_sec == bm.tv_sec && am.tv_nsec == bm.tv_nsec &&
           ac.tv_sec == bc.tv_sec && ac.tv_nsec == bc.tv_nsec;
}

#ifdef __linux__
/* Linux stores ACLs as xattrs too. A metadata copy failure must abort the
 * replacement, not silently remove access rules from the edited file. */
static int agent_copy_file_xattrs(int src, int dst) {
    if (fremovexattr(dst, "system.posix_acl_access") != 0 &&
        errno != ENODATA && errno != ENOTSUP) return -1;
    ssize_t count = flistxattr(src, NULL, 0);
    if (count < 0) return errno == ENOTSUP ? 0 : -1;
    if (!count) return 0;
    char *names = xmalloc((size_t)count);
    count = flistxattr(src, names, (size_t)count);
    int rc = -1, saved_errno;
    if (count < 0) goto done;
    for (ssize_t pos = 0; pos < count;) {
        const char *name = names + pos;
        ssize_t len = fgetxattr(src, name, NULL, 0);
        if (len < 0) goto done;
        void *value = xmalloc(len ? (size_t)len : 1);
        ssize_t readlen = fgetxattr(src, name, value, (size_t)len);
        int copied = readlen < 0 ? -1 : fsetxattr(dst, name, value, (size_t)readlen, 0);
        int saved_errno = errno;
        free(value);
        errno = saved_errno;
        if (copied != 0) goto done;
        pos += (ssize_t)strlen(name) + 1;
    }
    rc = 0;
done:
    saved_errno = errno;
    free(names);
    errno = saved_errno;
    return rc;
}
#endif

/* Edits, writes and staged commits use one definition of a change. A fresh
 * identical replacement has no commit side effects. A stale one is an error. */
enum { AGENT_REPLACE_ERROR = -1, AGENT_REPLACED = 0, AGENT_UNCHANGED = 1 };

/* The caller resolved a unique span on data. NULL borrows the whole input
 * for comparison with the observed file. It still needs a freshness check. */
static char *agent_splice_bytes(const char *data, size_t len, size_t offset, size_t remove_len,
                                const char *insert, size_t insert_len) {
    if (insert_len == remove_len && !memcmp(data+offset,insert,insert_len)) return NULL;
    size_t size = len-remove_len+insert_len;
    char *out = xmalloc(size+1);
    memcpy(out,data,offset);
    memcpy(out+offset,insert,insert_len);
    memcpy(out+offset+insert_len,data+offset+remove_len,len-offset-remove_len);
    out[size]=0;
    return out;
}

static char *agent_unchanged(const char *path) {
    char msg[PATH_MAX + 96];
    snprintf(msg, sizeof msg, "Unchanged %s: identical text. No file was modified by this call.\n", path);
    return xstrdup(msg);
}

static bool agent_still_at(const char *path, const char *target, const struct stat *before) {
    char resolved[PATH_MAX];
    struct stat current;
    return realpath(path, resolved) && !strcmp(resolved,target) &&
        stat(target,&current)==0 && agent_same_file_version(before,&current);
}

/* Renaming changes ctime. Both sides of a swap must still have their
 * original contents stamp, file identity, permissions and link count. */
static bool agent_renamed(struct stat got, const struct stat *wanted) {
#ifdef __APPLE__
    if (got.st_flags != wanted->st_flags) return false;
    got.st_ctimespec = wanted->st_ctimespec;
#else
    got.st_ctim = wanted->st_ctim;
#endif
    return agent_same_file_version(wanted,&got) && got.st_mode==wanted->st_mode &&
           got.st_uid==wanted->st_uid && got.st_gid==wanted->st_gid;
}
#ifdef __APPLE__
static bool agent_displaced(const char *path, const struct stat *wanted) {
    struct stat got;
    return !lstat(path,&got) && agent_renamed(got, wanted);
}
#endif

/* A serialized file operation owns the compare buffer. Stop on the first
 * difference. Callers check the length and bind the version on both sides. */
static int agent_bytes_differ(int fd, const char *data, size_t len) {
    static char chunk[32768];
    for (size_t pos = 0; pos < len;) {
        size_t count = len - pos < sizeof chunk ? len - pos : sizeof chunk;
        ssize_t n = read(fd, chunk, count);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { if (!n) errno = EIO; return -1; }
        if (memcmp(chunk, data + pos, (size_t)n)) return 1;
        pos += (size_t)n;
    }
    return 0;
}

/* A plain replace can erase a save between stat and rename. On the Mac keep
 * both inodes until the displaced revision is known. A second racing writer
 * may prevent restoration. In that case the other file remains recoverable. */
static int agent_replace_file(agent_worker *w, const char *path, const char *data, size_t len,
                              const char *expected, size_t expected_len,
                              char *err, size_t errlen) {
    char target[PATH_MAX], temp[PATH_MAX] = "";
    struct stat before, after;
    int src = -1, fd = -1, rc = AGENT_REPLACE_ERROR;
    agent_version *seen = agent_version_for(w, path, false);
    bool exists = lstat(path, &before) == 0;
    if (!exists && errno != ENOENT) goto failed;
    struct stat *tip = w ? w->files.trial_tip : NULL;
    if (tip && (!exists || !agent_same_file_version(tip,&before))) goto changed;
    if (exists) {
        if (!realpath(path, target)) goto failed;
        src = open(target, O_RDWR | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
        if (src < 0 || fstat(src, &before) != 0) goto failed;
        if (tip && !agent_same_file_version(tip,&before)) goto changed;
        if (seen && !agent_same_file_version(&seen->stamp, &before)) goto changed;
        if (!S_ISREG(before.st_mode) || before.st_nlink != 1) {
            snprintf(err, errlen, "refusing to replace non-regular or hard-linked file: %s", path);
            goto done;
        }
        if (expected && (before.st_size < 0 || (uintmax_t)before.st_size != expected_len))
            goto changed;
        if (expected || (before.st_size >= 0 && (uintmax_t)before.st_size == len)) {
            const char *check = expected ? expected : data;
            const size_t size = expected ? expected_len : len;
            int differs = agent_bytes_differ(src,check,size);
            if (differs < 0) goto failed;
            if (expected && differs) goto changed;
            if (!differs && size == len && (data == check || !len || !memcmp(check,data,len))) {
                if (!agent_still_at(path,target,&before)) goto changed;
                agent_observe(w,path,&before);
                rc=AGENT_UNCHANGED;
                goto done;
            }
        }
    } else {
        if (expected || seen) goto changed;
        if (snprintf(target, sizeof(target), "%s", path) >= (int)sizeof(target)) {
            errno = ENAMETOOLONG;
            goto failed;
        }
    }
    if (snprintf(temp, sizeof(temp), "%s.ds4-XXXXXX", target) >= (int)sizeof(temp)) {
        temp[0] = 0;
        errno = ENAMETOOLONG;
        goto failed;
    }
    fd = mkstemp(temp);
    if (fd < 0) { temp[0] = 0; goto failed; }
    if (!exists) {
        /* Let open apply the process umask without changing it in this thread. */
        if (unlink(temp) != 0) goto failed;
        close(fd);
        fd = open(temp, O_WRONLY | O_CREAT | O_EXCL, 0666);
        if (fd < 0) { temp[0] = 0; goto failed; }
    }
    for (size_t pos = 0; pos < len;) {
        ssize_t n = write(fd, data + pos, len - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { if (!n) errno = EIO; goto failed; }
        pos += (size_t)n;
    }
    if (exists) {
        if (fchown(fd, before.st_uid, before.st_gid) != 0) goto failed;
        if (fchmod(fd, before.st_mode & 07777) != 0) goto failed;
#ifdef __APPLE__
        if (fcopyfile(src, fd, NULL, COPYFILE_ACL | COPYFILE_XATTR) != 0) goto failed;
#elif defined(__linux__)
        if (agent_copy_file_xattrs(src, fd) != 0) goto failed;
#endif
    }
    struct stat written;
    if (fsync(fd) != 0 || fstat(fd, &written) != 0) goto failed;
    if (close(fd) != 0) { fd = -1; goto failed; }
    fd = -1;
    if (exists) {
        if (!agent_still_at(path,target,&before)) goto changed;
#ifdef __APPLE__
        if (renamex_np(temp,target,RENAME_SWAP)) goto failed;
        if (!agent_displaced(temp,&before)) {
            if (agent_displaced(target,&written) && !renamex_np(temp,target,RENAME_SWAP) &&
                agent_displaced(temp,&written)) goto changed;
            snprintf(err,errlen,"concurrent save, inspect displaced file: %s",temp);
            fprintf(stderr,"ds4-agent: retained conflicting file %s\n",temp);
            temp[0]=0;
            goto done;
        }
        if (unlink(temp)) fprintf(stderr,"ds4-agent: old revision retained at %s\n",temp);
#else
        if (rename(temp, target) != 0) goto failed;
#endif
    } else {
        /* Unlike rename, link will not overwrite a concurrently created file. */
        if (link(temp, target) != 0) goto failed;
        unlink(temp);
    }
    temp[0] = 0;
    /* Rename can change ctime. Never bless an intervening replacement. */
    if (lstat(target, &after) || !agent_renamed(after, &written)) goto changed;
    if (exists) {
        char resolved[PATH_MAX];
        if (!realpath(path, resolved) || strcmp(target,resolved)) goto changed;
    }
    agent_observe(w, path, &after);
    if (w) ++w->files.revisions;
    if (tip) *tip=after;
    rc = AGENT_REPLACED;
    goto done;
changed:
    snprintf(err, errlen, "file changed while editing; read it again: %s", path);
    goto done;
failed:
    snprintf(err, errlen, "replace %s: %s", path, strerror(errno));
done:
    if (fd >= 0) close(fd);
    if (src >= 0) close(src);
    if (temp[0]) unlink(temp);
    return rc;
}
