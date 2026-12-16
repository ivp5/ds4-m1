/* Start both native Hy4 clients from the project being edited. Resolve
 * the bundled launcher beside the executable and keep the caller's cwd. */
#include <mach-o/dyld.h>

static void hy4_launch(int argc, char **argv, bool server) {
    if (argc < 2 || strcmp(argv[1], "--hy4")) return;
    const char *tool = server ? "ds4-server" : "ds4-agent";
    char root[PATH_MAX], exe[PATH_MAX];
    uint32_t cap = sizeof exe;
    if (_NSGetExecutablePath(exe, &cap) || !realpath(exe, root)) {
        fprintf(stderr, "%s: cannot locate this build\n", tool);
        exit(1);
    }
    *strrchr(root, '/') = 0;
    if (snprintf(exe, sizeof exe, "%s/hy4dsserve.sh", root) >= (int)sizeof exe) {
        fprintf(stderr, "%s: install path is too long\n", tool);
        exit(1);
    }
    argv[1] = exe;
    if (!setenv("DS4_HY4_AGENT", server ? "server" : "1", 1)) execv(exe, argv + 1);
    perror(exe);
    exit(1);
}

/* The Hy4 planner sizes the KV buffers before the engine opens. Give it the
 * actual parsed --ctx, including any override after the model selector. */
static bool hy4_context(int n) {
    const char *mode = getenv("HY4_SERVE");
    if (!mode || strcmp(mode, "agent")) return false;
    if (n < 1024) {
        fprintf(stderr, "Hy4 needs a context of at least 1024 tokens\n");
        exit(2);
    }
    char value[32];
    snprintf(value, sizeof value, "%d", n);
    if (setenv("HY4V_CTX", value, 1)) { perror("HY4V_CTX"); exit(1); }
    return true;
}
