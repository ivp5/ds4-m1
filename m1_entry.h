/* Resolve one model choice before either frontend parses its usual flags.
 * Preserve cwd for relative project paths. Both execs keep the process ID. */
#include <mach-o/dyld.h>

static void m1_launch(int argc, char **argv, bool server) {
    if (argc < 2) return;
    bool hy = !strcmp(argv[1], "--hy4");
    if (!hy && strcmp(argv[1], "--deepseek")) return;
    const char *tool = server ? "ds4-server" : "ds4-agent";
    /* The historical runtime claims the engine lock before main. Keep
     * ordinary help in this frontend, where it needs no model or GPU. */
    if (!hy && argc == 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"))) {
        puts("DeepSeek V4.1 Flash 1017 on Apple Silicon");
        puts(server ?
             "Usage: ./ds4-server --deepseek [--host 127.0.0.1] [--port 8000] [-c CTX]\n"
             "Use model deepseek-v4.1-flash at http://127.0.0.1:8000/v1. Stop with Ctrl-C." :
             "Usage: ./ds4-agent --deepseek [--chdir DIR] [-p REQUEST] [-c CTX]\n"
             "Enter a task or /quit. Add --non-interactive with -p for a single request.");
        puts("Run make deepseek-setup once, or set DEEPSEEK_MODEL_DIR to an existing pack.\n"
             "Default context 8192. See docs/DEEPSEEK_M1.md for setup and examples.");
        exit(0);
    }
    char root[PATH_MAX], exe[PATH_MAX], model[PATH_MAX];
    uint32_t cap = sizeof exe;
    if (_NSGetExecutablePath(exe, &cap) || !realpath(exe, root)) {
        fprintf(stderr, "%s: cannot locate this build\n", tool);
        exit(1);
    }
    *strrchr(root, '/') = 0;
    if (hy) {
        if (snprintf(exe, sizeof exe, "%s/hy4dsserve.sh", root) >= (int)sizeof exe) goto long_path;
        argv[1] = exe;
        if (!setenv("DS4_HY4_AGENT", server ? "server" : "1", 1)) execv(exe, argv + 1);
    } else {
        if (snprintf(exe, sizeof exe, "%s/build/deepseek/%s", root, tool) >= (int)sizeof exe) goto long_path;
        const char *dir = getenv("DEEPSEEK_MODEL_DIR");
        const char *dirs[] = {"models/deepseek_m1", "ds4m1", "build/deepseek/ds4m1"};
        const char *file = "DeepSeek-V4.1-Flash-1017-ds4m1.gguf";
        if (dir && *dir) {
            char absolute[PATH_MAX];
            if (*dir != '/' && realpath(dir, absolute)) dir = absolute;
            if (snprintf(model, sizeof model, "%s/%s", dir, file) >= (int)sizeof model) goto long_path;
        } else {
            for (size_t i = 0; i < sizeof dirs / sizeof *dirs; i++) {
                if (snprintf(model, sizeof model, "%s/%s/%s", root, dirs[i], file) >= (int)sizeof model) goto long_path;
                if (!access(model, R_OK)) break;
            }
        }
        if (access(exe, X_OK)) {
            fprintf(stderr, "%s: build DeepSeek with make deepseek or fetch the weights too with make deepseek-setup\n", tool);
            exit(1);
        }
        bool need_model = true;
        for (int i = 2; i < argc; i++)
            if (!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model") || !strcmp(argv[i], "--help") ||
                !strcmp(argv[i], "-h")) need_model = false;
        if (need_model && access(model, R_OK)) {
            fprintf(stderr, "%s: run make deepseek-setup or set DEEPSEEK_MODEL_DIR to your existing four-file pack\n", tool);
            exit(1);
        }
        char **args = calloc((size_t)argc + 4, sizeof *args);
        if (!args) { perror(tool); exit(1); }
        int n = 0;
        args[n++] = exe;
        if (need_model) { args[n++] = "-m"; args[n++] = model; }
        args[n++] = "-c"; args[n++] = "8192";
        memcpy(args + n, argv + 2, (size_t)(argc - 1) * sizeof *args);
        execv(exe, args);
    }
    perror(exe);
    exit(1);
long_path:
    fprintf(stderr, "%s: install path is too long\n", tool);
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
