/* A fixed-token engine comparison. Build against each worktree's own headers
 * and objects. It writes raw logits to a private output file, not to stdout. */
#include "ds4.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(const char *what, const char *detail) {
    fprintf(stderr, "fixture: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(1);
}
static void checked(int error, const char *what, const char *detail) {
    if (error) fail(what, detail);
}
static void snapshot(FILE *f, ds4_session *s, int vocab) {
    float *z = malloc((size_t)vocab * sizeof(*z));
    if (!z || ds4_session_copy_logits(s, z, vocab) != vocab) fail("read logits", NULL);
    for (int i = 0; i < vocab; i++) if (!isfinite(z[i])) fail("nonfinite logits", NULL);
    if (fwrite(z, sizeof(*z), (size_t)vocab, f) != (size_t)vocab) fail("write logits", NULL);
    free(z);
}
static void write_words(FILE *f, const int *v, int n) {
    int32_t size = n;
    if (fwrite(&size, sizeof size, 1, f) != 1 || fwrite(v, sizeof(*v), (size_t)n, f) != (size_t)n) fail("write tokens", NULL);
}
int main(int argc, char **argv) {
    if (argc != 4) fail("usage", "test-disabled MODEL OUTPUT VECTOR-OR-DASH");
    ds4_engine_options options = {0};
    options.model_path = argv[1];
    options.context_size = 2048;
    options.wait_for_every_expert = true;
#ifdef LESSTHINK_ENGINE
    if (strcmp(argv[3], "-")) {
        options.lessthink = 1.f;
        options.lessthink_file = argv[3];
    }
#else
    if (strcmp(argv[3], "-")) fail("stock fixture cannot enable LessThink", NULL);
#endif
    ds4_engine *e = NULL;
    checked(ds4_engine_open(&e, &options), "engine startup", NULL);
    const int vocab = ds4_engine_vocab_size(e);
    if (vocab <= 0 || vocab > 1000000) fail("unexpected vocabulary", NULL);
    ds4_tokens prompt = {0}, suffix = {0}, full = {0};
    for (int i = 0; i < 24; i++) ds4_tokenize_text(e, "A careful test checks every result before it reports success. ", &prompt);
    ds4_tokenize_text(e, "A fixed suffix tests incremental evaluation.", &suffix);
    if (prompt.len < 16 || suffix.len < 4) fail("unexpected tokenization", NULL);
    ds4_tokens_copy(&full, &prompt);
    for (int i = 0; i < 4; i++) ds4_tokens_push(&full, suffix.v[i]);
    FILE *f = fopen(argv[2], "wb");
    if (!f) fail("open output", NULL);
    const uint32_t magic = 0x3154444c, n = (uint32_t)vocab;
    if (fwrite(&magic, sizeof magic, 1, f) != 1 || fwrite(&n, sizeof n, 1, f) != 1) fail("write header", NULL);
    write_words(f, prompt.v, prompt.len);
    write_words(f, suffix.v, 4);
    char err[256] = {0};
    ds4_session *s = NULL;
    checked(ds4_session_create(&s, e, 2048), "create session", NULL);
    checked(ds4_session_sync(s, &prompt, err, sizeof err), "prefill", err);
    snapshot(f, s, vocab);
    for (int i = 0; i < 4; i++) checked(ds4_session_eval(s, suffix.v[i], err, sizeof err), "evaluate suffix", err);
    snapshot(f, s, vocab);
    int generated[8];
    for (int i = 0; i < 8; i++) {
        generated[i] = ds4_session_argmax(s);
        if (generated[i] < 0 || generated[i] >= vocab) fail("invalid argmax", NULL);
        checked(ds4_session_eval(s, generated[i], err, sizeof err), "evaluate generated token", err);
    }
    ds4_session_free(s);
    checked(ds4_session_create(&s, e, 2048), "create second session", NULL);
    checked(ds4_session_sync(s, &full, err, sizeof err), "full prefill", err);
    snapshot(f, s, vocab);
    write_words(f, generated, 8);
    if (fclose(f)) fail("close output", NULL);
    ds4_session_free(s);
    ds4_tokens_free(&prompt); ds4_tokens_free(&suffix); ds4_tokens_free(&full);
    ds4_engine_close(e);
    return 0;
}
