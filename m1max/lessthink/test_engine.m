#define DS4_LT_DIAGNOSTICS 1
#include "../engine.m"

/* Integration fixture for the real 1214 pack. This file is deliberately not
 * compiled into a release binary. Run as test-engine PACK VECTOR SCRATCH_DIR.
 * The scratch directory must already exist and reside in the working checkout.
 */

static char problem[512];
static double max_error, max_residue;

static void need(bool ok, const char *what) {
    if (!ok) { fprintf(stderr, "LessThink integration: %s%s%s\n", what,
                       *problem ? ": " : "", problem); exit(1); }
    problem[0] = 0;
}

/* isfinite() may be optimized away under the engine's -ffast-math flags. */
static bool finite_f(float x) {
    uint32_t u; memcpy(&u, &x, sizeof u);
    return (u & 0x7f800000u) != 0x7f800000u;
}

static void clear_diagnostics(void) {
    memset(lt_counts, 0, sizeof lt_counts);
    memset(lt_captured, 0, sizeof lt_captured);
    lt_embeddings = lt_padded = lt_kv_only = lt_visual = lt_replays = 0;
    memset(lt_emb_sample, 0, sizeof lt_emb_sample);
}

static void check_vector(const float *before, const float *after, float strength,
                         const char *name) {
    const float *r = lt_buffer.contents;
    double norm2 = 0, dot = 0, residue = 0, error2 = 0;
    for (int i = 0; i < ROW_WIDTH; ++i) {
        need(finite_f(before[i]) && finite_f(after[i]), "nonfinite sampled contribution");
        norm2 += (double)before[i] * before[i];
        dot += (double)r[i] * before[i];
        residue += (double)r[i] * after[i];
    }
    for (int i = 0; i < ROW_WIDTH; ++i) {
        double expected = before[i] - (double)strength * r[i] * dot;
        double error = after[i] - expected;
        error2 += error * error;
    }
    double denom = sqrt(norm2);
    if (denom > 0) {
        max_error = fmax(max_error, sqrt(error2) / denom);
        if (strength == 1) max_residue = fmax(max_residue, fabs(residue) / denom);
    } else need(error2 == 0, "changed a zero row");
    if (denom > 0 && (sqrt(error2) / denom > 1e-5 ||
                      (strength == 1 && fabs(residue) / denom > 1e-5))) {
        fprintf(stderr, "%s: relative error %.9g, residual %.9g\n", name,
                sqrt(error2) / denom, fabs(residue) / denom);
        need(false, "sampled projection differs from FP64 reference");
    }
}

static int check_samples(float strength, int mode) {
    int checked = 0;
    const float *p = lt_samples.contents;
    for (int site = 0; site < 3; ++site) for (int l = 0; l < LAYERS; ++l) {
        if (!lt_captured[mode][site][l]) continue;
        size_t at = (((size_t)mode * 3 + site) * LAYERS + l) * 2 * ROW_WIDTH;
        char label[64]; snprintf(label, sizeof label, "mode %d site %d layer %d", mode, site, l);
        check_vector(p + at, p + at + ROW_WIDTH, strength, label);
        ++checked;
    }
    fprintf(stderr, "samples tiled=%d count=%d strength=%.1f max_error=%.9g max_full_strength_residue=%.9g\n",
            mode, checked, strength, max_error, max_residue);
    return checked;
}

static void sync_text(ds4_session *s, const ds4_tokens *t) {
    need(ds4_session_sync(s, t, problem, sizeof problem) == 0, "sync");
}

static float *get_logits(ds4_session *s) {
    float *p = malloc((size_t)VOCABULARY_SIZE * sizeof *p);
    need(p != NULL, "allocate logits");
    need(ds4_session_copy_logits(s, p, VOCABULARY_SIZE) == VOCABULARY_SIZE, "copy logits");
    for (int i = 0; i < VOCABULARY_SIZE; ++i) need(finite_f(p[i]), "nonfinite logits");
    return p;
}

static double logits_rms(const float *a, const float *b) {
    double sum = 0;
    for (int i = 0; i < VOCABULARY_SIZE; ++i) { double d = (double)a[i] - b[i]; sum += d*d; }
    return sqrt(sum / VOCABULARY_SIZE);
}

static float *incremental(ds4_session *s, const ds4_tokens *t) {
    ds4_tokens one = {0}; ds4_tokens_push(&one, t->v[0]);
    sync_text(s, &one); ds4_tokens_free(&one);
    for (int i = 1; i < t->len; ++i)
        need(ds4_session_eval(s, t->v[i], problem, sizeof problem) == 0, "incremental token");
    return get_logits(s);
}

static uint64_t save_payload(ds4_session *s, const char *path, uint32_t version) {
    FILE *f = fopen(path, "w+b"); need(f != NULL, "open payload for writing");
    need(ds4_session_save_payload(s, f, problem, sizeof problem) == 0, "save payload");
    off_t n = ftello(f);
    uint32_t header[2];
    rewind(f);
    need(fread(header, sizeof header, 1, f) == 1 && header[0] == SAVED_FILE_SIGNATURE &&
         header[1] == (version | (lt_strength ? 0x80000000u : 0)), "packed payload version");
    need(n > 0 && fclose(f) == 0, "finish payload");
    need((uint64_t)n == ds4_session_payload_bytes(s), "payload byte count");
    return (uint64_t)n;
}

static int load_payload(ds4_session *s, const char *path, uint64_t n) {
    FILE *f = fopen(path, "rb"); need(f != NULL, "open payload for reading");
    int rc = ds4_session_load_payload(s, f, n, problem, sizeof problem);
    need(fclose(f) == 0, "close payload");
    return rc;
}

/* Use the first thinking level from the pack. Only stock should substitute
 * the precomputed memory for the rows produced by prefill. */
static void check_agent_prefix(ds4_engine *e, ds4_session *s) {
    const int32_t *known = (const int32_t *)model_files[BEGINNING].at + 2;
    const int length = known[-2], levels = known[-1];
    ds4_tokens prompt = {0};
    for (int i = 0; i < length; ++i)
        ds4_tokens_push(&prompt, i == PLACE_OF_THINKING_LEVEL ? known[length] : known[i]);
    ds4_session_invalidate(s);
    sync_text(s, &prompt);
    size_t bytes;
    const uint8_t *values = address_of_memory(0, 0, &bytes);
    bool stock = !memcmp(values, known + length + levels, (length / 2) * bytes);
    need(stock == (lt_strength == 0), "stock agent prefix isolation");
    fprintf(stderr, "agent prefix rows=%d stock_memory=%d\n", length, stock);

    if (lt_strength) {
        ds4_tokens_push(&prompt, USER);
        ds4_tokenize_text(e, "<tool_result>", &prompt);
        while (prompt.len < length + HALF_PAGE_ROWS) ds4_tokens_push(&prompt, known[2]);
        ds4_tokenize_text(e, "</tool_result>", &prompt);
        clear_diagnostics();
        sync_text(s, &prompt);
        need(lt_kv_only == prompt.len - length - 2 - tool_upper_rows &&
             lt_counts[1][LT_ATTENTION][LOWER_LAYERS] == tool_upper_rows &&
             lt_counts[1][LT_FFN][LOWER_LAYERS] == tool_upper_rows, "tool output projection window");
        fprintf(stderr, "tool output upper rows=%d kv_only=%llu\n", tool_upper_rows, lt_kv_only);
    }
    ds4_tokens_free(&prompt);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: test-engine PACK VECTOR SCRATCH_DIR\n"); return 2; }
    @autoreleasepool {
        char payload[4096];
        need(snprintf(payload, sizeof payload, "%s/lessthink-payload-%ld.bin", argv[3], (long)getpid()) < sizeof payload,
             "scratch path too long");
        /* Opening disabled must not require a valid direction file. */
        ds4_engine_options o = { .model_path = argv[1], .context_size = 32768,
                                 .lessthink_file = "/missing/lessthink-direction.f32",
                                 .wait_for_every_expert = true };
        ds4_engine *e = NULL;
        need(ds4_engine_open(&e, &o) == 0 && e, "open disabled engine");
        lt_path = @(argv[2]);
        lt_samples = [gpu_device newBufferWithLength:2ull * 3 * LAYERS * 2 * ROW_WIDTH * sizeof(float)
                                      options:MTLResourceStorageModeShared];
        need(lt_samples != nil, "allocate diagnostic capture buffer");
        ds4_session *s = NULL, *other = NULL;
        need(ds4_session_create(&s, e, 32768) == 0, "create session");
        need(ds4_session_create(&other, e, 32768) == 0, "create second session");
        ds4_tokens short_text = {0}, long_text = {0};
        ds4_chat_begin(e, &short_text); ds4_tokenize_text(e, "A small fixed test.", &short_text);
        ds4_chat_begin(e, &long_text);
        ds4_chat_append_message(e, &long_text, "user",
            "A cyclist in Wellington packs a thermos, a map, and a spare inner tube. "
            "Write a short story about an unexpected detour on the way to the ferry.");
        ds4_chat_append_assistant_prefix(e, &long_text, DS4_THINK_NONE);
        need(short_text.len > 1 && short_text.len < 16 && long_text.len >= 16, "fixture token lengths");

        clear_diagnostics(); sync_text(s, &short_text);
        float *stock_first = get_logits(s);
        need(lt_embeddings == 0, "disabled embedding dispatch");
        for (int m = 0; m < 2; ++m) for (int t = 0; t < 3; ++t)
            for (int l = 0; l < LAYERS; ++l) need(lt_counts[m][t][l] == 0, "disabled projection dispatch");
        uint64_t stock_bytes = save_payload(s, payload, PACKED_VERSION);
        need(load_payload(s, payload, stock_bytes) == 0, "restore stock payload when disabled");
        sync_text(other, &short_text); float *stock_repeat = get_logits(other);
        double stock_repeat_rms = logits_rms(stock_first, stock_repeat);
        fprintf(stderr, "disabled repeat logit RMS %.9g\n", stock_repeat_rms);

        need(ds4_lessthink_set(1.f) == NULL, "enable strength one");
        need(ds4_session_pos(s) == 0 && ds4_session_pos(other) == 0, "invalidate both sessions on change");
        need(load_payload(s, payload, stock_bytes) != 0, "reject unidentified stock payload"); problem[0] = 0;
        clear_diagnostics(); sync_text(s, &short_text);
        need(lt_embeddings == short_text.len, "short text embeddings");
        check_vector(lt_emb_sample[0], lt_emb_sample[1], 1, "embedding");
        for (int l = 0; l < LAYERS; ++l) {
            need(lt_counts[0][LT_ATTENTION][l] == short_text.len && lt_counts[0][LT_FFN][l] == short_text.len, "short path layer coverage");
            need(lt_counts[0][LT_ATTENTION][l] == lt_counts[0][LT_FFN][l], "short attention/FFN row count");
        }
        need(lt_counts[0][LT_VALUE][1] == short_text.len && lt_counts[0][LT_VALUE][14] == short_text.len, "short Engram coverage");
        need(check_samples(1.f, 0) >= 82, "short real-row projection samples");
        uint64_t edited_bytes = save_payload(s, payload, PACKED_VERSION);
        float *edited_first = get_logits(s);
        need(load_payload(other, payload, edited_bytes) == 0, "restore matching payload");
        float *restored = get_logits(other);
        fprintf(stderr, "matching restore logit RMS %.9g\n", logits_rms(edited_first, restored));
        need(logits_rms(edited_first, restored) <= fmax(1e-5, 4 * stock_repeat_rms), "matching restore changes logits");
        free(restored);

        // Failed changes are atomic. A new direction with the same strength
        // must not be able to consume the saved state.
        ds4_vision_span unavailable = {0};
        need(ds4_lessthink_change(0, s, &short_text, &unavailable, 1) &&
             ds4_session_pos(s) == short_text.len && ds4_lessthink_strength() == 1.f,
             "unavailable replay discarded live KV");
        lt_path = @"/missing/lessthink.f32";
        need(ds4_lessthink_set(.5f) != NULL && ds4_session_pos(s) == short_text.len &&
             ds4_lessthink_strength() == 1.f, "missing file changed live state");
        need(ds4_e5b_set("1") && ds4_bf_set("1") &&
             ds4_session_set_directional_steering_ffn(s, 1), "steering conflict");
        need(ds4_lessthink_set(0) == NULL, "clear before changing vector");
        lt_path = [@(payload) stringByAppendingString:@".f32"];
        NSString *side = [lt_path stringByAppendingString:@".json"];
        float alt[ROW_WIDTH] = {1};
        uint8_t hash[CC_SHA256_DIGEST_LENGTH];
        char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
        CC_SHA256(alt, sizeof alt, hash); lt_hex(hex, hash);
        NSDictionary *meta = @{@"output_sha256": @(hex), @"converter_version": @1,
                               @"dtype": @"float32-le", @"shape": @[@(ROW_WIDTH)]};
        need([[NSJSONSerialization dataWithJSONObject:meta options:0 error:nil]
              writeToFile:side atomically:YES], "write test metadata");
        need([[NSData dataWithBytes:alt length:sizeof alt-1] writeToFile:lt_path atomically:YES] &&
             ds4_lessthink_set(1) != NULL, "short file accepted");
        for (int i = 0; i < 4; i++) {
            const uint32_t bad[] = {0x7fc00000u, 0x7f800000u, 0, 0xbf800000u};
            memcpy(alt, bad+i, 4);
            need([[NSData dataWithBytes:alt length:sizeof alt] writeToFile:lt_path atomically:YES],
                 "write invalid vector");
            const char *reason = ds4_lessthink_set(1);
            need(reason && strstr(reason, i < 2 ? "nonfinite" : i == 2 ? "norm" : "SHA-256"),
                 "invalid FP32 direction accepted");
        }
        alt[0] = 1;
        need([[NSData dataWithBytes:alt length:sizeof alt] writeToFile:lt_path atomically:YES] &&
             ds4_lessthink_set(1) == NULL, "enable alternate vector");
        need(load_payload(s, payload, edited_bytes) != 0, "reject changed vector");
        need(!unlink(side.fileSystemRepresentation) && !unlink(lt_path.fileSystemRepresentation),
             "remove temporary direction");
        lt_path = @(argv[2]);
        need(ds4_lessthink_set(.5f) == NULL, "set half strength");
        need(load_payload(s, payload, edited_bytes) != 0, "reject different strength payload"); problem[0] = 0;
        clear_diagnostics(); sync_text(s, &short_text);
        check_vector(lt_emb_sample[0], lt_emb_sample[1], .5f, "half-strength embedding");
        need(check_samples(.5f, 0) >= 82, "half-strength real-row samples");

        need(ds4_lessthink_set(0) == NULL, "disable after use");
        need(load_payload(s, payload, edited_bytes) != 0, "reject edited payload when disabled"); problem[0] = 0;
        clear_diagnostics(); sync_text(s, &short_text); float *stock_again = get_logits(s);
        fprintf(stderr, "off/on/off logit RMS %.9g\n", logits_rms(stock_first, stock_again));
        need(logits_rms(stock_first, stock_again) <= fmax(1e-5, 4 * stock_repeat_rms), "off/on/off changed disabled logits");
        free(stock_again);

        /* Characterize ordinary prefill/incremental spread without the edit,
         * then compare with the same sequence and expert availability on. */
        ds4_session_invalidate(s); ds4_session_invalidate(other);
        sync_text(s, &long_text); float *stock_prefill = get_logits(s);
        float *stock_incremental = incremental(other, &long_text);
        double stock_spread = logits_rms(stock_prefill, stock_incremental);
        fprintf(stderr, "stock prefill/incremental logit RMS %.9g\n", stock_spread);
        need(ds4_lessthink_set(1.f) == NULL, "re-enable for long prefill");
        clear_diagnostics(); sync_text(s, &long_text); float *edited_prefill = get_logits(s);
        // read_text does not call tile_experts at layer 39. The last two
        // tokens run through the complete short path for output logits.
        need(check_samples(1.f, 1) == 81, "tiled real-row projection samples");
        need(lt_embeddings == long_text.len, "tiled embeddings");
        for (int l = 0; l < LAYERS; l++) {
            int tiled = long_text.len - 2;
            need(lt_counts[1][LT_ATTENTION][l] == tiled, "tiled attention count");
            need(lt_counts[1][LT_FFN][l] == (l == LAYERS-1 ? 0 : tiled), "tiled FFN count");
            need(lt_counts[1][LT_VALUE][l] == (l == 1 || l == 14 ? tiled : 0), "tiled Engram count");
        }
        float *edited_incremental = incremental(other, &long_text);
        need(lt_padded == long_text.len, "padding not accounted separately");
        double edited_spread = logits_rms(edited_prefill, edited_incremental);
        fprintf(stderr, "edited prefill/incremental logit RMS %.9g\n", edited_spread);
        need(edited_spread <= fmax(1e-5, stock_spread * 4), "edited prefill/incremental exceeds stock spread");

        /* Exercise the native speculative path, then reject its suffix and
         * rebuild the retained prefix through the public rewind/sync APIs. */
        int out[DS4_VERIFY_CAP] = {0}, first = ds4_session_argmax(s), pos = ds4_session_pos(s);
        uint64_t rng = 1214;
        uint64_t attempts = prediction_count, accepted = accepted_prediction_count;
        int got = ds4_session_eval_speculative(s, first, 4, EOS, 0, 0, 1, 0, &rng,
                                                out, DS4_VERIFY_CAP, problem, sizeof problem);
        need(got > 0 && ds4_session_pos(s) > pos, "speculative target verification");
        for (int i = 0; i < 16 && (accepted_prediction_count == accepted || prediction_count - attempts == accepted_prediction_count - accepted); i++) {
            first = ds4_session_argmax(s);
            got = ds4_session_eval_speculative(s, first, 6, EOS, 0, 0, 1, 0, &rng,
                                               out, DS4_VERIFY_CAP, problem, sizeof problem);
            need(got > 0, "speculative round");
        }
        fprintf(stderr, "speculative proposed=%llu accepted=%llu\n", prediction_count - attempts, accepted_prediction_count - accepted);
        need(accepted_prediction_count > accepted && prediction_count - attempts > accepted_prediction_count - accepted, "accept and discard proposals");
        uint64_t speculative_bytes = save_payload(s, payload, SAVED_FILE_VERSION);
        need(load_payload(other, payload, speculative_bytes) == 0 &&
             ds4_session_pos(other) == ds4_session_pos(s), "restore speculative payload with next-token rule");
        ds4_session_rewind(s, pos); sync_text(s, &long_text);
        float *rewound = get_logits(s);
        fprintf(stderr, "speculative rewind logit RMS %.9g\n", logits_rms(edited_prefill, rewound));
        need(logits_rms(edited_prefill, rewound) <= fmax(1e-5, 4 * stock_spread), "speculative rewind mismatch");
        fprintf(stderr, "diagnostics padded=%llu kv_only=%llu visual=%llu replays=%llu\n",
                (unsigned long long)lt_padded, (unsigned long long)lt_kv_only,
                (unsigned long long)lt_visual, (unsigned long long)lt_replays);

        // One partial tile beyond the upper-layer window. Older rows
        // stop after KV writes at layer 20. No upper contribution exists.
        ds4_session_invalidate(s);
        while (long_text.len <= HALF_PAGE_ROWS + 4) ds4_tokens_push(&long_text, short_text.v[1]);
        clear_diagnostics(); sync_text(s, &long_text);
        need(lt_kv_only == long_text.len - 2 - HALF_PAGE_ROWS, "KV-only row accounting");
        need(lt_counts[1][LT_ATTENTION][20] == HALF_PAGE_ROWS &&
             lt_counts[1][LT_FFN][20] == HALF_PAGE_ROWS, "KV-only rows projected");
        fprintf(stderr, "window prefill rows=%d kv_only=%llu\n", long_text.len, lt_kv_only);
        ds4_session_rewind(s, 7);
        need(lt_replays > 0 && ds4_session_pos(s) == 7, "nonresident rewind replay");
        fprintf(stderr, "replayed rows=%llu\n", lt_replays);
        check_agent_prefix(e, s);
        need(ds4_lessthink_set(0) == NULL, "disable for stock agent prefix");
        check_agent_prefix(e, s);
        need(!ds4_e5b_set("on") && ds4_lessthink_set(1) && !ds4_lessthink_strength(),
             "DEFUSED must block LessThink");
        need(!ds4_bf_set("on") && ds4_e5b_strength() && ds4_bf_strength(),
             "native steering combination when LessThink is off");
        need(!ds4_e5b_set("off") && ds4_lessthink_set(1) && !ds4_lessthink_strength(),
             "Blackfrost must block LessThink");
        need(!ds4_bf_set("off"), "disable Blackfrost");
        free(rewound); free(edited_prefill); free(edited_incremental); free(stock_prefill);
        free(stock_incremental); free(edited_first); free(stock_first); free(stock_repeat);
        ds4_tokens_free(&short_text); ds4_tokens_free(&long_text);
        ds4_session_free(other); ds4_session_free(s); ds4_engine_close(e);
        need(unlink(payload) == 0, "remove scratch payload");
        puts("LessThink real-engine integration passed");
    }
    return 0;
}
