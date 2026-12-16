/* One Hy4 inference loop owns the model and the active HTTP request.
 * Use the same message parser, JSON/SSE writers and sockets as ds4-server.
 * A tool call is returned to the client. The HTTP process never runs it. */
#include "agent.h"
#include "chat.h"

/* Match the template's all-or-nothing permutation. Ambiguous, missing
 * and duplicate IDs preserve input order throughout the group. */
static const chat_msg **hy_result_order(const tool_calls *calls, const chat_msg *m, int n) {
    if (n < 2 || !calls || calls->len != n) return NULL;
    const chat_msg **order = xmalloc((size_t)n * sizeof(*order));
    rax *by_id = raxNew();
    bool ok = true;
    for (int j = 0; ok && j < n; j++) {
        char *id = m[j].tool_call_id;
        ok = id && *id && raxTryInsert(by_id, (unsigned char *)id, strlen(id), (void *)&m[j], NULL);
    }
    for (int j = 0; ok && j < n; j++) {
        char *id = calls->v[j].id;
        void *match = NULL;
        ok = id && *id && raxRemove(by_id, (unsigned char *)id, strlen(id), &match);
        order[j] = match;
    }
    raxFree(by_id);
    if (!ok) { free(order); return NULL; }
    return order;
}

static void hy_role(ds4_engine *e, ds4_tokens *ids, const char *role) {
    ds4_tokens_push(ids, HY_START);
    ds4_tokenize_text(e, role, ids);
    ds4_tokens_push(ids, HY_MIDDLE);
}

static bool hy_history_calls(ds4_engine *e, ds4_tokens *ids, const tool_calls *calls) {
    ds4_tokens_push(ids, HY_CALLS);
    for (int j = 0; j < calls->len; j++) {
        const tool_call *call = &calls->v[j];
        json_args args = {0};
        if (!json_args_parse(call->arguments, &args)) return false;
        ds4_tokens_push(ids, HY_CALL);
        ds4_tokenize_text(e, call->name, ids);
        for (int a = 0; a < args.len; a++) {
            ds4_tokens_push(ids, HY_KEY);
            ds4_tokenize_text(e, args.v[a].key, ids);
            ds4_tokens_push(ids, HY_KEY+1);
            ds4_tokens_push(ids, HY_VALUE);
            ds4_tokenize_text(e, args.v[a].value, ids);
            ds4_tokens_push(ids, HY_VALUE+1);
        }
        json_args_free(&args);
        ds4_tokens_push(ids, HY_CALL+1);
    }
    ds4_tokens_push(ids, HY_CALLS+1);
    return true;
}

static bool hy_http_render(ds4_engine *e, request *r, chat_msgs *msgs, const char *tools,
                           char *err, size_t errlen) {
    int last_user = -1;
    for (int j = 0; j < msgs->len; j++) {
        if (msgs->v[j].images.len) {
            snprintf(err, errlen, "Hy4 Flash supports text input only");
            return false;
        }
        if (!strcmp(msgs->v[j].role, "user")) last_user = j;
    }
    if (!msgs->len || !strcmp(msgs->v[msgs->len-1].role, "assistant")) {
        snprintf(err, errlen, "Provide a user or tool message to answer");
        return false;
    }
    ds4_tokens *ids = &r->prompt;
    const char *effort = hy_effort(r->think_mode);
    const bool think = strcmp(effort, "no_think") != 0;
    const bool system = !strcmp(msgs->v[0].role, "system");
    hy_role(e, ids, "system");
    if (tools) {
        ds4_tokenize_text(e, hy_tools_header, ids);
        ds4_tokenize_text(e, tools, ids);
        ds4_tokenize_text(e, "\n", ids);
        hy_tools_end(e, ids);
        if (system && *msgs->v[0].content) ds4_tokenize_text(e, "\n\n", ids);
    }
    if (system) ds4_tokenize_text(e, msgs->v[0].content, ids);
    char mode[48];
    snprintf(mode, sizeof mode, "reasoning_effort:%s", effort);
    ds4_tokens_push(ids, HY_MODE);
    ds4_tokenize_text(e, mode, ids);
    ds4_tokens_push(ids, HY_END);

    for (int i = system; i < msgs->len; i++) {
        const chat_msg *m = msgs->v + i;
        hy_role(e, ids, !strcmp(m->role, "developer") ? "system" : m->role);
        if (!strcmp(m->role, "tool")) {
            int n = 1;
            while (i+n < msgs->len && !strcmp(m[n].role, "tool")) n++;
            const chat_msg **order = hy_result_order(i ? &m[-1].calls : NULL, m, n);
            for (int j = 0; j < n; j++) {
                ds4_tokens_push(ids, HY_RESULT);
                ds4_tokenize_text(e, (order ? order[j] : &m[j])->content, ids);
                ds4_tokens_push(ids, HY_RESULT+1);
            }
            free(order);
            i += n-1;
        } else {
            if (!strcmp(m->role, "assistant")) {
                ds4_tokens_push(ids, HY_THINK);
                if (think && (tools || i > last_user) && m->reasoning)
                    ds4_tokenize_text(e, m->reasoning, ids);
                ds4_tokens_push(ids, HY_THINK+1);
            }
            ds4_tokenize_text(e, m->content, ids);
            if (m->calls.len && !hy_history_calls(e, ids, &m->calls)) {
                snprintf(err, errlen, "Expected a JSON object for tool arguments");
                return false;
            }
        }
        ds4_tokens_push(ids, HY_END);
    }
    hy_role(e, ids, "assistant");
    ds4_tokens_push(ids, HY_THINK);
    if (!think) ds4_tokens_push(ids, HY_THINK+1);
    return true;
}

static bool hy_http_calls(ds4_engine *e, const ds4_tokens *ids, int i,
                          const tool_schema_orders *orders, tool_calls *calls) {
    tool_call call = {0};
    buf args = {0};
    if (!hy_at(ids, &i, HY_CALLS)) return false;
    while (hy_at(ids, &i, HY_CALL)) {
        call.name = hy_span(e, ids, &i);
        if (!call.name || !*call.name || !tool_schema_orders_find(orders, call.name)) goto bad;
        while (hy_at(ids, &i, HY_KEY)) {
            char *key = hy_span(e, ids, &i);
            if (!key || !hy_at(ids, &i, HY_KEY+1) || !hy_at(ids, &i, HY_VALUE)) {
                free(key);
                goto bad;
            }
            char *value = hy_span(e, ids, &i);
            if (!value || !hy_at(ids, &i, HY_VALUE+1)) { free(value); free(key); goto bad; }
            bool string = qwen_param_declared_string(orders, call.name, key) ||
                          !qwen_param_value_is_json(value);
            tool_call_json_args_add(&args, key, value, string ? "true" : "false");
            free(value);
            free(key);
        }
        if (!hy_at(ids, &i, HY_CALL+1)) goto bad;
        buf object = {0};
        buf_printf(&object, "{%s}", args.ptr ? args.ptr : "");
        buf_free(&args);
        call.arguments = buf_take(&object);
        tool_calls_push(calls, call);
        call = (tool_call){0};
    }
    return calls->len && hy_at(ids, &i, HY_CALLS+1) && i == ids->len;
bad:
    tool_call_free(&call);
    buf_free(&args);
    return false;
}

typedef struct {
    server srv;
    const server_config *cfg;
    request req;
    hy4_client client;
    int fd, count, call_start;
    bool thinking, disconnected, invalid;
    char id[64];
    buf content, reasoning;
    size_t sent;
} hy_http_state;

/* A stop string or a UTF-8 code point can straddle any two draft passes.
 * Hold only that suffix. Flush a field before changing from thought to text. */
static bool hy_flush(hy_http_state *h, bool last) {
    buf *b = h->thinking ? &h->reasoning : &h->content;
    request *r = &h->req;
    size_t end = last ? b->len : stop_list_stream_safe_len(&r->stops, b->len);
    end = utf8_stream_safe_len(b->ptr, h->sent, end, false);
    if (last && end < b->len) {
        b->len = end;
        buf_puts(b, "\xef\xbf\xbd");
        end = b->len;
    }
    if (!r->stream || end <= h->sent) return true;
    char *p = b->ptr + h->sent;
    bool ok;
    if (r->kind == REQ_CHAT) {
        ok = sse_chat_delta_n(h->fd, r, h->id, h->thinking ? "reasoning_content" : "content", p, end-h->sent);
    } else {
        char keep = b->ptr[end];
        b->ptr[end] = 0;
        ok = sse_chunk(h->fd, r, h->id, p, NULL);
        b->ptr[end] = keep;
    }
    h->sent = end;
    h->disconnected = !ok;
    return ok;
}

static bool hy_http_emit(void *user, int token) {
    hy_http_state *h = user;
    if (g_stop_requested || client_socket_disconnected(h->fd)) {
        h->disconnected = true;
        return false;
    }
    int i = h->count++;
    if (h->call_start >= 0) return token != HY_CALLS+1;
    if (token == HY_THINK+1 && h->thinking) {
        if (!hy_flush(h, true)) return false;
        h->sent = 0;
        h->thinking = false;
        return true;
    }
    if (token == HY_CALLS && !h->thinking && h->req.has_tools) {
        h->call_start = i;
        return hy_flush(h, true);
    }
    if (token >= HY_START) return false;
    buf *b = h->thinking ? &h->reasoning : &h->content;
    size_t n, pos, len, from = stop_list_stream_safe_len(&h->req.stops, b->len);
    char *piece = ds4_token_text(h->srv.engine, token, &n);
    if (memchr(piece, 0, n)) h->invalid = true;
    else buf_append(b, piece, n);
    free(piece);
    if (h->invalid) return false;
    if (stop_list_find_from(&h->req.stops, b->ptr, from, &pos, &len)) {
        b->len = pos;
        b->ptr[pos] = 0;
        return false;
    }
    return !h->req.stream || hy_flush(h, false);
}

static void hy_http_finish(hy_http_state *h, const ds4_tokens *ids, const char *why) {
    request *r = &h->req;
    tool_calls calls = {0};
    if (h->disconnected || !hy_flush(h, true)) return;
    if (h->call_start >= 0) {
        if (hy_http_calls(h->srv.engine, ids, h->call_start, &r->tool_orders, &calls)) {
            assign_tool_call_ids(NULL, &calls, API_OPENAI);
            why = "tool_calls";
        } else {
            tool_calls_free(&calls);
            if (strcmp(why, "length")) h->invalid = true;
        }
    }
    if (h->invalid) {
        const char *msg = "Hy4 produced an invalid response or an incomplete tool call";
        if (r->stream) sse_error_event(h->fd, r, msg);
        else http_error(h->fd, h->srv.enable_cors, 500, msg);
    } else if (r->stream) {
        bool ok = true;
        for (int i=0; ok && i<calls.len; i++) {
            tool_call *c = &calls.v[i];
            ok = sse_chat_tool_call_start_delta(h->fd, r, h->id, i, c->id, c->name) &&
                 sse_chat_tool_call_args_delta_n(h->fd, r, h->id, i, c->arguments, strlen(c->arguments));
        }
        if (ok && sse_chunk(h->fd, r, h->id, NULL, why))
            sse_done(h->fd, r, h->id, r->prompt.len, ids->len);
    } else {
        final_response(h->fd, h->srv.enable_cors, r, h->id,
                       h->content.ptr ? h->content.ptr : "", h->reasoning.ptr,
                       &calls, why, r->prompt.len, ids->len);
    }
    tool_calls_free(&calls);
}

static void hy_http_release(hy_http_state *h) {
    if (h->fd >= 0) close(h->fd);
    h->fd = -1;
    request_free(&h->req);
    buf_free(&h->content);
    buf_free(&h->reasoning);
}

static const ds4_tokens *hy_http_next(void *user, const ds4_tokens *ids, const char *why,
                                      uint32_t *reset, hy4_feedback *feedback) {
    hy_http_state *h = user;
    server *s = &h->srv;
    if (why) {
        hy_http_finish(h, ids, why);
        hy_http_release(h);
    } else if (!g_stop_requested) {
        g_listen_fd = listen_on(h->cfg->host, h->cfg->port);
        if (g_listen_fd < 0) { perror("ds4-server: listen"); return NULL; }
        fprintf(stderr, "ds4-server: hy4-flash listening on http://%s:%d\n", h->cfg->host, h->cfg->port);
    }
    while (!g_stop_requested) {
        int fd = accept(g_listen_fd, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR) continue;
            if (!g_stop_requested) perror("ds4-server: accept");
            return NULL;
        }
        configure_client_socket(fd);
        request *r = &h->req;
        if (!client_request(s, fd, r)) { close(fd); continue; }
        h->fd = fd;
        ds4_sampling_options o = r->sampling;
        if (!r->prompt.len || r->max_tokens < 1 || r->ignore_eos ||
            !(o.temperature >= 0 && o.temperature <= 100) || !(o.min_p >= 0 && o.min_p <= 1) ||
            o.top_p != 1 || o.top_k != 0 || o.presence_penalty != 0) {
            http_error(fd, s->enable_cors, 400, "Hy4 needs a nonempty prompt and positive max_tokens. "
                       "Use temperature and min_p. Omit top_p, top_k, presence_penalty and ignore_eos.");
            hy_http_release(h);
            continue;
        }
        set_client_socket_nonblocking(fd);
        responses_random_id(h->id, sizeof h->id, r->kind == REQ_CHAT ? "chatcmpl-" : "cmpl-");
        if (r->stream && (!sse_headers(fd, s->enable_cors) ||
            (r->kind == REQ_CHAT && !sse_chunk(fd, r, h->id, NULL, NULL)))) {
            hy_http_release(h);
            continue;
        }
        h->count = 0;
        h->sent = 0;
        h->call_start = -1;
        h->thinking = r->kind == REQ_CHAT && r->prompt.v[r->prompt.len-1] == HY_THINK;
        h->invalid = h->disconnected = false;
        h->client = (hy4_client){o.temperature_set ? o.temperature : 0, o.min_p, r->seed, hy_http_emit};
        feedback->client = &h->client;
        *reset = 0;
        return &r->prompt;
    }
    return NULL;
}

static int hy_http_serve(ds4_engine *engine, const server_config *cfg) {
    static hy_http_state h;
    h.cfg = cfg;
    h.fd = -1;
    h.srv.engine = engine;
    h.srv.enable_cors = cfg->enable_cors;
    h.srv.ctx_size = cfg->ctx_size;
    h.srv.default_tokens = cfg->default_tokens;
    int rc = ds4_hy4_agent(engine, hy_http_next, &h, &h.req.max_tokens);
    if (h.fd >= 0) {
        if (h.req.stream) sse_error_event(h.fd, &h.req, "Hy4 inference failed");
        else http_error(h.fd, cfg->enable_cors, 500, "Hy4 inference failed");
    }
    hy_http_release(&h);
    if (g_listen_fd >= 0) close(g_listen_fd);
    g_listen_fd = -1;
    return rc || !g_stop_requested;
}
