/* File operations shared by all backends. Compact prompts advertise the
 * common fields. The executor also accepts native range and search options. */
typedef struct {
    const char *name, *description, *compact, *options;
    char *(*run)(agent_worker *, const agent_tool_call *);
} agent_file_tool;

static const agent_file_tool agent_file_tools[] = {
    {"list", "List a directory.", "path", "", agent_tool_list},
    {"read", "Read a text file.", "path", "start_line max_lines whole raw", agent_tool_read},
    {"more", "Continue the previous read.", "count", "", agent_tool_more},
    {"search", "Search files for literal text.", "query", "path mode glob context max_results case_sensitive", agent_tool_search},
    {"edit", "Replace a unique exact substring in a file. Read first.", "path old new", "", agent_tool_edit},
    {"write", "Write the complete content of a file.", "path content", "", agent_tool_write},
};

/* The file and its version are fixed by the invocation. A model choosing
 * the text of a patch has no reason to generate the path a second time. */
static bool agent_numbered, agent_source_last;
enum { AGENT_FILE_FIRST, AGENT_PROMPT_FIRST, AGENT_REUSE_PREFIX };
static int agent_revision;
static void agent_request_header(agent_buf *m, const char *prompt) {
    agent_buf_puts(m,"User request:\n");
    agent_buf_puts(m,prompt);
}
static const agent_file_tool agent_line_tool = {
    "edit", "Replace lines (e.g. 7 or 4-9 inclusive) with new source text without numbers. Preserve indentation. Empty new deletes lines.",
    "lines new", "", agent_tool_edit
};
static const agent_file_tool agent_focus_edit = {
    "edit", "Replace one unique, literal substring of the supplied file.",
    "old new", "", agent_tool_edit
};
static const char agent_focus_instruction[] =
    "The complete file is supplied. If a change is needed, call edit with "
    "the exact old text and its replacement. Otherwise answer directly. "
    "Follow the requested response format.";

static const agent_file_tool *agent_offered_tool(size_t i) {
    if (agent_focus_file) return i ? NULL : (agent_numbered ? &agent_line_tool : &agent_focus_edit);
    return i < sizeof agent_file_tools/sizeof *agent_file_tools ? agent_file_tools+i : NULL;
}

static const agent_file_tool *agent_find_file_tool(const char *name) {
    if (!name) return NULL;
    const agent_file_tool *tool;
    for (size_t i=0; (tool=agent_offered_tool(i)); ++i)
        if (!strcmp(name,tool->name)) return tool;
    return NULL;
}

/* The compact tool set has one namespace rooted at the worker's --chdir.
 * Do this for all six calls, including an implicit "more". Reject a link at
 * any depth, including a dangling final link on a write. This is a naming
 * rule for a trusted checkout, not isolation from concurrent filesystem edits. */
static bool agent_project_path(const char *path) {
    if (!path || !*path) return true; /* tool-specific default or error */
    char buf[PATH_MAX];
    size_t n = strlen(path);
    if (*path == '/' || n >= sizeof buf) return false;
    memcpy(buf, path, n+1);
    for (char *part = buf, *p = buf;; ++p) {
        if (*p && *p != '/') continue;
        if (p-part == 2 && part[0] == '.' && part[1] == '.') return false;
        const bool done = *p == 0;
        *p = 0;
        struct stat st;
        if (lstat(buf, &st) == 0) {
            if (S_ISLNK(st.st_mode)) return false;
        } else if (errno != ENOENT) {
            return false;
        }
        if (done) return true;
        *p = '/';
        part = p+1;
    }
}

static char *agent_project_call(agent_worker *w, const agent_tool_call *call) {
    const agent_file_tool *tool = agent_find_file_tool(call->name);
    if (!tool) return xstrdup("Tool error: only file tools are available\n");
    const char *path = tool->run == agent_tool_more ? w->files.more_path :
                       agent_tool_arg_value(call, "path");
    if (agent_focus_file) {
        if (tool->run != agent_tool_edit || (path && strcmp(path, agent_focus_file)))
            return xstrdup("Tool error: only edit on the supplied file is available\n");
        if (!agent_version_for(w,agent_focus_file,false) || !agent_project_path(agent_focus_file))
            return xstrdup("Tool error: the supplied file path changed\n");
        /* Bind the authority here even if the wire carried duplicate keys.
         * Only the two text arguments survive dispatch. */
        const char *old = agent_tool_arg_value(call, "old");
        const char *replacement = agent_tool_arg_value(call, "new");
        if (!old || !replacement) return xstrdup("Tool error: edit requires old and new\n");
        /* A numbered batch already supplies the entire observed file.
         * Replace against it directly. The transaction rechecks the
         * observed revision and all original bytes before any write. */
        if (agent_numbered && *old)
            return agent_apply_file_splice(w, agent_focus_file, old, strlen(old), 0,
                                           strlen(old), replacement, "old/new replacement");
        agent_tool_arg args[] = {
            {.name="path", .value=(char *)agent_focus_file, .is_string=true},
            {.name="old", .value=(char *)old, .is_string=true},
            {.name="new", .value=(char *)replacement, .is_string=true},
        };
        agent_tool_call edit = {.name="edit", .args=args, .argc=3, .argcap=3};
        return agent_tool_edit(w, &edit);
    }
    if (!agent_project_path(path))
        return xstrdup("Tool error: use a project-relative path without .. or symlinks. "
                       "The project root is .\n");
    return tool->run(w, call);
}

/* An alternate input representation for trusted local one-shots. Feed the
 * contents once, before the request, without inventing a prior assistant
 * turn. Only credit a read after the actual tokenized message fits.
 * The serialized worker owns this scratch between begin and finish. */
enum { AGENT_ATTACH_FILES = 4, AGENT_ATTACH_BYTES = 8192 };
static struct {
    char path[AGENT_ATTACH_FILES][256], data[AGENT_ATTACH_BYTES];
    struct stat version[AGENT_ATTACH_FILES];
    int count;
    uint16_t start[AGENT_ATTACH_BYTES+1], lines;
    bool receipt_ready;
    agent_buf message;
} g_file_snapshot;

static bool agent_snapshot_enabled(void) {
    const char *enable = getenv("DS4_M1_ATTACH_NAMED");
    return agent_focus_file || (enable && !strcmp(enable, "1"));
}

/* Optional @identifier lookup in a small flat checkout. An interrupted
 * search or two hits yield no attachment. Never choose by readdir order. */
static bool agent_symbol_file(const char *prompt,char name[256],struct stat *stamp) {
    const char *at=strchr(prompt,'@');
    if (!at || (at!=prompt && !isspace((unsigned char)at[-1])) || strchr(at+1,'@'))
        return false;
    ++at;
    size_t n=0;
    while (isalnum((unsigned char)at[n]) || at[n]=='_') ++n;
    if (!n || n>128 || (at[n] && !strchr(" \n\t(),.:?!",at[n]))) return false;
    DIR *dir=opendir(".");
    if (!dir) return false;
    int budget=64;
    size_t left=16*AGENT_ATTACH_BYTES;
    bool found=false;
    for (;;) {
        errno=0;
        struct dirent *d=readdir(dir);
        if (!d) { if (errno) found=false; break; }
        const char *path=d->d_name;
        if (*path=='.') continue;
        if (--budget<0) { found=false; break; }
        const char *ext=strrchr(path,'.');
        if (!ext || (strcmp(ext,".c") && strcmp(ext,".h") && strcmp(ext,".py") &&
                     strcmp(ext,".js") && strcmp(ext,".ts") && strcmp(ext,".rs"))) continue;
        int fd=open(path,O_RDONLY|O_CLOEXEC|O_NONBLOCK|O_NOFOLLOW);
        if (fd<0) { if (errno==ELOOP) continue; found=false; break; }
        struct stat a,b;
        char buf[AGENT_ATTACH_BYTES+1];
        bool ok=!fstat(fd,&a) && S_ISREG(a.st_mode) && a.st_size>=0 &&
                (uint64_t)a.st_size<sizeof buf && (uint64_t)a.st_size<=left &&
                pread(fd,buf,(size_t)a.st_size,0)==a.st_size &&
                !memchr(buf,0,(size_t)a.st_size) &&
                !fstat(fd,&b) && agent_same_file_version(&a,&b);
        close(fd);
        if (!ok) { found=false; break; }
        left-=(size_t)a.st_size;
        buf[a.st_size]=0;
        bool hit=false;
        const char *p=buf;
        while (*p) {
            if (!isalnum((unsigned char)*p) && *p!='_') { ++p; continue; }
            const char *start=p;
            while (isalnum((unsigned char)*p) || *p=='_') ++p;
            if ((size_t)(p-start)==n && !memcmp(start,at,n)) { hit=true; break; }
        }
        if (!hit) continue;
        if (found || strlen(path)>=256 ||
            path[strspn(path,"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")]) {
            found=false; break;
        }
        strcpy(name,path);
        *stamp=a;
        found=true;
    }
    closedir(dir);
    return found;
}

static bool agent_snapshot_current(void) {
    for (int i=0;i<g_file_snapshot.count;i++) {
        struct stat st;
        if (lstat(g_file_snapshot.path[i],&st) ||
            !agent_same_file_version(&g_file_snapshot.version[i],&st)) return false;
    }
    return true;
}

static const char *agent_snapshot_begin(const char *prompt) {
    g_file_snapshot.receipt_ready = false;
    const char *sep = " \t\n\r,;()" "\x60" "[]{}\"'";
    size_t bytes = 0;
    const char *alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.";
    if (agent_focus_file && (!*agent_focus_file || *agent_focus_file == '.' ||
            agent_focus_file[strspn(agent_focus_file,alphabet)])) return NULL;
    char match[256];
    struct stat stamp;
    if (!prompt && !agent_focus_file) return NULL;
    bool resolved=!agent_focus_file && agent_symbol_file(prompt,match,&stamp);
    for (const char *p = agent_focus_file ? agent_focus_file : resolved ? match : prompt;
         *p && g_file_snapshot.count < AGENT_ATTACH_FILES;) {
        p += strspn(p, sep);
        size_t n = strcspn(p, sep);
        const char *word = p;
        p += n;
        if (!agent_focus_file && n && word[n-1] == '.') --n;
        if ((!agent_focus_file && (n < 3 || !memchr(word,'.',n))) ||
            n >= sizeof(g_file_snapshot.path[0]) || word[0] == '.' ||
            strspn(word,alphabet) < n) continue;
        int i = 0;
        while (i < g_file_snapshot.count && (strlen(g_file_snapshot.path[i]) != n ||
               memcmp(g_file_snapshot.path[i], word, n))) ++i;
        if (i != g_file_snapshot.count) continue;
        char *name = g_file_snapshot.path[i];
        memcpy(name, word, n);
        name[n] = 0;
        int fd = open(name, O_RDONLY|O_CLOEXEC|O_NONBLOCK|O_NOFOLLOW);
        if (fd < 0) continue;
        struct stat st, after;
        char *data = g_file_snapshot.data;
        bool ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
            (!agent_focus_file || st.st_nlink == 1) &&
            (uint64_t)st.st_size <= AGENT_ATTACH_BYTES-bytes &&
            pread(fd, data, (size_t)st.st_size, 0) == st.st_size &&
            !memchr(data, 0, (size_t)st.st_size) &&
            !fstat(fd, &after) && agent_same_file_version(&st, &after);
        close(fd);
        if (!ok || (resolved && !agent_same_file_version(&stamp,&st))) continue;
        bytes += (size_t)st.st_size;
        g_file_snapshot.version[i] = st;
        g_file_snapshot.count++;
        agent_buf *m = &g_file_snapshot.message;
        if (prompt && agent_revision && i==0) {
            agent_request_header(m,prompt);
            agent_buf_puts(m,"\n\n");
        }
        agent_buf_puts(m, "Workspace file already read in full: ");
        agent_buf_puts(m, name);
        agent_buf_puts(m, "\n");
        if (!agent_numbered) agent_buf_append(m, data, (size_t)st.st_size);
        else {
            g_file_snapshot.lines=0;
            for (size_t pos=0;pos<(size_t)st.st_size;) {
                g_file_snapshot.start[g_file_snapshot.lines++]=(uint16_t)pos;
                char label[16];
                snprintf(label,sizeof label,"%u|",(unsigned)g_file_snapshot.lines);
                agent_buf_puts(m,label);
                size_t first=pos;
                while(pos<(size_t)st.st_size && data[pos++]!='\n') {}
                agent_buf_append(m,data+first,pos-first);
            }
            g_file_snapshot.start[g_file_snapshot.lines]=(uint16_t)st.st_size;
        }
        /* The focused request carries its own role boundary after the
         * numbered source. Never append an ordinary line to that payload. */
        if (agent_source_last) continue;
        const char *tight=agent_numbered?getenv("DS4_M1_TIGHT_EOF"):NULL;
        if (!tight || strcmp(tight,"1") || !st.st_size || data[st.st_size-1]!='\n')
            agent_buf_puts(m,"\n");
        agent_buf_puts(m,"End of file.\n\n");
    }
    if (!g_file_snapshot.count) return NULL;
    if (prompt && !agent_revision) agent_request_header(&g_file_snapshot.message,prompt);
    return g_file_snapshot.message.ptr;
}

static void agent_snapshot_finish(agent_worker *w, bool used) {
    /* A focused one-shot has one input and no further file attachments.
     * Its existing 8 KiB buffer remains the exact original through retries. */
    g_file_snapshot.receipt_ready = used && agent_focus_file && agent_receipt[0] &&
        g_file_snapshot.count == 1 && !strcmp(g_file_snapshot.path[0], agent_focus_file);
    if (used) {
        for (int i = 0; i < g_file_snapshot.count; ++i) {
            agent_observe(w, g_file_snapshot.path[i], &g_file_snapshot.version[i]);
            fprintf(stderr, "ds4-agent: attached %s (%lld bytes)\n", g_file_snapshot.path[i],
                    (long long)g_file_snapshot.version[i].st_size);
        }
    }
    g_file_snapshot.count = 0;
    g_file_snapshot.message.len = 0;
    if (g_file_snapshot.message.ptr) g_file_snapshot.message.ptr[0] = 0;
}

/* Compare the entire request, never just the final splice. The version
 * recorded by the worker must still own the name after the project check. */
static int agent_file_changed(agent_worker *w) {
    const agent_trial *t=&w->files.trial;
    if (!agent_focus_file || (t->trial_name ? strcmp(t->trial_name,agent_focus_file)!=0 :
                                                !g_file_snapshot.receipt_ready)) return -1;
    agent_version *v = agent_version_for(w, agent_focus_file, false);
    struct stat st;
    if (!v || lstat(agent_focus_file, &st) || !S_ISREG(st.st_mode) ||
        !agent_same_file_version(&v->stamp, &st)) return -1;
    /* A new view can supersede the first snapshot during a repair. */
    const char *original=t->trial_name ? t->base : g_file_snapshot.data;
    size_t size=t->trial_name ? t->base_len : (size_t)g_file_snapshot.version[0].st_size;
    if (st.st_size<0 || (uintmax_t)st.st_size!=size) return 1;
    int fd = open(agent_focus_file, O_RDONLY|O_CLOEXEC|O_NONBLOCK|O_NOFOLLOW);
    if (fd < 0) return -1;
    int changed = agent_bytes_differ(fd, original, size);
    struct stat end;
    bool ok = !fstat(fd, &end) && agent_same_file_version(&end, &st) &&
        !lstat(agent_focus_file, &end) && agent_same_file_version(&end, &st);
    close(fd);
    return ok ? changed : -1;
}

static int agent_checked_change(agent_worker *w) {
    const agent_trial *t=&w->files.trial;
    if (!t->trial_name) return agent_file_changed(w);
    struct stat now;
    if (!t->result || lstat(t->trial_name,&now) ||
        !agent_same_file_version(&t->tested,&now)) return -1;
    return t->result==TRIAL_CHANGED;
}

static bool agent_emit_receipt(agent_worker *w) {
    int changed = agent_checked_change(w);
    if (changed < 0) {
        fprintf(stderr,"ds4-agent: cannot confirm the checked file version\n");
        return false;
    }
    fprintf(stderr,"ds4-agent: receipt from file bytes, changed=%d. Passed the supplied check. %s\n",changed,
            !changed ? "File unchanged." : agent_review_only ? "Review the staged copy." : "Original edited.");
    return puts(agent_receipt[changed]) >= 0 && fflush(stdout) == 0;
}

/* One schema for both wire encodings. Keep the individual tokenization
 * boundaries of the Hy4 template. A schema ends in a newline. */
static char *agent_file_schema(const agent_file_tool *tool) {
    agent_buf schema={0};
    agent_buf_puts(&schema,"{\"name\": \"");
    agent_buf_puts(&schema,tool->name);
    agent_buf_puts(&schema,"\", \"description\": \"");
    agent_buf_puts(&schema,tool->description);
    agent_buf_puts(&schema,"\", \"parameters\": {\"type\": \"object\", \"properties\": {");
    for(int j=0;j<2;j++){
        if(j) agent_buf_puts(&schema,"}, \"required\": [");
        const char *p=tool->compact;
        while(*p){
            size_t n=strcspn(p," ");
            agent_buf_puts(&schema,"\"");
            agent_buf_append(&schema,p,n);
            agent_buf_puts(&schema,j?"\"":"\": {\"type\": \"string\"}");
            p+=n;
            if(*p){p++;agent_buf_puts(&schema,", ");}
        }
    }
    agent_buf_puts(&schema,"]}}\n");
    return agent_buf_take(&schema);
}
