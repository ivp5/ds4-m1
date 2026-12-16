/* Hy4 uses trained control tokens, including distinct argument delimiters.
 * Parse token IDs, never search decoded file contents for markup. */
#include "agent.h"
#include "chat.h"
/* VERDICT 12-13 (JOURNAL 08:01) Read-only boundary held. Both arms
 * missed the changed pattern. Optional user control only. */
/* A preview can read. Only the next explicit /apply can enable changes,
 * and only for that user turn, including all of its tool rounds. */
enum hy_phase { HY_DIRECT, HY_IDLE, HY_PREVIEW, HY_READY, HY_APPLY };
static const char hy_preview_suffix[]=
    " First give the requested final answer as if the task were complete."
    " This is a preview only. Do not modify files until I confirm.";
static const char hy_apply_prompt[]=
    "Proceed with the original request now, including any necessary file changes."
    " Return the requested final answer.";
typedef struct {
    agent_worker worker;
    ds4_tokens history;
    int rc, rounds, prefix_rows, remaining, fixed_call;
    unsigned proposals, replies;
    uint64_t generated;
    char read_first[256];
    unsigned long long replanned;
    FILE *resume,*log;
    bool replaying;
    enum hy_phase phase;
} hy_agent;

static void hy_text(hy_agent *a, const char *s) {
    ds4_tokenize_text(a->worker.engine, s, &a->history);
}
static void hy_id(hy_agent *a, int id) { ds4_tokens_push(&a->history,id); }
static void hy_open(hy_agent *a, const char *role) {
    hy_id(a,HY_START); hy_text(a,role); hy_id(a,HY_MIDDLE);
}
/* The shard template has four efforts. Historical assistant turns have
 * closed reasoning spans even when the next generation starts open. */
/* VERDICT 12-13 (JOURNAL 20:24): low effort hit 1024 tokens without
 * a close on the coverage task. Keep the launcher's direct default. */
static bool hy_thinking(const hy_agent *a) {
    return strcmp(hy_effort(a->worker.cfg->gen.think_mode),"no_think")!=0;
}
static void hy_assistant(hy_agent *a, bool generating) {
    hy_open(a,"assistant");
    hy_id(a,HY_THINK);
    if (!generating || !hy_thinking(a)) hy_id(a,HY_THINK+1);
}
/* No action or final text may come from inside a reasoning span. */
static int hy_visible_start(const ds4_tokens *r, bool open) {
    if (!open) return 0;
    for (int i=0;i<r->len;i++) {
        if (r->v[i]==HY_THINK+1) return i+1;
        if (r->v[i]<0 || r->v[i]>=HY_START) return -1;
    }
    return -1;
}

/* Use the same complete user/assistant pairs as the CLI. Encode prior
 * answers just like completed native no-think turns, once at startup. */
static void hy_prefix(hy_agent *a,const ds4_prompt_prefix *prefix) {
    for(size_t i=0;i<prefix->count;i++){
        const ds4_prompt_prefix_turn *t=&prefix->turns[i];
        if(t->role==DS4_PROMPT_PREFIX_ASSISTANT) hy_assistant(a,false);
        else hy_open(a,"user");
        hy_text(a,t->content);
        hy_id(a,HY_END);
    }
}
static void hy_system(hy_agent *a) {
    hy_open(a,"system");
    hy_text(a,a->worker.cfg->gen.system);
    if (agent_focus_file) { hy_text(a,"\n"); hy_text(a,agent_numbered ?
        "Use edit with lines and new. The number and | are labels only. Put all replacements in one list in ascending line order."
        : agent_focus_instruction); }
    hy_text(a,"\n\n");
    hy_text(a,hy_tools_header);
    const agent_file_tool *t;
    for (size_t i=0;(t=agent_offered_tool(i));i++) {
        if (a->worker.files.trial.trial_name && t->run==agent_tool_write) continue;
        char *s=agent_file_schema(t);
        hy_text(a,s);
        free(s);
    }
    hy_tools_end(a->worker.engine,&a->history);
    char effort[48];
    snprintf(effort,sizeof effort,"reasoning_effort:%s",hy_effort(a->worker.cfg->gen.think_mode));
    hy_id(a,HY_MODE); hy_text(a,effort); hy_id(a,HY_END);
}
/* A completed list can be closed repeatedly. Canonicalize only its terminal
 * run, before both validation and KV reuse. Never ignore a second payload. */
static ds4_tokens hy_canonical(ds4_tokens reply) {
    while (reply.len >= 2 && reply.v[reply.len-1] == HY_CALLS+1 &&
           reply.v[reply.len-2] == HY_CALLS+1) reply.len--;
    return reply;
}

/* Check the whole batch against the shared registry before dispatch.
 * Empty replacement strings are valid. Empty paths for writes are not. */
static bool hy_fields(const agent_tool_call *c, const agent_file_tool *tool) {
    int matched=0;
    const char *groups[]={tool->compact,tool->options};
    for(int group=0;group<2;group++){
        const char *fields=groups[group];
        while(*fields){
            size_t n=strcspn(fields," ");
            int j=0;
            while(j<c->argc && (strlen(c->args[j].name)!=n ||
                  memcmp(c->args[j].name,fields,n))) ++j;
            if(j<c->argc) ++matched;
            else if(!group && tool->run!=agent_tool_more && tool->run!=agent_tool_list) return false;
            fields+=n;
            if(*fields) ++fields;
        }
    }
    /* Each distinct schema key accounts for at most one argument. Unknown
     * and duplicate keys both leave a surplus, without a scan per key. */
    if(matched!=c->argc) return false;
    if(tool==&agent_line_tool)return true;
    if(tool!=&agent_focus_edit &&
       (tool->run==agent_tool_edit || tool->run==agent_tool_write || tool->run==agent_tool_read)
        && !*agent_tool_arg_value(c,"path")) return false;
    if(tool->run==agent_tool_edit && !*agent_tool_arg_value(c,"old")) return false;
    if(tool->run==agent_tool_search) {
        const char *mode=agent_tool_arg_value(c,"mode");
        if(!*agent_tool_arg_value(c,"query") ||
           (mode && strcmp(mode,"literal") && strcmp(mode,"regex"))) return false;
    }
    return true;
}

static bool hy_parse_calls(ds4_engine *e,const ds4_tokens *r,int i,agent_tool_calls *calls){
    agent_tool_call c={0};
    if(!hy_at(r,&i,HY_CALLS))return false;
    while(hy_at(r,&i,HY_CALL)){
        c.name=hy_span(e,r,&i);
        if(!c.name)goto bad;
        const agent_file_tool *tool=agent_find_file_tool(c.name);
        if(!tool) goto bad;
        while(hy_at(r,&i,HY_KEY)){
            char *key=hy_span(e,r,&i);
            if(!key || !*key ||
               !hy_at(r,&i,HY_KEY+1) || !hy_at(r,&i,HY_VALUE)){free(key);goto bad;}
            char *value=hy_span(e,r,&i);
            if(!value || !hy_at(r,&i,HY_VALUE+1)){free(key);free(value);goto bad;}
            agent_tool_take_arg(&c,key,value,false,NULL);
        }
        if(!hy_at(r,&i,HY_CALL+1) || !hy_fields(&c,tool))goto bad;
        agent_tool_calls_push(calls,&c);
    }
    return calls->len && hy_at(r,&i,HY_CALLS+1) && i==r->len;
bad:
    agent_tool_call_free(&c);return false;
}

/* Interpret every range in the single supplied revision. One list, one
 * splice. A later invalid interval cannot strand a partial edit. */
static unsigned hy_line_index(const char **p,unsigned limit){
    unsigned n=0;
    while(**p>='0' && **p<='9'){
        n=10*n+(unsigned)(*(*p)++-'0');
        if(n>limit)return 0;
    }
    return n;
}
/* An edit has exactly one inclusive interval. The opt-in ed notation
 * interprets a,b as the whole span. Disjoint edits need separate calls. */
static bool hy_span_in(const char *p, unsigned *lo, unsigned *hi,unsigned limit) {
    if (!p) return false;
    *lo=*hi=hy_line_index(&p,limit);
    if (*p=='-' || *p==',') {
        if (*p==',') {
            const char *mode=getenv("DS4_M1_EDIT_SPANS");
            if (!mode || strcmp(mode,"1")) return false;
        }
        ++p;
        *hi=hy_line_index(&p,limit);
    }
    return *lo && !*p && *hi>=*lo;
}
static bool hy_line_span(const char *p,unsigned *lo,unsigned *hi) {
    return hy_span_in(p,lo,hi,g_file_snapshot.lines);
}
static bool hy_line_batch(agent_tool_calls *calls){
    const char *old=g_file_snapshot.data;
    const uint16_t *start=g_file_snapshot.start;
    size_t pos=0,len=start[g_file_snapshot.lines];
    agent_buf dst={0};
    for(int i=0;i<calls->len;i++){
        const char *p=agent_tool_arg_value(calls->v+i,"lines");
        const char *text=agent_tool_arg_value(calls->v+i,"new");
        unsigned lo,hi;
        if(!text || !hy_line_span(p,&lo,&hi) || start[lo-1]<pos)goto invalid;
        agent_buf_append(&dst,old+pos,start[lo-1]-pos);
        pos=start[hi];
        size_t n=strlen(text);
        agent_buf_append(&dst,text,n);
        if(n && text[n-1]!='\n' && old[pos-1]=='\n')
            agent_buf_puts(&dst,pos>1 && old[pos-2]=='\r'?"\r\n":"\n");
    }
    agent_buf_append(&dst,old+pos,len-pos);
    agent_tool_call c={.name=xstrdup("edit")};
    agent_tool_call_add_arg(&c,"old",old,len,false,NULL);
    agent_tool_take_arg(&c,xstrdup("new"),agent_buf_take(&dst),false,NULL);
    agent_tool_calls_free(calls);
    agent_tool_calls_push(calls,&c);
    return true;
invalid:
    free(dst.ptr);
    return false;
}

static void hy_result(hy_agent *a, const char *result) {
    hy_open(a,"tool");
    hy_id(a,HY_RESULT);hy_text(a,result);hy_id(a,HY_RESULT+1);hy_id(a,HY_END);
}

enum { HY_PREREAD_BYTES=4096, HY_KEY_BYTES=256 };
/* VERDICT 12-13 (JOURNAL 08:11, 08:18) Search plus preview solved the
 * development pair. Both arms failed the fresh invoice task. Opt-in. */
/* A rectangular table with just one first-column value in the request
 * can be queried with an ordinary literal search. Require that no other
 * row contains the same substring. Otherwise retain the full read. */
static bool hy_table_key(int fd,size_t n,const char *prompt,char *out){
    static const char ident[]="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    char data[HY_PREREAD_BYTES+1], key[HY_KEY_BYTES]={0};
    if(!n || n>HY_PREREAD_BYTES || pread(fd,data,n,0)!=(ssize_t)n || memchr(data,0,n))return false;
    data[n]=0;
    int rows=0,matched=0,width=0;
    char *next=NULL;
    for(char *row=strtok_r(data,"\r\n",&next);row;row=strtok_r(NULL,"\r\n",&next)){
        size_t k=strspn(row,ident);
        if(!k || k>=sizeof(key) || (row[k]!=' ' && row[k]!='\t'))return false;
        int fields=1;
        const char *s=row+k;
        while(*s){
            s+=strspn(s," \t");
            if(!*s)break;
            ++fields;
            s+=strcspn(s," \t");
        }
        if(fields<2 || (width && fields!=width))return false;
        width=fields; ++rows;
        char sep=row[k];row[k]=0;
        for(const char *p=prompt;(p=strstr(p,row));p+=k){
            if(p>prompt && (strchr(ident,p[-1]) || p[-1]=='.'))continue;
            if(p[k] && (strchr(ident,p[k]) || (p[k]=='.' && p[k+1] && strchr(ident,p[k+1]))))continue;
            if(*key && strcmp(key,row))return false;
            memcpy(key,row,k+1);
            ++matched;break;
        }
        row[k]=sep;
    }
    if(!matched || matched==rows || matched>=50)return false;
    int hits=0;
    for(char *s=data;s<data+n;s+=strlen(s)+1)if(strstr(s,key))++hits;
    if(hits!=matched)return false;
    strcpy(out,key);
    return true;
}

static void hy_argument(hy_agent *a,const char *name,const char *value){
    hy_id(a,HY_KEY);hy_text(a,name);hy_id(a,HY_KEY+1);
    hy_id(a,HY_VALUE);hy_text(a,value);hy_id(a,HY_VALUE+1);
}

/* Opt-in read-ahead for trusted requests. Only literal, non-hidden
 * basenames in cwd. Use the same observation bytes as a read or search.
 * No state or partially encoded messages survive a context-budget miss. */
/* VERDICT 12-13 (JOURNAL 07:11, 07:18) Saved three calls on a guard
 * repair. Both arms failed the binary-format task. Keep opt-in. */
static void hy_named_reads(hy_agent *a, const char *prompt) {
    const char *opt=getenv("DS4_M1_NAMED_READS");
    const char *keys=getenv("DS4_M1_KEYED_READS");
    bool manual=a->read_first[0]!=0;
    bool keyed=!manual && keys && !strcmp(keys,"1");
    if (manual) prompt=a->read_first;
    else if(!keyed && (!opt || strcmp(opt,"1"))) return;
    enum { MAX_FILES=4, MAX_BYTES=HY_PREREAD_BYTES, MAX_TOKENS=512 };
    char names[MAX_FILES][256], *result[MAX_FILES];
    struct stat observed[MAX_FILES];
    char query[MAX_FILES][HY_KEY_BYTES]={{0}};
    int count=0, bytes=0;
    bool sent=false;
    const char *sep=" \t\n\r,;()`[]{}\"'";
    for(const char *p=prompt;*p;){
        p+=strspn(p,sep);
        size_t len=strcspn(p,sep);
        const char *word=p;
        p+=len;
        if(len && word[len-1]=='.') --len;
        if(len<3 || len>=sizeof(names[0]) || word[0]=='.' || !memchr(word,'.',len)) continue;
        if(strspn(word,"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")<len) continue;
        int i=0;
        while(i<count && (strlen(names[i])!=len || memcmp(word,names[i],len))) ++i;
        if(i<count) continue;
        if(count==MAX_FILES) goto done;
        memcpy(names[count],word,len);
        names[count][len]=0;
        int fd=open(names[count],O_RDONLY|O_CLOEXEC|O_NONBLOCK|O_NOFOLLOW);
        if(fd<0) continue;
        struct stat st;
        if(fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size>MAX_BYTES-bytes){
            close(fd);continue;
        }
        FILE *fp=fdopen(fd,"rb");
        if(!fp){close(fd);continue;}
        char *s;
        if(keyed && hy_table_key(fd,st.st_size,prompt,query[count])){
            agent_search_ctx ctx={.query=query[count],.case_sensitive=true,
                                  .max_results=50,.out={.limit=AGENT_TOOL_MAX_BYTES}};
            agent_search_stream(&ctx,names[count],fp);
            s=agent_search_take(&ctx);
            if(ctx.skipped || ctx.results>=ctx.max_results){free(s);goto done;}
        }else{
            s=agent_read_stream(fp,&a->worker,names[count],1,INT_MAX,true,false,false,0,false);
        }
        if(!strncmp(s,"Tool error:",11)){query[count][0]=0;free(s);continue;}
        bytes+=(int)st.st_size;
        observed[count]=st;
        result[count++]=s;
    }
    if(count){
        int base=a->history.len;
        hy_assistant(a,false);
        hy_id(a,HY_CALLS);
        for(int i=0;i<count;i++){
            hy_id(a,HY_CALL);hy_text(a,*query[i]?"search":"read");
            if(*query[i])hy_argument(a,"query",query[i]);
            hy_argument(a,"path",names[i]);
            hy_id(a,HY_CALL+1);
        }
        hy_id(a,HY_CALLS+1);hy_id(a,HY_END);
        for(int i=0;i<count;i++)hy_result(a,result[i]);
        int extra=a->history.len-base;
        if(extra>MAX_TOKENS || agent_worker_effective_ctx_size(&a->worker)-a->history.len<MAX_TOKENS){
            a->history.len=base;
        }else{
            sent=true;
            agent_worker_set_more(&a->worker,NULL,0,false);
            for(int i=0;i<count;i++)agent_observe(&a->worker,names[i],&observed[i]);
            for(int i=0;i<count;i++)fprintf(stderr,"ds4-agent: pre-read %s%s%s\n",
                names[i],*query[i]?" search ":"",query[i]);
        }
    }
done:
    if (manual) {
        if (!sent) fprintf(stderr,"ds4-agent: could not pre-read %s, sending request without attachment\n",prompt);
        a->read_first[0]=0;
    }
    for(int i=0;i<count;i++) free(result[i]);
}

/* Within a focused turn the last byte before the role delimiter belongs
 * to the file. The check names this exact revision. Its witness is optional
 * if the compulsory source and response reserve consume the context. */
static void hy_source(hy_agent *a, const char *file, const char *witness, bool first_request) {
    int first=a->history.len;
    if (*witness) {
        hy_text(a,"Test on this staged file:\n"); hy_text(a,witness); hy_text(a,"\n\n");
    }
    int src=a->history.len;
    hy_text(a,file);
    if (first_request && src>first && a->history.len+1>agent_worker_effective_ctx_size(&a->worker)-512) {
        memmove(a->history.v+first,a->history.v+src,(a->history.len-src)*sizeof(*a->history.v));
        a->history.len-=src-first;
    }
}

static bool hy_request(hy_agent *a,const char *prompt) {
    char *full=NULL;
    if(a->phase!=HY_DIRECT){
        if(!strcmp(prompt,"/apply")){
            if(a->phase!=HY_READY)return false;
            a->phase=HY_APPLY;
            prompt=hy_apply_prompt;
            fprintf(stderr,"ds4-agent: applying request\n");
        }else{
            a->phase=HY_PREVIEW;
            agent_buf b={0};
            agent_buf_puts(&b,prompt);
            agent_buf_puts(&b,hy_preview_suffix);
            full=agent_buf_take(&b);
            fprintf(stderr,"ds4-agent: read-only preview\n");
        }
    }
    a->rounds=0;
    if (!a->worker.cfg->gen.prompt) {
        a->worker.check_retried=false;
        a->worker.files.trial.early=false;
        a->proposals=0;
    }
    a->remaining=a->worker.cfg->gen.n_predict;
    hy_open(a,"user");
    const char *snapshot=a->phase==HY_DIRECT && a->worker.cfg->non_interactive &&
        (!a->worker.cfg->check_edits || agent_focus_file) && agent_snapshot_enabled()
        ? agent_snapshot_begin(agent_source_last ? NULL : prompt) : NULL;
    bool attached=false;
    if(snapshot){
        const int before=a->history.len;
        if (agent_source_last) {
            hy_text(a,"User request:\n"); hy_text(a,prompt); hy_text(a,"\n\n");
            hy_source(a,snapshot,a->worker.files.trial.witness,true);
        } else hy_text(a,snapshot);
        attached=a->history.len+1<=agent_worker_effective_ctx_size(&a->worker)-512 &&
                 agent_snapshot_current();
        agent_snapshot_finish(&a->worker,attached);
        if(!attached)a->history.len=before;
    }
    if(agent_focus_file && !attached){
        fprintf(stderr,"ds4-agent: --focus needs one local non-linked text file up to 8192 bytes that fits the context\n");
        free(full);
        return false;
    }
    if(!attached)hy_text(a,full?full:prompt);
    const agent_trial *trial=&a->worker.files.trial;
    if (!agent_trial_evidence_current(trial)) {
        fprintf(stderr,"ds4-agent: staged file changed after initial test\n");
        free(full);
        return false;
    }
    if (trial->witness[0] && !agent_source_last) {
        const int before=a->history.len;
        if (agent_focus_file) hy_text(a,"\n\nTest on this staged file:\n");
        else {
            hy_text(a,"\n\nTest on staged file ");
            hy_text(a,trial->trial_name);
            hy_text(a,":\n");
        }
        hy_text(a,trial->witness);
        /* The original request and reply reserve take precedence. */
        if (a->history.len+1>agent_worker_effective_ctx_size(&a->worker)-512)
            a->history.len=before;
    }
    hy_id(a,HY_END);
    free(full);
    if(!attached)hy_named_reads(a,prompt);
    return true;
}

static bool hy_permitted(enum hy_phase phase,const agent_tool_calls *calls){
    if(phase==HY_DIRECT || phase==HY_APPLY)return true;
    for(int i=0;i<calls->len;i++){
        const agent_file_tool *t=agent_find_file_tool(calls->v[i].name);
        if(!t || (t->run!=agent_tool_read && t->run!=agent_tool_list &&
                  t->run!=agent_tool_more && t->run!=agent_tool_search))return false;
    }
    return true;
}

/* VERDICT 12-13 (JOURNAL 07:16) Two resets matched cold IDs and disk
 * effects. No ring eviction occurred in those replays. */
static void hy_clear(hy_agent *a, uint32_t *reset) {
    a->history.len=a->prefix_rows;
    *reset=(uint32_t)a->prefix_rows;
    a->rounds=0;
    if(a->phase!=HY_DIRECT)a->phase=HY_IDLE;
    agent_clear_versions(&a->worker);
}

/* Interpret interactive control lines before any prompt or tool construction.
 * A model can imitate a confirmation even when no session action took place. */
static bool hy_read_request(hy_agent *a, FILE *in, char **line, uint32_t *reset) {
    size_t size=0;
    for (;;) {
        if (isatty(fileno(in))) fputs("> ",stderr);
        if (getline(line,&size,in)<0) return false;
        char *s=*line + strspn(*line," \t");
        s[strcspn(s,"\r\n")]=0;
        if (!*s) continue;
        if (*s!='/') return true;
        size_t n=strlen(s);
        while (n && isspace((unsigned char)s[n-1])) s[--n]=0;
        if (!strcmp(s,"/quit") || !strcmp(s,"/exit")) return false;
        if (!strncmp(s,"/read ",6)) {
            const char *name=s+6;
            size_t k=strcspn(name," \t");
            if (k<3 || k>=sizeof a->read_first || *name=='.' || name[k-1]=='.' ||
                !memchr(name,'.',k) || k>strspn(name,"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") ||
                !name[k]) {
                fputs("ds4-agent: use /read FILE.ext REQUEST with one local filename\n",stderr);
                continue;
            }
            memcpy(a->read_first,name,k);
            a->read_first[k]=0;
            memmove(*line,s+1,n);
            (*line)[0]='R';
            return true;
        }
        if (!strcmp(s,"/new") || !strcmp(s,"/clear")) {
            hy_clear(a,reset);
            fprintf(stderr,"ds4-agent: cleared history, %d startup tokens in the prompt (see hy4 serve for actual reuse)\n",a->prefix_rows);
        } else if (!strcmp(s,"/apply") && a->phase==HY_READY) {
            if (s!=*line) memmove(*line,s,n+1);
            return true;
        } else if (!strcmp(s,"/help")) fputs(hy_controls,stderr);
        else fputs("ds4-agent: unavailable command, see /help. No request sent.\n",stderr);
    }
}

static bool hy_trial_paths(const hy_agent *a, const agent_tool_calls *calls) {
    if (!a->worker.files.trial.trial_name) return true;
    for (int i=0;i<calls->len;i++) {
        const agent_tool_call *c=&calls->v[i];
        if (!strcmp(c->name,"write")) return false;
        const char *path=agent_tool_arg_value(c,"path");
        if (!path || !*path) continue;
        while (!strncmp(path,"./",2)) path+=2;
        if (!strcmp(path,a->worker.files.trial.trial_name)) continue;
        if ((!*path || !strcmp(path,".")) && (!strcmp(c->name,"list") || !strcmp(c->name,"search"))) continue;
        return false;
    }
    return true;
}

static int hy_checked_answer(hy_agent *a, char feedback[1280]) {
    return agent_check_trial(&a->worker,feedback,AGENT_FINAL);
}

/* One observation per changed batch, even if multiple edits are needed to
 * produce a syntactically complete file. Stale or failed tools do not spend
 * a test. The user chooses a deterministic test of this file alone. */
static bool hy_edit_receipt(hy_agent *a, char **res) {
    struct stat current;
    if (lstat(a->worker.files.trial.trial_name,&current)) return false;
    if (agent_same_file_version(&a->worker.files.trial.tested,&current)) return true;
    char detail[1280];
    if (agent_check_trial(&a->worker,detail,AGENT_EDITED)<0) return false;
    agent_buf out={0};
    agent_buf_puts(&out,*res);
    agent_buf_puts(&out,"\nTest after this batch:\n");
    agent_buf_puts(&out,a->worker.files.trial.witness);
    free(*res);
    *res=agent_buf_take(&out);
    return true;
}

/* Opt in only after the caller's initial test required a repair.
 * The model owns every argument value. A fixed prefix is prefill, not
 * a second copy inserted during parsing or billed as a sampled answer. */
static bool hy_start_edit(hy_agent *a,const char *range) {
    const char *mode=getenv("DS4_M1_EDIT_FIRST");
    const agent_config *c=a->worker.cfg;
    if (!mode || strcmp(mode,"1") || !agent_focus_file || !c->if_passing ||
        !c->finish_on_check || !c->non_interactive || a->phase!=HY_DIRECT ||
        !c->gen.prompt || (hy_thinking(a) &&
            (!a->history.len || a->history.v[a->history.len-1]!=HY_THINK+1))) return true;
    int before=a->history.len;
    hy_id(a,HY_CALLS);hy_id(a,HY_CALL);hy_text(a,"edit");
    hy_id(a,HY_KEY);hy_text(a,agent_numbered?"lines":"old");
    hy_id(a,HY_KEY+1);hy_id(a,HY_VALUE);
    if (range && *range) {
        unsigned lo,hi;
        if (!hy_line_span(range,&lo,&hi)) {
            fprintf(stderr,"ds4-agent: initial edit outside supplied revision\n");
            a->history.len=before;
            return false;
        }
        hy_text(a,range);hy_id(a,HY_VALUE+1);
        hy_id(a,HY_KEY);hy_text(a,"new");hy_id(a,HY_KEY+1);hy_id(a,HY_VALUE);
    }
    a->fixed_call=a->history.len-before;
    fprintf(stderr,"ds4-agent: prefilled %d edit tokens\n",a->fixed_call);
    return true;
}
/* Identify an interval by the two byte strings OUTSIDE it. The first
 * line is fixed by the prefix and the last by the length of the suffix.
 * A missing boundary (including an empty replacement) grants no address.
 * The checked snapshot already has a line index. */
static bool hy_rebind(const agent_trial *t,char range[32]) {
    const char *mode=getenv("DS4_M1_EDIT_TAIL");
    const char *p=getenv("DS4_M1_EDIT_RANGE");
    if ((mode && strcmp(mode,"1")) || !agent_numbered || !p || !t->base ||
        !t->trial_name || !g_file_snapshot.receipt_ready) return false;
    unsigned lo,last;
    if (!hy_span_in(p,&lo,&last,UINT16_MAX) || lo>g_file_snapshot.lines) return false;
    const uint16_t *index=g_file_snapshot.start;
    const char *now=g_file_snapshot.data;
    const size_t first=index[lo-1],n=index[g_file_snapshot.lines];
    if (first>=t->base_len || memcmp(t->base,now,first)) return false;
    size_t end=first;
    for (unsigned row=lo;row<=last;row++) {
        if (end>=t->base_len) return false;
        const char *lf=memchr(t->base+end,'\n',t->base_len-end);
        end=lf ? (size_t)(lf-t->base)+1 : t->base_len;
    }
    const size_t suffix=t->base_len-end;
    if (suffix>=n-first) return false;
    unsigned hi=g_file_snapshot.lines;
    if (suffix) {
        if (mode) return false; /* Explicit EDIT_TAIL requires the end of the file. */
        unsigned left=lo;
        while (left<hi) {
            unsigned mid=left+(hi-left)/2;
            if (index[mid]<n-suffix) left=mid+1;
            else hi=mid;
        }
        if (index[hi]!=n-suffix || memcmp(t->base+end,now+index[hi],suffix)) return false;
    }
    if (hi==lo) snprintf(range,32,"%u",lo);
    else snprintf(range,32,"%u-%u",lo,hi);
    return true;
}

static bool hy_begin_edit(hy_agent *a) {
    if (!agent_numbered) return hy_start_edit(a,NULL);
    if (!a->worker.files.revisions) return hy_start_edit(a,getenv("DS4_M1_EDIT_RANGE"));
    char range[32];
    return hy_start_edit(a,hy_rebind(&a->worker.files.trial,range) ? range : NULL);
}

/* After a checked failure the row supplied by the caller belongs to an
 * earlier revision. If that suffix still has a unique address, give the
 * model the entire interval and ask for its replacement directly. */
static bool hy_prefill_replacement(hy_agent *a,const char *range) {
    bool close=hy_thinking(a);
    int before=a->history.len;
    if (close) hy_id(a,HY_THINK+1);
    if (!hy_start_edit(a,range)) return false;
    if (!a->fixed_call) { a->history.len=before; return true; }
    a->fixed_call+=close;
    fprintf(stderr,"ds4-agent: revised span %s\n",range);
    return true;
}

static bool hy_rewrite(hy_agent *a) {
    char range[32];
    return !hy_rebind(&a->worker.files.trial,range) || hy_prefill_replacement(a,range);
}

/* An edit is an observation in the same conversation. Its result
 * belongs to the exact revision inspected by the checker. No task text
 * or previous assistant call has to be rendered a second time. */
static int hy_observe_edit(hy_agent *a) {
    const agent_trial *t=&a->worker.files.trial;
    if (!agent_focus_file || !t->trial_name || !t->witness[0]) return 0;
    int n=a->history.len;
    const char *s=agent_snapshot_begin(NULL);
    bool current=s && agent_same_file_version(&t->tip,&g_file_snapshot.version[0]);
    if (current) {
        hy_open(a,"tool");hy_id(a,HY_RESULT);
        if (agent_source_last) hy_source(a,s,t->witness,false);
        else { hy_text(a,s); hy_text(a,"Test on this staged file:\n");hy_text(a,t->witness); }
        hy_id(a,HY_RESULT+1);hy_id(a,HY_END);
        current=agent_snapshot_current();
    }
    bool fits=a->history.len<=agent_worker_effective_ctx_size(&a->worker)-512;
    agent_snapshot_finish(&a->worker,current && fits);
    if (!current || !fits) a->history.len=n;
    return !current ? -1 : fits;
}

/* A retry can discard the rejected text. Keep the actual failed file for
 * the splice and the stale-version check. Only hide a caller-owned suffix
 * whose boundaries can be reconstructed independently of the model. */
static int hy_rebuild_prompt(hy_agent *a) {
    agent_trial *t=&a->worker.files.trial;
    if (!agent_focus_file || !t->trial_name || !t->witness[0]) return 0;
    const char *snapshot=agent_snapshot_begin(NULL);
    bool current=snapshot && agent_same_file_version(&t->tip,&g_file_snapshot.version[0])
                          && agent_snapshot_current();
    agent_snapshot_finish(&a->worker,current);
    if (!current) return -1;
    char range[32];
    unsigned lo,hi;
    if (!hy_rebind(t,range) || !hy_line_span(range,&lo,&hi) || hi!=g_file_snapshot.lines) return 0;
    a->history.len=a->prefix_rows;
    hy_open(a,"user");
    hy_text(a,a->worker.cfg->gen.prompt);
    hy_text(a,"\n\nThe previous implementation failed. Write a fresh replacement for lines ");
    hy_text(a,range);
    hy_text(a,". The failed body is omitted. Preserve this file prefix:\n");
    size_t n=g_file_snapshot.start[lo-1];
    if (n) {
        char *prefix=g_file_snapshot.data;
        char boundary=prefix[n];
        prefix[n]=0;
        hy_text(a,prefix);
        prefix[n]=boundary;
    }
    hy_text(a,"\nObserved failure:\n");
    hy_text(a,t->witness);
    hy_id(a,HY_END);
    fprintf(stderr,"ds4-agent: rebuilding %s from the task and observed failure\n",range);
    return 1;
}

/* After a failed checked edit, retry from the exact tested revision.
 * The trial's original, command limits and measured work survive the reset. */
static bool hy_reconsider(hy_agent *a,uint32_t *reset) {
    const bool cycle=a->worker.files.repeated;
    const char *flow=cycle ? NULL : getenv("DS4_M1_TOOL_HISTORY");
    if (flow && (!strcmp(flow,"3") || !strcmp(flow,"4"))) {
        int seen=hy_rebuild_prompt(a);
        if (seen<0) return false;
        if (seen) {
            *reset=UINT32_MAX;
            hy_assistant(a,true);
            return hy_rewrite(a);
        }
    }
    if (flow && (!strcmp(flow,"1") || !strcmp(flow,"2"))) {
        int seen=hy_observe_edit(a);
        if (seen<0) { fprintf(stderr,"ds4-agent: failed to bind checked revision\n");return false; }
        if (seen) {
            *reset=UINT32_MAX;
            fprintf(stderr,"ds4-agent: appended checked observation at %d rows\n",a->history.len);
            hy_assistant(a,true);
            return hy_rewrite(a);
        }
        fprintf(stderr,"ds4-agent: compacting to last checked revision\n");
    }
    const int left=a->remaining, rounds=a->rounds;
    a->history.len=a->prefix_rows;
    *reset=(uint32_t)a->prefix_rows;
    /* Same trial. The worker compares every retained ID, rechecks the
     * attention ring and feeds the final prompt token again. /clear and
     * new requests keep their own independent reset boundaries. */
    if (agent_revision==AGENT_REUSE_PREFIX) *reset=UINT32_MAX;
    bool ok=hy_request(a,a->worker.cfg->gen.prompt);
    a->remaining=left;
    a->rounds=rounds;
    if (!ok) return false;
    hy_assistant(a,true);
    /* One fresh reasoning turn, charged to the original budget. */
    return cycle ? hy_begin_edit(a) : hy_rewrite(a);
}

/* An accepted edit that changes no bytes cannot invalidate a failed
 * check. In a focused, numbered trial give the model one new action on
 * this revision, replacing the caller's current interval in full. Only
 * an unrestricted file may expand to the whole file. No silent deletion,
 * new test, or generation-budget reset. */
static int hy_replan_unchanged(hy_agent *a) {
    agent_worker *w=&a->worker;
    const agent_trial *t=&w->files.trial;
    const char *mode=getenv("DS4_M1_REPLAN_NOOP");
    if (!mode || strcmp(mode,"1") || !agent_numbered || !agent_focus_file ||
        !t->trial_name || !*t->witness || t->tool_failed || t->passing_copy ||
        !w->cfg->finish_on_check || a->phase!=HY_DIRECT) return 0;
    if (!agent_trial_evidence_current(t)) return -1;
    if (a->replanned==w->files.revisions+1) {
        fprintf(stderr,"ds4-agent: replacement left checked failure unchanged\n");
        return -1;
    }
    int n=a->history.len;
    int state=hy_observe_edit(a);
    if (state<=0) return state;
    char range[32];
    if (getenv("DS4_M1_EDIT_RANGE")) {
        if (!hy_rebind(t,range)) { a->history.len=n; return 0; }
    } else {
        if (!g_file_snapshot.lines) { a->history.len=n; return 0; }
        snprintf(range,sizeof range,"1-%u",(unsigned)g_file_snapshot.lines);
    }
    hy_assistant(a,true);
    if (!hy_prefill_replacement(a,range)) return -1;
    if (!a->fixed_call) { a->history.len=n; return 0; }
    a->replanned=w->files.revisions+1;
    fprintf(stderr,"ds4-agent: unchanged failed revision, replacing %s\n",range);
    return 1;
}

static ds4_tokens hy_remember(hy_agent *a,ds4_tokens reply){
    ds4_tokens r=hy_canonical(reply);
    int start=a->history.len-a->fixed_call;
    agent_tokens_append_range(&a->history,&r,0,r.len);
    hy_id(a,HY_END);
    a->fixed_call=0;
    return (ds4_tokens){.v=a->history.v+start,.len=a->history.len-1-start};
}

static const ds4_tokens *hy_turn(void *user,const ds4_tokens *reply,const char *finish,uint32_t *reset){
    hy_agent *a=user;
    agent_worker *w=&a->worker;
    bool ask=true;
    if (finish && !a->replaying && getenv("DS4_HY4_TRACE")) {
        fprintf(stderr,"Hy4 response IDs:");
        for (int j=0;j<reply->len;j++) fprintf(stderr," %d",reply->v[j]);
        fputc('\n',stderr);
    }
    if(!finish){
        if(w->cfg->chdir_path && chdir(w->cfg->chdir_path)){
            perror("ds4-agent: --chdir");a->rc=1;return NULL;
        }
        if(w->cfg->trial_file && !a->worker.files.trial.trial_name && !agent_trial_start(&a->worker)){a->rc=1;return NULL;}
        const char *opt=getenv("DS4_M1_PREVIEW");
        if(opt && !strcmp(opt,"1"))a->phase=HY_IDLE;
        hy_system(a);
        hy_prefix(a,&w->cfg->gen.prefix);
        a->prefix_rows=a->history.len;
        *reset=(uint32_t)a->prefix_rows;
    }else if(!strcmp(finish,"thought")){
        /* One assistant turn, two decoder calls. The thought belongs in
         * history exactly once. Check the span before attaching an action. */
        if (!hy_thinking(a) || !reply->len || hy_visible_start(reply,true)!=reply->len) {
            fprintf(stderr,"ds4-agent: invalid reasoning handoff\n");
            a->rc=1;return NULL;
        }
        agent_tokens_append_range(&a->history,reply,0,reply->len);
        if(!hy_begin_edit(a) || !a->fixed_call) {
            fprintf(stderr,"ds4-agent: reasoning handoff needs a directed edit\n");
            a->rc=1;return NULL;
        }
        a->fixed_call+=reply->len;
        *reset=UINT32_MAX;
        return &a->history;
    }else{
        if(strcmp(finish,"stop")){
            fprintf(stderr,"ds4-agent: incomplete response (%s), no tools executed this turn\n",finish);
            a->rc=1;return NULL;
        }
        ds4_tokens canonical=hy_remember(a,*reply);
        reply=&canonical;
        int i=hy_visible_start(reply,hy_thinking(a));
        if (i<0) {
            fprintf(stderr,"ds4-agent: invalid or incomplete reasoning span, no tools executed\n");
            a->rc=1;return NULL;
        }
        if (i) fprintf(stderr,"ds4-agent: reasoning tokens %d\n",i-1);
        const int visible=i;
        char *text=hy_span(w->engine,reply,&i);
        if(!text){a->rc=1;return NULL;}
        if(i<reply->len){
            agent_tool_calls calls={0};
            if(!hy_parse_calls(w->engine,reply,i,&calls) || ++a->rounds>16){
                fprintf(stderr,"ds4-agent: invalid or excess tool request at token %d\n",i);
                agent_tool_calls_free(&calls); free(text);a->rc=1;return NULL;
            }
            if(!hy_trial_paths(a,&calls)){
                fprintf(stderr,"ds4-agent: trial accepts only reads and exact edits on the staged file, no tools executed this turn\n");
                agent_tool_calls_free(&calls); free(text);a->rc=1;return NULL;
            }
            if(!hy_permitted(a->phase,&calls)){
                fprintf(stderr,"ds4-agent: rejected write during preview, no tools executed this turn\n");
                agent_tool_calls_free(&calls); free(text);a->rc=1;return NULL;
            }
            /* One proposed batch consumes one attempt. An invalid interval or
             * an identical replacement cannot buy a free extra proposal. */
            for (int j=0;j<calls.len;j++) if (!strcmp(calls.v[j].name,"edit")) {
                a->proposals++;
                break;
            }
            /* Re-encode an executed assistant turn as in hy_assistant(false).
             * The raw reply and its budget have already been charged. Parsed
             * calls own their strings. Keep both delimiters, the visible
             * response, and the single HY_END that follows this view. */
            const char *history=getenv("DS4_M1_TOOL_HISTORY");
            if (visible>1 && agent_focus_file && history && !strcmp(history,"2")) {
                int skip=visible-1;
                memmove(canonical.v,canonical.v+skip,(canonical.len-skip+1)*sizeof(*canonical.v));
                a->history.len-=skip;
                fprintf(stderr,"ds4-agent: elided %d prior reasoning tokens\n",skip);
            }
            if(*text)fprintf(stderr,"%s\n",text);
            free(text);
            if(agent_numbered && !hy_line_batch(&calls)){
                agent_tool_calls_free(&calls);
                char msg[192];
                snprintf(msg,sizeof msg,"Tool error: use a line like 2 or one inclusive span like 2-4 within 1-%u. "
                         "Use separate calls in ascending order without overlap. No changes made.",
                         (unsigned)g_file_snapshot.lines);
                hy_result(a,msg);
                hy_assistant(a,true);
                return &a->history;
            }
            ask=false;
            bool editing=false;
            const unsigned long long before=w->files.revisions;
            w->files.trial.tool_failed=false;
            for(int j=0;j<calls.len;j++){
                agent_tool_call *c=&calls.v[j];
                if(!strcmp(c->name,"edit"))editing=true;
                const char *path=agent_tool_arg_value(c,"path");
                fprintf(stderr,"ds4-agent: %s %s\n",c->name,path?path:"");
                char *res=agent_project_call(w,c);
                if (!strncmp(res,"Tool error:",11)) w->files.trial.tool_failed=true;
                if (w->cfg->finish_on_check && j+1==calls.len) {
                    char detail[1280]={0};
                    if (!j && editing && before==w->files.revisions) {
                        int next=hy_replan_unchanged(a);
                        if (next) {
                            free(res);
                            agent_tool_calls_free(&calls);
                            if (next<0) { a->rc=1; return NULL; }
                            return &a->history;
                        }
                    }
                    int done=agent_check_batch(w,before,detail);
                    if (done>0 && !w->cfg->gen.prompt) {
                        /* Keep the actual tool result and the host's receipt
                         * in history. No staged release or second check. */
                        hy_result(a,res);
                        free(res);
                        hy_assistant(a,false);
                        hy_text(a,"Project check passed.");
                        hy_id(a,HY_END);
                        puts("Project check passed.");
                        fflush(stdout);
                        ask=true;
                        break;
                    }
                    if (done) {
                        free(res);
                        agent_tool_calls_free(&calls);
                        if (a->replaying || done<0 || hy_checked_answer(a,detail) || !agent_emit_receipt(w)) a->rc=1;
                        return NULL;
                    }
                    const char *restart=getenv("DS4_M1_RECONSIDER");
                    if (*detail && agent_focus_file && w->cfg->gen.prompt && (agent_numbered || (restart && !strcmp(restart,"1")))) {
                        free(res);
                        agent_tool_calls_free(&calls);
                        if (!hy_reconsider(a,reset)) { a->rc=1; return NULL; }
                        fprintf(stderr,"ds4-agent: reconsidering the current tested revision, %d tokens left\n",a->remaining);
                        return &a->history;
                    }
                    if (*detail) {
                        agent_buf b={0};
                        agent_buf_puts(&b,res);
                        agent_buf_puts(&b,"\n");
                        agent_buf_puts(&b,detail);
                        free(res);
                        res=agent_buf_take(&b);
                    }
                }
                if(getenv("DS4_HY4_TRACE"))
                    fprintf(stderr,"ds4-agent: file revisions %llu result bytes %zu\n",
                            w->files.revisions,strlen(res));
                if(w->cfg->check_edits && editing && j+1==calls.len && !hy_edit_receipt(a,&res)){
                    free(res);agent_tool_calls_free(&calls);a->rc=1;return NULL;
                }
                hy_result(a,res);
                free(res);
            }
            agent_tool_calls_free(&calls);
        }else{
            if(a->replaying){ free(text);a->rc=1;return NULL; }
            if(w->cfg->check_path){
                char feedback[1280];
                int check=hy_checked_answer(a,feedback);
                if(check){
                    fprintf(stderr,"ds4-agent: withheld reply: %s\n",text);
                    free(text);
                    if(check<0){a->rc=1;return NULL;}
                    hy_open(a,"user");hy_text(a,feedback);hy_id(a,HY_END);
                    hy_assistant(a,true);
                    return &a->history;
                }
            }
            if (agent_receipt[0]) {
                fprintf(stderr,"ds4-agent: model reply: %s\n",text);
                free(text);
                if (!agent_emit_receipt(w)) a->rc=1;
                return NULL;
            }
            puts(text);fflush(stdout);free(text);
            if(a->phase==HY_PREVIEW){
                a->phase=HY_READY;
                if(!w->cfg->gen.prompt)fprintf(stderr,"ds4-agent: /apply to proceed or /clear to discard\n");
            }else if(a->phase==HY_APPLY)a->phase=HY_IDLE;
            if(w->cfg->gen.prompt)return NULL;
        }
    }
    if(ask){
        const char *prompt=w->cfg->gen.prompt;
        char *line=NULL;
        if (!prompt && !hy_read_request(a,stdin,&line,reset)) {free(line);return NULL;}
        /* The same caller-specified rewrite can start at a failed file
         * on disk. The checker must have just observed that exact file. */
        const char *flow=getenv("DS4_M1_TOOL_HISTORY");
        if (!finish && prompt && flow && !strcmp(flow,"4") &&
            a->phase==HY_DIRECT && w->cfg->finish_on_check) {
            int fresh=hy_rebuild_prompt(a);
            if (fresh<0) { a->rc=1;return NULL; }
            if (fresh) {
                a->remaining=w->cfg->gen.n_predict;
                hy_assistant(a,true);
                if (!hy_rewrite(a) || !a->fixed_call) { a->rc=1;return NULL; }
                return &a->history;
            }
        }
        bool ok=hy_request(a,prompt ? prompt : line);
        free(line);
        if(!ok){
            if (!agent_focus_file) fprintf(stderr,"ds4-agent: /apply needs a completed preview\n");
            a->rc=1;return NULL;
        }
    }
    hy_assistant(a,true);
    if (!finish && !hy_begin_edit(a)) { a->rc=1;return NULL; }
    return &a->history;
}
/* Charge raw generated IDs once, before canonicalization. A tool observation
 * and a checker retry belong to the same request. Only hy_request resets it. */
/* The snapshot owns the address domain. Read its current height on
 * every turn, including after an edit, check or staged retry. */
static uint32_t hy_line_height(void) {
    if (!agent_numbered || !g_file_snapshot.receipt_ready) return 0;
    const char *live=getenv("DS4_M1_LIVE_LINES");
    if (live) return !strcmp(live,"1") ? g_file_snapshot.lines : 0;
    const char *ed=getenv("DS4_M1_EDIT_SPANS");
    return ed && !strcmp(ed,"1") ? 0 : g_file_snapshot.lines;
}
static const ds4_tokens *hy_request_step(void *user,const ds4_tokens *reply,
                                          const char *finish,uint32_t *reset,hy4_feedback *feedback){
    hy_agent *a=user;
    if (finish) {
        if (reply->len<0 || reply->len>a->remaining) {
            a->rc=1;
            return NULL;
        }
        a->remaining-=reply->len;
    }
    const ds4_tokens *next=hy_turn(a,reply,finish,reset);
    const agent_trial *t=&a->worker.files.trial;
    const bool staged=next && t->trial_name && a->worker.cfg->finish_on_check;
    *feedback=(hy4_feedback){ .height=next ? hy_line_height() : 0, .staged=staged,
                             .thinking_proposal=staged && agent_review_only && hy_thinking(a), .failed=
                             staged && a->worker.files.revisions && t->witness[0] && !t->passing_copy };
    if (staged && a->proposals) {
        const char *budget=getenv("DS4_M1_CHECK_BUDGET");
        const unsigned long cap=budget ? strtoul(budget,NULL,10) : 0;
        if (cap && a->proposals>=cap) {
            fprintf(stderr,"ds4-agent: stopped after %u unsuccessful proposals\n",a->proposals);
            a->rc=1;
            return NULL;
        }
    }
    if (next && a->remaining<=0) {
        fprintf(stderr,"ds4-agent: request token budget exhausted\n");
        a->rc=1;
        return NULL;
    }
    if (next && getenv("DS4_M1_TRACE_REQUEST")) {
        fprintf(stderr,"Hy4 request IDs:");
        for(int i=0;i<next->len;i++) fprintf(stderr," %d", next->v[i]);
        fputc('\n',stderr);
    }
    return next;
}
/* A checkpoint contains completed tool turns and the next request, never
 * live KV pointers. Replay into a fresh private trial. The normal parser,
 * edit transaction, local checker and budget accounting run again. The
 * first nonmatching request stops the replay before any more generation.
 * A turn from disk cannot publish an edit. */
static bool hy_checkpoint_open(hy_agent *a) {
    const char *src=getenv("DS4_M1_RESUME"),*dst=getenv("DS4_M1_CHECKPOINT");
    if (!src && !dst) return true;
    const agent_config *cfg=a->worker.cfg;
    if (!cfg->trial_file || !cfg->finish_on_check || !cfg->check_path ||
        !cfg->gen.prompt || !cfg->non_interactive || !agent_focus_file ||
        cfg->candidate || cfg->check_edits || getenv("DS4_M1_PREVIEW")) return false;
    if (src) {
        if (*src!='/' || !(a->resume=fopen(src,"rb"))) return false;
        fcntl(fileno(a->resume),F_SETFD,FD_CLOEXEC);
        a->replaying=true;
    }
    if (dst) {
        if (*dst!='/') return false;
        int fd=open(dst,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
        if (fd<0) return false;
        if (!(a->log=fdopen(fd,"wb"))) { close(fd);return false; }
    }
    return true;
}

static bool hy_write_turn(FILE *f,int kind,int budget,const ds4_tokens *ids) {
    const int head[]={kind,budget,ids->len};
    return fwrite(head,sizeof head,1,f)==1 &&
           fwrite(ids->v,sizeof(int),ids->len,f)==(size_t)ids->len;
}

/* Compare requests in blocks. A replay is private to this agent.
 * A clean EOF immediately after a complete request is a resumable cut. */
static int hy_read_turn(FILE *f,int budget,const ds4_tokens *q,ds4_tokens *reply) {
    static int block[1024];
    int h[3];
    if (fread(h,sizeof h,1,f)!=1 || h[0]!='Q' || h[1]!=budget ||
        h[2]!=q->len) return -1;
    for (int i=0;i<q->len;) {
        size_t count=q->len-i<1024 ? q->len-i : 1024;
        if (fread(block,sizeof *block,count,f)!=count ||
            memcmp(block,q->v+i,count*sizeof *block)) return -1;
        i+=(int)count;
    }
    size_t n=fread(h,1,sizeof h,f);
    if (!n && feof(f) && !ferror(f)) return 0;
    if (n!=sizeof h || (h[0]!='T' && h[0]!='A') || h[1]!=budget ||
        h[2]<=0 || h[2]>budget) return -1;
    reply->len=0;
    while (reply->len<h[2]) {
        int count=h[2]-reply->len;
        if (count>1024) count=1024;
        if (fread(block,sizeof *block,count,f)!=(size_t)count) return -1;
        for (int j=0;j<count;j++) {
            if ((unsigned)block[j]>=120832) return -1;
            ds4_tokens_push(reply,block[j]);
        }
    }
    return h[0];
}

static const ds4_tokens *hy_request_turn(void *user,const ds4_tokens *reply,
                                          const char *finish,uint32_t *reset,hy4_feedback *feedback){
    hy_agent *a=user;
    ds4_tokens saved={0};
    const ds4_tokens *next=NULL;
    /* Each live response enters here exactly once. Replayed turns below
     * belong to the previous process, even if it never returned a file. */
    if (finish && reply) {
        ++a->replies;
        a->generated+=reply->len;
    }
    for (;;) {
        int before=a->remaining;
        next=hy_request_step(a,reply,finish,reset,feedback);
        if (!next) {
            if (a->log) fputc('!',a->log);
            if (a->replaying) goto fail;
            break;
        }
        if (a->log) {
            if (finish && !hy_write_turn(a->log,!strcmp(finish,"thought")?'T':'A',before,reply)) goto fail;
            if (!hy_write_turn(a->log,'Q',a->remaining,next) || fflush(a->log)) goto fail;
        }
        if (!a->replaying) break;
        int kind=hy_read_turn(a->resume,a->remaining,next,&saved);
        if (kind<0) goto fail;
        if (!kind) {
            a->replaying=false;
            *reset=0;
            fprintf(stderr,"ds4-agent: resumed checked trial at %d rows, %d tokens left\n",
                    next->len,a->remaining);
            break;
        }
        reply=&saved;
        finish=kind=='T'?"thought":"stop";
    }
    ds4_tokens_free(&saved);
    return next;
fail:
    fprintf(stderr,"ds4-agent: checkpoint incomplete, closed or different from current trial\n");
    ds4_tokens_free(&saved);
    a->rc=1;
    return NULL;
}

static int hy_run(ds4_engine *engine,hy_agent *a){
    if (getenv("DS4_M1_BOOT") && (a->worker.cfg->gen.prefix.count ||
        a->worker.cfg->gen.system!=agent_builtin_system || a->resume || a->worker.cfg->trial_file)) {
        fprintf(stderr,"ds4-agent: startup image only for the built-in system and tools\n");
        unsetenv("DS4_M1_BOOT");
    }
    /* VERDICT 12-14 (JOURNAL 06:38). A checked edit was complete at ID
     * 427. Another 1,078 IDs without a result lost it to the length limit.
     * At the end of the whole tool group the next turn belongs to the host. */
    if (a->worker.cfg->finish_on_check &&
        setenv("DS4_M1_TOOL_TURN","1",0)) { perror("ds4-agent: tool turn"); return 1; }
    const char *mode=getenv("DS4_M1_LINE_EDITS");
    agent_numbered=agent_focus_file && a->worker.cfg->finish_on_check && a->worker.cfg->gen.prompt &&
        (mode ? !strcmp(mode,"1") : agent_review_only && hy_thinking(a));
    const char *last=agent_numbered ? getenv("DS4_M1_SOURCE_LAST") : NULL;
    agent_source_last=last && !strcmp(last,"1");
    if (agent_source_last) fprintf(stderr,"ds4-agent: role boundary after source\n");
    const char *rev=agent_numbered ? getenv("DS4_M1_REVISION") : NULL;
    agent_revision=agent_source_last || (rev && !strcmp(rev,"2")) ? AGENT_REUSE_PREFIX :
                   rev && !strcmp(rev,"1") ? AGENT_PROMPT_FIRST : AGENT_FILE_FIRST;
    if(agent_revision)fprintf(stderr,"ds4-agent: request first, reuse %d\n",agent_revision==AGENT_REUSE_PREFIX);
    a->worker.engine=engine;
    int rc=1;
    if (hy_checkpoint_open(a)) rc=ds4_hy4_agent(engine,hy_request_turn,a,&a->remaining);
    else fprintf(stderr,"ds4-agent: use an absolute checkpoint path and a new focused trial\n");
    if (a->resume) fclose(a->resume);
    if (a->log && fclose(a->log)) rc=1;
    free(a->worker.files.trial.base);
    free(a->worker.files.trial.passing_copy);
    agent_clear_versions(&a->worker);
    ds4_tokens_free(&a->history);
    return rc?rc:a->rc;
}
