/* Native template primitives. Roles, delimiters and argument boundaries
 * are token IDs. User text is always tokenized as ordinary text. */
enum { HY_START=120000, HY_MIDDLE=120001, HY_END=120025, HY_THINK=120029,
       HY_CALL=120033, HY_RESULT=120037, HY_MODE=120039,
       HY_KEY=120040, HY_VALUE=120042 };
static const char *hy_effort(ds4_think_mode mode) {
    int level=ds4_think_mode_level(mode);
    if (mode==DS4_THINK_NONE || level==0) return "no_think";
    if (mode==DS4_THINK_LOW || (level>0 && level<=50)) return "low";
    if (mode==DS4_THINK_MAX || level==100) return "max";
    return "high";
}
static char *hy_span(ds4_engine *e, const ds4_tokens *r,int *pos) {
    int start=*pos;
    while (*pos<r->len && (unsigned)r->v[*pos]<HY_START) ++*pos;
    size_t n;
    char *s=ds4_decode_span(e,r->v ? r->v+start : NULL,*pos-start,&n);
    if (memchr(s,0,n)) { free(s); return NULL; }
    return s;
}
static bool hy_at(const ds4_tokens *r,int *i,int id) {
    if(*i>=r->len || r->v[*i]!=id)return false;
    ++*i;return true;
}
static const char hy_tools_header[] =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";

static void hy_tools_end(ds4_engine *e, ds4_tokens *ids) {
    ds4_tokenize_text(e,"</tools>\n\nFor function call returns, you should first print ",ids);
    ds4_tokens_push(ids,HY_CALLS);
    ds4_tokenize_text(e,"\nFor each function call, you should return object like:\n",ids);
    ds4_tokens_push(ids,HY_CALL); ds4_tokenize_text(e,"{function-name}",ids);
    for (int i=1;i<=2;i++){
        ds4_tokens_push(ids,HY_KEY); ds4_tokenize_text(e,i==1?"{arg-key-1}":"{arg-key-2}",ids); ds4_tokens_push(ids,HY_KEY+1);
        ds4_tokens_push(ids,HY_VALUE); ds4_tokenize_text(e,i==1?"{arg-value-1}":"{arg-value-2}",ids); ds4_tokens_push(ids,HY_VALUE+1);
    }
    ds4_tokenize_text(e,"...",ids); ds4_tokens_push(ids,HY_CALL+1);
    ds4_tokenize_text(e,"\nAt the end of function call returns, you should print ",ids);
    ds4_tokens_push(ids, HY_CALLS+1);
}
