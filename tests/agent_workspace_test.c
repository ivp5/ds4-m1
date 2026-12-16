/* Run in an empty fixture directory. The unmodified pinned source is the
 * negative control. Every observation goes through native tool dispatch. */
#define DS4_AGENT_TEST_NO_MAIN
#include "ds4_agent.c"
#include <assert.h>

static agent_config cfg;
static agent_worker worker;
static char *invoke(const char *name,const char *path,const char *arg,const char *value) {
    agent_tool_call c={.name=xstrdup(name)};
    if (path) agent_tool_call_add_arg(&c,"path",path,strlen(path),false,NULL);
    if (arg) agent_tool_call_add_arg(&c,arg,value,strlen(value),false,NULL);
    if (!strcmp(name,"edit")) agent_tool_call_add_arg(&c,"new","applied",7,false,NULL);
    char *result=agent_execute_tool_call(&worker,&c);
    agent_tool_call_free(&c);
    assert(result);
    return result;
}
static void publish(const char *text) {
    FILE *fp=fopen("next","wx");
    assert(fp && fputs(text,fp)>=0 && fclose(fp)==0 && rename("next","ledger")==0);
}
static int reject(char *s) {
    int blocked=strstr(s,"changed")!=NULL;
    free(s);
    return blocked;
}
static void observe(void) {
    char *s=invoke("read","ledger","max_lines","1");
    assert(strstr(s,"pending") && strstr(s,"partial"));
    free(s);
}
int main(void) {
    worker.cfg=&cfg;
    publish("pending\nalice\n");
    char *s=invoke("list",".",NULL,NULL);
    assert(strstr(s,"ledger"));free(s);
    observe();
    /* Same path, size, and edit target. Ownership changed outside the edit. */
    publish("pending\ncarol\n");
    int page=reject(invoke("more",NULL,NULL,NULL));
    int edit=reject(invoke("edit","./ledger","old","pending"));
    int write=reject(invoke("write","ledger","content","clobber"));
    printf("stale page=%d edit=%d write=%d\n",page,edit,write);
    fflush(stdout);
    if (!(page && edit && write)) return 3;
    observe();
    s=invoke("edit","ledger","old","pending");
    assert(strstr(s,"Edited")); free(s);
    s=invoke("read","ledger","whole","true");
    assert(strstr(s,"carol") && strstr(s,"applied"));free(s);
#ifndef PINNED_CONTROL
    agent_clear_versions(&worker);
    s=invoke("search","ledger","query","carol");
    assert(strstr(s,"carol"));free(s);
    publish("applied\ndavid\n");
    assert(reject(invoke("write","./ledger","content","stale")));
    assert(rename("ledger","moved")==0);
    assert(reject(invoke("write","ledger","content","stale")));
    assert(access("ledger",F_OK)<0);
    agent_clear_versions(&worker);
    s=invoke("write","ledger","content","new session");
    assert(strstr(s,"Wrote"));free(s);
    agent_clear_versions(&worker);
#endif
    return 0;
}
