/* Test the real parser without mapping a model. */
#define DS4_AGENT_TEST_NO_MAIN
#ifdef __APPLE__
#include <stdio.h>
static int save_between(const char *,const char *,unsigned);
#define renamex_np save_between
#endif
#include "../ds4_agent.c"
#include <assert.h>
#ifdef __APPLE__
#undef renamex_np
static int save_mode;
static int save_between(const char *tmp,const char *file,unsigned flags) {
    int mode=save_mode;save_mode=0;
    if (mode==1 || mode==4) assert(!rename("editor",file));
    if (mode==2) {
        FILE *f=fopen(file,"wb");
        assert(f && fputs("independent revision",f)>=0 && !fclose(f));
    }
    if (mode==3) assert(!rename(file,"moved"));
    int rc=renamex_np(tmp,file,flags);
    if (mode==4) assert(!rc && !rename("later",file));
    return rc;
}
#endif
static const char *save_during_tokenization;
static char *words(ds4_engine *e, const int *ids, int count, size_t *len) {
    (void)e;
    const char *v[]={"edit","path","f.c","old"," < ","new"," <= ","tail"};
    agent_buf b={0};
    for (int i=0;i<count;i++) {
        assert(ids[i]>=0 && ids[i]<8);
        agent_buf_append(&b,v[ids[i]],strlen(v[ids[i]]));
    }
    *len=b.len;
    return agent_buf_take(&b);
}
static void ascii_tokens(ds4_engine *e,const char *s,ds4_tokens *out) {
    (void)e;
    if (save_during_tokenization && strstr(s,"Workspace file already read")) {
        assert(!rename("elsewhere",save_during_tokenization));
        save_during_tokenization=NULL;
    }
    while(*s) ds4_tokens_push(out,(unsigned char)*s++);
}
#define ds4_tokenize_text ascii_tokens
#define ds4_decode_span words
#include "../hy4/agent.inc"

static void expect(int *v,int n,bool valid){
    ds4_tokens r=hy_canonical((ds4_tokens){.v=v,.len=n});
    agent_tool_calls calls={0};
    assert(hy_parse_calls(NULL,&r,0,&calls)==valid);
    if(valid){
        assert(calls.len==1);
        assert(!strcmp(agent_tool_arg_value(calls.v,"new")," <= "));
    }
    agent_tool_calls_free(&calls);
}

static void prefix_test(void) {
    hy_agent a={0};
    ds4_prompt_prefix prefix={0};
    const char src[]="USER: first\nline\nASSISTANT: reply\nUSER: next\nASSISTANT: ok\n";
    char err[128]={0};
    hy_prefix(&a,&prefix);
    assert(!a.history.len);
    assert(ds4_prompt_prefix_parse(&prefix,src,sizeof(src)-1,err,sizeof(err))==0);
    hy_prefix(&a,&prefix);
    int i=0;
    for(int j=0;j<4;j++){
        assert(hy_at(&a.history,&i,120000));
        const char *role=j%2?"assistant":"user";
        while(*role)assert(hy_at(&a.history,&i,*role++));
        assert(hy_at(&a.history,&i,120001));
        if(j%2)assert(hy_at(&a.history,&i,120029)&&hy_at(&a.history,&i,120030));
        const char *content=prefix.turns[j].content;
        while(*content)assert(hy_at(&a.history,&i,*content++));
        assert(hy_at(&a.history,&i,120025));
    }
    assert(i==a.history.len);
    ds4_tokens_free(&a.history);
    ds4_prompt_prefix_free(&prefix);
}

static void interactive_test(void) {
    hy_agent a={.phase=HY_READY};
    hy_text(&a,"prefix");
    a.prefix_rows=a.history.len;
    hy_text(&a,"private");
    agent_worker_set_more(&a.worker,"only-me",3,true);
    uint32_t reset=UINT32_MAX;
    char lines[]=" /save\n/history\n  /new  \r\n/apply\n/quit\nunreachable\n";
    FILE *in=fmemopen(lines,strlen(lines),"r");
    char *s=NULL;
    assert(in && !hy_read_request(&a,in,&s,&reset));
    assert(!strcmp(s,"/quit") && reset==6 && a.history.len==6 &&
           a.phase==HY_IDLE && !a.worker.files.more_valid);
    free(s);s=NULL;fclose(in);
    char resume[]="/new with a typo\n /clear\nRead /home/notice\n";
    in=fmemopen(resume,strlen(resume),"r");
    assert(in && hy_read_request(&a,in,&s,&reset));
    assert(!strcmp(s,"Read /home/notice"));
    free(s);s=NULL;fclose(in);
    char apply[]="  /apply \n";
    a.phase=HY_READY;
    in=fmemopen(apply,strlen(apply),"r");
    assert(in && hy_read_request(&a,in,&s,&reset) && !strcmp(s,"/apply"));
    free(s);fclose(in);ds4_tokens_free(&a.history);
}

static void clear_test(void) {
    hy_agent a={0};
    hy_text(&a,"immutable");
    a.prefix_rows=a.history.len;
    for(int j=0;j<2;j++) {
        hy_text(&a,"user secret");a.rounds=12;
        agent_worker_set_more(&a.worker,"previous",3,true);
        a.worker.files.more_byte_offset=64;a.worker.files.more_mid_line=true;
        uint32_t reset=UINT32_MAX;
        hy_clear(&a,&reset);
        assert(a.history.len==9 && reset==9 && !a.rounds);
        assert(!a.worker.files.more_valid && !a.worker.files.more_path[0] && !a.worker.files.more_byte_offset && !a.worker.files.more_mid_line);
        assert(hy4_reusable_rows(20,reset,4)==8);
    }
    ds4_tokens_free(&a.history);
    for(uint32_t c=1;c<=512;c*=2){
        for(uint32_t n=0;n<=1024;n++){
            uint32_t fed=721;
            uint32_t rows=hy4_reusable_rows(fed,n,c);
            assert(rows<=n && rows<=fed && rows%c==0 && (rows+c>n || rows+c>fed));
            uint32_t p=n-n%c;
            assert(hy4_feed_span(p,n+c,c,n)==(p<n?n-p:c));
            assert(hy4_feed_span(p,n+2*c,c,n)==hy4_feed_span(p,n+c,c,n));
            assert(hy4_feed_span(p,n+c,c,0)==c);
            assert(hy4_feed_span(n,n+1,c,n)==1);
        }
        assert(hy4_reusable_rows(721,UINT32_MAX,c)==721);
    }
}

static void registry_test(void) {
    assert(!agent_find_file_tool("bash"));
    for(size_t i=0;i<sizeof(agent_file_tools)/sizeof(*agent_file_tools);i++){
        const agent_file_tool *t=&agent_file_tools[i];
        assert(agent_find_file_tool(t->name)==t);
        agent_tool_call c={0};
        if(t->run==agent_tool_more || t->run==agent_tool_list) assert(hy_fields(&c,t));
        else assert(!hy_fields(&c,t));
    }
    agent_tool_call read={.name=xstrdup("read")};
    const agent_file_tool *t=agent_find_file_tool(read.name);
    const char *path="tests/hy4_agent_test.c";
    agent_tool_call_add_arg(&read,"path",path,strlen(path),false,NULL);
    agent_tool_call_add_arg(&read,"start_line","2",1,false,NULL);
    agent_tool_call_add_arg(&read,"max_lines","1",1,false,NULL);
    assert(hy_fields(&read,t));
    agent_config cfg={0};
    agent_worker w={.cfg=&cfg};
    char *text=agent_execute_tool_call(&w,&read);
    assert(strstr(text,"#define DS4_AGENT_TEST_NO_MAIN"));
    assert(!strstr(text,"#include"));
    free(text);
    agent_tool_call_add_arg(&read,"bogus","x",1,false,NULL);
    assert(!hy_fields(&read,t));
    agent_tool_call_free(&read);
    agent_tool_call edit={.name=xstrdup("edit")};
    t=agent_find_file_tool(edit.name);
    agent_tool_call_add_arg(&edit,"path","x",1,false,NULL);
    agent_tool_call_add_arg(&edit,"old","x",1,false,NULL);
    agent_tool_call_add_arg(&edit,"new","",0,false,NULL);
    assert(hy_fields(&edit,t)); /* deletions */
    edit.args[1].value[0]=0;
    assert(!hy_fields(&edit,t));
    agent_tool_call_free(&edit);
}

static void preview_test(void) {
    agent_config cfg={0};cfg.gen.prompt="test";
    hy_agent a={.phase=HY_IDLE};
    a.worker.cfg=&cfg;
    uint32_t reset=UINT32_MAX;
    int id=7;
    ds4_tokens r={.v=&id,.len=1};
    for(int rep=0;rep<2;rep++){
        assert(!hy_request(&a,"/apply"));
        assert(hy_request(&a,"change") && a.phase==HY_PREVIEW);
        assert(!hy_request(&a,"/apply"));
        assert(!hy_turn(&a,&r,"stop",&reset) && !a.rc && a.phase==HY_READY);
        if(!rep){
            hy_clear(&a,&reset);
            assert(a.phase==HY_IDLE && !a.history.len);
            continue;
        }
        assert(hy_request(&a,"/apply") && a.phase==HY_APPLY);
        assert(!hy_turn(&a,&r,"stop",&reset) && !a.rc && a.phase==HY_IDLE);
        assert(!hy_request(&a,"/apply"));
    }
    const char *ops[]={"list","read","more","search","write","edit"};
    for(int i=0;i<6;i++)for(int j=0;j<6;j++){
        agent_tool_call pair[2]={{.name=(char*)ops[i]},{.name=(char*)ops[j]}};
        agent_tool_calls calls={.v=pair,.len=2};
        assert(hy_permitted(HY_PREVIEW,&calls)==(i<4 && j<4));
        assert(hy_permitted(HY_DIRECT,&calls) && hy_permitted(HY_APPLY,&calls));
    }
    ds4_tokens_free(&a.history);
}

static void put_fixture(const char *path,const char *data,size_t size) {
    FILE *out=fopen(path,"wb");
    assert(out && fwrite(data,1,size,out)==size && fclose(out)==0);
}

static void exact_text(const char *path,const char *expected) {
    char *got=NULL,err[128];size_t n=0;
    assert(!agent_read_file_bytes(path,&got,&n,err,sizeof err));
    assert(n==strlen(expected) && !memcmp(expected,got,n));
    free(got);
}

static void simultaneous_save_test(void) {
#ifdef __APPLE__
    int cwd=open(".",O_RDONLY);
    char dir[]="build/hy4-saves.XXXXXX";
    assert(cwd>=0 && mkdtemp(dir) && !chdir(dir));
    agent_worker w={0};
    for(int i=1;i<=4;i++) {
        put_fixture("source","base",4);put_fixture("editor","news",4);
        put_fixture("later","third",5);
        char err[PATH_MAX+128];
        save_mode=i;
        int rc=agent_replace_file(&w,"source","edit",4,"base",4,err,sizeof err);
        assert(!save_mode && rc==AGENT_REPLACE_ERROR && !w.files.revisions);
        if (i==1) exact_text("source","news");
        if (i==2) exact_text("source","independent revision");
        if (i==3) { assert(access("source",F_OK)); exact_text("moved","base"); }
        if (i==4) {
            exact_text("source","third");
            const char *p=strstr(err,": ");
            assert(p);exact_text(p+2,"news");
        }
    }
    assert(!fchdir(cwd));close(cwd);
    puts("SAVE CONFLICT 4/4 between verification and exchange");
#endif
}

static void restore_test(void) {
    int cwd=open(".",O_RDONLY);
    char dir[]="build/hy4-restore.XXXXXX";
    assert(cwd>=0 && mkdtemp(dir) && !chdir(dir));
    agent_config cfg={.non_interactive=true};cfg.gen.ctx_size=8192;
    hy_agent a={.phase=HY_DIRECT};a.worker.cfg=&cfg;
    assert(!setenv("DS4_M1_ATTACH_NAMED","1",1));
    const char *names[]={"a.py","b.c","c.h","d.rs"};
    const char *request="Compare a.py b.c a.py c.h d.rs";
    uint32_t reset;
    for(int i=0;i<4;i++)put_fixture(names[i],"old",3);
    for(int i=0;i<4;i++){
        put_fixture("elsewhere","new",3);
        save_during_tokenization=names[i];
        assert(hy_request(&a,request));
        assert(!save_during_tokenization);
        assert(a.history.len<((int)strlen(request)+32));
        for(int j=0;j<4;j++)assert(!agent_version_for(&a.worker,names[j],false));
        hy_clear(&a,&reset);
        assert(hy_request(&a,request));
        for(int j=0;j<4;j++){
            struct stat st;
            agent_version *v=agent_version_for(&a.worker,names[j],false);
            assert(v && !stat(names[j],&st) && agent_same_file_version(&st,&v->stamp));
        }
        hy_text(&a,"conversation-only text");hy_clear(&a,&reset);
        assert(!a.history.len && !reset);
    }
    put_fixture("a.py","def invoice(): pass",19);
    put_fixture("b.c","other_invoice",13);
    const char *text=agent_snapshot_begin("Find @invoice");
    assert(text && strstr(text,"def invoice(): pass") && !strstr(text,"other_invoice"));
    agent_snapshot_finish(&a.worker,true);
    hy_clear(&a,&reset);
    put_fixture("a.py","revised",7);
    put_fixture("c.h","int invoice();",14);
    text=agent_snapshot_begin("Find @invoice");
    assert(text && strstr(text,"int invoice();") && !strstr(text,"def invoice"));
    agent_snapshot_finish(&a.worker,true);
    assert(!agent_version_for(&a.worker,"a.py",false));
    assert(agent_version_for(&a.worker,"c.h",false));
    put_fixture("b.c","int invoice;",12);
    assert(!agent_snapshot_begin("Find @invoice"));
    assert(!agent_snapshot_begin("Find @absent"));
    assert(!agent_snapshot_begin("mail@invoice"));
    assert(!agent_snapshot_begin("Use @invoice and @other_invoice"));
    agent_clear_versions(&a.worker);
    ds4_tokens_free(&a.history);unsetenv("DS4_M1_ATTACH_NAMED");
    assert(!fchdir(cwd));close(cwd);
    puts("RESTORE 4 interrupted, 4 renewed, 16 versions and 6 symbol checks");
}

static char *edit_fixture(agent_worker *w, const char *old, const char *replacement) {
    agent_tool_call c={.name=xstrdup("edit")};
    agent_tool_call_add_arg(&c,"path","one.c",5,false,NULL);
    agent_tool_call_add_arg(&c,"old",old,strlen(old),false,NULL);
    agent_tool_call_add_arg(&c,"new",replacement,strlen(replacement),false,NULL);
    char *result=agent_execute_tool_call(w,&c);
    agent_tool_call_free(&c);
    return result;
}

static void identity_test(agent_worker *w) {
    struct stat before,after;
    unsigned long long revision=w->files.revisions;
    assert(stat("one.c",&before)==0);
    char *msg=edit_fixture(w,"int x;","int x;");
    assert(stat("one.c",&after)==0 && agent_same_file_version(&before,&after));
    assert(strstr(msg,"Unchanged one.c"));free(msg);
    char err[256];
    put_fixture("same","a\0b",3);
    assert(!stat("same",&before));
    assert(agent_replace_file(w,"same","a\0b",3,NULL,0,err,sizeof err)==AGENT_UNCHANGED);
    assert(!stat("same",&after) && agent_same_file_version(&before,&after));
    assert(w->files.revisions==revision);
    assert(agent_replace_file(w,"same","a\0c",3,NULL,0,err,sizeof err)==AGENT_REPLACED);
    assert(w->files.revisions==revision+1);
    assert(agent_replace_file(w,"empty","",0,NULL,0,err,sizeof err)==AGENT_REPLACED);
    assert(agent_replace_file(w,"empty","",0,NULL,0,err,sizeof err)==AGENT_UNCHANGED);
    msg=edit_fixture(w,"missing","missing");
    assert(strstr(msg,"Tool error:"));free(msg);
    put_fixture("one.c","x x",3);
    msg=edit_fixture(w,"x x","x x");
    assert(strstr(msg,"file changed")); free(msg);
    msg=edit_fixture(w,"x","x");
    assert(strstr(msg,"Tool error:"));free(msg);
    msg=edit_fixture(w,"x x","y y");
    assert(strstr(msg,"file changed"));free(msg);
    free(agent_read_range(w,"./one.c",1,1,false,false,true));
    msg=edit_fixture(w,"x x","y y");
    assert(strstr(msg,"Edited one.c"));free(msg);
    FILE *in=fopen("one.c","rb");
    char actual[4];
    assert(in && fread(actual,1,sizeof(actual),in)==3 && feof(in));
    assert(!memcmp(actual,"y y",3) && !fclose(in));
}

static void version_test(agent_worker *w) {
    char err[256];
    /* The old substring still matches. Only the rest of the file changed. */
    put_fixture("one.c","a\nB\n",4);
    free(agent_read_range(w,"one.c",1,1,false,false,true));
    assert(w->files.more_valid);
    put_fixture("other","a\nC\n",4);
    assert(!rename("other","one.c"));
    agent_tool_call more={0};
    char *s=agent_tool_more(w,&more);
    assert(strstr(s,"changed") && !w->files.more_valid);free(s);
    s=edit_fixture(w,"a","b");
    assert(strstr(s,"file changed"));free(s);
    assert(agent_replace_file(w,"./one.c","overwrite",9,NULL,0,err,sizeof(err))<0);
    s=agent_read_range(w,"one.c",1,10,true,true,true);
    assert(strstr(s,"a\nC\n"));free(s);
    s=edit_fixture(w,"a","b");assert(strstr(s,"Edited"));free(s);
    s=edit_fixture(w,"b","c");assert(strstr(s,"Edited"));free(s);
    assert(!rename("one.c","moved.c"));
    assert(agent_replace_file(w,"one.c","oops",4,NULL,0,err,sizeof(err))<0);
    assert(access("one.c",F_OK)<0);
    agent_clear_versions(w);
    assert(!agent_replace_file(w,"one.c","fresh",5,NULL,0,err,sizeof(err)));
    agent_clear_versions(w);
    agent_tool_call search={.name=xstrdup("search")};
    agent_tool_call_add_arg(&search,"path","./one.c",7,false,NULL);
    agent_tool_call_add_arg(&search,"query","fresh",5,false,NULL);
    s=agent_execute_tool_call(w,&search);assert(strstr(s,"fresh"));free(s);
    agent_tool_call_free(&search);
    put_fixture("new","fresh changed",13);
    assert(!rename("new","one.c"));
    s=edit_fixture(w,"fresh","mine");assert(strstr(s,"file changed"));free(s);
    agent_clear_versions(w);
}

static void check_test(agent_worker *w) {
    char feedback[1280],path[PATH_MAX];
    const char *fail="#!/bin/sh\nprintf 'invoice mismatch\\n'\nexit 1\n";
    put_fixture("check",fail,strlen(fail));
    assert(!chmod("check",0700) && realpath("check",path));
    w->cfg->check_path=path;
    assert(agent_project_check(w,feedback)==1 && strstr(feedback,"invoice mismatch"));
    assert(agent_project_check(w,feedback)<0);
    w->check_retried=false;
    fail="#!/bin/sh\nexit 2\n";
    put_fixture("check",fail,strlen(fail));
    assert(agent_project_check(w,feedback)<0 && !w->check_retried);
    w->cfg->check_path="/usr/bin/true";
    assert(agent_project_check(w,feedback)==0);
    w->cfg->check_path=NULL;
}

static void trial_test(void) {
    char src[PATH_MAX],feedback[1280],check[PATH_MAX];
    put_fixture("one.c","original",8);
    assert(realpath("one.c",src) && realpath("check",check));
    const char *test="#!/bin/sh\ngrep -qx fixed one.c\n";
    put_fixture(check,test,strlen(test));
    assert(!chmod(check,0700));
    agent_config cfg={.trial_file=src,.check_path=check};
    for (int k=0;k<5;k++) {
        char dir[]="branch-XXXXXX";
        put_fixture(src,"original",8);
        assert(mkdtemp(dir));
        hy_agent a={0};
        a.worker.cfg=&cfg;
        cfg.check_path=k==0 ? "/usr/bin/true" : check;
        cfg.chdir_path=dir;
        assert(!chdir(dir) && agent_trial_start(&a.worker));
        if (k==0 || k==2) {
            assert(agent_check_trial(&a.worker,feedback,AGENT_INITIAL)==(k==0 ? 0 : 1));
            a.worker.check_retried=false;
        }
        struct stat st;
        agent_tool_call outside={.name=xstrdup("edit")};
        agent_tool_call_add_arg(&outside,"path","../one.c",8,false,NULL);
        agent_tool_calls calls={.v=&outside,.len=1};
        assert(!hy_trial_paths(&a,&calls));
        agent_tool_call_free(&outside);
        agent_tool_call overwrite={.name=xstrdup("write")};
        agent_tool_call_add_arg(&overwrite,"path","one.c",5,false,NULL);
        calls.v=&overwrite;
        assert(!hy_trial_paths(&a,&calls));
        agent_tool_call_free(&overwrite);
        if (k==0) {
            assert(!hy_checked_answer(&a,feedback));
        } else {
            free(edit_fixture(&a.worker,"original","wrong"));
            assert(hy_checked_answer(&a,feedback)==1);
            assert(!stat(src,&st) && agent_same_file_version(&st,&a.worker.files.trial.original));
            if (k!=1) free(edit_fixture(&a.worker,"wrong","fixed"));
            if (k==3) put_fixture(src,"external",8);
            if (k==4) {
                const char *mutate="#!/bin/sh\nprintf changed > one.c\nexit 0\n";
                put_fixture(check,mutate,strlen(mutate));
            }
            assert(hy_checked_answer(&a,feedback)==(k==2?0:-1));
        }
        if (k==0 || k==1 || k==4)
            assert(!stat(src,&st) && agent_same_file_version(&st,&a.worker.files.trial.original));
        char *got=NULL,err[256];size_t len;
        assert(!agent_read_file_bytes(src,&got,&len,err,sizeof(err)));
        assert(!strcmp(got,k==2?"fixed":k==3?"external":"original"));
        free(got);
        free(a.worker.files.trial.base);
        agent_clear_versions(&a.worker);
        assert(!chdir(".."));
    }
}

/* Neither re-reading a foreign revision nor a failed tool gives the agent
 * ownership of new bytes that appeared in the working copy. */
static void trial_external_test(void) {
    char src[PATH_MAX],feedback[1280];
    assert(realpath("one.c",src));
    for(int k=0;k<3;k++) {
        char dir[]="external-XXXXXX";
        put_fixture(src,"original",8);
        assert(mkdtemp(dir));
        agent_config cfg={.trial_file=src,.chdir_path=dir,.check_path="/usr/bin/true",.check_edits=k==0};
        hy_agent a={0};a.worker.cfg=&cfg;
        assert(!chdir(dir) && agent_trial_start(&a.worker));
        assert(!agent_check_trial(&a.worker,feedback,AGENT_INITIAL));
        put_fixture("one.c","outside",7);
        struct stat external,after;
        assert(!stat("one.c",&external));
        agent_observe(&a.worker,"one.c",&external);
        char *r=edit_fixture(&a.worker,k==2?"outside":"absent","revised");
        if(k==0) assert(!hy_edit_receipt(&a,&r));
        if(k==2) assert(strstr(r,"file changed"));
        free(r);
        assert(hy_checked_answer(&a,feedback)<0);
        assert(!stat(src,&after) && agent_same_file_version(&a.worker.files.trial.original,&after));
        free(a.worker.files.trial.base);free(a.worker.files.trial.passing_copy);
        agent_clear_versions(&a.worker);
        assert(!chdir(".."));
    }
}

static void edit_check_test(void) {
    char src[PATH_MAX],check[PATH_MAX],feedback[1280];
    assert(realpath("one.c",src) && realpath("check",check));
    const char *cmd="#!/bin/sh\nprintf x >> tests\ngrep -qx fixed one.c || { echo 'expected fixed'; exit 1; }\n";
    put_fixture(check,cmd,strlen(cmd));
    assert(!chmod(check,0700));
    for(int k=0;k<5;k++) {
        char dir[]="edits-XXXXXX";
        put_fixture(src,"original",8);
        assert(mkdtemp(dir));
        agent_config cfg={.trial_file=src,.chdir_path=dir,.check_path=check,.check_edits=true};
        hy_agent a={0};a.worker.cfg=&cfg;
        assert(agent_precheck(&cfg)==1 && !chdir(dir) && agent_trial_start(&a.worker));
        assert(strstr(a.worker.files.trial.witness,"expected fixed"));
        char *r=edit_fixture(&a.worker,"original","wrong");
        assert(hy_edit_receipt(&a,&r) && strstr(r,"expected fixed"));
        free(r);
        r=edit_fixture(&a.worker,"missing","new");
        assert(hy_edit_receipt(&a,&r) && !strstr(r,"Test after"));
        free(r);
        if(k!=0) {
            r=edit_fixture(&a.worker,"wrong","fixed");
            assert(hy_edit_receipt(&a,&r) && strstr(r,"check passed"));
            free(r);
        }
        struct stat st;
        assert(!stat(src,&st) && agent_same_file_version(&st,&a.worker.files.trial.original));
        if(k==2) put_fixture("one.c","other",5);
        if(k==3) put_fixture(src,"external",8);
        if(k==4) {
            r=edit_fixture(&a.worker,"fixed","wrong");
            assert(hy_edit_receipt(&a,&r) && strstr(r,"expected fixed") && !a.worker.files.trial.passing_copy);
            free(r);
        }
        assert(hy_checked_answer(&a,feedback)==(k==1?0:-1));
        assert(!stat("tests",&st) && st.st_size==(k==0?2:k==4?4:3));
        char *got=NULL,err[256];size_t len;
        assert(!agent_read_file_bytes(src,&got,&len,err,sizeof(err)));
        assert(!strcmp(got,k==1?"fixed":k==3?"external":"original"));
        free(got);free(a.worker.files.trial.base);free(a.worker.files.trial.passing_copy);
        agent_clear_versions(&a.worker);
        assert(!chdir(".."));
    }
}

/* Read the actual user turn via the test tokenizer. Only the bytes
 * returned to inference may supply the diagnostic. */
static void first_evidence_test(void) {
    char src[PATH_MAX],check[PATH_MAX],proposal[PATH_MAX];
    put_fixture("bad.c","alternate",9);
    assert(realpath("one.c",src) && realpath("check",check) && realpath("bad.c",proposal));
    const char *script="#!/bin/sh\ncat one.c\necho ' failed'\nexit 1\n";
    put_fixture(check,script,strlen(script));assert(!chmod(check,0700));
    agent_focus_file="one.c";agent_receipt[0]="same";agent_receipt[1]="changed";
    /* A failed proposal, no proposal and a byte-identical proposal
     * leave one observation. Compare the entire request with no hints. */
    int ids[2048], n=0;
    for (int i=0;i<8;i++) {
        char dir[]="evidence-XXXXXX",text[2048];
        put_fixture(src,"original",8);assert(mkdtemp(dir));
        if (i==5) put_fixture(proposal,"alt-case",8);
        agent_config cfg={.trial_file=src,.chdir_path=dir,.non_interactive=true,
            .check_path=check,.if_passing="same",.check_edits=i==1,
            .finish_on_check=i!=1,.candidate=(i==2 || i==5) ? proposal : (i==7 ? src : NULL)};
        cfg.gen.ctx_size=i==3 ? 640 : 4096;
        hy_agent a={0};a.worker.cfg=&cfg;
        assert(agent_precheck(&cfg)==1 && !chdir(dir) && agent_trial_start(&a.worker));
        if(i==4) put_fixture("one.c","modified",8);
        if(hy_request(&a,"inspect one.c")!=(i!=4)) {
            fprintf(stderr,"first_evidence_test hy_request %d\n",i);
            exit(1);
        }
        if(i!=4) {
        assert((size_t)a.history.len<sizeof(text));
        if(i==5) {
            n=a.history.len;
            memcpy(ids,a.history.v,n*sizeof(*ids));
        } else if (i>5 && (n!=a.history.len || memcmp(ids,a.history.v,n*sizeof(*ids)))) {
            fprintf(stderr,"Inactive offer changed request %d from %d to %d IDs\n",i,n,a.history.len);
            exit(1);
        }
        for (int j=0;j<a.history.len;j++) text[j]=a.history.v[j]<128 ? a.history.v[j] : ' ';
        text[a.history.len]=0;
        if (strstr(text,"alternate") || strstr(text,"alt-case")) {
            fprintf(stderr,"Wrong revision's diagnostic survived restoration in case %d\n",i);
            exit(1);
        }
        assert(strstr(text,"original\nEnd of file."));
        if(!!strstr(text,"original failed")!=(i!=3)) {
            fprintf(stderr,"first_evidence_test original failed %d actual %s\n",i,text);
            exit(1);
        }
        }
        assert(!a.worker.check_retried);
        if(i==0) {
            char detail[1280]={0};uint32_t reset=UINT32_MAX;
            cfg.gen.prompt="inspect one.c";
            a.remaining=77;a.rounds=3;
            free(edit_fixture(&a.worker,"original","revision"));
            assert(!agent_check_batch(&a.worker,0,detail) && strstr(detail,"revision failed"));
            int n=a.history.len;
            setenv("DS4_M1_TOOL_HISTORY","1",1);
            for (int step=0;step<5;++step) {
                hy_id(&a,HY_END);
                int old=a.history.len;
                int32_t was[2048];assert(old<2048);
                memcpy(was,a.history.v,4*old);
                assert(hy_reconsider(&a,&reset) && reset==UINT32_MAX);
                assert(a.rounds==3 && a.remaining==77 && a.history.len>old && a.history.len<2048);
                assert(!memcmp(was,a.history.v,4*old));
                int markers=0;
                for(int j=0;j<a.history.len;j++){
                    text[j]=a.history.v[j]<128?a.history.v[j]:' ';
                    markers+=a.history.v[j]==HY_RESULT;
                }
                text[a.history.len]=0;
                assert(markers==step+1 && strstr(text,"original failed") &&
                    strstr(text+old,"revision failed") && !strstr(text+old,"inspect one.c"));
            }
            cfg.gen.ctx_size=640;
            assert(hy_observe_edit(&a)==0);
            cfg.gen.ctx_size=4096;
            struct stat actual=a.worker.files.trial.tip;
            a.worker.files.trial.tip.st_ino++;
            assert(hy_observe_edit(&a)<0);
            a.worker.files.trial.tip=actual;
            a.history.len=n;
            unsetenv("DS4_M1_TOOL_HISTORY");
            puts("Checked history five extensions, stale refusal and bounded context");
            assert(hy_reconsider(&a,&reset));
            assert(reset==0 && a.rounds==3 && a.remaining==77);
            assert((size_t)a.history.len<sizeof(text));
            for(int j=0;j<a.history.len;j++) text[j]=a.history.v[j]<128 ? a.history.v[j] : ' ';
            text[a.history.len]=0;
            assert(strstr(text,"revision failed") && !strstr(text,"original"));
            assert(agent_file_changed(&a.worker)==1);
            int start=a.history.len;
            bool numbered=agent_numbered; agent_numbered=true;
            setenv("DS4_M1_EDIT_FIRST","1",1);
            setenv("DS4_M1_REPLAN_NOOP","1",1);
            setenv("DS4_M1_EDIT_RANGE","2-3",1);
            assert(!hy_replan_unchanged(&a) && a.history.len==start);
            unsetenv("DS4_M1_EDIT_RANGE");
            a.worker.files.trial.tool_failed=true;
            assert(!hy_replan_unchanged(&a) && a.history.len==start);
            a.worker.files.trial.tool_failed=false;
            a.worker.files.trial.tip.st_ino++;
            assert(hy_replan_unchanged(&a)<0 && a.history.len==start);
            a.worker.files.trial.tip=actual;
            assert(hy_replan_unchanged(&a)==1 && a.fixed_call>0);
            assert(a.history.len<2048 && a.rounds==3 && a.remaining==77);
            for(int j=start;j<a.history.len;j++)
                text[j]=a.history.v[j]<128?a.history.v[j]:' ';
            text[a.history.len]=0;
            assert(strstr(text+start,"revision failed") && strstr(text+start,"1-1"));
            int once=a.history.len;
            assert(hy_replan_unchanged(&a)<0 && a.history.len==once);
            unsetenv("DS4_M1_REPLAN_NOOP");unsetenv("DS4_M1_EDIT_FIRST");
            agent_numbered=numbered;
            fprintf(stderr,"Unchanged failed revision: one replacement, same budget\n");
            free(edit_fixture(&a.worker,"revision","original"));
            assert(agent_file_changed(&a.worker)==0);
        }
        ds4_tokens_free(&a.history);
        agent_clear_versions(&a.worker);
        free(a.worker.files.trial.base);
        free(a.worker.files.trial.passing_copy);
        assert(!chdir(".."));
    }
    agent_focus_file=agent_receipt[0]=agent_receipt[1]=NULL;
}

/* Same request and same bytes. Only the checker tells the two contracts
 * apart. Compare the whole request before the first generated token. */
static void staged_request_test(void) {
    char src[PATH_MAX],check[PATH_MAX];
    assert(realpath("one.c",src) && realpath("check",check));
    int previous[2048],n=0;
    bool west=false;
    assert(!agent_focus_file);
    for (int k=0;k<8;++k) {
        char dir[]="receipt-XXXXXX",text[2048],cmd[80];
        snprintf(cmd,sizeof cmd,"#!/bin/sh\necho 'choose %s'\nexit 1\n",k%2?"east":"west");
        put_fixture(check,cmd,strlen(cmd));
        put_fixture(src,"original",8);
        assert(!chmod(check,0700) && mkdtemp(dir));
        agent_config cfg={.trial_file=src,.chdir_path=dir,.check_path=check,
                          .non_interactive=true,.if_passing="same",.check_edits=k==2||k==3};
        cfg.gen.ctx_size=k==5?640:4096;
        hy_agent a={0};a.worker.cfg=&cfg;
        assert(agent_precheck(&cfg)==1 && !chdir(dir) && agent_trial_start(&a.worker));
        const bool stale=k==4||k==7;
        if (stale) put_fixture("one.c","external",8);
        bool attached=k>=6;
        if(attached) setenv("DS4_M1_ATTACH_NAMED","1",1);
        const bool ok=hy_request(&a,attached?"Fix one.c":"Fix the failing test");
        if(attached) unsetenv("DS4_M1_ATTACH_NAMED");
        assert(ok!=stale);
        if(ok) {
            int m=a.history.len;
            assert(m>0 && (size_t)m<sizeof text);
            for(int j=0;j<m;j++)text[j]=a.history.v[j]<128?a.history.v[j]:' ';
            text[m]=0;
            if(k==0){ west=strstr(text,"choose west")!=NULL;n=m;memcpy(previous,a.history.v,n*sizeof(int)); }
            if(k==1 && m==n && !memcmp(previous,a.history.v,n*sizeof(int))) {
                fprintf(stderr,"Opposite diagnostics gave the identical %d-ID user turn\n",n);
                exit(1);
            }
            if (k>0 && k!=5) {
                assert(west && strstr(text,"one.c"));
                assert(strstr(text,k%2?"choose east":"choose west"));
            }
            if (k==5) assert(!strstr(text,"choose") && strstr(text,"Fix the failing test"));
            if (k==6) assert(strstr(text,"original"));
        }
        ds4_tokens_free(&a.history);
        agent_clear_versions(&a.worker);
        free(a.worker.files.trial.base);
        free(a.worker.files.trial.passing_copy);
        assert(!chdir(".."));
    }
}

static void add_lines(agent_tool_calls *calls,const char *select,const char *new_text) {
    agent_tool_call c={.name=xstrdup("edit")};
    agent_tool_call_add_arg(&c,"lines",select,strlen(select),false,NULL);
    agent_tool_call_add_arg(&c,"new",new_text,strlen(new_text),false,NULL);
    assert(hy_fields(&c,&agent_line_tool));
    agent_tool_calls_push(calls,&c);
}
static void line_batch_test(void){
    agent_config cfg={0};agent_worker w={.cfg=&cfg};
    agent_focus_file="one.c";agent_numbered=true;
    const char *line[]={"abc\n","\n","abc\n","z\n","x"};
    const char *src="abc\n\nabc\nz\nx";
    put_fixture("one.c",src,strlen(src));
    for(int rev=0;rev<=2;rev++){
        agent_revision=rev;
        const char *view=agent_snapshot_begin("revise");
        assert(view);
        const char *req=strstr(view,"User request:\nrevise");
        const char *file=strstr(view,"1|abc\n2|\n3|abc\n4|z\n5|x");
        assert(req && file && (req<file)==!!rev && !strstr(req+1,"User request:"));
        agent_snapshot_finish(&w,true);
    }
    agent_revision=0;
    const char *msg=agent_snapshot_begin("revise");
    assert(msg && strstr(msg,"1|abc\n2|\n3|abc\n4|z\n5|x"));
    agent_snapshot_finish(&w,true);
    unsigned first,last;
    assert(!unsetenv("DS4_M1_EDIT_SPANS"));
    assert(!hy_line_span("1,5",&first,&last));
    assert(!setenv("DS4_M1_EDIT_SPANS","1",1));
    int n=0;
    for(int style=0;style<4;style++)
    for(int a=1;a<=5;a++)for(int b=a;b<=5;b++)
      for(int c=b+1;c<=6;c++)for(int d=c;d<=(c==6?6:5);d++){
        char one[24],two[24],expected[80]="";
        snprintf(one,sizeof one,"%d%c%d",a,(style&1)?',':'-',b);
        snprintf(two,sizeof two,"%d%c%d",c,(style&2)?',':'-',d);
        for(int j=1;j<=5;j++){
            if(j==a)strcat(expected,b==5?"Q":"Q\n");
            if((j<a || j>b) && (j<c || j>d))strcat(expected,line[j-1]);
        }
        agent_tool_calls calls={0};
        add_lines(&calls,one,"Q");
        if(c<=5)add_lines(&calls,two,"");
        assert(hy_line_batch(&calls) && calls.len==1);
        assert(!strcmp(agent_tool_arg_value(calls.v,"old"),src));
        assert(!strcmp(agent_tool_arg_value(calls.v,"new"),expected));
        agent_tool_calls_free(&calls);n++;
    }
    const char *bad[]={"","0","-1","3-2","9","1-6","3-","4q","1","2-3","9999999999999","3,","3,2","3,4,5","0,2","4,6","3-,5","1,4","2,2","3,99"};
    for(size_t j=0;j<sizeof bad/sizeof *bad;j++){
        agent_tool_calls c={0};add_lines(&c,"2","Q");add_lines(&c,bad[j],"R");
        assert(!hy_line_batch(&c) && c.len==2);agent_tool_calls_free(&c);
    }
    agent_tool_calls c={0};add_lines(&c,"1","first");add_lines(&c,"3","third");
    assert(hy_line_batch(&c));
    put_fixture("one.c","abc\n\nabc\nz\ny",strlen(src));
    char *ans=agent_project_call(&w,c.v);
    assert(strstr(ans,"Tool error:"));free(ans);agent_tool_calls_free(&c);
    agent_clear_versions(&w);agent_focus_file=NULL;agent_numbered=false;
    assert(!unsetenv("DS4_M1_EDIT_SPANS"));
    fprintf(stderr,"line batch %d splices + %zu invalid and one stale\n",n,sizeof bad/sizeof *bad);
}

static void edit_prefix_test(void) {
    assert(!setenv("DS4_M1_EDIT_FIRST","1",1));agent_focus_file="one.c";
    for(int bad=0;bad<4;bad++) {
        agent_config cfg={.if_passing="same",.non_interactive=true,.finish_on_check=true};
        cfg.gen.prompt="repair";cfg.gen.think_mode=DS4_THINK_LOW;
        hy_agent a={0};a.worker.cfg=&cfg;a.remaining=53;
        hy_assistant(&a,true);
        int start=a.history.len;
        uint32_t reset=0;hy4_feedback feedback={0};
        int ids[]={41,bad==1 ? HY_CALL : 42,bad==2 ? 43 : HY_THINK+1,36};
        ds4_tokens r={.v=ids,.len=bad==3?4:3};
        const ds4_tokens *next=hy_request_turn(&a,&r,"thought",&reset,&feedback);
        assert(a.remaining==53-r.len && !a.rounds && !a.worker.files.revisions);
        if (bad) assert(!next && a.rc && !a.fixed_call && a.history.len==start);
        else {
            assert(next && reset==UINT32_MAX && a.fixed_call==15);
            int tail[]={52,HY_VALUE+1,HY_CALL+1,HY_CALLS+1};
            ds4_tokens whole=hy_remember(&a,(ds4_tokens){.v=tail,.len=4});
            assert(whole.v==a.history.v+start && whole.len==19 && hy_visible_start(&whole,true)==3);
            assert(whole.v[3]==HY_CALLS && whole.v[15]==52 && whole.v[18]==HY_CALLS+1);
        }
        ds4_tokens_free(&a.history);
    }
    for (int k=0;k<5;k++){
        agent_config cfg={.if_passing=k==2?NULL:"same",.non_interactive=k!=3,.finish_on_check=k!=4};
        cfg.gen.prompt="fix";cfg.gen.think_mode=DS4_THINK_NONE;
        hy_agent a={0};a.worker.cfg=&cfg;a.remaining=73;agent_numbered=k==1;
        hy_assistant(&a,true);int n=a.history.len;
        hy_begin_edit(&a);
        assert(a.fixed_call==(k==0?12:k==1?14:0));
        int v[]={53,HY_VALUE+1,HY_CALL+1,HY_CALLS+1,HY_CALLS+1};
        int m=a.fixed_call;
        ds4_tokens r=hy_remember(&a,(ds4_tokens){.v=v,.len=5});
        assert(r.len==m+4 && r.v==a.history.v+n && r.v[m]==53 && r.v[m+3]==HY_CALLS+1);
        assert(a.history.v[n+r.len]==HY_END && !a.fixed_call && a.remaining==73);
        if(k<2)assert(r.v[0]==HY_CALLS && r.v[1]==HY_CALL && r.v[6]==HY_KEY &&
                      r.v[7]==(k?'l':'o') && r.v[m-1]==HY_VALUE);
        ds4_tokens_free(&a.history);
    }
    const char *ranges[]={"1","1-3","2-2","0","2-1","4","1-4","1-","-1","1..3","3 0","1-9223372036854775808"};
    agent_numbered=true;
    uint16_t prior=g_file_snapshot.lines;
    g_file_snapshot.lines=3;
    for (int k=0;k<(int)(sizeof ranges/sizeof *ranges);++k) {
        agent_config cfg={.if_passing="same",.non_interactive=true,.finish_on_check=true};
        cfg.gen.prompt="replace";cfg.gen.think_mode=DS4_THINK_NONE;
        hy_agent a={0};a.worker.cfg=&cfg;a.remaining=73;
        hy_assistant(&a,true);int n=a.history.len;
        setenv("DS4_M1_EDIT_RANGE",ranges[k],1);
        assert(hy_begin_edit(&a)==(k<3));
        if(k<3) {
            int m=a.fixed_call,*r=a.history.v+n;
            assert(m==21+(int)strlen(ranges[k]) && r[m-1]==HY_VALUE && r[m-2]==HY_KEY+1);
            assert(r[m-3]=='w' && r[m-4]=='e' && r[m-5]=='n' && r[m-6]==HY_KEY && r[m-7]==HY_VALUE+1);
            for (int j=14;j<m-7;++j) assert(r[j]==ranges[k][j-14]);
        } else assert(!a.fixed_call && a.history.len==n);
        assert(a.remaining==73);
        ds4_tokens_free(&a.history);
    }
    setenv("DS4_M1_EDIT_TAIL","1",1);
    bool ready=g_file_snapshot.receipt_ready;
    g_file_snapshot.receipt_ready=true;
    unsetenv("DS4_M1_LIVE_LINES");
    for (unsigned lines=1;lines<=8192;lines++) {
        g_file_snapshot.lines=lines;
        assert(hy_line_height()==lines);
    }
    g_file_snapshot.receipt_ready=false;
    assert(!hy_line_height());
    g_file_snapshot.receipt_ready=true;
    setenv("DS4_M1_LIVE_LINES","0",1);assert(!hy_line_height());
    unsetenv("DS4_M1_LIVE_LINES");
    setenv("DS4_M1_EDIT_SPANS","1",1);assert(!hy_line_height());
    unsetenv("DS4_M1_EDIT_SPANS");
    g_file_snapshot.lines=3;
    char data[264],want[32],range[32],arg[16];
    unsigned tests=0;
    for (unsigned i=0;i<132;++i) {
        g_file_snapshot.start[i]=2*i;
        g_file_snapshot.data[2*i]=data[2*i]='x';
        g_file_snapshot.data[2*i+1]=data[2*i+1]='\n';
    }
    for (unsigned i=1;i<=12;++i) {
        snprintf(arg,sizeof arg,"%u",i);
        setenv("DS4_M1_EDIT_RANGE",arg,1);
        for (unsigned rows=1;rows<=120;++rows) for (int lf=0;lf<2;++lf) {
            agent_trial t={.trial_name="x",.base=data,.base_len=2*i-1+lf};
            g_file_snapshot.lines=i+rows-1;
            if (rows==1) snprintf(want,sizeof want,"%u",i);
            else snprintf(want,sizeof want,"%u-%u",i,i+rows-1);
            assert(hy_rebind(&t,range) && !strcmp(range,want));
            if (i>1) {
                data[0]='y';
                assert(!hy_rebind(&t,range));
                data[0]='x';
            }
            t.base_len+=2;
            assert(!hy_rebind(&t,range));
            char span[32];
            snprintf(span,sizeof span,"%u-%u",i,i+1);
            setenv("DS4_M1_EDIT_RANGE",span,1);
            assert(hy_rebind(&t,range) && !strcmp(range,want));
            setenv("DS4_M1_EDIT_RANGE",arg,1);
            g_file_snapshot.lines=i-1;
            assert(!hy_rebind(&t,range));
            ++tests;
        }
    }
    fprintf(stderr,"Descendant ranges %u verified\n",tests);
    unsetenv("DS4_M1_EDIT_TAIL");
    /* A replacement may have a common suffix as well as a prefix.
     * Never include a neighboring function in the retry. */
    agent_trial mid={.trial_name="example",.base="P\nold\nQ\n",.base_len=8};
    memcpy(g_file_snapshot.data,"P\nx\ny\nz\nQ\n",10);
    g_file_snapshot.lines=5;
    setenv("DS4_M1_EDIT_RANGE","2",1);
    if (!hy_rebind(&mid,range) || strcmp(range,"2-4")) {
        fprintf(stderr,"Missed the live interior range\n");
        exit(1);
    }
    g_file_snapshot.data[8]='R';
    assert(!hy_rebind(&mid,range));
    g_file_snapshot.data[8]='Q';
    g_file_snapshot.data[0]='R';
    assert(!hy_rebind(&mid,range));
    g_file_snapshot.data[0]='P';
    /* Deletion does not authorize editing Q. */
    memcpy(g_file_snapshot.data,"P\nQ\n",4);
    g_file_snapshot.lines=2;
    assert(!hy_rebind(&mid,range));
    g_file_snapshot.receipt_ready=ready;
    g_file_snapshot.lines=prior;
    unsetenv("DS4_M1_EDIT_RANGE");
    fprintf(stderr,"Range prefill tested\n");
    agent_focus_file=NULL;agent_numbered=false;unsetenv("DS4_M1_EDIT_FIRST");
}

static void changed_check_test(char *src,char *check) {
    for(int k=0;k<2;k++) {
        if(k)setenv("DS4_M1_REVISION_CHECK","1",1);
        else unsetenv("DS4_M1_REVISION_CHECK");
        char dir[]="revision-XXXXXX",detail[1280]={0};
        put_fixture(src,"base",4);
        assert(mkdtemp(dir) && !chdir(dir));
        agent_config cfg={.trial_file=src,.chdir_path=dir,.check_path=check,.finish_on_check=true};
        agent_worker w={.cfg=&cfg};
        assert(agent_trial_start(&w));
        assert(agent_snapshot_begin("review one.c"));
        agent_snapshot_finish(&w,true);
        free(edit_fixture(&w,"base","one"));
        assert(!agent_check_batch(&w,0,detail) && w.check_retried);
        detail[0]=0;
        assert(!agent_check_batch(&w,w.files.revisions,detail) && !*detail);
        free(edit_fixture(&w,"one","two"));
        assert(agent_check_batch(&w,1,detail)==(k?0:-1));
        struct stat st;
        assert(!stat(src,&st) && agent_same_file_version(&st,&w.files.trial.original));
        if(k) {
            assert(strstr(detail,"expected fixed") && !w.files.trial.early);
            free(edit_fixture(&w,"two","fixed"));
            assert(agent_check_batch(&w,2,detail)==1);
            assert(!agent_check_trial(&w,detail,AGENT_FINAL));
            assert(agent_file_changed(&w)==1);
        }
        assert(!stat("tests",&st) && st.st_size==(k?3:2));
        free(w.files.trial.base);free(w.files.trial.passing_copy);agent_clear_versions(&w);
        assert(!chdir(".."));
    }
    unsetenv("DS4_M1_REVISION_CHECK");
    fprintf(stderr,"different trial versions, identical global limits\n");
}

static void repair_test(void);
static void field_test(void) {
    static float score[120044];
    static unsigned next[81][81]; /* [lower already emitted or 0][prefix] */
    int32_t t[24]={120040,13353,120041,120042,16,12,19,120043};
    score[19]=222;score[18]=100;
    assert(hy4_address_pick(score,hy4_address(t,6,3))==18);
    assert(hy4_address_pick(score,hy4_address(t,6,4))==19);
    assert(!hy4_address(t,6,0) && !hy4_address(t,8,4));
    unsigned tested=0;
    for (unsigned h=1;h<=80;h++) {
        memset(next,0,sizeof(next));
        for (unsigned lo=1;lo<=h;lo++) for (unsigned hi=lo;hi<=h;hi++) {
            char buf[20]; snprintf(buf,sizeof(buf),"%u-%u",lo,hi);
            unsigned a=0,b=0;
            for (const char *s=buf;*s;s++) {
                unsigned i=*s=='-'?10:(unsigned)(*s-'0');
                next[a][b]|=1u<<i;
                if (i==10) {next[a][b]|=2048;a=b;b=0;}
                else b=b*10+i;
            }
            next[a][b]|=2048;
        }
        for(unsigned a=0;a<=h;a++) for(unsigned b=0;b<=h;b++) if(next[a][b]) {
            char s[24]={0};unsigned n=4;
            if (a) snprintf(s,sizeof(s),"%u-",a);
            if (b) snprintf(s+strlen(s),sizeof(s)-strlen(s),"%u",b);
            for (unsigned j=0;s[j];j++) t[n++]=s[j]=='-'?12:s[j]-'0'+15;
            assert(hy4_address(t,n,h)==next[a][b]);tested++;
        }
    }
    for (unsigned h=1;h<=8192;h++) {
        char s[24];snprintf(s,sizeof(s),"%u-%u",h,h);
        unsigned n=4;
        for (unsigned j=0;s[j];j++) {
            unsigned k=s[j]=='-'?10:(unsigned)(s[j]-'0');
            assert(hy4_address(t,n,h)&(1u<<k));
            t[n++]=(int32_t)hy4_address_token(k);
        }
        assert(hy4_address(t,n,h)==2048);tested++;
    }
    fprintf(stderr,"Live intervals %u verified\n",tested);
}

static void order_test(void) {
    agent_trial masks={0};
    assert(!agent_cases(&masks,"") && !agent_cases(&masks,"DS4-CASES \n"));
    assert(!agent_cases(&masks,"DS4-CASES 010x"));
    assert(!agent_cases(&masks,"DS4-CASES 11111111111111111111111111111111111111111111111111111111111111111"));
    assert(agent_cases(&masks,"DS4-CASES 101\nok") && masks.last_pass==5);
    assert(!agent_cases(&masks,"DS4-CASES 10") && masks.last_pass==5);
    for (unsigned i=0;i<256;i++) for(unsigned j=0;j<256;j++) {
        bool win=false,loss=false;
        for(unsigned k=1;k<256;k*=2) {
            if ((i&k) && !(j&k)) win=true;
            if ((j&k) && !(i&k)) loss=true;
        }
        assert(agent_superset(i,j)==(win && !loss));
    }
    char source[PATH_MAX],checker[PATH_MAX],detail[1280],dir[]="front-XXXXXX";
    put_fixture("participate","",0);
    assert(realpath("one.c",source) && realpath("participate",checker));
    const char *cmd="#!/bin/sh\nv=$(cat one.c)\n[ \"$v\" = fixed ] && exit 0\necho DS4-CASES $v\nexit 1\n";
    put_fixture(checker,cmd,strlen(cmd));assert(!chmod(checker,0700));
    put_fixture(source,"0000",4);
    assert(mkdtemp(dir) && !chdir(dir));
    agent_config cfg={.trial_file=source,.chdir_path=dir,.check_path=checker,.finish_on_check=true};
    agent_worker w={.cfg=&cfg};
    assert(agent_trial_start(&w));
    assert(agent_snapshot_begin("review one.c"));
    agent_snapshot_finish(&w,true);
    setenv("DS4_M1_PRESERVE_TESTS","1",1); setenv("DS4_M1_REVISION_CHECK","1",1);
    const char *attempt[]={"1100","0011","1000","0010","0111","fixed"};
    const char *seen[]={"0000","1100","0011","1100","0011","0111","fixed"};
    int frontier[]={1,2,2,2,2,2};
    for(int i=0;i<6;i++) {
        unsigned long long before=w.files.revisions;
        free(edit_fixture(&w,seen[i],attempt[i]));
        assert(agent_check_batch(&w,before,detail)==(i==5));
        int count=0;
        for(agent_partial *z=w.files.trial.front;z;z=z->next)++count;
        assert(count==frontier[i]);
        char *data=NULL,error[256];size_t len=0;
        assert(!agent_read_file_bytes("one.c",&data,&len,error,sizeof(error)));
        assert(!strcmp(data,seen[i+1]));
        free(data);
        assert(!agent_read_file_bytes(source,&data,&len,error,sizeof(error)));
        assert(!strcmp(data,seen[0]));free(data);
        if(i<5)assert(strstr(w.files.trial.witness,seen[i+1]));
        if(i==2 || i==3)assert(strstr(w.files.trial.witness,"Restored"));
    }
    assert(!agent_check_trial(&w,detail,AGENT_FINAL));
    assert(agent_file_changed(&w)==1);
    unsetenv("DS4_M1_PRESERVE_TESTS");unsetenv("DS4_M1_REVISION_CHECK");
    free(w.files.trial.base);free(w.files.trial.passing_copy);
    agent_clear_versions(&w);
    assert(!w.files.trial.front && !chdir(".."));
    fprintf(stderr,"Trial order 65536 pairs, 2 real rollbacks\n");
}

static void cross_test(const char *src) {
    /* The two lines can have different lengths. The final one has no LF.
     * Recover either sign, abstain on ambiguity, stale or broken probes. */
    const char *base="initial", *a="first\nfixed\nbottom", *b="up\nfixed\nlast";
    const char *ok[]={"first\nfixed\nlast","up\nfixed\nbottom"};
    char checker[PATH_MAX];
    assert(realpath("check",checker));
    char path[PATH_MAX]; assert(getcwd(path,sizeof path));
    assert(strlen(path)+17<sizeof checker);
    strcpy(checker,path);strcat(checker,"/cross-check");
    const char *rules[]={
        "[ \"$x\" = firstfixedlast ]",
        "[ \"$x\" = upfixedbottom ]",
        "[ \"$x\" = firstfixedlast ] || [ \"$x\" = upfixedbottom ]",
        "exit 1",
        "if [ \"$x\" = firstfixedlast ]; then printf tampered >one.c; exit 0; fi; exit 1",
        "case \"$PWD\" in */.ds4-*) [ \"$x\" = firstfixedlast ];; *) exit 1;; esac",
        "[ \"$x\" = firstfixedlast ]",
        "[ \"$x\" = firstfixedlast ]",
        "if [ \"$x\" = upfixedlast ]; then exit 2; fi; [ \"$x\" = firstfixedlast ]",
        "[ \"$x\" = firstfixedlast ]"};
    for (int k=0;k<10;k++) {
        char script[512],dir[]="cross-XXXXXX",detail[1280]={0};
        int n=snprintf(script,sizeof script,"#!/bin/sh\nx=$(tr -d '\\n' < one.c)\n%s\n",rules[k]);
        assert(n>0 && (size_t)n<sizeof script);
        put_fixture(checker,script,(size_t)n);assert(!chmod(checker,0700));
        put_fixture(src,base,strlen(base));
        assert(mkdtemp(dir) && !chdir(dir));
        agent_config cfg={.trial_file=src,.chdir_path=dir,.check_path=checker,.finish_on_check=true};
        agent_worker w={.cfg=&cfg};
        assert(agent_trial_start(&w));
        assert(agent_snapshot_begin("review one.c"));
        agent_snapshot_finish(&w,true);
        setenv("DS4_M1_CROSS_EDITS",k==6?"0":"1",1);
        if(k==9) setenv("DS4_M1_REVISION_CHECK","1",1);
        free(edit_fixture(&w,base,a));
        assert(agent_check_batch(&w,0,detail)==0);
        free(edit_fixture(&w,a,b));
        int rc=agent_check_batch(&w,1,detail);
        bool picked=k==0||k==1||k==7||k==9;
        assert(rc==(picked?1:-1) && w.files.trial.early==picked);
        struct stat original;
        assert(!stat(src,&original) && agent_same_file_version(&original,&w.files.trial.original));
        if (k==7) put_fixture(src,"alien",5);
        if (picked) assert(agent_check_trial(&w,detail,AGENT_FINAL)==(k==7?-1:0));
        char *got=NULL,error[256];size_t len;
        assert(!agent_read_file_bytes(src,&got,&len,error,sizeof error));
        assert(!strcmp(got,k==7?"alien":picked?ok[k==1]:base));
        free(got);free(w.files.trial.base);free(w.files.trial.passing_copy);
        agent_clear_versions(&w);
        assert(!w.files.trial.previous_failure && !chdir(".."));
        unsetenv("DS4_M1_CROSS_EDITS");unsetenv("DS4_M1_REVISION_CHECK");
    }
    agent_buf x[2]={{0}};
    assert(!agent_cross_lines("a\nb",3,"b\na",3,x));
    assert(!agent_cross_lines("a\nb",3,"b\na\nb",5,x));
    assert(!agent_cross_lines("a\nb\nc\nd\ne",9,"x\nb\ny\nd\nz",9,x));
    assert(!agent_cross_lines("a\0b",3,"b\na",3,x));
    puts("Crossed edits: both directions, ambiguity, stale and false witnesses, off and retry");
}

static void repeated_test(const char *src) {
    char checker[PATH_MAX];
    const char *script="#!/bin/sh\ncat one.c >> calls\ncat one.c\n[ \"$(cat one.c)\" = D ]\n";
    put_fixture("different",script,strlen(script));
    assert(!chmod("different",0700) && realpath("different",checker));
    setenv("DS4_M1_REVISION_CHECK","1",1);
    for (int k=0;k<4;k++) {
        char dir[]="restart-check-XXXXXX",detail[1280]={0};
        put_fixture(src,"X",1);
        assert(mkdtemp(dir) && !chdir(dir));
        agent_config cfg={.trial_file=src,.chdir_path=dir,.check_path=checker,.finish_on_check=true};
        agent_worker w={.cfg=&cfg};
        setenv("DS4_M1_DISTINCT_REPAIRS",k?"1":"0",1);
        assert(agent_trial_start(&w) && agent_snapshot_begin("review one.c"));
        agent_snapshot_finish(&w,true);
        const char *seq=k==2?"XABAB":k==3?"XABACAD":"XABAD";
        for (int j=0;seq[j+1];j++) {
            char a[]={seq[j],0},b[]={seq[j+1],0};
            free(edit_fixture(&w,a,b));
            int r=agent_check_batch(&w,j,detail);
            if (k==2 && j==3) { assert(r<0);break; }
            assert(r==(*b=='D') && agent_trial_evidence_current(&w.files.trial));
            if (k && j>=2 && *b=='A')
                assert(w.files.repeated && strstr(detail,"already failed") && strstr(detail,"output:\nA"));
            else assert(!w.files.repeated);
        }
        exact_text("calls",k==0?"ABAD":k==2?"AB":k==3?"ABCD":"ABD");
        exact_text(src,"X");
        if (k!=2) { assert(!agent_check_trial(&w,detail,AGENT_FINAL));exact_text(src,"D"); }
        free(w.files.trial.base); free(w.files.trial.passing_copy);
        agent_clear_versions(&w);
        assert(!chdir(".."));
    }
    unsetenv("DS4_M1_REVISION_CHECK");unsetenv("DS4_M1_DISTINCT_REPAIRS");
    puts("Distinct repairs: revisits, renewed progress, termination, unchanged control");
}

static void staged_finish_test(void) {
    char src[PATH_MAX],check[PATH_MAX];
    assert(realpath("one.c",src) && realpath("check",check));
    agent_focus_file="one.c";
    agent_receipt[0]="unchanged";
    agent_receipt[1]="changed";
    changed_check_test(src,check);
    repair_test();
    field_test();
    order_test();
    cross_test(src);
    repeated_test(src);
    for(int mode=0;mode<2;mode++) for(int k=0;k<7-mode;k++) {
        agent_focus_file=mode ? NULL : "one.c";
        agent_review_only=k==6;
        char dir[]="staged-XXXXXX",detail[1280]={0};
        const char *base=k==1 ? "fixed" : "original";
        put_fixture(src,base,strlen(base));
        assert(mkdtemp(dir) && !chdir(dir));
        agent_config cfg={.trial_file=src,.chdir_path=dir,.check_path=check,.finish_on_check=true};
        if (!agent_review_only) agent_finish_trial_options(&cfg);
        agent_worker w={.cfg=&cfg};
        assert(agent_trial_start(&w));
        assert(agent_checked_change(&w)<0);
        assert(agent_snapshot_begin("review one.c"));
        agent_snapshot_finish(&w,true);
        assert(agent_check_batch(&w,0,detail)==0 && !w.files.trial.early);
        free(edit_fixture(&w,base,"wrong"));
        assert(agent_check_batch(&w,0,detail)==0 && strstr(detail,"expected fixed"));
        struct stat initial=w.files.trial.original, st;
        assert(!stat(src,&st) && agent_same_file_version(&st,&initial));
        free(edit_fixture(&w,"wrong","fixed"));
        w.files.trial.tool_failed=k==5;
        if(k==5) {
            assert(!agent_check_batch(&w,1,detail) && !w.files.trial.early);
        } else {
            assert(agent_check_batch(&w,1,detail)==1 && w.files.trial.early);
            if(k==2) put_fixture("one.c","stale",5);
            if(k==3) put_fixture(src,"alien",5);
            if(k==4) put_fixture("one.c","fixed",5);
            assert(agent_checked_change(&w)<0);
            assert(agent_check_trial(&w,detail,AGENT_FINAL)==(k<2 || k==6 ? 0 : -1));
            if(k<2 || k==6) {
                assert(agent_checked_change(&w)==(k!=1));
                if (!mode) assert(agent_file_changed(&w)==(k!=1));
                put_fixture("one.c","unrelated",9);
                assert(agent_checked_change(&w)<0);
            } else assert(agent_checked_change(&w)<0);
        }
        assert(!stat("tests",&st) && st.st_size==(k==5?1:2));
        assert(!stat(src,&st) && agent_same_file_version(&st,&initial)==(k!=0&&k!=3));
        char *data=NULL,err[256];size_t len;
        assert(!agent_read_file_bytes(src,&data,&len,err,sizeof err));
        assert(!strcmp(data,k==0?"fixed":k==3?"alien":base));
        free(data);free(w.files.trial.base);free(w.files.trial.passing_copy);
        agent_clear_versions(&w);
        assert(!chdir(".."));
    }
    agent_focus_file=agent_receipt[0]=agent_receipt[1]=NULL;
    agent_review_only=false;
    fprintf(stderr,"staged finish 7 focused and 6 ordinary cases\n");
}

/* Start a real staged edit, discard the worker at the failed-check
 * boundary, re-open in an empty directory. No reconstructed KV or state. */
static void checkpoint_test(void) {
    int edit[]={HY_CALLS,HY_CALL,0,
        HY_KEY,3,HY_KEY+1,HY_VALUE,4,HY_VALUE+1,
        HY_KEY,5,HY_KEY+1,HY_VALUE,6,HY_VALUE+1,HY_CALL+1,HY_CALLS+1};
    const int len=sizeof edit/sizeof *edit;
    char source[PATH_MAX],checker[PATH_MAX],path[PATH_MAX];
    const char *check="#!/bin/sh\necho bad\nexit 1\n";
    put_fixture("f.c","a < b",5);put_fixture("recheck",check,strlen(check));
    assert(!chmod("recheck",0700));
    assert(realpath("f.c",source) && realpath("recheck",checker));
    assert(getcwd(path,sizeof path) && strlen(path)+8<sizeof path);strcat(path,"/turns");
    agent_focus_file="f.c";agent_receipt[0]="same";agent_receipt[1]="changed";
    int cut=0,expected[8192];
    for(int k=0;k<7;k++) {
        char dir[]="restart-XXXXXX"; assert(mkdtemp(dir));
        agent_config cfg={.trial_file=source,.chdir_path=dir,.non_interactive=true,
            .check_path=checker,.if_passing="same",.finish_on_check=true};
        cfg.gen.system="You edit code.";cfg.gen.think_mode=DS4_THINK_NONE;
        cfg.gen.ctx_size=8192;cfg.gen.n_predict=100+k*(k==3);
        cfg.gen.prompt=k==2?"other task":"edit f.c";
        hy_agent a={0};a.worker.cfg=&cfg;
        if (k==4) {
            const char *yes="#!/bin/sh\necho changed\nexit 1\n";
            put_fixture(checker,yes,strlen(yes));assert(!chmod(checker,0700));
        }
        if(k==5) {
            const char *yes="#!/bin/sh\ngrep -q '=' f.c || { echo bad; exit 1; }\n";
            put_fixture(checker,yes,strlen(yes));assert(!chmod(checker,0700));
        }
        if(k==6) {
            put_fixture(checker,check,strlen(check));assert(!chmod(checker,0700));
            FILE *f=fopen(path,"ab");assert(f);fputc('!',f);assert(!fclose(f));
        }
        const char *var=k?"DS4_M1_RESUME":"DS4_M1_CHECKPOINT";
        setenv(var,path,1);
        assert(agent_precheck(&cfg)==1 && hy_checkpoint_open(&a));
        unsetenv(var);
        uint32_t reset=UINT32_MAX;hy4_feedback fb={0};ds4_tokens r={0};
        const ds4_tokens *next=hy_request_turn(&a,&r,NULL,&reset,&fb);
        if(k==0) {
            assert(next && a.remaining==100);
            r=(ds4_tokens){.v=edit,.len=len};
            next=hy_request_turn(&a,&r,"stop",&reset,&fb);
            assert(next && next->len<8192 && a.rounds==1 && a.remaining==100-len);
            cut=next->len;memcpy(expected,next->v,sizeof(int)*cut);
            assert(!fclose(a.log));
        } else {
            assert(!fclose(a.resume));
            if(k==1) {
                assert(next && next->len==cut && !memcmp(next->v,expected,sizeof(int)*cut));
                assert(a.remaining==100-len && a.rounds==1 && a.proposals==1 && !a.rc);
                exact_text("f.c","a <= b");
            } else assert(!next && a.rc);
        }
        exact_text(source,"a < b");
        agent_clear_versions(&a.worker);free(a.worker.files.trial.base);
        free(a.worker.files.trial.passing_copy);ds4_tokens_free(&a.history);
        assert(!chdir(".."));
    }
    agent_receipt[0]=agent_receipt[1]=agent_focus_file=NULL;
    puts("Checkpoint matched. Changed task, budget, witness, checker and partial record refused.");
}

/* Drive the complete tool callback against a real editable target. */
static void preview_dispatch(const int *edit,int n){
    agent_config cfg={0}; cfg.gen.ctx_size=4096;
    for(int apply=0;apply<2;apply++){
        hy_agent a={.phase=apply?HY_APPLY:HY_PREVIEW};
        a.worker.cfg=&cfg;
        put_fixture("f.c","a < b",5);
        ds4_tokens r={.v=(int*)edit,.len=n};
        uint32_t reset=UINT32_MAX;
        a.remaining=n+7;
        hy4_feedback feedback={0};
        const ds4_tokens *next=hy_request_turn(&a,&r,"stop",&reset,&feedback);
        assert(a.remaining==7);
        assert(a.worker.files.revisions==(unsigned)apply);
        if(apply){
            assert(!hy_request_turn(&a,&r,"stop",&reset,&feedback));
            assert(a.rc==1 && a.remaining==7 && a.worker.files.revisions==1);
            cfg.gen.n_predict=512;
            a.phase=HY_DIRECT;
            assert(hy_request(&a,"next request") && a.remaining==512);
            a.rc=0;
        }
        FILE *in=fopen("f.c","rb");
        char bytes[8]={0};
        assert(in && fread(bytes,1,sizeof(bytes),in)>0 && feof(in) && !fclose(in));
        assert(!strcmp(bytes,apply?"a <= b":"a < b"));
        assert(apply?(next && !a.rc):(!next && a.rc==1));
        agent_clear_versions(&a.worker);
        ds4_tokens_free(&a.history);
    }
}

static void keyed_test(hy_agent *a){
    const char *path="ports.txt";
    const char *data="west a 6\r\neast b 5\nwest c 4";
    put_fixture(path,data,strlen(data));
    int fd=open(path,O_RDONLY);
    char key[HY_KEY_BYTES]={0};
    assert(fd>=0 && hy_table_key(fd,strlen(data),"Use west.",key));
    assert(!strcmp(key,"west") && lseek(fd,0,SEEK_CUR)==0);
    assert(!hy_table_key(fd,strlen(data),"west and east",key));
    assert(!hy_table_key(fd,strlen(data),"northwest west.ini west-1",key));
    close(fd);
    setenv("DS4_M1_KEYED_READS","1",1);
    hy_named_reads(a,"Use west in ports.txt");
    agent_tool_call c={.name=xstrdup("search")};
    agent_tool_call_add_arg(&c,"path",path,strlen(path),false,NULL);
    agent_tool_call_add_arg(&c,"query","west",4,false,NULL);
    char *actual=agent_execute_tool_call(&a->worker,&c);
    assert(strstr(actual,"1 west a 6") && strstr(actual,"3 west c 4") && !strstr(actual,"east"));
    int i=0;
    while(i<a->history.len && a->history.v[i]!=HY_RESULT)++i;
    assert(hy_at(&a->history,&i,HY_RESULT));
    for(char *s=actual;*s;s++)assert(hy_at(&a->history,&i,(unsigned char)*s));
    assert(hy_at(&a->history,&i,HY_RESULT+1));
    free(actual);agent_tool_call_free(&c);
    ds4_tokens_free(&a->history);
    const char *bad[]={"west a\nwest b","west a\neast b c","west a\neast west","west a\nnorthwest b"};
    for(int j=0;j<4;j++){
        put_fixture(path,bad[j],strlen(bad[j]));
        fd=open(path,O_RDONLY);
        assert(fd>=0 && !hy_table_key(fd,strlen(bad[j]),"west",key));close(fd);
    }
    unsetenv("DS4_M1_KEYED_READS");
}

static void named_test(void) {
    int saved=open(".",O_RDONLY);
    char dir[]="build/hy4-reads.XXXXXX";
    assert(saved>=0 && mkdtemp(dir) && chdir(dir)==0);
    char big[4097];memset(big,'x',sizeof(big));
    put_fixture("one.c","int x;\n",7);
    static const char crlf[]="#include \"one.c\"\r\n";
    put_fixture("two.h",crlf,sizeof(crlf)-1);
    put_fixture("empty.bin","x\0y",3);
    put_fixture(".hide.c","private",7);
    put_fixture("big.c",big,4097);
    assert(symlink("one.c","link.c")==0);
    assert(mkdir("dir.c",0700)==0);
    assert(mkfifo("pipe.c",0600)==0);
    agent_config cfg={0};cfg.gen.ctx_size=4096;
    hy_agent a={0};a.worker.cfg=&cfg;
    unsetenv("DS4_M1_KEYED_READS");
    unsetenv("DS4_M1_NAMED_READS");
    hy_named_reads(&a,"one.c");
    assert(!a.history.len);
    char req[]="/read ../two.h skip\n  /read one.c without two.h\n";
    FILE *in=fmemopen(req,strlen(req),"r");
    char *line=NULL;
    uint32_t reset=UINT32_MAX;
    assert(in && hy_read_request(&a,in,&line,&reset));
    a.worker.check_retried=true;
    a.worker.files.trial.early=true;
    assert(!strcmp(line,"Read one.c without two.h") && hy_request(&a,line));
    assert(!a.worker.check_retried && !a.worker.files.trial.early);
    assert(!*a.read_first && agent_version_for(&a.worker,"one.c",false));
    assert(!agent_version_for(&a.worker,"two.h",false));
    fclose(in);free(line);
    hy_clear(&a,&reset);
    hy_named_reads(&a,"two.h");
    assert(!a.history.len);
    setenv("DS4_M1_NAMED_READS","1",1);
    hy_named_reads(&a,"../one.c /one.c .hide.c big.c empty.bin link.c dir.c pipe.c");
    assert(!a.history.len);
    cfg.gen.ctx_size=520;
    a.worker.files.more_valid=true;
    hy_named_reads(&a,"one.c");
    assert(!a.history.len && a.worker.files.more_valid);
    assert(!agent_version_for(&a.worker,"one.c",false));
    cfg.gen.ctx_size=4096;
    hy_named_reads(&a,"Compare one.c, `two.h` and one.c.");
    assert(!a.worker.files.more_valid);
    int calls=0,results=0;
    for(int i=0;i<a.history.len;i++){
        calls+=a.history.v[i]==120033;
        results+=a.history.v[i]==120037;
    }
    assert(calls==2 && results==2);
    int pos=0;
    for(int j=0;j<2;j++){
        const char *path=j?"two.h":"one.c";
        char *obs=agent_read_range(&a.worker,path,1,100,false,false,false);
        while(pos<a.history.len && a.history.v[pos]!=120037)++pos;
        assert(hy_at(&a.history,&pos,120037));
        for(char *s=obs;*s;s++)assert(hy_at(&a.history,&pos,(unsigned char)*s));
        assert(hy_at(&a.history,&pos,120038) && hy_at(&a.history,&pos,120025));
        free(obs);
    }
    assert(pos==a.history.len);
    ds4_tokens_free(&a.history);
    keyed_test(&a);
    identity_test(&a.worker);
    version_test(&a.worker);
    check_test(&a.worker);
    trial_test();
    edit_check_test();
    staged_finish_test();
    trial_external_test();
    first_evidence_test();
    staged_request_test();
    line_batch_test();
    edit_prefix_test();
    assert(!fchdir(saved));close(saved);
    unsetenv("DS4_M1_NAMED_READS");
}

static void prepare_test(void) {
    int cwd=open(".",O_RDONLY);
    char dir[]="build/hy4-fix.XXXXXX";
    assert(cwd>=0 && mkdtemp(dir) && !chdir(dir));
    const char *judge="#!/bin/sh\n"
        "if [ ! -e resumed ]; then\n"
        "  echo start > request && read ack < answer || exit 2\n"
        "  touch resumed\n"
        "fi\n"
        "grep -q '^fixed$' part.c\n";
    const char *work="#!/bin/sh\nread flag < ../request && echo ack > ../answer || exit 2\n";
    char src[PATH_MAX],check[PATH_MAX],fix[PATH_MAX],script[512];
    put_fixture("check",judge,strlen(judge));assert(!chmod("check",0700));
    const char *result[]={"fixed","broken","fixed","broken"};
    for (int i=0;i<4;++i) {
        const char *base=i==2?"fixed":"broken";
        char trial[]="attempt-XXXXXX";assert(mkdtemp(trial));
        put_fixture("part.c",base,strlen(base));
        snprintf(script,sizeof script,"%sprintf %%s %s > part.c\nexit %d\n",work,
                 i==1||i==2?"wrong":"fixed",i==3);
        put_fixture("fix",script,strlen(script));assert(!chmod("fix",0700));
        assert(realpath("part.c",src) && realpath("check",check) && realpath("fix",fix));
        assert(!chdir(trial) && !mkfifo("request",0600) && !mkfifo("answer",0600) && !chdir(".."));
        agent_config cfg={.trial_file=src,.chdir_path=trial,.check_path=check,.prepare=fix,
            .finish_on_check=true,.if_passing="same",.non_interactive=true};
        agent_review_only=true;
        agent_focus_file="part.c";agent_receipt[0]="same";agent_receipt[1]="changed";
        assert(agent_precheck(&cfg)==(int)(i==1||i==3));
        for(int k=0;k<2;++k) {
            if(k)assert(!chdir(trial));
            char buf[12]={0};
            int fd=open("part.c",O_RDONLY);assert(fd>=0 && read(fd,buf,sizeof buf)>0);close(fd);
            assert(!strcmp(buf,k?result[i]:base));if(k)assert(!chdir(".."));
        }
        free(prepared_trial.base);free(prepared_trial.passing_copy);
        prepared_trial=(agent_trial){0};
    }
    agent_review_only=false;
    agent_focus_file=agent_receipt[0]=agent_receipt[1]=NULL;
    assert(!fchdir(cwd));close(cwd);
    puts("PREPARE simultaneous test, wrong, correct, unnecessary and declined predictions");
}

static void rivals_test(void) {
    int cwd=open(".",O_RDONLY);
    char dir[]="build/hy4-rivals.XXXXXX";
    assert(cwd>=0 && mkdtemp(dir) && !chdir(dir));
    const char *test="#!/bin/sh\n"
        "case \"$PWD\" in\n"
        "  */.ds4-first-*) echo ready > ../request; read ok < ../answer || exit 2;;\n"
        "  */.ds4-second-*) read ok < ../request || exit 2; echo ready > ../answer;;\n"
        "esac\n"
        "read s < task.txt || :\n"
        "case $s:$PWD in local:*/.ds4-first-*) exit 0;; esac\n"
        "case $s in one|two) exit 0;; mutate) echo two > task.txt; exit 0;; esac\n"
        "exit 1\n";
    put_fixture("check",test,strlen(test));assert(!chmod("check",0700));
    put_fixture("task.txt","base",4);
    char src[PATH_MAX],check[PATH_MAX],first[PATH_MAX],second[PATH_MAX];
    assert(realpath("task.txt",src) && realpath("check",check));
    const char *cases[][3]={{"bad","two","two"},{"one","bad","one"},{"one","two","one"},
                             {"bad","worse","base"},{"one","mutate","base"},{"local","two","two"}};
    for(size_t j=0;j<sizeof cases/sizeof *cases;++j) {
        char trial[]="attempt-XXXXXX";assert(mkdtemp(trial));
        put_fixture("first",cases[j][0],strlen(cases[j][0]));
        put_fixture("second",cases[j][1],strlen(cases[j][1]));
        assert(realpath("first",first) && realpath("second",second));
        assert(!chdir(trial) && !mkfifo("request",0600) && !mkfifo("answer",0600) && !chdir(".."));
        agent_config cfg={.trial_file=src,.chdir_path=trial,.check_path=check,.candidate=first,
                          .finish_on_check=true,.if_passing="same",.non_interactive=true};
        agent_other_candidate=second;
        agent_review_only=true;
        agent_focus_file="task.txt";agent_receipt[0]="same";agent_receipt[1]="selected";
        int rc=agent_precheck(&cfg);
        assert(rc==(j==4?-1:j==3?1:0));
        exact_text(src,"base");
        assert(!chdir(trial));exact_text("task.txt",cases[j][2]);assert(!chdir(".."));
        free(prepared_trial.base);free(prepared_trial.passing_copy);
        prepared_trial=(agent_trial){0};
    }
    agent_review_only=false;
    agent_other_candidate=agent_focus_file=agent_receipt[0]=agent_receipt[1]=NULL;
    assert(!fchdir(cwd));close(cwd);
    puts("RIVALS opposite winners, tie, both fail, revision during check and parent rejection");
}

static void project_paths(void) {
    assert(mkdir("local",0700)==0 && symlink("..","outside")==0);
    assert(symlink("../absent","dangling")==0);
    assert(agent_project_path(".") && agent_project_path("./local/new.c"));
    assert(agent_project_path("local/notes..old") && agent_project_path("missing/new.c"));
    const char *bad[]={"/","/other/file","../next","local/../next","local//..",
                       "outside","./outside/file","dangling"};
    for (size_t i=0;i<sizeof bad/sizeof *bad;++i) assert(!agent_project_path(bad[i]));
    agent_worker w={0};
    for (size_t i=0;i<sizeof agent_file_tools/sizeof *agent_file_tools;++i) {
        agent_tool_call c={.name=xstrdup(agent_file_tools[i].name)};
        agent_tool_call_add_arg(&c,"path","outside",7,false,NULL);
        strcpy(w.files.more_path,"../other");
        char *res=agent_project_call(&w,&c);
        assert(strstr(res,"project-relative"));
        free(res);
        agent_tool_call_free(&c);
    }
}

static void focus_test(void) {
    agent_config cfg={0};
    agent_worker w={.cfg=&cfg};
    FILE *fp=fopen("only.c","w");
    assert(fp && fputs("if (a < b)\n",fp)>=0 && !fclose(fp));
    const char *bad[]={"","/","../only.c",".hidden","local/a","dangling","outside","only.c,"};
    for(size_t i=0;i<sizeof bad/sizeof *bad;++i){
        agent_focus_file=bad[i];
        assert(!agent_snapshot_begin("read only.c") && !g_file_snapshot.count);
    }
    agent_focus_file="only.c";
    assert(agent_snapshot_enabled() && !agent_offered_tool(1));
    assert(agent_find_file_tool("edit")==&agent_focus_edit && !agent_find_file_tool("read"));
    const char *msg=agent_snapshot_begin("inspect other.py");
    assert(msg && strstr(msg,"if (a < b)") && g_file_snapshot.count==1);
    agent_snapshot_finish(&w,true);
    int v[]={HY_CALLS,HY_CALL,0,HY_KEY,3,HY_KEY+1,HY_VALUE,4,HY_VALUE+1,
             HY_KEY,5,HY_KEY+1,HY_VALUE,6,HY_VALUE+1,HY_CALL+1,HY_CALLS+1};
    ds4_tokens r={.v=v,.len=sizeof v/sizeof *v};
    agent_tool_calls calls={0};
    assert(hy_parse_calls(NULL,&r,0,&calls) && calls.len==1);
    char *res=agent_project_call(&w,calls.v);
    assert(w.files.revisions==1 && !strncmp(res,"Edited ",7));
    free(res);
    agent_tool_calls_free(&calls);
    char b[64];
    fp=fopen("only.c","r");
    assert(fp && fgets(b,sizeof b,fp) && !strcmp(b,"if (a <= b)\n") && !fclose(fp));
    agent_clear_versions(&w);
    agent_focus_file=NULL;
}

#include "../hy4/tiles.h"
static void repair_test(void) {
    unsigned checks=0;
    for(unsigned h=0;h<256;h++) for(unsigned d=0;d<256;d++)
        for(unsigned limit=0;limit<=8;limit+=2) {
            uint8_t mask[512]={0},request[512]={0};uint16_t slot[512];
            for(unsigned i=0;i<8;++i) {
                mask[64*i+63]=(h>>i)&1;
                request[64*i+63]=((d>>i)&1)*(1+(i&1));
            }
            unsigned size=hy4_intersect(mask,request,slot,limit);
            unsigned expect=__builtin_popcount(h&d);
            assert(size==(expect<limit?expect:limit));
            for(unsigned j=0;j<8;j++) {
                unsigned count=__builtin_popcount(h&d&((1u<<j)-1));
                int ok=(((h&d)>>j)&1) && count<limit;
                assert((int)mask[64*j+63]==ok);
                assert(slot[64*j+63]==(ok?count:UINT16_MAX));
            }
            ++checks;
        }
    fprintf(stderr,"Physical retained sets %u verified\n",checks);
    {
        uint8_t keep[512]={0},live[512],before[512],used[512];
        uint32_t age[512]={0},prior[512],ref[512],rng=13;
        uint16_t addr[512],saved[512],got[512];
        unsigned width=0;
        memset(addr,0xff,sizeof addr);
        for (unsigned t=0;t<65536+8192;t++) {
            const unsigned limit=t<65536 ? 8 : 512;
            if (t<=65536 || !(t%64)) {
                width=t<65536 ? 8 : 1+(t*157+17)%512;
                memset(age,0,sizeof age);
                memset(keep,0,sizeof keep);
                memset(addr,0xff,sizeof addr);
            }
            unsigned pos=0;
            for (unsigned i=0;i<512;i++) {
                rng=1664525u*rng+1013904223u;
                if (t<65536) {
                    if (i<8 && ((t>>i)&1)) {keep[i]=1;addr[i]=pos++;}
                    live[i]=i<8 && ((t>>(8+i))&1);
                    prior[i]=(i%3)<<23;
                } else {
                    live[i]=((rng>>28)<(t%17));
                    prior[i]=t%7 ? (rng>>5) : 0;
                }
            }
            if (t<65536) {
                unsigned old=pos;
                width=old+(t%(9-old));
                if (!width) width=1;
            }
            memcpy(saved,addr,sizeof addr);memcpy(before,keep,sizeof keep);
            unsigned count=0;
            for (unsigned i=0;i<limit;i++) {
                ref[i]=prior[i]+(uint32_t)(.75*age[i]+(live[i] ? 4194304. : 0.));
                count+=!!(keep[i]||live[i]);
            }
            unsigned added=hy4_admit(width,keep,addr,live,age,prior,got);
            memset(used,0,sizeof used);
            unsigned check=0,nnew=0;
            for (unsigned i=0;i<limit;i++) {
                if (before[i]||live[i]) {
                    unsigned rank=0;
                    if (count>width) for (unsigned j=0;j<limit;j++)
                        if ((before[j]||live[j]) && (ref[j]>ref[i]||(ref[j]==ref[i]&&j<i))) ++rank;
                    assert(keep[i]==(rank<width));
                } else assert(!keep[i]);
                if (!keep[i]) {assert(addr[i]==UINT16_MAX);continue;}
                ++check;
                assert(addr[i]<width && !used[addr[i]]++);
                if (before[i]) assert(saved[i]==addr[i]);
                else {assert(live[i] && nnew<added && got[nnew]==i); ++nnew;}
            }
            assert(added==nnew && check==(width<count?width:count));
        }
        fprintf(stderr,"Online retirement 65536 pairs 8192 transitions\n");
    }
    uint8_t keep[512]={0};
    unsigned checked=0;
    const unsigned losses[]={0,1,10,100,250,300,400,500,750,960,999};
    for (unsigned trial=0;trial<8;trial++) for (unsigned bank=0;bank<256;bank++) {
        for (unsigned i=0;i<8;i++) keep[511-i]=bank>>i&1;
        for (unsigned l=0;l<11;l++) {
            int32_t id[8],read[8]; float original[8],w[8];
            unsigned loss=losses[l],full=0;
            for (unsigned i=0;i<8;i++) {
                id[i]=511-i;original[i]=w[i]=(float)((i*trial+trial+3)%11);
                full+=w[i]*w[i];
            }
            int q=hy4_keep_mass(id,w,8,keep,loss,1,read);
            unsigned minimum=9,chosen=0,got=0,extras=0;
            for (unsigned s=0;s<256;s++) {
                unsigned value=0;
                for (unsigned i=0;i<8;i++) if ((s|bank)>>i&1) value+=original[i]*original[i];
                unsigned cost=__builtin_popcount(s&~bank);
                if (cost<minimum && value*1000>=full*(1000-loss)) minimum=cost;
            }
            double mass=0;
            for (unsigned i=0;i<8;i++) {
                if (id[i]>=0) {
                    assert(id[i]==511-(int)i && w[i]>0);
                    assert(read[i]==(keep[id[i]] ? -1 : id[i]));
                    if (read[i]>=0) ++extras;
                    chosen|=1u<<i;got+=original[i]*original[i];
                } else assert(!w[i] && read[i]==-1);
                mass+=(double)w[i]*w[i];
                if (!loss) assert(!memcmp(w+i,original+i,sizeof(float)));
            }
            assert(q>=0 && extras==(unsigned)q && extras==minimum);
            assert(chosen && got*1000>=full*(1000-loss));
            assert(fabs(mass-full)<.000001*full);
            ++checked;
        }
    }
    fprintf(stderr,"Minimal cold sets %u verified\n",checked);
}

static hy4_tile_plan tiles;
static int32_t route[HY4_TILE_MAX];
static void test_route_packet(void) {
    uint8_t ready[512];
    for (unsigned e=0;e<512;e++) ready[e]=(e%3)==0;
    const unsigned lens[]={1,7,8,9,31,32,33,64,65,255,1024,4096,8192,16384,16385,2029*16,32767,32768};
    unsigned trials=0;
    for (unsigned j=0;j<sizeof lens/sizeof *lens;++j) {
        unsigned n=lens[j];
        for (int mode=0;mode<6;mode++) {
            unsigned count[513]={0}, hot=0;
            for (unsigned i=0;i<n;i++) {
                int32_t e=mode==0 ? -1 : mode==1 ? 0 : mode==2 ? 511 :
                          mode==3 ? (int32_t)(i%513)-1 :
                          mode==4 ? (int32_t)((i*997u+i*i)%513)-1 :
                          (i%5 ? (int32_t)(i%4) : -1);
                route[i]=e;
                count[e<0 ? 512 : e]++;
                if(e>=0 && ready[e]) hot++;
            }
            for (unsigned f=0;f<=8;f+=4) for (int use=0;use<=1;use++) {
                assert(hy4_tile_pack(&tiles,route,n,use?ready:NULL,f)==(use?(int)hot:0));
                unsigned last[513]={0}, got[513]={0}, seen[HY4_TILE_MAX]={0};
                for (int side=0;side<2;side++) for(int small=0;small<2;small++) {
                    const hy4_tile_list *list=small ? tiles.few+side : tiles.big+side;
                    assert(list->size<=HY4_TILE_BOUND);
                    for (unsigned t=0;t<list->size;t++) {
                        const uint32_t *p=list->data+3*t;
                        unsigned e=p[0];
                        assert(e<=512 && p[1]+p[2]<=n && p[2] && p[2]<=32);
                        assert(side==!(use && e<512 && ready[e]));
                        assert(small==(e<512 && count[e]<=f));
                        assert(p[2]==32 || p[2]+got[e]==count[e]);
                        for (unsigned r=p[1];r<p[1]+p[2];r++) {
                            unsigned a=tiles.slots[r];
                            assert(a<n && !seen[a]++ && (route[a]<0 ? 512u : (unsigned)route[a])==e);
                            assert(!got[e] || last[e]<a);
                            last[e]=a;got[e]++;
                        }
                    }
                }
                assert(!memcmp(count,got,sizeof count));
                trials++;
            }
        }
    }
    route[0]=512;
    assert(hy4_tile_pack(&tiles,route,1,ready,8)<0);
    route[0]=-2;
    assert(hy4_tile_pack(&tiles,route,1,ready,8)<0);
    route[0]=0;
    assert(hy4_tile_pack(&tiles,route,HY4_TILE_MAX+1,ready,8)<0);
    /* First fill each bucket once, then send the entire excess to one. */
    for (uint32_t i=0;i<HY4_TILE_MAX;i++) route[i]=i<513 ? (int)i-1 : 511;
    for (uint32_t n=1;n<=HY4_TILE_MAX;n++) {
        uint32_t exact=n<=512 ? n : 512+(n-512+31)/32;
        assert(hy4_tile_bound(n)==exact);
        if (n<=545 || n==HY4_TILE_MAX) {
            assert(hy4_tile_pack(&tiles,route,n,NULL,0)==0);
            assert(tiles.big[1].size==exact);
        }
    }
    assert(tiles.big[1].size==HY4_TILE_BOUND);
    printf("Exact row ownership, stable order, full and partial tiles %u cases\n",trials);
}
static void terminal_test(void) {
    static float score[120037];
    int32_t stop[2]={120025,120026};
    unsigned wrong=0,checked=0;
    int32_t symbols[]={2,120025,120026,120036,120030};
    for (int i=0;i<2;i++) {
        score[2]=1; score[120030]=2; score[120029]=3;
        assert(hy4_span_pick(score,120037,120029,i)==(i?120030u:2u));
        score[120029]=0;
        assert(hy4_span_pick(score,120037,120030,i)==(i?120030u:2u));
        assert(hy4_span_pick(score,120037,2,i)==2);
    }
    for (unsigned j=1,total=5;j<=6;j++,total*=5)
    for (unsigned mask=0;mask<total;mask++)
    for (unsigned budget=1;budget<=j+1;budget++)
    for (unsigned action=0;action<=1;action++) {
        int32_t tok[6];
        for(unsigned i=0,t=mask;i<j;i++,t/=5) tok[i]=symbols[t%5];
        unsigned credit=0,pos=0;
        while (credit<j && credit<budget && tok[credit]!=120025 && tok[credit]!=120026) {
            if (tok[credit++]==120036 && action) break;
        }
        while (pos<j) {
            int32_t id=tok[pos++];
            if (hy4_reply_ends(id,action,budget-pos,stop,2)) break;
        }
        unsigned made=pos-hy4_stop_token(tok[pos-1],stop,2);
        assert(hy4_emitted_drafts(pos,made)==credit);
        assert(hy4_emitted_drafts(j,made)==credit);
        assert(hy4_emitted_drafts(pos,made+1)<=pos);
        wrong+=j!=credit;checked++;
    }
    assert(wrong);
    fprintf(stderr,"terminal credit %u cases, %u overcounts in raw matches\n",checked,wrong);
}
/* Compare the production ring to an unbounded tape. At every wrap
 * replace a suffix and verify all surviving predecessors, including
 * the row overwritten first by a one-slot-too-small ring. */
static void state_ring_test(void) {
    enum { W=5, C=31 };
    float mem[W*C], src[W*C], tape[W*6*C];
    unsigned branches=0, lost=0;
    for (unsigned cap=1;cap<=C;cap++) {
        hy4_state_ring r={mem,cap,W};
        assert(!hy4_state_save(r,0,cap+1,src));
        for (unsigned base=0;base<3*cap;base++) {
            for (unsigned i=0;i<W*cap;i++) tape[W*base+i]=(float)(W*base+i);
            for (unsigned back=0;back<cap;back++) for (unsigned n=1;n<=cap;n++) {
                const unsigned p=base+cap-back, end=p+n;
                assert(hy4_state_save(r,base,cap,tape+W*base));
                assert(!memcmp(hy4_state_at(r,p-1),tape+W*(p-1),W*sizeof(float)));
                for (unsigned i=0;i<W*n;i++) src[i]=-(float)(i+1);
                assert(hy4_state_save(r,p,n,src));
                const unsigned lo=end>base+cap ? end-cap : base;
                for (unsigned t=lo;t<end;t++) {
                    float *want=t<p ? tape+W*t : src+W*(t-p);
                    assert(!memcmp(hy4_state_at(r,t),want,W*sizeof(float)));
                }
                if (cap>1 && n==cap)
                    lost+=memcmp(src,src+W*(cap-1),W*sizeof(float))!=0;
                branches++;
            }
        }
    }
    assert(lost);
    fprintf(stderr,"state ring %u rewrites, %u endpoints cannot alias\n",branches,lost);
}
static void quota_test(void) {
    int mutants=0;
    for(uint32_t left=0;left<=4096;left++) for(uint32_t r=0;r<=4096;r++) {
        uint32_t t=hy4_thought_limit(left,4096,r,true);
        uint32_t old=left>r && r>0?left-r:UINT32_MAX;
        assert(hy4_thought_limit(left,4096,r,false)==old);
        if (!r) {assert(t==UINT32_MAX);continue;}
        assert(t<=left);
        assert(left-t==(left<r ? left:r));
        assert(hy4_thought_limit(4096,left,r,true)==t);
        mutants+=old!=t;
    }
    assert(mutants>0 && hy4_thought_limit(1395,4096,1664,true)==0);
    assert(hy4_thought_limit(1395,4096,1664,false)==UINT32_MAX);
    assert(hy4_thought_limit(2048,4096,1664,true)==384);
    for(unsigned f=0;f<8;f++){
        assert(!hy4_trial_policy((hy4_feedback){0},f));
        assert(hy4_trial_policy((hy4_feedback){.staged=true},f)==(f&1));
        assert(hy4_trial_policy((hy4_feedback){.staged=true,.failed=true},f)==(f&6));
    }
    for(unsigned n=2;n<=8192;n++){
        uint32_t r=hy4_trial_reserve(4,n,2560);
        assert(r<=n/2 && r<=2560 && (r==n/2 || r==2560));
        assert(hy4_thought_limit(n,n,r,true)>=n-n/2);
        assert(hy4_trial_reserve(3,n,2560)==2560);
    }
    assert(hy4_trial_reserve(4,1906,2560)==953);
    const hy4_feedback proposal={.staged=true,.thinking_proposal=true};
    for (uint32_t n=0;n<=8192;n++) {
        uint32_t protected=hy4_action_reserve(proposal,0,n,false,0);
        assert(protected==(n<2816 ? n/2 : 1408));
        assert(!hy4_action_reserve((hy4_feedback){.staged=true},0,n,false,0));
        assert(!hy4_action_reserve(proposal,0,n,true,0));
        assert(hy4_action_reserve(proposal,0,n,true,1024)==1024);
    }
    int32_t codes[]={9,120029,120030},a[8];
    int probes=0;
    for(uint32_t n=0,k=1;n<=7;n++,k*=3)
        for(uint32_t pat=0;pat<k;pat++){
            for(uint32_t i=0,x=pat;i<n;i++,x/=3)a[i]=codes[x%3];
            for(uint32_t start=0;start<2;start++)for(uint32_t m=0;m<10;m++)
            for(uint32_t t=0;t<20;t++){
                uint32_t at=UINT32_MAX;
                bool open=start;
                for(uint32_t p=0;p<=n;p++){
                    if(open && m+p>=t){at=p;break;}
                    if(p<n && a[p]!=9)open=a[p]==120029;
                }
                assert(hy4_close_at(t,m,start,a,n)==at);
                assert(hy4_close_at(UINT32_MAX,m,start,a,n)==UINT32_MAX);
                probes++;
            }
        }
    fprintf(stderr,"quota disagreement %d, prefixes %d\n",mutants,probes);
}
static void spans_test(void){
    unsigned cases=0,witness=0;
    for(unsigned end=1;end<=73;end++)for(unsigned start=0;start<end;start++)
    for(unsigned c=1;c<=15;c++)for(unsigned k=1;k<=8;k++)for(unsigned u=0;u<3;u++){
        unsigned split=(unsigned[]){0,(start+end)/2,start+1}[u];
        unsigned p=start;
        while(p<end) {
            hy4_span a[HY4_TILES];
            unsigned m=hy4_spans(a,k,p,end,c,split);
            assert(m>0 && m<=k);
            for(unsigned t=0;t<m;t++){
                unsigned next=p+c;
                if(next>end)next=end;
                if(p<split && split<next){witness++;next=split;}
                assert(a[t].pos==p && a[t].n==next-p);
                p=next;
            }
            assert(m==k || p==end);
        }
        cases++;
    }
    assert(witness);
    printf("tile partitions %u, broken split controls %u\n",cases,witness);
}

#ifdef __APPLE__
#include "../hy4/memory_guard.h"
static void memory_test(void) {
    hy4_vm_reading a={.physical=64*HY4_GIB,.wired=14*HY4_GIB,.anonymous=13*HY4_GIB,
        .compressed=4*HY4_GIB,.swap=600ULL<<20,.available=2*HY4_GIB};
    hy4_memory_state w={.initial_swap=a.swap};
    hy4_vm_reading r=a;
    r.compressed+=HY4_GIB;
    assert(!hy4_vm_violation(&w,r));
    r.wired=r.physical;
    assert(hy4_vm_violation(&w,r));
    r=a; r.compressed=33*HY4_GIB;
    assert(!hy4_vm_violation(&w,r));
    ++r.compressed;
    assert(hy4_vm_violation(&w,r));
    r=a; r.swap+=1999999999ULL;
    assert(!hy4_vm_violation(&w,r));
    ++r.swap;
    assert(hy4_vm_violation(&w,r));
    w.initial_swap=UINT64_C(2000000001);
    r.swap=13*HY4_GIB/4-1;
    assert(hy4_can_grow(r,HY4_GIB));
    ++r.swap;
    assert(!hy4_can_grow(r,HY4_GIB) && !hy4_vm_violation(&w,r));
    r.swap=3999999999ULL;
    assert(!hy4_vm_violation(&w,r));
    ++r.swap;
    assert(hy4_vm_violation(&w,r));
    w.initial_swap=3545104384;
    r.swap=w.initial_swap+16384;
    assert(!hy4_vm_violation(&w,r));
    r.swap=0;
    assert(!hy4_vm_violation(&w,r));
    puts("Memory: bound net growth, total swap and physical footprint separately.");
}
#endif

int main(void){
#ifdef __APPLE__
    memory_test();
#endif
    for(unsigned layer=1;layer<=41;++layer){
        uint64_t set=UINT64_C(1)<<(layer-1);
        for(unsigned il=0;il<=42;++il){
            assert(hy4_device_layer(il,350,set)==(il==layer));
            assert(!hy4_device_layer(il,0,set));
            assert(hy4_device_layer(il,1000,0)==(il>0 && il<42));
        }
    }
    spans_test();
    state_ring_test();
    quota_test();
    terminal_test();
    assert(!strcmp(hy_effort(DS4_THINK_NONE),"no_think"));
    assert(!strcmp(hy_effort(DS4_THINK_HIGH),"high"));
    assert(!strcmp(hy_effort(DS4_THINK_MAX),"max"));
    for (int j=0;j<=100;j++)
        assert(!strcmp(hy_effort((ds4_think_mode)(DS4_THINK_LEVEL_BASE+j)),
            j==0?"no_think":j<=50?"low":j==100?"max":"high"));
    int ids[]={11,12,HY_THINK+1,HY_CALLS};
    ds4_tokens ans={.v=ids,.len=4};
    assert(hy_visible_start(&ans,true)==3 && !hy_visible_start(&ans,false));
    ans.len=2;
    assert(hy_visible_start(&ans,true)==-1);
    ids[0]=HY_CALLS;
    assert(hy_visible_start(&ans,true)==-1);
    ids[0]=HY_THINK+1;
    assert(hy_visible_start(&ans,true)==1);
    assert(hy4_end_action(HY_CALLS+1) && !hy4_end_action(HY_CALL+1) && !hy4_end_action(HY_CALLS));
    test_route_packet();
    interactive_test();
    clear_test();
    simultaneous_save_test();
    restore_test();
    prepare_test();
    rivals_test();
    named_test();
    preview_test();
    prefix_test();
    registry_test();
    int v[]={HY_CALLS,HY_CALL,0,HY_KEY,1,HY_KEY+1,HY_VALUE,2,HY_VALUE+1,
        HY_KEY,3,HY_KEY+1,HY_VALUE,4,HY_VALUE+1,
        HY_KEY,5,HY_KEY+1,HY_VALUE,6,HY_VALUE+1,HY_CALL+1,HY_CALLS+1,HY_CALLS+1,7};
    int n=sizeof(v)/sizeof(*v);
    int saved=open(".",O_RDONLY);
    char dir[]="build/hy4-dispatch.XXXXXX";
    assert(saved>=0 && mkdtemp(dir) && chdir(dir)==0);
    project_paths();
    focus_test();
    preview_dispatch(v,n-2);
    checkpoint_test();
    assert(!fchdir(saved));close(saved);
    for(int i=0;i<n-2;i++)expect(v,i,false);
    expect(v,n-2,true); expect(v,n-1,true);
    expect(v,n,false);
    /* Complete valid first edit followed by an edit with no arguments. */
    int bad[32];
    memcpy(bad,v,(n-3)*sizeof(int));
    int z=n-3;
    bad[z++]=HY_CALL;bad[z++]=0;bad[z++]=HY_CALL+1;bad[z++]=HY_CALLS+1;
    expect(bad,z,false);
    v[16]=7;expect(v,n-1,false);v[16]=5;
    setenv("DS4_COMPACT_EDIT","1",1);
    char *msg=agent_edit_result("a.c",1,1,0,"x",1,1,"old/new replacement");
    assert(!strcmp(msg,"Edited a.c lines 1-1.\n"));free(msg);
    msg=agent_edit_result("a.c",1,1,1,"x\ny",3,2,"old/new replacement");
    assert(strstr(msg,"Line shift"));free(msg);
    unsetenv("DS4_COMPACT_EDIT");
    v[n-1]=HY_CALL;expect(v,n,false);
    v[16]=3;expect(v,n-1,false);
    puts("Hy4 tool parser passed");
}
