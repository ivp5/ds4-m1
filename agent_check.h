/* Single coordinator, at most two isolated branches. Drain both pipes before
 * choosing in caller order. A fast failure cannot mask a slow success. */
typedef struct {
    const char *dir, *program;
    pid_t pid;
    int code;
    size_t used;
    char detail[1025];
} agent_probe;

static int agent_start_probe(const char *path,agent_probe *test) {
    int fd[2];
    if (agent_pipe(fd, false)) { perror("ds4-agent: check pipe"); return -1; }
    posix_spawn_file_actions_t fa;
    pid_t pid;
    char *argv[] = {(char *)path, NULL};
    int err = posix_spawn_file_actions_init(&fa);
    if (!err) {
        err = posix_spawn_file_actions_addclose(&fa, fd[0]);
        if (!err) err = posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
        if (!err) err = posix_spawn_file_actions_adddup2(&fa, fd[1], STDOUT_FILENO);
        if (!err) err = posix_spawn_file_actions_adddup2(&fa, fd[1], STDERR_FILENO);
        if (!err) err = posix_spawn_file_actions_addclose(&fa, fd[1]);
#if defined(__APPLE__) && __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 260000
        if (!err && test->dir) err=posix_spawn_file_actions_addchdir(&fa,test->dir);
#else
        if (!err && test->dir) err=posix_spawn_file_actions_addchdir_np(&fa,test->dir);
#endif
        if (!err) err = posix_spawn(&pid, path, &fa, NULL, argv, environ);
        posix_spawn_file_actions_destroy(&fa);
    }
    close(fd[1]);
    if (err) {
        close(fd[0]);
        fprintf(stderr, "ds4-agent: check could not start: %s\n", strerror(err));
        return -1;
    }
    test->pid=pid;
    return fd[0];
}

static int agent_run_probes(const char *path,agent_probe *tests,int count) {
    struct pollfd p[2]={{.fd=-1,.events=POLLIN},{.fd=-1,.events=POLLIN}};
    for (int j=0;j<count;++j) {
        p[j].fd=agent_start_probe(tests[j].program?tests[j].program:path,&tests[j]);
        if (p[j].fd<0) goto failed;
    }
    /* The caller's foreground checker owns its run limit. Drain both pipes
     * to EOF before waiting for either child, including output past the
     * diagnostic prefix. Never kill a healthy build based on its age. */
    for (int left=count;left;) {
        if (poll(p,count,-1)<0) {
            if (errno==EINTR) continue;
            goto failed;
        }
        for (int j=0;j<count;j++) if (p[j].revents) {
            agent_probe *a=&tests[j];
            char buf[4096];
            ssize_t n=read(p[j].fd,buf,sizeof buf);
            if (n<0 && (errno==EINTR || errno==EAGAIN)) continue;
            if (n<0) goto failed;
            if (!n) {
                close(p[j].fd);
                p[j].fd=-1;
                --left;
                continue;
            }
            size_t room=sizeof a->detail-1-a->used;
            size_t take=(size_t)n<room ? (size_t)n : room;
            memcpy(a->detail+a->used,buf,take);
            a->used+=take;
            a->detail[a->used]=0;
        }
    }
    int rc=0;
    for (int j=0;j<count;j++) {
        agent_probe *a=&tests[j];
        int status;
        pid_t child;
        do child=waitpid(a->pid,&status,0); while (child<0 && errno==EINTR);
        a->pid=0;
        if (child<0 || !WIFEXITED(status)) { rc=-1; continue; }
        a->code=WEXITSTATUS(status);
        fprintf(stderr,"ds4-agent: %s%scheck exit %d%s%s\n",a->dir?a->dir:"project",
                a->dir?" branch ":" ",a->code,a->used?": ":"",a->detail);
        if (a->code>1) rc=-1;
    }
    if (!rc) return 0;
failed:
    for (int j=0;j<count;++j) {
        if (p[j].fd>=0) close(p[j].fd);
        pid_t pid=tests[j].pid;
        if (!pid) continue;
        kill(pid,SIGKILL);
        while (waitpid(pid,NULL,0)<0 && errno==EINTR) {}
    }
    fprintf(stderr,"ds4-agent: project check interrupted or failed to run\n");
    return -1;
}

/* The caller fixes the case order for one trial. Only its checker can
 * grant success. A mask can name a better failed branch, never a winner. */
static bool agent_cases(agent_trial *a, const char *s) {
    if (strncmp(s,"DS4-CASES ",10)) return false;
    uint64_t pass=0;unsigned n=0;
    for(s+=10;*s=='1'||*s=='0';s++) {
        if (++n>64) return false;
        pass=(pass<<1)|(unsigned)(*s=='1');
    }
    if (!n || (*s && *s!='\n') || (a->width && n!=a->width)) return false;
    a->width=n;a->last_pass=pass;
    return true;
}
static bool agent_superset(uint64_t prior,uint64_t next) {
    return prior!=next && !(next & ~prior);
}
static int agent_branch(agent_worker *w,char *candidate,size_t len,char detail[1280],
                        char *err,size_t errlen) {
    agent_trial *a=&w->files.trial;
    uint64_t pass=a->last_pass;
    for (agent_partial *v=a->front;v;v=v->next) if(agent_superset(v->passed,pass)) {
        if (agent_replace_file(w,a->trial_name,v->data,v->len,candidate,len,err,errlen)) return -1;
        snprintf(detail,1280,"Last edit lost passing cases and gained none. Restored the revision below.\n%.1180s",v->evidence);
        fprintf(stderr,"ds4-agent: restored %llx after %llx\n",(unsigned long long)v->passed,(unsigned long long)pass);
        a->last_pass=v->passed;
        return 1;
    }
    for (agent_partial **p=&a->front;*p;) {
        agent_partial *v=*p;
        if (v->passed==pass || agent_superset(pass,v->passed)) { *p=v->next;free(v); }
        else p=&v->next;
    }
    agent_partial *v=xmalloc(sizeof(*v)+len);
    v->passed=pass;v->len=len;
    memcpy(v->data,candidate,len);
    snprintf(v->evidence,sizeof v->evidence,"%s",detail);
    v->next=a->front;a->front=v;
    return 0;
}

/* Only the checked pair planner can act on a second negative witness.
 * Ordinary callers get the three outcomes pass, retry or stop. */
enum { AGENT_CHECK_LIMIT = -2 };
static int agent_project_probe(agent_worker *w, char feedback[1280]) {
    if (!w->cfg->check_path) return 0;
    agent_probe probes[2]={{0},{.dir=w->preparing,.program=w->cfg->prepare}};
    if (agent_run_probes(w->cfg->check_path,probes,w->preparing?2:1)) return -1;
    if (probes[1].code) w->preparing=NULL;
    const agent_probe *test=probes;
    if (!test->code) return 0;
    const char *mode=getenv("DS4_M1_PRESERVE_TESTS");
    if (mode && !strcmp(mode,"1") && w->cfg->finish_on_check &&
        !agent_cases(&w->files.trial,test->detail)) {
        fprintf(stderr,"ds4-agent: checker must return a fixed public case vector\n");
        return -1;
    }
    if (w->check_retried) return AGENT_CHECK_LIMIT;
    w->check_retried=true;
    snprintf(feedback,1280,"The project check failed on the current files. Repair the failure before returning the requested final answer.\nCheck output:\n%s",test->detail);
    return 1;
}

static int agent_project_check(agent_worker *w, char feedback[1280]) {
    int r=agent_project_probe(w,feedback);
    return r<0 ? -1 : r;
}

/* Opt in only for a checker whose input is the staged bytes alone. A
 * file version still controls ownership and release. Failure evidence
 * belongs to content. There is no cached success. */
static agent_partial **agent_failures(agent_worker *w, size_t n) {
    const char *mode=getenv("DS4_M1_DISTINCT_REPAIRS");
    return mode && !strcmp(mode,"1") && w->cfg->finish_on_check &&
           !w->files.trial.width ? &w->files.failed[n % AGENT_VERSION_BUCKETS] : NULL;
}

static void agent_failed(agent_partial **slot,const char *data,size_t n,const char *evidence) {
    agent_partial *v=xmalloc(sizeof *v+n);
    v->len=n;
    memcpy(v->data,data,n);
    snprintf(v->evidence,sizeof v->evidence,"%s",evidence);
    v->next=*slot;
    *slot=v;
}

/* A failed fast path hands the same revision to either inference backend. */
static agent_trial prepared_trial;

/* An opt-in branch owns one existing source file. No model write or failed
 * check is ever replayed on the original. Keep the branch for inspection. */
static bool agent_trial_start(agent_worker *w) {
    agent_trial *a=&w->files.trial;
    if (prepared_trial.trial_name) {
        *a=prepared_trial;
        prepared_trial=(agent_trial){0};
        agent_partial **slot=agent_failures(w,a->base_len);
        if (slot && a->witness[0] && !a->passing_copy)
            agent_failed(slot,a->base,a->base_len,a->witness);
        w->files.trial_tip=&a->tip;
        return true;
    }
    const char *src = w->cfg->trial_file;
    a->trial_name = strrchr(src, '/') + 1;
    char error[256] = "expected a regular file with one link";
    if (lstat(src, &a->original) || !S_ISREG(a->original.st_mode) || a->original.st_nlink != 1 ||
        agent_read_file_bytes(src, &a->base, &a->base_len, error, sizeof(error))) {
        fprintf(stderr,"ds4-agent: trial source %s: %s\n",src,error);
        return false;
    }
    int fd = open(a->trial_name, O_WRONLY|O_CREAT|O_EXCL, 0600);
    if (fd < 0) { perror("ds4-agent: cannot create trial copy"); return false; }
    FILE *fp = fdopen(fd,"wb");
    if (!fp) { close(fd); return false; }
    bool ok = fwrite(a->base,1,a->base_len,fp)==a->base_len &&
              !fflush(fp) && !fstat(fd,&a->tip);
    if (fclose(fp) || !ok) { perror("ds4-agent: writing trial copy"); return false; }
    w->files.trial_tip=&a->tip;
    return true;
}

enum check_point { AGENT_INITIAL, AGENT_EDITED, AGENT_OFFER, AGENT_FINAL };

static int agent_trial_probe(agent_worker *w, char feedback[1280], enum check_point point) {
    agent_trial *a=&w->files.trial;
    if (!a->trial_name) return agent_project_check(w,feedback);
    a->result=TRIAL_PENDING;
    const char *src=w->cfg->trial_file;
    struct stat before, after;
    char error[256]="trial copy changed or unavailable";
    char *candidate=NULL;
    size_t len=0;
    int result=-1;
    if (lstat(a->trial_name,&before) || !S_ISREG(before.st_mode) || before.st_nlink!=1 ||
        !agent_same_file_version(&before,&a->tip)) goto failed;
    bool live=w->cfg->check_edits || point==AGENT_OFFER || (w->cfg->finish_on_check && point==AGENT_EDITED);
    bool release=(live || a->early) && point==AGENT_FINAL;
    if (release) {
        if (!agent_same_file_version(&a->tested,&before)) goto failed;
        if (!a->passing_copy) {
            snprintf(error,sizeof(error),"last staged test failed, no passing edit");
            goto failed;
        }
        int fd = open(a->trial_name, O_RDONLY|O_CLOEXEC|O_NONBLOCK|O_NOFOLLOW);
        if (fd < 0) goto failed;
        len = (size_t)before.st_size;
        int different = agent_bytes_differ(fd, a->passing_copy, len);
        close(fd);
        if (different) goto failed;
        candidate = a->passing_copy;
    } else if (agent_read_file_bytes(a->trial_name,&candidate,&len,error,sizeof(error)) ||
               (uintmax_t)before.st_size != len) goto failed;
    bool changed=len!=a->base_len || memcmp(a->base,candidate,len);
    if (point==AGENT_INITIAL && changed) goto failed;
    /* An edited trial has its own test and witness. The ordinary unedited
     * request still gets at most one retry. The request keeps both limits. */
    if (point==AGENT_EDITED && w->cfg->finish_on_check && w->check_retried &&
        !agent_same_file_version(&before,&a->tested)) {
        const char *mode=getenv("DS4_M1_REVISION_CHECK");
        if (mode && !strcmp(mode,"1")) w->check_retried=false;
    }
    agent_partial **slot=point==AGENT_EDITED ? agent_failures(w,len) : NULL;
    agent_partial *old=slot ? *slot : NULL;
    while (old && (old->len!=len || memcmp(candidate,old->data,len))) old=old->next;
    int check=release ? 0 : old ? 1 : agent_project_probe(w,feedback);
    if (lstat(a->trial_name,&after) || !agent_same_file_version(&before,&after)) goto failed;
    if (lstat(src,&after) || !agent_same_file_version(&a->original,&after)) {
        snprintf(error,sizeof(error),"source changed during trial");
        goto failed;
    }
    if (check<0) { result=check; goto done; }
    if (slot) {
        if (old) {
            fprintf(stderr,"ds4-agent: repeated failed bytes, %s\n",w->files.repeated?"no new proposal":"reconsidering");
            if (w->files.repeated) goto done;
            snprintf(feedback,1280,"This exact file already failed. Trace the counterexample before trying a different repair.\n%.1180s",old->evidence);
            w->check_retried=true;
        } else if (check && !a->width) agent_failed(slot,candidate,len,feedback);
        w->files.repeated=old!=NULL;
    }
    if (live && !release) {
        /* Only a tested revision may cross into the project. Failed edits
         * return evidence in their tool receipt, before any success claim. */
        if (w->cfg->check_edits) w->check_retried=false;
        if (check && a->width && point==AGENT_EDITED && w->cfg->finish_on_check) {
            int chosen=agent_branch(w,candidate,len,feedback,error,sizeof(error));
            if(chosen<0)goto failed;
            if(chosen)before=a->tip;
        }
        a->tested=before;
        free(a->passing_copy);
        a->passing_copy=check ? NULL : candidate;
        if (!check) candidate=NULL;
        snprintf(a->witness,sizeof(a->witness),"%s",check ? feedback : "Project check passed.");
        result=check;
        goto done;
    }
    if (check) { result=check; goto done; }
    if (changed && agent_review_only) {
        fprintf(stderr,"ds4-agent: checked proposal in %s/%s, source left unchanged\n",
                w->cfg->chdir_path,a->trial_name);
    } else if (changed) {
        w->files.trial_tip=NULL; /* Final replacement targets the original, not the copy. */
        agent_observe(w,src,&a->original);
        if (agent_replace_file(w,src,candidate,len,a->base,a->base_len,error,sizeof(error))) goto failed;
    }
    /* The comparison belongs to these tested bytes. No attachment is needed
     * to know whether the completed transaction changed the file. */
    if (point==AGENT_FINAL) {
        a->tested=before;
        a->result=changed ? TRIAL_CHANGED : TRIAL_SAME;
    }
    result=0;
    goto done;
failed:
    fprintf(stderr,"ds4-agent: trial failed: %s\n",error);
done:
    if (candidate != a->passing_copy) free(candidate);
    return result;
}

static int agent_check_trial(agent_worker *w, char feedback[1280], enum check_point point) {
    int r=agent_trial_probe(w,feedback,point);
    return r<0 ? -1 : r;
}

/* Run a caller's proposed file as bytes through the normal transaction. No
 * parsing of suggested code, no model tokens, no writes to a failed source.
 * Zero means delivered, one hands back the initial state for inference. */
static int agent_try_bytes(agent_worker *w,const char *data,size_t n) {
    agent_trial *a=&w->files.trial;
    char error[256], evidence[1280];
    int rc;
    if (n==a->base_len && !memcmp(a->base,data,n)) return 1;
    if (agent_replace_file(w,a->trial_name,data,n,a->base,a->base_len,error,sizeof(error))) goto fail;
    w->check_retried=false;
    rc=agent_check_trial(w,evidence,AGENT_OFFER);
    if (rc<0) return -1;
    if (rc>0) {
        if (agent_replace_file(w,a->trial_name,a->base,a->base_len,data,n,error,sizeof(error))) goto fail;
        a->tested=(struct stat){0};
        fprintf(stderr,"ds4-agent: candidate failed, restored initial trial\n");
    } else {
        a->early=true;
        if (agent_check_trial(w,evidence,AGENT_FINAL) || !agent_emit_receipt(w)) rc=-1;
        else fprintf(stderr,"ds4-agent: checked candidate accepted, skipped inference\n");
    }
    return rc;
fail:
    fprintf(stderr,"ds4-agent: candidate: %s\n",error);
    return -1;
}

/* Both investigations see their own copy. The winner must pass again under
 * the actual delivery path. A test that depends on its cwd cannot certify
 * the parent. Failed copies remain available in the caller's trial folder. */
static int agent_probe_offers(agent_worker *w, const char *data[2], const size_t len[2]) {
    char paths[2][PATH_MAX];
    char dir[2][32]={".ds4-first-XXXXXX",".ds4-second-XXXXXX"};
    char err[256];
    struct stat tip[2];
    agent_probe probes[2]={{0}};
    for (int i=0;i<2;i++) {
        if (!mkdtemp(dir[i]) ||
            snprintf(paths[i],PATH_MAX,"%s/%s",dir[i],w->files.trial.trial_name)>=PATH_MAX ||
            agent_replace_file(NULL,paths[i],data[i],len[i],NULL,0,err,sizeof err)!=AGENT_REPLACED ||
            lstat(paths[i],&tip[i])) return -1;
        probes[i].dir=dir[i];
    }
    if (agent_run_probes(w->cfg->check_path,probes,2)) return -1;
    for (int i=0;i<2;i++) {
        struct stat st;
        if (lstat(paths[i],&st) || !agent_same_file_version(&tip[i],&st)) {
            fprintf(stderr,"ds4-agent: branch changed while checked\n");
            return -1;
        }
    }
    return (!probes[0].code) | ((!probes[1].code)<<1);
}

/* Isolated success nominates a file. Only the real directory decides.
 * A declined offer restores the base before the next distinct offer.
 * A failed transaction never authorizes another attempt. */
static int agent_offers(agent_worker *w, const char *first, const char *second) {
    const char *path[2]={first,second};
    char *data[2]={0}, err[256]="expected a regular file";
    size_t len[2];
    int rc=-1;
    for (int i=0;i<2 && path[i];i++) {
        struct stat st;
        if (lstat(path[i],&st) || !S_ISREG(st.st_mode) ||
            agent_read_file_bytes(path[i],&data[i],&len[i],err,sizeof err)) {
            fprintf(stderr,"ds4-agent: candidate: %s\n",err);
            goto done;
        }
    }
    /* Identical offers are one ordinary candidate. Only distinct files
     * need separate branch directories or concurrent test processes. */
    const bool pair=second && (len[0]!=len[1] || memcmp(data[0],data[1],len[0]));
    const char *buffers[]={data[0],data[1]};
    int mask=pair ? agent_probe_offers(w,buffers,len) : 1;
    if (mask<0) goto done;
    if (mask==3) fprintf(stderr,"ds4-agent: both distinct files passed the supplied check in isolation. "
                         "Trying them in argument order. Review the difference.\n");
    rc=1;
    for (int i=0;i<2 && rc==1;i++)
        if (mask & (1<<i)) rc=agent_try_bytes(w,data[i],len[i]);
done:
    free(data[0]); free(data[1]);
    return rc;
}

static int agent_precheck(agent_config *cfg) {
    if (!cfg->if_passing && !cfg->candidate && !cfg->check_edits) return 1;
    const double start=now_sec();
    static agent_worker w;
    memset(&w,0,sizeof(w));
    w.cfg=cfg;
    int saved=open(".",O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (saved<0) { perror("ds4-agent: saving working directory"); return -1; }
    int rc=-1;
    if (chdir(cfg->chdir_path)) { perror("ds4-agent: --chdir"); goto done; }
    if (!agent_trial_start(&w)) goto done;
    /* The staged copy owns its exact original and current version.
     * Only an inference attempt needs the bounded text attachment. */
    agent_observe(&w,w.files.trial.trial_name,&w.files.trial.tip);
    char feedback[1280];
    /* The predictor sees an isolated copy. Even its "success" only
     * supplies a candidate for the ordinary independent checker. */
    char dir[]=".ds4-prepare-XXXXXX",path[PATH_MAX];
    if (cfg->prepare) {
        const agent_trial *a=&w.files.trial;
        if (!mkdtemp(dir) || snprintf(path,sizeof path,"%s/%s",dir,a->trial_name)>=PATH_MAX ||
            agent_replace_file(NULL,path,a->base,a->base_len,NULL,0,feedback,sizeof feedback)!=AGENT_REPLACED)
            goto done;
        w.preparing=dir;
    }
    int check=agent_check_trial(&w,feedback,AGENT_INITIAL);
    const uint64_t original_pass=w.files.trial.last_pass;
    bool proposed=w.preparing!=NULL;
    w.preparing=NULL;
    if (check<0) goto done;
    if (!check && cfg->if_passing) {
        rc=puts(cfg->if_passing)<0 || fflush(stdout) ? -1 : 0;
        if (!rc) fprintf(stderr,"ds4-agent: initial check passed, skipped inference\n");
    } else if (check && (proposed || cfg->candidate)) {
        rc=agent_offers(&w,proposed ? path : cfg->candidate,agent_other_candidate);
    } else rc=1;
    /* Inference starts on the original in every fallback. A proposal that
     * failed there may neither supply nor suppress that file's evidence. */
    if (rc==1 && check) {
        agent_trial *a=&w.files.trial;
        a->last_pass=original_pass;
        a->tested=a->tip;
        snprintf(a->witness,sizeof a->witness,"%s",feedback);
    }
done:
    if (fchdir(saved)) { perror("ds4-agent: restoring working directory"); rc=-1; }
    close(saved);
    agent_clear_versions(&w);
    if (rc==1) prepared_trial=w.files.trial;
    else {
        free(w.files.trial.base);
        free(w.files.trial.passing_copy);
    }
    w.files.trial=(agent_trial){0};
    if (!rc) fprintf(stderr,"ds4-agent: %.3f s without loading the model, 0 generated tokens (%s)\n",
                     now_sec()-start, !check ? "original" : cfg->prepare ? "local fixer" : "supplied file");
    return rc;
}

/* The checker observes a revision, regardless of how it is displayed or
 * which tools the caller makes available. Restoration binds a new tip. */
static bool agent_trial_evidence_current(const agent_trial *a) {
    struct stat now;
    return !a->witness[0] || (a->trial_name && !lstat(a->trial_name,&now) &&
        agent_same_file_version(&a->tested,&a->tip) &&
        agent_same_file_version(&a->tip,&now));
}

/* Two failed files, two runs of differing lines separated by unchanged
 * text. There are exactly two untested combinations. Use byte slices, so
 * a final line without a newline stays that way. No alignment guesses. */
static bool agent_cross_lines(const char *a,size_t na,const char *b,size_t nb,agent_buf out[2]) {
    size_t i=0,j=0,sa=0,sb=0;
    unsigned runs=0;
    bool diff=false;
    if (memchr(a,0,na) || memchr(b,0,nb)) return false;
    while (i<na && j<nb) {
        const char *e=memchr(a+i,'\n',na-i),*f=memchr(b+j,'\n',nb-j);
        size_t u=e ? (size_t)(e-a)+1 : na, v=f ? (size_t)(f-b)+1 : nb;
        bool different=u-i!=v-j || memcmp(a+i,b+j,u-i);
        if (different && !diff && ++runs>2) return false;
        if (different && runs==1) { sa=u; sb=v; }
        diff=different;
        i=u; j=v;
    }
    if (i!=na || j!=nb || runs!=2 || sa+nb-sb>AGENT_FILE_MAX_BYTES ||
        sb+na-sa>AGENT_FILE_MAX_BYTES) return false;
    agent_buf_append(&out[0],a,sa); agent_buf_append(&out[0],b+sb,nb-sb);
    agent_buf_append(&out[1],b,sb); agent_buf_append(&out[1],a+sa,na-sa);
    return true;
}

/* Give only failed staged edits this additional opportunity. A probe
 * must select a unique combination and the real checker must retest
 * its exact staged bytes. The usual final transaction owns delivery. */
static int agent_cross_edits(agent_worker *w,int check,char detail[1280]) {
    agent_trial *a=&w->files.trial;
    char err[256],*current=NULL;
    struct stat st;
    size_t n=0;
    if (lstat(a->trial_name,&st) || !agent_same_file_version(&st,&a->tip) ||
        agent_read_file_bytes(a->trial_name,&current,&n,err,sizeof err)) return -1;
    char *old=a->previous_failure;
    size_t length=a->previous_len;
    a->previous_failure=current;
    a->previous_len=n;
    if (!old) return check;
    agent_buf out[2]={{0}};
    bool pair=agent_cross_lines(old,length,current,n,out);
    free(old);
    if (!pair) return check;
    const char *data[]={out[0].ptr,out[1].ptr};
    size_t len[]={out[0].len,out[1].len};
    int mask=agent_probe_offers(w,data,len);
    fprintf(stderr,"ds4-agent: crossed two failed edits, pass mask %d\n",mask);
    int rc=check;
    if (mask<0) rc=-1;
    if (mask==1 || mask==2) {
        unsigned i=mask==2;
        if (agent_replace_file(w,a->trial_name,data[i],len[i],current,n,err,sizeof err)!=AGENT_REPLACED ||
            agent_check_trial(w,detail,AGENT_EDITED)) rc=-1;
        else rc=0;
    }
    free(out[0].ptr); free(out[1].ptr);
    return rc;
}

/* Only an explicit caller contract lets the independent test conclude an edit.
 * Never skip on a green initial observation. A rejected candidate stays on
 * the branch and the only next observation needed is the actual failure. */
/* VERDICT 12-13 (JOURNAL 20:24): a checked colour repair needed no
 * extra response. On DeepSeek a passing project check hid 173 errors. */
static int agent_check_batch(agent_worker *w, unsigned long long before, char detail[1280]) {
    agent_trial *t=&w->files.trial;
    if (!w->cfg->finish_on_check || w->files.revisions==before || t->tool_failed) return 0;
    int check=agent_trial_probe(w,detail,AGENT_EDITED);
    if (t->trial_name && !t->width && !w->files.repeated && (check==1 || check==AGENT_CHECK_LIMIT)) {
        const char *cross=getenv("DS4_M1_CROSS_EDITS");
        if (cross && !strcmp(cross,"1")) check=agent_cross_edits(w,check,detail);
    }
    if (check<0) return -1;
    if (check>0) return 0;
    t->early=true;
    fprintf(stderr,"ds4-agent: checked edit ends this request\n");
    return 1;
}
