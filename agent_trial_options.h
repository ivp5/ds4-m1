/* Options for checking a proposed file before changing the original.
 * Included after agent_config and need_arg. */
#ifndef DS4_AGENT_TRIAL_OPTIONS_H
#define DS4_AGENT_TRIAL_OPTIONS_H

static bool agent_trial_arg(agent_config *c, int *i, int argc, char **argv, const char *arg) {
    if (!strcmp(arg, "--check")) {
        c->check_path = need_arg(i, argc, argv, arg);
    } else if (!strcmp(arg, "--finish-on-check")) {
        c->finish_on_check = true;
    } else if (!strcmp(arg, "--receipt")) {
        agent_receipt[1] = need_arg(i, argc, argv, arg);
        agent_receipt[0] = need_arg(i, argc, argv, arg);
    } else if (!strcmp(arg, "--focus")) {
        agent_focus_file = need_arg(i, argc, argv, arg);
    } else if (!strcmp(arg, "--prepare")) {
        c->prepare=need_arg(i,argc,argv,arg);
    } else if (!strcmp(arg, "--candidate")) {
        agent_offer(&c->candidate,need_arg(i, argc, argv, arg));
    } else if (!strcmp(arg, "--trial-file") || !strcmp(arg, "--propose")) {
        if (c->trial_file) {
            fprintf(stderr,"ds4-agent: select only one source file\n");
            exit(2);
        }
        agent_review_only = !strcmp(arg,"--propose");
        c->trial_file = need_arg(i, argc, argv, arg);
    } else if (!strcmp(arg, "--if-passing")) {
        c->if_passing = need_arg(i, argc, argv, arg);
    } else return false;
    return true;
}

static bool agent_session_check(const agent_config *c) {
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    const char *serve=getenv("HY4_SERVE");
    return serve && !strcmp(serve,"agent") && c->check_path && !c->trial_file &&
           !c->non_interactive && !c->gen.prompt && !c->candidate && !agent_receipt[0];
#else
    (void)c;
    return false;
#endif
}

/* Resolve inputs against the caller before changing to the review directory.
 * Preserve the final component so the revision check sees symlinks. */
static const char *agent_input_path(const char *path, char full[PATH_MAX]) {
    if (!path || !*path || *path=='/') return path;
    char cwd[PATH_MAX];
    if (!getcwd(cwd,sizeof cwd) || snprintf(full,PATH_MAX,"%s/%s",cwd,path)>=PATH_MAX) {
        fprintf(stderr,"ds4-agent: cannot resolve %s from this directory\n",path);
        exit(2);
    }
    return full;
}

static void agent_finish_trial_options(agent_config *c) {
    static char source[PATH_MAX], test[PATH_MAX], review[32];
    c->check_path=agent_input_path(c->check_path,test);
    c->trial_file=agent_input_path(c->trial_file,source);
    if (agent_review_only) {
        const char *name=strrchr(c->trial_file,'/');
        if (c->trial_file[0]!='/' || !name || !name[1] || agent_focus_file ||
            agent_receipt[0] || c->if_passing || c->check_edits) {
            fprintf(stderr,"ds4-agent: --propose sets focus, checks and receipts automatically\n");
            exit(2);
        }
        if (!c->check_path || access(c->check_path,X_OK) || !c->gen.prompt) {
            fprintf(stderr,"ds4-agent: --propose FILE needs --check EXEC and -p REQUEST\n");
            exit(2);
        }
        if (!c->chdir_path) {
            strcpy(review,"ds4-review.XXXXXX");
            if (!mkdtemp(review)) { perror("ds4-agent: cannot create review directory"); exit(1); }
            c->chdir_path=review;
            fprintf(stderr,"ds4-agent: review directory %s\n",review);
        }
        agent_focus_file=name+1;
        c->finish_on_check=c->non_interactive=true;
        c->if_passing=agent_receipt[0]="UNCHANGED";
        agent_receipt[1]="PROPOSED";
    }
    if (c->finish_on_check && c->check_edits) {
        fprintf(stderr,"ds4-agent: choose --finish-on-check or --check-edits\n");
        exit(2);
    }
    if (c->trial_file && agent_focus_file &&
        (c->trial_file[0]!='/' || strcmp(strrchr(c->trial_file,'/')+1,agent_focus_file))) {
        fprintf(stderr,"ds4-agent: --trial-file basename must match --focus FILE\n");
        exit(2);
    }
    if (c->prepare && (!agent_review_only || c->candidate || c->prepare[0]!='/' || access(c->prepare,X_OK))) {
        fprintf(stderr,"ds4-agent: --prepare needs an absolute executable, --propose and no --candidate\n");
        exit(2);
    }
    if (c->candidate && (!c->finish_on_check || c->candidate[0]!='/')) {
        fprintf(stderr,"ds4-agent: --candidate needs an absolute path and --finish-on-check\n");
        exit(2);
    }
    if (c->finish_on_check && !agent_session_check(c) && (!agent_receipt[0] || !c->trial_file)) {
        fprintf(stderr,"ds4-agent: --finish-on-check needs interactive --hy4 --check or a trial and --receipt CHANGED SAME\n");
        exit(2);
    }
    if (agent_receipt[0] && ((!agent_focus_file && !c->trial_file) || !c->check_path)) {
        fprintf(stderr, "ds4-agent: --receipt CHANGED SAME needs --check EXEC with --focus FILE or --trial-file /FILE\n");
        exit(2);
    }
    if ((c->if_passing || c->check_edits) && !c->trial_file) {
        fprintf(stderr,"ds4-agent: --if-passing and --check-edits require a trial file\n");
        exit(2);
    }
}
#endif
