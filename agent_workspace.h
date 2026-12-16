#ifndef DS4_AGENT_WORKSPACE_H
#define DS4_AGENT_WORKSPACE_H

/* --propose releases the checked staging copy to its reader. The source
 * remains the independent before image, even outside version control. */
static bool agent_review_only;
static const char *agent_other_candidate;
static void agent_offer(const char **first, const char *path) {
    if (!*first) *first=path;
    else if (!agent_other_candidate && *path=='/') agent_other_candidate=path;
    else { fprintf(stderr,"ds4-agent: at most two absolute --candidate paths\n"); exit(2); }
}

typedef struct agent_partial {
    struct agent_partial *next;
    uint64_t passed;
    size_t len;
    char evidence[1280], data[];
} agent_partial;

/* A staged one-shot has one real source and one isolated file under test. */
typedef struct {
    const char *trial_name;
    struct stat original, tip;
    char *base;
    size_t base_len;
    struct stat tested;
    char witness[1280];
    char *passing_copy, *previous_failure;
    size_t previous_len;
    bool early, tool_failed;
    enum { TRIAL_PENDING, TRIAL_SAME, TRIAL_CHANGED } result;
    agent_partial *front;
    uint64_t last_pass;
    unsigned width;
} agent_trial;

/* One version table per session. */
enum { AGENT_VERSION_BUCKETS = 64 };
typedef struct agent_version {
    struct agent_version *next;
    struct stat stamp;
    char path[];
} agent_version;

typedef struct {
    char more_path[PATH_MAX];
    int more_next_line;
    off_t more_byte_offset;
    bool more_mid_line;
    bool more_bare;
    bool more_valid;
    unsigned long long revisions; /* Replacements observed at the destination. */
    struct stat more_stamp;
    agent_version *versions[AGENT_VERSION_BUCKETS];
    /* Reading an outside change may refresh versions, never ownership. */
    struct stat *trial_tip;
    agent_trial trial;
    /* Single-file deterministic checks. Entries live for one request. */
    agent_partial *failed[AGENT_VERSION_BUCKETS];
    bool repeated;
} agent_workspace;

#endif
