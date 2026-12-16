/* A router selection has exactly one destination. Publish one immutable list
 * per phase, keeping original row order within each physical expert. The GPU
 * may then finish all the hits while pread touches only the other slots. */
#ifndef HY4_TILES_H
#define HY4_TILES_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>

/* Keep the ordinary agent transcript about the request. The token worker
 * and explicit traces keep kernel, placement and cache diagnostics. */
static inline int hy4_verbose(void) {
    static int on=-1;
    if (on<0) {
        const char *serve=getenv("HY4_SERVE");
        on=!serve || strcmp(serve,"agent") || getenv("DS4_HY4_TRACE") || getenv("HY4_PASSLOG");
    }
    return on;
}
#define HY4_DETAIL(...) do { if (hy4_verbose()) fprintf(stderr,__VA_ARGS__); } while (0)

/* An increasing path starts at each hole in the permanent interval
 * and ends at a retained source in the borrowed interval. The paths
 * are disjoint, so each Metal thread can own an entire column. */
typedef struct {
    uint32_t pitch4;
    uint16_t bias,keep;
    uint16_t src[512],root[256];
} hy4_moves;

/* The low bits select ranks. A high bit selects one remaining stage. */
enum { HY4_HIT_PASS=7, HY4_GATES_ONLY=8, HY4_DOWN_ONLY=16, HY4_SUM_ONLY=32 };
static inline int hy4_grouped_form(void) {
    static int form=-1;
    if (form<0) { const char *f=getenv("HY4_LT12_FORM"); form=f && *f ? atoi(f) : 4; }
    return form;
}

/* For a narrow verification the host has already translated every
 * route into a physical slot. Return zero for an unsplit batch. */
unsigned ds4_gpu_hy4_split_gates(const int32_t *id, const uint8_t *ready, unsigned count);

/* A repair always needs tiles to distinguish its two address spaces. */
static inline int hy4_group_min(void) {
    static int rows=-1;
    if (rows<0) {
        const char *value=getenv("HY4_GRPEXP");
        rows=value ? atoi(value) : 0;
        if (rows<0) rows=0;
    }
    return rows;
}
static inline int hy4_grouped(unsigned n) {
    unsigned rows=hy4_group_min();
    return rows && n>=rows;
}

static inline int hy4_device_layer(unsigned il, unsigned loss, uint64_t resident) {
    return il && il<=41 && loss && (loss==1000 || ((resident>>(il-1))&1));
}

/* Select independently of cache state and of every other token.
 * For a fixed number of missing terms the largest squared weights give
 * the most coverage. Stable ties keep the earlier rank. Zero loss is
 * special only in that rounding can never justify dropping a live term. */
static inline int hy4_keep_mass(int32_t *id,float *w,unsigned k,const uint8_t *keep,
                                unsigned loss,int rms,int32_t *read) {
    unsigned rank[16],n=0;
    double all=0,have=0;
    if (!k || k>16 || loss>=1000) return -1;
    for (unsigned j=0;j<k;j++) {
        read[j]=-1;
        uint32_t bits;
        memcpy(&bits,w+j,sizeof bits);
        if ((bits&0x7f800000u)==0x7f800000u || w[j]<0) return -1;
        if (id[j]==-1 && !w[j]) continue;
        if ((unsigned)id[j]>=512) return -1;
        if (!w[j]) { id[j]=-1; continue; }
        double a=(double)w[j]*w[j];
        all+=a;
        if (keep[id[j]]) {have+=a;continue;}
        unsigned r=n++;
        while (r && w[rank[r-1]]<w[j]) {rank[r]=rank[r-1];--r;}
        rank[r]=j;
    }
    unsigned r=0;
    while (r<n && (!loss || 1000*have < (1000-loss)*all)) {
        unsigned j=rank[r++];
        read[j]=id[j];
        have+=(double)w[j]*w[j];
    }
    for (unsigned a=r;a<n;a++) {id[rank[a]]=-1;w[rank[a]]=0;}
    if (r<n && rms && have>0) {
        float scale=(float)sqrt(all/have);
        for (unsigned j=0;j<k;j++) w[j]*=scale;
    }
    return (int)r;
}

/* Count one visit for every distinct triple requested by this batch.
 * Four radix steps choose the largest scores in linear time. Source
 * order breaks ties. A retained key never moves to a different slot. */
static inline unsigned hy4_admit(unsigned width,uint8_t *held,uint16_t *slot,
                                 const uint8_t *visit,uint32_t *age,const uint32_t *prior,
                                 uint16_t *new_ids) {
    uint32_t value[512],prefix=0,mask=0;
    unsigned count=0;
    for (unsigned i=0;i<512;i++) {
        age[i]=(3*age[i]+((uint32_t)!!visit[i]<<24))>>2;
        value[i]=(held[i] || visit[i]) ? 1+prior[i]+age[i] : 0;
        count+=value[i]!=0;
    }
    if (!width) return 0;
    unsigned take=width<count ? width : count;
    if (count>width) for (int shift=24;shift>=0;shift-=8) {
        uint16_t bins[256]={0};
        for (unsigned i=0;i<512;i++)
            if ((value[i]&mask)==prefix) ++bins[(value[i]>>shift)&255];
        unsigned v=255;
        while (bins[v]<take) take-=bins[v--];
        mask|=255u<<shift;
        prefix|=v<<shift;
    }
    uint8_t busy[512]={0};
    unsigned n=0;
    for (unsigned i=0;i<512;i++) {
        if (!value[i] || value[i]<prefix || (value[i]==prefix && !take)) {
            held[i]=0;
            slot[i]=UINT16_MAX;
        } else {
            if (value[i]==prefix) --take;
            if (held[i]) busy[slot[i]]=1;
            else new_ids[n++]=i;
        }
    }
    unsigned first=0;
    for (unsigned j=0;j<n;j++) {
        while (busy[first]) ++first;
        held[new_ids[j]]=1;
        slot[new_ids[j]]=first++;
    }
    return n;
}

/* Prefix of the intersection, in physical source order. Slot numbers
 * are assigned once. No skipped position can acquire a live address. */
static inline unsigned hy4_intersect(uint8_t *hot,const uint8_t *demand,
                                     uint16_t *slot,unsigned limit) {
    unsigned size=0;
    for (unsigned i=0;i<512;i++) {
        hot[i]=hot[i] && demand[i] && size<limit;
        slot[i]=hot[i] ? size++ : UINT16_MAX;
    }
    return size;
}
/* For placement inside an admitted ceiling, estimate how much inactive
 * file data lies outside the model. Assume all anonymous pages are
 * inactive and all protected model pages are in the remainder. Credit
 * neither active files nor speculative pages (already in free_count).
 * This says nothing about immediate reclaimability or dirty pages. */
static inline uint64_t hy4_file_slack(uint64_t inactive, uint64_t anon,
                                      uint64_t file, uint64_t protect) {
    uint64_t slack = inactive > anon ? inactive - anon : 0;
    if (slack > file) slack = file;
    return slack > protect ? slack - protect : 0;
}

/* Linear hashing. Adding one bank splits just one stripe. Removing the
 * last bank folds just its layers back into their original stripe. */
static inline unsigned hy4_stripe(unsigned layer,unsigned count) {
    if (count<=1) return 0;
    unsigned mask=~0u >> __builtin_clz(count-1);
    unsigned key=layer & mask;
    return key<count ? key : key & (mask>>1);
}
/* VERDICT 12-13 (JOURNAL 20:24): 2029 rows in one wave, 6144 private
 * cases passed. A wider scratch budget reduced the banks that fit. */
enum { HY4_PREFILL_MAX = 2048, HY4_TILE_MAX = HY4_PREFILL_MAX * 16,
       HY4_TILE_BOUND = 513 + (HY4_TILE_MAX - 513) / 32 };
/* One slot opens each bucket. Each further tile in it costs 32 slots. */
static inline uint32_t hy4_tile_bound(uint32_t n) {
    return n < 513 ? n : 513 + (n - 513) / 32;
}
typedef struct {
    uint32_t grid[4]; /* GPU-produced launch dimensions, then padding */
    uint32_t size;
    uint32_t data[3 * HY4_TILE_BOUND];
} hy4_tile_list;
typedef struct {
    uint32_t slots[HY4_TILE_MAX]; /* offset zero, as in kernel_hy4g_tiles */
    hy4_tile_list big[2], few[2];
} hy4_tile_plan;

/* The final short tile of a >32-row group must stay on the large kernel.
 * The 513th group zeroes masked rows. Only cold pass 1 visits that group. */
static inline int hy4_tile_pack(hy4_tile_plan *p, const int32_t *ids, uint32_t n,
                         const uint8_t *hit, uint32_t few_max) {
    if (!p || !ids || n > HY4_TILE_MAX || few_max > 8) return -1;
    uint32_t pos[513] = {0};
    uint64_t occupied[9]={0};
    for (uint32_t i=0; i<n; ++i) {
        if (ids[i] < -1 || ids[i] >= 512) return -1;
        unsigned e=ids[i]<0 ? 512 : (unsigned)ids[i];
        if (!pos[e]++) occupied[e/64]|=UINT64_C(1)<<(e%64);
    }
    p->big[0].size=p->big[1].size=p->few[0].size=p->few[1].size=0;
    uint32_t offset=0, hot=0;
    for (unsigned a=0;a<9;a++) for (uint64_t mask=occupied[a];mask;mask&=mask-1) {
        unsigned e=64*a+__builtin_ctzll(mask);
        uint32_t count=pos[e];
        pos[e]=offset;
        unsigned side=!(hit && e<512 && hit[e]);
        if (!side) hot+=count;
        hy4_tile_list *list=(e<512 && count<=few_max) ? p->few+side : p->big+side;
        for (uint32_t j=0; j<count; j+=32) {
            uint32_t *v=list->data+3*list->size++;
            v[0]=e; v[1]=offset+j; v[2]=count-j<32 ? count-j : 32;
        }
        offset+=count;
    }
    for (uint32_t i=0; i<n; ++i) p->slots[pos[ids[i]<0 ? 512 : ids[i]]++]=i;
    return (int)hot;
}
#endif
