/* One producer and one completion loop for pread and AIO. With an
 * injective pinned slot map, read exact records into the final slots.
 * Without a map the entire bank belongs to one layer and can take
 * complete pages. The staged path is the reference for either order. */
#ifndef HY4_REFILL_H
#define HY4_REFILL_H
#include <aio.h>
#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__APPLE__) && defined(SIGEV_KEVENT)
#include <sys/event.h>
#define HY4_RECEIPTS 1
#endif

/* A slot belongs to one request until its completion is consumed.
 * Darwin delivers the return value in the event. The portable path
 * consumes it explicitly. Both feed the same short-read repair. */
enum { HY4_EVENTS=32 };
typedef struct {
    struct aiocb op[HY4_EVENTS];
    /* Each completed scan clears its own sparse array. The dense issue
     * list may keep stale pointers after the last event, so never alias it. */
    const struct aiocb *pending[HY4_EVENTS];
    struct aiocb *batch[HY4_EVENTS];
    unsigned queued, list;
    int port;
    bool events;
    uint32_t used;
    unsigned width;
    uint64_t attempts, submitted, done, fallback, bytes;
    void (*complete)(unsigned);
} hy4_reader;

static inline void hy4_events(hy4_reader *r,const char *mode) {
#ifdef HY4_RECEIPTS
    if (mode && atoi(mode)>0 && r->width>1) {
        int fd=kqueue();
        if (fd>0) { r->port=fd; r->events=true; r->list=atoi(mode)>1; }
        else if (fd==0) close(fd);
    }
#else
    (void)r; (void)mode;
#endif
}

/* A failed submission, a short completion and a serial read resume at
 * the same byte offset. Never publish an incompletely read record. */
static bool hy4_finish(hy4_reader *r,unsigned i,size_t n) {
    const struct aiocb *a=&r->op[i];
    r->bytes+=n;
    while (n<a->aio_nbytes) {
        ++r->attempts;
        ssize_t got=pread(a->aio_fildes,(uint8_t *)a->aio_buf+n,a->aio_nbytes-n,a->aio_offset+(off_t)n);
        if (got<0 && errno==EINTR) continue;
        if (got<=0) { if (!got) errno=EIO; return false; }
        n+=(size_t)got;
        r->bytes+=(size_t)got;
    }
    if (r->complete) r->complete(i);
    return true;
}

/* Both a full window and a partial one handed to the GPU must be
 * issued before the owner can leave the producer. A failed list may
 * have queued a subset. Only retry descriptors absent from the kernel. */
static bool hy4_issue(hy4_reader *r) {
#ifdef HY4_RECEIPTS
    unsigned n=r->queued;
    if (!n) return true;
    r->queued=0;
    if (n>1 && !lio_listio(LIO_NOWAIT,r->batch,n,NULL)) {
        r->submitted+=n;
        return true;
    }
    bool ok=true;
    for (unsigned j=0;j<n;j++) {
        struct aiocb *a=r->batch[j];
        if ((n>1 && aio_error(a)>=0) || !aio_read(a)) { ++r->submitted; continue; }
        unsigned i=(unsigned)(a-r->op);
        r->used&=~(UINT32_C(1)<<i);
        ++r->fallback;
        if (!hy4_finish(r,i,0)) ok=false;
    }
    return ok;
#else
    (void)r;
    return true;
#endif
}

static bool hy4_submit(hy4_reader *r,unsigned i,int fd,uint64_t off,void *dst,size_t bytes) {
    struct aiocb *a=&r->op[i];
    *a=(struct aiocb){.aio_fildes=fd,.aio_offset=(off_t)off,.aio_buf=dst,.aio_nbytes=bytes,
                       .aio_sigevent={.sigev_notify=SIGEV_NONE}};
#ifdef HY4_RECEIPTS
    if (r->events) {
        a->aio_lio_opcode=LIO_READ;
        a->aio_sigevent=(struct sigevent){.sigev_notify=SIGEV_KEVENT,.sigev_signo=r->port,
                                        .sigev_value.sival_ptr=(void*)(uintptr_t)i};
        r->batch[r->queued++]=a;
        r->used|=UINT32_C(1)<<i;
        ++r->attempts;
        return r->list || hy4_issue(r);
    }
#endif
    if (r->width>1 && aio_read(a)==0) {
        ++r->attempts;
        ++r->submitted;
        r->pending[i]=a;
        r->used|=UINT32_C(1)<<i;
        return true;
    }
    r->fallback+=r->width>1;
    return hy4_finish(r,i,0);
}

static bool hy4_reap(hy4_reader *r) {
    bool ok=hy4_issue(r);
    if (!r->used) return ok;
#ifdef HY4_RECEIPTS
    if (r->events) {
        struct kevent64_s events[HY4_EVENTS];
        int n;
        do n=kevent64(r->port,NULL,0,events,HY4_EVENTS,0,NULL); while (n<0 && errno==EINTR);
        if (n<1) return false;
        for (int j=0;j<n;j++) {
            unsigned i=(unsigned)events[j].udata;
            r->used&=~(UINT32_C(1)<<i);
            ++r->done;
            if (events[j].ext[0] || !hy4_finish(r,i,events[j].ext[1])) ok=false;
        }
        return ok;
    }
#endif
    uint32_t before=r->used;
    do {
        if (aio_suspend(r->pending,(int)r->width,NULL)<0 && errno!=EINTR) ok=false;
        for (uint32_t bits=before;bits;bits&=bits-1) {
            unsigned i=__builtin_ctz(bits);
            int err=aio_error(&r->op[i]);
            if (err==EINPROGRESS) continue;
            ssize_t got=aio_return(&r->op[i]);
            r->pending[i]=NULL;
            r->used^=UINT32_C(1)<<i;
            ++r->done;
            if (err || got<0 || !hy4_finish(r,i,(size_t)got)) ok=false;
        }
    } while (before==r->used);
    return ok;
}

static int hy4_reserve(hy4_reader *r) {
    if (!r->width || r->width>HY4_EVENTS) return -1;
    if (r->used==(UINT32_MAX>>(32-r->width)) && !hy4_reap(r)) return -1;
    return __builtin_ctz(~r->used);
}

static bool hy4_drain(hy4_reader *r,bool ok) {
    while (r->used) if (!hy4_reap(r)) ok=false;
    return ok;
}

static inline void hy4_close_reader(hy4_reader *r) {
    if (r->used) hy4_drain(r,false);
    if (r->port) close(r->port);
    r->port=0;
    r->events=false;
}

#ifndef DS4_READER_ONLY
/* A long prompt and a one-token decode each contribute one observation
 * per layer. Recycle the least requested unpinned slots in physical order.
 * The ring breaks ties by age. Scores stay nonnegative, so their positive
 * IEEE bit patterns have the same order. Zero marks an unused slot. */
static inline void hy4_observe(float *heat, const uint32_t *freq, float decay) {
    unsigned sum=0;
    for (unsigned i=0;i<HY4_SLOTS;i++) sum+=freq[i];
    float denom=sum ? sum : 1;
    for (unsigned i=0;i<HY4_SLOTS;i++) heat[i]=decay*heat[i]+freq[i]/denom;
}

typedef struct {
    uint32_t rank[HY4_SLOTS];
    uint16_t slot[HY4_SLOTS], count[256];
    uint64_t bits[HY4_SLOTS/64];
} hy4_selection;

static inline void hy4_choose_slots(hy4_selection *s, const float *heat,
        const uint16_t *key, const uint16_t *next, unsigned first,
        unsigned available, unsigned want, uint16_t *out) {
    if (!want) return;
    memset(s->bits,0,sizeof s->bits);
    unsigned at=first;
    if (want==available) {
        for (unsigned i=0;i<available;i++,at=next[at])
            s->bits[at/64]|=UINT64_C(1)<<(at%64);
        goto ordered;
    }
    for (unsigned i=0;i<available;i++,at=next[at]) {
        uint32_t v=0;
        if (key[at]) {
            memcpy(&v,heat+key[at]-1,sizeof(v));
            ++v;
        }
        s->slot[i]=at;
        s->rank[i]=v;
    }
    /* Find the last selected value and how many of its ties to take.
     * Four bounded passes. No sort and no comparison callbacks. */
    unsigned left=want;
    uint32_t prefix=0,mask=0;
    for (int shift=24;shift>=0;shift-=8) {
        memset(s->count,0,sizeof s->count);
        for (unsigned i=0;i<available;i++) {
            uint32_t v=s->rank[i];
            if ((v&mask)==prefix) s->count[(v>>shift)&255]++;
        }
        unsigned b=0;
        while (left>s->count[b]) left-=s->count[b++];
        prefix|=(uint32_t)b<<shift;
        mask|=255u<<shift;
    }
    for (unsigned i=0;i<available;i++) {
        uint32_t v=s->rank[i];
        if (v>prefix || (v==prefix && !left)) continue;
        if (v==prefix) --left;
        unsigned j=s->slot[i];
        s->bits[j/64]|=UINT64_C(1)<<(j%64);
    }
ordered:
    if (!out) return;
    for (unsigned i=0;i<HY4_SLOTS/64;i++)
        for (uint64_t bits=s->bits[i];bits;bits&=bits-1)
            *out++=64*i+__builtin_ctzll(bits);
}

/* Permanent slots partition each Metal buffer. A layer sees a contiguous
 * 512-slot view, pulled back at the right edge. Logical slot zero maps to
 * start. Only a batch wider than keep borrows slots from neighbours. */
typedef struct {
    uint16_t slab, start, keep, extent;
} hy4_bank_span;

static inline unsigned hy4_bias(hy4_bank_span a) {
    return a.start+HY4_SLOTS>a.extent ? a.start+HY4_SLOTS-a.extent : 0;
}

static inline void hy4_slab_rows(hy4_bank_span *v, unsigned n, unsigned a, unsigned extent, bool even) {
    /* Put the remainder at the right. Removing the first row now
     * preserves every survivor's width or increases it. If the quotient
     * is unchanged, the longer suffix can only grow. */
    unsigned tail=!even && extent>HY4_SLOTS, rows=n-tail, slots=extent-tail*HY4_SLOTS;
    unsigned width=slots/rows, first_long=rows-slots%rows;
    for (unsigned j=0,lo=0;j<n;j++) {
        unsigned k=j==rows ? HY4_SLOTS : width+(j>=first_long);
        v[j]=(hy4_bank_span){a,lo,k,extent};
        lo+=k;
    }
}

static inline unsigned hy4_bank_spans(hy4_bank_span *v, unsigned layers, unsigned banks, bool even) {
    if (banks<2 || banks>layers || layers>HY4_SLOTS) return 0;
    unsigned slabs=(banks+3)/4, extra=layers-banks, i=0;
    for (unsigned a=0;a<slabs;a++) {
        unsigned c=(a+1)*banks/slabs-a*banks/slabs;
        unsigned n=c+(a+1)*extra/slabs-a*extra/slabs;
        hy4_slab_rows(v+i,n,a,c*HY4_SLOTS,even);
        i+=n;
    }
    return slabs;
}

/* Enlarge a contiguous set of rows without evictions. Give the first j
 * rows floor(spare * holes(j) / holes(n)) new slots. This is monotone,
 * no row gets more than its holes, and the last boundary is exact. */
static inline void hy4_spread(const hy4_bank_span *v, hy4_bank_span *out,
                              unsigned n, unsigned slab, unsigned extent) {
    unsigned origin=v[0].start;
    unsigned used=v[n-1].start+v[n-1].keep-origin;
    unsigned holes=n*HY4_SLOTS-used, spare=extent-used;
    for (unsigned i=0,start=0;i<n;i++) {
        unsigned sum=v[i].start+v[i].keep-origin;
        unsigned end=sum+(spare ? spare*((i+1)*HY4_SLOTS-sum)/holes : 0);
        out[i]=(hy4_bank_span){slab,start,end-start,extent};
        start=end;
    }
}

/* Fill otherwise stranded RAM in page-aligned groups of eight experts.
 * One base plus three planes per slab, no extra address table. Choose
 * the lowest coverage first. Spread within a slab without taking a
 * single permanent slot from an existing owner. */
static inline unsigned hy4_fill_room(hy4_bank_span *v, unsigned n, unsigned slots, unsigned limit) {
    /* A partial bank adds at most 63 quanta. Accumulate them before
     * rounding internal boundaries so the same row never wins a tie
     * 63 times. The temporary array is indexed by slab start. */
    uint16_t add[HY4_SLOTS]={0};
    unsigned filled=0;
    while (slots-filled>=8) {
        unsigned lo=0,rows=0;
        for (unsigned i=0,j;i<n;i=j) {
            for (j=i+1;j<n && v[j].slab==v[i].slab;j++) {}
            unsigned extent=v[i].extent+add[i];
            if (extent+8>(j-i)*HY4_SLOTS || extent+8>limit) continue;
            if (!rows || extent*rows<(v[lo].extent+add[lo])*(j-i)) {
                lo=i;
                rows=j-i;
            }
        }
        if (!rows) break;
        add[lo]+=8;
        filled+=8;
    }
    for (unsigned i=0,j;i<n;i=j) {
        for (j=i+1;j<n && v[j].slab==v[i].slab;j++) {}
        if (add[i]) hy4_spread(v+i,v+i,j-i,v[i].slab,v[i].extent+add[i]);
    }
    return filled;
}

/* The prefix goes to a fresh bank. Its old slots are the entire gift
 * to the suffix. No suffix boundary can advance past its old location. */
static inline unsigned hy4_split_rows(const hy4_bank_span *v, hy4_bank_span *out, unsigned n) {
    unsigned take=n*HY4_SLOTS/(v->extent+HY4_SLOTS);
    while (v[take].start>HY4_SLOTS) --take;
    hy4_spread(v,out,take,v->slab,HY4_SLOTS);
    hy4_spread(v+take,out+take,n-take,v->slab+1,v->extent);
    return take;
}

/* Reslice an old interval [a,a+m) into [b,b+n), b<=a. Keep the
 * intersection where it is. Its right-hand tail fits before a, so the
 * one move is disjoint. Leading rows going to a new buffer keep no
 * physical intersection. A later row never overwrites an unread source. */
typedef struct { unsigned keep, move, shift; } hy4_slide;

static inline hy4_slide hy4_slide_plan(hy4_bank_span a, hy4_bank_span b, bool fresh) {
    unsigned shift=fresh ? 0 : a.start-b.start;
    unsigned keep=fresh || shift>=b.keep ? 0 : b.keep-shift;
    unsigned n=a.keep<b.keep ? a.keep : b.keep;
    if (keep>n) keep=n;
    return (hy4_slide){keep,n-keep,shift};
}

/* Keep existing requested hits fixed. Rank only new IDs when the batch
 * itself exceeds the permanent range. Send the least requested new IDs
 * into borrowed slots, in file order within both parts. */
static inline void hy4_spill(hy4_selection *s, const float *heat, uint8_t *need,
                       uint16_t *slot, unsigned keep, unsigned excess) {
    uint16_t keys[HY4_SLOTS], next[HY4_SLOTS], out[HY4_SLOTS];
    unsigned count=0, first=0, last=0;
    for (unsigned e=0;e<HY4_SLOTS;e++) if (need[e]==2) {
        if (count++) next[last]=e;
        else first=e;
        keys[e]=e+1;
        last=e;
    }
    next[last]=first;
    hy4_choose_slots(s,heat,keys,next,first,count,excess,out);
    for (unsigned j=0;j<excess;j++) slot[out[j]]=keep+j;
}

typedef struct {
    uint8_t *bank, *buf;
    size_t lead;
    unsigned first, last;
} hy4_transfer;

/* One route publication retires the preceding consumer. Until the next
 * publication, each padded read has its own destination. Metal copies only
 * the requested record, leaving both live neighbours untouched. */
enum { HY4_SECTOR=4096, HY4_SECTOR_MAX=96, HY4_SECTOR_PITCH=150*HY4_SECTOR };
static hy4_reader g_hy4_io;
static struct {
    hy4_transfer item[HY4_EVENTS];
    struct { uint16_t first, end; } run[HY4_SLOTS];
    const uint16_t *slot;
    size_t stride;
    bool direct, wave_only;
    uint64_t scatter, sectors, extra;
    uint32_t move[HY4_SECTOR_MAX][2];
} g_hy4_refill;

static void hy4_scatter(unsigned i) {
    const uint16_t *slot=g_hy4_refill.slot;
    if (!slot || g_hy4_refill.direct) return;
    hy4_transfer *x=&g_hy4_refill.item[i];
    size_t stride=g_hy4_refill.stride;
    for (unsigned j=x->first;j<x->last;j++) {
        memcpy(x->bank+slot[j]*stride,x->buf+x->lead+(j-x->first)*stride,stride);
        ++g_hy4_refill.scatter;
    }
}

static size_t hy4_io_setup(unsigned width, size_t stride, size_t page) {
    hy4_close_reader(&g_hy4_io);
    memset(&g_hy4_refill,0,sizeof g_hy4_refill);
    g_hy4_io=(hy4_reader){.complete=hy4_scatter};
    if (!width || width>HY4_EVENTS) return 0;
    g_hy4_io.width=width;
    const char *events=getenv("DS4_M1_READ_EVENTS");
    g_hy4_refill.wave_only=!events;
    hy4_events(&g_hy4_io,events);
    return width*((HY4_RUN*stride+page-1)/page+1)*page;
}

/* One partial page at either end suffices, including when the last
 * expert is selected. Each bank projection has its own padded extent. */
static inline size_t hy4_io_pitch(size_t stride,size_t page) {
    return ((HY4_SLOTS*stride+page-1)/page+1)*page;
}

/* The issue cursor is local to a single router result. For direct
 * writes, submit one window before encoding the resident GPU branch.
 * Resume where we stopped and drain before the first cold consumer.
 * Only the owner changes this plan or handles completions. */
typedef struct {
    unsigned runs,issued,wave;
    uint32_t input;
    bool split, defer;
    uint8_t *stage;
    unsigned packed;
} hy4_refill_cursor;

/* Build the I/O plan once. Both sides of a cut own whole file runs,
 * so a different execution order never adds a read or an extra byte. */
static bool hy4_runs(const uint8_t *need,const uint16_t *slot,size_t limit,
                     hy4_refill_cursor *cursor) {
    unsigned runs=0;
    for (unsigned e=0;e<HY4_SLOTS;) {
        if (need[e]!=2) { ++e; continue; }
        unsigned first=e++;
        while (e<HY4_SLOTS && e-first<HY4_RUN && need[e]==2 &&
               (!slot || slot[e]==slot[e-1]+1u)) ++e;
        if (slot && (size_t)slot[first]+e-first>limit) return false;
        g_hy4_refill.run[runs].first=first;
        g_hy4_refill.run[runs++].end=e;
    }
    cursor->runs=runs;
    return true;
}

/* Two immutable expert groups and four publications on a single owner.
 * The storage order is gate/up A, gate/up B, down A, down B. For each
 * publication the GPU consumes only complete runs and the reader stays
 * up to one full asynchronous window ahead. No staging buffer or copies. */
typedef struct {
    unsigned n, cut, issued;
    uint16_t weight[HY4_SLOTS], perm[HY4_SLOTS], freq[HY4_SLOTS];
    unsigned char phase[HY4_EVENTS];
} hy4_flow;
static hy4_flow g_hy4_flow;

/* Let b be one plane in records, p the occupied octets of rows.
 * One record costs 2p units to read, one octet costs b to compute
 * per projection, so the nominal GPU time is half the I/O time.
 * Four releases give four prefix-read + suffix-compute constraints.
 * The first is dominated by the third and the second by the last.
 * Subtract 5bp and minimize the two remaining terms over whole runs. */
static inline unsigned hy4_flow_cut(unsigned b, unsigned p, unsigned n) {
    hy4_flow *q=&g_hy4_flow;
    unsigned best=UINT32_MAX, cut=0, lead=0, work=0;
    for (unsigned j=0;j+1<n;j++) {
        unsigned i=q->perm[j];
        lead+=g_hy4_refill.run[i].end-g_hy4_refill.run[i].first;
        work+=q->weight[i];
        unsigned a=2*lead*p, z=b*(2*p-work), cost=a>z ? a:z;
        if (cost<best) { best=cost; cut=j+1; }
        if (a>=z) break;
    }
    return cut;
}

static inline bool hy4_flow_plan(const uint8_t *need,const uint16_t *slot,
        const int32_t *ids,unsigned count,uint8_t *ready) {
    hy4_flow *q=&g_hy4_flow;
    hy4_refill_cursor c={0};
    if (!hy4_runs(need,slot,HY4_SLOTS,&c) || c.runs<2) return false;
    for (unsigned e=0;e<HY4_SLOTS;e++) if (need[e]==1) return false;
    memset(q->freq,0,sizeof q->freq);
    for (unsigned i=0;i<count;i++) if ((unsigned)ids[i]<HY4_SLOTS) ++q->freq[ids[i]];
    unsigned b=0, p=0;
    q->issued=0; q->n=c.runs;
    for (unsigned i=0;i<c.runs;i++) {
        unsigned a=g_hy4_refill.run[i].first, z=g_hy4_refill.run[i].end;
        unsigned w=0;
        for (unsigned e=a;e<z;e++) w+=(q->freq[slot[e]]+7)/8;
        q->weight[i]=w;
        b+=z-a; p+=w;
    }
    if (!p || b<2*HY4_RUN) return false;
    /* Stable two-way partition around the global work per byte. */
    unsigned start=0, end=c.runs;
    for (unsigned i=0;i<c.runs;i++) {
        unsigned bytes=g_hy4_refill.run[i].end-g_hy4_refill.run[i].first;
        if (q->weight[i]*b>=bytes*p) q->perm[start++]=i;
        else q->perm[--end]=i;
    }
    for (unsigned i=end,j=c.runs-1;i<j;i++,j--) {
        unsigned v=q->perm[i]; q->perm[i]=q->perm[j]; q->perm[j]=v;
    }
    q->cut=hy4_flow_cut(b,p,c.runs);
    for (unsigned j=0;j<q->cut;j++) {
        unsigned i=q->perm[j];
        for (unsigned e=g_hy4_refill.run[i].first;e<g_hy4_refill.run[i].end;e++)
            ready[slot[e]]=1;
    }
    return true;
}

/* Phase j needs exactly the first stop[j] reads. Later tickets cannot
 * take a live slot. The receipt is consumed before the slot is recycled. */
static inline bool hy4_flow_until(unsigned j,int fd,uint8_t *dst,size_t pitch,
        const uint64_t src[3],size_t stride,const uint16_t *slot,uint64_t *bytes) {
    hy4_flow *q=&g_hy4_flow;
    hy4_reader *r=&g_hy4_io;
    /* The first cold layer acquires one event queue. Only the producer
     * changes completion mode, between fully drained sets of requests. */
    if (!j && g_hy4_refill.wave_only) {
        if (!r->port) hy4_events(r,"2");
        r->events=r->port>0;
    }
    const unsigned n=q->n, c=q->cut, stop[]={2*c,2*n,2*n+c,3*n};
    uint32_t full=UINT32_MAX>>(32-r->width);
    for (;;) {
        while (r->used!=full && q->issued<3*n) {
            unsigned t=q->issued++, a=t>=stop[0], down=t>=stop[1];
            unsigned rank=down ? t-2*n : a ? c+(t-2*c)%(n-c) : t%c;
            unsigned plane=down ? 2 : a ? (t-2*c)/(n-c) : t/c;
            unsigned i=q->perm[rank], e=g_hy4_refill.run[i].first;
            size_t size=stride*(g_hy4_refill.run[i].end-e);
            unsigned k=__builtin_ctz(~r->used);
            q->phase[k]=down ? 2+(rank>=c) : a;
            *bytes+=size;
            if (!hy4_submit(r,k,fd,src[plane]+stride*e,dst+plane*pitch+stride*slot[e],size))
                return hy4_drain(r,false);
        }
        if (q->issued>=stop[j]) {
            uint32_t b=r->used;
            while (b && q->phase[__builtin_ctz(b)]>j) b&=b-1;
            if (!b) return hy4_issue(r) || hy4_drain(r,false);
        }
        if (!hy4_reap(r)) return hy4_drain(r,false);
    }
}

static bool hy4_io_advance(int fd, uint8_t *dst, size_t pitch, const uint64_t src[3],
                        size_t stride, size_t page, const uint8_t *need,
                        const uint16_t *slot, uint8_t *scratch, uint64_t *bytes,
                        hy4_refill_cursor *cursor,bool prime) {
    if (!slot && pitch<hy4_io_pitch(stride,page)) return false;
    if (g_hy4_refill.wave_only) g_hy4_io.events=false;
    const bool direct=slot && g_hy4_refill.direct;
    prime=prime && direct;
    g_hy4_refill.slot=slot;
    g_hy4_refill.stride=stride;
    size_t pitch_io=((HY4_RUN*stride+page-1)/page+1)*page;
    unsigned runs=cursor->runs;
    if (!runs) {
        if (!hy4_runs(need,direct ? slot : NULL,pitch/stride,cursor)) return false;
        runs=cursor->runs;
    }
    if (!runs) { cursor->split=false; return true; }
    bool ok=true;
    const unsigned part=cursor->issued/runs;
    for (unsigned b=part;b<3 && ok;++b) {
        const uint64_t base=src[b]-src[b]%page;
        uint64_t sent=base;
        for (unsigned r=cursor->issued-b*runs;r<runs && ok;++r) {
            if (prime && cursor->issued==g_hy4_io.width)
                return hy4_issue(&g_hy4_io) || hy4_drain(&g_hy4_io,false);
            /* Fill one window of down reads, then yield to the first
             * consumer as soon as all input projections have retired. */
            if (cursor->split && b==2 && r==g_hy4_io.width) break;
            ++cursor->issued;
            unsigned first=g_hy4_refill.run[r].first, e=g_hy4_refill.run[r].end;
            const uint64_t off=src[b]+first*stride;
            uint64_t lo=off-off%page, hi=(src[b]+e*stride+page-1)/page*page;
            /* A run split can share a boundary page with its predecessor.
             * Give that page exactly one writer, even with out-of-order
             * completions. Gaps between requested pages stay untouched. */
            if (direct) {
                /* Never round across the edge of a pinned record. Adjacent
                 * file IDs coalesce only when their memory order agrees. */
                lo=off;
                hi=src[b]+e*stride;
            } else if (!slot) {
                if (hi<=sent) continue;
                if (lo<sent) lo=sent;
                sent=hi;
            }
            int i=hy4_reserve(&g_hy4_io);
            if (i<0) { ok=false; break; }
            if (cursor->split) {
                uint32_t bit=UINT32_C(1)<<i;
                if (b<2) cursor->input|=bit;
                else cursor->input&=~bit;
            }
            hy4_transfer *x=&g_hy4_refill.item[i];
            x->lead=off%page;
            x->first=first;
            x->last=e;
            x->bank=dst+b*pitch;
            x->buf=direct ? x->bank+slot[first]*stride :
                   slot ? scratch+i*pitch_io : x->bank+(lo-base);
            /* Coalesced runs already amortize the edge cost. Leave the
             * last record exact even when this is the final tensor. */
            if (cursor->stage && e-first==1 && e<HY4_SLOTS && cursor->packed<HY4_SECTOR_MAX) {
                unsigned j=cursor->packed++;
                lo=off&~(uint64_t)(HY4_SECTOR-1);
                hi=(hi+HY4_SECTOR-1)&~(uint64_t)(HY4_SECTOR-1);
                size_t pos=(size_t)j*HY4_SECTOR_PITCH;
                g_hy4_refill.move[j][0]=(uint32_t)((pos+off-lo)/16);
                g_hy4_refill.move[j][1]=(uint32_t)((x->buf-dst)/16);
                x->buf=cursor->stage+pos;
                g_hy4_refill.extra+=hi-lo-stride;
            }
            *bytes+=hi-lo;
            ok=hy4_submit(&g_hy4_io,i,fd,lo,x->buf,(size_t)(hi-lo));
        }
    }
    if (!hy4_issue(&g_hy4_io)) ok=false;
    if (ok && (prime || cursor->defer)) return true;
    if (cursor->split) {
        while (ok && (cursor->input & g_hy4_io.used)) ok=hy4_reap(&g_hy4_io);
        cursor->split=ok && (g_hy4_io.used || cursor->issued<3*runs);
        if (cursor->split) return true;
    }
    return hy4_drain(&g_hy4_io,ok);
}

static bool hy4_io_fill(int fd,uint8_t *dst,size_t pitch,const uint64_t src[3],size_t stride,
                        size_t page,const uint8_t *need,const uint16_t *slot,uint8_t *scratch,
                        uint64_t *bytes) {
    hy4_refill_cursor cursor={0};
    return hy4_io_advance(fd,dst,pitch,src,stride,page,need,slot,scratch,bytes,&cursor,false);
}

#endif
#endif
