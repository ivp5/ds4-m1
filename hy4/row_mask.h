/* Select the fewest experts for a given squared mass budget within one
 * row, keeping one nonzero router winner whenever there is one. Ties
 * favor lower expert IDs. Cache hits may change the physical I/O only.
 * Removing the smallest remaining coefficient first minimizes lost
 * squared mass at each cardinality. Only the 16-entry order is stored.
 */
#ifndef HY4_ROW_MASK_H
#define HY4_ROW_MASK_H
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/* A rollback just overwrites the suffix. No hit, clock or future
 * position ever participates in a routing choice. Each cell is the union
 * from the start of this 8-row (32 with carry) block through t. */
typedef struct { uint64_t bits[8]; double credit; } hy4_seen;
static inline bool hy4_continues(bool carry, unsigned t) {
    return (t & (carry ? 31u : 7u)) != 0;
}
static inline bool hy4_mask_policy(bool carry, hy4_seen *history,unsigned t,int32_t *ids, float *weights, unsigned k, unsigned limit,
                                 unsigned *retired, double *energy, double *lost) {
    uint8_t rank[16];
    unsigned m=0;
    double total=0,removed=0;
    if (!k || k>16 || limit>1000) return false;
    for (unsigned j=0;j<k;j++) {
        int id=ids[j];
        float w=weights[j];
        uint32_t bits;
        memcpy(&bits,&w,sizeof bits);
        if ((bits&0x7f800000u)==0x7f800000u || w<0) return false;
        if (id==-1 && w==0) continue;
        if ((unsigned)id>=512u) return false;
        unsigned i=m++;
        while (i) {
            unsigned a=rank[i-1];
            if (weights[a]>w || (weights[a]==w && ids[a]<=id)) break;
            rank[i]=a;
            --i;
        }
        rank[i]=j;
    }
    for (unsigned i=0;i<m;i++) {
        double a=weights[rank[i]];
        total+=a*a;
    }
    hy4_seen seen={0};
    if (carry && !history) return false;
    if (history && hy4_continues(carry,t)) seen=history[t-1];
    /* Credit uses units of 0.001 squared mass. Only committed logical
     * predecessors can pay a later row. Do not borrow from a future row.
     * Spending is capped even after a long contiguous run of hits. */
    double allowance=limit*total;
    if (carry) {
        seen.credit+=allowance;
        allowance=seen.credit < 80*total ? seen.credit : 80*total;
    }
    *retired=0;
    for (unsigned i=m;i>1;--i) {
        unsigned j=rank[i-1], e=(unsigned)ids[j];
        if (seen.bits[e/64] & (UINT64_C(1)<<(e%64))) continue;
        double next=removed+(double)weights[j]*weights[j];
        if (next*1000.0>allowance) break;
        removed=next;
        ids[j]=-1;
        weights[j]=0;
        ++*retired;
    }
    if (history) {
        for (unsigned j=0;j<k;j++) if (ids[j]>=0 && weights[j]>0) {
            unsigned e=(unsigned)ids[j];
            seen.bits[e/64]|=UINT64_C(1)<<(e%64);
        }
        if (carry) seen.credit-=removed*1000.;
        history[t]=seen;
    }
    *energy=total;
    *lost=removed;
    return true;
}

static inline bool hy4_mask_prefix(hy4_seen *h,unsigned t,int32_t *ids,float *weights,unsigned k,unsigned limit,
                                   unsigned *retired,double *energy,double *lost) {
    return hy4_mask_policy(false,h,t,ids,weights,k,limit,retired,energy,lost);
}

static inline bool hy4_row_mask(int32_t *ids, float *weights, unsigned k, unsigned limit,
                                 unsigned *retired, double *energy, double *lost) {
    return hy4_mask_prefix(NULL,0,ids,weights,k,limit,retired,energy,lost);
}

/* One integer per routed trunk layer. -1 explicitly removes the
 * entire routed residual. Zero leaves all valid routes in that layer. */
static inline bool hy4_limits(const char *text, int limit[42]){
    for (unsigned l=1;l<=41;l++) {
        char *end;
        long v=strtol(text,&end,10);
        if (end==text || v < -1 || v>1000 || *end!=(l==41 ? 0 : ',')) return false;
        limit[l]=(int)v;
        text=end+1;
    }
    return true;
}
#endif
