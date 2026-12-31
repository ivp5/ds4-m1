/* Portable metadata planner tests. These do not exercise Metal or SSD I/O. */
#include "cache_plan.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N CACHE_PLAN_MAX_SLOTS
static cache_plan plan;
static int verify_commit = 1;
static cache_slot slots[N];
static uint64_t payload[N];
static uint32_t random_state = 0x75a69c31;
static uint32_t random_u32(void) {
    random_state ^= random_state << 13;
    random_state ^= random_state >> 17;
    random_state ^= random_state << 5;
    return random_state;
}
static uint64_t fingerprint(int e) {
    return ((uint64_t)(unsigned)e * UINT64_C(0x9e3779b97f4a7c15)) ^ UINT64_C(0x37158c4f93ab517b);
}
static void put(int p, int e, uint32_t worth) {
    slots[p] = (cache_slot){.expert=e, .worth=worth, .recent=(uint64_t)e};
    payload[p] = fingerprint(e);
}
static uint64_t total(int n) {
    uint64_t sum=0;
    for (int i=0;i<n;i++) if (slots[i].expert>=0) sum += slots[i].worth;
    return sum;
}
static void commit(int count, int target, int width) {
    int retired[N] = {0};
    for (int i=0;i<plan.n_victims;i++) {
        assert(plan.victims[i]>=0 && plan.victims[i]<count/width);
        assert(!retired[plan.victims[i]]);
        retired[plan.victims[i]]=1;
    }
    for (int i=0;i<plan.n_copy;i++) {
        int s=plan.src[i], d=plan.dst[i];
        assert(s>=0 && s<count && d>=0 && d<count);
        assert(retired[s/width] && !retired[d/width]);
        assert(slots[s].expert>=0 && !slots[d].protected_slot);
        assert(slots[d].expert<0 || slots[s].worth>slots[d].worth);
        slots[d]=slots[s];
        payload[d]=payload[s];
        slots[s].expert=-1;
    }
    for (int i=0;i<plan.n_moves;i++) {
        int from=plan.moves_from[i], to=plan.moves_to[i];
        assert(from>=target/width && from<count/width);
        assert(to>=0 && to<target/width && retired[to] && !retired[from]);
        for (int j=0;j<width;j++) {
            slots[to*width+j]=slots[from*width+j];
            payload[to*width+j]=payload[from*width+j];
        }
    }
    if (verify_commit) for (int i=0;i<target;i++) if (slots[i].expert>=0) {
        assert(payload[i]==fingerprint(slots[i].expert));
        for (int j=0;j<i;j++) assert(slots[i].expert!=slots[j].expert);
    }
}
static void fixture(void) {
    static const uint32_t values[]={90,1,1,1,80,80,80,80,70,70,70,2};
    static const uint64_t expected[]={413,482,532,620};
    for (int remap=0;remap<2;remap++) for (int compact=0;compact<2;compact++) {
        for (int i=0;i<12;i++) put(i,i,values[i]);
        assert(cache_make_plan(&plan,slots,12,8,4,remap,compact,1));
        assert(plan.n_victims==1 && plan.n_copy==compact);
        assert(plan.victims[0]==(remap?0:2));
        commit(12,8,4);
        assert(total(8)==expected[remap*2+compact]);
        if (remap && compact) {
            int found=0;
            for (int i=0;i<8;i++) if (slots[i].expert==0) {
                assert(payload[i]==fingerprint(0)); found=1;
            }
            assert(found);
        }
    }
}
static void random_plans(void) {
    for (int trial=0;trial<2000;trial++) {
        uint64_t sums[8]={0};
        for (int i=0;i<32;i++) {
            put(i,i,random_u32()%10000);
            if ((random_u32()%8)==0) slots[i].expert=-1, slots[i].worth=0;
            if (slots[i].expert>=0) sums[i/4]+=slots[i].worth;
        }
        int remove=1+(int)(random_u32()%7), target=32-4*remove;
        uint64_t min=0;
        for (int j=0;j<remove;j++) {
            int best=-1;
            for (int k=0;k<8;k++) if (sums[k]!=UINT64_MAX &&
                (best<0 || sums[k]<sums[best])) best=k;
            min+=sums[best]; sums[best]=UINT64_MAX;
        }
        uint64_t before=total(32);
        assert(cache_make_plan(&plan,slots,32,target,4,1,0,0));
        commit(32,target,4);
        assert(total(target)==before-min);
    }
}

/* Deliberately scan for one best pair at a time. The reference does not
   use the planner's bounded insertion lists. Small score/recency ranges
   force ties, including equal-valued destinations. */
static void rescue_reference(void) {
    for (int trial = 0; trial < 4000; trial++) {
        int target = 4 * (1 + random_u32() % 7);
        int budget = random_u32() % 9;
        int remap = random_u32() & 1;
        for (int i = 0; i < 32; i++) {
            put(i, i, random_u32() % 8);
            slots[i].recent = random_u32() % 4;
            if (random_u32() % 5 == 0) slots[i].expert = -1;
            if (i < target && random_u32() % 11 == 0) slots[i].protected_slot = 1;
        }
        assert(cache_make_plan(&plan, slots, 32, target, 4, remap, 1, budget));
        bool victim[8] = {0}, source_used[32] = {0}, dest_used[32] = {0};
        uint64_t retained = 0, improved = 0;
        for (int i = 0; i < plan.n_victims; i++) victim[plan.victims[i]] = true;
        for (int i = 0; i < 32; i++)
            if (!victim[i/4] && slots[i].expert >= 0) retained += slots[i].worth;
        int count = 0;
        while (count < budget) {
            int src = -1, dst = -1;
            for (int i = 0; i < 32; i++) {
                if (slots[i].protected_slot) continue;
                if (victim[i/4] && slots[i].expert >= 0 && !source_used[i]) {
                    if (src < 0 || slots[i].worth > slots[src].worth ||
                        (slots[i].worth == slots[src].worth && slots[i].recent > slots[src].recent) ||
                        (slots[i].worth == slots[src].worth && slots[i].recent == slots[src].recent && i < src))
                        src = i;
                } else if (!victim[i/4] && !dest_used[i]) {
                    int empty = slots[i].expert < 0;
                    int oldempty = dst >= 0 && slots[dst].expert < 0;
                    if (dst < 0 || empty > oldempty ||
                        (empty == oldempty && !empty && slots[i].worth < slots[dst].worth) ||
                        (empty == oldempty && (empty || slots[i].worth == slots[dst].worth) && slots[i].recent < slots[dst].recent) ||
                        (empty == oldempty && (empty || slots[i].worth == slots[dst].worth) && slots[i].recent == slots[dst].recent && i < dst))
                        dst = i;
                }
            }
            if (src < 0 || dst < 0 ||
                (slots[dst].expert >= 0 && slots[src].worth <= slots[dst].worth)) break;
            assert(count < plan.n_copy);
            assert(plan.src[count] == src && plan.dst[count] == dst);
            improved += slots[src].worth - (slots[dst].expert < 0 ? 0 : slots[dst].worth);
            source_used[src] = dest_used[dst] = true;
            count++;
        }
        assert(plan.n_copy == count);
        commit(32, target, 4);
        assert(total(target) == retained + improved);
        assert(total(target) >= retained);
    }
}

/* A single call represents the entire 38-slab controller decision. */
static void bulk_budget(void) {
    for (int i = 0; i < 3584; i++) put(i, i, i < 1152 ? 1 : 100);
    assert(cache_make_plan(&plan, slots, 3584, 1152, 64, false, true, 8));
    assert(plan.n_victims == 38 && plan.n_copy == 8);
    for (int i = 0; i < plan.n_copy; i++) {
        assert(plan.src[i] >= 1152 && plan.dst[i] < 1152);
    }
    assert(cache_make_plan(&plan, slots, 3584, 1152, 64, false, true, 0));
    assert(plan.n_copy == 0 && plan.n_victims == 38);
}
static void edges(void) {
    for(int i=0;i<12;i++) put(i,i,UINT32_MAX);
    assert(cache_make_plan(&plan,slots,12,8,4,1,0,0));
    assert(plan.victims[0]==2);
    for(int i=0;i<12;i++) put(i,i,(i<8)?100:1);
    assert(cache_make_plan(&plan,slots,12,8,4,0,1,4));
    assert(plan.n_copy==0);
    slots[0].expert=-1;
    assert(cache_make_plan(&plan,slots,12,8,4,0,1,1));
    assert(plan.n_copy==1 && plan.dst[0]==0);
    /* Stale scores in two empty slots must not override recency or slot ID. */
    slots[1].expert=-1; slots[0].worth=1000; slots[1].worth=0;
    slots[0].recent=1; slots[1].recent=2;
    assert(cache_make_plan(&plan,slots,12,8,4,0,1,1));
    assert(plan.n_copy==1 && plan.dst[0]==0);
    slots[1].recent=1;
    assert(cache_make_plan(&plan,slots,12,8,4,0,1,1));
    assert(plan.n_copy==1 && plan.dst[0]==0);
    for(int i=0;i<12;i++) put(i,i,i<8?1:100);
    slots[0].protected_slot=1;
    assert(cache_make_plan(&plan,slots,12,8,4,0,1,4));
    for(int i=0;i<plan.n_copy;i++) assert(plan.dst[i]!=0);
    for(int i=0;i<12;i++) put(i,i,1);
    for(int i=8;i<12;i++) slots[i].protected_slot=1;
    assert(!cache_make_plan(&plan,slots,12,8,4,0,0,0));
}
static void repeated(void) {
    for (int cycle=0;cycle<500;cycle++) {
        for (int i=0;i<32;i++) put(i,cycle*32+i,random_u32()%1000);
        int count=32;
        for (int round=0;round<4;round++) {
            int target=count-4;
            assert(cache_make_plan(&plan,slots,count,target,4,1,1,3));
            commit(count,target,4);
            count=target;
        }
        /* Refill and simulate purge before regrowth. */
        for (int i=0;i<count;i++) if ((random_u32()%5)==0) slots[i].expert=-1;
        for (int i=0;i<32;i++) if (i>=count || slots[i].expert<0)
            put(i,cycle*64+100000+i,random_u32()%1000);
        assert(cache_make_plan(&plan,slots,32,16,4,1,1,8));
        commit(32,16,4);
    }
}
static int compare_double(const void *a, const void *b) {
    double x=*(const double *)a, y=*(const double *)b;
    return (x>y)-(x<y);
}
/* Simulated demand is a fixed replay over original expert IDs. */
static void benchmark(void) {
    enum { TRIALS=50, COUNT=3584, WIDTH=64, REQUESTS=20000 };
    static unsigned char resident[COUNT];
    static uint16_t demand[REQUESTS];
    static double elapsed[TRIALS];
    const char *scenario[]={"control","moderate","high","critical"};
    const int target[]={COUNT, COUNT-WIDTH,1152,1152};
    const int budget[]={0,64,8,0};
    uint32_t state=0x132ba941;
    for (int i=0;i<REQUESTS;i++) {
        state=state*1664525u+1013904223u;
        /* Bias demand toward experts with larger fixed score. */
        unsigned a=state%COUNT;
        state=state*1664525u+1013904223u;
        unsigned b=state%COUNT;
        demand[i]=(uint16_t)(a>b?a:b);
    }
    verify_commit=0;
    for (int sc=0;sc<4;sc++) for (int remap=0;remap<2;remap++)
      for (int compact=0;compact<2;compact++) {
        unsigned long hits=0, copies=0, moves=0;
        for (int t=0;t<TRIALS;t++) {
            // Keep some locality but mix outliers into each slab so a
            // whole-slab ranking does not already solve the rescue problem.
            for (int i=0;i<COUNT;i++) {
                int e = i%8 ? i : COUNT-8-i;
                put(i,e,(uint32_t)(e+1));
            }
            clock_t start=clock();
            if (target[sc]!=COUNT) {
                assert(cache_make_plan(&plan,slots,COUNT,target[sc],WIDTH,
                                       remap,compact,budget[sc]));
                copies+=(unsigned)plan.n_copy;
                moves+=(unsigned)plan.n_moves;
                commit(COUNT,target[sc],WIDTH);
            }
            elapsed[t]=1000.0*(clock()-start)/CLOCKS_PER_SEC;
            memset(resident,0,sizeof resident);
            for (int i=0;i<target[sc];i++) if (slots[i].expert>=0)
                resident[slots[i].expert]=1;
            for (int i=0;i<REQUESTS;i++) hits+=resident[demand[i]];
        }
        qsort(elapsed,TRIALS,sizeof elapsed[0],compare_double);
        unsigned long misses=(unsigned long)TRIALS*REQUESTS-hits;
        printf("%s remap=%d compact=%d slots=%d->%d trials=%d "
               "copies=%lu moves=%lu modeled_payload_bytes=%llu "
               "hits=%lu misses=%lu modeled_miss_bytes=%llu "
               "shrink_cpu_median_ms=%.3f p95_ms=%.3f\n",
               scenario[sc],remap,compact,COUNT,target[sc],TRIALS,
               copies,moves,(unsigned long long)copies*8912896ULL,
               hits,misses,(unsigned long long)misses*8912896ULL,
               elapsed[TRIALS/2],elapsed[(TRIALS*95+99)/100-1]);
      }
    puts("Synthetic metadata and fixed demand replay only. Misses are not inserted,");
    puts("bytes are modeled, and timings include simulated metadata commit.");
    puts("No Metal, SSD, synchronization, first release, or token metrics measured.");
}
int main(int argc, char **argv) {
    if (argc==2 && !strcmp(argv[1],"--benchmark")) { benchmark(); return 0; }
    fixture(); edges(); random_plans(); rescue_reference(); bulk_budget(); repeated();
    puts("portable planner tests passed");
    return 0;
}
