/* Exercise the storage loop without loading a model. Uses a single small
 * temporary file in the working directory and real kernel completions. */
#include <assert.h>
#include <stdio.h>
#include <fcntl.h>
#include <sys/mman.h>
enum { HY4_SLOTS=512, HY4_RUN=16 };
#include "../hy4/refill.h"
static uint16_t slot[HY4_SLOTS];
static uint8_t need[HY4_SLOTS];

/* Mark the required bytes independently, one expert at a time. A page
 * shared by consecutive runs has to contribute once, even out of order.
 * Compare the complete allocation, including the untouched gaps. */
static void test_pages(int fd, const uint8_t *input, size_t extent,
                       const uint64_t *src, size_t stride, size_t page) {
    const size_t pitch=hy4_io_pitch(stride,page), size=3*pitch;
    uint8_t *dst=NULL, *expected=malloc(size), *covered=malloc(size/page);
    assert(expected && covered && !posix_memalign((void **)&dst,page,size));
    unsigned cases=0;
    for (unsigned width=1;width<=HY4_EVENTS;width++) {
        assert(hy4_io_setup(width,stride,page));
        for (unsigned mode=0;mode<8;mode++) {
            memset(expected,0x93,size);
            memset(dst,0x93,size);
            memset(covered,0,size/page);
            size_t total=0;
            for (unsigned i=0;i<HY4_SLOTS;i++) {
                bool select[]={false,true,i==511,i==0,i%17!=0,i%2==1,
                    i>=12 && i<=28,i%97<=20};
                need[i]=select[mode]?2:0;
                if (!need[i]) continue;
                for (unsigned b=0;b<3;b++) {
                    size_t p=src[b]+i*stride, off=src[b]/page;
                    for (size_t j=p/page;j<=(p+stride-1)/page;j++) {
                        size_t t=b*(pitch/page)+j-off;
                        assert(t<(b+1)*(pitch/page) && (j+1)*page<=extent);
                        if (!covered[t]) total+=page;
                        covered[t]=1;
                        memcpy(expected+t*page,input+j*page,page);
                    }
                }
            }
            uint64_t bytes=0;
            assert(hy4_io_fill(fd,dst,pitch,src,stride,page,need,NULL,NULL,&bytes));
            assert(total==bytes && !memcmp(dst,expected,size));
            assert(!g_hy4_refill.scatter && !g_hy4_io.used && g_hy4_io.done==g_hy4_io.submitted);
            if (total) {
                dst[0]^=1;
                assert(memcmp(dst,expected,size)!=0);
            }
            ++cases;
        }
        uint64_t bytes=0;
        assert(!hy4_io_fill(fd,dst,pitch-1,src,stride,page,need,NULL,NULL,&bytes) && !bytes);
    }
    printf("aligned pages %u exact, no scatter\n",cases);
    free(dst);free(expected);free(covered);
}

typedef struct { float value; unsigned age, index; } ref_item;
static int ref_cmp(const void *a,const void *b) {
    const ref_item *x=a,*y=b;
    if (x->value!=y->value) return x->value<y->value ? -1 : 1;
    return (int)x->age-(int)y->age;
}

static void test_heat(void) {
    static hy4_selection sel;
    static uint16_t key[512],next[512],out[513];
    static float heat[3*512];
    static uint32_t count[512];
    static ref_item ref[512];
    unsigned trial=0;
    count[0]=90; count[1]=30;
    hy4_observe(heat,count,0.5f);
    count[0]=1; count[1]=3;
    hy4_observe(heat,count,0.5f);
    assert(heat[0]==0.625f && heat[1]==0.875f);
    hy4_observe(heat,count,63.f/64.f);
    assert(heat[0]==443.f/512.f && heat[1]==825.f/512.f);
    for (unsigned n=0;n<=512;n++) {
        unsigned shift=(133*n+37)&511;
        for (unsigned i=0;i<512;i++) {
            unsigned j=(shift+i*51)&511, e=(i*937+n)%1536;
            next[j]=(j+51)&511;
            key[j]=(i+n)%13 ? e+1 : 0;
            heat[e]=((i*n*97)%61)*(1.f/64);
            ref[i]=(ref_item){ key[j] ? heat[e] : -1, i, j };
        }
        qsort(ref,n,sizeof *ref,ref_cmp);
        unsigned cases[]={0,n/3,n?1:0,n/2,n?n-1:0,n};
        for (unsigned k=0;k<sizeof cases/sizeof *cases;k++) {
            unsigned m=cases[k];
            bool expected[512]={0};
            for (unsigned j=0;j<m;j++) expected[ref[j].index]=true;
            out[m]=65535;
            hy4_choose_slots(&sel,heat,key,next,shift,n,m,out);
            assert(out[m]==65535);
            unsigned got=0;
            for (unsigned j=0;j<512;j++)
                if (expected[j]) { assert(out[got]==j); got++; }
            assert(got==m);
            trial++;
        }
    }
    printf("eviction %u exact\n",trial);
}

int main(void) {
    test_heat();
    const size_t page=(size_t)getpagesize(), stride=2307;
    const size_t pitch=HY4_SLOTS*stride+99, space=3*pitch;
    const uint64_t src[3]={4099,pitch+4701,2*pitch+5291};
    const size_t extent=space+2*page+8192;
    uint8_t *expected=malloc(space), *dst=malloc(space), *input=malloc(extent);
    assert(expected && dst && input);
    int fd=open("refill.bin",O_CREAT|O_WRONLY|O_EXCL,0600);
    assert(fd>=0);
    for (size_t n=0;n<extent;n++) input[n]=(n*13u ^ (n*10501u)>>9 ^ n>>18);
    assert(write(fd,input,extent)==(ssize_t)extent);
    assert(!close(fd));
    fd=open("refill.bin",O_RDWR);
    assert(fd>=0);
    assert(!hy4_io_setup(0,stride,page) && !hy4_io_setup(HY4_EVENTS+1,stride,page));
    unsigned long calls=0, cases=0, fail=0;
    for (unsigned w=1;w<=HY4_EVENTS;w++) {
        size_t bytes=hy4_io_setup(w,stride,page);
        uint8_t *scratch=NULL;
        assert(!posix_memalign((void **)&scratch,page,bytes));
        for (unsigned placement=0;placement<3;++placement)
        for (unsigned mode=0;mode<6;mode++) {
            g_hy4_refill.direct=placement!=0;
            memset(expected,0x5e,space);memset(dst,0x5e,space);
            unsigned count=0;
            for (unsigned i=0;i<HY4_SLOTS;i++) {
                slot[i]=placement==2 ? (i+111)&511 : (511-i*93)&511;
                unsigned mask[]={1,2,2*(i==511),2*(i%17!=0),i%3,2*(i%2)};
                need[i]=mask[mode];
                if (need[i]==2) {
                    ++count;
                    for (unsigned b=0;b<3;b++)
                        memcpy(expected+b*pitch+slot[i]*stride,input+src[b]+i*stride,stride);
                }
            }
            uint64_t reads=0, before=g_hy4_refill.scatter;
            assert(hy4_io_fill(fd,dst,pitch,src,stride,page,need,slot,placement ? NULL : scratch,&reads));
            assert(!g_hy4_io.used && g_hy4_io.done==g_hy4_io.submitted);
            assert(g_hy4_refill.scatter-before==(placement ? 0 : 3*count));
            if (placement) assert(reads==3*count*stride);
            assert(reads>=3*count*stride);
            assert(!memcmp(dst,expected,space));
            if (count) {
                dst[slot[511]*stride]^=1;
                assert(memcmp(dst,expected,space)!=0);
            }
            ++cases;
        }
        if (w>1) assert(g_hy4_io.submitted>0);
        calls+=g_hy4_io.submitted;
        free(scratch);
    }
    /* A full four-release list followed by three isolated requests must
     * leave no previous event in the next suspension list, or vice versa. */
    for (unsigned k=0;k<4;k++) {
        const unsigned width[]={1,3,17,32};
        assert(hy4_io_setup(width[k],stride,page));
        g_hy4_refill.direct=true;
        for (unsigned round=0;round<3;round++) {
            int32_t ids[512];
            uint8_t ready[512]={0};
            uint64_t n=0;
            for (unsigned e=0;e<512;e++) {
                ids[e]=slot[e]=(e+49*round)%512;
                need[e]=2;
            }
            memset(dst,0x7a,space);
            assert(hy4_flow_plan(need,slot,ids,512,ready));
            for (unsigned j=0;j<4;j++) {
                assert(hy4_flow_until(j,fd,dst,pitch,src,stride,slot,&n));
                for (unsigned e=0;e<512;e++) if (ready[slot[e]] || j%2)
                    for (unsigned b=j<2 ? 0:2;b<(j<2 ? 2:3);b++)
                        assert(!memcmp(dst+b*pitch+slot[e]*stride,input+src[b]+e*stride,stride));
            }
            assert(n==1536*stride && !g_hy4_io.used);
            memset(need,0,sizeof need);need[round]=2;n=0;
            assert(hy4_io_fill(fd,dst,pitch,src,stride,page,need,slot,NULL,&n));
            assert(n==3*stride && !g_hy4_io.used && g_hy4_io.submitted==g_hy4_io.done);
            if (g_hy4_refill.wave_only)
                for (unsigned i=0;i<width[k];i++) assert(!g_hy4_io.pending[i]);
        }
    }
    test_pages(fd,input,extent,src,stride,page);
    /* Also cover many pages per record, with the same one-eighth
     * page displacement as the 608256-byte serving records. */
    const uint64_t aligned[3]={64,320,3904};
    const size_t step=page+page/8;
    const size_t extent2=HY4_SLOTS*step+2*page;
    uint8_t *more=malloc(extent2);
    assert(more);
    for (size_t i=0;i<extent2;i++) more[i]=(i*41u+(i>>12)+(i>>18))&255;
    assert(pwrite(fd,more,extent2,0)==(ssize_t)extent2);
    test_pages(fd,more,extent2,aligned,step,page);
    free(more);
    need[511]=2;
    assert(!ftruncate(fd,src[2]+HY4_SLOTS*stride-1));
    for (unsigned w=1;w<=HY4_EVENTS;w++) {
        size_t bytes=hy4_io_setup(w,stride,page);
        uint8_t *scratch=NULL;
        assert(!posix_memalign((void **)&scratch,page,bytes));
        uint64_t n=0;
        assert(!hy4_io_fill(fd,dst,pitch,src,stride,page,need,slot,scratch,&n));
        assert(!g_hy4_io.used && g_hy4_io.done==g_hy4_io.submitted);
        assert(!hy4_io_fill(-1,dst,pitch,src,stride,page,need,slot,scratch,&n));
        assert(!g_hy4_io.used && g_hy4_io.done==g_hy4_io.submitted);
        uint8_t *bank=NULL;
        size_t segment=hy4_io_pitch(stride,page);
        assert(!posix_memalign((void **)&bank,page,3*segment));
        assert(!hy4_io_fill(fd,bank,segment,src,stride,page,need,NULL,NULL,&n));
        assert(!g_hy4_io.used && g_hy4_io.done==g_hy4_io.submitted);
        free(bank);
        g_hy4_refill.direct=true;
        assert(!hy4_io_fill(fd,dst,pitch,src,stride,page,need,slot,NULL,&n));
        assert(!g_hy4_io.used && g_hy4_io.done==g_hy4_io.submitted);
        slot[511]=HY4_SLOTS;
        assert(!hy4_io_fill(fd,dst,pitch,src,stride,page,need,slot,NULL,&n));
        slot[511]=(511+111)&511;
        assert(!g_hy4_io.used && g_hy4_io.done==g_hy4_io.submitted);
        fail+=5;
        free(scratch);
    }
    assert(!close(fd));
    free(expected);free(dst);free(input);
    printf("refill %lu exact, %lu read errors retired, %lu asynchronous completions\n",cases,fail,calls);
    return 0;
}
