/* The small oracle checks all legal subsets using exact integer masses.
 * It shares neither the ordering nor the removal algorithm with the engine. */
#include <stdio.h>
#include <stdlib.h>
#include "../hy4/row_mask.h"
#include "../hy4/tiles.h"

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"row mask failed at %d\n",__LINE__); exit(1); } } while(0)
static unsigned rows, binding, holes, invalid, alternatives;
static const unsigned limits[]={1,60,100,199,200,201,333,500,999,1000};

static unsigned solve(const int32_t *ids, const unsigned *weights, unsigned k, unsigned limit) {
    float w[16];
    int32_t copy[16];
    unsigned used=0, total=0, removed;
    double sum, lost;
    for (unsigned j=0;j<k;j++) {
        copy[j]=ids[j];
        w[j]=(float)weights[j];
        used+=(ids[j]>=0);
        total+=weights[j]*weights[j];
    }
    REQUIRE(hy4_row_mask(copy,w,k,limit,&removed,&sum,&lost));
    REQUIRE(sum==total && limit*total>=1000*lost);
    unsigned alive=0, mask=0, mass=0;
    for (unsigned j=0;j<k;j++) {
        if (copy[j]<0) { REQUIRE(copy[j]==-1 && w[j]==0); continue; }
        REQUIRE(copy[j]==ids[j] && w[j]==weights[j]);
        alive++;
        mask|=1u<<copy[j];
        mass+=weights[j]*weights[j];
    }
    REQUIRE(alive+removed==used && total==lost+mass);
    unsigned minsize=k+1, maxmass=0, lex=~0u;
    for (unsigned bits=0;bits<(1u<<k);bits++) {
        unsigned n=0,m=0,chosen=0;
        for (unsigned j=0;j<k;j++) if (bits&(1u<<j)) {
            if (ids[j]<0) { n=k+2; break; }
            m+=weights[j]*weights[j];
            n++;
            chosen|=1u<<ids[j];
        }
        if (n>k || (!n && used)) continue;
        alternatives++;
        if (limit*total<1000*(total-m)) continue;
        if (n<minsize || (n==minsize && (m>maxmass || (m==maxmass && chosen<lex)))) {
            minsize=n;
            maxmass=m;
            lex=chosen;
        }
    }
    REQUIRE(alive==minsize && mass==maxmass && mask==lex);
    rows++;
    binding+=(used>1 && alive>1);
    holes+=used<k;
    return mask;
}

static unsigned prefix_step(hy4_seen *v, unsigned t, unsigned k, unsigned x, unsigned cap) {
    int32_t ids[5]; float w[5];
    for (unsigned j=0;j<k;j++,x/=4) { ids[j]=(int32_t)j; w[j]=(float)(1+x%4); }
    unsigned retired; double energy,lost;
    REQUIRE(hy4_mask_prefix(v,t,ids,w,k,cap,&retired,&energy,&lost));
    unsigned mask=0;
    for (unsigned j=0;j<k;j++) if(ids[j]>=0)mask|=1u<<ids[j];
    REQUIRE(__builtin_popcount(mask)+retired==k && lost*1000<=energy*cap);
    return mask;
}
static void prefix_test(void){
    unsigned cases=0,negative=0;
    hy4_seen v[64]={0};
    unsigned caps[]={0,60,200,500,1000};
    for(unsigned k=1;k<=5;k++) for(unsigned x=0;x<(1u<<(2*k));x++) {
        unsigned a[5],sum=0,top=0;
        for(unsigned j=0;j<k;j++) {
            unsigned w=1+((x>>(j*2))&3);
            sum+=a[j]=w*w;
            if(a[j]>a[top])top=j;
        }
        for(unsigned past=0;past<(1u<<k);past++) for(unsigned q=0;q<5;q++) {
            unsigned cap=caps[q],spent=999,retained=0,best=0;
            for(unsigned set=1;set<(1u<<k);set++){
                if(!(set&(1u<<top)) || (set&past)!=past)continue;
                unsigned money=__builtin_popcount(set&~past),power=0;
                for(unsigned j=0;j<k;j++)if(set&(1u<<j))power+=a[j];
                if(1000*(sum-power)>cap*sum)continue;
                if(money<spent || (money==spent && power>retained)) {
                    spent=money;retained=power;best=set;
                }
            }
            v[0].bits[0]=past;
            unsigned got=prefix_step(v,1,k,x,cap);
            REQUIRE(got==best && v[1].bits[0]==best);
            negative+=prefix_step(v,0,k,x,cap)!=best;
            ++cases;
        }
    }
    hy4_seen full[64]={0};
    for(unsigned j=0;j<64;j++)prefix_step(full,j,5,j*341,500);
    for(unsigned at=0;at<64;at++){
        memcpy(v,full,sizeof v);
        for(unsigned j=at;j<64;j++)prefix_step(v,j,5,j*73,333);
        for(unsigned j=at;j<64;j++)prefix_step(v,j,5,j*341,500);
        REQUIRE(!memcmp(v,full,sizeof v));
    }
    int profile[42];
    char spec[256]={0};
    for(int j=0;j<41;j++)strcat(spec,j?",60":"60");
    REQUIRE(hy4_limits(spec,profile) && profile[41]==60);
    REQUIRE(!hy4_limits(spec+3,profile));
    strcat(spec,",60");
    REQUIRE(!hy4_limits(spec,profile) && !hy4_limits("9999",profile));
    REQUIRE(negative>0);
    printf("prefix mask %u exhaustive, %u past-erasure counterexamples, 64 rollback locations\n",cases,negative);
}
/* Integer check with a competing continuation. Deliberately warm
 * the credit before the first disputed request. */
static void credit_row(hy4_seen *h, unsigned t, unsigned r, unsigned salt) {
    int32_t id[4]={0,1+(int)((t+salt)%4),6+(int)(t%5),12+(int)(salt%7)};
    int32_t before[4];
    float w[4]={9, (float)(1+r%5), (float)(1+(r/5)%5), (float)(1+(r/25)%5)};
    if (t%8<3) w[0]=w[1]=w[2]=w[3]=16;
    double total=0,lost=0,expected=0,actual=0;
    for (int j=0;j<4;j++) {before[j]=id[j]; expected+=w[j]*w[j];}
    const hy4_seen prior=t%32 ? h[t-1] : (hy4_seen){0};
    unsigned n=0;
    float original[4];memcpy(original,w,sizeof w);
    REQUIRE(hy4_mask_policy(true,h,t,id,w,4,20,&n,&total,&lost));
    uint64_t bits=prior.bits[0];
    for (int j=0;j<4;j++) {
        if (id[j]==-1) {
            REQUIRE(w[j]==0 && !(prior.bits[0] & (1ull<<before[j])));
            actual+=original[j]*original[j];
        } else {
            REQUIRE(id[j]==before[j] && w[j]==original[j]);
            bits|=1ull<<id[j];
        }
    }
    REQUIRE(h[t].bits[0]==bits && expected==total && actual==lost);
    REQUIRE(actual*1000<=80*expected);
    REQUIRE(h[t].credit>=0 && h[t].credit+actual*1000==prior.credit+20*expected);
    if (t==3 && r==0) REQUIRE(n>0);
}
static void credit_test(void) {
    hy4_seen h[64]={0}, ref[64]={0};
    for (unsigned r=0;r<1536;r++) for (unsigned t=0;t<64;t++) credit_row(h,t,r+t*t+1,r);
    for (unsigned t=0;t<64;t++) credit_row(ref,t,0,0);
    for(unsigned i=0;i<64;i++){
        memcpy(h,ref,sizeof h);
        for(unsigned t=i;t<64;t++) credit_row(h,t,91+t,3);
        for(unsigned t=i;t<64;t++) credit_row(h,t,0,0);
        REQUIRE(memcmp(h,ref,sizeof h)==0);
    }
    puts("credit: 98304 histories and 64 alternate suffixes");
}
/* Exhaust the hidden allocation, including an adversarial placement of
 * protected pages. Compare the closed form with the least file count
 * consistent with the observable margins. */
static void file_slack_test(void) {
    unsigned cases=0;
    for(unsigned a=0;a<=16;a++) for(unsigned f=0;f<=16;f++)
    for(unsigned i=0;i<=a+f;i++) for(unsigned p=0;p<=18;p++) {
        unsigned worst=999;
        for(unsigned ia=0;ia<=a && ia<=i;ia++) {
            unsigned fi=i-ia;
            if(fi>f) continue;
            for(unsigned used=0;used<=p && used<=fi;used++)
                if(fi-used<worst) worst=fi-used;
        }
        REQUIRE(hy4_file_slack(i,a,f,p)==worst);
        cases++;
    }
    REQUIRE(hy4_file_slack(UINT64_MAX,1,2,1)==1);
    REQUIRE(hy4_file_slack(1,UINT64_MAX,10,0)==0);
    printf("%u inactive-page margins, minimum exposed file pages exact\n",cases);
}
int main(void) {
    file_slack_test();
    credit_test();
    unsigned churn=0;
    for (unsigned n=1;n<=41;++n) {
        unsigned hits[41]={0};
        for (unsigned l=0;l<41;++l) {
            unsigned current=hy4_stripe(l,n);
            REQUIRE(current<n);
            ++hits[current];
            if (n==1) continue;
            unsigned old=hy4_stripe(l,n-1);
            REQUIRE((current!=old)==(current==n-1));
            churn+=(l%n!=l%(n-1) && l%n!=n-1);
        }
        for (unsigned k=0;k<n;++k) REQUIRE(hits[k]);
    }
    REQUIRE(churn);
    printf("41 bank layouts, ordinary modulo would churn %u unaffected assignments\n",churn);
    prefix_test();
    unsigned w[16], reverse_w[16];
    int32_t ids[16], reverse_ids[16];
    for (unsigned k=1, end=5;k<=5;k++, end*=5) {
        for (unsigned z=0;z<end;z++) {
            unsigned v=z;
            for (unsigned j=0;j<k;j++, v/=5) {
                unsigned a=v%5;
                ids[j]=reverse_ids[k-1-j]=a ? (int32_t)j : -1;
                w[j]=reverse_w[k-1-j]=a;
            }
            for (unsigned j=0;j<sizeof limits/sizeof *limits;j++) {
                unsigned m=solve(ids,w,k,limits[j]);
                REQUIRE(m==solve(reverse_ids,reverse_w,k,limits[j]));
            }
        }
    }
    for (unsigned i=0;i<16;i++) { ids[i]=(int32_t)i; w[i]=16-i; }
    solve(ids,w,16,60);
    /* Two equal half-row weights retain the lower ID at the exact boundary. */
    ids[0]=1;ids[1]=0;w[0]=w[1]=2;
    REQUIRE(solve(ids,w,2,500)==1 && solve(ids,w,2,499)==3);
    /* The old pooled rule kept the first row's weak term if a future
     * row named it as strongest. Both contexts must select just ID 1. */
    w[0]=4; w[1]=1;
    REQUIRE(solve(ids,w,2,60)==2);
    int32_t tail[2]={0,2};
    unsigned tail_w[2]={4,1};
    REQUIRE(solve(tail,tail_w,2,60)==1);
    REQUIRE(solve(ids,w,2,60)==2);
    unsigned z=0;
    double t,s;
    uint32_t bad[]={0x7fc10001u,0x7f800000u,0xff800000u,0xbf800000u};
    for (unsigned j=0;j<4;j++) {
        float a[2]={1.0f,0.0f};
        memcpy(a+1,bad+j,4);
        REQUIRE(!hy4_row_mask(ids,a,2,60,&z,&t,&s)); invalid++;
    }
    float a[2]={1,1};
    ids[0]=512;REQUIRE(!hy4_row_mask(ids,a,2,60,&z,&t,&s));invalid++;
    a[0]=0;REQUIRE(!hy4_row_mask(ids,a,2,60,&z,&t,&s));invalid++;
    a[0]=1;
    ids[0]=-1;REQUIRE(!hy4_row_mask(ids,a,2,60,&z,&t,&s));invalid++;
    printf("Hy4 row mask: %u rows, %u subsets, %u binding rows, %u with holes, %u invalid inputs rejected\n",
           rows, alternatives, binding, holes, invalid);
    return 0;
}
