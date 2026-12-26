// Ordinary-match PRISM. The hand-specific reviews use independent reservoirs.
// Each original table owns one MT19937 stream and one sorted priority array.
// Keep the random draw order of mahjong_counterfactual.Selector, including
// rejection sampling for singleton alternatives and the nonce on replacement.
#ifndef __CUDACC_RTC__
#include <cmath>
#endif
namespace wu_select {
using namespace wu_table;
using wu_wall::Wall;
struct Pick {
    int tag, alt, erase, insert;
    unsigned lo, hi;
    double priority;
};
static_assert(sizeof(Pick)==32);

inline double uniform(Wall& rng) {
    unsigned a=rng.sample()>>5, b=rng.sample()>>6;
    return (double(a)*67108864.0+b)/9007199254740992.0;
}
inline int choose(Wall& rng,Bits mask) {
    unsigned count=0,shift=32,index;
    for(Bits m=mask;m;m&=m-1) ++count;
    for(unsigned m=count;m;m>>=1) --shift;
    do {index=rng.sample()>>shift;} while(index>=count);
    while(index) {mask &= mask-1; --index;}
    int pos=0;
    while(!(mask&1)) {mask>>=1;++pos;}
    return pos;
}
inline void decide(const Output& o, const wu_resident::Review& r,
                   const long long* choices,const float* risk,int played,double logp,
                   Wall& rng,double* scores,int budget,int flags,Pick& out) {
    out.tag=0;
    if(o.n<2 || played<0 || played>=o.n) return;
    const bool offer=o.kind!=Cut;
    const bool win=o.kind==Ron || o.kind==Tsumo;
    if(flags&1) {
        if(win && o.round>=((o.game&8)?7:3)) {
            out={8,1-played,-1,-1,rng.sample(),rng.sample(),0.};
            return;
        }
        if(uniform(rng)>=((offer||r.critical)?0.10:0.02)) return;
    }
    int n=int(scores[0]), drop=-1, tag=0, alt=-1;
    double priority=0.;
    ++scores;
    if((flags&2) && budget>=2 && r.belief>=0) {
        int p=int(choices[11*played+2])-1, q=int(choices[11*r.belief+2])-1;
        float d=risk[p]-risk[q];
        priority=1.+double(d<0?-d:d)/4.;
        if(!n || scores[n-1]<priority) {
            if(n && scores[n-1]>=1.) drop=--n;
            tag=7;alt=r.belief;
        }
    }
    if(!tag) {
        Bits mask=unsigned(r.mask);
        tag=r.kind;
        // Full physical discard sets fit in 28 bits. Larger response sets
        // still use the actual legal mask (the table supports 53 options).
        if(o.n>28 && offer) {
            mask=0;tag=1;
            for(int j=1;j<o.n;++j) if(choices[11*j]) mask|=one<<j;
            if(!choices[0]) return;
        }
        if(!tag || !mask) return;
        int weight=tag==1?8:tag==2?32:tag==3||tag==4?16:tag==5?3:1;
        if(tag==1 && played) alt=0;
        else if(tag==2) {alt=0;while(!(mask&1)){++alt;mask>>=1;}}
        else alt=choose(rng,mask);
        priority=pow(uniform(rng),1.0/weight);
        if(budget>=2 && win && (played==0 || logp < -0.05129329438755058)) {
            priority+=1.;
            if(n && scores[n-1]>=1.) {
                if(priority<=scores[n-1]) return;
                drop=--n;
            }
        }
    }
    if(n==budget) {
        if(priority<=scores[0]) return;
        drop=0;
        --n;
        for(int i=0;i<n;++i) scores[i]=scores[i+1];
    }
    int j=n;
    while(j>0 && scores[j-1]>priority) {scores[j]=scores[j-1];--j;}
    scores[j]=priority;
    scores[-1]=n+1;
    out={tag,alt,drop,j,rng.sample(),rng.sample(),priority};
}
} // namespace wu_select

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_select_roots(
#else
extern "C" void wu_select_roots(
#endif
    const wu_table::Table* states,const wu_resident::Spec* specs,
    const wu_resident::Review* reviews,const long long* choices,const float* risk,
    const long long* actions,const double* logp,wu_wall::Wall* rng,double* scores,
    wu_select::Pick* out,int width,int budget,int flags,int n) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
#else
    for(int i=0;i<n;++i) {
#endif
    const int slot=specs[i].slot, lane=slot/2;
    wu_select::decide(states[slot].o,reviews[i],choices+11*width*i,
        (flags&2)?risk+14*i:nullptr,int(actions[i]),logp[i],rng[lane],
        scores+(budget+1)*lane,budget,flags,out[i]);
#ifndef __CUDACC_RTC__
    }
#endif
}
