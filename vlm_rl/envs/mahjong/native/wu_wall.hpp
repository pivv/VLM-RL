// MT19937 over independent physical tables. The protocol uses NumPy's
// low-bit mask for deals and Python's high-bit randbelow for PRISM.
// Keep rejected draws: their count affects every subsequent wall.
namespace wu_wall {
using Word = unsigned int;
struct Wall {
    Word tiles[136], keys[624], pos, first, stop, paired, lo, hi;
    void seed_pair() {
        keys[0]=19650218u;
        for (int i=1;i<624;++i)
            keys[i]=1812433253u*(keys[i-1]^(keys[i-1]>>30))+i;
        int i=1,j=0;
        for(int k=0;k<624;++k) {
            keys[i]=(keys[i]^((keys[i-1]^(keys[i-1]>>30))*1664525u))+(j?hi:lo)+j;
            j=hi?(j^1):0;
            if(++i==624) { keys[0]=keys[623]; i=1; }
        }
        for(int k=1;k<624;++k) {
            keys[i]=(keys[i]^((keys[i-1]^(keys[i-1]>>30))*1566083941u))-i;
            if(++i==624) { keys[0]=keys[623]; i=1; }
        }
        keys[0]=0x80000000u;
        pos=624;
    }
    Word sample() {
        if(pos==624) {
            for(int i=0;i<624;++i) {
                Word w=(keys[i]&0x80000000u)|(keys[(i+1)%624]&0x7fffffffu);
                keys[i]=keys[(i+397)%624]^(w>>1)^((w&1)?0x9908b0dfu:0);
            }
            pos=0;
        }
        Word w=keys[pos++];
        w^=w>>11; w^=(w<<7)&0x9d2c5680u; w^=(w<<15)&0xefc60000u;
        return w^(w>>18);
    }
    void shuffle() {
        if(paired) seed_pair();
        for(Word n=stop-first;n>1;--n) {
            int shift=32;
            for(Word limit=n-!paired;limit;limit>>=1) --shift;
            Word x;
            do { Word raw=sample(); x=paired?raw>>shift:raw&(~0u>>shift); } while(x>=n);
            Word t=tiles[first+n-1]; tiles[first+n-1]=tiles[first+x]; tiles[first+x]=t;
        }
    }
};
static_assert(sizeof(Wall)==766*4);
} // namespace wu_wall
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_walls(wu_wall::Wall* wall,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) wall[i].shuffle();
}
#else
extern "C" void wu_walls(wu_wall::Wall* wall,int n) {
    for(int i=0;i<n;++i) wall[i].shuffle();
}
#endif

// Same 53-bit construction as random.Random.random(). No draws for retired
// lanes or forced PRISM replies. Each trial arm has four private cursors.
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_uniforms(
#else
extern "C" void wu_uniforms(
#endif
    wu_wall::Wall* streams,const long long* positions,double* values,int n) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
#else
    for(int i=0;i<n;++i) {
#endif
    if(positions[i]<0) values[i]=0;
    else {
        auto& rng=streams[positions[i]];
        unsigned a=rng.sample()>>5;
        unsigned b=rng.sample()>>6;
        values[i]=(a*67108864.0+b)*(1.0/9007199254740992.0);
    }
#ifndef __CUDACC_RTC__
    }
#endif
}
