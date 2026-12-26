// Private rule state. Never share these buffers with the observer, actor or critic.
// The Python event queue remains responsible for response order and settlement.
namespace wu_turn {
using wt::Bits;
using wt::one;
struct Board {
    int tile, drawn, live, kans, reached, blocked, river[2], waits[4][2];
    int size[4], hand[4][14]; // seat 0 acts, then clockwise
};
struct Claim {
    int kind, seat, called, tiles[4];
};
struct After {
    int valid, drawn, furiten, ron, waits[2], hand[13], count;
    Claim claims[52]; // <=3*4 pon/kan and <=3*4*4 chi (actually <=32 chi in 13 tiles)
};
static_assert(sizeof(Board)==76*sizeof(int));
static_assert(sizeof(After)==384*sizeof(int));

inline Bits bits(const int* limbs) {
    return Bits(limbs[0]) | (Bits(limbs[1])<<17);
}

// For each suit remove the smallest remaining face. Three identical runs
// are interchangeable with three triplets. Thus only count % 3 runs need
// to start at this face after selecting the pair.
inline bool complete(const int* h, int n) {
    if (n==14) {
        int pairs=0, distinct=0, terminals=0;
        for (int f=0; f<34; ++f) {
            pairs += h[f]==2;
            if ((wt::orphans>>f)&1) { distinct += h[f]>0; terminals+=h[f]; }
        }
        if (pairs==7 || (distinct==13 && terminals==14)) return true;
    }
    for (int pair=0; pair<34; ++pair) if (h[pair]>=2) {
        int last=0, previous=0, f=0;
        for (; f<34; ++f) {
            int left=h[f]-2*(f==pair)-last-previous;
            if (left<0) break;
            int runs=left%3;
            if (runs && (f>=27 || f%9>6)) break;
            previous=last;
            last=runs;
        }
        if (f==34) return true;
    }
    return false;
}

inline bool allowed(const Board& v, const int* run, int f, int called) {
    int other = called==0 && f%9<=5 ? f+3 : called==2 && f%9>=3 ? f-3 : -1;
    for (int i=0; i<v.size[1]; ++i) {
        int t=v.hand[1][i];
        if (t!=run[0] && t!=run[1] && t!=run[2] && t/4!=f && t/4!=other) return true;
    }
    return false;
}

inline void play(const Board& v, After& o) {
    if (v.tile<0 || v.tile>=136 || v.size[0]%3!=2) return;
    for (int s=0; s<4; ++s) if (v.size[s]<1 || v.size[s]>(s ? 13 : 14)) return;
    int f=v.tile/4, n=0, h[34]={};
    o.drawn=v.drawn && v.hand[0][v.size[0]-1]==v.tile;
    for (int i=0; i<v.size[0]; ++i) {
        int t=v.hand[0][i];
        if (t==v.tile) continue;
        if (n>=13 || t<0 || t>=136) return;
        int j=n++;
        for (; j>0 && o.hand[j-1]>t; --j) o.hand[j]=o.hand[j-1];
        o.hand[j]=t;
        ++h[t/4];
    }
    if (n+1!=v.size[0]) return;
    Bits wait=bits(v.waits[0]);
    if (!o.drawn) {
        wait=0;
        for (int t=0; t<34; ++t) if (h[t]<4) {
            ++h[t];
            if (complete(h,n+1)) wait|=one<<t;
            --h[t];
        }
    }
    o.waits[0]=wait&131071;
    o.waits[1]=wait>>17;
    o.furiten=(wait&(bits(v.river)|(one<<f)))!=0;
    for (int s=1; s<4; ++s) {
        if (!(v.blocked&(1<<s)) && (bits(v.waits[s])&(one<<f))) o.ron |= 1<<s;
        if (!v.live || (v.reached&(1<<s))) continue;
        int owned=0, count=0;
        for (int i=0; i<v.size[s]; ++i) {
            int t=v.hand[s][i];
            if (t/4==f) { owned|=1<<(t%4); ++count; }
        }
        if (count<2) continue;
        for (int omit=0; omit<4; ++omit) {
            if (omit==v.tile%4 || (count==2 && (owned&(1<<omit)))) continue;
            Claim& c=o.claims[o.count++];
            c.kind=6; c.seat=s;
            int j=0;
            for (int i=0; i<4; ++i) if (i!=omit) {
                if (i==v.tile%4) c.called=j;
                c.tiles[j++]=4*f+i;
            }
        }
        if (count==3 && v.kans<4) {
            Claim& c=o.claims[o.count++];
            c.kind=7; c.seat=s; c.called=v.tile%4;
            for (int i=0; i<4; ++i) c.tiles[i]=4*f+i;
        }
    }
    if (v.live && !(v.reached&2) && f<27) {
        for (int called=2; called>=0; --called) {
            if (f%9<called || f%9-called>6) continue;
            int first=f-called;
            int a=called==0 ? 1 : 0, b=called==2 ? 1 : 2;
            int run[3]={};
            run[called]=v.tile;
            for (int i=0; i<v.size[1]; ++i) {
                if (v.hand[1][i]/4!=first+a) continue;
                run[a]=v.hand[1][i];
                for (int j=0; j<v.size[1]; ++j) {
                    if (v.hand[1][j]/4!=first+b) continue;
                    run[b]=v.hand[1][j];
                    if (!allowed(v,run,f,called)) continue;
                    if (o.count>=52) return; // fail closed even on a corrupt table
                    Claim& c=o.claims[o.count++];
                    c.kind=5; c.seat=1; c.called=called;
                    for (int k=0; k<3; ++k) c.tiles[k]=run[k];
                }
            }
        }
    }
    o.valid=1;
}
} // namespace wu_turn
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_turns(const wu_turn::Board* before, wu_turn::After* after,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) wu_turn::play(before[i],after[i]);
}
#else
extern "C" void wu_turns(const wu_turn::Board* before, wu_turn::After* after,int n) {
    for (int i=0; i<n; ++i) wu_turn::play(before[i],after[i]);
}
#endif
