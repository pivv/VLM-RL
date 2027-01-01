// Next own draw, one legal discard, then any still available winning tile.
// The two methods may have different best cuts. No hidden ura or new riichi.
namespace draw_prices {
using namespace wt;
struct Bonus {
    int dora[34], held, free_red, only_red;
};
struct Price {
    int16_t amount[2]; // Gross ron / total tsumo, in hundreds of points
};
inline bool red(int mask, int face) {
    return face < 27 && face % 9 == 4 && (mask & (1 << (face / 9)));
}

inline void quote(const Hand& h, const Bonus& bonus, const int* hand, Bits waits,
                  Bits river, int draw, int held, const Bits* current, Price& out,
                  bool drew_red = false) {
    for (int w = 0; w < 34; ++w) {
        if (!(waits & (one << w)) || h.seen[w] + (draw == w) >= 4) continue;
        Bits scores[2] = {};
        if (current) {
            const Bits* pair = current + w * future_cols + 103;
            scores[0] = pair[0];
            scores[1] = pair[1];
        } else {
            preview(h, hand, w, scores);
        }
        // A possible red draw cannot also be the red winning tile.
        int extra = held + bonus.dora[w] + ((!drew_red || w != draw) && red(bonus.free_red, w));
        for (int mode = 0; mode < 2; ++mode) {
            if (!mode && (river & waits)) continue;
            Bits x = scores[mode];
            int han = x >> 58, fu = int((x >> 52) & 63) * 5;
            if (!han) continue; // Dora alone is not a yaku.
            int value = wu::gross(han >= 32 ? (han - 32) * 13 : min(han + extra, 13),
                                  fu, h.seat == 0, mode);
            if (value > out.amount[mode]) out.amount[mode] = value;
        }
    }
}

inline Price change(const Hand& h, const Bonus& bonus, Bits status, Bits river,
                    const Bits* future, int draw, Price now, bool aka) {
    const int s = cost(status) - 1;
    const bool useful = (status >> draw) & 1;
    if (s > 1 || h.seen[draw] >= 4 || (s && !useful)) return {};
    const Bits* next = future + draw * future_cols;
    // A direct win already has its own detailed quote. Do not pass a tsumo.
    if (!s && useful && (next[104] >> 58)) return {};
    int hand[34];
    for (int f = 0; f < 34; ++f) hand[f] = h.h[f];
    ++hand[draw];
    Price best = now; // Tsumogiri preserves the prior hand on a non-winning draw.
    if (useful && !s) {
        best = {};
        quote(h, bonus, h.h, status & wt::all, river | (one << draw), draw,
              bonus.held + (aka && h.h[draw]), future, best, aka);
    } else if (!s && aka && h.h[draw]) {
        // Same face, swap a held plain five for the newly drawn red five.
        quote(h, bonus, h.h, status & wt::all, river | (one << draw), draw,
              bonus.held + 1, future, best, aka);
    }
    for (int c = 0; c < 34; ++c) {
        if (!next[c]) continue;
        int held = bonus.held + bonus.dora[draw] + aka
                   - bonus.dora[c] - red(bonus.only_red, c);
        --hand[c];
        quote(h, bonus, hand, next[c], river | (one << c), draw, held, nullptr, best, aka);
        ++hand[c];
    }
    return best;
}


struct Estimate {
    Price peak, sum, gain;
};

inline Estimate estimate(const Hand& h,const Bonus& b,Bits status,Bits river,
                         const Bits* future,int d,Price now) {
    Estimate out = {};
    int left = 4 - h.seen[d];
    int aka = left > 0 && red(b.free_red, d);
    for (int r=0;r<=aka;++r) {
        int copies = r ? 1 : left - aka;
        if (copies <= 0) continue;
        Price p = change(h,b,status,river,future,d,now,r);
        for(int j=0;j<2;++j) {
            int value=p.amount[j];
            if(value>out.peak.amount[j]) out.peak.amount[j]=value;
            out.sum.amount[j]+=copies*value;
            if(value>now.amount[j]) out.gain.amount[j]+=copies;
        }
    }
    return out;
}

// Store sums of physical scores, in hundreds, and the exact count above
// today's ceiling. A sum over 4 x 480 can only be a multiple yakuman
// (identical with/without red, each worth a multiple of 160).
inline int pack(int sum,int gain) {
    return (sum>1920 ? 1920+sum/160 : sum) | (gain<<11);
}

inline void calculate(const Hand& h,const Bonus& b,Bits status,Bits river,
                      const Bits* future,int16_t (*out)[2],int lane,int stride) {
    if(h.cut>=0) river|=one<<h.cut;
    Price now={};
    if(!lane && cost(status)==1)
        quote(h,b,h.h,status & wt::all,river,-1,b.held,future,now);
#ifdef __CUDACC_RTC__
    for(int j=0;j<2;++j)
        now.amount[j]=__shfl_sync(0xffffffff,int(now.amount[j]),0);
#endif
    for(int d=lane;d<34;d+=stride) {
        Estimate e=estimate(h,b,status,river,future,d,now);
        for(int j=0;j<2;++j) out[d][j]=pack(e.sum.amount[j],e.gain.amount[j]);
    }
}

inline int red_bit(int tile,const wu::View& v) {
    return wu::red(tile,v) ? 1<<(tile/36) : 0;
}

// The original lane holds the complete physical hand even for a projected
// chi/pon. Structural jobs have already removed the offered meld and cut.
inline void forecast(const wu::View& v,const wu::Event* moves,const Hand& h,
                     Bits status,Bits river,const Bits* future,Tokens& t,int lane,int stride) {
    if(cost(status)>2 || !v.size || v.remaining<5 || v.reached[0]) return;
    Bonus b={};
    int free=(v.game&2)?0:7,available=0,total=v.bonus[0];
    for(int j=0;j<v.ndora;++j) {
        ++b.dora[wu::dora(v.indicators[j])];
        free&=~red_bit(v.indicators[j],v);
    }
    int fives[3]={};
    for(int j=0;j<v.size;++j) {
        int tile=v.hand[j],f=tile/4;
        total+=b.dora[f]+wu::red(tile,v);
        available|=red_bit(tile,v);
        if(f<27 && f%9==4) ++fives[f/9];
    }
    free&=~available;
    if(free) for(int j=0;j<v.moves;++j)
        for(int k=0;k<moves[j].size;++k) free&=~red_bit(moves[j].tiles[k],v);
    b.free_red=free;
    int cut=0,meld=0;
    if(h.cut>=0) {
        total-=b.dora[h.cut];
        if(red(available,h.cut)) cut=1<<(h.cut/9);
    }
    if(v.size-h.size==3 && h.cut>=0 && v.moves) {
        // Two hand tiles moved into a chi/pon, one was discarded.
        int tile=moves[v.moves-1].tiles[0];
        total+=b.dora[tile/4]+wu::red(tile,v);
        for(int j=0;j<3;++j) {
            int f=9*j+4;
            if(red(available,f) && fives[j]>h.h[f]+(f==h.cut)) {
                meld=1<<j;
                if(!lane) t.red_meld=4*f;
            }
        }
    }
    for(int k=0;k<4;++k) {
        if(((k&1) && !cut) || ((k&2) && !meld)) continue;
        int live=available & ~((k&1?cut:0) | (k&2?meld:0));
        b.held=total-(k&1);
        b.only_red=0;
        for(int j=0;j<3;++j) if(h.h[9*j+4]==1) b.only_red|=live&(1<<j);
        calculate(h,b,status,river,future,t.draw_price[k],lane,stride);
    }
}
} // namespace draw_prices

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_draw_forecast(
#else
extern "C" void wu_draw_forecast(
#endif
    const wu::View* views,const wu::Event* moves,const Hand* hands,const Bits* result,
    const Bits* history,const Bits* draws,Tokens* tokens,int width,int history_width,int n
#ifdef __CUDACC_RTC__
    ,const int* live
#endif
) {
#ifdef __CUDACC_RTC__
    if(live) {n=live[1];width=live[5];history_width=5+width;}
    int lane=threadIdx.x,stride=blockDim.x,i=blockIdx.x;
    if(i<n) {
#else
    int lane=0,stride=1;
    for(int i=0;i<n;++i) {
#endif
        const auto& h=hands[i];
        draw_prices::forecast(views[h.lane],moves+h.lane*width,h,result[i*cols+1],
            history[h.lane*history_width],draws+i*34*future_cols,tokens[i],lane,stride);
    }
}

#ifndef __CUDACC_RTC__
// Reference encoder for standalone imported views, with the exact physical
// meld/cut already selected. Only this slow path rebuilds structural masks.
extern "C" void wu_draw_single(const Hand* h,const draw_prices::Bonus* b,Bits status,
                              Bits river,int16_t* plan) {
    Bits draws[34*future_cols]={};
    for(int d=0;d<34;++d) wt::future(*h,status,d,draws+d*future_cols);
    Tokens t={};
    draw_prices::calculate(*h,*b,status,river,draws,t.draw_price[0],0,1);
    wu::View v={};
    wu::add_prices(v,nullptr,t,-1,plan);
}
#endif
