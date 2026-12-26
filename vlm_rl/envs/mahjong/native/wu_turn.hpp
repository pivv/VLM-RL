// Private rule state. Never share these buffers with the observer, actor or critic.
// Results are conditional on the response queue reaching the specified event.
// A ron/claim may supersede the prospective draw. Never consume the wall early.
namespace wu_turn {
using wt::Bits;
using wt::one;
struct Winner {
    int seat, source, liable, split, han, yakuman, fu, count, tiles[18];
};
struct Payment {
    int delta[4], basic, limit, ura;
};
struct Board {
    int tile, drawn, live, kans, reached, blocked, river[2], waits[4][2];
    int size[4], hand[4][14]; // seat 0 acts, then clockwise
    int kind, called, tiles[4];       // 1 discard, 2 pass, 5..9 meld
    int next, offset, wall[3];       // next seat, number of pending dora, wall prefix
    int closed, first, points, npon, pon[4];
    int seat, dealer, honba, sticks, wins, nura, ura[5], nagashi;
    Winner winners[3];
    int permanent, temporary, declaring, first_cut, river_first[3], quads[4];
    int wall_slot, cursor;
};
struct Claim {
    int kind, seat, called, tiles[4];
};
struct After {
    int valid, drawn, furiten, ron, waits[2], hand[13], count;
    Claim claims[52]; // <=3*4 pon/kan and <=3*4*4 chi (actually <=32 chi in 13 tiles)
    int nheld, held[14], forbidden[2], tile, reach, nine, tsumo, ankan[2], added;
    int ready[14];
    int nagashi, transfer[4];
    Payment winners[3];
    int events[10], permanent, temporary, clear_safe;
};
static_assert(sizeof(Board)==198*sizeof(int));
static_assert(sizeof(After)==461*sizeof(int));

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

inline void discard(const Board& v, After& o) {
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

inline Bits waiting(int* h, int n, bool first) {
    Bits found=0;
    for (int f=0; f<34; ++f) if (h[f]<4) {
        ++h[f];
        bool ok=complete(h, n+1);
        --h[f];
        if (ok) {
            found|=one<<f;
            if (first) break;
        }
    }
    return found;
}

// Integer point arithmetic, rounding each payer up to hundreds independently.
// Pao can apply to the full hand or just the liable yakuman. Sticks and
// honba are awarded once, to the first accepting winner in response order.
inline void pay(const Board& b, const Winner& w, int base, int liable, bool first, Payment& p) {
    bool ron=w.source!=w.seat;
    bool split=ron && liable>=0 && w.source!=liable;
    bool dealer=b.dealer==w.seat;
    for(int s=0;s<4;++s) {
        if(s==w.seat) continue;
        int amount=0;
        if (ron || liable>=0) {
            if(s!=w.source && s!=liable) continue;
            amount=(base*((dealer?6:4)/(split?2:1))+99)/100;
            if(first && s==(liable>=0?liable:w.source)) amount+=3*b.honba;
        } else {
            amount=(base*((dealer || b.dealer==s)?2:1)+99)/100;
            if(first) amount+=b.honba;
        }
        p.delta[s]-=amount;
        p.delta[w.seat]+=amount;
    }
    if(first) p.delta[w.seat]+=10*b.sticks;
}

inline void settle(const Board& b, After& o) {
    if(b.wins<1 || b.wins>3 || b.nura>5) return;
    for(int j=0;j<b.wins;++j) {
        const auto& w=b.winners[j];
        auto& p=o.winners[j];
        if (w.seat<0 || w.seat>=4 || w.count>18 || w.han<1) return;
        for(int d=0;d<b.nura;++d) {
            int f=wu::dora(b.ura[d]);
            for(int k=0;k<w.count;++k) p.ura+=w.tiles[k]/4==f;
        }
        int h=w.han+p.ura;
        if(w.yakuman || h>=13) { p.basic=8000*(w.yakuman?h/13:1); p.limit=5; }
        else if(h>=11) { p.basic=6000; p.limit=4; }
        else if(h>=8) { p.basic=4000; p.limit=3; }
        else if(h>=6) { p.basic=3000; p.limit=2; }
        else {
            int raw=h==5?2001:w.fu*(1<<(h+2));
            p.limit=raw>2000;
            p.basic=p.limit?2000:raw;
        }
        if(w.liable>=0 && w.split>=0 && w.split<p.basic) {
            pay(b,w,p.basic-w.split,-1,false,p);
            pay(b,w,w.split,w.liable,j==0,p);
        } else pay(b,w,p.basic,w.liable,j==0,p);
    }
    o.valid=1;
}

inline void exhaustive(const Board& b, After& o) {
    // Relative ready masks come from the post-discard hand. Settlement uses
    // absolute seats. A last-discard ron still supersedes this provisional draw.
    int ready=0,n=0;
    for(int i=0;i<4;++i) if (i?bits(b.waits[i]):bits(o.waits)) {
        ready|=1<<((b.seat+i)%4);
        ++n;
    }
    o.nagashi=b.nagashi;
    if(!((wt::orphans>>(b.tile/4))&1)) o.nagashi&=~(1<<b.seat);
    if(o.nagashi) {
        for(int i=0;i<4;++i) if((o.nagashi>>i)&1)
            for(int s=0;s<4;++s) if(i!=s) {
                int cost=(i==b.dealer || s==b.dealer)?40:20;
                o.transfer[s]-=cost;
                o.transfer[i]+=cost;
            }
    } else if(n && n<4)
        for(int s=0;s<4;++s) o.transfer[s]=(ready>>s)&1 ? 30/n : -30/(4-n);
}

// A queue consists of ron checks in seat order (1..3), riichi deposit,
// abortive draws, settlement, call groups and finally a conditional draw.
// Eligibility for ron uses the flags BEFORE updating furiten for this cut.
inline void discard_events(const Board& v, After& o) {
    const int f=v.tile/4;
    int n=0;
    o.permanent=v.permanent & ~1;
    o.temporary=v.temporary & ~1;
    if (o.drawn ? ((v.permanent&1) || (bits(v.waits[0]) & (one<<f))) : o.furiten)
        o.permanent|=1;
    o.clear_safe=!o.drawn && (!(v.reached&1) || v.declaring);
    for(int j=1;j<4;++j) {
        if(o.ron&(1<<j)) o.events[n++]=j;
        if(bits(v.waits[j]) & (one<<f)) {
            if(v.reached&(1<<j)) o.permanent |= 1<<j;
            else o.temporary |= 1<<j;
        }
    }
    if(v.declaring) {
        o.events[n++]=4;
        if((v.reached|1)==15) o.events[n++]=5;
    }
    if(v.first_cut && (v.seat+1)%4==v.dealer && f>=27 && f<=30 &&
       v.river_first[0]==f && v.river_first[1]==f && v.river_first[2]==f)
        o.events[n++]=6;
    if(v.kans==4 && v.quads[0]!=4 && v.quads[1]!=4 && v.quads[2]!=4 && v.quads[3]!=4)
        o.events[n++]=7;
    if(!v.live) o.events[n++]=8;
    if(o.count) o.events[n++]=9;
    o.events[n]=10;
}

inline void advance(const Board& v, After& o) {
    if (v.kind==10) { settle(v,o); return; }
    if (v.kind==1) {
        discard(v,o);
        if (o.valid) discard_events(v,o);
        if (o.valid && !v.live) exhaustive(v,o);
        if (!o.valid || o.count || !v.live) return;
    } else if (v.kind==2) o.valid=1;
    int h[34]={};
    Bits w=0;
    if (v.kind>=5) {
        int size=v.kind<=6 ? 3 : 4;
        if (v.kind>9 || v.called>=size || v.called < -1) return;
        for (int j=0; j<v.size[0]; ++j) {
            int tile=v.hand[0][j];
            bool used=false;
            for (int k=v.kind==9 ? 3 : 0; k<size; ++k)
                used|=k!=v.called && tile==v.tiles[k];
            if (!used) {
                if (tile<0 || tile>=136 || o.nheld>=13) return;
                o.held[o.nheld++]=tile;
                ++h[tile/4];
            }
        }
        int used=v.kind==9 ? 1 : size-(v.called>=0);
        if (o.nheld!=v.size[0]-used) return;
        if (v.kind<=6) {
            if (v.called<0) return;
            int f=v.tiles[v.called]/4;
            o.forbidden[0]=f+1;
            if (v.kind==5 && v.called==0 && f%9<=5) o.forbidden[1]=f+4;
            if (v.kind==5 && v.called==2 && f%9>=3) o.forbidden[1]=f-2;
            o.valid=1;
            return;
        }
        w=v.reached&1 ? bits(v.waits[0]) : waiting(h,o.nheld,false);
        o.waits[0]=w&131071; o.waits[1]=w>>17;
        o.furiten=(w&bits(v.river))!=0;
        o.valid=1;
    } else if (v.next>=0) {
        if (v.next>=4 || v.size[v.next]>14) { o.valid=0; return; }
        w=bits(v.waits[v.next]);
        for (int j=0; j<v.size[v.next]; ++j) {
            int tile=v.hand[v.next][j];
            if (tile<0 || tile>=136) { o.valid=0; return; }
            o.held[o.nheld++]=tile;
            ++h[tile/4];
        }
    }
    if (v.next<0 || v.offset<0) return;
    if (o.nheld>=14 || v.offset>2) { o.valid=0; return; }
    int tile=v.wall[v.offset];
    if (tile<0 || tile>=136) { o.valid=0; return; }
    o.tile=tile+1;
    o.held[o.nheld++]=tile;
    ++h[tile/4];
    o.tsumo=(w>>(tile/4))&1;
    bool reached=(v.reached>>v.next)&1;
    int live=v.live-1;
    o.reach=live>=4 && !reached && v.closed && v.points>=10;
    int orphans=0;
    for (int f=0; f<34; ++f) orphans+=((wt::orphans>>f)&1) && h[f];
    o.nine=v.first && orphans>=9;
    if (live<=0 || v.kans+(v.kind>=7)>=4) return;
    Bits concealed=0;
    for (int f=0; f<34; ++f) if (h[f]==4) {
        if (reached) {
            if (tile/4!=f) continue;
            h[f]-=4;
            bool allowed=true;
            for (int t=0;t<34;++t) if ((w>>t)&1) {
                ++h[t]; allowed &= complete(h,o.nheld-4); --h[t];
            }
            h[f]+=4;
            if (!allowed) continue;
        }
        concealed|=one<<f;
    }
    o.ankan[0]=concealed&131071; o.ankan[1]=concealed>>17;
    if (!reached) for (int i=0; i<v.npon; ++i)
        for (int j=0; j<o.nheld; ++j) if (o.held[j]/4==v.pon[i]) {
            o.added |= (j+1)<<(4*i);
            break;
        }
}

// Preserve physical order, including the drawn red five. One warp per table
// lets all 14 potential riichi cuts check the post-cut waits concurrently.
inline void ready_cut(After& o, int j) {
    if (!o.reach || j>=o.nheld) return;
    int h[34]={};
    for (int i=0; i<o.nheld; ++i) if (i!=j) ++h[o.held[i]/4];
    o.ready[j]=waiting(h,o.nheld-1,true)!=0;
}
// The two arms of a PRISM trial address one immutable wall. Their cursors
// are independent. A pending ron can cancel the draw, so a read is speculative.
inline void read_wall(Board& v, const int* walls) {
    const int* src = walls+v.wall_slot*136+v.cursor;
    if(v.kind==10) {
        for (int j=0;j<v.nura;++j) v.ura[j]=src[j];
    } else if(v.next>=0) {
        for (int j=0;j<=v.offset;++j) v.wall[j]=src[j];
    }
}
} // namespace wu_turn
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_turns(wu_turn::Board* before, wu_turn::After* after,const int* walls,int n) {
    int i=blockIdx.x;
    if (i>=n) return;
    if (!threadIdx.x) {
        wu_turn::read_wall(before[i],walls);
        wu_turn::advance(before[i],after[i]);
    }
    __syncwarp();
    wu_turn::ready_cut(after[i],threadIdx.x);
}
#else
extern "C" void wu_turns(wu_turn::Board* before, wu_turn::After* after,const int* walls,int n) {
    for (int i=0; i<n; ++i) {
        wu_turn::read_wall(before[i],walls);
        wu_turn::advance(before[i],after[i]);
        for(int j=0;j<14;++j) wu_turn::ready_cut(after[i],j);
    }
}
#endif
