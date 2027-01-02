// The observation path reads only the acting hand, legal choices and public
// table state. Hidden hands, queues, the wall and labels never enter View.
namespace wu_resident {
using namespace wu_table;
struct Spec {
    int slot,wall,post,before,begin,end,n,jobs[14];
};
struct Form {int lane,action,cut;};
static_assert(sizeof(Spec)==21*4 && sizeof(Form)==3*4);
inline int size(int kind) {return kind<Chi ? 1 : kind<=Pon ? 3 : 4;}
inline bool consumed(Option a,int tile) {
    if(a.kind()<Chi || a.kind()>Added) return false;
    for(int j=0;j<size(a.kind());++j) if(a.tile(j)==tile) return true;
    return false;
}
inline void mark(Bits* ids,int tile,int* visible) {
    Bits bit=one<<(tile%64);
    if(!(ids[tile/64]&bit)) ++visible[tile/4];
    ids[tile/64]|=bit;
}
inline void project(const Table& t,const Spec& q,wu::View& v,wu::Event* events,
                    Bits* history,int* visible) {
    const Output& o=t.o;
    int s=o.turn;
    const Player& me=o.p[s];
    bool call=q.post>0;
    Option a=call ? o.choices[q.post] : Option{};
    v.seat=s;v.dealer=o.dealer;v.round=o.round;v.honba=o.honba;
    v.sticks=o.sticks;v.remaining=o.live;v.game=o.game;
    v.furiten=(me.flags&Locked) && o.kind!=Ron;
    v.temp=(me.flags&Temp) && o.kind!=Ron;
    v.drawn=(me.flags&Drawn) && !call;
    v.ndora=o.ndora;v.moves=t.length+call;v.before=q.before;
    v.double_yakuman=o.soul;v.begin=q.begin;v.end=q.end;
    Bits ids[3]={};
    for(int j=0;j<o.ndora;++j) {
        v.indicators[j]=o.dora[j];
        mark(ids,o.dora[j],visible);
    }
    for(int j=0;j<me.size;++j) {
        int tile=me.hand[j];
        mark(ids,tile,visible);
        if(!consumed(a,tile)) v.hand[v.size++]=tile;
    }
    for(int i=0;i<4;++i) {
        int seat=(s+i)%4;
        const auto& p=o.p[seat];
        v.scores[i]=o.score[seat];v.reached[i]=bool(p.flags&Reached);
        v.twice[i]=v.reached[i] && (p.flags&Twice);
        v.ippatsu[i]=v.reached[i] && (p.flags&OneShot) && !call;
        v.alive[i]=1;v.declaration[i]=-1;
        if(history && i && v.reached[i]) history[4]|=one<<(i-1);
        for(int j=0;j<p.n+(!i && call);++j) {
            Option m=j<p.n ? p.sets[j] : a;
            int f=m.tile()/4;
            if(m.kind()!=Chi && f>=27) {
                v.pungs[i]|=1<<(f-27);
                v.yakuhai[i]+=(f==27+(seat-o.dealer+4)%4)+(f==27+o.round/4)+(f>=31);
            }
            for(int k=0;k<size(m.kind());++k) {
                int tile=m.tile(k);
                v.bonus[i]+=!(o.game&2) && (tile==16 || tile==52 || tile==88);
                for(int d=0;d<o.ndora;++d) v.bonus[i]+=wu::dora(o.dora[d])==tile/4;
            }
        }
    }
    Bits frozen[4]={};
    for(int j=0;j<v.moves;++j) {
        Option m=j<t.length ? t.history[j] : a;
        auto& e=events[j];
        e.seat=j<t.length ? (m.code>>12)&3 : s;
        e.drawn=(m.code>>14)&1;m.code&=4095;
        int k=m.kind(),i=(e.seat+4-s)%4;
        e.kind=k<=Reach ? k+2 : k;e.size=size(k);
        e.called=k<=Reach ? -1 : m.called();e.source=k<=Reach ? -1 : m.source();
        for(int b=0;b<e.size;++b) {
            e.tiles[b]=m.tile(b);
            mark(ids,e.tiles[b],visible);
        }
        int code=512|i;
        if(k<=Reach) {
            int face=m.tile()/4;Bits mask=one<<face;
            if(history) history[i]|=mask;
            if(v.declaration[i]<0) frozen[i]|=mask;
            else v.since[i]+=v.reached[i];
            if(k==Reach) v.declaration[i]=face;
            if(!(mask&wt::orphans)) v.alive[i]=0;
            code|=((face+1)<<2) | (k==Reach ? 256 : 0);
        } else if(k<=Open) v.alive[(e.source+4-s)%4]=0;
        if(history) history[5+j]=code;
    }
    for(int i=0;i<4;++i) store(v.river[i],frozen[i]);
    v.actions=q.n;
    if(q.post<0) {
        for(int j=0;j<q.n;++j) v.cuts[j]=o.choices[j].tile();
    } else if(q.n) {
        int n=0;
        for(int j=0;j<v.size;++j) {
            int f=v.hand[j]/4;
            if(call) {
                int c=a.called(),base=a.tile(c)/4;
                if(f==base || (a.kind()==Chi && f/9==base/9 &&
                 ((!c && f==base+3) || (c==2 && f==base-3)))) continue;
            }
            v.cuts[n++]=v.hand[j];
        }
    }
    for(int j=0;j<q.n;++j) v.jobs[j]=q.jobs[j];
}
inline void structural(const Table& t,const Form& job,const int* visible,wt::Hand& h) {
    const Output& o=t.o;
    const auto& p=o.p[o.turn];
    Option a=o.choices[job.action];
    bool meld=a.kind()>=Chi && a.kind()<=Added;
    h.seat=(o.turn+4-o.dealer)%4;h.round=o.round/4;h.simple=1;
    h.double_yakuman=o.soul;h.lane=job.lane;h.cut=job.cut;
    for(int i=0;i<34;++i) h.seen[i]=visible[i];
    for(int i=0;i<p.size;++i) if(!consumed(a,p.hand[i])) {
        ++h.h[p.hand[i]/4];++h.size;
    }
    if(h.cut>=0) {--h.h[h.cut];--h.size;}
    for(int j=0;j<p.n+meld;++j) {
        Option m=j<p.n?p.sets[j]:a;
        int k=m.kind(),face=m.tile()/4;
        if(k==Pon && a.kind()==Added && face==a.tile()/4) continue;
        for(int i=0;i<size(k);++i) {
            int f=m.tile(i)/4;
            if(f<face) face=f;
            ++h.fixed[f];
        }
        if(k==Chi) h.chi=1;
        if(k!=Closed && (o.game&4)) h.simple=0;
        int packed=(k==Chi?78:k==Pon?75:k==Open?77:37+face) | (face<<7) | ((k!=Closed)<<13);
        int z=h.nm++;
        for(;z && packed<h.meld[z-1];--z) h.meld[z]=h.meld[z-1];
        h.meld[z]=packed;
    }
    for(int j=h.nm;j<4;++j) h.meld[j]=65535;
}
} // namespace wu_resident

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_public(
#else
extern "C" void wu_public(
#endif
    const wu_table::Table* states,const wu_resident::Spec* specs,wu::View* views,
    wu::Event* events,wt::Bits* history,int* visible,int stride,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
#else
    for(int i=0;i<count;++i) {
#endif
    const auto& q=specs[i];
    wu_resident::project(states[q.slot],q,views[i],events+i*stride,
                         q.post<0 ? history+i*(stride+5) : nullptr,visible+34*i);
#ifndef __CUDACC_RTC__
    }
#endif
}
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_forms(
#else
extern "C" void wu_forms(
#endif
    const wu_table::Table* states,const wu_resident::Spec* specs,
    const wu_resident::Form* jobs,const int* visible,wt::Hand* hands,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
#else
    for(int i=0;i<count;++i) {
#endif
    int lane=jobs[i].lane;
    wu_resident::structural(states[specs[lane].slot],jobs[i],visible+34*lane,hands[i]);
#ifndef __CUDACC_RTC__
    }
#endif
}

// Private targets are a separate output, never part of policy observations.
// Positions 97..100 and the last 42 columns are filled by later actual events.
namespace wu_resident {
constexpr int target_width=205;
struct Labels {
    int16_t players[4][target_width];
    int16_t opened[53][2];
};
static_assert(sizeof(Labels)==926*2);
inline int place(const Output& o,int seat,const int* delta) {
    int initial=(o.dealer+16-o.round)%4,rank=0;
    for(int j=0;j<4;++j) {
        int diff=o.score[j]-o.score[seat]+(delta?delta[j]-delta[seat]:0);
        rank+=diff>0 || (!diff && (j+4-initial)%4<(seat+4-initial)%4);
    }
    return rank;
}
// Private sampling metadata, never packed into an observation or training target.
struct RonFamilies { int16_t masks[3][14]; };
// Shape families include their scored yakuman forms without adding han.
constexpr Bits pure_flush=(one<<35)|(Bits(3)<<45);
constexpr Bits terminals=(one<<31)|(one<<44);
inline int families(Bits m) {
    // tanyao, yakuhai, pairs/triplets, mixed terminals, straights/three suits,
    // flush, yakuman. More than one family can apply to the same candidate.
    Bits groups[]={one<<8,Bits(2047)<<10,(one<<22)|(one<<28)|(one<<29),
                   (one<<23)|(one<<33)|terminals,Bits(7)<<24,
                   (one<<34)|pure_flush,Bits(32767)<<37};
    int mask=0;
    for(int k=0;k<7;++k) if(m&groups[k]) mask|=1<<k;
    return mask;
}
inline void targets(const Output& o,const wt::Safety& safety,Labels& out,RonFamilies& yaku) {
    int s=o.turn;
    const auto& me=o.p[s];
    for(int j=0;j<4;++j) {
        int who=(s+j+1)%4;
        const auto& p=o.p[who];
        auto* row=out.players[j];
        for(int f=0;f<34;++f) row[101+f]=safety.immediate[(j+1)%4][f];
        if(j==3 && !(me.flags&Drawn)) continue;
        int counts[34]={};
        for(int k=0;k<p.size-(j==3);++k) ++counts[p.hand[k]/4];
        Bits waits=j==3 ? wu_turn::waiting(counts,p.size-1,false) : bits(p.wait);
        row[0]=waits!=0;
        for(int f=0;f<34;++f) {
            row[63+f]=counts[f];
            if(waits) row[1+f]=(waits>>f)&1;
        }
        if(j==3 || !waits) continue;
        Bits seen=0;
        for(int k=0;k<o.n;++k) {
            Option a=o.choices[k];
            if(a.kind()!=Cut) continue;
            int tile=a.tile(),f=tile/4;
            Bits key=one<<(!(o.game&2) && (tile==16 || tile==52 || tile==88) ? 34+f : f);
            if(seen&key) continue;
            seen|=key;
            int pos=0;
            while(pos<me.size && me.hand[pos]!=tile) ++pos;
            if(pos==me.size) continue;
            row[35+pos]=0;
            if((p.flags&(Temp|Locked)) || !(waits&(one<<f))) continue;
            Output shadow=o;
            shadow.tile=tile;shadow.accepted=0;
            if(!quote_win(shadow,who,s,0,0)) continue;
            auto* d=shadow.wins[0].delta;
            row[35+pos]=1;row[49+pos]=-d[s];
            yaku.masks[j][pos]=families(shadow.wins[0].mask());
            int prev=place(o,s,nullptr),now=place(o,s,d);
            row[135+2*pos]=place(o,who,nullptr)>prev && place(o,who,d)<now;
            row[136+2*pos]=now>prev;
        }
    }
}
// Use the already evaluated 34 draws at each legal follow-up discard.
// Exhausted waits still count as tenpai but carry no yaku target.
inline void opened(const Output& o,int start,int stop,const Form* forms,
                   const wt::Hand* hands,const Bits* results,const Bits* draws,Labels& out) {
    bool cut=o.kind==Cut;
    if(cut ? o.p[o.turn].closed() : (o.kind<Chi || o.kind>Open)) return;
    for(int k=0;k<o.n;++k) {
        Option a=o.choices[k];
        if(a.kind()==Pass) continue;
        auto* dst=out.opened[k];
        dst[0]=0;
        for(int j=start;j<stop;++j) {
            if(cut) {
                if(forms[j].cut!=a.tile()/4) continue;
            } else {
                Option b=o.choices[forms[j].action];
                if(a.kind()!=b.kind() || a.tile()/4!=b.tile()/4) continue;
            }
            Bits status=results[j*wt::cols+1];
            if(wt::cost(status)!=1) continue;
            dst[0]=1;
            for(int f=0;f<34;++f) {
                if(!(status&(one<<f)) || hands[j].seen[f]>=4) continue;
                dst[1]=(draws[(j*34+f)*wt::future_cols+104]>>58)!=0;
                if(dst[1]) break;
            }
            if(dst[1]==1) break;
        }
    }
}
} // namespace wu_resident
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_labels(
#else
extern "C" void wu_labels(
#endif
    const wu_table::Table* states,const wu_resident::Spec* specs,
    const wu_resident::Form* forms,const int* offsets,const wt::Hand* hands,
    const wt::Bits* results,const wt::Bits* draws,const wt::Safety* safety,
    wu_resident::Labels* labels,wu_resident::RonFamilies* yaku,int n
#ifdef __CUDACC_RTC__
    ,const int* live
#endif
    ) {
#ifdef __CUDACC_RTC__
    if(live) n=live[0];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
#else
    for(int i=0;i<n;++i) {
#endif
    auto& out=labels[i];
    const auto& o=states[specs[i].slot].o;
    if(o.kind==wu_table::Cut && o.n>1) wu_resident::targets(o,safety[i],out,yaku[i]);
    wu_resident::opened(o,offsets[i],offsets[i+1],forms,hands,results,draws,out);
#ifndef __CUDACC_RTC__
    }
#endif
}

// Evaluate every legal contrast in parallel across tables. Reservoir sampling
// uses the existing per-match Random streams, independently of policy draws.
namespace wu_resident {
struct Review {
    int kind,mask,critical,belief,contrast,error,safer,push,attack,bad,good,go,fold;
    int nearby[7],rare,alt,width,keep,dead,broken,reason,change[5];
};
static_assert(sizeof(Review)==32*4);
struct Pick {
    int index=-1;
    double a=0,b=0,c=0;
    void consider(int i,double x,double y,double z=0) {
        if(index<0 || x<a || (x==a && (y<b || (y==b && z<c)))) {
            index=i;a=x;b=y;c=z;
        }
    }
};
#ifndef __CUDACC_RTC__
using std::min;
#endif
// WU outcome columns are raw yaku_distance rows, prior to normalization.
// The 34-draw pass already computed changes to ittsu/sanshoku reachability.
// Reuse those counts instead of recomputing distance tables on the host.
struct Route {
    int dist[9],first,last,ron,tsumo;
};
inline int overtake(const Output& o,const Route& a) {
    int s=o.turn,mask=0,order=(s+16-o.dealer+o.round)%4;
    for(int j=1;j<4;++j) {
        int other=(s+j)%4;
        int gap=o.score[other]-o.score[s]+(order>(order+j)%4);
        if(gap<=0) continue;
        int need=gap-10*o.sticks-4*o.honba;
        if(need<0) need=0;
        int divisor=5+(other==o.dealer);
        int total=min(4*((need+divisor-1)/divisor),4*((need+2*divisor-5)/divisor)-1);
        if(s==o.dealer) total=3*((need+3)/4);
        if((a.ron && 2*(a.ron+3*o.honba)>=gap-10*o.sticks) ||
           (a.tsumo && a.tsumo>=total)) mask|=1<<j;
    }
    return mask;
}
inline void routes(const Output& o,const long long* choices,const float* shape,
                   const long long* candidates,const long long* rows,int count,
                   int played,Review& r) {
    int n=o.n;
    bool call=o.kind!=Cut;
    if(played<0 || played>=n || n<2 || n>(call?53:28) || (call && (o.kind<Chi || o.kind>Added))
       || o.choices[played].kind()==Reach) return;
    // Routes are indexed by physical option, including long chi lists.
    // Only discard comparisons below use the narrower 28-bit masks.
    Route paths[53];
    for(int i=0;i<n;++i) {
        for(int g=0;g<9;++g) paths[i].dist[g]=99;
        paths[i].first=paths[i].last=-1;
        paths[i].ron=paths[i].tsumo=0;
    }
    for(int j=0;j<count;++j) {
        const auto* x=rows+232*j;
        int i=int(x[0])-1;
        if(i<0 || i>=n) continue;
        auto& a=paths[i];
        if(a.first<0) a.first=j;
        a.last=j;
        if(x[14]) for(int k=0;k<5;++k) if(x[9+k]) a.dist[k]=min(a.dist[k],int(x[4+k]));
        for(int k=0;k<15;++k) if(x[82+k*2]) {
            int index=5+min(2,k%5);
            a.dist[index]=min(a.dist[index],int(x[81+k*2]));
        }
        if(x[167]>=0) a.dist[8]=min(a.dist[8],int(x[167]));
        if(x[3]==1 || x[3]==2) {
            int yaku=0;
            for(int k=33;k<62;++k) if(k!=47) yaku+=int(x[k]);
            if(yaku>=2) a.dist[7]=0;
            if(x[22]) {
                int& amount=x[3]==1?a.ron:a.tsumo;
                amount=amount>int(x[23])?amount:int(x[23]);
            }
        }
    }
    int slot=choices[played*11+2]-1;
    if(!call && (slot<0 || slot>=14)) return;
    bool near=call;
    for(int i=0;i<14;++i)
        near|=shape[i*6+2]!=0 || (shape[i*6]<=0.34f && shape[i*6+4]>0);
    const auto& me=o.p[o.turn];
    Pick potential[4],other[4],bonus;
    float gap=0;
    int dead=-1,broken=-1,keep=-1;
    int width=-1;
    for(int i=0;i<n;++i) {
        if(!choices[i*11] || (!call && o.choices[i].kind()!=Cut)) continue;
        const auto& a=paths[i];
        if(!call) {
            if(me.size && o.choices[i].tile()==me.hand[me.size-1]) keep=i;
            if(a.first>=0) {
                const auto* x=rows+232*a.first;
                if(x[14] && !x[15] && !a.ron && !a.tsumo && (dead<0 || i==played)) dead=i;
                if(x[14] && x[15]==1 && x[112]>0 &&
                    (i==played || (broken!=played && x[112]>width))) {
                    width=int(x[112]);broken=i;
                }
            }
        }
        if(i==played || (call ? (i && played) : o.choices[i].tile()/4==o.choices[played].tile()/4)) continue;
        int p=call?0:int(choices[i*11+2])-1;
        if(p<0 || p>=14) continue;
        float sh=call?0:shape[p*6],neg=call?0:-shape[p*6+4];
        if(near) for(int k=0;k<7;++k) {
            int before=paths[played].dist[k],after=a.dist[k],v=r.nearby[k];
            if(before==after || min(before,after)>1) continue;
            int sign=after<before?1:-1;
            if(!v || (v<0 && sign>0) ||
               (v*sign>0 && after<paths[v*sign-1].dist[k])) r.nearby[k]=sign*(i+1);
        }
        for(int k=0;k<4;++k) {
            int d=a.dist[8-k],before=paths[played].dist[8-k];
            if(d<=1 && d<before) potential[k].consider(i,d,sh,neg);
            if(before<=1 && d>before) other[k].consider(i,sh,neg);
        }
        if(!call) {
            const auto* c=candidates+57*played;
            if(c[54]+c[55]+c[56]>=3 && c[56]!=candidates[57*i+56]) bonus.consider(i,sh,neg);
            const auto* u=shape+6*slot;
            const auto* v=shape+6*p;
            if(!u[1] && !v[1] && u[4] && v[4] && (u[3]>=0.15f || v[3]>=0.15f)) {
                float diff=v[4]-u[4];
                if(diff>gap || -diff>gap) {
                    gap=diff>0?diff:-diff;
                    r.width=diff>0?i+1:-i-1;
                }
            }
        }
    }
    for(int k=0;k<4;++k) {
        int j=potential[k].index>=0?potential[k].index:other[k].index;
        if(j>=0) {r.rare=k+1;r.alt=j;break;}
    }
    if(!r.rare && bonus.index>=0) {r.rare=5;r.alt=bonus.index;}
    if(call) return;
    if(dead>=0 && broken>=0 && (played==dead || played==broken)) {
        r.dead=dead;r.broken=broken;r.reason=rows[232*paths[dead].first+112]?2:1;
    }
    if(keep<0 || paths[keep].last<0 || (me.flags&Reached) || !(me.flags&Drawn)) return;
    r.keep=keep;
    const auto* base=rows+232*paths[keep].last;
    if(base[15]>2) return;
    for(int i=0;i<n;++i) {
        const auto& a=paths[i];
        if(a.last<0 || !choices[i*11] || o.choices[i].kind()!=Cut ||
           (played!=keep && i!=played) || o.choices[i].tile()/4==o.choices[keep].tile()/4) continue;
        const auto* x=rows+232*a.last;
        if(x[15]!=base[15]) continue;
        if(!base[15]) {
            bool win=a.ron || a.tsumo,legal=paths[keep].ron || paths[keep].tsumo;
            if(win && !legal) r.change[base[112]?1:0]|=1<<i;
            else if(legal && (overtake(o,a)&~overtake(o,paths[keep]))) r.change[2]|=1<<i;
            else if(win && x[112]>base[112]) r.change[3]|=1<<i;
        } else {
            if(x[112]>base[112]) r.change[3]|=1<<i;
            for(int k=2;k<5;++k) if(base[159+k]>=1 && base[159+k]<=2 &&
                base[159+k]==x[159+k] && base[200+k]+base[209+k]!=x[200+k]+x[209+k])
                r.change[4]|=1<<i;
        }
    }
}
inline void review(const Table& t,const long long* choices,const float* shape,
                   const uint8_t* safety,const float* risk,const Labels* labels,
                   int played,Review& r) {
    const auto& o=t.o;
    int n=o.n,s=o.turn;
    r.belief=r.safer=r.attack=r.bad=r.good=r.go=r.fold=-1;
    if(played<0 || played>=n || n<2 || n>28) return;
    int legal=0,threats=0;bool pressure=false;
    for(int i=1;i<4;++i) {
        const auto& p=o.p[(s+i)%4];
        if(p.flags&Reached) threats|=1<<(i-1);
        pressure|=p.n>=2;
        for(int j=0;j<p.n;++j) pressure|=p.sets[j].kind()==Added;
    }
    r.critical=threats || o.kind!=Cut;
    for(int i=0;i<n;++i) {
        if(choices[11*i]) legal|=1<<i;
        if(o.choices[i].kind()==Reach) r.critical=1;
    }
    if(!(legal&(legal-1))) return;
    if(o.kind!=Cut) {r.kind=1;r.mask=played?1:legal&~1;return;}
    int pos[28]={},safe[28]={},face[28]={},ron[14]={};
    bool ready=false;
    if(labels && risk) {
        float hi=-1,lo=100;
        for(int j=0;j<3;++j) ready|=labels->players[j][0]==1;
        if(ready) for(int j=0;j<14;++j) {
            int m=-1;
            for(int h=0;h<3;++h) if(labels->players[h][35+j]>m) m=labels->players[h][35+j];
            ron[j]=m;
            if(m==1 && risk[j]<lo) lo=risk[j];
            if(m==0 && risk[j]>hi) hi=risk[j];
        }
        r.contrast=hi>=0 && lo<100;
        r.error=lo<hi;
    }
    for(int i=0;i<n;++i) if((legal>>i)&1) {
        face[i]=o.choices[i].tile()/4;
        int p=pos[i]=int(choices[i*11+2])-1;
        if(p<0 || p>=14) return;
        for(int j=0;j<3;++j) if(safety[3*p+j]) safe[i]|=1<<j;
    }
    int played_tile=o.choices[played].tile(),u=pos[played];
    int diff=0,paired=0,boundary=0,opposite=0,equal=0;
    bool can_believe=risk && !threats && !(o.p[s].flags&Reached) &&
        t.length>=16 && o.choices[played].kind()==Cut && !safe[played];
    float gap=0;
    Pick safer,attack,go,fold,error;
    for(int i=0;i<n;++i) {
        if(!((legal>>i)&1)) continue;
        if(i!=played && o.choices[i].tile()==played_tile) paired|=1<<i;
        if(o.choices[i].kind()!=Cut) continue;
        int p=pos[i];
        bool protected_tile=(safe[i]&threats)==threats;
        float sh=shape[p*6],neg=-shape[p*6+4];
        if(ready && threats) {
            if(protected_tile) fold.consider(i,sh,neg);
            else if(!shape[p*6+1]) go.consider(i,sh,neg,risk[p]);
        }
        if(r.error && ron[p]==1) for(int j=0;j<n;++j) {
            int q=pos[j];
            if(((legal>>j)&1) && o.choices[j].kind()==Cut && ron[q]==0 &&
                    face[i]!=face[j] && risk[p]<risk[q]) {
                double d=double(sh)-shape[q*6];
                error.consider(32*i+j,d<0?-d:d,double(risk[p])-risk[q]);
            }
        }
        if(i==played) continue;
        if(protected_tile!=((safe[played]&threats)==threats)) {
            opposite|=1<<i;
            if(sh==shape[6*u]) equal|=1<<i;
        }
        if(shape[6*p+2]!=shape[6*u+2]) boundary|=1<<i;
        if(face[i]==face[played]) continue;
        diff|=1<<i;
        if(can_believe && !safe[i] && sh==shape[6*u]) {
            float x=risk[p]-risk[u];if(x<0) x=-x;
            if(x>0 && x>=gap) {gap=x;r.belief=i;}
        }
        if(!ready) continue;
        safer.consider(i,risk[p],sh,neg);
        if(risk[p]>risk[u] && (sh<shape[6*u] || (sh==shape[6*u] && neg<-shape[6*u+4])))
            attack.consider(i,sh,neg,risk[p]);
    }
    if(choices[played*11+1]) {r.kind=2;r.mask=paired;}
    else if(opposite) {r.kind=3;r.mask=equal?equal:opposite;}
    else if(boundary) {r.kind=4;r.mask=boundary;}
    else if(diff) {r.kind=pressure||threats?5:6;r.mask=diff;}
    if(safer.index<0) return;
    r.safer=safer.index;r.attack=attack.index;
    r.push=!shape[6*u+1] && safer.a<risk[u] &&
        (shape[6*u]<safer.b || (shape[6*u]==safer.b && -shape[6*u+4]<safer.c));
    if(error.index>=0) {r.bad=error.index/32;r.good=error.index%32;}
    if(go.index>=0 && fold.index>=0 && fold.a>go.a) {r.go=go.index;r.fold=fold.index;}
}
} // namespace wu_resident

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_prism(
#else
extern "C" void wu_prism(
#endif
    const wu_table::Table* states,const wu_resident::Spec* specs,
    const long long* choices,const float* shape,const uint8_t* safety,
    const float* risk,const wu_resident::Labels* labels,const long long* actions,
    const long long* candidates,const long long* outcomes,
    wu_resident::Review* out,int width,int rows,int flags,int n) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
#else
    for(int i=0;i<n;++i) {
#endif
    if(flags&4) wu_resident::routes(states[specs[i].slot].o,choices+11*width*i,shape+84*i,
        candidates+57*width*i,outcomes+232*rows*i,rows,int(actions[i]),out[i]);
    wu_resident::review(states[specs[i].slot],choices+11*width*i,shape+84*i,
        safety+42*i,flags&1?risk+14*i:nullptr,flags&2?labels+i:nullptr,int(actions[i]),out[i]);
#ifndef __CUDACC_RTC__
    }
#endif
}
