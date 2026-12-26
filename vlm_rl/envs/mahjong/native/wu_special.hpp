// Match-local retrospective reviews. Keep the same independent Python MT
// streams and first-observation order as the reference samplers. A negative
// version is already reserved for a final win. No pointer leaves the device.
namespace wu_special {
using namespace wu_table;
using wu_wall::Wall;
using wu_resident::Review;
enum Type {
    Drop, Loss, Push, Fold, Disagree, Error, Sacrifice,
    Quiet, FlatDama, Declare, Dama, Width,
    Revive, Enable, Overtake, Widen, Yaku, Dead, NoWin,
    Abort, DoubleSource, DoubleWin, FlatEnd, FlatRon,
    Potential, Weak=Potential+5, Sparse=Weak+7, Types=Sparse+7
};
enum Flag { Defense=1, Tactics=2, Rare=4, Changes=8, Split=16, Watch=32 };
struct Root {
    int version,kind,a,b;
    unsigned lo,hi;
    void nonce(Wall& rng) {lo=rng.sample();hi=rng.sample();}
};
struct Threat { int version,played,safer,push,attack,rank; };
struct Declaration { Root root; Bits waits; int start,rank; };
struct State {
    Threat recent[4][3];
    Declaration pending[4];
    Root ron[4],source;
    int ron_rank[4],source_length,source_tile,source_seat;
    int seats[4],nseat,decl[4],ndecl;
    int order[Types],ntypes,seen[Types],hands[Types-Abort];
    int hand, doubles, failed;
};
struct Result {
    Root threat,sacrifice,width,declaration,rare;
    int seen[Types],hands[Types-Abort],doubles,failed;
};
static_assert(sizeof(Root)==24 && sizeof(State)<=4096 && sizeof(Result)<=512);
struct Page { alignas(8) int row[1024]; };
struct Report { int row[128]; };
inline int below(Wall& rng,int n) {
    unsigned shift=32;
    for(int i=n;i;i>>=1) --shift;
    int x; do {x=int(rng.sample()>>shift);} while(x>=n);
    return x;
}
inline int rank_at(const Output& o,int seat,int first=0) {
    int rank=0;
    for(int j=0;j<4;++j) rank+=o.score[j]>o.score[seat] ||
        (o.score[j]==o.score[seat] && (j+4-first)%4<(seat+4-first)%4);
    return rank;
}
inline void remember(int* seats,int& n,int s) {
    for(int i=0;i<n;++i) if(seats[i]==s) return;
    seats[n++]=s;
}
inline int smaller(int a,int b){return a<b?a:b;}
struct Sampler {
    State& st;
    Root* bank;
    Root* rare;
    Wall* rng;
    int lane,lanes,budget,flags,capacity;
    // One header followed by up to budget+5 slots. Rare pools are
    // stratified by hand. Storage grows between deals, never truncates.
    Root* pool(int k,int hand=0) {
        int pitch=budget+6;
        return k<Abort?bank+(lane*(Abort+1)+k)*pitch:
            rare+((hand*lanes+lane)*(Types-Abort)+k-Abort)*pitch;
    }
    Root* used() {return bank+(lane*(Abort+1)+Abort)*(budget+6);}
    void reserve(const wu_select::Pick& d,int version) {
        if(!d.tag || d.tag==8) return;
        Root* p=used();int& n=p->version;
        if(d.erase>=0) {
            --n;
            for(int j=d.erase;j<n;++j) p[j+1]=p[j+2];
        }
        for(int j=n;j>d.insert;--j) p[j+1]=p[j];
        p[d.insert+1].version=version;++n;
    }
    int limit(int k) const {
        if(k<Quiet) return budget+1;
        if(k<Revive) return budget+2+!!(flags&Split);
        return k<Abort?3:budget+3+2*!!(flags&Split);
    }
    Wall& stream(int k) {return rng[4*lane+(k<Quiet?0:k<Revive?1:k<Abort?2:3)];}
    bool offer(int k,Root r,unsigned alternatives=0,int tag=-1) {
        if(st.hand>=capacity) {st.failed=1;return false;}
        if(!st.seen[k]++) st.order[st.ntypes++]=k;
        Root* p=pool(k,st.hand);
        int n=++p->version;
        if(k>=Abort && n==1) ++st.hands[k-Abort];
        Wall& gen=stream(k);
        int j=n<=limit(k)?n-1:below(gen,n);
        if(j>=limit(k)) return false;
        r.kind=tag<0?k:tag;
        if(alternatives) r.b=wu_select::choose(gen,alternatives);
        if(k>=Quiet) r.nonce(gen);
        p[j+1]=r;
        return true;
    }
    void defense(int s,const Output& o,int v,int a,const Review& r,
                 int actor,int critic,const long long* x,const float* risk,int& keep) {
        remember(st.seats,st.nseat,s);
        Threat* q=st.recent[s];
        q[2]=q[1];q[1]=q[0];q[0]={};
        if(o.n<2 || !risk || r.safer<0) return;
        keep=1;
        q[0]={v,a,r.safer,r.push,r.attack,rank_at(o,s)};
        if((flags&Watch) && r.bad>=0) offer(Error,{v,0,r.bad,r.good});
        if((flags&Split) && r.go>=0) offer(Sacrifice,{v,0,r.go,r.fold});
        if(actor>=0 && critic>=0 && o.choices[actor].tile()/4!=o.choices[critic].tile()/4 &&
           risk[x[11*actor+2]-1]!=risk[x[11*critic+2]-1])
            offer(Disagree,{v,0,actor,critic});
    }
    void observe(const Table& t,const Review& r,const wu_select::Pick& pick,
                 int a,int actor,int critic,const long long* x,const long long* outcomes,
                 int count,const float* shape,const float* risk,const wu_resident::Labels* labels,
                 const int* config,int& keep) {
        const Output& o=t.o;
        int s=o.turn,v=pick.tag==8?-o.version:o.version;
        reserve(pick,v);
        bool cut=o.kind==Cut;
        if((flags&Defense) && cut) defense(s,o,v,a,r,actor,critic,x,risk,keep);
        if(o.n<2) return;
        int pos=int(x[11*a+2])-1;
        if((flags&Tactics) && x[a*11]==1) {
            if(x[a*11+1]) {
                int alt=-1;
                for(int i=0;i<o.n;++i) if(x[i*11]==1 && x[i*11+1]==-x[a*11+1] &&
                        x[i*11+2]==pos+1) {alt=i;break;}
                if(alt>=0) {
                    Bits waits=0;
                    for(int j=0;j<count;++j) {
                        auto y=outcomes+232*j;
                        if(y[0]==a+1 && y[3]==1) waits|=one<<((y[2]+33)%34);
                    }
                    remember(st.decl,st.ndecl,s);
                    st.pending[s]={{v,o.choices[a].kind()==Reach,a,alt},waits,
                                    t.length+1,rank_at(o,s,(o.dealer+16-o.round)%4)};
                    keep=1;
                }
            } else if(r.width) {
                int alt=(r.width<0?-r.width:r.width)-1;
                keep|=offer(Width,{v,0,a,alt},0,r.width>0?Types:Width);
            }
            if(flags&Changes) {
                if((flags&Watch) && r.reason)
                    keep|=offer(r.reason==1?Dead:NoWin,{v,0,r.dead,r.broken});
                const bool mix=config[8+lane];
                if(mix || !shape[6*pos]) {
                    // switches() enumerates action first, then reason.
                    unsigned done=0;
                    for(int i=0;i<o.n && i<28;++i)
                        for(int j=0;j<(mix?5:3);++j)
                            if(!(done>>j&1) && (r.change[j]>>i&1)) {
                                done|=1u<<j;
                                keep|=offer(Revive+j,{v,0,r.keep,0},r.change[j]);
                            }
                }
            }
        }
        if(!(flags&Rare)) return;
        for(int i=0;i<7;++i) if(config[1+i] && r.nearby[i]) {
            int c=r.nearby[i];
            keep|=offer(config[1+i]+i,{v,0,c>0?c-1:a,c>0?a:-c-1});
        }
        if(o.kind==Nine) keep|=offer(Abort,{v,0,a,1-a});
        else if(o.kind==Ron && a) {
            st.ron[s]={v,0,a,0};
            st.ron_rank[s]=rank_at(o,s,(o.dealer+16-o.round)%4);
            keep=1;
        } else {
            if(cut && labels && pos>=0) {
                int hits=0;
                for(int j=0;j<3;++j) hits+=labels->players[j][35+pos]==1;
                if(hits>=2) {
                    wu_resident::Pick alt;
                    for(int j=0;j<o.n;++j) if(o.choices[j].kind()==Cut && x[11*j] &&
                           o.choices[j].tile()/4!=o.choices[a].tile()/4) {
                        int p=int(x[j*11+2])-1;
                        alt.consider(j,shape[6*p],-shape[6*p+4]);
                    }
                    if(alt.index>=0) {
                        st.source={v,0,a,alt.index};st.source_length=t.length+1;
                        st.source_tile=o.choices[a].tile();st.source_seat=s;keep=1;
                    }
                }
            }
            if(r.rare) keep|=offer(Potential+r.rare-1,{v,0,a,r.alt});
        }
    }
    void settle(const Table& t,const int* flat) {
        const Output& o=t.o;
        int wins=o.result==8?o.accepted:0,won=0,from=0;
        for(int j=0;j<wins;++j) {
            auto& w=o.wins[j];won|=1<<w.seat;
            if(w.source!=w.seat) from|=1<<w.source;
        }
        const int first=(o.dealer+16-o.round)%4;
        for(int j=0;j<st.nseat;++j) {
            int s=st.seats[j];
            auto q=st.recent[s];
            if(from>>s&1) {
                if(q->version && t.length) {
                    auto last=t.history[t.length-1];
                    if(((last.code>>12)&3)==s && last.kind()<=Reach)
                        offer(rank_at(o,s)>q->rank?Drop:Loss,{q->version,0,q->played,q->safer});
                }
            } else if(won>>s&1) {
                for(int i=0;i<3;++i) if(q[i].version && q[i].push) {
                    offer(Push,{q[i].version,0,q[i].played,q[i].safer});break;
                }
            } else if(wins && !from) {
                for(int i=0;i<3;++i) if(q[i].version && q[i].attack>=0) {
                    offer(Fold,{q[i].version,0,q[i].played,q[i].attack});break;
                }
            }
            q[0]=q[1]=q[2]={};
        }
        st.nseat=0;
        for(int j=0;j<st.ndecl;++j) {
            int s=st.decl[j];auto& d=st.pending[s];
            bool same=true;Bits discards=0;
            for(int i=d.start;i<t.length;++i) {
                auto m=t.history[i];
                if(((m.code>>12)&3)!=s) {
                    if(m.kind()<=Reach) discards|=one<<(m.tile()/4);
                } else if(m.kind()!=Cut || !(m.code>>14&1)) same=false;
            }
            int k=d.root.kind?
                (!(won>>s&1) && d.waits && discards && !(discards&d.waits)?Quiet:Declare):
                ((won>>s&1) && same && rank_at(o,s,first)==d.rank?FlatDama:Dama);
            offer(k,d.root);
        }
        st.ndecl=0;
        if(flags&Rare) {
            if(wins==2) {
                ++st.doubles;
                if(st.source.version && st.source_length==t.length &&
                   st.source_seat==o.wins[0].source && st.source_tile==o.tile)
                    offer(DoubleSource,st.source);
            }
            for(int j=0;j<wins;++j) {
                int s=o.wins[j].seat;
                if(!st.ron[s].version || o.wins[j].source==s) continue;
                if(wins==2) offer(DoubleWin,st.ron[s]);
                if(o.end ? rank_at(o,s,first)==st.ron_rank[s] : flat[s])
                    offer(o.end?FlatEnd:FlatRon,st.ron[s]);
            }
            for(int j=0;j<4;++j) st.ron[j]={};
            st.source={};
        }
        ++st.hand;
    }
    bool blocked(int v) {
        Root* p=used();
        if(v<=0) return true;
        for(int j=1;j<=p->version;++j) if(v==p[j].version) return true;
        return false;
    }
    int available(int k,int h=0) {
        Root* p=pool(k,h);int count=0;
        for(int j=1;j<=smaller(p->version,limit(k));++j) count+=!blocked(p[j].version);
        return count;
    }
    Root select(int k,int h=0,bool reserve=true) {
        auto& gen=stream(k);Root* p=pool(k,h);
        int index=below(gen,available(k,h));
        for(int j=1;j<=smaller(p->version,limit(k));++j) if(!blocked(p[j].version) && !index--) {
            Root r=p[j];
            if(k<Quiet) r.nonce(gen);
            if(reserve) { Root* u=used(); ++u->version; u[u->version]=r; }
            return r;
        }
        st.failed=2;return {};
    }
    int weighted(Wall& gen,const int* ids,const double* weights,int n) {
        double total=0;
        for(int j=0;j<n;++j) total+=weights[j];
        double target=wu_select::uniform(gen)*total,sum=0;
        for(int j=0;j<n;++j) {
            sum+=weights[j];if(target<sum) return ids[j];
        }
        return ids[n-1];
    }
    Root category(int first,int end) {
        const int w[]={3,1,2,2,1,2,0,3,3,1,1,2};
        int ids[12],n=0;double weights[12];
        for(int j=0;j<st.ntypes;++j) {
            int k=st.order[j];
            if(k>=first && k<end && available(k)) {ids[n]=k;weights[n++]=w[k];}
        }
        if(!n) return {};
        return select(weighted(stream(first),ids,weights,n));
    }
    int family(int k) {
        return k<FlatEnd?0:k<Potential?1:k<Weak?2:3;
    }
    Root unusual() {
        int kinds[Types-Abort]={},groups[4]={},ids[Types-Abort],n=0;
        double weights[Types-Abort];
        bool weak=false;
        for(int h=0;h<st.hand;++h) {
            int found=0;
            for(int j=0;j<st.ntypes;++j) {
                int k=st.order[j];
                if(k>=Abort && available(k,h)) {
                    ++kinds[k-Abort]; found|=1<<family(k);
                    if(k>=Weak && k<Sparse) weak=true;
                }
            }
            for(int g=0;g<4;++g) groups[g]+=(found>>g)&1;
        }
        int mask=0;
        for(int j=0;j<st.ntypes;++j) {
            int k=st.order[j];
            if(k<Abort || !kinds[k-Abort]) continue;
            int g=family(k);
            if(mask>>g&1) continue;
            mask|=1<<g;ids[n]=g;weights[n++]=1./sqrt(double(groups[g]));
        }
        if(!n) return {};
        auto& gen=stream(Abort);
        int g=groups[0]?0:weighted(gen,ids,weights,n);
        n=0;
        for(int j=0;j<st.ntypes;++j) {
            int k=st.order[j];
            if(k>=Abort && family(k)==g && kinds[k-Abort] && !(weak && k>=Sparse)) {
                ids[n]=k;weights[n++]=1./sqrt(double(kinds[k-Abort]));
            }
        }
        int k=weighted(gen,ids,weights,n),h=below(gen,kinds[k-Abort]);
        for(int i=0;i<st.hand;++i) if(available(k,i) && !h--) return select(k,i);
        st.failed=3;return {};
    }
    void resolve(Result& out) {
        out.threat=category(Drop,Sacrifice);
        if((flags&Split) && available(Sacrifice)) out.sacrifice=select(Sacrifice);
        if((flags&Split) && available(Width)) out.width=select(Width);
        out.declaration=category(Quiet,(flags&Split)?Width:Revive);
        if(flags&Rare) out.rare=unusual();
        if((flags&Changes) && out.width.version) {
            Root* u=used();
            for(int j=1;j<=u->version;++j)
                if(u[j].version==out.width.version) u[j].version=0;
            int order[]={Revive,Enable,Overtake,Dead,NoWin,Yaku,Widen};
            int ids[7],n=0;
            for(int j=0;j<7;++j) {
                if(j==5 && n) break;
                if(available(order[j])) ids[n++]=order[j];
            }
            if(n) out.width=select(ids[below(stream(Revive),n)],0,false);
        }
        for(int k=0;k<Types;++k) out.seen[k]=st.seen[k];
        for(int k=Abort;k<Types;++k) out.hands[k-Abort]=st.hands[k-Abort];
        out.doubles=st.doubles;out.failed=st.failed;
    }
};
} // namespace wu_special

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_special_step(
#else
extern "C" void wu_special_step(
#endif
    const wu_table::Table* tables,const wu_resident::Spec* specs,
    const wu_resident::Review* reviews,const wu_select::Pick* picks,
    const long long* choices,const long long* outcomes,const float* shape,const float* risk,
    const wu_resident::Labels* labels,const long long* actions,const long long* best,
    wu_special::Page* pages,wu_special::Root* bank,wu_special::Root* rare,
    wu_wall::Wall* rng,const int* config,int* keep,
    int lanes,int budget,int cap,int width,int rows,int fields,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
#else
    for(int i=0;i<count;++i) {
#endif
    using namespace wu_special;
    int slot=specs[i].slot,lane=slot/2;
    Sampler b{*reinterpret_cast<State*>(pages+lane),bank,rare,rng,lane,lanes,budget,config[0],cap};
    b.observe(tables[slot],reviews[i],picks[i],int(actions[i]),
        (fields&1)?int(best[2*i]):-1,(fields&1)?int(best[2*i+1]):-1,
        choices+i*11*width,outcomes+i*232*rows,rows,shape+84*i,
        (fields&1)?risk+14*i:nullptr,(fields&2)?labels+i:nullptr,config,keep[i]);
#ifndef __CUDACC_RTC__
    }
#endif
}

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_special_close(
#else
extern "C" void wu_special_close(
#endif
    const wu_table::Table* tables,const int* slots,const int* flat,
    wu_special::Page* pages,wu_special::Root* bank,wu_special::Root* rare,
    wu_wall::Wall* rng,const int* config,wu_special::Report* reports,
    int lanes,int budget,int cap,int pending,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
#else
    for(int i=0;i<count;++i) {
#endif
    using namespace wu_special;
    int slot=slots[i],lane=slot/2;
    Sampler b{*reinterpret_cast<State*>(pages+lane),bank,rare,rng,lane,lanes,budget,config[0],cap};
    b.settle(tables[slot],i<pending?flat+4*i:nullptr);
    if(i>=pending) b.resolve(*reinterpret_cast<Result*>(reports+i-pending));
#ifndef __CUDACC_RTC__
    }
#endif
}
