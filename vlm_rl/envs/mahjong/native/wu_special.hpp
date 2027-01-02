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
    Potential, Weak=Potential+5, Sparse=Weak+7, Pao=Sparse+7,
    YakumanSource, AbortTen,
    ThreeTriplets, ThreeKans, SmallDragons, AllTerminalsHonors, TwoSequences, PureOutside,
    DoubleReach, Replacement, LastTile, YakumanWin, Types
};
enum Flag { Defense=1, Tactics=2, Rare=4, Changes=8, Split=16, Watch=32, Predict=64, Cover=128, CompareWaits=256, Standings=512, PushFold=1024 };
struct Root {
    int version,kind,a,b;
    unsigned lo,hi;
    void nonce(Wall& rng) {lo=rng.sample();hi=rng.sample();}
};
struct Threat { int version,played,safer,push,attack,rank; };
struct Declaration {
    Root root;
    Bits waits;
    int start,rank,retreat;
    unsigned threats[4],profile;
    bool leading;
};
// Sample independently of all existing reservoirs and policy/wall RNGs.
// Ten percent of admitted seeds request
// a correct-reading control of the same kind instead of a surprise.
enum Reading {ReadyLow, ReadyHigh, RonLow, RonHigh, CallLow, CallHigh, Cheap, MissedYaku, Readings};
inline unsigned mix_review(unsigned v) {
    v^=v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu; return v^(v>>16);
}
// Reuse the existing declaration slot. Keep each opponent's status at
// decision time, before a call, win or a change to their tenpai status.
enum CommitmentCase {
    DirectHit, LaterHit, SouthFourLead, FacingReach, FacingOpen, FacingOpenReady,
    FacingDama, WonReach, HeldReach, OrdinaryReach,
    FirstValue, WideReach, ThinReach, SmallGain, LargeGain, UnlockRon,
    ReachSouth3, ReachSouth4=ReachSouth3+4, HeldThenReach=ReachSouth4+4, HeldToEnd,
    CommitmentCases, HeldFacingReach=CommitmentCases
};
static_assert(CommitmentCases<=31);
// Public quotes for the same physical discard. Red and plain fives have
// separate prices but form one wait. Unseen copies include concealed tiles.
inline unsigned quote_cases(const Declaration& d,const Output& o,
                            const long long* rows,int count) {
    unsigned tags=0;
    if(o.round==6 || o.round==7)
        tags|=1u<<((o.round==6?ReachSouth3:ReachSouth4)+d.rank);
    int reach=d.root.kind?d.root.a:d.root.b;
    int hold=d.root.kind?d.root.b:d.root.a;
    int copies=0,base=0,points=0,flat=0;
    Bits faces=0;
    for(int j=0;j<count;++j) {
        auto y=rows+232*j;
        if(y[3]!=1 || y[2]<=0 || y[22]<=0 || y[23]<=0) continue;
        if(y[0]==reach+1) {
            faces|=one<<((y[2]+33)%34);
            copies+=int(y[22]);
            points+=int(y[22]*y[23]);
        } else if(y[0]==hold+1) {
            base+=int(y[22]);
            flat+=int(y[22]*y[23]);
        }
    }
    if(!copies) return tags;
    tags|=1u<<((faces&(faces-1)) && copies>=5?WideReach:ThinReach);
    // A newly legal ron changes the winning set. Never price it as zero.
    if(base<copies) tags|=1u<<UnlockRon;
    else if(base==copies) {
        if(!d.threats[0] && flat>=39*base) tags|=1u<<FirstValue;
        tags|=1u<<(points-flat<=20*copies?SmallGain:LargeGain);
    }
    return tags;
}
struct Commitment {
    int version,kind,a,b,retreat;
    unsigned tags,paid;
};
struct CommitmentBank {
    struct Candidate {Commitment choice; unsigned priority;};
    Candidate top[CommitmentCases][4];
    Declaration first_hold[4];
    unsigned key,offered;
    void observe(Declaration& d,const Output& o,const long long* x,const float* shape,
                 const float* risk,const wu_resident::Labels* labels,unsigned seed,
                 const long long* rows,int count) {
        key=mix_review(seed^0x7deac13bu);
        d.leading=o.round==7 && d.rank==0;
        for(int j=0;j<3;++j) {
            int seat=(o.turn+j+1)%4;
            auto& p=o.p[seat];
            bool ready=labels && labels->players[j][0]==1;
            if(p.flags&Reached) d.threats[0]|=1u<<seat;
            else if(!p.closed()) {
                d.threats[1]|=1u<<seat;
                if(ready) d.threats[2]|=1u<<seat;
            } else if(ready) d.threats[3]|=1u<<seat;
        }
        // Holding on the same tile cannot evade an immediate ron. Also
        // propose a different discard by public predicted risk, then shape.
        wu_resident::Pick other;
        for(int i=0;i<o.n;++i) {
            if(x[11*i]!=1 || o.choices[i].kind()!=Cut ||
               o.choices[i].tile()/4==o.choices[d.root.a].tile()/4) continue;
            int p=int(x[11*i+2])-1;
            if(p>=0 && p<14) other.consider(i,risk?risk[p]:0,shape[6*p],-shape[6*p+4]);
        }
        d.retreat=other.index;
        d.profile=quote_cases(d,o,rows,count);
        auto& first=first_hold[o.turn];
        if(d.root.version>0 && !d.root.kind && !first.root.version) first=d;
    }
    void settle(const Declaration& d,int k,int s,int length,int won,int from) {
        // A later declaration overwrites pending[s]. Retain the original
        // decision to wait so it can be compared to declaring immediately.
        auto& first=first_hold[s];
        if(d.root.kind && first.root.version)
            submit(first,Dama,s,length,won,from,true);
        first={};
        submit(d,k,s,length,won,from,false);
    }
    void submit(const Declaration& d,int k,int s,int length,int won,int from,bool later) {
        if(d.root.version<=0) return;
        unsigned tags=0,paid=0;
        if(!d.root.kind) {
            tags=(1u<<HeldReach)|(1u<<(later?HeldThenReach:HeldToEnd));
            // Diagnostic only. Do not give this case a second lottery entry.
            if(d.threats[0]) tags|=1u<<HeldFacingReach;
        }
        else {
            bool hit=(from>>s)&1;
            if(hit) tags|=1u<<(length==d.start?DirectHit:LaterHit);
            if(d.leading) tags|=1u<<SouthFourLead;
            if((won>>s)&1) tags|=1u<<WonReach;
            for(int j=0;j<4;++j) if(d.threats[j]) {
                unsigned bit=1u<<(FacingReach+j);
                tags|=bit;
                if(hit && (d.threats[j]&won)) paid|=bit;
            }
            if(!tags) tags=1u<<OrdinaryReach;
        }
        tags|=d.profile;
        offered|=tags;
        unsigned p=mix_review(key^unsigned(d.root.version));
        for(int j=0;j<CommitmentCases;++j) if((tags>>j)&1) {
            auto& pool=top[j];
            int i=0;
            while(i<4 && pool[i].choice.version && pool[i].priority>=p) ++i;
            if(i==4) continue;
            for(int l=3;l>i;--l) pool[l]=pool[l-1];
            pool[i]={{d.root.version,k,d.root.a,d.root.b,d.retreat,tags,paid},p};
        }
    }
};
struct Prediction {
    float ready[3],calls[14],prices[3][14],yaku[3][7];
};
static_assert(sizeof(Prediction)==80*sizeof(float));
struct Delayed {
    Root root;
    int seat,history;
    float call,yaku[3][7];
};
struct ReadingsBank {
    // Two independent candidates per kind so an existing nomination can
    // take precedence. Delay call and winner labels until hand settlement.
    struct Candidate {Root root; float priority;};
    Candidate top[Readings][2];
    Delayed pending[8];
    int n;
    unsigned key;
    bool admitted;
    bool control() const {return (key>>1)%10==0;}
    bool add(int kind,Root root,float score) {
        Candidate* p=top[kind];
        if(score<=0 || p[0].root.version==root.version || p[1].root.version==root.version) return false;
        root.kind=Types+1+kind+Readings*int(control());
        unsigned id=mix_review(key^unsigned(root.version));
        root.lo=id; root.hi=mix_review(id+kind);
        score*=.85f+.15f*float(id&65535u)/65535.f;
        if(score<=p[1].priority) return false;
        int j=score>p[0].priority?0:1;
        if(!j) p[1]=p[0];
        p[j]={root,score};
        return true;
    }
    void observe(const Table& t,int v,int a,const long long* x,const float* shape,
                 const float* risk,const wu_resident::Labels& labels,const Prediction& pred,int& keep) {
        const auto& o=t.o;
        if(v<=0 || !x[11*a] || (o.choices[a].kind()!=Cut && o.choices[a].kind()!=Reach)) return;
        int pos=int(x[11*a+2])-1;
        if(pos<0 || pos>=14) return;
        wu_resident::Pick safe,attack;
        for(int i=0;i<o.n;++i) if(x[11*i] && o.choices[i].kind()==Cut &&
                o.choices[i].tile()/4!=o.choices[a].tile()/4) {
            int b=int(x[11*i+2])-1;
            if(b<0 || b>=14) continue;
            safe.consider(i,risk[b],shape[6*b],-shape[6*b+4]);
            attack.consider(i,shape[6*b],-shape[6*b+4],risk[b]);
        }
        if(safe.index<0) return;
        // Both actions come from public facts, before any hidden label is read.
        int alt=safe.a<risk[pos]?safe.index:attack.index;
        int b=int(x[11*alt+2])-1;
        Root r={v,0,a,alt};
        bool test=control(),hit=false,other=false,known=true;
        float gap=risk[b]-risk[pos];
        for(int j=0;j<3;++j) {
            auto row=labels.players[j];
            if(row[0]<0) return;
            float p=pred.ready[j];
            if(gap>.005f || gap<-.005f) {
                if(row[0]) keep|=add(ReadyLow,r,test?p-.7f:.3f-p);
                else keep|=add(ReadyHigh,r,test?.3f-p:p-.7f);
            }
            if(!row[0]) continue;
            known&=row[35+pos]>=0 && row[35+b]>=0;
            hit|=row[35+pos]==1;
            other|=row[35+b]==1;
            if(row[35+pos]==1 && row[49+pos]>=80) {
                float ratio=pred.prices[j][pos]/(100.f*row[49+pos]);
                keep|=add(Cheap,r,test?.2f-fabsf(1.f-ratio):.6f-ratio);
            }
        }
        // Inversions require a real ron opportunity on just one of the
        // two tiles. Unknown labels are never interpreted as safe.
        if(known && hit!=other)
            keep|=add(hit?RonLow:RonHigh,r,(hit!=test?gap:-gap)-.002f);
        int k=++n;
        int slot=k<=8?k-1:int(mix_review(key+v)%unsigned(k));
        if(slot>=8) return;
        Delayed& d=pending[slot];
        d.root=r; d.seat=o.turn; d.history=t.length;
        d.call=pred.calls[pos];
        for(int j=0;j<3;++j) for(int f=0;f<7;++f) d.yaku[j][f]=pred.yaku[j][f];
        keep=1;
    }
    void settle(const Table& t,int wins) {
        bool test=control();
        for(int i=0;i<n && i<8;++i) {
            auto& d=pending[i];
            int next=d.history+1;
            bool called=false;
            if(next<t.length) {
                auto move=t.history[next];
                called=move.kind()>=Chi && move.kind()<=Open && move.source()==d.seat;
            }
            if(called) add(CallLow,d.root,test?d.call-.3f:.15f-d.call);
            else add(CallHigh,d.root,test?.1f-d.call:d.call-.3f);
            for(int j=0;j<wins;++j) {
                auto& w=t.o.wins[j];
                if(w.seat==d.seat) continue;
                auto p=d.yaku[(w.seat+3-d.seat)%4];
                Bits m=w.mask();
                // Same seven natural families as hand_forecast.goals.
                Bits mask[]={one<<8,Bits(2047)<<10,one<<28,one<<22,
                             Bits(3)<<47,one<<34,wu_resident::pure_flush};
                for(int k=0;k<7;++k) if((m&mask[k]) && p[k]>=0)
                    add(MissedYaku,d.root,test?p[k]-.6f:.2f-p[k]);
            }
        }
        n=0;
    }
};
// Publicly construct the attack and the retreat *before* consulting any
// hidden waits. Labels stratify review positions, never score either action.
enum Guard {
    NoSafeNear, NoSafeFar, Confirmed, CleanPush, Inversion, PriceMiss,
    Low, High, SingleWait, MultiWait, Silent, OpenHand, SouthFour,
    Tanyao, Yakuhai, Pairs, Outside, Sequence, Flush, Limit, Guards
};
struct GuardBank {
    struct Sample {Root root; unsigned priority,mask;};
    Sample top[Guards][2];
    unsigned key;
    void observe(const Output& o,int v,int a,const long long* x,const float* shape,
                 const float* risk,const wu_resident::Labels& labels,const Prediction& pred,
                 const wu_resident::RonFamilies& yaku,int& keep) {
        if(v<=0 || o.choices[a].kind()!=Cut || (o.p[o.turn].flags&Reached)) return;
        int threats=0;
        for(int j=0;j<3;++j) if(o.p[(o.turn+j+1)%4].flags&Reached) threats|=1<<j;
        wu_resident::Pick fold,attack;
        bool common=false;
        for(int i=0;i<o.n;++i) if(x[11*i] && o.choices[i].kind()==Cut) {
            int pos=int(x[11*i+2])-1,face=o.choices[i].tile()/4;
            if(pos<0 || pos>=14) return;
            bool safe=threats!=0;
            for(int j=0;j<3;++j) if((threats>>j)&1)
                safe&=labels.players[j][101+face]>0;
            common|=safe;
            // Public safety covers all riichi seats, then use total predicted
            // ron risk (also includes silent and open hands) as a tie-break.
            fold.consider(i,safe?0:1,risk[pos],shape[6*pos]);
            attack.consider(i,shape[6*pos],-shape[6*pos+4],risk[pos]);
        }
        int b=fold.index,h=attack.index;
        if(b<0) return;
        if(h==b) h=a;
        if(o.choices[h].tile()/4==o.choices[b].tile()/4) return;
        int p=int(x[11*h+2])-1,q=int(x[11*b+2])-1;
        if(p<0 || p>=14) return;
        int hit=0,other=0;
        for(int j=0;j<3;++j) {
            auto row=labels.players[j];
            if(row[0]<0) return;
            if(!row[0]) continue;
            if(row[35+p]<0 || row[35+q]<0) return;
            if(row[35+p]) hit|=1<<j;
            if(row[35+q]) other|=1<<j;
        }
        if(hit && other) return; // neither arm offers a way out
        unsigned mask=0;
        if(!hit && !other) {
            // A plausible push that happens to pass. Keep the comparison
            // even if the eventual draw, win or loss favours folding.
            if(!threats || risk[p]<=risk[q]+.002f ||
               !(shape[6*p]<shape[6*q] || (shape[6*p]==shape[6*q] &&
                 shape[6*p+4]>shape[6*q+4]))) return;
            mask|=1u<<CleanPush;
        } else {
            int d=hit?p:q;
            if(risk[d]+.002f<risk[hit?q:p]) mask|=1u<<Inversion;
            for(int j=0;j<3;++j) if(((hit|other)>>j)&1) {
                auto row=labels.players[j];
                int cost=row[49+d],waits=0;
                for(int f=0;f<34;++f) waits+=row[1+f]==1;
                if(waits) mask|=1u<<(waits==1?SingleWait:MultiWait);
                if(cost>0 && cost<=39) mask|=1u<<Low;
                if(cost>=80) mask|=1u<<High;
                if((cost>=80 && pred.prices[j][d]<60.f*cost) ||
                   (cost>0 && cost<=39 && pred.prices[j][d]>=8000.f)) mask|=1u<<PriceMiss;
                if(!(threats>>j&1))
                    mask|=1u<<(o.p[(o.turn+j+1)%4].closed()?Silent:OpenHand);
                mask|=unsigned(yaku.masks[j][d])<<Tanyao;
            }
            if(threats) mask|=1u<<(common?Confirmed:attack.a<=.34?NoSafeNear:NoSafeFar);
            if(o.round==7) mask|=1u<<SouthFour;
        }
        unsigned id=mix_review(key^unsigned(v));
        for(int k=0;k<Guards;++k) if((mask>>k)&1) {
            unsigned rank=mix_review(id+unsigned(k));
            auto s=top[k];
            if(s[1].root.version && rank<=s[1].priority) continue;
            int index=!s[0].root.version || rank>s[0].priority?0:1;
            if(!index) s[1]=s[0];
            s[index]={{v,Types+1+2*Readings+k,h,b,id,mix_review(id+k+123)},rank,mask};
            keep=1;
        }
    }
};
// Keep both arms at tenpai with the same declaration decision. Compare
// live ron faces, not raw wait tokens (red fives have separate quotes).
// Only the acting seat's own public-count projections are used here.
struct WaitBank {
    struct Candidate { Root root; unsigned priority; };
    Candidate top[3];
    int seen;
    void observe(const Output& o,int v,int a,const long long* x,
                 const long long* rows,int count,unsigned seed,int& keep) {
        int kind=o.choices[a].kind();
        if(v<=0 || (kind!=Cut && kind!=Reach)) return;
        struct Wait { Bits faces; int copies,price; };
        Wait w[14]={};
        for(int j=0;j<count;++j) {
            const auto* y=rows+232*j;
            // PARENT, WAIT, MODE, UNSEEN and POINTS in yaku_distance.
            if(y[3]!=1 || y[22]<=0 || y[2]<=0) continue;
            int i=int(y[0])-1;
            if(i<0 || i>=o.n || x[11*i]!=1 || o.choices[i].kind()!=kind) continue;
            int slot=int(x[11*i+2])-1;
            if(slot<0 || slot>=14) continue;
            auto& z=w[slot];
            z.faces|=one<<((y[2]+33)%34);
            z.copies+=int(y[22]);
            if(y[23]>z.price) z.price=int(y[23]);
        }
        const auto& actual=w[x[11*a+2]-1];
        if(!actual.faces) return;
        // Prefer a comparable alternative. Keep a random sample of turns,
        // independently of the wall RNG and all existing review streams.
        unsigned key=mix_review(seed^unsigned(v)^0x4d132eb9u),best=0;
        int alt=-1;
        for(int i=0;i<o.n;++i) {
            if(x[11*i]!=1 || o.choices[i].kind()!=kind ||
               o.choices[i].tile()/4==o.choices[a].tile()/4) continue;
            int pos=int(x[11*i+2])-1;
            if(pos<0 || pos>=14) continue;
            auto& z=w[pos];
            if(!z.faces || z.faces==actual.faces) continue;
            unsigned score=(unsigned(actual.copies==z.copies)<<31) |
                           (unsigned(actual.price==z.price)<<30) |
                           (mix_review(key+unsigned(i))>>2);
            if(alt<0 || score>best) {alt=i;best=score;}
        }
        if(alt<0) return;
        ++seen;
        unsigned rank=(best&0xc0000000u)|(mix_review(key)>>2);
        int k=0;
        while(k<3 && top[k].root.version && top[k].priority>=rank) ++k;
        if(k==3) return;
        for(int j=2;j>k;--j) top[j]=top[j-1];
        top[k]={{v,Types+1+2*Readings+Guards,a,alt,key,mix_review(key+53)},rank};
        keep=1;
    }
};
inline int rank_at(const Output& o,int seat,int first=0) {
    int rank=0;
    for(int j=0;j<4;++j) rank+=o.score[j]>o.score[seat] ||
        (o.score[j]==o.score[seat] && (j+4-first)%4<(seat+4-first)%4);
    return rank;
}
// Public response to riichi. No sampled move, private label, Q or eventual
// result enters the lottery. The first six bits match the draw buckets in
// mahjong_wu_push_fold. Keep runners-up if the base review owns a turn.
enum ResponseCase {
    Chase, Protect, Wide, Thin, HighValue, LowValue,
    ReadyHand, OneAway, Far, NoCommon, WidthOnly, BreakShape,
    PairedReach, South3Last, South4Last, OpenReady, NoRonHold, DoraRich, NoDora
};
struct ResponseBank {
    struct Candidate {
        Root root;
        int reach;
        unsigned tags,priority;
    };
    Candidate top[4];
    unsigned offered;
    int seen,focus;
    // Main-game discards before any PRISM filters. The selected move
    // affects only these six counters, never candidate priorities.
    int decisions[6];
    void observe(const Output& o,int v,const long long* x,const long long* rows,int n,
                 const float* shape,const float* risk,const unsigned char* safety,
                 const long long* hands,int action,unsigned seed,int& keep) {
        if(o.n>28 || (o.p[o.turn].flags&Reached)) return;
        int threats=0;
        for(int j=0;j<3;++j) if(o.p[(o.turn+j+1)%4].flags&Reached) threats|=1<<j;
        if(!threats) return;
        wu_resident::Pick push,safe,cheapest;
        unsigned common_tiles=0;
        int cuts=0;
        for(int i=0;i<o.n;++i) {
            if(x[11*i]!=1 || o.choices[i].kind()!=Cut) continue;
            int p=int(x[11*i+2])-1;
            if(p<0 || p>=14) return;
            bool common=true;
            for(int j=0;j<3;++j) if((threats>>j)&1) common&=safety[3*p+j]!=0;
            float sh=shape[6*p],outs=shape[6*p+4];
            ++cuts;
            if(common) {
                common_tiles|=1u<<p;
                safe.consider(i,sh,-outs,risk[p]);
            }
            else push.consider(i,sh,-outs,risk[p]);
            cheapest.consider(i,risk[p],sh,-outs);
        }
        if(cuts>=2 && action>=0 && action<o.n &&
           (o.choices[action].kind()==Cut || o.choices[action].kind()==Reach)) {
            int p=int(x[11*action+2])-1;
            if(p>=0 && p<14) {
                if(safe.index<0) ++decisions[0];
                else if(push.index<0) ++decisions[1];
                else {
                    bool common=common_tiles&(1u<<p);
                    bool worse=shape[6*p]>(push.a<safe.a?push.a:safe.a);
                    ++decisions[2+2*int(common)+int(worse)];
                }
            }
        }
        if(v<=0) return;
        int h=push.index,b=safe.index>=0?safe.index:cheapest.index;
        if(h<0 || b<0 || o.choices[h].tile()/4==o.choices[b].tile()/4) return;
        int p=int(x[11*h+2])-1,q=int(x[11*b+2])-1;
        float sh=shape[6*p],back=shape[6*q];
        if(sh>back || (sh==back && shape[6*p+4]<=shape[6*q+4])) return;
        // Do not label a lower-risk fallback without common safety as folding.
        if((safe.index<0 || sh==back) && risk[p]<=risk[q]+.002f) return;
        unsigned tags=1u<<(safe.index<0?NoCommon:sh==back?WidthOnly:BreakShape);
        int reach=-1;
        wu_resident::Route quote={};
        if(sh==0) {
            tags|=1u<<ReadyHand;
            if(!o.p[o.turn].closed()) tags|=1u<<OpenReady;
            for(int i=0;i<o.n;++i) if(x[11*i]==1 && o.choices[i].kind()==Reach &&
                    o.choices[i].tile()==o.choices[h].tile()) {reach=i;break;}
            if(reach>=0) tags|=1u<<PairedReach;
            Bits faces=0;
            int copies=0;
            bool hold_ron=false;
            for(int j=0;j<n;++j) {
                auto y=rows+232*j;
                int i=int(y[0])-1;
                if((i!=h && (reach<0 || i!=reach)) || y[2]<=0 || y[22]<=0 || y[23]<=0) continue;
                if(i==h && y[3]==1) hold_ron=true;
                if(y[3]==1 && y[23]>quote.ron) quote.ron=int(y[23]);
                if(y[3]==2 && y[23]>quote.tsumo) quote.tsumo=int(y[23]);
                // Count red and plain copies once across the two actions.
                if(i==(reach>=0?reach:h) && y[3]==1) {
                    faces|=one<<((y[2]-1)%34);
                    copies+=int(y[22]);
                }
            }
            if(!hold_ron) tags|=1u<<NoRonHold;
            if(copies) tags|=1u<<((faces&(faces-1)) && copies>=5?Wide:Thin);
            int price=quote.ron>quote.tsumo?quote.ron:quote.tsumo;
            if(price>=80) tags|=1u<<HighValue;
            if(price>0 && price<=39) tags|=1u<<LowValue;
        } else if(sh<=.34f) {
            tags|=1u<<OneAway;
            // No win quote exists yet. Keep dora strata separate from prices.
            if(hands[57*h+56]>=2) tags|=1u<<DoraRich;
            if(!hands[57*h+56]) tags|=1u<<NoDora;
        } else tags|=1u<<Far;
        if(o.round==6 || o.round==7) {
            if(rank_at(o,o.turn,(o.dealer+16-o.round)%4)==3) {
                tags|=1u<<(o.round==6?South3Last:South4Last);
                if(wu_resident::overtake(o,quote)) tags|=1u<<Chase;
            } else tags|=1u<<Protect;
        }
        unsigned key=mix_review(seed^0x78c318e7u),draw=key%100;
        focus=draw<60?int(draw/15):draw<80?4+int((draw-60)/10):6;
        unsigned eligible=tags&63u;
        if(tags&(1u<<DoraRich)) eligible|=1u<<HighValue;
        if(tags&(1u<<NoDora)) eligible|=1u<<LowValue;
        offered|=tags;
        ++seen;
        unsigned id=mix_review(key^unsigned(v));
        unsigned priority=(id>>1)|(((eligible>>focus)&1u)<<31);
        int k=0;
        while(k<4 && top[k].root.version && top[k].priority>=priority) ++k;
        if(k==4) return;
        for(int j=3;j>k;--j) top[j]=top[j-1];
        top[k]={{v,Sacrifice,h,b,mix_review(id+61),mix_review(id+79)},reach,tags,priority};
        keep=1;
    }
};
// One extra late decision per hanchan. Separating rank and round prevents
// long repeats from winning the lottery just because they offer more turns.
enum StandingKind { ChaseFourth, SaveThird, ChaseFirst, ProtectFirst, RaiseValue, ChangeWait };
struct Standing {
    Root root;
    int actor,critic,seat,hand,gap,flags,retreat,support;
    unsigned priority;
};
struct StandingBank {
    // Keep v5 South buckets 0..7. West 1..4 have a separate row per rank.
    Standing top[24][2];
    unsigned seed;
    int west;
    static int rank_of(int b) { return b<8?b/2:(b-8)/4; }
    void observe(const Output& o,int hand,int v,int a,int actor,int critic,
                 const long long* x,const long long* rows,int n,const float* shape,
                 const float* risk,const wu_resident::Labels* labels,unsigned key,int& keep) {
        if(v<=0 || o.round<6 || o.round>11 || !(o.game&8) || o.kind!=Cut || o.n>28 ||
           (o.p[o.turn].flags&Reached) || x[11*a]!=1 || actor<0 || critic<0 ||
           actor>=o.n || critic>=o.n || x[11*actor]!=1 || x[11*critic]!=1) return;
        int s=o.turn,first=(o.dealer+16-o.round)%4,rank=rank_at(o,s,first);
        int gap=0;
        for(int j=0;j<4;++j)
            if(rank_at(o,j,first)==(rank==3?2:3))
                gap=rank==3?o.score[j]-o.score[s]:o.score[s]-o.score[j];
        int u=int(x[11*a+2])-1;
        if(u<0 || u>=14) return;
        // Compare legal live ron/tsumo projections, including direct-hit
        // thresholds and tie order. Never condition on the future wall.
        struct Quote { int ron,tsumo,copies; Bits waits; };
        Quote quotes[28]={};
        for(int j=0;j<n;++j) {
            auto y=rows+232*j;
            int i=int(y[0])-1;
            if(i<0 || i>=o.n || y[22]<=0 || y[2]<=0 || (y[3]!=1 && y[3]!=2)) continue;
            int& price=y[3]==1?quotes[i].ron:quotes[i].tsumo;
            if(y[23]>price) price=int(y[23]);
            if(y[3]==1) quotes[i].copies+=int(y[22]);
            quotes[i].waits|=one<<((y[2]+33)%34);
        }
        seed=mix_review(key^0xe4315a21u);
        unsigned id=mix_review(seed^unsigned(v));
        int cross[28]={};
        for(int i=0;i<o.n;++i) if(quotes[i].waits) {
            wu_resident::Route r={};
            r.ron=quotes[i].ron; r.tsumo=quotes[i].tsumo;
            cross[i]=wu_resident::overtake(o,r);
        }
        // Always keep an independent alternative, even if Q and Actor agree.
        // In non-last seats use both proactive and defensive contrasts.
        wu_resident::Pick attack,fold,value,wait;
        int twin=-1;
        for(int i=0;i<o.n;++i) {
            if(i==a || x[11*i]!=1) continue;
            int p=int(x[11*i+2])-1;
            if(p<0 || p>=14) continue;
            if(p==u && x[11*a+1] && x[11*i+1]==-x[11*a+1]) twin=i;
            bool same=o.choices[i].tile()/4==o.choices[a].tile()/4;
            if(same && o.choices[i].kind()==o.choices[a].kind()) continue;
            float sh=shape[6*p],outs=shape[6*p+4];
            int price=quotes[i].ron>quotes[i].tsumo?quotes[i].ron:quotes[i].tsumo;
            if(cross[i]&~cross[a]) value.consider(i,-price,-outs,risk[p]);
            if(quotes[i].waits && quotes[a].waits && quotes[i].waits!=quotes[a].waits)
                wait.consider(i,-price,-outs,risk[p]);
            if(!same && o.choices[i].kind()==Cut && risk[p]+.001f<risk[u])
                fold.consider(i,risk[p],sh,-outs);
            if(!same || cross[i]!=cross[a] || quotes[i].ron!=quotes[a].ron)
                attack.consider(i,sh,-outs,-price);
        }
        int kind=rank==3?ChaseFourth:rank==2?SaveThird:rank==1?ChaseFirst:ProtectFirst;
        int alt=attack.index;
        unsigned level=0;
        // The same tile with and without riichi isolates the cost of
        // commitment. Keep a different, lower-risk discard if one exists.
        // Hidden tenpai only stratifies positions, never ranks the actions.
        int flags=s==o.dealer?1:0,retreat=-1;
        bool defensive=false;
        if(rank<3) for(int j=0;j<3;++j) {
            auto& p=o.p[(s+j+1)%4];
            if(p.flags&Reached) continue;
            if(!p.closed()) flags|=32;
            if(labels && labels->players[j][0]==1) flags|=p.closed()?64:128;
        }
        if(rank<3 && twin>=0) {
            alt=twin;retreat=fold.index;
            int declared=x[11*a+1]>0?a:twin;
            flags|=8|(declared==a?256:0)|(quotes[declared].copies<=4?16:0);
            level=3+(gap<=39)+!!(flags&16)+!!(flags&32)+!!(flags&(64|128));
        } else if(rank<3 && fold.index>=0 && (rank!=1 || value.index<0 || (id&1))) {
            defensive=true;
            alt=fold.index;level=gap<=80?3:1;
            if(rank==2) level+=(gap<=39)+!!(flags&(64|128));
        } else if(value.index>=0) {
            alt=value.index;level=3;
            if(rank==3) kind=RaiseValue;
        } else if(wait.index>=0) {
            alt=wait.index;level=2;
            if(rank==3) kind=ChangeWait;
        } else if(rank==3 && quotes[a].waits && !cross[a] && o.dealer!=s && alt>=0 &&
                  shape[6*(x[11*alt+2]-1)]>shape[6*u]) {
            // Break a cheap tenpai only as a candidate. Do not declare it better.
            kind=RaiseValue;level=2;
        }
        if(alt<0) return;
        unsigned priority=(level<<28)|(id>>4);
        if(o.round>=8) west=1;
        auto& pair=top[o.round<8?2*rank+o.round-6:4*rank+o.round];
        int k=(!pair[0].root.version || priority>pair[0].priority)?0:1;
        if(k && pair[1].root.version && priority<=pair[1].priority) return;
        // Only for a retained position. Complement a retreat with an attack
        // (prefer a newly reachable rank), or an attack with a different
        // low-risk cut. The declaration pair keeps its cheaper escape.
        wu_resident::Pick support,escape;
        bool check=labels && !defensive && retreat<0 && mix_review(id+79)%10<3;
        bool exposed=false;
        for(int i=0;i<o.n;++i) {
            if(x[11*i]!=1) continue;
            int p=int(x[11*i+2])-1;
            if(p<0 || p>=14) continue;
            bool safe=check;
            if(check) for(int j=0;j<3;++j) {
                const auto* row=labels->players[j];
                safe&=row[0]==0 || (row[0]==1 && row[35+p]==0);
                exposed|=row[0]==1 && row[35+p]==1;
            }
            int face=o.choices[i].tile()/4;
            if(face==o.choices[a].tile()/4 || face==o.choices[alt].tile()/4) continue;
            float sh=shape[6*p],outs=shape[6*p+4];
            if(defensive) {
                int price=quotes[i].ron>quotes[i].tsumo?quotes[i].ron:quotes[i].tsumo;
                support.consider(i,(cross[i]&~cross[a])?-1:sh,-outs,-price);
            } else if(o.choices[i].kind()==Cut) {
                support.consider(i,risk[p],sh,-outs);
                if(safe) escape.consider(i,risk[p],sh,-outs);
            }
        }
        int extra=retreat>=0?retreat:support.index;
        if(exposed && escape.index>=0) {extra=escape.index;flags|=512;}
        if(defensive && extra>=0 && (cross[extra]&~cross[a])) flags|=1024;
        // Diagnostic flags only, after all action and priority decisions.
        // Keep leader coverage distinct from sampling incentives.
        if(rank==0) {
            float best=shape[6*u];
            for(int i=0;i<o.n;++i) if(x[11*i]==1) {
                int p=int(x[11*i+2])-1;
                if(p>=0 && p<14 && shape[6*p]<best) best=shape[6*p];
            }
            flags|=best<=0?2048:best<.5f?4096:8192;
            for(int j=0;j<4;++j)
                if(rank_at(o,j,first)==1 && o.score[s]-o.score[j]<=39) flags|=16384;
            if(defensive || retreat>=0) flags|=32768;
            // Did the actual pair include a low single ron retaining first
            // and an immediate escape? Never use this to prefer a deal-in.
            if(o.round==7 && labels) {
                bool cheap=false,avoid=false;
                for(int side=0;side<2;++side) {
                    int i=side?alt:a,p=int(x[11*i+2])-1;
                    if(o.choices[i].kind()!=Cut || p<0 || p>=14) continue;
                    int hits=0;
                    bool known=true,low=false;
                    for(int j=0;j<3;++j) {
                        const auto* row=labels->players[j];
                        if(row[0]==0) continue;
                        if(row[0]!=1 || row[35+p]<0) {known=false;break;}
                        if(row[35+p]==1) {
                            ++hits;
                            low=(s+j+1)%4!=o.dealer && row[49+p]>0 &&
                                row[49+p]<=39 && row[136+2*p]==0;
                        }
                    }
                    cheap|=known && hits==1 && low;
                    avoid|=known && !hits;
                }
                if(cheap && avoid) flags|=65536;
            }
        }
        if(!k) pair[1]=pair[0];
        pair[k]={{v,Types+2+2*Readings+Guards+kind,a,alt,id,mix_review(id+83)},
                 actor,critic,s,hand,gap,flags|(value.index==alt?2:0),retreat,extra,priority};
        keep=1;
    }
    void settle(const Output& o,int hand,int first) {
        // Half of seeds preferentially retain a fall from any non-last
        // position. Include losses to tsumo and draws, not only deal-ins.
        for(int b=0;b<(west?24:8);++b) {
            if(rank_of(b)==3) continue;
            for(auto& c:top[b]) {
                if(c.root.version && c.hand==hand && rank_at(o,c.seat,first)==3) {
                    c.flags|=4;
                    if(seed&1) c.priority|=1u<<31;
                }
            }
            if(top[b][1].priority>top[b][0].priority) {
                auto temp=top[b][1];top[b][1]=top[b][0];top[b][0]=temp;
            }
        }
    }
};
struct State {
    ResponseBank responses;
    CommitmentBank commitments;
    StandingBank standings;
    WaitBank waits;
    GuardBank guards;
    ReadingsBank readings;
    Threat recent[4][3];
    Declaration pending[4];
    Root ron[4],source;
    int ron_rank[4],source_length,source_tile,source_seat;
    int seats[4],nseat,decl[4],ndecl;
    int order[Types],ntypes,seen[Types],hands[Types-Abort];
    int hand, doubles, failed, yakuman_ron;
};
struct Result {
    Root threat,sacrifice,width,declaration,rare;
    // Preserve the existing report offsets. New counters follow the response bank.
    int seen[Pao],hands[Pao-Abort],doubles,failed;
    Root forecast;
    int admitted,control;
    Root guard;
    unsigned guard_mask,offered;
    Root wait_pair;
    int wait_seen,wait_matched;
    Root placement;
    int rank_bucket,rank_actor,rank_critic,rank_gap,rank_flags,rank_retreat;
    Commitment commitment;
    unsigned commitment_offered;
    int rank_support;
    int response_reach;
    unsigned response_tags,response_offered;
    int response_draw;
    int response_decisions[6];
    int pao_seen,pao_hands,pao_eligible;
    int yakuman_ron,extra[Types-YakumanSource][2];
};
static_assert(sizeof(Root)==24 && sizeof(State)<=12288 && sizeof(Result)==182*4);
struct Page { alignas(8) int row[3072]; };
struct Report { int row[182]; };
inline int below(Wall& rng,int n) {
    unsigned shift=32;
    for(int i=n;i;i>>=1) --shift;
    int x; do {x=int(rng.sample()>>shift);} while(x>=n);
    return x;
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
        if((flags&Split) && !(flags&PushFold) && r.go>=0) offer(Sacrifice,{v,0,r.go,r.fold});
        if(actor>=0 && critic>=0 && o.choices[actor].tile()/4!=o.choices[critic].tile()/4 &&
           risk[x[11*actor+2]-1]!=risk[x[11*critic+2]-1])
            offer(Disagree,{v,0,actor,critic});
    }
    // Read the exact public quotes supplied to the policy. Never test whether
    // a particular opponent actually has a pair or eventually wins.
    int pao_contrast(const Output& o,int a,const long long* x,const float* shape,
                     const float* quotes) {
        if(o.choices[a].kind()!=Cut) return -1;
        if(o.p[(o.turn+1)%4].n<2 && o.p[(o.turn+2)%4].n<2 &&
           o.p[(o.turn+3)%4].n<2) return -1;
        int pos=int(x[11*a+2])-1;
        if(pos<0 || pos>=14) return -1;
        auto exposed=[&](int p) {
            auto q=quotes+6*p;
            return q[0]>0 || q[2]>0 || q[4]>0;
        };
        bool risk=exposed(pos);
        wu_resident::Pick alt;
        for(int j=0;j<o.n;++j) {
            if(!x[11*j] || o.choices[j].kind()!=Cut) continue;
            int p=int(x[11*j+2])-1;
            if(p>=0 && p<14 && exposed(p)!=risk)
                alt.consider(j,shape[6*p],-shape[6*p+4]);
        }
        return alt.index;
    }
    // Public opportunities only. Use existing scored waits, never the actual
    // hidden replacement draw or the eventual ura. One bit per legal action.
    void yaku_pairs(const Output& o,int v,int a,const long long* x,
                    const long long* rows,int count,const float* shape,int& keep) {
        if(o.kind==Ron || o.kind==Tsumo) {
            const auto& w=o.wins[o.accepted];
            if(w.yakuman || w.han>=13) keep|=offer(YakumanWin,{v,0,a,1-a});
            else if(w.mask()&(Bits(3)<<5)) keep|=offer(LastTile,{v,0,a,1-a});
            return;
        }
        bool cut=o.kind==Cut,kan=o.kind>=Open && o.kind<=Added;
        if(!cut && (o.kind<Chi || o.kind>Added)) return;
        const auto& me=o.p[o.turn];
        if(cut && x[11*a+1] && (me.flags&First)) {
            for(int i=0;i<o.n;++i) if(i!=a && x[11*i] &&
                    o.choices[i].tile()==o.choices[a].tile()) {
                keep|=offer(DoubleReach,{v,0,a,i});break;
            }
        }
        Bits present[7]={};
        if(kan) {
            int quads=0;
            for(int i=0;i<me.n;++i) quads+=me.sets[i].kind()>=Open;
            if(quads==2) present[1]=(one<<o.n)-2;
        }
        for(int j=0;j<count;++j) {
            const auto* y=rows+232*j;
            if(!y[0]) break;
            if(y[0]>o.n || (y[3]!=1 && y[3]!=2) || y[22]<=0 || y[23]<=0) continue;
            Bits action=one<<(int(y[0])-1);
            // yaku_distance.TYPES + [26,27,30,31,32,33,4]
            if(y[52]) present[0]|=action;
            if(y[53]) present[1]|=action;
            if(y[56]) present[2]|=action;
            if(y[57]) present[3]|=action;
            if(y[58]) present[4]|=action;
            if(y[59]) present[5]|=action;
            if(kan && y[30]) present[6]|=action;
        }
        for(int k=0;k<7;++k) if(present[k]) {
            wu_resident::Pick alt;
            for(int i=0;i<o.n;++i) {
                if(i==a || !x[11*i] || !(((present[k]>>i)^(present[k]>>a))&1)) continue;
                if(cut) {
                    if(o.choices[i].kind()!=o.choices[a].kind() ||
                       o.choices[i].tile()/4==o.choices[a].tile()/4) continue;
                    int p=int(x[11*i+2])-1;
                    if(p>=0 && p<14) alt.consider(i,shape[6*p],-shape[6*p+4]);
                } else if(!a || !i) alt.consider(i,0,0);
            }
            if(alt.index>=0) keep|=offer(k==6?Replacement:ThreeTriplets+k,{v,0,a,alt.index});
        }
    }
    void observe(const Table& t,const Review& r,const wu_select::Pick& pick,
                 int a,int actor,int critic,const long long* x,const long long* outcomes,
                 int count,const float* shape,const float* risk,const wu_resident::Labels* labels,
                 const int* config,const Prediction* prediction,const wu_resident::RonFamilies* yaku,
                 const unsigned char* safety,const long long* hands,const float* pao,int& keep) {
        const Output& o=t.o;
        int s=o.turn,v=pick.tag==8?-o.version:o.version;
        reserve(pick,v);
        bool cut=o.kind==Cut;
        if((flags&Defense) && cut) defense(s,o,v,a,r,actor,critic,x,risk,keep);
        if(o.n<2) return;
        if((flags&PushFold) && cut && risk)
            st.responses.observe(o,v,x,outcomes,count,shape,risk,safety,hands,a,
                                 unsigned(config[8+lanes+lane]),keep);
        if((flags&Standings) && risk)
            st.standings.observe(o,st.hand,v,a,actor,critic,x,outcomes,count,shape,risk,labels,
                                  unsigned(config[8+lanes+lane]),keep);
        if((flags&Cover) && cut && prediction && labels && risk && yaku) {
            st.guards.key=mix_review(unsigned(config[8+lanes+lane])^0xa36495d7u);
            st.guards.observe(o,v,a,x,shape,risk,*labels,*prediction,*yaku,keep);
        }
        if((flags&Predict) && cut && prediction && labels && risk) {
            st.readings.key=mix_review(unsigned(config[8+lanes+lane]));
            unsigned draw=mix_review(st.readings.key^0x73656564u)>>8;
            st.readings.admitted=draw < unsigned(config[8+2*lanes]);
            if(st.readings.admitted) st.readings.observe(t,v,a,x,shape,risk,*labels,*prediction,keep);
        }
        int pos=int(x[11*a+2])-1;
        if((flags&Tactics) && x[a*11]==1) {
            if((flags&CompareWaits) && cut && pos>=0 && pos<14 && shape[6*pos+2])
                st.waits.observe(o,v,a,x,outcomes,count,unsigned(config[8+lanes+lane]),keep);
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
                    if((flags&Standings) && (flags&Split))
                        st.commitments.observe(st.pending[s],o,x,shape,risk,labels,
                                               unsigned(config[8+lanes+lane]),outcomes,count);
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
        yaku_pairs(o,v,a,x,outcomes,count,shape,keep);
        if(o.kind==Nine) {
            const auto& me=o.p[s];
            Bits faces=0;
            for(int i=0;i<me.size;++i) faces|=one<<(me.hand[i]/4);
            int kinds=0;
            for(Bits f=faces&wt::orphans;f;f&=f-1) ++kinds;
            keep|=offer(kinds>=10?AbortTen:Abort,{v,0,a,1-a});
        }
        else if(o.kind==Ron && a) {
            st.ron[s]={v,0,a,0};
            st.ron_rank[s]=rank_at(o,s,(o.dealer+16-o.round)%4);
            keep=1;
        } else {
            if((o.kind==Closed || o.kind==Added) && a) {
                st.source={v,0,a,0};st.source_length=t.length+1;
                st.source_tile=o.choices[a].tile(3);st.source_seat=s;keep=1;
            }
            if(cut && labels && pos>=0 && pos<14) {
                int hits=0;
                for(int j=0;j<3;++j) hits+=labels->players[j][35+pos]==1;
                // Ura is unknown here. Retain single ron sources too, but
                // admit them only after a confirmed yakuman settlement.
                if(hits) {
                    wu_resident::Pick alt;
                    for(int j=0;j<o.n;++j) if(o.choices[j].kind()==Cut && x[11*j] &&
                           o.choices[j].tile()/4!=o.choices[a].tile()/4) {
                        int p=int(x[j*11+2])-1;
                        if(p<0 || p>=14) continue;
                        bool exposed=false;
                        for(int l=0;l<3;++l) exposed|=labels->players[l][35+p]==1;
                        alt.consider(j,exposed,shape[6*p],-shape[6*p+4]);
                    }
                    if(alt.index>=0) {
                        st.source={v,0,a,alt.index};st.source_length=t.length+1;
                        st.source_tile=o.choices[a].tile();st.source_seat=s;keep=1;
                    }
                }
            }
            if(r.rare) keep|=offer(Potential+r.rare-1,{v,0,a,r.alt});
            if(cut && pao) {
                int alt=pao_contrast(o,a,x,shape,pao);
                if(alt>=0) keep|=offer(Pao,{v,0,a,alt});
            }
        }
    }
    void settle(const Table& t,const int* flat) {
        const Output& o=t.o;
        int wins=o.result==8?o.accepted:0,won=0,from=0;
        for(int j=0;j<wins;++j) {
            auto& w=o.wins[j];won|=1<<w.seat;
            if(w.source!=w.seat) from|=1<<w.source;
        }
        if(flags&Predict) st.readings.settle(t,wins);
        const int first=(o.dealer+16-o.round)%4;
        if(flags&Standings) st.standings.settle(o,st.hand,first);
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
            if((flags&Standings) && (flags&Split))
                st.commitments.settle(d,k,s,t.length,won,from);
        }
        st.ndecl=0;
        if(flags&Rare) {
            bool yakuman=false;
            for(int j=0;j<wins;++j)
                yakuman|=o.wins[j].source!=o.wins[j].seat && o.wins[j].limit==5;
            st.yakuman_ron+=yakuman;
            st.doubles+=wins==2;
            if((yakuman || wins==2) && st.source.version && st.source_length==t.length &&
               st.source_seat==o.wins[0].source && st.source_tile==o.tile)
                offer(yakuman?YakumanSource:DoubleSource,st.source);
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
        if(k>=ThreeTriplets) return 4;
        return k<FlatEnd || k==YakumanSource?0:k<Potential?1:k<Weak?2:3;
    }
    Root rare_hand(int k,int count) {
        int h=below(stream(Abort),count);
        for(int i=0;i<st.hand;++i) if(available(k,i) && !h--) return select(k,i);
        st.failed=3;return {};
    }
    Root unusual(Result& out,int pao_rate) {
        int kinds[Types-Abort]={},groups[5]={},ids[Types-Abort],n=0;
        double weights[Types-Abort];
        bool weak=false;
        for(int h=0;h<st.hand;++h) {
            int found=0;
            for(int j=0;j<st.ntypes;++j) {
                int k=st.order[j];
                if(k>=Abort && available(k,h)) {
                    ++kinds[k-Abort];
                    if(k==Pao || k==Abort || k==AbortTen) continue;
                    found|=1<<family(k);
                    if(k>=Weak && k<Sparse) weak=true;
                }
            }
            for(int g=0;g<5;++g) groups[g]+=(found>>g)&1;
        }
        auto& gen=stream(Abort);
        // Only confirmed yakuman / double ron events belong to tier zero.
        // Check eligibility after earlier PRISM slots have reserved their roots.
        if(!groups[0]) {
            if(kinds[AbortTen-Abort]) return rare_hand(AbortTen,kinds[AbortTen-Abort]);
            if(kinds[Pao-Abort]) {
                out.pao_eligible=1;
                if(wu_select::uniform(gen)*16777216.0<pao_rate)
                    return rare_hand(Pao,kinds[Pao-Abort]);
            }
            if(kinds[0]) return rare_hand(Abort,kinds[0]);
        }
        kinds[0]=kinds[AbortTen-Abort]=kinds[Pao-Abort]=0;
        int mask=0;
        for(int j=0;j<st.ntypes;++j) {
            int k=st.order[j];
            if(k<Abort || !kinds[k-Abort]) continue;
            int g=family(k);
            if(groups[4] && g!=4 && !groups[0]) continue;
            if(mask>>g&1) continue;
            mask|=1<<g;ids[n]=g;weights[n++]=1./sqrt(double(groups[g]));
        }
        if(!n) return {};
        int g=groups[0]?0:weighted(gen,ids,weights,n);
        n=0;
        for(int j=0;j<st.ntypes;++j) {
            int k=st.order[j];
            if(k>=Abort && family(k)==g && kinds[k-Abort] && !(weak && k>=Sparse && k<Pao)) {
                ids[n]=k;weights[n++]=1./sqrt(double(kinds[k-Abort]));
            }
        }
        int k=weighted(gen,ids,weights,n);
        return rare_hand(k,kinds[k-Abort]);
    }
    void resolve(Result& out,int pao_rate) {
        if(flags&PushFold) {
            // Reserve before outcome-based threat reviews. Reuse the old slot.
            auto& r=st.responses;
            for(int j=0;j<6;++j) out.response_decisions[j]=r.decisions[j];
            out.response_offered=r.offered;
            st.seen[Sacrifice]=r.seen;
            for(auto& c:r.top) if(!blocked(c.root.version)) {
                out.sacrifice=c.root;
                out.response_reach=c.reach;
                out.response_tags=c.tags;
                out.response_draw=r.focus==6?6:(c.priority>>31?r.focus:7);
                Root* u=used(); ++u->version;u[u->version]=c.root;
                break;
            }
        }
        out.threat=category(Drop,Sacrifice);
        if((flags&Split) && !(flags&PushFold) && available(Sacrifice)) out.sacrifice=select(Sacrifice);
        if((flags&Split) && available(Width)) out.width=select(Width);
        out.declaration=category(Quiet,(flags&Split)?Width:Revive);
        if(flags&Rare) out.rare=unusual(out,pao_rate);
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
        for(int k=0;k<Pao;++k) out.seen[k]=st.seen[k];
        for(int k=Abort;k<Pao;++k) out.hands[k-Abort]=st.hands[k-Abort];
        out.pao_seen=st.seen[Pao];out.pao_hands=st.hands[Pao-Abort];
        out.yakuman_ron=st.yakuman_ron;
        for(int k=YakumanSource;k<Types;++k) {
            out.extra[k-YakumanSource][0]=st.seen[k];
            out.extra[k-YakumanSource][1]=st.hands[k-Abort];
        }
        out.doubles=st.doubles;out.failed=st.failed;
        if((flags&Predict) && st.readings.admitted) {
            auto& reads=st.readings;
            out.admitted=1; out.control=reads.control();
            unsigned best=0;
            for(int k=0;k<Readings;++k) for(int j=0;j<2;++j) {
                Root r=reads.top[k][j].root;
                if(blocked(r.version) || r.version==out.width.version) continue;
                unsigned priority=mix_review(reads.key+unsigned(k)*0x9e3779b9u);
                if(!out.forecast.version || priority>best) {out.forecast=r;best=priority;}
                break;
            }
        }
        if(flags&Cover) {
            // Independent seed lottery over available strata. Reserve some
            // seeds for no-genbutsu cases and clean pushes when available.
            auto& bank=st.guards;
            unsigned best=0,draw=mix_review(bank.key)%10;
            for(int k=0;k<Guards;++k) for(int j=0;j<2;++j) {
                auto& s=bank.top[k][j];
                int v=s.root.version;
                if(blocked(v) || v==out.width.version || v==out.forecast.version) continue;
                out.offered|=1u<<k;
                unsigned rank=mix_review(bank.key+unsigned(k)*0x9e3779b9u)>>2;
                if((draw<3 && k<=NoSafeFar) || (draw==3 && k==CleanPush)) rank|=1u<<31;
                else if(k!=CleanPush) rank|=1u<<30;
                if(!out.guard.version || rank>best) {
                    best=rank; out.guard=s.root; out.guard_mask=s.mask;
                }
                break;
            }
        }
        if(flags&CompareWaits) {
            out.wait_seen=st.waits.seen;
            for(auto& entry:st.waits.top) {
                int v=entry.root.version;
                if(blocked(v) || v==out.width.version || v==out.forecast.version ||
                   v==out.guard.version) continue;
                out.wait_pair=entry.root;
                out.wait_matched=int(entry.priority>>30);
                break;
            }
        }
        if(flags&Standings) {
            auto& bank=st.standings;
            // Last/third/second/first: 40/40/10/10. Prefer S4 on 60%
            // of each rank's draws. A fall in a different rank must not
            // displace the requested rank when it is available.
            unsigned draw=mix_review(bank.seed+41)%100;
            int wanted=draw<40?3:draw<80?2:draw<90?1:0;
            // Prefer West on half the seeds within a rank. Long extensions
            // cannot take more slots or crowd out all South decisions.
            bool prefer_west=mix_review(bank.seed^0x3af7b589u)&1;
            unsigned best=0;
            for(int b=0;b<(bank.west?24:8);++b) for(auto& c:bank.top[b]) {
                int v=c.root.version;
                if(blocked(v) || v==out.width.version || v==out.forecast.version ||
                   v==out.guard.version || v==out.wait_pair.version) continue;
                unsigned p=mix_review(bank.seed+unsigned(b))>>5;
                int rank=StandingBank::rank_of(b);
                if(b==2*wanted+int(draw%10<6)) p|=1u<<27;
                if(draw>=40 && (bank.seed&1) && (c.flags&4)) p|=1u<<28;
                if((b>=8)==prefer_west) p|=1u<<29;
                if(rank==wanted) p|=1u<<30;
                if((rank==3)==(wanted==3)) p|=1u<<31;
                if(!out.placement.version || p>best) {
                    best=p;out.placement=c.root;out.rank_bucket=b;
                    out.rank_actor=c.actor;out.rank_critic=c.critic;
                    out.rank_gap=c.gap;out.rank_flags=c.flags;
                    out.rank_retreat=c.retreat;
                    out.rank_support=c.support;
                }
                break;
            }
            // Half the seeds request the original risk/outcome cases.
            // Each new family has 10%, independent of its number of tags.
            // Fall back to any represented case without taking another slot.
            auto& review=st.commitments;
            out.commitment_offered=review.offered;
            unsigned case_draw=mix_review(review.key^0x312aee76u)%10;
            unsigned preferred=case_draw<5?0:case_draw-4;
            unsigned priority=0;
            if(out.declaration.version) for(int j=0;j<CommitmentCases;++j) {
                for(auto& c:review.top[j]) {
                    int v=c.choice.version;
                    if(!v) break;
                    if((v!=out.declaration.version && blocked(v)) ||
                       v==out.width.version || v==out.forecast.version ||
                       v==out.guard.version || v==out.wait_pair.version ||
                       v==out.placement.version) continue;
                    unsigned family=j<FirstValue?0:j<WideReach?1:j<SmallGain?2:
                                    j<ReachSouth3?3:j<HeldThenReach?4:5;
                    unsigned p=mix_review(review.key+0x9e3779b9u*unsigned(j+1))>>1;
                    if(family==preferred) p|=1u<<31;
                    if(!out.commitment.version || p>priority) {
                        priority=p;out.commitment=c.choice;
                    }
                    break;
                }
            }
        }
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
    const wu_resident::Labels* labels,const long long* actions,const long long* best,const wu_special::Prediction* prediction,
    const wu_resident::RonFamilies* yaku,const unsigned char* safety,const long long* hands,const float* situation,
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
        (fields&1)?risk+14*i:nullptr,(fields&2)?labels+i:nullptr,config,(fields&4)?prediction+i:nullptr,(fields&8)?yaku+i:nullptr,
        (config[0]&PushFold)?safety+i*42:nullptr,(config[0]&PushFold)?hands+i*57*width:nullptr,
        config[9+2*lanes]?situation+98*i+14:nullptr,keep[i]);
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
    if(i>=pending) b.resolve(*reinterpret_cast<Result*>(reports+i-pending),config[9+2*lanes]);
#ifndef __CUDACC_RTC__
    }
#endif
}
