// Persistent four-seat WU state machine. No pointers inside a row: a row and
// its unread wall are enough to resume any decision, including simultaneous ron.
// Only Output leaves the device. Its hidden seats are for supervision only.
namespace wu_table {
using wt::Bits;
using wt::one;
using wu_turn::bits;
using wu_turn::Board;
using wu_turn::After;
enum Kind {Pass,Cut,Reach,Tsumo,Ron,Chi,Pon,Open,Closed,Added,Nine,Deposit,
           Draw,Indicator,Exhaust,FourReach,FourWinds,FourKan};
enum Flag {Drawn=1,First=2,Reached=4,Twice=8,OneShot=16,Temp=32,Locked=64,
           Rinshan=128,Delayed=256,Declaring=512};
struct Option {
    int code; unsigned int tiles;
    int kind() const {return code&15;}
    int source() const {return (code>>4)&3;}
    int called() const {return (code>>6)-1;}
    int tile(int i=0) const {return (tiles>>(8*i))&255;}
};
inline Option option(int k,int card,int s=0,int called=-1) {
    return {k+16*s+64*(called+1),unsigned(card)};
}
inline Option meld(int k,int source,int called,const int* tiles) {
    Option x=option(k,tiles[0],source,called);
    for(int j=1;j<(k<=Pon?3:4);++j) x.tiles|=unsigned(tiles[j])<<(8*j);
    return x;
}
struct Player {
    int size,hand[14],wait[2],flags,liable,n;
    Option sets[4];
    bool closed() const {
        for(int j=0;j<n;++j) if(sets[j].kind()!=Closed) return false;
        return true;
    }
};
struct Win {
    int seat,source,fu,han,dora,red;
    unsigned int lo,hi;
    int yakuman,ends,limit,ura,delta[4];
    Bits mask() const {return lo|(Bits(hi)<<32);}
};
struct Output {
    int round,dealer,honba,sticks,score[4],cursor,live,kans,ndora,dora[5];
    int turn,kind,n,source,tile,accepted,result,end,game,soul,nagashi;
    int drawn,calls,points[4],rank[4],version,error;
    Player p[4];
    Option choices[53];
    Win wins[3];
};
struct Event { int kind,seat,start,count; };
struct Table {
    Output o;
    int river[4][2],first[4],banned[2],nq,next,no,rob;
    Event queue[20];
    Option options[64];
    int before_call;
    int length, reserved[10];
    // Per-hand public events, including the claimed discard and its meld.
    // Upper bits hold seat and tsumogiri, leaving the physical Option intact.
    Option history[128];

    void reset_queue() { nq=next=no=rob=0; }
    void push(int k,int s) {
        if(nq>=20) {o.error=1;return;}
        queue[nq++]={k,s,no,0};
    }
    void append(Option a) {
        if(!nq || no>=64 || queue[nq-1].count>=52) {o.error=2;return;}
        options[no++]=a; ++queue[nq-1].count;
    }
};
static_assert(sizeof(Output)==306*4);
static_assert(sizeof(Table)==800*4);
inline void store(int* pair,Bits b) { pair[0]=b&131071;pair[1]=b>>17; }
inline void hand(Player& p,const int* tiles,int n) {
    p.size=n;
    for(int i=0;i<n;++i) p.hand[i]=tiles[i];
}
inline bool ends(const Output& o,int old,bool repeat,int round,const int* delta=nullptr) {
    int top=0,limit=(o.game&8)?8:4,high=0;
    for(int i=0;i<4;++i) {
        int v=o.score[i]+(delta?delta[i]:0);
        if(v<0) return true;
        if(v>high) {top=i;high=v;}
    }
    return round>=limit+4 || (high>=300 &&
           (repeat ? (round>=limit-1 && top==old) : round>=limit));
}
inline void finish(Output& o,bool repeat,bool abort=false) {
    int old=o.dealer;
    if(!repeat) { ++o.round; o.dealer=(old+1)%4; }
    o.honba=repeat || o.result!=8 ? o.honba+1 : 0;
    o.end=!abort && ends(o,old,repeat,o.round);
    if(!o.end) return;
    int start=(o.dealer-o.round+16)%4;
    for(int i=0;i<4;++i) {
        int rank=0;
        for(int j=0;j<4;++j) rank+=o.score[j]>o.score[i] ||
            (o.score[j]==o.score[i] && (j-start+4)%4<(i-start+4)%4);
        o.rank[i]=rank;
        o.points[i]=o.score[i]-(o.soul?250:300)+(rank?0:10*o.sticks+(o.soul?0:200));
    }
}
inline void end_draw(Output& o,int reason) {
    o.result=reason;
    if(reason>=3) {finish(o,true,true);return;}
    int n=0;
    for(int s=0;s<4;++s) n+=bits(o.p[s].wait)!=0;
    if(o.nagashi) {
        o.result=2;
        for(int i=0;i<4;++i) if((o.nagashi>>i)&1)
            for(int j=0;j<4;++j) if(i!=j) {
                int k=i==o.dealer || j==o.dealer ? 40:20;
                o.score[i]+=k;o.score[j]-=k;
            }
    } else if(n && n<4) {
        for(int i=0;i<4;++i) o.score[i]+=bits(o.p[i].wait)?30/n:-30/(4-n);
    }
    finish(o,bits(o.p[o.dealer].wait)!=0);
}

inline void winner(const Output& o,const Win& w,wu_turn::Winner& a) {
    a.seat=w.seat;a.source=w.source;a.han=w.han;a.fu=w.fu;a.yakuman=w.yakuman;
    a.liable=o.p[w.seat].liable;
    a.split=o.soul?8000*int((w.mask()>>39&1)+2*(w.mask()>>49&1)):-1;
}

// Share the decompositions and intrinsic yaku with visible quotes. Here the
// physical winning tile, actual round flags and indicator order are known.
// Ura is read only in settle(), after the final response.
inline bool quote_win(Output& o,int seat,int source,int rob,int before_call) {
    auto& p=o.p[seat];
    int f=o.tile/4;
    if(!(bits(p.wait)&(one<<f))) return false;
    bool tsumo=source==seat;
    wt::Hand h={};
    h.seat=(seat-o.dealer+4)%4; h.round=o.round/4;
    h.simple=!(o.game&4)||p.closed(); h.double_yakuman=o.soul;
    int red=0;
    for(int j=0;j<p.size+!tsumo;++j) {
        int z=j==p.size?o.tile:p.hand[j];
        ++h.h[z/4]; red+=z==16||z==52||z==88;
    }
    for(int j=0;j<p.n;++j) {
        auto a=p.sets[j];
        h.meld[h.nm++]=(a.kind()==Chi?78:a.kind()==Pon?75:79)+
            (a.tile()/4)*128+(a.kind()==Closed?0:8192);
        for(int k=0;k<(a.kind()<=Pon?3:4);++k) {
            int z=a.tile(k);
            ++h.fixed[z/4]; red+=z==16||z==52||z==88;
        }
    }
    if(o.game&2) red=0;
    int dora=0;
    for(int j=0;j<o.ndora;++j) {
        int d=wu::dora(o.dora[j]); dora+=h.h[d]+h.fixed[d];
    }
    --h.h[f];
    Bits scores[2]={};
    bool heavenly=tsumo && (p.flags&First);
    wt::preview(h,h.h,f,scores,heavenly);
    Bits x=scores[tsumo], mask=x&((one<<52)-1);
    int han=x>>58,fu=(x>>52&63)*5;
    bool yakuman=(mask>>37)!=0 || heavenly;
    if(yakuman) {
        mask&=~((one<<37)-1);
        if(heavenly) {
            mask|=one<<(seat==o.dealer?37:38);
            if(o.soul && seat==o.dealer) {
                Bits upgrade=mask&((one<<40)|(one<<45)|(one<<47));
                mask=(mask^upgrade)|(upgrade<<1);
            }
        }
        han=0;red=dora=0;
        for(int k=37;k<52;++k) if((mask>>k)&1)
            han+=o.soul && (k==41||k==46||k==48||k==49)?26:13;
    } else {
        if(p.flags&Reached) {
            if(p.flags&Twice) {mask|=one<<21;han+=2;}
            else {mask|=one<<1;++han;}
            if((p.flags&OneShot) || (rob && (before_call&(1<<seat)))) {
                mask|=one<<2;++han;
            }
        }
        if(rob) {mask|=one<<3;++han;}
        bool replacement=tsumo && (p.flags&Rinshan);
        if(replacement) {mask|=one<<4;++han;}
        if(!o.live && !replacement) {mask|=one<<(tsumo?5:6);++han;}
        if(!han) return false;
        if(dora) mask|=one<<52;
        if(red) mask|=one<<54;
        han+=dora+red;
    }
    if(rob==Closed && !(mask&(one<<47))) return false;
    if(o.accepted>=3) {o.error=3;return false;}
    auto& w=o.wins[o.accepted];
    w.seat=seat;w.source=source;w.fu=fu;w.han=han;w.red=red;w.dora=dora;
    w.lo=unsigned(mask);w.hi=unsigned(mask>>32);w.yakuman=yakuman;
    // Public single-winner projection, including deposits and liability.
    // The wall is deliberately unavailable while a response is pending.
    Board b={};After r={};
    b.wins=1;b.dealer=o.dealer;b.sticks=o.sticks;b.honba=o.honba;
    winner(o,w,b.winners[0]);
    wu_turn::settle(b,r);
    if(!r.valid) {o.error=18;return false;}
    for(int s=0;s<4;++s) w.delta[s]=r.winners[0].delta[s];
    w.ends=ends(o,o.dealer,seat==o.dealer,o.round+(seat!=o.dealer),w.delta);
    return true;
}
inline bool winning(Table& t,int seat,int source) {
    return quote_win(t.o,seat,source,t.rob,t.before_call);
}
inline void settle(Output& o,const int* wall) {
    if(o.accepted==3 && !o.soul) {end_draw(o,7);return;}
    Board b={};
    b.wins=o.accepted;b.dealer=o.dealer;b.sticks=o.sticks;b.honba=o.honba;
    b.nura=o.ndora;
    if(o.cursor+b.nura>136) {o.error=4;return;}
    for(int j=0;j<b.nura;++j) b.ura[j]=wall[o.cursor+j];
    bool dealer=false;
    for(int j=0;j<b.wins;++j) {
        auto& w=o.wins[j];auto& a=b.winners[j];auto& p=o.p[w.seat];
        winner(o,w,a);
        dealer|=w.seat==o.dealer;
        if((p.flags&Reached) && !w.yakuman) {
            for(int i=0;i<p.size;++i) a.tiles[a.count++]=p.hand[i];
            if(w.seat!=w.source) a.tiles[a.count++]=o.tile;
            else --p.size; // match the settlement view after ura accounting
            for(int i=0;i<p.n;++i) if(p.sets[i].kind()==Closed)
                for(int k=0;k<4;++k) a.tiles[a.count++]=p.sets[i].tile(k);
        }
    }
    After r={};
    wu_turn::settle(b,r);
    if(!r.valid) {o.error=5;return;}
    for(int j=0;j<b.wins;++j) {
        auto& w=o.wins[j];auto& a=r.winners[j];
        w.ura=a.ura;w.limit=a.limit;
        for(int s=0;s<4;++s) {w.delta[s]=a.delta[s];o.score[s]+=a.delta[s];}
    }
    o.sticks=0;o.result=8;
    finish(o,dealer);
}
inline void packet(const Table& t,int seat,Board& b) {
    const auto& o=t.o;
    b.live=o.live;b.kans=o.kans;b.seat=seat;b.dealer=o.dealer;
    b.first_cut=!!(o.p[seat].flags&First);
    b.drawn=!!(o.p[seat].flags&Drawn);
    b.river[0]=t.river[seat][0]; b.river[1]=t.river[seat][1];
    for(int i=0;i<4;++i) {
        int s=(seat+i)%4;const auto& p=o.p[s];
        if(p.flags&Reached) b.reached|=1<<i;
        if(p.flags&Temp) b.temporary|=1<<i;
        if(p.flags&Locked) b.permanent|=1<<i;
        b.waits[i][0]=p.wait[0]; b.waits[i][1]=p.wait[1];
        b.size[i]=p.size;
        for(int j=0;j<p.size;++j) b.hand[i][j]=p.hand[j];
        if(i) b.river_first[i-1]=t.first[s];
        if(o.kans==4) for(int j=0;j<p.n;++j) b.quads[i]+=p.sets[j].kind()>=Open;
    }
    b.blocked=b.permanent|b.temporary;
}
inline void discard(Table& t,Option a) {
    auto& o=t.o; int s=o.turn;
    auto& p=o.p[s];
    Board b={}; After r={};
    packet(t,s,b);
    b.kind=1;b.tile=a.tile();b.declaring=a.kind()==Reach;
    wu_turn::discard(b,r);
    if(!r.valid) {o.error=6;return;}
    wu_turn::discard_events(b,r);
    if(b.declaring) p.flags|=Reached|Declaring|((p.flags&First)?Twice:0);
    p.flags &= ~(First|Drawn|OneShot|Delayed|Rinshan);
    hand(p,r.hand,p.size-1);
    store(p.wait,bits(r.waits));
    int f=b.tile/4;
    if(t.first[s]<0) t.first[s]=f;
    store(t.river[s],bits(t.river[s])|(one<<f));
    if(!wt::outside(f)) o.nagashi&=~(1<<s);
    o.source=s;o.tile=b.tile;
    for(int i=0;i<4;++i) {
        auto& q=o.p[(s+i)%4];
        q.flags&=~(Locked|Temp);
        if(r.permanent&(1<<i)) q.flags|=Locked;
        if(r.temporary&(1<<i)) q.flags|=Temp;
    }
    t.reset_queue();
    for(int j=0;j<10;++j) {
        int ev=r.events[j];
        if(ev==10) {t.push(Draw,(s+1)%4);return;}
        if(ev<=3) t.push(Ron,(s+ev)%4);
        else if(ev==4) t.push(Deposit,s);
        else if(ev<=7) t.push(FourReach+ev-5,s);
        else if(ev==8) t.push(Exhaust,s);
        else if(ev==9) for(int k=0;k<r.count;++k) {
            const auto& c=r.claims[k];
            if(!k || c.kind!=r.claims[k-1].kind || c.seat!=r.claims[k-1].seat)
                t.push(c.kind,(s+c.seat)%4);
            t.append(meld(c.kind,s,c.called,c.tiles));
        }
    }
    o.error=7;
}
inline void draw(Table& t,int seat,const int* wall) {
    auto& o=t.o;
    auto& p=o.p[seat];
    if(o.cursor>=136 || !o.live || p.size>=14) {o.error=8;return;}
    Board b={};After r={};
    b.kind=2;b.live=o.live;b.kans=o.kans;b.next=0;
    b.reached=!!(p.flags&Reached);b.closed=p.closed();b.points=o.score[seat];
    b.first=!!(p.flags&First); b.size[0]=p.size;
    for(int i=0;i<p.size;++i) b.hand[0][i]=p.hand[i];
    b.waits[0][0]=p.wait[0]; b.waits[0][1]=p.wait[1];
    for(int i=0;i<p.n;++i) if(p.sets[i].kind()==Pon)
        b.pon[b.npon++]=p.sets[i].tile()/4;
    b.wall[0]=wall[o.cursor++];
    wu_turn::advance(b,r);
    if(!r.valid) {o.error=9;return;}
    o.drawn=1;
    --o.live; o.tile=b.wall[0]; o.source=seat;
    p.hand[p.size++]=o.tile;p.flags|=Drawn;
    t.reset_queue();
    t.banned[0]=t.banned[1]=0;
    if(r.tsumo) t.push(Tsumo,seat);
    if(r.nine) t.push(Nine,seat);
    Bits kans=bits(r.ankan);
    if(kans) {
        t.push(Closed,seat);
        for(int f=0;f<34;++f) if((kans>>f)&1) {
            int tiles[]={4*f,4*f+1,4*f+2,4*f+3};
            t.append(meld(Closed,seat,-1,tiles));
        }
    }
    if(r.added) {
        t.push(Added,seat);
        int added=r.added;
        for(int j=0;j<p.n;++j) if(p.sets[j].kind()==Pon) {
            auto m=p.sets[j];
            int i=(added&15)-1;added>>=4;
            if(i<0) continue;
            m.code+=Added-Pon; m.tiles|=unsigned(p.hand[i])<<24;
            t.append(m);
        }
    }
    if(p.flags&Delayed) t.push(Indicator,seat);
    t.push(Cut,seat);
}
inline void call(Table& t,Option a) {
    auto& o=t.o;
    int s=o.turn,k=a.kind(),source=a.source();
    auto& p=o.p[s];
    Board b={};After r={};
    packet(t,s,b);
    b.kind=k;b.next=-1;b.called=a.called();
    for(int i=0;i<4;++i) b.tiles[i]=a.tile(i);
    wu_turn::advance(b,r);
    if(!r.valid) {o.error=10;return;}
    bool previous=p.flags&Delayed;
    t.reset_queue();
    hand(p,r.held,r.nheld);
    if(k==Added) {
        int j=0;
        while(j<p.n && (p.sets[j].kind()!=Pon || p.sets[j].tile()!=a.tile())) ++j;
        if(j==p.n) {o.error=11;return;}
        for(;j+1<p.n;++j) p.sets[j]=p.sets[j+1];
        --p.n;
    }
    if(p.n>=4) {o.error=12;return;}
    p.sets[p.n++]=a;
    o.source=s; o.tile=a.tile(k<=Pon?2:3);o.calls=1;
    if(k<=Open) {
        o.nagashi&=~(1<<source);
        if(a.tile()/4>=27) {
            Bits m=0;
            for(int j=0;j<p.n;++j) m|=one<<(p.sets[j].tile()/4);
            if(a.tile()/4>=31 ? (m>>31)==7 : (m>>27&15)==15) p.liable=source;
        }
    }
    t.before_call=0;
    for(int i=0;i<4;++i) {
        if(o.p[i].flags&OneShot) t.before_call|=1<<i;
        o.p[i].flags&=~(First|OneShot);
    }
    p.flags&=~(Drawn|Delayed);
    if(k<=Pon) {
        t.banned[0]=r.forbidden[0];t.banned[1]=r.forbidden[1];
        t.push(Cut,s);return;
    }
    ++o.kans;p.flags|=Rinshan;
    if(k!=Closed) p.flags|=Delayed;
    if(!(p.flags&Reached)) {
        store(p.wait,bits(r.waits));
        p.flags=(p.flags&~Locked)|(r.furiten?Locked:0);
    }
    if(k==Added || (k==Closed && o.soul && wt::outside(o.tile/4))) {
        t.rob=k;
        for(int i=1;i<4;++i) {
            int j=(s+i)%4;
            auto& q=o.p[j];
            if(!(bits(q.wait)&(one<<(o.tile/4)))) continue;
            if(k==Closed) {
                bool kokushi=q.size==13;
                for(int l=0;l<q.size;++l) kokushi&=wt::outside(q.hand[l]/4);
                if(!kokushi || (q.flags&(Temp|Locked))) continue;
            }
            if(!(q.flags&(Temp|Locked))) t.push(Ron,j);
            q.flags|=q.flags&Reached?Locked:Temp;
        }
    }
    if(previous) t.push(Indicator,s);
    if(k==Closed) t.push(Indicator,s);
    t.push(Draw,s);
}
inline void next_offer(Table& t,const int* wall) {
    auto& o=t.o;
    while(!o.error && !o.result) {
        if(t.next>=t.nq) {o.error=13;return;}
        Event e=t.queue[t.next++];
        int k=e.kind,s=e.seat;
        if(s<0 || s>3) {o.error=14;return;}
        if(k==Draw) {draw(t,s,wall);continue;}
        if(k==Deposit) {
            o.p[s].flags=(o.p[s].flags&~Declaring)|OneShot;
            o.score[s]-=10;++o.sticks;continue;
        }
        if(k==Indicator) {
            if(o.ndora>=5 || o.cursor>=136) {o.error=15;return;}
            o.dora[o.ndora++]=wall[o.cursor++];continue;
        }
        if(k>=Exhaust) {end_draw(o,k==Exhaust?1:k-FourReach+4);return;}
        if((k==Ron || k==Tsumo) && !winning(t,s,o.source)) continue;
        o.turn=s; o.kind=k;
        o.n=0;
        if(k==Cut) return; // all lanes compute their own riichi legality below
        o.choices[o.n++]=option(Pass,0);
        if(k>=Chi && k<=Added) {
            for(int j=0;j<e.count;++j) o.choices[o.n++]=t.options[e.start+j];
        } else o.choices[o.n++]=option(k,k==Nine?0:o.tile,o.source);
        return;
    }
}
inline void deal(Table& t,const int* wall) {
    auto& o=t.o;
    o.result=o.end=o.kans=o.accepted=0;o.cursor=53;o.ndora=1;o.dora[0]=wall[0];
    o.live=70;o.nagashi=15;t.length=0;
    for(int i=0;i<4;++i) {
        auto& p=o.p[i];
        p.flags=First;p.size=13;p.n=0;p.liable=-1;
        t.river[i][0]=t.river[i][1]=0;t.first[i]=-1;
        int counts[34]={};
        for(int j=0;j<13;++j) {
            int tile=wall[1+13*i+j],k=j;
            ++counts[tile/4];
            for(;k && p.hand[k-1]>tile;--k) p.hand[k]=p.hand[k-1];
            p.hand[k]=tile;
        }
        store(p.wait,wu_turn::waiting(counts,13,false));
    }
    draw(t,o.dealer,wall);
}
inline void act(Table& t,int action,const int* wall) {
    auto& o=t.o;
    o.drawn=o.calls=0;
    ++o.version;
    if(action==-1) {deal(t,wall);next_offer(t,wall);return;}
    if(o.result || action<0 || action>=o.n) {o.error=16;return;}
    Option a=o.choices[action];int k=a.kind();
    if(k==Cut || k==Reach || (k>=Chi && k<=Added)) {
        if(t.length>=128) {o.error=19;return;}
        const auto& p=o.p[o.turn];
        bool drawn=k<=Reach && (p.flags&Drawn) && p.hand[p.size-1]==a.tile();
        Option m=a;
        m.code |= (o.turn<<12) | (int(drawn)<<14);
        t.history[t.length++]=m;
    }
    if(k==Cut || k==Reach) discard(t,a);
    else if(k>=Chi && k<=Added) call(t,a);
    else if(k==Nine) {end_draw(o,3);return;}
    else if(k==Ron || k==Tsumo) ++o.accepted;
    if(o.accepted) {
        while(t.next<t.nq && t.queue[t.next].kind==Ron) {
            int s=t.queue[t.next++].seat;
            if(!winning(t,s,o.source)) continue;
            o.turn=s;o.kind=Ron;o.n=2;
            o.choices[0]=option(Pass,0);o.choices[1]=option(Ron,o.tile,o.source);
            return;
        }
        settle(o,wall);return;
    }
    next_offer(t,wall);
}
inline bool riichi(const Table& t,int j) {
    const auto& o=t.o;
    if(o.error || o.result || o.kind!=Cut || o.live<4 || o.score[o.turn]<10) return false;
    const auto& p=o.p[o.turn];
    if(!(p.flags&Drawn) || (p.flags&Reached) || j>=p.size || !p.closed()) return false;
    int h[34]={};
    for(int i=0;i<p.size;++i) if(j!=i) ++h[p.hand[i]/4];
    return wu_turn::waiting(h,p.size-1,true)!=0;
}
inline void cuts(Table& t,unsigned mask) {
    auto& o=t.o;
    if(o.error || o.result || o.kind!=Cut) return;
    auto& p=o.p[o.turn];
    for(int i=0;i<p.size;++i) {
        int z=p.hand[i];
        if((p.flags&Reached) && i+1!=p.size) continue;
        if(z/4+1==t.banned[0] || z/4+1==t.banned[1]) continue;
        o.choices[o.n++]=option(Cut,z);
        if((mask>>i)&1) o.choices[o.n++]=option(Reach,z);
    }
    if(!o.n) o.error=17;
}
} // namespace wu_table

// Each lane owns two banks. Preserve the settled bank for GRP and PRISM.
inline void wu_apply_job(wu_table::Table* states,const int* job,
                         const int* walls,int* output) {
#ifdef __CUDACC_RTC__
    int lane=threadIdx.x;
#endif
    auto& row=states[job[1]];
    auto* dst=reinterpret_cast<int*>(&row);
    auto* src=reinterpret_cast<const int*>(&states[job[0]]);
#ifdef __CUDACC_RTC__
    for(int j=lane;j<800;j+=32) dst[j]=src[j];
    __syncwarp();
    if(!lane) wu_table::act(row,job[3],walls+136*job[2]);
    __syncwarp();
    unsigned mask=__ballot_sync(0xffffffffu,wu_table::riichi(row,lane));
    if(!lane) wu_table::cuts(row,mask);
    __syncwarp();
    if(output) for(int j=lane;j<306;j+=32) output[j]=dst[j];
#else
    for(int j=0;j<800;++j) dst[j]=src[j];
    wu_table::act(row,job[3],walls+136*job[2]);
    unsigned mask=0;
    for(int j=0;j<14;++j) if(wu_table::riichi(row,j)) mask|=1u<<j;
    wu_table::cuts(row,mask);
    if(output) for(int j=0;j<306;++j) output[j]=dst[j];
#endif
}

// Read/write different rows in the two banks. A queued PRISM snapshot always
// sees the unmodified source bank until supervision for this batch is complete.
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_tables(
#else
extern "C" void wu_tables(
#endif
    wu_table::Table* states,const int* jobs,const int* walls,int* output,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x;
    if(i>=count) return;
#else
    for(int i=0;i<count;++i) {
#endif
    wu_apply_job(states,jobs+4*i,walls,output+306*i);
#ifndef __CUDACC_RTC__
    }
#endif
}

// Device-predicated reset. Only an actual redeal advances the MT stream.
// This runs after all snapshots of the previous decisions have been issued.
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_redeal(
#else
extern "C" void wu_redeal(
#endif
    wu_table::Table* states,int* walls,wu_wall::Wall* streams,
    const bool* mirror,const long long* slots,const long long* ids,
    const bool* deal,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x, lane=threadIdx.x;
    if(i>=count || !deal[i]) return;
#else
    int lane=0;
    for(int i=0;i<count;++i) {
    if(!deal[i]) continue;
#endif
    int slot=int(slots[i]), id=int(ids[i]);
    auto& rng=streams[id];
    // The previous permutation, including any suit swap, is the new input.
    if(!lane) {
        for(int j=0;j<136;++j) rng.tiles[j]=walls[id*136+j];
        rng.shuffle();
        for(int j=0;j<136;++j) {
            int tile=rng.tiles[j];
            if(mirror[id] && tile<72) tile=(tile+36)%72;
            walls[id*136+j]=tile;
            rng.tiles[j]=tile;
        }
    }
#ifdef __CUDACC_RTC__
    __syncwarp();
#endif
    int job[4]={slot,slot^1,id,-1};
    wu_apply_job(states,job,walls,nullptr);
#ifndef __CUDACC_RTC__
    }
#endif
}
