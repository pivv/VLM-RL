// Train-only stream. Each step reads the two versions of one physical table.
// The collector can change policies and batch order between any two events.
namespace wu_link {
using namespace wu_table;
struct Cursor {
    int tail, fresh, last[4][2], seen[4], stage[4];
};
struct Event {
    int prev, seat, kind, tile, pos, done, ready, hand, value, stage[4],
        rank[4], before[4], after[4], winner[4], price[4][17], live, post_ready, pressure, eligible, stance[4], payer, pair, paid[4], offer, compare;
};
struct Truth {
    int16_t seats[4][205], open[3], rank, shapes[4][34],
            next[3], moves[3], release[4][34], win, tsumo[3][3],
            result[3][11], prices[3][17], own[3], valid, meld_goals[4], stance[3], declare[3], branch, later_hit[3], later_ron[3], later_points[3], personal[3], arm, option, reversal[3],
            ron_gain[3], self_draw, draw_gain, draw_up[3], draw_paid[3], draw_down[3], triggered[3], draw_value[3], switched[3], hand_rank;
    int16_t rival_final[3], rival_hand[3];
    int16_t concealed_yaku[4]; // Relative seats, -1 for non-winners.
    int16_t hidden_dora[4]; // Pre-action dora han + red suit bits (see dora_forecast.py).
    // Scratch during record, then one label row per seat in observer order.
    int16_t scene, interaction[4][24];
};
static_assert(sizeof(Cursor)==18*4 && sizeof(Event)==113*4);
static_assert(sizeof(Truth)==1363*2);
inline int yaku(const Win& w,int k) {return int((w.mask()>>k)&1);}
// A scored three-set pattern leaves just one free set and one pair.
// They cannot supply an extra rank in all three suits. Hence the rank
// (or straight's suit) is unique even with an unrelated fourth chi.
inline int pattern(const Win& w,const Output& post) {
    bool flush=yaku(w,34)||(w.mask()&wu_resident::pure_flush);
    if(!(flush||yaku(w,24)||yaku(w,25)||yaku(w,26))) return 0;
    const auto& p=post.p[w.seat];
    Bits once=0,twice=0,three=0;
    for(int i=0;i<p.size+(w.seat!=w.source);++i) {
        Bits bit=one<<((i<p.size?p.hand[i]:post.tile)/4);
        three|=twice&bit;twice|=once&bit;once|=bit;
    }
    for(int i=0;i<p.n;++i) {
        int f=p.sets[i].tile()/4;
        if(p.sets[i].kind()==Chi) once|=Bits(7)<<f;
        else three|=one<<f;
    }
    if(yaku(w,24)) {
        for(int i=0;i<3;++i) if(((once>>(9*i))&511)==511) return 17+i;
    } else if(flush) {
        // A flush excludes both three-suit patterns. A straight already
        // encodes its suit above. Keep the existing 16-bit label layout.
        for(int i=0;i<3;++i) if((once>>(9*i))&511) return 20+i;
        return 0;
    } else {
        Bits mask=yaku(w,25)?once:three;
        mask=mask&(mask>>9)&(mask>>18);
        if(yaku(w,25)) {
            for(int i=0;i<7;++i) if(((mask>>i)&7)==7) return 1+i;
        } else {
            for(int i=0;i<9;++i) if((mask>>i)&1) return 8+i;
        }
    }
    return 31; // No inferred shape label if not identifiable.
}
inline void won(Event& e,const Output& pre,const Output& post,int j) {
    const auto& w=post.wins[j];
    int s=w.seat;
    auto* p=e.price[s];
    e.winner[s]=1+(w.source==s);
    // Hundred-point units paid by the discarder to this winner, including
    // honba and pao splits. Riichi sticks are credited only to the winner.
    if(w.source==s) {
        for(int i=0;i<4;++i) e.paid[i]=i==s?w.delta[s]-10*pre.sticks:-w.delta[i];
    } else e.paid[s]=-w.delta[w.source];
    int value=0;
    for(int k=10;k<=20;++k) value+=yaku(w,k);
    int han=w.han+w.ura;
    p[0]=w.yakuman || han>13 ? 13 : han;
    p[1]=w.yakuman ? -1 : w.fu==20 ? 0 : w.fu==25 ? 1 : w.fu/10-1;
    p[2]=w.delta[s]-(j?0:10*pre.sticks+3*pre.honba); // units of 100
    int closed=post.p[s].closed();
    int groups[]={yaku(w,0),yaku(w,1)+2*yaku(w,21),yaku(w,2),yaku(w,7),
                  yaku(w,8),value,2*yaku(w,22),2*yaku(w,28),
                  (2+closed)*yaku(w,34),(5+closed)*yaku(w,35),w.dora,w.ura,w.red};
    for(int k=0;k<13;++k) {p[3+k]=groups[k];han-=groups[k];}
    p[16]=han;
    if(yaku(w,47)||yaku(w,48)) e.winner[s]|=4;
    // Preserve the win/tsumo and kokushi bits. Store the actual scored yaku,
    // including stacked yakuman, independently of han, dora and fu.
    e.winner[s]|=yaku(w,30)<<3 | yaku(w,39)<<4 | yaku(w,50)<<5 | yaku(w,49)<<6;
    e.winner[s]|=pattern(w,post)<<7;
    // Bits 12..13 become 14..15 of the signed meld label. Outside
    // hands may also score a three-suit pattern or a flush.
    int outside=yaku(w,23) ? 1 : yaku(w,33) ? 2 : (w.mask()&wu_resident::terminals) ? 3 : 0;
    e.winner[s]|=outside<<12;
    // Keep the structural flush flag separate from the actually scored han.
    if(w.mask()&wu_resident::pure_flush) e.winner[s]|=1<<14;
    // Scored sanankou, iipeikou and ryanpeikou are mutually exclusive.
    int concealed=yaku(w,29) ? 1 : yaku(w,32) ? 3 : yaku(w,9) ? 2 : 0;
    e.winner[s]|=concealed<<15;
}
// A discard can be safe against one observer and a push against another.
// stance[s] is the table-wide read, using all active riichi or, on a
// quiet board, safety against at least one seat. Other entries refer only
// to that particular observer. Never use hidden waits to infer intention.
inline void response(Event& e,const Output& pre,int action,const wu_resident::Labels* raw,
                     const long long* outcomes,int width,int grouped,const uint8_t* safety=nullptr) {
    int s=pre.turn;
    const auto& me=pre.p[s];
    for(int j=0;j<4;++j) e.stance[j]=-1;
    if((!raw && !safety) || pre.kind!=Cut || pre.n<=1 || (me.flags&Reached)) return;
    int best=99,chosen=99,before=99,chosen_safe=0,any_safe=0,any_risk=0;
    int seen=0,first=-1,attack=99,retreat=-1;
    for(int i=0;i<width;++i) {
        const auto* row=outcomes+232*i;
        int id=int(row[0])-1;
        if(id<0 || id>=pre.n) continue;
        const auto& a=pre.choices[id];
        if(a.kind()!=Cut && a.kind()!=Reach) continue;
        int face=a.tile()/4,sh=int(row[15]);
        if(first<0) first=face;
        if(first!=face) seen=1;
        if(sh<best) best=sh;
        if((me.flags&Drawn) && face==me.hand[me.size-1]/4) before=sh;
        int safe=0;
        int pos=0;
        if(safety) {
            while(pos<me.size && me.hand[pos]!=a.tile()) ++pos;
            if(pos>=me.size) continue;
        }
        for(int j=0;j<3;++j)
            if(safety ? safety[3*pos+j]!=0 : raw->players[j][101+face]>0)
                safe|=1<<((s+j+1)%4);
        if(e.pressure ? (safe&e.pressure)==e.pressure : safe!=0) safe|=1<<s;
        if(a.kind()==Cut) {
            if(safe&(1<<s)) { if(sh>retreat) retreat=sh; }
            else if(sh<attack) attack=sh;
        }
        any_safe|=safe;any_risk|=15^safe;
        if(id==action) {chosen=sh;chosen_safe=safe;}
    }
    if(!seen || chosen==99) return;
    e.compare=attack==best && retreat>best;
    if(grouped) {
        // Classify the observed choice before looking at any later event.
        // A call follow-up has no drawn tile. Use the best legal shanten.
        if(before==99) before=best;
        bool safe=chosen_safe&(1<<s);
        e.compare=me.closed() && chosen==0 ? 4 :
                  !safe && chosen<=before ? 2 : safe && chosen>=before ? 3 : 0;
    }
    for(int p=0;p<4;++p) {
        int bit=1<<p;
        // Preserve uncertainty for constrained hands and safe efficient cuts.
        int label=3;
        if(!(any_safe&bit)) label=4;
        else if(chosen_safe&bit) {
            if((any_risk&bit) && chosen>best) label=2;
        } else if(chosen==best) {
            label=(before<99 && chosen<before)?0:1;
        }
        e.stance[p]=label;
    }
}
inline void record(Cursor& c, Event& e,int index,const Output& pre,const Output& post,
                   int action,const wu_resident::Labels* raw,Truth* y,
                   const long long* outcomes,int width,int immediate,int grouped) {
    int s=pre.turn;
    Option a=pre.choices[action];
    int k=a.kind();
    e.prev=c.tail; c.tail=index+1;
    e.seat=s; e.kind=k; e.tile=a.tile(); e.live=pre.live;
    e.done=post.result; e.value=raw?raw->opened[action][1]:-1;
    e.ready=0; e.hand=0;
    e.pressure=0;e.eligible=0;e.compare=0;
    for(int p=0;p<4;++p) {
        if(pre.p[p].flags&Reached) e.pressure|=1<<p;
        else if(pre.p[p].closed() && pre.score[p]>=10 && pre.live>=4) e.eligible|=1<<p;
    }
    if(k==Cut || k==Reach) response(e,pre,action,raw,outcomes,width,grouped);
    for(int j=0;j<width;++j) {
        const auto* row=outcomes+232*j;
        if(row[0]==action+1)
            for(int f=0;f<34;++f) e.hand|=(row[immediate+f]&1)!=0;
    }
    for(int p=0;p<4;++p) {
        const auto& me=pre.p[p];
        if(bits(me.wait)) e.ready|=1<<p;
        if(!c.fresh) {
            c.last[p][0]=me.wait[0];c.last[p][1]=me.wait[1];
            c.stage[p]=c.seen[p]=bits(me.wait)!=0;
        }
        e.stage[p]=c.stage[p];
        e.before[p]=wu_resident::place(pre,p,nullptr);
        if(e.done) {
            e.after[p]=wu_resident::place(post,p,nullptr);
            e.winner[p]=0;
            if(post.end) e.rank[p]=post.rank[p];
        }
    }
    c.fresh=!e.done;
    e.payer=e.done==8 && post.accepted>0 && post.wins[0].source!=post.wins[0].seat ?
            post.wins[0].source:-1;
    // Preserve the physical option, including distinct chi shapes.
    e.offer=pre.kind>=Chi && pre.kind<=Open ? action+1 : 0;
    e.pair=0;
    if(k==Cut || k==Reach) {
        for(int i=0;i<pre.n;++i)
            if(pre.choices[i].kind()==(k==Cut?Reach:Cut) && pre.choices[i].tile()==a.tile())
                e.pair=1;
    }
    if(e.done==8) for(int j=0;j<post.accepted;++j) won(e,pre,post,j);
    if(k==Cut || k==Reach) {
        e.pos=0; e.post_ready=bits(post.p[s].wait)!=0;
        while(e.pos<pre.p[s].size && pre.p[s].hand[e.pos]!=a.tile()) ++e.pos;
        const auto& p=post.p[s];
        Bits old=bits(c.last[s]), now=bits(p.wait);
        // See turn_forecast.STAGES. Only a physical discard advances a seat.
        c.stage[s]=!now?(old?6:0):k==Reach?4:(p.flags&Reached)?5:
                   !old?(c.seen[s]?7:1):old==now?2:3;
        c.seen[s]|=now!=0;
        c.last[s][0]=p.wait[0]; c.last[s][1]=p.wait[1];
    }
    if(!y) return;
    y->valid=pre.n>1 && k!=Ron && k!=Tsumo && k!=Nine;
    if(y->valid) {
        // Never count a called tile, exposed kan, future indicator or ura.
        int faces[5];
        for(int d=0;d<pre.ndora;++d) faces[d]=wu::dora(pre.dora[d]);
        for(int j=0;j<4;++j) {
            const auto& held=pre.p[(s+j)%4];
            int bonus=0, red=0;
            for(int i=0;i<held.size;++i) {
                int id=held.hand[i];
                for(int d=0;d<pre.ndora;++d) bonus+=faces[d]==id/4;
                if(id==16 || id==52 || id==88) red|=1<<(id/36);
            }
            y->hidden_dora[j]=bonus | ((pre.game&2 ? 8 : red)<<5);
        }
    }
    if(grouped==2 && y->valid && (k==Cut || k==Reach || e.offer)) {
        y->scene=k==Reach?1:k>=Chi && k<=Open?k-Chi+2:0;
        for(int j=0;j<4;++j) {
            const auto& held=pre.p[(s+j)%4];
            auto* dst=y->interaction[j];
            for(int i=0;i<9;++i) dst[i]=0;
            for(int i=0;i<held.size;++i) {
                int id=held.hand[i];
                dst[id/16] |= 1<<(id%16);
            }
        }
    }
    y->open[0]=raw->opened[action][0];
    y->open[1]=raw->opened[action][1];
    if(pre.kind!=Cut || pre.n<=1) return;
    for(int j=0;j<4;++j) {
        auto* dst=y->seats[j];
        for(int l=0;l<205;++l) dst[l]=raw->players[j][l];
        dst[100]=e.stage[(s+j+1)%4];
        for(int f=0;f<34;++f) {
            int code=0;
            if(dst[1+f]==1) {
                int tiles[34];
                for(int b=0;b<34;++b) tiles[b]=dst[63+b];
                wt::Hand h={};
                code=wt::preview(h,tiles,f,nullptr);
            }
            y->shapes[(j+1)%4][f]=code;
        }
    }
}
// Identical accounting for the observed decision and each paired trial.
// No GRP values, end-of-match predictions or hidden inputs are features.
template<class Targets>
inline void personal_outcome(const Event& e,const Event& end,int j,int called,int who,Targets* y) {
    int s=e.seat,k=e.kind,p=(s+j+1)%4;
    y->later_hit[j]=end.payer==s && end.winner[p]!=0;
    y->later_ron[j]=end.payer==p && end.winner[s]!=0;
    if(y->later_hit[j]) y->later_points[j]=end.paid[p];
    if(y->later_ron[j]) y->ron_gain[j]=end.paid[s];
    y->self_draw=(end.winner[s]&3)==2;
    if(y->self_draw) {
        y->draw_gain=end.paid[s];
        if(e.before[s]>e.before[p]) y->draw_up[j]=end.after[s]<end.after[p];
    }
    if((end.winner[p]&3)==2) {
        y->draw_paid[j]=end.paid[s];
        y->draw_value[j]=end.paid[p];
        if(e.before[s]<e.before[p]) y->draw_down[j]=end.after[s]>end.after[p];
    }
    // An accepted meld is an overlapping outcome of a cut,
    // never an input to the decision that offered the tile.
    if(k==Cut || k==Reach)
        y->triggered[j]=called>=Chi && called<=Open && who==p;
    // Compare with the order BEFORE our choice (also before the
    // riichi deposit). Only the corresponding payer/winner can
    // supply a conditional reversal. Other pairs stay unlabelled.
    if(y->later_ron[j] && e.before[s]>e.before[p])
        y->reversal[j]=end.after[s]<end.after[p];
    if(y->later_hit[j] && e.before[s]<e.before[p])
        y->reversal[j]=end.after[s]>end.after[p];
}
struct Future {
    int next[4], ready[4], held[4][3], called, who, yaku[4];
    Bits later[4][4];
    const Event* next_cut[4];
    const Event* second_cut[4];
    const Event* last_cut;
    const Event* third_cut[4];
    int caller[4];
};
// Evaluate all twelve directions on the same observed continuation. Do not
// label absent replies as folds, or newly drawn copies as held releases.
inline void interaction(const Event& e,const Event& end,const Future& f,Truth* y,const Event* events) {
    for(int i=0;i<4;++i) {
        int a=(e.seat+i)%4;
        auto* row=y->interaction[i];
        auto* next=f.next_cut[a];
        const Event* cuts[3]={next,f.second_cut[a],f.third_cut[a]};
        int releases[3]={34,34,34};
        for(int j=0;j<3;++j) if(cuts[j]) {
            int id=cuts[j]->tile;
            if(row[id/16] & (1<<(id%16))) releases[j]=id/4;
        }
        for(int j=0;j<9;++j) row[j]=-1;
        for(int j=0;j<3;++j) row[3+j]=releases[j];
        bool response=next && !(next->pressure&(1<<a));
        if(response && (next->eligible&(1<<a)))
            row[0]=next->kind==Reach?1:next->post_ready?2:0;
        row[1]=(end.winner[a]&3)==2;
        if(row[1]) row[2]=end.paid[a];
        const Event* previous=nullptr;
        if(response) for(int r=e.prev-1;r>=0;r=events[r].prev-1) {
            const auto& old=events[r];
            if(old.done) break;
            if(old.seat==a && (old.kind==Cut || old.kind==Reach)) {
                previous=&old;break;
            }
        }
        for(int j=0;j<3;++j) {
            int b=(a+j+1)%4;
            auto* d=row+6+6*j;
            if(response) {
                d[0]=next->stance[b];
                if(previous && previous->stance[b]>=0 && previous->stance[b]<=1 &&
                   d[0]>=0 && d[0]<=2) d[1]=d[0]==2;
            }
            // Direction a -> b means a deals in to b, or a calls b's next cut.
            d[2]=end.payer==a && end.winner[b]!=0;
            if(d[2]) {
                d[3]=end.paid[b];
                if(e.before[a]<e.before[b]) d[4]=end.after[a]>end.after[b];
            }
            if(f.next_cut[b]) d[5]=f.caller[b]==a;
        }
    }
}
inline void resolve(const Event& e,const Event& end,const Event& last, Future& f,Truth* y,const Event* events) {
    int s=e.seat,k=e.kind;
    if(y) {
        // A pass followed by accepting another meld on the same tile did
        // not keep the current hand. Do not use it as a no-call example.
        bool call=e.offer && !(k==Pass && f.who==s && f.called>=Chi && f.called<=Open);
        bool forced=call && (k==Chi || k==Pon);
        const auto* limit=forced ? f.second_cut[s] : f.next_cut[s];
        // Legacy compare=1 requires a push/fold pair. New classes can
        // stand alone, including closed tenpai without a legal declaration.
        bool held=e.pair || (k==Cut && e.compare==4);
        bool style=k==Cut && !held && (e.compare>=2 ||
                    (e.compare==1 && e.stance[s]>=0 && e.stance[s]<=2));
        bool direct=end.payer==s && ((held || style) ? !f.last_cut :
                    forced && f.last_cut && f.last_cut==f.next_cut[s]);
        if(y->scene>=0) {
            // Immediate risk is scored per tile. Condition future outcomes on
            // the first cut passing, as in the arena's hold/reach comparison.
            if((k==Pass && !call) || (end.payer==s &&
                (((k==Cut || k==Reach) && !f.last_cut) || direct))) y->scene=-1;
            else interaction(e,end,f,y,events);
        }
        int pressure=e.pressure | (k==Reach?1<<s:0);
        bool tracked=held || call || style;
        if(tracked) {
            y->arm=call ? (k==Pass?2:k-Chi+3) : style ? 6+(e.compare==1 ? e.stance[s]==2 : e.compare==3) : int(k==Reach);
            y->option=e.offer;
        }
        y->rank=last.rank[s];
        y->hand_rank=end.after[s];
        for(int i=0;i<3;++i) {
            int p=(s+1+i)%4;
            y->rival_final[i]=last.rank[p];
            y->rival_hand[i]=end.after[p];
        }
        y->win=end.winner[s]!=0;
        if(k>=Chi && k<=Open && e.value!=1) y->open[2]=f.yaku[s];
        for(int j=0;j<4;++j) {
            int seat=(s+j)%4;
            if(end.winner[seat]) {
                const auto* price=end.price[seat];
                y->concealed_yaku[j]=(end.winner[seat]>>15)&3;
                // event_forecast.settled, relative self first. -1 for non-winners.
                y->meld_goals[j]=(price[7]>0) | (price[8]>0)<<1 | (price[10]>0)<<2 |
                    (price[11]>0)<<3 | ((end.winner[seat]>>14)&1)<<4 |
                    ((end.winner[seat]>>3)&2047)<<5;
            }
            if(j<3) y->own[j]=f.held[s][j];
            for(int b=0;b<34;++b) y->release[j][b]=(f.later[s][j]>>b)&1;
            if(j==3) break;
            int p=(s+j+1)%4;
            if(k==Cut || k==Reach) {
                for(int b=0;b<3;++b) y->seats[j][97+b]=f.held[p][b];
                if(e.pos<14) for(int b=0;b<3;++b)
                    y->seats[j][163+3*e.pos+b]=f.called==Chi+b && f.who==p;
            }
            y->next[j]=f.next[p];
            // Only the observed branch is supervised. Censor intervening new
            // declarations, a second turn by the observer and end of hand.
            // Ron is settled in a later response event. A ron against the
            // last discard by this seat is immediate, even after several passes.
            if(tracked && !direct) personal_outcome(e,end,j,f.called,f.who,y);
            const auto* reply=f.next_cut[p];
            if((k==Cut || k==Reach || call) && y->valid && !(e.pressure&(1<<s)) &&
               reply && !(e.pressure&(1<<p)) &&
               (!limit || reply<limit) && reply->pressure==pressure) {
                y->branch=pressure!=0;
                y->stance[j]=reply->stance[p];
                if(tracked) {
                    y->personal[j]=reply->stance[s];
                    // Did an observed push turn into a defensive discard?
                    // Stay in this hand. Forced or ambiguous cuts cannot
                    // establish a change of intent in either direction.
                    if(reply->stance[s]>=0 && reply->stance[s]<=2) {
                        for(int i=e.prev-1;i>=0;i=events[i].prev-1) {
                            const auto& prior=events[i];
                            if(prior.done) break;
                            if(prior.seat!=p || (prior.kind!=Cut && prior.kind!=Reach)) continue;
                            if(prior.stance[s]==0 || prior.stance[s]==1)
                                y->switched[j]=reply->stance[s]==2;
                            break;
                        }
                    }
                }
                if((e.eligible&(1<<p)) && (reply->eligible&(1<<p)))
                    y->declare[j]=reply->kind==Reach?1:reply->post_ready?2:0;
            }
            int delay=e.live-f.ready[p];
            y->moves[j]=(e.ready&(1<<p))?0:f.ready[p]<0?5:
                        1+(delay>4)+(delay>8)+(delay>16);
            bool win=end.winner[p]!=0;
            bool tsumo=(end.winner[p]&3)==2;
            y->tsumo[j][0]=tsumo;
            if(tsumo) {
                y->tsumo[j][1]=e.before[p]>e.before[s] && end.after[p]<end.after[s];
                y->tsumo[j][2]=end.after[s]>e.before[s];
            }
            auto* m=y->result[j];
            m[0]=win;
            if(!win) continue;
            auto* v=end.price[p];
            for(int b=0;b<17;++b) y->prices[j][b]=v[b];
            m[1]=v[7]>0;m[2]=v[8]>0;m[3]=v[10]>0;m[4]=v[9]>0;
            m[5]=(end.winner[p]&4)!=0;m[6]=v[11]>0;m[7]=(end.winner[p]>>14)&1;
            m[8]=m[6]&&m[4];m[9]=m[7]&&m[4];m[10]=m[6]&&m[2];
        }
    }
    if(e.hand) f.ready[s]=e.live;
    if(k==Cut || k==Reach) {
        f.third_cut[s]=f.second_cut[s];
        f.caller[s]=f.called>=Chi && f.called<=Open ? f.who : -1;
        f.second_cut[s]=f.next_cut[s];
        f.next_cut[s]=&e;
        if(!f.last_cut) f.last_cut=&e;
        f.held[s][2]=f.held[s][1]; f.held[s][1]=f.held[s][0];
        f.held[s][0]=e.post_ready;
        f.next[s]=e.tile/4;
        f.later[s][0]|=one<<(e.tile/4);
        if(f.called>=Chi && f.called<=Open)
            f.later[s][(f.who+4-s)%4]|=one<<(e.tile/4);
        if(k==Cut && e.value==1) f.yaku[s]=1;
    }
    if(!f.last_cut && (k==Closed || k==Added)) f.last_cut=&e;
    if(k!=Pass) {f.called=k; f.who=s;}
}
} // namespace wu_link

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_record(
#else
extern "C" void wu_record(
#endif
    const wu_table::Table* states,const wu_resident::Spec* spec,const long long* action,
    const long long* outcomes, const wu_resident::Labels* labels,
    wu_link::Cursor* cursor,wu_link::Event* events,wu_link::Truth* truth,
    int width,int immediate,int base,int learning,int grouped,int n) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
#else
    for(int i=0;i<n;++i) {
#endif
    int slot=spec[i].slot;
    wu_link::record(cursor[slot/2],events[i],base+i,states[slot].o,states[slot^1].o,
                    int(action[i]),learning?labels+i:nullptr,learning?truth+i:nullptr,
                    outcomes+i*232*width,width,immediate,grouped);
#ifndef __CUDACC_RTC__
    }
#endif
}
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_resolve(
#else
extern "C" void wu_resolve(
#endif
    const wu_table::Table*, const wu_link::Cursor* cursor,const wu_link::Event* events,
    wu_link::Truth* truth,int n) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
#else
    for(int i=0;i<n;++i) {
#endif
    int tail=cursor[i].tail-1;
    int end=tail;
    wu_link::Future f={};
    for(int row=tail;row>=0;row=events[row].prev-1) {
        const auto& e=events[row];
        if(e.done) {
            end=row;
            f=wu_link::Future{};
            for(int s=0;s<4;++s) {
                f.ready[s]=-1; f.next[s]=34;
                f.yaku[s]=e.winner[s]!=0;
                for(int j=0;j<3;++j) f.held[s][j]=2;
            }
        }
        wu_link::resolve(e,events[end],events[tail],f,truth+row,events);
    }
#ifndef __CUDACC_RTC__
    }
#endif
}

// PRISM only. One small trace per live arm, never a second PPO trajectory.
// Keep the first eligible response by each seat, not a log of all later moves.
namespace wu_link {
struct Trial {
    int seat, kind, action, begin, pressure, eligible, before[4], stance[4], declare[4];
};
struct Result {
    // Same order as Truth[1207:1251], followed by three rival draw flags.
    int16_t declare[3], branch, later_hit[3], later_ron[3], later_points[3],
            personal[3], arm, option, reversal[3], ron_gain[3], self_draw,
            draw_gain, draw_up[3], draw_paid[3], draw_down[3], triggered[3],
            draw_value[3], switched[3], rival_draw[3];
};
static_assert(sizeof(Trial)==18*4 && sizeof(Result)==47*2);
inline bool offer(const Player& p,const Output& o,int s) {
    return !(p.flags&Reached) && p.closed() && o.live>=4 && o.score[s]>=10;
}
inline void begin_trial(const Table& t,int a,Trial& r) {
    const auto& o=t.o;
    int s=o.turn,k=o.choices[a].kind();
    r.seat=s;r.action=a;
    // Pass at a ron, tsumo or kan prompt is not declining an open meld.
    bool call=o.kind>=Chi && o.kind<=Open;
    r.kind=(call || k==Cut || k==Reach) && o.n>1 && !(o.p[s].flags&Reached) ? k : -1;
    r.begin=t.length+(k!=Pass);
    r.pressure=k==Reach ? 1<<s : 0;
    r.eligible=0;
    for(int j=0;j<4;++j) {
        if(o.p[j].flags&Reached) r.pressure|=1<<j;
        if(offer(o.p[j],o,j)) r.eligible|=1<<j;
        r.before[j]=wu_resident::place(o,j,nullptr);
        r.stance[j]=r.declare[j]=-1;
    }
}
inline void reply(const Table& t,int action,const long long* rows,int width,
                  const uint8_t* safety,Trial& r) {
    const auto& o=t.o;
    int p=o.turn,s=r.seat;
    if(r.kind<0 || o.kind!=Cut || p==s || r.stance[p]!=-1 || r.pressure&(1<<p)) return;
    // Close this seat even when the first discard is uninformative.
    r.stance[p]=-2;
    int limit=1+(r.kind==Chi || r.kind==Pon);
    for(int i=r.begin;i<t.length;++i) {
        const auto& a=t.history[i];
        int who=(a.code>>12)&3;
        if(a.kind()==Reach || (a.kind()==Cut && (who==p || (who==s && !--limit)))) return;
    }
    Event e={};
    e.pressure=r.pressure;
    response(e,o,action,nullptr,rows,width,1,safety);
    r.stance[p]=e.stance[s]>=0?e.stance[s]:-2;
    if((r.eligible&(1<<p)) && offer(o.p[p],o,p)) {
        for(int i=0;i<width;++i) if(rows[i*232]==action+1) {
            r.declare[p]=o.choices[action].kind()==Reach?1:rows[i*232+15]==0?2:0;
            break;
        }
    }
}
inline void finish_trial(const Trial& r,const Output& pre,const Table& t,Result& y) {
    int s=r.seat,k=r.kind;
    if(k<0) return;
    int called=-1,who=-1;
    if(t.length>r.begin) {
        called=t.history[r.begin].kind();
        who=(t.history[r.begin].code>>12)&3;
    }
    if(k==Pass && who==s && called>=Chi && called<=Open) return;
    // The public discard class is recovered from the original PPO inputs.
    y.arm=k==Cut ? 8 : k==Reach ? 1 : k==Pass ? 2 : k-Chi+3;
    y.option=r.action+1;
    Event e={},end={};
    e.seat=s;e.kind=k;
    const auto& post=t.o;
    end.payer=-1;
    if(post.result==8 && post.accepted>0) {
        if(post.wins[0].source!=post.wins[0].seat) end.payer=post.wins[0].source;
        for(int j=0;j<post.accepted;++j) won(end,pre,post,j);
    }
    int cuts=0;
    for(int i=r.begin;i<t.length;++i) {
        int kind=t.history[i].kind();
        if(kind==Cut || kind==Reach || kind==Closed || kind==Added) ++cuts;
    }
    bool direct=end.payer==s && (((k==Cut || k==Reach) && !cuts) ||
                                  ((k==Chi || k==Pon) && cuts==1));
    for(int p=0;p<4;++p) {
        e.before[p]=r.before[p];
        end.after[p]=wu_resident::place(post,p,nullptr);
    }
    for(int j=0;j<3;++j) {
        int p=(s+j+1)%4;
        if(!direct) {
            personal_outcome(e,end,j,called,who,&y);
            y.rival_draw[j]=(end.winner[p]&3)==2;
        }
        if(r.stance[p]>=0) y.personal[j]=r.stance[p];
        y.declare[j]=r.declare[p];
    }
}
} // namespace wu_link

#ifdef __CUDACC_RTC__
#define WU_TRIAL_KERNEL extern "C" __global__ void
#define WU_TRIAL_ROWS int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)
#else
#define WU_TRIAL_KERNEL extern "C" void
#define WU_TRIAL_ROWS for(int i=0;i<n;++i)
#endif
WU_TRIAL_KERNEL wu_trial_start(const wu_table::Table* states,const int* actions,wu_link::Trial* trials,int n) {
    WU_TRIAL_ROWS { wu_link::begin_trial(states[2*i],actions[i],trials[i]); }
}
WU_TRIAL_KERNEL wu_trial_reply(const wu_table::Table* states,const wu_resident::Spec* specs,
                              const long long* actions,const long long* rows,int width,
                              const uint8_t* safety,wu_link::Trial* trials,int n) {
    WU_TRIAL_ROWS {
        int slot=specs[i].slot;
        wu_link::reply(states[slot],int(actions[i]),rows+232*width*i,width,safety+42*i,trials[slot/2]);
    }
}
WU_TRIAL_KERNEL wu_trial_finish(const wu_table::Table* states,const long long* slots,
                               const wu_link::Trial* trials,wu_link::Result* out,int n) {
    WU_TRIAL_ROWS {
        int slot=int(slots[i]);
        wu_link::finish_trial(trials[i],states[slot^1].o,states[slot],out[i]);
    }
}
#undef WU_TRIAL_ROWS
#undef WU_TRIAL_KERNEL
