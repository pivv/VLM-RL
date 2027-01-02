// Second pass only for WU decisions that cannot use the single-row layout.
// All indices reference the same public, physical view as wu_discard.
// Keep local arrays off the common path and never access the real wall here.
namespace wu {
struct Context {
    int index, start, end, utility[4], first, red, visible_red;
    int win, points, han, fu, yaku[4], payments[4], terminal, ura, multiple, pass_ron;
};
struct Cut {
    int action, kind, declaration, masked, size, tiles[4], job, before, cut, partner;
};
struct Price {
    int16_t token, mode, copies, points, han, fu, yaku[4], ippatsu[2];
};
struct Detail {
    float rank[33], shape[6];
    int16_t choice[11], candidate[57], base[232], plan[34][4], reference[34][4];
    int16_t codes[34], count, standing;
    // Each of 34 faces can score by ron or tsumo. A red five splits off
    // at most three additional faces per method. Only these columns vary.
    Price prices[74];
};
static_assert(sizeof(Context)==26*sizeof(int));
static_assert(sizeof(Cut)==13*sizeof(int));
static_assert(sizeof(Detail)==1574*sizeof(int16_t));

inline int placement(const View& v, const int* after) {
    int rank=0, start=(v.dealer-v.round+16-v.seat)%4;
    for (int j=1;j<4;++j)
        rank += after[j]>after[0] || (after[j]==after[0] && (j+4-start)%4 < (4-start)%4);
    return rank;
}
inline bool ends(const View& v, const int* after) {
    int limit=(v.game & 8) ? 8 : 4, next=v.round+(v.dealer!=v.seat);
    int leader=0;
    for (int j=0;j<4;++j) {
        if (after[j]<0) return true;
        if (after[j]>after[leader] || (after[j]==after[leader] &&
            (v.seat+j)%4<(v.seat+leader)%4)) leader=j;
    }
    return next>=limit+4 || (after[leader]>=300 &&
          ((next>=limit && v.seat!=v.dealer) ||
           (next>=limit-1 && v.seat==v.dealer && leader==0)));
}
inline int gross(int han, int fu, bool dealer, bool tsumo) {
    int base=han>=13 ? 8000*(han/13) : han>=11 ? 6000 : han>=8 ? 4000 :
             han>=6 ? 3000 : han>=5 ? 2000 : fu*(1<<(han+2));
    if (han<5 && base>2000) base=2000;
    if (!tsumo) return (base*(dealer?6:4)+99)/100;
    int big=(base*2+99)/100;
    return dealer ? 3*big : big+2*((base+99)/100);
}
inline void project(const View& v, const Context& c, Detail& r) {
    int weights[2]={};
    bool dealer=v.seat==v.dealer;
    int now=c.utility[placement(v,v.scores)];
    for (int j=0;j<r.count;++j) {
        auto& p=r.prices[j];
        bool draw=p.mode==2;
        float sums[4]={};
        for (int seat=0;seat<4;++seat) {
            if ((seat==v.seat)!=draw) continue;
            int received=p.points+3*v.honba+10*v.sticks;
            int after[4]={v.scores[0]+received};
            for(int i=1;i<4;++i) {
                int other=(i+v.seat)%4, share=dealer?p.points/3:(p.points+3)/4;
                int pay=draw ? share+v.honba : (seat==other ? p.points+3*v.honba : 0);
                if(draw && other==v.dealer) pay+=p.points-3*share;
                after[i]=v.scores[i]-pay;
            }
            bool stop=ends(v,after);
            int value=c.utility[placement(v,after)];
            sums[0]+=stop;
            sums[1]=float(double(sums[1])+double(value-now)/50000);
            sums[2]=float(double(sums[2])+(stop?double(value)/50000:0));
            sums[3]=float(double(sums[3])+double(received)/80);
        }
        weights[draw]+=p.copies;
        for (int k=0;k<4;++k) {
            // Keep the float32 rounding points of the reference reduction.
            volatile float weighted=(sums[k]/(draw?1.f:3.f))*p.copies;
            r.rank[9+4*draw+k]+=weighted;
        }
    }
    for (int m=0;m<2;++m) if (weights[m])
        for (int k=0;k<4;++k) r.rank[9+4*m+k]/=float(weights[m]);
}

inline bool red(int t, const View& v) {
    return !(v.game&2) && (t==16 || t==52 || t==88);
}
inline int bonus(int f,const View& v) {
    int n=0;
    for (int j=0;j<v.ndora;++j) n+=dora(v.indicators[j])==f;
    return n;
}
inline void option(const View& v, const Context& c, const Cut& q,
                   const Event* moves, Detail& r) {
    int kind=q.kind;
    bool declare=kind==11, win=kind==8 || kind==9, abort=kind==10;
    auto* change=r.rank+17;
    if (kind>2) {
        for (int i=0;i<q.size;++i) change[i]=face(q.tiles[i],v.game);
        change[12]=win || abort;
        change[13]=kind==3 || kind==4;
        change[14]=kind>=5 && kind<=7;
        if (kind<=7) for (int j=0;j<4;++j) if (v.ippatsu[j]) change[15]=1;
        int next[4];
        for (int i=0;i<4;++i) {
            int delta=declare && !i ? -10 : (win && c.win ? c.payments[i] : 0);
            next[i]=v.scores[i]+delta;
            change[4+i]=float(delta)/80;
        }
        change[8]=declare?.25f:(win && c.win ? -v.sticks/4.f : 0);
        bool repeat=abort || (win && c.win && !c.terminal && v.seat==v.dealer);
        change[9]=repeat?.2f:(win && c.win && !c.terminal ? -v.honba/5.f : 0);
        change[11]=repeat;
        int a=placement(v,v.scores), b=placement(v,next);
        change[10]=(a-b)/3.f;
        if (win && c.win) {
            r.rank[0]=a+1; r.rank[1]=b+1; r.rank[2]=a-b;
            r.rank[3]=change[4]; r.rank[4]=c.terminal;
            r.rank[5]=c.ura; r.rank[6]=c.multiple;
            r.rank[7]=c.terminal && !c.ura && !c.multiple;
            r.rank[8]=c.terminal ? c.utility[b]/50000.f : 0;
        }
    }
    if (q.masked) return;
    r.choice[0]=declare ? 1 : kind;
    r.choice[1]=q.declaration;
    int incoming=-1;
    for (int j=0;j<q.size;++j) {
        for (int k=0;k<v.size;++k)
            if (v.hand[k]==q.tiles[j]) r.choice[2+j]=k+1;
        if (!r.choice[2+j]) incoming=q.tiles[j];
    }
    if (abort) r.base[3]=5;
    if (!q.size) return;
    bool call=kind>=3 && kind<=5;
    int tile=(call || kind==8)?incoming:q.tiles[q.size-1];
    r.candidate[0]=face(tile,v.game);
    if (call || kind==8) {
        for (int k=v.moves-1;k>=0;--k) {
            bool found=false;
            for (int j=0;j<moves[k].size;++j) found|=moves[k].tiles[j]==tile;
            if(found) { r.candidate[1]=(moves[k].seat+4-v.seat)%4; break; }
        }
    }
    if(call) {
        int f=q.tiles[0]/4;
        r.choice[7]=f==27+(v.seat+4-v.dealer)%4;
        r.choice[8]=f==27+v.round/4; r.choice[9]=f>=31;
        r.choice[10]=1;
        for (int j=0;j<q.size;++j) if (outside(q.tiles[j]/4)) r.choice[10]=0;
    }
    if (win && c.points) {
        r.base[2]=face(q.tiles[0],v.game); r.base[3]=kind==8 ? 3:4;
        r.base[23]=c.points; r.base[24]=c.han; r.base[25]=c.fu;
        for (int n=0;n<55;++n) r.base[26+n]=(c.yaku[n/16]>>(n%16))&1;
    }
}

// Score a single hypothetical win. Hidden ura, deposits and honba are
// intentionally absent from the public hand quote, as in the rule engine.
inline void waiting(const View& v, const Context& c, const Cut& q, const Hand& h,
                    const Safety& safety, Detail& r) {
    auto* row=r.base;
    bool kan=row[19], declare=q.kind==11, dealer=v.seat==v.dealer;
    bool twice=v.twice[0] || (declare && c.first);
    Bits waits=mikiri::riichi::compute_wait_mask(h.h);
    Bits river=0;
    for (int f=0;f<34;++f) if (safety.durable[f]&16) river|=one<<f;
    if (q.cut>=0) river|=one<<(q.cut/4);
    if (river & waits) row[21]=1;
    int reach=v.declaration[0];
    if (reach>=0) river=v.river[0][0] | (Bits(v.river[0][1])<<17);
    else if (declare) reach=q.cut/4;
    int regular=0;
    for (int f=0;f<34;++f) regular+=(h.h[f]+h.fixed[f])*bonus(f,v);
    int aka=c.red-(q.cut>=0 && red(q.cut,v));
    if (q.kind>=3 && q.kind<=5) {
        for (int j=0;j<q.size;++j) if (red(q.tiles[j],v)) {
            bool inhand=false;
            for (int k=0;k<v.size;++k) inhand|=v.hand[k]==q.tiles[j];
            aka+=!inhand;
        }
    }
    for (int f=0;f<34;++f) if ((waits>>f)&1) {
        Bits scores[2]={};
        int shape=preview(h,h.h,f,scores);
        row[117+f]|=1;
        r.codes[f]=shape|relation(river,reach,f);
        bool seen[2]={};
        int free_red=(!(v.game&2) && f<27 && f%9==4 && !(c.visible_red&(1<<(f/9))));
        // Physical red five is always copy zero. Quote it first.
        for (int is_red=free_red;is_red>=0;--is_red) {
            int copies=is_red?1:4-h.seen[f]-free_red;
            if (copies<=0) continue;
            for(int draw=0;draw<2;++draw) {
                if (!draw && (kan || row[20] || row[21])) continue;
                Bits x=scores[draw], mask=x&((one<<52)-1);
                int han=x>>58, fu=int((x>>52)&63)*5;
                bool limit=(mask>>37)!=0;
                if (limit) han=(han-32)*13;
                else {
                    if (row[17]) { han+=1+twice; mask|=one<<(twice?21:1); }
                    if (kan) { ++han; mask|=one<<4; }
                    if (!han) continue;
                    int d=regular+bonus(f,v);
                    if (d) { han+=d; mask|=one<<52; }
                    if (aka+is_red) { han+=aka+is_red; mask|=one<<54; }
                }
                auto& p=r.prices[r.count++];
                p.token=f+1+34*is_red; p.mode=1+draw; p.copies=copies;
                p.han=han; p.fu=fu;
                p.points=gross(limit || han<13 ? han : 13,fu,dealer,draw);
                for(int j=0;j<4;++j) p.yaku[j]=int16_t(mask>>(j*16));
                if (declare && !limit) {
                    p.ippatsu[0]=han+1;
                    p.ippatsu[1]=gross(han<13 ? han+1:13,fu,dealer,draw);
                }
                if (!seen[draw]) ++row[113+2*draw];
                seen[draw]=true; row[114+2*draw]+=copies;
                if (kan) {
                    r.plan[f][0]+=copies*han;
                    r.plan[f][1]+=copies*p.points;
                    r.plan[f][2]+=copies;
                }
            }
        }
    }
    if (q.declaration) project(v,c,r);
}

inline void detail(const View& v, const Context& c, const Cut& q, const Event* moves,
                   const Hand* hands, const Safety* info, const Tokens* tokens,
                   const int8_t* edits_in, Detail& r) {
    option(v,c,q,moves,r);
    if(q.masked) return;
    auto* row=r.base;
    row[0]=q.action+1;
    if(q.job<0) return;
    const auto& h=hands[q.job];
    const auto& src=tokens[q.job];
    bool discard=q.kind==1 || q.kind==11, pass=q.kind==2, kan=q.kind>=5 && q.kind<=7;
    bool reach=v.reached[0] || q.kind==11;
    int f=q.cut<0?34:q.cut/4;
    for (int j=1;j<232;++j) row[j]=src.outcome[j];
    int s=row[15];
    row[17]=reach; row[19]=kan;
    if (pass && c.pass_ron) row[v.reached[0]?21:20]=1;
    else if (pass && v.size%3==1) { row[20]=v.temp; row[21]=v.furiten; }
    if (v.reached[0] && v.furiten) row[21]=1;
    if (!discard && f<34) row[1]=face(q.cut,v.game);
    if (f<34) row[168]=v.alive[0] && ((orphans>>f)&1);
    for (int j=0;j<9;++j) row[159+j]=edits_in[q.before*edits+f*edit_width+j];
    if (pass && row[16] && s>0) {
        row[151]=row[152]=1;
        row[154]=row[156]=row[111]; row[155]=row[157]=row[112];
    }
    if (q.kind==1) {
        for (int j=0;j<11;++j) for (int k=0;k<4;++k) r.candidate[2+j*4+k]=src.widths[j][k];
        r.candidate[54]=bonus(f,v); r.candidate[55]=red(q.cut,v);
        int total=v.bonus[0];
        for (int j=0;j<v.size;++j) total+=bonus(v.hand[j]/4,v)+red(v.hand[j],v);
        r.candidate[56]=total-r.candidate[54]-r.candidate[55];
    }
    if (q.kind!=1 || reach || v.remaining<=1) for(int j=172;j<178;++j) row[j]=0;
    if (!s) waiting(v,c,q,h,info[h.lane],r);
    if (kan || reach || v.remaining<5) {
        clear_route_draws(row);
        for(int j=178;j<224;++j) row[j]=0;
        if (kan) for(int m=0;m<34;++m) r.plan[m][3]=65|(src.faces[m][3]&32);
        return;
    }
    if (q.kind!=1) for (int j=0;j<11;++j) if (src.widths[j][0]>0) {
        row[178+j]=src.widths[j][2]-src.widths[j][3];
        row[189+j]=src.widths[j][3];
    }
    bool check=!row[16] && !r.count && !row[18];
    int mode=check ? (f<34?1:2):0;
    r.standing=(v.drawn && q.cut==v.hand[v.size-1] && (pass||q.kind==1)) ||
               (!v.drawn && pass && f==34);
    if(s<=1) for (int j=0;j<6;++j) row[218+j]=src.changes[mode][j];
    for(int m=0;m<34;++m) for(int j=0;j<4;++j) {
        int val=src.faces[m][j];
        if (s<=1 && j>=2) val=src.changes[mode][6+2*m+j-2];
        if (j==3) val|=src.faces[m][3]&32;
        r.plan[m][j]=val;
        if (r.standing) {
            if (check && s<=1 && j>=2) val=src.changes[2][6+2*m+j-2];
            if (j==3) val&=~32;
            r.reference[m][j]=val;
        }
    }
    add_prices(v,moves,src,q.cut,&r.plan[0][0],discard?nullptr:q.tiles,discard?0:q.size);
}

// One warp per decision. Any riichi/dama subtraction reads the projections
// only after both physical alternatives finished. Duplicate IDs stay masked.
inline void special(const View& v,const Context& c,const Event* moves,const Cut* cuts,
                    const Hand* hands,const Safety* info,const Tokens* tokens,
                    const int8_t* edits_in, Detail* result,int lane,int stride) {
    for(int i=c.start+lane;i<c.end;i+=stride)
        detail(v,c,cuts[i],moves,hands,info,tokens,edits_in,result[i]);
#ifdef __CUDACC_RTC__
    __syncwarp();
#endif
    for(int i=c.start+lane;i<c.end;i+=stride) {
        const auto& q=cuts[i];
        auto& r=result[i];
        if (q.masked) continue;
        if (q.kind==11) {
            for (int j=9;j<17;++j) r.rank[j]-=result[q.partner].rank[j];
        }
        if(q.kind>=3 && q.kind<=5) {
            for (int j=c.start;j<c.end;++j)
                if(cuts[j].action==q.action && result[j].base[15]==0) r.choice[6]=1;
        }
        if (q.kind==1) {
            int best=99, most=0;
            for (int j=c.start;j<c.end;++j) if (cuts[j].kind==1 && !cuts[j].masked) {
                auto* row=result[j].base;
                if (row[15]<best) { best=row[15]; most=0; }
                if (row[15]==best && row[112]>most) most=row[112];
            }
            auto* x=r.shape;
            x[0]=r.base[15]/3.f; x[1]=r.base[15]-best; x[2]=r.base[15]==0;
            x[3]=r.base[111]/10.f; x[4]=r.base[112]/32.f;
            if (!x[1]) x[5]=float(r.base[112]-most)/(most?most:1);
        }
    }
#ifdef __CUDACC_RTC__
    __syncwarp();
#endif
    for(int i=c.start+lane;i<c.end;i+=stride)
        if(cuts[i].kind==1 && cuts[i].declaration)
            for(int j=9;j<17;++j) result[i].rank[j]=0;
}
} // namespace wu

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_quotes(
#else
extern "C" void wu_quotes(
#endif
    const wu::View* views, const wu::Event* moves, const wu::Context* contexts,
    const wu::Cut* cuts, const wt::Hand* hands, const wt::Safety* info,
    const wt::Tokens* tokens, const int8_t* extra, wu::Detail* result, int width, int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x, lane=threadIdx.x, stride=32;
#else
    int lane=0,stride=1;
    for(int i=0;i<count;++i) {
#endif
    const auto& c=contexts[i];
    wu::special(views[c.index],c,moves+c.index*width,cuts,hands,info,tokens,extra,result,lane,stride);
#ifndef __CUDACC_RTC__
    }
#endif
}
