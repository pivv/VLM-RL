// Lossless WU decisions. The device sees physical IDs only while
// joining the public river, melds and hand. No copy number reaches the model.
namespace wu {
using namespace wt;
struct View {
    int seat, dealer, round, honba, sticks, remaining, game, furiten, temp;
    int drawn, size, actions, ndora, moves, before;
    int scores[4], reached[4], twice[4], ippatsu[4], since[4], alive[4], yakuhai[4], bonus[4];
    int river[4][2], declaration[4], hand[14], indicators[5], cuts[14], jobs[14], double_yakuman, pungs[4], begin, end;
};
struct Event {
    int kind, seat, source, drawn, called, size, tiles[4];
};
struct Row {
    float state[89], shape[14][6], situation[14];
    int16_t count, ntokens, choices[14][11], candidates[14][57];
    int16_t riichi[4][3], safety[14][3], rivers[4][34], reference[34][4];
    int16_t outcomes[14][232], plans[14][137];
    float pao[14][3][2];
};
// A pass or kan has one continuation. A chi/pon has one per legal
// follow-up discard. Resolve the greedy actor index only after the preview.
struct ReplyJob {
    int action, kind, job, before, cut, size, tiles[4];
};
struct Reply {
    int16_t outcome[232], plan[137], option[16];
};
static_assert(sizeof(ReplyJob) == 10 * sizeof(int));
static_assert(sizeof(Reply) == 385 * sizeof(int16_t));
static_assert(sizeof(View) == 113 * sizeof(int));
static_assert(sizeof(Event) == 10 * sizeof(int));
static_assert(sizeof(Row) == 6988 * sizeof(int16_t));

inline int face(int tile, int game) {
    return tile/4 + 1 + (!(game&2) && (tile==16 || tile==52 || tile==88) ? 34 : 0);
}
inline int relation(Bits river, int reach, int f) {
    int code = (river >> f) & 1;
    if (f >= 27) return (code | 16) << 7;
    int rank = f%9;
    bool below = rank>=3 && ((river >> (f-3)) & 1);
    bool above = rank<=5 && ((river >> (f+3)) & 1);
    code |= ((rank<3 || below) && (rank>5 || above)) ? 2 : (below || above) ? 4 : 8;
    if (reach>=0 && reach/9==f/9 && (reach==f+3 || reach==f-3)) code |= 32;
    for (int gap=1; gap<=2; ++gap)
        if ((rank>=gap && ((river >> (f-gap)) & 1)) ||
            (rank+gap<9 && ((river >> (f+gap)) & 1))) code |= 32<<gap;
    return code << 7;
}
inline int dora(int indicator) {
    int f = indicator/4;
    if (f<27) return f%9 == 8 ? f-8 : f+1;
    return f==30 ? 27 : f==33 ? 31 : f+1;
}

// Keep the original 34 x 4 replay layout. Low bits contain the original
// goal masks (11/9), width gain (7) and flags (9). Each score uses 14 bits.
// Never attach a score to the standing reference or replacement draws.
inline void add_prices(const View& v,const Event* moves,const Tokens& src,int cut,
                       int16_t* plan,const int* meld=nullptr,int size=0) {
    if(src.outcome[15]>1) return;
    int key=cut>=0 && face(cut,v.game)>34;
    if(src.red_meld) {
        if(!meld && v.moves) {
            const Event& last=moves[v.moves-1];
            if(last.seat==v.seat && (last.kind==5 || last.kind==6)) {
                meld=last.tiles;size=last.size;
            }
        }
        for(int i=0;i<size;++i)
            if(meld[i]==src.red_meld) key|=2;
    }
    for(int d=0;d<34;++d) {
        const auto* p=src.draw_price[key][d];
        unsigned int bits=unsigned(p[0]) | (unsigned(p[1])<<14);
        auto* row=plan+4*d;
        row[0]|=(bits&31)<<11;
        row[1]|=((bits>>5)&127)<<9;
        row[2]|=((bits>>12)&511)<<7;
        row[3]|=(bits>>21)<<9;
    }
}

// Reuse the same structural work as a discard, with the appropriate
// alternative for keeping a closed hand, opening it or drawing a replacement.
inline bool reply(const View& v, const Event* moves, const ReplyJob& r,
                  const Tokens& src, const int8_t* edits_in, const int* held,
                  Row& out, Reply& result) {
    if (src.outcome[15]<=0) return false; // exact wait/price required
    const bool pass=r.kind==2, call=r.kind>=3 && r.kind<=5, kan=r.kind>=5;
    const int a=r.action;
    auto* c=out.choices[a];
    c[0]=r.kind;
    int incoming=-1;
    bool simple=true;
    for (int j=0; j<r.size; ++j) {
        int tile=r.tiles[j], f=tile/4;
        c[2+j]=held[tile];
        if (!held[tile]) incoming=tile;
        result.option[j]=face(tile,v.game);
        simple &= f<27 && f%9>0 && f%9<8;
    }
    if (call) {
        if (incoming<0) return false;
        int f=r.tiles[0]/4;
        // All legal post-call discards must be non-ready to use this path.
        c[7]=f==27+(v.seat+4-v.dealer)%4; c[8]=f==27+v.round/4;
        c[9]=f>=31; c[10]=simple;
        for (int m=v.moves-1; m>=0; --m) {
            if (moves[m].kind<=4 && moves[m].tiles[0]==incoming) {
                out.candidates[a][1]=(moves[m].seat+4-v.seat)%4;
                break;
            }
        }
    }
    if (!pass) {
        out.candidates[a][0]=face(call ? incoming : r.tiles[r.size-1],v.game);
        result.option[13]=!kan; result.option[14]=kan;
        for (int j=0;j<4;++j) result.option[15]|=v.ippatsu[j];
    }
    auto* row=result.outcome;
    for (int b=0;b<232;++b) row[b]=src.outcome[b];
    row[0]=a+1; row[19]=kan;
    int f=r.cut<0 ? 34 : r.cut/4;
    if (f<34) {
        row[1]=face(r.cut,v.game);
        row[168]=v.alive[0] && ((orphans>>f)&1);
    } else if (pass) {
        row[20]=v.temp; row[21]=v.furiten;
    }
    if (pass && row[16]) {
        row[151]=1; row[152]=1;
        row[154]=row[156]=row[111]; row[155]=row[157]=row[112];
    }
    for (int b=0; b<9; ++b) row[159+b]=edits_in[r.before*edits+f*edit_width+b];
    for (int b=172;b<178;++b) row[b]=0;
    auto* plan=result.plan+1;
    if (kan || v.remaining<5) {
        clear_route_draws(row);
        for (int b=178;b<224;++b) row[b]=0;
        if (kan) for (int m=0;m<34;++m) plan[m*4+3]=65 | (src.faces[m][3]&32);
        return true;
    }
    for (int j=0;j<11;++j) if (src.widths[j][0]>0) {
        row[178+j]=src.widths[j][2]-src.widths[j][3];
        row[189+j]=src.widths[j][3];
    }
    for (int m=0;m<34;++m) for (int b=0;b<4;++b) {
        int value=src.faces[m][b];
        plan[m*4+b]=value;
        if (pass && f==34) out.reference[m][b]=b==3 ? value & ~32 : value;
    }
    add_prices(v,moves,src,r.cut,plan,r.tiles,r.size);
    return true;
}

// Positive counts are plain cuts. Negative counts are response banks.
// A zero count can still carry a complete public observation for exact quotes.
inline void assemble(const View& v, const Event* moves, const Hand* hands,
                     const Safety& safety, const Tokens* features, const int8_t* edits_in,
                     Row& out, int16_t (*t)[12], const ReplyJob* jobs, Reply* replies) {
    const Hand& base = hands[v.before];
    int best=99, most=0;
    bool exact=false;
    for (int i=0; i<v.actions; ++i) {
        const auto* x = features[v.jobs[i]].outcome;
        if (x[15]<=0) exact=true;
        if (x[15]<best) { best=x[15]; most=0; }
        if (x[15]==best && most<x[112]) most=x[112];
    }
    auto* s = out.state;
    auto* facts = out.situation;
    facts[0]=v.furiten; facts[1]=v.temp;
    for (int i=0; i<4; ++i) {
        s[i] = float(v.scores[i]-250)/250;
        s[4+i]=v.reached[i];
        s[8+i]=((i+v.seat)%4==v.dealer);
        s[12+i]=((i+v.seat)%4==0);
        out.riichi[i][0]=v.twice[i]; out.riichi[i][1]=v.ippatsu[i]; out.riichi[i][2]=v.since[i];
        facts[2+i*3]=v.alive[i]; facts[3+i*3]=v.yakuhai[i]/5.f; facts[4+i*3]=v.bonus[i]/8.f;
        Bits r = v.river[i][0] | Bits(v.river[i][1])<<17;
        for (int f=0; f<34; ++f) out.rivers[i][f]=relation(r,v.declaration[i],f);
    }
    s[16]=v.round/12.f; s[17]=v.honba/5.f; s[18]=v.sticks/4.f; s[19]=v.remaining/70.f;
    s[88]=(v.game&8)!=0;
    int held[136]={}, loss[34]={}, total=v.bonus[0];
    for (int j=0; j<v.ndora; ++j) {
        int tile = v.indicators[j];
        ++loss[dora(tile)];
        t[14+j][0]=2; t[14+j][1]=face(tile,v.game);
    }
    for (int f=0; f<34; ++f) { s[54+f]=base.seen[f]*.25f; }
    for (int i=0; i<v.size; ++i) {
        int tile=v.hand[i], f=tile/4;
        held[tile]=i+1; s[20+f]+=.25f;
        t[i][0]=1; t[i][1]=face(tile,v.game); t[i][7]=v.drawn && i+1==v.size;
        total+=loss[f]+(t[i][1]>34);
        // Conditional full liability and third-party ron, in 8000 units.
        // A public quote does not include any unseen tiles or ura.
        if (v.remaining && f>=27 && base.seen[f]<=2) for (int j=1;j<4;++j) {
            int family=f<31?15:112, missing=family & ~v.pungs[j];
            if (v.reached[j] || missing!=(1<<(f-27))) continue;
            int amount=(f<31 && v.double_yakuman?160:80)*
                       ((v.seat+j)%4==v.dealer ? 6:4);
            out.pao[i][j-1][0]=(amount+3*v.honba)/80.f;
            out.pao[i][j-1][1]=(amount/2+3*v.honba)/80.f;
        }
        for (int j=0; j<3; ++j) out.safety[i][j]=safety.immediate[j+1][f];
    }
    int pos=14+v.ndora, next[4]={}, pon[34]={}, thrown[136]={};
    for (int k=0; k<v.moves; ++k) {
        const Event& e=moves[k];
        int seat=(e.seat+4-v.seat)%4, start=0, slot=0;
        if (e.kind==9) { start=3; slot=pon[e.tiles[3]/4]; if (!slot) return; }
        else if (e.kind>=5) {
            slot=4*seat+(++next[seat]);
            if (e.kind==6) pon[e.tiles[0]/4]=slot;
        } else thrown[e.tiles[0]]=pos;
        if (slot) t[pos][10]=e.size;
        for (int i=start; i<e.size; ++i) {
            int tile=e.tiles[i];
            auto* z=t[pos++];
            z[0]=e.kind; z[1]=face(tile,v.game); z[5]=seat; z[6]=v.moves-k;
            z[8]=e.source<0 ? 0 : (e.source+4-v.seat)%4;
            if (!slot) { z[7]=e.drawn; continue; }
            z[9]=slot; z[11]=3+(e.kind==5 ? i-e.called : 0);
            if (e.kind<=7 && e.called==i) {
                z[7]=2;
                if (thrown[tile]) t[thrown[tile]][9]=slot;
            }
        }
    }
    out.ntokens=pos;
    if (v.begin<v.end) {
        for (int j=v.begin; j<v.end; ++j)
            if (!reply(v,moves,jobs[j],features[jobs[j].job],edits_in,held,out,replies[j])) exact=true;
        if (!exact) out.count=-1;
        return;
    }
    bool used[2][69]={};
    for (int i=0; i<v.actions; ++i) {
        int tile=v.cuts[i], f=tile/4, id=face(tile,v.game);
        int drawn=v.drawn && tile==v.hand[v.size-1];
        const auto& src=features[v.jobs[i]];
        if (used[drawn][id]) continue;
        used[drawn][id]=true;
        int sh=src.outcome[15], copies=src.outcome[112];
        if (sh<=0) continue;
        int j=out.count++;
        for (int l=0; l<v.size; ++l) if (v.hand[l]/4==f) {
            auto* a=out.shape[l];
            a[0]=sh/3.f; a[1]=sh-best; a[2]=sh==0; a[3]=src.outcome[111]/10.f;
            a[4]=copies/32.f; a[5]=sh==best ? float(copies-most)/(most ? most : 1) : 0;
        }
        out.choices[i][0]=1; out.choices[i][2]=held[tile];
        auto* c=out.candidates[i]; c[0]=id;
        for (int g=0; g<11; ++g) for (int b=0; b<4; ++b) c[2+g*4+b]=src.widths[g][b];
        c[54]=loss[f]; c[55]=id>34; c[56]=total-c[54]-c[55];
        auto* row=out.outcomes[j];
        for (int b=0; b<232; ++b) row[b]=src.outcome[b];
        row[0]=i+1;
        for (int b=0; b<9; ++b) row[159+b]=edits_in[v.before*edits+f*edit_width+b];
        row[168]=v.alive[0] && ((orphans>>f)&1);
        auto* plan=out.plans[j]; plan[0]=j+1;
        if (v.remaining<=1) for(int c=172;c<178;++c) row[c]=0;
        if (v.remaining<5) {
            clear_route_draws(row);
            // No full turn remains for a draw forecast. Preserve reserves
            // and ukeire, including draws that would make a dead wait.
            for(int c=178;c<224;++c) row[c]=0;
            continue;
        }
        for (int m=0; m<34; ++m) for (int b=0; b<4; ++b) {
            int value=src.faces[m][b];
            plan[1+m*4+b]=value;
            if (drawn) {
                if (b==3) value &= ~32;
                if (b>=2 && sh==1 && !row[16] && !row[18]) value=src.changes[2][6+2*m+b-2];
                out.reference[m][b]=value;
            }
        }
        add_prices(v,moves,src,tile,plan+1);
    }
    // Preserve every non-ready cut even if another choice needs exact
    // pricing. Its one-based parent ID indexes the original legal list.
    if (exact) out.count=0;
}
} // namespace wu

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_discard(
#else
extern "C" void wu_discard(
#endif
    const wu::View* views, const wu::Event* events, const wt::Hand* hands,
    const wt::Safety* safety, const wt::Tokens* tokens, const int8_t* extra,
    wu::Row* out, int16_t* public_rows, const wu::ReplyJob* jobs, wu::Reply* replies, int stride, int width, int n
#ifdef __CUDACC_RTC__
    ,const int* live
#endif
    ) {
#ifdef __CUDACC_RTC__
    if (live) {
        n=live[3];stride=live[5];width=live[6];
        public_rows=reinterpret_cast<int16_t*>(out+n);
        replies=reinterpret_cast<wu::Reply*>(public_rows+n*width*12);
    }
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
#else
    for (int i=0; i<n; ++i) {
#endif
    // A projected chi/pon changes only our own cycle of temporary safety.
    // Other players' safety and every durable reserve remain unchanged.
    if (views[i].size)
        wu::assemble(views[i], events+i*stride, hands, safety[hands[views[i].before].lane], tokens, extra, out[i],
                 reinterpret_cast<int16_t (*)[12]>(public_rows+i*width*12),jobs,replies);
#ifndef __CUDACC_RTC__
    }
#endif
}
