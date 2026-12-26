// Lossless ordinary WU decisions. The device sees physical IDs only while
// joining the public river, melds and hand. No copy number reaches the model.
namespace wu {
using namespace wt;
struct View {
    int seat, dealer, round, honba, sticks, remaining, game, furiten, temp;
    int drawn, size, actions, ndora, moves, before;
    int scores[4], reached[4], twice[4], ippatsu[4], since[4], alive[4], yakuhai[4], bonus[4];
    int river[4][2], declaration[4], hand[14], indicators[5], cuts[14], jobs[14];
};
struct Event {
    int kind, seat, source, drawn, called, size, tiles[4];
};
struct Row {
    float state[89], shape[14][6], situation[14];
    int16_t count, ntokens, choices[14][11], candidates[14][57];
    int16_t riichi[4][3], safety[14][3], rivers[4][34], reference[34][4];
    int16_t outcomes[14][232], plans[14][137];
};
static_assert(sizeof(View) == 106 * sizeof(int));
static_assert(sizeof(Event) == 10 * sizeof(int));
static_assert(sizeof(Row) == 6820 * sizeof(int16_t));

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

// One lane per decision. A zero count asks the exact quote path to take
// over before any row is exposed. In particular never approximate tenpai.
inline void assemble(const View& v, const Event* moves, const Hand* hands,
                     const Safety& safety, const Tokens* features, const int8_t* edits_in,
                     Row& out, int16_t (*t)[12]) {
    if (!v.actions) return;
    const Hand& base = hands[v.before];
    int best=99, most=0;
    for (int i=0; i<v.actions; ++i) {
        const auto* x = features[v.jobs[i]].outcome;
        if (x[15]<=0) return;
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
    for (int f=0; f<34; ++f) { s[20+f]=base.h[f]*.25f; s[54+f]=base.seen[f]*.25f; }
    for (int i=0; i<v.size; ++i) {
        int tile=v.hand[i], f=tile/4;
        held[tile]=i+1;
        t[i][0]=1; t[i][1]=face(tile,v.game); t[i][7]=v.drawn && i+1==v.size;
        total+=loss[f]+(t[i][1]>34);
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
    bool used[2][69]={};
    for (int i=0; i<v.actions; ++i) {
        int tile=v.cuts[i], f=tile/4, id=face(tile,v.game);
        int drawn=v.drawn && tile==v.hand[v.size-1];
        const auto& src=features[v.jobs[i]];
        if (used[drawn][id]) continue;
        used[drawn][id]=true;
        int j=out.count++;
        int sh=src.outcome[15], copies=src.outcome[112];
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
        for (int b=0; b<9; ++b) row[159+b]=edits_in[v.before*edits+f*9+b];
        row[168]=v.alive[0] && ((orphans>>f)&1);
        auto* plan=out.plans[j]; plan[0]=j+1;
        for (int m=0; m<34; ++m) for (int b=0; b<4; ++b) {
            int value=src.faces[m][b];
            plan[1+m*4+b]=value;
            if (drawn) {
                if (b==3) value &= ~32;
                if (b>=2 && sh==1 && !row[16] && !row[18]) value=src.changes[2][6+2*m+b-2];
                out.reference[m][b]=value;
            }
        }
    }
}
} // namespace wu

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_discard(
#else
extern "C" void wu_discard(
#endif
    const wu::View* views, const wu::Event* events, const wt::Hand* hands,
    const wt::Safety* safety, const wt::Tokens* tokens, const int8_t* extra,
    wu::Row* out, int16_t* public_rows, int stride, int width, int n) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
#else
    for (int i=0; i<n; ++i) {
#endif
    // A projected chi/pon changes only our own cycle of temporary safety.
    // Other players' safety and every durable reserve remain unchanged.
    if (views[i].actions)
        wu::assemble(views[i], events+i*stride, hands, safety[hands[views[i].before].lane], tokens, extra, out[i],
                 reinterpret_cast<int16_t (*)[12]>(public_rows+i*width*12));
#ifndef __CUDACC_RTC__
    }
#endif
}
