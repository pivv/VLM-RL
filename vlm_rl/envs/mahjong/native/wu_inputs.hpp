// Assemble both policy passes on the resident device. Jobs for a parent are
// consecutive in action order. For chi/pon/decline their inner order is the
// physical discard order of the projected hand (including masked copies).
namespace wu_inputs {
using namespace wu;
using wu_jobs::Meta;

struct Extent { int actions, outcomes, special, plans, preview, shared, reach, error; };
static_assert(sizeof(Extent)==8*sizeof(int));

// Compute a bound before the preview. Only one continuation can contribute
// prices for a given action. Do not concatenate the costs of alternatives.
inline void measure(const Meta& m, const Row& row, const Cut* jobs,
                    const Detail* details, int start, Extent& e) {
    int end=start+m.prices, legal=0;
    for(int i=start;i<end;) {
        const auto& q=jobs[i];
        int k=i+1, n=1;
        while(k<end && jobs[k].action==q.action) ++k;
        if(q.action!=e.actions++) e.error=1;
        if(!q.masked) {
            if(row.count<=0) for(int j=i;j<k;++j) {
                if(details[j].count>n) n=details[j].count;
                if(!details[j].choice[0] || details[j].base[0]!=q.action+1) e.error=1;
            }
            e.outcomes+=n;
            e.special+=q.kind!=1;
            ++legal;
        }
        i=k;
    }
    e.plans=legal;
    e.reach=m.reach;
    e.preview=m.reach || m.post>0 || (m.post==0 && legal>1);
    e.shared=e.preview && m.post<=0;
    if(!legal || row.ntokens<=0 || (row.count>0 && row.count!=legal)) e.error=1;
}

inline void copy_prices(const Detail& d,int16_t* rows,int16_t* ipp,int tid,int step) {
    for(int i=0;i<(d.count?d.count:1);++i) {
        const auto& p=d.prices[i];
        for(int j=tid;j<232;j+=step) {
            int x=d.base[j];
            if(d.count) {
                if(j==2) x=p.token;
                if(j==3) x=p.mode;
                if(j==22) x=p.copies;
                if(j==23) x=p.points;
                if(j==24) x=p.han;
                if(j==25) x=p.fu;
                if(j>=26 && j<81) x=(p.yaku[(j-26)/16]>>((j-26)%16))&1;
            }
            rows[232*i+j]=x;
        }
        if(d.count) for(int j=tid;j<2;j+=step) ipp[2*i+j]=p.ippatsu[j];
    }
}

// One warp owns one observation. The actor has already chosen the preview
// indices. The two indices at a declaration intentionally use different masks.
inline void build(int i,int b,int tid,int step,int lanes,const Meta* meta,
                  const View* views,const Row* rows,const Cut* jobs,const Detail* d,
                  const int* starts,const int* posts,const Extent* extent,
                  const int* preview,const float* picks,int actions,int outcomes,
                  int plans,int16_t* choices,int16_t* candidates,int16_t* result,
                  int16_t* draws,int16_t* boundaries,int16_t* ipp,int16_t* masks,
                  int16_t* current,int16_t* standing,float* risks,float* quotes,
                  float* shape,int16_t* flags,int* source,int* links) {
    const auto& m=meta[i];
    const auto& v=views[i];
    const auto& r=rows[i];
    bool main=picks!=nullptr, direct=r.count>0;
    int begin=starts[i], end=begin+m.prices;
    int ref=-1, baseline=-1;
    const int16_t* now=nullptr;
    int first=main ? lanes+posts[i] : 0;
    int last=main ? lanes+posts[i+1] : 0;
    if(!tid) {
        source[b]=i;
        flags[b*3]=jobs[begin].kind==2 ? jobs[end-1].kind+2 : 3;
        if(!main && extent[i].shared) links[m.lane]=b+1;
    }
    for(int j=tid;j<84;j+=step) shape[84*b+j]=r.shape[j/6][j%6];
#ifdef __CUDACC_RTC__
    __syncwarp();
#endif
    int pos=0, ord=0, decline=-1;
    int plain=main && m.reach ? int(picks[17*(preview[i]-1)]) : -1;
    if(!tid && plain>=0) {
        flags[3*b+1]=plain+1;
        flags[3*b+2]=1+int(picks[17*(preview[i]-1)+1]);
    }
    for(int j=begin;j<end;) {
        int a=jobs[j].action, k=j+1;
        while(k<end && jobs[k].action==a) ++k;
        int dest=b*actions+a, sel=j;
        if(main && first<last && meta[first].post==a) {
            if(extent[first].preview) {
                const float* pick=picks+17*(preview[first]-1);
                sel+=int(pick[0]);
                for(int z=tid;z<(a?15:12);z+=step) risks[dest*16+z+1]=pick[2+z];
            } else {
                while(sel+1<k && jobs[sel].masked) ++sel;
                if(!tid) for(int z=0;z<v.size;++z)
                    if(v.hand[z]==jobs[sel].cut) risks[dest*16]=z+1;
            }
            ++first;
        }
        if(m.forced && !a && !tid) risks[dest*16]=v.size;
        const Cut& q=jobs[sel];
        const Detail& x=d[sel];
        const auto* c=direct ? r.choices[a] : x.choice;
        const auto* cand=direct ? r.candidates[a] : x.candidate;
        for(int z=tid;z<11;z+=step) choices[dest*11+z]=c[z];
        for(int z=tid;z<57;z+=step) candidates[dest*57+z]=cand[z];
        if(!direct) {
            for(int z=tid;z<33;z+=step) quotes[dest*33+z]=x.rank[z];
            if(!tid) for(int z=0;z<34;++z) masks[dest]|=x.codes[z];
            if(x.standing) ref=sel;
        }
        if(!q.masked) {
            if(q.kind==1 && !direct)
                for(int z=tid;z<v.size*6;z+=step) if(v.hand[z/6]/4==q.cut/4)
                    shape[84*b+z]=x.shape[z%6];
            int slot=b*plans+ord;
            if(a==plain) decline=ord;
            int count=direct || !x.count ? 1 : x.count;
            auto* out=result+232*(b*outcomes+pos);
            if(direct) {
                for(int z=tid;z<232;z+=step) out[z]=r.outcomes[ord][z];
            } else copy_prices(x,out,ipp+2*(b*outcomes+pos),tid,step);
            for(int z=tid;z<136;z+=step)
                draws[136*slot+z]=direct ? r.plans[ord][z+1] : x.plan[z/4][z%4];
            pos+=count;
            if(!tid) boundaries[slot]=pos;
            // Current 13-tile facts are independent of the chosen preview.
            if((q.kind==1 && v.drawn && q.cut==v.hand[v.size-1]) ||
               (q.kind==2 && !v.drawn && v.size%3==1) ||
               (m.forced && !a)) {
                now=direct ? r.outcomes[ord] : x.base;
                if(!direct) baseline=sel;
            }
            ++ord;
        }
        j=k;
    }
    if(decline>=0) for(int z=tid;z<136;z+=step)
        draws[136*(b*plans+ord)+z]=draws[136*(b*plans+decline)+z];
    const Row* orig=&r;
    if(main && v.drawn && posts[i]<posts[i+1] && !meta[lanes+posts[i]].post) {
        int idx=lanes+posts[i];
        orig=rows+idx;
        ref=-1;
        for(int j=starts[idx];j<starts[idx+1];++j) if(jobs[j].cut==v.hand[v.size-1]) {
            if(orig->count>0) {
                for(int y=0;y<orig->count;++y) if(orig->outcomes[y][0]==jobs[j].action+1)
                    now=orig->outcomes[y];
            } else {
                if(d[j].standing) ref=j;
                baseline=j;
                now=d[j].base;
            }
        }
    }
    for(int z=tid;z<136;z+=step)
        standing[136*b+z]=ref>=0 ? d[ref].reference[z/4][z%4] : orig->reference[z/4][z%4];
    for(int z=tid;z<34;z+=step) {
        int16_t* x=current+102*b+z;
        x[0]=now ? now[15] : -1;
        if(!now) continue;
        x[34]=(now[169+z/12]>>(z%12))&1;
        if(!now[15] && baseline>=0 && d[baseline].codes[z])
            x[68]=(d[baseline].codes[z]&127)|r.rivers[0][z];
    }
}
} // namespace wu_inputs

// Project the price bank before reading the schedule. With a fixed front,
// offset rows have pitch capacity+1. The last padded offset is still the
// number of real jobs. Inactive views never dereference a stale table.
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_input_prices(
#else
extern "C" void wu_input_prices(
#endif
    const wu_table::Table* states,const wu_resident::Spec* specs,
    const wu_jobs::Meta* meta,const wu_resident::Form* forms,const int* offsets,
    const int* starts,const int* utility,const wu::View* views,const wu::Event* events,
    const wt::Hand* hands,const wt::Safety* safe,const wt::Tokens* tokens,
    const int8_t* extra,const wu::Row* rows,wu::Cut* jobs,wu::Detail* details,
    wu_inputs::Extent* extent,const int* live,int capacity,int stride,int count,int fixed) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x, tid=threadIdx.x, step=32;
    if(fixed && i>=live[3]) return;
    __shared__ wu::Context c;
#else
    int tid=0,step=1;
    for(int i=0;i<(fixed?live[3]:count);++i) {
    wu::Context c;
#endif
    const auto& spec=specs[i];
    const auto& t=states[spec.slot];
    int start=starts[i];
    bool price=rows[i].count<=0;
    if(!tid) {
        wu_jobs::price(t.o,spec,meta[i],forms,offsets,capacity,start,jobs);
        if(price) {
            c={};
            wu_jobs::context(t,spec,i,start,starts[i+1],utility,c);
        }
    }
#ifdef __CUDACC_RTC__
    __syncwarp();
#endif
    if(price) {
        for(int j=start+tid;j<starts[i+1];j+=step) {
            // Only scored candidates need a cleared record. The common
            // discard path reads the existing compact Row instead.
            details[j]={};
        }
#ifdef __CUDACC_RTC__
        __syncwarp();
#endif
        wu::special(views[i],c,events+i*(fixed?live[5]:stride),jobs,hands,safe,
                    tokens,extra,details,tid,step);
#ifdef __CUDACC_RTC__
        __syncwarp();
#endif
    }
    if(!tid) wu_inputs::measure(meta[i],rows[i],jobs,details,start,extent[i]);
#ifndef __CUDACC_RTC__
    }
#endif
}

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_input_fill(
#else
extern "C" void wu_input_fill(
#endif
    const wu_jobs::Meta* meta,const wu::View* views,const wu::Row* rows,
    const wu::Cut* jobs,const wu::Detail* details,const int* starts,const int* posts,
    const wu_inputs::Extent* extent,const int* preview,const float* picks,
    int16_t* choices,int16_t* candidates,int16_t* result,int16_t* draws,int16_t* ends,
    int16_t* ipp,int16_t* masks,int16_t* current,int16_t* standing,float* risks,
    float* quotes,float* shape,int16_t* flags,int* source,int* links,
    int actions,int outcomes,int plans,int lanes,int count,int main) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x, tid=threadIdx.x, step=32;
#else
    int tid=0,step=1;
    for(int i=0;i<count;++i) {
#endif
    if(main || extent[i].preview) {
        int b=main ? i : preview[i]-1;
        wu_inputs::build(i,b,tid,step,lanes,meta,views,rows,jobs,details,starts,posts,
            extent,preview,main?picks:nullptr,actions,outcomes,plans,choices,candidates,
            result,draws,ends,ipp,masks,current,standing,risks,quotes,shape,flags,source,links);
    }
#ifndef __CUDACC_RTC__
    }
#endif
}
