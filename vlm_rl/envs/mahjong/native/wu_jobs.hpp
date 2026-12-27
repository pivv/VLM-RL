// Build the ragged continuation plan from resident tables. The counting and
// writing passes share all enumeration logic. Physical options and structural
// cuts have separate indices (red fives, drawn copies, equal chi shapes).
namespace wu_jobs {
using namespace wu_table;
using wu_resident::Spec;
using wu_resident::Form;
struct Size {int forms,base,posts,replies,moves,width;};
struct Meta {
    int lane,post,n,tiles[14],reach,forced,drawn,size,last,begin,end,prices;
};
static_assert(sizeof(Meta)==25*sizeof(int));
inline int length(int k) {
    return k==Pass || k==Nine?0:k<=Ron?1:k<=Pon?3:4;
}
inline int index(int k) {
    const int mapping[]={2,1,11,9,8,3,4,5,6,7,10};
    return mapping[k];
}
inline int low(Option a) {
    int f=a.tile()/4;
    for(int j=1;j<length(a.kind());++j) if(a.tile(j)/4<f) f=a.tile(j)/4;
    return f;
}
inline bool plain(const Output& o,Option a) {
    if(o.game&2) return true;
    for(int j=0;j<length(a.kind());++j)
        if(wu::face(a.tile(j),o.game)>34) return false;
    return true;
}
inline bool duplicate(const Output& o,int j) {
    const Player& p=o.p[o.turn];
    auto a=o.choices[j];int k=a.kind();
    for(int z=0;z<j;++z) {
        auto b=o.choices[z];
        if(k!=b.kind() || low(a)!=low(b) || plain(o,a)!=plain(o,b)) continue;
        if((k==Cut||k==Reach) && (p.flags&Drawn) &&
           (a.tile()==p.hand[p.size-1])!=(b.tile()==p.hand[p.size-1])) continue;
        return true;
    }
    return false;
}
inline int follow(const Output& o,int j,int* tiles) {
    auto a=o.choices[j];auto& p=o.p[o.turn];
    if(!j && p.size%3==2) {
        if(p.flags&Reached) {tiles[0]=p.hand[p.size-1];return 1;}
        for(int k=0;k<p.size;++k) tiles[k]=p.hand[k];
        return p.size;
    }
    if(a.kind()!=Chi && a.kind()!=Pon) return 0;
    int c=a.called(),base=a.tile(c)/4,n=0;
    for(int i=0;i<p.size;++i) {
        int t=p.hand[i],f=t/4;
        if(wu_resident::consumed(a,t) || f==base) continue;
        if(a.kind()==Chi && f/9==base/9 &&
           ((!c && f==base+3) || (c==2 && f==base-3))) continue;
        tiles[n++]=t;
    }
    return n;
}
inline int unique(int tile,int* seen,int& count,int action,int lane,Form* forms) {
    int& j=seen[tile/4];
    if(!j) {
        if(forms) forms[count]={lane,action,tile/4};
        j=++count;
    }
    return j-1;
}
inline void layout(const Table& t,int slot,int wall,int lane,Size& s,Spec* specs,
                   Form* forms,wu::ReplyJob* replies,Meta* meta) {
    const auto& o=t.o;
    const auto& p=o.p[o.turn];
    bool reached=p.flags&Reached, drawn=p.flags&Drawn;
    const int firstBase=s.base;
    bool addedCall=false;
    s.moves=t.length;s.width=19;
    for(int j=0;j<t.length;++j) {
        int k=t.history[j].kind();
        s.width+=k==Added?1:length(k);
    }
    Spec q={slot,wall,-1,s.forms,s.replies,s.replies,0};
    Meta info={lane,-1};
    info.size=p.size;info.drawn=drawn;info.last=p.hand[p.size-1];
    if(o.kind==Cut) {
        int seen[34]={};
        q.before=s.base++;
        if(forms) forms[q.before]={lane,0,-1};
        for(int j=0;j<o.n;++j) {
            auto a=o.choices[j];
            if(a.kind()==Reach) info.reach=1;
            int job=unique(a.tile(),seen,s.forms,0,lane,forms);
            if(j<14) {q.jobs[j]=job;info.tiles[j]=a.tile();}
        }
        q.n=reached || info.reach || o.n>14?0:o.n;
        info.n=q.n;
        info.prices=o.n;
    } else {
        bool fast=!reached && o.n<=14 && o.kind>=Chi && o.kind<=Added;
        for(int j=0;j<o.n;++j) {
            Option a=o.choices[j];
            int k=a.kind();
            if(duplicate(o,j) || k==Ron || k==Tsumo || k==Nine) {
                ++info.prices;continue;
            }
            Meta post={lane,j};
            int n=follow(o,j,post.tiles);
            info.prices+=n?n:1;
            // A new color variant has different ownership but the same
            // structural form. Reuse the original lane/face job.
            int group=j;
            for(int z=1;z<j;++z) if(o.choices[z].kind()==k && low(o.choices[z])==low(a)) {
                group=z;break;
            }
            int base=s.forms;
            int seen[34]={};
            if(group!=j) {
                // Counting needs only multiplicities. Writing uses earlier
                // columns of this lane, never an uninitialized later column.
                if(forms) {
                    for(int i=q.before;i<s.forms;++i)
                        if(forms[i].action==group && forms[i].cut>=0) seen[forms[i].cut]=i+1;
                    if(n) for(int i=s.base-1;i>=firstBase;--i)
                        if(forms[i].lane==lane && forms[i].action==group) {base=i;break;}
                }
            } else if(n) {
                base=s.base++;
                if(forms) forms[base]={lane,j,-1};
            } else {
                if(forms) forms[s.forms]={lane,j,-1};
                ++s.forms;
            }
            Spec next={slot,wall,j,base,0,0,n};
            for(int z=0;z<(n?n:1);++z) {
                int tile=n?post.tiles[z]:-1;
                int job=n?(group==j?unique(tile,seen,s.forms,j,lane,forms):seen[tile/4]-1):base;
                if(n) next.jobs[z]=job;
                if(fast) {
                    if(replies) {
                        wu::ReplyJob jobrow={j,index(k),job,base,tile,length(k)};
                        for(int u=0;u<length(k);++u) jobrow.tiles[u]=a.tile(u);
                        replies[s.replies]=jobrow;
                    }
                    ++s.replies;
                }
            }
            if(!n) continue;
            if(!j && n==1) {info.forced=post.tiles[0]+1;continue;}
            if(j) {
                s.moves=t.length+1;
                addedCall=true;
            }
            if(specs) {
                post.n=post.prices=n;
                post.drawn=!j && drawn;
                post.size=p.size-(j?2:0);
                post.last=info.last;
                specs[s.posts]=next;
                meta[s.posts]=post;
            }
            ++s.posts;
        }
        q.end=s.replies;
        info.begin=q.begin;info.end=q.end;
    }
    if(addedCall) s.width+=3;
    if(specs) {specs[lane]=q;meta[lane]=info;}
}
} // namespace wu_jobs

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_count_jobs(
#else
extern "C" void wu_count_jobs(
#endif
    const wu_table::Table* states,const int* routes,wu_jobs::Size* sizes,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
#else
    for(int i=0;i<count;++i) {
#endif
    int slot=routes[2*i];
    // Negative slots are pending redeals, settled tables or forced trials.
    // Their zero-filled rows must never read an ended player's hand.
    if(slot>=0)
        wu_jobs::layout(states[slot],slot,routes[2*i+1],i,sizes[i],nullptr,nullptr,nullptr,nullptr);
#ifndef __CUDACC_RTC__
    }
#endif
}

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_expand_jobs(
#else
extern "C" void wu_expand_jobs(
#endif
    const wu_table::Table* states,const int* routes,const int* offsets,
    wu_resident::Spec* specs,wu_resident::Form* forms,wu::ReplyJob* replies,
    wu_jobs::Meta* meta,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
#else
    for(int i=0;i<count;++i) {
#endif
    int slot=routes[2*i];
    wu_jobs::Size s={offsets[i],offsets[count]+offsets[count+1+i],
                     count+offsets[2*(count+1)+i],offsets[3*(count+1)+i]};
    wu_jobs::layout(states[slot],slot,routes[2*i+1],i,s,specs,forms,replies,meta);
#ifndef __CUDACC_RTC__
    }
#endif
}

namespace wu_jobs {
inline void context(const Table& t,const Spec& q,int i,int begin,int stop,
                    const int* utility,wu::Context& c) {
    const auto& o=t.o; int s=o.turn;
    c.index=i;c.start=begin;c.end=stop;c.first=q.post<=0;
    for(int j=0;j<4;++j) c.utility[j]=utility[j];
    int red=0,own=0;
    if(!(o.game&2)) {
        for(int j=0;j<o.ndora;++j) {
            int z=o.dora[j];if(wu::face(z,o.game)>34) red|=1<<(z/36);
        }
        for(int j=0;j<o.p[s].size;++j) {
            int z=o.p[s].hand[j];if(wu::face(z,o.game)>34) own|=1<<(z/36);
        }
    }
    for(int j=0;j<t.length+(q.post>0);++j) {
        auto m=j<t.length?t.history[j]:o.choices[q.post];
        int seat=j<t.length?(m.code>>12)&3:s;
        if(m.kind()>Reach || seat==s) c.first=0;
        for(int k=0;k<length(m.kind());++k) {
            int z=m.tile(k);
            if(wu::face(z,o.game)>34) {
                red|=1<<(z/36);
                if(m.kind()>Reach && seat==s) own|=1<<(z/36);
            }
        }
    }
    c.visible_red=red|own;
    c.red=(own&1)+((own>>1)&1)+((own>>2)&1);
    if(q.post>=0 || (o.kind!=Ron && o.kind!=Tsumo)) return;
    auto& w=o.wins[o.accepted];
    c.han=w.han;c.fu=w.fu;
    for(int j=0;j<4;++j) {
        c.payments[j]=w.delta[(s+j)%4];c.win|=w.delta[j]!=0;
        c.yaku[j]=int((w.mask()>>(16*j))&65535);
    }
    c.points=c.win?w.delta[s]-3*o.honba-10*o.sticks:0;
    c.terminal=w.ends;c.ura=(o.p[s].flags&Reached) && !w.yakuman && w.han<13;
    c.pass_ron=o.kind==Ron;
    if(c.pass_ron && c.win) for(int j=0;j<4;++j) if(j!=s && j!=w.source) {
        bool possible=true;
        for(int z=0;z<t.length;++z) {
            auto a=t.history[z];
            if(((a.code>>12)&3)==j && a.kind()<=Reach && a.tile()/4==o.choices[1].tile()/4)
                possible=false;
        }
        c.multiple|=possible;
    }
}
inline void price(const Output& o,const Spec& q,const Meta& m,const Form* forms,
                  const int* offsets,int lanes,int start,wu::Cut* cuts) {
    int lane=m.lane, at=start;
    bool post=q.post>=0;
    for(int j=0;j<(post?m.n:o.n);++j) {
        auto a=post?option(Cut,m.tiles[j]):o.choices[j];
        int k=a.kind(),group=post?q.post:(o.kind==Cut?0:j);
        bool discard=k==Cut || k==Reach;
        int masked=0,declared=0;
        if(post) {
            for(int l=0;l<j;++l)
                if(wu::face(m.tiles[l],o.game)==wu::face(m.tiles[j],o.game) &&
                   (!m.drawn || ((m.tiles[l]==m.last)==(m.tiles[j]==m.last)))) masked=1;
        } else {
            masked=duplicate(o,j);
            if(discard) for(int l=0;l<o.n;++l)
                if(o.choices[l].kind()==Reach && o.choices[l].tile()==a.tile())
                    declared=k==Reach?1:-1;
        }
        if(group>0) for(int l=1;l<group;++l)
            if(o.choices[l].kind()==o.choices[group].kind() && low(o.choices[l])==low(o.choices[group])) {
                group=l;break;
            }
        int tiles[14];
        int n=discard || masked?0:follow(o,j,tiles);
        for(int l=0;l<(n?n:1);++l) {
            int z=discard?a.tile():n?tiles[l]:-1;
            wu::Cut r={j,index(k),declared,masked,length(k),{},-1,-1,z,-1};
            for(int f=0;f<r.size;++f) r.tiles[f]=a.tile(f);
            if(!masked && k!=Tsumo && k!=Ron && k!=Nine) {
                for(int f=offsets[lane];f<offsets[lane+1];++f)
                    if(forms[f].action==group && forms[f].cut==(z<0?-1:z/4)) {r.job=f;break;}
                if(z<0) r.before=r.job;
                else {
                    int p=lanes+1+lane;
                    for(int f=offsets[lanes]+offsets[p];f<offsets[lanes]+offsets[p+1];++f)
                        if(forms[f].action==group) {r.before=f;break;}
                }
            }
            cuts[at++]=r;
        }
    }
    for(int i=start;i<at;++i) if(cuts[i].kind==11 && !cuts[i].masked)
        for(int j=start;j<at;++j) if(cuts[j].kind==1 && !cuts[j].masked && cuts[i].cut==cuts[j].cut)
            cuts[i].partner=j;
}
} // namespace wu_jobs

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_price_jobs(
#else
extern "C" void wu_price_jobs(
#endif
    const wu_table::Table* states,const wu_resident::Spec* specs,
    const wu_jobs::Meta* meta,const wu_resident::Form* forms,const int* offsets,
    const int* ids,const int* starts,const int* utility,wu::Context* contexts,
    wu::Cut* jobs,int lanes,int count) {
#ifdef __CUDACC_RTC__
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
#else
    for(int i=0;i<count;++i) {
#endif
    int idx=ids[i];auto& q=specs[idx];auto& t=states[q.slot];
    wu_jobs::context(t,q,idx,starts[i],starts[i+1],utility,contexts[i]);
    wu_jobs::price(t.o,q,meta[idx],forms,offsets,lanes,starts[i],jobs);
#ifndef __CUDACC_RTC__
    }
#endif
}

// Compact prefix of a fixed allocation. extents = [tables, after, total,
// views, replies, stride, token width]. A masked-out bucket has zero tables.
// Offsets have pitch capacity+1, not live+1. No host query between selection
// of a table and projection of its next public observation.
#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_front(
#else
extern "C" void wu_front(
#endif
    const wu_table::Table* states, const int* routes, const int* offsets,
    const int* extents, wu_resident::Spec* specs, wu_resident::Form* forms,
    wu::ReplyJob* jobs, wu_jobs::Meta* meta, wu::View* views, wu::Event* events,
    wt::Bits* history, wt::Safety* safe, wt::Hand* hands, int capacity) {
    int n=extents[0], after=extents[1], stride=extents[5], pitch=capacity+1;
#ifdef __CUDACC_RTC__
    int i=blockIdx.x, lane=threadIdx.x, width=blockDim.x;
    if(i>=n) return;
    __shared__ int visible[34];
    for(int j=lane;j<34;j+=width) visible[j]=0;
    __syncwarp();
#else
    int lane=0, width=1;
    for(int i=0;i<n;++i) {
    int visible[34]={};
#endif
    int slot=routes[2*i];
    const auto& t=states[slot];
    int before=after+offsets[pitch+i], posts=n+offsets[2*pitch+i];
    if(!lane) {
        wu_jobs::Size sz={offsets[i],before,posts,offsets[3*pitch+i]};
        wu_jobs::layout(t,slot,routes[2*i+1],i,sz,specs,forms,jobs,meta);
        auto* river=history+i*(stride+5);
        wu_resident::project(t,specs[i],views[i],events+i*stride,river,visible);
        wt::safety(river,stride+5,safe[i]);
    }
#ifdef __CUDACC_RTC__
    __syncwarp();
#endif
    for(int j=posts+lane;j<n+offsets[2*pitch+i+1];j+=width) {
        int unused[34]={};
        wu_resident::project(t,specs[j],views[j],events+j*stride,nullptr,unused);
    }
    for(int j=offsets[i]+lane;j<offsets[i+1];j+=width)
        wu_resident::structural(t,forms[j],visible,hands[j]);
    for(int j=before+lane;j<after+offsets[pitch+i+1];j+=width)
        wu_resident::structural(t,forms[j],visible,hands[j]);
#ifndef __CUDACC_RTC__
    }
#endif
}
