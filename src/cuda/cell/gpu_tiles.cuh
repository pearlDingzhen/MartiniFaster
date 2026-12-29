// Compact directed rows privately inside a fixed-box segment. One subwarp
// owns its row. Adjacent steps use distinct dirty flags so a fast subwarp
// cannot change the list selection of a slow subwarp in the same iteration.
struct Cache {
    int *order=nullptr;
    uint4 *sorted[2]={nullptr,nullptr};
    int *where=nullptr;
    int *sizes=nullptr;
    uint4 *cells=nullptr;
    int *mark,*row;
    float radius2;
    double budget2;
    int pitch,start;
};
template<int lanes,int species>
__global__ void tile_segment(Data d,uint4* scratch,int count,DirectTrace* trace,Cache cache) {
    auto grid=cooperative_groups::this_grid();
    int idx=ix()/lanes,lane=threadIdx.x&(lanes-1);
    int wl=threadIdx.x&31;
    unsigned slice=(0xffffffffu>>(32-lanes))<<(wl-lane);
    bool valid=idx<d.n;
    int i=valid?idx:0;
    unsigned mask=d.masks[i].x;
    Vec x=d.x[i],v=d.v[i],origin{};
    auto h=d.props[i];
    v=v*d.state->lambda[h.flags&Param::bath_mask];
    Vec box=d.state->box,ticks=d.state->ticks,delta=box*(1/pair::period);
    auto unit=single(delta);
    SmallTerm term{};
    int tap=d.offset[i]+lane;
    bool has_term=tap<d.offset[i+1];
    if(has_term) term=small_term(d,d.adj[tap]);
    uint4* in=d.pos;
    uint4* out=scratch;
    int* row=cache.row+i*cache.pitch;
    // Each owner keeps an aligned row, with an unbounded spill into the
    // original global allocation. No owner reads another subwarp's row.
    static_assert(lanes==16);
    constexpr int depth=192;
    __shared__ int compact[4*depth];
    int* local=compact+(threadIdx.x/lanes)*depth;
    auto coeff=d.table[0];
    int n=0;
    for(int k=0;k<count;++k) {
        auto p=in[i];
        float qi=float(int(p.w)>>16);
        int stamp=cache.start+k;
        if(k==0 || cache.mark[stamp&1]==stamp) {
            n=0;
            origin=x;
            #pragma unroll 2
            for(int base=0;base<d.n;base+=lanes) {
                int j=base+lane;
                auto q=j<d.n?in[j]:p;
                float r2=squared(displacement(p,q,unit));
                unsigned bit=unsigned(j)-unsigned(i)+16u;
                bool exclude=species==1?i==j:bit<32u && ((mask>>(bit&31))&1u);
                bool take=valid && j<d.n && (exclude ?
                    (species==0 && j!=i && qi!=0 && (q.w>>16)!=0) : (r2<cache.radius2));
                unsigned candidates=__ballot_sync(warp,take)&slice;
                int at=n+__popc(candidates&((1u<<wl)-1));
                if(take && at<cache.pitch) {
                    int id=(species==0 && exclude)?~j:j;
                    if(at<depth) local[at]=id;
                    else row[at]=id;
                }
                n+=__popc(candidates);
            }
            if(n>cache.pitch) {fail(d,4);n=0;}
            __syncwarp();
        }
        float fx=0,fy=0,fz=0;
        auto table=d.table+(p.w&65535)*d.stride;
        #pragma unroll 2
        for(int l=lane;l<n;l+=lanes) {
            int id=l<depth?local[l]:row[l];
            auto q=in[species==0 && id<0?~id:id];
            auto r=displacement(p,q,unit);
            float r2=squared(r);
            bool hit=(species!=0 || id>=0) && r2<float(rc*rc);
            auto a=species?coeff:table[q.w&65535];
            float t=lj_inverse(hit,r2),u=t*t*t;
            float f=6*t*u*(2*a.c12*u-a.c6);
            float qq=float(coulomb)*qi*float(int(q.w)>>16);
            if(species==0 && qq!=0.f && (hit || id<0)) {
                float inv=hit?rsqrtf(r2):0.f;
                f+=qq*(inv*t-2*float(krf));
            }
            fx+=f*r.x; fy+=f*r.y; fz+=f*r.z;
        }
        Vec f{sum<lanes>(fx),sum<lanes>(fy),sum<lanes>(fz)};
        if constexpr(species!=1) {
            Vec b{};
            if(has_term) b=small_force(term,in,unit);
            f+=Vec{sum<lanes>(b.x),sum<lanes>(b.y),sum<lanes>(b.z)};
        }
        if(valid && !lane) {
            Vec trial=x+(v+f*h.kick)*dt;
            v=(trial-x)*(1/dt);
            Vec q=mul(trial,ticks);
            Vec tick{round(q.x),round(q.y),round(q.z)};
            x=mul(tick,box)*(1/pair::period);
            if(!isfinite(q.x+q.y+q.z) || fmax(fabs(q.x),fmax(fabs(q.y),fabs(q.z)))>=0x1p52)
                fail(d,2);
            out[i]=make_uint4(unsigned(__double2ll_rn(tick.x)),unsigned(__double2ll_rn(tick.y)),
                              unsigned(__double2ll_rn(tick.z)),h.key);
            if(trace) trace[k*d.n+i]={f,x,v};
            if(k+1<count && norm2(x-origin)>=cache.budget2)
                atomicExch(cache.mark+((stamp+1)&1),stamp+1);
        }
        if(k+1<count) grid.sync();
        uint4* swap=in; in=out; out=swap;
    }
    if(count&1) grid.sync();
    if(valid && !lane) {
        if(count&1) d.pos[i]=in[i];
        d.x[i]=x; d.v[i]=v;
        if(norm2(x-mul(d.base[i],d.state->scale))>=d.state->budget2)
            atomicExch(&d.state->rebuild,1);
        if(!i) {
            d.state->lambda={1,1,1};
            d.state->current_step+=count;
        }
    }
}
