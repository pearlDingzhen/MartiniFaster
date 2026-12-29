#pragma once

// A contiguous run of quiet, fixed-box leap-frog updates. Each subwarp
// owns one unconstrained center. Overwrite only the other coordinate bank
// until every subwarp has arrived at the same integration step.
struct DirectTrace { Vec f,x,v; };

struct SmallTerm {
    int i,j,k,part;
    float target,stiff;
};
__device__ __forceinline__ SmallTerm small_term(Data d,int slot) {
    int t=slot/4, part=slot%4;
    if(t<d.nb) {
        auto b=d.bond[t];
        return {b.i,b.j,-1,part,float(b.length),float(b.k)};
    }
    auto a=d.angle[t-d.nb];
    return {a.i,a.j,a.k,part,float(a.cos0),float(a.stiff)};
}
__device__ __forceinline__ Vec small_force(SmallTerm a,const uint4* pos,float3 unit) {
    auto c=pos[a.j];
    auto u=displacement(pos[a.i],c,unit);
    float uu=squared(u);
    if(a.k<0) {
        float f=a.stiff*(a.target*rsqrtf(uu)-1.f);
        if(a.part) f=-f;
        return wide(make_float3(u.x*f,u.y*f,u.z*f));
    }
    auto v=displacement(pos[a.k],c,unit);
    float vv=squared(v), inv=rsqrtf(uu*vv), inv2=inv*inv;
    float cos0=(u.x*v.x+u.y*v.y+u.z*v.z)*inv;
    float scale=-a.stiff*(cos0-a.target);
    auto component=[&](float x,float y) {
        float fu=(y*inv-x*(cos0*vv*inv2))*scale;
        float fv=(x*inv-y*(cos0*uu*inv2))*scale;
        return a.part==0?fu:a.part==2?fv:-(fu+fv);
    };
    return wide(make_float3(component(u.x,v.x),component(u.y,v.y),component(u.z,v.z)));
}

template<int lanes,bool molecular>
__global__ void direct_segment(Data d, uint4* scratch, int count, DirectTrace* trace, bool endpoint) {
    auto grid=cooperative_groups::this_grid();
    int idx=ix()/lanes,lane=threadIdx.x&(lanes-1);
    bool valid=idx<d.n;
    int i=valid?idx:0;
    auto a=d.table[0];
    unsigned skip=molecular?d.masks[i].x:0;
    Vec x=d.x[i],v=d.v[i];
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
    for(int k=0;k<count;++k) {
        auto p=in[i];
        float fx=0,fy=0,fz=0;
        #pragma unroll 2
        for(int j=lane;j<d.n;j+=lanes) {
            auto r=displacement(p,in[j],unit);
            float r2=squared(r);
            unsigned bit=unsigned(j)-unsigned(i)+16u;
            bool exclude=molecular?(bit<32u && ((skip>>(bit&31))&1u)):i==j;
            float t=lj_inverse(!exclude && r2<float(rc*rc),r2),u=t*t*t;
            float f=6*t*u*(2*a.c12*u-a.c6);
            fx+=f*r.x; fy+=f*r.y; fz+=f*r.z;
        }
        Vec f{sum<lanes>(fx),sum<lanes>(fy),sum<lanes>(fz)};
        if constexpr(molecular) {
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
        }
        if(k+1<count) grid.sync();
        uint4* swap=in; in=out; out=swap;
    }
    if(count&1) grid.sync();
    if(valid && !lane) {
        if(count&1) d.pos[i]=in[i];
        d.x[i]=x; d.v[i]=v;
        // Only this endpoint is consumed by the Verlet path. Intermediate
        // steps use all pairs independently of the old list and its budget.
        if(endpoint && norm2(x-mul(d.base[i],d.state->scale))>=d.state->budget2)
            atomicExch(&d.state->rebuild,1);
        if(!i) {
            d.state->lambda={1,1,1};
            d.state->current_step+=count;
        }
    }
}

#include "gpu_tiles.cuh"

// Small single-bath systems with tc an integer multiple of pc. Every
// interior thermostat thus follows a C-rescale step. At a segment boundary
// use the standard coupling launch and its post-COM kinetic energy.
struct TinyFrame {
    Vec pressure,after,inverse;
    double next_lambda;
    Vec drift;
};
struct TinyConfig {
    Control cfg;
    TinyFrame* frames=nullptr;
    int log_every=0,com_period=0;
    double mass=0;
    double4* meter=nullptr;
};

template<bool pressure>
__device__ __forceinline__ Vec tiny_term(Data d,const uint4* in,int slot,Vec delta,Vec& w,bool sampled,double& uterm) {
    int term=slot/4,which=slot%4;
    if(term<d.nb) {
        auto b=d.bond[term];
        Vec r=arm(in,b.i,b.j,delta);
        Vec f=r*(b.k*(b.length*rsqrt(norm2(r))-1));
        if constexpr(pressure) if(!which) {
            w+=mul(r,f);
            if(sampled) {
                double e=sqrt(norm2(r))-b.length;
                uterm+=0.5*b.k*e*e;
            }
        }
        return wide(single(which?f*(-1):f));
    }
    auto a=d.angle[term-d.nb];
    Vec u=arm(in,a.i,a.j,delta),v=arm(in,a.k,a.j,delta);
    double uu=norm2(u),vv=norm2(v),inv=rsqrt(uu*vv);
    double c=dot(u,v)*inv,den=a.restricted?1-c*c:1;
    if(!(den>0)) fail(d,5);
    double scale=-a.stiff*(c-a.cos0)/den;
    if(a.restricted) scale*=(1-c*a.cos0)/den;
    Vec fu=(v*inv-u*(c*vv*(inv*inv)))*scale;
    Vec fv=(u*inv-v*(c*uu*(inv*inv)))*scale;
    if constexpr(pressure) if(!which) {
        w+=mul(u,fu)+mul(v,fv);
        if(sampled) uterm+=0.5*a.stiff*(c-a.cos0)*(c-a.cos0)/den;
    }
    return wide(single(which==0?fu:which==2?fv:(fu+fv)*(-1)));
}

constexpr int tiny_depth=192;
using TinyBond=SmallTerm;
#define tiny_fetch small_term
#define tiny_bond_force small_force

template<bool pressure,int lanes,int species,bool dense>
__device__ __forceinline__ Vec tiny_force(Data d,int i,int lane,uint4 p,const uint4* in,
        const uint4* sorted,const int* local,const int* row,int n,unsigned skip,float3 unit,Vec delta,double& eu,bool sampled,Vec& w,TinyBond fixed,int tap,int last) {
    float fx=0,fy=0,fz=0,wx=0,wy=0,wz=0;
    auto table=d.table+(p.w&65535)*d.stride;
    auto coeff=d.table[0];
    float u=0;
    float qi=float(int(p.w)>>16);
    int front=0;
    if constexpr(!dense && !pressure && lanes<=8) {
        // Gather up to B records per lane without the per-entry branch to
        // global memory. The pressure path, including every logged energy,
        // still uses the original complete scalar traversal below.
        constexpr int B=4;
        front=min(n,tiny_depth);
        for(int base=0;base<front;base+=B*lanes) {
            int entry[B];
            uint4 pos[B];
            pair::Coeff lj[B];
            #pragma unroll
            for(int a=0;a<B;++a) {
                int off=base+lane+a*lanes;
                entry[a]=off<front?local[off]:local[base];
            }
            #pragma unroll
            for(int a=0;a<B;++a) {
                int code=species==0 && entry[a]<0?~entry[a]:entry[a];
                pos[a]=sorted[code&524287];
                if constexpr(species==0) lj[a]=table[code>>19];
            }
            #pragma unroll
            for(int a=0;a<B;++a) {
                auto q=pos[a];
                auto r=displacement(p,q,unit);
                float r2=squared(r);
                bool take=(species!=0 || entry[a]>=0) && base+lane+a*lanes<front && r2<float(rc*rc);
                float t=lj_inverse(take,r2),h=t*t*t;
                auto c=species?coeff:lj[a];
                float f=6*t*h*(2*c.c12*h-c.c6);
                if constexpr(species==0) {
                    float qq=float(coulomb)*qi*float(int(q.w)>>16);
                    if(base+lane+a*lanes<front && qq!=0.f && (take || entry[a]<0))
                        f+=qq*((take?rsqrtf(r2):0.f)*t-2*float(krf));
                }
                fx+=f*r.x; fy+=f*r.y; fz+=f*r.z;
            }
        }
    }
    #pragma unroll 2
    for(int l=front+lane;l<n;l+=lanes) {
        int id=dense?l:(l<tiny_depth?local[l]:row[l]);
        int packed_id=species==0 && id<0?~id:id;
        int j=packed_id&524287;
        auto q=dense?in[j]:sorted[j];
        auto r=displacement(p,q,unit);
        float r2=squared(r);
        bool take=species!=0 || id>=0;
        if constexpr(dense) {
            unsigned bit=unsigned(j)-unsigned(i)+16u;
            take=species==1?i!=j:!(bit<32u && ((skip>>(bit&31))&1u));
        }
        take=take && r2<float(rc*rc);
        auto a=species?coeff:table[packed_id>>19];
        float t=lj_inverse(take,r2),h=t*t*t;
        float f=6*t*h*(2*a.c12*h-a.c6);
        if constexpr(pressure) if(sampled && take) {
            constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
            u+=(h-uc)*(a.c12*(h+uc)-a.c6);
        }
        if constexpr(!species) {
            float qq=float(coulomb)*qi*float(int(q.w)>>16);
            if(qq!=0.f && (take || id<0)) {
                float inv=take?rsqrtf(r2):0.f;
                f+=qq*(inv*t-2*float(krf));
                if constexpr(pressure) if(sampled)
                    u+=qq*(inv+float(krf)*r2-float(crf));
            }
        }
        fx+=f*r.x; fy+=f*r.y; fz+=f*r.z;
        if constexpr(pressure) {
            wx+=(f*r.x)*r.x;
            wy+=(f*r.y)*r.y;
            wz+=(f*r.z)*r.z;
        }
    }
    Vec f{sum<lanes>(fx),sum<lanes>(fy),sum<lanes>(fz)};
    if constexpr(pressure)
        w={0.5*sum<lanes>(wx),0.5*sum<lanes>(wy),0.5*sum<lanes>(wz)};
    if constexpr(species!=1) {
        Vec b{},wb{}; double uterm=0;
        if constexpr(pressure) {
            for(int l=tap;l<last;l+=lanes)
                b+=tiny_term<true>(d,in,d.adj[l],delta,wb,sampled,uterm);
        } else {
            if(tap<last) b=tiny_bond_force(fixed,in,unit);
            for(int l=tap+lanes;l<last;l+=lanes)
                b+=tiny_bond_force(tiny_fetch(d,d.adj[l]),in,unit);
        }
        f+=Vec{sum<lanes>(b.x),sum<lanes>(b.y),sum<lanes>(b.z)};
        // One of the incident owner slots contributes the full bonded
        // virial. Only the nonbonded part counts each pair twice.
        if constexpr(pressure)
            w+=Vec{sum<lanes>(wb.x),sum<lanes>(wb.y),sum<lanes>(wb.z)};
        if constexpr(pressure) if(sampled) eu+=sum<lanes>(uterm);
    }
    if constexpr(pressure) if(sampled) eu+=.5*(sum<lanes>(u)-coulomb*crf*qi*qi);
    return f;
}

// A 64-thread block finishes a deterministic reduction. The old and new
// kinetic diagonals have already been combined with each owner's virial.
// The separate new half step is needed for the post-dilation thermostat.
__device__ __forceinline__ void tiny_control(Data d,TinyConfig run,int step,int k,int count,
        bool sampled,bool center) {
    bool observe=sampled || center;
    double r[11]={};
    for(int j=threadIdx.x;j<int(gridDim.x);j+=64) {
        double4 p=d.ew[j];
        Vec now=d.f[j];
        r[0]+=p.x; r[1]+=p.y; r[2]+=p.z;
        r[3]+=now.x; r[4]+=now.y; r[5]+=now.z;
        if(observe) {
            auto m=run.meter[j];
            r[6]+=p.w; r[7]+=m.x; r[8]+=m.y; r[9]+=m.z; r[10]+=m.w;
        }
    }
    __shared__ double part[11][2];
    #pragma unroll
    for(int j=0;j<11;++j) if(j<6 || observe) {
        double q=sum(r[j]);
        if(!(threadIdx.x&31)) part[j][threadIdx.x/32]=q;
    }
    __syncthreads();
    if(threadIdx.x) return;
    #pragma unroll
    for(int j=0;j<11;++j) if(j<6 || observe) r[j]=part[j][0]+part[j][1];
    auto& s=*d.state;
    Vec p=Vec{r[0],r[1],r[2]}*(pressure_unit/(s.box.x*s.box.y*s.box.z));
    if(!isfinite(p.x+p.y+p.z)) fail(d,9);
    s.pressure=p;
    if(sampled) {
        if(!isfinite(r[6]+r[10])) fail(d,9);
        Vec temp{r[10]/(run.cfg.dof.x*kb),0,0};
        d.samples[step/run.log_every]={r[6],.5*r[10],temp,p,s.box,s.builds};
    }
    // Translation is removed from the outgoing velocity, after the
    // pressure sample and before the inverse box scaling. Its energy loss
    // is exactly P^2/(2M) separately along each axis.
    Vec drift{};
    Vec pre{r[3],r[4],r[5]};
    if(center) {
        drift=Vec{r[7],r[8],r[9]}*(1/run.mass);
        pre-=mul(drift,drift)*(.5*run.mass);
        d.trial[0]=drift;
    }
    stochastic_box(d,run.cfg,step,p);
    s.box=s.after;
    s.ticks={pair::period/s.box.x,pair::period/s.box.y,pair::period/s.box.z};
    Vec now=mul(pre,mul(s.inverse_mu,s.inverse_mu));
    double kinetic=now.x+now.y+now.z;
    if(!isfinite(kinetic)) fail(d,9);
    s.kinetic={Vec{kinetic,0,0},now};
    double next=1;
    const auto& c=run.cfg.c;
    if(k+1<count && thermostat_due(step+1,c.tc_period)) {
        auto a=d.draws[step+1];
        double span=dt*c.tc_period;
        double decay=exp(-span/c.tau_t);
        double variance=-expm1(-span/c.tau_t)*kb*c.temperature*0.5;
        double radial=sqrt(decay*kinetic)+sqrt(variance)*a.gaussian.x;
        next=copysign(sqrt((radial*radial+variance*a.chi.x)/kinetic),radial);
    }
    s.lambda={next,1,1};
    if(run.frames) run.frames[k]={p,s.box,s.inverse_mu,next,drift};
}

template<int lanes,int species,bool dense>
__global__ __launch_bounds__(64,(!dense && species==1)?8:6) void tiny_segment(
    Data d,uint4* scratch,int count,DirectTrace* trace,Cache cache,TinyConfig run) {
    auto grid=cooperative_groups::this_grid();
    int idx=ix()/lanes,lane=threadIdx.x&(lanes-1);
    int wl=threadIdx.x&31;
    unsigned slice=(0xffffffffu>>(32-lanes))<<(wl-lane);
    bool valid=idx<d.n;
    int i=valid?idx:0;
    if constexpr(!dense) {
        // Spatially regroup *owners* once at segment entry, even if a
        // previous handoff did not leave behind a usable Verlet bin. The
        // spin through 12^3 counts is paid once per segment. Only owner
        // assignment changes, not physical order in either position bank.
        constexpr int bins=12*12*12;
        for(int b=ix();b<bins;b+=gridDim.x*64) cache.sizes[b]=0;
        grid.sync();
        int rank=0,key=0;
        if(valid && !lane) {
            auto q=d.pos[idx];
            auto c=cell(q,make_int3(12,12,12));
            key=c.x+12*(c.y+12*c.z);
            rank=atomicAdd(cache.sizes+key,1);
        }
        grid.sync();
        if(ix()<32) {
            int prefix=0;
            for(int x=0;x<bins;x+=32) {
                int n=cache.sizes[x+wl];
                int t=n;
                #pragma unroll
                for(int shift=1;shift<32;shift*=2) {
                    int prev=__shfl_up_sync(warp,t,shift);
                    if(wl>=shift) t+=prev;
                }
                cache.sizes[x+wl]=prefix+t-n;
                prefix+=__shfl_sync(warp,t,31);
            }
        }
        grid.sync();
        if(valid && !lane) cache.order[cache.sizes[key]+rank]=idx;
        grid.sync();
        if(valid) i=cache.order[idx];
    }
    unsigned skip=d.masks[i].x;
    Vec x=d.x[i],v=d.v[i]*d.state->lambda.x;
    auto h=d.props[i];
    Vec box=d.state->box,ticks=d.state->ticks,delta=box*(1/pair::period);
    auto unit=single(delta);
    uint4* in=d.pos;
    uint4* out=scratch;
    int* row=dense?nullptr:cache.row+i*cache.pitch;
    __shared__ int compact[dense?1:(64/lanes)*(tiny_depth+lanes)];
    int* local=dense?nullptr:compact+(threadIdx.x/lanes)*(tiny_depth+lanes);
    __shared__ double3 load[64/lanes],kin[64/lanes];
    __shared__ double4 meter[64/lanes];
    __shared__ double potential[64/lanes];
    long long tiny_x=__double2ll_rn(x.x*ticks.x);
    long long tiny_y=__double2ll_rn(x.y*ticks.y);
    long long tiny_z=__double2ll_rn(x.z*ticks.z);
    float3 jump=single(ticks*dt);
    uint4 origin{};
    uint4 *sorted=cache.sorted[0],*sorted_out=cache.sorted[1];
    int home=0;
    TinyBond fixed{};
    int tap=0,last=0;
    if constexpr(species!=1) {
        tap=d.offset[i]+lane;
        last=d.offset[i+1];
        if(tap<last) fixed=tiny_fetch(d,d.adj[tap]);
    }
    int n=d.n,age=0;
    float floor_scale=1.f;
    int pc=run.cfg.c.pc_period;
    int pulse=(pc-cache.start%pc)%pc;
    for(int k=0;k<count;++k) {
        auto p=in[i];
        int step=cache.start+k;
        bool pressure=k==pulse;
        if constexpr(!dense) {
            if(k==0 || age>=4 || cache.mark[step&1]==step) {
                n=0; age=0; origin=p; floor_scale=1.f;
                // Predict in the same 32-bit periodic coordinates used for
                // force calculations. Lane zero has the current velocity.
                // A candidate with excessive shift falls back to p, leaving
                // both the initial point and all later movement tests safe.
                if constexpr(4>0) {
                    if(!lane && valid) {
                        float sx=float(v.x)*jump.x*4;
                        float sy=float(v.y)*jump.y*4;
                        float sz=float(v.z)*jump.z*4;
                        if(fmaxf(fabsf(sx),fmaxf(fabsf(sy),fabsf(sz)))<0x1p30f) {
                            uint4 lead=make_uint4(p.x+unsigned(__float2int_rn(sx)),
                                                  p.y+unsigned(__float2int_rn(sy)),
                                                  p.z+unsigned(__float2int_rn(sz)),p.w);
                            constexpr float cap=.49f*0.36f;
                            if(squared(displacement(lead,p,unit))<cap*cap) origin=lead;
                        }
                    }
                    origin.x=__shfl_sync(warp,origin.x,0,lanes);
                    origin.y=__shfl_sync(warp,origin.y,0,lanes);
                    origin.z=__shfl_sync(warp,origin.z,0,lanes);
                }

                // All participants see the same request, published
                // before the preceding grid barrier. Use periodic bins at
                // least as wide as R or cover all three bins on short axes.
                constexpr double reach=rc+0.36+2e-5;
                constexpr int extent=12, capacity=160;
                int3 dims={min(extent,max(3,int(box.x/reach))),
                           min(extent,max(3,int(box.y/reach))),
                           min(extent,max(3,int(box.z/reach)))};
                for(int t=ix();t<dims.x*dims.y*dims.z;t+=gridDim.x*64) cache.sizes[t]=0;
                grid.sync();
                const auto c=cell(origin,dims);
                if(valid && !lane) {
                    int b=bin_id(c.x,c.y,c.z,dims);
                    int at=atomicAdd(cache.sizes+b,1);
                    uint4 item=origin;
                    item.w=unsigned(i)|((p.w&65535u)<<14);
                    home=b*capacity+at;
                    if(at<capacity) cache.cells[home]=item;
                    else {home=extent*extent*extent*capacity+i;fail(d,3);}
                    cache.where[i]=home;
                    sorted[home]=p;
                }
                grid.sync();
                // Round each walk up to the longest one in the warp.
                // The per-owner charged exclusion walk below remains private.
                for(int xyz=0;xyz<27;++xyz) {
                    int b=bin_id(wrap(c.x+xyz%3-1,dims.x),wrap(c.y+xyz/3%3-1,dims.y),
                                 wrap(c.z+xyz/9-1,dims.z),dims);
                    int items=min(capacity,cache.sizes[b]);
                    // All subgroups now run through the same number
                    // of iterations. Only the valid prefix contributes. A
                    // full ballot avoids the out-of-line vote helper emitted
                    // for independently advancing subwarps on sm_89.
                    int end=__reduce_max_sync(warp,items);
                    constexpr int T=4;
                    #pragma unroll 1
                    for(int base=0;base<end;base+=lanes*T) {
                        uint4 q[T];
                        #pragma unroll
                        for(int a=0;a<T;++a) {
                            int l=base+lane+lanes*a;
                            q[a]=l<items?cache.cells[capacity*b+l]:p;
                        }
                        #pragma unroll
                        for(int a=0;a<T;++a) {
                            int l=base+lane+lanes*a;
                            int j=int(q[a].w&16383);
                            int key=int((q[a].w>>14)<<19)|(b*capacity+l);
                            unsigned bit=unsigned(j)-unsigned(i)+16u;
                            bool exclude=species==1?i==j:bit<32u && ((skip>>(bit&31))&1u);
                            float r2=squared(displacement(origin,q[a],unit));
                            bool take=(l<items) & valid & (!exclude) & (r2<cache.radius2);
                            unsigned candidates=__ballot_sync(warp,take)&slice;
                            int at=n+__popc(candidates&((1u<<wl)-1));
                            if(take && at<tiny_depth) local[at]=key;
                            if(take && at>=tiny_depth && at<cache.pitch) row[at]=key;
                            n+=__popc(candidates);
                        }
                    }
                }
                // Every charged exclusion is represented exactly once
                // irrespective of current separation. The cell walk skipped
                // all exclusions, including those inside the cutoff.
                if constexpr(species==0) {
                    if(valid && (p.w>>16)!=0) {
                        int end=d.excluded[i+1];
                        for(int base=d.excluded[i];base<end;base+=lanes) {
                            int j=base+lane<end?d.skip[base+lane]:i;
                            bool take=j!=i && (in[j].w>>16)!=0;
                            unsigned candidates=__ballot_sync(slice,take);
                            int at=n+__popc(candidates&((1u<<wl)-1));
                            if(take && at<cache.pitch) {
                                int code=~(cache.where[j]|int((in[j].w&65535u)<<19));
                                if(at<tiny_depth) local[at]=code;
                                else row[at]=code;
                            }
                            n+=__popc(candidates);
                        }
                    }
                }
                if(n>cache.pitch) {fail(d,4);n=0;}
                __syncwarp();
            }
        }
        bool sampled=pressure && run.log_every && step%run.log_every==0;
        bool center=pressure && run.com_period && step%run.com_period==0;
        Vec w{},f;
        double eu=0;
        if(pressure)
            f=tiny_force<true,lanes,species,dense>(d,i,lane,p,in,sorted,local,row,n,skip,unit,delta,eu,sampled,w,fixed,tap,last);
        else
            f=tiny_force<false,lanes,species,dense>(d,i,lane,p,in,sorted,local,row,n,skip,unit,delta,eu,sampled,w,fixed,tap,last);
        if(!lane) {
            Vec prior=v;
            v+=f*h.kick;
            if(valid) {
                auto move=make_float3(float(v.x)*jump.x,float(v.y)*jump.y,float(v.z)*jump.z);
                if(!(fabsf(move.x)<0x1p51 && fabsf(move.y)<0x1p51 && fabsf(move.z)<0x1p51)) {
                    fail(d,2);
                    move={};
                }
                tiny_x+=__float2ll_rn(move.x);
                tiny_y+=__float2ll_rn(move.y);
                tiny_z+=__float2ll_rn(move.z);
                auto pos=make_uint4(unsigned(tiny_x),unsigned(tiny_y),unsigned(tiny_z),h.key);
                out[i]=pos;
                if constexpr(!dense) sorted_out[home]=pos;
                if constexpr(!dense) {
                    // Multiply by the smallest box scale after each accepted
                    // pressure change. Before a pending change, conservatively
                    // allow a further 1% contraction and a 1% bigger offset.
                    float scale=pressure?0.99f*floor_scale:floor_scale;
                    float guard=((float(rc)+0.36f)*scale-float(rc)-2.e-5f)*
                                (pressure?(0.5f/1.01f):0.5f);
                    if(k+1<count && (!(guard>0) || squared(displacement(pos,origin,unit))>=guard*guard))
                        atomicExch(cache.mark+((step+1)&1),step+1);
                }
            }
            if(pressure) {
                double m=.5*d.atom[i].mass;
                Vec now=mul(v,v)*m;
                Vec both=mul(prior,prior)*m+now+w;
                int j=threadIdx.x/lanes;
                load[j]=valid?make_double3(both.x,both.y,both.z):make_double3(0,0,0);
                kin[j]=valid?make_double3(now.x,now.y,now.z):make_double3(0,0,0);
                if(sampled || center) {
                    Vec momentum=v*(2*m);
                    double both_k=m*(norm2(v)+norm2(prior));
                    meter[j]=valid?make_double4(momentum.x,momentum.y,momentum.z,both_k):
                                   make_double4(0,0,0,0);
                    potential[j]=valid?eu:0.;
                }
            }
        }
        if(pressure) {
            __syncthreads();
            if(!threadIdx.x) {
                Vec both{},now{},momentum{};
                double total=0,pe=0;
                #pragma unroll
                for(int j=0;j<64/lanes;++j) {
                    auto a=load[j],b=kin[j];
                    both+=Vec{a.x,a.y,a.z};
                    now+=Vec{b.x,b.y,b.z};
                    if(sampled || center) {
                        auto m=meter[j];
                        momentum+=Vec{m.x,m.y,m.z};
                        total+=m.w;
                        pe+=potential[j];
                    }
                }
                if(sampled || center)
                    run.meter[blockIdx.x]=make_double4(momentum.x,momentum.y,momentum.z,total);
                d.ew[blockIdx.x]=energy(pe,both);
                d.f[blockIdx.x]=now;
            }
            grid.sync();
            if(!blockIdx.x) tiny_control(d,run,step,k,count,sampled,center);
            grid.sync();
            if constexpr(!dense) {
                auto inv=d.state->inverse_mu;
                floor_scale*=float(1./fmax(inv.x,fmax(inv.y,inv.z)));
            }
            box=d.state->box;
            ticks=d.state->ticks;
            jump=single(ticks*dt);
            delta=box*(1/pair::period);
            unit=single(delta);
            if(!lane) {
                if(center) v-=d.trial[0];
                v=mul(v,d.state->inverse_mu);
            }
            pulse+=pc;
            ++age;
        }
        if(valid && !lane) {
            if(trace || k+1==count) {
                Vec q{double(tiny_x),double(tiny_y),double(tiny_z)};
                if(fmax(fabs(q.x),fmax(fabs(q.y),fabs(q.z)))>=0x1p52) fail(d,2);
                x=mul(q,box)*(1/pair::period);
            }
            if(trace) trace[k*d.n+i]={f,x,v};
            if(pressure && k+1<count) v=v*d.state->lambda.x;
        }
        if(!pressure && k+1<count) grid.sync();
        uint4* swap=in; in=out; out=swap;
        if constexpr(!dense) {swap=sorted; sorted=sorted_out; sorted_out=swap;}
    }
    if(count&1) grid.sync();
    if(valid && !lane) {
        if(count&1) d.pos[i]=in[i];
        d.x[i]=x; d.v[i]=v;
        if(!i) {
            // Standard paths never inherit a row from a previous box.
            d.state->rebuild=1;
            d.state->lambda={1,1,1};
            d.state->current_step+=count;
        }
    }
}

#undef tiny_fetch
#undef tiny_bond_force
struct DirectPlan {
    TinyConfig tiny{};
    bool crossing=false;
    int pulses=0;
    double worst_virial=0;
    Cache cache{};
    const void* fn=nullptr;
    uint4* scratch=nullptr;
    DirectTrace* trace=nullptr;
    int blocks=0,steps=0,segments=0,checked=0;
    double max_force_l2=0,max_v=0;
    double same_l2=0,max_gap=0;
    int changes=0;
    static constexpr int max_steps=128;
    int threads=64;
    bool dense=false,pure=false;
    void init(Data d,const Model& m,const Options& o,Arena& arena,const cudaDeviceProp& prop,Control cfg) {
        if(!o.persistent || !prop.cooperativeLaunch || d.n>12288 || d.stride>4096 || d.nc || d.ns || d.nd) return;
        if(o.c.ensemble!=Ensemble::NVE &&
           !(o.c.ensemble==Ensemble::NPT && o.c.barostat==Barostat::CRescale)) return;
        for(auto a:m.atoms) if(!(a.mass>0)) return;
        for(auto p:m.excluded) if(std::abs(p.i-p.j)>15) return;
        // This fast path only implements ordinary cosine angles.
        for(auto a:m.angles) if(a.restricted) return;
        // The standard persistent subwarp has 16 lanes. Keep the normal
        // kernels for atoms that need more than one record per lane.
        vector<int> degree(d.n);
        for(auto b:m.bonds) {++degree[b.i];++degree[b.j];}
        for(auto a:m.angles) {++degree[a.i];++degree[a.j];++degree[a.k];}
        for(int n:degree) if(n>16) return;
        bool mono=d.stride==1;
        for(auto a:m.atoms) if(a.q!=0) mono=false;
        pure=mono;
        dense=mono && d.n<=384;
        int lanes=dense?32:16;
        if(dense) {
            bool mol=d.nb || d.na || !m.excluded.empty();
            fn=mol?(const void*)direct_segment<32,true>:(const void*)direct_segment<32,false>;
            threads=128;
        } else if(mono) {
            bool mol=d.nb || d.na || !m.excluded.empty();
            fn=mol?(const void*)tile_segment<16,2>:(const void*)tile_segment<16,1>;
        } else fn=(const void*)tile_segment<16,0>;

        // Keep the existing resident path when the bath phase is not
        // aligned or the larger grid cannot fit on this device.
        if(cfg.groups==1 && cfg.c.ensemble==Ensemble::NPT &&
           cfg.c.barostat==Barostat::CRescale && cfg.c.pc_period>=2 &&
           cfg.c.tc_period%cfg.c.pc_period==0) {
            const bool mol=d.nb || d.na || !m.excluded.empty();
            const void* candidate=nullptr;
            if(dense)
                candidate=mol?(const void*)tiny_segment<32,2,true>:(const void*)tiny_segment<32,1,true>;
            else if(mono)
                candidate=mol?(const void*)tiny_segment<16,2,false>:(const void*)tiny_segment<16,1,false>;
            else candidate=(const void*)tiny_segment<16,0,false>;
            int available=0;
            cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&available,candidate,64,0));
            int subwarp=dense?32:16;
            // A smaller subgroup can fit under the grid residency limit.
            // It still needs a separate lane for each bonded contribution.
            bool narrow=!dense && ((d.n*subwarp+63)/64>available*prop.multiProcessorCount);
            // tiny_force loops over any additional bonded records.
            if(narrow) {
                const void* half=mono?(mol?(const void*)tiny_segment<8,2,false>:
                                           (const void*)tiny_segment<8,1,false>):
                                      (const void*)tiny_segment<8,0,false>;
                int slots=0;
                cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&slots,half,64,0));
                if((d.n*8+63)/64<=slots*prop.multiProcessorCount) {
                    candidate=half;
                    subwarp=8;
                    available=slots;
                }
            }
            if(!dense && (d.n*subwarp+63)/64>available*prop.multiProcessorCount) {
                const void* quarter=mono?(mol?(const void*)tiny_segment<4,2,false>:
                                              (const void*)tiny_segment<4,1,false>):
                                         (const void*)tiny_segment<4,0,false>;
                int slots=0;
                cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&slots,quarter,64,0));
                if((d.n*4+63)/64<=slots*prop.multiProcessorCount) {
                    candidate=quarter;subwarp=4;available=slots;
                }
            }
            if((d.n*subwarp+63)/64<=available*prop.multiProcessorCount) {
                crossing=true;
                fn=candidate;
                lanes=subwarp;
                threads=64;
                tiny.cfg=cfg;
            }
        }
        if(d.n>4096 && !crossing) {fn=nullptr;return;}
        int active=0;
        cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn,threads,0));
        blocks=(d.n*lanes+threads-1)/threads;
        if(blocks>active*prop.multiProcessorCount) {fn=nullptr;return;}
        if(!dense) {
            const double radius=rc+(crossing?0.36:0.44)+1e-5;
            cache.radius2=float(radius)*float(radius);
            cache.budget2=0.25*0.44*0.44;
            cache.pitch=crossing?std::min(d.n,1024):d.n;
            if(crossing) {
                cache.order=arena.alloc<int>(d.n);
                cache.sizes=arena.alloc<int>(12*12*12);
                cache.cells=arena.alloc<uint4>(12*12*12*160);
                cache.where=arena.alloc<int>(d.n);
                for(auto& bank:cache.sorted)
                    bank=arena.alloc<uint4>(12*12*12*160+d.n);
            }
            cache.mark=arena.copy(vector<int>(2,-1));
            cache.row=arena.alloc<int>(size_t(d.n)*cache.pitch);
        }
        scratch=arena.alloc<uint4>(d.n);
        // Events off the pressure grid stay on their ordinary path.
        if(crossing && o.log_every%cfg.c.pc_period==0 &&
           (!o.com_period || o.com_period%cfg.c.pc_period==0)) {
            tiny.log_every=o.log_every;
            tiny.com_period=o.com_period;
            for(auto a:m.atoms) tiny.mass+=a.mass;
            tiny.meter=arena.alloc<double4>(blocks);
        }
        if(o.audit_every) {
            trace=arena.alloc<DirectTrace>(d.n*max_steps);
            if(crossing) tiny.frames=arena.copy(vector<TinyFrame>(max_steps));
        }
    }

    int length(int step,const Options& o) const {
        if(!fn || !step) return 0;
        const auto& c=o.c;
        int horizon=tiny.log_every && !trace?1024:(crossing?max_steps:64);
        int end=step+std::min(o.steps-step,horizon);
        if(step<o.warmup) end=std::min(end,o.warmup);
        int t=step;
        for(;t<end;++t) {
            // Controls keep their physical timestamps. An endpoint sample
            // supplies the preceding half-step for the next consumer.
            if((t&1023)==1023 || (!tiny.log_every && t%o.log_every==0) ||
               (!tiny.com_period && o.com_period && t%o.com_period==0) || (o.xtc_period && t%o.xtc_period==0) ||
               (o.audit_every && t%o.audit_every==0)) break;
            if(!crossing && c.ensemble==Ensemble::NPT &&
               (t%c.pc_period==0 || (t!=step && thermostat_due(t,c.tc_period)))) break;
        }
        return t-step>=2?t-step:0;
    }

    void launch(Data d,int span,int step,const Model& m,const Groups& g) {
        State before;
        if(trace) {
            auto control=get(d.state);
            before.box=control.box;
            before.x.resize(d.n); before.v.resize(d.n);
            download(before.x.data(),d.x,d.n); download(before.v.data(),d.v,d.n);
            for(int i=0;i<d.n;++i)
                before.v[i]=before.v[i]*control.lambda[g.index[i]];
        }
        cache.start=step;
        bool endpoint=true;
        void* args[]={&d,&scratch,&span,&trace,dense?(void*)&endpoint:(void*)&cache};
        if(crossing) {
            void* params[]={&d,&scratch,&span,&trace,&cache,&tiny};
            cuda_check(cudaLaunchCooperativeKernel(fn,blocks,threads,params,0,nullptr));
            int period=tiny.cfg.c.pc_period;
            pulses+=(step+span-1)/period-(step-1)/period;
        } else cuda_check(cudaLaunchCooperativeKernel(fn,blocks,threads,args,0,nullptr));
        steps+=span; ++segments;
        if(!trace) return;
        vector<DirectTrace> got(size_t(span)*d.n);
        download(got.data(),trace,got.size());
        vector<TinyFrame> schedule;
        if(crossing) {
            schedule.resize(span);
            download(schedule.data(),tiny.frames,schedule.size());
        }
        auto state=get(d.state);
        check_status(state);
        check(state.current_step==step+span-1,"persistent step counter");
        Evaluator cpu(m,0);
        for(int k=0;k<span;++k) {
            auto ref=cpu.evaluate(before,true,true);
            double diff=0,total=0;
            for(int i=0;i<d.n;++i) {
                diff+=norm2(got[k*d.n+i].f-ref.f[i]); total+=norm2(ref.f[i]);
            }
            double raw=std::sqrt(diff/(total?total:1));
            max_force_l2=std::max(max_force_l2,raw);
            if(raw>3e-6) {
                // Quantify isolated FP32 cutoff decisions independently.
                // Re-evaluate only the atoms straddling the cutoff. The
                // original FP64 comparison is retained alongside the matched one.
                Box box(before.box);
                for(int i=0;i<d.n;++i) for(int j=0;j<i;++j) {
                    Vec r=box.image(before.x[i]-before.x[j]);
                    double r2=norm2(r);
                    if(std::abs(r2-rc*rc)>4e-6) continue;
                    bool excluded=false;
                    for(auto p:m.excluded)
                        if((p.i==i && p.j==j)||(p.i==j && p.j==i)) {excluded=true;break;}
                    if(excluded) continue;
                    auto delta=[&](int a) {
                        double L=before.box[a];
                        return pair::delta(pair::encode(before.x[i][a],L),pair::encode(before.x[j][a],L),
                                           float(L/pair::period));
                    };
                    float x=delta(0),y=delta(1),z=delta(2);
                    bool hit=std::fma(z,z,std::fma(y,y,x*x))<float(rc*rc);
                    if(hit==(r2<rc*rc)) continue;
                    max_gap=std::max(max_gap,std::abs(std::sqrt(r2)-rc));
                    ++changes;
                    double t=1/r2,h=t*t*t;
                    auto a=m.lj(i,j);
                    double qq=coulomb*m.atoms[i].q*m.atoms[j].q;
                    Vec f=r*((hit?1:-1)*(6*t*h*(2*a.c12*h-a.c6)+qq*(std::sqrt(t)*t-2*krf)));
                    ref.f[i]+=f;ref.f[j]-=f;
                }
            }
            const bool pulse=crossing && (step+k)%tiny.cfg.c.pc_period==0;
            TinyFrame frame=pulse?schedule[k]:TinyFrame{};
            Vec load{},momentum{};
            double kinetic=0,both_k=0;
            diff=0;
            for(int i=0;i<d.n;++i) {
                auto a=got[k*d.n+i];
                diff+=norm2(a.f-ref.f[i]);
                double mass=m.atoms[i].mass;
                Vec trial=before.x[i]+(before.v[i]+a.f*(dt/mass))*dt;
                Vec v=(trial-before.x[i])*(1/dt);
                if(pulse) {
                    momentum+=v*mass;
                    both_k+=0.5*mass*(norm2(v)+norm2(before.v[i]));
                    for(int j=0;j<3;++j) {
                        load[j]+=0.5*mass*(before.v[i][j]*before.v[i][j]+v[j]*v[j]);
                        v[j]=(v[j]-frame.drift[j])*frame.inverse[j];
                        trial[j]*=frame.after[j]/before.box[j];
                    }
                    kinetic+=0.5*mass*norm2(a.v);
                }
                max_v=std::max(max_v,std::sqrt(norm2(v-a.v)));
                check(finite(a.f)&&finite(a.x)&&finite(a.v)&&norm2(trial-a.x)<1e-14&&max_v<1e-8,
                      "persistent integration");
                before.x[i]=a.x;
                before.v[i]=pulse?a.v*frame.next_lambda:a.v;
            }
            if(pulse) {
                if(tiny.log_every && (step+k)%tiny.log_every==0) {
                    auto record=get(d.samples+(step+k)/tiny.log_every);
                    check(std::abs(record.potential-ref.potential())<5 &&
                          std::abs(record.kinetic-.5*both_k)<1e-6 &&
                          std::abs(record.temperature.x-both_k/(tiny.cfg.dof.x*kb))<1e-5 &&
                          norm2(record.box-before.box)<1e-18 &&
                          norm2(record.pressure-frame.pressure)<1e-18,"persistent energy log");
                }
                Vec drift=tiny.com_period && (step+k)%tiny.com_period==0?
                          momentum*(1/tiny.mass):Vec{};
                check(norm2(drift-frame.drift)<1e-18,"persistent COM removal");
                const auto& c=tiny.cfg.c;
                double2 draw=get(d.pressure_draws+(step+k)/c.pc_period);
                Vec mu=crescale_factors(c,before.box,frame.pressure,{draw.x,draw.y,0},tiny.cfg.isotropic);
                double vol=before.box.x*before.box.y*before.box.z;
                for(int j=0;j<3;++j) {
                    double expected=load[j]+ref.virial[4*j];
                    double observed=frame.pressure[j]*vol/pressure_unit;
                    worst_virial=std::max(worst_virial,std::abs(expected-observed));
                    check(worst_virial<15 && std::abs(before.box[j]*mu[j]-frame.after[j])<1e-10 &&
                          std::abs(mu[j]*frame.inverse[j]-1)<1e-10,"persistent C-rescale");
                }
                double lambda=1;
                if(k+1<span && thermostat_due(step+k+1,c.tc_period)) {
                    auto noise=get(d.draws+step+k+1);
                    double decay=std::exp(-dt*c.tc_period/c.tau_t);
                    double q=(1-decay)*kb*c.temperature/(2*kinetic);
                    double a=std::sqrt(decay)+std::sqrt(q)*noise.gaussian.x;
                    lambda=std::copysign(std::sqrt(a*a+q*noise.chi.x),a);
                }
                check(std::abs(frame.next_lambda-lambda)<1e-10,"persistent thermostat");
                before.box=frame.after;
            }
            same_l2=std::max(same_l2,std::sqrt(diff/(total?total:1)));
            check(same_l2<3e-6 && max_gap<2e-6 && max_force_l2<3e-4,"persistent force");
            ++checked;
        }
        vector<uint4> pos(d.n);download(pos.data(),d.pos,d.n);
        for(int i=0;i<d.n;++i) {
            auto p=before.x[i],b=before.box;
            check(pos[i].x==pair::encode(p.x,b.x) && pos[i].y==pair::encode(p.y,b.y)
               && pos[i].z==pair::encode(p.z,b.z), "persistent coordinate bank");
        }
    }
    void save(const Path& out) const {
        std::ofstream f(out/"detail.json");
        f.exceptions(std::ios::failbit|std::ios::badbit);
        f<<"{\"blocks\":"<<blocks<<",\"mode\":\""<<(steps?(dense?"dense":"tile"):"standard")<<"\",\"direct_steps\":"<<steps<<",\"segments\":"<<segments<<",\"checked\":"<<checked
         <<",\"pressure_steps\":"<<pulses<<",\"max_virial_error\":"<<worst_virial
         <<",\"matched_l2\":"<<same_l2<<",\"reconciled\":"<<changes<<",\"max_gap_nm\":"<<max_gap
         <<",\"inner_max_l2\":"<<max_force_l2<<",\"inner_max_dv\":"<<max_v<<"}\n";
    }
};

// Exactly one warp per center. Eligible systems have no constraints,
// dihedrals or sites. Every local exclusion fits the existing 32-bit mask.
template<bool mono>
__global__ void small_virial(Data d) {
    int i=ix()/32,lane=threadIdx.x&31;
    if(i>=d.n) return;
    if(!i && !lane) ++d.state->current_step;
    auto p=d.pos[i];
    auto unit=single(d.state->box*(1/pair::period));
    auto row=d.table+(p.w&65535)*d.stride;
    unsigned skip=d.masks[i].x;
    float qi=float(int(p.w)>>16);
    float fx=0,fy=0,fz=0,wx=0,wy=0,wz=0;
    #pragma unroll 2
    for(int j=lane;j<d.n;j+=32) {
        auto q=d.pos[j];
        auto r=displacement(p,q,unit);
        float r2=squared(r);
        unsigned bit=unsigned(j)-unsigned(i)+16u;
        bool exclude=bit<32u && ((skip>>(bit&31))&1u);
        bool hit=!exclude && r2<float(rc*rc);
        auto a=mono?d.table[0]:row[q.w&65535];
        float t=lj_inverse(hit,r2),h=t*t*t;
        float scale=6*t*h*(2*a.c12*h-a.c6);
        if constexpr(!mono) {
            float qq=float(coulomb)*qi*float(int(q.w)>>16);
            // Charged exclusions retain the RF correction beyond rc.
            if(i!=j && qq!=0.f && (hit || exclude))
                scale+=qq*((hit?rsqrtf(r2):0.f)*t-2*float(krf));
        }
        float x=scale*r.x,y=scale*r.y,z=scale*r.z;
        fx+=x; fy+=y; fz+=z;
        wx+=x*r.x; wy+=y*r.y; wz+=z*r.z;
    }
    Vec f{sum(fx),sum(fy),sum(fz)};
    if(d.nb || d.na) {
        Vec b{};
        for(int k=d.offset[i]+lane;k<d.offset[i+1];k+=32)
            b+=wide(d.terms[d.adj[k]]);
        f+=Vec{sum(b.x),sum(b.y),sum(b.z)};
    }
    wx=sum(wx); wy=sum(wy); wz=sum(wz);
    if(!lane) {
        d.f[i]=f;
        d.ew[i]=make_double4(.5*wx,.5*wy,.5*wz,0.);
    }
}
