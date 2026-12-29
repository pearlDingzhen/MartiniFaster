#pragma once

// A contiguous run of quiet, fixed-box leap-frog updates. Each subwarp
// owns one unconstrained center. Overwrite only the other coordinate bank
// until every subwarp has arrived at the same integration step.
struct DirectTrace { Vec f,x,v; };

__device__ inline Vec direct_term(Data d, const uint4* pos, int slot, Vec unit) {
    int term=slot/4, which=slot%4;
    if(term<d.nb) {
        auto b=d.bond[term];
        Vec u=arm(pos,b.i,b.j,unit);
        double f=b.k*(b.length*rsqrt(norm2(u))-1);
        return wide(single(u*(which?-f:f)));
    }
    auto a=d.angle[term-d.nb];
    Vec u=arm(pos,a.i,a.j,unit),v=arm(pos,a.k,a.j,unit);
    double uu=norm2(u),vv=norm2(v),inv=rsqrt(uu*vv);
    double c=dot(u,v)*inv,den=a.restricted?1-c*c:1;
    if(!(den>0)) fail(d,5);
    double scale=-a.stiff*(c-a.cos0)/den;
    if(a.restricted) scale*=(1-c*a.cos0)/den;
    Vec fu=(v*inv-u*(c*vv*(inv*inv)))*scale;
    Vec fv=(u*inv-v*(c*uu*(inv*inv)))*scale;
    return wide(single(which==0?fu:which==2?fv:(fu+fv)*(-1)));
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
    Vec box=d.state->box,ticks=d.state->ticks,delta=box*(1/pair::period);
    auto unit=single(delta);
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
            for(int l=d.offset[i]+lane;l<d.offset[i+1];l+=lanes)
                b+=direct_term(d,in,d.adj[l],delta);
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
    if(valid && !lane) {
        d.x[i]=x; d.v[i]=v;
        // Only this endpoint is consumed by the Verlet path. Intermediate
        // steps use all pairs independently of the old list and its budget.
        if(endpoint && norm2(x-mul(d.base[i],d.state->scale))>=d.state->budget2)
            atomicExch(&d.state->rebuild,1);
        if(!i) d.state->current_step+=count;
    }
}

#include "gpu_tiles.cuh"
struct DirectPlan {
    Cache cache{};
    const void* fn=nullptr;
    uint4* scratch=nullptr;
    DirectTrace* trace=nullptr;
    int blocks=0,steps=0,segments=0,checked=0;
    double max_force_l2=0,max_v=0;
    double same_l2=0,max_gap=0;
    int changes=0;
    static constexpr int max_steps=64;
    int threads=64;
    bool dense=false;
    void init(Data d,const Model& m,const Options& o,Arena& arena,const cudaDeviceProp& prop) {
        if(!o.persistent || !prop.cooperativeLaunch || d.n>4096 || d.nc || d.ns || d.nd) return;
        if(o.c.ensemble!=Ensemble::NVE &&
           !(o.c.ensemble==Ensemble::NPT && o.c.barostat==Barostat::CRescale)) return;
        for(auto a:m.atoms) if(!(a.mass>0)) return;
        for(auto p:m.excluded) if(std::abs(p.i-p.j)>15) return;
        dense=d.n<=768 && d.stride==1;
        for(auto a:m.atoms) if(a.q!=0) dense=false;
        int lanes=dense?32:16;
        if(dense) {
            bool mol=d.nb || d.na || !m.excluded.empty();
            fn=mol?(const void*)direct_segment<32,true>:(const void*)direct_segment<32,false>;
            threads=128;
        } else fn=(const void*)tile_segment<16>;
        int active=0;
        cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn,threads,0));
        blocks=(d.n*lanes+threads-1)/threads;
        if(blocks>active*prop.multiProcessorCount) {fn=nullptr;return;}
        if(!dense) {
            constexpr double radius=rc+0.44+1e-5;
            cache.radius2=float(radius)*float(radius);
            cache.budget2=0.25*0.44*0.44;
            cache.pitch=d.n;
            cache.mark=arena.copy(vector<int>(2,-1));
            cache.row=arena.alloc<int>(size_t(d.n)*cache.pitch);
        }
        scratch=arena.alloc<uint4>(d.n);
        if(o.audit_every) trace=arena.alloc<DirectTrace>(d.n*max_steps);
    }

    int length(int step,const Options& o) const {
        if(!fn || !step) return 0;
        const auto& c=o.c;
        int end=step+std::min(o.steps-step,max_steps);
        if(step<o.warmup) end=std::min(end,o.warmup);
        int t=step;
        for(;t<end;++t) {
            // Leave both half-step samples, output and control steps on
            // the original path, including the reset after each thermostat.
            if((t&1023)==1023 || t%o.log_every==0 || (t+1)%o.log_every==0 ||
               (o.com_period && t%o.com_period==0) || (o.xtc_period && t%o.xtc_period==0) ||
               (o.audit_every && (t%o.audit_every==0 || (t+1)%o.audit_every==0))) break;
            if(c.ensemble==Ensemble::NPT &&
               (t%c.pc_period==0 || (t-1)%c.pc_period==0 || (t+1)%c.pc_period==0 ||
                thermostat_due(t,c.tc_period) || thermostat_due(t-1,c.tc_period) ||
                thermostat_due(t+1,c.tc_period))) break;
        }
        return (t-step)&~1;
    }

    void launch(Data d,int span,int step,const Model& m) {
        State before;
        if(trace) {
            before.box=get(d.state).box;
            before.x.resize(d.n); before.v.resize(d.n);
            download(before.x.data(),d.x,d.n); download(before.v.data(),d.v,d.n);
        }
        cache.start=step;
        bool endpoint=true;
        void* args[]={&d,&scratch,&span,&trace,dense?(void*)&endpoint:(void*)&cache};
        cuda_check(cudaLaunchCooperativeKernel(fn,blocks,threads,args,0,nullptr));
        steps+=span; ++segments;
        if(!trace) return;
        vector<DirectTrace> got(size_t(span)*d.n);
        download(got.data(),trace,got.size());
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
            diff=0;
            for(int i=0;i<d.n;++i) {
                auto a=got[k*d.n+i];
                diff+=norm2(a.f-ref.f[i]);
                Vec trial=before.x[i]+(before.v[i]+a.f*(dt/m.atoms[i].mass))*dt;
                Vec v=(trial-before.x[i])*(1/dt);
                max_v=std::max(max_v,std::sqrt(norm2(v-a.v)));
                check(finite(a.f)&&finite(a.x)&&finite(a.v)&&norm2(trial-a.x)<1e-14&&max_v<1e-8,
                      "persistent integration");
                before.x[i]=a.x; before.v[i]=a.v;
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
        f<<"{\"mode\":\""<<(steps?(dense?"dense":"tile"):"standard")<<"\",\"direct_steps\":"<<steps<<",\"segments\":"<<segments<<",\"checked\":"<<checked
         <<",\"matched_l2\":"<<same_l2<<",\"reconciled\":"<<changes<<",\"max_gap_nm\":"<<max_gap
         <<",\"inner_max_l2\":"<<max_force_l2<<",\"inner_max_dv\":"<<max_v<<"}\n";
    }
};
