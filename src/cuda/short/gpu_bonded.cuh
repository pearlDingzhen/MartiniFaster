#pragma once
__device__ inline Vec arm(const uint4* x,int i,int j,Vec unit) {
    auto a=x[i],b=x[j];
    return {int32_t(a.x-b.x)*unit.x,int32_t(a.y-b.y)*unit.y,int32_t(a.z-b.z)*unit.z};
}
__device__ __forceinline__ float4 reef_pad(float3 x) {
    return make_float4(x.x,x.y,x.z,0.f);
}
struct ShortVec {
    float x,y,z;
    __device__ ShortVec operator*(float q) const {return {x*q,y*q,z*q};}
    __device__ ShortVec operator+(ShortVec b) const {return {x+b.x,y+b.y,z+b.z};}
    __device__ ShortVec operator-(ShortVec b) const {return {x-b.x,y-b.y,z-b.z};}
    __device__ float dot(ShortVec b) const {return x*b.x+y*b.y+z*b.z;}
    __device__ float3 narrow() const {return make_float3(x,y,z);}
    __device__ Vec dbl() const {return {x,y,z};}
};
__device__ __forceinline__ ShortVec arm32(const uint4* x,int i,int j,Vec unit) {
    auto a=x[i],b=x[j];
    return {int32_t(a.x-b.x)*float(unit.x),int32_t(a.y-b.y)*float(unit.y),
            int32_t(a.z-b.z)*float(unit.z)};
}

__device__ __forceinline__ ShortVec wedge(ShortVec a,ShortVec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
// Independent writes per interaction. The nonbonded subwarp then gathers
// the slots touching its bead, including the elastic network.
template<bool full,bool load_only=false>
__device__ __forceinline__ void bonded_at(Data d,int k) {
    int count=d.nb+d.na+d.nd;
    if(k>=count) return;
    // Start the long torsion blocks first. Keep warp boundaries intact.
    int offset=(d.nb+d.na)&~31;
    k=k<count-offset?k+offset:k-(count-offset);
    Vec unit=d.state->box*(1/pair::period);
    auto* x=d.pos;
    unsigned slot=(k&31)+(k>>5)*128;
    uint4 where=make_uint4(slot,slot+32,slot+64,slot+96);
    if constexpr(!full) if(d.woven) where=d.place[k];
    double potential=0;
    Vec w{};
    if(k<d.nb) {
        Bond a=d.bond[k];
        ShortVec r=arm32(x,a.i,a.j,unit);
        float r2=r.dot(r),inv=rsqrtf(r2);
        ShortVec force=r*(float(a.k)*(float(a.length)*inv-1.f));
        d.terms[where.x]=reef_pad(force.narrow());
        d.terms[where.y]=reef_pad((force*(-1.f)).narrow());
        if constexpr(full) {
            double e=double(r2*inv)-a.length;
            if constexpr(!load_only) potential=0.5*a.k*e*e;
            w=mul(r.dbl(),force.dbl());
        }
    } else if(k<d.nb+d.na) {
        Angle a=d.angle[k-d.nb];
        if(!a.restricted) {
            auto u=arm32(x,a.i,a.j,unit),v=arm32(x,a.k,a.j,unit);
            float uu=u.dot(u),vv=v.dot(v);
            float inv=rsqrtf(uu*vv),c=u.dot(v)*inv,delta=c-float(a.cos0);
            float scale=-float(a.stiff)*delta;
            float inv2=inv*inv;
            auto fu=(v*inv-u*(c*vv*inv2))*scale,fv=(u*inv-v*(c*uu*inv2))*scale;
            d.terms[where.x]=reef_pad(fu.narrow()); d.terms[where.y]=reef_pad(((fu+fv)*(-1.f)).narrow()); d.terms[where.z]=reef_pad(fv.narrow());
            if constexpr(full) {
                if constexpr(!load_only) potential=0.5*a.stiff*delta*delta;
                w=mul(u.dbl(),fu.dbl())+mul(v.dbl(),fv.dbl());
            }
        } else {
            auto u=arm32(x,a.i,a.j,unit),v=arm32(x,a.k,a.j,unit);
            auto n=wedge(u,v);
            float uu=u.dot(u),vv=v.dot(v),inv=rsqrtf(uu*vv);
            float den=n.dot(n)*(inv*inv);
            if(den>1.e-3f) {
                float c=u.dot(v)*inv,c0=float(a.cos0),delta=c-c0;
                float rcp=pair_reciprocal(den);
                float scale=-float(a.stiff)*delta*rcp*(1.f-c*c0)*rcp;
                float factor=scale*inv*(inv*inv);
                auto fu=wedge(n,u)*(vv*factor),fv=wedge(v,n)*(uu*factor);
                d.terms[where.x]=reef_pad(fu.narrow());d.terms[where.y]=reef_pad(((fu+fv)*(-1.f)).narrow());d.terms[where.z]=reef_pad(fv.narrow());
                if constexpr(full) {
                    if constexpr(!load_only) potential=0.5*a.stiff*delta*delta*rcp;
                    w=mul(u.dbl(),fu.dbl())+mul(v.dbl(),fv.dbl());
                }
            } else {
                Vec u=arm(x,a.i,a.j,unit),v=arm(x,a.k,a.j,unit);
                double uu=norm2(u),vv=norm2(v);
                double inv=rsqrt(uu*vv),c=dot(u,v)*inv,delta=c-a.cos0;
                double den=a.restricted?1-c*c:1;
                if(!(den>0)) fail(d,5);
                double scale=-a.stiff*delta/den;
                if(a.restricted) scale*=(1-c*a.cos0)/den;
                // Reuse 1/(uu*vv) for both derivatives.
                double inv2=inv*inv;
                Vec fu=(v*inv-u*(c*vv*inv2))*scale,fv=(u*inv-v*(c*uu*inv2))*scale;
                d.terms[where.x]=reef_pad(single(fu));d.terms[where.y]=reef_pad(single((fu+fv)*(-1)));d.terms[where.z]=reef_pad(single(fv));
                if constexpr(full) {
                    if constexpr(!load_only) potential=0.5*a.stiff*delta*delta/den;
                    w=mul(u,fu)+mul(v,fv);
                }
            }
        }
    } else {
        Dihedral a=d.dihedral[k-d.nb-d.na];
        if(a.mult==1) {
            // The two normals have a common factor |b|. Normalize their
            // complex product just once, without projecting either arm.
            auto u=arm32(x,a.i,a.j,unit),b=arm32(x,a.k,a.j,unit),v=arm32(x,a.l,a.k,unit);
            auto p=wedge(b,u),q=wedge(b,v);
            float bb=b.dot(b),inv=rsqrtf(bb),len=bb*inv;
            float pp=p.dot(p),qq=q.dot(q);
            if(pp>1.e-3f*bb*u.dot(u) && qq>1.e-3f*bb*v.dot(v)) {
                float cx=p.dot(q),sy=p.dot(v)*len;
                auto rot=d.phase[k-d.nb-d.na];
                float c0=float(rot.x),s0=float(rot.y);
                float scale=float(a.stiff)*rsqrtf(pp*qq);
                float du=scale*(cx*s0-sy*c0);
                if constexpr(full && !load_only) potential=a.stiff+scale*(cx*c0+sy*s0);
                auto fu=p*(du*len*pair_reciprocal(pp)),fv=q*(-du*len*pair_reciprocal(qq));
                auto fb=(fu*b.dot(u)+fv*b.dot(v))*(-inv*inv);
                d.terms[where.x]=reef_pad(fu.narrow());d.terms[where.y]=reef_pad(((fu+fb)*(-1.f)).narrow());
                d.terms[where.z]=reef_pad((fb-fv).narrow());d.terms[where.w]=reef_pad(fv.narrow());
                if constexpr(full) w=mul(u.dbl(),fu.dbl())+mul(b.dbl(),fb.dbl())+mul(v.dbl(),fv.dbl());
                if constexpr(full) d.ew[d.n+k]=energy(load_only?0.:potential,w);
                return;
            }
        }
        Vec u=arm(x,a.i,a.j,unit),b=arm(x,a.k,a.j,unit),v=arm(x,a.l,a.k,unit);
        double linv=rsqrt(norm2(b));
        Vec e=b*linv;
        double eu=dot(e,u),ev=dot(e,v);
        Vec p=u-e*eu,q=v-e*ev;
        double sy=dot(e,cross(p,q)),cx=dot(p,q),du;
        if(a.mult==1) {
            // Rotate the normalized (cos phi, sin phi) by the fixed phase.
            auto phase=d.phase[k-d.nb-d.na];
            double scale=a.stiff*rsqrt(cx*cx+sy*sy);
            du=scale*(cx*phase.y-sy*phase.x);
            if constexpr(full && !load_only) potential=a.stiff+scale*(cx*phase.x+sy*phase.y);
        } else if(a.mult) {
            double arg=a.mult*atan2(sy,cx)-a.phase;
            du=-a.mult*a.stiff*sin(arg);
            if constexpr(full && !load_only) potential=a.stiff*(1+cos(arg));
        } else {
            double delta=remainder(atan2(sy,cx)-a.phase,2*pi);
            du=a.stiff*delta;
            if constexpr(full && !load_only) potential=0.5*a.stiff*delta*delta;
        }
        Vec fu=cross(e,p)*(du/norm2(p)),fv=cross(e,q)*(-du/norm2(q));
        Vec fb=(fu*eu+fv*ev)*(-linv);
        d.terms[where.x]=reef_pad(single(fu));d.terms[where.y]=reef_pad(single((fu+fb)*(-1)));
        d.terms[where.z]=reef_pad(single(fb-fv));d.terms[where.w]=reef_pad(single(fv));
        if constexpr(full) w=mul(u,fu)+mul(b,fb)+mul(v,fv);
    }
    if constexpr(full) d.ew[d.n+k]=energy(load_only?0.:potential,w);
}
template<bool full,bool load_only=false>
__global__ void bonded(Data d) {bonded_at<full,load_only>(d,ix());}
__device__ __forceinline__ void controls_at(Data d) {
    int g=threadIdx.x;
    auto& s=*d.state;
    if(g>=3 || atomicAdd(&s.stopped,0))return;
    int step=s.current_step+1;
    double x=1.;
    if(g<d.tc_groups && (d.tc_span==1 || step%d.tc_span==1)) {
        auto noise=d.draws[step];
        double k=s.kinetic.group[g];
        double a=sqrt(d.tc_decay*k)+sqrt(d.tc_var)*noise.gaussian[g];
        x=copysign(sqrt((a*a+d.tc_var*noise.chi[g])/k),a);
    }
    s.lambda[g]=x;
    s.ticks[g]=pair::period/s.box[g];
}
template<bool full,bool load_only>
__global__ void reuse_bonded(Data d) {
    constexpr int guard_blocks=64;
    int t=int(blockIdx.x);
    if(d.tc_fast && blockIdx.x+1==gridDim.x) {controls_at(d);return;}
    int work=t*128+threadIdx.x;
    if(t<guard_blocks) certify_at(d,work);
    else bonded_at<full,load_only>(d,work-128*guard_blocks);
}
__global__ void spread(Data d) {
    if(d.state->stopped) return;
    int k=ix()/4,t=ix()%4;
    if(k<d.ns) {
        const Virtual& a=d.sites[k];
        Vec f=d.f[a.i]*a.w[t];
        auto& parent=d.f[a.id[t]];
        atomicAdd(&parent.x,f.x);
        atomicAdd(&parent.y,f.y);
        atomicAdd(&parent.z,f.z);
    }
    // Each set of four threads handling one site belongs to a single block.
    __syncthreads();
    if(k<d.ns && !t) d.f[d.sites[k].i]={};
}

// A warp owns a connected component. Same-color edges have no shared
// endpoints. Iterate in shared memory until every edge satisfies SHAKE.
template<bool full>
__global__ void constrain(Data d,double tolerance) {
    if(d.state->stopped) return;
    int lane=threadIdx.x;
    const Component& c=d.component[blockIdx.x];
    __shared__ double3 pos[64];
    Box box(d.state->box);
    for(int k=lane;k<c.n;k+=32) {
        Vec v=d.trial[c.id[k]];
        pos[k]=make_double3(v.x,v.y,v.z);
    }
    __syncwarp();
    Vec virial{};
    for(int pass=0;pass<512;++pass) {
        bool changed=false;
        for(int color=0;color<c.colors;++color) {
            Edge e=d.edge[c.offset+32*color+lane];
            if(e.i>=0) {
                int i=c.id[e.i],j=c.id[e.j];
                auto a=pos[e.i],b=pos[e.j];
                Vec r=box.image({a.x-b.x,a.y-b.y,a.z-b.z});
                double target=e.length*e.length,error=target-norm2(r);
                if(fabs(error)>tolerance*target) {
                    Vec old=box.image(d.x[i]-d.x[j]);
                    double wi=1/d.atom[i].mass,wj=1/d.atom[j].mass;
                    double overlap=dot(r,old);
                    if(!(overlap>1e-12*target)) fail(d,6);
                    Vec imp=old*(error/(2*(wi+wj)*overlap));
                    pos[e.i]=make_double3(a.x+imp.x*wi,a.y+imp.y*wi,a.z+imp.z*wi);
                    pos[e.j]=make_double3(b.x-imp.x*wj,b.y-imp.y*wj,b.z-imp.z*wj);
                    if constexpr(full)
                        virial+=mul(old,imp)*(e.length/(sqrt(norm2(old))*dt*dt));
                    changed=true;
                }
            }
            __syncwarp();
        }
        if(!__any_sync(warp,changed)) {
            break;
        }
        if(pass==511 && !lane) fail(d,7);
    }
    for(int k=lane;k<c.n;k+=32) {
        auto v=pos[k];
        d.trial[c.id[k]]={v.x,v.y,v.z};
    }
    if constexpr(full) {
        Vec w{sum(virial.x),sum(virial.y),sum(virial.z)};
        if(!lane) d.ew[d.n+d.nb+d.na+d.nd+blockIdx.x]=energy(0,w);
    }
}

// For three colors, reuse edge geometry and mass factors in every pass.
// The solver only exchanges accumulated displacements.
constexpr int guess_sweeps=5;
struct Corrections {
    unsigned route;
    Vec left{},right{};
    __device__ inline void begin(int color) {
        // Idle edges also forward a vertex to its next active color.
        int src=(route>>(5*color))&31;
        right={__shfl_sync(warp,right.x,src),__shfl_sync(warp,right.y,src),
               __shfl_sync(warp,right.z,src)};
    }
    __device__ inline Vec get(int,int) const {return left-right;}
    __device__ inline void update(int,int,Vec ai,Vec aj,double impulse) {
        left+=ai*impulse;
        right-=aj*impulse;
    }
    __device__ inline void end() {}
    __device__ inline bool mirrored(int i,int j) const {return (route&(1u<<29)) && i>j;}
    __device__ inline void store(Data d,const Component& c) const {
        int i=int((route>>15)&127)-1,j=int((route>>22)&127)-1;
        if(i>=0) d.trial[c.id[i]]+=left;
        if(j>=0) d.trial[c.id[j]]+=right;
    }
};
template<bool full>
__global__ void constrain_three(Data d,double tolerance) {
    if(d.state->stopped) return;
    int lane=threadIdx.x;
    if constexpr(!full) if(int(blockIdx.x)>=d.nc){
        int k=(int(blockIdx.x)-d.nc)*32+lane;
        if(k<d.side_n) {
            int i=d.side_id[k];
            d.f[i]=column_force(d,i);
        }
        return;
    }
    const auto& c=d.component[blockIdx.x];
    Corrections state{c.route[lane]};
    Guide guides[3];
    #pragma unroll
    for(int k=0;k<3;++k) guides[k]=d.weights[96*blockIdx.x+32*k+lane];
    // Each mapped site has exactly these four parents, all owned by this warp.
    if(!full && d.woven) {
        for(int k=lane;k<c.n;k+=32) {
            auto recipe=d.vertex_recipe[64*blockIdx.x+k];
            int i=recipe.x;
            int site=int(recipe.y>>6)-1;
            Vec origin=d.x[i],velocity=d.v[i];
            const auto param=d.props[i];
            Vec f=ribbon_force(d,i,recipe.y&63);
            if(site>=0) {
                auto other=d.pending[site];
                f+=Vec{other.x,other.y,other.z}*__hiloint2double(recipe.w,recipe.z);
                if(!(k&3)) d.f[site]={};
            }
            d.f[i]=f;
            // Keep the trial velocity in registers on the plain path.
            const auto& state=*d.state;
            Vec v=velocity*state.lambda[param.flags&Param::bath_mask]+f*param.kick-mul(state.drag,velocity);
            d.trial[i]=origin+v*dt;
        }
        __syncwarp();
    } else {
    if(d.site_for_component && c.front_size==4) {
        int t=d.site_for_component[8*blockIdx.x+(lane>>2)],q=lane&3;
        if(t>=0) {
            auto v=d.sites[t];
            d.f[v.id[q]]+=d.f[v.i]*v.w[q];
        }
        __syncwarp();
        if(t>=0 && !q) d.f[d.sites[t].i]={};
        __syncwarp();
    }
    for(int k=lane;k<c.n;k+=32) {
        int i=c.id[k];
        d.trial[i]=predicted(d,i);
    }
    __syncwarp();
    }
    struct Prepared {
        int i,j;
        Vec old,trial,ai,aj;
        double target,a,b,total,gain;
        float3 fa,fb,twice;
        float initial,impulse;
    };
    Prepared work[3]{};
    Box box(d.state->box);

    #pragma unroll
    for(int k=0;k<3;++k) {
        Prepared& w=work[k];
        w.i=-1;
        auto weight=guides[k];
        if(!weight.a) continue;
        int i=int(weight.a)-1,j=int(weight.b&0x7fffffffU);
        w.i=i;
        w.j=int(weight.b>>31);
        w.old=box.image(d.x[i]-d.x[j]);
        w.trial=box.image(d.trial[i]-d.trial[j]);
        w.target=weight.target;
        w.a=weight.x;w.b=weight.y;
        w.total=0;
        // Initial orientation is mandatory, even with precomputed gains.
        double initial=dot(w.trial,w.old);
        if(!(initial>1e-12*w.target)) fail(d,6);
        w.gain=w.a+w.b;
        w.ai=w.old*w.a;
        w.aj=w.old*w.b;
        w.fa=single(w.ai);
        w.fb=single(w.aj);
        w.twice=single(w.trial*2.);
        w.initial=float(w.target-norm2(w.trial));
    }
    __syncwarp();
    // Mild over-relaxation shortens the tail for coupled rings and chains.
    // The convergence test and accepted displacements always use FP64.
    // Use the original projection denominator for the first 18 iterations.
    // For slow components switch back to the current SHAKE denominator.
    // Initial guess only. Work with the displacement from the free trial,
    // forming target - |trial|^2 in double before casting the small residual.
    // Every lane carries the right endpoint even on an inactive color.
    float3 a{},b{};
    #pragma unroll
    for(int pass=0;pass<guess_sweeps;++pass) {
        #pragma unroll
        for(int k=0;k<3;++k) {
            auto& w=work[k];
            int src=(state.route>>(5*k))&31;
            b=make_float3(__shfl_sync(warp,b.x,src),__shfl_sync(warp,b.y,src),
                          __shfl_sync(warp,b.z,src));
            float x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
            float coeff=w.initial-(x*(w.twice.x+x)+y*(w.twice.y+y)+z*(w.twice.z+z));
            coeff=w.i<0?0.f:coeff;
            w.impulse+=coeff;
            a=make_float3(a.x+coeff*w.fa.x,a.y+coeff*w.fa.y,a.z+coeff*w.fa.z);
            b=make_float3(b.x-coeff*w.fb.x,b.y-coeff*w.fb.y,b.z-coeff*w.fb.z);
        }
    }
    // Discard the single-precision positions. Reapply the scalar impulses
    // along the original mass-weighted FP64 directions and include them in
    // the virial. Only the full double-precision loop can accept a solution.
    #pragma unroll
    for(int k=0;k<3;++k) {
        auto& w=work[k];
        state.begin(k);
        if(w.i<0) continue;
        double coeff=w.impulse;
        if constexpr(full) w.total=coeff;
        state.update(w.i,w.j,w.ai,w.aj,coeff);
    }
    #pragma unroll
    for(int k=0;k<3;++k) {
        auto& w=work[k];
        state.begin(k);
        if(w.i<0)continue;
        Vec r=w.trial+state.get(w.i,w.j);
        w.initial=float(w.target-norm2(r));
        w.twice=single(r*2.);
        w.impulse=0;
    }
    a={}; b={};
    #pragma unroll
    for(int pass=0;pass<5;++pass) {
        #pragma unroll
        for(int k=0;k<3;++k) {
            auto& w=work[k];
            int src=(state.route>>(5*k))&31;
            b=make_float3(__shfl_sync(warp,b.x,src),__shfl_sync(warp,b.y,src),
                          __shfl_sync(warp,b.z,src));
            float x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
            float coeff=w.initial-(x*w.twice.x+y*w.twice.y+z*w.twice.z);
            coeff=w.i<0?0.f:coeff;
            w.impulse+=coeff;
            a=make_float3(a.x+coeff*w.fa.x,a.y+coeff*w.fa.y,a.z+coeff*w.fa.z);
            b=make_float3(b.x-coeff*w.fb.x,b.y-coeff*w.fb.y,b.z-coeff*w.fb.z);
        }
    }
    // Discard the single-precision positions. Reapply the scalar impulses
    // along the original mass-weighted FP64 directions and include them in
    // the virial. Only the full double-precision loop can accept a solution.
    #pragma unroll
    for(int k=0;k<3;++k) {
        auto& w=work[k];
        state.begin(k);
        if(w.i<0) continue;
        double coeff=w.impulse;
        if constexpr(full) w.total+=coeff;
        state.update(w.i,w.j,w.ai,w.aj,coeff);
    }
    unsigned src0=state.route&31u;
    unsigned src1=__shfl_sync(warp,src0,int((state.route>>5)&31u));
    bool redo=false;
    #pragma unroll
    for(int k=0;k<3;++k) {
        auto &w=work[k];
        Vec right=state.right;
        if(k<2) {
            int src=int(k==0?src0:src1);
            right={__shfl_sync(warp,right.x,src),__shfl_sync(warp,right.y,src),
                   __shfl_sync(warp,right.z,src)};
        }
        if(w.i>=0) {
            Vec r=w.trial+(state.left-right);
            redo|=!(fabs(w.target-norm2(r))<=tolerance*w.target &&
                    dot(r,w.old)>1e-12*w.target);
        }
    }
    if(!__any_sync(warp,redo)) {
    } else {
    for(int pass=0;pass<512;++pass) {
        bool changed=false;
        #pragma unroll
        for(int k=0;k<3;++k) {
            Prepared& w=work[k];
            state.begin(k);
            if(w.i>=0) {
                Vec r=w.trial+state.get(w.i,w.j);
                double error=w.target-norm2(r);
                bool update=fabs(error)>tolerance*w.target;
                changed|=update;
                double coeff=update?error:0.;
                if(pass>=18) {
                    double overlap=dot(r,w.old);
                    if(!(overlap>1e-12*w.target && w.gain>0)) {
                        fail(d,6);
                        coeff=0;
                    } else coeff*=0.5/(overlap*w.gain);
                }
                state.update(w.i,w.j,w.ai,w.aj,coeff);
                if constexpr(full) w.total+=coeff;
            }
            state.end();
        }
        if(!__any_sync(warp,changed)) {
            break;
        }
        if(pass==511 && !lane) fail(d,7);
    }
    #pragma unroll
    for(int k=0;k<3;++k) {
        auto& w=work[k];
        state.begin(k);
        if(w.i<0) continue;
        Vec r=w.trial+state.get(w.i,w.j);
        if(!(dot(r,w.old)>1e-12*w.target)) fail(d,6);
        // w.a already contains gain * mj / (mi+mj).
    }
    }
    state.store(d,c);
    if constexpr(full) {
        Vec w{};
        #pragma unroll
        for(int k=0;k<3;++k) {
            const auto& a=work[k];
            if(a.i<0 || ((state.route&(1u<<29)) && a.j)) continue;
            double reduced=a.a*d.atom[a.i].mass; // includes the static gain
            w+=mul(a.old,a.old)*(a.total*reduced*sqrt(a.target/norm2(a.old))/(dt*dt));
        }
        w={sum(w.x),sum(w.y),sum(w.z)};
        if(!lane) d.ew[d.n+d.nb+d.na+d.nd+blockIdx.x]=energy(0,w);
    }
}
