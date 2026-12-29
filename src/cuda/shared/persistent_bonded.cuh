#pragma once
__device__ inline Vec arm(const uint4* x,int i,int j,Vec unit) {
    auto a=x[i],b=x[j];
    return {int32_t(a.x-b.x)*unit.x,int32_t(a.y-b.y)*unit.y,int32_t(a.z-b.z)*unit.z};
}
// Independent writes per interaction. The nonbonded subwarp then gathers
// the slots touching its bead, including the elastic network.
template<bool full>
__global__ void bonded(Data d) {
    int k=ix();
    if(k>=d.nb+d.na+d.nd) return;
    Vec unit=d.state->box*(1/pair::period);
    auto* x=d.pos;
    auto* f=d.terms+4*k;
    double potential=0;
    Vec w{};
    if(k<d.nb) {
        Bond a=d.bond[k];
        Vec r=arm(x,a.i,a.j,unit);
        double r2=norm2(r),inv=rsqrt(r2);
        double e=r2*inv-a.length;
        Vec force=r*(a.k*(a.length*inv-1));
        f[0]=single(force);
        f[1]=single(force*(-1));
        if constexpr(full) {
            potential=0.5*a.k*e*e;
            w=mul(r,force);
        }
    } else if(k<d.nb+d.na) {
        Angle a=d.angle[k-d.nb];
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
        f[0]=single(fu);f[1]=single((fu+fv)*(-1));f[2]=single(fv);
        if constexpr(full) {
            potential=0.5*a.stiff*delta*delta/den;
            w=mul(u,fu)+mul(v,fv);
        }
    } else {
        Dihedral a=d.dihedral[k-d.nb-d.na];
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
            if constexpr(full) potential=a.stiff+scale*(cx*phase.x+sy*phase.y);
        } else if(a.mult) {
            double arg=a.mult*atan2(sy,cx)-a.phase;
            du=-a.mult*a.stiff*sin(arg);
            if constexpr(full) potential=a.stiff*(1+cos(arg));
        } else {
            double delta=remainder(atan2(sy,cx)-a.phase,2*pi);
            du=a.stiff*delta;
            if constexpr(full) potential=0.5*a.stiff*delta*delta;
        }
        Vec fu=cross(e,p)*(du/norm2(p)),fv=cross(e,q)*(-du/norm2(q));
        Vec fb=(fu*eu+fv*ev)*(-linv);
        f[0]=single(fu);f[1]=single((fu+fb)*(-1));
        f[2]=single(fb-fv);f[3]=single(fv);
        if constexpr(full) w=mul(u,fu)+mul(b,fb)+mul(v,fv);
    }
    if constexpr(full) d.ew[d.n+k]=energy(potential,w);
}
__global__ void spread(Data d) {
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
constexpr int guess_sweeps=14;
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
    int lane=threadIdx.x;
    const auto& c=d.component[blockIdx.x];
    Corrections state{c.route[lane]};
    // Each mapped site has exactly these four parents, all owned by this warp.
    if(d.site_for_component && c.n==4) {
        int t=d.site_for_component[blockIdx.x];
        if(t>=0) {
            auto v=d.sites[t];
            if(lane<4) d.f[v.id[lane]]+=d.f[v.i]*v.w[lane];
            __syncwarp();
            if(!lane) d.f[v.i]={};
        }
    }
    for(int k=lane;k<c.n;k+=32) {
        int i=c.id[k];
        d.trial[i]=predicted(d,i);
    }
    __syncwarp();
    struct Prepared {
        int i,j;
        Vec old,trial,ai,aj;
        double target,a,b,total,gain;
        float3 fa,fb,twice;
        float initial,impulse;
    };
    Prepared work[3]{};
    Box box(d.state->box);
    double relaxation=c.n<=3?1.:(c.n==4?1.15:1.11);
    #pragma unroll
    for(int k=0;k<3;++k) {
        Prepared& w=work[k];
        w.i=-1;
        Edge e=d.edge[c.offset+32*k+lane];
        if(e.i<0) continue;
        w.i=e.i;w.j=e.j;
        int i=c.id[e.i],j=c.id[e.j];
        w.old=box.image(d.x[i]-d.x[j]);
        w.trial=box.image(d.trial[i]-d.trial[j]);
        double mi=d.atom[i].mass,mj=d.atom[j].mass;
        w.target=e.length*e.length;
        w.a=mj/(mi+mj);w.b=mi/(mi+mj);
        w.total=0;
        double initial=dot(w.trial,w.old);
        if(!(initial>1e-12*w.target)) fail(d,6);
        w.gain=initial>1e-12*w.target?0.5*relaxation/initial:0.;
        w.ai=w.old*(w.a*w.gain);
        w.aj=w.old*(w.b*w.gain);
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
    #pragma unroll 1
    for(int pass=0;pass<guess_sweeps;++pass) {
        #pragma unroll
        for(int k=0;k<3;++k) {
            auto& w=work[k];
            int src=(state.route>>(5*k))&31;
            b=make_float3(__shfl_sync(warp,b.x,src),__shfl_sync(warp,b.y,src),
                          __shfl_sync(warp,b.z,src));
            if(w.i<0) continue;
            float x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
            float coeff=w.initial-(x*(w.twice.x+x)+y*(w.twice.y+y)+z*(w.twice.z+z));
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
        if constexpr(full) w.total*=w.gain;
    }
    state.store(d,c);
    if constexpr(full) {
        Vec w{};
        #pragma unroll
        for(int k=0;k<3;++k) {
            const auto& a=work[k];
            if(a.i<0 || state.mirrored(a.i,a.j)) continue;
            double reduced=a.a*d.atom[c.id[a.i]].mass;
            w+=mul(a.old,a.old)*(a.total*reduced*sqrt(a.target/norm2(a.old))/(dt*dt));
        }
        w={sum(w.x),sum(w.y),sum(w.z)};
        if(!lane) d.ew[d.n+d.nb+d.na+d.nd+blockIdx.x]=energy(0,w);
    }
}
