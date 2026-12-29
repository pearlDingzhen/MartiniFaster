#pragma once
constexpr double pressure_unit=16.60539067173847;
// A graph has constant kernel arguments. Its draws must still use the live
// step. The existing step -1 is reserved for kinetic sampling only.
constexpr int replay_step=-2;
struct Control {
    Vec dof;
    Conditions c;
    int groups;
    bool isotropic;
};
// Leap-frog consumes the half-step kinetic energy collected one step earlier.
__host__ __device__ inline bool thermostat_due(int step,int period) {
    return period==1 || step%period==1;
}
__host__ __device__ inline bool crescale_due(int step,const Conditions& c) {
    return c.ensemble==Ensemble::NPT && c.barostat==Barostat::CRescale && step%c.pc_period==0;
}
__global__ void coupling(Data d,Control cfg,int step) {
    if(d.state->stopped) return;
    auto& s=*d.state;
    if(step==replay_step) step=s.current_step;
    auto c=cfg.c;
    s.lambda={1,1,1};
    if(c.ensemble!=Ensemble::NVE && thermostat_due(step,c.tc_period)) {
        auto r=d.draws[step];
        double span=dt*c.tc_period;
        double decay=exp(-span/c.tau_t);
        double variance=-expm1(-span/c.tau_t)*kb*c.temperature*0.5;
        for(int g=0;g<cfg.groups;++g) {
            double k=s.kinetic.group[g];
            double radial=sqrt(decay*k)+sqrt(variance)*r.gaussian[g];
            s.lambda[g]=copysign(sqrt((radial*radial+variance*r.chi[g])/k),radial);
        }
    }
    Vec l=s.box;
    s.ticks={pair::period/l.x,pair::period/l.y,pair::period/l.z};
    s.after=l;
    s.drag={};
    if(c.ensemble==Ensemble::NPT && c.barostat==Barostat::ParrinelloRahman &&
       step>0 && (step-1)%c.pc_period==0) {
        Vec p=s.pressure;
        double k=l.x*l.y*l.z*4*pi*pi/(3*c.tau_p*c.tau_p*fmax(l.x,fmax(l.y,l.z)));
        double xy=0.5*k*c.compress_xy*((p.x-c.pressure_xy)/(l.x*l.x)+
                                       (p.y-c.pressure_xy)/(l.y*l.y));
        double span=dt*c.pc_period;
        Vec accel{xy*l.x,xy*l.y,k*c.compress_z*(p.z-c.pressure_z)/l.z};
        if(cfg.isotropic) accel=l*((2*xy+accel.z/l.z)/3);
        s.velocity+=accel*span;
        s.velocity.y=s.velocity.x*l.y/l.x;
        if(cfg.isotropic) s.velocity.z=s.velocity.x*l.z/l.x;
        s.after+=s.velocity*span;
        s.drag=div3(s.velocity*span,l);
        for(int k=0;k<3;++k)
            if(!(s.after[k]>2*rc && fabs(s.drag[k])<0.01)) fail(d,8);
    }
    // Prepare the next force evaluation before the integration kernels
    // produce positions in the new box, including any virtual sites.
    if(!crescale_due(step,c)) prepare_list(d,s.after);
}
// Derive a single affine map from this step's diagonal pressures.
// xy has a shared area noise, independent of the z noise. The factors
// operate on lengths. Only one random number is needed for isotropic NPT.
__device__ inline void stochastic_box(Data d,Control cfg,int step,Vec p) {
    auto& s=*d.state;
    const auto& c=cfg.c;
    double2 normal=d.pressure_draws[step/c.pc_period];
    double theta=kb*c.temperature*pressure_unit/(s.box.x*s.box.y*s.box.z);
    double h=dt*c.pc_period/(3*c.tau_p);
    double xy=c.compress_xy*h,z=c.compress_z*h;
    Vec mu;
    if(cfg.isotropic) {
        double m=exp(xy*((p.x+p.y+p.z)/3-c.pressure_xy)+sqrt(2*theta*xy/3)*normal.x);
        mu={m,m,m};
    } else {
        double m=exp(xy*((p.x+p.y)*0.5-c.pressure_xy)+sqrt(theta*xy)*normal.x);
        mu={m,m,exp(z*(p.z-c.pressure_z)+sqrt(2*theta*z)*normal.y)};
    }
    for(int k=0;k<3;++k) {
        if(!(fabs(mu[k]-1)<0.01 && s.box[k]*mu[k]>2*rc)) {
            fail(d,8);
            mu={1,1,1};
            break;
        }
    }
    s.inverse_mu=div3({1,1,1},mu);
    s.after=mul(s.box,mu);
    prepare_list(d,s.after);
}
__global__ void propagate(Data d) {
    if(d.state->stopped) return;
    int i=ix();
    if(i>=d.n || d.atom[i].mass==0) return;
    d.trial[i]=predicted(d,i);
}

// Deterministic two-stage double reductions. Every lane calls this function.
template<int n> __device__ inline void block_sum(double (&r)[n]) {
    __shared__ double partial[n][width/32];
    int lane=threadIdx.x&31;
    #pragma unroll
    for(int i=0;i<n;++i) {
        double v=sum(r[i]);
        if(lane==0) partial[i][threadIdx.x/32]=v;
    }
    __syncthreads();
    if(threadIdx.x<32) {
        #pragma unroll
        for(int i=0;i<n;++i) r[i]=sum(lane<width/32?partial[i][lane]:0.);
    }
}
// One global translation group. Reuse reduction scratch after energy and
// kinetic-energy sampling, before the next leap-frog update.
__global__ void momentum(Data d) {
    if(d.state->stopped) return;
    int i=ix();
    double r[4]={};
    if(i<d.n) {
        r[3]=d.atom[i].mass;
        for(int k=0;k<3;++k) r[k]=r[3]*d.v[i][k];
    }
    block_sum(r);
    if(!threadIdx.x) d.partial[blockIdx.x]=make_double4(r[0],r[1],r[2],r[3]);
}
__global__ void center_velocities(Data d) {
    if(d.state->stopped) return;
    double r[4]={};
    for(int i=threadIdx.x;i<(d.n+width-1)/width;i+=width) {
        auto v=d.partial[i];
        r[0]+=v.x;r[1]+=v.y;r[2]+=v.z;r[3]+=v.w;
    }
    block_sum(r);
    __shared__ double drift[3];
    if(!threadIdx.x) for(int k=0;k<3;++k) drift[k]=r[k]/r[3];
    __syncthreads();
    const int i=ix();
    if(i<d.n && d.atom[i].mass>0) d.v[i]-=Vec{drift[0],drift[1],drift[2]};
}
__global__ void finish_box(Data d) {
    if(d.state->stopped) return;d.state->box=d.state->after;}
enum class Update { Sample, Integrate, Predict, Rescale };

// Keep invalid lanes in the last warp active for the shuffles. Each
// independent strand writes exactly one virtual position in its first lane.
__device__ __forceinline__ void publish_next_sites(Data d) {
    if(d.state->stopped) return;
    constexpr int strand=32;
    int t=ix()/strand,lane=threadIdx.x&(strand-1);
    bool active=t<d.ns;
    Virtual a=d.sites[active?t:0];
    auto& s=*d.state;
    int slot=d.slot[a.i];

    int j=lane&3,axis=(lane/4)&3;
    double len=s.after[axis],scale=s.ticks[axis];
    Vec trial=d.trial[a.id[j]];
    double p=round(trial[axis]*scale)*len*(1/pair::period);
    double origin=__shfl_sync(warp,p,0,4);
    double arm=p-origin;
    if(fabs(arm)>=.5*len) arm-=nearbyint(arm*(1/len))*len;
    double xi=origin;
    #pragma unroll
    for(int k=0;k<4;++k) xi+=__shfl_sync(warp,arm,k,4)*a.w[k];
    double tick=xi/len*pair::period;
    if(!(fabs(tick)<0x1p52)) fail(d,2);
    unsigned lo=unsigned(__double2ll_rn(tick));
    Vec x{__shfl_sync(warp,xi,0),__shfl_sync(warp,xi,4),__shfl_sync(warp,xi,8)};
    uint4 packed=make_uint4(__shfl_sync(warp,lo,0),__shfl_sync(warp,lo,4),
                            __shfl_sync(warp,lo,8),d.props[a.i].key);
    if(!lane && active) {
        d.x[a.i]=x;
        d.pos[a.i]=packed;
        if(slot>=0) d.bin[slot]=packed;
        position_ready(d,a.i,x,true,true,packed);
    }
}
__global__ void next_sites(Data d) {
    if(d.state->stopped) return;
    constexpr int strand=32;
    int t=ix()/strand,lane=threadIdx.x&(strand-1);
    bool active=t<d.ns;
    Virtual a=d.sites[active?t:0];
    auto& s=*d.state;
    int slot=d.slot[a.i];

    int j=lane&3,axis=(lane/4)&3;
    double len=s.after[axis],scale=s.ticks[axis];
    Vec trial=d.trial[a.id[j]];
    double p=round(trial[axis]*scale)*len*(1/pair::period);
    double origin=__shfl_sync(warp,p,0,4);
    double arm=p-origin;
    if(fabs(arm)>=.5*len) arm-=nearbyint(arm*(1/len))*len;
    double xi=origin;
    #pragma unroll
    for(int k=0;k<4;++k) xi+=__shfl_sync(warp,arm,k,4)*a.w[k];
    double tick=xi/len*pair::period;
    if(!(fabs(tick)<0x1p52)) fail(d,2);
    unsigned lo=unsigned(__double2ll_rn(tick));
    Vec x{__shfl_sync(warp,xi,0),__shfl_sync(warp,xi,4),__shfl_sync(warp,xi,8)};
    uint4 packed=make_uint4(__shfl_sync(warp,lo,0),__shfl_sync(warp,lo,4),
                            __shfl_sync(warp,lo,8),d.props[a.i].key);
    if(!lane && active) {
        d.x[a.i]=x;
        d.pos[a.i]=packed;
        if(slot>=0) d.bin[slot]=packed;
        position_ready(d,a.i,x,true,true,packed);
    }
}
template<Update op,bool collect=true,bool unit=false> __global__ void moments(Data d) {
    if(d.state->stopped) return;
    int i=ix();
    if constexpr(unit && op==Update::Integrate && !collect) {
        if(d.pending && d.ns) {
            int extra=(d.ns+4-1)/4;
            if(int(blockIdx.x)<extra) {
                publish_next_sites(d);
                return;
            }
            i-=extra*int(blockDim.x);
        }
    }
    double r[6]={};
    if(i<d.n && d.props[i].kick!=0) {

        Vec v=d.v[i],trial{};
        if constexpr(op==Update::Integrate || op==Update::Predict) {
            if constexpr(unit) {
                Vec origin=d.x[i];
                if(d.props[i].flags&Param::constrained) {
                    trial=d.trial[i];
                    v=(trial-origin)*(1/dt);
                } else {
                    v+=d.f[i]*d.props[i].kick;
                    trial=origin+v*dt;
                }
            } else {
                trial=(d.props[i].flags&Param::constrained)?d.trial[i]:predicted(d,i);
                if constexpr(op==Update::Predict) d.trial[i]=trial;
                v=(trial-d.x[i])*(1/dt);
            }
            d.v[i]=v;
        }
        if constexpr(op==Update::Rescale) {
            v=mul(v,d.state->inverse_mu);
            d.v[i]=v;
        }
        // Predict leaves constrained coordinates in d.trial until the
        // virial and kinetic terms have determined the new box.
        if constexpr(op==Update::Integrate || op==Update::Rescale) {
            // The barostat dilation preserves fractional coordinates. Keep
            // the image number for writing whole molecules back to GRO.
            if constexpr(op==Update::Rescale) trial=d.trial[i];
            if constexpr(unit) {
            constexpr double bias=0x1.8p52;
            auto s=d.state->ticks;
            Vec t{__fma_rn(trial.x,s.x,bias),__fma_rn(trial.y,s.y,bias),__fma_rn(trial.z,s.z,bias)};
            Vec next;
            if(((__double2hiint(t.x)>>20)==0x433 && (__double2hiint(t.y)>>20)==0x433 && (__double2hiint(t.z)>>20)==0x433)) {
                auto packed=make_uint4(unsigned(__double2loint(t.x)),unsigned(__double2loint(t.y)),
                                    unsigned(__double2loint(t.z)),d.props[i].key);
                d.pos[i]=packed;
                Vec tick{t.x-bias,t.y-bias,t.z-bias};
                next=mul(tick,d.state->after)*(1/pair::period);
                d.x[i]=next;
                position_ready(d,i,next,false,false,packed);
            } else {
                Vec q=mul(trial,d.state->ticks);
                Vec tick{rint(q.x),rint(q.y),rint(q.z)};
                next=mul(tick,d.state->after)*(1/pair::period);
                d.x[i]=next;
                store_position(d,i,next,tick);
            }
            } else {
            Vec q=mul(trial,d.state->ticks);
            // For |q|<2^51 the ulp of (bias+q) is one. Its low
            // 32 bits are the rounded signed tick modulo 2^32.
            constexpr double bias=0x1.8p52;
            Vec next;
            if(fabs(q.x)<0x1p51 && fabs(q.y)<0x1p51 && fabs(q.z)<0x1p51) {
                Vec t{__dadd_rn(q.x,bias),__dadd_rn(q.y,bias),__dadd_rn(q.z,bias)};
                auto packed=make_uint4(unsigned(__double2loint(t.x)),unsigned(__double2loint(t.y)),
                                    unsigned(__double2loint(t.z)),d.props[i].key);
                d.pos[i]=packed;
                Vec tick{t.x-bias,t.y-bias,t.z-bias};
                next=mul(tick,d.state->after)*(1/pair::period);
                d.x[i]=next;
                position_ready(d,i,next,false,false,packed);
            } else {
                Vec tick{rint(q.x),rint(q.y),rint(q.z)};
                next=mul(tick,d.state->after)*(1/pair::period);
                d.x[i]=next;
                store_position(d,i,next,tick);
            }
            }
        }
        if constexpr(!collect) return;
        Vec k=mul(v,v)*(0.5*d.atom[i].mass);
        double total=k.x+k.y+k.z;
        int g=d.props[i].flags&Param::bath_mask;
        r[0]=g==0?total:0; r[1]=g==1?total:0; r[2]=g==2?total:0;
        r[3]=k.x;r[4]=k.y;r[5]=k.z;
    }
    if constexpr(collect) {
        block_sum(r);
        if(!threadIdx.x) d.moment[blockIdx.x]={{r[0],r[1],r[2]},{r[3],r[4],r[5]}};
    }
}
// Non-sampled pressure steps only. All producer slots are initialized,
// including the non-leading members of a shared water group.
template<bool bath> __global__ void pressure_reduce(Data d,int size) {
    if(d.state->stopped) return;
    int i=ix();
    double r[bath?9:2]={};
    if(i<d.n && d.props[i].kick!=0) {
        Vec incoming=d.v[i];
        Vec trial=(d.props[i].flags&Param::constrained)?d.trial[i]:predicted(d,i);
        d.trial[i]=trial;
        Vec v=(trial-d.x[i])*(1/dt);
        d.v[i]=v;
        Vec k=(mul(incoming,incoming)+mul(v,v))*(0.5*d.atom[i].mass);
        r[0]=k.x+k.y;r[1]=k.z;
        if constexpr(bath) {
            Vec post=mul(v,v)*(0.5*d.atom[i].mass);
            int g=d.props[i].flags&Param::bath_mask;
            #pragma unroll
            for(int j=0;j<3;++j) {
                r[2+j]=g==j?post.x+post.y:0.;
                r[5+j]=g==j?post.z:0.;
            }
            r[8]=post.x;
        }
    }
    if(i<d.n && (i<d.wbegin || i>=d.wend || i-d.wbegin<*d.group_count)) {
        auto t=d.ew[i]; r[0]+=t.x+t.y;r[1]+=t.z;
    }
    // For i>=n the very first record may already be a bonded term.
    int pitch=int(gridDim.x*blockDim.x);
    for(int j=i<d.n?i+pitch:i;j<size;j+=pitch) {
        auto w=d.ew[j];
        r[0]+=w.x+w.y;r[1]+=w.z;
    }
    block_sum(r);
    if constexpr(bath) {
        if(!threadIdx.x) {
            d.partial[blockIdx.x]=make_double4(r[0],r[1],r[8],0.);
            d.moment[blockIdx.x]={{r[2],r[3],r[4]},{r[5],r[6],r[7]}};
        }
    } else if(!threadIdx.x) d.partial[blockIdx.x]=make_double4(r[0],r[1],0.,0.);
}
template<bool bath> __global__ void pressure_finish(Data d,Control cfg,int step,int n) {
    if(d.state->stopped) return;
    constexpr int off=0;
    double r[bath?9:off+2]={};
    for(int i=threadIdx.x;i<n;i+=width) {
        auto v=d.partial[i];
        r[off]+=v.x;r[off+1]+=v.y;
        if constexpr(bath) {
            auto m=d.moment[i];
            #pragma unroll
            for(int j=0;j<3;++j) {r[2+j]+=m.group[j];r[5+j]+=m.diag[j];}
            r[8]+=v.z;
        }
    }
    block_sum(r);
    if(threadIdx.x!=0) return;
    auto& s=*d.state;
    if(step==replay_step) step=s.current_step;
    // Old and new diagonal terms are already included in the pressure partials.
    // Rescale collects the post-scale kinetic sample whenever the next step needs it.
    Vec k{}; // Both half steps are in the partials.
    double factor=pressure_unit/(s.box.x*s.box.y*s.box.z);
    // Semi-isotropic C-rescale consumes the mean lateral pressure.
    // No sampled pressure or Parrinello-Rahman step can enter this path.
    double lateral=0.5*(k.x+k.y+r[off])*factor;
    Vec p{lateral,lateral,(k.z+r[off+1])*factor};
    if(!isfinite(p.x+p.y+p.z)) fail(d,9);
    s.pressure=p;
    if(crescale_due(step,cfg.c)) stochastic_box(d,cfg,step,p);
    if constexpr(bath) {
        Vec scale=mul(s.inverse_mu,s.inverse_mu);
        Vec xy{r[2],r[3],r[4]},z{r[5],r[6],r[7]};
        s.kinetic.group=xy*scale.x+z*scale.z;
        s.kinetic.diag=mul({r[8],xy.x+xy.y+xy.z-r[8],z.x+z.y+z.z},scale);
        if(!isfinite(s.kinetic.diag.x+s.kinetic.diag.y+s.kinetic.diag.z))fail(d,9);
    }
    s.box=s.after;
}
__global__ void reduce_energy(Data d,int size) {
    if(d.state->stopped) return;
    double4 v=ix()<size?d.ew[ix()]:make_double4(0,0,0,0);
    double r[]={v.x,v.y,v.z,v.w};
    block_sum(r);
    if(!threadIdx.x) d.partial[blockIdx.x]=make_double4(r[0],r[1],r[2],r[3]);
}
__global__ void finish(Data d,Control cfg,int step,int energy_blocks,int sample) {
    if(d.state->stopped) return;
    double r[10]={};
    for(int i=threadIdx.x;i<(d.n+width-1)/width;i+=width) {
        Moment m=d.moment[i];
        for(int k=0;k<3;++k) {r[k]+=m.group[k];r[k+3]+=m.diag[k];}
    }
    for(int i=threadIdx.x;i<energy_blocks;i+=width) {
        auto v=d.partial[i];
        r[6]+=v.x;r[7]+=v.y;r[8]+=v.z;r[9]+=v.w;
    }
    block_sum(r);
    if(threadIdx.x!=0) return;
    auto& s=*d.state;
    if(step==replay_step) step=s.current_step;
    Moment now{{r[0],r[1],r[2]},{r[3],r[4],r[5]}};
    if(!isfinite(r[0]+r[1]+r[2]+r[9])) fail(d,9);
    if(energy_blocks) {
        Vec p=(s.kinetic.diag+now.diag+Vec{r[6],r[7],r[8]})*
              (pressure_unit/(s.box.x*s.box.y*s.box.z));
        if(!isfinite(p.x+p.y+p.z)) fail(d,9);
        if(cfg.c.ensemble==Ensemble::NPT && step%cfg.c.pc_period==0) s.pressure=p;
        // Negative log period denotes replayed, device-indexed output.
        if(sample<-1) sample=step/(-1-sample);
        if(sample>=0) {
            Vec both=now.group+s.kinetic.group;
            d.samples[sample]={r[9],0.5*(both.x+both.y+both.z),
                               div3(both,cfg.dof)*(1/kb),p,s.box,s.builds};
        }
        if(crescale_due(step,cfg.c)) stochastic_box(d,cfg,step,p);
    }
    s.kinetic=now;
    if(step>=0) s.box=s.after;
}
