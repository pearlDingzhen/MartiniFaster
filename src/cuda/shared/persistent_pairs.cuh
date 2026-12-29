#pragma once
// Included inside the persistent kernel namespace in resident.cu. Only the diagonal virial
// enters orthorhombic semi-isotropic pressure coupling.
constexpr int bin_cap=128, grid_cap=24, width=256;
// Bits 0..20 address a spatial slot for the lifetime of a Verlet list.
// Bits 21..30 cache its Martini type. Bigger tables use the position
// record instead. A negative entry is still an RF correction by atom ID.
constexpr unsigned id_bits=21,id_mask=(1u<<id_bits)-1;
constexpr unsigned type_limit=1u<<(31-id_bits);
static_assert(grid_cap*grid_cap*grid_cap*bin_cap<=1u<<id_bits && bin_cap<=255);
// The last counter carries a "rebuild next step" bit for ambiguous site images.
constexpr int uncertain=grid_cap*grid_cap*grid_cap;
constexpr unsigned warp=0xffffffffu;
struct Virtual {int i,id[4]; double w[4];};
struct Moment {Vec group,diag;};
struct Draw {Vec gaussian,chi;};
struct BoxState {
    Vec box,reference,velocity,pressure,lambda,drag,after,scale,ticks,inverse_mu;
    Moment kinetic;
    double budget2;
    int rebuild,builds,error;
    int current_step=-1;
    int3 dim;
};
struct Edge {int i,j; double length;};
struct Component {
    int n,colors,offset,id[64];
    unsigned route[32];
};
// A single immutable, naturally aligned record supplies the integration pass.
struct alignas(16) Param {
    double kick;        // dt/mass, zero for a virtual site
    unsigned key;       // type in the low 16 bits, signed charge above
    unsigned flags;     // bath index and constraint membership
    static constexpr unsigned bath_mask=3, constrained=4;
};
struct Data {
    int n,nb,na,nd,ns,nc,stride,max_colors,pitch;
    bool routed;
    double skin;
    BoxState* state;
    Vec *x,*v,*trial,*base;
    const Atom* atom;
    const Param* props;
    const Virtual* sites;
    const int* site_map;
    const Bond* bond;
    const Angle* angle;
    const Dihedral* dihedral;
    const double2* phase;
    const Component* component;
    const int* site_for_component;
    const Edge* edge;
    const int *offset,*adj,*excluded,*skip;
    const pair::Coeff* table;
    int majority;
    int* leading;
    const uint2* masks;
    uint4 *pos,*bin,*forecast;
    const unsigned char* prediction_steps;
    int *bin_count,*slot,*owner,*row,*count,*pairs;
    int wbegin,wend,wtype,gpitch;
    const pair::Coeff* water_table=nullptr;
    const unsigned char* water_class=nullptr;
    int water_classes=0;
    int *group_count,*group_index,*member,*shared_size;
    unsigned* shared_row;
    bool compact_solver() const {return routed;}
    float3 *terms;
    Vec* f;
    double4 *ew,*partial;
    Moment* moment;
    Draw* draws;
    double2* pressure_draws;
    Sample* samples;
};
__device__ inline void fail(Data d,int error) {atomicCAS(&d.state->error,0,error);}
__device__ inline Vec mul(Vec a,Vec b) {return {a.x*b.x,a.y*b.y,a.z*b.z};}
__device__ inline Vec div3(Vec a,Vec b) {return {a.x/b.x,a.y/b.y,a.z/b.z};}
__device__ inline float3 single(Vec a) {return make_float3(a.x,a.y,a.z);}
__device__ inline Vec predicted(Data d,int i) {
    const auto& s=*d.state;
    const auto& p=d.props[i];
    Vec v=d.v[i]*s.lambda[p.flags&Param::bath_mask]+d.f[i]*p.kick-mul(s.drag,d.v[i]);
    return d.x[i]+v*dt;
}
__device__ inline Vec wide(float3 a) {return {a.x,a.y,a.z};}
__device__ inline double4 energy(double u,Vec w) {return make_double4(w.x,w.y,w.z,u);}
__device__ inline int ix() {return blockIdx.x*blockDim.x+threadIdx.x;}
template<int lanes=32,class R> __device__ inline R sum(R x) {
    #pragma unroll
    for(int mask=lanes/2;mask>0;mask/=2) x+=__shfl_down_sync(warp,x,mask,lanes);
    return x;
}
__device__ inline void store_position(Data d,int i,Vec p,Vec q,bool dependent=false) {
    const auto& s=*d.state;
    unsigned key=d.props[i].key;
    if(!isfinite(q.x+q.y+q.z) || fmax(fabs(q.x),fmax(fabs(q.y),fabs(q.z)))>=0x1p52)
        fail(d,2);
    d.pos[i]=make_uint4(unsigned(__double2ll_rn(q.x)),unsigned(__double2ll_rn(q.y)),
                        unsigned(__double2ll_rn(q.z)),key);
    if(!s.builds) return;
    double moved=norm2(p-mul(d.base[i],s.scale));
    if(moved<s.budget2) return;
    if(dependent) {
        // A site's parent bounds must already have requested a rebuild.
        // The binning kernel cannot change this decision midway through.
        if(!s.rebuild && moved>s.budget2+1e-12) fail(d,11);
    } else atomicExch(&d.state->rebuild,1);
}
template<bool inline_site> __device__ inline void make_site(Data d,int t) {
    Virtual a=d.sites[t];
    Box box(d.state->box);
    Vec origin=d.x[a.id[0]], x=origin,v{};
    for(int k=0;k<4;++k) {
        Vec arm=box.image(d.x[a.id[k]]-origin);
        if constexpr(inline_site) {
            if(d.state->rebuild && k) {
                // For fixed image choices the site displacement is a convex
                // combination of its parents' displacements. On reuse, their
                // relative change in the reference box is < rc + skin.
                // Rebuild on the next step if that could change an image.
                double gap=fmin(0.5*box.length.x-fabs(arm.x),
                           fmin(0.5*box.length.y-fabs(arm.y),0.5*box.length.z-fabs(arm.z)));
                if(gap<=rc+d.skin+1e-5) atomicExch(d.bin_count+uncertain,1);
            }
        }
        x+=arm*a.w[k];
        v+=d.v[a.id[k]]*a.w[k];
    }
    d.x[a.i]=x;
    d.v[a.i]=v;
    store_position(d,a.i,x,div3(x,d.state->box)*pair::period,inline_site);
}
__global__ void sites(Data d) {
    int t=ix();
    if(t<d.ns) make_site<false>(d,t);
}
__device__ inline void prepare_list(Data d,Vec box) {
    auto& s=*d.state;
    double r=rc+d.skin+1e-5;
    s.dim=make_int3(min(grid_cap,int(box.x/r)),min(grid_cap,int(box.y/r)),
                    min(grid_cap,int(box.z/r)));
    // For short periodic axes visit all three distinct bins once. Only
    // the physical cutoff must fit into half the shortest box length.
    if(fmin(box.x,fmin(box.y,box.z))<=2*rc) fail(d,1);
    s.dim=make_int3(max(3,s.dim.x),max(3,s.dim.y),max(3,s.dim.z));
    Vec scale=div3(box,s.reference);
    s.scale=scale;
    double budget=fmin(scale.x,fmin(scale.y,scale.z))*(rc+d.skin)-rc-2e-6;
    s.budget2=0.25*budget*budget;
    s.rebuild=(s.builds==0 || budget<=0 || d.bin_count[uncertain]);
}
__global__ void initial_list(Data d) {prepare_list(d,d.state->box);}
__global__ void pack(Data d) {
    int i=ix();
    if(i>=d.n) return;
    auto& s=*d.state;
    Vec p=d.x[i];
    store_position(d,i,p,div3(p,s.box)*pair::period);
}
__device__ inline int3 cell(uint4 p,int3 dim) {
    return make_int3(__umulhi(p.x,unsigned(dim.x)),__umulhi(p.y,unsigned(dim.y)),
                     __umulhi(p.z,unsigned(dim.z)));
}
__device__ inline int bin_id(int x,int y,int z,int3 dim) {
    return (z*dim.y+y)*dim.x+x;
}
__device__ inline int wrap(int x,int n) {return x<0?x+n:(x>=n?x-n:x);}
__global__ void bin_atoms(Data d) {
    int i=ix();
    auto& s=*d.state;
    if(i>=d.n) return;
    if(i==0 && d.group_count && s.rebuild) *d.group_count=0;
    if(d.ns && d.site_map[i]>=0) make_site<true>(d,d.site_map[i]);
    if(!s.rebuild) {
        // The particle can cross cell boundaries between rebuilds. Refresh
        // the coordinates in its original slot, keeping all row links valid.
        int slot=d.slot[i];
        if(slot>=0) d.bin[slot]=d.pos[i];
        return;
    }
    // Build around a short extrapolation, but evaluate forces only at d.pos.
    // The clip covers the build step. store_position checks every subsequent
    // position against this same center after the box's affine deformation.
    Vec shift=d.v[i]*(d.prediction_steps[i]*dt);
    double cap=0.49*d.skin;
    if(norm2(shift)>cap*cap) shift=shift*(cap/sqrt(norm2(shift)));
    Vec target=d.x[i]+shift;
    d.base[i]=target;
    Vec q=div3(target,s.box)*pair::period;
    uint4 p=make_uint4(unsigned(__double2ll_rn(q.x)),unsigned(__double2ll_rn(q.y)),
                      unsigned(__double2ll_rn(q.z)),d.pos[i].w);
    int3 c=cell(p,s.dim);
    int b=bin_id(c.x,c.y,c.z,s.dim);
    int k=atomicAdd(d.bin_count+b,1);
    int slot=b*bin_cap+k;
    if(k<bin_cap) {
        d.bin[slot]=d.pos[i];
        d.forecast[slot]=p;
        d.owner[slot]=i;
        d.slot[i]=slot;
    } else {
        // An overflowing bead has no owner in a cell traversal. Leave an
        // empty row until the host observes the error at its next check.
        d.slot[i]=-1;
        d.count[i]=0;
        if(d.leading) d.leading[i]=0;
        fail(d,3);
    }
}
__device__ inline float3 displacement(uint4 a,uint4 b,float3 unit) {
    return make_float3(pair::delta(a.x,b.x,unit.x),pair::delta(a.y,b.y,unit.y),
                       pair::delta(a.z,b.z,unit.z));
}
__device__ inline float squared(float3 r) {return __fmaf_rn(r.z,r.z,__fmaf_rn(r.y,r.y,__fmul_rn(r.x,r.x)));}
// Low bits give the position inside a cell. The cell faces are in fractional
// coordinates, so the same bound applies across the periodic boundary.
__device__ inline float gap(unsigned x,int dim,int offset,float unit) {
    if(dim==3) return 0.f; // The other periodic image may be closer.
    float f=float(x*unsigned(dim))*0x1p-32f;
    return (offset<0?f:(offset>0?1.f-f:0.f))*(unit*(0x1p32f/float(dim)));
}
#include "persistent_water.cuh"
// Keep aligned pairs of adjacent entries together. The physical
// last slab contains explicit padding for the partial particle group.
__device__ inline int row_index(Data d,int i,int k) {
    constexpr int rows=16,chunk=8;
    return (i&-rows)*d.pitch+(i&(rows-1))*chunk+(k&-chunk)*rows+(k&(chunk-1));
}
template<bool solvent> __global__ void build_rows(Data d) {
    auto& s=*d.state;
    if(!s.rebuild) return;
    if(ix()==0) {
        ++s.builds;
        s.reference=s.box;
        s.scale={1,1,1};
        double budget=d.skin-2e-6;
        s.budget2=0.25*budget*budget;
    }
    int lane=threadIdx.x&31;
    float3 unit=single(s.box*(1/pair::period));
    int3 dim=s.dim;
    float radius=rc+d.skin+1e-5;
    auto make_row=[&](int i) {
        int self=d.slot[i];
        uint4 p=self>=0?d.forecast[self]:d.pos[i];
        int3 c=cell(p,dim);
        int count=0,other=0,lo=d.excluded[i],hi=d.excluded[i+1];
        uint2 excludes=d.masks[i];
        // A neutral center with no exclusions (typically W) only needs
        // to reject its own spatial slot. Its neighbors can be any type.
        bool fluid=!solvent && lo==hi && (p.w>>16)==0;
        int x=lane%3-1,y=(lane/3)%3-1,z=lane/9-1;
        int b=bin_id(wrap(c.x+x,dim.x),wrap(c.y+y,dim.y),wrap(c.z+z,dim.z),dim);
        float3 g=make_float3(gap(p.x,dim.x,x,unit.x),gap(p.y,dim.y,y,unit.y),
                             gap(p.z,dim.z,z,unit.z));
        int size=min(bin_cap,d.bin_count[b]);
        unsigned cells=__ballot_sync(warp,lane<27 && size &&
                                      squared(g)<(radius+1e-4f)*(radius+1e-4f));
        while(cells) {
            int desc=__shfl_sync(warp,b*256+size,__ffs(cells)-1);
            cells&=cells-1;
            int n=desc&255;
            for(int k=0;k<n;k+=32) {
                int slot=(desc>>8)*bin_cap+k+lane;
                uint4 q=k+lane<n?d.forecast[slot]:p;
                bool take;
                if(fluid) {
                    take=k+lane<n && slot!=self && squared(displacement(p,q,unit))<radius*radius;
                } else {
                    int j=k+lane<n?d.owner[slot]:i;
                    unsigned bit=unsigned(j)-unsigned(i)+16u;
                    bool local=bit<32 && ((excludes.x>>(bit&31))&1u);
                    take=k+lane<n && !local && squared(displacement(p,q,unit))<radius*radius;
                    if(take && ((excludes.y>>(unsigned(j)&31))&1u))
                        for(int l=lo;l<hi;++l) if(d.skip[l]==j) {take=false;break;}
                }
                if constexpr(solvent) {
                    bool leading=int(q.w)==d.majority;
                    unsigned left=__ballot_sync(warp,take && leading);
                    unsigned right=__ballot_sync(warp,take && !leading);
                    unsigned lower=(1u<<lane)-1;
                    int offset=leading?count+__popc(left&lower):d.pitch-1-other-__popc(right&lower);
                    count+=__popc(left);
                    other+=__popc(right);
                    if(take && count+other<=d.pitch)
                        d.row[row_index(d,i,offset)]=int(((q.w&(type_limit-1))<<id_bits)|slot);
                } else {
                    unsigned mask=__ballot_sync(warp,take);
                    int offset=count+__popc(mask&((1u<<lane)-1));
                    if(take && offset<d.pitch)
                        d.row[row_index(d,i,offset)]=int(((q.w&(type_limit-1))<<id_bits)|slot);
                    count+=__popc(mask);
                }
            }
        }
        if(lane==0) {
            // RF exclusions survive even outside the direct-space cutoff.
            if((p.w>>16)!=0) for(int k=lo;k<hi;++k) {
                int j=d.skip[k];
                if((d.pos[j].w>>16)!=0) {
                    if constexpr(solvent) {
                        if(count+other<d.pitch) d.row[row_index(d,i,d.pitch-1-other)]=~j;
                        ++other;
                    } else {
                        if(count<d.pitch) d.row[row_index(d,i,count)]=~j;
                        ++count;
                    }
                }
            }
            if constexpr(solvent) {
                d.leading[i]=count+other<=d.pitch?count:0;
                count+=other;
            }
            if(count>d.pitch) {fail(d,4);count=0;}
            // A final vector load may straddle the valid end of the row.
            if(!solvent && count<d.pitch && (count&1) && (p.w>>16)==0)
                d.row[row_index(d,i,count)]=max(0,d.slot[i]);
            d.count[i]=count;
        }
    };
    if constexpr(solvent) {
        // Warps in each block reuse the same neighborhood of water cells.
        // Row ownership, exclusions and output ordering still use atom IDs.
        for(int bin=blockIdx.x;bin<dim.x*dim.y*dim.z;bin+=gridDim.x) {
            int n=min(bin_cap,d.bin_count[bin]);
            for(int k=threadIdx.x/32;k<n;k+=blockDim.x/32)
                make_row(d.owner[bin*bin_cap+k]);
        }
    } else {
        int n=d.n-(d.wend-d.wbegin);
        int groups=d.group_count?*d.group_count:0;
        for(int t=ix()/32;t<n+groups;t+=gridDim.x*blockDim.x/32) {
            if(t<n) make_row(t<d.wbegin?t:t+d.wend-d.wbegin);
            else make_union(d,t-n,dim,unit,radius);
        }
    }
}

// Zero inverse distance squared for padding and rejected pairs. The force
// polynomial then vanishes, while shifted energy still needs its mask.
__device__ inline float lj_inverse(bool take,float r2) {
    float x;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"(r2));
    return take?x:0.f;
}
// One subwarp owns i and writes its force once. No global force atomics.
template<int lanes,bool full,bool solvent,bool grouped=true>
__global__ void nonbonded(Data d,int start=0) {
    if(!start && ix()==0) {
        // Advance once per force evaluation, including the immediate steps
        // between graph replays. The second range must never advance it.
        ++d.state->current_step;
        d.state->rebuild=(d.skin<=2e-6 || d.bin_count[uncertain]);
    }
    if constexpr(grouped) if(d.wbegin<d.wend) {
        int first=regular_blocks(d.n-start-(d.wend-d.wbegin),lanes);
        if(int(blockIdx.x)>=first) {
            water_union<full>(d,ix()-first*nb_block,(gridDim.x-first)*nb_block);
            return;
        }
    }
    int i=start+ix()/lanes,lane=threadIdx.x&(lanes-1);
    if constexpr(grouped) if(i>=d.wbegin) i+=d.wend-d.wbegin;
    Vec box=d.state->box;
    float3 unit=single(box*(1/pair::period));
    int n=i<d.n?d.count[i]:0;
    uint4 p=d.pos[i<d.n?i:0];
    float qi=float(int(p.w)>>16);
    float fx=0,fy=0,fz=0,wx=0,wy=0,wz=0,u=0;
    int count=0;
    if constexpr(solvent) {
        // Opposite ends of the same row hold the majority neutral type
        // (one exact coefficient pair) and all other neighbors, including RF.
        int water=i<d.n?d.leading[i]:0;
        const auto* coeff=d.table+(p.w&65535)*d.stride;
        if(__any_sync(warp,water>0)) {
            auto a=coeff[d.majority];
            constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
            for(int k=lane;k<water;k+=lanes) {
                int id=d.row[row_index(d,i,k)];
                auto q=d.bin[id&id_mask];
                float3 r=displacement(p,q,unit);
                float r2=squared(r);
                bool take=r2<float(rc*rc);
                float t=lj_inverse(take,r2),h=t*t*t;
                float scale=6*t*h*(2*a.c12*h-a.c6);
                float x=scale*r.x,y=scale*r.y,z=scale*r.z;
                fx+=x;fy+=y;fz+=z;
                if constexpr(full) {
                    wx+=x*r.x; wy+=y*r.y; wz+=z*r.z;
                    u+=take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f;
                    count+=take;
                }
            }
        }
        for(int k=lane;k<n-water;k+=lanes) {
            int id=d.row[row_index(d,i,d.pitch-1-k)];
            auto q=id<0?d.pos[~id]:d.bin[id&id_mask];
            float3 r=displacement(p,q,unit);
            float r2=squared(r);
            if(id>=0 && r2>=float(rc*rc)) continue;
            auto a=coeff[q.w&65535];
            auto v=pair::terms<false>(r2,qi,float(int(q.w)>>16),a.c6,a.c12,id<0);
            float x=v.scale*r.x,y=v.scale*r.y,z=v.scale*r.z;
            fx+=x;fy+=y;fz+=z;
            if constexpr(full) {
                wx+=x*r.x;wy+=y*r.y;wz+=z*r.z;
                u+=v.lj+v.rf;
                count+=id>=0;
            }
        }
    } else if(d.stride<=type_limit && __all_sync(warp,qi==0)) {
        // Neutral owners have no negative entries. Load two positions per lane.
        constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
        const auto* coeff=d.table+(p.w&65535)*d.stride;
        for(int k=lane*2;k<n;k+=lanes*2) {
            uint2 codes=*reinterpret_cast<const uint2*>(d.row+row_index(d,i,k));
            unsigned code[]={codes.x,codes.y};
            uint4 pos[2];
            #pragma unroll
            for(int j=0;j<2;++j) pos[j]=d.bin[code[j]&id_mask];
            #pragma unroll
            for(int j=0;j<2;++j) {
                float3 r=displacement(p,pos[j],unit);
                float r2=squared(r);
                auto a=coeff[code[j]>>id_bits];
                bool take=r2<float(rc*rc) && k+j<n;
                float t=lj_inverse(take,r2),h=t*t*t;
                float scale=6*t*h*(2*a.c12*h-a.c6);
                float x=scale*r.x,y=scale*r.y,z=scale*r.z;
                fx+=x; fy+=y; fz+=z;
                if constexpr(full) {
                    wx+=x*r.x; wy+=y*r.y; wz+=z*r.z;
                    u+=take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f;
                    count+=take;
                }
            }
        }
    } else for(int k=lane;k<n;k+=lanes) {
        int id=d.row[row_index(d,i,k)];
        auto q=id<0?d.pos[~id]:d.bin[unsigned(id)&id_mask];
        float3 r=displacement(p,q,unit);
        float r2=squared(r);
        // Masked LJ is also valid for the mixed charged/neutral warp.
        // Negative IDs contribute the RF exclusion even beyond the cutoff.
        bool take=id>=0 && r2<float(rc*rc);
        auto a=d.table[(p.w&65535)*d.stride+(q.w&65535)];
        float t=lj_inverse(take,r2),h=t*t*t;
        float scale=6*t*h*(2*a.c12*h-a.c6);
        float qq=float(coulomb)*qi*float(int(q.w)>>16);
        float e=0;
        if(qq!=0.f && (take || id<0)) {
            float inv=take?rsqrtf(r2):0.f;
            scale+=qq*(inv*t-2*float(krf));
            if constexpr(full) e=qq*(float(krf)*r2-float(crf)+inv);
        }
        float x=scale*r.x,y=scale*r.y,z=scale*r.z;
        fx+=x;fy+=y;fz+=z;
        if constexpr(full) {
            constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
            wx+=x*r.x;wy+=y*r.y;wz+=z*r.z;
            u+=e+(take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f);
            count+=take;
        }
    }
    fx=sum<lanes>(fx); fy=sum<lanes>(fy); fz=sum<lanes>(fz);
    // Reuse the same subwarp for the incident bonded terms. In solvent
    // regions there is no work and the whole warp skips this reduction.
    Vec f{fx,fy,fz};
    int begin=i<d.n?d.offset[i]:0, end=i<d.n?d.offset[i+1]:0;
    if(__any_sync(warp,begin!=end)) {
        Vec bonded{};
        for(int k=begin+lane;k<end;k+=lanes) bonded+=wide(d.terms[d.adj[k]]);
        f+=Vec{sum<lanes>(bonded.x),sum<lanes>(bonded.y),sum<lanes>(bonded.z)};
    }
    if(lane==0 && i<d.n) d.f[i]=f;
    if constexpr(full) {
        u=sum<lanes>(u); wx=sum<lanes>(wx); wy=sum<lanes>(wy); wz=sum<lanes>(wz);
        count=sum<lanes>(count);
        if(lane==0 && i<d.n) {
            d.ew[i]=make_double4(0.5*wx,0.5*wy,0.5*wz,0.5*(u-coulomb*crf*qi*qi));
            d.pairs[i]=count;
        }
    }
}

// Audit only. Sort the two directions together, with the orientation
// encoded in the least significant bit. Excluded RF corrections are separate.
__global__ void contacts(Data d,const int* offset,uint64_t* keys) {
    int i=ix()/32,lane=threadIdx.x&31;
    if(i>=d.n) return;
    auto a=d.pos[i];
    auto unit=single(d.state->box*(1/pair::period));
    int out=offset[i],end=offset[i+1];
    bool wowner=i>=d.wbegin && i<d.wend;
    int member=wowner?d.group_index[i-d.wbegin]:0;
    int count=wowner?d.shared_size[member/share]:d.count[i];
    for(int k=0;k<count;k+=32) {
        int w=d.leading?d.leading[i]:count;
        int x=k+lane;
        int j=-1;
        if(wowner) {
            unsigned code=x<count?d.shared_row[(member/share)*d.gpitch+x]:0;
            if(code&(1u<<(id_bits+member%share))) j=int(code&id_mask);
        } else if(x<count) j=d.row[row_index(d,i,(x<w?x:d.pitch-1-(x-w)))];
        if(j>=0) j=d.owner[j&id_mask];
        bool active=j>=0 && squared(displacement(a,d.pos[j],unit))<float(rc*rc);
        unsigned mask=__ballot_sync(warp,active);
        int at=out+__popc(mask&((1u<<lane)-1));
        if(active && at<end) {
            uint64_t key=(uint64_t(min(i,j))<<32)|unsigned(max(i,j));
            keys[at]=2*key+(i>j);
        }
        out+=__popc(mask);
    }
    if(!lane && out!=end) fail(d,10);
}
