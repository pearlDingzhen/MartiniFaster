#pragma once
// Included inside mf::gpu::detail in resident.cu. Only the diagonal virial
// enters orthorhombic semi-isotropic pressure coupling.
constexpr int bin_cap=128, grid_cap=24, width=256;
// Bits 0..20 address a spatial slot for the lifetime of a Verlet list.
// Bits 21..30 cache its Martini type. Bigger tables use the position
// record instead. Bit 31 marks RF corrections. Only two-ended rows use negative atom IDs.
constexpr unsigned id_bits=21,id_mask=(1u<<id_bits)-1;
constexpr unsigned type_limit=1u<<(31-id_bits);
static_assert(grid_cap*grid_cap*grid_cap*bin_cap<=1u<<id_bits && bin_cap<=255);
// The last counter carries a "rebuild next step" bit for ambiguous site images.
constexpr int uncertain=grid_cap*grid_cap*grid_cap;
constexpr unsigned warp=0xffffffffu;
struct Virtual {int i,id[4]; double w[4];};
struct Moment {Vec group,diag;};
struct Draw {Vec gaussian,chi;};
#define MF_CAPACITY 1024
struct BoxState {
    int stopped=0;
    int nfar;
    int nfull=0;
    Vec box,reference,velocity,pressure,lambda,drag,after,scale,ticks,inverse_mu;
    Moment kinetic;
    double budget2;
    int rebuild,builds,error;
    int current_step=-1;
    int3 dim;
};
struct Edge {int i,j; double length;};
struct alignas(16) Guide {
    double x,y,target; unsigned a,b;
};
static_assert(sizeof(Guide)==32);
struct Component {
    int n,colors,offset,id[64],front_size;
    unsigned route[32];
};
// A single immutable, naturally aligned record supplies the integration pass.
struct alignas(16) Param {
    double kick;        // dt/mass, zero for a virtual site
    unsigned key;       // type in the low 16 bits, signed charge above
    unsigned flags;     // bath index and constraint membership
    static constexpr unsigned bath_mask=3, constrained=4;
};

// The host and XTC boundary still see contiguous Vec elements. For Width=0 the
// three planes span the whole system. Other widths group nearby particles.
template<int Width> struct Plane {
    double* ptr;
    int stride;
    struct Ref {
        double &x, &y, &z;
        __device__ operator Vec() const { return {x,y,z}; }
        __device__ Vec operator+(Vec b) const {return Vec(*this)+b;}
        __device__ Vec operator-(Vec b) const {return Vec(*this)-b;}
        __device__ Vec operator*(double a) const {return Vec(*this)*a;}
        __device__ void operator=(Vec v) const { x=v.x; y=v.y; z=v.z; }
        __device__ void operator+=(Vec v) const {*this=Vec(*this)+v;}
        __device__ void operator-=(Vec v) const {*this=Vec(*this)-v;}
        __device__ double operator[](int k) const {return k==0?x:(k==1?y:z);}
    };
    __host__ __device__ int address(int i) const {
        if constexpr(Width) return i+2*(i&-Width);
        else return i;
    }
    __device__ Ref operator[](int i) const {
        int k=address(i);
        constexpr int w=Width;
        int d=w?w:stride;
        return {ptr[k],ptr[k+d],ptr[k+d*2]};
    }
};

struct Data {
    int side_n=0;
    const int* side_id=nullptr;
    bool stage_ready=false;
    float4* pending=nullptr;
    const uint4* place=nullptr;
    const int* depth=nullptr;
    const unsigned* atlas=nullptr;
    int planes=0,term_base=0,head_n=0;
    bool woven=false;
    const uint4* assign=nullptr;
    int assign_count=0,wide_count=0,deep_count=0;
    uint4* foam_stage;
    uint2* foam_meta;
    int tc_fast=0,tc_groups=0,tc_span=0;
    double tc_var=0,tc_decay=0;
    bool refresh=true;
    int n,nb,na,nd,ns,nc,stride,max_colors,pitch;
    bool routed;
    double skin;
    BoxState* state;
    Plane<0> x; Plane<0> v; Vec *trial; Plane<0> base;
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
    // One per solved vertex, in warp iteration order. The last two words
    // are the bitwise value of the FP64 derivative for this site's parent.
    const uint4* vertex_recipe=nullptr;
    const Edge* edge;
    const Guide* weights;
    const int *offset,*adj,*excluded,*skip;
    const pair::Coeff* table;
    const float2* matrix;
    int matrix_step;
    int majority;
    int* leading;
    const uint2* masks;
    uint4 *pos,*bin,*forecast;
    const unsigned* prediction_steps;
    int *prior; uint4 *far;
    int *bin_count,*slot,*owner,*row,*count,*pairs;
    int wbegin,wend,wtype,gpitch;
    const pair::Coeff* water_table=nullptr;
    const unsigned char* water_class=nullptr;
    int water_classes=0;
    int *surf_ids,*group_count,*group_index,*member,*shared_size;
    unsigned* shared_row;
    bool compact_solver() const {return routed;}
    float4 *terms;
    const uint4* reef;
    int reef_tail,reef_span;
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
__device__ inline void position_ready(Data d,int i,Vec p,bool dependent,bool future,uint4 packed) {
    const auto& s=*d.state;
    if(!s.builds) return;
    if(!dependent) {
        int previous=d.slot[i];
        if(previous>=0) d.bin[previous]=packed;
    }
    double moved=norm2(p-mul(d.base[i],s.scale));
    if(moved<s.budget2) return;
    if(dependent && !(future && d.pending)) {
        // The current force evaluation has not committed any forces.
        if(future) atomicExch(&d.state->rebuild,1);
        else if(!d.refresh)atomicExch(&d.state->stopped,1);
    } else {
        // When only one real atom exceeds the full budget it is
        // necessarily a mover. Its scan uses its CURRENT center and
        // every possible partner is within a full budget of its old
        // center. A second full-budget outlier requests a rebuild.
        if(!(moved<4*s.budget2) && atomicAdd(&d.state->nfull,1)>0)
            atomicExch(&d.state->rebuild,1);
        else {
            int k=atomicAdd(&d.state->nfar,1);
            if(k<MF_CAPACITY) {
                auto a=packed;
                a.w=unsigned(d.slot[i]);
                d.far[k]=a;
            }
            else atomicExch(&d.state->rebuild,1);
        }
    }
}
__device__ inline void store_position(Data d,int i,Vec p,Vec q,bool dependent=false,bool future=false) {
    unsigned key=d.props[i].key;
    if(!isfinite(q.x+q.y+q.z) || fmax(fabs(q.x),fmax(fabs(q.y),fabs(q.z)))>=0x1p52)
        fail(d,2);
    d.pos[i]=make_uint4(unsigned(__double2ll_rn(q.x)),unsigned(__double2ll_rn(q.y)),
                        unsigned(__double2ll_rn(q.z)),key);
    position_ready(d,i,p,dependent,future,d.pos[i]);
}
template<bool inline_site> __device__ inline void make_site(Data d,int t) {
    Virtual a=d.sites[t];
    Box box(d.state->box);
    Vec origin=d.x[a.id[0]], x=origin,v{};
    for(int k=0;k<4;++k) {
        Vec arm=d.x[a.id[k]]-origin;
        if(fabs(arm.x)>=.5*box.length.x || fabs(arm.y)>=.5*box.length.y ||
           fabs(arm.z)>=.5*box.length.z) arm=box.image(arm);
        x+=arm*a.w[k];
        if constexpr(!inline_site) v+=d.v[a.id[k]]*a.w[k];
    }
    d.x[a.i]=x;
    if constexpr(!inline_site) d.v[a.i]=v;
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
__device__ __forceinline__ int foam_tee(uint4 p,int3 dim) {
    // Integer y below ceil(2^32/3) lies in the full-z third.
    return p.y*unsigned(dim.y)<0x55555556u ? 0 :
           1+int((p.z*unsigned(dim.z))>>31);
}
__global__ void bin_atoms(Data d) {
    if(d.state->stopped) return;
    int i=ix();
    auto& s=*d.state;
    if(i>=d.n) return;
    if(i==0 && d.group_count && s.rebuild) *d.group_count=0;
    if(!s.rebuild) return;
    if(!i) {
        float3 unit=single(s.box*(1/pair::period));
        int3 dim=s.dim;
        d.prior[uncertain+4]=__float_as_int(float(dim.x)/(unit.x*0x1p32f));
        d.prior[uncertain+5]=__float_as_int(unit.y*(0x1p32f/dim.y));
        d.prior[uncertain+6]=__float_as_int(unit.z*(0x1p32f/dim.z));
        d.prior[uncertain+8]=__float_as_int(unit.x);
        d.prior[uncertain+9]=__float_as_int(unit.y);
        d.prior[uncertain+10]=__float_as_int(unit.z);
        d.prior[uncertain+7]=__float_as_int(float(rc+d.skin+1e-5));
    }
    // Build around a short extrapolation, but evaluate forces only at d.pos.
    // The clip covers the build step. store_position checks every subsequent
    // position against this same center after the box's affine deformation.
    // d.f holds the preceding step's completed force until nonbonded
    // starts. The concurrent bonded kernel owns d.terms, not d.f.
    unsigned code=d.prediction_steps[i];
    Vec shift{};
    if(code) {
        shift=d.v[i]*((code&15u)*(.5*dt));
        if(s.builds) {
            Vec a=d.f[i]*(d.props[i].kick*dt);
            float3 f=single(a);
            float inv2=float(code>>10);
            float factor=float((code>>4)&63u)*rsqrtf(__fmaf_rn(f.x*f.x+f.y*f.y+f.z*f.z,inv2,1.f));
            shift+=a*double(factor);
        }
    }
    if(!isfinite(shift.x+shift.y+shift.z)) {fail(d,2); shift={};}
    double cap=0.49*d.skin;
    if(norm2(shift)>cap*cap) shift=shift*(cap/sqrt(norm2(shift)));
    Vec target=d.x[i]+shift;
    d.base[i]=target;
    Vec q=div3(target,s.box)*pair::period;
    uint4 p=make_uint4(unsigned(__double2ll_rn(q.x)),unsigned(__double2ll_rn(q.y)),
                      unsigned(__double2ll_rn(q.z)),d.pos[i].w);
    int3 c=cell(p,s.dim);
    int b=bin_id(c.x,c.y,c.z,s.dim);
    // Count modulo 64 in the two high fields. The 20-bit total
    // stays valid for all supported systems, including overfull bins.
    int strip=foam_tee(p,s.dim);
    unsigned lo=strip==0?(1u<<20):strip==1?(1u<<26):0u;
    int k=int(atomicAdd(reinterpret_cast<unsigned*>(d.bin_count+b),lo+1u)&0xfffffu);
    int slot=b*bin_cap+k;
    if(k<bin_cap) {
        static_assert(id_bits==21 && type_limit==1024);
        bool tagged=d.leading && int(p.w)==d.majority;
        if(d.group_count) tagged=int(p.w)==d.wtype;
        // [virtual:1 | cached type:10 | W or leading:1 | owner:20]
        p.w=unsigned(i)|(unsigned(tagged)<<20)|((p.w&1023u)<<21)|
            (d.props[i].kick==0?0x80000000u:0u);
        d.foam_stage[slot]=p;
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
// Search only for pairs which could enter the cutoff outside both lists.
// Compare in the old fractional grid, even if pressure coupling changed dim.
// Read only real d.pos and parent d.x. Virtual d.pos may be in flight.
__device__ __forceinline__ void certify_at(Data d,int work_id) {
    auto& s=*d.state;
    constexpr int workers=64*128;
    if(d.refresh) for(int tid=work_id;tid<=uncertain;tid+=workers) d.bin_count[tid]=0;
    if(!work_id) {
        if(d.refresh)s.rebuild=1;
        else if(s.rebuild)atomicExch(&s.stopped,1);
    }
    int movers=s.nfar;
    int worker=work_id,total=workers;
    // Reserve whole warps so the voting mask remains valid.
    int nsites=d.pending && !d.refresh?0:min((d.ns+31)&~31,workers/4);
    if(worker<nsites) {
        for(int t=worker;t<d.ns;t+=nsites) {
            int i=d.sites[t].i;
            make_site<true>(d,t);
            if(s.builds) {
                int slot=d.slot[i];
                if(slot>=0) d.bin[slot]=d.pos[i];
            }
        }
        return;
    }
    worker-=nsites; total-=nsites;
    if(d.refresh || !s.builds || !movers || movers>MF_CAPACITY) return;
    int lane=threadIdx.x&31;
    int3 dim={d.prior[uncertain],d.prior[uncertain+1],d.prior[uncertain+2]};
    float3 old_unit=single(s.reference*(1/pair::period));
    float3 unit=single(s.box*(1/pair::period));
    const float radius=float(rc+d.skin);
    const float cutoff=float(rc+5e-7);
    // The proof of the 27-cell stencil uses the mover's *current* position,
    // and a full budget for displacements of potential partners.
    for(int task=worker/32;task<movers*27;task+=total/32) {
        uint4 p=d.far[task/27];
        int self=int(p.w);
        int3 c=cell(p,dim);
        int xyz=task%27;
        int x=xyz%3-1,y=(xyz/3)%3-1,z=xyz/9-1;
        int b=bin_id(wrap(c.x+x,dim.x),wrap(c.y+y,dim.y),wrap(c.z+z,dim.z),dim);
        int size=d.prior[b];
        if(self<0) {if(!lane) atomicExch(&s.stopped,1); continue;}
        uint4 old=d.forecast[self];
        bool suspect=false;
        for(int k=lane;k<size;k+=32) {
            int slot=b*bin_cap+k;
            uint4 ref=d.foam_stage[slot]; ref.w&=0x800fffffu;
            // Early acceptance requires a strictly smaller radius than
            // both of the list builders use. Exclusions can only cause
            // a conservative rebuild here.
            if(squared(displacement(old,ref,old_unit))<radius*radius) continue;
            if(squared(displacement(p,ref,old_unit))>float((rc+d.skin+1e-5)*(rc+d.skin+1e-5))) continue;
            int j=int(ref.w);
            if(j<0 && d.pending && !d.refresh) {
                // nsites==0 here. The preceding next_sites wrote this packed
                // value and was joined before the step boundary.
                int site=j&0xfffff;
                suspect|=squared(displacement(p,d.pos[site],unit))<cutoff*cutoff;
            } else if(j<0) {
                // Site warps independently require a half-budget bound
                // before the next launch. Never read a live virtual slot here.
                float bound=cutoff+sqrtf(float(s.budget2));
                suspect|=squared(displacement(p,ref,unit))<bound*bound;
            } else {
                suspect|=squared(displacement(p,d.pos[j],unit))<cutoff*cutoff;
            }
        }
        if(__any_sync(warp,suspect)) {
            if(!lane) atomicExch(&s.stopped,1);
            return;
        }
    }
}
__global__ void certify(Data d) {certify_at(d,ix());}

// The only inputs consumed are strictly positive squared distances.
__device__ __forceinline__ float pair_reciprocal(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// Low bits give the position inside a cell. The cell faces are in fractional
// coordinates, so the same bound applies across the periodic boundary.
__device__ inline float gap(unsigned x,int dim,int offset,float unit) {
    if(dim==3) return 0.f; // The other periodic image may be closer.
    float f=float(x*unsigned(dim))*0x1p-32f;
    return (offset<0?f:(offset>0?1.f-f:0.f))*(unit*(0x1p32f/float(dim)));
}
#include "shared/overlap_water.cuh"
// Keep aligned pairs of adjacent entries together. The physical
// last slab contains explicit padding for the partial particle group.
__device__ inline int row_index(Data d,int i,int k) {
    constexpr int rows=16,chunk=8;
    return (i&-rows)*d.pitch+(i&(rows-1))*chunk+(k&-chunk)*rows+(k&(chunk-1));
}
template<bool solvent> __global__ __launch_bounds__(256,4) void build_rows(Data d) {
    if(d.state->stopped) return;
    auto& s=*d.state;
    if(!s.rebuild) return;
    if(ix()==0) {
        ++s.builds;
        d.prior[uncertain]=s.dim.x; d.prior[uncertain+1]=s.dim.y; d.prior[uncertain+2]=s.dim.z;
        s.reference=s.box;
        s.scale={1,1,1};
        double budget=d.skin-2e-6;
        s.budget2=0.25*budget*budget;
    }
    // group_water published the compact ranges before this launch.
    int lane=threadIdx.x&31;
    float3 unit=make_float3(__int_as_float(d.prior[uncertain+8]),__int_as_float(d.prior[uncertain+9]),
                            __int_as_float(d.prior[uncertain+10]));
    int3 dim=s.dim;
    float radius=__int_as_float(d.prior[uncertain+7]);
    auto make_row=[&](int i) {
        int self=d.slot[i];
        uint4 p=self>=0?d.forecast[self]:d.pos[i];
        int3 c=cell(p,dim);
        int count=0,other=0,lo=d.excluded[i],hi=d.excluded[i+1];
        const unsigned owner_bits=(!solvent && d.matrix_step==0)?
            (d.props[i].key&31u)<<26:0u;
        uint2 excludes=d.masks[i];
        unsigned code=excludes.y;
        uint2 slab=make_uint2(0,0);
        if(code>=0x80000000u && code!=~0u)slab=d.masks[code&0x7fffffffu];
        uint3 low={p.x,p.y,p.z};
        FoamLine line=foam_line(d,c,dim,unit,radius,low,low,lane);
        unsigned cells=__ballot_sync(warp,line.count>0);
        {
            __shared__ int2 foam_row[width/32][27];
            int2* table=foam_row[threadIdx.x/32];
            int scan=line.count;
            #pragma unroll
            for(int stride=1;stride<=16;stride*=2) {
                int other=__shfl_up_sync(warp,scan,stride);
                if(lane>=stride) scan+=other;
            }
            int n=__shfl_sync(warp,scan,26);
            int begin=scan-line.count;
            int here=__popc(cells&((1u<<lane)-1));
            __syncwarp();
            if(line.count) {
                int jump=line.offset+line.split;
                int after=begin+line.split;
                table[here]=make_int2(line.origin+line.offset-begin,(after<<12)|jump);
            }
            __syncwarp();
            if(code<0x80000000u) {
                int prior=-1;
                for(int k=0;k<n;k+=32) {
                    unsigned marker=line.count && (begin&~31)==k?1u<<(begin&31):0u;
                    unsigned mask_start=__reduce_or_sync(warp,marker);
                    int which=prior+__popc(mask_start&((2u<<lane)-1));
                    prior+=__popc(mask_start);
                    int2 mapping=table[which];
                    int slot=k+lane+mapping.x-((k+lane>=(mapping.y>>12))?(mapping.y&4095):0);
                    uint4 q=k+lane<n?d.forecast[slot]:p;
                    int j=int(q.w&0xfffffu);
                    unsigned bit=unsigned(j)-unsigned(i)+16u;
                    bool local=(bit<32u)&((((excludes.x>>(bit&31u))&1u)!=0));
                    bool take=(k+lane<n)&(!local)&(squared(displacement(p,q,unit))<radius*radius);
                    take&=unsigned(j)!=code;
                    if constexpr(solvent) {
                        bool leading=(q.w&0x100000u)!=0;
                        unsigned left=__ballot_sync(warp,take && leading);
                        unsigned right=__ballot_sync(warp,take && !leading);
                        unsigned lower=(1u<<lane)-1;
                        int offset=leading?count+__popc(left&lower):d.pitch-1-other-__popc(right&lower);
                        count+=__popc(left);
                        other+=__popc(right);
                        if(take && count+other<=d.pitch)
                            d.row[row_index(d,i,offset)]=int(owner_bits|(q.w&0x7fe00000u)|slot);
                    } else {
                        unsigned mask=__ballot_sync(warp,take);
                        int offset=count+__popc(mask&((1u<<lane)-1));
                        if(take && offset<d.pitch)
                            d.row[row_index(d,i,offset)]=int(owner_bits|(q.w&0x7fe00000u)|slot);
                        count+=__popc(mask);
                    }
                }
            } else if(code!=~0u && slab.y<=32) {
                uint2 resident=make_uint2(0,0);
                if(unsigned(lane)<slab.y)resident=d.masks[(code&0x7fffffffu)+1u+unsigned(lane)];
                int prior=-1;
                for(int k=0;k<n;k+=32) {
                    unsigned marker=line.count && (begin&~31)==k?1u<<(begin&31):0u;
                    unsigned mask_start=__reduce_or_sync(warp,marker);
                    int which=prior+__popc(mask_start&((2u<<lane)-1));
                    prior+=__popc(mask_start);
                    int2 mapping=table[which];
                    int slot=k+lane+mapping.x-((k+lane>=(mapping.y>>12))?(mapping.y&4095):0);
                    uint4 q=k+lane<n?d.forecast[slot]:p;
                    int j=int(q.w&0xfffffu);
                    unsigned bit=unsigned(j)-unsigned(i)+16u;
                    bool local=(bit<32u)&((((excludes.x>>(bit&31u))&1u)!=0));
                    bool take=(k+lane<n)&(!local)&(squared(displacement(p,q,unit))<radius*radius);
                    take&=unsigned(j)!=code;
                    unsigned idx=(unsigned(j)>>6)-slab.x;
                    unsigned low=__shfl_sync(warp,resident.x,idx&31u);
                    unsigned high=__shfl_sync(warp,resident.y,idx&31u);
                    unsigned stripe=j&32?high:low;
                    take&=!((idx<slab.y)&(((stripe>>(j&31))&1u)!=0));
                    if constexpr(solvent) {
                        bool leading=(q.w&0x100000u)!=0;
                        unsigned left=__ballot_sync(warp,take && leading);
                        unsigned right=__ballot_sync(warp,take && !leading);
                        unsigned lower=(1u<<lane)-1;
                        int offset=leading?count+__popc(left&lower):d.pitch-1-other-__popc(right&lower);
                        count+=__popc(left);
                        other+=__popc(right);
                        if(take && count+other<=d.pitch)
                            d.row[row_index(d,i,offset)]=int(owner_bits|(q.w&0x7fe00000u)|slot);
                    } else {
                        unsigned mask=__ballot_sync(warp,take);
                        int offset=count+__popc(mask&((1u<<lane)-1));
                        if(take && offset<d.pitch)
                            d.row[row_index(d,i,offset)]=int(owner_bits|(q.w&0x7fe00000u)|slot);
                        count+=__popc(mask);
                    }
                }
            } else {
                int prior=-1;
                for(int k=0;k<n;k+=32) {
                    unsigned marker=line.count && (begin&~31)==k?1u<<(begin&31):0u;
                    unsigned mask_start=__reduce_or_sync(warp,marker);
                    int which=prior+__popc(mask_start&((2u<<lane)-1));
                    prior+=__popc(mask_start);
                    int2 mapping=table[which];
                    int slot=k+lane+mapping.x-((k+lane>=(mapping.y>>12))?(mapping.y&4095):0);
                    uint4 q=k+lane<n?d.forecast[slot]:p;
                    int j=int(q.w&0xfffffu);
                    unsigned bit=unsigned(j)-unsigned(i)+16u;
                    bool local=(bit<32u)&((((excludes.x>>(bit&31u))&1u)!=0));
                    bool take=(k+lane<n)&(!local)&(squared(displacement(p,q,unit))<radius*radius);
                    take&=unsigned(j)!=code;
                    unsigned idx=(unsigned(j)>>6)-slab.x;
                    if(take && idx<slab.y) {
                        uint2 b=d.masks[(code&0x7fffffffu)+1u+idx];
                        take=!(((j&32?b.y:b.x)>>(j&31))&1u);
                    }
                    if(take && code==~0u)
                        for(int l=lo;l<hi;++l) if(d.skip[l]==j) {take=false;break;}
                    if constexpr(solvent) {
                        bool leading=(q.w&0x100000u)!=0;
                        unsigned left=__ballot_sync(warp,take && leading);
                        unsigned right=__ballot_sync(warp,take && !leading);
                        unsigned lower=(1u<<lane)-1;
                        int offset=leading?count+__popc(left&lower):d.pitch-1-other-__popc(right&lower);
                        count+=__popc(left);
                        other+=__popc(right);
                        if(take && count+other<=d.pitch)
                            d.row[row_index(d,i,offset)]=int(owner_bits|(q.w&0x7fe00000u)|slot);
                    } else {
                        unsigned mask=__ballot_sync(warp,take);
                        int offset=count+__popc(mask&((1u<<lane)-1));
                        if(take && offset<d.pitch)
                            d.row[row_index(d,i,offset)]=int(owner_bits|(q.w&0x7fe00000u)|slot);
                        count+=__popc(mask);
                    }
                }
            }
        }
        if(lane==0) {
            // RF exclusions survive even outside the direct-space cutoff.
            if((d.props[i].key>>16)!=0) for(int k=lo;k<hi;++k) {
                int j=d.skip[k];
                if((d.pos[j].w>>16)!=0) {
                    if constexpr(solvent) {
                        if(count+other<d.pitch) d.row[row_index(d,i,d.pitch-1-other)]=~j;
                        ++other;
                    } else {
                        if(count<d.pitch) d.row[row_index(d,i,count)]=int(0x80000000u |owner_bits|
                            ((d.pos[j].w&(type_limit-1))<<id_bits)|unsigned(max(0,d.slot[j])));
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
            if(!solvent && count<d.pitch && (count&1))
                d.row[row_index(d,i,count)]=max(0,d.slot[i]);
            d.count[i]=count;
        }
    };
    if constexpr(solvent) {
        // Warps in each block reuse the same neighborhood of water cells.
        // Row ownership, exclusions and output ordering still use atom IDs.
        for(int bin=blockIdx.x;bin<dim.x*dim.y*dim.z;bin+=gridDim.x) {
            int n=d.prior[bin];
            for(int k=threadIdx.x/32;k<n;k+=blockDim.x/32)
                make_row(int(d.foam_stage[bin*bin_cap+k].w&0xfffffu));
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
    return take?pair_reciprocal(r2):0.f;
}
// One subwarp owns i and writes its force once. No global force atomics.
template<int lanes,bool full,bool solvent,bool grouped=true,bool load_only=false>
__global__ void nonbonded(Data d,int start=0) {
    if(d.state->stopped) return;
    if((!start || d.woven) && ix()==0) {
        // Advance once per force evaluation, including the immediate steps
        // between graph replays. The second range must never advance it.
        ++d.state->current_step;
        d.state->nfar=0;
        d.state->nfull=0;
        d.state->rebuild=(d.skin<=2e-6 || d.bin_count[uncertain]);
    }
    if constexpr(grouped) if(d.wbegin<d.wend) {
        int first=regular_blocks(d.n-start-(d.wend-d.wbegin),lanes);
        if(int(blockIdx.x)>=first) {
            water_union<full,load_only>(d,ix()-first*nb_block,(gridDim.x-first)*nb_block);
            return;
        }
    }
    int i=start+ix()/lanes,lane=threadIdx.x&(lanes-1);
    if constexpr(grouped) if(i>=d.wbegin) i+=d.wend-d.wbegin;
    Vec box=d.state->box;
    float3 unit=single(box*(1/pair::period));
    int n=i<d.n?d.count[i]:0;
    uint4 p=d.pos[i<d.n?i:0];
    const bool reef_fast=d.reef && ((!grouped && lanes==16) || (grouped && lanes==2 && start>0));
    int reef_id=0;
    if(reef_fast && i<d.n) {
        if constexpr(!grouped) reef_id=i*16+lane;
        else reef_id=d.reef_tail+2*(i-(i>=d.wend?d.wend-d.wbegin:0))+lane;
    }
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
                    if constexpr(!load_only) u+=take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f;
                    if constexpr(!load_only) count+=take;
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
                if constexpr(!load_only) u+=v.lj+v.rf;
                if constexpr(!load_only) count+=id>=0;
            }
        }
    } else if(d.stride<=type_limit && __all_sync(warp,qi==0)) {
        // Neutral owners have no negative entries. Load two positions per lane.
        constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
        // Keep the reference row expression for reproducible code generation on sm_89.
        [[maybe_unused]] const auto* coeff=d.table+(p.w&65535)*d.stride;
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
                auto raw=d.matrix[(p.w&65535)*d.matrix_step+(code[j]>>id_bits)]; pair::Coeff a{raw.x,raw.y};
                bool take=r2<float(rc*rc) && k+j<n;
                float t=lj_inverse(take,r2),h=t*t*t;
                float scale=6*t*h*(2*a.c12*h-a.c6);
                float x=scale*r.x,y=scale*r.y,z=scale*r.z;
                fx+=x; fy+=y; fz+=z;
                if constexpr(full) {
                    wx+=x*r.x; wy+=y*r.y; wz+=z*r.z;
                    if constexpr(!load_only) u+=take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f;
                    if constexpr(!load_only) count+=take;
                }
            }
        }
    } else for(int k=lane*2;k<n;k+=lanes*2) {
        int2 ids=*reinterpret_cast<const int2*>(d.row+row_index(d,i,k));
        int codes[]={ids.x,ids.y};
        uint4 pos[]={d.bin[unsigned(ids.x)&id_mask],d.bin[unsigned(ids.y)&id_mask]};
        #pragma unroll
        for(int j=0;j<2;++j) {
            int id=codes[j];
            auto q=pos[j];
            float3 r=displacement(p,q,unit);
            float r2=squared(r);
            // Masked LJ is also valid for the mixed charged/neutral warp.
            // Negative IDs contribute the RF exclusion even beyond the cutoff.
            bool take=k+j<n && id>=0 && r2<float(rc*rc);
            auto raw=d.matrix[(p.w&65535)*d.matrix_step+(d.stride<=type_limit?((unsigned(id)>>id_bits)&(type_limit-1)):(q.w&65535))]; pair::Coeff a{raw.x,raw.y};
            float t=lj_inverse(take,r2),h=t*t*t;
            float scale=6*t*h*(2*a.c12*h-a.c6);
            float qq=take || id<0?float(coulomb)*qi*float(int(q.w)>>16):0.f;
            float inv=take?rsqrtf(r2):0.f;
            scale+=qq*(inv*t-2*float(krf));
            float e=0;
            if constexpr(full && !load_only) e=qq*(float(krf)*r2-float(crf)+inv);
            float x=scale*r.x,y=scale*r.y,z=scale*r.z;
            fx+=x;fy+=y;fz+=z;
            if constexpr(full) {
                constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
                wx+=x*r.x;wy+=y*r.y;wz+=z*r.z;
                if constexpr(!load_only) u+=e+(take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f);
                if constexpr(!load_only) count+=take;
            }
        }
    }
    fx=sum<lanes>(fx); fy=sum<lanes>(fy); fz=sum<lanes>(fz);
    // Reuse the same subwarp for the incident bonded terms. In solvent
    // regions there is no work and the whole warp skips this reduction.
    Vec f{fx,fy,fz};
    if(reef_fast) {
        float bx,by,bz;
        const uint4 refs=d.reef[reef_id];
        auto ra=d.terms[refs.x];
        auto rb=d.terms[refs.y];
        auto rc3=d.terms[refs.z];
        bx=(ra.x+rb.x)+rc3.x;
        by=(ra.y+rb.y)+rc3.y;
        bz=(ra.z+rb.z)+rc3.z;
        f+=Vec{sum<lanes>(bx),sum<lanes>(by),sum<lanes>(bz)};
    } else {
        int begin=i<d.n?d.offset[i]:0, end=i<d.n?d.offset[i+1]:0;
        if(__any_sync(warp,begin!=end)) {
            float bx=0,by=0,bz=0;
            for(int k=begin+lane;k<end;k+=lanes) {
                auto q=d.terms[d.adj[k]];
                bx+=q.x;by+=q.y;bz+=q.z;
            }
            f+=Vec{sum<lanes>(bx),sum<lanes>(by),sum<lanes>(bz)};
        }
    }
    if(lane==0 && i<d.n) d.f[i]=f;
    if constexpr(full && load_only) {
        wx=sum<lanes>(wx+wy); wy=0; wz=sum<lanes>(wz);
        if(lane==0 && i<d.n) d.ew[i]=make_double4(0.5*wx,0.5*wy,0.5*wz,0.);
    } else if constexpr(full) {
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

// Operates only on the last complete, read-only snapshot. An already
// stopped graph can overwrite this scratch area harmlessly.
template<bool full,bool load_only>
__global__ void preview_pairs(Data d) {
    constexpr int lanes=16,start=0;
    constexpr bool solvent=false,grouped=false;
    int i=start+ix()/lanes,lane=threadIdx.x&(lanes-1);
    if constexpr(grouped) if(i>=d.wbegin) i+=d.wend-d.wbegin;
    Vec box=d.state->box;
    float3 unit=single(box*(1/pair::period));
    int n=i<d.n?d.count[i]:0;
    uint4 p=d.pos[i<d.n?i:0];
    const bool reef_fast=d.reef && ((!grouped && lanes==16) || (grouped && lanes==2 && start>0));
    int reef_id=0;
    if(reef_fast && i<d.n) {
        if constexpr(!grouped) reef_id=i*16+lane;
        else reef_id=d.reef_tail+2*(i-(i>=d.wend?d.wend-d.wbegin:0))+lane;
    }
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
                    if constexpr(!load_only) u+=take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f;
                    if constexpr(!load_only) count+=take;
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
                if constexpr(!load_only) u+=v.lj+v.rf;
                if constexpr(!load_only) count+=id>=0;
            }
        }
    } else if(d.stride<=type_limit && __all_sync(warp,qi==0)) {
        // Neutral owners have no negative entries. Load two positions per lane.
        constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
        // Keep the reference row expression for reproducible code generation on sm_89.
        [[maybe_unused]] const auto* coeff=d.table+(p.w&65535)*d.stride;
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
                auto raw=d.matrix[(p.w&65535)*d.matrix_step+(code[j]>>id_bits)]; pair::Coeff a{raw.x,raw.y};
                bool take=r2<float(rc*rc) && k+j<n;
                float t=lj_inverse(take,r2),h=t*t*t;
                float scale=6*t*h*(2*a.c12*h-a.c6);
                float x=scale*r.x,y=scale*r.y,z=scale*r.z;
                fx+=x; fy+=y; fz+=z;
                if constexpr(full) {
                    wx+=x*r.x; wy+=y*r.y; wz+=z*r.z;
                    if constexpr(!load_only) u+=take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f;
                    if constexpr(!load_only) count+=take;
                }
            }
        }
    } else for(int k=lane*2;k<n;k+=lanes*2) {
        int2 ids=*reinterpret_cast<const int2*>(d.row+row_index(d,i,k));
        int codes[]={ids.x,ids.y};
        uint4 pos[]={d.bin[unsigned(ids.x)&id_mask],d.bin[unsigned(ids.y)&id_mask]};
        #pragma unroll
        for(int j=0;j<2;++j) {
            int id=codes[j];
            auto q=pos[j];
            float3 r=displacement(p,q,unit);
            float r2=squared(r);
            // Masked LJ is also valid for the mixed charged/neutral warp.
            // Negative IDs contribute the RF exclusion even beyond the cutoff.
            bool take=k+j<n && id>=0 && r2<float(rc*rc);
            auto raw=d.matrix[(p.w&65535)*d.matrix_step+(d.stride<=type_limit?((unsigned(id)>>id_bits)&(type_limit-1)):(q.w&65535))]; pair::Coeff a{raw.x,raw.y};
            float t=lj_inverse(take,r2),h=t*t*t;
            float scale=6*t*h*(2*a.c12*h-a.c6);
            float qq=take || id<0?float(coulomb)*qi*float(int(q.w)>>16):0.f;
            float inv=take?rsqrtf(r2):0.f;
            scale+=qq*(inv*t-2*float(krf));
            float e=0;
            if constexpr(full && !load_only) e=qq*(float(krf)*r2-float(crf)+inv);
            float x=scale*r.x,y=scale*r.y,z=scale*r.z;
            fx+=x;fy+=y;fz+=z;
            if constexpr(full) {
                constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
                wx+=x*r.x;wy+=y*r.y;wz+=z*r.z;
                if constexpr(!load_only) u+=e+(take?(h-uc)*(a.c12*(h+uc)-a.c6):0.f);
                if constexpr(!load_only) count+=take;
            }
        }
    }
    fx=sum<lanes>(fx); fy=sum<lanes>(fy); fz=sum<lanes>(fz);

    if(!lane && i<d.n) d.pending[i]=make_float4(fx,fy,fz,0.f);
    if constexpr(full && load_only) {
        wx=sum<lanes>(wx+wy); wy=0; wz=sum<lanes>(wz);
        if(lane==0 && i<d.n) d.ew[i]=make_double4(0.5*wx,0.5*wy,0.5*wz,0.);
    } else if constexpr(full) {
        u=sum<lanes>(u); wx=sum<lanes>(wx); wy=sum<lanes>(wy); wz=sum<lanes>(wz);
        count=sum<lanes>(count);
        if(lane==0 && i<d.n) {
            d.ew[i]=make_double4(0.5*wx,0.5*wy,0.5*wz,0.5*(u-coulomb*crf*qi*qi));
            d.pairs[i]=count;
        }
    }
}

__device__ __forceinline__ Vec column_force(Data d,int i) {
    auto pair=d.pending[i];
    float3 a[4]={};
    constexpr int sub=12;
    int depth=d.depth[i];
    for(int q=0;q<depth;q+=sub) {
        #pragma unroll
        for(int j=0;j<sub;j++) {
            int pos=i+(q+j)*d.planes;
            auto v=d.terms[d.term_base+pos];
            auto& s=a[j&3];
            s.x+=v.x;s.y+=v.y;s.z+=v.z;
        }
    }
    return {double(pair.x)+((a[0].x+a[2].x)+(a[1].x+a[3].x)),
            double(pair.y)+((a[0].y+a[2].y)+(a[1].y+a[3].y)),
            double(pair.z)+((a[0].z+a[2].z)+(a[1].z+a[3].z))};
}

__device__ __forceinline__ Vec ribbon_force(Data d,int i,int depth) {
    auto pair=d.pending[i];
    float3 a[4]={};
    constexpr int sub=12;
    int q=0;
    do {
        #pragma unroll
        for(int j=0;j<sub;j++) {
            int pos=i+(q+j)*d.planes;
            auto v=d.terms[d.term_base+pos];
            auto& s=a[j&3];
            s.x+=v.x;s.y+=v.y;s.z+=v.z;
        }
        q+=sub;
    } while(q<depth);
    return {double(pair.x)+((a[0].x+a[2].x)+(a[1].x+a[3].x)),
            double(pair.y)+((a[0].y+a[2].y)+(a[1].y+a[3].y)),
            double(pair.z)+((a[0].z+a[2].z)+(a[1].z+a[3].z))};
}

__global__ void merge_pairs(Data d) {
    if(d.state->stopped) return;
    if(ix()==0) {
        // Advance once per force evaluation, including the immediate steps
        // between graph replays. The second range must never advance it.
        ++d.state->current_step;
        d.state->nfar=0;
        d.state->nfull=0;
        d.state->rebuild=(d.skin<=2e-6 || d.bin_count[uncertain]);
    }

    int k=ix();
    if(k>=d.assign_count) return;
    auto ref=d.assign[k];
    int i=ref.w;
    auto a=d.terms[ref.x];
    float x=a.x,y=a.y,z=a.z;
    if(k<d.deep_count) {
        auto b=d.terms[ref.y],c=d.terms[ref.z];
        x=(x+b.x)+c.x;y=(y+b.y)+c.y;z=(z+b.z)+c.z;
    }
    int lane;
    if(k<d.wide_count) {
        x=sum<16>(x);y=sum<16>(y);z=sum<16>(z);
        lane=threadIdx.x&15;
    } else {
        x=sum<8>(x);y=sum<8>(y);z=sum<8>(z);
        lane=threadIdx.x&(8-1);
    }
    if(!lane && i<d.n) {
        auto v=d.pending[i];
        d.f[i]=Vec{double(v.x)+x,double(v.y)+y,double(v.z)+z};
    }

}
