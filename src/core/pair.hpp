#pragma once
#include <cmath>
#include <cstdint>
#include "model.hpp"

#ifdef __CUDACC__
#define MF_INLINE __host__ __device__ __forceinline__
#else
#define MF_INLINE inline
#endif

namespace mf::pair {
constexpr double period=4294967296.;
inline uint32_t encode(double x,double length) {
    return uint32_t(std::llround(x/length*period));
}
struct Fixed {uint32_t x,y,z;};
struct Parameters {int type; float charge;};
struct Coeff {float c6,c12;};
template<class T> struct Result {
    T fx,fy,fz,energy;
    int count;
};
struct Csr {
    vector<int> begin,neighbor; // negative ~j denotes an excluded RF correction
};
struct DeviceView {
    const Fixed* xyz;
    const Parameters* param;
    const Coeff* table;
    const int* begin;
    const int* neighbor;
    int stride;
    float sx,sy,sz;
};

template<class Real> MF_INLINE Real invsqrt(Real d) {
#ifdef __CUDA_ARCH__
    if constexpr(sizeof(Real)==4) return rsqrtf(d);
#endif
    return Real(1)/std::sqrt(d);
}

// The CPU dynamics half list and the directed CUDA test share the same
// cutoff, LJ shift, reaction field and excluded-pair correction.
template<class R> struct Terms {R scale,lj,rf; bool active;};
template<bool check_cutoff=true,class R>
MF_INLINE Terms<R> terms(R d,R qi,R qj,R c6,R c12,bool excluded) {
    constexpr R cutoff2=R(rc*rc), uc=R(1/(rc*rc*rc*rc*rc*rc));
    if(check_cutoff && !excluded && d>=cutoff2) return {};
    R qq=R(coulomb)*qi*qj;
    if(excluded) return {-2*R(krf)*qq,R(0),qq*(R(krf)*d-R(crf)),true};
    R t=R(1)/d, u=t*t*t;
    Terms<R> p{6*t*u*(2*c12*u-c6),(u-uc)*(c12*(u+uc)-c6),0,true};
    if(qq!=0) {
        R ir=invsqrt(d);
        p.scale+=qq*(ir*t-2*R(krf));
        p.rf=qq*(ir+R(krf)*d-R(crf));
    }
    return p;
}

// Full directed list. Only the owner writes its own force. Half weights
// apply to pair energies and to the RF self term, never to the force.
template<class R,class Acc>
MF_INLINE void add(Result<Acc>& out,R x,R y,R z,R qi,R qj,R c6,R c12,bool excluded) {
    auto p=terms(x*x+y*y+z*z,qi,qj,c6,c12,excluded);
    if(!p.active) return;
    if(!excluded) ++out.count;
    out.fx+=p.scale*x;out.fy+=p.scale*y;out.fz+=p.scale*z;
    out.energy+=R(0.5)*(p.lj+p.rf);
}

// A box length is one complete turn of the unsigned 32-bit coordinate.
// Subtraction wraps by definition. Reinterpret the displacement as signed
// before conversion to FP32 to get the nearest periodic image.
static_assert(int32_t(0xffffffffu)==-1,"requires two's-complement conversion");
MF_INLINE float delta(uint32_t i,uint32_t j,float step) {
    return static_cast<int32_t>(i-j)*step;
}

// Recheck a narrow band around the squared cutoff using only the signed
// tick deltas and three FP64 cell dimensions. The LJ/RF math stays FP32.
MF_INLINE bool near_cutoff(float r2) {
    return r2>=float(rc*rc-1e-6) && r2<=float(rc*rc+1e-6);
}
MF_INLINE bool inside_ticks(Fixed a,Fixed b,double lx,double ly,double lz) {
    double x=static_cast<int32_t>(a.x-b.x)*(lx/period);
    double y=static_cast<int32_t>(a.y-b.y)*(ly/period);
    double z=static_cast<int32_t>(a.z-b.z)*(lz/period);
    return x*x+y*y+z*z<rc*rc;
}

MF_INLINE Result<float> fixed_force(int i,const DeviceView& v) {
    auto a=v.xyz[i];
    auto p=v.param[i];
    Result<float> r{};
    r.energy=-float(0.5*coulomb*crf)*p.charge*p.charge;
    for(int k=v.begin[i];k<v.begin[i+1];++k) {
        int id=v.neighbor[k],j=id<0?~id:id;
        auto b=v.xyz[j];
        auto q=v.param[j];
        auto lj=v.table[p.type*v.stride+q.type];
        add(r,delta(a.x,b.x,v.sx),delta(a.y,b.y,v.sy),delta(a.z,b.z,v.sz),
            p.charge,q.charge,lj.c6,lj.c12,id<0);
    }
    return r;
}

#ifdef MF_ENABLE_CUDA
vector<Result<float>> launch_cuda(DeviceView host,int n);
#endif
}
#undef MF_INLINE
