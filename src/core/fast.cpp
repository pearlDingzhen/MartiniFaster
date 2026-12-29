#include "fast.hpp"
#include "pair.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace mf {
namespace {
constexpr unsigned type_shift=22;
constexpr unsigned id_mask=(1u<<type_shift)-1;
bool pack_types(int n,int types) {
    return unsigned(n)<=id_mask+1 && types<=(1<<(32-type_shift));
}
uint64_t identity(int a,int b) {
    if(a>b) std::swap(a,b);
    return (uint64_t(a)<<32)|uint32_t(b);
}

}

FastPairs::FastPairs(const Model& model):m(model),stride(int(m.types.size())) {
    int n=m.size();
    excluded.resize(n);
    for(auto [i,j]:m.excluded) {
        excluded[i].push_back(j);
        excluded[j].push_back(i);
    }
    order.resize(n);
    inverse.resize(n);
    begin.resize(n+1);
    x.resize(n+16); y.resize(n+16); z.resize(n+16);
    fx.resize(n); fy.resize(n); fz.resize(n);
    type.resize(n); q.resize(n);
    for(auto p:m.table) {
        c6.push_back(float(p.c6));
        c12.push_back(float(p.c12));
    }
}

void FastPairs::pack(const State& s) {
    sx=s.box.x/pair::period; sy=s.box.y/pair::period; sz=s.box.z/pair::period;
    Vec scale{pair::period/s.box.x,pair::period/s.box.y,pair::period/s.box.z};
    for(int i=0;i<m.size();++i) {
        Vec v=s.x[order[i]];
        x[i]=uint32_t(int64_t(std::nearbyint(v.x*scale.x)));
        y[i]=uint32_t(int64_t(std::nearbyint(v.y*scale.y)));
        z[i]=uint32_t(int64_t(std::nearbyint(v.z*scale.z)));
    }
}

void FastPairs::build(const State& s,double skin) {
    int n=m.size();
    double radius=rc+skin;
    // Both bin width and the acceptance radius include FP32 rounding.
    const float bound=float(radius*(1+4e-6));
    int cap=int(std::ceil(std::cbrt(4.*n)));
    int dim[3];
    for(int k=0;k<3;++k)
        dim[k]=std::max(1,int(std::min(double(cap),s.box[k]/(bound*1.000001))));
    const int bins=dim[0]*dim[1]*dim[2];
    auto index=[&](int a,int b,int c){return (c*dim[1]+b)*dim[0]+a;};
    vector<int> offsets(bins+1),cell(n);
    for(int i=0;i<n;++i) {
        int t[3];
        for(int k=0;k<3;++k) {
            double f=s.x[i][k]/s.box[k];
            t[k]=std::min(dim[k]-1,int((f-std::floor(f))*dim[k]));
        }
        cell[i]=index(t[0],t[1],t[2]);
        ++offsets[cell[i]+1];
    }
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    auto cursor=offsets;
    for(int i=0;i<n;++i) {
        int k=cursor[cell[i]]++;
        order[k]=i;
        inverse[i]=k;
        type[k]=m.atoms[i].type;
        q[k]=float(m.atoms[i].q);
    }
    pack(s);
    vector<int> blocked(n,-1);
    size_t used=0;
    auto reserve=[&](size_t end) {
        if(end>size_t(std::numeric_limits<int>::max())) throw std::runtime_error("pair list too large");
        if(js.size()<end) js.resize(std::max(end,js.size()+js.size()/2+4096));
    };
    const float r2max=bound*bound;
    for(int c=0;c<dim[2];++c) for(int b=0;b<dim[1];++b) for(int a=0;a<dim[0];++a) {
        int src=index(a,b,c),nearby[27],count=0,upper=0;
        for(int dz=-1;dz<std::min(2,dim[2]-1);++dz)
        for(int dy=-1;dy<std::min(2,dim[1]-1);++dy)
        for(int dx=-1;dx<std::min(2,dim[0]-1);++dx) {
            int dst=index((a+dx+dim[0])%dim[0],(b+dy+dim[1])%dim[1],(c+dz+dim[2])%dim[2]);
            if(dst<src || offsets[dst]==offsets[dst+1]) continue;
            nearby[count++]=dst;
            upper+=offsets[dst+1]-offsets[dst];
        }
        for(int i=offsets[src];i<offsets[src+1];++i) {
            begin[i]=int(used);
            reserve(used+upper+16);
            for(int k=0;k<count;++k) {
                int dst=nearby[k],first=std::max(i+1,offsets[dst]),end=offsets[dst+1];
#ifdef __AVX512F__
                const auto lanes=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
                for(int j=first;j<end;j+=16) {
                    auto disp=[&](const vector<uint32_t>& v,float unit) {
                        auto delta=_mm512_sub_epi32(_mm512_set1_epi32(int32_t(v[i])),
                                                    _mm512_loadu_si512(v.data()+j));
                        return _mm512_mul_ps(_mm512_cvtepi32_ps(delta),_mm512_set1_ps(unit));
                    };
                    auto dx=disp(x,sx),dy=disp(y,sy),dz=disp(z,sz);
                    auto d2=_mm512_fmadd_ps(dx,dx,_mm512_fmadd_ps(dy,dy,_mm512_mul_ps(dz,dz)));
                    auto ids=_mm512_add_epi32(lanes,_mm512_set1_epi32(j));
                    auto mask=_mm512_cmp_ps_mask(d2,_mm512_set1_ps(r2max),_CMP_LE_OQ)
                              & _mm512_cmplt_epi32_mask(ids,_mm512_set1_epi32(end));
                    _mm512_mask_compressstoreu_epi32(js.data()+used,mask,ids);
                    used+=__builtin_popcount(mask);
                }
#else
                for(int j=first;j<end;++j) {
                    auto dx=pair::delta(x[i],x[j],sx),dy=pair::delta(y[i],y[j],sy),
                         dz=pair::delta(z[i],z[j],sz);
                    js[used]=j;
                    used+=dx*dx+dy*dy+dz*dz<=r2max;
                }
#endif
            }
            const auto& skip=excluded[order[i]];
            if(!skip.empty()) {
                for(int j:skip) blocked[inverse[j]]=i;
                size_t put=begin[i];
                for(size_t p=begin[i];p<used;++p) {
                    int j=js[p];
                    js[put]=j;
                    put+=blocked[j]!=i;
                }
                used=put;
            }
        }
    }
    begin[n]=int(used);
    // Carry the type in the unused high bits of the neighbor index when it
    // fits. The fallback retains full-width indices for large systems.
    if(pack_types(n,stride))
        for(size_t k=0;k<used;++k)
            js[k]=int32_t(uint32_t(js[k])|(uint32_t(type[js[k]])<<type_shift));
}

void FastPairs::compute(const State& s,Frame& out,vector<uint64_t>* active) {
    pack(s);
    std::fill(fx.begin(),fx.end(),0.f);
    std::fill(fy.begin(),fy.end(),0.f);
    std::fill(fz.begin(),fz.end(),0.f);
    ordinary(out,active);
    for(auto [a,b]:m.excluded) {
        int i=inverse[a],j=inverse[b];
        if(q[i]==0 || q[j]==0) continue;
        float dx=pair::delta(x[i],x[j],sx),dy=pair::delta(y[i],y[j],sy),dz=pair::delta(z[i],z[j],sz);
        auto p=pair::terms(dx*dx+dy*dy+dz*dz,q[i],q[j],0.f,0.f,true);
        float a0=p.scale*dx,a1=p.scale*dy,a2=p.scale*dz;
        fx[i]+=a0; fy[i]+=a1; fz[i]+=a2;
        fx[j]-=a0; fy[j]-=a1; fz[j]-=a2;
        if(out.full) {
            out.energy[RF]+=p.rf;
            add_outer(out.virial,{dx,dy,dz},{a0,a1,a2});
        }
    }
    for(int i=0;i<m.size();++i) {
        out.f[order[i]]+=Vec{fx[i],fy[i],fz[i]};
        if(out.full) out.energy[RF]-=float(0.5*coulomb*crf)*q[i]*q[i];
    }
}

void FastPairs::ordinary(Frame& out,vector<uint64_t>* active) {
    if(out.full) evaluate_rows<true>(out,active);
    else evaluate_rows<false>(out,active);
}


// Each row contains unique j indices. This permits a vector scatter of
// Newton's third-law contributions without collisions within a batch.
template<bool full>
void FastPairs::evaluate_rows(Frame& out,vector<uint64_t>* active) {
    const bool packed=pack_types(m.size(),stride);
#ifdef __AVX512F__
    const __m512 one=_mm512_set1_ps(1.f),zero=_mm512_setzero_ps();
    const __m512 uc=_mm512_set1_ps(float(1/(rc*rc*rc*rc*rc*rc)));
    __m512 energy=zero,rf=zero,w[9]{};
    for(int i=0;i<m.size();++i) {
        __m512 sumx=zero,sumy=zero,sumz=zero;
        for(int k=begin[i];k<begin[i+1];k+=16) {
            int lanes=std::min(16,begin[i+1]-k);
            __mmask16 valid=(1u<<lanes)-1;
            auto entries=_mm512_maskz_loadu_epi32(valid,js.data()+k);
            auto ids=packed?_mm512_and_si512(entries,_mm512_set1_epi32(id_mask)):entries;
            auto disp=[&](const vector<uint32_t>& v,float unit) {
                auto d=_mm512_sub_epi32(_mm512_set1_epi32(int32_t(v[i])),
                                        _mm512_i32gather_epi32(ids,v.data(),4));
                return _mm512_mul_ps(_mm512_cvtepi32_ps(d),_mm512_set1_ps(unit));
            };
            auto dx=disp(x,sx),dy=disp(y,sy),dz=disp(z,sz);
            auto r2=_mm512_fmadd_ps(dz,dz,_mm512_fmadd_ps(dx,dx,_mm512_mul_ps(dy,dy)));
            auto mask=_mm512_mask_cmp_ps_mask(valid,r2,_mm512_set1_ps(float(rc*rc)),_CMP_LT_OQ);
            if(!mask) continue;
            if(_mm512_mask_cmp_ps_mask(mask,r2,zero,_CMP_EQ_OQ))
                throw std::runtime_error("overlap on fixed-point grid");
            if constexpr(full) {
                out.pairs+=__builtin_popcount(mask);
                if(active) for(unsigned bits=mask;bits;bits&=bits-1)
                    active->push_back(identity(order[i],order[js[k+__builtin_ctz(bits)]&(packed?id_mask:~0u)]));
            }
            auto jt=packed?_mm512_srli_epi32(entries,type_shift):_mm512_i32gather_epi32(ids,type.data(),4);
            auto idx=_mm512_add_epi32(_mm512_set1_epi32(type[i]*stride),jt);
            auto a=_mm512_i32gather_ps(idx,c6.data(),4);
            auto b=_mm512_i32gather_ps(idx,c12.data(),4);
            auto t=_mm512_maskz_div_ps(mask,one,r2);
            auto u=_mm512_mul_ps(_mm512_mul_ps(t,t),t);
            auto scale=_mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(6),t),u),
                                     _mm512_fmsub_ps(_mm512_add_ps(b,b),u,a));
            if constexpr(full) {
                auto lj=_mm512_mul_ps(_mm512_sub_ps(u,uc),_mm512_fmsub_ps(b,_mm512_add_ps(u,uc),a));
                energy=_mm512_mask_add_ps(energy,mask,energy,lj);
            }
            if(q[i]!=0) {
                auto qq=_mm512_mul_ps(_mm512_set1_ps(float(coulomb)*q[i]),
                                      _mm512_i32gather_ps(ids,q.data(),4));
                auto ir=_mm512_sqrt_ps(t);
                auto fac=_mm512_fmsub_ps(ir,t,_mm512_set1_ps(float(2*krf)));
                scale=_mm512_mask3_fmadd_ps(qq,fac,scale,mask);
                if constexpr(full) {
                    auto v=_mm512_sub_ps(_mm512_fmadd_ps(r2,_mm512_set1_ps(float(krf)),ir),
                                         _mm512_set1_ps(float(crf)));
                    rf=_mm512_mask3_fmadd_ps(qq,v,rf,mask);
                }
            }
            const __m512 forces[]={_mm512_mul_ps(scale,dx),_mm512_mul_ps(scale,dy),
                                   _mm512_mul_ps(scale,dz)};
            auto update=[&](vector<float>& v,__m512& sum,__m512 f) {
                sum=_mm512_add_ps(sum,f);
                auto before=_mm512_i32gather_ps(ids,v.data(),4);
                _mm512_mask_i32scatter_ps(v.data(),mask,ids,_mm512_sub_ps(before,f),4);
            };
            update(fx,sumx,forces[0]); update(fy,sumy,forces[1]); update(fz,sumz,forces[2]);
            if constexpr(full) {
                for(int d=0;d<3;++d) {
                    w[d]=_mm512_fmadd_ps(dx,forces[d],w[d]);
                    w[3+d]=_mm512_fmadd_ps(dy,forces[d],w[3+d]);
                    w[6+d]=_mm512_fmadd_ps(dz,forces[d],w[6+d]);
                }
            }
        }
        fx[i]+=_mm512_reduce_add_ps(sumx);
        fy[i]+=_mm512_reduce_add_ps(sumy);
        fz[i]+=_mm512_reduce_add_ps(sumz);
        if constexpr(full) {
            // Short partial sums limit FP32 loss during the global reduction.
            if((i&63)==63 || i+1==m.size()) {
                out.energy[VDW]+=_mm512_reduce_add_ps(energy);
                out.energy[RF]+=_mm512_reduce_add_ps(rf);
                energy=rf=zero;
                for(int k=0;k<9;++k) {
                    out.virial[k]+=_mm512_reduce_add_ps(w[k]);
                    w[k]=zero;
                }
            }
        }
    }
#else
    for(int i=0;i<m.size();++i) for(int k=begin[i];k<begin[i+1];++k) {
        int j=packed?(js[k]&id_mask):js[k];
        float dx=pair::delta(x[i],x[j],sx),dy=pair::delta(y[i],y[j],sy),dz=pair::delta(z[i],z[j],sz);
        float r2=dx*dx+dy*dy+dz*dz;
        if(r2>=float(rc*rc)) continue;
        if(r2==0) throw std::runtime_error("overlap on fixed-point grid");
        int idx=type[i]*stride+type[j];
        auto p=pair::terms<false>(r2,q[i],q[j],c6[idx],c12[idx],false);
        float a=p.scale*dx,b=p.scale*dy,c=p.scale*dz;
        fx[i]+=a; fy[i]+=b; fz[i]+=c;
        fx[j]-=a; fy[j]-=b; fz[j]-=c;
        if constexpr(full) {
            ++out.pairs;
            if(active) active->push_back(identity(order[i],order[j]));
            out.energy[VDW]+=p.lj;
            out.energy[RF]+=p.rf;
            add_outer(out.virial,{dx,dy,dz},{a,b,c});
        }
    }
#endif
}
}
