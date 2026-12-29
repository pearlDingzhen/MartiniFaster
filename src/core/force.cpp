#include "model.hpp"
#include "pair.hpp"
#include "fast.hpp"
#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>

namespace mf {
double Frame::potential() const {
    if(!full) throw std::logic_error("energy was not requested on this force step");
    return std::accumulate(energy.begin(),energy.end(),0.);
}

void construct_sites(const Model& m,State& s) {
    const Box box(s.box);
    for(auto& a:m.sites) {
        Vec origin=s.x[a.parent[0]],x=origin,v{};
        for(int k=0;k<4;++k) {
            x+=box.image(s.x[a.parent[k]]-origin)*a.weight[k];
            v+=s.v[a.parent[k]]*a.weight[k];
        }
        s.x[a.i]=x;
        s.v[a.i]=v;
    }
}
void spread_forces(const Model& m,vector<Vec>& forces) {
    for(auto& a:m.sites) {
        for(int k=0;k<4;++k) forces[a.parent[k]]+=forces[a.i]*a.weight[k];
        forces[a.i]={};
    }
}

namespace {
inline bool excluded(const Model& m,int i,int j) {
    const auto& js=m.excluded_by_first[i];
    return !js.empty() && std::binary_search(js.begin(),js.end(),j);
}
inline void pair_force(Frame& out, int i,int j,Vec r,double scale) {
    Vec f=r*scale;
    out.f[i]+=f;
    out.f[j]-=f;
    add_outer(out.virial,r,f);
}

void bonded(const Model& m,const vector<Vec>& x,const Box& box,Frame& out) {
    for(const auto& a:m.bonds) {
        Vec d=box.image(x[a.i]-x[a.j]);
        double r=std::sqrt(norm2(d)), dr=r-a.length;
        if(r==0) throw std::runtime_error("zero length bond");
        out.energy[BOND]+=0.5*a.k*dr*dr;
        pair_force(out,a.i,a.j,d,-a.k*dr/r);
    }
    for(const auto& a:m.angles) {
        Vec u=box.image(x[a.i]-x[a.j]),v=box.image(x[a.k]-x[a.j]);
        double uu=norm2(u),vv=norm2(v);
        if(uu*vv==0) throw std::runtime_error("zero length arm of angle");
        double inv=1/std::sqrt(uu*vv), c=dot(u,v)*inv, delta=c-a.cos0;
        // Restricted bending divides the cosine potential by sin(theta)^2.
        double denom=a.restricted?1-c*c:1;
        if(denom<=0) throw std::runtime_error("singular restricted angle");
        out.energy[a.restricted?REB:G96]+=0.5*a.stiff*delta*delta/denom;
        double scale=-a.stiff*delta/denom;
        if(a.restricted) scale*=(1-c*a.cos0)/denom;
        Vec fu=(v*inv-u*(c/uu))*scale, fv=(u*inv-v*(c/vv))*scale;
        out.f[a.i]+=fu;
        out.f[a.j]-=fu+fv;
        out.f[a.k]+=fv;
        add_outer(out.virial,u,fu);
        add_outer(out.virial,v,fv);
    }
    for(const auto& a:m.dihedrals) {
        Vec u=box.image(x[a.i]-x[a.j]), b=box.image(x[a.k]-x[a.j]),
            v=box.image(x[a.l]-x[a.k]);
        double length=std::sqrt(norm2(b));
        if(length==0) throw std::runtime_error("zero central bond");
        Vec e=b*(1/length);
        double eu=dot(e,u), ev=dot(e,v);
        Vec p=u-e*eu, q=v-e*ev;
        if(norm2(p)*norm2(q)<1e-28) throw std::runtime_error("collinear dihedral");
        double phi=std::atan2(dot(e,cross(p,q)),dot(p,q)), dU;
        if(a.mult) {
            double arg=a.mult*phi-a.phase;
            out.energy[PROPER]+=a.stiff*(1+std::cos(arg));
            dU=-a.mult*a.stiff*std::sin(arg);
        } else {
            double delta=std::remainder(phi-a.phase,2*pi);
            out.energy[IMPROPER]+=0.5*a.stiff*delta*delta;
            dU=a.stiff*delta;
        }
        Vec fu=cross(e,p)*(dU/norm2(p)), fv=cross(e,q)*(-dU/norm2(q));
        Vec fb=(fu*eu+fv*ev)*(-1/length);
        out.f[a.i]+=fu;
        out.f[a.j]-=fu+fb;
        out.f[a.k]+=fb-fv;
        out.f[a.l]+=fv;
        add_outer(out.virial,u,fu);
        add_outer(out.virial,b,fb);
        add_outer(out.virial,v,fv);
    }
}
}

Evaluator::Evaluator(const Model& model,double buffer,Precision mode):m(model),skin(buffer),precision(mode) {
    if(!std::isfinite(buffer)||buffer<0) throw std::runtime_error("invalid Verlet skin");
    if(precision==Precision::Fast) fast=std::make_unique<FastPairs>(m);
}
Evaluator::~Evaluator()=default;
const vector<Pair>& Evaluator::verlet_pairs() const {
    if(fast) throw std::logic_error("packed list has no explicit pair vector");
    return list;
}
bool Evaluator::needs_rebuild(const State& s) const {
    if(skin==0 || base.size()!=s.x.size()) return true;
    if(fast) {
        // Bound all old pair distances after affine deformation from below
        // by the smallest stretch. Subtract the two largest particle drifts.
        Vec ratio{s.box.x/last_box.x,s.box.y/last_box.y,s.box.z/last_box.z};
        double budget=std::min({ratio.x,ratio.y,ratio.z})*(rc+skin)-rc-2e-6;
        if(budget<=0) return true;
        double first=0,second=0;
        for(int i=0;i<m.size();++i) {
            auto b=base[i];
            double d=norm2(s.x[i]-Vec{b.x*ratio.x,b.y*ratio.y,b.z*ratio.z});
            if(d>first) {second=first;first=d;}
            else if(d>second) second=d;
        }
        return std::sqrt(first)+std::sqrt(second)>=budget;
    }
    if(norm2(s.box-last_box)!=0) return true;
    // Conservative even when coordinates are wrapped or sites change image.
    for(int i=0;i<m.size();++i)
        if(norm2(s.x[i]-base[i])>=0.25*skin*skin) return true;
    return false;
}
void Evaluator::rebuild(const State& s,const Box& box) {
    // Include the FP32 rounding band even in the zero-skin test mode.
    const double radius=rc+skin+(precision!=Precision::FP64?2e-6:0.);
    std::array<int,3> n;
    for(int d=0;d<3;d++) {
        // A very dilute cell grid should not require memory proportional to volume.
        double limit=std::ceil(std::cbrt(4.*m.size()));
        n[d]=std::max(1,int(std::min(limit,std::floor(s.box[d]/radius))));
    }
    auto cell_id=[&](int x,int y,int z){return (z*n[1]+y)*n[0]+x;};
    vector<vector<int>> cells(n[0]*n[1]*n[2]);
    for(int i=0;i<m.size();++i) {
        int c[3];
        for(int k=0;k<3;k++) {
            double f=s.x[i][k]*box.inverse[k];
            c[k]=std::min(n[k]-1,int((f-std::floor(f))*n[k]));
        }
        cells[cell_id(c[0],c[1],c[2])].push_back(i);
    }
    list.clear();
    // In a dimension with one or two cells, +1 and -1 may refer to the same bin.
    for(int z=0;z<n[2];++z) for(int y=0;y<n[1];++y) for(int x=0;x<n[0];++x) {
        int src=cell_id(x,y,z);
        for(int dz=-1;dz<std::min(2,n[2]-1);dz++)
        for(int dy=-1;dy<std::min(2,n[1]-1);dy++)
        for(int dx=-1;dx<std::min(2,n[0]-1);dx++) {
            int dst=cell_id((x+dx+n[0])%n[0],(y+dy+n[1])%n[1],(z+dz+n[2])%n[2]);
            if(dst<src) continue;
            for(int i:cells[src]) for(int j:cells[dst]) {
                if(src==dst && i>=j) continue;
                if(norm2(box.image(s.x[i]-s.x[j]))>radius*radius) continue;
                int lo=std::min(i,j),hi=std::max(i,j);
                if(!excluded(m,lo,hi)) list.push_back({lo,hi});
            }
        }
    }
    base=s.x;
    last_box=s.box;
    ++builds;
}

Frame Evaluator::evaluate(State& s,bool brute_force,bool include_bonded,
                          vector<uint64_t>* active,bool disable_guard,bool full) {
    if(int(s.x.size())!=m.size()||s.x.size()!=s.v.size()||!finite(s.box)||
       std::min({s.box.x,s.box.y,s.box.z})<=2*rc)
        throw std::runtime_error("invalid coordinates or box too small for cutoff");
    for(auto x:s.x) if(!finite(x)) throw std::runtime_error("non-finite position");
    const Box box(s.box);
    construct_sites(m,s);
    Frame out;
    out.f.resize(m.size());
    if(include_bonded) bonded(m,s.x,box,out);
    if(active) active->clear();
    auto record=[&](int i,int j) {
        ++out.pairs;
        if(active) active->push_back((uint64_t(i)<<32)|uint32_t(j));
    };
    using Clock=std::chrono::steady_clock;
    if(!brute_force && needs_rebuild(s)) {
        auto start=Clock::now();
        if(fast) {
            fast->build(s,skin);
            base=s.x;
            last_box=s.box;
            ++builds;
        } else rebuild(s,box);
        build_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    }
    auto begin_pairs=Clock::now();
    auto visit=[&](auto ordinary) {
        if(brute_force) {
            for(int i=0;i<m.size();++i) for(int j=i+1;j<m.size();++j)
                if(!excluded(m,i,j)) ordinary(i,j);
        } else {
            for(auto a:list) ordinary(a.i,a.j);
        }
    };
    if(fast && !brute_force) {
        out.full=full;
        fast->compute(s,out,active);
    } else if(precision!=Precision::FP64) {
        const auto l=s.box;
        const float sx=l.x/pair::period,sy=l.y/pair::period,sz=l.z/pair::period;
        vector<pair::Fixed> xyz;
        xyz.reserve(m.size());
        for(auto x:s.x) xyz.push_back({pair::encode(x.x,l.x),pair::encode(x.y,l.y),pair::encode(x.z,l.z)});
        struct Force {float x,y,z;};
        vector<Force> forces(m.size());
        auto interact=[&](int i,int j,bool correction) {
            auto a=xyz[i],b=xyz[j];
            float x=pair::delta(a.x,b.x,sx),y=pair::delta(a.y,b.y,sy),z=pair::delta(a.z,b.z,sz);
            float r2=x*x+y*y+z*z;
            if(!correction) {
                if(!disable_guard && precision==Precision::Fixed32Guarded && pair::near_cutoff(r2)) {
                    ++out.guarded_pairs;
                    if(!pair::inside_ticks(a,b,l.x,l.y,l.z)) return;
                } else if(r2>=float(rc*rc)) return;
            }
            if(!correction && r2==0) throw std::runtime_error("overlap on fixed-point grid");
            auto lj=m.lj(i,j);
            auto p=pair::terms<false>(r2,float(m.atoms[i].q),float(m.atoms[j].q),
                               float(lj.c6),float(lj.c12),correction);
            if(!correction) record(i,j);
            float fx=p.scale*x,fy=p.scale*y,fz=p.scale*z;
            forces[i].x+=fx; forces[i].y+=fy; forces[i].z+=fz;
            forces[j].x-=fx; forces[j].y-=fy; forces[j].z-=fz;
            // Reductions are double, retaining the per-pair FP32 rounding.
            out.energy[VDW]+=p.lj;
            out.energy[RF]+=p.rf;
            add_outer(out.virial,{x,y,z},{fx,fy,fz});
        };
        visit([&](int i,int j){interact(i,j,false);});
        for(auto [i,j]:m.excluded)
            if(m.atoms[i].q*m.atoms[j].q!=0) interact(i,j,true);
        for(int i=0;i<m.size();++i) {
            auto f=forces[i];
            out.f[i]+=Vec{f.x,f.y,f.z};
            float q=float(m.atoms[i].q);
            out.energy[RF]-=float(0.5*coulomb*crf)*q*q;
        }
    } else {
        constexpr double uc=1/(rc*rc*rc*rc*rc*rc);
        auto ordinary=[&](int i,int j) {
            Vec d=box.image(s.x[i]-s.x[j]);
            double r2=norm2(d);
            if(r2>=rc*rc) return;
            if(r2==0) throw std::runtime_error("overlap between non-excluded beads");
            record(i,j);
            const LJ& p=m.lj(i,j);
            double t=1/r2,u=t*t*t;
            out.energy[VDW]+=(u-uc)*(p.c12*(u+uc)-p.c6);
            double scale=6*t*u*(2*p.c12*u-p.c6);
            double qq=coulomb*m.atoms[i].q*m.atoms[j].q;
            if(qq!=0) {
                double invr=std::sqrt(t);
                out.energy[RF]+=qq*(invr+krf*r2-crf);
                scale+=qq*(invr*t-2*krf);
            }
            pair_force(out,i,j,d,scale);
        };
        visit(ordinary);
        // Reaction field remains on excluded pairs. Self energy has half weight.
        for(const Atom& a:m.atoms) out.energy[RF]-=0.5*coulomb*a.q*a.q*crf;
        for(auto [i,j]:m.excluded) {
            double qq=coulomb*m.atoms[i].q*m.atoms[j].q;
            if(qq==0) continue;
            Vec d=box.image(s.x[i]-s.x[j]);
            out.energy[RF]+=qq*(krf*norm2(d)-crf);
            pair_force(out,i,j,d,-2*krf*qq);
        }
    }
    nonbonded_seconds+=std::chrono::duration<double>(Clock::now()-begin_pairs).count();
    spread_forces(m,out.f);
    if(out.full && !std::isfinite(out.potential())) throw std::runtime_error("non-finite potential");
    for(Vec f:out.f) if(!finite(f)) throw std::runtime_error("non-finite force");
    return out;
}
}
