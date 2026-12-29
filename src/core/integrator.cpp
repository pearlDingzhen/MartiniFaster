#include "model.hpp"
#include <algorithm>
#include <stdexcept>

namespace mf {
double constraint_error(const Model& m,const State& s) {
    Box box(s.box);
    double worst=0;
    for(auto c:m.constraints) {
        double r2=norm2(box.image(s.x[c.i]-s.x[c.j]));
        worst=std::max(worst,std::abs(std::sqrt(r2)/c.length-1));
    }
    return worst;
}

// Constrained leap-frog. Input v is at t-dt/2. SHAKE projects new positions
// along the old bond directions, including the impulse in the new velocities.
StepStats advance(const Model& m,State& s,const Frame& frame,double tolerance,
                  const VelocityUpdate* update) {
    if(!(tolerance>0 && tolerance<1) || int(frame.f.size())!=m.size())
        throw std::invalid_argument("invalid SHAKE tolerance or force size");
    Box box(s.box);
    State next=s;
    StepStats stats;
    for(int i=0;i<m.size();++i) {
        double mass=m.atoms[i].mass;
        if(mass==0) continue;
        if(update) next.v[i]=s.v[i]*update->lambda[update->group[i]];
        next.v[i]+=frame.f[i]*(dt/mass);
        if(update) for(int k=0;k<3;++k) next.v[i][k]-=update->drag[k]*s.v[i][k];
        next.x[i]+=next.v[i]*dt;
    }
    vector<Vec> directions,arms;
    directions.reserve(m.constraints.size());
    arms.reserve(m.constraints.size());
    for(auto c:m.constraints) {
        Vec r=box.image(s.x[c.i]-s.x[c.j]);
        if(norm2(r)==0) throw std::runtime_error("zero-length constraint");
        directions.push_back(r);
        // Use the target length and old direction for the constraint
        // virial, including on the first step after a box dilation.
        arms.push_back(r*(c.length/std::sqrt(norm2(r))));
    }
    if(!directions.empty()) {
        for(int pass=1;pass<=1000;++pass) {
            bool converged=true;
            for(size_t n=0;n<m.constraints.size();++n) {
                auto [i,j,target]=m.constraints[n];
                Vec r=box.image(next.x[i]-next.x[j]);
                double error=target*target-norm2(r);
                if(std::abs(error)<=tolerance*target*target) continue;
                converged=false;
                Vec old=directions[n];
                double wi=1/m.atoms[i].mass, wj=1/m.atoms[j].mass;
                double overlap=dot(r,old);
                if(!(overlap>1e-12*target*target))
                    throw std::runtime_error("invalid SHAKE projection at constraint "+std::to_string(n));
                Vec impulse=old*(error/(2*(wi+wj)*overlap));
                next.x[i]+=impulse*wi;
                next.x[j]-=impulse*wj;
                add_outer(stats.constraint_virial,arms[n],impulse*(1/(dt*dt)));
            }
            if(converged) break;
            stats.iterations=pass;
            if(pass==1000) throw std::runtime_error("SHAKE did not converge");
        }
    }
    for(int i=0;i<m.size();++i) {
        if(!finite(next.x[i])) throw std::runtime_error("non-finite position after step");
        if(m.atoms[i].mass==0) continue;
        next.v[i]=(next.x[i]-s.x[i])*(1/dt);
        stats.kinetic+=0.25*m.atoms[i].mass*(norm2(s.v[i])+norm2(next.v[i]));
    }
    construct_sites(m,next);
    stats.residual=constraint_error(m,next);
    s=std::move(next);
    return stats;
}
}
