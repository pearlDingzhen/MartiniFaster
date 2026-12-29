#include "ensemble.hpp"
#include "pair.hpp"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace mf {
namespace {
constexpr double bar=16.60539067173847;
void require(bool ok,const string& message) {
    if(!ok) throw std::runtime_error(message);
}
string upper(string s) {
    for(char& c:s) c=char(std::toupper(static_cast<unsigned char>(c)));
    return s;
}
struct Kinetic {
    vector<double> energy;
    Vec diagonal;
};
Kinetic half_step(const Model& m,const Groups& groups,const State& s) {
    Kinetic result{vector<double>(groups.names.size()),{}};
    for(int i=0;i<m.size();++i) {
        Vec v=s.v[i];
        double half=0.5*m.atoms[i].mass;
        result.energy[groups.index[i]]+=half*norm2(v);
        for(int d=0;d<3;++d) result.diagonal[d]+=half*v[d]*v[d];
    }
    return result;
}

// Detect an accidentally mismatched GRO or thermostat mapping on continuation.
string history_header(const Path& gro,const Conditions& c,const Groups& groups) {
    std::ifstream in(gro,std::ios::binary);
    require(bool(in),"cannot read continuation GRO");
    uint64_t check=14695981039346656037ULL;
    auto mix=[&](uint64_t value) {check=(check^value)*1099511628211ULL;};
    for(char ch;in.get(ch);) mix(static_cast<unsigned char>(ch));
    require(in.eof(),"failed reading continuation GRO");
    for(int g:groups.index) mix(g);
    for(int d:groups.dof) mix(d);
    std::ostringstream fields;
    fields<<std::setprecision(17)<<"MF_BATHS_1 "<<check<<' '<<int(c.ensemble)<<' '<<int(c.precision)
          <<' '<<dt<<' '<<c.seed<<' '<<c.temperature<<' '<<c.tau_t<<' '<<c.tau_p<<' '
          <<c.pressure_xy<<' '<<c.pressure_z<<' '<<c.compress_xy<<' '<<c.compress_z
          <<' '<<c.pc_period<<' '<<c.tolerance;
    // Keep legacy PR checkpoints readable with their original schedule.
    if(c.barostat!=Barostat::ParrinelloRahman || c.tc_period!=1)
        fields<<' '<<barostat_name(c.barostat)<<' '<<c.tc_period;
    return fields.str();
}
}

Groups temperature_groups(const Model& m,const Path& ndx) {
    Groups g;
    if(ndx.empty()) {
        g.names={"System"};
        g.index.assign(m.size(),0);
    } else {
        g.names={"Protein","W_ION","POPC"};
        g.index.assign(m.size(),-1);
        std::ifstream in(ndx);
        require(bool(in),"cannot open "+ndx.string());
        // A standard index can also contain non-Protein alongside the membrane
        // groups. Prefer the explicit membrane groups whenever they are present.
        bool solvent=false,membrane=false;
        for(string row;std::getline(in,row);) {
            row=row.substr(0,row.find(';'));
            row.erase(std::remove_if(row.begin(),row.end(),
                [](unsigned char c){return std::isspace(c);}),row.end());
            if(row.empty() || row[0]!='[') continue;
            if(upper(row)=="[NON-PROTEIN]") solvent=true;
            if(upper(row)=="[POPC]" || upper(row)=="[W_ION]") membrane=true;
        }
        in.clear();in.seekg(0);
        if(solvent && !membrane) g.names={"Protein","non-Protein"};
        int current=-1;
        for(string row;std::getline(in,row);) {
            row=row.substr(0,row.find(';'));
            auto first=row.find_first_not_of(" \t\r");
            if(first==string::npos) continue;
            if(row[first]=='[') {
                auto end=row.find(']',first+1);
                require(end!=string::npos,"invalid NDX header");
                string name=row.substr(first+1,end-first-1);
                name.erase(std::remove_if(name.begin(),name.end(),
                    [](unsigned char c){return std::isspace(c);}),name.end());
                current=-1;
                for(size_t n=0;n<g.names.size();++n) if(upper(name)==upper(g.names[n])) current=int(n);
            } else if(current>=0) {
                std::istringstream ids(row);
                for(string token;ids>>token;) {
                    size_t used;
                    int id=std::stoi(token,&used);
                    require(used==token.size() && id>=1 && id<=m.size(),"invalid NDX id "+token);
                    require(g.index[id-1]<0,"overlapping temperature groups at "+token);
                    g.index[id-1]=current;
                }
            }
        }
        require(std::find(g.index.begin(),g.index.end(),-1)==g.index.end(),
                "temperature groups must cover all atoms");
    }
    g.dof.assign(g.names.size(),0);
    for(int i=0;i<m.size();++i) if(m.atoms[i].mass>0) g.dof[g.index[i]]+=3;
    for(auto c:m.constraints) {
        require(g.index[c.i]==g.index[c.j],"constraint crosses temperature groups");
        --g.dof[g.index[c.i]];
    }
    for(auto site:m.sites) for(int i:site.parent)
        require(g.index[i]==g.index[site.i],"virtual site crosses temperature groups");
    for(int n:g.dof) require(n>0,"empty temperature group or invalid degrees of freedom");
    g.total_dof=std::accumulate(g.dof.begin(),g.dof.end(),0);
    return g;
}

// Exact stochastic velocity rescaling of the incoming half-step kinetic
// energy. Each bath has independent normal and chi-squared draws.
double rescale_factor(double kinetic,int dof,double target,double tau,std::mt19937_64& rng) {
    require(kinetic>0 && dof>0 && target>0 && tau>0,"invalid kinetic energy or thermostat");
    double decay=std::exp(-dt/tau);
    double variance=-std::expm1(-dt/tau)*kb*target*0.5;
    double gaussian=std::normal_distribution<double>()(rng);
    double chi=dof>1?std::chi_squared_distribution<double>(dof-1)(rng):0.;
    double radial=std::sqrt(decay*kinetic)+std::sqrt(variance)*gaussian;
    return std::copysign(std::sqrt((radial*radial+variance*chi)/kinetic),radial);
}

// Orthorhombic semi-isotropic Parrinello-Rahman. Project the two in-plane
// accelerations onto a common fractional change of Lx and Ly. P is in bar.
Vec box_acceleration(const Conditions& c,Vec l,Vec p) {
    double volume=l.x*l.y*l.z;
    double k=volume*4*pi*pi/(3*c.tau_p*c.tau_p*std::max({l.x,l.y,l.z}));
    double xy=0.5*k*c.compress_xy*((p.x-c.pressure_xy)/(l.x*l.x)+
                                   (p.y-c.pressure_xy)/(l.y*l.y));
    return {xy*l.x,xy*l.y,k*c.compress_z*(p.z-c.pressure_z)/l.z};
}

Barostat parse_barostat(const string& key) {
    if(key=="c-rescale") return Barostat::CRescale;
    if(key=="parrinello-rahman") return Barostat::ParrinelloRahman;
    throw std::invalid_argument("expected c-rescale or parrinello-rahman");
}
Vec pressure_noise(std::mt19937_64& rng) {
    std::normal_distribution<double> normal;
    return {normal(rng),normal(rng),0};
}
// Stochastic cell rescaling, in log volume or (log area, log height).
// Bernetti & Bussi, JCP 153, 114107 (2020). Pressure in bar, volume in nm^3.
Vec crescale_factors(const Conditions& c,Vec l,Vec p,Vec noise,bool isotropic) {
    double thermal=kb*c.temperature*bar/(l.x*l.y*l.z);
    double k=c.compress_xy*(dt*c.pc_period)/c.tau_p;
    if(isotropic) {
        double dv=k*((p.x+p.y+p.z)/3-c.pressure_xy)+std::sqrt(2*k*thermal)*noise.x;
        double mu=std::exp(dv/3);
        return {mu,mu,mu};
    }
    double kz=c.compress_z*(dt*c.pc_period)/c.tau_p;
    double da=2*k/3*((p.x+p.y)/2-c.pressure_xy)+std::sqrt(4*k*thermal/3)*noise.x;
    double dz=kz/3*(p.z-c.pressure_z)+std::sqrt(2*kz*thermal/3)*noise.y;
    double xy=std::exp(da/2);
    return {xy,xy,std::exp(dz)};
}

// Keep an unwrapped image for bonded terms and file output. Decoding the
// integer grid here discards all sub-tick position information between steps.
void quantize_positions(const Model& m,State& s) {
    for(int i=0;i<m.size();++i) if(m.atoms[i].mass>0) for(int d=0;d<3;++d) {
        double scaled=s.x[i][d]/s.box[d]*pair::period;
        if(!std::isfinite(scaled) || std::abs(scaled)>=0x1p52)
            throw std::runtime_error("position exceeds fixed-point image range");
        s.x[i][d]=std::round(scaled)*(s.box[d]/pair::period);
    }
    construct_sites(m,s);
}

Dynamics::Dynamics(const Model& m,const Conditions& c,const Path& ndx):
    model(m),config(c),groups(temperature_groups(m,ndx)),rng(c.seed),pressure_rng(pressure_seed(c.seed)) {
    require(c.tc_period>0 && (c.barostat==Barostat::ParrinelloRahman || c.ensemble==Ensemble::NPT),
            "invalid temperature interval or C-rescale without NPT");
    require(c.temperature>0 && c.tau_t>0 && c.tau_p>0 && c.pc_period>0 &&
            c.compress_xy>=0 && c.compress_z>=0 && c.tolerance>0 && c.tolerance<1 &&
            std::isfinite(c.temperature+c.tau_t+c.tau_p+c.pressure_xy+c.pressure_z+
                          c.compress_xy+c.compress_z),"invalid coupling parameters");
}

void Dynamics::save_history(const Path& history,const Path& gro) const {
    std::ofstream out(history);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<history_header(gro,config,groups)<<'\n'<<std::setprecision(17)<<step<<'\n';
    for(auto v:{previous_pressure,box_velocity}) out<<v.x<<' '<<v.y<<' '<<v.z<<'\n';
    out<<rng<<'\n';
    if(config.barostat==Barostat::CRescale) out<<pressure_rng<<'\n';
    out.close();
}

void Dynamics::load_history(const Path& history,const Path& gro) {
    std::ifstream in(history);
    string header;
    require(bool(std::getline(in,header)) && header==history_header(gro,config,groups),
            "missing or mismatched coupling history, GRO, groups or settings");
    Vec p,v;
    int64_t n;
    std::mt19937_64 saved;
    require(bool(in>>n>>p.x>>p.y>>p.z>>v.x>>v.y>>v.z>>saved) && finite(p) && finite(v) &&
            n>=0 && n<std::numeric_limits<int64_t>::max()-std::numeric_limits<int>::max(),
            "invalid coupling history");
    if(config.barostat==Barostat::CRescale)
        require(bool(in>>pressure_rng),"missing C-rescale random stream");
    in>>std::ws;
    require(in.eof(),"unexpected trailing coupling history data");
    step=n;
    previous_pressure=p;
    box_velocity=v;
    rng=saved;
}

Step Dynamics::integrate(State& s,const Frame& frame,const vector<double>* scales) {
    const auto& c=config;
    if(c.ensemble==Ensemble::NPT && step%c.pc_period==0 && !frame.full)
        throw std::logic_error("pressure update requires a virial from the preceding step");
    const auto old=half_step(model,groups,s);
    Step rec{};
    rec.box=s.box;
    rec.lambda.assign(groups.names.size(),1);
    rec.temperatures.resize(groups.names.size());
    if(scales) require(scales->size()==groups.names.size(),"incorrect number of bath scales");
    if(c.ensemble!=Ensemble::NVE && (scales || (step-1)%c.tc_period==0)) {
        for(size_t g=0;g<groups.names.size();++g) {
            double a=scales?(*scales)[g]:rescale_factor(old.energy[g],groups.dof[g],
                                                        c.temperature,c.tau_t/c.tc_period,rng);
            require(std::isfinite(a),"invalid thermostat factor");
            rec.lambda[g]=a;
            rec.heat+=old.energy[g]*(a*a-1);
        }
    }
    // PR uses the preceding pressure. C-rescale uses this step's pressure.
    bool couple=c.ensemble==Ensemble::NPT && c.barostat==Barostat::ParrinelloRahman &&
                step>0 && (step-1)%c.pc_period==0;
    bool stochastic=c.ensemble==Ensemble::NPT && c.barostat==Barostat::CRescale && step%c.pc_period==0;
    Vec drag{},new_box=s.box;
    if(couple) {
        double period=c.pc_period*dt;
        box_velocity+=box_acceleration(c,s.box,previous_pressure)*period;
        box_velocity.y=box_velocity.x*s.box.y/s.box.x;
        new_box+=box_velocity*period;
        for(int d=0;d<3;++d) {
            drag[d]=period*box_velocity[d]/s.box[d];
            require(std::isfinite(new_box[d]) && new_box[d]>2*rc && std::abs(drag[d])<0.01,
                    "unsafe pressure-coupling step, check starting state and tau-p");
        }
    }
    rec.box_velocity=box_velocity;
    VelocityUpdate scaling{groups.index,rec.lambda,drag};
    rec.integration=advance(model,s,frame,c.tolerance,c.ensemble==Ensemble::NVE?nullptr:&scaling);
    const auto next=half_step(model,groups,s);
    for(size_t g=0;g<groups.names.size();++g)
        rec.temperatures[g]=(old.energy[g]+next.energy[g])/(kb*groups.dof[g]);
    rec.temperature=2*rec.integration.kinetic/(kb*groups.total_dof);
    if(frame.full) {
        for(int k=0;k<9;++k) rec.virial[k]=frame.virial[k]+rec.integration.constraint_virial[k];
        double pressure_unit=bar/(s.box.x*s.box.y*s.box.z);
        for(int d=0;d<3;++d)
            rec.pressure[d]=(old.diagonal[d]+next.diagonal[d]+rec.virial[4*d])*pressure_unit;
        require(finite(rec.pressure),"non-finite pressure");
        // Only the pressure sampled for the next barostat kick belongs in
        // the checkpoint. Diagnostic output must not change restart state.
        if(c.ensemble==Ensemble::NPT && step%c.pc_period==0)
            previous_pressure=rec.pressure;
    }
    require(std::isfinite(rec.temperature),"non-finite temperature");
    if(stochastic) {
        Vec mu=crescale_factors(c,s.box,rec.pressure,pressure_noise(pressure_rng));
        for(int k=0;k<3;++k) {
            new_box[k]=s.box[k]*mu[k];
            require(std::abs(mu[k]-1)<0.01 && new_box[k]>2*rc,"unsafe C-rescale dilation");
            for(Vec& v:s.v) v[k]/=mu[k];
        }
    }
    if(couple || stochastic) {
        // SHAKE acts in the original box. The following affine dilation
        // changes bond lengths slightly until the next constraint projection.
        for(Vec& x:s.x) for(int d=0;d<3;++d) x[d]*=new_box[d]/s.box[d];
        s.box=new_box;
        construct_sites(model,s);
    }
    if(c.precision!=Precision::FP64) quantize_positions(model,s);
    rec.residual_after=constraint_error(model,s);
    ++step;
    return rec;
}
}
