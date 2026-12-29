#include "ensemble.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>

using namespace mf;
namespace {
constexpr const char* usage =
    "martinifaster --top TOP --gro GRO --out DIR [options]\n"
    "  --steps N                  0 for a single frame (default), 20 fs per MD step\n"
    "  --ensemble nve|nvt|npt     default nve, NPT uses semi-isotropic pressure coupling\n"
    "  --ndx FILE                 Protein, W_ION and POPC baths (default one System bath)\n"
    "  --temperature K --tau-t ps V-rescale, defaults 310 and 1\n"
    "  --seed N                   RNG seed (default 72931)\n"
    "  --pressure-xy bar --pressure-z bar       defaults 1 and 1\n"
    "  --compress-xy 1/bar --compress-z 1/bar  defaults 0.0003 and 0.0003\n"
    "  --barostat NAME            parrinello-rahman (default) or c-rescale under NPT\n"
    "  --tc-period N              thermostat interval (CPU default 1)\n"
    "  --tau-p ps --pc-period N   defaults PR 12 ps / 5 steps, C-rescale 4 ps / 5 steps\n"
    "  --precision fp64|fixed32|fixed32-guarded|fast  default fp64\n"
    "  --fast                     shorthand for --precision fast\n"
    "  --log-every N              energy output interval (default 1)\n"
    "  --audit-every N            compare to fresh FP64 frames (0 disables)\n"
    "  --skin nm --tol relative   Verlet buffer and SHAKE squared-length tolerance\n"
    "  --resume coupling.state    continue with matching final.gro and settings\n";
struct Options {
    Path top,gro,output,ndx,resume;
    int steps=0, audit_every=0, log_every=1;
    double skin=0.25;
    Conditions c;
    string ensemble="nve",precision="fp64";
};
Options parse(int argc,char** argv) {
    Options o;
    bool explicit_tau=false;
    for(int i=1;i<argc;++i) {
        string key=argv[i];
        if(key=="--fast") {
            o.precision="fast";
            o.c.precision=Precision::Fast;
            continue;
        }
        if(i+1>=argc) throw std::invalid_argument("missing value for "+key);
        string v=argv[++i];
        size_t n=v.size();
        if(key=="--top") o.top=v;
        else if(key=="--gro") o.gro=v;
        else if(key=="--out") o.output=v;
        else if(key=="--ndx") o.ndx=v;
        else if(key=="--resume") o.resume=v;
        else if(key=="--ensemble") {
            o.ensemble=v;
            if(v=="nve") o.c.ensemble=Ensemble::NVE;
            else if(v=="nvt") o.c.ensemble=Ensemble::NVT;
            else if(v=="npt") o.c.ensemble=Ensemble::NPT;
            else throw std::invalid_argument("expected nve, nvt or npt");
        } else if(key=="--precision") {
            o.precision=v;
            if(v=="fp64") o.c.precision=Precision::FP64;
            else if(v=="fixed32") o.c.precision=Precision::Fixed32;
            else if(v=="fixed32-guarded") o.c.precision=Precision::Fixed32Guarded;
            else if(v=="fast") o.c.precision=Precision::Fast;
            else throw std::invalid_argument("expected fp64, fixed32, fixed32-guarded or fast");
        }
        else if(key=="--steps") o.steps=std::stoi(v,&n);
        else if(key=="--skin") o.skin=std::stod(v,&n);
        else if(key=="--tol") o.c.tolerance=std::stod(v,&n);
        else if(key=="--temperature") o.c.temperature=std::stod(v,&n);
        else if(key=="--tau-t") o.c.tau_t=std::stod(v,&n);
        else if(key=="--barostat") o.c.barostat=parse_barostat(v);
        else if(key=="--tc-period") o.c.tc_period=std::stoi(v,&n);
        else if(key=="--tau-p") {o.c.tau_p=std::stod(v,&n);explicit_tau=true;}
        else if(key=="--pressure-xy") o.c.pressure_xy=std::stod(v,&n);
        else if(key=="--pressure-z") o.c.pressure_z=std::stod(v,&n);
        else if(key=="--compress-xy") o.c.compress_xy=std::stod(v,&n);
        else if(key=="--compress-z") o.c.compress_z=std::stod(v,&n);
        else if(key=="--pc-period") o.c.pc_period=std::stoi(v,&n);
        else if(key=="--seed" && !v.empty() && v.front()!='-') o.c.seed=std::stoull(v,&n);
        else if(key=="--audit-every") o.audit_every=std::stoi(v,&n);
        else if(key=="--log-every") o.log_every=std::stoi(v,&n);
        else throw std::invalid_argument("unknown option "+key);
        if(n!=v.size()) throw std::invalid_argument("invalid value for "+key);
    }
    if(o.steps<0 || o.audit_every<0 || o.log_every<1 || o.top.empty() || o.gro.empty() || o.output.empty())
        throw std::invalid_argument(usage);
    if(o.c.barostat==Barostat::CRescale && !explicit_tau) o.c.tau_p=4;
    return o;
}

void audit_frame(std::ostream& out,int64_t step,Evaluator& reference,const Frame& f,const State& s,
                 vector<uint64_t>& active) {
    State copy=s;
    vector<uint64_t> gold,changed;
    auto exact=reference.evaluate(copy,false,true,&gold);
    std::sort(active.begin(),active.end());
    std::sort(gold.begin(),gold.end());
    std::set_symmetric_difference(active.begin(),active.end(),gold.begin(),gold.end(),
                                  std::back_inserter(changed));
    double boundary=0;
    for(auto key:changed) {
        auto dr=Box(s.box).image(s.x[key>>32]-s.x[uint32_t(key)]);
        boundary=std::max(boundary,std::abs(std::sqrt(norm2(dr))-rc));
    }
    if(boundary>2e-6) throw std::runtime_error("audit found a pair difference far from cutoff");
    double d2=0,ref2=0,max_force=0,max_vir=0;
    for(size_t i=0;i<f.f.size();++i) {
        Vec delta=f.f[i]-exact.f[i];
        d2+=norm2(delta);
        ref2+=norm2(exact.f[i]);
        for(int d=0;d<3;++d) max_force=std::max(max_force,std::abs(delta[d]));
    }
    for(int d=0;d<9;++d) max_vir=std::max(max_vir,std::abs(f.virial[d]-exact.virial[d]));
    out<<step<<'\t'<<f.potential()-exact.potential()<<'\t'<<std::sqrt(d2/(ref2?ref2:1))
       <<'\t'<<max_force<<'\t'<<max_vir<<'\t'<<int64_t(f.pairs)-int64_t(exact.pairs)
       <<'\t'<<changed.size()<<'\t'<<boundary<<'\n';
}

void write_summary(const Path& path,const Model& m,const Frame& frame,const State& s,
                   const Options& o,const Dynamics& dyn,const Evaluator& eval,int full_steps,double seconds) {
    const auto& groups=dyn.baths();
    std::ofstream out(path);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<std::setprecision(17)<<"{\n  \"atoms\": "<<m.size()<<", \"types\": "<<m.types.size()
       <<", \"bonds\": "<<m.bonds.size()<<", \"angles\": "<<m.angles.size()
       <<", \"dihedrals\": "<<m.dihedrals.size()<<",\n  \"constraints\": "<<m.constraints.size()
       <<", \"sites\": "<<m.sites.size()<<", \"exclusions\": "<<m.excluded.size()
       <<", \"pairs\": "<<frame.pairs<<",\n  \"energies_kj_mol\": {\n";
    for(int k=0;k<COUNT;k++) out<<"    \""<<names[k]<<"\": "<<frame.energy[k]<<",\n";
    out<<"    \"potential\": "<<frame.potential()<<"\n  },\n  \"force_virial_kj_mol\": [";
    for(int k=0;k<9;++k) out<<(k?", ":"")<<frame.virial[k];
    const auto& c=o.c;
    out<<"],\n  \"ensemble\": \""<<o.ensemble<<"\", \"precision\": \""<<o.precision
       <<"\", \"seed\": "<<c.seed<<",\n";
    if(c.precision==Precision::Fast) {
#ifdef __AVX512F__
        out<<"  \"fast_backend\": \"avx512f\",\n";
#else
        out<<"  \"fast_backend\": \"scalar\",\n";
#endif
    }
    out<<"  \"skin_nm\": "<<o.skin<<", \"group_dof\": {";
    for(size_t i=0;i<groups.names.size();++i)
        out<<(i?", ":"")<<"\""<<groups.names[i]<<"\": "<<groups.dof[i];
    out<<"},\n  \"box_nm\": ["<<s.box.x<<", "<<s.box.y<<", "<<s.box.z<<"],\n";
    if(c.ensemble!=Ensemble::NVE)
        out<<"  \"temperature_K\": "<<c.temperature<<", \"tau_t_ps\": "<<c.tau_t
           <<", \"tc_period\": "<<c.tc_period<<",\n";
    if(c.ensemble==Ensemble::NPT)
        out<<"  \"barostat\": \""<<barostat_name(c.barostat)<<"\", \"target_xy_z_bar\": ["<<c.pressure_xy<<", "<<c.pressure_z<<"], "
           <<"\"compressibility_per_bar\": ["<<c.compress_xy<<", "<<c.compress_z<<"], "
           <<"\"tau_p_ps\": "<<c.tau_p<<", \"pc_period\": "<<c.pc_period<<",\n";
    out<<"  \"max_relative_constraint_error\": "<<constraint_error(m,s)
       <<", \"steps\": "<<o.steps<<", \"end_step\": "<<dyn.completed()
       <<", \"dt_ps\": "<<dt<<", \"list_builds\": "<<eval.builds
       <<", \"log_every\": "<<o.log_every<<", \"full_force_steps\": "<<full_steps
       <<",\n  \"build_seconds\": "<<eval.build_seconds<<", \"nonbonded_seconds\": "<<eval.nonbonded_seconds
       <<", \"loop_seconds\": "<<seconds<<"\n}\n";
}
}

int main(int argc,char** argv) {
    try {
        if(argc==2 && string(argv[1])=="--help") {
            std::cout<<usage;
            return 0;
        }
        auto o=parse(argc,argv);
        auto m=read_topology(o.top);
        State s=read_gro(o.gro,m);
        if(o.steps && !s.has_velocity) throw std::runtime_error("dynamics requires GRO velocities");
        Dynamics dyn(m,o.c,o.ndx);
        if(!o.resume.empty()) dyn.load_history(o.resume,o.gro);
        Evaluator evaluate(m,o.skin,o.c.precision), reference(m,0);
        std::filesystem::create_directories(o.output);
        if(!std::filesystem::is_empty(o.output))
            throw std::runtime_error("choose an empty output directory");
        if(o.c.precision!=Precision::FP64) quantize_positions(m,s);
        vector<uint64_t> active;
        auto frame=evaluate.evaluate(s,false,true,o.audit_every?&active:nullptr);
        std::ofstream log,audit,raw_audit;
        auto sample_frame=[&]() {
            audit_frame(audit,dyn.completed(),reference,frame,s,active);
            if(raw_audit.is_open()) {
                State copy=s;
                // The only difference is the cutoff comparison. Retain the
                // cached list and its accumulation order on this same frame.
                auto baseline=evaluate.evaluate(copy,false,true,&active,true);
                audit_frame(raw_audit,dyn.completed(),reference,baseline,s,active);
            }
        };
        if(o.audit_every) {
            auto open=[&](std::ofstream& file,const Path& path) {
                file.open(path);
                file.exceptions(std::ios::failbit|std::ios::badbit);
                file<<"step\tdelta_U\tforce_relative_l2\tmax_force_component\tmax_W_component\tpair_count_delta"
                      "\tchanged_pairs\tmax_distance_from_cutoff_nm\n"<<std::setprecision(16);
            };
            open(audit,o.output/"audit.tsv");
            if(o.c.precision==Precision::Fixed32Guarded) open(raw_audit,o.output/"audit_raw.tsv");
            sample_frame();
        }
        if(o.steps) {
            log.open(o.output/"energy.tsv");
            log.exceptions(std::ios::failbit|std::ios::badbit);
            log<<"step\ttime_ps\tpotential\tkinetic\ttotal\ttemperature_K\tmax_constraint_after\tshake_iterations\tpairs\tbuilds"
                  "\tWxx\tWxy\tWxz\tWyx\tWyy\tWyz\tWzx\tWzy\tWzz\tpressure_bar"
                  "\tPxx\tPyy\tPzz\tLx\tLy\tLz\tbox_vx\tbox_vy\tbox_vz\tmax_constraint_shake\theat_kj_mol";
            for(auto& name:dyn.baths().names) log<<"\tT_"<<name<<"\tlambda_"<<name;
            if(o.c.precision==Precision::Fixed32Guarded) log<<"\tguarded_pairs";
            log<<'\n'<<std::setprecision(16);
        }
        auto start=std::chrono::steady_clock::now();
        evaluate.build_seconds=evaluate.nonbonded_seconds=0;
        int full_steps=0;
        for(int step=0;step<o.steps;step++) {
            auto current=dyn.completed();
            auto r=dyn.integrate(s,frame);
            const auto& stats=r.integration;
            if(current%o.log_every==0) {
                log<<current<<'\t'<<current*dt<<'\t'<<frame.potential()<<'\t'<<stats.kinetic
                   <<'\t'<<frame.potential()+stats.kinetic<<'\t'<<r.temperature
                   <<'\t'<<r.residual_after<<'\t'<<stats.iterations<<'\t'<<frame.pairs<<'\t'<<evaluate.builds;
                for(double w:r.virial) log<<'\t'<<w;
                log<<'\t'<<r.mean_pressure();
                for(Vec v:{r.pressure,r.box,r.box_velocity}) log<<'\t'<<v.x<<'\t'<<v.y<<'\t'<<v.z;
                log<<'\t'<<stats.residual<<'\t'<<r.heat;
                for(size_t g=0;g<r.lambda.size();++g) log<<'\t'<<r.temperatures[g]<<'\t'<<r.lambda[g];
                if(o.c.precision==Precision::Fixed32Guarded) log<<'\t'<<frame.guarded_pairs;
                log<<'\n';
            }
            bool sample=o.audit_every && (dyn.completed()%o.audit_every==0 || step+1==o.steps);
            bool pressure=o.c.ensemble==Ensemble::NPT && dyn.completed()%o.c.pc_period==0;
            bool full=sample || pressure || step+1==o.steps || dyn.completed()%o.log_every==0;
            frame=evaluate.evaluate(s,false,true,sample?&active:nullptr,false,full);
            full_steps+=frame.full;
            if(sample) sample_frame();
        }
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if(o.steps) log.close();
        if(o.audit_every) audit.close();
        if(raw_audit.is_open()) raw_audit.close();
        write_frame(o.output/"frame.tsv",m,s,frame);
        if(o.steps) {
            write_gro(o.output/"final.gro",o.gro,s);
            dyn.save_history(o.output/"coupling.state",o.output/"final.gro");
        }
        write_summary(o.output/"summary.json",m,frame,s,o,dyn,evaluate,full_steps,elapsed);
        std::cout<<std::setprecision(15)<<"atoms="<<m.size()<<" pairs="<<frame.pairs
                 <<" steps="<<o.steps<<" U_kJ_mol="<<frame.potential()
                 <<" list_builds="<<evaluate.builds<<" loop_s="<<elapsed<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"martinifaster: "<<e.what()<<'\n';
        return 1;
    }
}
