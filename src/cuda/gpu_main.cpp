#include "gpu.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace mf;
using namespace mf::gpu;

namespace {
// Conservative experimental dispatch. Keep the stock Dawn implementation in
// the same executable for large trees, linked sites and non-validated regimes.
bool short_network(const Model& m,int water){
    if(!m.sites.empty() || m.constraints.empty() || m.constraints.size()>128 ||
       m.size()<8192 || m.size()>16384 || 10LL*water<9LL*m.size())return false;
    vector<int> parent(m.size()),size(m.size(),1),used(m.size(),0);
    for(int i=0;i<m.size();i++)parent[i]=i;
    auto root=[&](int i){while(parent[i]!=i)i=parent[i];return i;};
    for(auto e:m.constraints) {
        int i=e.i,j=e.j;
        int color=0;
        while(((used[i]|used[j])>>color)&1)++color;
        if(color>=3)return false;
        used[i]|=1<<color; used[j]|=1<<color;
        int a=root(i),b=root(j);
        if(a!=b){
            if(size[a]+size[b]>32)return false;
            parent[b]=a;size[a]+=size[b];
        }
    }
    return true;
}

string requested_shake="auto",chosen_shake="dawn";
string spark_request="auto",spark_path="off";
string selected_kernel="auto";
constexpr const char* usage=
 "mf_gpu --top TOP --gro GRO --out DIR [options]\n"
 "  --ndx NDX                 Protein/W_ION/POPC or Protein/non-Protein (default System)\n"
 "  --ensemble nve|nvt|npt    default semi-isotropic NPT\n"
 "  --steps N --warmup N      total 20 fs steps (default 0) and steps excluded from timing\n"
 "  --lanes 2|4|8|16|32     override automatic regular row width, split prefix uses 16\n"
 "  --shake-path auto|dawn|short    experimental network selection\n"
 "  --spark auto|off         experimental 32-lane water and direct LJ path\n"
 "  --kernel auto|small|cell|standard|overlap|clone\n"
 "  --relist N --skin NM      topology-based defaults for full lists\n"
 "  --tol REL                 default 1e-10 squared SHAKE error\n"
 "  --log-every N             thermodynamic interval (default 100)\n"
 "  --audit-every N           synchronized CPU checks (default 0)\n"
 "  --tc-period N             V-rescale interval in steps (default 10)\n"
 "  --tc-noise MODE           independent (default) or shared (diagnose bath correlations)\n"
 "  --barostat NAME           parrinello-rahman (default) or c-rescale under NPT\n"
 "  --pc-type TYPE            semiisotropic (default) or isotropic\n"
 "  --com-period N            remove linear momentum (default 100, NVE 0, 0 off)\n"
 "  --persistent auto|off     allow multi-step CUDA for small NVE and C-rescale cases (default auto)\n"
 "  --xtc-period N            write traj.xtc every N steps, precision 1000 (0 off)\n"
 "  --temperature K --tau-t PS --tau-p PS --pc-period N --seed N\n"
 "  Defaults 310 K, tau-t 1 ps, PR 12 ps / 2 steps, C-rescale 4 ps / 5 steps, seed 72931, 1 bar, 3e-4/bar.\n";
std::ofstream file(const Path& p) {
    std::ofstream f(p);
    f.exceptions(std::ios::failbit|std::ios::badbit);
    f<<std::setprecision(16);
    return f;
}
void save(const Options& o,const string& ensemble,const Groups& g,const Model& m,
          const State& s,const Report& r) {
    auto j=file(o.out/"summary.json");
    const auto& c=o.c;
    j<<"{\n  \"gpu\": \""<<r.name<<"\", \"sm\": "<<r.major*10+r.minor
     <<", \"cuda_driver\": "<<r.driver<<", \"atoms\": "<<m.size()
     <<", \"constraints\": "<<m.constraints.size()<<", \"sites\": "<<m.sites.size()
     <<", \"shake_path\": \""<<chosen_shake<<"\""
     <<", \"spark_path\": \""<<spark_path<<"\""
     <<", \"temperature_groups\": "<<g.names.size()
     <<", \"ensemble\": \""<<ensemble<<"\", \"steps\": "<<o.steps
     <<", \"warmup\": "<<o.warmup<<", \"dt_ps\": "<<dt<<",\n  \"lanes\": "<<o.lanes
     <<", \"overlap_prefix\": "<<r.prefix<<", \"solvent_rows\": "<<(r.solvent_rows?"true":"false")
     <<", \"overlap_bonded\": "<<(r.overlap_bonded?"true":"false")<<", \"graph_steps\": "<<r.graph_steps
     <<", \"fused_sites\": "<<(r.fused_sites?"true":"false")
     <<", \"kernel\": \"dawn-"<<selected_kernel<<"\", \"water_classes\": "<<r.water_classes<<", \"grouped_waters\": "<<r.grouped_waters
     <<", \"water_group_size\": "<<r.water_group_size<<", \"shake_guess_sweeps\": "<<r.shake_guess_sweeps
     <<", \"shuffle_constraints\": "<<(r.shuffle_constraints?"true":"false")
     <<", \"skin_nm\": "<<o.skin<<", \"seed\": "<<c.seed<<", \"log_every\": "<<o.log_every
     <<", \"audit_every\": "<<o.audit_every<<", \"tau_p_ps\": "<<c.tau_p
     <<", \"pc_period\": "<<c.pc_period<<", \"tau_t_ps\": "<<c.tau_t
     <<", \"tc_period\": "<<c.tc_period
     <<", \"tc_noise\": \""<<(o.shared_tc_noise?"shared":"independent")<<"\""
     <<", \"barostat\": \""<<(c.ensemble==Ensemble::NPT?barostat_name(c.barostat):"none")<<"\""
     <<", \"com_period\": "<<o.com_period<<", \"xtc_period\": "<<o.xtc_period
     <<", \"pc_type\": \""<<(o.isotropic?"isotropic":"semiisotropic")<<"\""
     <<", \"relist\": "<<((selected_kernel=="cell" || selected_kernel=="small")?0:o.relist)<<", \"recoveries\": "<<r.recoveries
     <<", \"discarded\": "<<r.discarded
     <<", \"target_K\": "<<c.temperature<<", \"tolerance\": "<<c.tolerance
     <<",\n  \"list_builds\": "<<r.builds<<", \"timed_builds\": "<<r.timed_builds
     <<", \"loop_seconds\": "<<r.seconds<<", \"cuda_interval_ms\": "<<r.device_ms;
    if(o.steps && !o.audit_every)
        j<<", \"us_step\": "<<r.seconds*1e6/(o.steps-o.warmup)
         <<", \"ns_day\": "<<1.728*(o.steps-o.warmup)/r.seconds;
    j<<",\n  \"potential_kj_mol\": "<<r.final_u<<", \"max_constraint_error\": "
     <<constraint_error(m,s)<<", \"box_nm\": ["<<s.box.x<<","<<s.box.y<<","<<s.box.z<<"]\n}\n";
    j.close();
    if(o.steps) {
        auto log=file(o.out/"energy.tsv");
        log<<"step\ttime_ps\tpotential\tkinetic\ttotal\ttemperature_K";
        for(const auto& name:g.names) log<<"\tT_"<<name;
        log<<"\tpressure_bar\tPxx\tPyy\tPzz\tLx\tLy\tLz\tbuilds\n";
        int i=0;
        for(auto row:r.log) {
            double t=2*row.kinetic/(kb*(g.total_dof-(o.com_period?3:0)));
            auto b=row.box,p=row.pressure,a=row.temperature;
            log<<i<<'\t'<<i*dt<<'\t'<<row.potential<<'\t'<<row.kinetic<<'\t'
               <<row.potential+row.kinetic<<'\t'<<t;
            for(size_t k=0;k<g.names.size();++k) log<<'\t'<<a[k];
            log<<'\t'<<(p.x+p.y+p.z)/3<<'\t'<<p.x<<'\t'<<p.y<<'\t'<<p.z
               <<'\t'<<b.x<<'\t'<<b.y<<'\t'<<b.z<<'\t'<<row.builds<<'\n';
            i+=o.log_every;
        }
    }
    if(!r.audits.empty()) {
        auto audit=file(o.out/"audit.tsv");
        audit<<"step\tdelta_U\tforce_relative_l2\tmax_force\tmax_W_diag\tpair_delta"
                "\tchanged_pairs\tmax_distance_from_cutoff_nm\tmax_dT\tmax_dP\tmax_dbox\tmax_constraint_after\n";
        for(auto row:r.audits) {
            audit<<row.step<<'\t'<<row.energy_error<<'\t'<<row.force_relative_l2<<'\t'
                 <<row.max_force<<'\t'<<row.max_diag<<'\t'<<row.count_delta
                 <<'\t'<<row.changed_pairs<<'\t'<<row.farthest;
            if(row.step<o.steps) audit<<'\t'<<row.temperature_error<<'\t'<<row.pressure_error
                                     <<'\t'<<row.box_error<<'\t'<<row.constraint_error;
            else audit<<"\t\t\t\t";
            audit<<'\n';
        }
    }
}
}
int main(int argc,char** argv) {
    try {
        if(argc==2 && string(argv[1])=="--help") {std::cout<<usage;return 0;}
        Path top,gro,ndx;
        Options o;
        auto& c=o.c;
        c.ensemble=Ensemble::NPT;
        c.pc_period=2;
        c.tc_period=10;
        bool explicit_com=false,explicit_lanes=false,skin_set=false,period_set=false;
        bool explicit_tau=false,explicit_pc=false;
        c.precision=Precision::Fast;
        string ensemble="npt";
        for(int i=1;i<argc;i+=2) {
            if(i+1>=argc) throw std::invalid_argument(usage);
            string key=argv[i],v=argv[i+1];
            size_t n=v.size();
            if(key=="--top") top=v;
            else if(key=="--gro") gro=v;
            else if(key=="--ndx") ndx=v;
            else if(key=="--out") o.out=v;
            else if(key=="--ensemble") {
                ensemble=v;
                if(v=="npt") c.ensemble=Ensemble::NPT;
                else if(v=="nvt") c.ensemble=Ensemble::NVT;
                else if(v=="nve") c.ensemble=Ensemble::NVE;
                else throw std::invalid_argument(usage);
            } else if(key=="--steps") o.steps=std::stoi(v,&n);
            else if(key=="--warmup") o.warmup=std::stoi(v,&n);
            else if(key=="--lanes") {o.lanes=std::stoi(v,&n);explicit_lanes=true;}
            else if(key=="--seed" && v.size() && v[0]!='-') c.seed=std::stoull(v,&n);
            else if(key=="--tol") c.tolerance=std::stod(v,&n);
            else if(key=="--temperature") c.temperature=std::stod(v,&n);
            else if(key=="--tau-t") c.tau_t=std::stod(v,&n);
            else if(key=="--barostat") c.barostat=parse_barostat(v);
            else if(key=="--tau-p") {c.tau_p=std::stod(v,&n);explicit_tau=true;}
            else if(key=="--pc-period") {c.pc_period=std::stoi(v,&n);explicit_pc=true;}
            else if(key=="--tc-period") c.tc_period=std::stoi(v,&n);
            else if(key=="--tc-noise") {
                if(v!="independent" && v!="shared") throw std::invalid_argument(usage);
                o.shared_tc_noise=v=="shared";
            }
            else if(key=="--pc-type") {
                if(v!="isotropic" && v!="semiisotropic") throw std::invalid_argument(usage);
                o.isotropic=v=="isotropic";
            }
            else if(key=="--com-period") {o.com_period=std::stoi(v,&n);explicit_com=true;}
            else if(key=="--persistent") {
                if(v!="auto" && v!="off") throw std::invalid_argument(usage);
                o.persistent=v=="auto";
            }
            else if(key=="--xtc-period") o.xtc_period=std::stoi(v,&n);
            else if(key=="--shake-path") {
                if(v!="auto"&&v!="short"&&v!="dawn")throw std::invalid_argument(usage);
                requested_shake=v;
            }
            else if(key=="--spark") {
                if(v!="auto"&&v!="off")throw std::invalid_argument(usage);
                spark_request=v;
            }
            else if(key=="--kernel") {
                if(v!="auto" && v!="small" && v!="cell" && v!="standard" && v!="overlap" && v!="clone")
                    throw std::invalid_argument("unknown kernel "+v);
                selected_kernel=v;
            }
            else if(key=="--relist") {o.relist=std::stoi(v,&n);period_set=true;}
            else if(key=="--skin") {o.skin=std::stod(v,&n);skin_set=true;}
            else if(key=="--log-every") o.log_every=std::stoi(v,&n);
            else if(key=="--audit-every") o.audit_every=std::stoi(v,&n);
            else throw std::invalid_argument("unknown option "+key);
            if(n!=v.size()) throw std::invalid_argument("invalid value for "+key);
        }
        if(c.barostat==Barostat::CRescale) {
            if(!explicit_tau) c.tau_p=4;
            if(!explicit_pc) c.pc_period=5;
        }
        if(!explicit_com && c.ensemble!=Ensemble::NVE) o.com_period=100;
        if(top.empty()||gro.empty()||o.out.empty()||o.steps<0||o.warmup<0||
           o.com_period<0||o.xtc_period<0||
           (o.steps?o.warmup>=o.steps:o.warmup!=0)||o.log_every<1||o.audit_every<0||c.tc_period<1||
           !(o.skin>=0 && o.skin<=1)||(o.lanes!=2 && o.lanes!=4 && o.lanes!=8 && o.lanes!=16 && o.lanes!=32))
            throw std::invalid_argument(usage);
        if(o.steps>std::numeric_limits<int>::max()-o.log_every)
            throw std::invalid_argument("steps and log interval exceed the single-segment counter range");
        auto m=read_topology(top);
        if(!explicit_lanes) {
            // Narrow regular rows can share SMs with the four-water
            // kernel. Retain wider lanes for short solute ranges.
            int water=0;
            for(const auto& a:m.atoms) if(m.types[a.type]=="W" && a.q==0 && a.mass>0) ++water;
            if(!m.constraints.empty()) o.lanes=8;
            if(m.size()>=8192 && water*10>=m.size() && water*10<=m.size()*9)
                o.lanes=2;
            else if(m.size()>=4096 && m.types.size()==1 && !m.bonds.empty())
                o.lanes=4;
            else if(m.size()<8192 && !m.bonds.empty() && m.constraints.empty())
                o.lanes=8;
        }
        auto s=read_gro(gro,m);
        if(o.steps && !s.has_velocity) throw std::invalid_argument("GRO velocities required");
        Dynamics validated(m,c,ndx);
        const auto& groups=validated.baths();
        if(o.shared_tc_noise && (c.ensemble==Ensemble::NVE || groups.names.size()<2))
            throw std::invalid_argument("shared noise requires multiple temperature groups");
        std::filesystem::create_directories(o.out);
        if(!std::filesystem::is_empty(o.out)) throw std::invalid_argument("output directory must be empty");
        if(o.relist<1 || o.relist>128) throw std::invalid_argument("--relist 1..128");
        const bool simple=m.sites.empty() && m.constraints.empty();
        bool clone=!m.sites.empty();
        for(const auto& node:m.sites) {
            for(int k=0;k<4;k++) clone &= node.parent[k]==node.parent[0] && node.weight[k]==.25;
        }
        int water_count=0;
        for(const auto& a:m.atoms)
            if(a.mass>0 && !a.q && m.types[a.type]=="W") ++water_count;
        if(selected_kernel=="auto") {
            const bool occupancy_ok=simple && o.persistent && !period_set && !skin_set &&
               m.size()>=2048 && m.size()<=12288 && cell_fits(m,groups,o);
            if(occupancy_ok) selected_kernel="cell";
            else if(simple && m.size()<=4096 && o.persistent && !period_set) selected_kernel="small";
            else if(clone) selected_kernel="clone";
            else if(m.size()>=8192 && (simple || 10LL*water_count>=m.size()))
                selected_kernel="overlap";
            else selected_kernel="standard";
        }
        bool short_system=selected_kernel=="cell" || selected_kernel=="small";
        if(short_system && (!o.persistent || !simple || period_set)) throw std::invalid_argument("small/cell require unconstrained topology, persistent auto and implicit list interval");
        if(selected_kernel=="cell" && (skin_set || !cell_fits(m,groups,o))) throw std::invalid_argument("cell requires automatic skin and a compatible grid");
        if(selected_kernel=="clone" && !clone) throw std::invalid_argument("clone requires single-parent sites");
        if(!short_system) {
            o.persistent=false;
            const bool short_list=selected_kernel=="overlap" ||
                (selected_kernel=="clone" && 10LL*water_count>9LL*m.size());
            if(!period_set)o.relist=short_list?10:12;
            if(!skin_set)o.skin=short_list?0.165:.205;
        }
        bool eligible=selected_kernel=="overlap" && short_network(m,water_count);
        if(requested_shake=="short" && !eligible) throw std::invalid_argument("unsupported short topology");
        if(eligible && requested_shake!="dawn")chosen_shake="short";
        // Keep Hinge's short-network route and Dawn's other backends.
        // Reuse the existing 2-lane regime for mixed systems with a direct matrix.
        if(spark_request=="auto" && chosen_shake!="short" && selected_kernel=="overlap"
            && m.size()>=8192 && o.lanes==2 && m.types.size()<=32
            && 10LL*water_count>=m.size() && 10LL*water_count<=9LL*m.size())
            spark_path="gexact_clean";
        auto run=spark_path!="off"?spark_run(m,s,groups,o):
                 chosen_shake=="short"?short_run(m,s,groups,o):
                 selected_kernel=="small"?small_run(m,s,groups,o):
                 selected_kernel=="cell"?cell_run(m,s,groups,o):
                 selected_kernel=="overlap"?overlap_run(m,s,groups,o):
                 selected_kernel=="clone"?clone_run(m,s,groups,o):standard_run(m,s,groups,o);
        if(o.steps) write_gro(o.out/"final.gro",gro,s);
        save(o,ensemble,groups,m,s,run);
        std::cout<<run.name<<" steps="<<o.steps<<" list_builds="<<run.builds
                 <<" U="<<std::setprecision(12)<<run.final_u<<" loop_s="<<run.seconds;
        if(o.steps && !o.audit_every) std::cout<<" ns_day="<<1.728*(o.steps-o.warmup)/run.seconds;
        std::cout<<'\n';
    } catch(const std::exception& e) {
        std::cerr<<"mf_gpu: "<<e.what()<<'\n';return 1;
    }
}
