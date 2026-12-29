#pragma once
#include "model.hpp"
#include <random>

namespace mf {
enum class Ensemble { NVE, NVT, NPT };
enum class Barostat { ParrinelloRahman, CRescale };
inline const char* barostat_name(Barostat kind) {
    return kind==Barostat::CRescale?"c-rescale":"parrinello-rahman";
}
Barostat parse_barostat(const string&);
struct Conditions {
    Ensemble ensemble=Ensemble::NVE;
    Barostat barostat=Barostat::ParrinelloRahman;
    Precision precision=Precision::FP64;
    double temperature=310, tau_t=1, tau_p=12, tolerance=1e-10;
    double pressure_xy=1, pressure_z=1, compress_xy=3e-4, compress_z=3e-4;
    int pc_period=5,tc_period=1;
    uint64_t seed=72931;
};
struct Groups {
    vector<string> names;
    vector<int> index,dof;
    int total_dof=0;
};
// With no index file, use a single System group.
Groups temperature_groups(const Model&,const Path& ndx={});
struct Step {
    StepStats integration;
    Vec box, box_velocity, pressure;
    Tensor virial;
    vector<double> temperatures,lambda;
    double temperature=0, residual_after=0, heat=0;
    double mean_pressure() const {return (pressure.x+pressure.y+pressure.z)/3;}
};

double rescale_factor(double kinetic,int dof,double target,double tau,std::mt19937_64&);
Vec box_acceleration(const Conditions&,Vec length,Vec pressure);
// Independent draws for the in-plane area and normal box length.
inline uint64_t pressure_seed(uint64_t seed) {return seed^0xba5e5ca1e423b779ULL;}
Vec pressure_noise(std::mt19937_64&);
Vec crescale_factors(const Conditions&,Vec length,Vec pressure,Vec noise,bool isotropic=false);
void quantize_positions(const Model&,State&);

class Dynamics {
    const Model& model;
    Conditions config;
    Groups groups;
    std::mt19937_64 rng,pressure_rng;
    int64_t step=0;
    Vec previous_pressure{},box_velocity{};
public:
    Dynamics(const Model&,const Conditions&,const Path& ndx={});
    const Groups& baths() const {return groups;}
    int64_t completed() const {return step;}
    void save_history(const Path& history,const Path& gro) const;
    void load_history(const Path& history,const Path& gro);
    // An external scale vector is used only by the deterministic reference test.
    Step integrate(State&,const Frame&,const vector<double>* scales=nullptr);
};
}
