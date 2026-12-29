#pragma once
#include "ensemble.hpp"
#include <cstdint>
namespace mf::gpu {
struct Options {
    Conditions c;
    int steps=0,warmup=0,log_every=100,audit_every=0,lanes=16;
    int com_period=0,xtc_period=0;
    bool isotropic=false,shared_tc_noise=false;
    int relist=14;
    double skin=0.24;
    bool persistent=true;
    Path out;
};
inline double bath_dof(const Groups& g,const Options& o,int k) {
    return g.dof[k]*(o.com_period ? 1.-3./g.total_dof : 1.);
}
struct Sample {
    double potential,kinetic;
    Vec temperature,pressure,box;
    // The device writes the entire record before the bulk host download.
    // Match the preceding doubles' alignment to avoid a trailing padding word.
    std::int64_t builds;
};
struct Audit {
    int step;
    double energy_error,force_relative_l2,max_force,max_diag;
    int64_t count_delta;
    int changed_pairs;
    double farthest;
    double temperature_error,pressure_error,box_error,constraint_error;
};
struct Report {
    int recoveries=0,discarded=0;
    string name;
    int major=0,minor=0,driver=0,builds=0,timed_builds=0;
    int prefix=0,graph_steps=0;
    int water_classes=0;
    int grouped_waters=0,water_group_size=0,shake_guess_sweeps=0;
    bool shuffle_constraints=false;
    bool solvent_rows=false,fused_sites=false,overlap_bonded=false;
    double seconds=0,device_ms=0,final_u=0;
    vector<Audit> audits;
    vector<Sample> log;
};

bool cell_fits(const Model&, const Groups&, const Options&);
Report small_run(const Model&, State&, const Groups&, const Options&);
Report cell_run(const Model&, State&, const Groups&, const Options&);
Report standard_run(const Model&, State&, const Groups&, const Options&);
Report overlap_run(const Model&, State&, const Groups&, const Options&);
Report spark_run(const Model&, State&, const Groups&, const Options&);
Report short_run(const Model&, State&, const Groups&, const Options&);
Report clone_run(const Model&, State&, const Groups&, const Options&);
}
