#pragma once
#include "model.hpp"

namespace mf {
// Spatial order is private to the short-range kernel. Bonded terms, SHAKE,
// output and thermostat groups retain the original topology indices.
class FastPairs {
    const Model& m;
    vector<vector<int>> excluded;
    vector<int> order,inverse,begin,js,type;
    vector<uint32_t> x,y,z;
    vector<float> fx,fy,fz,q,c6,c12;
    float sx=0,sy=0,sz=0;
    int stride;
    void pack(const State&);
    void ordinary(Frame&,vector<uint64_t>*);
    template<bool full> void evaluate_rows(Frame&,vector<uint64_t>*);
public:
    explicit FastPairs(const Model&);
    void build(const State&,double skin);
    void compute(const State&,Frame&,vector<uint64_t>*);
};
}
