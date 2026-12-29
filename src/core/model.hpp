#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace mf {
using std::vector;
using std::string;
using Path = std::filesystem::path;
constexpr double pi = 3.14159265358979323846;
constexpr double kb = 0.00831446261815324; // kJ mol^-1 K^-1
constexpr double rc = 1.1;                // nm, epsilon_r=15, epsilon_rf=infinity
// CODATA 2018, converted to kJ nm mol^-1 e^-2 and divided by epsilon_r.
constexpr double coulomb = 1.602176634e-19*1.602176634e-19*6.02214076e23 /
                           (4*pi*8.8541878128e-12*1e-6*15);
constexpr double krf = 0.5/(rc*rc*rc);
constexpr double crf = 1.5/rc;
constexpr double dt = 0.020;              // ps

#ifdef __CUDACC__
#define MF_HD __host__ __device__
#else
#define MF_HD
#endif
struct Vec {
    double x=0, y=0, z=0;
    MF_HD Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    MF_HD Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    MF_HD Vec operator*(double a) const {return {x*a,y*a,z*a};}
    MF_HD Vec& operator+=(Vec b) {return *this=*this+b;}
    MF_HD Vec& operator-=(Vec b) {return *this=*this-b;}
    MF_HD double operator[](int d) const {return d==0?x:(d==1?y:z);}
    MF_HD double& operator[](int d) {return d==0?x:(d==1?y:z);}
};
MF_HD inline double dot(Vec a, Vec b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
MF_HD inline Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
MF_HD inline double norm2(Vec a) {return dot(a,a);}
inline bool finite(Vec p) {return std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z);}
struct Box {
    Vec length, inverse;
    MF_HD explicit Box(Vec l): length(l), inverse{1/l.x,1/l.y,1/l.z} {}
    MF_HD Vec image(Vec d) const {
        for(int k=0;k<3;++k) d[k]-=::nearbyint(d[k]*inverse[k])*length[k];
        return d;
    }
};
#undef MF_HD
using Tensor=std::array<double,9>;
inline void add_outer(Tensor& w,Vec r,Vec f) {
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) w[i*3+j]+=r[i]*f[j];
}

struct Atom {int type; double mass, q;};
struct LJ {double c6, c12;};
struct Pair {int i,j;};
struct Bond {int i,j; double length,k;};
struct Angle {int i,j,k; bool restricted; double cos0,stiff;};
struct Dihedral {int i,j,k,l; int mult; double phase,stiff;}; // 0 means harmonic improper
struct Constraint {int i,j; double length;};
struct Site {int i; std::array<int,4> parent; std::array<double,4> weight;};

struct Model {
    vector<Atom> atoms;
    vector<string> atom_names;
    vector<string> types;
    vector<LJ> table;
    vector<Bond> bonds;
    vector<Angle> angles;
    vector<Dihedral> dihedrals;
    vector<Constraint> constraints;
    vector<Site> sites;
    vector<Pair> excluded;
    vector<vector<int>> excluded_by_first;
    int size() const {return static_cast<int>(atoms.size());}
    void build_exclusions();
    const LJ& lj(int i,int j) const {
        return table[atoms[i].type*types.size()+atoms[j].type];
    }
};
struct State {
    Vec box;
    vector<Vec> x,v;
    bool has_velocity=true;
};
Model read_topology(const Path& file);
State read_gro(const Path& file,const Model& model);
void construct_sites(const Model&, State&);
void spread_forces(const Model&, vector<Vec>&);

enum Term {BOND, G96, REB, PROPER, IMPROPER, VDW, RF, COUNT};
constexpr const char* names[]={"bond","g96","reb","proper","improper","lj","rf"};
struct Frame {
    vector<Vec> f;
    std::array<double,COUNT> energy{};
    Tensor virial{}; // W_ab = sum r_a F_b with minimum images. No kinetic or constraint terms.
    std::uint64_t pairs=0,guarded_pairs=0;
    bool full=true;
    double potential() const;
};

enum class Precision { FP64, Fixed32, Fixed32Guarded, Fast };
class FastPairs;
class Evaluator {
    const Model& m;
    double skin;
    Precision precision;
    std::unique_ptr<FastPairs> fast;
    vector<Vec> base;
    Vec last_box{};
    vector<Pair> list;
    void rebuild(const State&,const Box&);
    bool needs_rebuild(const State&) const;
public:
    int builds=0;
    double build_seconds=0,nonbonded_seconds=0;
    explicit Evaluator(const Model& model,double buffer=0.25,Precision mode=Precision::FP64);
    ~Evaluator();
    Frame evaluate(State&,bool brute_force=false,bool include_bonded=true,
                   vector<uint64_t>* active=nullptr,bool disable_guard=false,bool full=true);
    const vector<Pair>& verlet_pairs() const;
};

struct VelocityUpdate {
    const vector<int>& group;
    const vector<double>& lambda;
    Vec drag;
};

struct StepStats {
    double kinetic=0, residual=0;
    int iterations=0;
    Tensor constraint_virial{};
};
StepStats advance(const Model&,State&,const Frame&,double tolerance=1e-10,
                  const VelocityUpdate* update=nullptr);
double constraint_error(const Model&,const State&);
void write_frame(const Path&,const Model&,const State&,const Frame&);
void write_gro(const Path& destination,const Path& source,const State&);
}
