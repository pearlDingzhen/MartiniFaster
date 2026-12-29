#include "model.hpp"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace mf {
namespace {
using Row=vector<string>;
using Sections=std::unordered_map<string,vector<Row>>;
void require(bool ok, const string& message) {
    if(!ok) throw std::runtime_error(message);
}
int integer(const string& s) {
    size_t n=0;
    int i=std::stoi(s,&n);
    require(n==s.size(),"invalid integer "+s);
    return i;
}
double number(const string& s) {
    size_t n=0;
    double x=std::stod(s,&n);
    require(std::isfinite(x) && s.find_first_not_of(" \t\r",n)==string::npos,"invalid value "+s);
    return x;
}
struct Type {int id; double mass;};
struct Parser {
    string section, molecule;
    std::unordered_map<string,Type> types;
    vector<LJ> full;
    std::unordered_map<string,Sections> definitions;
    vector<Row> molecules;
    bool defaults=false;

    void parse(const Path& file,int depth=0) {
        require(depth<=12,"include nesting exceeds 12");
        std::ifstream in(file);
        require(bool(in),"cannot read "+file.string());
        vector<bool> active{true};
        int line=0;
        try {
            for(string raw;std::getline(in,raw);) {
                ++line;
                raw=raw.substr(0,raw.find(';'));
                std::istringstream row(raw);
                string first;
                if(!(row>>first)) continue;
                if(first=="#ifdef" || first=="#ifndef") {
                    string macro; row>>macro;
                    require(!macro.empty(),"empty conditional");
                    // This reader always uses an empty define set.
                    active.push_back(active.back() && first=="#ifndef");
                    continue;
                }
                if(first=="#else") {
                    require(active.size()>1,"unexpected else");
                    active.back()=active[active.size()-2] && !active.back();
                    continue;
                }
                if(first=="#endif") {
                    require(active.size()>1,"unexpected endif");
                    active.pop_back(); continue;
                }
                if(!active.back()) continue;
                if(first=="#include") {
                    string path; row>>std::quoted(path);
                    require(!path.empty(),"missing include path");
                    parse(file.parent_path()/path,depth+1); continue;
                }
                require(first[0]!='#',"unsupported directive "+first);
                if(first[0]=='[') {
                    auto end=raw.find(']');
                    require(end!=string::npos,"invalid section");
                    auto start=raw.find('[')+1;
                    section=raw.substr(start,end-start);
                    section.erase(std::remove_if(section.begin(),section.end(),
                        [](unsigned char c){return std::isspace(c);}),section.end());
                    if(section=="system"||section=="molecules"||section=="moleculetype")
                        molecule.clear();
                    continue;
                }
                if(section=="nonbond_params") {
                    string second; int fn; double sigma,eps;
                    require(bool(row>>second>>fn>>sigma>>eps) && fn==1 && sigma>0 &&
                            eps>=0 && std::isfinite(sigma+eps),"invalid LJ parameters");
                    string extra; require(!(row>>extra),"unexpected LJ fields");
                    size_t n=types.size();
                    if(full.empty()) full.resize(n*n,{-1,-1});
                    int a=types.at(first).id, b=types.at(second).id;
                    double s6=std::pow(sigma,6);
                    full[a*n+b]=full[b*n+a]={4*eps*s6,4*eps*s6*s6};
                    continue;
                }
                Row r{first};
                for(string arg;row>>arg;) r.push_back(arg);
                if(section=="defaults") {
                    require(!defaults && r.size()==2 && first=="1" && r[1]=="2",
                            "expected explicit sigma/epsilon Martini defaults");
                    defaults=true;
                } else if(section=="atomtypes") {
                    require(full.empty() && r.size()==6 && r[3]=="A","invalid atom type");
                    require(types.emplace(first,Type{int(types.size()),number(r[1])}).second,
                            "duplicate type "+first);
                } else if(section=="moleculetype") {
                    require(r.size()==2 && !definitions.count(first),"duplicate or invalid molecule "+first);
                    molecule=first;
                    definitions[first][section].push_back(r);
                } else if(section=="molecules") {
                    require(r.size()==2,"invalid molecule count");
                    molecules.push_back(r);
                } else if(section!="system") {
                    require(!molecule.empty(),"unsupported global section "+section);
                    definitions[molecule][section].push_back(r);
                }
            }
            require(active.size()==1,"unterminated conditional");
        } catch(const std::exception& e) {
            throw std::runtime_error(file.string()+":"+std::to_string(line)+" "+e.what());
        }
    }

    Model expand() {
        require(defaults && !molecules.empty() && !full.empty(),"incomplete topology");
        Model m;
        std::unordered_map<string,int> active;
        for(auto& item:molecules) {
            const auto& name=item[0];
            int copies=integer(item[1]);
            require(copies>0 && definitions.count(name),"unknown or empty molecule "+name);
            auto& s=definitions.at(name);
            for(auto& entry:s) {
                static const std::unordered_set<string> allowed{"moleculetype","atoms","bonds",
                    "constraints","angles","dihedrals","exclusions","virtual_sitesn"};
                require(allowed.count(entry.first),"unsupported "+name+" section "+entry.first);
            }
            int depth=integer(s.at("moleculetype")[0][1]);
            require(depth==0 || depth==1,"only nrexcl 0 and 1 supported");
            const int n=int(s.at("atoms").size());
            for(int copy=0;copy<copies;++copy) {
                const int start=m.size();
                auto idx=[&](const string& t){
                    int a=integer(t);
                    require(a>0 && a<=n,"invalid atom in "+name);
                    return start+a-1;
                };
                for(auto& a:s.at("atoms")) {
                    require((a.size()==7 || a.size()==8) && idx(a[0])==m.size(),"invalid atom in "+name);
                    auto type=types.at(a[1]);
                    auto it=active.emplace(a[1],int(active.size()));
                    if(it.second) m.types.push_back(a[1]);
                    double mass=a.size()==8?number(a[7]):type.mass;
                    require(mass>=0,"negative mass");
                    m.atoms.push_back({it.first->second,mass,number(a[6])});
                    m.atom_names.push_back(a[4]);
                }
                for(auto& b:s["bonds"]) {
                    require(b.size()==5 && b[2]=="1","unsupported bond");
                    int i=idx(b[0]),j=idx(b[1]);
                    m.bonds.push_back({i,j,number(b[3]),number(b[4])});
                    if(depth) m.excluded.push_back({i,j});
                }
                for(auto& b:s["constraints"]) {
                    require(b.size()==4 && b[2]=="1","unsupported constraint");
                    int i=idx(b[0]),j=idx(b[1]);
                    require(number(b[3])>0 && m.atoms[i].mass>0 && m.atoms[j].mass>0 && i!=j,
                            "invalid constrained pair");
                    m.constraints.push_back({i,j,number(b[3])});
                    if(depth) m.excluded.push_back({i,j});
                }
                for(auto& a:s["angles"]) {
                    require(a.size()==6 && (a[3]=="2"||a[3]=="10"),"unsupported angle");
                    m.angles.push_back({idx(a[0]),idx(a[1]),idx(a[2]),a[3]=="10",
                                        std::cos(number(a[4])*pi/180.),number(a[5])});
                }
                for(auto& d:s["dihedrals"]) {
                    require((d.size()==8 && d[4]=="1" && integer(d[7])>0) ||
                            (d.size()==7 && d[4]=="2"),"unsupported dihedral");
                    m.dihedrals.push_back({idx(d[0]),idx(d[1]),idx(d[2]),idx(d[3]),
                        d.size()==8?integer(d[7]):0,number(d[5])*pi/180.,number(d[6])});
                }
                for(auto& e:s["exclusions"]) {
                    require(e.size()>=2,"empty exclusions");
                    for(size_t j=1;j<e.size();++j) m.excluded.push_back({idx(e[0]),idx(e[j])});
                }
                for(auto& v:s["virtual_sitesn"]) {
                    require(v.size()==6 && v[1]=="2","only four-parent center of mass supported");
                    Site a{idx(v[0]),{},{}};
                    double sum=0;
                    for(int k=0;k<4;k++) {
                        a.parent[k]=idx(v[k+2]);
                        a.weight[k]=m.atoms[a.parent[k]].mass;
                        require(a.weight[k]>0,"site needs massive parents");
                        sum+=a.weight[k];
                    }
                    for(auto& w:a.weight) w/=sum;
                    m.sites.push_back(a);
                }
            }
        }
        vector<bool> is_site(m.size());
        for(auto& s:m.sites) {
            require(!is_site[s.i] && m.atoms[s.i].mass==0,"invalid virtual site");
            is_site[s.i]=true;
        }
        for(int i=0;i<m.size();++i)
            require(m.atoms[i].mass>0 || is_site[i],"unassigned zero mass");
        for(auto& a:m.types) for(auto& b:m.types) {
            LJ p=full.at(types.at(a).id*types.size()+types.at(b).id);
            require(p.c6>=0 && p.c12>=0,"missing explicit pair "+a+" "+b);
            m.table.push_back(p);
        }
        m.build_exclusions();
        return m;
    }
};
}

Model read_topology(const Path& file) {
    Parser parser;
    parser.parse(file);
    return parser.expand();
}

void Model::build_exclusions() {
    excluded_by_first.assign(atoms.size(),{});
    for(auto [i,j]:excluded) {
        if(i==j) continue;
        if(i>j) std::swap(i,j);
        excluded_by_first.at(i).push_back(j);
    }
    excluded.clear();
    for(int i=0;i<size();++i) {
        auto& js=excluded_by_first[i];
        std::sort(js.begin(),js.end());
        js.erase(std::unique(js.begin(),js.end()),js.end());
        for(int j:js) excluded.push_back({i,j});
    }
}

State read_gro(const Path& file,const Model& model) {
    std::ifstream in(file);
    string row;
    require(bool(std::getline(in,row)) && bool(std::getline(in,row)) &&
            number(row)==model.size(),"GRO count mismatch or missing file "+file.string());
    State s;
    int width=0;
    for(int i=0;i<model.size();++i) {
        require(bool(std::getline(in,row)) && row.size()>=44,"truncated GRO");
        string name=row.substr(10,5);
        name.erase(std::remove_if(name.begin(),name.end(),
                   [](unsigned char c){return std::isspace(c);}),name.end());
        if(!model.atom_names.empty())
            require(name==model.atom_names.at(i),"GRO atom name mismatch at "+
                    std::to_string(i+1)+", got "+name+", expected "+model.atom_names.at(i));
        if(i==0) {
            auto first=row.find('.',20),second=row.find('.',first+1);
            require(first!=string::npos && second!=string::npos,"missing GRO decimals");
            width=int(second-first);
            require(width>=8 && width<=30,"unsupported GRO field width");
            s.has_velocity=row.find_first_not_of(" \r\t",20+3*width)!=string::npos;
        }
        auto fields=s.has_velocity?6:3;
        require(row.size()>=size_t(20+fields*width) &&
                row.find_first_not_of(" \r\t",20+fields*width)==string::npos,"invalid GRO row");
        Vec x,v;
        for(int k=0;k<3;k++) {
            x[k]=number(row.substr(20+k*width,width));
            if(s.has_velocity) v[k]=number(row.substr(20+(3+k)*width,width));
        }
        s.x.push_back(x);s.v.push_back(v);
    }
    require(bool(std::getline(in,row)),"no box");
    std::istringstream box(row);
    require(bool(box>>s.box.x>>s.box.y>>s.box.z) && finite(s.box),"invalid box");
    string field;
    int count=0;
    while(box>>field) {
        require(number(field)==0,"triclinic boxes not supported");
        ++count;
    }
    require(count==0||count==6,"invalid number of GRO box components");
    return s;
}

void write_gro(const Path& destination,const Path& source,const State& s) {
    // Carry original residue/atom labels. Extra decimals keep the SHAKE geometry.
    std::ifstream in(source);
    std::ofstream out(destination);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    string line;
    std::getline(in,line);
    std::getline(in,line);
    out<<"MartiniFaster, velocity at t - dt/2\n"<<s.x.size()<<'\n'<<std::fixed;
    for(size_t i=0;i<s.x.size();++i) {
        require(bool(std::getline(in,line)) && line.size()>=20,"missing atom label");
        out<<line.substr(0,20);
        for(int d=0;d<3;++d) {
            require(std::abs(s.x[i][d])<999.99,"coordinate does not fit GRO field");
            out<<std::setw(19)<<std::setprecision(14)<<s.x[i][d];
        }
        for(int d=0;d<3;++d) {
            require(std::abs(s.v[i][d])<99.99,"velocity does not fit GRO field");
            out<<std::setw(19)<<std::setprecision(15)<<s.v[i][d];
        }
        out<<'\n';
    }
    out<<' '<<s.box.x<<' '<<s.box.y<<' '<<s.box.z<<'\n';
}

void write_frame(const Path& path,const Model& m,const State& s,const Frame& f) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<"id\ttype\tx\ty\tz\tvx\tvy\tvz\tfx\tfy\tfz\n"<<std::setprecision(17);
    for(int i=0;i<m.size();++i) {
        out<<i+1<<'\t'<<m.types[m.atoms[i].type];
        for(Vec a:{s.x[i],s.v[i],f.f[i]}) out<<'\t'<<a.x<<'\t'<<a.y<<'\t'<<a.z;
        out<<'\n';
    }
}
}
