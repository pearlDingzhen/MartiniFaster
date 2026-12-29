#include <cstring>
#include <array>
#include <cooperative_groups.h>
#include <fstream>
#include <cuda_runtime.h>
#include "gpu.hpp"
#include "xtc.hpp"
#include "pair.hpp"
#include <algorithm>
#include <chrono>
#include <map>
#include <numeric>
#include <stdexcept>

namespace mf::gpu {
namespace detail_short {
#include "gpu_pairs.cuh"
#include "gpu_bonded.cuh"
#include "shared/overlap_update.cuh"

void check(bool ok,const string& msg) {if(!ok) throw std::runtime_error(msg);}
void cuda_check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> void upload(T* ptr,const T* src,size_t n) {
    if(n) cuda_check(cudaMemcpy(ptr,src,n*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T> void download(T* dest,const T* src,size_t n) {
    if(n) cuda_check(cudaMemcpy(dest,src,n*sizeof(T),cudaMemcpyDeviceToHost));
}
template<class T> T get(const T* p) {T t;download(&t,p,1);return t;}
struct Arena {
    vector<void*> buffers;
    ~Arena() {for(auto p:buffers) cudaFree(p);}
    template<class T> T* alloc(size_t n) {
        if(n==0) return nullptr;
        T* p=nullptr;
        cuda_check(cudaMalloc(&p,n*sizeof(T)));
        buffers.push_back(p);
        return p;
    }
    template<class T> T* copy(const vector<T>& v) {
        T* p=alloc<T>(v.size());
        upload(p,v.data(),v.size());
        return p;
    }
};

template<int Width> Plane<Width> make_plane(Arena& a,int n,const Vec* src=nullptr) {
    int w=Width ? Width:32, m=((n+w-1)/w)*w;
    Plane<Width> p={a.alloc<double>(3*m),Width ? Width:m};
    if(src) {
        vector<double> h(3*m);
        for(int i=0;i<n;++i) for(int j=0;j<3;++j) h[p.address(i)+j*p.stride]=src[i][j];
        upload(p.ptr,h.data(),h.size());
    }
    return p;
}
template<int Width> void download(Vec* dest,Plane<Width> p,size_t n) {
    int w=Width ? Width:32, m=((int(n)+w-1)/w)*w;
    vector<double> h(3*m);
    download(h.data(),p.ptr,h.size());
    for(size_t i=0;i<n;++i) for(int j=0;j<3;++j) dest[i][j]=h[p.address(int(i))+j*p.stride];
}

struct Event {
    cudaEvent_t handle;
    Event(){cuda_check(cudaEventCreate(&handle));}
    ~Event(){cudaEventDestroy(handle);}
    void record(){cuda_check(cudaEventRecord(handle));}
};
int blocks(int n) {return (n+width-1)/width;}
void check_status(BoxState s) {
    static const char* reason[]={"ok","box too small for minimum image cutoff","invalid position",
        "cell overflow","neighbor row overflow","singular angle","invalid constraint",
        "SHAKE iteration limit","unsafe barostat step","non-finite temperature, energy or pressure",
        "inconsistent GPU active pair count","virtual site outside the guarded list",
        "grouped water neighbor row overflow"};
    if(s.error) throw std::runtime_error(s.error>0 && size_t(s.error)<std::size(reason)
                                        ?reason[s.error]:"unknown device status");
}

#include "shared/gpu_route.cuh"

// Only use the W kernel for one contiguous range of independent beads.
// If any assumption fails the whole system retains ordinary directed rows.
void configure_water(const Model& m,Data& d,Arena& a,const vector<unsigned char>& constrained,
                     const vector<vector<int>>& slots,const vector<vector<int>>& skip) {
    auto it=std::find(m.types.begin(),m.types.end(),"W");
    if(it==m.types.end()) return;
    int type=int(it-m.types.begin());
    int begin=d.n,end=0;
    for(int i=0;i<d.n;++i) if(m.atoms[i].type==type) {
        const auto& atom=m.atoms[i];
        if(atom.q!=0 || atom.mass<=0 || constrained[i] || !slots[i].empty() || !skip[i].empty()) return;
        if(begin==d.n) begin=i;
        else if(i!=end) return;
        end=i+1;
    }
    if(begin>=end) return;
    for(const auto& v:m.sites) {
        if(m.atoms[v.i].type==type) return;
        for(int i:v.parent) if(m.atoms[i].type==type) return;
    }
    // Collapse equal W-X coefficients AFTER the regular FP32 conversion.
    // One warp can serve any number of atom types sharing up to 32
    // distinct coefficient pairs. Keep original IDs in d.pos and d.bin.
    vector<unsigned char> ids;
    vector<pair::Coeff> unique;
    for(int t=0;t<d.stride;++t) {
        auto c=m.table[type*d.stride+t];
        pair::Coeff key{float(c.c6),float(c.c12)};
        if(d.stride<=32) {unique.push_back(key); continue;}
        int k=0;
        while(k<int(unique.size()) &&
              (unique[k].c6!=key.c6 || unique[k].c12!=key.c12)) ++k;
        if(k==32) return;
        if(k==int(unique.size())) unique.push_back(key);
        ids.push_back(static_cast<unsigned char>(k));
    }
    d.water_classes=int(unique.size());
    unique.resize(32);
    d.water_table=a.copy(unique);
    if(!ids.empty()) d.water_class=a.copy(ids);
    d.wtype=type;
    d.wbegin=begin;
    d.wend=end;
    int nw=end-begin;
    // At most one partial group per block of 32 slots in a cell.
    int groups=std::min(nw,(nw+share-1)/share+(bin_cap/32)*uncertain);
    d.group_count=a.alloc<int>(1);
    d.member=a.alloc<int>(groups*share);
    d.surf_ids=a.alloc<int>(groups*share);
    d.group_index=a.alloc<int>(nw);
    d.shared_size=a.alloc<int>(groups);
    d.gpitch=std::max(512,32*int(std::ceil(16*std::pow((rc+d.skin)/1.34,3))));
    // All device offsets in the grouped list are signed 32-bit indices.
    size_t words=size_t(groups)*d.gpitch;
    check(words<=0x7fffffff,"grouped water list exceeds index range");
    d.shared_row=a.alloc<unsigned>(words);
}

// Recognize only the two calibrated small-ring edge matchings, in pm.
// For every unknown length, mass, coloring or graph, keep the production gain.
static double shape_gain(const Component& c,const vector<Edge>& edges,
                         const Model& m,int k,double orig) {
    int slot=k/32;
    Edge cur=edges[c.offset+k];
    if(c.front_size!=4 || !(c.route[0]&(1u<<29)) || cur.i<0) return orig;
    int start=(cur.i/4)*4,lo[3]={10000,10000,10000},hi[3]={},n[3]={};
    for(int color=0;color<3;++color) for(int i=start;i<start+4;i++){
        Edge e=edges[c.offset+32*color+i];
        if(e.i<0 || e.i>=e.j)continue;
        if(e.i!=i || e.j>=start+4 || m.atoms[c.id[i]].mass!=36 || m.atoms[c.id[e.j]].mass!=36)return orig;
        int pm=std::lround(e.length*1000.);
        if(std::abs(pm*.001-e.length)>1.e-9)return orig;
        lo[color]=std::min(lo[color],pm);hi[color]=std::max(hi[color],pm);++n[color];
    }
    if(n[0]!=2 || n[1]!=2 || n[2]!=1)return orig;
    if(lo[0]==285 && hi[0]==300 && lo[1]==285 && hi[1]==300 && hi[2]==300){
        const double w[]={1.,1.20,1.11};return w[slot];
    }
    if(lo[0]==293 && hi[0]==335 && lo[1]==404 && hi[1]==412 && hi[2]==470){
        const double w[]={1.16,1.04,1.24};return w[slot];
    }
    return orig;
}

// Components are independent. Within each color, no endpoints coincide.
void compile_constraints(const Model& m,Data& d,Arena& arena) {
    vector<int> parent(m.size());
    std::iota(parent.begin(),parent.end(),0);
    auto root=[&](int i) {
        while(i!=parent[i]) {parent[i]=parent[parent[i]];i=parent[i];}
        return i;
    };
    for(auto e:m.constraints) {int a=root(e.i),b=root(e.j);parent[a]=b;}
    std::map<int,vector<Constraint>> sets;
    for(auto e:m.constraints) sets[root(e.i)].push_back(e);
    vector<Component> components;
    vector<Edge> edges;
    for(auto& entry:sets) {
        Component c{};
        c.offset=edges.size();
        auto local=[&](int i) {
            for(int k=0;k<c.n;++k) if(c.id[k]==i) return k;
            check(c.n<64,"CUDA SHAKE supports at most 64 particles per component");
            c.id[c.n]=i;
            return c.n++;
        };
        vector<uint64_t> masks;
        vector<int> lanes;
        for(auto link:entry.second) {
            int i=local(link.i),j=local(link.j);
            uint64_t mask=(uint64_t(1)<<i)|(uint64_t(1)<<j);
            int k=0;
            while(k<c.colors && (masks[k]&mask)) ++k;
            if(k==c.colors) {
                ++c.colors;
                masks.push_back(0);lanes.push_back(0);
                edges.insert(edges.end(),32,Edge{-1,-1,0});
            }
            masks[k]|=mask;
            edges[c.offset+32*k+lanes[k]++]={i,j,link.length};
        }
        d.max_colors=std::max(d.max_colors,c.colors);
        c.front_size=c.n;
        components.push_back(c);
    }
    if(d.max_colors<=3) {
        vector<Component> grouped;
        int group[2][3]={{-1,-1,-1},{-1,-1,-1}};
        for(const auto& c:components) {
            if(c.n<2 || c.n>3 || c.colors<1) {
                grouped.push_back(c);
                continue;
            }
            // For a triangle the odd-cycle route needs all three left
            // vertices and three mirrored right vertices. A dimer consumes
            // one left and one right. Both sides have exactly 32 slots.
            int extent=c.n==2?32:10;
            int limit=std::min(extent,32);
            int& k=group[c.n-2][c.colors-1];
            if(k<0 || grouped[k].n==limit*c.n) {
                k=int(grouped.size());
                Component batch{};
                batch.front_size=c.n;
                batch.colors=c.colors;
                batch.offset=int(edges.size());
                edges.resize(edges.size()+32*c.colors,Edge{-1,-1,0});
                grouped.push_back(batch);
            }
            auto& batch=grouped[k];
            int lane=batch.n/c.n;
            for(int i=0;i<c.n;++i) batch.id[batch.n+i]=c.id[i];
            for(int color=0;color<c.colors;++color) {
                auto e=edges[c.offset+32*color];
                e.i+=batch.n;
                e.j+=batch.n;
                edges[batch.offset+32*color+lane]=e;
            }
            batch.n+=c.n;
        }
        components.swap(grouped);
    }
    d.nc=components.size();
    // Only fuse a one-to-one mapping of four distinct parents to a
    // complete component. Shared parents require atomic spreading.
    vector<int> fused(d.nc,-1);
    int mapped=0;
    for(size_t t=0;t<m.sites.size();++t) {
        const auto& v=m.sites[t];
        auto ids=v.parent;
        std::sort(ids.begin(),ids.end());
        for(int k=0;k<d.nc;++k) {
            const auto& c=components[k];
            if(c.front_size!=4 || fused[k]!=-1) continue;
            int sorted[4]={c.id[0],c.id[1],c.id[2],c.id[3]};
            std::sort(sorted,sorted+4);
            if(std::equal(sorted,sorted+4,ids.begin())) {
                fused[k]=int(t);
                ++mapped;
                break;
            }
        }
    }

    vector<int> sites_by_group;
    if(d.max_colors<=3) {
        vector<Component> joined;
        int open[2][3]={{-1,-1,-1},{-1,-1,-1}};
        for(int t=0;t<d.nc;t++) {
            auto src=components[t];
            if(src.front_size!=4 || src.n!=4 || src.colors==0 || (false && fused[t]>=0)){
                joined.push_back(src);
                sites_by_group.resize(8*joined.size(),-1);
                if(fused[t]>=0) sites_by_group[8*(joined.size()-1)]=fused[t];
                continue;
            }
            int& idx=open[fused[t]>=0][src.colors-1];
            if(idx<0 || joined[idx].n==4*4) {
                idx=joined.size();
                Component c{};
                c.front_size=4;c.colors=src.colors;
                c.offset=edges.size();
                edges.resize(edges.size()+32*c.colors,Edge{-1,-1,0});
                joined.push_back(c); sites_by_group.resize(8*joined.size(),-1);
            }
            auto& dst=joined[idx];
            sites_by_group[8*idx+dst.n/4]=fused[t];
            for(int a=0;a<4;a++)dst.id[dst.n+a]=src.id[a];
            for(int color=0;color<src.colors;color++){
                int j=0;
                for(int lane=0;lane<32;lane++) {
                    auto e=edges[src.offset+32*color+lane];
                    if(e.i<0)continue;
                    check(j<2,"four-vertex matching");
                    e.i+=dst.n;e.j+=dst.n;
                    edges[dst.offset+32*color+dst.n/2+j++]=e;
                }
            }
            dst.n+=4;
        }
        components.swap(joined);
        d.nc=components.size();
        if(mapped && mapped==d.ns) d.site_for_component=arena.copy(sites_by_group);
    }
    d.routed=d.nc && d.max_colors<=3 && route_components(components,edges);
    if(d.routed) {
        vector<Guide> weights(components.size()*96);
        for(int h=0;h<d.nc;++h) for(int k=0;k<96;++k) {
            auto& c=components[h];
            Edge e=edges[c.offset+k];
            if(e.i<0)continue;
            double mi=m.atoms[c.id[e.i]].mass,mj=m.atoms[c.id[e.j]].mass;
            // Edge target and both endpoint factors are topology constants.
            const int front_shape=c.front_size;
            double relaxation=front_shape==2?1.:(front_shape==3?1.04:(front_shape==4?1.15:1.09));
            double scale=shape_gain(c,edges,m,k,relaxation);
            double inv=0.5*scale/(e.length*e.length);
            weights[96*h+k]=Guide{(mj/(mi+mj))*inv,(mi/(mi+mj))*inv,e.length*e.length,
                unsigned(c.id[e.i])+1,unsigned(c.id[e.j])|(unsigned(e.i>e.j)<<31)};
        }
        d.weights=arena.copy(weights);
    }
    d.component=arena.copy(components); d.edge=arena.copy(edges);
}

Data init(Arena& a,const Model& m,const State& s,const Groups& g,const Options& o,
          bool& independent_bonds) {
    Data d{};
    check(!o.persistent,"immediate slot update needs standard graph");
    d.n=m.size();
    d.nb=m.bonds.size();d.na=m.angles.size();d.nd=m.dihedrals.size();
    d.ns=m.sites.size(); d.stride=m.types.size(); d.skin=o.skin;
    check(d.n>0 && d.n<=1000000 && d.stride<=65535,"unsupported CUDA system size");
    for(auto atom:m.atoms)
        check(atom.q>=-32768 && atom.q<=32767 && atom.q==std::round(atom.q),
              "packed GPU path requires integer charges");
    check(!g.dof.empty() && g.dof.size()<=3,"CUDA supports up to three temperature groups");
    compile_constraints(m,d,a);
    vector<unsigned char> constrained(d.n,0);
    for(auto c:m.constraints) constrained[c.i]=constrained[c.j]=1;
    vector<Param> prop;
    prop.reserve(d.n);
    for(int i=0;i<d.n;++i) {
        auto atom=m.atoms[i];
        unsigned key=unsigned(atom.type)|(unsigned(int(atom.q))<<16);
        unsigned bits=unsigned(g.index[i])|(constrained[i]?Param::constrained:0u);
        prop.push_back({atom.mass?dt/atom.mass:0,key,bits});
    }
    d.props=a.copy(prop);
    vector<Virtual> sites;
    for(auto v:m.sites) {
        Virtual t{};
        t.i=v.i;
        for(int k=0;k<4;++k) {t.id[k]=v.parent[k];t.w[k]=v.weight[k];}
        sites.push_back(t);
    }
    vector<pair::Coeff> table;
    for(auto p:m.table) table.push_back({float(p.c6),float(p.c12)});
    vector<vector<int>> slots(d.n),skip(d.n);

    // Keep each atom's incidence order. Only the physical addresses of the
    // records change. Align the first homogeneous range with a warp.
    auto sorted_angles=m.angles;
    auto sorted_dihedrals=m.dihedrals;
    vector<int> moved(d.nb+d.na+d.nd);
    std::iota(moved.begin(),moved.end(),0);
    auto order_terms=[&](auto& target,const auto& source,int offset,auto key) {
        int count=int(source.size());
        vector<int> order(count);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j) {
            return key(source[i])<key(source[j]);
        });
        int insert=(-offset)&31;
        if(insert>0 && count>insert)
            std::rotate(order.begin(),order.end()-insert,order.end());
        for(int i=0;i<count;++i) {
            target[i]=source[order[i]];
            moved[offset+order[i]]=offset+i;
        }
    };
    order_terms(sorted_angles,m.angles,d.nb,[](const Angle& a){return int(!a.restricted);});
    order_terms(sorted_dihedrals,m.dihedrals,d.nb+d.na,[](const Dihedral& a){return a.mult==1?0x7fffffff:a.mult;});
    int slot=0;
    auto add=[&](std::initializer_list<int> indices){
        int k=moved[slot/4];
        int t=0;
        for(int i:indices) slots[i].push_back((k&31)+(k>>5)*128+32*t++);
        slot+=4;
    };
    for(auto b:m.bonds) add({b.i,b.j});
    for(auto b:m.angles) add({b.i,b.j,b.k});
    for(auto b:m.dihedrals) add({b.i,b.j,b.k,b.l});
    for(auto p:m.excluded) {skip[p.i].push_back(p.j);skip[p.j].push_back(p.i);}
    auto flatten=[&](const vector<vector<int>>& rows,const int*& offset,const int*& adj) {
        vector<int> start{0},all;
        for(auto& r:rows) {all.insert(all.end(),r.begin(),r.end());start.push_back(all.size());}
        offset=a.copy(start); adj=a.copy(all);
    };
    // Binning can overwrite virtual-site coordinates. Check the actual
    // endpoints of every bond, angle and dihedral before overlapping reads.
    independent_bonds=slot!=0;
    for(const auto& v:m.sites) if(!slots[v.i].empty()) independent_bonds=false;
    flatten(slots,d.offset,d.adj);flatten(skip,d.excluded,d.skip);
    // A remote hash collision used to trigger a divergent serial walk
    // over all exclusions. Keep the exact 32-bit local window. Encode an
    // optional extra ID or an immutable remote bitmap. Bound the new
    // storage by 8*8 bytes per atom even for adversarial permutations.
    vector<uint2> masks(d.n,make_uint2(1u<<16,1u<<20));
    for(int i=0;i<d.n;++i) {
        unsigned base=~0u,last=0;
        for(int j:skip[i]) {
            unsigned bit=unsigned(j-i+16);
            if(bit<32) masks[i].x|=1u<<bit;
            else {
                if(unsigned(j)<base)base=unsigned(j);
                if(unsigned(j)>last)last=unsigned(j);
            }
        }
        if(base==~0u) continue;
        if(base==last) { masks[i].y=base;continue; }
        unsigned first=base>>6,count=(last>>6)-first+1u;
        unsigned h=unsigned(masks.size());
        if(size_t(h)+1u+count>9u*size_t(d.n)) {
            masks[i].y=~0u;
            continue;
        }
        masks[i].y=0x80000000u|h;
        masks.push_back(make_uint2(first,count));
        masks.resize(h+1u+count,make_uint2(0,0));
        for(int j:skip[i]) if(unsigned(j-i+16)>=32) {
            uint2& bin=masks[h+1u+(unsigned(j)>>6)-first];
            (j&32?bin.y:bin.x)|=1u<<(j&31);
        }
    }
    d.masks=a.copy(masks);
    d.x=make_plane<0>(a,d.n,s.x.data()); d.v=make_plane<0>(a,d.n,s.v.data());
    d.trial=a.alloc<Vec>(d.n);d.base=make_plane<0>(a,d.n);d.f=a.alloc<Vec>(d.n);
    d.pos=a.alloc<uint4>(d.n);
    d.atom=a.copy(m.atoms);d.sites=a.copy(sites);
    d.bond=a.copy(m.bonds);d.angle=a.copy(sorted_angles);d.dihedral=a.copy(sorted_dihedrals);
    vector<double2> phase;
    for(auto t:sorted_dihedrals) phase.push_back(make_double2(std::cos(t.phase),std::sin(t.phase)));
    d.phase=a.copy(phase);
    d.table=a.copy(table);
    bool direct_matrix=d.stride<=32 && true;
    int line=direct_matrix?32:d.stride;
    vector<float2> matrix(size_t(line)*line,make_float2(0.f,0.f));
    for(int i=0;i<d.stride;i++)for(int j=0;j<d.stride;j++) {
        auto a=table[i*d.stride+j];
        matrix[i*line+j]=make_float2(a.c6,a.c12);
    }
    d.matrix=a.copy(matrix);
    d.matrix_step=direct_matrix?0:d.stride;
    configure_water(m,d,a,constrained,slots,skip);
    if(!d.group_count) {
        // Enable two-ended rows for dilute systems such as EK50 in water.
        // The cutoff for this layout is a performance heuristic, not a force rule.
        vector<int> neutral(d.stride);
        for(auto a:m.atoms) if(a.q==0) ++neutral[a.type];
        auto peak=std::max_element(neutral.begin(),neutral.end());
        if(*peak<d.n && *peak*100>=96*d.n) {
            d.majority=int(peak-neutral.begin());
            d.leading=a.alloc<int>(d.n);
        }
    }
    if(d.ns) {
        vector<int> index(d.n,-1);
        for(int t=0;t<d.ns;++t) index[m.sites[t].i]=t;
        d.site_map=a.copy(index);
    }
    int maxbins=grid_cap*grid_cap*grid_cap;
    d.prior=a.alloc<int>(maxbins+11);d.far=a.alloc<uint4>(MF_CAPACITY);
    check(!o.persistent,"certified list requires standard graph path");
    d.bin_count=a.alloc<int>(maxbins+1);d.bin=a.alloc<uint4>(maxbins*bin_cap);
    d.forecast=a.alloc<uint4>(maxbins*bin_cap);
    d.foam_stage=a.alloc<uint4>(maxbins*bin_cap);
    d.foam_meta=a.alloc<uint2>(3*maxbins);

    // v is the current half-step velocity. The raw kick dv belongs to
    // the preceding completed force evaluation. It is used for forecasting
    // only. The normal, possibly narrower per-end displacement cap follows.
    vector<unsigned> horizon(d.n);
    vector<unsigned char> protected_parent(d.n,0);
    for(const auto& v:m.sites)
        for(int j:v.parent) protected_parent[j]=1;
    auto law=[](unsigned h2,unsigned b,unsigned clip100) {
        unsigned inv2=clip100?unsigned(1.e10/(double(clip100)*clip100)+.5):0u;
        check(h2<16 && b<64 && inv2<(1u<<22),"forecast parameters");
        return h2|(b<<4)|(inv2<<10);
    };
    for(int i=0;i<d.n;++i) {
        const auto& a=m.atoms[i];
        const bool water=m.types[a.type]=="W" && a.q==0;
        if(a.mass==0 || (protected_parent[i] && !true)) horizon[i]=0;
        else if(water) horizon[i]=law(7,36,150);
        else if(constrained[i]) horizon[i]=(a.mass<50)?law(6,20,300):law(4,24,150);
        else if(a.mass<50) horizon[i]=(a.q!=0)?law(2,24,200):law(4,20,300);
        else if(a.mass<60) horizon[i]=law(6,36,150);
        else if(a.q!=0) horizon[i]=law(6,24,300);
        else horizon[i]=law(8,36,150);
    }
    d.prediction_steps=a.copy(horizon);
    d.owner=a.alloc<int>(maxbins*bin_cap);d.slot=a.alloc<int>(d.n);
    // Reserve extra space for larger Verlet spheres. A hard overflow
    // check remains in build_rows for a denser or strongly compressed box.
    d.pitch=32*std::max(8,int(std::ceil(8*std::pow((rc+d.skin)/1.30,3))));
    d.row=a.alloc<int>(size_t((d.n+15)&-16)*d.pitch);d.count=a.alloc<int>(d.n);
    d.pairs=a.alloc<int>(d.n);
    d.terms=a.alloc<float4>(((slot+127)&~127)+1);
    int size=d.n+d.nb+d.na+d.nd+d.nc;
    d.ew=a.alloc<double4>(size);d.partial=a.alloc<double4>(blocks(size));
    d.moment=a.alloc<Moment>(blocks(d.n));
    d.draws=a.alloc<Draw>(o.steps);d.samples=a.alloc<Sample>((o.steps+o.log_every-1)/o.log_every+1);
    if(o.c.barostat==Barostat::CRescale)
        d.pressure_draws=a.alloc<double2>(o.steps?1+(o.steps-1)/o.c.pc_period:0);
    BoxState h{};
    h.box=h.reference=s.box;
    d.state=a.alloc<BoxState>(1);
    upload(d.state,&h,1);
    return d;
}

// Constrained owners need forces before SHAKE. Remaining owners read
// the same immutable coordinates and write a disjoint set of forces.
#include "shared/gpu_direct.cuh"
struct TailStream {
    cudaStream_t other=nullptr;
    cudaEvent_t ready=nullptr,done=nullptr;
    TailStream() = default;
    TailStream(const TailStream&)=delete;
    TailStream& operator=(const TailStream&)=delete;
    void create() {
        cuda_check(cudaStreamCreateWithFlags(&other,cudaStreamNonBlocking));
        cuda_check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        cuda_check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    }
    ~TailStream(){
        if(ready) cudaEventDestroy(ready);
        if(done) cudaEventDestroy(done);
        if(other) cudaStreamDestroy(other);
    }
    void fork(cudaStream_t stream=nullptr) {
        cuda_check(cudaEventRecord(ready,stream));
        cuda_check(cudaStreamWaitEvent(other,ready,0));
    }
    void join(cudaStream_t stream=nullptr) {
        cuda_check(cudaEventRecord(done,other));
        cuda_check(cudaStreamWaitEvent(stream,done,0));
    }
};
// Capture the fixed sequence once. Kernels still test the live displacement
// bounds on device, including on the first step after a pressure change.
__global__ void replay_entry() {}
struct StepGraph {
    cudaStream_t origin=nullptr;
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t executable=nullptr;
    StepGraph() = default;
    StepGraph(const StepGraph&)=delete;
    StepGraph& operator=(const StepGraph&)=delete;
    ~StepGraph() {
        if(executable) cudaGraphExecDestroy(executable);
        if(graph) cudaGraphDestroy(graph);
        if(origin) cudaStreamDestroy(origin);
    }
    template<class F> void replay(F record) {
        if(!executable) {
            cuda_check(cudaStreamCreateWithFlags(&origin,cudaStreamNonBlocking));
            cuda_check(cudaStreamBeginCapture(origin,cudaStreamCaptureModeThreadLocal));
            try {
                replay_entry<<<1,1,0,origin>>>();
                record(origin);
            } catch(...) {
                cudaStreamEndCapture(origin,&graph);
                throw;
            }
            cuda_check(cudaStreamEndCapture(origin,&graph));
            cuda_check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
        }
        cuda_check(cudaGraphLaunch(executable,nullptr));
    }
};
template<bool full,bool solvent,bool load_only=false> void launch_nb(Data d,int lanes,int first,cudaStream_t stream) {
    constexpr int block=nb_block;
    int nw=d.wend-d.wbegin;
    int grid=regular_blocks(d.n-first-nw,lanes);
    // Small water-rich cases underfill the GPU on the second
    // pass when short groups leave holes. Dispatch a quarter more
    // blocks. The grid-stride loop still covers any number of groups.
    if(nw) {
        int work=(d.n<=16384 && nw*5>=4*d.n)?nw+nw/4:nw;
        grid+=std::min(4096,1+work/(share*(block/water_lanes)));
    }
    if(lanes==2) nonbonded<2,full,solvent,true,load_only><<<grid,block,0,stream>>>(d,first);
    else if(lanes==4) nonbonded<4,full,solvent,true,load_only><<<grid,block,0,stream>>>(d,first);
    else if(lanes==8) nonbonded<8,full,solvent,true,load_only><<<grid,block,0,stream>>>(d,first);
    else if(lanes==16) nonbonded<16,full,solvent,true,load_only><<<grid,block,0,stream>>>(d,first);
    else nonbonded<32,full,solvent,true,load_only><<<grid,block,0,stream>>>(d,first);
}
template<bool full,bool load_only=false> void partial_nb(Data d,int lanes,int first,cudaStream_t stream) {
    if(d.leading) launch_nb<full,true,load_only>(d,lanes,first,stream);
    else launch_nb<full,false,load_only>(d,lanes,first,stream);
}
template<bool full,bool load_only=false> void forces(Data d,int lanes,int first=0,TailStream* side=nullptr,
                                cudaStream_t stream=nullptr) {
    const int nterms=d.nb+d.na+d.nd;
    // Queue bonded work first on the same branch as the later SHAKE
    // launch. Counters and neighbor rows belong to the other stream.
    if(!d.refresh && side) {
        if constexpr(!full || load_only) if(d.pending) {
            auto h=d;
            h.n=first;
            h.wbegin=h.wend=0;
            side->fork(stream);
            reuse_bonded<full,load_only><<<d.tc_fast+64+(nterms+127)/128,128,0,stream>>>(d);
            preview_pairs<full,load_only><<<regular_blocks(first,16),nb_block,0,side->other>>>(h);
            side->join(stream);
            if(!d.woven) merge_pairs<<<(h.assign_count+64-1)/64,64,0,stream>>>(h);
            return;
        }
        reuse_bonded<full,load_only><<<d.tc_fast+64+(nterms+127)/128,128,0,stream>>>(d);
    } else {
        cudaStream_t bins=side?side->other:stream;
        if(side) {
            side->fork(stream);
            bonded<full,load_only><<<(nterms+127)/128,128,0,stream>>>(d);
        }
        certify<<<64,128,0,bins>>>(d);
        if(d.refresh) {
            bin_atoms<<<blocks(d.n),width,0,bins>>>(d);
            group_water<<<256,128,0,bins>>>(d);
            // Avoid scheduling thousands of empty blocks on list reuse.
            int grid=std::min(1024,blocks(d.n*32));
            if(d.leading) build_rows<true><<<grid,width,0,bins>>>(d);
            else build_rows<false><<<grid,width,0,bins>>>(d);
        }
        if(side) side->join(stream);
        else if(nterms) bonded<full,load_only><<<(nterms+127)/128,128,0,stream>>>(d);
    }
    auto early=d;
    if(first) {
        early.n=first;
        early.wbegin=early.wend=0;
    }
    if(first && d.group_count)
        nonbonded<16,full,false,false,load_only><<<regular_blocks(first,16),nb_block,0,stream>>>(early,0);
    else
        partial_nb<full,load_only>(early,first?16:lanes,0,stream);
    if(d.ns && !(first && d.site_for_component)) spread<<<blocks(d.ns*4),width,0,stream>>>(d);
}
template<bool full,bool load_only=false> void solve_and_finish_forces(Data d,int first,TailStream& tail,
                                                  const Options& o,cudaStream_t stream=nullptr) {
    if(first) tail.fork(stream);
    if(d.nc && d.compact_solver())
        constrain_three<full><<<d.nc+(d.woven?(d.side_n+31)/32:0),32,0,stream>>>(d,o.c.tolerance);
    else if(d.nc)
        constrain<full><<<d.nc,32,0,stream>>>(d,o.c.tolerance);
    if(first) {
        partial_nb<full,load_only>(d,o.lanes,first,tail.other);
        tail.join(stream);
    }
}

// Use the finalized subwarp split. Compile once, outside every graph.
void reef_setup(Data& d,Arena& arena,int first,int lanes) {
    if(!first || !d.group_count || first>d.wbegin || d.leading || lanes!=2) return;
    vector<int> start(d.n+1);
    download(start.data(),d.offset,start.size());
    if(!start.back()) return;
    // No truncation. Unusual connectivity keeps the unmodified CSR path.
    for(int i=0;i<d.n;++i)
        if(start[i+1]-start[i]>3*(i<first?16:2)) return;
    const int nw=d.wend-d.wbegin;
    if(start[d.wend]!=start[d.wbegin]) return;
    const int span=(first*16+(d.n-first-nw)*2+31)&~31;
    vector<int> adj(start.back());
    download(adj.data(),d.adj,adj.size());
    const int nterms=d.nb+d.na+d.nd;
    const unsigned zero=(nterms*4+127)&~127;
    vector<uint4> plan(span,make_uint4(zero,zero,zero,zero));
    for(int i=0;i<d.n;++i) {
        if(i>=d.wbegin && i<d.wend) continue;
        const int width=i<first?16:2;
        const int base=i<first?i*16:first*16+2*(i-first-(i>=d.wend?nw:0));
        for(int j=start[i];j<start[i+1];++j) {
            const int old=adj[j], at=j-start[i];
            const int lane=base+at%width, pass=at/width;
            uint4& dst=plan[lane];
            if(!pass) dst.x=old;
            else if(pass==1) dst.y=old;
            else dst.z=old;
        }
    }
    const float4 pad{}; upload(d.terms+zero,&pad,1);
    d.reef=arena.copy(plan);
    d.reef_tail=first*14;
    d.reef_span=span;
}
void read_state(Data d,State& s) {
    auto h=get(d.state);
    check_status(h);
    s.box=h.box;
    download(s.x.data(),d.x,d.n);download(s.v.data(),d.v,d.n);
}

struct Reference {
    Frame f;
    State initial;
    Audit error{};
    double u=0;
    Vec w{};
    Reference(Data d,const Model& m,State& s,int step) {
        read_state(d,s);
        initial=s;
        Evaluator cpu(m,0);
        vector<uint64_t> gold;
        auto ref=cpu.evaluate(s,false,true,&gold);
        f.f.resize(d.n);
        download(f.f.data(),d.f,d.n);
        vector<int> counts(d.n);
        download(counts.data(),d.pairs,d.n);
        vector<double4> terms(d.n+d.nb+d.na+d.nd);
        download(terms.data(),d.ew,terms.size());
        for(auto t:terms) {u+=t.w;w+=Vec{t.x,t.y,t.z};}
        for(int k=0;k<3;++k) f.virial[4*k]=w[k];
        int64_t n=std::accumulate(counts.begin(),counts.end(),int64_t(0));
        check(n%2==0,"odd directed pair count");
        Arena scratch;
        // Check both directions and the complete active set. Counts alone
        // cannot reveal a dropped pair replaced by a different one.
        auto keys=scratch.alloc<uint64_t>(size_t(n)+1);
        vector<int> offset(d.n+1);
        std::partial_sum(counts.begin(),counts.end(),offset.begin()+1);
        auto starts=scratch.copy(offset);
        contacts<<<blocks(d.n*32),width>>>(d,starts,keys);
        vector<uint64_t> actual(n);
        download(actual.data(),keys,n);
        check_status(get(d.state));
        std::sort(actual.begin(),actual.end());
        for(size_t k=0;k<actual.size();k+=2) {
            check(actual[k]+1==actual[k+1] && !(actual[k]&1) && (k==0 || actual[k]!=actual[k-2]),
                  "duplicate or asymmetric active pair");
        }
        for(size_t k=0;k<actual.size();k+=2) actual[k/2]=actual[k]>>1;
        actual.resize(n/2);
        std::sort(gold.begin(),gold.end());
        vector<uint64_t> changed;
        std::set_symmetric_difference(gold.begin(),gold.end(),actual.begin(),actual.end(),
                                      std::back_inserter(changed));
        error.changed_pairs=changed.size();
        for(auto key:changed) {
            Vec r=Box(s.box).image(s.x[key>>32]-s.x[uint32_t(key)]);
            error.farthest=std::max(error.farthest,std::abs(std::sqrt(norm2(r))-rc));
        }
        check(error.farthest<2e-6,"GPU active pair mismatch away from cutoff");
        error.step=step;
        error.count_delta=n/2-int64_t(ref.pairs);
        error.energy_error=u-ref.potential();
        double diff=0,norm=0;
        for(int i=0;i<d.n;++i) {
            Vec delta=f.f[i]-ref.f[i];
            diff+=norm2(delta);norm+=norm2(ref.f[i]);
            for(int k=0;k<3;++k) error.max_force=std::max(error.max_force,std::abs(delta[k]));
        }
        error.force_relative_l2=std::sqrt(diff/(norm?norm:1));
        for(int k=0;k<3;++k)
            error.max_diag=std::max(error.max_diag,std::abs(w[k]-ref.virial[4*k]));
        check(error.force_relative_l2<3e-4 && std::abs(error.energy_error)<5 &&
              error.max_diag<15,"GPU vs FP64 force, energy or virial discrepancy");
    }
};

void audit_step(Reference& ref,const Model& m,const Groups& g,const Options& o,
                Data d,BoxState before,int sample) {
    const int step=ref.error.step;
    auto after=get(d.state);
    check_status(after);
    Sample measured=get(d.samples+sample);
    vector<double> lambda{after.lambda.x,after.lambda.y,after.lambda.z};
    bool rescale=o.c.ensemble!=Ensemble::NVE && (step-1)%o.c.tc_period==0;
    const Draw noise=rescale?get(d.draws+step):Draw{};
    for(size_t k=0;k<g.dof.size();++k) {
        double expected=1;
        if(rescale) {
            double decay=std::exp(-dt*o.c.tc_period/o.c.tau_t);
            double q=(1-decay)*kb*o.c.temperature/(2*before.kinetic.group[k]);
            double a=std::sqrt(decay)+std::sqrt(q)*noise.gaussian[k];
            expected=std::copysign(std::sqrt(a*a+q*noise.chi[k]),a);
        }
        check(std::abs(expected-lambda[k])<1e-10,"thermostat schedule or factor mismatch");
    }
    auto x=ref.initial;
    Vec expected_box=x.box,drag{};
    if(o.c.ensemble==Ensemble::NPT && o.c.barostat==Barostat::ParrinelloRahman &&
       step>0 && (step-1)%o.c.pc_period==0) {
        double span=dt*o.c.pc_period;
        Vec acceleration=box_acceleration(o.c,x.box,before.pressure);
        if(o.isotropic) {
            Vec relative=acceleration;
            for(int k=0;k<3;++k) relative[k]/=x.box[k];
            acceleration=x.box*((relative.x+relative.y+relative.z)/3);
        }
        Vec v=before.velocity+acceleration*span;
        v.y=v.x*x.box.y/x.box.x;
        if(o.isotropic) v.z=v.x*x.box.z/x.box.x;
        expected_box+=v*span;
        for(int k=0;k<3;++k) drag[k]=v[k]*span/x.box[k];
    }
    VelocityUpdate adjust{g.index,lambda,drag};
    auto stats=advance(m,x,ref.f,o.c.tolerance,&adjust);
    Vec p{},temp{};
    for(int i=0;i<m.size();++i) {
        Vec a=ref.initial.v[i],b=x.v[i];
        double mass=0.5*m.atoms[i].mass;
        temp[g.index[i]]+=mass*(norm2(a)+norm2(b));
        for(int k=0;k<3;++k) p[k]+=mass*(a[k]*a[k]+b[k]*b[k]);
    }
    double factor=pressure_unit/(x.box.x*x.box.y*x.box.z);
    const bool stochastic=crescale_due(step,o.c);
    Vec mu{1,1,1};
    if(stochastic) {
        double2 rnd=get(d.pressure_draws+step/o.c.pc_period);
        // Validate the log-area/volume update independently in FP64. The
        // sampled pressure itself is checked against CPU SHAKE below.
        mu=crescale_factors(o.c,x.box,measured.pressure,{rnd.x,rnd.y,0},o.isotropic);
        for(int k=0;k<3;++k) expected_box[k]*=mu[k];
    }
    for(int k=0;k<3;++k) {
        double pr=(p[k]+ref.w[k]+stats.constraint_virial[4*k])*factor;
        auto& r=ref.error;
        r.pressure_error=std::max(r.pressure_error,std::abs(measured.pressure[k]-pr));
        if(k<int(g.dof.size()))
            r.temperature_error=std::max(r.temperature_error,std::abs(measured.temperature[k]-temp[k]/(kb*bath_dof(g,o,k))));
        r.box_error=std::max(r.box_error,std::abs(expected_box[k]-after.box[k]));
    }
    if(o.com_period && step%o.com_period==0) {
        Vec momentum{};
        double mass=0;
        for(int i=0;i<m.size();++i) {
            momentum+=x.v[i]*m.atoms[i].mass;
            mass+=m.atoms[i].mass;
        }
        for(auto& v:x.v) v-=momentum*(1/mass);
    }
    State actual=x;
    read_state(d,actual);
    auto& r=ref.error;
    r.constraint_error=constraint_error(m,actual);
    bool scale=stochastic || norm2(drag)>0;
    check(r.pressure_error<1e-3 && r.box_error<1e-10 && r.temperature_error<1e-5 &&
          r.constraint_error<(scale?0.01:1e-7) && std::abs(measured.potential-ref.u)<1e-5,
          "GPU integration or thermodynamic reduction discrepancy at step "+std::to_string(step)+
          " dP="+std::to_string(r.pressure_error)+" dT="+std::to_string(r.temperature_error));
    for(int i=0;i<m.size();++i) if(m.atoms[i].mass>0) {
        Vec expected=x.x[i];
        for(int k=0;k<3;++k) expected[k]*=expected_box[k]/x.box[k];
        if(stochastic) for(int k=0;k<3;++k) x.v[i][k]/=mu[k];
        check(norm2(expected-actual.x[i])<1e-14 && norm2(x.v[i]-actual.v[i])<1e-13,
              "position or velocity mismatch at step "+std::to_string(step));
    }
}
} // detail_short

Report short_run(const Model& m, State& s, const Groups& g, const Options& o) {
    using namespace detail_short;
    // Change only the numbering inside the solver. Keep the protein
    // prefix, virtual-site dependencies and contiguous W range intact.
    int begin=0;
    for(const auto& c:m.constraints) begin=std::max(begin,1+std::max(c.i,c.j));
    for(const auto& v:m.sites) {
        begin=std::max(begin,1+v.i);
        for(int i:v.parent) begin=std::max(begin,1+i);
    }
    int stop=0;
    while(stop<m.size() && m.types[m.atoms[stop].type]!="W") ++stop;
    begin=(begin+31)/32*32;
    const int n=m.size();
    vector<int> file_id(n),solver_id(n);
    for(int i=0;i<n;++i) file_id[i]=i;
    auto category=[&](int i) {
        const Atom& a=m.atoms[i];
        return int(a.q!=0);
    };
    if(stop<n && begin<stop) {
        for(int i=begin;i<stop;i+=96) {
            const int end=std::min(i+96,stop);
            std::stable_sort(file_id.begin()+i,file_id.begin()+end,
                             [&](int a,int b){return category(a)<category(b);});
        }
    }
    bool changed=false;
    for(int i=0;i<n;++i) {
        solver_id[file_id[i]]=i;
        changed|=i!=file_id[i];
    }
    auto solve=[&](const Model& m,State& s,const Groups& g) {

    Report out;
    cudaDeviceProp prop{};
    int devices=0;
    cuda_check(cudaGetDeviceCount(&devices));
    check(devices==1,"select exactly one GPU using CUDA_VISIBLE_DEVICES");
    cuda_check(cudaGetDeviceProperties(&prop,0));
    out.name=prop.name;out.major=prop.major;out.minor=prop.minor;
    cuda_check(cudaDriverGetVersion(&out.driver));
    quantize_positions(m,s);
    Arena arena;
    bool independent_bonds=false;
    auto d=init(arena,m,s,g,o,independent_bonds);
    // Unused temperature channels have zero kinetic energy and a safe divisor.
    Control cfg{{1,1,1},o.c,int(g.dof.size()),o.isotropic};
    check(!o.com_period || g.total_dof>3,"COM removal leaves no degrees of freedom");
    for(int i=0;i<cfg.groups;++i) cfg.dof[i]=bath_dof(g,o,i);
    std::unique_ptr<Trajectory> trajectory;
    if(o.xtc_period) trajectory=std::make_unique<Trajectory>(o.out/"traj.xtc");
    State frame;
    if(changed && trajectory) frame.x.resize(d.n);
    auto write_positions=[&](int step) {
        auto h=get(d.state);
        check_status(h);
        s.box=h.box;
        download(s.x.data(),d.x,d.n);
        if(changed) {
            // Preserve the ordering of every output frame, including t=0.
            frame.box=s.box;
            for(int i=0;i<d.n;++i) frame.x[file_id[i]]=s.x[i];
            trajectory->write(step,frame);
        } else trajectory->write(step,s);
    };
    int size=d.n+d.nb+d.na+d.nd+d.nc;
    initial_list<<<1,1>>>(d);
    pack<<<blocks(d.n),width>>>(d);
    moments<Update::Sample><<<blocks(d.n),width>>>(d);
    finish<<<1,width>>>(d,cfg,-1,0,-1);
    int nlog=(o.steps+o.log_every-1)/o.log_every;
    out.log.resize(nlog);
    // Batch random draws on the host using the CPU reference
    // distribution. Only the GPU needs to know the evolving kinetic energies.
    std::mt19937_64 rng(o.c.seed);
    std::mt19937_64 pressure_rng(pressure_seed(o.c.seed));
    auto draws=[&](int first,int last) {
        if(o.c.ensemble==Ensemble::NVE || first==last) return;
        vector<Draw> values(last-first);
        for(int step=first;step<last;++step) {
            if(!thermostat_due(step,o.c.tc_period)) continue;
            auto& draw=values[step-first];
            auto bath=[&](int i,std::mt19937_64& stream) {
                draw.gaussian[i]=std::normal_distribution<double>()(stream);
                draw.chi[i]=cfg.dof[i]>1?std::chi_squared_distribution<double>(cfg.dof[i]-1)(stream):0;
            };
            if(o.shared_tc_noise) {
                // Diagnostic only. Start each bath at the same point in this
                // step's stream, keeping its own degrees of freedom.
                const auto seed=rng();
                for(int i=0;i<cfg.groups;++i) {
                    std::mt19937_64 stream(seed);
                    bath(i,stream);
                }
            } else {
                for(int i=0;i<cfg.groups;++i) bath(i,rng);
            }
        }
        upload(d.draws+first,values.data(),values.size());
        if(o.c.barostat==Barostat::CRescale) {
            auto count=[&](int limit) {return limit?1+(limit-1)/o.c.pc_period:0;};
            int begin=count(first),end=count(last);
            vector<double2> normals(end-begin);
            for(auto& record:normals) {
                Vec z=pressure_noise(pressure_rng);
                record=make_double2(z.x,z.y);
            }
            upload(d.pressure_draws+begin,normals.data(),normals.size());
        }
    };
    draws(0,o.warmup);
    using Clock=std::chrono::steady_clock;
    Clock::time_point start;
    Event begin,end;
    DirectPlan direct; direct.init(d,m,o,arena,prop);
    int prebuilds=0;
    // Splitting is useful when the topology places the protein first.
    // Include every site and parent. Otherwise use the single-stream path.
    int first=0;
    if(d.nc && d.compact_solver()) {
        for(auto c:m.constraints) first=std::max(first,1+std::max(c.i,c.j));
        for(auto v:m.sites) {
            first=std::max(first,v.i+1);
            for(int i:v.parent) first=std::max(first,i+1);
        }
        // Padding is optional. An unaligned boundary is safe because
        // nonbonded masks the last partial block, including bonded gathers.
        // Clamp only if all constraint endpoints and sites precede water.
        int end_of_required=first;
        first=(first+31)/32*32;
        if(d.group_count && end_of_required<=d.wbegin)
            first=std::min(first,d.wbegin);
        if(d.group_count && first && first<=d.wbegin) {
            int extra=0;
            int room=(std::min(d.wbegin,d.n/2)-first)/32;
            first+=std::min(extra,32*std::max(0,room));
        }
        if(first>d.n/2) first=0;
    }
    // A rounded constraint prefix may include the start of W. Keep
    // every group on one stream even when the topology order is unusual.
    if(d.group_count && first>d.wbegin) first=0;
    out.water_classes=d.water_classes;
    out.grouped_waters=d.wend-d.wbegin;
    out.shuffle_constraints=d.routed;
    if(d.group_count) out.water_group_size=share;
    if(d.routed) out.shake_guess_sweeps=guess_sweeps;
    if(!first) d.site_for_component=nullptr;
    out.prefix=first;
    reef_setup(d,arena,first,o.lanes);
    out.solvent_rows=d.leading!=nullptr;
    out.fused_sites=d.site_for_component!=nullptr;
    TailStream tail;
    // The bonded kernel uses the previous position array. init()
    // has checked every incident endpoint for a virtual-site dependency.
    // Rejoin before reading any contribution from d.terms.
    out.overlap_bonded=independent_bonds && (first || d.n>=4096);
    if(first || out.overlap_bonded) tail.create();
    auto* side=out.overlap_bonded?&tail:nullptr;
    if(first && side && d.group_count && !d.leading && (!d.ns || d.site_for_component))
        d.pending=arena.alloc<float4>(first);

    if(d.pending) {
        vector<int> begin(first+1);
        download(begin.data(),d.offset,begin.size());
        vector<int> index(begin.back());
        if(!index.empty()) download(index.data(),d.adj,index.size());
        vector<uint4> tasks;
        const int nterms=d.nb+d.na+d.nd;
        const unsigned z=(4*nterms+127)&~127;
        float4 zero{};
        upload(d.terms+z,&zero,1);
        for(int i=0;i<first;++i) if(begin[i+1]-begin[i]>48) d.pending=nullptr;
        if(d.pending) {
            // Emit whole warps. Each record contains at most three
            // contributors of the same original 16-way reduction lane.
            auto emit=[&](int lo,int hi,int stride) {
                for(int i=0;i<first;++i) {
                    int n=begin[i+1]-begin[i];
                    if(n<lo || n>hi) continue;
                    for(int j=0;j<stride;++j) {
                        auto term=[&](int k) {return k<n?unsigned(index[begin[i]+k]):z;};
                        tasks.push_back(make_uint4(term(j),term(j+16),term(j+32),i));
                    }
                }
                while(tasks.size()&31) tasks.push_back(make_uint4(z,z,z,first));
                return int(tasks.size());
            };
            d.deep_count=emit(17,48,16);
            d.wide_count=emit(9,16,16);
            d.assign_count=emit(0,8,8);
            d.assign=arena.copy(tasks);
            const int stride=(first+31)&~31;
            const int sub=12;
            const int nrows=(48+sub-1)/sub*sub;
            vector<int> depth(stride);
            vector<unsigned> atlas(stride*nrows,z);
            vector<uint4> dest(nterms);
            for(int k=0;k<nterms;++k){
                unsigned a=(k&31)+(k>>5)*128;
                dest[k]=make_uint4(a,a+32,a+64,a+96);
            }
            for(int i=0;i<first;i++) {
                depth[i]=((begin[i+1]-begin[i]+sub-1)/sub)*sub;
                for(int j=begin[i];j<begin[i+1];j++) {
                    int a=index[j],k=(a>>7)*32+(a&31),axis=(a>>5)&3;
                    int pos=i+(j-begin[i])*stride;
                    atlas[pos]=a;
                    auto& m=dest[k];
                    auto& entry=axis==0?m.x:axis==1?m.y:axis==2?m.z:m.w;
                    check(entry==unsigned(a),"non-unique term writer");
                    entry=z+32+pos;
                }
            }
            vector<int> extra;
            vector<unsigned char> used(first);
            for(auto t:m.constraints)used[t.i]=used[t.j]=1;
            for(int i=0;i<first;i++) if(!used[i] && m.atoms[i].mass>0)extra.push_back(i);
            std::stable_sort(extra.begin(),extra.end(),[&](int i,int j){return depth[i]<depth[j];});
            d.side_n=int(extra.size());
            if(d.side_n)d.side_id=arena.copy(extra);
            d.head_n=first; d.planes=stride; d.term_base=z+32;
            d.depth=arena.copy(depth);
            if(d.nc && d.compact_solver()) {
                vector<Component> components(d.nc);
                download(components.data(),d.component,components.size());
                vector<int> mapping(d.nc*8,-1);
                if(d.site_for_component)download(mapping.data(),d.site_for_component,mapping.size());
                vector<uint4> vertices(d.nc*64,make_uint4(0,0,0,0));
                for(int h=0;h<d.nc;h++){
                    auto& c=components[h];
                    for(int k=0;k<c.n;k++){
                        auto t=(c.front_size==4 && k<32)?mapping[8*h+(k>>2)]:-1;
                        int i=c.id[k],other=-1;
                        double factor=0.;
                        if(t>=0) {
                            const auto& node=m.sites[t];
                            i=node.parent[k&3];other=node.i;factor=node.weight[k&3];
                        }
                        static_assert(sizeof(double)==8);
                        check(i>=0 && i<first && other<first && other<(1<<24)-1 &&
                              depth[i]<64,"invalid precompiled vertex");
                        uint4 a=make_uint4(i,(unsigned(other+1)<<6)|unsigned(depth[i]),0,0);
                        std::memcpy(&a.z,&factor,sizeof(double));
                        vertices[h*64+k]=a;
                    }
                }
                d.vertex_recipe=arena.copy(vertices);
            }
            if(true) {
                d.place=arena.copy(dest);
                // Every real slot is overwritten on woven steps. Padding
                // remains zero even across refresh or rejected replays.
                auto count=size_t(z)+32+size_t(stride)*nrows;
                d.terms=arena.alloc<float4>(count);
                cuda_check(cudaMemset(d.terms,0,count*sizeof(float4)));
            } else d.atlas=arena.copy(atlas);

        }
    }
    constexpr int goal=20;
    using Calendar=std::array<unsigned char,goal+1>;
    std::map<Calendar,StepGraph> plans;
    constexpr bool graph_enabled=true;

    // Host-visible events, the timing boundary and the terminal state all
    // wait for the stop flag. A failed step did not increment current_step.
    int recoveries=0,discarded=0,offset=0;
    for(int step=0;step<=o.steps;++step) {
        bool recover=false;
        bool visible=(trajectory && step%o.xtc_period==0) ||
                     (o.audit_every && step%o.audit_every==0);
        if(step && (step==o.steps || step==o.warmup || visible || step%100==0)) {
            cuda_check(cudaGetLastError());
            auto checkpoint=get(d.state);
            check_status(checkpoint);
            if(checkpoint.stopped) {
                int failed=checkpoint.current_step+1;
                check(0<failed && failed<step,"invalid replay cursor");
                ++recoveries; discarded+=step-failed;
                checkpoint.stopped=0;
                upload(d.state,&checkpoint,1);
                step=failed;
                visible=false;
                recover=true;
                // Recovery refreshes immediately, with the planned cadence still anchored at the start.
            } else check(checkpoint.current_step==step-1,"incorrect accepted step count");
        }
        if(step==o.steps)break;
        d.refresh=recover || visible || ((step-offset)%o.relist)==0;
        if(step==o.warmup && !recover) { // Do not redraw noise on retries.
            auto h=get(d.state);
            check_status(h);prebuilds=h.builds;
            start=Clock::now();
            draws(step,o.steps);
            begin.record();
        }
        if(int span=direct.length(step,o)) {
            direct.launch(d,span,step,m);
            step+=span-1;
            continue;
        }
        bool audit=o.audit_every && step%o.audit_every==0;
        int sample=step%o.log_every==0?step/o.log_every:(audit?nlog:-1);
        bool full=sample>=0 || (o.c.ensemble==Ensemble::NPT && step%o.c.pc_period==0);
        bool output=trajectory && step%o.xtc_period==0;
        bool center=o.com_period && step%o.com_period==0;
        // Reuse the unit thermostat and unchanged box between C-rescale
        // updates. One extra call resets the state after each coupling.
        bool prepare=step==0 || audit || (o.c.ensemble!=Ensemble::NVE &&
                     (o.c.barostat!=Barostat::CRescale ||
                     (step-1)%o.c.pc_period==0 || thermostat_due(step,o.c.tc_period) ||
                     thermostat_due(step-1,o.c.tc_period)));
        // Pressure and logged observables need both adjacent half steps.
        // V-rescale uses the immediately preceding half step only.
        int next=step+1;
        bool stochastic=crescale_due(step,o.c);
        bool need_next=next%o.log_every==0 || (o.audit_every && next%o.audit_every==0)
                     || (o.c.ensemble==Ensemble::NPT && next%o.c.pc_period==0
                         && (o.isotropic || !crescale_due(next,o.c)
                             || (trajectory && next%o.xtc_period==0)))
                     || (o.c.ensemble!=Ensemble::NVE && thermostat_due(next,o.c.tc_period));
        std::unique_ptr<Reference> ref;
        BoxState before{};
        // On graph-eligible steps full and need_next are in the graph key.
        // Audits, log samples, XTC and the final force call keep full output.
        const bool pressure_lite=full && sample<0 && !audit && !output && stochastic && !o.isotropic;
        // The unbatched path keeps the original audit and output callbacks.
        auto advance=[&](cudaStream_t stream,int argument,Data d,bool full,
                         bool prepare,bool need_next,bool center,bool stochastic,
                         bool pressure_lite,int sample) {
            d.tc_fast=prepare && side && !d.refresh && !audit && o.c.ensemble==Ensemble::NPT &&
                o.c.barostat==Barostat::CRescale && true;
            if(d.tc_fast) {
                d.tc_span=o.c.tc_period;
                d.tc_groups=cfg.groups;
                double span=dt*o.c.tc_period;
                d.tc_decay=std::exp(-span/o.c.tau_t);
                d.tc_var=-std::expm1(-span/o.c.tau_t)*kb*o.c.temperature*0.5;
            }
            d.woven=d.pending && !full && !d.refresh && !audit && !output && (!prepare || d.tc_fast);
            if(pressure_lite) forces<true,true>(d,o.lanes,first,side,stream);
            else if(full) forces<true>(d,o.lanes,first,side,stream);
            else forces<false>(d,o.lanes,first,side,stream);
            if(output) write_positions(step);
            if(audit) before=get(d.state);
            if(prepare && !d.tc_fast) coupling<<<1,1,0,stream>>>(d,cfg,argument);
            if(d.nc && !d.compact_solver()) propagate<<<blocks(d.n),width,0,stream>>>(d);
            if(pressure_lite) solve_and_finish_forces<true,true>(d,first,tail,o,stream);
            else if(full) solve_and_finish_forces<true>(d,first,tail,o,stream);
            else solve_and_finish_forces<false>(d,first,tail,o,stream);
            // Forces have joined, positions and incoming velocities are still intact.
            if(audit) ref=std::make_unique<Reference>(d,m,s,step);
            bool fused_publication=d.pending && d.ns && !stochastic && !full && !need_next &&
                                   (!prepare || o.c.ensemble==Ensemble::NVE);
            if(d.pending && d.ns && !stochastic && !fused_publication) {
                tail.fork(stream);
                next_sites<<<(d.ns*32+31)/32,32,0,tail.other>>>(d);
            }

            if(pressure_lite) {
                if(need_next && !center) {
                    pressure_reduce<true><<<blocks(d.n),width,0,stream>>>(d,size);
                    pressure_finish<true><<<1,width,0,stream>>>(d,cfg,argument,blocks(d.n));
                } else {
                    pressure_reduce<false><<<blocks(d.n),width,0,stream>>>(d,size);
                    pressure_finish<false><<<1,width,0,stream>>>(d,cfg,argument,blocks(d.n));
                }
            } else if(full || need_next) {
                if(stochastic) moments<Update::Predict><<<blocks(d.n),width,0,stream>>>(d);
                else moments<Update::Integrate><<<blocks(d.n),width,0,stream>>>(d);
                if(full) reduce_energy<<<blocks(size),width,0,stream>>>(d,size);
                finish<<<1,width,0,stream>>>(d,cfg,argument,full?blocks(size):0,sample);
            } else {
                // The prepare bit is part of the graph key. A skipped control
                // uses the unit thermostat and zero pressure velocity.
                if(!prepare || o.c.ensemble==Ensemble::NVE)
                    moments<Update::Integrate,false,true><<<(d.n+128-1)/128+(fused_publication?(d.ns+4-1)/4:0),128,0,stream>>>(d);
                else moments<Update::Integrate,false><<<blocks(d.n),width,0,stream>>>(d);
                if(o.c.ensemble==Ensemble::NPT && o.c.barostat==Barostat::ParrinelloRahman &&
                   step>0 && (step-1)%o.c.pc_period==0)
                    finish_box<<<1,1,0,stream>>>(d);
            }
            if(center) {
                momentum<<<blocks(d.n),width,0,stream>>>(d);
                center_velocities<<<blocks(d.n),width,0,stream>>>(d);
            }
            // COM removal precedes cell scaling. Keep the pre-scaling sample,
            // but use the actual velocities for the next kinetic half step.
            if(stochastic) {
                if(d.pending && d.ns) {
                    tail.fork(stream);
                    next_sites<<<(d.ns*32+31)/32,32,0,tail.other>>>(d);
                }
                if(need_next && (!pressure_lite || center)) moments<Update::Rescale><<<blocks(d.n),width,0,stream>>>(d);
                else moments<Update::Rescale,false><<<blocks(d.n),width,0,stream>>>(d);
            } else if(center && need_next) {
                moments<Update::Sample><<<blocks(d.n),width,0,stream>>>(d);
            }
            if(d.pending && d.ns && !fused_publication) tail.join(stream);
            if((center || (stochastic && !pressure_lite)) && need_next) {
                finish<<<1,width,0,stream>>>(d,cfg,-1,0,-1);
            }
        };
        if(graph_enabled && (o.c.ensemble==Ensemble::NVE ||
           (o.c.ensemble==Ensemble::NPT && o.c.barostat==Barostat::CRescale)) &&
           !audit && !output) {
            Calendar plan{};
            auto fingerprint=[](bool refresh,bool full,bool prepare,bool need_next,
                                bool center,bool stochastic,bool lite,int sample) {
                return static_cast<unsigned char>(int(refresh)+2*int(full)+
                    4*int(prepare)+8*int(need_next)+16*int(center)+32*int(stochastic)+
                    64*int(lite)+128*int(sample>=0));
            };
            plan[1]=fingerprint(d.refresh,full,prepare,need_next,center,stochastic,pressure_lite,sample);
            int count=1;
            const int first_step=step;
            for(;count<goal && count<o.steps-first_step;++count) {
                const int step=first_step+count;
                if(step==o.warmup || step%100==0 || (trajectory && step%o.xtc_period==0)
                   || (o.audit_every && step%o.audit_every==0))break;
                bool audit=o.audit_every && step%o.audit_every==0;
                int sample=step%o.log_every==0?step/o.log_every:(audit?nlog:-1);
                bool full=sample>=0 || (o.c.ensemble==Ensemble::NPT && step%o.c.pc_period==0);
                bool output=trajectory && step%o.xtc_period==0;
                bool center=o.com_period && step%o.com_period==0;
                // Reuse the unit thermostat and unchanged box between C-rescale
                // updates. One extra call resets the state after each coupling.
                bool prepare=step==0 || audit || (o.c.ensemble!=Ensemble::NVE &&
                             (o.c.barostat!=Barostat::CRescale ||
                             (step-1)%o.c.pc_period==0 || thermostat_due(step,o.c.tc_period) ||
                             thermostat_due(step-1,o.c.tc_period)));
                // Pressure and logged observables need both adjacent half steps.
                // V-rescale uses the immediately preceding half step only.
                int next=step+1;
                bool stochastic=crescale_due(step,o.c);
                bool need_next=next%o.log_every==0 || (o.audit_every && next%o.audit_every==0)
                             || (o.c.ensemble==Ensemble::NPT && next%o.c.pc_period==0
                         && (o.isotropic || !crescale_due(next,o.c)
                             || (trajectory && next%o.xtc_period==0)))
                             || (o.c.ensemble!=Ensemble::NVE && thermostat_due(next,o.c.tc_period));
                const bool pressure_lite=full && sample<0 && !audit && !output && stochastic && !o.isotropic;
                plan[count+1]=fingerprint(((step-offset)%o.relist)==0,full,prepare,need_next,
                                          center,stochastic,pressure_lite,sample);
            }
            plan[0]=static_cast<unsigned char>(count);
            plans[plan].replay([&](cudaStream_t stream) {
                for(int i=0;i<count;++i) {
                    int v=plan[i+1];
                    Data item=d;
                    item.refresh=(v&1)!=0;
                    advance(stream,replay_step,item,v&2,v&4,v&8,v&16,v&32,v&64,
                            v&128?-1-o.log_every:-1);
                }
            });
            out.graph_steps+=count;
            step+=count-1;
        } else
        {
            advance(nullptr,step,d,full,prepare,need_next,center,stochastic,pressure_lite,sample);
        }
        if(audit) {
            audit_step(*ref,m,g,o,d,before,sample);
            out.audits.push_back(ref->error);
        }
    }
    out.recoveries=recoveries;
    out.discarded=discarded;
    if(trajectory) {
        if(o.steps%o.xtc_period==0) {
            if(d.ns) sites<<<blocks(d.ns),width>>>(d);
            write_positions(o.steps);
        }
        trajectory->close();
    }
    if(o.steps) {
        end.record();
        cuda_check(cudaEventSynchronize(end.handle));
        download(out.log.data(),d.samples,out.log.size());
        out.seconds=std::chrono::duration<double>(Clock::now()-start).count();
        float ms;
        cuda_check(cudaEventElapsedTime(&ms,begin.handle,end.handle));
        out.device_ms=ms;
    }
    auto h=get(d.state);
    check_status(h);
    direct.save(o.out);
    out.builds=h.builds;out.timed_builds=h.builds-prebuilds;
    // Report terminal energy outside the measured integration window.
    d.refresh=true;
    forces<true>(d,o.lanes);
    cuda_check(cudaGetLastError());
    if(o.audit_every || o.steps==0) {
        Reference ref(d,m,s,o.steps);
        out.final_u=ref.u;out.audits.push_back(ref.error);
    } else {
        read_state(d,s);
        int count=size-d.nc;
        reduce_energy<<<blocks(count),width>>>(d,count);
        vector<double4> partial(blocks(count));
        download(partial.data(),d.partial,partial.size());
        for(auto val:partial) out.final_u+=val.w;
        check(std::isfinite(out.final_u),"non-finite terminal energy");
    }
    for(auto v:m.sites) {
        Vec vel{};
        for(int k=0;k<4;++k) vel+=s.v[v.parent[k]]*v.weight[k];
        s.v[v.i]=vel;
    }
    return out;
    };
    if(!changed) return solve(m,s,g);
    Model model=m;
    State state=s;
    Groups groups=g;
    for(int i=0;i<n;++i) {
        const int j=file_id[i];
        check(solver_id[j]==i,"non-bijective internal atom order");
        model.atoms[i]=m.atoms[j];
        if(!m.atom_names.empty()) model.atom_names[i]=m.atom_names[j];
        groups.index[i]=g.index[j];
        state.x[i]=s.x[j];
        state.v[i]=s.v[j];
    }
    auto remap=[&](int& i){i=solver_id.at(i);};
    for(auto& b:model.bonds) {remap(b.i);remap(b.j);}
    for(auto& a:model.angles) {remap(a.i);remap(a.j);remap(a.k);}
    for(auto& d:model.dihedrals) {remap(d.i);remap(d.j);remap(d.k);remap(d.l);}
    for(auto& p:model.excluded) {remap(p.i);remap(p.j);}
    model.build_exclusions();
    // All constraint endpoints and site parents precede begin.
    auto report=solve(model,state,groups);
    s.box=state.box;
    for(int i=0;i<n;++i) {
        s.x[file_id[i]]=state.x[i];
        s.v[file_id[i]]=state.v[i];
    }
    return report;

}
}
