#pragma once
// Host code shared verbatim between the CPU topology test and the CUDA build.
// Included within mf::gpu::detail (or within mf in the CPU test).
struct GoContact { int i,j; float c6,c12; };
struct GoProjection {
    vector<unsigned> clone; // one-based virtual id by massive owner, zero otherwise
    vector<GoContact> edge;
    Model compact;
    bool active() const {return !clone.empty();}
};
inline GoProjection project_go(const Model& m,bool sparse) {
    GoProjection out;
    if(m.sites.empty() || m.sites.size()>4096 || m.size()>1000000) return {};
    const int n=m.size(),nt=int(m.types.size());
    vector<int> role(nt,0);
    vector<unsigned char> virtual_id(n);
    auto excluded=[&](int i,int j){
        if(j<i) std::swap(i,j);
        auto& l=m.excluded_by_first.at(i);
        return std::binary_search(l.begin(),l.end(),j);
    };
    out.clone.assign(n,0);
    for(const auto& s:m.sites){
        int i=s.i,j=s.parent[0];
        if(i==j || m.atoms[i].mass!=0 || m.atoms[i].q!=0 || !(m.atoms[j].mass>0)) return {};
        if(out.clone[j] || virtual_id[i] || !excluded(i,j)) return {};
        for(int k=0;k<4;k++) if(s.parent[k]!=j || s.weight[k]!=0.25) return {};
        out.clone[j]=unsigned(i)+1u;
        virtual_id[i]=1;
    }
    // A site's only force may be its nonbonded force. Parents must be
    // ordinary mass-bearing particles. Other topologies retain echo.
    for(int i=0;i<n;i++){
        int t=m.atoms[i].type;
        if(!virtual_id[i] && !(m.atoms[i].mass>0)) return {};
        role[t]|=virtual_id[i]?2:1;
    }
    for(const auto& b:m.bonds) if(virtual_id[b.i] || virtual_id[b.j]) return {};
    for(const auto& a:m.angles) if(virtual_id[a.i] || virtual_id[a.j] || virtual_id[a.k]) return {};
    for(const auto& a:m.dihedrals) if(virtual_id[a.i] || virtual_id[a.j] || virtual_id[a.k] || virtual_id[a.l]) return {};
    for(const auto& a:m.constraints) if(virtual_id[a.i] || virtual_id[a.j]) return {};
    if(!sparse) return out;

    vector<int> real,id(nt,-1);
    for(int t=0;t<nt;t++) {
        if(role[t]==3) return {};
        if(role[t]==1) {id[t]=int(real.size());real.push_back(t);}
    }
    if(real.empty() || real.size()>31) return {};
    for(int t=0;t<nt;t++) if(role[t]==2) for(int u:real) {
        auto a=m.table[t*nt+u],b=m.table[u*nt+t];
        if(a.c6!=0 || a.c12!=0 || b.c6!=0 || b.c12!=0) return {};
    }
    // Check the original site exclusions, independently of the parent ones.
    // Include every nonzero entry irrespective of its initial separation.
    for(size_t a=0;a<m.sites.size();++a) for(size_t b=0;b<a;++b) {
        auto& s=m.sites[a]; auto& t=m.sites[b];
        if(excluded(s.i,t.i)) continue;
        auto c=m.lj(s.i,t.i),d=m.lj(t.i,s.i);
        if(c.c6!=d.c6 || c.c12!=d.c12) return {};
        if(c.c6==0 && c.c12==0) continue;
        out.edge.push_back({s.parent[0],t.parent[0],float(c.c6),float(c.c12)});
        if(out.edge.size()>m.sites.size()*16) return {};
    }
    if(out.edge.empty()) return {};
    auto& z=out.compact;
    z=m;
    z.types.clear();
    for(int i:real)z.types.push_back(m.types[i]);
    z.types.push_back("_zero_site_");
    int width=int(z.types.size());
    z.table.assign(width*width,LJ{0,0});
    for(int i:real) for(int j:real)
        z.table[id[i]*width+id[j]]=m.table[i*nt+j];
    for(auto& a:z.atoms)a.type=(role[a.type]==2?width-1:id[a.type]);
    return out;
}
