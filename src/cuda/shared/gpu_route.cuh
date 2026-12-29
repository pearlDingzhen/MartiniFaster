#pragma once
// Host side, included by resident.cu in mf::gpu::detail.
// Color classes are matchings. Each lane keeps its left vertex throughout
// the solve. Its right vertex is permuted between colors by a warp shuffle.
// For odd cycles use two copies of the graph, assigning each endpoint to
// both sides. Only the left vertices and one orientation of the virial survive.
bool make_routes(Component& c,vector<Edge>& edges) {
    if(c.colors>3) return false;
    vector<vector<int>> adjacent(c.n);
    vector<vector<Edge>> lists(3);
    for(int color=0;color<c.colors;++color) for(int lane=0;lane<32;++lane) {
        auto e=edges[c.offset+color*32+lane];
        if(e.i<0) continue;
        adjacent[e.i].push_back(e.j);
        adjacent[e.j].push_back(e.i);
        lists[color].push_back(e);
    }
    bool mirror=false;
    vector<int> side(c.n,-1),queue{0};
    side[0]=0;
    // Each concatenated graph has its own root. No cross-graph edges
    // are added and the permutation still follows the vertex IDs.
    for(int i=c.front_size;i<c.n;i+=c.front_size) {
        side[i]=0;
        queue.push_back(i);
    }
    for(size_t at=0;at<queue.size();++at) {
        int i=queue[at];
        for(int j:adjacent[i]) {
            if(side[j]==-1) {side[j]=side[i]^1;queue.push_back(j);}
            else if(side[j]==side[i]) mirror=true;
        }
    }
    if(queue.size()!=size_t(c.n)) return false;
    vector<int> left,right,index(c.n);
    for(int i=0;i<c.n;++i) {
        if(mirror || !side[i]) {index[i]=left.size();left.push_back(i);}
        if(mirror || side[i]) right.push_back(i);
    }
    if(left.size()>32 || right.size()>32) return false;
    // Complete each matching to a permutation of the same right slots.
    // Negative dummy indices need to be distinct even at zero degree.
    while(right.size()<32) right.push_back(-1-int(right.size()));
    int slots[3][32]{};
    int start=edges.size();
    edges.resize(start+96,Edge{-1,-1,0});
    for(int k=0;k<3;++k) {
        vector<int> unused=right;
        auto assign=[&](int i,int j,double length) {
            int lane=index[i];
            edges[start+k*32+lane]={i,j,length};
            slots[k][lane]=j;
            auto it=std::find(unused.begin(),unused.end(),j);
            check(it!=unused.end(),"not a matching");
            unused.erase(it);
        };
        for(auto e:lists[k]) {
            if(mirror || side[e.i]==0) assign(e.i,e.j,e.length);
            if(mirror || side[e.i]==1) assign(e.j,e.i,e.length);
        }
        for(int lane=0;lane<32;++lane) if(edges[start+k*32+lane].i<0) {
            slots[k][lane]=unused.back();
            unused.pop_back();
        }
    }
    // Bits 0..14 give the three incoming lanes. Bits 15..28 give the
    // final two output vertices plus one (zero suppresses an output).
    // Bit 29 identifies a mirrored graph for the constraint virial.
    for(int lane=0;lane<32;++lane) {
        unsigned route=0;
        for(int k=0;k<3;++k) {
            const int* prev=slots[(k+2)%3];
            int src=std::find(prev,prev+32,slots[k][lane])-prev;
            check(src<32,"invalid constraint permutation");
            route|=unsigned(src)<<(5*k);
        }
        if(size_t(lane)<left.size()) route|=unsigned(left[lane]+1)<<15;
        if(!mirror && slots[2][lane]>=0) route|=unsigned(slots[2][lane]+1)<<22;
        if(mirror) route|=1u<<29;
        c.route[lane]=route;
    }
    c.offset=start;
    c.colors=3;
    return true;
}

bool route_components(vector<Component>& components,vector<Edge>& edges) {
    auto trial=components;
    size_t original=edges.size();
    for(auto& c:trial) if(!make_routes(c,edges)) {
        edges.resize(original);
        return false;
    }
    components.swap(trial);
    return true;
}
