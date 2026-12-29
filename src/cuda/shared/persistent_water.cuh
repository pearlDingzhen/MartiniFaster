#pragma once
// Included inside mf::gpu::detail, after the fixed-point geometry helpers.
constexpr int share=4;
constexpr int water_lanes=16, nb_block=64;
static_assert(share+id_bits<=32 && 32%share==0);
static_assert(water_lanes==16 && nb_block%32==0);
__host__ __device__ inline int regular_blocks(int n,int lanes) {
    // Keep block zero even in pure W. Its first thread updates the step counter.
    int blocks=(n*lanes+nb_block-1)/nb_block;
    return blocks>1?blocks:1;
}
// All members come from one spatial bin. On a rebuild, compact true W
// beads and order them by their subcell within that bin. Both the grouped
// list and its mask refer to these frozen slots until the next rebuild.
__device__ inline unsigned spread_bits(unsigned x) {
    x>>=29;
    return (x&1u)|((x&2u)<<2)|((x&4u)<<4);
}
// 3-bit Morton code to hilbert rank on the same 8 x 8 x 8 grid.
__device__ const unsigned short order_table[512]={
    0,1,7,6,3,2,4,5,30,29,25,26,31,28,24,27,
    8,15,9,14,11,12,10,13,16,19,17,18,23,20,22,21,
    60,61,59,58,63,62,56,57,32,35,39,36,33,34,38,37,
    52,51,53,50,55,48,54,49,40,43,41,42,47,44,46,45,
    482,481,485,486,483,480,484,487,510,511,505,504,509,508,506,507,
    492,495,493,494,491,488,490,489,496,503,497,502,499,500,498,501,
    476,479,475,472,477,478,474,473,450,451,453,452,449,448,454,455,
    468,471,469,470,467,464,466,465,460,459,461,458,463,456,462,457,
    246,247,241,240,245,244,242,243,248,255,249,254,251,252,250,253,
    238,239,237,236,233,232,234,235,230,225,229,226,231,224,228,227,
    202,203,205,204,201,200,206,207,196,195,197,194,199,192,198,193,
    214,215,213,212,209,208,210,211,216,223,219,220,217,222,218,221,
    256,263,257,262,259,260,258,261,264,265,271,270,267,266,268,269,
    286,281,285,282,287,280,284,283,272,273,275,274,279,278,276,277,
    316,315,317,314,319,312,318,313,308,309,307,306,311,310,304,305,
    288,295,291,292,289,294,290,293,296,297,299,298,303,302,300,301,
    64,65,67,66,71,70,68,69,94,93,95,92,89,90,88,91,
    124,125,127,126,123,122,120,121,96,99,97,98,103,100,102,101,
    72,79,75,76,73,78,74,77,80,83,87,84,81,82,86,85,
    116,115,119,112,117,114,118,113,104,107,111,108,105,106,110,109,
    418,417,419,416,421,422,420,423,446,447,445,444,441,440,442,443,
    412,415,413,414,411,408,410,409,386,387,385,384,389,388,390,391,
    428,431,427,424,429,430,426,425,432,439,435,436,433,438,434,437,
    404,407,403,400,405,406,402,401,396,395,399,392,397,394,398,393,
    128,131,129,130,135,132,134,133,188,191,189,190,187,184,186,185,
    158,159,157,156,153,152,154,155,160,161,163,162,167,166,164,165,
    136,139,143,140,137,138,142,141,180,183,179,176,181,182,178,177,
    144,151,147,148,145,150,146,149,168,175,171,172,169,174,170,173,
    320,323,321,322,327,324,326,325,380,383,381,382,379,376,378,377,
    350,351,349,348,345,344,346,347,352,353,355,354,359,358,356,357,
    328,331,335,332,329,330,334,333,372,375,371,368,373,374,370,369,
    336,343,339,340,337,342,338,341,360,367,363,364,361,366,362,365
};
__global__ void group_water(Data d) {
    if(!d.state->rebuild) return;
    auto dim=d.state->dim;
    int lane=threadIdx.x&31;
    for(int b=ix()/32;b<dim.x*dim.y*dim.z;b+=gridDim.x*blockDim.x/32) {
        int n=min(bin_cap,d.bin_count[b]);
        for(int from=0;from<n;from+=32) {
            int slot=b*bin_cap+from+lane;
            uint4 a=from+lane<n?d.forecast[slot]:make_uint4(0,0,0,0);
            bool w=from+lane<n && int(a.w)==d.wtype;
            unsigned active=__ballot_sync(warp,w);
            if(!active) continue;
            int count=__popc(active);
            int base=0;
            if(!lane) base=atomicAdd(d.group_count,(count+share-1)/share);
            base=__shfl_sync(warp,base,0);
            int dest=base*share+lane;
            // Sort 3-bit cell-local coordinates in Morton order. The low
            // five bits are the original lane, also the tie breaker.
            unsigned key=spread_bits(a.x*dim.x)|(spread_bits(a.y*dim.y)<<1)|(spread_bits(a.z*dim.z)<<2);
            key=order_table[key];
            key=((w?key:512)<<5)|lane;
            #pragma unroll
            for(int k=2;k<=32;k*=2) {
                #pragma unroll
                for(int j=k/2;j;j/=2) {
                    unsigned other=__shfl_xor_sync(warp,key,j);
                    bool high=bool(lane&k)!=bool(lane&j);
                    key=high?max(key,other):min(key,other);
                }
            }
            slot=b*bin_cap+from+(key&31);
            if(lane<count) {
                d.member[dest]=slot;
                d.group_index[d.owner[slot]-d.wbegin]=dest;
            } else if(lane<((count+share-1)/share)*share) d.member[dest]=-1;
        }
    }
}
__device__ inline void make_union(Data d,int group,int3 dim,float3 unit,float radius) {
    int lane=threadIdx.x&31;
    uint4 p[share];
    int center[share];
    #pragma unroll
    for(int m=0;m<share;++m) {
        center[m]=d.member[group*share+m];
        p[m]=d.forecast[center[m]>=0?center[m]:center[0]];
    }
    // Every member comes from the same cell. The 27-cell stencil
    // contains every member's Verlet sphere, including periodic images.
    int3 c=cell(p[0],dim);
    int x=lane%3-1,y=(lane/3)%3-1,z=lane/9-1;
    int b=bin_id(wrap(c.x+x,dim.x),wrap(c.y+y,dim.y),wrap(c.z+z,dim.z),dim);
    int size=min(bin_cap,d.bin_count[b]);
    unsigned cells=__ballot_sync(warp,lane<27 && size);
    // Low 21 bits are the candidate slot. One high bit per center
    // records that center's exact radius test at build time.
    int count=0;
    while(cells) {
        int desc=__shfl_sync(warp,b*256+size,__ffs(cells)-1);
        cells&=cells-1;
        int n=desc&255;
        for(int k=0;k<n;k+=32) {
            int slot=(desc>>8)*bin_cap+k+lane;
            uint4 q=k+lane<n?d.forecast[slot]:p[0];
            unsigned bits=0;
            #pragma unroll
            for(int m=0;m<share;++m) {
                bool take=center[m]>=0 && center[m]!=slot && squared(displacement(p[m],q,unit))<radius*radius;
                if(take) bits|=1u<<m;
            }
            bool keep=k+lane<n && bits;
            unsigned mask=__ballot_sync(warp,keep);
            int at=count+__popc(mask&((1u<<lane)-1));
            if(keep && at<d.gpitch) {
                unsigned cls=d.water_class?d.water_class[q.w&65535]:0;
                d.shared_row[group*d.gpitch+at]=(cls<<25)|(bits<<id_bits)|unsigned(slot);
            }
            count+=__popc(mask);
        }
    }
    if(!lane) {
        if(count>d.gpitch) {fail(d,12);count=0;}
        d.shared_size[group]=count;
    }
}
// A lane reads one candidate and one exact W-X coefficient pair, reused
// for each of the nearby centers. A set mask bit is necessary but never
// sufficient: always check the actual distance at this step.
template<bool full>
__device__ __forceinline__ void water_union(Data d,int index,int step) {
    int lane=threadIdx.x&(water_lanes-1);
    float3 unit=single(d.state->box*(1/pair::period));
    constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
    auto row=d.water_table;
    int pl=threadIdx.x&31;
    auto palette=row[pl];
    // Two groups share a warp-wide palette. An odd final group needs
    // the second half warp to load coefficients and execute every shuffle.
    for(int gid=index/water_lanes;(gid&~1)<*d.group_count;gid+=step/water_lanes) {
        bool valid=gid<*d.group_count;
        int group=valid?gid:0;
        uint4 p[share];
        int center[share],count[share]={};
        float fx[share]={},fy[share]={},fz[share]={},wx[1]={},wy[1]={},wz[1]={},u[1]={};
        #pragma unroll
        for(int m=0;m<share;++m) {
            center[m]=d.member[group*share+m];
            p[m]=d.bin[center[m]>=0?center[m]:center[0]];
        }
        int n=d.shared_size[group];
        int end=max(n,__shfl_xor_sync(warp,n,water_lanes));
        for(int k=0;k<end;k+=water_lanes) {
            unsigned code=k+lane<n?d.shared_row[group*d.gpitch+k+lane]:0;
            uint4 q=code?d.bin[code&id_mask]:p[0];
            int index_type=d.water_class?int(code>>25):int(q.w&31);
            float c6=__shfl_sync(warp,palette.c6,index_type);
            float c12=__shfl_sync(warp,palette.c12,index_type);
            #pragma unroll
            for(int m=0;m<share;++m) {
                auto r=displacement(p[m],q,unit);
                float r2=squared(r);
                bool take=(code&(1u<<(id_bits+m))) && r2<float(rc*rc);
                float t=(take?__fdividef(1.f,r2):0.f),h=t*t*t;
                float scale=6*t*h*(2*c12*h-c6);
                float x=scale*r.x,y=scale*r.y,z=scale*r.z;
                fx[m]+=x;fy[m]+=y;fz[m]+=z;
                if constexpr(full) {
                    wx[0]+=x*r.x;wy[0]+=y*r.y;wz[0]+=z*r.z;
                    u[0]+=take?(h-uc)*(c12*(h+uc)-c6):0.f;
                    count[m]+=take;
                }
            }
        }
        #pragma unroll
        for(int m=0;m<share;++m) {
            int i=center[m]>=0?d.owner[center[m]]:-1;
            Vec f{sum<water_lanes>(fx[m]),sum<water_lanes>(fy[m]),sum<water_lanes>(fz[m])};
            if(valid && !lane && i>=0) d.f[i]=f;
            if constexpr(full) {
                auto e=make_double4(m<1?.5*sum<water_lanes>(wx[0]):0.0,m<1?.5*sum<water_lanes>(wy[0]):0.0,m<1?.5*sum<water_lanes>(wz[0]):0.0,m<1?.5*sum<water_lanes>(u[0]):0.0);
                int pairs=sum<water_lanes>(count[m]);
                if(valid && !lane && i>=0) {
                    d.ew[i]=e;
                    d.pairs[i]=pairs;
                }
            }
        }
    }
}
