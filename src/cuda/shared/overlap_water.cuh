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
// Flatten the x axis on every rebuild. Neither a Cartesian position nor
// a fractional forecast changes. A spatial slot is its new flat index.
constexpr int foam_pitch=grid_cap*bin_cap;
constexpr int foam_plane=grid_cap*grid_cap;
constexpr int foam_parts=8;
static_assert(foam_pitch<4096 && 3*bin_cap<511 && grid_cap<=32);
static_assert(foam_parts==1 || foam_parts==2 || foam_parts==4 || foam_parts==8);

// Two 16-bit fields suffice for all x bins of a line. The third
// strip count follows from n. Reconstruct the rare ambiguous header
// from staging exactly, without walking beyond the allocated slots.
__device__ __forceinline__ unsigned tee_lengths(Data d,int b,int3 dim,unsigned raw) {
    unsigned n=raw&0xfffffu;
    if(n>bin_cap) return unsigned(bin_cap);
    if(n<64) return ((raw>>20)&63u)|((raw>>26)<<16);
    unsigned ab=0;
    #pragma unroll 1
    for(unsigned k=0;k<n;++k) {
        int r=foam_tee(d.foam_stage[b*bin_cap+k],dim);
        ab+=r==0?1u:r==1?65536u:0u;
    }
    return ab;
}
__global__ void group_water(Data d) {
    if(d.state->stopped) return;
    if(!d.state->rebuild) return;
    auto dim=d.state->dim;
    int lane=threadIdx.x&31;
    for(int b=ix()/32;b<dim.x*dim.y*dim.z;b+=gridDim.x*blockDim.x/32) {
        int line=b/dim.x,column=b-line*dim.x;
        int bx=line*dim.x+lane;
        unsigned raw=lane<dim.x?unsigned(d.bin_count[bx]):0u;
        unsigned ab=tee_lengths(d,bx,dim,raw);
        int nx=int(raw&0xfffffu);
        int actual=__shfl_sync(warp,nx,column);
        int n=min(actual,bin_cap);
        unsigned own=__shfl_sync(warp,ab,column);
        unsigned total=__reduce_add_sync(warp,ab);
        unsigned prev=__reduce_add_sync(warp,lane<column?ab:0u);
        int first=__reduce_add_sync(warp,lane<column?min(nx,bin_cap):0);
        // Each group of 4 (8) lanes computes the x cuts of one strip.
        int role=lane/foam_parts;
        int j=lane&(foam_parts-1);
        int start=role==0?int(prev&65535u):role==1?int(prev>>16):
                       first-int(prev&65535u)-int(prev>>16);
        int base_y=role==0?0:int(total&65535u)+(role==1?0:int(total>>16));
        // Empty bins skip the loop. All seven x8 prefixes then lie below 16.
        unsigned edge=0;
        const bool merge=n>32 && n<=64;
        int seen=0;
        for(int from=0;from<n;from+=32) {
            int slot=b*bin_cap+from+lane;
            bool in=from+lane<n;
            uint4 a=in?d.foam_stage[slot]:make_uint4(0,0,0,0);
            // Overflow: compact all valid staged entries into strip zero.
            int strip=actual>bin_cap?0:foam_tee(a,dim);
            int part=int((a.x*unsigned(dim.x))>>29);
            unsigned m0=__ballot_sync(warp,in && strip==0);
            unsigned m1=__ballot_sync(warp,in && strip==1);
            unsigned m2=__ballot_sync(warp,in && strip==2);
            unsigned same=strip==0?m0:strip==1?m1:m2;
            unsigned region=role==0?m0:role==1?m1:m2;
            unsigned less=(1u<<lane)-1u,cut=0;
            // Compute stable rank and the j-th prefix simultaneously.
            #pragma unroll
            for(int bit=1;bit<foam_parts;bit*=2) {
                unsigned zeros=~__ballot_sync(warp,part&bit);
                less=(part&bit)?(less|zeros):(less&zeros);
                cut=(j&bit)?(cut|zeros):(cut&zeros);
            }
            edge+=__popc(cut&region);
            int rank=__popc(less&same);
            if(merge) {
                // Merge by (strip, x cut, original slot). For another
                // 32-lane packet, all equal x keys go before us iff it is
                // the earlier packet. No extra stores or cross-warp sync.
                { int remote=from^32;
                    bool valid=remote+lane<n;
                    uint4 q=valid?d.foam_stage[b*bin_cap+remote+lane]:make_uint4(0,0,0,0);
                    int s=actual>bin_cap?0:foam_tee(q,dim);
                    int p=int((q.x*unsigned(dim.x))>>29);
                    unsigned r0=__ballot_sync(warp,valid && s==0);
                    unsigned r1=__ballot_sync(warp,valid && s==1);
                    unsigned r2=__ballot_sync(warp,valid && s==2);
                    unsigned r=strip==0?r0:strip==1?r1:r2;
                    unsigned before=remote<from?~0u:0u;
                    #pragma unroll
                    for(int bit=1;bit<foam_parts;bit*=2) {
                        unsigned zeros=~__ballot_sync(warp,p&bit);
                        before=(part&bit)?(before|zeros):(before&zeros);
                    }
                    rank+=__popc(r&before);
                }
            }
            int origin=__shfl_sync(warp,start+base_y+(merge?0:seen),strip*foam_parts);
            int compact=line*foam_pitch+origin+rank;
            seen+=__popc(region);
            if(in) {
                int id=int(a.w&0xfffffu);
                d.bin[compact]=d.pos[id];
                d.forecast[compact]=a;
                d.owner[compact]=id;
                d.slot[id]=compact;
            }
            if(!d.group_count) continue;
            bool w=from+lane<n && (a.w&0x100000u)!=0;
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
            slot=__shfl_sync(warp,compact,key&31);
            int owner=int(__shfl_sync(warp,a.w,key&31)&0xfffffu);
            if(lane<((count+share-1)/share)*share)
                d.surf_ids[dest]=lane<count?owner:-1;
            if(lane<count) {
                d.member[dest]=slot;
                d.group_index[owner-d.wbegin]=dest;
            } else if(lane<((count+share-1)/share)*share) d.member[dest]=-1;
        }
        unsigned field=((edge&15u)<<(4*j))+((j && edge<16)?2u:0u);
        #pragma unroll
        for(int bit=1;bit<foam_parts;bit*=2)
            field+=__shfl_xor_sync(warp,field,bit);
        unsigned edges=field;
        if(!lane) d.prior[b]=n;
        if(j==0 && role<3) {
            int len=role==0?int(own&65535u):role==1?int(own>>16):
                           n-int(own&65535u)-int(own>>16);
            // The header represents strips shorter than 32 in globally sorted cells.
            if(n>64 || len>=32) edges=1u;
            int meta=3*(column*foam_plane+line)+role;
            d.foam_meta[meta]=make_uint2((unsigned(base_y)<<20)|
                               (unsigned(start)<<8)|unsigned(len),edges);
        }
    }
}
struct FoamLine {
    int origin,offset,split,count;
};
__device__ __forceinline__ int foam_prefix(uint2 info,int part,bool right) {
    int n=int(info.x&255u);
    if(part==0) return 0;
    if(part>=foam_parts) return n;
    if(info.y&1u) return right?n:0;
    return int((info.y>>(4*part))&15u)+(part>int((info.y>>1)&7u)?16:0);
}
__device__ __forceinline__ FoamLine foam_line(Data d,int3 c,int3 dim,
        float3 unit,float radius,uint3 low,uint3 high,int lane) {
    if(lane>=27) return {};
    int strip=lane%3,y=(lane/3)%3-1,z=lane/9-1;
    int line=wrap(c.z+z,dim.z)*dim.y+wrap(c.y+y,dim.y);
    int base=3*line+strip;
    uint2 left=d.foam_meta[wrap(c.x-1,dim.x)*(3*foam_plane)+base];
    uint2 center=d.foam_meta[c.x*(3*foam_plane)+base];
    uint2 right=d.foam_meta[wrap(c.x+1,dim.x)*(3*foam_plane)+base];
    float ymin=float(low.y*unsigned(dim.y))*0x1p-32f;
    float ymax=float(high.y*unsigned(dim.y))*0x1p-32f;
    float zmin=float(low.z*unsigned(dim.z))*0x1p-32f;
    float zmax=float(high.z*unsigned(dim.z))*0x1p-32f;
    float ly=y+(strip?1.f/3.f:0.f),hy=y+(strip?1.f:1.f/3.f);
    float lz=z+(strip==2?.5f:0.f),hz=z+(strip==1?.5f:1.f);
    float gy=fmaxf(0.f,fmaxf(ymin-hy,ly-ymax));
    float gz=fmaxf(0.f,fmaxf(zmin-hz,lz-zmax));
    float dy=dim.y==3?0.f:gy*__int_as_float(d.prior[uncertain+5]);
    float dz=dim.z==3?0.f:gz*__int_as_float(d.prior[uncertain+6]);
    float limit=radius+1e-4f;
    float remaining=limit*limit-dy*dy-dz*dz;
    float half_x=sqrtf(fmaxf(0.f,remaining))*__int_as_float(d.prior[uncertain+4]);
    float lo=float(low.x*unsigned(dim.x))*0x1p-32f;
    float hi=float(high.x*unsigned(dim.x))*0x1p-32f;
    float x0=dim.x==3?-1.f:lo-half_x-0x1p-16f;
    float x1=dim.x==3? 2.f:hi+half_x+0x1p-16f;
    bool l=x0<0.f, r=x1>1.f;
    int drop=__float2int_rd(__saturatef(l?x0+1.f:x0)*foam_parts);
    int take=__float2int_ru(__saturatef(r?x1-1.f:x1)*foam_parts);
    uint2 first=l?left:center, final=r?right:center;
    int a=int((first.x>>8)&4095u)+foam_prefix(first,drop,false);
    int b=int((final.x>>8)&4095u)+foam_prefix(final,take,true);
    bool crosses=(l && c.x==0) || (r && c.x==dim.x-1);
    unsigned last=c.x==0?left.x:center.x;
    int pitch=int((last>>8)&4095u)+int(last&255u);
    int count=remaining>=0.f?b-a+(crosses?pitch:0):0;
    return {line*foam_pitch+int(left.x>>20),a,crosses?pitch-a:511,count};
}
__device__ __forceinline__ FoamLine foam_arch(Data d,int3 c,int3 dim,
        float3 unit,float radius,const uint4* p,int lane) {
    if(lane>=27) return {};
    int strip=lane%3,y=(lane/3)%3-1,z=lane/9-1;
    int line=wrap(c.z+z,dim.z)*dim.y+wrap(c.y+y,dim.y);
    int base=3*line+strip;
    uint2 left=d.foam_meta[wrap(c.x-1,dim.x)*(3*foam_plane)+base];
    uint2 center=d.foam_meta[c.x*(3*foam_plane)+base];
    uint2 right=d.foam_meta[wrap(c.x+1,dim.x)*(3*foam_plane)+base];
    float ly=y+(strip?1.f/3.f:0.f),hy=y+(strip?1.f:1.f/3.f);
    float lz=z+(strip==2?.5f:0.f),hz=z+(strip==1?.5f:1.f);
    float lo=2.f,hi=-1.f;
    float limit=radius+1e-4f;
    #pragma unroll
    for(int m=0;m<2;m++) {
        uint4 low=p[2*m],high=p[2*m+1];
        #pragma unroll
        for(int ignored=0;ignored<1;ignored++) {
            uint4 a=low,b=high;
            low=make_uint4(min(a.x,b.x),min(a.y,b.y),min(a.z,b.z),0);
            high=make_uint4(max(a.x,b.x),max(a.y,b.y),max(a.z,b.z),0);
        }
        float ymin=float(low.y*unsigned(dim.y))*0x1p-32f;
        float ymax=float(high.y*unsigned(dim.y))*0x1p-32f;
        float zmin=float(low.z*unsigned(dim.z))*0x1p-32f;
        float zmax=float(high.z*unsigned(dim.z))*0x1p-32f;
        float gy=fmaxf(0.f,fmaxf(ymin-hy,ly-ymax));
        float gz=fmaxf(0.f,fmaxf(zmin-hz,lz-zmax));
        float dy=dim.y==3?0.f:gy*__int_as_float(d.prior[uncertain+5]);
        float dz=dim.z==3?0.f:gz*__int_as_float(d.prior[uncertain+6]);
        float remaining=limit*limit-dy*dy-dz*dz;
        float half_x=sqrtf(fmaxf(0.f,remaining))*__int_as_float(d.prior[uncertain+4]);
        float xmin=float(low.x*unsigned(dim.x))*0x1p-32f;
        float xmax=float(high.x*unsigned(dim.x))*0x1p-32f;
        lo=fminf(lo,remaining>=0.f?xmin-half_x:2.f);
        hi=fmaxf(hi,remaining>=0.f?xmax+half_x:-1.f);
    }
    float remaining=hi-lo;
    float half_x=0.f;
    float x0=dim.x==3?-1.f:lo-half_x-0x1p-16f;
    float x1=dim.x==3? 2.f:hi+half_x+0x1p-16f;
    bool l=x0<0.f, r=x1>1.f;
    int drop=__float2int_rd(__saturatef(l?x0+1.f:x0)*foam_parts);
    int take=__float2int_ru(__saturatef(r?x1-1.f:x1)*foam_parts);
    uint2 first=l?left:center, final=r?right:center;
    int a=int((first.x>>8)&4095u)+foam_prefix(first,drop,false);
    int b=int((final.x>>8)&4095u)+foam_prefix(final,take,true);
    bool crosses=(l && c.x==0) || (r && c.x==dim.x-1);
    unsigned last=c.x==0?left.x:center.x;
    int pitch=int((last>>8)&4095u)+int(last&255u);
    int count=remaining>=0.f?b-a+(crosses?pitch:0):0;
    return {line*foam_pitch+int(left.x>>20),a,crosses?pitch-a:511,count};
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
    FoamLine line=foam_arch(d,c,dim,unit,radius,p,lane);
    const bool flat=dim.x>=4 && dim.y>=4 && dim.z>=4 &&
                    unit.x*0x1p32f<=2.5f*dim.x &&
                    unit.y*0x1p32f<=2.5f*dim.y &&
                    unit.z*0x1p32f<=2.5f*dim.z;
    float4 plane[share];
    #pragma unroll
    for(int m=1;m<share;++m) {
        float3 arm=displacement(p[m],p[0],unit);
        plane[m]=make_float4(2.f*arm.x,2.f*arm.y,2.f*arm.z,squared(arm));
    }
    // For |arm| <= 2.5 sqrt(3) and |r| <= 5 sqrt(3), this guard
    // exceeds the propagated FP32 error of the alternate expression.
    float plane_radius=radius*radius+0x1p-12f;

    unsigned cells=__ballot_sync(warp,line.count>0);
    // Low 21 bits are the candidate slot. One high bit per center
    // records that center's exact radius test at build time.
    int count=0;
    {
        __shared__ int2 foam_water[width/32][27];
        int2* table=foam_water[threadIdx.x/32];
        int scan=line.count;
        #pragma unroll
        for(int stride=1;stride<=16;stride*=2) {
            int other=__shfl_up_sync(warp,scan,stride);
            if(lane>=stride) scan+=other;
        }
        int n=__shfl_sync(warp,scan,26);
        int begin=scan-line.count;
        int here=__popc(cells&((1u<<lane)-1));
        __syncwarp();
        if(line.count) {
            int jump=line.offset+line.split;
            int after=begin+line.split;
            table[here]=make_int2(line.origin+line.offset-begin,(after<<12)|jump);
        }
        __syncwarp();
        if(flat) {
        int prior=-1;
        for(int k=0;k<n;k+=32) {
            unsigned marker=line.count && (begin&~31)==k?1u<<(begin&31):0u;
            unsigned mask_start=__reduce_or_sync(warp,marker);
            int which=prior+__popc(mask_start&((2u<<lane)-1));
            prior+=__popc(mask_start);
            int2 mapping=table[which];
            int slot=k+lane+mapping.x-((k+lane>=(mapping.y>>12))?(mapping.y&4095):0);
            uint4 q=k+lane<n?d.forecast[slot]:p[0];
            unsigned bits=0;
            float3 dr=displacement(p[0],q,unit);
            float first=squared(dr);
            #pragma unroll
            for(int m=0;m<share;++m) {
                float d2=first;
                if(m) {
                    auto f=plane[m];
                    d2+=__fmaf_rn(dr.x,f.x,__fmaf_rn(dr.y,f.y,__fmaf_rn(dr.z,f.z,f.w)));
                }
                if(center[m]>=0 && center[m]!=slot && d2<plane_radius) bits|=1u<<m;
            }
            bool keep=k+lane<n && bits;
            unsigned mask=__ballot_sync(warp,keep);
            int at=count+__popc(mask&((1u<<lane)-1));
            if(keep && at<d.gpitch) {
                unsigned cls=d.water_class?d.water_class[d.stride<=type_limit?((q.w>>21)&1023u):(d.bin[slot].w&65535u)]:((q.w>>21)&31u);
                d.shared_row[group*d.gpitch+at]=(cls<<25)|(bits<<id_bits)|unsigned(slot);
            }
            count+=__popc(mask);
        }
        } else {
        int prior=-1;
        for(int k=0;k<n;k+=32) {
            unsigned marker=line.count && (begin&~31)==k?1u<<(begin&31):0u;
            unsigned mask_start=__reduce_or_sync(warp,marker);
            int which=prior+__popc(mask_start&((2u<<lane)-1));
            prior+=__popc(mask_start);
            int2 mapping=table[which];
            int slot=k+lane+mapping.x-((k+lane>=(mapping.y>>12))?(mapping.y&4095):0);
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
                unsigned cls=d.water_class?d.water_class[d.stride<=type_limit?((q.w>>21)&1023u):(d.bin[slot].w&65535u)]:((q.w>>21)&31u);
                d.shared_row[group*d.gpitch+at]=(cls<<25)|(bits<<id_bits)|unsigned(slot);
            }
            count+=__popc(mask);
        }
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
template<bool full,bool load_only=false>
__device__ __forceinline__ void water_union(Data d,int index,int step) {
    int lane=threadIdx.x&(water_lanes-1);
    float3 unit=single(d.state->box*(1/pair::period));
    constexpr float uc=float(1/(rc*rc*rc*rc*rc*rc));
    auto row=d.water_table;
    int pl=threadIdx.x&31;
    auto palette=row[pl];
    if constexpr(!full) {palette.c12*=12.f;palette.c6*=6.f;}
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
            // A masked lane still reads a live, initialized center slot.
            unsigned code=k+lane<n?d.shared_row[group*d.gpitch+k+lane]:unsigned(center[0]);
            uint4 q=d.bin[code&id_mask];
            int index_type=int(code>>25);
            float c6=__shfl_sync(warp,palette.c6,index_type);
            float c12=__shfl_sync(warp,palette.c12,index_type);
            #pragma unroll
            for(int m=0;m<share;++m) {
                auto r=displacement(p[m],q,unit);
                float r2=squared(r);
                bool take=(code&(1u<<(id_bits+m))) && r2<float(rc*rc);
                float t=(take?pair_reciprocal(r2):0.f),h=t*t*t;
                float scale=full?6*t*h*(2*c12*h-c6):(t*h)*(c12*h-c6);
                float x=scale*r.x,y=scale*r.y,z=scale*r.z;
                fx[m]+=x;fy[m]+=y;fz[m]+=z;
                if constexpr(full) {
                    wx[0]+=x*r.x;wy[0]+=y*r.y;wz[0]+=z*r.z;
                    if constexpr(!load_only) u[0]+=take?(h-uc)*(c12*(h+uc)-c6):0.f;
                    if constexpr(!load_only) count[m]+=take;
                }
            }
        }
        if constexpr(!full || load_only) {
            constexpr int hi=8,lo=4;
            auto scatter=[&](float a,float b,float c,float e) {
                auto split=[&](float left,float right,int bit) {
                    float keep=(lane&bit)?right:left;
                    float send=(lane&bit)?left:right;
                    return keep+__shfl_xor_sync(warp,send,bit,16);
                };
                float ac=split(a,c,hi),be=split(b,e,hi);
                float z=split(ac,be,lo);
                z+=__shfl_xor_sync(warp,z,2,16);
                z+=__shfl_xor_sync(warp,z,1,16);
                return z;
            };
            int dest=lane>>2;
            int id=d.surf_ids[group*share+dest];
            Vec f{scatter(fx[0],fx[1],fx[2],fx[3]),scatter(fy[0],fy[1],fy[2],fy[3]),
                  scatter(fz[0],fz[1],fz[2],fz[3])};
            if(valid && !(lane&3) && id>=0) d.f[id]=f;
            if constexpr(full && load_only) {
                float x=sum<water_lanes>(wx[0]+wy[0]),z=sum<water_lanes>(wz[0]);
                if(valid && !lane)d.ew[d.wbegin+group]=make_double4(.5*x,0.,.5*z,0.);
            }
        } else {
            // Only a full energy sample needs a per-center pair count.
            #pragma unroll
            for(int m=0;m<share;++m) {
                int i=d.surf_ids[group*share+m];
                Vec f{sum<water_lanes>(fx[m]),sum<water_lanes>(fy[m]),sum<water_lanes>(fz[m])};
                if(valid && !lane && i>=0) d.f[i]=f;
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
