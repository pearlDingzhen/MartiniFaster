#include "xtc.hpp"
#include <stdexcept>
#ifdef MF_HAVE_XTC
#include <xdrfile_xtc.h>
#endif

namespace mf::gpu {
struct Trajectory::Impl {
#ifdef MF_HAVE_XTC
    XDRFILE* file=nullptr;
    std::unique_ptr<rvec[]> positions;
    ~Impl() {if(file) xdrfile_close(file);}
#endif
};
Trajectory::Trajectory(const Path& path):impl(std::make_unique<Impl>()) {
#ifdef MF_HAVE_XTC
    impl->file=xdrfile_open(path.c_str(),"w");
    if(!impl->file) throw std::runtime_error("cannot open "+path.string());
#else
    (void)path;
    throw std::runtime_error("XTC requires a build with -DMF_ENABLE_XTC=ON");
#endif
}
Trajectory::~Trajectory()=default;
void Trajectory::write(int step,const State& state) {
#ifdef MF_HAVE_XTC
    if(!impl->positions) impl->positions.reset(new rvec[state.x.size()]);
    matrix cell{};
    for(int k=0;k<3;++k) cell[k][k]=float(state.box[k]);
    for(size_t i=0;i<state.x.size();++i)
        for(int k=0;k<3;++k) impl->positions[i][k]=float(state.x[i][k]);
    if(write_xtc(impl->file,int(state.x.size()),step,float(step*dt),cell,impl->positions.get(),1000)!=exdrOK)
        throw std::runtime_error("XTC frame write failed");
#else
    (void)step;(void)state;
#endif
}
void Trajectory::close() {
#ifdef MF_HAVE_XTC
    auto* file=impl->file;
    impl->file=nullptr;
    if(file && xdrfile_close(file)) throw std::runtime_error("XTC close failed");
#endif
}
}
