#pragma once
#include "model.hpp"
#include <memory>
namespace mf::gpu {
class Trajectory {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Trajectory(const Path& file);
    ~Trajectory();
    void write(int step,const State& state);
    void close();
};
}
