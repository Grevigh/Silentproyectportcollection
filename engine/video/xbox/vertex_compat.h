#pragma once

#include <array>
#include <string>
#include "gpu/vertex.h"

namespace gpu {
// A compact stream of the NV2A outputs consumed by the normal clip/fog epilogue.
// The last three fog lanes carry the radial coefficients (constant per draw).
inline constexpr int kCompatOutputs[] = {0, 3, 4, 5, 7, 8, 9, 10, 11, 12};
inline constexpr uint16_t kCompatRegs = [] {
    uint16_t bits = 0;
    for (int o : kCompatOutputs) bits |= uint16_t(1u << o);
    return bits;
}();
std::string CompatVertexHlsl();
std::array<float, 3> RadialFogCoefficients(const State& s);
}  // namespace gpu
