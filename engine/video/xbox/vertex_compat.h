#pragma once

#include <array>
#include <cstring>
#include <string>
#include "gpu/nv2a_vertex.h"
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

// Resolve the layout once per draw. A missing stream reads the current
// attribute repeatedly; supplied streams step through AssembleConverted.
struct CompatBatch {
    const State& state;
    const Assembled& mesh;
    nv2a::Vec* dst;
    std::array<float, 3> fog;

    template<class Execute>
    void Run(Execute execute) const {
        const float* src[16];
        uint32_t step[16];
        for (unsigned r = 0; r < 16; ++r) {
            const bool supplied = (mesh.regs >> r) & 1;
            src[r] = supplied ? mesh.vertices.data() + mesh.elements[r].offset / sizeof(float) : state.vattr[r].data();
            step[r] = supplied ? mesh.buffers[0].stride / sizeof(float) : 0;
        }
        auto* out = dst;
        for (uint32_t i = 0; i < mesh.vertex_count; ++i) {
            nv2a::VertexProgram vp{state};
            for (unsigned r = 0; r < 16; ++r)
                std::memcpy(vp.in[r].c, src[r] + size_t(i) * step[r], sizeof(vp.in[r].c));
            execute(vp);
            std::memcpy(vp.out[5].c + 1, fog.data(), 3 * sizeof(float));
            for (int reg : kCompatOutputs) *out++ = vp.out[reg];
        }
    }
};
using CompatRunner = void (*)(const CompatBatch&);
#ifdef SHC_VERTEX_AOT
CompatRunner FindCompatRunner(const std::vector<uint32_t>& program);
bool RunCompatBatch(const CompatBatch& batch);
#endif
}  // namespace gpu
