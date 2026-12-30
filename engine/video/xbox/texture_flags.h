#pragma once

#include <cstdint>

namespace gpu {
// Xbox-only variants of TexInfo::shadow, included in PixelKey. Low bits
// retain the guest D24/D16 format; upper bits select the sampler path.
constexpr uint8_t kShadowFormatMask = 3;
constexpr uint8_t kShadowFloat = 4;
constexpr uint8_t kShadowBilinear = 8;
}  // namespace gpu
