#pragma once
// Host BGRA readback -> the guest's packed 16-bit linear color surface.
#include "gpu/texture.h"
#include <cstring>
#include <limits>

namespace gpu {
inline bool Linear16Readback(const TextureDesc& d) {
    if (!d.linear || d.depth != 1 || d.cube) return false;
    return d.format == 0x10 || d.format == 0x11 || d.format == 0x1C || d.format == 0x1D;
}

inline bool EncodeLinear16Readback(const TextureDesc& d, const uint8_t* bgra,
                                   size_t source_size, uint32_t source_pitch,
                                   std::vector<uint8_t>& encoded) {
    if (!Linear16Readback(d) || !bgra || !d.width || !d.height ||
        uint64_t(d.width) * 2 > d.pitch || uint64_t(d.width) * 4 > source_pitch) return false;
    const uint64_t source_needed = uint64_t(d.height - 1) * source_pitch + uint64_t(d.width) * 4;
    const uint64_t destination_needed = uint64_t(d.pitch) * d.height;
    if (source_needed > source_size || destination_needed > std::numeric_limits<uint32_t>::max()) return false;
    encoded.assign(size_t(destination_needed), 0);
    for (uint32_t y = 0; y < d.height; ++y) {
        for (uint32_t x = 0; x < d.width; ++x) {
            const uint8_t* p = bgra + size_t(y) * source_pitch + size_t(x) * 4;
            uint16_t value;
            switch (d.format) {
                case 0x10: // A1R5G5B5
                    value = uint16_t((p[0] >> 3) | ((p[1] >> 3) << 5) |
                                     ((p[2] >> 3) << 10) | ((p[3] >> 7) << 15)); break;
                case 0x1C: // X1R5G5B5 (unused high bit set)
                    value = uint16_t((p[0] >> 3) | ((p[1] >> 3) << 5) |
                                     ((p[2] >> 3) << 10) | 0x8000); break;
                case 0x11: // R5G6B5
                    value = uint16_t((p[0] >> 3) | ((p[1] >> 2) << 5) | ((p[2] >> 3) << 11)); break;
                default: // A4R4G4B4
                    value = uint16_t((p[0] >> 4) | ((p[1] >> 4) << 4) |
                                     ((p[2] >> 4) << 8) | ((p[3] >> 4) << 12)); break;
            }
            std::memcpy(encoded.data() + size_t(y) * d.pitch + size_t(x) * 2, &value, 2);
        }
    }
    return true;
}
} // namespace gpu
