#pragma once
#include "gpu/texture.h"
#include <memory>

namespace gpu::mods {
struct Image {
    uint32_t width = 0, height = 0;
    std::vector<std::vector<uint8_t>> levels;
};
// Cross-platform PNG pack v2 (WIC on Windows, zlib decoder on Linux). Called only for guest 2D colour textures, never render targets.
std::shared_ptr<Image> Find(const TextureDesc& d, const FormatInfo& fi,
                          const std::vector<uint8_t>& base);
bool Enabled();
}
