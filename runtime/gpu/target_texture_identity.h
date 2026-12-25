#pragma once
#include "gpu/texture.h"
namespace gpu {
// An allocation may be recycled for a menu texture after a generated portrait
// or another offscreen target is freed. Its address alone is not its identity.
inline bool ColorTargetTextureCompatible(const TextureDesc& texture, const TextureDesc& rendered) {
    const auto& input = Format(texture.format);
    const auto& output = Format(rendered.format);
    return !texture.cube && texture.depth == 1 && !input.depth && !input.compressed &&
        texture.format != 0x0B && input.host != Host::None && output.host != Host::None &&
        !output.depth && !output.compressed &&
        texture.width == rendered.width && texture.height == rendered.height &&
        input.bits == output.bits;
}
}
