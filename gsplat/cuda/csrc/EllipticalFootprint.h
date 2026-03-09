#pragma once

#include <ATen/core/Tensor.h>

namespace gsplat {

void launch_elliptical_footprint_kernel(
    const at::Tensor means2d, // [V, 2]
    const at::Tensor conics,  // [V, 3]
    const at::Tensor mask,    // [H, W] bool
    at::Tensor counts,        // [V] output
    float mahal_cutoff
);

} // namespace gsplat
