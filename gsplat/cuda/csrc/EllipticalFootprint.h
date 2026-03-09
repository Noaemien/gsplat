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

void launch_elliptical_footprint_batched_kernel(
    const at::Tensor means2d, // [K, N, 2]
    const at::Tensor conics,  // [K, N, 3]
    const at::Tensor masks,   // [K, H, W] bool
    const at::Tensor visible, // [K, N] bool
    at::Tensor counts,        // [K, N] output
    float mahal_cutoff
);

} // namespace gsplat
