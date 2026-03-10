#pragma once

#include <ATen/core/Tensor.h>

namespace gsplat {

void launch_loss_map_generation_kernel(
    const at::Tensor rendered, // [K, H, W, 3]
    const at::Tensor gt,       // [K, H, W, 3]
    const float *grids_ptr,    // [K, 12, gH, gW] raw pointer (nullable)
    at::Tensor masks,          // [K, H, W] bool output
    int K, int H, int W,
    int gH, int gW,
    float threshold,
    bool use_grid
);

} // namespace gsplat
