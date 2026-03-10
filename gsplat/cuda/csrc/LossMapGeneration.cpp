#include <ATen/TensorUtils.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h>

#include <ATen/Functions.h>

#include "Common.h"
#include "LossMapGeneration.h"
#include "Ops.h"

namespace gsplat {

at::Tensor loss_map_generation(
    const at::Tensor rendered,            // [K, H, W, 3]
    const at::Tensor gt,                  // [K, H, W, 3]
    const at::optional<at::Tensor> grids, // [K, 12, gH, gW] or nullopt
    float threshold
) {
    DEVICE_GUARD(rendered);
    CHECK_INPUT(rendered);
    CHECK_INPUT(gt);

    TORCH_CHECK(rendered.dim() == 4 && rendered.size(3) == 3,
                "rendered must be [K, H, W, 3]");
    TORCH_CHECK(gt.dim() == 4 && gt.size(3) == 3,
                "gt must be [K, H, W, 3]");
    TORCH_CHECK(rendered.sizes() == gt.sizes(),
                "rendered and gt must have the same shape");

    int K = rendered.size(0);
    int H = rendered.size(1);
    int W = rendered.size(2);

    bool use_grid = false;
    int gH = 0, gW = 0;
    const float *grids_ptr = nullptr;

    if (grids.has_value()) {
        CHECK_INPUT(grids.value());
        TORCH_CHECK(grids.value().dim() == 4 && grids.value().size(1) == 12,
                    "grids must be [K, 12, gH, gW]");
        TORCH_CHECK(grids.value().size(0) == K,
                    "grids batch dimension must match rendered");
        use_grid = true;
        gH = grids.value().size(2);
        gW = grids.value().size(3);
        grids_ptr = grids.value().data_ptr<float>();
    }

    at::Tensor masks = at::empty(
        {K, H, W}, rendered.options().dtype(at::kBool));

    launch_loss_map_generation_kernel(
        rendered, gt, grids_ptr, masks,
        K, H, W, gH, gW, threshold, use_grid
    );
    return masks;
}

} // namespace gsplat
