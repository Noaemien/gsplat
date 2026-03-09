#include <ATen/TensorUtils.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h>

#include <ATen/Functions.h>

#include "Common.h"
#include "EllipticalFootprint.h"
#include "Ops.h"

namespace gsplat {

at::Tensor elliptical_footprint(
    const at::Tensor means2d, // [V, 2]
    const at::Tensor conics,  // [V, 3]
    const at::Tensor mask,    // [H, W] bool
    float mahal_cutoff
) {
    DEVICE_GUARD(means2d);
    CHECK_INPUT(means2d);
    CHECK_INPUT(conics);
    CHECK_INPUT(mask);

    TORCH_CHECK(means2d.dim() == 2 && means2d.size(1) == 2,
                "means2d must be [V, 2]");
    TORCH_CHECK(conics.dim() == 2 && conics.size(1) == 3,
                "conics must be [V, 3]");
    TORCH_CHECK(mask.dim() == 2, "mask must be [H, W]");
    TORCH_CHECK(means2d.size(0) == conics.size(0),
                "means2d and conics must have same first dimension");
    TORCH_CHECK(mask.scalar_type() == at::kBool,
                "mask must be a bool tensor");

    at::Tensor counts = at::zeros(
        {means2d.size(0)}, means2d.options().dtype(at::kFloat));
    launch_elliptical_footprint_kernel(means2d, conics, mask, counts,
                                       mahal_cutoff);
    return counts;
}

at::Tensor elliptical_footprint_batched(
    const at::Tensor means2d, // [K, N, 2]
    const at::Tensor conics,  // [K, N, 3]
    const at::Tensor masks,   // [K, H, W] bool
    const at::Tensor visible, // [K, N] bool
    float mahal_cutoff
) {
    DEVICE_GUARD(means2d);
    CHECK_INPUT(means2d);
    CHECK_INPUT(conics);
    CHECK_INPUT(masks);
    CHECK_INPUT(visible);

    TORCH_CHECK(means2d.dim() == 3 && means2d.size(2) == 2,
                "means2d must be [K, N, 2]");
    TORCH_CHECK(conics.dim() == 3 && conics.size(2) == 3,
                "conics must be [K, N, 3]");
    TORCH_CHECK(masks.dim() == 3, "masks must be [K, H, W]");
    TORCH_CHECK(visible.dim() == 2, "visible must be [K, N]");
    TORCH_CHECK(means2d.size(0) == conics.size(0) &&
                means2d.size(0) == masks.size(0) &&
                means2d.size(0) == visible.size(0),
                "batch dimension K must match across all inputs");
    TORCH_CHECK(means2d.size(1) == conics.size(1) &&
                means2d.size(1) == visible.size(1),
                "Gaussian dimension N must match across means2d, conics, visible");
    TORCH_CHECK(masks.scalar_type() == at::kBool,
                "masks must be a bool tensor");
    TORCH_CHECK(visible.scalar_type() == at::kBool,
                "visible must be a bool tensor");

    int K = means2d.size(0);
    int N = means2d.size(1);
    at::Tensor counts = at::zeros(
        {K, N}, means2d.options().dtype(at::kFloat));
    launch_elliptical_footprint_batched_kernel(means2d, conics, masks, visible,
                                               counts, mahal_cutoff);
    return counts;
}

} // namespace gsplat
