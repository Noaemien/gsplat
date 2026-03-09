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

} // namespace gsplat
