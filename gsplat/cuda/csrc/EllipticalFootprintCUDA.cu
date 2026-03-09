#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include "EllipticalFootprint.h"

namespace gsplat {

__global__ void elliptical_footprint_kernel(
    const float *__restrict__ means2d, // [V, 2]
    const float *__restrict__ conics,  // [V, 3] upper-tri of Σ⁻¹: [a, b, c]
    const bool *__restrict__ mask,     // [H, W]
    float *__restrict__ counts,        // [V]
    int V,
    int H,
    int W,
    float mahal_cutoff
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V)
        return;

    float mx = means2d[idx * 2];
    float my = means2d[idx * 2 + 1];
    // conics = Σ⁻¹ upper triangle: [[a, b], [b, c]]
    float ia = conics[idx * 3];
    float ib = conics[idx * 3 + 1];
    float ic = conics[idx * 3 + 2];

    // Invert Σ⁻¹ → Σ for AABB computation
    float det_inv = ia * ic - ib * ib;
    if (det_inv <= 0.0f) {
        counts[idx] = 0.0f;
        return;
    }
    float inv_det_inv = 1.0f / det_inv;
    float s00 = ic * inv_det_inv; // Σ[0,0]
    float s11 = ia * inv_det_inv; // Σ[1,1]

    // Tight AABB from covariance diagonal
    float hx = sqrtf(mahal_cutoff * s00);
    float hy = sqrtf(mahal_cutoff * s11);

    int x0 = max(0, (int)floorf(mx - hx));
    int x1 = min(W, (int)ceilf(mx + hx));
    int y0 = max(0, (int)floorf(my - hy));
    int y1 = min(H, (int)ceilf(my + hy));

    float count = 0.0f;
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            if (!mask[y * W + x])
                continue;
            float dx = (float)x - mx;
            float dy = (float)y - my;
            float d2 = ia * dx * dx + 2.0f * ib * dx * dy + ic * dy * dy;
            if (d2 <= mahal_cutoff) {
                count += 1.0f;
            }
        }
    }
    counts[idx] = count;
}

void launch_elliptical_footprint_kernel(
    const at::Tensor means2d,
    const at::Tensor conics,
    const at::Tensor mask,
    at::Tensor counts,
    float mahal_cutoff
) {
    int V = means2d.size(0);
    if (V == 0)
        return;

    int H = mask.size(0);
    int W = mask.size(1);

    dim3 threads(256);
    dim3 grid((V + threads.x - 1) / threads.x);

    elliptical_footprint_kernel<<<grid, threads, 0,
                                  at::cuda::getCurrentCUDAStream()>>>(
        means2d.data_ptr<float>(),
        conics.data_ptr<float>(),
        mask.data_ptr<bool>(),
        counts.data_ptr<float>(),
        V, H, W,
        mahal_cutoff
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void elliptical_footprint_batched_kernel(
    const float *__restrict__ means2d, // [K, N, 2]
    const float *__restrict__ conics,  // [K, N, 3]
    const bool *__restrict__ masks,    // [K, H, W]
    const bool *__restrict__ visible,  // [K, N]
    float *__restrict__ counts,        // [K, N]
    int K,
    int N,
    int H,
    int W,
    float mahal_cutoff
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = K * N;
    if (idx >= total)
        return;

    int k = idx / N;
    int g = idx % N;

    if (!visible[k * N + g]) {
        counts[k * N + g] = 0.0f;
        return;
    }

    float mx = means2d[(k * N + g) * 2];
    float my = means2d[(k * N + g) * 2 + 1];
    float ia = conics[(k * N + g) * 3];
    float ib = conics[(k * N + g) * 3 + 1];
    float ic = conics[(k * N + g) * 3 + 2];

    float det_inv = ia * ic - ib * ib;
    if (det_inv <= 0.0f) {
        counts[k * N + g] = 0.0f;
        return;
    }
    float inv_det_inv = 1.0f / det_inv;
    float s00 = ic * inv_det_inv;
    float s11 = ia * inv_det_inv;

    float hx = sqrtf(mahal_cutoff * s00);
    float hy = sqrtf(mahal_cutoff * s11);

    int x0 = max(0, (int)floorf(mx - hx));
    int x1 = min(W, (int)ceilf(mx + hx));
    int y0 = max(0, (int)floorf(my - hy));
    int y1 = min(H, (int)ceilf(my + hy));

    const bool *mask_k = masks + k * H * W;
    float count = 0.0f;
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            if (!mask_k[y * W + x])
                continue;
            float dx = (float)x - mx;
            float dy = (float)y - my;
            float d2 = ia * dx * dx + 2.0f * ib * dx * dy + ic * dy * dy;
            if (d2 <= mahal_cutoff) {
                count += 1.0f;
            }
        }
    }
    counts[k * N + g] = count;
}

void launch_elliptical_footprint_batched_kernel(
    const at::Tensor means2d,
    const at::Tensor conics,
    const at::Tensor masks,
    const at::Tensor visible,
    at::Tensor counts,
    float mahal_cutoff
) {
    int K = means2d.size(0);
    int N = means2d.size(1);
    int H = masks.size(1);
    int W = masks.size(2);

    int total = K * N;
    if (total == 0)
        return;

    dim3 threads(256);
    dim3 grid((total + threads.x - 1) / threads.x);

    elliptical_footprint_batched_kernel<<<grid, threads, 0,
                                          at::cuda::getCurrentCUDAStream()>>>(
        means2d.data_ptr<float>(),
        conics.data_ptr<float>(),
        masks.data_ptr<bool>(),
        visible.data_ptr<bool>(),
        counts.data_ptr<float>(),
        K, N, H, W,
        mahal_cutoff
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace gsplat
