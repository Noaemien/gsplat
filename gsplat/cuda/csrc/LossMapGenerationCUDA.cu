#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include "LossMapGeneration.h"

namespace gsplat {

__device__ inline float bilinear_sample(
    const float *__restrict__ grid, // [12, gH, gW]
    int ch, int gH, int gW,
    float gx, float gy
) {
    // Clamp to valid range
    gx = fminf(fmaxf(gx, 0.0f), (float)(gW - 1));
    gy = fminf(fmaxf(gy, 0.0f), (float)(gH - 1));

    int x0 = (int)floorf(gx);
    int y0 = (int)floorf(gy);
    int x1 = min(x0 + 1, gW - 1);
    int y1 = min(y0 + 1, gH - 1);

    float fx = gx - (float)x0;
    float fy = gy - (float)y0;

    const float *plane = grid + ch * gH * gW;
    float v00 = plane[y0 * gW + x0];
    float v01 = plane[y0 * gW + x1];
    float v10 = plane[y1 * gW + x0];
    float v11 = plane[y1 * gW + x1];

    return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01)
         + fy * ((1.0f - fx) * v10 + fx * v11);
}

__global__ void loss_map_generation_kernel(
    const float *__restrict__ rendered,  // [K, H, W, 3]
    const float *__restrict__ gt,        // [K, H, W, 3]
    const float *__restrict__ grids,     // [K, 12, gH, gW] (nullable)
    bool *__restrict__ masks,            // [K, H, W]
    int K, int H, int W,
    int gH, int gW,
    float threshold,
    bool use_grid
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = K * H * W;
    if (idx >= total)
        return;

    int k = idx / (H * W);
    int rem = idx % (H * W);
    int y = rem / W;
    int x = rem % W;

    int pix = (k * H * W + y * W + x) * 3;
    float r = rendered[pix];
    float g = rendered[pix + 1];
    float b = rendered[pix + 2];

    if (use_grid && grids != nullptr) {
        // Normalized grid coordinates
        float gx = (W > 1) ? ((float)x / (float)(W - 1)) * (float)(gW - 1) : 0.0f;
        float gy = (H > 1) ? ((float)y / (float)(H - 1)) * (float)(gH - 1) : 0.0f;

        const float *grid_k = grids + k * 12 * gH * gW;

        // Sample 12 affine coefficients: [M00,M01,M02,b0, M10,M11,M12,b1, M20,M21,M22,b2]
        float c[12];
        for (int i = 0; i < 12; i++) {
            c[i] = bilinear_sample(grid_k, i, gH, gW, gx, gy);
        }

        float out_r = c[0] * r + c[1] * g + c[2] * b + c[3];
        float out_g = c[4] * r + c[5] * g + c[6] * b + c[7];
        float out_b = c[8] * r + c[9] * g + c[10] * b + c[11];

        r = out_r;
        g = out_g;
        b = out_b;
    }

    int gt_pix = pix;
    float gt_r = gt[gt_pix];
    float gt_g = gt[gt_pix + 1];
    float gt_b = gt[gt_pix + 2];

    float residual = (fabsf(r - gt_r) + fabsf(g - gt_g) + fabsf(b - gt_b)) / 3.0f;
    masks[k * H * W + y * W + x] = (residual > threshold);
}

void launch_loss_map_generation_kernel(
    const at::Tensor rendered,
    const at::Tensor gt,
    const float *grids_ptr,
    at::Tensor masks,
    int K, int H, int W,
    int gH, int gW,
    float threshold,
    bool use_grid
) {
    int total = K * H * W;
    if (total == 0)
        return;

    dim3 threads(256);
    dim3 grid((total + threads.x - 1) / threads.x);

    loss_map_generation_kernel<<<grid, threads, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
        rendered.data_ptr<float>(),
        gt.data_ptr<float>(),
        grids_ptr,
        masks.data_ptr<bool>(),
        K, H, W,
        gH, gW,
        threshold,
        use_grid
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace gsplat
