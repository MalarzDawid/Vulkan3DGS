#include "gpu/gpu.h"
#include <cmath>
#include <cstdio>

int main(int argc, char** argv) {
    const char* shaderDir = argc > 1 ? argv[1] : "shaders";
    Gpu gpu;
    gpu.init(shaderDir);

    const uint32_t W = 512, H = 512, n = W * H * 3;
    Buffer params = gpu.alloc(n * sizeof(float));
    Buffer target = gpu.alloc(n * sizeof(float));
    Buffer grads = gpu.alloc(n * sizeof(float));
    Buffer m = gpu.alloc(n * sizeof(float));
    Buffer v = gpu.alloc(n * sizeof(float));

    float* t = target.as<float>();
    for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < W; x++)
            for (uint32_t c = 0; c < 3; c++)
                t[(y * W + x) * 3 + c] = 0.5f + 0.5f * sinf(0.05f * x * (c + 1)) * cosf(0.03f * y * (3 - c));

    Kernel kGrad = gpu.kernel("fit_grad", 3);
    Kernel kAdam = gpu.kernel("adam", 4);
    const uint32_t groups = (n + 255) / 256;
    double msGrad = 0, msAdam = 0;

    for (int it = 1; it <= 500; it++) {
        PushConst pg;
        pg.n = n;

        PushConst pa;
        pa.n = n;
        pa.u1 = 0;
        pa.f0 = 0.05f;
        pa.f1 = 1.0f - powf(0.9f, (float)it);
        pa.f2 = 1.0f - powf(0.999f, (float)it);

        gpu.begin();
        gpu.dispatch(kGrad, {&params, &target, &grads}, pg, groups);
        gpu.barrier();
        gpu.mark("grad");
        gpu.dispatch(kAdam, {&params, &grads, &m, &v}, pa, groups);
        gpu.mark("adam");
        gpu.submitAndWait();

        msGrad += gpu.timings[0].second;
        msAdam += gpu.timings[1].second;

        if (it % 100 == 0) {
            const float* p = params.as<float>();
            double loss = 0;
            for (uint32_t i = 0; i < n; i++) {
                double d = 1.0 / (1.0 + exp(-p[i])) - t[i];
                loss += d * d;
            }
            loss /= n;
            printf("iter %4d  PSNR %.2f dB  | grad %.3f ms  adam %.3f ms\n",
                   it, -10.0 * log10(loss), msGrad / it, msAdam / it);
        }
    }
    gpu.destroy();
    return 0;
}