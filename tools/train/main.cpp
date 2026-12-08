#include "gpu/gpu.h"
#include "gpu/camera.h"
#include "gpu/gaussian.h"
#include <cmath>
#include <cstdio>

int main(int argc, char** argv) {
    Gpu gpu;
    const char* shaderDir = argc > 1 ? argv[1] : "shaders";
    gpu.init(shaderDir);

    CameraModel camera;
    GaussianModel model;
    model.init(gpu, 1);
    model.initTestScene();

    Buffer projected = gpu.alloc(
        model.count * 4 * sizeof(float)
    );

    Kernel project = gpu.kernel("project", 3);

    PushConst pc{};
    pc.n = model.count;
    pc.f0 = camera.fx;
    pc.f1 = camera.fy;
    pc.f2 = camera.cx;
    pc.f3 = camera.cy;

    gpu.begin();

    gpu.dispatch(
        project,
        {
            &model.positions,
            &model.scales,
            &projected
        },
        pc,
        (model.count + 63) / 64
    );

    gpu.submitAndWait();

    float* result = projected.as<float>();

    printf("Center: (%f, %f)\n", result[0], result[1]);
    printf("Sigma: (%f, %f)\n", result[2], result[3]);

    gpu.free(projected);
    model.destroy(gpu);
    gpu.destroy();
    return 0;

}