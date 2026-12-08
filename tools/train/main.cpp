#include "gpu/gpu.h"
#include "gpu/camera.h"
#include "gpu/gaussian.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <algorithm>
#include <cmath>


bool savePPM(
    const char* path,
    const float* image,
    uint32_t width,
    uint32_t height
) {
    std::ofstream file(path, std::ios::binary);

    if (!file)
        return false;

    file << "P6\n"
         << width << " " << height
         << "\n255\n";

    for (size_t i = 0; i < size_t(width) * height * 3; i++) {
        if (!std::isfinite(image[i]))
            return false;

        float value = std::clamp(image[i], 0.0f, 1.0f);

        auto pixel = static_cast<unsigned char>(
            std::round(value * 255.0f)
        );

        file.write(
            reinterpret_cast<const char*>(&pixel), 1
        );
    }

    return static_cast<bool>(file);
}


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
    Kernel rasterize = gpu.kernel("rasterize", 4);

    Buffer image = gpu.alloc(
        camera.width * camera.height * 3 * sizeof(float)
    );

    PushConst rasterPc{};
    rasterPc.n = camera.width;
    rasterPc.u1 = camera.height;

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

    gpu.barrier();

    gpu.dispatch(
        rasterize,
        {
            &projected,
            &model.opacities,
            &model.colors,
            &image
        },
        rasterPc,
        (camera.width + 7) / 8,
        (camera.height + 7) / 8

    );

    gpu.submitAndWait();

    bool saved = savePPM(
        "render.ppm",
        image.as<float>(),
        camera.width,
        camera.height
    );

    printf("Image saved: %s\n", saved ? "yes": "no");
    gpu.free(image);
    gpu.free(projected);
    model.destroy(gpu);
    gpu.destroy();
    return 0;

}