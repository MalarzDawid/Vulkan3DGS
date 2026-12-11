#include "gpu/gpu.h"
#include "gpu/camera.h"
#include "gpu/gaussian.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <algorithm>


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


void renderImage(Gpu& gpu, Kernel& rasterize, GaussianModel& model, CameraModel& camera, Buffer& projected, Buffer& output) {
    PushConst pc{};
    pc.n = camera.width;
    pc.u1 = camera.height;

    gpu.begin();
    gpu.barrier(); 

    gpu.dispatch(
        rasterize, 
        {
            &projected,
            &model.opacities,
            &model.colors,
            &output
        },
        pc,
        (camera.width + 7) / 8,
        (camera.height + 7) / 8
    );

    gpu.submitAndWait();
}


Buffer* reduceGradients(
    Gpu& gpu, 
    Kernel& reduce, 
    Buffer& input,
    Buffer& scratch,
    uint32_t inputCount
) {

    constexpr uint32_t groupSize = 8;

    Buffer* currentInput = &input;
    Buffer* currentOutput = &scratch;

    uint32_t currentCount = inputCount;

    PushConst pc{};

    while (currentCount > 1) {
        uint32_t nextGroupCount =
            (currentCount + groupSize - 1) / groupSize;

        pc.n = currentCount;

        gpu.begin();
        gpu.barrier();

        gpu.dispatch(
            reduce,
            {
                currentInput,
                currentOutput,
            },
            pc,
            nextGroupCount
        );
        
        gpu.submitAndWait();

        std::swap(currentInput, currentOutput);
        currentCount = nextGroupCount;
    }
    return currentInput;
}


double computeMSE(Gpu& gpu, Kernel& lossKernel, Buffer& image, Buffer& target, Buffer& losses, uint32_t n) {
    PushConst pc{};
    pc.n = n;

    gpu.begin();
    gpu.barrier();

    gpu.dispatch(
        lossKernel,
        {
            &image,
            &target,
            &losses,
        },
        pc,
        (n + 63) / 64
    );
    gpu.submitAndWait();

    const float* values = losses.as<float>();

    double totalLoss = 0.0;

    for (uint32_t i = 0; i < n; i++) {
        totalLoss += values[i];
    }
    
    return totalLoss / n;
}

void computeGradients(
    Gpu& gpu,
    Kernel& backwardKernel,
    CameraModel& camera,
    GaussianModel& model,
    Buffer& projected,
    Buffer& image,
    Buffer& target,
    Buffer& grads    
)
{
    PushConst pc{};
    pc.n = camera.width;
    pc.u1 = camera.height;

    gpu.begin();
    gpu.barrier();

    gpu.dispatch(
        backwardKernel, 
        {
            &projected,
            &model.opacities,
            &image,
            &target,
            &grads,
        },
        pc,
        (camera.width + 7) / 8,
        (camera.height + 7) / 8
    );

    gpu.submitAndWait();
}

void optimizerStep(
    Gpu& gpu,
    Kernel& optimizerKernel,
    GaussianModel& model,
    Buffer& grads, 
    uint32_t paramCount,
    float learningRate) 
{
    PushConst pc{};
    pc.n = paramCount;
    pc.f0 = learningRate;

    gpu.begin();
    gpu.barrier();
    gpu.dispatch(
        optimizerKernel,
        {
            &model.colors,
            &grads
        },
        pc,
        (paramCount + 63) / 64
    );

    gpu.submitAndWait();
}


void projectGaussians(
    Gpu& gpu,
    Kernel& projectKernel,
    GaussianModel& model,
    CameraModel& camera,
    Buffer& projected) 
{
    PushConst pc{};
    pc.n = model.count;
    pc.f0 = camera.fx;
    pc.f1 = camera.fy;
    pc.f2 = camera.cx;
    pc.f3 = camera.cy;

    gpu.begin();

    gpu.dispatch(
        projectKernel,
        {
            &model.positions,
            &model.scales,
            &projected
        },
        pc,
        (model.count + 63) / 64
    );

    gpu.submitAndWait();
}


int main(int argc, char** argv) {
    Gpu gpu;
    const char* shaderDir = argc > 1 ? argv[1] : "shaders";
    gpu.init(shaderDir);

    CameraModel camera;
    GaussianModel model;
    model.init(gpu, 1);
    model.initTestScene();

    // CONST
    constexpr uint32_t CH = 3;
    constexpr uint32_t groupSize = 8;

    const uint32_t numPixels = camera.width * camera.height;
    const uint32_t numValues = numPixels * CH;

    const uint32_t groupCount =
        (numPixels + groupSize - 1) / groupSize;

    const uint32_t paramCount = model.count * CH;

    const uint32_t iterations = 200;
    const float learningRate = 10.0f;

    Buffer projected = gpu.alloc(model.count * 4 * sizeof(float));
    Buffer image = gpu.alloc(numValues * sizeof(float));
    Buffer target = gpu.alloc(numValues * sizeof(float));
    Buffer losses = gpu.alloc(numValues * sizeof(float));
    Buffer grads = gpu.alloc(numValues * sizeof(float));
    Buffer scratch = gpu.alloc(groupCount * CH * sizeof(float));


    // Kernels
    Kernel project = gpu.kernel("project", 3);
    Kernel rasterize = gpu.kernel("rasterize", 4);
    Kernel mse = gpu.kernel("mse", 3);
    Kernel backward = gpu.kernel("backward", 5);
    Kernel reduce_rgb = gpu.kernel("reduce_rgb", 2);
    Kernel optimizer = gpu.kernel("optimizer", 2);

    

    projectGaussians(gpu, project, model, camera, projected);

    renderImage(gpu, rasterize, model, camera, projected, image);

    float* color = model.colors.as<float>();

    // Set target color
    color[0] = 0.0f;
    color[1] = 0.0f;
    color[2] = 1.0f;

    renderImage(gpu, rasterize, model, camera, projected, target);

    color[0] = 1.0f;
    color[1] = 0.0f;
    color[2] = 0.0f;

    for (uint32_t iteration = 0; iteration < iterations; iteration++) {
        renderImage(gpu, rasterize, model, camera, projected, image);

        double loss = computeMSE(gpu, mse, image, target, losses, numValues);

        computeGradients(gpu, backward, camera, model, projected, image, target, grads);

        Buffer* gradient = reduceGradients(gpu, reduce_rgb, grads, scratch, numPixels);

        if (iteration % 10 == 0) {
            printf(
                "Iteration %u | MSE: %.12f | RGB: (%.6f, %.6f, %.6f)\n",
                iteration,
                loss,
                color[0],
                color[1],
                color[2]
            );
            char filename[64];

            std::snprintf(
                filename,
                sizeof(filename),
                "iteration_%04u.ppm",
                iteration
            );
            
            savePPM(
            filename,
            image.as<float>(),
            camera.width,
            camera.height
        );
        };

        optimizerStep(gpu, optimizer, model, *gradient, paramCount, learningRate);
    }

    renderImage(
        gpu, rasterize, model, camera, projected, image
    );

    double finalLoss = computeMSE(
        gpu, mse, image, target, losses, numValues
    );

    printf("Final MSE: %.12f\n", finalLoss);

    savePPM(
        "trained.ppm",
        image.as<float>(),
        camera.width,
        camera.height
    );

    gpu.free(scratch);
    gpu.free(grads);
    gpu.free(losses);
    gpu.free(image);
    gpu.free(target);
    gpu.free(projected);
    model.destroy(gpu);
    gpu.destroy();
    return 0;

}