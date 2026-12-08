#include "gaussian.h"

void GaussianModel::init(Gpu& gpu, uint32_t n) {
    count = n;

    positions = gpu.alloc(n * 3 * sizeof(float));
    scales = gpu.alloc(n * 3 * sizeof(float));
    rotations = gpu.alloc(n * 4 * sizeof(float));
    opacities = gpu.alloc(n * 1 * sizeof(float));
    colors = gpu.alloc(n * 3 * sizeof(float));
}

void GaussianModel::destroy(Gpu& gpu) {
    gpu.free(positions);
    gpu.free(scales);
    gpu.free(rotations);
    gpu.free(opacities);
    gpu.free(colors);
    
    count = 0;
}


void GaussianModel::initTestScene() {
    float* pos = positions.as<float>();
    float* scl = scales.as<float>();
    float* rot = rotations.as<float>();
    float* opa = opacities.as<float>();
    float* col = colors.as<float>();

    pos[0] = 0.0f;
    pos[1] = 0.0f;
    pos[2] = 3.0f;

    scl[0] = 0.2f;
    scl[1] = 0.2f;
    scl[2] = 0.2f;
   
    rot[0] = 1.0f;
    rot[1] = 0.0f;
    rot[2] = 0.0f;
    rot[3] = 0.0f;

    opa[0] = 0.8f;

    col[0] = 1.0f;
    col[1] = 0.0f;
    col[2] = 0.0f;
}