#pragma once
#include "gpu.h"

struct GaussianModel {
    uint32_t count = 0;

    Buffer positions;
    Buffer scales;
    Buffer rotations;
    Buffer opacities;
    Buffer colors;

    void init(Gpu& gpu, uint32_t n);
    void destroy(Gpu& gpu);
    void initTestScene();
};


