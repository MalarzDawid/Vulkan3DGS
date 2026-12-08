#pragma once

#include <cstdint>

struct CameraModel {
    uint32_t width = 64;
    uint32_t height = 64;

    float fx = 50.0f;
    float fy = 50.0f;

    float cx = 32.0f;
    float cy = 32.0f;

    float nearPlane = 0.01f;
};