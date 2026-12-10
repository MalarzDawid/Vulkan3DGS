# Vulkan3DGS

![Vulkan3DGS — Gaussian splatting beyond CUDA](assets/teaser.svg)

A from-scratch implementation of 3D Gaussian Splatting using C++ and Vulkan compute shaders, targeting Android and mobile GPUs.

## Goal

Build a CUDA-free 3D Gaussian Splatting training pipeline and explore whether Gaussian optimization can run directly on mobile GPUs.

The current prototype renders a single Gaussian, computes MSE loss and calculates RGB gradients on the GPU. Loss and gradient reduction are currently performed on the CPU.

## Build and run

Requirements: Android NDK, CMake 3.20+, `make`, `glslangValidator`, `adb` and an Android device with Vulkan 1.1 support and USB debugging enabled.

Configure the Android build once (set `ANDROID_NDK_HOME` to your NDK path):

```bash
cmake -S . -B build-android \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release
```

Build, run on the connected Android device and retrieve the rendered image:

```bash
make build
make run
make pull
```

The output image is saved as `render.ppm`. MSE loss and RGB gradients are printed to the terminal.

## Roadmap

- [x] Vulkan compute engine and GPU buffers
- [x] Gaussian projection and single-Gaussian rasterization
- [x] MSE loss and RGB backward pass
- [ ] GPU parallel reduction of loss and gradients — in progress (gradient reduction)
- [ ] Single-Gaussian training loop and gradient validation
- [ ] Gradients for position, scale and opacity
- [ ] Multi-Gaussian rendering, depth ordering and compositing
- [ ] Multi-view training and adaptive Gaussian density control
- [ ] Mobile GPU profiling and optimization

## Reference

[3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) — Kerbl et al., SIGGRAPH 2023.
