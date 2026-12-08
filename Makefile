DIR := /data/local/tmp/3dgs

build:
	cmake --build build-android

run: build
	adb shell mkdir -p $(DIR)
	adb push build-android/train build-android/shaders $(DIR)/
	adb shell "cd $(DIR) && chmod +x train && ./train shaders"

pull:
	adb pull $(DIR)/render.ppm .

.PHONY: build run pull
