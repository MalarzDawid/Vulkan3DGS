DIR := /data/local/tmp/3dgs
OUT := output
build:
	cmake --build build-android

run: build
	adb shell mkdir -p $(DIR)
	adb push build-android/train build-android/shaders $(DIR)/
	adb shell "cd $(DIR) && chmod +x train && ./train shaders"

pull:
	mkdir -p $(OUT)
	for file in $$(adb shell "ls $(DIR)/*.ppm" | tr -d '\r'); do \
		name=$$(basename "$$file"); \
		adb pull "$$file" $(OUT)/ || exit 1; \
		magick "$(OUT)/$$name" "$(OUT)/$${name%.ppm}.png" || exit 1; \
		rm "$(OUT)/$$name"; \
	done
	$(MAKE) gif

gif:
	magick -delay 40 -loop 0 \
		$(OUT)/iteration_*.png \
		-delay 100 $(OUT)/trained.png \
		-filter point -resize 512x512 \
		$(OUT)/training.gif

.PHONY: build run pull
