cmake_minimum_required(VERSION 3.20)
project(edge3dgs CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------- shaders: GLSL -> SPIR-V on every build ----------
find_program(GLSLANG glslangValidator REQUIRED)
set(SHADER_SRC ${CMAKE_SOURCE_DIR}/engine/shaders)
set(SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
file(GLOB SHADERS CONFIGURE_DEPENDS ${SHADER_SRC}/*.comp)
file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS ${SHADER_SRC}/*.glsl)
set(SPV_FILES "")
foreach(src ${SHADERS})
    get_filename_component(name ${src} NAME_WE)
    set(spv ${SHADER_OUT}/${name}.spv)
    add_custom_command(
        OUTPUT ${spv}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUT}
        COMMAND ${GLSLANG} -V --target-env vulkan1.1 -I${SHADER_SRC} ${src} -o ${spv}
        DEPENDS ${src} ${SHADER_INCLUDES}
        COMMENT "GLSL -> SPIR-V: ${name}")
    list(APPEND SPV_FILES ${spv})
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPV_FILES})

# ---------- engine ----------
add_library(engine STATIC
    engine/gpu/gpu.cpp
    engine/gpu/gaussian.cpp)
target_include_directories(engine PUBLIC engine)
if(ANDROID)
    target_link_libraries(engine PUBLIC vulkan)
else()
    find_package(Vulkan REQUIRED)
    target_link_libraries(engine PUBLIC Vulkan::Vulkan)
endif()

# ---------- tools ----------
add_executable(train tools/train/main.cpp)
target_link_libraries(train PRIVATE engine)
add_dependencies(train shaders)