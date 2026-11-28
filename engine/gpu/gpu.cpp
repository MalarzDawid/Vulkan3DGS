#include "gpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#define VK_CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "%s:%d: %s -> %d\n", __FILE__, __LINE__, #x, r_); exit(1); } } while (0)

static bool hasExt(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (auto& e : exts) if (strcmp(e.extensionName, name) == 0) return true;
    return false;
}

void Gpu::init(const std::string& dir) {
    shaderDir = dir;

    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> instExts(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, instExts.data());
    std::vector<const char*> iexts;
    VkInstanceCreateFlags iflags = 0;
    if (hasExt(instExts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        iexts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        iflags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "edge3dgs";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.flags = iflags;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = (uint32_t)iexts.size();
    ici.ppEnabledExtensionNames = iexts.data();
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    // device
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    if (n == 0) {fprintf(stderr, "No GPU with Vulkan\n"); exit(1); }
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance, &n, devs.data());
    phys = devs[0];
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("GPU: %s\n", props.deviceName);

    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qfs.data());
    qf = UINT32_MAX;
    for (uint32_t i = 0; i < n; i++)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) { qf = i; break; }
    if (qf == UINT32_MAX) { fprintf(stderr, "Brak kolejki compute z timestampami\n"); exit(1); }

    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> dexts(n);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, dexts.data());
    std::vector<const char*> enabled;
    if (!hasExt(dexts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
        fprintf(stderr, "No VK_KHR_push_descriptor\n"); exit(1);
    }
    enabled.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    if (hasExt(dexts, "VK_KHR_portability_subset")) enabled.push_back("VK_KHR_portability_subset");

}