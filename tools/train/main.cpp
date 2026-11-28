#pragma once
#include <vulkan/vulkan.h>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>


struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* ptr = nullptr;
    size_t bytes = 0;
    template <typename T> T* as() {return static_cast<T*>(ptr); }
};

struct Kernel {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    uint32_t nbindings = 0;
    std::string name;
};

struct PushConst {
    uint32_t n = 0;
    uint32_t u1 = 0;
    float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    uint32_t pad[2] = {0, 0};
};


class Gpu {
public:
    void init(const std::string& shaderDir);
    void destroy();

    Buffer alloc(size_t bytes);
    void free(Buffer& b);
    Kernel kernel(const std::string& name, uint32_t nbindings);

    void begin();
    void fill(Buffer& b, uint32_t value = 0);
    void dispatch(Kernel& k, std::initializer_list<Buffer*> bufs, const PushConst& pc, 
        uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void barrier();
    void mark(const char* label);
    void submitAndWait();
    
    std::vector<std::pair<std::string, double>> timings;

    VkPhysicalDeviceProperties props{};
    uint32_t subgroupSize = 0;
    bool atomicFloatAdd = false;

private:
    std::string shaderDir;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    static constexpr uint32_t kMaxQueries = 64;
    std::vector<std::string> labels;
    PFN_vkCmdPushDescriptorSet2KHR pushDescriptorSet = nullptr;
    std::vector<Kernel> kernels;
};

