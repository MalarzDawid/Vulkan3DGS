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
    if (qf == UINT32_MAX) { fprintf(stderr, "No compute queue with timestamps\n"); exit(1); }

    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> dexts(n);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, dexts.data());
    std::vector<const char*> enabled;
    if (!hasExt(dexts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
        fprintf(stderr, "No VK_KHR_push_descriptor\n"); exit(1);
    }
    enabled.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    if (hasExt(dexts, "VK_KHR_portability_subset")) enabled.push_back("VK_KHR_portability_subset");

    VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sub;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    subgroupSize = sub.subgroupSize;

    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    bool hasAtomicExt = hasExt(dexts, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    if (hasAtomicExt) {
        f2.pNext = &af;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        atomicFloatAdd = af.shaderBufferFloat32AtomicAdd == VK_TRUE;
    }
    if (atomicFloatAdd) enabled.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    printf("Subgroup: %u threads, float atomicAdd: %s\n", subgroupSize, atomicFloatAdd ? "yes" : "no");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)enabled.size();
    dci.ppEnabledExtensionNames = enabled.data();
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT afOn{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    afOn.shaderBufferFloat32AtomicAdd = VK_TRUE;
    if (atomicFloatAdd) dci.pNext = &afOn;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
    vkGetDeviceQueue(device, qf, 0, &queue);

    pushDescriptorSet = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(device, "vkCmdPushDescriptorSetKHR");
    if (!pushDescriptorSet) { fprintf(stderr, "vkCmdPushDescriptorSetKHR not found\n"); exit(1); }

    // --- command buffer, fence, timestampy ---
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = qf;
    VK_CHECK(vkCreateCommandPool(device, &cpi, nullptr, &cmdPool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = kMaxQueries;
    VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &qpool));
}


Buffer Gpu::alloc(size_t bytes) {
    Buffer b;
    b.bytes = bytes;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &b.buf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { type = i; break; }
    if (type == UINT32_MAX) { fprintf(stderr, "No host-visible coherent memory type\n"); exit(1); }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(device, b.buf, b.mem, 0));
    VK_CHECK(vkMapMemory(device, b.mem, 0, VK_WHOLE_SIZE, 0, &b.ptr));
    memset(b.ptr, 0, bytes);
    return b;
}

void Gpu::free(Buffer& b) {
    if (!b.buf) return;
    vkUnmapMemory(device, b.mem);
    vkDestroyBuffer(device, b.buf, nullptr);
    vkFreeMemory(device, b.mem, nullptr);
    b = Buffer{};
}

Kernel Gpu::kernel(const std::string& name, uint32_t nbindings) {
    std::string spvPath = shaderDir + "/" + name + ".spv";
    std::ifstream f(spvPath, std::ios::binary | std::ios::ate);
    if (!f) {fprintf(stderr, "Cannot open %s\n", spvPath.c_str()); exit(1); }
    size_t size = f.tellg();
    std::vector<uint32_t> code(size / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(code.data()), size);

    Kernel k;
    k.name = name;
    k.nbindings = nbindings;

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};

    smci.codeSize = code.size() * 4;
    smci.pCode = code.data();

    VkShaderModule sm;
    VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &sm));

    std::vector<VkDescriptorSetLayoutBinding> binds(nbindings);

    for (uint32_t i = 0; i < nbindings; i++) {
        binds[i] = {};
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};

    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    dslci.bindingCount = nbindings;
    dslci.pBindings = binds.data();

    VK_CHECK(vkCreateDescriptorSetLayout(
        device, &dslci, nullptr, &k.dsl
    ));

    VkPushConstantRange pcr{
        VK_SHADER_STAGE_COMPUTE_BIT, 
        0,
        sizeof(PushConst)
    };

    VkPipelineLayoutCreateInfo plci{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
    };

    plci.setLayoutCount = 1;
    plci.pSetLayouts = &k.dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;

    VK_CHECK(vkCreatePipelineLayout(
        device, &plci, nullptr, &k.layout
    ));

    VkComputePipelineCreateInfo cpci{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
    };
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = k.layout;

    VK_CHECK(vkCreateComputePipelines(
        device,
        VK_NULL_HANDLE,
        1,
        &cpci,
        nullptr,
        &k.pipe
    ));

    vkDestroyShaderModule(device, sm, nullptr);
    kernels.push_back(k);
    return k;
}


void Gpu::begin() { 
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdResetQueryPool(cmd, qpool, 0, kMaxQueries);
    labels.clear();
    labels.push_back("start");
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
}

void Gpu::fill(Buffer& b, uint32_t value) {
    vkCmdFillBuffer(cmd, b.buf, 0, VK_WHOLE_SIZE, value);
}

void Gpu::dispatch(Kernel& k, std::initializer_list<Buffer*> bufs, const PushConst& pc, 
    uint32_t gx, uint32_t gy, uint32_t gz) {
    
    if (bufs.size() != k.nbindings) {
        fprintf(stderr, "%s: expected %u buffers, got %zu\n", k.name.c_str(), k.nbindings, bufs.size());
        exit(1);
    }

    std::vector<VkDescriptorBufferInfo> infos;
    std::vector<VkWriteDescriptorSet> writes;
    infos.reserve(bufs.size());

    for (Buffer* b : bufs) infos.push_back({b->buf, 0, VK_WHOLE_SIZE});
    for (uint32_t i = 0; i < infos.size(); i++) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = i;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &infos[i];
        writes.push_back(w);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe);
    pushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0,
                      (uint32_t)writes.size(), writes.data());
    vkCmdPushConstants(cmd, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConst), &pc);
    if (gx && gy && gz) vkCmdDispatch(cmd, gx, gy, gz);
}

void Gpu::barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
    0, 1, &mb, 0, nullptr, 0, nullptr);
}

void Gpu::mark(const char* label) {
    if (labels.size() >= kMaxQueries) return;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, (uint32_t)labels.size());
    labels.push_back(label);
}

void Gpu::submitAndWait() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    VK_CHECK(vkResetFences(device, 1, &fence));

    timings.clear();
    uint32_t nq = (uint32_t)labels.size();
    std::vector<uint64_t> ts(nq);
    VK_CHECK(vkGetQueryPoolResults(device, qpool, 0, nq, nq * sizeof(uint64_t), ts.data(),
                                   sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    for (uint32_t i = 1; i < nq; i++)
        timings.push_back({labels[i], double(ts[i] - ts[i - 1]) * props.limits.timestampPeriod * 1e-6});
}

void Gpu::destroy() {
    vkDeviceWaitIdle(device);
    for (auto& k : kernels) {
        vkDestroyPipeline(device, k.pipe, nullptr);
        vkDestroyPipelineLayout(device, k.layout, nullptr);
        vkDestroyDescriptorSetLayout(device, k.dsl, nullptr);
    }
    vkDestroyQueryPool(device, qpool, nullptr);
    vkDestroyFence(device, fence, nullptr);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
}