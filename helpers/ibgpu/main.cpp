// ibgpu: Vulkan compute GPU microbenchmarks for Inferometer. Prints ONE JSON object on stdout.
// Fields match client/internal/microbench/gpu.go: vram_read_gbs, vram_copy_gbs, h2d_gbs, d2h_gbs, fp16_tflops, tool.
// Errors: JSON {"error": "...", "tool": ...} on stdout and exit code 1. Diagnostics go to stderr.
#define VOLK_IMPLEMENTATION
#include <volk.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "copy.h"
#include "fp16.h"
#include "read.h"

#ifndef IBGPU_VERSION
#define IBGPU_VERSION "dev"
#endif

static const double kGB = 1e9;
static const uint64_t kMiB = 1024ull * 1024ull;
static const uint64_t kGiB = 1024ull * kMiB;

static std::string g_tool = std::string("ibgpu ") + IBGPU_VERSION + " vulkan";

struct Err : std::runtime_error { using std::runtime_error::runtime_error; };

static void vk(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw Err(std::string(what) + " failed (VkResult " + std::to_string((int)r) + ")");
}

static std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}

struct Options {
    int device = -1;
    bool list = false, full = false, help = false;
    uint64_t sizeMB = 0;  // 0 = auto
};

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem{};
    std::string driverInfo;
    bool budget = false, fp16 = false;
    uint32_t apiVersion = 0;
    uint32_t cfam = 0;          // compute family (timestamps)
    uint32_t tsBits = 0;
    std::vector<uint32_t> xferFams;  // families to try for host<->device copies
    VkQueue cq = VK_NULL_HANDLE;
    std::vector<VkQueue> xq;
    VkCommandPool cpool = VK_NULL_HANDLE;
    std::vector<VkCommandPool> xpool;
};

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; uint64_t size = 0; void* map = nullptr; };

static int findMemType(const Ctx& c, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < c.mem.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want &&
            !(c.mem.memoryTypes[i].propertyFlags & avoid)) return (int)i;
    return -1;
}

static Buf makeBuf(Ctx& c, uint64_t size, VkBufferUsageFlags usage, bool host) {
    Buf r; r.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk(vkCreateBuffer(c.dev, &bi, nullptr, &r.b), "vkCreateBuffer");
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c.dev, r.b, &mr);
    int t;
    if (host) {
        const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        // Prefer system RAM (not device-local, e.g. not the BAR window) so we measure the PCIe path.
        t = findMemType(c, mr.memoryTypeBits, hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (t < 0) t = findMemType(c, mr.memoryTypeBits, hv, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (t < 0) t = findMemType(c, mr.memoryTypeBits, hv, 0);
    } else {
        t = findMemType(c, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (t < 0) t = findMemType(c, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    }
    if (t < 0) throw Err("no suitable memory type");
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size; ai.memoryTypeIndex = (uint32_t)t;
    vk(vkAllocateMemory(c.dev, &ai, nullptr, &r.m), "vkAllocateMemory");
    vk(vkBindBufferMemory(c.dev, r.b, r.m, 0), "vkBindBufferMemory");
    if (host) {
        vk(vkMapMemory(c.dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map), "vkMapMemory");
        memset(r.map, 0xA5, size);  // commit pages up front
    }
    return r;
}

static void freeBuf(Ctx& c, Buf& b) {
    if (b.map) vkUnmapMemory(c.dev, b.m);
    if (b.b) vkDestroyBuffer(c.dev, b.b, nullptr);
    if (b.m) vkFreeMemory(c.dev, b.m, nullptr);
    b = Buf{};
}

static VkCommandBuffer allocCmd(Ctx& c, VkCommandPool p) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = p; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cb; vk(vkAllocateCommandBuffers(c.dev, &ai, &cb), "vkAllocateCommandBuffers");
    return cb;
}

static void submitWait(Ctx& c, VkQueue q, VkCommandBuffer cb) {
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence f; vk(vkCreateFence(c.dev, &fi, nullptr, &f), "vkCreateFence");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkResult r = vkQueueSubmit(q, 1, &si, f);
    if (r == VK_SUCCESS) r = vkWaitForFences(c.dev, 1, &f, VK_TRUE, 30ull * 1000000000ull);
    vkDestroyFence(c.dev, f, nullptr);
    vk(r, "submit/wait");
}

// ---- compute pipelines ----
struct Pipe { VkShaderModule sm = VK_NULL_HANDLE; VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
              VkPipelineLayout pl = VK_NULL_HANDLE; VkPipeline p = VK_NULL_HANDLE;
              VkDescriptorPool dp = VK_NULL_HANDLE; VkDescriptorSet ds = VK_NULL_HANDLE; };

static Pipe makePipe(Ctx& c, const unsigned char* spv, size_t n, uint32_t nbind, uint32_t pcSize) {
    Pipe p;
    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = n; sci.pCode = reinterpret_cast<const uint32_t*>(spv);  // static arrays: adequately aligned in practice
    std::vector<uint32_t> copy(n / 4); memcpy(copy.data(), spv, n); sci.pCode = copy.data();
    vk(vkCreateShaderModule(c.dev, &sci, nullptr, &p.sm), "vkCreateShaderModule");
    std::vector<VkDescriptorSetLayoutBinding> bs(nbind);
    for (uint32_t i = 0; i < nbind; i++) bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = nbind; dli.pBindings = bs.data();
    vk(vkCreateDescriptorSetLayout(c.dev, &dli, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1; pli.pSetLayouts = &p.dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pr;
    vk(vkCreatePipelineLayout(c.dev, &pli, nullptr, &p.pl), "vkCreatePipelineLayout");
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, p.sm, "main", nullptr};
    ci.layout = p.pl;
    vk(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.p), "vkCreateComputePipelines");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nbind};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    vk(vkCreateDescriptorPool(c.dev, &dpi, nullptr, &p.dp), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = p.dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &p.dsl;
    vk(vkAllocateDescriptorSets(c.dev, &dai, &p.ds), "vkAllocateDescriptorSets");
    return p;
}

static void bindBuffers(Ctx& c, Pipe& p, const std::vector<const Buf*>& bufs) {
    std::vector<VkDescriptorBufferInfo> bi(bufs.size());
    std::vector<VkWriteDescriptorSet> w(bufs.size());
    for (size_t i = 0; i < bufs.size(); i++) {
        bi[i] = {bufs[i]->b, 0, VK_WHOLE_SIZE};
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.ds, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
    }
    vkUpdateDescriptorSets(c.dev, (uint32_t)w.size(), w.data(), 0, nullptr);
}

static void freePipe(Ctx& c, Pipe& p) {
    if (p.dp) vkDestroyDescriptorPool(c.dev, p.dp, nullptr);
    if (p.p) vkDestroyPipeline(c.dev, p.p, nullptr);
    if (p.pl) vkDestroyPipelineLayout(c.dev, p.pl, nullptr);
    if (p.dsl) vkDestroyDescriptorSetLayout(c.dev, p.dsl, nullptr);
    if (p.sm) vkDestroyShaderModule(c.dev, p.sm, nullptr);
    p = Pipe{};
}

// Records `reps` back-to-back dispatches between two timestamps, runs it, returns GPU seconds for the whole batch.
static double timedDispatches(Ctx& c, VkQueryPool qp, Pipe& p, const void* pc, uint32_t pcSize, uint32_t groups, int reps) {
    VkCommandBuffer cb = allocCmd(c, c.cpool);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
    vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pc);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    for (int i = 0; i < reps; i++) {
        vkCmdDispatch(cb, groups, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    vk(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    auto t0 = std::chrono::steady_clock::now();
    submitWait(c, c.cq, cb);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    uint64_t ts[2] = {0, 0};
    double sec = wall;
    if (c.tsBits > 0 && vkGetQueryPoolResults(c.dev, qp, 0, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        uint64_t mask = c.tsBits >= 64 ? ~0ull : ((1ull << c.tsBits) - 1);
        uint64_t d = (ts[1] - ts[0]) & mask;
        double s = (double)d * (double)c.props.limits.timestampPeriod * 1e-9;
        if (s > 0) sec = s;
    }
    vkFreeCommandBuffers(c.dev, c.cpool, 1, &cb);
    return sec;
}

static const int kWarm = 2, kReps = 5;

static uint64_t freeDeviceLocal(const Ctx& c) {
    // Largest device-local heap; subtract usage when VK_EXT_memory_budget is available.
    uint32_t best = 0; uint64_t bestSize = 0;
    for (uint32_t i = 0; i < c.mem.memoryHeapCount; i++)
        if ((c.mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && c.mem.memoryHeaps[i].size >= bestSize) { best = i; bestSize = c.mem.memoryHeaps[i].size; }
    if (!c.budget) return bestSize;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    mp.pNext = &mb;
    vkGetPhysicalDeviceMemoryProperties2(c.phys, &mp);
    uint64_t b = mb.heapBudget[best], u = mb.heapUsage[best];
    return b > u ? b - u : 0;
}

struct Results { double read = -1, copy = -1, h2d = -1, d2h = -1, fp16 = -1; };

static void vramTests(Ctx& c, const Options& o, Results& R) {
    uint64_t limit = std::min<uint64_t>(c.props.limits.maxStorageBufferRange, 4 * kGiB);
    uint64_t freeB = freeDeviceLocal(c);
    uint64_t S = o.sizeMB ? o.sizeMB * kMiB : std::min<uint64_t>(kGiB, freeB / 4);
    S = std::min(S, limit);
    S = S / kMiB * kMiB;
    if (S < 16 * kMiB) throw Err("not enough free device memory for the VRAM test");
    fprintf(stderr, "ibgpu: VRAM buffer %llu MiB (free %llu MiB)\n", (unsigned long long)(S / kMiB), (unsigned long long)(freeB / kMiB));

    Buf A = makeBuf(c, S, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    Buf B = makeBuf(c, S, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf K = makeBuf(c, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    {   // fill with a pattern so pages are resident and the sink is zero
        VkCommandBuffer cb = allocCmd(c, c.cpool);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cb, &bi);
        vkCmdFillBuffer(cb, A.b, 0, S, 0x01020304u);
        vkCmdFillBuffer(cb, B.b, 0, S, 0u);
        vkCmdFillBuffer(cb, K.b, 0, 4096, 0u);
        vkEndCommandBuffer(cb);
        submitWait(c, c.cq, cb);
        vkFreeCommandBuffers(c.dev, c.cpool, 1, &cb);
    }
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2;
    VkQueryPool qp; vk(vkCreateQueryPool(c.dev, &qi, nullptr, &qp), "vkCreateQueryPool");

    struct PC { uint32_t n, stride; } pc;
    pc.n = (uint32_t)(S / 16);
    uint32_t groups = std::min<uint32_t>(c.props.limits.maxComputeWorkGroupCount[0], 8192);
    pc.stride = groups * 256;

    const int inner = 4;  // dispatches per timed batch, amortises launch/ramp overhead
    {
        Pipe p = makePipe(c, spv_read, spv_read_size, 2, sizeof pc);
        bindBuffers(c, p, {&A, &K});
        double best = 1e30;
        for (int i = 0; i < kWarm + kReps; i++) {
            double s = timedDispatches(c, qp, p, &pc, sizeof pc, groups, inner);
            if (i >= kWarm) best = std::min(best, s);
        }
        R.read = (double)S * inner / best / kGB;
        freePipe(c, p);
    }
    {
        Pipe p = makePipe(c, spv_copy, spv_copy_size, 2, sizeof pc);
        bindBuffers(c, p, {&A, &B});
        double best = 1e30;
        for (int i = 0; i < kWarm + kReps; i++) {
            double s = timedDispatches(c, qp, p, &pc, sizeof pc, groups, inner);
            if (i >= kWarm) best = std::min(best, s);
        }
        R.copy = 2.0 * (double)S * inner / best / kGB;  // STREAM convention: bytes read + bytes written
        freePipe(c, p);
    }
    vkDestroyQueryPool(c.dev, qp, nullptr);
    freeBuf(c, A); freeBuf(c, B); freeBuf(c, K);
}

static void fp16Test(Ctx& c, Results& R) {
    Buf K = makeBuf(c, 4 * 1024 * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2;
    VkQueryPool qp; vk(vkCreateQueryPool(c.dev, &qi, nullptr, &qp), "vkCreateQueryPool");
    struct PC { uint32_t iters; float seed; } pc{4096, 0.5f};
    Pipe p = makePipe(c, spv_fp16, spv_fp16_size, 1, sizeof pc);
    bindBuffers(c, p, {&K});
    uint32_t groups = 4096;  // 1M threads; the sink buffer is only written on an impossible value
    double best = 1e30;
    for (int i = 0; i < kWarm + kReps; i++) {
        double s = timedDispatches(c, qp, p, &pc, sizeof pc, groups, 1);
        if (i >= kWarm) best = std::min(best, s);
    }
    // per thread per iter: 8 chains * 2 lanes * 2 flop (fma)
    double flops = (double)groups * 256.0 * pc.iters * 8.0 * 2.0 * 2.0;
    R.fp16 = flops / best / 1e12;
    freePipe(c, p); vkDestroyQueryPool(c.dev, qp, nullptr); freeBuf(c, K);
}

static void pcieTests(Ctx& c, const Options& o, Results& R) {
    uint64_t S = (o.sizeMB ? std::min<uint64_t>(o.sizeMB, 256) : 256) * kMiB;
    uint64_t freeB = freeDeviceLocal(c);
    S = std::min<uint64_t>(S, freeB / 4) / kMiB * kMiB;
    if (S < 8 * kMiB) throw Err("not enough free device memory for the PCIe test");
    Buf H = makeBuf(c, S, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    Buf D = makeBuf(c, S, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    // Try every transfer-capable queue family we created queues for; keep the best.
    for (size_t qi = 0; qi < c.xq.size(); qi++) {
        for (int dir = 0; dir < 2; dir++) {  // 0 = H2D, 1 = D2H
            VkCommandBuffer cb = allocCmd(c, c.xpool[qi]);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cb, &bi);
            VkBufferCopy rg{0, 0, S};
            if (dir == 0) vkCmdCopyBuffer(cb, H.b, D.b, 1, &rg); else vkCmdCopyBuffer(cb, D.b, H.b, 1, &rg);
            vkEndCommandBuffer(cb);
            double best = 1e30;
            for (int i = 0; i < kWarm + kReps; i++) {
                auto t0 = std::chrono::steady_clock::now();
                submitWait(c, c.xq[qi], cb);
                double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (i >= kWarm) best = std::min(best, s);
            }
            double gbs = (double)S / best / kGB;
            double& slot = dir == 0 ? R.h2d : R.d2h;
            slot = std::max(slot, gbs);
            vkFreeCommandBuffers(c.dev, c.xpool[qi], 1, &cb);
        }
    }
    freeBuf(c, H); freeBuf(c, D);
}

static std::string driverString(const Ctx& c) {
    uint32_t v = c.props.driverVersion, vid = c.props.vendorID;
    char b[64];
    if (vid == 0x10DE) snprintf(b, sizeof b, "%u.%u.%u.%u", v >> 22, (v >> 14) & 0xff, (v >> 6) & 0xff, v & 0x3f);
    else snprintf(b, sizeof b, "%u.%u.%u", v >> 22, (v >> 12) & 0x3ff, v & 0xfff);
    return b;
}

static const char* typeName(VkPhysicalDeviceType t) {
    switch (t) { case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete"; case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
                 case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual"; case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu"; default: return "other"; }
}

static int rankOf(VkPhysicalDeviceType t) {
    switch (t) { case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 0; case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 1;
                 case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2; default: return 9; }
}

static bool hasExt(const std::vector<VkExtensionProperties>& v, const char* n) {
    for (auto& e : v) if (!strcmp(e.extensionName, n)) return true;
    return false;
}

static void setupDevice(Ctx& c, VkPhysicalDevice pd, bool wantFp16) {
    c.phys = pd;
    vkGetPhysicalDeviceProperties(pd, &c.props);
    vkGetPhysicalDeviceMemoryProperties(pd, &c.mem);
    c.apiVersion = c.props.apiVersion;
    uint32_t n = 0; vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n); vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, exts.data());
    c.budget = hasExt(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    std::vector<const char*> enable;
    if (c.budget) enable.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    if (wantFp16 && c.apiVersion >= VK_API_VERSION_1_2 && vkGetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f16;
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        c.fp16 = f16.shaderFloat16 == VK_TRUE;
    }
    VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    if (c.apiVersion >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &dp; vkGetPhysicalDeviceProperties2(pd, &p2);
        c.driverInfo = std::string(dp.driverName) + (dp.driverInfo[0] ? std::string(" ") + dp.driverInfo : "");
    }

    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
    int cf = -1, tf = -1;
    for (uint32_t i = 0; i < nq; i++) {  // compute family: prefer compute+graphics, with timestamps
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits > 0 && cf < 0) cf = (int)i;
    }
    if (cf < 0) for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { cf = (int)i; break; }
    if (cf < 0) throw Err("device has no compute queue");
    c.cfam = (uint32_t)cf; c.tsBits = qf[cf].timestampValidBits;
    for (uint32_t i = 0; i < nq; i++)  // dedicated DMA family: transfer but no graphics/compute
        if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) { tf = (int)i; break; }
    c.xferFams.push_back(c.cfam);  // graphics/compute queues implicitly support transfer
    if (tf >= 0 && (uint32_t)tf != c.cfam) c.xferFams.push_back((uint32_t)tf);

    float prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qci;
    for (uint32_t f : c.xferFams) { VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; q.queueFamilyIndex = f; q.queueCount = 1; q.pQueuePriorities = &prio; qci.push_back(q); }
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.queueCreateInfoCount = (uint32_t)qci.size(); di.pQueueCreateInfos = qci.data();
    di.enabledExtensionCount = (uint32_t)enable.size(); di.ppEnabledExtensionNames = enable.data();
    VkPhysicalDeviceFeatures2 enableF2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (c.fp16) {
        VkPhysicalDeviceShaderFloat16Int8Features on{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        on.shaderFloat16 = VK_TRUE;
        static VkPhysicalDeviceShaderFloat16Int8Features keep; keep = on;
        enableF2.pNext = &keep; di.pNext = &enableF2;
    }
    vk(vkCreateDevice(pd, &di, nullptr, &c.dev), "vkCreateDevice");
    volkLoadDevice(c.dev);
    vkGetDeviceQueue(c.dev, c.cfam, 0, &c.cq);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = c.cfam;
    vk(vkCreateCommandPool(c.dev, &pi, nullptr, &c.cpool), "vkCreateCommandPool");
    for (uint32_t f : c.xferFams) {
        VkQueue q; vkGetDeviceQueue(c.dev, f, 0, &q); c.xq.push_back(q);
        VkCommandPool p; pi.queueFamilyIndex = f;
        vk(vkCreateCommandPool(c.dev, &pi, nullptr, &p), "vkCreateCommandPool");
        c.xpool.push_back(p);
    }
}

static std::string num(double v) { char b[64]; snprintf(b, sizeof b, "%.3f", v); return b; }

static void usage() {
    fprintf(stderr,
        "ibgpu " IBGPU_VERSION " - Vulkan GPU microbenchmarks, prints one JSON object on stdout\n"
        "  --list         list Vulkan devices (JSON) and exit\n"
        "  --device N     device index from --list (default: first discrete, else integrated GPU)\n"
        "  --full         also measure FP16 FMA throughput\n"
        "  --size-mb N    VRAM test buffer size in MiB (default min(1024, 25%% of free VRAM))\n");
}

int main(int argc, char** argv) {
    Options o;
    try {
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            if (a == "--list") o.list = true;
            else if (a == "--full") o.full = true;
            else if (a == "--help" || a == "-h") o.help = true;
            else if (a == "--device" && i + 1 < argc) o.device = atoi(argv[++i]);
            else if (a == "--size-mb" && i + 1 < argc) o.sizeMB = strtoull(argv[++i], nullptr, 10);
            else throw Err("unknown or incomplete option: " + a);
        }
        if (o.help) { usage(); return 0; }
        if (volkInitialize() != VK_SUCCESS) throw Err("Vulkan loader not found (libvulkan.so.1 / vulkan-1.dll); install GPU drivers");
        uint32_t iv = VK_API_VERSION_1_0;
        if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&iv);
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "ibgpu"; app.apiVersion = iv >= VK_API_VERSION_1_2 ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;
        if (iv < VK_API_VERSION_1_1) app.apiVersion = VK_API_VERSION_1_0;
        std::vector<const char*> iext;
        uint32_t ne = 0; vkEnumerateInstanceExtensionProperties(nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ie(ne); vkEnumerateInstanceExtensionProperties(nullptr, &ne, ie.data());
        VkInstanceCreateFlags flags = 0;
        if (hasExt(ie, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {  // MoltenVK etc.
            iext.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
        if (app.apiVersion == VK_API_VERSION_1_0 && hasExt(ie, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME))
            iext.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app; ici.flags = flags;
        ici.enabledExtensionCount = (uint32_t)iext.size(); ici.ppEnabledExtensionNames = iext.data();
        Ctx c;
        vk(vkCreateInstance(&ici, nullptr, &c.inst), "vkCreateInstance");
        volkLoadInstance(c.inst);

        uint32_t nd = 0; vkEnumeratePhysicalDevices(c.inst, &nd, nullptr);
        std::vector<VkPhysicalDevice> pds(nd); vkEnumeratePhysicalDevices(c.inst, &nd, pds.data());
        if (nd == 0) throw Err("no Vulkan devices found");
        std::vector<VkPhysicalDeviceProperties> pp(nd);
        for (uint32_t i = 0; i < nd; i++) vkGetPhysicalDeviceProperties(pds[i], &pp[i]);

        if (o.list) {
            printf("{\"tool\":%s,\"devices\":[", jstr(g_tool).c_str());
            for (uint32_t i = 0; i < nd; i++)
                printf("%s{\"index\":%u,\"name\":%s,\"type\":\"%s\",\"vendor_id\":%u,\"device_id\":%u}", i ? "," : "", i,
                       jstr(pp[i].deviceName).c_str(), typeName(pp[i].deviceType), pp[i].vendorID, pp[i].deviceID);
            printf("]}\n");
            return 0;
        }

        int sel = o.device;
        if (sel < 0) {
            int best = 9;
            for (uint32_t i = 0; i < nd; i++) if (rankOf(pp[i].deviceType) < best) { best = rankOf(pp[i].deviceType); sel = (int)i; }
            if (best >= 9) throw Err("no GPU device found (only CPU/software Vulkan devices); use --device N to force one");
        }
        if (sel < 0 || (uint32_t)sel >= nd) throw Err("--device index out of range");

        setupDevice(c, pds[sel], o.full);
        Results R;
        vramTests(c, o, R);
        pcieTests(c, o, R);
        if (o.full && c.fp16) fp16Test(c, R);
        else if (o.full) fprintf(stderr, "ibgpu: shaderFloat16 not supported; skipping fp16_tflops\n");

        std::string j = "{\"tool\":" + jstr(g_tool) + ",\"device_name\":" + jstr(c.props.deviceName) +
            ",\"device_type\":\"" + typeName(c.props.deviceType) + "\",\"vendor_id\":" + std::to_string(c.props.vendorID) +
            ",\"device_id\":" + std::to_string(c.props.deviceID) + ",\"driver_version\":" + jstr(driverString(c)) +
            ",\"driver_version_raw\":" + std::to_string(c.props.driverVersion);
        if (!c.driverInfo.empty()) j += ",\"driver_info\":" + jstr(c.driverInfo);
        j += ",\"vram_read_gbs\":" + num(R.read) + ",\"vram_copy_gbs\":" + num(R.copy) + ",\"h2d_gbs\":" + num(R.h2d) + ",\"d2h_gbs\":" + num(R.d2h);
        if (R.fp16 >= 0) j += ",\"fp16_tflops\":" + num(R.fp16);
        j += "}";
        printf("%s\n", j.c_str());
        // process exit frees the Vulkan objects; avoids driver teardown crashes
        fflush(stdout);
        return 0;
    } catch (const std::exception& e) {
        printf("{\"error\":%s,\"tool\":%s}\n", jstr(e.what()).c_str(), jstr(g_tool).c_str());
        return 1;
    }
}
