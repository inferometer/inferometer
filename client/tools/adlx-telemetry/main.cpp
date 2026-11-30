// adlx-telemetry: minimal AMD ADLX performance-monitoring helper for Inferometer on Windows.
//
// The Windows GPU performance counters expose utilization and dedicated VRAM only. This helper adds
// the fields they cannot read on AMD RDNA4: edge temperature, hotspot, package power, fan speed,
// clocks and VRAM used. It prints one JSON object per GPU per tick and nothing else on stdout:
//
//   {"gpu":0,"name":"AMD Radeon RX 9070 XT","edge_c":61.50,"hotspot_c":78.00,
//    "power_w":245.30,"fan_rpm":1200,"gfx_mhz":2400,"mem_mhz":2500,"vram_used_mb":7582}
//
// Only metrics ADLX reports are present. A metric that is unsupported, returns an error, or reads
// zero is omitted; this helper never substitutes or estimates a value.
//
// Usage:
//   adlx-telemetry                 one shot
//   adlx-telemetry --stream        one line per GPU every --interval-ms (default 1000)
//   adlx-telemetry --version
//
// Build against the ADLX SDK headers only (SDK/Include); amdadlx64.dll is loaded at runtime, so no
// import library or proprietary binary is vendored. See README.md in this directory.

#include <windows.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "ADLX.h"
#include "IPerformanceMonitoring.h"

using namespace adlx;

namespace {

std::atomic<bool> g_stop{false};

BOOL WINAPI ctrlHandler(DWORD) {
    g_stop = true;
    return TRUE;
}

void jsonEscape(const char* s, std::string& out) {
    if (!s) return;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        switch (*p) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (*p < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", *p);
                out += buf;
            } else {
                out += static_cast<char>(*p);
            }
        }
    }
}

bool supported(IADLXGPUMetricsSupport* support, ADLX_RESULT (ADLX_STD_CALL IADLXGPUMetricsSupport::*check)(adlx_bool*)) {
    if (!support) return true; // no support object: try the metric and trust its result
    adlx_bool yes = false;
    return ADLX_SUCCEEDED((support->*check)(&yes)) && yes;
}

void printReading(int index, const char* name, IADLXGPUMetricsSupport* support, IADLXGPUMetrics* m) {
    std::string line = "{\"gpu\":";
    line += std::to_string(index);
    line += ",\"name\":\"";
    jsonEscape(name, line);
    line += "\"";

    auto addDouble = [&line](const char* key, double v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), ",\"%s\":%.2f", key, v);
        line += buf;
    };
    auto addInt = [&line](const char* key, long long v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), ",\"%s\":%lld", key, v);
        line += buf;
    };

    if (supported(support, &IADLXGPUMetricsSupport::IsSupportedGPUTemperature)) {
        adlx_double v = 0;
        if (ADLX_SUCCEEDED(m->GPUTemperature(&v)) && v > 0) addDouble("edge_c", v);
    }
    if (supported(support, &IADLXGPUMetricsSupport::IsSupportedGPUHotspotTemperature)) {
        adlx_double v = 0;
        if (ADLX_SUCCEEDED(m->GPUHotspotTemperature(&v)) && v > 0) addDouble("hotspot_c", v);
    }
    // GPUPower is the GPU package power; fall back to total board power only when it is unavailable.
    bool havePower = false;
    if (supported(support, &IADLXGPUMetricsSupport::IsSupportedGPUPower)) {
        adlx_double v = 0;
        if (ADLX_SUCCEEDED(m->GPUPower(&v)) && v > 0) {
            addDouble("power_w", v);
            havePower = true;
        }
    }
    if (!havePower && supported(support, &IADLXGPUMetricsSupport::IsSupportedGPUTotalBoardPower)) {
        adlx_double v = 0;
        if (ADLX_SUCCEEDED(m->GPUTotalBoardPower(&v)) && v > 0) addDouble("power_w", v);
    }
    if (supported(support, &IADLXGPUMetricsSupport::IsSupportedGPUFanSpeed)) {
        adlx_int v = 0;
        if (ADLX_SUCCEEDED(m->GPUFanSpeed(&v)) && v > 0) addInt("fan_rpm", v);
    }
    if (supported(support, &IADLXGPUMetricsSupport::IsSupportedGPUClockSpeed)) {
        adlx_int v = 0;
        if (ADLX_SUCCEEDED(m->GPUClockSpeed(&v)) && v > 0) addInt("gfx_mhz", v);
    }
    if (supported(support, &IADLXGPUMetricsSupport::IsSupportedGPUVRAMClockSpeed)) {
        adlx_int v = 0;
        if (ADLX_SUCCEEDED(m->GPUVRAMClockSpeed(&v)) && v > 0) addInt("mem_mhz", v);
    }
    if (supported(support, &IADLXGPUMetricsSupport::IsSupportedGPUVRAM)) {
        adlx_int v = 0;
        if (ADLX_SUCCEEDED(m->GPUVRAM(&v)) && v > 0) addInt("vram_used_mb", v);
    }

    line += "}\n";
    std::fputs(line.c_str(), stdout);
    std::fflush(stdout);
}

void usage() {
    std::fputs(
        "usage: adlx-telemetry [--stream] [--interval-ms N]\n"
        "       adlx-telemetry --version\n",
        stderr);
}

} // namespace

int main(int argc, char** argv) {
    bool stream = false;
    int intervalMs = 1000;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stream") == 0) {
            stream = true;
        } else if (std::strcmp(argv[i], "--interval-ms") == 0 && i + 1 < argc) {
            intervalMs = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--version") == 0) {
            std::puts("adlx-telemetry 1.0.0");
            return 0;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            usage();
            return 0;
        } else {
            usage();
            return 2;
        }
    }
    if (intervalMs < 100) intervalMs = 100;
    SetConsoleCtrlHandler(ctrlHandler, TRUE);

    HMODULE dll = LoadLibraryW(ADLX_DLL_NAMEW);
    if (!dll) {
        std::fprintf(stderr, "adlx-telemetry: cannot load %ls (AMD driver not installed?)\n", ADLX_DLL_NAMEW);
        return 2;
    }
    auto initialize = reinterpret_cast<ADLXInitialize_Fn>(GetProcAddress(dll, ADLX_INIT_FUNCTION_NAME));
    if (!initialize) {
        std::fprintf(stderr, "adlx-telemetry: %s not exported by %ls\n", ADLX_INIT_FUNCTION_NAME, ADLX_DLL_NAMEW);
        FreeLibrary(dll);
        return 2;
    }
    auto terminate = reinterpret_cast<ADLXTerminate_Fn>(GetProcAddress(dll, ADLX_TERMINATE_FUNCTION_NAME));

    IADLXSystem* system = nullptr;
    ADLX_RESULT res = initialize(ADLX_FULL_VERSION, &system);
    if (!ADLX_SUCCEEDED(res) || !system) {
        std::fprintf(stderr, "adlx-telemetry: ADLXInitialize failed (%d)\n", static_cast<int>(res));
        FreeLibrary(dll);
        return 2;
    }

    IADLXPerformanceMonitoringServices* perf = nullptr;
    res = system->GetPerformanceMonitoringServices(&perf);
    if (!ADLX_SUCCEEDED(res) || !perf) {
        std::fprintf(stderr, "adlx-telemetry: performance monitoring unavailable (%d)\n", static_cast<int>(res));
        system->Release();
        if (terminate) terminate();
        FreeLibrary(dll);
        return 2;
    }

    IADLXGPUList* gpus = nullptr;
    res = system->GetGPUs(&gpus);
    if (!ADLX_SUCCEEDED(res) || !gpus) {
        std::fprintf(stderr, "adlx-telemetry: GPU list unavailable (%d)\n", static_cast<int>(res));
        perf->Release();
        system->Release();
        if (terminate) terminate();
        FreeLibrary(dll);
        return 2;
    }

    do {
        const adlx_uint begin = gpus->Begin();
        const adlx_uint end = gpus->End();
        for (adlx_uint i = begin; i < end && !g_stop; ++i) {
            IADLXGPU* gpu = nullptr;
            if (!ADLX_SUCCEEDED(gpus->At(i, &gpu)) || !gpu) continue;
            const char* name = "";
            gpu->Name(&name);

            IADLXGPUMetricsSupport* support = nullptr;
            if (!ADLX_SUCCEEDED(perf->GetSupportedGPUMetrics(gpu, &support))) support = nullptr;

            IADLXGPUMetrics* metrics = nullptr;
            if (ADLX_SUCCEEDED(perf->GetCurrentGPUMetrics(gpu, &metrics)) && metrics) {
                printReading(static_cast<int>(i - begin), name, support, metrics);
                metrics->Release();
            }
            if (support) support->Release();
            gpu->Release();
        }
        if (!stream) break;
        for (int slept = 0; slept < intervalMs && !g_stop; slept += 100) Sleep(100);
    } while (!g_stop);

    gpus->Release();
    perf->Release();
    system->Release();
    if (terminate) terminate();
    FreeLibrary(dll);
    return 0;
}
