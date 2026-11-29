# ibgpu

Tiny native GPU microbenchmark helper for Inferometer (docs/ARCHITECTURE.md D8, docs/BENCHMARK_SPEC.md section 3).
Prints ONE JSON object on stdout. Diagnostics go to stderr. On failure it prints `{"error": "...", "tool": "..."}` and exits 1.

* `main.cpp`: Vulkan compute (NVIDIA / AMD / Intel, Linux and Windows). Vulkan is loaded dynamically through
  [volk](https://github.com/zeux/volk), so building needs no Vulkan SDK and the binary needs only the GPU driver's loader at run time.
* `metal/ibgpu.swift`: macOS (Apple silicon, unified memory).
* `shaders/*.comp`: GLSL compute shaders, compiled to SPIR-V at build time and embedded in the binary.

## What it measures

| Field | Method |
|---|---|
| `vram_read_gbs` | uvec4 grid-stride loads + XOR reduction over a device-local buffer of min(1 GiB, 25% of free VRAM, via `VK_EXT_memory_budget` when present). GPU timestamp queries (scaled by `timestampPeriod`), best of 5 after 2 warmups. |
| `vram_copy_gbs` | shader copy A to B, same buffer size. STREAM convention: bytes read + bytes written. |
| `h2d_gbs`, `d2h_gbs` | `vkCmdCopyBuffer` between a host-visible (system RAM) buffer and device-local memory, 256 MiB, best of 5; tries the graphics/compute queue and a dedicated transfer queue when one exists, keeps the best. Wall-clock timing around submit/wait. |
| `fp16_tflops` | only with `--full` and `shaderFloat16`: packed f16vec2 FMA chains. Omitted if unsupported. |

All rates are GB/s with 1 GB = 1e9 bytes. Output also contains `device_name`, `device_type`, `vendor_id`, `device_id`,
`driver_version` (decoded string), `driver_version_raw`, and `driver_info` when available.

```
{"tool":"ibgpu 0.1.0 vulkan","device_name":"NVIDIA GeForce RTX 2070 SUPER","device_type":"discrete","vendor_id":4318,"device_id":7812,"driver_version":"...","vram_read_gbs":...,"vram_copy_gbs":...,"h2d_gbs":...,"d2h_gbs":...}
```

Options: `--list` (JSON device list, no GPU load), `--device N` (default: first discrete GPU, else integrated; CPU/software
devices are never auto-selected), `--full` (adds FP16), `--size-mb N` (VRAM test buffer size).
The Metal build reports `"unified": true`, `vram_read_gbs` and `vram_copy_gbs` only (no PCIe fields).

## Build

Requirements: CMake >= 3.20, a C++17 compiler, git and network access (FetchContent downloads Vulkan-Headers and volk,
pinned to `vulkan-sdk-1.4.357.0`).

Shader compiler: if `glslc` or `glslangValidator` is on PATH (Vulkan SDK, `apt install glslang-tools`, `brew install glslang`) it is used.
Otherwise CMake downloads and builds glslang (same pinned tag) automatically; that adds about 30 s of compile time once.

```sh
# Linux
cmake -S helpers/ibgpu -B build/ibgpu -DCMAKE_BUILD_TYPE=Release && cmake --build build/ibgpu -j
./build/ibgpu/ibgpu --list

# Windows (Visual Studio 2022, x64)
cmake -S helpers/ibgpu -B build/ibgpu -G "Visual Studio 17 2022" -A x64
cmake --build build/ibgpu --config Release
build\ibgpu\Release\ibgpu.exe --list

# macOS (Metal, no CMake needed)
swiftc -O helpers/ibgpu/metal/ibgpu.swift -o ibgpu
```

(The Vulkan CMake build also works on macOS with MoltenVK, but the Swift/Metal build is the supported path there.)

## How the Go client finds it

`client/internal/microbench/gpu.go` looks for `ibgpu` on `PATH`, then for `ibgpu` (`ibgpu.exe` on Windows) in the same
directory as the running `inferometer` executable. If absent, GPU fields are left null. Release archives should ship the binary
next to `inferometer`. The helper takes a few seconds; the runner must allow it a timeout longer than the default 3 s probe.

## Notes and caveats

* Run it while the GPU is otherwise idle; other GPU work (including a loaded engine) lowers the numbers, and a loaded engine
  shrinks the free-VRAM based buffer size.
* The Metal path is unverified on hardware. Unified-memory bandwidth there is the GPU-visible figure, not a CPU STREAM figure.
* CI: `.github/workflows/ibgpu.yml` builds the release binaries. `release.yml` calls that workflow (`workflow_call`), downloads
  its artifacts, and goreleaser puts the helper in every platform archive.

## Release packaging

Every release archive contains the helper next to `inferometer`:

| Archive target | Helper | Backend | Runtime dependency |
|---|---|---|---|
| `linux_amd64` | `ibgpu` | Vulkan | `libvulkan.so.1`, a GPU driver ICD, glibc 2.34+ |
| `linux_arm64` | `ibgpu` | Vulkan | `libvulkan.so.1`, a GPU driver ICD, glibc 2.34+ |
| `windows_amd64` | `ibgpu.exe` | Vulkan | `vulkan-1.dll` from the GPU driver (static MSVC runtime) |
| `darwin_amd64` | `ibgpu` (universal) | Metal | Metal, built into macOS |
| `darwin_arm64` | `ibgpu` (universal) | Metal | Metal, built into macOS |

The Vulkan builds load the loader dynamically through volk, so neither build nor run time needs the Vulkan SDK. Linux helpers
are built on Ubuntu 22.04 (glibc 2.34 floor) and the Windows helper links the MSVC runtime statically. A machine with no Vulkan
loader/driver (headless server, container, VM without GPU passthrough) still runs `inferometer`; `ibgpu` exits 1 and the client
leaves the GPU microbenchmark fields null. The Metal helper is a universal arm64+x86_64 binary; it needs no MoltenVK and no
Swift toolchain at run time. Windows arm64 is not a client release target, so no `ibgpu.exe` is built for it.

`release.yml` verifies that all five platform archives contain the helper before publishing. The helper is not a spec-sheet
fallback: if it is absent or fails, `vram_read_gbs` (and therefore the published `measured_bw_gbs`) stays null.

ibgpu reports bandwidth and TFLOPS only; GPU utilisation and VRAM use during a run come from the client's own Windows
performance-counter sampler (`client/internal/wingpu`), which has no power reading for AMD or Intel.
