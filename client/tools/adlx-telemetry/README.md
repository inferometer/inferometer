# adlx-telemetry

Small Windows helper that adds AMD GPU temperature and power to Inferometer telemetry.

The Windows GPU performance counters (`client/internal/wingpu`) give utilization and dedicated VRAM
only. On the RX 9070 XT (RDNA4, gfx1201) neither `amd-smi` nor `rocm-smi` is shipped, legacy ADL is
dead, and `amdadlx64.dll` exposes only the ADLX API. This helper uses
`IADLXPerformanceMonitoringServices::GetCurrentGPUMetrics` to read the sensors the counters cannot.

## ADLX SDK version

Targets **ADLX SDK v2.0** (September 2026), the release at
<https://github.com/GPUOpen-LibrariesAndSDKs/ADLX/releases/tag/v2.0>. Download the SDK archive from
that release and extract it; `ADLX_SDK` points at the extracted root (the directory containing
`SDK/Include/ADLX.h`). Only `SDK/Include` is needed; the helper loads `amdadlx64.dll` from the
installed AMD driver at runtime with `LoadLibraryW`, so no proprietary library or binary is vendored
in this repository. The ADLX 1.4/1.5 headers also work for the interfaces used here; v2.0 is the
documented baseline and the version the Windows build check should use.

## Build (Windows)

```bat
set ADLX_SDK=C:\path\to\ADLX
build_windows.bat
```

or, for a throwaway compile check:

```bat
set ADLX_SDK=C:\path\to\ADLX
compile_check.bat
```

The helper is written in C++17 and builds with Visual Studio 2022 (MSVC x64) or clang-cl. The output
is `build\Release\adlx-telemetry.exe`.

## Install / discovery

Copy `adlx-telemetry.exe` next to `inferometer.exe`, or put it on `PATH`. The client looks next to its
own executable first, then for `adlx-telemetry` / `adlx-telemetry.exe` on `PATH`. It starts the helper
once per run in stream mode:

```text
adlx-telemetry --stream --interval-ms 1000
```

If the helper is missing or produces no samples, the client leaves temperature and power unset and
adds one `detection_warnings[]` entry. It never fills a value from another sensor.

## Output

One JSON object per GPU per tick, no wrapper. Only metrics ADLX actually reports are present.

```json
{"gpu":0,"name":"AMD Radeon RX 9070 XT","edge_c":61.50,"hotspot_c":78.00,"power_w":245.30,"fan_rpm":1200,"gfx_mhz":2400,"mem_mhz":2500,"vram_used_mb":7582}
```

| Field | Source | Unit | Notes |
|---|---|---|---|
| `gpu` | `IADLXGPUList` position | - | ADLX only enumerates AMD adapters |
| `name` | `IADLXGPU::Name` | - | matched against `Hardware.GPUs[].Name` when available |
| `edge_c` | `IADLXGPUMetrics::GPUTemperature` | °C | edge/die average; used for `GPUSample.TempC` |
| `hotspot_c` | `IADLXGPUMetrics::GPUHotspotTemperature` | °C | junction/hotspot; informational |
| `power_w` | `IADLXGPUMetrics::GPUPower` | W | falls back to `GPUTotalBoardPower` only when package power is unavailable |
| `fan_rpm` | `IADLXGPUMetrics::GPUFanSpeed` | RPM | |
| `gfx_mhz` | `IADLXGPUMetrics::GPUClockSpeed` | MHz | core clock |
| `mem_mhz` | `IADLXGPUMetrics::GPUVRAMClockSpeed` | MHz | memory clock |
| `vram_used_mb` | `IADLXGPUMetrics::GPUVRAM` | MB | fallback only; the performance counters win |

`--version` prints the helper version. `--help` prints usage.

## Limitations

- ADLX needs the AMD display driver loaded in the user session; a headless/remote session can fail
  to initialize. The helper exits 2 with a message on stderr and the client falls back to counters.
- One shot per second is deliberate: temperature and power move slowly, and the client keeps the
  last reading for 5 s. Utilization keeps its 4 Hz counter path.
- `GPUTemperature` is edge temperature, matching Linux `temp1_input`. Hotspot is reported separately
  and is not substituted for edge.
- Power reads zero at idle on some drivers; a zero is omitted, not reported as 0 W.
- The helper is shipped as `adlx-telemetry.exe` inside the Windows release archive, next to
  `inferometer.exe` (`.github/workflows/ibgpu.yml` builds it from this source with the ADLX v2.0 headers).
  Build it from source here only for development or a platform the release does not cover.
