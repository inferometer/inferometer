// ibgpu (Metal): macOS equivalent of the Vulkan helper. UNTESTED on real hardware by the authors of the
// first revision (written on Linux); built in CI with swiftc.
//
// Apple silicon has unified memory, so there is no PCIe link: we report vram_read_gbs / vram_copy_gbs
// (memory bandwidth as seen by the GPU), set "unified": true, and omit h2d_gbs / d2h_gbs.
// Output: ONE JSON object on stdout, same field names as the Vulkan build. Errors: {"error": ...}, exit 1.
//
// Build: swiftc -O ibgpu.swift -o ibgpu      Usage: ibgpu [--size-mb N] [--full] [--list]
import Foundation
import Metal

let version = "0.1.0"
let tool = "ibgpu \(version) metal"

func jstr(_ s: String) -> String {
    let data = try? JSONSerialization.data(withJSONObject: [s], options: [])
    guard let d = data, let t = String(data: d, encoding: .utf8) else { return "\"\"" }
    return String(t.dropFirst().dropLast())  // strip the [ ] of the one-element array
}

func fail(_ msg: String) -> Never {
    print("{\"error\":\(jstr(msg)),\"tool\":\(jstr(tool))}")
    exit(1)
}

// Metal Shading Language, compiled at run time (no Xcode metal toolchain needed).
let msl = """
#include <metal_stdlib>
using namespace metal;
kernel void rd(device const uint4* src [[buffer(0)]], device uint* sink [[buffer(1)]],
               constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]],
               uint total [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < n; i += total) acc ^= src[i];
    uint r = acc.x ^ acc.y ^ acc.z ^ acc.w;
    if (r == 0x9E3779B9u) sink[gid & 255u] = r;   // defeats dead-code elimination
}
kernel void cp(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
               constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]],
               uint total [[threads_per_grid]]) {
    for (uint i = gid; i < n; i += total) dst[i] = src[i];
}
"""

var sizeMB = 0
var list = false
var args = Array(CommandLine.arguments.dropFirst())
while !args.isEmpty {
    let a = args.removeFirst()
    switch a {
    case "--size-mb": sizeMB = Int(args.isEmpty ? "0" : args.removeFirst()) ?? 0
    case "--list": list = true
    case "--full", "--device": if a == "--device" && !args.isEmpty { _ = args.removeFirst() }  // accepted, ignored
    default: fail("unknown option \(a)")
    }
}

let devices = MTLCopyAllDevices()
if list {
    let items = devices.enumerated().map { "{\"index\":\($0.offset),\"name\":\(jstr($0.element.name)),\"unified\":\($0.element.hasUnifiedMemory)}" }
    print("{\"tool\":\(jstr(tool)),\"devices\":[\(items.joined(separator: ","))]}")
    exit(0)
}
guard let dev = MTLCreateSystemDefaultDevice() else { fail("no Metal device") }
guard let queue = dev.makeCommandQueue() else { fail("cannot create command queue") }

// Buffer size: default min(1 GiB, 25% of the recommended working set).
let ws = Int(dev.recommendedMaxWorkingSetSize)
var bytes = sizeMB > 0 ? sizeMB << 20 : min(1 << 30, ws / 4)
bytes = bytes / (16 << 20) * (16 << 20)
if bytes < (16 << 20) { fail("not enough memory for the test buffer") }

let lib: MTLLibrary
do { lib = try dev.makeLibrary(source: msl, options: nil) } catch { fail("shader compile: \(error)") }
func pipeline(_ name: String) -> MTLComputePipelineState {
    guard let f = lib.makeFunction(name: name), let p = try? dev.makeComputePipelineState(function: f) else { fail("pipeline \(name)") }
    return p
}
let rdP = pipeline("rd"), cpP = pipeline("cp")
guard let A = dev.makeBuffer(length: bytes, options: .storageModePrivate),
      let B = dev.makeBuffer(length: bytes, options: .storageModePrivate),
      let K = dev.makeBuffer(length: 4096, options: .storageModeShared) else { fail("buffer allocation failed") }

// Touch the memory once (fill source) so pages are resident.
if let cb = queue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() {
    blit.fill(buffer: A, range: 0..<bytes, value: 1); blit.fill(buffer: B, range: 0..<bytes, value: 0)
    blit.endEncoding(); cb.commit(); cb.waitUntilCompleted()
}

/// Runs `inner` back-to-back dispatches and returns GPU seconds (gpuEndTime - gpuStartTime).
func run(_ p: MTLComputePipelineState, inner: Int) -> Double {
    var n = UInt32(bytes / 16)
    guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { fail("command buffer") }
    enc.setComputePipelineState(p)
    enc.setBuffer(A, offset: 0, index: 0)
    enc.setBuffer(p === rdP ? K : B, offset: 0, index: 1)
    enc.setBytes(&n, length: 4, index: 2)
    let tg = min(256, p.maxTotalThreadsPerThreadgroup)
    for _ in 0..<inner {
        enc.dispatchThreads(MTLSize(width: 1 << 20, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let s = cb.gpuEndTime - cb.gpuStartTime
    return s > 0 ? s : 1e-9
}

func best(_ p: MTLComputePipelineState) -> Double {  // 2 warmups, best of 5, 4 dispatches per batch
    var b = Double.greatestFiniteMagnitude
    for i in 0..<7 { let s = run(p, inner: 4); if i >= 2 { b = min(b, s) } }
    return b
}
let read = Double(bytes) * 4 / best(rdP) / 1e9
let copy = 2.0 * Double(bytes) * 4 / best(cpP) / 1e9   // STREAM convention: read + write bytes

print("{\"tool\":\(jstr(tool)),\"device_name\":\(jstr(dev.name)),\"unified\":\(dev.hasUnifiedMemory)," +
      "\"vendor_id\":4203,\"device_id\":0,\"driver_version\":\"\"," +
      String(format: "\"vram_read_gbs\":%.3f,\"vram_copy_gbs\":%.3f}", read, copy))
