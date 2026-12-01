#!/usr/bin/env python3
# Inferometer seed-run manifest. GitHub-release engines (llama.cpp, KoboldCpp, Ollama, llamafile, RustingStrata) carry a
# pinned fallback (release tag + per-asset sha256) and a version channel: `latest` resolves the newest stable release at
# install time using `pattern` (a template with {tag}/{version}/{os}/{arch} and * wildcards), `pinned` uses the exact
# assets below. The safetensors/EXL engines (vLLM, SGLang, TGI, TabbyAPI) are pinned by container manifest digest
# (kind=docker, channel=pinned). The vLLM+GGUF image is opt-in: set VLLM_GGUF_IMAGE and VLLM_GGUF_DIGEST to the
# pushed image built by ../inferometer-backend/deploy/vllm-gguf/build.sh to add vllm-gguf-cuda-docker.
# Strata/PolyStrata are not here: their server is the repo's Python wrapper
# (serve/server.py --engine strata --config <model>.json), which the manifest cannot install or launch -- use
# `inferometer run --endpoint http://127.0.0.1:PORT` with the wrapper started by hand with
# `--conversation-cache-slots 0 --prompt-cache 0` in the engine args (BENCHMARK_SPEC §5).
#
# Usage: python3 data/engines/gen-manifest.py [out.json]   (default /tmp/opencode/manifest.json)
# The launch/ready/probe details mirror the api profiles in this directory; sign and verify with
#   cd client && go run ./cmd/signmanifest sign -key <private key> out.json
#   cd client && go run ./cmd/signmanifest verify -pub <public key> out.json
import json
import os
import pathlib
import re
import sys

GH = "https://github.com/{repo}/releases/download/{pin}/{name}"
def asset(repo, pin, plat, name, sha, pattern=None, **kw):
    a = dict(platform=plat, name=name, url=GH.format(repo=repo, pin=pin, name=name), sha256=sha, **kw)
    if pattern:
        a["pattern"] = pattern
    return a
LC, LCP = "ggml-org/llama.cpp", "b12833"
KC, KCP = "LostRuins/koboldcpp", "v1.125.1"
ready = {"http_get": "/health", "expect_status": 200, "timeout_s": 300}
kready = {"http_get": "/v1/models", "expect_status": 200, "timeout_s": 300}
lflags = {"-fa": "flash_attn=on", "-ngl": "n_gpu_layers"}
llama = "{bin}/llama-server%s -m {model} -fit on -fa on -c {ctx} --port {port}"
kobold = "{bin}/%s --model {model} --port {port} --contextsize {ctx} --gpulayers 999 --flashattention --jinja --%s --skiplauncher --quiet"
E = []
def eng(id, engine, backend, plat, req, repo, pin, assets, launch, rd, fm, channel="latest"):
    E.append(dict(id=id, engine=engine, backend=backend, platforms=[plat], requires=req,
                  install=dict(kind="github_release", repo=repo, pin=pin, channel=channel, assets=assets),
                  launch=launch, ready=rd, formats=["gguf"], flag_map=fm))
eng("llamacpp-vulkan-linux", "llama.cpp", "vulkan", "linux-amd64", {"gpu_vendor": "amd"}, LC, LCP,
    [asset(LC, LCP, "linux-amd64", "llama-b12833-bin-ubuntu-vulkan-x64.tar.gz", "d2792e7cd7c3f2df02194e45479709bb893b91da56fed5de678a81e2cc1b3aba",
           pattern="llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz")], llama % "", ready, lflags)
eng("llamacpp-cuda-linux", "llama.cpp", "cuda", "linux-amd64", {"gpu_vendor": "nvidia"}, LC, LCP,
    [asset(LC, LCP, "linux-amd64", "llama-b12833-bin-ubuntu-cuda-12.8-x64.tar.gz", "eed26d2299605793ecefd676a68aa5929a1e1355ee5a34c75d5493fc76bce8bd",
           pattern="llama-{tag}-bin-ubuntu-cuda-*-x64.tar.gz"),
     asset(LC, LCP, "linux-amd64", "cudart-llama-b12833-bin-ubuntu-cuda-12.8-x64.tar.gz", "d91a052def2da8eb69615ad20c5705384dab47b0c0c0546d6b37d38204e4a986",
           pattern="cudart-llama-{tag}-bin-ubuntu-cuda-*-x64.tar.gz")],
    llama % "", ready, lflags)
# Linux ROCm: the official b12833 release asset is a fat binary with code objects for gfx1100 (7900 XT/XTX/GRE),
# gfx1101 (7800 XT / PRO W7700/V710), gfx1200 (9060 XT) and gfx1201 (9070/9070 XT/R9700). It is named rocm-10.0
# but links the ROCm 7.x sonames (libamdhip64.so.7, librocblas.so.5, libhipblas.so.3); verified against ROCm 7.2.4.
# --device ROCm0 makes llama.cpp fail loudly when HIP cannot see the GPU instead of silently running on the CPU.
eng("llamacpp-rocm-linux", "llama.cpp", "rocm", "linux-amd64", {"gpu_vendor": "amd"}, LC, LCP,
    [asset(LC, LCP, "linux-amd64", "llama-b12833-bin-ubuntu-rocm-10.0-x64.tar.gz", "b04d815bc4f3a4b5a3f2a8cd41ceb4edb157c9a4d903e179fa6bb5b94a5219e1",
           pattern="llama-{tag}-bin-ubuntu-rocm-*-x64.tar.gz")],
    llama % "" + " --device ROCm0", ready, lflags)
eng("llamacpp-vulkan-win", "llama.cpp", "vulkan", "windows-amd64", {"gpu_vendor": "amd"}, LC, LCP,
    [asset(LC, LCP, "windows-amd64", "llama-b12833-bin-win-vulkan-x64.zip", "0f609a4763c34b3ac23058e9878f26c1f21bcd6ca60ed2af3c7ee89c4948050b",
           pattern="llama-{tag}-bin-win-vulkan-x64.zip")], llama % ".exe", ready, lflags)
eng("llamacpp-rocm-win", "llama.cpp", "rocm", "windows-amd64", {"gpu_vendor": "amd"}, LC, LCP,
    [asset(LC, LCP, "windows-amd64", "llama-b12833-bin-win-rocm-10.0-x64.zip", "7e825b4ae6fe3064bfe6df44b99cae06787cea735eb7aa21591b6d96cd9398d4",
           pattern="llama-{tag}-bin-win-rocm-*-x64.zip")], llama % ".exe", ready, lflags)
# CPU reference build for kind=file reference packs (client: refpack.ReferenceEngineID). The file-pack path
# appends "-ngl 0 --threads N --parallel 1 --seed 1234 --temp 0 -ctk f32 -ctv f32 -fa off --no-warmup" to this
# launch. It must stay pinned: every pack records reference_engine_version, and a moving `latest` would silently
# change the reference logits that all engines are scored against.
eng("llamacpp-cpu-reference", "llama.cpp", "cpu", "linux-amd64", {}, LC, LCP,
    [asset(LC, LCP, "linux-amd64", "llama-b12833-bin-ubuntu-x64.tar.gz", "92627825b3d5bf50f47d140019bf71b3ba2bcfe67b6ff1b541fb9c49c31588cd",
           pattern="llama-{tag}-bin-ubuntu-x64.tar.gz")],
    llama % "", ready, lflags, channel="pinned")

# PrismML llama.cpp fork (prism-b12232-f702476): the only runtime that loads the ternary PTQ1_0 files
# (ggml type 143 + prism.hadamard). Same server surface as llama.cpp; the fork recommends --min-p 0, and
# --jinja makes chat_template_kwargs.enable_thinking=false effective (otherwise it reasons into the answer).
PR, PRP = "PrismML-Eng/llama.cpp", "prism-b12232-f702476"
prism = "{bin}/llama-server%s -m {model} -fit on -fa on -c {ctx} --port {port} --min-p 0 --jinja"
eng("llamacpp-prism-vulkan-win", "llamacpp-prism", "vulkan", "windows-amd64", {"gpu_vendor": "amd"}, PR, PRP,
    [asset(PR, PRP, "windows-amd64", "llama-prism-b12232-f702476-bin-win-vulkan-x64.zip",
           "9c9799c56a5290079fe0b40be79278eb54ba2c07392a33e1f67dd3df6f3ffcfc")],
    prism % ".exe", kready, {}, channel="pinned")
eng("llamacpp-prism-hip-win", "llamacpp-prism", "hip", "windows-amd64", {"gpu_vendor": "amd"}, PR, PRP,
    [asset(PR, PRP, "windows-amd64", "llama-prism-b12232-f702476-bin-win-hip-radeon-x64.zip",
           "c897c13c16884129a4d89583adf8ef609d45fdc32b023b0392623ae3f5df1ddf")],
    prism % ".exe", kready, {}, channel="pinned")
# CUDA 12.4, not 12.8: the runner image's CUDA runtime is 12.4 (llamacpp-cuda-linux b12833), so the
# 12.8 build dies at load with "libcudart.so.12: cannot open shared object file". PrismML publishes no
# Linux cudart archive, so this asset must be launched with the image's llama.cpp CUDA directory on
# LD_LIBRARY_PATH (the Prism Salad groups add it before run.sh).
PRISM_CUDA = "12.4"  # must match deploy/runner's CUDA runtime; asserted by scripts/tests/test_gen_manifest.py
eng("llamacpp-prism-cuda-linux", "llamacpp-prism", "cuda", "linux-amd64", {"gpu_vendor": "nvidia"}, PR, PRP,
    [asset(PR, PRP, "linux-amd64", f"llama-prism-b12232-f702476-bin-linux-cuda-{PRISM_CUDA}-x64.tar.gz",
           "b5750a2e4eb7369093d5ec7a1e82bf3e3772fefd5e398a46e8f245d4fb3490ed")],
    prism % "", kready, {}, channel="pinned")
# The Vulkan build needs no CUDA runtime and is another working Linux path (verified on the RTX 2070:
# 27B PTQ1_0 loads, --jinja puts the answer in content).
eng("llamacpp-prism-vulkan-linux", "llamacpp-prism", "vulkan", "linux-amd64", {"gpu_vendor": "amd"}, PR, PRP,
    [asset(PR, PRP, "linux-amd64", "llama-prism-b12232-f702476-bin-ubuntu-vulkan-x64.tar.gz",
           "c65f0134336b8c60cf18998cfd5ac0dd863340e756bcf9ed255c3e463d64f263")],
    prism % "", kready, {}, channel="pinned")
eng("koboldcpp-cuda-linux", "koboldcpp", "cuda", "linux-amd64", {"gpu_vendor": "nvidia"}, KC, KCP,
    [asset(KC, KCP, "linux-amd64", "koboldcpp-linux-x64", "9b553b0ddab4af10ca39b20ed125f7673a8bbf048323e4b7c1cbd2f27ad3ac9e",
           pattern="koboldcpp-linux-x64")],
    kobold % ("koboldcpp-linux-x64", "usecuda"), kready, {"--flashattention": "flash_attn=on", "--gpulayers": "n_gpu_layers"})
eng("koboldcpp-vulkan-win", "koboldcpp", "vulkan", "windows-amd64", {"gpu_vendor": "amd"}, KC, KCP,
    [asset(KC, KCP, "windows-amd64", "koboldcpp-nocuda.exe", "eb2bf8f8ef81745592c8a3d6032676871ffe708e17c6cd3e6698484b8605c5f4",
           pattern="koboldcpp-nocuda.exe")],
    kobold % ("koboldcpp-nocuda.exe", "usevulkan"), kready, {"--flashattention": "flash_attn=on", "--gpulayers": "n_gpu_layers"})

# Ollama v0.40.19: isolated store, GGUF imported after `serve` by the ollama_import setup step
OL, OLP = "ollama/ollama", "v0.40.19"
olenv = {"OLLAMA_HOST": "127.0.0.1:{port}", "OLLAMA_MODELS": "{store}", "OLLAMA_CONTEXT_LENGTH": "{ctx}", "OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_FLASH_ATTENTION": "1"}
olready = {"http_get": "/api/version", "expect_status": 200, "timeout_s": 120}
for pid, plat, launch, assets in [
    ("ollama-linux", "linux-amd64", "{bin}/bin/ollama serve",
     [asset(OL, OLP, "linux-amd64", "ollama-linux-amd64.tar.zst", "8eb99f9dd91c82f4c51a2c891415bfbdf07bd43f627d82514c47dfd613d2070f",
            pattern="ollama-linux-amd64.tar.zst")]),
    ("ollama-win", "windows-amd64", "{bin}/ollama.exe serve",
     [asset(OL, OLP, "windows-amd64", "ollama-windows-amd64.zip", "0114b9f103d783b96f14390cf7f11d0fa360040b3ee9941f370fdee503cca308",
            pattern="ollama-windows-amd64.zip"),
      asset(OL, OLP, "windows-amd64", "ollama-windows-amd64-rocm.zip", "135c1538d578c7abb5042e7392f1ce98fbed77cdfaf74a8e586d25bd05806349",
            pattern="ollama-windows-amd64-rocm.zip")])]:
    E.append(dict(id=pid, engine="ollama", platforms=[plat], requires={},
                  install=dict(kind="github_release", repo=OL, pin=OLP, channel="latest", assets=assets),
                  launch=launch, env=olenv, setup={"kind": "ollama_import"}, ready=olready, formats=["gguf"], flag_map={}))
# llamafile 0.10.6 (one cross-platform binary); --gpu nvidia makes it fail loudly instead of silently running on the CPU
LF, LFP = "mozilla-ai/llamafile", "0.10.6"
eng("llamafile-cuda-linux", "llamafile", "cuda", "linux-amd64", {"gpu_vendor": "nvidia"}, LF, LFP,
    [asset(LF, LFP, "linux-amd64", "llamafile-0.10.6", "d579f61dcd3a306f518e6d90e599d77793ed5f09543023d09c96ad35fcfa63f0",
           pattern="llamafile-{version}")],
    "{bin}/llamafile-{version} --server --gpu nvidia -m {model} --host 127.0.0.1 --port {port} -c {ctx} -ngl 999", ready, lflags)

# RustingStrata v1.4.2 (pure Rust; --gpu picks CUDA when it loads, else Vulkan).
# --cache-ram 0 disables the resident conversation-state cache: perf requests must not reuse the chat-template
# prefix (BENCHMARK_SPEC §5). `serve --help` names it "conversation states that a request with another history
# replaced ... 0 keeps none"; --prompt-cache is an unrelated persistent disk file.
RS, RSP = "RustingStudio/RustingStrata", "v1.4.2"
rsready = {"http_get": "/v1/models", "expect_status": 200, "timeout_s": 600}
rsflags = {"--cache-ram": "cache_ram"}
eng("rustingstrata-linux", "rustingstrata", "auto", "linux-amd64", {}, RS, RSP,
    [asset(RS, RSP, "linux-amd64", "rustingstrata-linux-x86_64", "f729849296448a6b989e1727bad13191e91f4ff718be7d097afc5b6acfbb95a8",
           pattern="rustingstrata-linux-x86_64")],
    "{bin}/rustingstrata-linux-x86_64 serve --model {model} --gpu --ctx {ctx} --addr 127.0.0.1:{port} --cache-ram 0", rsready, rsflags)
eng("rustingstrata-win", "rustingstrata", "auto", "windows-amd64", {}, RS, RSP,
    [asset(RS, RSP, "windows-amd64", "rustingstrata-windows-x86_64.exe", "efd2a7e4bbe43c44c45b0cc91d3c21d6a9c3c4fa0492dfd0afd860eba429b3b8",
           pattern="rustingstrata-windows-x86_64.exe")],
    "{bin}/rustingstrata-windows-x86_64.exe serve --model {model} --gpu --ctx {ctx} --addr 127.0.0.1:{port} --cache-ram 0", rsready, rsflags)
# --- safetensors/EXL engines that ship as pinned upstream container images -------------------------------
# Install kind=docker. The client runs
#   docker run --rm --init --name inferometer-<id>-<port> -p 127.0.0.1:<port>:<port> \
#              -v <host model dir>:<model_mount>:ro --gpus all [-e K=V ...] <docker_args> <image>@<digest> <launch...>
# so the launch template is the *command inside the container*: it must bind 0.0.0.0:<port> (a 127.0.0.1 bind is
# unreachable through the port mapping) and read the model from {model} (the mounted path, /models by default).
# Every image is pinned by its immutable manifest-list digest; `pin` only documents the tag/revision it came from.
# Min driver is the highest `driver>=N` floor the image's NVIDIA_REQUIRE_CUDA label accepts (CUDA minor-version
# compatibility), so a client on an older driver skips the engine instead of failing inside the container.
DREADY = lambda path, t=900: {"http_get": path, "expect_status": 200, "timeout_s": t}
def dgpu(id, engine, backend, image, pin, digest, launch, rd, fm, driver, flag_map=None, **install):
    E.append(dict(id=id, engine=engine, backend=backend, platforms=["linux-amd64"],
                  requires={"gpu_vendor": "nvidia", "min_driver": driver},
                  install=dict(kind="docker", image=image, pin=pin, image_digest=digest, channel="pinned", **install),
                  launch=launch, ready=rd, formats=fm, flag_map=flag_map or {}))

# vLLM v0.34.0 (CUDA 13.0 image). ENTRYPOINT is ["vllm", "serve"], so the launch is `vllm serve` flags only.
# Ready probe: /health (200 once the engine has loaded; /version answers earlier, before weights are up).
dgpu("vllm-cuda-docker", "vllm", "cuda", "vllm/vllm-openai", "v0.34.0",
     "sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1",
     "--model {model} --host 0.0.0.0 --port {port} --max-model-len {ctx}",
     DREADY("/health"), ["safetensors"], "575",
     {"--model": "model_file", "--max-model-len": "ctx_size", "--tensor-parallel-size": "tensor_parallel",
      "--quantization": "quantization", "--kv-cache-dtype": "kv_cache_dtype", "--max-num-seqs": "max_num_seqs",
      "--gpu-memory-utilization": "gpu_memory_utilization", "--dtype": "dtype"})

# vLLM + GGUF (native): deploy/vllm-gguf/Dockerfile derives from the SAME pinned v0.34.0 image and
# installs the official out-of-tree vllm-gguf-plugin (pinned 0.0.5 wheel), so `compare` can serve a
# local GGUF file with `vllm serve --model <file>.gguf` (no Ollama import, no safetensors dir).
# vLLM calls GGUF support experimental; its tested model coverage is narrower than llama.cpp's.
# The entry is opt-in: it is emitted only once that image is really built and pushed, with both the
# image reference and its immutable manifest digest supplied by the maintainer. A half-set pair or a
# non-digest placeholder is a hard error, so the generator never publishes an unpinned image.
VLLM_GGUF_IMAGE = os.environ.get("VLLM_GGUF_IMAGE", "").strip()
VLLM_GGUF_DIGEST = os.environ.get("VLLM_GGUF_DIGEST", "").strip()
if bool(VLLM_GGUF_IMAGE) != bool(VLLM_GGUF_DIGEST):
    raise SystemExit("VLLM_GGUF_IMAGE and VLLM_GGUF_DIGEST must be set together")
if VLLM_GGUF_IMAGE:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", VLLM_GGUF_DIGEST):
        raise SystemExit(f"VLLM_GGUF_DIGEST must be sha256:<64 hex>, got {VLLM_GGUF_DIGEST!r}")
    dgpu("vllm-gguf-cuda-docker", "vllm", "cuda", VLLM_GGUF_IMAGE, "vllm-v0.34.0-plugin-v0.0.5",
         VLLM_GGUF_DIGEST,
         "--model {model} --host 0.0.0.0 --port {port} --max-model-len {ctx}",
         DREADY("/health"), ["gguf"], "575",
         {"--model": "model_file", "--max-model-len": "ctx_size", "--tensor-parallel-size": "tensor_parallel",
          "--quantization": "quantization", "--kv-cache-dtype": "kv_cache_dtype", "--max-num-seqs": "max_num_seqs",
          "--gpu-memory-utilization": "gpu_memory_utilization", "--dtype": "dtype"})

# SGLang v0.5.23 (CUDA 13.0 image). The image entrypoint is NVIDIA's /opt/nvidia/nvidia_entrypoint.sh (exec "$@"),
# so the full server command is the launch. Ready probe: /get_server_info, the profile's detect endpoint.
dgpu("sglang-cuda-docker", "sglang", "cuda", "lmsysorg/sglang", "v0.5.23",
     "sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f",
     "python3 -m sglang.launch_server --model-path {model} --host 0.0.0.0 --port {port} --context-length {ctx}",
     DREADY("/get_server_info"), ["safetensors"], "575",
     {"--model-path": "model_file", "--context-length": "ctx_size", "--tp-size": "tensor_parallel",
      "--quantization": "quantization", "--kv-cache-dtype": "kv_cache_dtype", "--max-running-requests": "max_num_seqs",
      "--mem-fraction-static": "mem_fraction_static", "--dtype": "dtype"})

# TGI 3.3.7 (CUDA 12.4 image). /tgi-entrypoint.sh execs `text-generation-launcher $@`, so the launch is launcher
# flags. --max-total-tokens is TGI's KV budget; the profile maps ctx_size onto it. Ready probe: /health (503 while
# the model loads).
dgpu("tgi-cuda-docker", "tgi", "cuda", "ghcr.io/huggingface/text-generation-inference", "3.3.7",
     "sha256:c01c6b7c308798b66db1f37175c2e937325d2f19b212a5f220dbafb230821f11",
     "--model-id {model} --hostname 0.0.0.0 --port {port} --max-total-tokens {ctx}",
     DREADY("/health"), ["safetensors"], "535",
     {"--model-id": "model_file", "--max-total-tokens": "ctx_size", "--quantization": "quantization",
      "--num-shard": "tensor_parallel", "--max-batch-size": "max_num_seqs", "--dtype": "dtype",
      "--kv-cache-dtype": "kv_cache_dtype"})

# TabbyAPI (ExLlamaV2/V3). Upstream publishes only `latest`/`cu13` tags, so the pin is the image digest plus the
# upstream commit in the image's org.opencontainers.image.revision label (220bcaaa04cd, built 2026-11-28; cu12.8).
# ENTRYPOINT is ["python3"] and CMD ["main.py","--host","0.0.0.0"], so the launch supplies main.py and flags.
# TabbyAPI joins model-dir/model-name; the model dir is mounted at /models/inferometer, so --model-dir /models
# --model-name inferometer resolves to the mounted model and is also the served id.
dgpu("tabbyapi-cuda-docker", "tabbyapi", "cuda", "ghcr.io/theroyallab/tabbyapi", "220bcaaa04cd",
     "sha256:fd2fe34a89eb22939c919e6f463d9391286bc319d22221a9498da84a32f9029b",
     "main.py --host 0.0.0.0 --port {port} --model-dir /models --model-name inferometer --max-seq-len {ctx}",
     DREADY("/v1/model", 600), ["exl2", "exl3"], "565",
     {"--model-name": "model_file", "--max-seq-len": "ctx_size", "--cache-mode": "kv_cache_dtype",
      "--max-batch-size": "max_num_seqs"},
     model_mount="/models/inferometer")

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/manifest.json"
# The manifest suite must match the client that consumes it (the runner image refuses a mismatch),
# so read it from the schema instead of pinning a stale copy here.
schema = pathlib.Path(__file__).resolve().parents[2] / "schema" / "run.go"
suite = re.search(r'SuiteVersion = "([^"]+)"', schema.read_text()).group(1)
json.dump({"version": 1, "min_client_version": "0.0.0", "suite_version": suite, "engines": E}, open(out, "w"), indent=1)
print(len(E), "engines ->", out)
