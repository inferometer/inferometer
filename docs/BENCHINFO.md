# `benchinfo`: a self-describing endpoint for inference engines

Status: **client implemented** (suite 1.8); no engine serves it yet.
Goal: let an inference engine describe its build, model, runtime and cache
behaviour in one versioned JSON document, so Inferometer does not have to guess
from `/v1/models`, `/props`, log tails, filenames, `ggml-*.dll` libraries or
process inspection.

The client keeps every existing probe as a fallback. `benchinfo` is additive: if
an engine serves it, the client trusts it over heuristics; if not, nothing
breaks.

**Effect on a measurement.** A verified document's `runtime.context_size` and
`runtime.slots`/`parallel` override the probe and launch-flag guesses for
`engine.n_ctx`/`engine.slots`; `capabilities.max_concurrency` bounds the P4
sweep; and `cache.cache_control`/`cache_buster`/`disable_flags` drive the §5
cache policy, including whether the nonce fallback is used. This changes how an
existing test is run, not the test, prompt, item id or formula (see
BENCHMARK_SPEC §2.2, §5, §6.4). The raw document is kept as evidence.

---

## 1. Discovery

Two equivalent locations, both unauthenticated on a loopback endpoint unless the
engine already requires a key:

```
GET /.well-known/benchinfo
GET /benchinfo
```

The well-known response is a tiny pointer so engines can keep the document
elsewhere:

```json
{
  "schema": "inferometer.benchinfo.discovery",
  "version": "1.0",
  "url": "/benchinfo"
}
```

`/benchinfo` returns `application/json` with `Cache-Control: no-store`.
The client sends `Accept: application/json` and must not require the well-known
location.

## 2. Versioning

- `schema`: always `inferometer.benchinfo`.
- `version`: semver string, current **1.0.0**.
- Minor versions add optional fields only; clients ignore unknown fields.
- Major versions may rename/remove fields; the client supports the majors it
  knows and falls back to probes otherwise.
- Engines may expose `supported_versions: ["1.0"]`; clients pick the highest
  common major.
- Optional request negotiation: `GET /benchinfo?version=1` returns 406 if the
  major is unsupported. Plain `GET /benchinfo` must always work.

The JSON Schema lives at `schema/benchinfo.schema.json` in this repo and is
versioned with the document.

## 3. Document shape

```json
{
  "schema": "inferometer.benchinfo",
  "version": "1.0.0",
  "generated_at": "2026-12-01T00:00:00Z",
  "engine": { ... },
  "model": { ... },
  "runtime": { ... },
  "capabilities": { ... },
  "cache": { ... },
  "api": { ... },
  "limits": { ... },
  "provenance": { ... }
}
```

All objects are optional; absent means unknown, never a guessed default.
Unknown enum values are allowed and treated as opaque strings.

### `engine`

```json
{
  "name": "strata",
  "version": "0.1.70",
  "commit": "…",
  "tag": "v0.1.70",
  "source_url": "https://github.com/Niko1221/Strata",
  "build": "linux-x86_64-hip-rx9070",
  "backend": "rocm",
  "backend_version": "7.2.4",
  "wrapper_chain": [{ "name": "strata", "version": "0.1.70" }],
  "spec_decoding": true,
  "spec_method": "mtp",
  "spec_draft_tokens": 2,
  "launch_cmd_redacted": "strata --serve --native <model> --max-context 16384"
}
```

Rules: `launch_cmd_redacted` must not contain absolute paths, hostnames,
usernames, API keys or URLs with credentials. `backend` is one of
`cuda|rocm|vulkan|metal|sycl|cpu|opencl|musa|cann|other`.

### `model`

```json
{
  "served_ids": ["Qwen3-8B"],
  "base_model": "qwen3-8b",
  "name": "Qwen3-8B",
  "format": "gguf",
  "quant": "Q4_K_M",
  "quant_class": "~4bit",
  "quantizer": "unsloth",
  "dtype": "bf16",
  "architecture": "qwen3",
  "params_total": 8190735360,
  "params_active": 8190735360,
  "experts_total": 0,
  "experts_active": 0,
  "context_length": 32768,
  "vocab_size": 151936,
  "tokenizer": "qwen2",
  "weight_bytes": 4980000000,
  "file_sha256": "…",
  "hf_repo": "unsloth/Qwen3-8B-GGUF",
  "hf_revision": "…"
}
```

- `format`: `gguf|safetensors|exl2|exl3|mlx|awq|gptq|other`.
- `quant`: the engine's own label; `quant_class` is the coarse bucket used by
  the UI (`fp16/bf16`, `fp8`, `int8/q8`, `~6bit`, `~5bit`, `~4bit`, `~3bit`,
  `≤2bit`).
- `dtype`: the actual numeric type (`bf16`, `fp16`, `fp8_e4m3`, `int8`, …).
  This is the field that fixes the “Safetensors unknown precision” problem.
- `file_sha256` is optional but recommended; it lets the server match a file
  pack without scanning a host path.
- Paths are never included. Use basenames only if needed.

### `runtime`

```json
{
  "context_size": 16384,
  "slots": 1,
  "parallel": 1,
  "batch_size": 8192,
  "ubatch_size": 8192,
  "gpu_layers": 99,
  "offload": "none|partial|full|expert",
  "kv_cache_type": "q8_0",
  "kv_cache_dtype": "int8",
  "flash_attention": true,
  "expert_cache_mb": 4096,
  "resident_mb": 0,
  "devices": [
    { "vendor": "amd", "name": "Radeon RX 9070 XT", "vram_mb": 16304 }
  ],
  "driver_version": "…",
  "runtime_version": "…"
}
```

Hardware identity for ranking stays with the client's `inferometer detect`
output. `devices` here is informational and must not be used as a substitute.

### `capabilities`

```json
{
  "openai": true,
  "chat": true,
  "completions": true,
  "streaming": true,
  "tokenize": true,
  "logprobs": { "prompt": true, "completion": true, "top_k": 5 },
  "native_timings": true,
  "json_schema": true,
  "tools": false,
  "embeddings": false,
  "reasoning": false,
  "max_concurrency": 1
}
```

`logprobs.top_k` is the number of alternatives returned, not the request limit.
`native_timings` means the engine reports its own prefill/decode timings, not
that the client should trust them over wall-clock measurements.

### `cache`

This is the field that prevents most `cache_hit` exclusions.

```json
{
  "prompt_cache": true,
  "conversation_cache": true,
  "prefix_cache": "server",
  "cache_control": "launch|request|none",
  "cache_buster": "nonce|salt|flag|none",
  "disable_flags": ["--prompt-cache", "0", "--conversation-cache-slots", "0"],
  "notes": "conversation cache must be disabled for per-request timings"
}
```

- `cache_control`: how a client can force a miss.
  - `request`: a per-request switch (llama.cpp `cache_prompt=false`).
  - `launch`: only a launch flag (Strata).
  - `none`: no control; the client marks timings accordingly.
- `cache_buster`: the method the client should use when `cache_control=launch`
  but a request still reuses the prefix (`nonce` prepends a unique token).
- `disable_flags`: the exact flags a runner should pass. This lets the client
  validate the launch command instead of warning after the run.

### `api`

```json
{
  "health": "/health",
  "models": "/v1/models",
  "chat": "/v1/chat/completions",
  "completions": "/v1/completions",
  "tokenize": "/tokenize",
  "props": "/props",
  "metrics": "/metrics",
  "benchinfo": "/benchinfo"
}
```

Empty/absent means “not exposed”.

### `limits`

```json
{
  "max_context": 32768,
  "max_input_tokens": 28672,
  "max_output_tokens": 4096,
  "max_batch_tokens": 16384,
  "max_concurrency": 1,
  "max_request_bytes": 1048576
}
```

### `provenance`

```json
{
  "builder": "official|community|unknown",
  "binary_sha256": "…",
  "compiler": "clang 20",
  "cuda_version": "13.0",
  "rocm_version": "7.2.4",
  "vulkan_version": "1.4.321",
  "build_flags": ["-DGGML_HIP=ON"]
}
```

`binary_sha256` lets the server match the official-build registry without the
client self-hashing the executable. It is optional and must be the hash of the
serving binary, not the model.

## 4. What Inferometer would use it for

| Run field | Source in `benchinfo` |
|---|---|
| `engine.name` / `version` / `commit` | `engine.*` |
| `engine.backend` | `engine.backend` |
| `engine.spec_decoding` | `engine.spec_decoding` |
| `model.base_model` / `quant` / `format` | `model.*` |
| `model.quant_class` | `model.quant_class` |
| `model.dtype` | `model.dtype` (fixes safetensors lanes) |
| `model.evidence.gguf` arch/context/params | `model.architecture/context_length/params_*` |
| `engine.n_ctx`, `slots` | `runtime.context_size` (what one request can use, not the total over slots), `runtime.slots` |
| `flags` / `flags_extra` | `runtime.*`, `engine.launch_cmd_redacted` |
| cache warnings | `cache.*` |
| concurrency sweep limits | `limits.max_concurrency`, `runtime.slots` |
| capability checks | `capabilities.*` |
| official-build label | `provenance.binary_sha256` |

The client writes the same `run.json` shape; `benchinfo` only replaces heuristics
and file scans.

## 5. Client behaviour

1. Probe `/.well-known/benchinfo`, then `/benchinfo`, with a short timeout.
2. If a supported major is returned and the document validates, use it.
3. Fill only fields the user did not override with `--quant`, `--base-model`,
   `--engine-backend`, etc.
4. Never trust `benchinfo` for hardware identity, wall-clock timings or model
   output; it is metadata only.
5. If anything is missing/invalid, fall back to the existing probes and the
   interactive confirmation prompt. Do not hard-fail the run.
6. Record `benchinfo_version` and any `benchinfo_warnings` in the run document
   so the server knows which metadata was self-reported.

## 6. Server behaviour

- Accept the `benchinfo` block as *evidence*, not authentication. It can improve
  labels but cannot raise trust tier or bypass plausibility.
- Reject `binary_sha256` claims that do not match a registered official build;
  treat the claim as community otherwise.
- Never publish absolute paths, hostnames or launch flags containing secrets.
  The client redacts before upload; the server validates again.
- Version the stored block so future schema changes remain queryable.

## 7. Migration / adoption

- **Phase 1**: spec + JSON schema + client support (this proposal).
- **Phase 2**: reference implementations in llama.cpp, Ollama, vLLM, SGLang,
  Strata/PolyStrata, RustingStrata and KoboldCpp. Engines can serve `/benchinfo`
  from a static JSON generated at build/startup.
- **Phase 3**: make `benchinfo` the primary source and keep probes as fallback.
- **Phase 4**: deprecate file scanning and `ggml-*.dll` inspection for answers
  the endpoint provides.

## 8. Non-goals

- Not a benchmark API. It must not report speed or accuracy results.
- Not an auth or identity system. Signatures and official builds stay separate.
- Not a replacement for `inferometer detect`; hardware still comes from the
  client host.
- Not a place for prompts, outputs, weights or paths.

## 9. Example: minimal document

```json
{
  "schema": "inferometer.benchinfo",
  "version": "1.0.0",
  "engine": {
    "name": "llama.cpp",
    "version": "b12833",
    "backend": "cuda",
    "spec_decoding": false
  },
  "model": {
    "served_ids": ["Qwen3-8B-Q4_K_M.gguf"],
    "format": "gguf",
    "quant": "Q4_K_M",
    "quant_class": "~4bit",
    "architecture": "qwen3",
    "context_length": 32768
  },
  "runtime": { "context_size": 8192, "slots": 4 },
  "cache": {
    "prompt_cache": true,
    "cache_control": "request",
    "cache_buster": "none"
  },
  "capabilities": { "openai": true, "tokenize": true, "native_timings": true }
}
```
