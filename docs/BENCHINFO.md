# `benchinfo`: a self-describing endpoint for inference engines

Status: **client implemented** (1.0 in suite 1.8, 1.1 fields added December 2026). First engine: Tegel.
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
- `version`: semver string, current **1.1.0**. 1.1 adds `model.file_bytes`, `file_name`, `source` and `parts`,
  `runtime.settings`, `runtime.devices[].used` and `capabilities.logprobs.semantics`, and says what `weight_bytes` counts.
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
  "version": "1.1.0",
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

All objects are optional; absent means unknown, never a guessed default. So
send `false` and `0` when you know them: `"spec_decoding": false` says drafting
is off, every kind of it, also drafts from repeated text; a missing field says
nobody knows.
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
  "file_bytes": 4990000000,
  "file_name": "Qwen3-8B-Q4_K_M.gguf",
  "file_sha256": "…",
  "hf_repo": "unsloth/Qwen3-8B-GGUF",
  "hf_revision": "…"
}
```

A mixture-of-experts model converted to the engine's own format adds where it
came from, and what it is made of:

```json
{
  "format": "other",
  "quant": "UD-IQ4_XS",
  "quantizer": "unsloth",
  "weight_bytes": 23000000000,
  "file_bytes": 43800000000,
  "file_name": "qwen4-35b-a3b-ud-iq4_xs.pack",
  "source": {
    "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
    "file_name": "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "weight_bytes": 20520000000
  },
  "parts": {
    "experts": { "bytes": 17400000000, "quant": "IQ4_XS",
                 "vram_bytes": 4000000000, "ram_bytes": 13400000000, "disk_bytes": 0 },
    "trunk":   { "bytes": 5600000000, "vram_bytes": 5600000000, "ram_bytes": 0, "disk_bytes": 0 },
    "engram":  { "bytes": 11520000000, "vram_bytes": 0, "ram_bytes": 11520000000, "disk_bytes": 0 },
    "draft":   { "bytes": 400000000, "vram_bytes": 400000000 },
    "vision":  { "bytes": 900000000 }
  }
}
```

(The numbers above show the shape; they are not a measurement.)

- `weight_bytes`: the main model's weights only: experts plus trunk. It leaves
  out the engram table, draft head, vision part, tokenizer, padding and second
  copies kept in another layout. If you only know the size on disk, send
  `file_bytes` and leave `weight_bytes` out.
- `file_bytes`: everything on disk that belongs to this model, all files together.
- `source`: the file the pack was converted from. Its name and size are what let
  the same quant be compared across engines, so copy them during conversion.
  Leave it out when the engine loads the original file directly.
- `parts`: `experts` are the routed experts, `trunk` is the rest of the main
  model, `engram` is the n-gram (per-layer embedding) table, `draft` is the
  drafting head or model, `vision` is the image or audio part. Leave out parts
  the model doesn't have, and parts you can't size.
- `vram_bytes`, `ram_bytes`, `disk_bytes` say where a part is once the model has
  loaded. `disk_bytes` is what is read from disk while running, not the file's
  copy. A part kept in two places counts in both. `0` means none there.
- `params_total` and `params_active`: only when the engine knows the original
  model's count. Don't derive them from a converted file.

- `format`: `gguf|safetensors|exl2|exl3|mlx|awq|gptq|other`.
- `quant`: the engine's own label; `quant_class` is the coarse bucket used by
  the UI (`fp16/bf16`, `fp8`, `int8/q8`, `~6bit`, `~5bit`, `~4bit`, `~3bit`,
  `≤2bit`).
- `dtype`: the actual numeric type (`bf16`, `fp16`, `fp8_e4m3`, `int8`, …).
  This is the field that fixes the “Safetensors unknown precision” problem.
- `file_sha256` is optional but recommended; it lets the server match a file
  pack without scanning a host path.
- Paths are never included. `file_name` is a basename.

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
    { "vendor": "amd", "name": "Radeon RX 9070 XT", "vram_mb": 16304, "used": true }
  ],
  "driver_version": "…",
  "runtime_version": "…",
  "settings": { "kv": "int8", "chunk": 4096, "vram-reserve-mib": 700, "spec": 2 }
}
```

- `devices[].used`: whether any of the model runs on that device. List every
  device the engine can see and set it on each one. Without it, a run on a
  two-card machine can't be told apart from a run on one of the cards.
- `settings`: the values in effect after defaults and automatic tuning, by the
  engine's own flag names. This is how two runs with different speeds can be
  explained when the launch command says "auto". Include anything that changes
  speed or output: cache types, chunk and batch sizes, VRAM reserve, expert
  placement, threads, drafting. Switches, numbers and short words only; the
  client drops names and values that could hold a path, address or key.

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
  "logprobs": { "prompt": true, "completion": true, "top_k": 5, "semantics": "raw" },
  "native_timings": true,
  "json_schema": true,
  "tools": false,
  "embeddings": false,
  "reasoning": false,
  "max_concurrency": 1
}
```

`logprobs.top_k` is the number of alternatives returned, not the request limit.
`logprobs.semantics` is `raw` (the model's own distribution) or `post_sampling`
(after temperature and filters). Accuracy against a reference can only be
measured with `raw`.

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
| `engine.gpus_used` | `runtime.devices[].used`, matched by name |
| `engine.gpu_layers_frac` | VRAM share of `model.parts.experts` and `trunk` |
| `engine.logprob_semantics` | `capabilities.logprobs.semantics` |
| `model.quant_detail` | `model.parts` |
| model size | a size read from the file by the client, else `model.weight_bytes` |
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
