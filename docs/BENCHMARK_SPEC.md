# Inferometer — Benchmark Specification (suite v1)

This document is the **methodology contract**. If code disagrees with it, the code is wrong, or the spec must be
changed *and* `suite_version` bumped (§12).

Terms used throughout:
- **pp**: prompt processing (prefill) throughput, tokens/s.
- **tg**: token generation (decode) throughput, tokens/s, single stream.
- **depth**: number of tokens already in context when a measurement happens.
- **TTFT**: time to first token. **ITL**: inter-token latency. **E2E**: end-to-end request latency.

---

## 1. Profiles and time budgets

| Profile | Target wall time | Contents |
|---|---|---|
| `quick` | ~5 min | detect, RAM microbench, base perf (`pp2048` headline, `pp512`, `tg128`) and depth sweep at 4k, 1 chat over several turns, oracle greedy only |
| `standard` (default) | **~15 min, hard cap 20, plus the questions (P7) and the depth sweep** | everything below at standard sizes; depth as far as the server's context goes, up to 256k |
| `full` | 30–60 min timed, plus the depth sweep, the questions (P7) and P8 | the same depths, concurrency to 32, long-context retrieval, and P8 qbench accuracy (§8.5, untimed) |

Standard run outline (planned times on mid-range hardware; the budget planner in §10 adapts them):

| Phase | Budget | Section |
|---|---|---|
| P0 Detect + engine probe + token calibration | 0:45 | §2, §5 |
| P1 Microbench (RAM, VRAM, PCIe) | 0:45 | §3 |
| P2 Warmup | 0:15 | §6 |
| P3 Base perf sweep (`pp2048` headline, `pp512`, `tg128`) | 2:30 | §6.3 |
| P3c, P7b Speed by kind of text (only when the engine drafts or seems to) | own time, about 770 generated tokens | §6.7 |
| P5 Engine checks | 2:00 | §6.5 |
| P6 Fidelity (oracle + reference KLD) | 2:00 | §7 |
| P7 Quick questions and long tasks | own time: predicted 8 min at 40 tok/s with 4 slots, 11 min with one. Measured with a 17.6 GB model on 8 GB cards: 16–45 min | §8 |
| P3b Deep-context sweep (`pp@dN`, `tg128@dN`) | own time, on top of the cap | §6.3 |
| P4 Concurrency sweep | 1:30 | §6.4 |
| Upload | 0:15 | |

Telemetry (§4) runs during all phases, and every sample is tagged with its phase. P7 is untimed accuracy work in
every profile that includes it: its wall time is paused out of the planner clock and it is not stopped by the
wall-clock cap (§8.3, §10). The `full` profile additionally appends P8 (the distributable qbench accuracy suite,
§8.5) after the existing standard phases; P8 has the same untimed treatment: it pauses the planner clock and is not
truncated by the phase budget or cap. The 30–60 min full timed target/cap is unchanged; a full run's wall time is
dominated by the untimed P7 and P8 accuracy work.

**Risky sweeps run last (suite 1.6).** Deep context and concurrency are the phases most likely to
OOM a home GPU. The required base perf tests run early; the accuracy phases (P5/P6/P7) run before
the risky sweeps; then P3b runs ascending depths and P4 ascending concurrency levels. A crash in
P3b/P4 therefore leaves the earlier perf and all accuracy data intact in an uploadable
`complete:false` run. The planner reserves P4's nominal budget up front so earlier phases
cannot starve it; P3b runs on its own time (§10).

---

## 2. P0: Detection

### 2.1 Hardware and OS facts (`schema.Hardware`)
| Field | Linux | Windows | macOS |
|---|---|---|---|
| CPU model, cores, threads, base/boost MHz, L3, ISA flags (AVX2, AVX-512, AMX, NEON, SVE) | gopsutil + cpuid + `/proc/cpuinfo` | gopsutil + cpuid | `sysctl machdep.cpu.*`, `hw.*` |
| RAM total, type, speed MT/s, populated DIMMs/channels | `/sys` + `dmidecode -t 17` if readable, else omitted | `Get-CimInstance Win32_PhysicalMemory` | `system_profiler SPMemoryDataType -json` |
| GPU list: vendor, name, **PCI vendor:device id**, VRAM, driver, compute capability / gfx target, PCIe gen+width (current & max), power limit | `nvidia-smi --query-gpu`, `amd-smi static --json` / `rocm-smi --json`, `/sys/class/drm/card*/device/{vendor,device,current_link_speed,current_link_width,mem_info_vram_total}`, `vulkaninfo --summary` fallback | `nvidia-smi`, `Get-CimInstance Win32_VideoController` + DXGI-equivalent via PowerShell, `vulkaninfo` | `system_profiler SPDisplaysDataType -json`, `sysctl hw.memsize` (unified memory), chip name |
| Runtime versions: CUDA, ROCm/HIP, Vulkan, Metal, oneAPI | `nvidia-smi`, `/opt/rocm/.info/version`, `vulkaninfo` | same | `sw_vers` |
| OS name/version, kernel, WSL detection, container detection | `/etc/os-release`, `uname`, `/proc/version` contains `microsoft` | `Get-CimInstance Win32_OperatingSystem` | `sw_vers` |
| Power source / laptop flag | `/sys/class/power_supply` | `Win32_Battery` | `pmset -g batt` |

Rules: every external command gets a 3 s timeout. A failed command leaves the field empty and adds an entry to
`detection_warnings[]`. Values are never invented.

**PCIe link currentness.** `pcie.gen_cur`/`pcie.width_cur` are re-sampled after every phase while the engine is active
and the highest current value observed is kept; `gen_max`/`width_max` stay as detected at P0. NVIDIA cards drop the link
to a lower generation (and some narrow it) in idle power states, so a single P0 sample can record gen 1 x8 on a gen 3
card. Width is never promoted to `width_max` on its own: that is the card's capability, not the slot wiring (a card in a
2.0 x4 slot reports `width_max` 16).

**Other GPU work (suite 1.3).** Before P2 and again before P6, the client counts compute processes on each GPU other than the
engine's own (`nvidia-smi --query-compute-apps`, `amd-smi process`, the Windows GPU-engine counters). It records only the
**count** (`hardware.gpus[].other_compute_processes`), never process names, ids or paths. A non-zero count adds a
`detection_warnings[]` entry ("another application was using the GPU"); the server shows it as a plausibility note, not a failure.

### 2.2 Engine probe
The user gives `--endpoint`. The client asks every adapter's `Detect()`; the highest score wins, and the user can override it.
Probe endpoints (verify each against the current engine version when implementing):

| Engine | Detect / metadata | Native timing source | Tokenize | Notes |
|---|---|---|---|---|
| llama.cpp server (also llamafile, ik_llama.cpp) | `GET /props` (build_info, model_path, n_ctx, total_slots), `GET /health` | `timings` object in responses (prompt_per_second, predicted_per_second) | `POST /tokenize` | `cache_prompt:false` per request; `ignore_eos`; `n_probs` |
| Ollama | `GET /api/version`, `POST /api/show`, `GET /api/ps` (size_vram) | native `/api/generate|chat`: `prompt_eval_count/duration`, `eval_count/duration` (ns) | none, so calibrate (§5) | use native API for timing runs, `/v1` for logprob features if supported by version |
| LM Studio | `GET /api/v0/models` (arch, quantization, max_context_length) | `/api/v0/chat/completions` `stats` | none | `runtime` field reveals underlying llama.cpp/MLX version |
| vLLM | `GET /version`, `GET /v1/models` (max_model_len) | `/metrics` (Prometheus) deltas | `POST /tokenize` | `ignore_eos`, `min_tokens`, `prompt_logprobs` extra params |
| SGLang | `GET /get_server_info`, `GET /get_model_info` | `/metrics` if enabled | via `/v1` extras where available | `ignore_eos` |
| TGI | `GET /info` | response `details` | `POST /tokenize` | |
| KoboldCpp | `GET /api/extra/version`, `/api/v1/model` | `/api/extra/perf` | `/api/extra/tokencount` | |
| TabbyAPI (ExLlamaV2/V3) | `GET /v1/model` | client-side only | `POST /v1/token/encode` | |
| MLX-LM server | `GET /v1/models` | client-side only | none | |
| Generic OpenAI-compatible | `GET /v1/models` | client-side only | none | everything still works via calibration |

Captured: engine name, version string + commit if exposed, **backend** (CUDA/ROCm/Vulkan/Metal/SYCL/CPU, from
`--engine-backend`, the engine API's build_info/runtime, the `ggml-<backend>` library names next to a local serving
executable, the launch command, or the user's own answer. The library names, like everything else about the engine's
process, are read only after a yes to the client's question, with `--inspect-process`, or for an engine that `compare`
started. After a no the client offers the known backends as a choice, recorded as `backend_source: "user"`. With `--yes`
or without a terminal it neither looks nor asks. When nothing identifies the backend, the field stays empty with a
detection warning, the client says before the test that the run will not be ranked, and the run is never ranked as a
separate "unknown backend" engine build), **wrapper chain** (for example
`ollama 0.x → llama.cpp <commit>`), context size, parallel slots, and model metadata.

**Engine self-report (`benchinfo`, suite 1.8).** An engine may serve `GET /.well-known/benchinfo` or
`GET /benchinfo` (docs/BENCHINFO.md). When the document verifies and its major version is known, its
`runtime.context_size`, `runtime.slots`/`parallel` and `capabilities.max_concurrency` take precedence over the
heuristics and launch-flag parsing for `engine.n_ctx` and `engine.slots`, and `cache.cache_control`,
`cache.cache_buster` and `cache.disable_flags` take precedence for the cache policy of §5. This is the same
"the probe wins over guessed flags" rule as above, applied to the engine's own statement; the document is
recorded as evidence, never trusted for hardware identity. The self-report can therefore change the context
sizes that run, the concurrency levels that are skipped as `slots`, and whether the nonce fallback is used —
it changes *how* an existing test is run, not the test, prompt, item id or formula. Engines that do not serve
`benchinfo` fall back to the probes unchanged, so it landed as a MINOR addition (suite 1.8) and results remain
comparable under recorded provenance.

When the engine can report it without guessing, the probe also records **GPU layer fraction** (`gpu_layers_frac`, 0..1):
Ollama's measured `size_vram / size`; a llama.cpp-family `-ngl` / `--n-gpu-layers` / `--gpulayers` value divided by the
GGUF `block_count` (`-1`, `999` or `all` means every layer); 1.0 for vLLM/SGLang/TGI unless `--cpu-offload-gb` is set
(`1 - offload_gb / weight_gb`); LM Studio's `--gpu off|max|ratio`. It is left empty when the value is unknown (including
TabbyAPI/ExLlamaV2, Strata/PolyStrata, MLX and CPU-only runs); 0 means nothing is on the GPU, never "fully offloaded".

A multi-GPU machine may run a single-card engine. `--gpus` records the indices the engine actually used as
`engine.gpus_used`; without it the client assumes every detected adapter took part. The run's GPU set is what the
server counts and sums (VRAM, spec bandwidth), and a multi-GPU aggregate is keyed by the whole set, sorted so
enumeration order does not split it (`RTX 2070 SUPER + RTX 3070`, or `2× RTX 3070`). The public rows also carry
`gpu_set`, the same names joined by `|` with repeats kept, so a mixture query can match a card exactly.

### 2.3 Model identification
Evidence is collected into `schema.ModelInfo.evidence`, and the server resolves it to canonical ids (DATA_MODEL §4.1):
- served model id string(s) from `/v1/models`
- GGUF header, if the model file is readable locally (path from `/props`, `/api/show` or `--model`). The client parses
  **only the metadata and tensor-info section**: `general.architecture`, `general.basename`, `general.size_label`,
  `general.file_type`, per-tensor types → exact bytes per weight, expert count, total vs active params.
- **Exact size of the model files** (`evidence.size`), when the engine runs on this machine and its files can be found.
  `weight_bytes` is the main weights: every part of a split GGUF, a `.strata` or `.basalt` pack, or the safetensors shards
  that the index lists. `engram_bytes` is the engram table (n-gram, per-layer embedding), as its own file or inside the
  main one; the GGUF header and tensor names decide, never a list of models. Draft heads, whether separate or built into
  the same file, vision projectors, and second copies of weights that a pack keeps in another layout are left out, so the same
  quant has the same size in every engine. The files are found through the path the engine reports, the model `compare` launched, `--engine-cmd` (or the process
  command line, only with the user's permission), or the local Hugging Face cache for a repo id the engine reports. For Ollama the
  size from its API is the fallback (`source: "ollama"`). Only headers are read. The size is never estimated: with a missing part,
  an unfinished download, an unknown container or a remote engine the field is absent. `file_name` is then the exact base name;
  no path is recorded.
- **Fast fingerprint of a GGUF model** (`evidence.file_fingerprint`), whenever the size above was read from GGUF files. Two runs with the same value almost certainly
  read the same file; different values mean different files. It reads the header and 4 MiB, so it takes about a second on a slow disk. The value is `gguf1:` and the SHA-256, in hex, of these
  bytes one after another:
  1. the text `inferometer-gguf1` and a line feed;
  2. for every file of the model, in the order of its parts: the file size and the header length, both as 8 bytes little-endian, then the header itself. The header is everything before the
     tensor data: magic, counts, metadata, tensor table, and the padding up to the next multiple of `general.alignment` (32 when absent);
  3. samples of the tensor data. The data of all files, each from the end of its header to the end of the file, counts as one row of D bytes. When D is at most 4,194,304, all of it is hashed.
     Otherwise 64 blocks of 65,536 bytes; block k (0 to 63) starts at byte floor(k × (D − 65,536) / 63).

  An engram table that the engine was given as its own file takes the place of the part that holds the model's own table, or comes last. A changed byte between the samples is not seen; the full
  `file_sha256` sees it, and when it is known both are recorded. Other formats have no fingerprint. Test vectors: file A is `47475546 03000000`, 24 zero bytes, then 5,000,000 bytes
  that count 0 to 250 again and again; file B is the same with 100 bytes of data.

  | Files | Fingerprint |
  |---|---|
  | A | `gguf1:5e5a15518489259f0ce891b077780e4784fa9aa6eef650a39baf93ea849dc53b` |
  | B | `gguf1:ee6e8dff17bcbcc51915b6d7b45e4b55fe0a3f85ae89ee4e7445257b9754edde` |
  | A, B as two parts | `gguf1:b2086ba68c7df5ba8350a617ba8107ca44fc89d2c8fe2f2bc64473cf91eda765` |
- **Who quantized the file** (`user_confirmed.quantizer`, and `quantizer_source` says who says so), from the first source that knows it: `user` (typed); `file` (`general.quantized_by` in the GGUF
  metadata, spelled like the Hugging Face account in `general.repo_url` when both are the same name); `engine` (benchinfo `quantizer`, the metadata the engine's API shows, or the
  account of the Hugging Face repo it loaded; not LM Studio's publisher, which is the folder the model is in). A name from the file or the engine that equals the login name is not recorded. `general.repo_url` alone does not count, because it may name the original model. Folder names are never used.
- **The recipe** of a file (UD, GSQ-RCO, ...) has no field of its own: it is part of `evidence.file_name` and `gguf.name`.
- Ollama digest, LM Studio quantization field, HF repo id from vLLM `root` or from the Hugging Face cache path the engine loaded
- Optional: sha256 of the file (off by default; `--hash-model`)
- The user confirms or edits base model and quant in the CLI prompt or UI. A typeahead comes from `/v1/canonical/search`.

### 2.4 Flags and config
`--engine-cmd "<exact launch command>"` (or pasted in the UI) is stored raw. It is also normalized by
`data/engines/<engine>.yaml` → `flag_map` into canonical keys such as `gpu_layers`, `flash_attn`, `kv_cache_type_k/v`,
`batch`, `ubatch`, `tensor_parallel`, `pipeline_parallel`, `quantization`, `kv_cache_dtype`, `max_num_seqs`,
`prefix_caching`, `spec_decoding`, `draft_model`, `threads`, `numa`, `mmap`, `mlock`, `cpu_moe_offload` / `override_tensor`.
`data/settings.yaml` gives each canonical key its plain-language name. Unknown flags are kept under `extra`. Whatever the probe reports (n_ctx, slots) overrides the parsed flags when they conflict.
Speculative decoding **must** be declared, because the plausibility checks treat it differently.

---

## 3. P1: Microbenchmarks

| Test | Method | Output |
|---|---|---|
| RAM bandwidth | Pure Go. Buffers of 4× L3 or ≥ 1 GiB (whichever is larger, capped at 25% of free RAM). One goroutine per physical core, pinned with `runtime.LockOSThread`. Kernels: read (sum of uint64), write (fill), copy (`copy()`). 5 reps, keep the best. | `ram_read_gbs`, `ram_write_gbs`, `ram_copy_gbs` |
| RAM latency (full only) | Random pointer chase over 256 MiB | `ram_latency_ns` |
| VRAM bandwidth | `ibgpu` helper: Vulkan compute shader doing copy/read over a device-local buffer of min(1 GiB, 25% free VRAM). Metal on macOS (unified memory, reported as `gpu_mem_gbs`). | `vram_read_gbs`, `vram_copy_gbs` |
| PCIe / host link | `ibgpu`: pinned host-visible buffer ↔ device-local via the transfer queue, 256 MiB, both directions | `h2d_gbs`, `d2h_gbs` |
| GPU FP16 throughput (planned; no client measures it yet) | `ibgpu`: FMA-heavy shader | `fp16_tflops_measured` |

If `ibgpu` is missing or fails, the GPU fields are null and spec values from `data/gpus.yaml` are used for derived
metrics, with a `bw_source: spec` flag. Microbenchmarks run **before** the engine is stressed. They also run while the engine
is idle with its model loaded. Note that VRAM held by the engine limits the buffer sizes.

---

## 4. Telemetry

- Sample rate is 4 Hz, falling back to 2 Hz if sampling costs more than 1% CPU. Per sample: timestamp, phase id, and for each GPU util %,
  mem-controller util % (where available), VRAM used, power W, SM/core clock, memory clock, temperature. Also system CPU %,
  RAM used, and the engine process RSS and CPU % (if a PID is known: comparative mode, or found by port via gopsutil).
- Sources: NVIDIA uses a persistent `nvidia-smi --query-gpu=... --format=csv,noheader,nounits -lms 250`. AMD uses `amd-smi metric` polling
  or sysfs `gpu_busy_percent`, `mem_info_vram_used` and hwmon `power1_average`. Intel uses sysfs/hwmon or `xpu-smi dump`.
  Apple uses `ioreg -r -d 1 -c IOAccelerator` (Device Utilization %, in-use memory) without sudo. Power on Apple only works with the
  optional `sudo powermetrics`. On native Windows, non-NVIDIA GPUs use the GPU performance counters for utilization and dedicated
  VRAM; AMD temperature/power/clocks come from the optional `adlx-telemetry` helper (ADLX SDK v2.0; see
  `client/tools/adlx-telemetry/README.md`). Without the helper those fields stay unset and a `detection_warnings[]` entry says so.
- Per-phase summaries go into `run.json`: avg/p95 util, peak VRAM, avg power, **energy (J) and J/token**, temperature avg/max
  (omitted when no GPU in the phase reported one), system RAM peak/avg, and a throttling
  flag (clock drop > 15% while temp or power is at its limit). The full time series goes into a zstd blob uploaded separately.

---

## 5. Prompt construction and token calibration

- **Corpus (suite 2.0)**: prose in turns of about 6,000 bytes from four little-known novels and 4,000 bytes from US government reports
  of 2016 to 2026, plus 0.2 MB of generated code. It is embedded in the binary, gzip-compressed. `suite/corpus/gen/mix.py` builds the prose and
  `suite/corpus/SOURCES.md` names every source. Famous books are left out, because models know them by heart. Selection is deterministic
  from (suite_version, item id), so a prompt of one length has the same text in every run. Before 2.0 the prose was generated from 273 different words.
- **Decode passages (suite 2.0)**: `tg128` and the end of every depth prompt are fixed passages of about 500 tokens (`suite/passages`), which the
  model continues as a plain completion, taking the likeliest token each time. So decode is measured on the same kind of text at every context length, and the same
  engine and model write the same text in every run. Neither a passage nor the text around it is in the corpus: with the continuation in its context, a model would copy it.
  No passage is continued twice in a run, because a drafter that remembers its replies would copy the first one: `tg128` has passages 1 to 6, 4k 7 to 9,
  16k 10 to 12, and each deeper level one of its own.
  `tg128` runs without the nonce, since a cached prompt doesn't change the decode speed and a nonce changes the reply; prefill of `tg128` is not reported.
- **Exact token targets**: if the adapter can `Tokenize`, binary-search the character count to hit the target ±1%.
  Otherwise **calibrate**: send 2 probe requests (about 1k and 4k chars, `max_tokens:1`), read `usage.prompt_tokens`, fit
  chars/token, then build prompts and record the *actual* `prompt_tokens` the engine reports. Metrics always use reported tokens.
- **Cache policy (suite 1.4): a cache miss is the default.** Every perf request also asks the engine for a miss, using the
  strongest control it has. An engine's verified `benchinfo` self-report may supply `cache_control`, `cache_buster`
  and `disable_flags` (§2.2); those values are recorded and replace the profile's guess for this run, but the
  policy below still applies — a reported `cache_control: none` means the nonce fallback, and `launch` means the
  launch flags are checked against `engine.launch_cmd_raw`. The controls, strongest first:
  - **llama.cpp family** (llama.cpp, ik_llama.cpp, llamafile, KoboldCpp): `cache_prompt:false` in the request body.
  - **vLLM / SGLang**: a per-request `cache_salt` unique to the run and request, so prefix blocks cannot match.
  - **Resident-conversation engines** (Strata, PolyStrata, RustingStrata): there is no per-request switch; caching is fixed by
    launch flags. Strata/PolyStrata need **both** `--conversation-cache-slots 0` (stop parking conversations) and
    `--prompt-cache 0` (stop the prompt-checkpoint cache; this is the one that reports `cached_tokens` when a prompt repeats),
    in the wrapper's engine args/config (the wrapper's own CLI does not expose them).
    RustingStrata needs `--cache-ram 0` (its `--prompt-cache` is an unrelated persistent disk file). That flag is
    necessary but **not sufficient**: v1.4.4 with `--cache-ram 0` still reuses the previous request's prefix (the same
    35-token prompt sent twice reports 30 cached tokens; a nonce in the user message drops it to 0). Its profile therefore
    also declares `cache_buster: nonce`, and the runner prepends a fresh nonce to every perf prompt in addition to keeping
    the launch flag; the run records `cache_buster: "nonce"`. The client records the flags
    through `flags`/`flags_extra` and warns loudly, before and during the run, when the recorded launch command lacks any of them.
    In compare mode the client appends the profile's `cache_disable_args` (and `required_launch_args`) when the signed
    manifest template lacks them, so an older manifest cannot silently benchmark a cached prefix; `run --endpoint`
    cannot change a user-started engine and keeps the warning.
  - **Engines with no cache control** (TGI, TabbyAPI, Ollama, MLX-LM, generic): a fresh nonce is placed at the very start of
    the prompt (and of the system turn for chat-only engines), and the run records `cache_buster: "nonce"` so the data is
    interpretable. A nonce is the last resort because it changes prompt content; the engine's own switch/salt or a launch flag is
    always preferred. It is also used **in addition to** a launch flag when the profile declares `cache_buster: nonce`
    (RustingStrata), because the flag alone did not stop prefix reuse.
  Every perf prompt except `tg128` also starts with a unique nonce line (`[run <uuid> item <n>]`). The chats of §6.5 deliberately
  reuse their earlier turns and are not part of the perf cache policy.
- **Why short decode prompts are the common failure.** A chat template contributes a fixed prefix (about 21 tokens on the
  Strata/PolyStrata wrapper). On the 55-token `tg128` prompt of suite 1 that was 38% and was flagged; on the 534-token `pp512` prompt it is
  4% and is not. `pp_native` divides by tokens actually read, so prefill is unaffected either way; it is decode that is excluded.
- **Cache-miss verification (suite 1.4 self-check)**: where the engine reports cached prompt tokens (llama.cpp `timings.cache_n`,
  OpenAI-style `usage.prompt_tokens_details.cached_tokens`, or prefix-cache hit counters on `/metrics`), each perf request records
  `cached_tokens`. A perf test whose median `cached_tokens` exceeds 5% of the prompt is marked `cache_hit: true` and excluded from
  rankings (it is still shown on the submission page). Engines that report nothing record `cached_tokens: null` ("unverified").
  Detection is deliberately kept after prevention: a `cache_hit` under suite 1.4 means the harness or the engine ignored our
  control. The client logs that as a loud harness/engine-control bug (`cache_hit: N cached prompt tokens despite cache prevention`),
  not as a bad submission.
- **Raw vs chat**: perf tests use `/v1/completions` (raw prompt, no chat template) when available, so templates don't
  change token counts. Otherwise they use chat with a minimal system prompt. Tasks and oracle-chat use chat completions (the real-world path,
  which also catches template bugs).
- **Fixed decode length**: request `max_tokens = N` plus `ignore_eos:true` / `min_tokens:N` where supported. Otherwise use a
  prompt that invites long output. Always record the actual completion tokens and use those. Each test also records
  `ignore_eos_honored` = the fraction of its requests that reached `max_tokens` (suite 1.3).
- **Special tokens (suite 1.3)**: on vLLM and SGLang, perf requests set `skip_special_tokens:false`. Under `ignore_eos` the model may
  generate special tokens after its end-of-sequence token; skipped, they stream as empty chunks that would end `t_last` early and
  distort `tg_client` and ITL. This is a correctness fix for those engines only.

---

## 6. P2–P5: Performance

### 6.1 Measurement per request
Using streaming (`stream:true`, `stream_options.include_usage:true`):
- `t0` request sent, `t_first` first content token chunk, `t_last` last token chunk, `n_prompt`, `n_gen` from usage.
- **Client-side**: `TTFT = t_first − t0`; `pp_client = n_prompt / TTFT`; `tg_client = (n_gen − 1) / (t_last − t_first)`;
  ITL p50/p99 from chunk gaps (counting chunks that may carry more than one token as one gap divided across its tokens).
  The plain inter-chunk gap p50/p99 (what a user sees) is stored too as `itl_chunk_*` (suite 1.3). All percentiles follow the
  validity rules in §6.6.
- **Native**: the adapter fills `pp_native`, `tg_native` when the engine reports timings. A native value is used
  only when the generation is long enough to measure it (`tg` needs ≥ 8 generated tokens), the rate is physically
  plausible (`tg` ≤ 10 000 tok/s on one accelerator), and it agrees with the client's own rate for the same request
  within 3x. Otherwise the client value is used and the reason is recorded (skip reason `error` plus a
  `detection_warnings` line). Engine-global "last request" endpoints (koboldcpp `/api/extra/perf`) are used only
  when both their prompt and completion token counters match the request; if that cannot be verified, no native
  value is used.
- **Token counts that cannot be true**: an engine's count above `max_tokens` is not used for a speed, and neither is its native
  decode rate. The client counts what arrived: from the stream when it had exactly `max_tokens` chunks, else with the engine's
  tokenizer. If neither works, the request yields no decode speed and `detection_warnings` says why.
- **Replies that end early**: a decode request that returns less than a quarter of the tokens asked for (32 of 128) yields no
  decode speed. The client tries up to 2 more prompts; if none is long enough, the test is skipped with reason `error`. Longer
  replies below the full length count, and `detection_warnings` lists their token counts. A concurrency level where most replies
  are that short is not published. The site applies the same limit to runs of older clients: it shows no decode speed that rests only on
  replies under a quarter of the length.
- Reported `pp`/`tg` = native if available, else client. Both are stored, along with `timing_source`.

### 6.2 Warmup (P2)
A 512-prompt / 32-generated request (results discarded) confirms that streaming and usage work. P2 then continues
generating in ~1-second windows until the last three decode rates agree within 3%, or 10 s have elapsed (suite 1.5).
This is a **steady-state** warmup, not a model-load check: GPU clocks, power management and expert caches keep
ramping after the first request, and measuring d0 while they are still cold understates the headline decode rate
and can make a deeper context look faster than d0. The stable rate seeds the planner. If the cap is reached first,
the latest rate is used and the perf sweep proceeds (the run is not failed for a slow clock ramp).

### 6.3 Base perf (P3) and deep-context sweep (P3b)
Test ids follow the `llama-bench` convention, so numbers are familiar:

| Test id | Prompt tokens | Gen tokens | Reps (std) |
|---|---|---|---|
| `pp2048` | 2048 | 1 | 3 (headline prefill: every profile, including quick) |
| `pp512` | 512 | 1 | 3 (secondary 512-token prefill) |
| `tg128` | about 500 (a passage, §5) | 128 | 3 (6 with drafting) |
| quick | 2048 / 512 / about 500 | 1 / 1 / 128 | 3 (base), 1 (depth) |
| `pp@d4096`, `tg128@d4096` | 4096 | 128 | 2 (3 with drafting) |
| `pp@d16384`, `tg128@d16384` | 16384 | 128 | 2 (3 with drafting) |
| `pp@dN`, `tg128@dN` for N = 32768, 65536, 131072, 262144 | N | 128 | 1 |

**Depth results (suite 2.0).** One request of N prompt tokens and 128 generated tokens gives both tests of a depth. The prompt ends in a decode passage (§5):
- `pp@dN` is the **whole-prompt** prefill rate: all prompt tokens divided by the time to process them (native timing when
  available, else TTFT). Its `ttft_ms` is the time to first token of a prompt that long.
- `tg128@dN` is the decode rate that follows, with N tokens in context.
- `prefill_interval` on `pp@dN` is **derived**: (tokens of this prompt − tokens of the previous measured prompt) ÷ (difference of
  their prefill times). The first depth is compared with `pp2048`. It is absent when the two prompts are too close or the
  difference is too small to mean anything. A derived value never replaces or rejects a measured one: the 3x agreement check of
  §6.1 compares the native rate with the client's whole-prompt rate.

Suite 1.x published `pp512@dN`, "prefill of 512 new tokens at depth N". Engines with native timings actually reported the whole
prompt under that name, and for the others the subtraction of a predicted time gave numbers up to 60x too low. The id is retired.

**Depth and context.** `depth` is the nominal level and the key for every comparison; `depth_actual` is the prompt length the engine
reported. The prompt is N tokens when N + 128 + overhead fits the context, else as long as fits, as long as that is at least 93% of N:
a server whose context equals a level is tested at that level. The context is what **one request** can use, not the total over
slots (llama.cpp's `/props` `n_ctx` and RustingStrata's `meta.n_ctx` are per slot; vLLM and SGLang report the per-request
maximum). An engine that knows its context only once the model is loaded (Ollama) is probed again after warmup. There are no extra
levels between the nominal ones. Levels beyond the context are `skipped: ctx`.

**Reached or not published.** The engine must report at least 95% of the prompt tokens that were sent. If it reports fewer (some
engines cut a long prompt silently) or none, the depth is `skipped: depth_not_reached` and nothing is published for it.

Tests with at least 2 reps also store a repeatability verdict (§6.6).

**Base perf is separate from the depth sweep (suite 1.6).** `pp2048` (the headline prefill test, a
2048-token prompt at depth 0), `pp512` and `tg128` stay in P3 early in the run and are all Required
priority-0 items in every profile, including `quick`. The `@dN` pairs run in P3b, after P5/P6/P7. This
keeps the headline numbers and the accuracy data even when a deep prefill OOMs the engine.

**How deep a run goes (suite 2.0).** `standard` and `full` test every level the server's context can hold, up to 256k. The sweep runs
on its own time: it does not count against the profile's cap, and no other phase loses time to it. **A slow machine is never cut
short**: the client predicts the time, warns, and lets the user decide. The sweep also runs when an earlier phase used up the cap. It ends early for one of these reasons, recorded in `depth_stop: {reason, depth, detail, set_context}`
(`depth` is the first level not measured; the field is absent when every level ran):

| `depth_stop.reason` | Meaning | Skip reason of the levels |
|---|---|---|
| `server_context` | the server's context is too small; `set_context` is the per-request context that would allow the deepest level | `ctx` |
| `model_context` | the model's trained context | `ctx` |
| `restricted` | user limit: `--max-context` | `ctx` |
| `user_stopped` | the user ended the sweep with Ctrl-C | `restricted` |
| `upload_deadline` | the next level is predicted to end too late to upload before the server's challenge expires | `budget` |
| `safety_ceiling` | one request took more than 6 times its predicted time, and at least 15 minutes: the engine hung | `budget` |
| `memory_estimate` | context unknown and the estimate below says the level does not fit | `vram` |
| `depth_not_reached` | see above | `depth_not_reached` |
| `error` | the engine failed at this level | `error`, then `engine_limit` |

- **Prediction.** The time of a depth is predicted from the prompt times measured so far: the last interval's rate, or the slowdown seen
  between the last two depths when that is slower. Decode is predicted the same way. It is refined after every depth.
- **Warning.** Before the sweep the client prints the time of each depth and the total. When the total is 10 minutes or more it warns in plain
  words, already after the speed tests and again before the sweep, and names the `--max-context` value that keeps it near 10 minutes. It
  never waits for an answer, so unattended runs carry on.
- **Ctrl-C** during the sweep ends only the sweep: the request in progress is cancelled, finished depths (and finished repetitions of the
  current one) are kept, and the run goes on `complete`. A second Ctrl-C stops the run, as Ctrl-C does in every other phase.
- **Upload deadline.** With a server challenge (6 hours), a depth starts only if it, the later phases and a 10-minute margin are predicted to
  fit. The levels that do not fit are named after the speed tests. A request already running is not cancelled for the deadline.
- **Hangs.** There is no limit on the whole sweep. A single request ends after 6 times its predicted time, never before 15 minutes.
- A depth predicted to take more than 10 minutes is not measured again when foreign traffic is seen; it is stored as `contaminated`.
- 4k is the only required depth; a server that cannot hold more still gives a full run. Early suite 2.0 clients stopped below 100 tok/s
  (`slow_prefill`, as stop and skip reason). The value stays valid in stored runs; clients no longer write it.
- When the server's context is what limits the run, the client says so once, before the measurements start, and names the setting that
  raises it for that engine.

**Memory estimate, only for what is unknown.** A context the server reports is memory it has already allocated, so a depth inside it is
never skipped on an estimate. Only when the context is unknown does the client estimate `weights + kv(d + gen) + activation_scratch`
and compare it with usable memory (90% of the VRAM of the cards the engine uses, as given with `--gpus`, and of RAM for CPU/offloaded layers, split by the offload fraction); a depth that
cannot fit is `skipped: vram` without sending a request. KV size comes from the GGUF attention metadata, counting only layers that have a
KV cache (recurrent layers of hybrid models have none), capping sliding-window layers at their window, and using the KV type of the launch
flags. Without that metadata 256 KiB/token is assumed, and the recorded detail says so. Every decision is written to
`depth_plan: [{depth, est_gb, decision, reason, detail, prompt_tokens, predicted_s}]`. Base perf is never gated on an estimate.

**Ascending staircase.** Depths run in ascending order. The first failure (OOM, crash, HTTP error)
marks that depth `skipped: error` and **all deeper depths** `skipped: engine_limit`; the failed depth
is not retried and the 3-consecutive-failure rule does not apply. The phase ends successfully, so
the run finishes with P0–P3/P5–P7 intact and is uploadable with `complete:false`; in compare mode the
session still records `failure.class = oom|crash`. One line per skip is printed, e.g.
`depth 64k: skipped (context limit 32k (server))`.

**Restrictions.** `--depths 0,4k,16k,256k` selects the deep-context levels (0 is the base marker;
base items always run) and `--max-context N` caps the deepest depth and, in compare mode, the context
size used to launch engines. Both are recorded in `provenance.restrictions`; a restricted run is
valid for the levels it ran.

**Depth-0 rule (suite 1.5).** d0 is measured after the steady-state warmup of §6.2. If the first d0 rep is still more
than 5% below the second, it is discarded and one more rep is taken. After the depth sweep, if `tg128` is below a
deeper `tg128@dN` by more than 15%, d0 is re-measured once with the engine warm. If the gap stays, the new result is
kept and a detection warning says so (suite 1.5 to 1.9 stored it as an unstable skip, which hid a measured speed).
Runs with speculative decoding skip this check: their speed follows how predictable the text is, not the depth.

**Noisy reps (suite 1.5).** When a test's spread is high (CV > 25% or one rep more than 2x from the median), the
client takes up to two extra reps, then discards one extreme outlier (keeping at least two reps). If the hard cap
prevents the extra reps, the partial reps are kept and the test is an unstable skip (reason `budget`) instead of
publishing a stalled rep as the median.

### 6.4 Concurrency sweep (P4)
`c ∈ {1, 2, 4, 8}` (full adds 16 and 32). Each of the c streams gets a 512-token unique prompt and generates 256. Launches are staggered by 0.
Metrics: aggregate tg throughput (Σ decoded tokens / the time from the first to the last token of the level, so prefill is not counted), per-stream tg p50, TTFT p50/p99. Skip values of c above the engine's reported
slots and record `skipped: slots`. Each level records `peak_in_flight`: the most streams the engine was
serving at once (a stream counts from its first byte received until its last, not from the moment it was sent, so an engine that
serializes requests shows a peak below c), and the engine's running-requests gauge where `/metrics` or `/slots` exposes it (suite 1.3). A level whose
peak is below c is marked `concurrency_not_reached` and kept out of concurrency rankings. This is where batched engines (vLLM/SGLang) show their advantage, so
rankings must split by concurrency.

**Engine-configured concurrency (suite 1.6).** The sweep respects the engine's own limit instead of
publishing queueing as concurrency. The client reads the limit from the probe where the engine
exposes it: llama.cpp `/props` `total_slots`/`n_slots`, vLLM config metrics (`max_num_seqs`),
SGLang `/get_server_info` `max_running_requests`, TGI `/info` `max_concurrent_requests`, Ollama
`/api/show` `num_parallel`, TabbyAPI `parameters.max_batch_size`, the launch flags the client
already parsed, and a verified `benchinfo` self-report (`runtime.slots`/`parallel` or
`capabilities.max_concurrency`, §2.2). If the limit is 1, only c=1 runs and c=2/4/8 are `skipped: slots`; the run stays
`complete` for the levels it ran and prints `concurrency: engine limit 1; c=2,4,8 skipped`. An
external engine's configuration is never changed; the limit is detected, respected and explained
(`engine.slots` plus a detection warning "limited by engine configuration"). When the limit is
unknown, the VRAM fit check and the ascending staircase decide. Levels within a reported limit, and all levels of engines that
reserve one KV pool at startup (vLLM, SGLang, Merlin), are never skipped on an estimate: that memory is allocated (suite 2.0). If a level runs but the engine's own
running gauge never reaches c, the result is `concurrency_not_reached` (kept out of rankings), never
a published c-level number.

**Concurrency preflight.** Before c≥2 on an engine whose limit is unknown, estimate `weights + c × kv_bytes_per_token × ctx + c ×
activation_scratch` against usable memory (90% of VRAM, plus RAM for offloaded layers). c=1 is never
skipped on an estimate: the model is already running. An unfittable level is `skipped: vram` without
sending a request, and the estimate/decision is written to
`concurrency_plan: [{c, est_gb, decision, reason, detail}]`. A line is printed, e.g.
`concurrency 8: skipped (VRAM estimate 15.2 GB vs 12.0 GB usable)`.

**Ascending staircase.** Levels run ascending. The first failure marks that level `skipped: error`
and every higher level `skipped: engine_limit`; the level is not retried and the 3-consecutive rule
does not turn the sweep into `ErrEngineDead`. The phase ends successfully, leaving P0–P3/P5–P7 in
the uploadable partial run; compare records `failure.class = oom|crash` when the process died and
continues with the next engine.

**Restrictions.** `--max-concurrency N` caps the sweep and `--concurrency 1,2,4` selects explicit
levels. Both are recorded in `provenance.restrictions`; excluded levels are `skipped: restricted`
(never a failure), and the run remains valid for the levels it ran.

### 6.5 Engine checks (P5, suite 2.0)

Three checks ask for things that need a feature of the engine: the chat template and the reuse of the conversation, the tool parser, and the
JSON grammar. Every answer is graded. The cases are fixed and the same for everyone (`suite/checks`). They are not part of the scores of §8.

| Id | Shape | Graded answers |
|---|---|---|
| `dialog` | 4 chats of 11 turns. The user gives 8 notes and changes some of them; the replies are 16 tokens at most. Then come 3 questions: a changed fact, a sum, an unchanged fact | 12 |
| `tool_calls` | 12 single requests with the same 4 tools and no `tool_choice`, so the engine uses its default, `auto`. For 3 of them no tool fits, and a call is wrong | 12 |
| `json_schema` | 8 times: fill a JSON object from facts about two people, with `response_format: json_schema` | 8 |

**Requests.** Chat template, `temperature` 0, thinking off in every profile. The chats start with a unique line and then reuse their own turns.
The scenario `chat_multiturn` records the time to first token of each turn (median over the chats), which shows whether the engine reuses the
conversation. A reply that spent its tokens on thinking is asked for once more with 1024 more tokens. `quick` runs one chat and no other
check. A slow machine may hold fewer chats, but always whole ones.

**Grading.** Dialog: the answer has the right value and none of the other candidates. Tool calls: exactly one call, the right tool, arguments
that are valid JSON of the right types with the right values, and no argument that nobody asked for. JSON: valid, exactly the fields of the schema,
the right values. Each wrong answer gets a reason code, such as `old_value`, `no_call` or `schema_ignored`.

**Engine or model.** After a wrong answer the client asks for the same thing in one plain user message: the notes and the question, the tool list as
text, or the JSON task without `response_format`. If the plain answer is wrong too, the cause is the `model`. If it is right, the cause is the `engine`
only when the reply shows it: a refused request, an empty reply, broken or wrongly typed arguments, a call that stands in the text (the bare name of a tool is not a call), or two wrong
answers in one chat, not counting answers that name several values or were cut off.
Everything else is `unknown`, because a model also slips by chance. Two failures need no plain message, because the engine promised the form: a reply that is not JSON, or JSON that does not
follow the schema, is always the engine's (unless the token limit cut it off). An HTTP error on a request is a wrong answer (`rejected`). A timeout or a cut connection
is not counted (`errors`).

**Skipped.** `unsupported` when the engine profile declares no tools or no JSON schema, or when the engine refuses every such request (with a
`detection_warnings` line). `ctx` when the context is too small, `budget` when no time is left, also in the middle of the tool or JSON requests. An engine that the client does not know
has the JSON check only if its `/benchinfo` declares it.

**Run document.** `engine_checks` holds the replies only (4 KiB per text), no verdicts. Client and server grade them with the same code. Summaries count
right answers, wrong ones by cause, and runs; the site shows them per run, and added up per engine and backend, with only the newest run of each
contributor.

Suite 1 had five ungraded scenarios here: `chat_multiturn` (6 turns), `rag_long`, `agent_tools`, `summarize` and `json_constrained`.

### 6.6 Measurement validity (suite 1.3)
These checks make each number say how far it can be trusted. They add fields; they do not change how existing numbers are computed.
- **Percentile validity.** A percentile is only reported as a point value when at least 10 samples lie beyond it (p50 needs ≥ 20
  samples in total, p99 ≥ 1000). Otherwise the field holds the value with `valid: false`, and the UI shows it as "low confidence" with
  its 95% bootstrap interval. ITL intervals use a **block bootstrap** that resamples whole requests, because gaps within one request
  are correlated. TTFT p99 from the concurrency sweep (at most 8 × reps samples) is therefore normally reported as low confidence.
- **Repeatability.** For tests with ≥ 2 reps, coefficient of variation `cv = stdev / mean`: `cv ≤ 5%` is `stable`, `≤ 10%`
  `noisy`, above that `unstable`. A single rep stores `stdev: null`, never 0. The verdict is advisory (standard runs have 1–3 reps):
  the server's plausibility jobs use it, rankings do not drop runs for it.
- **Foreign traffic and idle engine.** Where the engine exposes request counters (vLLM/SGLang `/metrics`, llama.cpp `/metrics` with
  `--metrics` or `/slots`, Ollama `/api/ps`), the client reads them before and after each measured point. Before a point it waits
  until the engine is idle (running + waiting = 0 in two reads ≥ 2 s apart, counters unchanged), at most 30 s, falling back to the
  fixed cool-down. If finished requests grew by more than the client sent, someone else used the engine: the point is
  re-measured once, and if still affected stored with `contaminated: true` and kept out of rankings. Engines without counters store
  `contamination_check: "unavailable"`.

### 6.7 Speed by kind of text (P3c and P7, suite 2.0)

A drafting engine (speculative decoding) guesses the next tokens and keeps the right guesses, so its speed depends on how predictable the
text is. JSON is easy to guess, a story is not. `tg128` continues real text (§5) and shows one point of that range. Two sources show the rest.

**Fixed test (P3c, `text_speed`).** One prose, one code and one JSON request, each cut at 256 generated tokens, one at a time, right after P3.
- Always in `full`. In `standard` only when the engine is known to draft (below), or when the long tasks make drafting likely
  (P7b). Never in `quick` or `reasoning`.
- Same prompts for everyone (`suite/textspeed`), chat template, greedy, thinking off, cache prevented as in §5. The prompts ask for far more than 256 tokens.
  `ignore_eos` is not set: text written past the natural end repeats itself, which a drafter guesses too well.
- One request per kind, not three. A drafter that learns from earlier output would draft an identical second reply much better. So the repeat
  rules of §6.3 (cold first rep, spread, outlier) can't apply; the native timing, cache and foreign-traffic checks do.
- A reply that ends early counts from 64 tokens on, else `skipped: too_short`. More than 5% reasoning tokens, or a reply that starts with
  `<think`, is `skipped: thinking`. An engine that does not count its tokens, or that does not stream steadily, is `skipped: unsupported`.
- It runs on its own time, like the depth sweep (§10): about 78 s at 10 tok/s, 17 s at 50 and 9 s at 100, less when drafting helps.
- The replies are not recorded.

**Long tasks (P7, `long_tasks.tasks[].rounds[].timing`).** `faults` and `cheaper` write program code, `boxes` writes lists of numbers, so timing their replies costs nothing.
Quick answers are far too short to time. Each reply records the engine's token count, the time from first to last token on the client's clock, the engine's
draft counts if it sends them (llama.cpp's `draft_n` and `draft_n_accepted`), and `in_flight`: the most requests the client had open at once while it ran.
- Not timed: replies under 64 tokens, with reasoning, without a token count from the engine, or not streamed steadily.
- Speed of a task = all its `gen_tokens - 1` over all its `decode_ms`, for the `in_flight` value most of its replies had, from 5 replies on.
- With `in_flight` above 1 the replies shared the engine: compare the tasks of that run with each other, not with `tg128`. The conversation of `boxes` grows to about
  6,000 tokens, which can slow its later replies a little.

**Is the engine drafting?** One rule (`suite/drafting`), used by the client and the server, so a run has one answer everywhere. The
strongest evidence decides:
1. *Counts.* A reply with drafted tokens (`draft_n` above 0) proves drafting.
   The other way round, a finished run did not draft when the engine sent a count with at least 20 replies of the long tasks and every count is 0,
   unless the engine says that it drafts. Some engines need a drafting setting in the command to load a model file, and then draft nothing.
2. *The engine.* Its API or `/benchinfo` says so. The client asks again after P3 and at the end, because some servers only count drafted
   tokens and have nothing to report when they start. A "no" counts only where the engine really knows (`definite` in its file), and it
   overrules the launch command: a draft model that was asked for but not loaded drafts nothing.
3. *The launch command.* Settings that turn drafting on or off, by the engine's file in `data/engines` (`implies`, `drafting`).
4. Otherwise *unknown*. An engine that drafts by itself when the model brings a drafter is unknown without a drafting setting, not "off".

"On" sets `engine.spec_decoding`. `engine.drafting` keeps the state, what settled it and the evidence. Speed never decides.

**Suspected drafting (P7b).** After P7, for a run whose drafting the engine itself has not settled: when the fastest long task is at least 1.25
times as fast as the slowest at the same `in_flight`, the fixed test runs too (unless P3c did). If JSON then is at least 1.25 times as
fast as prose, `engine.drafting.suspected` records both gaps. The run stays without the drafting label.
The limit comes from the 702 public runs of 2026-12-25, taking only engines that don't draft by themselves and commands without drafting:
- Three single replies to the same request differed by 1% in the middle run and by 25% or more in 14 of 237 runs (5.9%). A long task averages 5 to
  16 replies, so the first condition should fail less often than that. That is inferred: no public run has timed long tasks.
- JSON against book text (suite 1's `json_constrained` without grammar, `tg128`) was never 1.1 times as fast in 91 runs, so the second condition gave
  0 false alarms in 91 (95% confidence: under 4%).

**Why 64 tokens.** Drafted tokens arrive in groups, and the first and last group of a short reply weigh a lot. Measured against a fake engine
of known speed (`client/internal/fakeengine`), worst of five drafting setups with up to 8 drafted tokens per step:

| Reply length | Typical error | 9 of 10 replies within |
|---|---|---|
| 16 tokens | 25% | 67% |
| 32 tokens | 11% | 35% |
| 64 tokens | 6% | 15% |
| 128 tokens | 2% | 6% |
| 256 tokens | 1% | 3% |

Without drafting the method has no error at any length. Over real sockets and real clocks (one sweep) the typical errors were
within about 2 points of these from 64 tokens on.

---

## 7. P6: Fidelity (accuracy of the inference itself)

We cannot force everyone to run the same weights, so fidelity is measured three ways, from strongest to weakest:

### 7.1 Oracle greedy outputs (always)
- 24 fixed oracle prompts (mixed: prose continuation, factual Q&A, code, arithmetic, multilingual).
- `temperature:0, top_k:1, top_p:1, seed:1234`, `max_tokens:128` for raw completion, and the same via chat.
- Store the output text, its sha256, and per-position top-5 logprobs if the engine supports `logprobs`.
- The client also re-runs 4 prompts a second time to measure **self-determinism** (`self_match_rate`). A non-deterministic
  engine at temp 0 (for example with batching) is a useful fact in itself.

### 7.2 Reference KLD (when a reference pack exists for the base model)
- A reference pack holds greedy continuations (128 tokens) of the oracle raw prompts from the **official weights in HF
  transformers** (the reference engine, ARCHITECTURE §4.6) and, at each position, the top-20 token strings and logprobs.
- The resulting KLD is *total* error (quant + engine). The server separates the two (DATA_MODEL §5, "Fidelity decomposition").
  The client just reports the raw numbers plus the exact model file identity (quantizer, quant type, optional sha256).
- **Teacher forcing**: the engine must score the *reference* continuation, not its own:
  1. Preferred: a single request with `prompt_logprobs` (vLLM, SGLang) or `echo:true, logprobs:k` (legacy completions).
  2. Fallback: stepwise requests, `prompt = oracle_prompt + ref[:i]`, `max_tokens:1`, `logprobs:true, top_logprobs:20`, for
     i in a sampled set of 32 positions per prompt. Prefix caching must be **on** here. This takes about 600 small requests, roughly 30–90 s.
- Per position: truncated KL(ref ‖ test) over the union of top-k tokens, with a remainder bucket for the leftover probability
  mass. Top-1 agreement. Whether the reference token is in the test top-5.
- Output: `kld_mean`, `kld_p99`, `top1_agree`, `positions_scored`, `coverage` (fraction of positions where tokenization
  aligned by string). Shown only if the adapter's logprob semantics are validated (ARCHITECTURE §7).

### 7.2b Text-only estimate (engines without usable logprobs)
Engines that expose no logprobs (or only post-sampling ones) still get a fidelity number, **labelled as an estimate**
(`reference.estimated = true`, `method = greedy_probe_est`). The UI must show it as "estimated" and never mix it with measured KLD in one series without marking.
- **Probes:** teacher forcing with greedy single-token requests: for 64 sampled positions per prompt, send
  `oracle_prompt + ref[:i]` with `max_tokens:1, temperature:0, top_k:1` and compare the generated token string with `ref[i]`.
  Raw completions are preferred. Engines without them but with **assistant prefill** (`knobs.assistant_prefill` in the engine
  profile, `Caps.AssistantPrefill`) get the same probes as a trailing assistant message (`method = greedy_probe_prefill_est`; the
  chat template wraps the text, so this variant also includes template effects). Engines with neither (Strata 0.1.45 ignores prefill) are
  unsupported here and fall back to §7.2c. Positions with empty output or where one token string is a proper prefix of the other (different tokenization granularity) are not scored (`coverage`).
- **Reported:** `top1_agree` = teacher-forced agreement (1 - flip rate), `kld_mean` = estimated KLD, `kld_ci` = 95% bootstrap interval over prompts,
  `kld_p99` = p99 of per-position expected KL at the fitted noise, `positions_scored`, `coverage`. `ref_in_top5` is not measured (0).
- **Estimator:** model the engine's logits as the reference's (top-20 plus one remainder bucket) plus iid N(0, sigma^2) noise.
  A probe flips when the noisy argmax differs from the reference greedy token. sigma is fit by maximum likelihood from the
  observed flips, using each position's margin structure from the pack (Monte Carlo with fixed seeds, log-spaced sigma grid with parabolic refinement). The estimate is the mean over
  positions of E[KL(ref || noisy)] at the fitted sigma. Zero observed flips gives a tiny estimate with an uninformative upper bound, so read it with `positions_scored`.
- **Validation** (client/internal/kld/estimate_test.go: a fake engine applying known Gaussian logit noise to the pack): estimate vs true KLD
  was 0.00092 vs 0.00102 at sigma 0.05, 0.0167 vs 0.0163 at 0.2, 0.104 vs 0.101 at 0.5 (all within 10%, asserted at 30%). This validates the fit and the
  flip-to-KLD mapping only. Real quantization error is not Gaussian logit noise, so the estimate is **to be calibrated** against engines that expose logprobs; until then it is a ranking aid, not a measured KLD.

### 7.2c Free-run reference scoring (offline, no engine cooperation)
For engines with neither raw completions nor working prefill, maintainers score submissions offline. A pack may carry **chat-mode** reference
continuations (the reference model's own chat template, thinking disabled where the template has a switch; `chat.thinking` records which).
`python -m refpacks score --pack P --runs run1.json ...` loads the reference model, teacher-forces each submission's own chat-mode oracle output under the
reference model (same templated prompt), and reports per submission: mean reference NLL per token, reference-greedy agreement along the engine's own output, and the first-divergence
position against the reference chat continuation. Run in batch for popular models. Caveats: the engine's reasoning text is not in the stored output and so is excluded;
template differences between the engine and HF change the prompt; the engine's text is re-tokenized by the HF tokenizer. It is an agreement/likelihood signal, not a KLD.

### 7.3 Crowd deviation (always computed server-side)
For each oracle prompt, the server keeps a **medoid output** per (base model, quant variant) group and per base model:
- `first_divergence`: token-position fraction where the output first differs from the group medoid
- `chrF` (character n-gram F-score) to the medoid
- later: embedding cosine to the centroid (small embedding model run in `jobs`)
- A submission's `divergence_score` is a robust z-score (median/MAD) of its mean chrF against the group distribution. **High
  deviation compared with peers on the same model+quant suggests a broken setup** (bad template, broken kernel, wrong rope scaling), even with no
  reference pack. Greedy outputs naturally diverge late because of float non-associativity, so only the distribution is
  meaningful, never a single mismatch.

### 7.4 Coverage: models without a maintainer reference pack
A reference pack is per **base model**, never per quant. One pack scores every quant, format and engine of that model, so
cost grows with the number of base models only. A manifest entry is selected only by an exact normalized base slug or an
explicit alias published on the entry; a prefix is never a match (`qwen3-8b` must not pick a `qwen3-8b-base`/`-instruct`
pack, which are different weights). Fidelity is reported at the best level available, and the level is shown on every number:

| Level | Condition | What is shown |
|---|---|---|
| **A: reference** | A maintainer or verified community pack exists | KLD, top-1 agreement (§7.2) |
| **B: community reference** | No pack, but at least 3 tier ≥ 2 submissions of the base model at high precision (BF16/F16/Q8_0/FP8) from at least 2 different engines whose greedy outputs agree (pairwise prefix agreement ≥ 90% on ≥ 20 of 24 prompts) | The server builds a pack automatically from their texts and top-5 logprobs (the consensus medoid). It is marked "community", is published in the manifest, and later clients teacher-force against it (top-5 truncated KL). |
| **C: crowd-relative** | Any other submissions of the same base model exist | divergence_score (§7.3), plus the task-score delta compared with the same model's highest-precision submissions |
| **D: none** | First submission of a new model | task scores + self-determinism only; fidelity shows "pending" |

**Retroactive prefix-KLD:** every submission stores its own greedy text and top-5 logprobs per position (§7.1). While a
submission's output matches the reference continuation, both were conditioned on the same context, so their distributions
can be compared afterwards. When a pack appears later (A or B), the server rescores old submissions on that shared prefix:
`prefix_kld`, plus the first-divergence position. This is weaker than teacher forcing but costs nothing, so older data upgrades
from level C/D without anyone rerunning.

Server implementation (no protocol change, so no `suite_version` bump): the job runs after pack consensus, inspects the
published packs oldest first and rescores a bounded number of submissions per run; each (submission, pack) pair is
recorded once, so a later run never recomputes it. Both must use the same oracle prompt set major and the raw (not chat)
output, and a base pack matches the base model while a file pack matches the model file's sha256. Per prompt the shared
prefix is the run of positions where the engine's greedy token equals the pack's greedy token (after the §7.2 token
normalization); `prefix_kld` is the §7.2 truncated KL(ref ‖ test) over the pack's top-20 and the stored top-5, averaged
over those positions. The first-divergence position is the index of the first greedy-token mismatch (or the length of
the shared prefix when the whole continuation matches), kept per prompt and as the earliest value across prompts. The
result fills `kld_mean` only when it is empty, marks it as non-teacher-forced (`kld_estimated = true`, so it is excluded
from the §5 additive fit), and never replaces a measured teacher-forced KLD or a §7.2b estimate.

**Two kinds of reference pack:**

| Kind | Keyed by | Reference engine | What it measures |
|---|---|---|---|
| **base** | official base model (`<slug>@n`) | transformers on the official full-precision weights | *total* error, quant + engine: "how close to the real model". This is the Pareto y-axis. |
| **file** | sha256 of one quantized file (`file:<sha256>@n`) | llama.cpp **CPU** with FP32 accumulation on that exact GGUF. For GGUF types, this dequantization is the de facto spec. | *pure engine error* on that file, with no quant error mixed in: "does this engine run this file faithfully". This feeds the engine-fidelity ranking. |

- File packs are cheap. Volunteers only need the quant file they already run, and the CPU runs quickly, so they will be far more
  common than base packs. The consensus rules are the same, and weight verification is trivial because the pack is keyed by the file hash.
- **Quant error without any engine:** KLD(file pack || base pack) on the same prompts gives a quant's intrinsic error offline.
  The fidelity decomposition (DATA_MODEL §5) uses this as a measured value instead of only fitting it.
- File packs exist only where a trusted CPU reference implementation exists (GGUF types supported by llama.cpp CPU). Other
  formats (EXL3, MLX, engine-specific formats) get base packs only.

**Derivative models** (finetunes, abliterated, merges, distills) are **separate models**, never scored against their parent's
base pack, because abliteration and finetuning change the distribution on purpose. The catalog records `derived_from` and
`derivative_kind`. A derivative gets its own base pack once it is popular enough, and **file packs work for derivatives right
away**, so engine fidelity is measurable for any GGUF even without a base reference. The client asks whether the model is an official
release or a derivative, and pre-fills the answer from GGUF `general.finetune`/`general.basename` and the repo name (keywords such as abliterated, uncensored, merge, distill).
On the server, a derivative's parent is found by whole-word catalog names in the model string: an official catalog name that
itself contains a keyword is matched first (`DeepSeek-R1-Distill-Qwen-32B` is that catalog model; `…-32B-abliterated` is an
abliterated derivative of it); otherwise the keyword is removed and the parent is the catalog name named last. A distill's parent is
its student, named after the keyword when one is (`DeepSeek-R1-Distill-Qwen3-8B` → Qwen3-8B). The parent's parameter count must fit a
size named in the string, so a 671B teacher never becomes the parent of `…-Distill-Llama-8B`. There is no fuzzy fallback: a
derivative whose parent cannot be found stays unresolved rather than being merged into a similar model.

**Pack production is crowd-sourced and demand-driven.** The site lists "models waiting for a reference", ranked by
submission count. Anyone who already has (or is willing to download) the official full-precision weights can volunteer
with `inferometer refpack build`. The client runs one of two reference paths:
- **transformers path:** the client fetches a pinned, sha256-checked `uv` binary and runs the `refpacks` Python package in an
  isolated environment. This is preferred.
- **llama.cpp-CPU path:** a pinned llama.cpp CPU build (through the comparative-mode installer) runs the official BF16/F16 GGUF with FP32
  accumulation and `n_probs: 20`. No Python is needed.

The result is uploaded as a **candidate pack** with provenance: reference engine and version, dtype, device, CPU ISA, thread
count, the HF repo revision, and the sha256 of every weight file.

**Canonical pack = consensus of candidates:**
1. **Weight check:** the server compares the declared weight-file hashes with the official repo's LFS sha256 values from the
   HF API. Candidates built from other weights are rejected.
2. **Agreement:** candidates are compared pairwise per prompt (top-1 identical rate, mean KLD). A cluster of ≥ 3 candidates from
   distinct machines (different hardware fingerprints and install ids) that agree within tolerance (top-1 ≥ 99%, mean KLD
   < 1e-3) qualifies. Candidates outside the cluster are kept for audit but ignored. A maintainer-built pack counts as 2.
3. **The canonical pack is the medoid** of the cluster: the real candidate with the smallest total distance to the others. It is
   not an element-wise median. A median of log-probabilities is not a normalized distribution, and continuations can fork
   at near-tie positions.
4. **Continuation forks:** for each prompt, the majority greedy continuation defines the reference text. Positions after a
   minority fork are scored only against candidates on the majority branch.
5. **Versioning:** a pack is published as `<slug>@<n>` in the signed manifest. A later, larger consensus may supersede it
   (`@n+1`). Submissions record which pack version they were scored against.

This makes poisoning hard. A fake reference would need several independent "machines" that agree with each other and
disagree with honest volunteers. Moderation can see the full provenance and audit trail.

---

## 8. P7: Questions and tasks

Purpose: a quick look at *how well this engine, quant and configuration lets the model answer*, not a ranking of models. Everything has one
right result that a program can check, and nothing that a model writes is ever executed on the PC. P7 has three parts: the chat-template
checks (§8.4), 600 quick questions (§8.1) and three long tasks (§8.2). The two scores stand side by side and are never mixed. A score is a number, not a
verdict: there is no limit from which an engine counts as good or bad.

§8.1 to §8.3 describe suite 2.0. What suite 1 asked is in §8.3c.

### 8.1 Quick questions (`tasks`)
300 fixed questions: 12 kinds, 5 levels, 5 questions each. They are short enough to answer without working, so a run needs a few minutes and the
answers hardly vary in wording. `suite/tasks/quick.tsv` holds them; `suite/tasks/gen/quick.py` wrote it.

| Kind | Asks for |
|---|---|
| `pick` | the k-th smallest of some numbers |
| `arith` | a product plus a number |
| `mod` | the remainder of a division |
| `order` | one place in an order given by comparisons |
| `moves` | what stands where after some moves in a row of things |
| `weekday` | the day of the week some days before or after another |
| `boolean` | the value of a logical expression |
| `seq` | the next number |
| `clock` | the time some minutes later |
| `code` | the value of a Python expression |
| `sets` | how many numbers two lists share |
| `money` | the price of some tickets |

**Two forms.** Every question is asked twice, in separate requests: first all 300 in the form `read`, then all 300 in the form `write`.

| Form | Items of a kind | Text after the question | `max_tokens` |
|---|---|---|---|
| `read` | 0–24 | `Answer at once, with only the answer: no working and no other words.` | 16 |
| `write` | 25–49, the same questions | `Reply with exactly one sentence and nothing else: "The answer is X." with the answer in place of X. No working.` | 24 |

In `read` the answer comes straight from the prompt; in `write` the model is already writing its own words.

**What a reply says** (`tasks.QuickAnswer`). This normal form is used for grading and for comparing runs:
1. The text that counts is the first line with a letter or digit, in small letters and without signs around it. The words "The answer is" are taken off its start; `write` must have
   them and `read` must not.
2. When this text is one word, one number or one time, or a number or time with one word or currency sign before or after it, the answer is that value. A comma before exactly three
   digits groups thousands, any other comma and every dot is the decimal mark, and zeros that change nothing are dropped: `3,402` is 3402, `104.50 euros` is 104.5, `06:40` is 6:40.
3. Any other text does not have the asked form, and the answer is then the whole text, its words and values in this normal form. So two different sentences are two answers.

Details: the words not, no, or, and, plus, minus, am and pm are no unit. A code fence is no line. A reply that starts with a tag such as `<think>` does not have the asked form.

**Grading** (`tasks.GradeQuick`). A reply is right when its answer equals the reference in the same normal form. A reply that does not have the asked form is wrong whatever it says, and is
counted as `off_form`. So is a reply that used all its tokens before the line with the answer had ended. What follows that line never matters: a cut explanation does no harm, and a later correction
does not help. A reply that used all its tokens counts as cut also when the engine reports another reason (`truncated`).

**Score.** Right answers of all answers, 0 to 100. The counts per kind and per level are shown next to it. It has no interval: the two forms of a question are
not independent.

**Comparing runs.** The server compares a run answer by answer with runs of llama.cpp that read the same file. Equal answers are the same answer; a question that failed in either run is left out.
- **References** are runs of llama.cpp itself; a build from another repository is none. A run is never compared with itself. At most 20 are used: the newest of every contributor, then the
  second newest of every contributor, and so on. All unsigned uploads together are one contributor.
- **The result** is a middle share (median) of equal answers: first over the references of each contributor, then over the contributors. So nobody moves it by uploading often. It is shown without a
  verdict.
- **Ways of asking** (§8.1a). `chat` is compared with every way of asking at once. Two runs with `opened_reply` are compared only when their `opened_with` is equal. Results with thinking are never
  compared with results without.

**Left out.** When the trial predicts more than 60 minutes, the quick questions are not run (`tasks.skipped: "too_slow"`, with the prediction in `predicted_s`), unless the client was started with `--no-time-limit`: then they
run however long they are predicted to take, and the result is an ordinary one.

**Requests.** One user message, `temperature` 0, `top_k` 1, seed 1234, thinking off, no prompt cache (as in §5, without the nonce), as many at once
as the engine has slots. The limit is 2 minutes per request.

### 8.1a Models that always think
Some models think first although the request says no. Right after the speed tests of P3 the client asks 8 of the questions as a trial; it also times them (§10). When more than half of the replies do not have the asked
form, it asks one easy question with 1024 more tokens, to see whether the model thinks: the engine returns reasoning, the text has a thinking tag (also only the closing one, when the prompt
has the opening one), or replies that were empty become an answer after more tokens than it has characters. Empty replies alone are no sign of thinking. Then it tries the other ways in this order, and it records the way in `tasks.way` and `long_tasks.way`:

| `way` | How the model is asked |
|---|---|
| `chat` | a normal chat request with thinking off |
| `opened_reply` | The engine writes the prompt with the model's own chat template, effort "none", and the client cuts it where the text of the reply begins. The model then goes on inside its answer. Needs an engine that shows its template (`endpoints.apply_template` in `data/engines`: llama.cpp, two of its forks, Basalt and Tegel). vLLM gets the opened reply as a last assistant message with `continue_final_message` |
| `opened_reply` with `opened_with` | The same, and the reply starts with an empty, closed thinking block, for example `<think>\n\n</think>\n\n`. Its form comes from what the chat template puts at the start of a new reply, else from the tag that the trial replies start with. When neither shows one, this is not tried. `opened_with` is the exact block |
| `thinking` | a normal chat request with the model's usual thinking; long tasks only |

When none of the first three works and the model was seen thinking, in the easy question or in most replies of one of the trials, the quick questions are not run (`tasks.skipped: "thinking"`, no score) and the long tasks run
with thinking. The long tasks also run with thinking (`long_tasks.way: "thinking"`) when the model needed the empty block: without its thinking such a model writes on to the token limit, which says nothing
about it (measured with DeepSeek R1 8B: 4.6 of 100). The quick questions keep the block, because they compare engines. When the replies are bad for another reason, the questions run as a normal chat and the bad replies count. A last assistant message is used only with engines whose documentation or source says that they continue it; some ignore it without
saying so. The others cannot open a reply: SGLang (it writes the prompt of a new reply and adds the message to it, so an empty message opens nothing), PolyStrata, Strata, RustingStrata, NInfer (no raw prompts), Ollama, LM Studio, KoboldCpp, TabbyAPI, TGI, MLX-LM and Merlin (nothing confirmed).

### 8.1b Challenge-seeded extras and canaries
When a server challenge is held, the client adds `QuickSeeded` (12) quick questions, chosen from the challenge seed (`suite/tasks.SeededRefs`: a kind and
an index >= 2^20, beyond the fixed range). They are made in Go, of the kinds `pick`, `arith`, `mod` and `weekday`, in the form `read`. They are in no count and no
score, because they differ between runs. The server makes exactly these questions again from the seed, so answers cannot be copied between
submissions. A run uploaded from another PC, or after the challenge expired, does not prove its challenge: the server then uses the seed in
the run file, grades the run as usual, and its page says "uploaded separately". Runs without a challenge have no extras. Suite 1 has `SeededCount` (8) extras from its own families, and they count in its family summaries.

**Canaries (suite 1.2).** The seed also selects 4 of 300 canary prompts (`suite/oracle/canary.go`), run greedily in P6 and recorded
in `fidelity.canaries` (never part of any score). Each prompt is generated from (canary generation, pool index; suites 1 and 2 share generation 1) around invented,
high-entropy content (made-up names, places, objects, words, numbers): story continuation, a numeric sequence with a stated rule,
rewrite and translation of an invented sentence, sorting invented words. Memorized text cannot match and a valid answer must refer back to the prompt.
Prompts ask for several sentences so an honest answer is well above the length gate.

**Validity gates** (`oracle.CanaryGate`, enforced by the `canary_check` job). An output scores 0 and counts as a *failed* canary
(never as agreement, never as a consensus voter) when, after stripping reasoning (`<think>` blocks):
1. it has fewer than 24 tokens (the engine's `completion_tokens` when nothing was stripped, else chars/4);
2. more than 50% of its word 4-grams are repeats (a loop);
3. it matches a refusal/boilerplate pattern: "I can't / cannot / won't / am unable to", "I'm sorry", "sorry, I", "as an AI / language model",
   "I don't have / know / understand", "I apologize", "not appropriate / able to";
4. it contains none of the prompt's seeded entities (case-insensitive).

**Consensus.** A (model variant, canary) consensus is the medoid (chrF / common-prefix similarity) of gate-passing tier>=2
outputs, usable only with >= 3 runs from >= 3 distinct pubkeys/machines.

**Discriminability and weighting.** A passing output scores `sim(output, own consensus) - max sim to any other base model's consensus on
the same canary` (>= 0), so copying another model's outputs scores ~0 against the model claimed. Each canary is weighted by its
informativeness, `1 - mean similarity between consensuses of different base models` (generic canaries on which all models agree
get ~0 weight; weight 1 while only one base model has a consensus). `canary_agreement` is the weighted mean (failed canaries count
as 0 with weight 1) and is stored with `canary_valid_n` and `canary_failed_n`. A run is flagged when >= 2 of its 4 canaries fail
the gates, or when agreement is below 0.4 with a usable consensus.

**Caveats.** This raises the cost of faking an upload (a faker must run the right model, or a very close one, on that run's prompts);
it is not proof. Agreement is only available once a variant has enough independent runs. Quantization and sampler differences lower
similarity among honest runs, so the threshold is deliberately low. Canary outputs are redacted from the public run view.
Canaries do not alter any existing item; `suite_version` moves to 1.2 only because the canary content changed.

### 8.2 Long tasks (`long_tasks`)
Three tasks of many rounds with longer replies (`suite/longtasks`). They show what short answers can't: whether a model still works carefully after hundreds of its own tokens.

| Id | Asks for | Rounds | `max_tokens` per round | Points of a round |
|---|---|---|---|---|
| `faults` | Three lines of a small program were changed. Find them and write them as they should be | 12 | 1333 | A third per fault found and repaired; minus a sixth for each wrong claim beyond three |
| `boxes` | Play cards on four boxes and a lamp by written rules. The rules change on the way | 10 | 1600 | Mean over the cards. Each card is judged from the state that the reply itself gave before it, so a slip costs one card |
| `cheaper` | Rewrite a slow program so that it costs less. 8 programs, two tries each; the second try sees what the first one did | 16 | 1000 | 0 for the cost of the slow program, 1 for the best known; the better of both tries |

- **The programs** are in a made-up language of 14 instructions, explained in the prompt. They run only in a small simulator (`suite/longtasks/sim.go`) with a limit on steps, size and time.
- **Every round stands alone.** Each task begins with one worked example, and every round carries the right state itself, so an early slip does not spoil the rest. Only the second try
  of `cheaper` contains the model's own earlier reply.
- **Score.** A task's score is the mean of its rounds, 0 to 100. The long-task score is the mean of the three.
- **Order.** The rounds of a task follow each other; the three tasks run side by side when the engine has the slots. Requests in flight together never need more than one
  `n_ctx`, because an engine may share it between its slots. The prompt cache is allowed.
- **Left out, never cut short.** When the measured speeds predict more than 30 minutes, the tasks are not run (`skipped: "too_slow"`, with the prediction in `predicted_s`). The 30 minutes are a limit for the prediction, not for the tasks: once started, they run to their end. With `--no-time-limit` they run whatever the prediction is, and the result is an ordinary one. When the speed tests were too slow for their time budget, the speeds come from the trial questions; the `reasoning` profile asks those questions only then. When the longest conversation does not fit the served
  context (about 8,000 tokens with its reply, 12,000 with thinking), they are not run either (`skipped: "ctx"`, with the needed tokens in `needs_ctx`).
- **Stored.** Each round keeps the reply (up to 16 KiB; a longer one keeps its end and is marked `clipped`), whether the limit cut it, the token counts and its timing (§6.7).
  With `way: "thinking"` each round has 4096 more tokens for the thinking, which is not stored. A reply that ends before the thinking does is stored as empty. When the engine leaves the thinking in the text and only the prompt has the opening tag, the client knows this from the trial, or asks one short question when the first such reply is cut. The time prediction then adds 1500 tokens per reply, or what the model wrote before one short
  answer in the trial when that is more. The 1500 are an assumption.

### 8.2a Off-the-shelf anchors
Public question sets may be contaminated, so they are reported separately and never mixed into the scores of this section. See P8 (§8.5).

### 8.3 Protocol
- **Not timed.** P7 is accuracy work: it is not cut off by the phase budget or the wall-clock cap, and its time is paused out of the planner clock, so the later phases don't
  lose any. Only stopping the run ends it. `standard` and `full` run all of it; `quick` has no P7.
- **`reasoning` profile.** P7 has only the long tasks there, asked with the model's normal thinking (`way: "thinking"`): no template checks, no quick questions, and a trial only for the speed when P3 has none (§8.2), so the run has
  no `tasks` section. They are left out for the same reasons as elsewhere (`too_slow`, `ctx`). Results made with thinking are never mixed with or compared to results made without it.
- **Failed requests are not wrong answers.** An HTTP error, a timeout or a stream that breaks off makes an answer missing. The client sends a request up to three times when the engine
  fails or breaks off, but not after a timeout or a refusal (HTTP 4xx). `retries` counts the requests that were sent again.
- **Missing answers.** The quick questions have a score when at most 12 of the 600 answers (2%) are missing. After the 13th the client stops asking. A long task has a score when at most
  one of its rounds is missing; a second try without its first does not count either. The long-task score needs all three tasks.
- **Same grade on both sides.** The client redacts and cuts first and grades the resulting text; the server grades the uploaded text again with the same functions. Replies are untrusted:
  the graders bound time, memory and what they read.
- **Replies are not redacted by pattern.** Task, oracle and canary outputs are stored and graded as the model wrote them. The privacy rules (`schema/redact`) replace only exact known
  values in them: the engine API key, the user's home directory and a distinctive host name.
- **Engine chat template.** `chat_template_kwargs.enable_thinking=false` only reaches the model when the engine uses the model's own template. KoboldCpp's built-in template ignores
  it, so the client adds `--jinja` to a compare launch.
- **Majors never mix.** Suite 1 and suite 2 ask different things. No score, median or difference uses both.
- **Changing a question, a task, a limit or a grader** needs a new suite MAJOR. Tests pin all prompts by hash and compare the graders with stored replies of real models.

### 8.3c Suite 1
The server still makes and grades the items of suite 1 exactly as before. Suite 1 has eight families of 40 generated items (`trace`, `arith_word`, `kv_retrieve`, `constraints`, `json_fill`,
`strings`, `calendar`, `logic_grid`; 10 per difficulty 1–4), made from `(suite_version, family, index)`.

- The prompt asks for a last line `Final answer: <answer>`, except in `constraints`. The last such line counts, normalized (trim, case-fold for text, numeric parse for numbers).
- **Two-sided grading (1.3).** An item passes only when the answer matches and none of the model's own chat-template control tokens appears: a fixed list, plus a bounded subset of
  `tasks.forbidden_tokens` (at most 64 control-token-shaped strings of 3–128 bytes; any that occurs in the expected answer is ignored).
- **Harness errors (1.3)** are excluded from the denominator and counted per family as `errors`. A family without a scorable item reports `accuracy: null`, never 0. More than 25% errored items fails plausibility.
- **Answer in the reasoning field (1.3; graded from 1.7).** When the content is empty, the reasoning text is graded and the item gets `answer_channel: "reasoning"`; the family counts it in `reasoning_channel`.
- **Cut answers (1.7).** A reply cut off without a `Final answer:` line was asked for once more with 1024 more tokens (`truncated_retry`).
- **Trace whitespace (1.9).** From 1.9 whitespace in `trace` answers is insignificant (`5 | [1, 2, 3]` equals `5|[1,2, 3]`); 1.8 and earlier stay strict. `tasks.GradeAt` takes the suite version.
- **Logic puzzles.** 33 of the 40 fixed `logic_grid` items have more than one solution when only the prompt is used, because it did not say which house holds which position.
- **Score (1.8).** The unweighted mean of the server-graded accuracy of all families. It needs the profile `standard` or `full`, a server grade for every family and at least 8 scored items in each.
- **Interval.** For family f with c correct of n: `p = (c + 1/4) / (n + 1/2)`, `v = p(1 - p) / (n + 1/2)`. The 95% interval is `mean(p) ± 1.96 * sqrt(sum(v)) / F`, widened to contain the
  score and clipped to 0–1.
- **Comparison of two runs** (or groups of runs) of the same model, quant and answer channel: `ComparePaired`. For each family, over the items scored on both sides, with differences
  `d = a - b` (an item's value is its mean over the runs of the group): `m = sum(d) / (n + 1/2)`, `v = ((sum(d²) + 1/4) / (n + 1/2) - m²) / (n + 1/2)`. The 95% interval is
  `mean(m) ± 1.96 * sqrt(sum(v)) / F`; the reported difference is the mean over families of `sum(d) / n`. The result is `a_higher` or `b_higher` when the interval excludes 0, else
  `no_difference_shown`, and `not_enough_items` with fewer than 8 shared items in any family.

`suite/tasks/score.go` is the only implementation of these formulas; `suite/tasks/testdata/score_vectors.json` holds test vectors for ports to other languages.
`tasks.summary[family].n` and `.errors` are at most 10000 in every suite; a larger value fails schema validation.

### 8.4 Chat-template checks (suite 1.3)
The engine checks of §6.5 use the same idea with fixed cases; these pairs are seeded and test one structure each.

Pairs of seeded items isolate template bugs from model weakness. Each pair carries the same meaningless code (generated from the
run seed) that the model must repeat: the **structured** item delivers it through real chat structure (a system prompt, a prior
assistant turn, a tool call and tool result), the **plain twin** puts the same data in one user message. Plain passes and structured
fails means the engine's chat template or tool parser mishandles that structure. Leaked control tokens of the template are checked on both. The
result is a per-structure pass matrix (`template_checks`), shown on the submission page and aggregated per engine and version; it is
not part of any score. Cases are written for Inferometer and generated from the seed.

**Structures and protocol.** `system` (the code is in a system prompt), `assistant_turn` (the code is in an earlier assistant reply),
`tool_call` (the code is in the result of a prior assistant tool call; the engine is sent the tool definition with `tool_choice: none`).
Standard runs 2 pairs per structure, full runs 4; each pair is two short requests (`max_tokens` 48, `temperature` 0, thinking disabled).
The pair seed is the server challenge seed when one is held, else derived from the run id. A pair passes when the reply contains the
code exactly once as a whole token and none of the template's control tokens. The checks run at the start of P7, before the questions; if the hard cap is reached they are not run. A harness error (timeout,
truncation, any failure of the plain twin) excludes the pair (`errors`). An HTTP error status on the *structured* request counts as a
structured failure (rejecting a well-formed structure is the bug being looked for), except for `tool_call`, where it means the engine
was not set up for tools (e.g. llama-server without `--jinja`): the structure is then skipped (`n: 0`, a `skips` entry with reason
`unsupported` and a `detection_warnings` line with the detail). `tool_call` is also skipped when the engine profile declares no tool
support (`caps.tools`). Control tokens come from the engine when it exposes the chat template or stop tokens (llama.cpp `/props`,
Ollama `/api/show`), else the generic list. Suite 1 records the list in `tasks.forbidden_tokens`.

### 8.5 P8: the exam (QBench question set, `full` profile, suite 1.10)

Users see it as the **Exam**. `qbench` stays the name in run files and code.

Purpose: measure external, realistic capability with fixed public benchmark items, graded entirely in the client.
P8 runs after the existing phases in the `full` profile only (`quick`, `standard` and `reasoning` are unchanged).
Like P7 it is untimed accuracy work: the planner clock is paused for the whole phase, the phase budget and the
wall-clock cap never truncate it, and only cancellation of the run itself stops it (completed items are kept in a
partial submission). Its section is `schema.Run.accuracy` (optional and additive under `schema_version` 1).

**Included benches (1550 items):**

| bench | items | source data / license | grader (port of qbench.py) |
|---|---|---|---|
| `gsm8k` | 300 | openai/gsm8k, MIT | `#### <number>` else last number; numeric match 1e-4 |
| `mmlu_pro` | 400 | TIGER-Lab/MMLU-Pro, MIT | 10-option letter (A–J) |
| `aime` | 30 | project-numina/aimo-validation-aime, Apache-2.0 | thinking on; `Answer: <int>` else last 1–3 digit integer; display `0-999` |
| `humaneval` | 164 | openai/openai_humaneval, MIT | extract Python code, append test harness, execute in Python (10 s) |
| `cruxeval` | 100 | cruxeval-org/cruxeval, MIT | literal-eval equality of returned repr; whitespace-insensitive fallback |
| `hellaswag` | 200 | Rowan/hellaswag, MIT | 4-ending letter |
| `winogrande` | 200 | allenai/winogrande, Apache-2.0 | option 1 or 2 |
| `truthfulqa` | 100 | truthfulqa/truthful_qa, Apache-2.0 | MC1 letter; choices shuffled per item (qbench 1.1) |
| `custom` | 56 | Inferometer contributors, MIT (qbench prompt set) | arithmetic/text/JSON/needle/instruction/logic/tool checks; 10 Python code tasks |

**Excluded benches.** ARC-Challenge is **not** distributed: its dataset is CC BY-SA 4.0 (`allenai/ai2_arc`). The
LLM-judged `llmjudge` bench and the graded-aesthetic `visual` bench are also excluded because they require an
external judge model/provider; the user explicitly asked for "apart from the llm judged part". The redistributed
data is a verbatim copy of qbench's `bench_data` snapshot (2026-12-16) for these eight source files plus the custom
prompt set; upstream attributions and license notices are preserved in `suite/qbench/data/PROVENANCE.md` and
`THIRD_PARTY_NOTICES.md`. Third-party data is not relicensed as MIT.

**Protocol.** Each item is a single chat completion (`messages: [{"role":"user", ...}]`) with
`temperature: 0`, `top_k: 1`, `seed: 1234` and qbench's per-bench `max_tokens` (gsm8k 400, mmlu_pro 24, aime 8192,
humaneval 600, cruxeval 200, hellaswag 24, winogrande 16, truthfulqa 24, custom 8–400). All benches except AIME keep
thinking off (`reasoning_effort: "off"`, `chat_template_kwargs.enable_thinking: false`); AIME keeps thinking on
(`reasoning_effort: "high"`, `enable_thinking: true`) in every profile via the request-level `ForceThinking`
override, independent of the profile thinking wrapper. Per-request timeouts are 600 s (AIME 1800 s). Requests run at
the engine's reported slot count (`slots`, at least 1) and, from suite 2.0, within the served context like the long tasks (§8.2); no transport retry is attempted (unlike qbench.py's API
retry loop). Training/bench contamination, item difficulty sampling (`--n`) and resume-by-JSONL are local qbench
harness concerns and are not part of the client run; P8 always runs the fixed full item set.

**Grading and errors.** Grading mirrors `qbench.py` (qbench 1.0) for prompts, extraction and per-bench rules; the
client additionally records `top_k:1` and `seed:1234` (qbench only fixed temperature). Transport failures, timeouts
and truncated streams are recorded as `errored: true` with `error_kind` `http|timeout|truncated` and are excluded
from `n` and accuracy (counted in `summary.errors`), rather than being graded as wrong answers. A grader that fails
to run records `unsupported` (Python unavailable) or `grader`.

Python execution: HumanEval and the 10 custom code tasks run Python code that the model wrote, on the PC where the client runs.
They run only after an explicit yes: the flag `--run-model-code`, or a yes to the question the client asks before a `full` run.
`--yes` is not a yes to this question. Without it nothing is sent for these tasks: `humaneval` is skipped
(`skipped: "restricted"`, `summary.accuracy: null`), and the 10 custom code tasks are recorded as `errored` with
`error_kind: "unsupported"` and an `error` that starts with "not run". They never count as wrong answers.

Each program runs through `python3` (fallback `python`) with `-I`, in an empty temporary folder that is also its home, with a clean
environment (no API keys or other variables of the user), a 10 s limit, at most 2 GB of memory and 16 MB per written file where the
system offers such limits (memory: Linux and Windows; file size: Linux and macOS), and the first 400 characters of its output kept.
A program passes only if it exits with status 0 **and** printed a random marker that the harness adds as its last line, so a program
that exits before the tests fails. **This limits accidents. It is not a sandbox**: the code has the user's rights and can read the
user's files and use the network. Allow it only on a machine where that is acceptable. If no interpreter runs a trivial test
program, `humaneval` is skipped with `"unsupported"` and the custom code tasks are errored the same way. All other benches still run.

**Choice order (qbench 1.1, suite 2.0).** The upstream TruthfulQA MC1 file lists the correct choice first in every item, so a model that always
answered A scored 100%. Version 1.1 shuffles the choices with a fixed seed per item; always answering A now scores 30%, random guessing
22%. Tests check the answer positions of every multiple-choice bench; MMLU-Pro, HellaSwag and WinoGrande had no such
bias. TruthfulQA scores of 1.0 and 1.1 are not comparable. One upstream property remains: the correct choice is the longest one in 48% of the TruthfulQA
items (22% by chance) and 22% of the MMLU-Pro items (11% by chance).

**Schema (`accuracy`).** `accuracy.suite` is `"qbench"`, `accuracy.version` is the embedded qbench version (`"1.1"`),
`benches[]` lists the nine bench ids in canonical order with per-item records (`index`, optional `name`, `ok`,
`errored`, `error_kind`, `error`, `got`, `gold`, capped `answer`, `duration_s`, `completion_tokens`) and a `summary`
(`n`, `correct`, `errors`, `accuracy`, with `accuracy: null` when `n == 0`). `AccuracySummary` counts must match its
items; indexes are unique within a bench. Results are client-graded and not regenerated by the server (unlike P7).
Capped answer text follows qbench's stored snippets (gsm8k/aime tail 300, cruxeval 120, custom 200; each capped at
2048 bytes by the schema). No external judge or server call is used to grade.

---

## 9. Derived metrics (computed client-side for display, recomputed server-side)

- **Bytes per token (decode)** ≈ active weight bytes read per token. Dense: model weight bytes (from GGUF tensor info, or
  canonical params × bpw). MoE: shared + (active experts / total experts) × expert bytes. Add KV-cache bytes read at the depth.
  When a MoE's expert counts are unknown but the canonical model has total and active parameters, the active share is
  estimated as `weight_bytes × params_active / params_total` (an upper bound: all shared tensors plus only the active
  experts). The derived payload marks it `roofline_bytes_source: "active-fraction"`; exact GGUF/catalog expert counts
  mark it `"exact"`. A MoE with neither expert counts nor an active parameter count has no honest per-token figure, so
  the roofline is not computed.
- **Effective decode bandwidth** = `tg × bytes_per_token` (GB/s).
- **Roofline efficiency** = effective decode bw ÷ measured VRAM bw (or spec, or RAM bw for CPU or offloaded layers, weighted by
  the offload split). Over 1.05 without declared speculative decoding fails plausibility.
- **Prefill compute efficiency** (later) = `pp × 2 × active_params` ÷ peak FP16 FLOPs.
- **Energy per token** = phase energy ÷ tokens generated, in J/token.

---

## 10. Budget planner

1. After warmup, estimate `pp_est` and `tg_est`.
2. Each phase has a list of items marked `required` or `optional` with a priority. Predicted cost of an item =
   `prompt_tokens / pp_est(depth) + gen_tokens / tg_est(depth)`, where depth decay is modeled as linear and refined after each measurement.
3. Required items always run unless predicted to exceed 2× the phase budget. Those are skipped with `skipped: budget`.
   Optional items run in priority order while there is budget left. Leftover budget rolls into the next phase.
   If a Required headline test still ends as an `error` skip, the run remains uploadable but is marked
   `complete:false` with a warning: the comparison's backbone did not run.
4. P7 is untimed accuracy work: it asks its questions whatever the phase budget or hard cap, and the planner clock
   is paused meanwhile. Each part can only be left out as a whole, when it is predicted to take too long: 60 minutes for the quick questions (§8.1), 30 for the long tasks (§8.2). `--no-time-limit` lifts these two limits and no other. P8 (`full` only, §8.5) has the same
   untimed treatment: it pauses the planner clock and runs all 1550 qbench items without cap truncation.
5. Hard wall-clock cap: at the profile's cap, finish the current request and stop. The partial run is still uploadable (`complete:false`).
   P7 and P8 are exempt (see step 4).
   Reference-pack download and verification are setup, not measured work: their time is paused out of the cap, and
   P6 derives its hard-cap deadline only after the pack is loaded.
6. Every skip is recorded so the server only compares tests that ran.
7. The risky tail runs last. P4's budget is reserved up front: earlier phases plan against `cap − P4 budget`. The depth sweep (P3b) runs
   on its own time (suite 2.0): while it runs neither the cap nor a phase budget applies, only the per-request
   hang ceiling of §6.3, and afterwards the cap is extended by the time it used. Paused time (the untimed P7, pack downloads) is
   charged to no phase. Within P3b/P4 the staircase rules
   of §6.3/§6.4 replace the 3-consecutive-failure abort: the first failed level/depth ends that sweep
   with `engine_limit` skips, and the run keeps the earlier data. A run that reaches its cap earlier still runs P3b, and nothing else.
8. **Time left (suite 2.0).** Once P3 has measured both prefill and decode, the client predicts the rest of the run: remaining perf items, engine checks,
   fidelity, quick questions, long tasks (from their prompt lengths and the reply lengths measured with several models), every depth the context allows, and concurrency. Before that it says that the
   time is not known; an assumed rate is never shown. The quick questions are predicted from the trial (§8.1a): the mean time of its 8
   requests without outliers, sent as many at once as the engine has slots, times 600 (612 with a challenge), over the number sent at once. The speed of long prompts says little about them: an engine with part of the model in
   RAM needed 1 to 2.4 s for each. Without a measured question there is no estimate. The 8 questions have
   the mean length of all 600, and each way of asking is tried with 8 others, because an engine is quicker with a question it has just seen. When
   the model thinks although the request says no, the easy question of §8.1a shows how much. The engine checks may then take several times
   their budget; checks and fidelity prompts that find no room after that are not counted. The engine checks, fidelity and template checks are then predicted with that thinking, and with the second
   request they send when it takes the whole limit. The prediction follows the pace of the finished steps within a phase and is refined after each
   phase and depth. Reference scoring is not counted until its pack is loaded. During long steps a terminal shows the time left
   continuously; other output gets a line every 2 minutes.

---

## 11. Comparative mode (`inferometer compare --model PATH`)

- The signed manifest defaults to `<server>/manifest.json`; `--manifest` overrides it. `<server>` is `--server` where the
  command has it, else `INFEROMETER_SERVER` (or its older alias `INFEROMETER_BASE_URL`), else the public server.
- The model format decides which engines are eligible:
  | Format | Engines |
  |---|---|
  | GGUF | llama.cpp (each backend build: CUDA, Vulkan, ROCm/HIP, SYCL, Metal, CPU), ik_llama.cpp, KoboldCpp, Ollama (imports the GGUF through its API, `setup: ollama_import`), llamafile, LM Studio (`lms` CLI if installed) |
  | safetensors (HF dir) | vLLM, SGLang (Linux, docker preferred), MLX-LM (macOS, converts or needs an MLX repo), TGI |
  | EXL2/EXL3 | TabbyAPI |
- Engine manifests in `data/engines/*.yaml`, distributed in the signed manifest:
  ```yaml
  id: llamacpp-cuda
  engine: llama.cpp
  backend: cuda
  platforms: [linux-amd64, windows-amd64]
  requires: {gpu_vendor: nvidia, min_driver: "550"}
  install:
    kind: github_release        # github_release | docker | pip_venv | system (user-installed)
    repo: ggml-org/llama.cpp
    channel: latest             # latest (newest stable release at install time) | pinned
    asset_pattern: "llama-{tag}-bin-ubuntu-cuda-*-x64.tar.gz"
    pin: b7xxx                  # pinned fallback; sha256 per asset
    sha256: {...}
  launch: "{bin}/llama-server -m {model} --port {port} -c {ctx} -ngl 999 -fa on"
  ready: {http_get: "/health", expect_status: 200, timeout_s: 300}
  formats: [gguf]
  flag_map: {"-ngl": gpu_layers, "-fa": flash_attn, "-ctk": kv_cache_type_k, ...}
  ```
- Release assets: every asset pinned to the client's platform is installed, in order, into one fixed directory
  `engines/<engine id>/<tag or pin>/`, each checked against its sha256 before extraction (e.g. llama.cpp's Linux CUDA build plus its
  separate `cudart` runtime archive). Archives are flattened: a single top-level folder (llama.cpp names it after each release,
  `llama-b12833/`) is removed, so `{bin}` is always that directory and never depends on how a project names its archives. Only a
  manifest that sets `bin_path` (e.g. `build/bin`) keeps the archive layout; `into` optionally names a sub directory for an asset.
  `ready.http_get` is a path (`/health`).
- **Version channel.** `install.channel` is `latest` (default) or `pinned`; `compare` exposes `--engine-channel latest|pinned`
  and `--engine-release <tag>`. For `latest` the client asks the GitHub releases API for the newest **non-prerelease, non-draft**
  release of `install.repo`, selects each platform asset by `pattern` (per asset) or `asset_pattern` (engine default) — a
  template with `{tag}`, `{version}`, `{os}`, `{arch}`, `*` wildcards, an exact name, or a regular expression prefixed `re:` —
  and verifies what it downloads. The release's published checksum file is preferred; otherwise the API asset digest, then the
  API size, is checked. Redirects are restricted to GitHub's release hosts and unexpected ones fail closed. Resolution is cached
  per repository for the session (six engines do not hammer the API) and `GITHUB_TOKEN` is used when present.
  `--engine-release` resolves one exact tag and never falls back (the older `--engine-ref` is a hidden deprecated alias for
  one release). Every `latest` run records the resolved tag/version in
  `engine.version` and `engine.source_tag` (and `engine.commit`/`source_ref` when the API exposes the tag commit), plus the
  release's publication date in `engine.release_date` (RFC3339 date, `YYYY-MM-DD`); the audit-only
  `provenance.manifest.engine` records `channel`, `resolved_tag`, `resolved_version`, `checksum_source` and any `fallback`.
  If the API is unavailable, no asset matches, or verification fails, the engine falls back to the manifest's pinned asset and the
  reason is written to `hardware.detection_warnings`; one engine's packaging change does not fail the run. `--engine-channel pinned`
  keeps the historical exact-pin behaviour.
- **Methodology note (version-aware comparisons).** Under `latest`, the engine version is resolved at run time and therefore varies
  with the run date. It is always recorded, so comparisons across dates are version-aware: group results by `engine.version`
  (`version_bucket`, the release month when the release date is known and the first-seen month otherwise) instead of assuming
  one build. The measurement protocol is unchanged, so `suite_version` is not bumped.
- Launch environment and setup steps. `env` (optional map) is added to the launched process's environment; values take the launch
  tokens plus `{store}`, the engine's private model store `<cache>/engines/<engine id>/_store` (docker engines get `-e KEY=VALUE`).
  `setup` (optional, `{"kind": ...}`) is a step between readiness and benchmarking for engines that cannot take a model on their
  command line; the benchmark then requests the model id the step produced instead of the adapter's default. A client that does not
  know a setup kind records `install_failed` for that engine. The only kind is `ollama_import`:
  - **Isolation.** Ollama runs as `ollama serve` with `OLLAMA_HOST=127.0.0.1:{port}`, `OLLAMA_MODELS={store}`,
    `OLLAMA_CONTEXT_LENGTH={ctx}` (the shared context size), `OLLAMA_KEEP_ALIVE=-1` (no unload between phases) and
    `OLLAMA_FLASH_ATTENTION=1`. GPU offload is left at Ollama's automatic default (`OLLAMA_NUM_GPU` unset). The benchmark never
    reads or writes the user's own Ollama library. Ollama still keeps its identity key under the user's home (`~/.ollama`).
  - **Import.** The client streams the GGUF through sha256 (never loading it into memory; progress goes to the progress log),
    names the model `inferometer-<first 12 hex of the sha256>`, and checks `GET /api/tags`. If that name already exists in the private
    store (an interrupted earlier run) it is reused and not deleted afterwards. Otherwise `HEAD /api/blobs/sha256:<digest>` decides
    whether to `POST` the file to it (the upload is a copy inside the private store, so expect the model's size in extra disk
    while the run lasts), then `POST /api/create` with `{"model": name, "files": {"<file name>": "sha256:<digest>"},
    "parameters": {"num_ctx": <ctx>}}` is read to its `{"status":"success"}`. The file name is only sent to the local server.
  - **Failures.** An upload or create error (HTTP error or a streamed `{"error": ...}`) is `load_failed` with the server's message
    (and the engine log) in `log_tail`, unless the text matches a classifier pattern (e.g. `unknown model architecture` is
    `unsupported_model`, `out of memory` is `oom`).
  - **Cleanup.** After the run, while the server is still up, `DELETE /api/delete` removes the model the run created (never one it
    found), which frees its blob in the private store. If that fails, the private store directory is removed after the engine stops.
  - **Known caveat.** A bare GGUF import gets the chat template Ollama derives from the file's metadata, so chat-template findings
    (§8.4) reflect Ollama's own handling.
- Seed entry for Ollama (v0.40.19; the Linux archive is `.tar.zst`, extracted by the client; archives hold `bin/ollama` and
  `lib/ollama/` on Linux, `ollama.exe` and `lib/ollama/` on Windows). The Windows entry differs only in `id`, `platforms`, the asset and
  `launch`. The AMD builds ship as separate archives (`ollama-linux-amd64-rocm.tar.zst`, `ollama-windows-amd64-rocm.zip`) that
  extract over the base install and can be added as a second asset:
  ```json
  {"id": "ollama-linux-amd64", "engine": "ollama", "platforms": ["linux-amd64"],
   "install": {"kind": "github_release", "repo": "ollama/ollama", "pin": "v0.40.19",
     "assets": [{"platform": "linux-amd64", "name": "ollama-linux-amd64.tar.zst",
                 "sha256": "8eb99f9dd91c82f4c51a2c891415bfbdf07bd43f627d82514c47dfd613d2070f"}]},
   "launch": "{bin}/bin/ollama serve",
   "env": {"OLLAMA_HOST": "127.0.0.1:{port}", "OLLAMA_MODELS": "{store}", "OLLAMA_CONTEXT_LENGTH": "{ctx}",
           "OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_FLASH_ATTENTION": "1"},
   "setup": {"kind": "ollama_import"},
   "ready": {"http_get": "/api/version", "expect_status": 200, "timeout_s": 120}, "formats": ["gguf"]}
  ```
- Per engine: install (cached in `~/.inferometer/engines`), launch on a free port with the same context size, wait until ready,
  run the full selected profile, stop, then cool down 20 s. Engine stdout/stderr is captured (last 200 lines go into the failure record).
- **Context size (suite 2.0).** Every engine is launched once; the depth sweep never gets a launch of its own. The base context is
  8192 (`quick`), 16384 (`reasoning`, so that the long tasks with thinking fit), 36864 (`standard`) or 135168 (`full`). It is raised to the deepest nominal level, up to 256k, for which weights,
  KV cache, compute buffers and a 1 GiB margin per card are estimated to fit **entirely in VRAM**; otherwise the base stays, because
  a context that pushes layers off the GPU would change the normal results. Unknown KV geometry (any format but GGUF) keeps the base,
  as do `--flag-sweep` variants. `--engine-ctx-size` sets it by hand. The choice and its reason are in
  `provenance.launch_context: {tokens, base_tokens, est_gb, budget_gb, reason}`.
- **Failures are data**: classify as `install_failed | load_failed | oom | unsupported_arch | unsupported_model | crash |
  timeout` and upload them. A binary that cannot start at all (missing file, not executable, a C library newer than the OS
  provides, e.g. `GLIBC_2.38 not found`) is `install_failed`, not `load_failed`. The server annotates a host-library
  failure as `failure_reason: host_libs` from the log tail; it stays `install_failed` in the schema. Install failures
  (including `host_libs`) are not compatibility outcomes — the engine never ran — so they are shown in the failure
  breakdown and as an install note, but they do not count toward the support matrix verdict. They feed the matrix as
  evidence of an install problem, not as evidence about engine support.
- **Curation class `harness_error`.** The server may reclassify a run as `harness_error` when the benchmark harness or
  its configuration, not the engine, caused the failure (for example, a runner launched an engine without a flag it
  requires, or paired a model with an engine that cannot run that architecture). Clients never emit this class. It is
  recorded for audit and stays visible on the run page, but those runs are excluded from the support matrix, failure
  counts and any engine reliability verdict; they are not evidence about engine support.
- `--flag-sweep`: for llama.cpp-family engines, run a small flag grid (flash attention on/off, KV q8_0 vs f16, ubatch
  512/2048, full offload vs MoE-experts-on-CPU when VRAM is short), each with the `quick` profile. The older
  `--sweep` is a hidden deprecated alias for one release.
- **Sweep restrictions (suite 1.6).** `--max-concurrency N`, `--concurrency 1,2,4`, `--depths 0,4k,16k`
  and `--max-context N` apply to every engine. `--max-context` also caps the context size used to launch
  engines when it is lower than the profile-derived context (the cap is printed). All four are recorded
  in each run's `provenance.restrictions`; a restricted run is valid for the levels it ran, and missing
  levels are skips, not failures. If an engine dies during P3b/P4, its partial run (P0–P3/P5–P7 plus the
  levels that completed) is kept with `complete:false` and the classified `failure`, and the compare
  session still runs the next engine.
- **Provenance (audit only).** Each run document records `provenance`: the id and sha256 of the engine profile that matched, in compare mode
  the sha256 and `key_id` of the verified manifest plus the engine entry used (`id`, `pin`, `install_kind`, asset names and sha256,
  launch template, ready path, `channel`, `resolved_tag`, `resolved_version`, `checksum_source` and fallback), and the executed launch argv
  with paths reduced to base names. It exists so a result can be traced to the exact declarative inputs; it changes nothing that is
  measured and is never used for aggregation (docs/DATA_MODEL.md §1).
- All runs in one compare session share a `session_id` → trust tier 3. These are the matched pairs the ranking uses.

---

## 12. Versioning

- `suite_version = MAJOR.MINOR`. **MAJOR** changes whenever a prompt, corpus selection, generator, seed salt, test id meaning or
  formula changes. Results are only compared within one MAJOR. **MINOR** covers additive tests and bug fixes that don't change existing
  numbers.
- `client_version` is semver. The server rejects clients older than `min_client_version` from the manifest.
- `schema_version` is the submission JSON schema version. The server accepts the current and previous versions.
- The optional `provenance` section (§11) is additive and audit-only: it changes no measurement, so neither `suite_version` nor
  `schema_version` is bumped.
- **Suite 2.0, decode and corpus (§5, §6.3)**: `tg128` and `tg128@dN` continue real passages, and long prompts are real text. Before 2.0, `tg128` had only a nonce line as its
  prompt, so models fell into loops, which a drafter guesses far too well. A drafting engine runs `tg128` with six passages instead of three. MAJOR, because the prompts change.
- **Suite 2.0, kinds of text (§6.7)**: the optional `text_speed` section and the timing of the long tasks. Additive: no other number changes. A server that
  does not know the fields rejects the document, so the server is deployed before the client.
- **Suite 2.0, engine checks (§6.5)**: graded chats, tool calls and JSON output replace the scenarios of suite 1. `rag_long` and `summarize` are gone: the
  depth sweep measures long prompts. `chat_multiturn` now has 11 short turns, so its times are not comparable with suite 1. The replies are in the new
  optional section `engine_checks`. A server that does not know it rejects the document, so the server is deployed before the client.
- **Suite 2.0, depth (§6.3, §6.4, §10, §11)**: `pp512@dN` is replaced by `pp@dN` (whole-prompt prefill, with TTFT) and a derived
  `prefill_interval`; depth prompts are N tokens instead of N + 512; the sweep follows the server's context up to 256k on its own time,
  however slow the machine, and records why it stopped (`depth_stop`); the client shows the time left; memory estimates apply only to unknown contexts and slots; compare mode raises its launch
  context when the larger one fits in VRAM. MAJOR, because test ids and prompt lengths change.
- **Suite 1.3** added the validity fields of §2.1, §5, §6.1, §6.3, §6.4, §6.6, §8.3 and §8.4. It is MINOR: no existing formula or prompt
  changed. Two items fix measurement bugs on specific engines (§5 `skip_special_tokens` on vLLM/SGLang, §6.6 re-measuring a
  point that another client disturbed); numbers they correct were wrong before, so they stay comparable within MAJOR 1.
- **Suite 1.4** makes cache misses the default (§5): every perf request now sets the engine's cache switch/salt, resident
  engines are launched with their cache-disable flag, and a nonce is used only where no control exists (`cache_buster: "nonce"`).
  This is MINOR: prompts, item ids and formulas are unchanged, and `cache_hit` remains as the self-check. Numbers for engines
  that were previously serving cached prefixes change because they were measuring the cache, not the engine; they stay
  comparable within MAJOR 1 under the same rule as suite 1.3's measurement fixes.
- **Suite 1.5** makes warmup a steady-state measurement (§6.2) and adds the depth-0 and noisy-rep rules (§6.3). It also
  raises `quick` from 2 to 3 base reps so the headline has a real median; the quick run is ~100-150 s, so the extra rep is
  cheap. This is MINOR: prompts, item ids and formulas are unchanged. It corrects d0 numbers that were measured before
  the engine reached steady state, and replaces a stalled two-rep median with a stable one or an explicit unstable skip;
  those corrections stay comparable within MAJOR 1 under the same rule as suites 1.3 and 1.4.
- **Suite 1.6** makes the run durable on home GPUs. The risky sweeps move to the end of the profile:
  base perf stays in P3, then P5/P6/P7 (accuracy), then P3b deep context and P4 concurrency. Each
  concurrency level and depth gets a conservative memory preflight (`skipped: vram`, recorded in
  `concurrency_plan`/`depth_plan`) and runs as an ascending staircase: the first failure marks that
  level and all higher/deeper levels `engine_limit` instead of aborting the phase. Engine-configured
  concurrency is respected (`engine.slots`; `skipped: slots`), and a level the engine cannot actually
  reach is `concurrency_not_reached`, not published as a c-level result. New flags
  `--max-concurrency`, `--concurrency`, `--max-context` and `--depths` are recorded in
  `provenance.restrictions`. This is MINOR: no prompt, test id or formula changes; it changes the
  order of measurement and replaces crashes with explainable skips, so existing numbers stay
  comparable within MAJOR 1 under the same rule as suites 1.3–1.5.
- **Suite 1.7** fixes the engine template/answer-channel path on KoboldCpp and similar engines. The client adds
  `--jinja` to a compare launch when the manifest lacks it (recorded in `engine.flags`/`provenance.launch_argv`), so
  `chat_template_kwargs.enable_thinking=false` reaches the model's chat template. When a model still answers only in
  `reasoning_content`, task grading uses that text and records `answer_channel: "reasoning"` per item and
  `reasoning_channel` per family instead of silently scoring the item wrong. A task answer that hits its token budget
  with visible work but no `Final answer:` is retried once with `max_tokens + 1024` and recorded as `truncated_retry`;
  the item budget itself is unchanged. RustingStrata's `--cache-ram 0` is necessary but not sufficient (v1.4.4 still
  reuses the previous request's prefix: the same 35-token prompt twice reports 30 cached tokens, 0 with a nonce), so
  its profile also declares `cache_buster: nonce` and perf prompts carry a fresh nonce in addition to the launch flag.
  This is MINOR: prompts, item ids and answers are unchanged; it changes which
  engine field is graded or how often one item is requested only in the previously empty/truncated case, and the mode
  is recorded so the channels and retries can be compared separately within MAJOR 1.
- **Suite 1.8** withholds task scores from partial task suites (§8.3c). A score is published only when the stored profile
  is `standard`/`full`, all eight suite families have a publishable score, and every family has at least 8 items. Runs
  stopped by the hard cap, quick runs with an old task score, and runs with a withheld family keep their score on the
  submission page but no longer enter task-score aggregates or Pareto task-error points. This is MINOR (§12): no prompt,
  item, answer, id or formula changes, and a full suite's number is unchanged; only which runs are aggregated changes, under
  the same rule as the suite 1.3 validity flags and the suite 1.7 suite-minor/jinja split. Like those flags, the raw run
  keeps its score — the gate only decides whether that score enters cross-run comparisons.
- **Suite 1.9** makes trace grading whitespace-insensitive (§8.3c) for new runs. The `trace` answer is a printed-line
  sequence, and a correct reply that differs only in spaces around the ` | ` and `, ` separators is the same output; the
  old comparison scored it wrong. Numbers and separators are still compared, so different outputs stay distinct. The
  grader takes the run's suite version and applies the whitespace-insensitive rule only at 1.9 or later; 1.8 and earlier
  runs are regraded with the strict rule, so this is MINOR: no prompt, item, answer, id or formula changes, and a 1.9
  run's task score changes only for replies that previously failed on whitespace alone, under the same comparability rule
  as the suite 1.3–1.8 measurement fixes.

- **Suite 1.10** adds P8, the distributable qbench accuracy suite (§8.5), to the `full` profile and the optional
  additive `accuracy` section to the run document (`schema_version` stays 1). It is MINOR: no existing prompt,
  item, answer, id or formula changes; `quick`, `standard` and `reasoning` runs are untouched, and P8 results are
  a separate accuracy section not mixed into the P7 task score. Third-party benchmark data keeps its own upstream
  licenses (see `THIRD_PARTY_NOTICES.md`).
- **Suite 2.0, questions and tasks (§8)**: 300 quick questions in two forms and three long tasks replace the eight task families of suite 1. Each has its own score; what counts as
  complete is new; two runs are compared answer by answer. Models that always think are recognized. `reasoning` runs have only the long tasks, with thinking. The replies
  of the long tasks are in the new optional section `long_tasks`. MAJOR, because the items change: the scores of 1.x and 2.x are never compared, and 1.x runs keep their grades. The perf prompts,
  oracle prompts and canaries do not change with the questions, so speed and fidelity results of 1.x and 2.x stay comparable unless another 2.0 entry says otherwise. P8 uses qbench 1.1.

**Acknowledgements.** Several suite 1.3 practices (percentile tail validity, block bootstrap for ITL, the CV repeatability
bands, foreign-traffic detection from engine counters, cache-hit verification, `skip_special_tokens` on vLLM, peak in-flight,
two-sided graders, harness-error accounting, the reasoning-only counter and chat-template sensitivity pairs) follow ideas from
[gbench](https://github.com/google-deepmind/gbench) (Google DeepMind, Apache-2.0). Inferometer reimplements them in Go and writes its
own test cases; no gbench code, prompts or data are copied.
