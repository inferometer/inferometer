# Engine profiles

One YAML file per engine. The top-level keys (id, engine, backends, flag_map, ...) feed the catalog and flag
normalization (BENCHMARK_SPEC §2.4). The optional `api:` section is a **declarative client profile**: the client
registers one adapter per profile (name = `engine`), so supporting a new OpenAI-compatible engine is a YAML file
(and later a signed-manifest update), not Go code. Engines that need a native API stay in Go
(`client/internal/adapters/ollama.go`, `vllm.go`). The built-in fallback `generic` is a Go-literal profile.
Schema types: `data/catalog.go` (`API`); validation: `data/validate.go` (`validateAPI`).

Every canonical name used in `flag_map`, `negations`, `fixed` and `env_map` needs an entry in `../settings.yaml` with its
plain-language label; `make test` fails without it. The website shows launch settings under those names. `ignore` keeps a flag
out of `engine.flags`; a flag that is in both `ignore` and `flag_map` (such as `--lora`) still shows as a launch setting, without
its value.

`drafting` says what the engine does without a drafting setting (BENCHMARK_SPEC §6.7): `default: "off"`, or `"depends"` when a model, pack
or saved setting can bring a drafter. `off_when` lists sets of settings that together turn drafting off, `hidden_by` flags that load
settings from a file, `source` where it was read. It is about the engine, not about what the model could do elsewhere.

Mark anything not checked against a real server with `# verify`.

## JSON paths
Dot keys with optional index: `engine.version`, `data[0].id`, `data[*].id` (all elements). `""` = document root.

## `api:`
```yaml
api:
  detected_by: "GET /health service"     # evidence string
  logprob_semantics: raw|post_sampling|unknown
  anthropic_messages_path: /v1/messages  # informational
  detect:
    combine: max|sum                     # default max
    cap: 95                              # default 100
    rules:                               # GET path; matches on 2xx JSON and all `when` conditions (AND)
      - {get: /props, when: [{path: total_slots, gt: 0}], score: 20}
      - {get: /health, when: [{path: service, regex: '(?i)strata'}], deny: true}   # deny: whole score becomes 0
```
Condition operators: `exists` (bool), `equals` (case-insensitive), `regex`, `gt`, `nonempty`. With `[*]` any element may satisfy.
Look-alikes: the look-alike engine's profile (e.g. llama.cpp) carries a `deny` rule for the impostor's identifier.

```yaml
  probe:
    set_model: true          # use served_ids[0] as request model when none configured
    sources:                 # GET endpoints, fetched in order
      - {name: props, get: /props, required: true}        # required: failure aborts Probe
      - {name: health, get: /health, liveness_key: health_error}   # body ignored; failure -> evidence.raw[key]
      - name: models
        get: /api/v0/models
        select: {path: data, skip: [{path: type, equals: embeddings}], prefer: [{path: state, equals: loaded}], id_path: id}
    request_if: {source: models, when: [...]}   # send a 1-token completion in Probe (learns `runtime`)
    fields:                  # each field = ordered candidates; first that yields a value wins
      version: [{from: props, path: build_info, regex: '(b?\d+)\s*-', group: 1}, {from: props, path: build_info}]
```
Candidate keys: `from` (source name, or `runtime`), `path`, `value` (constant), `regex`+`group`, `strip_prefix`,
`basename`, `map: [{match, value}]` (first match; none = no value), `min` (numbers, clamp up), `gt` (number -> bool).
`spec_decoding` candidates say "drafting" with any value that is not empty, zero, null, `none`, `off` or false. Such a value says "not
drafting" only with `definite: true`, for a field that tells whether a drafter is loaded; a counter at 0 says nothing.
A source with `format: prometheus` (GET /metrics) is read as `values.<metric>` and `labels.<metric>.<label>`.
Fields: `engine_name, version, commit, backend, n_ctx, slots, spec_decoding, model_file` (basename only), `hf_repo`,
`model_ref` (hf_repo if `org/name`, else file basename), `served_ids` (all candidates collected), `lmstudio_quant`,
`gguf_arch/gguf_file_type/gguf_context_length`, `raw: {key: [candidates]}`, `raw_copy: [{from, path, keys}]`.

```yaml
  endpoints:
    chat_prefix: /v1          # {prefix}/chat/completions, {prefix}/completions
    raw_completions: true     # false: raw prompts are sent as one user chat turn
    tokenize: {path: /tokenize, body: {content: "$text", add_special: false}, count_paths: [tokens]}
    apply_template: /apply-template   # optional: POST {messages, chat_template_kwargs} -> {prompt}; needs raw_completions
```
`apply_template` lets the client open the reply of a model that always thinks (SPEC §8.1a). `knobs.assistant_prefill` alone does not.
Tokenize body is a template (`$text`, `$model`; a key with an empty variable is dropped). `count_paths`: first path that is a
number > 0 or an array (its length).

```yaml
  knobs:                      # JSON templates merged over the OpenAI body when the request asks for the feature
    disable_thinking: {reasoning_effort: none, chat_template_kwargs: {enable_thinking: false}}
    no_cache: {cache_prompt: false}                     # request-body cache switch (llama.cpp family, KoboldCpp)
    ignore_eos: {ignore_eos: true}
    min_tokens: {min_tokens: "$min_tokens"}
    keep_special_tokens: {skip_special_tokens: false}   # perf requests (SPEC §5): vLLM/SGLang special tokens after EOS under ignore_eos
    cache_salt: {cache_salt: "$cache_salt"}             # per-request prefix-cache salt (vLLM, SGLang)
    logprobs: {n_probs: "$top_logprobs"}        # extra to the standard OpenAI logprobs/top_logprobs
    prompt_logprobs: {prompt_logprobs: "$prompt_logprobs"}
    thinking_always_on: possible                # informational: the knob only lowers effort
  # For engines with no per-request switch. "launch" means the benchmark must be started with these flags;
  # "none" is derived when there are no cache knobs, and the runner then adds a per-request nonce.
  cache_control: launch
  cache_disable_args: ["--conversation-cache-slots", "0", "--prompt-cache", "0"]
  # Extra per-request fallback even when cache_control is set: "nonce" prepends a fresh nonce to every
  # perf prompt (RustingStrata's launch flag is necessary but not sufficient).
  cache_buster: nonce
  # Launch arguments the client appends to a compare launch when the manifest template lacks them
  # (e.g. --jinja so the model's chat template is used and enable_thinking=false is honoured).
  required_launch_args: ["--jinja"]
  timings: {format: llama_cpp_timings}          # none | llama_cpp_timings | lmstudio_stats | koboldcpp_perf(+endpoint)
                                                # llama_cpp_timings also reads timings.cache_n as the request's cached prompt tokens
  load:                                         # suite 1.3 (SPEC §6.4, §6.6): engine busy counters; absent = "unavailable"
    format: prometheus                          # prometheus (/metrics) | llamacpp (/slots busy slots, plus /metrics when on)
    running: ["engine:num_running_reqs"]        # gauges, summed
    waiting: ["engine:num_queue_reqs"]
    requests: ["engine:request_success_total"]  # monotonic finished-request counters, summed
    tokens: ["engine:generation_tokens_total"]  # monotonic generated-token counters (used when there is no request counter)
  runtime: {chunk_field: runtime, name_path: name, version_path: version}   # wrapped runtime reported in chunks
  wrapper_chain: [{name: lmstudio}, {from_runtime: true}]   # outermost first
  control_tokens: {get: /props, template_paths: [chat_template], token_paths: [bos_token, eos_token]}   # chat-template control tokens (SPEC §8.3)
  caps: {logprobs: true, echo: false, json_schema: true, tools: false, max_slots: 0}   # tools: tool-call chat messages work (SPEC §8.4)
```
Capabilities derived: `RawCompletions`, `Tokenize`, `NativeTimings`, and IgnoreEOS/MinTokens/CachePromptToggle/PromptLogprobs
(present knob = supported). Cache control is derived from `knobs.no_cache` (toggle), `knobs.cache_salt` (salt), or an explicit
`cache_control` (`launch`/`none`); absent means `none`, so the runner adds a nonce and records `cache_buster: "nonce"`.

The OpenAI body always includes `chat_template_kwargs.enable_thinking=false` for
DisableThinking; knobs add or override. New timing formats: add a parser in `client/internal/adapters/timings.go` and the enum
in `validate.go`. Sources are plain GET JSON; anything stateful or non-JSON needs a Go adapter.
