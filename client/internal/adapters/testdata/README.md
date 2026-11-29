# Adapter fixtures

Hand-written from knowledge of each engine's API, NOT recorded from real engines. Shapes marked (?) are uncertain
and must be verified against a real engine before relying on them.

- llamacpp/props.json: /props shape (default_generation_settings.n_ctx, total_slots, model_path, build_info). Newer
  builds nest more fields (modalities, etc.). build_info carries no backend on most builds (?).
- llamacpp/chat_stream.sse: `timings` appears on the finish chunk and on the usage chunk (?); native /completion
  puts the same object top-level (completion_native.json).
- ollama/*: /api/ps `context_length` exists only on recent versions (?). /api/show has no digest; digest comes from
  /api/tags or /api/ps. Native `logprobs` in /api/chat (>= 0.12.11) is untested (?).
- vllm/completions_stream.sse: streaming `prompt_logprobs` inside the first choice is (?) -- vLLM returns it
  reliably in non-streaming; streaming placement is unverified. cache_config_info label set (?).
- lmstudio/chat_stream.sse: `stats`/`runtime` in the final streamed chunk is (?); documented for non-streaming.
- sglang/*: /get_server_info key names vary across versions (?).
- koboldcpp/*: /api/extra/perf field names (?); /api/v1/config/max_context_length shape.
- tabbyapi/*: /v1/model `parameters` keys (?).
- vllm/metrics_load.txt, sglang/metrics.txt, llamacpp/metrics.txt, llamacpp/slots*.json (suite 1.3 load counters):
  metric names follow each engine's documented exporter but are (?) across versions; the client treats an absent
  metric as "unavailable", never as zero. llamacpp/slots_old.json is the pre-`is_processing` `state` shape.
- vllm/completions_cached.sse: `usage.prompt_tokens_details.cached_tokens` is only sent with
  --enable-prompt-tokens-details on vLLM (?).
