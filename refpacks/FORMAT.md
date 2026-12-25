# Reference pack format, version 1

A pack is the ground truth for one **base model** (never per quant): greedy continuations of the 24 oracle *raw*
prompts from the official weights in the reference engine, with the top-20 logprobs at every position
(BENCHMARK_SPEC §7.2, ARCHITECTURE §4.6). File name: `<slug>@<n>.json.zst` (zstd-compressed UTF-8 JSON, ~1–5 MB).
The manifest lists each pack by `pack` id `<slug>@<n>` with the sha256 of the **file bytes**; clients verify it on download.

```jsonc
{
  "format_version": 1,                 // bump on any incompatible change; clients reject unknown versions
  "pack": "qwen3-0.6b@1",              // <slug>@<n>, or file:<sha256>@<n> for kind=file; reported in Fidelity.Reference.pack
  "kind": "base",                      // "base" (default if absent) | "file"; SPEC 7.4 "Two kinds of reference pack"
  // kind=file only: "file_sha256": "<sha256 of the quantized file>", reference_engine "llamacpp-cpu" (FP32 accumulation, n_probs 20)
  "base_model": {"slug": "qwen3-0.6b", "hf_repo": "Qwen/Qwen3-0.6B",
                 "hf_revision": "<40-hex commit sha>", "dtype": "float32"},
  "reference_engine": "transformers",  // "transformers" | "llamacpp-cpu" (fallback, ARCHITECTURE §4.6)
  "transformers_version": "...", "torch_version": "...",
  "suite_major": 1,                    // oracle prompt set major version (SPEC §12); prompt_sha256 pins each prompt
  "created_at": "2026-11-28T00:00:00Z",
  "tokenizer_id": "Qwen/Qwen3-0.6B",
  "top_k": 20, "max_new_tokens": 128,
  "build": {"threads": 8, "device": "cpu", ...},   // informational; free-form
  "content_sha256": "<hex>",           // integrity of tokens, see below
  "prompts": [                         // 24 entries, o01..o24
    {"id": "o01",
     "prompt_sha256": "<sha256 of the raw prompt, UTF-8>",
     "text": "<decoded continuation = concatenation of the position pieces>",
     "positions": [                    // up to 128; fewer if EOS was produced (EOS itself is not included)
       {"id": 1234,                    // greedy token id
        "t": " he",                    // piece: incremental decode (see below)
        "top": [[" he", -0.31], [" she", -2.4], ...]}   // top-20 [token string, logprob], descending
     ]}
  ]
}
```

## Semantics
- **Logprobs** are `log_softmax` of the raw, unprocessed logits (temperature 1, no penalties, no top-k/p), computed in float64
  from the model's logits. The builder asserts the greedy token is the raw argmax.
- **Token strings** in `top` are `tokenizer.decode([id])` with no cleanup. Clients compare strings after mapping U+2581 to a space.
- **Pieces (`t`)** are incremental decodes: `decode(ids[:j+1])` minus `decode(ids[:j])`, where a trailing U+FFFD (partial UTF-8) is
  held back. A token that ends mid-character has piece `""`; the token completing it carries the whole character. Concatenating
  pieces gives `text` exactly, so byte offsets into prompt+text are well defined for alignment.
- **Generation** is batched over all 24 prompts with left padding and an attention mask, eager attention, fixed thread count,
  `torch.use_deterministic_algorithms(True)`. Batch composition is part of the recipe: builders must not change it.
- **Prompt text** is the raw oracle prompt with the tokenizer's default special-token handling (BOS added if the tokenizer adds one).

## Integrity
- `content_sha256` = sha256 over, for each prompt in file order: `id` NUL, then per position `decimal(token id)` NUL `piece` NUL, and a
  `"\n"` after each prompt. Logprobs are excluded (float text differs across languages); the manifest's file sha256 covers them.
  Implemented identically in `refpacks/packio.py` and `client/internal/kld/pack.go`.
- Contributed packs are accepted only after `python -m refpacks verify` against an independent build passes (SPEC §7.4:
  identical greedy tokens, mean KLD < 1e-3).

## Versioning
Add-only changes (new optional fields) keep `format_version`. Anything that changes the meaning of existing fields bumps it, and
the client refuses packs it does not know.

## Kinds
- **base**: official full-precision weights in transformers; measures total error. Chosen by base model.
- **file**: one quantized file, run by llama.cpp CPU (`reference_engine: "llamacpp-cpu"`); measures pure engine error.
  `kind:"file"`, `file_sha256` set, `pack` = `file:<sha256>@<n>`. The client (`kld.SelectPack`) uses a file pack when its
  `file_sha256` equals the local model file's hash, otherwise the base pack. The file-pack builder is future work (R-01).
- `python -m refpacks compare-packs FILE.json.zst BASE.json.zst` reports KL(base || file) per prompt over the shared token
  prefix and the first position that differs (both packs predicted it from the same context): the quant's intrinsic error
  with no engine involved.

## Optional chat reference (add-only)
`"chat": {"thinking": "disabled"|"template-default", "template_sha256", "content_sha256", "prompts": [{"id", "chat_sha256",
"templated", "text", "positions": [...]}]}` holds greedy continuations of the oracle **chat** prompts, produced from the
reference model's own chat template (`enable_thinking=false` when the template has that switch). Used only by the offline
`python -m refpacks score` (SPEC §7.2c). The Go client ignores it; its `content_sha256` is computed like the raw one.
