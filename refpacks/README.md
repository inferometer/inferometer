# refpacks: reference pack builder

Builds the ground-truth packs used for reference KLD (see `FORMAT.md`, docs/ARCHITECTURE.md §4.6, docs/BENCHMARK_SPEC.md §7.2, §7.4).
CPU-only and $0 by default. No GPU is needed.

## Setup
```
cd refpacks
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[build,test]'
```

## $0 procedure
1. Pick the **official** weights (HF repo + pinned `--revision` sha) and `--dtype float32` when RAM allows
   (BF16 weights upcast to FP32 need 4 bytes/param; `bfloat16` halves it but is less reproducible).
2. Build (one batched pass, 128 forward passes in total):
   ```
   python -m refpacks build --model Qwen/Qwen3-0.6B --revision <sha> --slug qwen3-0.6b --out qwen3-0.6b@1.json.zst --threads 8
   ```
   - Models that do not fit in RAM: add `--offload-dir /fast/nvme/offload` (accelerate disk offload; ~25 s per pass per 70 GB on NVMe,
     so a 35B model takes about an hour). Offload is fp32 by default: `--dtype bfloat16` is faster, but bf16
     builds from different CPUs flip greedy tokens, so it cannot form a shared consensus pack.
   - On a small machine, cap the weight budget with `REFPACKS_CPU_MAX_GIB=13` and split the generation with
     `REFPACKS_BATCH=4`. They change peak memory and time, not the greedy tokens.
   - Use a local checkpoint directory for `--model` if you already downloaded it; pass the same sha via `--revision` for the record.
3. Check it: `python -m refpacks inspect qwen3-0.6b@1.json.zst` (prints the file sha256 on build; the manifest needs it).
4. Reproduction check (contributor or maintainer, SPEC §7.4): build again on another machine (or 2 prompts only) and run
   `python -m refpacks verify a.json.zst b.json.zst [--prompts o03 o09]`. PASS means identical greedy tokens and mean KLD < 1e-3.
5. Upload to R2 and add `{pack, url, sha256}` to the manifest (maintainer step).

Reproducibility depends on the same thread count, dtype and library versions; they are recorded in the pack.

## Client expert flags
`inferometer refpack build` hides a few expert-only flags from `--help`; they still work:
- `--uv-bin`: use an existing uv binary instead of downloading the pinned one.
- `--uv-sha256`: verify the downloaded uv against an override sha256.
- `--deps`: override the pinned Python dependency set.
- `--refpacks-src`: use a local refpacks package directory or wheel URL instead of the bundled copy.

## Tests
`python -m pytest -q` (uses a randomly initialised tiny GPT-2 and a fake tokenizer; no downloads). Optional smoke test with a real model:
`python -m refpacks build --model sshleifer/tiny-gpt2 --slug tiny --out /tmp/t.json.zst`.

`refpacks/oracle_raw.json` is generated from `suite/oracle/oracle.go`; `test_prompts_match_go_suite` fails if they drift
(a prompt change is a suite major bump and invalidates every pack).
