# Inferometer

A crowd-sourced benchmark for **LLM inference engines**: llama.cpp, vLLM, Ollama, LM Studio, SGLang, Strata,
RustingStrata and many more. It measures speed (prefill, decode, long context, concurrency), resource use and
**how faithfully each engine runs the model**, across all kinds of hardware.

You never have to download a model for us. The benchmark talks to the engine you already run.

This repository is the open benchmark: the `inferometer` client, the test suite, the result schema, the hardware/model/engine
catalog and the methodology ([`docs/BENCHMARK_SPEC.md`](docs/BENCHMARK_SPEC.md)), so every result can be audited. Rankings,
results and downloads are on the website: **https://inferometer.fyi**.

## Please run all three parts if you can

Each part answers a different question. The data is most useful when the same machine contributes all three.

| # | Command | Time | Needs | What it gives everyone |
|---|---|---|---|---|
| 1 | `inferometer run --endpoint http://127.0.0.1:8080` | ~15 min of speed tests and 10–60 min of questions; long prompts can add minutes to hours (the time is shown after the first speed tests) | Your engine, already running | Speed and quality of *your* setup, compared with everyone on similar hardware |
| 2 | `inferometer compare --model ./model.gguf` | 25–60 min per engine | The model file on disk | **The cleanest engine-vs-engine data there is**: same machine, same file, every engine. This drives the engine rankings. |
| 3 | `inferometer refpack build --model ./model.gguf --compare` | minutes (quants) to hours (big full-precision models) | The model file and enough RAM, VRAM or disk (checked before it starts) | **Reference data for accuracy.** It lets everyone measure how much accuracy their engine and quant lose, and your own compare runs are scored right away. |

**If you only have time for one, run part 1. If you can, run part 2. If you have a beefy machine and an evening, run part 3.**
Part 3 is always opt-in and never runs as part of the standard benchmark. It checks your free RAM, VRAM and disk first and picks a
plan (CPU, GPU or disk offload), or tells you it won't fit.

### Why part 3 matters
Accuracy needs a ground truth. A *reference pack* records what the model's next-token probabilities look like when it runs
faithfully. Each pack comes in one of two flavours:
- **file pack:** for a specific quant file, built with the llama.cpp CPU reference. It is cheap, and anyone with the GGUF can build one.
- **base pack:** for the official full-precision weights, built with Hugging Face `transformers`. It is expensive and very valuable.

A pack becomes canonical once several independent machines produce matching ones. No single person, including engine authors,
can define "correct".

## Quick start

```sh
# 1. your engine, as you normally run it
inferometer run --endpoint http://127.0.0.1:8080 --upload

# engines that need a key
INFEROMETER_ENGINE_API_KEY=... inferometer run --endpoint http://127.0.0.1:8080
# or pass --engine-api-key; INFEROMETER_API_KEY still works as an alias
```

The client shows how long is left once it has measured your speed. The depth tests send prompts as long as your server's context
allows, which can take hours on a slow machine: it warns you first, `--max-context 16k` limits them, and one Ctrl-C while they run ends
only them and keeps what is finished.

The quick questions are left out when they are predicted to take more than 60 minutes, and the long tasks above 30: `--no-time-limit` (for `run`
and `compare`) runs them anyway, and the result counts like any other.

After each run you're asked for the engine's source repository. If you run a **fork**, paste its URL, so fork results are
shown separately instead of being mixed into upstream.

## Privacy
- Uploading is opt-in, and you see a preview of exactly what will be sent.
- No hostnames, usernames, file paths, IP addresses, serial numbers, API keys or endpoint URLs are uploaded. Paths are
  reduced to the file name. The server applies the same rules again (`schema/redact`).
- Model answers are uploaded as the model wrote them, because the server grades them again. Only your API key, home
  directory and host name are removed from them.
- The values of prompt flags (such as `--system-prompt`) are removed from the launch command, and so is every host name of a list.
- The client can't tell a private Hugging Face repository from a public one. If it knows the name only from your local cache folder, it asks
  before including it, and `--yes` leaves it out. A repository or file name that you typed in the launch command is kept: check the preview.
- Without your permission, the client doesn't look up the engine's process and doesn't read the names of files next to it
  (see [below](#looking-at-the-engines-process-is-opt-in)).
- `run`, `upload` and `pelican` show the same preview and ask before they upload, unless you pass `--yes`.
- `inferometer delete <id>` deletes a run you uploaded, at any time: the run, its model answers and its telemetry. The public totals
  follow within minutes. Database backups are kept for 30 days.

### Remote engines
If the engine runs on another machine (a server, cloud GPU, or SSH tunnel), say so when asked, or pass `--engine-local no`.
This machine's hardware is then **not** attached. Run `inferometer detect --json > hw.json` on the engine host and pass
`--hardware hw.json` so the run counts in the hardware rankings.

### Looking at the engine's process is opt-in
For a local engine, the client can identify the engine (for example, PolyStrata reports itself as "strata" over HTTP) and its
fork, branch and tag by looking at the process serving the port and the git checkout it runs from. It only does this if you say
yes or pass `--inspect-process`. It is read-only, and everything it finds appears in the upload preview.

A run is ranked only when its backend (CUDA, ROCm, Vulkan, Metal, SYCL or CPU) is known. Some engines, such as llama.cpp, don't report
it. The client then asks whether it may look up the program behind the port, its start command and the file names in its folder. If you
say no, it looks at nothing and lets you choose the backend yourself. If you skip that too, it tells you before the test that the run
won't be ranked; you can still upload it. With `--yes`, or without a terminal, it never looks and never asks: name the backend with
`--engine-backend`, or allow the lookup with `--inspect-process`. `pelican --upload` works the same way. `compare` starts the engines
itself, so it doesn't ask.

### Code written by the model
The `full` profile has 174 coding tasks. To score them, the client runs Python code that the model wrote **on your PC**. It asks first,
and `--yes` does not answer that question; use `--run-model-code` to allow it without the question. Each program gets an empty
temporary folder, none of your environment variables, and limits on time and memory. That limits accidents, but it is not a sandbox:
the code could still read your files or use the network. Without a yes the tasks are skipped, not counted as wrong.

## Verifying releases
Builds are reproducible, and `checksums.txt` is signed with Sigstore by the release workflow:
```sh
cosign verify-blob --certificate checksums.txt.pem --signature checksums.txt.sig \
  --certificate-identity-regexp 'https://github.com/.+/inferometer/.github/workflows/release.yml@refs/tags/.+' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com checksums.txt
sha256sum -c checksums.txt --ignore-missing
gh attestation verify inferometer_*_linux_amd64.tar.gz --repo inferometer/inferometer
```

## Repository layout
`client/` benchmark CLI · `suite/` prompts and generated tasks · `schema/` result format (the contract with the service) ·
`data/` GPU/CPU/model/engine catalog (engine YAML profiles: add your engine without writing code) ·
`refpacks/` reference-pack builder · `helpers/ibgpu/` GPU bandwidth helper · `docs/BENCHMARK_SPEC.md` methodology.

See [CONTRIBUTING.md](CONTRIBUTING.md) to build and test.

## License
This repository is released under the **MIT License** (see [`LICENSE`](LICENSE)). The Inferometer website and the dataset of
uploaded results are operated separately; see https://inferometer.fyi for the data terms. By uploading a run you agree to them.
