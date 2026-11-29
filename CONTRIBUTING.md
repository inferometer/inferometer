# Contributing

Thanks for helping. This repository holds the open benchmark: the `inferometer` client, the test suite, the result
schema, the GPU/CPU/model/engine catalog (`data/`), reference-pack tools and the methodology.

## Build and test
Go 1.26+. The modules (`client`, `suite`, `schema`, `data`) are tied together by `go.work`.

```sh
make test      # go test ./... in every module (no network, GPU or engine needed)
make vet       # go vet
make build     # client binary into bin/ (CGO_ENABLED=0)
make gen       # regenerate schema/run.schema.json after changing the schema Go structs
```

Or for the client alone: `cd client && CGO_ENABLED=0 go build ./...`. The client must stay `CGO_ENABLED=0` (static,
cross-compiled binaries); do not add cgo dependencies, and ask before adding any new module dependency.

## Ground rules
- **The methodology contract is `docs/BENCHMARK_SPEC.md`.** If a change needs behavior the spec does not cover, open an
  issue first. A change to measured behavior must update the spec and bump `suite_version`.
- **The model catalog has a review gate.** `.github/workflows/catalog-sync.yml` runs weekly: `scripts/sync-models.py`
  reports popular Hugging Face GGUF/safetensors models and prune candidates, and `scripts/catalog_pr.py` opens or
  updates one pull request with proposed `data/models.yaml` additions. Nothing is auto-merged and no entry is deleted
  automatically; prune candidates are listed in the PR body with their run and download counts.
  Run it locally with `python3 scripts/sync-models.py --offline scripts/tests/testdata/hf.json` (or against the Hub).
- **Tests are table-driven** and must pass offline. External commands go through the `execx` runner so tests can use
  recorded outputs in `testdata/`. Tests that need a real engine or GPU live behind the `//go:build integration` tag.
- **Fail soft.** Hardware or engine probing never crashes a run: missing data means an empty field plus
  `detection_warnings`. Never fabricate a value.
- **Privacy.** Never upload anything that is not shown in the upload preview. Never collect usernames, hostnames, full
  file paths, serial numbers or MACs. Never execute model output.
- Run `gofmt` and `go vet`. Don't hand-edit generated files (`schema/run.schema.json`).
- Adding an engine, GPU or model is usually a YAML change under `data/`, no code needed.

By contributing you agree your work is licensed under the MIT license (`LICENSE`).
