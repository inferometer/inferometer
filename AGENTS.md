# inferometer (public client, schema, suite, data)

- Run `make test` before committing; schema changes are generated with `make gen` (the backend regenerates
  `web/src/gen/run.ts` from `schema/run.schema.json`).
- Releases are annotated `v*` tags: goreleaser creates a draft; publishing it triggers `official-builds`.
- Site/backend work lives in `../inferometer-backend`. Deploy from **inside** the `trusting_pascal`
  devcontainer (`./deploy/deploy.sh`), never from the host or CI; see `../inferometer-backend/docs/RUNBOOK-DEPLOY.md`.
