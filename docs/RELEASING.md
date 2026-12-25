# Releasing

`release.yml` builds the client archives, signs `binaries.sha256`, and hands the checksums to the private
backend through R2. It does not call `api.inferometer.fyi`, so Cloudflare bot rules never see the release job.

## Required repository secrets

Add these to `inferometer/inferometer` (Settings -> Secrets and variables -> Actions):

| Secret | Value |
| --- | --- |
| `R2_ENDPOINT` | `https://<account-id>.r2.cloudflarestorage.com` |
| `R2_BUCKET` | R2 bucket used by the backend jobs container |
| `R2_ACCESS_KEY_ID` | R2 S3 access key id with object read/write on that bucket |
| `R2_SECRET_ACCESS_KEY` | matching R2 secret access key |

If the four R2 secrets are absent the checksum handoff step logs a warning and is skipped; the release and its
downloadable archives still succeed. Add the secrets and re-run the `official-builds` workflow (or import the
release's `binaries.sha256` manually) to finish registration.

## What happens on a `v*` tag

1. `ibgpu.yml` builds the GPU microbench helper on every platform and, on Windows, the AMD telemetry helper
   (`adlx-telemetry.exe` from `client/tools/adlx-telemetry`, against the ADLX v2.0 headers).
2. goreleaser creates the **draft** release and archives. Every Linux/macOS archive contains `ibgpu`; every
   Windows archive contains `ibgpu.exe` and `adlx-telemetry.exe`, next to `inferometer.exe`.
3. `binaries.sha256`, `binaries.sha256.pem`, `binaries.sha256.sig` are uploaded to the GitHub release.
4. A maintainer reviews and publishes the draft release. Then set `CLIENT_VERSION` in the website's
   `web/src/lib/clientRelease.ts` and check the Download page's commands, times and upload notes against the release.
5. Publishing fires `official-builds.yml`, which copies `binaries.sha256` (preferred; bare binaries only) and
   `checksums.txt` (fallback) from the **published** release to `s3://$R2_BUCKET/official-builds/<version>/`
   through the R2 S3 endpoint.
6. The backend `official_builds_sync` job (every 15 minutes, after `manifest_publish`) lists
   `official-builds/`, parses the checksum file with the existing parser, imports the hashes, and relabels
   already-uploaded submissions. It is idempotent, so re-running or publishing another asset is safe.

The R2 handoff deliberately does not run from the tag build: the release is a draft at that point, and
registering its checksums would let the backend treat unpublished draft bytes as official. The publish
workflow only sees bytes that are actually downloadable.

## Windows AMD telemetry helper

`adlx-telemetry.exe` is a separate process the client starts when it sits next to `inferometer.exe`
(`client/internal/telemetry/adlx.go`). It is built from `client/tools/adlx-telemetry` with the ADLX v2.0
headers, which live in the `GPUOpen-LibrariesAndSDKs/ADLX` repository, so CI clones that tag instead of
vendoring proprietary headers or DLLs. The helper loads `amdadlx64.dll` from the installed AMD driver at
runtime; it never ships that library.
