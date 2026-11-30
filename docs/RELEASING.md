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

`INFEROMETER_RELEASE_TOKEN` is no longer used by this workflow.

## What happens on a `v*` tag

1. goreleaser creates the draft release and archives.
2. `binaries.sha256`, `binaries.sha256.pem`, `binaries.sha256.sig` are uploaded to the GitHub release.
3. The workflow copies `binaries.sha256` (preferred; bare binaries only) and `checksums.txt` (fallback) to
   `s3://$R2_BUCKET/official-builds/<version>/` through the R2 S3 endpoint.
4. The backend `official_builds_sync` job (every 15 minutes, after `manifest_publish`) lists
   `official-builds/`, parses the checksum file with the existing parser, imports the hashes, and relabels
   already-uploaded submissions. It is idempotent, so re-running or publishing another asset is safe.

If the release is a draft, the R2 upload still runs (it only needs the tag and the built files); registration
does not depend on the GitHub release being published.
