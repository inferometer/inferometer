#!/usr/bin/env bash
# Fails unless the manifest that the server serves is for the suite version in schema/run.go. Run by release.yml.
set -euo pipefail
cd "$(dirname "$0")/.."
want="$(sed -nE 's/^[[:space:]]*SuiteVersion[[:space:]]*=[[:space:]]*"([0-9]+\.[0-9]+)".*/\1/p' schema/run.go)"
[ -n "$want" ] || { echo "::error::no SuiteVersion in schema/run.go"; exit 1; }
body="$(mktemp)"; trap 'rm -f "$body"' EXIT
code="$(curl -sS --retry 3 --max-time 30 -o "$body" -w '%{http_code}' "${MANIFEST_URL:-https://api.inferometer.fyi/manifest.json}")"
# Cloudflare's bot protection refuses GitHub's machines, so there this check cannot answer. It must pass on the maintainer's
# machine before the tag (docs/RELEASING.md). Any other failure still stops the release.
if [ "$code" = 403 ] && [ "${GITHUB_ACTIONS:-}" = true ]; then
  echo "::warning::the server refused this machine (403), so the live suite was not checked here. It must be checked before the tag."
  exit 0
fi
[ "$code" = 200 ] || { echo "::error::the server answered $code for the signed manifest"; exit 1; }
got="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["suite_version"])' < "$body")"
if [ "$got" != "$want" ]; then
  echo "::error::the server's signed manifest is for suite $got, this client has suite $want. Sign and deploy the manifest for $want first."
  exit 1
fi
echo "signed manifest and client: suite $want"
