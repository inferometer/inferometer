#!/usr/bin/env bash
# Fails unless the manifest that the server serves is for the suite version in schema/run.go. Run by release.yml.
set -euo pipefail
cd "$(dirname "$0")/.."
want="$(sed -nE 's/^[[:space:]]*SuiteVersion[[:space:]]*=[[:space:]]*"([0-9]+\.[0-9]+)".*/\1/p' schema/run.go)"
[ -n "$want" ] || { echo "::error::no SuiteVersion in schema/run.go"; exit 1; }
got="$(curl -fsS --retry 3 --max-time 30 "${MANIFEST_URL:-https://api.inferometer.fyi/manifest.json}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["suite_version"])')"
if [ "$got" != "$want" ]; then
  echo "::error::the server's signed manifest is for suite $got, this client has suite $want. Sign and deploy the manifest for $want first."
  exit 1
fi
echo "signed manifest and client: suite $want"
