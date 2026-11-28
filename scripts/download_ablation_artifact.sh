#!/usr/bin/env bash
set -euo pipefail
name="$1"
dest="$2"
id="$(python -c 'import json,sys; print(json.load(open("docs/architecture-ablation-artifacts.json"))[sys.argv[1]])' "$name")"
mkdir -p "$dest"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
curl --fail --location --retry 3 --silent --show-error \
  -H "Authorization: Bearer ${GH_TOKEN:?missing GH_TOKEN}" \
  -H "Accept: application/vnd.github+json" \
  "https://api.github.com/repos/${GITHUB_REPOSITORY}/actions/artifacts/$id/zip" -o "$tmp"
unzip -tq "$tmp" >/dev/null
unzip -oq "$tmp" -d "$dest"
echo "Retrieved $name ($id)"
