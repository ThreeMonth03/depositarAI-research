#!/usr/bin/env bash
# Existing import order is grandfathered against the comparison commit.
set -euo pipefail

if [[ ! ${BASE_SHA:-} =~ ^[0-9a-f]{40}$ ]]; then
  echo 'Set BASE_SHA to the full comparison commit SHA.' >&2
  exit 2
fi
git cat-file -e "$BASE_SHA^{commit}"

python3 -m ruff check --no-cache --select I --exit-zero --output-format rdjson . |
  reviewdog -f=rdjson -filter-mode=added -fail-level=any \
    -diff="git diff --no-ext-diff --no-color $BASE_SHA --"
