#!/usr/bin/env bash
# Install verified Linux x86-64 release assets in the CI lint environment.
set -euo pipefail

bin_dir=$1
downloads=$(mktemp -d)
trap 'rm -rf -- "$downloads"' EXIT

download_verified() {
  local url=$1 sha256=$2 output=$3
  curl --fail --silent --show-error --location --proto '=https' \
    --proto-redir '=https' --tlsv1.2 --connect-timeout 10 --max-time 120 \
    --retry 3 --output "$output" "$url"
  printf '%s  %s\n' "$sha256" "$output" | sha256sum --check --status
}

install_archive() {
  local tool=$1 member=$2 url=$3 sha256=$4
  local archive="$downloads/$tool.archive"
  download_verified "$url" "$sha256" "$archive"
  tar -xf "$archive" -C "$downloads" \
    --no-same-owner --no-same-permissions "$member"
  install -m 700 "$downloads/$member" "$bin_dir/$tool"
}

actionlint_version=1.7.11
install_archive actionlint actionlint \
  "https://github.com/rhysd/actionlint/releases/download/v$actionlint_version/actionlint_${actionlint_version}_linux_amd64.tar.gz" \
  900919a84f2229bac68ca9cd4103ea297abc35e9689ebb842c6e34a3d1b01b0a

reviewdog_version=0.21.3
install_archive reviewdog reviewdog \
  "https://github.com/reviewdog/reviewdog/releases/download/v$reviewdog_version/reviewdog_${reviewdog_version}_Linux_x86_64.tar.gz" \
  7029c2faf54e1237454cae8f1adf876c965b3d13d054f1a392206459091af4a1

shellcheck_version=0.11.0
install_archive shellcheck "shellcheck-v$shellcheck_version/shellcheck" \
  "https://github.com/koalaman/shellcheck/releases/download/v$shellcheck_version/shellcheck-v${shellcheck_version}.linux.x86_64.tar.xz" \
  8c3be12b05d5c177a04c29e3c78ce89ac86f1595681cab149b65b97c4e227198

osv_version=2.7.1
download_verified \
  "https://github.com/google/osv-scanner/releases/download/v$osv_version/osv-scanner_linux_amd64" \
  fb7dab19a8bd9bbe5c3189f09d4b7ee1820c9553a23bac202648a56efd2f6ee8 \
  "$downloads/osv-scanner"
install -m 700 "$downloads/osv-scanner" "$bin_dir/osv-scanner"
