#!/usr/bin/env bash
set -euo pipefail
if ! command -v elan >/dev/null 2>&1; then
  echo 'elan is not installed. Install it first from https://elan.lean-lang.org/' >&2
  exit 1
fi
elan toolchain install stable
lake update
lake exe cache get
lake build
