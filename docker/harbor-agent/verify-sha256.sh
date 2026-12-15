#!/usr/bin/env bash
# Fail when a file does not have the expected SHA-256. An empty hash means "do not check".
# Usage: verify-sha256.sh FILE [SHA256]
set -euo pipefail

file="${1:?usage: verify-sha256.sh FILE [SHA256]}"
sha256="${2:-}"

if [ -n "${sha256}" ] && ! echo "${sha256}  ${file}" | sha256sum -c -; then
  echo "SHA-256 is $(sha256sum "${file}" | cut -d ' ' -f 1), expected ${sha256}. For another version," \
    "pass its hash as the build arg, or an empty value to skip the check." >&2
  exit 1
fi
