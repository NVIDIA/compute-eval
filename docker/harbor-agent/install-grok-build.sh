#!/usr/bin/env bash
# Install the Grok Build CLI (`grok`) into the image at build time, at a pinned version.
# Nothing is installed or updated while a trial runs.
#
# The vendor's install script (https://x.ai/cli/install.sh) checks no hash of what it downloads, so
# this script does not run it. It downloads the same program for the version you name, checks its
# hash, and puts it in /opt/grok-cli/.grok/bin, which the image adds to PATH. That is outside HOME,
# so it survives the later `ENV HOME=/opt/agent-home`, which trials write to.
#
# Usage: install-grok-build.sh VERSION SHA256_X64 SHA256_ARM64    (for example 1.0.106)
# The hashes are of grok-VERSION-linux-<x86_64|aarch64>.gz. The build fails if the file for this
# machine differs from its hash. An empty hash skips the check.
set -euo pipefail

version="${1:?usage: install-grok-build.sh VERSION SHA256_X64 SHA256_ARM64}"
bin=/opt/grok-cli/.grok/bin

case "$(uname -m)" in
  x86_64 | amd64) arch=x86_64; sha256="${2:-}" ;;
  arm64 | aarch64) arch=aarch64; sha256="${3:-}" ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

# The vendor's two download hosts, in the order its install script tries them.
file="grok-${version}-linux-${arch}.gz"
download="$(mktemp)"
curl -fsSL "https://x.ai/cli/${file}" -o "${download}" \
  || curl -fsSL "https://storage.googleapis.com/grok-build-public-artifacts/cli/${file}" -o "${download}"
verify-sha256 "${download}" "${sha256}"
mkdir -p "${bin}"
gzip -dc "${download}" > "${bin}/grok"
rm -f "${download}"
chmod -R a+rX /opt/grok-cli
chmod 755 "${bin}/grok"
check-agent-version "${bin}/grok" "${version}"
