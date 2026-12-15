#!/usr/bin/env bash
# Install the Cursor CLI (`cursor-agent`) into the image at build time, at a pinned version.
# Nothing is installed or updated while a trial runs.
#
# The vendor's install script always installs its newest release and takes no version, so this
# script downloads the same package for the version you name, then checks the version it reports.
#
# Usage: install-cursor-cli.sh VERSION SHA256_X64 SHA256_ARM64    (for example 2026.12.10-bbb5732)
# The hashes are of the package for each CPU architecture. The build fails if the package for this
# machine differs from its hash. An empty hash skips the check.
set -euo pipefail

version="${1:?usage: install-cursor-cli.sh VERSION SHA256_X64 SHA256_ARM64}"
prefix=/opt/cursor-cli

case "$(uname -m)" in
  x86_64 | amd64) arch=x64; sha256="${2:-}" ;;
  arm64 | aarch64) arch=arm64; sha256="${3:-}" ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

mkdir -p "${prefix}"
package="$(mktemp)"
curl -fsSL "https://downloads.cursor.com/lab/${version}/linux/${arch}/agent-cli-package.tar.gz" -o "${package}"
verify-sha256 "${package}" "${sha256}"
tar --strip-components=1 -xzf "${package}" -C "${prefix}"
rm -f "${package}"
chmod -R a+rX "${prefix}"
# The same name on the default PATH, so it survives the later `ENV HOME=/opt/agent-home`.
ln -sf "${prefix}/cursor-agent" /usr/local/bin/cursor-agent

found="$(cursor-agent --version | tr -d '[:space:]')"
if [ "${found}" != "${version}" ]; then
  echo "cursor-agent reports version '${found}', expected '${version}'" >&2
  exit 1
fi
echo "cursor-agent ${found}"
