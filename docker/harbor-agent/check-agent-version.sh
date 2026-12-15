#!/bin/sh
# Fail the build when an agent CLI does not report the pinned version.
# Usage: check-agent-version COMMAND VERSION
# VERSION must be one whole word of `COMMAND --version` (a leading "v" is allowed), so 1.19.6 does not
# match inside 0.1.19.6 or 1.19.60. VERSION "latest" prints the version and checks nothing.
set -eu
found="$("$1" --version)"
echo "$found"
if [ "$2" = latest ]; then echo "$1: latest requested, version not checked"; exit 0; fi
set -f
for word in $found; do if [ "${word#v}" = "$2" ]; then exit 0; fi; done
echo "$1 reports $found, expected version $2" >&2
exit 1
