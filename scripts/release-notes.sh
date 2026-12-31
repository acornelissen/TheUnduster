#!/bin/sh
# Prints the section of CHANGELOG.md for one version, without its heading.
# Usage: scripts/release-notes.sh 0.1.0
set -eu
notes=$(awk -v heading="## [$1] " '
  /^## / || /^\[Unreleased\]:/ { inside = index($0, heading) == 1; next }
  inside
' "$(dirname "$0")/../CHANGELOG.md")
[ -n "$notes" ] || { echo "CHANGELOG.md has no section for $1" >&2; exit 1; }
printf '%s\n' "$notes"
