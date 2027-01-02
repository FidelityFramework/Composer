#!/usr/bin/env bash
set -euo pipefail
tests="$(cd "$(dirname "$0")" && pwd)"
exec dotnet fsi --nologo --exec "$tests/test_a2b_occupancy_r2g.fsx" -- "${1:-${CLEF_EXE:-clef}}"
