#!/usr/bin/env bash
set -euo pipefail
compiler=${CLEF_EXE:-clef}
tests="$(cd "$(dirname "$0")" && pwd)"
dir="$tests/semantic_distillation"
oracle=(dotnet fsi --nologo --exec "$tests/test_semantic_distillation_r2g.fsx" --compiler "$compiler")
if [[ ${1:-} == --paired-only ]]; then
    exec "${oracle[@]}" --paired-only
fi
if [[ ${1:-} != --fixtures-only ]]; then
    dotnet fsi --nologo --exec "$tests/check_semantic_distillation_retirement.fsx"
fi
rc=0
"${oracle[@]}" || rc=$?
if [[ ${1:-} != --fixtures-only ]]; then
    out="$tests/../obj/semantic_distillation"
    mkdir -p "$out"
    "$compiler" compile "$dir/Replay.fidproj" --jobs 1 --no-cache -o "$out/replay"
    result=$("$out/replay") || { echo "Replay fixture failed at case $?" >&2; exit 1; }
    [[ "$result" == "PASS Replay 44/44" ]] || { echo "Replay entry point did not finish" >&2; exit 1; }
    # Match the native PowerShell line endings on Git Bash.
    cr=''
    if [[ $OSTYPE == msys ]]; then cr=$'\r'; fi
    printf '%s\n' "$result$cr" "PASS canonical IDs and certificate mutations$cr"
fi
exit "$rc"
