#!/usr/bin/env bash
set -euo pipefail
compiler=${CLEF_EXE:-clef}
tests="$(cd "$(dirname "$0")" && pwd)"
dir="$tests/semantic_distillation"
python=()
for candidate in python3 python py; do
    cmd=("$candidate")
    if [[ $candidate == py ]]; then cmd+=(-3); fi
    if "${cmd[@]}" -c 'import sys; sys.exit(sys.version_info.major != 3)' >/dev/null 2>&1; then
        python=("${cmd[@]}")
        break
    fi
done
if (( ${#python[@]} == 0 )); then
    echo 'Python 3 is required for JSON validation' >&2
    exit 1
fi
if [[ ${1:-} == --paired-only ]]; then
    exec "${python[@]}" "$tests/test_semantic_distillation_r2g.py" --compiler "$compiler" --paired-only
fi
if [[ ${1:-} != --fixtures-only ]]; then
    dotnet fsi --nologo --exec "$tests/check_semantic_distillation_retirement.fsx"
fi
rc=0
"${python[@]}" "$tests/test_semantic_distillation_r2g.py" --compiler "$compiler" || rc=$?
if [[ ${1:-} != --fixtures-only ]]; then
    out="$tests/../obj/semantic_distillation"
    mkdir -p "$out"
    "$compiler" compile "$dir/Replay.fidproj" --jobs 1 --no-cache -o "$out/replay"
    result=$("$out/replay") || { echo "Replay fixture failed at case $?" >&2; exit 1; }
    [[ "$result" == "PASS Replay 44/44" ]] || { echo "Replay entry point did not finish" >&2; exit 1; }
    # Match the native Python and PowerShell line endings on Git Bash.
    cr=''
    if [[ $OSTYPE == msys ]]; then cr=$'\r'; fi
    printf '%s\n' "$result$cr" "PASS canonical IDs and certificate mutations$cr"
fi
exit "$rc"
