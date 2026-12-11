#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIDPROJ="${SCRIPT_DIR}/src/Composer.fidproj"
CLEF_EXE="${CLEF_EXE:-${HOME}/.local/bin/clef}"
OUT_EXE="${OUT_EXE:-${SCRIPT_DIR}/.artifacts/clef}"
INSTALL=0
VERIFY_FIXED_POINT=0
CHECK_ONLY=0
SKIP_MLIR_ARTIFACT=0

while [ $# -gt 0 ]; do
    case "$1" in
        --install) INSTALL=1 ;;
        --verify-fixed-point) VERIFY_FIXED_POINT=1 ;;
        --check-only) CHECK_ONLY=1 ;;
        --skip-mlir-artifact) SKIP_MLIR_ARTIFACT=1 ;;
        --clef-exe) shift; CLEF_EXE="$1" ;;
        --out|-o) shift; OUT_EXE="$1" ;;
        -h|--help)
            cat <<'EOF'
Usage: ./build.sh [--verify-fixed-point] [--install] [--check-only] [--skip-mlir-artifact] [--clef-exe <path>] [-o <out>]
EOF
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

update_last_valid_mlir_artifact() {
    local compiler_exe="$1"
    local fp_sha="$2"
    local art_dir="${SCRIPT_DIR}/artifacts"
    mkdir -p "$art_dir"
    local tmp_mlir="${art_dir}/.clef.mlir.tmp.$$"
    local tmp_gz="${art_dir}/.clef.mlir.gz.tmp.$$"
    local dst_gz="${art_dir}/clef.mlir.gz"
    local dst_sha="${art_dir}/clef.mlir.sha256"
    trap 'rm -f "$tmp_mlir" "$tmp_gz"' RETURN

    "$compiler_exe" compile "$FIDPROJ" --emit-ir --no-cache -o "$tmp_mlir"
    local raw_sz
    raw_sz="$(wc -c < "$tmp_mlir" | tr -d ' ')"
    if [ "${raw_sz:-0}" -lt 1048576 ]; then
        echo "Emitted MLIR unexpectedly small (${raw_sz} bytes); keeping previous valid artifact untouched." >&2
        return 1
    fi
    local mlir_hash
    mlir_hash="$(sha256_file "$tmp_mlir")"
    gzip -n -9 -c "$tmp_mlir" > "$tmp_gz"
    local gz_hash gz_sz
    gz_hash="$(sha256_file "$tmp_gz")"
    gz_sz="$(wc -c < "$tmp_gz" | tr -d ' ')"
    mv -f "$tmp_gz" "$dst_gz"
    {
        echo "${gz_hash}  clef.mlir.gz"
        echo "${mlir_hash}  clef.mlir"
        if [ -n "$fp_sha" ]; then
            echo "# fixed-point-sha256: ${fp_sha}"
        fi
    } > "$dst_sha"
    echo "Updated last valid compiler MLIR artifact: ${dst_gz} (${gz_sz} bytes gz / ${raw_sz} bytes raw, sha256=${mlir_hash:0:16})"
}

if [ ! -x "$CLEF_EXE" ]; then
    echo "Native pure-Clef compiler not found at ${CLEF_EXE}. Bootstrap first via: ./artifacts/compile-mlir.sh --install" >&2
    exit 1
fi

if [ "$CHECK_ONLY" -eq 1 ]; then
    exec "$CLEF_EXE" compile "$FIDPROJ" --check-only
fi

mkdir -p "$(dirname "$OUT_EXE")"
"$CLEF_EXE" compile "$FIDPROJ" -o "$OUT_EXE"
echo "Built pure-Clef compiler: ${OUT_EXE} ($(wc -c < "$OUT_EXE" | tr -d ' ') bytes)"

VERIFIED_FP_SHA=""
if [ "$VERIFY_FIXED_POINT" -eq 1 ]; then
    OUT_DIR="$(dirname "$OUT_EXE")"
    STAGE2="${OUT_DIR}/clef-stage2"
    STAGE3="${OUT_DIR}/clef-stage3"
    "$OUT_EXE" compile "$FIDPROJ" --no-cache -o "$STAGE2"
    "$STAGE2" compile "$FIDPROJ" --no-cache -o "$STAGE3"
    H2="$(sha256_file "$STAGE2")"
    H3="$(sha256_file "$STAGE3")"
    if [ "$H2" != "$H3" ]; then
        echo "Fixed-point mismatch! stage2=${H2} stage3=${H3}" >&2
        exit 1
    fi
    VERIFIED_FP_SHA="$H3"
    echo "FIXED POINT VERIFIED: SHA-256 = ${H3} ($(wc -c < "$STAGE3" | tr -d ' ') bytes)"
    cp -f "$STAGE3" "$OUT_EXE"
    rm -f "$STAGE2" "$STAGE3"
fi

if [ "$SKIP_MLIR_ARTIFACT" -eq 0 ]; then
    update_last_valid_mlir_artifact "$OUT_EXE" "$VERIFIED_FP_SHA"
fi

if [ "$INSTALL" -eq 1 ]; then
    BIN_DIR="${CLEF_BIN_DIR:-${HOME}/.local/bin}"
    mkdir -p "$BIN_DIR"
    for name in clef clefx clef-lsp; do
        cp -f "$OUT_EXE" "${BIN_DIR}/${name}"
        chmod +x "${BIN_DIR}/${name}"
    done
    echo "Installed pure-Clef binaries to ${BIN_DIR} (clef, clefx, clef-lsp)"
    CORE_SRC="$(dirname "$SCRIPT_DIR")/clef/src/Clef.Core"
    if [ -f "${CORE_SRC}/Clef.Core.fidproj" ]; then
        CORE_DST="${CLEF_CORE_DIR:-${HOME}/.local/share/clef/core}"
        mkdir -p "$CORE_DST"
        rm -f "${CORE_DST}"/*.clef
        cp -f "${CORE_SRC}/Clef.Core.fidproj" "$CORE_DST/"
        cp -f "${CORE_SRC}"/*.clef "$CORE_DST/"
        echo "Installed Clef.Core prelude to ${CORE_DST}"
    fi
fi
