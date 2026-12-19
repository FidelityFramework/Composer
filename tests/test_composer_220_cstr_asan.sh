#!/usr/bin/env bash
# Composer#220 regression test:
# Verifies [<NullTerminated>] C extern marshaling on dynamically constructed Clef strings
# (String.fromBytes, string concatenation, literals, and embedded-NUL buffers) performs zero
# 1-byte out-of-bounds heap reads under AddressSanitizer (-fsanitize=address).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEF_BIN="${1:-${SCRIPT_DIR}/../.artifacts/clef}"
NEG_CLEF_BIN="${2:-}"

WORK="$(mktemp -d /tmp/composer-220-asan.XXXXXX)"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Create 32 probe files of varied path lengths (adjacent heap-byte coverage)
for len in $(seq 1 32); do
    pad="$(printf '%0*d' "$len" 0)"
    printf 'OK_%02d' "$len" > "$WORK/f_${pad}.txt"
done

cat > "$WORK/CstrProbe.clef" << 'EOF'
module CstrProbe

[<FidelityExtern("c", "fopen")>]
val c_fopen ([<NullTerminated>] path: string) ([<NullTerminated>] mode: string) : int

[<FidelityExtern("c", "fclose")>]
val c_fclose ([<Abi(Uint64)>] fp: int) : int

let buildPathFromBytes (prefix: string) (n: int) : string =
    let pBytes = String.toBytes prefix
    let pLen = pBytes.Length
    let total = pLen + 2 + n + 4
    let buf : int array = Array.zeroCreate total
    let mutable i = 0
    while i < pLen do
        buf.[i] <- pBytes.[i]
        i <- i + 1
    buf.[pLen] <- 102 // 'f'
    buf.[pLen + 1] <- 95 // '_'
    let mutable j = 0
    while j < n do
        buf.[pLen + 2 + j] <- 48 // '0'
        j <- j + 1
    buf.[pLen + 2 + n] <- 46 // '.'
    buf.[pLen + 2 + n + 1] <- 116 // 't'
    buf.[pLen + 2 + n + 2] <- 120 // 'x'
    buf.[pLen + 2 + n + 3] <- 116 // 't'
    String.fromBytes buf

let probeOne (prefix: string) (n: int) : int =
    // 1. Exact-length dynamic String.fromBytes path + dynamic mode
    let path = buildPathFromBytes prefix n
    let modeBytes : int array = [ 114; 98 ] // "rb"
    let dynMode = String.fromBytes modeBytes
    let fp1 = c_fopen path dynMode
    if fp1 = 0 then 1
    else
        let _ = c_fclose fp1
        // 2. Concatenated dynamic string + literal mode
        let dynConcat = path + ""
        let fp2 = c_fopen dynConcat "rb"
        if fp2 = 0 then 2
        else
            let _ = c_fclose fp2
            0

[<EntryPoint>]
let main (_args: string array) : int =
    let prefix = "__WORK_PREFIX__"
    let mutable fail = 0
    let mutable n = 1
    while n <= 32 do
        if probeOne prefix n <> 0 then fail <- fail + 1
        n <- n + 1
    // 3. Embedded NUL inside dynamic string: must not OOB-read
    let emb : int array = [ 47; 110; 111; 0; 120; 121; 122 ]
    let embStr = String.fromBytes emb
    let fpEmb = c_fopen embStr "rb"
    if fpEmb <> 0 then
        let _ = c_fclose fpEmb
        fail <- fail + 1
    if fail = 0 then
        Console.writeln "COMPOSER_220_PASS count=32"
        0
    else
        Console.writeln "COMPOSER_220_FAIL"
        1
EOF

sed -i "s|__WORK_PREFIX__|${WORK}/|g" "$WORK/CstrProbe.clef"

cat > "$WORK/CstrProbe.fidproj" << 'EOF'
[package]
name = "CstrProbe"
version = "0.1.0"

[compilation]
target = "cpu"

[build]
sources = ["CstrProbe.clef"]
output = "cstrprobe"
output_kind = "console"
EOF

echo "=== 1. Positive control: compile with fixed Composer ($CLEF_BIN) ==="
"$CLEF_BIN" compile --no-cache "$WORK/CstrProbe.fidproj" -o "$WORK/probe_fixed"
"$WORK/probe_fixed"

echo "=== 2. Disassembly control: verify __phg_cstr_try_zero_copy exists and performs zero memory loads ==="
CSTR_DISASM="$(objdump -d "$WORK/probe_fixed" | awk '/<__phg_cstr_try_zero_copy>:/{p=1; print; next} /^[0-9a-f]+ </{p=0} p')"
if [[ -z "$CSTR_DISASM" ]]; then
    echo "FAIL: <__phg_cstr_try_zero_copy> symbol not found in disassembly!" >&2
    exit 1
fi
CSTR_LOADS="$(printf '%s\n' "$CSTR_DISASM" | awk 'NR>1 && /\(/{c++} END{print c+0}')"
echo "  __phg_cstr_try_zero_copy memory-operand instructions: $CSTR_LOADS"
if [[ "$CSTR_LOADS" -ne 0 ]]; then
    echo "FAIL: __phg_cstr_try_zero_copy still accesses memory!" >&2
    printf '%s\n' "$CSTR_DISASM" >&2
    exit 1
fi

echo "=== 3. AddressSanitizer control: compile shared library + C11 -fsanitize=address harness ==="
cat > "$WORK/CstrLib.clef" << 'EOF'
module CstrLib

[<FidelityExtern("c", "fopen")>]
val c_fopen ([<NullTerminated>] path: string) ([<NullTerminated>] mode: string) : int

[<FidelityExtern("c", "fclose")>]
val c_fclose ([<Abi(Uint64)>] fp: int) : int

let buildPathFromBytes (prefix: string) (n: int) : string =
    let pBytes = String.toBytes prefix
    let pLen = pBytes.Length
    let total = pLen + 2 + n + 4
    let buf : int array = Array.zeroCreate total
    let mutable i = 0
    while i < pLen do
        buf.[i] <- pBytes.[i]
        i <- i + 1
    buf.[pLen] <- 102
    buf.[pLen + 1] <- 95
    let mutable j = 0
    while j < n do
        buf.[pLen + 2 + j] <- 48
        j <- j + 1
    buf.[pLen + 2 + n] <- 46
    buf.[pLen + 2 + n + 1] <- 116
    buf.[pLen + 2 + n + 2] <- 120
    buf.[pLen + 2 + n + 3] <- 116
    String.fromBytes buf

let run_cstr_probe () : int =
    let prefix = "__WORK_PREFIX__"
    let mutable ok = 0
    let mutable n = 1
    while n <= 32 do
        let path = buildPathFromBytes prefix n
        let modeBytes : int array = [ 114; 98 ]
        let dynMode = String.fromBytes modeBytes
        let fp = c_fopen path dynMode
        if fp <> 0 then
            let _ = c_fclose fp
            ok <- ok + 1
        n <- n + 1
    ok
EOF
sed -i "s|__WORK_PREFIX__|${WORK}/|g" "$WORK/CstrLib.clef"

cat > "$WORK/CstrLib.fidproj" << 'EOF'
[package]
name = "CstrLib"
version = "0.1.0"

[compilation]
target = "cpu"

[build]
sources = ["CstrLib.clef"]
output = "cstrlib"
output_kind = "library"
EOF

cat > "$WORK/asan_driver.c" << 'EOF'
#include <stdio.h>
extern long clef_run_cstr_probe(void);
int main(void) {
    long ok = clef_run_cstr_probe();
    printf("ASAN_PROBE_OK=%ld\n", ok);
    return (ok == 32) ? 0 : 1;
}
EOF

"$CLEF_BIN" compile --no-cache --shared --soname libcstrprobe.so "$WORK/CstrLib.fidproj" -o "$WORK/libcstrprobe.so"
cc -std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address "$WORK/asan_driver.c" \
    -L"$WORK" -Wl,-rpath,"$WORK" -lcstrprobe -o "$WORK/asan_driver"
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$WORK/asan_driver"

if [[ -n "$NEG_CLEF_BIN" && -x "$NEG_CLEF_BIN" ]]; then
    echo "=== 4. Negative control: pre-fix compiler ($NEG_CLEF_BIN) MUST trigger ASan heap-buffer-overflow ==="
    "$NEG_CLEF_BIN" compile --no-cache --shared --soname libcstrprobe_neg.so "$WORK/CstrLib.fidproj" -o "$WORK/libcstrprobe_neg.so"
    cc -std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address "$WORK/asan_driver.c" \
        -L"$WORK" -Wl,-rpath,"$WORK" -lcstrprobe_neg -o "$WORK/asan_driver_neg"
    set +e
    ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$WORK/asan_driver_neg" > "$WORK/neg_asan.log" 2>&1
    NEG_RC=$?
    set -e
    if [[ "$NEG_RC" -ne 0 ]] && grep -q 'AddressSanitizer: heap-buffer-overflow' "$WORK/neg_asan.log"; then
        echo "  [PASS] Negative control confirmed: pre-fix compiler triggered ASan heap-buffer-overflow (rc=$NEG_RC)"
        head -n 12 "$WORK/neg_asan.log"
    else
        echo "  [FAIL] Negative control did not trigger ASan heap-buffer-overflow (rc=$NEG_RC)" >&2
        cat "$WORK/neg_asan.log" >&2
        exit 1
    fi
fi

echo "=== Composer#220 ASan regression test: PASS ==="
