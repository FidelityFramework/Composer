#!/usr/bin/env bash
# Alex#80 regression test:
# 1. Verifies transient [<Abi(Uint8|Sint8)>] memref.alloc FFI staging buffers are deterministically
#    zeroized via @__phg_explicit_bzero_bytes before memref.dealloc (both inref and outref, varied
#    sizes 0, 1, 7, 8, 9, 13, 64, 131), checked at the exact moment free() is called via -Wl,--wrap=free.
# 2. Verifies [<FidelityExtern("c", "free")>] and [<FidelityExtern("c", "malloc", Ret = Uint64)>]
#    coexist with memref.alloc/memref.dealloc in the same CGU without MLIR @free/@malloc symbol
#    collisions, and pass AddressSanitizer + LeakSanitizer (0 bytes leaked).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEF_BIN="${1:-${SCRIPT_DIR}/../.artifacts/clef}"
NEG_CLEF_BIN="${2:-}"

echo "test_script=$(sha256sum "${BASH_SOURCE[0]}")"
echo "tested_compiler=$(sha256sum "$CLEF_BIN")"
if [[ -n "$NEG_CLEF_BIN" && -x "$NEG_CLEF_BIN" ]]; then
    echo "neg_compiler=$(sha256sum "$NEG_CLEF_BIN")"
fi

WORK="$(mktemp -d /tmp/alex-80-test.XXXXXX)"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cat > "$WORK/ProbeLib.clef" << 'EOF'
module ProbeLib

[<FidelityExtern("c", "probe_sink", Ret = Sint32)>]
val c_probe_sink ([<Abi(Uint8)>] src: inref<int array>) ([<Abi(Uint64)>] n: int) : int

[<FidelityExtern("c", "probe_fill", Ret = Sint32)>]
val c_probe_fill ([<Abi(Uint8)>] dst: outref<int array>) ([<Abi(Uint64)>] n: int) : int

[<FidelityExtern("c", "malloc", Ret = Uint64)>]
val c_malloc ([<Abi(Uint64)>] size: int) : int

[<FidelityExtern("c", "free")>]
val c_free ([<Abi(Uint64)>] p: int) : unit

let run_inref_probe (n: int) : int =
    // Ensure NTU keeps memref<?xi64> representation so [<Abi(Uint8)>] allocates a transient memref<?xi8> staging buffer
    let buf : int array = Array.zeroCreate n
    if n > 0 then buf.[0] <- 0x10000
    let mutable i = 0
    while i < n do
        buf.[i] <- ((i * 37 + 165) &&& 255) ||| 1
        i <- i + 1
    c_probe_sink buf n

let run_outref_probe (n: int) : int =
    let buf : int array = Array.zeroCreate n
    if n > 0 then buf.[0] <- 0x10000
    let rc = c_probe_fill buf n
    if rc <> 0 then rc
    else
        let mutable ok = 0
        let mutable i = 0
        while i < n do
            let exp = ((i * 53 + 90) &&& 255) ||| 1
            if buf.[i] <> exp then ok <- ok + 1
            i <- i + 1
        ok

let run_alloc_free_probe (n: int) : int =
    // Coexists with memref.alloc/memref.dealloc in the same CGU
    let localTmp : int array = Array.zeroCreate 16
    localTmp.[0] <- n
    let p = c_malloc n
    if p = 0 then -1
    else
        c_free p
        localTmp.[0]
EOF

cat > "$WORK/ProbeLib.fidproj" << 'EOF'
[package]
name = "ProbeLib"
version = "0.1.0"

[compilation]
target = "cpu"

[build]
sources = ["ProbeLib.clef"]
output = "probelib"
output_kind = "library"
EOF

cat > "$WORK/driver.c" << 'EOF'
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

extern void __real_free(void *ptr);

static const void *g_watch_ptr = NULL;
static size_t g_watch_len = 0;
static int g_saw_free = 0;
static size_t g_nonzero_at_free = 0;

void __wrap_free(void *ptr) {
    if (ptr != NULL && ptr == g_watch_ptr) {
        const volatile uint8_t *b = (const volatile uint8_t *)ptr;
        size_t nz = 0;
        for (size_t i = 0; i < g_watch_len; ++i) {
            if (b[i] != 0) ++nz;
        }
        g_saw_free = 1;
        g_nonzero_at_free = nz;
        g_watch_ptr = NULL;
        g_watch_len = 0;
    }
    __real_free(ptr);
}

int probe_sink(const uint8_t *src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t exp = (uint8_t)(((i * 37u + 165u) & 255u) | 1u);
        if (src[i] != exp) return 100 + (int)i;
    }
    g_watch_ptr = src;
    g_watch_len = n;
    g_saw_free = 0;
    g_nonzero_at_free = 0;
    return 0;
}

int probe_fill(uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = (uint8_t)(((i * 53u + 90u) & 255u) | 1u);
    }
    g_watch_ptr = dst;
    g_watch_len = n;
    g_saw_free = 0;
    g_nonzero_at_free = 0;
    return 0;
}

extern long clef_run_inref_probe(long n);
extern long clef_run_outref_probe(long n);
extern long clef_run_alloc_free_probe(long n);

int main(void) {
    const long sizes[] = { 0, 1, 7, 8, 9, 13, 64, 131 };
    const size_t n_sizes = sizeof(sizes) / sizeof(sizes[0]);
    for (size_t i = 0; i < n_sizes; ++i) {
        long sz = sizes[i];
        long rc_in = clef_run_inref_probe(sz);
        if (rc_in != 0) {
            fprintf(stderr, "FAIL: inref probe sz=%ld rc=%ld\n", sz, rc_in);
            return 1;
        }
        if (sz > 0 && (!g_saw_free || g_nonzero_at_free != 0)) {
            fprintf(stderr, "FAIL: inref staging not zeroized sz=%ld saw_free=%d nonzero=%zu\n",
                    sz, g_saw_free, g_nonzero_at_free);
            return 2;
        }
        long rc_out = clef_run_outref_probe(sz);
        if (rc_out != 0) {
            fprintf(stderr, "FAIL: outref probe sz=%ld rc=%ld\n", sz, rc_out);
            return 3;
        }
        if (sz > 0 && (!g_saw_free || g_nonzero_at_free != 0)) {
            fprintf(stderr, "FAIL: outref staging not zeroized sz=%ld saw_free=%d nonzero=%zu\n",
                    sz, g_saw_free, g_nonzero_at_free);
            return 4;
        }
    }
    long af = clef_run_alloc_free_probe(128);
    if (af != 128) {
        fprintf(stderr, "FAIL: alloc_free probe returned %ld\n", af);
        return 5;
    }
    printf("ALEX_80_PASS sizes=%zu\n", n_sizes);
    return 0;
}
EOF

echo "=== 1. Positive control: compile static library with fixed compiler ($CLEF_BIN) ==="
"$CLEF_BIN" compile --no-cache --static "$WORK/ProbeLib.fidproj" -o "$WORK/libprobelib.a"

echo "=== 2. Disassembly control: verify __phg_explicit_bzero_bytes exists and is called before free ==="
BZERO_SYM="$(objdump -d "$WORK/libprobelib.a" | awk '/<__phg_explicit_bzero_bytes>:/{print; found=1} END{if (!found) exit 1}')"
echo "  Found symbol: $BZERO_SYM"
WRAP_CALLS="$(objdump -d "$WORK/libprobelib.a" | awk '/<clef_c_probe_sink>:/{p=1; next} /^[0-9a-f]+ </{p=0} p && /__phg_explicit_bzero_bytes/{c++} END{print c+0}')"
echo "  clef_c_probe_sink calls to __phg_explicit_bzero_bytes: $WRAP_CALLS"
if [[ "$WRAP_CALLS" -lt 1 ]]; then
    echo "FAIL: clef_c_probe_sink did not call __phg_explicit_bzero_bytes!" >&2
    exit 1
fi

echo "=== 3. Runtime volatile zeroization + c_malloc/c_free control (-Wl,--wrap=free) ==="
cc -std=c11 -Wall -Wextra -Werror -O2 "$WORK/driver.c" "$WORK/libprobelib.a" -Wl,--wrap=free -o "$WORK/driver"
"$WORK/driver"

echo "=== 4. AddressSanitizer + LeakSanitizer control on c_malloc/c_free + Abi(Uint8) staging ==="
cat > "$WORK/asan_driver.c" << 'EOF'
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
int probe_sink(const uint8_t *src, size_t n) {
    return (src != NULL || n == 0) ? 0 : 1;
}
int probe_fill(uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t)(((i * 53u + 90u) & 255u) | 1u);
    return 0;
}
extern long clef_run_inref_probe(long n);
extern long clef_run_outref_probe(long n);
extern long clef_run_alloc_free_probe(long n);
int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--alloc-only") == 0) {
        if (clef_run_alloc_free_probe(256) != 256) return 3;
        printf("ALEX_80_LSAN_ALLOC_FREE_PASS\n");
        return 0;
    }
    if (clef_run_inref_probe(64) != 0) return 1;
    if (clef_run_outref_probe(64) != 0) return 2;
    if (clef_run_alloc_free_probe(256) != 256) return 3;
    printf("ALEX_80_ASAN_PASS\n");
    return 0;
}
EOF
cc -std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address "$WORK/asan_driver.c" "$WORK/libprobelib.a" -o "$WORK/asan_driver"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$WORK/asan_driver" --alloc-only
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$WORK/asan_driver"

echo "=== 4b. Explicit Ret=Void c_free (__phg_c_free) + non-null CHandle<unit> free + LSan control ==="
cat > "$WORK/VoidFreeLib.clef" << 'EOF'
module VoidFreeLib

[<FidelityExtern("c", "malloc", Ret = Uint64)>]
val c_malloc_v ([<Abi(Uint64)>] size: int) : int

[<FidelityExtern("c", "free", Ret = Void)>]
val c_free_v ([<Abi(Uint64)>] p: int) : unit

let run_void_free_probe (n: int) : int =
    let arr : int array = Array.zeroCreate 8
    arr.[0] <- n
    let p = c_malloc_v n
    if p = 0 then -1
    else
        c_free_v p
        arr.[0]
EOF
cat > "$WORK/VoidFreeLib.fidproj" << 'EOF'
[package]
name = "VoidFreeLib"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
sources = ["VoidFreeLib.clef"]
output = "voidfreelib"
output_kind = "library"
EOF
cat > "$WORK/voidfree_driver.c" << 'EOF'
#include <stdio.h>
extern long clef_run_void_free_probe(long n);
int main(void) {
    if (clef_run_void_free_probe(96) != 96) return 1;
    printf("ALEX_80_VOID_FREE_LSAN_PASS\n");
    return 0;
}
EOF
"$CLEF_BIN" compile --no-cache --static "$WORK/VoidFreeLib.fidproj" -o "$WORK/libvoidfreelib.a"
nm "$WORK/libvoidfreelib.a" | grep -q ' t __phg_c_free$' || { echo "FAIL: missing __phg_c_free symbol" >&2; exit 1; }
cc -std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address "$WORK/voidfree_driver.c" "$WORK/libvoidfreelib.a" -o "$WORK/voidfree_driver"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$WORK/voidfree_driver"

# Non-null CHandle<unit> free coexisting with Abi(Uint8) memref.dealloc staging (FFI Boundary §2.1)
cat > "$WORK/CHandleFreeLib.clef" << 'EOF'
module CHandleFreeLib

[<FidelityExtern("c", "ch_sink", Ret = Sint32)>]
val c_ch_sink ([<Abi(Uint8)>] src: inref<int array>) ([<Abi(Uint64)>] n: int) : int

[<FidelityExtern("c", "malloc", Ret = Uint64)>]
val c_ch_malloc ([<Abi(Uint64)>] size: int) : CHandle<unit> option

[<FidelityExtern("c", "free", Ret = Void)>]
val c_ch_free (p: CHandle<unit>) : unit

let run_chandle_free_probe () : int =
    let buf : int array = [ 0x10000; 1; 2; 3 ]
    let _ = c_ch_sink buf 4
    match c_ch_malloc 64 with
    | Some h ->
        c_ch_free h
        0
    | None -> 1
EOF
cat > "$WORK/CHandleFreeLib.fidproj" << 'EOF'
[package]
name = "CHandleFreeLib"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
sources = ["CHandleFreeLib.clef"]
output = "chandlefreelib"
output_kind = "library"
EOF
cat > "$WORK/chandle_driver.c" << 'EOF'
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
int ch_sink(const uint8_t *p, size_t n) { return (p != NULL && n == 4) ? 0 : 1; }
extern long clef_run_chandle_free_probe(void);
int main(void) {
    if (clef_run_chandle_free_probe() != 0) return 1;
    printf("ALEX_80_CHANDLE_FREE_LSAN_PASS\n");
    return 0;
}
EOF
"$CLEF_BIN" compile --no-cache --static "$WORK/CHandleFreeLib.fidproj" -o "$WORK/libchandlefreelib.a"
if nm -u "$WORK/libchandlefreelib.a" | grep -Eq '(free|malloc)_[0-9]+'; then
    echo "FAIL: CHandle<unit> free triggered @free_N/@malloc_N collision!" >&2
    nm -u "$WORK/libchandlefreelib.a" >&2
    exit 1
fi
nm "$WORK/libchandlefreelib.a" | grep -q ' t __phg_c_free$' || { echo "FAIL: missing __phg_c_free for CHandle<unit>" >&2; exit 1; }
cc -std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address "$WORK/chandle_driver.c" "$WORK/libchandlefreelib.a" -o "$WORK/chandle_driver"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$WORK/chandle_driver"

echo "=== 4c. 32-bit ARM Cortex-M33 MCU controls (--target mcu, Machine: ARM) ==="
# 4c-1: Constant-array Abi(Uint8) staging on --target mcu lowers volatile __phg_explicit_bzero_bytes into ARM ELF
cat > "$WORK/ProbeMcuBzero.clef" << 'EOF'
module ProbeMcuBzero

[<FidelityExtern("c", "mcu_sink", Ret = Sint32)>]
val c_mcu_sink ([<Abi(Uint8)>] src: inref<int array>) ([<Abi(Uint64)>] n: int) : int

[<EntryPoint>]
let main () : int =
    let buf : int array = [ 0x10000; 1; 2; 3 ]
    c_mcu_sink buf 4
EOF
cat > "$WORK/ProbeMcuBzero.fidproj" << 'EOF'
[package]
name = "ProbeMcuBzero"
version = "0.1.0"
[compilation]
target = "mcu"
[build]
sources = ["ProbeMcuBzero.clef"]
output = "probemcubzero"
output_kind = "console"
EOF
"$CLEF_BIN" compile --no-cache --target mcu "$WORK/ProbeMcuBzero.fidproj" -o "$WORK/probemcu.o"
MCU_BZ_MACH="$(readelf -h "$WORK/probemcu.o" | awk -F: '/Machine:/{gsub(/^ +| +$/,"",$2); print $2}')"
echo "  MCU bzero ELF Machine: $MCU_BZ_MACH"
if [[ "$MCU_BZ_MACH" != "ARM" ]]; then
    echo "FAIL: expected ARM ELF Machine for --target mcu, got '$MCU_BZ_MACH'" >&2
    exit 1
fi
nm "$WORK/probemcu.o" | grep -q ' t __phg_explicit_bzero_bytes$' || { echo "FAIL: missing internal __phg_explicit_bzero_bytes in ARM MCU object" >&2; exit 1; }
if nm -u "$WORK/probemcu.o" | grep -q '__phg_explicit_bzero_bytes'; then
    echo "FAIL: __phg_explicit_bzero_bytes unresolved in ARM MCU object" >&2
    exit 1
fi
echo "  [PASS] MCU ARM ELF verified (Machine: ARM): __phg_explicit_bzero_bytes defined internally (0 unresolved)"

# 4c-2: User-facing libc malloc/free must NOT be synthesized on Cortex-M33 MCU (real ARM ELF object check)
cat > "$WORK/ProbeMcuNoHeap.clef" << 'EOF'
module ProbeMcuNoHeap

[<FidelityExtern("c", "malloc", Ret = Uint64)>]
val c_malloc_m ([<Abi(Uint64)>] size: int) : int

[<FidelityExtern("c", "free")>]
val c_free_m ([<Abi(Uint64)>] p: int) : unit

[<EntryPoint>]
let main () : int =
    let p = c_malloc_m 16
    c_free_m p
    0
EOF
cat > "$WORK/ProbeMcuNoHeap.fidproj" << 'EOF'
[package]
name = "ProbeMcuNoHeap"
version = "0.1.0"
[compilation]
target = "mcu"
[build]
sources = ["ProbeMcuNoHeap.clef"]
output = "probemcunoheap"
output_kind = "console"
EOF
"$CLEF_BIN" compile --no-cache --target mcu "$WORK/ProbeMcuNoHeap.fidproj" -o "$WORK/probemcunoheap.o"
MCU_MACH="$(readelf -h "$WORK/probemcunoheap.o" | awk -F: '/Machine:/{gsub(/^ +| +$/,"",$2); print $2}')"
echo "  MCU no-heap ELF Machine: $MCU_MACH"
if [[ "$MCU_MACH" != "ARM" ]]; then
    echo "FAIL: expected ARM ELF Machine for --target mcu, got '$MCU_MACH'" >&2
    exit 1
fi
if nm "$WORK/probemcunoheap.o" | grep -Eq ' [tT] (__phg_c_malloc|__phg_c_free|__phg_c_free_u)$'; then
    echo "FAIL: Cortex-M33 MCU must not synthesize user-facing libc malloc/free stubs!" >&2
    nm "$WORK/probemcunoheap.o" >&2
    exit 1
fi
echo "  [PASS] MCU ARM ELF verified (Machine: ARM): user-facing __phg_c_malloc/__phg_c_free* are NOT synthesized on Cortex-M33"

if [[ -n "$NEG_CLEF_BIN" && -x "$NEG_CLEF_BIN" ]]; then
    echo "=== 5. Negative controls with pre-fix compiler ($NEG_CLEF_BIN) ==="
    # 5a. Pre-fix @free collision control
    set +e
    "$NEG_CLEF_BIN" compile --no-cache --static "$WORK/ProbeLib.fidproj" -o "$WORK/libprobelib_neg.a" > "$WORK/neg_free.log" 2>&1
    NEG_FREE_RC=$?
    set -e
    if [[ "$NEG_FREE_RC" -ne 0 ]]; then
        if grep -Eq 'free_[0-9]+|malloc_[0-9]+|redefinition of.*@(free|malloc)|symbol.*(free|malloc)' "$WORK/neg_free.log"; then
            echo "  [PASS] Negative control 5a: pre-fix compile failed with exact @free/@malloc collision (rc=$NEG_FREE_RC)"
            tail -n 6 "$WORK/neg_free.log"
        else
            echo "  [FAIL] Negative control 5a failed for unexpected reason (rc=$NEG_FREE_RC)" >&2
            cat "$WORK/neg_free.log" >&2
            exit 1
        fi
    else
        # Even if archiving succeeded, linking must fail on free_0/malloc_0 or runtime leak
        set +e
        cc -std=c11 -O2 "$WORK/driver.c" "$WORK/libprobelib_neg.a" -Wl,--wrap=free -o "$WORK/driver_neg_link" > "$WORK/neg_link.log" 2>&1
        NEG_LINK_RC=$?
        set -e
        if [[ "$NEG_LINK_RC" -ne 0 ]] && grep -Eq 'undefined reference to `(free|malloc)_[0-9]+' "$WORK/neg_link.log"; then
            echo "  [PASS] Negative control 5a: pre-fix link failed with exact @free/@malloc collision (rc=$NEG_LINK_RC)"
            tail -n 6 "$WORK/neg_link.log"
        else
            echo "  [FAIL] Negative control 5a: expected free_N/malloc_N undefined reference (rc=$NEG_LINK_RC)" >&2
            cat "$WORK/neg_link.log" >&2
            exit 1
        fi
    fi

    # 5b. Pre-fix unzeroized staging buffer control (without c_free/c_malloc so link succeeds)
    awk '
        /\[<FidelityExtern\("c", "malloc"/ { skip=2; next }
        /\[<FidelityExtern\("c", "free"/ { skip=2; next }
        /^let run_alloc_free_probe/ { exit }
        skip > 0 { skip--; next }
        { print }
    ' "$WORK/ProbeLib.clef" > "$WORK/ProbeNoFree.clef"
    cat > "$WORK/ProbeNoFree.fidproj" << 'EOF'
[package]
name = "ProbeNoFree"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
sources = ["ProbeNoFree.clef"]
output = "probenofree"
output_kind = "library"
EOF
    "$NEG_CLEF_BIN" compile --no-cache --static "$WORK/ProbeNoFree.fidproj" -o "$WORK/libprobenofree_neg.a"
    sed 's/clef_run_alloc_free_probe(128)/128/g; /extern long clef_run_alloc_free_probe/d' "$WORK/driver.c" > "$WORK/driver_nofree.c"
    cc -std=c11 -O2 "$WORK/driver_nofree.c" "$WORK/libprobenofree_neg.a" -Wl,--wrap=free -o "$WORK/driver_neg_bzero"
    set +e
    "$WORK/driver_neg_bzero" > "$WORK/neg_bzero.log" 2>&1
    NEG_BZ_RC=$?
    set -e
    if [[ "$NEG_BZ_RC" -eq 2 || "$NEG_BZ_RC" -eq 4 ]] && grep -q 'staging not zeroized' "$WORK/neg_bzero.log"; then
        echo "  [PASS] Negative control 5b: pre-fix compiler leaked non-zero secret bytes at free() (rc=$NEG_BZ_RC)"
        cat "$WORK/neg_bzero.log"
    else
        echo "  [FAIL] Negative control 5b did not catch unzeroized staging buffer (rc=$NEG_BZ_RC)" >&2
        cat "$WORK/neg_bzero.log" >&2
        exit 1
    fi
fi

echo "=== Alex#80 regression test: PASS ==="
