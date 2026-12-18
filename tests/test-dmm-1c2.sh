#!/usr/bin/env bash
# Discriminating DTS+DMM verification suite for Tranche 1C-2 (Composer#221 + clef#248):
# 1. Synchronous FnFlag.Extern borrow non-escape (inref/outref/byref + [<NullTerminated>]) + retaining-extern fail-closed negatives + ProofKernel contract fault injection.
# 2. FnFlag.Lambda + CallKind.FnLambda param escape (pos + neg) + dual-source If view borrows + 3-source fail-closed neg + If-joined owned heap producers + multi-stmt Block dangling-ref guard.
# 3. clef#248 anonymous scalar-element ArrComp.ForIn domain reclamation (direct, filtered, view-wrapped) + reference-element fail-closed negative.
# 4. FnFlag.ReturnsFreshOwned factory reclamation (arrays, strings, records, DU, Tuple, let/match/LetTup/Field/OptDefault/OptIssome/call args) + isUnboxedOptTy (0-alloc vector<{2|4}xi64>) + fail-closed negatives.
# 5. Heap-free --target mcu CCS8030 gate preservation across all new dynamic patterns (arrays, factories, ArrComp, Record, Tuple, Option).
set -euo pipefail

CLEF_BIN="${CLEF_BIN:-${1:-clef}}"
WORK_DIR="${DMM_1C2_WORK_DIR:-$(mktemp -d /tmp/dmm-1c2-suite.XXXXXX)}"
KEEP_WORK="${DMM_1C2_KEEP:-0}"
cleanup() {
    if [ "$KEEP_WORK" != "1" ]; then
        rm -rf "$WORK_DIR"
    fi
}
trap cleanup EXIT

PASS=0
FAIL=0
pass() { echo "  [PASS] $1"; PASS=$((PASS + 1)); }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL + 1)); }

build_asan_driver() {
    local clef_file="$1"
    local name="$2"
    local entry_sym="$3"
    local dir="$WORK_DIR/$name"
    mkdir -p "$dir"
    cp "$clef_file" "$dir/Mod.clef"
    cat > "$dir/Mod.fidproj" <<EOF
[package]
name = "$name"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
sources = ["Mod.clef"]
output = "lib${name}.a"
output_kind = "library"
EOF
    "$CLEF_BIN" compile --no-cache --emit-ir "$dir/Mod.fidproj" -o "$dir/${name}.mlir" >/dev/null
    "$CLEF_BIN" compile --static --no-cache "$dir/Mod.fidproj" -o "$dir/lib${name}.a" >/dev/null
    cat > "$dir/driver.c" <<EOF
#include <stdio.h>
extern long ${entry_sym}(void);
int main(void) {
    long r = ${entry_sym}();
    if (r != 0) {
        fprintf(stderr, "FAIL: ${entry_sym} returned %ld\n", r);
        return 1;
    }
    return 0;
}
EOF
    cc -std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address "$dir/driver.c" "$dir/lib${name}.a" -o "$dir/driver" -lm
    echo "$dir/driver"
}

echo "=== Section 1: Extern Synchronous Borrows + ProofKernel Contract Fault Injection ==="
cat > "$WORK_DIR/sec1_extern.clef" <<'EOF'
module Sec1Extern

[<FidelityExtern("c", "explicit_bzero")>]
val c_bzero ([<Abi(Uint64)>] dst: byref<int array>) ([<Abi(Uint64)>] n: int) : unit

[<FidelityExtern("c", "strlen", Ret = Uint64)>]
val c_strlen ([<NullTerminated>] s: string) : int

let wipeDynamic (n: int) : int =
    let buf : int array = Array.zeroCreate n
    let mutable i = 0
    while i < n do
        buf.[i] <- i + 3
        i <- i + 1
    let sum = buf.[0] + buf.[n - 1]
    c_bzero buf (n * 8)
    sum

let measureDynamicStr (n: int) : int =
    let raw : int array = Array.zeroCreate n
    let mutable i = 0
    while i < n do
        raw.[i] <- 65 + (i &&& 15)
        i <- i + 1
    let s = String.fromBytes raw
    c_strlen s

let runSec1 () : int =
    let mutable acc = 0
    let mutable k = 0
    while k < 50 do
        acc <- acc + wipeDynamic (32 + (k &&& 7))
        acc <- acc + measureDynamicStr (16 + (k &&& 7))
        k <- k + 1
    if acc > 0 then 0 else 1
EOF

BIN1="$(build_asan_driver "$WORK_DIR/sec1_extern.clef" sec1_extern clef_runSec1)"
if ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$BIN1"; then
    pass "Sec1: byref<int array> + [<NullTerminated>] string extern borrows pass ASan+LSan with 0 bytes leaked"
else
    fail "Sec1: extern borrow positive control failed ASan/LSan"
fi

# Exact-reason retaining-extern negative controls:
# Non-borrow raw array/view extern parameters and Option<ReadOnlyView>-returning externs MUST fail closed (0 deallocs at caller).
cat > "$WORK_DIR/sec1_extern_neg.clef" <<'EOF'
module Sec1ExternNeg

[<FidelityExtern("c", "strnlen", Ret = Uint64)>]
val c_raw_arr (buf: int array) ([<Abi(Uint64)>] maxlen: int) : int

[<FidelityExtern("c", "memchr")>]
val c_ret_opt_view ([<Abi(Uint64)>] buf: inref<int array>) ([<Abi(Sint32)>] c: int) ([<Abi(Uint64)>] n: int) : Option<ReadOnlyView<int>>

let callRawArr (n: int) : int =
    let raw : int array = Array.zeroCreate n
    c_raw_arr raw 0

let callRetOptView (n: int) : int =
    let raw : int array = Array.zeroCreate n
    let optV = c_ret_opt_view raw 0 0
    if Option.isSome optV then 1 else 0

let runSec1Neg () : int =
    let a = callRawArr 4
    let b = callRetOptView 4
    if a >= 0 && b >= 0 then 0 else 1
EOF
"$CLEF_BIN" compile --no-cache --emit-ir "$WORK_DIR/sec1_extern_neg.clef" -o "$WORK_DIR/sec1_extern_neg.mlir" >/dev/null 2>&1 || {
    mkdir -p "$WORK_DIR/sec1_extern_neg"
    cp "$WORK_DIR/sec1_extern_neg.clef" "$WORK_DIR/sec1_extern_neg/Mod.clef"
    cat > "$WORK_DIR/sec1_extern_neg/Mod.fidproj" <<'EOF'
[package]
name = "sec1_extern_neg"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
sources = ["Mod.clef"]
output = "libsec1_extern_neg.a"
output_kind = "library"
EOF
    "$CLEF_BIN" compile --no-cache --emit-ir "$WORK_DIR/sec1_extern_neg/Mod.fidproj" -o "$WORK_DIR/sec1_extern_neg.mlir" >/dev/null
}
RAW_DEALLOCS=$(awk '/func\.func @clef_callRawArr\(/{f=1} f && /memref\.dealloc/{c++} f && /^  \}/{print c+0; f=0}' "$WORK_DIR/sec1_extern_neg.mlir")
ROPT_DEALLOCS=$(awk '/func\.func @clef_callRetOptView\(/{f=1} f && /memref\.dealloc/{c++} f && /^  \}/{print c+0; f=0}' "$WORK_DIR/sec1_extern_neg.mlir")
if [ "${RAW_DEALLOCS:-99}" = "0" ] && [ "${ROPT_DEALLOCS:-99}" = "0" ]; then
    pass "Sec1 negative: non-borrow raw extern and Option<ReadOnlyView>-returning extern fail closed (0 caller memref.dealloc)"
else
    fail "Sec1 negative: retaining-extern fail-closed check failed (raw=${RAW_DEALLOCS:-?}, optView=${ROPT_DEALLOCS:-?})"
fi

# Live-extracted ProofKernel fault-injection controls for phgExternParamSafeBorrow
PHG_SRC="/home/hhh/repos/clef/src/Clef.Compiler.Service/Baker/PhgBuilder.clef"
LIVE_HDR="$(awk '/^let phgExternParamSafeBorrow /{in_fn=1} in_fn{if (/^    if isJsForeign/) exit; print}' "$PHG_SRC")"
LIVE_BODY="$(awk '/^let phgExternParamSafeBorrow /{in_fn=1} in_fn && /^    if isJsForeign/{in_b=1} in_b{if (/^$/ || /^\/\/\//) exit; print}' "$PHG_SRC")"
run_pk_probe() {
    local body="$1"
    local expect_ok="$2"
    local label="$3"
    local pdir="$WORK_DIR/pk_${label}"
    mkdir -p "$pdir"
    {
        echo "module PkProbe"
        printf '%s\n' "$LIVE_HDR"
        printf '%s\n' "$body"
    } > "$pdir/PkProbe.clef"
    cat > "$pdir/PkProbe.fidproj" <<'EOF'
[package]
name = "PkProbe"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
sources = ["PkProbe.clef"]
output = "pkprobe"
output_kind = "library"
EOF
    if "$CLEF_BIN" compile "$pdir/PkProbe.fidproj" --check-only --analysis --no-cache > "$pdir/out.txt" 2>&1; then
        if [ "$expect_ok" = "1" ]; then
            pass "Sec1 PK: live phgExternParamSafeBorrow contract discharges cleanly ($label)"
        else
            fail "Sec1 PK: mutated phgExternParamSafeBorrow unexpectedly accepted ($label)"
        fi
    else
        if [ "$expect_ok" = "0" ] && grep -q 'CCS8483' "$pdir/out.txt"; then
            pass "Sec1 PK: mutated phgExternParamSafeBorrow refuted with CCS8483 ($label)"
        else
            fail "Sec1 PK: unexpected outcome for $label: $(head -n 3 "$pdir/out.txt")"
        fi
    fi
}
run_pk_probe "$LIVE_BODY" 1 "live_valid"
run_pk_probe "    if retIsBorrow = 0 then (if isNtStr = 1 || isPassRefTracked = 1 then 1 else 0) else 0" 0 "drop_js_guard"
run_pk_probe "    if isJsForeign = 0 then (if isNtStr = 1 || isPassRefTracked = 1 then 1 else 0) else 0" 0 "drop_ret_borrow_guard"
run_pk_probe "    1" 0 "const_one"

echo "=== Section 2: FnFlag.Lambda Param Escape + Dual-Source If View Borrows + If-Joined Producers + Multi-Stmt Block Guard ==="
cat > "$WORK_DIR/sec2_lsan_zero.clef" <<'EOF'
module Sec2LsanZero

let sumView (v: ReadOnlyView<int>) : int =
    let n = View.length v
    let mutable s = 0
    let mutable i = 0
    while i < n do
        s <- s + v.[i]
        i <- i + 1
    s

let runOne (n: int) (flag: bool) : int =
    let mutable total = 0
    let absorbOne (v: ReadOnlyView<int>) : unit =
        total <- total + sumView v
    let a : int array = Array.zeroCreate n
    let b : int array = Array.zeroCreate n
    let mutable i = 0
    while i < n do
        a.[i] <- i + 1
        b.[i] <- i + 2
        i <- i + 1
    let joinedV =
        if flag then View.asReadOnly (View.ofArray a)
        else View.slice 0 (n - 1) (View.asReadOnly (View.ofArray b))
    absorbOne joinedV
    let joinedBuf : int array =
        if n > 4 then Array.zeroCreate n
        else Array.zeroCreate 0
    total + joinedBuf.Length

let runSec2Zero () : int =
    let mutable acc = 0
    let mutable k = 0
    while k < 40 do
        acc <- acc + runOne (12 + (k &&& 7)) ((k &&& 1) = 0)
        k <- k + 1
    if acc > 0 then 0 else 1
EOF
BIN2Z="$(build_asan_driver "$WORK_DIR/sec2_lsan_zero.clef" sec2_lsan_zero clef_runSec2Zero)"
if ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$BIN2Z"; then
    pass "Sec2: nested lambda + dual-source If view + If-joined producer pass ASan+LSan with 0 bytes leaked"
else
    fail "Sec2: LSan detected leaks on nested lambda / If view / If-joined producer"
fi

cat > "$WORK_DIR/sec2_block_guard.clef" <<'EOF'
module Sec2BlockGuard

let consumeArr (xs: int array) : int =
    if xs.Length > 0 then xs.[0] else 0

let multiStmtBlockGuard (n: int) (flag: bool) (fallback: int array) : int =
    consumeArr (
        if flag then
            let tmp : int array = Array.zeroCreate n
            tmp.[0] <- 77
            tmp
        else fallback
    )

let lambdaParamEscapeNeg (n: int) : int array =
    let idLam (xs: int array) : int array = xs
    let localArr : int array = Array.zeroCreate n
    localArr.[0] <- 33
    idLam localArr

let threeSrcIfViewNeg (n: int) (sel: int) : int =
    let a : int array = Array.zeroCreate n
    let b : int array = Array.zeroCreate n
    let c : int array = Array.zeroCreate n
    a.[0] <- 11; b.[0] <- 22; c.[0] <- 33
    let v =
        if sel = 0 then View.asReadOnly (View.ofArray a)
        elif sel = 1 then View.asReadOnly (View.ofArray b)
        else View.asReadOnly (View.ofArray c)
    v.[0]

let runSec2Guard () : int =
    let fb : int array = Array.zeroCreate 4
    fb.[0] <- 5
    let g1 = multiStmtBlockGuard 8 true fb
    let g2 = multiStmtBlockGuard 8 false fb
    let escaped = lambdaParamEscapeNeg 4
    let v0 = threeSrcIfViewNeg 4 0
    let v1 = threeSrcIfViewNeg 4 1
    let v2 = threeSrcIfViewNeg 4 2
    if g1 = 77 && g2 = 5 && escaped.[0] = 33 && v0 = 11 && v1 = 22 && v2 = 33 then 0 else 1
EOF
BIN2G="$(build_asan_driver "$WORK_DIR/sec2_block_guard.clef" sec2_block_guard clef_runSec2Guard)"
LAM_ESC_DEALLOCS=$(awk '/func\.func @clef_lambdaParamEscapeNeg\(/{f=1} f && /memref\.dealloc/{c++} f && /^  \}/{print c+0; f=0}' "$WORK_DIR/sec2_block_guard/sec2_block_guard.mlir")
THREE_SRC_DEALLOCS=$(awk '/func\.func @clef_threeSrcIfViewNeg\(/{f=1} f && /memref\.dealloc/{c++} f && /^  \}/{print c+0; f=0}' "$WORK_DIR/sec2_block_guard/sec2_block_guard.mlir")
if ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$BIN2G" && [ "${LAM_ESC_DEALLOCS:-99}" = "0" ] && [ "${THREE_SRC_DEALLOCS:-99}" = "0" ]; then
    pass "Sec2 negatives: multi-stmt Block guard, lambda param-escape (0 deallocs), and 3-source If view fail-closed (0 deallocs) pass ASan"
else
    fail "Sec2 negatives: guard check failed (lamDeallocs=${LAM_ESC_DEALLOCS:-?}, threeSrcDeallocs=${THREE_SRC_DEALLOCS:-?})"
fi

echo "=== Section 3: clef#248 Anonymous Scalar-Element ArrComp.ForIn Domain Reclamation ==="
cat > "$WORK_DIR/sec3_clef248.clef" <<'EOF'
module Sec3Clef248

let runScalarDomains (n: int) : int =
    let a = [ for x in Array.create n 7 -> x + 1 ]
    let b = [ for x in Array.create n 5 do if x > 3 then yield x * 2 ]
    let c = [ for x in View.slice 1 (n - 2) (View.asReadOnly (View.ofArray (Array.create n 9))) -> x - 1 ]
    a.[0] + b.Length + c.[0]

let runSec3 () : int =
    let mutable s = 0
    let mutable i = 0
    while i < 30 do
        s <- s + runScalarDomains (10 + (i &&& 7))
        i <- i + 1
    if s > 0 then 0 else 1
EOF
BIN3="$(build_asan_driver "$WORK_DIR/sec3_clef248.clef" sec3_clef248 clef_runSec3)"
if ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$BIN3"; then
    pass "Sec3 (clef#248): direct, filtered, and view-wrapped anonymous scalar ArrComp.ForIn domains pass ASan+LSan with 0 bytes leaked"
else
    fail "Sec3 (clef#248): LSan detected leak on anonymous scalar ArrComp.ForIn domain"
fi

cat > "$WORK_DIR/sec3_clef248_ref_neg.clef" <<'EOF'
module Sec3Clef248RefNeg

let runRefDomain (n: int) : int =
    let rows = [ for r in Array.create n (Array.create 2 42) -> r ]
    rows.Length + rows.[0].[0]

let runSec3Neg () : int =
    if runRefDomain 5 = 47 then 0 else 1
EOF
BIN3N="$(build_asan_driver "$WORK_DIR/sec3_clef248_ref_neg.clef" sec3_clef248_ref_neg clef_runSec3Neg)"
if [ -n "${DMM_1C2_DUMP_REF_MLIR:-}" ]; then
    awk '/func\.func @clef_runRefDomain\(/{f=1} f{print} f && /^  \}/{f=0}' "$WORK_DIR/sec3_clef248_ref_neg/sec3_clef248_ref_neg.mlir" > "$DMM_1C2_DUMP_REF_MLIR"
fi
# Exact SSA-identity proof:
# 1. Bind dom_ssa from the FIRST memref.dim (the comprehension loop bound, never overwritten by rows.Length).
# 2. Verify dom_ssa is loaded inside the comprehension loop (dom_loaded=1).
# 3. Verify the subsequent rows.Length memref.dim targets a distinct out_ssa (dom_ssa != out_ssa).
# 4. Verify dom_ssa is NEVER passed to memref.dealloc (dom_freed=0) and ONLY out_ssa is freed (out_freed=1, dealloc_cnt=1).
REF_SSA_CHECK=$(awk '
    /func\.func @clef_runRefDomain\(/ { f=1; next }
    f && /^  \}/ { f=0 }
    f && /memref\.dim / {
        if (match($0, /memref\.dim (%[0-9a-zA-Z_]+)/, m)) {
            dim_idx++
            if (dim_idx == 1) dom_ssa = m[1]
            else if (dim_idx == 2) out_ssa = m[1]
        }
    }
    f && dom_ssa != "" && /memref\.load / {
        if (index($0, "memref.load " dom_ssa "[") > 0) dom_loaded = 1
    }
    f && /memref\.dealloc / {
        if (match($0, /memref\.dealloc (%[0-9a-zA-Z_]+)/, m)) {
            dealloc_cnt++
            if (m[1] == dom_ssa) dom_freed = 1
            if (m[1] == out_ssa) out_freed = 1
        }
    }
    END {
        distinct = (dom_ssa != "" && out_ssa != "" && dom_ssa != out_ssa) ? 1 : 0
        printf "dom_ssa=%s out_ssa=%s distinct=%d dom_loaded=%d dom_freed=%d out_freed=%d dealloc_cnt=%d\n", \
            (dom_ssa==""?"NONE":dom_ssa), (out_ssa==""?"NONE":out_ssa), distinct, dom_loaded+0, dom_freed+0, out_freed+0, dealloc_cnt+0
    }
' "$WORK_DIR/sec3_clef248_ref_neg/sec3_clef248_ref_neg.mlir")
if ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$BIN3N" \
   && echo "$REF_SSA_CHECK" | grep -q 'distinct=1' \
   && echo "$REF_SSA_CHECK" | grep -q 'dom_loaded=1' \
   && echo "$REF_SSA_CHECK" | grep -q 'dom_freed=0' \
   && echo "$REF_SSA_CHECK" | grep -q 'out_freed=1' \
   && echo "$REF_SSA_CHECK" | grep -qE 'dealloc_cnt=1($|[[:space:]])'; then
    pass "Sec3 (clef#248 negative): reference-element ArrComp.ForIn domain SSA never freed and output SSA freed once ($REF_SSA_CHECK)"
else
    fail "Sec3 (clef#248 negative): reference-element ArrComp.ForIn domain SSA check failed ($REF_SSA_CHECK)"
fi

echo "=== Section 4: FnFlag.ReturnsFreshOwned Factory Reclamation + isUnboxedOptTy + Fail-Closed Negatives ==="
cat > "$WORK_DIR/sec4_factories_zero.clef" <<'EOF'
module Sec4FactoriesZero

type PairRec = { A: int; B: int; C: int }
type TagErr = | ErrA | ErrB
type BoxedErr = | BoxErr of int
type HeavyRes = | HrOk of int | HrErr of int * int

let mkArr (n: int) : int array =
    let dst : int array = Array.zeroCreate n
    let mutable i = 0
    while i < n do
        dst.[i] <- i + 1
        i <- i + 1
    dst

let mkStr (n: int) : string =
    let raw : int array = Array.zeroCreate n
    let mutable i = 0
    while i < n do
        raw.[i] <- 97 + (i &&& 7)
        i <- i + 1
    String.fromBytes raw

let mkRec (x: int) : PairRec =
    { A = x; B = x + 1; C = x + 2 }

let mkHeavy (x: int) : HeavyRes =
    if x >= 0 then HrOk x else HrErr (x, -x)

let mkTup (x: int) : int * int =
    (x, x * 2)

let sharedOptPayload : PairRec = { A = 10; B = 20; C = 30 }

let mkOptRec (shared: PairRec) (x: int) : Option<PairRec> =
    if x >= 0 then Some shared else None

let checkUnboxedOpt (x: int) : int =
    let mutable o1 : Option<int> = None
    let mutable o2 : Option<TagErr> = None
    let mutable o3 : Option<BoxedErr> = None
    if x > 0 then
        o1 <- Some x
        o2 <- Some ErrB
        o3 <- Some (BoxErr x)
    let v1 = Option.defaultValue 0 o1
    let v2 = match o2 with | Some ErrB -> 2 | Some ErrA -> 1 | None -> 0
    let v3 = match o3 with | Some (BoxErr k) -> k | None -> 0
    v1 + v2 + v3

let sumArr (xs: int array) : int =
    let mutable s = 0
    let mutable i = 0
    while i < xs.Length do
        s <- s + xs.[i]
        i <- i + 1
    s

let runSec4Zero () : int =
    let mutable acc = 0
    let mutable i = 0
    while i < 60 do
        let a = mkArr (16 + (i &&& 7))
        acc <- acc + sumArr a
        acc <- acc + sumArr (mkArr 10)
        let s = mkStr (12 + (i &&& 7))
        acc <- acc + s.Length
        let r = mkRec i
        acc <- acc + r.A + r.C
        acc <- acc + (mkRec i).B
        let (t0, t1) = mkTup i
        acc <- acc + t0 + t1
        acc <- acc + checkUnboxedOpt i
        acc <- acc + (match mkHeavy (if (i &&& 1) = 0 then i else -1) with | HrOk v -> v | HrErr (u, v) -> u + v)
        let h = mkHeavy i
        acc <- acc + (match h with | HrOk v -> v | HrErr (u, v) -> u + v)
        let chosenRec = Option.defaultValue sharedOptPayload (mkOptRec sharedOptPayload (if (i &&& 1) = 0 then i else -1))
        acc <- acc + chosenRec.A + chosenRec.B
        if Option.isSome (mkOptRec sharedOptPayload i) then acc <- acc + 1
        i <- i + 1
    if acc > 0 then 0 else 1
EOF

BIN4Z="$(build_asan_driver "$WORK_DIR/sec4_factories_zero.clef" sec4_factories_zero clef_runSec4Zero)"
if ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$BIN4Z"; then
    pass "Sec4: ReturnsFreshOwned (arr/str/rec/tup/DU/OptDefault/OptIssome) + isUnboxedOptTy pass ASan+LSan with 0 bytes leaked"
else
    fail "Sec4: LSan detected leaks on ReturnsFreshOwned / isUnboxedOptTy"
fi

OPT_ALLOCS=$(awk '/func\.func @clef_checkUnboxedOpt\(/{f=1} f && /memref\.alloc\(/{c++} f && /^  \}/{print c+0; f=0}' "$WORK_DIR/sec4_factories_zero/sec4_factories_zero.mlir")
OPT_VECS=$(awk '/func\.func @clef_checkUnboxedOpt\(/{f=1} f && /vector<[24]xi64>/{c++} f && /^  \}/{print c+0; f=0}' "$WORK_DIR/sec4_factories_zero/sec4_factories_zero.mlir")
if [ "${OPT_ALLOCS:-99}" = "0" ] && [ "${OPT_VECS:-0}" -gt 0 ]; then
    pass "Sec4: isUnboxedOptTy verified in MLIR (0 memref.alloc, ${OPT_VECS} vector<{2|4}xi64> ops in checkUnboxedOpt)"
else
    fail "Sec4: isUnboxedOptTy MLIR check failed (allocs=${OPT_ALLOCS:-?}, vecs=${OPT_VECS:-?})"
fi

cat > "$WORK_DIR/sec4_negatives.clef" <<'EOF'
module Sec4Negatives

type PairRec = { X: int; Y: int }
type Holder = { Inner: int array; Rec: PairRec }
type HeavyRes = | HrOk of int | HrErr of int * int

let saved : int array array = Array.create 4 (Array.zeroCreate 0)

let mixedStr (flag: bool) : string =
    if flag then "static_rodata_literal"
    else
        let b : int array = Array.zeroCreate 4
        b.[0] <- 65; b.[1] <- 66; b.[2] <- 67; b.[3] <- 68
        String.fromBytes b

let aliasingFactory (n: int) : int array =
    let dst : int array = Array.zeroCreate n
    dst.[0] <- 99
    saved.[0] <- dst
    dst

let mkHeavy (x: int) : HeavyRes =
    if x >= 0 then HrOk x else HrErr (x, 1)

let catchAllPassthrough (x: int) : HeavyRes =
    match mkHeavy x with
    | HrOk v -> HrOk (v + 1)
    | err -> err

let mkPair (x: int) : PairRec = { X = x; Y = x + 1 }

let mkHolder (x: int) : Holder =
    let p = mkPair x
    let a = Array.zeroCreate 4
    a.[0] <- x
    { Inner = a; Rec = p }

let mkOptPair (x: int) : Option<PairRec> =
    if x >= 0 then Some { X = x; Y = x + 1 } else None

let optDefaultVarAliasNeg (x: int) : int =
    let opt = mkOptPair x
    let d1 = Option.defaultValue { X = 0; Y = 0 } opt
    let d2 = Option.defaultValue { X = 0; Y = 0 } opt
    d1.X + d2.Y

let patCtorBinderEscapeNeg (x: int) : PairRec =
    match mkOptPair x with
    | Some p -> p
    | None -> { X = 0; Y = 0 }

let rec selfRecNoCircularFresh (n: int) : int array =
    if n <= 0 then Array.create 8 1
    else selfRecNoCircularFresh (n - 1)

let callSelfRecNeg (n: int) : int =
    let a = selfRecNoCircularFresh n
    a.[0]

let runSec4Neg () : int =
    let s1 = mixedStr true
    let s2 = mixedStr false
    let a = aliasingFactory 4
    let h = mkHolder 17
    let c = catchAllPassthrough (-3)
    let cv = match c with | HrOk v -> v | HrErr (u, v) -> u + v
    let od = optDefaultVarAliasNeg 10
    let pe = patCtorBinderEscapeNeg 25
    let sr = callSelfRecNeg 2
    if s1.Length = 21 && s2.Length = 4 && a.[0] = 99 && saved.[0].[0] = 99 && h.Inner.[0] = 17 && h.Rec.X = 17 && cv = -2 && od = 21 && pe.X = 25 && pe.Y = 26 && sr = 1 then 0 else 1
EOF

BIN4N="$(build_asan_driver "$WORK_DIR/sec4_negatives.clef" sec4_negatives clef_runSec4Neg)"
SELFREC_DEALLOCS=$(awk '/func\.func @clef_callSelfRecNeg\(/{f=1} f && /memref\.dealloc/{c++} f && /^  \}/{print c+0; f=0}' "$WORK_DIR/sec4_negatives/sec4_negatives.mlir")
if ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$BIN4N" && [ "${SELFREC_DEALLOCS:-99}" = "0" ]; then
    pass "Sec4 negatives: mixed .rodata/heap, aliasing-before-return, catch-all match, OptDefault var alias, PatCtor payload escape, self-rec least-fixed-point (0 deallocs), and escaping record field pass ASan"
else
    fail "Sec4 negatives: ASan or self-rec least-fixed-point check failed (selfRecDeallocs=${SELFREC_DEALLOCS:-?})"
fi

echo "=== Section 5: Heap-Free --target mcu CCS8030 Gate Preservation ==="
run_mcu_neg() {
    local label="$1"
    local code="$2"
    local mdir="$WORK_DIR/mcu_${label}"
    mkdir -p "$mdir"
    printf '%s\n' "$code" > "$mdir/McuNeg.clef"
    cat > "$mdir/McuNeg.fidproj" <<EOF
[package]
name = "McuNeg"
version = "0.1.0"
[compilation]
target = "mcu"
[build]
sources = ["McuNeg.clef"]
output = "mcuneg_${label}"
EOF
    if "$CLEF_BIN" compile --target mcu --no-cache "$mdir/McuNeg.fidproj" -o "$mdir/mcuneg.o" > "$mdir/out.txt" 2>&1; then
        fail "Sec5 MCU: $label unexpectedly bypassed CCS8030"
    elif grep -q 'CCS8030' "$mdir/out.txt"; then
        pass "Sec5 MCU: $label rejected with CCS8030"
    else
        fail "Sec5 MCU: $label failed without CCS8030: $(head -n 3 "$mdir/out.txt")"
    fi
}

run_mcu_neg "if_joined" 'module McuNeg
let run (n: int) : int =
    let b : int array = if n > 0 then Array.zeroCreate n else Array.zeroCreate 0
    b.Length
[<EntryPoint>]
let main () : int = run 8'

run_mcu_neg "factory_arr" 'module McuNeg
let mkArr (n: int) : int array =
    let d : int array = Array.zeroCreate n
    d
[<EntryPoint>]
let main () : int =
    let a = mkArr 8
    a.Length'

run_mcu_neg "clef248_anon_forin" 'module McuNeg
let run (n: int) : int =
    let xs = [ for x in Array.create n 3 -> x + 1 ]
    xs.Length
[<EntryPoint>]
let main () : int = run 8'

run_mcu_neg "factory_rec" 'module McuNeg
type R = { A: int; B: int; C: int }
let mkR (x: int) : R = { A = x; B = x + 1; C = x + 2 }
[<EntryPoint>]
let main () : int =
    let r = mkR 5
    r.A + r.C'

run_mcu_neg "factory_tup" 'module McuNeg
let mkT (x: int) : int * int = (x, x + 1)
[<EntryPoint>]
let main () : int =
    let (a, b) = mkT 5
    a + b'

run_mcu_neg "factory_heap_opt" 'module McuNeg
type R = { A: int; B: int }
let mkO (x: int) : Option<R> = if x > 0 then Some { A = x; B = x + 1 } else None
[<EntryPoint>]
let main () : int =
    let r = Option.defaultValue { A = 0; B = 0 } (mkO 5)
    r.A'

echo "=== Section 6: Closed-World Higher-Order Parameter Non-Escape (hoEsc) + Match-Owned Box Reclamation ==="
cat > "$WORK_DIR/sec6_ho_zero.clef" <<'EOF'
module Sec6HoZero

type BoxErr = | ErrA | ErrCode of int

let wipeSafe (buf: int array) : unit =
    let mutable i = 0
    while i < buf.Length do
        buf.[i] <- 0
        i <- i + 1

let innerWithWipe (wipe: int array -> unit) (n: int) : int =
    let tmp : int array = Array.zeroCreate n
    let mutable i = 0
    while i < n do
        tmp.[i] <- i + 3
        i <- i + 1
    let sum = tmp.[0] + tmp.[n - 1]
    wipe tmp
    sum

let outerWithWipe (wipe: int array -> unit) (n: int) : int =
    let buf : int array = Array.zeroCreate n
    buf.[0] <- innerWithWipe wipe n
    let v = buf.[0]
    wipe buf
    v

let checkMatchBox (k: int) : int =
    let opt : Option<BoxErr> =
        match k &&& 3 with
        | 0 -> Some ErrA
        | 1 -> Some (ErrCode k)
        | _ -> None
    match opt with
    | Some ErrA -> 1
    | Some (ErrCode c) -> c
    | None -> 0

let runSec6Zero () : int =
    let mutable acc = 0
    let mutable i = 0
    while i < 50 do
        acc <- acc + outerWithWipe wipeSafe (16 + (i &&& 7))
        acc <- acc + outerWithWipe (fun b -> wipeSafe b) (12 + (i &&& 7))
        acc <- acc + checkMatchBox i
        i <- i + 1
    if acc > 0 then 0 else 1
EOF

BIN6Z="$(build_asan_driver "$WORK_DIR/sec6_ho_zero.clef" sec6_ho_zero clef_runSec6Zero)"
if ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$BIN6Z"; then
    pass "Sec6: forwarded higher-order wipe param + Match-owned box pass ASan+LSan with 0 bytes leaked"
else
    fail "Sec6: forwarded higher-order wipe param + Match-owned box leaked or crashed"
fi

cat > "$WORK_DIR/sec6_ho_neg.clef" <<'EOF'
module Sec6HoNeg

let retained : int array array = Array.create 2 (Array.zeroCreate 0)

let wipeSafeNeg (buf: int array) : unit =
    if buf.Length > 0 then buf.[0] <- 0

let storeBuf (buf: int array) : unit =
    retained.[0] <- buf

let mixedHo (cb: int array -> unit) (n: int) : int =
    let tmp : int array = Array.zeroCreate n
    tmp.[0] <- 42
    cb tmp
    tmp.Length

let addrTakenHo (cb: int array -> unit) (n: int) : int =
    let tmp : int array = Array.zeroCreate n
    tmp.[0] <- 77
    cb tmp
    tmp.Length

let invokeIndirect (f: (int array -> unit) -> int -> int) (cb: int array -> unit) (n: int) : int =
    f cb n

type BoxPair = { A: int; B: int }

let matchAliasBox (flag: int) (existing: BoxPair) : int =
    let b =
        match flag with
        | 0 -> { A = 11; B = 22 }
        | _ -> existing
    b.A + b.B

let blockVarBox (existing: BoxPair) : int =
    let b =
        let _ = existing.A
        existing
    b.A + b.B

let runSec6Neg () : int =
    let a = mixedHo wipeSafeNeg 8
    let b = mixedHo storeBuf 8
    let vMixed = retained.[0].[0]
    let d = addrTakenHo wipeSafeNeg 8
    let c = invokeIndirect addrTakenHo storeBuf 8
    let vAddr = retained.[0].[0]
    let shared : BoxPair = { A = 5; B = 6 }
    let m0 = matchAliasBox 0 shared
    let m1 = matchAliasBox 1 shared
    let blk = blockVarBox shared
    let post = shared.A + shared.B
    if a = 8 && b = 8 && vMixed = 42 && d = 8 && c = 8 && vAddr = 77 && m0 = 33 && m1 = 11 && blk = 11 && post = 11 then 0 else 1
EOF

BIN6N="$(build_asan_driver "$WORK_DIR/sec6_ho_neg.clef" sec6_ho_neg clef_runSec6Neg)"
IR6N="$WORK_DIR/sec6_ho_neg/sec6_ho_neg.mlir"
extract_fn_op_strict() {
    local ir="$1"
    local sym="$2"
    local op="$3"
    if [ ! -s "$ir" ]; then
        echo "MISSING_IR"
        return 1
    fi
    local def_cnt
    def_cnt="$(grep -cE "^[[:space:]]*func\.func[[:space:]].*@${sym}\(" "$ir" || true)"
    if [ "$def_cnt" -ne 1 ]; then
        echo "BAD_DEF_COUNT_${def_cnt}"
        return 1
    fi
    local body
    body="$(awk -v needle="@${sym}(" 'index($0, "func.func ") > 0 && index($0, needle) > 0 { p=1 } p { print } p && /^  }/ { exit }' "$ir")"
    if [ -z "$body" ]; then
        echo "EMPTY_BODY"
        return 1
    fi
    printf '%s\n' "$body" | grep -c "$op" || true
}

MIXED_DEALLOC="$(extract_fn_op_strict "$IR6N" clef_mixedHo 'memref\.dealloc')" || MIXED_DEALLOC="ERR"
ADDR_DEALLOC="$(extract_fn_op_strict "$IR6N" clef_addrTakenHo 'memref\.dealloc')" || ADDR_DEALLOC="ERR"
MATCH_ALIAS_DEALLOC="$(extract_fn_op_strict "$IR6N" clef_matchAliasBox 'memref\.dealloc')" || MATCH_ALIAS_DEALLOC="ERR"
BLOCK_VAR_DEALLOC="$(extract_fn_op_strict "$IR6N" clef_blockVarBox 'memref\.dealloc')" || BLOCK_VAR_DEALLOC="ERR"
MIXED_ALLOC="$(extract_fn_op_strict "$IR6N" clef_mixedHo 'memref\.alloc')" || MIXED_ALLOC="ERR"
ADDR_ALLOC="$(extract_fn_op_strict "$IR6N" clef_addrTakenHo 'memref\.alloc')" || ADDR_ALLOC="ERR"
MATCH_ALIAS_ALLOC="$(extract_fn_op_strict "$IR6N" clef_matchAliasBox 'memref\.alloc')" || MATCH_ALIAS_ALLOC="ERR"
# Self-check negative: nonexistent symbol MUST fail strict extraction (cannot pass vacuously as 0)
MISSING_RC=0
extract_fn_op_strict "$IR6N" clef_nonexistent_sentinel 'memref\.dealloc' >/dev/null || MISSING_RC=$?
if [ -n "${DMM_1C2_SAVE_SEC6_IR:-}" ]; then
    cp "$IR6N" "$DMM_1C2_SAVE_SEC6_IR"
fi
if ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$BIN6N" \
    && [ "$MIXED_DEALLOC" = "0" ] && [ "$MIXED_ALLOC" -ge 1 ] \
    && [ "$ADDR_DEALLOC" = "0" ] && [ "$ADDR_ALLOC" -ge 1 ] \
    && [ "$MATCH_ALIAS_DEALLOC" = "0" ] && [ "$MATCH_ALIAS_ALLOC" -ge 1 ] \
    && [ "$BLOCK_VAR_DEALLOC" = "0" ] \
    && [ "$MISSING_RC" -ne 0 ]; then
    pass "Sec6 negatives: mixed escaping callback + direct-called address-taken HO fn + Match alias + Block Var fail closed (mixed=${MIXED_DEALLOC}/${MIXED_ALLOC} addr=${ADDR_DEALLOC}/${ADDR_ALLOC} match_alias=${MATCH_ALIAS_DEALLOC}/${MATCH_ALIAS_ALLOC} block_var=${BLOCK_VAR_DEALLOC} missing_sym_rc=$MISSING_RC, ASan OK)"
else
    fail "Sec6 negatives: failed (mixed=${MIXED_DEALLOC}/${MIXED_ALLOC} addr=${ADDR_DEALLOC}/${ADDR_ALLOC} match_alias=${MATCH_ALIAS_DEALLOC}/${MATCH_ALIAS_ALLOC} block_var=${BLOCK_VAR_DEALLOC} missing_sym_rc=$MISSING_RC)"
fi

echo "=== Tranche 1C-2 DMM Suite Summary: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
