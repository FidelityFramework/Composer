#!/usr/bin/env bash
set -euo pipefail

CLEF_BIN="${1:-/home/hhh/.local/bin/clef}"
TMP_DIR="$(mktemp -d /tmp/spike2a-proof-dossier.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

PASS=0
FAIL=0

pass() {
    echo "PASS: $1"
    PASS=$((PASS + 1))
}

fail() {
    echo "FAIL: $1"
    FAIL=$((FAIL + 1))
}

expect_check_ok() {
    local name="$1"
    local src="$2"
    local out="$TMP_DIR/${name}.out"
    if "$CLEF_BIN" compile "$src" --no-cache --check-only >"$out" 2>&1; then
        pass "$name"
    else
        echo "--- $name output ---"
        cat "$out"
        fail "$name (expected check rc=0)"
    fi
}

expect_check_diag() {
    local name="$1"
    local src="$2"
    local code="$3"
    local extra="${4:-}"
    local out="$TMP_DIR/${name}.out"
    set +e
    "$CLEF_BIN" compile "$src" --no-cache --check-only >"$out" 2>&1
    local rc=$?
    set -e
    if [ "$rc" -ne 0 ] && grep -q "$code" "$out" && { [ -z "$extra" ] || grep -q "$extra" "$out"; }; then
        pass "$name ($code${extra:+ / $extra})"
    else
        echo "--- $name output (rc=$rc) ---"
        cat "$out"
        fail "$name (expected rc!=0, $code${extra:+ and $extra})"
    fi
}

expect_run_rc() {
    local name="$1"
    local src="$2"
    local want="$3"
    local exe="$TMP_DIR/${name}.exe"
    local out="$TMP_DIR/${name}.out"
    if ! "$CLEF_BIN" compile "$src" --no-cache -o "$exe" >"$out" 2>&1; then
        echo "--- $name compile output ---"
        cat "$out"
        fail "$name (compile failed)"
        return
    fi
    set +e
    "$exe" >"$TMP_DIR/${name}.run" 2>&1
    local got=$?
    set -e
    if [ "$got" -eq "$want" ]; then
        pass "$name (runtime_rc=$got)"
    else
        cat "$TMP_DIR/${name}.run" || true
        fail "$name (expected rc=$want, got rc=$got)"
    fi
}

echo "=== Spike 2A Verification Suite (clef#234, #236, #237, #239, #247) ==="
echo "Compiler: $CLEF_BIN"

# ---------------------------------------------------------------------------
# 1. clef#234: Lambda/closure must NOT be classified as js_extern in dossier
# ---------------------------------------------------------------------------
cat >"$TMP_DIR/s2a_234_lambda_only.clef" <<'EOF'
module S2a234LambdaOnly

let applyTwice (f: int -> int) (x: int) : int = f (f x)

let run (x: int) : int =
    require (x >= 0 && x <= 100)
    let inc = fun (v: int) -> v + 1
    let helper (k: int) : int =
        require (k >= 0 && k <= 1000)
        ensure (fun r -> r >= 2)
        k + 2
    let a = applyTwice inc x
    if a >= 0 && a <= 1000 then helper a else 0

[<EntryPoint>]
let main (_: string array) : int =
    let _ = run 5
    0
EOF

D_234_A="$TMP_DIR/d_234_a.json"
if ! "$CLEF_BIN" compile "$TMP_DIR/s2a_234_lambda_only.clef" --no-cache --check-only --emit-dossier "$D_234_A" >"$TMP_DIR/d_234_a.log" 2>&1; then
    cat "$TMP_DIR/d_234_a.log"
    fail "234_lambda_only_zero_externs (compile failed)"
elif jq -e '.schema == "clef.dossier.v1" and .summary.externAssumptions == 0 and ([.open[] | select(.kind == "extern_ffi")] | length) == 0 and .admissionVerdict == "admitted" and .truncation.truncated == false' "$D_234_A" >/dev/null; then
    pass "234_lambda_only_zero_externs"
else
    cat "$D_234_A"
    fail "234_lambda_only_zero_externs"
fi

cat >"$TMP_DIR/s2a_234_mixed_c_extern.clef" <<'EOF'
module S2a234MixedCExtern

[<FidelityExtern("libc", "abs")>]
val c_abs (x: int) : int

let applyOne (f: int -> int) (x: int) : int = f x

[<EntryPoint>]
let main (_: string array) : int =
    let f = fun (v: int) -> v + 1
    let g = fun (v: int) -> v + 2
    let _ = applyOne f (applyOne g (c_abs 1))
    0
EOF

D_234_B="$TMP_DIR/d_234_b.json"
if ! "$CLEF_BIN" compile "$TMP_DIR/s2a_234_mixed_c_extern.clef" --no-cache --check-only --emit-dossier "$D_234_B" >"$TMP_DIR/d_234_b.log" 2>&1; then
    cat "$TMP_DIR/d_234_b.log"
    fail "234_mixed_c_extern_ignores_lambdas (compile failed)"
elif jq -e '.summary.externAssumptions == 1 and ([.open[] | select(.kind == "extern_ffi")] | length) == 1 and ([.open[] | select(.kind == "extern_ffi" and .abi == "c_extern")] | length) == 1 and ([.open[] | select(.kind == "extern_ffi" and .abi == "js_extern")] | length) == 0 and .truncation.truncated == false' "$D_234_B" >/dev/null; then
    pass "234_mixed_c_extern_ignores_lambdas"
else
    cat "$D_234_B"
    fail "234_mixed_c_extern_ignores_lambdas"
fi

cat >"$TMP_DIR/s2a_234_js_extern.clef" <<'EOF'
module S2a234JsExtern

[<JsExtern("Math.abs")>]
val jsAbs (x: int) : int

let run (x: int) : int =
    let f = fun (v: int) -> v + 1
    f (jsAbs x)

[<EntryPoint>]
let main (_: string array) : int =
    let _ = run 3
    0
EOF

D_234_C="$TMP_DIR/d_234_c.json"
if ! "$CLEF_BIN" compile "$TMP_DIR/s2a_234_js_extern.clef" --no-cache --check-only --emit-dossier "$D_234_C" >"$TMP_DIR/d_234_c.log" 2>&1; then
    cat "$TMP_DIR/d_234_c.log"
    fail "234_real_js_extern_reported_exact (compile failed)"
elif jq -e '.summary.externAssumptions == 1 and ([.open[] | select(.kind == "extern_ffi")] | length) == 1 and ([.open[] | select(.kind == "extern_ffi" and .abi == "js_extern")] | length) == 1 and .truncation.truncated == false' "$D_234_C" >/dev/null; then
    pass "234_real_js_extern_reported_exact"
else
    cat "$D_234_C"
    fail "234_real_js_extern_reported_exact"
fi

# ---------------------------------------------------------------------------
# 2. clef#247: >512 proved contracts and >100 open conditional bounds emitted without silent truncation
# ---------------------------------------------------------------------------
BIG_247="$TMP_DIR/s2a_247_large.clef"
{
    echo "module S2a247Large"
    echo ""
    for i in $(seq 1 560); do
        echo "let f_${i} (x: int) : int ="
        echo "    require (x >= 0 && x <= 1000)"
        echo "    ensure (fun r -> r >= 1)"
        echo "    x + 1"
    done
    for i in $(seq 1 120); do
        echo "let cond_${i} (a: int array) (idx: int) : int ="
        echo "    a.[idx]"
    done
    echo ""
    echo "[<EntryPoint>]"
    echo "let main (_: string array) : int ="
    echo "    let _ = f_1 0"
    echo "    0"
} >"$BIG_247"

D_247="$TMP_DIR/d_247.json"
if ! "$CLEF_BIN" compile "$BIG_247" --no-cache --check-only --emit-dossier "$D_247" >"$TMP_DIR/d_247.log" 2>&1; then
    cat "$TMP_DIR/d_247.log"
    fail "247_large_dossier_untruncated (compile failed)"
elif jq -e '
    .schema == "clef.dossier.v1" and
    .summary.contractsProved >= 560 and
    (.guarantees | length) == .summary.contractsProved and
    ([.open[] | select(.kind == "conditional_bounds")] | length) >= 120 and
    .truncation.truncated == false and
    .truncation.guaranteesOmitted == 0 and
    .truncation.falsifiedOmitted == 0 and
    .truncation.checksOmitted == 0 and
    .truncation.openCondBoundsOmitted == 0 and
    .truncation.openExternOmitted == 0
' "$D_247" >/dev/null; then
    G_CNT="$(jq '.guarantees | length' "$D_247")"
    C_CNT="$(jq '[.open[] | select(.kind == "conditional_bounds")] | length' "$D_247")"
    pass "247_large_dossier_untruncated (guarantees=$G_CNT, condBounds=$C_CNT)"
else
    jq '{summary, gLen: (.guarantees|length), cLen: ([.open[]|select(.kind=="conditional_bounds")]|length), truncation}' "$D_247" || true
    fail "247_large_dossier_untruncated"
fi

# 2b. clef#247 + clef#234: forced buffer-exhaustion rollback test with 250 C externs (>16 KiB extern block) + 600 long-ID guarantees
# Proves valid JSON, truncated==true, guaranteesOmitted>0, and exact summary.externAssumptions == count(open[].extern_ffi) == 250!
LONG_247="$TMP_DIR/s2a_247_forced_exhaustion.clef"
PAD2000="$(printf 'a%.0s' $(seq 1 2000))"
{
    echo "module S2a247ForcedExhaustion"
    echo ""
    for e in $(seq 1 250); do
        echo "[<FidelityExtern(\"libc\", \"ext_sym_${e}\")>]"
        echo "val c_ext_${e} (x: int) : int"
    done
    echo ""
    for i in $(seq 1 25); do
        echo "let fn_${i}_${PAD2000} (x: int) : int ="
        echo "    require (x >= 25 && x <= 1000)"
        for r in $(seq 1 24); do
            echo "    ensure (fun r -> r >= ${r})"
        done
        echo "    x + 1"
    done
    echo ""
    echo "[<EntryPoint>]"
    echo "let main (_: string array) : int ="
    echo "    let _ = c_ext_1 1"
    echo "    0"
} >"$LONG_247"
D_247_LONG="$TMP_DIR/d_247_long.json"
if ! "$CLEF_BIN" compile "$LONG_247" --no-cache --check-only --emit-dossier "$D_247_LONG" >"$TMP_DIR/d_247_long.log" 2>&1; then
    cat "$TMP_DIR/d_247_long.log"
    fail "247_forced_exhaustion_valid_json_and_rollback (compile failed)"
elif jq -e '
    .schema == "clef.dossier.v1" and
    .truncation.truncated == true and
    .truncation.guaranteesOmitted > 0 and
    (.guarantees | length) > 0 and
    ((.guarantees | length) + .truncation.guaranteesOmitted) == .summary.contractsProved and
    .summary.externAssumptions == 250 and
    .truncation.openExternEmitted == 250 and
    .truncation.openExternOmitted == 0 and
    ([.open[] | select(.kind == "extern_ffi")] | length) == 250
' "$D_247_LONG" >/dev/null; then
    G_EM="$(jq '.guarantees | length' "$D_247_LONG")"
    G_OM="$(jq '.truncation.guaranteesOmitted' "$D_247_LONG")"
    pass "247_forced_exhaustion_valid_json_and_rollback (emitted=$G_EM omitted=$G_OM externs=250)"
else
    jq '{summary, gLen:(.guarantees|length), truncation}' "$D_247_LONG" || tail -c 400 "$D_247_LONG" || true
    fail "247_forced_exhaustion_valid_json_and_rollback"
fi

# 2c. clef#234 + clef#247: direct extern-budget exhaustion via variable-length package header
# Proves `maxExtBudget` accounts for actual emitted header length, rolls back clipped externs via `dossierCommitEntry`,
# keeps `summary.externAssumptions == openExternEmitted == count(open[].extern_ffi)`, sets `truncated==true`, and emits valid JSON!
EXT_EXH_DIR="$TMP_DIR/s2a_247_ext_exhaust"
mkdir -p "$EXT_EXH_DIR"
CHUNK1000="$(printf 'p%.0s' $(seq 1 1000))"
BIG_PKG="$(for _ in $(seq 1 267); do printf '%s' "$CHUNK1000"; done)"
cat >"$EXT_EXH_DIR/ext_exhaust.fidproj" <<EOF
[package]
name = "${BIG_PKG}"
version = "0.1.0"

[compilation]
output_kind = "executable"

[build]
sources = ["main.clef"]
EOF
{
    echo "module ExtExhaust"
    echo ""
    for e in $(seq 1 20); do
        echo "[<FidelityExtern(\"libc\", \"ext_exh_sym_${e}\")>]"
        echo "val c_exh_${e} (x: int) : int"
    done
    echo ""
    echo "[<EntryPoint>]"
    echo "let main (_: string array) : int ="
    echo "    let _ = c_exh_1 1"
    echo "    0"
} >"$EXT_EXH_DIR/main.clef"
D_247_EXT="$TMP_DIR/d_247_ext_exhaust.json"
if ! "$CLEF_BIN" compile "$EXT_EXH_DIR/ext_exhaust.fidproj" --no-cache --check-only --emit-dossier "$D_247_EXT" >"$TMP_DIR/d_247_ext_exhaust.log" 2>&1; then
    cat "$TMP_DIR/d_247_ext_exhaust.log"
    fail "234_247_extern_exhaustion_rollback (compile failed)"
elif jq -e '
    .schema == "clef.dossier.v1" and
    .truncation.truncated == true and
    .truncation.openExternEmitted > 0 and
    .truncation.openExternOmitted > 0 and
    (.truncation.openExternEmitted + .truncation.openExternOmitted) == 20 and
    .summary.externAssumptions == .truncation.openExternEmitted and
    ([.open[] | select(.kind == "extern_ffi")] | length) == .truncation.openExternEmitted and
    .admissionVerdict == "admitted_with_open_assumptions"
' "$D_247_EXT" >/dev/null; then
    E_EM="$(jq '.truncation.openExternEmitted' "$D_247_EXT")"
    E_OM="$(jq '.truncation.openExternOmitted' "$D_247_EXT")"
    pass "234_247_extern_exhaustion_rollback (emitted=$E_EM omitted=$E_OM total=20)"
else
    jq '{summary, oExtLen:([.open[]|select(.kind=="extern_ffi")]|length), truncation, admissionVerdict}' "$D_247_EXT" || tail -c 400 "$D_247_EXT" || true
    fail "234_247_extern_exhaustion_rollback"
fi

# 2d. clef#247: header-only exhaustion + JSON escape expansion (`\"` / `\\` expanding past outBuf)
# Proves `dossierEmitJsonEscStrBounded` stops cleanly at a complete escape boundary without clipping the
# mandatory JSON skeleton, sets `metadataTruncated==true` and `truncated==true`, and emits 100% valid JSON!
HDR_EXH_DIR="$TMP_DIR/s2a_247_hdr_exhaust"
mkdir -p "$HDR_EXH_DIR"
# 250 raw chars per chunk (with escaped quotes and backslashes -> 350 JSON bytes/chunk); 1000 chunks = 250 KB raw -> 350 KB escaped > 262 KB buffer!
ESC_CHUNK="$(printf 'a\\"b\\\\c%.0s' $(seq 1 50))"
BIG_ESC_PKG="$(for _ in $(seq 1 1000); do printf '%s' "$ESC_CHUNK"; done)"
cat >"$HDR_EXH_DIR/hdr_exhaust.fidproj" <<EOF
[package]
name = "${BIG_ESC_PKG}"
version = "0.1.0"

[compilation]
output_kind = "executable"

[build]
sources = ["main.clef"]
EOF
cat >"$HDR_EXH_DIR/main.clef" <<'EOF'
module HdrExhaust

[<FidelityExtern("libc", "hdr_exh_sym_1")>]
val c_hdr_1 (x: int) : int

[<EntryPoint>]
let main (_: string array) : int =
    let _ = c_hdr_1 1
    0
EOF
D_247_HDR="$TMP_DIR/d_247_hdr_exhaust.json"
if ! "$CLEF_BIN" compile "$HDR_EXH_DIR/hdr_exhaust.fidproj" --no-cache --check-only --emit-dossier "$D_247_HDR" >"$TMP_DIR/d_247_hdr_exhaust.log" 2>&1; then
    cat "$TMP_DIR/d_247_hdr_exhaust.log"
    fail "247_header_exhaustion_escape_expansion (compile failed)"
elif jq -e '
    .schema == "clef.dossier.v1" and
    (.package.name | length) > 100000 and
    .truncation.truncated == true and
    .truncation.metadataTruncated == true and
    .summary.externAssumptions == .truncation.openExternEmitted and
    ([.open[] | select(.kind == "extern_ffi")] | length) == .truncation.openExternEmitted and
    .admissionVerdict == "admitted_with_open_assumptions"
' "$D_247_HDR" >/dev/null; then
    N_LEN="$(jq '.package.name | length' "$D_247_HDR")"
    pass "247_header_exhaustion_escape_expansion (valid_json, nameLen=$N_LEN, metadataTruncated=true)"
else
    jq '{nameLen:(.package.name|length), summary, truncation, admissionVerdict}' "$D_247_HDR" || tail -c 400 "$D_247_HDR" || true
    fail "247_header_exhaustion_escape_expansion"
fi

# ---------------------------------------------------------------------------
# 3. clef#236: Callee array-write invalidation (negatives + aliasing + positives)
# ---------------------------------------------------------------------------
cat >"$TMP_DIR/s2a_236_neg_scalar.clef" <<'EOF'
module S2a236NegScalar

let wrapW (dst: int array) : unit =
    require (dst.Length >= 4)
    dst.[0] <- 5

let badCalleeStale (dst: int array) : int =
    require (dst.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    wrapW dst
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate 4
    badCalleeStale a
EOF
expect_check_diag "236_neg_scalar_callee" "$TMP_DIR/s2a_236_neg_scalar.clef" "CCS8483" "PostconditionUnsettled"

cat >"$TMP_DIR/s2a_236_neg_simd_or4.clef" <<'EOF'
module S2a236NegSimdOr4

let wrapOr (dst: int array) (src: int array) : unit =
    require (dst.Length >= 8 && src.Length >= 8)
    Simd.or4 dst src 4

let badSimdOr (dst: int array) (src: int array) : int =
    require (dst.Length >= 8 && src.Length >= 8 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    wrapOr dst src
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let d : int array = Array.zeroCreate 8
    let s : int array = Array.create 8 7
    badSimdOr d s
EOF
expect_check_diag "236_neg_simd_or4_callee" "$TMP_DIR/s2a_236_neg_simd_or4.clef" "CCS8483" "PostconditionUnsettled"

cat >"$TMP_DIR/s2a_236_neg_barrett.clef" <<'EOF'
module S2a236NegBarrett

let wrapScale (dst: int array) (src: int array) : unit =
    require (dst.Length >= 4 && src.Length >= 4)
    Simd.barrettScale4 dst 0 src 0 1 3 1073692673 536895488 29 30

let badBarrett (dst: int array) (src: int array) : int =
    require (dst.Length >= 4 && src.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    wrapScale dst src
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let d : int array = Array.zeroCreate 4
    let s : int array = Array.create 4 5
    badBarrett d s
EOF
expect_check_diag "236_neg_barrett_callee" "$TMP_DIR/s2a_236_neg_barrett.clef" "CCS8483" "PostconditionUnsettled"

cat >"$TMP_DIR/s2a_236_neg_alias_param.clef" <<'EOF'
module S2a236NegAliasParam

let wrapW (a: int array) : unit =
    require (a.Length >= 4)
    a.[0] <- 5

let badAlias (dst: int array) (maybeAlias: int array) : int =
    require (dst.Length >= 4 && maybeAlias.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    wrapW maybeAlias
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate 4
    badAlias a a
EOF
expect_check_diag "236_neg_aliased_param" "$TMP_DIR/s2a_236_neg_alias_param.clef" "CCS8483"

cat >"$TMP_DIR/s2a_236_neg_rec_swap.clef" <<'EOF'
module S2a236NegRecSwap

let rec swapW (a: int array) (b: int array) (n: int) : unit =
    require (a.Length >= 4 && b.Length >= 4 && n >= 0)
    decreases n
    if n = 0 then a.[0] <- 9
    else swapW b a (n - 1)

let badRecSwap (dst: int array) : int =
    require (dst.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    let tmp : int array = Array.zeroCreate 4
    swapW tmp dst 1
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let d : int array = Array.zeroCreate 4
    badRecSwap d
EOF
expect_check_diag "236_neg_recursive_swapped_param" "$TMP_DIR/s2a_236_neg_rec_swap.clef" "CCS8483"

cat >"$TMP_DIR/s2a_236_pos_disjoint.clef" <<'EOF'
module S2a236PosDisjoint

let wrapW (a: int array) : unit =
    require (a.Length >= 4)
    a.[0] <- 5

let wrapOr (outArr: int array) (inArr: int array) : unit =
    require (outArr.Length >= 4 && inArr.Length >= 4)
    Simd.or4 outArr inArr 0

let okDisjoint (dst: int array) : int =
    require (dst.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    let tmp : int array = Array.zeroCreate 4
    wrapW tmp
    wrapOr tmp dst
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let d : int array = Array.zeroCreate 4
    let r = okDisjoint d
    r + 42
EOF
expect_run_rc "236_pos_disjoint_and_readonly_arg" "$TMP_DIR/s2a_236_pos_disjoint.clef" 42

cat >"$TMP_DIR/s2a_236_neg_match_shadow.clef" <<'EOF'
module S2a236NegMatchShadow

let wrap (a: int array) (b: int array) : unit =
    require (a.Length >= 4 && b.Length >= 4)
    match Some b with
    | Some a -> a.[0] <- 5
    | None -> ()

let badShadow (dst: int array) : int =
    require (dst.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    let tmp : int array = Array.zeroCreate 4
    wrap tmp dst
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let d : int array = Array.zeroCreate 4
    badShadow d
EOF
expect_check_diag "236_neg_match_pattern_shadow" "$TMP_DIR/s2a_236_neg_match_shadow.clef" "CCS8483"

cat >"$TMP_DIR/s2a_236_neg_captured_scalar_call.clef" <<'EOF'
module S2a236NegCapturedScalar

let badCaptured (dst: int array) : int =
    require (dst.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    let write (v: int) : unit =
        dst.[0] <- v
    write 5
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let d : int array = Array.zeroCreate 4
    badCaptured d
EOF
expect_check_diag "236_neg_captured_scalar_call" "$TMP_DIR/s2a_236_neg_captured_scalar_call.clef" "CCS8483"

cat >"$TMP_DIR/s2a_236_neg_global_scalar_call.clef" <<'EOF'
module S2a236NegGlobalScalar

let gArr : int array = Array.zeroCreate 4

let writeGlobal (v: int) : unit =
    if gArr.Length >= 4 then gArr.[0] <- v

let badGlobal () : int =
    require (gArr.Length >= 4 && gArr.[0] = 0)
    ensure (fun r -> r = 0)
    writeGlobal 5
    gArr.[0]

[<EntryPoint>]
let main (_: string array) : int =
    badGlobal ()
EOF
expect_check_diag "236_neg_global_scalar_call" "$TMP_DIR/s2a_236_neg_global_scalar_call.clef" "CCS8483"

cat >"$TMP_DIR/s2a_236_neg_nested_idx_call.clef" <<'EOF'
module S2a236NegNestedIdxCall

let mutate (x: int array) : int =
    require (x.Length >= 4)
    ensure (fun r -> r = 0)
    x.[0] <- 5
    0

let wrap (a: int array) (b: int array) : unit =
    require (a.Length >= 4 && b.Length >= 4)
    let _ = a.[mutate b]
    ()

let badNested (dst: int array) : int =
    require (dst.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    let tmp : int array = Array.zeroCreate 4
    wrap tmp dst
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let d : int array = Array.zeroCreate 4
    badNested d
EOF
expect_check_diag "236_neg_nested_idx_call" "$TMP_DIR/s2a_236_neg_nested_idx_call.clef" "CCS8483"

cat >"$TMP_DIR/s2a_236_neg_arrblit.clef" <<'EOF'
module S2a236NegArrBlit

let wrapBlit (dst: int array) (src: int array) : unit =
    require (dst.Length >= 4 && src.Length >= 4)
    Array.blit src 0 dst 0 4

let badBlit (dst: int array) (src: int array) : int =
    require (dst.Length >= 4 && src.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    wrapBlit dst src
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let d : int array = Array.zeroCreate 4
    let s : int array = Array.create 4 7
    badBlit d s
EOF
expect_check_diag "236_neg_arrblit_callee" "$TMP_DIR/s2a_236_neg_arrblit.clef" "CCS8483"

# Deep 20-hop call chain (>16 fixed-point cutoff) in reverse definition order
DEEP_236="$TMP_DIR/s2a_236_neg_deep_chain.clef"
{
    echo "module S2a236NegDeepChain"
    echo ""
    echo "let leafW (a: int array) : unit ="
    echo "    require (a.Length >= 4)"
    echo "    a.[0] <- 9"
    echo "let c1 (a: int array) : unit ="
    echo "    require (a.Length >= 4)"
    echo "    leafW a"
    for i in $(seq 2 20); do
        prev=$((i - 1))
        echo "let c${i} (a: int array) : unit ="
        echo "    require (a.Length >= 4)"
        echo "    c${prev} a"
    done
    echo "let badDeep (dst: int array) : int ="
    echo "    require (dst.Length >= 4 && dst.[0] = 0)"
    echo "    ensure (fun r -> r = 0)"
    echo "    c20 dst"
    echo "    dst.[0]"
    echo "[<EntryPoint>]"
    echo "let main (_: string array) : int = 0"
} >"$DEEP_236"
expect_check_diag "236_neg_deep_20hop_chain" "$DEEP_236" "CCS8483"

cat >"$TMP_DIR/s2a_236_neg_arrinit_cb.clef" <<'EOF'
module S2a236NegArrInitCb

let wrapInitCb (a: int array) : unit =
    require (a.Length >= 4)
    let _ = Array.init 1 (fun _ -> a.[0] <- 5; 0)
    ()

let badInitCb (dst: int array) : int =
    require (dst.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    wrapInitCb dst
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "236_neg_arrinit_callback_write" "$TMP_DIR/s2a_236_neg_arrinit_cb.clef" "CCS8483" "PostconditionUnsettled"

cat >"$TMP_DIR/s2a_236_neg_arrexists_named_cb.clef" <<'EOF'
module S2a236NegArrExistsNamedCb

let gArr : int array = Array.zeroCreate 4

let wr (x: int) : bool =
    if gArr.Length >= 4 then gArr.[0] <- 5
    x > 0

let runIt (a: int array) : bool =
    Array.exists wr a

let badExists (a: int array) : int =
    require (gArr.Length >= 4 && gArr.[0] = 0)
    ensure (fun r -> r = 0)
    let _ = runIt a
    gArr.[0]

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "236_neg_arrexists_named_callback" "$TMP_DIR/s2a_236_neg_arrexists_named_cb.clef" "CCS8483" "PostconditionUnsettled"

cat >"$TMP_DIR/s2a_236_neg_shadowed_lambda_trans.clef" <<'EOF'
module S2a236NegShadowedLambdaTrans

let writeArr (x: int array) : bool =
    require (x.Length >= 4)
    x.[0] <- 5
    true

let wrapShadowLam (a: int array) (b: int array) : bool =
    require (a.Length >= 4 && b.Length >= 4)
    Array.exists (fun a -> writeArr a) [ b ]

let badShadowLam (b: int array) : int =
    require (b.Length >= 4 && b.[0] = 0)
    ensure (fun r -> r = 0)
    let a : int array = Array.zeroCreate 4
    let _ = wrapShadowLam a b
    b.[0]

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "236_neg_shadowed_lambda_transitive_write" "$TMP_DIR/s2a_236_neg_shadowed_lambda_trans.clef" "CCS8483" "PostconditionUnsettled"

cat >"$TMP_DIR/s2a_236_neg_shadowed_lambda_after_outer.clef" <<'EOF'
module S2a236NegShadowedLambdaAfterOuter

let wrapShadowAfterOuter (a: int array) (b: int array) : bool =
    require (a.Length >= 4 && b.Length >= 4)
    a.[1] <- 1
    Array.exists (fun (a: int array) -> if a.Length >= 4 then (a.[0] <- 5; true) else false) [ b ]

let badShadowAfterOuter (b: int array) : int =
    require (b.Length >= 4 && b.[0] = 0)
    ensure (fun r -> r = 0)
    let a : int array = Array.zeroCreate 4
    let _ = wrapShadowAfterOuter a b
    b.[0]

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "236_neg_lambda_shadow_after_outer_write" "$TMP_DIR/s2a_236_neg_shadowed_lambda_after_outer.clef" "CCS8483" "PostconditionUnsettled"

cat >"$TMP_DIR/s2a_236_pos_direct_formal_nonshadowed.clef" <<'EOF'
module S2a236PosDirectFormalNonShadowed

let writeArrDirect (x: int array) : bool =
    require (x.Length >= 4)
    x.[0] <- 5
    true

let wrapDirectFormal (a: int array) (b: int array) : bool =
    require (a.Length >= 4 && b.Length >= 4)
    writeArrDirect a

let goodDirectFormal (b: int array) : int =
    require (b.Length >= 4 && b.[0] = 0)
    ensure (fun r -> r = 0)
    let a : int array = Array.zeroCreate 4
    let _ = wrapDirectFormal a b
    b.[0]

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "236_pos_direct_formal_nonshadowed_write" "$TMP_DIR/s2a_236_pos_direct_formal_nonshadowed.clef"

# Warm incremental cache replay for #236 (positive then negative)
CACHE_236="$TMP_DIR/cache_236"
mkdir -p "$CACHE_236"
if "$CLEF_BIN" compile "$TMP_DIR/s2a_236_pos_disjoint.clef" --cache-dir "$CACHE_236" --check-only >"$TMP_DIR/w1.out" 2>&1 && \
   "$CLEF_BIN" compile "$TMP_DIR/s2a_236_pos_disjoint.clef" --cache-dir "$CACHE_236" --check-only >"$TMP_DIR/w2.out" 2>&1; then
    pass "236_warm_cache_pos_disjoint"
else
    cat "$TMP_DIR/w1.out" "$TMP_DIR/w2.out" || true
    fail "236_warm_cache_pos_disjoint"
fi
set +e
"$CLEF_BIN" compile "$TMP_DIR/s2a_236_neg_scalar.clef" --cache-dir "$CACHE_236" --check-only >"$TMP_DIR/w3.out" 2>&1
W3_RC=$?
"$CLEF_BIN" compile "$TMP_DIR/s2a_236_neg_scalar.clef" --cache-dir "$CACHE_236" --check-only >"$TMP_DIR/w4.out" 2>&1
W4_RC=$?
set -e
if [ "$W3_RC" -ne 0 ] && [ "$W4_RC" -ne 0 ] && grep -q "CCS8483" "$TMP_DIR/w4.out"; then
    pass "236_warm_cache_neg_scalar (CCS8483)"
else
    cat "$TMP_DIR/w3.out" "$TMP_DIR/w4.out" || true
    fail "236_warm_cache_neg_scalar"
fi

# Same-path in-place transitive callee write edit against warm cache (Rev A PASS -> Rev B CCS8483 -> Rev C PASS)
CACHE_236_INPLACE="$TMP_DIR/cache_236_inplace"
INPLACE_FILE="$TMP_DIR/s2a_236_inplace_edit.clef"
mkdir -p "$CACHE_236_INPLACE"
write_inplace_236() {
    local target_arr="$1"
    cat >"$INPLACE_FILE" <<EOF
module S2a236InplaceEdit

let leaf (a: int array) (b: int array) : int =
    require (a.Length >= 4 && b.Length >= 4)
    ensure (fun r -> r = 1)
    ${target_arr}.[0] <- 9
    1

let wrapper (a: int array) (b: int array) : int =
    require (a.Length >= 4 && b.Length >= 4)
    ensure (fun r -> r = 1)
    leaf a b

let caller (dst: int array) : int =
    require (dst.Length >= 4 && dst.[0] = 0)
    ensure (fun r -> r = 0)
    let tmp : int array = Array.zeroCreate 4
    let _ = wrapper tmp dst
    dst.[0]

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
}
write_inplace_236 "a"
if ! "$CLEF_BIN" compile "$INPLACE_FILE" --cache-dir "$CACHE_236_INPLACE" --check-only >"$TMP_DIR/ip_a1.out" 2>&1; then
    cat "$TMP_DIR/ip_a1.out"
    fail "236_warm_cache_inplace_callee_write_edit (Rev A cold failed)"
elif ! "$CLEF_BIN" compile "$INPLACE_FILE" --cache-dir "$CACHE_236_INPLACE" --check-only >"$TMP_DIR/ip_a2.out" 2>&1; then
    cat "$TMP_DIR/ip_a2.out"
    fail "236_warm_cache_inplace_callee_write_edit (Rev A warm failed)"
else
    write_inplace_236 "b"
    set +e
    "$CLEF_BIN" compile "$INPLACE_FILE" --cache-dir "$CACHE_236_INPLACE" --check-only >"$TMP_DIR/ip_b.out" 2>&1
    IP_B_RC=$?
    set -e
    if [ "$IP_B_RC" -eq 0 ] || ! grep -q "CCS8483" "$TMP_DIR/ip_b.out"; then
        cat "$TMP_DIR/ip_b.out" || true
        fail "236_warm_cache_inplace_callee_write_edit (Rev B expected CCS8483, got rc=$IP_B_RC)"
    else
        write_inplace_236 "a"
        if "$CLEF_BIN" compile "$INPLACE_FILE" --cache-dir "$CACHE_236_INPLACE" --check-only >"$TMP_DIR/ip_c.out" 2>&1; then
            pass "236_warm_cache_inplace_callee_write_edit (RevA=OK -> RevB=CCS8483 -> RevC=OK)"
        else
            cat "$TMP_DIR/ip_c.out" || true
            fail "236_warm_cache_inplace_callee_write_edit (Rev C revert failed)"
        fi
    fi
fi

# ---------------------------------------------------------------------------
# 4. clef#237: Constant-time branch check secret index/offset taint
# ---------------------------------------------------------------------------
cat >"$TMP_DIR/s2a_237_neg_scalar_idx.clef" <<'EOF'
module S2a237NegScalarIdx

let leakyIdx (secretOff: int) : int =
    require (secretOff >= 0 && secretOff < 4)
    let buf : int array = Array.zeroCreate 4
    buf.[secretOff] <- 7
    if buf.[0] = 7 then 1 else 0

prove ct_leaky_idx (s1: int) (s2: int) =
    require (s1 >= 0 && s1 < 4 && s2 >= 0 && s2 < 4)
    Trace.ensureSameBranches (Trace.of (leakyIdx s1), Trace.of (leakyIdx s2))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_scalar_secret_idx" "$TMP_DIR/s2a_237_neg_scalar_idx.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_barrett_dstoff.clef" <<'EOF'
module S2a237NegBarrettDstOff

let leakyDstOff (secretDstOff: int) : int =
    require (secretDstOff >= 0 && secretDstOff <= 4)
    let dst : int array = Array.zeroCreate 8
    let src : int array = Array.create 8 5
    Simd.barrettScale4 dst secretDstOff src 0 1 3 1073692673 536895488 29 30
    if dst.[0] = 0 then 1 else 0

prove ct_leaky_dstoff (s1: int) (s2: int) =
    require (s1 >= 0 && s1 <= 4 && s2 >= 0 && s2 <= 4)
    Trace.ensureSameBranches (Trace.of (leakyDstOff s1), Trace.of (leakyDstOff s2))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_barrett_secret_dstoff" "$TMP_DIR/s2a_237_neg_barrett_dstoff.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_barrett_srcoff.clef" <<'EOF'
module S2a237NegBarrettSrcOff

let leakySrcOff (secretSrcOff: int) : int =
    require (secretSrcOff >= 0 && secretSrcOff <= 4)
    let dst : int array = Array.zeroCreate 8
    let src : int array = Array.zeroCreate 8
    src.[4] <- 5
    Simd.barrettScale4 dst 0 src secretSrcOff 1 3 1073692673 536895488 29 30
    if dst.[0] = 0 then 1 else 0

prove ct_leaky_srcoff (s1: int) (s2: int) =
    require (s1 >= 0 && s1 <= 4 && s2 >= 0 && s2 <= 4)
    Trace.ensureSameBranches (Trace.of (leakySrcOff s1), Trace.of (leakySrcOff s2))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_barrett_secret_srcoff" "$TMP_DIR/s2a_237_neg_barrett_srcoff.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_butterfly_uoff.clef" <<'EOF'
module S2a237NegButterflyUOff

let leakyUOff (secretUOff: int) : int =
    require (secretUOff >= 0 && secretUOff <= 4)
    let buf : int array = Array.create 16 5
    Simd.barrettButterflyFwd4 buf secretUOff 8 1 3 1073692673 536895488 29 30
    if buf.[0] = 0 then 1 else 0

prove ct_leaky_uoff (s1: int) (s2: int) =
    require (s1 >= 0 && s1 <= 4 && s2 >= 0 && s2 <= 4)
    Trace.ensureSameBranches (Trace.of (leakyUOff s1), Trace.of (leakyUOff s2))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_butterfly_secret_uoff" "$TMP_DIR/s2a_237_neg_butterfly_uoff.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_mulvec_aoff.clef" <<'EOF'
module S2a237NegMulVecAOff

let leakyAOff (secretAOff: int) : int =
    require (secretAOff >= 0 && secretAOff <= 4)
    let dst : int array = Array.zeroCreate 8
    let a : int array = Array.create 8 5
    let b : int array = Array.create 8 3
    Simd.barrettMulVec4 dst 0 a secretAOff b 0 1 1073692673 536895488 29 30
    if dst.[0] = 0 then 1 else 0

prove ct_leaky_aoff (s1: int) (s2: int) =
    require (s1 >= 0 && s1 <= 4 && s2 >= 0 && s2 <= 4)
    Trace.ensureSameBranches (Trace.of (leakyAOff s1), Trace.of (leakyAOff s2))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_mulvec_secret_aoff" "$TMP_DIR/s2a_237_neg_mulvec_aoff.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_pos_public_idx.clef" <<'EOF'
module S2a237PosPublicIdx

let safePubIdx (pubOff: int) (secretVal: int) : int =
    require (pubOff >= 0 && pubOff < 4)
    let buf : int array = Array.zeroCreate 4
    buf.[pubOff] <- 7
    let branchRes = if buf.[0] = 7 then 1 else 0
    branchRes + secretVal

prove ct_safe_pub_idx (pubOff: int) (s1: int) (s2: int) =
    require (pubOff >= 0 && pubOff < 4)
    Trace.ensureSameBranches (Trace.of (safePubIdx pubOff s1), Trace.of (safePubIdx pubOff s2))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_public_idx_accepted" "$TMP_DIR/s2a_237_pos_public_idx.clef"

cat >"$TMP_DIR/s2a_237_neg_record_scalar.clef" <<'EOF'
module S2a237NegRecordScalar

type Box = { Data: int array }

let leakyRec (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 8
    let r = { Data = buf }
    r.Data.[s] <- 7
    if buf.[0] = 7 then 1 else 0

prove ct_leaky_rec (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakyRec x), Trace.of (leakyRec y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_record_field_scalar" "$TMP_DIR/s2a_237_neg_record_scalar.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_record_simd.clef" <<'EOF'
module S2a237NegRecordSimd

type Box = { Data: int array }

let leakyRecSimd (s: int) : int =
    require (s >= 0 && s <= 4)
    let buf : int array = Array.zeroCreate 8
    let src : int array = Array.create 8 5
    let r = { Data = buf }
    Simd.barrettScale4 r.Data s src 0 1 3 1073692673 536895488 29 30
    if buf.[0] > 5 then 1 else 0

prove ct_leaky_rec_simd (x: int) (y: int) =
    require (x >= 0 && x <= 4 && y >= 0 && y <= 4)
    Trace.ensureSameBranches (Trace.of (leakyRecSimd x), Trace.of (leakyRecSimd y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_record_field_simd" "$TMP_DIR/s2a_237_neg_record_simd.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_simd_or4_off.clef" <<'EOF'
module S2a237NegSimdOr4Off

let leakyOr4Off (s: int) : int =
    require (s >= 0 && s <= 4)
    let dst : int array = Array.zeroCreate 8
    let src : int array = Array.create 8 7
    Simd.or4 dst src s
    if dst.[0] = 7 then 1 else 0

prove ct_leaky_or4 (x: int) (y: int) =
    require (x >= 0 && x <= 4 && y >= 0 && y <= 4)
    Trace.ensureSameBranches (Trace.of (leakyOr4Off x), Trace.of (leakyOr4Off y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_simd_or4_secret_off" "$TMP_DIR/s2a_237_neg_simd_or4_off.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_simd_or4_4arg_dstoff.clef" <<'EOF'
module S2a237NegSimdOr4DstOff

let leakyOr4DstOff (s: int) : int =
    require (s >= 0 && s <= 4)
    let dst : int array = Array.zeroCreate 8
    let src : int array = Array.create 8 7
    Simd.or4 dst s src 0
    if dst.[0] = 7 then 1 else 0

prove ct_leaky_or4_dstoff (x: int) (y: int) =
    require (x >= 0 && x <= 4 && y >= 0 && y <= 4)
    Trace.ensureSameBranches (Trace.of (leakyOr4DstOff x), Trace.of (leakyOr4DstOff y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_simd_or4_4arg_secret_dstoff" "$TMP_DIR/s2a_237_neg_simd_or4_4arg_dstoff.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_simd_or4_4arg_srcoff.clef" <<'EOF'
module S2a237NegSimdOr4SrcOff

let leakyOr4SrcOff (s: int) : int =
    require (s >= 0 && s <= 4)
    let dst : int array = Array.zeroCreate 8
    let src : int array = Array.zeroCreate 8
    src.[4] <- 7
    Simd.or4 dst 0 src s
    if dst.[0] = 7 then 1 else 0

prove ct_leaky_or4_srcoff (x: int) (y: int) =
    require (x >= 0 && x <= 4 && y >= 0 && y <= 4)
    Trace.ensureSameBranches (Trace.of (leakyOr4SrcOff x), Trace.of (leakyOr4SrcOff y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_simd_or4_4arg_secret_srcoff" "$TMP_DIR/s2a_237_neg_simd_or4_4arg_srcoff.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_simd_and4_4arg_srcoff.clef" <<'EOF'
module S2a237NegSimdAnd4SrcOff

let leakyAnd4SrcOff (s: int) : int =
    require (s >= 0 && s <= 4)
    let dst : int array = Array.create 8 7
    let src : int array = Array.zeroCreate 8
    src.[4] <- 7
    Simd.and4 dst 0 src s
    if dst.[0] = 7 then 1 else 0

prove ct_leaky_and4_srcoff (x: int) (y: int) =
    require (x >= 0 && x <= 4 && y >= 0 && y <= 4)
    Trace.ensureSameBranches (Trace.of (leakyAnd4SrcOff x), Trace.of (leakyAnd4SrcOff y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_simd_and4_4arg_secret_srcoff" "$TMP_DIR/s2a_237_neg_simd_and4_4arg_srcoff.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_identity_alias.clef" <<'EOF'
module S2a237NegIdentityAlias

let identity (a: int array) : int array = a

let leakyId (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    let alias = identity buf
    alias.[s] <- 7
    if buf.[0] = 7 then 1 else 0

prove ct_leaky_id (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakyId x), Trace.of (leakyId y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_identity_call_alias" "$TMP_DIR/s2a_237_neg_identity_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_tuple_destructure.clef" <<'EOF'
module S2a237NegTupleDestructure

let leakyTup (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    let (a, _k) = (buf, 0)
    a.[s] <- 7
    if buf.[0] = 7 then 1 else 0

prove ct_leaky_tup (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakyTup x), Trace.of (leakyTup y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_tuple_destructure_alias" "$TMP_DIR/s2a_237_neg_tuple_destructure.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_helper_recfield.clef" <<'EOF'
module S2a237NegHelperRecField

type Box = { Data: int array }

let helperW (a: int array) (off: int) : unit =
    require (a.Length >= 8 && off >= 0 && off < 4)
    a.[off] <- 7

let leakyHelperRec (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 8
    let r = { Data = buf }
    helperW r.Data s
    if buf.[0] = 7 then 1 else 0

prove ct_leaky_helper_rec (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakyHelperRec x), Trace.of (leakyHelperRec y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_helper_record_field_out" "$TMP_DIR/s2a_237_neg_helper_recfield.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_fst_alias.clef" <<'EOF'
module S2a237NegFstAlias

let leakyFst (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    let pair = (buf, 0)
    let a = fst pair
    a.[s] <- 7
    if buf.[0] = 7 then 1 else 0

prove ct_leaky_fst (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakyFst x), Trace.of (leakyFst y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_fst_projection_alias" "$TMP_DIR/s2a_237_neg_fst_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_interproc_alias.clef" <<'EOF'
module S2a237NegInterprocAlias

let writeAndBranch (a: int array) (b: int array) (s: int) : int =
    require (a.Length >= 4 && b.Length >= 4 && s >= 0 && s < 4)
    a.[s] <- 7
    if b.[0] = 7 then 1 else 0

let leakyAliasCall (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    writeAndBranch buf buf s

prove ct_leaky_alias_call (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakyAliasCall x), Trace.of (leakyAliasCall y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_interproc_aliased_params" "$TMP_DIR/s2a_237_neg_interproc_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_trace_entry_alias.clef" <<'EOF'
module S2a237NegTraceEntryAlias

let writeAndBranch (a: int array) (b: int array) (s: int) : int =
    require (a.Length >= 4 && b.Length >= 4 && s >= 0 && s < 4)
    a.[s] <- 7
    if b.[0] = 7 then 1 else 0

prove ct_direct_entry_alias (buf: int array) (x: int) (y: int) =
    require (buf.Length >= 4 && x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (writeAndBranch buf buf x), Trace.of (writeAndBranch buf buf y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_direct_trace_entry_alias" "$TMP_DIR/s2a_237_neg_trace_entry_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_call_arg_root_alias.clef" <<'EOF'
module S2a237NegCallArgRootAlias

let identity (a: int array) : int array = a

let writeAndBranch (a: int array) (b: int array) (s: int) : int =
    require (a.Length >= 4 && b.Length >= 4 && s >= 0 && s < 4)
    a.[s] <- 7
    if b.[0] = 7 then 1 else 0

let leakyArgRoot (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    writeAndBranch (identity buf) buf s

prove ct_arg_root_alias (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakyArgRoot x), Trace.of (leakyArgRoot y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_call_arg_root_alias" "$TMP_DIR/s2a_237_neg_call_arg_root_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_distinct_may_alias.clef" <<'EOF'
module S2a237NegDistinctMayAlias

let writeAndBranch (a: int array) (b: int array) (s: int) : int =
    require (a.Length >= 4 && b.Length >= 4 && s >= 0 && s < 4)
    a.[s] <- 7
    if b.[0] = 7 then 1 else 0

prove ct_may_alias (p: int array) (q: int array) (x: int) (y: int) =
    require (p.Length >= 4 && q.Length >= 4 && x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (writeAndBranch p q x), Trace.of (writeAndBranch p q y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_direct_entry_distinct_may_alias" "$TMP_DIR/s2a_237_neg_distinct_may_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_match_pat_alias_scalar.clef" <<'EOF'
module S2a237NegMatchPatAliasScalar

let leakMatch (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    match Some buf with
    | Some alias -> alias.[s] <- 7
    | None -> ()
    if buf.[0] = 7 then 1 else 0

prove ct_match_pat_scalar (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakMatch x), Trace.of (leakMatch y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_match_pattern_alias_scalar" "$TMP_DIR/s2a_237_neg_match_pat_alias_scalar.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_match_pat_alias_simd.clef" <<'EOF'
module S2a237NegMatchPatAliasSimd

let leakMatchSimd (s: int) : int =
    require (s >= 0 && s <= 4)
    let buf : int array = Array.zeroCreate 8
    let src : int array = Array.create 8 5
    match Some buf with
    | Some alias -> Simd.barrettScale4 alias s src 0 1 3 1073692673 536895488 29 30
    | None -> ()
    if buf.[0] > 5 then 1 else 0

prove ct_match_pat_simd (x: int) (y: int) =
    require (x >= 0 && x <= 4 && y >= 0 && y <= 4)
    Trace.ensureSameBranches (Trace.of (leakMatchSimd x), Trace.of (leakMatchSimd y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_match_pattern_alias_simd" "$TMP_DIR/s2a_237_neg_match_pat_alias_simd.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_match_result_alias.clef" <<'EOF'
module S2a237NegMatchResultAlias

let leakMatchResult (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    let alias =
        match Some buf with
        | Some a -> a
        | None -> buf
    alias.[s] <- 7
    if buf.[0] = 7 then 1 else 0

prove ct_match_result_alias (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakMatchResult x), Trace.of (leakMatchResult y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_match_result_alias" "$TMP_DIR/s2a_237_neg_match_result_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_block_result_alias.clef" <<'EOF'
module S2a237NegBlockResultAlias

let leakBlockResult (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    let alias =
        let tmp = buf
        tmp
    alias.[s] <- 7
    if buf.[0] = 7 then 1 else 0

prove ct_block_result_alias (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakBlockResult x), Trace.of (leakBlockResult y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_block_result_alias" "$TMP_DIR/s2a_237_neg_block_result_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_match_result_interproc.clef" <<'EOF'
module S2a237NegMatchResultInterproc

let writeAndBranch (a: int array) (b: int array) (s: int) : int =
    require (a.Length >= 4 && b.Length >= 4 && s >= 0 && s < 4)
    a.[s] <- 7
    if b.[0] = 7 then 1 else 0

let leakMatchArg (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    writeAndBranch (match Some buf with | Some a -> a | None -> buf) buf s

prove ct_match_result_interproc (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakMatchArg x), Trace.of (leakMatchArg y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_match_result_interproc_arg" "$TMP_DIR/s2a_237_neg_match_result_interproc.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_assignfield_alias.clef" <<'EOF'
module S2a237NegAssignFieldAlias

type MutBox = { mutable Data: int array }

let leakFieldReplace (s: int) : int =
    require (s >= 0 && s < 4)
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    let r = { Data = a }
    r.Data <- b
    r.Data.[s] <- 7
    if b.[0] = 7 then 1 else 0

prove ct_field_replace_neg (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakFieldReplace x), Trace.of (leakFieldReplace y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_assignfield_alias_replacement" "$TMP_DIR/s2a_237_neg_assignfield_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_pos_assignfield_pub.clef" <<'EOF'
module S2a237PosAssignFieldPub

type MutBox = { mutable Data: int array }

let safeFieldReplace (pubOff: int) (secVal: int) : int =
    require (pubOff >= 0 && pubOff < 4)
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    let r = { Data = a }
    r.Data <- b
    r.Data.[pubOff] <- 7
    let k = if b.[0] = 7 then 1 else 0
    k + secVal

prove ct_field_replace_pos (pubOff: int) (x: int) (y: int) =
    require (pubOff >= 0 && pubOff < 4)
    Trace.ensureSameBranches (Trace.of (safeFieldReplace pubOff x), Trace.of (safeFieldReplace pubOff y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_assignfield_public_index" "$TMP_DIR/s2a_237_pos_assignfield_pub.clef"

cat >"$TMP_DIR/s2a_237_neg_global_user_call.clef" <<'EOF'
module S2a237NegGlobalUserCall

let gArr : int array = Array.zeroCreate 4

let writeGlobal (s: int) : unit =
    require (s >= 0 && s < 4 && gArr.Length >= 4)
    gArr.[s] <- 7

let leakGlobalWrite (s: int) : int =
    require (s >= 0 && s < 4 && gArr.Length >= 4)
    writeGlobal s
    if gArr.[0] = 7 then 1 else 0

prove ct_global_write_neg (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4 && gArr.Length >= 4)
    Trace.ensureSameBranches (Trace.of (leakGlobalWrite x), Trace.of (leakGlobalWrite y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_global_user_call_write" "$TMP_DIR/s2a_237_neg_global_user_call.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_global_callee_read.clef" <<'EOF'
module S2a237NegGlobalCalleeRead

let gArr2 : int array = Array.zeroCreate 4

let readGlobal () : int =
    require (gArr2.Length >= 4)
    if gArr2.[0] = 7 then 1 else 0

let leakGlobalRead (s: int) : int =
    require (s >= 0 && s < 4 && gArr2.Length >= 4)
    gArr2.[s] <- 7
    readGlobal ()

prove ct_global_read_neg (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4 && gArr2.Length >= 4)
    Trace.ensureSameBranches (Trace.of (leakGlobalRead x), Trace.of (leakGlobalRead y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_global_caller_to_callee_read" "$TMP_DIR/s2a_237_neg_global_callee_read.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_pos_global_user_call_pub.clef" <<'EOF'
module S2a237PosGlobalUserCallPub

let gArr3 : int array = Array.zeroCreate 4

let writeGlobalPub (pubOff: int) : unit =
    require (pubOff >= 0 && pubOff < 4 && gArr3.Length >= 4)
    gArr3.[pubOff] <- 7

let safeGlobalWrite (pubOff: int) (secVal: int) : int =
    require (pubOff >= 0 && pubOff < 4 && gArr3.Length >= 4)
    writeGlobalPub pubOff
    let k = if gArr3.[0] = 7 then 1 else 0
    k + secVal

prove ct_global_write_pos (pubOff: int) (x: int) (y: int) =
    require (pubOff >= 0 && pubOff < 4 && gArr3.Length >= 4)
    Trace.ensureSameBranches (Trace.of (safeGlobalWrite pubOff x), Trace.of (safeGlobalWrite pubOff y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_global_user_call_public_idx" "$TMP_DIR/s2a_237_pos_global_user_call_pub.clef"

cat >"$TMP_DIR/s2a_237_neg_global_ret_branch.clef" <<'EOF'
module S2a237NegGlobalRetBranch

let gRet : int array = Array.zeroCreate 4

let readGlobalRet () : int =
    require (gRet.Length >= 4)
    gRet.[0]

let leakGlobalRet (s: int) : int =
    require (s >= 0 && s < 4 && gRet.Length >= 4)
    gRet.[s] <- 7
    if readGlobalRet () = 7 then 1 else 0

prove ct_global_ret_neg (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4 && gRet.Length >= 4)
    Trace.ensureSameBranches (Trace.of (leakGlobalRet x), Trace.of (leakGlobalRet y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_global_return_value_caller_branch" "$TMP_DIR/s2a_237_neg_global_ret_branch.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_pos_global_ret_pub.clef" <<'EOF'
module S2a237PosGlobalRetPub

let gRetPub : int array = Array.zeroCreate 4

let readGlobalRetPub () : int =
    require (gRetPub.Length >= 4)
    gRetPub.[0]

let safeGlobalRet (pubOff: int) (secVal: int) : int =
    require (pubOff >= 0 && pubOff < 4 && gRetPub.Length >= 4)
    gRetPub.[pubOff] <- 7
    let k = if readGlobalRetPub () = 7 then 1 else 0
    k + secVal

prove ct_global_ret_pos (pubOff: int) (x: int) (y: int) =
    require (pubOff >= 0 && pubOff < 4 && gRetPub.Length >= 4)
    Trace.ensureSameBranches (Trace.of (safeGlobalRet pubOff x), Trace.of (safeGlobalRet pubOff y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_global_return_value_public_idx" "$TMP_DIR/s2a_237_pos_global_ret_pub.clef"

cat >"$TMP_DIR/s2a_237_neg_formal_global_nested.clef" <<'EOF'
module S2a237NegFormalGlobalNested

let gAlias1 : int array = Array.zeroCreate 4

let writeAndObserve1 (a: int array) (s: int) : int =
    require (a.Length >= 4 && gAlias1.Length >= 4 && s >= 0 && s < 4)
    a.[s] <- 7
    if gAlias1.[0] = 7 then 1 else 0

let leakFormalGlobalNested (s: int) : int =
    require (s >= 0 && s < 4 && gAlias1.Length >= 4)
    writeAndObserve1 gAlias1 s

prove ct_formal_global_nested (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4 && gAlias1.Length >= 4)
    Trace.ensureSameBranches (Trace.of (leakFormalGlobalNested x), Trace.of (leakFormalGlobalNested y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_formal_global_alias_nested_scalar" "$TMP_DIR/s2a_237_neg_formal_global_nested.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_formal_global_direct.clef" <<'EOF'
module S2a237NegFormalGlobalDirect

let gAlias2 : int array = Array.zeroCreate 4

let writeAndObserve2 (a: int array) (s: int) : int =
    require (a.Length >= 4 && gAlias2.Length >= 4 && s >= 0 && s < 4)
    a.[s] <- 7
    if gAlias2.[0] = 7 then 1 else 0

prove ct_formal_global_direct (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4 && gAlias2.Length >= 4)
    Trace.ensureSameBranches (Trace.of (writeAndObserve2 gAlias2 x), Trace.of (writeAndObserve2 gAlias2 y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_formal_global_alias_direct_trace_scalar" "$TMP_DIR/s2a_237_neg_formal_global_direct.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_formal_global_simd.clef" <<'EOF'
module S2a237NegFormalGlobalSimd

let gAlias3 : int array = Array.zeroCreate 8

let writeSimdAndObserve (a: int array) (s: int) : int =
    require (a.Length >= 8 && gAlias3.Length >= 8 && s >= 0 && s <= 4)
    let src : int array = Array.create 8 5
    Simd.barrettScale4 a s src 0 1 3 1073692673 536895488 29 30
    if gAlias3.[0] > 5 then 1 else 0

prove ct_formal_global_simd (x: int) (y: int) =
    require (x >= 0 && x <= 4 && y >= 0 && y <= 4 && gAlias3.Length >= 8)
    Trace.ensureSameBranches (Trace.of (writeSimdAndObserve gAlias3 x), Trace.of (writeSimdAndObserve gAlias3 y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_formal_global_alias_direct_trace_simd" "$TMP_DIR/s2a_237_neg_formal_global_simd.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_ret_global_scalar.clef" <<'EOF'
module S2a237NegRetGlobalScalar

let gRetAlias1 : int array = Array.zeroCreate 4

let getBuf1 () : int array = gRetAlias1

let leakRetGlobalScalar (s: int) : int =
    require (s >= 0 && s < 4 && gRetAlias1.Length >= 4)
    let a = getBuf1 ()
    gRetAlias1.[s] <- 7
    if a.[0] = 7 then 1 else 0

prove ct_ret_global_scalar (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4 && gRetAlias1.Length >= 4)
    Trace.ensureSameBranches (Trace.of (leakRetGlobalScalar x), Trace.of (leakRetGlobalScalar y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_returned_global_alias_scalar" "$TMP_DIR/s2a_237_neg_ret_global_scalar.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_neg_ret_global_simd.clef" <<'EOF'
module S2a237NegRetGlobalSimd

let gRetAlias2 : int array = Array.zeroCreate 8

let getBuf2 () : int array = gRetAlias2

let leakRetGlobalSimd (s: int) : int =
    require (s >= 0 && s <= 4 && gRetAlias2.Length >= 8)
    let a = getBuf2 ()
    let src : int array = Array.create 8 5
    Simd.barrettScale4 gRetAlias2 s src 0 1 3 1073692673 536895488 29 30
    if a.[0] > 5 then 1 else 0

prove ct_ret_global_simd (x: int) (y: int) =
    require (x >= 0 && x <= 4 && y >= 0 && y <= 4 && gRetAlias2.Length >= 8)
    Trace.ensureSameBranches (Trace.of (leakRetGlobalSimd x), Trace.of (leakRetGlobalSimd y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_returned_global_alias_simd" "$TMP_DIR/s2a_237_neg_ret_global_simd.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_pos_ret_global_pub.clef" <<'EOF'
module S2a237PosRetGlobalPub

let gRetAlias3 : int array = Array.zeroCreate 4

let getBuf3 () : int array = gRetAlias3

let safeRetGlobalPub (pubOff: int) (secVal: int) : int =
    require (pubOff >= 0 && pubOff < 4 && gRetAlias3.Length >= 4)
    let a = getBuf3 ()
    gRetAlias3.[pubOff] <- 7
    let k = if a.[0] = 7 then 1 else 0
    k + secVal

prove ct_ret_global_pub (pubOff: int) (x: int) (y: int) =
    require (pubOff >= 0 && pubOff < 4 && gRetAlias3.Length >= 4)
    Trace.ensureSameBranches (Trace.of (safeRetGlobalPub pubOff x), Trace.of (safeRetGlobalPub pubOff y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_returned_global_alias_public_idx" "$TMP_DIR/s2a_237_pos_ret_global_pub.clef"

cat >"$TMP_DIR/s2a_237_neg_captured_array_nested.clef" <<'EOF'
module S2a237NegCapturedArrayNested

let leakCapturedArr (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    let writeCap (off: int) : unit =
        require (off >= 0 && off < 4 && buf.Length >= 4)
        buf.[off] <- 7
    writeCap s
    if buf.[0] = 7 then 1 else 0

prove ct_captured_arr_neg (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakCapturedArr x), Trace.of (leakCapturedArr y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_captured_array_nested_call" "$TMP_DIR/s2a_237_neg_captured_array_nested.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_pos_captured_array_pub.clef" <<'EOF'
module S2a237PosCapturedArrayPub

let safeCapturedArr (pubOff: int) (secVal: int) : int =
    require (pubOff >= 0 && pubOff < 4)
    let buf : int array = Array.zeroCreate 4
    let writeCap (off: int) : unit =
        require (off >= 0 && off < 4 && buf.Length >= 4)
        buf.[off] <- 7
    writeCap pubOff
    let k = if buf.[0] = 7 then 1 else 0
    k + secVal

prove ct_captured_arr_pos (pubOff: int) (x: int) (y: int) =
    require (pubOff >= 0 && pubOff < 4)
    Trace.ensureSameBranches (Trace.of (safeCapturedArr pubOff x), Trace.of (safeCapturedArr pubOff y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_captured_array_public_idx" "$TMP_DIR/s2a_237_pos_captured_array_pub.clef"

cat >"$TMP_DIR/s2a_237_neg_formal_capture_alias.clef" <<'EOF'
module S2a237NegFormalCaptureAlias

let leakFormalCap (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    let observe (a: int array) (off: int) : int =
        require (a.Length >= 4 && buf.Length >= 4 && off >= 0 && off < 4)
        a.[off] <- 7
        if buf.[0] = 7 then 1 else 0
    observe buf s

prove ct_formal_cap_neg (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakFormalCap x), Trace.of (leakFormalCap y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_formal_capture_alias" "$TMP_DIR/s2a_237_neg_formal_capture_alias.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_pos_formal_capture_disjoint.clef" <<'EOF'
module S2a237PosFormalCaptureDisjoint

let safeFormalCapDisjoint (s: int) : int =
    require (s >= 0 && s < 4)
    let buf : int array = Array.zeroCreate 4
    let other : int array = Array.zeroCreate 4
    let observeDisjoint (a: int array) (off: int) : int =
        require (a.Length >= 4 && buf.Length >= 4 && off >= 0 && off < 4)
        a.[off] <- 7
        if buf.[0] = 7 then 1 else 0
    observeDisjoint other s

prove ct_formal_cap_pos (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (safeFormalCapDisjoint x), Trace.of (safeFormalCapDisjoint y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_formal_capture_disjoint" "$TMP_DIR/s2a_237_pos_formal_capture_disjoint.clef"

cat >"$TMP_DIR/s2a_237_neg_ret_global_reassigned.clef" <<'EOF'
module S2a237NegRetGlobalReassigned

let gA : int array = Array.zeroCreate 4
let gB : int array = Array.zeroCreate 4

let getBufReassigned () : int array =
    let mutable picked = gA
    picked <- gB
    picked

let leakRetGlobalReassigned (s: int) : int =
    require (s >= 0 && s < 4 && gB.Length >= 4)
    let alias = getBufReassigned ()
    gB.[s] <- 7
    if alias.[0] = 7 then 1 else 0

prove ct_ret_global_reassigned (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4 && gB.Length >= 4)
    Trace.ensureSameBranches (Trace.of (leakRetGlobalReassigned x), Trace.of (leakRetGlobalReassigned y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_returned_global_reassigned_local" "$TMP_DIR/s2a_237_neg_ret_global_reassigned.clef" "CCS8482"

cat >"$TMP_DIR/s2a_237_pos_disjoint_fresh_arrays.clef" <<'EOF'
module S2a237PosDisjointFresh

let writeFreshAndBranch (s: int) : int =
    require (s >= 0 && s < 4)
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    a.[s] <- 7
    if b.[0] = 7 then 1 else 0

prove ct_disjoint_fresh (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (writeFreshAndBranch x), Trace.of (writeFreshAndBranch y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_disjoint_fresh_arrays" "$TMP_DIR/s2a_237_pos_disjoint_fresh_arrays.clef"

# Saturation fail-closed control (>64 tainted locals must never fail open)
SAT_237="$TMP_DIR/s2a_237_neg_saturation.clef"
{
    echo "module S2a237NegSaturation"
    echo ""
    echo "let satLeak (s: int) : int ="
    echo "    require (s >= 0 && s < 4)"
    for k in $(seq 1 70); do
        echo "    let v${k} = s + ${k}"
    done
    echo "    if v70 > 71 then 1 else 0"
    echo ""
    echo "prove ct_sat_leak (x: int) (y: int) ="
    echo "    require (x >= 0 && x < 4 && y >= 0 && y < 4)"
    echo "    Trace.ensureSameBranches (Trace.of (satLeak x), Trace.of (satLeak y))"
    echo ""
    echo "[<EntryPoint>]"
    echo "let main (_: string array) : int = 0"
} >"$SAT_237"
expect_check_diag "237_neg_taint_table_saturation_failclosed" "$SAT_237" "CCS8483"

# Trace-entry formal-to-reachable-global may-alias negative (unconstrained array param p may equal module global g)
cat >"$TMP_DIR/s2a_237_neg_trace_entry_param_global.clef" <<'EOF'
module S2a237NegTraceEntryParamGlobal

let gEntry : int array = Array.zeroCreate 4

let observeParamGlobal (a: int array) (s: int) : int =
    require (a.Length >= 4 && gEntry.Length >= 4 && s >= 0 && s < 4)
    a.[s] <- 7
    if gEntry.[0] = 7 then 1 else 0

prove ct_param_global_may_alias (p: int array) (x: int) (y: int) =
    require (p.Length >= 4 && gEntry.Length >= 4 && x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (observeParamGlobal p x), Trace.of (observeParamGlobal p y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_trace_entry_param_global_may_alias" "$TMP_DIR/s2a_237_neg_trace_entry_param_global.clef" "CCS8482"

# Disjoint positive: fresh local array written at secret index is provably disjoint from module global g
cat >"$TMP_DIR/s2a_237_pos_fresh_local_vs_global.clef" <<'EOF'
module S2a237PosFreshLocalVsGlobal

let gDisjoint : int array = Array.zeroCreate 4

let observeFreshLocal (p: int array) (s: int) : int =
    require (p.Length >= 4 && gDisjoint.Length >= 4 && s >= 0 && s < 4)
    let localArr : int array = Array.zeroCreate 4
    localArr.[s] <- 7
    if gDisjoint.[0] = 7 then p.[0] else 0

prove ct_fresh_local_vs_global (p: int array) (x: int) (y: int) =
    require (p.Length >= 4 && gDisjoint.Length >= 4 && x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (observeFreshLocal p x), Trace.of (observeFreshLocal p y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_trace_entry_fresh_local_vs_global" "$TMP_DIR/s2a_237_pos_fresh_local_vs_global.clef"

# Interprocedural public callee alias mutation negative (callee assigns r.Data <- b while both args are public)
cat >"$TMP_DIR/s2a_237_neg_callee_field_alias_public.clef" <<'EOF'
module S2a237NegCalleeFieldAliasPublic

type MutBox = { mutable Data: int array }

let replaceBox (r: MutBox) (b: int array) : unit =
    r.Data <- b

let leakPublicCalleeAlias (s: int) : int =
    require (s >= 0 && s < 4)
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    let r = { Data = a }
    replaceBox r b
    b.[s] <- 7
    if r.Data.Length >= 1 then
        if r.Data.[0] = 7 then 1 else 0
    else 0

prove ct_callee_field_alias_public (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakPublicCalleeAlias x), Trace.of (leakPublicCalleeAlias y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_callee_field_alias_public_call" "$TMP_DIR/s2a_237_neg_callee_field_alias_public.clef" "CCS8482"

# Interprocedural tainted-arg callee alias mutation negative (b already tainted before replaceBox r b)
cat >"$TMP_DIR/s2a_237_neg_callee_field_alias_tainted.clef" <<'EOF'
module S2a237NegCalleeFieldAliasTainted

type MutBox = { mutable Data: int array }

let replaceBox (r: MutBox) (b: int array) : unit =
    r.Data <- b

let leakTaintedCalleeAlias (s: int) : int =
    require (s >= 0 && s < 4)
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    let r = { Data = a }
    b.[s] <- 7
    replaceBox r b
    if r.Data.Length >= 1 then
        if r.Data.[0] = 7 then 1 else 0
    else 0

prove ct_callee_field_alias_tainted (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakTaintedCalleeAlias x), Trace.of (leakTaintedCalleeAlias y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_callee_field_alias_tainted_arg" "$TMP_DIR/s2a_237_neg_callee_field_alias_tainted.clef" "CCS8482"

# Interprocedural callee alias mutation positive (public index write only; secret unused in aliased storage)
cat >"$TMP_DIR/s2a_237_pos_callee_field_alias_public_idx.clef" <<'EOF'
module S2a237PosCalleeFieldAliasPublicIdx

type MutBox = { mutable Data: int array }

let replaceBox (r: MutBox) (b: int array) : unit =
    r.Data <- b

let safeCalleeAlias (s: int) : int =
    require (s >= 0 && s < 4)
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    let r = { Data = a }
    replaceBox r b
    b.[0] <- 7
    let k =
        if r.Data.Length >= 1 then
            if r.Data.[0] = 7 then 1 else 0
        else 0
    k + s

prove ct_callee_field_alias_pos (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (safeCalleeAlias x), Trace.of (safeCalleeAlias y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_callee_field_alias_public_idx" "$TMP_DIR/s2a_237_pos_callee_field_alias_public_idx.clef"

# Direct mutable-element array store negative (`slots.[0] <- b; b.[s] <- 7; if slots.[0].[0] = 7`)
cat >"$TMP_DIR/s2a_237_neg_assignidx_mutable_elem.clef" <<'EOF'
module S2a237NegAssignIdxMutElem

let leakMutElem (s: int) : int =
    require (s >= 0 && s < 4)
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    let slots : int array array = Array.create 1 a
    slots.[0] <- b
    b.[s] <- 7
    let observed = slots.[0]
    if observed.Length >= 1 then
        if observed.[0] = 7 then 1 else 0
    else 0

prove ct_assignidx_mut_elem (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakMutElem x), Trace.of (leakMutElem y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_assignidx_mutable_elem_alias" "$TMP_DIR/s2a_237_neg_assignidx_mutable_elem.clef" "CCS8482"

# Array.create mutable initializer alias negative (`let slots = Array.create 1 a; a.[s] <- 7; if slots.[0].[0] = 7`)
cat >"$TMP_DIR/s2a_237_neg_arrcreate_mut_init.clef" <<'EOF'
module S2a237NegArrCreateMutInit

let leakArrCreateInit (s: int) : int =
    require (s >= 0 && s < 4)
    let a : int array = Array.zeroCreate 4
    let slots : int array array = Array.create 1 a
    a.[s] <- 7
    let observed = slots.[0]
    if observed.Length >= 1 then
        if observed.[0] = 7 then 1 else 0
    else 0

prove ct_arrcreate_mut_init (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (leakArrCreateInit x), Trace.of (leakArrCreateInit y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_diag "237_neg_array_create_mutable_init_alias" "$TMP_DIR/s2a_237_neg_arrcreate_mut_init.clef" "CCS8482"

# Direct mutable-element array store positive (public index write only; secret unused in aliased storage)
cat >"$TMP_DIR/s2a_237_pos_assignidx_mutable_elem_pub.clef" <<'EOF'
module S2a237PosAssignIdxMutElemPub

let safeMutElem (s: int) : int =
    require (s >= 0 && s < 4)
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    let slots : int array array = Array.create 1 a
    slots.[0] <- b
    b.[0] <- 7
    let observed = slots.[0]
    let k =
        if observed.Length >= 1 then
            if observed.[0] = 7 then 1 else 0
        else 0
    k + s

prove ct_assignidx_mut_elem_pos (x: int) (y: int) =
    require (x >= 0 && x < 4 && y >= 0 && y < 4)
    Trace.ensureSameBranches (Trace.of (safeMutElem x), Trace.of (safeMutElem y))

[<EntryPoint>]
let main (_: string array) : int = 0
EOF
expect_check_ok "237_pos_assignidx_mutable_elem_public_idx" "$TMP_DIR/s2a_237_pos_assignidx_mutable_elem_pub.clef"

# ---------------------------------------------------------------------------
# 5. clef#239: Array.zeroCreate rejects payload-DU and Result (CCS8530)
# ---------------------------------------------------------------------------
cat >"$TMP_DIR/s2a_239_neg_multi_pdu.clef" <<'EOF'
module S2a239NegMultiPdu

type MultiPdu =
    | Pair of int * int
    | Single of int

[<EntryPoint>]
let main (_: string array) : int =
    let xs : MultiPdu array = Array.zeroCreate 4
    match xs.[0] with
    | Pair (a, b) -> a + b
    | Single a -> a
EOF
expect_check_diag "239_neg_multi_payload_du" "$TMP_DIR/s2a_239_neg_multi_pdu.clef" "CCS8530"

cat >"$TMP_DIR/s2a_239_neg_scalar_pdu.clef" <<'EOF'
module S2a239NegScalarPdu

type ScalarPdu =
    | S0 of int
    | S1 of int

[<EntryPoint>]
let main (_: string array) : int =
    let xs : ScalarPdu array = Array.zeroCreate 4
    match xs.[0] with
    | S0 a -> a
    | S1 b -> b
EOF
expect_check_diag "239_neg_scalar_payload_du" "$TMP_DIR/s2a_239_neg_scalar_pdu.clef" "CCS8530"

cat >"$TMP_DIR/s2a_239_neg_result.clef" <<'EOF'
module S2a239NegResult

[<EntryPoint>]
let main (_: string array) : int =
    let xs : Result<int, int> array = Array.zeroCreate 4
    match xs.[0] with
    | Ok v -> v
    | Error e -> e
EOF
expect_check_diag "239_neg_result_zero_create" "$TMP_DIR/s2a_239_neg_result.clef" "CCS8530"

cat >"$TMP_DIR/s2a_239_pos_tag_only_and_create.clef" <<'EOF'
module S2a239PosTagOnlyAndCreate

type Color =
    | Red
    | Green
    | Blue

type MultiPdu =
    | Pair of int * int
    | Single of int

[<EntryPoint>]
let main (_: string array) : int =
    let cs : Color array = Array.zeroCreate 4
    let cVal =
        match cs.[0] with
        | Red -> 10
        | Green -> 20
        | Blue -> 30
    let ps : MultiPdu array = Array.create 4 (Pair (11, 21))
    let pVal =
        match ps.[2] with
        | Pair (a, b) -> a + b
        | Single a -> a
    let rs : Result<int, int> array = Array.create 4 (Ok 100)
    let rVal =
        match rs.[3] with
        | Ok v -> v
        | Error e -> e
    cVal + pVal + rVal
EOF
expect_run_rc "239_pos_tag_only_du_and_array_create" "$TMP_DIR/s2a_239_pos_tag_only_and_create.clef" 142

echo "=== Summary: PASS=$PASS FAIL=$FAIL ==="
[ "$FAIL" -eq 0 ]
