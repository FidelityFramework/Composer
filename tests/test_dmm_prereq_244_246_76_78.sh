#!/usr/bin/env bash
# Tranche 1C-1 discriminating regression suite covering:
#   - clef#244: Baker local escape & scope-exit memref.dealloc inside FnFlag.Lambda bodies (incl. nested capture & recursion)
#   - clef#246: Scalar-element For and ArrComp.ForIn view/array iteration non-escape + ref-element For/ArrComp & CeSeqFor F3 fail-closed
#   - Alex#78:  Block-exit memref.dealloc table >= 240 entries (40-buffer single-block control)
#   - Alex#76:  Post-call backing-buffer memref.dealloc for anonymous dynamic/oversized view-wrapped call args (User + builtin consumers)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEF_BIN="${1:-${SCRIPT_DIR}/../.artifacts/clef}"
NEG_CLEF_BIN="${2:-}"

echo "test_script=$(sha256sum "${BASH_SOURCE[0]}")"
echo "tested_compiler=$(sha256sum "$CLEF_BIN")"
if [[ -n "$NEG_CLEF_BIN" && -x "$NEG_CLEF_BIN" ]]; then
    echo "neg_compiler=$(sha256sum "$NEG_CLEF_BIN")"
fi

WORK="$(mktemp -d /tmp/dmm-prereq-test.XXXXXX)"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cat > "$WORK/DmmPrereq.clef" << 'EOF'
module DmmPrereq

module Seq : ceSeq =
    let _seqTag = 0

// Non-escaping view consumer (Alex#76, clef#246)
let sumRoView (v: ReadOnlyView<int>) : int =
    let mutable acc = 0
    for x in v do
        acc <- acc + x
    acc

// Escaping view pass-through (Alex#76 negative control: must NOT prematurely dealloc backing buffer!)
let escapeRoView (v: ReadOnlyView<int>) : ReadOnlyView<int> = v

// --- clef#244: Lambda local dynamic buffer dealloc (positive), nested capture, recursion, escaping return (negative) ---
let test_lambda_local (n: int) : int =
    let worker = fun (k: int) ->
        let tmp : int array = Array.zeroCreate k
        let mutable i = 0
        while i < k do
            tmp.[i] <- i + 1
            i <- i + 1
        let mutable s = 0
        for x in tmp do
            s <- s + x
        s
    worker n

let test_lambda_capture_and_local (n: int) : int =
    let outer : int array = Array.zeroCreate n
    outer.[0] <- 77
    let f = fun (k: int) ->
        let inner : int array = Array.zeroCreate k
        inner.[0] <- outer.[0] + 1
        inner.[0]
    let r = f n
    r + outer.[0]

let test_lambda_nested_capture (n: int) : int =
    let outer : int array = Array.zeroCreate n
    outer.[0] <- 50
    let f1 = fun (k: int) ->
        let mid : int array = Array.zeroCreate k
        mid.[0] <- outer.[0] + 5
        let f2 = fun (m: int) ->
            let leaf : int array = Array.zeroCreate m
            leaf.[0] <- mid.[0] + 7
            leaf.[0]
        f2 k + mid.[0]
    f1 n + outer.[0]

let test_lambda_rec_local (n: int) : int =
    let rec go (k: int) : int =
        if k <= 0 then 0
        else
            let tmp : int array = Array.create k 3
            tmp.[0] + go (k - 1)
    go n

let test_lambda_escape_neg (n: int) : int array =
    let mk = fun (k: int) ->
        let out : int array = Array.zeroCreate k
        if k > 0 then out.[0] <- 12345
        out
    mk n

// --- clef#246: Scalar-element For and ArrComp.ForIn (positive) + ref-element For & ArrComp (negative) + CeSeqFor F3 ---
let test_for_scalar_local (n: int) : int =
    let dynArr : int array = Array.zeroCreate n
    let mutable i = 0
    while i < n do
        dynArr.[i] <- i + 3
        i <- i + 1
    let mutSum =
        let mutable s = 0
        for x in dynArr do
            s <- s + x
        s
    let roV = View.asReadOnly (View.ofArray dynArr)
    let vSum =
        let mutable s2 = 0
        for y in roV do
            s2 <- s2 + y
        s2
    let comp : int array = [ for z in roV -> z + 1 ]
    let cSum =
        let mutable s3 = 0
        for w in comp do
            s3 <- s3 + w
        s3
    mutSum + vSum + cSum

let test_for_const_stack () : int =
    let small : int array = Array.zeroCreate 8
    small.[0] <- 10
    small.[7] <- 20
    let mutable acc = 0
    for x in small do
        acc <- acc + x
    acc

let test_for_ref_elem_neg (n: int) : int array =
    let r0 : int array = Array.zeroCreate n
    let r1 : int array = Array.zeroCreate n
    if n > 0 then
        r0.[0] <- 42
        r1.[0] <- 99
    let rows : int array array = [ r0; r1 ]
    let mutable picked = r0
    for row in rows do
        picked <- row
    picked

let test_arrcomp_ref_elem_neg (n: int) : int array array =
    let r0 : int array = Array.zeroCreate n
    let r1 : int array = Array.zeroCreate n
    if n > 0 then
        r0.[0] <- 31
        r1.[0] <- 99
    let rows : int array array = [ r0; r1 ]
    [ for row in rows -> row ]

let test_for_view_of_views_neg (n: int) : ReadOnlyView<int> =
    let a0 : int array = Array.zeroCreate n
    let a1 : int array = Array.zeroCreate n
    if n > 0 then
        a0.[0] <- 11
        a1.[0] <- 22
    let v0 = View.asReadOnly (View.ofArray a0)
    let v1 = View.asReadOnly (View.ofArray a1)
    let vs : ReadOnlyView<int> array = [ v0; v1 ]
    let viewOfViews = View.asReadOnly (View.ofArray vs)
    let mutable picked = v0
    for v in viewOfViews do
        picked <- v
    picked

let test_ceseq_for_neg (n: int) : int =
    let s = Seq { for i in (let b : int array = Array.zeroCreate 4 in b.[0] <- 1; b.[0]) .. n do yield i * 2 }
    let mutable acc = 0
    for j in 0 .. 2 do
        for x in s do
            acc <- acc + x
    acc

// --- Alex#78: 40 dynamic local buffers in one block (exceeds prior 32-entry cap) ---
let test_block_40_locals (n: int) : int =
    let b00 : int array = Array.zeroCreate n
    let b01 : int array = Array.zeroCreate n
    let b02 : int array = Array.zeroCreate n
    let b03 : int array = Array.zeroCreate n
    let b04 : int array = Array.zeroCreate n
    let b05 : int array = Array.zeroCreate n
    let b06 : int array = Array.zeroCreate n
    let b07 : int array = Array.zeroCreate n
    let b08 : int array = Array.zeroCreate n
    let b09 : int array = Array.zeroCreate n
    let b10 : int array = Array.zeroCreate n
    let b11 : int array = Array.zeroCreate n
    let b12 : int array = Array.zeroCreate n
    let b13 : int array = Array.zeroCreate n
    let b14 : int array = Array.zeroCreate n
    let b15 : int array = Array.zeroCreate n
    let b16 : int array = Array.zeroCreate n
    let b17 : int array = Array.zeroCreate n
    let b18 : int array = Array.zeroCreate n
    let b19 : int array = Array.zeroCreate n
    let b20 : int array = Array.zeroCreate n
    let b21 : int array = Array.zeroCreate n
    let b22 : int array = Array.zeroCreate n
    let b23 : int array = Array.zeroCreate n
    let b24 : int array = Array.zeroCreate n
    let b25 : int array = Array.zeroCreate n
    let b26 : int array = Array.zeroCreate n
    let b27 : int array = Array.zeroCreate n
    let b28 : int array = Array.zeroCreate n
    let b29 : int array = Array.zeroCreate n
    let b30 : int array = Array.zeroCreate n
    let b31 : int array = Array.zeroCreate n
    let b32 : int array = Array.zeroCreate n
    let b33 : int array = Array.zeroCreate n
    let b34 : int array = Array.zeroCreate n
    let b35 : int array = Array.zeroCreate n
    let b36 : int array = Array.zeroCreate n
    let b37 : int array = Array.zeroCreate n
    let b38 : int array = Array.zeroCreate n
    let b39 : int array = Array.zeroCreate n
    b00.[0] <- 1; b10.[0] <- 2; b20.[0] <- 3; b32.[0] <- 4; b39.[0] <- 5
    b00.[0] + b01.[0] + b02.[0] + b03.[0] + b04.[0] + b05.[0] + b06.[0] + b07.[0] + b08.[0] + b09.[0] +
    b10.[0] + b11.[0] + b12.[0] + b13.[0] + b14.[0] + b15.[0] + b16.[0] + b17.[0] + b18.[0] + b19.[0] +
    b20.[0] + b21.[0] + b22.[0] + b23.[0] + b24.[0] + b25.[0] + b26.[0] + b27.[0] + b28.[0] + b29.[0] +
    b30.[0] + b31.[0] + b32.[0] + b33.[0] + b34.[0] + b35.[0] + b36.[0] + b37.[0] + b38.[0] + b39.[0]

// --- Alex#76: Anonymous dynamic & oversized (>8192B) view-wrapped call args (non-zero contents + side-effect order) ---
let test_anon_view_dyn_and_oversized (n: int) : int =
    let mutable orderTrace = 0
    let mkLo () : int =
        orderTrace <- orderTrace * 10 + 1
        2
    let mkHi () : int =
        orderTrace <- orderTrace * 10 + 2
        n - 3
    let s1 = sumRoView (View.asReadOnly (View.slice (mkLo ()) (mkHi ()) (View.ofArray (Array.create n 7))))
    let s2 = sumRoView (View.asReadOnly (View.slice 3 102 (View.ofArray (Array.create 2048 11))))
    // For n=128: s1 = 124 * 7 = 868, s2 = 100 * 11 = 1100, orderTrace = 12 -> 1980
    s1 + s2 + orderTrace

// --- Alex#76 B1: Non-escaping builtin consumers (View.length, View.toArray, ignore) on view-wrapped dynamic buffers ---
let test_anon_view_builtins (n: int) : int =
    let l1 = View.length (View.slice 1 (n - 2) (View.ofArray (Array.create n 5)))
    let copy : int array = View.toArray (View.slice 2 5 (View.ofArray (Array.create n 9)))
    let mutable cSum = 0
    for x in copy do
        cSum <- cSum + x
    ignore (View.asReadOnly (View.ofArray (Array.create n 3)))
    // For n=32: l1 = 30, cSum = 4 * 9 = 36 -> 66
    l1 + cSum

// --- Alex#76 negative: escaping view MUST NOT free backing buffer (reads backing elements, not just length!) ---
let test_anon_view_escape_neg (n: int) : int =
    let v = escapeRoView (View.asReadOnly (View.slice 1 5 (View.ofArray (Array.create n 42))))
    v.[0] + v.[4] + View.length v

// --- Alex#76 depth-boundary negative: 9 nested view projections exceeds depth-8 cap -> fails closed (0 dealloc) ---
let test_anon_view_depth9_neg (n: int) : int =
    sumRoView (
        View.asReadOnly (View.asReadOnly (View.asReadOnly (View.asReadOnly (
        View.asReadOnly (View.asReadOnly (View.asReadOnly (View.asReadOnly (
            View.ofArray (Array.create n 1)))))))))
    )

// --- Alex#76 R3 B2 positive (0-byte LSan!): filtered ForIn, filtered ForRange, and growing BlockYield (>16 elems) ---
let test_filtered_and_yield_arrcomp_pos (n: int) : int =
    let xs : int array = Array.create n 5
    // Filtered ForIn (len = n)
    let l1 = View.length (View.ofArray [ for x in xs do if x > 0 then yield x ])
    // Filtered ForRange (evens in 1..n -> n/2)
    let l2 = View.length (View.ofArray [ for i in 1 .. n do if i % 2 = 0 then yield i ])
    // Growing YieldBlock (compKind=5, >16 elems -> triggers emitCompAppend growth + oldBuf dealloc + emitCompTrimOwned)
    let l3 = View.length (View.ofArray [ if n > 0 then yield 1; for i in 1 .. n do yield i * 2 ])
    // For n=25: l1=25, l2=12, l3=26 -> 63
    l1 + l2 + l3

let test_escape_negs_driver (n: int) : int =
    let a = test_lambda_escape_neg n
    let b = test_for_ref_elem_neg n
    let br = test_arrcomp_ref_elem_neg n
    let c = test_lambda_capture_and_local n
    let nc = test_lambda_nested_capture n
    let d = test_anon_view_escape_neg n
    let d9 = test_anon_view_depth9_neg n
    let vv = test_for_view_of_views_neg n
    let seqSum = test_ceseq_for_neg 5
    a.[0] + b.[0] + br.[1].[0] + c + nc + d + d9 + vv.[0] + seqSum
EOF

cat > "$WORK/DmmPrereq.fidproj" << 'EOF'
[package]
name = "DmmPrereq"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
sources = ["DmmPrereq.clef"]
output = "dmmprereq"
output_kind = "library"
EOF

echo "=== 1. Emit MLIR and verify function presence, exact backing-SSA identity, ordering, and counts ==="
"$CLEF_BIN" compile --no-cache --emit-ir "$WORK/DmmPrereq.fidproj" -o "$WORK/dmm.mlir"

extract_fn() {
    local mlir="$1"
    local fn="$2"
    local out="$3"
    awk -v f="func.func @${fn}(" '
        index($0, f) { in_fn=1; found=1 }
        in_fn { print }
        in_fn && /^  \}$/ { in_fn=0 }
        END { if (!found) exit 2 }
    ' "$mlir" > "$out" || { echo "FAIL: function @${fn} missing from ${mlir}!" >&2; exit 1; }
}

count_pat() {
    local file="$1"
    local pat="$2"
    awk -v p="$pat" 'index($0, p) { c++ } END { print c+0 }' "$file"
}

# Verify exact backing-SSA alloc -> derived view chain -> consumer(%derived) -> dealloc %backingSsa ordering
verify_backing_dealloc_chain() {
    local fn_file="$1"
    local consumer_pat="$2"
    local expected_pairs="$3"
    awk -v cpat="$consumer_pat" -v expn="$expected_pairs" '
        /memref\.alloc\(/ {
            split($1, a, "="); ssa = a[1]; gsub(/^[ \t]+|[ \t]+$/, "", ssa)
            alloc_line[ssa] = NR
            root[ssa] = ssa
            alloc_count++
        }
        /memref\.cast |memref\.subview / {
            split($1, a, "="); dst = a[1]; gsub(/^[ \t]+|[ \t]+$/, "", dst)
            if (index($0, "memref.subview ")) is_subview[dst] = 1
            if (match($0, /(memref\.cast|memref\.subview) (%[A-Za-z0-9_]+)/, m)) {
                src = m[2]
                if (src in root) root[dst] = root[src]
            }
        }
        index($0, cpat) {
            if (match($0, /\((%[A-Za-z0-9_]+)/, m)) {
                arg = m[1]
                if (arg in root) {
                    b = root[arg]
                    consumer_line[b] = NR
                    cc++
                }
            }
        }
        /memref\.dealloc / {
            for (i = 1; i <= NF; i++) {
                if ($i == "memref.dealloc") {
                    ssa = $(i+1)
                    gsub(/,/, "", ssa)
                    if (is_subview[ssa]) { print "FAIL: dealloc targeted subview SSA " ssa > "/dev/stderr"; exit 1 }
                    if (!(ssa in alloc_line)) { print "FAIL: dealloc targeted unknown SSA " ssa > "/dev/stderr"; exit 1 }
                    if (dealloc_seen[ssa]) { print "FAIL: double dealloc of " ssa > "/dev/stderr"; exit 1 }
                    dealloc_seen[ssa] = NR
                    dealloc_count++
                }
            }
        }
        END {
            if (alloc_count != expn || dealloc_count != expn || cc != expn) {
                printf("FAIL: alloc=%d dealloc=%d derived_consumers=%d expected=%d\n", alloc_count, dealloc_count, cc, expn) > "/dev/stderr"
                exit 1
            }
            for (ssa in alloc_line) {
                al = alloc_line[ssa]; cl = consumer_line[ssa]; dl = dealloc_seen[ssa]
                if (!(al > 0 && cl > al && dl > cl)) {
                    printf("FAIL: backing SSA %s ordering invalid (alloc=%d consumer=%d dealloc=%d)\n", ssa, al, cl, dl) > "/dev/stderr"
                    exit 1
                }
            }
        }
    ' "$fn_file"
}

extract_fn "$WORK/dmm.mlir" "clef_test_block_40_locals" "$WORK/fn_b40.mlir"
B40_ALLOC="$(count_pat "$WORK/fn_b40.mlir" "memref.alloc(")"
B40_DEALLOC="$(count_pat "$WORK/fn_b40.mlir" "memref.dealloc ")"
echo "  Alex#78 test_block_40_locals: alloc=$B40_ALLOC dealloc=$B40_DEALLOC"
[[ "$B40_ALLOC" -eq 40 && "$B40_DEALLOC" -eq 40 ]] || { echo "FAIL: Alex#78 expected 40/40" >&2; exit 1; }

extract_fn "$WORK/dmm.mlir" "clef_test_for_scalar_local" "$WORK/fn_for.mlir"
FOR_ALLOC="$(count_pat "$WORK/fn_for.mlir" "memref.alloc(")"
FOR_DEALLOC="$(count_pat "$WORK/fn_for.mlir" "memref.dealloc ")"
echo "  clef#246 test_for_scalar_local: alloc=$FOR_ALLOC dealloc=$FOR_DEALLOC"
[[ "$FOR_ALLOC" -eq 2 && "$FOR_DEALLOC" -eq 2 ]] || { echo "FAIL: clef#246 expected 2/2" >&2; exit 1; }

extract_fn "$WORK/dmm.mlir" "clef_test_for_const_stack" "$WORK/fn_const_for.mlir"
CONST_FOR_ALLOCA="$(count_pat "$WORK/fn_const_for.mlir" "memref.alloca() : memref<8x")"
CONST_FOR_ALLOC="$(count_pat "$WORK/fn_const_for.mlir" "memref.alloc(")"
echo "  clef#246 test_for_const_stack: arr_alloca=$CONST_FOR_ALLOCA alloc=$CONST_FOR_ALLOC"
[[ "$CONST_FOR_ALLOCA" -eq 1 && "$CONST_FOR_ALLOC" -eq 0 ]] || { echo "FAIL: clef#246 stack promotion" >&2; exit 1; }

extract_fn "$WORK/dmm.mlir" "clef_test_for_view_of_views_neg" "$WORK/fn_vov.mlir"
VOV_ARR_ALLOCA="$(count_pat "$WORK/fn_vov.mlir" "memref.alloca() : memref<2x")"
VOV_ALLOC="$(count_pat "$WORK/fn_vov.mlir" "memref.alloc(")"
VOV_DEALLOC="$(count_pat "$WORK/fn_vov.mlir" "memref.dealloc ")"
echo "  clef#246 negative test_for_view_of_views_neg: arr_alloca=$VOV_ARR_ALLOCA alloc=$VOV_ALLOC dealloc=$VOV_DEALLOC"
[[ "$VOV_ARR_ALLOCA" -eq 0 && "$VOV_ALLOC" -ge 3 && "$VOV_DEALLOC" -eq 0 ]] || { echo "FAIL: clef#246 viewOfViews neg" >&2; exit 1; }

extract_fn "$WORK/dmm.mlir" "clef_test_arrcomp_ref_elem_neg" "$WORK/fn_acref.mlir"
ACREF_ALLOCA="$(count_pat "$WORK/fn_acref.mlir" "memref.alloca() : memref<2x")"
ACREF_ALLOC="$(count_pat "$WORK/fn_acref.mlir" "memref.alloc(")"
ACREF_DEALLOC="$(count_pat "$WORK/fn_acref.mlir" "memref.dealloc ")"
echo "  clef#246 negative test_arrcomp_ref_elem_neg: arr_alloca=$ACREF_ALLOCA alloc=$ACREF_ALLOC dealloc=$ACREF_DEALLOC"
[[ "$ACREF_ALLOCA" -eq 0 && "$ACREF_ALLOC" -ge 4 && "$ACREF_DEALLOC" -eq 0 ]] || { echo "FAIL: clef#246 ArrComp ref-elem neg" >&2; exit 1; }

extract_fn "$WORK/dmm.mlir" "clef_test_ceseq_for_neg" "$WORK/fn_ceseq.mlir"
CESEQ_ALLOCA="$(count_pat "$WORK/fn_ceseq.mlir" "memref.alloca() : memref<4x")"
CESEQ_ALLOC="$(count_pat "$WORK/fn_ceseq.mlir" "memref.alloc(")"
CESEQ_DEALLOC="$(count_pat "$WORK/fn_ceseq.mlir" "memref.dealloc ")"
echo "  clef#246 negative test_ceseq_for_neg: arr_alloca=$CESEQ_ALLOCA alloc=$CESEQ_ALLOC dealloc=$CESEQ_DEALLOC"
[[ "$CESEQ_ALLOCA" -eq 0 && "$CESEQ_ALLOC" -eq 2 && "$CESEQ_DEALLOC" -eq 1 ]] || { echo "FAIL: clef#246 CeSeqFor F3 neg (expected 0/2/1)" >&2; exit 1; }

# Alex#76: Exact SSA identity + alloc < subview < call @clef_sumRoView < dealloc %backingSsa
extract_fn "$WORK/dmm.mlir" "clef_test_anon_view_dyn_and_oversized" "$WORK/fn_av.mlir"
verify_backing_dealloc_chain "$WORK/fn_av.mlir" "func.call @clef_sumRoView(" 2
AV_SV="$(count_pat "$WORK/fn_av.mlir" "memref.subview ")"
echo "  Alex#76 test_anon_view_dyn_and_oversized: 2/2 exact backing-SSA alloc<call<dealloc, subviews=$AV_SV"
[[ "$AV_SV" -eq 2 ]] || { echo "FAIL: Alex#76 expected 2 subviews" >&2; exit 1; }

# Verify exact backing-SSA alloc -> no subview deallocs -> exact expected alloc/dealloc counts
verify_no_subview_dealloc() {
    local fn_file="$1"
    local exp_alloc="$2"
    local exp_dealloc="$3"
    awk -v ea="$exp_alloc" -v ed="$exp_dealloc" '
        /memref\.alloc\(/ {
            split($1, a, "="); ssa = a[1]; gsub(/^[ \t]+|[ \t]+$/, "", ssa)
            alloc_line[ssa] = NR
            ac++
        }
        /memref\.subview / {
            split($1, a, "="); dst = a[1]; gsub(/^[ \t]+|[ \t]+$/, "", dst)
            is_subview[dst] = 1
        }
        /memref\.dealloc / {
            for (i = 1; i <= NF; i++) {
                if ($i == "memref.dealloc") {
                    ssa = $(i+1); gsub(/,/, "", ssa)
                    if (is_subview[ssa]) { print "FAIL: memref.dealloc targeted subview SSA " ssa > "/dev/stderr"; exit 1 }
                    if (!(ssa in alloc_line)) { print "FAIL: memref.dealloc targeted non-alloc SSA " ssa > "/dev/stderr"; exit 1 }
                    if (dealloc_seen[ssa]) { print "FAIL: double dealloc of " ssa > "/dev/stderr"; exit 1 }
                    if (NR <= alloc_line[ssa]) { print "FAIL: dealloc before alloc for " ssa > "/dev/stderr"; exit 1 }
                    dealloc_seen[ssa] = NR
                    dc++
                }
            }
        }
        END {
            if (ac != ea || dc != ed) {
                printf("FAIL: alloc=%d (exp %d) dealloc=%d (exp %d)\n", ac, ea, dc, ed) > "/dev/stderr"
                exit 1
            }
        }
    ' "$fn_file"
}

# Alex#76 B1: Builtin consumers (View.length, View.toArray, ignore) — exact backing-SSA identity + 0 subview deallocs!
extract_fn "$WORK/dmm.mlir" "clef_test_anon_view_builtins" "$WORK/fn_avb.mlir"
verify_no_subview_dealloc "$WORK/fn_avb.mlir" 4 4
echo "  Alex#76 builtins test_anon_view_builtins: 4/4 exact base-alloc SSAs freed (0 subview deallocs)"

# Alex#76 R3 B2: Filtered ForIn, filtered ForRange, and growing BlockYield emit base memref.alloc + exact dealloc (0 subviews, 0 leaks!)
extract_fn "$WORK/dmm.mlir" "clef_test_filtered_and_yield_arrcomp_pos" "$WORK/fn_fc.mlir"
FC_ALLOC="$(count_pat "$WORK/fn_fc.mlir" "memref.alloc(")"
FC_DEALLOC="$(count_pat "$WORK/fn_fc.mlir" "memref.dealloc ")"
FC_SV="$(count_pat "$WORK/fn_fc.mlir" "memref.subview ")"
echo "  Alex#76 R3#B2 test_filtered_and_yield_arrcomp_pos: alloc=$FC_ALLOC dealloc=$FC_DEALLOC subviews=$FC_SV"
[[ "$FC_ALLOC" -ge 7 && "$FC_ALLOC" -eq "$FC_DEALLOC" && "$FC_SV" -eq 0 ]] || { echo "FAIL: filtered/yield ArrComp expected balanced base-SSA alloc==dealloc>=7 and 0 subviews" >&2; exit 1; }

extract_fn "$WORK/dmm.mlir" "clef_test_anon_view_escape_neg" "$WORK/fn_av_neg.mlir"
AV_NEG_ALLOC="$(count_pat "$WORK/fn_av_neg.mlir" "memref.alloc(")"
AV_NEG_DEALLOC="$(count_pat "$WORK/fn_av_neg.mlir" "memref.dealloc ")"
echo "  Alex#76 negative test_anon_view_escape_neg: alloc=$AV_NEG_ALLOC dealloc=$AV_NEG_DEALLOC"
[[ "$AV_NEG_ALLOC" -eq 1 && "$AV_NEG_DEALLOC" -eq 0 ]] || { echo "FAIL: Alex#76 escape neg must keep 1 alloc, 0 dealloc" >&2; exit 1; }

extract_fn "$WORK/dmm.mlir" "clef_test_anon_view_depth9_neg" "$WORK/fn_av_d9.mlir"
AV_D9_ALLOC="$(count_pat "$WORK/fn_av_d9.mlir" "memref.alloc(")"
AV_D9_DEALLOC="$(count_pat "$WORK/fn_av_d9.mlir" "memref.dealloc ")"
echo "  Alex#76 depth-9 fail-closed test_anon_view_depth9_neg: alloc=$AV_D9_ALLOC dealloc=$AV_D9_DEALLOC"
[[ "$AV_D9_ALLOC" -eq 1 && "$AV_D9_DEALLOC" -eq 0 ]] || { echo "FAIL: Alex#76 depth-9 must fail closed (1 alloc, 0 dealloc)" >&2; exit 1; }

# clef#244: Individual lambda verification by tracing each caller's referenced @clef___lam_N!
check_caller_lambda() {
    local caller="$1"
    local exp_alloc="$2"
    local exp_dealloc="$3"
    extract_fn "$WORK/dmm.mlir" "$caller" "$WORK/caller_${caller}.mlir"
    local lam_sym
    lam_sym="$(grep -oE 'clef___lam_[0-9]+' "$WORK/caller_${caller}.mlir" | head -n 1)"
    [[ -n "$lam_sym" ]] || { echo "FAIL: no @clef___lam_* referenced by $caller" >&2; exit 1; }
    extract_fn "$WORK/dmm.mlir" "$lam_sym" "$WORK/lam_${caller}.mlir"
    local la ld
    la="$(count_pat "$WORK/lam_${caller}.mlir" "memref.alloc(")"
    ld="$(count_pat "$WORK/lam_${caller}.mlir" "memref.dealloc ")"
    echo "  clef#244 $caller -> @$lam_sym: alloc=$la dealloc=$ld (expected $exp_alloc/$exp_dealloc)"
    [[ "$la" -eq "$exp_alloc" && "$ld" -eq "$exp_dealloc" ]] || { echo "FAIL: lambda @$lam_sym mismatch" >&2; exit 1; }
}
check_caller_lambda "clef_test_lambda_local" 1 1
check_caller_lambda "clef_test_lambda_capture_and_local" 1 1
check_caller_lambda "clef_test_lambda_rec_local" 1 1
check_caller_lambda "clef_test_lambda_escape_neg" 1 0

echo "=== 2. Compile static library + run ASan + LeakSanitizer (0 bytes leaked on all positive paths!) ==="
"$CLEF_BIN" compile --no-cache --static "$WORK/DmmPrereq.fidproj" -o "$WORK/libdmmprereq.a"

cat > "$WORK/driver.c" << 'EOF'
#include <stdio.h>
#include <string.h>

extern long clef_test_lambda_local(long n);
extern long clef_test_lambda_rec_local(long n);
extern long clef_test_for_scalar_local(long n);
extern long clef_test_for_const_stack(void);
extern long clef_test_block_40_locals(long n);
extern long clef_test_anon_view_dyn_and_oversized(long n);
extern long clef_test_anon_view_builtins(long n);
extern long clef_test_filtered_and_yield_arrcomp_pos(long n);
extern long clef_test_escape_negs_driver(long n);

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--neg") == 0) {
        // a[0]=12345, b[0]=99, br[1][0]=99, c=155, nc=167, d=89, d9=32, vv[0]=22, seqSum=90 -> 13098
        long r = clef_test_escape_negs_driver(32);
        if (r != 13098) { fprintf(stderr, "FAIL: neg driver returned %ld (expected 13098)\n", r); return 11; }
        printf("DMM_PREREQ_NEG_ASAN_PASS\n");
        return 0;
    }
    if (clef_test_lambda_local(10) != 55) return 1;
    if (clef_test_lambda_rec_local(5) != 15) return 2;
    // sum(3..12)=75; roV=75; comp=sum(4..13)=85 -> total 235
    if (clef_test_for_scalar_local(10) != 235) return 3;
    if (clef_test_for_const_stack() != 30) return 4;
    if (clef_test_block_40_locals(16) != 15) return 6;
    // 124*7 + 100*11 + 12 = 1980
    long av = clef_test_anon_view_dyn_and_oversized(128);
    if (av != 1980) { fprintf(stderr, "FAIL: anon_view returned %ld (expected 1980)\n", av); return 7; }
    // 30 + 36 = 66
    long avb = clef_test_anon_view_builtins(32);
    if (avb != 66) { fprintf(stderr, "FAIL: anon_view_builtins returned %ld (expected 66)\n", avb); return 8; }
    // For n=25 (>16 triggers yield growth): 25 + 12 + 26 = 63, 0 bytes leaked under LSan!
    long fc = clef_test_filtered_and_yield_arrcomp_pos(25);
    if (fc != 63) { fprintf(stderr, "FAIL: filtered_and_yield_arrcomp_pos returned %ld (expected 63)\n", fc); return 9; }
    printf("DMM_PREREQ_LSAN_ZERO_LEAK_PASS\n");
    return 0;
}
EOF

cc -std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address "$WORK/driver.c" "$WORK/libdmmprereq.a" -o "$WORK/driver"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$WORK/driver"
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$WORK/driver" --neg

if [[ -n "$NEG_CLEF_BIN" && -x "$NEG_CLEF_BIN" ]]; then
    echo "=== 3. Pre-fix negative control ($NEG_CLEF_BIN) MUST miss deallocs across all 4 issues ==="
    "$NEG_CLEF_BIN" compile --no-cache --emit-ir "$WORK/DmmPrereq.fidproj" -o "$WORK/dmm_neg.mlir"
    extract_fn "$WORK/dmm_neg.mlir" "clef_test_block_40_locals" "$WORK/neg_b40.mlir"
    extract_fn "$WORK/dmm_neg.mlir" "clef_test_anon_view_dyn_and_oversized" "$WORK/neg_av.mlir"
    extract_fn "$WORK/dmm_neg.mlir" "clef_test_anon_view_builtins" "$WORK/neg_avb.mlir"
    extract_fn "$WORK/dmm_neg.mlir" "clef_test_for_scalar_local" "$WORK/neg_for.mlir"
    NEG_B40_D="$(count_pat "$WORK/neg_b40.mlir" "memref.dealloc ")"
    NEG_AV_D="$(count_pat "$WORK/neg_av.mlir" "memref.dealloc ")"
    NEG_AVB_D="$(count_pat "$WORK/neg_avb.mlir" "memref.dealloc ")"
    NEG_FOR_D="$(count_pat "$WORK/neg_for.mlir" "memref.dealloc ")"
    NEG_LAM_OK="$(awk '/func\.func @clef___lam_/{in_l=1; a=0; d=0} in_l && /memref\.alloc\(/{a++} in_l && /memref\.dealloc /{d++} in_l && /^  \}$/{if (a>0 && d==a) ok++; in_l=0} END{print ok+0}' "$WORK/dmm_neg.mlir")"
    echo "  Pre-fix baseline: block_40=$NEG_B40_D (<40), anon_view=$NEG_AV_D (<2), builtins=$NEG_AVB_D (<4), for_scalar=$NEG_FOR_D (<2), lam_balanced=$NEG_LAM_OK (<3)"
    if [[ "$NEG_B40_D" -lt 40 && "$NEG_AV_D" -lt 2 && "$NEG_AVB_D" -lt 4 && "$NEG_FOR_D" -lt 2 && "$NEG_LAM_OK" -lt 3 ]]; then
        echo "  [PASS] Pre-fix baseline confirmed missing deallocations across all 4 issues (#244, #246, #76, #78)"
    else
        echo "  [FAIL] Pre-fix baseline unexpectedly already had full deallocations!" >&2
        exit 1
    fi
fi

echo "=== 4. FPHGIDX4 binary RegionLifetime post-promotion sync verification (clef phg) ==="
cat > "$WORK/PhgSyncProbe.clef" << 'EOF'
module PhgSyncProbe
let run (x: int) : int =
    let f = fun (k: int) ->
        let a : int array = [ k; k + 1 ]
        let b : int array = Array.zeroCreate 8
        let c : int array = Array.zeroCreate k
        b.[0] <- a.[0]
        if k > 0 then c.[0] <- b.[0]
        b.[0]
    f x
EOF

cat > "$WORK/check_fphg.c" << 'EOF'
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t r32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static size_t align8(size_t v) { return (v + 7u) & ~7u; }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 3; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) return 4;
    fclose(fp);
    if (sz < 96 || memcmp(buf, "FPHGIDX4", 8) != 0) { fprintf(stderr, "bad magic\n"); return 5; }
    uint32_t n = r32(buf + 24);
    uint32_t ec = r32(buf + 32);
    uint32_t sb = r32(buf + 44);
    uint32_t obc = r32(buf + 84);
    size_t wc = (n + 63u) / 64u;
    size_t off = 96;
    off += align8(n);              // 1. NodeKind
    off += align8((size_t)n * 4);  // 2. Parent
    off += align8((size_t)n * 4);  // 3. ScopeOwner
    off += align8((size_t)n * 4);  // 4. RefTarget
    off += align8((size_t)n * 4);  // 5. NodeType
    size_t esc_off = off;
    off += align8(n);              // 6. EscapeClass
    off += align8(n);              // 7. DemandClass
    size_t plc_off = off;
    off += align8(n);              // 8. Placement
    off += align8((size_t)n * 4);  // 9. SsaVersion
    off += align8(wc * 8);         // 10. Reachable
    off += align8(wc * 8);         // 11. RangeValid
    off += align8((size_t)n * 2);  // 12. IntrinsicTag
    off += align8((size_t)n * 4);  // 13. StringPoolId
    off += align8((size_t)n * 4);  // 14. NumericMeet
    off += (size_t)ec * 16;        // 15. Edges
    off += align8(sb);             // 21. StringPoolBytes
    size_t obs_off = off;          // 32. Obligations (32 bytes each)
    int rl_total = 0, rl_stack_local = 0, rl_heap_local = 0, rl_stale = 0, rl_violated = 0;
    for (uint32_t i = 0; i < obc; i++) {
        const uint8_t *o = buf + obs_off + (size_t)i * 32;
        uint32_t site = r32(o + 20);
        uint32_t ks = r32(o + 24);
        uint32_t kind = ks & 255u;
        uint32_t status = (ks >> 8) & 255u;
        uint32_t aux = r32(o + 28);
        if (kind == 5) { // ObligationKind.RegionLifetime = 5
            rl_total++;
            uint8_t esc = (site < n) ? buf[esc_off + site] : 255;
            uint8_t plc = (site < n) ? buf[plc_off + site] : 255;
            printf("  RL site=%u status=%u aux=%u node_plc=%u node_esc=%u\n", site, status, aux, plc, esc);
            if (status == 3) rl_violated++;
            if (aux != plc) rl_stale++;
            if (aux == 0 && plc == 0 && esc == 0) rl_stack_local++;
            if (aux == 2 && plc == 2 && esc == 0) rl_heap_local++;
        }
    }
    printf("FPHG_SUMMARY total=%d stack_local=%d heap_local=%d stale=%d violated=%d\n",
           rl_total, rl_stack_local, rl_heap_local, rl_stale, rl_violated);
    free(buf);
    if (argc >= 3 && strcmp(argv[2], "--expect-synced") == 0) {
        if (rl_total < 3 || rl_stack_local < 2 || rl_heap_local < 1 || rl_stale != 0 || rl_violated != 0) return 10;
    }
    return 0;
}
EOF
cc -std=c11 -Wall -Wextra -Werror -O2 "$WORK/check_fphg.c" -o "$WORK/check_fphg"
"$CLEF_BIN" phg --v4 "$WORK/PhgSyncProbe.clef" -o "$WORK/probe_new.fphg"
"$WORK/check_fphg" "$WORK/probe_new.fphg" --expect-synced
if [[ -n "$NEG_CLEF_BIN" && -x "$NEG_CLEF_BIN" ]]; then
    "$NEG_CLEF_BIN" phg --v4 "$WORK/PhgSyncProbe.clef" -o "$WORK/probe_old.fphg"
    echo "  Pre-fix baseline FPHG:"
    if "$WORK/check_fphg" "$WORK/probe_old.fphg" --expect-synced; then
        echo "  [FAIL] Pre-fix baseline unexpectedly satisfied synced RegionLifetime contract!" >&2
        exit 1
    else
        echo "  [PASS] Pre-fix baseline confirmed missing/unsynced RegionLifetime rows"
    fi
fi

echo "=== 5. ProofKernel fault-injection control directly extracted from live PhgBuilder.clef (clef#246) ==="
PHG_SRC="${SCRIPT_DIR}/../../clef/src/Clef.Compiler.Service/Baker/PhgBuilder.clef"
LIVE_HEADER="$(awk '/^let phgForDomainSafeProj /{in_fn=1} in_fn && /^    if isContigIn/{exit} in_fn{print}' "$PHG_SRC")"
LIVE_BODY="$(awk '/^let phgForDomainSafeProj /{in_fn=1} in_fn && /^    if isContigIn/{in_b=1} in_b{if (/^$/ || /^\/\/\//) exit; print}' "$PHG_SRC")"
[[ -n "$LIVE_HEADER" && -n "$LIVE_BODY" ]] || { echo "FAIL: could not extract phgForDomainSafeProj from $PHG_SRC" >&2; exit 1; }
run_pk_probe() {
    local body="$1"
    local expect_ok="$2"
    local label="$3"
    {
        echo "module PkProbe"
        printf '%s\n' "$LIVE_HEADER"
        printf '%s\n' "$body"
    } > "$WORK/PkProbe.clef"
    cat > "$WORK/PkProbe.fidproj" << 'EOF'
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
    if "$CLEF_BIN" compile "$WORK/PkProbe.fidproj" --check-only --analysis --no-cache > "$WORK/pk_${label}.out" 2>&1; then
        if [[ "$expect_ok" -eq 1 ]]; then
            echo "  [PASS] ProofKernel accepted live contract ($label)"
        else
            echo "  [FAIL] ProofKernel unexpectedly accepted mutated guard ($label)!" >&2
            cat "$WORK/pk_${label}.out" >&2
            exit 1
        fi
    else
        if [[ "$expect_ok" -eq 0 ]]; then
            grep -q 'CCS8483' "$WORK/pk_${label}.out" || { echo "  [FAIL] Mutant ($label) failed without CCS8483!" >&2; cat "$WORK/pk_${label}.out" >&2; exit 1; }
            echo "  [PASS] ProofKernel refuted mutated guard ($label): $(grep -m1 'CCS8483' "$WORK/pk_${label}.out")"
        else
            echo "  [FAIL] ProofKernel rejected live guard ($label)!" >&2
            cat "$WORK/pk_${label}.out" >&2
            exit 1
        fi
    fi
}
run_pk_probe "$LIVE_BODY" 1 "live_source_valid"
run_pk_probe "    if isContigIn = 1 then (if isCeSeq = 0 then 9 else 0) else 0" 0 "mutant_drop_elemIsScalar"
run_pk_probe "    if isContigIn = 1 then (if elemIsScalar = 1 then 9 else 0) else 0" 0 "mutant_drop_not_isCeSeq"
run_pk_probe "    0" 0 "mutant_const_zero"
run_pk_probe "    9" 0 "mutant_const_nine"

echo "=== 6. MCU --target mcu CCS8030 heap-gate negative controls (filtered ForIn, filtered ForRange, BlockYield) ==="
run_mcu_neg() {
    local label="$1"
    local expr="$2"
    cat > "$WORK/McuNeg_${label}.clef" << EOF
module McuNeg
let probe (xs: ReadOnlyView<int>) (n: int) : int =
    View.length (View.ofArray ($expr))
[<EntryPoint>]
let main () : int =
    let seed = [ 1; 2; 3 ]
    probe (View.asReadOnly (View.ofArray seed)) 4
EOF
    cat > "$WORK/McuNeg_${label}.fidproj" << EOF
[package]
name = "McuNeg"
version = "0.1.0"
[compilation]
target = "mcu"
[build]
sources = ["McuNeg_${label}.clef"]
output = "mcuneg_${label}"
EOF
    if "$CLEF_BIN" compile --target mcu --no-cache "$WORK/McuNeg_${label}.fidproj" -o "$WORK/mcuneg_${label}.o" > "$WORK/mcu_${label}.out" 2>&1; then
        echo "  [FAIL] MCU gate unexpectedly admitted heap comprehension ($label)!" >&2
        cat "$WORK/mcu_${label}.out" >&2
        exit 1
    else
        grep -q 'CCS8030' "$WORK/mcu_${label}.out" || { echo "  [FAIL] MCU rejection ($label) did not emit CCS8030!" >&2; cat "$WORK/mcu_${label}.out" >&2; exit 1; }
        echo "  [PASS] MCU gate refused $label with CCS8030: $(grep -m1 'CCS8030' "$WORK/mcu_${label}.out")"
    fi
}
run_mcu_neg "filtered_forin" "[ for x in xs do if x > 0 then yield x ]"
run_mcu_neg "filtered_forrange" "[ for i in 1 .. n do if i % 2 = 0 then yield i ]"
run_mcu_neg "yield_block" "[ if n > 0 then yield 1; for i in 1 .. n do yield i * 2 ]"

echo "=== Tranche 1C-1 (clef#244, clef#246, Alex#76, Alex#78): PASS ==="
