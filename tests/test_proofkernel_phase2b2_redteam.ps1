# Phase 2B-2 (M4) Adversarial Red-Team Suite (26 cases)
# Probes soundness, aliasing, cache poisoning, signature collisions, Sin #9 symmetry,
# mutual recursion cycles, opaque T4 closures, nested loop mismatches, and Renyi/DP boundaries.
param([string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'))
$ErrorActionPreference = 'Stop'

if (-not (Test-Path $clefExe)) { throw "clef.exe not found at $clefExe" }

$tmpDir = Join-Path $env:TEMP ("clef_p2b2_rt_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$pass = 0
$fail = 0
$failures = @()

function Test-Pass([string]$name, [string]$src, [string]$expectedStdout = "") {
    $path = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($path, $src)
    $out = & $clefExe compile $path --check-only --analysis 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        $script:fail++
        $script:failures += "$name :: check-only failed (rc=$LASTEXITCODE): $out"
        Write-Host "[FAIL] $name (check-only)" -ForegroundColor Red
        return
    }
    if ($expectedStdout -ne "") {
        $exe = Join-Path $tmpDir "$name.exe"
        $cout = & $clefExe compile $path -o $exe 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) {
            $script:fail++
            $script:failures += "$name :: compile failed: $cout"
            Write-Host "[FAIL] $name (compile)" -ForegroundColor Red
            return
        }
        $runOut = (& $exe 2>&1 | Out-String).Trim()
        if ($runOut -ne $expectedStdout) {
            $script:fail++
            $script:failures += "$name :: expected stdout '$expectedStdout', got '$runOut'"
            Write-Host "[FAIL] $name (stdout)" -ForegroundColor Red
            return
        }
    }
    $script:pass++
    Write-Host "[PASS] $name" -ForegroundColor Green
}

function Test-Reject([string]$name, [string]$src, [string]$diagRegex) {
    $path = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($path, $src)
    $out = & $clefExe compile $path --check-only --diag-format json 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -or $out -notmatch $diagRegex) {
        $script:fail++
        $script:failures += "$name :: expected rc!=0 & /$diagRegex/, got rc=${LASTEXITCODE}: $out"
        Write-Host "[FAIL] $name" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $name" -ForegroundColor Green
}

try {
    # 1. Two distinct refined `int -> int` HOF params in same function (zero SYM_RFN collision!)
    Test-Pass "RT2B2_01_two_distinct_refined_hofs_same_base_sig" @'
module Rt2b201

let combineTwo
    (f: (x: int -> require (x > 0) -> ensure (fun r -> r > 0) -> int))
    (g: (y: int -> require (y < 0) -> ensure (fun r -> r < 0) -> int))
    (a: int) (b: int) : int =
    require (a > 0 && b < 0)
    let p = f a
    let q = g b
    prove (p > 0 && q < 0)
    p - q

let posFn (x: int) : int =
    require (x > 0)
    ensure fun r -> r > 0
    if x < 1000 then x + 1 else 1

let negFn (y: int) : int =
    require (y < 0)
    ensure fun r -> r < 0
    if y > -1000 then y - 1 else -1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (combineTwo posFn negFn 5 (-3)))
    0
'@ "10"

    # 2. Swapping incompatible refined HOFs with identical base signature MUST fail!
    Test-Reject "RT2B2_02_neg_two_distinct_refined_hofs_swap_violation" @'
module Rt2b202

let combineTwo
    (f: (x: int -> require (x > 0) -> ensure (fun r -> r > 0) -> int))
    (g: (y: int -> require (y < 0) -> ensure (fun r -> r < 0) -> int))
    (a: int) (b: int) : int =
    require (a > 0 && b < 0)
    f a + g b

let posFn (x: int) : int =
    require (x > 0)
    ensure fun r -> r > 0
    x

let negFn (y: int) : int =
    require (y < 0)
    ensure fun r -> r < 0
    y

let bad () : int =
    combineTwo negFn posFn 5 (-3)
'@ "CCS8482|CCS8483"

    # 3. Pure lambda inline discharge against refined HOF contract
    Test-Pass "RT2B2_03_refined_hof_lambda_inline_accept" @'
module Rt2b203

let applyBounded (f: (x: int -> require (x >= 0 && x <= 1000) -> ensure (fun r -> r >= 1) -> int)) (v: int) : int =
    require (v >= 0 && v <= 1000)
    ensure fun r -> r >= 1
    f v

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (applyBounded (fun x -> x + 1) 41))
    0
'@ "42"

    # 4. Lambda violating refined ensure MUST reject
    Test-Reject "RT2B2_04_neg_refined_hof_lambda_violates_ensure" @'
module Rt2b204

let applyPos (f: (x: int -> require (x > 0) -> ensure (fun r -> r > 0) -> int)) (v: int) : int =
    require (v > 0)
    f v

let bad () : int =
    applyPos (fun x -> x - 1) 5
'@ "CCS8482|CCS8483"

    # 5. Opaque unrefined HOF param passed to refined HOF slot MUST fail closed
    Test-Reject "RT2B2_05_neg_refined_hof_opaque_unrefined_param_reject" @'
module Rt2b205

let applyPos (f: (x: int -> require (x > 0) -> ensure (fun r -> r > 0) -> int)) (v: int) : int =
    require (v > 0)
    f v

let badForward (g: int -> int) (v: int) : int =
    require (v > 0)
    applyPos g v
'@ "CCS8483"

    # 6. Compatible forwarded refined HOF param MUST accept
    Test-Pass "RT2B2_06_refined_hof_forwarded_compatible_accept" @'
module Rt2b206

let applyPos (f: (x: int -> require (x > 0) -> ensure (fun r -> r > 0) -> int)) (v: int) : int =
    require (v > 0)
    ensure fun r -> r > 0
    f v

let goodForward (g: (z: int -> require (z >= 0) -> ensure (fun r -> r >= 2) -> int)) (v: int) : int =
    require (v > 0)
    ensure fun r -> r > 0
    applyPos g v
'@

    # 7. Incompatible forwarded refined HOF param (weaker ensure) MUST reject
    Test-Reject "RT2B2_07_neg_refined_hof_forwarded_incompatible_reject" @'
module Rt2b207

let applyPos (f: (x: int -> require (x > 0) -> ensure (fun r -> r > 0) -> int)) (v: int) : int =
    require (v > 0)
    f v

let badForward (g: (z: int -> require (z > 0) -> ensure (fun r -> r >= 0) -> int)) (v: int) : int =
    require (v > 0)
    applyPos g v
'@ "CCS8483"

    # 8. Array.init affine body quantifier propagation + runtime check
    Test-Pass "RT2B2_08_array_init_affine_bounds_and_runtime" @'
module Rt2b208

let makeOdds (n: int) : int =
    require (n >= 3 && n <= 16)
    let xs = Array.init n (fun i -> i * 2 + 1)
    prove (xs.Length = n)
    prove (for k in 0 .. n - 1 -> xs.[k] >= 1)
    xs.[2]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (makeOdds 5))
    0
'@ "5"

    # 9. Array.init false postcondition MUST reject
    Test-Reject "RT2B2_09_neg_array_init_negative_elem_false_post" @'
module Rt2b209

let badInit (n: int) : int =
    require (n > 0 && n <= 16)
    let xs = Array.init n (fun i -> i - 5)
    prove (for k in 0 .. n - 1 -> xs.[k] >= 0)
    xs.[0]
'@ "CCS8482|CCS8483"

    # 10. Chained Array.filter -> Array.filter -> Array.map preserves BOTH predicates + runtime check
    Test-Pass "RT2B2_10_array_filter_map_chained_preserve_and_runtime" @'
module Rt2b210

let filterChain (xs: int array) : int =
    let pos = Array.filter (fun x -> x > 0) xs
    let mid = Array.filter (fun x -> x < 100) pos
    prove (for x in mid -> x > 0 && x < 100)
    let bumped = Array.map (fun x -> x + 1) mid
    prove (for y in bumped -> y >= 2 && y <= 100)
    if bumped.Length > 0 then bumped.[0] else -1

[<EntryPoint>]
let main (_: string array) : int =
    let xs : int array = [| -5; 0; 200; 9; 50 |]
    Console.writeln (Format.int (filterChain xs))
    0
'@ "10"

    # 11. List.filter + List.map on empty Nil AND multi-element Cons (order-preserving!)
    Test-Pass "RT2B2_11_list_empty_nil_and_order_preserving_map_runtime" @'
module Rt2b211

type IntList =
    | Nil
    | Cons of int * IntList

let sumWeighted (xs: IntList) : int =
    let pos = List.filter (fun x -> x > 0) xs
    let mapped = List.map (fun x -> x * 10) pos
    match mapped with
    | Nil -> 0
    | Cons (a, rest) ->
        match rest with
        | Nil -> a
        | Cons (b, _) -> a * 100 + b

[<EntryPoint>]
let main (_: string array) : int =
    let rEmpty = sumWeighted Nil
    let rNonEmpty = sumWeighted (Cons (-1, Cons (3, Cons (0, Cons (7, Nil)))))
    Console.writeln (Format.int (rEmpty + rNonEmpty))
    0
'@ "3070"

    # 12. List.map with unguarded division on unfiltered list MUST reject
    Test-Reject "RT2B2_12_neg_list_map_unfiltered_div_reject" @'
module Rt2b212

type IntList =
    | Nil
    | Cons of int * IntList

let badListMap (xs: IntList) : IntList =
    List.map (fun x -> 100 / x) xs
'@ "CCS8481|CCS8483|CCS8350"

    # 13. TheoremStore MUST NOT false-hit cache when identical predicate AST is checked under opposite premises!
    Test-Reject "RT2B2_13_neg_theorem_cache_no_false_hit_across_premises" @'
module Rt2b213

let goodFn (x: int) : int =
    require (x > 0)
    prove (x > 0)
    x

let badFn (x: int) : int =
    require (x < 0)
    prove (x > 0)
    x
'@ "CCS8482"

    # 14. TheoremStore MUST NOT false-hit cache when identical predicate AST uses different local `let` defs!
    Test-Reject "RT2B2_14_neg_theorem_cache_no_false_hit_on_changed_def" @'
module Rt2b214

let goodDef () : int =
    let y = 5
    prove (y > 0)
    y

let badDef () : int =
    let y = -5
    prove (y > 0)
    y
'@ "CCS8482"

    # 15. Nested record updates + field overwrite read-over-write
    Test-Pass "RT2B2_15_egraph_nested_record_update_and_overwrite" @'
module Rt2b215

type Triple = { a: int; b: int; c: int }

let nestedRecUpd (r: Triple) : int =
    let u1 = { r with a = 10 }
    let u2 = { u1 with b = 20 }
    let u3 = { u2 with a = 30 }
    prove (u3.a = 30 && u3.b = 20 && u3.c = r.c)
    u3.a
'@

    # 16. Overwritten record field MUST NOT retain stale value
    Test-Reject "RT2B2_16_neg_egraph_overwritten_record_field_reject" @'
module Rt2b216

type Triple = { a: int; b: int; c: int }

let staleRecUpd (r: Triple) : int =
    let u1 = { r with a = 10 }
    let u2 = { u1 with a = 30 }
    prove (u2.a = 10)
    u2.a
'@ "CCS8482|CCS8483"

    # 17. Select-over-store WITHOUT `i <> k` MUST reject (no unsound index-aliasing assumption!)
    Test-Reject "RT2B2_17_neg_egraph_select_store_without_distinct_idx_reject" @'
module Rt2b217

let aliasedIdx (a: int array) (i: int) (k: int) (v: int) : int =
    require (a.Length >= 4 && 0 <= i && i < 4 && 0 <= k && k < 4)
    let beforeK = a.[k]
    a.[i] <- v
    prove (a.[k] = beforeK)
    a.[k]
'@ "CCS8483"

    # 18. Two non-fresh array parameters MAY alias -> writing `a.[0]` MUST invalidate `b.[0]`!
    Test-Reject "RT2B2_18_neg_egraph_aliased_array_write_reject" @'
module Rt2b218

let aliasedArrs (a: int array) (b: int array) : int =
    require (a.Length >= 4 && b.Length >= 4)
    let oldB = b.[0]
    a.[0] <- 99
    prove (b.[0] = oldB)
    b.[0]
'@ "CCS8483"

    # 19. E-graph AC MUST NEVER commute non-commutative subtraction!
    Test-Reject "RT2B2_19_neg_egraph_ac_non_commutative_minus_reject" @'
module Rt2b219

let f (x: int) = x ^^^ 19
let badSubComm (a: int) (b: int) : int =
    prove (f (a - b) = f (b - a))
    0
'@ "CCS8483"

    # 20. E-graph AC matching on `*` and `|||`
    Test-Pass "RT2B2_20_egraph_ac_mul_and_bor_symmetry" @'
module Rt2b220

let f (x: int) = x ^^^ 19
let acMulBor (a: int) (b: int) (c: int) : int =
    prove (f ((a * b) * c) = f (c * (b * a)))
    prove (f ((a ||| b) ||| c) = f (c ||| (a ||| b)))
    0
'@

    # 21. 3-way mutual `prove rec ... and ... and ...`
    Test-Pass "RT2B2_21_mutual_prove_rec_3way_accept" @'
module Rt2b221

prove rec stepA (n: int) =
    require (n >= 0)
    decreases n
    if n = 0 then prove (0 = 0) else stepB (n - 1)
and stepB (n: int) =
    require (n >= 0)
    decreases n
    if n = 0 then prove (0 = 0) else stepC (n - 1)
and stepC (n: int) =
    require (n >= 0)
    decreases n
    if n = 0 then prove (0 = 0) else stepA (n - 1)
'@

    # 22. Mutual `prove rec` with increasing step in one direction MUST reject (`CCS8487`)!
    Test-Reject "RT2B2_22_neg_mutual_prove_rec_increasing_cycle_reject" @'
module Rt2b222

prove rec upA (n: int) =
    require (n >= 0)
    decreases n
    downB (n + 1)
and downB (n: int) =
    require (n >= 0)
    decreases n
    if n > 0 then upA (n - 1) else prove (0 = 0)
'@ "CCS8487"

    # 23. T4 opaque unresolvable HOF param receiving secret MUST fail closed (`CCS8488`)!
    Test-Reject "RT2B2_23_neg_trace_opaque_hof_with_secret_fail_closed" @'
module Rt2b223

let applyOpaque (f: int -> int) (s: int) : int = f s

prove bad_opaque_ct (f: int -> int) (s1: int) (s2: int) =
    let _ = Trace.ensureSameBranches (Trace.of (applyOpaque f s1), Trace.of (applyOpaque f s2))
    ()
'@ "CCS8488|CCS8483"

    # 24. T4 closure capturing secret from outer scope and branching MUST reject (`CCS8482`)!
    Test-Reject "RT2B2_24_neg_trace_closure_captures_secret_branch_reject" @'
module Rt2b224

let applyUnit (f: int -> int) (x: int) : int = f x

let leakyCapture (secret: int) : int =
    let bad = fun _ -> if secret > 0 then 1 else 0
    applyUnit bad 0

prove bad_cap_ct (s1: int) (s2: int) =
    let _ = Trace.ensureSameBranches (Trace.of (leakyCapture s1), Trace.of (leakyCapture s2))
    ()
'@ "CCS8482"

    # 25. T4 nested `Trace.alignLoops` with mismatched inner bound `cols1 <> cols2` MUST reject!
    Test-Reject "RT2B2_25_neg_trace_nested_align_mismatched_cols_reject" @'
module Rt2b225

let sumMatrixA (mat: int array) (rows: int) (cols: int) : int =
    require (rows >= 0 && cols >= 0 && rows * cols <= mat.Length)
    let mutable acc = 0
    let mutable r = 0
    while r < rows do
        let mutable c = 0
        while c < cols do
            acc <- acc + mat.[r * cols + c]
            c <- c + 1
        r <- r + 1
    acc

let sumMatrixB (mat: int array) (rows: int) (cols: int) : int =
    require (rows >= 0 && cols >= 0 && rows * cols <= mat.Length)
    let mutable total = 0
    let mutable i = 0
    while i < rows do
        let mutable j = 0
        while j < cols do
            total <- total + mat.[i * cols + j]
            j <- j + 1
        i <- i + 1
    total

prove bad_nested_cols (mat: int array) (rows: int) (cols1: int) (cols2: int) =
    require (rows >= 0 && cols1 >= 0 && cols2 >= 0 && rows * cols1 <= mat.Length && rows * cols2 <= mat.Length)
    let t1 = Trace.of (sumMatrixA mat rows cols1)
    let t2 = Trace.of (sumMatrixB mat rows cols2)
    (t1, t2) |> Trace.alignLoops (1, 1) (fun a b -> a = b) |> Trace.ensureSameResult
'@ "CCS8482|CCS8488"

    # 26. T4 Renyi DP with invalid `alpha = 1` or `sigma = 0` MUST reject (`CCS8482`)!
    Test-Reject "RT2B2_26_neg_dist_renyi_alpha1_and_zero_sigma_reject" @'
module Rt2b226

let gaussMech (x: int) (sigma: int) : int =
    Distribution.gaussian x sigma

prove bad_renyi_alpha1 (x: int) (y: int) =
    require (x - y <= 1 && y - x <= 1)
    Distribution.ensureRenyiDivergenceAtMost 1 5 (Distribution.of (gaussMech x 2), Distribution.of (gaussMech y 2))
'@ "CCS8482"

    # 27. Round 2: `if` branch array store MUST NOT leak `FE_ARR_EG` version into `else` branch!
    Test-Reject "RT2B2_27_neg_if_branch_array_eg_version_leak_reject" @'
module Rt2b227

let badBranchArrEg (flag: bool) : int =
    let a : int array = Array.zeroCreate 4
    if flag then
        a.[0] <- 99
        a.[0]
    else
        prove (a.[0] = 99)
        a.[0]
'@ "CCS848[23]"

    # 28. Round 2: Shadowed record copy-update MUST drop stale field facts (`CCS8482`/`CCS8483`)!
    Test-Reject "RT2B2_28_neg_shadowed_record_copy_update_stale_eg_reject" @'
module Rt2b228

type Pair = { a: int; b: int }

let badShadow (r1: Pair) (r2: Pair) : int =
    let u = { r1 with a = 10 }
    let u = { r2 with a = 20 }
    prove (u.a = 10)
    u.a
'@ "CCS848[23]"

    # 29. Round 2: Immutable record copy-update preserves e-graph equality + mutable field write still invalidates!
    Test-Reject "RT2B2_29_neg_copy_update_then_mut_record_write_invalidates" @'
module Rt2b229

type Pair = { a: int; b: int }
type MutBox = { mutable m: int }

let badMutAfterCopy (r1: Pair) (r2: Pair) (b: MutBox) (v: int) : int =
    require (r1 = r2 && b.m = 5)
    let u1 = { r1 with a = v }
    prove (u1.a = v && u1.b = r2.b)
    b.m <- 99
    prove (b.m = 5)
    u1.a
'@ "CCS848[23]"

    # 30. Round 2: T4 Renyi DP with `sigma = 0` (`alpha = 2`) MUST reject (`CCS8482`)!
    Test-Reject "RT2B2_30_neg_dist_renyi_zero_sigma_reject" @'
module Rt2b230

let gaussZero (x: int) : int =
    Distribution.gaussian x 0

prove bad_renyi_sigma0 (x: int) (y: int) =
    require (x - y <= 1 && y - x <= 1)
    Distribution.ensureRenyiDivergenceAtMost 2 10 (Distribution.of (gaussZero x), Distribution.of (gaussZero y))
'@ "CCS8482"

    function Test-BitDomain([string]$name, [string]$body, [string]$reason, [string]$caller = '') {
        $path = Join-Path $tmpDir "$name.clef"
        $ir = Join-Path $tmpDir "$name.mlir"
        $src = "module BitDomain`nlet f (x: int) : int =`n    " + $body.Replace(';', "`n    ") + "`n" + $caller
        [System.IO.File]::WriteAllText($path, $src)
        $log = & $ClefExe compile $path --emit-ir --analysis --no-cache -o $ir 2>&1 | Out-String
        $accepted = $LASTEXITCODE -eq 0 -and (Test-Path $ir)
        $rejected = $LASTEXITCODE -ne 0 -and !(Test-Path $ir) -and $log.Contains("error[$($reason.Replace('/', '] ['))]")
        if (($reason -and $rejected) -or (!$reason -and $accepted)) {
            $script:pass++
            Write-Host "[PASS] $name"
        } else {
            $script:fail++
            $script:failures += "$name expected '$reason' $log"
        }
    }
    $ctz = 'CCS8483/CtzArgumentUnsettled'
    $pop = 'CCS8483/PopcountArgumentUnsettled'
    Test-BitDomain ctzZero 'Bits.ctz 0' $ctz
    Test-BitDomain popNegative 'Bits.popcount (-1)' $pop
    Test-BitDomain ctzOpen 'Bits.ctz x' $ctz
    Test-BitDomain popOpen 'Bits.popcount x' $pop
    Test-BitDomain ctzGuard 'if x <> 0 then Bits.ctz x else 0' ''
    Test-BitDomain popGuard 'if x >= 0 then Bits.popcount x else 0' ''
    Test-BitDomain ctzStale 'let mutable v = 8;v <- 0;Bits.ctz v' $ctz
    Test-BitDomain popStale 'let mutable v = 8;v <- -1;Bits.popcount v' $pop
    Test-BitDomain ctzPredicate 'prove (Bits.ctz x >= 0);x' 'CCS8481/ContractUndefinedOperation'
    Test-BitDomain ctzRequired 'require (x <> 0);prove (Bits.ctz x >= 0);x' ''
    Test-BitDomain ctzHigh 'require (x <> 0);prove (Bits.ctz x <= 63);x' ''
    Test-BitDomain popHigh 'require (x >= 0);prove (Bits.popcount x <= 63);x' ''
    Test-BitDomain popZero 'Bits.popcount 0' ''
    Test-BitDomain selectEager 'Bits.select true x (Bits.ctz 0)' $ctz
    Test-BitDomain selectCondition 'Bits.select 1 x 0' 'CCS0001/TypeMismatch'
    Test-BitDomain selectArm 'Bits.select true false 4' 'CCS0001/TypeMismatch'
    Test-BitDomain selectArity 'Bits.select true x' 'CCS0001/ArityMismatch'
    Test-BitDomain ctzArity 'Bits.ctz x x' 'CCS0001/ArityMismatch'
    $entry = "[<EntryPoint>]`nlet main (_args: string array) : int = f 24"
    Test-BitDomain closed 'Bits.ctz x + Bits.popcount x' '' $entry
    Test-BitDomain mixedCtz 'Bits.ctz x' $ctz "$entry + f 0"
    Test-BitDomain mixedPop 'Bits.popcount x' $pop "$entry + f (-1)"

    Write-Host "`nPhase 2B-2 Red-Team Summary: $pass/$($pass + $fail) passed, $fail failed." -ForegroundColor $(if ($fail -eq 0) { 'Green' } else { 'Red' })
    if ($fail -gt 0) {
        $failures | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
        exit 1
    }
} finally {
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue }
}
