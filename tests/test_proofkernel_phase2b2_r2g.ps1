# Phase 2B-2 (M4) Red-to-Green Acceptance Test Suite
# Covers:
#   Group 1: Higher-Order Refined Function Types (P2B2_01 .. P2B2_05)
#   Group 2: Collection Quantifier Propagation — Array.init/filter/map, List.filter/map (P2B2_06 .. P2B2_10)
#   Group 3: PhgTheoremStore Caching, E-Graph Record/Select-Store/AC, Mutual `prove rec ... and ...` (P2B2_11 .. P2B2_19)
#   Group 4: Broader T4 Trace.* (closures, nested alignLoops) & Distribution.* (n-way compose, vector, Gaussian/Renyi) (P2B2_20 .. P2B2_26)
param([string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'))
$ErrorActionPreference = 'Stop'

if (-not (Test-Path $clefExe)) { throw "clef.exe not found at $clefExe" }

$tmpDir = Join-Path $env:TEMP ("clef_p2b2_r2g_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$pass = 0
$fail = 0
$failures = @()

function Test-Pass([string]$name, [string]$src, [string]$expectedStdout = "", [string]$mlirRegex = "") {
    $path = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($path, $src)
    $out = & $clefExe compile $path --check-only --analysis 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        $script:fail++
        $script:failures += "$name :: check-only failed (rc=$LASTEXITCODE): $out"
        Write-Host "[FAIL] $name (check-only)" -ForegroundColor Red
        return
    }
    if ($mlirRegex -ne "") {
        $mlirPath = Join-Path $tmpDir "$name.mlir"
        $mout = & $clefExe compile $path --emit-ir -o $mlirPath 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $mlirPath)) {
            $script:fail++
            $script:failures += "$name :: emit-ir failed: $mout"
            Write-Host "[FAIL] $name (emit-ir)" -ForegroundColor Red
            return
        }
        $mlirText = [System.IO.File]::ReadAllText($mlirPath)
        if ($mlirText -notmatch $mlirRegex) {
            $script:fail++
            $script:failures += "$name :: MLIR missing /$mlirRegex/"
            Write-Host "[FAIL] $name (mlir-regex)" -ForegroundColor Red
            return
        }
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
    # =========================================================================
    # Group 1: Higher-Order Refined Function Types (P2B2_01 .. P2B2_05)
    # =========================================================================

    Test-Pass "P2B2_01_refined_hof_apply_and_ensure" @'
module P2b201

let applyPos (f: (x: int -> require (x > 0) -> ensure (fun r -> r > 0) -> int)) (v: int) : int =
    require (v > 0)
    ensure fun r -> r > 0
    let y = f v
    prove (y > 0)
    100 / y + y

let incPos (x: int) : int =
    require (x > 0)
    ensure fun r -> r > 0
    if x < 1000000 then x + 1 else 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (applyPos incPos 4))
    0
'@ "25"

    Test-Pass "P2B2_02_refined_hof_contravariant_require_accept" @'
module P2b202

let applyPos (f: (x: int -> require (x > 0) -> ensure (fun r -> r >= 1) -> int)) (v: int) : int =
    require (v > 0)
    ensure fun r -> r >= 1
    f v

let weakerReqStrongerEns (x: int) : int =
    require (x >= 0)
    ensure fun r -> r >= 2
    if x < 1000000 then x + 2 else 2

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (applyPos weakerReqStrongerEns 5))
    0
'@ "7"

    Test-Reject "P2B2_03_neg_refined_hof_stronger_require_reject" @'
module P2b203

let applyPos (f: (x: int -> require (x > 0) -> int)) (v: int) : int =
    require (v > 0)
    f v

let tooStrict (x: int) : int =
    require (x > 5)
    x

let bad () : int =
    applyPos tooStrict 10
'@ "CCS8483"

    Test-Reject "P2B2_04_neg_refined_hof_weaker_ensure_reject" @'
module P2b204

let applyPos (f: (x: int -> require (x > 0) -> ensure (fun r -> r > 0) -> int)) (v: int) : int =
    require (v > 0)
    f v

let tooWeak (x: int) : int =
    require (x > 0)
    ensure fun r -> r >= 0
    x - 1

let bad () : int =
    applyPos tooWeak 4
'@ "CCS8483"

    Test-Reject "P2B2_05_neg_refined_hof_call_violates_param_require" @'
module P2b205

let badApply (f: (x: int -> require (x > 0) -> int)) : int =
    f (-1)
'@ "CCS8482"

    # =========================================================================
    # Group 2: Collection Quantifier Propagation (P2B2_06 .. P2B2_10)
    # =========================================================================

    Test-Pass "P2B2_06_array_init_quantifier_propagation" @'
module P2b206

let makeSeq (n: int) : int =
    require (n > 0 && n <= 16)
    ensure fun r -> r >= 1
    let xs = Array.init n (fun i -> i + 1)
    prove (xs.Length = n)
    prove (for k in 0 .. n - 1 -> xs.[k] >= 1)
    xs.[0]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (makeSeq 5))
    0
'@ "1"

    Test-Pass "P2B2_07_array_filter_and_map_propagation" @'
module P2b207

let recipPositive (xs: int array) : int =
    let pos = Array.filter (fun x -> x > 0) xs
    prove (for x in pos -> x > 0)
    prove (pos.Length <= xs.Length)
    let mapped = Array.map (fun x -> 100 / x) pos
    prove (mapped.Length = pos.Length)
    if mapped.Length > 0 then mapped.[0] else 0

[<EntryPoint>]
let main (_: string array) : int =
    let xs : int array = [| -3; 0; 4; 5 |]
    Console.writeln (Format.int (recipPositive xs))
    0
'@ "25"

    Test-Pass "P2B2_08_list_filter_and_map_propagation" @'
module P2b208

type IntList =
    | Nil
    | Cons of int * IntList

let filterMapList (xs: IntList) : IntList =
    let pos = List.filter (fun x -> x > 0) xs
    prove (for x in pos -> x > 0)
    let scaled = List.map (fun x -> 100 / x) pos
    prove (for y in scaled -> y >= 0)
    scaled

[<EntryPoint>]
let main (_: string array) : int =
    let xs = Cons (-2, Cons (0, Cons (5, Nil)))
    let ys = filterMapList xs
    let headVal =
        match ys with
        | Cons (h, _) -> h
        | Nil -> -1
    Console.writeln (Format.int headVal)
    0
'@ "20"

    Test-Reject "P2B2_09_neg_array_map_unfiltered_div_reject" @'
module P2b209

let badMap (xs: int array) : int array =
    Array.map (fun x -> 100 / x) xs
'@ "CCS8481|CCS8483|CCS8350"

    Test-Reject "P2B2_10_neg_array_filter_false_post_reject" @'
module P2b210

let badFilterPost (xs: int array) : int =
    let pos = Array.filter (fun x -> x > 0) xs
    prove (for y in pos -> y > 5)
    pos.Length
'@ "CCS8483"

    # =========================================================================
    # Group 3: Theorem Caching, E-Graph Depth, & Mutual `prove rec` (P2B2_11 .. P2B2_19)
    # =========================================================================

    # P2B2_11: PhgTheoremStore cache hits must be live and > 0 on Composer.fidproj --check-only --analysis
    $compOut = & $clefExe compile 'C:\wk\ClefWorkspace\Composer\src\Composer.fidproj' --check-only --analysis 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and $compOut -match 'cache:\s*([1-9][0-9]*)\s*hits') {
        $pass++
        Write-Host "[PASS] P2B2_11_theorem_store_cache_hits_on_composer (hits=$($Matches[1]))" -ForegroundColor Green
    } else {
        $fail++
        $failures += "P2B2_11_theorem_store_cache_hits_on_composer :: expected 'cache: <N> hits' with N > 0, got: $compOut"
        Write-Host "[FAIL] P2B2_11_theorem_store_cache_hits_on_composer" -ForegroundColor Red
    }

    Test-Pass "P2B2_12_egraph_record_update_read_over_write" @'
module P2b212

type Pair = { a: int; b: int }

let recUpdateLaws (r1: Pair) (r2: Pair) (v: int) : int =
    require (r1 = r2)
    let u1 = { r1 with a = v }
    let u2 = { r2 with a = v }
    prove (u1.a = v && u1.b = r1.b && u1.b = r2.b && u1.a = u2.a)
    u1.a
'@

    Test-Pass "P2B2_13_egraph_select_store_congruence" @'
module P2b213

let selectStoreCong (a: int array) (i: int) (j: int) (k: int) (v: int) : int =
    require (a.Length >= 4 && 0 <= i && i < 4 && 0 <= j && j < 4 && 0 <= k && k < 4)
    require (i = j && i <> k)
    let beforeK = a.[k]
    a.[i] <- v
    prove (a.[j] = v && a.[k] = beforeK)
    a.[j]
'@

    Test-Reject "P2B2_14_unconstrained_callback_is_not_pure" @'
module P2b214

let acCong (f: int -> int) (a: int) (b: int) (c: int) : int =
    prove (f ((a + b) + c) = f (c + (b + a)))
    0
'@ "CCS8480"

    Test-Pass "P2B2_14_egraph_ac_matching" @'
module P2b214Pure

let f (x: int) = x ^^^ 19
let acCong (a: int) (b: int) (c: int) : int =
    prove (f ((a + b) + c) = f (c + (b + a)))
    prove (f ((a &&& b) &&& c) = f (c &&& (a &&& b)))
    0
'@

    Test-Reject "P2B2_15_neg_egraph_record_update_wrong_field_reject" @'
module P2b215

type Pair = { a: int; b: int }

let badRecUpd (r: Pair) : int =
    let u = { r with a = 99 }
    prove (u.a = r.a)
    u.a
'@ "CCS8483"

    Test-Pass "P2B2_16_mutual_prove_rec_shared_decreases" @'
module P2b216

prove rec evenStep (n: int) =
    require (n >= 0)
    decreases n
    ensure (n >= 0)
    if n = 0 then
        prove (0 >= 0)
    else
        oddStep (n - 1)
and oddStep (n: int) =
    require (n >= 0)
    decreases n
    ensure (n >= 0)
    if n = 0 then
        prove (0 >= 0)
    else
        evenStep (n - 1)
'@

    Test-Reject "P2B2_17_neg_mutual_prove_rec_nondecreasing_reject" @'
module P2b217

prove rec fBad (n: int) =
    require (n >= 0)
    decreases n
    gBad n
and gBad (n: int) =
    require (n >= 0)
    decreases n
    fBad n
'@ "CCS8487"

    Test-Reject "P2B2_18_neg_mutual_prove_rec_missing_decreases_reject" @'
module P2b218

prove rec fMiss (n: int) =
    require (n >= 0)
    decreases n
    if n > 0 then gMiss (n - 1) else prove (0 = 0)
and gMiss (n: int) =
    require (n >= 0)
    if n > 0 then fMiss (n - 1) else prove (0 = 0)
'@ "CCS8486"

    Test-Reject "P2B2_19_neg_mutual_prove_called_at_runtime_reject" @'
module P2b219

prove rec fLem (n: int) =
    require (n >= 0)
    decreases n
    if n > 0 then gLem (n - 1) else prove (0 = 0)
and gLem (n: int) =
    require (n >= 0)
    decreases n
    if n > 0 then fLem (n - 1) else prove (0 = 0)

let badRuntime (n: int) : int =
    require (n >= 0)
    gLem n
    0
'@ "CCS8485"

    # =========================================================================
    # Group 4: Broader T4 Trace.* & Distribution.* (P2B2_20 .. P2B2_26)
    # =========================================================================

    Test-Pass "P2B2_20_trace_closure_branchless_and_mem_accept" @'
module P2b220

let ctApply (f: int -> int) (s: int) : int = f s

let ctOuter (arr: int array) (pubIdx: int) (secret: int) : int =
    require (0 <= pubIdx && pubIdx < arr.Length)
    let step = fun x -> Bits.select (x > 0) x (0 - x)
    let v = ctApply step secret
    v + arr.[pubIdx]

prove ct_closure_safe (arr: int array) (pubIdx: int) (s1: int) (s2: int) =
    require (0 <= pubIdx && pubIdx < arr.Length)
    let t1 = Trace.of (ctOuter arr pubIdx s1)
    let t2 = Trace.of (ctOuter arr pubIdx s2)
    let _ = (t1, t2) |> Trace.ensureSameBranches |> Trace.ensureSameMemoryAddresses
    ()
'@ "" "clef\.t4_branchless"

    Test-Reject "P2B2_21_neg_trace_closure_secret_branch_reject" @'
module P2b221

let applyF (f: int -> int) (s: int) : int = f s

let leakyOuter (secret: int) : int =
    let bad = fun x -> if x > 0 then 1 else 0
    applyF bad secret

prove bad_ct_closure (s1: int) (s2: int) =
    let _ = Trace.ensureSameBranches (Trace.of (leakyOuter s1), Trace.of (leakyOuter s2))
    ()
'@ "CCS8482"

    Test-Reject "P2B2_22_neg_trace_closure_secret_mem_reject" @'
module P2b222

let applyIdx (f: int -> int) (s: int) : int = f s

let leakyMem (arr: int array) (secret: int) : int =
    require (0 <= secret && secret < arr.Length)
    let reader = fun idx -> arr.[idx]
    applyIdx reader secret

prove bad_ct_mem_closure (arr: int array) (s1: int) (s2: int) =
    require (0 <= s1 && s1 < arr.Length && 0 <= s2 && s2 < arr.Length)
    let _ = Trace.ensureSameMemoryAddresses (Trace.of (leakyMem arr s1), Trace.of (leakyMem arr s2))
    ()
'@ "CCS8482"

    Test-Pass "P2B2_23_trace_align_nested_counted_loops" @'
module P2b223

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

prove nested_loops_aligned (mat: int array) (rows: int) (cols: int) =
    require (rows >= 0 && cols >= 0 && rows * cols <= mat.Length)
    let t1 = Trace.of (sumMatrixA mat rows cols)
    let t2 = Trace.of (sumMatrixB mat rows cols)
    (t1, t2) |> Trace.alignLoops (1, 1) (fun a b -> a = b) |> Trace.ensureSameResult
'@

    Test-Pass "P2B2_24_dist_nway_3step_compose_and_vector_query" @'
module P2b224

let lapMech (x: int) (scale: int) : int = x + scale

let vecQuery (xs: int array) (scale: int) : int =
    require (xs.Length >= 2)
    xs.[0] + xs.[1] + scale

prove dp_3way_and_vector (x1: int) (y1: int) (x2: int) (y2: int) (x3: int) (y3: int) (a: int array) (b: int array) =
    require (x1 - y1 <= 1 && y1 - x1 <= 1)
    require (x2 - y2 <= 2 && y2 - x2 <= 2)
    require (x3 - y3 <= 1 && y3 - x3 <= 1)
    require (a.Length >= 2 && b.Length >= 2)
    require (a.[0] - b.[0] <= 1 && b.[0] - a.[0] <= 1 && a.[1] - b.[1] <= 1 && b.[1] - a.[1] <= 1)
    let p1 = (Distribution.of (lapMech x1 1), Distribution.of (lapMech y1 1))
    let p2 = (Distribution.of (lapMech x2 1), Distribution.of (lapMech y2 1))
    let p3 = (Distribution.of (lapMech x3 1), Distribution.of (lapMech y3 1))
    let p12 = Distribution.compose p1 p2
    let p123 = Distribution.compose p12 p3
    Distribution.ensureDivergenceAtMost (1 + 2 + 1) p123
    Distribution.ensureDivergenceAtMost 2 (Distribution.of (vecQuery a 1), Distribution.of (vecQuery b 1))
'@ "" "clef\.t4_no_fastmath"

    Test-Pass "P2B2_25_dist_gaussian_renyi_divergence_accept" @'
module P2b225

let gaussMech (x: int) (sigma: int) : int =
    Distribution.gaussian x sigma

prove renyi_gaussian_ok (x: int) (y: int) =
    require (x - y <= 2 && y - x <= 2)
    // alpha = 4, sigma = 2, eps = 2 -> alpha*(x-y)^2 = 4*4 = 16 <= 2*eps*sigma^2 = 2*2*4 = 16!
    Distribution.ensureRenyiDivergenceAtMost 4 2 (Distribution.of (gaussMech x 2), Distribution.of (gaussMech y 2))
'@ "" "clef\.t4_no_fastmath"

    Test-Reject "P2B2_26_neg_dist_renyi_budget_violation_and_3way_correlated_reject" @'
module P2b226

let gaussMech (x: int) (sigma: int) : int =
    Distribution.gaussian x sigma

prove bad_renyi (x: int) (y: int) =
    require (x = 10 && y = 0)
    // alpha = 4, sigma = 2, eps = 1 -> 4*100 = 400 > 2*1*4 = 8 -> MUST refute CCS8482!
    Distribution.ensureRenyiDivergenceAtMost 4 1 (Distribution.of (gaussMech x 2), Distribution.of (gaussMech y 2))
'@ "CCS8482"

    # Exercise each operand once in source order and preserve the high bits.
    $source = Join-Path $tmpDir 'bits.clef'
    [System.IO.File]::WriteAllText($source, @'
module BitChecks
let mark (n: int) : int =
    Console.write (Format.int n)
    n
let arg (c: bool) : bool =
    Console.write "C"
    c
let choose (c: bool) : int =
    Bits.select (arg c) (mark 2) (mark 3)
[<EntryPoint>]
let main (_args: string array) : int =
    Console.write (Format.int (choose true))
    Console.write (Format.int (choose false))
    Console.write ","
    Console.write (Format.int (Bits.select false 0 4294967296))
    Console.write ","
    Console.write (Format.int (Bits.ctz 4294967296))
    Console.write ","
    Console.write (Format.int (Bits.popcount 4294967297))
    Console.write ","
    Console.write (Format.int (Bits.ctz (-8)))
    Console.write ","
    Console.write (Format.int (Bits.popcount 9223372036854775807))
    Console.write ","
    Console.write (Format.int (Bits.ctz (-4611686018427387904)))
    0
'@)
    foreach ($target in 'cpu', 'jsir') {
        $output = Join-Path $tmpDir $(if ($target -eq 'cpu') { 'bits.exe' } else { 'bits.mjs' })
        # @spec-test: rule.entry-point.jsir-module-export@0206
        if ($target -eq 'jsir') {
            $module = [IO.File]::ReadAllText($source).Replace('[<EntryPoint>]', '').Replace('_args: string array', '_args: int')
            $source = Join-Path $tmpDir 'module.clef'
            [IO.File]::WriteAllText($source, $module)
            $hostPath = Join-Path $tmpDir 'host.mjs'
            [IO.File]::WriteAllText($hostPath, "import {main} from './bits.mjs'; process.exitCode = main(0);")
        }
        $compile = & $ClefExe compile $source --target $target --no-cache -o $output 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) { throw "Bits $target compile failed $compile" }
        $actual = if ($target -eq 'cpu') { & $output } else { node $hostPath }
        if ($LASTEXITCODE -ne 0 -or ($actual -join "`n") -cne 'C232C233,4294967296,32,2,3,63,62') {
            throw "Bits $target unexpected result $actual"
        }
        $pass++
        Write-Host "[PASS] P2B2_bits_$target"
    }

    Write-Host "`nPhase 2B-2 R2G Summary: $pass/$($pass + $fail) passed, $fail failed." -ForegroundColor $(if ($fail -eq 0) { 'Green' } else { 'Red' })
    if ($fail -gt 0) {
        $failures | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
        exit 1
    }
    exit 0
} finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
