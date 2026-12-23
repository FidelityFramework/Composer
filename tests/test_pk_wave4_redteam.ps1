param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave4_redteam_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Invoke-ClefCheck([string]$name, [string]$code) {
    $srcPath = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($srcPath, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $srcPath --check-only --analysis --no-cache 2>&1 | Out-String
    $ec = $LASTEXITCODE
    return @{ ExitCode = $ec; Output = $out }
}

function Test-PassZeroSat([string]$name, [string]$code) {
    $r = Invoke-ClefCheck $name $code
    $satZero = ($r.Output -match 'sat:\s*0\b')
    if ($r.ExitCode -eq 0 -and $satZero) {
        Write-Host "[PASS] $name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (exit=$($r.ExitCode), satZero=$satZero)"
        Write-Host $r.Output
        $script:failed++
    }
}

function Test-FailClosed([string]$name, [string]$code, [string]$expectedCode = "CCS8483") {
    $r = Invoke-ClefCheck $name $code
    $hasCode = ($r.Output -match $expectedCode)
    if ($r.ExitCode -ne 0 -and $hasCode) {
        Write-Host "[PASS] $name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected non-zero + $expectedCode, got exit=$($r.ExitCode))"
        Write-Host $r.Output
        $script:failed++
    }
}

try {
    # 1. Signed negative BmEq trap: `(a &&& 1) = 1 && a <= 1` allows `a = -1`! MUST NOT tighten `a >= 1`!
    Test-FailClosed "rt4_neg_signed_bmeq_allows_minus_one" @"
module Rt4SignedBmEq

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let bad (a: int) (b: int) : int =
    require ((a &&& 1) = 1 && a <= 1 && b = 1)
    prove (f a = f b)
    0
"@ "CCS8483"

    # 2. BmEq mutation invalidation: mutating `a` to unknown `b` must invalidate constant BmEq entry!
    Test-FailClosed "rt4_neg_bmeq_mutation_invalidation" @"
module Rt4BmEqMut

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let bad (a0: int) (b: int) : int =
    require ((a0 &&& 1) = 1 && a0 >= 0 && a0 <= 1)
    let mutable a = a0
    a <- b
    prove (f a = f 1)
    0
"@ "CCS8483"

    # Preserve the original misplaced clauses. Each must stop at placement.
    Test-FailClosed "rt4_neg_calltrig_bound_misplaced" @"
module Rt4CallTrigBoundMut

let p (x: int) : int = if x > 100 then x - 200 else x - 50

let bad (m: int) : int =
    let mutable n = m
    require (n > 0 && n < 1000 && (for i in 0 .. n - 1 -> p i > 0))
    n <- n + 5
    prove (p (n - 1) > 0)
    0
"@ "CCS8484"

    Test-FailClosed "rt4_neg_calltrig_freevar_misplaced" @"
module Rt4CallTrigFreeMut

let p (x: int) : int = if x > 100 then x - 200 else x - 50

let bad (n: int) (k: int) : int =
    let mutable c = 10
    require (n > 0 && 0 <= k && k < n && (for i in 0 .. n - 1 -> p i > c))
    c <- 20
    prove (p k > c)
    0
"@ "CCS8484"

    # 3-4. Apply the quantifier to a mutable alias with and without an intervening write.
    # m = 4 satisfies the premise and falsifies the claim after assignment.
    Test-FailClosed "rt4_neg_calltrig_bound_mutation" @"
module Rt4CallTrigBoundMut

let p (x: int) : int = if x < 7 then 15 else 0

let verify (m: int) : int =
    require (m > 0 && m < 1000 && (for i in 0 .. m - 1 -> p i > 0))
    let mutable n = m
    n <- n + 5
    prove (p (n - 1) > 0)
    0
"@ "CCS8483"

    Test-PassZeroSat "rt4_calltrig_bound_preserved" @"
module Rt4CallTrigBoundMut

let p (x: int) : int = if x < 7 then 15 else 0

let verify (m: int) : int =
    require (m > 0 && m < 1000 && (for i in 0 .. m - 1 -> p i > 0))
    let mutable n = m
    prove (p (n - 1) > 0)
    0
"@

    # n = 1, k = 0, threshold = 10 satisfies the premise and falsifies the claim after assignment.
    Test-FailClosed "rt4_neg_calltrig_freevar_mutation" @"
module Rt4CallTrigFreeMut

let p (x: int) : int = if x < 7 then 15 else 0

let verify (n: int) (k: int) (threshold: int) : int =
    require (n > 0 && 0 <= k && k < n && (for i in 0 .. n - 1 -> p i > threshold))
    let mutable c = threshold
    c <- 20
    prove (p k > c)
    0
"@ "CCS8483"

    Test-PassZeroSat "rt4_calltrig_freevar_preserved" @"
module Rt4CallTrigFreeMut

let p (x: int) : int = if x < 7 then 15 else 0

let verify (n: int) (k: int) (threshold: int) : int =
    require (n > 0 && 0 <= k && k < n && (for i in 0 .. n - 1 -> p i > threshold))
    let mutable c = threshold
    prove (p k > c)
    0
"@

    # 5. CallTrig out-of-range index `k = n` MUST NOT instantiate `0 .. n - 1`
    Test-FailClosed "rt4_neg_calltrig_oob" @"
module Rt4CallTrigOob

let p (x: int) : int = if x > 100 then x - 200 else x - 50

let bad (n: int) (k: int) : int =
    require (n > 0 && k = n && (for i in 0 .. n - 1 -> p i > 0))
    prove (p k > 0)
    0
"@ "CCS8483"

    # 6. KBO auto-orientation of reversed simplifying lemma `y = f x (g x y)` over 5-step chain
    Test-PassZeroSat "rt4_kbo_reversed_simplifying_rule_5step" @"
module Rt4KboRev

let g (x: int) (y: int) : int = x + y
let f (x: int) (v: int) : int = v - x

prove fg_rev (x: int) (y: int) =
    ensure (y = f x (g x y))

let ok (a: int) (b: int) (c: int) (d: int) (e: int) (z: int) : int =
    prove (f a (g a (f b (g b (f c (g c (f d (g d (f e (g e z))))))))) = z)
    0
"@

    # 7. Nelson-Oppen sibling branch isolation: equality assumed in `then` MUST NOT leak into `else`
    Test-FailClosed "rt4_neg_no_branch_leak" @"
module Rt4NoBranchLeak

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let bad (cond: bool) (x: int) (y: int) : int =
    if cond then
        require (x <= y && y <= x)
        prove (f x = f y)
        0
    else
        prove (f x = f y)
        0
"@ "CCS8483"

    # 8. Nelson-Oppen 4-orientation symmetry (`<`, `<=`, `>`, `>=` across EUF -> LIA)
    Test-PassZeroSat "rt4_no_euf_to_lia_orientations" @"
module Rt4NoOrient

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let ok (a: int) (b: int) (u: int) (v: int) : int =
    require (a = b && u = f a && v = f b && v > 10 && v < 20)
    prove (u >= 11 && 11 <= u && u <= 19 && 19 >= u && u > 10 && 20 > u)
    0
"@

    # 9. Nelson-Oppen zero-bit upper-bound tightening (`(a &&& 1) = 0 && 0 <= a <= 1 && b = 0 => f a = f b`)
    Test-PassZeroSat "rt4_no_tnum_zero_bit_hi_tighten" @"
module Rt4NoTnumHi

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let ok (a: int) (b: int) : int =
    require ((a &&& 1) = 0 && a >= 0 && a <= 1 && b = 0)
    prove (f a = f b)
    0
"@

    # 10. Nelson-Oppen tnum contradiction (`(a &&& 1) = 1 && a = 0 => ex falso`)
    Test-FailClosed "rt4_no_tnum_contradiction" @"
module Rt4NoTnumContra

let ok (a: int) (x: int) : int =
    require ((a &&& 1) = 1 && a = 0)
    prove (x = x + 1)
    0
"@ "CLEF1002"
    Test-PassZeroSat "rt4_tnum_excludes_zero" @"
module Rt4NoTnumLive
let odd (a: int) : int =
    require ((a &&& 1) = 1)
    prove (a <> 0)
    a
"@

    # 11. Regression (lifted by Stage-2 dogfooding!): E-graph proof in earlier fn MUST NOT poison theorem cache for later unconstrained `0 <= fi && fi <= fnCnt`!
    Test-FailClosed "rt4_neg_egraph_thm_cache_no_poisoning" @"
module Rt4EgCacheNoPoison

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let firstFn (a: int) (b: int) (u: int) (v: int) : int =
    require (a = b && u = f a && v = f b && v >= 0)
    let mutable i = 0
    while i < u do
        invariant (0 <= i && i <= u)
        i <- i + 1
    i

let secondFn (st: int array) : int =
    require (st.Length >= 4)
    let fnCnt = st.[0]
    let mutable fi = 0
    while fi < fnCnt do
        invariant (0 <= fi && fi <= fnCnt)
        fi <- fi + 1
    fi
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 4 Red-Team Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
