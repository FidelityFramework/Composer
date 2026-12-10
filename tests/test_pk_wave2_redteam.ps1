param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave2_rt_" + [System.Guid]::NewGuid().ToString("N"))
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
    # 1. CoW non-LIFO match arms MUST NOT leak rel/lin/octagon facts between arms
    Test-FailClosed "rt2_cow_match_arms_no_leak" @"
module Rt2MatchLeak

let f (tag: int) (x: int) (y: int) : int =
    match tag with
    | 0 ->
        if x + y <= 10 && x - y <= 4 then
            prove (x <= 7)
            1
        else 0
    | 1 ->
        prove (x <= 7)
        2
    | _ -> 3
"@ "CCS8483"

    # 2. Octagon odd negative & positive half-rounding exactness
    Test-PassZeroSat "rt2_octagon_odd_half_round_exact" @"
module Rt2OddHalf

let f1 (x: int) (y: int) : int =
    require (x + y <= -2 && x - y <= -3)
    prove (x <= -3)
    0

let f2 (x: int) (y: int) : int =
    require (x + y >= 2 && x - y >= 3)
    prove (x >= 3)
    0

let f3 (x: int) (y: int) : int =
    require (x + y <= 0 && x - y <= -1)
    prove (x <= -1)
    0
"@

    # 3. Negative: odd half-rounding off-by-one MUST fail (`2x <= -5` does NOT imply `x <= -4`)
    Test-FailClosed "rt2_neg_octagon_odd_half_off_by_one_hi" @"
module Rt2OddOffHi

let f (x: int) (y: int) : int =
    require (x + y <= -2 && x - y <= -3)
    prove (x <= -4)
    0
"@ "CCS8483"

    # 4. Negative: odd lower-bound half-rounding off-by-one MUST fail (`-2x <= -5` does NOT imply `x >= 4`)
    Test-FailClosed "rt2_neg_octagon_odd_half_off_by_one_lo" @"
module Rt2OddOffLo

let f (x: int) (y: int) : int =
    require (x + y >= 2 && x - y >= 3)
    prove (x >= 4)
    0
"@ "CCS8483"

    # 5. Negative: mutating `x` MUST invalidate octagon sum edges on `x`
    Test-FailClosed "rt2_neg_octagon_mut_var_invalidates_x" @"
module Rt2OctMutX

let f (a: int) (y: int) (z: int) : int =
    let mutable x = a
    if x + y <= 10 && x - y <= 4 then
        prove (x <= 7)
        x <- z
        prove (x <= 7)
    0
"@ "CCS8483"

    # 6. Negative: mutating `y` MUST invalidate `x + y <= 10`
    Test-FailClosed "rt2_neg_octagon_mut_var_invalidates_y" @"
module Rt2OctMutY

let f (x: int) (a: int) (z: int) : int =
    let mutable y = a
    if x + y <= 10 then
        y <- z
        prove (x + y <= 10)
    0
"@ "CCS8483"

    # 7. CSR negative cycle `ex falso` in `then` branch MUST NOT poison `RelContradiction` in `else` branch
    Test-PassZeroSat "rt2_csr_neg_cycle_ex_falso_isolated" @"
module Rt2NegCycleOk

let f (a: int) (b: int) (c: int) (z: int) : int =
    if a < b && b < c && c < a then
        prove (z = 999)
        1
    else
        0
"@

    Test-FailClosed "rt2_neg_csr_neg_cycle_no_else_poison" @"
module Rt2NegCyclePoison

let f (a: int) (b: int) (c: int) (z: int) : int =
    if a < b && b < c && c < a then
        prove (z = 999)
        1
    else
        prove (z = 999)
        0
"@ "CCS8483"

    # 8. Float strict 0-weight cycle `ex falso` isolated from `else` branch
    Test-FailClosed "rt2_neg_float_strict_cycle_no_else_poison" @"
module Rt2FloatCyclePoison

let f (x: float) (y: float) (z: float) (k: int) : int =
    if x < y && y <= z && z <= x then
        prove (k = 777)
        1
    else
        prove (k = 777)
        0
"@ "CCS8483"

    # 9. Octagon overflow guard: large unary bounds near PK_SAFE_SUM/2 MUST NOT wrap `2*lo`
    Test-FailClosed "rt2_neg_octagon_overflow_no_wrap" @"
module Rt2OctOverflow

let f (x: int) (y: int) : int =
    require (x + y <= 400000000000000 && y >= -400000000000000)
    prove (x <= 0)
    0
"@ "CCS8483"

    # 10. Negative: non-zero weight cycle (`+1`) MUST NOT trigger zero-SCC E-graph union!
    Test-FailClosed "rt2_neg_nonzero_cycle_no_eg_union" @"
module Rt2NonZeroCycle

let g (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let f (a: int) (b: int) (c: int) : int =
    require (a <= b && b <= c && c <= a + 1)
    prove (g a = g c)
    0
"@ "CCS8483"

    # 11. Negative: mutating a variable in a zero-SCC MUST NOT leave stale equality in E-graph
    Test-FailClosed "rt2_neg_zero_scc_mut_no_stale_eg" @"
module Rt2ZeroSccMut

let g (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let f (x: int) (b: int) (y: int) : int =
    let mutable a = x
    if a <= b && b <= a then
        prove (g a = g b)
        a <- y
        prove (g a = g b)
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 2 Red-Team Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
