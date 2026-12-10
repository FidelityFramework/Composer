param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave3_rt_" + [System.Guid]::NewGuid().ToString("N"))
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

function Test-FailClosed([string]$name, [string]$code, [string]$expectedPattern = "CCS848[23]") {
    $r = Invoke-ClefCheck $name $code
    $hasCode = ($r.Output -match $expectedPattern)
    if ($r.ExitCode -ne 0 -and $hasCode) {
        Write-Host "[PASS] $name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected non-zero + $expectedPattern, got exit=$($r.ExitCode))"
        Write-Host $r.Output
        $script:failed++
    }
}

try {
    # 1. Negative: false remainder `(x + y + 1) % 4 = 0` MUST be rejected
    Test-FailClosed "rt3_neg_div_false_remainder" @"
module Rt3NegDivRem

let f (x: int) (y: int) (z: int) : int =
    require (x % 4 = 0 && y % 4 = 0 && z = x + y + 1)
    prove (z % 4 = 0)
    0
"@

    # 2. Negative: mutating `x` MUST drop `x - 4*q = 0` divisibility constraint
    Test-FailClosed "rt3_neg_div_mut_var_invalidates" @"
module Rt3NegDivMut

let f (a: int) (b: int) : int =
    let mutable x = a
    if x % 4 = 0 then
        prove (x % 4 = 0)
        x <- b
        prove (x % 4 = 0)
    0
"@ "CCS8483"

    # 3. Signed negative modulo: `-8 % 4 = 0` PASSES, `-7 % 4 = 0` FAILS
    Test-PassZeroSat "rt3_signed_neg_mod_divisible" @"
module Rt3NegModOk

let f (x: int) (y: int) : int =
    require (x = -8 && y % 4 = 0)
    prove (x % 4 = 0)
    prove ((x + y) % 4 = 0)
    0
"@

    Test-FailClosed "rt3_neg_signed_neg_mod_not_divisible" @"
module Rt3NegModBad

let f (x: int) : int =
    require (x = -7)
    prove (x % 4 = 0)
    0
"@

    # 4. CutSAT middle-value disequality split: `0 <= x <= 2 && x <> 1` has x=2 SAT, so `x = 0` MUST fail!
    Test-FailClosed "rt3_neg_cutsat_diseq_split_sat" @"
module Rt3DiseqSat

let f (x: int) : int =
    require (0 <= x && x <= 2 && x <> 1)
    prove (x = 0)
    0
"@ "CCS8483"

    # 5. CutSAT 4-orientation symmetry on 14-var chain
    Test-PassZeroSat "rt3_cutsat_4_orientation_symmetry" @"
module Rt3CutSatOrient

let f (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) (x5: int) (x6: int)
      (x7: int) (x8: int) (x9: int) (x10: int) (x11: int) (x12: int) (x13: int) : int =
    require (x1 >= 2 * x0 + 1 && x2 >= x1 + 2 && x3 >= x2 + 2 && x4 >= x3 + 2 &&
             x5 >= x4 + 2 && x6 >= x5 + 2 && x7 >= x6 + 2 && x8 >= x7 + 2 &&
             x9 >= x8 + 2 && x10 >= x9 + 2 && x11 >= x10 + 2 && x12 >= x11 + 2 &&
             x13 >= x12 + 2 && x13 <= 100)
    prove (x0 <= 37)
    prove (37 >= x0)
    prove (x0 < 38)
    prove (38 > x0)
    0
"@

    # 6. Review Focus #4 trap: 10-atom EUF DPLL(T) where 1 branch omits `b = c` (SAT!) -> MUST reject CCS8483!
    Test-FailClosed "rt3_neg_dpllt_euf_overmin_trap" @"
module Rt3EufTrap

let g (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let f (a: int) (b: int) (c: int) (d: int) (p: bool) (q: bool) : int =
    // When p=T, q=T: only `a = b && c = d && g a <> g d` (missing `b = c`!) -> SAT!
    prove (
        not (
            (p || (a = b && g a <> g b)) &&
            (not p || q || (b = c && g b <> g c)) &&
            (not p || not q || (a = b && c = d && g a <> g d))
        )
    )
    0
"@ "CCS8483"

    # 7. Lazy 64-bit cube masking bit-63 (sign bit) edge test: row 63 (`all 6 true`) is the ONLY counterexample!
    Test-FailClosed "rt3_neg_tt64_bit63_counterexample_not_missed" @"
module Rt3Tt64Bit63

let f (a0: int) (a1: int) (a2: int) (a3: int) (a4: int) (a5: int) : int =
    prove (not (a0 > 0 && a1 > 0 && a2 > 0 && a3 > 0 && a4 > 0 && a5 > 0))
    0
"@ "CCS8483"

    # 8. Multi-level DPLL(T) backjumping across 4 boolean vars + LIA/Octagon/EUF conflicts
    Test-PassZeroSat "rt3_dpllt_4bool_mixed_theories" @"
module Rt3MixedDpllt

let g (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let f (a: int) (b: int) (c: int) (x: int) (y: int) (p: bool) (q: bool) (r: bool) (s: bool) : int =
    prove (
        not (
            (p || (a < b && b < a)) &&
            (not p || q || (a = b && g a <> g b)) &&
            (not p || not q || r || (x + y <= 5 && x - y <= 4 && x > 4)) &&
            (not p || not q || not r || s || (2 * x >= 5 && 2 * x <= 7 && x <> 3)) &&
            (not p || not q || not r || not s || (a <= b && b <= c && c < a))
        )
    )
    0
"@

    Write-Host ""
    Write-Host "Wave 3 Red-Team Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
