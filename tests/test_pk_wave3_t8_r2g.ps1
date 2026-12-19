param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave3_t8_r2g_" + [System.Guid]::NewGuid().ToString("N"))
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
    # 1. 14-variable non-unit linear inequality chain (exceeds 8-var FM cap & non-octagonal!)
    Test-PassZeroSat "t8_cutsat_14_var_soa_slice_bounds" @"
module T8CutSat14

let f (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) (x5: int) (x6: int)
      (x7: int) (x8: int) (x9: int) (x10: int) (x11: int) (x12: int) (x13: int) : int =
    require (x0 >= 0 && x1 >= 0 && x2 >= 0 && x3 >= 0 && x4 >= 0 && x5 >= 0 && x6 >= 0 &&
             x7 >= 0 && x8 >= 0 && x9 >= 0 && x10 >= 0 && x11 >= 0 && x12 >= 0 && x13 >= 0 &&
             x1 >= 2 * x0 + 1 && x2 >= x1 + 2 && x3 >= x2 + 2 && x4 >= x3 + 2 &&
             x5 >= x4 + 2 && x6 >= x5 + 2 && x7 >= x6 + 2 && x8 >= x7 + 2 &&
             x9 >= x8 + 2 && x10 >= x9 + 2 && x11 >= x10 + 2 && x12 >= x11 + 2 &&
             x13 >= x12 + 2 && x13 <= 100)
    prove (2 * x0 + 25 <= x13)
    prove (x0 <= 37)
    0
"@

    # 2. 6-variable system with 16 inequalities causing FM blowup (> 64 intermediate rows)
    $blowup = @"
module T8CutSatFmBlowup

let f (a: int) (b: int) (c: int) (d: int) (e: int) (g: int) : int =
    require (2 * a + b <= 10 && 2 * a - b <= 10 &&
             3 * a + c <= 20 && 3 * a - c <= 20 &&
             2 * b + d <= 15 && 2 * b - d <= 15 &&
             2 * c + e <= 18 && 2 * c - e <= 18 &&
             a + b + c >= 12 &&
             d + e + g <= 30 && g >= 0 &&
             2 * a + 2 * b + 2 * c + d + e <= 60 &&
             a >= 0 && b >= 0 && c >= 0 && d >= 0 && e >= 0 &&
             a <= 5 && b <= 5 && c <= 5 &&
             3 * a + 2 * b + c <= 25 &&
             a + 2 * b + 3 * c <= 25)
    prove (a + b + c <= 12 || a + b + c >= 12)
    prove (2 * a <= 10)
    prove (2 * a + b + c <= 20)
    0
"@
    # The original integer system has no solution. The adjacent system admits (3,4,4,0,0,0).
    Test-FailClosed "t8_cutsat_vacuous_6_vars" $blowup "CLEF1002"
    Test-PassZeroSat "t8_cutsat_fm_row_blowup_6_vars" ($blowup.Replace("a + b + c >= 12 &&", "a + b + c >= 11 &&"))

    # 3. Divisibility & modular arithmetic parity (`2*x + 4*y = 7` is UNSAT; `x % 4 = 0 && y % 4 = 0 => (x + y) % 4 = 0`)
    Test-PassZeroSat "t8_cutsat_divisibility_and_mod" @"
module T8CutSatDiv

let fParity (x: int) (y: int) (z: int) : int =
    if 2 * x + 4 * y = 7 then
        prove (z = 999)
        1
    else 0

let fModSum (x: int) (y: int) (z: int) : int =
    require (x % 4 = 0 && y % 4 = 0 && z = x + y)
    prove (z % 4 = 0)
    0

let fModSumLet (x: int) (y: int) : int =
    require (0 <= x && x <= 1000000 && 0 <= y && y <= 1000000 && x % 4 = 0 && y % 4 = 0)
    let z = x + y
    prove (z % 4 = 0)
    0
"@

    # 4. Disequality squeeze (`lo <= x && x <= lo + 2 && x <> lo && x <> lo + 2 => x = lo + 1`)
    Test-PassZeroSat "t8_cutsat_disequality_squeeze" @"
module T8CutSatNeq

let fSqueeze (lo: int) (x: int) : int =
    require (lo <= x && x <= lo + 2 && x <> lo && x <> lo + 2)
    prove (x = lo + 1)
    0

let fParitySqueeze (x: int) (z: int) : int =
    if 2 * x >= 5 && 2 * x <= 7 && x <> 3 then
        prove (z = 999)
        1
    else 0
"@

    # 5. Negative: 14-variable satisfiable system MUST reject `CCS8483`
    Test-FailClosed "t8_neg_cutsat_satisfiable_14_vars" @"
module T8NegSat14

let f (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) (x5: int) (x6: int)
      (x7: int) (x8: int) (x9: int) (x10: int) (x11: int) (x12: int) (x13: int) : int =
    require (x0 >= 0 && x1 >= 0 && x2 >= 0 && x3 >= 0 && x4 >= 0 && x5 >= 0 && x6 >= 0 &&
             x7 >= 0 && x8 >= 0 && x9 >= 0 && x10 >= 0 && x11 >= 0 && x12 >= 0 && x13 >= 0 &&
             x1 >= 2 * x0 + 1 && x2 >= x1 + 2 && x3 >= x2 + 2 && x4 >= x3 + 2 &&
             x5 >= x4 + 2 && x6 >= x5 + 2 && x7 >= x6 + 2 && x8 >= x7 + 2 &&
             x9 >= x8 + 2 && x10 >= x9 + 2 && x11 >= x10 + 2 && x12 >= x11 + 2 &&
             x13 >= x12 + 2 && x13 <= 100)
    prove (x0 <= 36)
    0
"@ "CCS8483"

    # 6. Negative: large coefficients near PK_SAFE_LIM MUST fail closed (`CCS8483`), never wrap
    Test-FailClosed "t8_neg_cutsat_coeff_overflow_fail_closed" @"
module T8NegOvf

let f (x: int) (y: int) : int =
    require (1000000000 * x + y <= 1000000000 && y >= 0)
    prove (x <= 0)
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 3 Task 8 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
