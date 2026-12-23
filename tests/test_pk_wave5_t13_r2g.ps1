param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave5_t13_r2g_" + [System.Guid]::NewGuid().ToString("N"))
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
    $hasCode = ($r.Output -match "(?m)^error\[$expectedCode\]")
    if ($r.ExitCode -eq 1 -and $hasCode -and $r.Output -match 'sat:\s*0\b') {
        Write-Host "[PASS] $name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected non-zero + $expectedCode, got exit=$($r.ExitCode))"
        Write-Host $r.Output
        $script:failed++
    }
}

try {
    # 1. Nonlinear degree-<=3 Groebner ideal membership (grevlex + Gebauer-Moller S-polynomials!)
    Test-PassZeroSat "t13_groebner_nonlinear_ideal" @"
module T13GroebnerNl

let testNl (x: int) (y: int) (z: int) (a: int) (b: int) (c: int) : int =
    require (x * y = 1 && y * z = 1 && a * a + b * b = c * c)
    prove (x = z)
    prove ((a + b) * (a + b) - 2 * a * b = c * c)
    0
"@

    # 2. Inhomogeneous bivariate float quadratic Schur complement (`4*a*P = (2*a*x + b*y + d)^2 + A2*y^2 + B2*y + C2`)
    # Opposite finite inputs of magnitude 1e200 produce infinity plus negative infinity.
    # Both comparison orientations need a bounded binary64 error proof.
    Test-FailClosed "t13_float_quad_unbounded_schur" @"
module T13UnboundedSchur
let testSchur (x: float) (y: float) : int =
    prove (x * x + y * y + x * y - 2.0 * x - 2.0 * y + 2.0 >= 0.0)
    prove (0.0 <= x * x + y * y + x * y - 2.0 * x - 2.0 * y + 2.0)
    0
"@ "CCS8483"
    Test-PassZeroSat "t13_float_quad_inhomogeneous_schur" @"
module T13FloatSchur

let testSchur (x: float) (y: float) : int =
    require (0.0 <= x && x <= 1.0 && 0.0 <= y && y <= 1.0)
    prove (x * x + y * y + x * y - 2.0 * x - 2.0 * y + 2.0 >= 0.0)
    prove (0.0 <= x * x + y * y + x * y - 2.0 * x - 2.0 * y + 2.0)
    0
"@

    # 3. Correlated 1st-order affine FloatGappa cancellation: `((x + 0.1) + y) - (x + 0.1)` cancels `x + 0.1` rounding error!
    Test-PassZeroSat "t13_float_gappa_affine_cancellation" @"
module T13AffineGappa

let testAffine (x: float) (y: float) : int =
    require (0.0 <= x && x <= 1.0 && 0.0 <= y && y <= 1.0)
    prove (abs ((((x + 0.1) + y) - (x + 0.1)) - y) <= 7.0e-16)
    0
"@

    # 4. Negative: non-member of nonlinear ideal MUST fail closed (`CCS8483`)
    Test-FailClosed "t13_neg_groebner_nonmember" @"
module T13NegGroebner

let bad (x: int) (y: int) (z: int) : int =
    require (x * y = 1 && y * z = 1)
    prove (x = z + 1)
    0
"@ "CCS8483"

    # 5. Negative: overly tight float error bound MUST reject (`CCS8483`)
    Test-FailClosed "t13_neg_affine_quad_cross_term_sound" @"
module T13NegAffine

let bad (x: float) (y: float) : int =
    require (0.0 <= x && x <= 1.0 && 0.0 <= y && y <= 1.0)
    prove (abs (((x + 0.1) * (y + 0.1)) - (x * y + 0.1 * x + 0.1 * y + 0.01)) <= 1.0e-17)
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 5 Task 13 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
