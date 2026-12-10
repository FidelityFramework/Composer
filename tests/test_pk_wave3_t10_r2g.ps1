param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave3_t10_r2g_" + [System.Guid]::NewGuid().ToString("N"))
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
    # 1. 10-atom DPLL(T) formula combining boolean disjunctions with multi-atom LIA/Difference contradictions
    # (exceeds 6-atom truth-table cap, requires online theory conflict learning!)
    Test-PassZeroSat "t10_dpllt_10_atom_lia_disjunction" @"
module T10DplltLia

let f (a: int) (b: int) (c: int) (d: int) (x: int) (y: int) (p: bool) (q: bool) : int =
    // 10 distinct atoms: p, q, a < b, b < c, c < a, a < d, d < c, x + y <= 10, x - y <= 4, x > 7
    prove (
        not (
            (p || (a < b && b < c && c < a)) &&
            (not p || q || (a < d && d < c && c < a)) &&
            (not p || not q || (x + y <= 10 && x - y <= 4 && x > 7))
        )
    )
    0
"@

    # 2. 10-atom DPLL(T) formula requiring EUF congruence closure across disjunctive equalities
    Test-PassZeroSat "t10_dpllt_10_atom_euf_case_split" @"
module T10DplltEuf

let g (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let f (a: int) (b: int) (c: int) (d: int) (p: bool) (q: bool) : int =
    // 9+ distinct atoms combining boolean splits with EUF congruence conflicts
    prove (
        not (
            (p || (a = b && g a <> g b)) &&
            (not p || q || (b = c && g b <> g c)) &&
            (not p || not q || (c = d && a = c && g a <> g d))
        )
    )
    0
"@

    # 3. Negative (Review Focus #4): 10-atom formula where 9 branches are T-UNSAT and 1 branch is T-SAT
    # MUST reject CCS8483 (catches any over-minimized T-conflict clause!)
    Test-FailClosed "t10_neg_dpllt_10_atom_one_sat_branch" @"
module T10NegOneSat

let f (a: int) (b: int) (c: int) (d: int) (x: int) (y: int) (p: bool) (q: bool) : int =
    // When p=T, q=T: x + y <= 10 && x - y <= 4 && x > 6 IS SATISFIABLE (x=7, y=3)!
    prove (
        not (
            (p || (a < b && b < c && c < a)) &&
            (not p || q || (a < d && d < c && c < a)) &&
            (not p || not q || (x + y <= 10 && x - y <= 4 && x > 6))
        )
    )
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 3 Task 10 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
