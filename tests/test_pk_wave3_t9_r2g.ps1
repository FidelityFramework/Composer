param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave3_t9_r2g_" + [System.Guid]::NewGuid().ToString("N"))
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
    # 1. 20-variable boolean tautology (exceeds old 16-atom cap AND 64-decision chronological DPLL!)
    # Classic pigeonhole PHP(4,3) (12 vars) + 8-var implication chain = 20 distinct boolean atoms!
    Test-PassZeroSat "t9_cdcl_20_var_pigeonhole_and_chain" @"
module T9Cdcl20

let f (p00: bool) (p01: bool) (p02: bool)
      (p10: bool) (p11: bool) (p12: bool)
      (p20: bool) (p21: bool) (p22: bool)
      (p30: bool) (p31: bool) (p32: bool)
      (q0: bool) (q1: bool) (q2: bool) (q3: bool)
      (q4: bool) (q5: bool) (q6: bool) (q7: bool) : int =
    // PHP(4,3) negated (every pigeon in a hole && at most one per hole -> UNSAT, so its negation is a TAUTOLOGY!)
    // coupled with an 8-var implication chain (q0 => q1 => ... => q7 => q0 \/ not q0)
    prove (
        not (
            (p00 || p01 || p02) &&
            (p10 || p11 || p12) &&
            (p20 || p21 || p22) &&
            (p30 || p31 || p32) &&
            (not p00 || not p10) && (not p00 || not p20) && (not p00 || not p30) &&
            (not p10 || not p20) && (not p10 || not p30) && (not p20 || not p30) &&
            (not p01 || not p11) && (not p01 || not p21) && (not p01 || not p31) &&
            (not p11 || not p21) && (not p11 || not p31) && (not p21 || not p31) &&
            (not p02 || not p12) && (not p02 || not p22) && (not p02 || not p32) &&
            (not p12 || not p22) && (not p12 || not p32) && (not p22 || not p32) &&
            (not q0 || q1) && (not q1 || q2) && (not q2 || q3) && (not q3 || q4) &&
            (not q4 || q5) && (not q5 || q6) && (not q6 || q7) && (q0 || not q0)
        )
    )
    0
"@

    # 2. Lazy 64-bit truth-table cube masking: 4-atom transitivity disjunction (pairwise probing CANNOT detect 4-atom cycle!)
    Test-PassZeroSat "t9_tt64_lazy_cube_masking" @"
module T9Tt64Lazy

let f (a: int) (b: int) (c: int) (d: int) (e: int) : int =
    prove (a >= b || b >= c || c >= d || d > a)
    prove (not (a < b && b < c && c <= a) && ((d <= e && e <= d) || d < e || e < d))
    0
"@

    # 3. Negative: 20-variable SAT counterexample (drop 1 hole conflict so PHP(4,3) becomes SAT!) -> MUST reject CCS8483!
    Test-FailClosed "t9_neg_cdcl_20_var_sat_counterexample" @"
module T9NegSat20

let f (p00: bool) (p01: bool) (p02: bool)
      (p10: bool) (p11: bool) (p12: bool)
      (p20: bool) (p21: bool) (p22: bool)
      (p30: bool) (p31: bool) (p32: bool)
      (q0: bool) (q1: bool) (q2: bool) (q3: bool)
      (q4: bool) (q5: bool) (q6: bool) (q7: bool) : int =
    // Missing `(not p22 || not p32)` allows p00=T, p11=T, p22=T, p32=T (SAT!), so negation is NOT a tautology!
    prove (
        not (
            (p00 || p01 || p02) &&
            (p10 || p11 || p12) &&
            (p20 || p21 || p22) &&
            (p30 || p31 || p32) &&
            (not p00 || not p10) && (not p00 || not p20) && (not p00 || not p30) &&
            (not p10 || not p20) && (not p10 || not p30) && (not p20 || not p30) &&
            (not p01 || not p11) && (not p01 || not p21) && (not p01 || not p31) &&
            (not p11 || not p21) && (not p11 || not p31) && (not p21 || not p31) &&
            (not p02 || not p12) && (not p02 || not p22) && (not p02 || not p32) &&
            (not p12 || not p22) && (not p12 || not p32) &&
            (not q0 || q1) && (not q1 || q2) && (not q2 || q3) && (not q3 || q4) &&
            (not q4 || q5) && (not q5 || q6) && (not q6 || q7) && (q0 || not q0)
        )
    )
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 3 Task 9 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
