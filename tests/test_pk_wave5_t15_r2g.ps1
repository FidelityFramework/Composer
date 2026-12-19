param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave5_t15_r2g_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Invoke-ClefAudit([string]$name, [string]$code) {
    $srcPath = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($srcPath, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $srcPath --check-only --analysis --no-cache --audit-proofs 2>&1 | Out-String
    $ec = $LASTEXITCODE
    return @{ ExitCode = $ec; Output = $out }
}

try {
    # 1. Mixed E-graph congruence + Octagon negative-cycle contradiction + LIA/CutSAT + CDCL(T) under `--audit-proofs`
    $mixed = @"
module T15AuditAllTheories

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x
let g (x: int) : int = if x > 0 then x + 7 else 7 - x

let testCongruence (a: int) (b: int) (c: int) : int =
    require (a = b && b = c)
    prove (g (f a) = g (f c))
    0

let testOctagonNegCycle (x: int) (y: int) (z: int) : int =
    require (x <= y - 1 && y <= z - 1 && z <= x - 1)
    prove (x = x + 1)
    0

let testLiaUnsat (a: int) (b: int) (c: int) : int =
    require (a + b >= 10 && b + c >= 10 && a + c >= 10 && a + b + c <= 14)
    prove (a = 999)
    0

let testCdclT (a: int) (b: int) (c: int) (d: int) (e: int) (k: int) (m: int) : int =
    require (a <= b && b <= c && c <= d && d <= e && e <= k && k <= m)
    prove (not (a > m) && (a <= b || b > c) && (b <= c || c > d) && (c <= d || d > e) && (d <= e || e > k) && (e <= k || k > m) && (a <= m || a > m))
    0
"@
    $vacuous = Invoke-ClefAudit "t15_vacuous_audit" $mixed
    if ($vacuous.ExitCode -ne 1 -or ([regex]::Matches($vacuous.Output, 'error\[CLEF1002\]')).Count -ne 2 -or
        $vacuous.Output -notmatch 'audited:\s*([3-9]|\d{2,}),\s*failed:\s*0\b' -or $vacuous.Output -notmatch 'sat:\s*0\b') {
        throw "Expected two vacuity refusals and successful witness checks. $($vacuous.Output)"
    }
    $live = $mixed.Replace(" && z <= x - 1", "").Replace("x = x + 1", "x < z").Replace(" && a + b + c <= 14", "").Replace("a = 999", "a + b + c >= 15")
    $r1 = Invoke-ClefAudit "t15_audit_all_theories" $live
    $satZero1 = ($r1.Output -match 'sat:\s*0\b')
    $audited1 = -1
    $auditFail1 = -1
    if ($r1.Output -match 'audited:\s*(\d+),\s*failed:\s*(\d+)') {
        $audited1 = [int]$Matches[1]
        $auditFail1 = [int]$Matches[2]
    }
    if ($r1.ExitCode -eq 0 -and $satZero1 -and $audited1 -ge 3 -and $auditFail1 -eq 0) {
        Write-Host "[PASS] t15_audit_all_theories (audited=$audited1, failed=$auditFail1)"
        $passed++
    } else {
        Write-Host "[FAIL] t15_audit_all_theories (exit=$($r1.ExitCode), satZero=$satZero1, audited=$audited1, failed=$auditFail1)"
        Write-Host $r1.Output
        $failed++
    }

    # 2. Zero-overhead default mode: omitting `--audit-proofs` MUST NOT print `audited:`
    $srcPath2 = Join-Path $tmpDir "t15_no_audit_flag.clef"
    [System.IO.File]::WriteAllText($srcPath2, @"
module T15NoAuditFlag
let f (x: int) : int = if x > 0 then x + 1 else 1 - x
let ok (a: int) (b: int) : int =
    require (a = b)
    prove (f a = f b)
    0
"@, [System.Text.UTF8Encoding]::new($false))
    $out2 = & $ClefExe compile $srcPath2 --check-only --analysis --no-cache 2>&1 | Out-String
    $ec2 = $LASTEXITCODE
    if ($ec2 -eq 0 -and ($out2 -match 'sat:\s*0\b') -and -not ($out2 -match 'audited:')) {
        Write-Host "[PASS] t15_default_mode_zero_audit_output"
        $passed++
    } else {
        Write-Host "[FAIL] t15_default_mode_zero_audit_output (exit=$ec2)"
        Write-Host $out2
        $failed++
    }

    # 3. Full self-hosted Composer.fidproj passes `--audit-proofs` with `audited > 0`, `failed: 0`, `sat: 0`
    $out3 = & $ClefExe compile C:\wk\ClefWorkspace\Composer\src\Composer.fidproj --check-only --analysis --no-cache --audit-proofs 2>&1 | Out-String
    $ec3 = $LASTEXITCODE
    $satZero3 = ($out3 -match 'sat:\s*0\b')
    $audited3 = -1
    $auditFail3 = -1
    if ($out3 -match 'audited:\s*(\d+),\s*failed:\s*(\d+)') {
        $audited3 = [int]$Matches[1]
        $auditFail3 = [int]$Matches[2]
    }
    if ($ec3 -eq 0 -and $satZero3 -and $audited3 -gt 0 -and $auditFail3 -eq 0) {
        Write-Host "[PASS] t15_audit_selfhost_composer (audited=$audited3, failed=$auditFail3)"
        $passed++
    } else {
        Write-Host "[FAIL] t15_audit_selfhost_composer (exit=$ec3, satZero=$satZero3, audited=$audited3, failed=$auditFail3)"
        Write-Host $out3
        $failed++
    }

    Write-Host ""
    Write-Host "Wave 5 Task 15 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
