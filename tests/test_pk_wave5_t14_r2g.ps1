param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave5_t14_r2g_" + [System.Guid]::NewGuid().ToString("N"))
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

try {
    # 1. Proved-only unsat-core theorem cache reuse across extra bounds/disequalities on the SAME connected variables!
    $r1 = Invoke-ClefCheck "t14_unsat_core_cache_reuse" @"
module T14UnsatCoreCache

let fnA (x: int) (y: int) (z: int) : int =
    require (x <= y && y <= z && x >= -100000 && z <= 100000)
    prove (x + 1 <= z + 1)
    0

let fnB (a: int) (b: int) (c: int) : int =
    require (a <= b && b <= c && a >= 0 && c <= 100 && a <> 5 && b <> 7)
    prove (a + 1 <= c + 1)
    0
"@
    $satZero1 = ($r1.Output -match 'sat:\s*0\b')
    $hits1 = 0
    if ($r1.Output -match 'cache:\s*(\d+)\s*hits') { $hits1 = [int]$Matches[1] }
    if ($r1.ExitCode -eq 0 -and $satZero1 -and $hits1 -ge 1) {
        Write-Host "[PASS] t14_unsat_core_cache_reuse (cache hits=$hits1)"
        $passed++
    } else {
        Write-Host "[FAIL] t14_unsat_core_cache_reuse (exit=$($r1.ExitCode), satZero=$satZero1, hits=$hits1)"
        Write-Host $r1.Output
        $failed++
    }

    # @spec-test: rule.saturation.identity@0239, rule.saturation.dependencies@0239
    # None of these changes may inherit the proved order from the first function.
    foreach ($test in @(
        @("missing", "a <= b", "a + 1 <= c + 1"),
        @("reversed", "a <= b && c <= b", "a + 1 <= c + 1"),
        @("weaker", "a <= b && b <= c + 1", "a + 1 <= c + 1"),
        @("offset", "a <= b && b <= c", "a + 2 <= c + 1"),
        @("strict", "a <= b && b <= c", "a + 1 < c + 1")
    )) {
        $name = "t14_order_" + $test[0]
        $result = Invoke-ClefCheck $name @"
module T14Order
let fnA (x: int) (y: int) (z: int) : int =
    require (x <= y && y <= z && x >= -100000 && z <= 100000)
    prove (x + 1 <= z + 1)
    0
let fnB (a: int) (b: int) (c: int) : int =
    require ($($test[1]) && a >= 0 && c <= 100)
    prove ($($test[2]))
    0
"@
        $expected = if ($test[0] -in "missing", "reversed") { "ContractUnsettled" } else { "ContractFalsifiable" }
        if ($result.ExitCode -ne 0 -and $result.Output.Contains("error[CCS8483] [$expected]") -and
            $result.Output.Contains("3/4 proved") -and $result.Output.Contains("sat: 0")) {
            Write-Host "[PASS] $name"
            $passed++
        } else {
            Write-Host "[FAIL] $name $($result.Output)"
            $failed++
        }
    }

    # 2. Interval-only unsat-core reuse when fnB adds relational edges on the same variable
    $r2 = Invoke-ClefCheck "t14_interval_core_cache_reuse" @"
module T14IvCoreCache

let fnA (x: int) : int =
    require (0 <= x && x <= 10)
    prove (x + 2 <= 12)
    0

let fnB (a: int) (b: int) (c: int) : int =
    require (0 <= a && a <= 10 && a <= b && b <= c && c <= 100)
    prove (a + 2 <= 12)
    0
"@
    $satZero2 = ($r2.Output -match 'sat:\s*0\b')
    $hits2 = 0
    if ($r2.Output -match 'cache:\s*(\d+)\s*hits') { $hits2 = [int]$Matches[1] }
    if ($r2.ExitCode -eq 0 -and $satZero2 -and $hits2 -ge 1) {
        Write-Host "[PASS] t14_interval_core_cache_reuse (cache hits=$hits2)"
        $passed++
    } else {
        Write-Host "[FAIL] t14_interval_core_cache_reuse (exit=$($r2.ExitCode), satZero=$satZero2, hits=$hits2)"
        Write-Host $r2.Output
        $failed++
    }

    # 3. Review Focus #3b: `Refuted` in fnA MUST NEVER be replayed via core cache in fnB with stronger premises!
    $r3 = Invoke-ClefCheck "t14_neg_refuted_never_replayed_under_stronger_premises" @"
module T14RefutedNoReplay

let fnA (x: int) (y: int) : int =
    require (x <= y && y <= 10 && x >= 8)
    let r = if x + 1 <= 6 then 1 else 2
    r

let fnB (a: int) (b: int) : int =
    require (a <= b && b <= 10 && a <= 4 && a >= 0)
    prove (a + 1 <= 6)
    0
"@
    $satZero3 = ($r3.Output -match 'sat:\s*0\b')
    if ($r3.ExitCode -eq 0 -and $satZero3) {
        Write-Host "[PASS] t14_neg_refuted_never_replayed_under_stronger_premises"
        $passed++
    } else {
        Write-Host "[FAIL] t14_neg_refuted_never_replayed_under_stronger_premises (exit=$($r3.ExitCode), satZero=$satZero3)"
        Write-Host $r3.Output
        $failed++
    }

    # 4. Deep congruence proof-forest chain & branch rollback safety
    $r4 = Invoke-ClefCheck "t14_congruence_proof_forest_deep_chain" @"
module T14ProofForest

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x
let g (x: int) : int = if x > 0 then x + 3 else 3 - x

let ok (a0: int) (a1: int) (a2: int) (a3: int) (a4: int) (a5: int) (cond: bool) : int =
    require (a0 = a1 && a1 = a2 && a2 = a3 && a3 = a4 && a4 = a5)
    let u = if cond then (if f a0 = f a5 then 1 else 0) else 2
    prove (g (f a0) = g (f a5))
    u
"@
    $satZero4 = ($r4.Output -match 'sat:\s*0\b')
    if ($r4.ExitCode -eq 0 -and $satZero4) {
        Write-Host "[PASS] t14_congruence_proof_forest_deep_chain"
        $passed++
    } else {
        Write-Host "[FAIL] t14_congruence_proof_forest_deep_chain (exit=$($r4.ExitCode), satZero=$satZero4)"
        Write-Host $r4.Output
        $failed++
    }

    Write-Host ""
    Write-Host "Wave 5 Task 14 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
