param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef-dev.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("t12_fold_t8_r2g_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

try {
    # 1. Exact bit-for-bit parity: --jobs 4 vs --jobs 1 on Composer.fidproj!
    $o1 = & $ClefExe compile C:\wk\ClefWorkspace\Composer\src\Composer.fidproj --check-only --analysis --timings --no-cache --jobs 1 2>&1 | Out-String
    $e1 = $LASTEXITCODE
    $o4 = & $ClefExe compile C:\wk\ClefWorkspace\Composer\src\Composer.fidproj --check-only --analysis --timings --no-cache --jobs 4 2>&1 | Out-String
    $e4 = $LASTEXITCODE

    $a1 = [regex]::Replace(([regex]::Match($o1, 'obligations:\s*\d+/\d+\s+discharged.*sat:\s*\d+')).Value, '\|\s*cache:\s*\d+\s+hits\s*', '')
    $a4 = [regex]::Replace(([regex]::Match($o4, 'obligations:\s*\d+/\d+\s+discharged.*sat:\s*\d+')).Value, '\|\s*cache:\s*\d+\s+hits\s*', '')
    if ($e1 -eq 0 -and $e4 -eq 0 -and $a1.Length -gt 0 -and $a1 -eq $a4 -and ($o4 -match 'sat:\s*0\b')) {
        Write-Host "[PASS] t8_jobs4_matches_jobs1_bit_for_bit ($a4)"
        $passed++
    } else {
        Write-Host "[FAIL] t8_jobs4_matches_jobs1_bit_for_bit (e1=$e1 e4=$e4)"
        Write-Host "  jobs1: $a1"
        Write-Host "  jobs4: $a4"
        if ($e4 -ne 0) { Write-Host $o4 }
        $failed++
    }

    # 2. Negative test: error in shard function #7 propagates deterministically under --jobs 4!
    $badSrc = Join-Path $tmpDir "t8_neg_shard_err.clef"
    [System.IO.File]::WriteAllText($badSrc, @"
module T8NegShardErr
let f0 (x: int) : int = require (x >= 0); prove (x >= 0); x
let f1 (x: int) : int = require (x >= 0); prove (x >= 0); x
let f2 (x: int) : int = require (x >= 0); prove (x >= 0); x
let f3 (x: int) : int = require (x >= 0); prove (x >= 0); x
let f4 (x: int) : int = require (x >= 0); prove (x >= 0); x
let f5 (x: int) : int = require (x >= 0); prove (x >= 0); x
let f6 (x: int) : int = require (x >= 0); prove (x >= 0); x
let f7 (x: int) : int = require (x >= 0); prove (x < 0); x
let f8 (x: int) : int = require (x >= 0); prove (x >= 0); x
"@, [System.Text.UTF8Encoding]::new($false))
    $b1 = & $ClefExe compile $badSrc --check-only --analysis --no-cache --jobs 1 2>&1 | Out-String
    $be1 = $LASTEXITCODE
    $b4 = & $ClefExe compile $badSrc --check-only --analysis --no-cache --jobs 4 2>&1 | Out-String
    $be4 = $LASTEXITCODE
    if ($be1 -ne 0 -and $be4 -ne 0 -and ($b1 -match 'CCS8482') -and ($b4 -match 'CCS8482')) {
        Write-Host "[PASS] t8_neg_shard_error_propagates_deterministically (CCS8482)"
        $passed++
    } else {
        Write-Host "[FAIL] t8_neg_shard_error_propagates_deterministically (be1=$be1 be4=$be4)"
        Write-Host $b4
        $failed++
    }

    # 3. Cold wall speedup measurement: median-of-3 --jobs 4 vs --jobs 1 on Composer.fidproj!
    $w1List = New-Object System.Collections.Generic.List[long]
    $w4List = New-Object System.Collections.Generic.List[long]
    for ($r = 0; $r -lt 3; $r++) {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        & $ClefExe compile C:\wk\ClefWorkspace\Composer\src\Composer.fidproj --check-only --analysis --no-cache --jobs 1 | Out-Null
        $sw.Stop()
        $w1List.Add($sw.ElapsedMilliseconds)
        $sw2 = [System.Diagnostics.Stopwatch]::StartNew()
        & $ClefExe compile C:\wk\ClefWorkspace\Composer\src\Composer.fidproj --check-only --analysis --no-cache --jobs 4 | Out-Null
        $sw2.Stop()
        $w4List.Add($sw2.ElapsedMilliseconds)
    }
    $med1 = ($w1List | Sort-Object)[1]
    $med4 = ($w4List | Sort-Object)[1]
    $savedPct = [math]::Round((($med1 - $med4) * 100.0) / $med1, 1)
    Write-Host "  Wall med3: jobs=1 ${med1}ms vs jobs=4 ${med4}ms (saved ${savedPct}%)"
    if ($med4 -lt $med1 -and $savedPct -ge 30.0) {
        Write-Host "[PASS] t8_jobs4_wall_speedup_check (${savedPct}% >= 30%)"
        $passed++
    } else {
        Write-Host "[FAIL] t8_jobs4_wall_speedup_check (saved ${savedPct}%, expected >= 30%)"
        $failed++
    }

    Write-Host ""
    Write-Host "Tier 1/2 Task 8 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
