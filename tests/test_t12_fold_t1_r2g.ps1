param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef-dev.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("t12_fold_t1_r2g_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Invoke-ClefFold([string]$name, [string]$code, [int]$mask = 1) {
    $srcPath = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($srcPath, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $srcPath --check-only --analysis --no-cache --fold-mask $mask 2>&1 | Out-String
    return @{ ExitCode = $LASTEXITCODE; Output = $out }
}

try {
    # 1. Deeply nested arithmetic expression (no depth-slot aliasing in ArithStk!)
    $r1 = Invoke-ClefFold "t1_deep_nested_arith" @"
module T1DeepArith
let ok (a: int) (b: int) (c: int) (d: int) (arr: int array) : int =
    require (0 <= a && a <= 5 && 0 <= b && b <= 5 && 1 <= c && c <= 4 && 0 <= d && d <= 3 && arr.Length >= 100)
    let v1 = ((a + b) + (c + d)) - (0 - (a + 1))
    let v2 = ((a * 2 + b) + (c * 3 + d)) + (a + (b + (c + d)))
    prove (1 <= v1 && v1 <= 23 && 4 <= v2 && v2 <= 50)
    let x = arr.[v1] + arr.[v2]
    x
"@ 1
    if ($r1.ExitCode -eq 0 -and ($r1.Output -match 'sat:\s*0\b')) {
        Write-Host "[PASS] t1_deep_nested_arith"
        $passed++
    } else {
        Write-Host "[FAIL] t1_deep_nested_arith (exit=$($r1.ExitCode))"
        Write-Host $r1.Output
        $failed++
    }

    # 2. Multi-function Arena.reset isolation (no cross-function corruption, both positive & negative)
    $r2 = Invoke-ClefFold "t1_multi_fn_arena_reset" @"
module T1ArenaReset
let f1 (a: int array) (i: int) : int =
    require (a.Length >= 16 && 0 <= i && i < 16)
    a.[i]
let f2 (a: int array) (i: int) (j: int) : int =
    require (a.Length >= 32 && 0 <= i && i < 16 && 0 <= j && j < 16)
    a.[i + j]
let f3 (x: int) (y: int) : int =
    require (0 <= x && x <= 1 && 0 <= y && y <= 1 && x <> y)
    prove (x + y = 1)
    x + y
let f4 (a: int array) (k: int) : int =
    require (a.Length >= 32 && 0 <= k && k < 15)
    let u = f1 a k
    let v = f2 a k (k + 1)
    u + v
"@ 1
    if ($r2.ExitCode -eq 0 -and ($r2.Output -match 'sat:\s*0\b')) {
        Write-Host "[PASS] t1_multi_fn_arena_reset"
        $passed++
    } else {
        Write-Host "[FAIL] t1_multi_fn_arena_reset (exit=$($r2.ExitCode))"
        Write-Host $r2.Output
        $failed++
    }

    # 2b. Negative diagnostic check: OOB index MUST still trigger CCS8350 under mask=1
    $rNeg = Invoke-ClefFold "t1_neg_oob" @"
module T1NegOob
let bad (a: int array) (i: int) : int =
    require (a.Length = 10 && i = 10)
    a.[i]
"@ 1
    if ($rNeg.ExitCode -ne 0 -and ($rNeg.Output -match 'CCS8350')) {
        Write-Host "[PASS] t1_neg_oob (CCS8350)"
        $passed++
    } else {
        Write-Host "[FAIL] t1_neg_oob (expected CCS8350, exit=$($rNeg.ExitCode))"
        Write-Host $rNeg.Output
        $failed++
    }

    # 3. Real Cold RSS reduction on Composer.fidproj: mask=1 MUST beat mask=0 by >= 150 MB!
    $abOut = & C:\wk\ClefWorkspace\Composer\tests\bench_tier12_ablation.ps1 -ClefExe $ClefExe -Masks @(0, 1) -Runs 1 -SkipAudit *>&1 | Out-String
    $rssDrop = 0.0
    if ($abOut -match 'RSS\s+([+-]?[\d,]+(?:\.\d+)?)\s*MB') {
        $rssDrop = -([double]($Matches[1] -replace ',', ''))
    }
    if ($LASTEXITCODE -eq 0 -and $rssDrop -ge 150.0) {
        Write-Host "[PASS] t1_composer_cold_rss_drop (saved $rssDrop MB)"
        $passed++
    } else {
        Write-Host "[FAIL] t1_composer_cold_rss_drop (expected >= 150 MB RSS drop, got $rssDrop MB)"
        Write-Host $abOut
        $failed++
    }

    Write-Host ""
    Write-Host "Tier 1/2 Task 1 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
