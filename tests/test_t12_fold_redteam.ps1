param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef-dev.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("t12_fold_redteam_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Run-Check([string]$Name, [string]$File, [string[]]$ExtraArgs, [bool]$ExpectPass, [string]$MustMatch = "") {
    $args = @("compile", $File, "--check-only", "--analysis", "--no-cache") + $ExtraArgs
    $out = & $ClefExe @args 2>&1 | Out-String
    $ec = $LASTEXITCODE
    $ok = if ($ExpectPass) { ($ec -eq 0) -and ($out -match 'sat:\s*0\b') } else { $ec -ne 0 }
    if ($ok -and $MustMatch.Length -gt 0) {
        $ok = ($out -match $MustMatch)
    }
    if ($ok) {
        Write-Host "[PASS] $Name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $Name (exit=$ec, expectPass=$ExpectPass)"
        Write-Host $out
        $script:failed++
    }
    return $out
}

try {
    # 1. Deep arithmetic + loop mutation + CutSat depth-2 Neq split isolation (positive & negative)
    $rt1 = Join-Path $tmpDir "rt1_arith_cutsat.clef"
    [System.IO.File]::WriteAllText($rt1, @"
module Rt1ArithCutSat

let deepArithLoop (n: int) (a: int) (b: int) : int =
    require (0 <= n && n <= 100 && 0 <= a && a <= 1 && 0 <= b && b <= 1 && a <> b)
    ensure fun r -> r >= 0 && r <= 201
    prove (a + b = 1)
    let mutable acc = a + b
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n && 1 <= acc && acc <= 1 + 2 * i)
        decreases (n - i)
        acc <- acc + 2
        i <- i + 1
    prove (acc >= 1 && acc <= 201)
    acc
"@, [System.Text.UTF8Encoding]::new($false))
    $null = Run-Check "rt1_pos_deep_arith_loop_cutsat_mask255_audit" $rt1 @("--fold-mask", "255", "--audit-proofs") $true "failed:\s*0"

    $rt1Neg = Join-Path $tmpDir "rt1_arith_cutsat_neg.clef"
    [System.IO.File]::WriteAllText($rt1Neg, @"
module Rt1ArithCutSatNeg

let badSplit (a: int) (b: int) : int =
    require (0 <= a && a <= 1 && 0 <= b && b <= 1 && a <> b)
    prove (a + b = 2)
    a + b
"@, [System.Text.UTF8Encoding]::new($false))
    $null = Run-Check "rt1_neg_cutsat_refutes_false_sum" $rt1Neg @("--fold-mask", "255") $false "CCS8482"

    # 2. Leaf-first conjunction folding + short-circuit division + ex-falso isolation
    $rt2 = Join-Path $tmpDir "rt2_leaf_conj_sc.clef"
    [System.IO.File]::WriteAllText($rt2, @"
module Rt2LeafConjSc

let safeDivConj (x: int) (y: int) : int =
    require (1 <= x && x <= 10 && 0 <= y && y <= 100)
    prove (x <> 0 && 100 / x >= 0 && y >= 0 && y <= 100)
    if x < 0 then
        // Unreachable ex-falso branch must NOT leak out of branch!
        prove (1 = 2)
        0
    else
        prove (x >= 1 && 100 / x >= 0)
        100 / x + y
"@, [System.Text.UTF8Encoding]::new($false))
    $null = Run-Check "rt2_pos_short_circuit_div_and_ex_falso_scoped" $rt2 @("--fold-mask", "255", "--audit-proofs") $true "failed:\s*0"

    $rt2Neg = Join-Path $tmpDir "rt2_leaf_conj_div0_neg.clef"
    [System.IO.File]::WriteAllText($rt2Neg, @"
module Rt2LeafConjDiv0Neg

let unsafeDivOrder (x: int) : int =
    require (0 <= x && x <= 10)
    // Division occurs BEFORE x <> 0 guard -> MUST fail closed!
    prove (100 / x >= 0 && x <> 0)
    x
"@, [System.Text.UTF8Encoding]::new($false))
    $null = Run-Check "rt2_neg_div_before_guard_fails_closed" $rt2Neg @("--fold-mask", "255") $false "CCS848[23]|CCS84[0-9]{2}"

    # 3. 4-orientation symmetry (<, <=, >, >=, =, <>) under leaf-conj sweeper & ArithStk (Cardinal Sin #9)
    $rt3 = Join-Path $tmpDir "rt3_symmetry.clef"
    [System.IO.File]::WriteAllText($rt3, @"
module Rt3Symmetry

let symCheck (x: int) (y: int) (lo: int) (hi: int) : int =
    require (lo <= x && x < hi && hi <= 1000 && 0 <= lo && y = x + 1)
    prove (x >= lo && hi > x && 1000 >= hi && lo >= 0 && x + 1 = y && y <> x && x <> y && y > x && x < y)
    prove (lo <= y && y <= 1000 && 1000 >= y && y >= lo)
    x + y
"@, [System.Text.UTF8Encoding]::new($false))
    $null = Run-Check "rt3_pos_4_orientation_symmetry" $rt3 @("--fold-mask", "255", "--audit-proofs") $true "failed:\s*0"

    # 4. 100-function Arena.reset + proof-audit stress test (zero stale arena state / cross-fn leakage)
    $sb = New-Object System.Text.StringBuilder
    $null = $sb.AppendLine("module Rt4Arena100")
    for ($i = 0; $i -lt 100; $i++) {
        $lo = $i
        $hi = $i + 50
        $null = $sb.AppendLine(@"
let fn_$i (a: int) (b: int) : int =
    require ($lo <= a && a <= $hi && 0 <= b && b <= 20)
    ensure fun r -> r >= $lo && r <= ($hi + 20)
    let mutable s = a
    let mutable k = 0
    while k < b do
        invariant (0 <= k && k <= b && s = a + k)
        decreases (b - k)
        s <- s + 1
        k <- k + 1
    prove (s >= $lo && s <= ($hi + 20))
    s
"@)
    }
    $rt4 = Join-Path $tmpDir "rt4_arena100.clef"
    [System.IO.File]::WriteAllText($rt4, $sb.ToString(), [System.Text.UTF8Encoding]::new($false))
    $o4_1 = Run-Check "rt4_pos_100fn_arena_reset_jobs1_audit" $rt4 @("--fold-mask", "255", "--audit-proofs", "--jobs", "1") $true "failed:\s*0"
    $o4_4 = Run-Check "rt4_pos_100fn_arena_reset_jobs4_audit" $rt4 @("--fold-mask", "255", "--audit-proofs", "--jobs", "4") $true "failed:\s*0"
    $m4_1 = [regex]::Replace(([regex]::Match($o4_1, 'obligations:\s*\d+/\d+\s+discharged.*sat:\s*\d+')).Value, '\|\s*cache:\s*\d+\s+hits\s*', '')
    $m4_4 = [regex]::Replace(([regex]::Match($o4_4, 'obligations:\s*\d+/\d+\s+discharged.*sat:\s*\d+')).Value, '\|\s*cache:\s*\d+\s+hits\s*', '')
    if ($m4_1.Length -gt 0 -and $m4_1 -eq $m4_4) {
        Write-Host "[PASS] rt4_pos_100fn_jobs4_matches_jobs1_exact"
        $passed++
    } else {
        Write-Host "[FAIL] rt4_pos_100fn_jobs4_matches_jobs1_exact"
        Write-Host "  j1: $m4_1"
        Write-Host "  j4: $m4_4"
        $failed++
    }

    # 5a. Sharded --jobs 4 with DeclProve rewrite lemmas, dynamic check elision, and native binary execution
    $rt5 = Join-Path $tmpDir "rt5_shard_rw_e2e.clef"
    $rt5Exe = Join-Path $tmpDir "rt5_shard_rw_e2e.exe"
    [System.IO.File]::WriteAllText($rt5, @"
module Rt5ShardRwE2e

let doubleVal (x: int) : int = x + x

prove doubleComm (x: int) : unit =
    ensure fun _ -> doubleVal x = x + x
    ()

let f0 (x: int) : int =
    require (0 <= x && x <= 100)
    ensure fun r -> r = x + x
    check (x >= 0) then doubleVal x else 0

let f1 (arr: int array) (i: int) : int =
    if i >= 0 && i < arr.Length then arr.[i] else 0

let f2 (x: int) : int =
    require (1 <= x && x <= 50)
    prove (doubleVal x = x + x && doubleVal x >= 2)
    f0 x

let f3 (arr: int array) : int =
    let mutable sum = 0
    let mutable i = 0
    while i < arr.Length do
        invariant (0 <= i && i <= arr.Length)
        decreases (arr.Length - i)
        sum <- sum + f1 arr i
        i <- i + 1
    sum

let main () : int =
    let a : int array = [| 10; 20; 30 |]
    let s = f3 a
    let d = f2 5
    if s = 60 && d = 10 then 0 else 1
"@, [System.Text.UTF8Encoding]::new($false))
    $o5_1 = Run-Check "rt5a_shard_rw_jobs1" $rt5 @("--fold-mask", "255", "--jobs", "1") $true ""
    $o5_4 = Run-Check "rt5a_shard_rw_jobs4" $rt5 @("--fold-mask", "255", "--jobs", "4") $true ""
    $o5_off = Run-Check "rt5a_shard_mask127_fallback" $rt5 @("--fold-mask", "127", "--jobs", "4") $true ""
    $m5_1 = [regex]::Replace(([regex]::Match($o5_1, 'obligations:\s*\d+/\d+\s+discharged.*sat:\s*\d+')).Value, '\|\s*cache:\s*\d+\s+hits\s*', '')
    $m5_4 = [regex]::Replace(([regex]::Match($o5_4, 'obligations:\s*\d+/\d+\s+discharged.*sat:\s*\d+')).Value, '\|\s*cache:\s*\d+\s+hits\s*', '')
    $m5_off = [regex]::Replace(([regex]::Match($o5_off, 'obligations:\s*\d+/\d+\s+discharged.*sat:\s*\d+')).Value, '\|\s*cache:\s*\d+\s+hits\s*', '')
    if ($m5_1.Length -gt 0 -and $m5_1 -eq $m5_4 -and $m5_1 -eq $m5_off) {
        Write-Host "[PASS] rt5a_shard_rw_jobs4_and_mask127_match_jobs1"
        $passed++
    } else {
        Write-Host "[FAIL] rt5a_shard_rw_jobs4_and_mask127_match_jobs1"
        Write-Host "  j1: $m5_1"
        Write-Host "  j4: $m5_4"
        Write-Host "  m127: $m5_off"
        $failed++
    }

    # Build and run native executable compiled under --jobs 4!
    & $ClefExe compile $rt5 -o $rt5Exe --no-cache --jobs 4 2>&1 | Out-Null
    $ecBuild = $LASTEXITCODE
    if ($ecBuild -eq 0 -and (Test-Path $rt5Exe)) {
        & $rt5Exe
        $ecRun = $LASTEXITCODE
        if ($ecRun -eq 0) {
            Write-Host "[PASS] rt5a_native_compile_and_exec_under_jobs4"
            $passed++
        } else {
            Write-Host "[FAIL] rt5a_native_compile_and_exec_under_jobs4 (run exit=$ecRun)"
            $failed++
        }
    } else {
        Write-Host "[FAIL] rt5a_native_compile_and_exec_under_jobs4 (build exit=$ecBuild)"
        $failed++
    }

    # 5b. Multi-shard mixed errors (CCS8482 in shard 1 + CCS8483 in shard 3) both propagate under --jobs 4!
    $rt5Neg = Join-Path $tmpDir "rt5_shard_mixed_errs.clef"
    [System.IO.File]::WriteAllText($rt5Neg, @"
module Rt5ShardMixedErrs
let g0 (x: int) : int = require (x >= 0); prove (x >= 0); x
let g1 (x: int) : int = require (x >= 0); prove (x < 0); x
let g2 (x: int) : int = require (x >= 0); prove (x >= 0); x
let g3 (x: int) (y: int) : int = require (x >= 0); prove (y > 0); x + y
let g4 (x: int) : int = require (x >= 0); prove (x >= 0); x
"@, [System.Text.UTF8Encoding]::new($false))
    $e5_4 = Run-Check "rt5b_neg_multi_shard_ccs8482_and_ccs8483" $rt5Neg @("--fold-mask", "255", "--jobs", "4") $false "CCS8482"
    if ($e5_4 -match 'CCS8483') {
        Write-Host "[PASS] rt5b_neg_both_shards_diagnostics_merged (CCS8482 + CCS8483)"
        $passed++
    } else {
        Write-Host "[FAIL] rt5b_neg_both_shards_diagnostics_merged (missing CCS8483)"
        Write-Host $e5_4
        $failed++
    }

    Write-Host ""
    Write-Host "Tier 1/2 Combined Red-Team Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
