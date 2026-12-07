param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspExe = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_p3b_r2g_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-Proc([string]$Exe, [string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(60000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Parse-Sat([string]$Text) {
    if ($Text -match '\|\s*sat:\s*(\d+)(?:\s*\(mask=(\d+)\))?') {
        $cnt = [int]$matches[1]
        $msk = if ($matches[2]) { [int]$matches[2] } else { 0 }
        return [pscustomobject]@{ Found = $true; Count = $cnt; Mask = $msk }
    }
    return [pscustomobject]@{ Found = $false; Count = -1; Mask = -1 }
}

function Test-PassZeroSat([string]$Name, [string]$Code, [int]$MinCacheHits = -1) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected exit 0, got $($r.ExitCode): $($combined.Trim())")
        Write-Host "[FAIL] $Name (exit=$($r.ExitCode))" -ForegroundColor Red
        return
    }
    $sat = Parse-Sat $combined
    if (-not $sat.Found -or $sat.Count -ne 0 -or $sat.Mask -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected '| sat: 0' (mask=0), got found=$($sat.Found) cnt=$($sat.Count) mask=$($sat.Mask) in: $($combined.Trim())")
        Write-Host "[FAIL] $Name (sat telemetry)" -ForegroundColor Red
        return
    }
    if ($MinCacheHits -ge 0) {
        if ($combined -notmatch 'cache:\s*(\d+)\s*hits' -or [int]$matches[1] -lt $MinCacheHits) {
            $script:fail++
            $failures.Add("$Name :: expected cache hits >= $MinCacheHits in: $($combined.Trim())")
            Write-Host "[FAIL] $Name (cache hits)" -ForegroundColor Red
            return
        }
    }
    $script:pass++
    Write-Host "[PASS] $Name" -ForegroundColor Green
}

function Test-FailClosedWithSat([string]$Name, [string]$Code, [string]$DiagRegex, [int]$ExpectedMaskBit) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        $script:fail++
        $failures.Add("$Name :: SOUNDNESS FAILURE: expected fail-closed rejection ($DiagRegex), got exit 0")
        Write-Host "[FAIL] $Name (unsound pass)" -ForegroundColor Red
        return
    }
    if ($combined -notmatch $DiagRegex) {
        $script:fail++
        $failures.Add("$Name :: expected diagnostic /$DiagRegex/, got: $($combined.Trim())")
        Write-Host "[FAIL] $Name (wrong diag)" -ForegroundColor Red
        return
    }
    $sat = Parse-Sat $combined
    if (-not $sat.Found -or $sat.Count -le 0 -or (($sat.Mask -band $ExpectedMaskBit) -eq 0)) {
        $script:fail++
        $failures.Add("$Name :: expected sat>0 with mask bit $ExpectedMaskBit, got found=$($sat.Found) cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (missing sat telemetry)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name (sat=$($sat.Count), mask=$($sat.Mask))" -ForegroundColor Green
}

# 1. P3B_01: > 256 distinct variables in fEnv (265 vars) -> discharges with sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B01")
[void]$sb.AppendLine("let f (x: int) : int =")
[void]$sb.AppendLine("    require (x >= 10)")
for ($i = 0; $i -lt 265; $i++) {
    [void]$sb.AppendLine("    let v$i = $i + 1")
}
[void]$sb.AppendLine("    prove (v264 = 265 && v0 = 1 && x >= 10)")
[void]$sb.AppendLine("    v264")
Test-PassZeroSat "P3B_01_fenv_gt256_vars_no_sat" $sb.ToString()

# 2. P3B_02: > 64 nonlinear immutable let definitions (80 defs) -> ONLY FE_DEF_MAX >= 128 can expand d79, sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B02")
[void]$sb.AppendLine("let f (x: int) : int =")
[void]$sb.AppendLine("    require (x >= 0 && x <= 100)")
for ($i = 0; $i -lt 80; $i++) {
    [void]$sb.AppendLine("    let d$i = x * x + $i")
}
[void]$sb.AppendLine("    prove (d79 = x * x + 79)")
[void]$sb.AppendLine("    d79")
Test-PassZeroSat "P3B_02_fe_def_gt64_no_sat" $sb.ToString()

# 3. P3B_03: > 64 mutable locals (80 muts) + indirect call -> does NOT overflow FE_MUT_MAX, scalar k preserved!
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B03")
[void]$sb.AppendLine("let f (cb: unit -> unit) : int =")
[void]$sb.AppendLine("    let k = 42")
for ($i = 0; $i -lt 80; $i++) {
    [void]$sb.AppendLine("    let mutable m$i = $i")
}
[void]$sb.AppendLine("    cb ()")
[void]$sb.AppendLine("    prove (k = 42)")
[void]$sb.AppendLine("    k + m79")
Test-PassZeroSat "P3B_03_fe_mut_gt64_no_sat" $sb.ToString()

# 4. P3B_04: > 55 record fields (70 distinct fields via record literals) + indirect call -> does NOT overflow FE_FLD_MAX, scalar k preserved!
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B04")
[void]$sb.AppendLine("type Box = { mutable n: int }")
[void]$sb.AppendLine("let f (cb: unit -> unit) : int =")
[void]$sb.AppendLine("    let k = 7")
for ($i = 0; $i -lt 70; $i++) {
    [void]$sb.AppendLine("    let b$i = { n = $i }")
}
[void]$sb.AppendLine("    cb ()")
[void]$sb.AppendLine("    prove (k = 7)")
[void]$sb.AppendLine("    k + b69.n")
Test-PassZeroSat "P3B_04_fe_fld_gt55_no_sat" $sb.ToString()

# 5. P3B_05: > 32 tracked indexed array elements (45 slots) -> does NOT overflow FE_IDX_MAX, disjoint element preserved!
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B05")
[void]$sb.AppendLine("let f () : int =")
[void]$sb.AppendLine("    let a : int array = Array.zeroCreate 50")
for ($i = 0; $i -lt 45; $i++) {
    [void]$sb.AppendLine("    a.[$i] <- $($i + 1)")
}
[void]$sb.AppendLine("    a.[44] <- 999")
[void]$sb.AppendLine("    prove (a.[0] = 1 && a.[44] = 999)")
[void]$sb.AppendLine("    a.[0]")
Test-PassZeroSat "P3B_05_fe_idx_gt32_no_sat" $sb.ToString()

# 6. P3B_06: > 32 multi-variable linear constraints (42 linEnv rows in preamble) -> LIN_MAX >= 96, sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B06")
[void]$sb.AppendLine("let f (a: int array) (y: int) : int =")
[void]$sb.AppendLine("    require (a.Length >= 50)")
for ($i = 0; $i -lt 42; $i++) {
    [void]$sb.AppendLine("    require (2 * a.[$i] + y >= $($i + 10))")
}
[void]$sb.AppendLine("    prove (2 * a.[41] + y >= 51)")
[void]$sb.AppendLine("    a.[41]")
Test-PassZeroSat "P3B_06_lin_gt32_no_sat" $sb.ToString()

# 7. P3B_07: > 16 quantified facts (22 qFacts) -> QF_MAX >= 48, sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B07")
[void]$sb.AppendLine("let f (a0: int array) (a1: int array) (a2: int array) (a3: int array) (a4: int array) (a5: int array) (a6: int array) (a7: int array) : int =")
[void]$sb.AppendLine("    require (a0.Length >= 4 && a1.Length >= 4 && a2.Length >= 4 && a3.Length >= 4 && a4.Length >= 4 && a5.Length >= 4 && a6.Length >= 4 && a7.Length >= 4)")
for ($i = 0; $i -lt 22; $i++) {
    $ai = $i % 8
    $val = $i + 1
    [void]$sb.AppendLine("    require (for k in 0 .. 3 -> a$ai.[k] >= $val)")
}
[void]$sb.AppendLine("    prove (a5.[2] >= 22)")
[void]$sb.AppendLine("    a5.[2]")
Test-PassZeroSat "P3B_07_qf_gt16_no_sat" $sb.ToString()

# 8. P3B_08: > 63 disequalities (80 neqs) -> NEQ_MAX >= 192, sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B08")
[void]$sb.AppendLine("let f (x: int) : int =")
for ($i = 1; $i -le 80; $i++) {
    [void]$sb.AppendLine("    require (x <> $i)")
}
[void]$sb.AppendLine("    prove (x <> 80 && x <> 1)")
[void]$sb.AppendLine("    x")
Test-PassZeroSat "P3B_08_neq_gt63_no_sat" $sb.ToString()

# 9. P3B_09: > 224 relational pairs (250 pairs in preamble) -> REL_MAX >= 384, sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B09")
[void]$sb.AppendLine("let f (a: int array) (y: int) : int =")
[void]$sb.AppendLine("    require (a.Length >= 260)")
for ($i = 0; $i -lt 250; $i++) {
    [void]$sb.AppendLine("    require (a.[$i] <= y + $i)")
}
[void]$sb.AppendLine("    prove (a.[249] <= y + 249)")
[void]$sb.AppendLine("    a.[249]")
Test-PassZeroSat "P3B_09_rel_gt224_no_sat" $sb.ToString()

# 10. P3B_10: > 256 e-graph nodes (~360 nodes via nonlinear uninterpreted f in preamble) -> EG_CAP = 512, sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B10")
[void]$sb.AppendLine("let f (x: int) : int = x * x + 1")
[void]$sb.AppendLine("let g (a: int) (b: int) (c: int) : int =")
for ($i = 1; $i -le 120; $i++) {
    [void]$sb.AppendLine("    require (f (c + $i) = c + $i)")
}
[void]$sb.AppendLine("    require (a = b)")
[void]$sb.AppendLine("    prove (f a = f b)")
[void]$sb.AppendLine("    f a")
Test-PassZeroSat "P3B_10_egraph_gt256_nodes_no_sat" $sb.ToString()

# 11. P3B_11: Deep nested if/elif chain (34 branches) -> CC_POOL_MAX = 128, sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B11")
[void]$sb.AppendLine("let f (x: int) : int =")
[void]$sb.AppendLine("    ensure fun r -> r >= 0")
[void]$sb.AppendLine("    if x = 0 then 0")
for ($i = 1; $i -le 34; $i++) {
    [void]$sb.AppendLine("    elif x = $i then $i")
}
[void]$sb.AppendLine("    else 99")
Test-PassZeroSat "P3B_11_pool_deep_if_elif_no_sat" $sb.ToString()

# 12. P3B_12: > 512 distinct cached theorems -> THM_CAP = 2048, cache hits > 0, sat: 0
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B12")
for ($i = 0; $i -lt 530; $i++) {
    [void]$sb.AppendLine("prove p$i (x: int) =")
    [void]$sb.AppendLine("    require (x >= $i)")
    [void]$sb.AppendLine("    ensure (x + 1 >= $($i + 1))")
}
[void]$sb.AppendLine("prove p_repeat (x: int) =")
[void]$sb.AppendLine("    require (x >= 529)")
[void]$sb.AppendLine("    ensure (x + 1 >= 530)")
Test-PassZeroSat "P3B_12_thm_store_gt512_no_sat" $sb.ToString() 1

# 13. P3B_13: CLI --analysis prints '| sat: 0' on clean contracted file
Test-PassZeroSat "P3B_13_analysis_telemetry_sat_zero" @"
module P3B13
let idPos (x: int) : int =
    require (x >= 0)
    ensure fun r -> r >= 0
    x
"@

# 14. P3B_14: --diag-format json includes proofTables.satCount & satMask
$src14 = Join-Path $tmpDir "P3B_14.clef"
Set-Content -Path $src14 -NoNewline -Value @"
module P3B14
let idPos (x: int) : int =
    require (x >= 0)
    ensure fun r -> r >= 0
    x
"@
$r14 = Run-Proc $ClefExe @("compile", $src14, "--check-only", "--diag-format", "json")
if ($r14.ExitCode -eq 0 -and $r14.Stdout -match '"proofTables"\s*:\s*\{[^}]*"satCount"\s*:\s*0[^}]*"satMask"\s*:\s*0') {
    $pass++
    Write-Host "[PASS] P3B_14_json_telemetry_sat_zero" -ForegroundColor Green
} else {
    $fail++
    $failures.Add("P3B_14_json_telemetry_sat_zero :: rc=$($r14.ExitCode) out=$($r14.Stdout.Trim())")
    Write-Host "[FAIL] P3B_14_json_telemetry_sat_zero" -ForegroundColor Red
}

# 15. P3B_15: Hard ceiling fEnv (> 512 vars -> 525 vars) fails closed (CCS8483) + SAT_FENV (bit 1)
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B15")
[void]$sb.AppendLine("let f (x: int) : int =")
for ($i = 0; $i -lt 525; $i++) {
    [void]$sb.AppendLine("    let v$i = $i + 1")
}
[void]$sb.AppendLine("    prove (v524 = 525)")
[void]$sb.AppendLine("    v524")
Test-FailClosedWithSat "P3B_15_hard_ceiling_fenv_fail_closed" $sb.ToString() "CCS8483" 1

# 16. P3B_16: Hard ceiling FE_FLD (> 128 fields -> 135 fields) + indirect call fails closed (CCS8483) + SAT_AUX (bit 256)
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B16")
[void]$sb.AppendLine("type Box = { mutable n: int }")
[void]$sb.AppendLine("let f (cb: unit -> unit) : int =")
[void]$sb.AppendLine("    let k = 7")
for ($i = 0; $i -lt 135; $i++) {
    [void]$sb.AppendLine("    let b$i = { n = $i }")
}
[void]$sb.AppendLine("    cb ()")
[void]$sb.AppendLine("    prove (k = 7)")
[void]$sb.AppendLine("    k")
Test-FailClosedWithSat "P3B_16_hard_ceiling_fld_fail_closed" $sb.ToString() "CCS8483" 256

# 17. P3B_17: Hard ceiling LIN_MAX (> 96 linear constraints -> 102 in preamble) fails closed (CCS8483) + SAT_LIN (bit 4)
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B17")
[void]$sb.AppendLine("let f (a: int array) (y: int) : int =")
[void]$sb.AppendLine("    require (a.Length >= 110)")
for ($i = 0; $i -lt 102; $i++) {
    [void]$sb.AppendLine("    require (2 * a.[$i] + y >= $($i + 10))")
}
[void]$sb.AppendLine("    prove (2 * a.[101] + y >= 111)")
[void]$sb.AppendLine("    a.[101]")
Test-FailClosedWithSat "P3B_17_hard_ceiling_lin_fail_closed" $sb.ToString() "CCS8483" 4

# 18. P3B_18: Hard ceiling NEQ_MAX (> 192 disequalities -> 200) fails closed (CCS8483) + SAT_NEQ (bit 16)
$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine("module P3B18")
[void]$sb.AppendLine("let f (x: int) : int =")
for ($i = 1; $i -le 200; $i++) {
    [void]$sb.AppendLine("    require (x <> $i)")
}
[void]$sb.AppendLine("    prove (x <> 200)")
[void]$sb.AppendLine("    x")
Test-FailClosedWithSat "P3B_18_hard_ceiling_neq_fail_closed" $sb.ToString() "CCS8483" 16

# 19. P3B_19: clef-lsp clef/hypergraph exposes satCount, satMask, thmCacheHits, thmCount
if (Test-Path $LspExe) {
    $uri = "file:///p3b_lsp_test.clef"
    $docText = "module P3BLsp\nlet idPos (x: int) : int =\n    require (x >= 0)\n    ensure fun r -> r >= 0\n    x\n"
    $m1 = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"processId":null,"rootUri":null,"capabilities":{}}}'
    $m2 = "{""jsonrpc"":""2.0"",""method"":""textDocument/didOpen"",""params"":{""textDocument"":{""uri"":""$uri"",""languageId"":""clef"",""version"":1,""text"":""$docText""}}}"
    $m3 = "{""jsonrpc"":""2.0"",""id"":2,""method"":""clef/hypergraph"",""params"":{""uri"":""$uri""}}"
    $m4 = '{"jsonrpc":"2.0","id":3,"method":"shutdown","params":null}'
    $m5 = '{"jsonrpc":"2.0","method":"exit","params":null}'
    $payload = ""
    foreach ($m in @($m1, $m2, $m3, $m4, $m5)) {
        $len = [System.Text.Encoding]::UTF8.GetByteCount($m)
        $payload += "Content-Length: $len`r`n`r`n$m"
    }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $LspExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $p.StandardInput.Write($payload)
    $p.StandardInput.Close()
    $outLsp = $p.StandardOutput.ReadToEndAsync()
    $errLsp = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(15000)) { try { $p.Kill() } catch {} }
    $lspText = $outLsp.Result
    if ($lspText -match '"thmCacheHits":\d+' -and $lspText -match '"thmCount":\d+' -and $lspText -match '"satCount":0' -and $lspText -match '"satMask":0') {
        $pass++
        Write-Host "[PASS] P3B_19_lsp_hypergraph_telemetry" -ForegroundColor Green
    } else {
        $fail++
        $failures.Add("P3B_19_lsp_hypergraph_telemetry :: missing sat/thm fields in LSP response: $($lspText.Substring(0, [Math]::Min(600, $lspText.Length)))")
        Write-Host "[FAIL] P3B_19_lsp_hypergraph_telemetry" -ForegroundColor Red
    }
} else {
    $fail++
    $failures.Add("P3B_19_lsp_hypergraph_telemetry :: clef-lsp.exe not found at $LspExe")
    Write-Host "[FAIL] P3B_19_lsp_hypergraph_telemetry (missing exe)" -ForegroundColor Red
}

# 20. P3B_20: Self-host Composer.fidproj check-only has 0 violated, >= 30% discharged, and sat: 0
$r20 = Run-Proc $ClefExe @("compile", "C:\wk\ClefWorkspace\Composer\src\Composer.fidproj", "--check-only", "--analysis")
$c20 = $r20.Stdout + "`n" + $r20.Stderr
$sat20 = Parse-Sat $c20
$obOk20 = $false
if ($c20 -match 'obligations:\s*(\d+)/(\d+)\s+discharged\s*\((\d+)\s+violated') {
    $d20 = [int]$matches[1]; $t20 = [int]$matches[2]; $v20 = [int]$matches[3]
    if ($t20 -gt 0 -and $v20 -eq 0 -and ($d20 * 100.0 / $t20) -ge 30.0) { $obOk20 = $true }
}
if ($r20.ExitCode -eq 0 -and $obOk20 -and $sat20.Found -and $sat20.Count -eq 0) {
    $pass++
    Write-Host "[PASS] P3B_20_selfhost_composer_zero_sat_and_discharge_gt30 ($d20/$t20, sat=$($sat20.Count))" -ForegroundColor Green
} else {
    $fail++
    $failures.Add("P3B_20_selfhost_composer_zero_sat_and_discharge_gt30 :: rc=$($r20.ExitCode) obOk=$obOk20 satFound=$($sat20.Found) satCnt=$($sat20.Count) out=$($c20.Trim())")
    Write-Host "[FAIL] P3B_20_selfhost_composer_zero_sat_and_discharge_gt30" -ForegroundColor Red
}

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Phase 3B R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
