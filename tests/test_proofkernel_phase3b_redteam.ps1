param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspExe = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_p3b_rt_" + [guid]::NewGuid().ToString("N"))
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

function Test-Pass([string]$Name, [string]$Code, [int]$ExpectedSatMaskBit = 0, [bool]$RequireZeroSat = $false) {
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
    if (-not $sat.Found) {
        $script:fail++
        $failures.Add("$Name :: missing sat telemetry in: $($combined.Trim())")
        Write-Host "[FAIL] $Name (missing sat)" -ForegroundColor Red
        return
    }
    if ($RequireZeroSat -and ($sat.Count -ne 0 -or $sat.Mask -ne 0)) {
        $script:fail++
        $failures.Add("$Name :: expected sat=0, got cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (unexpected sat=$($sat.Count))" -ForegroundColor Red
        return
    }
    if ($ExpectedSatMaskBit -gt 0 -and ($sat.Count -le 0 -or (($sat.Mask -band $ExpectedSatMaskBit) -eq 0))) {
        $script:fail++
        $failures.Add("$Name :: expected sat>0 with mask bit $ExpectedSatMaskBit, got cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (missing expected sat bit)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name (sat=$($sat.Count), mask=$($sat.Mask))" -ForegroundColor Green
}

function Test-Reject([string]$Name, [string]$Code, [string]$DiagRegex, [int]$ExpectedSatMaskBit = 0, [bool]$RequireZeroSat = $false) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        $script:fail++
        $failures.Add("$Name :: SOUNDNESS FAILURE: expected rejection ($DiagRegex), got exit 0")
        Write-Host "[FAIL] $Name (unsound pass)" -ForegroundColor Red
        return
    }
    if ($combined -notmatch $DiagRegex) {
        $script:fail++
        $failures.Add("$Name :: expected /$DiagRegex/, got: $($combined.Trim())")
        Write-Host "[FAIL] $Name (wrong diag)" -ForegroundColor Red
        return
    }
    $sat = Parse-Sat $combined
    if ($RequireZeroSat -and (-not $sat.Found -or $sat.Count -ne 0 -or $sat.Mask -ne 0)) {
        $script:fail++
        $failures.Add("$Name :: expected sat=0, got found=$($sat.Found) cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (unexpected sat)" -ForegroundColor Red
        return
    }
    if ($ExpectedSatMaskBit -gt 0 -and (-not $sat.Found -or $sat.Count -le 0 -or (($sat.Mask -band $ExpectedSatMaskBit) -eq 0))) {
        $script:fail++
        $failures.Add("$Name :: expected sat>0 with mask bit $ExpectedSatMaskBit, got found=$($sat.Found) cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (missing sat bit)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name (sat=$($sat.Count), mask=$($sat.Mask))" -ForegroundColor Green
}

# 1. Exact 128 fields (multiple of 4 SIMD boundary): scalar k survives with sat=0, b127.n dropped
$sb1a = [System.Text.StringBuilder]::new()
[void]$sb1a.AppendLine("module RT3B01a")
[void]$sb1a.AppendLine("type Box = { mutable n: int }")
[void]$sb1a.AppendLine("let f (cb: unit -> unit) : int =")
[void]$sb1a.AppendLine("    let k = 7")
for ($i = 0; $i -lt 128; $i++) { [void]$sb1a.AppendLine("    let b$i = { n = $i }") }
[void]$sb1a.AppendLine("    cb ()")
[void]$sb1a.AppendLine("    prove (k = 7)")
[void]$sb1a.AppendLine("    k")
Test-Pass "RT3B_01a_exact_128_flds_scalar_preserved" $sb1a.ToString() 0 $true

$sb1b = [System.Text.StringBuilder]::new()
[void]$sb1b.AppendLine("module RT3B01b")
[void]$sb1b.AppendLine("type Box = { mutable n: int }")
[void]$sb1b.AppendLine("let f (cb: unit -> unit) : int =")
for ($i = 0; $i -lt 128; $i++) { [void]$sb1b.AppendLine("    let b$i = { n = $i }") }
[void]$sb1b.AppendLine("    cb ()")
[void]$sb1b.AppendLine("    prove (b127.n = 127)")
[void]$sb1b.AppendLine("    b127.n")
Test-Reject "RT3B_01b_exact_128_flds_last_field_dropped" $sb1b.ToString() "CCS8483" 0 $true

# @spec-test: rule.saturation.unbounded@0239, rule.saturation.incomplete@0239
# Field growth keeps independent facts and drops invalidated fields.
$sb2 = [System.Text.StringBuilder]::new()
[void]$sb2.AppendLine("module RT3B02")
[void]$sb2.AppendLine("type Box = { mutable n: int }")
[void]$sb2.AppendLine("let f (cb: unit -> unit) : int =")
[void]$sb2.AppendLine("    let k = 7")
for ($i = 0; $i -lt 129; $i++) { [void]$sb2.AppendLine("    let b$i = { n = $i }") }
[void]$sb2.AppendLine("    cb ()")
[void]$sb2.AppendLine("    prove (k = 7)")
[void]$sb2.AppendLine("    k")
Test-Pass "RT3B_02_fields_growth" $sb2.ToString() 0 $true
Test-Reject "RT3B_02_fields_negative" $sb2.ToString().Replace('k = 7)', 'k = 8)') "CCS848[23]" 0 $true

# 3. Exact 192 muts: scalar k survives with sat=0, m191 dropped
$sb3a = [System.Text.StringBuilder]::new()
[void]$sb3a.AppendLine("module RT3B03a")
[void]$sb3a.AppendLine("let f (cb: unit -> unit) : int =")
[void]$sb3a.AppendLine("    let k = 42")
for ($i = 0; $i -lt 192; $i++) { [void]$sb3a.AppendLine("    let mutable m$i = $i") }
[void]$sb3a.AppendLine("    cb ()")
[void]$sb3a.AppendLine("    prove (k = 42)")
[void]$sb3a.AppendLine("    k + m191")
Test-Pass "RT3B_03a_exact_192_muts_scalar_preserved" $sb3a.ToString() 0 $true

$sb3b = [System.Text.StringBuilder]::new()
[void]$sb3b.AppendLine("module RT3B03b")
[void]$sb3b.AppendLine("let f (cb: unit -> unit) : int =")
for ($i = 0; $i -lt 192; $i++) { [void]$sb3b.AppendLine("    let mutable m$i = $i") }
[void]$sb3b.AppendLine("    cb ()")
[void]$sb3b.AppendLine("    prove (m191 = 191)")
[void]$sb3b.AppendLine("    m191")
Test-Reject "RT3B_03b_exact_192_muts_last_mut_dropped" $sb3b.ToString() "CCS8483" 0 $true

# Mutable storage growth preserves the independent scalar.
$sb4 = [System.Text.StringBuilder]::new()
[void]$sb4.AppendLine("module RT3B04")
[void]$sb4.AppendLine("let f (cb: unit -> unit) : int =")
[void]$sb4.AppendLine("    let k = 42")
for ($i = 0; $i -lt 193; $i++) { [void]$sb4.AppendLine("    let mutable m$i = $i") }
[void]$sb4.AppendLine("    cb ()")
[void]$sb4.AppendLine("    prove (k = 42)")
[void]$sb4.AppendLine("    k")
Test-Pass "RT3B_04_mutables_growth" $sb4.ToString() 0 $true
Test-Reject "RT3B_04_mutables_negative" $sb4.ToString().Replace('k = 42)', 'k = 43)') "CCS848[23]" 0 $true

# 5. SIMD tail-lane check (127 fields = 31*4 + 3 tail lanes): direct write b126.n <- 99 drops b126.n while k survives
$sb5 = [System.Text.StringBuilder]::new()
[void]$sb5.AppendLine("module RT3B05")
[void]$sb5.AppendLine("type Box = { mutable n: int }")
[void]$sb5.AppendLine("let f (x: Box) : int =")
[void]$sb5.AppendLine("    let k = 9")
for ($i = 0; $i -lt 127; $i++) { [void]$sb5.AppendLine("    let b$i = { n = $i }") }
[void]$sb5.AppendLine("    x.n <- 99")
[void]$sb5.AppendLine("    prove (b126.n = 126)")
[void]$sb5.AppendLine("    k")
Test-Reject "RT3B_05_simd_tail_lane_127_flds_havoc" $sb5.ToString() "CCS8483" 0 $true

# The branch grows the field store before ccPoolRestore.
$sb6 = [System.Text.StringBuilder]::new()
[void]$sb6.AppendLine("module RT3B06")
[void]$sb6.AppendLine("type Box = { mutable n: int }")
[void]$sb6.AppendLine("let f (c: bool) : int =")
[void]$sb6.AppendLine("    let k = 11")
[void]$sb6.AppendLine("    let r =")
[void]$sb6.AppendLine("        if c then")
for ($i = 0; $i -lt 132; $i++) { [void]$sb6.AppendLine("            let b$i = { n = $i }") }
[void]$sb6.AppendLine("            b131.n")
[void]$sb6.AppendLine("        else 0")
[void]$sb6.AppendLine("    prove (k = 11)")
[void]$sb6.AppendLine("    k + r")
Test-Pass "RT3B_06_branch_restore_growth" $sb6.ToString() 0 $true
Test-Reject "RT3B_06_branch_restore_negative" $sb6.ToString().Replace('k = 11)', 'k = 12)') "CCS848[23]" 0 $true

# The e-graph can exceed 1024 nodes.
$sb7 = [System.Text.StringBuilder]::new()
[void]$sb7.AppendLine("module RT3B07")
[void]$sb7.AppendLine("let f (x: int) : int = x * x + 1")
[void]$sb7.AppendLine("let g (a: int) (b: int) (c: int) : int =")
for ($i = 1; $i -le 260; $i++) { [void]$sb7.AppendLine("    require (f (c + $i) = c + $i)") }
[void]$sb7.AppendLine("    require (a = b)")
[void]$sb7.AppendLine("    prove (f a = f b)")
[void]$sb7.AppendLine("    f a")
Test-Pass "RT3B_07_egraph_growth" $sb7.ToString() 0 $true
Test-Reject "RT3B_07_egraph_negative" $sb7.ToString().Replace('f a = f b', 'f a <> f b') "CCS848[23]" 0 $true

# The last quantified fact must survive growth.
$sb8 = [System.Text.StringBuilder]::new()
[void]$sb8.AppendLine("module RT3B08")
[void]$sb8.AppendLine("let f (a0: int array) (a1: int array) (a2: int array) (a3: int array) : int =")
[void]$sb8.AppendLine("    require (a0.Length >= 4 && a1.Length >= 4 && a2.Length >= 4 && a3.Length >= 4)")
for ($i = 0; $i -lt 52; $i++) {
    $ai = $i % 4
    $v = $i + 1
    [void]$sb8.AppendLine("    require (for k in 0 .. 3 -> a$ai.[k] >= $v)")
}
[void]$sb8.AppendLine("    prove (a3.[2] >= 52)")
[void]$sb8.AppendLine("    a3.[2]")
Test-Pass "RT3B_08_quantifiers_growth" $sb8.ToString() 0 $true
Test-Reject "RT3B_08_quantifiers_negative" $sb8.ToString().Replace('a3.[2] >= 52', 'a3.[2] >= 53') "CCS848[23]" 0 $true

# The 400th relation is available.
$sb9 = [System.Text.StringBuilder]::new()
[void]$sb9.AppendLine("module RT3B09")
[void]$sb9.AppendLine("let f (a: int array) (y: int) : int =")
[void]$sb9.AppendLine("    require (a.Length >= 410)")
for ($i = 0; $i -lt 400; $i++) { [void]$sb9.AppendLine("    require (a.[$i] <= y + $i)") }
[void]$sb9.AppendLine("    prove (a.[399] <= y + 399)")
[void]$sb9.AppendLine("    a.[399]")
Test-Pass "RT3B_09_relations_growth" $sb9.ToString() 0 $true
Test-Reject "RT3B_09_relations_negative" $sb9.ToString().Replace('prove (a.[399] <= y + 399)', 'prove (a.[399] <= y + 398)') "CCS848[23]" 0 $true

# A disjoint index write preserves the first entry after growth.
$sb10 = [System.Text.StringBuilder]::new()
[void]$sb10.AppendLine("module RT3B10")
[void]$sb10.AppendLine("let f () : int =")
[void]$sb10.AppendLine("    let a : int array = Array.zeroCreate 270")
for ($i = 0; $i -lt 262; $i++) { [void]$sb10.AppendLine("    a.[$i] <- $($i + 1)") }
[void]$sb10.AppendLine("    a.[261] <- 999")
[void]$sb10.AppendLine("    prove (a.[0] = 1)")
[void]$sb10.AppendLine("    a.[0]")
Test-Pass "RT3B_10_indices_growth" $sb10.ToString() 0 $true
Test-Reject "RT3B_10_indices_negative" $sb10.ToString().Replace('a.[0] = 1)', 'a.[0] = 2)') "CCS848[23]" 0 $true

# 11. Stale FE_ARR_EG after mutable reset attack: must NOT survive ccResetEg!
Test-Reject "RT3B_11_stale_arr_eg_after_mut_reset_attack" @"
module RT3B11
let h (z: int) : int = z * z + 3
let f (x: int) (y: int) : int =
    require (x <> y)
    let a : int array = Array.zeroCreate 4
    let mutable m = 0
    a.[0] <- x
    m <- m + 1
    a.[0] <- y
    prove (h a.[0] = h x)
    a.[0]
"@ "CCS8483" 0 $true

# 12. Theorem cache > 512 entries: no cross-premise poisoning on 521st entry!
$sb12 = [System.Text.StringBuilder]::new()
[void]$sb12.AppendLine("module RT3B12")
for ($i = 1; $i -le 520; $i++) {
    [void]$sb12.AppendLine("prove p$i (x: int) =")
    [void]$sb12.AppendLine("    require (x >= $i)")
    [void]$sb12.AppendLine("    ensure (x > 0)")
}
[void]$sb12.AppendLine("prove p_poison (x: int) =")
[void]$sb12.AppendLine("    require (x >= 0)")
[void]$sb12.AppendLine("    ensure (x > 0)")
Test-Reject "RT3B_12_thm_cache_no_poisoning_above_512" $sb12.ToString() "CCS8483" 0 $true

# Theorem page growth past 4096 theorems.
$sb13 = [System.Text.StringBuilder]::new()
[void]$sb13.AppendLine("module RT3B13")
for ($i = 0; $i -lt 4110; $i++) {
    [void]$sb13.AppendLine("prove t$i (x: int) =")
    [void]$sb13.AppendLine("    require (x >= $i)")
    [void]$sb13.AppendLine("    ensure (x + 1 >= $($i + 1))")
}
Test-Pass "RT3B_13_theorem_pages_growth" $sb13.ToString() 0 $true
Test-Reject "RT3B_13_theorem_pages_negative" $sb13.ToString().Replace('ensure (x + 1 >= 4110)', 'ensure (x + 1 >= 4111)') "CCS848[23]" 0 $true

# Nonlinear definitions beyond 256 entries still distinguish adjacent values.
$sb14 = [System.Text.StringBuilder]::new()
[void]$sb14.AppendLine("module RT3B14")
[void]$sb14.AppendLine("let f (x: int) : int =")
[void]$sb14.AppendLine("    require (x >= 0 && x <= 100)")
for ($i = 0; $i -lt 262; $i++) { [void]$sb14.AppendLine("    let d$i = x * x + $i") }
[void]$sb14.AppendLine("    prove (d261 = x * x + 261)")
[void]$sb14.AppendLine("    d261")
Test-Pass "RT3B_14a_def_growth" $sb14.ToString() 0 $true

$sb14b = [System.Text.StringBuilder]::new()
[void]$sb14b.AppendLine("module RT3B14b")
[void]$sb14b.AppendLine("let f (x: int) : int =")
[void]$sb14b.AppendLine("    require (x >= 0 && x <= 100)")
for ($i = 0; $i -lt 262; $i++) { [void]$sb14b.AppendLine("    let d$i = x * x + $i") }
[void]$sb14b.AppendLine("    prove (d261 = x * x + 262)")
[void]$sb14b.AppendLine("    d261")
Test-Reject "RT3B_14b_def_growth_rejects_false" $sb14b.ToString() "CCS848[23]" 0 $true

# JSON reports the discharged disequality and zero saturation.
$sb15 = [System.Text.StringBuilder]::new()
[void]$sb15.AppendLine("module RT3B15")
[void]$sb15.AppendLine("let f (x: int) : int =")
for ($i = 1; $i -le 200; $i++) { [void]$sb15.AppendLine("    require (x <> $i)") }
[void]$sb15.AppendLine("    prove (x <> 200)")
[void]$sb15.AppendLine("    x")
$src15 = Join-Path $tmpDir "RT3B_15.clef"
Set-Content -Path $src15 -NoNewline -Value $sb15.ToString()
$r15 = Run-Proc $ClefExe @("compile", $src15, "--check-only", "--diag-format", "json")
$json = $r15.Stdout | ConvertFrom-Json
Set-Content -Path $src15 -NoNewline -Value $sb15.ToString().Replace('prove (x <> 200)', 'prove (x <> 201)')
$negative = Run-Proc $ClefExe @("compile", $src15, "--check-only", "--no-cache", "--diag-format", "json")
$bad = $negative.Stdout | ConvertFrom-Json
if ($r15.ExitCode -eq 0 -and $json.ok -and $json.summary.contracts.proved -eq 201 -and
    $json.summary.proofTables.satCount -eq 0 -and $json.summary.proofTables.satMask -eq 0 -and
    $negative.ExitCode -ne 0 -and !$bad.ok -and $bad.diagnostics.code -contains 'CCS8483' -and
    $bad.summary.proofTables.satCount -eq 0 -and $bad.summary.proofTables.satMask -eq 0) {
    $pass++
    Write-Host "[PASS] RT3B_15_json_growth_and_error" -ForegroundColor Green
} else {
    $fail++
    $failures.Add("RT3B_15_json_growth_and_error :: rc=$($r15.ExitCode) out=$($r15.Stdout.Trim())")
    Write-Host "[FAIL] RT3B_15_json_growth_and_error" -ForegroundColor Red
}

# The language service must report the same zero saturation after growth.
if (Test-Path $LspExe) {
    $uri = "file:///rt3b_sat_lsp.clef"
    $lines = [System.Collections.Generic.List[string]]::new()
    $lines.Add("module RT3BLsp")
    $lines.Add("let f (x: int) : int =")
    for ($i = 1; $i -le 200; $i++) { $lines.Add("    require (x <> $i)") }
    $lines.Add("    prove (x <> 200)")
    $lines.Add("    x")
    $docText = ($lines -join "\n") + "\n"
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
    if (-not $p.WaitForExit(15000)) { try { $p.Kill() } catch {} }
    $lspText = $outLsp.Result
    if ($lspText -match '"satCount":0\b' -and $lspText -match '"satMask":0\b') {
        $pass++
        Write-Host "[PASS] RT3B_16_lsp_growth_telemetry" -ForegroundColor Green
    } else {
        $fail++
        $failures.Add("RT3B_16_lsp_growth_telemetry :: missing zero saturation in LSP response")
        Write-Host "[FAIL] RT3B_16_lsp_growth_telemetry" -ForegroundColor Red
    }
}

# 17. requireLinTouch preserves 1-hop relEnv-connected strided SoA indexing (100% discharged!)
$src17 = Join-Path $tmpDir "RT3B_17.clef"
Set-Content -Path $src17 -NoNewline -Value @"
module RT3B17
let readNode (ast: int array) (nid: int) : int =
    require (nid >= 0 && nid * 8 + 7 < ast.Length)
    let k = nid
    let o = k * 8
    ast.[o] + ast.[o + 7]
"@
$r17 = Run-Proc $ClefExe @("compile", $src17, "--check-only", "--analysis")
$c17 = $r17.Stdout + "`n" + $r17.Stderr
if ($r17.ExitCode -eq 0 -and $c17 -match 'obligations:\s*2/2\s+discharged' -and $c17 -match '\|\s*sat:\s*0') {
    $pass++
    Write-Host "[PASS] RT3B_17_requireLinTouch_strided_rel_bridge" -ForegroundColor Green
} else {
    $fail++
    $failures.Add("RT3B_17_requireLinTouch_strided_rel_bridge :: rc=$($r17.ExitCode) out=$($c17.Trim())")
    Write-Host "[FAIL] RT3B_17_requireLinTouch_strided_rel_bridge" -ForegroundColor Red
}

# 18. Negative OOB strided index still NOT discharged (pending)
$src18 = Join-Path $tmpDir "RT3B_18.clef"
Set-Content -Path $src18 -NoNewline -Value @"
module RT3B18
let readOob (ast: int array) (nid: int) : int =
    require (nid >= 0 && nid * 8 + 7 < ast.Length)
    let o = nid * 8
    ast.[o + 8]
"@
$r18 = Run-Proc $ClefExe @("compile", $src18, "--check-only", "--analysis")
$c18 = $r18.Stdout + "`n" + $r18.Stderr
if ($r18.ExitCode -eq 0 -and $c18 -match 'obligations:\s*0/1\s+discharged\s*\(0\s+violated,\s*1\s+pending\)') {
    $pass++
    Write-Host "[PASS] RT3B_18_requireLinTouch_negative_oob_not_discharged" -ForegroundColor Green
} else {
    $fail++
    $failures.Add("RT3B_18_requireLinTouch_negative_oob_not_discharged :: rc=$($r18.ExitCode) out=$($c18.Trim())")
    Write-Host "[FAIL] RT3B_18_requireLinTouch_negative_oob_not_discharged" -ForegroundColor Red
}

# Independent fresh arrays above the original capacity remain distinct.
$sb19 = [System.Text.StringBuilder]::new()
[void]$sb19.AppendLine("module RT3B19")
[void]$sb19.AppendLine("let f () : int =")
for ($i = 0; $i -lt 130; $i++) { [void]$sb19.AppendLine("    let a$i : int array = Array.zeroCreate 2") }
[void]$sb19.AppendLine("    a128.[0] <- 5")
[void]$sb19.AppendLine("    a129.[0] <- 99")
[void]$sb19.AppendLine("    prove (a128.[0] = 5)")
[void]$sb19.AppendLine("    a128.[0]")
Test-Pass "RT3B_19_fresh_arrays_growth" $sb19.ToString() 0 $true
Test-Reject "RT3B_19_fresh_arrays_negative" $sb19.ToString().Replace('a128.[0] = 5', 'a128.[0] = 99') "CCS848[23]" 0 $true

# A false statement must still fail after growth.
$sb20 = [System.Text.StringBuilder]::new()
[void]$sb20.AppendLine("module RT3B20")
[void]$sb20.AppendLine("let f (x: int) : int =")
for ($i = 1; $i -le 200; $i++) { [void]$sb20.AppendLine("    require (x <> $i)") }
[void]$sb20.AppendLine("    prove (1 = 2)")
[void]$sb20.AppendLine("    x")
Test-Reject "RT3B_20_growth_never_promotes_false" $sb20.ToString() "CCS8482" 0 $true

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Phase 3B Red-Team Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
