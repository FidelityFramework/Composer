param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_vm_soa_w2_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-Check([string]$Name, [string]$Src, [switch]$ExpectFail, [string]$ExpectDiag = "") {
    $caseDir = Join-Path $tmpDir $Name
    New-Item -ItemType Directory -Path $caseDir -Force | Out-Null
    $proj = Join-Path $caseDir "$Name.fidproj"
    $srcPath = Join-Path $caseDir "Main.clef"
    Set-Content -Path $proj -Value @"
[package]
name = "$Name"
version = "0.1.0"

[compilation]
target = "executable"

[platform]
word_size = 64

[build]
output_kind = "executable"
sources = [
    "Main.clef"
]
"@
    Set-Content -Path $srcPath -Value $Src

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in @("compile", $proj, "--check-only", "--analysis", "--no-cache")) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(120000)) {
        try { $p.Kill() } catch {}
        $sw.Stop()
        Write-Host "[FAIL] $Name - TIMEOUT ($($sw.ElapsedMilliseconds)ms)" -ForegroundColor Red
        $script:fail++
        $script:failures.Add("$Name (TIMEOUT)")
        return
    }
    $sw.Stop()
    $out = $o.Result + "`n" + $e.Result
    $sat = -1
    if ($out -match 'sat:\s*(\d+)') { $sat = [int]$Matches[1] }

    if ($ExpectFail) {
        if ($p.ExitCode -ne 0 -and ($ExpectDiag -eq "" -or $out.Contains($ExpectDiag))) {
            Write-Host "[PASS] $Name ($($sw.ElapsedMilliseconds)ms, expected diag $ExpectDiag)" -ForegroundColor Green
            $script:pass++
        } else {
            Write-Host "[FAIL] $Name ($($sw.ElapsedMilliseconds)ms, exit=$($p.ExitCode), expected fail $ExpectDiag)" -ForegroundColor Red
            $lines = ($out -split "`r?`n") | Where-Object { $_ -match 'error\[|analysis:|clef compile:' } | Select-Object -First 8
            foreach ($l in $lines) { Write-Host "  $l" }
            $script:fail++
            $script:failures.Add("$Name (exit=$($p.ExitCode), sat=$sat)")
        }
    } else {
        if ($p.ExitCode -eq 0 -and $sat -eq 0) {
            Write-Host "[PASS] $Name ($($sw.ElapsedMilliseconds)ms, sat=$sat)" -ForegroundColor Green
            $script:pass++
        } else {
            Write-Host "[FAIL] $Name ($($sw.ElapsedMilliseconds)ms, exit=$($p.ExitCode), sat=$sat)" -ForegroundColor Red
            $lines = ($out -split "`r?`n") | Where-Object { $_ -match 'error\[|analysis:|clef compile:' } | Select-Object -First 8
            foreach ($l in $lines) { Write-Host "  $l" }
            $script:fail++
            $script:failures.Add("$Name (exit=$($p.ExitCode), sat=$sat)")
        }
    }
}

# 1. FEnv > FE_VAR_MAX (512) & FE_DEF_MAX (384): 700 distinct tracked variables in one function
$fLines = [System.Collections.Generic.List[string]]::new()
$fLines.Add("module W2FEnv700")
$fLines.Add("let fenv700 (a: int array) : int =")
$fLines.Add("    require (a.Length >= 705)")
$fLines.Add("    ensure fun r -> r >= 2")
for ($i = 0; $i -lt 700; $i++) {
    $fLines.Add("    let v$i = a.[$i]")
}
$fLines.Add("    if v0 >= 1 && v0 <= 1000 && v699 >= 1 && v699 <= 1000 then v0 + v699 else 2")
$fLines.Add("[<EntryPoint>]")
$fLines.Add("let main (args: string array) : int = 0")
Run-Check "w2_fenv_700_vars" ([string]::Join("`n", $fLines))

# 2. RelEnv > REL_MAX (768) & REL_GRAPH_VMAX (512): 550-var / 1098-edge Octagon difference chain
$rLines = [System.Collections.Generic.List[string]]::new()
$rLines.Add("module W2RelEnv1000")
$rLines.Add("let rel1000 (a: int array) : int =")
$rLines.Add("    require (a.Length >= 560)")
$rLines.Add("    ensure fun r -> r >= 1")
for ($i = 0; $i -lt 550; $i++) {
    $rLines.Add("    let v$i = a.[$i]")
}
$rLines.Add("    let mutable ok = v0 >= 1")
# 549 primary chain edges + 548 skip-2 edges = 1097 relational edges!
# Use nested if-guards in batches of 50 so every edge is assumed into RelEnv!
$rLines2 = [System.Collections.Generic.List[string]]::new()
$rLines2.Add("module W2RelEnv1000")
$rLines2.Add("let rel1000 (a: int array) : int =")
$rLines2.Add("    require (a.Length >= 560)")
for ($i = 0; $i -lt 550; $i++) {
    $rLines2.Add("    let v$i = a.[$i]")
}
# Emit 549 chain requires + 548 skip-2 requires via nested ifs (batches of 20)
$batches = [System.Collections.Generic.List[string]]::new()
$batches.Add("v0 >= 1")
for ($b = 0; $b -lt 549; $b += 25) {
    $end = [Math]::Min(548, $b + 24)
    $parts = @()
    for ($i = $b; $i -le $end; $i++) {
        $parts += "(v$i <= v$($i+1))"
        if ($i + 2 -lt 550) { $parts += "(v$i <= v$($i+2))" }
    }
    $batches.Add($parts -join " && ")
}
$rLines2.Add("    ensure fun r -> r >= 1")
# Re-emit in valid order (require/ensure before body):
$rOut = [System.Collections.Generic.List[string]]::new()
$rOut.Add("module W2RelEnv1000")
$rOut.Add("let rel1000 (a: int array) : int =")
$rOut.Add("    require (a.Length >= 560)")
$rOut.Add("    ensure fun r -> r >= 1")
for ($i = 0; $i -lt 550; $i++) {
    $rOut.Add("    let v$i = a.[$i]")
}
for ($bi = 0; $bi -lt $batches.Count; $bi++) {
    $pad = "    " * ($bi + 1)
    $rOut.Add("${pad}if $($batches[$bi]) then")
}
$rOut.Add(("    " * ($batches.Count + 1)) + "v549")
for ($bi = $batches.Count - 1; $bi -ge 0; $bi--) {
    $pad = "    " * ($bi + 1)
    $rOut.Add("${pad}else 1")
}
$rOut.Add("[<EntryPoint>]")
$rOut.Add("let main (args: string array) : int = 0")
Run-Check "w2_relenv_1097_octagon_chain" ([string]::Join("`n", $rOut))

# 3. E-Graph > EG_CAP (2048) + dynamic SwissTable rehash + congruence + rollback isolation!
#    Build 850 distinct `opaqueStep (opaqueStep x_i)` terms (~3400+ E-graph nodes!) + congruence merge `x849 = x0` -> `t849 = t0`
$egLines = [System.Collections.Generic.List[string]]::new()
$egLines.Add("module W2EGraph3000")
$egLines.Add("let opaqueStep (n: int) : int = (n * n) ^^^ (n + 7)")
$egLines.Add("let egraph3000 (a: int array) (cond: bool) : int =")
$egLines.Add("    require (a.Length >= 860)")
$egLines.Add("    ensure fun r -> r = 0")
for ($i = 0; $i -lt 850; $i++) {
    $egLines.Add("    let x$i = a.[$i] + $($i + 1)")
    $egLines.Add("    let t$i = opaqueStep (opaqueStep x$i)")
}
$egLines.Add("    if x849 = x0 then")
$egLines.Add("        if cond then")
$egLines.Add("            if x1 = x2 then")
$egLines.Add("                if t849 = t0 then (if t1 = t2 then 0 else 1) else 1")
$egLines.Add("            else (if t849 = t0 then 0 else 1)")
$egLines.Add("        else (if t849 = t0 then 0 else 1)")
$egLines.Add("    else 0")
$egLines.Add("[<EntryPoint>]")
$egLines.Add("let main (args: string array) : int = 0")
Run-Check "w2_egraph_3000_congruence_pos" ([string]::Join("`n", $egLines))

# 4. E-Graph > EG_CAP (2048) NEGATIVE rollback isolation test: merge `x1 = x2` inside `if cond` must NOT leak `t1 = t2` into `else`!
$egNegLines = [System.Collections.Generic.List[string]]::new()
$egNegLines.Add("module W2EGraph3000Neg")
$egNegLines.Add("let opaqueStep (n: int) : int = (n * n) ^^^ (n + 7)")
$egNegLines.Add("let egraph3000Leak (a: int array) (cond: bool) : int =")
$egNegLines.Add("    require (a.Length >= 860)")
$egNegLines.Add("    ensure fun r -> r = 0")
for ($i = 0; $i -lt 850; $i++) {
    $egNegLines.Add("    let x$i = a.[$i] + $($i + 1)")
    $egNegLines.Add("    let t$i = opaqueStep (opaqueStep x$i)")
}
$egNegLines.Add("    if cond then")
$egNegLines.Add("        if x1 = x2 then (if t1 = t2 then 0 else 1) else 0")
$egNegLines.Add("    else")
$egNegLines.Add("        if t1 = t2 then 0 else 1")
$egNegLines.Add("[<EntryPoint>]")
$egNegLines.Add("let main (args: string array) : int = 0")
Run-Check "w2_egraph_3000_rollback_neg" ([string]::Join("`n", $egNegLines)) -ExpectFail -ExpectDiag "CCS8482"

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}
Write-Host ""
Write-Host "Wave 2 VmSoaArena R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    Write-Host "Failed: $($failures -join ', ')" -ForegroundColor Red
    exit 1
}
exit 0
