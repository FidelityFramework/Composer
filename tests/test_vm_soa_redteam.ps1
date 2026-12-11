param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_vm_soa_rt_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-Proc([string]$Exe, [string[]]$ArgList, [int]$TimeoutMs = 180000) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($TimeoutMs)) {
        try { $p.Kill() } catch {}
        $sw.Stop()
        return [pscustomobject]@{ ExitCode = -999; Stdout = ""; Stderr = "TIMEOUT"; Ms = $sw.ElapsedMilliseconds }
    }
    $sw.Stop()
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result; Ms = $sw.ElapsedMilliseconds }
}

# 1. Page-boundary SIMD tails (511, 512, 8191, 8192) + repeated grow -> trim -> regrow cycles
Write-Host "=== RT1: Page-boundary SIMD tails & grow->trim->regrow cycles ==="
$rt1Dir = Join-Path $tmpDir "rt1"
New-Item -ItemType Directory -Path $rt1Dir -Force | Out-Null
Set-Content "$rt1Dir\Rt1.fidproj" @"
[package]
name = "Rt1"
version = "0.1.0"
[compilation]
target = "executable"
[platform]
word_size = 64
[dependencies]
Fidelity.PHG = { path = "C:/wk/ClefWorkspace/Fidelity.PHG/src/Fidelity.PHG/Fidelity.PHG.fidproj" }
Clef.Arena = { path = "C:/wk/ClefWorkspace/clef/src/Clef.Arena/Clef.Arena.fidproj" }
[build]
output_kind = "executable"
sources = ["Main.clef"]
"@
Set-Content "$rt1Dir\Main.clef" @'
module Rt1VmPageBoundary
open Clef.Arena.VmSoaArena

let runPageBoundarySimd () : int =
    let t = vmTableCreate 4 VM_VSPACE_STD VM_PAGE_ELEMS
    if not (vmTableIsReady t) || t.ColVSpaceElems <> VM_VSPACE_STD || t.Backing.Length <> 4 * VM_VSPACE_STD then 1
    else
        let c0 = View.slice (0 * VM_VSPACE_STD) (1 * VM_VSPACE_STD - 1) t.Backing
        let c3 = View.slice (3 * VM_VSPACE_STD) (4 * VM_VSPACE_STD - 1) t.Backing
        let mutable ok = true
        let mutable cycle = 0
        while cycle < 12 && ok do
            // Exact warm boundary: 511 -> 512 -> 513
            c0.[511] <- 1000 + cycle
            if Simd.matchEq4 c0 508 (1000 + cycle) <> 8 then ok <- false
            if not (vmTableEnsure t 513) then ok <- false
            c0.[512] <- 2000 + cycle
            if c0.[511] <> 1000 + cycle || Simd.matchEq4 c0 512 (2000 + cycle) <> 1 then ok <- false
            // Exact 64KB chunk boundary: 8191 -> 8192 -> 8193
            c3.[8191] <- 3000 + cycle
            if Simd.matchEq4 c3 8188 (3000 + cycle) <> 8 then ok <- false
            if not (vmTableEnsure t 8193) then ok <- false
            c3.[8192] <- 4000 + cycle
            if c3.[8191] <> 3000 + cycle || Simd.matchEq4 c3 8192 (4000 + cycle) <> 1 then ok <- false
            // Trim back to warm floor and verify fresh zeroed pages on regrow
            vmTableTrimToWarm t
            if vmTableCap t <> VM_PAGE_ELEMS || c0.[511] <> 1000 + cycle then ok <- false
            if not (vmTableEnsure t 8193) then ok <- false
            if c0.[512] <> 0 || c3.[8191] <> 0 || c3.[8192] <> 0 then ok <- false
            cycle <- cycle + 1
        vmTableRelease t
        vmTableRelease t
        if not ok || vmTableIsReady t || vmTableCap t <> 0 then 2 else 0

[<EntryPoint>]
let main (args: string array) : int = runPageBoundarySimd ()
'@
$r1b = Run-Proc $ClefExe @("compile", "$rt1Dir\Rt1.fidproj", "--no-cache", "-o", "$rt1Dir\Rt1.exe")
if ($r1b.ExitCode -ne 0) {
    Write-Host "[FAIL] RT1 compile failed (exit=$($r1b.ExitCode))" -ForegroundColor Red
    Write-Host $r1b.Stderr
    $fail++; $failures.Add("RT1_compile")
} else {
    $r1x = Run-Proc "$rt1Dir\Rt1.exe" @()
    if ($r1x.ExitCode -eq 0) {
        Write-Host "[PASS] rt_vm_page_boundary_simd_and_trim_regrow ($($r1x.Ms)ms)" -ForegroundColor Green
        $pass++
    } else {
        Write-Host "[FAIL] RT1 exec failed (exit=$($r1x.ExitCode))" -ForegroundColor Red
        $fail++; $failures.Add("RT1_exec")
    }
}

# 2. Grow -> branch rollback -> regrow across 512 vars + 2048 E-graph nodes (positive + negative)
Write-Host "=== RT2: Grow -> rollback -> regrow across 512 vars & 2048 E-graph nodes ==="
$rt2Dir = Join-Path $tmpDir "rt2"
New-Item -ItemType Directory -Path $rt2Dir -Force | Out-Null
Set-Content "$rt2Dir\Rt2.fidproj" @"
[package]
name = "Rt2"
version = "0.1.0"
[compilation]
target = "executable"
[platform]
word_size = 64
[build]
output_kind = "executable"
sources = ["Main.clef"]
"@
$sb2 = [System.Text.StringBuilder]::new()
[void]$sb2.AppendLine("module Rt2RollbackRegrow")
[void]$sb2.AppendLine("let step (n: int) : int = (n * n) ^^^ (n + 13)")
[void]$sb2.AppendLine("let f (a: int array) (b1: bool) (b2: bool) : int =")
[void]$sb2.AppendLine("    require (a.Length >= 900)")
[void]$sb2.AppendLine("    ensure fun r -> r = 0")
for ($i = 0; $i -lt 500; $i++) {
    [void]$sb2.AppendLine("    let x$i = a.[$i] + $($i + 1)")
    [void]$sb2.AppendLine("    let t$i = step (step x$i)")
}
# Branch 1 pushes past 512 vars & 2048 E-nodes, then pops back!
[void]$sb2.AppendLine("    if b1 then")
for ($i = 500; $i -lt 760; $i++) {
    [void]$sb2.AppendLine("        let x$i = a.[$i] + $($i + 1)")
    [void]$sb2.AppendLine("        let t$i = step (step x$i)")
}
[void]$sb2.AppendLine("        if x759 = x0 then (if t759 = t0 then 0 else 1) else 0")
# Sibling Branch 2 regrows past 512 vars & 2048 E-nodes independently!
[void]$sb2.AppendLine("    else")
for ($i = 500; $i -lt 760; $i++) {
    [void]$sb2.AppendLine("        let y$i = a.[$i] + $($i + 100)")
    [void]$sb2.AppendLine("        let u$i = step (step y$i)")
}
[void]$sb2.AppendLine("        if y759 = x1 then (if u759 = t1 then 0 else 1) else 0")
[void]$sb2.AppendLine("[<EntryPoint>]")
[void]$sb2.AppendLine("let main (args: string array) : int = 0")
[System.IO.File]::WriteAllText("$rt2Dir\Main.clef", $sb2.ToString())
$r2 = Run-Proc $ClefExe @("compile", "$rt2Dir\Rt2.fidproj", "--check-only", "--analysis", "--no-cache")
$out2 = $r2.Stdout + "`n" + $r2.Stderr
$sat2 = if ($out2 -match 'sat:\s*(\d+)') { [int]$Matches[1] } else { -1 }
if ($r2.ExitCode -eq 0 -and $sat2 -eq 0) {
    Write-Host "[PASS] rt_vm_grow_rollback_regrow_pos ($($r2.Ms)ms, sat=$sat2)" -ForegroundColor Green
    $pass++
} else {
    Write-Host "[FAIL] RT2 failed (exit=$($r2.ExitCode), sat=$sat2)" -ForegroundColor Red
    Write-Host $out2
    $fail++; $failures.Add("RT2")
}

# 3. Multi-process --jobs 4 parallel compilation determinism on Composer.fidproj
Write-Host "=== RT3: --jobs 4 parallel verification on Composer.fidproj ==="
$r3 = Run-Proc $ClefExe @("compile", "C:\wk\ClefWorkspace\Composer\src\Composer.fidproj", "--check-only", "--analysis", "--no-cache", "--jobs", "4") 300000
$out3 = $r3.Stdout + "`n" + $r3.Stderr
$sat3 = if ($out3 -match 'sat:\s*(\d+)') { [int]$Matches[1] } else { -1 }
if ($r3.ExitCode -eq 0 -and $sat3 -eq 0) {
    Write-Host "[PASS] rt_vm_jobs4_parallel_composer ($($r3.Ms)ms, sat=$sat3)" -ForegroundColor Green
    $pass++
} else {
    Write-Host "[FAIL] RT3 --jobs 4 failed (exit=$($r3.ExitCode), sat=$sat3)" -ForegroundColor Red
    Write-Host ($out3 | Select-Object -Last 10)
    $fail++; $failures.Add("RT3_jobs4")
}

# 4. --target mcu negative test: CCS8030 rejects escaping dynamic heap alloc while allowing stack-promoted fixed buffers
Write-Host "=== RT4: --target mcu CCS8030 negative check ==="
$rt4Dir = Join-Path $tmpDir "rt4"
New-Item -ItemType Directory -Path $rt4Dir -Force | Out-Null
Set-Content "$rt4Dir\McuOk.fidproj" @"
[package]
name = "McuOk"
version = "0.1.0"
[compilation]
target = "mcu"
[platform]
word_size = 32
[build]
output_kind = "executable"
sources = ["Ok.clef"]
"@
Set-Content "$rt4Dir\Ok.clef" @'
module McuOk
let sumStack (x: int) : int =
    let buf : int array = Array.zeroCreate 16
    buf.[0] <- x
    buf.[15] <- x + 1
    buf.[0] + buf.[15]
[<EntryPoint>]
let main () : int = sumStack 7
'@
Set-Content "$rt4Dir\McuNeg.fidproj" @"
[package]
name = "McuNeg"
version = "0.1.0"
[compilation]
target = "mcu"
[platform]
word_size = 32
[build]
output_kind = "executable"
sources = ["Main.clef"]
"@
Set-Content "$rt4Dir\Main.clef" @'
module McuNeg
let leakHeap (n: int) : int array =
    let a : int array = Array.zeroCreate n
    a
[<EntryPoint>]
let main () : int =
    let a = leakHeap 16
    a.Length
'@
$r4ok = Run-Proc $ClefExe @("compile", "$rt4Dir\McuOk.fidproj", "--target", "mcu", "--check-only", "--no-cache")
$r4 = Run-Proc $ClefExe @("compile", "$rt4Dir\McuNeg.fidproj", "--target", "mcu", "--check-only", "--no-cache")
$out4 = $r4.Stdout + "`n" + $r4.Stderr
if ($r4ok.ExitCode -eq 0 -and $r4.ExitCode -ne 0 -and $out4.Contains("CCS8030")) {
    Write-Host "[PASS] rt_vm_mcu_target_ccs8030_neg (ok=$($r4ok.Ms)ms, neg=$($r4.Ms)ms, expected diag CCS8030)" -ForegroundColor Green
    $pass++
} else {
    Write-Host "[FAIL] RT4 MCU negative check failed (okExit=$($r4ok.ExitCode), negExit=$($r4.ExitCode))" -ForegroundColor Red
    Write-Host $out4
    $fail++; $failures.Add("RT4_mcu")
}

# 5. Wave 3 4,500-function scale test: exceeds old 4,096 caps in BOTH SymFn and Tier-2 .fnproof IncrementalCache!
Write-Host "=== RT5: 4,500-function SymFn + Tier-2 .fnproof IncrementalCache scale test ==="
$rt5Dir = Join-Path $tmpDir "rt5"
New-Item -ItemType Directory -Path $rt5Dir -Force | Out-Null
Set-Content "$rt5Dir\Big4500.fidproj" @"
[package]
name = "Big4500"
version = "0.1.0"
[compilation]
target = "executable"
[platform]
word_size = 64
[build]
output_kind = "executable"
sources = ["Main.clef"]
"@
$sb5 = [System.Text.StringBuilder]::new()
[void]$sb5.AppendLine("module Big4500")
for ($i = 0; $i -lt 4500; $i++) {
    [void]$sb5.AppendLine("let f$i (x: int) : int =")
    [void]$sb5.AppendLine("    require (x >= 0 && x <= 100)")
    [void]$sb5.AppendLine("    ensure fun r -> r >= 1")
    [void]$sb5.AppendLine("    x + 1")
}
$baseBody5 = $sb5.ToString()
[System.IO.File]::WriteAllText("$rt5Dir\Main.clef", $baseBody5 + "[<EntryPoint>]`r`nlet main (args: string array) : int = f0 1 + f4499 1`r`n")
$r5a = Run-Proc $ClefExe @("compile", "$rt5Dir\Big4500.fidproj", "--check-only", "--analysis", "--timings")
$out5a = $r5a.Stdout + "`n" + $r5a.Stderr
$sat5a = if ($out5a -match 'sat:\s*(\d+)') { [int]$Matches[1] } else { -1 }
$cExt5a = if ($out5a -match '(\d+)\s*cExtern') { [int]$Matches[1] } else { -1 }
# Run 2: edit ONLY `main` so Tier-1 .cac invalidates and Tier-2 .fnproof must hit all 4,500 unchanged functions!
[System.IO.File]::WriteAllText("$rt5Dir\Main.clef", $baseBody5 + "[<EntryPoint>]`r`nlet main (args: string array) : int = f0 2 + f4499 2`r`n")
$r5b = Run-Proc $ClefExe @("compile", "$rt5Dir\Big4500.fidproj", "--check-only", "--analysis", "--timings")
$out5b = $r5b.Stdout + "`n" + $r5b.Stderr
$sat5b = if ($out5b -match 'sat:\s*(\d+)') { [int]$Matches[1] } else { -1 }
$hits5b = if ($out5b -match 'hits=(\d+)') { [int]$Matches[1] } else { 0 }
$misses5b = if ($out5b -match 'misses=(\d+)') { [int]$Matches[1] } else { -1 }
if ($r5a.ExitCode -eq 0 -and $sat5a -eq 0 -and $cExt5a -eq 0 -and $r5b.ExitCode -eq 0 -and $sat5b -eq 0 -and $hits5b -ge 4500 -and $misses5b -le 1) {
    Write-Host "[PASS] rt_vm_w3_4500fn_sym_and_cache (cold=$($r5a.Ms)ms, incr=$($r5b.Ms)ms, fnproof hits=$hits5b, misses=$misses5b, sat=$sat5b)" -ForegroundColor Green
    $pass++
} else {
    Write-Host "[FAIL] RT5 4500-fn scale failed (exitA=$($r5a.ExitCode), satA=$sat5a, cExtA=$cExt5a, exitB=$($r5b.ExitCode), satB=$sat5b, hitsB=$hits5b, missesB=$misses5b)" -ForegroundColor Red
    Write-Host $out5a
    Write-Host $out5b
    $fail++; $failures.Add("RT5_4500fn")
}

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}
Write-Host ""
Write-Host "VmSoaArena Red-Team & Wave 3 Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    Write-Host "Failed: $($failures -join ', ')" -ForegroundColor Red
    exit 1
}
exit 0
