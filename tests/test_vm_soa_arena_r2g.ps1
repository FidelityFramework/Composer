param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef.exe",
    [string]$WslClefExe = "",
    [switch]$SkipWsl
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_vm_soa_w0_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-Proc([string]$Exe, [string[]]$ArgList, [int]$TimeoutMs = 60000) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    $peakWs = 0L
    $deadline = [DateTime]::UtcNow.AddMilliseconds($TimeoutMs)
    while (-not $p.HasExited) {
        try {
            $p.Refresh()
            if ($p.PeakWorkingSet64 -gt $peakWs) { $peakWs = $p.PeakWorkingSet64 }
        } catch {}
        if ([DateTime]::UtcNow -gt $deadline) {
            try { $p.Kill() } catch {}
            return [pscustomobject]@{ ExitCode = -999; Stdout = ""; Stderr = "TIMEOUT"; PeakWsMb = [Math]::Round($peakWs / 1MB, 1) }
        }
        Start-Sleep -Milliseconds 10
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result; PeakWsMb = [Math]::Round($peakWs / 1MB, 1) }
}

$projFile = Join-Path $tmpDir "VmSoaTest.fidproj"
$srcFile  = Join-Path $tmpDir "Main.clef"
$outExe   = Join-Path $tmpDir "VmSoaTest.exe"

Set-Content -Path $projFile -Value @"
[package]
name = "VmSoaTest"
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
sources = [
    "Main.clef"
]
"@

Set-Content -Path $srcFile -Value @'
module VmSoaTest

open Clef.Arena.VmSoaArena

type TestFourSoA : struct(alignment = CacheLine) =
    { C0: View<int>
      C1: View<int>
      C2: View<int>
      C3: View<int> }
    invariant (C1.Length = C0.Length && C2.Length = C0.Length && C3.Length = C0.Length &&
               View.disjoint C0 C1 && View.disjoint C0 C2 && View.disjoint C0 C3 &&
               View.disjoint C1 C2 && View.disjoint C1 C3 && View.disjoint C2 C3)

let makeFourSoa (t: VmSoaTable) : TestFourSoA =
    require (t.ColCnt = 4 && t.ColVSpaceElems = VM_VSPACE_STD && t.Backing.Length = 4 * VM_VSPACE_STD)
    let v0 = View.slice (0 * VM_VSPACE_STD) (1 * VM_VSPACE_STD - 1) t.Backing
    let v1 = View.slice (1 * VM_VSPACE_STD) (2 * VM_VSPACE_STD - 1) t.Backing
    let v2 = View.slice (2 * VM_VSPACE_STD) (3 * VM_VSPACE_STD - 1) t.Backing
    let v3 = View.slice (3 * VM_VSPACE_STD) (4 * VM_VSPACE_STD - 1) t.Backing
    { C0 = v0; C1 = v1; C2 = v2; C3 = v3 }

let testGrowAndSimd () : int =
    let t = vmTableCreate 4 VM_VSPACE_STD VM_PAGE_ELEMS
    if vmTableCap t <> VM_PAGE_ELEMS || t.Meta.[VM_META_FAILED] <> 0 || t.ColVSpaceElems <> VM_VSPACE_STD || t.Backing.Length <> 4 * VM_VSPACE_STD then 10
    else
        let s = makeFourSoa t
        // Phase 1: write warm floor [0 .. 511]
        let mutable i = 0
        while i < 512 do
            s.C0.[i] <- i * 3 + 1
            s.C1.[i] <- i * 5 + 2
            s.C2.[i] <- i * 7 + 3
            s.C3.[i] <- i * 11 + 4
            i <- i + 1
        // Phase 2: grow 512 -> 8192 -> 65536 -> 262144 WITHOUT re-slicing s!
        if not (vmTableEnsure t 8192) then 11
        elif not (vmTableEnsure t 65536) then 12
        elif not (vmTableEnsure t 262144) then 13
        elif vmTableCap t < 262144 || t.Meta.[VM_META_GROWS] < 3 then 14
        else
            // Write across page boundaries up to 262143
            i <- 512
            while i < 262144 do
                s.C0.[i] <- i * 3 + 1
                s.C1.[i] <- i * 5 + 2
                s.C2.[i] <- i * 7 + 3
                s.C3.[i] <- i * 11 + 4
                i <- i + 1
            // Verify zero corruption across entire 262144 range
            let mutable ok = true
            i <- 0
            while i < 262144 && ok do
                if s.C0.[i] <> i * 3 + 1 || s.C1.[i] <> i * 5 + 2 || s.C2.[i] <> i * 7 + 3 || s.C3.[i] <> i * 11 + 4 then
                    ok <- false
                i <- i + 1
            // Verify 4-wide Simd.matchEq4 at exact page-boundary tails (508, 8188, 65532, 262140)
            let m0 = Simd.matchEq4 s.C0 508 (511 * 3 + 1)
            let m1 = Simd.matchEq4 s.C1 8188 (8191 * 5 + 2)
            let m2 = Simd.matchEq4 s.C2 65532 (65535 * 7 + 3)
            let m3 = Simd.matchEq4 s.C3 262140 (262143 * 11 + 4)
            vmTableRelease t
            if not ok then 15
            elif m0 <> 8 || m1 <> 8 || m2 <> 8 || m3 <> 8 then 16
            else 0

let testTrimAndRegrow () : int =
    let t = vmTableCreate 4 VM_VSPACE_STD VM_PAGE_ELEMS
    if t.ColVSpaceElems <> VM_VSPACE_STD || t.Backing.Length <> 4 * VM_VSPACE_STD then 19
    else
        let s = makeFourSoa t
        s.C0.[500] <- 424242
        if not (vmTableEnsure t 65536) then 20
        else
            s.C0.[10000] <- 999999
            s.C3.[60000] <- 888888
            vmTableTrimToWarm t
            if vmTableCap t <> VM_PAGE_ELEMS then 21
            elif s.C0.[500] <> 424242 then 22
            elif not (vmTableEnsure t 65536) then 23
            else
                let z0 = s.C0.[10000]
                let z3 = s.C3.[60000]
                let keep = s.C0.[500]
                vmTableRelease t
                if keep <> 424242 then 24
                elif z0 <> 0 || z3 <> 0 then 25
                else 0

let testRelease100x () : int =
    let mutable k = 0
    let mutable ok = true
    while k < 100 && ok do
        let t = vmTableCreate 4 VM_VSPACE_STD VM_PAGE_ELEMS
        if not (vmTableEnsure t 16384) then ok <- false
        else
            let c0 = View.slice 0 (VM_VSPACE_STD - 1) t.Backing
            c0.[16383] <- k + 7
            if c0.[16383] <> k + 7 then ok <- false
            vmTableRelease t
        k <- k + 1
    if ok then 0 else 30

let testFailClosedPastVSpace () : int =
    let t = vmTableCreate 2 VM_VSPACE_STD VM_PAGE_ELEMS
    let c0 = View.slice 0 (VM_VSPACE_STD - 1) t.Backing
    c0.[17] <- 13579
    let ok = vmTableEnsure t (VM_VSPACE_STD + 1)
    let capAfterFail = vmTableCap t
    let kept = c0.[17]
    let readyBefore = vmTableIsReady t
    vmTableRelease t
    let readyAfter = vmTableIsReady t
    let capAfterRel = vmTableCap t
    let ensureAfterRel = vmTableEnsure t 1
    // Double release must be an exact-once idempotent no-op
    vmTableRelease t
    if ok then 40
    elif capAfterFail <> VM_PAGE_ELEMS || kept <> 13579 || not readyBefore then 41
    elif readyAfter || capAfterRel <> 0 || ensureAfterRel then 42
    else 0

[<EntryPoint>]
let main (args: string array) : int =
    let r1 = testGrowAndSimd ()
    let r2 = testTrimAndRegrow ()
    let r3 = testRelease100x ()
    let r4 = testFailClosedPastVSpace ()
    Console.writeln (Format.int r1)
    Console.writeln (Format.int r2)
    Console.writeln (Format.int r3)
    Console.writeln (Format.int r4)
    r1 + r2 + r3 + r4
'@

Write-Host "=== 1. Check-only & ProofKernel verification of VmSoaTest ==="
$rc = Run-Proc $ClefExe @("compile", $projFile, "--check-only", "--analysis", "--no-cache")
if ($rc.ExitCode -ne 0) {
    Write-Host "[FAIL] check-only failed (exit=$($rc.ExitCode))" -ForegroundColor Red
    Write-Host $rc.Stdout
    Write-Host $rc.Stderr
    exit 1
}
Write-Host "[PASS] check-only + View.disjoint + contracts ($($rc.Stdout.Trim()))" -ForegroundColor Green
$pass++

Write-Host "=== 2. Compile & execute native Windows VmSoaTest.exe ==="
$rb = Run-Proc $ClefExe @("compile", $projFile, "--no-cache", "-o", $outExe)
if ($rb.ExitCode -ne 0) {
    Write-Host "[FAIL] native Windows build failed (exit=$($rb.ExitCode))" -ForegroundColor Red
    Write-Host $rb.Stdout
    Write-Host $rb.Stderr
    exit 1
}
$rx = Run-Proc $outExe @()
if ($rx.ExitCode -ne 0) {
    Write-Host "[FAIL] native Windows VmSoaTest.exe failed (exit=$($rx.ExitCode), peakWS=$($rx.PeakWsMb)MB)" -ForegroundColor Red
    Write-Host $rx.Stdout
    Write-Host $rx.Stderr
    exit 1
}
Write-Host "[PASS] native Windows VmSoaTest.exe (exit=0, peakWS=$($rx.PeakWsMb)MB)" -ForegroundColor Green
$pass++

if ($rx.PeakWsMb -gt 128) {
    Write-Host "[FAIL] Peak WS $($rx.PeakWsMb)MB > 128MB (possible VM leak or eager commit!)" -ForegroundColor Red
    exit 1
}
Write-Host "[PASS] RSS hygiene verified ($($rx.PeakWsMb)MB <= 128MB across 100x 64MB reservations)" -ForegroundColor Green
$pass++

if (-not $SkipWsl) {
    $wslArgs = @("-e")
    if ($WslClefExe) { $wslArgs += @("env", "CLEF_WSL_EXE=$WslClefExe") }
    $wslCheck = Run-Proc "wsl" ($wslArgs + @("bash", "-lc", 'test -x "${CLEF_WSL_EXE:-$HOME/.local/bin/clef}" && echo OK')) 15000
    if ($WslClefExe -and $wslCheck.ExitCode -ne 0) { throw "Missing WSL compiler at $WslClefExe" }
    if ($wslCheck.ExitCode -eq 0 -and $wslCheck.Stdout.Trim() -eq "OK") {
        Write-Host "=== 3. Compile & execute native Linux (WSL2) VmSoaTest ==="
        $wslCmd = @'
set -euo pipefail
TMPD=$(mktemp -d /tmp/clef_vm_soa_w0.XXXXXX)
trap 'rm -rf "$TMPD"' EXIT
cat > "$TMPD/VmSoaTest.fidproj" <<'EOF'
[package]
name = "VmSoaTest"
version = "0.1.0"

[compilation]
target = "executable"

[platform]
word_size = 64

[dependencies]
Fidelity.PHG = { path = "/mnt/c/wk/ClefWorkspace/Fidelity.PHG/src/Fidelity.PHG/Fidelity.PHG.fidproj" }
Clef.Arena = { path = "/mnt/c/wk/ClefWorkspace/clef/src/Clef.Arena/Clef.Arena.fidproj" }

[build]
output_kind = "executable"
sources = [
    "Main.clef"
]
EOF
cp "__MAIN_WSL__" "$TMPD/Main.clef"
"${CLEF_WSL_EXE:-$HOME/.local/bin/clef}" compile "$TMPD/VmSoaTest.fidproj" --no-cache -o "$TMPD/VmSoaTest"
if command -v /usr/bin/time >/dev/null 2>&1; then
    /usr/bin/time -f "LINUX_MAX_RSS_KB=%M" "$TMPD/VmSoaTest"
else
    "$TMPD/VmSoaTest"
    echo "LINUX_MAX_RSS_KB=0"
fi
'@
        $mainWsl = "/mnt/" + $srcFile.Substring(0, 1).ToLowerInvariant() + $srcFile.Substring(2).Replace('\', '/')
        $wslCmd = $wslCmd.Replace("__MAIN_WSL__", $mainWsl).Replace("`r`n", "`n")
        $rl = Run-Proc "wsl" ($wslArgs + @("bash", "-lc", $wslCmd)) 120000
        if ($rl.ExitCode -ne 0) {
            Write-Host "[FAIL] native Linux VmSoaTest failed (exit=$($rl.ExitCode))" -ForegroundColor Red
            Write-Host $rl.Stdout
            Write-Host $rl.Stderr
            exit 1
        }
        $rssKb = 0
        if (($rl.Stdout + "`n" + $rl.Stderr) -match 'LINUX_MAX_RSS_KB=(\d+)') { $rssKb = [int]$Matches[1] }
        $rssMb = [Math]::Round($rssKb / 1024.0, 1)
        if ($rssMb -gt 128) {
            Write-Host "[FAIL] Linux Max RSS ${rssMb}MB > 128MB" -ForegroundColor Red
            exit 1
        }
        Write-Host "[PASS] native Linux (WSL2) VmSoaTest (exit=0, maxRSS=${rssMb}MB)" -ForegroundColor Green
        $pass++
    } else {
        Write-Host "[SKIP] WSL2 ~/.local/bin/clef not found" -ForegroundColor Yellow
    }
}

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}
Write-Host ""
Write-Host "Wave 0 VmSoaArena R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
exit 0
