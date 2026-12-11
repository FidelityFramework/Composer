param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_vm_soa_w1_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Build-Balanced([string[]]$Items, [string]$Op) {
    if ($Items.Count -eq 1) { return $Items[0] }
    $mid = [int]($Items.Count / 2)
    $l = Build-Balanced $Items[0..($mid-1)] $Op
    $r = Build-Balanced $Items[$mid..($Items.Count-1)] $Op
    return "($l $Op $r)"
}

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

# 1. CDCL > 256 boolean variables: 280-var propositional equivalence chain tautology (requires Tseitin + CDCL, cannot unit-propagate!)
#    ((p0 <=> p1) && (p1 <=> p2) && ... && (p278 <=> p279)) ==> (p0 <=> p279)
#    Encoded as: not (conj) || ((a.[0] > 0) = (a.[279] > 0))
$eqClauses = [System.Collections.Generic.List[string]]::new()
for ($i = 0; $i -lt 279; $i++) {
    $eqClauses.Add("((a.[$i] <= 0 || a.[$($i+1)] > 0) && (a.[$($i+1)] <= 0 || a.[$i] > 0))")
}
$eqPrem = Build-Balanced $eqClauses.ToArray() "&&"
$cdclSrc = @"
module W1Cdcl280
let cdcl280 (a: int array) : int =
    require (a.Length >= 280)
    ensure fun r -> not ($eqPrem) || ((a.[0] <= 0 || a.[279] > 0) && (a.[279] <= 0 || a.[0] > 0))
    0
[<EntryPoint>]
let main (args: string array) : int = 0
"@
Run-Check "w1_cdcl_280var_equiv_tautology" $cdclSrc

# 2. CDCL LBD learnt-clause GC stress: Pigeonhole Principle PHP(6,5) UNSAT (30 vars, 81 clauses -> thousands of conflicts & LBD GC)
$pClauses = [System.Collections.Generic.List[string]]::new()
for ($i = 0; $i -lt 6; $i++) {
    $hTerms = @()
    for ($h = 0; $h -lt 5; $h++) { $hTerms += "(p.[$($i*5+$h)] > 0)" }
    $pClauses.Add("(" + ($hTerms -join " || ") + ")")
}
for ($h = 0; $h -lt 5; $h++) {
    for ($i = 0; $i -lt 6; $i++) {
        for ($j = $i + 1; $j -lt 6; $j++) {
            $pClauses.Add("(p.[$($i*5+$h)] <= 0 || p.[$($j*5+$h)] <= 0)")
        }
    }
}
$phpForm = Build-Balanced $pClauses.ToArray() "&&"
$phpSrc = @"
module W1CdclPhp65
let php65 (p: int array) : int =
    require (p.Length >= 30)
    ensure fun r -> not ($phpForm)
    0
[<EntryPoint>]
let main (args: string array) : int = 0
"@
Run-Check "w1_cdcl_php65_lbd_gc" $phpSrc

# 3. CutSAT > 64 variables (75 vars) & > 256 constraints (~372 linear inequalities + integer cut 2*v0 >= 1 => v0 >= 1)
$csLines = [System.Collections.Generic.List[string]]::new()
$csLines.Add("module W1CutSat75")
$csLines.Add("let cutsat75 (a: int array) : int =")
$csLines.Add("    require (a.Length >= 80)")
$csLines.Add("    ensure fun r -> r >= 1")
for ($i = 0; $i -lt 75; $i++) {
    $csLines.Add("    let v$i = a.[$i]")
}
$csConds = [System.Collections.Generic.List[string]]::new()
$csConds.Add("(v0 + v0 >= 1)")
for ($i = 0; $i -lt 75; $i++) {
    $csConds.Add("(v$i >= 0)")
    $csConds.Add("(v$i <= 10)")
}
for ($i = 0; $i -lt 74; $i++) {
    $csConds.Add("(v$i <= v$($i+1))")
    $csConds.Add("(v$i + v$($i+1) <= 20)")
}
for ($i = 0; $i -lt 73; $i++) {
    $csConds.Add("(v$i <= v$($i+2))")
}
$csBalanced = Build-Balanced $csConds.ToArray() "&&"
$csLines.Add("    if $csBalanced then v74 else 1")
$csLines.Add("[<EntryPoint>]")
$csLines.Add("let main (args: string array) : int = 0")
Run-Check "w1_cutsat_75var_372ineq" ([string]::Join("`n", $csLines))

# 4. CcPool > 128 nested if frames (150 nested ifs): NEGATIVE soundness check — must NOT skip checking past depth 48 and must NOT leak `then` facts past CC_POOL_MAX=128!
$poolNegLines = [System.Collections.Generic.List[string]]::new()
$poolNegLines.Add("module W1CcPool150Neg")
$poolNegLines.Add("let deepIf150Leak (a: int array) : int =")
$poolNegLines.Add("    require (a.Length >= 160)")
$poolNegLines.Add("    ensure fun r -> r > 0")
for ($i = 0; $i -lt 150; $i++) {
    $pad = "    " * ($i + 1)
    $poolNegLines.Add("${pad}if a.[$i] > 0 then")
}
$poolNegLines.Add(("    " * 151) + "a.[149]")
for ($i = 149; $i -ge 0; $i--) {
    $pad = "    " * ($i + 1)
    if ($i -eq 135) {
        $poolNegLines.Add("${pad}else a.[140]")
    } else {
        $poolNegLines.Add("${pad}else 1")
    }
}
$poolNegLines.Add("[<EntryPoint>]")
$poolNegLines.Add("let main (args: string array) : int = 0")
Run-Check "w1_ccpool_150_no_leak_neg" ([string]::Join("`n", $poolNegLines)) -ExpectFail -ExpectDiag "CCS8483"

# 5. CcPool > 128 nested if frames (150 nested ifs): POSITIVE check — proves inner `a.[0] + a.[149] > 0` and outer else `a.[135] <= 0` with `sat: 0`!
$poolPosLines = [System.Collections.Generic.List[string]]::new()
$poolPosLines.Add("module W1CcPool150Pos")
$poolPosLines.Add("let deepIf150Pos (a: int array) : int =")
$poolPosLines.Add("    require (a.Length >= 160 && a.[0] <= 1000000 && a.[149] <= 1000000)")
$poolPosLines.Add("    ensure fun r -> r > 0")
for ($i = 0; $i -lt 150; $i++) {
    $pad = "    " * ($i + 1)
    $poolPosLines.Add("${pad}if a.[$i] > 0 then")
}
$poolPosLines.Add(("    " * 151) + "a.[0] + a.[149]")
for ($i = 149; $i -ge 0; $i--) {
    $pad = "    " * ($i + 1)
    if ($i -eq 135) {
        $poolPosLines.Add("${pad}else if a.[135] <= 0 then 1 else 0")
    } else {
        $poolPosLines.Add("${pad}else 1")
    }
}
$poolPosLines.Add("[<EntryPoint>]")
$poolPosLines.Add("let main (args: string array) : int = 0")
Run-Check "w1_ccpool_150_nested_if_pos" ([string]::Join("`n", $poolPosLines))

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}
Write-Host ""
Write-Host "Wave 1 VmSoaArena R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    Write-Host "Failed: $($failures -join ', ')" -ForegroundColor Red
    exit 1
}
exit 0
