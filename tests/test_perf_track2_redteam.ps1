$ErrorActionPreference = "Stop"

$clefExe = Join-Path $env:LOCALAPPDATA "Clef\bin\clef.exe"
if (-not (Test-Path $clefExe)) { throw "Missing $clefExe" }

$passed = 0
$failed = 0
function Assert-True([bool]$cond, [string]$msg) {
    if ($cond) {
        Write-Host "  [PASS] $msg"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $msg" -ForegroundColor Red
        $script:failed++
    }
}

function Invoke-ClefCheck([string]$srcFile) {
    $out = (& $clefExe compile $srcFile --check-only --analysis --no-cache 2>&1 | Out-String)
    $rc = $LASTEXITCODE
    return @{ ExitCode = $rc; Output = $out }
}

$tmpDir = Join-Path $env:TEMP ("clef_track2_rt_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

Write-Host "=== Track 2 Adversarial Red-Team Suite ==="

try {
    # ------------------------------------------------------------------
    # RT2-01: Neq0 2-bit tags (0/1/2/3: div-by-zero, divisibility n%4=0, odd k%2<>0)
    # ------------------------------------------------------------------
    Write-Host "`n[RT2-01] FeVarSoA.Flags 2-bit Neq0 tags (1, 2, 3) & cross-bit independence"
    $rt1Pos = Join-Path $tmpDir "rt2_flags_pos.clef"
    [System.IO.File]::WriteAllText($rt1Pos, @"
module Rt2FlagsPos
let divAndParity (n: int) (k: int) (flag: bool) : int =
    require (n >= 4 && n <= 1000 && n % 4 = 0 && k >= 1 && k <= 100 && k % 2 <> 0)
    ensure fun r -> r >= 1
    let a = 100 / n
    let b = 100 / k
    if flag then
        prove (n % 4 = 0 && k % 2 <> 0)
        if n > 4 && n < 1000 then
            prove (n >= 5 && n <= 999)
            a + b + 1
        else a + b + 1
    else
        prove (n % 4 = 0 && k % 2 <> 0)
        a + b + 1
"@)
    $r1p = Invoke-ClefCheck $rt1Pos
    $allDisch1 = ($r1p.Output -match 'obligations: (\d+)/(\d+) discharged' -and [int]$Matches[1] -ge 2 -and $Matches[1] -eq $Matches[2])
    Assert-True ($r1p.ExitCode -eq 0 -and $allDisch1 -and $r1p.Output.Contains("sat: 0")) "RT2-01a: Neq0=1/2/3 & strict HasLo/HasHi survive LIFO push/restore without cross-bit clobbering (rc=$($r1p.ExitCode))"

    $rt1Neg = Join-Path $tmpDir "rt2_flags_neg.clef"
    [System.IO.File]::WriteAllText($rt1Neg, @"
module Rt2FlagsNeg
let divLeak (n: int) (flag: bool) : int =
    require (n >= 0 && n <= 100)
    if flag then
        if n % 4 = 0 then 1 else 0
    else
        prove (n % 4 = 0)
        0
"@)
    $r1n = Invoke-ClefCheck $rt1Neg
    Assert-True ($r1n.ExitCode -ne 0 -and $r1n.Output.Contains("CCS8483")) "RT2-01b: Neq0=2 divisibility in then-branch does NOT leak into else-branch (CCS8483)"

    # ------------------------------------------------------------------
    # RT2-02: Guarded vs unguarded 30-arm match (ccPoolRewindTop slab hygiene)
    # ------------------------------------------------------------------
    Write-Host "`n[RT2-02] 30-arm match with guarded arm (ccPoolRewindTop slab reuse + soundness)"
    $rt2Pos = Join-Path $tmpDir "rt2_match30_pos.clef"
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("module Rt2Match30")
    [void]$sb.AppendLine("let match30 (k: int) (x: int) : int =")
    [void]$sb.AppendLine("    require (k >= 0 && k <= 40 && x >= 0 && x <= 100)")
    [void]$sb.AppendLine("    ensure fun r -> r >= 0 && r <= 200")
    [void]$sb.AppendLine("    match k with")
    for ($i = 0; $i -lt 28; $i++) {
        [void]$sb.AppendLine("    | $i -> x + $i")
    }
    [void]$sb.AppendLine("    | n when n > 35 -> x + 35")
    [void]$sb.AppendLine("    | _ ->")
    [void]$sb.AppendLine("        prove (k <> 0 && k <> 14 && k <> 27)")
    [void]$sb.AppendLine("        x + 30")
    [System.IO.File]::WriteAllText($rt2Pos, $sb.ToString())
    $r2p = Invoke-ClefCheck $rt2Pos
    Assert-True ($r2p.ExitCode -eq 0 -and $r2p.Output.Contains("sat: 0")) "RT2-02a: 30-arm match with guarded arm discharges cleanly with sat: 0"

    $rt2Neg = Join-Path $tmpDir "rt2_match_guard_neg.clef"
    [System.IO.File]::WriteAllText($rt2Neg, @"
module Rt2MatchGuardNeg
let guardNotNegated (k: int) (flag: bool) : int =
    require (k >= 0 && k <= 10)
    match k with
    | 5 when flag -> 1
    | _ ->
        prove (k <> 5)
        0
"@)
    $r2n = Invoke-ClefCheck $rt2Neg
    Assert-True ($r2n.ExitCode -ne 0 -and $r2n.Output.Contains("CCS8483")) "RT2-02b: Guarded match arm is NOT negated into fallback arm (CCS8483)"

    # ------------------------------------------------------------------
    # RT2-03: Deep 32-level nested if/else with live arrays + bounds (LIFO slab depth)
    # ------------------------------------------------------------------
    Write-Host "`n[RT2-03] 32-level nested if/else LIFO slab stress"
    $rt3File = Join-Path $tmpDir "rt2_deep32.clef"
    $sb3 = New-Object System.Text.StringBuilder
    [void]$sb3.AppendLine("module Rt2Deep32")
    [void]$sb3.AppendLine("let deep32 (x: int) (arr: int array) : int =")
    [void]$sb3.AppendLine("    require (x >= 0 && x <= 100 && arr.Length >= 40)")
    [void]$sb3.AppendLine("    ensure fun r -> r >= 0 && r <= 200")
    for ($d = 0; $d -lt 32; $d++) {
        $pad = "    " * ($d + 1)
        [void]$sb3.AppendLine("${pad}if x > $d then")
    }
    $deepPad = "    " * 33
    [void]$sb3.AppendLine("${deepPad}let _ = arr.[31]")
    [void]$sb3.AppendLine("${deepPad}x + 32")
    for ($d = 31; $d -ge 0; $d--) {
        $pad = "    " * ($d + 1)
        [void]$sb3.AppendLine("${pad}else x + $d")
    }
    [System.IO.File]::WriteAllText($rt3File, $sb3.ToString())
    $r3 = Invoke-ClefCheck $rt3File
    Assert-True ($r3.ExitCode -eq 0 -and $r3.Output.Contains("sat: 0")) "RT2-03: 32-level nested if/else LIFO slab discharges cleanly with sat: 0 (rc=$($r3.ExitCode))"

    # ------------------------------------------------------------------
    # RT2-04: E-graph > 64 nodes (dirtyWords=2) restoring back to outer scope (dirtyWords=1)
    # ------------------------------------------------------------------
    Write-Host "`n[RT2-04] E-graph >64 nodes (dirtyWords=2 -> dirtyWords=1 restore isolation)"
    $rt4Pos = Join-Path $tmpDir "rt2_eg70_pos.clef"
    $sb4 = New-Object System.Text.StringBuilder
    [void]$sb4.AppendLine("module Rt2Eg70Pos")
    [void]$sb4.AppendLine("type Pair = { a: int; b: int }")
    [void]$sb4.AppendLine("let eg70 (p: Pair) (flag: bool) : int =")
    [void]$sb4.AppendLine("    require (p.a >= 0 && p.a <= 50 && p.b >= 0 && p.b <= 50)")
    [void]$sb4.AppendLine("    ensure fun r -> r >= 0 && r <= 200")
    [void]$sb4.AppendLine("    if flag then")
    for ($i = 1; $i -le 70; $i++) {
        [void]$sb4.AppendLine("        let v$i = p.a + $i")
    }
    [void]$sb4.AppendLine("        prove (v70 = p.a + 70)")
    [void]$sb4.AppendLine("        p.a + p.b")
    [void]$sb4.AppendLine("    else")
    [void]$sb4.AppendLine("        p.a + p.b")
    [System.IO.File]::WriteAllText($rt4Pos, $sb4.ToString())
    $r4p = Invoke-ClefCheck $rt4Pos
    Assert-True ($r4p.ExitCode -eq 0 -and $r4p.Output.Contains("sat: 0")) "RT2-04a: >64-node e-graph branch restores cleanly to outer scope with sat: 0"

    $rt4Neg = Join-Path $tmpDir "rt2_eg70_neg.clef"
    $sb4n = New-Object System.Text.StringBuilder
    [void]$sb4n.AppendLine("module Rt2Eg70Neg")
    [void]$sb4n.AppendLine("type Pair = { a: int; b: int }")
    [void]$sb4n.AppendLine("let eg70Leak (p: Pair) (flag: bool) : int =")
    [void]$sb4n.AppendLine("    require (p.a >= 0 && p.a <= 50 && p.b >= 0 && p.b <= 50)")
    [void]$sb4n.AppendLine("    ensure fun r -> r = p.b")
    [void]$sb4n.AppendLine("    if flag then")
    for ($i = 1; $i -le 70; $i++) {
        [void]$sb4n.AppendLine("        let v$i = p.a + $i")
    }
    [void]$sb4n.AppendLine("        if p.a = p.b then p.a else p.b")
    [void]$sb4n.AppendLine("    else")
    [void]$sb4n.AppendLine("        p.a")
    [System.IO.File]::WriteAllText($rt4Neg, $sb4n.ToString())
    $r4n = Invoke-ClefCheck $rt4Neg
    Assert-True ($r4n.ExitCode -ne 0 -and $r4n.Output.Contains("CCS8483")) "RT2-04b: >64-node e-graph equality does NOT leak across dirtyWords 2->1 restore (CCS8483)"

} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`n=== Track 2 Red-Team Summary: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
