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

$tmpDir = Join-Path $env:TEMP ("clef_track2_r2g_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

Write-Host "=== Track 2 Red-to-Green Suite (CcPoolStore LIFO Slab, FeVarSoA 6-Col Packing, E-Graph Blit Trim) ==="

try {
    # ------------------------------------------------------------------
    # T2-01: Structural & Memory Footprint Targets (ContractChecker + ProofKernel)
    # ------------------------------------------------------------------
    Write-Host "`n[T2-01] CcPoolStore LIFO slab <= 1M ints & FeVarSoA 6-col packing"
    $ccSrc = (Get-ChildItem (Join-Path $PSScriptRoot '..\..\clef\src\Clef.Compiler.Service\Verification\Contracts\*.clef') | ForEach-Object { [System.IO.File]::ReadAllText($_.FullName) }) -join "`n"
    $pkSrc = (Get-ChildItem (Join-Path $PSScriptRoot '..\..\clef\src\Clef.Compiler.Service\Verification\ProofKernel\*.clef') | ForEach-Object { [System.IO.File]::ReadAllText($_.FullName) }) -join "`n"
    $poolLenMatch = [regex]::Match($ccSrc, 'let literal CC_POOL_LEN\s*=\s*(\d+)')
    $poolLen = if ($poolLenMatch.Success) { [int]$poolLenMatch.Groups[1].Value } else { 99999999 }
    Assert-True ($poolLen -le 1048576) "T2-01a: CC_POOL_LEN <= 1,048,576 ints (<=8 MB) via compact LIFO slab (actual=$poolLen)"
    Assert-True ($ccSrc.Contains("SlabTop") -and $ccSrc.Contains("SlabBase") -and $ccSrc.Contains("FrameOff")) "T2-01b: CcPoolRegion defines compact LIFO slab slots (SlabTop, FrameOff, SlabBase)"
    $feStrideMatch = [regex]::Match($pkSrc, 'let literal FE_STRIDE\s*=\s*(\d+)')
    $feStride = if ($feStrideMatch.Success) { [int]$feStrideMatch.Groups[1].Value } else { 99 }
    Assert-True ($feStride -eq 6) "T2-01c: FE_STRIDE packed from 8 to 6 columns (actual=$feStride)"
    Assert-True ($pkSrc.Contains("fe_flags_pack_roundtrip") -and $pkSrc.Contains("Flags  : View<int>")) "T2-01d: FeVarSoA packs HasLo/HasHi/Neq0 into Flags with static roundtrip proof"
    Assert-True ($ccSrc.Contains("dirtyWords")) "T2-01e: ccBlitEgSparse trims dirty-bit header blits to live dirtyWords"

    # ------------------------------------------------------------------
    # T2-02: Deep nested branching + 20-arm match LIFO slab stress (sat: 0)
    # ------------------------------------------------------------------
    Write-Host "`n[T2-02] Deep nested branching & 20-arm match LIFO slab stress"
    $t2File = Join-Path $tmpDir "t2_deep.clef"
    $t2Src = @"
module T2Deep
let deepIf (a: int) (b: int) (c: int) (d: int) (arr: int array) : int =
    require (arr.Length >= 16 && a >= 0 && a <= 100 && b >= 0 && b <= 100 && c >= 0 && c <= 100 && d >= 0 && d <= 100)
    ensure fun r -> r >= 0 && r <= 400
    if a > 10 then
        if b > 10 then
            if c > 10 then
                if d > 10 then
                    let _ = arr.[0]
                    if a < 50 then
                        if b < 50 then a + b + c + d
                        else a + b
                    else
                        if c < 50 then c + d
                        else a + d
                else a + b + c
            else
                if d > 5 then a + b + d
                else a + b
        else
            if c > 5 then a + c
            else a
    else
        if b > 5 then
            if c > 5 then b + c
            else b
        else
            if d > 5 then d
            else 0

let match20 (k: int) (x: int) : int =
    require (k >= 0 && k <= 25 && x >= 0 && x <= 100)
    ensure fun r -> r >= 0 && r <= 200
    match k with
    | 0 -> x + 0
    | 1 -> x + 1
    | 2 -> x + 2
    | 3 -> x + 3
    | 4 -> x + 4
    | 5 -> x + 5
    | 6 -> x + 6
    | 7 -> x + 7
    | 8 -> x + 8
    | 9 -> x + 9
    | 10 -> x + 10
    | 11 -> x + 11
    | 12 -> x + 12
    | 13 -> x + 13
    | 14 -> x + 14
    | 15 -> x + 15
    | 16 -> x + 16
    | 17 -> x + 17
    | 18 -> x + 18
    | 19 -> x + 19
    | _ ->
        prove (k <> 0 && k <> 10 && k <> 19)
        x + 20
"@
    [System.IO.File]::WriteAllText($t2File, $t2Src)
    $r2 = Invoke-ClefCheck $t2File
    Assert-True ($r2.ExitCode -eq 0 -and $r2.Output.Contains("sat: 0")) "T2-02: Deep nested if + 20-arm match prove cleanly with sat: 0 (rc=$($r2.ExitCode))"

    # ------------------------------------------------------------------
    # T2-03: Packed FeVarSoA.Flags (HasLo strict/closed, HasHi strict/closed, Neq0)
    # ------------------------------------------------------------------
    Write-Host "`n[T2-03] FeVarSoA packed Flags strict/closed & Neq0 soundness (pos + neg)"
    $t3Pos = Join-Path $tmpDir "t2_flags_pos.clef"
    [System.IO.File]::WriteAllText($t3Pos, @"
module T2FlagsPos
let strictLo (x: int) : int =
    require (x > 0 && x < 10)
    ensure fun r -> r >= 1 && r <= 9
    x
let neqZeroDiv (x: int) : int =
    require (x <> 0)
    100 / x
let closedRange (x: int) : int =
    require (x >= 2 && x <= 8 && x <> 0)
    ensure fun r -> r >= 2 && r <= 8
    let _ = 100 / x
    x
"@)
    $r3p = Invoke-ClefCheck $t3Pos
    Assert-True ($r3p.ExitCode -eq 0 -and $r3p.Output.Contains("obligations: 2/2 discharged")) "T2-03a: Strict/closed bounds & Neq0 div-by-zero discharge cleanly (rc=$($r3p.ExitCode))"

    $t3Neg1 = Join-Path $tmpDir "t2_flags_neg1.clef"
    [System.IO.File]::WriteAllText($t3Neg1, @"
module T2FlagsNeg1
let closedNotStrict (x: int) : int =
    require (x >= 0 && x <= 10)
    ensure fun r -> r >= 1
    x
"@)
    $r3n1 = Invoke-ClefCheck $t3Neg1
    Assert-True ($r3n1.ExitCode -ne 0 -and $r3n1.Output.Contains("CCS8483")) "T2-03b: Closed HasLo (>=0) does NOT prove strict (>=1) (CCS8483)"

    $t3Neg2 = Join-Path $tmpDir "t2_flags_neg2.clef"
    [System.IO.File]::WriteAllText($t3Neg2, @"
module T2FlagsNeg2
let closedHiNotStrict (x: int) : int =
    require (x >= 0 && x <= 10)
    ensure fun r -> r <= 9
    x
"@)
    $r3n2 = Invoke-ClefCheck $t3Neg2
    Assert-True ($r3n2.ExitCode -ne 0 -and $r3n2.Output.Contains("CCS8483")) "T2-03c: Closed HasHi (<=10) does NOT prove strict (<=9) (CCS8483)"

    $t3Neg3 = Join-Path $tmpDir "t2_flags_neg3.clef"
    [System.IO.File]::WriteAllText($t3Neg3, @"
module T2FlagsNeg3
let noBranchLeak (x: int) (flag: bool) : int =
    require (x >= 0 && x <= 10)
    ensure fun r -> r >= 1
    if flag then
        if x > 0 then x else 1
    else
        x
"@)
    $r3n3 = Invoke-ClefCheck $t3Neg3
    Assert-True ($r3n3.ExitCode -ne 0 -and $r3n3.Output.Contains("CCS8483")) "T2-03d: Strict bound in then-branch does NOT leak across ccPoolRestore into else-branch (CCS8483)"

    # ------------------------------------------------------------------
    # T2-04: E-graph sparse restore & branch isolation (pos + neg)
    # ------------------------------------------------------------------
    Write-Host "`n[T2-04] E-graph sparse restore & branch isolation"
    $t4Pos = Join-Path $tmpDir "t2_eg_pos.clef"
    [System.IO.File]::WriteAllText($t4Pos, @"
module T2EgPos
type Box = | Empty | Full of int
let egMatch (b: Box) (flag: bool) : int =
    ensure fun r -> r >= 0
    match b with
    | Empty -> 0
    | Full v ->
        if v >= 0 then
            if flag then v else v
        else 0
"@)
    $r4p = Invoke-ClefCheck $t4Pos
    Assert-True ($r4p.ExitCode -eq 0 -and $r4p.Output.Contains("sat: 0")) "T2-04a: E-graph ADT match + nested branches prove cleanly with sat: 0"

    $t4Neg = Join-Path $tmpDir "t2_eg_neg.clef"
    [System.IO.File]::WriteAllText($t4Neg, @"
module T2EgNeg
let egNoLeak (a: int) (b: int) (flag: bool) : int =
    require (a >= 0 && a <= 100 && b >= 0 && b <= 100)
    ensure fun r -> r = b
    if flag then
        if a = b then a else b
    else
        a
"@)
    $r4n = Invoke-ClefCheck $t4Neg
    Assert-True ($r4n.ExitCode -ne 0 -and $r4n.Output.Contains("CCS8483")) "T2-04b: E-graph equality in then-branch does NOT leak into else-branch (CCS8483)"

} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`n=== Track 2 R2G Summary: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
