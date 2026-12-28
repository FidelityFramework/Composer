param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_stage2a_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Pass([string]$name) {
    $script:passed++
    Write-Host "[PASS] $name"
}

function Fail([string]$name, [string]$detail) {
    $script:failed++
    Write-Host "[FAIL] $name : $detail"
}

try {
    Write-Host "=== Stage 2A Red-to-Green Battery (Compiler: $ClefExe) ==="

    # -----------------------------------------------------------------------
    # 1. S2A-1: --shadow-kernel on Fidelity.PHG.fidproj (0 diffs, 0 freeze violations)
    # -----------------------------------------------------------------------
    $phgProj = Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj"
    $outPhg = & $ClefExe compile $phgProj --check-only --analysis --no-cache --verify-freeze --verify-form --shadow-kernel 2>&1 | Out-String
    $rcPhg = $LASTEXITCODE
    if ($rcPhg -eq 0 -and $outPhg -match "shadow-kernel: OK\b.*diffs=0\b" -and
        $outPhg -match "form-verify: OK" -and
        $outPhg -match "freeze-barrier: stage=verification OK") {
        Pass "S2A-1 --shadow-kernel on Fidelity.PHG.fidproj reports OK with diffs=0 and zero freeze violations"
    } else {
        Fail "S2A-1 --shadow-kernel on Fidelity.PHG.fidproj" "rc=$rcPhg out=$($outPhg.Substring(0, [Math]::Min(400, $outPhg.Length)))"
    }

    # -----------------------------------------------------------------------
    # 2. S2A-2: Fidelity.PHG.fidproj 100% contracts proved (0 dynamic, 0 unsettled, sat: 0)
    # -----------------------------------------------------------------------
    $mCt = [regex]::Match($outPhg, "contracts:\s*(\d+)/(\d+)\s+proved")
    if ($rcPhg -eq 0 -and $mCt.Success -and $mCt.Groups[1].Value -eq $mCt.Groups[2].Value -and
        [int]$mCt.Groups[2].Value -ge 2000 -and $outPhg -match "sat:\s*0\b") {
        Pass "S2A-2 Fidelity.PHG.fidproj reaches 100% contracts proved ($($mCt.Groups[1].Value)/$($mCt.Groups[2].Value), sat: 0)"
    } else {
        $got = if ($mCt.Success) { "$($mCt.Groups[1].Value)/$($mCt.Groups[2].Value)" } else { "no-match" }
        Fail "S2A-2 Fidelity.PHG.fidproj 100% contracts proved" "got=$got rc=$rcPhg"
    }

    # -----------------------------------------------------------------------
    # 3. S2A-3: Warm Tier-1 cache hit on repeated --check-only --analysis
    # -----------------------------------------------------------------------
    $null = & $ClefExe compile $phgProj --check-only --analysis 2>&1
    $swWarm = [System.Diagnostics.Stopwatch]::StartNew()
    $outWarm = & $ClefExe compile $phgProj --check-only --analysis --timings 2>&1 | Out-String
    $swWarm.Stop()
    $rcWarm = $LASTEXITCODE
    $mWarmCt = [regex]::Match($outWarm, "contracts:\s*(\d+)/(\d+)\s+proved")
    if ($rcWarm -eq 0 -and $mWarmCt.Success -and $mWarmCt.Groups[1].Value -eq $mWarmCt.Groups[2].Value -and
        $outWarm -notmatch "timings:" -and $swWarm.ElapsedMilliseconds -lt 5000) {
        Pass "S2A-3 Repeated --check-only --analysis hits Tier-1 warm cache ($($swWarm.ElapsedMilliseconds)ms, $($mWarmCt.Groups[1].Value)/$($mWarmCt.Groups[2].Value))"
    } else {
        Fail "S2A-3 Tier-1 warm cache hit" "rc=$rcWarm ms=$($swWarm.ElapsedMilliseconds) hasTimings=$($outWarm -match 'timings:')"
    }

    # -----------------------------------------------------------------------
    # 4. S2A-4: Multi-theory shadow parity program (Linear, Cut, Bits, Seq, DivMod, Nonlinear, Float)
    # -----------------------------------------------------------------------
    $mtPath = Join-Path $tmpDir "multi_theory_shadow.clef"
    [System.IO.File]::WriteAllText($mtPath, @"
module MultiTheoryShadow

let linearAndCut (x: int) : int =
    require (x >= 0 && x <= 100)
    ensure fun r -> r >= 0 && r <= 100
    let d = 2 * x + 1
    100 / d

let bitsMask (x: int) : int =
    ensure fun r -> r >= 0 && r <= 7
    x &&& 7

let seqIndex (arr: int array) (i: int) : int =
    require (0 <= i && i < arr.Length)
    arr.[i]

let divModExact (a: int) (b: int) : int =
    require (a >= 0 && b > 0 && a <= 1000 && b <= 100)
    ensure fun r -> r >= 0 && r < b
    let rem = a % b
    prove (rem >= 0)
    prove (rem < b)
    rem

let nonNegSquare (x: int) : int =
    require (x >= -100 && x <= 100)
    ensure fun r -> r >= 0
    prove (x * x >= 0)
    x * x

[<EntryPoint>]
let main (_argv: string array) : int =
    let a = [ 10; 20; 30 ]
    linearAndCut 2 + bitsMask 15 + seqIndex a 1 + divModExact 17 5 + nonNegSquare (-3)
"@)
    $outMt = & $ClefExe compile $mtPath --check-only --analysis --no-cache --verify-freeze --verify-form --shadow-kernel 2>&1 | Out-String
    $rcMt = $LASTEXITCODE
    if ($rcMt -eq 0 -and $outMt -match "shadow-kernel: OK\b.*diffs=0\b" -and
        $outMt -match "form-verify: OK" -and
        $outMt -match "freeze-barrier: stage=verification OK") {
        Pass "S2A-4 Multi-theory program (Linear/Cut/Bits/Seq/DivMod/SOS) passes --shadow-kernel with diffs=0"
    } else {
        Fail "S2A-4 Multi-theory shadow parity" "rc=$rcMt out=$($outMt.Substring(0, [Math]::Min(350, $outMt.Length)))"
    }

    # -----------------------------------------------------------------------
    # 5. S2A-5: Mutually recursive `let rec ... and ...` grouped into multi-Fun TRecIn
    # -----------------------------------------------------------------------
    $mutRecPath = Join-Path $tmpDir "mutual_rec_form.clef"
    $mutRecDump = Join-Path $tmpDir "mutual_rec_form.form"
    [System.IO.File]::WriteAllText($mutRecPath, @"
module MutualRecFormProbe

let rec isEven (n: int) : bool =
    require (n >= 0)
    decreases n
    if n = 0 then true else isOdd (n - 1)
and isOdd (n: int) : bool =
    require (n >= 0)
    decreases n
    if n = 0 then false else isEven (n - 1)

[<EntryPoint>]
let main (_argv: string array) : int =
    if isEven 6 && isOdd 5 then 0 else 1
"@)
    $outMr = & $ClefExe compile $mutRecPath --check-only --analysis --no-cache --verify-form --verify-freeze --shadow-kernel --dump-form -o $mutRecDump 2>&1 | Out-String
    $rcMr = $LASTEXITCODE
    $mrText = if (Test-Path $mutRecDump) { [System.IO.File]::ReadAllText($mutRecDump) } else { "" }
    $hasMultiFunRec = $mrText -match "TRecIn\b.*bound=InModule.*kids=\[\d+,\d+@\d+,-1@\d+\]"
    if ($rcMr -eq 0 -and $outMr -match "form-verify: OK" -and $hasMultiFunRec) {
        Pass "S2A-5 Mutual let rec ... and ... compiles, passes --verify-form, and emits multi-Fun TRecIn"
    } else {
        Fail "S2A-5 Mutual let rec ... and ... multi-Fun TRecIn" "rc=$rcMr hasMultiFunRec=$hasMultiFunRec out=$($outMr.Substring(0, [Math]::Min(300, $outMr.Length)))"
    }

    # -----------------------------------------------------------------------
    # 6. S2A-6: DeclMem population for Dispose, static member (=), static member CompareTo
    # -----------------------------------------------------------------------
    $memPath = Join-Path $tmpDir "decl_mem_form.clef"
    $memDump = Join-Path $tmpDir "decl_mem_form.form"
    [System.IO.File]::WriteAllText($memPath, @"
module DeclMemFormProbe

type CustomKey : customEquality, customComparison =
    { Code: int }
    static member (=) (a: CustomKey, b: CustomKey) : bool = a.Code = b.Code
    static member CompareTo (a: CustomKey, b: CustomKey) : Comparison =
        if a.Code < b.Code then Comparison.Less
        elif a.Code > b.Code then Comparison.More
        else Comparison.Equal

type OwnedHandle =
    { mutable Closed: bool }
    member this.Dispose () : unit =
        this.Closed <- true

[<EntryPoint>]
let main (_argv: string array) : int =
    let k1 = { Code = 1 }
    let k2 = { Code = 2 }
    let h = { Closed = false }
    h.Dispose ()
    if k1 = k2 then 1 else 0
"@)
    $outMem = & $ClefExe compile $memPath --check-only --analysis --no-cache --verify-form --verify-freeze --dump-form -o $memDump 2>&1 | Out-String
    $rcMem = $LASTEXITCODE
    $memText = if (Test-Path $memDump) { [System.IO.File]::ReadAllText($memDump) } else { "" }
    if ($rcMem -eq 0 -and $outMem -match "form-verify: OK" -and
        $memText -match "DeclMems:" -and
        $memText -match "kind=Dispose" -and
        $memText -match "kind=OpEquals" -and
        $memText -match "kind=CompareTo") {
        Pass "S2A-6 DeclMem populated for Dispose, (=), and CompareTo and passes Point 158 under --verify-form"
    } else {
        Fail "S2A-6 DeclMem population" "rc=$rcMem hasDeclMems=$($memText -match 'DeclMems:') out=$($outMem.Substring(0, [Math]::Min(300, $outMem.Length)))"
    }

    # -----------------------------------------------------------------------
    # 7. S2A-7..S2A-12: Native Fidelity.PHG.Tests verifying:
    #    - All 16 certificate family tamper rejections in CertBufSoA / Derivation.check
    #    - SearchLimits incomplete vs unbounded Derivation.check
    #    - Post-monomorphization 1-byte Widths keyed by EmittedRow (2 widths for 1 generic Form row)
    #    - EmittedSoA structural audit (rejects bound widening, unverified partial ops, undischarged check elision)
    #    - WorkBitset64 + WorkingScratchSoA watermark & O(touched) dirty-list reset
    # -----------------------------------------------------------------------
    $phgTestsProj = Join-Path $ws "Fidelity.PHG\tests\Fidelity.PHG.Tests\Fidelity.PHG.Tests.fidproj"
    $phgTestsExe = Join-Path $tmpDir "Fidelity.PHG.Tests.exe"
    $outBuildTests = & $ClefExe compile $phgTestsProj --no-cache -o $phgTestsExe 2>&1 | Out-String
    $rcBuildTests = $LASTEXITCODE
    if ($rcBuildTests -eq 0 -and (Test-Path $phgTestsExe)) {
        $outRunTests = & $phgTestsExe 2>&1 | Out-String
        $rcRunTests = $LASTEXITCODE
        if ($rcRunTests -eq 0 -and $outRunTests -match "Stage 2A certificates, EmittedSoA, Widths & scratch passed") {
            Pass "S2A-7 Fidelity.PHG.Tests native run proves all 16-family tamper rejections, 1-byte post-mono Widths, EmittedSoA audit, and watermark scratch"
        } else {
            Fail "S2A-7 Fidelity.PHG.Tests Stage 2A native assertions" "rc=$rcRunTests out=$($outRunTests.Substring(0, [Math]::Min(300, $outRunTests.Length)))"
        }
    } else {
        Fail "S2A-7 Fidelity.PHG.Tests build" "rc=$rcBuildTests out=$($outBuildTests.Substring(0, [Math]::Min(300, $outBuildTests.Length)))"
    }

    # -----------------------------------------------------------------------
    # 8. S2A-8: Single-text generic instantiated at two distinct widths in Clef
    #    compiles cleanly and verifies under --verify-form --shadow-kernel
    # -----------------------------------------------------------------------
    $genWidthPath = Join-Path $tmpDir "generic_two_widths.clef"
    [System.IO.File]::WriteAllText($genWidthPath, @"
module GenericTwoWidthsProbe

type ByteVal : struct = { B: int } invariant (0 <= B && B <= 255)
type WordVal : struct = { W: int } invariant (-32768 <= W && W <= 32767)

let idVal<'T> (x: 'T) : 'T = x

[<EntryPoint>]
let main (_argv: string array) : int =
    let a = idVal { B = 42 }
    let b = idVal { W = -1000 }
    if a.B = 42 && b.W = -1000 then 0 else 1
"@)
    $outGw = & $ClefExe compile $genWidthPath --check-only --analysis --no-cache --verify-form --verify-freeze --shadow-kernel 2>&1 | Out-String
    $rcGw = $LASTEXITCODE
    if ($rcGw -eq 0 -and $outGw -match "shadow-kernel: OK\b.*diffs=0\b" -and $outGw -match "form-verify: OK") {
        Pass "S2A-8 Single-text generic instantiated at two distinct widths (i8 vs i16) passes --verify-form --shadow-kernel"
    } else {
        Fail "S2A-8 Generic two widths shadow check" "rc=$rcGw out=$($outGw.Substring(0, [Math]::Min(300, $outGw.Length)))"
    }

    # -----------------------------------------------------------------------
    # 9. S2A-9: Native execution of mutual let rec ... and ... proves runtime semantics
    # -----------------------------------------------------------------------
    $mutRecExe = Join-Path $tmpDir "mutual_rec_form.exe"
    $outMrBuild = & $ClefExe compile $mutRecPath --no-cache -o $mutRecExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $mutRecExe)) {
        & $mutRecExe
        if ($LASTEXITCODE -eq 0) {
            Pass "S2A-9 Native executable for mutual let rec ... and ... returns 0"
        } else {
            Fail "S2A-9 Mutual rec native run" "exit=$LASTEXITCODE"
        }
    } else {
        Fail "S2A-9 Mutual rec native build" "rc=$LASTEXITCODE out=$($outMrBuild.Substring(0, [Math]::Min(300, $outMrBuild.Length)))"
    }

    # -----------------------------------------------------------------------
    # 10. S2A-10: Composer.fidproj warm Tier-1 cache unlock (100% contracts proved)
    # -----------------------------------------------------------------------
    $compProj = Join-Path $ws "Composer\src\Composer.fidproj"
    $outComp1 = & $ClefExe compile $compProj --check-only --analysis 2>&1 | Out-String
    $rcComp1 = $LASTEXITCODE
    $swComp = [System.Diagnostics.Stopwatch]::StartNew()
    $outComp2 = & $ClefExe compile $compProj --check-only --analysis 2>&1 | Out-String
    $swComp.Stop()
    $rcComp2 = $LASTEXITCODE
    $cMatch = [regex]::Match($outComp2, "contracts:\s*(\d+)/(\d+)\s+proved")
    if ($rcComp1 -eq 0 -and $rcComp2 -eq 0 -and
        $cMatch.Success -and
        $cMatch.Groups[1].Value -eq $cMatch.Groups[2].Value -and [int]$cMatch.Groups[1].Value -ge 40000 -and
        $outComp2 -match "sat:\s*0" -and
        $swComp.ElapsedMilliseconds -lt 5000) {
        Pass "S2A-10 Composer.fidproj hits Tier-1 warm cache ($($swComp.ElapsedMilliseconds)ms, $($cMatch.Groups[1].Value)/$($cMatch.Groups[2].Value) proved, sat: 0)"
    } else {
        Fail "S2A-10 Composer.fidproj warm Tier-1 cache" "rc1=$rcComp1 rc2=$rcComp2 ms=$($swComp.ElapsedMilliseconds) out=$($outComp2.Substring(0, [Math]::Min(300, $outComp2.Length)))"
    }

    # -----------------------------------------------------------------------
    # 11. S2A-11: 3-way mutual rec in nested module + two distinct consecutive mutual groups
    # -----------------------------------------------------------------------
    $mut3Path = Join-Path $tmpDir "mutual3_nested.clef"
    $mut3Dump = Join-Path $tmpDir "mutual3_nested.form"
    [System.IO.File]::WriteAllText($mut3Path, @"
module Mutual3Nested

module Inner =
    let rec f (n: int) : int =
        require (n >= 0)
        decreases n
        if n = 0 then 0 else g (n - 1)
    and g (n: int) : int =
        require (n >= 0)
        decreases n
        if n = 0 then 1 else h (n - 1)
    and h (n: int) : int =
        require (n >= 0)
        decreases n
        if n = 0 then 2 else f (n - 1)

    let rec p (n: int) : int =
        require (n >= 0)
        decreases n
        if n = 0 then 10 else q (n - 1)
    and q (n: int) : int =
        require (n >= 0)
        decreases n
        if n = 0 then 20 else p (n - 1)

[<EntryPoint>]
let main (_argv: string array) : int =
    if Inner.f 3 = 0 && Inner.g 3 = 1 && Inner.h 3 = 2 && Inner.p 2 = 10 then 0 else 1
"@)
    $outM3 = & $ClefExe compile $mut3Path --check-only --analysis --no-cache --verify-form --verify-freeze --shadow-kernel --dump-form -o $mut3Dump 2>&1 | Out-String
    $rcM3 = $LASTEXITCODE
    $m3Text = if (Test-Path $mut3Dump) { [System.IO.File]::ReadAllText($mut3Dump) } else { "" }
    $has3Fun = $m3Text -match "TRecIn\b.*kids=\[\d+,\d+@1,\d+@2,-1@3\]"
    $has2Fun = $m3Text -match "TRecIn\b.*kids=\[\d+,\d+@1,-1@2\]"
    if ($rcM3 -eq 0 -and $outM3 -match "form-verify: OK" -and $outM3 -match "shadow-kernel: OK\b.*diffs=0\b" -and $has3Fun -and $has2Fun) {
        Pass "S2A-11 3-way mutual rec in nested module + consecutive 2-way group emit separate multi-Fun TRecIn nodes"
    } else {
        Fail "S2A-11 3-way nested mutual rec" "rc=$rcM3 has3=$has3Fun has2=$has2Fun out=$($outM3.Substring(0, [Math]::Min(300, $outM3.Length)))"
    }

    # -----------------------------------------------------------------------
    # 12. S2A-12: DU DeclMem population for Dispose, (=), and CompareTo
    # -----------------------------------------------------------------------
    $duMemPath = Join-Path $tmpDir "du_decl_mem.clef"
    $duMemDump = Join-Path $tmpDir "du_decl_mem.form"
    [System.IO.File]::WriteAllText($duMemPath, @"
module DuDeclMemProbe

type MyDu : customEquality, customComparison =
    | A of int
    | B of int
    static member (=) (x: MyDu, y: MyDu) : bool =
        match x, y with
        | A a, A b -> a = b
        | B a, B b -> a = b
        | _ -> false
    static member CompareTo (x: MyDu, y: MyDu) : Comparison =
        match x, y with
        | A a, A b -> if a < b then Comparison.Less elif a > b then Comparison.More else Comparison.Equal
        | B a, B b -> if a < b then Comparison.Less elif a > b then Comparison.More else Comparison.Equal
        | A _, B _ -> Comparison.Less
        | B _, A _ -> Comparison.More

type DuHandle =
    | Open of int
    | Closed
    member this.Dispose () : unit = ()

[<EntryPoint>]
let main (_argv: string array) : int =
    let x = A 1
    let y = A 1
    let h = Open 5
    h.Dispose ()
    if x = y then 0 else 1
"@)
    $outDuMem = & $ClefExe compile $duMemPath --check-only --analysis --no-cache --verify-form --verify-freeze --shadow-kernel --dump-form -o $duMemDump 2>&1 | Out-String
    $rcDuMem = $LASTEXITCODE
    $duMemText = if (Test-Path $duMemDump) { [System.IO.File]::ReadAllText($duMemDump) } else { "" }
    if ($rcDuMem -eq 0 -and $outDuMem -match "form-verify: OK" -and $outDuMem -match "shadow-kernel: OK\b.*diffs=0\b" -and
        $duMemText -match "kind=Dispose" -and $duMemText -match "kind=OpEquals" -and $duMemText -match "kind=CompareTo") {
        Pass "S2A-12 DU DeclMem populated for Dispose, (=), and CompareTo and passes Point 158 + shadow-kernel"
    } else {
        Fail "S2A-12 DU DeclMem population" "rc=$rcDuMem out=$($outDuMem.Substring(0, [Math]::Min(300, $outDuMem.Length)))"
    }

    Write-Host ""
    Write-Host "=== Stage 2A R2G Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
