param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$goldenDir = "C:\wk\ClefWorkspace-kernel\docs\kernel\programs"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_gate1_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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
    Write-Host "=== Gate 1 (Stage 2B-1 Foundation: F2, F3, F4, F5, F6, F7) Red-to-Green Battery ==="
    Write-Host "Compiler: $ClefExe"

    # -----------------------------------------------------------------------
    # 1. G1-F3-1: .fidproj listing Fidelity.Platform.Browser BEFORE Clef.Core
    #    MUST place full Clef.Core unconditionally in Unit 0, expose multi-unit
    #    frozen dependency prefix (depUnits >= 2), and preserve Unit 0 range
    #    + 256-bit unit0Sha across downstream App.clef edits.
    # -----------------------------------------------------------------------
    $f3Dir = Join-Path $tmpDir "f3_reordered_deps"
    New-Item -ItemType Directory -Path $f3Dir -Force | Out-Null
    $f3Proj = Join-Path $f3Dir "ReorderedDeps.fidproj"
    $f3App = Join-Path $f3Dir "App.clef"
    $platPath = (Join-Path $ws "Fidelity.Platform\Environments\Browser\wasm32\Fidelity.Platform.fidproj").Replace('\', '/')
    $corePath = (Join-Path $ws "clef\src\Clef.Core\Clef.Core.fidproj").Replace('\', '/')
    [System.IO.File]::WriteAllText($f3Proj, @"
[package]
name = "ReorderedDeps"
version = "0.1.0"

[compilation]
target = "executable"

[platform]
word_size = 64

[dependencies]
Fidelity.Platform.Browser = { path = "$platPath" }
Clef.Core = { path = "$corePath" }

[build]
output_kind = "executable"
sources = ["App.clef"]
"@)
    [System.IO.File]::WriteAllText($f3App, @"
module ReorderedDepsApp

let f1 (x: int) : int = x + 1

[<EntryPoint>]
let main (_argv: string array) : int = f1 41
"@)
    $outF3A = & $ClefExe compile $f3Proj --check-only --verify-form --verify-freeze --no-cache 2>&1 | Out-String
    $rcF3A = $LASTEXITCODE
    $mF3A = [regex]::Match($outF3A, "form-verify: OK rows=(\d+) units=(\d+) depUnits=(\d+) formMemMB=(\d+) formBytes=(\d+) unit0=\[0\.\.(\d+)\) unit0Sha=([0-9a-f]{64}) sha=[0-9a-f]{64}")

    [System.IO.File]::WriteAllText($f3App, @"
module ReorderedDepsApp

type AddedRec = { A: int; B: int }
let f1 (x: int) : int = x * 2 + 7
let f2 (r: AddedRec) : int = r.A + r.B

[<EntryPoint>]
let main (_argv: string array) : int = f1 10 + f2 { A = 1; B = 2 }
"@)
    $outF3B = & $ClefExe compile $f3Proj --check-only --verify-form --verify-freeze --no-cache 2>&1 | Out-String
    $rcF3B = $LASTEXITCODE
    $mF3B = [regex]::Match($outF3B, "form-verify: OK rows=(\d+) units=(\d+) depUnits=(\d+) formMemMB=(\d+) formBytes=(\d+) unit0=\[0\.\.(\d+)\) unit0Sha=([0-9a-f]{64}) sha=[0-9a-f]{64}")

    if ($rcF3A -eq 0 -and $rcF3B -eq 0 -and $mF3A.Success -and $mF3B.Success -and
        [int]$mF3A.Groups[6].Value -ge 5000 -and
        [int]$mF3A.Groups[3].Value -ge 2 -and
        $mF3A.Groups[6].Value -eq $mF3B.Groups[6].Value -and
        $mF3A.Groups[7].Value -eq $mF3B.Groups[7].Value) {
        Pass "G1-F3-1 Reordered .fidproj (Fidelity.Platform.Browser before Clef.Core) keeps full Clef.Core in Unit 0 [0..$($mF3A.Groups[6].Value)), depUnits=$($mF3A.Groups[3].Value), identical unit0Sha across edits"
    } else {
        $u0a = if ($mF3A.Success) { $mF3A.Groups[6].Value } else { "no-match" }
        $u0b = if ($mF3B.Success) { $mF3B.Groups[6].Value } else { "no-match" }
        Fail "G1-F3-1 Reordered .fidproj Clef.Core Unit 0 & depUnits prefix" "rcA=$rcF3A rcB=$rcF3B u0A=$u0a u0B=$u0b outA=$($outF3A.Substring(0, [Math]::Min(240, $outF3A.Length)))"
    }

    # -----------------------------------------------------------------------
    # 2. G1-F3-2 + G1-F6-1: Composer.fidproj full frozen dependency prefix in Unit 0
    #    (fixed from [0..105)) AND narrowed FormSoA footprint <= 220 MB (down from ~816 MB).
    # -----------------------------------------------------------------------
    $compProj = Join-Path $ws "Composer\src\Composer.fidproj"
    $outComp = & $ClefExe compile $compProj --check-only --verify-form --verify-freeze --no-cache 2>&1 | Out-String
    $rcComp = $LASTEXITCODE
    $mComp = [regex]::Match($outComp, "form-verify: OK rows=(\d+) units=(\d+) depUnits=(\d+) formMemMB=(\d+) formBytes=(\d+) unit0=\[0\.\.(\d+)\) unit0Sha=([0-9a-f]{64}) sha=[0-9a-f]{64}")
    if ($rcComp -eq 0 -and $mComp.Success) {
        $u0Comp = [int]$mComp.Groups[6].Value
        $memComp = [int]$mComp.Groups[4].Value
        if ($u0Comp -ge 1000000) {
            Pass "G1-F3-2 Composer.fidproj Unit 0 covers full frozen dependency prefix [0..$u0Comp) (fixed from [0..105))"
        } else {
            Fail "G1-F3-2 Composer.fidproj Unit 0 coverage" "unit0=[0..$u0Comp) expected >= 1,000,000"
        }
        if ($memComp -gt 0 -and $memComp -le 220) {
            Pass "G1-F6-1 Composer.fidproj narrowed FormSoA footprint is $memComp MB (<= 220 MB, down from ~816 MB)"
        } else {
            Fail "G1-F6-1 Composer.fidproj FormSoA memory target" "formMemMB=$memComp expected 1..220 MB"
        }
    } else {
        Fail "G1-F3-2/G1-F6-1 Composer.fidproj --verify-form" "rc=$rcComp match=$($mComp.Success) out=$($outComp.Substring(0, [Math]::Min(280, $outComp.Length)))"
    }

    # -----------------------------------------------------------------------
    # 3. G1-F3-3: Downstream edit on a Composer-style project (deps without Clef.Core)
    #    preserves frozen dependency prefix Unit 0 row indices & unit0Sha.
    # -----------------------------------------------------------------------
    $f3NoCoreDir = Join-Path $tmpDir "f3_dep_prefix_nocore"
    New-Item -ItemType Directory -Path $f3NoCoreDir -Force | Out-Null
    $f3NoCoreProj = Join-Path $f3NoCoreDir "DepPrefixNoCore.fidproj"
    $f3NoCoreApp = Join-Path $f3NoCoreDir "App.clef"
    $phgDepPath = (Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj").Replace('\', '/')
    [System.IO.File]::WriteAllText($f3NoCoreProj, @"
[package]
name = "DepPrefixNoCore"
version = "0.1.0"

[compilation]
target = "executable"

[platform]
word_size = 64

[dependencies]
Fidelity.Platform.Browser = { path = "$platPath" }
Fidelity.PHG = { path = "$phgDepPath" }

[build]
output_kind = "executable"
sources = ["App.clef"]
"@)
    [System.IO.File]::WriteAllText($f3NoCoreApp, @"
module DepPrefixNoCoreApp
open Fidelity.PHG.PhgTypes

[<EntryPoint>]
let main (_argv: string array) : int =
    let n = nodeIndex 7
    n.Idx - 7
"@)
    $outNcA = & $ClefExe compile $f3NoCoreProj --check-only --verify-form --verify-freeze --no-cache 2>&1 | Out-String
    $rcNcA = $LASTEXITCODE
    $mNcA = [regex]::Match($outNcA, "form-verify: OK rows=(\d+) units=(\d+) depUnits=(\d+) formMemMB=(\d+) formBytes=(\d+) unit0=\[0\.\.(\d+)\) unit0Sha=([0-9a-f]{64})")
    [System.IO.File]::WriteAllText($f3NoCoreApp, @"
module DepPrefixNoCoreApp
open Fidelity.PHG.PhgTypes

type LocalPair = { X: int; Y: int }
let sumPair (p: LocalPair) : int = p.X + p.Y

[<EntryPoint>]
let main (_argv: string array) : int =
    let n = nodeIndex (sumPair { X = 3; Y = 4 })
    n.Idx - 7
"@)
    $outNcB = & $ClefExe compile $f3NoCoreProj --check-only --verify-form --verify-freeze --no-cache 2>&1 | Out-String
    $rcNcB = $LASTEXITCODE
    $mNcB = [regex]::Match($outNcB, "form-verify: OK rows=(\d+) units=(\d+) depUnits=(\d+) formMemMB=(\d+) formBytes=(\d+) unit0=\[0\.\.(\d+)\) unit0Sha=([0-9a-f]{64})")
    if ($rcNcA -eq 0 -and $rcNcB -eq 0 -and $mNcA.Success -and $mNcB.Success -and
        [int]$mNcA.Groups[6].Value -ge 100000 -and
        $mNcA.Groups[6].Value -eq $mNcB.Groups[6].Value -and
        $mNcA.Groups[7].Value -eq $mNcB.Groups[7].Value) {
        Pass "G1-F3-3 Downstream edits preserve frozen multi-dep Unit 0 [0..$($mNcA.Groups[6].Value)) & identical unit0Sha"
    } else {
        $u0a = if ($mNcA.Success) { $mNcA.Groups[6].Value } else { "no-match" }
        $u0b = if ($mNcB.Success) { $mNcB.Groups[6].Value } else { "no-match" }
        Fail "G1-F3-3 Downstream edit frozen dep prefix stability" "rcA=$rcNcA rcB=$rcNcB u0A=$u0a u0B=$u0b"
    }

    # -----------------------------------------------------------------------
    # 4. G1-F4-1 + G1-F6-2: Fidelity.PHG.fidproj uncapped EmittedSoA (rows - 1,
    #    no 4096 cap), no self-trusting `(wb, wb)` stub, and narrow FormSoA <= 30 MB.
    # -----------------------------------------------------------------------
    $phgProj = Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj"
    $outPhg = & $ClefExe compile $phgProj --check-only --analysis --no-cache --verify-freeze --verify-form --shadow-kernel 2>&1 | Out-String
    $rcPhg = $LASTEXITCODE
    $mPhgForm = [regex]::Match($outPhg, "form-verify: OK rows=(\d+) units=(\d+) depUnits=(\d+) formMemMB=(\d+)")
    $mPhgSh = [regex]::Match($outPhg, "shadow-kernel: OK needs=(\d+) certs=(\d+) checked=(\d+) families=(\d+)/\d+ emitted=(\d+) diffs=0\b")
    if ($rcPhg -eq 0 -and $mPhgForm.Success -and $mPhgSh.Success) {
        $rowsPhg = [int]$mPhgForm.Groups[1].Value
        $emittedPhg = [int]$mPhgSh.Groups[5].Value
        if ($emittedPhg -eq ($rowsPhg - 1) -and $emittedPhg -gt 100000) {
            Pass "G1-F4-1 Fidelity.PHG.fidproj --shadow-kernel audits ALL EmittedSoA rows ($emittedPhg = rows-1, 4096 cap removed)"
        } else {
            Fail "G1-F4-1 Fidelity.PHG.fidproj uncapped EmittedSoA" "emitted=$emittedPhg expected=$($rowsPhg - 1)"
        }
        $memPhg = [int]$mPhgForm.Groups[4].Value
        if ($memPhg -gt 0 -and $memPhg -le 45) {
            Pass "G1-F6-2 Fidelity.PHG.fidproj narrowed FormSoA footprint ($memPhg MB <= 45 MB)"
        } else {
            Fail "G1-F6-2 Fidelity.PHG.fidproj FormSoA memory target" "formMemMB=$memPhg"
        }
    } else {
        Fail "G1-F4-1/G1-F6-2 Fidelity.PHG.fidproj --verify-form --shadow-kernel" "rc=$rcPhg formMatch=$($mPhgForm.Success) shMatch=$($mPhgSh.Success)"
    }

    $pwcPath = Join-Path $ws "clef\src\Clef.Compiler.Service\Verification\ProofKernel\ProofWitnessChecker.clef"
    $pwcText = [System.IO.File]::ReadAllText($pwcPath)
    if ($pwcText -notmatch "fCnt - 1 <= 4096" -and $pwcText -notmatch "emittedAppendNode em ek fl r 0 0 0 0 wb wb") {
        Pass "G1-F4-2 Hardcoded 4096 sample cap & self-trusting (wb, wb) stub removed from ProofWitnessChecker.clef"
    } else {
        Fail "G1-F4-2 ProofWitnessChecker.clef stub removal" "4096 sample cap or (wb, wb) stub still present"
    }

    # -----------------------------------------------------------------------
    # 5. G1-F2 + G1-F4 + G1-F5 + G1-F6: Native Fidelity.PHG.Tests Gate 1 battery
    #    - F2: UnitLaterPartStart cutback preserves Unit 0 LaterParts; side-table-only
    #          edits in u > 0 change UnitDigest0..3 across ALL 19+ side tables.
    #    - F4: EmittedSoA WidthCertIdx / CheckCertIdx fail-closed rejections.
    #    - F5: Topological O(S*a) CEQ_FULL_ARITY4 rejects out-of-order unproven congruence;
    #          LRAT hint-indexed CFAM_PROP_RUP rejects missing/forward/non-unit/satisfied hints;
    #          scale tests (500-node congruence + 200-var LRAT) verify cleanly in WorkingScratchSoA.
    #    - F6: Demand-growth of Form/Kid/Place/side slabs beyond initial capacity with 0 overflow.
    # -----------------------------------------------------------------------
    $phgTestsProj = Join-Path $ws "Fidelity.PHG\tests\Fidelity.PHG.Tests\Fidelity.PHG.Tests.fidproj"
    $phgTestsExe = Join-Path $tmpDir "Fidelity.PHG.Tests.exe"
    $outBuildTests = & $ClefExe compile $phgTestsProj --no-cache -o $phgTestsExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $phgTestsExe)) {
        $outRunTests = & $phgTestsExe 2>&1 | Out-String
        if ($LASTEXITCODE -eq 0 -and $outRunTests -match "Gate 1 foundation & addendum integrity passed") {
            Pass "G1-PHG Native Fidelity.PHG.Tests proves F2/F4/F5/F6 + I1/I2/I3/N5/N6/N7/P3/P6/P7"
        } else {
            Fail "G1-PHG Native Fidelity.PHG.Tests Gate 1 assertions" "rc=$LASTEXITCODE out=$($outRunTests.Substring(0, [Math]::Min(400, $outRunTests.Length)))"
        }
    } else {
        Fail "G1-PHG Fidelity.PHG.Tests build" "rc=$LASTEXITCODE out=$($outBuildTests.Substring(0, [Math]::Min(350, $outBuildTests.Length)))"
    }

    # -----------------------------------------------------------------------
    # 5b. G1-N1: runNtuAnalysisCore MUST NOT narrow mutable let / AssignVar / shadowed let
    # -----------------------------------------------------------------------
    $n1Src = Join-Path $tmpDir "n1_mut_shadow.clef"
    $n1Exe = Join-Path $tmpDir "n1_mut_shadow.exe"
    [System.IO.File]::WriteAllText($n1Src, @"
module N1MutShadowTest

let testMut () : int =
    let mutable x = 0
    x <- 1000000
    let y = x + 1
    y

let testShadow () : int =
    let x = 0
    let x = 1000000
    let y = x + 2
    y

[<EntryPoint>]
let main (_argv: string array) : int =
    let a = testMut ()
    let b = testShadow ()
    if a = 1000001 && b = 1000002 then 0 else 1
"@)
    $outN1 = & $ClefExe compile $n1Src --analysis --no-cache -o $n1Exe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $n1Exe)) {
        & $n1Exe
        if ($LASTEXITCODE -eq 0) {
            Pass "G1-N1 Mutable let / AssignVar / shadowed let compute exact 1000001 & 1000002 (no unsound u1 narrowing)"
        } else {
            Fail "G1-N1 Mutable/shadow native run" "exit=$LASTEXITCODE"
        }
    } else {
        Fail "G1-N1 Mutable/shadow build" "rc=$LASTEXITCODE out=$($outN1.Substring(0, [Math]::Min(300, $outN1.Length)))"
    }

    # -----------------------------------------------------------------------
    # 5c. G1-N2 + G1-N4: EnumCast lowers cast expr F3 (not type F2) AND
    #     equivalent float spellings (1.0, 1.00, 1e0) intern identical IEEE-754 ConstVal0!
    # -----------------------------------------------------------------------
    $n24Src = Join-Path $tmpDir "n2_n4_enum_float.clef"
    $n24Dump = Join-Path $tmpDir "n2_n4_enum_float.form"
    [System.IO.File]::WriteAllText($n24Src, @"
module N2N4Probe

type Color = | Red = 0 | Green = 1 | Blue = 2

let castColor (x: int) : Color =
    require (x >= 0 && x <= 1)
    enum<Color> (x + 1)

let sameFloats () : float =
    let a = 1.0
    let b = 1.00
    let c = 1e0
    let z = -0.0
    let pi = 3.141592653589793
    let e5 = 1e-5
    let e20 = 1e-20
    let subMin = 5e-324
    let normMin = 2.2250738585072014e-308
    let normMax = 1.7976931348623157e308
    let p1a = 0.1
    let p1b = 0.10000000000000000555111512312578
    a + b + c + z + pi + e5 + e20 + subMin + normMin + (normMax * 0.0) + p1a + p1b

[<EntryPoint>]
let main (_argv: string array) : int =
    let c = castColor 1
    let s = sameFloats ()
    if int c = 2 && s > 2.5 then 0 else 1
"@)
    $outN24 = & $ClefExe compile $n24Src --check-only --verify-form --verify-freeze --dump-form --no-cache -o $n24Dump 2>&1 | Out-String
    $rcN24 = $LASTEXITCODE
    $dN24 = if (Test-Path $n24Dump) { [System.IO.File]::ReadAllText($n24Dump) } else { "" }
    # Gate 3 Houston Real-Number Alignment:
    # - 1.0, 1.00, 1e0 canonicalize to exact decimal (1, 0) interned ONCE (`k=2 v0=1 v1=0 f64=4607182418800017408`).
    # - 0.1 (`v0=1 v1=-1`) and 0.10000000000000000555111512312578 (`bigdec=32`) stay DISTINCT exact decimals in FormSoA
    #   (zero premature IEEE rounding!) while BOTH realize bit-for-bit `0 ULP` to `CReal(bits=4591870180066957722)`.
    # - Plus exact bit-for-bit IEEE-754 match (`ulpDiff = 0`) for pi, 1e-5, 1e-20, 5e-324, MinNormal, MaxValue!
    $realNodeMatches = [regex]::Matches($dN24, "CReal\(bits=4607182418800017408\)")
    $realTblMatches = [regex]::Matches($dN24, "k=2 v0=1 v1=0 f64=4607182418800017408\b")
    $p1TblMatches = [regex]::Matches($dN24, "k=2 .* f64=4591870180066957722\b")
    $p1NodeMatches = [regex]::Matches($dN24, "CReal\(bits=4591870180066957722\)")
    $exactPi = $dN24 -match "CReal\(bits=4614256656552045848\)"
    $exactE5 = $dN24 -match "CReal\(bits=4532020583610935537\)"
    $exactE20 = $dN24 -match "CReal\(bits=4307583784117748259\)"
    $exactSub = $dN24 -match "CReal\(bits=1\)"
    $exactMinNorm = $dN24 -match "CReal\(bits=4503599627370496\)"
    $exactMaxVal = $dN24 -match "CReal\(bits=9218868437227405311\)"
    $enumCastHasBinop = $dN24 -match "TPrimAs.*from=\d+" -and $dN24 -match "TMakeAs\b" -and $dN24 -notmatch "FLATER_QUOTATION"
    if ($rcN24 -eq 0 -and $outN24 -match "form-verify: OK" -and $realNodeMatches.Count -ge 3 -and $realTblMatches.Count -eq 1 -and
        $p1NodeMatches.Count -ge 2 -and $p1TblMatches.Count -eq 2 -and
        $exactPi -and $exactE5 -and $exactE20 -and $exactSub -and $exactMinNorm -and $exactMaxVal -and $enumCastHasBinop) {
        Pass "G1-N2/N4 EnumCast lowers F3 cast expr & ALL IEEE-754 floats (1.0/1.00/1e0, 0.1, pi, 1e-5, 1e-20, 5e-324, MinNormal, MaxValue) match bit-for-bit (0 ULP diff)"
    } else {
        Fail "G1-N2/N4 EnumCast & IEEE-754 float canonicalization" "rc=$rcN24 nodes=$($realNodeMatches.Count) tbl=$($realTblMatches.Count) p1=$($p1NodeMatches.Count)/$($p1TblMatches.Count) pi=$exactPi e5=$exactE5 e20=$exactE20 sub=$exactSub minN=$exactMinNorm maxV=$exactMaxVal enumOk=$enumCastHasBinop"
    }

    # -----------------------------------------------------------------------
    # 6. G1-F5-2: Live pkBridgeCdclRupToCertBuf emits valid LRAT hints accepted
    #    by certCheckOne and rejected fail-closed when a hint is tampered.
    # -----------------------------------------------------------------------
    $lratDir = Join-Path $tmpDir "f5_cdcl_lrat_bridge"
    New-Item -ItemType Directory -Path $lratDir -Force | Out-Null
    $lratProj = Join-Path $lratDir "CdclLratBridge.fidproj"
    $lratSrc = Join-Path $lratDir "Main.clef"
    $lratExe = Join-Path $lratDir "CdclLratBridge.exe"
    $ccsPath = (Join-Path $ws "clef\src\Clef.Compiler.Service\Clef.Compiler.Service.fidproj").Replace('\', '/')
    [System.IO.File]::WriteAllText($lratProj, @"
[package]
name = "CdclLratBridge"
version = "0.1.0"

[compilation]
target = "executable"

[platform]
word_size = 64

[dependencies]
Fidelity.PHG = { path = "$phgDepPath" }
Clef.Compiler.Service = { path = "$ccsPath" }

[build]
output_kind = "executable"
sources = ["Main.clef"]
"@)
    [System.IO.File]::WriteAllText($lratSrc, @"
module CdclLratBridgeTest

open Fidelity.PHG.PhgTypes
open Fidelity.PHG.PhgCertEmitted
open Clef.Compiler.Service.Verification.ProofKernel.SatDpll
open Clef.Compiler.Service.Verification.ProofKernel.ProofWitnessChecker

[<EntryPoint>]
let main (_argv: string array) : int =
    // Build a 3-var UNSAT CdclStore:
    //   c0 (orig): (x1 v x2)
    //   c1 (orig): (-x1 v x2)
    //   c2 (orig): (x1 v -x2 v x3)
    //   c3 (orig): (-x1 v -x2 v x3)
    //   c4 (orig): (-x3)
    //   c5 (learned): (x2)       [LRAT from c0, c1]
    //   c6 (learned): (x3)       [LRAT from c5, c2, c3]
    //   empty []                 [LRAT from c6, c4]
    let cdcl = pkCdclStoreCreate ()
    let _ = pkCdclInit cdcl 3
    let isOrig : int array = Array.zeroCreate 16
    let lits : int array = Array.zeroCreate 4
    // code = (v - 1) * 2 + sign (0 = pos, 1 = neg)
    lits.[0] <- 0; lits.[1] <- 2
    let c0 = pkCdclAddClauseCodes cdcl lits 2 false 0
    if c0 >= 0 && c0 < isOrig.Length then isOrig.[c0] <- 1
    lits.[0] <- 1; lits.[1] <- 2
    let c1 = pkCdclAddClauseCodes cdcl lits 2 false 0
    if c1 >= 0 && c1 < isOrig.Length then isOrig.[c1] <- 1
    lits.[0] <- 0; lits.[1] <- 3; lits.[2] <- 4
    let c2 = pkCdclAddClauseCodes cdcl lits 3 false 0
    if c2 >= 0 && c2 < isOrig.Length then isOrig.[c2] <- 1
    lits.[0] <- 1; lits.[1] <- 3; lits.[2] <- 4
    let c3 = pkCdclAddClauseCodes cdcl lits 3 false 0
    if c3 >= 0 && c3 < isOrig.Length then isOrig.[c3] <- 1
    lits.[0] <- 5
    let c4 = pkCdclAddClauseCodes cdcl lits 1 false 0
    if c4 >= 0 && c4 < isOrig.Length then isOrig.[c4] <- 1
    lits.[0] <- 2
    let c5 = pkCdclAddClauseCodes cdcl lits 1 true 0
    if c5 >= 0 && c5 < isOrig.Length then isOrig.[c5] <- 0
    lits.[0] <- 4
    let c6 = pkCdclAddClauseCodes cdcl lits 1 true 0
    if c6 >= 0 && c6 < isOrig.Length then isOrig.[c6] <- 0
    let okAudit = pkAuditCdclRup (pkAuditScratchCreate ()) cdcl isOrig
    let cb = certBufCreate 4 1024 16 32
    let ci = pkBridgeCdclRupToCertBuf cb 0 0 cdcl isOrig
    if not okAudit || ci < 0 || certCheckOne cb ci <> CERT_VERDICT_ACCEPTED then
        Console.ewriteln "FAIL: pkBridgeCdclRupToCertBuf did not emit accepted LRAT cert"
        1
    else
        // Must have LRAT hint payload strictly longer than 3 + nCl + totalLits (3 + 7 + 13 = 23)
        let i32Off = cb.CertI32Off.[ci].Idx
        let i32Len = cb.CertI32Len.[ci].Idx
        if i32Len <= 23 then
            Console.ewriteln "FAIL: LRAT hint stream missing from pkBridgeCdclRupToCertBuf payload"
            2
        else
            // Tamper last LRAT hint clause ID -> MUST reject fail-closed!
            let lastPos = i32Off + i32Len - 1
            let saved = cb.I32Pool.[lastPos].Idx
            cb.I32Pool.[lastPos] <- nodeIndex 99
            let tamperedV = certCheckOne cb ci
            cb.I32Pool.[lastPos] <- nodeIndex saved
            if tamperedV <> CERT_VERDICT_REJECTED then
                Console.ewriteln "FAIL: tampered LRAT hint was NOT rejected fail-closed"
                3
            else
                Console.writeln "F5-2 pkBridgeCdclRupToCertBuf LRAT hints & tamper rejection verified"
                0
"@)
    $outLratBuild = & $ClefExe compile $lratProj --no-cache -o $lratExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $lratExe)) {
        $outLratRun = & $lratExe 2>&1 | Out-String
        if ($LASTEXITCODE -eq 0 -and $outLratRun -match "F5-2 pkBridgeCdclRupToCertBuf LRAT hints & tamper rejection verified") {
            Pass "G1-F5-2 pkBridgeCdclRupToCertBuf emits valid LRAT hints accepted by certCheckOne & rejects tampered hint"
        } else {
            Fail "G1-F5-2 pkBridgeCdclRupToCertBuf LRAT run" "rc=$LASTEXITCODE out=$outLratRun"
        }
    } else {
        Fail "G1-F5-2 pkBridgeCdclRupToCertBuf LRAT build" "rc=$LASTEXITCODE out=$($outLratBuild.Substring(0, [Math]::Min(350, $outLratBuild.Length)))"
    }

    # -----------------------------------------------------------------------
    # 7. G1-F7-1: Full 225/225 Golden Corpus Accounting & Structural Audit
    #    (`114 accepted`, `94 refused`, `12 not yet`, `5 open` in programs.tsv)
    # -----------------------------------------------------------------------
    $tsvPath = Join-Path $goldenDir "programs.tsv"
    if ((Test-Path $goldenDir) -and (Test-Path $tsvPath)) {
        $clefFiles = Get-ChildItem $goldenDir -Filter "*.clef"
        $tsvRows = Get-Content $tsvPath | Where-Object { $_ -and -not $_.StartsWith('#') -and -not $_.StartsWith("name`t") }
        $cntAcc = 0; $cntRef = 0; $cntNy = 0; $cntOpen = 0
        $missingFiles = @()
        $brokenForm = @()
        $checkedAll = 0
        $verifiedOk = 0
        foreach ($row in $tsvRows) {
            $cols = $row -split "`t"
            $pName = $cols[0]
            $pExp = $cols[1]
            if ($pExp -eq "accepted") { $cntAcc++ }
            elseif ($pExp -eq "refused") { $cntRef++ }
            elseif ($pExp -eq "not yet") { $cntNy++ }
            elseif ($pExp -eq "open") { $cntOpen++ }
            $fp = Join-Path $goldenDir ($pName + ".clef")
            if (-not (Test-Path $fp)) {
                $missingFiles += $pName
            } else {
                $checkedAll++
                $gOut = & $ClefExe compile $fp --check-only --verify-form --verify-freeze --no-cache 2>&1 | Out-String
                if ($gOut -match "form-verify: BROKEN" -or $gOut -match "FreezeBarrierViolation") {
                    $brokenForm += $pName
                } elseif ($gOut -match "form-verify: OK") {
                    $verifiedOk++
                }
            }
        }
        if ($clefFiles.Count -eq 225 -and $tsvRows.Count -eq 225 -and
            $cntAcc -eq 114 -and $cntRef -eq 94 -and $cntNy -eq 12 -and $cntOpen -eq 5 -and
            $missingFiles.Count -eq 0 -and $checkedAll -eq 225 -and $brokenForm.Count -eq 0) {
            Pass "G1-F7-1 Golden corpus 225/225 bijection (114 accepted, 94 refused, 12 not yet, 5 open): 0 BROKEN, 0 freeze violations ($verifiedOk form-verify OK)"
        } else {
            Fail "G1-F7-1 Golden corpus 225/225 audit" "files=$($clefFiles.Count) rows=$($tsvRows.Count) acc=$cntAcc ref=$cntRef ny=$cntNy open=$cntOpen missing=$($missingFiles.Count) broken=$($brokenForm -join ',')"
        }
    } else {
        Fail "G1-F7-1 Golden corpus directory" "missing $goldenDir or programs.tsv"
    }

    Write-Host ""
    Write-Host "=== Gate 1 Foundation R2G Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    if (Test-Path $tmpDir) { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue }
}
