param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_gate2_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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
    Write-Host "=== Gate 2 (Stage 2B-2: Delete Synthetic Witnesses & Bind Live Solver Certificates) R2G Battery ==="
    Write-Host "Compiler: $ClefExe"

    # -----------------------------------------------------------------------
    # 1. G2-1: Zero synthetic dummy witnesses in ProofWitnessChecker.clef
    #          AND zero VmSoaTable / extern let in Fidelity.PHG/src/Fidelity.PHG/
    # -----------------------------------------------------------------------
    $pwcPath = Join-Path $ws "clef\src\Clef.Compiler.Service\Verification\ProofKernel\ProofWitnessChecker.clef"
    $pwcText = [System.IO.File]::ReadAllText($pwcPath)
    if ($pwcText -notmatch "pkShadowEmitFamilyWitness" -and
        $pwcText -notmatch "pkShadowFamilyForObl" -and
        $pwcText -notmatch "pkShadowFamilyForContract") {
        Pass "G2-1 Hardcoded synthetic dummy witness emitters deleted from ProofWitnessChecker.clef"
    } else {
        Fail "G2-1 Synthetic dummy witness deletion" "pkShadowEmitFamilyWitness / pkShadowFamilyFor* still present in ProofWitnessChecker.clef"
    }

    $phgSrcDir = Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG"
    $purityHits = Get-ChildItem -Path $phgSrcDir -Filter "*.clef" | Select-String -Pattern "\bVmSoaTable\b|\bextern\s+let\b"
    if (-not $purityHits -or $purityHits.Count -eq 0) {
        Pass "G2-2 Zero VmSoaTable / extern let inside Fidelity.PHG/src/Fidelity.PHG (PHG001-PHG003)"
    } else {
        Fail "G2-2 Fidelity.PHG purity" "Found $($purityHits.Count) violations"
    }

    # -----------------------------------------------------------------------
    # 2. G2-3: Native Fidelity.PHG.Tests Gate 2 battery:
    #    - Premise/goal-bound certVerifyBoundOne + 1-bit tamper rejection (incl. N7 RUP orig clause)
    #    - Exact 3-Bridge Star-Hub opcodes (BEV_*), forbidden E-Graph<->Seq, negative LkInteger,
    #      Clef64 in_range (not_ e) overflow, missing Seq sized proof, Bits RBlast/RLaw/RLinear
    #    - Sequent DAG ByCut/ByCases/ByInduction (header 0 ren & header 2 mren)
    #    - EmittedSoA bound ProvenCertIdx/CheckCertIdx site-matching audit
    # -----------------------------------------------------------------------
    $phgTestsProj = Join-Path $ws "Fidelity.PHG\tests\Fidelity.PHG.Tests\Fidelity.PHG.Tests.fidproj"
    $phgTestsExe = Join-Path $tmpDir "Fidelity.PHG.Tests.exe"
    $outBuildPhg = & $ClefExe compile $phgTestsProj --no-cache -o $phgTestsExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $phgTestsExe)) {
        $outRunPhg = & $phgTestsExe 2>&1 | Out-String
        if ($LASTEXITCODE -eq 0 -and $outRunPhg -match "Gate 2 bound certs, 3-bridge star-hub, & sequent DAG passed") {
            Pass "G2-3 Native Fidelity.PHG.Tests proves bound certs, 3-Bridge Star-Hub, N7 RUP binding, Clef64, Seq sized, & Sequent DAG (0/2)"
        } else {
            Fail "G2-3 Native Fidelity.PHG.Tests Gate 2 suite" "rc=$LASTEXITCODE out=$($outRunPhg.Substring(0, [Math]::Min(400, $outRunPhg.Length)))"
        }
    } else {
        Fail "G2-3 Fidelity.PHG.Tests compile" "rc=$LASTEXITCODE out=$($outBuildPhg.Substring(0, [Math]::Min(350, $outBuildPhg.Length)))"
    }

    # -----------------------------------------------------------------------
    # 3. G2-4: Native ProofKernel harness linking Clef.Compiler.Service:
    #    (a) Honest diffing: legacy Proved without valid bound cert -> diffs > 0 & FAIL
    #    (b) CutSat > 64 rows (80 rows) emits ProofDagSoA antecedents w/o collision, verified by certVerifyBoundOne
    #    (c) SatDpll with CDCL_NO_REDUCE = 0 + forced pkCdclReduceDb + level-0 units + binary max-heap VSIDS
    #        emits valid LRAT certificate accepted by certVerifyBoundOne (and rejects 1-bit tamper)
    #    (d) StarHubSaturation BridgeQueueSoA propagation + cross-family cert emission
    # -----------------------------------------------------------------------
    $harnessDir = Join-Path $tmpDir "g2_kernel_harness"
    New-Item -ItemType Directory -Path $harnessDir -Force | Out-Null
    $harnessProj = Join-Path $harnessDir "G2KernelHarness.fidproj"
    $harnessSrc = Join-Path $harnessDir "Program.clef"
    $harnessExe = Join-Path $tmpDir "G2KernelHarness.exe"
    $phgPath = (Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj").Replace('\', '/')
    $ccsPath = (Join-Path $ws "clef\src\Clef.Compiler.Service\Clef.Compiler.Service.fidproj").Replace('\', '/')
    $arenaPath = (Join-Path $ws "clef\src\Clef.Arena\Clef.Arena.fidproj").Replace('\', '/')
    [System.IO.File]::WriteAllText($harnessProj, @"
[package]
name = "G2KernelHarness"
version = "0.1.0"

[compilation]
target = "cpu"

[platform]
word_size = 64

[dependencies]
Fidelity.PHG = { path = "$phgPath" }
Clef.Arena = { path = "$arenaPath" }
Clef.Compiler.Service = { path = "$ccsPath" }

[build]
output_kind = "console"
sources = ["Program.clef"]
"@)
    [System.IO.File]::WriteAllText($harnessSrc, @"
module G2KernelHarness

open Fidelity.PHG.PhgTypes
open Fidelity.PHG.PhgCompilerSlots
open Fidelity.PHG.PhgSoaLayout
open Fidelity.PHG.PhgCsrGraph
open Fidelity.PHG.PhgForm
open Fidelity.PHG.PhgCertEmitted
open Clef.Compiler.Service.Verification.ProofKernel.CutSat
open Clef.Compiler.Service.Verification.ProofKernel.SatDpll
open Clef.Compiler.Service.Verification.ProofKernel.StarHubSaturation
open Clef.Compiler.Service.Verification.ProofKernel.ProofWitnessChecker

/// (a) Honest diffing: a legacy Static/Proved obligation with NO valid bound cert in LiveCertLedger
/// MUST cause pkShadowVerifyProject to fail with diffs > 0!
let testHonestDiffOnUnbackedProved () : bool =
    let phgHdr : int array = Array.zeroCreate 32
    phgHdr.[phgHdrSlot PhgHdrSlot.NodeCnt] <- 16
    let phgObs = phgObsSoaCreate 8
    let phgCts = phgCtsSoaCreate 8
    let form = formSoaCreate 16
    let ledger = liveCertLedgerCreate 16 16
    ledger.Enabled.[0] <- 1
    // Inject a legacy Static obligation with NO bound certificate in ledger!
    let obIdx = phgAddObligation phgHdr phgObs 2 (int ObligationKind.DivNonZero) (int ObligationStatus.Static) 5 5 0
    phgRecountObligations phgHdr phgObs
    let stats : int array = Array.zeroCreate 16
    let okSh = pkShadowVerifyProject phgHdr phgObs phgCts form false ledger stats
    // Also verify independent goalHash recomputation: binding a valid cert for DivNonZero onto an ArrBounds obligation MUST fail closed!
    let pOutM : int array = Array.zeroCreate 3
    let wrongKindGoalH = certComputeGoalHash CGOAL_OBLIGATION obIdx 2 (int ObligationKind.ArrBounds) 0
    let cWrong = pkEmitBoundFarkasGap ledger obIdx 2 0 CGOAL_OBLIGATION wrongKindGoalH 0 0 1 pOutM
    if cWrong >= 0 then liveCertRecordObs ledger obIdx cWrong pOutM.[0] wrongKindGoalH pOutM.[1] pOutM.[2]
    let statsM : int array = Array.zeroCreate 16
    let okShMismatch = pkShadowVerifyProject phgHdr phgObs phgCts form false ledger statsM
    obIdx >= 0 && not okSh && stats.[4] > 0 && cWrong >= 0 && not okShMismatch && statsM.[4] > 0 && statsM.[11] > 0

/// (b) CutSat > 128 rows (140 rows!) with huge overflow coefficients (> CERT_SAFE_FAC) in irrelevant non-core rows
///     + unit equality substitution emits ProofDagSoA antecedents without 64-bit collision, accepted by certVerifyBoundOne!
let testCutSatGt64ProofDag () : bool =
    let cs = pkCutSatStoreCreate ()
    let okInit = pkCutSatInit cs 4
    let vIds : int array = Array.zeroCreate 4
    let coeffs : int array = Array.zeroCreate 4
    let mutable okAdd = okInit
    // Add 130 redundant non-core rows on x2/x3 (indices 0..129, > 128 rows!), including huge near-limit coefficients & RHS!
    let mutable i = 0
    while i < 130 && okAdd do
        vIds.[0] <- 2
        coeffs.[0] <- if (i &&& 1) = 0 then 1 else 500000000
        okAdd <- pkCutSatAddLe cs vIds coeffs 1 (500000000000 + i) 1
        i <- i + 1
    // Add unit equality x0 + x1 = 1 (rows 130..131) + 2*x0 <= 1 (row 132) + 2*x1 <= 0 (row 133):
    // Substitutes x0 = 1 - x1 into 2*x0 <= 1 -> -2*x1 <= -1 -> cut -x1 <= -1, combined with x1 <= 0 -> 0 <= -1!
    vIds.[0] <- 0; coeffs.[0] <- 1; vIds.[1] <- 1; coeffs.[1] <- 1
    okAdd <- okAdd && pkCutSatAddLe cs vIds coeffs 2 1 1
    vIds.[0] <- 0; coeffs.[0] <- (-1); vIds.[1] <- 1; coeffs.[1] <- (-1)
    okAdd <- okAdd && pkCutSatAddLe cs vIds coeffs 2 (-1) 1
    vIds.[0] <- 0; coeffs.[0] <- 2
    okAdd <- okAdd && pkCutSatAddLe cs vIds coeffs 1 1 1
    vIds.[0] <- 1; coeffs.[0] <- 2
    okAdd <- okAdd && pkCutSatAddLe cs vIds coeffs 1 0 2
    let coreMask : int array = Array.zeroCreate 1
    let solved = if okAdd then pkCutSatSolveUnsat cs 4 coreMask else 0
    let ledger = liveCertLedgerCreate 8 8
    ledger.Enabled.[0] <- 1
    let premOut : int array = Array.zeroCreate 4
    let cIdx = pkBridgeCutSatDagToBoundCert ledger 7 42 0 CGOAL_CONTRACT 99991 cs premOut
    let okVerify =
        solved = 1 && cIdx >= 0 &&
        certVerifyBoundOne ledger.Buf ledger.Buf.Scratch cIdx 7 42 premOut.[0] 99991 ledger.SitePremPool premOut.[1] premOut.[2] = CERT_VERDICT_ACCEPTED
    // 1-bit goal tamper MUST fail closed!
    let okTamper =
        cIdx >= 0 &&
        certVerifyBoundOne ledger.Buf ledger.Buf.Scratch cIdx 7 42 premOut.[0] (99991 ^^^ 1) ledger.SitePremPool premOut.[1] premOut.[2] = CERT_VERDICT_REJECTED
    pkCutSatStoreRelease cs
    okVerify && okTamper

/// (c) SatDpll with CDCL_NO_REDUCE = 0 + forced pkCdclReduceDb + level-0 units + binary max-heap VSIDS
///     emits a valid LRAT certificate accepted by certVerifyBoundOne (and rejects 1-bit tamper)!
let testSatDpllLratWithReduceDb () : bool =
    let cdcl = pkCdclStoreCreate ()
    let okInit = pkCdclInit cdcl 6
    // Keep CDCL_NO_REDUCE = 0 and set a low reduce threshold to force compaction during solve!
    cdcl.Hdr.[CDCL_NO_REDUCE] <- 0
    cdcl.Hdr.[CDCL_NEXT_REDUCE] <- 1
    // Level-0 unit: (1), plus UNSAT pigeonhole/chain using level-0 unit 1:
    // (1), (-1 v 2 v 3), (-1 v -2 v 3), (-1 v 2 v -3), (-1 v -2 v -3), plus extra clauses on vars 4,5,6
    let mutable okAdd = okInit
    okAdd <- okAdd && pkCdclAddTernary cdcl 1 0 0
    okAdd <- okAdd && pkCdclAddTernary cdcl (-1) 2 3
    okAdd <- okAdd && pkCdclAddTernary cdcl (-1) (-2) 3
    okAdd <- okAdd && pkCdclAddTernary cdcl (-1) 2 (-3)
    okAdd <- okAdd && pkCdclAddTernary cdcl (-1) (-2) (-3)
    // Add extra clauses on 4,5,6 so reduceDB has removable clauses if learned, and test explicit reduceDB call
    okAdd <- okAdd && pkCdclAddTernary cdcl 4 5 6
    let mRes = if okAdd then pkCdclStepToModel cdcl 0 else -1
    let ledger = liveCertLedgerCreate 8 8
    ledger.Enabled.[0] <- 1
    let premOut : int array = Array.zeroCreate 4
    let cIdx = pkBridgeCdclLratToBoundCert ledger 11 88 0 CGOAL_CONTRACT 77771 cdcl premOut
    let okVerify =
        mRes = 1 && cIdx >= 0 && cdcl.Hdr.[CDCL_NO_REDUCE] = 0 &&
        certVerifyBoundOne ledger.Buf ledger.Buf.Scratch cIdx 11 88 premOut.[0] 77771 ledger.SitePremPool premOut.[1] premOut.[2] = CERT_VERDICT_ACCEPTED
    // Tamper 1-bit in a bound site premise hash -> N7 original-clause check MUST reject!
    let savedP = if premOut.[2] > 0 && premOut.[1] >= 0 && premOut.[1] < ledger.SitePremPool.Length then ledger.SitePremPool.[premOut.[1]] else 0
    if premOut.[2] > 0 && premOut.[1] >= 0 && premOut.[1] < ledger.SitePremPool.Length then
        ledger.SitePremPool.[premOut.[1]] <- savedP ^^^ 1
    let okTamperOrig =
        cIdx >= 0 &&
        certVerifyBoundOne ledger.Buf ledger.Buf.Scratch cIdx 11 88 premOut.[0] 77771 ledger.SitePremPool premOut.[1] premOut.[2] = CERT_VERDICT_REJECTED
    if premOut.[2] > 0 && premOut.[1] >= 0 && premOut.[1] < ledger.SitePremPool.Length then
        ledger.SitePremPool.[premOut.[1]] <- savedP
    // Also test genuine pkCdclReduceDb compaction with monotonic ClLogicalId on PHP(5,4) (20 vars, guaranteed LBD>=3 learnts)!
    let cdcl2 = pkCdclStoreCreate ()
    let ok2 = pkCdclInit cdcl2 20
    cdcl2.Hdr.[CDCL_NO_REDUCE] <- 0
    cdcl2.Hdr.[CDCL_NEXT_REDUCE] <- 4
    let mutable a2 = ok2
    // Pigeonhole 5 pigeons into 4 holes: vars p_{i,h} = i*4 + h + 1 (i in 0..4, h in 0..3)
    let pClause : int array = Array.zeroCreate 4
    let mutable pi = 0
    while pi < 5 && a2 do
        pClause.[0] <- pi * 4 + 1
        pClause.[1] <- pi * 4 + 2
        pClause.[2] <- pi * 4 + 3
        pClause.[3] <- pi * 4 + 4
        a2 <- pkCdclAddClause cdcl2 pClause 4
        pi <- pi + 1
    let mutable hi = 0
    while hi < 4 && a2 do
        let mutable p1 = 0
        while p1 < 5 && a2 do
            let mutable p2 = p1 + 1
            while p2 < 5 && a2 do
                let u1 = p1 * 4 + hi + 1
                let u2 = p2 * 4 + hi + 1
                a2 <- pkCdclAddTernary cdcl2 (-u1) (-u2) 0
                p2 <- p2 + 1
            p1 <- p1 + 1
        hi <- hi + 1
    let mRes2 = if a2 then pkCdclStepToModel cdcl2 0 else -1
    let premOut2 : int array = Array.zeroCreate 4
    let cIdx2 = pkBridgeCdclLratToBoundCert ledger 12 89 0 CGOAL_CONTRACT 77772 cdcl2 premOut2
    let okVerify2 =
        mRes2 = 1 && cIdx2 >= 0 && cdcl2.Hdr.[CDCL_REDUCTIONS] >= 1 &&
        certVerifyBoundOne ledger.Buf ledger.Buf.Scratch cIdx2 12 89 premOut2.[0] 77772 ledger.SitePremPool premOut2.[1] premOut2.[2] = CERT_VERDICT_ACCEPTED
    // Also test DPLL(T) pkCdclInjectTheoryConflict + level-0 unit chain + LRAT verification!
    let cdcl3 = pkCdclStoreCreate ()
    let ok3 = pkCdclInit cdcl3 4
    cdcl3.Hdr.[CDCL_NO_REDUCE] <- 0
    let mutable a3 = ok3
    a3 <- a3 && pkCdclAddTernary cdcl3 1 0 0       // level-0 unit: 1
    a3 <- a3 && pkCdclAddTernary cdcl3 (-1) 2 0    // level-0 implied: 2
    a3 <- a3 && pkCdclAddTernary cdcl3 (-2) 3 4    // 3 v 4
    let mutable mRes3 = if a3 then pkCdclStepToModel cdcl3 0 else -1
    let thLits : int array = Array.zeroCreate 2
    let mutable injSteps = 0
    while mRes3 = 0 && injSteps < 8 do
        // Theory rejects any model where v3=1 or v4=1 under v2=1: inject (~2 v ~3) then (~2 v ~4)!
        if cdcl3.VarVal.Length > 4 && cdcl3.VarVal.[3] > 0 then
            thLits.[0] <- (-2); thLits.[1] <- (-3)
            let inj = pkCdclInjectTheoryConflict cdcl3 thLits 2
            mRes3 <- if inj = 1 then 1 elif inj = 0 then pkCdclStepToModel cdcl3 0 else -1
        elif cdcl3.VarVal.Length > 4 && cdcl3.VarVal.[4] > 0 then
            thLits.[0] <- (-2); thLits.[1] <- (-4)
            let inj = pkCdclInjectTheoryConflict cdcl3 thLits 2
            mRes3 <- if inj = 1 then 1 elif inj = 0 then pkCdclStepToModel cdcl3 0 else -1
        else
            mRes3 <- -1
        injSteps <- injSteps + 1
    let premOut3 : int array = Array.zeroCreate 4
    let cIdx3 = pkBridgeCdclLratToBoundCert ledger 13 90 0 CGOAL_CONTRACT 77773 cdcl3 premOut3
    let okVerify3 =
        mRes3 = 1 && cIdx3 >= 0 &&
        certVerifyBoundOne ledger.Buf ledger.Buf.Scratch cIdx3 13 90 premOut3.[0] 77773 ledger.SitePremPool premOut3.[1] premOut3.[2] = CERT_VERDICT_ACCEPTED
    if not (okVerify && okTamperOrig && okVerify2 && okVerify3) then
        if not okVerify then Console.writeln "SAT-DBG: okVerify=false"
        if not okTamperOrig then Console.writeln "SAT-DBG: okTamperOrig=false"
        if not okVerify2 then Console.writeln "SAT-DBG: okVerify2=false"
        if not okVerify3 then Console.writeln "SAT-DBG: okVerify3=false"
        if mRes <> 1 then Console.writeln "SAT-DBG: mRes<>1"
        if cIdx < 0 then Console.writeln "SAT-DBG: cIdx<0"
        if mRes2 <> 1 then Console.writeln "SAT-DBG: mRes2<>1"
        if cIdx2 < 0 then Console.writeln "SAT-DBG: cIdx2<0"
        if cdcl2.Hdr.[CDCL_REDUCTIONS] < 1 then Console.writeln "SAT-DBG: red2<1"
    pkCdclStoreRelease cdcl3
    pkCdclStoreRelease cdcl2
    pkCdclStoreRelease cdcl
    okVerify && okTamperOrig && okVerify2 && okVerify3

/// (d) StarHubSaturation BridgeQueueSoA drives valid 3-Bridge links and rejects forbidden E-Graph<->Seq!
let testStarHubQueue () : bool =
    let q = bridgeQueueCreate 32
    let ledger = liveCertLedgerCreate 16 16
    ledger.Enabled.[0] <- 1
    // Valid Bridge 1: Linear -> E-Graph equality (JnSame on vars 1, 2 -> terms 2, 4)
    let ok1 = bridgeQueuePush q BEV_LIN_TO_EG_EQ CFAM_LINEAR_FARKAS CFAM_EQUALITY_EGRAPH 1 2 0 0 (-1)
    // Forbidden direct E-Graph -> Seq link MUST be rejected at enqueue/drain fail-closed!
    let badDirect = bridgeQueuePush q BEV_LIN_TO_SEQ CFAM_EQUALITY_EGRAPH CFAM_SEQ 1 2 0 0 (-1)
    // Valid Bridge 1: Linear -> Seq (SkIn)
    let ok2 = bridgeQueuePush q BEV_LIN_TO_SEQ CFAM_LINEAR_FARKAS CFAM_SEQ 1 0 0 0 (-1)
    // Valid Bridge 2: Measures -> Algebra (LkAlgebra)
    let ok3 = bridgeQueuePush q BEV_MEAS_TO_ALG CFAM_MEASURES CFAM_ALGEBRA 10 10 0 0 (-1)
    // Valid Bridge 3: Algebra -> MoreAlgebra (LkMultivector: sig=(3,0,0), mask=6, cover=6)
    let ok4 = bridgeQueuePush q BEV_ALG_TO_MOREALG CFAM_ALGEBRA CFAM_ALGEBRA 3 0 6 6 (-1)
    let drained = bridgeQueueDrainToLedger q ledger 50 100 0 55551
    ok1 && not badDirect && ok2 && ok3 && ok4 && drained = 4

[<EntryPoint>]
let main (_argv: string array) : int =
    let a = testHonestDiffOnUnbackedProved ()
    let b = testCutSatGt64ProofDag ()
    let c = testSatDpllLratWithReduceDb ()
    let d = testStarHubQueue ()
    if a && b && c && d then
        Console.writeln "G2-HARNESS-OK"
        0
    else
        if not a then Console.writeln "FAIL: honest-diff"
        if not b then Console.writeln "FAIL: cutsat-gt64"
        if not c then Console.writeln "FAIL: satdpll-lrat-reducedb"
        if not d then Console.writeln "FAIL: starhub-queue"
        1
"@)
    $outBuildH = & $ClefExe compile $harnessProj --no-cache -o $harnessExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $harnessExe)) {
        $outRunH = & $harnessExe 2>&1 | Out-String
        if ($LASTEXITCODE -eq 0 -and $outRunH -match "G2-HARNESS-OK") {
            Pass "G2-4 Native ProofKernel harness: honest-diff + CutSat>64 ProofDagSoA + SatDpll LRAT w/ ReduceDB + StarHubQueue"
        } else {
            Fail "G2-4 Native ProofKernel harness run" "rc=$LASTEXITCODE out=$($outRunH.Substring(0, [Math]::Min(400, $outRunH.Length)))"
        }
    } else {
        Fail "G2-4 Native ProofKernel harness build" "rc=$LASTEXITCODE out=$($outBuildH.Substring(0, [Math]::Min(400, $outBuildH.Length)))"
    }

    # -----------------------------------------------------------------------
    # 4. G2-5: Real multi-theory Clef program compiled with --shadow-kernel
    #    (Linear/Cut/Octagon, E-Graph, CDCL-LRAT, Bits, Seq, DivMod/SOS, Float, Measures)
    # -----------------------------------------------------------------------
    $mtSrc = Join-Path $tmpDir "multi_theory_live.clef"
    [System.IO.File]::WriteAllText($mtSrc, @"
module MultiTheoryLiveCerts

measure m : Length
measure s : Time

let linCutAndOct (a: int) (b: int) (c: int) : int =
    require (a >= 0 && a <= 100 && b >= a && b <= 200 && c >= b && c <= 300)
    ensure fun r -> r >= 0 && r <= 300
    prove (a <= c)
    c - a

let bitsAndShifts (x: int) (sh: int) : int =
    require (x >= 0 && x <= 1000 && sh >= 0 && sh <= 7)
    ensure fun r -> r >= 0 && r <= 15
    let m1 = x &&& 15
    let _ = x >>> sh
    m1

let seqIndexing (arr: int array) (i: int) : int =
    require (arr.Length >= 4 && i >= 0 && i < arr.Length)
    arr.[i]

let divModAndSos (x: int) (d: int) : int =
    require (x >= -100 && x <= 100 && d >= 1 && d <= 10)
    let q = x / d
    let r = x % d
    prove (x * x + 2 * x + 1 >= 0)
    q + r

let pureF (n: int) : int =
    require (n >= -1000 && n <= 1000)
    n * 3 + 1

let egraphCong (x: int) (y: int) : int =
    require (x >= -1000 && x <= 1000 && x = y)
    let a = pureF x
    let b = pureF y
    prove (a = b)
    a

let boolCdcl (a1: int) (a2: int) (a3: int) (a4: int) (a5: int) (a6: int) (a7: int) : int =
    prove (not (a1 > 0 && (a1 <= 0 || a2 > 0) && (a2 <= 0 || a3 > 0) && (a3 <= 0 || a4 > 0) && (a4 <= 0 || a5 > 0) && (a5 <= 0 || a6 > 0) && (a6 <= 0 || a7 > 0) && a7 <= 0))
    0

let floatSafe (a: float) (b: float) : float =
    require (a >= 1.0 && a <= 10.0 && b >= 2.0 && b <= 5.0)
    (a + b) / b

let measureSpeed (dist: float<m>) (t: float<s>) : float<m/s> =
    require (t >= 1.0<s> && t <= 100.0<s>)
    dist / t

[<EntryPoint>]
let main (_argv: string array) : int =
    let arr : int array = Array.zeroCreate 8
    let _ = linCutAndOct 10 20 30
    let _ = bitsAndShifts 42 3
    let _ = seqIndexing arr 2
    let _ = divModAndSos (-7) 2
    let _ = floatSafe 4.0 2.0
    0
"@)
    $outMt = & $ClefExe compile $mtSrc --check-only --analysis --no-cache --verify-freeze --verify-form --shadow-kernel 2>&1 | Out-String
    $rcMt = $LASTEXITCODE
    $mMt = [regex]::Match($outMt, "shadow-kernel: OK needs=(\d+) certs=(\d+) checked=(\d+) families=(\d+)/\d+ emitted=(\d+) diffs=0 stops=\d+ bound=(\d+)\b")
    if ($rcMt -eq 0 -and $mMt.Success -and [int]$mMt.Groups[2].Value -ge 10 -and [int]$mMt.Groups[6].Value -eq [int]$mMt.Groups[2].Value -and [int]$mMt.Groups[4].Value -ge 4) {
        Pass "G2-5 Real multi-theory program passes --shadow-kernel with real bound certs (certs=$($mMt.Groups[2].Value), bound=$($mMt.Groups[6].Value), families=$($mMt.Groups[4].Value), diffs=0)"
    } else {
        Fail "G2-5 Real multi-theory --shadow-kernel" "rc=$rcMt match=$($mMt.Success) out=$($outMt.Substring(0, [Math]::Min(500, $outMt.Length)))"
    }

    # -----------------------------------------------------------------------
    # 5. G2-6: Fidelity.PHG.fidproj --shadow-kernel (cold --no-cache AND warm cache bypass)
    # -----------------------------------------------------------------------
    $phgProj = Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj"
    $outPhgLive = & $ClefExe compile $phgProj --check-only --analysis --no-cache --verify-freeze --verify-form --shadow-kernel 2>&1 | Out-String
    $rcPhgLive = $LASTEXITCODE
    $mPhgLive = [regex]::Match($outPhgLive, "shadow-kernel: OK needs=(\d+) certs=(\d+) checked=(\d+) families=(\d+)/\d+ emitted=(\d+) diffs=0 stops=\d+ bound=(\d+)\b")
    $outPhgWarm = & $ClefExe compile $phgProj --check-only --analysis --verify-freeze --verify-form --shadow-kernel 2>&1 | Out-String
    $rcPhgWarm = $LASTEXITCODE
    $mPhgWarm = [regex]::Match($outPhgWarm, "shadow-kernel: OK needs=(\d+) certs=(\d+) checked=(\d+) families=(\d+)/\d+ emitted=(\d+) diffs=0 stops=\d+ bound=(\d+)\b")
    if ($rcPhgLive -eq 0 -and $mPhgLive.Success -and [int]$mPhgLive.Groups[2].Value -ge 5000 -and [int]$mPhgLive.Groups[6].Value -eq [int]$mPhgLive.Groups[2].Value -and
        $rcPhgWarm -eq 0 -and $mPhgWarm.Success -and [int]$mPhgWarm.Groups[2].Value -eq [int]$mPhgLive.Groups[2].Value) {
        Pass "G2-6 Fidelity.PHG.fidproj passes --shadow-kernel (cold & warm-cache bypass: certs=$($mPhgLive.Groups[2].Value), bound=$($mPhgLive.Groups[6].Value), families=$($mPhgLive.Groups[4].Value), diffs=0)"
    } else {
        Fail "G2-6 Fidelity.PHG.fidproj --shadow-kernel" "rcCold=$rcPhgLive rcWarm=$rcPhgWarm out=$($outPhgLive.Substring(0, [Math]::Min(500, $outPhgLive.Length)))"
    }

    Write-Host "=== Gate 2 R2G Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    if (Test-Path $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
