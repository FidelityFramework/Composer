param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_gate3_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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
    Write-Host "=== Gate 3 (Form -> kernel_whole Stages 0-11, PhgFswStores, FormKernelDriver, Houston Real-Number & 14-Kind Pending) R2G Battery ==="
    Write-Host "Compiler: $ClefExe"

    # -----------------------------------------------------------------------
    # 1. G3-1: Module presence + PHG001-PHG003 purity (zero VmSoaTable / extern let in Fidelity.PHG)
    # -----------------------------------------------------------------------
    $fswPath = Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\PhgFswStores.clef"
    $drvPath = Join-Path $ws "clef\src\Clef.Compiler.Service\Verification\Contracts\FormKernelDriver.clef"
    $phgSrcDir = Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG"
    $purityHits = Get-ChildItem -Path $phgSrcDir -Filter "*.clef" | Select-String -Pattern "\bVmSoaTable\b|\bextern\s+let\b"
    if ((Test-Path $fswPath) -and (Test-Path $drvPath) -and (-not $purityHits -or $purityHits.Count -eq 0)) {
        Pass "G3-1 PhgFswStores.clef & FormKernelDriver.clef present with zero VmSoaTable/extern let in Fidelity.PHG (PHG001-PHG003)"
    } else {
        Fail "G3-1 Module presence & PHG purity" "fsw=$(Test-Path $fswPath) drv=$(Test-Path $drvPath) purityHits=$(if ($purityHits) { $purityHits.Count } else { 0 })"
    }

    # -----------------------------------------------------------------------
    # 2. G3-2: Format-independent exact decimal literals in FormSoA (Houston Real-Number Alignment)
    #    - 1.0, 1.00, 1e0, 10e-1 -> single canonical (1, 0) entry & identical UnitDigest
    #    - 0.1 vs 0.10000000000000000555111512312578 -> DISTINCT exact decimals in FormSoA
    #      (no double rounding for posit64 / Q1.62!), BOTH realizing bit-exact 0 ULP IEEE f64!
    # -----------------------------------------------------------------------
    $decSrc = Join-Path $tmpDir "exact_decimal_form.clef"
    $decDump = Join-Path $tmpDir "exact_decimal_form.dump"
    [System.IO.File]::WriteAllText($decSrc, @"
module ExactDecimalFormTest

let testDecimals () : float =
    let a = 1.0
    let b = 1.00
    let c = 1e0
    let d = 10e-1
    let z = -0.0
    let p1 = 0.1
    let p1Wide = 0.10000000000000000555111512312578
    let p1WideSci = 1.0000000000000000555111512312578e-1
    let q62 = 0.33333333333333333333333333333333
    let bigExp = 1e1_0
    a + b + c + d + z + p1 + p1Wide + p1WideSci + q62 + bigExp

[<EntryPoint>]
let main (_argv: string array) : int =
    let r = testDecimals ()
    if r > 4.0 then 0 else 1
"@)
    $outDec = & $ClefExe compile $decSrc --check-only --verify-form --verify-freeze --dump-form --no-cache -o $decDump 2>&1 | Out-String
    $rcDec = $LASTEXITCODE
    $dDec = if (Test-Path $decDump) { [System.IO.File]::ReadAllText($decDump) } else { "" }
    # Exact decimal (1, 0) interned ONCE for 1.0, 1.00, 1e0, 10e-1!
    $oneCanonTbl = [regex]::Matches($dDec, "k=2 v0=1 v1=0\b")
    $oneBitsNodes = [regex]::Matches($dDec, "CReal\(bits=4607182418800017408\)")
    # 0.1 is (1, -1) while 0.10000000000000000555111512312578 & 1.0000000000000000555111512312578e-1 share ONE big-decimal entry!
    $p1CanonTbl = [regex]::Matches($dDec, "k=2 v0=1 v1=-1\b")
    $p1F64Tbl = [regex]::Matches($dDec, "k=2 .* f64=4591870180066957722\b")
    $p1BitsNodes = [regex]::Matches($dDec, "CReal\(bits=4591870180066957722\)")
    $bigDecTag = $dDec -match "bigdec="
    $expUnderOk = $dDec -match "k=2 v0=1 v1=10\b"
    if ($rcDec -eq 0 -and $outDec -match "form-verify: OK" -and
        $oneCanonTbl.Count -eq 1 -and $oneBitsNodes.Count -ge 4 -and
        $p1CanonTbl.Count -eq 1 -and $p1F64Tbl.Count -eq 2 -and $p1BitsNodes.Count -ge 3 -and $bigDecTag -and $expUnderOk) {
        Pass "G3-2 FormSoA exact decimal canonicalization (1.0==1.00==1e0==10e-1 -> 1 row (1,0); 1e1_0 -> (1,10); 0.1 != 32-digit literal -> 2 Form rows, same 0-ULP f64)"
    } else {
        Fail "G3-2 FormSoA exact decimal canonicalization" "rc=$rcDec oneTbl=$($oneCanonTbl.Count) oneNodes=$($oneBitsNodes.Count) p1Tbl=$($p1CanonTbl.Count) p1F64=$($p1F64Tbl.Count) p1Nodes=$($p1BitsNodes.Count) big=$bigDecTag expUnder=$expUnderOk"
    }

    # -----------------------------------------------------------------------
    # 3. G3-3: Native Fidelity.PHG.Tests Gate 3 suite:
    #    - Exact decimal canonicalization + UnitDigest equality for 1.0/1.00/1e0
    #    - Format-tagged CREAL_FMT_{IEEE64,IEEE32,FIXED,POSIT,QUIRE} positive & tamper rejection
    #      (incl. Posit rejecting fixed IEEE ULP floor & NaR; Quire 16n/800/f+g+ceil(log2 N) + single round)
    #    - PhgFswStores: FormPreMonoSoA (Maranget, CSR, DomParent, Tarjan SCC, KernelGuard N!),
    #      MonoSummarySoA (EFLAG_IS_CLAUSE, dual-mode KnownReads), DemandHoudiniSoA
    # -----------------------------------------------------------------------
    $phgTestsProj = Join-Path $ws "Fidelity.PHG\tests\Fidelity.PHG.Tests\Fidelity.PHG.Tests.fidproj"
    $phgTestsExe = Join-Path $tmpDir "Fidelity.PHG.Tests.exe"
    $outBuildPhg = & $ClefExe compile $phgTestsProj --no-cache -o $phgTestsExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $phgTestsExe)) {
        $outRunPhg = & $phgTestsExe 2>&1 | Out-String
        if ($LASTEXITCODE -eq 0 -and $outRunPhg -match "Gate 3 exact decimals, format-tagged real certs, & PhgFswStores passed") {
            Pass "G3-3 Native Fidelity.PHG.Tests proves exact decimals, CREAL_FMT_* certs (IEEE/Fixed/Posit/Quire), & PhgFswStores"
        } else {
            Fail "G3-3 Native Fidelity.PHG.Tests Gate 3 suite" "rc=$LASTEXITCODE out=$($outRunPhg.Substring(0, [Math]::Min(450, $outRunPhg.Length)))"
        }
    } else {
        Fail "G3-3 Fidelity.PHG.Tests compile" "rc=$LASTEXITCODE out=$($outBuildPhg.Substring(0, [Math]::Min(400, $outBuildPhg.Length)))"
    }

    # -----------------------------------------------------------------------
    # 4. G3-4: Native FormKernelDriver harness linking Fidelity.PHG + Clef.Compiler.Service:
    #    (a) Real Form -> kernel_whole Stages 0-11 (elaborate -> bound EmittedSoA + MonoSummarySoA)
    #    (b) DemandHoudiniSoA emitting VersionCheck.form_ok form_hint (valid accepted, tampered rejected)
    #    (c) Independent FormSoA SitePremPool extraction: genuine Form-grounded cert ACCEPTED,
    #        fabricated solver-pushed premise NOT in FormSoA REJECTED fail-closed!
    #    (d) Form-computed Needs & Facts matching legacy phgObs/phgCts
    # -----------------------------------------------------------------------
    $harnessDir = Join-Path $tmpDir "g3_driver_harness"
    New-Item -ItemType Directory -Path $harnessDir -Force | Out-Null
    $harnessProj = Join-Path $harnessDir "G3DriverHarness.fidproj"
    $harnessSrc = Join-Path $harnessDir "Program.clef"
    $harnessExe = Join-Path $tmpDir "G3DriverHarness.exe"
    $phgPath = (Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj").Replace('\', '/')
    $ccsPath = (Join-Path $ws "clef\src\Clef.Compiler.Service\Clef.Compiler.Service.fidproj").Replace('\', '/')
    $arenaPath = (Join-Path $ws "clef\src\Clef.Arena\Clef.Arena.fidproj").Replace('\', '/')
    [System.IO.File]::WriteAllText($harnessProj, @"
[package]
name = "G3DriverHarness"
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
module G3DriverHarness

open Fidelity.PHG.PhgTypes
open Fidelity.PHG.PhgCompilerSlots
open Fidelity.PHG.PhgSoaLayout
open Fidelity.PHG.PhgCsrGraph
open Fidelity.PHG.PhgForm
open Fidelity.PHG.PhgCertEmitted
open Fidelity.PHG.PhgFswStores
open Clef.Compiler.Service.Verification.ProofKernel.StarHubSaturation
open Clef.Compiler.Service.Verification.Contracts.FormKernelDriver

let buildTestForm () : FormSoA =
    ensure fun f -> f.Counts.Length = FC_COUNTS_LEN && f.TargetInfo.Length = FT_TARGET_LEN && f.FrontChecksMask.Length = 1 && f.FreezeDigest.Length = FREEZE_DIGEST_WORDS
    let f = formSoaCreate 64
    let noArgs : int array = Array.zeroCreate 1
    let intTy = formInternType f FTY_NUM_INT 0 noArgs 0
    let realTy = formInternType f FTY_NUM_REAL 0 noArgs 0
    let boolTy = formInternType f FTY_BOOL 0 noArgs 0
    let u0 = formBeginUnit f
    let fromId = 0
    // r1: constant 10 (dividend)
    let c10 = formInternConst f FCONST_INT 10 0 intTy
    let r1 = formAppendNode f FCON_TCONST 0 intTy c10 0 0 fromId
    // r2: constant 2 (non-zero divisor)
    let c2 = formInternConst f FCONST_INT 2 0 intTy
    let r2 = formAppendNode f FCON_TCONST 0 intTy c2 0 0 fromId
    // r3: 10 / 2 (prim 103 -> num = 104)
    let kDiv = formAppendKid f r1 0
    let _ = formAppendKid f r2 1
    let r3 = if kDiv >= 0 then formAppendNode f FCON_TPRIM_AS 0 intTy (103 + 1) kDiv 2 fromId else -1
    // r4: real literal 1.0 canonical (1, 0)
    let cR1 = formInternConst f FCONST_REAL 100 (-2) realTy
    let r4 = formAppendNode f FCON_TCONST 0 realTy cR1 0 0 fromId
    // r5: true literal for clause `check true`
    let cTrue = formInternConst f FCONST_BOOL 1 0 boolTy
    let r5 = formAppendNode f FCON_TCONST 0 boolTy cTrue 0 0 fromId
    // r6: clause KCase 90 FCLAUSE_CHECK (5) wrapping r5
    let ctorCheck = formInternCtor f FCTOR_CASE FORM_CLAUSE_TYPE_ID FCLAUSE_CHECK
    let kCl = formAppendKid f r5 0
    let r6 = if kCl >= 0 then formAppendNode f FCON_TMAKE_AS 1 intTy ctorCheck kCl 1 fromId else -1
    // r7: QWild pattern for clause let _ = KCase 90 2 [true] in r3
    let r7 = formAppendNode f FCON_QWILD 0 (-1) 0 0 0 fromId
    let kLet = formAppendKid f r7 0
    let _ = formAppendKid f r6 1
    let _ = formAppendKid f r3 2
    let r8 = if kLet >= 0 then formAppendNode f FCON_TLET_IN_AS (formPackFlags FSTATED_FALSE FBOUND_HERE) intTy 0 kLet 3 fromId else -1
    // r9: QVar x binding let x = r8 in r4
    let r9 = formAppendNode f FCON_QVAR 0 intTy 0 0 0 fromId
    let kTop = formAppendKid f r9 0
    let _ = formAppendKid f r8 1
    let _ = formAppendKid f r4 2
    let r10 = if kTop >= 0 then formAppendNode f FCON_TLET_IN_AS (formPackFlags FSTATED_FALSE FBOUND_IN_MODULE) realTy 0 kTop 3 fromId else -1
    if u0 >= 0 && r10 >= 1 then let _ = formAppendChain f r10 1 u0 FSTATED_FALSE 0 0 in ()
    // Complete 27/27 LaterParts + 23/23 FrontChecks + TargetInfo + stated list marks
    let mutable lk = 0
    while lk < FORM_LATER_PART_KINDS do
        if lk <> FLPART_INFERRED then
            let _ = formAppendLaterPart f lk true 0 0 0
            ()
        lk <- lk + 1
    let mutable fc = 0
    while fc < FORM_FRONT_CHECKS_COUNT do
        formRecordFrontCheck f fc
        fc <- fc + 1
    f.Counts.[FC_WRITTEN_STATED] <- 1
    f.Counts.[FC_INLINED_STATED] <- 1
    f.Counts.[FC_INFERRED_STATED] <- 1
    f.TargetInfo.[FT_REALS] <- 2
    f.TargetInfo.[FT_WHOLES] <- 2
    f.TargetInfo.[FT_OFFERS_ELEMS] <- 1073741824
    f.TargetInfo.[FT_OFFERS_BYTES] <- 1073741824
    f.TargetInfo.[FT_OFFERS_LIST_ELEMS] <- 1073741824
    f.TargetInfo.[FT_STORAGE] <- 1
    f.TargetInfo.[FT_WORD_SIZE] <- 64
    if u0 >= 0 then let _ = formEndUnit f u0 in ()
    formFreeze f
    f

[<EntryPoint>]
let main (_argv: string array) : int =
    let f = buildTestForm ()
    let phgHdr : int array = Array.zeroCreate 32
    let phgObs = phgObsSoaCreate 8
    let phgCts = phgCtsSoaCreate 8
    let ledger = liveCertLedgerCreate 32 32
    ledger.Enabled.[0] <- 1
    let drvStats : int array = Array.zeroCreate 24
    let res = fkRunWholeKernel f phgHdr phgObs phgCts ledger drvStats
    // Verify real Form -> kernel_whole ran all stages:
    //  - Stage 0-1 valid (answer <> FK_ANS_BROKEN)
    //  - Stage 2 real EmittedSoA created with real children & realized f64 bits for r4 (4607182418800017408)
    //  - Stage 5-7 computed Form needs (DivNonZero @ r3, Prove @ r6) & discharged them with independent Form premises!
    let okRealBits =
        res.Emitted.Counts.Length = EC_LEN &&
        res.Emitted.Counts.[EC_REAL_CNT] >= 1 &&
        res.Emitted.ConstRealFmt.Length >= 1 &&
        res.Emitted.ConstRealBits.Length >= 1 &&
        res.Emitted.ConstRealFmt.[0].Val = CREAL_FMT_IEEE64 &&
        res.Emitted.ConstRealBits.[0] = 4607182418800017408
    let okRun =
        res.Answer = FK_ANS_YES &&
        res.EmittedRows >= 8 &&
        res.RealConstRealized >= 1 &&
        okRealBits &&
        res.FormNeeds >= 2 &&
        res.FormDischarged >= 2 &&
        res.FormPremVerified >= 2 &&
        res.FormBoundWidths >= 2 &&
        res.FormBoundChecks >= 1 &&
        res.Emitted.ProvenCertIdx.[0].Idx >= 0 &&
        res.EmittedVerifyCode = EMIT_VER_OK

    // Soundness pins:
    //  (a) Overflowing `1e300 / 1e-300` MUST NOT be falsely discharged (`FormRealVerified = 0`)!
    //  (b) `10.0 / 2.0` IS soundly micro-tick enclosed & discharged (`FormRealVerified = 1`)!
    //  (c) `10 / 0` MUST return `FK_ANS_NO` (NEVER `FK_ANS_YES`)!
    let finishSmall (fm: FormSoA) (u: int) : unit =
        require (fm.Counts.Length = FC_COUNTS_LEN && fm.TargetInfo.Length = FT_TARGET_LEN && fm.FrontChecksMask.Length = 1 && fm.FreezeDigest.Length = FREEZE_DIGEST_WORDS && u >= -1 && u < fm.Units.StartRow.Length)
        let mutable lk2 = 0
        while lk2 < FORM_LATER_PART_KINDS do
            if lk2 <> FLPART_INFERRED then let _ = formAppendLaterPart fm lk2 true 0 0 0 in ()
            lk2 <- lk2 + 1
        let mutable fc2 = 0
        while fc2 < FORM_FRONT_CHECKS_COUNT do
            formRecordFrontCheck fm fc2
            fc2 <- fc2 + 1
        fm.Counts.[FC_WRITTEN_STATED] <- 1
        fm.Counts.[FC_INLINED_STATED] <- 1
        fm.Counts.[FC_INFERRED_STATED] <- 1
        fm.TargetInfo.[FT_REALS] <- 2
        fm.TargetInfo.[FT_WHOLES] <- 2
        fm.TargetInfo.[FT_OFFERS_ELEMS] <- 1073741824
        fm.TargetInfo.[FT_OFFERS_BYTES] <- 1073741824
        fm.TargetInfo.[FT_OFFERS_LIST_ELEMS] <- 1073741824
        fm.TargetInfo.[FT_STORAGE] <- 1
        fm.TargetInfo.[FT_WORD_SIZE] <- 64
        if u >= 0 then let _ = formEndUnit fm u in ()
        formFreeze fm

    let noA : int array = Array.zeroCreate 1
    let fOvf = formSoaCreate 32
    let _ = formInternType fOvf FTY_NUM_INT 0 noA 0
    let _ = formInternType fOvf FTY_NUM_REAL 0 noA 0
    let uOvf = formBeginUnit fOvf
    let c300 = formInternConst fOvf FCONST_REAL 1 300 1
    let cm300 = formInternConst fOvf FCONST_REAL 1 (-300) 1
    let o1 = formAppendNode fOvf FCON_TCONST 0 1 c300 0 0 0
    let o2 = formAppendNode fOvf FCON_TCONST 0 1 cm300 0 0 0
    let ko = formAppendKid fOvf o1 0; let _ = formAppendKid fOvf o2 1
    let o3 = if ko >= 0 then formAppendNode fOvf FCON_TPRIM_AS 0 1 (120 + 1) ko 2 0 else -1
    if uOvf >= 0 && o3 >= 1 then let _ = formAppendChain fOvf o3 1 uOvf FSTATED_FALSE 0 0 in ()
    finishSmall fOvf uOvf
    let resOvf = fkRunWholeKernel fOvf phgHdr phgObs phgCts ledger drvStats
    let okNoFakeReal = resOvf.FormRealVerified = 0 && resOvf.Answer = FK_ANS_NO

    let fRealOk = formSoaCreate 32
    let _ = formInternType fRealOk FTY_NUM_INT 0 noA 0
    let _ = formInternType fRealOk FTY_NUM_REAL 0 noA 0
    let uRok = formBeginUnit fRealOk
    let c10r = formInternConst fRealOk FCONST_REAL 10 0 1
    let c2r = formInternConst fRealOk FCONST_REAL 2 0 1
    let ro1 = formAppendNode fRealOk FCON_TCONST 0 1 c10r 0 0 0
    let ro2 = formAppendNode fRealOk FCON_TCONST 0 1 c2r 0 0 0
    let kro = formAppendKid fRealOk ro1 0; let _ = formAppendKid fRealOk ro2 1
    let ro3 = if kro >= 0 then formAppendNode fRealOk FCON_TPRIM_AS 0 1 (120 + 1) kro 2 0 else -1
    if uRok >= 0 && ro3 >= 1 then let _ = formAppendChain fRealOk ro3 1 uRok FSTATED_FALSE 0 0 in ()
    finishSmall fRealOk uRok
    let resRok = fkRunWholeKernel fRealOk phgHdr phgObs phgCts ledger drvStats
    let okGoodReal = resRok.FormRealVerified = 1

    let fDiv0 = formSoaCreate 32
    let _ = formInternType fDiv0 FTY_NUM_INT 0 noA 0
    let uD0 = formBeginUnit fDiv0
    let c10i = formInternConst fDiv0 FCONST_INT 10 0 0
    let c0i = formInternConst fDiv0 FCONST_INT 0 0 0
    let d1 = formAppendNode fDiv0 FCON_TCONST 0 0 c10i 0 0 0
    let d2 = formAppendNode fDiv0 FCON_TCONST 0 0 c0i 0 0 0
    let kd0 = formAppendKid fDiv0 d1 0; let _ = formAppendKid fDiv0 d2 1
    let d3 = if kd0 >= 0 then formAppendNode fDiv0 FCON_TPRIM_AS 0 0 (103 + 1) kd0 2 0 else -1
    if uD0 >= 0 && d3 >= 1 then let _ = formAppendChain fDiv0 d3 1 uD0 FSTATED_FALSE 0 0 in ()
    finishSmall fDiv0 uD0
    let resD0 = fkRunWholeKernel fDiv0 phgHdr phgObs phgCts ledger drvStats
    let okDiv0Refused = resD0.Answer = FK_ANS_NO

    // Independent FormSoA premise tamper test:
    // Fabricate a valid Farkas certificate with a fake premise row (x <= -999) that does NOT exist in frozen FormSoA,
    // push it into solver's ledger.SitePremPool, and prove fkVerifyCertWithFormPremises REJECTS it fail-closed!
    let fakePremOut : int array = Array.zeroCreate 3
    let fakeGoalH = certComputeGoalHash CGOAL_OBLIGATION 99 3 (int ObligationKind.DivNonZero) 0
    let fakeCert = pkEmitBoundFarkasGap ledger 99 3 0 CGOAL_OBLIGATION fakeGoalH 0 (-999) 1 fakePremOut
    let okSolverAccepted =
        fakeCert >= 0 &&
        certVerifyBoundOne ledger.Buf ledger.Buf.Scratch fakeCert 99 3 fakePremOut.[0] fakeGoalH ledger.SitePremPool fakePremOut.[1] fakePremOut.[2] = CERT_VERDICT_ACCEPTED
    let okFormRejected =
        fakeCert >= 0 &&
        fkVerifyCertWithFormPremises f res.PreMono ledger.Buf fakeCert 99 3 fakeGoalH = CERT_VERDICT_REJECTED

    // DemandHoudiniSoA VersionCheck.form_ok hint check: valid accepted, tampered rejected!
    let dh = demandHoudiniCreate 16 64
    let okHint =
        let adds : int array = [ 101; 102 ]
        let vars : int array = [ 101 ]
        let freeV : int array = [ 200 ]
        let hValid = fkRecordAndVerifyFormHint dh 8 adds 2 vars 1 freeV 1 50
        let badVars : int array = [ 999 ] // var 999 not in adds -> VersionCheck.form_ok MUST reject!
        let hBad = fkRecordAndVerifyFormHint dh 8 adds 2 badVars 1 freeV 1 50
        hValid = FORM_HINT_OK && hBad = FORM_HINT_REJECTED

    if okRun && okNoFakeReal && okGoodReal && okDiv0Refused && okSolverAccepted && okFormRejected && okHint then
        Console.writeln "G3-DRIVER-HARNESS-OK"
        0
    else
        if not okRun then
            if res.Answer <> FK_ANS_YES then Console.writeln "FAIL: Answer"
            if res.Stage01VerifyCode <> FVER_OK then Console.writeln (String.concat2 "FAIL: Stage01VerifyCode=" (formVerifyCodeName res.Stage01VerifyCode))
            if res.EmittedRows < 8 then Console.writeln "FAIL: EmittedRows"
            if res.RealConstRealized < 1 then Console.writeln "FAIL: RealConstRealized"
            if not okRealBits then Console.writeln "FAIL: okRealBits"
            if res.FormNeeds < 2 then Console.writeln "FAIL: FormNeeds"
            if res.FormDischarged < 2 then Console.writeln "FAIL: FormDischarged"
            if res.FormPremVerified < 2 then Console.writeln "FAIL: FormPremVerified"
            if res.FormBoundWidths < 2 then Console.writeln "FAIL: FormBoundWidths"
            if res.FormBoundChecks < 1 then Console.writeln "FAIL: FormBoundChecks"
            if res.Emitted.ProvenCertIdx.[0].Idx < 0 then Console.writeln "FAIL: ProvenCertIdx"
            if res.EmittedVerifyCode <> EMIT_VER_OK then Console.writeln "FAIL: EmittedVerifyCode"
        if not okNoFakeReal then Console.writeln "FAIL: okNoFakeReal"
        if not okGoodReal then Console.writeln "FAIL: okGoodReal"
        if not okDiv0Refused then Console.writeln "FAIL: okDiv0Refused"
        if not okSolverAccepted then Console.writeln "FAIL: okSolverAccepted"
        if not okFormRejected then Console.writeln "FAIL: okFormRejected"
        if not okHint then Console.writeln "FAIL: okHint"
        1
"@)
    $outBuildH = & $ClefExe compile $harnessProj --no-cache -o $harnessExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $harnessExe)) {
        $outRunH = & $harnessExe 2>&1 | Out-String
        if ($LASTEXITCODE -eq 0 -and $outRunH -match "G3-DRIVER-HARNESS-OK") {
            Pass "G3-4 Native FormKernelDriver harness: Stages 0-11, bound EmittedSoA, independent FormSoA premise rejection of fabricated solver premise, & DemandHoudini form_hint"
        } else {
            Fail "G3-4 Native FormKernelDriver harness run" "rc=$LASTEXITCODE out=$($outRunH.Substring(0, [Math]::Min(450, $outRunH.Length)))"
        }
    } else {
        Fail "G3-4 Native FormKernelDriver harness build" "rc=$LASTEXITCODE out=$($outBuildH.Substring(0, [Math]::Min(450, $outBuildH.Length)))"
    }

    # -----------------------------------------------------------------------
    # 5. G3-5: Dossier.clef exact 14-kind pendingByKind & obligationsByKind JSON + sum equality
    # -----------------------------------------------------------------------
    $dosSrc = Join-Path $tmpDir "dossier_14kinds.clef"
    $dosJson = Join-Path $tmpDir "dossier_14kinds.json"
    [System.IO.File]::WriteAllText($dosSrc, @"
module Dossier14KindsTest

let safeDiv (a: int) (b: int) : int =
    require (b <> 0)
    a / b

let openArr (xs: int array) (i: int) : int =
    xs.[i]

[<EntryPoint>]
let main (argv: string array) : int =
    let arr : int array = Array.zeroCreate 4
    let idx = argv.Length
    safeDiv 10 2 + openArr arr idx
"@)
    # Stage 3 strict --check-only/--emit-ir parity: unsettled openArr on fixed-size array MUST fail default --check-only (CCS8483) and pass --report-open for exploratory dossier inspection!
    $outDosStrict = & $ClefExe compile $dosSrc --check-only --analysis --no-cache 2>&1 | Out-String
    $rcDosStrict = $LASTEXITCODE
    $outDos = & $ClefExe compile $dosSrc --check-only --report-open --analysis --no-cache --verify-freeze --verify-form --shadow-kernel --emit-dossier $dosJson 2>&1 | Out-String
    $rcDos = $LASTEXITCODE
    if ($rcDosStrict -ne 0 -and $outDosStrict -match "CCS8483" -and $rcDos -eq 0 -and (Test-Path $dosJson)) {
        $jObj = [System.IO.File]::ReadAllText($dosJson) | ConvertFrom-Json
        $all14 = @("DivNonZero","ArrBounds","RangeBounds","MatchExhaustive","RegionLifetime","BitwiseBounds","RealRange","ContractCheck","AxisShape","BitsDomain","ArenaCapacity","EnumConstant","AbiArgument","LiteralConstant")
        $hasAll14Pend = $true
        $hasAll14Tot = $true
        $sumPend = 0
        $sumTot = 0
        foreach ($k in $all14) {
            if ($null -eq $jObj.summary.pendingByKind.$k) { $hasAll14Pend = $false } else { $sumPend += [int]$jObj.summary.pendingByKind.$k }
            if ($null -eq $jObj.summary.obligationsByKind.$k) { $hasAll14Tot = $false } else { $sumTot += [int]$jObj.summary.obligationsByKind.$k }
        }
        $sumMatch = ($sumPend -gt 0) -and ($sumPend -eq [int]$jObj.summary.obligationsPending) -and ($sumTot -eq [int]$jObj.summary.obligationsTotal)
        $printedPend = $outDos -match "pendingByKind=\["
        if ($hasAll14Pend -and $hasAll14Tot -and $sumMatch -and $printedPend) {
            Pass "G3-5 Dossier.clef emits all 14 pendingByKind & obligationsByKind with exact sum equality (pending=$sumPend, total=$sumTot) & prints pendingByKind"
        } else {
            Fail "G3-5 Dossier 14-kind pendingByKind" "has14P=$hasAll14Pend has14T=$hasAll14Tot sumP=$sumPend/$($jObj.summary.obligationsPending) sumT=$sumTot/$($jObj.summary.obligationsTotal) printed=$printedPend"
        }
    } else {
        Fail "G3-5 Dossier 14-kind compile" "rc=$rcDos exists=$(Test-Path $dosJson) out=$($outDos.Substring(0, [Math]::Min(400, $outDos.Length)))"
    }

    # -----------------------------------------------------------------------
    # 6. G3-6: Fidelity.PHG.fidproj --check-only --analysis --no-cache --verify-freeze --verify-form --shadow-kernel
    #    exercises real FormKernelDriver + prints form-kernel: line & 14-kind pendingByKind
    # -----------------------------------------------------------------------
    $phgProj = Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj"
    $phgDos = Join-Path $tmpDir "phg_dossier.json"
    $outPhg = & $ClefExe compile $phgProj --check-only --analysis --no-cache --verify-freeze --verify-form --shadow-kernel --emit-dossier $phgDos 2>&1 | Out-String
    $rcPhg = $LASTEXITCODE
    $mFk = [regex]::Match($outPhg, "form-kernel:.*needs=(\d+).*discharged=(\d+).*formPrem=(\d+).*emitted=(\d+).*boundW=(\d+).*sccs=(\d+)")
    if ($rcPhg -eq 0 -and $outPhg -match "shadow-kernel: OK" -and $mFk.Success -and [int]$mFk.Groups[1].Value -gt 0 -and [int]$mFk.Groups[4].Value -gt 1000 -and [int]$mFk.Groups[5].Value -gt 0) {
        Pass "G3-6 Fidelity.PHG.fidproj passes real Form -> kernel_whole (needs=$($mFk.Groups[1].Value), discharged=$($mFk.Groups[2].Value), formPrem=$($mFk.Groups[3].Value), emitted=$($mFk.Groups[4].Value), boundW=$($mFk.Groups[5].Value), sccs=$($mFk.Groups[6].Value))"
    } else {
        Fail "G3-6 Fidelity.PHG.fidproj FormKernelDriver" "rc=$rcPhg match=$($mFk.Success) out=$($outPhg.Substring(0, [Math]::Min(500, $outPhg.Length)))"
    }

    # -----------------------------------------------------------------------
    # 7. G3-7: End-to-end Baker metadata decls (`measure`, `dimension`) + float div through --shadow-kernel
    # -----------------------------------------------------------------------
    $declSrc = Join-Path $tmpDir "baker_decls_e2e.clef"
    [System.IO.File]::WriteAllText($declSrc, @"
module BakerDeclsE2eTest

measure m
measure s

let ratio () : float =
    10.0 / 2.0

[<EntryPoint>]
let main (_argv: string array) : int =
    let r = ratio ()
    if r > 4.0 then 0 else 1
"@)
    $outDecl = & $ClefExe compile $declSrc --check-only --analysis --no-cache --verify-freeze --verify-form --shadow-kernel 2>&1 | Out-String
    $rcDecl = $LASTEXITCODE
    $mDecl = [regex]::Match($outDecl, "form-kernel:.*realF64=(\d+).*decl=(\d+).*diffs=0")
    if ($rcDecl -eq 0 -and $outDecl -match "shadow-kernel: OK" -and $mDecl.Success -and [int]$mDecl.Groups[1].Value -ge 2 -and [int]$mDecl.Groups[2].Value -ge 2) {
        Pass "G3-7 End-to-end Baker measure decls & float div verified via FormKernelDriver (realF64=$($mDecl.Groups[1].Value), decl=$($mDecl.Groups[2].Value), diffs=0)"
    } else {
        Fail "G3-7 End-to-end Baker decls" "rc=$rcDecl match=$($mDecl.Success) out=$($outDecl.Substring(0, [Math]::Min(500, $outDecl.Length)))"
    }

    Write-Host "=== Gate 3 R2G Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    if (Test-Path $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
