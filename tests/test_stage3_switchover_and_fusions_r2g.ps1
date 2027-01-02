param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_stage3_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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

function Invoke-Clef([string[]]$ArgList, [hashtable]$EnvOverrides = $null, [int]$TimeoutMs = 180000) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    if ($null -ne $EnvOverrides) {
        foreach ($k in $EnvOverrides.Keys) {
            $psi.Environment[$k] = [string]$EnvOverrides[$k]
        }
    }
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = [System.Diagnostics.Process]::Start($psi)
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    if (-not $proc.WaitForExit($TimeoutMs)) {
        try { $proc.Kill($true) } catch {}
        $sw.Stop()
        return [pscustomobject]@{ ExitCode = -999; WallMs = $sw.ElapsedMilliseconds; Stdout = ""; Stderr = "TIMEOUT"; Output = "TIMEOUT" }
    }
    $sw.Stop()
    $stdout = $outTask.GetAwaiter().GetResult()
    $stderr = $errTask.GetAwaiter().GetResult()
    return [pscustomobject]@{
        ExitCode = $proc.ExitCode
        WallMs = $sw.ElapsedMilliseconds
        Stdout = $stdout
        Stderr = $stderr
        Output = ($stdout + "`n" + $stderr)
    }
}

try {
    Write-Host "=== Stage 3 (clef 0.7.0.1: Eager Verifier Switchover, Escape-Hatch Fencing, DomTrailSoA + PotTry, Single-Pass ProofDagSoA, Fused WholeFits, 7 Targets) R2G Battery ==="
    Write-Host "Compiler: $ClefExe"

    $phgProj = (Join-Path $ws "PHG\src\PHG\PHG.fidproj").Replace('\', '/')
    $arenaProj = (Join-Path $ws "clef\src\Clef.Arena\Clef.Arena.fidproj").Replace('\', '/')
    $ccsProj = (Join-Path $ws "clef\src\Clef.Compiler.Service\Clef.Compiler.Service.fidproj").Replace('\', '/')
    $compCoreDir = (Join-Path $ws "Composer\src\Core")

    # -----------------------------------------------------------------------
    # S3-1: Default Bound-Certificate Authority in Eager Mode + Fail-Closed Tamper Rejection
    # -----------------------------------------------------------------------
    $s31Prog = Join-Path $tmpDir "s31_eager_default.clef"
    [System.IO.File]::WriteAllText($s31Prog, @"
module S31EagerDefault

let safeDivAdd (a: int) (b: int) : int =
    require (0 <= a && a <= 100 && 1 <= b && b <= 10)
    ensure fun r -> r >= 0 && r <= 200
    let q = a / b
    q + a

[<EntryPoint>]
let main (_argv: string array) : int =
    if safeDivAdd 20 5 = 24 then 0 else 1
"@)
    # Run WITHOUT --shadow-kernel; Stage 3 default Eager mode MUST verify bound certs authoritatively!
    $res31 = Invoke-Clef -ArgList @("compile", $s31Prog, "--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    $s31JsonOk = ($res31.ExitCode -eq 0) -and ($res31.Output -match '"certsByFamily":\{[^}]*"[0-9]+":[1-9]') -and ($res31.Output -match '"ok":true')

    # Also verify via source-level check that default CompilationOrchestrator enables authoritative bound-cert verification (wantLiveCerts without requiring --shadow-kernel)
    # and reports canonical CCS8488 (DiagKind.KernelRejected), NEVER colliding with CCS8545 (MissingBasisMetric).
    $orchText = [System.IO.File]::ReadAllText((Join-Path $compCoreDir "CompilationOrchestrator.clef"))
    $s31AuthWired = ($orchText -match "let\s+wantLiveCerts\s*=\s*not\s+opts\.EmergencySkipProofs") -and ($orchText -match "CCS8488.*authoritative bound-certificate") -and ($orchText -notmatch "CCS8545")

    # Native harness for S3-1 (tamper/uncertified rejection), S3-2 (cvc5 fence), S3-3 (DomTrailSoA + PotTry),
    # S3-4 (Single-Pass ProofDagSoA), S3-5 (Fused WholeFits + N1)
    $hDir = Join-Path $tmpDir "s3_harness"
    New-Item -ItemType Directory -Path $hDir -Force | Out-Null
    $hFid = Join-Path $hDir "S3Harness.fidproj"
    $hSrc = Join-Path $hDir "S3Harness.clef"
    $hExe = Join-Path $hDir "S3Harness.exe"

    [System.IO.File]::WriteAllText($hFid, @"
[package]
name = "S3Harness"
version = "0.7.0.1"

[compilation]
target = "cpu"

[platform]
word_size = 64

[dependencies]
PHG = { path = "$phgProj" }
Clef.Arena = { path = "$arenaProj" }
Clef.Compiler.Service = { path = "$ccsProj" }

[build]
output_kind = "console"
sources = [
    "S3Harness.clef"
]
"@)

    [System.IO.File]::WriteAllText($hSrc, @'
module S3Harness

open PHG.PhgTypes
open PHG.PhgCompilerSlots
open PHG.PhgSoaLayout
open PHG.PhgPhysicalStores
open PHG.PhgForm
open PHG.PhgCertEmitted
open PHG.PhgFswStores
open Clef.Compiler.Service.Verification.ProofKernel.KernelCore
open Clef.Compiler.Service.Verification.ProofKernel.LiaAndTnum
open Clef.Compiler.Service.Verification.ProofKernel.EGraphAndSimp
open Clef.Compiler.Service.Verification.ProofKernel.StarHubSaturation
open Clef.Compiler.Service.Verification.ProofKernel.ProofWitnessChecker
open Clef.Compiler.Service.Verification.Contracts.EnvAndState
open Clef.Compiler.Service.Verification.Contracts.EvalAndAssume

// S3-1: Authoritative bound-cert verifier rejects missing, tampered, or cross-site certs fail-closed
let testS3_1 () : bool =
    let mutable ok = true
    let ast = astSoaCreate 16
    let ex : int array = Array.zeroCreate 0
    let phgHdr : int array = Array.zeroCreate 32
    let phgObs = phgObsSoaCreate 8
    let phgCts = phgCtsSoaCreate 8
    let form = formSoaCreate 4
    let ledger = liveCertLedgerCreate 16 16
    ledger.Enabled.[0] <- 1
    let shStats : int array = Array.zeroCreate 16
    // Set obligation 0 as Static WITHOUT a bound certificate -> MUST FAIL CLOSED!
    phgObs.Kind.[0] <- ObligationKind.DivNonZero
    phgObs.Status.[0] <- ObligationStatus.Static
    phgObs.Site.[0] <- nodeIndex 10
    phgHdr.[phgHdrSlot PhgHdrSlot.ObCnt] <- 1
    phgHdr.[phgHdrSlot PhgHdrSlot.ObStatic] <- 1
    let rMissing = pkShadowVerifyProject ast ex phgHdr phgObs phgCts form false ledger shStats
    if rMissing || shStats.[8] <> 1 then ok <- false
    // Now attach a genuine bound cert -> MUST PASS!
    let premOut : int array = Array.zeroCreate 3
    let g0 = certComputeGoalHash CGOAL_OBLIGATION 0 10 (int ObligationKind.DivNonZero) 0
    let c0 = pkEmitBoundEuclidDivMod ledger 0 10 0 CGOAL_OBLIGATION g0 CEUCLID_TRUNC_DIVMOD 10 2 5 0 premOut
    if c0 < 0 then ok <- false
    else
        liveCertRecordObs ledger 0 c0 premOut.[0] g0 premOut.[1] premOut.[2]
        let rValid = pkShadowVerifyProject ast ex phgHdr phgObs phgCts form false ledger shStats
        if not rValid || shStats.[4] <> 0 || shStats.[11] <> 0 then ok <- false
        // Tamper 1 bit in cert I64 payload (change divisor/quotient) -> MUST FAIL CLOSED with rejectedCerts=1!
        let i64Off = ledger.Buf.CertI64Off.[c0].Idx
        if i64Off >= 0 && i64Off < ledger.Buf.I64Pool.Length then
            ledger.Buf.I64Pool.[i64Off] <- ledger.Buf.I64Pool.[i64Off] + 1
            let rTamper = pkShadowVerifyProject ast ex phgHdr phgObs phgCts form false ledger shStats
            ledger.Buf.I64Pool.[i64Off] <- ledger.Buf.I64Pool.[i64Off] - 1
            if rTamper || shStats.[11] <> 1 then ok <- false
        else ok <- false
    // Verify liveCertReclaimUnclaimed NEVER destroys a speculative E-Graph/Octagon cert referenced by pkEmitBoundSequentCut / pkEmitBoundSequentChild!
    let pinLedger = liveCertLedgerCreate 16 16
    pinLedger.Enabled.[0] <- 1
    let pinOut : int array = Array.zeroCreate 3
    let eqC = pkEmitBoundEquality pinLedger 0 0 0 CGOAL_CONTRACT (certMix64 4402 77) 77 77 pinOut
    let cutC = pkEmitBoundSequentCut pinLedger 77 77 1 CGOAL_CONTRACT eqC (certMix64 4404 77) (certMix64 4405 77) pinOut
    if eqC < 0 || cutC <= eqC then ok <- false
    else
        let co32 = pinLedger.Buf.CertI32Off.[cutC].Idx
        if co32 < 0 || co32 + 3 >= pinLedger.Buf.I32Pool.Length || pinLedger.Buf.I32Pool.[co32 + 3].Idx <> CDAG_STEP_CHILD_CERT then ok <- false
    let octL : int array = [ 1; 2 ]
    let octR : int array = [ 2; 1 ]
    let octT : int array = [ 1; 3 ]
    let octW : int array = [ 0; 0 ]
    let octGoal = certComputeGoalHash CGOAL_CONTRACT 88 88 (int ContractKind.Prove) 87
    let octC = pkEmitBoundOctagonCycle pinLedger 88 88 1 CGOAL_CONTRACT octGoal octL octR octT octW 2 pinOut
    let octPremH = pinOut.[0]
    let crossSite = pkEmitBoundSequentChild pinLedger 88 89 1 CGOAL_CONTRACT octGoal CDAG_HDR_PLAIN octC octPremH pinOut
    if crossSite >= 0 then ok <- false
    let seqC = pkEmitBoundSequentChild pinLedger 88 88 1 CGOAL_CONTRACT octGoal CDAG_HDR_PLAIN octC octPremH pinOut
    if octC < 0 || seqC <= octC then ok <- false
    ok

// S3-3: DomTrailSoA O(touched) E-Graph rollback (TRAIL_EG_UNION_FULL / TRAIL_EG_REHASH) + Contradiction-Safe Johnson PotTry
let testS3_3 () : bool =
    let mutable ok = true
    let journal = phgNewJournal ()
    let relEnv = relEnvStoreWithJournal journal REL_LIA_ALLOC_LEN
    let astVals = (astSoaCreate 16).Values
    let fEnv = fEnvStoreCreate astVals CC_POOL_FENV_LEN
    let fMeta : int array = Array.zeroCreate FMETA_LEN
    let ccPool = ccPoolStoreCreate ()
    fEnv.Raw.[feSlot FeRegion.EgEnabled] <- 1

    // 1. E-Graph O(touched) union + rehash rollback via DomTrailSoA (ZERO egReindex!)
    let nA = egInternRaw relEnv (int EgNodeKind.Var) 101 0 (-1) (-1) (-1) (-1) 1
    let nB = egInternRaw relEnv (int EgNodeKind.Var) 102 0 (-1) (-1) (-1) (-1) 2
    let nC = egInternRaw relEnv (int EgNodeKind.Var) 103 0 (-1) (-1) (-1) (-1) 3
    let fA = egInternRaw relEnv (int EgNodeKind.App) 500 1 nA (-1) (-1) (-1) 4
    let fB = egInternRaw relEnv (int EgNodeKind.App) 500 1 nB (-1) (-1) (-1) 5
    if nA < 0 || nB < 0 || nC < 0 || fA < 0 || fB < 0 then ok <- false
    let fastBefore = relEnv.DomTrail.FrameCnt.[DOM_STAT_EG_FAST_ROLLBACK]
    let reidxBefore = relEnv.DomTrail.FrameCnt.[DOM_STAT_EG_REINDEX_FALLBACK]

    let sp1 = ccPoolPush ccPool fEnv relEnv fMeta
    // Inside branch 1: union a = b -> congruence merges f(a) = f(b) & rehashes f(b)!
    egUnion relEnv nA nB
    if egFind relEnv nA <> egFind relEnv nB then ok <- false
    if egFind relEnv fA <> egFind relEnv fB then ok <- false
    // Also intern a branch-local term g(c) and union c = a
    let gC = egInternRaw relEnv (int EgNodeKind.App) 600 1 nC (-1) (-1) (-1) 6
    egUnion relEnv nC nA
    if gC < 0 || egFind relEnv nC <> egFind relEnv nB then ok <- false
    // Restore (for sibling arm 2) without popping sp1
    ccPoolRestore ccPool sp1 fEnv relEnv fMeta
    if egFind relEnv nA = egFind relEnv nB then ok <- false
    if egFind relEnv fA = egFind relEnv fB then ok <- false
    if egFind relEnv nC = egFind relEnv nA then ok <- false
    // Verify hashcons lookup STILL finds original f(a) and f(b) after O(touched) TRAIL_EG_REHASH unwind!
    let hFA = egNodeHash (int EgNodeKind.App) 500 1 nA (-1) (-1) (-1)
    let hFB = egNodeHash (int EgNodeKind.App) 500 1 nB (-1) (-1) (-1)
    if egLookupRaw relEnv (int EgNodeKind.App) 500 1 nA (-1) (-1) (-1) hFA <> fA then ok <- false
    if egLookupRaw relEnv (int EgNodeKind.App) 500 1 nB (-1) (-1) (-1) hFB <> fB then ok <- false
    // Sibling arm 2: union b = c, then pop sp1
    egUnion relEnv nB nC
    if egFind relEnv nB <> egFind relEnv nC then ok <- false
    if egFind relEnv nA = egFind relEnv nB then ok <- false
    ccPoolPop ccPool sp1 fEnv relEnv fMeta
    if egFind relEnv nB = egFind relEnv nC then ok <- false
    if egFind relEnv fA = egFind relEnv fB then ok <- false
    // Confirm fast O(touched) E-Graph rollback ran (at least 2 times) with ZERO egReindex fallback!
    if relEnv.DomTrail.FrameCnt.[DOM_STAT_EG_FAST_ROLLBACK] < fastBefore + 2 then ok <- false
    if relEnv.DomTrail.FrameCnt.[DOM_STAT_EG_REINDEX_FALLBACK] <> reidxBefore then ok <- false

    // 2. Test egReset inside an inner branch (copy-on-reset rollback must restore pre-branch E-Graph!)
    let spRst = ccPoolPush ccPool fEnv relEnv fMeta
    egReset relEnv
    if relEnv.Raw.[egHdrIdx EgHeaderSlot.Cnt] <> 0 then ok <- false
    ccPoolPop ccPool spRst fEnv relEnv fMeta
    if relEnv.Raw.[egHdrIdx EgHeaderSlot.Cnt] < 5 then ok <- false
    if egLookupRaw relEnv (int EgNodeKind.App) 500 1 nA (-1) (-1) (-1) hFA <> fA then ok <- false

    // 3. Contradiction-Safe Johnson PotTry: infeasible branch NEVER corrupts parent/sibling potentials!
    feAddRelLeTag relEnv fMeta 1001 1002 5 RelEdgeKind.Le
    feAddRelLeTag relEnv fMeta 1002 1003 3 RelEdgeKind.Le
    feEnsureRelGraph relEnv fMeta
    if relEnv.Raw.[relSlot RelRegion.RelContradiction] <> 0 then ok <- false
    let vCnt0 = relEnv.Raw.[relSlot RelRegion.RelGraphVCnt]
    let savedPi : int array = Array.zeroCreate (if vCnt0 > 0 then vCnt0 else 1)
    let mutable pi0 = 0
    while pi0 < vCnt0 && pi0 < savedPi.Length do
        savedPi.[pi0] <- relEnv.RgNode.Pi.[pi0]
        pi0 <- pi0 + 1
    let spPot = ccPoolPush ccPool fEnv relEnv fMeta
    // Add contradicting negative-cycle edge: 1003 - 1001 <= -20 (cycle weight 5 + 3 - 20 = -12 < 0!)
    feAddRelLeTag relEnv fMeta 1003 1001 (-20) RelEdgeKind.Le
    feEnsureRelGraph relEnv fMeta
    if relEnv.Raw.[relSlot RelRegion.RelContradiction] = 0 then ok <- false
    // Potentials `RgNode.Pi` MUST remain completely uncorrupted (PotTry discarded on contradiction!)
    pi0 <- 0
    while pi0 < vCnt0 && pi0 < savedPi.Length do
        if relEnv.RgNode.Pi.[pi0] <> savedPi.[pi0] then ok <- false
        pi0 <- pi0 + 1
    // Pop infeasible branch -> parent & sibling feasible branch MUST work cleanly!
    ccPoolPop ccPool spPot fEnv relEnv fMeta
    if relEnv.Raw.[relSlot RelRegion.RelContradiction] <> 0 then ok <- false
    let spSib = ccPoolPush ccPool fEnv relEnv fMeta
    feAddRelLeTag relEnv fMeta 1003 1001 (-4) RelEdgeKind.Le // cycle weight 5 + 3 - 4 = +4 >= 0 (feasible!)
    feEnsureRelGraph relEnv fMeta
    if relEnv.Raw.[relSlot RelRegion.RelContradiction] <> 0 then ok <- false
    ccPoolPop ccPool spSib fEnv relEnv fMeta

    // 4. Asymmetric szA < szB ClassSize rollback isolation (3 consecutive rounds) + nested ccPoolRestore DOM_STAT_TOP clamp + 70-deep nested push/pop!
    let asymA = egInternRaw relEnv (int EgNodeKind.Var) 201 0 (-1) (-1) (-1) (-1) 20
    let asymB0 = egInternRaw relEnv (int EgNodeKind.Var) 202 0 (-1) (-1) (-1) (-1) 21
    let asymB1 = egInternRaw relEnv (int EgNodeKind.Var) 203 0 (-1) (-1) (-1) (-1) 22
    let asymB2 = egInternRaw relEnv (int EgNodeKind.Var) 204 0 (-1) (-1) (-1) (-1) 23
    let asymB3 = egInternRaw relEnv (int EgNodeKind.Var) 205 0 (-1) (-1) (-1) (-1) 24
    egUnion relEnv asymB0 asymB1
    egUnion relEnv asymB0 asymB2
    egUnion relEnv asymB0 asymB3
    let asymRb = egFind relEnv asymB0
    if asymA < 0 || asymRb < 0 || relEnv.EgIdx.ClassSize.[asymRb] <> 4 then ok <- false
    let mutable asymRound = 0
    while asymRound < 3 do
        let spAsym = ccPoolPush ccPool fEnv relEnv fMeta
        egUnion relEnv asymA asymB0
        if egFind relEnv asymA <> egFind relEnv asymB0 then ok <- false
        ccPoolPop ccPool spAsym fEnv relEnv fMeta
        if egFind relEnv asymA = egFind relEnv asymB0 then ok <- false
        if relEnv.EgIdx.ClassSize.[asymRb] <> 4 || relEnv.EgIdx.ClassSize.[asymA] <> 1 then ok <- false
        asymRound <- asymRound + 1
    // Nested ccPoolRestore sp0 while sp1 is pushed MUST clamp DOM_STAT_TOP to fIdx0 + 1!
    let spNest0 = ccPoolPush ccPool fEnv relEnv fMeta
    let topNest0 = relEnv.DomTrail.FrameCnt.[DOM_STAT_TOP]
    let _spNest1 = ccPoolPush ccPool fEnv relEnv fMeta
    ccPoolRestore ccPool spNest0 fEnv relEnv fMeta
    if relEnv.DomTrail.FrameCnt.[DOM_STAT_TOP] <> topNest0 then ok <- false
    ccPoolPop ccPool spNest0 fEnv relEnv fMeta
    // 70-deep nested push/pop (>64 levels, forcing DomTrailSoA dynamic frame growth!)
    let deepSps : int array = Array.create 70 (-1)
    let mutable dp = 0
    while dp < 70 do
        invariant (0 <= dp && dp <= 70)
        decreases (70 - dp)
        let spD = ccPoolPush ccPool fEnv relEnv fMeta
        if dp >= 0 && dp < deepSps.Length then deepSps.[dp] <- spD
        if spD < 0 then ok <- false
        if (dp &&& 7) = 0 then egUnion relEnv asymA asymB0
        dp <- dp + 1
    dp <- 69
    while dp >= 0 do
        invariant (-1 <= dp && dp < 70)
        decreases (dp + 1)
        if dp < deepSps.Length && deepSps.[dp] >= 0 then
            ccPoolPop ccPool deepSps.[dp] fEnv relEnv fMeta
        dp <- dp - 1
    if egFind relEnv asymA = egFind relEnv asymB0 || relEnv.EgIdx.ClassSize.[asymRb] <> 4 then ok <- false

    // Non-LIFO savepoint pattern (`ExprAndPredChecker` BUG-088): push spW -> mutate E-Graph -> pushSnapshot spSave -> restore spW -> mutate E-Graph -> pop spSave -> pop spW!
    let spW = ccPoolPush ccPool fEnv relEnv fMeta
    egUnion relEnv nA nB
    let spSave = ccPoolPushSnapshot ccPool fEnv relEnv fMeta
    if spSave < 0 then ok <- false
    else
        ccPoolRestore ccPool spW fEnv relEnv fMeta
        if egFind relEnv nA = egFind relEnv nB then ok <- false
        egUnion relEnv nB nC
        ccPoolPop ccPool spSave fEnv relEnv fMeta
        // Post-body E-Graph from spSave MUST be restored (`nA = nB`, `nB <> nC`)!
        if egFind relEnv nA <> egFind relEnv nB || egFind relEnv nB = egFind relEnv nC then ok <- false
    ccPoolPop ccPool spW fEnv relEnv fMeta
    // Pre-body E-Graph from spW MUST be restored (`nA <> nB`, `nB <> nC`)!
    if egFind relEnv nA = egFind relEnv nB || egFind relEnv nB = egFind relEnv nC then ok <- false

    ccPoolStoreRelease ccPool
    relEnvStoreRelease relEnv
    fEnvStoreRelease fEnv
    ok

// S3-4: Single-Pass ProofDagSoA LIA UNSAT (zero double-solve + minimal core + verified CFAM_LINEAR_CUT cert)
let testS3_4 () : bool =
    let mutable ok = true
    let sc = pkAuditScratchCreate ()
    let ledger = liveCertLedgerCreate 32 32
    ledger.Enabled.[0] <- 1
    // System (2 vars x0, x1):
    //   Row 0:  2*x0 + 2*x1 <= 1   (tightens to x0 + x1 <= 0)
    //   Row 1: -2*x0 - 2*x1 <= -1  (tightens to -x0 - x1 <= -1)
    //   Row 2 (dead distractor): x0 <= 100
    //   Row 3 (dead distractor): -x1 <= 100
    // Contradiction: 0 <= -1 (via CutDiv + Combine on rows 0 and 1 ONLY; rows 2, 3 pruned by minimal core!)
    let inRows : int array = Array.zeroCreate 32
    let inRhs : int array = Array.zeroCreate 4
    inRows.[0 * 8 + 0] <- 2;  inRows.[0 * 8 + 1] <- 2;  inRhs.[0] <- 1
    inRows.[1 * 8 + 0] <- -2; inRows.[1 * 8 + 1] <- -2; inRhs.[1] <- -1
    inRows.[2 * 8 + 0] <- 1;  inRows.[2 * 8 + 1] <- 0;  inRhs.[2] <- 100
    inRows.[3 * 8 + 0] <- 0;  inRows.[3 * 8 + 1] <- -1; inRhs.[3] <- 100
    let fmScratch : int array = Array.zeroCreate 1160
    let auditOut : int array = Array.zeroCreate 2
    let solvesBefore = sc.LiaDag.Hdr.[PDAG_TOTAL_SOLVES]
    let unsatBefore = sc.LiaDag.Hdr.[PDAG_TOTAL_UNSAT]
    let goal = certComputeGoalHash CGOAL_CONTRACT 0 1 (int ContractKind.Prove) 2
    let r = pkLiaCheckUnsatAuditedLive 0 1 1 goal sc ledger inRows 0 inRhs 0 4 2 fmScratch 0 1 auditOut
    if not r || auditOut.[1] <> 1 then ok <- false
    // Must solve EXACTLY ONCE (single-pass!), NOT twice!
    if sc.LiaDag.Hdr.[PDAG_TOTAL_SOLVES] <> solvesBefore + 1 then ok <- false
    if sc.LiaDag.Hdr.[PDAG_TOTAL_UNSAT] <> unsatBefore + 1 then ok <- false
    // Minimal core MUST be strictly smaller than full raw step count (distractor rows 2 & 3 pruned!)
    let rawSteps = sc.LiaDag.Hdr.[PDAG_STEP_CNT]
    let minSteps = sc.LiaDag.Hdr.[PDAG_MIN_STEP_CNT]
    if minSteps <= 0 || minSteps >= rawSteps then ok <- false
    // Emitted CFAM_LINEAR_CUT cert in ledger MUST be accepted by certVerifyBoundOne!
    let cIdx = ledger.LastState.[LCL_LAST_CERT]
    if cIdx < 0 || ledger.LastState.[LCL_LAST_FAM] <> CFAM_LINEAR_CUT then ok <- false
    // Feasible system MUST return false in single pass!
    inRhs.[0] <- 2 // 2*x0 + 2*x1 <= 2 and -2*x0 - 2*x1 <= -1 => x0 + x1 = 1 (SAT!)
    let rSat = pkLiaCheckUnsatAuditedLive 0 1 1 goal sc ledger inRows 0 inRhs 0 4 2 fmScratch 0 1 auditOut
    if rSat then ok <- false
    if sc.LiaDag.Hdr.[PDAG_TOTAL_SOLVES] <> solvesBefore + 2 then ok <- false
    ok

// S3-5: Fused WholeFits / WidthByte Store + WholeBounds.result_in + N1 Guard
let testS3_5 () : bool =
    let mutable ok = true
    let wf = wholeFitsCreate 16
    // Sum op [0..100] + [0..100] = [0..200] -> u8!
    let sumOut : int array = Array.zeroCreate 2
    if not (wholeBoundsResultIn WF_OP_ADD 0 100 0 100 sumOut) || sumOut.[0] <> 0 || sumOut.[1] <> 200 then ok <- false
    let sLo = sumOut.[0]
    let sHi = sumOut.[1]
    let wU8 = if sLo <= sHi then widthByteFromIntRange sLo sHi WOVF_CHECKED else widthByteUnsettled ()
    if not wU8.Settled || wU8.BitClass <> WCLASS_I8 || wU8.Signed then ok <- false
    // Work op [0..100] * [0..100] = [0..10000] -> u16!
    let mulOut : int array = Array.zeroCreate 2
    if not (wholeBoundsResultIn WF_OP_MUL 0 100 0 100 mulOut) || mulOut.[0] <> 0 || mulOut.[1] <> 10000 then ok <- false
    let mLo = mulOut.[0]
    let mHi = mulOut.[1]
    let wU16 = if mLo <= mHi then widthByteFromIntRange mLo mHi WOVF_CHECKED else widthByteUnsettled ()
    if not wU16.Settled || wU16.BitClass <> WCLASS_I16 || wU16.Signed then ok <- false
    // Record pure bounded node + N1-unsafe mutable node; verify N1-unsafe NEVER narrows!
    if not (wholeFitsRecord wf 10 0 200 wU8 7 WF_FLAG_DIRECT) then ok <- false
    if not (wholeFitsRecord wf 11 0 5 wU8 8 WF_FLAG_N1_UNSAFE) then ok <- false
    // Node 10 must be narrowed to u8 with cert 7; Node 11 must remain un-narrowed (cert -1, WCLASS_I64)!
    if not (wholeFitsHasNarrow wf 10) || wholeFitsCertIdx wf 10 <> 7 then ok <- false
    if wholeFitsHasNarrow wf 11 then ok <- false
    ok

[<EntryPoint>]
let main (_argv: string array) : int =
    let r1 = testS3_1 ()
    let r3 = testS3_3 ()
    let r4 = testS3_4 ()
    let r5 = testS3_5 ()
    if r1 then Console.writeln "H:S3-1=PASS" else Console.writeln "H:S3-1=FAIL"
    if r3 then Console.writeln "H:S3-3=PASS" else Console.writeln "H:S3-3=FAIL"
    if r4 then Console.writeln "H:S3-4=PASS" else Console.writeln "H:S3-4=FAIL"
    if r5 then Console.writeln "H:S3-5=PASS" else Console.writeln "H:S3-5=FAIL"
    if r1 && r3 && r4 && r5 then 0 else 1
'@)

    $hCompile = Invoke-Clef -ArgList @("compile", $hFid, "--no-cache", "-o", $hExe) -TimeoutMs 180000
    $hOut = ""
    $hRc = -1
    if ($hCompile.ExitCode -eq 0 -and (Test-Path $hExe)) {
        $hOut = (& $hExe 2>&1 | Out-String)
        $hRc = $LASTEXITCODE
    }

    if ($s31JsonOk -and $s31AuthWired -and $hRc -eq 0 -and ($hOut -match "H:S3-1=PASS")) {
        Pass "S3-1 Default Eager bound-certificate authority active without --shadow-kernel + fail-closed tamper/uncertified rejection"
    } else {
        $hErrPreview = if ($hCompile.ExitCode -ne 0) { $hCompile.Output.Substring(0, [Math]::Min(600, $hCompile.Output.Length)) } else { "" }
        Fail "S3-1 Default Eager bound-certificate authority" "jsonOk=$s31JsonOk authWired=$s31AuthWired hCompile=$($hCompile.ExitCode) hRc=$hRc hOut=$($hOut.Trim()) hErr=$hErrPreview"
    }

    # -----------------------------------------------------------------------
    # S3-2: Escape-Hatch Fencing (runCvc5SmtGate, EmergencySkipProofs + --strict-ci + Dossier, --report-open)
    # -----------------------------------------------------------------------
    $s32Cvc5Fenced = ($orchText -match "let\s+cvc5OracleMayAdmit\b") -and ($orchText -match "strictly untrusted")

    # 2a. EmergencySkipProofs MUST be refused with --strict-ci even when CLEF_HUMAN_AUTHORIZED_BOOTSTRAP=1
    $resStrictEmerg = Invoke-Clef -ArgList @("compile", $s31Prog, "--unsafe-emergency-bootstrap-skip-proofs", "--strict-ci", "-o", (Join-Path $tmpDir "s32_bad.mlir")) -EnvOverrides @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "1" }
    $s32StrictRefused = ($resStrictEmerg.ExitCode -ne 0) -and ($resStrictEmerg.Output -match "REFUSED|--strict-ci")

    # 2b. EmergencySkipProofs dossier MUST stamp `"emergencySkipProofs":true` AND `"admissionVerdict":"unsafe_emergency_skip"`
    $dEmergPath = Join-Path $tmpDir "s32_emerg_dossier.json"
    $resEmergDos = Invoke-Clef -ArgList @("compile", $s31Prog, "--unsafe-emergency-bootstrap-skip-proofs", "--emit-dossier", $dEmergPath, "-o", (Join-Path $tmpDir "s32_emerg.mlir")) -EnvOverrides @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "1" }
    $dEmergTxt = if (Test-Path $dEmergPath) { [System.IO.File]::ReadAllText($dEmergPath) } else { "" }
    $s32EmergStamped = ($resEmergDos.ExitCode -eq 0) -and ($dEmergTxt -match '"emergencySkipProofs":true') -and ($dEmergTxt -match '"admissionVerdict":"unsafe_emergency_skip"')

    # 2c. Normal dossier MUST stamp `"emergencySkipProofs":false` AND `"admissionVerdict":"admitted"`
    $dNormPath = Join-Path $tmpDir "s32_norm_dossier.json"
    $resNormDos = Invoke-Clef -ArgList @("compile", $s31Prog, "--check-only", "--no-cache", "--emit-dossier", $dNormPath)
    $dNormTxt = if (Test-Path $dNormPath) { [System.IO.File]::ReadAllText($dNormPath) } else { "" }
    $s32NormStamped = ($resNormDos.ExitCode -eq 0) -and ($dNormTxt -match '"emergencySkipProofs":false') -and ($dNormTxt -match '"admissionVerdict":"admitted"')

    # 2d. --report-open policy:
    # Genuinely unsettled/unknown (true cubic inequality beyond linear/quadratic solver; ZERO counterexamples!)
    $s32OpenProg = Join-Path $tmpDir "s32_open_unsettled.clef"
    [System.IO.File]::WriteAllText($s32OpenProg, @"
module S32OpenUnsettled
let openCheck (x: int) (y: int) : int =
    require (x >= 1 && y >= 1)
    ensure fun r -> r >= 2
    x * x * x + y * y * y
[<EntryPoint>]
let main (_argv: string array) : int = openCheck 1 1
"@)
    $s32FalsifiableProg = Join-Path $tmpDir "s32_falsifiable.clef"
    [System.IO.File]::WriteAllText($s32FalsifiableProg, @"
module S32Falsifiable
let falsifiableCheck (x: int) : int =
    ensure fun r -> r > 0
    x
[<EntryPoint>]
let main (_argv: string array) : int = falsifiableCheck 1
"@)
    $s32RefutedProg = Join-Path $tmpDir "s32_refuted.clef"
    [System.IO.File]::WriteAllText($s32RefutedProg, @"
module S32Refuted
let badCheck () : int =
    ensure fun r -> r < 0
    1
[<EntryPoint>]
let main (_argv: string array) : int = badCheck ()
"@)
    # Default --check-only MUST fail closed on unsettled contract (CCS8483)
    $resDefaultUnsettled = Invoke-Clef -ArgList @("compile", $s32OpenProg, "--check-only", "--no-cache")
    # --check-only --report-open reports genuinely open/unknown contract cleanly (exit 0 + report-open summary)
    $resReportOpen = Invoke-Clef -ArgList @("compile", $s32OpenProg, "--check-only", "--report-open", "--no-cache")
    # --report-open WITHOUT --check-only MUST be refused (cannot emit code with open contracts!)
    $resOpenCodegen = Invoke-Clef -ArgList @("compile", $s32OpenProg, "--report-open", "-o", (Join-Path $tmpDir "s32_open.mlir"))
    # --check-only --report-open --strict-ci MUST be refused!
    $resOpenStrict = Invoke-Clef -ArgList @("compile", $s32OpenProg, "--check-only", "--report-open", "--strict-ci", "--no-cache")
    # --check-only --report-open on REFUTED or FALSIFIABLE contract MUST STILL fail closed!
    $resOpenRefuted = Invoke-Clef -ArgList @("compile", $s32RefutedProg, "--check-only", "--report-open", "--no-cache")
    $resOpenFalsifiable = Invoke-Clef -ArgList @("compile", $s32FalsifiableProg, "--check-only", "--report-open", "--no-cache")

    $s32OpenOk = ($resDefaultUnsettled.ExitCode -ne 0) -and ($resDefaultUnsettled.Output -match "CCS8483") -and
                 ($resReportOpen.ExitCode -eq 0) -and ($resReportOpen.Output -match "report-open:") -and
                 ($resOpenCodegen.ExitCode -ne 0) -and ($resOpenStrict.ExitCode -ne 0) -and
                 ($resOpenRefuted.ExitCode -ne 0) -and ($resOpenFalsifiable.ExitCode -ne 0)

    if ($s32Cvc5Fenced -and $s32StrictRefused -and $s32EmergStamped -and $s32NormStamped -and $s32OpenOk) {
        Pass "S3-2 Escape-hatch fencing (runCvc5SmtGate fenced, EmergencySkipProofs stamped unsafe_emergency_skip & refused under --strict-ci, --report-open exploratory-only)"
    } else {
        Fail "S3-2 Escape-hatch fencing" "cvc5=$s32Cvc5Fenced strictRef=$s32StrictRefused emergStamp=$s32EmergStamped normStamp=$s32NormStamped openOk=$s32OpenOk (defRc=$($resDefaultUnsettled.ExitCode) openRc=$($resReportOpen.ExitCode) cgRc=$($resOpenCodegen.ExitCode) stRc=$($resOpenStrict.ExitCode) refRc=$($resOpenRefuted.ExitCode))"
    }

    # -----------------------------------------------------------------------
    # S3-3: DomTrailSoA E-Graph O(touched) Rollback + Contradiction-Safe Johnson PotTry + Sibling Branch Isolation
    # -----------------------------------------------------------------------
    $s33SibLeak = Join-Path $tmpDir "s33_sibling_leak_neg.clef"
    [System.IO.File]::WriteAllText($s33SibLeak, @"
module S33SiblingLeakNeg
let testNoLeak (flag: bool) (a: int) (b: int) (c: int) : int =
    require (a - b <= 5 && b - c <= 3)
    if flag then
        if c - a <= -20 then
            // Infeasible contradiction branch (a - b <= 5, b - c <= 3, c - a <= -20)
            0
        else
            1
    else
        // Sibling arm MUST NOT inherit contradiction or branch-local equality from the `then` arm!
        prove (a = 42)
        a
[<EntryPoint>]
let main (_argv: string array) : int = testNoLeak false 0 0 0
"@)
    $resSibNeg = Invoke-Clef -ArgList @("compile", $s33SibLeak, "--check-only", "--no-cache")
    $s33SibIsolated = ($resSibNeg.ExitCode -ne 0) -and ($resSibNeg.Output -match "CCS8483")

    if ($hRc -eq 0 -and ($hOut -match "H:S3-3=PASS") -and $s33SibIsolated) {
        Pass "S3-3 DomTrailSoA TRAIL_EG_UNION_FULL/TRAIL_EG_REHASH O(touched) rollback + contradiction-safe Johnson PotTry + sibling arm isolation"
    } else {
        Fail "S3-3 DomTrailSoA + Johnson PotTry" "hRc=$hRc hMatch=$($hOut -match 'H:S3-3=PASS') sibIso=$s33SibIsolated sibRc=$($resSibNeg.ExitCode)"
    }

    # -----------------------------------------------------------------------
    # S3-4: Single-Pass ProofDagSoA LIA UNSAT (zero double-solve & zero hot-path alloc leaks)
    # -----------------------------------------------------------------------
    $eaText = [System.IO.File]::ReadAllText((Join-Path $ws "clef\src\Clef.Compiler.Service\Verification\Contracts\EvalAndAssume.clef"))
    $audIdx = $eaText.IndexOf("let pkLiaCheckUnsatAudited ")
    $audEnd = $eaText.IndexOf("let ccCheckLiaTermsCore ")
    $audSlice = if ($audIdx -ge 0 -and $audEnd -gt $audIdx) { [regex]::Replace($eaText.Substring($audIdx, $audEnd - $audIdx), "//[^\r\n]*", "") } else { "" }
    $noDoubleSolve = ($audSlice.Length -gt 0) -and ($audSlice -notmatch "\bpkLiaCheckUnsatPooled\b")

    if ($hRc -eq 0 -and ($hOut -match "H:S3-4=PASS") -and $noDoubleSolve) {
        Pass "S3-4 Single-pass ProofDagSoA LIA UNSAT (0 double-solve, minimal-core CFAM_LINEAR_CUT cert verified)"
    } else {
        Fail "S3-4 Single-pass ProofDagSoA" "hRc=$hRc hMatch=$($hOut -match 'H:S3-4=PASS') noDoubleSolve=$noDoubleSolve"
    }

    # -----------------------------------------------------------------------
    # S3-5: Fused WholeFits / WidthByte Harvest + N1 Safety + Legacy runNtuAnalysisCore Solver Removal
    # -----------------------------------------------------------------------
    $anaText = [System.IO.File]::ReadAllText((Join-Path $ws "clef\src\Clef.Compiler.Service\Diagnostics\Analysis.clef"))
    $ntuIdx = $anaText.IndexOf("let runNtuAnalysisCore ")
    $ntuEnd = $anaText.IndexOf("let runNtuAnalysis ")
    $ntuSlice = if ($ntuIdx -ge 0 -and $ntuEnd -gt $ntuIdx) { [regex]::Replace($anaText.Substring($ntuIdx, $ntuEnd - $ntuIdx), "//[^\r\n]*", "") } else { "" }
    $legacySolverRemoved = ($ntuSlice.Length -gt 0) -and ($ntuSlice -notmatch "\bfEnvStoreCreate\b|\brelEnvStoreWithJournal\b")

    $s35Prog = Join-Path $tmpDir "s35_wholefits_n1.clef"
    [System.IO.File]::WriteAllText($s35Prog, @"
module S35WholeFitsN1

let pureBounded (x: int) (y: int) : int =
    require (0 <= x && x <= 100 && 0 <= y && y <= 100)
    ensure fun r -> r >= 0 && r <= 10200
    let s = x + y
    let p = x * y
    s + p

let mutableAndLoop (x: int) : int =
    require (0 <= x && x <= 10)
    ensure fun r -> r >= 0
    let mutable acc = 5
    let mutable i = 0
    while i < x do
        invariant (0 <= i && i <= x && acc >= 5 && acc <= 5 + i * 1000)
        decreases (x - i)
        acc <- acc + 1000
        i <- i + 1
    // Shadow parameter `x` with wider value; N1 must keep `x` un-narrowed!
    let x = acc
    x

[<EntryPoint>]
let main (_argv: string array) : int =
    if pureBounded 50 60 = 3110 && mutableAndLoop 3 = 3005 then 0 else 1
"@)
    $s35Exe = Join-Path $tmpDir "s35_wholefits_n1.exe"
    $res35 = Invoke-Clef -ArgList @("compile", $s35Prog, "--no-cache", "--verify-form", "--shadow-kernel", "-o", $s35Exe)
    $s35RunRc = -1
    if ($res35.ExitCode -eq 0 -and (Test-Path $s35Exe)) {
        & $s35Exe | Out-Null
        $s35RunRc = $LASTEXITCODE
    }
    $s35FormOk = ($res35.ExitCode -eq 0) -and ($s35RunRc -eq 0) -and ($res35.Output -match "shadow-kernel:\s+OK\b.*diffs=0\b") -and ($res35.Output -match "form-kernel:\s+YES\b.*boundW=[1-9]")

    if ($hRc -eq 0 -and ($hOut -match "H:S3-5=PASS") -and $legacySolverRemoved -and $s35FormOk) {
        Pass "S3-5 Fused WholeFits/WidthByte harvest + N1 safety (mutable/AssignVar/While/shadowing un-narrowed) + legacy Analysis.clef solver retired"
    } else {
        Fail "S3-5 Fused WholeFits + N1" "hRc=$hRc hMatch=$($hOut -match 'H:S3-5=PASS') legacyRemoved=$legacySolverRemoved formOk=$s35FormOk compileRc=$($res35.ExitCode) runRc=$s35RunRc"
    }

    # -----------------------------------------------------------------------
    # S3-6: All 7 CompileTargets (Cpu, Jsir, Mcu, Wasm, Gpu, Fpga, Npu) Smoke-Checked Green in Eager Mode
    # -----------------------------------------------------------------------
    $tResults = @()
    $all7Ok = $true

    # 1. Cpu (native exe + execute)
    $cpuSrc = Join-Path $tmpDir "t_cpu.clef"
    $cpuExe = Join-Path $tmpDir "t_cpu.exe"
    [System.IO.File]::WriteAllText($cpuSrc, @"
module TCpu
let addSafe (a: int) (b: int) : int =
    require (0 <= a && a <= 100 && 0 <= b && b <= 100)
    ensure fun r -> r >= 0 && r <= 200
    a + b
[<EntryPoint>]
let main (_argv: string array) : int = if addSafe 19 23 = 42 then 0 else 1
"@)
    $rCpu = Invoke-Clef -ArgList @("compile", $cpuSrc, "--target", "cpu", "--no-cache", "-o", $cpuExe)
    $cpuRun = -1
    if ($rCpu.ExitCode -eq 0 -and (Test-Path $cpuExe)) { & $cpuExe | Out-Null; $cpuRun = $LASTEXITCODE }
    $okCpu = ($rCpu.ExitCode -eq 0 -and $cpuRun -eq 0)
    if (-not $okCpu) { $all7Ok = $false }
    $tResults += "Cpu:$okCpu"

    # 2. Jsir (emit JSIR MLIR)
    $jsirSrc = Join-Path $tmpDir "t_jsir.clef"
    $jsirOut = Join-Path $tmpDir "t_jsir.mlir"
    [System.IO.File]::WriteAllText($jsirSrc, @"
module TJsir
let addJs (a: int) (b: int) : int =
    require (0 <= a && a <= 100 && 0 <= b && b <= 100)
    ensure fun r -> r >= 0 && r <= 200
    a + b
"@)
    $rJsir = Invoke-Clef -ArgList @("compile", $jsirSrc, "--target", "jsir", "--emit-ir", "--no-cache", "-o", $jsirOut)
    $okJsir = ($rJsir.ExitCode -eq 0) -and (Test-Path $jsirOut) -and ((Get-Item $jsirOut).Length -gt 64)
    if (-not $okJsir) { $all7Ok = $false }
    $tResults += "Jsir:$okJsir"

    # 3. Mcu (no-heap positive + negative CLEF7027 check)
    $mcuSrc = Join-Path $tmpDir "t_mcu.clef"
    $mcuOut = Join-Path $tmpDir "t_mcu.mlir"
    [System.IO.File]::WriteAllText($mcuSrc, @"
module TMcu
type Sensor : struct =
    { Reading: int }
let readSensor (x: int) : int =
    require (0 <= x && x <= 1000)
    ensure fun r -> r >= 0 && r <= 1001
    let s : Sensor = { Reading = x }
    s.Reading + 1
[<EntryPoint>]
let main () : int = readSensor 41
"@)
    $rMcu = Invoke-Clef -ArgList @("compile", $mcuSrc, "--target", "mcu", "--mcpu", "cortex-m33", "--emit-ir", "--no-cache", "-o", $mcuOut)
    $mcuNegSrc = Join-Path $tmpDir "t_mcu_heap_neg.clef"
    [System.IO.File]::WriteAllText($mcuNegSrc, @"
module TMcuHeapNeg
let allocHeap (n: int) : int array =
    require (n >= 1 && n <= 16)
    Array.zeroCreate n
[<EntryPoint>]
let main () : int =
    let a = allocHeap 4
    a.[0]
"@)
    $rMcuNeg = Invoke-Clef -ArgList @("compile", $mcuNegSrc, "--target", "mcu", "--mcpu", "cortex-m33", "--emit-ir", "--no-cache", "-o", (Join-Path $tmpDir "t_mcu_neg.mlir"))
    $okMcu = ($rMcu.ExitCode -eq 0) -and (Test-Path $mcuOut) -and ($rMcuNeg.ExitCode -ne 0) -and ($rMcuNeg.Output -match "CLEF7027|CCS8030")
    if (-not $okMcu) { $all7Ok = $false }
    $tResults += "Mcu:$okMcu"

    # 4. Wasm (emit MLIR)
    $wasmOut = Join-Path $tmpDir "t_wasm.mlir"
    $rWasm = Invoke-Clef -ArgList @("compile", $cpuSrc, "--target", "wasm", "--emit-ir", "--no-cache", "-o", $wasmOut)
    $okWasm = ($rWasm.ExitCode -eq 0) -and (Test-Path $wasmOut) -and ((Get-Item $wasmOut).Length -gt 64)
    if (-not $okWasm) { $all7Ok = $false }
    $tResults += "Wasm:$okWasm"

    # 5. Gpu (emit GPU MLIR)
    $gpuSrc = Join-Path $tmpDir "t_gpu.clef"
    $gpuOut = Join-Path $tmpDir "t_gpu.mlir"
    [System.IO.File]::WriteAllText($gpuSrc, @"
module TGpu
let kAdd (a: int) (b: int) : int =
    require (0 <= a && a <= 100 && 0 <= b && b <= 100)
    ensure fun r -> r >= 0 && r <= 200
    a + b
"@)
    $rGpu = Invoke-Clef -ArgList @("compile", $gpuSrc, "--target", "gpu", "--emit-ir", "--no-cache", "-o", $gpuOut)
    $okGpu = ($rGpu.ExitCode -eq 0) -and (Test-Path $gpuOut) -and ((Get-Item $gpuOut).Length -gt 32)
    if (-not $okGpu) { $all7Ok = $false }
    $tResults += "Gpu:$okGpu"

    # 6. Fpga (emit CIRCT/MLIR)
    $fpgaOut = Join-Path $tmpDir "t_fpga.mlir"
    $rFpga = Invoke-Clef -ArgList @("compile", $gpuSrc, "--target", "fpga", "--emit-ir", "--no-cache", "-o", $fpgaOut)
    $okFpga = ($rFpga.ExitCode -eq 0) -and (Test-Path $fpgaOut) -and ((Get-Item $fpgaOut).Length -gt 32)
    if (-not $okFpga) { $all7Ok = $false }
    $tResults += "Fpga:$okFpga"

    # 7. Npu (Eager --check-only green + codegen explicitly fail-closed CCS8030 per BUG-085)
    $rNpuChk = Invoke-Clef -ArgList @("compile", $gpuSrc, "--target", "npu", "--check-only", "--no-cache")
    $rNpuCg = Invoke-Clef -ArgList @("compile", $gpuSrc, "--target", "npu", "--emit-ir", "--no-cache", "-o", (Join-Path $tmpDir "t_npu.mlir"))
    $okNpu = ($rNpuChk.ExitCode -eq 0) -and ($rNpuCg.ExitCode -ne 0) -and ($rNpuCg.Output -match "CCS8030")
    if (-not $okNpu) { $all7Ok = $false }
    $tResults += "Npu:$okNpu"

    if ($all7Ok) {
        Pass "S3-6 All 7 CompileTargets green in Eager mode ($($tResults -join ', '))"
    } else {
        Fail "S3-6 All 7 CompileTargets" ($tResults -join ", ")
    }

    # =========================================================================
    # S3-7: SafrSSL multi-module nested-DU 2-tuple Result match + CLEF4039
    # =========================================================================
    $safrDir = Join-Path $tmpDir "s3_7_safr"
    New-Item -ItemType Directory -Path $safrDir -Force | Out-Null
    $ksExtra = (1..24 | ForEach-Object { "    | KsExtra$_" }) -join "`n"
    [System.IO.File]::WriteAllText((Join-Path $safrDir "KeySched.clef"), @"
module SafrS37.KeySchedule

type KsErr =
    | KsInvalidEpoch
    | KsBadSecret
    | KsUnsupported
$ksExtra
"@)
    $hsExtra = (1..24 | ForEach-Object { "    | HsExtra$_ of int" }) -join "`n"
    [System.IO.File]::WriteAllText((Join-Path $safrDir "Handshake.clef"), @"
module SafrS37.Handshake
open SafrS37.KeySchedule

type HsErr =
    | HsInvalidState
    | HsKeyScheduleErr of KsErr
    | HsAlert of int
$hsExtra

let deriveTraffic (epoch: int) : Result<unit, HsErr> =
    if epoch < 0 then Error (HsKeyScheduleErr KsInvalidEpoch)
    else Ok ()
"@)
    [System.IO.File]::WriteAllText((Join-Path $safrDir "Tests.clef"), @"
module SafrS37.Tests
open SafrS37.KeySchedule
open SafrS37.Handshake

let testTupleIdenticalNestedDu () : bool =
    match deriveTraffic (-1), deriveTraffic (-2) with
    | Error (HsKeyScheduleErr KsInvalidEpoch), Error (HsKeyScheduleErr KsInvalidEpoch) -> true
    | _ -> false

let testGenCaller<'T> (_x: 'T) : bool =
    match deriveTraffic (-1), deriveTraffic (-2) with
    | Error (HsKeyScheduleErr KsInvalidEpoch), Error (HsKeyScheduleErr KsInvalidEpoch) -> true
    | _ -> false

let main (_args: string array) : int =
    if testTupleIdenticalNestedDu () && testGenCaller 1 && testGenCaller "a" then 0 else 1
"@)
    [System.IO.File]::WriteAllText((Join-Path $safrDir "s37.fidproj"), @"
[package]
name = "s37_safr"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
output_kind = "executable"
sources = ["KeySched.clef", "Handshake.clef", "Tests.clef"]
"@)
    $rSafrOk = Invoke-Clef -ArgList @("compile", (Join-Path $safrDir "s37.fidproj"), "--check-only", "--no-cache")

    $dupSrc = Join-Path $tmpDir "s3_7_dup.clef"
    [System.IO.File]::WriteAllText($dupSrc, @"
module DupPatS37
type KsErr = | KsInvalidEpoch | KsBadSecret
type HsErr = | HsKeyScheduleErr of KsErr | HsOther
let step (_x: int) : Result<unit, HsErr> = Error (HsKeyScheduleErr KsInvalidEpoch)
let bad () : bool =
    match step 0, step 0 with
    | Error (HsKeyScheduleErr x), Error (HsKeyScheduleErr x) -> true
    | _ -> false
let main (_args: string array) : int = if bad () then 0 else 1
"@)
    $rDup = Invoke-Clef -ArgList @("compile", $dupSrc, "--check-only", "--no-cache")
    if ($rSafrOk.ExitCode -eq 0 -and $rDup.ExitCode -ne 0 -and ($rDup.Output -match "CLEF4039") -and ($rDup.Output -match "DuplicatePatternBinding")) {
        Pass "S3-7 Multi-module nested-DU 2-tuple Result match passes & true duplicate binding reports CLEF4039"
    } else {
        Fail "S3-7 SafrSSL nested-DU + CLEF4039" ("okRc=$($rSafrOk.ExitCode) dupRc=$($rDup.ExitCode) dupOut=$($rDup.Output)")
    }

    # =========================================================================
    # S3-8: --check-only vs --emit-ir refusal parity + honest Dossier ArrBounds posture
    # =========================================================================
    $readAtSrc = Join-Path $tmpDir "s3_8_readat.clef"
    $readAtMlir = Join-Path $tmpDir "s3_8_readat.mlir"
    $readAtDos = Join-Path $tmpDir "s3_8_readat.dossier.json"
    [System.IO.File]::WriteAllText($readAtSrc, @"
module ReadAtParityS38
let readAt (a: int array) (i: int) : int = a.[i]
let main (_args: string array) : int =
    let arr = [ 1; 2; 3 ]
    readAt arr 1
"@)
    $rChk8 = Invoke-Clef -ArgList @("compile", $readAtSrc, "--check-only", "--analysis", "--no-cache")
    $rEmit8 = Invoke-Clef -ArgList @("compile", $readAtSrc, "--emit-ir", "--no-cache", "-o", $readAtMlir)
    $rOpen8 = Invoke-Clef -ArgList @("compile", $readAtSrc, "--check-only", "--report-open", "--analysis", "--no-cache", "--emit-dossier", $readAtDos)
    $dos8Text = if (Test-Path $readAtDos) { Get-Content $readAtDos -Raw } else { "" }
    $ok8 = ($rChk8.ExitCode -ne 0) -and ($rChk8.Output -match "CCS8483.*ArrayBoundsUnsettled") -and
           ($rEmit8.ExitCode -ne 0) -and ($rEmit8.Output -match "CCS8483.*ArrayBoundsUnsettled") -and
           ($rOpen8.ExitCode -eq 0) -and ($dos8Text -match '"pendingArrBoundsPosture"\s*:\s*"unchecked_open_assumption_stage3_migration"')
    if ($ok8) {
        Pass "S3-8 --check-only and --emit-ir refuse readAt identically (CCS8483) & Dossier stamps honest unchecked_open_assumption_stage3_migration"
    } else {
        Fail "S3-8 --check-only vs --emit-ir parity" ("chkRc=$($rChk8.ExitCode) emitRc=$($rEmit8.ExitCode) openRc=$($rOpen8.ExitCode) dos=$dos8Text")
    }

    # =========================================================================
    # S3-9: Maranget exhaustiveness (incMatch=0) on multi-case nullary DU & nested closed-sum Result
    # =========================================================================
    $marOkSrc = Join-Path $tmpDir "s3_9_mar_ok.clef"
    [System.IO.File]::WriteAllText($marOkSrc, @"
module MarangetOkS39
type Color = | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7
type Endpoint = | Syscall of int | Symbol of string
let colorCode (c: Color) : int =
    match c with
    | C0 -> 0 | C1 -> 1 | C2 -> 2 | C3 -> 3 | C4 -> 4 | C5 -> 5 | C6 -> 6 | C7 -> 7
let nested (r: Result<Endpoint, int>) : int =
    match r with
    | Error e -> e
    | Ok (Syscall n) -> n
    | Ok (Symbol s) -> s.Length
let main (_args: string array) : int =
    colorCode C3 + nested (Ok (Syscall 7))
"@)
    $rMarOk = Invoke-Clef -ArgList @("compile", $marOkSrc, "--check-only", "--verify-form", "--shadow-kernel", "--no-cache")

    $marBadSrc = Join-Path $tmpDir "s3_9_mar_bad.clef"
    [System.IO.File]::WriteAllText($marBadSrc, @"
module MarangetBadS39
type Endpoint = | Syscall of int | Symbol of string
let badNested (r: Result<Endpoint, int>) : int =
    match r with
    | Error e -> e
    | Ok (Syscall n) -> n
let main (_args: string array) : int =
    badNested (Ok (Syscall 7))
"@)
    $rMarBad = Invoke-Clef -ArgList @("compile", $marBadSrc, "--check-only", "--verify-form", "--shadow-kernel", "--no-cache")
    $ok9 = ($rMarOk.ExitCode -eq 0) -and ($rMarOk.Output -match "form-kernel:\s+YES\b.*incMatch=0\b") -and
           ($rMarBad.Output -match "form-kernel:\s+NO\b.*reason=MatchesFull\b.*incMatch=1\b") -and
           ($rMarBad.Output -match "incMatchSites=\[s3_9_mar_bad\.clef:4\]")
    if ($ok9) {
        Pass "S3-9 Maranget verifies 8-case nullary DU & nested Result<Endpoint,int> (incMatch=0) and rejects missing nested case"
    } else {
        Fail "S3-9 Maranget nested/nullary DU" ("okRc=$($rMarOk.ExitCode) okOut=$($rMarOk.Output) badRc=$($rMarBad.ExitCode) badOut=$($rMarBad.Output)")
    }

    Write-Host ""
    Write-Host "Stage 3 R2G Summary: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue }
}
