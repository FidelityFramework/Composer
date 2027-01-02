param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_gate5_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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

function Invoke-Clef([string[]]$ArgList, [int]$TimeoutMs = 180000) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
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
    Write-Host "=== Gate 5 (Parent-Checked Sharding, 256-Bit Wire Codec, Spine 0239 JSON, Total DiagKind, Unbounded Cache) R2G Battery ==="
    Write-Host "Compiler: $ClefExe"

    $phgProj = (Join-Path $ws "PHG\src\PHG\PHG.fidproj").Replace('\', '/')
    $ccsProj = (Join-Path $ws "clef\src\Clef.Compiler.Service\Clef.Compiler.Service.fidproj").Replace('\', '/')
    $arenaProj = (Join-Path $ws "clef\src\Clef.Arena\Clef.Arena.fidproj").Replace('\', '/')

    # -----------------------------------------------------------------------
    # Native Harness covering G5-1 (Wire Codec + 18 families + 5 CREAL_FMT +
    # Exact Decimal Form + SameObligation/LinearRules.norm + 1-bit tamper),
    # G5-5 (Total 222+ DiagKind exhaustive mapping), & G5-6 (>8,192 unbounded
    # cache round-trip + valid-outer-checksum inner-cert tamper rejection)
    # -----------------------------------------------------------------------
    $hDir = Join-Path $tmpDir "g5_harness"
    New-Item -ItemType Directory -Path $hDir -Force | Out-Null
    $hFid = Join-Path $hDir "G5Harness.fidproj"
    $hSrc = Join-Path $hDir "G5Harness.clef"
    $hExe = Join-Path $hDir "G5Harness.exe"

    [System.IO.File]::WriteAllText($hFid, @"
[package]
name = "G5Harness"
version = "0.7.0"

[compilation]
target = "executable"

[platform]
word_size = 64

[dependencies]
PHG = { path = "$phgProj" }
Clef.Arena = { path = "$arenaProj" }
Clef.Compiler.Service = { path = "$ccsProj" }

[build]
output_kind = "executable"
sources = [
    "G5Harness.clef"
]
"@)

    [System.IO.File]::WriteAllText($hSrc, @'
module G5Harness

open PHG.PhgTypes
open PHG.PhgCompilerSlots
open PHG.PhgSoaLayout
open PHG.PhgScopeDelta
open PHG.PhgForm
open PHG.PhgCertEmitted
open Clef.Compiler.Service.Verification.ProofKernel.ProofWitnessChecker
open Clef.Compiler.Service.Verification.ProofKernel.StarHubSaturation
open Clef.Compiler.Service.Verification.Contracts.EnvAndState
open Clef.Compiler.Service.Verification.Contracts.IncrementalCache
open Clef.Compiler.Service.Diagnostics.Diagnostics

let strHasPrefix (s: string) (pfx: string) : bool =
    if pfx.Length <= 0 || s.Length < pfx.Length then false
    else
        let sb = String.toBytes s
        let pb = String.toBytes pfx
        let mutable ok = true
        let mutable i = 0
        while i < pb.Length && ok do
            invariant (0 <= i && i <= pb.Length)
            decreases (pb.Length - i)
            if sb.[i] <> pb.[i] then ok <- false
            i <- i + 1
        ok

let safeCommit (cb: CertBufSoA) (fam: int) (fl: int) (needId: int) (site: int) (owner: int) (gt: int) (ph: int) (gh: int) (pOff: int) (pLen: int) (i32Off: int) (i32Len: int) (i64Off: int) (i64Len: int) (bOff: int) (bLen: int) : int =
    if fam >= 1 && fam <= CFAM_MAX && fl >= 0 && fl <= 65535 && gt >= 0 && gt <= 255 &&
       pOff >= 0 && pLen >= 0 && i32Off >= 0 && i32Len >= 0 && i64Off >= 0 && i64Len >= 0 && bOff >= 0 && bLen >= 0 then
        certCommitBound cb fam fl needId site owner gt ph gh pOff pLen i32Off i32Len i64Off i64Len bOff bLen
    else -1

let runG5_1 () : bool =
    let mutable ok = true
    // 1a. Exact decimal Form constants (inline + big decimal >18 digits in RealDecDigits)
    let f = formSoaCreate 32
    let cSmall = formInternConst f FCONST_REAL 125 (-2) 0
    let bigStr = String.toBytes "31415926535897932384626433832795"
    let bigDigits : ByteTag array = Array.zeroCreate bigStr.Length
    let mutable di = 0
    while di < bigStr.Length do
        invariant (0 <= di && di <= bigStr.Length)
        decreases (bigStr.Length - di)
        bigDigits.[di] <- byteTag (int bigStr.[di] - 48)
        di <- di + 1
    let cBig = if bigDigits.Length >= 1 then formInternRealBig f 0 bigDigits 0 bigDigits.Length (-31) 0 else 0
    if cSmall <= 0 || cBig <= 0 then ok <- false
    let f64SmallBefore = if cSmall > 0 then formRealConstToIeee64Bits f (cSmall - 1) else 0
    let f64BigBefore = if cBig > 0 then formRealConstToIeee64Bits f (cBig - 1) else 0

    // 1b. Emit ALL 18 certificate families + ALL 5 CREAL_FMT_* formats into a bound LiveCertLedger!
    let ledger = liveCertLedgerCreate 64 64
    ledger.Enabled.[0] <- 1
    let premOut : int array = Array.zeroCreate 3
    let cb = ledger.Buf
    let fsRows : int array = Array.zeroCreate 32
    let spOffs : int array = Array.zeroCreate 32
    let spLens : int array = Array.zeroCreate 32
    let recBind (cIdx: int) (pOff: int) (pLen: int) : unit =
        if cIdx >= 0 && cIdx < 32 then
            fsRows.[cIdx] <- 1000 + cIdx
            spOffs.[cIdx] <- pOff
            spLens.[cIdx] <- pLen

    // Family 1: CFAM_LINEAR_FARKAS
    let g1 = certComputeGoalHash CGOAL_OBLIGATION 1 10 1 0
    let c1 = pkEmitBoundFarkasGap ledger 1 10 0 CGOAL_OBLIGATION g1 0 0 1 premOut
    recBind c1 premOut.[1] premOut.[2]
    // Family 2: CFAM_LINEAR_CUT (x <= 0 and -x <= -1 => 0 <= -1)
    let g2 = certComputeGoalHash CGOAL_OBLIGATION 2 20 1 0
    let i32_2 = certTopI32 cb
    let _ = certPushI32 cb 2; let _ = certPushI32 cb 1; let _ = certPushI32 cb 3
    let _ = certPushI32 cb 1; let _ = certPushI32 cb 0; let _ = certPushI32 cb 0
    let _ = certPushI32 cb 1; let _ = certPushI32 cb 1; let _ = certPushI32 cb 0
    let _ = certPushI32 cb 2; let _ = certPushI32 cb 0; let _ = certPushI32 cb 1
    let i64_2 = certTopI64 cb
    let _ = certPushI64 cb 1; let _ = certPushI64 cb (-1)   // coeffs: row0=[1], row1=[-1]
    let _ = certPushI64 cb 0; let _ = certPushI64 cb (-1)   // rhs: row0=0, row1=-1
    let _ = certPushI64 cb 0; let _ = certPushI64 cb 0      // mults step 0
    let _ = certPushI64 cb 0; let _ = certPushI64 cb 0      // mults step 1
    let _ = certPushI64 cb 1; let _ = certPushI64 cb 1      // mults step 2
    let rh2a = certHashCutInputRow cb i64_2 1 0
    let rh2b = certHashCutInputRow cb (i64_2 + 1) 1 (-1)
    let pOff2 = certTopI64 cb
    let _ = certPushI64 cb rh2a; let _ = certPushI64 cb rh2b
    let sp2 = liveCertPushSitePrem ledger rh2a
    let _ = liveCertPushSitePrem ledger rh2b
    let ph2 = pkHashPremSlice 20 ledger.SitePremPool sp2 2
    let c2 = safeCommit cb CFAM_LINEAR_CUT 0 2 20 0 CGOAL_OBLIGATION ph2 g2 pOff2 2 i32_2 (certTopI32 cb - i32_2) i64_2 (pOff2 - i64_2) 0 0
    recBind c2 sp2 2
    // Family 3: CFAM_LINEAR_OCTAGON
    let g3 = certComputeGoalHash CGOAL_OBLIGATION 3 30 1 0
    let c3 = pkEmitBoundOctagonDiff ledger 3 30 0 CGOAL_OBLIGATION g3 (-1) premOut
    recBind c3 premOut.[1] premOut.[2]
    // Family 4: CFAM_EQUALITY_EGRAPH
    let g4 = certComputeGoalHash CGOAL_OBLIGATION 4 40 1 0
    let c4 = pkEmitBoundEquality ledger 4 40 0 CGOAL_OBLIGATION g4 7 7 premOut
    recBind c4 premOut.[1] premOut.[2]
    // Family 5: CFAM_PROP_RUP (unit clauses [+1], [-1] => LRAT empty clause with hint [0, 1])
    let g5 = certComputeGoalHash CGOAL_OBLIGATION 5 50 1 0
    let i32_5 = certTopI32 cb
    let _ = certPushI32 cb 1; let _ = certPushI32 cb 2; let _ = certPushI32 cb 0
    let _ = certPushI32 cb 1; let _ = certPushI32 cb 1
    let litBase5 = certTopI32 cb
    let _ = certPushI32 cb 1; let _ = certPushI32 cb (-1)
    let _ = certPushI32 cb 2; let _ = certPushI32 cb 0; let _ = certPushI32 cb 1
    let bOff5 = certTopByte cb
    let _ = certPushByte cb 1; let _ = certPushByte cb 1
    let ch5a = certHashRupClause cb litBase5 1
    let ch5b = certHashRupClause cb (litBase5 + 1) 1
    let pOff5 = certTopI64 cb
    let _ = certPushI64 cb ch5a; let _ = certPushI64 cb ch5b
    let sp5 = liveCertPushSitePrem ledger ch5a
    let _ = liveCertPushSitePrem ledger ch5b
    let ph5 = pkHashPremSlice 50 ledger.SitePremPool sp5 2
    let c5 = safeCommit cb CFAM_PROP_RUP 0 5 50 0 CGOAL_OBLIGATION ph5 g5 pOff5 2 i32_5 (certTopI32 cb - i32_5) 0 0 bOff5 (certTopByte cb - bOff5)
    recBind c5 sp5 2
    // Family 6: CFAM_BITS
    let g6 = certComputeGoalHash CGOAL_OBLIGATION 6 60 1 0
    let c6 = pkEmitBoundBits ledger 6 60 0 CGOAL_OBLIGATION g6 CBITS_SHIFT_SAFE 0 0 31 64 0 premOut
    recBind c6 premOut.[1] premOut.[2]
    // Family 7: CFAM_SEQ
    let g7 = certComputeGoalHash CGOAL_OBLIGATION 7 70 (int ObligationKind.ArrBounds) 0
    let c7 = pkEmitBoundSeq ledger 7 70 0 CGOAL_OBLIGATION g7 CSEQ_SLICE_LEN 16 2 10 8 premOut
    recBind c7 premOut.[1] premOut.[2]
    // Family 8: CFAM_MEASURES
    let g8 = certComputeGoalHash CGOAL_DECL 8 80 1 0
    let c8 = pkEmitBoundMeasureDecl ledger 8 80 0 CGOAL_DECL g8 1 0 premOut
    recBind c8 premOut.[1] premOut.[2]
    // Family 9: CFAM_SCALES
    let g9 = certComputeGoalHash CGOAL_DECL 9 90 1 0
    let c9 = pkEmitBoundScale ledger 9 90 0 CGOAL_DECL g9 1 2 2 1 1 1 premOut
    recBind c9 premOut.[1] premOut.[2]
    // Family 10: CFAM_AXES
    let g10 = certComputeGoalHash CGOAL_DECL 10 100 1 0
    let c10 = pkEmitBoundAxisDecl ledger 10 100 0 CGOAL_DECL g10 1 16 premOut
    recBind c10 premOut.[1] premOut.[2]
    // Family 11: CFAM_FRAMES
    let g11 = certComputeGoalHash CGOAL_DECL 11 110 1 0
    let c11 = pkEmitBoundFrameDecl ledger 11 110 0 CGOAL_DECL g11 1 1 premOut
    recBind c11 premOut.[1] premOut.[2]
    // Family 12: CFAM_ALGEBRA
    let g12 = certComputeGoalHash CGOAL_DECL 12 120 1 0
    let c12 = pkEmitBoundAlgebraDecl ledger 12 120 0 CGOAL_DECL g12 3 0 0 1 1 1 premOut
    recBind c12 premOut.[1] premOut.[2]
    // Family 13: CFAM_PACKED_TENSORS (dimN=4, row=1, col=2 => expectIdx = 1*4 - 0 + 1 = 5, storedLen = 10)
    let g13 = certComputeGoalHash CGOAL_DECL 13 130 1 0
    let c13 = pkEmitBoundPackedTensor ledger 13 130 0 CGOAL_DECL g13 4 1 2 5 10 premOut
    recBind c13 premOut.[1] premOut.[2]
    // Family 14: CFAM_LINEAR_USE
    let g14 = certComputeGoalHash CGOAL_OBLIGATION 14 140 1 0
    let c14 = pkEmitBoundLinearUse ledger 14 140 0 CGOAL_OBLIGATION g14 1 premOut
    recBind c14 premOut.[1] premOut.[2]
    // Family 15: CFAM_EUCLIDEAN_NONLINEAR
    let g15 = certComputeGoalHash CGOAL_OBLIGATION 15 150 1 0
    let c15 = pkEmitBoundEuclidDivMod ledger 15 150 0 CGOAL_OBLIGATION g15 CEUCLID_TRUNC_DIVMOD 10 3 3 1 premOut
    recBind c15 premOut.[1] premOut.[2]
    // Family 16: CFAM_FLOAT_RELATIONAL — ALL 5 CREAL_FMT_* formats!
    let emitRealFmt (needId: int) (site: int) (fmt: int) : int =
        let gR = certComputeGoalHash CGOAL_OBLIGATION needId site 7 0
        let i32Off = certTopI32 cb
        let i64Off = certTopI64 cb
        if fmt = CREAL_FMT_IEEE64 then
            let _ = certPushI32 cb 1; let _ = certPushI32 cb CREAL_FMT_IEEE64
            let _ = certPushI64 cb 1000000; let _ = certPushI64 cb 2000000
            let _ = certPushI64 cb 3000000; let _ = certPushI64 cb 4000000
            let _ = certPushI64 cb 100
            let _ = certPushI64 cb 3999900; let _ = certPushI64 cb 6000100
            ()
        elif fmt = CREAL_FMT_IEEE32 then
            let _ = certPushI32 cb 1; let _ = certPushI32 cb CREAL_FMT_IEEE32
            let _ = certPushI64 cb 1000000; let _ = certPushI64 cb 2000000
            let _ = certPushI64 cb 3000000; let _ = certPushI64 cb 4000000
            let _ = certPushI64 cb 1000
            let _ = certPushI64 cb 3999000; let _ = certPushI64 cb 6001000
            ()
        elif fmt = CREAL_FMT_FIXED then
            let _ = certPushI32 cb 3; let _ = certPushI32 cb CREAL_FMT_FIXED; let _ = certPushI32 cb 2; let _ = certPushI32 cb 16; let _ = certPushI32 cb CFIXED_ROUND_EXACT
            let _ = certPushI64 cb 12; let _ = certPushI64 cb 12
            let _ = certPushI64 cb 3; let _ = certPushI64 cb 3
            let _ = certPushI64 cb 0
            let _ = certPushI64 cb 4; let _ = certPushI64 cb 4
            ()
        elif fmt = CREAL_FMT_POSIT then
            let _ = certPushI32 cb 1; let _ = certPushI32 cb CREAL_FMT_POSIT; let _ = certPushI32 cb 32; let _ = certPushI32 cb 2; let _ = certPushI32 cb 0
            let _ = certPushI64 cb 10; let _ = certPushI64 cb 20
            let _ = certPushI64 cb 30; let _ = certPushI64 cb 40
            let _ = certPushI64 cb 35; let _ = certPushI64 cb 65
            let _ = certPushI64 cb 35; let _ = certPushI64 cb 65
            ()
        else
            let _ = certPushI32 cb 1; let _ = certPushI32 cb CREAL_FMT_QUIRE; let _ = certPushI32 cb CQUIRE_POSIT_FULL; let _ = certPushI32 cb 32; let _ = certPushI32 cb 0
            let _ = certPushI64 cb 512; let _ = certPushI64 cb 16; let _ = certPushI64 cb 1; let _ = certPushI64 cb 0
            ()
        let pOff = certTopI64 cb
        let leaf =
            if fmt = CREAL_FMT_IEEE64 then certMix64 (certMix64 (certMix64 1 1000000) 2000000) (certMix64 3000000 4000000)
            else certMix64 1601 needId
        let _ = certPushI64 cb leaf
        let sp = liveCertPushSitePrem ledger leaf
        let ph = pkHashPremSlice site ledger.SitePremPool sp 1
        let ciR = safeCommit cb CFAM_FLOAT_RELATIONAL CFLOAT_ENVELOPE needId site 0 CGOAL_OBLIGATION ph gR pOff 1 i32Off (certTopI32 cb - i32Off) i64Off (pOff - i64Off) 0 0
        recBind ciR sp 1
        ciR

    let c16a = emitRealFmt 16 160 CREAL_FMT_IEEE64
    let c16b = emitRealFmt 17 161 CREAL_FMT_IEEE32
    let c16c = emitRealFmt 18 162 CREAL_FMT_FIXED
    let c16d = emitRealFmt 19 163 CREAL_FMT_POSIT
    let c16e = emitRealFmt 20 164 CREAL_FMT_QUIRE
    // Family 17: CFAM_STAR_HUB_BRIDGE
    let g17 = certComputeGoalHash CGOAL_OBLIGATION 21 170 1 0
    let pOff17 = certTopI64 cb
    let _ = certPushI64 cb (certMix64 1701 1)
    let i32_17 = certTopI32 cb
    let _ = certPushI32 cb CFAM_LINEAR_FARKAS; let _ = certPushI32 cb CFAM_EQUALITY_EGRAPH; let _ = certPushI32 cb (-1)
    let i64_17 = certTopI64 cb
    let _ = certPushI64 cb 1; let _ = certPushI64 cb 2; let _ = certPushI64 cb 2; let _ = certPushI64 cb 4
    let sp17 = liveCertPushSitePrem ledger (certMix64 1701 1)
    let ph17 = pkHashPremSlice 170 ledger.SitePremPool sp17 1
    let c17 = safeCommit cb CFAM_STAR_HUB_BRIDGE BEV_LIN_TO_EG_EQ 21 170 0 CGOAL_OBLIGATION ph17 g17 pOff17 1 i32_17 (certTopI32 cb - i32_17) i64_17 (certTopI64 cb - i64_17) 0 0
    recBind c17 sp17 1
    // Family 18: the child must prove this exact sequent at its original site.
    let g18 = certComputeGoalHash CGOAL_CONTRACT 22 180 1 180
    let c1PremH = if c1 >= 0 && c1 < cb.CertPremiseHash.Length then cb.CertPremiseHash.[c1] else 0
    if pkEmitBoundSequentChild ledger 22 180 0 CGOAL_CONTRACT g18 CDAG_HDR_PLAIN c1 c1PremH premOut >= 0 then ok <- false
    let child = pkEmitBoundFarkasGap ledger 22 180 0 CGOAL_CONTRACT g18 0 0 1 premOut
    recBind child premOut.[1] premOut.[2]
    let childPrem = premOut.[0]
    let c18 = pkEmitBoundSequentChild ledger 22 180 0 CGOAL_CONTRACT g18 CDAG_HDR_PLAIN child childPrem premOut
    recBind c18 premOut.[1] premOut.[2]

    if c1 < 0 || c2 < 0 || c3 < 0 || c4 < 0 || c5 < 0 || c6 < 0 || c7 < 0 || c8 < 0 || c9 < 0 || c10 < 0 || c11 < 0 || c12 < 0 || c13 < 0 || c14 < 0 || c15 < 0 || c16a < 0 || c16b < 0 || c16c < 0 || c16d < 0 || c16e < 0 || c17 < 0 || c18 < 0 then
        ok <- false

    let certCnt = cb.Hdr.[CH_CERT_CNT]
    let safeCertCnt = if certCnt > 0 then certCnt else 1
    if certCnt <= 0 || certCnt > 32 then
        ok <- false
    else
        let unitD : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
        unitD.[0] <- 0x1122334455667788
        unitD.[1] <- 0x2233445566778899
        unitD.[2] <- 0x33445566778899AA
        unitD.[3] <- 0x445566778899AABB
        let wire = phgWireBundleEncode f unitD cb ledger.SitePremPool ledger.SitePremTop.[0] fsRows spOffs spLens certCnt
        if wire.Length <= 0 then ok <- false
        else
            // 1c. Decode & verify untampered bundle -> MUST succeed with all 18 families + exact decimal bits + FormSiteRow preserved!
            let dstF = formSoaCreate 4
            let dstUnitD : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            let dstCbBox : CertBufSoA array = Array.create 1 (certBufCreate 4 16 16 16)
            let dstSpBox : int array array = Array.create 1 (Array.zeroCreate 8)
            let dstSpCnt : int array = Array.zeroCreate 1
            let dstFsRows : int array = Array.zeroCreate safeCertCnt
            let dstBindCnt : int array = Array.zeroCreate 1
            let decOk = phgWireBundleDecodeAndVerify wire wire.Length dstF dstUnitD dstCbBox dstSpBox dstSpCnt dstFsRows dstBindCnt
            if not decOk then ok <- false
            if not (phgDigest256Eq unitD 0 dstUnitD 0) then ok <- false
            if dstBindCnt.[0] <> certCnt then ok <- false
            if certCnt <= dstFsRows.Length then
                if dstFsRows.[0] <> 1000 || dstFsRows.[certCnt - 1] <> 1000 + certCnt - 1 then ok <- false
            else ok <- false
            if cSmall <= 0 || cBig <= 0 || formRealConstToIeee64Bits dstF (cSmall - 1) <> f64SmallBefore || formRealConstToIeee64Bits dstF (cBig - 1) <> f64BigBefore then ok <- false
            // Check all 18 families present in decoded `FamMask`
            let mutable all18 = true
            let mutable fm = 1
            while fm <= CFAM_MAX do
                invariant (1 <= fm && fm <= CFAM_MAX + 1)
                decreases (CFAM_MAX + 1 - fm)
                if ((dstCbBox.[0].Hdr.[CH_FAM_MASK] >>> fm) &&& 1) = 0 then all18 <- false
                fm <- fm + 1
            if not all18 then ok <- false

            // 1d. 1-bit tamper tests across header, decimal const, cert payload, outer digest -> ALL MUST FAIL CLOSED!
            let testOffsets : int array = Array.zeroCreate 4
            testOffsets.[0] <- 2
            testOffsets.[1] <- WIRE_BUNDLE_HDR_WORDS + 4
            testOffsets.[2] <- wire.Length / 2
            testOffsets.[3] <- wire.Length - 1
            let mutable ti = 0
            while ti < 4 do
                invariant (0 <= ti && ti <= 4)
                decreases (4 - ti)
                let offT = testOffsets.[ti]
                if offT >= 0 && offT < wire.Length then
                    wire.[offT] <- wire.[offT] ^^^ 1
                    let tamOk = phgWireBundleDecodeAndVerify wire wire.Length dstF dstUnitD dstCbBox dstSpBox dstSpCnt dstFsRows dstBindCnt
                    wire.[offT] <- wire.[offT] ^^^ 1
                    if tamOk then ok <- false
                ti <- ti + 1

            // 1e. SameObligation + LinearRules.norm 256-bit key invariance & sensitivity!
            let vA : int array = Array.zeroCreate 2
            let cA : int array = Array.zeroCreate 2
            vA.[0] <- 10; cA.[0] <- 2; vA.[1] <- 20; cA.[1] <- 4
            let vB : int array = Array.zeroCreate 2
            let cB : int array = Array.zeroCreate 2
            vB.[0] <- 20; cB.[0] <- 2; vB.[1] <- 10; cB.[1] <- 1
            let linA : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            let linB : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            let linC : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            phgLinearNormDigest vA cA 2 6 linA // 2*x + 4*y <= 6  => x + 2*y <= 3
            phgLinearNormDigest vB cB 2 3 linB // 2*y + x <= 3    => x + 2*y <= 3 (IDENTICAL!)
            phgLinearNormDigest vB cB 2 4 linC // 2*y + x <= 4    (DIFFERENT!)
            if not (phgDigest256Eq linA 0 linB 0) then ok <- false
            if phgDigest256Eq linA 0 linC 0 then ok <- false
            let p1 : int array = Array.zeroCreate 2
            let p2 : int array = Array.zeroCreate 2
            p1.[0] <- 111; p1.[1] <- 222
            p2.[0] <- 222; p2.[1] <- 111
            let k1 : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            let k2 : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            let k3 : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            phgSameObligationKey256 unitD 1 p1 0 2 linA 999 k1
            phgSameObligationKey256 unitD 1 p2 0 2 linB 999 k2
            phgSameObligationKey256 unitD 1 p1 0 2 linC 999 k3
            if not (phgDigest256Eq k1 0 k2 0) then ok <- false
            if phgDigest256Eq k1 0 k3 0 then ok <- false
            let unitD2 : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            Array.blit unitD 0 unitD2 0 FREEZE_DIGEST_WORDS
            unitD2.[3] <- unitD2.[3] ^^^ 1
            let k4 : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
            phgSameObligationKey256 unitD2 1 p1 0 2 linA 999 k4
            if phgDigest256Eq k1 0 k4 0 then ok <- false
            // 1f. A shard may relocate a dense row only if its site and goal are unchanged.
            let dstSp = dstSpBox.[0]
            let c18NewGoal = certComputeGoalHash CGOAL_CONTRACT 999 180 1 180
            let cloned18 = certBufCloneInPlace dstCbBox c18
            let dstCb2 = dstCbBox.[0]
            if cloned18 < 0 || cloned18 >= dstCb2.CertPremiseHash.Length || cloned18 >= dstCb2.CertPremiseOff.Length || cloned18 >= dstCb2.CertPremiseLen.Length || c18 < 0 || c18 >= dstCb2.CertPremiseHash.Length || c18 >= spOffs.Length || c18 >= spLens.Length then
                ok <- false
            else
                if certRelocateRow dstCb2 cloned18 22 999 180 CGOAL_CONTRACT (c18NewGoal ^^^ 1) then ok <- false
                if not (certRelocateRow dstCb2 cloned18 22 999 180 CGOAL_CONTRACT c18NewGoal) then ok <- false
                if certVerifyBoundOne dstCb2 dstCb2.Scratch cloned18 999 180 dstCb2.CertPremiseHash.[cloned18] c18NewGoal dstSp spOffs.[c18] spLens.[c18] <> CERT_VERDICT_ACCEPTED then
                    ok <- false
                // Original `c18` MUST remain intact and accepted under its original `g18`!
                if certVerifyBoundOne dstCb2 dstCb2.Scratch c18 22 180 dstCb2.CertPremiseHash.[c18] g18 dstSp spOffs.[c18] spLens.[c18] <> CERT_VERDICT_ACCEPTED then
                    ok <- false
    ok

let runG5_5 () : bool =
    let mutable ok = true
    let mutable definedCnt = 0
    let mutable ord = 0
    while ord <= DIAG_KIND_MAX do
        invariant (0 <= ord && ord <= DIAG_KIND_MAX + 1)
        decreases (DIAG_KIND_MAX + 1 - ord)
        if diagKindIsDefined ord then
            definedCnt <- definedCnt + 1
            let code = diagCodeStr ord 0
            if not (strHasPrefix code "CCS" || strHasPrefix code "CLEF") then
                ok <- false
            let (kv, kr) = diagKindToKernelOutcome (toDiagKind ord)
            if kv = KernelVerdict.Broken || kr = KernelReason.Broken then
                ok <- false
            let vn = kernelVerdictName kv
            let rn = kernelReasonName kr
            if vn.Length = 0 || rn.Length = 0 || vn = "Broken" || rn = "Broken" then
                ok <- false
        ord <- ord + 1
    if definedCnt <> DIAG_KIND_COUNT || definedCnt < 222 then ok <- false
    // Verify aux-4040 BadPattern exact mapping
    if diagCodeStr (int DiagKind.BadPattern) 4040 <> "CLEF4040" then ok <- false
    let (bv, br) = diagKindToKernelOutcomeWithAux DiagKind.BadPattern 4040
    if bv <> KernelVerdict.Refused || br <> KernelReason.MatchesFull then ok <- false
    // Verify gaps 7, 8, 9 are undefined
    if diagKindIsDefined 7 || diagKindIsDefined 8 || diagKindIsDefined 9 || diagKindIsDefined 999 then ok <- false
    ok

let runG5_6 () : bool =
    let mutable ok = true
    // Live >8,192 unbounded `.fnproof` (`CLEFFNC6`) round-trip + valid-outer-checksum inner-cert tamper rejection!
    let pool1 = ccPoolStoreCreate ()
    let meta1 = incCacheMetaSoaCreate ()
    let obs1 = incCacheObsBufCreate ()
    let cts1 = incCacheCtsSoaCreate ()
    let hdr1 : int array = Array.zeroCreate 8
    let edgeCnt = 9000 // strictly > old COND_EDGE_CACHE_CAP (8,192)!
    let obsCnt = 10000
    let ctsCnt = 10000
    if not (incCacheMetaEnsureCap meta1 0 1) ||
       not (incCacheObsEnsureCap obs1 0 obsCnt) ||
       not (incCacheCtsEnsureCap cts1 0 ctsCnt) ||
       not (ccPoolEnsureCondEdgeCacheCap pool1.CondEdgeCache 0 edgeCnt) then
        ok <- false
    else
        let fcm1 = meta1.R
        let obsW1 = obs1.Words
        let ctsR1 = cts1.R
        let ceW1 = pool1.CondEdgeCache.Words
        if fcm1.FnKey.Length < 1 || fcm1.CondCache.Length < 24 || obsW1.Length < 2 * obsCnt || ctsR1.Packed.Length < ctsCnt || ceW1.Length < edgeCnt * COND_EDGE_CACHE_STRIDE then
            ok <- false
        else
        fcm1.FnKey.[0] <- 0x123456789ABCDEF
        fcm1.BodyDigest.[0] <- 0x7777777
        fcm1.Digest0.[0] <- 101; fcm1.Digest1.[0] <- 202; fcm1.Digest2.[0] <- 303; fcm1.Digest3.[0] <- 404
        fcm1.ObsStart.[0] <- nodeIndex 0; fcm1.ObCnt.[0] <- nodeIndex obsCnt
        fcm1.CtsStart.[0] <- nodeIndex 0; fcm1.CtsCnt.[0] <- nodeIndex ctsCnt
        fcm1.BindStart.[0] <- nodeIndex 0; fcm1.BindCnt.[0] <- nodeIndex 1
        fcm1.T4Flags.[0] <- smallCount 0; fcm1.ExpFlags.[0] <- smallCount 1
        fcm1.CondCache.[22] <- 0; fcm1.CondCache.[23] <- edgeCnt
        let pw : int array = Array.zeroCreate 2
        pw.[0] <- 2; pw.[1] <- 42
        fcm1.Inputs.[0] <- { ProofWords = pw; Batch = 1 }
        let mutable i = 0
        while i < obsCnt do
            invariant (0 <= i && i <= obsCnt)
            decreases (obsCnt - i)
            obsW1.[2 * i] <- (i <<< 16) ||| (1 <<< 8) ||| 1
            obsW1.[2 * i + 1] <- i
            i <- i + 1
        i <- 0
        while i < ctsCnt do
            invariant (0 <= i && i <= ctsCnt)
            decreases (ctsCnt - i)
            ctsR1.Packed.[i] <- phgCtPacked 1 1 0
            ctsR1.RelCl.[i] <- nodeIndex i
            ctsR1.PredPath.[i] <- i
            i <- i + 1
        i <- 0
        while i < edgeCnt do
            invariant (0 <= i && i <= edgeCnt)
            decreases (edgeCnt - i)
            ceW1.[i * COND_EDGE_CACHE_STRIDE + 0] <- 1000 + i
            ceW1.[i * COND_EDGE_CACHE_STRIDE + 1] <- i
            ceW1.[i * COND_EDGE_CACHE_STRIDE + 2] <- 1
            i <- i + 1
        // Attach a valid bound Farkas cert to `meta1.Certs`
        let led = liveCertLedgerCreate 16 16
        led.Enabled.[0] <- 1
        let pOut : int array = Array.zeroCreate 3
        let g0 = certComputeGoalHash CGOAL_OBLIGATION 0 10 1 0
        let c0 = pkEmitBoundFarkasGap led 0 10 0 CGOAL_OBLIGATION g0 0 0 1 pOut
        let cbB : CertBufSoA array = Array.create 1 meta1.Certs.Buf
        let cDst = certBufImportSliceRebased cbB led.Buf c0 (c0 + 1)
        meta1.Certs.Buf <- cbB.[0]
        let spOff = incCacheCertStorePushSitePrems meta1.Certs led.SitePremPool pOut.[1] pOut.[2]
        let _ = incCacheCertStoreAppendBind meta1.Certs 0 0 cDst 0 10 pOut.[0] g0 spOff pOut.[2]
        hdr1.[0] <- 1; hdr1.[1] <- obsCnt; hdr1.[2] <- ctsCnt; hdr1.[6] <- 999
        pool1.Raw.[ccPoolSlot CcPoolRegion.CondEdgeCacheCnt] <- edgeCnt

        let lenOut : int array = Array.zeroCreate 1
        let enc = ccIncEncodeFnProofWords 12345 0 meta1 obs1 cts1 hdr1 pool1 lenOut
        let encLen = lenOut.[0]
        if encLen <= 20 || encLen > enc.Length then ok <- false
        else
            let pool2 = ccPoolStoreCreate ()
            let meta2 = incCacheMetaSoaCreate ()
            let obs2 = incCacheObsBufCreate ()
            let cts2 = incCacheCtsSoaCreate ()
            let hdr2 : int array = Array.zeroCreate 8
            let loaded = ccIncLoadFnProofWords enc encLen 12345 0 false false meta2 obs2 cts2 hdr2 pool2
            let ceW2 = pool2.CondEdgeCache.Words
            let ceLastOff = (edgeCnt - 1) * COND_EDGE_CACHE_STRIDE
            if loaded <> 1 || hdr2.[1] <> obsCnt || hdr2.[2] <> ctsCnt ||
               pool2.Raw.[ccPoolSlot CcPoolRegion.CondEdgeCacheCnt] <> edgeCnt ||
               ceLastOff < 0 || ceLastOff >= ceW2.Length || ceW2.[ceLastOff] <> 1000 + edgeCnt - 1 ||
               meta2.R.Digest3.Length < 1 || meta2.R.Digest3.[0] <> 404 then
                ok <- false
            // 1-bit tamper in encoded `.fnproof` -> MUST fail closed!
            let midIdx = encLen / 2
            enc.[midIdx] <- enc.[midIdx] ^^^ 1
            let tam1 = ccIncLoadFnProofWords enc encLen 12345 0 false false meta2 obs2 cts2 hdr2 pool2
            enc.[midIdx] <- enc.[midIdx] ^^^ 1
            if tam1 <> 0 then ok <- false
            // Re-tamper cert payload + recompute outer 256-bit digest -> MUST STILL FAIL CLOSED via `phgCertWireDecodeAndVerify`!
            let certWords = enc.[9]
            let digOff = encLen - FREEZE_DIGEST_WORDS
            let certOff = digOff - certWords
            if certOff > 0 && certOff + WIRE_CERT_HDR_WORDS + 7 < digOff && digOff + FREEZE_DIGEST_WORDS <= enc.Length then
                let tIdx = certOff + WIRE_CERT_HDR_WORDS + 7
                let saveW = enc.[tIdx]
                enc.[tIdx] <- saveW ^^^ 1
                let forgedDig : int array = Array.zeroCreate FREEZE_DIGEST_WORDS
                phgDigest256Words enc 0 digOff forgedDig
                enc.[digOff + 0] <- forgedDig.[0]
                enc.[digOff + 1] <- forgedDig.[1]
                enc.[digOff + 2] <- forgedDig.[2]
                enc.[digOff + 3] <- forgedDig.[3]
                let tam2 = ccIncLoadFnProofWords enc encLen 12345 0 false false meta2 obs2 cts2 hdr2 pool2
                if tam2 <> 0 then ok <- false
            ccPoolStoreRelease pool2
    ccPoolStoreRelease pool1
    ok

[<EntryPoint>]
let main (_argv: string array) : int =
    let r1 = runG5_1 ()
    let r5 = runG5_5 ()
    let r6 = runG5_6 ()
    Console.writeln (String.concat2 "G5_1=" (if r1 then "PASS" else "FAIL"))
    Console.writeln (String.concat2 "G5_5=" (if r5 then "PASS" else "FAIL"))
    Console.writeln (String.concat2 "G5_6=" (if r6 then "PASS" else "FAIL"))
    if r1 && r5 && r6 then 0 else 1
'@)

    $resH = Invoke-Clef -ArgList @("compile", $hFid, "--no-cache", "-o", $hExe) -TimeoutMs 240000
    $hOut = ""
    $hRc = -1
    if ($resH.ExitCode -eq 0 -and (Test-Path $hExe)) {
        $hOut = (& $hExe 2>&1 | Out-String)
        $hRc = $LASTEXITCODE
    }
    if ($resH.ExitCode -eq 0 -and $hRc -eq 0 -and $hOut -match "G5_1=PASS") {
        Pass "G5-1 Wire codec round-trip (exact decimal Form + all 18 cert families + all 5 CREAL_FMT_* + 256-bit UnitDigest0..3 + SameObligation/LinearRules.norm) & 1-bit tamper rejection"
    } else {
        Fail "G5-1 Wire codec round-trip & tamper" "compileRc=$($resH.ExitCode) runRc=$hRc out=$($hOut.Trim()) err=$($resH.Stderr.Substring(0, [Math]::Min(1600, $resH.Stderr.Length)))"
    }

    # -----------------------------------------------------------------------
    # G5-2: Live `.fnproof` Disk Cache Hit (`certVerifyBoundOne` Replay) &
    #       1-Bit On-Disk `.fnproof` Tamper Fail-Closed Rejection
    # -----------------------------------------------------------------------
    $cacheDir = Join-Path $tmpDir "g5_cache"
    $cSrc = Join-Path $tmpDir "g5_cache_prog.clef"
    $cCode1 = @"
module G5CacheProg

// @spec-test: rule.saturation.revision@0239, rule.saturation.identity@0239
// Portable interval certificates precede the first revision-local bare proof.
let increment (x: int) : int =
    require (x > 0 && x < 1000)
    ensure fun r -> r > 1
    x + 1

let twice (x: int) : int =
    require (x > 2 && x < 1000)
    ensure fun r -> r > 4
    x * 2

let remaining (x: int) : int =
    require (x >= 0 && x <= 100)
    ensure fun r -> r >= 0
    100 - x

prove (1 + 1 = 2)

let safeAdd (x: int) (y: int) : int =
    require (x >= 0 && x <= 1000 && y >= 0 && y <= 1000)
    ensure fun r -> r >= 0 && r <= 2000
    x + y

let safeDiv (a: int) (b: int) : int =
    require (a >= 0 && a <= 1000 && b > 0 && b <= 100)
    ensure fun r -> r >= 0
    a / b

let helper (n: int) : int =
    require (n >= 0 && n <= 100)
    ensure fun r -> r >= 0
    safeAdd n 1

prove (2 + 2 = 4)

[<EntryPoint>]
let main (_argv: string array) : int =
    if safeDiv (helper 10) 2 >= 0 then 0 else 1
"@
    [System.IO.File]::WriteAllText($cSrc, $cCode1)
    $rCold = Invoke-Clef -ArgList @("compile", $cSrc, "--check-only", "--analysis", "--timings", "--cache-dir", $cacheDir)
    $fnproofFiles = Get-ChildItem -Path $cacheDir -Filter "*.fnproof" -ErrorAction SilentlyContinue
    # Delete `.cac` so Tier-1 misses and Tier-2 `.fnproof` MUST load & replay `certVerifyBoundOne`!
    Get-ChildItem -Path $cacheDir -Filter "*.cac" -ErrorAction SilentlyContinue | Remove-Item -Force
    $rWarm = Invoke-Clef -ArgList @("compile", $cSrc, "--check-only", "--analysis", "--timings", "--cache-dir", $cacheDir)
    $warmHits = 0
    $warmMisses = -1
    if ($rWarm.Output -match "hits=(\d+)\s+misses=(\d+)") { $warmHits = [int]$Matches[1]; $warmMisses = [int]$Matches[2] }
    $warmOk = $rCold.Output -match 'hits=0\s+misses=7\b' -and $warmHits -eq 3 -and $warmMisses -eq 4 -and
        $rWarm.Output -match 'contracts:\s+17/17 proved' -and $rWarm.Output -match 'obligations:\s+1/1 discharged'

    # Flip 1 bit in `.fnproof` on disk, delete `.cac`, re-compile -> MUST reject tampered cache (hits=0) & cleanly re-verify!
    Get-ChildItem -Path $cacheDir -Filter "*.cac" -ErrorAction SilentlyContinue | Remove-Item -Force
    $tamperRejOk = $false
    if ($fnproofFiles -and $fnproofFiles.Count -ge 1) {
        $fpPath = $fnproofFiles[0].FullName
        $bytes = [System.IO.File]::ReadAllBytes($fpPath)
        $mid = [int]($bytes.Length / 2)
        $bytes[$mid] = $bytes[$mid] -bxor 1
        [System.IO.File]::WriteAllBytes($fpPath, $bytes)
        $rTam = Invoke-Clef -ArgList @("compile", $cSrc, "--check-only", "--analysis", "--timings", "--cache-dir", $cacheDir)
        $tamHits = -1
        if ($rTam.Output -match "hits=(\d+)\s+misses=(\d+)") { $tamHits = [int]$Matches[1] }
        $tamperRejOk = ($rTam.ExitCode -eq 0) -and ($rTam.Output -match "check:\s+OK") -and ($tamHits -eq 0)
    }

    # DepA contributes two interval proofs. DepB's source sites move in the
    # combined app, so only its two site-independent functions may hit.
    $depCacheDir = Join-Path $tmpDir "g5_dep_cache"
    $dADir = Join-Path $tmpDir "DepA"; New-Item -ItemType Directory -Path $dADir -Force | Out-Null
    $dBDir = Join-Path $tmpDir "DepB"; New-Item -ItemType Directory -Path $dBDir -Force | Out-Null
    $dAppDir = Join-Path $tmpDir "DepApp"; New-Item -ItemType Directory -Path $dAppDir -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $dADir "DepA.fidproj"), @"
[package]
name = "DepA"
version = "0.7.0"
[compilation]
target = "library"
[build]
output_kind = "library"
sources = ["DepA.clef"]
"@)
    [System.IO.File]::WriteAllText((Join-Path $dADir "DepA.clef"), @"
module DepA
let aFn1 (x: int) : int =
    require (x >= 0 && x <= 100)
    ensure fun r -> r >= 1
    x + 1
let aOther (x: int) : int =
    require (x >= 0 && x <= 100)
    ensure fun r -> r >= 0
    100 - x
let aFn2 (x: int) : int =
    require (x >= 1 && x <= 100)
    ensure fun r -> r >= 0
    100 / x
"@)
    [System.IO.File]::WriteAllText((Join-Path $dBDir "DepB.fidproj"), @"
[package]
name = "DepB"
version = "0.7.0"
[compilation]
target = "library"
[build]
output_kind = "library"
sources = ["DepB.clef"]
"@)
    [System.IO.File]::WriteAllText((Join-Path $dBDir "DepB.clef"), @"
module DepB
let bLow (x: int) : int = x &&& 255
let bHigh (x: int) : int = x ||| 255
let bFn1 (x: int) : int =
    require (x >= 0 && x <= 100)
    ensure fun r -> r >= 2
    x + 2
let bFn2 (x: int) : int =
    require (x >= 1 && x <= 100)
    ensure fun r -> r >= 0
    200 / x
"@)
    $pDepA = (Join-Path $dADir "DepA.fidproj").Replace('\', '/')
    $pDepB = (Join-Path $dBDir "DepB.fidproj").Replace('\', '/')
    [System.IO.File]::WriteAllText((Join-Path $dAppDir "DepApp.fidproj"), @"
[package]
name = "DepApp"
version = "0.7.0"
[compilation]
target = "executable"
[dependencies]
DepA = { path = "$pDepA" }
DepB = { path = "$pDepB" }
[build]
output_kind = "executable"
sources = ["DepApp.clef"]
"@)
    [System.IO.File]::WriteAllText((Join-Path $dAppDir "DepApp.clef"), @"
module DepApp
open DepA
open DepB
[<EntryPoint>]
let main (_argv: string array) : int =
    if aFn1 5 > 0 && aFn2 5 >= 0 && bFn1 5 > 0 && bFn2 5 >= 0 then 0 else 1
"@)
    $rDepA = Invoke-Clef -ArgList @("compile", (Join-Path $dADir "DepA.fidproj"), "--check-only", "--analysis", "--timings", "--cache-dir", $depCacheDir)
    $rDepB = Invoke-Clef -ArgList @("compile", (Join-Path $dBDir "DepB.fidproj"), "--check-only", "--analysis", "--timings", "--cache-dir", $depCacheDir)
    $rDepApp = Invoke-Clef -ArgList @("compile", (Join-Path $dAppDir "DepApp.fidproj"), "--check-only", "--analysis", "--timings", "--cache-dir", $depCacheDir)
    $depAppHits = 0
    if ($rDepApp.Output -match "hits=(\d+)\s+misses=(\d+)") { $depAppHits = [int]$Matches[1] }
    $depWarmOk = ($rDepA.ExitCode -eq 0) -and ($rDepB.ExitCode -eq 0) -and ($rDepApp.ExitCode -eq 0) -and ($depAppHits -eq 4) -and
        $rDepApp.Output -match 'misses=4\b' -and $rDepApp.Output -match 'contracts:\s+14/14 proved' -and $rDepApp.Output -match 'obligations:\s+2/2 discharged'

    if ($rCold.ExitCode -eq 0 -and $fnproofFiles.Count -ge 1 -and $rWarm.ExitCode -eq 0 -and $warmOk -and $tamperRejOk -and $depWarmOk) {
        Pass "G5-2 .fnproof disk cache hit replayed via certVerifyBoundOne (warmHits=$warmHits, interleaved bare prove, multi-dep appendMode hits=$depAppHits/4) AND 1-bit on-disk tamper rejected fail-closed (tamHits=0, clean fallback)"
    } else {
        Fail "G5-2 .fnproof disk cache & tamper" "coldRc=$($rCold.ExitCode) fpCnt=$($fnproofFiles.Count) warmRc=$($rWarm.ExitCode) warmHits=$warmHits tamOk=$tamperRejOk depWarmOk=$depWarmOk depHits=$depAppHits"
    }

    # -----------------------------------------------------------------------
    # G5-3: Sharded (`--jobs 4`) == Unsharded (`--jobs 1`) Parity +
    #       1-Bit Shard Result File Tamper Fails Closed in `mergeShardResultFile`
    # -----------------------------------------------------------------------
    $shDir = Join-Path $tmpDir "g5_shard"
    New-Item -ItemType Directory -Path $shDir -Force | Out-Null
    $shProj = Join-Path $shDir "G5ShardProj.fidproj"
    $shM1 = Join-Path $shDir "ModA.clef"
    $shM2 = Join-Path $shDir "ModB.clef"
    $shMain = Join-Path $shDir "Main.clef"
    [System.IO.File]::WriteAllText($shProj, @"
[package]
name = "G5ShardProj"
version = "0.7.0"

[compilation]
target = "executable"

[platform]
word_size = 64

[build]
output_kind = "executable"
sources = [
    "ModA.clef",
    "ModB.clef",
    "Main.clef"
]
"@)
    [System.IO.File]::WriteAllText($shM1, @"
module ModA
let f1 (x: int) : int =
    require (x >= 0 && x <= 1000)
    ensure fun r -> r >= 1
    x + 1
let f2 (x: int) : int =
    require (x >= 1 && x <= 1000)
    ensure fun r -> r >= 0
    1000 / x
let f3 (a: int array) (i: int) : int =
    require (i >= 0 && i < a.Length)
    a.[i]
let f4 (x: int) : int =
    require (x >= 0 && x <= 500)
    ensure fun r -> r <= 1000
    x + x
"@)
    [System.IO.File]::WriteAllText($shM2, @"
module ModB
open ModA
let g1 (x: int) : int =
    require (x >= 1 && x <= 500)
    ensure fun r -> r >= 1
    f1 (f4 x)
let g2 (x: int) : int =
    require (x >= 1 && x <= 500)
    ensure fun r -> r >= 0
    f2 x
let g3 (x: int) : int =
    require (x >= 0 && x <= 200)
    ensure fun r -> r >= 0 && r <= 400
    let mutable s = 0
    let mutable i = 0
    while i < x do
        invariant (0 <= i && i <= x && s = i * 2)
        decreases (x - i)
        s <- s + 2
        i <- i + 1
    s
"@)
    [System.IO.File]::WriteAllText($shMain, @"
module Main
open ModA
open ModB
[<EntryPoint>]
let main (_argv: string array) : int =
    if g1 5 > 0 && g2 5 >= 0 && g3 10 = 20 then 0 else 1
"@)

    $rJ1 = Invoke-Clef -ArgList @("compile", $shProj, "--check-only", "--analysis", "--no-cache", "--jobs", "1")
    $rJ4 = Invoke-Clef -ArgList @("compile", $shProj, "--check-only", "--analysis", "--no-cache", "--jobs", "4")
    $rJ4Sh = Invoke-Clef -ArgList @("compile", $shProj, "--check-only", "--analysis", "--no-cache", "--jobs", "4", "--shadow-kernel")

    $j1Ct = if ($rJ1.Output -match "contracts:\s*(\d+/\d+)\s+proved") { $Matches[1] } else { "NONE1" }
    $j4Ct = if ($rJ4.Output -match "contracts:\s*(\d+/\d+)\s+proved") { $Matches[1] } else { "NONE4" }
    $j1Ob = if ($rJ1.Output -match "obligations:\s*(\d+/\d+)\s+discharged") { $Matches[1] } else { "OB1" }
    $j4Ob = if ($rJ4.Output -match "obligations:\s*(\d+/\d+)\s+discharged") { $Matches[1] } else { "OB4" }

    # Emit a real CLFSHRD2 worker shard file, verify untampered shard is accepted, then flip 1 bit -> MUST fail closed!
    $shardFile = Join-Path $tmpDir "real_worker_1_2.shard"
    $rEmitSh = Invoke-Clef -ArgList @("compile", $shProj, "--check-only", "--analysis", "--no-cache", "--internal-check-shard", "1", "2", $shardFile)
    $rVerOk = Invoke-Clef -ArgList @("compile", $shProj, "--check-only", "--analysis", "--no-cache", "--internal-verify-shard", "1", "2", $shardFile)
    $shTamperRej = $false
    if (Test-Path $shardFile) {
        $shBytes = [System.IO.File]::ReadAllBytes($shardFile)
        $shTamFile = Join-Path $tmpDir "tampered_worker_1_2.shard"
        $shBytes[[int]($shBytes.Length / 2)] = $shBytes[[int]($shBytes.Length / 2)] -bxor 1
        [System.IO.File]::WriteAllBytes($shTamFile, $shBytes)
        $rVerTam = Invoke-Clef -ArgList @("compile", $shProj, "--check-only", "--analysis", "--no-cache", "--internal-verify-shard", "1", "2", $shTamFile)
        $shTamperRej = ($rVerTam.ExitCode -ne 0) -and ($rVerTam.Output -match "shard verification rejected \(fail-closed\)")
    }

    if ($rJ1.ExitCode -eq 0 -and $rJ4.ExitCode -eq 0 -and $rJ4Sh.ExitCode -eq 0 -and
        $j1Ct -eq $j4Ct -and $j1Ob -eq $j4Ob -and
        $rJ4Sh.Output -match "shadow-kernel:\s+OK\b.*diffs=0\b" -and
        $rEmitSh.ExitCode -eq 0 -and $rVerOk.ExitCode -eq 0 -and $shTamperRej) {
        Pass "G5-3 Sharded (--jobs 4) == unsharded (--jobs 1) ($j4Ct contracts, $j4Ob obs, --jobs 4 --shadow-kernel OK diffs=0) AND 1-bit shard tamper rejected fail-closed"
    } else {
        Fail "G5-3 Sharding parity & tamper" "j1=$($rJ1.ExitCode)/$j1Ct/$j1Ob j4=$($rJ4.ExitCode)/$j4Ct/$j4Ob j4sh=$($rJ4Sh.ExitCode) emitSh=$($rEmitSh.ExitCode) verOk=$($rVerOk.ExitCode) tamRej=$shTamperRej"
    }

    # -----------------------------------------------------------------------
    # G5-4: Spine 0239 `writeSaturationJson` schema and an uncommitted revision
    # -----------------------------------------------------------------------
    $rSatClean = Invoke-Clef -ArgList @("compile", $cSrc, "--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    $cleanJsonOk = $false
    try {
        $jc = $rSatClean.Stdout | ConvertFrom-Json
        $kt = $jc.saturation.kernelTelemetry
        $hasTimings = ($null -ne $kt.timingsMs.formFreeze) -and ($null -ne $kt.timingsMs.preMonoScc) -and ($null -ne $kt.timingsMs.certVerify) -and ($null -ne $kt.timingsMs.formKernelDriver)
        $famProps = @($kt.certsByFamily.PSObject.Properties)
        $famSum = 0
        foreach ($fp in $famProps) { $famSum += [int]$fp.Value }
        $has18Fams = ($famProps.Count -eq 18) -and ($famSum -gt 0)
        $has14Obs = (($kt.obligationsByKind.PSObject.Properties | Measure-Object).Count -eq 14) -and (($kt.pendingByKind.PSObject.Properties | Measure-Object).Count -eq 14)
        $hasForm = ($kt.form.present -eq $true) -and ($kt.form.rows -gt 0) -and ($kt.form.units -ge 1) -and ($kt.form.sha256.Length -eq 64)
        $sat = $jc.saturation
        $closed = $sat.stop -eq 'closure' -and $sat.remaining -eq 0 -and $sat.pendingDependencies -eq 0 -and
            $sat.scheduled -gt 0 -and $sat.taken -eq $sat.scheduled -and $sat.analysis -eq $sat.revision -and
            $sat.proofKernel -eq $sat.revision -and $sat.projection -eq $sat.revision
        $cleanJsonOk = ($rSatClean.ExitCode -eq 0) -and $closed -and ($sat.incompleteStops.total -eq 0) -and $hasTimings -and $has18Fams -and $has14Obs -and $hasForm
        if (-not $cleanJsonOk) { Write-Host "  [G5-4 debug] rc=$($rSatClean.ExitCode) incTot=$($jc.saturation.incompleteStops.total) tim=$hasTimings fams=$has18Fams famSum=$famSum obs=$has14Obs form=$hasForm" }
    } catch { Write-Host "  [G5-4 debug] parseErr=$($_.Exception.Message)"; $cleanJsonOk = $false }

    $f1e9Src = Join-Path $tmpDir "g5_forall1e9.clef"
    [System.IO.File]::WriteAllText($f1e9Src, @"
module G5Forall1e9
let checkHuge () : int =
    ensure (for i in 0 .. 1000000000 -> i > 0)
    0
[<EntryPoint>]
let main (_argv: string array) : int = checkHuge ()
"@)
    $rSatInc = Invoke-Clef -ArgList @("compile", $f1e9Src, "--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    $incJsonOk = $false
    $incDetail = ""
    try {
        $ji = $rSatInc.Stdout | ConvertFrom-Json
        $ist = $ji.saturation.incompleteStops
        $incDetail = "stop=$($ji.saturation.stop) total=$($ist.total) forall=$($ist.forallUnroll) reasons=$($ist.reasons -join ',')"
        # Zero is a counterexample. Analysis must withhold commitment, with
        # no invented budget stop or time spent unrolling a billion cases.
        $inc = $ji.saturation
        $incJsonOk = $rSatInc.ExitCode -eq 1 -and $ji.ok -eq $false -and $ji.summary.contracts.refuted -eq 1 -and
            $ji.diagnostics.code -contains 'CCS8482' -and $inc.stop -eq 'incomplete' -and $inc.analysis -ne $inc.revision -and
            $inc.proofKernel -eq $inc.revision -and $inc.projection -eq $inc.revision -and $ist.total -eq 0 -and
            $ist.forallUnroll -eq 0 -and $ist.reasons.Count -eq 0
    } catch { $incDetail = "JSON parse error: $($_.Exception.Message)" }

    if ($cleanJsonOk -and $incJsonOk) {
        Pass "G5-4 Spine 0239 writeSaturationJson schema valid (timings, 18 families, 14 ob/pending kinds, FormSoA sha256), closure and refuted quantifier ($incDetail)"
    } else {
        Fail "G5-4 Spine 0239 writeSaturationJson" "cleanOk=$cleanJsonOk incOk=$incJsonOk incDetail=[$incDetail]"
    }

    # -----------------------------------------------------------------------
    # G5-5: Total DiagKind (222+ codes) Exhaustive Native Test
    # -----------------------------------------------------------------------
    if ($resH.ExitCode -eq 0 -and $hRc -eq 0 -and $hOut -match "G5_5=PASS") {
        Pass "G5-5 Total DiagKind exhaustive native verification (100% of all 222 DiagKind constructors map to valid CCS*/CLEF* + non-Broken KernelVerdict/KernelReason)"
    } else {
        Fail "G5-5 Total DiagKind exhaustive test" "compileRc=$($resH.ExitCode) runRc=$hRc out=$($hOut.Trim())"
    }

    # -----------------------------------------------------------------------
    # G5-6: Zero Legacy Disk-Cache Caps + Live >8,192 Cache Round-Trip
    # -----------------------------------------------------------------------
    $srcRoots = @(
        (Join-Path $ws "PHG\src"),
        (Join-Path $ws "clef\src"),
        (Join-Path $ws "Alex\src"),
        (Join-Path $ws "Composer\src")
    )
    $legacyCacheCapHits = $srcRoots | ForEach-Object { Get-ChildItem -Path $_ -Recurse -Filter "*.clef" } | Select-String -Pattern "\bCOND_EDGE_CACHE_CAP\b|\bCC_INC_OBS_CAP\b|\bCC_INC_CTS_CAP\b"
    if ((-not $legacyCacheCapHits -or $legacyCacheCapHits.Count -eq 0) -and $resH.ExitCode -eq 0 -and $hRc -eq 0 -and $hOut -match "G5_6=PASS") {
        Pass "G5-6 Zero legacy disk-cache caps (0 hits across all 4 repos) + live 9,000-edge / 10,000-obs / 10,000-cts unbounded CLEFFNC6 round-trip & inner-cert tamper rejection"
    } else {
        Fail "G5-6 Zero legacy cache caps & >8,192 round-trip" "capHits=$(if ($legacyCacheCapHits) {$legacyCacheCapHits.Count} else {0}) runRc=$hRc out=$($hOut.Trim())"
    }

    Write-Host "=== Gate 5 Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
