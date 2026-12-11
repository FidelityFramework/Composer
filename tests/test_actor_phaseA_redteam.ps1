param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-actors\Composer\.artifacts\clef.exe'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_actor_phaseA_rt_" + [guid]::NewGuid().ToString('N')))
$results = [ordered]@{}
$details = [ordered]@{}

function CheckJson([string]$file) {
    $stdout = & $ClefExe compile $file --check-only --analysis --no-cache --diag-format json 2>&1
    $rc = $LASTEXITCODE
    $raw = ($stdout -join [Environment]::NewLine)
    try {
        $j = $raw | ConvertFrom-Json -ErrorAction Stop
        return @{ ok = [bool]$j.ok; rc = $rc; diagnostics = @($j.diagnostics); raw = $raw }
    } catch {
        return @{ ok = $false; rc = $rc; diagnostics = @(); raw = $raw }
    }
}

function EmitIrJson([string]$file, [string]$mlir, [switch]$WithAnalysis) {
    $argsList = @('compile', $file, '--emit-ir', '--no-cache', '--diag-format', 'json', '-o', $mlir)
    if ($WithAnalysis) { $argsList += '--analysis' }
    $stdout = & $ClefExe @argsList 2>&1
    $rc = $LASTEXITCODE
    $raw = ($stdout -join [Environment]::NewLine)
    if ([string]::IsNullOrWhiteSpace($raw)) {
        return @{ ok = ($rc -eq 0 -and (Test-Path -LiteralPath $mlir)); rc = $rc; diagnostics = @(); raw = $raw }
    }
    try {
        $j = $raw | ConvertFrom-Json -ErrorAction Stop
        return @{ ok = [bool]$j.ok; rc = $rc; diagnostics = @($j.diagnostics); raw = $raw }
    } catch {
        return @{ ok = ($rc -eq 0 -and (Test-Path -LiteralPath $mlir)); rc = $rc; diagnostics = @(); raw = $raw }
    }
}

function Codes($res) {
    if ($res.diagnostics.Count -eq 0) {
        if ($res.ok) { return 'clean' }
        return "raw-fail(rc=$($res.rc))"
    }
    return (($res.diagnostics | ForEach-Object { $_.code } | Sort-Object -Unique) -join ',')
}

function DiagSummary($res) {
    if ($res.diagnostics.Count -eq 0) { return $res.raw.Trim() }
    return (($res.diagnostics | ForEach-Object { "$($_.severity):$($_.code)@$($_.line):$($_.col)[$($_.length)]:$($_.message)" }) -join ' | ')
}

function Record([string]$name, [bool]$pass, [string]$detail) {
    $results.Add($name, $pass)
    $details.Add($name, $detail)
    $tag = if ($pass) { 'GREEN' } else { 'LIFTED' }
    Write-Host "[$tag] $name  $detail"
}

function RunPositiveCheck([string]$name, [string]$src, [string]$infoCode = '') {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $hasInfo = !$infoCode -or @($res.diagnostics | Where-Object { $_.code -ceq $infoCode -and $_.severity -eq 'info' }).Count -gt 0
    $ok = ($hasInfo -and $res.rc -eq 0 -and $res.ok -and $errs.Count -eq 0)
    $msg = if ($ok) { Codes $res } else { "expected clean, got $(Codes $res) :: $(DiagSummary $res)" }
    Record $name $ok $msg
}

function RunNegativeCode([string]$name, [string]$expectedCode, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $hasExpected = @($errs | Where-Object { $_.code -ceq $expectedCode }).Count -gt 0
    $hasWrong = @($errs | Where-Object { $_.code -cne $expectedCode }).Count -gt 0
    $ok = ((!$res.ok) -and $hasExpected -and (!$hasWrong))
    $msg = if ($ok) { "expected $expectedCode, got $(Codes $res)" } else { "expected $expectedCode, got $(Codes $res) :: $(DiagSummary $res)" }
    Record $name $ok $msg
}

# Like `RunNegativeCode`, but additionally requires an `$expectedCode` error anchored at every `line:col` in `$anchors`.
function RunNegativeCodeAt([string]$name, [string]$expectedCode, [string[]]$anchors, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $hits = @($errs | Where-Object { $_.code -ceq $expectedCode } | ForEach-Object { "$($_.line):$($_.col)" })
    $missing = @($anchors | Where-Object { $hits -notcontains $_ })
    $hasWrong = @($errs | Where-Object { $_.code -cne $expectedCode }).Count -gt 0
    $ok = ((!$res.ok) -and $hits.Count -gt 0 -and $missing.Count -eq 0 -and (!$hasWrong))
    $msg = if ($ok) { "expected $expectedCode@$($anchors -join ','), got $(Codes $res)@$($hits -join ',')" } else { "expected $expectedCode@$($anchors -join ','), got $(Codes $res) missing [$($missing -join ',')] :: $(DiagSummary $res)" }
    Record $name $ok $msg
}

# Verifies that `ccTryElideTurnFuel` refuses to elide fuel on a well-typed turn:
# `bakeDContAndActors` (invoked during both --check-only PHG build and --emit-ir) reports CCS0001
# anchored specifically on `turnStrictFuel` (length 14) with zero other errors, and emits no MLIR.
function RunFuelNotElided([string]$name, [string]$src, [switch]$AllowProofError) {
    $file = Join-Path $work "$name.clef"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $ir = EmitIrJson $file $mlir
    $errs = @($ir.diagnostics | Where-Object { $_.severity -eq 'error' })
    $mlirExists = Test-Path -LiteralPath $mlir
    if ($AllowProofError) {
        $hasProofErr = @($errs | Where-Object { $_.code -match '^CCS848[37]$' }).Count -gt 0
        $ok = ((!$ir.ok) -and (-not $mlirExists) -and $hasProofErr)
        $msg = if ($ok) { "rejected before elision ($(Codes $ir))" } else { "UNSOUND FUEL ELISION: ok=$($ir.ok) mlir=$mlirExists codes=$(Codes $ir) :: $(DiagSummary $ir)" }
        Record $name $ok $msg
        return
    }
    $refusedTurn = @($errs | Where-Object { $_.code -ceq 'CCS0001' -and $_.length -eq 14 -and $_.snippet -match 'turnStrictFuel' }).Count -gt 0
    $otherErrs = @($errs | Where-Object { -not ($_.code -ceq 'CCS0001' -and $_.length -eq 14 -and $_.snippet -match 'turnStrictFuel') }).Count -gt 0
    $ok = ((!$ir.ok) -and (-not $mlirExists) -and $refusedTurn -and (-not $otherErrs))
    $msg = if ($ok) { "fuel check retained (CCS0001@turnStrictFuel, no MLIR emitted)" } else { "UNSOUND FUEL ELISION or wrong error: ok=$($ir.ok) mlir=$mlirExists codes=$(Codes $ir) :: $(DiagSummary $ir)" }
    Record $name $ok $msg
}

function RunNativeAndCleanMlir([string]$name, [string]$src, [string]$expectedStdout) {
    $file = Join-Path $work "$name.clef"
    $exe  = Join-Path $work "$name.exe"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $chk = CheckJson $file
    $chkErrs = @($chk.diagnostics | Where-Object { $_.severity -eq 'error' })
    if (-not ($chk.ok -and $chkErrs.Count -eq 0)) {
        Record $name $false "check-only failed: $(Codes $chk) :: $(DiagSummary $chk)"
        return
    }
    $irRes = EmitIrJson $file $mlir
    if (-not (Test-Path -LiteralPath $mlir) -or $irRes.rc -ne 0) {
        Record $name $false "emit-ir failed (rc=$($irRes.rc)): $(DiagSummary $irRes)"
        return
    }
    $irText = [IO.File]::ReadAllText($mlir)
    if ($irText -match 'unrealized_conversion_cast|__do_-1') {
        Record $name $false "dirty MLIR: found unrealized_conversion_cast or __do_-1"
        return
    }
    $cOut = & $ClefExe compile $file --no-cache -o $exe 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe)) {
        Record $name $false "native compile failed (rc=$LASTEXITCODE): $(($cOut | Select-Object -First 4) -join ' | ')"
        return
    }
    $runOut = (& $exe 2>&1) -join "`n"
    $runRc = $LASTEXITCODE
    $ok = ($runRc -eq 0) -and ($runOut.Trim() -eq $expectedStdout.Trim())
    Record $name $ok "rc=$runRc stdout='$($runOut.Trim())' (expected '$($expectedStdout.Trim())'), MLIR clean"
}

try {
    # =====================================================================
    # 1. RT_A01 - RT_A04: Fuel Elision (ccTryElideTurnFuel) Attacks
    # =====================================================================

    # RT_A01: Transitive 3-hop helper loop (turn -> h1 -> h2 -> loop) MUST NOT elide fuel
    RunFuelNotElided 'RT_A01_FuelElision_Transitive3HopLoop' @'
module RtA01
open Clef.Core.Actors

let h2 (n: int) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < 5 do
        invariant (0 <= i && i <= 5)
        decreases (5 - i)
        acc <- acc + n
        i <- i + 1
    acc

let h1 (x: int) : int = h2 (x + 1)

let run () : Result<int, RpcFault> =
    Actor.turnStrictFuel 100 (fun () -> h1 3)
'@

    # RT_A02: Indirect closure / lambda call looping inside Actor.turnStrictFuel MUST NOT elide fuel
    RunFuelNotElided 'RT_A02_FuelElision_IndirectClosureLoop' @'
module RtA02
open Clef.Core.Actors

let runWithCallback (cb: unit -> int) : Result<int, RpcFault> =
    Actor.turnStrictFuel 100 (fun () -> cb ())

let caller () : Result<int, RpcFault> =
    let work : unit -> int = fun () ->
        let mutable i = 0
        while i < 4 do
            invariant (0 <= i && i <= 4)
            decreases (4 - i)
            i <- i + 1
        i
    runWithCallback work
'@

    # RT_A03a: Mutable loop bound reassigned before loop MUST NOT elide fuel
    RunFuelNotElided 'RT_A03a_FuelElision_ReassignedCounterBeforeLoop' @'
module RtA03a
open Clef.Core.Actors

let run () : Result<int, RpcFault> =
    Actor.turnStrictFuel 10 (fun () ->
        let mutable limit = 2
        limit <- 100
        let mutable i = 0
        while i < limit do
            invariant (0 <= i && i <= limit)
            decreases (limit - i)
            i <- i + 1
        i)
'@

    # RT_A03b: Counted while loop whose trip count (100) exceeds turnStrictFuel budget (8) MUST NOT elide fuel
    RunFuelNotElided 'RT_A03b_FuelElision_TripCountExceedsBudget' @'
module RtA03b
open Clef.Core.Actors

let run () : Result<int, RpcFault> =
    Actor.turnStrictFuel 8 (fun () ->
        let mutable i = 0
        while i < 100 do
            invariant (0 <= i && i <= 100)
            decreases (100 - i)
            i <- i + 1
        i)
'@

    # RT_A04: Positive control - counted while loop (10 iterations) inside turnStrictFuel 100 compiles to native .exe with clean MLIR
    RunNativeAndCleanMlir 'RT_A04_FuelElision_PositiveBoundedWhileNative' @'
module RtA04
open Clef.Core.Actors

[<EntryPoint>]
let main (_args: array<string>) : int =
    match Actor.turnStrictFuel 100 (fun () ->
        let mutable sum = 0
        let mutable i = 0
        while i < 10 do
            invariant (0 <= i && i <= 10)
            decreases (10 - i)
            sum <- sum + i
            i <- i + 1
        sum) with
    | Ok v ->
        Console.writeln (Format.int v)
        0
    | Error _ -> 1
'@ '45'

    # =====================================================================
    # 2. RT_A05 - RT_A07: Interprocedural CCS8361 & CCS8362/CCS8363 RPC Attacks
    # =====================================================================

    # RT_A05: 3-hop Actor.self () forwarded through helper chain into Actor.postAndReply -> CCS8361
    RunNegativeCode 'RT_A05_Interprocedural3HopSelfWait_CCS8361' 'CCS8361' @'
module RtA05
open Clef.Core.Actors

let hop3 (t: ActorRef<int>) (req: int) : Result<int, RpcFault> =
    Actor.postAndReply t req

let hop2 (t: ActorRef<int>) (req: int) : Result<int, RpcFault> =
    hop3 t req

let hop1 (t: ActorRef<int>) (req: int) : Result<int, RpcFault> =
    hop2 t req

let handle (req: int) : Result<int, RpcFault> =
    let me : ActorRef<int> = Actor.self ()
    hop1 me req
'@

    # RT_A06a: Computed zero timeout ((5 - 5) * 1<ms>) on postAndReplySupervised -> CCS8363
    RunNegativeCode 'RT_A06a_ComputedZeroTimeoutSupervised_CCS8363' 'CCS8363' @'
module RtA06a
open Clef.Core.Actors
open Clef.Core.SI

let call (target: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReplySupervised ((5 - 5) * 1<ms>) target 1
'@

    # RT_A06b: Negative timeout on tryPostAndReplyOwned -> CCS8363
    RunNegativeCode 'RT_A06b_NegativeTimeoutOwned_CCS8363' 'CCS8363' @'
module RtA06b
open Clef.Core.Actors
open Clef.Core.SI

let call (target: ActorRef<int>) : Result<int, RpcOwnedFault<int>> =
    Actor.tryPostAndReplyOwned (-5<ms>) target 7
'@

    # RT_A07a: Unbounded parameter priority without require -> CCS8362
    RunNegativeCode 'RT_A07a_UnboundedPriority_CCS8362' 'CCS8362' @'
module RtA07a
open Clef.Core.Actors

let call (p: int) (target: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReplyWithPriority p target 7
'@

    # RT_A07b: Positive control - parameter priority bounded by require (p >= 1) -> clean
    RunPositiveCheck 'RT_A07b_ProvedPriorityRequire_Clean' @'
module RtA07b
open Clef.Core.Actors

let call (p: int) (target: ActorRef<int>) : Result<int, RpcFault> =
    require (p >= 1)
    Actor.postAndReplyWithPriority p target 7
'@

    # =====================================================================
    # 3. RT_A08 - RT_A11: Hardened DCont VC Attacks (CCS8364 - CCS8367)
    # =====================================================================

    # RT_A08a: VC-STATE negative state (-1) -> CCS8364
    RunNegativeCode 'RT_A08a_VcStateNegative_CCS8364' 'CCS8364' @'
module RtA08a
open Clef.Core.Actors

let bad () = DCont.checkStateRange 2 (-1)
'@

    # RT_A08b: VC-STATE state above cuts + 1 (4 for cuts=2) -> CCS8364
    RunNegativeCode 'RT_A08b_VcStateAboveMax_CCS8364' 'CCS8364' @'
module RtA08b
open Clef.Core.Actors

let bad () = DCont.checkStateRange 2 4
'@

    # RT_A08c: Positive control - VC-STATE exact boundaries 0 and 3 (for cuts=2) -> clean
    RunPositiveCheck 'RT_A08c_VcStateBoundaries_Clean' @'
module RtA08c
open Clef.Core.Actors

let good () =
    let lo = DCont.checkStateRange 2 0
    let hi = DCont.checkStateRange 2 3
    lo + hi
'@

    # RT_A09a: VC-ONE double resume inside while loop (via let binding) -> CCS8365
    RunNegativeCode 'RT_A09a_VcOneResumeInWhileLoop_Let_CCS8365' 'CCS8365' @'
module RtA09a
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let mutable k = 0
    while k < 2 do
        let _ = DCont.resume f k
        k <- k + 1
    k
'@

    # RT_A09b: VC-ONE double resume inside while loop (on RHS of AssignVar `acc <- ...`) -> CCS8365
    RunNegativeCode 'RT_A09b_VcOneResumeInWhileLoop_AssignRhs_CCS8365' 'CCS8365' @'
module RtA09b
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let mutable acc = 0
    let mutable k = 0
    while k < 2 do
        acc <- acc + DCont.resume f k
        k <- k + 1
    acc
'@

    # RT_A09c: VC-ONE resume in branch then again sequentially -> CCS8365
    RunNegativeCode 'RT_A09c_VcOneResumeBranchThenSeq_CCS8365' 'CCS8365' @'
module RtA09c
open Clef.Core.Actors

let bad (flag: bool) =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let a = if flag then DCont.resume f 1 else 0
    a + DCont.resume f 2
'@

    # RT_A09d: Positive control - resuming cloneFrame copy once each -> clean
    RunPositiveCheck 'RT_A09d_VcOneCloneThenResumeEach_Clean' @'
module RtA09d
open Clef.Core.Actors

let good () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let c = DCont.cloneFrame f
    DCont.resume f 10 + DCont.resume c 20
'@

    # RT_A10a: VC-MULTI cloning frame capturing View<int> -> CCS8366
    RunNegativeCode 'RT_A10a_VcMultiViewCapture_CCS8366' 'CCS8366' @'
module RtA10a
open Clef.Core.Actors

let bad (v: View<int>) =
    let f = DCont.frame 1 (fun i ->
        let x = DCont.suspend 1 i
        let _ = v
        x)
    DCont.cloneFrame f
'@

    # RT_A10b: VC-MULTI cloning frame capturing ReplyToken<int> -> CCS8366
    RunNegativeCode 'RT_A10b_VcMultiReplyTokenCapture_CCS8366' 'CCS8366' @'
module RtA10b
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun i ->
        let x = DCont.suspend 1 i
        ReplyToken.reply tok x
        x)
    DCont.cloneFrame f
'@

    # RT_A10c: VC-MULTI cloning frame capturing IncarnationToken -> CCS8366
    RunNegativeCode 'RT_A10c_VcMultiIncarnationTokenCapture_CCS8366' 'CCS8366' @'
module RtA10c
open Clef.Core.Actors

let bad (inc: IncarnationToken) =
    let f = DCont.frame 1 (fun i ->
        let x = DCont.suspend 1 i
        let _ = inc
        x)
    DCont.cloneFrame f
'@

    # RT_A10d: VC-MULTI cloning frame calling Actor.tell inside frame -> CCS8366
    RunNegativeCode 'RT_A10d_VcMultiActorTellInsideFrame_CCS8366' 'CCS8366' @'
module RtA10d
open Clef.Core.Actors

let bad (target: ActorRef<int>) =
    let f = DCont.frame 1 (fun i ->
        let x = DCont.suspend 1 i
        let _ = Actor.tell target x
        x)
    DCont.cloneFrame f
'@

    # RT_A11a: VC-ABORT-DROP overlapping region/ledger (5, 5) -> CCS8367
    RunNegativeCode 'RT_A11a_VcAbortDropOverlap_CCS8367' 'CCS8367' @'
module RtA11a
open Clef.Core.Actors

let bad () = DCont.registerAbortDrop 5 5
'@

    # RT_A11b: VC-ABORT-DROP negative region (-1, 2) -> CCS8367
    RunNegativeCode 'RT_A11b_VcAbortDropNegative_CCS8367' 'CCS8367' @'
module RtA11b
open Clef.Core.Actors

let bad () = DCont.registerAbortDrop (-1) 2
'@

    # =====================================================================
    # 4. RT_A12 - RT_A15: ReplyToken Linearity (CCS8368/CCS8369) & CCS8370/CCS8371
    # =====================================================================

    # RT_A12: ReplyToken consumed in then branch, omitted in else branch -> CCS8368
    RunNegativeCode 'RT_A12_ReplyTokenOmittedElse_CCS8368' 'CCS8368' @'
module RtA12
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) (flag: bool) =
    if flag then ReplyToken.reply tok 1
    else ()
'@

    # RT_A13a: ReplyToken consumed twice sequentially -> CCS8369
    RunNegativeCode 'RT_A13a_ReplyTokenDoubleSeq_CCS8369' 'CCS8369' @'
module RtA13a
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    ReplyToken.reply tok 1
    ReplyToken.reply tok 2
'@

    # RT_A13b: ReplyToken consumed inside while loop -> CCS8369
    RunNegativeCode 'RT_A13b_ReplyTokenInWhileLoop_CCS8369' 'CCS8369' @'
module RtA13b
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let mutable k = 0
    while k < 2 do
        invariant (0 <= k && k <= 2)
        decreases (2 - k)
        ReplyToken.reply tok k
        k <- k + 1
'@

    # RT_A14a: Prospero.checkGenWrap 30 2000000000 1000<ms> (2^30 = 1,073,741,824 < 2,000,000,000) -> CCS8370
    RunNegativeCode 'RT_A14a_GenWrap64BitEdge_CCS8370' 'CCS8370' @'
module RtA14a
open Clef.Core.Actors
open Clef.Core.SI

let bad () = Prospero.checkGenWrap 30 2000000000 1000<ms>
'@

    # RT_A14b: Positive control - Prospero.checkGenWrap 40 10 1000<ms> -> clean
    RunPositiveCheck 'RT_A14b_GenWrapSafe40Bit_Clean' @'
module RtA14b
open Clef.Core.Actors
open Clef.Core.SI

let good () = Prospero.checkGenWrap 40 10 1000<ms>
'@

    # RT_A15a: Prospero.transferForeignHandle -> CCS8371
    RunNegativeCode 'RT_A15a_TransferForeignHandle_CCS8371' 'CCS8371' @'
module RtA15a
open Clef.Core.Actors

let bad (target: ActorRef<int>) = Prospero.transferForeignHandle 9 target
'@

    # RT_A15b: Sending CHandle via Actor.tell -> CCS8371
    RunNegativeCode 'RT_A15b_SendCHandleViaTell_CCS8371' 'CCS8371' @'
module RtA15b
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<CHandle>) (h: CHandle) : Result<unit, RpcFault> =
    Actor.tell target h
'@

    # =====================================================================
    # 5. RT_A16 - RT_A19: Opaque FFI Fuel, Quiescence, Stale Token, Contention
    # =====================================================================

    # RT_A16: Transitive opaque [<FidelityExtern>] called via helper inside Actor.turnStrictFuel -> CCS8372
    RunNegativeCode 'RT_A16_TransitiveOpaqueFfiFuel_CCS8372' 'CCS8372' @'
module RtA16
open Clef.Core.Actors

[<FidelityExtern("c", "getchar", Ret = Sint32)>]
val readChar () : int

let helper () : int = readChar ()

let bad () = Actor.turnStrictFuel 8 (fun () -> helper ())
'@

    # RT_A17a: Prospero.resetFrame QuiescedNow 1 (teardownCount > 0) -> CCS8373
    RunNegativeCode 'RT_A17a_QuiescedNonZeroTeardown_CCS8373' 'CCS8373' @'
module RtA17a
open Clef.Core.Actors

let bad () : SlotState = Prospero.resetFrame QuiescedNow 1
'@

    # RT_A17b: Prospero.resetFrame CancelPending 0 (no drain) -> CCS8373
    RunNegativeCode 'RT_A17b_CancelPendingNoDrain_CCS8373' 'CCS8373' @'
module RtA17b
open Clef.Core.Actors

let bad () : SlotState = Prospero.resetFrame CancelPending 0
'@

    # RT_A18: Prospero.retireToken tok; Actor.sendWithToken tok 1 -> CCS8374
    RunNegativeCode 'RT_A18_RetiredTokenSend_CCS8374' 'CCS8374' @'
module RtA18
open Clef.Core.Actors

let bad (tok: IncarnationToken) =
    Prospero.retireToken tok
    Actor.sendWithToken tok 1
'@

    # RT_A19: Prospero.dispatchControlViaMailbox 16 EvtRestart -> CCS8375
    RunNegativeCode 'RT_A19_ControlViaMailbox_CCS8375' 'CCS8375' @'
module RtA19
open Clef.Core.Actors

let bad () = Prospero.dispatchControlViaMailbox 16 EvtRestart
'@

    # =====================================================================
    # 6. RT_A20 - RT_A22: Cross-Feature Interactions (CCS8503, CCS8530, Native+MLIR)
    # =====================================================================

    # RT_A20a: Constructed Option<WaitClass> inside match 'T with -> CCS8503
    RunNegativeCode 'RT_A20a_OptionWaitClassTypeMatch_CCS8503' 'CCS8503' @'
module RtA20a
open Clef.Core.Actors

let classify<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | Option<WaitClass> -> 1
    | _ -> 0
'@

    # RT_A20b: RoutingKind (SelfReferencePassed) inside match 'T with -> CCS8503
    RunNegativeCode 'RT_A20b_RoutingKindSelfRefTypeMatch_CCS8503' 'CCS8503' @'
module RtA20b
open Clef.Core.Actors

let classify<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | SelfReferencePassed -> 1
    | _ -> 0
'@

    # RT_A21: Lazy Pass-2 generic ActorRef<string> in Array.zeroCreate 4 (never mentioned in top-level signatures!) -> CCS8530
    RunNegativeCode 'RT_A21_LazyPass2ActorRefStringZeroCreate_CCS8530' 'CCS8530' @'
module RtA21
open Clef.Core.Actors

let bad () : int =
    let xs : array<ActorRef<string>> = Array.zeroCreate 4
    xs.Length
'@

    # RT_A22a: Positive native compilation of combined DCont + Actor.turnStrictFuel + Prospero.resetFrame QuiescedNow 0 + clean MLIR
    RunNativeAndCleanMlir 'RT_A22a_CombinedDContTurnFuelResetNativeAndCleanMlir' @'
module RtA22a
open Clef.Core.Actors

[<EntryPoint>]
let main (_args: array<string>) : int =
    let f = DCont.frame 1 (fun x -> DCont.suspend 1 (x * 3))
    let c = DCont.cloneFrame f
    let r1 = DCont.resume f 5
    let r2 = DCont.resume c 7
    let turnRes =
        Actor.turnStrictFuel 50 (fun () ->
            let mutable acc = 0
            let mutable k = 0
            while k < 4 do
                invariant (0 <= k && k <= 4)
                decreases (4 - k)
                acc <- acc + k
                k <- k + 1
            acc)
    let st = Prospero.resetFrame QuiescedNow 0
    let stCode =
        match st with
        | SlotDown -> 100
        | _ -> 0
    match turnRes with
    | Ok tv ->
        Console.writeln (Format.int (r1 + r2 + tv + stCode))
        0
    | Error _ -> 1
'@ '142'

    # RT_A22b: Pure DCont.frame lambda param `i` with unrelated `let mutable i = 0` in another lambda must NOT false-positive CCS8366
    RunPositiveCheck 'RT_A22b_PureDContCloneUnrelatedMutableSameName_Clean' @'
module RtA22b
open Clef.Core.Actors

let good () : int =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (i * 3))
    let c = DCont.cloneFrame f
    let r1 = DCont.resume f 5
    let r2 = DCont.resume c 7
    let _ =
        Actor.turnStrictFuel 50 (fun () ->
            let mutable i = 0
            while i < 4 do
                invariant (0 <= i && i <= 4)
                decreases (4 - i)
                i <- i + 1
            i)
    r1 + r2
'@

    # =====================================================================
    # 7. RT_A23 - RT_A31: Deep Adversarial Bypass Probes
    # =====================================================================

    # RT_A23: Local alias of Actor.self () passed to Actor.postAndReply -> must still fire CCS8361
    RunNegativeCode 'RT_A23_SelfWaitLocalAliasBypass_CCS8361' 'CCS8361' @'
module RtA23
open Clef.Core.Actors

let handle (req: int) : Result<int, RpcFault> =
    let s1 : ActorRef<int> = Actor.self ()
    let s2 = s1
    Actor.postAndReply s2 req
'@

    # RT_A24: VC-ONE local alias of single-shot DCont frame resumed twice -> must still fire CCS8365
    RunNegativeCode 'RT_A24_VcOneFrameAliasDoubleResume_CCS8365' 'CCS8365' @'
module RtA24
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let g = f
    let a = DCont.resume f 1
    a + DCont.resume g 2
'@

    # RT_A25: VC-MULTI cloning frame capturing local alias of View<int> -> must still fire CCS8366
    RunNegativeCode 'RT_A25_VcMultiAliasedViewCapture_CCS8366' 'CCS8366' @'
module RtA25
open Clef.Core.Actors

let bad (v: View<int>) =
    let alias = v
    let f = DCont.frame 1 (fun i ->
        let x = DCont.suspend 1 i
        let _ = alias
        x)
    DCont.cloneFrame f
'@

    # RT_A26: ReplyToken dropped via local binding without ReplyToken.reply -> must still fire CCS8368
    RunNegativeCode 'RT_A26_ReplyTokenSilentDropViaLet_CCS8368' 'CCS8368' @'
module RtA26
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let _ = tok
    ()
'@

    # RT_A27: IncarnationToken retired then sent through local alias -> must still fire CCS8374
    RunNegativeCode 'RT_A27_RetiredTokenAliasSend_CCS8374' 'CCS8374' @'
module RtA27
open Clef.Core.Actors

let bad (tok: IncarnationToken) =
    let alias = tok
    Prospero.retireToken tok
    Actor.sendWithToken alias 1
'@

    # RT_A28: Bogus non-decreasing `decreases 1` loop inside turnStrictFuel WITHOUT --analysis MUST NOT elide fuel
    RunFuelNotElided 'RT_A28_FuelElision_FalseDecreasesNoAnalysis' @'
module RtA28
open Clef.Core.Actors

let bad () : Result<int, RpcFault> =
    Actor.turnStrictFuel 10 (fun () ->
        let mutable i = 0
        while i < 100 do
            invariant (0 <= i)
            decreases 1
            i <- i + 1
        i)
'@ -AllowProofError

    # RT_A29: AssignVar RHS blindness - opaque FFI call on RHS of `x <- readChar ()` inside turnStrictFuel -> must fire CCS8372
    RunNegativeCode 'RT_A29_AssignRhsOpaqueFfiBypass_CCS8372' 'CCS8372' @'
module RtA29
open Clef.Core.Actors

[<FidelityExtern("c", "getchar", Ret = Sint32)>]
val readChar () : int

let bad () : Result<int, RpcFault> =
    Actor.turnStrictFuel 8 (fun () ->
        let mutable x = 0
        x <- readChar ()
        x)
'@

    # RT_A30: AssignVar RHS blindness - 1000-iteration helper loop called on RHS of `x <- hLoop ()` inside turnStrictFuel 2 MUST NOT elide fuel
    RunFuelNotElided 'RT_A30_AssignRhsFuelElisionLoopBypass' @'
module RtA30
open Clef.Core.Actors

let hLoop () : int =
    let mutable i = 0
    while i < 1000 do
        invariant (0 <= i && i <= 1000)
        decreases (1000 - i)
        i <- i + 1
    i

let bad () : Result<int, RpcFault> =
    Actor.turnStrictFuel 2 (fun () ->
        let mutable x = 0
        x <- hLoop ()
        x)
'@

    # RT_A31: AssignVar RHS blindness - self-wait RPC on RHS of `r <- Actor.postAndReply (Actor.self ()) 1` -> must fire CCS8361
    RunNegativeCode 'RT_A31_AssignRhsSelfWaitBypass_CCS8361' 'CCS8361' @'
module RtA31
open Clef.Core.Actors

let bad () : Result<int, RpcFault> =
    let mutable r : Result<int, RpcFault> = Ok 0
    r <- Actor.postAndReply (Actor.self ()) 1
    r
'@

    # =====================================================================
    # 8. RT_A32 - RT_A35: Round-2 Red-Team Structural Reproducers
    # =====================================================================

    # RT_A32a: ReplyToken silently dropped through `ignore tok` -> must fire CCS8368
    RunNegativeCode 'RT_A32a_ReplyTokenIgnoreDrop_CCS8368' 'CCS8368' @'
module RtA32a
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    ignore tok
'@

    # RT_A32b: ReplyToken dropped through a local alias passed to `ignore` -> must fire CCS8368
    RunNegativeCode 'RT_A32b_ReplyTokenAliasIgnoreDrop_CCS8368' 'CCS8368' @'
module RtA32b
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let a = tok
    ignore a
'@

    # RT_A32c: ReplyToken dropped through an unconstrained generic helper `dropAny<'T>` -> must fire CCS8368
    RunNegativeCode 'RT_A32c_ReplyTokenGenericDropAny_CCS8368' 'CCS8368' @'
module RtA32c
open Clef.Core.Actors

let dropAny<'T> (x: 'T) = ()

let bad (tok: ReplyToken<int>) =
    dropAny tok
'@

    # RT_A32d: Positive control - alias handed to a callee whose parameter is a checked ReplyToken -> clean
    RunPositiveCheck 'RT_A32d_ReplyTokenAliasHandoffToLinearCallee_Clean' @'
module RtA32d
open Clef.Core.Actors

let finish (tok: ReplyToken<int>) (v: int) =
    ReplyToken.reply tok v

let good (tok: ReplyToken<int>) =
    let a = tok
    finish a 3
'@

    # RT_A33: Nested `let f = 99` shadow before `let f = DCont.frame ...; cloneFrame f` -> clean (no CCS8366 FP)
    RunPositiveCheck 'RT_A33_NestedShadowBeforeFrameClone_Clean' @'
module RtA33
open Clef.Core.Actors

let good (flag: bool) =
    let r =
        if flag then
            let f = 99
            f
        else 0
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (i + r))
    DCont.cloneFrame f
'@

    # RT_A34: Sibling `let s = other` shadow before `let s = Actor.self (); Actor.postAndReply s _` -> must fire CCS8361
    RunNegativeCode 'RT_A34_SiblingShadowSelfWaitBypass_CCS8361' 'CCS8361' @'
module RtA34
open Clef.Core.Actors

let bad (other: ActorRef<int>) (flag: bool) : Result<int, RpcFault> =
    let r =
        if flag then
            let s = other
            0
        else 1
    let s : ActorRef<int> = Actor.self ()
    Actor.postAndReply s r
'@

    # RT_A35a: Foreign CHandle parameter sent through a local alias via Actor.tell -> must fire CCS8371
    RunNegativeCode 'RT_A35a_AliasedCHandleTell_CCS8371' 'CCS8371' @'
module RtA35a
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<CHandle>) (h: CHandle) : Result<unit, RpcFault> =
    let alias = h
    Actor.tell target alias
'@

    # RT_A35b: Locally constructed `let h : CHandle = { Raw = 1 }` sent via Actor.tell -> must fire CCS8371
    RunNegativeCode 'RT_A35b_LocalCHandleTell_CCS8371' 'CCS8371' @'
module RtA35b
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<CHandle>) : Result<unit, RpcFault> =
    let h : CHandle = { Raw = 1 }
    Actor.tell target h
'@

    # =====================================================================
    # 8. RT_A36 - RT_A39: Round-3 structural probes (R3-BUG-01..04)
    # =====================================================================

    # RT_A36a: R3-BUG-01 FP - `match` arm `Some t` shadows outer `let t`; retiring the arm's `t` must not taint outer `t` -> clean
    RunPositiveCheck 'RT_A36a_MatchArmShadowRetire_Clean' @'
module RtA36a
open Clef.Core.Actors

let good (tok1: IncarnationToken) (tok2: IncarnationToken) =
    let t = tok1
    let r =
        match Some tok2 with
        | Some t ->
            Prospero.retireToken t
            0
        | None -> 1
    Actor.sendWithToken t 1
'@

    # RT_A36b: R3-BUG-01 FN - `match b with | TokBox tok` shadows parameter `tok`; outer `tok` (6:10) and `tok2` (6:33) both outstanding -> CCS8368 on each
    RunNegativeCodeAt 'RT_A36b_MatchArmShadowReply_CCS8368' 'CCS8368' @('6:10', '6:33') @'
module RtA36b
open Clef.Core.Actors

type TokBox = TokBox of ReplyToken<int>

let bad (tok: ReplyToken<int>) (tok2: ReplyToken<int>) =
    let b = TokBox tok2
    match b with
    | TokBox tok -> ReplyToken.reply tok 1
'@

    # RT_A37a: R3-BUG-02 - ReplyToken consumed only inside a never-invoked closure -> CCS8368
    RunNegativeCode 'RT_A37a_ReplyTokenUncalledClosure_CCS8368' 'CCS8368' @'
module RtA37a
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let _neverCalled = fun () -> ReplyToken.reply tok 1
    ()
'@

    # RT_A37b: R3-BUG-02 - ReplyToken consumed inside a closure invoked twice -> CCS8369
    RunNegativeCode 'RT_A37b_ReplyTokenClosureCalledTwice_CCS8369' 'CCS8369' @'
module RtA37b
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let g = fun () -> ReplyToken.reply tok 1
    g ()
    g ()
'@

    # RT_A37c: R3-BUG-02 - single-shot DCont frame resumed inside a closure invoked twice -> CCS8365
    RunNegativeCode 'RT_A37c_FrameResumeClosureCalledTwice_CCS8365' 'CCS8365' @'
module RtA37c
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let g = fun () -> DCont.resume f 1
    g () + g ()
'@

    # RT_A38a: R3-BUG-03 - CHandle wrapped in Option sent via Actor.tell -> CCS8371
    RunNegativeCode 'RT_A38a_OptionCHandleTell_CCS8371' 'CCS8371' @'
module RtA38a
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<CHandle option>) (h: CHandle) : Result<unit, RpcFault> =
    Actor.tell target (Some h)
'@

    # RT_A38b: R3-BUG-03 - CHandle wrapped in a user DU case sent via Actor.tell -> CCS8371
    RunNegativeCode 'RT_A38b_DuWrapCHandleTell_CCS8371' 'CCS8371' @'
module RtA38b
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

type HandleMsg =
    | Wrap of CHandle
    | Empty

let bad (target: ActorRef<HandleMsg>) (h: CHandle) : Result<unit, RpcFault> =
    Actor.tell target (Wrap h)
'@

    # RT_A38c: R3-BUG-03 - CHandle inside an array literal sent via Actor.tell -> CCS8371
    RunNegativeCode 'RT_A38c_ArrayCHandleTell_CCS8371' 'CCS8371' @'
module RtA38c
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<CHandle array>) (h: CHandle) : Result<unit, RpcFault> =
    Actor.tell target [ h ]
'@

    # RT_A39a: R3-BUG-04 - ReplyToken aliased through a `LetTup` destructure, replied through both -> CCS8369
    RunNegativeCode 'RT_A39a_LetTupReplyTokenAlias_CCS8369' 'CCS8369' @'
module RtA39a
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let (a, _) = (tok, 1)
    ReplyToken.reply a 1
    ReplyToken.reply tok 2
'@

    # RT_A39b: R3-BUG-04 - single-shot frame aliased through `LetTup`, resumed through both -> CCS8365
    RunNegativeCode 'RT_A39b_LetTupFrameAlias_CCS8365' 'CCS8365' @'
module RtA39b
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let (g, _) = (f, 0)
    DCont.resume f 1 + DCont.resume g 2
'@

    # RT_A39c: R3-BUG-04 - Actor.self () aliased through `LetTup` then postAndReply -> CCS8361
    RunNegativeCode 'RT_A39c_LetTupSelfWaitAlias_CCS8361' 'CCS8361' @'
module RtA39c
open Clef.Core.Actors

let handle (req: int) : Result<int, RpcFault> =
    let s : ActorRef<int> = Actor.self ()
    let (s2, _) = (s, 0)
    Actor.postAndReply s2 req
'@

    # RT_A39d: R3-BUG-04 - token retired through `LetTup` alias then sent through original -> CCS8374
    RunNegativeCode 'RT_A39d_LetTupRetiredTokenSend_CCS8374' 'CCS8374' @'
module RtA39d
open Clef.Core.Actors

let bad (tok: IncarnationToken) =
    let (a, _) = (tok, 0)
    Prospero.retireToken a
    Actor.sendWithToken tok 1
'@

    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    $lifted = $total - $green
    Write-Host "`nPhase A Red-Team Summary: $green/$total GREEN ($lifted LIFTED)"
    if ($green -ne $total) { exit 1 }
    exit 0
} finally {
    $workPath = [IO.Path]::GetFullPath($work.FullName)
    if ([IO.Path]::GetDirectoryName($workPath) -eq $tempParent -and $work.Name -match '^clef_actor_phaseA_rt_[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $workPath -Recurse -Force -ErrorAction SilentlyContinue
    }
}
