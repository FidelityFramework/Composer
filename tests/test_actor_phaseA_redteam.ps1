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

# Like `RunNegativeCode`, but requires every code in `$expectedCodes` among the errors and no error with any other code.
function RunNegativeCodes([string]$name, [string[]]$expectedCodes, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $errCodes = @($errs | ForEach-Object { $_.code })
    $missing = @($expectedCodes | Where-Object { $errCodes -cnotcontains $_ })
    $hasWrong = @($errs | Where-Object { $expectedCodes -cnotcontains $_.code }).Count -gt 0
    $ok = ((!$res.ok) -and $missing.Count -eq 0 -and (!$hasWrong))
    $msg = if ($ok) { "expected $($expectedCodes -join '+'), got $(Codes $res)" } else { "expected $($expectedCodes -join '+'), got $(Codes $res) missing [$($missing -join ',')] :: $(DiagSummary $res)" }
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

    # RT_A01: Transitive 3-hop helper loop (turn -> h1 -> h2 -> loop) keeps its fuel check: its 5 iterations fit a
    # budget of 100 or 5, and fault with RpcBudgetFault on a budget of 4
    RunNativeAndCleanMlir 'RT_A01_FuelElision_Transitive3HopLoop' @'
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

let runWith (budget: int) : Result<int, RpcFault> =
    Actor.turnStrictFuel budget (fun () -> h1 3)

let show (r: Result<int, RpcFault>) : unit =
    match r with
    | Ok v -> Console.write (Format.int v)
    | Error RpcBudgetFault -> Console.write "BudgetFault"
    | Error _ -> Console.write "other"

[<EntryPoint>]
let main (_args: array<string>) : int =
    show (run ())
    Console.write ","
    show (runWith 5)
    Console.write ","
    show (runWith 4)
    0
'@ '20,20,BudgetFault'

    # RT_A02: Indirect closure / callback parameter inside Actor.turnStrictFuel is rejected directly with CCS8372 (MA1-07)
    RunNegativeCode 'RT_A02_FuelElision_IndirectClosureLoop' 'CCS8372' @'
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

    # RT_A03a: Mutable loop bound reassigned before loop keeps its fuel check: 100 iterations fault on a budget of 10
    RunNativeAndCleanMlir 'RT_A03a_FuelElision_ReassignedCounterBeforeLoop' @'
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

[<EntryPoint>]
let main (_args: array<string>) : int =
    match run () with
    | Ok v -> Console.write (Format.int v)
    | Error RpcBudgetFault -> Console.write "BudgetFault"
    | Error _ -> Console.write "other"
    0
'@ 'BudgetFault'

    # RT_A03b: Counted while loop whose trip count (100) exceeds its turnStrictFuel budget (8) faults at run time
    RunNativeAndCleanMlir 'RT_A03b_FuelElision_TripCountExceedsBudget' @'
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

[<EntryPoint>]
let main (_args: array<string>) : int =
    match run () with
    | Ok v -> Console.write (Format.int v)
    | Error RpcBudgetFault -> Console.write "BudgetFault"
    | Error _ -> Console.write "other"
    0
'@ 'BudgetFault'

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
    # 2. RT_A05 - RT_A07: Interprocedural CLEF7009 & CLEF7009/CLEF7045 RPC Attacks
    # =====================================================================

    # RT_A05: 3-hop Actor.self () forwarded through helper chain into Actor.postAndReply -> CLEF7009
    RunNegativeCode 'RT_A05_Interprocedural3HopSelfWait_CLEF7009' 'CLEF7009' @'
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

    # RT_A06a: Computed zero timeout ((5 - 5) * 1<ms>) on postAndReplySupervised -> CLEF7045
    RunNegativeCode 'RT_A06a_ComputedZeroTimeoutSupervised_CLEF7045' 'CLEF7045' @'
module RtA06a
open Clef.Core.Actors
open Clef.Core.SI

let call (target: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReplySupervised ((5 - 5) * 1<ms>) target 1
'@

    # RT_A06b: Negative timeout on tryPostAndReplyOwned -> CLEF7045
    RunNegativeCode 'RT_A06b_NegativeTimeoutOwned_CLEF7045' 'CLEF7045' @'
module RtA06b
open Clef.Core.Actors
open Clef.Core.SI

let call (target: ActorRef<int>) : Result<int, RpcOwnedFault<int>> =
    Actor.tryPostAndReplyOwned (-5<ms>) target 7
'@

    # RT_A07a: Unbounded parameter priority without require -> CLEF7009
    RunNegativeCode 'RT_A07a_UnboundedPriority_CLEF7009' 'CLEF7009' @'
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
    RunNegativeCodes 'RT_A10b_VcMultiReplyTokenCapture_CCS8366' @('CCS8366', 'CLEF4049') @'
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

    # RT_A23: Local alias of Actor.self () passed to Actor.postAndReply -> must still fire CLEF7009
    RunNegativeCode 'RT_A23_SelfWaitLocalAliasBypass_CLEF7009' 'CLEF7009' @'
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
    RunNegativeCodes 'RT_A26_ReplyTokenSilentDropViaLet_CCS8368' @('CCS8368', 'CLEF4049') @'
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

    # RT_A30: AssignVar RHS blindness - 1000-iteration helper loop called on RHS of `x <- hLoop ()` inside turnStrictFuel 2 MUST NOT elide fuel (dynamically faults with RpcBudgetFault)
    RunNativeAndCleanMlir 'RT_A30_AssignRhsFuelElisionLoopBypass' @'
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

[<EntryPoint>]
let main (_args: array<string>) : int =
    match bad () with
    | Ok v -> Console.write (Format.int v)
    | Error RpcBudgetFault -> Console.write "BudgetFault"
    | Error _ -> Console.write "other"
    0
'@ 'BudgetFault'

    # RT_A31: AssignVar RHS blindness - self-wait RPC on RHS of `r <- Actor.postAndReply (Actor.self ()) 1` -> must fire CLEF7009
    RunNegativeCode 'RT_A31_AssignRhsSelfWaitBypass_CLEF7009' 'CLEF7009' @'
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
    RunNegativeCodes 'RT_A32b_ReplyTokenAliasIgnoreDrop_CCS8368' @('CCS8368', 'CLEF4049') @'
module RtA32b
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let a = tok
    ignore a
'@

    # RT_A32c: ReplyToken dropped through an unconstrained generic helper `dropAny<'T>` -> must fire CCS8368
    RunNegativeCodes 'RT_A32c_ReplyTokenGenericDropAny_CCS8368' @('CCS8368', 'CLEF4049') @'
module RtA32c
open Clef.Core.Actors

let dropAny<'T> (x: 'T) = ()

let bad (tok: ReplyToken<int>) =
    dropAny tok
'@

    # RT_A32d: Positive control - alias handed to a callee whose parameter is a checked ReplyToken -> clean
    # Keep implicit-copy rejections paired with explicit handoffs under rule.no-copy.no-implicit-copy@0142.
    RunNegativeCode 'RT_A32d_ReplyTokenAliasHandoffToLinearCallee_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module RtA32d
open Clef.Core.Actors

let finish (tok: ReplyToken<int>) (v: int) =
    ReplyToken.reply tok v

let good (tok: ReplyToken<int>) =
    let a = tok
    finish a 3
'@

    RunPositiveCheck 'RT_A32d_ReplyTokenAliasHandoffToLinearCallee_Clean' @'
module RtA32d
open Clef.Core.Actors

let finish (tok: ReplyToken<int>) (v: int) =
    ReplyToken.reply tok v

let good (tok: ReplyToken<int>) =
    let a = { tok }
    finish ({ a }) 3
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

    # RT_A34: Sibling `let s = other` shadow before `let s = Actor.self (); Actor.postAndReply s _` -> must fire CLEF7009
    RunNegativeCode 'RT_A34_SiblingShadowSelfWaitBypass_CLEF7009' 'CLEF7009' @'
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

    # RT_A36b: R3-BUG-01 FN - `match b with | TokBox tok` shadows parameter `tok`, so the outer `tok` (6:10) is outstanding -> CCS8368.
    # Since R4-BUG-06 the arm's `tok` is projected through `b = TokBox tok2` back to `tok2`, so replying it consumes `tok2` (6:33 is no longer reported).
    RunNegativeCodeAt 'RT_A36b_MatchArmShadowReply_CCS8368' 'CCS8368' @('6:10') @'
module RtA36b
open Clef.Core.Actors

type TokBox = TokBox of ReplyToken<int>

let bad (tok: ReplyToken<int>) (tok2: ReplyToken<int>) =
    let b = TokBox ({ tok2 })
    match b with
    | TokBox tok -> ReplyToken.reply tok 1
'@

    # RT_A37a: R3-BUG-02 - ReplyToken consumed only inside a never-invoked closure -> CCS8368
    RunNegativeCodes 'RT_A37a_ReplyTokenUncalledClosure_CCS8368' @('CCS8368', 'CLEF4049') @'
module RtA37a
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let _neverCalled = fun () -> ReplyToken.reply tok 1
    ()
'@

    # RT_A37b: R3-BUG-02 - ReplyToken consumed inside a closure invoked twice -> CCS8369
    RunNegativeCodes 'RT_A37b_ReplyTokenClosureCalledTwice_CCS8369' @('CCS8369', 'CLEF4049') @'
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
    RunNegativeCodes 'RT_A39a_LetTupReplyTokenAlias_CCS8369' @('CCS8369', 'CLEF4049') @'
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

    # RT_A39c: R3-BUG-04 - Actor.self () aliased through `LetTup` then postAndReply -> CLEF7009
    RunNegativeCode 'RT_A39c_LetTupSelfWaitAlias_CLEF7009' 'CLEF7009' @'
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

    # =====================================================================
    # 9. Round-4 structural probes (R4-BUG-01 .. R4-BUG-11)
    # =====================================================================

    # P1_6: R4-BUG-01 - frame body replies, but the frame is bound and never resumed -> CCS8368
    RunNegativeCodes 'P1_6_UnresumedFrameReplyDrop_CCS8368' @('CCS8368', 'CLEF4049') @'
module P16
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    ()
'@

    # P1_8a: R4-BUG-01 - single-shot frame invoked directly twice (`f (); f ()`) -> CCS8365
    RunNegativeCode 'P1_8a_FrameDirectCallTwice_CCS8365' 'CCS8365' @'
module P18a
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    f 1 + f 2
'@

    # P1_8b: R4-BUG-01 - frame capturing a reply token invoked directly twice -> CCS8365 + CCS8369
    RunNegativeCodes 'P1_8b_FrameDirectCallTwiceReply_CCS8365_CCS8369' @('CCS8365', 'CCS8369', 'CLEF4049') @'
module P18b
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    f ()
    f ()
'@

    # P1_9: R4-BUG-06 - reply token aliased through a tuple bound to a name, then destructured -> CCS8369
    RunNegativeCodes 'P1_9_AliasedTupleLetTupReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module P19
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let pair = (tok, 1)
    let (t, _) = pair
    ReplyToken.reply t 1
    ReplyToken.reply tok 2
'@

    # P1_10: R4-BUG-06 - reply token reached through a 2-step nested `LetTup` -> CCS8369
    RunNegativeCodes 'P1_10_NestedLetTupReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module P110
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let (_, inner) = (1, (tok, 2))
    let (b, _) = inner
    ReplyToken.reply b 1
    ReplyToken.reply tok 2
'@

    # P2_9: R4-BUG-02 - local `let rec` replies on every iteration -> CCS8369
    RunNegativeCodes 'P2_9_LetRecDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module P29
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let rec go (n: int) : unit =
        if n > 0 then
            ReplyToken.reply tok n
            go (n - 1)
        else ()
    go 2
'@

    # P2_10: R4-BUG-02 - local `let rec` resumes one single-shot frame on every iteration -> CCS8365
    RunNegativeCode 'P2_10_LetRecDoubleResume_CCS8365' 'CCS8365' @'
module P210
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let rec go (n: int) : int =
        if n > 0 then DCont.resume f n + go (n - 1) else 0
    go 2
'@

    # P2_11: R4-BUG-02 - local `let rec` steps one Pat session on every iteration -> CCS8377
    RunNegativeCode 'P2_11_LetRecDoubleStep_CCS8377' 'CCS8377' @'
module P211
open Clef.Core.Actors

let bad () =
    let p0 = Pat.protocol 4 4 true
    let rec go (n: int) : int =
        if n > 0 then
            let _ = Pat.step p0 1 0 true
            go (n - 1)
        else 0
    go 2
'@

    # P2_12: R4-BUG-03 - `let mutable a = tok; a <- other`: `tok` may be overwritten (CCS8368), `other` replied twice (CCS8369)
    RunNegativeCodes 'P2_12_MutableTokenReassign_CCS8368_CCS8369' @('CCS8368', 'CCS8369', 'CLEF4049') @'
module P212
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) (other: ReplyToken<int>) =
    let mutable a = tok
    a <- other
    ReplyToken.reply a 1
    ReplyToken.reply other 2
'@

    # P2_14: R4-BUG-03 - a `let mutable` closure capturing the token is not a static closure -> CCS8369
    RunNegativeCodes 'P2_14_MutableClosureReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module P214
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let mutable g = fun () -> ReplyToken.reply tok 1
    g ()
'@

    # P2_15: R4-BUG-03 - `let mutable r = other; r <- Actor.self ()` then a blocking wait on `r` -> CLEF7009
    RunNegativeCode 'P2_15_MutableSelfReassignWait_CLEF7009' 'CLEF7009' @'
module P215
open Clef.Core.Actors

let bad (other: ActorRef<int>) : Result<int, RpcFault> =
    let mutable r = other
    r <- Actor.self ()
    Actor.postAndReply r 1
'@

    # P2_16: R4-BUG-04 - a failing `when` guard consumes the token, then the fallthrough arm consumes it again -> CCS8369
    RunNegativeCodes 'P2_16_GuardFallthroughDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module P216
open Clef.Core.Actors

let replyFalse (t: ReplyToken<int>) : bool =
    ReplyToken.reply t 1
    false

let bad (tok: ReplyToken<int>) (x: int) =
    match x with
    | 1 when replyFalse tok -> ()
    | _ -> ReplyToken.reply tok 2
'@

    # P2_17: R4-BUG-05 - token consumed only on the right of a short-circuiting `&&` -> CCS8368
    RunNegativeCodes 'P2_17_ShortCircuitAndReply_CCS8368' @('CCS8368', 'CLEF4049') @'
module P217
open Clef.Core.Actors

let replyTrue (t: ReplyToken<int>) : bool =
    ReplyToken.reply t 1
    true

let bad (tok: ReplyToken<int>) (flag: bool) : bool =
    flag && replyTrue tok
'@

    # P2_18: R4-BUG-05 - token consumed only on the right of a short-circuiting `||` -> CCS8368
    RunNegativeCodes 'P2_18_ShortCircuitOrReply_CCS8368' @('CCS8368', 'CLEF4049') @'
module P218
open Clef.Core.Actors

let replyTrue (t: ReplyToken<int>) : bool =
    ReplyToken.reply t 1
    true

let bad (tok: ReplyToken<int>) (flag: bool) : bool =
    flag || replyTrue tok
'@

    # P3_7: R4-BUG-10 - a closure capturing a foreign CHandle sent via Actor.tell -> CCS8371
    RunNegativeCode 'P3_7_ClosureCapturedCHandleTell_CCS8371' 'CCS8371' @'
module P37
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) : Result<unit, RpcFault> =
    let f () = h.Ptr
    Actor.tell r f
'@

    # P3_7b: R4-BUG-10 positive control - a pure closure (no CHandle capture) sent via Actor.tell -> clean
    RunPositiveCheck 'P3_7b_PureClosureTell_Clean' @'
module P37b
open Clef.Core.Actors

let good (r: ActorRef<unit -> int>) (n: int) : Result<unit, RpcFault> =
    let f () = n + 1
    Actor.tell r f
'@

    # P3_8: R4-BUG-09 - 3-hop clone chain of a PureCopyable frame -> clean (no CCS8366 FP)
    RunPositiveCheck 'P3_8_ThreeHopCloneChain_Clean' @'
module P38
open Clef.Core.Actors

let good () =
    let f0 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f1 = DCont.cloneFrame f0
    let f2 = DCont.cloneFrame f1
    let f3 = DCont.cloneFrame f2
    DCont.resume f3 1
'@

    # P4_1b: R4-BUG-06 - token stored in a record field, replied through the field and the original -> CCS8369
    RunNegativeCodes 'P4_1b_RecordFieldReplyAlias_CCS8369' @('CCS8369', 'CLEF4049') @'
module P41b
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }

let bad (tok: ReplyToken<int>) =
    let box = { Tok = tok }
    ReplyToken.reply box.Tok 1
    ReplyToken.reply tok 2
'@

    # P4_1c: R4-BUG-06 positive - token replied exactly once through a record field -> clean
    RunNegativeCode 'P4_1c_RecordFieldReplyOnce_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module P41c
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }

let good (tok: ReplyToken<int>) =
    let box = { Tok = tok }
    ReplyToken.reply box.Tok 1
'@

    RunPositiveCheck 'P4_1c_RecordFieldReplyOnce_Clean' @'
module P41c
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }

let good (tok: ReplyToken<int>) =
    let box = { Tok = { tok } }
    ReplyToken.reply box.Tok 1
'@

    # P4_2: R4-BUG-06 - `Actor.self ()` stored in a record field, blocking wait through the field -> CLEF7009
    RunNegativeCode 'P4_2_RecordFieldSelfWait_CLEF7009' 'CLEF7009' @'
module P42
open Clef.Core.Actors

type RefBox = { R : ActorRef<int> }

let bad () : Result<int, RpcFault> =
    let box = { R = Actor.self () }
    Actor.postAndReply box.R 42
'@

    # P4_3: R4-BUG-06 positive - token projected out of a matched tuple and replied once -> clean
    RunNegativeCode 'P4_3_MatchTupleReplyOnce_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module P43
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    match (tok, 1) with
    | (t, _) -> ReplyToken.reply t 1
'@

    RunPositiveCheck 'P4_3_MatchTupleReplyOnce_Clean' @'
module P43
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    match ({ tok }, 1) with
    | (t, _) -> ReplyToken.reply t 1
'@

    # P4_5: R4-BUG-06 - token projected out of a matched tuple, replied through both names -> CCS8369
    RunNegativeCodes 'P4_5_MatchTupleReplyAlias_CCS8369' @('CCS8369', 'CLEF4049') @'
module P45
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    match (tok, 1) with
    | (t, _) ->
        ReplyToken.reply t 1
        ReplyToken.reply tok 2
'@

    # P4_7: R4-BUG-06 - token projected through `Some t` on `Some tok`, replied through both names -> CCS8369
    RunNegativeCodes 'P4_7_MatchSomeReplyAlias_CCS8369' @('CCS8369', 'CLEF4049') @'
module P47
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    match Some tok with
    | Some t ->
        ReplyToken.reply t 1
        ReplyToken.reply tok 2
    | None -> ReplyToken.reply tok 3
'@

    # P4_8: R4-BUG-07 - token carried inside an `option` parameter, replied twice in the `Some` arm -> CCS8369
    RunNegativeCode 'P4_8_OptionParamReplyTwice_CCS8369' 'CCS8369' @'
module P48
open Clef.Core.Actors

let bad (optTok: ReplyToken<int> option) =
    match optTok with
    | Some t ->
        ReplyToken.reply t 1
        ReplyToken.reply t 2
    | None -> ()
'@

    # R_P4_9: R4-BUG-06/07 - `Some` arm binder aliased again by `let`, replied through both -> CCS8369
    RunNegativeCodes 'R_P4_9_OptionArmLetAliasReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module RP49
open Clef.Core.Actors

let bad (optTok: ReplyToken<int> option) =
    match optTok with
    | Some t ->
        let u = t
        ReplyToken.reply u 1
        ReplyToken.reply t 2
    | None -> ()
'@

    # R_P4_10: R4-BUG-07 - token carried inside an `option` parameter, dropped in the `Some` arm -> CCS8368
    RunNegativeCode 'R_P4_10_OptionParamReplyDrop_CCS8368' 'CCS8368' @'
module RP410
open Clef.Core.Actors

let bad (optTok: ReplyToken<int> option) =
    match optTok with
    | Some t -> ()
    | None -> ()
'@

    # R_P4_10b: R4-BUG-07 positive - token carried inside an `option` parameter, replied once in the `Some` arm -> clean
    RunPositiveCheck 'R_P4_10b_OptionParamReplyOnce_Clean' @'
module RP410b
open Clef.Core.Actors

let good (optTok: ReplyToken<int> option) =
    match optTok with
    | Some t -> ReplyToken.reply t 1
    | None -> ()
'@

    # CS5: R4-BUG-11 - `WaitClass` coeffect hidden behind a type abbreviation in `match 'T with` -> CCS8503 at the arm.
    # `WaitClass` is a coeffect, not a declared type, so the abbreviation itself is also CCS0039 (undefined type name).
    RunNegativeCodes 'CS5_AbbrevWaitClassTypeMatch_CCS8503' @('CCS8503', 'CCS0039') @'
module Cs5
open Clef.Core.Actors

type MyWC = WaitClass

let classify<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | MyWC -> 1
    | _ -> 0
'@

    # R4X: event-counted frames, guards, short-circuits, record / LetTup / match projections (soundness pins)
    RunNegativeCode 'R4X_01_InlineResumedFrameReplyOnce_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R4X01
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    DCont.resume (DCont.frame 1 (fun () -> ReplyToken.reply tok 1)) ()
'@

    RunPositiveCheck 'R4X_01_InlineResumedFrameReplyOnce_Clean' @'
module R4X01
open Clef.Core.Actors
type Captured = { Token: ReplyToken<int> }

let good (tok: ReplyToken<int>) =
    let captured = { Token = { tok } }
    DCont.resume (DCont.frame 1 (fun () -> ReplyToken.reply captured.Token 1)) ()
'@

    RunNegativeCode 'R4X_02_ReturnedFrameHandoff_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R4X02
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    f
'@

    RunPositiveCheck 'R4X_02_ReturnedFrameHandoff_Clean' @'
module R4X02
open Clef.Core.Actors
type Captured = { Token: ReplyToken<int> }

let good (tok: ReplyToken<int>) =
    let captured = { Token = { tok } }
    let f = DCont.frame 1 (fun () -> ReplyToken.reply captured.Token 1)
    f
'@

    # A spent frame that escapes is a second resumable claim (VC-ONE) as well as a second reply (linearity).
    RunNegativeCodes 'R4X_03_FrameResumedAndEscaped_CCS8365_CCS8369' @('CCS8365', 'CCS8369', 'CLEF4049') @'
module R4X03
open Clef.Core.Actors

let sink (f: unit -> unit) = ()

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    DCont.resume f ()
    sink f
'@

    RunNegativeCodes 'R4X_04_DiscardedFrameStatement_CCS8368' @('CCS8368', 'CLEF4049') @'
module R4X04
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    ()
'@

    RunPositiveCheck 'R4X_05_PureGuardThenReply_Clean' @'
module R4X05
open Clef.Core.Actors

let good (tok: ReplyToken<int>) (x: int) (c: bool) =
    match x with
    | 1 when c -> ReplyToken.reply tok 1
    | _ -> ReplyToken.reply tok 2
'@

    RunNegativeCode 'R4X_06_ShortCircuitLhsReply_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R4X06
open Clef.Core.Actors

let replyTrue (t: ReplyToken<int>) : bool =
    ReplyToken.reply t 1
    true

let good (tok: ReplyToken<int>) (flag: bool) : bool =
    replyTrue tok && flag
'@

    RunPositiveCheck 'R4X_06_ShortCircuitLhsReply_Clean' @'
module R4X06
open Clef.Core.Actors

let replyTrue (t: ReplyToken<int>) : bool =
    ReplyToken.reply t 1
    true

let good (tok: ReplyToken<int>) (flag: bool) : bool =
    replyTrue ({ tok }) && flag
'@

    RunNegativeCode 'R4X_07_TupleOfCHandleClosureTell_CCS8371' 'CCS8371' @'
module R4X07
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<(unit -> int) * int>) (h: CHandle) : Result<unit, RpcFault> =
    let f () = h.Ptr
    Actor.tell r (f, 1)
'@

    RunNegativeCode 'R4X_08_TokenInTupleParamDropped_CCS8368' 'CCS8368' @'
module R4X08
open Clef.Core.Actors

let bad (p: ReplyToken<int> * int) =
    let (t, _) = p
    ()
'@

    RunPositiveCheck 'R4X_09_TokenInTupleParamRepliedOnce_Clean' @'
module R4X09
open Clef.Core.Actors

let good (p: ReplyToken<int> * int) =
    let (t, _) = p
    ReplyToken.reply t 1
'@

    RunNegativeCode 'R4X_10_SelfViaMatchProjectionWait_CLEF7009' 'CLEF7009' @'
module R4X10
open Clef.Core.Actors

let bad () : Result<int, RpcFault> =
    match (Actor.self (), 1) with
    | (s, _) -> Actor.postAndReply s 1
'@

    # R5: Round-5 red-team pins (lambda / closure token params, frame escapes and field invocations, record
    # copy-and-update, LetTup / record-bound frames, closure captures, path-aware retirement, composite token params)
    RunNegativeCodes 'R5_01c_RecordUpdateReplyAlias_CCS8369' @('CCS8369', 'CLEF4049') @'
module R501c
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int>; N : int }

let bad (tok: ReplyToken<int>) =
    let b1 = { Tok = tok; N = 1 }
    let b2 = { b1 with N = 2 }
    ReplyToken.reply b2.Tok 1
    ReplyToken.reply tok 2
'@

    RunNegativeCode 'R5_01d_RecordUpdateSelfWait_CLEF7009' 'CLEF7009' @'
module R501d
open Clef.Core.Actors

type RefBox = { R : ActorRef<int>; N : int }

let bad () : Result<int, RpcFault> =
    let b1 = { R = Actor.self (); N = 1 }
    let b2 = { b1 with N = 2 }
    Actor.postAndReply b2.R 42
'@

    RunNegativeCode 'R5_01e_RecordUpdateFrameAlias_CCS8365' 'CCS8365' @'
module R501e
open Clef.Core.Actors

type FrameBox = { F : int -> int; N : int }

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let b1 = { F = f; N = 1 }
    let b2 = { b1 with N = 2 }
    DCont.resume b2.F 1 + DCont.resume f 2
'@

    RunNegativeCode 'R5_01f_RecordUpdateChainSelfWait_CLEF7009' 'CLEF7009' @'
module R501f
open Clef.Core.Actors

type RefBox = { R : ActorRef<int>; N : int }

let bad () : Result<int, RpcFault> =
    let b1 = { R = Actor.self (); N = 1 }
    let b2 = { b1 with N = 2 }
    let b3 = { b2 with N = 3 }
    Actor.postAndReply b3.R 42
'@

    RunNegativeCodes 'R5_02a_SpentFrameReturned_CCS8365_CCS8369' @('CCS8365', 'CCS8369', 'CLEF4049') @'
module R502a
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    f ()
    f
'@

    RunNegativeCodes 'R5_02b_FrameIgnoredDrop_CCS8368' @('CCS8368', 'CLEF4049') @'
module R502b
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    ignore f
'@

    RunNegativeCodes 'R5_02c_FrameTupleDiscardDrop_CCS8368' @('CCS8368', 'CLEF4049') @'
module R502c
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    let _ = (f, 0)
    ()
'@

    RunNegativeCodes 'R5_02d_FrameRecordDiscardDrop_CCS8368' @('CCS8368', 'CLEF4049') @'
module R502d
open Clef.Core.Actors

type FBox = { F : unit -> unit }

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    let _b = { F = f }
    ()
'@

    RunNegativeCodes 'R5_02e_InlineFrameIgnoredDrop_CCS8368' @('CCS8368', 'CLEF4049') @'
module R502e
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    ignore (DCont.frame 1 (fun () -> ReplyToken.reply tok 1))
'@

    RunNegativeCode 'R5_02f_RecordFieldFrameInvokedOnce_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R502f
open Clef.Core.Actors

type FBox = { F : unit -> unit }

let good (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    let b = { F = f }
    b.F ()
'@

    RunPositiveCheck 'R5_02f_RecordFieldFrameInvokedOnce_Clean' @'
module R502f
open Clef.Core.Actors
type Captured = { Token: ReplyToken<int> }

type FBox = { F : unit -> unit }

let good (tok: ReplyToken<int>) =
    let captured = { Token = { tok } }
    let f = DCont.frame 1 (fun () -> ReplyToken.reply captured.Token 1)
    let b = { F = f }
    b.F ()
'@

    RunNegativeCode 'R5_02g_LetTupBoundFrameDoubleCall_CCS8365' 'CCS8365' @'
module R502g
open Clef.Core.Actors

let bad () =
    let (f, _) = (DCont.frame 1 (fun i -> DCont.suspend 1 i), 0)
    f 1 + f 2
'@

    RunNegativeCode 'R5_02h_RecordBoundFrameDoubleResume_CCS8365' 'CCS8365' @'
module R502h
open Clef.Core.Actors

type FBox = { F : int -> int }

let bad () =
    let b = { F = DCont.frame 1 (fun i -> DCont.suspend 1 i) }
    DCont.resume b.F 1 + DCont.resume b.F 2
'@

    RunNegativeCode 'R5_02i_CloneClosureCapturesCHandle_CCS8366' 'CCS8366' @'
module R502i
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (h: CHandle) =
    let g () = h.Ptr
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (i + g ()))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R5_02j_CloneClosureCallsActorSelf_CCS8366' 'CCS8366' @'
module R502j
open Clef.Core.Actors

let bad () =
    let g () =
        let _me : ActorRef<int> = Actor.self ()
        1
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (i + g ()))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R5_02k_CloneClosureMutatesCell_CCS8366' 'CCS8366' @'
module R502k
open Clef.Core.Actors

let bad () =
    let mutable cnt = 0
    let g () = cnt <- 1
    let f = DCont.frame 1 (fun i ->
        g ()
        DCont.suspend 1 i)
    DCont.cloneFrame f
'@

    RunNegativeCode 'R5_06d_TupledClosureCapturedByClosureTell_CCS8371' 'CCS8371' @'
module R506d
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) : Result<unit, RpcFault> =
    let g () = h.Ptr
    let pair = (g, 1)
    let f () =
        let (k, _) = pair
        k ()
    Actor.tell r f
'@

    RunNegativeCode 'R5_06e_MutableClosureReassignedTell_CCS8371' 'CCS8371' @'
module R506e
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) : Result<unit, RpcFault> =
    let mutable g = fun () -> 0
    g <- fun () -> h.Ptr
    Actor.tell r g
'@

    RunNegativeCode 'R5_08a_LambdaReplyTokenParamDropped_CCS8368' 'CCS8368' @'
module R508a
open Clef.Core.Actors

let bad () =
    let f = fun (t: ReplyToken<int>) -> ()
    ()
'@

    RunNegativeCode 'R5_08b_LambdaReplyTokenParamTwice_CCS8369' 'CCS8369' @'
module R508b
open Clef.Core.Actors

let bad () =
    let f = fun (t: ReplyToken<int>) ->
        ReplyToken.reply t 1
        ReplyToken.reply t 2
    ()
'@

    RunNegativeCodes 'R5_08c_LocalClosureTokenHandoffThenReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R508c
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let f (t: ReplyToken<int>) =
        ReplyToken.reply t 1
        ReplyToken.reply t 2
    f tok
    ReplyToken.reply tok 3
'@

    RunNegativeCode 'R5_08d_LocalClosureTokenHandoffOnce_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R508d
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let f (t: ReplyToken<int>) = ReplyToken.reply t 1
    f tok
'@

    RunPositiveCheck 'R5_08d_LocalClosureTokenHandoffOnce_Clean' @'
module R508d
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let f (t: ReplyToken<int>) = ReplyToken.reply t 1
    f ({ tok })
'@

    RunNegativeCode 'R5_11a_RecordParamTokenFieldTwice_CCS8369' 'CCS8369' @'
module R511a
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int>; N : int }

let bad (b: TokBox) =
    ReplyToken.reply b.Tok 1
    ReplyToken.reply b.Tok 2
'@

    RunNegativeCode 'R5_11b_RecordParamTokenFieldDropped_CCS8368' 'CCS8368' @'
module R511b
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int>; N : int }

let bad (b: TokBox) : int =
    b.N
'@

    RunNegativeCode 'R5_11c_TupleParamTokenUndestructured_CCS8368' 'CCS8368' @'
module R511c
open Clef.Core.Actors

let bad (p: ReplyToken<int> * int) =
    ()
'@

    RunNegativeCodes 'R5_13a_RecordBoundInlineFrameDropped_CCS8368' @('CCS8368', 'CLEF4049') @'
module R513a
open Clef.Core.Actors

type FBox = { F : unit -> unit }

let bad (tok: ReplyToken<int>) =
    let _b = { F = DCont.frame 1 (fun () -> ReplyToken.reply tok 1) }
    ()
'@

    RunNegativeCode 'R5_13b_FieldInvokedAndDirectCalledFrame_CCS8365' 'CCS8365' @'
module R513b
open Clef.Core.Actors

type FBox = { F : unit -> unit }

let bad () =
    let f = DCont.frame 1 (fun () -> ())
    let b = { F = f }
    b.F ()
    f ()
'@

    RunNegativeCodes 'R5_13c_RecordBoundFrameFieldCalledTwice_CCS8365_CCS8369' @('CCS8365', 'CCS8369', 'CLEF4049') @'
module R513c
open Clef.Core.Actors

type FBox = { F : unit -> unit }

let bad (tok: ReplyToken<int>) =
    let b = { F = DCont.frame 1 (fun () -> ReplyToken.reply tok 1) }
    b.F ()
    b.F ()
'@

    RunNegativeCodes 'R5_13d_RecordBoundFrameFieldResumedTwice_CCS8365_CCS8369' @('CCS8365', 'CCS8369', 'CLEF4049') @'
module R513d
open Clef.Core.Actors

type FBox = { F : unit -> unit }

let bad (tok: ReplyToken<int>) =
    let b = { F = DCont.frame 1 (fun () -> ReplyToken.reply tok 1) }
    DCont.resume b.F ()
    DCont.resume b.F ()
'@

    RunNegativeCode 'R5_13e_FieldInvokedThenFieldResumed_CCS8365' 'CCS8365' @'
module R513e
open Clef.Core.Actors

type FBox = { F : unit -> unit }

let bad () =
    let f = DCont.frame 1 (fun () -> ())
    let b = { F = f }
    b.F ()
    DCont.resume b.F ()
'@

    RunNegativeCode 'R5_14a_RecordFieldTokenSendAfterRetire_CCS8374' 'CCS8374' @'
module R514a
open Clef.Core.Actors

type TokRec = { T : IncarnationToken }

let bad (tok: IncarnationToken) =
    let b = { T = tok }
    Prospero.retireToken tok
    Actor.sendWithToken b.T 1
'@

    RunPositiveCheck 'R5_14b_RetireAndSendOnSiblingBranches_Clean' @'
module R514b
open Clef.Core.Actors

let good (flag: bool) (tok: IncarnationToken) : Result<unit, RpcFault> =
    if flag then
        Prospero.retireToken tok
        Ok ()
    else Actor.sendWithToken tok 1
'@

    RunNegativeCode 'R5_14c_MutableAliasSendAfterRetire_CCS8374' 'CCS8374' @'
module R514c
open Clef.Core.Actors

let bad (tok: IncarnationToken) =
    let mutable t = tok
    Prospero.retireToken tok
    Actor.sendWithToken t 1
'@

    RunNegativeCode 'R5_16a_LocalClosureSelfWait_CLEF7009' 'CLEF7009' @'
module R516a
open Clef.Core.Actors

let bad () : Result<int, RpcFault> =
    let g (r: ActorRef<int>) : Result<int, RpcFault> = Actor.postAndReply r 1
    g (Actor.self ())
'@

    RunPositiveCheck 'R5_19c_PureLocalClosureInClonedFrame_Clean' @'
module R519c
open Clef.Core.Actors

let good () =
    let g = fun (x: int) -> x + 1
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (g i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R5_20a_OptionParamTokenUnmatched_CCS8368' 'CCS8368' @'
module R520a
open Clef.Core.Actors

let bad (o: ReplyToken<int> option) =
    ()
'@

    RunPositiveCheck 'R5_20d_DuAskTokenMatchedOnce_Clean' @'
module R520d
open Clef.Core.Actors

type Msg =
    | Ask of ReplyToken<int>
    | Ping of int

let good (m: Msg) =
    match m with
    | Ask t -> ReplyToken.reply t 1
    | Ping _ -> ()
'@

    # R6: Round-6 structural fixes (frame escapes, composite / wildcard token drops, structural argument counting,
    # branch-aware foreign closures, stale incarnations on guards / fields / loop back-edges, resolved local closures,
    # transitive actor-plane helpers in cloned frames)
    RunNegativeCode 'R6_P04_LocalClosureTupleLitTokenHandoff_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R6P04
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let f (p: int * ReplyToken<int>) =
        let (_, t) = p
        ReplyToken.reply t 1
    f (1, tok)
'@

    RunPositiveCheck 'R6_P04_LocalClosureTupleLitTokenHandoff_Clean' @'
module R6P04
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let f (p: int * ReplyToken<int>) =
        let (_, t) = p
        ReplyToken.reply t 1
    f (1, { tok })
'@

    RunNegativeCode 'R6_P04d_RecordLitTokenHandoff_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R6P04d
open Clef.Core.Actors

type TB = { Tok : ReplyToken<int>; X : int }

let consume (b: TB) = ReplyToken.reply b.Tok b.X

let good (tok: ReplyToken<int>) =
    consume { Tok = tok; X = 1 }
'@

    RunPositiveCheck 'R6_P04d_RecordLitTokenHandoff_Clean' @'
module R6P04d
open Clef.Core.Actors

type TB = { Tok : ReplyToken<int>; X : int }

let consume (b: TB) = ReplyToken.reply b.Tok b.X

let good (tok: ReplyToken<int>) =
    consume { Tok = { tok }; X = 1 }
'@

    RunNegativeCode 'R6_P04e_TupleLitTokenHandoff_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R6P04e
open Clef.Core.Actors

let consume (p: int * ReplyToken<int>) =
    let (x, t) = p
    ReplyToken.reply t x

let good (tok: ReplyToken<int>) =
    consume (1, tok)
'@

    RunPositiveCheck 'R6_P04e_TupleLitTokenHandoff_Clean' @'
module R6P04e
open Clef.Core.Actors

let consume (p: int * ReplyToken<int>) =
    let (x, t) = p
    ReplyToken.reply t x

let good (tok: ReplyToken<int>) =
    consume (1, { tok })
'@

    RunNegativeCode 'R6_P04f_SomeTokenHandoff_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R6P04f
open Clef.Core.Actors

let consume (o: ReplyToken<int> option) =
    match o with
    | Some t -> ReplyToken.reply t 1
    | None -> ()

let good (tok: ReplyToken<int>) =
    consume (Some tok)
'@

    RunPositiveCheck 'R6_P04f_SomeTokenHandoff_Clean' @'
module R6P04f
open Clef.Core.Actors

let consume (o: ReplyToken<int> option) =
    match o with
    | Some t -> ReplyToken.reply t 1
    | None -> ()

let good (tok: ReplyToken<int>) =
    consume (Some ({ tok }))
'@

    RunNegativeCodes 'R6_P04g_TupleLitSameTokenTwice_CCS8369' @('CCS8369', 'CLEF4049') @'
module R6P04g
open Clef.Core.Actors

let consumePair (p: ReplyToken<int> * ReplyToken<int>) =
    let (a, b) = p
    ReplyToken.reply a 1
    ReplyToken.reply b 2

let bad (tok: ReplyToken<int>) =
    consumePair (tok, tok)
'@

    RunNegativeCode 'R6_P05c_AliasedLocalClosureTokenHandoff_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R6P05c
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let f (t: ReplyToken<int>) = ReplyToken.reply t 1
    let g = f
    g tok
'@

    RunPositiveCheck 'R6_P05c_AliasedLocalClosureTokenHandoff_Clean' @'
module R6P05c
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let f (t: ReplyToken<int>) = ReplyToken.reply t 1
    let g = f
    g ({ tok })
'@

    RunNegativeCode 'R6_P10_ResumedThenPassedFrame_CCS8365' 'CCS8365' @'
module R6P10
open Clef.Core.Actors

let sink (f: unit -> unit) = ()

let bad () =
    let f = DCont.frame 1 (fun () -> ())
    DCont.resume f ()
    sink f
'@

    RunNegativeCodes 'R6_P10b_TokenFramePassedTwice_CCS8365_CCS8369' @('CCS8365', 'CCS8369', 'CLEF4049') @'
module R6P10b
open Clef.Core.Actors

let sink (f: unit -> unit) = ()

let bad (tok: ReplyToken<int>) =
    let f = DCont.frame 1 (fun () -> ReplyToken.reply tok 1)
    sink f
    sink f
'@

    RunNegativeCode 'R6_P10c_FrameInRecordLitTwice_CCS8365' 'CCS8365' @'
module R6P10c
open Clef.Core.Actors

type FB2 = { A : unit -> unit; B : unit -> unit }

let bad () : FB2 =
    let f = DCont.frame 1 (fun () -> ())
    { A = f; B = f }
'@

    RunNegativeCode 'R6_P11_FrameInTupleLitTwice_CCS8365' 'CCS8365' @'
module R6P11
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun () -> ())
    (f, f)
'@

    RunNegativeCode 'R6_P12_ResumedFrameReturnedInTuple_CCS8365' 'CCS8365' @'
module R6P12
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun () -> 1)
    let v = DCont.resume f ()
    (f, v)
'@

    RunNegativeCode 'R6_P13_FramePassedTwice_CCS8365' 'CCS8365' @'
module R6P13
open Clef.Core.Actors

let sink (f: unit -> unit) = ()

let bad () =
    let f = DCont.frame 1 (fun () -> ())
    sink f
    sink f
'@

    RunNegativeCode 'R6_P27b_CloneFrameCallsActorPlaneHelper_CCS8366' 'CCS8366' @'
module R6P27b
open Clef.Core.Actors

let helper (x: int) : int =
    let _me : ActorRef<int> = Actor.self ()
    x + 1

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (helper i))
    DCont.cloneFrame f
'@

    RunPositiveCheck 'R6_P31b_CloneFrameRecordTupleLambda_Clean' @'
module R6P31b
open Clef.Core.Actors

type GB = { P : ((int -> int) -> int) * int }

let good () =
    let b = { P = ((fun (k: int -> int) -> k 1), 2) }
    let f = DCont.frame 1 (fun i ->
        let (g, n) = b.P
        DCont.suspend 1 (g (fun y -> y + i) + n))
    DCont.cloneFrame f
'@

    RunPositiveCheck 'R6_P31c_CloneFrameNestedRecordLambda_Clean' @'
module R6P31c
open Clef.Core.Actors

type GB = { G : (int -> int) -> int }
type Outer = { In : GB; N : int }

let good () =
    let o = { In = { G = fun (k: int -> int) -> k 1 }; N = 2 }
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (o.In.G (fun y -> y + i) + o.N))
    DCont.cloneFrame f
'@

    RunPositiveCheck 'R6_P33_TellCopyUpdateOverridesHandleClosure_Clean' @'
module R6P33
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type FR = { F : unit -> int; N : int }

let good (r: ActorRef<FR>) (h: CHandle) : Result<unit, RpcFault> =
    let r1 = { F = (fun () -> h.Ptr); N = 1 }
    Actor.tell r { r1 with F = (fun () -> 0) }
'@

    RunNegativeCode 'R6_P35_TellIfBoundHandleClosure_CCS8371' 'CCS8371' @'
module R6P35
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let g = if c then (fun () -> h.Ptr) else (fun () -> 0)
    Actor.tell r g
'@

    RunNegativeCode 'R6_P35b_TellInlineIfHandleClosure_CCS8371' 'CCS8371' @'
module R6P35b
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    Actor.tell r (if c then (fun () -> 0) else (fun () -> h.Ptr))
'@

    RunNegativeCode 'R6_P36_TellMatchBoundHandleClosure_CCS8371' 'CCS8371' @'
module R6P36
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) (x: int) : Result<unit, RpcFault> =
    let g =
        match x with
        | 0 -> (fun () -> 0)
        | _ -> (fun () -> h.Ptr)
    Actor.tell r g
'@

    RunNegativeCode 'R6_P37_TellBlockBoundHandleClosure_CCS8371' 'CCS8371' @'
module R6P37
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) : Result<unit, RpcFault> =
    let g =
        let k = 1
        fun () -> h.Ptr + k
    Actor.tell r g
'@

    RunNegativeCode 'R6_P41_RetireInEarlierArmGuard_CCS8374' 'CCS8374' @'
module R6P41
open Clef.Core.Actors

let bad (tok: IncarnationToken) (x: int) : Result<unit, RpcFault> =
    match x with
    | 0 when (Prospero.retireToken tok; false) -> Ok ()
    | _ -> Actor.sendWithToken tok 1
'@

    RunNegativeCode 'R6_P41b_RetireInEarlierArmGuardLetIn_CCS8374' 'CCS8374' @'
module R6P41b
open Clef.Core.Actors

let retireFalse (t: IncarnationToken) : bool =
    Prospero.retireToken t
    false

let bad (tok: IncarnationToken) (x: int) : Result<unit, RpcFault> =
    match x with
    | 0 when (let _ = Prospero.retireToken tok in false) -> Ok ()
    | 1 -> Ok ()
    | _ -> Actor.sendWithToken tok 1
'@

    RunNegativeCode 'R6_P44_RecordParamFieldRetireThenSend_CCS8374' 'CCS8374' @'
module R6P44
open Clef.Core.Actors

type TokRec = { T : IncarnationToken }

let bad (b: TokRec) =
    Prospero.retireToken b.T
    Actor.sendWithToken b.T 1
'@

    RunNegativeCode 'R6_P44b_RecordParamAliasFieldRetireThenSend_CCS8374' 'CCS8374' @'
module R6P44b
open Clef.Core.Actors

type TokRec = { T : IncarnationToken }

let bad (b: TokRec) =
    let c = b
    Prospero.retireToken c.T
    Actor.sendWithToken b.T 1
'@

    RunNegativeCode 'R6_P45_RetireOnLoopBackEdge_CCS8374' 'CCS8374' @'
module R6P45
open Clef.Core.Actors

let bad (tok: IncarnationToken) (n: int) =
    let mutable i = 0
    while i < n do
        let _ = Actor.sendWithToken tok 1
        Prospero.retireToken tok
        i <- i + 1
'@

    RunNegativeCode 'R6_P50_MixedRecordNestedTokenFieldDropped_CCS8368' 'CCS8368' @'
module R6P50
open Clef.Core.Actors

type Mixed = { Tok1 : ReplyToken<int>; OptTok : ReplyToken<int> option }

let bad (m: Mixed) =
    ReplyToken.reply m.Tok1 1
'@

    RunNegativeCode 'R6_P51_UnrelatedFieldReadDropsNestedToken_CCS8368' 'CCS8368' @'
module R6P51
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let bad (o: Outer) : int =
    o.Tag
'@

    RunNegativeCode 'R6_P52_LetTupWildcardDropsToken_CCS8368' 'CCS8368' @'
module R6P52
open Clef.Core.Actors

let bad (p: int * ReplyToken<int>) : int =
    let (a, _) = p
    a
'@

    RunNegativeCode 'R6_P52b_MatchTupleWildcardDropsToken_CCS8368' 'CCS8368' @'
module R6P52b
open Clef.Core.Actors

let bad (p: int * ReplyToken<int>) : int =
    match p with
    | (a, _) -> a
'@

    RunNegativeCode 'R6_P53_SomeWildcardDropsToken_CCS8368' 'CCS8368' @'
module R6P53
open Clef.Core.Actors

let bad (o: ReplyToken<int> option) =
    match o with
    | Some _ -> ()
    | None -> ()
'@

    RunNegativeCode 'R6_P53b_UnionCaseWildcardDropsToken_CCS8368' 'CCS8368' @'
module R6P53b
open Clef.Core.Actors

type Msg =
    | Ask of ReplyToken<int>
    | Ping of int

let bad (m: Msg) =
    match m with
    | Ask _ -> ()
    | Ping _ -> ()
'@

    RunNegativeCodes 'R6_P54_CopyUpdateDuplicatesTokenField_CCS8369' @('CCS8369', 'CLEF4049') @'
module R6P54
open Clef.Core.Actors

type B2 = { Tok1 : ReplyToken<int>; Tok2 : ReplyToken<int> }

let consume2 (b: B2) =
    ReplyToken.reply b.Tok1 1
    ReplyToken.reply b.Tok2 2

let bad (b: B2) =
    let b2 = { b with Tok1 = b.Tok2 }
    ReplyToken.reply b.Tok1 1
    consume2 b2
'@

    RunNegativeCode 'R6_P58_AliasedLocalClosureSelfWait_CLEF7009' 'CLEF7009' @'
module R6P58
open Clef.Core.Actors

let bad () : Result<int, RpcFault> =
    let g (r: ActorRef<int>) : Result<int, RpcFault> = Actor.postAndReply r 1
    let h = g
    h (Actor.self ())
'@

    RunNegativeCode 'R6_P59_RecordFieldClosureSelfWait_CLEF7009' 'CLEF7009' @'
module R6P59
open Clef.Core.Actors

type GB = { F : ActorRef<int> -> Result<int, RpcFault> }

let bad () : Result<int, RpcFault> =
    let g (r: ActorRef<int>) : Result<int, RpcFault> = Actor.postAndReply r 1
    let b = { F = g }
    b.F (Actor.self ())
'@

    RunNegativeCode 'R6_P60_CrossFeatureAliasClosureFrameRecordHandoff_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R6P60
open Clef.Core.Actors

type TB = { Tok : ReplyToken<int>; X : int }

let consume (b: TB) = ReplyToken.reply b.Tok b.X

let good (tok: ReplyToken<int>) (c: bool) =
    let f (t: ReplyToken<int>) = consume { Tok = t; X = 2 }
    let g = f
    let fr = DCont.frame 1 (fun () -> if c then g tok else consume { Tok = tok; X = 1 })
    fr
'@

    RunPositiveCheck 'R6_P60_CrossFeatureAliasClosureFrameRecordHandoff_Clean' @'
module R6P60
open Clef.Core.Actors
type Captured = { Token: ReplyToken<int> }

type TB = { Tok : ReplyToken<int>; X : int }

let consume (b: TB) = ReplyToken.reply b.Tok b.X

let good (tok: ReplyToken<int>) (c: bool) =
    let captured = { Token = { tok } }
    let f (t: ReplyToken<int>) = consume { Tok = { t }; X = 2 }
    let g = f
    let fr = DCont.frame 1 (fun () -> if c then g ({ captured.Token }) else consume { Tok = { captured.Token }; X = 1 })
    fr
'@

    # R6 precision guards: the new checks never fire on these.
    RunPositiveCheck 'R6_G50_MixedRecordBothTokensConsumed_Clean' @'
module R6G50
open Clef.Core.Actors

type Mixed = { Tok1 : ReplyToken<int>; OptTok : ReplyToken<int> option }

let good (m: Mixed) =
    ReplyToken.reply m.Tok1 1
    match m.OptTok with
    | Some t -> ReplyToken.reply t 2
    | None -> ()
'@

    RunPositiveCheck 'R6_G51_NestedTokenProjectedAndReplied_Clean' @'
module R6G51
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let good (o: Outer) =
    ReplyToken.reply o.Inner.Tok o.Tag
'@

    RunNegativeCode 'R6_G52_LetTupWildcardOverTupleLit_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R6G52
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let (_, b) = (tok, 1)
    ReplyToken.reply tok b
'@

    RunPositiveCheck 'R6_G52_LetTupWildcardOverTupleLit_Clean' @'
module R6G52
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let (_, b) = ({ tok }, 1)
    ReplyToken.reply tok b
'@

    RunPositiveCheck 'R6_G53_UnionWildcardArmAfterTokenArm_Clean' @'
module R6G53
open Clef.Core.Actors

type Msg =
    | Ask of ReplyToken<int>
    | Ping of int

let good (m: Msg) =
    match m with
    | Ask t -> ReplyToken.reply t 1
    | _ -> ()
'@

    RunPositiveCheck 'R6_G44_RetireSiblingFieldThenSend_Clean' @'
module R6G44
open Clef.Core.Actors

type TokRec = { T : IncarnationToken; U : IncarnationToken }

let good (b: TokRec) =
    Prospero.retireToken b.U
    Actor.sendWithToken b.T 1
'@

    RunPositiveCheck 'R6_G45_RetireAfterLoop_Clean' @'
module R6G45
open Clef.Core.Actors

let good (tok: IncarnationToken) (n: int) =
    let mutable i = 0
    while i < n do
        let _ = Actor.sendWithToken tok 1
        i <- i + 1
    Prospero.retireToken tok
'@

    # =====================================================================
    # Round-7 Adversarial Red-Team Regression Probes (R7-BUG-01..07)
    # =====================================================================

    # R7-BUG-07: with-override masking in AC_EV_ESCAPE (no FP CCS8365)
    RunPositiveCheck 'R7_A01_CopyUpdateOverridesFrameField_Clean' @'
module R7A01
open Clef.Core.Actors

type FB = { F : unit -> int; N : int }

let good () : FB =
    let f = DCont.frame 1 (fun () -> 1)
    let b1 = { F = f; N = 1 }
    let _ = DCont.resume f ()
    let b2 = { b1 with F = (fun () -> 2) }
    b2
'@

    # R7-BUG-01: multi-hop nested record ReplyToken double-use -> CCS8369
    RunNegativeCode 'R7_A02_NestedRecordDoubleReply_CCS8369' 'CCS8369' @'
module R7A02
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let bad (o: Outer) =
    ReplyToken.reply o.Inner.Tok 1
    ReplyToken.reply o.Inner.Tok 2
'@

    # R7-BUG-01: nested record ReplyToken dropped via bare field read -> CCS8368
    RunNegativeCode 'R7_A03_NestedRecordIgnoreInner_CCS8368' 'CCS8368' @'
module R7A03
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let bad (o: Outer) =
    ignore o.Inner
'@

    # R7-BUG-01: nested record ReplyToken dropped via ignore o.Inner.Tok -> CCS8368
    RunNegativeCode 'R7_A04c_NestedRecordIgnoreLeafTok_CCS8368' 'CCS8368' @'
module R7A04c
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let bad (o: Outer) =
    ignore o.Inner.Tok
'@

    # R7-BUG-01: nested record ReplyToken dropped via let _ = o.Inner -> CCS8368
    RunNegativeCode 'R7_A04d_NestedRecordLetDiscardInner_CCS8368' 'CCS8368' @'
module R7A04d
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let bad (o: Outer) =
    let _ = o.Inner
    ()
'@

    # R7-BUG-01: bare Field credit removed from AC_USE_DESTRUCT -> ignore m.OptTok fires CCS8368
    RunNegativeCode 'R7_A04f_MixedRecordIgnoreOptTok_CCS8368' 'CCS8368' @'
module R7A04f
open Clef.Core.Actors

type Mixed = { Tok1 : ReplyToken<int>; OptTok : ReplyToken<int> option }

let bad (m: Mixed) =
    ReplyToken.reply m.Tok1 1
    ignore m.OptTok
'@

    # R7-BUG-02: top-level wildcard match arm on Option dropping ReplyToken -> CCS8368
    RunNegativeCode 'R7_A05_OptionWildcardArmDropsToken_CCS8368' 'CCS8368' @'
module R7A05
open Clef.Core.Actors

let bad (o: ReplyToken<int> option) =
    match o with
    | _ -> ()
'@

    # R7-BUG-02: top-level wildcard match arm on Union with uncovered token-carrying case -> CCS8368
    RunNegativeCode 'R7_A05b_UnionWildcardArmDropsUncoveredCase_CCS8368' 'CCS8368' @'
module R7A05b
open Clef.Core.Actors

type Msg =
    | Ask1 of ReplyToken<int>
    | Ask2 of ReplyToken<int>
    | Ping of int

let bad (m: Msg) =
    match m with
    | Ask1 t -> ReplyToken.reply t 1
    | _ -> ()
'@

    # R7-BUG-02: top-level wildcard match arm on Tuple carrying ReplyToken -> CCS8368
    RunNegativeCode 'R7_A05c_TupleWildcardArmDropsToken_CCS8368' 'CCS8368' @'
module R7A05c
open Clef.Core.Actors

let bad (p: int * ReplyToken<int>) =
    match p with
    | _ -> ()
'@

    # R7-BUG-02: top-level wildcard match arm on Result with uncovered token-carrying side -> CCS8368
    RunNegativeCode 'R7_A14_ResultWildcardArmDropsToken_CCS8368' 'CCS8368' @'
module R7A14
open Clef.Core.Actors

let bad (r: Result<ReplyToken<int>, ReplyToken<int>>) =
    match r with
    | Ok t -> ReplyToken.reply t 1
    | _ -> ()
'@

    # R7-BUG-03: acArgClassCountAt for If/Match/Block
    RunNegativeCodes 'R7_A07_ArgCountIfDuplicateToken_CCS8369' @('CCS8369', 'CLEF4049') @'
module R7A07
open Clef.Core.Actors

let consume2 (p: ReplyToken<int> * ReplyToken<int>) =
    let (a, b) = p
    ReplyToken.reply a 1
    ReplyToken.reply b 2

let bad (tok: ReplyToken<int>) (c: bool) =
    consume2 (if c then (tok, tok) else (tok, tok))
'@

    RunNegativeCode 'R7_A07b_ArgCountIfBalanced_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R7A07b
open Clef.Core.Actors

let consume (p: ReplyToken<int> * int) =
    let (t, n) = p
    ReplyToken.reply t n

let good (tok: ReplyToken<int>) (c: bool) =
    consume (if c then (tok, 1) else (tok, 2))
'@

    RunPositiveCheck 'R7_A07b_ArgCountIfBalanced_Clean' @'
module R7A07b
open Clef.Core.Actors

let consume (p: ReplyToken<int> * int) =
    let (t, n) = p
    ReplyToken.reply t n

let good (tok: ReplyToken<int>) (c: bool) =
    consume (if c then ({ tok }, 1) else ({ tok }, 2))
'@

    RunNegativeCodes 'R7_A07c_ArgCountMatchDuplicateToken_CCS8369' @('CCS8369', 'CLEF4049') @'
module R7A07c
open Clef.Core.Actors

let consume2 (p: ReplyToken<int> * ReplyToken<int>) =
    let (a, b) = p
    ReplyToken.reply a 1
    ReplyToken.reply b 2

let bad (tok: ReplyToken<int>) (x: int) =
    consume2 (match x with | 0 -> (tok, tok) | _ -> (tok, tok))
'@

    RunNegativeCode 'R7_A07d_ArgCountMatchBalanced_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R7A07d
open Clef.Core.Actors

let consume (p: ReplyToken<int> * int) =
    let (t, n) = p
    ReplyToken.reply t n

let good (tok: ReplyToken<int>) (x: int) =
    consume (match x with | 0 -> (tok, 1) | _ -> (tok, 2))
'@

    RunPositiveCheck 'R7_A07d_ArgCountMatchBalanced_Clean' @'
module R7A07d
open Clef.Core.Actors

let consume (p: ReplyToken<int> * int) =
    let (t, n) = p
    ReplyToken.reply t n

let good (tok: ReplyToken<int>) (x: int) =
    consume (match x with | 0 -> ({ tok }, 1) | _ -> ({ tok }, 2))
'@

    RunNegativeCodes 'R7_A07e_ArgCountBlockDuplicateToken_CCS8369' @('CCS8369', 'CLEF4049') @'
module R7A07e
open Clef.Core.Actors

let consume2 (p: ReplyToken<int> * ReplyToken<int>) =
    let (a, b) = p
    ReplyToken.reply a 1
    ReplyToken.reply b 2

let bad (tok: ReplyToken<int>) =
    consume2 (let _k = 1 in (tok, tok))
'@

    RunNegativeCodes 'R7_A07f_ArgCountIfPlusSeqDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R7A07f
open Clef.Core.Actors

let consume (p: ReplyToken<int> * int) =
    let (t, n) = p
    ReplyToken.reply t n

let bad (tok: ReplyToken<int>) (c: bool) =
    consume (if c then (tok, 1) else (tok, 2))
    ReplyToken.reply tok 3
'@

    # R7-BUG-05: acForeignAt across branch-valued Field / LetTup / MatchArm projections -> CCS8371
    RunNegativeCode 'R7_A08_TellIfRecordFieldHandleClosure_CCS8371' 'CCS8371' @'
module R7A08
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type FR = { F : unit -> int; N : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let rec1 = if c then { F = (fun () -> h.Ptr); N = 1 } else { F = (fun () -> 0); N = 2 }
    Actor.tell r rec1.F
'@

    RunNegativeCode 'R7_A08b_TellIfLetTupHandleClosure_CCS8371' 'CCS8371' @'
module R7A08b
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let (g, _) = if c then ((fun () -> h.Ptr), 1) else ((fun () -> 0), 2)
    Actor.tell r g
'@

    RunNegativeCode 'R7_A08c_TellIfMatchArmHandleClosure_CCS8371' 'CCS8371' @'
module R7A08c
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }

let bad (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let opt = if c then Some (fun () -> h.Ptr) else None
    match opt with
    | Some g -> Actor.tell r g
    | None -> Ok ()
'@

    # R7-BUG-06: multi-hop nested record IncarnationToken retire -> send -> CCS8374
    RunNegativeCode 'R7_A09_NestedRecordRetireThenSend_CCS8374' 'CCS8374' @'
module R7A09
open Clef.Core.Actors

type InnerRec = { T : IncarnationToken }
type OuterRec = { Inner : InnerRec }

let bad (o: OuterRec) =
    Prospero.retireToken o.Inner.T
    Actor.sendWithToken o.Inner.T 1
'@

    RunNegativeCode 'R7_A24_NestedRecordAliasRetireThenSend_CCS8374' 'CCS8374' @'
module R7A24
open Clef.Core.Actors

type InnerRec = { T : IncarnationToken }
type OuterRec = { Inner : InnerRec }

let bad (o: OuterRec) =
    let x = o.Inner
    Prospero.retireToken x.T
    Actor.sendWithToken o.Inner.T 1
'@

    # R7-BUG-04: unified resolved module-level callee (acCallTargetFnIn & Fn-var actor-plane check)
    RunNegativeCode 'R7_A10_AliasedModuleFnSelfWait_CLEF7009' 'CLEF7009' @'
module R7A10
open Clef.Core.Actors

let waitOn (r: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReply r 1

let bad () : Result<int, RpcFault> =
    let h = waitOn
    h (Actor.self ())
'@

    RunNegativeCode 'R7_A20_RecordHeldModuleFnSelfWait_CLEF7009' 'CLEF7009' @'
module R7A20
open Clef.Core.Actors

type WB = { F : ActorRef<int> -> Result<int, RpcFault> }

let waitOn (r: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReply r 1

let bad () : Result<int, RpcFault> =
    let b = { F = waitOn }
    b.F (Actor.self ())
'@

    RunNegativeCodes 'R7_A10b_AliasedModuleFnDoubleConsume_CCS8369' @('CCS8369', 'CLEF4049') @'
module R7A10b
open Clef.Core.Actors

let consume (t: ReplyToken<int>) =
    ReplyToken.reply t 1

let bad (tok: ReplyToken<int>) =
    let h = consume
    h tok
    h tok
'@

    RunNegativeCode 'R7_A10c_AliasedModuleFnSingleConsume_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R7A10c
open Clef.Core.Actors

let consume (t: ReplyToken<int>) =
    ReplyToken.reply t 1

let good (tok: ReplyToken<int>) =
    let h = consume
    h tok
'@

    RunPositiveCheck 'R7_A10c_AliasedModuleFnSingleConsume_Clean' @'
module R7A10c
open Clef.Core.Actors

let consume (t: ReplyToken<int>) =
    ReplyToken.reply t 1

let good (tok: ReplyToken<int>) =
    let h = consume
    h ({ tok })
'@

    RunNegativeCode 'R7_A10d_AliasedActorHelperInClonedFrame_CCS8366' 'CCS8366' @'
module R7A10d
open Clef.Core.Actors

let actorHelper (x: int) : int =
    let _me : ActorRef<int> = Actor.self ()
    x + 1

let bad () =
    let h = actorHelper
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (h i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R7_A10e_RecordHeldActorHelperInClonedFrame_CCS8366' 'CCS8366' @'
module R7A10e
open Clef.Core.Actors

type HB = { F : int -> int }

let actorHelper (x: int) : int =
    let _me : ActorRef<int> = Actor.self ()
    x + 1

let bad () =
    let b = { F = actorHelper }
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (b.F i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R7_A10f_CapturedActorHelperPassedInClonedFrame_CCS8366' 'CCS8366' @'
module R7A10f
open Clef.Core.Actors

let actorHelper (x: int) : int =
    let _me : ActorRef<int> = Actor.self ()
    x + 1

let apply (fn: int -> int) (x: int) : int = fn x

let bad () =
    let h = actorHelper
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (apply h i))
    DCont.cloneFrame f
'@

    # R7-BUG-07: with-override masking in acFrameBadCaptureAt (no FP CCS8366)
    RunPositiveCheck 'R7_A11_CopyUpdateOverridesNonCopyableClosure_Clean' @'
module R7A11
open Clef.Core.Actors

type FR = { F : unit -> int; N : int }

let good (v: View<int>) =
    let r1 = { F = (fun () -> v.[0]); N = 1 }
    let r2 = { r1 with F = (fun () -> 0) }
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (r2.F () + r2.N + i))
    DCont.cloneFrame f
'@

    # R7-BUG-05: branch-valued If/Match/Block across acInAliasClassAt, acMayBeIntrinsicAt, acRetiredBefore
    RunNegativeCode 'R7_A12_IfSelectedFrameDoubleResume_CCS8365' 'CCS8365' @'
module R7A12
open Clef.Core.Actors

let bad (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let g = if c then f1 else f2
    let a = DCont.resume g 1
    a + DCont.resume f1 2
'@

    RunNegativeCode 'R7_A13_IfSelectedTokenDoubleReply_CCS8369' 'CCS8369' @'
module R7A13
open Clef.Core.Actors

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let t = if c then tok1 else tok2
    ReplyToken.reply t 1
    ReplyToken.reply tok1 2
    ReplyToken.reply tok2 3
'@

    RunNegativeCode 'R7_A21_IfSelectedSelfWait_CLEF7009' 'CLEF7009' @'
module R7A21
open Clef.Core.Actors

let bad (other: ActorRef<int>) (c: bool) : Result<int, RpcFault> =
    let t = if c then Actor.self () else other
    Actor.postAndReply t 1
'@

    RunNegativeCode 'R7_A22_MatchSelectedSelfWait_CLEF7009' 'CLEF7009' @'
module R7A22
open Clef.Core.Actors

let bad (other: ActorRef<int>) (x: int) : Result<int, RpcFault> =
    let t = match x with | 0 -> other | _ -> Actor.self ()
    Actor.postAndReply t 1
'@

    RunNegativeCode 'R7_A23_IfSelectedRetiredTokenSend_CCS8374' 'CCS8374' @'
module R7A23
open Clef.Core.Actors

let bad (tok1: IncarnationToken) (tok2: IncarnationToken) (c: bool) =
    let t = if c then tok1 else tok2
    Prospero.retireToken tok1
    Actor.sendWithToken t 1
'@

    # R7-BUG-01: nested record alias precision & double-use without spurious CCS8368
    RunPositiveCheck 'R7_A15b_NestedRecordInnerAliasReply_Clean' @'
module R7A15b
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let good (o: Outer) =
    let x = o.Inner
    ReplyToken.reply x.Tok 1
'@

    RunNegativeCode 'R7_A15c_NestedRecordLeafAliasReply_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R7A15c
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let good (o: Outer) =
    let t = o.Inner.Tok
    ReplyToken.reply t 1
'@

    RunPositiveCheck 'R7_A15c_NestedRecordLeafAliasReply_Clean' @'
module R7A15c
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let good (o: Outer) =
    let t = { o.Inner.Tok }
    ReplyToken.reply t 1
'@

    RunPositiveCheck 'R7_A15d_NestedRecordInnerAliasHandoff_Clean' @'
module R7A15d
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let consumeBox (b: TokBox) =
    ReplyToken.reply b.Tok 1

let good (o: Outer) =
    let x = o.Inner
    consumeBox x
'@

    RunNegativeCodes 'R7_A15e_NestedRecordAliasDoubleReplyOnlyCCS8369' @('CCS8369', 'CLEF4049') @'
module R7A15e
open Clef.Core.Actors

type TokBox = { Tok : ReplyToken<int> }
type Outer = { Tag : int; Inner : TokBox }

let bad (o: Outer) =
    let t = o.Inner.Tok
    ReplyToken.reply t 1
    ReplyToken.reply o.Inner.Tok 2
'@

    # R7 precision guards
    RunPositiveCheck 'R7_G01_OptionSomeThenWildcard_Clean' @'
module R7G01
open Clef.Core.Actors

let good (o: ReplyToken<int> option) =
    match o with
    | Some t -> ReplyToken.reply t 1
    | _ -> ()
'@

    RunPositiveCheck 'R7_G02_ResultOkTokenErrIntWildcard_Clean' @'
module R7G02
open Clef.Core.Actors

let good (r: Result<ReplyToken<int>, int>) =
    match r with
    | Ok t -> ReplyToken.reply t 1
    | _ -> ()
'@

    RunNegativeCode 'R7_G03_GuardedSomeThenWildcard_CCS8368' 'CCS8368' @'
module R7G03
open Clef.Core.Actors

let bad (o: ReplyToken<int> option) (c: bool) =
    match o with
    | Some t when c -> ReplyToken.reply t 1
    | _ -> ()
'@

    RunPositiveCheck 'R7_G04_TellIfPureSiblingField_Clean' @'
module R7G04
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type FR2 = { F : unit -> int; G : unit -> int }

let good (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let rec1 = if c then { F = (fun () -> 0); G = (fun () -> h.Ptr) } else { F = (fun () -> 0); G = (fun () -> 0) }
    Actor.tell r rec1.F
'@

    RunPositiveCheck 'R7_G05_NestedRecordMultiTokenBothConsumed_Clean' @'
module R7G05
open Clef.Core.Actors

type TokBox2 = { Tok1 : ReplyToken<int>; Tok2 : ReplyToken<int> }
type Outer2 = { Inner : TokBox2 }

let good (o: Outer2) =
    ReplyToken.reply o.Inner.Tok1 1
    ReplyToken.reply o.Inner.Tok2 2
'@

    RunNegativeCode 'R7_G06_NestedRecordMultiTokenDropSecond_CCS8368' 'CCS8368' @'
module R7G06
open Clef.Core.Actors

type TokBox2 = { Tok1 : ReplyToken<int>; Tok2 : ReplyToken<int> }
type Outer2 = { Inner : TokBox2 }

let bad (o: Outer2) =
    ReplyToken.reply o.Inner.Tok1 1
'@

    # =====================================================================
    # Round-8 Adversarial Red-Team Probes (R8-BUG-01 .. R8-BUG-05)
    # =====================================================================

    # R8-BUG-01: PatOr / PatAnd in acPatTokenBindersAt and top-level wildcard check
    RunNegativeCode 'R8_A01_PatOrResultWildcards_CCS8368' 'CCS8368' @'
module R8A01
open Clef.Core.Actors

let bad (r: Result<ReplyToken<int>, ReplyToken<int>>) =
    match r with
    | Ok _ | Error _ -> ()
'@

    RunNegativeCode 'R8_A02_PatOrTupleWildcards_CCS8368' 'CCS8368' @'
module R8A02
open Clef.Core.Actors

let bad (p: int * ReplyToken<int>) =
    match p with
    | (0, _) | (_, _) -> ()
'@

    RunNegativeCode 'R8_A03_PatOrSharedBinderDropped_CCS8368' 'CCS8368' @'
module R8A03
open Clef.Core.Actors

type Msg =
    | Ask1 of ReplyToken<int>
    | Ask2 of ReplyToken<int>
    | Ping of int

let bad (m: Msg) =
    match m with
    | Ask1 t | Ask2 t -> ()
    | Ping _ -> ()
'@

    RunNegativeCode 'R8_A04_PatOrSharedBinderDoubleReply_CCS8369' 'CCS8369' @'
module R8A04
open Clef.Core.Actors

type Msg =
    | Ask1 of ReplyToken<int>
    | Ask2 of ReplyToken<int>
    | Ping of int

let bad (m: Msg) =
    match m with
    | Ask1 t | Ask2 t ->
        ReplyToken.reply t 1
        ReplyToken.reply t 2
    | Ping _ -> ()
'@

    RunNegativeCode 'R8_A05_PatOrNoneOrWildcardUncovered_CCS8368' 'CCS8368' @'
module R8A05
open Clef.Core.Actors

let bad (o: ReplyToken<int> option) =
    match o with
    | None | _ -> ()
'@

    RunPositiveCheck 'R8_A08_PatOrSharedBinderConsumedOnce_Clean' @'
module R8A08
open Clef.Core.Actors

type Msg =
    | Ask1 of ReplyToken<int>
    | Ask2 of ReplyToken<int>
    | Ping of int

let good (m: Msg) =
    match m with
    | Ask1 t | Ask2 t -> ReplyToken.reply t 1
    | Ping _ -> ()
'@

    RunNegativeCode 'R8_A01b_PatAndNestedWildcard_CCS8368' 'CCS8368' @'
module R8A01b
open Clef.Core.Actors

let bad (o: ReplyToken<int> option) =
    match o with
    | Some _ & _ -> ()
    | None -> ()
'@

    RunPositiveCheck 'R8_A08b_PatAndBoundWithWildcard_Clean' @'
module R8A08b
open Clef.Core.Actors

let good (o: ReplyToken<int> option) =
    match o with
    | Some t & _ -> ReplyToken.reply t 1
    | None -> ()
'@

    RunPositiveCheck 'R8_A08c_PatOrSomeCoveredThenNoneOrWildcard_Clean' @'
module R8A08c
open Clef.Core.Actors

let good (o: ReplyToken<int> option) =
    match o with
    | Some t -> ReplyToken.reply t 1
    | None | _ -> ()
'@

    # R8-BUG-02: Branch-valued (If/Match/Block) and let mutable callees
    RunNegativeCode 'R8_P17_IfClosureCalleeSelfWait_CLEF7009' 'CLEF7009' @'
module R8P17
open Clef.Core.Actors

let bad (c: bool) : Result<int, RpcFault> =
    let h = if c then (fun (r: ActorRef<int>) -> Actor.postAndReply r 1) else (fun (_: ActorRef<int>) -> Ok 0)
    h (Actor.self ())
'@

    RunNegativeCode 'R8_P17b_BlockBoundCalleeSelfWait_CLEF7009' 'CLEF7009' @'
module R8P17b
open Clef.Core.Actors

let waitOn (r: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReply r 1

let bad () : Result<int, RpcFault> =
    let h = (let _k = 1 in waitOn)
    h (Actor.self ())
'@

    RunNegativeCode 'R8_B01_IfBoundCalleeSelfWait_CLEF7009' 'CLEF7009' @'
module R8B01
open Clef.Core.Actors

let waitOn (r: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReply r 1

let noop (r: ActorRef<int>) : Result<int, RpcFault> =
    let _ = r
    Ok 0

let bad (c: bool) : Result<int, RpcFault> =
    let h = if c then waitOn else noop
    h (Actor.self ())
'@

    RunNegativeCode 'R8_B02_MatchBoundCalleeSelfWait_CLEF7009' 'CLEF7009' @'
module R8B02
open Clef.Core.Actors

let waitOn (r: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReply r 1

let noop (r: ActorRef<int>) : Result<int, RpcFault> =
    let _ = r
    Ok 0

let bad (x: int) : Result<int, RpcFault> =
    let h = match x with | 0 -> noop | _ -> waitOn
    h (Actor.self ())
'@

    RunNegativeCode 'R8_B06_MutableCalleeSelfWait_CLEF7009' 'CLEF7009' @'
module R8B06
open Clef.Core.Actors

let waitOn (r: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReply r 1

let noop (r: ActorRef<int>) : Result<int, RpcFault> =
    let _ = r
    Ok 0

let bad (c: bool) : Result<int, RpcFault> =
    let mutable h = noop
    if c then h <- waitOn
    h (Actor.self ())
'@

    RunNegativeCode 'R8_B10_TransitiveBranchDispatchSelfWait_CLEF7009' 'CLEF7009' @'
module R8B10
open Clef.Core.Actors

let waitOn (r: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReply r 1

let noop (r: ActorRef<int>) : Result<int, RpcFault> =
    let _ = r
    Ok 0

let dispatch (c: bool) (r: ActorRef<int>) : Result<int, RpcFault> =
    let h = if c then waitOn else noop
    h r

let bad (c: bool) : Result<int, RpcFault> =
    dispatch c (Actor.self ())
'@

    RunNegativeCodes 'R8_B04_BranchCalleeDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R8B04
open Clef.Core.Actors

let consume (t: ReplyToken<int>) =
    ReplyToken.reply t 1

let bad (tok: ReplyToken<int>) (cb: ReplyToken<int> -> unit) (c: bool) =
    let h = if c then consume else cb
    h tok
    ReplyToken.reply tok 2
'@

    RunNegativeCodes 'R8_B04b_MutableCalleeDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R8B04b
open Clef.Core.Actors

let consume (t: ReplyToken<int>) =
    ReplyToken.reply t 1

let bad (tok: ReplyToken<int>) (cb: ReplyToken<int> -> unit) (c: bool) =
    let mutable h = cb
    if c then h <- consume
    h tok
    ReplyToken.reply tok 2
'@

    RunNegativeCode 'R8_B05_BranchBothConsumeReply_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R8B05
open Clef.Core.Actors

let consumeA (t: ReplyToken<int>) =
    ReplyToken.reply t 1

let consumeB (t: ReplyToken<int>) =
    ReplyToken.reply t 2

let good (tok: ReplyToken<int>) (c: bool) =
    let h = if c then consumeA else consumeB
    h tok
'@

    RunPositiveCheck 'R8_B05_BranchBothConsumeReply_Clean' @'
module R8B05
open Clef.Core.Actors

let consumeA (t: ReplyToken<int>) =
    ReplyToken.reply t 1

let consumeB (t: ReplyToken<int>) =
    ReplyToken.reply t 2

let good (tok: ReplyToken<int>) (c: bool) =
    let h = if c then consumeA else consumeB
    h ({ tok })
'@

    RunNegativeCode 'R8_B07_BranchCalleeOpaqueFfiFuel_CCS8372' 'CCS8372' @'
module R8B07
open Clef.Core.Actors

[<FidelityExtern("c", "getchar", Ret = Sint32)>]
val readChar () : int

let pureZero () : int = 0

let bad (c: bool) : Result<int, RpcFault> =
    Actor.turnStrictFuel 8 (fun () ->
        let f = if c then readChar else pureZero
        f ())
'@

    RunNegativeCode 'R8_B08_BranchCalleeActorPlaneInClonedFrame_CCS8366' 'CCS8366' @'
module R8B08
open Clef.Core.Actors

let actorHelper (x: int) : int =
    let _me : ActorRef<int> = Actor.self ()
    x + 1

let pureHelper (x: int) : int = x + 1

let bad (c: bool) =
    let h = if c then actorHelper else pureHelper
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (h i))
    DCont.cloneFrame f
'@

    # R8-BUG-03: acFrameBadCaptureAt branch-valued composites + opaque fn-bearing params
    RunPositiveCheck 'R8_P25_CopyUpdateOverridesBranchBaseClosure_Clean' @'
module R8P25
open Clef.Core.Actors

type FR = { F : unit -> int; N : int }

let good (v: View<int>) (c: bool) =
    let r1 = if c then { F = (fun () -> v.[0]); N = 1 } else { F = (fun () -> 0); N = 2 }
    let r2 = { r1 with F = (fun () -> 0) }
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (r2.F () + r2.N + i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R8_F02_BranchRecordBadClosureCapture_CCS8366' 'CCS8366' @'
module R8F02
open Clef.Core.Actors

type FR = { F : unit -> int; N : int }

let bad (v: View<int>) (c: bool) =
    let r = if c then { F = (fun () -> v.[0]); N = 1 } else { F = (fun () -> 0); N = 2 }
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (r.F () + i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R8_F03_MatchRecordBadClosureCapture_CCS8366' 'CCS8366' @'
module R8F03
open Clef.Core.Actors

type FR = { F : unit -> int; N : int }

let bad (v: View<int>) (x: int) =
    let r = match x with | 0 -> { F = (fun () -> v.[0]); N = 1 } | _ -> { F = (fun () -> 0); N = 2 }
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (r.F () + i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R8_F04_LetTupIfBadClosureCapture_CCS8366' 'CCS8366' @'
module R8F04
open Clef.Core.Actors

let bad (v: View<int>) (c: bool) =
    let (g, _) = if c then ((fun () -> v.[0]), 1) else ((fun () -> 0), 2)
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (g () + i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R8_F06_OpaqueFnRecordParamCapture_CCS8366' 'CCS8366' @'
module R8F06
open Clef.Core.Actors

type Box = { F : unit -> int; N : int }

let bad (b: Box) =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (b.F () + i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R8_F07_OpaqueFnTupleParamCapture_CCS8366' 'CCS8366' @'
module R8F07
open Clef.Core.Actors

let bad (p: (unit -> int) * int) =
    let f = DCont.frame 1 (fun i ->
        let (g, n) = p
        DCont.suspend 1 (g () + n + i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R8_F08_OpaqueFnOptionParamCapture_CCS8366' 'CCS8366' @'
module R8F08
open Clef.Core.Actors

let bad (o: (unit -> int) option) =
    let f = DCont.frame 1 (fun i ->
        let v = match o with | Some g -> g () | None -> 0
        DCont.suspend 1 (v + i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'R8_F09_OpaqueFnUnionParamCapture_CCS8366' 'CCS8366' @'
module R8F09
open Clef.Core.Actors

type FnBox =
    | Wrap of (unit -> int)
    | Empty

let bad (u: FnBox) =
    let f = DCont.frame 1 (fun i ->
        let v = match u with | Wrap g -> g () | Empty -> 0
        DCont.suspend 1 (v + i))
    DCont.cloneFrame f
'@

    RunPositiveCheck 'R8_F10_PureDataRecordParamCapture_Clean' @'
module R8F10
open Clef.Core.Actors

type Pt = { A : int; B : int }

let good (p: Pt) =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (p.A + p.B + i))
    DCont.cloneFrame f
'@

    # R8-BUG-04: Bounded projection stack across If/Match/Block/let mutable
    RunNegativeCode 'R8_E01_IfNestedInnerRetireThenSend_CCS8374' 'CCS8374' @'
module R8E01
open Clef.Core.Actors

type InnerRec = { T : IncarnationToken }
type OuterRec = { Inner : InnerRec }

let bad (o1: OuterRec) (o2: OuterRec) (c: bool) =
    let x = if c then o1.Inner else o2.Inner
    Prospero.retireToken o1.Inner.T
    Actor.sendWithToken x.T 1
'@

    RunNegativeCode 'R8_E02_MutableNestedInnerRetireThenSend_CCS8374' 'CCS8374' @'
module R8E02
open Clef.Core.Actors

type InnerRec = { T : IncarnationToken }
type OuterRec = { Inner : InnerRec }

let bad (o1: OuterRec) (o2: OuterRec) =
    let mutable x = o1.Inner
    x <- o2.Inner
    Prospero.retireToken o1.Inner.T
    Actor.sendWithToken x.T 1
'@

    RunNegativeCode 'R8_E03_MatchNestedInnerRetireThenSend_CCS8374' 'CCS8374' @'
module R8E03
open Clef.Core.Actors

type InnerRec = { T : IncarnationToken }
type OuterRec = { Inner : InnerRec }

let bad (o1: OuterRec) (o2: OuterRec) (k: int) =
    let x = match k with | 0 -> o1.Inner | _ -> o2.Inner
    Prospero.retireToken o1.Inner.T
    Actor.sendWithToken x.T 1
'@

    RunNegativeCode 'R8_G03_IfRecordFieldFrameDoubleResume_CCS8365' 'CCS8365' @'
module R8G03
open Clef.Core.Actors

type FBox = { F : int -> int }

let bad (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let b = if c then { F = f1 } else { F = f2 }
    let a = DCont.resume b.F 1
    a + DCont.resume f1 2
'@

    RunNegativeCode 'R8_G04_IfLetTupFrameDoubleResume_CCS8365' 'CCS8365' @'
module R8G04
open Clef.Core.Actors

let bad (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let (g, _) = if c then (f1, 1) else (f2, 2)
    let a = DCont.resume g 1
    a + DCont.resume f1 2
'@

    RunNegativeCodes 'R8_G06b_IfRecordFieldTokenDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R8G06b
open Clef.Core.Actors

type TBox = { T : ReplyToken<int> }

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let b = if c then { T = tok1 } else { T = tok2 }
    ReplyToken.reply b.T 1
    ReplyToken.reply tok1 2
    ReplyToken.reply tok2 3
'@

    RunNegativeCodes 'R8_G07_IfLetTupTokenDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R8G07
open Clef.Core.Actors

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let (t, _) = if c then (tok1, 1) else (tok2, 2)
    ReplyToken.reply t 1
    ReplyToken.reply tok1 2
    ReplyToken.reply tok2 3
'@

    RunNegativeCodes 'R8_G08_IfMatchArmTokenDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R8G08
open Clef.Core.Actors

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let opt = if c then Some tok1 else Some tok2
    match opt with
    | Some t -> ReplyToken.reply t 1
    | None -> ()
    ReplyToken.reply tok1 2
    ReplyToken.reply tok2 3
'@

    RunNegativeCode 'R8_G09_IfRecordFieldRetiredTokenSend_CCS8374' 'CCS8374' @'
module R8G09
open Clef.Core.Actors

type IncBox = { T : IncarnationToken }

let bad (tok1: IncarnationToken) (tok2: IncarnationToken) (c: bool) =
    let b = if c then { T = tok1 } else { T = tok2 }
    Prospero.retireToken tok1
    Actor.sendWithToken b.T 1
'@

    RunNegativeCode 'R8_G10_IfLetTupRetiredTokenSend_CCS8374' 'CCS8374' @'
module R8G10
open Clef.Core.Actors

let bad (tok1: IncarnationToken) (tok2: IncarnationToken) (c: bool) =
    let (t, _) = if c then (tok1, 1) else (tok2, 2)
    Prospero.retireToken tok1
    Actor.sendWithToken t 1
'@

    RunNegativeCode 'R8_G11_IfMatchArmRetiredTokenSend_CCS8374' 'CCS8374' @'
module R8G11
open Clef.Core.Actors

let bad (tok1: IncarnationToken) (tok2: IncarnationToken) (c: bool) =
    let opt = if c then Some tok1 else Some tok2
    Prospero.retireToken tok1
    match opt with
    | Some t -> Actor.sendWithToken t 1
    | None -> Ok ()
'@

    RunNegativeCode 'R8_G12_IfRecordFieldSelfWait_CLEF7009' 'CLEF7009' @'
module R8G12
open Clef.Core.Actors

type RBox = { Target : ActorRef<int> }

let bad (other: ActorRef<int>) (c: bool) : Result<int, RpcFault> =
    let b = if c then { Target = Actor.self () } else { Target = other }
    Actor.postAndReply b.Target 1
'@

    RunNegativeCode 'R8_G13_IfLetTupSelfWait_CLEF7009' 'CLEF7009' @'
module R8G13
open Clef.Core.Actors

let bad (other: ActorRef<int>) (c: bool) : Result<int, RpcFault> =
    let (t, _) = if c then (Actor.self (), 1) else (other, 2)
    Actor.postAndReply t 1
'@

    # R8-BUG-05: acForeignAt projection composition, type early-out, and branch with-override masking
    RunPositiveCheck 'R8_D01_TellIfNestedSafeField_Clean' @'
module R8D01
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type Inner = { Safe : unit -> int; Bad : unit -> int }
type Outer = { Inner : Inner }

let good (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let o = if c then { Inner = { Safe = (fun () -> 0); Bad = (fun () -> h.Ptr) } } else { Inner = { Safe = (fun () -> 1); Bad = (fun () -> 2) } }
    Actor.tell r o.Inner.Safe
'@

    RunPositiveCheck 'R8_D02_TellIfLetTupInnerSafeField_Clean' @'
module R8D02
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type Inner = { Safe : unit -> int; Bad : unit -> int }

let good (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let (inner, _) = if c then ({ Safe = (fun () -> 0); Bad = (fun () -> h.Ptr) }, 1) else ({ Safe = (fun () -> 1); Bad = (fun () -> 2) }, 2)
    Actor.tell r inner.Safe
'@

    RunPositiveCheck 'R8_D03_TellIfMatchArmInnerSafeField_Clean' @'
module R8D03
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type Inner = { Safe : unit -> int; Bad : unit -> int }

let good (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let opt = if c then Some { Safe = (fun () -> 0); Bad = (fun () -> h.Ptr) } else None
    match opt with
    | Some x -> Actor.tell r x.Safe
    | None -> Ok ()
'@

    RunPositiveCheck 'R8_D04_TellBranchBaseCopyUpdateOverridesHandle_Clean' @'
module R8D04
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type FR = { F : unit -> int; N : int }

let good (r: ActorRef<FR>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let r1 = if c then { F = (fun () -> h.Ptr); N = 1 } else { F = (fun () -> 0); N = 2 }
    let r2 = { r1 with F = (fun () -> 0) }
    Actor.tell r r2
'@

    RunNegativeCode 'R8_D05_TellBranchBaseCopyUpdateLeavesBadSibling_CCS8371' 'CCS8371' @'
module R8D05
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type FR2 = { F : unit -> int; G : unit -> int }

let bad (r: ActorRef<FR2>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let r1 = if c then { F = (fun () -> h.Ptr); G = (fun () -> h.Ptr) } else { F = (fun () -> 0); G = (fun () -> 0) }
    let r2 = { r1 with F = (fun () -> 0) }
    Actor.tell r r2
'@

    RunNegativeCode 'R8_P21_TellIfNestedBadField_CCS8371' 'CCS8371' @'
module R8P21
open Clef.Core.Actors

type CHandle : struct = { Ptr : int }
type Inner = { Safe : unit -> int; Bad : unit -> int }
type Outer = { Inner : Inner }

let bad (r: ActorRef<unit -> int>) (h: CHandle) (c: bool) : Result<unit, RpcFault> =
    let o = if c then { Inner = { Safe = (fun () -> 0); Bad = (fun () -> h.Ptr) } } else { Inner = { Safe = (fun () -> 1); Bad = (fun () -> 2) } }
    Actor.tell r o.Inner.Bad
'@

    # =====================================================================
    # Round-9 Adversarial Red-Team Regression Pins (R9-BUG-01 .. R9-BUG-05)
    # =====================================================================

    # R9-BUG-01: Fail-Closed Parity on pDepth >= AC_FLD_PATH_MAX in acScanActorPlaneAt, acScanOpaqueAt, acWaitMaskAt, acParamMaskOfAt
    RunNegativeCode 'R9_B3_01_Depth17CalleeActorPlaneClone_CCS8366' 'CCS8366' @'
module R9B301
open Clef.Core.Actors

type L1 = { F1 : unit -> int }
type L2 = { F2 : L1 }
type L3 = { F3 : L2 }
type L4 = { F4 : L3 }
type L5 = { F5 : L4 }
type L6 = { F6 : L5 }
type L7 = { F7 : L6 }
type L8 = { F8 : L7 }
type L9 = { F9 : L8 }
type L10 = { F10 : L9 }
type L11 = { F11 : L10 }
type L12 = { F12 : L11 }
type L13 = { F13 : L12 }
type L14 = { F14 : L13 }
type L15 = { F15 : L14 }
type L16 = { F16 : L15 }
type L17 = { F17 : L16 }

let actorOp () : int =
    let _ : ActorRef<int> = Actor.self ()
    0

let pureOp () : int = 1

let bad (c: bool) =
    let r =
        if c then
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = actorOp } } } } } } } } } } } } } } } } }
        else
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = pureOp } } } } } } } } } } } } } } } } }
    let f = DCont.frame 1 (fun i ->
        let _ = r.F17.F16.F15.F14.F13.F12.F11.F10.F9.F8.F7.F6.F5.F4.F3.F2.F1 ()
        DCont.suspend 1 i)
    DCont.cloneFrame f
'@

    RunPositiveCheck 'R9_B3_01_Depth16PureCalleeClone_Clean' @'
module R9B301Pos
open Clef.Core.Actors

type L1 = { F1 : unit -> int }
type L2 = { F2 : L1 }
type L3 = { F3 : L2 }
type L4 = { F4 : L3 }
type L5 = { F5 : L4 }
type L6 = { F6 : L5 }
type L7 = { F7 : L6 }
type L8 = { F8 : L7 }
type L9 = { F9 : L8 }
type L10 = { F10 : L9 }
type L11 = { F11 : L10 }
type L12 = { F12 : L11 }
type L13 = { F13 : L12 }
type L14 = { F14 : L13 }
type L15 = { F15 : L14 }
type L16 = { F16 : L15 }

let pureOp1 () : int = 1
let pureOp2 () : int = 2

let good (c: bool) =
    let r =
        if c then
            { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = pureOp1 } } } } } } } } } } } } } } } }
        else
            { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = pureOp2 } } } } } } } } } } } } } } } }
    let f = DCont.frame 1 (fun i ->
        let _ = r.F16.F15.F14.F13.F12.F11.F10.F9.F8.F7.F6.F5.F4.F3.F2.F1 ()
        DCont.suspend 1 i)
    DCont.cloneFrame f
'@

    RunNegativeCode 'R9_B2_04_Depth17SelfWaitCallee_CLEF7009' 'CLEF7009' @'
module R9B204
open Clef.Core.Actors

type L1 = { F1 : ActorRef<int> -> Result<int, RpcFault> }
type L2 = { F2 : L1 }
type L3 = { F3 : L2 }
type L4 = { F4 : L3 }
type L5 = { F5 : L4 }
type L6 = { F6 : L5 }
type L7 = { F7 : L6 }
type L8 = { F8 : L7 }
type L9 = { F9 : L8 }
type L10 = { F10 : L9 }
type L11 = { F11 : L10 }
type L12 = { F12 : L11 }
type L13 = { F13 : L12 }
type L14 = { F14 : L13 }
type L15 = { F15 : L14 }
type L16 = { F16 : L15 }
type L17 = { F17 : L16 }

let waitOn (t: ActorRef<int>) : Result<int, RpcFault> = Actor.postAndReply t 1
let noWait (_t: ActorRef<int>) : Result<int, RpcFault> = Ok 0

let bad (c: bool) : Result<int, RpcFault> =
    let r =
        if c then
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = waitOn } } } } } } } } } } } } } } } } }
        else
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = noWait } } } } } } } } } } } } } } } } }
    let me : ActorRef<int> = Actor.self ()
    r.F17.F16.F15.F14.F13.F12.F11.F10.F9.F8.F7.F6.F5.F4.F3.F2.F1 me
'@

    RunNegativeCode 'R9_B2_04b_Depth17SelfWaitParam_CLEF7009' 'CLEF7009' @'
module R9B204b
open Clef.Core.Actors

type R1 = { F1 : ActorRef<int> }
type R2 = { F2 : R1 }
type R3 = { F3 : R2 }
type R4 = { F4 : R3 }
type R5 = { F5 : R4 }
type R6 = { F6 : R5 }
type R7 = { F7 : R6 }
type R8 = { F8 : R7 }
type R9 = { F9 : R8 }
type R10 = { F10 : R9 }
type R11 = { F11 : R10 }
type R12 = { F12 : R11 }
type R13 = { F13 : R12 }
type R14 = { F14 : R13 }
type R15 = { F15 : R14 }
type R16 = { F16 : R15 }
type R17 = { F17 : R16 }

let waitDeep (t: ActorRef<int>) (other: ActorRef<int>) (c: bool) : Result<int, RpcFault> =
    let r =
        if c then
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = t } } } } } } } } } } } } } } } } }
        else
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = other } } } } } } } } } } } } } } } } }
    Actor.postAndReply r.F17.F16.F15.F14.F13.F12.F11.F10.F9.F8.F7.F6.F5.F4.F3.F2.F1 1

let bad (other: ActorRef<int>) (c: bool) : Result<int, RpcFault> =
    let me : ActorRef<int> = Actor.self ()
    waitDeep me other c
'@

    RunPositiveCheck 'R9_B2_04_Depth16PureCalleeSelfArg_Clean' @'
module R9B204Pos
open Clef.Core.Actors

type L1 = { F1 : ActorRef<int> -> Result<int, RpcFault> }
type L2 = { F2 : L1 }
type L3 = { F3 : L2 }
type L4 = { F4 : L3 }
type L5 = { F5 : L4 }
type L6 = { F6 : L5 }
type L7 = { F7 : L6 }
type L8 = { F8 : L7 }
type L9 = { F9 : L8 }
type L10 = { F10 : L9 }
type L11 = { F11 : L10 }
type L12 = { F12 : L11 }
type L13 = { F13 : L12 }
type L14 = { F14 : L13 }
type L15 = { F15 : L14 }
type L16 = { F16 : L15 }

let noWait1 (_t: ActorRef<int>) : Result<int, RpcFault> = Ok 1
let noWait2 (_t: ActorRef<int>) : Result<int, RpcFault> = Ok 2

let good (c: bool) : Result<int, RpcFault> =
    let r =
        if c then
            { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = noWait1 } } } } } } } } } } } } } } } }
        else
            { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = noWait2 } } } } } } } } } } } } } } } }
    let me : ActorRef<int> = Actor.self ()
    r.F16.F15.F14.F13.F12.F11.F10.F9.F8.F7.F6.F5.F4.F3.F2.F1 me
'@

    RunNegativeCode 'R9_B5_01a_Depth17OpaqueFfiTurnFuel_CCS8372' 'CCS8372' @'
module R9B501a
open Clef.Core.Actors

[<FidelityExtern("c", "getchar", Ret = Sint32)>]
val readChar () : int

type L1 = { F1 : int -> int }
type L2 = { F2 : L1 }
type L3 = { F3 : L2 }
type L4 = { F4 : L3 }
type L5 = { F5 : L4 }
type L6 = { F6 : L5 }
type L7 = { F7 : L6 }
type L8 = { F8 : L7 }
type L9 = { F9 : L8 }
type L10 = { F10 : L9 }
type L11 = { F11 : L10 }
type L12 = { F12 : L11 }
type L13 = { F13 : L12 }
type L14 = { F14 : L13 }
type L15 = { F15 : L14 }
type L16 = { F16 : L15 }
type L17 = { F17 : L16 }

let opaqueWrap (x: int) : int = readChar () + x
let pureFn (x: int) : int = x + 1

let bad (c: bool) : Result<int, RpcFault> =
    let r =
        if c then
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = opaqueWrap } } } } } } } } } } } } } } } } }
        else
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = pureFn } } } } } } } } } } } } } } } } }
    Actor.turnStrictFuel 100 (fun () -> r.F17.F16.F15.F14.F13.F12.F11.F10.F9.F8.F7.F6.F5.F4.F3.F2.F1 1)
'@

    RunFuelNotElided 'R9_B5_01b_Depth16PureTurnFuel_NoCCS8372' @'
module R9B501b
open Clef.Core.Actors

type L1 = { F1 : int -> int }
type L2 = { F2 : L1 }
type L3 = { F3 : L2 }
type L4 = { F4 : L3 }
type L5 = { F5 : L4 }
type L6 = { F6 : L5 }
type L7 = { F7 : L6 }
type L8 = { F8 : L7 }
type L9 = { F9 : L8 }
type L10 = { F10 : L9 }
type L11 = { F11 : L10 }
type L12 = { F12 : L11 }
type L13 = { F13 : L12 }
type L14 = { F14 : L13 }
type L15 = { F15 : L14 }
type L16 = { F16 : L15 }

let pureFn1 (x: int) : int = x + 1
let pureFn2 (x: int) : int = x + 2

let good (c: bool) : Result<int, RpcFault> =
    let r =
        if c then
            { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = pureFn1 } } } } } } } } } } } } } } } }
        else
            { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = pureFn2 } } } } } } } } } } } } } } } }
    Actor.turnStrictFuel 100 (fun () -> r.F16.F15.F14.F13.F12.F11.F10.F9.F8.F7.F6.F5.F4.F3.F2.F1 1)
'@

    # R9-BUG-02: NodeKind.PatArr support in pattern token/alias/projection walkers
    RunNegativeCode 'R9_B4_02a_PatArrDropBoundToken_CCS8368' 'CCS8368' @'
module R9B402a
open Clef.Core.Actors

let rec drain (xs: array<ReplyToken<int>>) =
    match xs with
    | [ t ] -> ReplyToken.reply t 1
    | other -> drain other

let bad (xs: array<ReplyToken<int>>) =
    match xs with
    | [ t ] -> ()
    | other -> drain other
'@

    RunNegativeCode 'R9_B4_02b_PatArrDoubleReply_CCS8369' 'CCS8369' @'
module R9B402b
open Clef.Core.Actors

let rec drain (xs: array<ReplyToken<int>>) =
    match xs with
    | [ t ] -> ReplyToken.reply t 1
    | other -> drain other

let bad (xs: array<ReplyToken<int>>) =
    match xs with
    | [ t ] ->
        ReplyToken.reply t 1
        ReplyToken.reply t 2
    | other -> drain other
'@

    RunNegativeCode 'R9_B4_02c_PatArrWildcardDrop_CCS8368' 'CCS8368' @'
module R9B402c
open Clef.Core.Actors

let rec drain (xs: array<ReplyToken<int>>) =
    match xs with
    | [ t ] -> ReplyToken.reply t 1
    | other -> drain other

let bad (xs: array<ReplyToken<int>>) =
    match xs with
    | [ _ ] -> ()
    | other -> drain other
'@

    RunNegativeCodes 'R9_B4_02d_PatArrLiteralAliasDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R9B402d
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    match [ tok ] with
    | [ t ] ->
        ReplyToken.reply t 1
        ReplyToken.reply tok 2
    | _ -> ReplyToken.reply tok 3
'@

    RunNegativeCodes 'R9_B4_02e_PatArrIfLitAliasDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R9B402e
open Clef.Core.Actors

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let xs = if c then [ tok1 ] else [ tok2 ]
    match xs with
    | [ t ] -> ReplyToken.reply t 1
    | [] -> ()
    ReplyToken.reply tok1 2
    ReplyToken.reply tok2 3
'@

    RunPositiveCheck 'R9_B4_02_Pos_PatArrReplyOnce_Clean' @'
module R9B402Pos
open Clef.Core.Actors

let rec drain (xs: array<ReplyToken<int>>) =
    match xs with
    | [ t ] -> ReplyToken.reply t 1
    | other -> drain other

let good (xs: array<ReplyToken<int>>) =
    match xs with
    | [ t ] -> ReplyToken.reply t 1
    | other -> drain other
'@

    # R9-BUG-03: PatAnd structural path aliasing & single canonical obligation inside same MatchArm
    RunNegativeCode 'R9_P07f_PatAndCtorPayloadDoubleReply_CCS8369' 'CCS8369' @'
module R9P07f
open Clef.Core.Actors

type Msg = Ask1 of ReplyToken<int> | NoTok

let bad (m: Msg) =
    match m with
    | Ask1 (t & u) ->
        ReplyToken.reply t 1
        ReplyToken.reply u 2
    | NoTok -> ()
'@

    RunPositiveCheck 'R9_P07g_PatAndWholeUnusedBindingReplyOnce_Clean' @'
module R9P07g
open Clef.Core.Actors

type Msg = Ask1 of ReplyToken<int> | NoTok

let good (m: Msg) =
    match m with
    | (Ask1 t & x) ->
        let _ = x
        ReplyToken.reply t 1
    | NoTok -> ()
'@

    RunNegativeCode 'R9_P07h_PatAndTupleSameSlotDoubleReply_CCS8369' 'CCS8369' @'
module R9P07h
open Clef.Core.Actors

let bad (p: ReplyToken<int> * int) =
    match p with
    | ((t, _) & (u, _)) ->
        ReplyToken.reply t 1
        ReplyToken.reply u 2
'@

    RunNegativeCode 'R9_B3_14_PatAndWholeCarrierDoubleConsume_CCS8369' 'CCS8369' @'
module R9B314
open Clef.Core.Actors

type Msg = Ask1 of ReplyToken<int> | NoTok

let consume (m: Msg) =
    match m with
    | Ask1 t -> ReplyToken.reply t 1
    | NoTok -> ()

let bad (m: Msg) =
    match m with
    | (Ask1 t & x) ->
        ReplyToken.reply t 1
        consume x
    | NoTok -> ()
'@

    RunNegativeCode 'R9_B2_11b_PatAndRetiredTokenAliasSend_CCS8374' 'CCS8374' @'
module R9B211b
open Clef.Core.Actors

type Wrap = W of IncarnationToken

let bad (w: Wrap) =
    match w with
    | W (t & u) ->
        Prospero.retireToken t
        Actor.sendWithToken u 1
'@

    RunPositiveCheck 'R9_B3_12_PatAndDisjointTupleSlots_Clean' @'
module R9B312
open Clef.Core.Actors

let good (p: ReplyToken<int> * ReplyToken<int>) =
    match p with
    | ((t, _) & (_, u)) ->
        ReplyToken.reply t 1
        ReplyToken.reply u 2
'@

    RunPositiveCheck 'R9_B3_13_PatAndWholeCarrierOnlyConsume_Clean' @'
module R9B313
open Clef.Core.Actors

type Msg = Ask1 of ReplyToken<int> | NoTok

let consume (m: Msg) =
    match m with
    | Ask1 t -> ReplyToken.reply t 1
    | NoTok -> ()

let good (m: Msg) =
    match m with
    | (Ask1 t & x) ->
        consume x
    | NoTok -> ()
'@

    # R9-BUG-04: acArgClassCountAt override masking for branch-valued Record with-bases
    RunNegativeCodes 'R9_B2_08a_IfRecordWithBaseDoubleToken_CCS8368_CCS8369' @('CCS8368', 'CCS8369', 'CLEF4049') @'
module R9B208a
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let bad (t1: ReplyToken<int>) (t2: ReplyToken<int>) (c: bool) =
    let baseRec = if c then { A = t1; B = t2 } else { A = t2; B = t1 }
    consumePair { baseRec with A = t1 }
'@

    RunNegativeCodes 'R9_B4_04_MatchRecordWithBaseDoubleToken_CCS8368_CCS8369' @('CCS8368', 'CCS8369', 'CLEF4049') @'
module R9B404
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let bad (t1: ReplyToken<int>) (t2: ReplyToken<int>) (k: int) =
    let baseRec = match k with | 0 -> { A = t1; B = t2 } | _ -> { A = t2; B = t1 }
    let r = { baseRec with A = t1 }
    consumePair r
'@

    RunNegativeCode 'R9_B4_04_Pos_IfRecordWithBaseOverridesDup_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R9B404Pos
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let good (t1: ReplyToken<int>) (t2: ReplyToken<int>) (c: bool) =
    let baseRec = if c then { A = t1; B = t2 } else { A = t1; B = t2 }
    consumePair { baseRec with A = t1 }
'@

    RunPositiveCheck 'R9_B4_04_Pos_IfRecordWithBaseOverridesDup_Clean' @'
module R9B404Pos
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let good (t1: ReplyToken<int>) (t2: ReplyToken<int>) (c: bool) =
    let baseRec = if c then { A = { t1 }; B = { t2 } } else { A = { t1 }; B = { t2 } }
    consumePair { baseRec with A = { t1 } }
'@

    # R9-BUG-05: acUseCntAt AC_EV_BIND propagation + AC_EV_ESCAPE override masking + branch-valued DCont.resume frame bodies
    RunPositiveCheck 'R9_P03b_IfBoundFrameSingleResume_Clean' @'
module R9P03b
open Clef.Core.Actors

let good (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let f = if c then f1 else f2
    DCont.resume f 10
'@

    RunPositiveCheck 'R9_B2_07a_IfBoundRecordFrameSingleResume_Clean' @'
module R9B207a
open Clef.Core.Actors

type FBox = { F : int -> int }

let good (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let b = if c then { F = f1 } else { F = f2 }
    DCont.resume b.F 10
'@

    RunPositiveCheck 'R9_B2_07b_MatchBoundFrameSingleResume_Clean' @'
module R9B207b
open Clef.Core.Actors

let good (k: int) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let f = match k with | 0 -> f1 | _ -> f2
    DCont.resume f 10
'@

    RunPositiveCheck 'R9_B2_07c_BlockBoundFrameSingleResume_Clean' @'
module R9B207c
open Clef.Core.Actors

let good () =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f =
        let _ = 0
        f1
    DCont.resume f 10
'@

    RunPositiveCheck 'R9_B3_10_IfRecordWithBaseOverrideEscapesSafe_Clean' @'
module R9B310
open Clef.Core.Actors

type FRec = { F : int -> int; N : int }

let sink (_r: FRec) : unit = ()

let good (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let pureFn : int -> int = fun x -> x + 1
    let b = if c then { F = f1; N = 1 } else { F = pureFn; N = 2 }
    sink { b with F = pureFn }
    DCont.resume f1 10
'@

    RunNegativeCode 'R9_B4_05_IfBoundFramesBothReplyToken_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R9B405
open Clef.Core.Actors

let good (tok: ReplyToken<int>) (c: bool) =
    let f1 = DCont.frame 1 (fun i ->
        ReplyToken.reply tok i
        DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i ->
        ReplyToken.reply tok (i + 1)
        DCont.suspend 1 (i + 1))
    let f = if c then f1 else f2
    DCont.resume f 10
'@

    RunPositiveCheck 'R9_B4_05_IfBoundFramesBothReplyToken_Clean' @'
module R9B405
open Clef.Core.Actors
type Captured = { Token: ReplyToken<int> }

let good (tok: ReplyToken<int>) (c: bool) =
    let captured = { Token = { tok } }
    let f1 = DCont.frame 1 (fun i ->
        ReplyToken.reply captured.Token i
        DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i ->
        ReplyToken.reply captured.Token (i + 1)
        DCont.suspend 1 (i + 1))
    let f = if c then f1 else f2
    DCont.resume f 10
'@

    RunNegativeCodes 'R9_B4_05_NegMissingReply_CCS8368' @('CCS8368', 'CLEF4049') @'
module R9B405Neg1
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) (c: bool) =
    let f1 = DCont.frame 1 (fun i ->
        ReplyToken.reply tok i
        DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i ->
        DCont.suspend 1 (i + 1))
    let f = if c then f1 else f2
    DCont.resume f 10
'@

    RunNegativeCodes 'R9_B4_05_NegDoubleResume_CCS8365_CCS8369' @('CCS8365', 'CCS8369', 'CLEF4049') @'
module R9B405Neg2
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) (c: bool) =
    let f1 = DCont.frame 1 (fun i ->
        ReplyToken.reply tok i
        DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i ->
        ReplyToken.reply tok (i + 1)
        DCont.suspend 1 (i + 1))
    let f = if c then f1 else f2
    let a = DCont.resume f 10
    a + DCont.resume f 20
'@

    RunNegativeCode 'R9_P03a_IfBoundFrameDoubleResume_CCS8365' 'CCS8365' @'
module R9P03a
open Clef.Core.Actors

let bad (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let f = if c then f1 else f2
    let a = DCont.resume f 1
    a + DCont.resume f 2
'@

    # R10-BUG-01: acArgClassCountAt projection stack + acCheckLocalCompositeBinding alias/literal projection check
    RunNegativeCodes 'R10_ADV_A1_LetTupIfRecordWithBaseDoubleToken_CCS8368_CCS8369' @('CCS8368', 'CCS8369', 'CLEF4049') @'
module R10AdvA1
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let (r, _) = if c then ({ A = tok1; B = tok2 }, 0) else ({ A = tok2; B = tok1 }, 0)
    consumePair { r with A = tok1 }
'@

    RunNegativeCodes 'R10_ADV_A2_FieldIfRecordWithBaseDoubleToken_CCS8368_CCS8369' @('CCS8368', 'CCS8369', 'CLEF4049') @'
module R10AdvA2
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }
type Outer = { Inner : Pair }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let b = if c then { Inner = { A = tok1; B = tok2 } } else { Inner = { A = tok2; B = tok1 } }
    consumePair { b.Inner with A = tok1 }
'@

    RunNegativeCodes 'R10_ADV_A3_MatchIfRecordWithBaseDoubleToken_CCS8368_CCS8369' @('CCS8368', 'CCS8369', 'CLEF4049') @'
module R10AdvA3
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let o = if c then Some { A = tok1; B = tok2 } else Some { A = tok2; B = tok1 }
    match o with
    | Some r -> consumePair { r with A = tok1 }
    | None ->
        ReplyToken.reply tok1 1
        ReplyToken.reply tok2 2
'@

    RunNegativeCodes 'R10_ADV_A4_LetTupIfRecordDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R10AdvA4
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let (r, _) = if c then ({ A = tok1; B = tok2 }, 0) else ({ A = tok2; B = tok1 }, 0)
    consumePair r
    ReplyToken.reply tok1 9
'@

    RunNegativeCode 'R10_ADV_A5_LetTupIfRecordConsumedOnce_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R10AdvA5
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let good (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let (r, _) = if c then ({ A = tok1; B = tok2 }, 0) else ({ A = tok2; B = tok1 }, 0)
    consumePair r
'@

    RunPositiveCheck 'R10_ADV_A5_LetTupIfRecordConsumedOnce_Clean' @'
module R10AdvA5
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let good (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let (r, _) = if c then ({ A = { tok1 }; B = { tok2 } }, 0) else ({ A = { tok2 }; B = { tok1 } }, 0)
    consumePair r
'@

    RunNegativeCode 'R10_ADV_A6_FieldIfRecordOverrideUnique_ImplicitCopy_CLEF4049' 'CLEF4049' @'
module R10AdvA6
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }
type Outer = { Inner : Pair }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let good (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let b = if c then { Inner = { A = tok1; B = tok2 } } else { Inner = { A = tok1; B = tok2 } }
    consumePair { b.Inner with A = tok1 }
'@

    RunPositiveCheck 'R10_ADV_A6_FieldIfRecordOverrideUnique_Clean' @'
module R10AdvA6
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }
type Outer = { Inner : Pair }

let consumePair (p: Pair) =
    ReplyToken.reply p.A 1
    ReplyToken.reply p.B 2

let good (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) (c: bool) =
    let b = if c then { Inner = { A = { tok1 }; B = { tok2 } } } else { Inner = { A = { tok1 }; B = { tok2 } } }
    consumePair { b.Inner with A = { tok1 } }
'@

    # R10-BUG-02: Projection-stack-aware AC_EV_ESCAPE walker
    RunNegativeCode 'R10_ADV_C1_LetTupIfRecordUpdateFrameEscape_CCS8365' 'CCS8365' @'
module R10AdvC1
open Clef.Core.Actors

type FRec = { F : int -> int; N : int }

let sink (_r: FRec) : unit = ()

let bad (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let (r, _) = if c then ({ F = f1; N = 1 }, 0) else ({ F = f2; N = 2 }, 0)
    sink { r with N = 9 }
    DCont.resume f1 10
'@

    RunNegativeCode 'R10_ADV_C2_FieldIfRecordUpdateFrameEscape_CCS8365' 'CCS8365' @'
module R10AdvC2
open Clef.Core.Actors

type FRec = { F : int -> int; N : int }
type Outer = { Inner : FRec }

let sink (_r: FRec) : unit = ()

let bad (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let b = if c then { Inner = { F = f1; N = 1 } } else { Inner = { F = f2; N = 2 } }
    sink { b.Inner with N = 9 }
    DCont.resume f1 10
'@

    RunNegativeCode 'R10_ADV_C3_MatchIfRecordUpdateFrameEscape_CCS8365' 'CCS8365' @'
module R10AdvC3
open Clef.Core.Actors

type FRec = { F : int -> int; N : int }

let sink (_r: FRec) : unit = ()

let bad (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let o = if c then Some { F = f1; N = 1 } else Some { F = f2; N = 2 }
    match o with
    | Some r -> sink { r with N = 9 }
    | None -> ()
    DCont.resume f1 10
'@

    RunNegativeCodes 'R10_ADV_C4_LetTupIfRecordUpdateTokenFrameEscape_CCS8365_CCS8369' @('CCS8365', 'CCS8369', 'CLEF4049') @'
module R10AdvC4
open Clef.Core.Actors

type FRec = { F : int -> int; N : int }

let sink (_r: FRec) : unit = ()

let bad (tok: ReplyToken<int>) (c: bool) =
    let f1 = DCont.frame 1 (fun i ->
        ReplyToken.reply tok i
        DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let (r, _) = if c then ({ F = f1; N = 1 }, 0) else ({ F = f2; N = 2 }, 0)
    sink { r with N = 9 }
    DCont.resume f1 10
'@

    RunPositiveCheck 'R10_ADV_C5_LetTupIfRecordOverridePureEscapesSafe_Clean' @'
module R10AdvC5
open Clef.Core.Actors

type FRec = { F : int -> int; N : int }

let sink (_r: FRec) : unit = ()

let good (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let pureFn : int -> int = fun x -> x + 1
    let (r, _) = if c then ({ F = f1; N = 1 }, 0) else ({ F = pureFn; N = 2 }, 0)
    sink { r with F = pureFn }
    DCont.resume f1 10
'@

    RunPositiveCheck 'R10_ADV_E6_NestedTupleProjectedFrameReturnedOnce_Clean' @'
module R10AdvE6
open Clef.Core.Actors

let good (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let (p, _) = if c then ((f1, 0), 0) else ((f2, 0), 0)
    p
'@

    RunNegativeCode 'R10_ADV_E7_NestedTupleProjectedFrameEscapedAndResumed_CCS8365' 'CCS8365' @'
module R10AdvE7
open Clef.Core.Actors

let sink (_p: (int -> int) * int) : unit = ()

let bad (c: bool) =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let (p, _) = if c then ((f1, 0), 0) else ((f2, 0), 0)
    sink p
    DCont.resume f1 10
'@

    # R10-BUG-03: Composite NodeKind.Let bindings & discarded fresh token-producing calls
    RunNegativeCode 'R10_ADV_D1b_LetCompositeRecordCallDropped_CCS8368' 'CCS8368' @'
module R10AdvD1b
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let bad (makePair: unit -> Pair) =
    let r = makePair ()
    ()
'@

    RunNegativeCode 'R10_ADV_D2b_LetCompositeRecordCallDoubleReply_CCS8369' 'CCS8369' @'
module R10AdvD2b
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let bad (makePair: unit -> Pair) =
    let r = makePair ()
    ReplyToken.reply r.A 1
    ReplyToken.reply r.A 2
    ReplyToken.reply r.B 3
'@

    RunNegativeCode 'R10_ADV_D3b_LetCompositeTupleCallDropped_CCS8368' 'CCS8368' @'
module R10AdvD3b
open Clef.Core.Actors

let bad (makeTup: unit -> ReplyToken<int> * int) =
    let p = makeTup ()
    ()
'@

    RunNegativeCode 'R10_ADV_D4b_LetCompositeRecordCallPartialDrop_CCS8368' 'CCS8368' @'
module R10AdvD4b
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let bad (makePair: unit -> Pair) =
    let r = makePair ()
    ReplyToken.reply r.A 1
'@

    RunPositiveCheck 'R10_ADV_D5b_LetCompositeRecordCallBothReplied_Clean' @'
module R10AdvD5b
open Clef.Core.Actors

type Pair = { A : ReplyToken<int>; B : ReplyToken<int> }

let good (makePair: unit -> Pair) =
    let r = makePair ()
    ReplyToken.reply r.A 1
    ReplyToken.reply r.B 2
'@

    RunNegativeCode 'R10_ADV_D6_WildcardLetFreshTokenCall_CCS8368' 'CCS8368' @'
module R10AdvD6
open Clef.Core.Actors

let bad (makeTok: unit -> ReplyToken<int>) =
    let _ = makeTok ()
    ()
'@

    RunNegativeCode 'R10_ADV_D7_DiscardedBlockStmtFreshTokenCall_CCS8368' 'CCS8368' @'
module R10AdvD7
open Clef.Core.Actors

let bad (makeTok: unit -> ReplyToken<int>) =
    makeTok ()
    ()
'@

    RunNegativeCode 'R10_ADV_D8_IgnoreFreshTokenCall_CCS8368' 'CCS8368' @'
module R10AdvD8
open Clef.Core.Actors

let bad (makeTok: unit -> ReplyToken<int>) =
    ignore (makeTok ())
'@

    # R10-BUG-04: acCollectFrameBodiesAt depth-17 / rem=0 fail-closed overflow
    RunPositiveCheck 'R10_ADV_F1_OpaqueParamResumeThenReply_Clean' @'
module R10AdvF1
open Clef.Core.Actors

let good (g: int -> int) (tok: ReplyToken<int>) =
    let _ = DCont.resume g 1
    ReplyToken.reply tok 99
'@

    RunNegativeCodes 'R10_ADV_F2_Depth17FrameResumeAndReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module R10AdvF2
open Clef.Core.Actors

type L1 = { F1 : int -> int }
type L2 = { F2 : L1 }
type L3 = { F3 : L2 }
type L4 = { F4 : L3 }
type L5 = { F5 : L4 }
type L6 = { F6 : L5 }
type L7 = { F7 : L6 }
type L8 = { F8 : L7 }
type L9 = { F9 : L8 }
type L10 = { F10 : L9 }
type L11 = { F11 : L10 }
type L12 = { F12 : L11 }
type L13 = { F13 : L12 }
type L14 = { F14 : L13 }
type L15 = { F15 : L14 }
type L16 = { F16 : L15 }
type L17 = { F17 : L16 }

let bad (tok: ReplyToken<int>) (c: bool) =
    let f = DCont.frame 1 (fun i ->
        ReplyToken.reply tok i
        DCont.suspend 1 i)
    let pureFn : int -> int = fun x -> x + 1
    let r =
        if c then
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = f } } } } } } } } } } } } } } } } }
        else
            { F17 = { F16 = { F15 = { F14 = { F13 = { F12 = { F11 = { F10 = { F9 = { F8 = { F7 = { F6 = { F5 = { F4 = { F3 = { F2 = { F1 = pureFn } } } } } } } } } } } } } } } } }
    let g = r.F17.F16.F15.F14.F13.F12.F11.F10.F9.F8.F7.F6.F5.F4.F3.F2.F1
    let _ = DCont.resume g 1
    ReplyToken.reply tok 99
'@

    # R10-BUG-05: Arbitrary N-way PatAnd conjunction flattening + deterministic must-alias projection
    RunPositiveCheck 'R10_ADV_B1_PatAndThreeWayTupleAllSlotsBound_Clean' @'
module R10AdvB1
open Clef.Core.Actors

let good (p: ReplyToken<int> * ReplyToken<int>) =
    match p with
    | ((a, _) & (_, b) & (c, _)) ->
        ReplyToken.reply a 1
        ReplyToken.reply b 2
'@

    RunPositiveCheck 'R10_ADV_B2_PatAndWholeCarrierLetTupMustAlias_Clean' @'
module R10AdvB2
open Clef.Core.Actors

let good (p: ReplyToken<int> * int) =
    match p with
    | ((t, _) & x) ->
        let (u, _) = x
        ReplyToken.reply u 1
'@

    RunNegativeCode 'R10_ADV_B3_PatAndWrapDoubleReply_CCS8369' 'CCS8369' @'
module R10AdvB3
open Clef.Core.Actors

type Wrap = W of ReplyToken<int>

let bad (w: Wrap) =
    match w with
    | W (r1 & r2) ->
        ReplyToken.reply r1 1
        ReplyToken.reply r2 2
'@

    RunNegativeCode 'R10_ADV_E4_PatAndBothWildcardSecondSlot_CCS8368' 'CCS8368' @'
module R10AdvE4
open Clef.Core.Actors

let bad (p: ReplyToken<int> * ReplyToken<int>) =
    match p with
    | ((a, _) & (b, _)) ->
        ReplyToken.reply a 1
'@

    RunPositiveCheck 'R10_ADV_E5_PatAndSingleCaseMatchMustAlias_Clean' @'
module R10AdvE5
open Clef.Core.Actors

type Box = Only of ReplyToken<int>

let good (b: Box) =
    match b with
    | (Only t & x) ->
        match x with
        | Only u -> ReplyToken.reply u 1
'@

    # =====================================================================
    # 13. Mega-Audit 1 (MA1-01..20) & Phase-A Mega-Audit 2 (MA2-01..22)
    # =====================================================================

    # MA1-01: Generic specialization bypasses (CCS8371, CCS8366, CLEF7009)
    RunNegativeCode 'MA1_01a_GenericSendAnyCHandle_CCS8371' 'CCS8371' @'
module Ma101a
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let sendAny<'T> (t: ActorRef<'T>) (x: 'T) =
    Actor.tell t x

let bad (ti: ActorRef<int>) (th: ActorRef<CHandle>) (h: CHandle) =
    let _ = sendAny ti 1
    sendAny th h
'@

    RunNegativeCode 'MA1_01b_GenericCloneAnyCHandle_CCS8366' 'CCS8366' @'
module Ma101b
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let cloneAny<'T> (x: 'T) =
    let f = DCont.frame 1 (fun i ->
        let _ = x
        DCont.suspend 1 i)
    DCont.cloneFrame f

let bad (h: CHandle) =
    let _ = cloneAny 1
    cloneAny h
'@

    RunNegativeCode 'MA1_01c_GenericWaitSelf_CLEF7009' 'CLEF7009' @'
module Ma101c
open Clef.Core.Actors

let waitGen<'T> (target: ActorRef<'T>) (req: 'T) : Result<int, RpcFault> =
    Actor.postAndReply target req

let bad () : Result<int, RpcFault> =
    let me : ActorRef<int> = Actor.self ()
    waitGen me 1
'@

    # MA1-02: Mutable record field AssignField across all 7 invariants
    RunNegativeCode 'MA1_02a_AssignFieldSelfWait_CLEF7009' 'CLEF7009' @'
module Ma102a
open Clef.Core.Actors

type RefCell = { mutable R : ActorRef<int> }

let bad (other: ActorRef<int>) : Result<int, RpcFault> =
    let c = { R = other }
    c.R <- Actor.self ()
    Actor.postAndReply c.R 1
'@

    RunNegativeCode 'MA1_02b_AssignFieldForeignHandle_CCS8371' 'CCS8371' @'
module Ma102b
open Clef.Core.Actors

type CHandle : struct = { Raw : int }
type HCell = { mutable H : CHandle option }

let bad (target: ActorRef<CHandle option>) (h: CHandle) =
    let c = { H = None }
    c.H <- Some h
    Actor.tell target c.H
'@

    RunNegativeCodes 'MA1_02c_AssignFieldFreshTokenDrop_CCS8368' @('CCS8368', 'CLEF4049') @'
module Ma102c
open Clef.Core.Actors

type TCell = { mutable T : ReplyToken<int> }

let makeTok (tok: ReplyToken<int>) : ReplyToken<int> = tok

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) =
    let c = { T = tok1 }
    c.T <- makeTok tok2
    ReplyToken.reply tok1 1
'@

    RunNegativeCodes 'MA1_02d_AssignFieldDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module Ma102d
open Clef.Core.Actors

type TCell = { mutable T : ReplyToken<int> }

let bad (tok1: ReplyToken<int>) (tok2: ReplyToken<int>) =
    let c = { T = tok1 }
    ReplyToken.reply tok1 0
    c.T <- tok2
    ReplyToken.reply c.T 1
    ReplyToken.reply tok2 2
'@

    RunNegativeCode 'MA1_02e_AssignFieldRetiredToken_CCS8374' 'CCS8374' @'
module Ma102e
open Clef.Core.Actors

type ICell = { mutable Tok : IncarnationToken }

let bad (t1: IncarnationToken) (t2: IncarnationToken) =
    let c = { Tok = t1 }
    c.Tok <- t2
    Prospero.retireToken t2
    Actor.sendWithToken c.Tok 1
'@

    RunNegativeCode 'MA1_02f_AssignFieldCloneNonCopyable_CCS8366' 'CCS8366' @'
module Ma102f
open Clef.Core.Actors

type CHandle : struct = { Raw : int }
type HCell = { mutable H : CHandle option }

let bad (h: CHandle) =
    let c = { H = None }
    c.H <- Some h
    let f = DCont.frame 1 (fun i ->
        let _ = c.H
        DCont.suspend 1 i)
    DCont.cloneFrame f
'@

    RunNegativeCode 'MA1_02g_AssignFieldFrameDoubleResume_CCS8365' 'CCS8365' @'
module Ma102g
open Clef.Core.Actors

type FCell = { mutable F : int -> int }

let bad () =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let c = { F = f1 }
    c.F <- f2
    let a = DCont.resume c.F 1
    let b = DCont.resume f2 2
    a + b
'@

    # MA1-03 & MA1-17: Array Index/AssignIdx & for-in over [ Actor.self () ]
    RunNegativeCode 'MA1_03a_ForInSelfWait_CLEF7009' 'CLEF7009' @'
module Ma103a
open Clef.Core.Actors

let bad () =
    for r in [ Actor.self () ] do
        let _ = Actor.postAndReply r 1
        ()
'@

    RunNegativeCode 'MA1_03b_AssignIdxForeignHandle_CCS8371' 'CCS8371' @'
module Ma103b
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<CHandle option>) (h: CHandle) =
    let arr = Array.create 1 (None : CHandle option)
    arr.[0] <- Some h
    Actor.tell target arr.[0]
'@

    RunNegativeCode 'MA1_03c_AssignIdxRetiredToken_CCS8374' 'CCS8374' @'
module Ma103c
open Clef.Core.Actors

let bad (t1: IncarnationToken) (t2: IncarnationToken) =
    let arr = Array.create 1 t1
    arr.[0] <- t2
    Prospero.retireToken t2
    Actor.sendWithToken arr.[0] 1
'@

    RunNegativeCode 'MA1_03d_AssignIdxCloneNonCopyable_CCS8366' 'CCS8366' @'
module Ma103d
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (h: CHandle) =
    let arr = Array.create 1 (None : CHandle option)
    arr.[0] <- Some h
    let f = DCont.frame 1 (fun i ->
        let _ = arr.[0]
        DCont.suspend 1 i)
    DCont.cloneFrame f
'@

    RunNegativeCode 'MA1_03e_AssignIdxFrameDoubleResume_CCS8365' 'CCS8365' @'
module Ma103e
open Clef.Core.Actors

let bad () =
    let f1 = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let f2 = DCont.frame 1 (fun i -> DCont.suspend 1 (i + 1))
    let arr = Array.create 1 f1
    arr.[0] <- f2
    let a = DCont.resume arr.[0] 1
    let b = DCont.resume f2 2
    a + b
'@

    # MA1-04: Non-record composite ReplyToken double-use -> CCS8369
    RunNegativeCode 'MA1_04a_TupleDoubleDestructure_CCS8369' 'CCS8369' @'
module Ma104a
open Clef.Core.Actors

let bad (p: ReplyToken<int> * int) =
    let (t1, _) = p
    let (t2, _) = p
    ReplyToken.reply t1 1
    ReplyToken.reply t2 2
'@

    RunNegativeCode 'MA1_04b_OptionDoubleMatch_CCS8369' 'CCS8369' @'
module Ma104b
open Clef.Core.Actors

let bad (opt: ReplyToken<int> option) =
    match opt with
    | Some t -> ReplyToken.reply t 1
    | None -> ()
    match opt with
    | Some u -> ReplyToken.reply u 2
    | None -> ()
'@

    RunNegativeCode 'MA1_04c_DuDoubleConsume_CCS8369' 'CCS8369' @'
module Ma104c
open Clef.Core.Actors

type Msg = Ask of ReplyToken<int> | Ping

let consume (m: Msg) =
    match m with
    | Ask t -> ReplyToken.reply t 1
    | Ping -> ()

let bad (m: Msg) =
    match m with
    | Ask t ->
        ReplyToken.reply t 1
        consume m
    | Ping -> ()
'@

    RunNegativeCode 'MA1_04d_ResultDoubleMatch_CCS8369' 'CCS8369' @'
module Ma104d
open Clef.Core.Actors

let bad (res: Result<ReplyToken<int>, int>) =
    match res with
    | Ok t -> ReplyToken.reply t 1
    | Error _ -> ()
    match res with
    | Ok u -> ReplyToken.reply u 2
    | Error _ -> ()
'@

    RunNegativeCode 'MA1_04e_NestedRecordOptionDoubleMatch_CCS8369' 'CCS8369' @'
module Ma104e
open Clef.Core.Actors

type Env = { Opt : ReplyToken<int> option }

let bad (e: Env) =
    match e.Opt with
    | Some t -> ReplyToken.reply t 1
    | None -> ()
    match e.Opt with
    | Some u -> ReplyToken.reply u 2
    | None -> ()
'@

    # MA1-05: :: list cons & PatCons
    RunNegativeCode 'MA1_05a_ConsForeignHandle_CCS8371' 'CCS8371' @'
module Ma105a
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<list<CHandle>>) (h: CHandle) =
    let xs : list<CHandle> = h :: Empty
    Actor.tell target xs
'@

    RunNegativeCode 'MA1_05b_PatConsSelfWait_CLEF7009' 'CLEF7009' @'
module Ma105b
open Clef.Core.Actors

let bad () : Result<int, RpcFault> =
    let xs : list<ActorRef<int>> = Actor.self () :: Empty
    match xs with
    | h :: _ -> Actor.postAndReply h 1
    | Empty -> Error RpcAdmissionRefused
'@

    RunNegativeCode 'MA1_05c_PatConsFrameDoubleResume_CCS8365' 'CCS8365' @'
module Ma105c
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let xs = f :: Empty
    match xs with
    | h :: _ ->
        let a = DCont.resume h 1
        let b = DCont.resume f 2
        a + b
    | Empty -> 0
'@

    RunNegativeCode 'MA1_05d_PatConsRetiredToken_CCS8374' 'CCS8374' @'
module Ma105d
open Clef.Core.Actors

let bad (tok: IncarnationToken) =
    let xs = tok :: Empty
    Prospero.retireToken tok
    match xs with
    | h :: _ -> Actor.sendWithToken h 1
    | Empty -> Error RpcAdmissionRefused
'@

    RunPositiveCheck 'MA1_05e_PatConsReplyTokenValid_Clean' @'
module Ma105e
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let xs = tok :: Empty
    match xs with
    | h :: _ -> ReplyToken.reply h 1
    | Empty -> ReplyToken.reply tok 2
'@

    # MA1-06: Local let rec closure
    RunNegativeCode 'MA1_06a_LocalLetRecSelfWait_CLEF7009' 'CLEF7009' @'
module Ma106a
open Clef.Core.Actors

let bad () : Result<int, RpcFault> =
    let me : ActorRef<int> = Actor.self ()
    let rec go (n: int) : Result<int, RpcFault> =
        if n <= 0 then Actor.postAndReply me 1
        else go (n - 1)
    go 2
'@

    RunNegativeCodes 'MA1_06b_LocalLetRecDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module Ma106b
open Clef.Core.Actors

let bad (tok: ReplyToken<int>) =
    let rec go (n: int) =
        if n <= 0 then ReplyToken.reply tok 1
        else go (n - 1)
    go 1
'@

    RunPositiveCheck 'MA1_06c_LocalLetRecSingleReply_Clean' @'
module Ma106c
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let rec sumDown (n: int) : int =
        if n <= 0 then 0
        else n + sumDown (n - 1)
    ReplyToken.reply tok (sumDown 3)
'@

    # MA1-07: Opaque callables across CCS8369, CCS8371, CLEF7009, CCS8366, CCS8365
    RunNegativeCodes 'MA1_07a_HofParamDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module Ma107a
open Clef.Core.Actors

let bad (run: (unit -> unit) -> unit) (tok: ReplyToken<int>) =
    run (fun () -> ReplyToken.reply tok 1)
'@

    RunNegativeCode 'MA1_07b_OpaqueClosureHandle_CCS8371' 'CCS8371' @'
module Ma107b
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<unit -> int>) (h: CHandle) =
    let f () =
        let _ = h
        1
    Actor.tell target f
'@

    RunNegativeCode 'MA1_07c_FactoryMakeWaiter_CLEF7009' 'CLEF7009' @'
module Ma107c
open Clef.Core.Actors

let makeWaiter (r: ActorRef<int>) : unit -> Result<int, RpcFault> =
    fun () -> Actor.postAndReply r 1

let bad () : Result<int, RpcFault> =
    let w = makeWaiter (Actor.self ())
    w ()
'@

    RunNegativeCode 'MA1_07d_OpaqueParamCbInCloneFrame_CCS8366' 'CCS8366' @'
module Ma107d
open Clef.Core.Actors

let bad (cb: int -> int) =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 (cb i))
    DCont.cloneFrame f
'@

    RunNegativeCode 'MA1_07e_HelperReturnedFrameDoubleResume_CCS8365' 'CCS8365' @'
module Ma107e
open Clef.Core.Actors

let mkFrame () = DCont.frame 1 (fun i -> DCont.suspend 1 i)

let bad () =
    let f = mkFrame ()
    let a = DCont.resume f 1
    let b = DCont.resume f 2
    a + b
'@

    # MA1-08: inref<CHandle> -> CCS8371, byref<ReplyToken<int>> -> CCS8368
    RunNegativeCode 'MA1_08a_InRefCHandleTell_CCS8371' 'CCS8371' @'
module Ma108a
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<inref<CHandle>>) (h: inref<CHandle>) =
    Actor.tell target h
'@

    RunNegativeCode 'MA1_08b_ByRefReplyTokenDrop_CCS8368' 'CCS8368' @'
module Ma108b
open Clef.Core.Actors

let bad (tok: byref<ReplyToken<int>>) =
    ()
'@

    # MA1-09 & MA1-15: ArrComp loops + shadow positive; check ... then ... else ...
    RunNegativeCodes 'MA1_09a_ArrCompDoubleReply_CCS8369' @('CCS8369', 'CLEF4049') @'
module Ma109a
open Clef.Core.Actors

let sendAndRet (tok: ReplyToken<int>) (i: int) : int =
    ReplyToken.reply tok i
    i

let bad (tok: ReplyToken<int>) =
    let _ = [ for i in 0 .. 2 -> sendAndRet tok i ]
    ()
'@

    RunNegativeCode 'MA1_09b_ArrCompDropFreshToken_CCS8368' 'CCS8368' @'
module Ma109b
open Clef.Core.Actors

let bad (makeTok: unit -> ReplyToken<int>) =
    let _ = [ for i in 0 .. 2 -> ignore (makeTok ()) ]
    ()
'@

    RunNegativeCode 'MA1_09c_ArrCompFrameDoubleResume_CCS8365' 'CCS8365' @'
module Ma109c
open Clef.Core.Actors

let bad () =
    let f = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    [ for i in 0 .. 2 -> DCont.resume f i ]
'@

    RunNegativeCode 'MA1_09d_ArrCompRetiredToken_CCS8374' 'CCS8374' @'
module Ma109d
open Clef.Core.Actors

let retireAndSend (tok: IncarnationToken) (i: int) =
    Prospero.retireToken tok
    Actor.sendWithToken tok i

let bad (tok: IncarnationToken) =
    [ for i in 0 .. 2 ->
        if i = 0 then Prospero.retireToken tok
        else ignore (Actor.sendWithToken tok i) ]
'@

    RunNegativeCode 'MA1_09e_ArrCompForeignHandle_CCS8371' 'CCS8371' @'
module Ma109e
open Clef.Core.Actors

type CHandle : struct = { Raw : int }

let bad (target: ActorRef<CHandle>) (h: CHandle) =
    [ for i in [ h ] -> Actor.tell target i ]
'@

    RunPositiveCheck 'MA1_09f_ArrCompShadowedName_Clean' @'
module Ma109f
open Clef.Core.Actors

let good (tok: ReplyToken<int>) =
    let _ = [ for tok in 0 .. 2 -> tok + 1 ]
    ReplyToken.reply tok 42
'@

    RunNegativeCode 'MA1_15a_CheckThenElseDropToken_CCS8368' 'CCS8368' @'
module Ma115a
open Clef.Core.Actors

let bad (x: int) (tok: ReplyToken<int>) =
    check (x > 0) then
        ReplyToken.reply tok 1
        1
    else
        0
'@

    RunPositiveCheck 'MA1_15b_CheckThenElseBothReply_Clean' @'
module Ma115b
open Clef.Core.Actors

let good (x: int) (tok: ReplyToken<int>) =
    check (x > 0) then
        ReplyToken.reply tok 1
        1
    else
        ReplyToken.reply tok 2
        2
'@

    # MA1-10: DeclDo top-level do block -> CLEF7009
    RunNegativeCode 'MA1_10_TopLevelDeclDoSelfWait_CLEF7009' 'CLEF7009' @'
module Ma110
open Clef.Core.Actors

do
    let me : ActorRef<int> = Actor.self ()
    let _ = Actor.postAndReply me 1
    ()
'@

    # MA1-11: Shadowed local ReplyToken / QuiescedNow / Actor
    RunNegativeCodes 'MA1_11a_ShadowedReplyTokenDrop_CCS8368' @('CCS8368', 'CLEF4049') @'
module Ma111a
open Clef.Core.Actors

type FakeReply = { reply : ReplyToken<int> -> int -> unit }

let bad (tok: ReplyToken<int>) =
    let ReplyToken = { reply = fun _ _ -> () }
    ReplyToken.reply tok 1
'@

    RunNegativeCode 'MA1_11b_ShadowedQuiescedNow_CCS8373' 'CCS8373' @'
module Ma111b
open Clef.Core.Actors

let bad () =
    let QuiescedNow = CancelPending
    Prospero.resetFrame QuiescedNow 0
'@

    RunPositiveCheck 'MA1_11c_ShadowedActorNotIntrinsic_Clean' @'
module Ma111c
open Clef.Core.Actors

type FakeActor = { postAndReply : ActorRef<int> -> int -> int }

let good () =
    let me : ActorRef<int> = Actor.self ()
    let Actor = { postAndReply = fun _ x -> x }
    Actor.postAndReply me 42
'@

    # MA1-12: Prospero.resetFrame if-branch / uncalled lambda onComplete -> CCS8373
    RunNegativeCode 'MA1_12a_ResetFrameIfBranchCancel_CCS8373' 'CCS8373' @'
module Ma112a
open Clef.Core.Actors

let bad (c: bool) (tok: IncarnationToken) =
    if c then
        PlatformAsync.onComplete tok 0
    Prospero.resetFrame CancelPending 0
'@

    RunNegativeCode 'MA1_12b_ResetFrameUncalledLambdaOnComplete_CCS8373' 'CCS8373' @'
module Ma112b
open Clef.Core.Actors

let bad (tok: IncarnationToken) =
    let _ = fun () -> PlatformAsync.onComplete tok 0
    Prospero.resetFrame CancelPending 0
'@

    # MA1-13: AssignVar fresh token overwrite leak -> CCS8368
    RunNegativeCodes 'MA1_13_AssignVarFreshTokenOverwrite_CCS8368' @('CCS8368', 'CLEF4049') @'
module Ma113
open Clef.Core.Actors

let makeTok (t: ReplyToken<int>) : ReplyToken<int> = t

let bad (t1: ReplyToken<int>) (t2: ReplyToken<int>) =
    let mutable cur = t1
    cur <- makeTok t2
    ReplyToken.reply t1 1
'@

    # MA1-14: Cross-arm when guard consuming pattern-bound ReplyToken -> CCS8369
    RunNegativeCodes 'MA1_14_WhenGuardConsumesPatternToken_CCS8369' @('CCS8369', 'CLEF4049') @'
module Ma114
open Clef.Core.Actors

let consumeAndFalse (t: ReplyToken<int>) : bool =
    ReplyToken.reply t 1
    false

let bad (opt: ReplyToken<int> option) =
    match opt with
    | Some t when consumeAndFalse t -> ReplyToken.reply t 99
    | Some u -> ReplyToken.reply u 2
    | None -> ()
'@

    # MA1-16: Shadowed require param CLEF7045/CLEF7009, negative priority CLEF7009, valid alias positives
    RunNegativeCode 'MA1_16a_ShadowedRequireTimeout_CLEF7045' 'CLEF7045' @'
module Ma116a
open Clef.Core.Actors

let bad (ms: int<ms>) (target: ActorRef<int>) =
    require (ms > 0<ms>)
    let ms = 0<ms>
    Actor.postAndReplySupervised ms target 1
'@

    RunNegativeCode 'MA1_16b_ShadowedRequirePriority_CLEF7009' 'CLEF7009' @'
module Ma116b
open Clef.Core.Actors

let bad (prio: int) (unproved: int) (target: ActorRef<int>) =
    require (prio >= 0)
    let prio = unproved
    Actor.postAndReplyWithPriority prio target 1
'@

    RunNegativeCode 'MA1_16c_NegativePriority_CLEF7009' 'CLEF7009' @'
module Ma116c
open Clef.Core.Actors

let bad (target: ActorRef<int>) =
    Actor.postAndReplyWithPriority (-1) target 1
'@

    RunPositiveCheck 'MA1_16d_AliasedProvedTimeoutAndPriority_Clean' @'
module Ma116d
open Clef.Core.Actors

let good (ms: int<ms>) (prio: int) (target: ActorRef<int>) =
    require (ms > 0<ms> && prio >= 0 && prio <= 7)
    let d = ms
    let p = prio
    let _ = Actor.postAndReplySupervised d target 1
    Actor.postAndReplyWithPriority p target 2
'@

    # MA1-18: Closure-order & helper-retire CCS8374 + uncalled lambda positive
    RunNegativeCode 'MA1_18a_ClosureOrderRetireSend_CCS8374' 'CCS8374' @'
module Ma118a
open Clef.Core.Actors

let bad (tok: IncarnationToken) =
    let kill () = Prospero.retireToken tok
    kill ()
    Actor.sendWithToken tok 1
'@

    RunNegativeCode 'MA1_18b_HelperRetireSend_CCS8374' 'CCS8374' @'
module Ma118b
open Clef.Core.Actors

let doRetire (t: IncarnationToken) = Prospero.retireToken t

let bad (tok: IncarnationToken) =
    doRetire tok
    Actor.sendWithToken tok 1
'@

    RunPositiveCheck 'MA1_18c_UncalledRetireLambdaThenSend_Clean' @'
module Ma118c
open Clef.Core.Actors

let good (tok: IncarnationToken) =
    let _ = fun () -> Prospero.retireToken tok
    Actor.sendWithToken tok 1
'@

    # MA1-19: DCont.suspend OOB / outside frame & DCont.frame (-1) -> CCS8364
    RunNegativeCode 'MA1_19a_SuspendCutOutOfBounds_CCS8364' 'CCS8364' @'
module Ma119a
open Clef.Core.Actors

let bad () =
    DCont.frame 1 (fun i -> DCont.suspend 2 i)
'@

    RunNegativeCode 'MA1_19b_SuspendOutsideFrame_CCS8364' 'CCS8364' @'
module Ma119b
open Clef.Core.Actors

let bad (x: int) =
    DCont.suspend 1 x
'@

    RunNegativeCode 'MA1_19c_NegativeFrameCuts_CCS8364' 'CCS8364' @'
module Ma119c
open Clef.Core.Actors

let bad () =
    DCont.frame (-1) (fun i -> i)
'@

    # MA1-20: Valid loop/closure fresh frames, branched pure cloneFrame, named closure turnStrictFuel, aliased QuiescedNow
    RunPositiveCheck 'MA1_20a_PositiveControls_Clean' @'
module Ma120a
open Clef.Core.Actors

let pureWork () = 10 + 5

let good (c: bool) =
    let mutable acc = 0
    for i in 0 .. 2 do
        let f = DCont.frame 1 (fun x -> DCont.suspend 1 (x + 1))
        acc <- acc + DCont.resume f i
    let pf =
        if c then DCont.frame 1 (fun x -> DCont.suspend 1 (x * 2))
        else DCont.frame 1 (fun x -> DCont.suspend 1 (x * 3))
    let cf = DCont.cloneFrame pf
    let r1 = DCont.resume pf 2
    let r2 = DCont.resume cf 3
    let _ = Actor.turnStrictFuel 10 pureWork
    let q = QuiescedNow
    let _ = Prospero.resetFrame q 0
    acc + r1 + r2
'@

    RunFuelNotElided 'MA1_20b_NamedLocalClosureTurnStrictFuel_NoCCS8372' @'
module Ma120b
open Clef.Core.Actors

let ok () =
    let work () = 10 + 5
    Actor.turnStrictFuel 10 work
'@

    # MA2-01: Intrinsic arity & arg type checks -> CCS0001
    RunNegativeCode 'MA2_01a_ActorTellBadTargetType_CCS0001' 'CCS0001' @'
module Ma201a
open Clef.Core.Actors

let bad () = Actor.tell 42 99
'@

    RunNegativeCode 'MA2_01b_ReplyTokenBadArgType_CCS0001' 'CCS0001' @'
module Ma201b
open Clef.Core.Actors

let bad () = ReplyToken.reply 42 99
'@

    RunNegativeCode 'MA2_01c_PatProtocolExtraArgs_CCS0001' 'CCS0001' @'
module Ma201c
open Clef.Core.Actors

let bad () = Pat.protocol 1 1 true 999 888
'@

    # MA2-02..05, MA2-13, MA2-18: Fuel elision soundness & dynamic fuel enforcement
    RunNativeAndCleanMlir 'MA2_02_ForDowntoExceedsBudget' @'
module Ma202
open Clef.Core.Actors

let run () : Result<int, RpcFault> =
    Actor.turnStrictFuel 3 (fun () ->
        let mutable s = 0
        for i = 10 downto 0 do
            s <- s + i
        s)

[<EntryPoint>]
let main (_args: array<string>) : int =
    match run () with
    | Ok v -> Console.write (Format.int v)
    | Error RpcBudgetFault -> Console.write "BudgetFault"
    | Error _ -> Console.write "other"
    0
'@ 'BudgetFault'

    RunNativeAndCleanMlir 'MA2_03_DeadBranchShadowMeasure' @'
module Ma203
open Clef.Core.Actors

let run (k: int) : Result<int, RpcFault> =
    require (k >= 0)
    Actor.turnStrictFuel 10 (fun () ->
        if false then
            let k = 1
            ()
        let mutable i = 0
        while i < k do
            invariant (0 <= i && i <= k)
            decreases (k - i)
            i <- i + 1
        i)

let show (r: Result<int, RpcFault>) : unit =
    match r with
    | Ok v -> Console.write (Format.int v)
    | Error RpcBudgetFault -> Console.write "BudgetFault"
    | Error _ -> Console.write "other"

[<EntryPoint>]
let main (_args: array<string>) : int =
    show (run 10)
    Console.write ","
    show (run 11)
    0
'@ '10,BudgetFault'

    RunNativeAndCleanMlir 'MA2_04_ByRefMutatedCounter' @'
module Ma204
open Clef.Core.Actors

let bump (r: byref<int>) = ()

let runWith (budget: int) : Result<int, RpcFault> =
    Actor.turnStrictFuel budget (fun () ->
        let mutable i = 0
        while i < 5 do
            invariant (0 <= i && i <= 5)
            decreases (5 - i)
            bump (&i)
            i <- i + 1
        i)

let show (r: Result<int, RpcFault>) : unit =
    match r with
    | Ok v -> Console.write (Format.int v)
    | Error RpcBudgetFault -> Console.write "BudgetFault"
    | Error _ -> Console.write "other"

[<EntryPoint>]
let main (_args: array<string>) : int =
    show (runWith 100)
    Console.write ","
    show (runWith 4)
    0
'@ '5,BudgetFault'

    # @spec-test: rule.borrow.no-escape@0168, rule.mutable-storage.reads-same-value@0040
    # The same borrow as MA2_04 with a direct or transitive write invalidates the invariant.
    foreach ($write in @('r <- 12', 'write r')) {
        $kind = if ($write -eq 'write r') { 'Transitive' } else { 'Direct' }
        RunNegativeCode "MA2_04_${kind}CounterWrite" 'CCS8483' @"
module CounterWrite
open Clef.Core.Actors

let write (r: byref<int>) = r <- 12
let bump (r: byref<int>) = $write

let runWith (budget: int) : Result<int, RpcFault> =
    Actor.turnStrictFuel budget (fun () ->
        let mutable i = 0
        while i < 5 do
            invariant (0 <= i && i <= 5)
            decreases (5 - i)
            bump (&i)
            i <- i + 1
        i)
"@
    }

    RunFuelNotElided 'MA2_05_ZeroArgFnLoop' @'
module Ma205
open Clef.Core.Actors

let loopyVal : int =
    let mutable i = 0
    while i < 10 do
        invariant (0 <= i && i <= 10)
        decreases (10 - i)
        i <- i + 1
    i

let run () : Result<int, RpcFault> =
    Actor.turnStrictFuel 100 (fun () -> loopyVal)
'@

    RunFuelNotElided 'MA2_13_BulkArrayCreateUnbounded' @'
module Ma213
open Clef.Core.Actors

let run (n: int) : Result<int, RpcFault> =
    require (n >= 0)
    Actor.turnStrictFuel 10 (fun () ->
        let a = Array.create n 0
        a.Length)
'@

    RunNativeAndCleanMlir 'MA2_18_NegativeForBoundsAndDirectFnRef_Clean' @'
module Ma218
open Clef.Core.Actors

let pureStep () : int = 7

[<EntryPoint>]
let main (_args: array<string>) : int =
    let r1 =
        Actor.turnStrictFuel 20 (fun () ->
            let mutable s = 0
            for i in -3 .. 2 do
                s <- s + 1
            s)
    let r2 = Actor.turnStrictFuel 10 pureStep
    match r1, r2 with
    | Ok a, Ok b ->
        Console.writeln (Format.int (a + b))
        0
    | _ -> 1
'@ '13'

    # MA2-06: [<ClefIntrinsic; FidelityExtern>] in user code -> CCS0039
    RunNegativeCode 'MA2_06_UserClefIntrinsicFidelityExtern_CCS0039' 'CCS0039' @'
module Ma206

[<ClefIntrinsic; FidelityExtern("c", "getchar", Ret = Sint32)>]
val fakeGetChar () : int
'@

    # MA2-12: Baker native side-effect preservation (side-effecting arg to Actor.tell / Pat.step runs)
    RunNativeAndCleanMlir 'MA2_12_BakerSideEffectPreservationNative' @'
module Ma212
open Clef.Core.Actors

[<EntryPoint>]
let main (_args: array<string>) : int =
    let mutable hits = 0
    let bump (v: int) : int =
        hits <- hits + v
        v
    let self : ActorRef<int> = Actor.self ()
    let _ = Actor.tell self (bump 10)
    let p0 = Pat.protocol 2 2 true
    let _ = Pat.step p0 1 0 (bump 32 > 0)
    Console.writeln (Format.int hits)
    0
'@ '42'

    # MA2-14: Depth-8 Wrap<...<ActorRef<string>>...>, 1-field Pos1, Result<ActorRef<int>, int> -> CCS8530
    RunNegativeCode 'MA2_14a_Depth8WrapActorRefZeroCreate_CCS8530' 'CCS8530' @'
module Ma214a
open Clef.Core.Actors

type W1 = { A : ActorRef<string> }
type W2 = { A : W1 }
type W3 = { A : W2 }
type W4 = { A : W3 }
type W5 = { A : W4 }
type W6 = { A : W5 }
type W7 = { A : W6 }
type W8 = { A : W7 }

let bad () : array<W8> = Array.zeroCreate 1
'@

    RunNegativeCodes 'MA2_14b_Pos1StructInvariantZeroCreate_CCS8530' @('CCS8530', 'CCS8482') @'
module Ma214b

type Pos1 : struct = { V : int } invariant (V > 0)

let bad () : array<Pos1> = Array.zeroCreate 1
'@

    RunNegativeCode 'MA2_14c_ResultActorRefZeroCreate_CCS8530' 'CCS8530' @'
module Ma214c
open Clef.Core.Actors

let bad () : array<Result<ActorRef<int>, int>> = Array.zeroCreate 1
'@

    # MA2-16: User type Unresolved in match 'T with -> clean; depth-16 WaitClass -> CCS8503
    RunPositiveCheck 'MA2_16a_UserTypeUnresolvedInTypeMatch_Clean' @'
module Ma216a
open Clef.Core.Actors

type Unresolved = { Code : int }

let ok<'T when 'T : (Unresolved | int)> (x: 'T) : int =
    match 'T with
    | Unresolved -> 1
    | int -> 2
'@

    RunNegativeCode 'MA2_16b_Depth16WaitClassTypeMatch_CCS8503' 'CCS8503' @'
module Ma216b
open Clef.Core.Actors

let bad<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | (int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> WaitClass) -> 1
    | _ -> 0
'@

    # MA2-17: Comment mentioning Clef.Core.Actors does NOT hijack user module Actor or suppress open
    RunPositiveCheck 'MA2_17a_CommentDoesNotHijackUserModuleActor_Clean' @'
// Note: this file mentions Clef.Core.Actors only in a comment.
module Actor

let tell (x: int) (y: int) : int = x + y
let test () : int = tell 1 2
'@

    RunPositiveCheck 'MA2_17b_CommentBeforeOpenClefCoreActors_Clean' @'
// Mentions Clef.Core.Actors in comment before real open
module Ma217b
open Clef.Core.Actors

let test () : ActorRef<int> = Actor.self ()
'@

    # MA2-22: Qualified retired attribute [<Clef.Core.RpcPriority(1)>] -> CCS0040
    RunNegativeCode 'MA2_22_QualifiedRpcPriorityAttr_CCS0040' 'CCS0040' @'
module Ma222

[<Clef.Core.RpcPriority(1)>]
let bad (x: int) : int = x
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
