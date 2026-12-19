param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_actor_phaseA_" + [guid]::NewGuid().ToString('N')))
$results = [ordered]@{}

function CheckJson([string]$file) {
    $stdout = & $ClefExe compile $file --check-only --analysis --no-cache --diag-format json 2>&1
    $rc = $LASTEXITCODE
    $raw = ($stdout -join [Environment]::NewLine)
    try {
        $j = $raw | ConvertFrom-Json -ErrorAction Stop
        return @{ ok = [bool]$j.ok; rc = $rc; diagnostics = @($j.diagnostics); raw = $raw }
    } catch {
        throw "Invalid compiler diagnostic JSON for $file (rc=$rc): $raw"
    }
}

function Codes($res) {
    if ($res.diagnostics.Count -eq 0) {
        if ($res.ok) { return 'clean' }
        return "raw-fail(rc=$($res.rc))"
    }
    return (($res.diagnostics | ForEach-Object { $_.code } | Sort-Object -Unique) -join ',')
}

function Record([string]$name, [bool]$pass, [string]$detail) {
    $results.Add($name, $pass)
    $tag = if ($pass) { 'GREEN' } else { 'RED' }
    Write-Host "[$tag] $name  $detail"
}

function RunPositiveCheck([string]$name, [string]$src, [string]$infoCode = '') {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $hasInfo = !$infoCode -or @($res.diagnostics | Where-Object { $_.code -ceq $infoCode -and $_.severity -eq 'info' }).Count -gt 0
    Record $name ($hasInfo -and $res.rc -eq 0 -and $res.ok -and $errs.Count -eq 0) (Codes $res)
}

function RunNegativeCode([string]$name, [string]$expectedCode, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $hasExpected = @($errs | Where-Object { $_.code -ceq $expectedCode }).Count -gt 0
    $hasWrong = @($errs | Where-Object { $_.code -cne $expectedCode }).Count -gt 0
    Record $name ((!$res.ok) -and $hasExpected -and (!$hasWrong)) "expected $expectedCode, got $(Codes $res)"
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

function RunNativeStdout([string]$name, [string]$src, [string]$expectedStdout) {
    $file = Join-Path $work "$name.clef"
    $exe  = Join-Path $work "$name.exe"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --no-cache -o $exe 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe)) {
        Record $name $false "compile failed (rc=$LASTEXITCODE)"
        return
    }
    $runOut = (& $exe 2>&1) -join "`n"
    $runRc = $LASTEXITCODE
    $ok = ($runRc -eq 0) -and ($runOut.Trim() -eq $expectedStdout.Trim())
    Record $name $ok "rc=$runRc stdout='$($runOut.Trim())'"
}
try {

    RunPositiveCheck 'P01_LifecycleStates' @'
module P01
open Clef.Core.Actors

type Observation : struct =
    | State of SlotState
    | Stop of StopSeverity
    | Ended of IncarnationFate
let initial = [ State SlotVacant; Stop StopUnrequested; Ended FatePending ]
'@

    RunPositiveCheck 'P02_ControlPlaneLayout' @'
module P02
open Clef.Core.Actors
open Clef.Core.SI

let literal MAX_GEN = 65535
type SlotHeader : struct(layout = BitPacked) = {
    State : SlotState
    Severity : StopSeverity
    Fate : IncarnationFate
    Gen : int
} invariant (0 <= Gen && Gen <= MAX_GEN)
type ControlPlane : structOfArrays(alignment = CacheLine), noCopy = {
    Header : View<SlotHeader>
    RestartCount : View<int>
    WindowStart : View<int<ms>>
}
'@

    RunPositiveCheck 'P03_SupervisionPolicy' @'
module P03
open Clef.Core.Actors

let decide (strategy: RestartStrategy) : SupervisorDirective =
    match strategy with
    | OneForOne -> DirRestart
    | OneForAll -> DirEscalate
    | RestForOne -> DirRestart
    | Temporary -> DirRetire
'@

    RunPositiveCheck 'P04_TypedSends' @'
module P04
open Clef.Core.Actors

let tell (target: ActorRef<int>) : Result<unit, RpcFault> = Actor.tell target 1
let pinned (token: IncarnationToken) : Result<unit, RpcFault> = Actor.sendWithToken token 2
'@

    RunPositiveCheck 'P05_SupervisedRpc' @'
module P05
open Clef.Core.Actors
open Clef.Core.SI

let call (target: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReplySupervised 5000<ms> target 1
'@ 'CLEF7010'

    RunPositiveCheck 'P06_OwnedRpc' @'
module P06
open Clef.Core.Actors
open Clef.Core.SI

let call (target: ActorRef<int>) : Result<int, RpcOwnedFault<int>> =
    Actor.tryPostAndReplyOwned 10<ms> target 7
'@ 'CLEF7010'

    RunPositiveCheck 'P07_LinearReply' @'
module P07
open Clef.Core.Actors

let finish (tok: ReplyToken<int>) (value: int) =
    if value < 0 then ReplyToken.reply tok 0
    else ReplyToken.reply tok value
'@

    RunPositiveCheck 'P08_SingleShotFrame' @'
module P08
open Clef.Core.Actors

let run (x: int) =
    let frame = DCont.frame 1 (fun i -> DCont.suspend 1 (x + i))
    DCont.resume frame 5
'@

    RunPositiveCheck 'P09_StateRangeAndDrop' @'
module P09
open Clef.Core.Actors

let valid () =
    DCont.registerAbortDrop 1 2
    let start = DCont.checkStateRange 2 0
    let cut = DCont.checkStateRange 2 2
    let doneState = DCont.checkStateRange 2 3
    start + cut + doneState
'@

    RunPositiveCheck 'P10_QuiescedFrame' @'
module P10
open Clef.Core.Actors

let reset () : SlotState = Prospero.resetFrame QuiescedNow 0
'@

    RunPositiveCheck 'P11_PureCopyableMultiShot' @'
module P11
open Clef.Core.Actors

let fork () =
    let frame = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let copy = DCont.cloneFrame frame
    let a = DCont.resume frame 1
    let b = DCont.resume copy 2
    a + b
'@

    RunNativeStdout 'P12_BoundedTurnNative' @'
module P12
open Clef.Core.Actors

[<EntryPoint>]
let main (_args: array<string>) : int =
    match Actor.turnStrictFuel 100 (fun () -> 40 + 2) with
    | Ok value ->
        Console.writeln (Format.int value)
        0
    | Error _ -> 1
'@ '42'

    RunNegativeCode 'N01_CCS8300_Exception' 'CCS8300' @'
module N01
open Clef.Core.Actors

let send (target: ActorRef<int>) =
    try Actor.tell target 1
    with | _ -> Error RpcCalleeCrashed
'@

    RunNegativeCode 'N02_CLEF7009_FeasibleSelfWait' 'CLEF7009' @'
module N02
open Clef.Core.Actors

let handle (req: int) : Result<int, RpcFault> =
    let self : ActorRef<int> = Actor.self()
    Actor.postAndReply self req
'@

    RunNegativeCode 'N03_CLEF7009_UnprovedPriority' 'CLEF7009' @'
module N03
open Clef.Core.Actors

let call (priority: int) (target: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReplyWithPriority priority target 7
'@

    RunNegativeCode 'N04_CLEF7045_InvalidTimeout' 'CLEF7045' @'
module N04
open Clef.Core.Actors
open Clef.Core.SI

let call (target: ActorRef<int>) : Result<int, RpcFault> =
    Actor.postAndReplySupervised 0<ms> target 1
'@

    RunNegativeCode 'N05_CCS8364_StateOutOfRange' 'CCS8364' @'
module N05
open Clef.Core.Actors

let invalid () = DCont.checkStateRange 2 4
'@

    RunNegativeCode 'N06_CCS8365_DoubleResume' 'CCS8365' @'
module N06
open Clef.Core.Actors

let invalid () =
    let frame = DCont.frame 1 (fun i -> DCont.suspend 1 i)
    let first = DCont.resume frame 1
    first + DCont.resume frame 2
'@

    RunNegativeCodes 'N07_CCS8366_NonCopyableCapture' @('CCS8366', 'CLEF4049') @'
module N07
open Clef.Core.Actors

let invalid (tok: ReplyToken<int>) =
    let frame = DCont.frame 1 (fun i ->
        let value = DCont.suspend 1 i
        ReplyToken.reply tok value
        value)
    DCont.cloneFrame frame
'@

    RunNegativeCode 'N08_CCS8367_AbortDropOverlap' 'CCS8367' @'
module N08
open Clef.Core.Actors

let invalid () = DCont.registerAbortDrop 7 7
'@

    RunNegativeCode 'N09_CCS8368_ReplyNotConsumed' 'CCS8368' @'
module N09
open Clef.Core.Actors

let invalid (tok: ReplyToken<int>) (skip: bool) =
    if skip then () else ReplyToken.reply tok 1
'@

    RunNegativeCode 'N10_CCS8369_DoubleReply' 'CCS8369' @'
module N10
open Clef.Core.Actors

let invalid (tok: ReplyToken<int>) =
    ReplyToken.reply tok 1
    ReplyToken.reply tok 2
'@

    RunNegativeCode 'N11_CCS8370_GenerationWrap' 'CCS8370' @'
module N11
open Clef.Core.Actors
open Clef.Core.SI

let invalid () = Prospero.checkGenWrap 1 100 1<ms>
'@

    RunNegativeCode 'N12_CCS8371_ForeignHandleEscape' 'CCS8371' @'
module N12
open Clef.Core.Actors

let invalid (target: ActorRef<int>) = Prospero.transferForeignHandle 3 target
'@

    RunNegativeCode 'N13_CCS8372_OpaqueTurnFuel' 'CCS8372' @'
module N13
open Clef.Core.Actors

[<FidelityExtern("c", "getchar", Ret = Sint32)>]
val readChar () : int
let invalid () = Actor.turnStrictFuel 8 (fun () -> readChar ())
'@

    RunNegativeCode 'N14_CCS8373_CancelPendingReset' 'CCS8373' @'
module N14
open Clef.Core.Actors

let invalid () = Prospero.resetFrame CancelPending 0
'@

    RunNegativeCode 'N15_CCS8374_RetiredToken' 'CCS8374' @'
module N15
open Clef.Core.Actors

let invalid (token: IncarnationToken) =
    Prospero.retireToken token
    Actor.sendWithToken token 1
'@

    RunNegativeCode 'N16_CCS8375_ControlViaMailbox' 'CCS8375' @'
module N16
open Clef.Core.Actors

let invalid () = Prospero.dispatchControlViaMailbox 1 EvtTurnFault
'@

    RunNegativeCode 'N17_CCS8503_WaitClassTypeMatch' 'CCS8503' @'
module N17
open Clef.Core.Actors

let classify<'T when 'T : (ActorRef<int> | int)> (x: 'T) : int =
    match 'T with
    | AcyclicStatic -> 1
    | _ -> 0
'@

    RunNegativeCode 'N18_CCS8530_NonZeroInhabitedHandleArray' 'CCS8530' @'
module N18
open Clef.Core.Actors

let invalid () : array<ActorRef<int>> = Array.zeroCreate<ActorRef<int>> 4
'@

    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    if ($total -ne 30) { throw "Expected 30 Phase A cases, ran $total" }

    # Each retired spelling must independently produce the specified error.
    $retiredAttributes = [ordered]@{
        Priority = 'RpcPriority(2)'
        Supervised = 'SupervisedRpc(timeoutMs = 5000)'
    }
    foreach ($entry in $retiredAttributes.GetEnumerator()) {
        RunNegativeCode "N19_CCS0040_RetiredRpcAttributes_$($entry.Key)" 'CCS0040' @"
module Retired$($entry.Key)
open Clef.Core.Actors

[<$($entry.Value)>]
let call (target: ActorRef<int>) : Result<int, RpcFault> = Actor.postAndReply target 1
"@
    }

    $supplementGreen = @($results.GetEnumerator() | Where-Object { $_.Key -like 'N19_*' -and $_.Value }).Count
    Write-Host "`nSummary: $green/$total GREEN; N19: $supplementGreen/2 GREEN"
    if ($ExpectRed) {
        if ($green -ne 0 -or $supplementGreen -ne 0) { exit 1 }
        Write-Host "RED baseline confirmed ($total/$total RED; N19: 2/2 RED)."
        exit 0
    }
    if ($green -ne $total -or $supplementGreen -ne 2) { exit 1 }
    exit 0
} finally {
    $workPath = [IO.Path]::GetFullPath($work.FullName)
    if ([IO.Path]::GetDirectoryName($workPath) -eq $tempParent -and $work.Name -match '^clef_actor_phaseA_[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $workPath -Recurse -Force
    }
}


