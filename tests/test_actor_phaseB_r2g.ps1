param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_actor_phaseB_" + [guid]::NewGuid().ToString('N')))
$results = [ordered]@{}

function CheckJson([string]$file, [string]$target = 'cpu') {
    $stdout = & $ClefExe compile $file --target $target --check-only --analysis --no-cache --diag-format json 2>&1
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

function RunPositiveCheck([string]$name, [string]$src, $targetPins = @{cpu = ''}) {
    $pass = $true
    $details = foreach ($target in $targetPins.Keys) {
        $file = Join-Path $work "$name-$target.clef"
        $source = $src.Replace('__PIN__', $targetPins[$target])
        [IO.File]::WriteAllText($file, $source, [Text.UTF8Encoding]::new($false))
        $res = CheckJson $file $target
        $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
        if ($res.rc -ne 0 -or !$res.ok -or $errs.Count -gt 0) { $pass = $false }
        "$target=$(Codes $res)"
    }
    Record $name $pass ($details -join ', ')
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

    RunPositiveCheck 'BP01_ReactorSignalAndTensorPipeline' @'
module BP01
open Clef.Core.Reactors
dimension Time
dimension Voltage
measure ms : Time
measure V : Voltage
axis t : Time
axis Batch
axis Channel

let samplePorts (wave: Signal<t, ms, V>) (frame: Tensor<float<1>, [Batch; Channel]>) =
    let level = Reactor.levelize 2 4
    let shares = Reactor.portFanOut 1 1 2
    let slot = Reactor.tieBreak 0 0 level shares
    let wire = Tensor.bareWireCheck<Batch, Channel> frame
    if slot = 0 then (wave, wire) else (wave, frame)
'@

    RunPositiveCheck 'BP02_ReactorAssociativeCombineWithProof' @'
module BP02
open Clef.Core.Reactors

signature
    val combine : int -> int -> int
    prove assoc : forall a b c.
        combine a (combine b c) |> Proof.equals (combine (combine a b) c)
end
module SumJoin =
    let combine (a: int) (b: int) = a + b
    prove assoc (a: int) (b: int) (c: int) =
        combine a (combine b c) |> Proof.equals (combine (combine a b) c)

let join (a: int) (b: int) = Reactor.combine true a b
'@

    RunPositiveCheck 'BP03_IncrementalTypedCutoff' @'
module BP03
open Clef.Core.Reactors

let sameSign (oldValue: int) (newValue: int) : bool = (oldValue < 0) = (newValue < 0)
let classify (value: int) : int = Incremental.withCutoff sameSign value
'@

    RunPositiveCheck 'BP04_PatBoundedProtocolWithProveLet' @'
module BP04
open Clef.Core.Actors

let advance () =
    let proto = Pat.protocol 4 4 true
    prove let protocolState = proto
    Pat.step proto 4 4 true
'@

    RunPositiveCheck 'BP05_PatSelectiveReceiveO1' @'
module BP05
open Clef.Core.Actors

let dispatch () : int = Pat.selectiveReceive 0 1 1
'@

    RunPositiveCheck 'BP06_DynamicActorSpawn' @'
module BP06
open Clef.Core.Actors

let accumulate (state: int) (msg: int) = state + msg
let start () : Result<ActorRef<int>, RpcFault> = Actor.spawn accumulate 0
'@

    RunPositiveCheck 'BP07_StandaloneAsyncTimerEdge' @'
module BP07
open Clef.Core.Actors
open Clef.Core.SI

let arm () : int = Actor.armTimer 25<ms> 1
'@

    RunPositiveCheck 'BP08_ReactorHardwarePinsValid' @'
module BP08
open Clef.Core.Reactors
axis Batch
axis Height
axis Width
axis Channel

let route (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let level = Reactor.levelize 4 1
    let port = Tensor.bareWireCheck<Batch, Height, Width, Channel> frame
    let pinned = Tensor.pinAxis<__PIN__> port
    (level, pinned)
'@ ([ordered]@{
        cpu = 'Channel, SimdLane'
        gpu = 'Width, WarpLane'
        npu = 'Channel, NpuTile'
        fpga = 'Height, FpgaPipelineStage'
    })

    RunNativeStdout 'BP09_PhaseBNativeStdout' @'
module BP09
open Clef.Core.Actors
open Clef.Core.Reactors

[<EntryPoint>]
let main (_args: array<string>) : int =
    let first = Reactor.tieBreak 1 0 0 1
    let next = Reactor.tieBreak 1 0 1 0
    let selected = Pat.selectiveReceive 0 1 1
    match Actor.spawn (fun (state: int) (msg: int) -> state + msg) selected with
    | Ok _ ->
        if first < next && selected = 1 then
            Console.writeln "PHASE_B_OK"
            0
        else 1
    | Error _ -> 1
'@ 'PHASE_B_OK'

    RunNegativeCode 'BN01_CCS8376_PatUnboundedStar' 'CCS8376' @'
module BN01
open Clef.Core.Actors

let invalid () = Pat.protocol 4 4 false
'@

    RunNegativeCode 'BN02_CCS8377_PatMultisetViolation' 'CCS8377' @'
module BN02
open Clef.Core.Actors

let invalid () =
    let proto = Pat.protocol 4 4 true
    Pat.step proto 5 4 true
'@

    RunNegativeCode 'BN03_CCS8378_PatDuplicateSelectiveTag' 'CCS8378' @'
module BN03
open Clef.Core.Actors

let invalid () = Pat.selectiveReceive 2 2 2
'@

    RunNegativeCode 'BN04_CCS8379_ReactorUnprovedCombine' 'CCS8379' @'
module BN04
open Clef.Core.Reactors

let invalid () = Reactor.combine false 1 2
'@

    RunNegativeCode 'BN05_CCS8379_ReactorUnbalancedPortShares' 'CCS8379' @'
module BN05
open Clef.Core.Reactors

let invalid () = Reactor.portFanOut 2 2 3
'@

    RunNegativeCode 'BN06_CCS0040_RetiredIncrementalCutoff' 'CCS0040' @'
module BN06
open Clef.Core.Reactors

[<IncrementalCutoff>]
let equalValue (a: int) (b: int) = a = b
let node (value: int) = Incremental.withCutoff equalValue value
'@

    RunNegativeCode 'BN07_CCS8485_PatProveLetGhostLeak' 'CCS8485' @'
module BN07
open Clef.Core.Actors

let invalid () =
    let proto = Pat.protocol 4 4 true
    prove let ghostCount = 1
    Pat.step proto ghostCount 1 true
'@

    RunNegativeCode 'BN08_CCS8503_PatProtocolTypeMatch' 'CCS8503' @'
module BN08
open Clef.Core.Actors

let classify<'T when 'T : (ActorRef<int> | int)> (x: 'T) : int =
    match 'T with
    | PatProtocol -> 1
    | _ -> 0
'@

    RunNegativeCode 'BN09_CCS8566_ReactorHiddenStrideCopy' 'CCS8566' @'
module BN09
open Clef.Core.Actors
open Clef.Core.Reactors
axis Height
axis Width

let invalid (frame: Tensor<float<1>, [Height; Width]>) =
    let shares = Reactor.portFanOut 1 1 2
    let view = Tensor.transpose frame
    let contiguous = Tensor.requireContiguous<Height> view
    (shares, contiguous)
'@

    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    if ($total -ne 18) { throw "Expected 18 Phase B cases, ran $total" }
    Write-Host "`nSummary: $green/$total GREEN"
    if ($ExpectRed) {
        if ($green -ne 0) { exit 1 }
        Write-Host "RED baseline confirmed ($total/$total RED)."
        exit 0
    }
    if ($green -ne $total) { exit 1 }
    exit 0
} finally {
    $workPath = [IO.Path]::GetFullPath($work.FullName)
    if ([IO.Path]::GetDirectoryName($workPath) -eq $tempParent -and $work.Name -match '^clef_actor_phaseB_[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $workPath -Recurse -Force
    }
}
