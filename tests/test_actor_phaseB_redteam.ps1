param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-actors\Composer\.artifacts\clef.exe'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_actor_phaseB_rt_" + [guid]::NewGuid().ToString('N')))
$results = [ordered]@{}

function CheckJson([string]$file, [string]$target = 'cpu') {
    $stdout = & $ClefExe compile $file --target $target --check-only --analysis --no-cache --diag-format json 2>&1
    $rc = $LASTEXITCODE
    $raw = ($stdout -join [Environment]::NewLine)
    try {
        $j = $raw | ConvertFrom-Json -ErrorAction Stop
        return @{ ok = [bool]$j.ok; rc = $rc; diagnostics = @($j.diagnostics); raw = $raw }
    } catch {
        return @{ ok = $false; rc = $rc; diagnostics = @(); raw = $raw }
    }
}

function Codes($res) {
    if ($res.diagnostics.Count -eq 0) {
        if ($res.ok) { return 'clean' }
        return "raw-fail(rc=$($res.rc))"
    }
    return (($res.diagnostics | ForEach-Object { "$($_.code)($($_.severity))" } | Sort-Object -Unique) -join ',')
}

function Record([string]$name, [bool]$pass, [string]$detail) {
    $results.Add($name, $pass)
    $tag = if ($pass) { 'GREEN' } else { 'LIFTED' }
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
    Record $name $pass ($details -join '; ')
}

function RunNegativeCases([string]$name, [string]$expectedCode, [object[]]$cases) {
    $pass = $true
    $details = foreach ($c in $cases) {
        $label = $c.label
        $target = if ($c.ContainsKey('target')) { $c.target } else { 'cpu' }
        $file = Join-Path $work "${name}_${label}.clef"
        [IO.File]::WriteAllText($file, $c.src, [Text.UTF8Encoding]::new($false))
        $res = CheckJson $file $target
        $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
        # `alsoExpected`: further codes the case must ALSO report (each required, none other allowed).
        $required = @($expectedCode) + @(if ($c.ContainsKey('alsoExpected')) { $c.alsoExpected })
        $errCodes = @($errs | ForEach-Object { $_.code })
        $hasExpected = @($required | Where-Object { $errCodes -cnotcontains $_ }).Count -eq 0
        $hasWrong = @($errs | Where-Object { $required -cnotcontains $_.code }).Count -gt 0
        $okCase = (!$res.ok) -and $hasExpected -and (!$hasWrong)
        if (-not $okCase) { $pass = $false }
        "${label}[$target]=$(Codes $res)"
    }
    Record $name $pass "expected $expectedCode | $($details -join '; ')"
}

function RunNativeStdout([string]$name, [string]$src, [string]$expectedStdout) {
    $file = Join-Path $work "$name.clef"
    $exe  = Join-Path $work "$name.exe"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --no-cache -o $exe 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe)) {
        Record $name $false "compile failed (rc=$LASTEXITCODE): $(($cOut | Select-Object -First 4) -join ' | ')"
        return
    }
    $runOut = (& $exe 2>&1) -join "`n"
    $runRc = $LASTEXITCODE
    $ok = ($runRc -eq 0) -and ($runOut.Trim() -eq $expectedStdout.Trim())
    Record $name $ok "rc=$runRc stdout='$($runOut.Trim())'"
}

try {
    # -------------------------------------------------------------------------
    # 1. RT_B01 - RT_B04: RFC 0014 Reactor Unification Attacks (CCS8565-CCS8567)
    # -------------------------------------------------------------------------

    # RT_B01: Hidden layout copy: transposing 4D tensor inside reactor reverses logical axes
    # to [Channel; Width; Height; Batch] while physical innermost remains Channel, so requiring
    # contiguity on Batch (the new logical innermost axis) or Height must fail with CCS8566.
    RunNegativeCases 'RT_B01_ReactorHiddenLayoutCopy' 'CCS8566' @(
        @{
            label = 'transpose4DBatch'
            src = @'
module RtB01a
open Clef.Core.Reactors
axis Batch
axis Height
axis Width
axis Channel

let bad (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let level = Reactor.levelize 1 2
    let shares = Reactor.portFanOut 1 1 2
    let tr = Tensor.transpose frame
    let c = Tensor.requireContiguous<Batch> tr
    (level, shares, c)
'@
        },
        @{
            label = 'nonInnermost4D'
            src = @'
module RtB01b
open Clef.Core.Reactors
axis Batch
axis Height
axis Width
axis Channel

let bad (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let shares = Reactor.portFanOut 1 3 4
    let c = Tensor.requireContiguous<Height> frame
    (shares, c)
'@
        }
    )

    # RT_B02: Invalid hardware-axis pin across pathways & conflicting double-pin -> CCS8565
    RunNegativeCases 'RT_B02_InvalidHardwareAxisPin' 'CCS8565' @(
        @{
            label = 'warpOnCpu'
            target = 'cpu'
            src = @'
module RtB02a
open Clef.Core.Reactors
axis Batch
axis Height
axis Width
axis Channel

let bad (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let level = Reactor.levelize 0 1
    let p = Tensor.pinAxis<Width, WarpLane> frame
    (level, p)
'@
        },
        @{
            label = 'fpgaOnGpu'
            target = 'gpu'
            src = @'
module RtB02b
open Clef.Core.Reactors
axis Batch
axis Height
axis Width
axis Channel

let bad (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let level = Reactor.levelize 0 1
    let p = Tensor.pinAxis<Height, FpgaPipelineStage> frame
    (level, p)
'@
        },
        @{
            label = 'doublePinConflict'
            target = 'cpu'
            src = @'
module RtB02c
open Clef.Core.Reactors
axis Batch
axis Height
axis Width
axis Channel

let bad (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let level = Reactor.levelize 0 1
    let p1 = Tensor.pinAxis<Channel, SimdLane> frame
    let p2 = Tensor.pinAxis<Width, SimdLane> p1
    (level, p2)
'@
        }
    )

    # RT_B03: BAREWire physical stride mismatch across federated reactor boundary -> CCS8567
    # Transposing [Batch; Height; Width; Channel] keeps physical strides [Batch; Height; Width; Channel],
    # so asserting logical transposed wire order [Channel; Width; Height; Batch] (or any permuted descriptor)
    # must fail with CCS8567.
    RunNegativeCases 'RT_B03_BareWireStrideMismatch' 'CCS8567' @(
        @{
            label = 'transposedLogicalOrder'
            src = @'
module RtB03a
open Clef.Core.Reactors
axis Batch
axis Height
axis Width
axis Channel

let bad (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let level = Reactor.levelize 2 2
    let shares = Reactor.portFanOut 1 1 2
    let tr = Tensor.transpose frame
    let wire = Tensor.bareWireCheck<Channel, Width, Height, Batch> tr
    (level, shares, wire)
'@
        },
        @{
            label = 'permutedDescriptor'
            src = @'
module RtB03b
open Clef.Core.Reactors
axis Batch
axis Height
axis Width
axis Channel

let bad (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let level = Reactor.levelize 2 2
    let wire = Tensor.bareWireCheck<Batch, Channel, Height, Width> frame
    (level, wire)
'@
        }
    )

    # RT_B04: Positive control across all 4 targets (cpu, gpu, npu, fpga)
    RunPositiveCheck 'RT_B04_PositiveRfc0014ReactorAllTargets' @'
module RtB04
open Clef.Core.Reactors
dimension Time
dimension Voltage
measure ms : Time
measure V : Voltage
axis t : Time
axis Batch
axis Height
axis Width
axis Channel

let pipeline (wave: Signal<t, ms, V>) (frame: Tensor<float<1>, [Batch; Height; Width; Channel]>) =
    let level = Reactor.levelize 3 4
    let shares = Reactor.portFanOut 1 3 4
    let wire = Tensor.bareWireCheck<Batch, Height, Width, Channel> frame
    let contig = Tensor.requireContiguous<Channel> wire
    let pinned = Tensor.pinAxis<__PIN__> contig
    let slot = Reactor.tieBreak 1 0 level shares
    if slot >= 0 then (wave, pinned) else (wave, frame)
'@ ([ordered]@{
        cpu  = 'Channel, SimdLane'
        gpu  = 'Width, WarpLane'
        npu  = 'Channel, NpuTile'
        fpga = 'Height, FpgaPipelineStage'
    })

    # -------------------------------------------------------------------------
    # 2. RT_B05 - RT_B09: Pat Mailbox Protocol Attacks (CCS8376-8378, 8485, 8503)
    # -------------------------------------------------------------------------

    # RT_B05: Unbounded * and negative/non-literal bounds in Pat.protocol -> CCS8376
    RunNegativeCases 'RT_B05_PatProtocolBounds' 'CCS8376' @(
        @{
            label = 'unboundedStar'
            src = @'
module RtB05a
open Clef.Core.Actors
let bad () = Pat.protocol 4 4 false
'@
        },
        @{
            label = 'negSendBound'
            src = @'
module RtB05b
open Clef.Core.Actors
let bad () = Pat.protocol (-1) 4 true
'@
        },
        @{
            label = 'negRecvBound'
            src = @'
module RtB05c
open Clef.Core.Actors
let bad () = Pat.protocol 4 (-1) true
'@
        },
        @{
            label = 'nonLiteralBound'
            src = @'
module RtB05d
open Clef.Core.Actors
let bad (n: int) = Pat.protocol n 4 true
'@
        }
    )

    # RT_B06: Pat.step overflow, negative step, and multi-step accumulation -> CCS8377
    RunNegativeCases 'RT_B06_PatStepViolations' 'CCS8377' @(
        @{
            label = 'singleOverflow'
            src = @'
module RtB06a
open Clef.Core.Actors
let bad () =
    let proto = Pat.protocol 4 4 true
    Pat.step proto 5 0 true
'@
        },
        @{
            label = 'negStep'
            src = @'
module RtB06b
open Clef.Core.Actors
let bad () =
    let proto = Pat.protocol 4 4 true
    Pat.step proto (-1) 0 true
'@
        },
        @{
            label = 'multiStepAccumOverflow'
            src = @'
module RtB06c
open Clef.Core.Actors
let bad () =
    let proto = Pat.protocol 4 4 true
    let p1 = Pat.step proto 2 1 true
    let p2 = Pat.step p1 2 1 true
    Pat.step p2 1 0 true
'@
        }
    )

    # RT_B07: Pat.selectiveReceive duplicate tag, negative table tag, negative msg tag -> CCS8378
    RunNegativeCases 'RT_B07_PatSelectiveReceiveBadTags' 'CCS8378' @(
        @{
            label = 'dupTag'
            src = @'
module RtB07a
open Clef.Core.Actors
let bad () = Pat.selectiveReceive 3 3 3
'@
        },
        @{
            label = 'negTableTag'
            src = @'
module RtB07b
open Clef.Core.Actors
let bad () = Pat.selectiveReceive (-1) 2 2
'@
        },
        @{
            label = 'negMsgTag'
            src = @'
module RtB07c
open Clef.Core.Actors
let bad () = Pat.selectiveReceive 0 2 (-1)
'@
        }
    )

    # RT_B08: prove let ghost protocol state leaked through helper / lambda / return -> CCS8485
    RunNegativeCases 'RT_B08_ProveLetGhostLeak' 'CCS8485' @(
        @{
            label = 'viaHelper'
            src = @'
module RtB08a
open Clef.Core.Actors
let idSession (s: PatSession) : PatSession = s
let bad () : PatSession =
    let proto = Pat.protocol 4 4 true
    prove let ghostState = proto
    idSession ghostState
'@
        },
        @{
            label = 'viaLambda'
            src = @'
module RtB08b
open Clef.Core.Actors
let bad () : PatSession =
    let proto = Pat.protocol 4 4 true
    prove let ghostState = proto
    let escape = fun () -> ghostState
    escape ()
'@
        },
        @{
            label = 'viaReturn'
            src = @'
module RtB08c
open Clef.Core.Actors
let bad () : PatSession =
    let proto = Pat.protocol 4 4 true
    prove let ghostState = proto
    ghostState
'@
        }
    )

    # RT_B09: Branching on PatProtocol, ReactorLevel, PortFraction, Option<PatProtocol>, Or-pattern -> CCS8503
    RunNegativeCases 'RT_B09_CoeffectTypeMatch' 'CCS8503' @(
        @{
            label = 'PatProtocol'
            src = @'
module RtB09a
open Clef.Core.Actors
let bad<'T when 'T : (ActorRef<int> | int)> (x: 'T) : int =
    match 'T with
    | PatProtocol -> 1
    | _ -> 0
'@
        },
        @{
            label = 'ReactorLevel'
            src = @'
module RtB09b
open Clef.Core.Reactors
let bad<'T when 'T : (int | float)> (x: 'T) : int =
    match 'T with
    | ReactorLevel -> 1
    | _ -> 0
'@
        },
        @{
            label = 'PortFraction'
            src = @'
module RtB09c
open Clef.Core.Reactors
let bad<'T when 'T : (int | float)> (x: 'T) : int =
    match 'T with
    | PortFraction -> 1
    | _ -> 0
'@
        },
        @{
            label = 'OptionPatProtocol'
            src = @'
module RtB09d
open Clef.Core.Actors
let bad<'T when 'T : (Option<int> | int)> (x: 'T) : int =
    match 'T with
    | Option<PatProtocol> -> 1
    | _ -> 0
'@
        },
        @{
            label = 'OrPatternPortFraction'
            src = @'
module RtB09e
open Clef.Core.Reactors
let bad<'T when 'T : (int | float)> (x: 'T) : int =
    match 'T with
    | int | PortFraction -> 1
    | _ -> 0
'@
        }
    )

    # -------------------------------------------------------------------------
    # 3. RT_B10 - RT_B13: Reactor Conservation, Associative Combine & Cutoff
    # -------------------------------------------------------------------------

    # RT_B10: Reactor.portFanOut under-summed, over-summed, zero share -> CCS8379
    RunNegativeCases 'RT_B10_ReactorPortFanOutUnbalanced' 'CCS8379' @(
        @{
            label = 'underSum'
            src = @'
module RtB10a
open Clef.Core.Reactors
let bad () = Reactor.portFanOut 1 2 4
'@
        },
        @{
            label = 'overSum'
            src = @'
module RtB10b
open Clef.Core.Reactors
let bad () = Reactor.portFanOut 3 2 4
'@
        },
        @{
            label = 'zeroShare'
            src = @'
module RtB10c
open Clef.Core.Reactors
let bad () = Reactor.portFanOut 0 4 4
'@
        }
    )

    # RT_B11: Reactor.combine false (unproved associativity) & non-literal bool -> CCS8379
    RunNegativeCases 'RT_B11_ReactorCombineUnproved' 'CCS8379' @(
        @{
            label = 'falseLit'
            src = @'
module RtB11a
open Clef.Core.Reactors
let bad () = Reactor.combine false 10 20
'@
        },
        @{
            label = 'nonLitBool'
            src = @'
module RtB11b
open Clef.Core.Reactors
let bad (proved: bool) = Reactor.combine proved 10 20
'@
        }
    )

    # RT_B12: Retired [<IncrementalCutoff>] on top-level let -> CCS0040
    RunNegativeCases 'RT_B12_RetiredIncrementalCutoff' 'CCS0040' @(
        @{
            label = 'topLevelLet'
            src = @'
module RtB12
open Clef.Core.Reactors

[<IncrementalCutoff>]
let sameVal (a: int) (b: int) : bool = a = b
let node (x: int) : int = Incremental.withCutoff sameVal x
'@
        }
    )

    # RT_B13: Positive control: signature ... end associative prove law + Reactor.combine true + Incremental.withCutoff
    RunPositiveCheck 'RT_B13_PositiveAssocSigAndCutoff' @'
module RtB13
open Clef.Core.Reactors

signature
    val combine : int -> int -> int
    prove assoc : forall a b c.
        combine a (combine b c) |> Proof.equals (combine (combine a b) c)
end
module AddMonoid =
    let combine (a: int) (b: int) = a + b
    prove assoc (a: int) (b: int) (c: int) =
        combine a (combine b c) |> Proof.equals (combine (combine a b) c)

let sameMod (a: int) (b: int) : bool = (a / 10) = (b / 10)
let run (x: int) (y: int) =
    let joined = Reactor.combine true x y
    let gated = Incremental.withCutoff sameMod (AddMonoid.combine x y)
    (joined, gated)
'@

    # -------------------------------------------------------------------------
    # 4. RT_B14 - RT_B18: Spawn, armTimer, tieBreak, Native/MLIR Hygiene, Coexistence
    # -------------------------------------------------------------------------

    # RT_B14: Actor.armTimer zero / negative delay boundary check
    # A non-positive timer delay (0<ms> or -5<ms>) must be rejected at compile time (not silently accepted).
    $b14Cases = @(
        @{
            label = 'zeroDelay'
            src = @'
module RtB14a
open Clef.Core.Actors
open Clef.Core.SI
let bad () : int = Actor.armTimer 0<ms> 1
'@
        },
        @{
            label = 'negDelay'
            src = @'
module RtB14b
open Clef.Core.Actors
open Clef.Core.SI
let bad () : int = Actor.armTimer ((-5) * 1<ms>) 1
'@
        }
    )
    $b14Pass = $true
    $b14Details = foreach ($c in $b14Cases) {
        $file = Join-Path $work "RT_B14_$($c.label).clef"
        [IO.File]::WriteAllText($file, $c.src, [Text.UTF8Encoding]::new($false))
        $res = CheckJson $file
        $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
        if ($res.ok -or $errs.Count -eq 0) { $b14Pass = $false }
        "$($c.label)=$(Codes $res)"
    }
    Record 'RT_B14_ArmTimerNonPositiveDelay' $b14Pass "expected error on <=0<ms> delay | $($b14Details -join '; ')"

    # RT_B15: Positive Actor.spawn + Actor.armTimer 10<ms> 1 + Pat.selectiveReceive 0 1 1 + Reactor.tieBreak native .exe
    RunNativeStdout 'RT_B15_PositivePhaseBNativeExec' @'
module RtB15
open Clef.Core.Actors
open Clef.Core.Reactors
open Clef.Core.SI

[<EntryPoint>]
let main (_args: array<string>) : int =
    let timerTag = Actor.armTimer 10<ms> 1
    let sel = Pat.selectiveReceive 0 1 1
    let k0 = Reactor.tieBreak 1 0 2 3
    let k1 = Reactor.tieBreak 1 0 2 4
    let k2 = Reactor.tieBreak 1 0 3 0
    let k3 = Reactor.tieBreak 1 1 0 0
    let k4 = Reactor.tieBreak 2 0 0 0
    let lvl = Reactor.levelize 2 4
    let fan = Reactor.portFanOut 1 3 4
    let pair = Reactor.combine true 10 20
    let proto = Pat.protocol 4 4 true
    prove let ghostSnap = proto
    let _p1 = Pat.step proto 2 1 true
    let gated = Incremental.withCutoff (fun (a: int) (b: int) -> a = b) (fst pair + snd pair)
    match Actor.spawn (fun (state: int) (msg: int) -> state + msg) gated with
    | Ok _ ->
        if timerTag = 1 && sel = 1 && k0 < k1 && k1 < k2 && k2 < k3 && k3 < k4 && lvl = 2 && fan = 4 && gated = 30 then
            Console.writeln "RT_B15_NATIVE_OK"
            0
        else
            Console.writeln "RT_B15_NATIVE_BAD"
            1
    | Error _ ->
        Console.writeln "RT_B15_SPAWN_ERR"
        1
'@ 'RT_B15_NATIVE_OK'

    # RT_B16: --emit-ir MLIR hygiene check (zero unrealized_conversion_cast, llvm., cont., erased prove let)
    $b16Src = @'
module RtB16
open Clef.Core.Actors
open Clef.Core.Reactors
open Clef.Core.SI

[<EntryPoint>]
let main (_args: array<string>) : int =
    let proto = Pat.protocol 4 4 true
    prove let erasedGhostProtoSentinel = proto
    let _p1 = Pat.step proto 2 2 true
    let sel = Pat.selectiveReceive 0 1 1
    let t = Actor.armTimer 10<ms> sel
    let lvl = Reactor.levelize 1 2
    let fan = Reactor.portFanOut 1 1 2
    let key = Reactor.tieBreak 1 0 lvl fan
    let joined = Reactor.combine true t key
    let v = Incremental.withCutoff (fun (a: int) (b: int) -> a = b) (fst joined)
    match Actor.spawn (fun (s: int) (m: int) -> s + m) v with
    | Ok _ -> 0
    | Error _ -> 1
'@
    $b16File = Join-Path $work 'RT_B16_PhaseBMlirHygiene.clef'
    $b16Mlir = Join-Path $work 'RT_B16_PhaseBMlirHygiene.mlir'
    [IO.File]::WriteAllText($b16File, $b16Src, [Text.UTF8Encoding]::new($false))
    $emitOut = & $ClefExe compile $b16File --emit-ir --no-cache -o $b16Mlir 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $b16Mlir)) {
        Record 'RT_B16_PhaseBMlirHygiene' $false "emit-ir failed (rc=$LASTEXITCODE): $(($emitOut | Select-Object -First 4) -join ' | ')"
    } else {
        $ir = [IO.File]::ReadAllText($b16Mlir)
        $hits = @()
        if ($ir -match 'unrealized_conversion_cast') { $hits += 'unrealized_conversion_cast' }
        if ($ir -match '\bllvm\.') { $hits += 'llvm.' }
        if ($ir -match '\bcont\.') { $hits += 'cont.' }
        if ($ir -match 'erasedGhostProtoSentinel') { $hits += 'erasedGhostProtoSentinel' }
        Record 'RT_B16_PhaseBMlirHygiene' ($hits.Count -eq 0) $(if ($hits.Count -eq 0) { 'clean MLIR (0 forbidden ops/symbols)' } else { "found forbidden: $($hits -join ', ')" })
    }

    # RT_B17: Positive Pat.step proto 2 2 false (refused reservation preserves budget) vs Pat.step proto 5 0 true (CCS8377)
    $b17PosFile = Join-Path $work 'RT_B17_pos.clef'
    $b17NegFile = Join-Path $work 'RT_B17_neg.clef'
    [IO.File]::WriteAllText($b17PosFile, @'
module RtB17Pos
open Clef.Core.Actors
let ok () =
    let proto = Pat.protocol 4 4 true
    let pRefused = Pat.step proto 2 2 false
    Pat.step pRefused 4 4 true
'@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText($b17NegFile, @'
module RtB17Neg
open Clef.Core.Actors
let bad () =
    let proto = Pat.protocol 4 4 true
    Pat.step proto 5 0 true
'@, [Text.UTF8Encoding]::new($false))
    $r17Pos = CheckJson $b17PosFile
    $r17Neg = CheckJson $b17NegFile
    $posOk = $r17Pos.ok -and (@($r17Pos.diagnostics | Where-Object { $_.severity -eq 'error' }).Count -eq 0)
    $negErrs = @($r17Neg.diagnostics | Where-Object { $_.severity -eq 'error' })
    $negOk = (!$r17Neg.ok) -and (@($negErrs | Where-Object { $_.code -ceq 'CCS8377' }).Count -gt 0) -and (@($negErrs | Where-Object { $_.code -cne 'CCS8377' }).Count -eq 0)
    Record 'RT_B17_PatStepAdmissionSensitivity' ($posOk -and $negOk) "refusedPos=$(Codes $r17Pos); overflowNeg=$(Codes $r17Neg) (expected CCS8377)"

    # RT_B18: Positive Clef.Signal vs Reactor namespace coexistence (check + native exec)
    RunNativeStdout 'RT_B18_SignalAndReactorCoexistence' @'
module RtB18
open Clef.Core.Actors
open Clef.Core.Reactors
dimension Time
dimension Voltage
measure s : Time
measure V : Voltage
axis t : Time
axis f : 1 / Time

[<EntryPoint>]
let main (_args: array<string>) : int =
    let wav : Signal<t, s, V> = Signal.of4 0.5<s> 1.0<V> 2.0<V> 3.0<V> 4.0<V>
    let back : Signal<t, s, V> = Signal.ifft (Signal.fft wav)
    let v1 = Signal.get back 1
    let lvl = Reactor.levelize 1 2
    let shares = Reactor.portFanOut 1 1 2
    let key = Reactor.tieBreak 1 0 lvl shares
    let joined = Reactor.combine true lvl shares
    if v1 > 1.99<V> && v1 < 2.01<V> && key > 0 && fst joined = 1 && snd joined = 2 then
        Console.writeln "RT_B18_COEXIST_OK"
        0
    else
        Console.writeln "RT_B18_COEXIST_BAD"
        1
'@ 'RT_B18_COEXIST_OK'

    # -------------------------------------------------------------------------
    # 5. RT_B19 - RT_B22: Deep Adversarial Soundness Probes
    # -------------------------------------------------------------------------

    # RT_B19: Pat protocol session aliasing / copy-fork bypass (8 sends on maxSends=4 protocol) -> CCS8377
    RunNegativeCases 'RT_B19_PatSessionForkBypass' 'CCS8377' @(
        @{
            label = 'doubleStepSameProto'
            src = @'
module RtB19
open Clef.Core.Actors
let bad () =
    let proto = Pat.protocol 4 4 true
    let p1 = Pat.step proto 4 0 true
    let p2 = Pat.step proto 4 0 true
    (p1, p2)
'@
        }
    )

    # RT_B20: Pat.selectiveReceive literal messageTag outside declared dispatch table {0, 1} -> CCS8378
    RunNegativeCases 'RT_B20_PatSelectiveReceiveOutOfRangeMsgTag' 'CCS8378' @(
        @{
            label = 'msgTagNotInTable'
            src = @'
module RtB20
open Clef.Core.Actors
let bad () = Pat.selectiveReceive 0 1 99
'@
        }
    )

    # RT_B21: Multi-shot DCont.cloneFrame rejects Actor.spawn and Actor.armTimer (CCS8366)
    RunNegativeCases 'RT_B21_MultiShotRejectsPhaseBActorOps' 'CCS8366' @(
        @{
            label = 'cloneArmTimer'
            src = @'
module RtB21a
open Clef.Core.Actors
open Clef.Core.SI
let bad () =
    let f = DCont.frame 1 (fun (x: int) -> Actor.armTimer 10<ms> x)
    let g = DCont.cloneFrame f
    DCont.resume g 1
'@
        },
        @{
            label = 'cloneSpawn'
            src = @'
module RtB21b
open Clef.Core.Actors
let bad () =
    let f = DCont.frame 1 (fun (x: int) -> Actor.spawn (fun (s: int) (m: int) -> s + m) x)
    let g = DCont.cloneFrame f
    DCont.resume g 0
'@
        }
    )

    # RT_B22: Passing a `prove let` ghost PatSession as arg 0 of Pat.step should report CCS8485 only (no spurious CCS8377)
    RunNegativeCases 'RT_B22_ProveLetGhostProtoStepCleanDiag' 'CCS8485' @(
        @{
            label = 'ghostProtoArg0'
            src = @'
module RtB22
open Clef.Core.Actors
let bad () =
    prove let ghostProto = Pat.protocol 4 4 true
    Pat.step ghostProto 1 1 true
'@
        }
    )

    # RT_B23: Sibling `let p = 123` shadow before `let p = Pat.protocol 4 4 true; Pat.step p 2 2 true` -> clean (no CCS8377 FP)
    RunPositiveCheck 'RT_B23_SiblingShadowBeforePatStep_Clean' @'
module RtB23
open Clef.Core.Actors

let good (flag: bool) =
    let r =
        if flag then
            let p = 123
            p
        else 0
    let p = Pat.protocol 4 4 true
    Pat.step p 2 2 true
'@

    # -------------------------------------------------------------------------
    # 6. Round-4 structural probes (R4-BUG-06, R4-BUG-08, R4-BUG-11)
    # -------------------------------------------------------------------------

    # P5_3 / R_P5_4c: R4-BUG-08 - an unrelated, nested `prove let p0` must not hide an over-budget runtime step -> CCS8377
    RunNegativeCases 'P5_3_R_P5_4c_UnrelatedProveLetGhostBypass' 'CCS8377' @(
        @{
            label = 'unrelatedNestedProveLet'
            src = @'
module P53
open Clef.Core.Actors
let bad () =
    let p0 = Pat.protocol 1 0 true
    let _ = Pat.step p0 999 999 true
    let _ = (prove let p0 = 0; ())
    ()
'@
        }
    )

    # R_P5_4b: R4-BUG-06 positive - protocol reached through a `LetTup` tuple-literal destructure -> clean
    RunPositiveCheck 'R_P5_4b_LetTupProtoStep_Clean' @'
module RP54b
open Clef.Core.Actors

let good () =
    let p0 = Pat.protocol 4 4 true
    let (q, _) = (p0, 1)
    Pat.step q 1 0 true
'@

    # R_P5_4d: R4-BUG-06 positive - protocol projected out of a matched tuple and stepped once -> clean
    RunPositiveCheck 'R_P5_4d_MatchTupleProtoStep_Clean' @'
module RP54d
open Clef.Core.Actors

let good () =
    let p0 = Pat.protocol 4 4 true
    match (p0, 1) with
    | (q, _) -> Pat.step q 1 0 true
'@

    # CS6: R4-BUG-11 - `PatProtocol` coeffect hidden behind a type abbreviation in `match 'T with` -> CCS8503 at the arm.
    # `PatProtocol` is a coeffect, not a declared type, so the abbreviation itself is also CCS0039 (undefined type name).
    RunNegativeCases 'CS6_AbbrevPatProtocolTypeMatch' 'CCS8503' @(
        @{
            label = 'abbrevPatProtocol'
            alsoExpected = @('CCS0039')
            src = @'
module Cs6
open Clef.Core.Actors
type MyProto = PatProtocol
let bad<'T when 'T : (ActorRef<int> | int)> (x: 'T) : int =
    match 'T with
    | MyProto -> 1
    | _ -> 0
'@
        }
    )

    # R5: affine Pat sessions bound through a LetTup slot or a record field (CCS8377 keyed on the producing call)
    RunNegativeCases 'R5_05g_LetTupBoundProtocolFork' 'CCS8377' @(
        @{
            label = 'LetTupBoundProtocolFork'
            src = @'
module R505g
open Clef.Core.Actors

let bad () =
    let (p, _) = (Pat.protocol 4 4 true, 0)
    let a = Pat.step p 4 0 true
    let b = Pat.step p 4 0 true
    (a, b)
'@
        }
    )

    RunNegativeCases 'R5_05h_RecordBoundProtocolFork' 'CCS8377' @(
        @{
            label = 'RecordBoundProtocolFork'
            src = @'
module R505h
open Clef.Core.Actors

type PBox = { P : PatSession }

let bad () =
    let r = { P = Pat.protocol 4 4 true }
    let a = Pat.step r.P 4 0 true
    let b = Pat.step r.P 4 0 true
    (a, b)
'@
        }
    )

    # -------------------------------------------------------------------------
    # 6. Mega-Audit 2 (MA2-07..20) & MA3-05 Phase-B Regression Pins
    # -------------------------------------------------------------------------

    # MA2-07: Generic `match 'T with` second specialization checked for CCS8376 and CCS8379
    RunNegativeCases 'MA2_07a_GenericTypeMatchSecondSpecPatProtocol' 'CCS8376' @(
        @{
            label = 'secondSpecUnboundedStar'
            src = @'
module Ma207a
open Clef.Core.Actors

let pick<'T when 'T : (int | string)> (x: 'T) =
    match 'T with
    | int -> Pat.protocol 1 1 true
    | string -> Pat.protocol 1 1 false

let bad () =
    let _ = pick 1
    pick "boom"
'@
        }
    )

    RunNegativeCases 'MA2_07b_GenericTypeMatchSecondSpecReactorCombine' 'CCS8379' @(
        @{
            label = 'secondSpecUnprovedCombine'
            src = @'
module Ma207b
open Clef.Core.Reactors

let pick<'T when 'T : (int | string)> (x: 'T) =
    match 'T with
    | int -> Reactor.combine true 1 2
    | string -> Reactor.combine false 1 2

let bad () =
    let _ = pick 1
    pick "boom"
'@
        }
    )

    # MA2-08 & MA2-09: `prove let` ghost Pat.step violation -> CCS8377; top-level `prove let` Pat.protocol -> CCS8376
    RunNegativeCases 'MA2_08_ProveLetGhostPatStepViolation' 'CCS8377' @(
        @{
            label = 'ghostPatStepOverflow'
            src = @'
module Ma208
open Clef.Core.Actors

let bad () =
    let p0 = Pat.protocol 2 2 true
    prove let _g = Pat.step p0 999 999 true
    Pat.step p0 1 1 true
'@
        }
    )

    RunNegativeCases 'MA2_09_TopLevelProveLetPatProtocolUnbounded' 'CCS8376' @(
        @{
            label = 'topLevelProveLetUnbounded'
            src = @'
module Ma209
open Clef.Core.Actors

prove let bad () = Pat.protocol 1 1 false
'@
        }
    )

    # MA2-10: Large multiset sum overflow (4e18 + 4e18 > 5e18 without i64 wraparound) -> CCS8377
    RunNegativeCases 'MA2_10_PatMultisetOverflowNoWrap' 'CCS8377' @(
        @{
            label = 'largeSumOverflow'
            src = @'
module Ma210
open Clef.Core.Actors

let bad () =
    let p0 = Pat.protocol 5000000000000000000 5000000000000000000 true
    let p1 = Pat.step p0 4000000000000000000 0 true
    Pat.step p1 4000000000000000000 0 true
'@
        }
    )

    # MA2-11 / MA3-05: Reactor.tieBreak out-of-range alias & unproved runtime var -> CCS0001
    RunNegativeCases 'MA2_11_ReactorTieBreakBoundsAndRuntimeVar' 'CCS0001' @(
        @{
            label = 'aliasSlotOutOfRange'
            src = @'
module Ma211a
open Clef.Core.Reactors

let bad () =
    let badSlot = 70000
    Reactor.tieBreak 0 0 0 badSlot
'@
        },
        @{
            label = 'unprovedRuntimeVar'
            src = @'
module Ma211b
open Clef.Core.Reactors

let bad (slot: int) =
    Reactor.tieBreak 0 0 0 slot
'@
        }
    )

    # MA2-15: Impure Incremental.withCutoff mutating counter -> CCS8379; aliased `let ok = true; Reactor.combine ok 1 2` -> clean
    RunNegativeCases 'MA2_15a_ImpureIncrementalCutoffMutates' 'CCS8379' @(
        @{
            label = 'mutatingCutoff'
            src = @'
module Ma215a
open Clef.Core.Reactors

let bad (x: int) =
    let mutable hits = 0
    Incremental.withCutoff (fun (a: int) (b: int) ->
        hits <- hits + 1
        a = b) x
'@
        }
    )

    RunPositiveCheck 'MA2_15b_AliasedTrueReactorCombine_Clean' @'
module Ma215b
open Clef.Core.Reactors

let good () =
    let ok = true
    Reactor.combine ok 1 2
'@

    # MA2-20: Aliased out-of-table tag in Pat.selectiveReceive -> CCS8378
    RunNegativeCases 'MA2_20_SelectiveReceiveAliasedOutOfRangeTag' 'CCS8378' @(
        @{
            label = 'aliasedTagOutOfTable'
            src = @'
module Ma220
open Clef.Core.Actors

let bad () =
    let t = 2
    Pat.selectiveReceive 0 1 t
'@
        }
    )

    # -------------------------------------------------------------------------
    # 7. Wave-5 Audit Regression Pins (RT_B24 - RT_B26)
    # -------------------------------------------------------------------------

    # RT_B24 (F3-01): `prove let` Reactor.combine false must still be rejected with CCS8379
    RunNegativeCases 'RT_B24_ProveLetReactorCombineFalse' 'CCS8379' @(
        @{
            label = 'proveLetCombineFalse'
            src = @'
module RtB24
open Clef.Core.Reactors

let bad () =
    prove let g = Reactor.combine false 1 2
    0
'@
        }
    )

    # RT_B25 (F2-16): Incremental.map1 & Incremental.map2 with impure cutoff predicate -> CCS8379
    RunNegativeCases 'RT_B25_IncrementalMapImpureCutoff' 'CCS8379' @(
        @{
            label = 'map1ImpureCutoff'
            src = @'
module RtB25a
open Clef.Core.Reactors

let bad () =
    let mutable c = 0
    let x = Incremental.var 1
    Incremental.map1 (fun a b -> c <- c + 1; a = b) x (fun v -> v + 1)
'@
        },
        @{
            label = 'map2ImpureCutoff'
            src = @'
module RtB25b
open Clef.Core.Reactors

let bad () =
    let mutable c = 0
    let x = Incremental.var 1
    let y = Incremental.var 2
    Incremental.map2 (fun a b -> c <- c + 1; a = b) x y (fun a b -> a + b)
'@
        }
    )

    # RT_B26 (F3-08): Pat.step with recvs > sends -> CCS8377
    RunNegativeCases 'RT_B26_PatStepRecvsGtSends' 'CCS8377' @(
        @{
            label = 'recvsExceedSends'
            src = @'
module RtB26
open Clef.Core.Actors

let bad () =
    let proto = Pat.protocol 4 4 true
    Pat.step proto 1 2 true
'@
        }
    )

    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    Write-Host "`nRed-Team Summary: $green/$total GREEN ($($total - $green) LIFTED)"
    if ($green -ne $total) { exit 1 }
    exit 0
} finally {
    $workPath = [IO.Path]::GetFullPath($work.FullName)
    if ([IO.Path]::GetDirectoryName($workPath) -eq $tempParent -and $work.Name -match '^clef_actor_phaseB_rt_[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $workPath -Recurse -Force -ErrorAction SilentlyContinue
    }
}
