param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-rfc0011\Composer\.artifacts\clef.exe',
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0014_" + [guid]::NewGuid().ToString('N')))
$results = [ordered]@{}

function CheckJson([string]$file) {
    $stdout = & $ClefExe compile $file --check-only --analysis --no-cache --diag-format json 2>&1
    $rc = $LASTEXITCODE
    $raw = ($stdout -join [Environment]::NewLine)
    try {
        $j = $raw | ConvertFrom-Json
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
    return (($res.diagnostics | ForEach-Object { $_.code } | Sort-Object -Unique) -join ',')
}

function Record([string]$name, [bool]$pass, [string]$detail) {
    $results.Add($name, $pass)
    $tag = if ($pass) { 'GREEN' } else { 'RED' }
    Write-Host "[$tag] $name  $detail"
}

function RunPositiveCheck([string]$name, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    Record $name ($res.ok -and $errs.Count -eq 0) (Codes $res)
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

function RunMlirZeroCopy([string]$name, [string]$src) {
    $file = Join-Path $work "$name.clef"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --emit-ir --no-cache -o $mlir 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $mlir)) {
        Record $name $false "emit-ir failed (rc=$LASTEXITCODE)"
        return
    }
    $ir = [IO.File]::ReadAllText($mlir)
    $hasCopyOrFlop = ($ir -match 'arith\.mulf|arith\.addf|arith\.divf|llvm\.call @malloc|llvm\.call @memcpy')
    $hasCast = ($ir -match 'unrealized_conversion_cast')
    Record $name ((-not $hasCopyOrFlop) -and (-not $hasCast)) $(if ($hasCopyOrFlop -or $hasCast) { 'found unexpected copy/FLOP/cast in zero-copy view' } else { 'zero-copy stride view verified' })
}

try {
    # =========================================================================
    # PHASE 1: DIMENSION-COUPLED SIGNAL & FIELD AXES
    # =========================================================================

    RunPositiveCheck 'R2G_14_01_ContextualAxisDeclAndSignature' @'
module R2G1401
dimension Length
dimension Time
measure s : Time
measure m : Length
basis North, East, Up : Length (+)

axis t : Time
axis f : 1 / Time
axis x, y : Length
axis gx = basis North

// Contextual keyword: `axis` remains a valid ordinary identifier
let useAxisIdent (axis: int) : int = axis + 1

signature
    axis ts : Time
    axis fs : 1 / Time
    val analyze : Signal<ts, s, m> -> Signal<fs, 1/s, m*s>
end
module SpectralDsp =
    axis ts : Time
    axis fs : 1 / Time
    let analyze (sigIn: Signal<ts, s, m>) : Signal<fs, 1/s, m*s> =
        Signal.fft sigIn
'@

    RunNativeStdout 'R2G_14_02_SignalDiffIntegrateNativeExec' @'
module R2G1402
dimension Length
dimension Time
measure s : Time
measure m : Length

axis t : Time

let velocity (pos: Signal<t, s, m>) : Signal<t, s, m/s> =
    Signal.diff pos

let accel (pos: Signal<t, s, m>) : Signal<t, s, m/s^2> =
    Signal.diff (Signal.diff pos)

[<EntryPoint>]
let main (_args: array<string>) : int =
    // Quadratic position p(t) = t^2 sampled at dt = 0.5 s: [0.0, 0.25, 1.0, 2.25]
    let pos : Signal<t, s, m> = Signal.of4 0.5<s> 0.0<m> 0.25<m> 1.0<m> 2.25<m>
    let vel : Signal<t, s, m/s> = velocity pos
    let acc : Signal<t, s, m/s^2> = accel pos
    let v0 = Signal.get vel 0
    let v1 = Signal.get vel 1
    let a0 = Signal.get acc 0
    let area = Signal.integrate vel
    // Forward differences: v = [0.5, 1.5, 2.5, 2.5], a0 = (1.5 - 0.5)/0.5 = 2.0
    if v0 > 0.49<m/s> && v0 < 0.51<m/s>
       && v1 > 1.49<m/s> && v1 < 1.51<m/s>
       && a0 > 1.99<m/s^2> && a0 < 2.01<m/s^2>
       && area > 3.49<m> && area < 3.51<m> then
        Console.writeln "RFC0014_SIG_CALC_OK"
        0
    else
        Console.writeln "RFC0014_SIG_CALC_BAD"
        1
'@ 'RFC0014_SIG_CALC_OK'

    RunNativeStdout 'R2G_14_03_SignalFftIfftDualityExec' @'
module R2G1403
dimension Time
dimension Voltage
measure s : Time
measure V : Voltage

axis t : Time
axis f : 1 / Time

[<EntryPoint>]
let main (_args: array<string>) : int =
    let wav : Signal<t, s, V> = Signal.of4 0.25<s> 1.0<V> 2.0<V> 3.0<V> 4.0<V>
    let spec : Signal<f, 1/s, V*s> = Signal.fft wav
    let back : Signal<t, s, V> = Signal.ifft spec
    let b0 = Signal.get back 0
    let b3 = Signal.get back 3
    if b0 > 0.99<V> && b0 < 1.01<V> && b3 > 3.99<V> && b3 < 4.01<V> then
        Console.writeln "RFC0014_FFT_OK"
        0
    else
        Console.writeln "RFC0014_FFT_BAD"
        1
'@ 'RFC0014_FFT_OK'

    # =========================================================================
    # PHASE 2: NAMED TENSOR AXES, ROLE TAGS, SINGLE-TAIL, LAYOUT & BAREWIRE
    # =========================================================================

    RunNativeStdout 'R2G_14_04_NamedTensorContractMeanExec' @'
module R2G1404
dimension Length
axis Batch
axis Height : Length
axis Width  : Length
axis Channel
axis Hidden

let projectAndPool
    (img: Tensor<float<1>, [Batch; Height; Width; Channel]>)
    (w:   Tensor<float<1>, [Channel; Hidden]>)
  : Tensor<float<1>, [Batch; Hidden]> =
    Tensor.contract<Channel> img w
    |> Tensor.mean<Height>
    |> Tensor.mean<Width>

[<EntryPoint>]
let main (_args: array<string>) : int =
    // Batch=1, Height=2, Width=2, Channel=2 (all channel values = [1.0, 2.0])
    let img : Tensor<float<1>, [Batch; Height; Width; Channel]> =
        Tensor.fill 1 2 2 2 1.5
    // Channel=2, Hidden=2 (all weights = 2.0) -> dot over Channel=2 gives 2 * 1.5 * 2.0 = 6.0; mean over H,W = 6.0
    let w : Tensor<float<1>, [Channel; Hidden]> =
        Tensor.fill 2 2 2.0
    let out : Tensor<float<1>, [Batch; Hidden]> = projectAndPool img w
    let v00 = Tensor.get2 out 0 0
    let v01 = Tensor.get2 out 0 1
    if v00 > 5.99 && v00 < 6.01 && v01 > 5.99 && v01 < 6.01 then
        Console.writeln "RFC0014_CONTRACT_OK"
        0
    else
        Console.writeln "RFC0014_CONTRACT_BAD"
        1
'@ 'RFC0014_CONTRACT_OK'

    RunNativeStdout 'R2G_14_05_RoleTaggedRepeatedAxisAttentionExec' @'
module R2G1405
axis Batch
axis SeqLen
axis Hidden

let attend
    (scores: Tensor<float<1>, [Batch; Query: SeqLen; Key: SeqLen]>)
    (values: Tensor<float<1>, [Batch; Key: SeqLen; Hidden]>)
  : Tensor<float<1>, [Batch; Query: SeqLen; Hidden]> =
    Tensor.contract<Key> scores values

[<EntryPoint>]
let main (_args: array<string>) : int =
    // Batch=1, Query=2, Key=2 (scores=0.5); Batch=1, Key=2, Hidden=2 (values=4.0)
    // Contract over Key=2 -> 2 * (0.5 * 4.0) = 4.0
    let scores : Tensor<float<1>, [Batch; Query: SeqLen; Key: SeqLen]> = Tensor.fill 1 2 2 0.5
    let values : Tensor<float<1>, [Batch; Key: SeqLen; Hidden]> = Tensor.fill 1 2 2 4.0
    let out : Tensor<float<1>, [Batch; Query: SeqLen; Hidden]> = attend scores values
    let v = Tensor.get3 out 0 1 0
    if v > 3.99 && v < 4.01 then
        Console.writeln "RFC0014_ATTEND_OK"
        0
    else
        Console.writeln "RFC0014_ATTEND_BAD"
        1
'@ 'RFC0014_ATTEND_OK'

    RunPositiveCheck 'R2G_14_06_SingleTailAxisPolymorphism' @'
module R2G1406
axis Batch
axis Height
axis Width
axis Hidden

let scaleBatch (k: float<1>) (x: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> =
    x * k

let useBoth
    (a: Tensor<float<1>, [Batch; Height; Width]>)
    (b: Tensor<float<1>, [Batch; Hidden]>)
  : Tensor<float<1>, [Batch; Hidden]> =
    let _a2 = scaleBatch 2.0 a
    scaleBatch 3.0 b
'@

    RunNativeStdout 'R2G_14_07_BroadcastAndLinearFlattenExec' @'
module R2G1407
axis Batch
axis Height
axis Width
axis Pixels
axis Hidden

[<EntryPoint>]
let main (_args: array<string>) : int =
    // Explicit broadcast: [Hidden] -> [Batch; Hidden] then element-wise add
    let a : Tensor<float<1>, [Batch; Hidden]> = Tensor.fill 2 3 10.0
    let bias : Tensor<float<1>, [Hidden]> = Tensor.fill 3 2.5
    let b : Tensor<float<1>, [Batch; Hidden]> = Tensor.broadcast<Batch> 2 bias
    let sum : Tensor<float<1>, [Batch; Hidden]> = a + b
    // Linear flatten: Height=2 (constant), Width=3 (constant) -> Pixels=6
    let img : Tensor<float<1>, [Height; Width]> = Tensor.fill 2 3 7.0
    let flat : Tensor<float<1>, [Pixels]> = Tensor.flatten<Height, Width, Pixels> img
    let s00 = Tensor.get2 sum 1 2
    let f5 = Tensor.get1 flat 5
    if s00 > 12.49 && s00 < 12.51 && f5 > 6.99 && f5 < 7.01 then
        Console.writeln "RFC0014_BCAST_FLAT_OK"
        0
    else
        Console.writeln "RFC0014_BCAST_FLAT_BAD"
        1
'@ 'RFC0014_BCAST_FLAT_OK'

    RunMlirZeroCopy 'R2G_14_08_ZeroCopyTransposeStrideViewMlir' @'
module R2G1408
axis Height
axis Width

let transposeView (x: Tensor<float<1>, [Height; Width]>) : Tensor<float<1>, [Width; Height]> =
    Tensor.transpose x
'@

    RunPositiveCheck 'R2G_14_09_TargetLayoutPinAndBareWireValid' @'
module R2G1409
axis Batch
axis Channel
axis Hidden

// Valid LLVM CPU hardware pin (Channel -> SimdLane) and matching BAREWire stride descriptor
let pinnedKernel (x: Tensor<float<1>, [Batch; Channel]>) : Tensor<float<1>, [Batch; Channel]> =
    let p = Tensor.pinAxis<Channel, SimdLane> x
    Tensor.bareWireCheck<Batch, Channel> p
'@

    # =========================================================================
    # NEGATIVE CASES (EXACT CCS8560-CCS8567 DIAGNOSTICS)
    # =========================================================================

    RunNegativeCode 'NEG_14_01_SignalDomainMismatch' 'CCS8560' @'
module Neg1401
dimension Time
dimension Voltage
measure s : Time
measure V : Voltage
axis t : Time
axis f : 1 / Time

let lowPassTime (x: Signal<t, s, V>) : Signal<t, s, V> = x

let bad (wav: Signal<t, s, V>) : Signal<t, s, V> =
    let spec = Signal.fft wav
    lowPassTime spec
'@

    RunNegativeCode 'NEG_14_02_DuplicateBareAxis' 'CCS8561' @'
module Neg1402
axis Batch
axis SeqLen
let bad (x: Tensor<float<1>, [Batch; SeqLen; SeqLen]>) : Tensor<float<1>, [Batch; SeqLen; SeqLen]> = x
'@

    RunNegativeCode 'NEG_14_03_ImplicitBroadcastDisallowed' 'CCS8562' @'
module Neg1403
axis Batch
axis Hidden
let bad (a: Tensor<float<1>, [Batch; Hidden]>) (b: Tensor<float<1>, [Hidden]>) =
    a + b
'@

    RunNegativeCode 'NEG_14_04_AxisExtentProofFailed' 'CCS8563' @'
module Neg1404
axis Batch
axis Channel
axis Hidden
let bad () : Tensor<float<1>, [Batch; Hidden]> =
    let a : Tensor<float<1>, [Batch; Channel]> = Tensor.fill 2 4 1.0
    let w : Tensor<float<1>, [Channel; Hidden]> = Tensor.fill 8 3 1.0
    Tensor.contract<Channel> a w
'@

    RunNegativeCode 'NEG_14_05_NonlinearAxisReshape' 'CCS8564' @'
module Neg1405
axis Height
axis Width
axis Pixels
let bad (h: int) (w: int) : Tensor<float<1>, [Pixels]> =
    let img : Tensor<float<1>, [Height; Width]> = Tensor.fill h w 1.0
    Tensor.flatten<Height, Width, Pixels> img
'@

    RunNegativeCode 'NEG_14_06_InvalidHardwareAxisPin' 'CCS8565' @'
module Neg1406
axis Batch
axis Channel
let bad (x: Tensor<float<1>, [Batch; Channel]>) : Tensor<float<1>, [Batch; Channel]> =
    let p1 = Tensor.pinAxis<Channel, SimdLane> x
    Tensor.pinAxis<Batch, SimdLane> p1
'@

    RunNegativeCode 'NEG_14_07_ImplicitLayoutCopyDisallowed' 'CCS8566' @'
module Neg1407
axis Height
axis Width
let bad (x: Tensor<float<1>, [Height; Width]>) : Tensor<float<1>, [Width; Height]> =
    let tr = Tensor.transpose x
    Tensor.requireContiguous<Height> tr
'@

    RunNegativeCode 'NEG_14_08_BareWireAxisStrideMismatch' 'CCS8567' @'
module Neg1408
axis Batch
axis Channel
let bad (x: Tensor<float<1>, [Batch; Channel]>) : Tensor<float<1>, [Batch; Channel]> =
    Tensor.bareWireCheck<Channel, Batch> x
'@

    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    Write-Host "`nSummary: $green/$total GREEN"
    if ($ExpectRed) {
        if ($green -eq $total) {
            Write-Error "Expected RED baseline, but all tests passed!"
            exit 1
        }
        Write-Host "RED baseline locked ($($total - $green)/$total RED as expected)."
        exit 0
    }
    if ($green -ne $total) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
