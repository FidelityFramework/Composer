param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-rfc0011\Composer\.artifacts\clef.exe'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0014_rt_" + [guid]::NewGuid().ToString('N')))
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
    $tag = if ($pass) { 'PASS' } else { 'LIFTED' }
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
        Record $name $false "compile failed (rc=$LASTEXITCODE): $(($cOut | Select-Object -First 4) -join ' | ')"
        return
    }
    $runOut = (& $exe 2>&1) -join "`n"
    $runRc = $LASTEXITCODE
    $ok = ($runRc -eq 0) -and ($runOut.Trim() -eq $expectedStdout.Trim())
    Record $name $ok "rc=$runRc stdout='$($runOut.Trim())'"
}

function RejectEmission([string]$name, [string]$src, [string[]]$required) {
    $file = Join-Path $work "$name.clef"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $output = (& $ClefExe compile $file --emit-ir --no-cache -o $mlir 2>&1) -join "`n"
    $rc = $LASTEXITCODE
    $missing = @($required | Where-Object { !$output.Contains($_) })
    Record $name ($rc -ne 0 -and !(Test-Path -LiteralPath $mlir) -and !$missing.Count) "exit=$rc missing=$missing"
}

function RunMlirClean([string]$name, [string]$src) {
    $file = Join-Path $work "$name.clef"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --emit-ir --no-cache -o $mlir 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $mlir)) {
        Record $name $false "emit-ir failed (rc=$LASTEXITCODE)"
        return
    }
    $ir = [IO.File]::ReadAllText($mlir)
    $bad = ($ir -match 'unrealized_conversion_cast|__do_-1')
    Record $name (-not $bad) $(if ($bad) { 'found unrealized_conversion_cast or __do_-1' } else { 'clean MLIR' })
}

try {
    # RT14_01: Non-trivial signed/asymmetric 4-point FFT -> IFFT round-trip recovers all 4 samples
    RunNativeStdout 'RT14_01_FftIfftAll4SamplesExec' @'
module Rt1401
dimension Time
dimension Voltage
measure s : Time
measure V : Voltage
axis t : Time
axis f : 1 / Time

[<EntryPoint>]
let main (_args: array<string>) : int =
    let wav : Signal<t, s, V> = Signal.of4 0.5<s> 1.0<V> (-2.0<V>) 3.5<V> (-0.5<V>)
    let back : Signal<t, s, V> = Signal.ifft (Signal.fft wav)
    let b0 = Signal.get back 0
    let b1 = Signal.get back 1
    let b2 = Signal.get back 2
    let b3 = Signal.get back 3
    if b0 > 0.99<V> && b0 < 1.01<V>
       && b1 > (-2.01<V>) && b1 < (-1.99<V>)
       && b2 > 3.49<V> && b2 < 3.51<V>
       && b3 > (-0.51<V>) && b3 < (-0.49<V>) then
        Console.writeln "RT14_FFT4_OK"
        0
    else
        Console.writeln "RT14_FFT4_BAD"
        1
'@ 'RT14_FFT4_OK'

    # RT14_02: Signal.diff measure mismatch caught (m/s cannot pass as m -> CCS8040)
    RunNegativeCode 'RT14_02_SignalDiffMeasureMismatch' 'CCS8040' @'
module Rt1402
dimension Length
dimension Time
measure s : Time
measure m : Length
axis t : Time

let expectPos (p: Signal<t, s, m>) : Signal<t, s, m> = p
let bad (p: Signal<t, s, m>) : Signal<t, s, m> =
    expectPos (Signal.diff p)
'@

    # RT14_03: Two distinct axes projected from different bases (same Length dim) remain nominally distinct -> CCS8560
    RunNegativeCode 'RT14_03_BasisProjectedAxesDistinct' 'CCS8560' @'
module Rt1403
dimension Length
dimension Voltage
measure m : Length
measure V : Voltage
basis North, East : Length (+)
axis gx = basis North
axis gy = basis East

let expectNorth (s: Signal<gx, m, V>) : Signal<gx, m, V> = s
let bad (s: Signal<gy, m, V>) : Signal<gx, m, V> = expectNorth s
'@

    # RT14_04: Reducing an absent axis -> CCS8560
    RunNegativeCode 'RT14_04_MeanAbsentAxis' 'CCS8560' @'
module Rt1404
axis Batch
axis Height
axis Hidden
let bad (x: Tensor<float<1>, [Batch; Height]>) = Tensor.mean<Hidden> x
'@

    # RT14_05: Contracting an axis absent from LHS -> CCS8560
    RunNegativeCode 'RT14_05_ContractAbsentAxis' 'CCS8560' @'
module Rt1405
axis Batch
axis Channel
axis Hidden
let bad (a: Tensor<float<1>, [Batch; Channel]>) (b: Tensor<float<1>, [Hidden; Channel]>) =
    Tensor.contract<Hidden> a b
'@

    # RT14_06: Duplicate role tag on repeated axis -> CCS8561
    RunNegativeCode 'RT14_06_DuplicateRoleTag' 'CCS8561' @'
module Rt1406
axis Batch
axis SeqLen
let bad (x: Tensor<float<1>, [Batch; Query: SeqLen; Query: SeqLen]>) = x
'@

    # RT14_07: Role tag Query vs Key mismatch in contract -> CCS8560
    RunNegativeCode 'RT14_07_RoleMismatchInContract' 'CCS8560' @'
module Rt1407
axis Batch
axis SeqLen
axis Hidden
let bad
    (scores: Tensor<float<1>, [Batch; Query: SeqLen; Key: SeqLen]>)
    (values: Tensor<float<1>, [Batch; Key: SeqLen; Hidden]>) =
    Tensor.contract<Query> scores values
'@

    # RT14_08: Tensor.materialize after Tensor.transpose restores contiguity on Height!
    RunPositiveCheck 'RT14_08_MaterializeRestoresContiguity' @'
module Rt1408
axis Height
axis Width
let ok (x: Tensor<float<1>, [Height; Width]>) : Tensor<float<1>, [Width; Height]> =
    let tr = Tensor.transpose x
    let mat = Tensor.materialize tr
    Tensor.requireContiguous<Height> mat
'@

    # RT14_09: Unsupported platform hardware-axis pin (WarpLane on default LLVM CPU) -> CCS8565
    RunNegativeCode 'RT14_09_WarpLaneOnCpuRejected' 'CCS8565' @'
module Rt1409
axis Batch
axis Channel
let bad (x: Tensor<float<1>, [Batch; Channel]>) =
    Tensor.pinAxis<Channel, WarpLane> x
'@

    # RT14_10: Pinning an axis absent from tensor -> CCS8560
    RunNegativeCode 'RT14_10_PinAbsentAxisRejected' 'CCS8560' @'
module Rt1410
axis Batch
axis Channel
axis Hidden
let bad (x: Tensor<float<1>, [Batch; Channel]>) =
    Tensor.pinAxis<Hidden, SimdLane> x
'@

    # RT14_11: BAREWire descriptor rank mismatch -> CCS8567
    RunNegativeCode 'RT14_11_BareWireRankMismatch' 'CCS8567' @'
module Rt1411
axis Batch
axis Channel
let bad (x: Tensor<float<1>, [Batch; Channel]>) =
    Tensor.bareWireCheck<Batch> x
'@

    # RT14_12: Linear flatten with 1 symbolic extent + 1 constant extent stays in QF_LIA -> PASS
    RunPositiveCheck 'RT14_12_LinearFlattenOneConstOneSymAllowed' @'
module Rt1412
axis Height
axis Width
axis Pixels
let ok (h: int) : Tensor<float<1>, [Pixels]> =
    let img : Tensor<float<1>, [Height; Width]> = Tensor.fill h 4 1.0
    Tensor.flatten<Height, Width, Pixels> img
'@

    # RT14_13: Broadcast wrong axis still fails element-wise add -> CCS8562
    RunNegativeCode 'RT14_13_BroadcastWrongAxisRejected' 'CCS8562' @'
module Rt1413
axis Batch
axis Channel
axis Hidden
let bad (a: Tensor<float<1>, [Batch; Hidden]>) (bias: Tensor<float<1>, [Hidden]>) =
    let b = Tensor.broadcast<Channel> 2 bias
    a + b
'@

    # RT14_14: Shared Batch axis extent mismatch in contract (Batch=2 vs Batch=5) -> CCS8563
    RunNegativeCode 'RT14_14_ContractBatchExtentMismatch' 'CCS8563' @'
module Rt1414
axis Batch
axis SeqLen
axis Hidden
let bad () : Tensor<float<1>, [Batch; Query: SeqLen; Hidden]> =
    let s : Tensor<float<1>, [Batch; Query: SeqLen; Key: SeqLen]> = Tensor.fill 2 2 3 1.0
    let v : Tensor<float<1>, [Batch; Key: SeqLen; Hidden]> = Tensor.fill 5 3 2 1.0
    Tensor.contract<Key> s v
'@

    # RT14_15: Single-tail prefix mismatch rejected -> CCS8560
    RunNegativeCode 'RT14_15_SingleTailPrefixMismatch' 'CCS8560' @'
module Rt1415
axis Batch
axis Height
axis Width

let scaleBatch (k: float<1>) (x: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> =
    x * k

let bad (img: Tensor<float<1>, [Height; Width]>) =
    scaleBatch 2.0 img
'@

    # RT14_16: Single-tail native execution at two different ranks (rank 3 and rank 2)
    RunNativeStdout 'RT14_16_SingleTailNativeExec' @'
module Rt1416
axis Batch
axis Height
axis Width
axis Hidden

let scaleBatch (k: float<1>) (x: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> =
    x * k

[<EntryPoint>]
let main (_args: array<string>) : int =
    let a : Tensor<float<1>, [Batch; Height; Width]> = Tensor.fill 1 2 2 3.0
    let b : Tensor<float<1>, [Batch; Hidden]> = Tensor.fill 1 3 5.0
    let a2 = scaleBatch 2.0 a
    let b2 = scaleBatch 4.0 b
    let va = Tensor.get3 a2 0 1 1
    let vb = Tensor.get2 b2 0 2
    if va > 5.99 && va < 6.01 && vb > 19.99 && vb < 20.01 then
        Console.writeln "RT14_TAIL_OK"
        0
    else
        Console.writeln "RT14_TAIL_BAD"
        1
'@ 'RT14_TAIL_OK'

    # RT14_17: Clean MLIR (no unrealized_conversion_cast or __do_-1) across Signal + Tensor
    $operators = @'
module Rt1417
dimension Length
dimension Time
measure s : Time
measure m : Length
axis t : Time
axis Batch
axis Channel
axis Hidden

let vel (pos: Signal<t, s, m>) : Signal<t, s, m/s> = Signal.diff pos

let proj (x: Tensor<float<1>, [Batch; Channel]>) (w: Tensor<float<1>, [Channel; Hidden]>) : Tensor<float<1>, [Batch; Hidden]> =
    Tensor.contract<Channel> x w
'@
    RejectEmission 'RT14_17a_UnprovedInputs' $operators @('CCS8483', 'ArrayLengthUnsettled', 'DivisorNonZeroUnsettled')
    $caller = @'

[<EntryPoint>]
let main (_args: array<string>) : int =
    let pos : Signal<t, s, m> = Signal.of4 0.5<s> 0.0<m> 1.0<m> 2.0<m> 3.0<m>
    let x : Tensor<float<1>, [Batch; Channel]> = Tensor.fill 1 2 1.0
    let w : Tensor<float<1>, [Channel; Hidden]> = Tensor.fill 2 3 2.0
    let v = vel pos
    let y = proj x w
    if Signal.get v 0 = 2.0<m/s> && Tensor.get2 y 0 2 = 4.0 then 0 else 1
'@
    RunMlirClean 'RT14_17_CleanMlirSignalAndTensor' ($operators + "`n" + $caller)
    RejectEmission 'RT14_17b_ZeroStep' ($operators + "`n" + $caller.Replace('0.5<s>', '0.0<s>')) @('CCS8483', 'DivisorNonZeroUnsettled')

    # RT14_18: Zero extent in Tensor.fill rejected -> CCS8563
    RunNegativeCode 'RT14_18_ZeroExtentRejected' 'CCS8563' @'
module Rt1418
axis Batch
axis Channel
axis Hidden
let bad () =
    let a : Tensor<float<1>, [Batch; Channel]> = Tensor.fill 2 0 1.0
    let w : Tensor<float<1>, [Channel; Hidden]> = Tensor.fill 0 3 1.0
    Tensor.contract<Channel> a w
'@

    # RT14_19: Order-independent element-wise add [Height; Width] + [Width; Height] native exec
    RunNativeStdout 'RT14_19_OrderIndependentAddExec' @'
module Rt1419
axis Height
axis Width

[<EntryPoint>]
let main (_args: array<string>) : int =
    let a : Tensor<float<1>, [Height; Width]> = Tensor.fill 2 3 10.0
    let b : Tensor<float<1>, [Width; Height]> = Tensor.fill 3 2 5.0
    let c : Tensor<float<1>, [Height; Width]> = a + b
    let v = Tensor.get2 c 1 2
    if v > 14.99 && v < 15.01 then
        Console.writeln "RT14_ORDERIND_OK"
        0
    else
        Console.writeln "RT14_ORDERIND_BAD"
        1
'@ 'RT14_ORDERIND_OK'

    # RT14_20: Transpose + Materialize native exec verifies strided and materialized reads agree
    RunNativeStdout 'RT14_20_TransposeMaterializeExec' @'
module Rt1420
axis Height
axis Width

[<EntryPoint>]
let main (_args: array<string>) : int =
    let a : Tensor<float<1>, [Height; Width]> = Tensor.fill 2 3 7.0
    let tr : Tensor<float<1>, [Width; Height]> = Tensor.transpose a
    let mat : Tensor<float<1>, [Width; Height]> = Tensor.materialize tr
    let v1 = Tensor.get2 tr 2 1
    let v2 = Tensor.get2 mat 2 1
    if v1 > 6.99 && v1 < 7.01 && v2 > 6.99 && v2 < 7.01 then
        Console.writeln "RT14_TRMAT_OK"
        0
    else
        Console.writeln "RT14_TRMAT_BAD"
        1
'@ 'RT14_TRMAT_OK'

    # RT14_21: Conflicting two-argument single-tail binding -> CCS8560
    RunNegativeCode 'RT14_21_ConflictingTailBinding' 'CCS8560' @'
module Rt1421
axis Batch
axis Height
axis Width
axis Hidden
let addBatch (a: Tensor<float<1>, [Batch; ..'Rest]>) (b: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> = a + b
let bad (x: Tensor<float<1>, [Batch; Height; Width]>) (y: Tensor<float<1>, [Batch; Hidden]>) = addBatch x y
'@

    # RT14_22: Chained/nested tail-polymorphic calls native execution
    RunNativeStdout 'RT14_22_ChainedTailCallsExec' @'
module Rt1422
axis Batch
axis Height
axis Width
let scaleBatch (k: float<1>) (x: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> = x * k
[<EntryPoint>]
let main (_args: array<string>) : int =
    let a : Tensor<float<1>, [Batch; Height; Width]> = Tensor.fill 2 2 2 2.5
    let r = scaleBatch 2.0 (scaleBatch 3.0 a)
    let v = Tensor.get3 r 1 1 1
    if v > 14.99 && v < 15.01 then Console.writeln "RT14_R2_CHAIN_OK"; 0 else Console.writeln "BAD"; 1
'@ 'RT14_R2_CHAIN_OK'

    # RT14_23: Two-argument tail-polymorphic addBatch native execution at two ranks
    RunNativeStdout 'RT14_23_TwoArgTailAddExec' @'
module Rt1423
axis Batch
axis Height
axis Width
axis Hidden
let addBatch (a: Tensor<float<1>, [Batch; ..'Rest]>) (b: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> = a + b
[<EntryPoint>]
let main (_args: array<string>) : int =
    let a1 : Tensor<float<1>, [Batch; Height; Width]> = Tensor.fill 1 2 2 10.0
    let a2 : Tensor<float<1>, [Batch; Height; Width]> = Tensor.fill 1 2 2 5.0
    let b1 : Tensor<float<1>, [Batch; Hidden]> = Tensor.fill 1 3 4.0
    let b2 : Tensor<float<1>, [Batch; Hidden]> = Tensor.fill 1 3 7.0
    let ra = addBatch a1 a2
    let rb = addBatch b1 b2
    let va = Tensor.get3 ra 0 1 0
    let vb = Tensor.get2 rb 0 2
    if va > 14.99 && va < 15.01 && vb > 10.99 && vb < 11.01 then Console.writeln "RT14_R2_ADD_OK"; 0 else Console.writeln "BAD"; 1
'@ 'RT14_R2_ADD_OK'

    # RT14_24: Signal FFT/IFFT with scaled ms measure round-trip
    RunNativeStdout 'RT14_24_SignalMsFftRoundTripExec' @'
module Rt1424
dimension Time
dimension Voltage
measure s : Time
measure ms = 1/1000 * s
measure V : Voltage
axis t : Time
axis f : 1 / Time
[<EntryPoint>]
let main (_args: array<string>) : int =
    let wav : Signal<t, ms, V> = Signal.of4 2.0<ms> 3.0<V> (-1.0<V>) 0.5<V> 2.5<V>
    let back : Signal<t, ms, V> = Signal.ifft (Signal.fft wav)
    let b1 = Signal.get back 1
    let b2 = Signal.get back 2
    if b1 > (-1.01<V>) && b1 < (-0.99<V>) && b2 > 0.49<V> && b2 < 0.51<V> then Console.writeln "RT14_R2_MS_OK"; 0 else Console.writeln "BAD"; 1
'@ 'RT14_R2_MS_OK'

    # @spec-test: rule.index.required@0062
    $nested = @'
module Nested
[<EntryPoint>]
let main (_args: array<string>) : int =
    let a = Array.create 6 0
    let mutable i = 0
    let mutable j = 0
    while i < 2 do
        j <- 0
        while j < 3 do
            a.[i * 3 + j] <- 1
            j <- j + 1
        i <- i + 1
    Console.write (Format.int a.[5])
    0
'@
    RunNativeStdout 'RT14_25_NestedStride' $nested '1'
    $bounds = @('CCS8483', 'ArrayBoundsUnsettled')
    RejectEmission 'RT14_26_BadStride' ($nested.Replace('i * 3', 'i * 4')) $bounds
    RejectEmission 'RT14_27_NegativeReset' ($nested.Replace('j <- 0', 'j <- -1')) $bounds
    $overlap = $nested.Replace('a.[i *', "while j < 4 do`n                j <- j + 1`n            a.[i *")
    RejectEmission 'RT14_28_OverlappingUpdates' $overlap $bounds
    $reset = $nested.Replace('let mutable j = 0', 'let mutable j = 6').Replace('j <- 0', "a.[j] <- 1`n        j <- 0")
    RejectEmission 'RT14_29_UseBeforeReset' $reset $bounds

    $pass = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    Write-Host "`nRed-Team Summary: $pass/$total PASS ($($total - $pass) lifted)"
    if ($pass -ne $total) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
