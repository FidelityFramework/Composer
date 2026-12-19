param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-rfc0011\Composer\.artifacts\clef.exe'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0011_rt_" + [guid]::NewGuid().ToString('N')))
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

function ExpectClean([string]$name, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    Record $name ($res.ok -and $errs.Count -eq 0) (Codes $res)
}

function ExpectCode([string]$name, [string]$expectedCode, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $hasExpected = @($errs | Where-Object { $_.code -ceq $expectedCode }).Count -gt 0
    $hasWrong = @($errs | Where-Object { $_.code -cne $expectedCode }).Count -gt 0
    Record $name ((!$res.ok) -and $hasExpected -and (!$hasWrong)) "expected $expectedCode, got $(Codes $res)"
}

function ExpectNativeStdout([string]$name, [string]$src, [string]$expectedStdout) {
    $file = Join-Path $work "$name.clef"
    $exe  = Join-Path $work "$name.exe"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --no-cache -o $exe 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe)) {
        Record $name $false "compile failed (rc=$LASTEXITCODE): $(($cOut | Select-Object -First 3) -join ' | ')"
        return
    }
    $runOut = (& $exe 2>&1) -join "`n"
    $runRc = $LASTEXITCODE
    $ok = ($runRc -eq 0) -and ($runOut.Trim() -eq $expectedStdout.Trim())
    Record $name $ok "rc=$runRc stdout='$($runOut.Trim())'"
}

function ExpectMlirNoMulDiv([string]$name, [string]$src) {
    $file = Join-Path $work "$name.clef"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --emit-ir --no-cache -o $mlir 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $mlir)) {
        Record $name $false "emit-ir failed (rc=$LASTEXITCODE)"
        return
    }
    $ir = [IO.File]::ReadAllText($mlir)
    $hasMulDiv = ($ir -match 'arith\.mulf|arith\.divf')
    Record $name (-not $hasMulDiv) $(if ($hasMulDiv) { 'found unexpected arith.mulf/divf' } else { 'elided cleanly (0 mulf/divf)' })
}

try {
    # RT_01: Parenthesized divisor `m / (s * s)` must equal `m / s^2`, NOT `m`!
    ExpectClean 'RT_01_ParenDivisorEqualsSquare' @'
module RT01
dimension Length
dimension Time
measure m : Length
measure s : Time
let a1 : float<m / (s * s)> = 9.81<m/s^2>
let a2 : float<m / s^2> = a1
'@

    # RT_02: Parenthesized divisor must NOT collapse to `m` (must reject with CCS8040)
    ExpectCode 'RT_02_ParenDivisorDoesNotCancel' 'CCS8040' @'
module RT02
dimension Length
dimension Time
measure m : Length
measure s : Time
let bad : float<m> = 9.81<m / (s * s)>
'@

    # RT_03: Negative scale factor `-10 * m` MUST reject with CCS8055 (never silently drop `-`)
    ExpectCode 'RT_03_NegativeScaleRejected' 'CCS8055' @'
module RT03
dimension Length
measure m   : Length
measure bad : Length = -10 * m
'@

    # RT_04: Zero scale factor `0 * m` MUST reject with CCS8055
    ExpectCode 'RT_04_ZeroScaleRejected' 'CCS8055' @'
module RT04
dimension Length
measure m   : Length
measure bad : Length = 0 * m
'@

    # RT_05: Division by zero in scale `1 / 0 * m` MUST reject with CCS8055
    ExpectCode 'RT_05_DivZeroScaleRejected' 'CCS8055' @'
module RT05
dimension Length
measure m   : Length
measure bad : Length = 1 / 0 * m
'@

    # RT_06: >16 measure generators (SI-scale, 20 distinct generators) must NOT silently collapse gen #20 to dimensionless!
    ExpectCode 'RT_06_Over16GeneratorsNoCollapse' 'CCS8040' @'
module RT06
dimension D
measure u01 : D
measure u02 : D
measure u03 : D
measure u04 : D
measure u05 : D
measure u06 : D
measure u07 : D
measure u08 : D
measure u09 : D
measure u10 : D
measure u11 : D
measure u12 : D
measure u13 : D
measure u14 : D
measure u15 : D
measure u16 : D
measure u17 : D
measure u18 : D
measure u19 : D
measure u20 : D
let bad : float = 1.0<u20>
'@

    # RT_07: Standalone shorthand measure with scale (`measure a` then `measure b = 10 * a`, no `: D`)
    ExpectNativeStdout 'RT_07_StandaloneScaledMeasureConvert' @'
module RT07
measure a
measure b = 10 * a

[<EntryPoint>]
let main (_args: array<string>) : int =
    let x : float<a> = Measure.convert<a> 3.5<b>
    if x > 34.99<a> && x < 35.01<a> then
        Console.writeln "RT07_OK"
        0
    else
        Console.writeln "RT07_BAD"
        1
'@ 'RT07_OK'

    # RT_08: Chained 3-hop scale conversion (`KiB -> byte -> bit`) on int + rejection of inverse non-int
    ExpectNativeStdout 'RT_08_ChainedIntScaleConvert' @'
module RT08
dimension Information
measure bit  : Information
measure byte : Information = 8 * bit
measure KiB  : Information = 2^10 * byte

[<EntryPoint>]
let main (_args: array<string>) : int =
    let bits : int<bit> = Measure.convert<bit> 1<KiB>
    if bits = 8192<bit> then
        Console.writeln "RT08_OK"
        0
    else
        Console.writeln "RT08_BAD"
        1
'@ 'RT08_OK'

    ExpectCode 'RT_08b_ChainedIntNonIntegerRejected' 'CCS8054' @'
module RT08b
dimension Information
measure bit  : Information
measure byte : Information = 8 * bit
measure KiB  : Information = 2^10 * byte
let bad (x: int<bit>) : int<KiB> = Measure.convert<KiB> x
'@

    # RT_09: 3-hop float round-trip fusion `km -> m -> mm -> km` must emit ZERO mulf/divf
    ExpectMlirNoMulDiv 'RT_09_ThreeHopRoundTripFusion' @'
module RT09
dimension Length
measure m  : Length
measure km : Length = 1000 * m
measure mm : Length = 10^-3 * m
let roundTrip3 (d: float<km>) : float<km> =
    Measure.convert<km> (Measure.convert<mm> (Measure.convert<m> d))
'@

    # RT_10: Coherent 3-node cycle (product = 10 * (1/10) * 1 = 1) must be ACCEPTED; inconsistent 3-node cycle -> CLEF3059
    ExpectClean 'RT_10a_CoherentCycleAccepted' @'
module RT10a
dimension Length
measure a : Length
measure b : Length = 10 * a
measure c : Length = 100 * a
measure b2 : Length = c / 10
let x : float<a> = Measure.convert<a> 1.0<b2>
'@

    ExpectCode 'RT_10b_InconsistentThreeCycleRejected' 'CLEF3059' @'
module RT10b
dimension Length
measure a : Length = 2 * b
measure b : Length = 3 * c
measure c : Length = a
'@

    # @spec-test: rule.measure-definition.not-cyclic@0127, rule.measure.name-defined@0127, rule.measure-definition.circle-writes-dimension@0194
    # @spec-test: rule.measure-definition.circle-agrees@0131, rule.measure-definition.circle-inherits-dimension@0194
    ExpectCode 'RT_10_badProduct' 'CLEF3059' @'
module MeasureTest
measure aa = 10 * bb
measure bb = 10 * aa
'@

    ExpectCode 'RT_10_direct' 'CLEF3052' @'
module MeasureTest
measure cc = cc^2
'@

    ExpectCode 'RT_10_indirect' 'CLEF3052' @'
module MeasureTest
measure aa = bb
measure bb = aa
'@

    ExpectClean 'RT_10_aliasOK' @'
module MeasureTest
measure aa = bb
measure bb = cc
measure cc
let x : float<aa> = 4.0<cc>
'@

    ExpectCode 'RT_10_noGround' 'CLEF3061' @'
module MeasureTest
measure aa = 10 * bb
measure bb = aa / 10
'@

    ExpectClean 'RT_10_first' @'
module MeasureTest
dimension Length
measure aa : Length = 10 * bb
measure bb = aa / 10
let x : float<bb> = Measure.convert<bb> 1.0<aa>
'@

    ExpectClean 'RT_10_last' @'
module MeasureTest
dimension Length
measure aa = 10 * bb
measure bb : Length = aa / 10
let x : float<bb> = Measure.convert<bb> 1.0<aa>
'@

    ExpectClean 'RT_10_forward' @'
module MeasureTest
measure aa = 10 * bb
measure bb = 10 * cc
measure cc
let x : float<cc> = Measure.convert<cc> 1.0<aa>
'@

    ExpectCode 'RT_10_unknown' 'CLEF3053' @'
module MeasureTest
measure aa = bb
'@

    ExpectCode 'RT_10_badDim' 'CLEF3054' @'
module MeasureTest
dimension Length
dimension Time
measure aa : Length = 10 * bb
measure bb : Time = aa / 10
'@

    ExpectClean 'RT_10_longer' @'
module MeasureTest
dimension Length
measure aa = 10 * bb
measure bb = 2 * cc
measure cc : Length = aa / 20
let x : float<cc> = Measure.convert<cc> 1.0<aa>
'@

    ExpectCode 'RT_10_selfScale' 'CLEF3059' @'
module MeasureTest
measure aa = 2 * aa
'@

    # RT_11: Reciprocal shorthand `/ s` and derived `Hz` conversion
    ExpectNativeStdout 'RT_11_ReciprocalShorthand' @'
module RT11
dimension Time
dimension Freq = 1 / Time
measure s  : Time
measure ms : Time = 10^-3 * s
measure Hz : Freq = / s

[<EntryPoint>]
let main (_args: array<string>) : int =
    let f_hz  : float<Hz>   = 1.0 / 0.02<s>
    let f_kms : float<1/ms> = Measure.convert<1/ms> f_hz
    if f_kms > 0.0499<1/ms> && f_kms < 0.0501<1/ms> then
        Console.writeln "RT11_OK"
        0
    else
        Console.writeln "RT11_BAD"
        1
'@ 'RT11_OK'

    # RT_12: Dimension bound violation on compound parameter `float<'L^2>`
    ExpectCode 'RT_12_CompoundParamDimBoundViolation' 'CCS8040' @'
module RT12
dimension Length
dimension Time
measure s : Time
let areaCheck<measure 'L : Length> (a: float<'L^2>) : float<'L^2> = a
let bad = areaCheck 4.0<s^2>
'@

    # RT_13: Measure used where dimension expected (`measure bad : m`) -> CCS8045
    ExpectCode 'RT_13_MeasureAsDimensionSortMismatch' 'CCS8045' @'
module RT13
dimension Length
measure m : Length
measure bad : m
'@

    # RT_14: Native execution of generic `Measure.convert` helper (`convertAndAdd`)
    ExpectNativeStdout 'RT_14_GenericMeasureConvertNativeExec' @'
module RT14
dimension Length
measure m  : Length
measure km : Length = 1000 * m

let convertAndAdd<dimension 'D, measure 'U : 'D, measure 'V : 'D>
    (a: float<'U>) (b: float<'V>) : float<'V> =
    Measure.convert<'V> a + b

[<EntryPoint>]
let main (_args: array<string>) : int =
    let d : float<m> = convertAndAdd 1.5<km> 250.0<m>
    if d > 1749.9<m> && d < 1750.1<m> then
        Console.writeln "RT14_OK"
        0
    else
        Console.writeln "RT14_BAD"
        1
'@ 'RT14_OK'

    $passed = @($results.Values | Where-Object { $_ }).Count
    $total  = $results.Count
    Write-Host "`nRed-Team Summary: $passed/$total PASSED ($($total - $passed) issues lifted)"
    if ($passed -ne $total) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
