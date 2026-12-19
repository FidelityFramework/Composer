param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0011_" + [guid]::NewGuid().ToString('N')))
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

function RunMlirNoMulDiv([string]$name, [string]$src) {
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
    # --- POSITIVE CASES ---

    RunPositiveCheck 'R2G_01_DimensionAndMeasureDecls' @'
module R2G01

dimension Length
dimension Time
dimension Mass
dimension Angle
dimension Speed  = Length / Time
dimension Force  = Mass * Length / Time^2
dimension Energy = Force * Length

measure m   : Length
measure km  : Length = 1000 * m
measure mm  : Length = 10^-3 * m
measure nm  : Length = 10^-9 * m
measure ft  : Length = 3048 / 10000 * m
measure s   : Time
measure ms  : Time   = 10^-3 * s
measure hr  : Time   = 3600 * s
measure kg  : Mass
measure N   : Force  = kg * m / s^2
measure J   : Energy = N * m

dimension Information
measure bit  : Information
measure byte : Information = 8 * bit
measure KiB  : Information = 2^10 * byte

measure pixel

let d : float<m> = 12.5<m>
let v : float<km/hr> = 72.0<km/hr>
let f : float<N> = 10.0<kg> * 9.81<m/s^2>
let e : float<J> = f * d
let p : int<pixel> = 640<pixel>
'@

    RunPositiveCheck 'R2G_02_ContextualIdentPreserved' @'
module R2G02

dimension Length
measure m : Length

type Reading : struct = {
    measure : int
    dimension : int
}

let f (x: int) : int =
    let measure = x + 1
    let dimension = measure * 2
    let r : Reading = { measure = measure; dimension = dimension }
    r.measure + r.dimension
'@

    RunPositiveCheck 'R2G_03_SortQualifiedGenerics' @'
module R2G03

dimension Length
dimension Time
dimension Speed = Length / Time

measure m  : Length
measure km : Length = 1000 * m
measure s  : Time
measure hr : Time   = 3600 * s

let sqr<measure 'U> (x: float<'U>) : float<'U^2> = x * x

let travelTime<measure 'L : Length, measure 'T : Time>
    (dist: float<'L>) (speed: float<'L / 'T>) : float<'T> =
    dist / speed

let convertAndAdd<dimension 'D, measure 'U : 'D, measure 'V : 'D>
    (a: float<'U>) (b: float<'V>) : float<'V> =
    Measure.convert<'V> a + b

type Vector3<measure 'U> : struct = {
    X: float<'U>
    Y: float<'U>
    Z: float<'U>
}

type SpeedScalar<measure 'V : Speed> : struct = {
    Value: float<'V>
} invariant (Value >= 0.0)

let t1 : float<s>  = travelTime 100.0<m> 10.0<m/s>
let t2 : float<hr> = travelTime 120.0<km> 60.0<km/hr>
let d1 : float<m>  = convertAndAdd 1.5<km> 250.0<m>
let a1 : float<m^2> = sqr 3.0<m>
'@

    RunPositiveCheck 'R2G_04_InlineSignatureDimensionMeasure' @'
module R2G04

signature
    dimension Length
    measure m  : Length
    measure km : Length = 1000 * m
    val toMeters : float<km> -> float<m>
end
module Distance : requireQualifiedAccess =
    dimension Length
    measure m  : Length
    measure km : Length = 1000 * m
    let toMeters (d: float<km>) : float<m> = Measure.convert<m> d

let res : float<Distance.m> = Distance.toMeters 2.0<Distance.km>
'@

    RunNativeStdout 'R2G_05_MeasureConvertNativeExec' @'
module R2G05

dimension Length
dimension Time
dimension Information

measure m    : Length
measure km   : Length = 1000 * m
measure mm   : Length = 10^-3 * m
measure s    : Time
measure ms   : Time   = 10^-3 * s
measure hr   : Time   = 3600 * s
measure bit  : Information
measure byte : Information = 8 * bit

[<EntryPoint>]
let main (_args: array<string>) : int =
    let d_m   : float<m>   = Measure.convert<m> 2.5<km>
    let v_ms  : float<m/s> = Measure.convert<m/s> 36.0<km/hr>
    let id_ms : float<m/s> = Measure.convert<m/s> 5.0<mm/ms>
    let ratio : float      = Measure.convert<1> (2.0<km> / 1.0<m>)
    let bits  : int<bit>   = Measure.convert<bit> 4<byte>
    if d_m > 2499.9<m> && d_m < 2500.1<m>
       && v_ms > 9.99<m/s> && v_ms < 10.01<m/s>
       && id_ms > 4.99<m/s> && id_ms < 5.01<m/s>
       && ratio > 1999.9 && ratio < 2000.1
       && bits = 32<bit> then
        Console.writeln "RFC0011_OK"
        0
    else
        Console.writeln "RFC0011_BAD"
        1
'@ 'RFC0011_OK'

    RunMlirNoMulDiv 'R2G_06_IdentityElisionAndFusionMlir' @'
module R2G06

dimension Length
dimension Time
measure m  : Length
measure km : Length = 1000 * m
measure mm : Length = 10^-3 * m
measure s  : Time
measure ms : Time   = 10^-3 * s

let elideIdentity (v: float<mm/ms>) : float<m/s> =
    Measure.convert<m/s> v

let fuseRoundTrip (d: float<km>) : float<km> =
    Measure.convert<km> (Measure.convert<m> d)
'@

    RunPositiveCheck 'R2G_07_StoppingMarginFlagship' @'
module R2G07

dimension Length
dimension Time
dimension Speed = Length / Time

measure m  : Length
measure km : Length = 1000 * m
measure nm : Length = 10^-9 * m
measure s  : Time
measure hr : Time   = 3600 * s

let travelTime<measure 'L : Length, measure 'T : Time>
    (dist: float<'L>) (speed: float<'L / 'T>) : float<'T> =
    dist / speed

let stoppingMargin (speed: float<km/hr>) (reaction: float<s>) (clearance: float<m>) : float<m> =
    let v_ms = Measure.convert<m/s> speed
    clearance - (v_ms * reaction)

let gap : float<nm> = 5.0<nm>
let margin : float<m> = stoppingMargin 72.0<km/hr> 1.5<s> 50.0<m>
'@

    # --- NEGATIVE CASES (EXACT SEMANTIC DIAGNOSTIC CODES) ---

    RunNegativeCode 'NEG_01_RemovedMeasureAttr' 'CCS0040' @'
module Neg01
[<Measure>] type m
'@

    RunNegativeCode 'NEG_02_RemovedMeasureTyparAttr' 'CCS0040' @'
module Neg02
let sqr<[<Measure>] 'U> (x: float<'U>) : float<'U^2> = x * x
'@

    RunNegativeCode 'NEG_03_KerDimNoCollapse' 'CCS8040' @'
module Neg03
dimension Length
measure m  : Length
measure km : Length = 1000 * m
let bad : float = 1.0<km> / 1.0<m>
'@

    RunNegativeCode 'NEG_04_UnitMismatch' 'CCS8040' @'
module Neg04
dimension Length
dimension Time
measure m : Length
measure s : Time
let bad = 1.0<m> + 1.0<s>
'@

    RunNegativeCode 'NEG_05_DifferentScaleNoImplicitConvert' 'CCS8040' @'
module Neg05
dimension Length
measure m  : Length
measure km : Length = 1000 * m
let bad = 1.0<km> + 500.0<m>
'@

    RunNegativeCode 'NEG_06_SortMismatchDimAsMeasure' 'CCS8045' @'
module Neg06
dimension Length
let bad : float<Length> = 1.0
'@

    RunNegativeCode 'NEG_07_ScaleRhsDimMismatch' 'CLEF3054' @'
module Neg07
dimension Length
dimension Time
measure m   : Length
measure bad : Time = 1000 * m
'@

    RunNegativeCode 'NEG_08_InconsistentScaleCycle' 'CLEF3059' @'
module Neg08
dimension Length
measure a : Length = 10 * b
measure b : Length = 10 * a
'@

    RunNegativeCode 'NEG_09_DisconnectedScaleConvert' 'CCS8053' @'
module Neg09
dimension Length
measure u1 : Length
measure u2 : Length
let bad (x: float<u1>) : float<u2> = Measure.convert<u2> x
'@

    RunNegativeCode 'NEG_10_NonIntegerIntConvert' 'CCS8054' @'
module Neg10
dimension Length
measure m  : Length
measure km : Length = 1000 * m
let bad (x: int<m>) : int<km> = Measure.convert<km> x
'@

    RunNegativeCode 'NEG_11_NonRationalScale' 'CCS8055' @'
module Neg11
dimension Angle
measure rad : Angle
measure deg : Angle = 0.01745329 * rad
'@

    RunNegativeCode 'NEG_12_DimBoundViolation' 'CCS8040' @'
module Neg12
dimension Length
dimension Time
dimension Mass
measure kg : Mass
measure s  : Time
let travelTime<measure 'L : Length, measure 'T : Time>
    (dist: float<'L>) (speed: float<'L / 'T>) : float<'T> =
    dist / speed
let bad = travelTime 10.0<kg> 2.0<kg/s>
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
