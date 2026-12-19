param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-rfc0011\Composer\.artifacts\clef.exe'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0011_rt2_" + [guid]::NewGuid().ToString('N')))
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

try {
    # RT2_01: Two distinct specializations of `convertAndAdd` in the same native program
    $rt201Src = @'
module RT201
dimension Length
dimension Time
measure m  : Length
measure km : Length = 1000 * m
measure s  : Time
measure hr : Time   = 3600 * s

let convertAndAdd<dimension 'D, measure 'U : 'D, measure 'V : 'D>
    (a: float<'U>) (b: float<'V>) : float<'V> =
    Measure.convert<'V> a + b

[<EntryPoint>]
let main (_args: array<string>) : int =
    let d : float<m> = convertAndAdd 1.5<km> 250.0<m>
    let t : float<s> = convertAndAdd 2.0<hr> 300.0<s>
    if d > 1749.9<m> && d < 1750.1<m> && t > 7499.9<s> && t < 7500.1<s> then
        Console.writeln "RT2_01_OK"
        0
    else
        Console.writeln "RT2_01_BAD"
        1
'@
    ExpectNativeStdout 'RT2_01_MultiSpecGenericConvert' $rt201Src 'RT2_01_OK'

    # RT2_06: Verify emitted MLIR of RT2_01 has zero unrealized_conversion_cast and zero __do_-1
    $f6 = Join-Path $work 'RT2_06.clef'
    $m6 = Join-Path $work 'RT2_06.mlir'
    [IO.File]::WriteAllText($f6, $rt201Src, [Text.UTF8Encoding]::new($false))
    $null = & $ClefExe compile $f6 --emit-ir --no-cache -o $m6 2>&1
    if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $m6)) {
        $ir = [IO.File]::ReadAllText($m6)
        $bad = ($ir -match 'unrealized_conversion_cast|clef___do_-1')
        Record 'RT2_06_CleanPortableMlir' (-not $bad) $(if ($bad) { 'found forbidden MLIR construct' } else { 'clean portable MLIR' })
    } else {
        Record 'RT2_06_CleanPortableMlir' $false "emit-ir failed (rc=$LASTEXITCODE)"
    }

    # RT2_02: Nested paren + rational power `(3048 / 10000 * m)^2`
    ExpectNativeStdout 'RT2_02_NestedParenPowerScale' @'
module RT202
dimension Length
dimension Area = Length^2
measure m      : Length
measure sqFt   : Area = (3048 / 10000 * m)^2

[<EntryPoint>]
let main (_args: array<string>) : int =
    let a : float<m^2> = Measure.convert<m^2> 100.0<sqFt>
    if a > 9.290<m^2> && a < 9.291<m^2> then
        Console.writeln "RT2_02_OK"
        0
    else
        Console.writeln "RT2_02_BAD"
        1
'@ 'RT2_02_OK'

    # RT2_03: Generic convertAndAdd with mismatched dimensions (Length vs Time) -> CCS8040
    ExpectCode 'RT2_03_GenericConvertDimMismatch' 'CCS8040' @'
module RT203
dimension Length
dimension Time
measure km : Length
measure s  : Time
let convertAndAdd<dimension 'D, measure 'U : 'D, measure 'V : 'D>
    (a: float<'U>) (b: float<'V>) : float<'V> =
    Measure.convert<'V> a + b
let bad = convertAndAdd 1.0<km> 2.0<s>
'@

    # RT2_04: Generic convertAndAdd with disconnected same-dimension scales -> CCS8053
    ExpectCode 'RT2_04_GenericConvertDisconnected' 'CCS8053' @'
module RT204
dimension Length
measure u1 : Length
measure u2 : Length
let convertAndAdd<dimension 'D, measure 'U : 'D, measure 'V : 'D>
    (a: float<'U>) (b: float<'V>) : float<'V> =
    Measure.convert<'V> a + b
let bad = convertAndAdd 1.0<u1> 2.0<u2>
'@

    # RT2_05: Chained 2^23 binary exact int + float conversion
    ExpectNativeStdout 'RT2_05_ChainedPow2BinaryExact' @'
module RT205
dimension Information
measure bit  : Information
measure byte : Information = 8 * bit
measure KiB  : Information = 2^10 * byte
measure MiB  : Information = 2^10 * KiB

[<EntryPoint>]
let main (_args: array<string>) : int =
    let b : int<bit>   = Measure.convert<bit> 1<MiB>
    let m : float<MiB> = Measure.convert<MiB> 8388608.0<bit>
    if b = 8388608<bit> && m = 1.0<MiB> then
        Console.writeln "RT2_05_OK"
        0
    else
        Console.writeln "RT2_05_BAD"
        1
'@ 'RT2_05_OK'

    # RT2_07: Scale-1 abbreviation with wrong dimension annotation -> CLEF3054
    ExpectCode 'RT2_07_Scale1AbbrevDimMismatch' 'CLEF3054' @'
module RT207
dimension Mass
dimension Length
dimension Time
dimension Force  = Mass * Length / Time^2
dimension Energy = Force * Length
measure kg : Mass
measure m  : Length
measure s  : Time
measure bad : Energy = kg * m / s^2
'@

    # RT2_08: Same-unit Measure.convert<km> x elides to 0 mulf/divf
    $f8 = Join-Path $work 'RT2_08.clef'
    $m8 = Join-Path $work 'RT2_08.mlir'
    [IO.File]::WriteAllText($f8, @'
module RT208
dimension Length
measure m  : Length
measure km : Length = 1000 * m
let sameUnit (x: float<km>) : float<km> = Measure.convert<km> x
'@, [Text.UTF8Encoding]::new($false))
    $null = & $ClefExe compile $f8 --emit-ir --no-cache -o $m8 2>&1
    if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $m8)) {
        $ir = [IO.File]::ReadAllText($m8)
        $hasMulDiv = ($ir -match 'arith\.mulf|arith\.divf')
        Record 'RT2_08_SameUnitIdentityElides' (-not $hasMulDiv) $(if ($hasMulDiv) { 'found unexpected mulf/divf' } else { 'elided cleanly (0 mulf/divf)' })
    } else {
        Record 'RT2_08_SameUnitIdentityElides' $false "emit-ir failed (rc=$LASTEXITCODE)"
    }

    $passed = @($results.Values | Where-Object { $_ }).Count
    $total  = $results.Count
    Write-Host "`nRed-Team Round 2 Summary: $passed/$total PASSED ($($total - $passed) issues lifted)"
    if ($passed -ne $total) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
