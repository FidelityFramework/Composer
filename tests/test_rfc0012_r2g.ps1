param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-rfc0011\Composer\.artifacts\clef.exe',
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0012_" + [guid]::NewGuid().ToString('N')))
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

function RunMlirZeroFlop([string]$name, [string]$src) {
    $file = Join-Path $work "$name.clef"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --emit-ir --no-cache -o $mlir 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $mlir)) {
        Record $name $false "emit-ir failed (rc=$LASTEXITCODE)"
        return
    }
    $ir = [IO.File]::ReadAllText($mlir)
    $hasFlops = ($ir -match 'arith\.mulf|arith\.addf|arith\.divf')
    Record $name (-not $hasFlops) $(if ($hasFlops) { 'found unexpected arith.mulf/addf/divf' } else { 'zero-FLOP lowering verified' })
}

try {
    # --- POSITIVE CASES ---

    RunPositiveCheck 'R2G_12_01_BasisFrameAlgebraDecls' @'
module R2G1201

dimension Length
dimension Time
measure m : Length
measure s : Time

basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)

basis Forward, Right, Down : Length (+)
frame Body = (Forward, Right, Down)

algebra PGA =
    basis e1, e2, e3 : 1 (+)
    basis e0         : 1 / Length (0)

algebra STA =
    basis t          : Time (+)
    basis sx, sy, sz : Length (-)

let v : Vector<ENU, m/s> = Vector.of3 1.0<m/s> 2.0<m/s> 3.0<m/s>
'@

    RunPositiveCheck 'R2G_12_02_ContextualIdentPreserved' @'
module R2G1202

dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

type Meta : struct = {
    basis : int
    frame : int
}

let f (x: int) : int =
    let basis = x + 1
    let frame = basis * 2
    let algebra = frame + 3
    let m : Meta = { basis = basis; frame = frame }
    m.basis + m.frame + algebra
'@

    RunPositiveCheck 'R2G_12_03_InlineSignatureFrames' @'
module R2G1203

dimension Length
measure m : Length

signature
    basis North, East, Up : Length (+)
    frame ENU = (East, North, Up)
    frame Body
    val bodyToEnu : Transform<Body -> ENU>
end
module Navigation : requireQualifiedAccess =
    basis North, East, Up : Length (+)
    frame ENU = (East, North, Up)
    basis Forward, Right, Down : Length (+)
    frame Body = (Forward, Right, Down)
    let bodyToEnu : Transform<Body -> ENU> = Transform.identity

let applyNav (v: Vector<Navigation.Body, m>) : Vector<Navigation.ENU, m> =
    Transform.apply Navigation.bodyToEnu v
'@

    RunNativeStdout 'R2G_12_04_ZeroFlopReorientNativeExec' @'
module R2G1204

dimension Length
dimension Time
measure m : Length
measure s : Time

basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let v_enu : Vector<ENU, m/s> = Vector.of3 10.0<m/s> 20.0<m/s> 30.0<m/s>
    let v_ned : Vector<NED, m/s> = Frame.reorient<NED> v_enu
    let v_rt  : Vector<ENU, m/s> = Frame.reorient<ENU> v_ned
    if v_ned.X > 19.99<m/s> && v_ned.X < 20.01<m/s>
       && v_ned.Y > 9.99<m/s> && v_ned.Y < 10.01<m/s>
       && v_ned.Z > -30.01<m/s> && v_ned.Z < -29.99<m/s>
       && v_rt.X > 9.99<m/s> && v_rt.X < 10.01<m/s>
       && v_rt.Y > 19.99<m/s> && v_rt.Y < 20.01<m/s>
       && v_rt.Z > 29.99<m/s> && v_rt.Z < 30.01<m/s> then
        Console.writeln "RFC0012_REORIENT_OK"
        0
    else
        Console.writeln "RFC0012_REORIENT_BAD"
        1
'@ 'RFC0012_REORIENT_OK'

    RunMlirZeroFlop 'R2G_12_05_ZeroFlopReorientMlir' @'
module R2G1205

dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)

let enuToNed (v: Vector<ENU, m>) : Vector<NED, m> =
    Frame.reorient<NED> v

let roundTrip (v: Vector<ENU, m>) : Vector<ENU, m> =
    Frame.reorient<ENU> (Frame.reorient<NED> v)
'@

    RunNativeStdout 'R2G_12_06_FrameReflectImproperAllowed' @'
module R2G1206

dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame ENU_LH = (East, North, -Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let v : Vector<ENU, m> = Vector.of3 1.0<m> 2.0<m> 3.0<m>
    let r : Vector<ENU_LH, m> = Frame.reflect<ENU_LH> v
    if r.X > 0.99<m> && r.X < 1.01<m>
       && r.Y > 1.99<m> && r.Y < 2.01<m>
       && r.Z > -3.01<m> && r.Z < -2.99<m> then
        Console.writeln "RFC0012_REFLECT_OK"
        0
    else
        Console.writeln "RFC0012_REFLECT_BAD"
        1
'@ 'RFC0012_REFLECT_OK'

    RunPositiveCheck 'R2G_12_07_TransformGroupoidFlagship' @'
module R2G1207

dimension Length
dimension Time
measure m : Length
measure s : Time

basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)

basis Forward, Right, Down : Length (+)
frame Body = (Forward, Right, Down)

basis CamX, CamY, CamZ : Length (+)
frame Sensor = (CamX, CamY, CamZ)

let updateNav
    (v_enu:     Vector<ENU, m/s>)
    (v_ned:     Vector<NED, m/s>)
    (a_body:    Vector<Body, m/s^2>)
    (bodyToNed: Transform<Body -> NED>)
    (dt:        float<s>) : Vector<NED, m/s> =
    let v_gps_ned = Frame.reorient<NED> v_enu
    let a_ned = Transform.apply bodyToNed a_body
    v_ned + (a_ned * dt) + (v_gps_ned - v_ned) * 0.1

let chainTransforms
    (s2b: Transform<Sensor -> Body>)
    (b2n: Transform<Body -> NED>) : Transform<Sensor -> NED> =
    Transform.compose b2n s2b

let invertAndEndo (b2n: Transform<Body -> NED>) : Transform<NED -> NED> =
    Transform.compose b2n (Transform.inverse b2n)
'@

    RunPositiveCheck 'R2G_12_08_SortQualifiedFrameGenerics' @'
module R2G1208

dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

let scaleVec<frame 'F, measure 'U> (k: float) (v: Vector<'F, 'U>) : Vector<'F, 'U> =
    v * k

let res : Vector<ENU, m> = scaleVec 2.0 (Vector.of3 1.0<m> 2.0<m> 3.0<m>)
'@

    RunPositiveCheck 'R2G_12_09_DimensionedPgaMotorHomogeneity' @'
module R2G1209

dimension Length
measure m : Length

algebra PGA =
    basis e1, e2, e3 : 1 (+)
    basis e0         : 1 / Length (0)

let makeTranslator (d: float<m>) : Multivector<PGA, 1> =
    Multivector.scalar 1.0 + Multivector.blade<PGA, e0, e1> (0.5 * d)
'@

    # --- NEGATIVE CASES (EXACT CCS8540-CCS8546 DIAGNOSTICS) ---

    RunNegativeCode 'NEG_12_01_FrameMismatch' 'CCS8540' @'
module Neg1201
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)
let bad (a: Vector<ENU, m>) (b: Vector<NED, m>) = a + b
'@

    RunNegativeCode 'NEG_12_02_DuplicateBasisInFrame' 'CCS8541' @'
module Neg1202
dimension Length
basis North, East, Up : Length (+)
frame Bad = (North, East, -North)
'@

    RunNegativeCode 'NEG_12_03_DuplicateBasisInAlgebra' 'CCS8541' @'
module Neg1203
algebra Bad =
    basis e1 : 1 (+)
    basis e1 : 1 (-)
'@

    RunNegativeCode 'NEG_12_04_FramesNotReorientable' 'CCS8542' @'
module Neg1204
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame NED = (North, East, -Up)
basis Forward, Right, Down : Length (+)
frame Body = (Forward, Right, Down)
let bad (v: Vector<Body, m>) : Vector<NED, m> = Frame.reorient<NED> v
'@

    RunNegativeCode 'NEG_12_05_AbstractFrameNotReorientable' 'CCS8542' @'
module Neg1205
dimension Length
measure m : Length
signature
    basis North, East, Up : Length (+)
    frame ENU = (East, North, Up)
    frame Abs
end
module M =
    basis North, East, Up : Length (+)
    frame ENU = (East, North, Up)
    frame Abs = (North, East, -Up)
let bad (v: Vector<M.Abs, m>) : Vector<M.ENU, m> = Frame.reorient<M.ENU> v
'@

    RunNegativeCode 'NEG_12_06_ImproperReorientationRejected' 'CCS8543' @'
module Neg1206
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame ENU_LH = (East, North, -Up)
let bad (v: Vector<ENU, m>) : Vector<ENU_LH, m> = Frame.reorient<ENU_LH> v
'@

    RunNegativeCode 'NEG_12_07_BladeDimensionMismatch' 'CCS8544' @'
module Neg1207
dimension Length
dimension Time
measure m : Length
measure s : Time
algebra STA =
    basis t  : Time (+)
    basis sx : Length (-)
let bad = Multivector.blade<STA, t> 1.0 + Multivector.blade<STA, sx> 1.0
'@

    RunNegativeCode 'NEG_12_08_MissingBasisMetricInAlgebra' 'CCS8545' @'
module Neg1208
dimension Length
algebra Bad =
    basis e1 : Length
'@

    RunNegativeCode 'NEG_12_09_BasisSortMismatch' 'CCS8546' @'
module Neg1209
dimension Length
basis East, Up : Length (+)
frame Bad = (Length, East, Up)
'@

    RunNegativeCode 'NEG_12_10_TransformGroupoidFrameMismatch' 'CCS8540' @'
module Neg1210
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)
basis Forward, Right, Down : Length (+)
frame Body = (Forward, Right, Down)
basis CamX, CamY, CamZ : Length (+)
frame Sensor = (CamX, CamY, CamZ)
let bad (s2e: Transform<Sensor -> ENU>) (b2n: Transform<Body -> NED>) =
    Transform.compose b2n s2e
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
