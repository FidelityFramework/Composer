param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-rfc0011\Composer\.artifacts\clef.exe'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0012_rt_" + [guid]::NewGuid().ToString('N')))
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

function ExpectMlirZeroFlop([string]$name, [string]$src) {
    $file = Join-Path $work "$name.clef"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --emit-ir --no-cache -o $mlir 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $mlir)) {
        Record $name $false "emit-ir failed (rc=$LASTEXITCODE)"
        return
    }
    $ir = [IO.File]::ReadAllText($mlir)
    $bad = ($ir -match 'arith\.mulf|arith\.addf|arith\.divf|unrealized_conversion_cast')
    Record $name (-not $bad) $(if ($bad) { 'found unexpected FLOP or cast' } else { 'zero-FLOP clean MLIR' })
}

try {
    # RT12_01: Native vector arithmetic + reorient + Transform.apply
    ExpectNativeStdout 'RT12_01_NativeNavPipeline' @'
module RT1201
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
    let v_ned : Vector<NED, m/s> = Vector.of3 10.0<m/s> 10.0<m/s> 0.0<m/s>
    let a_ned : Vector<NED, m/s^2> = Vector.of3 2.0<m/s^2> 0.0<m/s^2> (-1.0<m/s^2>)
    let v_gps : Vector<NED, m/s> = Frame.reorient<NED> v_enu
    let out   : Vector<NED, m/s> = v_ned + (a_ned * 2.0<s>) + (v_gps - v_ned) * 0.5
    // v_gps = (20, 10, -30); v_ned + (4,0,-2) + (5,0,-15) = (19, 10, -17)
    if out.X > 18.99<m/s> && out.X < 19.01<m/s>
       && out.Y > 9.99<m/s> && out.Y < 10.01<m/s>
       && out.Z > -17.01<m/s> && out.Z < -16.99<m/s> then
        Console.writeln "RT12_01_OK"
        0
    else
        Console.writeln "RT12_01_BAD"
        1
'@ 'RT12_01_OK'

    # RT12_02: 3-hop cyclic proper permutation (ENU -> NED -> UEN -> ENU) fuses to zero FLOPs and F1->F3 executes right
    ExpectNativeStdout 'RT12_02_ThreeHopCyclicPermExec' @'
module RT1202
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)
frame UEN = (Up, East, North)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let v   : Vector<ENU, m> = Vector.of3 10.0<m> 20.0<m> 30.0<m>
    let uen : Vector<UEN, m> = Frame.reorient<UEN> v
    let rt  : Vector<ENU, m> = Frame.reorient<ENU> (Frame.reorient<UEN> (Frame.reorient<NED> v))
    if uen.X > 29.99<m> && uen.X < 30.01<m>
       && uen.Y > 9.99<m> && uen.Y < 10.01<m>
       && uen.Z > 19.99<m> && uen.Z < 20.01<m>
       && rt.X > 9.99<m> && rt.X < 10.01<m>
       && rt.Y > 19.99<m> && rt.Y < 20.01<m>
       && rt.Z > 29.99<m> && rt.Z < 30.01<m> then
        Console.writeln "RT12_02_OK"
        0
    else
        Console.writeln "RT12_02_BAD"
        1
'@ 'RT12_02_OK'

    # RT12_03: Improper intermediate reorientation inside fused round-trip MUST still be rejected (CCS8543)!
    ExpectCode 'RT12_03_ImproperIntermediateStillRejected' 'CCS8543' @'
module RT1203
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame ENU_LH = (East, North, -Up)
let bad (v: Vector<ENU, m>) : Vector<ENU, m> =
    Frame.reorient<ENU> (Frame.reorient<ENU_LH> v)
'@

    # RT12_04: Double Frame.reflect fuses to exact identity (zero FLOPs)
    ExpectMlirZeroFlop 'RT12_04_DoubleReflectFusesZeroFlop' @'
module RT1204
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame ENU_LH = (East, North, -Up)
let f (v: Vector<ENU, m>) : Vector<ENU, m> =
    Frame.reflect<ENU> (Frame.reflect<ENU_LH> v)
'@

    # RT12_05: Endomorphism Transform<NED -> NED> must NOT collapse to scalar float
    $f5 = Join-Path $work 'RT12_05.clef'
    [IO.File]::WriteAllText($f5, @'
module RT1205
dimension Length
basis North, East, Up : Length (+)
frame NED = (North, East, -Up)
let bad (t: Transform<NED -> NED>) : float = t
'@, [Text.UTF8Encoding]::new($false))
    $r5 = CheckJson $f5
    Record 'RT12_05_EndomorphismNotScalar' (!$r5.ok) (Codes $r5)

    # RT12_06: Same frame ENU, different measures m vs s -> CCS8040
    ExpectCode 'RT12_06_SameFrameDifferentMeasure' 'CCS8040' @'
module RT1206
dimension Length
dimension Time
measure m : Length
measure s : Time
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (a: Vector<ENU, m>) (b: Vector<ENU, s>) = a + b
'@

    # RT12_07: Frame mismatch in subtraction -> CCS8540
    ExpectCode 'RT12_07_FrameMismatchSubtraction' 'CCS8540' @'
module RT1207
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)
let bad (a: Vector<ENU, m>) (b: Vector<NED, m>) = a - b
'@

    # RT12_08: Transform.apply frame mismatch -> CCS8540
    ExpectCode 'RT12_08_TransformApplyFrameMismatch' 'CCS8540' @'
module RT1208
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)
basis Forward, Right, Down : Length (+)
frame Body = (Forward, Right, Down)
let bad (t: Transform<Body -> NED>) (v: Vector<ENU, m>) = Transform.apply t v
'@

    # RT12_09: Abstract frame IS reorientable inside its defining module
    ExpectClean 'RT12_09_AbstractFrameUsableInsideModule' @'
module RT1209
dimension Length
measure m : Length
signature
    basis North, East, Up : Length (+)
    frame ENU = (East, North, Up)
    frame Abs
    val toEnu : Vector<Abs, m> -> Vector<ENU, m>
end
module M =
    basis North, East, Up : Length (+)
    frame ENU = (East, North, Up)
    frame Abs = (North, East, -Up)
    let toEnu (v: Vector<Abs, m>) : Vector<ENU, m> = Frame.reorient<ENU> v
'@

    # RT12_10: Nominal cross-module frame isolation (M1.ENU != M2.ENU -> CCS8540)
    ExpectCode 'RT12_10_CrossModuleFrameIsolation' 'CCS8540' @'
module RT1210
dimension Length
measure m : Length
module M1 =
    basis North, East, Up : Length (+)
    frame ENU = (East, North, Up)
module M2 =
    basis North, East, Up : Length (+)
    frame ENU = (East, North, Up)
let bad (a: Vector<M1.ENU, m>) (b: Vector<M2.ENU, m>) = a + b
'@

    # RT12_11: Inhomogeneous PGA addition (scalar 1.0 + e0*e1 * 1.0<s> -> Time/Length != 1 -> CCS8544)
    ExpectCode 'RT12_11_InhomogeneousPgaRejected' 'CCS8544' @'
module RT1211
dimension Length
dimension Time
measure s : Time
algebra PGA =
    basis e1, e2, e3 : 1 (+)
    basis e0         : 1 / Length (0)
let bad (t: float<s>) = Multivector.scalar 1.0 + Multivector.blade<PGA, e0, e1> t
'@

    # RT12_12: Native execution of generic scaleVec<frame 'F, measure 'U>
    ExpectNativeStdout 'RT12_12_NativeGenericScaleVec' @'
module RT1212
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let scaleVec<frame 'F, measure 'U> (k: float) (v: Vector<'F, 'U>) : Vector<'F, 'U> = v * k

[<EntryPoint>]
let main (_args: array<string>) : int =
    let r : Vector<ENU, m> = scaleVec 2.5 (Vector.of3 1.0<m> 2.0<m> 3.0<m>)
    if r.X > 2.49<m> && r.X < 2.51<m>
       && r.Y > 4.99<m> && r.Y < 5.01<m>
       && r.Z > 7.49<m> && r.Z < 7.51<m> then
        Console.writeln "RT12_12_OK"
        0
    else
        Console.writeln "RT12_12_BAD"
        1
'@ 'RT12_12_OK'

    # RT12_13: Frame arity mismatch (2D vs 3D) -> CCS8542
    ExpectCode 'RT12_13_ArityMismatchNotReorientable' 'CCS8542' @'
module RT1213
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame F2 = (East, North)
frame F3 = (East, North, Up)
let bad (v: Vector<F2, m>) : Vector<F3, m> = Frame.reorient<F3> v
'@

    $passed = @($results.Values | Where-Object { $_ }).Count
    $total  = $results.Count
    Write-Host "`nRFC 0012 Red-Team Summary: $passed/$total PASSED ($($total - $passed) issues lifted)"
    if ($passed -ne $total) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
