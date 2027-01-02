param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_gen_mfa_r2g_" + [guid]::NewGuid().ToString('N')))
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

function RunNegativeAnyCode([string]$name, [string[]]$expectedCodes, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $hasExpected = @($errs | Where-Object { $expectedCodes -ccontains $_.code }).Count -gt 0
    $hasUnexpected = @($errs | Where-Object { $expectedCodes -cnotcontains $_.code }).Count -gt 0
    $expStr = $expectedCodes -join '|'
    Record $name ((!$res.ok) -and $hasExpected -and (!$hasUnexpected)) "expected $expStr, got $(Codes $res)"
}

function RunNegativeCode([string]$name, [string]$expectedCode, [string]$src) {
    RunNegativeAnyCode $name @($expectedCode) $src
}

function RunNativeStdout([string]$name, [string]$src, [string]$expectedStdout) {
    $file = Join-Path $work "$name.clef"
    $exe  = Join-Path $work "$name.exe"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --no-cache -o $exe 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe)) {
        Record $name $false "compile failed (rc=$LASTEXITCODE): $(($cOut -join ' ').Substring(0, [Math]::Min(180, ($cOut -join ' ').Length)))"
        return
    }
    $runOut = (& $exe 2>&1) -join "`n"
    $runRc = $LASTEXITCODE
    $ok = ($runRc -eq 0) -and ($runOut.Trim() -eq $expectedStdout.Trim())
    Record $name $ok "rc=$runRc stdout='$($runOut.Trim())'"
}

$measurePrelude = @'
dimension Length
dimension Time
dimension Mass
dimension Speed = Length / Time

measure m   : Length
measure km  : Length = 1000 * m
measure s   : Time
measure hr  : Time = 3600 * s
measure kg  : Mass
'@

$framePrelude = @'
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
'@

$algebraPrelude = @'
dimension Length
dimension Time
measure m : Length
measure s : Time

algebra PGA =
    basis e1, e2, e3 : 1 (+)
    basis e0         : 1 / Length (0)

algebra STA =
    basis t          : Time (+)
    basis sx, sy, sz : Length (-)
'@

try {
    # =========================================================================
    # SECTION 1: MEASURES (NEGATIVE & POSITIVE)
    # =========================================================================

    RunNegativeCode 'M03_AddSame_m_vs_s' 'CCS8040' @"
module M03
$measurePrelude
let addSame<measure 'U> (a: float<'U>) (b: float<'U>) : float<'U> = a + b
let bad = addSame 1.0<m> 2.0<s>
"@

    RunNegativeCode 'M04_AddSame_km_vs_m' 'CCS8040' @"
module M04
$measurePrelude
let addSame<measure 'U> (a: float<'U>) (b: float<'U>) : float<'U> = a + b
let bad = addSame 1.0<km> 2.0<m>
"@

    RunNegativeCode 'I01_ConcreteIntCallMismatch' 'CCS8040' @"
module I01
$measurePrelude
let takeSec (x: int<s>) : int<s> = x
let bad = takeSec 5<m>
"@

    RunNegativeCode 'I02_ConcreteIntLetMismatch' 'CCS8040' @"
module I02
$measurePrelude
let bad : int<s> = 5<m>
"@

    RunNegativeCode 'I03_GenericIntMeasureMismatch' 'CCS8040' @"
module I03
$measurePrelude
let addSameI<measure 'U> (a: int<'U>) (b: int<'U>) : int<'U> = a + b
let bad = addSameI 1<m> 2<s>
"@

    RunNegativeCode 'M05_IdM_WrongReturnMeasure' 'CCS8040' @"
module M05
$measurePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let bad : float<s> = idM 1.0<m>
"@

    RunNegativeCode 'M05b_IdM_WrongReturnDimensionless' 'CCS8040' @"
module M05b
$measurePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let bad : float = idM 1.0<m>
"@

    RunNegativeCode 'M18_LocalLet_IdM_WrongMeasure' 'CCS8040' @"
module M18
$measurePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let f (x: float<m>) : float<s> =
    let y : float<s> = idM x
    y
"@

    RunNegativeCode 'T01_PolyId_WrongMeasure' 'CCS8040' @"
module T01
$measurePrelude
let id<'T> (x: 'T) : 'T = x
let bad : float<s> = id 1.0<m>
"@

    RunNegativeCode 'T02_PolyFirst_MismatchedMeasures' 'CCS8040' @"
module T02
$measurePrelude
let first<'T> (a: 'T) (b: 'T) : 'T = a
let bad = first 1.0<m> 2.0<s>
"@

    RunNegativeCode 'NM12b_CompoundMeasureScaleConflict' 'CCS8040' @"
module NM12b
$measurePrelude
let checkSameL<measure 'L : Length, measure 'T : Time>
    (dist: float<'L>) (speed: float<'L / 'T>) (dt: float<'T>) : float<'L> =
    dist + speed * dt
let bad = checkSameL 10.0<m> 2.0<km/s> 1.0<s>
"@

    RunNegativeCode 'M15_DefSite_AddDistinctMeasureVars' 'CCS8040' @"
module M15
$measurePrelude
let bad<measure 'U, measure 'V> (a: float<'U>) (b: float<'V>) : float<'U> = a + b
"@

    RunNegativeCode 'M16_DefSite_ReturnSquaredFromLinear' 'CCS8040' @"
module M16
$measurePrelude
let bad<measure 'U> (a: float<'U>) : float<'U^2> = a
"@

    RunNegativeCode 'M16_Called_ReturnSquaredFromLinear' 'CCS8040' @"
module M16Called
$measurePrelude
let bad<measure 'U> (a: float<'U>) : float<'U^2> = a
let x = bad 3.0<m>
"@

    RunNegativeCode 'M20_DimVarConstraintMismatch' 'CCS8040' @"
module M20
$measurePrelude
let sameDim<dimension 'D, measure 'U : 'D, measure 'V : 'D> (a: float<'U>) (b: float<'V>) : float<'U> = a
let bad = sameDim 1.0<m> 2.0<s>
"@

    RunNegativeCode 'M09_Box_FieldMismatch' 'CCS8040' @"
module M09
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let bad : Box<m> = { V = 1.0<s> }
"@

    RunNegativeAnyCode 'M09b_Box_VarAssignMismatch' @('CCS8040','CCS0001') @"
module M09b
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let b : Box<s> = { V = 1.0<s> }
let bad : Box<m> = b
"@

    RunNegativeAnyCode 'M10_Wrap_GenericFnMismatch' @('CCS8040','CCS0001') @"
module M10
$measurePrelude
type Wrap<measure 'U> = { V: float<'U> }
let unboxM<measure 'U> (w: Wrap<'U>) : float<'U> = w.V
let w : Wrap<m> = { V = 2.0<m> }
let bad : float<s> = unboxM w
"@

    RunNegativeAnyCode 'M11_Box_GenericPairMismatch' @('CCS8040','CCS0001') @"
module M11
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let sameBox<measure 'U> (a: Box<'U>) (b: Box<'U>) : float<'U> = a.V + b.V
let b1 : Box<m> = { V = 1.0<m> }
let b2 : Box<s> = { V = 2.0<s> }
let bad = sameBox b1 b2
"@

    RunNegativeCode 'M14_ExplicitTypeArgMismatch' 'CCS8040' @"
module M14
$measurePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let bad : float<m> = idM<m> 1.0<s>
"@

    RunNegativeCode 'M17_UnqualifiedTyparInMeasure' 'CCS8045' @"
module M17
$measurePrelude
let addSame<'U> (a: float<'U>) (b: float<'U>) = a + b
"@

    RunPositiveCheck 'PM03_AddSame_m_m' @"
module PM03
$measurePrelude
let addSame<measure 'U> (a: float<'U>) (b: float<'U>) : float<'U> = a + b
let ok : float<m> = addSame 1.0<m> 2.0<m>
"@

    RunPositiveCheck 'PI01_ConcreteInt_s_s' @"
module PI01
$measurePrelude
let takeSec (x: int<s>) : int<s> = x
let ok : int<s> = takeSec 5<s>
"@

    RunPositiveCheck 'PM05_IdM_m_m' @"
module PM05
$measurePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let ok : float<m> = idM 1.0<m>
"@

    RunPositiveCheck 'PT01_PolyId_m_m' @"
module PT01
$measurePrelude
let id<'T> (x: 'T) : 'T = x
let ok : float<m> = id 1.0<m>
"@

    RunPositiveCheck 'PNM12_CompoundMeasureValid' @"
module PNM12
$measurePrelude
let checkSameL<measure 'L : Length, measure 'T : Time>
    (dist: float<'L>) (speed: float<'L / 'T>) (dt: float<'T>) : float<'L> =
    dist + speed * dt
let ok : float<m> = checkSameL 10.0<m> 2.0<m/s> 5.0<s>
"@

    RunPositiveCheck 'PM20_DimVarConstraintValid' @"
module PM20
$measurePrelude
let sameDim<dimension 'D, measure 'U : 'D, measure 'V : 'D> (a: float<'U>) (b: float<'V>) : float<'U> = a
let ok : float<m> = sameDim 1.0<m> 2.0<km>
"@

    RunPositiveCheck 'PM09_Box_m_Valid' @"
module PM09
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let ok : Box<m> = { V = 1.0<m> }
"@

    RunPositiveCheck 'PM14_ExplicitTypeArgValid' @"
module PM14
$measurePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let ok : float<m> = idM<m> 1.0<m>
"@

    # =========================================================================
    # SECTION 2: FRAMES & STATIC BASIS SPARSITY (NEGATIVE & POSITIVE)
    # =========================================================================

    RunNegativeAnyCode 'F10_DefSite_AddDistinctFrames' @('CCS8540','CCS0001') @"
module F10
$framePrelude
let bad<frame 'F, frame 'G, measure 'U> (a: Vector<'F, 'U>) (b: Vector<'G, 'U>) = a + b
"@

    RunNegativeAnyCode 'F06_ComposeT_MiddleFrameMismatch' @('CCS8540','CCS0001') @"
module F06
$framePrelude
let composeT<frame 'A, frame 'B, frame 'C>
    (bc: Transform<'B -> 'C>) (ab: Transform<'A -> 'B>) : Transform<'A -> 'C> =
    Transform.compose bc ab
let bad (s2e: Transform<Sensor -> ENU>) (b2n: Transform<Body -> NED>) =
    composeT b2n s2e
"@

    RunNegativeAnyCode 'F07_ComposeT_WrongReturnFrame' @('CCS8540','CCS0001') @"
module F07
$framePrelude
let composeT<frame 'A, frame 'B, frame 'C>
    (bc: Transform<'B -> 'C>) (ab: Transform<'A -> 'B>) : Transform<'A -> 'C> =
    Transform.compose bc ab
let bad (s2b: Transform<Sensor -> Body>) (b2n: Transform<Body -> NED>) : Transform<Sensor -> ENU> =
    composeT b2n s2b
"@

    RunNegativeAnyCode 'F08_ApplyT_FrameMismatch' @('CCS8540','CCS0001') @"
module F08
$framePrelude
let applyT<frame 'A, frame 'B, measure 'U>
    (t: Transform<'A -> 'B>) (v: Vector<'A, 'U>) : Vector<'B, 'U> =
    Transform.apply t v
let bad (b2n: Transform<Body -> NED>) (v: Vector<ENU, m>) =
    applyT b2n v
"@

    RunNegativeAnyCode 'F09a_Pose_FrameMismatch' @('CCS8540','CCS0001') @"
module F09a
$framePrelude
type Pose<frame 'F, measure 'U> = { Pos: Vector<'F, 'U> }
let p : Pose<NED, m> = { Pos = Vector.of3 1.0<m> 2.0<m> 3.0<m> }
let bad : Pose<ENU, m> = p
"@

    RunNegativeAnyCode 'F09b_Pose_MeasureMismatch' @('CCS8540','CCS8040','CCS0001') @"
module F09b
$framePrelude
type Pose<frame 'F, measure 'U> = { Pos: Vector<'F, 'U> }
let p : Pose<ENU, s> = { Pos = Vector.of3 1.0<s> 2.0<s> 3.0<s> }
let bad : Pose<ENU, m> = p
"@

    RunNegativeAnyCode 'F11_Symmetric_CallMismatch' @('CCS8555','CCS8540','CCS0001') @"
module F11
$framePrelude
let addSym<frame 'F> (a: Symmetric<'F>) (b: Symmetric<'F>) : Symmetric<'F> = a + b
let bad (a: Symmetric<ENU>) (b: Symmetric<NED>) = addSym a b
"@

    RunNegativeAnyCode 'F12_Symmetric_ReturnMismatch' @('CCS8555','CCS8540','CCS0001') @"
module F12
$framePrelude
let addSym<frame 'F> (a: Symmetric<'F>) (b: Symmetric<'F>) : Symmetric<'F> = a + b
let bad (a: Symmetric<ENU>) (b: Symmetric<ENU>) : Symmetric<NED> = addSym a b
"@

    RunPositiveCheck 'PF06_ComposeT_Valid' @"
module PF06
$framePrelude
let composeT<frame 'A, frame 'B, frame 'C>
    (bc: Transform<'B -> 'C>) (ab: Transform<'A -> 'B>) : Transform<'A -> 'C> =
    Transform.compose bc ab
let ok (s2b: Transform<Sensor -> Body>) (b2n: Transform<Body -> NED>) : Transform<Sensor -> NED> =
    composeT b2n s2b
"@

    RunPositiveCheck 'PF08_NoRetAnnot_ApplyT_Valid' @"
module PF08
$framePrelude
let applyT<frame 'A, frame 'B, measure 'U>
    (t: Transform<'A -> 'B>) (v: Vector<'A, 'U>) : Vector<'B, 'U> =
    Transform.apply t v
let ok (b2n: Transform<Body -> NED>) (v: Vector<Body, m>) =
    applyT b2n v
"@

    RunPositiveCheck 'PF09_Pose_Valid' @"
module PF09
$framePrelude
type Pose<frame 'F, measure 'U> = { Pos: Vector<'F, 'U> }
let ok : Pose<ENU, m> = { Pos = Vector.of3 1.0<m> 2.0<m> 3.0<m> }
"@

    RunPositiveCheck 'PF11_AddSym_Valid' @"
module PF11
$framePrelude
let addSym<frame 'F> (a: Symmetric<'F>) (b: Symmetric<'F>) : Symmetric<'F> = a + b
let ok (a: Symmetric<ENU>) (b: Symmetric<ENU>) : Symmetric<ENU> = addSym a b
"@

    # =========================================================================
    # SECTION 3: BASES & NAMED AXES / TENSORS (NEGATIVE & POSITIVE)
    # =========================================================================

    RunNegativeAnyCode 'B02_Signal_AxisMismatch' @('CCS8560','CCS0001') @"
module B02
$measurePrelude
axis t : Time
axis x : Length
let idSig<axis 'A, measure 'U, measure 'V> (a: Signal<'A, 'U, 'V>) : Signal<'A, 'U, 'V> = a
let bad (sIn: Signal<t, s, m>) : Signal<x, s, m> = idSig sIn
"@

    RunNegativeAnyCode 'B03_Signal_MeasureMismatch' @('CCS8560','CCS8040','CCS0001') @"
module B03
$measurePrelude
axis t : Time
let idSig<axis 'A, measure 'U, measure 'V> (a: Signal<'A, 'U, 'V>) : Signal<'A, 'U, 'V> = a
let bad (sIn: Signal<t, s, m>) : Signal<t, s, s> = idSig sIn
"@

    RunNegativeAnyCode 'B04_Tensor_AxisOrderMismatch' @('CCS8560','CCS0001') @"
module B04
axis Batch
axis Hidden
let idT<axis 'A, axis 'B> (a: Tensor<float<1>, ['A; 'B]>) : Tensor<float<1>, ['A; 'B]> = a
let bad (t: Tensor<float<1>, [Batch; Hidden]>) : Tensor<float<1>, [Hidden; Batch]> = idT t
"@

    RunNegativeAnyCode 'B09_Tensor_AxisPairMismatch' @('CCS8560','CCS0001') @"
module B09
axis Batch
axis Hidden
axis Channel
let sameT<axis 'A, axis 'B> (a: Tensor<float<1>, ['A; 'B]>) (b: Tensor<float<1>, ['A; 'B]>) : Tensor<float<1>, ['A; 'B]> = a + b
let bad (a: Tensor<float<1>, [Batch; Hidden]>) (b: Tensor<float<1>, [Batch; Channel]>) = sameT a b
"@

    RunNegativeAnyCode 'B07_Tensor_MeasureMismatch' @('CCS8560','CCS8040','CCS0001') @"
module B07
$measurePrelude
axis Batch
axis Hidden
let idT<measure 'U> (a: Tensor<float<'U>, [Batch; Hidden]>) : Tensor<float<'U>, [Batch; Hidden]> = a
let bad (t: Tensor<float<m>, [Batch; Hidden]>) : Tensor<float<s>, [Batch; Hidden]> = idT t
"@

    RunNegativeAnyCode 'B08_Tag_BasisMismatch' @('CCS8540','CCS8546','CCS8560','CCS0001') @"
module B08
dimension Length
basis North, East, Up : Length (+)
type Tag<basis 'B> = { Val: float }
let t : Tag<North> = { Val = 1.0 }
let bad : Tag<East> = t
"@

    RunNegativeAnyCode 'B05n_TensorTail_HeadMismatch' @('CCS8560','CCS0001') @"
module B05n
axis Batch
axis Height
axis Width
let scaleBatch (k: float<1>) (x: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> = x * k
let bad (img: Tensor<float<1>, [Height; Width]>) = scaleBatch 2.0 img
"@

    RunNegativeAnyCode 'B06_TensorTail_PairMismatch' @('CCS8560','CCS0001') @"
module B06
axis Batch
axis Height
axis Width
axis Hidden
let addTail (a: Tensor<float<1>, [Batch; ..'Rest]>) (b: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> = a + b
let bad (a: Tensor<float<1>, [Batch; Height; Width]>) (b: Tensor<float<1>, [Batch; Hidden]>) = addTail a b
"@

    RunPositiveCheck 'PB02_Signal_GenericValid' @"
module PB02
$measurePrelude
axis t : Time
let idSig<axis 'A, measure 'U, measure 'V> (a: Signal<'A, 'U, 'V>) : Signal<'A, 'U, 'V> = a
let ok (sIn: Signal<t, s, m>) : Signal<t, s, m> = idSig sIn
"@

    RunPositiveCheck 'PB04_Tensor_GenericAxesValid' @"
module PB04
axis Batch
axis Hidden
let idT<axis 'A, axis 'B> (a: Tensor<float<1>, ['A; 'B]>) : Tensor<float<1>, ['A; 'B]> = a
let ok (t: Tensor<float<1>, [Batch; Hidden]>) : Tensor<float<1>, [Batch; Hidden]> = idT t
"@

    RunPositiveCheck 'PB07_Tensor_GenericMeasureValid' @"
module PB07
$measurePrelude
axis Batch
axis Hidden
let idT<measure 'U> (a: Tensor<float<'U>, [Batch; Hidden]>) : Tensor<float<'U>, [Batch; Hidden]> = a
let ok (t: Tensor<float<m>, [Batch; Hidden]>) : Tensor<float<m>, [Batch; Hidden]> = idT t
"@

    RunPositiveCheck 'PB08_Tag_BasisValid' @"
module PB08
dimension Length
basis North, East, Up : Length (+)
type Tag<basis 'B> = { Val: float }
let ok : Tag<North> = { Val = 1.0 }
"@

    RunPositiveCheck 'PB05_TensorTail_AddValid' @"
module PB05
axis Batch
axis Height
axis Width
axis Hidden
let addTail (a: Tensor<float<1>, [Batch; ..'Rest]>) (b: Tensor<float<1>, [Batch; ..'Rest]>) : Tensor<float<1>, [Batch; ..'Rest]> = a + b
let ok
    (a: Tensor<float<1>, [Batch; Height; Width]>)
    (b: Tensor<float<1>, [Batch; Height; Width]>)
    (c: Tensor<float<1>, [Batch; Hidden]>)
    (d: Tensor<float<1>, [Batch; Hidden]>)
  : Tensor<float<1>, [Batch; Hidden]> =
    let _ab = addTail a b
    addTail c d
"@

    # =========================================================================
    # SECTION 4: GEOMETRIC ALGEBRA (NEGATIVE & POSITIVE)
    # =========================================================================

    RunNegativeAnyCode 'G04_IdMv_AlgebraMismatch' @('CCS8540','CCS0001') @"
module G04
$algebraPrelude
let idMv<algebra 'G, measure 'U> (a: Multivector<'G, 'U>) : Multivector<'G, 'U> = a
let bad (x: Multivector<PGA, 1>) : Multivector<STA, 1> = idMv x
"@

    RunNegativeAnyCode 'G07_DefSite_AddDistinctAlgebras' @('CCS8540','CCS0001') @"
module G07
$algebraPrelude
let bad<algebra 'G, algebra 'H> (a: Multivector<'G, 1>) (b: Multivector<'H, 1>) = a + b
"@

    RunNegativeAnyCode 'G09n_IdMvU_MeasureMismatch' @('CCS8540','CCS8544','CCS8040','CCS0001') @"
module G09n
$algebraPrelude
let idMvU<measure 'U> (a: Multivector<PGA, 'U>) : Multivector<PGA, 'U> = a
let bad (x: Multivector<PGA, m>) : Multivector<PGA, s> = idMvU x
"@

    RunPositiveCheck 'G08_IdMv_AlgebraGenericValid' @"
module G08
$algebraPrelude
let idMv<algebra 'G, measure 'U> (a: Multivector<'G, 'U>) : Multivector<'G, 'U> = a
let ok1 (x: Multivector<PGA, 1>) : Multivector<PGA, 1> = idMv x
let ok2 (y: Multivector<STA, 1>) : Multivector<STA, 1> = idMv y
"@

    RunPositiveCheck 'G09p_IdMvU_MeasureValid' @"
module G09p
$algebraPrelude
let idMvU<measure 'U> (a: Multivector<PGA, 'U>) : Multivector<PGA, 'U> = a
let ok (x: Multivector<PGA, m>) : Multivector<PGA, m> = idMvU x
"@

    # =========================================================================
    # SECTION 5: E2E NATIVE COMPILE + EXECUTE
    # =========================================================================

    RunNativeStdout 'E2E_01_GenericMeasuresAndBoxesExec' @"
module E2E01
$measurePrelude

type Box<measure 'U> = { V: float<'U> }

let addSame<measure 'U> (a: float<'U>) (b: float<'U>) : float<'U> = a + b
let addSameI<measure 'U> (a: int<'U>) (b: int<'U>) : int<'U> = a + b
let checkSameL<measure 'L : Length, measure 'T : Time>
    (dist: float<'L>) (speed: float<'L / 'T>) (dt: float<'T>) : float<'L> =
    dist + speed * dt
let idM<measure 'U> (x: float<'U>) : float<'U> = x

[<EntryPoint>]
let main (_args: array<string>) : int =
    let d1 : float<m> = addSame 1.5<m> 2.5<m>
    let d2 : float<m> = checkSameL d1 3.0<m/s> 2.0<s>
    let b  : Box<m> = { V = idM<m> d2 }
    let ti : int<s> = addSameI 7<s> 5<s>
    if b.V > 9.99<m> && b.V < 10.01<m> && ti = 12<s> then
        Console.writeln "E2E_MFA_MEAS_OK"
        0
    else
        Console.writeln "E2E_MFA_MEAS_BAD"
        1
"@ 'E2E_MFA_MEAS_OK'

    RunNativeStdout 'E2E_02_GenericFramesAndAlgebraExec' @"
module E2E02
$framePrelude

algebra PGA =
    basis e1, e2, e3 : 1 (+)
    basis e0         : 1 / Length (0)

type Pose<frame 'F, measure 'U> = { Pos: Vector<'F, 'U> }

let applyT<frame 'A, frame 'B, measure 'U>
    (t: Transform<'A -> 'B>) (v: Vector<'A, 'U>) : Vector<'B, 'U> =
    Transform.apply t v

let addSym<frame 'F> (a: Symmetric<'F>) (b: Symmetric<'F>) : Symmetric<'F> =
    a + b

let idMv<algebra 'G, measure 'U> (a: Multivector<'G, 'U>) : Multivector<'G, 'U> =
    a

[<EntryPoint>]
let main (_args: array<string>) : int =
    let b2n : Transform<Body -> NED> = Transform.identity
    let vBody : Vector<Body, m> = Vector.of3 1.0<m> 2.0<m> 3.0<m>
    let vNed = applyT b2n vBody
    let p : Pose<NED, m> = { Pos = vNed }
    let s1 : Symmetric<ENU> = Symmetric.ofUpper 10.0 2.0 3.0 20.0 4.0 30.0
    let s2 : Symmetric<ENU> = Symmetric.ofUpper 1.0 0.5 1.5 2.0 0.5 3.0
    let sSum : Symmetric<ENU> = addSym s1 s2
    let s02 = Symmetric.get sSum 0 2
    let mv0 : Multivector<PGA, 1> = Multivector.scalar 4.0
    let mv1 : Multivector<PGA, 1> = idMv (mv0 + Multivector.scalar 1.0)
    let _mvCheck : Multivector<PGA, 1> = mv1
    if p.Pos.X > 0.99<m> && p.Pos.X < 1.01<m>
       && s02 > 4.49 && s02 < 4.51 then
        Console.writeln "E2E_MFA_FA_OK"
        0
    else
        Console.writeln "E2E_MFA_FA_BAD"
        1
"@ 'E2E_MFA_FA_OK'

    # =========================================================================
    # SECTION 6: ADVERSARIAL BREAKER EDGE CASES (45 PROBES)
    # =========================================================================

    # 6a. Nested generic types & compound measures
    RunPositiveCheck 'ADV_01_BoxCompound_Valid' @"
module Adv01
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let ok : Box<m/s> = { V = 10.0<m> / 2.0<s> }
"@

    RunNegativeCode 'ADV_02_BoxCompound_Mismatch' 'CCS8040' @"
module Adv02
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let bad : Box<m/s> = { V = 10.0<km> / 2.0<s> }
"@

    RunPositiveCheck 'ADV_03_PoseCompound_Valid' @"
module Adv03
$framePrelude
measure km : Length = 1000 * m
type Pose<frame 'F, measure 'U> = { Pos: Vector<'F, 'U> }
let v : Vector<ENU, km/s> = Vector.of3 1.0<km/s> 2.0<km/s> 3.0<km/s>
let ok : Pose<ENU, km/s> = { Pos = v }
"@

    RunNegativeAnyCode 'ADV_04_PoseCompound_Mismatch' @('CCS8040', 'CCS0001') @"
module Adv04
$framePrelude
measure km : Length = 1000 * m
type Pose<frame 'F, measure 'U> = { Pos: Vector<'F, 'U> }
let v : Vector<ENU, km/s> = Vector.of3 1.0<km/s> 2.0<km/s> 3.0<km/s>
let p : Pose<ENU, km/s> = { Pos = v }
let bad : Pose<ENU, m/s> = p
"@

    RunPositiveCheck 'ADV_05_BoxProdPow_Valid' @"
module Adv05
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let ok1 : Box<m * s> = { V = 2.0<m> * 3.0<s> }
let ok2 : Box<m^2>   = { V = 2.0<m> * 3.0<m> }
"@

    RunNegativeCode 'ADV_06_BoxProdPow_Mismatch' 'CCS8040' @"
module Adv06
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let bad : Box<m^2> = { V = 2.0<m> }
"@

    RunPositiveCheck 'ADV_07_NestedBox_Valid' @"
module Adv07
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
type Outer<measure 'U> = { Inner: Box<'U> }
let b : Box<m> = { V = 1.0<m> }
let ok : Outer<m> = { Inner = b }
"@

    RunNegativeAnyCode 'ADV_08_NestedBox_Mismatch' @('CCS8040', 'CCS0001') @"
module Adv08
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
type Outer<measure 'U> = { Inner: Box<'U> }
let b : Box<m> = { V = 1.0<m> }
let bad : Outer<s> = { Inner = b }
"@

    # 6b. Multi-parameter frame/transform chains
    RunPositiveCheck 'ADV_09_Chain3Transforms_Valid' @"
module Adv09
$framePrelude
let chain3<frame 'A, frame 'B, frame 'C, frame 'D>
    (t1: Transform<'A -> 'B>) (t2: Transform<'B -> 'C>) (t3: Transform<'C -> 'D>) : Transform<'A -> 'D> =
    Transform.compose t3 (Transform.compose t2 t1)
let t1 : Transform<Sensor -> Body> = Transform.identity
let t2 : Transform<Body -> NED>    = Transform.identity
let t3 : Transform<NED -> ENU>     = Transform.identity
let ok : Transform<Sensor -> ENU>  = chain3 t1 t2 t3
"@

    RunNegativeAnyCode 'ADV_10_Chain3Transforms_Mismatch' @('CCS8540', 'CCS0001') @"
module Adv10
$framePrelude
let chain3<frame 'A, frame 'B, frame 'C, frame 'D>
    (t1: Transform<'A -> 'B>) (t2: Transform<'B -> 'C>) (t3: Transform<'C -> 'D>) : Transform<'A -> 'D> =
    Transform.compose t3 (Transform.compose t2 t1)
let t1 : Transform<Sensor -> Body> = Transform.identity
let t2 : Transform<ENU -> NED>     = Transform.identity
let t3 : Transform<NED -> ENU>     = Transform.identity
let bad = chain3 t1 t2 t3
"@

    # 6c. int<m> vs int<1> vs int AND float<m> vs float<1> vs float
    RunPositiveCheck 'ADV_11_Int1_Equals_Int_Valid' @"
module Adv11
$measurePrelude
let takeI (x: int) : int = x
let ok1 : int = 5<1>
let ok2 : int<1> = 5
let ok3 : int = takeI 5<1>
"@

    RunNegativeCode 'ADV_12_IntM_Not_Int_Neg' 'CCS8040' @"
module Adv12
$measurePrelude
let bad : int = 5<m>
"@

    RunNegativeCode 'ADV_13_IntM_Not_Int1_Neg' 'CCS8040' @"
module Adv13
$measurePrelude
let bad : int<1> = 5<m>
"@

    RunPositiveCheck 'ADV_14_Float1_Equals_Float_Valid' @"
module Adv14
$measurePrelude
let takeF (x: float) : float = x
let ok1 : float = 5.0<1>
let ok2 : float<1> = 5.0
let ok3 : float = takeF 5.0<1>
"@

    RunNegativeCode 'ADV_15_FloatM_Not_Float_Neg' 'CCS8040' @"
module Adv15
$measurePrelude
let bad : float = 5.0<m>
"@

    RunNegativeCode 'ADV_16_FloatM_Not_Float1_Neg' 'CCS8040' @"
module Adv16
$measurePrelude
let bad : float<1> = 5.0<m>
"@

    # 6d. Generic records holding Multivector<'G, 'U> or Signal<'A, 'S, 'V>
    RunPositiveCheck 'ADV_17_GenericRecMultivector_Valid' @"
module Adv17
$algebraPrelude
type State<algebra 'G, measure 'U> = { Mv: Multivector<'G, 'U> }
let mv0 : Multivector<PGA, m> = Multivector.scalar 1.0<m>
let ok : State<PGA, m> = { Mv = mv0 }
"@

    RunNegativeAnyCode 'ADV_18_GenericRecMultivector_AlgMismatch' @('CCS8540', 'CCS0001') @"
module Adv18
$algebraPrelude
type State<algebra 'G, measure 'U> = { Mv: Multivector<'G, 'U> }
let mv0 : Multivector<PGA, m> = Multivector.scalar 1.0<m>
let s : State<PGA, m> = { Mv = mv0 }
let bad : State<STA, m> = s
"@

    RunNegativeAnyCode 'ADV_19_GenericRecMultivector_MeasMismatch' @('CCS8040', 'CCS8540', 'CCS0001') @"
module Adv19
$algebraPrelude
type State<algebra 'G, measure 'U> = { Mv: Multivector<'G, 'U> }
let mv0 : Multivector<PGA, m> = Multivector.scalar 1.0<m>
let s : State<PGA, m> = { Mv = mv0 }
let bad : State<PGA, s> = s
"@

    RunPositiveCheck 'ADV_20_GenericRecSignal_Valid' @"
module Adv20
$measurePrelude
axis TimeA : Time
axis FreqA : Time
type Track<axis 'A, measure 'S, measure 'V> = { Sig: Signal<'A, 'S, 'V> }
let s0 : Signal<TimeA, s, m> = Signal.of4 1.0<s> 1.0<m> 2.0<m> 3.0<m> 4.0<m>
let ok : Track<TimeA, s, m> = { Sig = s0 }
"@

    RunNegativeAnyCode 'ADV_21_GenericRecSignal_AxisMismatch' @('CCS8560', 'CCS0001') @"
module Adv21
$measurePrelude
axis TimeA : Time
axis FreqA : Time
type Track<axis 'A, measure 'S, measure 'V> = { Sig: Signal<'A, 'S, 'V> }
let s0 : Signal<TimeA, s, m> = Signal.of4 1.0<s> 1.0<m> 2.0<m> 3.0<m> 4.0<m>
let t0 : Track<TimeA, s, m> = { Sig = s0 }
let bad : Track<FreqA, s, m> = t0
"@

    # 6e. Explicit compound type args & reversed-order compound measures
    RunNegativeCode 'ADV_22_ExplicitCompoundMismatch' 'CCS8040' @"
module Adv22
$measurePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let bad = idM<m/s> 1.0<m>
"@

    RunPositiveCheck 'ADV_23_ExplicitCompoundValid' @"
module Adv23
$measurePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let ok : float<m/s> = idM<m/s> (10.0<m> / 2.0<s>)
"@

    RunPositiveCheck 'ADV_24_ReversedCompound_Valid' @"
module Adv24
$measurePrelude
let checkRev<measure 'L, measure 'T> (v: float<'L / 'T>) (d: float<'L>) (t: float<'T>) : float<'L> =
    d + v * t
let ok : float<m> = checkRev (2.0<m/s>) 10.0<m> 5.0<s>
"@

    RunNegativeCode 'ADV_25_ReversedCompound_Mismatch' 'CCS8040' @"
module Adv25
$measurePrelude
let checkRev<measure 'L, measure 'T> (v: float<'L / 'T>) (d: float<'L>) (t: float<'T>) : float<'L> =
    d + v * t
let bad = checkRev (2.0<km/s>) 10.0<m> 5.0<s>
"@

    RunPositiveCheck 'ADV_26_CompoundPowSolve_Valid' @"
module Adv26
$measurePrelude
let sq<measure 'U> (a: float<'U^2>) (b: float<'U>) : float<'U^2> = a + b * b
let ok : float<m^2> = sq 4.0<m^2> 2.0<m>
"@

    RunNegativeCode 'ADV_27_CompoundPowSolve_Mismatch' 'CCS8040' @"
module Adv27
$measurePrelude
let sq<measure 'U> (a: float<'U^2>) (b: float<'U>) : float<'U^2> = a + b * b
let bad = sq 4.0<m^2> 2.0<s>
"@

    # 6f. Polymorphic 'T passthrough (Option map, id, tuple, record field)
    RunPositiveCheck 'ADV_28_OptionMap_Measure_Valid' @"
module Adv28
$measurePrelude
let optMap<'A, 'B> (f: 'A -> 'B) (o: Option<'A>) : Option<'B> =
    match o with
    | Some x -> Some (f x)
    | None -> None
let o : Option<float<m>> = Some 2.0<m>
let ok : Option<float<m>> = optMap (fun (x: float<m>) -> x + 1.0<m>) o
"@

    RunNegativeAnyCode 'ADV_29_OptionMap_Measure_Mismatch' @('CCS8040', 'CCS0001') @"
module Adv29
$measurePrelude
let optMap<'A, 'B> (f: 'A -> 'B) (o: Option<'A>) : Option<'B> =
    match o with
    | Some x -> Some (f x)
    | None -> None
let o : Option<float<m>> = Some 2.0<m>
let bad : Option<float<s>> = optMap (fun (x: float<m>) -> x + 1.0<m>) o
"@

    RunNegativeAnyCode 'ADV_30_Tuple_Measure_Mismatch' @('CCS8040', 'CCS0001') @"
module Adv30
$measurePrelude
let bad : float<m> * float<s> = (1.0<m>, 2.0<m>)
"@

    RunNegativeAnyCode 'ADV_31_Tuple_ThroughPolyId_Mismatch' @('CCS8040', 'CCS0001') @"
module Adv31
$measurePrelude
let id<'T> (x: 'T) : 'T = x
let bad : float<m> * float<s> = id (1.0<m>, 2.0<m>)
"@

    RunNegativeAnyCode 'ADV_32_PolyId_Frame_Mismatch' @('CCS8540', 'CCS0001') @"
module Adv32
$framePrelude
let id<'T> (x: 'T) : 'T = x
let v : Vector<ENU, m> = Vector.of3 1.0<m> 2.0<m> 3.0<m>
let bad : Vector<NED, m> = id v
"@

    RunNegativeAnyCode 'ADV_33_PolyId_Multivector_Mismatch' @('CCS8540', 'CCS0001') @"
module Adv33
$algebraPrelude
let id<'T> (x: 'T) : 'T = x
let mv : Multivector<PGA, m> = Multivector.scalar 1.0<m>
let bad : Multivector<STA, m> = id mv
"@

    # 6g. Cross-sort mismatches across all sorts
    RunNegativeAnyCode 'ADV_34_SortMismatch_TypeInFrame' @('CCS8546', 'CCS8045') @"
module Adv34
$framePrelude
let bad<'F> (v: Vector<'F, m>) : Vector<'F, m> = v
"@

    RunNegativeAnyCode 'ADV_35_SortMismatch_TypeInAlgebra' @('CCS8546', 'CCS8045') @"
module Adv35
$algebraPrelude
let bad<'G> (mv: Multivector<'G, 1>) : Multivector<'G, 1> = mv
"@

    RunNegativeCode 'ADV_36_SortMismatch_FrameInMeasure' 'CCS8045' @"
module Adv36
$framePrelude
let bad<frame 'F> (x: float<'F>) : float<'F> = x
"@

    RunNegativeCode 'ADV_37_SortMismatch_MeasureInFrame' 'CCS8546' @"
module Adv37
$framePrelude
let bad<measure 'U> (v: Vector<'U, m>) : Vector<'U, m> = v
"@

    RunNegativeAnyCode 'ADV_38_SortMismatch_TypeInAxis' @('CCS8560', 'CCS8546', 'CCS8045') @"
module Adv38
$measurePrelude
let bad<'A> (s: Signal<'A, s, m>) : Signal<'A, s, m> = s
"@

    # 6h. Explicit frame type arg, dim-constrained generic record, def-site mismatches, int tuple
    RunNegativeAnyCode 'ADV_39_ExplicitFrameMismatch' @('CCS8540', 'CCS0001') @"
module Adv39
$framePrelude
let idV<frame 'F> (v: Vector<'F, m>) : Vector<'F, m> = v
let v : Vector<ENU, m> = Vector.of3 1.0<m> 2.0<m> 3.0<m>
let bad = idV<NED> v
"@

    RunPositiveCheck 'ADV_40_ExplicitFrameValid' @"
module Adv40
$framePrelude
let idV<frame 'F> (v: Vector<'F, m>) : Vector<'F, m> = v
let v : Vector<ENU, m> = Vector.of3 1.0<m> 2.0<m> 3.0<m>
let ok : Vector<ENU, m> = idV<ENU> v
"@

    RunNegativeCode 'ADV_41_DimConstraint_Box_Mismatch' 'CCS8040' @"
module Adv41
$measurePrelude
type ScaledPair<dimension 'D, measure 'U : 'D, measure 'V : 'D> = { A: float<'U>; B: float<'V> }
let bad : ScaledPair<Length, m, s> = { A = 1.0<m>; B = 2.0<s> }
"@

    RunPositiveCheck 'ADV_42_DimConstraint_Box_Valid' @"
module Adv42
$measurePrelude
type ScaledPair<dimension 'D, measure 'U : 'D, measure 'V : 'D> = { A: float<'U>; B: float<'V> }
let ok : ScaledPair<Length, m, km> = { A = 1.0<m>; B = 2.0<km> }
"@

    RunNegativeAnyCode 'ADV_43_DefSite_TensorAxisMismatch' @('CCS8562', 'CCS8560') @"
module Adv43
$measurePrelude
let bad<axis 'A, axis 'B> (a: Tensor<float<1>, ['A]>) (b: Tensor<float<1>, ['B]>) = a + b
"@

    RunNegativeAnyCode 'ADV_44_DefSite_SymmetricFrameMismatch' @('CCS8555', 'CCS8540') @"
module Adv44
$framePrelude
let bad<frame 'F, frame 'G> (a: Symmetric<'F>) (b: Symmetric<'G>) = a + b
"@

    RunNegativeAnyCode 'ADV_45_NestedTuple_IntMeasure_Mismatch' @('CCS8040', 'CCS0001') @"
module Adv45
$measurePrelude
let bad : int<m> * int<s> = (1<m>, 2<m>)
"@

    # 6i. Round-2 adversarial probes (unknown/wrong-sort explicit args, nested generic forwarding, DU, module-qual)
    RunNegativeAnyCode 'ADV_46_BoxENU_Dimless_Reject' @('CLEF3053', 'CCS8045') @"
module Adv46
$framePrelude
type Box<measure 'U> = { V: float<'U> }
let bad : Box<ENU> = { V = 1.0 }
"@

    RunNegativeAnyCode 'ADV_47_IdMENU_Dimless_Reject' @('CLEF3053', 'CCS8045') @"
module Adv47
$framePrelude
let idM<measure 'U> (x: float<'U>) : float<'U> = x
let bad = idM<ENU> 1.0
"@

    RunNegativeAnyCode 'ADV_48_BoxUnknownMeasure_Reject' @('CLEF3053', 'CCS8045') @"
module Adv48
$framePrelude
type Box<measure 'U> = { V: float<'U> }
let bad : Box<NoSuchMeasure> = { V = 1.0 }
"@

    RunNegativeAnyCode 'ADV_49_BoxPrimTypeInMeasure_Reject' @('CLEF3053', 'CCS8045') @"
module Adv49
$framePrelude
type Box<measure 'U> = { V: float<'U> }
let bad : Box<int> = { V = 1.0 }
"@

    RunNegativeCode 'ADV_50_VectorPrimTypeInFrame_Reject' 'CCS8546' @"
module Adv50
$framePrelude
let bad (v: Vector<int, m>) = v
"@

    RunNegativeCode 'ADV_51_MultivectorPrimTypeInAlg_Reject' 'CCS8546' @"
module Adv51
$algebraPrelude
let bad (mv: Multivector<int, 1>) = mv
"@

    RunPositiveCheck 'ADV_52_NestedGenForward_Valid' @"
module Adv52
$measurePrelude
let f<measure 'U> (x: float<'U>) : float<'U> = x
let g<measure 'U> (x: float<'U>) : float<'U> = f x
let ok : float<m> = g 1.0<m>
"@

    RunNegativeCode 'ADV_53_NestedGenForward_Mismatch' 'CCS8040' @"
module Adv53
$measurePrelude
let f<measure 'U> (x: float<'U>) : float<'U> = x
let g<measure 'U, measure 'V> (x: float<'U>) : float<'V> = f x
"@

    RunPositiveCheck 'ADV_54_GenericDU_Measure_Valid' @"
module Adv54
$measurePrelude
type MOpt<measure 'U> = | MSome of float<'U> | MNone
let ok : MOpt<m> = MSome 1.0<m>
"@

    RunNegativeCode 'ADV_55_GenericDU_Measure_Mismatch' 'CCS8040' @"
module Adv55
$measurePrelude
type MOpt<measure 'U> = | MSome of float<'U> | MNone
let bad : MOpt<m> = MSome 1.0<s>
"@

    RunPositiveCheck 'ADV_56_ModQualExplicit_Valid' @"
module Adv56
$measurePrelude
module H =
    let idM<measure 'U> (x: float<'U>) : float<'U> = x
let ok : float<m> = H.idM<m> 1.0<m>
"@

    RunNegativeCode 'ADV_57_ModQualExplicit_Mismatch' 'CCS8040' @"
module Adv57
$measurePrelude
module H =
    let idM<measure 'U> (x: float<'U>) : float<'U> = x
let bad = H.idM<m> 1.0<s>
"@

    RunPositiveCheck 'ADV_58_SameTagBasis_Valid' @"
module Adv58
$framePrelude
type Tag<basis 'B> = { Val: float }
let sameTag<basis 'B> (a: Tag<'B>) (b: Tag<'B>) : Tag<'B> = a
let t1 : Tag<North> = { Val = 1.0 }
let t2 : Tag<North> = { Val = 2.0 }
let ok : Tag<North> = sameTag t1 t2
"@

    RunNegativeAnyCode 'ADV_59_SameTagBasis_Mismatch' @('CCS8540', 'CCS8546', 'CCS0001') @"
module Adv59
$framePrelude
type Tag<basis 'B> = { Val: float }
let sameTag<basis 'B> (a: Tag<'B>) (b: Tag<'B>) : Tag<'B> = a
let t1 : Tag<North> = { Val = 1.0 }
let t2 : Tag<East>  = { Val = 2.0 }
let bad = sameTag t1 t2
"@

    RunNegativeCode 'ADV_60_DefSite_IntMeasureMismatch' 'CCS8040' @"
module Adv60
$measurePrelude
let bad<measure 'U, measure 'V> (a: int<'U>) (b: int<'V>) = a + b
"@

    # =========================================================================
    # ADVERSARIAL REVIEW ROUND 3 (BRK_01 .. BRK_34):
    #   - Multivector + float<'U> bidirectional refinement, compound measures, & dim bounds
    #   - Generic Record/DU compound ('L/'T) & product ('U*'V) measure unification (no ret annot)
    #   - Sort-qualified Type Abbreviations (measure, frame)
    #   - Compound dimension-variable bounds ('D1 / 'D2)
    #   - Implicit measure typars (UoM-10 accept + mismatch/def-site rejection)
    #   - Measure.convert<'V> definition-site dimension enforcement
    #   - Disjoint witness measure lanes (>16 measure params, >48 base measures, concrete u48->u49)
    #   - Generic measure + open-tail Tensor specialization
    #   - Multi-file cross-module .fidproj generic enforcement
    # =========================================================================

    RunPositiveCheck 'BRK_01_MvFloatThenMv_Valid' @"
module Brk01
$algebraPrelude
let scaleMv2<algebra 'G, measure 'U> (x: float<'U>) (mv: Multivector<'G, 'U>) : Multivector<'G, 'U> = mv
let test (mv: Multivector<PGA, m>) : Multivector<PGA, m> = scaleMv2 1.0<m> mv
"@

    RunPositiveCheck 'BRK_02_MvPlusFloat_NoRet_Valid' @"
module Brk02
$algebraPrelude
let scaleMv<algebra 'G, measure 'U> (mv: Multivector<'G, 'U>) (x: float<'U>) = x
let test (mv: Multivector<PGA, m>) = scaleMv mv 1.0<m>
"@

    RunNegativeAnyCode 'BRK_03_MvPlusFloat_NoRet_Mismatch' @('CCS8040','CCS0001') @"
module Brk03
$algebraPrelude
let scaleMv<algebra 'G, measure 'U> (mv: Multivector<'G, 'U>) (x: float<'U>) = x
let test (mv: Multivector<PGA, m>) = scaleMv mv 1.0<s>
"@

    RunPositiveCheck 'BRK_04_MvCompound_NoRet_Valid' @"
module Brk04
$algebraPrelude
let mvRate<algebra 'G, measure 'L, measure 'T> (mv: Multivector<'G, 'L / 'T>) (t: float<'T>) = t
let test (mv: Multivector<PGA, m / s>) = mvRate mv 2.0<s>
"@

    RunNegativeAnyCode 'BRK_05_MvCompound_NoRet_Mismatch' @('CCS8040','CCS0001') @"
module Brk05
$algebraPrelude
let mvRate<algebra 'G, measure 'L, measure 'T> (mv: Multivector<'G, 'L / 'T>) (t: float<'T>) (d: float<'L>) = d
let test (mv: Multivector<PGA, m / s>) = mvRate mv 2.0<s> 1.0<s>
"@

    RunNegativeCode 'BRK_06_DimConstraint_MvFirst_Mismatch' 'CCS8040' @"
module Brk06
$algebraPrelude
let badDimMv<dimension 'D, measure 'U : 'D, measure 'V : 'D, algebra 'G> (mv: Multivector<'G, 'U>) (x: float<'V>) : float<'V> = x
let test (mv: Multivector<PGA, m>) : float<s> = badDimMv mv 1.0<s>
"@

    RunPositiveCheck 'BRK_07_DimConstraint_MvFirst_Valid' @"
module Brk07
$algebraPrelude
measure km : Length = 1000 * m
let okDimMv<dimension 'D, measure 'U : 'D, measure 'V : 'D, algebra 'G> (mv: Multivector<'G, 'U>) (x: float<'V>) : float<'V> = x
let test (mv: Multivector<PGA, m>) : float<km> = okDimMv mv 1.0<km>
"@

    RunPositiveCheck 'BRK_08_BoxCompound_NoRet_Valid' @"
module Brk08
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let unboxRate<measure 'L, measure 'T> (b: Box<'L / 'T>) (t: float<'T>) = b.V * t
let test (b: Box<m / s>) = unboxRate b 2.0<s>
"@

    RunNegativeAnyCode 'BRK_09_BoxCompound_NoRet_Mismatch' @('CCS8040','CCS0001') @"
module Brk09
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let unboxRate<measure 'L, measure 'T> (b: Box<'L / 'T>) (t: float<'T>) (d: float<'L>) = b.V * t + d
let test (b: Box<m / s>) = unboxRate b 2.0<s> 1.0<km>
"@

    RunPositiveCheck 'BRK_10_BoxMul_NoRet_Valid' @"
module Brk10
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let unboxProd<measure 'U, measure 'V> (b: Box<'U * 'V>) (x: float<'U>) =
    require (x > 0.0<'U>)
    b.V / x
let test (b: Box<m * s>) = unboxProd b 2.0<m>
"@

    RunNegativeAnyCode 'BRK_11_BoxMul_NoRet_Mismatch' @('CCS8040','CCS0001') @"
module Brk11
$measurePrelude
type Box<measure 'U> = { V: float<'U> }
let unboxProd<measure 'U, measure 'V> (b: Box<'U * 'V>) (x: float<'U>) (y: float<'V>) =
    require (x > 0.0<'U>)
    b.V / x + y
let test (b: Box<m * s>) = unboxProd b 2.0<m> 1.0<m>
"@

    RunPositiveCheck 'BRK_12_AbbrevMeasure_Valid' @"
module Brk12
$measurePrelude
type SpeedOf<measure 'L, measure 'T> = float<'L / 'T>
let f<measure 'L, measure 'T> (v: SpeedOf<'L, 'T>) (t: float<'T>) : float<'L> = v * t
let test () : float<m> = f 5.0<m / s> 2.0<s>
"@

    RunPositiveCheck 'BRK_13_AbbrevMeasure_NoRet_Valid' @"
module Brk13
$measurePrelude
type SpeedOf<measure 'L, measure 'T> = float<'L / 'T>
let f<measure 'L, measure 'T> (v: SpeedOf<'L, 'T>) (t: float<'T>) = v * t
let test () = f 5.0<m / s> 2.0<s>
"@

    RunNegativeCode 'BRK_14_AbbrevMeasure_Mismatch' 'CCS8040' @"
module Brk14
$measurePrelude
type SpeedOf<measure 'L, measure 'T> = float<'L / 'T>
let f<measure 'L, measure 'T> (v: SpeedOf<'L, 'T>) (t: float<'T>) : float<'L> = v * t
let test () : float<km> = f 5.0<m / s> 2.0<s>
"@

    RunPositiveCheck 'BRK_15_AbbrevFrame_Valid' @"
module Brk15
$framePrelude
type PosVec<frame 'F> = Vector<'F, m>
let f<frame 'F> (v: PosVec<'F>) : PosVec<'F> = v
let test (v: Vector<ENU, m>) : Vector<ENU, m> = f v
"@

    RunNegativeAnyCode 'BRK_16_AbbrevFrame_Mismatch' @('CCS8540','CCS0001') @"
module Brk16
$framePrelude
type PosVec<frame 'F> = Vector<'F, m>
let f<frame 'F> (v: PosVec<'F>) : PosVec<'F> = v
let test (v: Vector<ENU, m>) : Vector<NED, m> = f v
"@

    RunNegativeCode 'BRK_17_CompoundDimBound_Mismatch' 'CCS8040' @"
module Brk17
$measurePrelude
let bad<dimension 'D1, dimension 'D2, measure 'U : 'D1, measure 'V : 'D2, measure 'W : 'D1 / 'D2> (a: float<'U>) (b: float<'V>) (c: float<'W>) : float<'U> = a
let test () = bad 1.0<m> 2.0<s> 3.0<m*s>
"@

    RunPositiveCheck 'BRK_18_CompoundDimBound_Valid' @"
module Brk18
$measurePrelude
let ok<dimension 'D1, dimension 'D2, measure 'U : 'D1, measure 'V : 'D2, measure 'W : 'D1 / 'D2> (a: float<'U>) (b: float<'V>) (c: float<'W>) : float<'U> = a
let test () : float<m> = ok 1.0<m> 2.0<s> 3.0<km/s>
"@

    RunPositiveCheck 'BRK_19_ImplicitMeasure_Valid' @"
module Brk19
$measurePrelude
let id (x: float<'u>) = x
let a : float<m> = id 1.0<m>
let b : float<s> = id 1.0<s>
"@

    RunNegativeCode 'BRK_20_ImplicitMeasure_IdMismatch' 'CCS8040' @"
module Brk20
$measurePrelude
let id (x: float<'u>) = x
let bad : float<s> = id 1.0<m>
"@

    RunNegativeCode 'BRK_21_ImplicitMeasure_AddMismatch' 'CCS8040' @"
module Brk21
$measurePrelude
let addSameImplicit (a: float<'U>) (b: float<'U>) = a + b
let bad () = addSameImplicit 1.0<m> 2.0<s>
"@

    RunNegativeCode 'BRK_22_ImplicitMeasure_DefSiteMismatch' 'CCS8040' @"
module Brk22
$measurePrelude
let badImplicit (a: float<'U>) (b: float<'V>) = a + b
"@

    RunNegativeCode 'BRK_23_MeasureConvert_DefSite_Unbounded' 'CCS8040' @"
module Brk23
$measurePrelude
let badConv<measure 'U, measure 'V> (x: float<'U>) : float<'V> = Measure.convert<'V> x
"@

    RunNegativeCode 'BRK_24_MeasureConvert_DefSite_DiffDimVars' 'CCS8040' @"
module Brk24
$measurePrelude
let badConv<dimension 'D1, dimension 'D2, measure 'U : 'D1, measure 'V : 'D2> (x: float<'U>) : float<'V> = Measure.convert<'V> x
"@

    RunNegativeCode 'BRK_25_MeasureConvert_DefSite_DiffConcreteDims' 'CCS8040' @"
module Brk25
$measurePrelude
let badConv<measure 'U : Length, measure 'V : Time> (x: float<'U>) : float<'V> = Measure.convert<'V> x
"@

    RunPositiveCheck 'BRK_26_MeasureConvert_DefSite_SameDimVar_Valid' @"
module Brk26
$measurePrelude
let okConv<dimension 'D, measure 'U : 'D, measure 'V : 'D> (x: float<'U>) : float<'V> = Measure.convert<'V> x
let test () : float<m> = okConv 2.0<km>
"@

    RunPositiveCheck 'BRK_27_MeasureConvert_DefSite_ConcreteSameDim_Valid' @"
module Brk27
$measurePrelude
let okConv<measure 'U : Length> (x: float<'U>) : float<m> = Measure.convert<m> x
let test () : float<m> = okConv 2.0<km>
"@

    RunNegativeCode 'BRK_28_17MeasureParams_NoWitnessCollision' 'CCS8040' @"
module Brk28
$measurePrelude
let bad17<measure 'U0, measure 'U1, measure 'U2, measure 'U3, measure 'U4, measure 'U5, measure 'U6, measure 'U7, measure 'U8, measure 'U9, measure 'U10, measure 'U11, measure 'U12, measure 'U13, measure 'U14, measure 'U15, measure 'U16>
    (a0: float<'U0>) (a16: float<'U16>) : float<'U0> = a0 + a16
"@

    $manyMeas = ""
    for ($mi = 0; $mi -lt 55; $mi++) { $manyMeas += "measure u$mi`n" }

    RunNegativeCode 'BRK_29_55BaseMeasures_NoWitnessCollision' 'CCS8040' @"
module Brk29
$manyMeas
let bad<measure 'U0, measure 'U1, measure 'U2, measure 'U3, measure 'U4, measure 'U5, measure 'U6, measure 'U7, measure 'U8, measure 'U9, measure 'U10, measure 'U11, measure 'U12, measure 'U13, measure 'U14, measure 'U15>
    (a15: float<'U15>) (b: float<u48>) : float<'U15> = a15 + b
"@

    RunNegativeCode 'BRK_30_ConcreteConvert_u48_to_u49_Reject' 'CCS8040' @"
module Brk30
$manyMeas
let bad (x: float<u48>) : float<u49> = Measure.convert<u49> x
"@

    RunPositiveCheck 'BRK_31_TensorTail_GenericMeasure_Valid' @"
module Brk31
$measurePrelude
axis Batch : 4
axis Hidden : 8
let addTailM<measure 'U> (a: Tensor<float<'U>, [Batch; ..'Rest]>) (b: Tensor<float<'U>, [Batch; ..'Rest]>) : Tensor<float<'U>, [Batch; ..'Rest]> = a + b
let test (a: Tensor<float<m>, [Batch; Hidden]>) (b: Tensor<float<m>, [Batch; Hidden]>) : Tensor<float<m>, [Batch; Hidden]> = addTailM a b
"@

    RunNegativeAnyCode 'BRK_32_TensorTail_GenericMeasure_Mismatch' @('CCS8040','CCS8560') @"
module Brk32
$measurePrelude
axis Batch : 4
axis Hidden : 8
let addTailM<measure 'U> (a: Tensor<float<'U>, [Batch; ..'Rest]>) (b: Tensor<float<'U>, [Batch; ..'Rest]>) : Tensor<float<'U>, [Batch; ..'Rest]> = a + b
let test (a: Tensor<float<m>, [Batch; Hidden]>) (b: Tensor<float<s>, [Batch; Hidden]>) = addTailM a b
"@

    # Cross-module .fidproj positive & negative checks (BRK_33, BRK_34)
    $cmDir = Join-Path $work 'CrossMod'
    New-Item -ItemType Directory -Path $cmDir -Force | Out-Null
    $cmProj = Join-Path $cmDir 'CrossMod.fidproj'
    [IO.File]::WriteAllText($cmProj, @'
[package]
name = "CrossMod"
version = "0.1.0"

[compilation]
target = "library"

[build]
output_kind = "library"
sources = [
    "ModA.clef",
    "ModB.clef"
]
'@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText((Join-Path $cmDir 'ModA.clef'), @'
module ModA

dimension Length
dimension Time
measure m : Length
measure km : Length = 1000 * m
measure s : Time

basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)

algebra PGA =
    basis e1, e2, e3 : 1 (+)
    basis e0         : 1 / Length (0)
algebra STA =
    basis t          : Time (+)
    basis sx, sy, sz : Length (-)

axis Batch : 4
axis Hidden : 8

type Box<measure 'U> = { V: float<'U> }
type Pose<frame 'F, measure 'U> = { Pos: Vector<'F, 'U> }

let addSame<measure 'U> (a: float<'U>) (b: float<'U>) : float<'U> = a + b
let sameDim<dimension 'D, measure 'U : 'D, measure 'V : 'D> (a: float<'U>) (b: float<'V>) : float<'U> = a
let idVec<frame 'F, measure 'U> (v: Vector<'F, 'U>) : Vector<'F, 'U> = v
let idMv<algebra 'G, measure 'U> (mv: Multivector<'G, 'U>) : Multivector<'G, 'U> = mv
let idTen<axis 'A, axis 'B> (t: Tensor<float<1>, ['A; 'B]>) : Tensor<float<1>, ['A; 'B]> = t
'@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText((Join-Path $cmDir 'ModB.clef'), @'
module ModB
open ModA

let okMeas () : float<m> = ModA.addSame 1.0<m> 2.0<m>
let okDim () : float<m> = ModA.sameDim 1.0<m> 2.0<km>
let okBox () : Box<m> = { V = 1.0<m> }
let okVec (v: Vector<ENU, m>) : Vector<ENU, m> = ModA.idVec v
let okMv (mv: Multivector<PGA, m>) : Multivector<PGA, m> = ModA.idMv mv
let okTen (t: Tensor<float<1>, [Batch; Hidden]>) : Tensor<float<1>, [Batch; Hidden]> = ModA.idTen t
let okPose (v: Vector<ENU, m>) : Pose<ENU, m> = { Pos = v }
'@, [Text.UTF8Encoding]::new($false))
    $cmResOk = CheckJson $cmProj
    $cmErrsOk = @($cmResOk.diagnostics | Where-Object { $_.severity -eq 'error' })
    Record 'BRK_33_CrossMod_Fidproj_Valid' ($cmResOk.ok -and $cmErrsOk.Count -eq 0) (Codes $cmResOk)

    [IO.File]::WriteAllText((Join-Path $cmDir 'ModB.clef'), @'
module ModB
open ModA

let badDim () = ModA.sameDim 1.0<m> 2.0<s>
'@, [Text.UTF8Encoding]::new($false))
    $cmResBad = CheckJson $cmProj
    $cmErrsBad = @($cmResBad.diagnostics | Where-Object { $_.severity -eq 'error' })
    $cmHas8040 = @($cmErrsBad | Where-Object { $_.code -ceq 'CCS8040' }).Count -gt 0
    $cmHasOther = @($cmErrsBad | Where-Object { $_.code -cne 'CCS8040' }).Count -gt 0
    Record 'BRK_34_CrossMod_Fidproj_SameDimMismatch' ((!$cmResBad.ok) -and $cmHas8040 -and (!$cmHasOther)) "expected CCS8040, got $(Codes $cmResBad)"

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
