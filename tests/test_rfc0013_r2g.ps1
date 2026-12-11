param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-rfc0011\Composer\.artifacts\clef.exe',
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0013_" + [guid]::NewGuid().ToString('N')))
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

function RunAdvisoryCheck([string]$name, [string]$expectedInfoCode, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errs = @($res.diagnostics | Where-Object { $_.severity -eq 'error' })
    $hasAdv = @($res.diagnostics | Where-Object { $_.code -ceq $expectedInfoCode }).Count -gt 0
    Record $name ($res.ok -and $errs.Count -eq 0 -and $hasAdv) "expected advisory $expectedInfoCode, got $(Codes $res)"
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

    RunPositiveCheck 'R2G_13_01_PackedTypesDecl' @'
module R2G1301
dimension Length
dimension Time
dimension Speed = Length / Time
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

basis Px, Py, Pz : Length (+)
basis Vx, Vy, Vz : Speed  (+)
frame State6 = (Px, Py, Pz, Vx, Vy, Vz)

let acceptAll
    (s: Symmetric<ENU>)
    (d: Diagonal<ENU>)
    (u: UpperTriangular<ENU>)
    (l: LowerTriangular<ENU>)
    (a: Antisymmetric<ENU>)
    (p: Symmetric<State6>) : Symmetric<State6> = p
'@

    RunNativeStdout 'R2G_13_02_SymmetricStress6SlotsExec' @'
module R2G1302
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let s1 : Symmetric<ENU> = Symmetric.ofUpper 10.0 2.0 3.0 20.0 4.0 30.0
    let s2 : Symmetric<ENU> = Symmetric.ofUpper 1.0 0.5 1.5 2.0 0.5 3.0
    let s  : Symmetric<ENU> = (s1 + s2) * 2.0
    let a = Symmetric.get s 0 2
    let b = Symmetric.get s 2 0
    let d = Symmetric.get s 1 1
    if a = b && a > 8.99 && a < 9.01 && d > 43.99 && d < 44.01 then
        Console.writeln "RFC0013_SYM3_OK"
        0
    else
        Console.writeln "RFC0013_SYM3_BAD"
        1
'@ 'RFC0013_SYM3_OK'

    RunNativeStdout 'R2G_13_03_DiagonalInertia3SlotsExec' @'
module R2G1303
dimension Length
measure m : Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let inertia : Diagonal<ENU> = Diagonal.of3 2.0 3.0 5.0
    let v : Vector<ENU, m> = Vector.of3 4.0<m> 5.0<m> 6.0<m>
    let out : Vector<ENU, m> = Diagonal.mulVec inertia v
    let off = Diagonal.get inertia 0 2
    let d11 = Diagonal.get inertia 1 1
    if off = 0.0 && d11 = 3.0
       && out.X > 7.99<m> && out.X < 8.01<m>
       && out.Y > 14.99<m> && out.Y < 15.01<m>
       && out.Z > 29.99<m> && out.Z < 30.01<m> then
        Console.writeln "RFC0013_DIAG3_OK"
        0
    else
        Console.writeln "RFC0013_DIAG3_BAD"
        1
'@ 'RFC0013_DIAG3_OK'

    RunMlirZeroFlop 'R2G_13_04_DoubleContractSymAntiExactZeroMlir' @'
module R2G1304
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

let contractSymAnti (s: Symmetric<ENU>) (omega: Antisymmetric<ENU>) : float =
    Matrix.doubleContract s omega
'@

    RunNativeStdout 'R2G_13_05_Ekf6x6CongruenceFlagshipExec' @'
module R2G1305
dimension Length
dimension Time
dimension Speed = Length / Time
basis Px, Py, Pz : Length (+)
basis Vx, Vy, Vz : Speed  (+)
frame State6 = (Px, Py, Pz, Vx, Vy, Vz)

let predictCovariance
    (F: Matrix<State6, State6>)
    (P: Symmetric<State6>)
    (Q: Symmetric<State6>)
  : Symmetric<State6> =
    Matrix.congruence F P + Q

[<EntryPoint>]
let main (_args: array<string>) : int =
    let F : Matrix<State6, State6> = Matrix.identity
    let P : Symmetric<State6> = Symmetric.ofDiag 1.0 2.0 3.0 4.0 5.0 6.0
    let Q : Symmetric<State6> = Symmetric.ofDiag 0.5 0.5 0.5 0.5 0.5 0.5
    let Pn : Symmetric<State6> = predictCovariance F P Q
    let p00 = Symmetric.get Pn 0 0
    let p55 = Symmetric.get Pn 5 5
    let p03 = Symmetric.get Pn 0 3
    let p30 = Symmetric.get Pn 3 0
    if p03 = p30 && p03 = 0.0 && p00 > 1.49 && p00 < 1.51 && p55 > 6.49 && p55 < 6.51 then
        Console.writeln "RFC0013_EKF6_OK"
        0
    else
        Console.writeln "RFC0013_EKF6_BAD"
        1
'@ 'RFC0013_EKF6_OK'

    RunMlirZeroFlop 'R2G_13_06_SymmetricTransposeIdentityElides' @'
module R2G1306
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

let symTrans (s: Symmetric<ENU>) : Symmetric<ENU> =
    Matrix.transpose s
'@

    RunPositiveCheck 'R2G_13_06b_GramAndSymmetrizeAlgebra' @'
module R2G1306b
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

let symGram (a: Matrix<ENU, ENU>) : Symmetric<ENU> =
    Matrix.gram a

let symPart (a: Matrix<ENU, ENU>) : Symmetric<ENU> =
    a + Matrix.transpose a

let antiPart (a: Matrix<ENU, ENU>) : Antisymmetric<ENU> =
    a - Matrix.transpose a
'@

    RunMlirZeroFlop 'R2G_13_07_ReorientSymmetricZeroFlop' @'
module R2G1307
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)

let reorientStress (s: Symmetric<ENU>) : Symmetric<NED> =
    Frame.reorient<NED> s
'@

    RunAdvisoryCheck 'R2G_13_08_TighterSupportAdvisory' 'CCS8552' @'
module R2G1308
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

let widenDiagToSym (d: Diagonal<ENU>) : Symmetric<ENU> = d
'@

    # --- NEGATIVE CASES (EXACT CCS8550-CCS8555 DIAGNOSTICS) ---

    RunNegativeCode 'NEG_13_01_DenseNotSymmetric' 'CCS8550' @'
module Neg1301
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (a: Matrix<ENU, ENU>) : Symmetric<ENU> = a
'@

    RunNegativeCode 'NEG_13_02_AsymmetricPackedMutationDisallowed' 'CCS8553' @'
module Neg1302
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (s: Symmetric<ENU>) : unit =
    s.[0, 1] <- 5.0
'@

    RunNegativeCode 'NEG_13_03_StaticBasisCardinalityExceeded' 'CCS8554' @'
module Neg1303
dimension Length
basis b1, b2, b3, b4, b5, b6, b7, b8, b9 : Length (+)
frame Big9 = (b1, b2, b3, b4, b5, b6, b7, b8, b9)
let bad (s: Symmetric<Big9>) : Symmetric<Big9> = s
'@

    RunNegativeCode 'NEG_13_04_IncompatibleBasisTensorDimensions' 'CCS8555' @'
module Neg1304
dimension Length
dimension Time
basis lx, ly, lz : Length (+)
basis tx, ty, tz : Time   (+)
frame Space3 = (lx, ly, lz)
frame Time3  = (tx, ty, tz)
let bad (a: Symmetric<Space3>) (b: Symmetric<Time3>) = a + b
'@

    RunNegativeCode 'NEG_13_05_SymmetricNotDiagonal' 'CCS8550' @'
module Neg1305
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (s: Symmetric<ENU>) : Diagonal<ENU> = s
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
