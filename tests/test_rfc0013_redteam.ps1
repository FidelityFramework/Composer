param(
    [string]$ClefExe = 'C:\wk\ClefWorkspace-rfc0011\Composer\.artifacts\clef.exe'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$tempParent = (Get-Item ([IO.Path]::GetTempPath())).FullName.TrimEnd('\', '/')
$work = New-Item -ItemType Directory -Path (Join-Path $tempParent ("clef_rfc0013_rt_" + [guid]::NewGuid().ToString('N')))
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

function RunMlirAudit([string]$name, [string]$src, [bool]$forbidFlops) {
    $file = Join-Path $work "$name.clef"
    $mlir = Join-Path $work "$name.mlir"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --emit-ir --no-cache -o $mlir 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $mlir)) {
        Record $name $false "emit-ir failed (rc=$LASTEXITCODE)"
        return
    }
    $ir = [IO.File]::ReadAllText($mlir)
    $badCast = ($ir -match 'unrealized_conversion_cast|__do_-1')
    $badFlops = $forbidFlops -and ($ir -match 'arith\.mulf|arith\.addf|arith\.divf')
    Record $name ((-not $badCast) -and (-not $badFlops)) "badCast=$badCast badFlops=$badFlops"
}

try {
    # RT13_01: Reorient Symmetric<ENU> -> Symmetric<NED> exact signs (P S P^T)
    # ENU=(East,North,Up), NED=(North,East,-Up):
    # (0,0)->S11=20, (0,1)->S01=2, (0,2)->-S12=-4, (1,1)->S00=10, (1,2)->-S02=-3, (2,2)->+S22=30
    RunNativeStdout 'RT13_01_ReorientSymmetricExactSignsExec' @'
module Rt1301
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let s : Symmetric<ENU> = Symmetric.ofUpper 10.0 2.0 3.0 20.0 4.0 30.0
    let r : Symmetric<NED> = Frame.reorient<NED> s
    let r00 = Symmetric.get r 0 0
    let r01 = Symmetric.get r 0 1
    let r02 = Symmetric.get r 0 2
    let r20 = Symmetric.get r 2 0
    let r11 = Symmetric.get r 1 1
    let r12 = Symmetric.get r 1 2
    let r22 = Symmetric.get r 2 2
    if r00 = 20.0 && r01 = 2.0 && r02 = (-4.0) && r20 = (-4.0) && r11 = 10.0 && r12 = (-3.0) && r22 = 30.0 then
        Console.writeln "RT13_REORIENT_OK"
        0
    else
        Console.writeln "RT13_REORIENT_BAD"
        1
'@ 'RT13_REORIENT_OK'

    # RT13_02: Antisymmetric diagonal=0 and off-diagonal sign flip + transpose negation
    RunNativeStdout 'RT13_02_AntisymmetricZeroDiagAndSignFlipExec' @'
module Rt1302
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let a : Antisymmetric<ENU> = Antisymmetric.ofStrictUpper 2.0 (-3.0) 5.0
    let t : Antisymmetric<ENU> = Matrix.transpose a
    let a00 = Antisymmetric.get a 0 0
    let a01 = Antisymmetric.get a 0 1
    let a10 = Antisymmetric.get a 1 0
    let a02 = Antisymmetric.get a 0 2
    let a20 = Antisymmetric.get a 2 0
    let t01 = Antisymmetric.get t 0 1
    let t20 = Antisymmetric.get t 2 0
    if a00 = 0.0 && a01 = 2.0 && a10 = (-2.0) && a02 = (-3.0) && a20 = 3.0 && t01 = (-2.0) && t20 = (-3.0) then
        Console.writeln "RT13_ANTI_OK"
        0
    else
        Console.writeln "RT13_ANTI_BAD"
        1
'@ 'RT13_ANTI_OK'

    # RT13_03: Symmetric * Symmetric is NOT Symmetric -> CCS8550
    RunNegativeCode 'RT13_03_SymMulSymNotSymmetric' 'CCS8550' @'
module Rt1303
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (a: Symmetric<ENU>) (b: Symmetric<ENU>) : Symmetric<ENU> = a * b
'@

    # RT13_04: UpperTriangular + LowerTriangular is NOT Symmetric -> CCS8550
    RunNegativeCode 'RT13_04_UpperPlusLowerNotSymmetric' 'CCS8550' @'
module Rt1304
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (u: UpperTriangular<ENU>) (l: LowerTriangular<ENU>) : Symmetric<ENU> = u + l
'@

    # RT13_05: UpperTriangular + LowerTriangular is NOT UpperTriangular -> CCS8550
    RunNegativeCode 'RT13_05_UpperPlusLowerNotUpper' 'CCS8550' @'
module Rt1305
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (u: UpperTriangular<ENU>) (l: LowerTriangular<ENU>) : UpperTriangular<ENU> = u + l
'@

    # RT13_06: Diagonal is NOT Antisymmetric -> CCS8550
    RunNegativeCode 'RT13_06_DiagNotAntisymmetric' 'CCS8550' @'
module Rt1306
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (d: Diagonal<ENU>) : Antisymmetric<ENU> = d
'@

    # RT13_07: Diagonal + Antisymmetric is NOT Symmetric -> CCS8550
    RunNegativeCode 'RT13_07_DiagPlusAntiNotSymmetric' 'CCS8550' @'
module Rt1307
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (d: Diagonal<ENU>) (a: Antisymmetric<ENU>) : Symmetric<ENU> = d + a
'@

    # RT13_08: UpperTriangular transpose -> LowerTriangular zero-FLOP MLIR
    RunMlirAudit 'RT13_08_UpperTransposeLowerZeroFlop' @'
module Rt1308
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let u2l (u: UpperTriangular<ENU>) : LowerTriangular<ENU> = Matrix.transpose u
'@ $true

    # RT13_09: UpperTriangular transpose -> LowerTriangular exact values
    RunNativeStdout 'RT13_09_UpperTransposeLowerExec' @'
module Rt1309
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let u : UpperTriangular<ENU> = UpperTriangular.ofUpper 1.0 2.0 3.0 4.0 5.0 6.0
    let l : LowerTriangular<ENU> = Matrix.transpose u
    let u20 = UpperTriangular.get u 2 0
    let l20 = LowerTriangular.get l 2 0
    let l02 = LowerTriangular.get l 0 2
    let l11 = LowerTriangular.get l 1 1
    if u20 = 0.0 && l20 = 3.0 && l02 = 0.0 && l11 = 4.0 then
        Console.writeln "RT13_U2L_OK"
        0
    else
        Console.writeln "RT13_U2L_BAD"
        1
'@ 'RT13_U2L_OK'

    # RT13_10: Regime 1 max arity k=8 works (36 packed slots), k=9 Diagonal rejected with CCS8554
    RunNativeStdout 'RT13_10_Arity8BoundaryExec' @'
module Rt1310
dimension Length
basis b1, b2, b3, b4, b5, b6, b7, b8 : Length (+)
frame F8 = (b1, b2, b3, b4, b5, b6, b7, b8)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let s : Symmetric<F8> = Symmetric.ofDiag 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0
    let s00 = Symmetric.get s 0 0
    let s77 = Symmetric.get s 7 7
    let s07 = Symmetric.get s 0 7
    let s70 = Symmetric.get s 7 0
    if s00 = 1.0 && s77 = 8.0 && s07 = 0.0 && s70 = 0.0 then
        Console.writeln "RT13_F8_OK"
        0
    else
        Console.writeln "RT13_F8_BAD"
        1
'@ 'RT13_F8_OK'

    RunNegativeCode 'RT13_11_Arity9DiagonalRejected' 'CCS8554' @'
module Rt1311
dimension Length
basis b1, b2, b3, b4, b5, b6, b7, b8, b9 : Length (+)
frame F9 = (b1, b2, b3, b4, b5, b6, b7, b8, b9)
let bad (d: Diagonal<F9>) : Diagonal<F9> = d
'@

    # RT13_12: Double contraction: Sym:Sym counts off-diagonals twice; Diag:Anti is zero-FLOP
    RunNativeStdout 'RT13_12_DoubleContractSymSymExec' @'
module Rt1312
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    // s1 diag=(1,2,3), off=(4,5,6); s2 diag=(1,1,1), off=(1,1,1)
    // trace = 1+2+3 + 2*(4+5+6) = 6 + 30 = 36.0
    let s1 : Symmetric<ENU> = Symmetric.ofUpper 1.0 4.0 5.0 2.0 6.0 3.0
    let s2 : Symmetric<ENU> = Symmetric.ofUpper 1.0 1.0 1.0 1.0 1.0 1.0
    let c = Matrix.doubleContract s1 s2
    if c > 35.99 && c < 36.01 then
        Console.writeln "RT13_DC_OK"
        0
    else
        Console.writeln "RT13_DC_BAD"
        1
'@ 'RT13_DC_OK'

    RunMlirAudit 'RT13_13_DoubleContractDiagAntiZeroFlop' @'
module Rt1313
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let dc (d: Diagonal<ENU>) (a: Antisymmetric<ENU>) : float = Matrix.doubleContract d a
'@ $true

    # RT13_14: Widen Diagonal -> Symmetric native execution preserves diag and sets off-diag = 0
    RunNativeStdout 'RT13_14_WidenDiagToSymExec' @'
module Rt1314
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

let widen (d: Diagonal<ENU>) : Symmetric<ENU> = d

[<EntryPoint>]
let main (_args: array<string>) : int =
    let d : Diagonal<ENU> = Diagonal.of3 7.0 8.0 9.0
    let s : Symmetric<ENU> = widen d
    let s00 = Symmetric.get s 0 0
    let s01 = Symmetric.get s 0 1
    let s22 = Symmetric.get s 2 2
    if s00 = 7.0 && s01 = 0.0 && s22 = 9.0 then
        Console.writeln "RT13_WIDEN_OK"
        0
    else
        Console.writeln "RT13_WIDEN_BAD"
        1
'@ 'RT13_WIDEN_OK'

    # RT13_15: Asymmetric packed mutation on Diagonal & Antisymmetric -> CCS8553
    RunNegativeCode 'RT13_15_DiagMutationRejected' 'CCS8553' @'
module Rt1315
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (d: Diagonal<ENU>) : unit =
    d.[0, 1] <- 2.0
'@

    RunNegativeCode 'RT13_16_AntiMutationRejected' 'CCS8553' @'
module Rt1316
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (a: Antisymmetric<ENU>) : unit =
    a.[0, 1] <- 2.0
'@

    # RT13_17: Heterogeneous frame slot-order dimension mismatch -> CCS8555
    RunNegativeCode 'RT13_17_HeterogeneousSlotOrderMismatch' 'CCS8555' @'
module Rt1317
dimension Length
dimension Time
dimension Speed = Length / Time
basis px, py : Length (+)
basis vx : Speed (+)
frame A3 = (px, py, vx)
frame B3 = (px, vx, py)
let bad (a: Symmetric<A3>) (b: Symmetric<B3>) = a + b
'@

    # RT13_18: Clean MLIR (no unrealized_conversion_cast or __do_-1) on 6x6 EKF congruence
    RunMlirAudit 'RT13_18_Ekf6x6CleanMlir' @'
module Rt1318
dimension Length
dimension Time
dimension Speed = Length / Time
basis Px, Py, Pz : Length (+)
basis Vx, Vy, Vz : Speed  (+)
frame State6 = (Px, Py, Pz, Vx, Vy, Vz)

let predictCovariance (F: Matrix<State6, State6>) (P: Symmetric<State6>) (Q: Symmetric<State6>) : Symmetric<State6> =
    Matrix.congruence F P + Q
'@ $false

    # RT13_19: Non-identity F congruence (3x3 dense F = [[1,2,0],[0,1,0],[0,0,1]], P = diag(1,2,3))
    # F P F^T: (0,0) = 1*1 + 4*2 = 9, (0,1) = 2*2 = 4, (1,0) = 4, (1,1) = 2, (2,2) = 3
    RunNativeStdout 'RT13_19_NonIdentityCongruenceExactExec' @'
module Rt1319
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    // Build F = I + 2*E_01 via Matrix.ofRows / dense or gram-like check:
    // Actually test both Matrix.gram and a + Matrix.transpose a and a - Matrix.transpose a
    // plus congruence with F = 2*I (F P F^T = 4*P)
    let id : Matrix<ENU, ENU> = Matrix.identity
    let F : Matrix<ENU, ENU> = id * 2.0
    let P : Symmetric<ENU> = Symmetric.ofUpper 1.0 2.0 3.0 4.0 5.0 6.0
    let C : Symmetric<ENU> = Matrix.congruence F P
    let G : Symmetric<ENU> = Matrix.gram F
    let c00 = Symmetric.get C 0 0
    let c02 = Symmetric.get C 0 2
    let c20 = Symmetric.get C 2 0
    let g11 = Symmetric.get G 1 1
    let g01 = Symmetric.get G 0 1
    if c00 = 4.0 && c02 = 12.0 && c20 = 12.0 && g11 = 4.0 && g01 = 0.0 then
        Console.writeln "RT13_CONG_OK"
        0
    else
        Console.writeln "RT13_CONG_BAD"
        1
'@ 'RT13_CONG_OK'

    # RT13_20: Truly asymmetric F congruence distinguishing F*P*F^T from F^T*P*F
    # F = [[1, 2, 0], [0, 1, 0], [0, 0, 1]], P = diag(1, 3, 5)
    # F*P*F^T = [[13, 6, 0], [6, 3, 0], [0, 0, 5]]  (whereas F^T*P*F has (0,0)=1, (1,1)=7!)
    RunNativeStdout 'RT13_20_AsymmetricFCongruenceExactExec' @'
module Rt1320
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let u : UpperTriangular<ENU> = UpperTriangular.ofUpper 1.0 2.0 0.0 1.0 0.0 1.0
    let F : Matrix<ENU, ENU> = u
    let P : Symmetric<ENU> = Symmetric.ofDiag 1.0 3.0 5.0
    let C : Symmetric<ENU> = Matrix.congruence F P
    let c00 = Symmetric.get C 0 0
    let c01 = Symmetric.get C 0 1
    let c10 = Symmetric.get C 1 0
    let c11 = Symmetric.get C 1 1
    let c22 = Symmetric.get C 2 2
    if c00 = 13.0 && c01 = 6.0 && c10 = 6.0 && c11 = 3.0 && c22 = 5.0 then
        Console.writeln "RT13_ASYMF_OK"
        0
    else
        Console.writeln "RT13_ASYMF_BAD"
        1
'@ 'RT13_ASYMF_OK'

    # RT13_21: Reorient Antisymmetric<ENU> -> Antisymmetric<NED> exact signs including slot mirror!
    # A01=2, A02=3, A12=5; NED=(North,East,-Up) -> perm=[1,0,2], sign=[+1,+1,-1]
    # (P A P^T)_01 = A_10 = -2, _02 = -A_12 = -5, _12 = -A_02 = -3
    RunNativeStdout 'RT13_21_ReorientAntisymmetricExactSignsExec' @'
module Rt1321
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
frame NED = (North, East, -Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let a : Antisymmetric<ENU> = Antisymmetric.ofStrictUpper 2.0 3.0 5.0
    let r : Antisymmetric<NED> = Frame.reorient<NED> a
    let r01 = Antisymmetric.get r 0 1
    let r10 = Antisymmetric.get r 1 0
    let r02 = Antisymmetric.get r 0 2
    let r12 = Antisymmetric.get r 1 2
    let r00 = Antisymmetric.get r 0 0
    if r00 = 0.0 && r01 = (-2.0) && r10 = 2.0 && r02 = (-5.0) && r12 = (-3.0) then
        Console.writeln "RT13_REORIENT_ANTI_OK"
        0
    else
        Console.writeln "RT13_REORIENT_ANTI_BAD"
        1
'@ 'RT13_REORIENT_ANTI_OK'

    # RT13_22: Reversed operand order `Matrix.transpose a + a` and `a - Matrix.transpose a` exact values
    RunNativeStdout 'RT13_22_TransposeSymmetrizeReversedOrderExec' @'
module Rt1322
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let u : UpperTriangular<ENU> = UpperTriangular.ofUpper 1.0 4.0 6.0 2.0 8.0 3.0
    let a : Matrix<ENU, ENU> = u
    let sym : Symmetric<ENU> = Matrix.transpose a + a
    let anti : Antisymmetric<ENU> = a - Matrix.transpose a
    let s00 = Symmetric.get sym 0 0
    let s01 = Symmetric.get sym 0 1
    let s10 = Symmetric.get sym 1 0
    let k01 = Antisymmetric.get anti 0 1
    let k10 = Antisymmetric.get anti 1 0
    if s00 = 2.0 && s01 = 4.0 && s10 = 4.0 && k01 = 4.0 && k10 = (-4.0) then
        Console.writeln "RT13_SYMMETRIZE_OK"
        0
    else
        Console.writeln "RT13_SYMMETRIZE_BAD"
        1
'@ 'RT13_SYMMETRIZE_OK'

    # RT13_23: UpperTriangular * UpperTriangular -> UpperTriangular exact product
    RunNativeStdout 'RT13_23_UpperMulUpperExec' @'
module Rt1323
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let u1 : UpperTriangular<ENU> = UpperTriangular.ofUpper 1.0 2.0 3.0 4.0 5.0 6.0
    let u2 : UpperTriangular<ENU> = UpperTriangular.ofUpper 2.0 1.0 0.0 3.0 1.0 2.0
    let p : UpperTriangular<ENU> = u1 * u2
    // p00 = 2, p01 = 1*1 + 2*3 = 7, p02 = 1*0 + 2*1 + 3*2 = 8, p11 = 12, p12 = 4*1 + 5*2 = 14, p22 = 12
    let p00 = UpperTriangular.get p 0 0
    let p01 = UpperTriangular.get p 0 1
    let p02 = UpperTriangular.get p 0 2
    let p10 = UpperTriangular.get p 1 0
    let p12 = UpperTriangular.get p 1 2
    if p00 = 2.0 && p01 = 7.0 && p02 = 8.0 && p10 = 0.0 && p12 = 14.0 then
        Console.writeln "RT13_UMUL_OK"
        0
    else
        Console.writeln "RT13_UMUL_BAD"
        1
'@ 'RT13_UMUL_OK'

    # RT13_24: Out-of-bounds literal index on Symmetric.get -> CCS8551 (fail closed, no crash)
    RunNegativeCode 'RT13_24_OutOfBoundsLiteralIndex' 'CCS8551' @'
module Rt1324
dimension Length
basis North, East, Up : Length (+)
frame ENU = (East, North, Up)
let bad (s: Symmetric<ENU>) : float = Symmetric.get s 0 3
'@

    $pass = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    Write-Host "`nRed-Team Summary: $pass/$total PASS ($($total - $pass) lifted)"
    if ($pass -ne $total) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
