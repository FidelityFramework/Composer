# Wave 4C Red-to-Green Acceptance & Adversarial Red-Team Suite
# Covers Sets 0107, 0125, 0126, 0134, 0171, 0226, 0233:
#   4C.1 Exact real constant expressions, single rounding, let literal reals, and no-value refusal (Sets 0107, 0134)
#   4C.2 Fractional measure exponents m^(1/2), sqrt on odd exponents, measured ** real constant (Sets 0125, 0126, 0134)
#   4C.3 Real representation selection, posit taper, boundary coverage (CCS8012/CCS8014), unobservable range (CLEF3067),
#        rounding policy & exact 2^k Measure.convert (Set 0171)
#   4C.4 Quire & fixed-point superaccumulator adequacy, single rounding, no silent fallback (CLEF3068) (Set 0226)
#   4C.5 Heterogeneous target sections (CPU/GPU/FPGA/NPU) & directional transfer fidelity (CLEF3064) (Set 0233)
# @spec-test: rule.real-constant.value@0107, rule.real-constant.literal-definition@0107, rule.real-constant.must-have-value@0134, rule.power.measure-exponent-has-value@0134
# @spec-test: rule.measure.same@0125, rule.measure.fraction-exponent@0125, rule.measure.exponent-denominator@0125, rule.power.measure-real-constant@0126, rule.power.measure-exact-exponent@0126
# @spec-test: rule.real-selection.minimum-error@0171, rule.real-selection.coverage-required@0171, rule.real-selection.unobservable-refused@0171, rule.real-selection.suboptimal-boundary-witness@0171, rule.rounding.unavailable-refused@0171, rule.rounding.power-of-two-convert-exact@0171
# @spec-test: rule.real-selection.posit-taper@0226, rule.exact-accumulation.adequacy-and-single-rounding@0226, rule.exact-accumulation.no-silent-fallback@0226, rule.exact-accumulation.no-unproved-reassociation@0226
# @spec-test: rule.section.per-target-context@0233, rule.transfer-fidelity.directional-exact@0233, rule.transfer-fidelity.lossy-requires-contract@0233

param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_wave4c_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
$passed = 0
$failed = 0

function Run-E2EBoth([string]$name, [string]$code, [string]$expectedOut) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))

    # Native
    $exe = Join-Path $dir "Test.exe"
    $out = & $ClefExe compile $src -o $exe --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] ${name}_native (compile failed exit=$LASTEXITCODE):`n$out" -ForegroundColor Red
        $script:failed++
    } else {
        $runOut = (& $exe 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -ne 0 -or $runOut -ne $expectedOut) {
            Write-Host "[FAIL] ${name}_native (expected '$expectedOut', got '$runOut', exit=$LASTEXITCODE)" -ForegroundColor Red
            $script:failed++
        } else {
            Write-Host "[PASS] ${name}_native (native compile & run OK)" -ForegroundColor Green
            $script:passed++
        }
    }

    # JSIR
    $mjs = Join-Path $dir "Test.mjs"
    $outJ = & $ClefExe compile $src --target jsir -o $mjs --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] ${name}_jsir (JSIR compile failed exit=$LASTEXITCODE):`n$outJ" -ForegroundColor Red
        $script:failed++
    } else {
        $runJ = (& node $mjs 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -ne 0 -or $runJ -ne $expectedOut) {
            Write-Host "[FAIL] ${name}_jsir (expected '$expectedOut', got '$runJ', exit=$LASTEXITCODE)" -ForegroundColor Red
            $script:failed++
        } else {
            Write-Host "[PASS] ${name}_jsir (JSIR compile & run OK)" -ForegroundColor Green
            $script:passed++
        }
    }
}

function Run-CheckPos([string]$name, [string]$code, [string]$expectPattern = "") {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $src --check-only --analysis --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $name (check failed exit=$LASTEXITCODE):`n$out" -ForegroundColor Red
        $script:failed++
    } elseif ($expectPattern -ne "" -and $out -notmatch $expectPattern) {
        Write-Host "[FAIL] $name (missing expected witness '$expectPattern'):`n$out" -ForegroundColor Red
        $script:failed++
    } else {
        Write-Host "[PASS] $name (check OK$(if ($expectPattern -ne '') { ' + ' + $expectPattern }))" -ForegroundColor Green
        $script:passed++
    }
}

function Run-CheckNeg([string]$name, [string]$code, [string]$expectCode) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $src --check-only --analysis --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[FAIL] $name (expected error matching $expectCode, but succeeded)" -ForegroundColor Red
        $script:failed++
    } elseif ($out -notmatch $expectCode) {
        Write-Host "[FAIL] $name (wrong error; expected '$expectCode', got):`n$out" -ForegroundColor Red
        $script:failed++
    } else {
        Write-Host "[PASS] $name (rejected with $expectCode)" -ForegroundColor Green
        $script:passed++
    }
}

Write-Host "=== Wave 4C.1: Exact Real Constant Expressions & No-Value Refusal (Sets 0107, 0134) ==="

Run-E2EBoth "4c1_real_const_single_rounding_e2e" @'
let literal Tau = 2.0 * pi
let literal Half = 1.0 / 2.0
let literal Quarter = Half / 2.0

let main () : int =
    let eq03 = (0.1 + 0.2) = 0.3
    let eqThird = (1.0 / 3.0 * 3.0) = 1.0
    let pow10 = (2.0 ** 10) = 1024.0
    let tauOk = (Tau / 2.0) = pi
    let qOk = (Quarter * 4.0) = 1.0
    let degRad = pi / 180.0
    let degOk = degRad > 0.01745329 && degRad < 0.01745330
    Console.writeln $"{eq03},{eqThird},{pow10},{tauOk},{qOk},{degOk}"
    0
'@ "true,true,true,true,true,true"

Run-CheckNeg "4c1_real_const_div_zero_unreachable_neg" @'
let main () : int =
    let x = if false then 1.0 / 0.0 else 2.0
    if x > 0.0 then 0 else 1
'@ "CLEF4036|RealConstantNoValue"

Run-CheckNeg "4c1_real_const_exact_zero_cancel_neg" @'
let main () : int =
    let x = 1.0 / (0.1 + 0.2 - 0.3)
    if x > 0.0 then 0 else 1
'@ "CLEF4036|RealConstantNoValue"

Run-CheckNeg "4c1_real_const_literal_div_zero_neg" @'
let literal Bad = 1.0 / (0.5 - 0.5)
let main () : int = 0
'@ "CLEF4036|RealConstantNoValue"

Run-CheckNeg "4c1_real_const_neg_int_pow_neg" @'
let main () : int =
    let x = 2.0 ** -1
    if x > 0.0 then 0 else 1
'@ "CLEF4036|CCS8350|RealConstantNoValue"

Write-Host "=== Wave 4C.2: Fractional Measure Exponents & Measured Power (Sets 0125, 0126, 0134) ==="

Run-E2EBoth "4c2_fractional_measure_sqrt_and_pow_e2e" @'
measure m
measure s

let main () : int =
    let a : float<m^(1/2)> = 2.0<m^(1/2)>
    let a2 : float<m> = a * a
    let eqFrac : float<m^(1/2)> = 1.0<m^(2/4)> + 2.0<m^(1/2)>
    let sq : float<m^(1/2)> = sqrt 9.0<m>
    let side : float<m> = 16.0<m>
    let pHalf : float<m^(1/2)> = side ** 0.5
    let p32 : float<m^(3/2)> = side ** 1.5
    let pTenth : float<m^(1/10)> = side ** 0.1
    let pThird : float<m^(1/3)> = side ** (1.0 / 3.0)
    let pSq : float<m^2> = side ** 2.0
    let pZero : float = side ** 0.0
    let backToM : float<m> = (side ** 0.5) * (side ** 0.5)
    let ok = a2 = 4.0<m> && eqFrac = 3.0<m^(1/2)> && sq = 3.0<m^(1/2)> && pHalf = 4.0<m^(1/2)> && p32 = 64.0<m^(3/2)> && pSq = 256.0<m^2> && pZero = 1.0 && backToM = 16.0<m> && pTenth > 1.0<m^(1/10)> && pThird > 2.0<m^(1/3)>
    Console.writeln $"{ok}"
    0
'@ "true"

Run-CheckNeg "4c2_measure_zero_denominator_neg" @'
measure m
let main () : int =
    let x : float<m^(1/0)> = 1.0<m^(1/0)>
    0
'@ "CLEF3051|MeasureExponentZeroDenominator"

Run-CheckNeg "4c2_measure_power_pi_refused_neg" @'
measure m
let main () : int =
    let side : float<m> = 4.0<m>
    let _y = side ** pi
    0
'@ "CLEF4032|PowerMeasureNonConst"

Run-CheckNeg "4c2_measure_power_pi_over_pi_refused_neg" @'
measure m
let main () : int =
    let side : float<m> = 4.0<m>
    let _y = side ** (pi / pi)
    0
'@ "CLEF4032|PowerMeasureNonConst"

Run-CheckNeg "4c2_measure_power_literal_with_pi_refused_neg" @'
measure m
let literal Tau = 2.0 * pi
let main () : int =
    let side : float<m> = 4.0<m>
    let _y = side ** Tau
    0
'@ "CLEF4032|PowerMeasureNonConst"

Run-CheckNeg "4c2_measure_power_int_div_zero_neg" @'
measure m
let main () : int =
    let side : float<m> = 4.0<m>
    let _y = side ** (1 / 0)
    0
'@ "CLEF4035|PowerMeasureExponentNoValue"

Run-CheckNeg "4c2_measure_power_real_div_zero_neg" @'
measure m
let main () : int =
    let side : float<m> = 4.0<m>
    let _y = side ** (1.0 / 0.0)
    0
'@ "CLEF4036|RealConstantNoValue"

Write-Host "=== Wave 4C.3: Real Selection, Rounding Policy & Exact 2^k Convert (Set 0171) ==="

Run-E2EBoth "4c3_real_select_and_power_of_two_convert_e2e" @'
measure B
measure kB = 1024 * B

let main () : int =
    let fmtCpu = RealSelect.selectFormat 0 0.25 100.0
    let fmtMcu = RealSelect.selectFormat 1 0.5 2.0
    let rm = Rounding.requireMode TargetCap.Native RoundingMode.NearestEven
    let bytes : float<B> = Measure.convert<B> 1.5<kB>
    let kbBack : float<kB> = Measure.convert<kB> bytes
    let exactPow2 = bytes = 1536.0<B> && kbBack = 1.5<kB>
    Console.writeln $"{int fmtCpu},{int fmtMcu},{int rm},{exactPow2}"
    0
'@ "1,3,0,true"

Run-CheckPos "4c3_suboptimal_boundary_witness_ccs8014_pos" @'
let main () : int =
    let ok = RealSelect.checkBoundary RealFormat.IeeeF32 0.0 100.0
    ok
'@ "CCS8014|CLEF3066"

Run-CheckNeg "4c3_boundary_uncovered_ccs8012_neg" @'
let main () : int =
    let ok = RealSelect.checkBoundary RealFormat.IeeeF32 0.0 1.0e50
    ok
'@ "CCS8012|CLEF3064"

Run-CheckNeg "4c3_unobservable_bare_float_refused_neg" @'
let f (x: float) : float =
    RealSelect.commit x
let main () : int = 0
'@ "CLEF3067|UnobservableRealRange"

Run-CheckNeg "4c3_unobservable_measured_float_refused_neg" @'
measure m
let f (x: float<m>) : float<m> =
    RealSelect.commit x
let main () : int = 0
'@ "CLEF3067|UnobservableRealRange"

Run-CheckPos "4c3_bounded_float_commit_pos" @'
let f (x: float) : float =
    require (-1000.0 <= x && x <= 1000.0)
    RealSelect.commit x
let main () : int = 0
'@

Run-CheckNeg "4c3_rounding_unavailable_refused_neg" @'
let main () : int =
    let _rm = Rounding.requireMode TargetCap.Unavailable RoundingMode.TowardPosInf
    0
'@ "CLEF3068|RoundingDisciplineUnavailable"

Write-Host "=== Wave 4C.4: Quire, Superaccumulator & Posit Precision Taper (Set 0226) ==="

Run-E2EBoth "4c4_quire_superaccum_and_posit_taper_e2e" @'
let main () : int =
    let q32 = ExactAccum.positQuireBits 32 false
    let qb = ExactAccum.positQuireBits 32 true
    let hd = ExactAccum.superaccumHeadroomBits 256
    let errNear1 = RealSelect.positWorstRelErr 32 0.5 2.0
    let errExtreme = RealSelect.positWorstRelErr 32 1000000.0 10000000.0
    let tapered = errNear1 < errExtreme
    let a = [ 1.0e16; 1.0; -1.0e16; 2.0 ]
    let b = [ 1.0; 1.0; 1.0; 1.0 ]
    let va = View.asReadOnly (View.ofArray a)
    let vb = View.asReadOnly (View.ofArray b)
    let qSum = ExactAccum.dotQuire TargetCap.Native 512 va vb
    let sSum = ExactAccum.dotSuperaccum TargetCap.Native 16 va vb
    Console.writeln $"{q32},{qb},{hd},{tapered},{qSum = 3.0},{sSum = 3.0}"
    0
'@ "512,800,8,true,true,true"

Run-CheckNeg "4c4_quire_unavailable_no_silent_fallback_neg" @'
let main () : int =
    let a = [ 1.0; 2.0 ]
    let b = [ 3.0; 4.0 ]
    let _s = ExactAccum.dotQuire TargetCap.Unavailable 512 (View.asReadOnly (View.ofArray a)) (View.asReadOnly (View.ofArray b))
    0
'@ "CLEF3068|RoundingDisciplineUnavailable"

Run-CheckNeg "4c4_superaccum_unbounded_terms_neg" @'
let main () : int =
    let a = [ 1.0; 2.0 ]
    let b = [ 3.0; 4.0 ]
    let _s = ExactAccum.dotSuperaccum TargetCap.Native 0 (View.asReadOnly (View.ofArray a)) (View.asReadOnly (View.ofArray b))
    0
'@ "CLEF3068|CCS8482|CCS8483"

Write-Host "=== Wave 4C.5: Heterogeneous Target Sections & Directional Transfer Fidelity (Set 0233) ==="

Run-E2EBoth "4c5_heterogeneous_transfer_fidelity_e2e" @'
let main () : int =
    let fidWiden = TargetSection.transferFidelity RealFormat.Posit32 RealFormat.IeeeF64 (-100.0) 100.0
    let fidNarrow = TargetSection.transferFidelity RealFormat.IeeeF64 RealFormat.IeeeF32 (-100.0) 100.0
    let fidUncov = TargetSection.transferFidelity RealFormat.IeeeF64 RealFormat.IeeeF32 0.0 1.0e50
    let vWiden = TargetSection.transfer SectionKind.Fpga SectionKind.Cpu RealFormat.Posit32 RealFormat.IeeeF64 42.5
    let vBound = TargetSection.transferWithBound SectionKind.Cpu SectionKind.Gpu RealFormat.IeeeF64 RealFormat.IeeeF32 1.0e-6 42.5
    Console.writeln $"{fidWiden = 1.0},{fidNarrow < 1.0 && fidNarrow > 0.0},{fidUncov = 0.0},{vWiden = 42.5},{vBound = 42.5}"
    0
'@ "true,true,true,true,true"

Run-CheckNeg "4c5_lossy_transfer_without_contract_refused_neg" @'
let main () : int =
    let _v = TargetSection.transfer SectionKind.Cpu SectionKind.Gpu RealFormat.IeeeF64 RealFormat.IeeeF32 42.5
    0
'@ "CCS8012|CLEF3064"

Run-CheckNeg "4c5_lossy_f64_to_posit32_without_contract_refused_neg" @'
let main () : int =
    let _v = TargetSection.transfer SectionKind.Cpu SectionKind.Fpga RealFormat.IeeeF64 RealFormat.Posit32 42.5
    0
'@ "CCS8012|CLEF3064"

Run-CheckNeg "4c5_transfer_with_bound_uncovered_range_refused_neg" @'
let main () : int =
    let _v = TargetSection.transferWithBound SectionKind.Cpu SectionKind.Gpu RealFormat.IeeeF64 RealFormat.IeeeF32 1.0e-6 1.0e50
    0
'@ "CCS8012|CLEF3064"

Write-Host "=== Wave 4C.6: Adversarial Red-Team Round 1 ==="

Run-E2EBoth "4c6_rt_real_const_chained_and_runtime_boundary_e2e" @'
let literal A = 0.1
let literal B = 0.2
let literal C = A + B
let literal Deg = pi / 180.0

let main () : int =
    let cOk = C = 0.3
    let negOk = (-(0.1 + 0.2)) = (-0.3)
    let degCancel = (180.0 * Deg) = pi
    let rtA = 0.1
    let rtNotFolded = (rtA + 0.2) <> 0.3
    Console.writeln $"{cOk},{negOk},{degCancel},{rtNotFolded}"
    0
'@ "true,true,true,true"

Run-CheckNeg "4c6_rt_real_const_pi_cancel_div_zero_neg" @'
let main () : int =
    let x = 1.0 / (pi - pi)
    if x > 0.0 then 0 else 1
'@ "CLEF4036|RealConstantNoValue"

Run-CheckNeg "4c6_rt_real_const_unreachable_match_div_zero_neg" @'
let main () : int =
    let x =
        match 1 with
        | 1 -> 2.0
        | _ -> 1.0 / (0.1 + 0.2 - 0.3)
    if x > 0.0 then 0 else 1
'@ "CLEF4036|RealConstantNoValue"

Run-E2EBoth "4c6_rt_measure_neg_frac_and_cancel_e2e" @'
measure m

let main () : int =
    let inv : float<m^(-1/2)> = 0.5<m^(-1/2)>
    let half : float<m^(1/2)> = 2.0<m^(1/2)>
    let unit1 : float = inv * half
    let cube : float<m^(3/2)> = (4.0<m>) ** (3.0 / 2.0)
    let sqBack : float<m> = sqrt 16.0<m^2>
    let sqOdd : float<m^(3/2)> = sqrt 64.0<m^3>
    let powNeg : float<m^(-1/2)> = (4.0<m>) ** (-0.5)
    let ok = unit1 = 1.0 && cube = 8.0<m^(3/2)> && sqBack = 4.0<m> && sqOdd = 8.0<m^(3/2)> && powNeg = 0.5<m^(-1/2)>
    Console.writeln $"{ok}"
    0
'@ "true"

Run-CheckNeg "4c6_rt_measure_zero_den_neg_num_neg" @'
measure m
let main () : int =
    let x : float<m^(-3/0)> = 1.0<m^(-3/0)>
    0
'@ "CLEF3051|MeasureExponentZeroDenominator"

Run-CheckNeg "4c6_rt_measure_power_dyn_var_refused_neg" @'
measure m
let f (side: float<m>) (e: float) : float =
    require (side > 0.0<m>)
    let _y = side ** e
    0.0
let main () : int = 0
'@ "CLEF4032|PowerMeasureNonConst"

Run-CheckNeg "4c6_rt_measure_power_neg_int_exp_no_value_neg" @'
measure m
let main () : int =
    let side : float<m> = 2.0<m>
    let _y = side ** (2 ** -1)
    0
'@ "CLEF4035|PowerMeasureExponentNoValue"

Run-CheckNeg "4c6_rt_unobservable_commit_lo_only_neg" @'
let f (x: float) : float =
    require (x >= 0.0)
    RealSelect.commit x
let main () : int = 0
'@ "CLEF3067|UnobservableRealRange"

Run-CheckNeg "4c6_rt_unobservable_commit_hi_only_neg" @'
let f (x: float) : float =
    require (x <= 10.0)
    RealSelect.commit x
let main () : int = 0
'@ "CLEF3067|UnobservableRealRange"

Run-CheckPos "4c6_rt_bounded_measured_commit_pos" @'
measure m
let f (x: float<m>) : float<m> =
    require (0.0<m> <= x && x <= 100.0<m>)
    RealSelect.commit x
let main () : int = 0
'@

Run-CheckNeg "4c6_rt_quire_insufficient_bits_neg" @'
let main () : int =
    let a = [ 1.0; 2.0 ]
    let b = [ 3.0; 4.0 ]
    let _s = ExactAccum.dotQuire TargetCap.Native 64 (View.asReadOnly (View.ofArray a)) (View.asReadOnly (View.ofArray b))
    0
'@ "CLEF3068|CCS8482|CCS8483"

Run-CheckNeg "4c6_rt_transfer_with_zero_error_bound_neg" @'
let main () : int =
    let _v = TargetSection.transferWithBound SectionKind.Cpu SectionKind.Gpu RealFormat.IeeeF64 RealFormat.IeeeF32 0.0 1.0
    0
'@ "CCS8012|CLEF3064|CCS8482"

Run-CheckNeg "4c6_rt_transfer_posit32_to_f32_lossy_neg" @'
let main () : int =
    let _v = TargetSection.transfer SectionKind.Fpga SectionKind.Gpu RealFormat.Posit32 RealFormat.IeeeF32 1.0
    0
'@ "CCS8012|CLEF3064"

Run-E2EBoth "4c6_rt_exact_accum_multi_scale_e2e" @'
let main () : int =
    let a = [ 1.0e16; 1.0e8; 0.5; -1.0e16; -1.0e8; 1.5 ]
    let b = [ 1.0; 1.0; 1.0; 1.0; 1.0; 1.0 ]
    let va = View.asReadOnly (View.ofArray a)
    let vb = View.asReadOnly (View.ofArray b)
    let q = ExactAccum.dotQuire TargetCap.Native 512 va vb
    let s = ExactAccum.dotSuperaccum TargetCap.Native 16 va vb
    Console.writeln $"{q = 2.0},{s = 2.0}"
    0
'@ "true,true"

Write-Host "=== Wave 4C.7: Adversarial Red-Team Round 2 ==="

Run-CheckNeg "4c7_rt2_unparenthesized_measure_div_int_neg" @'
measure m
let main () : int =
    let _x = 1.0<m^1/2>
    0
'@ "CCS8040|UnitMismatch"

Run-CheckNeg "4c7_rt2_unreachable_measured_pow_div_zero_neg" @'
measure m
let main () : int =
    let side : float<m> = 4.0<m>
    let _y = if false then side ** (1.0 / 0.0) else side
    0
'@ "CLEF4036|RealConstantNoValue"

Run-CheckPos "4c7_rt2_optimal_f64_boundary_no_warning_pos" @'
let main () : int =
    RealSelect.checkBoundary RealFormat.IeeeF64 0.0 100.0
'@

Run-CheckPos "4c7_rt2_lossless_f32_to_f64_transfer_pos" @'
let main () : int =
    let v = TargetSection.transfer SectionKind.Gpu SectionKind.Cpu RealFormat.IeeeF32 RealFormat.IeeeF64 12.5
    if v = 12.5 then 0 else 1
'@

Run-CheckNeg "4c7_rt2_superaccum_exceeds_max_terms_neg" @'
let main () : int =
    let a = [ 1.0; 2.0; 3.0 ]
    let b = [ 1.0; 1.0; 1.0 ]
    let _s = ExactAccum.dotSuperaccum TargetCap.Native 2 (View.asReadOnly (View.ofArray a)) (View.asReadOnly (View.ofArray b))
    0
'@ "CCS8482|CCS8483|CLEF3068"

Run-CheckPos "4c7_rt2_if_false_unreachable_int_div_pos" @'
let safeDivUnreachable (d: int) : int =
    if false then 1 / d else 2

let main () : int =
    safeDivUnreachable 0
'@

Write-Host "=== Wave 4C.8: Adversarial Red-Team Round 3 (Folded Real Consts in ProofKernel & Analysis) ==="

Run-CheckPos "4c8_rt3_folded_real_const_in_proofkernel_domain_pos" @'
let checkDomain (x: float) : float =
    let a = asin (0.1 + 0.2) + acos (-0.25) + asinPi (-1.0) + acosPi (-1.0)
    let b = if -(0.5 + 0.5) <= x && x <= (0.5 + 0.5) then asin x + acos x else 0.0
    a + b

let main () : int =
    let _r = checkDomain 0.5
    0
'@

Run-CheckNeg "4c8_rt3_folded_neg_boundary_uncovered_ccs8012_neg" @'
let main () : int =
    let _ok = RealSelect.checkBoundary RealFormat.F16 (-100000.0) 0.0
    0
'@ "CCS8012|CLEF3064"

Run-E2EBoth "4c8_rt3_neg_int_measure_and_17digit_exact_e2e" @'
measure m
measure s

let main () : int =
    let v : float<m/s> = 6.0<m> / 2.0<s>
    let a : float<m/s^2> = v / 3.0<s>
    let f64Val = 0.0 - 3.141592653589793
    let ok = v = 3.0<m/s> && a = 1.0<m/s^2> && f64Val = -3.141592653589793
    if ok then
        Console.writeln "RT3_OK"
        0
    else
        Console.writeln "RT3_BAD"
        1
'@ "RT3_OK"

Write-Host ""
Write-Host "Summary: passed=$passed failed=$failed"
Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
if ($failed -gt 0) { exit 1 } else { exit 0 }
