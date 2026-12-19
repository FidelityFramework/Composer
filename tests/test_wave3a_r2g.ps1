# Wave 3A Locked Red-to-Green Acceptance Battery
# @spec-test: rule.power.type@0098, rule.power.measure@0098, rule.power.measure-needs-constant@0098, rule.power.integer-exponent-value@0098, rule.power.real-exponent-value@0098, rule.power.partial@0098, rule.power.required@0098, rule.power.zero-to-zero@0200, CLEF4032@0098
# @spec-test: rule.precedence.power@0099, rule.precedence.prefix@0099, rule.pipe.is-application@0101, rule.pipe.pair@0101, rule.composition.supplied@0109
# @spec-test: rule.pi.supplied@0105, rule.pi.rounded-for-each-use@0105, rule.elementary.supplied@0104, rule.elementary.atan2-type@0104, rule.elementary.partial@0104, rule.elementary.required@0104, rule.elementary.tan.total-on-representations@0185
# @spec-test: rule.half-turn.supplied@0106, rule.half-turn.type@0106, rule.half-turn.value@0106, rule.half-turn.partial@0106, rule.inverse-half-turn.supplied@0143, rule.inverse-half-turn.atan2pi-type@0143, rule.inverse-half-turn.value@0143, rule.inverse-half-turn.partial@0143
# @spec-test: rule.fma.supplied@0108, rule.fma.type@0108, rule.fma.value@0108, rule.dot.supplied@0156, rule.dot.type@0156, rule.dot.value@0156, rule.dot.partial@0156, rule.dot.required@0156, rule.clamp.partial@0082, rule.clamp.required@0082, rule.sqrt.partial@0083, rule.sqrt.required@0083, rule.sqrt.zero-included@0185
# Covers:
#   3A.1 — Power (**), all four pipes (|>, <|, ||>, <||), & composition (>>, <<) (Sets 0098, 0099, 0101, 0109, 0200)
#   3A.2 — pi, elementary math (log10, tan, asin, acos, atan, atan2, sinh, cosh, tanh),
#          half-turn & inverse half-turn (sinPi, cosPi, tanPi, asinPi, acosPi, atanPi, atan2Pi),
#          fma, & cancellation-free dot (Sets 0104, 0105, 0106, 0108, 0143, 0156, 0185)
#   3A.3 — Required partial-op proof gates (sqrt, log, log10, asin, acos, asinPi, acosPi,
#          atan2, atan2Pi, tanPi, **, clamp, dot) (Sets 0082, 0083, 0098, 0104, 0106, 0143, 0156, 0185, 0200)

$ErrorActionPreference = 'Continue'
$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
$tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ("clef-wave3a-r2g-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

$passed = 0
$failed = 0

function Run-Check([string]$Name, [string]$Source, [bool]$ExpectOk, [string]$ExpectCode = "") {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    [IO.File]::WriteAllText($file, $Source, [Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $file --check-only --analysis --no-cache 2>&1 | Out-String
    $rc = $LASTEXITCODE
    if ($ExpectOk) {
        if ($rc -eq 0) {
            Write-Host "[PASS] $Name (accepted)"
            $script:passed++
        } else {
            Write-Host "[FAIL] $Name (expected exit=0, got $rc):`n$out"
            $script:failed++
        }
    } else {
        if ($rc -ne 0 -and ($ExpectCode -eq "" -or $out.Contains($ExpectCode))) {
            Write-Host "[PASS] $Name (rejected with $ExpectCode)"
            $script:passed++
        } else {
            Write-Host "[FAIL] $Name (expected exit!=0 & '$ExpectCode', got exit=$rc):`n$out"
            $script:failed++
        }
    }
}

function Run-Native([string]$Name, [string]$Source) {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    $exe  = Join-Path $tmpRoot ($Name + ".exe")
    [IO.File]::WriteAllText($file, $Source, [Text.UTF8Encoding]::new($false))
    $buildOut = & $ClefExe compile $file --no-cache -o $exe 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Name (native compile failed, exit=$LASTEXITCODE):`n$buildOut"
        $script:failed++
        return
    }
    $runOut = & $exe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[PASS] $Name (native compile & run OK)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $Name (native runtime exit=$LASTEXITCODE):`n$runOut"
        $script:failed++
    }
}

function Run-Jsir([string]$Name, [string]$Source, [string]$ExpectOut = "JSIR_OK") {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    $mjs  = Join-Path $tmpRoot ($Name + ".mjs")
    [IO.File]::WriteAllText($file, $Source, [Text.UTF8Encoding]::new($false))
    $buildOut = & $ClefExe compile $file --target jsir --no-cache -o $mjs 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Name (jsir compile failed, exit=$LASTEXITCODE):`n$buildOut"
        $script:failed++
        return
    }
    $nodeOut = (& node $mjs 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -and $nodeOut.Contains($ExpectOut)) {
        Write-Host "[PASS] $Name (Node.js: $nodeOut)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $Name (node rc=$LASTEXITCODE out='$nodeOut')"
        $script:failed++
    }
}

try {
    # --- 3A.1: Power (**), Pipes (|>, <|, ||>, <||), & Composition (>>, <<) ---

    Run-Native "T1a_E2E_PowerIntAndFloatNative" @"
module T1a
[<EntryPoint>]
let main () : int =
    let x = 3
    let okInt =
        2 ** 10 = 1024 &&
        0 ** 0 = 1 &&
        2 ** 3 ** 2 = 512 &&
        (-x ** 2) = -9 &&
        (-8) ** 2 = 64
    let okFlt =
        2.5 ** 2 = 6.25 &&
        0.0 ** 0 = 1.0 &&
        0.0 ** 0.0 = 1.0 &&
        2.0 ** 3.0 = 8.0 &&
        (-8.0) ** 2 = 64.0 &&
        2.0 ** -2.0 = 0.25
    if okInt && okFlt then 0 else 1
"@

    Run-Jsir "T1b_E2E_PowerIntAndFloatJsir" @"
module T1b
[<EntryPoint>]
let main () : int =
    let x = 3
    let ok =
        2 ** 10 = 1024 &&
        0 ** 0 = 1 &&
        2 ** 3 ** 2 = 512 &&
        (-x ** 2) = -9 &&
        2.5 ** 2 = 6.25 &&
        0.0 ** 0 = 1.0 &&
        0.0 ** 0.0 = 1.0 &&
        2.0 ** 3.0 = 8.0 &&
        (-8.0) ** 2 = 64.0 &&
        2.0 ** -2.0 = 0.25
    if ok then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "T1c_E2E_PowerMeasuredConstExpNative" @"
module T1c
measure m
let literal N = 3
let area (side: float<m>) : float<m^2> = side ** 2
let vol (side: float<m>) : float<m^3> = side ** N
let back (side: float<m>) : float<m> = sqrt (side ** 2)

[<EntryPoint>]
let main () : int =
    let s = 3.0<m>
    let a = area s
    let v = vol s
    let b = back s
    if a = 9.0<m^2> && v = 27.0<m^3> && b = 3.0<m> then 0 else 1
"@

    Run-Check "T1d_Neg_PowerIntBaseFloatExp" @"
module T1d
[<EntryPoint>]
let main () : int =
    let _ = 2 ** 3.0
    0
"@ $false "CCS0001"

    Run-Check "T1e_Neg_PowerNegIntExpRefused" @"
module T1e
[<EntryPoint>]
let main () : int = 2 ** (-1)
"@ $false "CCS8350"

    Run-Check "T1f_Neg_PowerUnguardedIntExpRefused" @"
module T1f
let bad (n: int) : int = 2 ** n
[<EntryPoint>]
let main () : int = bad 3
"@ $false "CCS8350"

    Run-Check "T1g_Neg_PowerNegBaseRealExpRefused" @"
module T1g
[<EntryPoint>]
let main () : int =
    let _ = (-8.0) ** 2.0
    0
"@ $false "CCS8350"

    Run-Check "T1h_Neg_PowerZeroBaseNegRealExpRefused" @"
module T1h
[<EntryPoint>]
let main () : int =
    let _ = 0.0 ** (-1.0)
    0
"@ $false "CCS8350"

    Run-Check "T1i_Neg_PowerMeasureNonConstExpRefused" @"
module T1i
measure m
let bad (side: float<m>) (n: int) : float<m> =
    require (n >= 0)
    side ** n
[<EntryPoint>]
let main () : int = 0
"@ $false "CLEF4032"

    Run-Native "T1j_E2E_AllFourPipesNative" @"
module T1j
let inc (x: int) : int = x + 1
let dbl (x: int) : int = x * 2
let add (a: int) (b: int) : int = a + b
let sub (a: int) (b: int) : int = a - b

[<EntryPoint>]
let main () : int =
    let p = (10, 3)
    let r1 = 5 |> inc |> dbl
    let r2 = dbl <| 3 + 4
    let r3 = (10, 25) ||> max
    let r4 = p ||> sub
    let r5 = add <|| (7, 8)
    let r6 = sub <|| p
    let r7 = 10 |> sub <| 4
    let r8 = dbl <| (inc <| 4)
    if r1 = 12 && r2 = 14 && r3 = 25 && r4 = 7 && r5 = 15 && r6 = 7 && r7 = 6 && r8 = 10 then 0 else 1
"@

    Run-Jsir "T1k_E2E_AllFourPipesJsir" @"
module T1k
let inc (x: int) : int = x + 1
let dbl (x: int) : int = x * 2
let sub (a: int) (b: int) : int = a - b

[<EntryPoint>]
let main () : int =
    let p = (10, 3)
    let ok =
        (5 |> inc |> dbl) = 12 &&
        (dbl <| 3 + 4) = 14 &&
        ((10, 25) ||> max) = 25 &&
        (p ||> sub) = 7 &&
        (sub <|| p) = 7 &&
        (10 |> sub <| 4) = 6
    if ok then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "T1l_Neg_PairPipeNonPairRefused" @"
module T1l
let add (a: int) (b: int) : int = a + b
[<EntryPoint>]
let main () : int = (1, 2, 3) ||> add
"@ $false "CCS0001"

    Run-Native "T1m_E2E_CompositionForwardAndBackwardNative" @"
module T1m
let add1 (x: int) : int = x + 1
let dbl (x: int) : int = x * 2
let sq (x: int) : int = x * x
let unwrapNested (o: Option<Option<int>>) : int =
    match o with
    | Some (Some v) -> v
    | _ -> 0

[<EntryPoint>]
let main () : int =
    let f1 = dbl >> sq
    let f2 = dbl << sq
    let f3 = add1 >> dbl >> sq
    let r1 = f1 3
    let r2 = f2 3
    let r3 = f3 2
    let r4 = 3 |> (dbl >> sq)
    let r5 = unwrapNested (Some (Some 99))
    if r1 = 36 && r2 = 18 && r3 = 36 && r4 = 36 && r5 = 99 then 0 else 1
"@

    Run-Jsir "T1n_E2E_CompositionJsir" @"
module T1n
let add1 (x: int) : int = x + 1
let dbl (x: int) : int = x * 2
let sq (x: int) : int = x * x

[<EntryPoint>]
let main () : int =
    let f1 = dbl >> sq
    let f2 = dbl << sq
    let f3 = add1 >> dbl >> sq
    let ok = f1 3 = 36 && f2 3 = 18 && f3 2 = 36 && (3 |> (dbl >> sq)) = 36
    if ok then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "T1o_Neg_CompositionTypeMismatchRefused" @"
module T1o
let dbl (x: int) : int = x * 2
[<EntryPoint>]
let main () : int =
    let f = not >> dbl
    f true
"@ $false "CCS0001"

    # --- 3A.2: pi, Elementary Math, Half-Turn, Inverse Half-Turn, fma, & dot ---

    Run-Native "T2a_E2E_PiAndElementaryMathNative" @"
module T2a
measure m
let near (a: float) (b: float) : bool = abs (a - b) < 1.0e-12

[<EntryPoint>]
let main () : int =
    let okPi = near pi 3.141592653589793 && near (cos pi) (-1.0)
    let okShadow =
        let pi = 3.0
        2.0 * pi = 6.0
    let okElem =
        near (log10 1000.0) 3.0 &&
        near (tan 0.0) 0.0 &&
        near (asin 0.0) 0.0 &&
        near (acos 1.0) 0.0 &&
        near (atan 1.0 * 4.0) pi &&
        near (atan2 1.0<m> 0.0<m>) (pi / 2.0) &&
        near (sinh 0.0) 0.0 &&
        near (cosh 0.0) 1.0 &&
        near (tanh 0.0) 0.0
    if okPi && okShadow && okElem then 0 else 1
"@

    Run-Jsir "T2b_E2E_PiAndElementaryMathJsir" @"
module T2b
let near (a: float) (b: float) : bool = abs (a - b) < 1.0e-12

[<EntryPoint>]
let main () : int =
    let okPi = near pi 3.141592653589793 && near (cos pi) (-1.0)
    let okShadow =
        let pi = 3.0
        2.0 * pi = 6.0
    let okElem =
        near (log10 1000.0) 3.0 &&
        near (tan 0.0) 0.0 &&
        near (asin 0.0) 0.0 &&
        near (acos 1.0) 0.0 &&
        near (atan 1.0 * 4.0) pi &&
        near (atan2 1.0 0.0) (pi / 2.0) &&
        near (sinh 0.0) 0.0 &&
        near (cosh 0.0) 1.0 &&
        near (tanh 0.0) 0.0
    if okPi && okShadow && okElem then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "T2c_E2E_HalfTurnAndInverseHalfTurnNative" @"
module T2c
measure m

[<EntryPoint>]
let main () : int =
    let okFwd =
        sinPi 1.0 = 0.0 &&
        sinPi 0.5 = 1.0 &&
        sinPi (-0.5) = -1.0 &&
        cosPi 1.0 = -1.0 &&
        cosPi 0.5 = 0.0 &&
        tanPi 0.25 = 1.0 &&
        tanPi 0.0 = 0.0
    let okInv =
        asinPi 1.0 = 0.5 &&
        asinPi (-1.0) = -0.5 &&
        acosPi (-1.0) = 1.0 &&
        acosPi 0.0 = 0.5 &&
        atanPi 1.0 = 0.25 &&
        atan2Pi 1.0<m> 0.0<m> = 0.5 &&
        atan2Pi 0.0<m> (-1.0<m>) = 1.0
    if okFwd && okInv then 0 else 1
"@

    Run-Jsir "T2d_E2E_HalfTurnAndInverseHalfTurnJsir" @"
module T2d
[<EntryPoint>]
let main () : int =
    let okFwd =
        sinPi 1.0 = 0.0 &&
        sinPi 0.5 = 1.0 &&
        cosPi 1.0 = -1.0 &&
        cosPi 0.5 = 0.0 &&
        tanPi 0.25 = 1.0
    let okInv =
        asinPi 1.0 = 0.5 &&
        asinPi (-1.0) = -0.5 &&
        acosPi (-1.0) = 1.0 &&
        acosPi 0.0 = 0.5 &&
        atanPi 1.0 = 0.25 &&
        atan2Pi 1.0 0.0 = 0.5 &&
        atan2Pi 0.0 (-1.0) = 1.0
    if okFwd && okInv then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "T2e_E2E_FmaAndDotExactNative" @"
module T2e
measure N
measure m

let work (f: float<N>) (d: float<m>) (e: float<N m>) : float<N m> =
    fma f d e

let totalWork (fs: ReadOnlyView<float<N>>) (ds: ReadOnlyView<float<m>>) : float<N m> =
    require (fs.Length = ds.Length)
    dot fs ds

[<EntryPoint>]
let main () : int =
    let okFma = fma 2.0 3.0 1.0 = 7.0 && work 2.0<N> 3.0<m> 4.0<N m> = 10.0<N m>
    let a = View.asReadOnly [ 1.0e16; 1.0; -1.0e16 ]
    let b = View.asReadOnly [ 1.0; 1.0; 1.0 ]
    let dExact = dot a b
    let emptyA = View.asReadOnly (Array.zeroCreate<float> 0)
    let emptyB = View.asReadOnly (Array.zeroCreate<float> 0)
    let dEmpty = dot emptyA emptyB
    let fs = View.asReadOnly [ 2.0<N>; 3.0<N> ]
    let ds = View.asReadOnly [ 4.0<m>; 5.0<m> ]
    let w = totalWork fs ds
    if okFma && dExact = 1.0 && dEmpty = 0.0 && w = 23.0<N m> then 0 else 1
"@

    Run-Jsir "T2f_E2E_FmaAndDotExactJsir" @"
module T2f
[<EntryPoint>]
let main () : int =
    let okFma = fma 2.0 3.0 1.0 = 7.0
    let a = View.asReadOnly [ 1.0e16; 1.0; -1.0e16 ]
    let b = View.asReadOnly [ 1.0; 1.0; 1.0 ]
    let dExact = dot a b
    let emptyA = View.asReadOnly (Array.zeroCreate<float> 0)
    let emptyB = View.asReadOnly (Array.zeroCreate<float> 0)
    let dEmpty = dot emptyA emptyB
    if okFma && dExact = 1.0 && dEmpty = 0.0 then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    # --- 3A.3: Required Partial-Op Proof Gates ---

    Run-Check "T3a_Neg_SqrtNegAndUnguardedRefused" @"
module T3a
let bad (x: float) : float = sqrt x
[<EntryPoint>]
let main () : int =
    let _ = bad 4.0
    0
"@ $false "CCS8350"

    Run-Check "T3b_Pos_PartialOpsWithProofAccepted" @"
module T3b
let safeAll (x: float) (y: float) (n: int) (lo: int) (hi: int) (v: int) (a: ReadOnlyView<float>) (b: ReadOnlyView<float>) : float =
    let s0 = sqrt 0.0
    let s1 = if x >= 0.0 then sqrt x else 0.0
    let s2 = sqrt (max 0.0 x)
    let l1 = if x > 0.0 then log x + log10 x else 0.0
    let inv1 = if -1.0 <= x && x <= 1.0 then asin x + acos x + asinPi x + acosPi x else 0.0
    let at1 = if x > 0.0 then atan2 y x + atan2Pi y x else 0.0
    let tp1 = if -0.5 < x && x < 0.5 then tanPi x else 0.0
    let c1 = if lo <= hi then clamp lo hi v else v
    let p1 = if n >= 0 then 2 ** n else 0
    let p2 = if x >= 0.0 && y >= 0.0 then x ** y else 0.0
    let d1 = if a.Length = b.Length then dot a b else 0.0
    s0 + s1 + s2 + l1 + inv1 + at1 + tp1 + float c1 + float p1 + p2 + d1
[<EntryPoint>]
let main () : int = 0
"@ $true

    Run-Check "T3c_Neg_LogZeroRefused" @"
module T3c
[<EntryPoint>]
let main () : int =
    let _ = log 0.0
    0
"@ $false "CCS8350"

    Run-Check "T3d_Neg_AsinOutOfRangeRefused" @"
module T3d
[<EntryPoint>]
let main () : int =
    let _ = asin 2.0
    0
"@ $false "CCS8350"

    Run-Check "T3e_Neg_Atan2BothZeroRefused" @"
module T3e
[<EntryPoint>]
let main () : int =
    let _ = atan2 0.0 0.0
    0
"@ $false "CCS8350"

    Run-Check "T3f_Neg_TanPiHalfIntPoleRefused" @"
module T3f
[<EntryPoint>]
let main () : int =
    let _ = tanPi 0.5
    0
"@ $false "CCS8350"

    Run-Check "T3g_Neg_ClampInvertedBoundsRefused" @"
module T3g
[<EntryPoint>]
let main () : int =
    clamp 10 0 5
"@ $false "CCS8350"

    Run-Check "T3h_Neg_DotMismatchedLenRefused" @"
module T3h
let bad (a: ReadOnlyView<float>) (b: ReadOnlyView<float>) : float = dot a b
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8350"

    # --- Red-Team Round 1: Adversarial Edge Cases ---

    Run-Native "RT1_E2E_FmaCancellationNative" @"
module RT1
[<EntryPoint>]
let main () : int =
    let eps = 2.0 ** -27.0
    let a = 1.0 + eps
    let b = 1.0 - eps
    let naive = a * b - 1.0
    let exact = fma a b (-1.0)
    let expected = -(2.0 ** -54.0)
    if naive = 0.0 && exact = expected then 0 else 1
"@

    Run-Jsir "RT2_E2E_FmaCancellationJsir" @"
module RT2
[<EntryPoint>]
let main () : int =
    let eps = 2.0 ** -27.0
    let a = 1.0 + eps
    let b = 1.0 - eps
    let naive = a * b - 1.0
    let exact = fma a b (-1.0)
    let expected = -(2.0 ** -54.0)
    if naive = 0.0 && exact = expected then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "RT3_E2E_DotSlicedNonZeroOffsetNative" @"
module RT3
[<EntryPoint>]
let main () : int =
    let a = [ 99.0; 1.0e16; 0.5; -1.0e16; 1.0e16; -1.0e16 ]
    let b = [ 77.0; 88.0; 1.0; 1.0; 1.0; 1.0; 1.0 ]
    let va = View.asReadOnly a.[1..5]
    let vb = View.asReadOnly b.[2..6]
    let d = if va.Length = vb.Length then dot va vb else -99.0
    if d = 0.5 then 0 else 1
"@

    Run-Jsir "RT4_E2E_DotSlicedNonZeroOffsetJsir" @"
module RT4
[<EntryPoint>]
let main () : int =
    let a = [ 99.0; 1.0e16; 0.5; -1.0e16; 1.0e16; -1.0e16 ]
    let b = [ 77.0; 88.0; 1.0; 1.0; 1.0; 1.0; 1.0 ]
    let va = View.asReadOnly a.[1..5]
    let vb = View.asReadOnly b.[2..6]
    let d = if va.Length = vb.Length then dot va vb else -99.0
    if d = 0.5 then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "RT5_E2E_LargeSinPiCosPiNative" @"
module RT5
[<EntryPoint>]
let main () : int =
    let ok =
        sinPi 1.0e20 = 0.0 &&
        cosPi 1.0e20 = 1.0 &&
        sinPi (-3.0) = 0.0 &&
        cosPi (-3.0) = -1.0 &&
        sinPi 2.5 = 1.0 &&
        sinPi 3.5 = -1.0 &&
        cosPi 2.5 = 0.0 &&
        cosPi 3.5 = 0.0 &&
        tanPi (-0.25) = -1.0 &&
        tanPi 3.25 = 1.0 &&
        atan2Pi (-1.0) 0.0 = -0.5 &&
        atan2Pi 0.0 1.0 = 0.0
    if ok then 0 else 1
"@

    Run-Jsir "RT6_E2E_LargeSinPiCosPiJsir" @"
module RT6
[<EntryPoint>]
let main () : int =
    let ok =
        sinPi 1.0e20 = 0.0 &&
        cosPi 1.0e20 = 1.0 &&
        sinPi (-3.0) = 0.0 &&
        cosPi (-3.0) = -1.0 &&
        sinPi 2.5 = 1.0 &&
        sinPi 3.5 = -1.0 &&
        cosPi 2.5 = 0.0 &&
        cosPi 3.5 = 0.0 &&
        tanPi (-0.25) = -1.0 &&
        tanPi 3.25 = 1.0 &&
        atan2Pi (-1.0) 0.0 = -0.5 &&
        atan2Pi 0.0 1.0 = 0.0
    if ok then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "RT7_E2E_ChainedPipeComposeAndClosureNative" @"
module RT7
let dbl (x: int) : int = x * 2
let sq (x: int) : int = x * x
let sub (a: int) (b: int) : int = a - b
let isPos (x: int) : bool = x > 0
let unwrapTriple (r: Result<Option<Option<int>>, int>) : int =
    match r with
    | Ok (Some (Some v)) -> v
    | _ -> 0

[<EntryPoint>]
let main () : int =
    let mutable calls = 0
    let makePair () : int * int =
        calls <- calls + 1
        (20, 7)
    let k = 10
    let cf = (fun x -> x + k) >> (fun y -> y * 2)
    let r1 = cf 5
    let r2 = (dbl >> sq) 3
    let r3 = (dbl << sq) 3
    let r4 = makePair () ||> sub
    let r5 = sub <|| makePair ()
    let r6 = (not <| false) && (false |> not) && ((isPos >> not) (-5))
    let r7 = unwrapTriple (Ok (Some (Some 42)))
    if r1 = 30 && r2 = 36 && r3 = 18 && r4 = 13 && r5 = 13 && calls = 2 && r6 && r7 = 42 then 0 else 1
"@

    Run-Jsir "RT8_E2E_ChainedPipeComposeAndClosureJsir" @"
module RT8
let dbl (x: int) : int = x * 2
let sq (x: int) : int = x * x
let sub (a: int) (b: int) : int = a - b
let isPos (x: int) : bool = x > 0

[<EntryPoint>]
let main () : int =
    let mutable calls = 0
    let makePair () : int * int =
        calls <- calls + 1
        (20, 7)
    let k = 10
    let cf = (fun x -> x + k) >> (fun y -> y * 2)
    let r1 = cf 5
    let r2 = (dbl >> sq) 3
    let r3 = (dbl << sq) 3
    let r4 = makePair () ||> sub
    let r5 = sub <|| makePair ()
    let r6 = (not <| false) && (false |> not) && ((isPos >> not) (-5))
    if r1 = 30 && r2 = 36 && r3 = 18 && r4 = 13 && r5 = 13 && calls = 2 && r6 then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "RT9_Neg_PipeAndComposeLeftAssocPrecedence" @"
module RT9
let dbl (x: int) : int = x * 2
let sq (x: int) : int = x * x
[<EntryPoint>]
let main () : int =
    let _ = 3 |> dbl >> sq
    0
"@ $false "CCS0001"

    Run-Check "RT10_Neg_FloatClampInvertedRefused" @"
module RT10
[<EntryPoint>]
let main () : int =
    let _ = clamp 5.0 1.0 3.0
    0
"@ $false "CCS8350"

    Run-Check "RT11_Neg_TanPiClosedHalfEndpointRefused" @"
module RT11
let bad (x: float) : float =
    if -0.5 <= x && x < 0.5 then tanPi x else 0.0
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8350"

    Run-Check "RT12_Neg_Atan2PiBothZeroRefused" @"
module RT12
[<EntryPoint>]
let main () : int =
    let _ = atan2Pi 0.0 0.0
    0
"@ $false "CCS8350"

    Run-Check "RT13_Neg_SqrtOddMeasureExpRefused" @"
module RT13
measure m
let bad (x: float<m>) : float =
    if x >= 0.0<m> then sqrt x else 0.0
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8040"

    Run-Check "RT14_Pos_SqrtSquareFloatClampAndSinPiChain" @"
module RT14
let okAll (x: float) (y: float) (lo: float) (hi: float) (v: float) : float =
    let s1 = sqrt (x * x)
    let c1 = if lo <= hi then clamp lo hi v else v
    let a1 = if y <> 0.0 then atan2 y x else 0.0
    let inv = asinPi (sinPi x)
    s1 + c1 + a1 + inv
[<EntryPoint>]
let main () : int = 0
"@ $true

    # --- Red-Team Round 2: Measure/Access/Multi-Type Compose/Unguarded Probes ---

    Run-Check "RT15_Neg_DotWriteOnlyViewRefused" @"
module RT15
let bad (a: WriteOnlyView<float>) (b: ReadOnlyView<float>) : float =
    require (a.Length = b.Length)
    dot a b
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8021"

    Run-Check "RT16_Neg_MeasuredTranscendentalRefused" @"
module RT16
measure m
let bad (x: float<m>) : float = sinPi x
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8040"

    Run-Check "RT17_Neg_FmaMismatchedMeasureRefused" @"
module RT17
measure N
measure m
let bad (f: float<N>) (d: float<m>) (e: float<N>) : float<N m> = fma f d e
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8040"

    Run-Check "RT18_Neg_Atan2MismatchedMeasureRefused" @"
module RT18
measure N
measure m
let bad (y: float<N>) (x: float<m>) : float =
    if x > 0.0<m> then atan2 y x else 0.0
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8040"

    Run-Check "RT19_Neg_PowerMeasuredBaseRealExpRefused" @"
module RT19
measure m
let bad (x: float<m>) : float =
    if x > 0.0<m> then x ** 2.0 else 0.0
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8040"

    Run-Native "RT20_E2E_DotOnArraysAndSelfNative" @"
module RT20
[<EntryPoint>]
let main () : int =
    let a = [ 3.0; 4.0 ]
    let v = View.asReadOnly a
    let d1 = dot a a
    let d2 = dot v v
    if d1 = 25.0 && d2 = 25.0 then 0 else 1
"@

    Run-Jsir "RT21_E2E_DotOnArraysAndSelfJsir" @"
module RT21
[<EntryPoint>]
let main () : int =
    let a = [ 3.0; 4.0 ]
    let v = View.asReadOnly a
    let d1 = dot a a
    let d2 = dot v v
    if d1 = 25.0 && d2 = 25.0 then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "RT22_E2E_ComposeMultiTypeNative" @"
module RT22
let toInt (x: float) : int = floor x
let isBig (n: int) : bool = n > 2
[<EntryPoint>]
let main () : int =
    let f = toInt >> isBig
    let g = isBig << toInt
    if f 3.7 && not (f 1.2) && g 3.7 && not (g 1.2) then 0 else 1
"@

    Run-Jsir "RT23_E2E_ComposeMultiTypeJsir" @"
module RT23
let toInt (x: float) : int = floor x
let isBig (n: int) : bool = n > 2
[<EntryPoint>]
let main () : int =
    let f = toInt >> isBig
    let g = isBig << toInt
    if f 3.7 && not (f 1.2) && g 3.7 && not (g 1.2) then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "RT24_Neg_ClampUnguardedVarRefused" @"
module RT24
let bad (lo: int) (hi: int) (x: int) : int = clamp lo hi x
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8350"

    Run-Check "RT25_Neg_PowerRealUnguardedNegExpRefused" @"
module RT25
let bad (x: float) : float = x ** (-1.0)
[<EntryPoint>]
let main () : int = 0
"@ $false "CCS8350"

    # --- Red-Team Round 3: First-Class Unary Intrinsics in Composition & Partiality ---

    Run-Native "RT26_E2E_ComposeRawIntrinsicsNative" @"
module RT26
let isBig (n: int) : bool = n > 2
[<EntryPoint>]
let main () : int =
    let h = floor >> isBig
    let sc = sinPi >> cosPi
    if h 3.7 && not (h 1.2) && sc 0.0 = 1.0 && sc 0.5 = -1.0 then 0 else 1
"@

    Run-Jsir "RT27_E2E_ComposeRawIntrinsicsJsir" @"
module RT27
let isBig (n: int) : bool = n > 2
[<EntryPoint>]
let main () : int =
    let h = floor >> isBig
    let sc = sinPi >> cosPi
    if h 3.7 && not (h 1.2) && sc 0.0 = 1.0 && sc 0.5 = -1.0 then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "RT28_Neg_PartialIntrinsicAsTotalValueRefused" @"
module RT28
[<EntryPoint>]
let main () : int =
    let f = sqrt
    let _ = f 4.0
    0
"@ $false "CCS8350"

    Write-Host "`nSummary: passed=$passed failed=$failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
}
