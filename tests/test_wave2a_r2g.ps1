param(
    [string]$ClefExe = "clef"
)
$ErrorActionPreference = "Stop"

$tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ("clef-wave2a-r2g-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpRoot | Out-Null

$passed = 0
$failed = 0

function Run-Check([string]$Name, [string]$Source, [bool]$ExpectOk, [string]$ExpectCode = "") {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    [IO.File]::WriteAllText($file, $Source, [Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $file --check-only --analysis --no-cache --diag-format json 2>&1 | Out-String
    $ec = $LASTEXITCODE
    if ($ExpectOk) {
        if ($ec -eq 0) {
            Write-Host "[PASS] $Name (accepted)"
            $script:passed++
        } else {
            Write-Host "[FAIL] $Name (expected OK, got exit=$ec):`n$out"
            $script:failed++
        }
    } else {
        if ($ec -ne 0 -and ($ExpectCode -eq "" -or $out.Contains($ExpectCode))) {
            Write-Host "[PASS] $Name (rejected with $ExpectCode)"
            $script:passed++
        } else {
            Write-Host "[FAIL] $Name (expected exit!=0 containing '$ExpectCode', got exit=$ec):`n$out"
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

try {
    # --- 2A.1: Bitwise operator precedence (Set 0099) ---
    Run-Native "T1a_E2E_BitwisePrecedence" @"
module T1a
[<EntryPoint>]
let main () : int =
    let a = 1 <<< 2 + 1
    let b = 0xF0 &&& 0x3C = 0x30
    let c = 0x30 = 0xF0 &&& 0x3C
    let d = 1 ||| 2 &&& 0
    let e = 1 ||| 1 ^^^ 1
    let f = 8 &&& 1 <<< 3
    let xs : list<int> = 1 ||| 2 :: 4 :: Empty
    let h =
        match xs with
        | x :: _ -> x
        | Empty -> 0
    if a = 8 && b && c && d = 1 && e = 1 && f = 8 && h = 3 then 0 else 1
"@

    # --- 2A.2: Rounding conversions return int + round ties-to-even (Set 0049) ---
    Run-Native "T2a_E2E_RoundingToIntAndTiesToEven" @"
module T2a
[<EntryPoint>]
let main () : int =
    let f1 : int = floor 3.7
    let f2 : int = floor (-3.7)
    let c1 : int = ceiling 3.7
    let c2 : int = ceiling (-3.7)
    let t1 : int = truncate 3.7
    let t2 : int = truncate (-3.7)
    let r1 : int = round 2.5
    let r2 : int = round 3.5
    let r3 : int = round (-2.5)
    let r4 : int = round (-3.5)
    let r5 : int = round 3.7
    let r6 : int = round (-3.7)
    if f1 = 3 && f2 = -4 && c1 = 4 && c2 = -3 && t1 = 3 && t2 = -3 &&
       r1 = 2 && r2 = 4 && r3 = -2 && r4 = -4 && r5 = 4 && r6 = -4 then 0 else 1
"@

    Run-Check "T2b_Neg_RoundReturnsIntNotFloat" @"
module T2b
let bad (x: float) : float = round x
"@ $false "CCS0001"

    # --- 2A.3: View.itemRef & native field/element byref lowering (Set 0235) ---
    Run-Native "T3a_E2E_ViewItemRefMutate" @"
module T3a
let elemRef (v: View<int>) (i: int) : byref<int> =
    require (0 <= i && i < v.Length)
    View.itemRef v i

[<EntryPoint>]
let main () : int =
    let a : int array = Array.zeroCreate 4
    let v = View.ofArray a
    let r = elemRef v 2
    r <- 99
    if a.[2] = 99 && a.[0] = 0 then 0 else 1
"@

    Run-Check "T3b_Neg_ViewItemRefBoundsProof" @"
module T3b
let bad (v: View<int>) (i: int) : byref<int> = View.itemRef v i
"@ $false "CCS8350"

    Run-Check "T3c_Neg_ViewItemRefReadOnlyView" @"
module T3c
let bad (v: ReadOnlyView<int>) : byref<int> =
    require (v.Length > 0)
    View.itemRef v 0
"@ $false "CCS8022"

    Run-Check "T3d_Neg_ViewItemRefLocalEscape" @"
module T3d
let bad () : byref<int> =
    let a : int array = Array.zeroCreate 4
    let v = View.ofArray a
    View.itemRef v 0
"@ $false "CCS8023"

    Run-Check "T3e_Pos_ViewItemRefParamReturn" @"
module T3e
let elemRef (v: View<int>) (i: int) : byref<int> =
    require (0 <= i && i < v.Length)
    View.itemRef v i
"@ $true

    Run-Native "T3f_E2E_DisjointFieldSwapAndFirstRef" @"
module T3f
type Pair = { mutable First: int; mutable Second: int }

let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t

let firstRef (p: byref<Pair>) : byref<int> = &p.First

[<EntryPoint>]
let main () : int =
    let mutable p = { First = 10; Second = 20 }
    swap &p.First &p.Second
    let ok1 = p.First = 20 && p.Second = 10
    let r = firstRef &p
    r <- 99
    let ok2 = p.First = 99 && p.Second = 10
    if ok1 && ok2 then 0 else 1
"@

    # --- 2A.4: Overlapping mutable borrow exclusion (CLEF7002, Sets 0168 & 0235) ---
    Run-Check "T4a_Neg_SwapSameVar" @"
module T4a
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let bad () : unit =
    let mutable n = 1
    swap &n &n
"@ $false "CLEF7002"

    Run-Check "T4b_Neg_ReadWriteSameVar" @"
module T4b
let copyTo (dst: byref<int>) (src: inref<int>) : unit = dst <- src
let bad () : unit =
    let mutable n = 1
    copyTo &n &n
"@ $false "CLEF7002"

    Run-Check "T4c_Neg_SwapSameField" @"
module T4c
type Pair = { mutable First: int; mutable Second: int }
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let bad () : unit =
    let mutable p = { First = 1; Second = 2 }
    swap &p.First &p.First
"@ $false "CLEF7002"

    Run-Check "T4d_Neg_WholeAndFieldOverlap" @"
module T4d
type Pair = { mutable First: int; mutable Second: int }
let useBoth (p: byref<Pair>) (x: inref<int>) : unit = p.First <- x
let bad () : unit =
    let mutable p = { First = 1; Second = 2 }
    useBoth &p &p.First
"@ $false "CLEF7002"

    Run-Check "T4e_Pos_DualInRefAllowed" @"
module T4e
let sumPair (a: inref<int>) (b: inref<int>) : int = a + b
let ok () : int =
    let n = 21
    sumPair &n &n
"@ $true

    Run-Check "T4f_Pos_DisjointFieldsAllowed" @"
module T4f
type Pair = { mutable First: int; mutable Second: int }
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let ok () : unit =
    let mutable p = { First = 1; Second = 2 }
    swap &p.First &p.Second
"@ $true

    Run-Check "T4g_Neg_SameConstIndexOverlap" @"
module T4g
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let bad (v: View<int>) : unit =
    require (v.Length >= 2)
    swap &v.[0] &v.[0]
"@ $false "CLEF7002"

    Run-Check "T4h_Neg_DynamicIndexOverlap" @"
module T4h
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let bad (v: View<int>) (i: int) (j: int) : unit =
    require (0 <= i && i < v.Length && 0 <= j && j < v.Length)
    swap &v.[i] &v.[j]
"@ $false "CLEF7002"

    Run-Check "T4i_Pos_DistinctConstIndicesAllowed" @"
module T4i
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let ok (v: View<int>) : unit =
    require (v.Length >= 2)
    swap &v.[0] &v.[1]
"@ $true

    # --- Red-Team Adversarial Cases (Wave 2A) ---
    Run-Check "RT1_Neg_NestedFieldPrefixOverlap" @"
module RT1
type Inner = { mutable V: int }
type Outer = { mutable I: Inner }
let useBoth (a: byref<Inner>) (b: byref<int>) : unit =
    b <- a.V + 1
let bad () : unit =
    let mutable o = { I = { V = 1 } }
    useBoth &o.I &o.I.V
"@ $false "CLEF7002"

    Run-Check "RT2_Pos_NestedDisjointFieldsAllowed" @"
module RT2
type Inner = { mutable V: int }
type Outer = { mutable A: Inner; mutable B: Inner }
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let ok () : unit =
    let mutable o = { A = { V = 1 }; B = { V = 2 } }
    swap &o.A.V &o.B.V
"@ $true

    Run-Check "RT3_Neg_ExplicitOffsetOverlap" @"
module RT3
type Union : struct (layout = Explicit) =
    { mutable A: int with offset(0)
      mutable B: int with offset(0) }
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let bad () : unit =
    let mutable u = { A = 1; B = 2 }
    swap &u.A &u.B
"@ $false "CLEF7002"

    Run-Check "RT4_Pos_ExplicitOffsetDisjoint" @"
module RT4
type PairExp : struct (layout = Explicit) =
    { mutable A: int with offset(0)
      mutable B: int with offset(8) }
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let ok () : unit =
    let mutable u = { A = 1; B = 2 }
    swap &u.A &u.B
"@ $true

    Run-Check "RT5_Neg_ViewItemRefAndIndexSameSlot" @"
module RT5
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let bad (v: View<int>) : unit =
    require (v.Length >= 2)
    swap (View.itemRef v 0) &v.[0]
"@ $false "CLEF7002"

    Run-Check "RT6_Neg_ViewItemRefSameIndex" @"
module RT6
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let bad (v: View<int>) : unit =
    require (v.Length >= 2)
    swap (View.itemRef v 1) (View.itemRef v 1)
"@ $false "CLEF7002"

    Run-Native "RT7_E2E_ViewItemRefSwapAndAtomicField" @"
module RT7
type Counter = { mutable A: int; mutable B: int }
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
[<EntryPoint>]
let main () : int =
    let arr : int array = Array.zeroCreate 3
    arr.[0] <- 10
    arr.[1] <- 20
    arr.[2] <- 30
    let v = View.ofArray arr
    swap (View.itemRef v 0) (View.itemRef v 2)
    let mutable c = { A = 5; B = 10 }
    let prev = Atomic.SeqCst.fetchAdd &c.B 7
    let r = View.itemRef v 1
    swap r &c.A
    if arr.[0] = 30 && arr.[2] = 10 && arr.[1] = 5 && c.A = 20 && prev = 10 && c.B = 17 then 0 else 1
"@

    Run-Check "RT11_Neg_ViewItemRefImmutableArrLit" @"
module RT11
let swap (a: byref<int>) (b: byref<int>) : unit =
    let t = a
    a <- b
    b <- t
let bad () : unit =
    let arr : int array = [ 10; 20; 30 ]
    let v = View.ofArray arr
    swap (View.itemRef v 0) (View.itemRef v 2)
"@ $false "CCS8022"

    Run-Check "RT8_Neg_RoundIntArgRejected" @"
module RT8
let bad (n: int) : int = round n
"@ $false "CCS0001"

    Run-Check "RT9_Neg_FloorIntArgRejected" @"
module RT9
let bad (n: int) : int = floor n
"@ $false "CCS0001"

    # RT10: JSIR Node.js parity for IEEE 754 round-to-even (Set 0049)
    $rt10File = Join-Path $tmpRoot "RT10_JsirRoundEven.clef"
    $rt10Mjs  = Join-Path $tmpRoot "RT10_JsirRoundEven.mjs"
    [IO.File]::WriteAllText($rt10File, @"
module RT10
[<EntryPoint>]
let main () : int =
    let r1 = round 2.5
    let r2 = round 3.5
    let r3 = round (-2.5)
    let r4 = round (-3.5)
    let r5 = round (-0.5)
    let r6 = round 0.5
    let f1 = floor (-3.7)
    let c1 = ceiling 3.1
    let t1 = truncate (-3.9)
    Console.writeln (String.concat2 (Format.int r1) (String.concat2 "," (String.concat2 (Format.int r2) (String.concat2 "," (String.concat2 (Format.int r3) (String.concat2 "," (String.concat2 (Format.int r4) (String.concat2 "," (String.concat2 (Format.int r5) (String.concat2 "," (String.concat2 (Format.int r6) (String.concat2 "," (String.concat2 (Format.int f1) (String.concat2 "," (String.concat2 (Format.int c1) (String.concat2 "," (Format.int t1)))))))))))))))))
    0
"@, [Text.UTF8Encoding]::new($false))
    $rt10Build = & $ClefExe compile $rt10File --target jsir --no-cache -o $rt10Mjs 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] RT10_E2E_JsirRoundTiesToEven (jsir compile failed):`n$rt10Build"
        $script:failed++
    } else {
        $rt10Out = ((node $rt10Mjs 2>&1) -join "`n").Trim()
        if ($LASTEXITCODE -eq 0 -and $rt10Out -eq "2,4,-2,-4,0,0,-4,4,-3") {
            Write-Host "[PASS] RT10_E2E_JsirRoundTiesToEven (Node.js exact ties-to-even: $rt10Out)"
            $script:passed++
        } else {
            Write-Host "[FAIL] RT10_E2E_JsirRoundTiesToEven (rc=$LASTEXITCODE out='$rt10Out')"
            $script:failed++
        }
    }

    Write-Host "`nSummary: passed=$passed failed=$failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
}
