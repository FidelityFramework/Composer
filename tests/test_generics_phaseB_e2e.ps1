param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_genB_e2e_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp -Force | Out-Null

$passed = 0
$failed = 0

function Assert-Check([string]$Name, [bool]$Cond, [string]$Detail) {
    if ($Cond) {
        Write-Host "[PASS] $Name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $Name :: $Detail"
        $script:failed++
    }
}

function Run-Proc([string]$Exe, [string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(30000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Test-NativeJsirAndProof([string]$Name, [string]$Code, [string]$ExpectedOut, [int]$MinProvedContracts = 0) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $irFile  = Join-Path $tmp "$Name.mlir"
    $jsirFile = Join-Path $tmp "$Name.jsir.mlir"
    Set-Content -Path $srcFile -NoNewline -Value $Code

    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-Check $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    $anText = $rAn.Stdout + "`n" + $rAn.Stderr
    if ($MinProvedContracts -gt 0) {
        if ($anText -match "contracts:\s*(\d+)/(\d+)\s*proved") {
            $pr = [int]$Matches[1]
            $tot = [int]$Matches[2]
            if ($pr -lt $MinProvedContracts -or $pr -ne $tot) {
                Assert-Check $Name $false "expected >= $MinProvedContracts proved contracts (all), got $pr/$tot :: $anText"
                return
            }
        } else {
            Assert-Check $Name $false "missing contracts summary :: $anText"
            return
        }
    }

    $rIr = Run-Proc $ClefExe @("compile", $srcFile, "--emit-ir", "-o", $irFile)
    if ($rIr.ExitCode -ne 0) {
        Assert-Check $Name $false "emit-ir failed (rc=$($rIr.ExitCode)): $($rIr.Stderr)"
        return
    }
    $irText = Get-Content -Path $irFile -Raw
    if ($irText -match "unrealized_conversion_cast") {
        Assert-Check $Name $false "forbidden unrealized_conversion_cast found in MLIR"
        return
    }

    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) {
        Assert-Check $Name $false "native compile failed (rc=$($rBin.ExitCode)): $($rBin.Stderr)"
        return
    }
    $rRun = Run-Proc $exeFile @()
    $actual = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $actual -ne $ExpectedOut) {
        Assert-Check $Name $false "native run rc=$($rRun.ExitCode) expected='$ExpectedOut' got='$actual'"
        return
    }

    $moduleFile = Join-Path $tmp "$Name.module.clef"
    Set-Content -LiteralPath $moduleFile -NoNewline -Value $Code.Replace('[<EntryPoint>]', '')
    $rJs = Run-Proc $ClefExe @("compile", $moduleFile, "--target", "jsir", "--emit-ir", "-o", $jsirFile)
    if ($rJs.ExitCode -ne 0) {
        Assert-Check $Name $false "jsir emit failed (rc=$($rJs.ExitCode)): $($rJs.Stderr)"
        return
    }
    Assert-Check $Name $true ""
}

function Test-Reject([string]$Name, [string]$Code, [string]$ExpectedCode) {
    $srcFile = Join-Path $tmp "$Name.clef"
    Set-Content -Path $srcFile -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        Assert-Check $Name $false "expected rejection with $ExpectedCode, but compilation SUCCEEDED!"
        return
    }
    if ($combined -notmatch [regex]::Escape($ExpectedCode)) {
        Assert-Check $Name $false "expected diagnostic $ExpectedCode, got rc=$($r.ExitCode) output: $combined"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # GENB_01: Generic records `Box<'T>` and `Pair<'A, 'B>` monomorphized across int, float, string + copy-update
    Test-NativeJsirAndProof "GENB_01_generic_records_box_pair" @"
module GenB01

type Box<'T> = { Value: 'T }
type Pair<'A, 'B> = { First: 'A; Second: 'B }

[<EntryPoint>]
let main (_: string array) : int =
    let bi : Box<int> = { Value = 40 }
    let bi2 : Box<int> = { bi with Value = 42 }
    let bf : Box<float> = { Value = 3.5 }
    let p : Pair<int, string> = { First = 10; Second = "clef" }
    let p2 : Pair<int, string> = { p with First = 20 }
    Console.writeln (Format.int (bi2.Value + int bf.Value + p2.First + p2.Second.Length))
    0
"@ "69" 0

    # GENB_02: Generic DU `Either<'L, 'R>` instantiated at multiple concrete pairs
    Test-NativeJsirAndProof "GENB_02_generic_du_either" @"
module GenB02

type Either<'L, 'R> =
    | Left of 'L
    | Right of 'R

let scoreIntStr (e: Either<int, string>) : int =
    match e with
    | Left n -> n * 2
    | Right s -> s.Length

let scoreBoolFloat (e: Either<bool, float>) : int =
    match e with
    | Left b -> if b then 100 else 0
    | Right f -> int f

[<EntryPoint>]
let main (_: string array) : int =
    let e1 : Either<int, string> = Left 7
    let e2 : Either<int, string> = Right "hello"
    let e3 : Either<bool, float> = Left true
    let e4 : Either<bool, float> = Right 9.5
    Console.writeln (Format.int (scoreIntStr e1 + scoreIntStr e2 + scoreBoolFloat e3 + scoreBoolFloat e4))
    0
"@ "128" 0

    # GENB_03: Recursive generic DU `List<'T>` + ML-prefix `type 'T mylist`!
    Test-NativeJsirAndProof "GENB_03_recursive_generic_list_and_ml_prefix" @"
module GenB03

type List<'T> =
    | Empty
    | Cons of 'T * List<'T>

type 'T mylist =
    | MNil
    | MCons of 'T * 'T mylist

let rec sumList (xs: List<int>) : int =
    match xs with
    | Empty -> 0
    | Cons (h, t) -> h + sumList t

let rec sumStrLens (xs: List<string>) : int =
    match xs with
    | Empty -> 0
    | Cons (h, t) -> h.Length + sumStrLens t

let rec countMy (xs: int mylist) : int =
    match xs with
    | MNil -> 0
    | MCons (_, t) -> 1 + countMy t

[<EntryPoint>]
let main (_: string array) : int =
    let nums : List<int> = Cons (10, Cons (20, Cons (30, Empty)))
    let strs : List<string> = Cons ("ab", Cons ("cde", Empty))
    let ml : int mylist = MCons (1, MCons (2, MNil))
    Console.writeln (Format.int (sumList nums + sumStrLens strs + countMy ml))
    0
"@ "67" 0

    # GENB_04: Multi-recursive generic DU `Tree<'T>` with nested composition `List<Pair<int, bool>>`!
    Test-NativeJsirAndProof "GENB_04_recursive_tree_and_nested_composition" @"
module GenB04

type Pair<'A, 'B> = { First: 'A; Second: 'B }

type Tree<'T> =
    | Leaf
    | Node of Tree<'T> * 'T * Tree<'T>

type List<'T> =
    | Empty
    | Cons of 'T * List<'T>

let rec sumTree (t: Tree<int>) : int =
    match t with
    | Leaf -> 0
    | Node (l, v, r) -> sumTree l + v + sumTree r

let rec sumFlagged (xs: List<Pair<int, bool>>) : int =
    match xs with
    | Empty -> 0
    | Cons (p, t) -> (if p.Second then p.First else 0) + sumFlagged t

[<EntryPoint>]
let main (_: string array) : int =
    let tr : Tree<int> = Node (Node (Leaf, 3, Leaf), 10, Node (Leaf, 7, Leaf))
    let ps : List<Pair<int, bool>> = Cons ({ First = 5; Second = true }, Cons ({ First = 99; Second = false }, Cons ({ First = 8; Second = true }, Empty)))
    Console.writeln (Format.int (sumTree tr + sumFlagged ps))
    0
"@ "33" 0

    # GENB_05: Negative — Invariant generics (`inference-constraint-solving.md`): `Box<int>` != `Box<string>`!
    Test-Reject "GENB_05_invariant_generics_mismatch" @"
module GenB05

type Box<'T> = { Value: 'T }

let takeStrBox (b: Box<string>) : Box<string> = b

[<EntryPoint>]
let main (_: string array) : int =
    let bi : Box<int> = { Value = 5 }
    let _ = takeStrBox bi
    0
"@ "CCS0001"

    # GENB_06: Negative — Foreign `JsValue` inside generic `Box<JsValue>` cannot unify with `Box<int>` (`CCS8092`)!
    Test-Reject "GENB_06_foreign_inside_generic_box_ccs8092" @"
module GenB06

type Box<'T> = { Value: 'T }

let takeIntBox (b: Box<int>) : int = b.Value

let bad (bv: Box<JsValue>) : int = takeIntBox bv

[<EntryPoint>]
let main (_: string array) : int =
    0
"@ "CCS8092"

    # GENB_P1: ProofKernel — Record projection & copy-update beta-reduction on generic `Box<'T>` & `Pair<'A,'B>`!
    Test-NativeJsirAndProof "GENB_P1_generic_record_beta_proof" @"
module GenBP1

type Box<'T> = { Value: 'T }
type Pair<'A, 'B> = { First: 'A; Second: 'B }

prove box_proj_and_copy (x: int) (y: int) =
    require (x >= 0 && y >= 0)
    let b : Box<int> = { Value = x }
    let b2 : Box<int> = { b with Value = y }
    let p : Pair<int, int> = { First = x; Second = y }
    let p2 : Pair<int, int> = { p with Second = x + 1 }
    prove (b.Value = x && b2.Value = y && p2.First = x && p2.Second = x + 1)

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box<int> = { Value = 42 }
    Console.writeln (Format.int b.Value)
    0
"@ "42" 1

    # GENB_P2: ProofKernel — Multi-subterm structural `decreases t` on `Tree<int>` (`Node(l,v,r)` -> `l < t && r < t`)!
    Test-NativeJsirAndProof "GENB_P2_tree_multi_subterm_decreases" @"
module GenBP2

type Tree<'T> =
    | Leaf
    | Node of Tree<'T> * 'T * Tree<'T>

let rec treeSize (t: Tree<int>) : int =
    decreases t
    ensure fun r -> r >= 0 && r <= 1000000
    match t with
    | Leaf -> 0
    | Node (l, _, r) ->
        let ls = treeSize l
        let rs = treeSize r
        if ls + rs < 1000000 then 1 + ls + rs else 1000000

prove rec tree_size_nonneg (t: Tree<int>) =
    decreases t
    match t with
    | Leaf -> prove (treeSize Leaf = 0)
    | Node (l, v, r) ->
        prove (tree_size_nonneg l)
        prove (tree_size_nonneg r)
        prove (1 >= 0)

[<EntryPoint>]
let main (_: string array) : int =
    let tr : Tree<int> = Node (Node (Leaf, 1, Leaf), 2, Node (Leaf, 3, Leaf))
    Console.writeln (Format.int (treeSize tr))
    0
"@ "3" 4

    # GENB_P3: ProofKernel — Constructor disjointness on generic DU `Either<'L,'R>` (positive `<>` AND negative `=`!)
    Test-NativeJsirAndProof "GENB_P3_ctor_disjointness_positive" @"
module GenBP3

type Either<'L, 'R> =
    | Left of 'L
    | Right of 'R

prove either_disjoint (a: int) (b: int) =
    let l : Either<int, int> = Left a
    let r : Either<int, int> = Right b
    prove (l <> r)

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln "ok"
    0
"@ "ok" 1

    # GENB_P4: Negative — Constructor disjointness refutation (`Left 1 = Right 1` MUST REJECT with CCS8482!)
    Test-Reject "GENB_P4_ctor_disjointness_refute" @"
module GenBP4

type Either<'L, 'R> =
    | Left of 'L
    | Right of 'R

prove bad_eq () =
    let l : Either<int, int> = Left 1
    let r : Either<int, int> = Right 1
    prove (l = r)

[<EntryPoint>]
let main (_: string array) : int =
    0
"@ "CCS8482"

    # GENB_P5: Negative — Non-decreasing structural recursion on `Tree<int>` MUST REJECT with CCS8487!
    Test-Reject "GENB_P5_tree_non_decreasing_reject" @"
module GenBP5

type Tree<'T> =
    | Leaf
    | Node of Tree<'T> * 'T * Tree<'T>

prove rec bad_tree (t: Tree<int>) =
    decreases t
    match t with
    | Leaf -> prove (1 = 1)
    | Node (l, v, r) ->
        prove (bad_tree t)

[<EntryPoint>]
let main (_: string array) : int =
    0
"@ "CCS8487"

    Write-Host "========================================"
    Write-Host "Phase B Generic Records & DUs E2E: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
