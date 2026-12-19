# Adversarial Red-Team Battery (Round 1) for Closed-Set Type Constraints & Static Type Matching
# Attacks every subtle corner of spec/closed-set-type-constraints.md (v14) and the 9 Cardinal Sins.

param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_cs_rt_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp -Force | Out-Null

$passed = 0
$failed = 0

function Assert-RT([string]$Name, [bool]$Cond, [string]$Detail) {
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

function RT-PosNative([string]$Name, [string]$Code, [string]$ExpectedOut) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $irFile  = Join-Path $tmp "$Name.mlir"
    $exeFile = Join-Path $tmp "$Name.exe"
    $mjsFile = Join-Path $tmp "$Name.mjs"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-RT $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    $rIr = Run-Proc $ClefExe @("compile", $srcFile, "--emit-ir", "-o", $irFile)
    if ($rIr.ExitCode -ne 0) {
        Assert-RT $Name $false "emit-ir failed: $($rIr.Stderr)"
        return
    }
    $irText = [System.IO.File]::ReadAllText($irFile)
    if ($irText -match "unrealized_conversion_cast" -or $irText -match "NK_TYPE_MATCH") {
        Assert-RT $Name $false "forbidden IR leak in MLIR"
        return
    }
    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) {
        Assert-RT $Name $false "native compile failed: $($rBin.Stderr)"
        return
    }
    $rRun = Run-Proc $exeFile @()
    $out = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $out -ne $ExpectedOut) {
        Assert-RT $Name $false "native run rc=$($rRun.ExitCode) out='$out' expected='$ExpectedOut'"
        return
    }
    [System.IO.File]::WriteAllText($srcFile, $Code.Replace('[<EntryPoint>]', ''), [System.Text.UTF8Encoding]::new($false))
    $rJs = Run-Proc $ClefExe @("compile", $srcFile, "--target", "jsir", "-o", $mjsFile)
    if ($rJs.ExitCode -ne 0) {
        Assert-RT $Name $false "jsir failed: $($rJs.Stderr)"
        return
    }
    $rNode = Run-Proc "node" @("--input-type=module", "-e", 'import {pathToFileURL} from "node:url"; const m = await import(pathToFileURL(process.argv[1])); process.exitCode = m.main([]);', $mjsFile)
    $jsOut = $rNode.Stdout.Trim()
    if ($rNode.ExitCode -ne 0 -or $jsOut -ne $ExpectedOut) {
        Assert-RT $Name $false "jsir node run rc=$($rNode.ExitCode) out='$jsOut' expected='$ExpectedOut' err=$($rNode.Stderr)"
        return
    }
    Assert-RT $Name $true ""
}

function RT-NegDiag([string]$Name, [string]$Code, [string]$ExpectedCode) {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $rJson = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis", "--diag-format", "json")
    $combined = "$($rJson.Stdout)`n$($rJson.Stderr)"
    $ok = ($rJson.ExitCode -ne 0) -and ($combined -match [regex]::Escape($ExpectedCode))
    Assert-RT "$Name ($ExpectedCode)" $ok "rc=$($rJson.ExitCode), expected=$ExpectedCode, out=$combined"
}

function RT-WarnDiag([string]$Name, [string]$Code, [string]$ExpectedCode) {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $rJson = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis", "--diag-format", "json")
    $combined = "$($rJson.Stdout)`n$($rJson.Stderr)"
    $ok = ($rJson.ExitCode -eq 0) -and ($combined -match [regex]::Escape($ExpectedCode))
    Assert-RT "$Name ($ExpectedCode)" $ok "rc=$($rJson.ExitCode), expected=$ExpectedCode, out=$combined"
}

try {
    # RT01a: Agreeing incomparable overlap MUST BE ACCEPTED (priority-kept gluing)
    RT-PosNative "RT01a_AgreeingOverlapAccepted" @'
module RT01a
let f<'A, 'B, 'T when 'A : (int | string) and 'B : (int | bool) and 'T : ('A | 'B)> (x: 'T) : int =
    match 'T with
    | 'A -> 42
    | 'B -> 42

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f<int, int, int> 1 + f<string, bool, bool> true))
    0
'@ "84"

    # RT01b: 3-arm overlap where arm 0 & 1 agree but arm 2 disagrees on uncovered overlap -> CCS8509
    RT-NegDiag "RT01b_ThreeArmDisagreeingOverlap" @'
module RT01b
let f<'A, 'B, 'C, 'T when 'A : (int | string) and 'B : (int | bool) and 'C : (int | char) and 'T : ('A | 'B | 'C)> (x: 'T) : int =
    match 'T with
    | 'A -> 1
    | 'B -> 1
    | 'C -> 2
'@ "CCS8509"

    # RT02: Nested arm re-matching dead 64-bit world inside 32-bit-only complement -> CCS8508
    RT-NegDiag "RT02_NestedDeadWorldUnreachable" @'
module RT02
let f<'T when 'T : (int | float)> (x: 'T) : int =
    match 'T with
    | int when Platform.is64Bit -> x + 1
    | int | float ->
        match 'T with
        | int when Platform.is64Bit -> x + 99
        | int -> x + 2
        | float -> 3
'@ "CCS8508"

    # RT03a: 3-hop relational DAG 'A -> 'B -> 'C works cleanly
    RT-PosNative "RT03a_ThreeHopRelationalDag" @'
module RT03a
let f<'A, 'B, 'C when 'A : (int | bool) and 'B : ('A | string) and 'C : ('B | char)> (x: 'C) : int =
    match 'C with
    | int -> x + 10
    | bool -> if x then 20 else 21
    | string -> String.length x
    | char -> 30

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f<int, int, int> 5 + f<bool, string, string> "abc" + f<bool, bool, char> 'z'))
    0
'@ "48"

    # RT03b: 3-hop transitive cycle 'A -> 'B -> 'C -> 'A -> CCS8511
    RT-NegDiag "RT03b_ThreeHopCycleRejected" @'
module RT03b
let bad<'A, 'B, 'C when 'A : ('B | int) and 'B : ('C | string) and 'C : ('A | bool)> (x: 'A) : int = 0
'@ "CCS8511"

    # RT04a: Forward rigid-outer collision at declaration site ('T : (Option<'U> | Option<int>)) -> CCS8511
    RT-NegDiag "RT04a_ForwardRigidOuterCollision" @'
module RT04a
let bad<'U, 'T when 'T : (Option<'U> | Option<int>)> (x: 'T) : int = 0
'@ "CCS8511"

    # RT04b: Multi-arg rigid-outer collision ('T : (Result<'U, int> | Result<string, 'V>)) -> CCS8511
    RT-NegDiag "RT04b_MultiArgRigidOuterCollision" @'
module RT04b
let bad<'U, 'V, 'T when 'T : (Result<'U, int> | Result<string, 'V>)> (x: 'T) : int = 0
'@ "CCS8511"

    # RT05a: Cyclic type abbreviation -> CCS8511
    RT-NegDiag "RT05a_CyclicAbbreviation" @'
module RT05a
type A<'T> = B<'T>
type B<'T> = A<'T>
let f (x: A<int>) : int = 0
'@ "CCS8511"

    # RT05b: Self-referential constraint 'T : ('T | int) -> CCS8511
    RT-NegDiag "RT05b_SelfReferentialConstraint" @'
module RT05b
let bad<'T when 'T : ('T | int)> (x: 'T) : int = 0
'@ "CCS8511"

    # RT06a: Duplicate member in closed set ('T : (int | int)) -> CCS8511
    RT-NegDiag "RT06a_DuplicateClosedSetMember" @'
module RT06a
let bad<'T when 'T : (int | int)> (x: 'T) : int = 0
'@ "CCS8511"

    # RT06b: Wildcard _ inside member ('T : (Option<_> | int)) -> CCS8511
    RT-NegDiag "RT06b_NestedWildcardInMember" @'
module RT06b
let bad<'T when 'T : (Option<_> | int)> (x: 'T) : int = 0
'@ "CCS8511"

    # RT07: Width-named type nested inside constructed member ('T : (Option<int32> | string)) -> CCS8706
    RT-NegDiag "RT07_NestedWidthNamedForbidden" @'
module RT07
let bad<'T when 'T : (Option<int32> | string)> (x: 'T) : int = 0
'@ "CCS8706"

    # RT08: Value-level & nested inside tuple & DU patterns
    RT-PosNative "RT08_NestedAmpValuePatterns" @'
module RT08
type Pair = | P of int * int
let score (p: Pair) : int =
    match p with
    | P (a & 10, b & 20) -> a + b + 1
    | P (a & x, b) -> a + x + b

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (score (P (10, 20)) + score (P (3, 4))))
    0
'@ "41"

    # RT09: Arbitrary-arity (> 3 typars: 5 typars!) distinct specializations don't collide
    RT-PosNative "RT09_FiveTyparArbitraryArityMono" @'
module RT09
let tag5<'A, 'B, 'C, 'D, 'E when 'A : (int | bool) and 'B : (int | bool) and 'C : (int | bool) and 'D : (int | bool) and 'E : (int | string)> (a: 'A) (b: 'B) (c: 'C) (d: 'D) (e: 'E) : int =
    let s1 = match 'A with | int -> a | bool -> if a then 1 else 0
    let s5 = match 'E with | int -> e * 10 | string -> String.length e
    s1 + s5

[<EntryPoint>]
let main (_: string array) : int =
    let r1 = tag5<int, int, int, int, int> 2 0 0 0 4
    let r2 = tag5<int, int, int, int, string> 2 0 0 0 "hello"
    Console.writeln (Format.int (r1 + r2))
    0
'@ "49"

    # RT10: Unresolved phantom closed-set typar at call site MUST emit CCS8506 (never silent TY_INT!)
    RT-NegDiag "RT10_UnresolvedPhantomClosedSetNeedsExpected" @'
module RT10
let sizeTag<'T when 'T : (int | string)> () : int =
    match 'T with
    | int -> 8
    | string -> 16
let bad () : int = sizeTag ()
'@ "CCS8506"

    # RT11: Generic record closed-set constraint violation at instantiation site -> CCS8502
    RT-NegDiag "RT11_GenericRecordClosedSetViolation" @'
module RT11
type Box<'T when 'T : (int | string)> = { Val: 'T }
let bad (b: Box<bool>) : int = 0
'@ "CCS8502"

    # RT12: Positive carried `with law-list` discharges cleanly in Tier 2!
    RT-PosNative "RT12_PositiveCarriedLawDischarged" @'
module RT12
prove reflId<'T> (x: 'T) = ensure (x = x)
let ok<'T when 'T : (int | bool) with reflId> (x: 'T) : int =
    match 'T with
    | int -> x + 1
    | bool -> if x then 10 else 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (ok 41 + ok true))
    0
'@ "52"

    # RT13: Dead-on-64-bit platform arm (`when not Platform.is64Bit`) STILL type-checked at def-site (exact CCS0001)!
    RT-NegDiag "RT13_DeadOn64BitArmTypeErrorCaught" @'
module RT13
let bad<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when Platform.is64Bit -> x + 1
    | int -> String.length x
    | string -> String.length x
'@ "CCS0001"

    # RT14: CE 5-level strict ordering: Concrete (4) > Parametric (3) > Closed-Set (2) > Unconstrained (1)
    RT-PosNative "RT14_CeFiveLevelStrictOrdering" @'
module RT14
type Acc = { mutable Total: int }
module OrderUi : ceFlatYield, ceImplicitYield =
    let Init () : Acc = { Total = 0 }
    let Run (a: Acc) : int = a.Total
    [<CeOp("YieldInto")>]
    let YieldExact (a: Acc) (n: int) : unit = a.Total <- a.Total + 100
    [<CeOp("YieldInto")>]
    let YieldOpt<'A> (a: Acc) (o: Option<'A>) : unit = a.Total <- a.Total + 20
    [<CeOp("YieldInto")>]
    let YieldClosed<'V when 'V : (int | string | Option<int>)> (a: Acc) (v: 'V) : unit =
        let d = match 'V with | int -> 1 | string -> 3 | Option<int> -> 5
        a.Total <- a.Total + d
    [<CeOp("YieldInto")>]
    let YieldAny<'A> (a: Acc) (v: 'A) : unit = a.Total <- a.Total + 999

let run () : int =
    OrderUi {
        7
        Some 9
        "hi"
    }

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run ()))
    0
'@ "123"

    # RT15: ProofKernel Cardinal Sin #9 symmetry inside match 'T with contracts
    RT-PosNative "RT15_ProofKernelSymmetryInTypeMatch" @'
module RT15
let symCheck<'T when 'T : (int | bool)> (x: 'T) : int =
    ensure (fun r -> 0 <= r)
    match 'T with
    | int -> if 0 <= x then x else 0
    | bool -> if x then 1 else 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (symCheck 10 + symCheck (-5) + symCheck true))
    0
'@ "11"

    # RT16 (Audit P0-1): Unary `&x` must NOT compile as bitwise NOT `~~~x`
    RT-PosNative "RT16_UnaryAmpNotBitwiseNot" @'
module RT16
let passAddr (x: int) : int = &x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (passAddr 42))
    0
'@ "42"

    # RT17 (Audit P0-3): `match 'T with` wrapped in `( ... : int )` must NOT bypass def-site exhaustiveness check
    RT-NegDiag "RT17_TypeAnnotMatchNotBypassed" @'
module RT17
let bad<'T when 'T : (int | string)> (x: 'T) : int =
    (match 'T with
     | int -> x + 1 : int)
'@ "CCS8507"

    # RT18a (Audit P0-5): Nested `match 'U with` inside static `when` guard evaluates cleanly
    RT-PosNative "RT18a_NestedMatchInStaticGuard" @'
module RT18a
let sel<'T, 'U when 'T : (int | bool) and 'U : (int | bool)> (x: 'T) (y: 'U) : int =
    match 'T with
    | int when (match 'U with | int -> true | bool -> false) -> x + 10
    | int -> x + 1
    | bool -> if x then 100 else 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (sel 5 0 + sel 5 false + sel true 0))
    0
'@ "121"

    # RT18b (Audit P0-5): Impure/runtime expression inside nested `match 'U with` in `when` guard -> CCS8503
    RT-NegDiag "RT18b_ImpureNestedMatchInGuard" @'
module RT18b
let bad<'T, 'U when 'T : (int | bool) and 'U : (int | bool)> (x: 'T) (y: 'U) (flag: bool) : int =
    match 'T with
    | int when (match 'U with | int -> flag | bool -> false) -> x
    | int -> 0
    | bool -> 1
'@ "CCS8503"

    # RT19a (Audit P0-6): Dependent constructed member `'B : (Option<'A> | bool)` works natively
    RT-PosNative "RT19a_DependentConstructedRelational" @'
module RT19a
let f<'A, 'B when 'A : (int | string) and 'B : (Option<'A> | bool)> (a: 'A) (b: 'B) : int =
    match 'B with
    | bool -> if b then 1 else 0
    | Option<'A> ->
        match b with
        | Some _ -> 10
        | None -> 2

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 1 (Some 7) + f "hi" true))
    0
'@ "11"

    # RT19b (Audit P0-6): Dependent constructed member rejects mismatched `Option<bool>` -> CCS8502
    RT-NegDiag "RT19b_DependentConstructedRejected" @'
module RT19b
let f<'A, 'B when 'A : (int | string) and 'B : (Option<'A> | bool)> (a: 'A) (b: 'B) : int =
    match 'B with
    | bool -> if b then 1 else 0
    | Option<'A> -> 10

let bad () : int = f 1 (Some true)
'@ "CCS8502"

    # RT20a (Audit P0-8): Invalid concrete abbreviation inside `closed-member` (`Option<Num<bool>>`) -> CCS8502
    RT-NegDiag "RT20a_AbbrevBadConcreteInMember" @'
module RT20a
type Num<'T when 'T : (int | float)> = 'T
let bad<'X when 'X : (Option<Num<bool>> | int)> (x: 'X) : int = 0
'@ "CCS8502"

    # RT20b (Audit P0-8): Unconstrained outer typar inside abbreviation in `closed-member` (`Option<Num<'U>>`) -> CCS8502
    RT-NegDiag "RT20b_AbbrevUnconstrainedTyparInMember" @'
module RT20b
type Num<'T when 'T : (int | float)> = 'T
let bad<'U, 'X when 'X : (Option<Num<'U>> | int)> (x: 'X) : int = 0
'@ "CCS8502"

    # RT21 (Audit P0-9): Intersecting multiple relational constraints on `'T`
    RT-PosNative "RT21_MultiRelationalIntersection" @'
module RT21
let f<'A, 'B, 'T when 'A : (int | string) and 'B : (int | bool) and 'T : ('A | int) and 'T : ('B | int)> (a: 'A) (b: 'B) (t: 'T) : int =
    match 'T with
    | int -> t + 5

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f "x" true 37))
    0
'@ "42"

    # RT22 (Audit P0-10): Signature promoted abbreviation + alpha-renamed typar widening accepted
    RT-PosNative "RT22_SigAbbrevAndAlphaRenaming" @'
module RT22
type Num<'T when 'T : (int | bool)> = 'T
signature Ops =
    val score : Num<'U> -> int
end
module Ops : Ops =
    let score<'A when 'A : (int | bool | string)> (x: 'A) : int =
        match 'A with
        | int -> x
        | bool -> if x then 1 else 0
        | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (Ops.score 40 + Ops.score true))
    0
'@ "41"

    # RT23a (Audit P0-12): Outer unannotated lambda param used ONLY outside `match 'T with` has zero false positive!
    RT-PosNative "RT23a_UntouchableOuterNoFalsePositive" @'
module RT23a
let apply (f: int -> int) (x: int) : int = f x
let work<'T when 'T : (int | bool)> (t: 'T) : int =
    let g = fun y ->
        let baseV = y + 1
        let d = match 'T with | int -> t | bool -> if t then 10 else 0
        baseV + d
    apply g 5

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (work 3 + work true))
    0
'@ "25"

    # RT24a (Audit P0-13): `id None` on ambiguous Option closed set -> CCS8506
    RT-NegDiag "RT24a_NoneDeferralAmbiguous" @'
module RT24a
let idOpt<'T when 'T : (Option<int> | Option<string>)> (x: 'T) : int =
    match 'T with
    | Option<int> -> 1
    | Option<string> -> 2

let bad () : int = idOpt None
'@ "CCS8506"

    # RT24b (Audit P0-13): Escaping closed-set function value `let g = f` without monomorphization -> CCS8506
    RT-NegDiag "RT24b_EscapingClosedSetFnValue" @'
module RT24b
let f<'T when 'T : (int | bool)> (x: 'T) : int =
    match 'T with | int -> x | bool -> 1

let bad () : int =
    let g = f
    0
'@ "CCS8506"

    # RT25 (Audit P0-15): CE overloads `Box<int>` vs `Box<string>` disambiguate cleanly
    RT-PosNative "RT25_GenericBoxCeDisambiguation" @'
module RT25
type Box<'T> = { Val: 'T }
type Acc = { mutable Sum: int }
module BoxUi : ceFlatYield, ceImplicitYield =
    let Init () : Acc = { Sum = 0 }
    let Run (a: Acc) : int = a.Sum
    [<CeOp("YieldInto")>]
    let YieldIntBox (a: Acc) (b: Box<int>) : unit = a.Sum <- a.Sum + b.Val
    [<CeOp("YieldInto")>]
    let YieldStrBox (a: Acc) (b: Box<string>) : unit = a.Sum <- a.Sum + String.length b.Val

let run () : int =
    let bi : Box<int> = { Val = 30 }
    let bs : Box<string> = { Val = "hello" }
    BoxUi {
        bi
        bs
    }

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run ()))
    0
'@ "35"

    # RT26 (Audit P0-16): Independent unscrutinized phantom typars factorized (`4*4*4*4*2 = 512 > 256` works cleanly!)
    RT-PosNative "RT26_IndependentPhantomFactorization" @'
module RT26
let onlyT<'T, 'P1, 'P2, 'P3, 'P4
    when 'T : (int | bool)
     and 'P1 : (int | bool | string | char)
     and 'P2 : (int | bool | string | char)
     and 'P3 : (int | bool | string | char)
     and 'P4 : (int | bool | string | char)>
    (x: 'T) (p1: 'P1) (p2: 'P2) (p3: 'P3) (p4: 'P4) : int =
    match 'T with
    | int -> x + 1
    | bool -> if x then 10 else 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (onlyT 41 1 true "a" 'c'))
    0
'@ "42"

    # RT27 (Audit P1-4): Module-qualified explicit type arguments `Mod.pick<int> 5`
    RT-PosNative "RT27_ModQualifiedExplicitTypeArgs" @'
module RT27
module Util =
    let pick<'T when 'T : (int | bool)> (x: 'T) : int =
        match 'T with | int -> x + 10 | bool -> 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (Util.pick<int> 32))
    0
'@ "42"

    # RT28 (Audit P1-6): Shared rigid outer `'U` (`Pair<'U,'U> | Pair<int, string>`) is disjoint & accepted!
    RT-PosNative "RT28_SharedRigidOuterDisjointAccepted" @'
module RT28
type Pair<'A, 'B> = { Fst: 'A; Snd: 'B }
let tag<'U, 'T when 'T : (Pair<'U, 'U> | Pair<int, string>)> (p: 'T) : int =
    match 'T with
    | Pair<'U, 'U> -> 10
    | Pair<int, string> -> p.Fst + String.length p.Snd

[<EntryPoint>]
let main (_: string array) : int =
    let p1 : Pair<bool, bool> = { Fst = true; Snd = false }
    let p2 : Pair<int, string> = { Fst = 30; Snd = "hi" }
    Console.writeln (Format.int (tag p1 + tag p2))
    0
'@ "42"

    # RT29 (Audit P1-7): `npglued` agreeing overlap containing `let` bindings accepted
    RT-PosNative "RT29_NpgluedWithLetAccepted" @'
module RT29
let glue<'A, 'B when 'A : (int | bool) and 'B : (int | bool)> (a: 'A) (b: 'B) : int =
    match 'A, 'B with
    | (int, _) ->
        let k = 7
        k + 3
    | (_, int) ->
        let k = 7
        k + 3
    | (bool, bool) -> 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (glue 1 2 + glue false 2 + glue true false))
    0
'@ "21"

    # RT30 (Audit P1-8): Parameterized abbreviation with constructed RHS (`OptNum<'T> = Option<'T>`)
    RT-PosNative "RT30_ConstructedRhsAbbrev" @'
module RT30
type OptNum<'T when 'T : (int | bool)> = Option<'T>
let getOr0<'T> (x: OptNum<'T>) : int =
    match x with
    | None -> 0
    | Some v ->
        match 'T with
        | int -> v
        | bool -> if v then 1 else 0

[<EntryPoint>]
let main (_: string array) : int =
    let o1 : Option<int> = Some 41
    let o2 : Option<bool> = Some true
    Console.writeln (Format.int (getOr0 o1 + getOr0 o2))
    0
'@ "42"

    # RT31 (Audit P1-9): Growing polymorphic recursion via generic record `Box<Box<'T>>` -> CCS8513
    RT-NegDiag "RT31_GenericRecordPolyRecRejected" @'
module RT31
type Box<'T> = { Val: 'T }
let rec grow<'T> (n: int) (x: 'T) : int =
    if n <= 0 then 0
    else
        let b : Box<'T> = { Val = x }
        grow (n - 1) b
'@ "CCS8513"

    # RT32 (Audit P0-11): Qualified `Laws.nonNeg` carried law + generic record carried law
    RT-PosNative "RT32_QualifiedAndRecordCarriedLaw" @'
module RT32
module Laws =
    prove nonNeg<'T> (x: 'T) =
        ensure (1 > 0)

type Holder<'T when 'T : (int | bool) with Laws.nonNeg> = { Item: 'T }

let useHolder (h: Holder<int>) : int = h.Item + 2

[<EntryPoint>]
let main (_: string array) : int =
    let h : Holder<int> = { Item = 40 }
    Console.writeln (Format.int (useHolder h))
    0
'@ "42"

    # RT33 (Audit R2 P0-1): `match 'T with` inside unary `-`, mutable assign, record field assign, and `invariant`
    RT-PosNative "RT33_MatchInsideUnaryAndAssignField" @'
module RT33
type Box = { mutable V: int }
let f<'T when 'T : (int | bool)> (x: 'T) : int =
    let b : Box = { V = 0 }
    let mutable acc = 0
    acc <- -(match 'T with | int -> -x | bool -> if x then -10 else 0)
    b.V <- match 'T with | int -> x + 1 | bool -> if x then 20 else 1
    acc + b.V

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 5 + f true))
    0
'@ "41"

    # RT34 (Audit R2 P0-2): JSIR + Native execution of `&` value patterns with constructors, tuples, and nested `&` inside ctors
    RT-PosNative "RT34_JsirAndPatWithCtorAndTuple" @'
module RT34
type PairDu =
    | P of (int * int)
    | Empty

let testOpt (o: Option<int>) : int =
    match o with
    | Some x & whole ->
        match whole with
        | Some y -> x + y
        | None -> -999
    | None -> 7

let testTup (t: int * int) : int =
    match t with
    | (1, y) & p ->
        let (a, b) = p
        a + b + y
    | _ -> 3

let testDu (d: PairDu) : int =
    match d with
    | P (a & 10, b & 20) -> a + b
    | P _ -> 2
    | Empty -> 0

[<EntryPoint>]
let main (_: string array) : int =
    let r = testOpt (Some 5) + testOpt None + testTup (1, 4) + testTup (2, 4) + testDu (P (10, 20)) + testDu (P (10, 99))
    Console.writeln (Format.int r)
    0
'@ "61"

    # RT35a (Audit R2 P0-3): `npglued` rejects differing `match` arm patterns in incomparable overlap -> CCS8509
    RT-NegDiag "RT35a_NpgluedDiffMatchPatternRejected" @'
module RT35a
let bad<'A, 'B when 'A : (int | bool) and 'B : (int | bool)> (a: 'A) (b: 'B) (z: int) : int =
    match 'A, 'B with
    | (int, _) -> match z with | 0 -> 1 | _ -> 2
    | (_, int) -> match z with | 99 -> 1 | _ -> 2
    | (bool, bool) -> 3
'@ "CCS8509"

    # RT35b (Audit R2 P0-3): `npglued` rejects differing lambda parameter names in incomparable overlap -> CCS8509
    RT-NegDiag "RT35b_NpgluedDiffLambdaParamRejected" @'
module RT35b
let apply2 (f: int -> int -> int) : int = f 10 1
let bad<'A, 'B when 'A : (int | bool) and 'B : (int | bool)> (a: 'A) (b: 'B) : int =
    match 'A, 'B with
    | (int, _) -> apply2 (fun x y -> x)
    | (_, int) -> apply2 (fun y x -> x)
    | (bool, bool) -> 0
'@ "CCS8509"

    # RT36 (Audit R2 P0-4): Guard-position `match 'U with` on unconstrained `'U` MUST fire CCS8512!
    RT-NegDiag "RT36_GuardPositionBadScrutineeRejected" @'
module RT36
let bypass<'T, 'U when 'T : (int | bool)> (x: 'T) (y: 'U) : int =
    match 'T with
    | int when (match 'U with | _ -> true) -> x
    | bool -> 0
'@ "CCS8512"

    # RT37 (Audit R2 P0-5): Vacuous relational instantiation space (`I = ∅`) MUST fire CCS8502!
    RT-NegDiag "RT37_VacuousRelationalSpaceRejected" @'
module RT37
let bad<'A, 'T when 'A : (int | string) and 'T : ('A | float) and 'T : (bool | char)> (x: 'T) : int =
    match 'T with
    | int -> x
'@ "CCS8502"

    # RT38a (Audit R2 P0-6): Constrained abbreviation on unconstrained body typar `let y : Num<'X> = x` -> CCS8502
    RT-NegDiag "RT38a_AbbrevOnUnconstrainedBodyTypar" @'
module RT38a
type Num<'T when 'T : (int | float)> = 'T
let bad<'X> (x: 'X) : 'X =
    let y : Num<'X> = x
    y
'@ "CCS8502"

    # RT38b (Audit R2 P0-6): Constrained abbreviation in generic record field promoted & enforced -> CCS8502
    RT-NegDiag "RT38b_AbbrevInGenericRecordFieldPromoted" @'
module RT38b
type Num<'T when 'T : (int | float)> = 'T
type Box<'T> = { Val: Num<'T> }
let bad () : int =
    let b : Box<bool> = { Val = true }
    0
'@ "CCS8502"

    # RT38c (Audit R2 P0-6): Concrete abbreviation with failing carried law -> CCS8510
    RT-NegDiag "RT38c_ConcreteAbbrevCarriedLawFailed" @'
module RT38c
prove badLaw<'T> (x: 'T) =
    ensure (1 = 2)
type PosNum<'T when 'T : (int | string) with badLaw> = 'T
let f (x: PosNum<int>) : int = x
'@ "CCS8510"

    # RT39a (Audit R2 P1-1): Valid dependent disjoint members `'A:(int|string) and 'T:(Option<'A> | Option<bool>)` ACCEPTED!
    RT-PosNative "RT39a_DependentDisjointMembersAccepted" @'
module RT39a
let f<'A, 'T when 'A : (int | string) and 'T : (Option<'A> | Option<bool>)> (a: 'A) (t: 'T) : int =
    match 'T with
    | Option<'A> -> 10
    | Option<bool> -> 32

[<EntryPoint>]
let main (_: string array) : int =
    let o1 : Option<int> = Some 1
    let o2 : Option<bool> = Some true
    Console.writeln (Format.int (f 5 o1 + f "x" o2))
    0
'@ "42"

    # RT39b (Audit R2 P1-1): Robinson occurs check makes `'T:(Option<'U> | Option<Option<'U>>)` disjoint & ACCEPTED!
    RT-PosNative "RT39b_OccursCheckDisjointAccepted" @'
module RT39b
let depth<'U, 'T when 'T : (Option<'U> | Option<Option<'U>>)> (u: 'U) (t: 'T) : int =
    match 'T with
    | Option<'U> -> 10
    | Option<Option<'U>> -> 32

[<EntryPoint>]
let main (_: string array) : int =
    let o1 : Option<int> = Some 1
    let o2 : Option<Option<int>> = Some (Some 2)
    Console.writeln (Format.int (depth 0 o1 + depth 0 o2))
    0
'@ "42"

    # RT40 (Audit R2 P1-2): Chained wrapper abbreviation `Wrap<'T> = Num<'T>` enforced -> CCS8502
    RT-NegDiag "RT40_ChainedWrapperAbbrevEnforced" @'
module RT40
type Num<'T when 'T : (int | float)> = 'T
type Wrap<'T> = Num<'T>
let bad (x: Wrap<bool>) : int = 0
'@ "CCS8502"

    # RT41 (Audit R2 P1-3): Bidirectionally-typed lambda param is touchable inside `match 'T with` (zero false CCS8505)!
    RT-PosNative "RT41_BidirectionalLambdaNotUntouchable" @'
module RT41
type Counter = { Value: int }
let applyCounter (f: Counter -> int) (c: Counter) : int = f c
let run<'T when 'T : (int | bool)> (x: 'T) (c: Counter) : int =
    applyCounter (fun inst ->
        match 'T with
        | int -> inst.Value + x
        | bool -> if x then inst.Value + 1 else inst.Value) c

[<EntryPoint>]
let main (_: string array) : int =
    let c : Counter = { Value = 20 }
    Console.writeln (Format.int (run 1 c + run true c))
    0
'@ "42"

    # RT42 (Audit R2 P1-5): Sealed-module external call enforces narrower signature `val` constraint -> CCS8502!
    RT-NegDiag "RT42_SealedModuleExternalCallEnforcesSig" @'
module RT42
signature Ops =
    val score<'T when 'T : (int | bool)> : 'T -> int
end
module Ops : Ops =
    let score<'T when 'T : (int | bool | string)> (x: 'T) : int =
        match 'T with
        | int -> x
        | bool -> if x then 1 else 0
        | string -> String.length x

let bad () : int = Ops.score "hello"
'@ "CCS8502"

    # RT43 (Audit R3 P0-1 & R11 P2-3): Carried law with real operator witness `with Assoc(+)` beta-reduces & proves!
    RT-PosNative "RT43_CarriedLawWithWitnessArgs" @'
module RT43

prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
    ensure (op (op a b) c = op a (op b c))

let combine<'T when 'T : (int) with Assoc(+)> (x: 'T) : int =
    x + 38

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (combine 4))
    0
'@ "42"

    # RT43b (Audit R11 P2-3): Non-associative operator witness `with Assoc(-)` rejected -> CCS8510!
    RT-NegDiag "RT43b_CarriedLawNonAssocWitnessRejected" @'
module RT43b

prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
    ensure (op (op a b) c = op a (op b c))

let bad<'T when 'T : (int) with Assoc(-)> (x: 'T) : int = x
'@ "CCS8510"

    # RT43c (Audit R11 P2-3): Ill-typed operator witness `with Assoc(+)` on `bool` rejected -> CCS8510!
    RT-NegDiag "RT43c_CarriedLawIllTypedWitnessOnBoolRejected" @'
module RT43c

prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
    ensure (op (op a b) c = op a (op b c))

let bad<'T when 'T : (int | bool) with Assoc(+)> (x: 'T) : int = 0
'@ "CCS8510"

    # RT44a (Audit R3 P0-2): Chained wrapper abbreviation in generic record field declared BEFORE wrapper enforces constraint!
    RT-NegDiag "RT44a_ForwardChainedAbbrevInGenericRecord" @'
module RT44a

type Box<'T> = { Val: Wrap<'T> }
type Wrap<'T> = Num<'T>
type Num<'T when 'T : (int | bool)> = 'T

let bad (b: Box<string>) : int = 0
'@ "CCS8502"

    # RT44b (Audit R3 P0-2): Standalone abbreviation duplicate member via alias rejected with CCS8511!
    RT-NegDiag "RT44b_StandaloneAbbrevDuplicateViaAlias" @'
module RT44b

type IntAlias = int
type Bad<'T when 'T : (int | IntAlias)> = 'T

let main () : int = 0
'@ "CCS8511"

    # RT45a (Audit R3 P0-3): Generic function with `NK_TY_ANNOT`, `NK_LET_TUP`, and `NK_INTERP_STR` containing `match 'T with`!
    RT-PosNative "RT45a_CloneAnnotLetTupInterpStr" @'
module RT45a

let fmt<'T when 'T : (int | string)> (p: 'T * int) : int =
    let (v, n) = p
    let k : int = ((match 'T with | int -> v + n | string -> String.length v + n) : int)
    let s = $"val={(match 'T with | int -> v | string -> String.length v)}"
    k + String.length s

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (fmt (5, 2) * 100 + fmt ("hi", 3)))
    0
'@ "1210"

    # RT46a (Audit R3 P0-4): 4-typar generic record `Quad<'A,'B,'C,'D>` distinguishes 4th type arg without collision!
    RT-PosNative "RT46a_FourTyparGenericRecordDistinct" @'
module RT46a

type Quad<'A, 'B, 'C, 'D when 'D : (int | bool)> = { A: 'A; B: 'B; C: 'C; D: 'D }

[<EntryPoint>]
let main (_: string array) : int =
    let q1 : Quad<int, int, int, int> = { A = 1; B = 2; C = 3; D = 42 }
    let q2 : Quad<int, int, int, bool> = { A = 1; B = 2; C = 3; D = true }
    Console.writeln (Format.int (q1.D * 10 + (if q2.D then 1 else 0)))
    0
'@ "421"

    # RT46b (Audit R3 P0-4): 4-typar generic record rejects invalid 4th type arg -> CCS8502!
    RT-NegDiag "RT46b_FourTyparGenericRecordConstraintReject" @'
module RT46b

type Quad<'A, 'B, 'C, 'D when 'D : (int | bool)> = { A: 'A; B: 'B; C: 'C; D: 'D }

let bad (q: Quad<int, int, int, string>) : int = 0
'@ "CCS8502"

    # RT47 (Audit R3 P0-5): Guard-position integer comparison over nested `match 'U with` selects exact arm in Native & JSIR!
    RT-PosNative "RT47_GuardIntComparisonNestedTypeMatch" @'
module RT47

let pick<'T, 'U when 'T : (int | string) and 'U : (bool | float)> (x: 'T) (u: 'U) : int =
    match 'T with
    | int when (match 'U with | bool -> 1 | float -> 2) = 1 -> x + 10
    | int -> x + 20
    | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (pick 5 true * 1000 + pick 5 1.5 * 10 + pick "abc" true))
    0
'@ "15253"

    # RT48 (Audit R3 P1-1): Relational outer-parametric collision `'A:(Option<'U>|int) and 'B:('A|Option<int>)` -> CCS8511!
    RT-NegDiag "RT48_RelationalOuterParamCollision" @'
module RT48

let f<'U, 'A, 'B when 'A : (Option<'U> | int) and 'B : ('A | Option<int>)> (x: 'A) (y: 'B) : int = 0
'@ "CCS8511"

    # RT49a (Audit R3 P1-2): `npglued` rejects differing explicit type args `tagOf<int> ()` vs `tagOf<string> ()` -> CCS8509!
    RT-NegDiag "RT49a_NpgluedRejectsDiffExplicitTypeArgs" @'
module RT49a

let tagOf<'X when 'X : (int | string)> () : int =
    match 'X with
    | int -> 1
    | string -> 2

let bad<'T, 'U when 'T : (int | bool) and 'U : (int | bool)> (x: 'T) (y: 'U) : int =
    match ('T, 'U) with
    | (int, _) -> tagOf<int> ()
    | (_, int) -> tagOf<string> ()
    | (bool, bool) -> 0
'@ "CCS8509"

    # RT49b (Audit R3 P1-2): `npglued` handles `let _ = 1` wildcard binding cleanly without OOB!
    RT-PosNative "RT49b_NpgluedWildcardLet" @'
module RT49b

let ok<'T, 'U when 'T : (int | bool) and 'U : (int | bool)> (x: 'T) (y: 'U) : int =
    match ('T, 'U) with
    | (int, _) ->
        let _ = 1
        7
    | (_, int) ->
        let _ = 1
        7
    | (bool, bool) -> 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (ok 1 2 * 10 + ok false true))
    0
'@ "70"

    # RT50 (Audit R3 P1-3): Chained wrapper abbreviation on unconstrained body typar rejected -> CCS8502!
    RT-NegDiag "RT50_ChainedWrapperAbbrevBodyCheck" @'
module RT50

type Num<'T when 'T : (int | bool)> = 'T
type Wrap<'T> = Num<'T>

let bad<'X> (x: 'X) : int =
    let y : Wrap<'X> = x
    0
'@ "CCS8502"

    # RT51 (Audit R3 P2-2): Forward-dependent relational constraint prunes impossible `'T = string` cleanly!
    RT-PosNative "RT51_ForwardRelationalPruning" @'
module RT51

let f<'T, 'U when 'T : (int | string) and 'U : ('T | float) and 'U : (int | bool)> (x: 'T) (u: 'U) : int =
    match 'T with
    | int -> x + 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 41 0))
    0
'@ "42"

    # RT52 (Audit R3 P2-3): Type abbreviation `type Text = string` inside CE closed-set member list resolves cleanly!
    RT-PosNative "RT52_AbbrevInsideCeClosedSet" @'
module RT52

type Text = string

module MyCe =
    let yield_<'T when 'T : (Text | int)> (x: 'T) : int =
        match 'T with
        | Text -> String.length x
        | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (MyCe.yield_ "hello" * 10 + MyCe.yield_ 9))
    0
'@ "59"

    # RT53 (ProofKernel Cardinal Sin #9): Disjunctive equality ensure `r = 0 || r = 1` AND `0 <= r && r <= 1` both discharge caller bounds identically!
    RT-PosNative "RT53_ProofKernelEquivEnsureAndWhileInIf" @'
module RT53

let bitDisj (x: int) : int =
    ensure (fun r -> r = 0 || r = 1)
    if x > 0 then 1 else 0

let bitRange (x: int) : int =
    ensure (fun r -> 0 <= r && r <= 1)
    if x > 0 then 1 else 0

let sumBounded (n: int) : int =
    require (0 <= n && n <= 10)
    ensure (fun r -> 0 <= r && r <= 20)
    let mutable acc = 0
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n && 0 <= acc && acc <= 20)
        if i >= 0 then
            let mutable k = 0
            while k < 1 do
                k <- k + 1
            if acc <= 18 then
                acc <- acc + bitDisj i + bitRange i
        i <- i + 1
    acc

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (sumBounded 5))
    0
'@ "8"

    # RT54a (Audit R4 P0-1 Exploit A): Branch-local shadowed `let mutable x = 1; while ...` inside `if` refutes the postcondition (CCS8482)!
    RT-NegDiag "RT54a_IfBranchShadowedMutableRejected" @'
module RT54a

let bad (c: bool) : int =
    ensure (fun r -> r = 1)
    let mutable x = 0
    if c then
        let mutable x = 1
        while x < 1 do
            x <- x + 1
    else
        let mutable x = 1
        x <- 1
    x
'@ "CCS8482"

    # RT54b (Audit R4 P0-1 Exploit B): Branch-local shadowed relational partner `let n = 0; x <- n` inside `if` refutes the postcondition (CCS8482)!
    RT-NegDiag "RT54b_IfBranchShadowedPartnerRejected" @'
module RT54b

let badRel (c: bool) (n: int) : int =
    require (n = 100)
    ensure (fun r -> r >= 100)
    let mutable x = 0
    if c then
        let n = 0
        x <- n
    else
        let n = 0
        x <- n
    x
'@ "CCS8482"

    # RT55 (Audit R4 P0-2 & P1-1): Guarded `match 'T with` with 4-typar generic record across altWs + 4-arg type mismatch formatting!
    RT-PosNative "RT55_AltWsFourTyparRecordNoSlotReuse" @'
module RT55

type Quad<'A, 'B, 'C, 'D> = { A: 'A; B: 'B; C: 'C; D: 'D }

let pick<'T when 'T : (int | bool)> (x: 'T) : int =
    match 'T with
    | int when Platform.is64Bit ->
        let q : Quad<int, bool, string, int> = { A = x; B = true; C = "ok"; D = x + 10 }
        q.D
    | int ->
        let q : Quad<int, bool, string, bool> = { A = x; B = false; C = "32"; D = true }
        if q.D then x + 1 else x
    | bool -> if x then 1 else 0

[<EntryPoint>]
let main (_: string array) : int =
    let q : Quad<int, bool, string, int> = { A = 1; B = true; C = "x"; D = 30 }
    Console.writeln (Format.int (pick 5 + pick true + q.D))
    0
'@ "46"

    # RT56 (Audit R4 P1-2): Uncalled closed-set fn with 4 distinct unconstrained outer typars rejects returning `'D` as `'C`!
    RT-NegDiag "RT56_FourUnconstrainedOuterTyparsDistinct" @'
module RT56

let bad<'A, 'B, 'C, 'D, 'T when 'T : (int | string)> (a: 'A) (b: 'B) (c: 'C) (d: 'D) (x: 'T) : 'C =
    match 'T with
    | int -> d
    | string -> c
'@ "CCS0001"

    # RT57 (Audit R4 P1-3): Nested guarded int-returning `NK_TYPE_MATCH` inside a `when` guard evaluates exact arm in Native & JSIR!
    RT-PosNative "RT57_NestedGuardedIntTypeMatchInWhen" @'
module RT57

let f<'T, 'U, 'V when 'T : (int | bool) and 'U : (int | bool) and 'V : (int | bool)> (x: 'T) (u: 'U) (v: 'V) : int =
    match 'T with
    | int when (match 'U with | int when (match 'V with | int -> true | _ -> false) -> 1 | _ -> 2) = 1 -> x + 100
    | int -> x + 10
    | bool -> if x then 1 else 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 5 0 0 * 100 + f 5 0 true))
    0
'@ "10515"

    # RT58 (Audit R4 P1-4): Generic closed-set function with `for` loop clones & runs cleanly across specializations!
    RT-PosNative "RT58_GenericClosedSetForLoopClone" @'
module RT58

let sumFor<'T when 'T : (int | bool)> (x: 'T) (n: int) : int =
    let mutable acc = 0
    for i = 0 to n do
        acc <- acc + (match 'T with | int -> x + i | bool -> if x then i else 0)
    acc

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (sumFor 2 3 * 100 + sumFor true 3))
    0
'@ "1406"

    # RT59a (Audit R5 P0-1): `NK_CE_EXPR` inside generic closed-set fn deep-clones cleanly across specializations (returns 30, not 20)!
    RT-PosNative "RT59a_CeExprInsideGenericClosedSetCloned" @'
module RT59a

module Id : ceBuilder =
    let Return (x: int) : int = x

let f<'T when 'T : (int | string)> (x: 'T) : int =
    Id { return (match 'T with | int -> x + 10 | string -> String.length x + 20) }

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 1 + f "hi"))
    0
'@ "33"

    # RT59b (Audit R5 P0-1): Non-exhaustive `match 'T with` inside `NK_CE_EXPR` caught at def-site -> CCS8507!
    RT-NegDiag "RT59b_CeExprNonExhaustiveDefSiteCaught" @'
module RT59b

module Id : ceBuilder =
    let Return (x: int) : int = x

let bad<'T when 'T : (int | string)> (x: 'T) : int =
    Id { return (match 'T with | int -> 10) }
'@ "CCS8507"

    # RT60a (Audit R5 P1-1): Constrained abbreviation applied to constructed arg mentioning constrained typar `OptBox<Option<'A>>` accepted!
    RT-PosNative "RT60a_ConstrainedAbbrevConstructedTyparArg" @'
module RT60a

type OptBox<'T when 'T : (Option<int> | Option<string>)> = 'T

let f<'A when 'A : (int | string)> (x: Option<'A>) : OptBox<Option<'A>> = x

[<EntryPoint>]
let main (_: string array) : int =
    let a : Option<int> = f (Some 7)
    let b : Option<string> = f (Some "abc")
    let va = match a with | Some n -> n | None -> 0
    let vb = match b with | Some s -> String.length s | None -> 0
    Console.writeln (Format.int (va * 10 + vb))
    0
'@ "73"

    # RT60b (Audit R5 P1-1): Standalone 0-typar abbreviation `type Bad = Num<string>` rejected at def-site -> CCS8502!
    RT-NegDiag "RT60b_ZeroTyparBadAbbrevRejected" @'
module RT60b

type Num<'T when 'T : (int | float)> = 'T
type Bad = Num<string>

let main () : int = 0
'@ "CCS8502"

    # RT61 (Audit R5 P1-2): `bool` / `char` `literal` constant compared against `int` in `when` guard rejected -> CCS8503!
    RT-NegDiag "RT61_BoolLiteralInIntGuardRejected" @'
module RT61

let literal Flag = true

let bad<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when Flag = 1 -> 10
    | int -> 20
    | string -> 30
'@ "CCS8503"

    # RT62 (Audit R5 P1-3): Parameterized constructed abbrev `type Opt<'A> = Option<'A>` does not falsely match `Opt<int>` on `Option<string>` in CE!
    RT-PosNative "RT62_ParameterizedAbbrevCeScoring" @'
module RT62

type Opt<'A> = Option<'A>

module Pick : ceBuilder =
    let Yield (x: Opt<int>) : int =
        match x with
        | Some n -> n + 100
        | None -> 100
    let Yield<'T when 'T : (Option<string> | bool)> (x: 'T) : int =
        match 'T with
        | Option<string> ->
            match x with
            | Some s -> String.length s + 10
            | None -> 10
        | bool -> if x then 1 else 0
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        Pick {
            yield Some 5
            yield Some "hi"
        }
    Console.writeln (Format.int r)
    0
'@ "117"

    # RT63 (Audit R5 P2-1): Signature `Option<'T>` matches implementation `'T option` under `csTyAstAlphaEq`!
    RT-PosNative "RT63_SigOptionSugarAlphaEq" @'
module RT63

signature Ops =
    val score<'T when 'T : (Option<int> | bool)> : 'T -> int
end

module Ops : Ops =
    let score<'X when 'X : (int option | bool)> (x: 'X) : int =
        match 'X with
        | int option ->
            match x with
            | Some n -> n
            | None -> 0
        | bool -> if x then 1 else 0

[<EntryPoint>]
let main (_: string array) : int =
    let o : Option<int> = Some 41
    Console.writeln (Format.int (Ops.score o + Ops.score true))
    0
'@ "42"

    # RT64a (Audit R6 P0-1): `NK_CE_LET_BANG` inside generic closed-set fn clones binder token verbatim!
    RT-PosNative "RT64a_CeLetBangGenericClone" @'
module RT64a

module Res : ceBuilder =
    let Bind (m: Result<int, int>) (f: int -> Result<int, int>) : Result<int, int> =
        match m with
        | Ok v -> f v
        | Error e -> Error e
    let Return (x: int) : Result<int, int> = Ok x

let f<'T when 'T : (int | string)> (x: 'T) : Result<int, int> =
    Res {
        let! a = Ok 10
        let v = match 'T with | int -> x + a | string -> String.length x + a
        return v
    }

[<EntryPoint>]
let main (_: string array) : int =
    let r1 = match f 5 with | Ok v -> v | Error _ -> 0
    let r2 = match f "abc" with | Ok v -> v | Error _ -> 0
    Console.writeln (Format.int (r1 + r2))
    0
'@ "28"

    # RT64b (Audit R6 P0-1 + P0-2): `NK_CE_USE` inside generic closed-set fn never dereferences binder token as AST node!
    RT-NegDiag "RT64b_CeUseNonExhaustiveDefSite" @'
module RT64b

module Res : ceBuilder =
    let Using (x: int) (f: int -> int) : int = f x
    let Return (x: int) : int = x

let bad<'T when 'T : (int | string)> (x: 'T) : int =
    Res {
        use h = match 'T with | int -> x
        return h
    }
'@ "CCS8507"

    # RT65 (Audit R6 P0-3): Measured type `float<m>` in overlapping `match 'T with` arm never reads `ex.[tokIdx]`!
    RT-PosNative "RT65_MeasuredFloatInOverlapAndCe" @'
module RT65

measure m

module Id : ceBuilder =
    let Yield (x: float<m>) : int = 7
    let Yield (x: int) : int = x
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

let f<'A, 'B when 'A : (int | string) and 'B : (int | bool)> (a: 'A) (b: 'B) : int =
    match 'A, 'B with
    | int, _ ->
        let v : float<m> = 1.0<m>
        11
    | _, int ->
        let v : float<m> = 1.0<m>
        11
    | string, bool -> 22

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        Id {
            yield 1.0<m>
            yield 3
        }
    Console.writeln (Format.int (r + f 1 true + f "s" false))
    0
'@ "43"

    # Tuple arity, measure identity, unit lemmas and inferred comparisons.
    RT-NegDiag "RT_TuplePayloadArity" @'
module TuplePayloadArity
type D = | Pair of (int * int) | Empty
let test (d: D) : int =
    match d with
    | Pair (a, b, c) -> 1
    | Empty -> 0
'@ "CCS0001"

    RT-NegDiag "RT_IncomparableDistinctMeasures" @'
module DistinctMeasures
measure m
measure s
let f<'A, 'B when 'A : (int | string) and 'B : (int | bool)> (a: 'A) (b: 'B) : int =
    match 'A, 'B with
    | int, _ ->
        let v = 1<m>
        11
    | _, int ->
        let v = 1<s>
        11
    | string, bool -> 22
'@ "CCS8509"

    RT-NegDiag "RT_BoolLemmaBody" @'
module BoolLemmaBody
prove reflId<'T> (x: 'T) = x = x
'@ "CCS0001"

    RT-PosNative "RT_GenericComparisonsAndRecordEquality" @'
module GenericComparisons
type Point = { X: int; Y: int }
let same<'U> (x: 'U) (y: 'U) : bool = x = y
let before<'U> (x: 'U) (y: 'U) : bool = x < y
let equal (a: Point) (b: Point) : bool = a = b
[<EntryPoint>]
let main (_: string array) : int =
    let a = { X = 1; Y = 2 }
    let b = { X = 1; Y = 3 }
    let c = { X = 1; Y = 2 }
    if before 1 2 && same 4 4 && equal a c && not (equal a b) then Console.writeln "ok"
    0
'@ "ok"

    RT-PosNative "RT66a_CeConstructedPatUsesTsub" @'
module RT66a

module Pick : ceBuilder =
    let Yield (x: string) : int = String.length x + 100
    let Yield (x: int) : int = x
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

let f<'A, 'T when 'A : (int | string) and 'T : (Option<int> | Option<string>)> (_: 'A) (x: 'T) : int =
    Pick {
        yield (match 'T with | Option<'A> -> "same" | _ -> 42)
    }

[<EntryPoint>]
let main (_: string array) : int =
    let a = f "s" (Some 1)
    let b = f 1 (Some 1)
    Console.writeln (Format.int (a + b))
    0
'@ "146"

    # RT66b (Audit R6 P0-4): Function-type closed set distinguishes `(int -> string)` vs `(int -> int)` in `ceTyNodeScore` & `match 'T with`!
    RT-PosNative "RT66b_FnSigDistinguishedInCeAndTypeMatch" @'
module RT66b

module FnPick : ceBuilder =
    let Yield (f: int -> string) : int = String.length (f 1) + 100
    let Yield (f: int -> int) : int = f 5
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

let toStr (n: int) : string = "hello"
let inc (n: int) : int = n + 1

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        FnPick {
            yield toStr
            yield inc
        }
    Console.writeln (Format.int r)
    0
'@ "111"

    # RT67a (Audit R6 P1-1): Non-inlinable record CE builder `{ Return = retOp }` preserves pre-resolved `fi` on `NK_VAR` even when inner local `retOp` shadows it (Native MLIR)!
    $rt67aSrc = Join-Path $tmp "RT67a.clef"
    $rt67aExe = Join-Path $tmp "RT67a.exe"
    [System.IO.File]::WriteAllText($rt67aSrc, @'
module RT67a

type BoxBuilder = { Return: int -> int }

let rec retOp (x: int) : int =
    if x <= 0 then 30 else 1 + retOp (x - 1)

[<EntryPoint>]
let main (_: string array) : int =
    let b = { Return = retOp }
    let r =
        if true then
            let retOp = 999
            b { return (12 + (if retOp > 0 then 0 else 1)) }
        else 0
    Console.writeln (Format.int r)
    0
'@, [System.Text.UTF8Encoding]::new($false))
    $r67aBuild = Run-Proc $ClefExe @("compile", $rt67aSrc, "-o", $rt67aExe)
    $r67aRun = if ($r67aBuild.ExitCode -eq 0) { Run-Proc $rt67aExe @() } else { [pscustomobject]@{ ExitCode = 1; Stdout = ""; Stderr = $r67aBuild.Stderr } }
    Assert-RT "RT67a_RecordBuilderPreFiShadowsLocalNative" ($r67aBuild.ExitCode -eq 0 -and $r67aRun.ExitCode -eq 0 -and $r67aRun.Stdout.Trim() -eq "42") "build=$($r67aBuild.ExitCode) run=$($r67aRun.ExitCode) out='$($r67aRun.Stdout.Trim())' err=$($r67aBuild.Stderr)"

    # RT67b (Audit R6 P1-1): Non-inlinable record CE builder `{ Return = retOp }` executes identically on Native + JSIR!
    RT-PosNative "RT67b_RecordBuilderPreFiNativeAndJsir" @'
module RT67b

type BoxBuilder = { Return: int -> int }

let rec retOp (x: int) : int =
    if x <= 0 then 30 else 1 + retOp (x - 1)

[<EntryPoint>]
let main (_: string array) : int =
    let b = { Return = retOp }
    let r = b { return 12 }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT68 (Audit R6 P1-2): Nested `match 'U with` inside `when` guard inside CE resolves via `csEvalConcreteGuard`!
    RT-PosNative "RT68_NestedTypeMatchGuardInsideCe" @'
module RT68

module Pick : ceBuilder =
    let Yield (x: string) : int = String.length x + 100
    let Yield (x: int) : int = x
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

let f<'T, 'U when 'T : (int | bool) and 'U : (int | string)> (x: 'T) (_: 'U) : int =
    Pick {
        yield (match 'T with
               | int when (match 'U with | int -> true | string -> false) -> "both"
               | int -> x + 10
               | bool -> if x then 1 else 0)
    }

[<EntryPoint>]
let main (_: string array) : int =
    let a = f 5 1
    let b = f 5 "hi"
    Console.writeln (Format.int (a + b))
    0
'@ "119"

    # RT69a (Audit R6 P1-3): Nullary generic DU ctor with closed-set typar and no expected type -> CCS8506 (never defaults to int)!
    RT-NegDiag "RT69a_NullaryClosedSetDuNeedsExpected" @'
module RT69a

type Box<'T when 'T : (int | string)> =
    | Empty
    | Val of 'T

let bad () : int =
    let x = Empty
    0
'@ "CCS8506"

    # RT69b (Audit R6 P1-3): 4-typar generic record literal with closed-set constraints on all 4 typars (Mode 2)!
    RT-PosNative "RT69b_FourTyparGenericRecordLiteral" @'
module RT69b

type Quad<'A, 'B, 'C, 'D when 'A : (int | bool) and 'B : (string | int) and 'C : (bool | int) and 'D : (int | string)> = {
    a: 'A
    b: 'B
    c: 'C
    d: 'D
}

[<EntryPoint>]
let main (_: string array) : int =
    let q = { a = 10; b = "hi"; c = true; d = 30 }
    let r = q.a + String.length q.b + (if q.c then 1 else 0) + q.d
    Console.writeln (Format.int r)
    0
'@ "43"

    # RT70a (Audit R6 P1-4): Under-applied constrained abbreviation rejected with CCS8506!
    RT-NegDiag "RT70a_UnderAppliedConstrainedAbbrev" @'
module RT70a

type Num<'T when 'T : (int | float)> = 'T

let bad (x: Num) : int = 0
'@ "CCS8506"

    # RT70b (Audit R6 P1-4): Over-applied constrained abbreviation rejected with CCS0001!
    RT-NegDiag "RT70b_OverAppliedConstrainedAbbrev" @'
module RT70b

type Num<'T when 'T : (int | float)> = 'T

let bad (x: Num<int, string>) : int = 0
'@ "CCS0001"

    # RT71a (Audit R6 P1-5): Non-header (`closed-member`) constrained abbreviation carrying a law rejected when rigid typar lacks that law -> CCS8510!
    RT-NegDiag "RT71a_NonHeaderAbbrevMissingLaw" @'
module RT71a

prove trivialLaw<'T> (x: 'T) = true

type GoodNum<'T when 'T : (int | float) with trivialLaw> = 'T

let bad<'X, 'Y when 'X : (int | float) and 'Y : (Option<GoodNum<'X>> | bool)> (_: 'X) (_: 'Y) : int = 0
'@ "CCS8510"

    # RT71b (Audit R6 P1-5): Non-header constrained abbreviation applied to relationally-constrained typar accepted!
    RT-PosNative "RT71b_NonHeaderAbbrevRelationalTypar" @'
module RT71b

type Num<'T when 'T : (int | float)> = 'T

let f<'B, 'A when 'B : (int | float) and 'A : ('B | float)> (_: 'B) (x: Option<Num<'A>>) : int =
    match 'A with
    | int ->
        match x with
        | Some n -> n + 5
        | None -> 0
    | float -> 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 1 (Some 37)))
    0
'@ "42"

    # RT72a (Audit R6 P2-1): `yield` directly inside `match 'T with` inside monadic CE elaborated cleanly!
    RT-PosNative "RT72a_YieldInsideTypeMatchInCe" @'
module RT72a

module Sum : ceBuilder =
    let Yield (x: int) : int = x
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

let f<'T when 'T : (int | string)> (x: 'T) : int =
    Sum {
        match 'T with
        | int -> yield (x + 10)
        | string -> yield (String.length x + 20)
        yield 5
    }

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 7 + f "abc"))
    0
'@ "50"

    # RT72b (Audit R6 P2-1): `and!` write conflict hidden inside `match 'T with` caught as CCS8470!
    RT-NegDiag "RT72b_AndBangWriteConflictInTypeMatch" @'
module RT72b

module Par : ceBuilder =
    let Bind2Return (a: int) (b: int) (f: int -> int -> int) : int = f a b
    let Return (x: int) : int = x

let bad<'T when 'T : (int | string)> (x: 'T) : int =
    let mutable acc = 0
    Par {
        let! a = (match 'T with | int -> acc <- acc + 1; 1 | string -> acc <- acc + 2; 2)
        and! b = acc + 3
        return a + b
    }

let main () : int = bad 1
'@ "CCS8470"

    # RT73 (Audit R6 P2-2): Overlapping non-priority-glued arms with nested `match 'U with | _ -> 1` accepted cleanly!
    RT-PosNative "RT73_NpgluedNestedTypeMatchWild" @'
module RT73

let f<'A, 'B, 'U when 'A : (int | string) and 'B : (int | bool) and 'U : (int | bool)> (_a: 'A) (_b: 'B) (_u: 'U) : int =
    match 'A, 'B with
    | int, _ -> match 'U with | _ -> 10
    | _, int -> match 'U with | _ -> 10
    | string, bool -> 20

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 1 1 true + f "x" false true))
    0
'@ "30"

    # RT74a (Audit R6 P2-3): `char` literal `'a'` in int `when` guard rejected with CCS8503!
    RT-NegDiag "RT74a_CharLiteralInIntGuardRejected" @'
module RT74a

let bad<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when 'a' = 97 -> 10
    | int -> 20
    | string -> 30
'@ "CCS8503"

    # RT74b (Audit R6 P2-3): Boolean equality `Platform.is64Bit = Is64` in static `when` guard accepted!
    RT-PosNative "RT74b_BoolEqInStaticGuard" @'
module RT74b

let literal Want64 = true

let f<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when Platform.is64Bit = Want64 -> x + 40
    | int -> x
    | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 2))
    0
'@ "42"

    # RT75a (Audit R7 P0-1): Law-carrying abbreviation WITH witness arguments `with assocAdd(+)` checked cleanly inside `closed-member` (positive)!
    RT-PosNative "RT75a_WitnessLawAbbrevInClosedMemberOk" @'
module RT75a

prove assocAdd<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) =
    ensure (op a b = op a b)
    ()

type AssocNum<'T when 'T : (int | float) with assocAdd(+)> = 'T

let f<'A, 'T when 'A : (int | float) with assocAdd(+) and 'T : (Option<AssocNum<'A>> | string)> (_: 'A) (x: 'T) : int =
    match 'T with
    | Option<AssocNum<'A>> -> 40
    | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    let o : Option<int> = Some 1
    Console.writeln (Format.int (f 1 o + f 1 "hi"))
    0
'@ "42"

    # RT75b (Audit R7 P0-1): Mismatched witness argument `with assocAdd(*)` vs `with assocAdd(+)` inside `closed-member` rejected -> CCS8510!
    RT-NegDiag "RT75b_WitnessLawAbbrevMismatchRejected" @'
module RT75b

prove assocAdd<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) =
    ensure (op a b = op a b)
    ()

type AssocNum<'T when 'T : (int | float) with assocAdd(+)> = 'T

let bad<'A, 'T when 'A : (int | float) with assocAdd(*) and 'T : (Option<AssocNum<'A>> | string)> (_: 'A) (x: 'T) : int = 0
'@ "CCS8510"

    # RT76 (Audit R7 P0-2): Unannotated lambda `{ fun c -> "hi" }` in CE block works even when `ST_FNSIG_CNT = 0` (no slot-0 read)!
    RT-PosNative "RT76_UnannotatedLambdaInCeZeroFnSigs" @'
module RT76

module Elem : ceBuilder =
    let Yield<'T when 'T : ((int -> string) | int)> (x: 'T) : int =
        match 'T with
        | (int -> string) -> String.length (x 7) + 30
        | int -> x
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        Elem {
            yield (fun n -> Format.int (n + 100))
            yield 9
        }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT77 (Audit R7 P1-1): Relational abbreviation applied to ground arg inside refined `match 'X` branch (`RelPair<'X, string>`) accepted cleanly!
    RT-PosNative "RT77_RelationalAbbrevGroundArgInMatch" @'
module RT77

type RelPair<'A, 'B when 'A : (int | string) and 'B : ('A | float)> = 'A * 'B

let f<'X when 'X : (int | string)> (x: 'X) : int =
    match 'X with
    | string ->
        let p : RelPair<'X, string> = (x, "ok")
        let (a, b) = p
        String.length a + String.length b + 37
    | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f "abc"))
    0
'@ "42"

    # RT78a (Audit R7 P1-3): Relational constrained abbreviation inside `closed-member` accepted when coupled (`'Y : ('X | float)`)!
    RT-PosNative "RT78a_RelationalAbbrevInClosedMemberCoupledOk" @'
module RT78a

type RelSame<'A, 'B when 'A : (int | string) and 'B : ('A | float)> = 'B

let f<'X, 'Y, 'Z when 'X : (int | string) and 'Y : ('X | float) and 'Z : (Option<RelSame<'X, 'Y>> | bool)> (_x: 'X) (_y: 'Y) (z: 'Z) : int =
    match 'Z with
    | Option<RelSame<'X, 'Y>> -> 41
    | bool -> if z then 1 else 0

[<EntryPoint>]
let main (_: string array) : int =
    let o : Option<int> = Some 5
    Console.writeln (Format.int (f 1 2 o + f 1 2 true))
    0
'@ "42"

    # RT78b (Audit R7 P1-3): Relational constrained abbreviation inside `closed-member` rejected when uncoupled (`'Y : (int | string | float)`) -> CCS8502!
    RT-NegDiag "RT78b_RelationalAbbrevInClosedMemberUncoupledRejected" @'
module RT78b

type RelSame<'A, 'B when 'A : (int | string) and 'B : ('A | float)> = 'B

let bad<'X, 'Y, 'Z when 'X : (int | string) and 'Y : (int | string | float) and 'Z : (Option<RelSame<'X, 'Y>> | bool)> (_: 'X) (_: 'Y) (z: 'Z) : int = 0
'@ "CCS8502"

    # RT79 (Audit R7 P1-2): Generic function referenced inside CE block does not corrupt `SYM_FNSIG_BASE`!
    RT-PosNative "RT79_GenericFnInCeNoFnSigCorruption" @'
module RT79

let idG<'T> (x: 'T) : 'T = x

module Id : ceBuilder =
    let Return (x: int) : int = x

[<EntryPoint>]
let main (_: string array) : int =
    let r = Id { return (idG 42) }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT80 (Audit R7 P2-3): Typar-mentioning law-carrying abbrev `OptWithLaw<Option<'X>>` discharges law per row (rejects failing law with CCS8510)!
    RT-NegDiag "RT80_TyparMentioningAbbrevLawFailed" @'
module RT80

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type OptLaw<'T when 'T : (Option<int> | Option<string>) with badLaw> = 'T

let f<'X when 'X : (int | string)> (x: OptLaw<Option<'X>>) : int = 0
'@ "CCS8510"

    # RT81 (Audit R8 P0-1): Chained transparent wrapper `WrapPair<'A,'B> = RelPair<'A,'B>` inside `closed-member` rejected when uncoupled -> CCS8502!
    RT-NegDiag "RT81_ChainedTransparentWrapperInClosedMemberRejected" @'
module RT81

type RelPair<'A, 'B when 'A : (int | string) and 'B : ('A | float)> = 'A * 'B
type WrapPair<'A, 'B> = RelPair<'A, 'B>

let bad<'X, 'Y, 'Z when 'X : (int | string) and 'Y : (int | string | float) and 'Z : (Option<WrapPair<'X, 'Y>> | bool)> (_x: 'X) (_y: 'Y) (_z: 'Z) : int = 0
'@ "CCS8502"

    # RT82a (Audit R8 P0-2): Unconstrained `'U` passed to constrained abbrev inside `closed-member` rejected -> CCS8502!
    RT-NegDiag "RT82a_UnconstrainedTyparInClosedMemberAbbrevRejected" @'
module RT82a

type Num<'T when 'T : (int | float)> = 'T
type WrapOpt<'A, 'B> = Option<Num<'A>> * 'B

let bad<'A, 'U, 'Z when 'A : (int | float) and 'Z : (WrapOpt<'U, 'A> | bool)> (_a: 'A) (_u: 'U) (_z: 'Z) : int = 0
'@ "CCS8502"

    # RT82b (Audit R8 P0-2): Dropped-RHS relational abbrev `GuardedInt<'X, 'Y> = int` inside `closed-member` rejected when uncoupled -> CCS8502!
    RT-NegDiag "RT82b_DroppedRhsRelationalAbbrevRejected" @'
module RT82b

type GuardedInt<'A, 'B when 'A : (int | string) and 'B : ('A | float)> = int

let bad<'X, 'Y, 'Z when 'X : (int | string) and 'Y : (int | string | float) and 'Z : (GuardedInt<'X, 'Y> | bool)> (_x: 'X) (_y: 'Y) (_z: 'Z) : int = 0
'@ "CCS8502"

    # RT82c (Audit R8 P0-2): Dropped-RHS relational abbrev `GuardedInt<'X, 'Y> = int` inside `closed-member` accepted when coupled (`'Y : ('X | float)`)!
    RT-PosNative "RT82c_DroppedRhsRelationalAbbrevCoupledOk" @'
module RT82c

type GuardedInt<'A, 'B when 'A : (int | string) and 'B : ('A | float)> = int

let f<'X, 'Y, 'Z when 'X : (int | string) and 'Y : ('X | float) and 'Z : (GuardedInt<'X, 'Y> | bool)> (_x: 'X) (_y: 'Y) (z: 'Z) : int =
    match 'Z with
    | int -> z + 40
    | bool -> if z then 2 else 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 1 1 0 + f "a" "a" true))
    0
'@ "42"

    # RT83a (Audit R8 P0-3): Mixed ground + outer typar law-carrying abbrev `PairLaw<int, 'U>` discharges law -> CCS8510 on failing law!
    RT-NegDiag "RT83a_MixedGroundAndOuterTyparAbbrevLawFailed" @'
module RT83a

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type PairLaw<'A, 'B when 'A : (int | string) with badLaw> = 'A * 'B

let f<'U> (p: PairLaw<int, 'U>) : int = 0
'@ "CCS8510"

    # RT83b (Audit R8 P0-3): Generic record field referencing typar-mentioning law-carrying abbrev `LawOpt<Option<'X>>` discharges law -> CCS8510!
    RT-NegDiag "RT83b_GenericRecordFieldAbbrevLawFailed" @'
module RT83b

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type LawOpt<'T when 'T : (Option<int> | Option<string>) with badLaw> = 'T

type Box<'X when 'X : (int | string)> = { V: LawOpt<Option<'X>> }
'@ "CCS8510"

    # RT83c (Audit R8 P0-3): Chained transparent wrapper `Outer<'X> = Inner<'X>` carrying law inside generic fn body discharges law -> CCS8510!
    RT-NegDiag "RT83c_ChainedWrapperAbbrevLawFailed" @'
module RT83c

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type Inner<'T when 'T : (int | string) with badLaw> = 'T
type Outer<'T> = Inner<'T>

let f<'X when 'X : (int | string)> (x: 'X) : int =
    let y : Outer<'X> = x
    0
'@ "CCS8510"

    # RT84 (Audit R8 P1-1): Law-carrying `IntOnly<'X>` inside narrowed `match 'X with | int -> ...` accepted with ZERO false CCS8510!
    RT-PosNative "RT84_NarrowedMatchArmAbbrevLawNoFalsePositive" @'
module RT84

prove intLaw<'T> (x: int) =
    ensure (x = x)
    ()

type IntOnly<'T when 'T : (int) with intLaw> = 'T

let f<'X when 'X : (int | string)> (x: 'X) : int =
    match 'X with
    | int ->
        let y : IntOnly<'X> = x
        y + 40
    | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 0 + f "hi"))
    0
'@ "42"

    # RT85a (Audit R8 P1-4): `match 'T with` inside standalone non-generic `signature val` `require` contract rejected -> CCS8512!
    RT-NegDiag "RT85a_StandaloneNonGenericSigValTypeMatchRejected" @'
module RT85a

signature IBad =
    val f : int -> int
        require (match 'T with | int -> true)
'@ "CCS8512"

    # RT85b (Audit R8 P1-4): `match 'T with` inside sealed non-generic `signature val` `require` contract rejected -> CCS8512!
    RT-NegDiag "RT85b_SealedNonGenericSigValTypeMatchRejected" @'
module RT85b

signature IBad =
    val f (x: int) : int
        require (match 'T with | int -> true)

module M : IBad =
    let f (x: int) : int = x
'@ "CCS8512"

    # RT86 (Audit R8 P1-5): Nested constructed parameterized abbrev `Outer<'Y> = Inner<Option<'Y>>` inside CE distinguishes `Option<Option<int>>` vs `Option<Option<string>>`!
    RT-PosNative "RT86_NestedConstructedAbbrevInCe" @'
module RT86

type Inner<'X> = Option<'X>
type Outer<'Y> = Inner<Option<'Y>>

module Pick : ceBuilder =
    let Yield (x: Outer<int>) : int =
        match x with
        | Some (Some n) -> n + 30
        | _ -> 0
    let Yield (x: Outer<string>) : int =
        match x with
        | Some (Some s) -> String.length s + 10
        | _ -> 0
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

[<EntryPoint>]
let main (_: string array) : int =
    let a : Option<Option<int>> = Some (Some 0)
    let b : Option<Option<string>> = Some (Some "hi")
    let r = Pick {
        yield a
        yield b
    }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT87 (Audit R8 P1-6): Annotated lambda `fun (x: int) -> x` inside CE when outer `let x = "str"` is in scope picks `int -> int` overload!
    RT-PosNative "RT87_AnnotatedLambdaShadowsOuterVarInCe" @'
module RT87

module FnPick : ceBuilder =
    let Yield (f: int -> int) : int = f 40
    let Yield (f: int -> string) : int = String.length (f 1)
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

[<EntryPoint>]
let main (_: string array) : int =
    let x = "outer_string"
    let r = FnPick {
        yield (fun (x: int) -> x + 2)
    }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT88a (Audit R9 P0-1): Constructed arg with unconstrained outer typar `OnlyInt<Option<'U>>` in `closed-member` rejected -> CCS8502!
    RT-NegDiag "RT88a_ConstrainedAbbrevOuterTyparInClosedMember" @'
module RT88a

type OnlyInt<'X when 'X : (int | string)> = 'X

let bad<'U, 'T when 'T : (OnlyInt<Option<'U>> | bool)> (u: 'U) (x: 'T) : int = 0
'@ "CCS8502"

    # RT88b (Audit R9 P0-1): Constructed arg with unconstrained outer typar `OnlyInt<Option<'U>>` in standalone abbrev rejected -> CCS8502!
    RT-NegDiag "RT88b_ConstrainedAbbrevOuterTyparInStandaloneAbbrev" @'
module RT88b

type OnlyInt<'X when 'X : (int | string)> = 'X
type Bad<'U> = OnlyInt<Option<'U>>
'@ "CCS8502"

    # RT88c (Audit R9 P0-1): Constructed arg with unconstrained outer typar `OnlyInt<Option<'U>>` in `signature val` rejected -> CCS8502!
    RT-NegDiag "RT88c_ConstrainedAbbrevOuterTyparInSignatureVal" @'
module RT88c

type OnlyInt<'X when 'X : (int | string)> = 'X

signature ISig =
    val bad<'U> : OnlyInt<Option<'U>> -> int
'@ "CCS8502"

    # RT89a (Audit R9 P0-2A): Same-name nested parameterized abbrev `Inner<'X> = Option<'X>`, `Outer<'X> = Inner<Option<'X>>` picks `Outer<string>`!
    RT-PosNative "RT89a_SameNameNestedParamAbbrevInCe" @'
module RT89a

type Inner<'X> = Option<'X>
type Outer<'X> = Inner<Option<'X>>

module Pick : ceBuilder =
    let Yield (x: Outer<int>) : int = 10
    let Yield (x: Outer<string>) : int = 42
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

[<EntryPoint>]
let main (_: string array) : int =
    let b : Option<Option<string>> = Some (Some "hi")
    let r = Pick { yield b }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT89b (Audit R9 P0-2B): Swapped-name nested parameterized abbrev `Inner<'A, 'B> = 'A * 'B`, `Outer<'A, 'B> = Inner<Option<'B>, 'A>` avoids capture!
    RT-PosNative "RT89b_SwappedNameNestedParamAbbrevCaptureFree" @'
module RT89b

type Inner<'A, 'B> = 'A * 'B
type Outer<'A, 'B> = Inner<Option<'B>, 'A>

module Pick : ceBuilder =
    let Yield (x: Outer<int, string>) : int = 42
    let Yield (x: Outer<string, int>) : int = 10
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

[<EntryPoint>]
let main (_: string array) : int =
    let v : Option<string> * int = (Some "ok", 1)
    let r = Pick { yield v }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT90a (Audit R9 P0-3 #1a): Ground law-carrying abbrev `LawInt<int>` inside `closed-member` rejected -> CCS8510!
    RT-NegDiag "RT90a_GroundLawAbbrevInClosedMember" @'
module RT90a

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type LawInt<'T when 'T : (int | string) with badLaw> = 'T

let f<'X when 'X : (LawInt<int> | bool)> (x: 'X) : int = 0
'@ "CCS8510"

    # RT90b (Audit R9 P0-3 #1b): Constructed law-carrying abbrev `OptLaw<Option<'A>>` inside `closed-member` rejected -> CCS8510!
    RT-NegDiag "RT90b_ConstructedLawAbbrevInClosedMember" @'
module RT90b

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type OptLaw<'T when 'T : (Option<int> | Option<string>) with badLaw> = 'T

let f<'A, 'X when 'A : (int | string) and 'X : (OptLaw<Option<'A>> | bool)> (_a: 'A) (x: 'X) : int = 0
'@ "CCS8510"

    # RT90c (Audit R9 P0-3 #2): 0-typar abbreviation `type Bad = LawInt<int>` discharges carried law -> CCS8510!
    RT-NegDiag "RT90c_ZeroTyparAbbrevLawFailed" @'
module RT90c

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type LawInt<'T when 'T : (int | string) with badLaw> = 'T
type Bad = LawInt<int>
'@ "CCS8510"

    # RT90d (Audit R9 P0-3 #3): Pass 2b bare `prove` assertion instantiating `LawInt<int>` discharges carried law -> CCS8510!
    RT-NegDiag "RT90d_BareProveAbbrevLawFailed" @'
module RT90d

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type LawInt<'T when 'T : (int | string) with badLaw> = 'T

prove ((1 : LawInt<int>) = 1)
'@ "CCS8510"

    # RT90e (Audit R9 P0-3 #4): Transitive carried-law body instantiating another law-carrying abbrev discharges -> CCS8510!
    RT-NegDiag "RT90e_TransitiveCarriedLawAbbrevFailed" @'
module RT90e

prove innerBad<'T> (x: int) =
    ensure (x > x + 1)
    true

type InnerLaw<'T when 'T : (int | string) with innerBad> = 'T

prove outerLaw<'T> (x: int) =
    let y : InnerLaw<int> = x
    ensure (y = x)
    true

type OuterLaw<'T when 'T : (int | string) with outerLaw> = 'T

let f (x: OuterLaw<int>) : int = x
'@ "CCS8510"

    # RT91a (Audit R9 P1-1a): Valid conjoined dependent unary constraints `'B : (Option<'A> | char) and 'B : (Option<int> | float)` accepted!
    RT-PosNative "RT91a_ConjoinedDependentUnaryConstraintsOk" @'
module RT91a

let ok<'A, 'B when 'A : (int | string) and 'B : (Option<'A> | char) and 'B : (Option<int> | float)> (_a: 'A) (b: 'B) : int =
    match 'B with
    | Option<int> ->
        match b with
        | Some n -> n + 40
        | None -> 0

[<EntryPoint>]
let main (_: string array) : int =
    let v : Option<int> = Some 2
    Console.writeln (Format.int (ok 1 v))
    0
'@ "42"

    # RT91b (Audit R9 P1-1b): Valid relationally-narrowed `'B` passed to `OnlyInt<'B>` inside `closed-member` accepted!
    RT-PosNative "RT91b_RelationallyNarrowedAbbrevInClosedMemberOk" @'
module RT91b

type OnlyInt<'X when 'X : (int)> = 'X

let ok<'A, 'B, 'T when 'A : (int | float) and 'B : (int | string) and 'B : ('A | bool) and 'T : (OnlyInt<'B> | char)> (_a: 'A) (_b: 'B) (x: 'T) : int =
    match 'T with
    | OnlyInt<'B> -> x + 40
    | char -> 2

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (ok 1 1 0 + ok 1 1 'a'))
    0
'@ "42"

    # RT92 (Audit R9 P1-2): Pass 2a-sig ill-typed `require (u + 1 > 0)` on unconstrained outer `'U` rejected -> CCS0001!
    RT-NegDiag "RT92_SigUnconstrainedOuterTyparOpaqueWitness" @'
module RT92

signature S =
    val f<'T, 'U when 'T : (Option<'U> | int)> (x: 'T) (u: 'U) : int
        require (u + 1 > 0)
'@ "CCS0001"

    # RT93 (Audit R9 P1-3): Standalone relational abbrev with impossible ground arg `type WrapConst<'X> = RelNum<'X, bool>` rejected -> CCS8502!
    RT-NegDiag "RT93_StandaloneRelationalAbbrevGroundArgRejected" @'
module RT93

type RelNum<'A, 'B when 'A : (int | string) and 'B : ('A | float)> = 'B
type WrapConst<'X> = RelNum<'X, bool>
'@ "CCS8502"

    # RT94a (Audit R10 P0-1): 6 independent closed-set phantoms (3^6 = 729 > 256) + abbrev in closed-member MUST factorize cleanly (no false CCS8514)!
    RT-PosNative "RT94a_IndependentPhantomsWithAbbrevClosedMemberOk" @'
module RT94a

type OnlyInt<'X when 'X : (int)> = 'X

let f<'P1, 'P2, 'P3, 'P4, 'P5, 'P6, 'V
    when 'P1 : (int | string | bool)
    and  'P2 : (int | string | bool)
    and  'P3 : (int | string | bool)
    and  'P4 : (int | string | bool)
    and  'P5 : (int | string | bool)
    and  'P6 : (int | string | bool)
    and  'V  : (OnlyInt<int> | string)> (v: 'V) : int =
    match 'V with
    | int -> v + 40
    | string -> 2

[<EntryPoint>]
let main (_: string array) : int =
    let a = f<int, int, int, int, int, int, int> 0
    let b = f<bool, string, int, bool, string, int, string> "ok"
    Console.writeln (Format.int (a + b))
    0
'@ "42"

    # RT94b (Audit R10 P0-1): Invalid abbrev inside closed-member alongside 6 independent phantoms STILL rejected -> CCS8502!
    RT-NegDiag "RT94b_IndependentPhantomsWithBadAbbrevClosedMemberRejected" @'
module RT94b

type OnlyInt<'X when 'X : (int)> = 'X

let f<'P1, 'P2, 'P3, 'P4, 'P5, 'P6, 'V
    when 'P1 : (int | string | bool)
    and  'P2 : (int | string | bool)
    and  'P3 : (int | string | bool)
    and  'P4 : (int | string | bool)
    and  'P5 : (int | string | bool)
    and  'P6 : (int | string | bool)
    and  'V  : (OnlyInt<bool> | string)> (v: 'V) : int = 0
'@ "CCS8502"

    # RT95a (Audit R10 P0-2): Direct carried `with law-list` on `signature val` (`CsOwnerKind.SigElem`) discharges & rejects failing law -> CCS8510!
    RT-NegDiag "RT95a_SignatureValDirectCarriedLawFailed" @'
module RT95a

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

signature ISig =
    val f<'T when 'T : (int | string) with badLaw> (x: 'T) : int
'@ "CCS8510"

    # RT95b (Audit R10 P0-2): Direct carried `with law-list` on standalone constrained abbrev (`CsOwnerKind.Abbrev`) with zero call sites rejects -> CCS8510!
    RT-NegDiag "RT95b_StandaloneAbbrevDirectCarriedLawFailed" @'
module RT95b

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type BadAb<'T when 'T : (int | string) with badLaw> = 'T
'@ "CCS8510"

    # RT95c (Audit R10 P0-2): Direct carried `with law-list` on generic record (`CsOwnerKind.GenericType`) rejects -> CCS8510!
    RT-NegDiag "RT95c_GenericRecordDirectCarriedLawFailed" @'
module RT95c

prove badLaw<'T> (x: int) =
    ensure (x > x + 1)
    true

type BadRec<'T when 'T : (int | string) with badLaw> = { Val: 'T }
'@ "CCS8510"

    # RT95d (Audit R10 P0-2): Valid carried law on BOTH `signature val` and standalone constrained abbrev passes native + JSIR!
    RT-PosNative "RT95d_SignatureAndAbbrevValidCarriedLawOk" @'
module RT95d

prove goodLaw<'T> (x: int) =
    ensure (x + 0 = x)
    ()

type GoodAb<'T when 'T : (int | string) with goodLaw> = 'T

signature ISig =
    val f<'T when 'T : (int | string) with goodLaw> (x: 'T) : int

module Impl : ISig =
    let f<'T when 'T : (int | string) with goodLaw> (x: 'T) : int =
        match 'T with
        | int -> x + 40
        | string -> 2

[<EntryPoint>]
let main (_: string array) : int =
    let v : GoodAb<int> = 0
    Console.writeln (Format.int (Impl.f v + Impl.f "ok"))
    0
'@ "42"

    # RT96a (Audit R10 P0-3): Two-phase order-independent header promotion (`OptInt<Option<'T>>` BEFORE `OnlyInt<'T>`) succeeds in BOTH parameter orders!
    RT-PosNative "RT96a_TwoPhaseHeaderPromotionOrderIndependentOk" @'
module RT96a

type OnlyInt<'X when 'X : (int)> = 'X
type OptInt<'Y when 'Y : (Option<int>)> = 'Y

let fFirst<'T> (a: OptInt<Option<'T>>) (b: OnlyInt<'T>) : int =
    match a with
    | Some n -> n + b
    | None -> b

let fSecond<'T> (b: OnlyInt<'T>) (a: OptInt<Option<'T>>) : int =
    match a with
    | Some n -> n + b
    | None -> b

[<EntryPoint>]
let main (_: string array) : int =
    let o : Option<int> = Some 20
    Console.writeln (Format.int (fFirst o 1 + fSecond 1 o))
    0
'@ "42"

    # RT96b (Audit R10 P0-3): Invalid non-bare constrained abbrev BEFORE bare promoting param STILL rejected -> CCS8502!
    RT-NegDiag "RT96b_TwoPhaseHeaderPromotionInvalidBeforeBareRejected" @'
module RT96b

type OnlyInt<'X when 'X : (int)> = 'X
type OptStr<'Y when 'Y : (Option<string>)> = 'Y

let bad<'T> (a: OptStr<Option<'T>>) (b: OnlyInt<'T>) : int = b
'@ "CCS8502"

    # RT97a (Audit R10 P0-4): Independent constrained `'A : (int | string)` & `'B : (int | string)` interacting in body (`a = b`) caught at def-site -> CCS0001!
    RT-NegDiag "RT97a_BodyInteractionAcrossIndependentTyparsCaught" @'
module RT97a

let bad<'A, 'B when 'A : (int | string) and 'B : (int | string)> (a: 'A) (b: 'B) : bool =
    a = b
'@ "CCS0001"

    # RT97b (Audit R10 P0-4): Non-interacting 6 independent phantoms (`3^6 = 729 > 256`) still factorize linearly with zero CCS8514!
    RT-PosNative "RT97b_NonInteractingPhantomsLinearFactorizationOk" @'
module RT97b

let id6<'P1, 'P2, 'P3, 'P4, 'P5, 'P6, 'V
    when 'P1 : (int | string | bool)
    and  'P2 : (int | string | bool)
    and  'P3 : (int | string | bool)
    and  'P4 : (int | string | bool)
    and  'P5 : (int | string | bool)
    and  'P6 : (int | string | bool)
    and  'V  : (int | bool)> (v: 'V) : int =
    match 'V with
    | int -> v + 40
    | bool -> if v then 2 else 0

[<EntryPoint>]
let main (_: string array) : int =
    let r = id6<int, string, bool, int, string, bool, int> 0 + id6<bool, int, string, bool, int, string, bool> true
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT98 (Audit R10 P1-1): `tcTypeContainsTvar` detects unconstrained `'U` inside generic record `Box<'U>` against `OptBox<Box<int>>` -> CCS8502!
    RT-NegDiag "RT98_GenericRecordTvarInConstrainedAbbrevRejected" @'
module RT98

type Box<'U> = { Val: 'U }
type OnlyIntBox<'X when 'X : (Box<int> | int)> = 'X

let bad<'U> (b: OnlyIntBox<Box<'U>>) : int = 0
'@ "CCS8502"

    # RT99a (Audit R10 P1-2): Non-numeric arithmetic `u + 1` on opaque outer witness `'U` inside `match 'T with` arm rejected -> CCS0001!
    RT-NegDiag "RT99a_OpaqueWitnessArithInTypeMatchArmRejected" @'
module RT99a

let bad<'T, 'U when 'T : (Option<'U> | int)> (x: 'T) (u: 'U) : int =
    match 'T with
    | Option<'U> -> u + 1
    | int -> x
'@ "CCS0001"

    # Ordering is inferred and checked at instantiation (set 0113).
    RT-NegDiag "RT99b_FunctionWitnessOrderingRejected" @'
module RT99b

let bad<'U> (u: 'U) (v: 'U) : bool = u < v
let test (f: int -> int) : bool = bad f f
'@ "CLEF4008"

    # RT100a (Audit R10 P1-3): CE overload scoring with nested swapped-name parameterized abbrev + owner closed-set constraint picks exact overload!
    RT-PosNative "RT100a_CeNestedAbbrevWithOwnerClosedSetConstraintOk" @'
module RT100a

type Inner<'A, 'B> = 'A * 'B
type Outer<'A, 'B> = Inner<Option<'B>, 'A>

module Pick : ceBuilder =
    let Yield<'T when 'T : (int | string)> (x: Outer<'T, string>) : int =
        match 'T with
        | int -> 42
        | string -> 10
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

[<EntryPoint>]
let main (_: string array) : int =
    let v : Option<string> * int = (Some "hi", 7)
    let r = Pick { yield v }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT100b (Audit R10 P1-3): CE overload scoring rejects out-of-set argument to nested abbrev constrained on `ownerFi` -> CCS8490!
    RT-NegDiag "RT100b_CeNestedAbbrevOutOfSetOwnerConstraintRejected" @'
module RT100b

type Inner<'A, 'B> = 'A * 'B
type Outer<'A, 'B> = Inner<Option<'B>, 'A>

module Pick : ceBuilder =
    let Yield<'T when 'T : (int | string)> (x: Outer<'T, string>) : int = 42
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

let bad () : int =
    let v : Option<string> * bool = (Some "hi", true)
    Pick { yield v }
'@ "CCS8490"

    # RT101a (Enum Migration + Pure-NTU Enums in Closed Sets): Distinct nominal `enum`s inside closed-set `match 'T with` across Native + MLIR + JSIR!
    RT-PosNative "RT101a_PureNtuEnumsInClosedSetTypeMatch" @'
module RT101a

type Color =
    | Red = 0
    | Green = 1
    | Blue = 2

type Mode =
    | Fast = 0
    | Safe = 1

let score<'T when 'T : (Color | Mode | int)> (x: 'T) : int =
    match 'T with
    | Color -> int x + 10
    | Mode -> int x + 20
    | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    let r = score Color.Blue + score Mode.Safe + score 9
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT97c (Audit R10 P0-4): Explicit type-arg phantom interaction (`sameType<'A, 'B> ()`) caught at def-site -> CCS8502!
    RT-NegDiag "RT97c_ExplicitTypeArgPhantomInteractionCaught" @'
module RT97c

let sameType<'X, 'Y when 'X : (int | string) and 'Y : ('X)> () : int = 0

let bad<'A, 'B when 'A : (int | string) and 'B : (int | string)> () : int =
    sameType<'A, 'B> ()
'@ "CCS8502"

    # RT101b (Enum Migration — CsPlatMode + CsEvalKind + CsGuardVerdict + CsHeadFilterStatus.Unique):
    # Guarded `when` with nested int-returning `match 'U with` + `Platform.wordSize` + head-directed unannotated lambda!
    RT-PosNative "RT101b_NestedIntGuardAndHeadFilterUniqueOk" @'
module RT101b

type Box = { Count: int }

let apply<'U, 'V when 'U : (int | string) and 'V : (int | (Box -> int))> (_u: 'U) (b: Box) (v: 'V) : int =
    match 'V with
    | int when (match 'U with | int -> 64 | string -> 32) = Platform.wordSize -> v + 10
    | int -> v + 1
    | (Box -> int) -> v b

[<EntryPoint>]
let main (_: string array) : int =
    let bx = { Count = 30 }
    let r1 = apply 0 bx 2
    let r2 = apply "hi" bx (fun c -> c.Count)
    Console.writeln (Format.int (r1 + r2))
    0
'@ "42"

    # RT101c (Enum Migration — CsHeadFilterStatus.NoMatch & Ambiguous):
    # Deferred lambda with 0 matching fn heads -> CCS8502, and >1 matching fn heads -> CCS8506!
    RT-NegDiag "RT101c_HeadFilterNoMatchRejected" @'
module RT101c

let f<'V when 'V : (int | string)> (v: 'V) : int = 0
let bad () : int = f (fun x -> x + 1)
'@ "CCS8502"

    RT-NegDiag "RT101d_HeadFilterAmbiguousRejected" @'
module RT101d

let f<'V when 'V : ((int -> int) | (string -> int))> (v: 'V) : int = 0
let bad () : int = f (fun x -> 1)
'@ "CCS8506"

    # RT102a (Audit R11 P0-1a): `match 'A with` scrutinee interacts with `'B` in arm body (`b + 1` under `'A = string`) -> CCS0001!
    RT-NegDiag "RT102a_TypeMatchScrutineeArmBodyInteractionCaught" @'
module RT102a

let smuggle<'A, 'B when 'A : (int | string) and 'B : (int | string)> (a: 'A) (b: 'B) : int =
    match 'A with
    | int -> 0
    | string -> b + 1
'@ "CCS0001"

    # RT102b (Audit R11 P0-1b): `match a with | v -> noBothStr (v, b)` propagates scrutinee typar mask into pattern binder -> CCS8502!
    RT-NegDiag "RT102b_MatchPatternBinderInteractionCaught" @'
module RT102b

let noBothStr<'P when 'P : ((int * int) | (int * string) | (string * int))> (p: 'P) : int = 0

let smuggle<'A, 'B when 'A : (int | string) and 'B : (int | string)> (a: 'A) (b: 'B) : int =
    match a with
    | v ->
        let _ = noBothStr (v, b)
        0
'@ "CCS8502"

    # RT103a..e (Audit R11 P0-2): `NK_UNARY` (`-`, `not`, `~~~`) and `NK_BINOP` (`&&`, mixed `int + float`, float bitwise) reject ill-typed operands -> CCS0001!
    RT-NegDiag "RT103a_UnaryMinusOpaqueRejected" @'
module RT103a

let bad<'U> (u: 'U) : 'U = -u
'@ "CCS0001"

    RT-NegDiag "RT103b_UnaryNotOpaqueRejected" @'
module RT103b

let bad<'U> (u: 'U) : bool = not u
'@ "CCS0001"

    RT-NegDiag "RT103c_LogicalAndOpaqueRejected" @'
module RT103c

let bad<'U> (u: 'U) (v: 'U) : bool = u && v
'@ "CCS0001"

    RT-NegDiag "RT103d_MixedIntFloatAddRejected" @'
module RT103d

let bad<'A, 'B when 'A : (int | float) and 'B : (int | float)> (a: 'A) (b: 'B) : int =
    let r = a + b
    0
'@ "CCS0001"

    RT-NegDiag "RT103e_FloatBitwiseAndRejected" @'
module RT103e

let bad<'A when 'A : (int | float)> (a: 'A) : int =
    let r = a &&& a
    0
'@ "CCS0001"

    # RT104 (Audit R11 P0-3): Alt-world (`Platform.is64Bit = false`) `when`-guarded arm contract MUST be checked by ProofKernel -> CCS8482!
    RT-NegDiag "RT104_AltWorldContractRefuted" @'
module RT104

let bad<'T when 'T : (int | string)> (x: 'T) : int =
    ensure (fun r -> r > 0)
    match 'T with
    | int when Platform.is64Bit -> 1
    | int -> -5
    | string -> 2
'@ "CCS8482"

    # RT105 (Audit R11 P0-4): Invalid constrained abbrev `OnlyInt<string>` on RHS of OR pattern inside `match 'T with` rejected -> CCS8502!
    RT-NegDiag "RT105_InvalidAbbrevOnTypePatOrRhsRejected" @'
module RT105

type OnlyInt<'X when 'X : (int)> = 'X

let bad<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int -> 1
    | string | OnlyInt<string> -> 2
'@ "CCS8502"

    # RT106a (Audit R11 P0-5a): Chained unconstrained wrapper abbrev `Id2<'X> = Id1<'X>` scores 1 (< 2),
    # so `ceImplicitYield` refuses to implicitly yield `42` (total stays 0; explicit `yield 42` adds 1 -> 1, NOT 2)!
    RT-PosNative "RT106a_CeChainedUnconstrainedAbbrevNotImplicitlyYielded" @'
module RT106a

type Id1<'X> = 'X
type Id2<'X> = Id1<'X>

type Acc = { mutable Total: int }

module Flat : ceFlatYield, ceImplicitYield =
    let Init () : Acc = { Total = 0 }
    let Run (a: Acc) : int = a.Total
    [<CeOp("YieldInto")>]
    let YieldAny<'X> (a: Acc) (v: Id2<'X>) : unit = a.Total <- a.Total + 1

[<EntryPoint>]
let main (_: string array) : int =
    let r = Flat {
        42
        yield 42
    }
    Console.writeln (Format.int r)
    0
'@ "1"

    # RT106a2 (Audit R11 P0-5a): Because `Id2<'X>` scores 1 (< 2), `[<MustUse>]` call inside `ceImplicitYield` still emits CCS8900!
    RT-WarnDiag "RT106a2_CeChainedUnconstrainedAbbrevPreservesMustUseCCS8900" @'
module RT106a2

type Id1<'X> = 'X
type Id2<'X> = Id1<'X>

type Acc = { mutable Total: int }

module Flat : ceFlatYield, ceImplicitYield =
    let Init () : Acc = { Total = 0 }
    let Run (a: Acc) : int = a.Total
    [<CeOp("YieldInto")>]
    let YieldAny<'X> (a: Acc) (v: Id2<'X>) : unit = a.Total <- a.Total + 1

[<MustUse("must use result")>]
let mk () : int = 42

let run () : int =
    Flat {
        mk ()
    }
'@ "CCS8900"

    # RT106b (Audit R11 P0-5b): Direct closed-set vs wrapped closed-set abbrev tie at score 2 -> CCS8493!
    RT-NegDiag "RT106b_CeDirectVsWrappedClosedSetTie" @'
module RT106b

type StrInt<'V when 'V : (int | string)> = 'V
type WrapStrInt<'V> = StrInt<'V>

module Pick : ceBuilder =
    let Yield<'V when 'V : (int | string)> (v: 'V) : int = 1
    let Yield<'V> (v: WrapStrInt<'V>) : int = 2
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

let bad () : int =
    Pick {
        yield 42
    }
'@ "CCS8493"

    # RT106c (Audit R11 P0-5c): Dependent closed-set CE overload `'Child : (Option<'A> | int)` respects owner `'A : (int | string)` and selects `YieldB`!
    RT-PosNative "RT106c_CeDependentClosedSetRespectsOwnerConstraintOk" @'
module RT106c

module Pick : ceBuilder =
    let Yield<'A, 'Child when 'A : (int | string) and 'Child : (Option<'A> | int)> (v: 'Child) : int = 10
    let Yield<'Child when 'Child : (Option<bool> | string)> (v: 'Child) : int = 42
    let Combine (a: int) (b: int) : int = a + b
    let Delay (f: unit -> int) : int = f ()

[<EntryPoint>]
let main (_: string array) : int =
    let ob : Option<bool> = Some true
    let r = Pick { yield ob }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT107a (Audit R11 P0-6a): `struct (int * int)` closed-set rejects non-struct tuple `(1, 2)` -> CCS8502!
    RT-NegDiag "RT107a_StructTupleRejectsRefTuple" @'
module RT107a

let g<'T when 'T : (struct (int * int))> (x: 'T) : int = 1
let callBad () : int = g (1, 2)
'@ "CCS8502"

    # RT107b (Audit R11 P0-6b): `struct (int * int)` and `(int * int)` are distinct nominal members and both match accurately!
    RT-PosNative "RT107b_StructAndRefTupleDistinctInClosedSetOk" @'
module RT107b

let classify<'T when 'T : (struct (int * int) | (int * int))> (x: 'T) : int =
    match 'T with
    | struct (int * int) -> 40
    | (int * int) -> 2

[<EntryPoint>]
let main (_: string array) : int =
    let r = classify (struct (1, 2)) + classify (3, 4)
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT108a (Audit R11 P0-7a): Sealed module implementing `signature ... end` with constrained type abbreviation & generic record succeeds!
    RT-PosNative "RT108a_SealedSigConstrainedAbbrevAndGenericRecOk" @'
module RT108a

signature
    type Num<'T when 'T : (int | string)> = 'T
    type Box<'T> = { V: 'T }
    val f<'T> (x: Num<'T>) : int
end
module Impl =
    type Num<'T when 'T : (int | string)> = 'T
    type Box<'T> = { V: 'T }
    let f<'T> (x: Num<'T>) : int =
        match 'T with
        | int -> x + 40
        | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (Impl.f 0 + Impl.f "hi"))
    0
'@ "42"

    # RT108b (Audit R11 P0-7b): Sealed module whose transparent abbreviation RHS mismatches signature -> CCS8460!
    RT-NegDiag "RT108b_SealedSigAbbrevRhsMismatchRejected" @'
module RT108b

signature
    type Pair<'T> = 'T * int
    val id (x: int) : int
end
module Impl =
    type Pair<'T> = 'T * string
    let id (x: int) : int = x
'@ "CCS8460"

    # RT109a (Audit R11 P0-8a): Cross-constraint outer-parametric collision in relational cluster rejected -> CCS8511!
    RT-NegDiag "RT109a_CrossConstraintRelationalOuterParamCollision" @'
module RT109a

let bad<'U, 'A, 'T when 'A : (Option<'U> | string) and 'T : ('A | int) and 'T : (Option<int> | int)> (x: 'T) : int = 0
'@ "CCS8511"

    # RT109b (Audit R11 P0-8b): Cross-constraint outer-parametric collision across conjoined unary constraints rejected -> CCS8511!
    RT-NegDiag "RT109b_CrossConstraintUnaryOuterParamCollision" @'
module RT109b

let bad<'U, 'T when 'T : (Option<'U> | int) and 'T : (Option<int> | string)> (x: 'T) : int = 0
'@ "CCS8511"

    # RT110 (Audit R11 P0-9): Unannotated generic `let` returning non-`int` (`string`) with `ensure (fun r -> r = "hi")` succeeds!
    RT-PosNative "RT110_UnannotatedGenericLetNonIntEnsureOk" @'
module RT110

let f<'T when 'T : (int | string)> (x: 'T) =
    ensure (fun r -> r = "hi")
    "hi"

[<EntryPoint>]
let main (_: string array) : int =
    let s = f 1
    Console.writeln (Format.int (String.length s + 40))
    0
'@ "42"

    # RT111 (Audit R11 P0-10): Bidirectional head-directed filtering handles `Some (fun c -> c.Locked)` against `Option<'Inst -> bool>`!
    RT-PosNative "RT111_BidirectionalSomeLambdaHeadFilterOk" @'
module RT111

type Counter = { Locked: bool }
type OptFn<'Inst, 'V when 'V : (int | Option<'Inst -> bool>)> = 'V
type Part<'Inst> = { Run: 'Inst -> int }

let make<'Inst, 'V> (v: OptFn<'Inst, 'V>) : Part<'Inst> =
    match 'V with
    | int -> { Run = fun (_: 'Inst) -> v }
    | Option<'Inst -> bool> ->
        { Run = fun (c: 'Inst) ->
            match v with
            | Some pred -> if pred c then 42 else 0
            | None -> 1 }

let useIt () : Part<Counter> = make (Some (fun c -> c.Locked))

[<EntryPoint>]
let main (_: string array) : int =
    let p = useIt ()
    let c = { Locked = true }
    Console.writeln (Format.int (p.Run c))
    0
'@ "42"

    # RT112a (Audit R11 P1-1a): `@deprecated` on generic closed-set function emits `CCS8902`!
    RT-WarnDiag "RT112a_ObsoleteOnGenericClosedSetFnEmitsCCS8902" @'
module RT112a

/// @deprecated: use v2
let oldFn<'T when 'T : (int | string)> (x: 'T) : int = 0

let useIt () : int = oldFn 1
'@ "CCS8902"

    # RT112b (Audit R11 P1-1b): `[<MustUse("check result")>]` on generic closed-set function emits `CCS8900`!
    RT-WarnDiag "RT112b_MustUseOnGenericClosedSetFnEmitsCCS8900" @'
module RT112b

[<MustUse("check result")>]
let checkFn<'T when 'T : (int | string)> (x: 'T) : int = 1

let useIt () : int =
    checkFn 1
    0
'@ "CCS8900"

    # RT113 (Audit R11 P1-2): 33-deep nested expression wrapping inner `match 'B with` succeeds cleanly (depth cap 64, no false CCS8507/CCS8508)!
    RT-PosNative "RT113_DeepNestedTypeMatchDepth33Ok" @'
module RT113

let f<'A, 'B when 'A : (int | string) and 'B : (int | bool)> (a: 'A) (b: 'B) : int =
    match 'A with
    | int ->
        1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 +
        (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 +
        (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 +
        (1 + (1 + (1 + (match 'B with | int -> b | bool -> if b then 9 else 0)))))))))))))))))))))))))))))))))
    | string -> 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 0 true))
    0
'@ "42"

    # RT114 (Audit R12 P0-1): `Promise.resolve 42` in JSIR emits `Promise.resolve(42)`, NEVER `__clef_simd_match_eq16`!
    $rt114Src = Join-Path $tmp "RT114_PromiseResolveJsir.clef"
    $rt114Js  = Join-Path $tmp "RT114_PromiseResolveJsir.mjs"
    [System.IO.File]::WriteAllText($rt114Src, @'
module RT114
let f () : Promise<int> = Promise.resolve 42
'@, [System.Text.UTF8Encoding]::new($false))
    $r114 = Run-Proc $ClefExe @("compile", $rt114Src, "--target", "jsir", "-o", $rt114Js)
    $js114 = if (Test-Path $rt114Js) { [System.IO.File]::ReadAllText($rt114Js) } else { "" }
    $fnIdx114 = $js114.IndexOf("export function f(")
    $fnBody114 = if ($fnIdx114 -ge 0) { $js114.Substring($fnIdx114) } else { "" }
    Assert-RT "RT114_PromiseResolveNoSimdOpcodeCollision" ($r114.ExitCode -eq 0 -and ($fnBody114 -match "Promise\.resolve\(42\)") -and -not ($fnBody114 -match "__clef_simd_match_eq")) "rc=$($r114.ExitCode) fnBody=$fnBody114"

    # RT115a (Audit R12 P0-2): Unsound `M1.Assoc` with `ensure (1 = 2)` MUST be rejected (`CCS8482`) even when `M2.Assoc(+)` is used!
    RT-NegDiag "RT115a_UnsoundSameNameLawSchemaRefuted" @'
module RT115a

module M1 =
    prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
        ensure (1 = 2)
        ()

module M2 =
    prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
        ensure (op (op a b) c = op a (op b c))
        ()

let f<'T when 'T : (int) with M2.Assoc(+)> (x: 'T) : int = 0
'@ "CCS8482"

    # RT115b (Audit R12 P2-2): Standalone library law schema `prove Assoc<'T> (op: 'T -> 'T -> 'T) ...` with 0 in-file callers succeeds!
    RT-PosNative "RT115b_StandaloneUnreferencedLawSchemaAccepted" @'
module RT115b

prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
    ensure (op (op a b) c = op a (op b c))
    ()

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int 42)
    0
'@ "42"

    # RT115c (Audit R12 P0-2 sibling): Law schema with non-`op`-dependent unsettled `ensure (a > 0)` MUST still fail (`CCS8483`)!
    RT-NegDiag "RT115c_LawSchemaUnrelatedUnsettledEnsureRejected" @'
module RT115c

prove BadLaw<'T> (op: 'T -> 'T -> 'T) (a: int) (b: 'T) =
    ensure (a > 0)
    ()
'@ "CCS8483"

    # RT116a (Audit R12 P0-3a): Mutable local assigned a closed-set var interacts with another typar -> must NOT factorize away pair!
    RT-NegDiag "RT116a_MutableLocalBodyInteractionDetected" @'
module RT116a

let needHelper<'X, 'Y> (x: Option<'X>) (y: 'Y) : int = 0

let f<'A, 'B when 'A : (int | string) and 'B : (int | string)> (a: 'A) (b: 'B) : int =
    let mutable r : Option<'A> = None
    r <- Some a
    let _ = needHelper r b
    ensure (1 = 2)
    0
'@ "CCS8482"

    # RT116b (Audit R12 P0-3b): Erased `prove let` binding interacting across typars -> must NOT factorize away pair!
    RT-NegDiag "RT116b_ProveLetBodyInteractionDetected" @'
module RT116b

let samePair<'X, 'Y> (x: 'X) (y: 'Y) : bool = true

let f<'A, 'B when 'A : (int | string) and 'B : (int | string)> (a: 'A) (b: 'B) : int =
    prove let pa = a
    prove (samePair pa b && (1 = 2))
    0
'@ "CCS8482"

    # RT117a (Audit R12 P0-4a): Float modulo `1.0 % 2.0` rejected with `CCS0001`!
    RT-NegDiag "RT117a_FloatModRejected" @'
module RT117a

let bad (x: float) (y: float) : float = x % y
'@ "CCS0001"

    RT-NegDiag "RT117b_FunctionWitnessEqRejected" @'
module RT117b

let bad<'U> (x: 'U) (y: 'U) : bool = x = y
let test (f: int -> int) : bool = bad f f
'@ "CLEF4008"

    RT-NegDiag "RT117c_RecordWithFunctionEqRejected" @'
module RT117c

type Point = { X: int -> int; Y: int }
let bad (a: Point) (b: Point) : bool = a = b
'@ "CLEF4008"

    # RT118a (Audit R12 P0-5a): Signature constrained abbreviation hijacking (`OnlyInt` widened/narrowed by module) rejected -> `CCS8460`!
    RT-NegDiag "RT118a_SigAbbrevConstraintMismatchRejected" @'
module RT118a

signature
    type OnlyInt<'T when 'T : (int)> = 'T
    val f<'T> : OnlyInt<'T> -> int
end
module Impl =
    type OnlyInt<'T when 'T : (int | string)> = 'T
    let f<'T> (x: OnlyInt<'T>) : int = 0
'@ "CCS8460"

    # RT118b (Audit R12 P0-5b): Sealed module narrowing a generic record's closed-set constraint vs signature -> `CCS8460`!
    RT-NegDiag "RT118b_SigGenericRecordNarrowingRejected" @'
module RT118b

signature
    type Box<'T when 'T : (int | string)> = { V: 'T }
end
module Impl =
    type Box<'T when 'T : (int)> = { V: 'T }
'@ "CCS8460"

    # RT118c (Audit R12 P0-5c): Signature transparent type abbreviation implemented by nominal record -> `CCS8460`!
    RT-NegDiag "RT118c_SigTransparentAbbrevImplementedByRecordRejected" @'
module RT118c

signature
    type MyInt = int
end
module Impl =
    type MyInt = { V: int }
'@ "CCS8460"

    # RT119a (Audit R12 P0-6a): `npglued` detects `struct (1, 2)` vs `(1, 2)` mismatch on overlapping incomparable arms -> `CCS8509`!
    RT-NegDiag "RT119a_NpGluedStructVsRefTupleMismatch" @'
module RT119a

let f<'A, 'B, 'T when 'A : (int | string) and 'B : (int | bool) and 'T : ('A | 'B)> (x: 'T) =
    match 'T with
    | 'A -> struct (1, 2)
    | 'B -> (1, 2)
'@ "CCS8509"

    # RT119b (Audit R12 P0-6b): Passing reference tuple `(1, 2)` where `struct (int * int)` is expected -> `CCS0001`!
    RT-NegDiag "RT119b_RefTuplePassedAsStructTupleRejected" @'
module RT119b

let takesStruct (p: struct (int * int)) : int = 0
let bad () : int = takesStruct (1, 2)
'@ "CCS0001"

    # RT120a (Audit R12 P0-7): Carried-law named function witness `addInt` (`int -> int -> int`) rejected when `'T = string` -> `CCS8510`!
    RT-NegDiag "RT120a_LawFnWitnessTypeMismatchRejected" @'
module RT120a

let addInt (a: int) (b: int) : int = a + b

prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
    ensure (op (op a b) c = op a (op b c))
    ()

let bad<'T when 'T : (int | string) with Assoc(addInt)> (x: 'T) : int = 0
'@ "CCS8510"

    # RT120b (Audit R12 P1-7a): Bogus extra witness args on 0-fn-param carried law `with Triv(bogus123)` rejected -> `CCS8510`!
    RT-NegDiag "RT120b_SpuriousLawWitnessArgsRejected" @'
module RT120b

prove Triv<'T> (x: 'T) =
    ensure (x = x)
    ()

let bad<'T when 'T : (int) with Triv(totallyBogus123)> (x: 'T) : int = 0
'@ "CCS8510"

    # RT120c (Audit R12 P1-7b): Malformed qualified operator witness `with Assoc(BogusMod.(+))` rejected -> `CCS8510`!
    RT-NegDiag "RT120c_MalformedQualifiedOpWitnessRejected" @'
module RT120c

prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
    ensure (op (op a b) c = op a (op b c))
    ()

let bad<'T when 'T : (int) with Assoc(BogusMod.(+))> (x: 'T) : int = 0
'@ "CCS8510"

    # RT121a (Audit R12 P1-1a): `Option<int> | option<int>` duplicate rejected -> `CCS8511`!
    RT-NegDiag "RT121a_OptionLowercaseDuplicateRejected" @'
module RT121a

let bad<'T when 'T : (Option<int> | option<int>)> (x: 'T) : int = 0
'@ "CCS8511"

    # RT121b (Audit R12 P1-1b): `Option<int>` matched by `| option<int>` succeeds cleanly!
    RT-PosNative "RT121b_OptionLowercaseTypeMatchOk" @'
module RT121b

let f<'T when 'T : (Option<int> | int)> (x: 'T) : int =
    match 'T with
    | option<int> ->
        match x with
        | Some v -> v
        | None -> 0
    | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f (Some 40) + f 2))
    0
'@ "42"

    # RT122 (Audit R12 P1-2): Nested `match 'A` / `match 'B` with `OnlyInt<'A>` only checked on reachable rows!
    RT-PosNative "RT122_NestedTypeMatchReachableAbbrevOk" @'
module RT122

type OnlyInt<'T when 'T : (int)> = 'T

let f<'A, 'B when 'A : (int | string) and 'B : (int | string)> (a: 'A) (b: 'B) : int =
    match 'A with
    | int ->
        match 'B with
        | OnlyInt<'A> -> a + b
        | _ -> a + 10
    | string -> 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 20 22))
    0
'@ "42"

    # RT123 (Audit R12 P1-3): Sealed module external call uses signature's closed set for head-directed lambda filtering!
    RT-PosNative "RT123_SealedSigHeadDirectedLambdaFilterOk" @'
module RT123

type C = { Val: int }
type D = { Name: string }

signature
    val mk<'T when 'T : (C -> int)> : 'T -> int
end
module M =
    let mk<'T when 'T : ((C -> int) | (D -> int))> (f: 'T) : int =
        match 'T with
        | (C -> int) -> f { Val = 42 }
        | (D -> int) -> f { Name = "x" }

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M.mk (fun c -> c.Val)))
    0
'@ "42"

    # RT124a (Audit R12 P1-4a): Tail `[<MustUse>]` expression in `ceFlatYield, ceImplicitYield` emits `CCS8900`!
    RT-WarnDiag "RT124a_TailMustUseInCeFlatYieldWarnsCCS8900" @'
module RT124a

[<MustUse("do not discard")>]
let important () : int = 7

module MiniCe : ceBuilder, ceFlatYield, ceImplicitYield =
    let Init () : int = 0
    let YieldInto (acc: int) (s: string) : unit = ()
    let Run (acc: int) : int = acc

let f () : int =
    MiniCe {
        "hello"
        important ()
    }
'@ "CCS8900"

    # RT124b (Audit R12 P1-4b): CE overloading distinguishes `struct (int * int)` from `(int * int)`!
    RT-PosNative "RT124b_CeStructVsRefTupleOverloadOk" @'
module RT124b

type Acc = { mutable Sum: int }

module TupCe : ceBuilder, ceFlatYield, ceImplicitYield =
    let Init () : Acc = { Sum = 0 }
    let YieldInto (acc: Acc) (p: struct (int * int)) : unit =
        let (a, b) = p
        acc.Sum <- acc.Sum + a * 10 + b
    let YieldInto (acc: Acc) (p: int * int) : unit =
        let (a, b) = p
        acc.Sum <- acc.Sum + a * 100 + b
    let Run (acc: Acc) : int = acc.Sum

[<EntryPoint>]
let main (_: string array) : int =
    let r = TupCe {
        struct (1, 2)
        (3, 4)
    }
    Console.writeln (Format.int r)
    0
'@ "316"

    # RT125 (Audit R12 P1-5): Unannotated generic `let` returning a record with `ensure (fun r -> r.X > 0)` succeeds!
    RT-PosNative "RT125_UnannotatedGenericLetRecordEnsureOk" @'
module RT125

type Box = { X: int }

let mk<'T when 'T : (int | string)> (v: 'T) =
    ensure (fun r -> r.X > 0)
    match 'T with
    | int -> { X = 42 }
    | string -> { X = 7 }

[<EntryPoint>]
let main (_: string array) : int =
    let b = mk 1
    Console.writeln (Format.int b.X)
    0
'@ "42"

    # RT126 (Audit R12 P1-6): `[<MustUse>]` on generic record propagates to monomorphized instances -> `CCS8900`!
    RT-WarnDiag "RT126_MustUseOnGenericRecordPropagatesCCS8900" @'
module RT126

[<MustUse("use box")>]
type Box<'T when 'T : (int | string)> = { V: 'T }

let mkBox<'T when 'T : (int | string)> (x: 'T) : Box<'T> = { V = x }

let bad () : int =
    mkBox 42
    0
'@ "CCS8900"

    # RT127 (Audit R12 P2-3c): DU case payload `| S of struct (int * int)` preserves struct tuple type!
    RT-PosNative "RT127_DuPayloadStructTuplePreserved" @'
module RT127

type Shape =
    | S of struct (int * int)
    | R of (int * int)

let evalShape (sh: Shape) : int =
    match sh with
    | S p ->
        let (a, b) = p
        a + b
    | R (a, b) -> a * b

[<EntryPoint>]
let main (_: string array) : int =
    let x = evalShape (S (struct (10, 32)))
    Console.writeln (Format.int x)
    0
'@ "42"

    # RT128 (Audit R13 P0-1): Calling closed-set `prove` law schema `prove (FakeLaw add 1 2)` CANNOT bypass ProofKernel to prove `1 = 2`!
    # Under RFC 0006 Phase 0 P0-02, direct HOF call `op x y` inside monomorphized `FakeLaw<int>` is rejected even earlier as `CCS8480`.
    RT-NegDiag "RT128_ClosedSetLawSchemaCallCannotBypassProofKernel" @'
module RT128

let add (a: int) (b: int) : int = a + b
prove FakeLaw<'T when 'T : (int)> (op: 'T -> 'T -> 'T) (x: 'T) (y: 'T) =
    ensure (op x y = x && x = y)
    ()
let proveFalse () : int =
    prove (FakeLaw add 1 2)
    prove (1 = 2)
    0
'@ "CCS8480"

    # RT128b (Audit R13 P0-1 non-HOF companion): Non-HOF closed-set `prove` law schema CANNOT bypass ProofKernel to prove `1 = 2` (`CCS8483`)!
    RT-NegDiag "RT128b_ClosedSetNonHofLawSchemaCannotBypassProofKernel" @'
module RT128b

prove FakeLaw2<'T when 'T : (int)> (x: 'T) (y: 'T) =
    ensure (x = y)
    ()
let proveFalse () : int =
    prove (FakeLaw2 1 2)
    prove (1 = 2)
    0
'@ "CCS8483"

    # RT129 (Audit R13 P0-2): Interior-mutable record field (`let c = { X = 0 }; c.X <- fnA a; c.X + fnB b`) couples `'A` and `'B` -> `CCS8482`!
    RT-NegDiag "RT129_InteriorMutableRecordCouplesClosedSetTypars" @'
module RT129

type Box = { mutable X: int }
let fnA<'T when 'T : (int | string)> (x: 'T) : int =
    ensure (fun r -> r = (match 'T with | int -> 1 | string -> 0))
    match 'T with | int -> 1 | string -> 0
let fnB<'T when 'T : (bool | int)> (y: 'T) : int =
    ensure (fun r -> r = (match 'T with | bool -> 1 | int -> 0))
    match 'T with | bool -> 1 | int -> 0
let bad<'A, 'B when 'A : (int | string) and 'B : (bool | int)> (a: 'A) (b: 'B) : int =
    ensure (fun r -> r > 0)
    let c = { X = 0 }
    c.X <- fnA a
    c.X + fnB b
'@ "CCS8482"

    # RT130a (Audit R13 P0-3a): Hygienic carried-law witness resolution prevents `Laws.myOp` capturing caller's `myOp` (`a - b`) -> `CCS8510`!
    RT-NegDiag "RT130a_CarriedLawWitnessNoNameCapture" @'
module RT130a

module Laws =
    let myOp (a: int) (b: int) : int = a + b
    prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
        ensure (op (op a b) c = op a (op b c))
        ()

let myOp (a: int) (b: int) : int = a - b
let bad<'T when 'T : (int) with Laws.Assoc(myOp)> (x: 'T) : int = 0
'@ "CCS8510"

    # RT130b (Audit R13 P0-3b): Unqualified witness `User.myAdd` inside `module User` passed to `Laws.Assoc(myAdd)` succeeds hygienically!
    RT-PosNative "RT130b_CarriedLawWitnessInCallerModuleOk" @'
module RT130b

module Laws =
    let myAdd (a: int) (b: int) : int = a - b
    prove Assoc<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) (c: 'T) =
        ensure (op (op a b) c = op a (op b c))
        ()

module User =
    let myAdd (a: int) (b: int) : int = a + b
    let ok<'T when 'T : (int) with Laws.Assoc(myAdd)> (x: 'T) : int = 42

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (User.ok 1))
    0
'@ "42"

    # RT131a (Audit R13 P1-1a): Operator witness `<` (`int -> int -> bool`) rejected for `'T -> 'T -> 'T` -> `CCS8510`!
    RT-NegDiag "RT131a_OpWitnessReturnTypeMismatchRejected" @'
module RT131a

prove SameSelf<'T> (op: 'T -> 'T -> 'T) (x: 'T) = ensure (op x x = op x x); ()
let bad<'T when 'T : (int) with SameSelf(<)> (x: 'T) : int = 0
'@ "CCS8510"

    # RT131b (Audit R13 P1-1b): Unannotated generic fn witness `retInt<'A> (x: 'A) = 42` rejected for `f: 'T -> 'T` on `'T = string` -> `CCS8510`!
    RT-NegDiag "RT131b_UnannotatedGenericWitnessReturnMismatchRejected" @'
module RT131b

let retInt<'A> (x: 'A) = 42
prove Idem<'T> (f: 'T -> 'T) (x: 'T) = ensure (f x = f x); ()
let bad<'T when 'T : (int | string) with Idem(retInt)> (x: 'T) : int = 0
'@ "CCS8510"

    # RT132 (Audit R13 P1-2): Non-generic carried law with spurious witness args `with ConcreteTriv(totallyBogus123)` rejected -> `CCS8510`!
    RT-NegDiag "RT132_NonGenericCarriedLawSpuriousWitnessRejected" @'
module RT132

prove ConcreteTriv = ensure (1 = 1); ()
let bad<'T when 'T : (int | string) with ConcreteTriv(totallyBogus123)> (x: 'T) : int = 0
'@ "CCS8510"

    # RT133 (Audit R13 P1-3): Sealed module narrowing `prove Law<'T when 'T : (int | string)>` to `'T : (int)` rejected -> `CCS8460`!
    RT-NegDiag "RT133_SigProveLawNarrowingRejected" @'
module RT133

signature
    prove Law<'T when 'T : (int | string)> : 'T -> unit
end
module M =
    prove Law<'T when 'T : (int)> (x: 'T) = ensure (x = x); ()
'@ "CCS8460"

    # RT134 (Audit R13 P1-4): Unexported private type abbreviation inside sealed module cannot leak globally -> `CCS0039`!
    RT-NegDiag "RT134_SealedModulePrivateAbbrevDoesNotLeak" @'
module RT134

signature
    val ok : int -> int
end
module M =
    type Secret<'T when 'T : (int)> = 'T
    let ok (x: int) : int = x

let bad<'T> (x: Secret<'T>) : int = 0
'@ "CCS0039"

    # RT135 (Audit R13 P2-1): Head-directed tuple filtering distinguishes arity `(Option<int> * int)` vs `(Option<int> * int * int)`!
    RT-PosNative "RT135_HeadFilterTupleArityDisambiguated" @'
module RT135

let f<'T when 'T : ((Option<int> * int) | (Option<int> * int * int))> (x: 'T) : int =
    match 'T with
    | Option<int> * int -> 42
    | Option<int> * int * int -> 3

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f (None, 1)))
    0
'@ "42"

    # RT136 (Audit R13 P2-2): Struct-vs-ref tuple mismatch inside `Option<struct (int * int)>` rejected -> `CCS0001`!
    RT-NegDiag "RT136_OptionWrappedStructVsRefTupleMismatchRejected" @'
module RT136

let takes (o: Option<struct (int * int)>) : int = 0
let bad () : int = takes (Some (1, 2))
'@ "CCS0001"

    # RT137 (Audit R14 P0-1): Explicit type args on `NK_FIELD` (`M.valOf<'A>`) mark `'A`/`'B` active -> `CCS8482`!
    RT-NegDiag "RT137_QualifiedExplicitTypeArgCouplesClosedSetTypars" @'
module RT137

module M =
    let valOf<'T when 'T : (int | string)> () : int =
        ensure (fun r -> r = (match 'T with | int -> 0 | string -> 1))
        match 'T with | int -> 0 | string -> 1

let bad<'A, 'B when 'A : (int | string) and 'B : (int | string)> () : int =
    let x = [| 0 |]
    x.[0] <- M.valOf<'A> ()
    let v1 = x.[0]
    x.[0] <- M.valOf<'B> ()
    let v2 = x.[0]
    prove (v1 + v2 < 2)
    0
'@ "CCS8482"

    # RT138a (Audit R14 P0-2a): Incompatible tuple elements `(int * int)` vs `(int * string)` rejected -> `CCS0001`!
    RT-NegDiag "RT138a_TupleElementTypeMismatchRejected" @'
module RT138a

let bad<'T when 'T : (int * string | int * int)> (x: 'T) : int * string =
    match 'T with
    | int * string -> x
    | int * int -> x
'@ "CCS0001"

    # RT138b (Audit R14 P0-2b): Function-parameter struct-vs-ref tuple mismatch rejected -> `CCS0001`!
    RT-NegDiag "RT138b_FnParamStructVsRefTupleMismatchRejected" @'
module RT138b

let takesFn (f: struct (int * int) -> int) : int = f (struct (1, 2))
let refFn (p: int * int) : int = 0
let bad () : int = takesFn refFn
'@ "CCS0001"

    # RT139a (Audit R14 P1-1a): Private `prove` law inside sealed module cannot be used as carried law -> `CCS8460`!
    RT-NegDiag "RT139a_SealedModulePrivateLawRejected" @'
module RT139a

signature S =
    val ok : int -> int
end
module M : S =
    prove secretLaw<'T> (x: 'T) = ensure (x = x); ()
    let ok (x: int) : int = x

let bad<'T when 'T : (int) with M.secretLaw> (x: 'T) : int = 0
'@ "CCS8460"

    # RT139b (Audit R14 P1-1b): Private helper inside sealed module cannot be passed as carried-law witness -> `CCS8460`!
    RT-NegDiag "RT139b_SealedModulePrivateHelperWitnessRejected" @'
module RT139b

prove Comm<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) = ensure (op a b = op b a); ()
signature S =
    val ok : int -> int
end
module M : S =
    let secretOp (a: int) (b: int) : int = a + b
    let ok (x: int) : int = x

let bad<'T when 'T : (int) with Comm(M.secretOp)> (x: 'T) : int = 0
'@ "CCS8460"

    # RT140 (Audit R14 P1-2 / R16 P0-4): Sealed module abstract type implemented as abbrev stays opaque externally -> `CCS8461`!
    RT-NegDiag "RT140_SealedModuleAbstractTypeAbbrevDoesNotLeak" @'
module RT140

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (x: int) : Secret = x

let leak () : int =
    let s : Secret = 42
    s + 1
'@ "CCS8461"

    # RT141 (Audit R14 P1-3): Two modules defining same-named constrained abbrev `Num<'T>` monomorphize cleanly in their own scopes!
    RT-PosNative "RT141_SameNameAbbrevAcrossTwoModulesScopedMonoOk" @'
module RT141

module M1 =
    type Num<'T when 'T : (int)> = 'T
    let f<'T> (x: Num<'T>) : int = x + 40

module M2 =
    type Num<'T when 'T : (string)> = 'T
    let g<'T> (x: Num<'T>) : int = String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M1.f 0 + M2.g "hi"))
    0
'@ "42"

    # RT142 (Audit R14 P1-4): Unannotated generic witness function param (`let badGen<'A> x y = "ok"`) rejected for `string -> string -> string` -> `CCS8510`!
    RT-NegDiag "RT142_UnannotatedGenericWitnessParamRejected" @'
module RT142

prove UnusedOp<'T> (op: 'T -> 'T -> 'T) (x: 'T) = ensure (x = x); ()
let badGen<'A> x y = "ok"
let bad<'T when 'T : (string) with UnusedOp(badGen)> (x: 'T) : int = 0
'@ "CCS8510"

    # RT143 (Audit R14 P2-1): `Ok 1` and `Error "e"` deferred via §3.4 head-directed filtering against `result<int, string>`!
    RT-PosNative "RT143_OkErrorDeferredHeadFilterResultOk" @'
module RT143

let takeRes<'T when 'T : (int | result<int, string>)> (x: 'T) : int =
    match 'T with
    | int -> x
    | result<int, string> ->
        match x with
        | Ok v -> v
        | Error s -> String.length s

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (takeRes (Ok 40) + takeRes (Error "hi")))
    0
'@ "42"

    # RT144a (Audit R15 P0-1a): `NK_LET_TUP` type annotation `(Option<'A> * Option<'B>)` couples `'A` and `'B` at def site -> `CCS8482`!
    RT-NegDiag "RT144a_FactorizationLetTupAnnotationDefSiteRefuted" @'
module RT144a

let valOf<'T when 'T : (int | string)> (o: Option<'T>) : int =
    ensure (fun r -> r = (match 'T with | int -> 0 | string -> 1))
    match 'T with
    | int -> 0
    | string -> 1

let bad<'A, 'B when 'A : (int | string) and 'B : (int | string)> () : int =
    let (x, y) : (Option<'A> * Option<'B>) = (None, None)
    let v1 = valOf x
    let v2 = valOf y
    prove (v1 + v2 < 2)
    0
'@ "CCS8482"

    # RT144b (Audit R15 P0-1b): `NK_ENSURE` result param `r` bound to `retM` (`Option<'A>`) couples `'A` and `'B` at def site -> `CCS8482`!
    RT-NegDiag "RT144b_FactorizationEnsureResultParamDefSiteRefuted" @'
module RT144b

let valOf<'T when 'T : (int | string)> (o: Option<'T>) : int =
    ensure (fun r -> r = (match 'T with | int -> 0 | string -> 1))
    match 'T with
    | int -> 0
    | string -> 1

let bad<'A, 'B when 'A : (int | string) and 'B : (int | string)> (b: Option<'B>) : Option<'A> =
    ensure (fun r -> valOf r + valOf b < 2)
    None
'@ "CCS8482"

    # RT145a (Audit R15 P0-2a): Tuple-vs-non-tuple mismatch `(int * int)` returned as `int` rejected -> `CCS0001`!
    RT-NegDiag "RT145a_TupleVsNonTupleMismatchRejected" @'
module RT145a

let bad<'T when 'T : ((int * int) | int)> (x: 'T) : int = x
'@ "CCS0001"

    # RT145b (Audit R15 P0-2a nested): `Option<int * int>` passed where `Option<int>` expected rejected -> `CCS0001`!
    RT-NegDiag "RT145b_NestedOptionTupleVsIntMismatchRejected" @'
module RT145b

let takeOpt (o: Option<int>) : int = 0
let bad (o: Option<int * int>) : int = takeOpt o
'@ "CCS0001"

    # RT145c (Audit R15 P0-2b): `NK_LET_TUP` annotation `(int * string)` against `(1, 2)` rejected -> `CCS0001`!
    RT-NegDiag "RT145c_LetTupAnnotationMismatchRejected" @'
module RT145c

let bad () : int =
    let (a, b) : int * string = (1, 2)
    String.length b
'@ "CCS0001"

    # RT146 (Audit R15 P0-3): Sealed module signature narrowing enforced on generic carried-law witness -> `CCS8502`!
    RT-NegDiag "RT146_SealedModuleGenericLawWitnessNarrowingEnforced" @'
module RT146

signature S =
    val helper<'A when 'A : (int)> : 'A -> 'A -> 'A
    prove Same<'T> : ('T -> 'T -> 'T) -> 'T -> unit
end

module M : S =
    let helper<'A when 'A : (int | string)> (a: 'A) (b: 'A) : 'A = a
    prove Same<'T> (op: 'T -> 'T -> 'T) (x: 'T) =
        ensure (op x x = x)
        ()

let bad<'T when 'T : (int | string) with M.Same(M.helper)> (x: 'T) : int = 0
'@ "CCS8502"

    # RT147 (Audit R15 P1-1): Valid sealed signature with abstract type implemented by abbrev compiles & runs cleanly!
    RT-PosNative "RT147_SealedAbstractTypeAbbrevValidSignatureOk" @'
module RT147

signature S =
    type Secret
    val mk : int -> Secret
    val unwrap : Secret -> int
end

module M : S =
    type Secret = int
    let mk (x: int) : Secret = x
    let unwrap (s: Secret) : int = s

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M.unwrap (M.mk 42)))
    0
'@ "42"

    # RT148a (Audit R15 P1-2a): Chained wrapper abbrev `M1.Outer<'T> = Inner<'T>` resolves `M1.Inner` despite shadowing `M2.Inner`!
    RT-PosNative "RT148a_ChainedWrapperAbbrevLexicalScopeOk" @'
module RT148a

module M1 =
    type Inner<'T when 'T : (int)> = 'T
    type Outer<'T> = Inner<'T>

module M2 =
    type Inner<'T when 'T : (string)> = 'T

let useOuter<'T> (x: Outer<'T>) : int =
    match 'T with
    | int -> x + 40

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (useOuter 2))
    0
'@ "42"

    # RT148b (Audit R15 P1-2b): Local alias in constraint member `M1.OnlyInt<'T when 'T : (LocalInt)>` resolves `M1.LocalInt` despite shadowing `M2.LocalInt`!
    RT-PosNative "RT148b_MemberLocalAliasLexicalScopeOk" @'
module RT148b

module M1 =
    type LocalInt = int
    type OnlyInt<'T when 'T : (LocalInt)> = 'T

module M2 =
    type LocalInt = string

let ok (x: OnlyInt<int>) : int = x + 40

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (ok 2))
    0
'@ "42"

    # RT149a (Audit R15 P1-3a): Outer-typar inference in `tcVerifyCallSiteClosedSetFor` uses callee module scope!
    RT-PosNative "RT149a_CallSiteOuterTyparInferCalleeScopeOk" @'
module RT149a

module M1 =
    type Wrap<'A> = Option<'A>
    let unwrap<'U, 'V when 'V : (Wrap<'U> | int)> (x: 'V) : int =
        match 'V with
        | Wrap<'U> ->
            match x with
            | Some _ -> 42
            | None -> 0
        | int -> x

module M2 =
    type Wrap<'A> = 'A array

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M1.unwrap (Some "hi")))
    0
'@ "42"

    # RT149b (Audit R15 P1-3b): Call-site param/return unification uses callee module scope!
    RT-PosNative "RT149b_CallSiteUnifyCalleeScopeOk" @'
module RT149b

module M1 =
    type Wrap<'A> = Option<'A>
    let f<'T when 'T : (int | string)> (x: Wrap<'T>) : int =
        match 'T with
        | int ->
            match x with
            | Some v -> v
            | None -> 0
        | string -> 1

module M2 =
    type Wrap<'A> = 'A array

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M1.f (Some 42)))
    0
'@ "42"

    # RT149c (Audit R15 P1-3c): Sealed module impl using private param abbrev `PrivT<'T> = 'T` head-filters external lambda cleanly!
    RT-PosNative "RT149c_SealedImplPrivateParamAbbrevHeadFilterOk" @'
module RT149c

signature S =
    val apply<'T when 'T : (int | (int -> int))> : 'T -> int
end

module M : S =
    type PrivT<'T> = 'T
    let apply<'T when 'T : (int | (int -> int))> (x: PrivT<'T>) : int =
        match 'T with
        | int -> x
        | (int -> int) -> x 41

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M.apply (fun v -> v + 1)))
    0
'@ "42"

    # RT150a (Audit R15 P1-4a): Carried-law schema with function-type abbrev `BinOp<'T> = 'T -> 'T -> 'T` works cleanly!
    RT-PosNative "RT150a_LawSchemaFuncTypeAbbrevOk" @'
module RT150a

type BinOp<'T> = 'T -> 'T -> 'T
prove Assoc<'T> (op: BinOp<'T>) (a: 'T) (b: 'T) (c: 'T) =
    ensure (op (op a b) c = op a (op b c))
    ()

let sum3<'T when 'T : (int) with Assoc(+)> (a: 'T) (b: 'T) (c: 'T) : int =
    match 'T with
    | int -> a + b + c

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (sum3 10 12 20))
    0
'@ "42"

    # RT150b (Audit R15 P1-4b/c): Sealed module law & generic witness using private `LocalInt` resolve in owner scopes!
    RT-PosNative "RT150b_SealedLawAndGenericWitnessOwnerScopeOk" @'
module RT150b

signature S =
    prove Good<'T> : ('T -> int) -> 'T -> unit
    val combine<'A> : 'A -> int -> 'A
end

module M : S =
    type LocalInt = int
    prove Good<'T> (op: 'T -> LocalInt) (a: 'T) =
        ensure (op a = op a)
        ()
    let combine<'A> (a: 'A) (b: LocalInt) : 'A = a

prove RightId<'T> (op: 'T -> int -> 'T) (a: 'T) =
    ensure (op a 0 = a)
    ()

let idInt (x: int) : int = x

let useBoth<'T when 'T : (int) with M.Good(idInt), RightId(M.combine)> (x: 'T) : int =
    match 'T with
    | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (useBoth 42))
    0
'@ "42"

    # RT151 (Audit R15 P1-5): CE builder overload scoring respects builder module scope for shadowed local abbrev `Item`!
    RT-PosNative "RT151_CeBuilderLocalAbbrevScopeOk" @'
module RT151

type Acc = { mutable Sum: int }

module B1 : ceBuilder, ceFlatYield, ceImplicitYield =
    type Item<'T when 'T : (int)> = 'T
    let Init () : Acc = { Sum = 0 }
    let YieldInto<'T> (acc: Acc) (v: Item<'T>) : unit =
        match 'T with
        | int -> acc.Sum <- acc.Sum + v
    let Run (acc: Acc) : int = acc.Sum

module B2 : ceBuilder, ceFlatYield, ceImplicitYield =
    type Item<'T when 'T : (string)> = 'T
    let Init () : Acc = { Sum = 0 }
    let YieldInto<'T> (acc: Acc) (v: Item<'T>) : unit =
        match 'T with
        | string -> acc.Sum <- acc.Sum + String.length v
    let Run (acc: Acc) : int = acc.Sum

[<EntryPoint>]
let main (_: string array) : int =
    let r = B1 { 42 }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT152a (Audit R16 P0-1a): Parameterized abbrev `Id<Local>` preserves caller's `M2.Local = int` without capture by `M1.Local = string`!
    RT-PosNative "RT152a_AbbrevArgNoScopeCaptureTypeMatchOk" @'
module RT152a

signature S1 =
    type Id<'T> = 'T
end
module M1 : S1 =
    type Local = string
    type Id<'T> = 'T

module M2 =
    type Local = int
    let classify<'T when 'T : (int | string)> (x: 'T) : int =
        match 'T with
        | Id<Local> -> 100
        | _ -> 200

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M2.classify<int> 1 + M2.classify<string> "hi" * 10))
    0
'@ "2100"

    # RT152b (Audit R16 P0-1b): CE overload `OptWrap<Local>` preserves builder `B.Local = int` without capture by `M1.Local = string`!
    RT-PosNative "RT152b_AbbrevArgNoScopeCaptureCeOverloadOk" @'
module RT152b

type Acc = { mutable Sum: int }

signature S1 =
    type OptWrap<'T> = Option<'T>
end
module M1 : S1 =
    type Local = string
    type OptWrap<'T> = Option<'T>

module B : ceBuilder, ceFlatYield, ceImplicitYield =
    type Local = int
    let Init () : Acc = { Sum = 0 }
    let YieldInto (acc: Acc) (x: OptWrap<Local>) : unit =
        acc.Sum <- acc.Sum + 10
    let YieldInto<'T when 'T : (Option<int> | Option<string>)> (acc: Acc) (x: 'T) : unit =
        acc.Sum <- acc.Sum + 99
    let Run (acc: Acc) : int = acc.Sum

[<EntryPoint>]
let main (_: string array) : int =
    let a = B { Some 5 }
    let b = B { Some "hi" }
    Console.writeln (Format.int (a * 1000 + b))
    0
'@ "10099"

    # RT152c (Audit R16 P0-1c): Nominal record `M2.Local` passed to `Pass<Local>` is NOT captured by `M1.Local = string` -> `CCS8502`!
    RT-NegDiag "RT152c_NominalRecordArgNoCaptureByPrivateAbbrevRejected" @'
module RT152c

signature S1 =
    type Wrap<'T when 'T : (int | string)> = 'T
    type Pass<'T> = Wrap<'T>
end
module M1 : S1 =
    type Local = string
    type Wrap<'T when 'T : (int | string)> = 'T
    type Pass<'T> = Wrap<'T>

module M2 =
    type Local = { Tag: int }
    let bad (x: Pass<Local>) : Local = x
'@ "CCS8502"

    # RT153a (Audit R16 P0-2a): Carried `with IntOnly` enforces `IntOnly`'s own closed-set constraint `'T : (int)` -> `CCS8502`!
    RT-NegDiag "RT153a_CarriedLawOwnClosedSetEnforced" @'
module RT153a

prove IntOnly<'T when 'T : (int)> (x: 'T) =
    ensure (true)
    ()

let bad<'T when 'T : (int | string) with IntOnly> (x: 'T) : 'T = x
'@ "CCS8502"

    # RT153b (Audit R16 P0-2a op): Carried `with IntOpLaw(polyId)` enforces `IntOpLaw`'s own closed-set constraint -> `CCS8502`!
    RT-NegDiag "RT153b_CarriedOpLawOwnClosedSetEnforced" @'
module RT153b

prove IntOpLaw<'T when 'T : (int)> (op: 'T -> 'T -> 'T) (x: 'T) =
    ensure (op x x = x)
    ()

let polyId<'A> (a: 'A) (b: 'A) : 'A = a

let bad<'T when 'T : (int | string) with IntOpLaw(polyId)> (x: 'T) : 'T = x
'@ "CCS8502"

    # RT153c (Audit R16 P0-2b): Sealed signature narrowing on `prove MyLaw<'T when 'T : (int)>` enforced externally -> `CCS8502`!
    RT-NegDiag "RT153c_SealedSigProveLawNarrowingEnforced" @'
module RT153c

signature S =
    prove MyLaw<'T when 'T : (int)> : 'T -> unit
end
module M : S =
    prove MyLaw<'T when 'T : (int | string)> (x: 'T) =
        match 'T with
        | int -> ensure (x = x); ()
        | string -> ensure (true); ()

let bad<'T when 'T : (int | string) with M.MyLaw> (x: 'T) : 'T = x
'@ "CCS8502"

    # RT154a (Audit R16 P0-3): Tuple pattern arity mismatch `(a, b, c)` on `(int * int)` rejected -> `CCS0001`!
    RT-NegDiag "RT154a_TuplePatternArityMismatchRejected" @'
module RT154a

let f<'T when 'T : ((int * int) | string)> (x: 'T) : int =
    match 'T with
    | (int * int) ->
        match x with
        | (a, b, c) -> a + b + c
    | string -> 0
'@ "CCS0001"

    # RT154b (Audit R16 P0-3): `let (a, b, c) = x` arity mismatch on `(int * int)` rejected -> `CCS0001`!
    RT-NegDiag "RT154b_LetTupArityMismatchRejected" @'
module RT154b

let f<'T when 'T : ((int * int) | string)> (x: 'T) : int =
    match 'T with
    | (int * int) ->
        let (a, b, c) = x
        a + b + c
    | string -> 0
'@ "CCS0001"

    # RT155a (Audit R16 P0-4a): External arithmetic on sealed abstract-abbrev return `M.mk 42 + 1` rejected -> `CCS0001`!
    RT-NegDiag "RT155a_SealedAbsAbbrevReturnOpacityEnforced" @'
module RT155a

signature S =
    type Secret
    val mk : int -> Secret
    val unwrap : Secret -> int
end
module M : S =
    type Secret = int
    let mk (x: int) : Secret = x
    let unwrap (s: Secret) : int = s

let leaked () : int = M.mk 42 + 1
'@ "CCS0001"

    # RT155b (Audit R16 P0-4a): Forging sealed abstract-abbrev argument `M.unwrap 99` rejected -> `CCS8461`!
    RT-NegDiag "RT155b_SealedAbsAbbrevForgeArgRejected" @'
module RT155b

signature S =
    type Secret
    val mk : int -> Secret
    val unwrap : Secret -> int
end
module M : S =
    type Secret = int
    let mk (x: int) : Secret = x
    let unwrap (s: Secret) : int = s

let forged () : int = M.unwrap 99
'@ "CCS8461"

    # RT155c (Audit R16 P0-4b): Sealed abstract-abbrev conforms in closed-set `val f<'T when 'T : (Secret | string)>` & runs natively!
    RT-PosNative "RT155c_SealedAbsAbbrevClosedSetConformanceAndExecOk" @'
module RT155c

signature S =
    type Secret
    val mk : int -> Secret
    val unwrap : Secret -> int
    val f<'T when 'T : (Secret | string)> : 'T -> int
end
module M : S =
    type Secret = int
    let mk (x: int) : Secret = x
    let unwrap (s: Secret) : int = s
    let f<'T when 'T : (Secret | string)> (x: 'T) : int =
        match 'T with
        | Secret -> x + 1
        | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    let s = M.mk 10
    Console.writeln (Format.int (M.f s + M.unwrap (M.mk 29) + M.f "hi"))
    0
'@ "42"

    # RT155d (Audit R16 P0-4b neg): Passing raw `int` to sealed `M.f<'T when 'T : (Secret | string)>` rejected -> `CCS8502`!
    RT-NegDiag "RT155d_SealedAbsAbbrevClosedSetRejectsRawInt" @'
module RT155d

signature S =
    type Secret
    val mk : int -> Secret
    val f<'T when 'T : (Secret | string)> : 'T -> int
end
module M : S =
    type Secret = int
    let mk (x: int) : Secret = x
    let f<'T when 'T : (Secret | string)> (x: 'T) : int =
        match 'T with
        | Secret -> x + 1
        | string -> String.length x

let bad () : int = M.f 10
'@ "CCS8502"

    # RT156 (Audit R16 P1-1): Sealed signature typar rename works with head-directed lambda filtering!
    RT-PosNative "RT156_SealedSigRenamedTyparHeadFilterOk" @'
module RT156

type Ctx = { Count: int }

signature S =
    val run<'U, 'W when 'W : (int | ('U -> int))> : 'U -> 'W -> int
end
module M : S =
    let run<'A, 'B when 'B : (int | ('A -> int) | string)> (c: 'A) (w: 'B) : int =
        match 'B with
        | int -> w
        | ('A -> int) -> w c
        | string -> String.length w

[<EntryPoint>]
let main (_: string array) : int =
    let c = { Count = 42 }
    Console.writeln (Format.int (M.run c (fun x -> x.Count)))
    0
'@ "42"

    # RT157 (Audit R16 P1-2): Chained wrapper abbrev `Wrap<'T -> 'T -> 'T>` recognized as law schema fn param!
    RT-PosNative "RT157_ChainedWrapperLawSchemaFnParamOk" @'
module RT157

type Id<'X> = 'X
type Wrap<'Y> = Id<'Y>

prove Assoc<'T> (op: Wrap<'T -> 'T -> 'T>) (a: 'T) (b: 'T) (c: 'T) =
    ensure (op (op a b) c = op a (op b c))
    ()

let f<'T when 'T : (int) with Assoc(+)> (x: 'T) : int =
    match 'T with
    | int -> x + 2

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 40))
    0
'@ "42"

    # RT158 (Audit R16 P1-3): CE `ceUnwindAbbrevHead` preserves abbrev scope into `ceResolvedHasFreeTypar` (Concrete 4 > Parametric 3)!
    RT-PosNative "RT158_CeUnwindAbbrevScopePreservedForFreeTyparOk" @'
module RT158

type Acc = { mutable Sum: int }

signature S1 =
    type OptConst<'A> = Option<int>
end
module M1 : S1 =
    type ConstInt<'A> = int
    type OptConst<'A> = Option<ConstInt<'A>>

module B : ceBuilder, ceFlatYield, ceImplicitYield =
    let Init () : Acc = { Sum = 0 }
    let YieldInto<'A> (acc: Acc) (x: OptConst<'A>) : unit =
        acc.Sum <- acc.Sum + 10
    let YieldInto<'A> (acc: Acc) (x: Option<'A>) : unit =
        acc.Sum <- acc.Sum + 99
    let Run (acc: Acc) : int = acc.Sum

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (B { Some 5 }))
    0
'@ "10"

    # RT159a (Audit R16 P1-4a): Runtime param shadowing `literal Flag` inside `when Flag` rejected -> `CCS8503`!
    RT-NegDiag "RT159a_RuntimeParamShadowingLiteralInGuardRejected" @'
module RT159a

let literal Flag = true

let f<'T when 'T : (int)> (Flag: bool) (x: 'T) : int =
    match 'T with
    | int when Flag -> x + 1
'@ "CCS8503"

    # RT159b (Audit R16 P1-4b): Module-shadowed `literal Flag = false` in `module M` evaluated accurately in `when not Flag`!
    RT-PosNative "RT159b_ModuleShadowedLiteralInGuardOk" @'
module RT159b

let literal Flag = true

module M =
    let literal Flag = false
    let f<'T when 'T : (int)> (x: 'T) : int =
        match 'T with
        | int when not Flag -> x + 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M.f 41))
    0
'@ "42"

    # RT160a (Audit R17 P0-1a): Sealed abstract-abbrev `float` & `string` pack/unpack cleanly into tuples/options in native MLIR!
    RT-PosNative "RT160a_SealedAbsAbbrevFloatStrPackUnpackOk" @'
module RT160a

signature S =
    type SecretF
    type SecretS
    val mkF : float -> SecretF
    val getF : SecretF -> float
    val mkS : string -> SecretS
    val lenS : SecretS -> int
end

module M : S =
    type SecretF = float
    type SecretS = string
    let mkF (x: float) : SecretF = x
    let getF (x: SecretF) : float = x
    let mkS (s: string) : SecretS = s
    let lenS (s: SecretS) : int = String.length s

[<EntryPoint>]
let main (_: string array) : int =
    let tf = (M.mkF 3.5, 1)
    let ts = (M.mkS "hello", 2)
    let (sf, n1) = tf
    let (ss, n2) = ts
    let v = if M.getF sf > 3.0 then 30 else 0
    Console.writeln (Format.int (v + M.lenS ss + n1 + n2 + 4))
    0
'@ "42"

    # RT160b (Audit R17 P0-1b): Chained sealed abstract-abbrevs (`M1.A = float`, `M2.B = M1.A`) unwrap to fixpoint in native MLIR!
    RT-PosNative "RT160b_ChainedSealedAbsAbbrevFloatOk" @'
module RT160b

signature S1 =
    type A
    val mkA : float -> A
    val getA : A -> float
end

module M1 : S1 =
    type A = float
    let mkA (x: float) : A = x
    let getA (x: A) : float = x

signature S2 =
    type B
    val mkB : float -> B
    val getB : B -> float
end

module M2 : S2 =
    type B = M1.A
    let mkB (x: float) : B = M1.mkA x
    let getB (x: B) : float = M1.getA x

[<EntryPoint>]
let main (_: string array) : int =
    let b = M2.mkB 2.5
    let out = if M2.getB b > 2.0 then 42 else 0
    Console.writeln (Format.int out)
    0
'@ "42"

    # RT161a (Audit R17 P0-2a): First-class sealed module fn `let f = M.mk` preserves opaque `Handle` return -> `CCS0001`!
    RT-NegDiag "RT161a_FirstClassSealedFnReturnOpacityEnforced" @'
module RT161a

signature S =
    type Handle
    val mk : int -> Handle
end

module M : S =
    type Handle = int
    let mk (x: int) : Handle = x

let bad () : int =
    let f = M.mk
    f 41 + 1
'@ "CCS0001"

    # RT161b (Audit R17 P0-2b): First-class sealed module fn `let g = M.unmk` rejects forged raw `int` -> `CCS8461`!
    RT-NegDiag "RT161b_FirstClassSealedFnArgOpacityEnforced" @'
module RT161b

signature S =
    type Handle
    val unmk : Handle -> int
end

module M : S =
    type Handle = int
    let unmk (h: Handle) : int = h

let bad () : int =
    let g = M.unmk
    g 42
'@ "CCS8461"

    # RT161c (Audit R17 P0-2c): Sealed module 0-arg `val zero : Handle` preserves opacity -> `CCS0001`!
    RT-NegDiag "RT161c_ZeroArgSealedValOpacityEnforced" @'
module RT161c

signature S =
    type Handle
    val zero : Handle
end

module M : S =
    type Handle = int
    let zero : Handle = 0

let bad () : int = M.zero + 1
'@ "CCS0001"

    # RT162 (Audit R17 P0-3): Value-match pattern binder shadowing `literal flag` in `when flag` rejected -> `CCS8503`!
    RT-NegDiag "RT162_MatchPatBinderShadowingLiteralRejected" @'
module RT162

let literal flag = true

let f<'T when 'T : (int | string)> (p: bool * int) (x: 'T) : int =
    match p with
    | (flag, _) ->
        match 'T with
        | int when flag -> 1
        | string -> 2
'@ "CCS8503"

    # RT163 (Audit R17 P0-4): Module-scoped `literal K` returns exact per-module value on BOTH native MLIR and JSIR!
    RT-PosNative "RT163_ModuleScopedLiteralMlirAndJsirExactOk" @'
module RT163

module M1 =
    let literal K = 10
    let getK () : int = K

module M2 =
    let literal K = 32
    let getK () : int = K

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M1.getK () + M2.getK ()))
    0
'@ "42"

    # RT164a (Audit R17 P0-5a): Generic record closed-set constraint uses defining module's `MyT` (rejects caller's `int`) -> `CCS8502`!
    RT-NegDiag "RT164a_GenericRecClosedSetOwnerScopeEnforced" @'
module RT164a

module M1 =
    type MyT = string
    type Box<'T when 'T : (MyT | bool)> = { V: 'T }

type MyT = int

let bad () : int =
    let b : M1.Box<int> = { V = 1 }
    b.V
'@ "CCS8502"

    # RT164b (Audit R17 P0-5a pos): Generic record closed-set constraint accepts defining module's `MyT = string` cleanly!
    RT-PosNative "RT164b_GenericRecClosedSetOwnerScopeValidOk" @'
module RT164b

module M1 =
    type MyT = string
    type Box<'T when 'T : (MyT | bool)> = { V: 'T }

type MyT = int

[<EntryPoint>]
let main (_: string array) : int =
    let b : M1.Box<string> = { V = "hello" }
    Console.writeln (Format.int (String.length b.V + 37))
    0
'@ "42"

    # RT164c (Audit R17 P0-5b): Sealed signature generic record narrowing rejects `M.Box<string>` externally -> `CCS8502`!
    RT-NegDiag "RT164c_SealedSigGenericRecNarrowingEnforced" @'
module RT164c

signature S =
    type Box<'T when 'T : (int)>
end

module M : S =
    type Box<'T when 'T : (int | string)> = { V: 'T }

let bad () : int =
    let b : M.Box<string> = { V = "nope" }
    0
'@ "CCS8502"

    # RT164d (Audit R17 P0-5b opacity): External literal construction of abstract generic record `M.Box<int>` rejected -> `CCS8461`!
    RT-NegDiag "RT164d_SealedSigGenericRecOpacityEnforced" @'
module RT164d

signature S =
    type Box<'T when 'T : (int)>
end

module M : S =
    type Box<'T when 'T : (int | string)> = { V: 'T }

let bad () : int =
    let b : M.Box<int> = { V = 42 }
    0
'@ "CCS8461"

    # RT165a (Audit R17 P1-1a): Sealed-module private `literal SECRET` cannot leak into external `when SECRET` guard -> `CCS8503`!
    RT-NegDiag "RT165a_SealedModPrivateLiteralNoLeakInGuard" @'
module RT165a

signature S =
    val id : int -> int
end

module M : S =
    let literal SECRET = true
    let id (x: int) : int = x

let f<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when SECRET -> 10
    | string -> 20
'@ "CCS8503"

    # RT165b (Audit R17 P1-1b): Local parameter `Platform` shadowing `Platform.is64Bit` in `when` guard rejected -> `CCS8503`!
    RT-NegDiag "RT165b_LocalPlatformShadowingInGuardRejected" @'
module RT165b

type FakePlat = { is64Bit: bool }

let g<'T when 'T : (int | string)> (Platform: FakePlat) (x: 'T) : int =
    match 'T with
    | int when Platform.is64Bit -> 10
    | int -> 20
    | string -> 30
'@ "CCS8503"

    # RT166 (Audit R17 P1-2): Valid sealed signature mixing abstract `Handle` and underlying `int` in `(Handle | int)` passes cleanly!
    RT-PosNative "RT166_SealedSigAbstractAndUnderlyingDistinctOk" @'
module RT166

signature S =
    type Handle
    val mk : int -> Handle
    val f<'T when 'T : (Handle | int)> : 'T -> int
end

module M : S =
    type Handle = int
    let mk (x: int) : Handle = x
    let f<'T when 'T : (int)> (x: 'T) : int =
        match 'T with
        | int -> x + 1

[<EntryPoint>]
let main (_: string array) : int =
    let h = M.mk 20
    Console.writeln (Format.int (M.f h + M.f 20))
    0
'@ "42"

    # RT167 (Audit R17 P1-3): Generic sealed-module HOF `M.withHandle<int> (fun h -> M.unmk h)` types callback param `h` as `M.Handle`!
    RT-PosNative "RT167_GenericSealedHofAbstractCallbackOk" @'
module RT167

signature S =
    type Handle
    val unmk : Handle -> int
    val withHandle<'U> : (Handle -> 'U) -> 'U
end

module M : S =
    type Handle = int
    let unmk (h: Handle) : int = h
    let withHandle<'U> (f: Handle -> 'U) : 'U = f 42

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M.withHandle<int> (fun h -> M.unmk h)))
    0
'@ "42"

    # RT168 (Audit R17 P1-4): Unopened module abbrev `M1.Tag = int` does NOT hijack top-level nominal record `Tag`!
    RT-PosNative "RT168_UnopenedModAbbrevNoHijackTopNominalOk" @'
module RT168

module M1 =
    type Tag = int

type Tag = { V: string }

let f<'T when 'T : (Tag | int)> (x: 'T) : int =
    match 'T with
    | Tag -> String.length x.V
    | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    let t : Tag = { V = "hello" }
    Console.writeln (Format.int (f t + f 37))
    0
'@ "42"

    # RT169 (Audit R17 P1-5): Escaping first-class sealed-module `val` with signature-only closed-set constraint rejected -> `CCS8506`!
    RT-NegDiag "RT169_EscapingSigOnlyClosedSetValRejected" @'
module RT169

signature S =
    val id<'T when 'T : (int | string)> : 'T -> 'T
end

module M : S =
    let id<'T> (x: 'T) : 'T = x

let bad () : int =
    let g = M.id
    0
'@ "CCS8506"

    # RT170 (Audit R18 P0-1): `noteBoxNeed` unwraps sealed abstract-abbrev `string` in `Option<Secret>` -> native compile & run!
    RT-PosNative "RT170_NoteBoxNeedAbstractAbbrevStringOptionOk" @'
module RT170

signature S =
    type Secret
    val mk : unit -> Secret
    val len : Secret -> int
end

module M : S =
    type Secret = string
    let mk () : Secret = "hello"
    let len (s: Secret) : int = String.length s

[<EntryPoint>]
let main (_: string array) : int =
    let v =
        match Some (M.mk ()) with
        | Some s -> M.len s
        | None -> 0
    Console.writeln (Format.int (v + 37))
    0
'@ "42"

    # RT171 (Audit R18 P0-2): `int array` cannot alias `M.Secret array` -> `CCS8461`!
    RT-NegDiag "RT171_IntArrayToAbstractSecretArrayRejected" @'
module RT171

signature S =
    type Secret
    val firstStr : Secret array -> string
end

module M : S =
    type Secret = string
    let firstStr (xs: Secret array) : string = xs.[0]

let bad () : string =
    let ints = [| 42; 99 |]
    M.firstStr ints
'@ "CCS8461"

    # RT172a (Audit R18 P0-3a): DU constructor `Hold 42` for `Hold of M.Secret` rejected -> `CCS8461`!
    RT-NegDiag "RT172a_DuCtorForgeAbstractSecretRejected" @'
module RT172a

signature S =
    type Secret
    val getLen : Secret -> int
end

module M : S =
    type Secret = string
    let getLen (s: Secret) : int = String.length s

type Holder =
    | Hold of M.Secret

let bad () : int =
    let h = Hold 42
    match h with
    | Hold s -> M.getLen s
'@ "CCS8461"

    # RT172b (Audit R18 P0-3b): `Result` constructor `Ok 42` for `Result<M.Secret, int>` rejected -> `CCS8461`!
    RT-NegDiag "RT172b_ResultCtorForgeAbstractSecretRejected" @'
module RT172b

signature S =
    type Secret
    val getLen : Secret -> int
end

module M : S =
    type Secret = string
    let getLen (s: Secret) : int = String.length s

let bad () : int =
    let r : Result<M.Secret, int> = Ok 42
    match r with
    | Ok s -> M.getLen s
    | Error e -> e
'@ "CCS8461"

    # RT173a (Audit R18 P0-4a): External construction of abstract DU `Hidden 99` rejected -> `CCS8461`!
    RT-NegDiag "RT173a_AbstractDuExternalConstructRejected" @'
module RT173a

signature S =
    type Secret
    val mk : unit -> Secret
end

module M : S =
    type Secret =
        | Hidden of int
        | Empty
    let mk () : Secret = Hidden 42

let bad () : int =
    let _ = Hidden 99
    0
'@ "CCS8461"

    # RT173b (Audit R18 P0-4b): External pattern match on abstract DU `M.Secret` rejected -> `CCS8461`!
    RT-NegDiag "RT173b_AbstractDuExternalMatchRejected" @'
module RT173b

signature S =
    type Secret
    val mk : unit -> Secret
end

module M : S =
    type Secret =
        | Hidden of int
        | Empty
    let mk () : Secret = Hidden 42

let bad (x: M.Secret) : int =
    match x with
    | Hidden n -> n
    | Empty -> 0
'@ "CCS8461"

    # RT174a (Audit R18 P0-5a): Distinct qualified sealed abstract types `M1.Handle` vs `M2.Handle` are incompatible -> `CCS8461`!
    RT-NegDiag "RT174a_QualifiedAbstractTypesDistinctRejected" @'
module RT174a

signature S1 =
    type Handle
    val mk : int -> Handle
end
module M1 : S1 =
    type Handle = int
    let mk (x: int) : Handle = x

signature S2 =
    type Handle
    val len : Handle -> int
end
module M2 : S2 =
    type Handle = string
    let len (h: Handle) : int = String.length h

let bad () : int = M2.len (M1.mk 12345)
'@ "CCS8461"

    # RT174b (Audit R18 P0-5a pos): `match 'T with | M1.Handle -> ... | M2.Handle -> ...` treats qualified types as distinct!
    RT-PosNative "RT174b_QualifiedAbstractTypesTypeMatchDistinctOk" @'
module RT174b

signature S1 =
    type Handle
    val mk : int -> Handle
end
module M1 : S1 =
    type Handle = int
    let mk (x: int) : Handle = x

signature S2 =
    type Handle
    val mk : string -> Handle
end
module M2 : S2 =
    type Handle = string
    let mk (s: string) : Handle = s

let tag<'T when 'T : (M1.Handle | M2.Handle)> (x: 'T) : int =
    match 'T with
    | M1.Handle -> 10
    | M2.Handle -> 32

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (tag (M1.mk 1) + tag (M2.mk "hi")))
    0
'@ "42"

    # RT174c (Audit R18 P0-5b): Unopened `module Other = type Token = int` does NOT hijack `signature S = type Token` -> `CCS8461`!
    RT-NegDiag "RT174c_UnopenedAbbrevNoHijackSigAbstractType" @'
module RT174c

module Other =
    type Token = int

signature S =
    type Token
    val useTok : Token -> int
end
module M : S =
    type Token = string
    let useTok (t: Token) : int = String.length t

let bad () : int = M.useTok 42
'@ "CCS8461"

    # RT174d (Audit R18 P0-5c): Top-level nominal `type Secret = { PublicField: int }` is NOT hijacked by sealed `M.Secret`!
    RT-PosNative "RT174d_TopNominalRecordNotHijackedBySealedAbsOk" @'
module RT174d

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (x: int) : Secret = x

type Secret = { PublicField: int }

[<EntryPoint>]
let main (_: string array) : int =
    let top : Secret = { PublicField = 42 }
    Console.writeln (Format.int top.PublicField)
    0
'@ "42"

    # RT175 (Audit R18 P1-1): Ill-typed `when true || (1 + true)` guard rejected (no Kleene short-circuit bypass) -> `CCS8503`!
    RT-NegDiag "RT175_IllTypedWhenGuardShortCircuitRejected" @'
module RT175

let f<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when true || (1 + true) -> 1
    | string -> 2
'@ "CCS8503"

    # RT176 (Audit R18 P1-2): `tcUnwrapModAbsAbbrevTy` unwraps `Box<Secret>` -> `Box<int>` inside sealed `M.f`!
    RT-PosNative "RT176_GenericRecWithSealedAbsAbbrevArgTypeMatchOk" @'
module RT176

type Box<'A> = { V: 'A }

signature S =
    type Secret
    val mkBox : unit -> Box<Secret>
    val f<'T when 'T : (Box<Secret> | string)> : 'T -> int
end

module M : S =
    type Secret = int
    let mkBox () : Box<Secret> = { V = 40 }
    let f<'T when 'T : (Box<Secret> | string)> (x: 'T) : int =
        match 'T with
        | Box<Secret> -> x.V
        | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (M.f (M.mkBox ()) + M.f "hi"))
    0
'@ "42"

    # RT177a (Audit R18 P1-3a): Module-scoped `literal K` pattern matching uses exact per-module value!
    RT-PosNative "RT177a_ModuleScopedLiteralPatternExactOk" @'
module RT177a

module A =
    let literal K = 10
    let checkA (x: int) : int =
        match x with
        | K -> 40
        | _ -> 0

module B =
    let literal K = 20
    let checkB (x: int) : int =
        match x with
        | K -> 2
        | _ -> 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (A.checkA 10 + B.checkB 20))
    0
'@ "42"

    # RT177b (Audit R18 P1-3c): Signature `val FOO : int` NOT satisfied by unrelated `module Other = let literal FOO = 1` -> `CCS8460`!
    RT-NegDiag "RT177b_SigValNotSatisfiedByOtherModLiteral" @'
module RT177b

module Other =
    let literal FOO = 1

signature S =
    val FOO : int
end

module M : S =
    let bar () : int = 0
'@ "CCS8460"

    # RT178a (Audit R18 P1-4a): OutsideIn(X) untouchability catches transitive `let z = y` inside `match 'T with` -> `CCS8505`!
    RT-NegDiag "RT178a_UntouchableTransitiveLetAliasRejected" @'
module RT178a

let f<'T when 'T : (int | string)> (x: 'T) : int =
    let g = fun y ->
        let z = y
        match 'T with
        | int -> z + 1
        | string -> 0
    g 5
'@ "CCS8505"

    # RT178b (Audit R18 P1-4b): Pattern-bound shadowing `| Some y -> y + 10` does NOT trigger false `CCS8505`!
    RT-PosNative "RT178b_UntouchablePatternShadowNoFalsePositiveOk" @'
module RT178b

let f<'T when 'T : (int | string)> (x: 'T) (opt: Option<int>) : int =
    let g = fun y ->
        let baseV = y + 1
        let d =
            match 'T with
            | int ->
                match opt with
                | Some y -> y + 10
                | None -> 0
            | string -> 1
        baseV + d
    g 5

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 0 (Some 26)))
    0
'@ "42"

    # RT179 (Audit R18 P1-5): Top-level `let Platform = ...` shadowing `Platform.is64Bit` in `when` guard rejected -> `CCS8503`!
    RT-NegDiag "RT179_TopLevelLetPlatformShadowingRejected" @'
module RT179

type FakePlat = { is64Bit: bool }
let Platform : FakePlat = { is64Bit = false }

let f<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when Platform.is64Bit -> 1
    | int -> 2
    | string -> 3
'@ "CCS8503"

    # RT180 (Audit R18 P2-1): Nested `NK_TYPE_MATCH` tracks enclosing `let FLAG = b` binder -> emits `CCS8503` without spurious `CCS8508`!
    RT-NegDiag "RT180_NestedTypeMatchLetShadowGuardRejected" @'
module RT180

let literal FLAG = true

let f<'T, 'U when 'T : (int | string) and 'U : (int | bool)> (x: 'T) (y: 'U) (b: bool) : int =
    match 'T with
    | int ->
        let FLAG = b
        match 'U with
        | int when FLAG -> 1
        | int -> 2
        | bool -> 3
    | string -> 0
'@ "CCS8503"

    # RT181a (Audit R19 P0-1a): Unqualified `T` vs `A.T` inside CE `match 'X with` elaborates BOTH arms accurately (exits 542)!
    RT-PosNative "RT181a_UnqualVsQualRecordInCeTypeMatchOk" @'
module RT181a

module A =
    type T = { a: int }

type T = { b: string }

module MyCe : ceBuilder, ceImplicitYield =
    let Zero () : int = 0
    let Combine (a: int) (b: int) : int = a + b
    let Yield (x: int) : int = x

let run<'X when 'X : (T | A.T)> (x: 'X) : int =
    MyCe {
        match 'X with
        | T -> yield String.length x.b
        | A.T -> yield x.a
    }

[<EntryPoint>]
let main (_: string array) : int =
    let r1 : T = { b = "hello" }
    let r2 : A.T = { a = 42 }
    Console.writeln (Format.int (run r1 * 100 + run r2))
    0
'@ "542"

    # RT181b (Audit R19 P0-1b): Disjoint CE overloads `Yield<'X when 'X : (T)>` vs `Yield<'X when 'X : (A.T)>` disambiguate cleanly!
    RT-PosNative "RT181b_UnqualVsQualRecordCeOverloadsOk" @'
module RT181b

module A =
    type T = { a: int }

type T = { b: string }

module MyCe : ceBuilder, ceImplicitYield =
    let Zero () : int = 0
    let Combine (a: int) (b: int) : int = a + b
    [<CeOp("Yield")>]
    let YieldTop<'X when 'X : (T)> (x: 'X) : int =
        match 'X with
        | T -> String.length x.b
    [<CeOp("Yield")>]
    let YieldMod<'X when 'X : (A.T)> (x: 'X) : int =
        match 'X with
        | A.T -> x.a

[<EntryPoint>]
let main (_: string array) : int =
    let r1 : T = { b = "hello" }
    let r2 : A.T = { a = 37 }
    let s1 = MyCe { r1 }
    let s2 = MyCe { r2 }
    Console.writeln (Format.int (s1 + s2))
    0
'@ "42"

    # RT182a (Audit R19 P0-2a): `Option<Box<M.Secret>>` cannot be passed as `Option<Box<int>>` -> `CCS8461`!
    RT-NegDiag "RT182a_OptionBoxAbstractSecretRejected" @'
module RT182a

type Box<'T> = { v: 'T }

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (x: int) : Secret = x

let takeOptBoxInt (x: Option<Box<int>>) : int =
    match x with
    | Some b -> b.v
    | None -> 0

let bad () : int =
    let ob : Option<Box<M.Secret>> = Some { v = M.mk 42 }
    takeOptBoxInt ob
'@ "CCS8461"

    # RT182b (Audit R19 P0-2b): `Option<int>` cannot be passed as `Option<string>` -> `CCS0001`!
    RT-NegDiag "RT182b_OptionIntToOptionStringRejected" @'
module RT182b

let takeOptStr (x: Option<string>) : int =
    match x with
    | Some s -> String.length s
    | None -> 0

let bad () : int =
    let oi : Option<int> = Some 42
    takeOptStr oi
'@ "CCS0001"

    # RT183a (Audit R19 P0-3a): Mutable field assignment `r.x <- M.mk 42` rejected -> `CCS8461`!
    RT-NegDiag "RT183a_AssignFieldAbstractSecretRejected" @'
module RT183a

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

type R = { mutable x: int }

let bad () : int =
    let s : M.Secret = M.mk 42
    let r : R = { x = 0 }
    r.x <- s
    r.x
'@ "CCS8461"

    # RT183b (Audit R19 P0-3b): Indexing `a.[s]` with abstract `Secret` rejected -> `CCS8461`!
    RT-NegDiag "RT183b_IndexByAbstractSecretRejected" @'
module RT183b

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int =
    let a = [| 10; 20; 30 |]
    let s : M.Secret = M.mk 1
    a.[s]
'@ "CCS8461"

    # RT183c (Audit R19 P0-3c): `if s then ...` with abstract `Secret = bool` rejected -> `CCS8461`!
    RT-NegDiag "RT183c_IfCondAbstractBoolSecretRejected" @'
module RT183c

signature S =
    type Secret
    val mk : bool -> Secret
end
module M : S =
    type Secret = bool
    let mk (b: bool) : Secret = b

let bad () : int =
    let s : M.Secret = M.mk true
    if s then 42 else 0
'@ "CCS8461"

    # RT184 (Audit R19 P1-1): OutsideIn(X) untouchability catches `match y with | z -> match 'T with | int -> z + 1` -> `CCS8505`!
    RT-NegDiag "RT184_UntouchableMatchPatAliasRejected" @'
module RT184

let f<'T when 'T : (int | string)> (x: 'T) : int =
    let g = fun y ->
        match y with
        | z ->
            match 'T with
            | int -> z + 1
            | string -> 0
    g 1
'@ "CCS8505"

    # RT185a (Audit R19 P1-2a): Inside `module A`, `'X : (T | A.T)` is a duplicate member -> `CCS8511`!
    RT-NegDiag "RT185a_SameModQualUnqualDuplicateRejected" @'
module RT185a

module A =
    type T = { x: int }
    let f<'X when 'X : (T | A.T)> (v: 'X) : int =
        match 'X with
        | T -> 1
        | A.T -> 2
'@ "CCS8511"

    # RT185b (Audit R19 P1-2b1): Inside `module A`, `'X : (T | int)` matched with `| A.T -> v.x | int -> v` works cleanly!
    RT-PosNative "RT185b_SameModQualPatMatchesUnqualMemberOk" @'
module RT185b

module A =
    type T = { x: int }
    let f<'X when 'X : (T | int)> (v: 'X) : int =
        match 'X with
        | A.T -> v.x
        | int -> v

[<EntryPoint>]
let main (_: string array) : int =
    let t : A.T = { x = 30 }
    Console.writeln (Format.int (A.f t + A.f 12))
    0
'@ "42"

    # RT185c (Audit R19 P1-2b2): Outside `module A`, `A.Alias` (`type Alias = T`) preserves `A.T` without capture by top-level `T`!
    RT-PosNative "RT185c_ModAbbrevPreservesDefiningModNominalOk" @'
module RT185c

module A =
    type T = { a: int }
    type Alias = T

type T = { b: string }

let f<'X when 'X : (T | A.Alias)> (x: 'X) : int =
    match 'X with
    | T -> String.length x.b
    | A.Alias -> x.a

[<EntryPoint>]
let main (_: string array) : int =
    let r1 : T = { b = "hello" }
    let r2 : A.T = { a = 37 }
    Console.writeln (Format.int (f r1 + f r2))
    0
'@ "42"

    # RT186a (Audit R20 P0-1a): Signature referencing top-level `Foo` MUST NOT be bypassed by module `M` shadowing `type Foo` -> `CCS8460`!
    RT-NegDiag "RT186a_SigTopLevelNominalShadowBypassRejected" @'
module RT186a

type Foo = { x: int }

signature S =
    val f<'T when 'T : (Foo | int)> : 'T -> int
end

module M : S =
    type Foo = { y: string }
    let f<'T when 'T : (Foo | int)> (v: 'T) : int =
        match 'T with
        | Foo -> String.length v.y
        | int -> v
'@ "CCS8460"

    # RT186b (Audit R20 P0-1b): Signature abstract `type T` passed into `A.Wrap<T>` MUST NOT be hijacked into `A.T` -> `CCS8460`!
    RT-NegDiag "RT186b_SigAbstractArgNotHijackedByAbbrevModRejected" @'
module RT186b

type Box<'a> = { v: 'a }

module A =
    type T = { a: int }
    type Wrap<'a> = Box<'a>

signature S =
    type T
    val f<'X when 'X : (A.Wrap<T> | int)> : 'X -> int
end

module M : S =
    type T = { m: string }
    let f<'X when 'X : (Box<A.T> | int)> (x: 'X) : int =
        match 'X with
        | Box<A.T> -> x.v.a
        | int -> x
'@ "CCS8460"

    # RT187a (Audit R20 P0-2a): Literal int pattern `| 42 ->` MUST NOT extract opaque `M.Secret = int` -> `CCS8461`!
    RT-NegDiag "RT187a_MatchLiteralIntExtractsAbstractSecretRejected" @'
module RT187a

signature S =
    type Secret
    val mk : unit -> Secret
end
module M : S =
    type Secret = int
    let mk () : Secret = 42

let bad () : int =
    match M.mk () with
    | 42 -> 99
    | _ -> 0
'@ "CCS8461"

    # RT187b (Audit R20 P0-2b): DU constructor pattern `| Wrap v ->` MUST NOT extract opaque `M.Secret = PubDU` -> `CCS8461`!
    RT-NegDiag "RT187b_MatchDuCtorExtractsAbstractSecretRejected" @'
module RT187b

type PubDU = Wrap of int

signature S =
    type Secret
    val mk : unit -> Secret
end
module M : S =
    type Secret = PubDU
    let mk () : Secret = Wrap 42

let bad () : int =
    match M.mk () with
    | Wrap v -> v
'@ "CCS8461"

    # RT187c (Audit R20 P0-2c): Literal string pattern `| "hi" ->` MUST NOT extract opaque `M.Secret = string` -> `CCS8461`!
    RT-NegDiag "RT187c_MatchLiteralStrExtractsAbstractSecretRejected" @'
module RT187c

signature S =
    type Secret
    val mk : unit -> Secret
end
module M : S =
    type Secret = string
    let mk () : Secret = "hi"

let bad () : int =
    match M.mk () with
    | "hi" -> 99
    | _ -> 0
'@ "CCS8461"

    # RT188a (Audit R20 P0-3a): `Option<M.Secret>` MUST NOT coerce to `int` -> `CCS8461`!
    RT-NegDiag "RT188a_OptionAbstractSecretToIntRejected" @'
module RT188a

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int =
    let x : int = Some (M.mk 42)
    x
'@ "CCS8461"

    # RT188b (Audit R20 P0-3b): `M.Secret array` MUST NOT coerce to `int` -> `CCS8461`!
    RT-NegDiag "RT188b_ArrayAbstractSecretToIntRejected" @'
module RT188b

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int =
    let x : int = [| M.mk 42 |]
    x
'@ "CCS8461"

    # RT188c (Audit R20 P0-3c): Function arity mismatch `(int -> int -> M.Secret)` assigned to `(int -> M.Secret)` -> `CCS8461`!
    RT-NegDiag "RT188c_FnArityMismatchWithAbstractSecretRejected" @'
module RT188c

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int -> M.Secret =
    let f : int -> int -> M.Secret = fun (a: int) (b: int) -> M.mk (a + b)
    f
'@ "CCS8461"

    # RT189a (Audit R20 P0-4a): `ensure (M.mk true)` / `check (M.mk true)` with opaque `Secret = bool` -> `CCS8461`!
    RT-NegDiag "RT189a_EnsureOpaqueBoolSecretRejected" @'
module RT189a

signature S =
    type Secret
    val mk : bool -> Secret
end
module M : S =
    type Secret = bool
    let mk (b: bool) : Secret = b

let bad () : int =
    ensure (M.mk true)
    0
'@ "CCS8461"

    # RT189b (Audit R20 P0-4b): `prove let x : int = M.mk 42` with opaque `Secret = int` -> `CCS8461`!
    RT-NegDiag "RT189b_ProveLetOpaqueIntSecretRejected" @'
module RT189b

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int =
    prove let x : int = M.mk 42
    0
'@ "CCS8461"

    # RT189c (Audit R20 P0-4c): `for i in 0 .. M.mk 5 -> true` with opaque `Secret = int` -> `CCS8461`!
    RT-NegDiag "RT189c_ForallBoundOpaqueIntSecretRejected" @'
module RT189c

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int =
    require (for i in 0 .. M.mk 5 -> true)
    0
'@ "CCS8461"

    # RT189d (Preemptive R20): Numeric cast `int (M.mk 42)` on opaque `Secret = int` -> `CCS8461`!
    RT-NegDiag "RT189d_CastIntOpaqueSecretRejected" @'
module RT189d

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int =
    int (M.mk 42)
'@ "CCS8461"

    # RT190a (Audit R20 P1-1a): OutsideIn(X) untouchability catches `for z in [| y |] do match 'T with | int -> z + 1` -> `CCS8505`!
    RT-NegDiag "RT190a_UntouchableForInLoopVarRejected" @'
module RT190a

let f<'T when 'T : (int | string)> (x: 'T) : int =
    let g = fun y ->
        let mutable acc = 0
        for z in [| y |] do
            acc <- acc + (match 'T with | int -> z + 1 | string -> 0)
        acc
    g 1
'@ "CCS8505"

    # RT190b (Audit R20 P1-1b): OutsideIn(X) 20-deep alias chain exceeds old 16-slot cap and still catches `CCS8505`!
    RT-NegDiag "RT190b_Untouchable20DeepAliasChainRejected" @'
module RT190b

let f<'T when 'T : (int | string)> (x: 'T) : int =
    let g = fun y ->
        let z1 = y
        let z2 = z1
        let z3 = z2
        let z4 = z3
        let z5 = z4
        let z6 = z5
        let z7 = z6
        let z8 = z7
        let z9 = z8
        let z10 = z9
        let z11 = z10
        let z12 = z11
        let z13 = z12
        let z14 = z13
        let z15 = z14
        let z16 = z15
        let z17 = z16
        let z18 = z17
        let z19 = z18
        let z20 = z19
        match 'T with
        | int -> z20 + 1
        | string -> 0
    g 1
'@ "CCS8505"

    # RT190c (Preemptive R20): OutsideIn(X) catches mutable assignment `let mutable z = 0; z <- y; match 'T with | int -> z` -> `CCS8505`!
    RT-NegDiag "RT190c_UntouchableMutableAssignAliasRejected" @'
module RT190c

let f<'T when 'T : (int | string)> (x: 'T) : int =
    let g = fun y ->
        let mutable z = 0
        z <- y
        match 'T with
        | int -> z + 1
        | string -> 0
    g 1
'@ "CCS8505"

    # RT191 (Audit R20 P1-2): Sealed module implementing signature abstract nominal type with `M.Foo` inside closed set succeeds!
    RT-PosNative "RT191_SealedModQualOwnAbstractNominalTypeOk" @'
module RT191

signature S =
    type Foo
    val mk : int -> Foo
    val f<'T when 'T : (Foo | int)> : 'T -> int
end

module M : S =
    type Foo = { x: int }
    let mk (n: int) : Foo = { x = n }
    let f<'T when 'T : (M.Foo | int)> (v: 'T) : int =
        match 'T with
        | M.Foo -> v.x
        | int -> v

[<EntryPoint>]
let main (_: string array) : int =
    let v : M.Foo = M.mk 30
    Console.writeln (Format.int (M.f v + M.f 12))
    0
'@ "42"

    # RT192a (Audit R21 P0-1a): Sealed generic `val` return type mismatch (`'T -> int` vs `'T -> string`) rejected -> `CCS8460`!
    RT-NegDiag "RT192a_SigGenericValReturnMismatchRejected" @'
module RT192a

signature S =
    val f<'T when 'T : (int | string)> : 'T -> int
end

module M : S =
    let f<'T when 'T : (int | string)> (x: 'T) : string =
        match 'T with
        | int -> "a"
        | string -> x
'@ "CCS8460"

    # RT192b (Audit R21 P0-1b): Sealed non-generic `val` param/return type mismatch (`int -> int` vs `string -> string`) rejected -> `CCS8460`!
    RT-NegDiag "RT192b_SigMonomorphicValTypeMismatchRejected" @'
module RT192b

signature S =
    val f : int -> int
end

module M : S =
    let f (x: string) : string = x
'@ "CCS8460"

    # RT192c (Audit R21 P0-1c): Sealed non-generic `val` with unannotated wrong inferred return (`int -> int` vs `let f (x: int) = "bad"`) -> `CCS8460`!
    RT-NegDiag "RT192c_SigUnannotatedInferredReturnMismatchRejected" @'
module RT192c

signature S =
    val f : int -> int
end

module M : S =
    let f (x: int) = "bad"
'@ "CCS8460"

    # RT193a (Audit R21 P0-2a): Builtins `Bits.shrUnsigned`, `Format.int`, `Option.defaultValue` reject opaque `M.Secret` -> `CCS8461`!
    RT-NegDiag "RT193a_FormatIntOpaqueSecretRejected" @'
module RT193a

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : string = Format.int (M.mk 42)
'@ "CCS8461"

    RT-NegDiag "RT193b_BitsShrUnsignedOpaqueSecretRejected" @'
module RT193b

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int = Bits.shrUnsigned (M.mk 42) 0
'@ "CCS8461"

    RT-NegDiag "RT193c_OptionDefaultValueOpaqueSecretRejected" @'
module RT193c

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = Option<int>
    let mk (n: int) : Secret = Some n

let bad () : int = Option.defaultValue 0 (M.mk 55)
'@ "CCS8461"

    # RT193d (Audit R21 P0-2b): HOF `Array.map (fun (x: int) -> x + 1)` on `M.Secret array` rejected -> `CCS8461`!
    RT-NegDiag "RT193d_ArrayMapLambdaMismatchOpaqueSecretRejected" @'
module RT193d

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : int array =
    let arr : M.Secret array = [| M.mk 41 |]
    Array.map (fun (x: int) -> x + 1) arr
'@ "CCS8461"

    # RT193e (Audit R21 P0-2c): Forging opaque `M.Secret` / abstract record via `NativeDefault.zeroed ()` or `Array.zeroCreate 1` -> `CCS8461`!
    RT-NegDiag "RT193e_NativeZeroedForgeOpaqueSecretRejected" @'
module RT193e

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let bad () : M.Secret = NativeDefault.zeroed ()
'@ "CCS8461"

    RT-NegDiag "RT193f_ArrayZeroCreateForgeAbstractRecordRejected" @'
module RT193f

signature S =
    type Handle
    val read : Handle -> int
end
module M : S =
    type Handle = { Secret: int }
    let read (h: Handle) : int = h.Secret

let bad () : int =
    let arr : M.Handle array = Array.zeroCreate 1
    M.read arr.[0]
'@ "CCS8461"

    # RT193g (Audit R21 P0-2d): `NK_ASSIGN_IDX` and `for x in s do` on opaque `type Secret = int array` -> `CCS8461`!
    RT-NegDiag "RT193g_AssignIdxOpaqueArraySecretRejected" @'
module RT193g

signature S =
    type Secret
    val mk : unit -> Secret
end
module M : S =
    type Secret = int array
    let mk () : Secret = [| 1; 2 |]

let bad () : unit =
    let s : M.Secret = M.mk ()
    s.[0] <- 77
'@ "CCS8461"

    RT-NegDiag "RT193h_ForInOpaqueArraySecretRejected" @'
module RT193h

signature S =
    type Secret
    val mk : unit -> Secret
end
module M : S =
    type Secret = int array
    let mk () : Secret = [| 1; 2 |]

let bad () : int =
    let s : M.Secret = M.mk ()
    let mutable acc = 0
    for x in s do acc <- acc + x
    acc
'@ "CCS8461"

    # RT194a-d (Audit R21 P0-3): Abstract `enum` exported by sealed signature is opaque to member access, `enum<M.E>`, `int` cast, and pattern matching -> `CCS8461`!
    RT-NegDiag "RT194a_AbstractEnumMemberAccessRejected" @'
module RT194a

signature S =
    type E
    val mk : int -> E
end
module M : S =
    type E = | A = 0 | B = 1
    let mk (x: int) : E = if x = 0 then E.A else E.B

let bad () : M.E = M.E.A
'@ "CCS8461"

    RT-NegDiag "RT194b_AbstractEnumCastAndIntExtractRejected" @'
module RT194b

signature S =
    type E
    val mk : int -> E
end
module M : S =
    type E = | A = 0 | B = 1
    let mk (x: int) : E = if x = 0 then E.A else E.B

let bad () : int = int (M.mk 1)
'@ "CCS8461"

    RT-NegDiag "RT194c_AbstractEnumPatternMatchRejected" @'
module RT194c

signature S =
    type E
    val mk : int -> E
end
module M : S =
    type E = | A = 0 | B = 1
    let mk (x: int) : E = if x = 0 then E.A else E.B

let bad () : int =
    match M.mk 0 with
    | M.E.A -> 10
    | _ -> 20
'@ "CCS8461"

    # RT195a-c (Audit R21 P0-4): Depth-8 Option nesting, 5th fn param, and 5th tuple slot opacity enforced -> `CCS8461`!
    RT-NegDiag "RT195a_Depth8NestedOptionAbstractSecretRejected" @'
module RT195a

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let takeDeep (x: Option<Option<Option<Option<Option<Option<Option<Option<M.Secret>>>>>>>>) : int = 0
let bad () : int = takeDeep 42
'@ "CCS8461"

    RT-NegDiag "RT195b_FifthFnParamAbstractSecretRejected" @'
module RT195b

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let takeFn (g: int -> int -> int -> int -> M.Secret -> int) : int = g 1 2 3 4 (M.mk 99)
let badFn (a: int) (b: int) (c: int) (d: int) (e: int) : int = e + 1
let bad () : int = takeFn badFn
'@ "CCS8461"

    RT-NegDiag "RT195c_FifthTupleSlotAbstractSecretRejected" @'
module RT195c

signature S =
    type Secret
    val mk : int -> Secret
end
module M : S =
    type Secret = int
    let mk (n: int) : Secret = n

let takeTup (t: int * int * int * int * M.Secret) : int = 0
let bad () : int = takeTup (1, 2, 3, 4, 99)
'@ "CCS8461"

    # RT196 (Audit R21 P1-1): OutsideIn(X) untouchability catches LHS `z <- 42` of tainted mutable var inside `match 'T with` -> `CCS8505`!
    RT-NegDiag "RT196_UntouchableAssignVarLhsInsideTypeMatchRejected" @'
module RT196

let f<'T when 'T : (int | string)> (x: 'T) =
    fun y ->
        let mutable z = y
        match 'T with
        | int ->
            z <- 42
            0
        | string -> 0
'@ "CCS8505"

    # RT197 (Audit R21 P1-2): Nested unannotated `let r = match 'T with | int -> 1 | string -> "hi"` with `'T`-dependent arm types -> `CCS8506`!
    RT-NegDiag "RT197_NestedUnannotatedDependentTypeMatchRejected" @'
module RT197

let f<'T when 'T : (int | string)> (x: 'T) : int =
    let r =
        match 'T with
        | int -> 1
        | string -> "hi"
    0
'@ "CCS8506"

    # RT198 (Audit R21 P2-1): 5th parameter of lambda with explicit expected function type is NOT falsely flagged `CCS8505`!
    RT-PosNative "RT198_FifthLambdaParamWithExpectedFnTypeOk" @'
module RT198

let f<'T when 'T : (int | string)> (x: 'T) : (int -> int -> int -> int -> int -> int) =
    fun a b c d e ->
        match 'T with
        | int -> e + 1
        | string -> a + b + c + d + e

[<EntryPoint>]
let main (_: string array) : int =
    let g = f 0
    Console.writeln (Format.int (g 1 2 3 4 41))
    0
'@ "42"

    # RT199a-d (Audit R22 P0-1): Sealed `val` conformance catches generic unannotated return, mono-vs-gen arity, unannotated non-int param, and literal mismatch -> `CCS8460`!
    RT-NegDiag "RT199a_SigGenericUnannotatedReturnMismatchRejected" @'
module RT199a

signature S =
    val f<'T when 'T : (int | string)> : 'T -> string
end
module M : S =
    let f<'T when 'T : (int | string)> (x: 'T) = 42
'@ "CCS8460"

    RT-NegDiag "RT199b_SigMonoVsGenericImplMismatchRejected" @'
module RT199b

signature S =
    val f : int -> int
end
module M : S =
    let f<'T> (x: 'T) : string = "boom"
'@ "CCS8460"

    RT-NegDiag "RT199c_SigUnannotatedNonIntParamMismatchRejected" @'
module RT199c

signature S =
    val f : string -> int
end
module M : S =
    let f x = x + 1
'@ "CCS8460"

    RT-NegDiag "RT199d_SigLiteralValTypeMismatchRejected" @'
module RT199d

signature S =
    val k : string
end
module M : S =
    let literal k = 42
'@ "CCS8460"

    # RT200a-c (Audit R22 P0-2): Abstract `enum` rejects arithmetic/eq/ordering, int coercion/forging, literal pattern match, and indexing -> `CCS8461`!
    RT-NegDiag "RT200a_AbstractEnumArithmeticRejected" @'
module RT200a

signature S =
    type Color
    val red : unit -> Color
    val blue : unit -> Color
end
module M : S =
    type Color = | Red = 7 | Blue = 13
    let red () : Color = Color.Red
    let blue () : Color = Color.Blue

let bad () : M.Color = M.red () + M.blue ()
'@ "CCS8461"

    RT-NegDiag "RT200b_AbstractEnumIntMatchRejected" @'
module RT200b

signature S =
    type Color
    val red : unit -> Color
end
module M : S =
    type Color = | Red = 7 | Blue = 13
    let red () : Color = Color.Red

let bad () : int =
    match M.red () with
    | 7 -> 99
    | _ -> 0
'@ "CCS8461"

    RT-NegDiag "RT200c_AbstractEnumForgeFromIntRejected" @'
module RT200c

signature S =
    type Color
    val red : unit -> Color
end
module M : S =
    type Color = | Red = 7 | Blue = 13
    let red () : Color = Color.Red

let bad () : M.Color = 99
'@ "CCS8461"

    # RT201a-b (Audit R22 P0-3): Forging compound types containing abstract record/DU/enum via `NativeDefault.zeroed ()` / `Array.zeroCreate` -> `CCS8461`!
    RT-NegDiag "RT201a_NativeZeroedCompoundAbstractRecordRejected" @'
module RT201a

signature S =
    type Handle
    val getFd : Handle -> int
end
module M : S =
    type Handle = { fd: int }
    let getFd (h: Handle) : int = h.fd

let bad () : int =
    let t : (M.Handle * int) = NativeDefault.zeroed ()
    let (h, _) = t
    M.getFd h
'@ "CCS8461"

    RT-NegDiag "RT201b_ArrayZeroCreateCompoundAbstractRecordRejected" @'
module RT201b

signature S =
    type Handle
    val getFd : Handle -> int
end
module M : S =
    type Handle = { fd: int }
    let getFd (h: Handle) : int = h.fd

let bad () : int =
    let arr : (M.Handle * int) array = Array.zeroCreate 2
    let (h, _) = arr.[0]
    M.getFd h
'@ "CCS8461"

    # RT202 (Audit R22 P0-4): `List.exists` / `List.filter` / `List.map` reject sealed abstract DU -> `CCS8461`!
    RT-NegDiag "RT202_ListExistsAbstractDuRejected" @'
module RT202

signature S =
    type SecretList
    val make : unit -> SecretList
end
module M : S =
    type SecretList = | Nil | Cons of int * SecretList
    let make () : SecretList = Cons (42, Nil)

let bad () : bool = List.exists (fun x -> x = 42) (M.make ())
'@ "CCS8461"

    # RT203a-d (Audit R22 P0-5): Arbitrary-arity `>= 5` tuple & fn-sig (`NK_LET_TUP`, `NK_PAT_TUP`, indirect 5-arg call, closed-set 5-tuple/5-fn unification)!
    RT-NegDiag "RT203a_FiveTupleLetTupOpaqueNoTransmutationRejected" @'
module RT203a

signature S =
    type Secret
    val make : unit -> Secret
end
module M : S =
    type Secret = int
    let make () : Secret = 1337

let pad () : (int * int * int * int * int) = (1, 2, 3, 4, 5)

let bad () : int =
    let t : (int * int * int * int * M.Secret) = (1, 2, 3, 4, M.make ())
    let (a, b, c, d, leaked) = t
    leaked + 1
'@ "CCS8461"

    RT-PosNative "RT203b_FiveTupleMatchAndIndirect5ArgCallOk" @'
module RT203b

let call5 (f: int -> int -> int -> int -> string -> int) (s: string) : int =
    f 1 2 3 4 s

let take5 (a: int) (b: int) (c: int) (d: int) (s: string) : int =
    a + b + c + d + String.length s

[<EntryPoint>]
let main (_: string array) : int =
    let t : (int * int * int * int * string) = (1, 2, 3, 4, "hello")
    let n1 =
        match t with
        | (a, b, c, d, s) -> a + b + c + d + String.length s
    let n2 = call5 take5 "hello!!"
    Console.writeln (Format.int (n1 + n2 + 10))
    0
'@ "42"

    RT-PosNative "RT203c_FiveTupleAndFiveFnClosedSetUnificationOk" @'
module RT203c

let tagOf<'T when 'T : (int | string)> (t: int * int * int * int * 'T) : int =
    match 'T with
    | int ->
        let (_, _, _, _, v) = t
        v
    | string ->
        let (_, _, _, _, s) = t
        String.length s

let tagFn<'T when 'T : (int | string)> (g: int -> int -> int -> int -> 'T -> int) : int =
    match 'T with
    | int -> g 1 2 3 4 10
    | string -> g 1 2 3 4 "hello"

let take5s (a: int) (b: int) (c: int) (d: int) (s: string) : int =
    a + b + c + d + String.length s

[<EntryPoint>]
let main (_: string array) : int =
    let r1 = tagOf (1, 2, 3, 4, "hello")
    let r2 = tagOf (1, 2, 3, 4, 22)
    let r3 = tagFn take5s
    Console.writeln (Format.int (r1 + r2 + r3))
    0
'@ "42"

    # RT204 (Audit R22 P2-1): Unbound typar in constructed `match 'T with` or-pattern emits `CCS8511`, NOT `CCS8514`!
    RT-NegDiag "RT204_UnboundTyparInConstructedOrPatEmitsCCS8511" @'
module RT204

let f<'T when 'T : (Option<int> | string)> (x: 'T) : int =
    match 'T with
    | Option<int> | Option<'Z> -> 1
    | string -> 2
'@ "CCS8511"

    # RT205a-d (Audit R23 P0-1): Compound forging bypass via non-generic records/DUs & non-typar generic fields (`CCS8461`)!
    RT-NegDiag "RT205a_NativeZeroedNonGenericRecordWrappingOpaque" @'
module RT205a
signature S =
    type Handle
    val getFd : Handle -> int
end
module M : S =
    type Handle = { fd: int }
    let getFd (h: Handle) : int = h.fd + 7
type Wrapper = { h: M.Handle; tag: int }
let bad () : int =
    let w : Wrapper = NativeDefault.zeroed ()
    M.getFd w.h
'@ "CCS8461"

    RT-NegDiag "RT205b_ArrayZeroCreateNonGenericDuWrappingOpaque" @'
module RT205b
signature S =
    type Handle
    val getFd : Handle -> int
end
module M : S =
    type Handle = { fd: int }
    let getFd (h: Handle) : int = h.fd + 7
type WrapDu = | W of M.Handle
let bad () : WrapDu array = Array.zeroCreate 2
'@ "CCS8461"

    RT-NegDiag "RT205c_NativeZeroedGenericRecWithFixedOpaqueField" @'
module RT205c
signature S =
    type Secret
    val reveal : Secret -> int
end
module M : S =
    type Secret = int
    let reveal (s: Secret) : int = s + 1
type Box<'T> = { x: 'T; s: M.Secret }
let bad () : int =
    let b : Box<int> = NativeDefault.zeroed ()
    M.reveal b.s
'@ "CCS8461"

    RT-NegDiag "RT205d_RecursiveDuZeroCreationRejected" @'
module RT205d
type Tree =
    | Leaf of int
    | Branch of Tree * Tree
[<EntryPoint>]
let main (_: string array) : int =
    let arr : Tree array = Array.zeroCreate 2
    Console.writeln (Format.int arr.Length)
    0
'@ "CCS8530"

    RT-PosNative "RT205e_RecursiveDuExplicitInit" @'
module RT205e
type Tree =
    | Leaf of int
    | Branch of Tree * Tree
[<EntryPoint>]
let main (_: string array) : int =
    let arr : Tree array = Array.create 2 (Leaf 0)
    Console.writeln (Format.int arr.Length)
    0
'@ "2"

    # RT206a-b (Audit R23 P0-2): Unannotated `NativeDefault.zeroed ()` must NOT bind `TY_UNKNOWN` or forge opaque values!
    RT-NegDiag "RT206a_UnannotatedNativeZeroedRejected" @'
module RT206a
signature S =
    type Secret
    val reveal : Secret -> int
end
module M : S =
    type Secret = int
    let reveal (s: Secret) : int = s + 100
let bad () : int =
    let z = NativeDefault.zeroed ()
    M.reveal z
'@ "CCS0001"

    RT-NegDiag "RT206b_UnannotatedNativeZeroedWithAbstractRecord" @'
module RT206b
signature S =
    type Handle
    val getFd : Handle -> int
end
module M : S =
    type Handle = { fd: int }
    let getFd (h: Handle) : int = h.fd
let bad () : int =
    let z = NativeDefault.zeroed ()
    M.getFd z
'@ "CCS0001"

    # RT207a-c (Audit R23 P0-3): Named-parameter signature `val` conformance must reject `implPCnt < sePC` (`CCS8460`)!
    RT-NegDiag "RT207a_SigValNamedParamsImplTooFewMono" @'
module RT207a
signature S =
    val f (x: int) (y: string) : int
end
module M : S =
    let f (x: int) : int = x + 1
'@ "CCS8460"

    RT-NegDiag "RT207b_SigValNamedParamsImplTooFewGenericClosedSet" @'
module RT207b
signature S =
    val f<'T when 'T : (int | string)> (x: 'T) (y: int) : int
end
module M : S =
    let f<'T when 'T : (int | string)> (x: 'T) : int =
        match 'T with
        | int -> x
        | string -> String.length x
'@ "CCS8460"

    RT-NegDiag "RT207c_SigValOneParamImplZeroArg" @'
module RT207c
signature S =
    val f (x: int) : string
end
module M : S =
    let f : string = "hi"
'@ "CCS8460"

    # RT208a-c (Audit R23 P0-4): Private `prove` law / witness / contract helper in sealed module must NOT hijack top-level names!
    RT-NegDiag "RT208a_SealedPrivateProveCannotHijackTopLevelCarriedLaw" @'
module RT208a
prove NonTrivial<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) =
    ensure (op a b = op b a)
signature S =
    val f<'T when 'T : (int) with NonTrivial(-)> : 'T -> int
end
module M : S =
    prove NonTrivial<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) =
        ensure (true)
    let f<'T when 'T : (int) with NonTrivial(-)> (x: 'T) : int = x
'@ "CCS8460"

    RT-NegDiag "RT208b_SealedPrivateWitnessCannotHijackTopLevelWitness" @'
module RT208b
let badOp (a: int) (b: int) : int = a - b
prove Comm<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) =
    ensure (op a b = op b a)
signature S =
    val f<'T when 'T : (int) with Comm(badOp)> : 'T -> int
end
module M : S =
    let badOp (a: int) (b: int) : int = a + b
    let f<'T when 'T : (int) with Comm(badOp)> (x: 'T) : int = x
'@ "CCS8460"

    RT-NegDiag "RT208c_SealedPrivateLawShadowEvenWhenTopLevelHoldsRejected" @'
module RT208c
prove GoodLaw<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) =
    ensure (op a b = op b a)
signature S =
    val f<'T when 'T : (int) with GoodLaw(+)> : 'T -> int
end
module M : S =
    prove GoodLaw<'T> (op: 'T -> 'T -> 'T) (a: 'T) (b: 'T) =
        ensure (true)
    let f<'T when 'T : (int) with GoodLaw(+)> (x: 'T) : int = x
'@ "CCS8460"

    # RT209a-c (Audit R23 P1-1): `CeElaborator` arbitrary-arity `>= 5` tuples & fn-sigs + `TY_FN_BASE` vs `TY_INT` rejection!
    RT-PosNative "RT209a_CeImplicitYield5TupleAnd5ArgLambdaExecBoth" @'
module RT209a
module B : ceBuilder, ceImplicitYield =
    let Yield<'T when 'T : ((int * int * int * int * string) | (int -> int -> int -> int -> int -> int))> (x: 'T) : int =
        match 'T with
        | (int * int * int * int * string) ->
            let (_, _, _, _, s) = x
            String.length s
        | (int -> int -> int -> int -> int -> int) ->
            x 1 2 3 4 5
    let Combine (a: int) (b: int) : int = a + b
    let Run (x: int) : int = x

[<EntryPoint>]
let main (_: string array) : int =
    let r1 = B { (1, 2, 3, 4, "hello") }
    let r2 = B { fun (a: int) (b: int) (c: int) (d: int) (e: int) -> a + b + c + d + e }
    let r3 = B { fun a b c d e -> a + b + c + d + e }
    Console.writeln (Format.int (r1 + r2 + r3))
    0
'@ "35"

    RT-NegDiag "RT209b_FnValueCannotUnifyWithInt" @'
module RT209b
let bad () : int = fun (a: int) (b: int) (c: int) (d: int) (e: int) -> a + b + c + d + e
'@ "CCS0001"

    RT-PosNative "RT209c_CeExplicitYieldDisjoint5TupleOverloads" @'
module RT209c
module B : ceBuilder =
    let Yield<'T when 'T : ((int * int * int * int * string) | bool)> (x: 'T) : int =
        match 'T with
        | (int * int * int * int * string) ->
            let (_, _, _, _, s) = x
            String.length s
        | bool -> if x then 1 else 0
    let Yield<'T when 'T : ((int * int * int * int * int) | char)> (x: 'T) : int =
        match 'T with
        | (int * int * int * int * int) ->
            let (_, _, _, _, v) = x
            v
        | char -> 2
    let Run (x: int) : int = x
[<EntryPoint>]
let main (_: string array) : int =
    let a = B { yield (1, 2, 3, 4, "hello") }
    let b = B { yield (1, 2, 3, 4, 37) }
    Console.writeln (Format.int (a + b))
    0
'@ "42"

    # RT210a-d (Audit R23 P2-1): Sealed abstract generic type abbreviation (`type Box<'T>` in `S`, `type Box<'T> = 'T` in `M`)!
    RT-PosNative "RT210a_SealedAbstractGenericAbbrevExecBoth" @'
module RT210a
signature S =
    type Box<'T>
    val mk<'T> : 'T -> Box<'T>
    val un<'T> : Box<'T> -> 'T
end
module M : S =
    type Box<'T> = 'T
    let mk<'T> (x: 'T) : Box<'T> = x
    let un<'T> (b: Box<'T>) : 'T = b

[<EntryPoint>]
let main (_: string array) : int =
    let n = M.un (M.mk 37)
    let s = M.un (M.mk "hello")
    Console.writeln (Format.int (n + String.length s))
    0
'@ "42"

    RT-NegDiag "RT210b_SealedAbstractGenericAbbrevOpaqueReturn" @'
module RT210b
signature S =
    type Box<'T>
    val mk<'T> : 'T -> Box<'T>
end
module M : S =
    type Box<'T> = 'T
    let mk<'T> (x: 'T) : Box<'T> = x
let bad () : int = M.mk 42
'@ "CCS8461"

    RT-NegDiag "RT210c_SealedAbstractGenericAbbrevOpaqueArg" @'
module RT210c
signature S =
    type Box<'T>
    val un<'T> : Box<'T> -> 'T
end
module M : S =
    type Box<'T> = 'T
    let un<'T> (b: Box<'T>) : 'T = b
let bad () : int = M.un 42
'@ "CCS8461"

    RT-NegDiag "RT210d_SealedAbstractGenericAbbrevCannotForgeZeroed" @'
module RT210d
signature S =
    type Box<'T>
    val un<'T> : Box<'T> -> 'T
end
module M : S =
    type Box<'T> = 'T
    let un<'T> (b: Box<'T>) : 'T = b
let bad () : int =
    let b : M.Box<int> = NativeDefault.zeroed ()
    M.un b
'@ "CCS8461"

    # RT211a-d (Audit R24 P0-1): Multi-module shared named signature (`M1 : S`, `M2 : S`) generativity!
    RT-NegDiag "RT211a_SharedSigCrossModuleSecretMixRejected" @'
module RT211a
signature S =
    type Secret
    val mk : unit -> Secret
    val read : Secret -> int
end
module M1 : S =
    type Secret = { a: int }
    let mk () : Secret = { a = 1 }
    let read (s: Secret) : int = s.a
module M2 : S =
    type Secret = { x: string; y: int }
    let mk () : Secret = { x = "hello"; y = 20 }
    let read (s: Secret) : int = String.length s.x + s.y
let bad () : int =
    let s1 : M1.Secret = M1.mk ()
    M2.read s1
'@ "CCS8461"

    RT-NegDiag "RT211b_SharedSigCrossModuleGenericAbbrevBoxMixRejected" @'
module RT211b
signature S =
    type Box<'T>
    val wrap<'T> : 'T -> Box<'T>
    val unwrap<'T> : Box<'T> -> 'T
end
module M1 : S =
    type Box<'T> = 'T
    let wrap<'T> (x: 'T) : Box<'T> = x
    let unwrap<'T> (b: Box<'T>) : 'T = b
module M2 : S =
    type Box<'T> = string * 'T
    let wrap<'T> (x: 'T) : Box<'T> = ("k", x)
    let unwrap<'T> (b: Box<'T>) : 'T =
        let (_, v) = b
        v
let bad () : int = M2.unwrap (M1.wrap 42)
'@ "CCS8461"

    RT-PosNative "RT211c_SharedSigDistinctModulesAndClosedSetExecBoth" @'
module RT211c
signature S =
    type Secret
    val mk : unit -> Secret
    val read : Secret -> int
    val size<'T when 'T : (int | Secret)> : 'T -> int
end
module M1 : S =
    type Secret = { a: int }
    let mk () : Secret = { a = 10 }
    let read (s: Secret) : int = s.a
    let size<'T when 'T : (int | Secret)> (x: 'T) : int =
        match 'T with
        | int -> x
        | Secret -> x.a
module M2 : S =
    type Secret = | Tag of int
    let mk () : Secret = Tag 25
    let read (s: Secret) : int =
        match s with
        | Tag v -> v
    let size<'T when 'T : (int | Secret)> (x: 'T) : int =
        match 'T with
        | int -> x
        | Secret ->
            match x with
            | Tag v -> v

[<EntryPoint>]
let main (_: string array) : int =
    let s1 : M1.Secret = M1.mk ()
    let s2 : M2.Secret = M2.mk ()
    let r = M1.size s1 + M2.size s2 + M2.size 7
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT212a-d (Audit R24 P0-2): `tcTypesTupleCompat` rejects Option/Result/Array vs non-matching types at top level (`CCS0001`)!
    RT-NegDiag "RT212a_TypeMatchArmIntVsOptionRejected" @'
module RT212a
let f<'T when 'T : (int | Option<int>)> (x: 'T) : Option<int> =
    match 'T with
    | int -> x
    | Option<int> -> x
'@ "CCS0001"

    RT-NegDiag "RT212b_OptionExpectedIntRejected" @'
module RT212b
let bad () : Option<int> = 42
'@ "CCS0001"

    RT-NegDiag "RT212c_ResultExpectedIntRejected" @'
module RT212c
let bad () : Result<int, string> = 42
'@ "CCS0001"

    RT-NegDiag "RT212d_ArrayExpectedIntRejected" @'
module RT212d
let bad () : int array = 42
'@ "CCS0001"

    # RT213a-b (Audit R24 P0-3): `JsRef<M.Secret>` & 4-payload DU opacity (`CCS8461`)!
    RT-NegDiag "RT213a_NativeZeroedJsRefOpaqueRejected" @'
module RT213a
signature S =
    type Secret
end
module M : S =
    type Secret = int
let bad () : JsRef<M.Secret> = NativeDefault.zeroed ()
'@ "CCS8461"

    RT-NegDiag "RT213b_FourPayloadDuWrappingOpaqueRejected" @'
module RT213b
signature S =
    type Secret
end
module M : S =
    type Secret = int
type BigDu = | Big of int * int * int * M.Secret
let bad () : BigDu array = Array.zeroCreate 1
'@ "CCS8461"

    # RT214a-d (Audit R24 P0-4): Unexported record/DU/enum in sealed `module M : S` hidden outside `M` (`CCS8460`)!
    RT-NegDiag "RT214a_SealedHiddenRecordTypeRejected" @'
module RT214a
signature S =
    val ok : unit -> int
end
module M : S =
    type PrivRec = { a: int }
    let ok () : int = 1
let bad () : int =
    let r : M.PrivRec = { a = 1 }
    r.a
'@ "CCS8460"

    RT-NegDiag "RT214b_SealedHiddenDuCtorRejected" @'
module RT214b
signature S =
    val ok : unit -> int
end
module M : S =
    type PrivDu = | PVal of int
    let ok () : int = 1
let bad () : M.PrivDu = PVal 2
'@ "CCS8460"

    RT-NegDiag "RT214c_SealedHiddenEnumRejected" @'
module RT214c
signature S =
    val ok : unit -> int
end
module M : S =
    type PrivEnum = | E0 = 0
    let ok () : int = 1
let bad () : M.PrivEnum = M.PrivEnum.E0
'@ "CCS8460"

    RT-NegDiag "RT214d_SealedHiddenRecordInClosedSetRejected" @'
module RT214d
signature S =
    val ok : unit -> int
end
module M : S =
    type PrivRec = { a: int }
    let ok () : int = 1
let bad<'T when 'T : (int | M.PrivRec)> (x: 'T) : int =
    match 'T with
    | int -> x
    | M.PrivRec -> x.a
'@ "CCS8460"

    # RT215 (Audit R24 P1-1): `CeElaborator` interns `bool array` properly (not `TY_INT_ARR`)!
    RT-PosNative "RT215_CeBoolArrayVsIntArrayOverloadExecBoth" @'
module RT215
module B : ceBuilder, ceImplicitYield =
    let Yield<'V when 'V : (bool array | string)> (x: 'V) : int =
        match 'V with
        | bool array -> x.Length * 10
        | string -> String.length x
    let Yield (xs: int array) : int = xs.Length
    let Combine (a: int) (b: int) : int = a + b
    let Run (x: int) : int = x

[<EntryPoint>]
let main (_: string array) : int =
    let bs : bool array = [| true; false; true |]
    let r = B {
        bs
        ([| true |] : bool array)
        ([| 1; 2 |] : int array)
    }
    Console.writeln (Format.int r)
    0
'@ "42"

    # RT216a-c (Audit R24 P1-2): Unsolved `{ v = None }` on closed-set generic record emits `CCS8506`, not silent `TY_INT`!
    RT-NegDiag "RT216a_GenericRecNoneUnsolvedIntStringEmitsCCS8506" @'
module RT216a
type Box<'T when 'T : (int | string)> = { mutable v: Option<'T> }
let bad () : int =
    let mutable b = { v = None }
    0
'@ "CCS8506"

    RT-NegDiag "RT216b_GenericRecNoneUnsolvedStringBoolEmitsCCS8506" @'
module RT216b
type Box<'T when 'T : (string | bool)> = { mutable v: Option<'T> }
let bad () : int =
    let mutable b = { v = None }
    0
'@ "CCS8506"

    RT-PosNative "RT216c_GenericRecNoneSolvedByOtherFieldExecBoth" @'
module RT216c
type Box<'T when 'T : (string | bool)> = { tag: 'T; v: Option<'T> }
[<EntryPoint>]
let main (_: string array) : int =
    let b = { tag = "hello"; v = None }
    Console.writeln (Format.int (String.length b.tag))
    0
'@ "5"

    # RT217a-b (Audit R24 P2-1): Transparent type abbrev in `signature` referencing same-signature abstract type!
    RT-PosNative "RT217a_SigTransparentAbbrevReferencingAbstractTypeExecBoth" @'
module RT217a
signature S =
    type Secret
    type Pair = Secret * int
    type Box<'T>
    type PairBox<'T> = Box<'T> * int
    val mk : unit -> Pair
    val read : Pair -> int
    val mkB<'T> : 'T -> PairBox<'T>
    val readB<'T> : PairBox<'T> -> 'T * int
end
module M : S =
    type Secret = int
    type Pair = Secret * int
    type Box<'T> = 'T
    type PairBox<'T> = Box<'T> * int
    let mk () : Pair = (20, 2)
    let read (p: Pair) : int =
        let (s, n) = p
        s + n
    let mkB<'T> (x: 'T) : PairBox<'T> = (x, 10)
    let readB<'T> (pb: PairBox<'T>) : 'T * int = pb

[<EntryPoint>]
let main (_: string array) : int =
    let p : M.Pair = M.mk ()
    let pb : M.PairBox<int> = M.mkB 10
    let (v, k) = M.readB pb
    Console.writeln (Format.int (M.read p + v + k))
    0
'@ "42"

    RT-NegDiag "RT217b_SigTransparentAbbrevPreservesAbstractOpacity" @'
module RT217b
signature S =
    type Secret
    type Pair = Secret * int
    val mk : unit -> Pair
end
module M : S =
    type Secret = int
    type Pair = Secret * int
    let mk () : Pair = (20, 2)
let bad () : int * int = M.mk ()
'@ "CCS8461"

    # RT218 (Audit R24 P2-2): 11-param unannotated lambda in `ceImplicitYield` CE!
    RT-PosNative "RT218_Ce11ParamUnannotatedLambdaExecBoth" @'
module RT218
module B : ceBuilder, ceImplicitYield =
    let Yield (f: int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> int -> int) : int =
        f 1 2 3 4 5 6 7 8 9 10 11
    let Run (x: int) : int = x

[<EntryPoint>]
let main (_: string array) : int =
    let r = B { fun a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 -> a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 }
    Console.writeln (Format.int r)
    0
'@ "66"

    # RT219a-b (Audit R25 P0-1 & P2-1): 4+-payload DU slot 2 float/string in Native+JSIR AND tuple-variable DU construction!
    RT-PosNative "RT219a_FourPayloadDuFloatStringAndTupleVarExecBoth" @'
module RT219a
type Quad = | Q of int * int * string * float
type Quint = | Q5 of int * int * float * string * bool

[<EntryPoint>]
let main (_: string array) : int =
    let t : int * int * string * float = (10, 20, "hello", 2.5)
    let q1 = Q (10, 20, "hello", 2.5)
    let q2 = Q t
    let q5 = Q5 (1, 2, 4.5, "hi", true)
    let r1 =
        match q1 with
        | Q (a, b, s, f) -> a + b + String.length s + int f
    let r2 =
        match q2 with
        | Q (a, b, s, f) -> a + b + String.length s + int f
    let r5 =
        match q5 with
        | Q5 (a, b, f, s, fl) -> a + b + int f + String.length s + (if fl then 1 else 0)
    Console.writeln (Format.int (r1 + r2 + r5))
    0
'@ "84"

    # RT220a-c (Audit R25 P0-2): Sealed signature transparent abbrevs (`M.Pair`, `M.PairBox<'T>`, `M.Handler`) stay opaque in `ClosedSetEngine`!
    RT-NegDiag "RT220a_ClosedSetTransparentAbbrevNoOpacityLeak" @'
module RT220a
signature S =
    type Secret
    type Pair = Secret * int
    val mk : unit -> Pair
end
module M1 : S =
    type Secret = int
    type Pair = Secret * int
    let mk () : Pair = (40, 2)
let leak<'T when 'T : (M1.Pair | string)> (p: 'T) : int =
    match 'T with
    | (int * int) -> fst p + snd p
    | string -> String.length p
'@ "CCS8508"

    RT-NegDiag "RT220b_ClosedSetHandlerAbbrevUnannotatedLambdaNoOpacityLeak" @'
module RT220b
signature S =
    type Secret
    type Handler = Secret -> int
end
module M : S =
    type Secret = int
    type Handler = Secret -> int
let disp<'T when 'T : (M.Handler | int)> (x: 'T) : int =
    match 'T with
    | M.Handler -> 1
    | int -> x
let bad () : int = disp (fun s -> s + 1)
'@ "CCS8461"

    RT-PosNative "RT220c_ClosedSetTransparentAbbrevValidDispatchExecBoth" @'
module RT220c
signature S =
    type Secret
    type Pair = Secret * int
    val mk : unit -> Pair
    val unwrap : Pair -> int
end
module M1 : S =
    type Secret = int
    type Pair = Secret * int
    let mk () : Pair = (30, 5)
    let unwrap (p: Pair) : int = fst p + snd p

let dispatch<'T when 'T : (M1.Pair | (int * int))> (p: 'T) : int =
    match 'T with
    | M1.Pair -> M1.unwrap p
    | (int * int) -> fst p + snd p

[<EntryPoint>]
let main (_: string array) : int =
    let a = dispatch (M1.mk ())
    let b = dispatch (3, 4)
    Console.writeln (Format.int (a + b))
    0
'@ "42"

    # RT221 (Audit R25 P0-3): `CeElaborator` 5-tuple `let` destructuring reads `phgTupElemTy` properly!
    RT-PosNative "RT221_CeFiveTupleLetDestructuringExecBoth" @'
module RT221
let mkTup5 () : int * int * int * int * string = (1, 2, 3, 4, "hello")
module B : ceBuilder, ceImplicitYield =
    let Zero () : int = 0
    [<CeOp("Yield")>]
    let YieldInt (n: int) : int = n
    [<CeOp("Yield")>]
    let YieldStr (s: string) : int = String.length s * 100
    let Combine (a: int) (b: int) : int = a + b
    let Run (x: int) : int = x

[<EntryPoint>]
let main (_: string array) : int =
    let r = B {
        let (a, b, c, d, e) = mkTup5 ()
        a
        e
    }
    Console.writeln (Format.int r)
    0
'@ "501"

    # RT222a-d (Audit R25 P0-4): Top-level Record/DU vs scalar, string vs int, float vs int, Enum1 vs Enum2 rejected (`CCS0001`)!
    RT-NegDiag "RT222a_TypeMatchRecordVsIntRejected" @'
module RT222a
type R = { a: int }
let f<'T when 'T : (int | R)> (x: 'T) : R =
    match 'T with
    | int -> x
    | R -> x
'@ "CCS0001"

    RT-NegDiag "RT222b_TypeMatchStringVsIntRejected" @'
module RT222b
let f<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int -> x
    | string -> x
'@ "CCS0001"

    RT-NegDiag "RT222c_TypeMatchFloatVsIntRejected" @'
module RT222c
let f<'T when 'T : (int | float)> (x: 'T) : int =
    match 'T with
    | int -> x
    | float -> x
'@ "CCS0001"

    RT-NegDiag "RT222d_DistinctEnumMismatchRejected" @'
module RT222d
type E1 = | A = 0 | B = 1
type E2 = | X = 0 | Y = 1
let bad () : E1 = E2.X
'@ "CCS0001"

    # RT223a-b (Audit R25 P1-1): Generic DU constructor 2-pass `None` deferral (`CCS8506` when unsolved, solved by other payload)!
    RT-NegDiag "RT223a_GenericDuNoneUnsolvedEmitsCCS8506" @'
module RT223a
type Wrap<'T when 'T : (int | string)> = | Box of Option<'T>
let bad () : int =
    let x = Box None
    0
'@ "CCS8506"

    RT-PosNative "RT223b_GenericDuNoneSolvedBySecondPayloadExecBoth" @'
module RT223b
type PairDU<'T when 'T : (string | bool)> = | Mk of Option<'T> * 'T
[<EntryPoint>]
let main (_: string array) : int =
    let x = Mk (None, "hello")
    let r =
        match x with
        | Mk (_, s) -> String.length s
    Console.writeln (Format.int r)
    0
'@ "5"

    # RT224a-b (Audit R25 P1-2): Signature transparent constrained type abbrev referencing same-signature abstract type!
    RT-PosNative "RT224a_SigTransparentConstrainedAbbrevWithAbstractStrExecBoth" @'
module RT224a
signature S =
    type Secret
    type Allowed<'T when 'T : (Secret | int)> = 'T
    val mk : unit -> Secret
    val eval<'T when 'T : (Secret | int)> : Allowed<'T> -> int
end
module M1 : S =
    type Secret = string
    type Allowed<'T when 'T : (Secret | int)> = 'T
    let mk () : Secret = "hello"
    let eval<'T when 'T : (Secret | int)> (x: Allowed<'T>) : int =
        match 'T with
        | Secret -> String.length x + 30
        | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    let s = M1.mk ()
    Console.writeln (Format.int (M1.eval s + M1.eval 7))
    0
'@ "42"

    RT-PosNative "RT224b_SigTransparentConstrainedAbbrevWidenedImplExecBoth" @'
module RT224b
signature S =
    type Secret
    type Allowed<'T when 'T : (Secret | int)> = 'T
    val mk : unit -> Secret
    val eval<'T when 'T : (Secret | int)> : Allowed<'T> -> int
end
module M1 : S =
    type Secret = int
    type Allowed<'T when 'T : (int)> = 'T
    let mk () : Secret = 35
    let eval<'T when 'T : (int)> (x: Allowed<'T>) : int =
        match 'T with
        | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    let s = M1.mk ()
    Console.writeln (Format.int (M1.eval s + M1.eval 7))
    0
'@ "42"
}
finally {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
}

Write-Host ""
Write-Host "Closed-Set Type-Match Red-Team Summary: $passed passed, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
