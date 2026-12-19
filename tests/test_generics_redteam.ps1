param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_gen_rt_" + [guid]::NewGuid().ToString("N"))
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

function Test-Accept([string]$Name, [string]$Code, [string]$ExpectedOut) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $irFile  = Join-Path $tmp "$Name.mlir"
    $jsirFile = Join-Path $tmp "$Name.jsir.mlir"
    Set-Content -Path $srcFile -NoNewline -Value $Code

    $rIr = Run-Proc $ClefExe @("compile", $srcFile, "--emit-ir", "-o", $irFile)
    if ($rIr.ExitCode -ne 0) { Assert-Check $Name $false "emit-ir failed: $($rIr.Stderr)"; return }
    $irText = Get-Content -Path $irFile -Raw
    if ($irText -match "unrealized_conversion_cast") { Assert-Check $Name $false "forbidden unrealized_conversion_cast"; return }

    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) { Assert-Check $Name $false "native compile failed: $($rBin.Stderr)"; return }
    $rRun = Run-Proc $exeFile @()
    $actual = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $actual -ne $ExpectedOut) { Assert-Check $Name $false "expected='$ExpectedOut' got='$actual'"; return }

    $moduleFile = Join-Path $tmp "$Name.module.clef"
    Set-Content -LiteralPath $moduleFile -NoNewline -Value $Code.Replace('[<EntryPoint>]', '')
    $rJs = Run-Proc $ClefExe @("compile", $moduleFile, "--target", "jsir", "--emit-ir", "-o", $jsirFile)
    if ($rJs.ExitCode -ne 0) { Assert-Check $Name $false "jsir failed: $($rJs.Stderr)"; return }
    Assert-Check $Name $true ""
}

function Test-Reject([string]$Name, [string]$Code, [string]$ExpectedRegex) {
    $srcFile = Join-Path $tmp "$Name.clef"
    Set-Content -Path $srcFile -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) { Assert-Check $Name $false "expected rejection ($ExpectedRegex), but compilation SUCCEEDED (BYPASS!)"; return }
    if ($combined -notmatch $ExpectedRegex) { Assert-Check $Name $false "expected '$ExpectedRegex', got: $combined"; return }
    Assert-Check $Name $true ""
}

try {
    # RT_01: Deep nested container composition Box<List<Pair<int, Option<string>>>> + Option<Box<float>> array
    Test-Accept "RT_01_deep_nested_container_composition" @"
module Rt01

type Box<'T> = { Value: 'T }
type Pair<'A, 'B> = { First: 'A; Second: 'B }
type List<'T> =
    | Empty
    | Cons of 'T * List<'T>

let unbox<'T> (b: Box<'T>) : 'T = b.Value

let rec scoreList (xs: List<Pair<int, Option<string>>>) : int =
    match xs with
    | Empty -> 0
    | Cons (p, t) ->
        let sl =
            match p.Second with
            | Some s -> s.Length
            | None -> 0
        p.First + sl + scoreList t

[<EntryPoint>]
let main (_: string array) : int =
    let xs : List<Pair<int, Option<string>>> =
        Cons ({ First = 10; Second = Some "abc" }, Cons ({ First = 20; Second = None }, Empty))
    let bx : Box<List<Pair<int, Option<string>>>> = { Value = xs }
    let arr : Option<Box<float>> array = [| Some { Value = 5.5 }; None; Some { Value = 3.5 } |]
    let a0 = match arr.[0] with | Some b -> int b.Value | None -> 0
    let a2 = match arr.[2] with | Some b -> int b.Value | None -> 0
    Console.writeln (Format.int (scoreList (unbox bx) + a0 + a2))
    0
"@ "41"

    # RT_02: Mutated appendAssociative (false swapped zs/ys!) MUST REJECT!
    Test-Reject "RT_02_mutated_appendAssociative_must_reject" @"
module Rt02

type List<'T> =
    | Empty
    | Cons of 'T * List<'T>

let rec append (xs: List<'T>) (ys: List<'T>) : List<'T> =
    decreases xs
    match xs with
    | Empty -> ys
    | Cons (h, t) -> Cons (h, append t ys)

prove rec badAssoc (xs: List<'T>) (ys: List<'T>) (zs: List<'T>) =
    decreases xs
    ensure (append (append xs ys) zs = append xs (append zs ys))
    match xs with
    | Empty ->
        prove (append (append Empty ys) zs = append Empty (append zs ys))
    | Cons (h, t) ->
        prove (badAssoc t ys zs)

[<EntryPoint>]
let main (_: string array) : int = 0
"@ "CCS848[23]"

    # RT_03: Uninstantiated generic `let` function containing `prove (1 = 2)` MUST REJECT (CCS8482, ZERO BYPASS!)
    Test-Reject "RT_03_uninstantiated_generic_let_refuted_prove" @"
module Rt03

let unusedGeneric<'T> (x: 'T) : 'T =
    prove (1 = 2)
    x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln "hi"
    0
"@ "CCS8482"

    # RT_04: Foreign JsValue smuggled through generic `id<'T>` into `int` MUST REJECT (CCS8092!)
    Test-Reject "RT_04_foreign_jsval_smuggle_via_generic_id" @"
module Rt04

let id<'T> (x: 'T) : 'T = x

let bad (v: JsValue) : int = id v

[<EntryPoint>]
let main (_: string array) : int = 0
"@ "CCS8092"

    # RT_05: Foreign JsValue smuggled via generic `makeBox<'T>` into `Box<int>` MUST REJECT (CCS8092!)
    Test-Reject "RT_05_foreign_jsval_smuggle_via_generic_box" @"
module Rt05

type Box<'T> = { Value: 'T }

let makeBox<'T> (x: 'T) : Box<'T> = { Value = x }

let bad (v: JsValue) : Box<int> = makeBox v

[<EntryPoint>]
let main (_: string array) : int = 0
"@ "CCS8092"

    # RT_06: Generic function containing a nested `let rec loop` with verified require/decreases/ensure + OB_ARR_BOUNDS discharge!
    Test-Accept "RT_06_generic_fn_with_verified_nested_rec_loop" @"
module Rt06

let countMatching (pred: 'T -> bool) (xs: 'T array) : int =
    let n = xs.Length
    let rec loop (acc: int) (i: int) : int =
        require (i >= 0 && i <= n && acc >= 0)
        decreases (n - i)
        ensure fun r -> r >= 0
        if i >= n then acc
        else
            let nextAcc = if pred xs.[i] then acc + 1 else acc
            loop nextAcc (i + 1)
    loop 0 0

[<EntryPoint>]
let main (_: string array) : int =
    let xs : int array = [| 1; 4; 2; 8; 3 |]
    let words : string array = [| "a"; "hello"; "ok"; "world" |]
    let c1 = countMatching (fun (x: int) -> x > 3) xs
    let c2 = countMatching (fun (s: string) -> s.Length >= 4) words
    Console.writeln (Format.int (c1 * 10 + c2))
    0
"@ "22"

    # RT_07: Stale mutable capture inside a closure inside a generic function MUST REJECT (CCS8483!)
    Test-Reject "RT_07_stale_mut_capture_inside_generic_fn" @"
module Rt07

let apply (f: int -> int) (x: int) : int = f x

let badGen<'T> (x: 'T) : int =
    let mutable m = 5
    let f =
        fun (y: int) ->
            prove (m = 5)
            y + m
    m <- 9
    apply f 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (badGen "hi"))
    0
"@ "CCS8483"

    # RT_08: Concrete lemma instantiation of polymorphic `appendAssociative` on BOTH `List<int>` AND `List<string>`!
    Test-Accept "RT_08_concrete_poly_lemma_instantiation_multi_type" @"
module Rt08

type List<'T> =
    | Empty
    | Cons of 'T * List<'T>

let rec append (xs: List<'T>) (ys: List<'T>) : List<'T> =
    decreases xs
    match xs with
    | Empty -> ys
    | Cons (h, t) -> Cons (h, append t ys)

prove rec appendAssociative (xs: List<'T>) (ys: List<'T>) (zs: List<'T>) =
    decreases xs
    ensure (append (append xs ys) zs = append xs (append ys zs))
    match xs with
    | Empty ->
        prove (append (append Empty ys) zs = append Empty (append ys zs))
    | Cons (h, t) ->
        prove (appendAssociative t ys zs)
        prove (append (append (Cons (h, t)) ys) zs = append (Cons (h, t)) (append ys zs))

prove use_on_ints (a: List<int>) (b: List<int>) (c: List<int>) =
    prove (appendAssociative a b c)
    prove (append (append a b) c = append a (append b c))

prove use_on_strs (a: List<string>) (b: List<string>) (c: List<string>) =
    prove (appendAssociative a b c)
    prove (append (append a b) c = append a (append b c))

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln "proved"
    0
"@ "proved"

    # RT_09: Complex `<` and `>` comparisons MUST NOT mis-parse as explicit `<T>` type args!
    Test-Accept "RT_09_lt_gt_comparisons_unambiguous" @"
module Rt09

let checkCmp (a: int) (b: int) (c: int) (d: int) : int =
    let x = if a < b && c > d then 1 else 0
    let y = if a < b || c > d then 10 else 0
    let z = if (a < b) = (c > d) then 100 else 0
    x + y + z

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (checkCmp 1 2 5 3))
    0
"@ "111"

    # RT_10: Array mutation inside contract inside generic function MUST REJECT (CCS8480!)
    Test-Reject "RT_10_impure_contract_in_generic_fn" @"
module Rt10

let badGen (xs: 'T array) (v: 'T) : int =
    require (xs.Length > 0 && (xs.[0] <- v; true))
    xs.Length

[<EntryPoint>]
let main (_: string array) : int =
    let xs = [| 1; 2 |]
    Console.writeln (Format.int (badGen xs 3))
    0
"@ "CCS8480"

    # RT_11: Uninstantiated generic function with violated static array bounds MUST REJECT (CCS8350!)
    Test-Reject "RT_11_uninstantiated_generic_fn_static_oob" @"
module Rt11

let unusedOob<'T> (x: 'T) : 'T =
    let arr : 'T array = [| x; x |]
    arr.[5]

[<EntryPoint>]
let main (_: string array) : int =
    0
"@ "CCS8350"

    # RT_12: Pathological polymorphic recursion MUST terminate cleanly without hang or crash (depth cap!)
    $rt12File = Join-Path $tmp "RT_12_poly_rec_cap.clef"
    Set-Content -Path $rt12File -NoNewline -Value @"
module Rt12

type Box<'T> = { Value: 'T }

let rec blowup (n: int) (x: 'T) : int =
    if n <= 0 then 0
    else blowup (n - 1) { Value = x }

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (blowup 3 1))
    0
"@
    $r12 = Run-Proc $ClefExe @("compile", $rt12File, "--check-only")
    Assert-Check "RT_12_poly_rec_depth_cap_terminates" ($r12.ExitCode -eq 0 -or $r12.ExitCode -eq 1) "unexpected crash/timeout rc=$($r12.ExitCode)"

    # RT_13: T4 Trace.ensureSameBranches across nested local fn -> monomorphized generic helper MUST REJECT (CCS8482!)
    Test-Reject "RT_13_t4_nested_calling_generic_secret_branch" @"
module Rt13

let choose<'T> (flag: int) (a: 'T) (b: 'T) : 'T =
    if flag > 0 then a else b

let leakyCombo (pub: int) (sec: int) : int =
    let step (v: int) : int =
        choose v pub (pub + 7)
    step sec

prove combo_ct (pub: int) (s1: int) (s2: int) =
    Trace.ensureSameBranches (Trace.of (leakyCombo pub s1), Trace.of (leakyCombo pub s2))

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (leakyCombo 10 1))
    0
"@ "CCS8482"

    # RT_14: Mutable generic record field mutation havoc (`c.Val <- 99` refutes stale `c.Val = 1` with CCS8482!)
    Test-Reject "RT_14_mutable_generic_record_field_havoc" @"
module Rt14

type Cell<'T> = { mutable Val: 'T }

let test () : int =
    let c : Cell<int> = { Val = 1 }
    c.Val <- 99
    prove (c.Val = 1)
    c.Val

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (test ()))
    0
"@ "CCS8482"

    # RT_15: Behavioral subtyping inside generic function: escaping closure with unchecked `require` MUST REJECT (CCS8483!)
    Test-Reject "RT_15_generic_fn_escaping_require_closure_reject" @"
module Rt15

let makeDiv<'T> (tag: 'T) : (int -> int) =
    fun (x: int) ->
        require (x > 0)
        100 / x

[<EntryPoint>]
let main (_: string array) : int =
    let f = makeDiv "ok"
    Console.writeln (Format.int (f 4))
    0
"@ "CCS8483"

    # RT_16: Zero template-symbol leaks, zero erased-lemma MLIR symbols, zero unrealized_conversion_cast!
    $rt16File = Join-Path $tmp "RT_16_zero_template_and_erased_leaks.clef"
    $rt16Ir   = Join-Path $tmp "RT_16_zero_template_and_erased_leaks.mlir"
    $rt16Exe  = Join-Path $tmp "RT_16_zero_template_and_erased_leaks.exe"
    Set-Content -Path $rt16File -NoNewline -Value @"
module Rt16

type List<'T> =
    | Empty
    | Cons of 'T * List<'T>

let id<'T> (x: 'T) : 'T = x

let rec append (xs: List<'T>) (ys: List<'T>) : List<'T> =
    decreases xs
    match xs with
    | Empty -> ys
    | Cons (h, t) -> Cons (h, append t ys)

prove rec appendAssociative (xs: List<'T>) (ys: List<'T>) (zs: List<'T>) =
    decreases xs
    ensure (append (append xs ys) zs = append xs (append ys zs))
    match xs with
    | Empty -> prove (append (append Empty ys) zs = append Empty (append ys zs))
    | Cons (h, t) ->
        prove (appendAssociative t ys zs)
        prove (append (append (Cons (h, t)) ys) zs = append (Cons (h, t)) (append ys zs))

[<EntryPoint>]
let main (_: string array) : int =
    let a : List<int> = Cons (id 10, Empty)
    let b : List<int> = Cons (id 32, Empty)
    let ab = append a b
    let s : List<string> = append (Cons (id "ab", Empty)) (Cons (id "c", Empty))
    let v1 = match ab with | Cons (h, Cons (h2, _)) -> h + h2 | _ -> 0
    let v2 = match s with | Cons (h, _) -> h.Length | _ -> 0
    Console.writeln (Format.int (v1 + v2))
    0
"@
    $r16Ir = Run-Proc $ClefExe @("compile", $rt16File, "--emit-ir", "-o", $rt16Ir)
    $r16Bin = Run-Proc $ClefExe @("compile", $rt16File, "-o", $rt16Exe)
    $r16Run = if ($r16Bin.ExitCode -eq 0) { Run-Proc $rt16Exe @() } else { [pscustomobject]@{ ExitCode = 1; Stdout = "" } }
    $ir16 = if (Test-Path $rt16Ir) { Get-Content -Path $rt16Ir -Raw } else { "" }
    $ok16 = ($r16Ir.ExitCode -eq 0) -and ($r16Bin.ExitCode -eq 0) -and ($r16Run.Stdout.Trim() -eq "44") `
            -and ($ir16 -notmatch "unrealized_conversion_cast") `
            -and ($ir16 -notmatch "@clef_id\(") `
            -and ($ir16 -notmatch "@clef_append\(") `
            -and ($ir16 -notmatch "appendAssociative")
    Assert-Check "RT_16_zero_template_and_erased_leaks" $ok16 "rcIr=$($r16Ir.ExitCode) rcBin=$($r16Bin.ExitCode) out='$($r16Run.Stdout.Trim())'"

    Write-Host "========================================"
    Write-Host "Phase D Generics Red-Team Suite: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
