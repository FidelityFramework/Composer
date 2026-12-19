param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_genC_e2e_" + [guid]::NewGuid().ToString("N"))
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
    # GENC_01: Generic functions `id<'T>`, `swap<'A,'B>`, `unbox<'T>` monomorphized at int, float, string, Box<T>
    Test-NativeJsirAndProof "GENC_01_id_swap_unbox" @"
module GenC01

type Box<'T> = { Value: 'T }
type Pair<'A, 'B> = { First: 'A; Second: 'B }

let id<'T> (x: 'T) : 'T = x

let swap<'A, 'B> (p: Pair<'A, 'B>) : Pair<'B, 'A> =
    { First = p.Second; Second = p.First }

let unboxVal (b: Box<'T>) : 'T = b.Value

[<EntryPoint>]
let main (_: string array) : int =
    let a = id 10
    let b = id "hello"
    let c = id 4.5
    let p : Pair<int, string> = { First = 7; Second = "clef" }
    let sp = swap p
    let bx : Box<int> = { Value = 20 }
    Console.writeln (Format.int (a + b.Length + int c + sp.First.Length + sp.Second + unboxVal bx))
    0
"@ "50" 0

    # GENC_02: Higher-order polymorphic array `mapArr` & `foldArr` with closures!
    Test-NativeJsirAndProof "GENC_02_hof_mapArr_foldArr" @"
module GenC02

let mapArr (f: 'A -> 'B) (xs: 'A array) : 'B array =
    let n = xs.Length
    let out : 'B array = Array.zeroCreate n
    let mutable i = 0
    while i < n do
        out.[i] <- f xs.[i]
        i <- i + 1
    out

let foldArr (f: 'S -> 'A -> 'S) (init: 'S) (xs: 'A array) : 'S =
    let mutable acc = init
    let mutable i = 0
    while i < xs.Length do
        acc <- f acc xs.[i]
        i <- i + 1
    acc

[<EntryPoint>]
let main (_: string array) : int =
    let xs : int array = [| 1; 2; 3; 4 |]
    let doubled = mapArr (fun (x: int) -> x * 2) xs
    let s1 = foldArr (fun (a: int) (b: int) -> a + b) 0 doubled
    let words : string array = [| "ab"; "cde"; "f" |]
    let lens = mapArr (fun (w: string) -> w.Length) words
    let s2 = foldArr (fun (a: int) (b: int) -> a + b) 0 lens
    Console.writeln (Format.int (s1 * 10 + s2))
    0
"@ "206" 0

    # GENC_03: Recursive generic functions `listLen`, `listMap`, `append` on polymorphic `List<'T>`!
    Test-NativeJsirAndProof "GENC_03_recursive_generic_list_ops" @"
module GenC03

type List<'T> =
    | Empty
    | Cons of 'T * List<'T>

let rec listLen (xs: List<'T>) : int =
    match xs with
    | Empty -> 0
    | Cons (_, t) -> 1 + listLen t

let rec append (xs: List<'T>) (ys: List<'T>) : List<'T> =
    decreases xs
    match xs with
    | Empty -> ys
    | Cons (h, t) -> Cons (h, append t ys)

let rec listMap (f: 'A -> 'B) (xs: List<'A>) : List<'B> =
    match xs with
    | Empty -> Empty
    | Cons (h, t) -> Cons (f h, listMap f t)

[<EntryPoint>]
let main (_: string array) : int =
    let a : List<int> = Cons (1, Cons (2, Empty))
    let b : List<int> = Cons (3, Empty)
    let ab = append a b
    let strs : List<string> = Cons ("hi", Cons ("clef", Empty))
    let lens = listMap (fun (s: string) -> s.Length) strs
    Console.writeln (Format.int (listLen ab * 10 + listLen strs + listLen lens))
    0
"@ "34" 0

    # GENC_04: Explicit type arguments `id<int> 7` + generic calling generic (`twice`)!
    Test-NativeJsirAndProof "GENC_04_explicit_targs_and_generic_calling_generic" @"
module GenC04

let id<'T> (x: 'T) : 'T = x

let twice<'T> (f: 'T -> 'T) (x: 'T) : 'T =
    id<'T> (f (f x))

[<EntryPoint>]
let main (_: string array) : int =
    let r1 = twice (fun (n: int) -> n + 3) 10
    let r2 = id<int> 26
    Console.writeln (Format.int (r1 + r2))
    0
"@ "42" 0

    # GENC_P1: FLAGSHIP SPEC EXAMPLE — Polymorphic `prove rec appendAssociative` on `List<'T>`!
    Test-NativeJsirAndProof "GENC_P1_flagship_polymorphic_appendAssociative" @"
module GenCP1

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

[<EntryPoint>]
let main (_: string array) : int =
    let xs : List<int> = Cons (1, Empty)
    let ys : List<int> = Cons (2, Empty)
    let zs : List<int> = Cons (3, Empty)
    let r = append (append xs ys) zs
    match r with
    | Cons (h, _) -> Console.writeln (Format.int h)
    | Empty -> Console.writeln "0"
    0
"@ "1" 3

    # GENC_P2: Negative — Uninstantiated generic `prove` lemma with refuted `prove (1 = 2)` MUST REJECT (CCS8482, ZERO BYPASS!)
    Test-Reject "GENC_P2_uninstantiated_generic_prove_refuted" @"
module GenCP2

prove badPoly<'T> (x: 'T) =
    prove (1 = 2)

[<EntryPoint>]
let main (_: string array) : int =
    0
"@ "CCS8482"

    # GENC_P3: Negative — Uninstantiated recursive generic `prove rec` without `decreases` MUST REJECT (CCS8486, ZERO BYPASS!)
    Test-Reject "GENC_P3_uninstantiated_generic_prove_rec_no_decreases" @"
module GenCP3

type List<'T> =
    | Empty
    | Cons of 'T * List<'T>

prove rec badLoop (xs: List<'T>) =
    match xs with
    | Empty -> prove (1 = 1)
    | Cons (_, t) -> prove (badLoop t)

[<EntryPoint>]
let main (_: string array) : int =
    0
"@ "CCS8486"

    # GENC_P4: Negative — Generic function `getAt<'T>` called with out-of-bounds index MUST REJECT (CCS8482!)
    Test-Reject "GENC_P4_generic_fn_require_violation" @"
module GenCP4

let getAt (xs: 'T array) (i: int) : 'T =
    require (i >= 0 && i < xs.Length)
    xs.[i]

[<EntryPoint>]
let main (_: string array) : int =
    let fs : float array = [| 1.0; 2.0 |]
    Console.writeln (Format.int (int (getAt fs 5)))
    0
"@ "CCS8482"

    # GENC_P5: Negative — T4 `Trace.ensureSameBranches` catches secret-dependent branch inside monomorphized generic helper!
    Test-Reject "GENC_P5_t4_generic_helper_secret_branch" @"
module GenCP5

let pick<'T> (cond: int) (a: 'T) (b: 'T) : 'T =
    if cond > 0 then a else b

let leaky (pub: int) (sec: int) : int =
    pick sec pub (pub + 1)

prove leaky_generic_ct (pub: int) (s1: int) (s2: int) =
    Trace.ensureSameBranches (Trace.of (leaky pub s1), Trace.of (leaky pub s2))

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (leaky 5 1))
    0
"@ "CCS8482"

    Write-Host "========================================"
    Write-Host "Phase C Generic Functions & Polymorphic Proofs E2E: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
