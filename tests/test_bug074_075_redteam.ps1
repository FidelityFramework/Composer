# Adversarial Red-Team Suite for BUG-074 & BUG-075
# Attacks every shallow-copy / element-escape / self-blit / loop-alloc / multi-CGU [<Literal>] edge case.
param(
    [string]$ClefExe = "C:\wk\ClefWorkspace-bug074-075\Composer\.artifacts\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_rt074_075_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

function Assert-Test {
    param([string]$Name, [scriptblock]$Body)
    try {
        $err = & $Body
        if ($null -eq $err -or $err -eq "") {
            Write-Host "  [PASS] $Name" -ForegroundColor Green
            $script:pass++
        } else {
            Write-Host "  [FAIL] $Name :: $err" -ForegroundColor Red
            $script:fail++
        }
    } catch {
        Write-Host "  [FAIL] $Name :: EXCEPTION $($_.Exception.Message)" -ForegroundColor Red
        $script:fail++
    }
}

function Emit-Mlir {
    param([string]$Tag, [string]$Src)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $out = (& $ClefExe compile $f --emit-ir --no-cache 2>&1) -join "`n"
    return @{ Exit = $LASTEXITCODE; Text = $out }
}

function Extract-FnMlir {
    param([string]$Mlir, [string]$FnName)
    $m = [regex]::Match($Mlir, "(?ms)^  func\.func\s+(?:private\s+)?@$FnName\b.*?^  \}")
    if (-not $m.Success) { return "" }
    return $m.Value
}

function Compile-And-Run-Parity {
    param([string]$Tag, [string]$Src, [string]$Expected)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $chkOut = (& $ClefExe compile $f --check-only --analysis --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "check-only failed: $chkOut" }
    if ($chkOut -match "[1-9]\d*\s+violated" -or $chkOut -notmatch "sat:\s*0") { return "analysis violated: $chkOut" }

    $exe = Join-Path $tmpDir "$Tag.exe"
    $cpuBuild = (& $ClefExe compile $f -o $exe --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "CPU compile failed: $cpuBuild" }
    $cpuOut = ((& $exe 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "CPU run exit=$LASTEXITCODE out=$cpuOut" }
    if ($cpuOut -ne $Expected) { return "CPU mismatch: expected '$Expected', got '$cpuOut'" }

    $mjs = Join-Path $tmpDir "$Tag.mjs"
    $jsBuild = (& $ClefExe compile $f --target jsir -o $mjs --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "JSIR compile failed: $jsBuild" }
    $jsOut = ((& node $mjs 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "JSIR run exit=$LASTEXITCODE out=$jsOut" }
    if ($jsOut -ne $Expected) { return "JSIR mismatch: expected '$Expected', got '$jsOut'" }
    return ""
}

function Compile-And-Run-Project-Parity {
    param([string]$Tag, [hashtable]$Files, [string[]]$Sources, [string]$Expected)
    $projDir = Join-Path $tmpDir $Tag
    New-Item -ItemType Directory -Path $projDir -Force | Out-Null
    foreach ($kv in $Files.GetEnumerator()) {
        $fp = Join-Path $projDir $kv.Key
        [System.IO.File]::WriteAllText($fp, $kv.Value, [System.Text.UTF8Encoding]::new($false))
    }
    $srcList = ($Sources | ForEach-Object { "`"$_`"" }) -join ", "
    $fidproj = Join-Path $projDir "$Tag.fidproj"
    $toml = @"
[package]
name = "$Tag"
version = "0.1.0"
kind = "exe"

[build]
sources = [$srcList]
"@
    [System.IO.File]::WriteAllText($fidproj, $toml, [System.Text.UTF8Encoding]::new($false))

    $chkOut = (& $ClefExe compile $fidproj --check-only --analysis --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "check-only failed: $chkOut" }
    if ($chkOut -match "[1-9]\d*\s+violated" -or $chkOut -notmatch "sat:\s*0") { return "analysis violated: $chkOut" }

    $exe = Join-Path $projDir "$Tag.exe"
    $cpuBuild = (& $ClefExe compile $fidproj -o $exe --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "CPU multi-CGU compile failed: $cpuBuild" }
    $cpuOut = ((& $exe 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "CPU run exit=$LASTEXITCODE out=$cpuOut" }
    if ($cpuOut -ne $Expected) { return "CPU mismatch: expected '$Expected', got '$cpuOut'" }

    $mjs = Join-Path $projDir "$Tag.mjs"
    $jsBuild = (& $ClefExe compile $fidproj --target jsir -o $mjs --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "JSIR compile failed: $jsBuild" }
    $jsOut = ((& node $mjs 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "JSIR run exit=$LASTEXITCODE out=$jsOut" }
    if ($jsOut -ne $Expected) { return "JSIR mismatch: expected '$Expected', got '$jsOut'" }
    return ""
}

Write-Host "=== BUG-074 & BUG-075 Adversarial Red-Team Suite using $ClefExe ==="

# RT01: User helpers returning xs.[i], storing xs.[i] in record, storing xs.[i] in array, plus dynamic string elements
Assert-Test "RT01_UserHelperIndexedElementEscape" {
    $src = @'
module Rt01

type PairBox = { A: string; B: string }

let takeFirst (xs: string array) : string =
    if xs.Length > 0 then xs.[0] else ""

let storeInRec (xs: string array) : PairBox =
    if xs.Length >= 2 then { A = xs.[0]; B = xs.[1] }
    else { A = ""; B = "" }

let storeInArr (xs: string array) (dst: string array) : unit =
    if xs.Length >= 2 && dst.Length >= 2 then
        dst.[0] <- xs.[0]
        dst.[1] <- xs.[1]

let run (n: int) : string =
    let s1 =
        let xs1 : string array = [ "Debug"; "Release" ]
        takeFirst xs1
    let box =
        let xs2 : string array = [ Format.int n; $"dyn-{Format.int (n + 1)}" ]
        storeInRec xs2
    let dst = Array.create 2 ""
    let _ =
        let xs3 : string array = [ "k0"; "k1" ]
        storeInArr xs3 dst
        0
    let clob : string array = [ "CLOB0"; "CLOB1"; "CLOB2"; "CLOB3"; "CLOB4"; "CLOB5" ]
    let _ = clob.Length
    $"{s1}|{box.A},{box.B}|{dst.[0]},{dst.[1]}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (run 42)
    0
'@
    Compile-And-Run-Parity "rt01" $src "Debug|42,dyn-43|k0,k1"
}

# RT02: Pre-existing array blit + self-blit (must NEVER double-free box slot!)
Assert-Test "RT02_PreexistingBlitAndSelfBlitNoDoubleFree" {
    $src = @'
module Rt02

let testBlit () : string =
    let dst = Array.create 6 "init"
    let _ =
        let xs1 : string array = [ "a1"; "a2"; "a3" ]
        Array.blit xs1 0 dst 1 3
        0
    // Self-blit on local non-escaping mutable StrArr: must re-box so slots never alias!
    let selfRes =
        let selfArr = Array.create 3 "s0"
        selfArr.[1] <- "s1"
        selfArr.[2] <- "s2"
        Array.blit selfArr 0 selfArr 1 1
        $"{selfArr.[0]},{selfArr.[1]},{selfArr.[2]}"
    // Allocate distinct boxed strings; a double-free in the free-list would alias u.[0] and u.[1]!
    let u = Array.create 4 "U"
    u.[0] <- "V0"
    u.[1] <- "V1"
    u.[2] <- "U2"
    u.[3] <- "U3"
    let clob : string array = [ "W0"; "W1"; "W2"; "W3" ]
    let _ = clob.Length
    $"{dst.[0]},{dst.[1]},{dst.[3]},{dst.[4]}|{selfRes}|{u.[0]},{u.[1]},{u.[2]},{u.[3]}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (testBlit ())
    0
'@
    Compile-And-Run-Parity "rt02" $src "init,a1,a3,init|s0,s0,s2|V0,V1,U2,U3"
}

# RT03: Loop-allocated string arrays with shallow copies + pure non-escaping loop stress (10k iters)
Assert-Test "RT03_LoopStringArraysAndCopiesStress" {
    $src = @'
module Rt03

let runLoop () : string =
    let saved = Array.create 4 ""
    let mutable i = 0
    while i < 200 do
        invariant (0 <= i && i <= 200)
        decreases (200 - i)
        let localPair : string array = [ $"k{Format.int i}"; $"v{Format.int i}" ]
        let cp = Array.copy localPair
        let tk = Array.take 1 localPair
        let sk = Array.skip 1 localPair
        let sl = Array.slice 0 1 localPair
        if i = 0 then saved.[0] <- $"{cp.[0]}/{tk.[0]}"
        if i = 1 then saved.[1] <- $"{cp.[1]}/{sk.[0]}"
        if i = 198 then saved.[2] <- $"{sl.[0]}/{sl.[1]}"
        if i = 199 then saved.[3] <- $"{tk.[0]}/{sk.[0]}"
        i <- i + 1
    let mutable sumLen = 0
    let mutable j = 0
    while j < 10000 do
        invariant (0 <= j && j <= 10000)
        decreases (10000 - j)
        let p : string array = [ "abc"; "de" ]
        sumLen <- sumLen + String.length p.[0] + String.length p.[1]
        j <- j + 1
    $"{saved.[0]}|{saved.[1]}|{saved.[2]}|{saved.[3]}|{Format.int sumLen}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (runLoop ())
    0
'@
    Compile-And-Run-Parity "rt03" $src "k0/k0|v1/v1|k198/v198|k199/v199|50000"
}

# RT04: Generic Array.copy / Array.blit / Array.take over strings, ints, and heap records
Assert-Test "RT04_GenericShallowCopiesOverStringsIntsRecords" {
    $src = @'
module Rt04

type TagRec = { Name: string; Code: int }

let genCopy<'T> (xs: 'T array) : 'T array = Array.copy xs

let genBlit<'T> (src: 'T array) (dst: 'T array) (n: int) : unit =
    require (n >= 0 && n <= src.Length && n <= dst.Length)
    Array.blit src 0 dst 0 n

let run () : string =
    let sOut =
        let sIn : string array = [ "g0"; "g1" ]
        genCopy sIn
    let sBlit = Array.create 2 ""
    let _ =
        let sIn2 : string array = [ "b0"; "b1" ]
        genBlit sIn2 sBlit 2
        0
    let iOut =
        let iIn : int array = [ 10; 20; 30 ]
        genCopy iIn
    let rOut =
        let rIn : TagRec array = [ { Name = "r0"; Code = 7 }; { Name = "r1"; Code = 9 } ]
        genCopy rIn
    let clob : string array = [ "X0"; "X1"; "X2"; "X3" ]
    let _ = clob.Length
    $"{sOut.[0]},{sOut.[1]}|{sBlit.[0]},{sBlit.[1]}|{Format.int (iOut.[0] + iOut.[2])}|{rOut.[0].Name}:{Format.int rOut.[1].Code}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (run ())
    0
'@
    Compile-And-Run-Parity "rt04" $src "g0,g1|b0,b1|40|r0:9"
}

# RT05: 3-hop callee chain shallow copy + anonymous rvalue direct arg
Assert-Test "RT05_MultiHopCalleeChainAndRvalueArg" {
    $src = @'
module Rt05

let hop3 (xs: string array) : string array = Array.take 2 xs
let hop2 (xs: string array) : string array = hop3 xs
let hop1 (xs: string array) : string array = hop2 xs

let run () : string =
    let a =
        let localA : string array = [ "h0"; "h1"; "h2" ]
        hop1 localA
    let b = hop1 [ "r0"; "r1"; "r2" ]
    let clob : string array = [ "Z0"; "Z1"; "Z2"; "Z3"; "Z4"; "Z5" ]
    let _ = clob.Length
    $"{a.[0]},{a.[1]}|{b.[0]},{b.[1]}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (run ())
    0
'@
    Compile-And-Run-Parity "rt05" $src "h0,h1|r0,r1"
}

# RT06: Multi-CGU 3-file [<Literal>] strings in EVERY AST context (if, match, when guard, while, for, record, record update, array, lambda, escaping closure, zero-arg binding, concat, interp, Console.writeln)
Assert-Test "RT06_MultiCguLiteralStringAllContexts" {
    $f1 = @'
module Consts

let [<Literal>] TOP_OK = "OK"
let [<Literal>] TOP_EMPTY = ""
let [<Literal>] TOP_ESC = "a\tb"

module Icons =
    let [<Literal>] PASS = "[P]"
    let [<Literal>] FAIL = "[F]"
    let [<Literal>] SEP = "/"
'@
    $f2 = @'
module Worker

open Consts

type Status = { Tag: string; Extra: string }

let cachedTop : string = TOP_OK
let cachedQual : string = Icons.PASS

let makePrefixer (ok: bool) : string -> string =
    fun (s: string) ->
        if ok then $"{Icons.PASS}{s}" else $"{Icons.FAIL}{s}"

let classify (x: string) : string =
    match x with
    | s when s = TOP_OK -> Icons.PASS
    | s when s = Icons.FAIL -> TOP_OK
    | _ -> Icons.SEP

let exerciseAll () : string =
    let r0 = { Tag = TOP_OK; Extra = TOP_EMPTY }
    let r1 = { r0 with Extra = Icons.SEP }
    let arr : string array = [ TOP_OK; Icons.PASS; Icons.FAIL ]
    let mapped = Array.map (fun (s: string) -> s + Icons.SEP) arr
    let pfx = makePrefixer true
    let mutable loopAcc = TOP_EMPTY
    let mutable k = 0
    while k < 2 do
        invariant (0 <= k && k <= 2)
        decreases (2 - k)
        loopAcc <- loopAcc + Icons.PASS
        k <- k + 1
    let c1 = classify TOP_OK
    let c2 = classify Icons.FAIL
    let escOk = String.length TOP_ESC = 3
    $"{cachedTop}|{cachedQual}|{r1.Tag}{r1.Extra}|{mapped.[0]}{mapped.[2]}|{pfx TOP_OK}|{loopAcc}|{c1},{c2}|{if escOk then TOP_OK else Icons.FAIL}"
'@
    $f3 = @'
module Entry

open Consts
open Worker

[<EntryPoint>]
let main (_argv: string array) : int =
    let res = exerciseAll ()
    Console.writeln $"{Icons.PASS}{res}"
    0
'@
    Compile-And-Run-Project-Parity "rt06" @{ "Consts.clef" = $f1; "Worker.clef" = $f2; "Entry.clef" = $f3 } @("Consts.clef", "Worker.clef", "Entry.clef") "[P]OK|[P]|OK/|OK/[F]/|[P]OK|[P][P]|[P],OK|OK"
}

# RT07: Multi-CGU module-qualified non-string [<Literal>]s (int, float, neg float, bool, char) + ProofKernel contracts!
Assert-Test "RT07_MultiCguModQualifiedNonStringLiteralsAndContracts" {
    $f1 = @'
module Limits

module Cfg =
    let [<Literal>] MAX_N = 100
    let [<Literal>] PI = 3.5
    let [<Literal>] NEG_EPS = -0.5
    let [<Literal>] ENABLED = true
    let [<Literal>] CH_A = 'A'
'@
    $f2 = @'
module Checker

let clampToMax (x: int) : int =
    require (x >= 0)
    ensure fun r -> r >= 0 && r <= Cfg.MAX_N
    if x > Cfg.MAX_N then Cfg.MAX_N else x

[<EntryPoint>]
let main (_argv: string array) : int =
    let v = clampToMax 150
    let f = Cfg.PI + Cfg.NEG_EPS
    let b = if Cfg.ENABLED then 1 else 0
    let c = int Cfg.CH_A
    Console.writeln $"{Format.int v}|{Format.float f}|{Format.int b}|{Format.int c}"
    0
'@
    Compile-And-Run-Project-Parity "rt07" @{ "Limits.clef" = $f1; "Checker.clef" = $f2 } @("Limits.clef", "Checker.clef") "100|3|1|65"
}

# RT08: Codegen invariants — Array.blit on int array STILL uses SIMD vector.load/store, and non-escaping StrArr STILL uses memref.alloca + @__phg_free_box_ref
Assert-Test "RT08_SimdBlitAndBoxReclamationPreserved" {
    $src = @'
module Rt08

let blitInts (src: int array) (dst: int array) (n: int) : unit =
    require (n >= 0 && n <= src.Length && n <= dst.Length)
    Array.blit src 0 dst 0 n

let copyStrs (xs: string array) : string array = Array.copy xs

let work () : int =
    let r =
        let tmp : string array = [ "Debug"; "Release" ]
        copyStrs tmp
    let pair : string array = [ "hello"; "world" ]
    String.length r.[0] + String.length pair.[0] + String.length pair.[1]

[<EntryPoint>]
let main (_argv: string array) : int =
    let a : int array = [ 1; 2; 3; 4; 5; 6; 7; 8 ]
    let b : int array = Array.zeroCreate 8
    blitInts a b 8
    Console.writeln $"{Format.int (b.[0] + b.[7])}|{Format.int (work ())}"
    0
'@
    $r = Emit-Mlir "rt08" $src
    if ($r.Exit -ne 0) { return "emit-ir failed: $($r.Text)" }
    $blitIr = Extract-FnMlir $r.Text "clef_blitInts"
    if ($blitIr -notmatch 'vector\.load' -or $blitIr -notmatch 'vector\.store') {
        return "SIMD regression: clef_blitInts lost vector.load/vector.store on int array!"
    }
    $workIr = Extract-FnMlir $r.Text "clef_work"
    $freeCnt = ([regex]::Matches($workIr, '@__phg_free_box_ref')).Count
    if ($freeCnt -lt 4) {
        return "BUG-073 regression: clef_work expected >= 4 @__phg_free_box_ref calls (2 for tmp + 2 for pair), got $freeCnt"
    }
    Compile-And-Run-Parity "rt08_run" $src "9|15"
}

# RT09: View<string>, ReadOnlyView<string>, and 2D string array array shallow copies + blit
Assert-Test "RT09_ViewRoViewAnd2DStrArrShallowCopy" {
    $src = @'
module Rt09

let run () : string =
    let src : string array = [ "v0"; "v1"; "v2"; "v3" ]
    let ro : ReadOnlyView<string> = View.asReadOnly src
    let cRo = Array.copy ro
    let tRo = Array.take 2 ro
    let sRo = Array.slice 1 2 ro
    let dst = Array.create 2 ""
    Array.blit ro 1 dst 0 2
    let mat : string array array = [ [ "m00"; "m01" ]; [ "m10"; "m11" ] ]
    let matCp = Array.copy mat
    let clob : string array = [ "K0"; "K1"; "K2"; "K3"; "K4"; "K5" ]
    let _ = clob.Length
    $"{cRo.[0]},{cRo.[3]}|{tRo.[0]},{tRo.[1]}|{sRo.[0]},{sRo.[1]}|{dst.[0]},{dst.[1]}|{matCp.[0].[1]},{matCp.[1].[0]}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (run ())
    0
'@
    Compile-And-Run-Parity "rt09" $src "v0,v3|v0,v1|v1,v2|v1,v2|m01,m10"
}

# RT10: Multi-CGU [<Literal>] string inside `for` loops and array comprehensions (`NodeKind.ArrComp`)
Assert-Test "RT10_MultiCguForAndArrCompLiteralStrings" {
    $f1 = @'
module Tags
let [<Literal>] PREFIX = "T:"
module Sub =
    let [<Literal>] SUFFIX = "!"
'@
    $f2 = @'
module CompMod
open Tags

let makeTags () : string array =
    [ for i in 0 .. 2 -> $"{PREFIX}{Format.int i}{Sub.SUFFIX}" ]

let joinAll (xs: string array) : string =
    let mutable acc = ""
    for x in xs do
        acc <- acc + x + Sub.SUFFIX
    acc
'@
    $f3 = @'
module MainMod
open Tags
open CompMod

[<EntryPoint>]
let main (_argv: string array) : int =
    let ts = makeTags ()
    let j = joinAll ts
    Console.writeln $"{PREFIX}{j}"
    0
'@
    Compile-And-Run-Project-Parity "rt10" @{ "Tags.clef" = $f1; "CompMod.clef" = $f2; "MainMod.clef" = $f3 } @("Tags.clef", "CompMod.clef", "MainMod.clef") "T:T:0!!T:1!!T:2!!"
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "BUG-074 & BUG-075 Red-Team Summary: passed=$($script:pass), failed=$($script:fail) (total=$($script:pass + $script:fail))"
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
