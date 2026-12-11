# Locked Red-to-Green Test Suite for BUG-074 & BUG-075
# BUG-074: Use-after-free on shallow-copied string array / boxed-ref array rvalue box handles
# BUG-075: Missing @str_N memref.global declaration in multi-CGU builds for [<Literal>] string constants
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_bug074_075_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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
    param([string]$Tag, [string]$Src, [string[]]$ExtraArgs = @())
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $out = (& $ClefExe compile $f --emit-ir --no-cache @ExtraArgs 2>&1) -join "`n"
    return @{ Exit = $LASTEXITCODE; Text = $out; Path = $f }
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

Write-Host "=== BUG-074 & BUG-075 R2G Suite using $ClefExe ==="

# 1. BUG074a: Exact Clef.CommandLine option CE pattern (Array.copy on non-escaping string array literal followed by alias/defaultVal)
Assert-Test "BUG074a_OptionCeArrayCopyBoxUaf" {
    $src = @'
module TestBug074a

type Opt = {
    Name: string
    Choices: string array
    Aliases: string array
    DefaultVal: string
    IgnoreCase: bool
}

type OptAcc = { mutable Val: Opt }

let makeOpt (name: string) : Opt =
    { Name = name; Choices = []; Aliases = []; DefaultVal = ""; IgnoreCase = false }

let withChoices (items: string array) (ic: bool) (o: Opt) : Opt =
    { o with Choices = Array.copy items; IgnoreCase = ic }

let withAlias (a: string) (o: Opt) : Opt =
    let n = o.Aliases.Length
    let dst = Array.create (n + 1) a
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        decreases (n - i)
        dst.[i] <- o.Aliases.[i]
        i <- i + 1
    { o with Aliases = dst }

let withDefault (v: string) (o: Opt) : Opt =
    { o with DefaultVal = v }

[<CeBuilder; CeFlatYield>]
module opt =
    let Init (name: string) : OptAcc = { Val = makeOpt name }

    [<CustomOperation("choices")>]
    let setChoices (acc: OptAcc) (items: string array) (ic: bool) : unit =
        acc.Val <- withChoices items ic acc.Val

    [<CustomOperation("alias")>]
    let setAlias (acc: OptAcc) (a: string) : unit =
        acc.Val <- withAlias a acc.Val

    [<CustomOperation("defaultVal")>]
    let setDefault (acc: OptAcc) (v: string) : unit =
        acc.Val <- withDefault v acc.Val

    let Run (acc: OptAcc) : Opt = acc.Val

let buildCfgOpt () : Opt =
    opt "--configuration" {
        choices [ "Debug"; "Release" ] true
        alias "-c"
        defaultVal "Release"
    }

let clobberBoxSlots () : string array =
    [ "CLOBBER_0"; "CLOBBER_1"; "CLOBBER_2"; "CLOBBER_3" ]

[<EntryPoint>]
let main (_argv: string array) : int =
    let o = buildCfgOpt ()
    let _clob = clobberBoxSlots ()
    Console.writeln $"{o.Name}|{o.Choices.[0]},{o.Choices.[1]}|{o.Aliases.[0]}|{o.DefaultVal}"
    0
'@
    Compile-And-Run-Parity "bug074a" $src "--configuration|Debug,Release|-c|Release"
}

# 2. BUG074b: Array.blit, Array.take, Array.skip, Array.slice, View.toArray on local non-escaping string array literals
Assert-Test "BUG074b_AllShallowCopiesBoxRebox" {
    $src = @'
module TestBug074b

let copyViaBlit (src: string array) : string array =
    let dst = Array.create src.Length ""
    Array.blit src 0 dst 0 src.Length
    dst

let copyViaTake (src: string array) : string array =
    Array.take 2 src

let copyViaSkip (src: string array) : string array =
    Array.skip 2 src

let copyViaSlice (src: string array) : string array =
    Array.slice 1 2 src

let runAll () : string =
    let rBlit =
        let xs1 : string array = [ "alpha"; "beta"; "gamma"; "delta" ]
        copyViaBlit xs1
    let rTake =
        let xs2 : string array = [ "one"; "two"; "three" ]
        copyViaTake xs2
    let rSkip =
        let xs3 : string array = [ "s0"; "s1"; "s2"; "s3" ]
        copyViaSkip xs3
    let rSlice =
        let xs4 : string array = [ "p0"; "p1"; "p2"; "p3" ]
        copyViaSlice xs4
    let rView =
        let xs5 : string array = [ "v0"; "v1" ]
        let v : View<string> = View.ofArray xs5
        View.toArray v
    let clob1 : string array = [ "BAD0"; "BAD1"; "BAD2"; "BAD3"; "BAD4"; "BAD5"; "BAD6"; "BAD7" ]
    let clob2 : string array = [ "Z0"; "Z1"; "Z2"; "Z3"; "Z4"; "Z5"; "Z6"; "Z7" ]
    let _ = clob1.Length + clob2.Length
    $"{rBlit.[0]},{rBlit.[3]}|{rTake.[0]},{rTake.[1]}|{rSkip.[0]},{rSkip.[1]}|{rSlice.[0]},{rSlice.[1]}|{rView.[0]},{rView.[1]}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (runAll ())
    0
'@
    Compile-And-Run-Parity "bug074b" $src "alpha,delta|one,two|s2,s3|p1,p2|v0,v1"
}

# 3. BUG074c: Zero-sentinel slots (Array.zeroCreate) and nested/record boxed arrays survive shallow copies cleanly
Assert-Test "BUG074c_ZeroSentinelAndBoxedRecordCopy" {
    $src = @'
module TestBug074c

type Entry = { Key: string; Val: int }

let runTest () : string =
    let sparse : string array = Array.zeroCreate 4
    sparse.[0] <- "first"
    sparse.[3] <- "last"
    let sparseCopy = Array.copy sparse
    let sparseBlit : string array = Array.zeroCreate 4
    Array.blit sparse 0 sparseBlit 0 4
    let ents : Entry array = [ { Key = "k1"; Val = 10 }; { Key = "k2"; Val = 20 } ]
    let entsCopy = Array.copy ents
    let entsTake = Array.take 1 ents
    let clob : string array = [ "X1"; "X2"; "X3"; "X4" ]
    let _ = clob.Length
    $"{sparseCopy.[0]},{sparseCopy.[3]}|{sparseBlit.[0]},{sparseBlit.[3]}|{entsCopy.[0].Key}:{Format.int entsCopy.[1].Val}|{entsTake.[0].Key}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (runTest ())
    0
'@
    Compile-And-Run-Parity "bug074c" $src "first,last|first,last|k1:20|k1"
}

# 4. BUG074d: BUG-073 stack-alloca + @__phg_free_box_ref reclamation preserved on genuinely non-escaping StrArr
Assert-Test "BUG074d_Bug073ReclamationPreserved" {
    $src = @'
module TestBug074d

let loopNonEscaping (n: int) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < n do
        let pair : string array = [ "alpha"; "beta" ]
        acc <- acc + String.length pair.[0] + String.length pair.[1]
        i <- i + 1
    acc

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (Format.int (loopNonEscaping 1000))
    0
'@
    $r = Emit-Mlir "bug074d" $src
    if ($r.Exit -ne 0) { return "emit-ir failed: $($r.Text)" }
    $fnIr = Extract-FnMlir $r.Text "clef_loopNonEscaping"
    if ($fnIr -notmatch '@__phg_free_box_ref') {
        return "BUG-073 regression: clef_loopNonEscaping no longer reclaims non-escaping StrArr box refs!"
    }
    if ($fnIr -notmatch 'memref\.alloca\(\) : memref<2xi64>') {
        return "BUG-073 regression: clef_loopNonEscaping no longer stack-promotes local StrArr!"
    }
    Compile-And-Run-Parity "bug074d_run" $src "9000"
}

# 5. BUG075a: Multi-CGU build referencing unqualified [<Literal>] string constants across files & nested expressions
Assert-Test "BUG075a_MultiCguUnqualifiedLiteralStrings" {
    $f1 = @'
module Glyphs

let [<Literal>] GLYPH_PASS = "[OK] "
let [<Literal>] GLYPH_FAIL = "[NO] "
let [<Literal>] GLYPH_SEP = "::"

let formatStatus (ok: bool) (msg: string) : string =
    let prefix = if ok then GLYPH_PASS else GLYPH_FAIL
    prefix + msg
'@
    $f2 = @'
module AppMain

open Glyphs

type Report = { Tag: string; Msg: string }

let buildLabel (code: int) : string =
    let icon =
        match code with
        | 0 -> GLYPH_PASS
        | _ -> GLYPH_FAIL
    let r = { Tag = icon; Msg = "done" }
    let arr : string array = [ GLYPH_PASS; GLYPH_SEP; GLYPH_FAIL ]
    let f = fun (s: string) -> $"{GLYPH_PASS}{s}{GLYPH_SEP}{arr.[2]}"
    let mutable acc = ""
    let mutable i = 0
    while i < 1 do
        invariant (0 <= i && i <= 1)
        decreases (1 - i)
        acc <- f r.Msg
        i <- i + 1
    $"{r.Tag}{GLYPH_SEP}{acc}"

[<EntryPoint>]
let main (_argv: string array) : int =
    let s1 = formatStatus true "a"
    let s2 = buildLabel 0
    Console.writeln $"{s1}|{s2}|END"
    0
'@
    Compile-And-Run-Project-Parity "bug075a" @{ "Glyphs.clef" = $f1; "Main.clef" = $f2 } @("Glyphs.clef", "Main.clef") "[OK] a|[OK] ::[OK] done::[NO] |END"
}

# 6. BUG075b: Multi-CGU module-qualified [<Literal>] string constants (Icons.GLYPH_PASS) + sealed module privacy (CCS8460)
Assert-Test "BUG075b_MultiCguModuleQualifiedLiteralStrings" {
    $f1 = @'
module IconLib

module Icons =
    let [<Literal>] GLYPH_PASS = "PASS:"
    let [<Literal>] GLYPH_WARN = "WARN:"

module SealedIcons : signature
    val PUBLIC_TAG : string
end =
    let [<Literal>] PUBLIC_TAG = "PUB"
    let [<Literal>] PRIVATE_TAG = "SECRET"
'@
    $f2 = @'
module UseIcons

let render (isOk: bool) : string =
    let lead = if isOk then Icons.GLYPH_PASS else Icons.GLYPH_WARN
    let pair : string array = [ Icons.GLYPH_PASS; SealedIcons.PUBLIC_TAG ]
    let fn = fun (x: string) -> $"{Icons.GLYPH_WARN}{x}"
    $"{lead}{pair.[1]}|{fn SealedIcons.PUBLIC_TAG}"

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (render true)
    0
'@
    $err = Compile-And-Run-Project-Parity "bug075b" @{ "IconLib.clef" = $f1; "UseIcons.clef" = $f2 } @("IconLib.clef", "UseIcons.clef") "PASS:PUB|WARN:PUB"
    if ($err -ne "") { return $err }

    # Negative check: accessing hidden [<Literal>] inside sealed module must fail with CCS8460
    $negDir = Join-Path $tmpDir "bug075b_neg"
    New-Item -ItemType Directory -Path $negDir -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $negDir "IconLib.clef"), $f1, [System.Text.UTF8Encoding]::new($false))
    $fBad = @'
module BadIcons
[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln SealedIcons.PRIVATE_TAG
    0
'@
    [System.IO.File]::WriteAllText((Join-Path $negDir "Bad.clef"), $fBad, [System.Text.UTF8Encoding]::new($false))
    $negProj = Join-Path $negDir "Neg.fidproj"
    $negToml = @"
[package]
name = "Neg"
version = "0.1.0"
kind = "exe"
[build]
sources = ["IconLib.clef", "Bad.clef"]
"@
    [System.IO.File]::WriteAllText($negProj, $negToml, [System.Text.UTF8Encoding]::new($false))
    $negOut = (& $ClefExe compile $negProj --check-only --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -eq 0 -or $negOut -notmatch 'CCS8460') {
        return "Expected CCS8460 for sealed-module hidden [<Literal>], got exit=$LASTEXITCODE out=$negOut"
    }
    return ""
}

# 7. BUG075c: 3-file multi-CGU Unicode [<Literal>] string (exact Clef.CommandLine Theme.clef \u2713 pattern)
Assert-Test "BUG075c_MultiCguThreeFileUnicodeLiteral" {
    $f1 = @'
module ThemeGlyphs

let [<Literal>] GLYPH_PASS = "\u2713 "
let [<Literal>] GLYPH_FAIL = "\u2717 "

module BoxChars =
    let [<Literal>] ARROW = "->"
'@
    $f2 = @'
module Formatter

open ThemeGlyphs

let badge (ok: bool) (name: string) : string =
    let g = if ok then GLYPH_PASS else GLYPH_FAIL
    $"{g}{BoxChars.ARROW}{name}"

let matchesGlyph (ok: bool) (s: string) : bool =
    let g = if ok then GLYPH_PASS else GLYPH_FAIL
    s = g
'@
    $f3 = @'
module Entry

open ThemeGlyphs
open Formatter

[<EntryPoint>]
let main (_argv: string array) : int =
    let b1 = badge true "ok"
    let b2 = badge false "err"
    let m1 = matchesGlyph true GLYPH_PASS
    let m2 = matchesGlyph false GLYPH_FAIL
    let eq1 = b1 = "\u2713 ->ok"
    let eq2 = b2 = "\u2717 ->err"
    let okAll = m1 && m2 && eq1 && eq2 && BoxChars.ARROW = "->"
    Console.writeln (if okAll then $"{BoxChars.ARROW}PASS" else "FAIL")
    0
'@
    Compile-And-Run-Project-Parity "bug075c" @{ "ThemeGlyphs.clef" = $f1; "Formatter.clef" = $f2; "Entry.clef" = $f3 } @("ThemeGlyphs.clef", "Formatter.clef", "Entry.clef") "->PASS"
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "BUG-074 & BUG-075 Summary: passed=$($script:pass), failed=$($script:fail) (total=$($script:pass + $script:fail))"
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
