param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [string]$MlirOpt = ''
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path $ClefExe)) { throw "clef.exe not found at $ClefExe" }
if (-not $MlirOpt) {
    $llvmDirs = Get-ChildItem 'C:\Program Files\LLVM*' -Directory -ErrorAction SilentlyContinue
    foreach ($d in $llvmDirs) {
        $cand = Join-Path $d.FullName 'bin\mlir-opt.exe'
        if (Test-Path $cand) { $MlirOpt = $cand; break }
    }
    if (-not $MlirOpt) {
        $cmd = Get-Command mlir-opt.exe -ErrorAction SilentlyContinue
        if ($cmd) { $MlirOpt = $cmd.Source }
    }
}

$work = Join-Path $env:TEMP ("clef_bugfix_redteam_" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $work -Force | Out-Null

$passed = 0
$failed = 0

function Assert-Cond([bool]$cond, [string]$name, [string]$detail = '') {
    if ($cond) {
        Write-Host "  [PASS] $name" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "  [FAIL] $name :: $detail" -ForegroundColor Red
        $script:failed++
    }
}

try {
    # =========================================================================
    # RED-TEAM 1: BUG-054 — ignore in nested if/elif, match, HOF callback, let binding, while
    # =========================================================================
    Write-Host "=== RT-1: BUG-054 JSIR ignore complex expression positions ==="
    $d1 = Join-Path $work 'rt054'
    New-Item -ItemType Directory -Path $d1 | Out-Null
    @'
module Rt054

let bump (buf: int array) (v: int) : int =
    buf.[0] <- buf.[0] + v
    buf.[0]

let applyOne (f: int -> unit) (x: int) : unit =
    f x

let stepMatch (buf: int array) (k: int) : unit =
    match k with
    | 0 -> bump buf 2 |> ignore
    | 1 -> bump buf 5 |> ignore
    | _ -> bump buf 11 |> ignore

let stepIf (buf: int array) (k: int) : unit =
    if k = 0 then bump buf 3 |> ignore
    elif k = 1 then bump buf 7 |> ignore
    else bump buf 13 |> ignore

[<EntryPoint>]
let main (_args: string array) : int =
    let buf = mutable [ 0 ]
    stepMatch buf 0
    stepMatch buf 1
    stepMatch buf 2
    stepIf buf 0
    stepIf buf 1
    stepIf buf 2
    applyOne (fun x -> bump buf x |> ignore) 17
    let _u = bump buf 19 |> ignore
    let mutable i = 0
    while i < 3 do
        bump buf 1 |> ignore
        i <- i + 1
    // 2 + 5 + 11 + 3 + 7 + 13 + 17 + 19 + 3 = 80
    Console.writeln $"SUM={buf.[0]}"
    0
'@ | Set-Content (Join-Path $d1 'Rt054.clef') -Encoding utf8
    @'
[package]
name = "Rt054"
version = "0.1.0"
kind = "executable"

[build]
sources = ["Rt054.clef"]
output = "Rt054"
'@ | Set-Content (Join-Path $d1 'Rt054.fidproj') -Encoding utf8

    $rt54Exe = Join-Path $d1 'Rt054.exe'
    $c54n = & $ClefExe compile (Join-Path $d1 'Rt054.fidproj') -o $rt54Exe 2>&1 | Out-String
    $o54n = if ($LASTEXITCODE -eq 0 -and (Test-Path $rt54Exe)) { (& $rt54Exe 2>&1 | Out-String).Trim() } else { "COMPILE_FAIL: $c54n" }
    Assert-Cond ($o54n -eq 'SUM=80') 'RT-054 native SUM=80' $o54n

    $rt54Js = Join-Path $d1 'Rt054.mjs'
    $c54j = & $ClefExe compile (Join-Path $d1 'Rt054.fidproj') --target jsir -o $rt54Js 2>&1 | Out-String
    $o54j = if ($LASTEXITCODE -eq 0 -and (Test-Path $rt54Js)) { (& node $rt54Js 2>&1 | Out-String).Trim() } else { "COMPILE_FAIL: $c54j" }
    Assert-Cond ($o54j -eq 'SUM=80') 'RT-054 jsir SUM=80' $o54j

    # =========================================================================
    # RED-TEAM 2: BUG-059 — Format.float boundary values + multi-CGU
    # =========================================================================
    Write-Host "=== RT-2: BUG-059 Format.float boundary & multi-CGU ==="
    $d2 = Join-Path $work 'rt059'
    New-Item -ItemType Directory -Path $d2 | Out-Null
    @'
module Rt059Helper

let fmtHelper (x: float) : string =
    Format.float x
'@ | Set-Content (Join-Path $d2 'Helper.clef') -Encoding utf8
    @'
module Rt059Main

open Rt059Helper

[<EntryPoint>]
let main (_args: string array) : int =
    let negZero = -0.0
    let c1 = 0.9999999
    let c2 = -0.9999999
    let c3 = 9.9999999e20
    let bLow = 0.0001
    let bSci = 9.9999e-5
    let bHi = 1.0e15
    let bMaxInt = 999999999999999.0
    let huge = 1.0e300
    let tiny = 1.0e-300
    Console.writeln $"NZ={fmtHelper negZero}"
    Console.writeln $"C1={fmtHelper c1}"
    Console.writeln $"C2={fmtHelper c2}"
    Console.writeln $"C3={fmtHelper c3}"
    Console.writeln $"BL={fmtHelper bLow}"
    Console.writeln $"BS={fmtHelper bSci}"
    Console.writeln $"BH={fmtHelper bHi}"
    Console.writeln $"BM={fmtHelper bMaxInt}"
    Console.writeln $"HG={fmtHelper huge}"
    Console.writeln $"TN={fmtHelper tiny}"
    0
'@ | Set-Content (Join-Path $d2 'Main.clef') -Encoding utf8
    @'
[package]
name = "Rt059"
version = "0.1.0"
kind = "executable"

[build]
sources = ["Helper.clef", "Main.clef"]
output = "Rt059"
'@ | Set-Content (Join-Path $d2 'Rt059.fidproj') -Encoding utf8

    $rt59Exe = Join-Path $d2 'Rt059.exe'
    $c59 = & $ClefExe compile (Join-Path $d2 'Rt059.fidproj') -o $rt59Exe 2>&1 | Out-String
    $o59 = if ($LASTEXITCODE -eq 0 -and (Test-Path $rt59Exe)) { (& $rt59Exe 2>&1 | Out-String).Trim() } else { "COMPILE_FAIL: $c59" }
    Assert-Cond ($o59 -match 'NZ=0(\r?\n|$)') 'RT-059 -0.0 -> 0' $o59
    Assert-Cond ($o59 -match 'C1=1(\r?\n|$)') 'RT-059 0.9999999 -> 1' $o59
    Assert-Cond ($o59 -match 'C2=-1(\r?\n|$)') 'RT-059 -0.9999999 -> -1' $o59
    Assert-Cond ($o59 -match 'C3=1e\+21(\r?\n|$)') 'RT-059 9.9999999e20 -> 1e+21' $o59
    Assert-Cond ($o59 -match 'BL=0\.0001(\r?\n|$)') 'RT-059 1e-4 -> 0.0001' $o59
    Assert-Cond ($o59 -match 'BS=9\.9999e-5(\r?\n|$)') 'RT-059 9.9999e-5 -> 9.9999e-5' $o59
    Assert-Cond ($o59 -match 'BH=1e\+15(\r?\n|$)') 'RT-059 1e15 -> 1e+15' $o59
    Assert-Cond ($o59 -match 'BM=999999999999999(\r?\n|$)') 'RT-059 999999999999999' $o59
    Assert-Cond ($o59 -match 'HG=1e\+300(\r?\n|$)') 'RT-059 1e300 -> 1e+300' $o59
    Assert-Cond ($o59 -match 'TN=1e-300(\r?\n|$)') 'RT-059 1e-300 -> 1e-300' $o59

    # =========================================================================
    # RED-TEAM 3: BUG-060 + BUG-061 — Multi-CGU duplicate C extern + swapped order + 3 wrappers
    # =========================================================================
    Write-Host "=== RT-3: BUG-060 + BUG-061 multi-CGU duplicate externs & swapped order ==="
    $d3 = Join-Path $work 'rt061'
    New-Item -ItemType Directory -Path $d3 | Out-Null
    @'
module Rt061A

[<FidelityExtern("libfoo", "c_multi", Ret = Uint8)>]
val multiA (h: int) (p: int) : int

let callA (h: int) : int =
    multiA h 0
'@ | Set-Content (Join-Path $d3 'FileA.clef') -Encoding utf8
    @'
module Rt061B

open Rt061A

[<FidelityExtern("libfoo", "c_multi", Ret = Uint8)>]
val multiB (h: int) ([<ByRef>] r: int array) : int

[<FidelityExtern("libfoo", "c_multi", Ret = Uint8)>]
val multiC (h: int) (p: int) : int

[<EntryPoint>]
let main (_args: string array) : int =
    let a = callA 1
    let r = mutable [ 10; 20 ]
    let b = multiB 1 r
    let c = multiC 1 0
    a + b + c
'@ | Set-Content (Join-Path $d3 'FileB.clef') -Encoding utf8
    @'
[package]
name = "Rt061"
version = "0.1.0"
kind = "executable"

[build]
sources = ["FileA.clef", "FileB.clef"]
output = "Rt061"
'@ | Set-Content (Join-Path $d3 'Rt061.fidproj') -Encoding utf8

    # Check single-CGU emit-mlir
    $m61 = Join-Path $d3 'rt061.mlir'
    $c61 = & $ClefExe compile (Join-Path $d3 'Rt061.fidproj') --emit-ir -o $m61 2>&1 | Out-String
    $m61Text = if ($LASTEXITCODE -eq 0 -and (Test-Path $m61)) { [IO.File]::ReadAllText($m61) } else { "EMIT_FAIL: $c61" }
    $decls = ([regex]::Matches($m61Text, 'func\.func private @c_multi\(')).Count
    Assert-Cond ($decls -eq 1) 'RT-061 swapped order + 3 wrappers single decl' "decls=$decls"
    Assert-Cond ($m61Text -match 'arith\.index_cast.*index to i64') 'RT-061 index->i64 cast when Sint64 canon comes first' ($m61Text.Substring(0, [Math]::Min(800, $m61Text.Length)))
    if (Test-Path $MlirOpt) {
        $v61 = & $MlirOpt --verify-diagnostics $m61 -o nul 2>&1 | Out-String
        Assert-Cond ($LASTEXITCODE -eq 0) 'RT-061 single-CGU mlir-opt verifies' $v61
    }

    # Check multi-CGU (default parallel CGUs for multi-file projects) up to .obj generation
    $rt61Obj = Join-Path $d3 'Rt061.exe'
    $c61Multi = & $ClefExe compile (Join-Path $d3 'Rt061.fidproj') --no-cache -o $rt61Obj 2>&1 | Out-String
    $hasMlirErr = ($c61Multi -match 'does not reference a valid function|redefinition of symbol|mlir-opt|failed \(mlir')
    Assert-Cond (-not $hasMlirErr) 'RT-061 multi-CGU has zero MLIR errors (only link/libfoo)' $c61Multi

    # =========================================================================
    # RED-TEAM 4: BUG-063 — JSIR exit codes (0, 1, 42)
    # =========================================================================
    Write-Host "=== RT-4: BUG-063 JSIR exit codes 0, 1, 42 ==="
    $d4 = Join-Path $work 'rt063'
    New-Item -ItemType Directory -Path $d4 | Out-Null
    foreach ($code in @(0, 1, 42)) {
        $f = Join-Path $d4 "Exit$code.clef"
        $p = Join-Path $d4 "Exit$code.fidproj"
        $js = Join-Path $d4 "Exit$code.mjs"
        "module Exit$code`n[<EntryPoint>]`nlet main (_args: string array) : int = $code`n" | Set-Content $f -Encoding utf8
        "[package]`nname = `"Exit$code`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"Exit$code.clef`"]`noutput = `"Exit$code`"`n" | Set-Content $p -Encoding utf8
        $cj = & $ClefExe compile $p --target jsir -o $js 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) {
            Assert-Cond $false "RT-063 jsir exit code $code" "COMPILE_FAIL: $cj"
        } else {
            $null = & node $js 2>&1
            Assert-Cond ($LASTEXITCODE -eq $code) "RT-063 jsir exit code $code" "got=$LASTEXITCODE"
        }
    }

    # =========================================================================
    # RED-TEAM 5: BUG-064 — Nested record, local alias, callee mutation, indirect ro, ro return
    # =========================================================================
    Write-Host "=== RT-5: BUG-064 AccessLattice adversarial mutation paths ==="
    $d5 = Join-Path $work 'rt064'
    New-Item -ItemType Directory -Path $d5 | Out-Null

    # 5a: Nested record write outer.Inner.Arr.[0] <- 99
    $f5a = Join-Path $d5 'Nested.clef'
    $p5a = Join-Path $d5 'Nested.fidproj'
    @'
module Nested
type Inner = { Arr: int array }
type Outer = { In: Inner }
let mutate (o: Outer) : unit = o.In.Arr.[0] <- 99
[<EntryPoint>]
let main (_args: string array) : int =
    let o = { In = { Arr = [ 1; 2; 3 ] } }
    mutate o
    o.In.Arr.[0]
'@ | Set-Content $f5a -Encoding utf8
    "[package]`nname = `"Nested`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"Nested.clef`"]`noutput = `"Nested`"`n" | Set-Content $p5a -Encoding utf8
    $o5a = & $ClefExe compile $p5a --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5a -match 'CCS8022')) 'RT-064a nested outer.In.Arr.[0] <- 99 rejects CCS8022' $o5a

    # 5b: Local alias let xs = b.Arr; xs.[0] <- 99
    $f5b = Join-Path $d5 'Alias.clef'
    $p5b = Join-Path $d5 'Alias.fidproj'
    @'
module Alias
type Box = { Arr: int array }
let mutate (b: Box) : unit =
    let xs = b.Arr
    xs.[0] <- 99
[<EntryPoint>]
let main (_args: string array) : int =
    let b = { Arr = [ 1; 2; 3 ] }
    mutate b
    b.Arr.[0]
'@ | Set-Content $f5b -Encoding utf8
    "[package]`nname = `"Alias`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"Alias.clef`"]`noutput = `"Alias`"`n" | Set-Content $p5b -Encoding utf8
    $o5b = & $ClefExe compile $p5b --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5b -match 'CCS8022')) 'RT-064b local alias xs = b.Arr; xs.[0] <- 99 rejects CCS8022' $o5b

    # 5c: Callee mutation mutateArr b.Arr
    $f5c = Join-Path $d5 'Callee.clef'
    $p5c = Join-Path $d5 'Callee.fidproj'
    @'
module Callee
type Box = { Arr: int array }
let writeFirst (a: int array) : unit = a.[0] <- 99
let mutate (b: Box) : unit = writeFirst b.Arr
[<EntryPoint>]
let main (_args: string array) : int =
    let b = { Arr = [ 1; 2; 3 ] }
    mutate b
    b.Arr.[0]
'@ | Set-Content $f5c -Encoding utf8
    "[package]`nname = `"Callee`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"Callee.clef`"]`noutput = `"Callee`"`n" | Set-Content $p5c -Encoding utf8
    $o5c = & $ClefExe compile $p5c --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5c -match 'CCS8022')) 'RT-064c callee writeFirst b.Arr rejects CCS8022' $o5c

    # 5d: Indirect ReadOnly local let ro = [ 1; 2; 3 ]; { Arr = ro }
    $f5d = Join-Path $d5 'IndRo.clef'
    $p5d = Join-Path $d5 'IndRo.fidproj'
    @'
module IndRo
type Box = { Arr: int array }
let mutate (b: Box) : unit = b.Arr.[0] <- 99
[<EntryPoint>]
let main (_args: string array) : int =
    let ro = [ 1; 2; 3 ]
    let b = { Arr = ro }
    mutate b
    b.Arr.[0]
'@ | Set-Content $f5d -Encoding utf8
    "[package]`nname = `"IndRo`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"IndRo.clef`"]`noutput = `"IndRo`"`n" | Set-Content $p5d -Encoding utf8
    $o5d = & $ClefExe compile $p5d --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5d -match 'CCS8022')) 'RT-064d indirect ro local in mutated field rejects CCS8022' $o5d

    # 5e: Function returning ReadOnly literal mutated directly: (getRo ()).[0] <- 1
    $f5e = Join-Path $d5 'RetRo.clef'
    $p5e = Join-Path $d5 'RetRo.fidproj'
    @'
module RetRo
let getRo () : int array = [ 1; 2; 3 ]
[<EntryPoint>]
let main (_args: string array) : int =
    let a = getRo ()
    a.[0] <- 99
    a.[0]
'@ | Set-Content $f5e -Encoding utf8
    "[package]`nname = `"RetRo`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"RetRo.clef`"]`noutput = `"RetRo`"`n" | Set-Content $p5e -Encoding utf8
    $o5e = & $ClefExe compile $p5e --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5e -match 'CCS8020')) 'RT-064e getRo() mutated rejects CCS8020' $o5e

    # 5f: Array.blit into record field
    $f5f = Join-Path $d5 'BlitRec.clef'
    $p5f = Join-Path $d5 'BlitRec.fidproj'
    @'
module BlitRec
type Box = { Arr: int array }
let copyInto (src: int array) (b: Box) : unit = Array.blit src 0 b.Arr 0 2
[<EntryPoint>]
let main (_args: string array) : int =
    let src = [ 7; 8 ]
    let b = { Arr = [ 1; 2; 3 ] }
    copyInto src b
    b.Arr.[0]
'@ | Set-Content $f5f -Encoding utf8
    "[package]`nname = `"BlitRec`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"BlitRec.clef`"]`noutput = `"BlitRec`"`n" | Set-Content $p5f -Encoding utf8
    $o5f = & $ClefExe compile $p5f --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5f -match 'CCS8022')) 'RT-064f Array.blit into b.Arr rejects CCS8022' $o5f

    # 5g: Multi-hop local alias + callee mutation inside a different function!
    $f5g = Join-Path $d5 'AliasCallee.clef'
    $p5g = Join-Path $d5 'AliasCallee.fidproj'
    @'
module AliasCallee
type Box = { Arr: int array }
let writeFirst (a: int array) : unit = a.[0] <- 99
let mutate (b: Box) : unit =
    let xs = b.Arr
    writeFirst xs
[<EntryPoint>]
let main (_args: string array) : int =
    let b = { Arr = [ 1; 2; 3 ] }
    mutate b
    b.Arr.[0]
'@ | Set-Content $f5g -Encoding utf8
    "[package]`nname = `"AliasCallee`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"AliasCallee.clef`"]`noutput = `"AliasCallee`"`n" | Set-Content $p5g -Encoding utf8
    $o5g = & $ClefExe compile $p5g --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5g -match 'CCS8022')) 'RT-064g alias + callee writeFirst xs rejects CCS8022' $o5g

    # 5h: Function returning ReadOnly via local let binding inside block
    $f5h = Join-Path $d5 'RetRoLet.clef'
    $p5h = Join-Path $d5 'RetRoLet.fidproj'
    @'
module RetRoLet
type Box = { Arr: int array }
let getRoViaLet () : int array =
    let xs = [ 1; 2; 3 ]
    xs
let mutate (b: Box) : unit = b.Arr.[0] <- 99
[<EntryPoint>]
let main (_args: string array) : int =
    let b = { Arr = getRoViaLet () }
    mutate b
    b.Arr.[0]
'@ | Set-Content $f5h -Encoding utf8
    "[package]`nname = `"RetRoLet`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"RetRoLet.clef`"]`noutput = `"RetRoLet`"`n" | Set-Content $p5h -Encoding utf8
    $o5h = & $ClefExe compile $p5h --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5h -match 'CCS8022')) 'RT-064h getRoViaLet() in mutated record field rejects CCS8022' $o5h

    # 5i: Function returning mixed-branch if (one branch ReadOnly literal, one mutable)
    $f5i = Join-Path $d5 'RetRoBranch.clef'
    $p5i = Join-Path $d5 'RetRoBranch.fidproj'
    @'
module RetRoBranch
let pick (k: int) : int array =
    if k = 0 then [ 1; 2 ] else mutable [ 3; 4 ]
[<EntryPoint>]
let main (_args: string array) : int =
    let a = pick 0
    a.[0] <- 99
    a.[0]
'@ | Set-Content $f5i -Encoding utf8
    "[package]`nname = `"RetRoBranch`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"RetRoBranch.clef`"]`noutput = `"RetRoBranch`"`n" | Set-Content $p5i -Encoding utf8
    $o5i = & $ClefExe compile $p5i --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -ne 0 -and ($o5i -match 'CCS8020')) 'RT-064i mixed-branch ReadOnly return mutated rejects CCS8020' $o5i

    # 5j: Positive control — function returning mutable [...] mutated cleanly
    $f5j = Join-Path $d5 'RetMutOk.clef'
    $p5j = Join-Path $d5 'RetMutOk.fidproj'
    @'
module RetMutOk
let getMut () : int array = mutable [ 1; 2; 3 ]
[<EntryPoint>]
let main (_args: string array) : int =
    let a = getMut ()
    a.[0] <- 99
    a.[0]
'@ | Set-Content $f5j -Encoding utf8
    "[package]`nname = `"RetMutOk`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"RetMutOk.clef`"]`noutput = `"RetMutOk`"`n" | Set-Content $p5j -Encoding utf8
    $o5j = & $ClefExe compile $p5j --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -eq 0) 'RT-064j positive getMut() mutated passes cleanly' $o5j

    # 5k: Positive control — mutating inner field of element (node.Ops.[i].Slot.[0] <- 1) must NOT mark outer node.Ops as mutated!
    $f5k = Join-Path $d5 'ElemFieldMut.clef'
    $p5k = Join-Path $d5 'ElemFieldMut.fidproj'
    @'
module ElemFieldMut
type Op = { Slot: int array }
type Node = { Ops: Op array }
let applyOp (op: Op) : unit =
    if op.Slot.Length > 0 then op.Slot.[0] <- 7
let mount (n: Node) : unit =
    let mutable i = 0
    while i < n.Ops.Length do
        applyOp n.Ops.[i]
        i <- i + 1
[<EntryPoint>]
let main (_args: string array) : int =
    let op = { Slot = mutable [ 0 ] }
    let n = { Ops = [ op ] }
    mount n
    op.Slot.[0]
'@ | Set-Content $f5k -Encoding utf8
    "[package]`nname = `"ElemFieldMut`"`nversion = `"0.1.0`"`nkind = `"executable`"`n[build]`nsources = [`"ElemFieldMut.clef`"]`noutput = `"ElemFieldMut`"`n" | Set-Content $p5k -Encoding utf8
    $o5k = & $ClefExe compile $p5k --check-only --analysis --no-cache 2>&1 | Out-String
    Assert-Cond ($LASTEXITCODE -eq 0) 'RT-064k positive elem.Slot.[0] <- 7 keeps outer Ops ReadOnly' $o5k

    Write-Host ""
    Write-Host "RED-TEAM SUMMARY: PASSED=$passed FAILED=$failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
