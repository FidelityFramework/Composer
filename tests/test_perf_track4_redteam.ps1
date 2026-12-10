$ErrorActionPreference = "Stop"

$clefExe = Join-Path $env:LOCALAPPDATA "Clef\bin\clef.exe"
if (-not (Test-Path $clefExe)) { throw "Missing $clefExe" }

$passed = 0
$failed = 0
function Assert-True([bool]$cond, [string]$msg) {
    if ($cond) {
        Write-Host "  [PASS] $msg"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $msg" -ForegroundColor Red
        $script:failed++
    }
}

$tmpDir = Join-Path $env:TEMP ("clef_track4_rt_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

Write-Host "=== Track 4 Adversarial Red-Team Suite ==="

try {
    # RT4-01: Empty / type-only file CGU + StructOfArrays stdlib prelude shift
    Write-Host "`n[RT4-01] Type-only empty CGU + StructOfArrays prelude fileSpan shift"
    $rt1Dir = Join-Path $tmpDir "rt1"
    New-Item -ItemType Directory -Path $rt1Dir -Force | Out-Null
    $rt1Cache = Join-Path $rt1Dir "cache"
    [System.IO.File]::WriteAllText((Join-Path $rt1Dir "Rt1.fidproj"), @"
[package]
name = "Rt1"
version = "0.1.0"

[build]
sources = ["Types.clef", "Ops.clef", "Main.clef"]
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt1Dir "Types.clef"), @"
module Types

type Pair =
    { A: int
      B: int }

let [<Literal>] FACTOR = 7
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt1Dir "Ops.clef"), @"
module Ops
open Types

let findAndScale (a: ReadOnlyView<int>) (needle: int) : int =
    let idx = StructOfArrays.findColumn a needle
    if idx >= 0 then (idx + 2) * FACTOR else -1
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt1Dir "Main.clef"), @"
module Main
open Types
open Ops

[<EntryPoint>]
let main () : int =
    let x : int array = [ 11; 22; 33; 44; 55 ]
    let r = findAndScale x.[0 .. 4] 44
    let p = { A = r; B = 2 }
    Console.writeln (Format.int (p.A + p.B))
    0
"@)
    $rt1Exe = Join-Path $rt1Dir "rt1.exe"
    $out1 = (& $clefExe compile (Join-Path $rt1Dir "Rt1.fidproj") --cache-dir $rt1Cache -o $rt1Exe 2>&1 | Out-String)
    $rc1 = $LASTEXITCODE
    $run1 = if (Test-Path $rt1Exe) { (& $rt1Exe 2>&1 | Out-String).Trim() } else { "" }
    Assert-True ($rc1 -eq 0 -and $run1 -eq "37") "RT4-01: Empty type-only CGU + StructOfArrays prelude builds & outputs 37 (rc=$rc1, got '$run1')"

    # RT4-02: Cross-CGU shared boxing tables (string array, int array array, View<int> array)
    Write-Host "`n[RT4-02] Cross-CGU shared boxing tables (@__phg_hchunks, @__phg_i64chunks, @__phg_vchunks)"
    $rt2Dir = Join-Path $tmpDir "rt2"
    New-Item -ItemType Directory -Path $rt2Dir -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $rt2Dir "Rt2.fidproj"), @"
[package]
name = "Rt2"
version = "0.1.0"

[build]
sources = ["Maker.clef", "Reader.clef", "Main.clef"]
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt2Dir "Maker.clef"), @"
module Maker

let makeStrs () : string array =
    let a : string array = Array.zeroCreate 2
    a.[0] <- "hello"
    a.[1] <- "world"
    a

let makeNested () : int array array =
    let row0 : int array = [ 10; 20 ]
    let row1 : int array = [ 30; 40 ]
    let m : int array array = Array.zeroCreate 2
    m.[0] <- row0
    m.[1] <- row1
    m

let makeViews (backing: int array) : View<int> array =
    require (backing.Length >= 4)
    let vs : View<int> array = Array.zeroCreate 2
    vs.[0] <- backing.[0 .. 1]
    vs.[1] <- backing.[2 .. 3]
    vs
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt2Dir "Reader.clef"), @"
module Reader

let readAll (ss: string array) (m: int array array) (vs: View<int> array) : int =
    let okStr = if ss.[0] = "hello" && ss.[1] = "world" then 100 else 0
    let sumM = m.[0].[0] + m.[0].[1] + m.[1].[0] + m.[1].[1]
    let v0 = vs.[0]
    let v1 = vs.[1]
    let sumV = v0.[0] + v0.[1] + v1.[0] + v1.[1]
    okStr + sumM + sumV
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt2Dir "Main.clef"), @"
module Main
open Maker
open Reader

[<EntryPoint>]
let main () : int =
    let ss = makeStrs ()
    let m = makeNested ()
    let backing : int array = [ 1; 2; 3; 4 ]
    let vs = makeViews backing
    Console.writeln (Format.int (readAll ss m vs))
    0
"@)
    $rt2Exe = Join-Path $rt2Dir "rt2.exe"
    $out2 = (& $clefExe compile (Join-Path $rt2Dir "Rt2.fidproj") --no-cache -o $rt2Exe 2>&1 | Out-String)
    $rc2 = $LASTEXITCODE
    $run2 = if (Test-Path $rt2Exe) { (& $rt2Exe 2>&1 | Out-String).Trim() } else { "" }
    Assert-True ($rc2 -eq 0 -and $run2 -eq "210") "RT4-02: Cross-CGU boxing/unboxing shares single global tables & outputs 210 (rc=$rc2, got '$run2')"

    # RT4-03: Cross-CGU escaping closure + nested PatStr in PatCtor/PatTup + const flash array literal
    Write-Host "`n[RT4-03] Cross-CGU escaping closure + nested PatStr + const flash array"
    $rt3Dir = Join-Path $tmpDir "rt3"
    New-Item -ItemType Directory -Path $rt3Dir -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $rt3Dir "Rt3.fidproj"), @"
[package]
name = "Rt3"
version = "0.1.0"

[build]
sources = ["Closures.clef", "Main.clef"]
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt3Dir "Closures.clef"), @"
module Closures

let makeAdder (k: int) : int -> int =
    fun x -> x + k

let matchNested (opt: (string * int) option) : int =
    let tbl : int array = [| 10; 20; 30; 40 |]
    match opt with
    | Some ("key", idx) -> if idx >= 0 && idx < tbl.Length then tbl.[idx] else -1
    | _ -> 0
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt3Dir "Main.clef"), @"
module Main
open Closures

[<EntryPoint>]
let main () : int =
    let f = makeAdder 15
    let a = f 7
    let b = matchNested (Some ("key", 2))
    let c = matchNested (Some ("other", 2))
    Console.writeln (Format.int (a + b + c))
    0
"@)
    $rt3Exe = Join-Path $rt3Dir "rt3.exe"
    $out3 = (& $clefExe compile (Join-Path $rt3Dir "Rt3.fidproj") --no-cache -o $rt3Exe 2>&1 | Out-String)
    $rc3 = $LASTEXITCODE
    $run3 = if (Test-Path $rt3Exe) { (& $rt3Exe 2>&1 | Out-String).Trim() } else { "" }
    Assert-True ($rc3 -eq 0 -and $run3 -eq "52") "RT4-03: Cross-CGU escaping closure + nested PatStr + flash array outputs 52 (rc=$rc3, got '$run3')"

    # RT4-04: Corrupted / truncated .tok cache fail-closed recovery + 0-byte .obj recovery
    Write-Host "`n[RT4-04] Corrupted & truncated .tok cache fail-closed fallback + 0-byte .obj recovery"
    $tokFiles = @(Get-ChildItem -Path $rt1Cache -Filter "tok_*.tok" -ErrorAction SilentlyContinue)
    Assert-True ($tokFiles.Count -ge 2) "RT4-04a: Setup populated >=2 tok_*.tok files (found $($tokFiles.Count))"
    # Corrupt every tok file differently (bad payload byte, truncated, bad magic)
    for ($ti = 0; $ti -lt $tokFiles.Count; $ti++) {
        $p = $tokFiles[$ti].FullName
        $bs = [System.IO.File]::ReadAllBytes($p)
        if ($ti % 3 -eq 0 -and $bs.Length -gt 40) {
            $bs[35] = $bs[35] -bxor 0xFF
            [System.IO.File]::WriteAllBytes($p, $bs)
        } elseif ($ti % 3 -eq 1) {
            [System.IO.File]::WriteAllBytes($p, [byte[]]@(67, 76, 69, 70, 84, 79, 75, 49, 0, 0, 0, 0))
        } else {
            $bs[0] = 0
            [System.IO.File]::WriteAllBytes($p, $bs)
        }
    }
    # Truncate one cgu_*.obj to 0 bytes AND delete .cac so Tier-1 doesn't short-circuit
    Get-ChildItem -Path $rt1Cache -Filter "*.cac" | Remove-Item -Force -ErrorAction SilentlyContinue
    $objFiles = @(Get-ChildItem -Path $rt1Cache -Filter "cgu_*.obj" -ErrorAction SilentlyContinue)
    if ($objFiles.Count -gt 0) {
        [System.IO.File]::WriteAllBytes($objFiles[0].FullName, [byte[]]@())
    }
    $rt1Exe2 = Join-Path $rt1Dir "rt1_recovered.exe"
    $out4 = (& $clefExe compile (Join-Path $rt1Dir "Rt1.fidproj") --cache-dir $rt1Cache -o $rt1Exe2 2>&1 | Out-String)
    $rc4 = $LASTEXITCODE
    $run4 = if (Test-Path $rt1Exe2) { (& $rt1Exe2 2>&1 | Out-String).Trim() } else { "" }
    Assert-True ($rc4 -eq 0 -and $run4 -eq "37") "RT4-04b: Corrupted .tok + 0-byte .obj recover fail-closed & output 37 (rc=$rc4, got '$run4')"

    # RT4-05: Middle-file edit changing string + flash array + LUT match arm updates output cleanly
    Write-Host "`n[RT4-05] Middle-file edit invalidates string, flash array, and LUT match CGU"
    $rt5Dir = Join-Path $tmpDir "rt5"
    New-Item -ItemType Directory -Path $rt5Dir -Force | Out-Null
    $rt5Cache = Join-Path $rt5Dir "cache"
    [System.IO.File]::WriteAllText((Join-Path $rt5Dir "Rt5.fidproj"), @"
[package]
name = "Rt5"
version = "0.1.0"

[build]
sources = ["A.clef", "B.clef", "Main.clef"]
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt5Dir "A.clef"), @"
module A

let baseVal (x: int) : int = x + 1
"@)
    function Write-Rt5B([int]$v, [string]$tag) {
        [System.IO.File]::WriteAllText((Join-Path $rt5Dir "B.clef"), @"
module B
open A

let lutB (k: int) : int =
    match k with
    | 0 -> $v
    | 1 -> 20
    | 2 -> 30
    | 3 -> 40
    | _ -> 0

let flashB (i: int) : int =
    let a : int array = [| $v; 2; 3; 4 |]
    if i >= 0 && i < a.Length then a.[i] else 0

let tagB () : string = "$tag"

let runB () : int = baseVal (lutB 0 + flashB 0)
"@)
    }
    [System.IO.File]::WriteAllText((Join-Path $rt5Dir "Main.clef"), @"
module Main
open B

[<EntryPoint>]
let main () : int =
    Console.writeln (String.concat2 (tagB ()) (String.concat2 ":" (Format.int (runB ()))))
    0
"@)
    Write-Rt5B 10 "v1"
    $rt5Exe1 = Join-Path $rt5Dir "rt5_1.exe"
    & $clefExe compile (Join-Path $rt5Dir "Rt5.fidproj") --cache-dir $rt5Cache -o $rt5Exe1 2>&1 | Out-Null
    $r5a = if (Test-Path $rt5Exe1) { (& $rt5Exe1 2>&1 | Out-String).Trim() } else { "" }
    Write-Rt5B 25 "v2"
    $rt5Exe2 = Join-Path $rt5Dir "rt5_2.exe"
    & $clefExe compile (Join-Path $rt5Dir "Rt5.fidproj") --cache-dir $rt5Cache -o $rt5Exe2 2>&1 | Out-Null
    $r5b = if (Test-Path $rt5Exe2) { (& $rt5Exe2 2>&1 | Out-String).Trim() } else { "" }
    Assert-True ($r5a -eq "v1:21" -and $r5b -eq "v2:51") "RT4-05: Middle-file edit updates string, flash array & LUT cleanly (v1='$r5a', v2='$r5b')"

    # RT4-06: Cross-CGU extern C wrapper defined in Plat.clef and called from Main.clef
    Write-Host "`n[RT4-06] Cross-CGU extern C wrapper linking (Windows GetCurrentProcessId)"
    $rt6Dir = Join-Path $tmpDir "rt6"
    New-Item -ItemType Directory -Path $rt6Dir -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $rt6Dir "Rt6.fidproj"), @"
[package]
name = "Rt6"
version = "0.1.0"

[build]
sources = ["Plat.clef", "Main.clef"]
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt6Dir "Plat.clef"), @"
module Plat

[<FidelityExtern("kernel32", "GetCurrentProcessId", Ret = Sint32)>]
val win_pid () : int

let getPidPos () : int =
    let p = win_pid ()
    if p > 0 then 1 else 0
"@)
    [System.IO.File]::WriteAllText((Join-Path $rt6Dir "Main.clef"), @"
module Main
open Plat

[<EntryPoint>]
let main () : int =
    let direct = win_pid ()
    let via = getPidPos ()
    if direct > 0 && via = 1 then
        Console.writeln "PID_OK"
        0
    else
        Console.writeln "PID_BAD"
        1
"@)
    $rt6Exe = Join-Path $rt6Dir "rt6.exe"
    $out6 = (& $clefExe compile (Join-Path $rt6Dir "Rt6.fidproj") --no-cache -o $rt6Exe 2>&1 | Out-String)
    $rc6 = $LASTEXITCODE
    $run6 = if (Test-Path $rt6Exe) { (& $rt6Exe 2>&1 | Out-String).Trim() } else { "" }
    Assert-True ($rc6 -eq 0 -and $run6 -eq "PID_OK") "RT4-06: Cross-CGU extern C wrapper links & executes cleanly (rc=$rc6, got '$run6')"

} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`n=== Track 4 Red-Team Summary: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
