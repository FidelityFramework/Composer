# Differential Native CPU vs Google JSIR/Node Equivalence + Parallel Compile Hardening Suite
# Verifies:
#   1. Identical execution results between `--target cpu` (native x86-64, LLVMCodeGenLevelNone)
#      and `--target jsir` (Google jsir/jshir MLIR -> jsir_gen -> Node.js ES2022) across
#      arithmetic, signed/unsigned div/rem, pure & short-circuit &&/||, loops, records, DUs, options.
#   2. Concurrent multi-process `clef.exe compile` safety (4 parallel compiles, zero temp-file collisions).

param([string]$ClefExe = (Join-Path $PSScriptRoot '../.artifacts/clef.exe'))

$ErrorActionPreference = 'Stop'

$ComposerRoot = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path $ClefExe)) { throw "Missing compiler binary: $ClefExe" }

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_diff_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$hostMain = 'import {pathToFileURL} from "node:url"; const m = await import(pathToFileURL(process.argv[1])); process.exitCode = m.main([]);'
$passed = 0
$failed = 0

function Pass([string]$name) { $script:passed++; Write-Host "  [GREEN] $name" }
function Fail([string]$name, [string]$reason) { $script:failed++; Write-Host "  [RED]   $name -- $reason" }

try {
    # -------------------------------------------------------------------------
    # Test 1: Differential Native CPU vs JSIR/Node Execution Equivalence
    # -------------------------------------------------------------------------
    $diffClef = @'
module CpuVsJsirDiff

type Pair = { a: int; b: int }

type Expr =
    | Lit of int
    | Add of int * int
    | Neg of int

let gradeZero evalExpr (e: Expr) : int =
    match e with
    | Lit v -> v
    | Add (x, y) -> x + y
    | Neg v -> -v

let gradeZero testShortCircuit (arr: int array) (idx: int) (d: int) : int =
    // Must short-circuit (NOT trap when idx >= arr.Length or d = 0!)
    let okIdx = idx >= 0 && idx < arr.Length && arr.[idx] > 10
    let okDiv = d <> 0 && (100 / d) > 5
    // Pure total boolean ops (lowered branchless on CPU!)
    let pureBoth = (idx >= 0 && idx <= 10) || (d >= 1 && d <= 20)
    (if okIdx then 100 else 0) + (if okDiv then 10 else 0) + (if pureBoth then 1 else 0)

let gradeZero testLoopsAndArith (n: int) : int =
    let mutable s = 0
    for i = 1 to n do
        s <- s + (i * 4) / 2 + (i % 4)
    let mutable d = 0
    for j = n downto 1 do
        d <- d + j
    let p = { a = s; b = d }
    let p2 = { p with b = p.b + 7 }
    let negQ = (-17) / 4
    let negR = (-17) % 4
    let posQ = 19 / 4
    let posR = 19 % 4
    p2.a + p2.b + negQ * 10 + negR + posQ * 10 + posR

let gradeZero testOptions (x: int) : int =
    let o1 : option<int> = if x > 0 then Some (x * 3) else None
    let o2 : option<int> = None
    let v1 = match o1 with | Some k -> k | None -> -1
    let v2 = match o2 with | Some k -> k | None -> 9
    v1 + v2

#if FIDELITY
[<EntryPoint>]
#endif
let main (args: string array) : int =
    let arr = [| 5; 25; 8 |]
    let r1 = testShortCircuit arr 1 4
    let r2 = testShortCircuit arr 99 0
    let r3 = testShortCircuit arr (-1) 0
    let r4 = testLoopsAndArith 6
    let r5 = evalExpr (Lit 11) + evalExpr (Add (20, 22)) + evalExpr (Neg 5)
    let r6 = testOptions 7 + testOptions (-3)
    Console.writeln (Format.int r1)
    Console.writeln (Format.int r2)
    Console.writeln (Format.int r3)
    Console.writeln (Format.int r4)
    Console.writeln (Format.int r5)
    Console.writeln (Format.int r6)
    0
'@
    $srcPath = Join-Path $tmpDir 'diff.clef'
    $cpuExe = Join-Path $tmpDir 'diff_cpu.exe'
    $jsirMjs = Join-Path $tmpDir 'diff_jsir.mjs'
    [System.IO.File]::WriteAllText($srcPath, $diffClef, [System.Text.UTF8Encoding]::new($false))

    & $ClefExe compile $srcPath --target cpu -o $cpuExe 2>&1 | Out-Null
    $rcCpu = $LASTEXITCODE
    & $ClefExe compile $srcPath --target jsir -o $jsirMjs 2>&1 | Out-Null
    $rcJsir = $LASTEXITCODE

    if ($rcCpu -ne 0 -or $rcJsir -ne 0) {
        Fail "DIFF_01_CpuVsJsirEquivalence" "compile failed (cpu=$rcCpu, jsir=$rcJsir)"
    } else {
        $cpuOut = ((& $cpuExe 2>&1) | Out-String).Trim().Replace("`r`n", "`n")
        $cpuExit = $LASTEXITCODE
        $nodeOut = ((& node --input-type=module -e $hostMain $jsirMjs 2>&1) | Out-String).Trim().Replace("`r`n", "`n")
        $nodeExit = $LASTEXITCODE
        if ($cpuExit -eq 0 -and $nodeExit -eq 0 -and $cpuOut -eq $nodeOut -and $cpuOut.Length -gt 0) {
            Pass "DIFF_01_CpuVsJsirEquivalence ($($cpuOut -replace "`n", ', '))"
        } else {
            Fail "DIFF_01_CpuVsJsirEquivalence" "cpuExit=$cpuExit nodeExit=$nodeExit`n  CPU : $cpuOut`n  JSIR: $nodeOut"
        }
    }

    # -------------------------------------------------------------------------
    # Test 2: 4x Parallel Concurrent `clef.exe compile` Safety (PID Temp Prefix)
    # -------------------------------------------------------------------------
    $jobs = @()
    for ($k = 1; $k -le 4; $k++) {
        $pClef = Join-Path $tmpDir "par_$k.clef"
        $pExe = Join-Path $tmpDir "par_$k.exe"
        $expected = $k * 11
        $code = "module Par$k`n[<EntryPoint>]`nlet main (args: string array) : int =`n    Console.writeln (Format.int $expected)`n    0`n"
        [System.IO.File]::WriteAllText($pClef, $code, [System.Text.UTF8Encoding]::new($false))
        $jobs += Start-Job -ScriptBlock {
            param($exe, $src, $out, $exp)
            & $exe compile $src -o $out 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) { return "COMPILE_FAIL_$LASTEXITCODE" }
            $res = (& $out 2>&1 | Out-String).Trim()
            if ($LASTEXITCODE -ne 0 -or $res -ne "$exp") { return "RUN_FAIL_$res" }
            return "OK"
        } -ArgumentList $ClefExe, $pClef, $pExe, $expected
    }
    $results = $jobs | Wait-Job | Receive-Job
    $jobs | Remove-Job -Force
    $allOk = ($results.Count -eq 4) -and (($results | Where-Object { $_ -ne 'OK' }).Count -eq 0)
    if ($allOk) {
        Pass "HARDEN_02_Parallel4xCompileNoTempCollision"
    } else {
        Fail "HARDEN_02_Parallel4xCompileNoTempCollision" "results=$($results -join ', ')"
    }

    # -------------------------------------------------------------------------
    # Test 3: Alloca-Free NK_MATCH + Direct Negated-Comparison Inversion (CPU vs JSIR + IR Check)
    # -------------------------------------------------------------------------
    $matchClef = @'
module MatchAndNotCmpDiff

type Tok =
    | Num of int
    | Pair of int * int
    | Eof

let gradeZero evalTok (t: Tok) : int =
    match t with
    | Num n -> n * 3
    | Pair (a, b) -> a * 10 + b
    | _ -> -7

let gradeZero evalOpt (o: option<int>) : int =
    match o with
    | Some v -> v + 5
    | None -> -2

let gradeZero evalRes (r: Result<int, int>) : int =
    match r with
    | Ok v -> v * 4
    | Error e -> -e

let gradeZero evalGuarded (n: int) : int =
    match n with
    | x when x > 20 -> x + 100
    | x when x > 0 -> x + 10
    | _ -> 0

let gradeZero evalNotCmp (a: int) (b: int) : int =
    let c1 = if not (a = b) then 1 else 0
    let c2 = if not (a <> b) then 2 else 0
    let c3 = if not (a < b) then 4 else 0
    let c4 = if not (a <= b) then 8 else 0
    let c5 = if not (a > b) then 16 else 0
    let c6 = if not (a >= b) then 32 else 0
    let c7 = if not (not (a < b)) then 64 else 0
    c1 + c2 + c3 + c4 + c5 + c6 + c7

let bump (hits: int array) (x: int) : int =
    require (0 < hits.Length)
    hits.[0] <- hits.[0] + 1
    x + 1

#if FIDELITY
[<EntryPoint>]
#endif
let main (args: string array) : int =
    let r1 = evalTok (Num 9) + evalTok (Pair (4, 6)) + evalTok Eof
    let r2 = evalOpt (Some 11) + evalOpt None
    let r3 = evalRes (Ok 8) + evalRes (Error 3)
    let r4 = evalGuarded 25 + evalGuarded 7 + evalGuarded (-4)
    let r5 = evalNotCmp 3 5 + evalNotCmp 5 5 * 100 + evalNotCmp 7 5 * 10000
    let hits = [| 0 |]
    let r6 = (if not (bump hits 4 < 3) then 100 else 0) + hits.[0]
    Console.writeln (Format.int r1)
    Console.writeln (Format.int r2)
    Console.writeln (Format.int r3)
    Console.writeln (Format.int r4)
    Console.writeln (Format.int r5)
    Console.writeln (Format.int r6)
    0
'@
    $mSrc = Join-Path $tmpDir 'match_notcmp.clef'
    $mIr = Join-Path $tmpDir 'match_notcmp.mlir'
    $mCpu = Join-Path $tmpDir 'match_notcmp.exe'
    $mJs = Join-Path $tmpDir 'match_notcmp.mjs'
    [System.IO.File]::WriteAllText($mSrc, $matchClef, [System.Text.UTF8Encoding]::new($false))
    & $ClefExe compile $mSrc --emit-ir -o $mIr 2>&1 | Out-Null
    $rcIr = $LASTEXITCODE
    & $ClefExe compile $mSrc --target cpu -o $mCpu 2>&1 | Out-Null
    $rcMCpu = $LASTEXITCODE
    & $ClefExe compile $mSrc --target jsir -o $mJs 2>&1 | Out-Null
    $rcMJs = $LASTEXITCODE
    if ($rcIr -ne 0 -or $rcMCpu -ne 0 -or $rcMJs -ne 0) {
        Fail "DIFF_03_MatchAllocaFreeAndNotCmpInvert" "compile failed (ir=$rcIr cpu=$rcMCpu jsir=$rcMJs)"
    } else {
        $irText = [System.IO.File]::ReadAllText($mIr)
        $evalTokBlock = if ($irText -match '(?s)func\.func @clef_evalTok\(.*?\n  \}') { $matches[0] } else { '' }
        $evalOptBlock = if ($irText -match '(?s)func\.func @clef_evalOpt\(.*?\n  \}') { $matches[0] } else { '' }
        $evalResBlock = if ($irText -match '(?s)func\.func @clef_evalRes\(.*?\n  \}') { $matches[0] } else { '' }
        $hasAlloca = $evalTokBlock.Contains('memref.alloca') -or $evalOptBlock.Contains('memref.alloca') -or $evalResBlock.Contains('memref.alloca')
        $cOut = ((& $mCpu 2>&1) | Out-String).Trim().Replace("`r`n", "`n")
        $cExit = $LASTEXITCODE
        $nOut = ((& node --input-type=module -e $hostMain $mJs 2>&1) | Out-String).Trim().Replace("`r`n", "`n")
        $nExit = $LASTEXITCODE
        if (-not $hasAlloca -and $cExit -eq 0 -and $nExit -eq 0 -and $cOut -eq $nOut -and $cOut.EndsWith("101")) {
            Pass "DIFF_03_MatchAllocaFreeAndNotCmpInvert (0 match allocas, CPU=JSIR=$($cOut -replace "`n", ', '))"
        } else {
            Fail "DIFF_03_MatchAllocaFreeAndNotCmpInvert" "hasAlloca=$hasAlloca cExit=$cExit nExit=$nExit CPU=[$cOut] JSIR=[$nOut]"
        }
    }

    # -------------------------------------------------------------------------
    # Test 4: Deterministic 20-Case Randomized Expression Fuzzer (CPU vs JSIR/Node)
    # -------------------------------------------------------------------------
    $seed = [int64]6221122
    function NextRand([int]$bound) {
        $script:seed = ($script:seed * 1103515245 + 12345) -band 0x7FFFFFFF
        return [int]($script:seed % $bound)
    }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("module DiffFuzz20")
    for ($i = 0; $i -lt 20; $i++) {
        $a = (NextRand 40) - 15
        $b = (NextRand 30) - 10
        $c = (NextRand 20) + 1
        $k = NextRand 5
        $cmpOps = @('<', '<=', '>', '>=', '=', '<>')
        $op1 = $cmpOps[(NextRand 6)]
        $op2 = $cmpOps[(NextRand 6)]
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let gradeZero fuzz_$i (x: int) (y: int) : int =")
        [void]$sb.AppendLine("    let t1 = (x * $c + y) - ($a * 2)")
        [void]$sb.AppendLine("    let t2 = ((t1 &&& 255) ||| ($b &&& 31)) ^^^ ($i + 3)")
        [void]$sb.AppendLine("    let cond = (not (x $op1 y)) || (t1 $op2 t2)")
        [void]$sb.AppendLine("    let baseV = if cond then t1 + t2 else t1 - t2")
        [void]$sb.AppendLine("    match $k with")
        [void]$sb.AppendLine("    | 0 -> baseV + x")
        [void]$sb.AppendLine("    | 1 -> baseV - y")
        [void]$sb.AppendLine("    | 2 -> baseV * 2 + 1")
        [void]$sb.AppendLine("    | _ -> baseV + ($a + $b)")
    }
    [void]$sb.AppendLine("#if FIDELITY")
    [void]$sb.AppendLine("[<EntryPoint>]")
    [void]$sb.AppendLine("#endif")
    [void]$sb.AppendLine("let main (args: string array) : int =")
    for ($i = 0; $i -lt 20; $i++) {
        $x = (NextRand 25) - 12
        $y = (NextRand 25) - 12
        [void]$sb.AppendLine("    Console.writeln (Format.int (fuzz_$i ($x) ($y)))")
    }
    [void]$sb.AppendLine("    0")
    $fSrc = Join-Path $tmpDir 'fuzz20.clef'
    $fCpu = Join-Path $tmpDir 'fuzz20.exe'
    $fJs = Join-Path $tmpDir 'fuzz20.mjs'
    [System.IO.File]::WriteAllText($fSrc, $sb.ToString(), [System.Text.UTF8Encoding]::new($false))
    & $ClefExe compile $fSrc --target cpu -o $fCpu 2>&1 | Out-Null
    $rcFCpu = $LASTEXITCODE
    & $ClefExe compile $fSrc --target jsir -o $fJs 2>&1 | Out-Null
    $rcFJs = $LASTEXITCODE
    if ($rcFCpu -ne 0 -or $rcFJs -ne 0) {
        Fail "DIFF_04_Seeded20ExprFuzzer" "compile failed (cpu=$rcFCpu jsir=$rcFJs)"
    } else {
        $fcOut = ((& $fCpu 2>&1) | Out-String).Trim().Replace("`r`n", "`n")
        $fcExit = $LASTEXITCODE
        $fnOut = ((& node --input-type=module -e $hostMain $fJs 2>&1) | Out-String).Trim().Replace("`r`n", "`n")
        $fnExit = $LASTEXITCODE
        $lineCnt = ($fcOut -split "`n").Count
        if ($fcExit -eq 0 -and $fnExit -eq 0 -and $fcOut -eq $fnOut -and $lineCnt -eq 20) {
            Pass "DIFF_04_Seeded20ExprFuzzer (20/20 randomized functions bit-identical CPU == JSIR/Node)"
        } else {
            Fail "DIFF_04_Seeded20ExprFuzzer" "fcExit=$fcExit fnExit=$fnExit lines=$lineCnt`n  CPU : $fcOut`n  JSIR: $fnOut"
        }
    }

    # -------------------------------------------------------------------------
    # Test 5: Self-Operand Identities + Demand-Driven 23-Constant LICM Hoisting (CPU vs JSIR + IR Check)
    # -------------------------------------------------------------------------
    $licmClef = @'
module SelfAndLicmDiff

let gradeZero evalSelf (x: int) : int =
    let a = (x - x) + (x ^^^ x)
    let b = (x &&& x) + (x ||| x)
    let c = (if x = x then 1 else 0) + (if x <> x then 2 else 0) + (if x <= x then 4 else 0) + (if x < x then 8 else 0)
    a + b + c

let gradeZero evalLicm (n: int) : int =
    let buf = [| 3; 5; 7; 11; 13; 17; 19; 23 |]
    let mutable acc = 0
    for i = 0 to n do
        acc <- acc + buf.[0] + buf.[2] + buf.[5] + buf.[7] + (i * 16) + (i * 32) + 6 + 7 + 8
    acc

#if FIDELITY
[<EntryPoint>]
#endif
let main (args: string array) : int =
    let r1 = evalSelf 13 + evalSelf (-7)
    let r2 = evalLicm 5
    Console.writeln (Format.int r1)
    Console.writeln (Format.int r2)
    0
'@
    $lSrc = Join-Path $tmpDir 'licm_self.clef'
    $lIr = Join-Path $tmpDir 'licm_self.mlir'
    $lCpu = Join-Path $tmpDir 'licm_self.exe'
    $lJs = Join-Path $tmpDir 'licm_self.mjs'
    [System.IO.File]::WriteAllText($lSrc, $licmClef, [System.Text.UTF8Encoding]::new($false))
    & $ClefExe compile $lSrc --emit-ir -o $lIr 2>&1 | Out-Null
    $rcLIr = $LASTEXITCODE
    & $ClefExe compile $lSrc --target cpu -o $lCpu 2>&1 | Out-Null
    $rcLCpu = $LASTEXITCODE
    & $ClefExe compile $lSrc --target jsir -o $lJs 2>&1 | Out-Null
    $rcLJs = $LASTEXITCODE
    if ($rcLIr -ne 0 -or $rcLCpu -ne 0 -or $rcLJs -ne 0) {
        Fail "DIFF_05_SelfBinopAndLicmHoisting" "compile failed (ir=$rcLIr cpu=$rcLCpu jsir=$rcLJs)"
    } else {
        $lIrText = [System.IO.File]::ReadAllText($lIr)
        $evalLicmBlock = if ($lIrText -match '(?s)func\.func @clef_evalLicm\(.*?\n  \}') { $matches[0] } else { '' }
        # Inside scf.while body of evalLicm, loop-invariant constants 5/6/7/8/16/32 and indices 0/2/5/7 should be hoisted!
        $loopBody = if ($evalLicmBlock -match '(?s)\} do \{(.*)\}\s*\n\s*func\.return') { $matches[1] } else { '' }
        $inLoopConsts = ([regex]::Matches($loopBody, 'arith\.constant')).Count
        $lcOut = ((& $lCpu 2>&1) | Out-String).Trim().Replace("`r`n", "`n")
        $lcExit = $LASTEXITCODE
        $lnOut = ((& node --input-type=module -e $hostMain $lJs 2>&1) | Out-String).Trim().Replace("`r`n", "`n")
        $lnExit = $LASTEXITCODE
        if ($inLoopConsts -eq 0 -and $lcExit -eq 0 -and $lnExit -eq 0 -and $lcOut -eq $lnOut -and $lcOut.Length -gt 0) {
            Pass "DIFF_05_SelfBinopAndLicmHoisting (0 in-loop arith.constant, CPU=JSIR=$($lcOut -replace "`n", ', '))"
        } else {
            Fail "DIFF_05_SelfBinopAndLicmHoisting" "inLoopConsts=$inLoopConsts lcExit=$lcExit lnExit=$lnExit CPU=[$lcOut] JSIR=[$lnOut]"
        }
    }
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir
}

Write-Host "=== CPU-vs-JSIR DIFF & PARALLEL HARDENING: $passed GREEN / $failed RED ==="
if ($failed -gt 0) { exit 1 }
exit 0
