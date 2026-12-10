#Requires -Version 7.0
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$clefExe = if ($env:CLEF_EXE) { $env:CLEF_EXE } else { Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe' }
if (-not (Test-Path -LiteralPath $clefExe)) {
    throw "Clef compiler not found at: $clefExe"
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_escape_r2g_" + $PID)
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$passed = 0
$failed = 0

function Run-Test([string]$name, [scriptblock]$body) {
    try {
        & $body
        Write-Host "  [PASS] $name"
        $script:passed++
    } catch {
        Write-Host "  [FAIL] $name : $($_.Exception.Message)"
        $script:failed++
    }
}

function Emit-Mlir([string]$name, [string]$src) {
    $path = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($path, $src)
    $out = & $clefExe compile $path --emit-ir 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "emit-ir failed (exit $LASTEXITCODE): $($out -join "`n")"
    }
    return ($out -join "`n")
}

function Compile-And-Run([string]$name, [string]$src) {
    $path = Join-Path $tmpDir "$name.clef"
    $exe  = Join-Path $tmpDir "$name.exe"
    [System.IO.File]::WriteAllText($path, $src)
    $cOut = & $clefExe compile $path -o $exe 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "compile failed (exit $LASTEXITCODE): $($cOut -join "`n")"
    }
    $rOut = & $exe 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "run failed (exit $LASTEXITCODE): $($rOut -join "`n")"
    }
    return (($rOut -join "`n").Trim())
}

function Extract-FnMlir([string]$mlir, [string]$fnName) {
    $pat = "(?ms)func\.func @clef_$fnName\b.*?^\s*\}"
    $m = [regex]::Match($mlir, $pat)
    if (-not $m.Success) { throw "Function @clef_$fnName not found in MLIR" }
    return $m.Value
}

Write-Host "=== Escape Analysis & Stack-Alloca Promotion R2G Suite ==="

# E1: Record field escape must allocate on heap (no memref.alloca) and survive stack clobber
Run-Test "E1_record_field_escape" {
    $src = @'
module E1
type Box = { Tag: int; Data: int array }
let makeBox (x: int) : Box =
    let meta : int array = Array.zeroCreate 12
    meta.[0] <- x
    meta.[11] <- x + 7
    { Tag = 1; Data = meta }
let clobberStack (n: int) : int =
    let tmp : int array = Array.zeroCreate 32
    tmp.[0] <- n * 3
    tmp.[31] <- n * 5
    tmp.[0] + tmp.[31]
[<EntryPoint>]
let main (_: string array) : int =
    let b = makeBox 42
    let _ = clobberStack 999
    Console.writeln (String.concat2 (Format.int b.Data.[0]) (String.concat2 ":" (Format.int b.Data.[11])))
    0
'@
    $mlir = Emit-Mlir "e1" $src
    $fnIr = Extract-FnMlir $mlir "makeBox"
    if ($fnIr -match 'memref\.alloca\(\) : memref<12xi64>') {
        throw "Escaping record field array was unsafely stack-promoted to memref.alloca!"
    }
    $got = Compile-And-Run "e1" $src
    if ($got -ne "42:49") { throw "Expected '42:49', got '$got'" }
}

# E2: Escaping local array inside `check (...) else <record>` MUST NOT be stack-promoted!
Run-Test "E2_check_else_record_escape" {
    $src = @'
module E2
type Box = { Tag: int; Data: int array }
let makeOrFallback (x: int) : Box =
    let fallback : int array = Array.zeroCreate 8
    fallback.[0] <- 777
    fallback.[7] <- 888
    check (x > 0) then
        let ok : int array = Array.zeroCreate 8
        ok.[0] <- x
        { Tag = 0; Data = ok }
    else { Tag = 1; Data = fallback }
let clobberStack (n: int) : int =
    let tmp : int array = Array.zeroCreate 32
    tmp.[0] <- n
    tmp.[7] <- n + 1
    tmp.[0] + tmp.[7]
[<EntryPoint>]
let main (_: string array) : int =
    let b = makeOrFallback 0
    let _ = clobberStack 123456
    Console.writeln (String.concat2 (Format.int b.Data.[0]) (String.concat2 ":" (Format.int b.Data.[7])))
    0
'@
    $mlir = Emit-Mlir "e2" $src
    $fnIr = Extract-FnMlir $mlir "makeOrFallback"
    if ($fnIr -match 'memref\.alloca\(\) : memref<8xi64>') {
        throw "Escaping array in check-else branch was unsafely stack-promoted to memref.alloca!"
    }
    $got = Compile-And-Run "e2" $src
    if ($got -ne "777:888") { throw "Expected '777:888', got '$got'" }
}

# E3: Callee escaping array parameter inside `check (...) else arr` MUST taint fnEscMask!
Run-Test "E3_check_else_param_escape" {
    $src = @'
module E3
let idViaCheck (arr: int array) (x: int) : int array =
    check (x > 0) then
        let fresh : int array = Array.zeroCreate 8
        fresh.[0] <- x
        fresh
    else arr
let callIdViaCheck (x: int) : int array =
    let local : int array = Array.zeroCreate 8
    local.[0] <- 999
    local.[3] <- 555
    idViaCheck local x
let clobberStack (n: int) : int =
    let tmp : int array = Array.zeroCreate 32
    tmp.[0] <- n
    tmp.[3] <- n + 1
    tmp.[0] + tmp.[3]
[<EntryPoint>]
let main (_: string array) : int =
    let a = callIdViaCheck 0
    let _ = clobberStack 444444
    Console.writeln (String.concat2 (Format.int a.[0]) (String.concat2 ":" (Format.int a.[3])))
    0
'@
    $mlir = Emit-Mlir "e3" $src
    $fnIr = Extract-FnMlir $mlir "callIdViaCheck"
    if ($fnIr -match 'memref\.alloca\(\) : memref<8xi64>') {
        throw "Array passed to callee escaping via check-else was unsafely stack-promoted to memref.alloca!"
    }
    $got = Compile-And-Run "e3" $src
    if ($got -ne "999:555") { throw "Expected '999:555', got '$got'" }
}

# E4: [<Struct>] payload DU escaping via `check (...) else d` MUST be rejected with CCS8023!
Run-Test "E4_check_else_struct_du_escape_ccs8023" {
    $src = @'
module E4
[<Struct>]
type Small =
    | Empty
    | Leaf of int
let badEscape (x: int) (defVal: Small) : Small =
    let d = Leaf 42
    check (x > 0) then defVal else d
[<EntryPoint>]
let main (_: string array) : int =
    0
'@
    $path = Join-Path $tmpDir "e4.clef"
    [System.IO.File]::WriteAllText($path, $src)
    $out = & $clefExe compile $path --check-only --diag-format json 2>&1
    $exit = $LASTEXITCODE
    $txt = $out -join "`n"
    if ($exit -eq 0 -or ($txt -notmatch 'CCS8023')) {
        throw "Expected CCS8023 [StructDuEscape] for [<Struct>] DU escaping via check-else, got exit=$exit out=$txt"
    }
}

# E5: Escapes through tuple, Option/Result, lambda capture, and transitive alias MUST all heap-allocate
Run-Test "E5_tuple_option_lambda_alias_escape" {
    $src = @'
module E5
let escTuple (x: int) : int * int array =
    let a : int array = Array.zeroCreate 4
    a.[0] <- x
    (x, a)
let escOption (x: int) : Option<int array> =
    let a : int array = Array.zeroCreate 4
    a.[0] <- x + 1
    Some a
let escAlias (x: int) : int array =
    let a : int array = Array.zeroCreate 4
    a.[0] <- x + 2
    let b = a
    b
let escLambda (x: int) : unit -> int =
    let a : int array = Array.zeroCreate 4
    a.[0] <- x + 3
    fun () -> a.[0]
let clobber (n: int) : int =
    let t : int array = Array.zeroCreate 32
    t.[0] <- n
    t.[0]
[<EntryPoint>]
let main (_: string array) : int =
    let (_, a1) = escTuple 10
    let a2 = match escOption 10 with | Some v -> v | None -> Array.zeroCreate 1
    let a3 = escAlias 10
    let fn4 = escLambda 10
    let _ = clobber 777777
    let v4 = fn4 ()
    Console.writeln (String.concat2 (Format.int (a1.[0] + a2.[0] + a3.[0] + v4)) "")
    0
'@
    $mlir = Emit-Mlir "e5" $src
    foreach ($fn in @("escTuple", "escOption", "escAlias", "escLambda")) {
        $fnIr = Extract-FnMlir $mlir $fn
        if ($fnIr -match 'memref\.alloca\(\) : memref<4xi64>') {
            throw "Function $fn unsafely stack-promoted escaping array to memref.alloca!"
        }
    }
    $got = Compile-And-Run "e5" $src
    if ($got -ne "46") { throw "Expected '46', got '$got'" }
}

# E6: Positive regression — strictly local non-escaping scratch array MUST STILL stack-promote to memref.alloca
Run-Test "E6_local_scratch_still_stack_promotes" {
    $src = @'
module E6
let helperRead (buf: int array) : int =
    if buf.Length >= 2 then buf.[0] + buf.[1] else 0
let localOnly (x: int) : int =
    let scratch : int array = Array.zeroCreate 8
    scratch.[0] <- x
    scratch.[1] <- x + 5
    helperRead scratch
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (localOnly 20))
    0
'@
    $mlir = Emit-Mlir "e6" $src
    $fnIr = Extract-FnMlir $mlir "localOnly"
    if ($fnIr -notmatch 'memref\.alloca\(\) : memref<8xi64>') {
        throw "Strictly local scratch array failed to stack-promote to memref.alloca!"
    }
    $got = Compile-And-Run "e6" $src
    if ($got -ne "45") { throw "Expected '45', got '$got'" }
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Summary: passed=$passed, failed=$failed"
if ($failed -gt 0) { exit 1 }
exit 0
