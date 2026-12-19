# Locked Red-to-Green Test Suite for BUG-087 .. BUG-091
# BUG-087: First-class CHandle<'T>, Option<CHandle<'T>>, FnPtr<'F>, Option<FnPtr<'F>> (spec/ffi-boundary.md)
#          + Farscape RFC 0008 conformant .clef emission that actually compiles cleanly with clef.exe
# BUG-088: ProofKernel disjunctive callee `ensure` postconditions eliminated on branch guards (r >= 0 vs r < 0)
# BUG-089: ProofKernel immutable `let endIdx = off + len` linear alias propagation & non-negative dominated sum safety
# BUG-090: ProofKernel `for`-loop monotonic accumulator synthesis (countUtf8Codepoints) + bounded constant-multiplier while invariant + unbounded overflow rejection
# BUG-091: Octet-array promotion (`memref<?xi8>`) preserved through record fields and `View.ofArray` / `View.slice` subviews
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_bug087_091_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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

function Run-Clef {
    param([string]$Tag, [string]$Src, [string[]]$CliArgs)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $out = (& $ClefExe compile $f @CliArgs 2>&1) -join "`n"
    return @{ Exit = $LASTEXITCODE; Text = $out; Path = $f }
}

Write-Host "=== Locked R2G Suite (BUG-087 .. BUG-091) ===" -ForegroundColor Cyan

# 1. BUG-087a: First-class CHandle<'T>, Option<CHandle<'T>>, FnPtr<'F>, Option<FnPtr<'F>> check & emit clean MLIR
Assert-Test "BUG087a_CHandle_FnPtr_CheckAndEmitMlir" {
    $src = @'
module TestBug087a

type SqliteDb = { Dummy: int }
type SqliteStmt = { Dummy: int }

[<FidelityExtern("sqlite3", "sqlite3_open_v2")>]
val sqlite3_open_handle ([<NullTerminated>] path: string) : Option<CHandle<SqliteDb>>

[<FidelityExtern("sqlite3", "sqlite3_close_v2", Ret = Sint32)>]
val sqlite3_close_handle (db: CHandle<SqliteDb>) : int

[<FidelityExtern("sqlite3", "sqlite3_trace_v2", Ret = Sint32)>]
val sqlite3_set_cb (db: CHandle<SqliteDb>) (cb: Option<FnPtr<CHandle<unit> -> int>>) : int

let roundTrip (h: Option<CHandle<SqliteDb>>) : int =
    match h with
    | Some db ->
        let _ = sqlite3_set_cb db None
        sqlite3_close_handle db
    | None -> -1

[<EntryPoint>]
let main (argv: string array) : int =
    let h = sqlite3_open_handle ":memory:"
    let _ = roundTrip h
    0
'@
    $mlir = Join-Path $tmpDir "bug087a.mlir"
    $r = Run-Clef "bug087a" $src @("--emit-mlir", "-o", $mlir, "--no-cache")
    if ($r.Exit -ne 0) { return "CHandle/FnPtr compile failed: $($r.Text)" }
    $txt = [System.IO.File]::ReadAllText($mlir)
    if ($txt -match 'unrealized_conversion_cast') { return "MLIR contains unrealized_conversion_cast" }
    if ($txt -notmatch 'func.func private @sqlite3_open_v2\([^)]*\) -> i64') { return "Expected i64 C boundary carrier for Option<CHandle<T>> return" }
    return ""
}

# 1b. BUG-087c: Farscape-emitted RFC 0008 .clef bindings compile cleanly with clef.exe (with structs, handles, callbacks, require)
Assert-Test "BUG087c_Farscape_Generated_Rfc0008_Compiles" {
    $src = @'
module FarscapeGeneratedSample

type SqliteDb = | SqliteDb

/// @farscape-abi AbiStruct(Size = 16, Align = 8)
type TimeSpec : struct(layout = Sequential) = {
    TvSec: int // AbiField(Offset = 0, Size = 8, Align = 8, Carrier = Sint64)
    TvNsec: int // AbiField(Offset = 8, Size = 8, Align = 8, Carrier = Sint64)
}

[<FidelityExtern("c", "clock_gettime", Ret = Sint32)>]
val clock_gettime ([<Abi(Sint32)>] clkId: int) ([<Abi(Struct("TimeSpec"))>] tp: outref<TimeSpec>) : int

[<FidelityExtern("sqlite3", "sqlite3_exec", Ret = Sint32)>]
/// @farscape-meta Fixed(4, OpaqueHandle, 0)
val sqlite3_exec (db: CHandle<SqliteDb>) ([<NullTerminated>] sql: string) ([<Callback(OpaqueHandle, OpaqueHandle, OpaqueHandle, Ret = Sint32)>] callback: option<FnPtr<CHandle<unit> -> CHandle<unit> -> CHandle<unit> -> int>>) (ctx: option<CHandle<unit>>) : int

[<FidelityExtern("c", "read", Ret = Sint64)>]
val c_read ([<Abi(Sint32)>] fd: int) ([<CountedBy("count"); Abi(Uint8)>] buf: outref<int array>) ([<Abi(Uint64)>] count: int) : int
    require (count >= 0)

[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $r = Run-Clef "bug087c" $src @("--check-only", "--analysis", "--no-cache")
    if ($r.Exit -ne 0) { return "Farscape-generated RFC 0008 .clef failed to compile: $($r.Text)" }
    return ""
}

# 2. BUG-087b: CHandle<'T> type safety & non-arithmetic / non-dereferenceable enforcement (negative checks)
Assert-Test "BUG087b_CHandle_TypeMismatch_And_NoArith_Rejected" {
    $badMismatch = @'
module TestBug087bMismatch
type DbA = { A: int }
type DbB = { B: int }
[<FidelityExtern("lib", "close_b", Ret = Sint32)>]
val closeB (h: CHandle<DbB>) : int
let bad (a: CHandle<DbA>) : int = closeB a
[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $r1 = Run-Clef "bug087b_mismatch" $badMismatch @("--check-only", "--no-cache")
    if ($r1.Exit -eq 0) { return "CHandle<DbA> was silently accepted as CHandle<DbB>!" }
    if ($r1.Text -match 'CCS0039') { return "Failed with CCS0039 UndefinedIdent instead of type mismatch!" }

    $badArith = @'
module TestBug087bArith
type DbA = { A: int }
let bad (a: CHandle<DbA>) : int = a + 1
[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $r2 = Run-Clef "bug087b_arith" $badArith @("--check-only", "--no-cache")
    if ($r2.Exit -eq 0) { return "Arithmetic on CHandle<DbA> was silently accepted!" }
    if ($r2.Text -match 'CCS0039') { return "Failed with CCS0039 UndefinedIdent instead of arithmetic type error!" }
    return ""
}

# 3. BUG-088: Disjunctive callee `ensure` postcondition eliminated on branch guard (`r >= 0` vs `r < 0`)
Assert-Test "BUG088_DisjunctiveCalleeEnsure_BranchElimination" {
    $src = @'
module TestBug088

let skipWs (buf: int array) (startPos: int) (srcLen: int) : int =
    require (srcLen >= 0 && srcLen <= buf.Length)
    ensure fun r -> 0 <= r && r <= srcLen
    let mutable p = if startPos < 0 then 0 elif startPos > srcLen then srcLen else startPos
    while p < srcLen && buf.[p] = 32 do
        invariant (0 <= p && p <= srcLen)
        decreases (srcLen - p)
        p <- p + 1
    p

let findByte (buf: int array) (fromIdx: int) (limit: int) (target: int) : int =
    ensure fun r -> r >= -1 && (r < 0 || (r >= fromIdx && r < limit))
    if fromIdx < 0 || fromIdx >= limit || limit > buf.Length then -1
    else
        let mutable p = fromIdx
        let mutable found = -1
        while p < limit && found < 0 do
            invariant (fromIdx <= p && p <= limit && (found = -1 || (found >= fromIdx && found < limit)))
            decreases (limit - p)
            if buf.[p] = target then found <- p
            p <- p + 1
        found

let scanComma (buf: int array) (vs: int) (ve: int) : int =
    if vs < 0 || vs >= ve || ve > buf.Length then 0
    else
        let comma = findByte buf vs ve 44
        let segEnd = if comma >= 0 then comma else ve
        skipWs buf vs segEnd

[<EntryPoint>]
let main (argv: string array) : int =
    let a : int array = [ 32; 65; 44; 66 ]
    let r = scanComma a 0 4
    Console.writeln (Format.int r)
    0
'@
    $r = Run-Clef "bug088" $src @("--check-only", "--analysis", "--no-cache")
    if ($r.Exit -ne 0) { return "Disjunctive callee ensure failed to discharge: $($r.Text)" }
    return ""
}

# 4. BUG-089: Immutable `let endIdx = off + len` linear alias + dominated non-negative sum `off + len <= src.Length`
Assert-Test "BUG089_ImmutableLetLinearAlias_And_DominatedSum" {
    $src = @'
module TestBug089

let scanPlain (buf: int array) (startPos: int) (srcLen: int) : int =
    require (srcLen >= 0 && srcLen <= buf.Length)
    ensure fun r -> 0 <= r && r <= srcLen
    let mutable p = if startPos < 0 then 0 elif startPos > srcLen then srcLen else startPos
    while p < srcLen && buf.[p] >= 32 do
        invariant (0 <= p && p <= srcLen)
        decreases (srcLen - p)
        p <- p + 1
    p

let countPlain (src: int array) (off: int) (len: int) : int =
    if off < 0 || len < 0 || off + len > src.Length then -1
    else
        let endIdx = off + len
        let mutable i = off
        let mutable total = 0
        while i < endIdx do
            invariant (off <= i && i <= endIdx)
            let safeEnd = scanPlain src i endIdx
            let runLen = safeEnd - i
            if runLen > 0 then
                i <- safeEnd
                total <- total + runLen
            else
                i <- i + 1
        total

[<EntryPoint>]
let main (argv: string array) : int =
    let a : int array = [ 65; 66; 10; 67 ]
    let r = countPlain a 0 4
    Console.writeln (Format.int r)
    0
'@
    $r = Run-Clef "bug089" $src @("--check-only", "--analysis", "--no-cache")
    if ($r.Exit -ne 0) { return "Immutable let linear alias failed to discharge: $($r.Text)" }
    return ""
}

# 5. BUG-090: `for`-loop monotonic accumulator (`countUtf8Codepoints`) + bounded mul while invariant + unbounded mul rejection
Assert-Test "BUG090_ForLoopMonotonicAccumulator_And_BoundedMul" {
    $okSrc = @'
module TestBug090Ok

let countUtf8Codepoints (buf: int array) (off: int) (len: int) : int =
    ensure fun r -> r >= 0
    if off < 0 || len <= 0 || off + len > buf.Length then 0
    else
        let mutable cps = 0
        for i in off .. off + len - 1 do
            if (buf.[i] &&& 192) <> 128 then
                cps <- cps + 1
        cps

let parseBoundedDecimal (buf: int array) (s: int) (e: int) : int =
    ensure fun r -> r >= -1
    if s < 0 || s >= e || e > buf.Length then -1
    else
        let mutable i = s
        let mutable v = 0
        let mutable ok = true
        while i < e && ok && v <= 100000000 do
            invariant (s <= i && i <= e && v >= 0 && v <= 1000000009)
            decreases (e - i)
            let d = buf.[i] - 48
            if d < 0 || d > 9 then ok <- false
            else v <- v * 10 + d
            i <- i + 1
        if ok then v else -1

[<EntryPoint>]
let main (argv: string array) : int =
    let a : int array = [ 49; 50; 51 ]
    let c = countUtf8Codepoints a 0 3
    let v = parseBoundedDecimal a 0 3
    Console.writeln (Format.int (c + v))
    0
'@
    $rOk = Run-Clef "bug090_ok" $okSrc @("--check-only", "--analysis", "--no-cache")
    if ($rOk.Exit -ne 0) { return "Valid for-loop accumulator / bounded mul failed: $($rOk.Text)" }

    # Soundness check (Cardinal Sin #7): unbounded `v >= 0` with `v <- v * 10 + d` CAN overflow i64 and MUST stay rejected!
    $badOverflow = @'
module TestBug090Bad
let badUnboundedMul (v0: int) (n: int) : int =
    require (v0 >= 0 && n >= 0)
    ensure fun r -> r >= 0
    let mutable v = v0
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n && v >= 0)
        v <- v * 10 + 1
        i <- i + 1
    v
[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $rBad = Run-Clef "bug090_bad" $badOverflow @("--check-only", "--analysis", "--no-cache")
    if ($rBad.Exit -eq 0) { return "SOUNDNESS REGRESSION: unbounded i64 v*10+1 was falsely proved >= 0!" }
    return ""
}

# 6. BUG-091: Octet-array promotion (`memref<?xi8>`) preserved in record fields AND View<int> subviews!
Assert-Test "BUG091_OctetPromotion_RecordField_And_ViewSubview" {
    $src = @'
module TestBug091

type SlabHolder = {
    Data: int array
}

let writeByte (h: SlabHolder) (i: int) (b: int) : unit =
    if i >= 0 && i < h.Data.Length then
        h.Data.[i] <- b &&& 255

let sumView (v: ReadOnlyView<int>) : int =
    let mutable s = 0
    for i in 0 .. v.Length - 1 do
        s <- s + v.[i]
    s

[<EntryPoint>]
let main (argv: string array) : int =
    let buf : int array = Array.zeroCreate 16
    let h : SlabHolder = { Data = buf }
    writeByte h 0 65
    writeByte h 1 66
    let v = View.ofArray h.Data
    let sub = View.slice 0 1 v
    let total = sumView (View.asReadOnly sub)
    Console.writeln (Format.int total)
    0
'@
    $mlir = Join-Path $tmpDir "bug091.mlir"
    $r = Run-Clef "bug091" $src @("--emit-mlir", "-o", $mlir, "--no-cache")
    if ($r.Exit -ne 0) { return "BUG091 compile failed: $($r.Text)" }
    $txt = [System.IO.File]::ReadAllText($mlir)
    if ($txt -notmatch 'func\.func @clef_sumView\(%v0: memref<\?xi8, strided<\[1\], offset: \?>>\)') {
        return "Expected ReadOnlyView<int> parameter in sumView to promote to memref<?xi8, strided<[1], offset: ?>>!"
    }
    if ($txt -notmatch 'memref\.cast %v\d+ : memref<\?xi8> to memref<\?xi8, strided<\[1\], offset: \?>>') {
        return "Expected record field h.Data and View.ofArray h.Data to promote to memref<?xi8> -> memref<?xi8, strided<[1], offset: ?>>!"
    }
    # Scope the demotion check to user `@clef_*` function bodies (excluding internal `@__phg_box_ref` spinlock helper).
    $userFns = [regex]::Matches($txt, '(?ms)func\.func @clef_[^\r\n]+\{.*?\n  \}') | ForEach-Object { $_.Value }
    $userMlir = ($userFns -join "`n")
    if ($userMlir -match 'memref<\?xi64, strided') {
        return "Octet view in user function was demoted to memref<?xi64, strided<...>>!"
    }
    # Also run native executable to verify runtime output = 65 + 66 = 131
    $exe = Join-Path $tmpDir "bug091.exe"
    $rExe = Run-Clef "bug091_exe" $src @("-o", $exe, "--no-cache")
    if ($rExe.Exit -ne 0) { return "BUG091 native build failed: $($rExe.Text)" }
    $out = ((& $exe 2>&1) -join "`n").Trim()
    if ($out -ne "131") { return "Expected runtime output 131, got '$out'" }
    return ""
}

# @spec-test: rule.ce.builder-resolved@0164, rule.ce.type-directed-dispatch@0164
Assert-Test "BUG153_ComputationStatements" {
    $statements = @("return x", "return! x", "let! y = x`n    y", "use! v = x`n    v", "do! x", "match! x with`n    | _ -> 1")
    foreach ($statement in $statements) {
        $r = Run-Clef "outside" "module Outside`nlet f (x: int) =`n    $statement" @("--check-only","--no-cache")
        if ($r.Exit -eq 0 -or $r.Text -notmatch "StatementOutsideComputationExpression" -or $r.Text -notmatch "outside\.clef:3:5") {
            return "outside $statement $($r.Text)"
        }
    }
    foreach ($statement in @("yield x", "yield! x")) {
        $r = Run-Clef "outside" "module Outside`nlet f (x: int) =`n    $statement" @("--check-only","--no-cache")
        if ($r.Exit -eq 0 -or $r.Text -notmatch "CLEF4051") { return "outside $statement $($r.Text)" }
    }
    $src = @'
module Inside
module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline Return (x: 'A) : 'A = x
    let inline ReturnFrom (x: 'A) : 'A = x
let f (x: int) : int =
    IdCe {
        let! y = x
        return y
    }
let g (x: int) : int =
    IdCe { return! x }
let h (x: int) = seq { yield x }
'@
    $r = Run-Clef "inside" $src @("--check-only","--no-cache")
    if ($r.Exit -ne 0) { return $r.Text }
    return ""
}

# @spec-test: rule.match.other-arms-not-evaluated@0030
Assert-Test "BUG131_DemandOnlySelectedArm" {
    $src = @'
module Demand
let bump (i: int) : int =
    Console.writeln "bump"
    i
let side = bump 3
let left (x: int) : int =
    match x with
    | 0 -> side
    | _ -> 7
let right (x: int) : int =
    match x with
    | 0 -> 9
    | _ -> side + 1
[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln $"{left 1}"
    Console.writeln $"{right 0}"
    Console.writeln $"{left 0}"
    0
'@
    $exe = Join-Path $tmpDir "demand.exe"
    $r = Run-Clef "demand" $src @("--no-cache","-o",$exe)
    if ($r.Exit -ne 0) { return $r.Text }
    $result = (& $exe 2>&1) -join ","
    if ($LASTEXITCODE -ne 0 -or $result -cne "7,9,bump,3") { return "arm evaluation order $result" }
    return ""
}

Assert-Test "BUG125_DistinctBinders" {
    $src = @'
module Bug125

let later (dst: int array) (n: int) : int =
    require (0 <= n && n <= 1000)
    dst.[0] <- n
    let n = 5
    dst.[0] + n

let laterM (dst: int array) (n: int) : int =
    require (0 <= n && n <= 1000)
    dst.[0] <- n
    let m = 5
    dst.[0] + m

let comp (xs: int array) : int =
    let dst : int array = Array.zeroCreate 1
    let x = 5
    let ys = [ for x in xs -> (dst.[0] <- x; x) ]
    dst.[0]

let compQ (xs: int array) : int =
    let dst : int array = Array.zeroCreate 1
    let x = 5
    let ys = [ for q in xs -> (dst.[0] <- q; q) ]
    dst.[0]

[<EntryPoint>]
let main (_argv: string array) : int =
    let a : int array = Array.zeroCreate 1
    let b : int array = Array.zeroCreate 1
    let xs : int array = Array.create 2 300
    Console.writeln $"{later a 300} {laterM b 300} {comp xs} {compQ xs}"
    0
'@
    $exe = Join-Path $tmpDir "binders.exe"
    $r = Run-Clef "binders" $src @("--no-cache","-o",$exe)
    if ($r.Exit -ne 0) { return $r.Text }
    $result = (& $exe 2>&1) -join ","
    if ($LASTEXITCODE -ne 0 -or $result -ne "305 305 300 300") { return "shadowed names $result" }
    return ""
}

# @spec-test: rule.width-inference.no-silent-overflow@0234
Assert-Test "BUG132_EnumOperandWidth" {
    $src = @'
module Width
type E = | A = 0 | B = 1
let inlineRead (a: int array) : E = enum<E>(a.[0] &&& 1)
let namedRead (a: int array) : E =
    let v = a.[0] &&& 1
    enum<E>(v)
let wide (a: int array) (n: int) : E =
    enum<E>((a.[0] <- n; a.[0] &&& 1))
[<EntryPoint>]
let main (_argv: string array) : int =
    let a : int array = Array.create 4 3
    let b : int array = Array.zeroCreate 1
    let v = wide b 300
    Console.writeln $"{int (inlineRead a)} {int (namedRead a)} {int v} {b.[0]}"
    0
'@
    # @spec-test: rule.bitwise.and-value@0050
    foreach ($value in @("a.[0]", "a.[0] &&& 1023", "a.[0] &&& n")) {
        $bad = $src.Replace("n; a.[0] &&& 1", "n; $value")
        $ir = Join-Path $tmpDir "unproved.mlir"
        $r = Run-Clef "badwidth" $bad @("--no-cache","--emit-ir","-o",$ir)
        if ($r.Exit -eq 0 -or (Test-Path $ir) -or $r.Text -notmatch "CCS8482|CCS8483") { return "unproved conversion $value $($r.Text)" }
    }
    $exe = Join-Path $tmpDir "width.exe"
    $r = Run-Clef "width" $src @("--no-cache","-o",$exe)
    if ($r.Exit -ne 0) { return $r.Text }
    $result = (& $exe 2>&1) -join ","
    if ($LASTEXITCODE -ne 0 -or $result -ne "1 1 0 300") { return "read and write widths $result" }
    return ""
}

# @spec-test: rule.width-inference.boundary-coverage@0170, rule.width-inference.unbounded-refused@0170
# BUG-112/113. Synthetic external declarations are never linked or run.
$carriers = [ordered]@{ Uint8=@(0,255); Sint8=@(-128,127); Uint16=@(0,65535); Sint16=@(-32768,32767); Uint32=@(0,4294967295); Sint32=@(-2147483648,2147483647) }
foreach ($carrier in $carriers.Keys) {
    Assert-Test "BUG113_$carrier" {
        $lo, $hi = $carriers[$carrier]
        $header = @"
module Bounds
[<FidelityExtern("c", "take_value", Ret = Sint32)>]
val take ([<Abi($carrier)>] value: int) : int
let call (x: int) : int =
"@
        $check = @("--check-only", "--analysis", "--no-cache")
        foreach ($v in @($lo, $hi, ($lo - 1), ($hi + 1))) {
            $r = Run-Clef "boundary" "$header`n    take ($v)" $check
            if ($v -lt $lo -or $v -gt $hi) {
                if ($r.Exit -eq 0 -or $r.Text -notmatch "CLEF3064" -or $r.Text -match "ArrayIndexBounds" -or $r.Text -notmatch "1 violated") { return "value $v should fail $($r.Text)" }
            } elseif ($r.Exit -ne 0 -or $r.Text -notmatch "1/1 discharged") { return "endpoint $v should fit $($r.Text)" }
        }
        foreach ($body in @("    require (x >= $lo && x <= $hi)`n    take x", "    take (x &&& $hi)")) {
            $r = Run-Clef "bounded" "$header`n$body" $check
            if ($r.Exit -ne 0 -or $r.Text -notmatch "1/1 discharged") { return "bounded argument $($r.Text)" }
        }
        foreach ($premise in @("", "    require (x >= $lo)", "    require (x <= $hi)")) {
            $src = "$header`n$premise`n    take x"
            $r = Run-Clef "partial" $src $check
            if ($r.Exit -ne 0 -or $r.Text -notmatch "0/1 discharged \(0 violated, 1 pending\)") { return "missing endpoint $($r.Text)" }
            $ir = Join-Path $tmpDir "partial.mlir"
            $r = Run-Clef "partial" $src @("--emit-ir","--no-cache","-o",$ir)
            if ($r.Exit -eq 0 -or $r.Text -notmatch "CLEF3065" -or (Test-Path $ir)) { return "unbounded emission $($r.Text)" }
        }
        return ""
    }
}

Assert-Test "BUG112_113_external_evidence" {
    $header = @'
module Two
[<FidelityExtern("c", "read_byte", Ret = Uint8)>]
val read ([<Abi(Sint64)>] a: int) : int
[<FidelityExtern("c", "takes_bytes", Ret = Sint32)>]
val take ([<Abi(Uint8)>] a: int) ([<Abi(Uint8)>] b: int) : int
let invoke (x: int) : int =
'@
    $cases = @(
        @{ Name="alias"; Body="let y = read x`n    let z = y`n    take z 255"; Error="" }
        @{ Name="mutated"; Body="let mutable y = read x`n    y <- x`n    take y 255"; Error="CLEF3065" }
        @{ Name="mutatedOverflow"; Body="let mutable y = read x`n    y <- 256`n    take y 255"; Error="CLEF3064" }
        @{ Name="second"; Body="take 1 300"; Error="CLEF3064" }
        @{ Name="first"; Body="take (-1) 255"; Error="CLEF3064" }
        @{ Name="mixed"; Body="take (x &&& 255) x"; Error="CLEF3065" }
        @{ Name="both"; Body="take (read x) (x &&& 255)"; Error="" }
    )
    foreach ($case in $cases) {
        $ir = Join-Path $tmpDir "$($case.Name).mlir"
        $r = Run-Clef "two" "$header`n    $($case.Body)" @("--emit-ir","--no-cache","--smt","--analysis","-o",$ir)
        if ($case.Error) {
            if ($r.Exit -eq 0 -or $r.Text -notmatch $case.Error -or (Test-Path $ir)) { return "$($case.Name) $($r.Text)" }
        } elseif ($r.Exit -ne 0 -or !(Test-Path $ir) -or $r.Text -notmatch "2/2 discharged" -or $r.Text -notmatch "clef --smt: cvc5 (checked 2 of 2|unavailable or failed)") {
            return "$($case.Name) $($r.Text)"
        }
    }
    return ""
}

Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "R2G Summary: pass=$script:pass fail=$script:fail" -ForegroundColor Cyan
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
