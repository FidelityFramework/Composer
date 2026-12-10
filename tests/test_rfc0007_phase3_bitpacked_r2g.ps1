param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $ClefExe)) { throw "ClefExe not found: $ClefExe" }

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_rfc0007_p3_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

$passed = 0
$failed = 0

function Run-Cmd([string]$ArgsStr) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    $psi.Arguments = $ArgsStr
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $p = [System.Diagnostics.Process]::Start($psi)
    $out = $p.StandardOutput.ReadToEnd() + "`n" + $p.StandardError.ReadToEnd()
    $p.WaitForExit()
    return @{ Code = $p.ExitCode; Output = $out }
}

function Run-Check([string]$Name, [string]$Code) {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    [System.IO.File]::WriteAllText($file, $Code, (New-Object System.Text.UTF8Encoding($false)))
    return Run-Cmd "compile `"$file`" --check-only --analysis --no-cache"
}

function Expect-Fail([string]$Name, [string]$Code, [string]$ExpectedDiag) {
    $r = Run-Check $Name $Code
    $noSyntax = ($r.Output -notmatch 'CCS0010')
    $hasDiag = ($r.Output -match $ExpectedDiag)
    if ($r.Code -ne 0 -and $noSyntax -and $hasDiag) {
        Write-Host "  [PASS] $Name ($ExpectedDiag)" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "  [FAIL] $Name (rc=$($r.Code), expected=$ExpectedDiag, noSyntax=$noSyntax)" -ForegroundColor Red
        $snip = ($r.Output -replace "`r?`n", " ")
        if ($snip.Length -gt 240) { $snip = $snip.Substring(0, 240) + "..." }
        Write-Host "         $snip"
        $script:failed++
    }
}

function Expect-PassAndRun([string]$Name, [string]$Code, [string]$ExpectedStdout, [string]$MlirMustMatch = "", [string]$MlirMustNotMatch = "") {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    $exe = Join-Path $tmpRoot ($Name + ".exe")
    $mlir = Join-Path $tmpRoot ($Name + ".mlir")
    $js = Join-Path $tmpRoot ($Name + ".mjs")
    [System.IO.File]::WriteAllText($file, $Code, (New-Object System.Text.UTF8Encoding($false)))
    $rc = Run-Cmd "compile `"$file`" --check-only --analysis --no-cache"
    if ($rc.Code -ne 0 -or $rc.Output -notmatch 'check: OK') {
        Write-Host "  [FAIL] $Name (check-only failed rc=$($rc.Code))" -ForegroundColor Red
        $snip = ($rc.Output -replace "`r?`n", " ")
        if ($snip.Length -gt 240) { $snip = $snip.Substring(0, 240) + "..." }
        Write-Host "         $snip"
        $script:failed++
        return
    }
    $rm = Run-Cmd "compile `"$file`" --emit-mlir -o `"$mlir`" --no-cache"
    if ($rm.Code -ne 0 -or -not (Test-Path $mlir)) {
        Write-Host "  [FAIL] $Name (emit-mlir failed)" -ForegroundColor Red
        $script:failed++
        return
    }
    $mlirTxt = [System.IO.File]::ReadAllText($mlir)
    if ($mlirTxt -match 'unrealized_conversion_cast') {
        Write-Host "  [FAIL] $Name (MLIR leaked unrealized_conversion_cast)" -ForegroundColor Red
        $script:failed++
        return
    }
    if ($MlirMustMatch -ne "" -and $mlirTxt -notmatch $MlirMustMatch) {
        Write-Host "  [FAIL] $Name (MLIR missing expected '$MlirMustMatch')" -ForegroundColor Red
        $script:failed++
        return
    }
    if ($MlirMustNotMatch -ne "" -and $mlirTxt -match $MlirMustNotMatch) {
        Write-Host "  [FAIL] $Name (MLIR unexpectedly matched '$MlirMustNotMatch')" -ForegroundColor Red
        $script:failed++
        return
    }
    $rb = Run-Cmd "compile `"$file`" -o `"$exe`" --no-cache"
    if ($rb.Code -ne 0 -or -not (Test-Path $exe)) {
        Write-Host "  [FAIL] $Name (native compile failed rc=$($rb.Code))" -ForegroundColor Red
        $script:failed++
        return
    }
    $runOut = (& $exe | Out-String).Trim()
    if ($runOut -ne $ExpectedStdout) {
        Write-Host "  [FAIL] $Name (native stdout='$runOut', expected='$ExpectedStdout')" -ForegroundColor Red
        $script:failed++
        return
    }
    $rj = Run-Cmd "compile `"$file`" --target jsir -o `"$js`" --no-cache"
    if ($rj.Code -ne 0 -or -not (Test-Path $js)) {
        Write-Host "  [FAIL] $Name (JSIR compile failed rc=$($rj.Code))" -ForegroundColor Red
        $script:failed++
        return
    }
    $jsOut = (& node $js | Out-String).Trim()
    if ($jsOut -ne $ExpectedStdout) {
        Write-Host "  [FAIL] $Name (JSIR stdout='$jsOut', expected='$ExpectedStdout')" -ForegroundColor Red
        $script:failed++
        return
    }
    Write-Host "  [PASS] $Name (Check + MLIR + Native + JSIR = '$runOut')" -ForegroundColor Green
    $script:passed++
}

Write-Host "=== RFC 0007 Phase 3: LayoutKind.BitPacked Settlement & Multi-Target Lowering ==="

# P3-01: Flagship FnMeta (W=23, C=32): pack, read, copy-update, 1-op = and <, zero i23 memref!
Expect-PassAndRun "P3_01_FlagshipFnMetaBitPacked" @"
module M
type AbiKind =
    | Void = 0
    | I32 = 1
    | I64 = 2
[<Struct>] type ModId = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
[<Struct>] type Arity = { Raw: int } invariant (0 <= Raw && Raw <= 255)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type FnMeta = {
    AbiRet    : AbiKind
    Owner     : ModId
    IsGeneric : bool
    Arity     : Arity
}
let ownerOf (m: FnMeta) : int =
    ensure fun r -> 1 <= r && r <= 4095
    m.Owner.Raw
let cmpMeta (a: FnMeta) (b: FnMeta) : int =
    if a = b then 0
    elif a < b then -1
    else 1
[<EntryPoint>]
let main () : int =
    let m0 = { AbiRet = AbiKind.I32; Owner = { Raw = 42 }; IsGeneric = true; Arity = { Raw = 7 } }
    let m1 = { m0 with Owner = { Raw = 100 }; IsGeneric = false }
    let eq0 = if m0 = m0 then 1 else 0
    let c01 = cmpMeta m0 m1
    let c10 = cmpMeta m1 m0
    let gen0 = if m0.IsGeneric then 1 else 0
    let gen1 = if m1.IsGeneric then 1 else 0
    Console.writeln $"{int m0.AbiRet}:{ownerOf m0}:{gen0}:{m0.Arity.Raw}|{int m1.AbiRet}:{ownerOf m1}:{gen1}:{m1.Arity.Raw}|{eq0}:{c01}:{c10}"
    0
"@ "1:42:1:7|1:100:0:7|1:-1:1" "arith\.cmpi ult" "memref<\?xi23>"

# P3-02: Negative biased range [-8, 7] (4b biased +8): lexicographic `<` matches exact signed order on CPU & JSIR!
Expect-PassAndRun "P3_02_NegativeBiasedLexOrder" @"
module M
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type SignedPair = {
    X : int
    Y : int
} invariant (-8 <= X && X <= 7 && -4 <= Y && Y <= 3)
let isLt (a: SignedPair) (b: SignedPair) : int =
    if a < b then 1 else 0
[<EntryPoint>]
let main () : int =
    let a = { X = -8; Y = 3 }
    let b = { X = -1; Y = -4 }
    let c = { X = 0; Y = -4 }
    let d = { X = 0; Y = 2 }
    let e = { X = 7; Y = 3 }
    let sum = a.X + a.Y + b.X + b.Y + e.X + e.Y
    Console.writeln $"{sum}|{isLt a b}:{isLt b c}:{isLt c d}:{isLt d e}:{isLt e a}:{isLt c c}"
    0
"@ "0|1:1:1:1:0:0" "arith\.cmpi ult"

# P3-03: Singleton 0-bit field + W=32 (exact 32-bit unsigned) + W=48 (i64 / BigInt on JSIR!)
Expect-PassAndRun "P3_03_WidthBoundaries32And48AndSingleton" @"
module M
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type Packed32 = {
    Hi  : int
    Pin : int
    Lo  : int
} invariant (0 <= Hi && Hi <= 65535 && 5 <= Pin && Pin <= 5 && 0 <= Lo && Lo <= 65535)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type Packed48 = {
    A : int
    B : int
    C : int
} invariant (0 <= A && A <= 65535 && 0 <= B && B <= 65535 && 0 <= C && C <= 65535)
[<EntryPoint>]
let main () : int =
    let p32a = { Hi = 60000; Pin = 5; Lo = 123 }
    let p32b = { Hi = 65535; Pin = 5; Lo = 1 }
    let p48a = { A = 50000; B = 1000; C = 7 }
    let p48b = { p48a with B = 2000 }
    let lt32 = if p32a < p32b then 1 else 0
    let lt48 = if p48a < p48b then 1 else 0
    Console.writeln $"{p32a.Hi}:{p32a.Pin}:{p32a.Lo}:{lt32}|{p48b.A}:{p48b.B}:{p48b.C}:{lt48}"
    0
"@ "60000:5:123:1|50000:2000:7:1" "arith\.cmpi ult"

# P3-04: Cardinal Sin #9 equivalent bound spellings settle identically (`1 <= X && X <= 255` vs `X >= 1 && 255 >= X` vs `0 < X && X < 256`)
Expect-PassAndRun "P3_04_CardinalSin9EquivalentBoundSpellings" @"
module M
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type SpA = { V: int } invariant (1 <= V && V <= 255)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type SpB = { V: int } invariant (V >= 1 && 255 >= V)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type SpC = { V: int } invariant (0 < V && V < 256)
[<EntryPoint>]
let main () : int =
    let a = { V = 1 }
    let b = { V = 128 }
    let c = { V = 255 }
    Console.writeln $"{a.V + b.V + c.V}"
    0
"@ "384"

# P3-05: Negative — unbounded int field fails closed with CCS8531 even when all callers pass small constants!
Expect-Fail "P3_05_Neg_UnboundedFieldLocalOnly" @"
module M
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type BadUnbounded = {
    Flag : bool
    Open : int
}
let mk () : BadUnbounded = { Flag = true; Open = 3 }
"@ "CCS8531"

# P3-06: Negative — W > 64 on CPU/JSIR rejected with CCS8532
Expect-Fail "P3_06_Neg_BitPackedWidthOverflow65" @"
module M
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type TooWide = {
    A : int
    B : int
    C : int
    D : int
    E : bool
} invariant (0 <= A && A <= 65535 && 0 <= B && B <= 65535 && 0 <= C && C <= 65535 && 0 <= D && D <= 65535)
"@ "CCS8532"

# P3-07: Negative — LayoutKind.BitPacked on non-[<Struct>] record rejected with CCS8533
Expect-Fail "P3_07_Neg_BitPackedOnRefRecord" @"
module M
[<StructLayout(LayoutKind.BitPacked)>]
type NotStruct = { Flag: bool }
"@ "CCS8533"

# P3-08: Negative — taking byref to sub-byte field `&m.IsGeneric` rejected with CCS8533
Expect-Fail "P3_08_Neg_SubByteFieldByref" @"
module M
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type Bits = { Flag: bool; Code: int } invariant (0 <= Code && Code <= 7)
let take (x: bool) : bool = x
let bad () : bool =
    let mutable b = { Flag = true; Code = 3 }
    let _ = &b.Flag
    b.Flag
"@ "CCS8533"

# P3-09: Negative — Array.zeroCreate on biased BitPacked excluding logical 0 rejected with CCS8530
Expect-Fail "P3_09_Neg_ZeroCreateBiasedBitPacked" @"
module M
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type CompactMonth = { Month: int } invariant (1 <= Month && Month <= 12)
let bad () : CompactMonth array = Array.zeroCreate<CompactMonth> 4
"@ "CCS8530"

# P3-10: Negative — out-of-range copy-and-update on BitPacked rejected with CCS8482
Expect-Fail "P3_10_Neg_BitPackedCopyUpdateOutOfRange" @"
module M
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type CompactMonth = { Month: int } invariant (1 <= Month && Month <= 12)
let bad (m: CompactMonth) : CompactMonth = { m with Month = 13 }
"@ "CCS8482"

# P3-11: FPGA CIRCT exact i<W> wire lowering (W=23 FnMeta AND W=72 > 64 admitted on FPGA!)
function Expect-FpgaMatch([string]$Name, [string]$Code, [string[]]$MustMatch) {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    $outMlir = Join-Path $tmpRoot ($Name + "_fpga.mlir")
    [System.IO.File]::WriteAllText($file, $Code, (New-Object System.Text.UTF8Encoding($false)))
    $r = Run-Cmd "compile `"$file`" --target fpga -o `"$outMlir`" --no-cache"
    if ($r.Code -ne 0 -or -not (Test-Path $outMlir)) {
        Write-Host "  [FAIL] $Name (fpga compile failed rc=$($r.Code))" -ForegroundColor Red
        $snip = ($r.Output -replace "`r?`n", " ")
        if ($snip.Length -gt 240) { $snip = $snip.Substring(0, 240) + "..." }
        Write-Host "         $snip"
        $script:failed++
        return
    }
    $txt = [System.IO.File]::ReadAllText($outMlir)
    foreach ($pat in $MustMatch) {
        if ($txt -notmatch $pat) {
            Write-Host "  [FAIL] $Name (FPGA IR missing '$pat')" -ForegroundColor Red
            $script:failed++
            return
        }
    }
    Write-Host "  [PASS] $Name (FPGA CIRCT exact-width wires)" -ForegroundColor Green
    $script:passed++
}

Expect-FpgaMatch "P3_11_FpgaExactWireBitPacked" @"
module M
type AbiKind =
    | Void = 0
    | I32 = 1
    | I64 = 2
[<Struct>] type ModId = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
[<Struct>] type Arity = { Raw: int } invariant (0 <= Raw && Raw <= 255)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type FnMeta = {
    AbiRet    : AbiKind
    Owner     : ModId
    IsGeneric : bool
    Arity     : Arity
}
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type WideBus72 = {
    A : int
    B : int
    C : int
    D : int
    E : int
} invariant (0 <= A && A <= 65535 && 0 <= B && B <= 65535 && 0 <= C && C <= 65535 && 0 <= D && D <= 65535 && 0 <= E && E <= 255)
let getIsGeneric (m: FnMeta) : bool = m.IsGeneric
let packWide (a: int) : WideBus72 =
    require (0 <= a && a <= 65535)
    { A = a; B = 1; C = 2; D = 3; E = 4 }
"@ @('in %m : i23', 'comb\.extract', '\(i23\) -> i1', 'out result : i72', 'comb\.concat')

Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Phase 3 Summary: $passed passed, $failed failed"
if ($failed -ne 0) { exit 1 }
