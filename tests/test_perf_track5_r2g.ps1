param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $ClefExe)) { throw "ClefExe not found: $ClefExe" }

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_track5_ntu_r2g_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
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
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    $p.WaitForExit()
    return @{ Code = $p.ExitCode; Output = ($outTask.Result + "`n" + $errTask.Result) }
}

function Expect-Fail([string]$Name, [string]$Code, [string]$ExpectedDiag) {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    [System.IO.File]::WriteAllText($file, $Code, (New-Object System.Text.UTF8Encoding($false)))
    $r = Run-Cmd "compile `"$file`" --check-only --analysis --no-cache"
    $noSyntax = ($r.Output -notmatch 'CCS0010')
    $hasDiag = ($r.Output -match $ExpectedDiag)
    if ($r.Code -ne 0 -and $noSyntax -and $hasDiag) {
        Write-Host "  [PASS] $Name ($ExpectedDiag)" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "  [FAIL] $Name (rc=$($r.Code), expected=$ExpectedDiag, noSyntax=$noSyntax)" -ForegroundColor Red
        $snip = ($r.Output -replace "`r?`n", " ")
        if ($snip.Length -gt 260) { $snip = $snip.Substring(0, 260) + "..." }
        Write-Host "         $snip"
        $script:failed++
    }
}

function Expect-PassAndMlir([string]$Name, [string]$Code, [string]$ExpectedStdout, [string[]]$MlirMustMatch = @(), [string[]]$MlirMustNotMatch = @(), [bool]$TestJsir = $true) {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    $exe = Join-Path $tmpRoot ($Name + ".exe")
    $mlir = Join-Path $tmpRoot ($Name + ".mlir")
    $js = Join-Path $tmpRoot ($Name + ".mjs")
    [System.IO.File]::WriteAllText($file, $Code, (New-Object System.Text.UTF8Encoding($false)))

    $rc = Run-Cmd "compile `"$file`" --check-only --analysis --no-cache"
    if ($rc.Code -ne 0 -or $rc.Output -notmatch 'check: OK') {
        Write-Host "  [FAIL] $Name (check-only failed rc=$($rc.Code))" -ForegroundColor Red
        $snip = ($rc.Output -replace "`r?`n", " ")
        if ($snip.Length -gt 260) { $snip = $snip.Substring(0, 260) + "..." }
        Write-Host "         $snip"
        $script:failed++
        return
    }
    $rm = Run-Cmd "compile `"$file`" --emit-ir -o `"$mlir`" --no-cache"
    if ($rm.Code -ne 0 -or -not (Test-Path $mlir)) {
        Write-Host "  [FAIL] $Name (emit-ir failed rc=$($rm.Code))" -ForegroundColor Red
        $script:failed++
        return
    }
    $mlirTxt = [System.IO.File]::ReadAllText($mlir)
    if ($mlirTxt -match 'unrealized_conversion_cast') {
        Write-Host "  [FAIL] $Name (MLIR leaked unrealized_conversion_cast)" -ForegroundColor Red
        $script:failed++
        return
    }
    foreach ($pat in $MlirMustMatch) {
        if ($mlirTxt -notmatch $pat) {
            Write-Host "  [FAIL] $Name (MLIR missing expected '$pat')" -ForegroundColor Red
            $script:failed++
            return
        }
    }
    foreach ($pat in $MlirMustNotMatch) {
        if ($mlirTxt -match $pat) {
            Write-Host "  [FAIL] $Name (MLIR matched forbidden bloat pattern '$pat')" -ForegroundColor Red
            $script:failed++
            return
        }
    }
    $rb = Run-Cmd "compile `"$file`" -o `"$exe`" --no-cache"
    if ($rb.Code -ne 0 -or -not (Test-Path $exe)) {
        Write-Host "  [FAIL] $Name (native compile failed rc=$($rb.Code))" -ForegroundColor Red
        $snip = ($rb.Output -replace "`r?`n", " ")
        if ($snip.Length -gt 260) { $snip = $snip.Substring(0, 260) + "..." }
        Write-Host "         $snip"
        $script:failed++
        return
    }
    $runOut = (& $exe | Out-String).Trim()
    if ($runOut -ne $ExpectedStdout) {
        Write-Host "  [FAIL] $Name (native stdout='$runOut', expected='$ExpectedStdout')" -ForegroundColor Red
        $script:failed++
        return
    }
    if ($TestJsir) {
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
    }
    Write-Host "  [PASS] $Name (Check + MLIR anti-bloat + Native$(if($TestJsir){' + JSIR'}) = '$runOut')" -ForegroundColor Green
    $script:passed++
}

Write-Host "=== Track 5: Pure-NTU Dimensional Storage Narrowing & Byte-Strided Arena R2G Suite ==="

# T5-01: RFC 0007 Flagship FnTable — View<FnMeta> (BitPacked C=32) MUST lower to memref<?xi32, strided<[1], offset: ?>>, NOT i64!
Expect-PassAndMlir "T5_01_FnTable_BitPackedViewI32" @"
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
[<Struct; StructLayout(Alignment = AlignmentKind.CacheLine)>]
type FnTable = {
    NameHash : View<int>
    Meta     : View<FnMeta>
} invariant (View.sameLength2 NameHash Meta && View.disjoint NameHash Meta)

let readMeta (m: View<FnMeta>) (i: int) : int =
    require (0 <= i && i < m.Length)
    let x = m.[i]
    x.Owner.Raw * 10 + x.Arity.Raw + (if x.IsGeneric then 1 else 0)

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 128
    let names : View<int> = Arena.alloc a 4
    let defM = { AbiRet = AbiKind.I32; Owner = { Raw = 12 }; IsGeneric = true; Arity = { Raw = 3 } }
    let metas : View<FnMeta> = Arena.allocFill a 4 defM
    names.[2] <- 5
    let tbl : FnTable = { NameHash = names; Meta = metas }
    let r = readMeta tbl.Meta 2 + tbl.NameHash.[2]
    Console.writeln (Format.int r)
    0
"@ "129" @(
    'func\.func @clef_readMeta\(%v0: memref<\?xi32, strided<\[1\], offset: \?>>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi32>',
    'alignment = 64'
) @(
    'func\.func @clef_readMeta\(%v0: memref<\?xi64'
)

# T5-02: bool array and View<bool> MUST lower to memref<?xi8> / memref<?xi8, strided<[1], offset: ?>>, NOT i64!
Expect-PassAndMlir "T5_02_BoolArrayAndViewI8" @"
module M
let countTrue (flags: View<bool>) : int =
    let mutable c = 0
    let mutable i = 0
    while i < flags.Length do
        invariant (0 <= i && i <= flags.Length)
        decreases (flags.Length - i)
        if flags.[i] then c <- c + 1
        i <- i + 1
    c

[<EntryPoint>]
let main () : int =
    let arr : bool array = Array.create 8 false
    arr.[1] <- true
    arr.[4] <- true
    arr.[7] <- true
    let v = View.ofArray arr
    let mutable a = Arena.create 32
    let av : View<bool> = Arena.allocFill a 4 true
    av.[2] <- false
    let r = countTrue v * 10 + countTrue av
    Console.writeln (Format.int r)
    0
"@ "33" @(
    'func\.func @clef_countTrue\(%v0: memref<\?xi8, strided<\[1\], offset: \?>>',
    'memref\.alloc\([^)]*\) : memref<\?xi8>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi8>'
) @(
    'func\.func @clef_countTrue\(%v0: memref<\?xi64'
)

# T5-03: Closed unsigned enum array/View (TokenKind-like 0..255) -> memref<?xi8> with extui; signed enum (-128..127) -> memref<?xi8> with extsi!
Expect-PassAndMlir "T5_03_EnumArrayAndViewSignedUnsignedI8" @"
module M
type TokK =
    | Eof = 0
    | Ident = 1
    | Plus = 2
    | Semi = 250

type SignedTag =
    | Neg = -5
    | Zero = 0
    | Pos = 120

let sumToks (ks: View<TokK>) : int =
    let mutable s = 0
    let mutable i = 0
    while i < ks.Length do
        invariant (0 <= i && i <= ks.Length)
        decreases (ks.Length - i)
        s <- s + (int ks.[i])
        i <- i + 1
    s

let sumSigned (ts: View<SignedTag>) : int =
    let mutable s = 0
    let mutable i = 0
    while i < ts.Length do
        invariant (0 <= i && i <= ts.Length)
        decreases (ts.Length - i)
        s <- s + (int ts.[i])
        i <- i + 1
    s

[<EntryPoint>]
let main () : int =
    let ka : TokK array = Array.create 3 TokK.Eof
    ka.[0] <- TokK.Ident
    ka.[1] <- TokK.Plus
    ka.[2] <- TokK.Semi
    let sa : SignedTag array = Array.create 3 SignedTag.Zero
    sa.[0] <- SignedTag.Neg
    sa.[1] <- SignedTag.Zero
    sa.[2] <- SignedTag.Pos
    let r1 = sumToks (View.ofArray ka)
    let r2 = sumSigned (View.ofArray sa)
    Console.writeln $"{r1}:{r2}"
    0
"@ "253:115" @(
    'func\.func @clef_sumToks\(%v0: memref<\?xi8, strided<\[1\], offset: \?>>',
    'func\.func @clef_sumSigned\(%v0: memref<\?xi8, strided<\[1\], offset: \?>>',
    'arith\.extui .* : i8 to i64',
    'arith\.extsi .* : i8 to i64'
) @(
    'func\.func @clef_sumToks\(%v0: memref<\?xi64',
    'func\.func @clef_sumSigned\(%v0: memref<\?xi64'
)

# T5-04: Single-field NTU invariant-bounded structs — Arity (0..255 -> i8) & ModId (1..4095 -> i16) & SignedDelta (-30000..30000 -> i16 extsi)!
Expect-PassAndMlir "T5_04_BoundedStructViewI8I16" @"
module M
[<Struct>] type Arity = { AVal: int } invariant (0 <= AVal && AVal <= 255)
[<Struct>] type ModId = { MVal: int } invariant (1 <= MVal && MVal <= 4095)
[<Struct>] type Delta16 = { DVal: int } invariant (-30000 <= DVal && DVal <= 30000)

let sumArity (xs: View<Arity>) : int =
    require (xs.Length >= 2)
    xs.[0].AVal + xs.[1].AVal

let sumMod (xs: View<ModId>) : int =
    require (xs.Length >= 2)
    xs.[0].MVal + xs.[1].MVal

let sumDelta (xs: View<Delta16>) : int =
    require (xs.Length >= 2)
    xs.[0].DVal + xs.[1].DVal

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 64
    let va : View<Arity> = Arena.allocFill a 2 { AVal = 200 }
    va.[1] <- { AVal = 55 }
    let vm : View<ModId> = Arena.allocFill a 2 { MVal = 1000 }
    vm.[1] <- { MVal = 2048 }
    let vd : View<Delta16> = Arena.allocFill a 2 { DVal = -1234 }
    vd.[1] <- { DVal = 234 }
    let r = $"{sumArity va}:{sumMod vm}:{sumDelta vd}"
    Console.writeln r
    0
"@ "255:3048:-1000" @(
    'func\.func @clef_sumArity\(%v0: memref<\?xi8, strided<\[1\], offset: \?>>',
    'func\.func @clef_sumMod\(%v0: memref<\?xi16, strided<\[1\], offset: \?>>',
    'func\.func @clef_sumDelta\(%v0: memref<\?xi16, strided<\[1\], offset: \?>>',
    'arith\.extsi .* : i16 to i64'
) @(
    'func\.func @clef_sumArity\(%v0: memref<\?xi64',
    'func\.func @clef_sumMod\(%v0: memref<\?xi64',
    'func\.func @clef_sumDelta\(%v0: memref<\?xi64'
)

# T5-05: char array / View<char> MUST lower to memref<?xi32> (matching scalar i32, zero-bloat vs i64)!
Expect-PassAndMlir "T5_05_CharArrayAndViewI32" @"
module M
let firstCode (cs: View<char>) : int =
    require (cs.Length >= 2)
    (int cs.[0]) + (int cs.[1])

[<EntryPoint>]
let main () : int =
    let cs : char array = Array.create 2 'A'
    cs.[1] <- 'B'
    let cv = View.ofArray cs
    Console.writeln (Format.int (firstCode cv))
    0
"@ "131" @(
    'func\.func @clef_firstCode\(%v0: memref<\?xi32, strided<\[1\], offset: \?>>',
    'memref\.alloc\([^)]*\) : memref<\?xi32>'
) @(
    'func\.func @clef_firstCode\(%v0: memref<\?xi64'
)

# T5-06: Tag-only DU array/View lowers to memref<?xi8> (not i64)!
Expect-PassAndMlir "T5_06_TagOnlyDuViewI8" @"
module M
type Color = | Red | Green | Blue

let colorVal (c: Color) : int =
    match c with
    | Red -> 1
    | Green -> 10
    | Blue -> 100

let score (cs: View<Color>) : int =
    require (cs.Length >= 3)
    colorVal cs.[0] + colorVal cs.[1] + colorVal cs.[2]

[<EntryPoint>]
let main () : int =
    let arr : Color array = Array.create 3 Red
    arr.[1] <- Green
    arr.[2] <- Blue
    let cv = View.ofArray arr
    Console.writeln (Format.int (score cv))
    0
"@ "111" @(
    'func\.func @clef_score\(%v0: memref<\?xi8, strided<\[1\], offset: \?>>'
) @(
    'func\.func @clef_score\(%v0: memref<\?xi64'
)

# T5-07: Simd.matchEq32 directly over View<TokK> (1-byte enum view -> vector<32xi8>)!
Expect-PassAndMlir "T5_07_SimdMatchEq32OnEnumViewI8" @"
module M
type TokK =
    | Eof = 0
    | Ident = 1
    | Semi = 7

let findSemi32 (ks: View<TokK>) : int =
    require (ks.Length >= 32)
    Simd.matchEq32 ks 0 (int TokK.Semi)

[<EntryPoint>]
let main () : int =
    let arr : TokK array = Array.create 32 TokK.Eof
    arr.[3] <- TokK.Semi
    arr.[17] <- TokK.Semi
    let kv = View.ofArray arr
    let mask = findSemi32 kv
    Console.writeln (Format.int mask)
    0
"@ "131080" @(
    'vector\.load .* : memref<\?xi8, strided<\[1\], offset: \?>>, vector<32xi8>'
) @(
    'vector<32xi64>'
)

# T5-08: Boxing narrow views & arrays inside records (tests @__phg_box_oview, @__phg_box_v16, @__phg_box_v32, @__phg_box_i16ref, @__phg_box_i32ref)!
Expect-PassAndMlir "T5_08_BoxUnboxAllNarrowWidthsInRecords" @"
module M
[<Struct>] type ModId = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type TinyMeta = { Flag: bool; Code: ModId }

type MixedHolder = {
    Bools : bool array
    Mods  : ModId array
    Metas : TinyMeta array
    VMod  : View<ModId>
    VMeta : View<TinyMeta>
}

let readHolder (h: MixedHolder) : int =
    require (h.Bools.Length >= 1 && h.Mods.Length >= 1 && h.Metas.Length >= 1 && h.VMod.Length >= 1 && h.VMeta.Length >= 1)
    (if h.Bools.[0] then 1 else 0) + h.Mods.[0].Raw + h.Metas.[0].Code.Raw + h.VMod.[0].Raw + h.VMeta.[0].Code.Raw

[<EntryPoint>]
let main () : int =
    let bs : bool array = Array.create 2 true
    let ms : ModId array = Array.create 2 { Raw = 10 }
    let ts : TinyMeta array = Array.create 2 { Flag = true; Code = { Raw = 20 } }
    let h = { Bools = bs; Mods = ms; Metas = ts; VMod = View.ofArray ms; VMeta = View.ofArray ts }
    Console.writeln (Format.int (readHolder h))
    0
"@ "61" @(
    'memref<\?xi16>',
    'memref<\?xi16, strided<\[1\], offset: \?>>',
    'memref<\?xi8>'
)

# T5-09: Byte-buffer write/read helper (`&&& 255`) promotes to OctetArr (`memref<?xi8>`, fixing Pipeline.clef 8x inflation)!
Expect-PassAndMlir "T5_09_ByteBufferPromotesToI8" @"
module M
let writeLE (buf: int array) (off: int) (v: int) : unit =
    require (off >= 0 && off + 4 <= buf.Length)
    buf.[off] <- v &&& 255
    buf.[off + 1] <- (v >>> 8) &&& 255
    buf.[off + 2] <- (v >>> 16) &&& 255
    buf.[off + 3] <- (v >>> 24) &&& 255

let readLE (buf: int array) (off: int) : int =
    require (off >= 0 && off + 4 <= buf.Length)
    buf.[off] ||| (buf.[off + 1] <<< 8) ||| (buf.[off + 2] <<< 16) ||| (buf.[off + 3] <<< 24)

[<EntryPoint>]
let main () : int =
    let b : int array = Array.zeroCreate 8
    writeLE b 0 305419896
    Console.writeln (Format.int (readLE b 0))
    0
"@ "305419896" @(
    'func\.func @clef_writeLE\(%v0: memref<\?xi8>',
    'func\.func @clef_readLE\(%v0: memref<\?xi8>'
) @(
    'func\.func @clef_writeLE\(%v0: memref<\?xi64'
)

# T5-10: Negative — width-named types STILL rejected with CCS8706 (pure NTU dimensional types only!)
Expect-Fail "T5_10_Neg_WidthNamedTypeForbidden" @"
module M
let f (x: int32) : int = x
"@ "CCS8706"

# T5-11: Negative — out-of-range construction of bounded struct ModId rejected with CCS8482/CCS8483!
Expect-Fail "T5_11_Neg_BoundedStructOutOfRange" @"
module M
[<Struct>] type ModId = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
let bad () : ModId = { Raw = 5000 }
"@ "CCS848[23]"

# T5-12: Negative — non-ZeroInhabited Arena.alloc on ModId (0 violates 1 <= Raw) rejected with CCS8530!
Expect-Fail "T5_12_Neg_NonZeroInhabitedArenaAlloc" @"
module M
[<Struct>] type ModId = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
let bad () : View<ModId> =
    let mutable a = Arena.create 16
    let v : View<ModId> = Arena.alloc a 4
    v
"@ "CCS8530"

Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "=== Track 5 NTU R2G: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
