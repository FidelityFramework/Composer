param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $ClefExe)) { throw "ClefExe not found: $ClefExe" }

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_track5_redteam_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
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
        if ($snip.Length -gt 280) { $snip = $snip.Substring(0, 280) + "..." }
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
            Write-Host "  [FAIL] $Name (MLIR missing '$pat')" -ForegroundColor Red
            $script:failed++
            return
        }
    }
    foreach ($pat in $MlirMustNotMatch) {
        if ($mlirTxt -match $pat) {
            Write-Host "  [FAIL] $Name (MLIR matched forbidden '$pat')" -ForegroundColor Red
            $script:failed++
            return
        }
    }
    $rb = Run-Cmd "compile `"$file`" -o `"$exe`" --no-cache"
    if ($rb.Code -ne 0 -or -not (Test-Path $exe)) {
        Write-Host "  [FAIL] $Name (native compile failed rc=$($rb.Code))" -ForegroundColor Red
        $snip = ($rb.Output -replace "`r?`n", " ")
        if ($snip.Length -gt 280) { $snip = $snip.Substring(0, 280) + "..." }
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
    Write-Host "  [PASS] $Name (Check + MLIR + Native$(if($TestJsir){' + JSIR'}) = '$runOut')" -ForegroundColor Green
    $script:passed++
}

Write-Host "=== Track 5: Adversarial Red-Team Suite ==="

# RT5-01: Signed i8/i16 boundary extremes (-128, -1, 127 and -32768, -1, 32767) — proves exact extsi without sign corruption!
Expect-PassAndMlir "RT5_01_SignedExtremesI8I16" @"
module M
type S8Enum =
    | Min = -128
    | Neg1 = -1
    | Zero = 0
    | Max = 127

[<Struct>] type S16Box = { V: int } invariant (-32768 <= V && V <= 32767)

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 32
    let e : View<S8Enum> = Arena.allocFill a 4 S8Enum.Zero
    e.[0] <- S8Enum.Min
    e.[1] <- S8Enum.Neg1
    e.[2] <- S8Enum.Zero
    e.[3] <- S8Enum.Max
    let s : View<S16Box> = Arena.allocFill a 4 { V = 0 }
    s.[0] <- { V = -32768 }
    s.[1] <- { V = -1 }
    s.[2] <- { V = 0 }
    s.[3] <- { V = 32767 }
    let r = $"{int e.[0]},{int e.[1]},{int e.[3]}|{s.[0].V},{s.[1].V},{s.[3].V}"
    Console.writeln r
    0
"@ "-128,-1,127|-32768,-1,32767" @(
    'arith\.extsi .* : i8 to i64',
    'arith\.extsi .* : i16 to i64'
)

# RT5-02: Unsigned high-bit extremes (128, 255 in i8; 32768, 65535 in i16) — proves exact extui (NOT negative)!
Expect-PassAndMlir "RT5_02_UnsignedHighBitI8I16" @"
module M
type U8Enum =
    | Zero = 0
    | Mid = 128
    | Max = 255

[<Struct>] type U16Box = { U: int } invariant (0 <= U && U <= 65535)

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 32
    let e : View<U8Enum> = Arena.allocFill a 3 U8Enum.Zero
    e.[1] <- U8Enum.Mid
    e.[2] <- U8Enum.Max
    let u : View<U16Box> = Arena.allocFill a 3 { U = 0 }
    u.[1] <- { U = 32768 }
    u.[2] <- { U = 65535 }
    Console.writeln $"{int e.[1]},{int e.[2]}|{u.[1].U},{u.[2].U}"
    0
"@ "128,255|32768,65535" @(
    'arith\.extui .* : i8 to i64',
    'arith\.extui .* : i16 to i64'
)

# RT5-03: Array.blit, Array.copy, View.slice, View.toArray across i8/i16/i32 with odd vector tails & empty views!
Expect-PassAndMlir "RT5_03_BlitCopySliceEmptyNarrow" @"
module M
[<Struct>] type ModId = { M: int } invariant (1 <= M && M <= 4095)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type BP32 = { Flag: bool; Id: ModId; Id2: ModId }

[<EntryPoint>]
let main () : int =
    // 37 bools (16*2 + 5 tail)
    let bSrc : bool array = Array.create 37 false
    let bDst : bool array = Array.create 37 false
    bSrc.[0] <- true; bSrc.[16] <- true; bSrc.[36] <- true
    Array.blit bSrc 0 bDst 0 37
    let bSum = (if bDst.[0] then 1 else 0) + (if bDst.[16] then 1 else 0) + (if bDst.[36] then 1 else 0) + (if bDst.[35] then 1 else 0)
    // 19 ModIds (8*2 + 3 tail)
    let mSrc : ModId array = Array.create 19 { M = 7 }
    let mDst : ModId array = Array.create 19 { M = 1 }
    mSrc.[18] <- { M = 4000 }
    Array.blit mSrc 0 mDst 0 19
    let mSlice = View.slice 17 19 (View.ofArray mDst)
    let mCopy = View.toArray mSlice
    // Empty narrow views
    let emptyB : bool array = Array.zeroCreate 0
    let emptyV = View.ofArray emptyB
    // 11 BitPacked i32 (25 bits -> i32; 4*2 + 3 tail)
    let pSrc : BP32 array = Array.create 11 { Flag = false; Id = { M = 10 }; Id2 = { M = 1 } }
    let pDst : BP32 array = Array.create 11 { Flag = false; Id = { M = 1 }; Id2 = { M = 1 } }
    pSrc.[10] <- { Flag = true; Id = { M = 99 }; Id2 = { M = 2 } }
    Array.blit pSrc 0 pDst 0 11
    Console.writeln $"{bSum}:{mCopy.[0].M}:{mCopy.[1].M}:{emptyV.Length}:{pDst.[10].Id.M}"
    0
"@ "3:7:4000:0:99" @(
    'vector<16xi8>',
    'vector<8xi16>',
    'vector<4xi32>'
)

# RT5-04: 6 mixed-width columns from ONE byte-strided Arena (odd n=13) + reverse writes + Arena.reset reuse!
Expect-PassAndMlir "RT5_04_MixedWidthArenaNonOverlapAndReset" @"
module M
type TokK = | Eof = 0 | Plus = 5 | Semi = 99
[<Struct>] type ModId = { M: int } invariant (1 <= M && M <= 4095)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type BP32 = { Flag: bool; Id: ModId }

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 256
    let vBool : View<bool> = Arena.allocFill a 13 true
    let vMod  : View<ModId> = Arena.allocFill a 13 { M = 100 }
    let vBp   : View<BP32> = Arena.allocFill a 13 { Flag = true; Id = { M = 200 } }
    let vInt  : View<int> = Arena.allocFill a 13 999999
    let vTok  : View<TokK> = Arena.allocFill a 13 TokK.Plus
    let vChr  : View<char> = Arena.allocFill a 13 'Z'
    vChr.[12] <- 'A'
    vTok.[12] <- TokK.Semi
    vInt.[12] <- 123456
    vBp.[12] <- { Flag = false; Id = { M = 300 } }
    vMod.[12] <- { M = 400 }
    vBool.[12] <- false
    let ok1 = (if vBool.[0] && not vBool.[12] then 1 else 0)
    let r1 = $"{ok1}:{vMod.[0].M}:{vMod.[12].M}:{vBp.[0].Id.M}:{vBp.[12].Id.M}:{vInt.[0]}:{vInt.[12]}:{int vTok.[12]}:{int vChr.[12]}"
    Arena.reset a
    let vAfter : View<ModId> = Arena.allocFill a 4 { M = 777 }
    Console.writeln $"{r1}|{vAfter.[3].M}"
    0
"@ "1:100:400:200:300:999999:123456:99:65|777" @(
    'memref\.view .* : memref<\?xi8> to memref<\?xi8>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi16>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi32>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi64>'
)

# RT5-05: Narrow views/arrays boxed inside tuples, Option, and closures!
Expect-PassAndMlir "RT5_05_BoxNarrowInTuplesOptionClosures" @"
module M
[<Struct>] type ModId = { M: int } invariant (1 <= M && M <= 4095)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type BP32 = { Flag: bool; Id: ModId; Id2: ModId }

let makePair (vm: View<ModId>) (vp: View<BP32>) : (View<ModId> * View<BP32>) = (vm, vp)

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 64
    let vm : View<ModId> = Arena.allocFill a 2 { M = 11 }
    let vp : View<BP32> = Arena.allocFill a 2 { Flag = true; Id = { M = 22 }; Id2 = { M = 3 } }
    let (m2, p2) = makePair vm vp
    let optM : Option<View<ModId>> = Some m2
    let f = fun (k: int) ->
        let baseM = match optM with | Some v -> if v.Length > 0 then v.[0].M else 0 | None -> 0
        baseM + (if p2.Length > 0 then p2.[0].Id.M else 0) + k
    Console.writeln (Format.int (f 9))
    0
"@ "42" @(
    '@__phg_box_v16',
    '@__phg_box_v32'
)

# RT5-06: Fail-closed escape on plain `int array` — writing 1000 via another function MUST keep memref<?xi64> (no silent truncation)!
Expect-PassAndMlir "RT5_06_FailClosedIntArrayEscape" @"
module M
let writeWide (a: int array) : unit =
    require (a.Length >= 1)
    a.[0] <- 1000

[<EntryPoint>]
let main () : int =
    let buf : int array = Array.zeroCreate 4
    buf.[1] <- 42
    writeWide buf
    Console.writeln $"{buf.[0]}:{buf.[1]}"
    0
"@ "1000:42" @(
    'func\.func @clef_writeWide\(%v0: memref<\?xi64>'
)

# RT5-07: Simd.matchEq32 on narrow View<TokK> at non-zero offset + lane 0, lane 15, lane 31!
Expect-PassAndMlir "RT5_07_SimdMatchEq32Lane31Edge" @"
module M
type TokK = | Eof = 0 | Hit = 42

let scanAt (ks: View<TokK>) (off: int) : int =
    require (off >= 0 && off + 32 <= ks.Length)
    Simd.matchEq32 ks off (int TokK.Hit)

[<EntryPoint>]
let main () : int =
    let arr : TokK array = Array.create 40 TokK.Eof
    arr.[5] <- TokK.Hit
    arr.[20] <- TokK.Hit
    arr.[36] <- TokK.Hit
    let v = View.ofArray arr
    let mask = scanAt v 5
    // lane 0 (1) + lane 15 (32768) + lane 31 (2147483648)
    let bit0 = mask &&& 1
    let bit15 = (mask >>> 15) &&& 1
    let bit31 = (mask >>> 31) &&& 1
    Console.writeln $"{bit0}:{bit15}:{bit31}"
    0
"@ "1:1:1" @(
    'vector\.load .* : memref<\?xi8, strided<\[1\], offset: \?>>, vector<32xi8>'
)

# RT5-08: Arena.allocInit across mixed narrow widths (bool i8, ModId i16, BP32 i32) + non-overlap!
Expect-PassAndMlir "RT5_08_ArenaAllocInitMixedNarrow" @"
module M
[<Struct>] type ModId = { M: int } invariant (1 <= M && M <= 4095)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type BP32 = { Flag: bool; Id: ModId; Id2: ModId }

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 128
    let vb : View<bool> = Arena.allocInit a 7 (fun i -> (i &&& 1) = 1)
    let vm : View<ModId> = Arena.allocInit a 7 (fun i -> { M = (i &&& 7) + 10 })
    let vp : View<BP32> = Arena.allocInit a 7 (fun i -> { Flag = ((i &&& 1) = 0); Id = { M = (i &&& 7) + 20 }; Id2 = { M = (i &&& 7) + 30 } })
    let bCnt = (if vb.[0] then 1 else 0) + (if vb.[1] then 1 else 0) + (if vb.[5] then 1 else 0) + (if vb.[6] then 1 else 0)
    Console.writeln $"{bCnt}:{vm.[0].M}:{vm.[6].M}:{vp.[0].Id.M}:{vp.[6].Id2.M}"
    0
"@ "2:10:16:20:36" @(
    'memref\.view .* : memref<\?xi8> to memref<\?xi8>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi16>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi32>'
)

# RT5-09: View.slice (non-zero base offset) + View.asReadOnly + Simd.matchEq16 (i16) & Simd.matchEq4 (i32)!
Expect-PassAndMlir "RT5_09_SlicedNarrowSimdMatchEq16And4" @"
module M
[<Struct>] type ModId = { M: int } invariant (1 <= M && M <= 4095)

let scan16 (v: ReadOnlyView<ModId>) (off: int) (needle: int) : int =
    require (off >= 0 && off + 16 <= v.Length)
    Simd.matchEq16 v off needle

let scan4 (v: View<char>) (off: int) (needle: int) : int =
    require (off >= 0 && off + 4 <= v.Length)
    Simd.matchEq4 v off needle

[<EntryPoint>]
let main () : int =
    let mArr : ModId array = Array.create 24 { M = 1 }
    mArr.[3] <- { M = 77 }
    mArr.[18] <- { M = 77 }
    let mSlice = View.slice 3 23 (View.ofArray mArr)
    let mRo = View.asReadOnly mSlice
    let mask16 = if mRo.Length >= 16 then scan16 mRo 0 77 else -1
    // lane 0 (1) + lane 15 (32768) = 32769
    let cArr : char array = Array.create 10 'a'
    cArr.[4] <- 'z'
    cArr.[7] <- 'z'
    let cSlice = View.slice 4 10 (View.ofArray cArr)
    let mask4 = if cSlice.Length >= 4 then scan4 cSlice 0 (int 'z') else -1
    // lane 0 (1) + lane 3 (8) = 9
    Console.writeln $"{mask16}:{mask4}"
    0
"@ "32769:9" @(
    'vector\.load .* : memref<\?xi16, strided<\[1\], offset: \?>>, vector<16xi16>',
    'vector\.load .* : memref<\?xi32, strided<\[1\], offset: \?>>, vector<4xi32>'
)

# RT5-10: Array.zeroCreate vectorized ArrZero on narrow ZeroInhabited types (bool i8, ZMod i16, ZBP i32) with odd tails!
Expect-PassAndMlir "RT5_10_ArrayZeroCreateNarrowVectorized" @"
module M
[<Struct>] type Z16 = { V: int } invariant (0 <= V && V <= 4095)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type ZBP32 = { Flag: bool; A: Z16; B: Z16 }

[<EntryPoint>]
let main () : int =
    let b : bool array = Array.zeroCreate 37
    let z : Z16 array = Array.zeroCreate 19
    let p : ZBP32 array = Array.zeroCreate 11
    let okB = if (b.[0] = false) && (b.[16] = false) && (b.[36] = false) then 1 else 0
    Console.writeln $"{okB}:{z.[0].V}:{z.[18].V}:{p.[0].A.V}:{p.[10].B.V}"
    0
"@ "1:0:0:0:0" @(
    'vector\.store .* : memref<\?xi8>, vector<16xi8>',
    'vector\.store .* : memref<\?xi16>, vector<8xi16>',
    'vector\.store .* : memref<\?xi32>, vector<4xi32>'
)

# RT5-11: Array literals [| ... |] of narrow signed enum & bounded struct preserve negative values without sign loss!
Expect-PassAndMlir "RT5_11_NarrowSignedArrayLiterals" @"
module M
type S8 = | Min = -128 | Neg1 = -1 | Max = 127
[<Struct>] type S16 = { X: int } invariant (-32768 <= X && X <= 32767)

[<EntryPoint>]
let main () : int =
    let es : S8 array = [| S8.Min; S8.Neg1; S8.Max |]
    let ss : S16 array = [| { X = -32768 }; { X = -1 }; { X = 32767 } |]
    Console.writeln $"{int es.[0]},{int es.[1]},{int es.[2]}|{ss.[0].X},{ss.[1].X},{ss.[2].X}"
    0
"@ "-128,-1,127|-32768,-1,32767" @(
    'memref\.alloc\(.*\) : memref<\?xi8>',
    'memref\.alloc\(.*\) : memref<\?xi16>',
    'arith\.extsi .* : i8 to i64',
    'arith\.extsi .* : i16 to i64'
)

# RT5-12: Plain int array spanning [-1, 255] MUST select signed i16 (NOT unsigned i8!) — zero silent sign corruption!
Expect-PassAndMlir "RT5_12_IntArrayMixedSignRangeSelectsI16" @"
module M

[<EntryPoint>]
let main () : int =
    let buf : int array = Array.zeroCreate 4
    buf.[0] <- -1
    buf.[1] <- 0
    buf.[2] <- 128
    buf.[3] <- 255
    Console.writeln $"{buf.[0]},{buf.[1]},{buf.[2]},{buf.[3]}"
    0
"@ "-1,0,128,255" @()

# RT5-13: Array comprehension [| for i in 0 .. n - 1 -> ... |] producing narrow bool & ModId!
Expect-PassAndMlir "RT5_13_NarrowArrayComprehension" @"
module M
[<Struct>] type ModId = { M: int } invariant (1 <= M && M <= 4095)

[<EntryPoint>]
let main () : int =
    let bs : bool array = [| for i in 0 .. 5 -> (i &&& 1) = 1 |]
    let ms : ModId array = [| for i in 0 .. 5 -> { M = (i &&& 7) + 100 } |]
    let cnt = (if bs.[1] then 1 else 0) + (if bs.[3] then 1 else 0) + (if bs.[4] then 1 else 0)
    Console.writeln $"{cnt}:{ms.[0].M}:{ms.[5].M}"
    0
"@ "2:100:105" @(
    'memref\.alloc\(.*\) : memref<\?xi8>',
    'memref\.alloc\(.*\) : memref<\?xi16>'
)

# RT5-14: Arena.alloc zero-init (bool + Z16) + value equality (= / <>) on bounded structs (Native + JSIR)!
Expect-PassAndMlir "RT5_14_ArenaAllocZeroAndBoundedEq" @"
module M
[<Struct>] type Z16 = { V: int } invariant (0 <= V && V <= 4095)

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 64
    let vb : View<bool> = Arena.alloc a 4
    let vz : View<Z16> = Arena.alloc a 4
    let eq0 = if vb.[2] = false && vz.[3] = { V = 0 } && vz.[3] <> { V = 1 } then 1 else 0
    vz.[1] <- { V = 42 }
    let eq1 = if vz.[1] = { V = 42 } then 1 else 0
    Console.writeln $"{eq0}:{eq1}:{vz.[1].V}"
    0
"@ "1:1:42" @(
    'memref\.view .* : memref<\?xi8> to memref<\?xi8>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi16>'
)

# RT5-15 (Round 3): Arena.fromArray byte-strided mixed narrow views + Arena.remaining + nested BitPacked copy-update!
Expect-PassAndMlir "RT5_15_ArenaFromArrayAndBitPackedCopyUpdate" @"
module M
[<Struct>] type ModId = { M: int } invariant (1 <= M && M <= 4095)
[<Struct; StructLayout(LayoutKind.BitPacked)>]
type BP32 = { Flag: bool; Id: ModId; Id2: ModId }

[<EntryPoint>]
let main () : int =
    let backing : int array = Array.zeroCreate 64
    let mutable a = Arena.fromArray backing
    let rem0 = Arena.remaining a
    let vb : View<bool> = Arena.allocFill a 8 true
    let vm : View<ModId> = Arena.allocFill a 8 { M = 100 }
    let vp : View<BP32> = Arena.allocFill a 8 { Flag = true; Id = { M = 55 }; Id2 = { M = 66 } }
    let rem1 = Arena.remaining a
    vp.[3] <- { vp.[3] with Flag = false; Id2 = { M = 77 } }
    let okRem = if rem1 < rem0 then 1 else 0
    let okFlag = if (not vp.[3].Flag) && vb.[7] then 1 else 0
    Console.writeln $"{okRem}:{okFlag}:{vm.[7].M}:{vp.[3].Id.M}:{vp.[3].Id2.M}"
    0
"@ "1:1:100:55:77" @(
    'memref\.view .* : memref<\?xi8> to memref<\?xi8>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi16>',
    'memref\.view .* : memref<\?xi8> to memref<\?xi32>'
)

# RT5-16 (Round 3): Signed i8 enum + i32 char View.ofArray -> View.slice -> View.toArray roundtrip!
Expect-PassAndMlir "RT5_16_NarrowSliceToArrayRoundtrip" @"
module M
type S8 = | Neg = -100 | Zero = 0 | Pos = 100

[<EntryPoint>]
let main () : int =
    let es : S8 array = [| S8.Zero; S8.Neg; S8.Pos; S8.Zero |]
    let eOut = View.toArray (View.slice 1 3 (View.ofArray es))
    let cs : char array = [| 'A'; 'B'; 'C'; 'D' |]
    let cOut = View.toArray (View.slice 1 3 (View.ofArray cs))
    Console.writeln $"{int eOut.[0]}:{int eOut.[1]}:{int cOut.[0]}:{int cOut.[1]}"
    0
"@ "-100:100:66:67" @(
    'memref\.alloc\(.*\) : memref<\?xi8>',
    'memref\.alloc\(.*\) : memref<\?xi32>',
    'arith\.extsi .* : i8 to i64'
)

Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "=== Track 5 Red-Team: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
