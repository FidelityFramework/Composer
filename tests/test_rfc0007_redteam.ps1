param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Continue'
$tmpDir = Join-Path $env:TEMP "clef_rfc0007_redteam_$([Guid]::NewGuid().ToString('N').Substring(0,8))"
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Run-Check([string]$name, [string]$code) {
    $f = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($f, $code)
    $out = (& $ClefExe compile $f --check-only --analysis --no-cache 2>&1) | Out-String
    return @{ Exit = $LASTEXITCODE; Out = $out; File = $f }
}

function Run-Native([string]$name, [string]$code) {
    $f = Join-Path $tmpDir "$name.clef"
    $exe = Join-Path $tmpDir "$name.exe"
    [System.IO.File]::WriteAllText($f, $code)
    $cOut = (& $ClefExe compile $f -o $exe --no-cache 2>&1) | Out-String
    if ($LASTEXITCODE -ne 0) {
        return @{ CompileExit = $LASTEXITCODE; CompileOut = $cOut; RunExit = -1; RunOut = "" }
    }
    $rOut = (& $exe 2>&1) | Out-String
    return @{ CompileExit = 0; CompileOut = $cOut; RunExit = $LASTEXITCODE; RunOut = $rOut.Trim() }
}

function Assert-Native([string]$name, [string]$code, [string]$expectStdout) {
    $r = Run-Native $name $code
    if ($r.CompileExit -eq 0 -and $r.RunExit -eq 0 -and $r.RunOut -eq $expectStdout) {
        Write-Host "  [PASS] $name (stdout='$($r.RunOut)')"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $name (compileExit=$($r.CompileExit), runExit=$($r.RunExit), stdout='$($r.RunOut)', expect='$expectStdout')"
        if ($r.CompileExit -ne 0) { Write-Host $r.CompileOut }
        $script:failed++
    }
}

function Assert-CheckOk([string]$name, [string]$code) {
    $r = Run-Check $name $code
    if ($r.Exit -eq 0 -and $r.Out -match 'check: OK') {
        Write-Host "  [PASS] $name"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $name (exit=$($r.Exit))"
        Write-Host $r.Out
        $script:failed++
    }
}

function Assert-NegDiag([string]$name, [string]$code, [string]$diagRegex) {
    $r = Run-Check $name $code
    if ($r.Exit -ne 0 -and $r.Out -match $diagRegex) {
        Write-Host "  [PASS] $name ($diagRegex)"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $name (exit=$($r.Exit), expected /$diagRegex/)"
        Write-Host $r.Out
        $script:failed++
    }
}

Write-Host "=== RFC 0007 Adversarial Red-Team Suite ==="

# RT01: BitPacked edge widths (0-bit singleton + 1-bit + 16-bit biased + 15-bit + 32-bit = 64 bits exact!)
Assert-Native "RT01_BitPacked64ExactAndSingleton" @'
module M
type Edge64 : struct(layout = BitPacked) = {
    Zero : int
    Flag : int
    Signed16 : int
    U15 : int
    U32 : int
} invariant (
    Zero = 0 &&
    0 <= Flag && Flag <= 1 &&
    -32768 <= Signed16 && Signed16 <= 32767 &&
    0 <= U15 && U15 <= 32767 &&
    0 <= U32 && U32 <= 4294967295
)

[<EntryPoint>]
let main () : int =
    let a : Edge64 = { Zero = 0; Flag = 1; Signed16 = -32768; U15 = 32767; U32 = 4294967295 }
    let b = { a with Signed16 = 32767; U32 = 123456789 }
    Console.writeln $"{a.Zero}:{a.Flag}:{a.Signed16}:{a.U15}:{a.U32}|{b.Signed16}:{b.U32}"
    0
'@ "0:1:-32768:32767:4294967295|32767:123456789"

# RT02a: Negative-only biased range roundtrip
Assert-Native "RT02a_BitPackedNegOnlyBiasRoundtrip" @'
module M
type NegBias : struct(layout = BitPacked) = {
    Temp : int
    Delta : int
} invariant (-1000 <= Temp && Temp <= -500 && -5 <= Delta && Delta <= 5)

[<EntryPoint>]
let main () : int =
    let x : NegBias = { Temp = -1000; Delta = -5 }
    let y : NegBias = { Temp = -500; Delta = 5 }
    let z = { x with Temp = -750 }
    Console.writeln $"{x.Temp}:{x.Delta}|{y.Temp}:{y.Delta}|{z.Temp}:{z.Delta}"
    0
'@ "-1000:-5|-500:5|-750:-5"

# RT02b: Negative-only biased range is NOT ZeroInhabited (CCS8530)
Assert-NegDiag "RT02b_Neg_BitPackedNegOnlyZeroCreate" @'
module M
type NegBias : struct(layout = BitPacked) = {
    Temp : int
} invariant (-1000 <= Temp && Temp <= -500)

let bad () : NegBias array =
    Array.zeroCreate 4
'@ "CCS8530"

# RT02c: Crossing-zero biased range (`lo = -5 <> 0`) MUST NOT be ZeroInhabited (raw zero-bits decode to -5, not 0 — zero_inhabited_sound!)
Assert-NegDiag "RT02c_Neg_BitPackedNegBiasCrossingZeroRejected" @'
module M
type CrossZero : struct(layout = BitPacked) = {
    Delta : int
    Off : int
} invariant (-5 <= Delta && Delta <= 5 && -10 <= Off && Off <= 10)

let bad () : CrossZero array =
    Array.zeroCreate 4
'@ "CCS8530"

# RT02d: Crossing-zero biased range uses Array.create / Arena.allocFill to initialize logical zero (0:0)
Assert-Native "RT02d_BitPackedCrossingZeroAllocFill" @'
module M
type CrossZero : struct(layout = BitPacked) = {
    Delta : int
    Off : int
} invariant (-5 <= Delta && Delta <= 5 && -10 <= Off && Off <= 10)

[<EntryPoint>]
let main () : int =
    let z : CrossZero = { Delta = 0; Off = 0 }
    let arr = Array.create 4 z
    let ar = Arena.create 256
    let vs : View<CrossZero> = Arena.allocFill ar 4 z
    Console.writeln $"{arr.[2].Delta}:{arr.[2].Off}|{vs.[3].Delta}:{vs.[3].Off}"
    0
'@ "0:0|0:0"

# RT03: BitPacked struct across FidelityExtern C FFI boundary rejected
Assert-NegDiag "RT03_Neg_BitPackedFfiRejected" @'
module M
type PackedHdr : struct(layout = BitPacked) = {
    Tag : int
} invariant (0 <= Tag && Tag <= 7)

[<FidelityExtern("c_consume")>]
val c_consume : PackedHdr -> int
'@ "CCS8533|CCS8489"

# RT04a: Transitive 3-level ZeroInhabited rejection
Assert-NegDiag "RT04a_Neg_TransitiveZeroInhabited" @'
module M
type NonZeroTag =
    | One = 1
    | Two = 2

type Inner : struct = { Tag: NonZeroTag; X: int }
type Mid : struct = { In: Inner; Y: int }
type Outer : struct = { M: Mid; Z: int }

let bad () : Outer array =
    Array.zeroCreate 4
'@ "CCS8530"

# RT04b: Transitive 3-level non-zero type works with Array.create and Arena.allocFill
Assert-Native "RT04b_TransitiveArrayCreateAndAllocFill" @'
module M
type NonZeroTag =
    | One = 1
    | Two = 2

type Inner : struct = { Tag: NonZeroTag; X: int }
type Mid : struct = { In: Inner; Y: int }

[<EntryPoint>]
let main () : int =
    let defVal : Mid = { In = { Tag = NonZeroTag.Two; X = 7 }; Y = 9 }
    let arr = Array.create 3 defVal
    let ar = Arena.create 256
    let v : View<Mid> = Arena.allocFill ar 3 defVal
    Console.writeln $"{int arr.[1].In.Tag}:{arr.[1].In.X}:{v.[2].Y}"
    0
'@ "2:7:9"

# RT05: Record-return Arena.alloc postcondition propagation (both let-bound and direct record literal, Cardinal Sin #9!)
Assert-Native "RT05_RecordReturnArenaAllocPostcondition" @'
module M
type PairSoA : struct(alignment = CacheLine) = {
    A : View<int>
    B : View<int>
} invariant (B.Length = A.Length && View.disjoint A B)

let mkLetBound (n: int) : PairSoA =
    require (n > 0 && n <= 128)
    ensure fun r -> r.A.Length = n && r.B.Length = n
    let ar = Arena.create (n * 16 + 128)
    let a : View<int> = Arena.alloc ar n
    let b : View<int> = Arena.alloc ar n
    { A = a; B = b }

let mkDirect (n: int) : PairSoA =
    require (n > 0 && n <= 128)
    ensure fun r -> r.A.Length = n && r.B.Length = n
    let ar = Arena.create (n * 16 + 128)
    { A = Arena.alloc ar n; B = Arena.alloc ar n }

[<EntryPoint>]
let main () : int =
    let p1 = mkLetBound 8
    let p2 = mkDirect 8
    p1.A.[3] <- 11
    p1.B.[3] <- 22
    p2.A.[7] <- 33
    p2.B.[7] <- 44
    Console.writeln $"{p1.A.[3]}:{p1.B.[3]}:{p2.A.[7]}:{p2.B.[7]}"
    0
'@ "11:22:33:44"

# RT06: Cardinal Sin #9 equivalent permutations (commutativity of +, reversed comparisons, View.disjoint symmetry, elif vs nested if)
Assert-Native "RT06_CardinalSin9Permutations" @'
module M
type SymmSoA : struct(alignment = CacheLine) = {
    X : View<int>
    Y : View<int>
} invariant (X.Length = Y.Length && View.disjoint Y X)

let testPerm (buf: int array) (n: int) : int =
    require (buf.Length >= 64 && n >= 0 && 16 >= n)
    let x = View.slice 0 15 buf
    let y = View.slice (16 + 0) (15 + 16) buf
    let s : SymmSoA = { X = x; Y = y }
    let mutable acc = 0
    let mutable i = 0
    while n > i do
        invariant (0 <= i && i <= n)
        decreases (n - i)
        s.X.[i] <- i + 1
        s.Y.[i] <- 2 + i
        let w =
            if i = 0 then 10
            elif i = 1 then 20
            else 30
        let w2 =
            if i = 0 then 10
            else (if i = 1 then 20 else 30)
        acc <- acc + s.X.[i] + s.Y.[i] + (w - w2)
        i <- i + 1
    acc

[<EntryPoint>]
let main () : int =
    let b : int array = Array.zeroCreate 64
    Console.writeln $"{testPerm b 4}"
    0
'@ "24"

# RT07: Arena.reset invalidates prior disjointness provenance!
# @spec-test: rule.arena.reset-invalidates-views@0223
Assert-NegDiag "RT07_Neg_ArenaResetInvalidatesDisjoint" @'
module M
type TwoV : struct = {
    A : View<int>
    B : View<int>
} invariant (B.Length = A.Length && View.disjoint A B)

let unsoundReset () : TwoV =
    let ar = Arena.create 256
    let a : View<int> = Arena.alloc ar 8
    Arena.reset ar
    let b : View<int> = Arena.alloc ar 8
    { A = a; B = b }
'@ "CLEF7027"

# With both views live the proof kernel still has to reject overlapping storage.
Assert-NegDiag "RT07b_Neg_LiveArenaAliasDisjoint" @'
module M
type TwoV : struct = {
    A : View<int>
    B : View<int>
} invariant (B.Length = A.Length && View.disjoint A B)

let alias () : TwoV =
    let ar = Arena.create 256
    let a : View<int> = Arena.alloc ar 8
    let b = a
    { A = a; B = b }
'@ "CCS848[23]"

# RT08a: Adjacent inclusive slices touching at index 10 MUST NOT prove disjoint
Assert-NegDiag "RT08a_Neg_BoundaryTouchSliceOverlap" @'
module M
type DisjPair : struct = {
    A : View<int>
    B : View<int>
} invariant (B.Length = A.Length && View.disjoint A B)

let badTouch (buf: int array) : DisjPair =
    require (buf.Length >= 32)
    let a = View.slice 0 10 buf
    let b = View.slice 10 20 buf
    { A = a; B = b }
'@ "CCS848[23]"

# RT08b: Adjacent inclusive slices [0..9] and [10..19] ARE disjoint
Assert-CheckOk "RT08b_AdjacentNonOverlappingSlicesDisjoint" @'
module M
type DisjPair : struct = {
    A : View<int>
    B : View<int>
} invariant (B.Length = A.Length && View.disjoint A B)

let okAdj (buf: int array) : DisjPair =
    require (buf.Length >= 32)
    let a = View.slice 0 9 buf
    let b = View.slice 10 19 buf
    { A = a; B = b }
'@

# RT09: Regression test for Analysis bugs: >260 locals (octPushSc overflow) + lambda calling byte-valued int array helper
$lets = (1..270 | ForEach-Object { "    let v$_ = $_" }) -join "`n"
Assert-Native "RT09_OctetPromotionLambdaAndLargeScope" @"
module M
let byteHelper (arr: int array) (i: int) : int =
    require (arr.Length >= 8 && 0 <= i && i < 8)
    arr.[i] <- 65
    arr.[i]

let runWithLambda (a: int array) : int =
    require (a.Length >= 8)
    let f = fun (x: int) -> if x >= 0 && x < 8 then byteHelper a x else 0
    f 3

let bigScope (a: int array) : int =
    require (a.Length >= 8)
$lets
    a.[0] <- 999
    let r = runWithLambda a
    r + v270 + a.[0]

[<EntryPoint>]
let main () : int =
    let a : int array = Array.zeroCreate 8
    Console.writeln `$"{bigScope a}"
    0
"@ "1334"

# RT10: Negative BitPacked mutable field rejected
Assert-NegDiag "RT10_Neg_BitPackedMutableFieldRejected" @'
module M
type BadMut : struct(layout = BitPacked) = {
    mutable Tag : int
} invariant (0 <= Tag && Tag <= 7)
'@ "CCS8489|CCS8533"

# RT11: Simd.matchEq4 and Simd.findEq4 directly on View<int> columns at native runtime
Assert-Native "RT11_SimdOnTier2ViewColumns" @'
module M
type KeyValSoA : struct(alignment = CacheLine) = {
    Keys : View<int>
    Vals : View<int>
} invariant (Vals.Length = Keys.Length && View.disjoint Keys Vals)

[<EntryPoint>]
let main () : int =
    let ar = Arena.create 512
    let ks : View<int> = Arena.alloc ar 16
    let vs : View<int> = Arena.alloc ar 16
    let tbl : KeyValSoA = { Keys = ks; Vals = vs }
    tbl.Keys.[5] <- 777
    tbl.Vals.[5] <- 1234
    tbl.Keys.[7] <- 777
    tbl.Vals.[7] <- 5678
    let m4 = Simd.matchEq4 tbl.Keys 4 777
    let idx = Simd.findEq4 tbl.Keys 0 16 777
    Console.writeln $"{m4}:{idx}:{tbl.Vals.[idx]}"
    0
'@ "10:5:1234"

# RT12: BitPacked struct nested inside regular struct + array + Arena.allocFill
Assert-Native "RT12_BitPackedNestedInStructAndArena" @'
module M
type SmallHdr : struct(layout = BitPacked) = {
    Kind : int
    Bias : int
} invariant (0 <= Kind && Kind <= 15 && -8 <= Bias && Bias <= 7)

type Entry : struct = {
    Hdr : SmallHdr
    Payload : int
}

[<EntryPoint>]
let main () : int =
    let e0 : Entry = { Hdr = { Kind = 9; Bias = -7 }; Payload = 42 }
    let ar = Arena.create 256
    let vs : View<Entry> = Arena.allocFill ar 4 e0
    vs.[2] <- { Hdr = { Kind = 15; Bias = 7 }; Payload = 99 }
    Console.writeln $"{vs.[0].Hdr.Kind}:{vs.[0].Hdr.Bias}:{vs.[2].Hdr.Kind}:{vs.[2].Hdr.Bias}:{vs.[2].Payload}"
    0
'@ "9:-7:15:7:99"

# RT13: BitPacked contradictory / uninhabited range (10 <= X && X <= 5) MUST be rejected!
Assert-NegDiag "RT13_Neg_BitPackedEmptyRangeRejected" @'
module M
type EmptyRng : struct(layout = BitPacked) = {
    X : int
} invariant (10 <= X && X <= 5)
'@ "CCS8531|CCS8532|CCS8533|CCS8482"

# RT14: ZeroInhabited rejects struct with positive-only invariant (X > 0)
Assert-NegDiag "RT14_Neg_ZeroInhabitedPositiveInvariant" @'
module M
type Pos : struct = {
    X : int
} invariant (X > 0)

let bad () : Pos array =
    Array.zeroCreate 4
'@ "CCS8530|CCS848[23]"

# RT15: Nested BitPacked inside BitPacked (roundtrip + copy-update)
Assert-Native "RT15_NestedBitPackedInsideBitPacked" @'
module M
type InnerBP : struct(layout = BitPacked) = {
    A : int
    B : int
} invariant (0 <= A && A <= 7 && -4 <= B && B <= 3)

type OuterBP : struct(layout = BitPacked) = {
    Tag : int
    Inner : InnerBP
} invariant (0 <= Tag && Tag <= 3)

[<EntryPoint>]
let main () : int =
    let o0 : OuterBP = { Tag = 3; Inner = { A = 5; B = -3 } }
    let o1 = { o0 with Tag = 1 }
    Console.writeln $"{o0.Tag}:{o0.Inner.A}:{o0.Inner.B}|{o1.Tag}:{o1.Inner.A}:{o1.Inner.B}"
    0
'@ "3:5:-3|1:5:-3"

# RT16: Rule 4 projection inheritance of View.disjoint from Tier-2 SoA into a new Tier-2 SoA
Assert-Native "RT16_Tier2ProjectionDisjointInheritance" @'
module M
type TripleSoA : struct(alignment = CacheLine) = {
    A : View<int>
    B : View<int>
    C : View<int>
} invariant (B.Length = A.Length && C.Length = A.Length && View.disjoint A B && View.disjoint A C && View.disjoint B C)

type PairSoA : struct(alignment = CacheLine) = {
    X : View<int>
    Y : View<int>
} invariant (Y.Length = X.Length && View.disjoint X Y)

let projectAC (t: TripleSoA) : PairSoA =
    { X = t.A; Y = t.C }

[<EntryPoint>]
let main () : int =
    let ar = Arena.create 512
    let t : TripleSoA = { A = Arena.alloc ar 8; B = Arena.alloc ar 8; C = Arena.alloc ar 8 }
    let p = projectAC t
    p.X.[2] <- 41
    p.Y.[2] <- 59
    Console.writeln $"{t.A.[2]}:{t.C.[2]}:{p.X.[2] + p.Y.[2]}"
    0
'@ "41:59:100"

# RT17: Arena.alloc rejects biased BitPacked (CCS8530), Arena.allocInit succeeds and runs natively
Assert-NegDiag "RT17a_Neg_ArenaAllocBiasedBitPacked" @'
module M
type OffsetBP : struct(layout = BitPacked) = {
    V : int
} invariant (-3 <= V && V <= 4)

let bad () : View<OffsetBP> =
    let ar = Arena.create 128
    Arena.alloc ar 4
'@ "CCS8530"

Assert-Native "RT17b_ArenaAllocInitBiasedBitPacked" @'
module M
type OffsetBP : struct(layout = BitPacked) = {
    V : int
} invariant (-3 <= V && V <= 4)

[<EntryPoint>]
let main () : int =
    let ar = Arena.create 128
    let vs : View<OffsetBP> = Arena.allocInit ar 4 (fun i -> { V = i - 3 })
    Console.writeln $"{vs.[0].V}:{vs.[1].V}:{vs.[2].V}:{vs.[3].V}"
    0
'@ "-3:-2:-1:0"

# RT18: Transitive ZeroInhabited rejects OuterBP containing biased InnerBP
Assert-NegDiag "RT18_Neg_NestedBiasedBitPackedZeroCreate" @'
module M
type InnerBP : struct(layout = BitPacked) = {
    B : int
} invariant (-4 <= B && B <= 3)

type OuterBP : struct(layout = BitPacked) = {
    Tag : int
    Inner : InnerBP
} invariant (0 <= Tag && Tag <= 3)

let bad () : OuterBP array =
    Array.zeroCreate 4
'@ "CCS8530"

# RT19: Settled SoA length-mismatch constructor MUST NOT circularly prove B.Length = A.Length
Assert-NegDiag "RT19_Neg_SoaLengthMismatchRejected" @'
module M
type LenPair : struct = {
    A : View<int>
    B : View<int>
} invariant (B.Length = A.Length && View.disjoint A B)

let badLen () : LenPair =
    let ar = Arena.create 256
    let a : View<int> = Arena.alloc ar 8
    let b : View<int> = Arena.alloc ar 4
    { A = a; B = b }
'@ "CCS848[23]"

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Red-Team Summary: $passed passed, $failed failed"
if ($failed -gt 0) { exit 1 } else { exit 0 }
