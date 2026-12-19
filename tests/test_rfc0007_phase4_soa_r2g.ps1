param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $ClefExe)) { throw "ClefExe not found: $ClefExe" }

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_rfc0007_p4_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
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
    $out = $outTask.Result + "`n" + $errTask.Result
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
        if ($snip.Length -gt 260) { $snip = $snip.Substring(0, 260) + "..." }
        Write-Host "         $snip"
        $script:failed++
    }
}

function Expect-PassAndRun([string]$Name, [string]$Code, [string]$ExpectedStdout, [string]$MlirMustMatch = "", [string]$MlirMustNotMatch = "", [string]$AnalysisMustMatch = "") {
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
    if ($AnalysisMustMatch -ne "" -and $rc.Output -notmatch $AnalysisMustMatch) {
        Write-Host "  [FAIL] $Name (analysis missing '$AnalysisMustMatch')" -ForegroundColor Red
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

Write-Host "=== RFC 0007 Phase 4: Two-Tier Inferred StructOfArrays, View.disjoint, Arena Fusion & Stdlib ==="

# P4-01: Flagship 5-column FnTable (mixed View + ReadOnlyView + BitPacked column + CacheLine + Tier 2)
Expect-PassAndRun "P4_01_FlagshipFnTableTier2" @"
module M
type AbiKind =
    | Void = 0
    | I32 = 1
    | I64 = 2
type ModId : struct = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
type Arity : struct = { Raw: int } invariant (0 <= Raw && Raw <= 255)
type FnMeta : struct(layout = BitPacked) = {
    AbiRet    : AbiKind
    Owner     : ModId
    IsGeneric : bool
    Arity     : Arity
}
type FnTable : struct(alignment = CacheLine) = {
    NameHash : View<int>
    DeclNode : View<int>
    Flags    : View<int>
    Meta     : View<FnMeta>
    BindPose : ReadOnlyView<int>
}
invariant (View.sameLength5 NameHash DeclNode Flags Meta BindPose
        && View.disjointAll5 NameHash DeclNode Flags Meta BindPose)

let updateAndRead (t: FnTable) (fi: int) : int =
    require (0 <= fi && fi < t.NameHash.Length)
    t.Flags.[fi] <- t.Flags.[fi] ||| 4
    let m = t.Meta.[fi]
    t.NameHash.[fi] + t.DeclNode.[fi] + t.Flags.[fi] + m.Owner.Raw + t.BindPose.[fi]

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 256
    let names = Arena.alloc a 4
    let decls = Arena.alloc a 4
    let flags = Arena.alloc a 4
    let defMeta = { AbiRet = AbiKind.I32; Owner = { Raw = 10 }; IsGeneric = true; Arity = { Raw = 2 } }
    let metas = Arena.allocFill a 4 defMeta
    let posesArr = [ 100; 200; 300; 400 ]
    let poses = View.asReadOnly (View.ofArray posesArr)
    names.[1] <- 7
    decls.[1] <- 20
    flags.[1] <- 1
    let tbl : FnTable = { NameHash = names; DeclNode = decls; Flags = flags; Meta = metas; BindPose = poses }
    let r = updateAndRead tbl 1
    Console.writeln $"{r}:{tbl.Meta.Length}"
    0
"@ "242:4" "memref<\?xi32, strided<\[1\], offset: \?>>"

# P4-02: Tier 1 (SharedLength only) — aliased { A = v; B = v } is sound and preserves exact aliased semantics
Expect-PassAndRun "P4_02_Tier1SharedLengthAliasedSound" @"
module M
type SharedPair : struct = {
    A : View<int>
    B : View<int>
} invariant (View.sameLength2 A B)

let bumpAndRead (p: SharedPair) (i: int) : int =
    require (0 <= i && i < p.A.Length)
    p.A.[i] <- 99
    p.B.[i]

[<EntryPoint>]
let main () : int =
    let raw = mutable [ 1; 2; 3; 4 ]
    let v = View.ofArray raw
    let p : SharedPair = { A = v; B = v }
    let r = bumpAndRead p 2
    Console.writeln $"{r}:{p.B.Length}"
    0
"@ "99:4"

# P4-03: Negative — Tier 2 rejects aliased { A = v; B = v }
Expect-Fail "P4_03_Neg_Tier2AliasedRejected" @"
module M
type DisjointPair : struct = {
    A : View<int>
    B : View<int>
} invariant (View.sameLength2 A B && View.disjoint A B)

let bad () : DisjointPair =
    let raw = mutable [ 1; 2; 3; 4 ]
    let v = View.ofArray raw
    { A = v; B = v }
"@ "CCS848[23]"

# P4-04: Negative — mutable column handle disqualifies invariant (CCS8489)
Expect-Fail "P4_04_Neg_MutableColumnHandle" @"
module M
type MutCols : struct = {
    mutable A : View<int>
    B : View<int>
} invariant (A.Length = B.Length)
"@ "CCS8489"

# P4-05a: Positive — All 4 View.disjoint ghost discharge rules
Expect-PassAndRun "P4_05a_ViewDisjointAll4Rules" @"
module M
type Disj2 : struct = {
    X : View<int>
    Y : View<int>
} invariant (X.Length = Y.Length && View.disjoint X Y)

let checkDisj (a: ReadOnlyView<int>) (b: ReadOnlyView<int>) : int =
    require (View.disjoint a b)
    a.Length + b.Length

let checkDisjTyped (a: ReadOnlyView<int>) (b: ReadOnlyView<bool>) : int =
    require (View.disjoint a b)
    a.Length + b.Length

[<EntryPoint>]
let main () : int =
    let mutable ar = Arena.create 64
    let v1 = Arena.alloc ar 4
    let v2 = Arena.alloc ar 4
    let rRule3Arena = checkDisj v1 v2
    let arr1 = [ 1; 2; 3; 4; 5; 6; 7; 8 ]
    let arr2 = [ 10; 20; 30; 40 ]
    let bArr = [ true; false; true; false ]
    let rRule1 = checkDisjTyped (View.ofArray arr2) (View.ofArray bArr)
    let rRule2 = checkDisj (View.ofArray arr1) (View.ofArray arr2)
    let s1 = View.slice 0 3 (View.ofArray arr1)
    let s2 = View.slice 4 7 (View.ofArray arr1)
    let rRule3Slice = checkDisj s1 s2
    let d : Disj2 = { X = v1; Y = v2 }
    let rRule4 = checkDisj d.X d.Y
    Console.writeln $"{rRule1}:{rRule2}:{rRule3Arena}:{rRule3Slice}:{rRule4}"
    0
"@ "8:12:8:8:8"

# P4-05b: Negative — overlapping View.slice fails View.disjoint
Expect-Fail "P4_05b_Neg_OverlappingSliceNotDisjoint" @"
module M
let needDisj (a: ReadOnlyView<int>) (b: ReadOnlyView<int>) : int =
    require (View.disjoint a b)
    a.Length
let bad () : int =
    let arr = [ 1; 2; 3; 4; 5; 6; 7; 8 ]
    let v = View.ofArray arr
    let s1 = View.slice 0 4 v
    let s2 = View.slice 4 7 v
    needDisj s1 s2
"@ "CCS848[23]"

# P4-06: Negative — Arena.fromArray wrapping unaligned external array for CacheLine-aligned SoA -> CCS8534
Expect-Fail "P4_06_Neg_ArenaFromArrayUnderAligned" @"
module M
type AlignedPair : struct(alignment = CacheLine) = {
    A : View<int>
    B : View<int>
} invariant (View.sameLength2 A B && View.disjoint A B)

let bad (ext: int array) : AlignedPair =
    require (ext.Length >= 64)
    let mutable ar = Arena.fromArray ext
    let a = Arena.alloc ar 4
    let b = Arena.alloc ar 4
    { A = a; B = b }
"@ "CCS8534"

# P4-07: Wide K=10 SoA struct across non-inlined call, closure capture, Option, and column escape to Simd.matchEq4
Expect-PassAndRun "P4_07_WideK10SoaEscapeOptionClosure" @"
module M
type Wide10 : struct = {
    C0 : View<int>; C1 : View<int>; C2 : View<int>; C3 : View<int>; C4 : View<int>
    C5 : View<int>; C6 : View<int>; C7 : View<int>; C8 : View<int>; C9 : View<int>
} invariant (
    C1.Length = C0.Length && C2.Length = C0.Length && C3.Length = C0.Length &&
    C4.Length = C0.Length && C5.Length = C0.Length && C6.Length = C0.Length &&
    C7.Length = C0.Length && C8.Length = C0.Length && C9.Length = C0.Length
)

let sumRow (w: Wide10) (i: int) : int =
    require (0 <= i && i < w.C0.Length)
    w.C0.[i] + w.C1.[i] + w.C2.[i] + w.C3.[i] + w.C4.[i] + w.C5.[i] + w.C6.[i] + w.C7.[i] + w.C8.[i] + w.C9.[i]

let findInC0 (w: Wide10) (needle: int) : int =
    require (w.C0.Length >= 4)
    let col = w.C0
    Simd.matchEq4 (View.toArray col) 0 needle

[<EntryPoint>]
let main () : int =
    let mutable a = Arena.create 128
    let c0 = Arena.allocFill a 4 1
    let c1 = Arena.allocFill a 4 2
    let c2 = Arena.allocFill a 4 3
    let c3 = Arena.allocFill a 4 4
    let c4 = Arena.allocFill a 4 5
    let c5 = Arena.allocFill a 4 6
    let c6 = Arena.allocFill a 4 7
    let c7 = Arena.allocFill a 4 8
    let c8 = Arena.allocFill a 4 9
    let c9 = Arena.allocFill a 4 10
    c0.[2] <- 42
    let w : Wide10 = { C0 = c0; C1 = c1; C2 = c2; C3 = c3; C4 = c4; C5 = c5; C6 = c6; C7 = c7; C8 = c8; C9 = c9 }
    let opt = Some w
    let f = fun (idx: int) ->
        match opt with
        | Some t -> if idx >= 0 && idx < t.C0.Length then sumRow t idx else 0
        | None -> 0
    let mask = findInC0 w 42
    Console.writeln $"{f 0}:{f 2}:{mask}"
    0
"@ "55:96:4"

# P4-08: Pure-Clef StructOfArrays stdlib module (fillColumn, mapColumnInPlace, mapColumn, zipMapColumns, findColumn, updateWhere)
Expect-PassAndRun "P4_08_StdlibStructOfArraysHelpers" @"
module M
type StatsTable : struct = {
    A : View<int>
    B : View<int>
    C : View<int>
} invariant (View.sameLength3 A B C && View.disjointAll3 A B C)

[<EntryPoint>]
let main () : int =
    let mutable ar = Arena.create 64
    let ca = Arena.alloc ar 4
    let cb = Arena.alloc ar 4
    let cc = Arena.alloc ar 4
    let t : StatsTable = { A = ca; B = cb; C = cc }
    StructOfArrays.fillColumn t.A 10
    t.A.[2] <- 25
    StructOfArrays.mapColumnInPlace t.A (fun x -> x + 1)
    StructOfArrays.mapColumn t.A t.B (fun x -> x * 2)
    StructOfArrays.zipMapColumns t.A t.B t.C (fun x y -> x + y)
    let hit = StructOfArrays.findColumn t.A 26
    StructOfArrays.updateWhere t.A t.C (fun x -> x = 26) (fun v -> v + 100)
    Console.writeln $"{t.A.[0]}:{t.B.[0]}:{t.C.[0]}:{t.C.[2]}:{hit}"
    0
"@ "11:22:33:178:2"

# P4-09: Cardinal Sin #9 — permuted sameLength equations settle Tier 1 identically
Expect-PassAndRun "P4_09_CardinalSin9PermutedSameLength" @"
module M
type Perm3 : struct = {
    A : View<int>
    B : View<int>
    C : View<int>
} invariant (C.Length = A.Length && B.Length = C.Length)

let readAll (p: Perm3) (i: int) : int =
    require (0 <= i && i < p.B.Length)
    p.A.[i] + p.B.[i] + p.C.[i]

[<EntryPoint>]
let main () : int =
    let mutable ar = Arena.create 32
    let va = Arena.allocFill ar 4 10
    let vb = Arena.allocFill ar 4 20
    let vc = Arena.allocFill ar 4 30
    let p : Perm3 = { A = va; B = vb; C = vc }
    Console.writeln $"{readAll p 3}"
    0
"@ "60"

# @spec-test: rule.view.disjoint.supplied@0154, rule.invariant.type.premise-eliminate@0159
$readPair = @'
module ReadPair
type Pair : struct = {
    A : ReadOnlyView<int>
    B : ReadOnlyView<int>
} invariant (A.Length = B.Length)

let inspect (p: Pair) : int =
    prove (View.disjoint p.A p.B)
    p.A.Length + p.B.Length

[<EntryPoint>]
let main () : int =
    let a : int array = Array.create 1 7
    let v = View.asReadOnly (View.ofArray a)
    let b : int array = Array.create 1 9
    let w = View.asReadOnly (View.ofArray b)
    let pair : Pair = { A = v; B = v }
    Console.writeln (Format.int (inspect pair))
    0
'@
Expect-Fail "P4_ReadOnlyAlias" $readPair "CCS8483"
$disjointPair = $readPair.Replace('A.Length = B.Length)', 'A.Length = B.Length && View.disjoint A B)')
Expect-Fail "P4_ReadOnlyAliasAtConstruction" $disjointPair "CCS8482"
Expect-PassAndRun "P4_ReadOnlyDisjoint" $disjointPair.Replace('B = v }', 'B = w }') "2"
Expect-PassAndRun "P4_ReadOnlySharing" $readPair.Replace('prove (View.disjoint p.A p.B)', 'prove (p.A.Length = p.B.Length)') "2"

# Two cursors may start at byte zero of the same backing array.
# @spec-test: rule.view.disjoint.supplied@0154, rule.arena.alloc-capacity-required@0223
$backing = @'
module Cursor
[<EntryPoint>]
let main () : int =
    let b : int array = Array.zeroCreate 4
    let d : int array = Array.zeroCreate 4
    let first = Arena.fromArray b
    let second = Arena.fromArray b
    let x : View<int> = Arena.alloc first 1
    let y : View<int> = Arena.alloc second 1
    prove (View.disjoint x y)
    Console.writeln (Format.int (x.Length + y.Length))
    0
'@
Expect-Fail "P4_OverlappingCursors" $backing "CCS8483"
Expect-Fail "P4_OverlappingWidths" $backing.Replace('y : View<int>', 'y : View<bool>') "CCS8483"
Expect-Fail "P4_OverlappingAfterReset" $backing.Replace('    let x :', "    Arena.reset second`n    let x :") "CCS8483"
Expect-PassAndRun "P4_SeparateBackings" $backing.Replace('second = Arena.fromArray b', 'second = Arena.fromArray d') "2"
Expect-PassAndRun "P4_SharedCursor" $backing.Replace('second = Arena.fromArray b', 'second = first') "2"

# P4-10: FPGA CIRCT independent seq.firmem BRAM banks at Tier 2
$fpgaFile = Join-Path $tmpRoot "P4_10_FpgaTier2Bram.clef"
$fpgaOut = Join-Path $tmpRoot "P4_10_FpgaTier2Bram.mlir"
[System.IO.File]::WriteAllText($fpgaFile, @"
module M
type BramTable : struct = {
    ColA : View<int>
    ColB : View<int>
} invariant (View.sameLength2 ColA ColB && View.disjoint ColA ColB)
let dummy (x: int) : int = x + 1
"@, (New-Object System.Text.UTF8Encoding($false)))
$rf = Run-Cmd "compile `"$fpgaFile`" --target fpga -o `"$fpgaOut`" --no-cache"
if ($rf.Code -eq 0 -and (Test-Path $fpgaOut) -and ([System.IO.File]::ReadAllText($fpgaOut) -match 'seq\.firmem')) {
    Write-Host "  [PASS] P4_10_FpgaTier2Bram (FPGA seq.firmem BRAM banks)" -ForegroundColor Green
    $passed++
} else {
    Write-Host "  [FAIL] P4_10_FpgaTier2Bram (rc=$($rf.Code), missing seq.firmem)" -ForegroundColor Red
    $failed++
}

Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Phase 4 Summary: $passed passed, $failed failed"
if ($failed -ne 0) { exit 1 }
