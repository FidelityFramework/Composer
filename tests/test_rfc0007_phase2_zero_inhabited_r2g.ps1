param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $ClefExe)) { throw "ClefExe not found: $ClefExe" }

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_rfc0007_p2_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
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

function Expect-Pass([string]$Name, [string]$Code) {
    $r = Run-Check $Name $Code
    if ($r.Code -eq 0 -and $r.Output -match 'check: OK') {
        Write-Host "  [PASS] $Name" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "  [FAIL] $Name (rc=$($r.Code))" -ForegroundColor Red
        $snip = ($r.Output -replace "`r?`n", " ")
        if ($snip.Length -gt 240) { $snip = $snip.Substring(0, 240) + "..." }
        Write-Host "         $snip"
        $script:failed++
    }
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

function Expect-PassAndRun([string]$Name, [string]$Code, [string]$ExpectedStdout, [switch]$SkipJsir) {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    $exe = Join-Path $tmpRoot ($Name + ".exe")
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
    if (-not $SkipJsir) {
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
    Write-Host "  [PASS] $Name (stdout='$runOut')" -ForegroundColor Green
    $script:passed++
}

Write-Host "=== RFC 0007 Phase 2: StructLayout Attrs, ZeroInhabited('T), Arena.allocFill/allocInit ==="

# P2-01: StructLayout(LayoutKind.Sequential, Pack = 1, Alignment = AlignmentKind.CacheLine) parses cleanly
Expect-Pass "P2_01_StructLayoutSequentialPackAlign" @"
module M
type Header : struct(layout = Sequential, pack = 1, alignment = CacheLine) = { Tag: int; Size: int }
let mk (t: int) (s: int) : Header = { Tag = t; Size = s }
"@

# P2-02: Invalid StructLayout argument -> CCS8535
Expect-Fail "P2_02_Neg_StructLayoutInvalidArg" @"
module M
type Bad : struct(layout = BogusKind) = { A: int }
"@ "CCS8535"

# P2-03: Pack = 1 on LayoutKind.BitPacked -> CCS8533
Expect-Fail "P2_03_Neg_PackOnBitPackedRejected" @"
module M
type BadPack : struct(layout = BitPacked, pack = 1) = { Flag: bool }
"@ "CCS8533"

# P2-04: Bare-field shorthand invariant `invariant (1 <= Raw && Raw <= 4095)` works identically to `invariant fun`
Expect-PassAndRun "P2_04_BareFieldInvariantShorthand" @"
module M
type ModId : struct = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
let getRaw (m: ModId) : int =
    ensure fun r -> 1 <= r && r <= 4095
    m.Raw
[<EntryPoint>]
let main () : int =
    let m = { Raw = 42 }
    Console.writeln (Format.int (getRaw m))
    0
"@ "42"

# P2-05: ZeroInhabited negative — closed enum without 0 rejected on Array.zeroCreate -> CCS8530
Expect-Fail "P2_05_Neg_ZeroCreateNonZeroEnum" @"
module M
type NonZeroTag =
    | Alpha = 1
    | Beta = 2
let bad () : NonZeroTag array = Array.zeroCreate<NonZeroTag> 4
"@ "CCS8530"

# P2-06: ZeroInhabited positive — closed enum WITH 0 admitted on Array.zeroCreate
Expect-Pass "P2_06_ZeroCreateZeroEnumAllowed" @"
module M
type ZeroTag =
    | Empty = 0
    | Full = 1
let ok () : ZeroTag array = Array.zeroCreate<ZeroTag> 4
"@

# P2-07: ZeroInhabited negative — struct transitively containing NonZeroTag rejected -> CCS8530
Expect-Fail "P2_07_Neg_ZeroCreateStructWithNonZeroEnum" @"
module M
type NonZeroTag =
    | Alpha = 1
    | Beta = 2
type Entry : struct = { Kind: NonZeroTag; Value: int }
let bad () : Entry array = Array.zeroCreate<Entry> 4
"@ "CCS8530"

# P2-08: ZeroInhabited positive — Array.create on NonZeroTag & invariant struct works and runs natively + JSIR
Expect-PassAndRun "P2_08_ArrayCreateNonZeroInhabited" @"
module M
type NonZeroTag =
    | Alpha = 1
    | Beta = 2
type ModId : struct = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
[<EntryPoint>]
let main () : int =
    let tags = Array.create 4 NonZeroTag.Alpha
    let mods = Array.create 4 { Raw = 7 }
    Console.writeln (Format.int (int tags.[2] + mods.[3].Raw))
    0
"@ "8"

# P2-09: Arena.allocFill & Arena.allocInit on non-ZeroInhabited type (native + JSIR execution!)
Expect-PassAndRun "P2_09_ArenaAllocFillAndAllocInit" @"
module M
type ModId : struct = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
[<EntryPoint>]
let main () : int =
    let mutable arena = Arena.create 256
    let filled : View<ModId> = Arena.allocFill &arena 4 { Raw = 10 }
    let inited : View<int> = Arena.allocInit &arena 4 (fun i -> i * 3 + 1)
    let sum = filled.[0].Raw + filled.[3].Raw + inited.[2]
    Console.writeln (Format.int sum)
    0
"@ "27"

# P2-10: Arena.alloc on non-ZeroInhabited type rejected with CCS8530
Expect-Fail "P2_10_Neg_ArenaAllocNonZeroInhabited" @"
module M
type NonZeroTag =
    | Alpha = 1
    | Beta = 2
let bad () : int =
    let mutable arena = Arena.create 64
    let v : View<NonZeroTag> = Arena.alloc &arena 4
    v.Length
"@ "CCS8530"

# P2-11: Arena.remaining & Arena.reset roundtrip (native + JSIR!)
Expect-PassAndRun "P2_11_ArenaRemainingAndReset" @"
module M
[<EntryPoint>]
let main () : int =
    let mutable arena = Arena.create 64
    let a : View<int> = Arena.alloc &arena 10
    let used = a.Length
    let r1 = Arena.remaining arena
    Arena.reset &arena
    let r2 = Arena.remaining arena
    Console.writeln (Format.int (used + r1 + r2))
    0
"@ "128"

# @spec-test: rule.region.lifetime-containment@0167, rule.arena.reset-invalidates-views@0223
Expect-Fail "P2_12_Neg_LengthAfterReset" @"
module M
[<EntryPoint>]
let main () : int =
    let mutable arena = Arena.create 64
    let a : View<int> = Arena.alloc &arena 10
    let r1 = Arena.remaining arena
    Arena.reset &arena
    let r2 = Arena.remaining arena
    Console.writeln (Format.int (a.Length + r1 + r2))
    0
"@ "CLEF7027"

Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Phase 2 Summary: $passed passed, $failed failed"
if ($failed -ne 0) { exit 1 }
