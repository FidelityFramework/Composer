param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $ClefExe)) { throw "ClefExe not found: $ClefExe" }

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_rfc0007_p1_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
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

Write-Host "=== RFC 0007 Phase 1: Pure Indexer & Column-Read Key Atoms (sec 8.1) ==="

# P1-01: Guard on `arr.[int Tag.A] > 0` flows directly into branch without manual `let v = ...`
Expect-Pass "P1_01_EnumCastIndexGuardAtom" @"
module M
type Slot =
    | Count = 0
    | Limit = 1
    | Offset = 2
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) : int =
    require (arr.Length >= 4)
    if arr.[int Slot.Limit] > 0 then usePos arr.[int Slot.Limit]
    else 0
"@

# P1-02: Pure total slot helper with `ensure fun r -> r = int s + 2` flows directly into branch
Expect-Pass "P1_02_PureSlotHelperConstIndexAtom" @"
module M
type Slot =
    | A = 0
    | B = 1
let slotIdx (s: Slot) : int =
    require (int s >= 0 && int s <= 1)
    ensure fun r -> r = int s + 2
    int s + 2
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) : int =
    require (arr.Length >= 8)
    if arr.[slotIdx Slot.B] > 0 then usePos arr.[slotIdx Slot.B]
    else 0
"@

# P1-03: Pure total symbolic offset helper `slotSym i` (`ensure fun r -> r = i + 2`) flows directly
Expect-Pass "P1_03_PureSlotHelperSymbolicIndexAtom" @"
module M
let slotSym (i: int) : int =
    require (0 <= i && i < 100)
    ensure fun r -> r = i + 2
    i + 2
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) (i: int) : int =
    require (0 <= i && i < 100 && arr.Length >= 104)
    if arr.[slotSym i] > 0 then usePos arr.[slotSym i]
    else 0
"@

# P1-04: Cardinal Sin #9 spelling equivalence: `arr.[int Slot.B + 2]`, `arr.[2 + int Slot.B]`, `arr.[IDX_THREE]`, `arr.[3]`
Expect-Pass "P1_04_CardinalSin9EquivalentIndexSpellings" @"
module M
type Slot =
    | A = 0
    | B = 1
let [<Literal>] IDX_THREE = 3
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) (i: int) : int =
    require (arr.Length >= 16 && 0 <= i && i < 10)
    let r1 = if arr.[int Slot.B + 2] > 0 then usePos arr.[IDX_THREE] else 0
    let r2 = if arr.[2 + int Slot.B] > 0 then usePos arr.[3] else 0
    let r3 = if arr.[i + 2] > 0 then usePos arr.[2 + i] else 0
    r1 + r2 + r3
"@

# P1-05: Large indices (> 65535) must NEVER collide in `ccHashIdxConst` (`arr.[0]` vs `arr.[65536]`)
Expect-Fail "P1_05_Neg_LargeConstIndexNo16BitCollision" @"
module M
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) : int =
    require (arr.Length >= 70000)
    if arr.[0] > 0 then usePos arr.[65536]
    else 0
"@ "CCS848[23]"

# P1-06: Preserved across write to fresh/disjoint array
Expect-Pass "P1_06_PreservedAcrossFreshDisjointWrite" @"
module M
type Slot =
    | A = 0
    | B = 1
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) : int =
    require (arr.Length >= 8)
    let scratch : int array = Array.zeroCreate 8
    if arr.[int Slot.B] > 0 then
        scratch.[1] <- 99
        usePos arr.[int Slot.B]
    else 0
"@

# P1-07: Preserved across write to proven-distinct index in same array
Expect-Pass "P1_07_PreservedAcrossDistinctIndexWrite" @"
module M
type Slot =
    | A = 0
    | B = 1
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) : int =
    require (arr.Length >= 8)
    if arr.[int Slot.B] > 0 then
        arr.[int Slot.A] <- 0
        usePos arr.[int Slot.B]
    else 0
"@

# P1-08: Negative — write to same constant/enum index MUST invalidate guard fact!
Expect-Fail "P1_08_Neg_WriteSameEnumIndexInvalidates" @"
module M
type Slot =
    | A = 0
    | B = 1
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) : int =
    require (arr.Length >= 8)
    if arr.[int Slot.B] > 0 then
        arr.[1] <- 0
        usePos arr.[int Slot.B]
    else 0
"@ "CCS848[23]"

# P1-09: Negative — aliasing write `other.[1] <- 0` (where `other` may alias `arr`) MUST invalidate!
Expect-Fail "P1_09_Neg_AliasingWriteInvalidates" @"
module M
type Slot =
    | A = 0
    | B = 1
let usePos (x: int) : int =
    require (x > 0)
    x
let test (arr: int array) (other: int array) : int =
    require (arr.Length >= 8 && other.Length >= 8)
    if arr.[int Slot.B] > 0 then
        other.[1] <- 0
        usePos arr.[int Slot.B]
    else 0
"@ "CCS848[23]"

# P1-10: Negative — indexed record field read `xs.[i].Val > 0` MUST be invalidated by `xs.[i] <- z`!
Expect-Fail "P1_10_Neg_IndexedRecordFieldWriteInvalidates" @"
module M
[<Struct>]
type Box = { Val: int }
let usePos (x: int) : int =
    require (x > 0)
    x
let test (xs: Box array) (i: int) : int =
    require (0 <= i && i < xs.Length)
    if xs.[i].Val > 0 then
        xs.[i] <- { Val = -1 }
        usePos xs.[i].Val
    else 0
"@ "CCS848[23]"

Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Phase 1 Summary: $passed passed, $failed failed"
if ($failed -ne 0) { exit 1 }
