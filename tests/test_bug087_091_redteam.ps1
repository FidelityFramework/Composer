param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = "Stop"
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path $env:TEMP ("clef_bug087_091_rt_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

function Run-Check {
    param([string]$Name, [string]$Code, [switch]$ExpectFail, [string]$ExpectPattern = "", [switch]$EmitMlir, [string[]]$MlirMustMatch = @(), [string]$MlirMustNotMatch = "", [switch]$RunNative, [string]$ExpectStdout = "")
    $src = Join-Path $tmpDir ($Name + ".clef")
    [System.IO.File]::WriteAllText($src, $Code)
    $out = ""
    $ec = 0
    $mlirTxt = ""
    $exeOut = ""
    if ($RunNative) {
        $exePath = Join-Path $tmpDir ($Name + ".exe")
        $mlirTxt = (& $ClefExe compile $src --analysis --no-cache --emit-mlir 2>&1 | Out-String)
        $out = (& $ClefExe compile $src --analysis --no-cache -o $exePath 2>&1 | Out-String)
        $ec = $LASTEXITCODE
        if ($ec -eq 0 -and (Test-Path $exePath)) {
            $exeOut = (& $exePath 2>&1 | Out-String).Trim()
        }
    } elseif ($EmitMlir) {
        $out = (& $ClefExe compile $src --analysis --no-cache --emit-mlir 2>&1 | Out-String)
        $ec = $LASTEXITCODE
        $mlirTxt = $out
    } else {
        $out = (& $ClefExe compile $src --check-only --analysis --no-cache 2>&1 | Out-String)
        $ec = $LASTEXITCODE
    }

    $ok = $true
    $reason = ""
    if ($ExpectFail) {
        if ($ec -eq 0) { $ok = $false; $reason = "Expected failure, got exit 0" }
        elseif ($ExpectPattern -ne "" -and $out -notmatch $ExpectPattern) {
            $ok = $false; $reason = "Failed with wrong diagnostic (expected /$ExpectPattern/): $($out.Trim())"
        }
    } else {
        if ($ec -ne 0) { $ok = $false; $reason = "Expected exit 0, got ${ec}: $($out.Trim())" }
        else {
            foreach ($pat in $MlirMustMatch) {
                if ($pat -ne "" -and $mlirTxt -notmatch $pat) {
                    $ok = $false; $reason = "MLIR missing /$pat/"; break
                }
            }
        }
        if ($ok -and $MlirMustNotMatch -ne "" -and $mlirTxt -match $MlirMustNotMatch) {
            $ok = $false; $reason = "MLIR unexpectedly matched /$MlirMustNotMatch/"
        }
        elseif ($ok -and $RunNative -and $ExpectStdout -ne "" -and $exeOut -ne $ExpectStdout) {
            $ok = $false; $reason = "Native stdout mismatch: expected '$ExpectStdout', got '$exeOut'"
        }
    }

    if ($ok) {
        Write-Host "  [PASS] $Name" -ForegroundColor Green
        $script:pass++
    } else {
        Write-Host "  [FAIL] $Name -- $reason" -ForegroundColor Red
        $script:fail++
    }
}

Write-Host "=== Adversarial Red-Team Suite (BUG-087 .. BUG-091 + ccThmCache) ==="

# RT087a: Positive CHandle/FnPtr equality, Option<CHandle<T>>, generics, zero unrealized_conversion_cast
Run-Check -Name "RT087a_CHandle_FnPtr_Generics_And_ABI" -EmitMlir `
    -MlirMustMatch @('func\.func @clef_wrapOpt\(%v0: i64\)', 'func\.func @clef_idHandle_m0\(%v0: i64\) -> i64', 'func\.func private @sqlite3_open\(memref<\?xi8>\) -> i64', 'func\.func private @sqlite3_close\(i64\) -> i64') `
    -MlirMustNotMatch 'unrealized_conversion_cast' -Code @'
module Rt087a

type DbA = { TagA: int }

[<FidelityExtern("sqlite3", "sqlite3_open")>]
val c_open (path: string) : Option<CHandle<DbA>>

[<FidelityExtern("sqlite3", "sqlite3_close")>]
val c_close (db: Option<CHandle<DbA>>) : int

[<FidelityExtern("sqlite3", "set_cb")>]
val c_set_cb (cb: FnPtr<int -> int>) : int

let idHandle (h: CHandle<'T>) : CHandle<'T> = h

let sameHandle (a: CHandle<DbA>) (b: CHandle<DbA>) : bool =
    (idHandle a = b) && not (a <> b)

let wrapOpt (h: CHandle<DbA>) : int =
    let s : Option<CHandle<DbA>> = Some (idHandle h)
    let n : Option<CHandle<DbA>> = None
    c_close s + c_close n

[<EntryPoint>]
let main (argv: string array) : int =
    match c_open "test.db" with
    | Some db ->
        if sameHandle db db then wrapOpt db else 1
    | None -> 0
'@

# RT087b: Option<CHandle<DbA>> != Option<CHandle<DbB>>
Run-Check -Name "RT087b_OptionCHandle_PhantomMismatch_Rejected" -ExpectFail -ExpectPattern 'CCS0001' -Code @'
module Rt087b
type DbA = { A: int }
type DbB = { B: int }
let takeB (x: Option<CHandle<DbB>>) : int = 0
let bad (x: Option<CHandle<DbA>>) : int = takeB x
[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT087c: FnPtr<int -> int> != FnPtr<int -> bool>
Run-Check -Name "RT087c_FnPtr_SignatureMismatch_Rejected" -ExpectFail -ExpectPattern 'CCS0001' -Code @'
module Rt087c
let takeB (f: FnPtr<int -> bool>) : int = 0
let bad (f: FnPtr<int -> int>) : int = takeB f
[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT087d: CHandle arithmetic/bitwise/ordering/indexing/field access rejected
Run-Check -Name "RT087d_CHandle_NoSub" -ExpectFail -ExpectPattern 'CCS0001' -Code @'
module Rt087d
type DbA = { A: int }
let bad (h: CHandle<DbA>) : int = h - 1
[<EntryPoint>]
let main (argv: string array) : int = 0
'@

Run-Check -Name "RT087e_CHandle_NoBitwise" -ExpectFail -ExpectPattern 'CCS0001' -Code @'
module Rt087e
type DbA = { A: int }
let bad (h: CHandle<DbA>) : int = h &&& 7
[<EntryPoint>]
let main (argv: string array) : int = 0
'@

Run-Check -Name "RT087f_CHandle_NoOrdering" -ExpectFail -ExpectPattern 'CCS0001' -Code @'
module Rt087f
type DbA = { A: int }
let bad (a: CHandle<DbA>) (b: CHandle<DbA>) : bool = a < b
[<EntryPoint>]
let main (argv: string array) : int = 0
'@

Run-Check -Name "RT087g_CHandle_NoIndexing" -ExpectFail -ExpectPattern 'CCS0001' -Code @'
module Rt087g
type DbA = { A: int }
let bad (h: CHandle<DbA>) : int = h.[0]
[<EntryPoint>]
let main (argv: string array) : int = 0
'@

Run-Check -Name "RT087h_FnPtr_NoArith" -ExpectFail -ExpectPattern 'CCS0001' -Code @'
module Rt087h
let bad (f: FnPtr<int -> int>) : int = f + 1
[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT088a: Cardinal Sin #9 equivalent spellings for disjunctive callee ensure
Run-Check -Name "RT088a_DisjunctiveEnsure_Sin9_Spellings" -Code @'
module Rt088a

let findByte (buf: int array) (off: int) (len: int) (target: int) : int =
    require (0 <= off && 0 <= len && off + len <= buf.Length)
    ensure fun r -> r = -1 || (off <= r && r < off + len)
    let mutable p = off
    let mutable found = -1
    let endIdx = off + len
    while p < endIdx && found = -1 do
        invariant (off <= p && p <= endIdx && (found = -1 || (off <= found && found < endIdx)))
        decreases (endIdx - p)
        if buf.[p] = target then found <- p
        p <- p + 1
    found

let useReversed (buf: int array) : int =
    require (buf.Length >= 8)
    ensure fun r -> r >= 0 && r < buf.Length
    let c = findByte buf 0 buf.Length 44
    if 0 <= c then c else 0

let useNeq (buf: int array) : int =
    require (buf.Length >= 8)
    ensure fun r -> r >= 0 && r < buf.Length
    let c = findByte buf 0 buf.Length 44
    if c <> -1 then c else 0

let useNotLt (buf: int array) : int =
    require (buf.Length >= 8)
    ensure fun r -> r >= 0 && r < buf.Length
    let c = findByte buf 0 buf.Length 44
    if not (c < 0) then c else 0

let useChained (buf: int array) : int =
    require (buf.Length >= 8)
    ensure fun r -> r >= 0 && r <= buf.Length
    let c1 = findByte buf 0 buf.Length 44
    if c1 >= 0 then
        let c2 = findByte buf c1 (buf.Length - c1) 59
        if c2 >= 0 then c2 else c1
    else 0

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT088b: Negative soundness — forgetting to guard `-1` MUST be rejected
Run-Check -Name "RT088b_DisjunctiveEnsure_Unguarded_Rejected" -ExpectFail -ExpectPattern 'CCS8483' -Code @'
module Rt088b

let findByte (buf: int array) (len: int) : int =
    require (0 <= len && len <= buf.Length)
    ensure fun r -> r = -1 || (0 <= r && r < len)
    if len > 0 then 0 else -1

let bad (buf: int array) : int =
    require (buf.Length >= 4)
    ensure fun r -> r >= 0
    findByte buf buf.Length

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT089a: Cardinal Sin #9 swapped operands & reversed comparisons
Run-Check -Name "RT089a_LinearAlias_Sin9_Swapped_Reversed" -Code @'
module Rt089a

let copySwapped (src: int array) (off: int) (len: int) : int =
    require (0 <= off && 0 <= len && len + off <= src.Length)
    ensure fun r -> r >= 0 && r <= src.Length
    let endIdx = off + len
    let mutable acc = 0
    let mutable i = off
    while i < endIdx do
        invariant (off <= i && i <= endIdx)
        decreases (endIdx - i)
        acc <- src.[i]
        i <- i + 1
    endIdx

let copyReversedCmp (src: int array) (off: int) (len: int) : int =
    require (0 <= off && 0 <= len && src.Length >= off + len)
    ensure fun r -> r >= 0 && r <= src.Length
    let endIdx = len + off
    let runLen = endIdx - off
    if 0 < runLen then
        let _ = src.[off]
        endIdx
    else off

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT089b: Negative soundness — mutating `endIdx` MUST NOT retain stale linear alias
Run-Check -Name "RT089b_MutableAlias_Invalidated_Rejected" -ExpectFail -ExpectPattern 'CCS8483' -Code @'
module Rt089b

let bad (src: int array) (off: int) (len: int) : int =
    require (0 <= off && 0 <= len && off + len <= src.Length)
    ensure fun r -> r <= src.Length
    let mutable endIdx = off + len
    endIdx <- endIdx + 1
    endIdx

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT089c: Negative soundness — unbounded `off + len` MUST NOT be proved overflow-safe
Run-Check -Name "RT089c_UnboundedSum_NotOverflowSafe_Rejected" -ExpectFail -ExpectPattern 'CCS8483' -Code @'
module Rt089c

let bad (off: int) (len: int) : int =
    require (0 <= off && 0 <= len)
    ensure fun r -> r >= 0
    off + len

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT090a: Positive `for` loop with 0..arr.Length-1 and nested `if`
Run-Check -Name "RT090a_ForLoop_NestedIf_Monotonic" -Code @'
module Rt090a

let countTwoKinds (arr: int array) : int =
    require (arr.Length <= 100000)
    ensure fun r -> r >= 1
    let mutable cps = 0
    for i in 0 .. arr.Length - 1 do
        if arr.[i] = 1 then
            cps <- cps + 1
        elif arr.[i] = 2 then
            cps <- cps + 1
    cps * 10 + 1

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT090b: Negative soundness — unbounded `n` in `for i in 0 .. n` MUST NOT prove `cps * 10 + 1 >= 0`
Run-Check -Name "RT090b_ForLoop_UnboundedN_MulOverflow_Rejected" -ExpectFail -ExpectPattern 'CCS8483' -Code @'
module Rt090b

let bad (n: int) : int =
    require (0 <= n)
    ensure fun r -> r >= 0
    let mutable cps = 0
    for i in 0 .. n do
        if (i &&& 1) = 0 then
            cps <- cps + 1
    cps * 10 + 1

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT090c: Negative soundness — decrementing accumulator MUST NOT prove `cps >= 0`
Run-Check -Name "RT090c_ForLoop_Decrement_Rejected" -ExpectFail -ExpectPattern 'CCS8483' -Code @'
module Rt090c

let bad (n: int) : int =
    require (0 <= n && n <= 1000)
    ensure fun r -> r >= 0
    let mutable cps = 0
    for i in 0 .. n - 1 do
        if (i &&& 1) = 0 then
            cps <- cps - 1
    cps

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT090d: Negative soundness — doubling accumulator MUST NOT prove `cps <= n`
Run-Check -Name "RT090d_ForLoop_Doubling_Rejected" -ExpectFail -ExpectPattern 'CCS8483' -Code @'
module Rt090d

let bad (n: int) : int =
    require (0 <= n && n <= 1000)
    ensure fun r -> r <= n
    let mutable cps = 0
    for i in 0 .. n - 1 do
        cps <- cps * 2 + 1
    cps

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# RT091a: Mixed record (one octet field + one wide int array field) — selective promotion + exact native output
Run-Check -Name "RT091a_OctetPromotion_MixedRecord_Selective" -RunNative `
    -MlirMustMatch @('func\.func @clef_sumBytes\(%v0: memref<\?xi8, strided<\[1\], offset: \?>>\)', 'memref<\?xi64>') `
    -ExpectStdout '100255' -Code @'
module Rt091a

type Mixed = { Bytes: int array; Wide: int array }

let sumBytes (v: ReadOnlyView<int>) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < v.Length do
        invariant (0 <= i && i <= v.Length)
        decreases (v.Length - i)
        acc <- acc + v.[i]
        i <- i + 1
    acc

[<EntryPoint>]
let main (argv: string array) : int =
    let b : int array = Array.zeroCreate 2
    b.[0] <- 200
    b.[1] <- 55
    let w : int array = Array.zeroCreate 1
    w.[0] <- 100000
    let m : Mixed = { Bytes = b; Wide = w }
    let ro = View.asReadOnly (View.ofArray m.Bytes)
    Console.writeln (Format.int (sumBytes ro + m.Wide.[0]))
    0
'@

# RT091b: Poisoning soundness — writing 300 via View.slice of a record field MUST poison the record field (no truncation to 44!)
Run-Check -Name "RT091b_OctetPromotion_SliceWritePoison_Sound" -RunNative -ExpectStdout '300' -Code @'
module Rt091b

type Holder = { Data: int array }

[<EntryPoint>]
let main (argv: string array) : int =
    let a : int array = Array.zeroCreate 4
    a.[0] <- 10
    let h : Holder = { Data = a }
    let v = View.ofArray h.Data
    let s = View.slice 0 2 v
    s.[0] <- 300
    Console.writeln (Format.int h.Data.[0])
    0
'@

# RT091c: Poisoning soundness — helper called with both octet and wide ReadOnlyView MUST poison safely (no truncation!)
Run-Check -Name "RT091c_OctetPromotion_PolymorphicCallsitePoison_Sound" -RunNative -ExpectStdout '1165' -Code @'
module Rt091c

let sumRo (v: ReadOnlyView<int>) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < v.Length do
        invariant (0 <= i && i <= v.Length)
        decreases (v.Length - i)
        acc <- acc + v.[i]
        i <- i + 1
    acc

[<EntryPoint>]
let main (argv: string array) : int =
    let oct : int array = Array.zeroCreate 1
    oct.[0] <- 65
    let wide : int array = Array.zeroCreate 2
    wide.[0] <- 500
    wide.[1] <- 600
    let r1 = sumRo (View.asReadOnly (View.ofArray oct))
    let r2 = sumRo (View.asReadOnly (View.ofArray wide))
    Console.writeln (Format.int (r1 + r2))
    0
'@

# RT091d: Extern [<Abi(Uint8)>] inref<int array> MUST agree with promoted memref<?xi8> caller argument!
Run-Check -Name "RT091d_OctetPromotion_ExternInrefUint8_MatchesCallsite" -EmitMlir `
    -MlirMustMatch @('func\.func @clef_c_take_bytes\(%v0: memref<\?xi8>\)', 'func\.call @clef_c_take_bytes\(%v[0-9]+\) : \(memref<\?xi8>\) -> i64') -Code @'
module Rt091d

[<FidelityExtern("libc", "c_take_bytes")>]
val c_take_bytes ([<Abi(Uint8)>] buf: inref<int array>) : int

[<EntryPoint>]
let main (argv: string array) : int =
    let a : int array = Array.zeroCreate 8
    a.[0] <- 24
    c_take_bytes a
'@

# RT_ThmCache: Soundness regression for pre-existing LinCnt=1 ex-falso ccThmCache poisoning bug
Run-Check -Name "RT_ThmCache_LinCnt1_ExFalso_NoPoison" -ExpectFail -ExpectPattern 'CCS8483' -Code @'
module RtThmCache

let poison (x1: int) (x2: int) (x3: int) (cnt: int) : unit =
    require (x1 >= 0 && x2 >= 0 && x3 >= 0 && x1 + x2 + x3 <= -1)
    let mutable i = 0
    while i < cnt do
        invariant (0 <= i && i <= cnt)
        decreases (cnt - i)
        i <- i + 1

let bad1 (cnt: int) : unit =
    let mutable i = 0
    while i < cnt do
        invariant (0 <= i && i <= cnt)
        decreases (cnt - i)
        i <- i + 1

[<EntryPoint>]
let main (argv: string array) : int = 0
'@

# @spec-test: rule.saturation.unbounded@0239, rule.saturation.equivalence@0239, rule.standing.exactly-one@0009
# Two premise keys per contract. The last pair lands past the first page.
$prefix = "module CachePressure`n" + ((1..2500 | ForEach-Object {
    "let f$_ (x: int) : int =`n    require (x >= $_)`n    ensure fun r -> r + 0 >= $_`n    x`n"
}) -join "`n")
foreach ($bound in 2500, 2501) {
    $file = Join-Path $tmpDir "RT_ThmCache_Pages_$bound.clef"
    $last = "let replay (x: int) : int =`n    require (x >= 2500)`n    ensure fun r -> r + 0 >= $bound`n    x`n"
    [IO.File]::WriteAllText($file, $prefix + $last)
    $output = & $ClefExe compile $file --check-only --analysis --no-cache --diag-format json
    $rc = $LASTEXITCODE
    $result = ($output -join "`n") | ConvertFrom-Json
    $tables = $result.summary.proofTables
    $ok = $tables.theorems -ge 5000 -and $tables.satCount -eq 0 -and $tables.satMask -eq 0
    if ($bound -eq 2500) {
        $ok = $ok -and $rc -eq 0 -and $result.ok -and $tables.cacheHits -ge 1 -and $result.summary.contracts.proved -eq 5002
    } else {
        $errors = @($result.diagnostics | Where-Object severity -eq error)
        $ok = $ok -and $rc -ne 0 -and !$result.ok -and $errors.Count -eq 1 -and
            $errors[0].category -eq 'ContractFalsifiable' -and $result.summary.contracts.falsifiable -eq 1 -and
            $result.summary.contracts.refuted -eq 0 -and $result.summary.contracts.unknown -eq 0 -and
            $result.summary.contracts.vacuous -eq 0 -and $result.summary.contracts.unsettled -eq 1
    }
    if ($ok) {
        Write-Host "  [PASS] RT_ThmCache_Pages_$bound"
        $script:pass++
    } else {
        Write-Host "  [FAIL] RT_ThmCache_Pages_$bound rc=$rc tables=$tables"
        $script:fail++
    }
}

# @spec-test: rule.standing.exactly-one@0009
$inputPath = Join-Path $tmpDir 'RT_DynamicCount.clef'
$dossierPath = Join-Path $tmpDir 'RT_DynamicCount.json'
[IO.File]::WriteAllText($inputPath, @'
module DynamicCount
let bounded (x: int) : int =
    check (x >= 0) then
        x
    else
        0
'@)
& $ClefExe compile $inputPath --check-only --no-cache --emit-dossier $dossierPath
$rc = $LASTEXITCODE
$dossier = Get-Content -LiteralPath $dossierPath -Raw | ConvertFrom-Json
$checks = @($dossier.checks | Where-Object status -eq dynamic)
if ($rc -eq 0 -and $checks.Count -eq 1 -and $checks[0].function -eq 'bounded' -and
    $dossier.summary.contractsDynamic -eq $checks.Count -and
    $dossier.summary.contractsTotal -eq ($dossier.summary.contractsProved + $checks.Count)) {
    Write-Host '  [PASS] RT_DynamicCount'
    $script:pass++
} else {
    Write-Host '  [FAIL] RT_DynamicCount'
    $script:fail++
}

Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "Red-Team Summary: pass=$script:pass fail=$script:fail"
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
