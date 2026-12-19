$ErrorActionPreference = "Stop"

$clefExe = Join-Path $env:LOCALAPPDATA "Clef\bin\clef.exe"
if (-not (Test-Path $clefExe)) { throw "Missing $clefExe" }

$passed = 0
$failed = 0
function Assert-True([bool]$cond, [string]$msg) {
    if ($cond) {
        Write-Host "  [PASS] $msg"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $msg" -ForegroundColor Red
        $script:failed++
    }
}

function Extract-FnMlir([string]$mlir, [string]$fnName) {
    $m = [regex]::Match($mlir, "(?s)  func\.func\s+(?:private\s+)?@[A-Za-z0-9_]*$fnName\b.*?\r?\n  \}")
    if ($m.Success) { return $m.Value }
    return ""
}

$tmpDir = Join-Path $env:TEMP ("clef_track3_r2g_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

Write-Host "=== Track 3 Red-to-Green Suite (Deterministic SSA iter_args Loop Promotion) ==="

try {
    $srcFile = Join-Path $tmpDir "t3_loops.clef"
    $exeFile = Join-Path $tmpDir "t3_loops.exe"
    [System.IO.File]::WriteAllText($srcFile, @'
module T3Loops

let sumWhile (arr: int array) : int =
    let mutable acc = 0
    let mutable i = 0
    let n = arr.Length
    while i < n do
        acc <- acc + arr.[i]
        i <- i + 1
    acc

let findIfInWhile (arr: int array) (needle: int) : int =
    let mutable found = -1
    let mutable i = 0
    let n = arr.Length
    while i < n && found < 0 do
        if arr.[i] = needle then
            found <- i
        i <- i + 1
    found

let sumForRange (n: int) : int =
    let mutable s = 0
    for i = 1 to n do
        if i % 2 = 0 then
            s <- s + i * 2
        else
            s <- s + i
    s

let sumForIn (arr: int array) : int =
    let mutable s = 0
    for x in arr do
        s <- s + x
    s

let nestedWhile (rows: int) (cols: int) : int =
    let mutable total = 0
    let mutable r = 0
    while r < rows do
        let mutable c = 0
        while c < cols do
            total <- total + (r * 10 + c)
            c <- c + 1
        r <- r + 1
    total

let fallbackCases (n: int) : int =
    let mutable mAcc = 0
    let mutable sAcc = 0
    let mutable i = 0
    while i < n do
        match i % 3 with
        | 0 -> mAcc <- mAcc + 1
        | 1 -> mAcc <- mAcc + 2
        | _ -> mAcc <- mAcc + 3
        let sAcc = i * 5
        let _ = sAcc
        i <- i + 1
    sAcc <- mAcc + 7
    sAcc

[<EntryPoint>]
let main (_argv: string array) : int =
    let arr = [| 3; 7; 11; 19; 23 |]
    let r1 = sumWhile arr
    let r2 = findIfInWhile arr 19
    let r2miss = findIfInWhile arr 99
    let r3 = sumForRange 6
    let r4 = sumForIn arr
    let r5 = nestedWhile 3 4
    let r6 = fallbackCases 5
    if r1 = 63 && r2 = 3 && r2miss = -1 && r3 = 33 && r4 = 63 && r5 = 138 && r6 = 16 then 0 else 1
'@)
    $mlir = (& $clefExe compile $srcFile --no-cache --emit-ir 2>&1) -join "`n"
    $irRc = $LASTEXITCODE
    Assert-True ($irRc -eq 0 -and (Extract-FnMlir $mlir "sumWhile").Length -gt 0) "T3 setup: Program emits MLIR cleanly (rc=$irRc)"
    & $clefExe compile $srcFile --no-cache -o $exeFile 2>&1 | Out-Null
    $buildRc = $LASTEXITCODE
    Assert-True ($buildRc -eq 0 -and (Test-Path $exeFile)) "T3 setup: Native binary built (rc=$buildRc)"
    $runRc = -1
    if (Test-Path $exeFile) { & $exeFile; $runRc = $LASTEXITCODE }
    Assert-True ($runRc -eq 0) "T3 runtime: All 6 loop functions produce exact native results (rc=$runRc)"
    Assert-True ($irRc -eq 0 -and -not $mlir.Contains("unrealized_conversion_cast")) "T3-06: Emitted MLIR contains zero unrealized_conversion_cast"

    # T3-01: sumWhile uses scf.while iter_args and 0 scalar memref<i64> load/store inside loop
    $fn1 = Extract-FnMlir $mlir "sumWhile"
    $w1Match = [regex]::Match($fn1, "(?s)    %v[^\n]+ = scf\.while\s*\([^)]+\)\s*:\s*\([^)]+\)\s*->\s*\([^)]+\)\s*\{.*?\r?\n    \} do \{.*?\r?\n    \}")
    Assert-True $w1Match.Success "T3-01a: sumWhile emits scf.while with SSA iter_args"
    Assert-True ($w1Match.Success -and -not $w1Match.Value.Contains("memref<i64>")) "T3-01b: sumWhile scf.while loop has ZERO scalar memref<i64> loads/stores"

    # T3-02: findIfInWhile threads conditional `found` through scf.if -> (i64) inside scf.while iter_args
    $fn2 = Extract-FnMlir $mlir "findIfInWhile"
    $w2Match = [regex]::Match($fn2, "(?s)    %v[^\n]+ = scf\.while\s*\([^)]+\)\s*:\s*\([^)]+\)\s*->\s*\([^)]+\)\s*\{.*?\r?\n    \} do \{.*?\r?\n    \}")
    Assert-True $w2Match.Success "T3-02a: findIfInWhile emits scf.while with SSA iter_args"
    Assert-True ($w2Match.Success -and -not $w2Match.Value.Contains("memref<i64>")) "T3-02b: findIfInWhile scf.while loop has ZERO scalar memref<i64> loads/stores"
    Assert-True ($w2Match.Success -and ($w2Match.Value -match "scf\.if\s+%v\d+\s*->\s*\(i64\)")) "T3-02c: findIfInWhile threads mutated found via scf.if -> (i64)"

    # T3-03: sumForRange & sumForIn use SSA iter_args
    $fn3 = Extract-FnMlir $mlir "sumForRange"
    Assert-True ($fn3 -match "scf\.while\s*\([^)]+,[^)]+\)\s*:\s*\(i64,\s*i64\)\s*->\s*\(i64,\s*i64\)") "T3-03a: sumForRange promotes s into scf.while (i64, i64) iter_args"
    $fn4 = Extract-FnMlir $mlir "sumForIn"
    Assert-True ($fn4 -match "scf\.for\s+%v\d+\s*=.*iter_args\([^)]+\)\s*->\s*\(i64\)") "T3-03b: sumForIn promotes s into scf.for iter_args -> (i64)"

    # T3-04: nestedWhile promotes both outer (total, r) and inner (total, c) with ZERO scalar memref<i64> in inner loop
    $fn5 = Extract-FnMlir $mlir "nestedWhile"
    $whileCnt5 = ([regex]::Matches($fn5, "scf\.while\s*\(")).Count
    Assert-True ($whileCnt5 -eq 2) "T3-04a: nestedWhile promotes BOTH outer and inner scf.while to iter_args (count=$whileCnt5)"
    $innerStart = $fn5.LastIndexOf(" = scf.while (", [StringComparison]::Ordinal)
    $innerLine = $fn5.LastIndexOf("`n", $innerStart) + 1
    $innerMatch = [regex]::Match($fn5.Substring($innerLine), '(?ms)\A(?<pad> +)%v[^\n]+ = scf\.while\s*\([^)]+\)\s*:\s*\([^)]+\)\s*->\s*\([^)]+\)\s*\{.*?^\k<pad>\} do \{.*?^\k<pad>\}')
    Assert-True ($innerMatch.Success -and -not $innerMatch.Value.Contains("memref<i64>")) "T3-04b: nestedWhile inner scf.while loop has ZERO scalar memref<i64> load/store"

} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`n=== Track 3 R2G Summary: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
