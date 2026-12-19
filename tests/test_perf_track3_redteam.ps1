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

$tmpDir = Join-Path $env:TEMP ("clef_track3_rt_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

Write-Host "=== Track 3 Adversarial Red-Team Suite ==="

try {
    $srcFile = Join-Path $tmpDir "rt3_stress.clef"
    $exeFile = Join-Path $tmpDir "rt3_stress.exe"
    [System.IO.File]::WriteAllText($srcFile, @'
module Rt3Stress

// RT3-01: Mixed i64 + i1 (bool) + f64 + value-producing if/elif/else mutating promoted locals
let mixedTypes (n: int) : int =
    let mutable acc = 0
    let mutable flag = false
    let mutable fSum = 0.0
    let mutable i = 0
    while i < n do
        let delta =
            if i % 3 = 0 then
                flag <- true
                fSum <- fSum + 1.5
                10
            elif i % 3 = 1 then
                flag <- false
                fSum <- fSum + 0.5
                20
            else
                30
        acc <- acc + delta
        i <- i + 1
    let bonus = if flag then 1 else 0
    let fInt = if fSum > 3.5 then 100 else 0
    acc + bonus + fInt

// RT3-02: 18 mutable locals in one loop (> ML_PROMO_MAX = 16 cap -> spill #17/#18 safely)
let cap18 (n: int) : int =
    let mutable v0 = 0
    let mutable v1 = 0
    let mutable v2 = 0
    let mutable v3 = 0
    let mutable v4 = 0
    let mutable v5 = 0
    let mutable v6 = 0
    let mutable v7 = 0
    let mutable v8 = 0
    let mutable v9 = 0
    let mutable v10 = 0
    let mutable v11 = 0
    let mutable v12 = 0
    let mutable v13 = 0
    let mutable v14 = 0
    let mutable v15 = 0
    let mutable v16 = 0
    let mutable v17 = 0
    let mutable i = 0
    while i < n do
        v0 <- v0 + 1; v1 <- v1 + 1; v2 <- v2 + 1; v3 <- v3 + 1
        v4 <- v4 + 1; v5 <- v5 + 1; v6 <- v6 + 1; v7 <- v7 + 1
        v8 <- v8 + 1; v9 <- v9 + 1; v10 <- v10 + 1; v11 <- v11 + 1
        v12 <- v12 + 1; v13 <- v13 + 1; v14 <- v14 + 1; v15 <- v15 + 1
        v16 <- v16 + 2; v17 <- v17 + 3
        i <- i + 1
    v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17

// RT3-03: 3-level nested loops (for RangeUp -> while -> for ContigIn) all mutating shared outer locals
let nest3 (arr: int array) : int =
    let mutable total = 0
    let mutable hits = 0
    for a = 1 to 3 do
        let mutable b = 0
        while b < 2 do
            for x in arr do
                if x > 2 then
                    total <- total + a + b + x
                    hits <- hits + 1
            b <- b + 1
    total * 100 + hits

// RT3-04: Fail-closed edge cases (&& RHS side-effect, direct local fn capture, match mutation)
let failClosedEdges (n: int) : int =
    let mutable sc = 0
    let mutable cap = 0
    let bump () =
        cap <- cap + 10
        cap
    let mutable i = 0
    while i < n do
        let _ = (i % 2 = 0) && (sc <- sc + 1; true)
        let _ = bump ()
        i <- i + 1
    sc + cap

// RT3-05: RangeDown + zero-trip while/for preserving initial values
let downAndZero (init: int) : int =
    let mutable a = init
    for k = 4 downto 1 do
        a <- a + k
    let mutable z = 77
    let mutable i = 10
    while i < 5 do
        z <- z + 999
        i <- i + 1
    for j = 5 to 2 do
        z <- z + 888
    a + z

[<EntryPoint>]
let main (_argv: string array) : int =
    let r1 = mixedTypes 6
    let r2 = cap18 4
    let r3 = nest3 [| 1; 3; 5 |]
    let r4 = failClosedEdges 5
    let r5 = downAndZero 100
    // r1: i=0..5 -> delta=[10,20,30,10,20,30]=120, flag ends false (0), fSum=1.5+0.5+1.5+0.5=4.0 > 3.5 (+100) => 220
    // r2: 4 * (16*1 + 2 + 3) = 4 * 21 = 84
    // r3: 3 values of a (1,2,3), 2 values of b (0,1), 2 elems > 2 (3,5) -> 12 hits; sum = 2*2*(1+2+3) + 3*2*(0+1) + 3*2*(3+5) = 24 + 6 + 48 = 78 -> 7812
    // r4: i=0,2,4 -> sc=3; cap=5*10=50 => 53
    // r5: 100 + (4+3+2+1) + 77 = 187
    if r1 = 220 && r2 = 84 && r3 = 7812 && r4 = 53 && r5 = 187 then 0 else 1
'@)
    $mlir = (& $clefExe compile $srcFile --no-cache --emit-ir 2>&1) -join "`n"
    Assert-True ($LASTEXITCODE -eq 0 -and -not $mlir.Contains("unrealized_conversion_cast")) "RT3-01..05 MLIR: Emits valid MLIR with zero unrealized_conversion_cast"
    Assert-True ($mlir -match "i64,\s*i1,\s*f64") "RT3-01: mixedTypes promotes mixed (i64, i1, f64) tuple into scf.while iter_args"
    & $clefExe compile $srcFile --no-cache -o $exeFile 2>&1 | Out-Null
    Assert-True ($LASTEXITCODE -eq 0 -and (Test-Path $exeFile)) "RT3-01..05 build: Native executable builds cleanly (LLVMCodeGenLevelNone)"
    & $exeFile
    Assert-True ($LASTEXITCODE -eq 0) "RT3-01..05 runtime: All 5 adversarial stress tests return exact native results (rc=$LASTEXITCODE)"

} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`n=== Track 3 Red-Team Summary: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
