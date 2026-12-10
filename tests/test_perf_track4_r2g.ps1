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

$tmpDir = Join-Path $env:TEMP ("clef_track4_r2g_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
$cacheDir = Join-Path $tmpDir "cache"
New-Item -ItemType Directory -Path $cacheDir -Force | Out-Null

Write-Host "=== Track 4 Red-to-Green Suite (Multi-CGU .obj Cache & lexRange Token Cache) ==="

try {
    # Create a 4-file .fidproj with cross-file calls, strings, LUT match, closures, and memoized globals
    $projPath = Join-Path $tmpDir "MultiCgu.fidproj"
    $modA = Join-Path $tmpDir "ModA.clef"
    $modB = Join-Path $tmpDir "ModB.clef"
    $modC = Join-Path $tmpDir "ModC.clef"
    $mainF = Join-Path $tmpDir "Main.clef"

    [System.IO.File]::WriteAllText($projPath, @"
[package]
name = "MultiCgu"
version = "0.1.0"

[build]
sources = ["ModA.clef", "ModB.clef", "ModC.clef", "Main.clef"]
"@)

    function Write-ModA([int]$delta) {
        [System.IO.File]::WriteAllText($modA, @"
module ModA

let tagScore (k: int) : int =
    match k with
    | 0 -> 10
    | 1 -> 20
    | 2 -> 30
    | 3 -> 40
    | _ -> 5

let labelA () : string = "alpha"

let computeA (x: int) : int =
    tagScore (x % 4) + $delta
"@)
    }

    [System.IO.File]::WriteAllText($modB, @'
module ModB
open ModA

let sumScaled (n: int) (f: int -> int) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < n do
        acc <- acc + f i
        i <- i + 1
    acc

let labelB () : string = String.concat2 (labelA ()) "-beta"

let computeB (n: int) : int =
    sumScaled n (fun i -> computeA i)
'@)

    [System.IO.File]::WriteAllText($modC, @'
module ModC
open ModA
open ModB

let memoVal : int = computeB 4

let labelC () : string = String.concat2 (labelB ()) "-gamma"
'@)

    function Write-Main([int]$extra) {
        [System.IO.File]::WriteAllText($mainF, @"
module Main
open ModA
open ModB
open ModC

[<EntryPoint>]
let main () : int =
    let s = labelC ()
    let v = memoVal + computeA 2 + $extra
    if s = "alpha-beta-gamma" then
        Console.writeln (Format.int v)
        0
    else
        Console.writeln "BAD_STR"
        1
"@)
    }

    Write-ModA 1
    Write-Main 100

    # T4-01: Cold multi-file native build populates per-CGU .obj cache
    Write-Host "`n[T4-01] Cold multi-file native build populates per-CGU .obj cache"
    $exe1 = Join-Path $tmpDir "app1.exe"
    $out1 = (& $clefExe compile $projPath --cache-dir $cacheDir -o $exe1 2>&1 | Out-String)
    $rc1 = $LASTEXITCODE
    Assert-True ($rc1 -eq 0 -and (Test-Path $exe1)) "T4-01a: Cold 4-file .fidproj native build succeeds (rc=$rc1)"
    $run1 = if (Test-Path $exe1) { (& $exe1 2>&1 | Out-String).Trim() } else { "" }
    # memoVal = (11+21+31+41) = 104; computeA 2 = 31; extra = 100 => 235
    Assert-True ($run1 -eq "235") "T4-01b: Multi-file native binary produces exact output (got '$run1', expected '235')"
    $cguObjs1 = @(Get-ChildItem -Path $cacheDir -Filter "cgu_*.obj" -ErrorAction SilentlyContinue)
    Assert-True ($cguObjs1.Count -ge 4) "T4-01c: Cold build cached >=4 per-CGU .obj files in cache dir (found $($cguObjs1.Count))"

    # T4-02: Edit ONLY Main.clef -> ModA/ModB/ModC CGUs hit .obj cache unchanged!
    Write-Host "`n[T4-02] 1-file edit in Main.clef reuses unchanged CGU .obj files"
    $snap1 = @{}
    foreach ($f in $cguObjs1) { $snap1[$f.Name] = $f.LastWriteTimeUtc.Ticks }
    Start-Sleep -Milliseconds 60
    Write-Main 200
    $exe2 = Join-Path $tmpDir "app2.exe"
    $out2 = (& $clefExe compile $projPath --cache-dir $cacheDir -o $exe2 2>&1 | Out-String)
    $rc2 = $LASTEXITCODE
    $run2 = if (Test-Path $exe2) { (& $exe2 2>&1 | Out-String).Trim() } else { "" }
    Assert-True ($rc2 -eq 0 -and $run2 -eq "335") "T4-02a: Edited Main.clef rebuilds & prints updated value 335 (rc=$rc2, got '$run2')"
    $cguObjs2 = @(Get-ChildItem -Path $cacheDir -Filter "cgu_*.obj" -ErrorAction SilentlyContinue)
    $reusedCount = 0
    foreach ($f in $cguObjs2) {
        if ($snap1.ContainsKey($f.Name) -and $snap1[$f.Name] -eq $f.LastWriteTimeUtc.Ticks) {
            $reusedCount++
        }
    }
    $newCount = $cguObjs2.Count - $cguObjs1.Count
    Assert-True ($reusedCount -ge 3 -and $newCount -ge 1 -and $newCount -le 2) "T4-02b: At least 3 unchanged file CGU .obj files reused & only 1-2 new CGUs compiled (reused=$reusedCount, new=$newCount)"

    # T4-03: Determinism — two cold --no-cache multi-CGU builds produce BIT-FOR-BIT IDENTICAL SHA-256!
    Write-Host "`n[T4-03] Multi-CGU deterministic SHA-256 bit-for-bit reproducibility"
    $det1 = Join-Path $tmpDir "det1.exe"
    $det2 = Join-Path $tmpDir "det2.exe"
    & $clefExe compile $projPath --no-cache -o $det1 2>&1 | Out-Null
    $drc1 = $LASTEXITCODE
    & $clefExe compile $projPath --no-cache -o $det2 2>&1 | Out-Null
    $drc2 = $LASTEXITCODE
    $h1 = if (Test-Path $det1) { (Get-FileHash $det1 -Algorithm SHA256).Hash } else { "NONE1" }
    $h2 = if (Test-Path $det2) { (Get-FileHash $det2 -Algorithm SHA256).Hash } else { "NONE2" }
    Assert-True ($drc1 -eq 0 -and $drc2 -eq 0 -and $h1 -eq $h2) "T4-03: Two cold --no-cache builds have bit-for-bit identical SHA-256 ($h1)"

    # T4-04: Soundness — editing earlier file ModA.clef invalidates its CGU and updates linked result!
    Write-Host "`n[T4-04] Soundness: editing ModA.clef updates native binary output"
    Write-ModA 11
    $exe3 = Join-Path $tmpDir "app3.exe"
    & $clefExe compile $projPath --cache-dir $cacheDir -o $exe3 2>&1 | Out-Null
    $rc3 = $LASTEXITCODE
    $run3 = if (Test-Path $exe3) { (& $exe3 2>&1 | Out-String).Trim() } else { "" }
    # memoVal = (21+31+41+51) = 144; computeA 2 = 41; extra = 200 => 385
    Assert-True ($rc3 -eq 0 -and $run3 -eq "385") "T4-04: Editing ModA.clef invalidates ModA CGU & linked exe outputs 385 (rc=$rc3, got '$run3')"

    # T4-05: Per-file relative lexRange token cache in Utf8Lexer.clef & CLI cache dir
    Write-Host "`n[T4-05] lexRange relative token cache in Utf8Lexer.clef and CLI"
    $lexSrc = [System.IO.File]::ReadAllText("C:\wk\ClefWorkspace\clef\src\Clef.Arena\Utf8Lexer.clef")
    Assert-True ($lexSrc.Contains("let lexRange ")) "T4-05a: Utf8Lexer.clef defines lexRange for per-file relative tokenization"
    $tokCacheFiles = @(Get-ChildItem -Path $cacheDir -Filter "tok_*.tok" -ErrorAction SilentlyContinue)
    Assert-True ($tokCacheFiles.Count -ge 4) "T4-05b: Multi-file compile populated >=4 per-file relative token cache entries (found $($tokCacheFiles.Count))"

} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`n=== Track 4 R2G Summary: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
