param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave4_t12_r2g_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Invoke-ClefCheck([string]$name, [string]$code) {
    $srcPath = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($srcPath, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $srcPath --check-only --analysis --no-cache 2>&1 | Out-String
    $ec = $LASTEXITCODE
    return @{ ExitCode = $ec; Output = $out }
}

function Test-PassZeroSat([string]$name, [string]$code) {
    $r = Invoke-ClefCheck $name $code
    $satZero = ($r.Output -match 'sat:\s*0\b')
    if ($r.ExitCode -eq 0 -and $satZero) {
        Write-Host "[PASS] $name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (exit=$($r.ExitCode), satZero=$satZero)"
        Write-Host $r.Output
        $script:failed++
    }
}

function Test-FailClosed([string]$name, [string]$code, [string]$expectedCode = "CCS8483") {
    $r = Invoke-ClefCheck $name $code
    $hasCode = ($r.Output -match $expectedCode)
    if ($r.ExitCode -ne 0 -and $hasCode) {
        Write-Host "[PASS] $name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected non-zero + $expectedCode, got exit=$($r.ExitCode))"
        Write-Host $r.Output
        $script:failed++
    }
}

try {
    # 1. Nelson-Oppen LIA -> EUF -> LIA -> EUF ping-pong
    Test-PassZeroSat "t12_nelson_oppen_lia_euf_lia_pingpong" @"
module T12NoPingPong

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x
let g (x: int) : int = if x > 0 then x + 7 else 7 - x

let testPingPong (x: int) (y: int) (z: int) (u: int) (v: int) : int =
    require (x <= y && y <= x && u = f x && v = f y && u <= z && z <= v)
    prove (g z = g u)
    0
"@

    # 2. Nelson-Oppen tnum + interval -> constant equality -> EUF
    Test-PassZeroSat "t12_nelson_oppen_tnum_euf_lia" @"
module T12NoTnumEuf

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let testTnumEuf (a: int) (b: int) : int =
    require ((a &&& 1) = 1 && a >= 0 && a <= 1 && b = 1)
    prove (f a = f b)
    0
"@

    # 3. Nelson-Oppen EUF equality feeds back into LIA/difference bounds (`a = b && f a <= 10 && f b >= 10 => f a = 10`)
    Test-PassZeroSat "t12_nelson_oppen_euf_to_lia" @"
module T12NoEufToLia

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let testEufToLia (a: int) (b: int) (u: int) (v: int) : int =
    require (a = b && u = f a && v = f b && u <= 10 && v >= 10)
    prove (u = 10)
    0
"@

    # 4. Negative: non-convex integer disjunctions (`0 <= x <= 1 && 0 <= y <= 1`) MUST NOT imply `f x = f y`!
    Test-FailClosed "t12_neg_nelson_oppen_nonconvex_no_false_eq" @"
module T12NegNonConvex

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let testNonConvex (x: int) (y: int) : int =
    require (0 <= x && x <= 1 && 0 <= y && y <= 1)
    prove (f x = f y)
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 4 Task 12 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
