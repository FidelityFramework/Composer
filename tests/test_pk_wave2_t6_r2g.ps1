param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave2_t6_r2g_" + [System.Guid]::NewGuid().ToString("N"))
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
    # 1. 45-variable difference chain (exceeds old 32-vertex cap!)
    $params = (0..45 | ForEach-Object { "(v$_`: int)" }) -join ' '
    $chainConds = (0..44 | ForEach-Object { "v$_ <= v$($_ + 1)" }) -join " && "
    Test-PassZeroSat "t6_45_var_difference_chain" @"
module T6Chain

let f $params : int =
    require ($chainConds)
    prove (v0 <= v45)
    prove (v45 >= v0)
    0
"@

    # 2. Zero-weight SCC feeds E-graph (`a <= b && b <= c && c <= a => f(a) = f(c)`)
    Test-PassZeroSat "t6_zero_scc_feeds_egraph" @"
module T6ZeroScc

let g (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let f (a: int) (b: int) (c: int) : int =
    require (a <= b && b <= c && c <= a)
    prove (g a = g c)
    0
"@

    # 3. Float strict difference chain (`x < y && y <= z && z <= w => x < w`)
    Test-PassZeroSat "t6_float_strict_chain" @"
module T6FloatStrict

let f (x: float) (y: float) (z: float) (w: float) : int =
    require (x < y && y <= z && z <= w)
    prove (x < w)
    prove (w > x)
    0
"@

    # 4. Negative: large weights near PK_SAFE_SUM/2 MUST NOT wrap int64 to prove false inequality
    Test-FailClosed "t6_neg_potential_overflow_fail_closed" @"
module T6NegOverflow

let f (a: int) (b: int) (c: int) (d: int) : int =
    require (a <= b + 500000000000000 && b <= c + 500000000000000 && c <= d + 500000000000000)
    prove (a <= d)
    0
"@ "CCS8483"

    # 5. Negative: float non-strict chain MUST NOT prove strict `<`
    Test-FailClosed "t6_neg_float_nonstrict_not_strict" @"
module T6NegFloatStrict

let f (x: float) (y: float) (z: float) : int =
    require (x <= y && y <= z)
    prove (x < z)
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 2 Task 6 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
