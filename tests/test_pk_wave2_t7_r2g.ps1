param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave2_t7_r2g_" + [System.Guid]::NewGuid().ToString("N"))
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
    # 1. 12-variable octagonal sum + difference chain (exceeds 8-var FM cap!)
    Test-PassZeroSat "t7_octagon_sum_chain_12_vars" @"
module T7OctChain12

let f (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) (x5: int)
      (x6: int) (x7: int) (x8: int) (x9: int) (x10: int) (x11: int) : int =
    require (x0 + x1 <= 10 && x11 <= x10 && x10 <= x9 && x9 <= x8 && x8 <= x7 &&
             x7 <= x6 && x6 <= x5 && x5 <= x4 && x4 <= x3 && x3 <= x2 && x2 <= x1 &&
             x11 >= 3)
    prove (x0 <= 7)
    prove (x0 + x11 <= 10)
    0
"@

    # 2. Tight integer half-rounding (`2x <= 9 => x <= 4` and `2x <= -3 => x <= -2`)
    Test-PassZeroSat "t7_octagon_tight_integer_floor" @"
module T7OctTight

let fPos (x: int) (y: int) : int =
    require (x + y <= 5 && x - y <= 4)
    prove (x <= 4)
    0

let fNeg (x: int) (y: int) : int =
    require (x + y <= -1 && x - y <= -2)
    prove (x <= -2)
    0

let fLo (x: int) (y: int) : int =
    require (x + y >= 5 && x - y >= 4)
    prove (x >= 5)
    0

let fChain12Tight (x: int) (y0: int) (y1: int) (y2: int) (y3: int) (y4: int)
                  (y5: int) (y6: int) (y7: int) (y8: int) (y9: int) : int =
    require (x + y0 <= 5 && y9 <= y8 && y8 <= y7 && y7 <= y6 && y6 <= y5 &&
             y5 <= y4 && y4 <= y3 && y3 <= y2 && y2 <= y1 && y1 <= y0 && x - y9 <= 4)
    prove (x <= 4)
    0
"@

    # 3. All 4 comparison orientations (`<=`, `>=`, `<`, `>`) settle identically (Cardinal Sin #9)
    Test-PassZeroSat "t7_octagon_all_4_orientations" @"
module T7OctOrient

let f1 (x: int) (y: int) : int =
    require (x + y <= 10 && x - y <= 4)
    prove (x <= 7)
    0

let f2 (x: int) (y: int) : int =
    require (10 >= x + y && 4 >= x - y)
    prove (7 >= x)
    0

let f3 (x: int) (y: int) : int =
    require (x + y < 11 && x - y < 5)
    prove (x < 8)
    0

let f4 (x: int) (y: int) : int =
    require (11 > x + y && 5 > x - y)
    prove (8 > x)
    0
"@

    # 4. Negative-sum octagon lower bound chain (`x + y >= 10 && y <= z && z <= 3 => x >= 7`)
    Test-PassZeroSat "t7_octagon_neg_sum_chain" @"
module T7OctNegSum

let f (x: int) (y: int) (z0: int) (z1: int) (z2: int) (z3: int)
      (z4: int) (z5: int) (z6: int) (z7: int) (z8: int) : int =
    require (x + y >= 10 && y <= z0 && z0 <= z1 && z1 <= z2 && z2 <= z3 &&
             z3 <= z4 && z4 <= z5 && z5 <= z6 && z6 <= z7 && z7 <= z8 && z8 <= 3)
    prove (x >= 7)
    prove (x + z8 >= 10)
    0
"@

    # 5. Negative: off-by-one tight positive floor (`x <= 3` is FALSE for x=4, y=1!)
    Test-FailClosed "t7_neg_octagon_tight_off_by_one" @"
module T7NegOffByOne

let f (x: int) (y: int) : int =
    require (x + y <= 5 && x - y <= 4)
    prove (x <= 3)
    0
"@ "CCS8483"

    # 6. Negative: off-by-one tight negative floor (`x <= -3` is FALSE for x=-2, y=0!)
    Test-FailClosed "t7_neg_octagon_neg_floor_off_by_one" @"
module T7NegNegOffByOne

let f (x: int) (y: int) : int =
    require (x + y <= -1 && x - y <= -2)
    prove (x <= -3)
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 2 Task 7 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
