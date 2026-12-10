param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave4_t11_r2g_" + [System.Guid]::NewGuid().ToString("N"))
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
    # 1. 5-step rewrite chain with non-linear pattern `f(x, g(x, y)) = y` (exceeds old EG_SIMP_MAX_ROUNDS = 3!)
    Test-PassZeroSat "t11_nonlinear_pattern_rewrite_5step" @"
module T11NonLinear5

let g (x: int) (y: int) : int = x + y
let f (x: int) (v: int) : int = v - x

prove fg_cancel (x: int) (y: int) =
    ensure (f x (g x y) = y)

let test5 (a: int) (b: int) (c: int) (d: int) (e: int) (z: int) : int =
    prove (f a (g a (f b (g b (f c (g c (f d (g d (f e (g e z))))))))) = z)
    0
"@

    # 2. Associative (non-KBO) rule is capped, NEVER rejected!
    Test-PassZeroSat "t11_associative_non_kbo_rule_preserved" @"
module T11Assoc

let op (a: int) (b: int) : int = a + b

prove op_assoc (a: int) (b: int) (c: int) =
    ensure (op (op a b) c = op a (op b c))

let testAssoc (x: int) (y: int) (z: int) (w: int) : int =
    prove (op (op (op x y) z) w = op x (op y (op z w)))
    0
"@

    # 3. General CallKind.User trigger quantifier: `for i in 0 .. n - 1 -> p i > 0` instantiated on `p k > 0` (NO array index!)
    Test-PassZeroSat "t11_general_call_trigger_quantifier" @"
module T11GenTrigger

let p (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let testTrig (n: int) (k: int) : int =
    require (n > 0 && 0 <= k && k < n && (for i in 0 .. n - 1 -> p i > 0))
    prove (p k > 0)
    0
"@

    # 4. Negative: expansive/cyclic rewrite rule MUST terminate bounded and reject unprovable goal (`CCS8483`)
    Test-FailClosed "t11_neg_matching_loop_bounded_fail_closed" @"
module T11MatchLoop

let h (x: int) : int = x
let step (x: int) : int = x

prove h_expand (x: int) =
    ensure (h x = h (step x))

let testLoop (a: int) (b: int) : int =
    prove (h a = b)
    0
"@ "CCS8483"

    Write-Host ""
    Write-Host "Wave 4 Task 11 R2G Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
