param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pk_wave5_redteam_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Invoke-ClefCheck([string]$name, [string]$code, [switch]$AuditProofs) {
    $srcPath = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($srcPath, $code, [System.Text.UTF8Encoding]::new($false))
    if ($AuditProofs) {
        $out = & $ClefExe compile $srcPath --check-only --analysis --no-cache --audit-proofs 2>&1 | Out-String
    } else {
        $out = & $ClefExe compile $srcPath --check-only --analysis --no-cache 2>&1 | Out-String
    }
    $ec = $LASTEXITCODE
    return @{ ExitCode = $ec; Output = $out }
}

function Assert-Rejected([string]$name, [hashtable]$r, [string]$expectedDiagPattern) {
    if ($r.ExitCode -ne 0 -and ($r.Output -match $expectedDiagPattern)) {
        Write-Host "[PASS] $name (rejected with $expectedDiagPattern)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected exit!=0 and $expectedDiagPattern, got exit=$($r.ExitCode))"
        Write-Host $r.Output
        $script:failed++
    }
}

try {
    # 1. Nonlinear Groebner mutation invalidation (must NOT carry stale product across mutation)
    $r1 = Invoke-ClefCheck "rt5_neg_groebner_mutation_invalidation" @"
module Rt5GroebnerMut
let bad (x: int) (y: int) (z: int) : int =
    require (x * y = 1)
    let mutable m = x
    m <- z
    prove (m * y = 1)
    m
"@
    Assert-Rejected "rt5_neg_groebner_mutation_invalidation" $r1 'CCS848[23]'

    # 2. Nonlinear Groebner degree-4 false ideal non-membership (fail-closed)
    $r2 = Invoke-ClefCheck "rt5_neg_groebner_deg4_nonmember" @"
module Rt5GroebnerDeg4
let bad (x: int) (y: int) (z: int) : int =
    require (x * y = 1 && y * z = 2)
    prove (x * x * y * z = 5)
    0
"@
    Assert-Rejected "rt5_neg_groebner_deg4_nonmember" $r2 'CCS848[23]'

    # 3. Float Schur inhomogeneous false quadratic (negative at (2/3, 2/3))
    $r3 = Invoke-ClefCheck "rt5_neg_float_schur_false_inhomogeneous" @"
module Rt5SchurFalse
let bad (x: float) (y: float) : int =
    require (x >= -10.0 && x <= 10.0 && y >= -10.0 && y <= 10.0)
    prove (x * x + x * y + y * y - 2.0 * x - 2.0 * y + 0.5 >= 0.0)
    0
"@
    Assert-Rejected "rt5_neg_float_schur_false_inhomogeneous" $r3 'CCS848[23]'

    # 4. Float Schur strict > vs >= boundary at zero minimum (1.0, 1.0)
    $r4 = Invoke-ClefCheck "rt5_neg_float_schur_strict_boundary" @"
module Rt5SchurStrict
let bad (x: float) (y: float) : int =
    require (x >= -10.0 && x <= 10.0 && y >= -10.0 && y <= 10.0)
    prove ((x - 1.0) * (x - 1.0) + (y - 1.0) * (y - 1.0) > 0.0)
    0
"@
    Assert-Rejected "rt5_neg_float_schur_strict_boundary" $r4 'CCS848[23]'

    # 5. Affine FloatGappa non-identical constants MUST NOT falsely cancel error to 0.0
    $r5 = Invoke-ClefCheck "rt5_neg_affine_gappa_different_const_no_cancel" @"
module Rt5AffineNoCancel
let bad (x: float) (y: float) : int =
    require (x >= -10.0 && x <= 10.0 && y >= -10.0 && y <= 10.0)
    let lhs = ((x + 0.1) + y) - (x + 0.2)
    prove (lhs = y - 0.1)
    0
"@
    Assert-Rejected "rt5_neg_affine_gappa_different_const_no_cancel" $r5 'CCS848[23]'

    # 6. Unsat-core cache: weaker premises MUST NEVER get a false hit from stronger function
    $r6 = Invoke-ClefCheck "rt5_neg_unsat_core_weaker_premises_never_hit" @"
module Rt5CoreNoFalseHit
let fnStrong (x: int) (y: int) (z: int) : int =
    require (x <= y && y <= z && x >= -1000 && z <= 1000)
    prove (x + 1 <= z + 1)
    0

let fnWeak (a: int) (b: int) (c: int) : int =
    require (a <= b && a >= -1000 && c <= 1000)
    prove (a + 1 <= c + 1)
    0
"@
    Assert-Rejected "rt5_neg_unsat_core_weaker_premises_never_hit" $r6 'CCS848[23]'

    # 7. Unsat-core cache: Refuted in fnA MUST still reject same false goal in fnB
    $r7 = Invoke-ClefCheck "rt5_neg_unsat_core_false_goal_still_refuted" @"
module Rt5CoreRefutedStillRefuted
let fnA (x: int) (y: int) : int =
    require (x <= y && y <= 10 && x >= 8)
    let r = if x + 1 <= 6 then 1 else 2
    r

let fnB (a: int) (b: int) : int =
    require (a <= b && b <= 10 && a >= 8)
    prove (a + 1 <= 6)
    0
"@
    Assert-Rejected "rt5_neg_unsat_core_false_goal_still_refuted" $r7 'CCS8482'

    # 8. Congruence negative under `--audit-proofs`: non-equal 2nd argument rejected cleanly
    $r8 = Invoke-ClefCheck "rt5_neg_congruence_non_equal_args" @"
module Rt5CongrNeg
let f (x: int) (y: int) : int = if x > 0 then x + y else y - x
let bad (a: int) (b: int) (c: int) (d: int) : int =
    require (a = b && c <> d)
    prove (f a c = f b d)
    0
"@ -AuditProofs
    Assert-Rejected "rt5_neg_congruence_non_equal_args" $r8 'CCS848[23]'

    # 9. Commutative congruence explanation under `--audit-proofs` (pins swapped-arg LCA fix)
    $r9 = Invoke-ClefCheck "rt5_audit_commutative_congruence" @"
module Rt5AuditCommCongr
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x
let ok (a: int) (b: int) (c: int) (d: int) : int =
    require (a = b && c = d)
    prove (f (a + c) = f (d + b))
    0
"@ -AuditProofs
    $aud9 = -1; $fail9 = -1
    if ($r9.Output -match 'audited:\s*(\d+),\s*failed:\s*(\d+)') { $aud9 = [int]$Matches[1]; $fail9 = [int]$Matches[2] }
    if ($r9.ExitCode -eq 0 -and ($r9.Output -match 'sat:\s*0\b') -and $aud9 -ge 1 -and $fail9 -eq 0) {
        Write-Host "[PASS] rt5_audit_commutative_congruence (audited=$aud9, failed=$fail9)"
        $passed++
    } else {
        Write-Host "[FAIL] rt5_audit_commutative_congruence (exit=$($r9.ExitCode), audited=$aud9, failed=$fail9)"
        Write-Host $r9.Output
        $failed++
    }

    # 10. Deep chain + branch rollback + Octagon + LIA + CDCL(T) under `--audit-proofs`
    $mixed = @"
module Rt5AuditDeepMixed
let f (x: int) : int = if x > 0 then x * x + 3 else 3 - x
let g (x: int) : int = if x > 0 then x + 5 else 5 - x

let okChain (a0: int) (a1: int) (a2: int) (a3: int) (a4: int) (cond: bool) : int =
    require (a0 = a1 && a1 = a2 && a2 = a3 && a3 = a4)
    let t = if cond then (if f a0 = f a4 then 1 else 0) else 2
    prove (g (f a0) = g (f a4))
    t

let okOct (x: int) (y: int) (z: int) (w: int) : int =
    require (x <= y - 1 && y <= z - 1 && z <= w - 1 && w <= x - 1)
    prove (x = 99999)
    0

let okLia (a: int) (b: int) (c: int) : int =
    require (2 * a + 2 * b = 5)
    prove (a = 777)
    0
"@
    $vacuous = Invoke-ClefCheck "rt5_vacuous_rollback" $mixed -AuditProofs
    if ($vacuous.ExitCode -ne 1 -or ([regex]::Matches($vacuous.Output, 'error\[CLEF1002\]')).Count -ne 2 -or
        $vacuous.Output -notmatch 'audited:\s*([3-9]|\d{2,}),\s*failed:\s*0\b' -or $vacuous.Output -notmatch 'sat:\s*0\b') {
        throw "Expected two vacuity refusals and successful witness checks. $($vacuous.Output)"
    }
    $live = $mixed.Replace(" && w <= x - 1", "").Replace("x = 99999", "x < w").Replace("2 * a + 2 * b = 5", "2 * a + 2 * b <= 5").Replace("a = 777", "a + b <= 2")
    $live += @"

let okTransitive (a: int) (b: int) (c: int) (d: int) : int =
    require (a = b && b = c && c = d)
    prove (f a = f c)
    prove (g b = g d)
    prove (g (f d) = g (f a))
    d
"@
    $r10 = Invoke-ClefCheck "rt5_audit_deep_mixed_rollback" $live -AuditProofs
    $aud10 = -1; $fail10 = -1
    if ($r10.Output -match 'audited:\s*(\d+),\s*failed:\s*(\d+)') { $aud10 = [int]$Matches[1]; $fail10 = [int]$Matches[2] }
    if ($r10.ExitCode -eq 0 -and ($r10.Output -match 'sat:\s*0\b') -and $aud10 -ge 3 -and $fail10 -eq 0) {
        Write-Host "[PASS] rt5_audit_deep_mixed_rollback (audited=$aud10, failed=$fail10)"
        $passed++
    } else {
        Write-Host "[FAIL] rt5_audit_deep_mixed_rollback (exit=$($r10.ExitCode), audited=$aud10, failed=$fail10)"
        Write-Host $r10.Output
        $failed++
    }

    # 11. Compiled native runtime test directly attacking ALL 4 ProofWitnessChecker functions with tampered witnesses!
    $tamperProjDir = Join-Path $tmpDir "tamper_proj"
    New-Item -ItemType Directory -Path $tamperProjDir -Force | Out-Null
    $ccsFidproj = "C:/wk/ClefWorkspace/clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj"
    $fidprojTxt = @"
[package]
name = "TamperTest"
version = "0.1.0"

[compilation]
target = "cpu"

[platform]
word_size = 64

[dependencies]
Clef.Compiler.Service = { path = "$ccsFidproj" }

[build]
output_kind = "executable"
sources = ["Main.clef"]
"@
    $mainClef = @"
module TamperTest.Main

open Fidelity.PHG.PhgTypes
open Fidelity.PHG.PhgCompilerSlots
open Fidelity.PHG.PhgPhysicalStores
open Clef.Compiler.Service.Verification.ProofKernel.KernelCore
open Clef.Compiler.Service.Verification.ProofKernel.EGraphAndSimp
open Clef.Compiler.Service.Verification.ProofKernel.SatDpll
open Clef.Compiler.Service.Verification.ProofKernel.ProofWitnessChecker

[<EntryPoint>]
let main (_argv: string array) : int =
    let mutable fails = 0
    // A. Farkas: valid accepted, tampered negative mult / non-zero col / non-neg RHS rejected
    let rows : int array = Array.zeroCreate 4
    let rhs : int array = Array.zeroCreate 2
    let mults : int array = Array.zeroCreate 2
    rows.[0] <- 1; rows.[1] <- 0; rhs.[0] <- 3   // x <= 3
    rows.[2] <- -1; rows.[3] <- 0; rhs.[1] <- -5 // -x <= -5
    mults.[0] <- 1; mults.[1] <- 1
    if not (pkAuditFarkasOrCutWitness rows 0 2 rhs 0 mults 2 1) then fails <- fails + 1
    mults.[0] <- -1 // tampered negative multiplier!
    if pkAuditFarkasOrCutWitness rows 0 2 rhs 0 mults 2 1 then fails <- fails + 2
    mults.[0] <- 2; mults.[1] <- 1 // tampered non-zero column sum!
    if pkAuditFarkasOrCutWitness rows 0 2 rhs 0 mults 2 1 then fails <- fails + 4
    mults.[0] <- 1; mults.[1] <- 1; rhs.[1] <- -3 // tampered RHS sum = 0 (not < 0)!
    if pkAuditFarkasOrCutWitness rows 0 2 rhs 0 mults 2 1 then fails <- fails + 8

    // B. Octagon negative cycle: closed neg cycle accepted, open neg path & zero non-strict cycle rejected
    let relEnv = relEnvStoreCreate REL_LIA_ALLOC_LEN
    let rEdge = relEnv.Edge
    rEdge.Tag.[0] <- 1; rEdge.Lhs.[0] <- 101; rEdge.Rhs.[0] <- 102; rEdge.Delta.[0] <- -1
    rEdge.Tag.[1] <- 1; rEdge.Lhs.[1] <- 102; rEdge.Rhs.[1] <- 103; rEdge.Delta.[1] <- -1
    rEdge.Tag.[2] <- 1; rEdge.Lhs.[2] <- 103; rEdge.Rhs.[2] <- 101; rEdge.Delta.[2] <- -1
    rEdge.Tag.[3] <- 1; rEdge.Lhs.[3] <- 103; rEdge.Rhs.[3] <- 104; rEdge.Delta.[3] <- -5 // open path!
    rEdge.Tag.[4] <- 1; rEdge.Lhs.[4] <- 103; rEdge.Rhs.[4] <- 101; rEdge.Delta.[4] <- 2  // sum = 0 non-strict!
    let cyc : int array = Array.zeroCreate PK_AUDIT_MAX_EDGES
    cyc.[0] <- 0; cyc.[1] <- 1; cyc.[2] <- 2
    if not (pkAuditNegCycleWitness relEnv 5 cyc 3) then fails <- fails + 16
    cyc.[2] <- 3 // open path 101->102->103->104
    if pkAuditNegCycleWitness relEnv 5 cyc 3 then fails <- fails + 32
    cyc.[2] <- 4 // closed zero-weight non-strict cycle
    if pkAuditNegCycleWitness relEnv 5 cyc 3 then fails <- fails + 64

    // C. Congruence witness: forged congruence f(a) = f(b) when a <> b MUST be rejected!
    egReset relEnv
    let nA = egInternRaw relEnv (int EgNodeKind.Var) 11 0 (-1) (-1) (-1) (-1) (-1)
    let nB = egInternRaw relEnv (int EgNodeKind.Var) 22 0 (-1) (-1) (-1) (-1) (-1)
    let fA = egInternRaw relEnv (int EgNodeKind.App) 77 1 nA (-1) (-1) (-1) (-1)
    let fB = egInternRaw relEnv (int EgNodeKind.App) 77 1 nB (-1) (-1) (-1) (-1)
    let wEdges : int array = Array.zeroCreate (PK_AUDIT_MAX_EDGES * 3)
    wEdges.[0] <- fA; wEdges.[1] <- fB; wEdges.[2] <- 2 // forged congruence without a=b!
    if pkAuditCongruenceWitness relEnv fA fB wEdges 1 then fails <- fails + 128
    // Now legitimately merge a = b and verify (a,b,1) + (fA,fB,2) passes!
    egUnionCoreWithReason relEnv nA nB 1
    wEdges.[0] <- nA; wEdges.[1] <- nB; wEdges.[2] <- 1
    wEdges.[3] <- fA; wEdges.[4] <- fB; wEdges.[5] <- 2
    if not (pkAuditCongruenceWitness relEnv fA fB wEdges 2) then fails <- fails + 256

    // D. Resolution witness: valid refutation accepted; bad pivot & non-empty final rejected!
    let lits : int array = Array.zeroCreate 4
    let offs : int array = Array.zeroCreate 3
    let lens : int array = Array.zeroCreate 3
    let steps : int array = Array.zeroCreate 6
    // C0 = [1], C1 = [-1, 2], C2 = [-2]
    lits.[0] <- 1; offs.[0] <- 0; lens.[0] <- 1
    lits.[1] <- -1; lits.[2] <- 2; offs.[1] <- 1; lens.[1] <- 2
    lits.[3] <- -2; offs.[2] <- 3; lens.[2] <- 1
    // Step 0: resolve(C0, C1, 1) -> [2] (C3); Step 1: resolve(C3, C2, 2) -> [] (C4)
    steps.[0] <- 0; steps.[1] <- 1; steps.[2] <- 1
    steps.[3] <- 3; steps.[4] <- 2; steps.[5] <- 2
    if not (pkAuditResolutionWitness lits offs lens 3 steps 2) then fails <- fails + 512
    // Tampered: stop after 1 step (final clause [2] is NOT empty!)
    if pkAuditResolutionWitness lits offs lens 3 steps 1 then fails <- fails + 1024
    // Tampered: wrong pivot (pivot 2 not in C0!)
    steps.[2] <- 2
    if pkAuditResolutionWitness lits offs lens 3 steps 2 then fails <- fails + 2048

    // E. CDCL RUP checker: forged non-RUP learned clause MUST be rejected!
    let cdcl = pkCdclStoreCreate ()
    let isOrig : int array = Array.zeroCreate 3
    if not (pkCdclInit cdcl 2) then fails <- fails + 8192
    if not (pkCdclAddTernary cdcl 1 2 0) then fails <- fails + 16384 // C0: (x1 \/ x2) (orig)
    if not (pkCdclAddTernary cdcl (-1) 2 0) then fails <- fails + 16384 // C1: (-x1 \/ x2) (orig)
    isOrig.[0] <- 1; isOrig.[1] <- 1
    if not (pkCdclAddTernary cdcl (-2) 0 0) then fails <- fails + 16384 // C2: forged learned (-x2) (NOT RUP!)
    isOrig.[2] <- 0
    if pkAuditCdclRup cdcl isOrig then fails <- fails + 4096
    pkCdclStoreRelease cdcl
    fails
"@
    $fidprojPath = Join-Path $tamperProjDir "TamperTest.fidproj"
    $mainPath = Join-Path $tamperProjDir "Main.clef"
    $exePath = Join-Path $tamperProjDir "tamper_test.exe"
    [System.IO.File]::WriteAllText($fidprojPath, $fidprojTxt, [System.Text.UTF8Encoding]::new($false))
    [System.IO.File]::WriteAllText($mainPath, $mainClef, [System.Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $fidprojPath -o $exePath --no-cache 2>&1 | Out-String
    $cEc = $LASTEXITCODE
    if ($cEc -ne 0) {
        Write-Host "[FAIL] rt5_witness_checker_runtime_tamper_rejection (compile failed exit=$cEc)"
        Write-Host $cOut
        $failed++
    } else {
        & $exePath
        $runEc = $LASTEXITCODE
        if ($runEc -eq 0) {
            Write-Host "[PASS] rt5_witness_checker_runtime_tamper_rejection (all 13 tamper & validity checks passed!)"
            $passed++
        } else {
            Write-Host "[FAIL] rt5_witness_checker_runtime_tamper_rejection (bitmask=$runEc)"
            $failed++
        }
    }

    Write-Host ""
    Write-Host "Wave 5 Red-Team Summary: $passed PASS, $failed FAIL"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
