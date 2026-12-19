# Locked Red-to-Green Test Suite for Wave 1 (BUG-077 .. BUG-082)
# BUG-077: CallKind.Id = 99 collides with CallKind.SimdMatchEq16 = 99
# BUG-078: EnumMetaPacked.IsFlags bit-29 vs bit-30 mismatch in packEnumMetaRecord
# BUG-079: SYM_REC_CAP (1364) > RecBase..DuBase (1000) & unguarded RecCnt allocators
# BUG-080: ccIncHashAst / ccIncAstSpan silent depth-48 truncation allows stale proof-cache hits
# BUG-081: pkAuditCongruenceWitness circularly trusts egFind on non-congruence base edges
# BUG-082: Alex emits llvm.intr.* / !llvm.ptr and ALEX004 gate omits llvm\.
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_bug077_082_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

function Assert-Test {
    param([string]$Name, [scriptblock]$Body)
    try {
        $err = & $Body
        if ($null -eq $err -or $err -eq "") {
            Write-Host "  [PASS] $Name" -ForegroundColor Green
            $script:pass++
        } else {
            Write-Host "  [FAIL] $Name :: $err" -ForegroundColor Red
            $script:fail++
        }
    } catch {
        Write-Host "  [FAIL] $Name :: EXCEPTION $($_.Exception.Message)" -ForegroundColor Red
        $script:fail++
    }
}

function Compile-And-Run-Parity {
    param([string]$Tag, [string]$Src, [string]$Expected)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $chkOut = (& $ClefExe compile $f --check-only --analysis --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "check-only failed: $chkOut" }
    if ($chkOut -match "[1-9]\d*\s+violated" -or $chkOut -notmatch "sat:\s*0") { return "analysis violated: $chkOut" }

    $exe = Join-Path $tmpDir "$Tag.exe"
    $cpuBuild = (& $ClefExe compile $f -o $exe --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "CPU compile failed: $cpuBuild" }
    $cpuOut = ((& $exe 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "CPU run exit=$LASTEXITCODE out=$cpuOut" }
    if ($cpuOut -ne $Expected) { return "CPU mismatch: expected '$Expected', got '$cpuOut'" }

    $mjs = Join-Path $tmpDir "$Tag.mjs"
    $jsBuild = (& $ClefExe compile $f --target jsir -o $mjs --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "JSIR compile failed: $jsBuild" }
    $jsOut = ((& node $mjs 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "JSIR run exit=$LASTEXITCODE out=$jsOut" }
    if ($jsOut -ne $Expected) { return "JSIR mismatch: expected '$Expected', got '$jsOut'" }
    return ""
}

function Run-Project-Harness {
    param([string]$Tag, [string]$MainSrc, [string[]]$Deps, [string]$Expected)
    $projDir = Join-Path $tmpDir $Tag
    New-Item -ItemType Directory -Path $projDir -Force | Out-Null
    $mainFile = Join-Path $projDir "Main.clef"
    [System.IO.File]::WriteAllText($mainFile, $MainSrc, [System.Text.UTF8Encoding]::new($false))
    $depLines = ($Deps -join "`n")
    $fidproj = Join-Path $projDir "$Tag.fidproj"
    $toml = @"
[package]
name = "$Tag"
version = "0.1.0"
kind = "exe"

[dependencies]
$depLines

[build]
sources = ["Main.clef"]
"@
    [System.IO.File]::WriteAllText($fidproj, $toml, [System.Text.UTF8Encoding]::new($false))
    $exe = Join-Path $projDir "$Tag.exe"
    $buildOut = (& $ClefExe compile $fidproj -o $exe --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "project build failed: $buildOut" }
    $runOut = ((& $exe 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "project run exit=$LASTEXITCODE out=$runOut" }
    if ($runOut -ne $Expected) { return "expected '$Expected', got '$runOut'" }
    return ""
}

Write-Host "=== Wave 1 R2G Suite (BUG-077 .. BUG-082) ===" -ForegroundColor Cyan

# 1. BUG-077: Simd.matchEq16 AND polymorphic id must both work with CPU == JSIR parity
Assert-Test "BUG077_SimdMatchEq16_And_Id_NoCollision" {
    $src = @'
module TestBug077

let runTest () : int =
    let arr : int array = Array.zeroCreate 20
    arr.[0] <- 7
    arr.[3] <- 7
    arr.[15] <- 7
    arr.[16] <- 7
    let m16 = Simd.matchEq16 arr 0 7
    let v = id 42
    m16 * 100 + v

[<EntryPoint>]
let main (argv: string array) : int =
    Console.writeln (Format.int (runTest ()))
    0
'@
    # bits 0, 3, 15 => 1 + 8 + 32768 = 32777; 32777 * 100 + 42 = 3277742
    Compile-And-Run-Parity "bug077_simd16_id" $src "3277742"
}

# 2. BUG-078: packEnumMetaRecord / unpackEnumMeta round-trip preserves IsFlags = true
Assert-Test "BUG078_EnumMetaPacked_IsFlags_RoundTrip" {
    $src = @'
module TestBug078
open Fidelity.PHG.PhgTypes

[<EntryPoint>]
let main (argv: string array) : int =
    let m : EnumMetaPacked = {
        IsFlags     = true
        OwnerMod    = 123
        IsChar      = false
        ExactBits   = 16
        IsUnsigned  = true
        CarrierBits = 32
    }
    let packed = packEnumMetaRecord m
    let u = unpackEnumMeta packed
    let ok =
        u.IsFlags
        && u.OwnerMod = 123
        && (not u.IsChar)
        && u.ExactBits = 16
        && u.IsUnsigned
        && u.CarrierBits = 32
        && enumMetaIsFlags packed
    Console.writeln (if ok then "OK" else "FAIL")
    0
'@
    Run-Project-Harness "bug078_enum_meta" $src @('Fidelity.PHG = { path = "C:/wk/ClefWorkspace/Fidelity.PHG/src/Fidelity.PHG/Fidelity.PHG.fidproj" }') "OK"
}

# 3. BUG-079: Record table overflow (> 1000 records) fails closed with CCS8514 instead of aliasing DuBase
Assert-Test "BUG079_RecordCap_FailClosed_NoDuAlias" {
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("module TestBug079")
    for ($i = 0; $i -lt 1005; $i++) {
        [void]$sb.AppendLine("type R$i = { X: int }")
    }
    [void]$sb.AppendLine("type MyDu = | A of int | B")
    [void]$sb.AppendLine("let f (r: R1002) : int = r.X")
    [void]$sb.AppendLine("[<EntryPoint>]")
    [void]$sb.AppendLine("let main (argv: string array) : int = 0")
    $f = Join-Path $tmpDir "bug079_reccap.clef"
    [System.IO.File]::WriteAllText($f, $sb.ToString(), [System.Text.UTF8Encoding]::new($false))
    $out = (& $ClefExe compile $f --check-only --no-cache --diag-format json 2>&1) -join "`n"
    if ($LASTEXITCODE -eq 0) { return "expected non-zero fail-closed diagnostic on >1000 records, got exit 0" }
    if ($out -notmatch 'CCS8514') { return "expected CCS8514 CsResourceBudget diagnostic, got: $out" }
    return ""
}

# 4. BUG-080: Editing a contract/expression past AST depth 48 MUST invalidate incremental proof cache
Assert-Test "BUG080_DeepAst_PastDepth48_InvalidatesCache" {
    $cacheDir = Join-Path $tmpDir "bug080_cache"
    New-Item -ItemType Directory -Path $cacheDir -Force | Out-Null
    $f = Join-Path $cacheDir "Deep.clef"
    $fidproj = Join-Path $cacheDir "Deep.fidproj"
    $toml = @"
[package]
name = "Deep"
version = "0.1.0"
kind = "exe"

[build]
sources = ["Deep.clef"]
"@
    [System.IO.File]::WriteAllText($fidproj, $toml, [System.Text.UTF8Encoding]::new($false))

    # Build a 55-level nested if/else chain so the leaf sits at AST depth > 48
    $openChain = New-Object System.Text.StringBuilder
    for ($i = 0; $i -lt 55; $i++) {
        [void]$openChain.Append("if x = $i then 1 else (")
    }
    $closeChain = (")" * 55)

    $validSrc = @"
module Deep
let deepFn (x: int) : int =
    ensure fun r -> r >= 0
    $($openChain.ToString())0$closeChain

[<EntryPoint>]
let main (argv: string array) : int =
    deepFn 99
"@
    $brokenSrc = @"
module Deep
let deepFn (x: int) : int =
    ensure fun r -> r >= 0
    $($openChain.ToString())(-1)$closeChain

[<EntryPoint>]
let main (argv: string array) : int =
    deepFn 99
"@
    [System.IO.File]::WriteAllText($f, $validSrc, [System.Text.UTF8Encoding]::new($false))
    $r1 = (& $ClefExe compile $fidproj --check-only --analysis 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "initial valid deep AST check failed: $r1" }

    # Mutate ONLY the leaf at depth 55 from 0 to -1 (violating ensure r >= 0)
    [System.IO.File]::WriteAllText($f, $brokenSrc, [System.Text.UTF8Encoding]::new($false))
    $r2 = (& $ClefExe compile $fidproj --check-only --analysis 2>&1) -join "`n"
    if ($LASTEXITCODE -eq 0) { return "STALE CACHE HIT! Broken leaf at depth 55 passed incremental check: $r2" }
    return ""
}

# 5. BUG-081: pkAuditCongruenceWitness MUST reject forged base edges (both congruence-masquerading and transitive shortcuts)
Assert-Test "BUG081_WitnessAuditor_RejectsForgedBaseEdges" {
    $src = @'
module TestBug081
open Fidelity.PHG.PhgTypes
open Clef.Arena.SyntaxKinds
open Clef.Compiler.Service.Verification.ProofKernel.LiaAndTnum
open Clef.Compiler.Service.Verification.ProofKernel.EGraphAndSimp
open Clef.Compiler.Service.Verification.ProofKernel.ProofWitnessChecker
open Clef.Compiler.Service.Verification.ProofKernel.KernelCore

[<EntryPoint>]
let main (argv: string array) : int =
    let relEnv = relEnvStoreCreate REL_LIA_ALLOC_LEN
    egReset relEnv
    let nA = egInternRaw relEnv (int EgNodeKind.Var) 11 0 (-1) (-1) (-1) (-1) (-1)
    let nB = egInternRaw relEnv (int EgNodeKind.Var) 22 0 (-1) (-1) (-1) (-1) (-1)
    let nC = egInternRaw relEnv (int EgNodeKind.Var) 33 0 (-1) (-1) (-1) (-1) (-1)
    let fA = egInternRaw relEnv (int EgNodeKind.App) 77 1 nA (-1) (-1) (-1) (-1)
    let fB = egInternRaw relEnv (int EgNodeKind.App) 77 1 nB (-1) (-1) (-1) (-1)
    egUnionCoreWithReason relEnv nA nB 1
    egUnionCoreWithReason relEnv nB nC 1
    egUnionCoreWithReason relEnv fA fB 2
    let wEdges : int array = Array.zeroCreate (PK_AUDIT_MAX_EDGES * 3)
    let mutable fails = 0
    // 1. Honest congruence witness: (nA, nB, 1) + (fA, fB, 2) MUST pass
    wEdges.[0] <- nA; wEdges.[1] <- nB; wEdges.[2] <- 1
    wEdges.[3] <- fA; wEdges.[4] <- fB; wEdges.[5] <- 2
    if not (pkAuditCongruenceWitness relEnv fA fB wEdges 2) then fails <- fails + 1
    // 2. Forged base edge masquerading congruence (fA, fB, 1) MUST be rejected!
    wEdges.[0] <- fA; wEdges.[1] <- fB; wEdges.[2] <- 1
    if pkAuditCongruenceWitness relEnv fA fB wEdges 1 then fails <- fails + 2
    // 3. Forged transitive shortcut base edge (nA, nC, 1) MUST be rejected!
    wEdges.[0] <- nA; wEdges.[1] <- nC; wEdges.[2] <- 1
    if pkAuditCongruenceWitness relEnv nA nC wEdges 1 then fails <- fails + 4
    // 4. Honest 2-step chain (nA, nB, 1) + (nB, nC, 1) MUST pass!
    wEdges.[0] <- nA; wEdges.[1] <- nB; wEdges.[2] <- 1
    wEdges.[3] <- nB; wEdges.[4] <- nC; wEdges.[5] <- 1
    if not (pkAuditCongruenceWitness relEnv nA nC wEdges 2) then fails <- fails + 8
    // @spec-test: rule.saturation.unbounded@0239, rule.saturation.delta@0239
    // Intern both chains before joining their leaves so all 301 edges are necessary.
    egReset relEnv
    let depth = 300
    let left : int array = Array.zeroCreate (depth + 1)
    let right : int array = Array.zeroCreate (depth + 1)
    left.[0] <- egInternRaw relEnv (int EgNodeKind.Var) 11 0 (-1) (-1) (-1) (-1) (-1)
    right.[0] <- egInternRaw relEnv (int EgNodeKind.Var) 22 0 (-1) (-1) (-1) (-1) (-1)
    let mutable i = 1
    while i <= depth do
        left.[i] <- egInternRaw relEnv (int EgNodeKind.App) (77 + i) 1 left.[i-1] (-1) (-1) (-1) (-1)
        right.[i] <- egInternRaw relEnv (int EgNodeKind.App) (77 + i) 1 right.[i-1] (-1) (-1) (-1) (-1)
        i <- i + 1
    i <- 0
    while i <= depth do
        egUnionCoreWithReason relEnv left.[i] right.[i] (if i = 0 then 1 else 2)
        i <- i + 1
    let proof : int array = Array.zeroCreate ((depth + 1) * 3)
    let length : int array = Array.zeroCreate 1
    let a = left.[depth]
    let b = right.[depth]
    if not (egExplainLca relEnv a b proof length) || length.[0] <> depth + 1 then fails <- fails + 16
    if not (pkAuditCongruenceWitness relEnv a b proof length.[0]) then fails <- fails + 32
    if pkAuditCongruenceWitness relEnv a b proof depth then fails <- fails + 64
    if pkAuditCongruenceWitness relEnv a a proof (depth + 2) then fails <- fails + 128
    proof.[depth * 3 + 2] <- 2
    if pkAuditCongruenceWitness relEnv a b proof length.[0] then fails <- fails + 256
    // A satisfiable row (-2^63)*x <= -1 must not become 0 <= -2
    // when a malicious witness doubles its coefficient.
    let rows : int array = Array.zeroCreate 16
    let rhs = [| -1; 0 |]
    let op : int array = Array.zeroCreate PK_AUDIT_CP_CAP
    let left : int array = Array.zeroCreate PK_AUDIT_CP_CAP
    let right : int array = Array.zeroCreate PK_AUDIT_CP_CAP
    let m : int array = Array.zeroCreate PK_AUDIT_CP_CAP
    rows.[0] <- -9223372036854775807 - 1
    op.[0] <- 1
    op.[1] <- 2
    m.[1] <- 1
    if pkAuditVerifyCuttingPlaneChain rows 0 rhs 0 1 1 op left right m m 2 then fails <- fails + 512
    // A genuine contradiction with the same multipliers still verifies.
    rows.[0] <- -1
    rows.[8] <- 1
    op.[1] <- 1
    left.[1] <- 1
    op.[2] <- 2
    right.[2] <- 1
    m.[2] <- 1
    if not (pkAuditVerifyCuttingPlaneChain rows 0 rhs 0 2 1 op left right m m 3) then fails <- fails + 1024
    // Previous byte-sized generation keys merged writes 1 and 257.
    if pkSkolemKey 1 = pkSkolemKey 257 then fails <- fails + 2048
    if not (egBumpVarGen relEnv 77) then fails <- fails + 4096
    let oldValue = egInternVar relEnv 77 (-1)
    let mutable writes = 0
    while writes < 256 do
        if not (egBumpVarGen relEnv 77) then fails <- fails + 8192
        writes <- writes + 1
    let newValue = egInternVar relEnv 77 (-1)
    if oldValue < 0 || newValue < 0 || oldValue = newValue || egLookupVar relEnv 77 <> newValue then fails <- fails + 16384
    let mutable sumLeft = egInternVar relEnv 900 (-1)
    let mutable sumRight = egInternVar relEnv 964 (-1)
    let mutable term = 1
    while term <= 64 do
        let fwd = egInternVar relEnv (900 + term) (-1)
        let rev = egInternVar relEnv (964 - term) (-1)
        sumLeft <- egInternRaw relEnv (int EgNodeKind.BinOp) (int TokenKind.Plus) 2 sumLeft fwd (-1) (-1) (-1)
        sumRight <- egInternRaw relEnv (int EgNodeKind.BinOp) (int TokenKind.Plus) 2 sumRight rev (-1) (-1) (-1)
        term <- term + 1
    if not (egCheckLinearEq relEnv sumLeft sumRight) then fails <- fails + 32768
    if egCheckLinearEq relEnv sumLeft newValue then fails <- fails + 65536
    Console.writeln (Format.int fails)
    0
'@
    Run-Project-Harness "bug081_witness_audit" $src @(
        'Fidelity.PHG = { path = "C:/wk/ClefWorkspace/Fidelity.PHG/src/Fidelity.PHG/Fidelity.PHG.fidproj" }'
        'Clef.Arena = { path = "C:/wk/ClefWorkspace/clef/src/Clef.Arena/Clef.Arena.fidproj" }'
        'Fidelity.Data = { path = "C:/wk/ClefWorkspace/Fidelity.Data/clef/Fidelity.Data.fidproj" }'
        'Clef.Compiler.Service = { path = "C:/wk/ClefWorkspace/clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj" }'
    ) "0"
}

# 6. BUG-082: Zero llvm.* / !llvm.ptr in Alex portable MLIR (math, bitcount, loop stack alloca) + native execution parity
Assert-Test "BUG082_ZeroLlvmOpsInAlex_PortableMlirAndNativeRun" {
    $src = @'
module TestBug082

let mathAndBits (x: float) (n: int) : int =
    let a = int (floor (sin x + cos x + sqrt 9.0))
    let b = Bits.ctz n + Bits.popcount n
    let mutable acc = a + b
    let mutable i = 0
    while i < 100 do
        invariant (0 <= i && i <= 100)
        decreases (100 - i)
        let scratch : int array = Array.zeroCreate 32
        scratch.[0] <- i
        acc <- acc + scratch.[0]
        i <- i + 1
    acc

[<EntryPoint>]
let main (argv: string array) : int =
    Console.writeln (Format.int (mathAndBits 0.0 24))
    0
'@
    $f = Join-Path $tmpDir "bug082_portable.clef"
    [System.IO.File]::WriteAllText($f, $src, [System.Text.UTF8Encoding]::new($false))
    $mlir = (& $ClefExe compile $f --emit-ir --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "emit-ir failed: $mlir" }
    if ($mlir -match 'llvm\.|!llvm\.ptr|unrealized_conversion_cast') {
        $m = $Matches[0]
        return "emitted middle-end MLIR leaked forbidden '$m'"
    }
    if ($mlir -notmatch 'math\.sin' -or $mlir -notmatch 'math\.cttz' -or $mlir -notmatch 'math\.ctpop' -or $mlir -notmatch 'memref\.alloca_scope') {
        return "emitted MLIR missing expected portable math.*/memref.alloca_scope ops"
    }
    # a = floor(0 + 1 + 3) = 4; Bits.ctz 24 = 3; Bits.popcount 24 = 2; sum(0..99) = 4950 => 4 + 3 + 2 + 4950 = 4959
    Compile-And-Run-Parity "bug082_portable_run" $src "4959"
}

# 7. BUG-082b: Alex source files contain zero llvm. / !llvm.ptr emissions
Assert-Test "BUG082b_AlexSource_ZeroLlvmDialectLeakage" {
    $alexFiles = Get-ChildItem "C:\wk\ClefWorkspace\Alex\src" -Recurse -File -Filter "*.clef"
    foreach ($af in $alexFiles) {
        $txt = [System.IO.File]::ReadAllText($af.FullName)
        if ($txt -match 'llvm\.|!llvm\.ptr|unrealized_conversion_cast') {
            return "$($af.Name) still contains forbidden '$($Matches[0])'"
        }
    }
    return ""
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "Wave 1 R2G Summary: $script:pass PASS, $script:fail FAIL" -ForegroundColor Cyan
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
