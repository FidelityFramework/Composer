# End-to-End Google JSIR/JSHIR Target & Farscape Saturation Test Suite
# Spec: spec/javascript-boundary.md (§3-§9), spec/backend-lowering-architecture.md (§2.0, §7.2)
# Exercises:
#   1. clef.exe --target jsir -> genuine Google jsir/jshir MLIR + §8 interior confinement
#   2. Mechanical unparsing via native jsir_gen --passes=jsir2ast,ast2source (ZERO opaque optimizers)
#   3. Live ES2022 module execution in Node.js (pure interior, nested option<option<'T>>,
#      total schema narrowing, sync & async host exception/Promise rejection interception)
#   4. Transitive gradeZero boundary-grade negative trap (CCS8090)
#   5. Real jsir_gen --passes=source2ast,ast2jsir -> Farscape.Jsir Tier 0 / Tier 2 / Tier 3 saturation

param([string]$ClefExe = (Join-Path $PSScriptRoot '../.artifacts/clef.exe'))

$ErrorActionPreference = 'Stop'

$ComposerRoot = Split-Path -Parent $PSScriptRoot
$WorkspaceRoot = Split-Path -Parent $ComposerRoot
$FarscapeJsirFidproj = Join-Path $WorkspaceRoot 'Farscape\src\Farscape.Jsir.fidproj'
if (-not (Test-Path $FarscapeJsirFidproj)) {
    $FarscapeJsirFidproj = Join-Path $WorkspaceRoot 'Farscape\clef\Farscape.Jsir.fidproj'
}

if (-not (Test-Path $ClefExe)) {
    throw "Missing compiler binary: $ClefExe"
}

$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCmd) {
    throw "Node.js is required for test_jsir_e2e.ps1"
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_jsir_e2e_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$passed = 0
$failed = 0

function Pass([string]$name) {
    $script:passed++
    Write-Host "  [GREEN] $name"
}

function Fail([string]$name, [string]$reason) {
    $script:failed++
    Write-Host "  [RED]   $name -- $reason"
}

try {
    # -------------------------------------------------------------------------
    # Test 1: Pure Interior Google JSIR/JSHIR Dialect, §8 Confinement & Node Exec
    # -------------------------------------------------------------------------
    $src1 = @'
module JsirE2EInterior

type Point = { x: int; y: int }

type Shape =
    | Dot
    | Box of int

let gradeZero addScaled (a: int) (b: int) : int =
    let p = { x = a; y = b }
    let p2 = { p with x = p.x + 10 }
    let mutable acc = 0
    for i = 1 to 4 do
        acc <- acc + i
    let s = Box (p2.x + p2.y)
    let bonus =
        match s with
        | Dot -> 0
        | Box v -> v
    bonus + acc

let gradeZero unwrapOrZero (o: option<int>) : int =
    match o with
    | None -> 0
    | Some v -> v

let makeSome (x: int) : option<int> = Some x
let makeNone () : option<int> = None

let main (args: string array) : int =
    addScaled 5 7 + unwrapOrZero (makeSome 100) + unwrapOrZero (makeNone ())
'@
    $clef1 = Join-Path $tmpDir 'interior.clef'
    $mlir1 = Join-Path $tmpDir 'interior.jsir.mlir'
    $mjs1 = Join-Path $tmpDir 'interior.mjs'
    [System.IO.File]::WriteAllText($clef1, $src1, [System.Text.UTF8Encoding]::new($false))

    & $ClefExe compile $clef1 --target jsir --emit-ir -o $mlir1 2>&1 | Out-Null
    $rcIr = $LASTEXITCODE
    & $ClefExe compile $clef1 --target jsir -o $mjs1 2>&1 | Out-Null
    $rcJs = $LASTEXITCODE

    if ($rcIr -ne 0 -or -not (Test-Path $mlir1)) {
        Fail "JSIR_01_PureInteriorDialectAndConfinement" "emit-ir failed (rc=$rcIr)"
    } elseif ($rcJs -ne 0 -or -not (Test-Path $mjs1)) {
        Fail "JSIR_01_PureInteriorDialectAndConfinement" "jsir_gen unparse failed (rc=$rcJs)"
    } else {
        $mlirText = [System.IO.File]::ReadAllText($mlir1)
        $hasOps = ($mlirText.Contains('"jsir.file"') -and
                   $mlirText.Contains('"jsir.program"') -and
                   $mlirText.Contains('"jsir.function_declaration"') -and
                   $mlirText.Contains('"jshir.block_statement"') -and
                   $mlirText.Contains('"jshir.try_statement"') -and
                   $mlirText.Contains('"jshir.while_statement"') -and
                   $mlirText.Contains('"jsir.object_expression"'))

        # §8 Confinement: inspect everything after __clef_run_entry (the interior Clef functions)
        $splitIdx = $mlirText.IndexOf('name = "__clef_run_entry"')
        $interiorStart = if ($splitIdx -ge 0) { $mlirText.IndexOf('name = "addScaled"', $splitIdx) } else { -1 }
        $interiorText = if ($interiorStart -ge 0) { $mlirText.Substring($interiorStart) } else { "" }
        $confinementOk = ($interiorStart -ge 0) -and
                         (-not $interiorText.Contains('"jsir.null_literal"')) -and
                         (-not $interiorText.Contains('name = "undefined"'))

        $mjsUrl = "file:///" + ($mjs1 -replace '\\', '/')
        $nodeOut = (& node --input-type=module -e "import * as m from '$mjsUrl'; const r = m.addScaled(5, 7) + m.unwrapOrZero(m.makeSome(100)) + m.unwrapOrZero(m.makeNone()); console.log(JSON.stringify({ r, add: m.addScaled(5, 7) }));" 2>&1) | Out-String
        if ($LASTEXITCODE -eq 0 -and $hasOps -and $confinementOk -and $nodeOut.Contains('"r":132') -and $nodeOut.Contains('"add":32')) {
            Pass "JSIR_01_PureInteriorDialectAndConfinement"
        } else {
            Fail "JSIR_01_PureInteriorDialectAndConfinement" "hasOps=$hasOps confinementOk=$confinementOk nodeRc=$LASTEXITCODE out=$($nodeOut.Trim())"
        }
    }

    # -------------------------------------------------------------------------
    # Test 2: Nested option<option<'T>> Inbound/Outbound Bijection in Node
    # -------------------------------------------------------------------------
    if (Test-Path $mjs1) {
        $mjsUrl = "file:///" + ($mjs1 -replace '\\', '/')
        $nodeScript2 = @"
import * as m from '$mjsUrl';
const u = m.__clef_in_opt_null(undefined);
const n = m.__clef_in_opt_null(null);
const v = m.__clef_in_opt_null(42);
const ok1 = u.tag === 0;
const ok2 = n.tag === 1 && n.value.tag === 0;
const ok3 = v.tag === 1 && v.value.tag === 1 && v.value.value === 42;
const ok4 = m.__clef_out_opt_null(u) === undefined;
const ok5 = m.__clef_out_opt_null(n) === null;
const ok6 = m.__clef_out_opt_null(v) === 42;
const ok7 = m.__clef_out_opt_null(m.__clef_in_opt_null(0)) === 0;
const ok8 = m.__clef_out_opt_null(m.__clef_in_opt_null(false)) === false;
const ok9 = m.__clef_out_opt_null(m.__clef_in_opt_null("")) === "";
const optU = m.__clef_in_opt(undefined);
const optV = m.__clef_in_opt(7);
const ok10 = optU.tag === 0 && optV.tag === 1 && optV.value === 7;
if (ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 && ok9 && ok10) {
  console.log("BIJECTION_OK");
} else {
  console.error("FAIL", { ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8, ok9, ok10 });
  process.exit(1);
}
"@
        $out2 = (& node --input-type=module -e $nodeScript2 2>&1) | Out-String
        if ($LASTEXITCODE -eq 0 -and $out2.Contains("BIJECTION_OK")) {
            Pass "JSIR_02_NestedOptionNullRoundtrip"
        } else {
            Fail "JSIR_02_NestedOptionNullRoundtrip" "rc=$LASTEXITCODE out=$($out2.Trim())"
        }
    } else {
        Fail "JSIR_02_NestedOptionNullRoundtrip" "missing $mjs1"
    }

    # -------------------------------------------------------------------------
    # Test 3: Total Schema Narrowing (__clef_narrow_int/string/bool) in Node
    # -------------------------------------------------------------------------
    if (Test-Path $mjs1) {
        $mjsUrl = "file:///" + ($mjs1 -replace '\\', '/')
        $nodeScript3 = @"
import * as m from '$mjsUrl';
const iOk = m.__clef_narrow_int(42);
const iBad1 = m.__clef_narrow_int(3.5);
const iBad2 = m.__clef_narrow_int("42");
const iBad3 = m.__clef_narrow_int(null);
const sOk = m.__clef_narrow_string("clef");
const sBad = m.__clef_narrow_string(undefined);
const bOk = m.__clef_narrow_bool(true);
const bBad = m.__clef_narrow_bool(1);
const ok =
  iOk.tag === 0 && iOk.value === 42 &&
  iBad1.tag === 1 && typeof iBad1.error === "string" && iBad1.error.length > 0 &&
  iBad2.tag === 1 && iBad3.tag === 1 &&
  sOk.tag === 0 && sOk.value === "clef" && sBad.tag === 1 &&
  bOk.tag === 0 && bOk.value === true && bBad.tag === 1;
if (ok) console.log("NARROW_OK"); else process.exit(1);
"@
        $out3 = (& node --input-type=module -e $nodeScript3 2>&1) | Out-String
        if ($LASTEXITCODE -eq 0 -and $out3.Contains("NARROW_OK")) {
            Pass "JSIR_03_TotalSchemaNarrowing"
        } else {
            Fail "JSIR_03_TotalSchemaNarrowing" "rc=$LASTEXITCODE out=$($out3.Trim())"
        }
    } else {
        Fail "JSIR_03_TotalSchemaNarrowing" "missing $mjs1"
    }

    # -------------------------------------------------------------------------
    # Test 4: Sync & Async Host Exception / Promise Rejection Interception
    # -------------------------------------------------------------------------
    $src4 = @'
module JsirE2EHost

[<JsExtern("riskySync")>]
val riskySync (x: int) : int

let invokeHost (x: int) : int =
    riskySync x

let main (args: string array) : int =
    let _ = invokeHost 1
    0
'@
    $clef4 = Join-Path $tmpDir 'host_call.clef'
    $mjs4 = Join-Path $tmpDir 'host_call.mjs'
    [System.IO.File]::WriteAllText($clef4, $src4, [System.Text.UTF8Encoding]::new($false))

    & $ClefExe compile $clef4 --target jsir -o $mjs4 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $mjs4)) {
        Fail "JSIR_04_SyncAndAsyncHostExceptionInterception" "compile failed (rc=$LASTEXITCODE)"
    } else {
        $mjsUrl4 = "file:///" + ($mjs4 -replace '\\', '/')
        $nodeScript4 = @"
globalThis.__clefHost = {
  riskySync: (x) => {
    if (x < 0) throw new Error("sync_boom");
    return x * 2;
  },
  riskyAsync: async (x) => {
    if (x < 0) throw new Error("async_boom");
    return x + 10;
  }
};
const m = await import('$mjsUrl4');
const sOk = m.invokeHost(21);
const sErr = m.invokeHost(-1);
const sMiss = m.__clef_call_host("doesNotExist", 0);
const aOk = await m.__clef_call_host_async("riskyAsync", 5);
const aErr = await m.__clef_call_host_async("riskyAsync", -1);
const ok =
  sOk.tag === 0 && sOk.value === 42 &&
  sErr.tag === 1 && sErr.error.includes("sync_boom") &&
  sMiss.tag === 1 && sMiss.error.includes("host missing") &&
  aOk.tag === 0 && aOk.value === 15 &&
  aErr.tag === 1 && aErr.error.includes("async_boom");
if (ok) console.log("HOST_MEMBRANE_OK");
else { console.error("FAIL", { sOk, sErr, sMiss, aOk, aErr }); process.exit(1); }
"@
        $out4 = (& node --input-type=module -e $nodeScript4 2>&1) | Out-String
        if ($LASTEXITCODE -eq 0 -and $out4.Contains("HOST_MEMBRANE_OK")) {
            Pass "JSIR_04_SyncAndAsyncHostExceptionInterception"
        } else {
            Fail "JSIR_04_SyncAndAsyncHostExceptionInterception" "rc=$LASTEXITCODE out=$($out4.Trim())"
        }
    }

    # -------------------------------------------------------------------------
    # Test 5: Transitive gradeZero Boundary Violation Negative Test (CCS8090)
    # -------------------------------------------------------------------------
    $src5 = @'
module JsirE2EGradeZeroNeg

[<JsExtern("hostMutate")>]
val hostMutate (x: int) : int

let hop1 (x: int) : int = hostMutate x

let gradeZero forbiddenPure (x: int) : int = hop1 x

let main (args: string array) : int = forbiddenPure 1
'@
    $clef5 = Join-Path $tmpDir 'grade_zero_neg.clef'
    [System.IO.File]::WriteAllText($clef5, $src5, [System.Text.UTF8Encoding]::new($false))
    $out5 = (& $ClefExe compile $clef5 --target jsir --check-only 2>&1) | Out-String
    if ($LASTEXITCODE -ne 0 -and $out5.Contains("CCS8090")) {
        Pass "JSIR_05_GradeZeroBoundaryViolationNegative"
    } else {
        Fail "JSIR_05_GradeZeroBoundaryViolationNegative" "expected non-zero + CCS8090, got rc=$LASTEXITCODE out=$($out5.Trim())"
    }

    # -------------------------------------------------------------------------
    # Test 6: Real WSL2 jsir_gen (source2ast,ast2jsir) -> Farscape.Jsir Saturation
    # -------------------------------------------------------------------------
    $sampleJs = @'
export function pureAdd(a, b) {
  return a + b;
}
export function deceptiveThrow(x) {
  if (x < 0) throw new Error("boom");
  return x + 1;
}
export function dynamicEval(s) {
  return eval(s);
}
'@
    $sampleJsPath = Join-Path $tmpDir 'real_host_lib.mjs'
    $sampleMlirPath = Join-Path $tmpDir 'real_host_lib.jsir.mlir'
    [System.IO.File]::WriteAllText($sampleJsPath, $sampleJs, [System.Text.UTF8Encoding]::new($false))
    $wslJsIn = "/mnt/" + $sampleJsPath.Substring(0, 1).ToLowerInvariant() + ($sampleJsPath.Substring(2) -replace '\\', '/')
    $wslMlirOut = "/mnt/" + $sampleMlirPath.Substring(0, 1).ToLowerInvariant() + ($sampleMlirPath.Substring(2) -replace '\\', '/')

    & wsl bash -lc "~/.local/bin/jsir_gen --input_file='$wslJsIn' --passes=source2ast,ast2jsir --output_file='$wslMlirOut'" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $sampleMlirPath)) {
        Fail "JSIR_06_RealJsirGenToFarscapeSaturation" "jsir_gen source2ast,ast2jsir failed (rc=$LASTEXITCODE)"
    } else {
        $harnessDir = Join-Path $tmpDir 'farscape_probe'
        New-Item -ItemType Directory -Force -Path $harnessDir | Out-Null
        $farscapeRel = $FarscapeJsirFidproj -replace '\\', '/'
        $probeFidproj = @"
[package]
name = "JsirRealProbe"
version = "0.1.0"

[dependencies]
farscape_jsir = { path = "$farscapeRel" }

[build]
sources = ["Probe.clef"]
output_kind = "console"
"@
        $rawMlir = [System.IO.File]::ReadAllText($sampleMlirPath)
        $mlirLit = $rawMlir.Replace('\', '\\').Replace('"', '\"').Replace("`r", '').Replace("`n", '\n')
        $probeClef = @"
module JsirRealProbe
open Farscape.Jsir.Ingest
open Farscape.Jsir.Saturation
open Farscape.Jsir.XanthamWire

[<EntryPoint>]
let main (args: string array) : int =
    let mlirText = "$mlirLit"
    let jm = ingestJsirMlir mlirText
    let sat = saturateJsir jm
    let dts = "export declare function pureAdd(a: number, b: number): number;\nexport declare function deceptiveThrow(x: number): number;\nexport declare function dynamicEval(s: string): number;\n"
    let dm = parseDtsDeclarations dts
    let res = crossCheckAndEmit "Host.Real" "real_host_lib" dm jm sat
    if sat.Converged && res.WitnessCount >= 3 && res.WitnessTiers.Length >= 3 && res.WitnessTiers.[0] = TIER_0_ELIDED && res.WitnessTiers.[1] = TIER_2_CONTRADICTION_TRAP && res.WitnessTiers.[2] = TIER_3_HOST_OPAQUE && res.DiagCount >= 1 then
        Console.writeln "REAL_JSIR_SATURATION_OK"
        0
    else
        Console.ewriteln (String.concat2 "probe mismatch witnesses=" (Format.int res.WitnessCount))
        Console.ewriteln (String.concat2 "jm.FnCount=" (Format.int jm.FnCount))
        let mutable i = 0
        while i < 3 && i < res.WitnessTiers.Length do
            Console.ewriteln (Format.int res.WitnessTiers.[i])
            i <- i + 1
        Console.ewriteln (Format.int res.DiagCount)
        1
"@
        $probeProjPath = Join-Path $harnessDir 'Probe.fidproj'
        $probeClefPath = Join-Path $harnessDir 'Probe.clef'
        $probeExePath = Join-Path $harnessDir 'probe.exe'
        [System.IO.File]::WriteAllText($probeProjPath, $probeFidproj, [System.Text.UTF8Encoding]::new($false))
        [System.IO.File]::WriteAllText($probeClefPath, $probeClef, [System.Text.UTF8Encoding]::new($false))

        $compOut = (& $ClefExe compile $probeProjPath -o $probeExePath 2>&1) | Out-String
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $probeExePath)) {
            Fail "JSIR_06_RealJsirGenToFarscapeSaturation" "probe compile failed: $($compOut.Trim())"
        } else {
            $runOut = (& $probeExePath 2>&1) | Out-String
            if ($LASTEXITCODE -eq 0 -and $runOut.Contains("REAL_JSIR_SATURATION_OK")) {
                Pass "JSIR_06_RealJsirGenToFarscapeSaturation"
            } else {
                Fail "JSIR_06_RealJsirGenToFarscapeSaturation" "probe run failed (rc=$LASTEXITCODE): $($runOut.Trim())"
            }
        }
    }
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir
}

# Run Farscape DOM + Ranvier-style reactive component E2E suite (0 compiler DOM magic)
$domSuite = Join-Path $PSScriptRoot 'test_farscape_dom_e2e.ps1'
if (Test-Path $domSuite) {
    & $domSuite -ClefExe $ClefExe -FarscapeJsirFidproj $FarscapeJsirFidproj
    if ($LASTEXITCODE -eq 0) {
        Pass "JSIR_07_FarscapeDomAndRanvierReactiveComponentE2E"
    } else {
        Fail "JSIR_07_FarscapeDomAndRanvierReactiveComponentE2E" "DOM E2E suite failed (rc=$LASTEXITCODE)"
    }
}

Write-Host "Composer JSIR E2E: passed=$passed, failed=$failed"
if ($failed -gt 0) { exit 1 }
exit 0
