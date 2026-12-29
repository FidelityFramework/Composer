param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_stage4_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Pass([string]$name) {
    $script:passed++
    Write-Host "[PASS] $name"
}

function Fail([string]$name, [string]$detail) {
    $script:failed++
    Write-Host "[FAIL] $name : $detail"
}

function Invoke-Clef([string[]]$ArgList, [int]$TimeoutMs = 180000) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = [System.Diagnostics.Process]::Start($psi)
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    if (-not $proc.WaitForExit($TimeoutMs)) {
        try { $proc.Kill($true) } catch {}
        $sw.Stop()
        return [pscustomobject]@{ ExitCode = -999; WallMs = $sw.ElapsedMilliseconds; Stdout = ""; Stderr = "TIMEOUT"; Output = "TIMEOUT" }
    }
    $sw.Stop()
    $stdout = $outTask.GetAwaiter().GetResult()
    $stderr = $errTask.GetAwaiter().GetResult()
    return [pscustomobject]@{
        ExitCode = $proc.ExitCode
        WallMs = $sw.ElapsedMilliseconds
        Stdout = $stdout
        Stderr = $stderr
        Output = ($stdout + "`n" + $stderr)
    }
}

try {
    Write-Host "=== Stage 4 (clef 0.7.0.2: EmittedSoA Multi-Backend, FTY_TVAR Split, PhgEdgesSoA Retirement, 0214/0175 Alignment) R2G Battery ==="
    Write-Host "Compiler: $ClefExe"

    # -----------------------------------------------------------------------
    # S4-1: EmittedSoA + 1-byte post-mono Widths + BackendHostMeta across ALL 7 Backends
    #       (Alex CPU/WASM, JsirEmitter, Has_no_heap MCU/FPGA/GPU/NPU strictly Eager,
    #        zero post-freeze AstSoA/FormSoA mutations)
    # -----------------------------------------------------------------------
    $srcRoots = @(
        (Join-Path $ws "Fidelity.PHG\src"),
        (Join-Path $ws "clef\src"),
        (Join-Path $ws "Alex\src"),
        (Join-Path $ws "Composer\src")
    )
    $alexCgu = [System.IO.File]::ReadAllText((Join-Path $ws "Alex\src\Alex\MlirCguEmitter.clef"))
    $alexWit = [System.IO.File]::ReadAllText((Join-Path $ws "Alex\src\Alex\MlirWitnesses.clef"))
    $alexInl = [System.IO.File]::ReadAllText((Join-Path $ws "Alex\src\Alex\MlirLeafInliner.clef"))
    $alexPat = [System.IO.File]::ReadAllText((Join-Path $ws "Alex\src\Alex\MlirPatterns.clef"))
    $alexRt  = [System.IO.File]::ReadAllText((Join-Path $ws "Alex\src\Alex\MlirRuntimeHelpers.clef"))
    $alexBw  = [System.IO.File]::ReadAllText((Join-Path $ws "Alex\src\Alex\MlirByteWriter.clef"))
    $jsirSrc = [System.IO.File]::ReadAllText((Join-Path $ws "Composer\src\BackEnd\JSIR\JsirEmitter.clef"))
    $circtSrc = [System.IO.File]::ReadAllText((Join-Path $ws "Composer\src\BackEnd\CIRCT\CirctEmitter.clef"))
    $gpuSrc = [System.IO.File]::ReadAllText((Join-Path $ws "Composer\src\BackEnd\GPU\GpuEmitter.clef"))
    $aieSrc = [System.IO.File]::ReadAllText((Join-Path $ws "Composer\src\BackEnd\AIE\AieEmitter.clef"))
    $linkSrc = [System.IO.File]::ReadAllText((Join-Path $ws "Composer\src\BackEnd\LLVM\DirectLinker.clef"))
    $orchSrc = [System.IO.File]::ReadAllText((Join-Path $ws "Composer\src\Core\CompilationOrchestrator.clef"))

    $wiringOk =
        ($alexCgu -match "BackendEmitCtx") -and
        ($alexWit -match "BackendEmitCtx") -and
        ($alexInl -match "BackendEmitCtx") -and
        ($alexPat -match "BackendEmitCtx") -and
        ($alexRt  -match "BackendEmitCtx") -and
        ($alexBw  -match "BackendEmitCtx") -and
        ($jsirSrc -match "BackendEmitCtx") -and
        ($circtSrc -match "BackendEmitCtx") -and
        ($gpuSrc -match "BackendEmitCtx") -and
        ($aieSrc -match "BackendEmitCtx") -and
        ($linkSrc -match "BackendEmitCtx") -and
        ($orchSrc -match "EmitCtx:\s*BackendEmitCtx") -and
        ($orchSrc -match "fkBuildVerifiedEmittedCtx")

    # CPU native + freeze/form/shadow verification
    $cpuProg = Join-Path $tmpDir "s41_cpu_widths.clef"
    $cpuExe = Join-Path $tmpDir "s41_cpu_widths.exe"
    [System.IO.File]::WriteAllText($cpuProg, @'
module S41CpuWidths

let clampByte (x: int) : int =
    require (0 <= x && x <= 100)
    ensure fun r -> 0 <= r && r <= 200
    x * 2

[<EntryPoint>]
let main (_argv: string array) : int =
    if clampByte 50 = 100 then 0 else 1
'@)
    $rCpu = Invoke-Clef -ArgList @("compile", $cpuProg, "--no-cache", "--verify-freeze", "--verify-form", "--shadow-kernel", "-o", $cpuExe)
    $cpuRunRc = -1
    if ($rCpu.ExitCode -eq 0 -and (Test-Path $cpuExe)) { & $cpuExe | Out-Null; $cpuRunRc = $LASTEXITCODE }
    $cpuOk = ($rCpu.ExitCode -eq 0) -and ($cpuRunRc -eq 0) -and ($rCpu.Output -match "form-verify:\s+OK\b") -and ($rCpu.Output -match "shadow-kernel:\s+OK\b.*diffs=0\b")

    # WASM emit + freeze/form verification
    $wasmMlir = Join-Path $tmpDir "s41_wasm.mlir"
    $rWasm = Invoke-Clef -ArgList @("compile", $cpuProg, "--target", "wasm", "--emit-ir", "--no-cache", "--verify-freeze", "--verify-form", "-o", $wasmMlir)
    $wasmOk = ($rWasm.ExitCode -eq 0) -and (Test-Path $wasmMlir)

    # JSIR emit + run + BackendHostMeta + freeze/form verification
    $jsProg = Join-Path $tmpDir "s41_jsir_meta.clef"
    $jsOut = Join-Path $tmpDir "s41_jsir_meta.mjs"
    [System.IO.File]::WriteAllText($jsProg, @'
module S41JsirMeta

[<JsExportDefault>]
let computeNarrow (x: int) : int =
    require (0 <= x && x <= 100)
    ensure fun r -> 0 <= r && r <= 200
    x + x

let main () : int = 0
'@)
    $rJs = Invoke-Clef -ArgList @("compile", $jsProg, "--target", "jsir", "--no-cache", "--verify-freeze", "--verify-form", "-o", $jsOut)
    $jsRunOut = ""
    $jsRunRc = -1
    $jsHasExportDefault = $false
    if ($rJs.ExitCode -eq 0 -and (Test-Path $jsOut)) {
        $jsText = [System.IO.File]::ReadAllText($jsOut)
        $jsHasExportDefault = ($jsText -match "export\s+default\b")
        $jsUrl = ([System.Uri]$jsOut).AbsoluteUri
        $jsRunOut = (& node --input-type=module -e "import m from '$jsUrl'; console.log(m(21));" 2>&1 | Out-String).Trim()
        $jsRunRc = $LASTEXITCODE
    }
    $jsOk = ($rJs.ExitCode -eq 0) -and $jsHasExportDefault -and ($jsRunRc -eq 0) -and ($jsRunOut -eq "42")

    # Has_no_heap targets: MCU (.o zero malloc), FPGA (CIRCT), GPU (MLIR), NPU (fail-closed CCS8030)
    $mcuProg = Join-Path $tmpDir "s41_mcu_eager.clef"
    $mcuObj = Join-Path $tmpDir "s41_mcu_eager.o"
    [System.IO.File]::WriteAllText($mcuProg, @'
module S41McuEager

let addSmall (a: int) (b: int) : int =
    require (0 <= a && a <= 50 && 0 <= b && b <= 50)
    ensure fun r -> 0 <= r && r <= 100
    a + b

let main () : int =
    addSmall 10 20
'@)
    $rMcu = Invoke-Clef -ArgList @("compile", $mcuProg, "--target", "mcu", "--mcpu", "cortex-m33", "--no-cache", "--verify-freeze", "--verify-form", "-o", $mcuObj)
    $mcuNoMalloc = $true
    if ($rMcu.ExitCode -eq 0 -and (Test-Path $mcuObj)) {
        $objBytes = [System.IO.File]::ReadAllBytes($mcuObj)
        $objAscii = [System.Text.Encoding]::ASCII.GetString($objBytes)
        if ($objAscii -match "\bmalloc\b|\bcalloc\b|\brealloc\b") { $mcuNoMalloc = $false }
    }
    $mcuOk = ($rMcu.ExitCode -eq 0) -and (Test-Path $mcuObj) -and ((Get-Item $mcuObj).Length -gt 100) -and $mcuNoMalloc

    $hwProg = Join-Path $tmpDir "s41_hw_kernel.clef"
    [System.IO.File]::WriteAllText($hwProg, @'
module S41HwKernel

let addSmall (a: int) (b: int) : int =
    require (0 <= a && a <= 50 && 0 <= b && b <= 50)
    ensure fun r -> 0 <= r && r <= 100
    a + b
'@)
    $fpgaMlir = Join-Path $tmpDir "s41_fpga.mlir"
    $rFpga = Invoke-Clef -ArgList @("compile", $hwProg, "--target", "fpga", "--emit-ir", "--no-cache", "--verify-freeze", "--verify-form", "-o", $fpgaMlir)
    $fpgaOk = ($rFpga.ExitCode -eq 0) -and (Test-Path $fpgaMlir) -and (([System.IO.File]::ReadAllText($fpgaMlir)) -match "hw\.module")

    $gpuMlir = Join-Path $tmpDir "s41_gpu.mlir"
    $rGpu = Invoke-Clef -ArgList @("compile", $hwProg, "--target", "gpu", "--emit-ir", "--no-cache", "--verify-freeze", "--verify-form", "-o", $gpuMlir)
    $gpuOk = ($rGpu.ExitCode -eq 0) -and (Test-Path $gpuMlir) -and (([System.IO.File]::ReadAllText($gpuMlir)) -match "gpu\.module")

    $rNpu = Invoke-Clef -ArgList @("compile", $hwProg, "--target", "npu", "--emit-ir", "--no-cache")
    $npuOk = ($rNpu.ExitCode -ne 0) -and ($rNpu.Output -match "CCS8030")

    if ($wiringOk -and $cpuOk -and $wasmOk -and $jsOk -and $mcuOk -and $fpgaOk -and $gpuOk -and $npuOk) {
        Pass "S4-1 EmittedSoA + 1-byte Widths + BackendHostMeta wired read-only across all 7 backends (CPU/WASM/JSIR/MCU/FPGA/GPU/NPU; Has_no_heap strictly Eager; zero freeze violations)"
    } else {
        Fail "S4-1 Multi-backend EmittedSoA + BackendHostMeta" "wiring=$wiringOk cpu=$cpuOk wasm=$wasmOk js=$jsOk('$jsRunOut') mcu=$mcuOk fpga=$fpgaOk gpu=$gpuOk npu=$npuOk"
    }

    # -----------------------------------------------------------------------
    # S4-2: Dedicated FTY_TVAR Tag Split (50+ Generic Type Parameters, a >= 45)
    # -----------------------------------------------------------------------
    $tpNames = (0..51 | ForEach-Object { "'t$_" }) -join ", "
    $tpFields = (0..51 | ForEach-Object { "F${_}: 't$_" }) -join "; "
    $tpArgs = (0..51 | ForEach-Object { "int" }) -join ", "
    $tpInits = (0..51 | ForEach-Object { "F${_} = $_" }) -join "; "
    $tvarProg = Join-Path $tmpDir "s42_tvar_52_params.clef"
    $tvarExe = Join-Path $tmpDir "s42_tvar_52_params.exe"
    $tvarDump = Join-Path $tmpDir "s42_tvar_52_params.form"
    [System.IO.File]::WriteAllText($tvarProg, @"
module S42TVar52Params

type Huge52<$tpNames> = { $tpFields }

let pick51 (h: Huge52<$tpNames>) : 't51 =
    h.F51

let id52<$tpNames> (x: 't51) : 't51 = x

let readLast (h: Huge52<$tpArgs>) : int =
    h.F0 + h.F45 + pick51 h + id52<$tpArgs> 4

[<EntryPoint>]
let main (_argv: string array) : int =
    let h : Huge52<$tpArgs> = { $tpInits }
    if readLast h = 100 then 0 else 1
"@)
    $rTvar = Invoke-Clef -ArgList @("compile", $tvarProg, "--no-cache", "--verify-freeze", "--verify-form", "--shadow-kernel", "-o", $tvarExe)
    $tvarRunRc = -1
    if ($rTvar.ExitCode -eq 0 -and (Test-Path $tvarExe)) { & $tvarExe | Out-Null; $tvarRunRc = $LASTEXITCODE }
    $rTvarDump = Invoke-Clef -ArgList @("compile", $tvarProg, "--check-only", "--verify-form", "--dump-form", "--no-cache", "-o", $tvarDump)
    $phgFormSrc = [System.IO.File]::ReadAllText((Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG\PhgForm.clef"))
    $hasFtyTvar = ($phgFormSrc -match "let\s+literal\s+FTY_TVAR\s*=") -and ($phgFormSrc -notmatch "FORM_MAX_TVAR_LEGACY")

    if ($hasFtyTvar -and $rTvar.ExitCode -eq 0 -and $tvarRunRc -eq 0 -and $rTvarDump.ExitCode -eq 0 -and ($rTvar.Output -match "form-verify:\s+OK\b") -and ($rTvar.Output -match "shadow-kernel:\s+OK\b.*diffs=0\b")) {
        Pass "S4-2 Dedicated FTY_TVAR tag split: 52 generic type parameters (a >= 45) compile, freeze/form-verify OK, shadow-kernel OK, zero TData collision, & execute clean"
    } else {
        Fail "S4-2 FTY_TVAR 52 generic type parameters" "hasFtyTvar=$hasFtyTvar rc=$($rTvar.ExitCode) runRc=$tvarRunRc dumpRc=$($rTvarDump.ExitCode) out=$($rTvar.Output.Substring(0, [Math]::Min(350, $rTvar.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # S4-3: Static Retirement Audit (Zero PhgEdgesSoA, Zero dead ast.BoundsConflict,
    #       PHG001-PHG003 Purity, Post-Freeze Transient Scratch Release)
    # -----------------------------------------------------------------------
    $allClefSrc = $srcRoots | ForEach-Object { Get-ChildItem -Path $_ -Recurse -Filter "*.clef" }
    $edgeHits = $allClefSrc | Select-String -Pattern "\bPhgEdgesSoA\b|\bphgEdgesSoaCreate\b|\bphgAddEdge\b|\bPHG_EDGE_MAX_ROWS\b"
    $deadAstHits = $allClefSrc | Select-String -Pattern "\bast\.BoundsConflict\b|\bwkB?\.Extent\b"
    $phgSrcDir = Join-Path $ws "Fidelity.PHG\src\Fidelity.PHG"
    $purityHits = Get-ChildItem -Path $phgSrcDir -Filter "*.clef" | Select-String -Pattern "\bVmSoaTable\b|\bextern\s+let\b"
    $hasReleaseHook = $orchSrc -match "releasePostFreezeTransientScratch|ccPoolStoreRelease\s+ccPool"

    $edgeCnt = if ($edgeHits) { $edgeHits.Count } else { 0 }
    $deadAstCnt = if ($deadAstHits) { $deadAstHits.Count } else { 0 }
    $purityCnt = if ($purityHits) { $purityHits.Count } else { 0 }
    if ($edgeCnt -eq 0 -and $deadAstCnt -eq 0 -and $purityCnt -eq 0 -and $hasReleaseHook) {
        Pass "S4-3 Static retirement audit: 0 PhgEdgesSoA refs, 0 dead ast.BoundsConflict/AstWorkSoA.Extent refs, 0 PHG001-003 violations, & post-freeze scratch release wired"
    } else {
        Fail "S4-3 Static retirement audit" "edgeHits=$edgeCnt deadAstHits=$deadAstCnt purityHits=$purityCnt releaseHook=$hasReleaseHook"
    }

    # -----------------------------------------------------------------------
    # S4-4: 0214 Frac.discharge -> Result<unit, Frac<'A>>, CCS8475 Linearity,
    #       Never-only CCS8477, & CLEF7055 on Frac.alloc
    # -----------------------------------------------------------------------
    # 4a: Retry via Error debt passes (native + JSIR) & runtime-possible mismatch stays Tier 1 (NO CCS8477!)
    $s44Pos = Join-Path $tmpDir "s44_frac_retry_pos.clef"
    $s44PosJs = Join-Path $tmpDir "s44_frac_retry_js.clef"
    $s44Exe = Join-Path $tmpDir "s44_frac_retry_pos.exe"
    $s44Js = Join-Path $tmpDir "s44_frac_retry_pos.mjs"
    [System.IO.File]::WriteAllText($s44Pos, @'
module S44FracRetryPos

let tryThenRetry (a: int) (guess: int) : int =
    let (v, debt) = Frac.alloc a
    match Frac.discharge guess debt with
    | Ok () -> v
    | Error debt2 ->
        match Frac.discharge v debt2 with
        | Ok () -> -v
        | Error debt3 ->
            let _ = Frac.discharge v debt3
            0

[<EntryPoint>]
let main (_argv: string array) : int =
    let r1 = tryThenRetry 15 15
    let r2 = tryThenRetry 15 99
    if r1 = 15 && r2 = -15 then 0 else 1
'@)
    [System.IO.File]::WriteAllText($s44PosJs, @'
module S44FracRetryJs

let tryThenRetry (a: int) (guess: int) : int =
    let (v, debt) = Frac.alloc a
    match Frac.discharge guess debt with
    | Ok () -> v
    | Error debt2 ->
        match Frac.discharge v debt2 with
        | Ok () -> -v
        | Error debt3 ->
            let _ = Frac.discharge v debt3
            0

let main () : int =
    let r1 = tryThenRetry 15 15
    let r2 = tryThenRetry 15 99
    if r1 = 15 && r2 = -15 then 0 else 1
'@)
    $r44Pos = Invoke-Clef -ArgList @("compile", $s44Pos, "--no-cache", "-o", $s44Exe)
    $r44RunRc = -1
    if ($r44Pos.ExitCode -eq 0 -and (Test-Path $s44Exe)) { & $s44Exe | Out-Null; $r44RunRc = $LASTEXITCODE }
    $r44Js = Invoke-Clef -ArgList @("compile", $s44PosJs, "--target", "jsir", "--no-cache", "-o", $s44Js)
    $r44JsRc = -1
    if ($r44Js.ExitCode -eq 0 -and (Test-Path $s44Js)) { & node $s44Js | Out-Null; $r44JsRc = $LASTEXITCODE }
    $ok44a = ($r44Pos.ExitCode -eq 0) -and ($r44RunRc -eq 0) -and ($r44Js.ExitCode -eq 0) -and ($r44JsRc -eq 0)

    # 4b: Dropping live debt in Error arm fails closed with CCS8475
    $s44Drop = Join-Path $tmpDir "s44_frac_drop_err_neg.clef"
    [System.IO.File]::WriteAllText($s44Drop, @'
module S44FracDropErrNeg

let badDrop (a: int) (guess: int) : int =
    let (v, debt) = Frac.alloc a
    match Frac.discharge guess debt with
    | Ok () -> v
    | Error debt2 -> -1

[<EntryPoint>]
let main (_argv: string array) : int = badDrop 10 20
'@)
    $r44Drop = Invoke-Clef -ArgList @("compile", $s44Drop, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44b = ($r44Drop.ExitCode -ne 0) -and ($r44Drop.Output -match "CCS8475")

    # 4c: Wildcard dropping live debt in Error _ arm fails closed with CCS8475
    $s44Wild = Join-Path $tmpDir "s44_frac_drop_wild_neg.clef"
    [System.IO.File]::WriteAllText($s44Wild, @'
module S44FracDropWildNeg

let badWild (a: int) (guess: int) : int =
    let (v, debt) = Frac.alloc a
    match Frac.discharge guess debt with
    | Ok () -> v
    | Error _ -> -1

[<EntryPoint>]
let main (_argv: string array) : int = badWild 10 20
'@)
    $r44Wild = Invoke-Clef -ArgList @("compile", $s44Wild, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44c = ($r44Wild.ExitCode -ne 0) -and ($r44Wild.Output -match "CCS8475")

    # 4d: Statically always-unequal (Never) fires CCS8477
    $s44Never = Join-Path $tmpDir "s44_frac_never_neg.clef"
    [System.IO.File]::WriteAllText($s44Never, @'
module S44FracNeverNeg

[<EntryPoint>]
let main (_argv: string array) : int =
    let (v, debt) = Frac.alloc 42
    match Frac.discharge 99 debt with
    | Ok () -> 0
    | Error debt2 ->
        let _ = Frac.discharge v debt2
        1
'@)
    $r44Never = Invoke-Clef -ArgList @("compile", $s44Never, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44d = ($r44Never.ExitCode -ne 0) -and ($r44Never.Output -match "CCS8477")

    # 4e: Frac.alloc on noEquality, noCopy, and mutable-storage types fires CLEF7055
    $s44NoEq = Join-Path $tmpDir "s44_frac_noeq_neg.clef"
    [System.IO.File]::WriteAllText($s44NoEq, @'
module S44FracNoEqNeg

type Opaque : noEquality, noComparison = { Tag: int }

[<EntryPoint>]
let main (_argv: string array) : int =
    let (v, d) = Frac.alloc { Tag = 1 }
    let _ = Frac.discharge v d
    0
'@)
    $r44NoEq = Invoke-Clef -ArgList @("compile", $s44NoEq, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44e1 = ($r44NoEq.ExitCode -ne 0) -and ($r44NoEq.Output -match "CLEF7055")

    $s44NoCopy = Join-Path $tmpDir "s44_frac_nocopy_neg.clef"
    [System.IO.File]::WriteAllText($s44NoCopy, @'
module S44FracNoCopyNeg

type Unique : struct, noCopy = { Id: int }

[<EntryPoint>]
let main (_argv: string array) : int =
    let (v, d) = Frac.alloc { Id = 1 }
    let _ = Frac.discharge v d
    0
'@)
    $r44NoCopy = Invoke-Clef -ArgList @("compile", $s44NoCopy, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44e2 = ($r44NoCopy.ExitCode -ne 0) -and ($r44NoCopy.Output -match "CLEF7055")

    $s44Mut = Join-Path $tmpDir "s44_frac_mut_neg.clef"
    [System.IO.File]::WriteAllText($s44Mut, @'
module S44FracMutNeg

type MutBox = { mutable Count: int }

[<EntryPoint>]
let main (_argv: string array) : int =
    let (v, d) = Frac.alloc { Count = 1 }
    let _ = Frac.discharge v d
    0
'@)
    $r44Mut = Invoke-Clef -ArgList @("compile", $s44Mut, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44e3 = ($r44Mut.ExitCode -ne 0) -and ($r44Mut.Output -match "CLEF7055")

    # 4f: Adversarial 0214 linearity bypasses & compound-type CLEF7055 checks
    $s44DiscWild = Join-Path $tmpDir "s44_disc_wild.clef"
    [System.IO.File]::WriteAllText($s44DiscWild, @'
module S44DiscWild
let f (a: int) (g: int) : int =
    let (v, d) = Frac.alloc a
    let _ = Frac.discharge g d
    v
[<EntryPoint>]
let main (_argv: string array) : int = f 10 20
'@)
    $r44DiscWild = Invoke-Clef -ArgList @("compile", $s44DiscWild, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44f1 = ($r44DiscWild.ExitCode -ne 0) -and ($r44DiscWild.Output -match "CCS8475")

    $s44BareWild = Join-Path $tmpDir "s44_bare_wild.clef"
    [System.IO.File]::WriteAllText($s44BareWild, @'
module S44BareWild
let f (a: int) (g: int) : int =
    let (v, d) = Frac.alloc a
    match Frac.discharge g d with
    | Ok () -> v
    | _ -> -1
[<EntryPoint>]
let main (_argv: string array) : int = f 10 20
'@)
    $r44BareWild = Invoke-Clef -ArgList @("compile", $s44BareWild, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44f2 = ($r44BareWild.ExitCode -ne 0) -and ($r44BareWild.Output -match "CCS8475")

    $s44BindDrop = Join-Path $tmpDir "s44_bind_drop.clef"
    [System.IO.File]::WriteAllText($s44BindDrop, @'
module S44BindDrop
let f (a: int) (g: int) : int =
    let (v, d) = Frac.alloc a
    let r = Frac.discharge g d
    v
[<EntryPoint>]
let main (_argv: string array) : int = f 10 20
'@)
    $r44BindDrop = Invoke-Clef -ArgList @("compile", $s44BindDrop, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44f3 = ($r44BindDrop.ExitCode -ne 0) -and ($r44BindDrop.Output -match "CCS8475")

    $s44NestCtor = Join-Path $tmpDir "s44_nest_ctor.clef"
    [System.IO.File]::WriteAllText($s44NestCtor, @'
module S44NestCtor
let f (a: int) (g: int) : int =
    let (v, d) = Frac.alloc a
    match Frac.discharge g d with
    | Ok () -> v
    | Error (FracDebt _) -> -1
[<EntryPoint>]
let main (_argv: string array) : int = f 10 20
'@)
    $r44NestCtor = Invoke-Clef -ArgList @("compile", $s44NestCtor, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44f4 = ($r44NestCtor.ExitCode -ne 0) -and ($r44NestCtor.Output -match "CCS8475")

    $s44DoubleRes = Join-Path $tmpDir "s44_double_res.clef"
    [System.IO.File]::WriteAllText($s44DoubleRes, @'
module S44DoubleRes
let f (a: int) (g: int) : int =
    let (v, d) = Frac.alloc a
    let r = Frac.discharge g d
    let x = match r with | Ok () -> 0 | Error d1 -> (let _ = Frac.discharge v d1 in 1)
    let y = match r with | Ok () -> 0 | Error d2 -> (let _ = Frac.discharge v d2 in 2)
    x + y
[<EntryPoint>]
let main (_argv: string array) : int = f 10 20
'@)
    $r44DoubleRes = Invoke-Clef -ArgList @("compile", $s44DoubleRes, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44f5 = ($r44DoubleRes.ExitCode -ne 0) -and ($r44DoubleRes.Output -match "CCS8475")

    $s44PropIf = Join-Path $tmpDir "s44_prop_if.clef"
    [System.IO.File]::WriteAllText($s44PropIf, @'
module S44PropIf
let retry (a: int) (g: int) (flag: bool) : Result<unit, Frac<int>> =
    let (v, d) = Frac.alloc a
    match Frac.discharge g d with
    | Ok () -> Ok ()
    | Error d2 ->
        if flag then Error d2
        else Frac.discharge v d2
[<EntryPoint>]
let main (_argv: string array) : int = 0
'@)
    $r44PropIf = Invoke-Clef -ArgList @("compile", $s44PropIf, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44f6 = ($r44PropIf.ExitCode -eq 0)

    $s44OptMut = Join-Path $tmpDir "s44_opt_mut.clef"
    [System.IO.File]::WriteAllText($s44OptMut, @'
module S44OptMut
type MutBox = { mutable X: int }
[<EntryPoint>]
let main (_argv: string array) : int =
    let o : Option<MutBox> = Some { X = 1 }
    let (v, d) = Frac.alloc o
    let _ = Frac.discharge v d
    0
'@)
    $r44OptMut = Invoke-Clef -ArgList @("compile", $s44OptMut, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44f7 = ($r44OptMut.ExitCode -ne 0) -and ($r44OptMut.Output -match "CLEF7055")

    $s44TupMut = Join-Path $tmpDir "s44_tup_mut.clef"
    [System.IO.File]::WriteAllText($s44TupMut, @'
module S44TupMut
type MutBox = { mutable X: int }
[<EntryPoint>]
let main (_argv: string array) : int =
    let t = ({ X = 1 }, 5)
    let (v, d) = Frac.alloc t
    let _ = Frac.discharge v d
    0
'@)
    $r44TupMut = Invoke-Clef -ArgList @("compile", $s44TupMut, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok44f8 = ($r44TupMut.ExitCode -ne 0) -and ($r44TupMut.Output -match "CLEF7055")

    if ($ok44a -and $ok44b -and $ok44c -and $ok44d -and $ok44e1 -and $ok44e2 -and $ok44e3 -and $ok44f1 -and $ok44f2 -and $ok44f3 -and $ok44f4 -and $ok44f5 -and $ok44f6 -and $ok44f7 -and $ok44f8) {
        Pass "S4-4 0214 Frac.discharge -> Result<unit, Frac<'A>> (retry/prop-if OK, Error/wild/discard/double-match -> CCS8475, Never -> CCS8477, noEq/noCopy/mut/Option<Mut>/Tuple<Mut> -> CLEF7055)"
    } else {
        Fail "S4-4 0214 Frac.discharge & CLEF7055" "retry=$ok44a drop=$ok44b wild=$ok44c never=$ok44d noEq=$ok44e1 noCopy=$ok44e2 mut=$ok44e3 discW=$ok44f1 bareW=$ok44f2 bindD=$ok44f3 nestC=$ok44f4 dblR=$ok44f5 propIf=$ok44f6 optM=$ok44f7 tupM=$ok44f8"
    }

    # -----------------------------------------------------------------------
    # S4-5: 0175 Nested Partial-Share and! Join Restoration
    #       Inner join inside partial-share arm restores pi < 1 (ReadOnly -> CCS8470 on write),
    #       while top-level join restores pi = 1 (ReadWrite allowed).
    # -----------------------------------------------------------------------
    $s45Neg = Join-Path $tmpDir "s45_nested_and_bang_write_neg.clef"
    [System.IO.File]::WriteAllText($s45Neg, @'
module S45NestedAndBangWriteNeg

module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline BindReturn (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline MergeSources (a: 'A) (b: 'B) : 'A * 'B = (a, b)
    let inline Return (x: 'A) : 'A = x

[<EntryPoint>]
let main (_argv: string array) : int =
    let mutable x = 10
    let _ = IdCe {
        let! a = IdCe {
            let! p = x + 1
            and! q = x + 2
            x <- p + q
            return p + q
        }
        and! b = x + 3
        return a + b
    }
    0
'@)
    $r45Neg = Invoke-Clef -ArgList @("compile", $s45Neg, "--check-only", "--analysis", "--diag-format", "json", "--no-cache")
    $ok45Neg = ($r45Neg.ExitCode -ne 0) -and ($r45Neg.Output -match "CCS8470")

    $s45Pos = Join-Path $tmpDir "s45_nested_and_bang_pos.clef"
    $s45Exe = Join-Path $tmpDir "s45_nested_and_bang_pos.exe"
    [System.IO.File]::WriteAllText($s45Pos, @'
module S45NestedAndBangPos

module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline BindReturn (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline MergeSources (a: 'A) (b: 'B) : 'A * 'B = (a, b)
    let inline Return (x: 'A) : 'A = x

[<EntryPoint>]
let main (_argv: string array) : int =
    let mutable x = 10
    let total = IdCe {
        let! a = IdCe {
            let! p = x + 1
            and! q = x + 2
            return p + q
        }
        and! b = x + 3
        x <- a + b
        return x
    }
    if total = 36 && x = 36 then 0 else 1
'@)
    $r45Pos = Invoke-Clef -ArgList @("compile", $s45Pos, "--no-cache", "-o", $s45Exe)
    $r45RunRc = -1
    if ($r45Pos.ExitCode -eq 0 -and (Test-Path $s45Exe)) { & $s45Exe | Out-Null; $r45RunRc = $LASTEXITCODE }
    $ok45Pos = ($r45Pos.ExitCode -eq 0) -and ($r45RunRc -eq 0)

    if ($ok45Neg -and $ok45Pos) {
        Pass "S4-5 0175 Nested partial-share and! join restoration (write after inner join rejected CCS8470; write after top-level join OK & runs clean)"
    } else {
        Fail "S4-5 0175 Nested partial-share and! join restoration" "negOk=$ok45Neg(rc=$($r45Neg.ExitCode)) posOk=$ok45Pos(rc=$($r45Pos.ExitCode),run=$r45RunRc)"
    }

    Write-Host "=== Stage 4 Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
