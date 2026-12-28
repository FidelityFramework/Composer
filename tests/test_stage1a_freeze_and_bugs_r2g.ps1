param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_stage1a_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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

try {
    Write-Host "=== Stage 1A Red-to-Green Battery (Compiler: $ClefExe) ==="

    # -----------------------------------------------------------------------
    # 1. A3-1: Stepped for loop past AST row 32,767 (positive + negative)
    # -----------------------------------------------------------------------
    $padComment = "// " + ("x" * 200)
    $sb = [System.Text.StringBuilder]::new()
    [void]$sb.AppendLine("module A3SteppedBigAst")
    for ($k = 0; $k -lt 950; $k++) {
        [void]$sb.AppendLine($padComment)
        [void]$sb.AppendLine("let pad_$k (x: int) : int = x + 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13 + 14 + 15 + 16 + 17 + 18 + 19")
    }
    [void]$sb.AppendLine("[<EntryPoint>]")
    [void]$sb.AppendLine("let main (_argv: string array) : int =")
    [void]$sb.AppendLine("    let mutable s = 0")
    [void]$sb.AppendLine("    for i in 0 .. 2 .. 10 do")
    [void]$sb.AppendLine("        s <- s + i")
    [void]$sb.AppendLine("    Console.writeln (Format.int s)")
    [void]$sb.AppendLine("    0")
    $a3PosPath = Join-Path $tmpDir "a3_pos.clef"
    $a3PosExe = Join-Path $tmpDir "a3_pos.exe"
    [System.IO.File]::WriteAllText($a3PosPath, $sb.ToString())

    $outA3Pos = & $ClefExe compile $a3PosPath --no-cache -o $a3PosExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $a3PosExe)) {
        $runOut = (& $a3PosExe 2>&1 | Out-String).Trim()
        if ($runOut -eq "30") {
            Pass "A3-1a stepped for loop at AST row > 32767 computes exact sum 30"
        } else {
            Fail "A3-1a stepped for loop at AST row > 32767" "expected stdout '30', got '$runOut' (step silently truncated/dropped!)"
        }
    } else {
        Fail "A3-1a stepped for loop at AST row > 32767" "compile failed (exit $LASTEXITCODE): $outA3Pos"
    }

    # A3-1b: Zero step past AST row 32,767 must be rejected (DivNonZero obligation preserved!)
    $sbNeg = [System.Text.StringBuilder]::new()
    [void]$sbNeg.AppendLine("module A3SteppedZeroBigAst")
    for ($k = 0; $k -lt 950; $k++) {
        [void]$sbNeg.AppendLine($padComment)
        [void]$sbNeg.AppendLine("let pad_$k (x: int) : int = x + 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13 + 14 + 15 + 16 + 17 + 18 + 19")
    }
    [void]$sbNeg.AppendLine("[<EntryPoint>]")
    [void]$sbNeg.AppendLine("let main (_argv: string array) : int =")
    [void]$sbNeg.AppendLine("    let mutable s = 0")
    [void]$sbNeg.AppendLine("    for i in 0 .. 0 .. 10 do")
    [void]$sbNeg.AppendLine("        s <- s + i")
    [void]$sbNeg.AppendLine("    0")
    $a3NegPath = Join-Path $tmpDir "a3_zero_step.clef"
    [System.IO.File]::WriteAllText($a3NegPath, $sbNeg.ToString())

    $outA3Neg = & $ClefExe compile $a3NegPath --check-only --analysis --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and ($outA3Neg -match '"code":"CCS8483"|"code":"CLEF|DivNonZero|step')) {
        Pass "A3-1b zero-step for loop at AST row > 32767 fails closed with semantic diagnostic"
    } else {
        Fail "A3-1b zero-step for loop at AST row > 32767" "expected nonzero exit with DivNonZero diagnostic, got exit=$LASTEXITCODE"
    }

    # A3-2: Large step literal > 32,767 (both positive and negative)
    $a3ValPath = Join-Path $tmpDir "a3_large_step_val.clef"
    $a3ValExe = Join-Path $tmpDir "a3_large_step_val.exe"
    [System.IO.File]::WriteAllText($a3ValPath, @"
module A3LargeStepVal

[<EntryPoint>]
let main (_argv: string array) : int =
    let mutable s1 = 0
    for i in 0 .. 40000 .. 120000 do
        s1 <- s1 + i
    let mutable s2 = 0
    for j in 120000 .. -40000 .. 0 do
        s2 <- s2 + j
    Console.writeln (String.concat2 (Format.int s1) (String.concat2 "," (Format.int s2)))
    0
"@)
    $outA3Val = & $ClefExe compile $a3ValPath --no-cache -o $a3ValExe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and (Test-Path $a3ValExe)) {
        $runVal = (& $a3ValExe 2>&1 | Out-String).Trim()
        if ($runVal -eq "240000,240000") {
            Pass "A3-2 large step values (+40000 and -40000) compute 240000,240000"
        } else {
            Fail "A3-2 large step values" "expected '240000,240000', got '$runVal'"
        }
    } else {
        Fail "A3-2 large step values" "compile failed (exit $LASTEXITCODE): $outA3Val"
    }

    # -----------------------------------------------------------------------
    # 2. A8: Type interner overflow fails closed with CCS8514 (zero silent aliasing)
    # -----------------------------------------------------------------------
    $sbA8 = [System.Text.StringBuilder]::new()
    [void]$sbA8.AppendLine("module A8InternOverflow")
    for ($k = 0; $k -lt 525; $k++) {
        [void]$sbA8.AppendLine("type R_$k = { V_${k}: int }")
    }
    [void]$sbA8.AppendLine("let useAll () : int =")
    for ($k = 0; $k -lt 525; $k++) {
        [void]$sbA8.AppendLine("    let a_${k} : R_$k array = Array.create 1 { V_$k = $k }")
    }
    [void]$sbA8.AppendLine("    let _ = a_524")
    [void]$sbA8.AppendLine("    0")
    [void]$sbA8.AppendLine("[<EntryPoint>]")
    [void]$sbA8.AppendLine("let main (_argv: string array) : int = useAll ()")
    $a8Path = Join-Path $tmpDir "a8_arr_overflow.clef"
    [System.IO.File]::WriteAllText($a8Path, $sbA8.ToString())

    $outA8 = & $ClefExe compile $a8Path --check-only --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and ($outA8 -notmatch '"code":"CCS8514"')) {
        Pass "A8 array type interner grows unboundedly (>512) with 0 CCS8514 and zero aliasing"
    } else {
        Fail "A8 array type interner unbounded (>512)" "expected exit=0 and 0 CCS8514, got exit=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 3. A9: SYM_DU_FLAGS_CAP aligned with SYM_DU_CAP (680) — DUs #512..#679 keep flags!
    # -----------------------------------------------------------------------
    $sbA9 = [System.Text.StringBuilder]::new()
    [void]$sbA9.AppendLine("module A9DuFlagsCap")
    for ($k = 0; $k -lt 525; $k++) {
        [void]$sbA9.AppendLine("type U_$k = | A_$k | B_$k")
    }
    [void]$sbA9.AppendLine("type HighRqa : requireQualifiedAccess = | HOne | HTwo")
    [void]$sbA9.AppendLine("[<EntryPoint>]")
    [void]$sbA9.AppendLine("let main (_argv: string array) : int =")
    [void]$sbA9.AppendLine("    let x = HOne")
    [void]$sbA9.AppendLine("    match x with | HighRqa.HOne -> 0 | HighRqa.HTwo -> 1")
    $a9Path = Join-Path $tmpDir "a9_du_rqa.clef"
    [System.IO.File]::WriteAllText($a9Path, $sbA9.ToString())

    $outA9 = & $ClefExe compile $a9Path --check-only --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and ($outA9 -match '"category":"RequireQualifiedAccess"|"code":"CLEF|"code":"CCS0039"') -and ($outA9 -notmatch '"code":"CCS0040"')) {
        Pass "A9 DU #525 preserves RequireQualifiedAccess flag and rejects unqualified constructor"
    } else {
        Fail "A9 DU #525 RequireQualifiedAccess" "expected nonzero exit + RequireQualifiedAccess error, got exit=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 4. Freeze-1: Composer.fidproj --audit-ast-mutations --verify-freeze
    # -----------------------------------------------------------------------
    $compMlir = Join-Path $tmpDir "composer_audit.mlir"
    $outComp = & $ClefExe compile "$ws\Composer\src\Composer.fidproj" --emit-ir --analysis --audit-ast-mutations --verify-freeze --no-cache -o $compMlir 2>&1 | Out-String
    $compExit = $LASTEXITCODE
    $postStages = @("buildPhgFromAst", "verification", "runNtuAnalysis", "backend-emit")
    $allZero = ($compExit -eq 0)
    $badStageInfo = ""
    foreach ($st in $postStages) {
        $pat = "ast-mut-audit: stage=$st astCnt=(\d+)->(\d+) \(\+(\d+)\) exCnt=(\d+)->(\d+) \(\+(\d+)\) wire\[kind=0 f1=0 f2=0 f3=0 f4=0 f5=0 ty=0 aux=0\] ana\[extent=0 bconf=0\] sym\[fnRet=0 fnFlg=0 fnSigFlg=0 recFld=0 cap=0\]"
        $m = [regex]::Match($outComp, $pat)
        if (-not $m.Success -or $m.Groups[3].Value -ne "0" -or $m.Groups[6].Value -ne "0") {
            $allZero = $false
            $line = ($outComp -split "`n" | Where-Object { $_ -match "stage=$st" } | Select-Object -First 1)
            $badStageInfo += "[$st -> $line] "
        }
        if ($outComp -notmatch "freeze-barrier: stage=$st OK") {
            $allZero = $false
            $badStageInfo += "[missing freeze-barrier OK for $st] "
        }
    }
    if ($allZero) {
        Pass "Freeze-1 Composer.fidproj has 0 post-freeze mutations and freeze-barrier OK across all 4 stages"
    } else {
        Fail "Freeze-1 Composer.fidproj post-freeze isolation + freeze-barrier" "exit=$compExit $badStageInfo"
    }

    # -----------------------------------------------------------------------
    # 5. Freeze-2a: Flash const array probe (MlirCguEmitter.clef:315)
    # -----------------------------------------------------------------------
    $flashPath = Join-Path $tmpDir "flash_ro.clef"
    $flashMlir = Join-Path $tmpDir "flash_ro.mlir"
    [System.IO.File]::WriteAllText($flashPath, @"
module FlashRoProbe

[<EntryPoint>]
let main (_argv: string array) : int =
    let xs = [ 10; 20; 30; 40 ]
    let ys = [ 10; 20; 30; 40 ]
    Console.writeln (Format.int (xs.[0] + ys.[3]))
    0
"@)
    $outFlash = & $ClefExe compile $flashPath --emit-ir --analysis --audit-ast-mutations --verify-freeze --no-cache -o $flashMlir 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and
        $outFlash -match "stage=backend-emit astCnt=\d+->\d+ \(\+0\) exCnt=\d+->\d+ \(\+0\) wire\[kind=0 f1=0 f2=0 f3=0 f4=0 f5=0 ty=0 aux=0\] ana\[extent=0 bconf=0\] sym\[fnRet=0 fnFlg=0 fnSigFlg=0 recFld=0 cap=0\]" -and
        $outFlash -match "freeze-barrier: stage=backend-emit OK") {
        Pass "Freeze-2a flash_ro constant array backend-emit has 0 mutations + freeze-barrier OK"
    } else {
        $beLine = ($outFlash -split "`n" | Where-Object { $_ -match "backend-emit|freeze-barrier|error" } | Select-Object -First 3) -join " | "
        Fail "Freeze-2a flash_ro probe" "exit=$LASTEXITCODE $beLine"
    }

    # -----------------------------------------------------------------------
    # 6. Freeze-2b: JSIR emitter probe (JsirEmitter.clef InAsync)
    # -----------------------------------------------------------------------
    $jsirPath = Join-Path $tmpDir "jsir_probe.clef"
    $jsirOut = Join-Path $tmpDir "jsir_probe.mlir"
    [System.IO.File]::WriteAllText($jsirPath, @"
module JsirProbe

let gradeZero addOne (x: int) : int = x + 1

let gradeZero sumSix () : int =
    let mutable acc = 0
    for i = 0 to 5 do
        acc <- acc + addOne i
    acc
"@)
    $outJsir = & $ClefExe compile $jsirPath --target jsir --emit-ir --analysis --audit-ast-mutations --verify-freeze --no-cache -o $jsirOut 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and
        $outJsir -match "stage=backend-emit astCnt=\d+->\d+ \(\+0\) exCnt=\d+->\d+ \(\+0\) wire\[kind=0 f1=0 f2=0 f3=0 f4=0 f5=0 ty=0 aux=0\] ana\[extent=0 bconf=0\] sym\[fnRet=0 fnFlg=0 fnSigFlg=0 recFld=0 cap=0\]" -and
        $outJsir -match "freeze-barrier: stage=backend-emit OK") {
        Pass "Freeze-2b JsirEmitter backend-emit has 0 mutations + freeze-barrier OK"
    } else {
        $jLine = ($outJsir -split "`n" | Where-Object { $_ -match "backend-emit|freeze-barrier|error" } | Select-Object -First 3) -join " | "
        Fail "Freeze-2b JsirEmitter probe" "exit=$LASTEXITCODE $jLine"
    }

    # -----------------------------------------------------------------------
    # 7. Freeze-2c: DCont probe (post-freeze stages 0 mutations + freeze-barrier OK)
    # -----------------------------------------------------------------------
    $dcontPath = Join-Path $tmpDir "dcont_probe.clef"
    $dcontMlir = Join-Path $tmpDir "dcont_probe.mlir"
    [System.IO.File]::WriteAllText($dcontPath, @"
module DContProbe
open Clef.Core.Actors

let advance (h: DContHandle<int,int,int>) (n: int) = DCont.step h n

[<EntryPoint>]
let main (_argv: string array) : int =
    let h = DCont.create 2 (fun () ->
        let a = DCont.yieldCut 1 10
        let b = DCont.yieldCut 2 20
        a + b + 100)
    let s1 = advance h 0
    let s2 = advance h 5
    let s3 = advance h 7
    match s1, s2, s3 with
    | DContSuspended v1, DContSuspended v2, DContCompleted v3 ->
        Console.writeln (Format.int (v1 + v2 + v3))
    | _ -> Console.writeln "unexpected"
    0
"@)
    $outDcont = & $ClefExe compile $dcontPath --emit-ir --analysis --audit-ast-mutations --verify-freeze --no-cache -o $dcontMlir 2>&1 | Out-String
    $dcOk = ($LASTEXITCODE -eq 0)
    foreach ($st in $postStages) {
        if ($outDcont -notmatch "stage=$st astCnt=\d+->\d+ \(\+0\) exCnt=\d+->\d+ \(\+0\) wire\[kind=0 f1=0 f2=0 f3=0 f4=0 f5=0 ty=0 aux=0\] ana\[extent=0 bconf=0\] sym\[fnRet=0 fnFlg=0 fnSigFlg=0 recFld=0 cap=0\]" -or
            $outDcont -notmatch "freeze-barrier: stage=$st OK") {
            $dcOk = $false
        }
    }
    if ($dcOk) {
        Pass "Freeze-2c DCont probe has 0 post-freeze mutations + freeze-barrier OK"
    } else {
        $dLine = ($outDcont -split "`n" | Where-Object { $_ -match "ast-mut-audit|freeze-barrier|error" } | Select-Object -First 5) -join " | "
        Fail "Freeze-2c DCont probe" "exit=$LASTEXITCODE $dLine"
    }

    # -----------------------------------------------------------------------
    # 8. Freeze-2d: --export-bare probe (entry+export AND post-freeze all 0 mutations!)
    # -----------------------------------------------------------------------
    $expPath = Join-Path $tmpDir "exp_probe.clef"
    $expBare = Join-Path $tmpDir "exp_probe.fbare"
    $expMlir = Join-Path $tmpDir "exp_probe.mlir"
    [System.IO.File]::WriteAllText($expPath, @"
module ExpProbe

let addPair (a: int) (b: int) : int = a + b
"@)
    # Build valid FPHG v2 .fbare descriptor exporting `addPair(i64, i64) -> i64`
    $ms = [System.IO.MemoryStream]::new()
    $ms.Write([System.Text.Encoding]::ASCII.GetBytes("FPHG"), 0, 4)
    $ms.Write([byte[]]@(2, 0, 0, 0), 0, 4) # version = 2 (u32 LE)
    $ms.WriteByte(0) # hc = 0
    $ms.WriteByte(0) # sc = 0
    $ms.WriteByte(0) # cbc = 0
    $ms.WriteByte(1) # ec = 1
    $ms.WriteByte(0) # id = 0 (zigzag)
    $ms.WriteByte(0) # mod = ""
    $ms.WriteByte(7) # cName len = 7
    $ms.Write([System.Text.Encoding]::ASCII.GetBytes("addPair"), 0, 7)
    $ms.WriteByte(0) # flags = 0
    $ms.WriteByte(2) # pCnt = 2
    for ($pi = 0; $pi -lt 2; $pi++) {
        $ms.WriteByte(0) # ct = 0 (signed int)
        $ms.WriteByte(6) # aux = 3 (64-bit, zigzag(3)=6)
        $ms.WriteByte(0) # rt = 0 (by value)
        $ms.WriteByte(0) # at = 0
        $ms.WriteByte(0) # et = 0
        $ms.WriteByte(0) # ea = 0
        $ms.WriteByte(0) # nt = 0
        $ms.WriteByte(0) # p8 = 0
        $ms.WriteByte(0) # p9 = 0
        $ms.WriteByte(0) # p10 = 0
    }
    $ms.WriteByte(0) # rc = 0 (signed int)
    $ms.WriteByte(6) # ra = 3 (64-bit, zigzag(3)=6)
    $ms.WriteByte(0) # retExt = 0
    $ms.WriteByte(0) # r4 = 0
    $ms.WriteByte(0) # cac = 0
    $ms.WriteByte(0) # rlt = 0
    $ms.WriteByte(0) # row = 0
    $ms.WriteByte(0) # rro = 0
    $ms.WriteByte(0) # l4 = 0
    $ms.WriteByte(0) # l5 = 0
    $ms.WriteByte(0) # invc = 0
    [System.IO.File]::WriteAllBytes($expBare, $ms.ToArray())
    $ms.Dispose()

    $outExp = & $ClefExe compile $expPath --shared --export-bare $expBare --emit-ir --analysis --audit-ast-mutations --verify-freeze --no-cache -o $expMlir 2>&1 | Out-String
    $expMlirText = if (Test-Path $expMlir) { [System.IO.File]::ReadAllText($expMlir) } else { "" }
    $expOk = ($LASTEXITCODE -eq 0) -and
             ($expMlirText -match "@addPair") -and
             ($outExp -match "stage=entry\+export astCnt=\d+->\d+ \(\+0\) exCnt=\d+->\d+ \(\+0\) wire\[kind=0 f1=0 f2=0 f3=0 f4=0 f5=0 ty=0 aux=0\] ana\[extent=0 bconf=0\] sym\[fnRet=0 fnFlg=0 fnSigFlg=0 recFld=0 cap=0\]")
    foreach ($st in $postStages) {
        if ($outExp -notmatch "stage=$st astCnt=\d+->\d+ \(\+0\) exCnt=\d+->\d+ \(\+0\) wire\[kind=0 f1=0 f2=0 f3=0 f4=0 f5=0 ty=0 aux=0\] ana\[extent=0 bconf=0\] sym\[fnRet=0 fnFlg=0 fnSigFlg=0 recFld=0 cap=0\]" -or
            $outExp -notmatch "freeze-barrier: stage=$st OK") {
            $expOk = $false
        }
    }
    if ($expOk) {
        Pass "Freeze-2d --export-bare probe emits @addPair with 0 entry+export & post-freeze mutations + freeze-barrier OK"
    } else {
        $eLine = ($outExp -split "`n" | Where-Object { $_ -match "ast-mut-audit|freeze-barrier|error|clef compile" } | Select-Object -First 5) -join " | "
        Fail "Freeze-2d --export-bare probe" "exit=$LASTEXITCODE hasExport=$($expMlirText -match '@addPair') $eLine"
    }

    # -----------------------------------------------------------------------
    # 9. ProofKernel Cardinal Sin #9 regression: ccClonePredWithSub on (int Enum)
    # -----------------------------------------------------------------------
    $pkPath = Join-Path $tmpDir "pk_enum_ensure.clef"
    [System.IO.File]::WriteAllText($pkPath, @"
module PkEnumEnsure

type PrimType = | Unknown = 0 | Int = 1
type TypeRange = | TupBase = 8000 | OptBase = 9000
let literal SYM_TUP_CAP = 512

let internEx (x: int) : int =
    ensure fun r -> r = (int PrimType.Unknown) || (r >= (int TypeRange.TupBase) && r < (int TypeRange.OptBase))
    if x >= 0 && x < SYM_TUP_CAP then (int TypeRange.TupBase) + x
    else (int PrimType.Unknown)

let callerWrapper (arity: int) (t0: int) : int =
    ensure fun r -> r = (int PrimType.Unknown) || (r >= (int TypeRange.TupBase) && r < (int TypeRange.OptBase))
    if arity <= 4 then internEx t0
    else (int PrimType.Unknown)

[<EntryPoint>]
let main _ = 0
"@)
    $outPk = & $ClefExe compile $pkPath --check-only --analysis --verify-freeze --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and $outPk -match "check: OK" -and $outPk -match "freeze-barrier: stage=verification OK") {
        Pass "PK-EnumCast callee disjunctive ensure with (int Enum) proves cleanly + freeze-barrier OK"
    } else {
        Fail "PK-EnumCast callee disjunctive ensure" "exit=$LASTEXITCODE $outPk"
    }

    # -----------------------------------------------------------------------
    # 10. A8-DimVec: internDimVec grows unboundedly past old 255 cap AND preserves distinct unit identity (no dimensionless collapse!)
    # -----------------------------------------------------------------------
    $sbDim = [System.Text.StringBuilder]::new()
    [void]$sbDim.AppendLine("module A8DimOverflow")
    [void]$sbDim.AppendLine("measure m0")
    [void]$sbDim.AppendLine("measure m1")
    $dk = 0
    for ($da = 1; $da -le 18; $da++) {
        for ($db = 1; $db -le 16; $db++) {
            [void]$sbDim.AppendLine("let f_$dk (x: int<m0^$da * m1^$db>) : int<m0^$da * m1^$db> = x")
            $dk++
        }
    }
    [void]$sbDim.AppendLine("let badAdd (x: int<m0^18 * m1^16>) (y: int<m0>) : int<m0> = x + y")
    [void]$sbDim.AppendLine("[<EntryPoint>]")
    [void]$sbDim.AppendLine("let main (_argv: string array) : int = 0")
    $dimPath = Join-Path $tmpDir "a8_dim_overflow.clef"
    [System.IO.File]::WriteAllText($dimPath, $sbDim.ToString())
    $outDim = & $ClefExe compile $dimPath --check-only --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and ($outDim -match '"code":"CCS8040"') -and ($outDim -notmatch '"code":"CCS8514"')) {
        Pass "A8-DimVec measure dimension interner grows unboundedly (>255) and preserves distinct unit identity (CCS8040, 0 CCS8514)"
    } else {
        Fail "A8-DimVec unbounded + unit identity" "expected nonzero exit + CCS8040 (0 CCS8514), got exit=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 11. A8-AnonRec: internAnonRecType grows unboundedly (>1000 records, 0 CCS8514)
    # -----------------------------------------------------------------------
    $sbAnon = [System.Text.StringBuilder]::new()
    [void]$sbAnon.AppendLine("module A8AnonRecOverflow")
    for ($ai = 0; $ai -lt 1020; $ai++) {
        [void]$sbAnon.AppendLine("let r_$ai () = {| f_$ai = $ai |}")
    }
    [void]$sbAnon.AppendLine("[<EntryPoint>]")
    [void]$sbAnon.AppendLine("let main (_argv: string array) : int = 0")
    $anonPath = Join-Path $tmpDir "a8_anon_overflow.clef"
    [System.IO.File]::WriteAllText($anonPath, $sbAnon.ToString())
    $outAnon = & $ClefExe compile $anonPath --check-only --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and ($outAnon -notmatch '"code":"CCS8514"')) {
        Pass "A8-AnonRec anonymous record interner grows unboundedly (>1000) with 0 CCS8514"
    } else {
        Fail "A8-AnonRec unbounded (>1000)" "expected exit=0 and 0 CCS8514, got exit=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 12. A8-DeclEnum: DeclEnum grows unboundedly (>256 enums, 0 CCS8514)
    # -----------------------------------------------------------------------
    $sbEnum = [System.Text.StringBuilder]::new()
    [void]$sbEnum.AppendLine("module A8EnumOverflow")
    for ($ei = 0; $ei -lt 265; $ei++) {
        [void]$sbEnum.AppendLine("type E$ei = | A$ei = 0 | B$ei = 1")
    }
    [void]$sbEnum.AppendLine("[<EntryPoint>]")
    [void]$sbEnum.AppendLine("let main (_argv: string array) : int = 0")
    $enumPath = Join-Path $tmpDir "a8_enum_overflow.clef"
    [System.IO.File]::WriteAllText($enumPath, $sbEnum.ToString())
    $outEnum = & $ClefExe compile $enumPath --check-only --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and ($outEnum -notmatch '"code":"CCS8514"')) {
        Pass "A8-DeclEnum enum table grows unboundedly (>256) with 0 CCS8514"
    } else {
        Fail "A8-DeclEnum unbounded (>256)" "expected exit=0 and 0 CCS8514, got exit=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 13. A8-DuCase: DeclDu DuCaseCnt grows unboundedly (>2560 cases, 0 CCS8514)
    # -----------------------------------------------------------------------
    $sbDuC = [System.Text.StringBuilder]::new()
    [void]$sbDuC.AppendLine("module A8DuCaseOverflow")
    for ($di = 0; $di -lt 100; $di++) {
        [void]$sbDuC.Append("type DC$di =")
        for ($ci = 0; $ci -lt 30; $ci++) {
            [void]$sbDuC.Append(" | C_${di}_${ci}")
        }
        [void]$sbDuC.AppendLine()
    }
    [void]$sbDuC.AppendLine("[<EntryPoint>]")
    [void]$sbDuC.AppendLine("let main (_argv: string array) : int = 0")
    $duCPath = Join-Path $tmpDir "a8_ducase_overflow.clef"
    [System.IO.File]::WriteAllText($duCPath, $sbDuC.ToString())
    $outDuC = & $ClefExe compile $duCPath --check-only --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and ($outDuC -notmatch '"code":"CCS8514"')) {
        Pass "A8-DuCase DU case table grows unboundedly (>2560) with 0 CCS8514"
    } else {
        Fail "A8-DuCase unbounded (>2560)" "expected exit=0 and 0 CCS8514, got exit=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 14. A9-Du681Rqa: DeclDu #681 with requireQualifiedAccess grows unboundedly AND preserves RequireQualifiedAccess flag!
    # -----------------------------------------------------------------------
    $sbDu681 = [System.Text.StringBuilder]::new()
    [void]$sbDu681.AppendLine("module A9Du681Rqa")
    for ($di = 0; $di -lt 682; $di++) {
        [void]$sbDu681.AppendLine("type U$di : requireQualifiedAccess = | A$di | B$di")
    }
    [void]$sbDu681.AppendLine("[<EntryPoint>]")
    [void]$sbDu681.AppendLine("let main (_argv: string array) : int =")
    [void]$sbDu681.AppendLine("    let x = A681")
    [void]$sbDu681.AppendLine("    match x with | U681.A681 -> 0 | U681.B681 -> 1")
    $du681Path = Join-Path $tmpDir "a9_du681_rqa.clef"
    [System.IO.File]::WriteAllText($du681Path, $sbDu681.ToString())
    $outDu681 = & $ClefExe compile $du681Path --check-only --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and ($outDu681 -match '"category":"RequireQualifiedAccess"|"code":"CLEF|"code":"CCS0039"') -and ($outDu681 -notmatch '"code":"CCS8514"')) {
        Pass "A9-Du681Rqa DU #681 grows unboundedly (0 CCS8514) and preserves RequireQualifiedAccess flag"
    } else {
        Fail "A9-Du681Rqa unbounded + RQA" "expected nonzero exit + RequireQualifiedAccess (0 CCS8514), got exit=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 15. Freeze-OptOct: Option<View<int>> octet promotion has 0 post-freeze OptBase/MlirFlag mutations
    # -----------------------------------------------------------------------
    $optOctPath = Join-Path $tmpDir "freeze_opt_oct.clef"
    $optOctExe = Join-Path $tmpDir "freeze_opt_oct.exe"
    [System.IO.File]::WriteAllText($optOctPath, @"
module FreezeOptOct

let maybeSlice (arr: int array) (flag: bool) : Option<View<int>> =
    require (arr.Length >= 4)
    require (for i in 0 .. arr.Length - 1 -> 0 <= arr.[i] && arr.[i] <= 255)
    if flag then Some (View.slice 0 2 arr)
    else None

[<EntryPoint>]
let main (_argv: string array) : int =
    let a = [ 10; 20; 30; 40 ]
    match maybeSlice a true with
    | Some v -> Console.writeln (Format.int v.[1]); 0
    | None -> 1
"@)
    $outOptOct = & $ClefExe compile $optOctPath --audit-ast-mutations --verify-freeze --no-cache -o $optOctExe 2>&1 | Out-String
    $optOctOk = ($LASTEXITCODE -eq 0) -and (Test-Path $optOctExe)
    foreach ($st in $postStages) {
        if ($outOptOct -notmatch "freeze-barrier: stage=$st OK") { $optOctOk = $false }
    }
    if ($optOctOk) {
        $optRun = (& $optOctExe 2>&1 | Out-String).Trim()
        if ($optRun -eq "20") {
            Pass "Freeze-OptOct Option<View<int>> octet promotion passes all 4 freeze barriers and outputs 20"
        } else {
            Fail "Freeze-OptOct runtime" "expected '20', got '$optRun'"
        }
    } else {
        $oLine = ($outOptOct -split "`n" | Where-Object { $_ -match "freeze-barrier|error" } | Select-Object -First 4) -join " | "
        Fail "Freeze-OptOct build" "exit=$LASTEXITCODE $oLine"
    }

    # -----------------------------------------------------------------------
    # 16. Freeze-MultiCgu: 3-file project with ConstFlash + octet promotion
    # -----------------------------------------------------------------------
    $cguDir = Join-Path $tmpDir "cgu_proj"
    New-Item -ItemType Directory -Path $cguDir -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $cguDir "M1.clef"), @"
module M1
let flash1 () : int =
    let xs = [ 10; 20; 30; 40 ]
    xs.[0] + xs.[3]
let oct1 (b: int array) : int =
    require (b.Length = 4)
    require (for i in 0 .. 3 -> 0 <= b.[i] && b.[i] <= 255)
    b.[0] + b.[3]
"@)
    [System.IO.File]::WriteAllText((Join-Path $cguDir "M2.clef"), @"
module M2
open M1
let flash2 () : int =
    let ys = [ 100; 200; 300 ]
    ys.[1] + flash1 ()
"@)
    [System.IO.File]::WriteAllText((Join-Path $cguDir "M3.clef"), @"
module M3
open M1
open M2
[<EntryPoint>]
let main (_argv: string array) : int =
    let b = [ 1; 2; 3; 4 ]
    let r = flash2 () + oct1 b
    Console.writeln (Format.int r)
    0
"@)
    [System.IO.File]::WriteAllText((Join-Path $cguDir "CguProj.fidproj"), @"
[package]
name = "CguProj"
version = "0.1.0"

[compilation]
target = "cpu"

[build]
output_kind = "console"
sources = ["M1.clef", "M2.clef", "M3.clef"]
"@)
    $cguExe = Join-Path $tmpDir "cgu_proj.exe"
    $outCgu = & $ClefExe compile (Join-Path $cguDir "CguProj.fidproj") --audit-ast-mutations --verify-freeze --no-cache -o $cguExe 2>&1 | Out-String
    $cguOk = ($LASTEXITCODE -eq 0) -and (Test-Path $cguExe)
    foreach ($st in $postStages) {
        if ($outCgu -notmatch "freeze-barrier: stage=$st OK") { $cguOk = $false }
    }
    if ($cguOk) {
        $cguRun = (& $cguExe 2>&1 | Out-String).Trim()
        if ($cguRun -eq "255") {
            Pass "Freeze-MultiCgu 3-file project passes all 4 freeze barriers and outputs 255"
        } else {
            Fail "Freeze-MultiCgu runtime" "expected '255', got '$cguRun'"
        }
    } else {
        Fail "Freeze-MultiCgu build" "exit=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 17. Freeze-Fpga & Freeze-Gpu: CIRCT and GPU emitters pass all 4 freeze barriers
    # -----------------------------------------------------------------------
    $fpgaPath = Join-Path $tmpDir "freeze_fpga.clef"
    [System.IO.File]::WriteAllText($fpgaPath, @"
module FreezeFpga
let addTwo (a: int) (b: int) : int = (a + b) * 2
[<EntryPoint>]
let main (_argv: string array) : int = 0
"@)
    $outFpga = & $ClefExe compile $fpgaPath --target fpga --emit-ir --audit-ast-mutations --verify-freeze --no-cache -o (Join-Path $tmpDir "freeze_fpga.mlir") 2>&1 | Out-String
    $fpgaOk = ($LASTEXITCODE -eq 0)
    foreach ($st in $postStages) {
        if ($outFpga -notmatch "freeze-barrier: stage=$st OK") { $fpgaOk = $false }
    }
    if ($fpgaOk) {
        Pass "Freeze-Fpga CIRCT emitter passes all 4 freeze barriers with 0 stated mutations"
    } else {
        Fail "Freeze-Fpga" "exit=$LASTEXITCODE"
    }

    $gpuPath = Join-Path $tmpDir "freeze_gpu.clef"
    [System.IO.File]::WriteAllText($gpuPath, @"
module FreezeGpu
let sq (x: int) : int = x * x
[<EntryPoint>]
let main (_argv: string array) : int = sq 6
"@)
    $outGpu = & $ClefExe compile $gpuPath --target gpu --emit-ir --audit-ast-mutations --verify-freeze --no-cache -o (Join-Path $tmpDir "freeze_gpu.mlir") 2>&1 | Out-String
    $gpuOk = ($LASTEXITCODE -eq 0)
    foreach ($st in $postStages) {
        if ($outGpu -notmatch "freeze-barrier: stage=$st OK") { $gpuOk = $false }
    }
    if ($gpuOk) {
        Pass "Freeze-Gpu GPU emitter passes all 4 freeze barriers with 0 stated mutations"
    } else {
        Fail "Freeze-Gpu" "exit=$LASTEXITCODE"
    }

    Write-Host "=== Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue }
}
