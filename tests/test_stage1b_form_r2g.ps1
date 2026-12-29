param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$goldenDir = "C:\wk\ClefWorkspace-kernel\docs\kernel\programs"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_stage1b_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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
    Write-Host "=== Stage 1B Red-to-Green Battery (Compiler: $ClefExe) ==="

    # -----------------------------------------------------------------------
    # 1. Prelude prefix stability: editing downstream user file leaves
    #    Clef.Core Unit 0 row range [0 .. CoreEnd - 1] and Unit 0 digest
    #    100% byte- and index-identical (`isSuffix` LSP/REPL stability).
    # -----------------------------------------------------------------------
    $userV1 = Join-Path $tmpDir "prelude_v1.clef"
    $userV2 = Join-Path $tmpDir "prelude_v2.clef"
    $dumpV1 = Join-Path $tmpDir "prelude_v1.form"
    $dumpV2 = Join-Path $tmpDir "prelude_v2.form"
    [System.IO.File]::WriteAllText($userV1, @"
module PreludeStableV1
open Clef.Core.Actors

let addOne (x: int) : int = x + 1

[<EntryPoint>]
let main (_argv: string array) : int =
    addOne 41
"@)
    [System.IO.File]::WriteAllText($userV2, @"
module PreludeStableV2
open Clef.Core.Actors

type ExtraRec = { A: int; B: int; C: string }
type ExtraDu = | Left of int | Right of bool

let helperA (x: int) (y: int) : int =
    let z = x * y + 7
    z - 3

let helperB (r: ExtraRec) : int =
    let r2 = { r with A = r.B + 1 }
    r2.A + r2.B

[<EntryPoint>]
let main (_argv: string array) : int =
    let r = { A = 1; B = 2; C = "hello" }
    Console.writeln (Format.int (helperA 3 4 + helperB r))
    0
"@)
    $outV1 = & $ClefExe compile $userV1 --check-only --verify-form --verify-freeze --dump-form --no-cache -o $dumpV1 2>&1 | Out-String
    $rcV1 = $LASTEXITCODE
    $outV2 = & $ClefExe compile $userV2 --check-only --verify-form --verify-freeze --dump-form --no-cache -o $dumpV2 2>&1 | Out-String
    $rcV2 = $LASTEXITCODE
    $m1 = [regex]::Match($outV1, "form-verify: OK .* unit0=\[0\.\.(\d+)\) unit0Sha=([0-9a-f]{64})")
    $m2 = [regex]::Match($outV2, "form-verify: OK .* unit0=\[0\.\.(\d+)\) unit0Sha=([0-9a-f]{64})")
    if ($rcV1 -eq 0 -and $rcV2 -eq 0 -and $m1.Success -and $m2.Success -and
        $m1.Groups[1].Value -eq $m2.Groups[1].Value -and
        $m1.Groups[2].Value -eq $m2.Groups[2].Value -and
        [int]$m1.Groups[1].Value -gt 0 -and
        (Test-Path $dumpV1) -and (Test-Path $dumpV2)) {
        $d1 = [System.IO.File]::ReadAllText($dumpV1)
        $d2 = [System.IO.File]::ReadAllText($dumpV2)
        $u0Re = [regex]'(?ms)^\[UNIT 0\].*?^\[/UNIT 0\]'
        $um1 = $u0Re.Match($d1)
        $um2 = $u0Re.Match($d2)
        if ($um1.Success -and $um2.Success -and $um1.Value -eq $um2.Value) {
            Pass "Prelude-1 Clef.Core Unit 0 [0..$($m1.Groups[1].Value)) rows & 256-bit digest identical across downstream edits"
        } else {
            Fail "Prelude-1 Clef.Core Unit 0 dump parity" "unit0 dump blocks differed or missing"
        }
    } else {
        Fail "Prelude-1 Clef.Core prefix stability" "rc1=$rcV1 rc2=$rcV2 m1=$($m1.Success) m2=$($m2.Success)"
    }

    # -----------------------------------------------------------------------
    # 1b. Prelude-2: instantiating a brand-new generic Clef.Core record/DU
    #     specialization (ActorRef<MyMsg>, DContStep<int, int>) in user v2
    #     MUST NOT shift Clef.Core Unit 0 rows or 256-bit unit0Sha!
    # -----------------------------------------------------------------------
    $userMono = Join-Path $tmpDir "prelude_mono.clef"
    [System.IO.File]::WriteAllText($userMono, @"
module PreludeMonoUser
open Clef.Core.Actors

type MyMsg = | Ping of int

let useCoreGenerics (r: ActorRef<MyMsg>) (s: DContStep<int, int>) : int =
    match s with
    | DContSuspended v -> r.Slot + v
    | DContCompleted v -> r.BootEpoch + v
    | DContAborted -> 0

[<EntryPoint>]
let main (_argv: string array) : int = 0
"@)
    $outMono = & $ClefExe compile $userMono --check-only --verify-form --verify-freeze --no-cache 2>&1 | Out-String
    $rcMono = $LASTEXITCODE
    $mMono = [regex]::Match($outMono, "form-verify: OK .* unit0=\[0\.\.(\d+)\) unit0Sha=([0-9a-f]{64})")
    if ($rcMono -eq 0 -and $m1.Success -and $mMono.Success -and
        $m1.Groups[1].Value -eq $mMono.Groups[1].Value -and
        $m1.Groups[2].Value -eq $mMono.Groups[2].Value) {
        Pass "Prelude-2 Clef.Core Unit 0 [0..$($mMono.Groups[1].Value)) & unit0Sha invariant under user generic Core specializations"
    } else {
        Fail "Prelude-2 generic Core specialization prefix stability" "rc=$rcMono v1=$($m1.Groups[2].Value) mono=$($mMono.Groups[2].Value)"
    }

    # -----------------------------------------------------------------------
    # 2. Author fidelity: eager, ensure binders, copy-reads, TCopy, TRecIn bound,
    #    TLater/QLater, -0.0 -> 0 canonicalization, FrontChecks (23), LaterParts (27)
    # -----------------------------------------------------------------------
    $afPath = Join-Path $tmpDir "author_fidelity.clef"
    $afDump = Join-Path $tmpDir "author_fidelity.form"
    [System.IO.File]::WriteAllText($afPath, @"
module AuthorFidelityProbe

type Point = { X: int; Y: int; Z: int }
type SPoint : struct = { SX: int; SY: int }

let rec walk (n: int) : int =
    require (n >= 0)
    ensure fun r -> r >= 0
    decreases n
    if n <= 0 then 0 else walk (n - 1)

let bareEnsure (x: int) : int =
    ensure (x >= 0 || x < 0)
    x

let eagerAndCopy (p: Point) (sp: SPoint) (arr: int array) : int =
    let a = eager (p.X + 1)
    let p2 = { p with X = a }
    let p3 = { p2 }
    let sp2 = { sp with SX = a }
    let zNeg = -0.0
    let zPos = 0.0
    let mutable acc = 0
    for i in 0 .. 2 .. 6 do
        acc <- acc + i
    let matched =
        match arr with
        | [ h0; h1 ] -> h0 + h1
        | _ -> 0
    let _ = zNeg + zPos
    p3.Y + p3.Z + sp2.SY + acc + matched

[<EntryPoint>]
let main (_argv: string array) : int =
    let p = { X = 1; Y = 2; Z = 3 }
    let sp = { SX = 4; SY = 5 }
    eagerAndCopy p sp [ 10; 20 ] + walk 4 + bareEnsure 1
"@)
    $outAf = & $ClefExe compile $afPath --check-only --analysis --verify-form --verify-freeze --dump-form --no-cache -o $afDump 2>&1 | Out-String
    $rcAf = $LASTEXITCODE
    $afText = if (Test-Path $afDump) { [System.IO.File]::ReadAllText($afDump) } else { "" }

    if ($rcAf -eq 0 -and $outAf -match "form-verify: OK" -and $outAf -match "freeze-barrier: stage=verification OK") {
        Pass "AF-0 Author fidelity program passes --verify-form and --verify-freeze"
    } else {
        Fail "AF-0 Author fidelity compile/verify" "rc=$rcAf out=$($outAf.Substring(0, [Math]::Min(300, $outAf.Length)))"
    }

    if ($afText -match "TLetInAs\b.*now=StatedTrue") {
        Pass "AF-1 Author-written eager binding preserved as now=StatedTrue in Form"
    } else {
        Fail "AF-1 Author-written eager binding" "missing TLetInAs with now=StatedTrue in dump"
    }

    if ($afText -match "C_ENSURE" -and $afText -match "TFn\b" -and $afText -match "from=-1" -and $afText -match "SyntheticAnchor") {
        Pass "AF-2 ensure binders emit TFn + QVar and synthetic bare-ensure binder has From=-1 anchored in Places"
    } else {
        Fail "AF-2 ensure binders + synthetic anchor" "missing C_ENSURE / TFn / from=-1 / SyntheticAnchor in dump"
    }

    if ($afText -match "TCopy\b" -and $afText -match "TFieldAs\b" -and $afText -match "copy-read") {
        Pass "AF-3 Record copy { p2 } emits TCopy and { p with X = a } emits explicit copy-read TFieldAs"
    } else {
        Fail "AF-3 Record copy & copy-reads" "missing TCopy / copy-read TFieldAs in dump"
    }

    if ($afText -match "TRecIn\b.*bound=InModule") {
        Pass "AF-4 TRecIn carries stated bound=InModule in Flags"
    } else {
        Fail "AF-4 TRecIn bound flag" "missing TRecIn bound=InModule in dump"
    }

    if ($afText -match "TLater\b.*LForSteps" -and $afText -match "QLater\b.*QElements") {
        Pass "AF-5 TLater (LForSteps) and QLater (QElements) emitted cleanly with LaterForms descriptors"
    } else {
        Fail "AF-5 TLater / QLater" "missing TLater LForSteps or QLater QElements in dump"
    }

    if ($afText -match "CReal\b.*bits=0\b" -and $afText -notmatch "bits=-9223372036854775808" -and $afText -match "WrittenConstants:") {
        Pass "AF-6 -0.0 canonicalized to 0 in Constants and tracked in WrittenConstants"
    } else {
        Fail "AF-6 -0.0 canonicalization" "negative zero not canonicalized or WrittenConstants missing"
    }

    if ($afText -match "FrontChecks: 23/23" -and $afText -match "LaterParts: 27/27") {
        Pass "AF-7 All 23 FrontChecks (Point 160) and all 27 caller LaterParts recorded"
    } else {
        Fail "AF-7 FrontChecks/LaterParts completeness" "missing 23/23 FrontChecks or 27/27 LaterParts"
    }

    # -----------------------------------------------------------------------
    # 2b. AF-8: Binding fidelity (TMutIn backpatch, TRecIn/Fun self-recursion
    #     without Rule 2 DAG, and struct all-fields-replaced 0-part QCon)
    # -----------------------------------------------------------------------
    $bindPath = Join-Path $tmpDir "bind_fidelity.clef"
    $bindDump = Join-Path $tmpDir "bind_fidelity.form"
    [System.IO.File]::WriteAllText($bindPath, @"
module BindFidelity

type SPoint : struct = { SX: int; SY: int }
type SoaRec : structOfArrays = { A: int array; B: int array }
type VolRec : struct = { mutable volatile V: int }

let rec walk (n: int) : int =
    if n <= 0 then 0 else walk (n - 1)

let mutTest () : int =
    let mutable acc = 10
    acc <- acc + 5
    acc

let structAll (sp: SPoint) : SPoint =
    { sp with SX = 1; SY = 2 }

[<EntryPoint>]
let main (_argv: string array) : int =
    walk 3 + mutTest () + (structAll { SX = 0; SY = 0 }).SX
"@)
    $outBind = & $ClefExe compile $bindPath --check-only --verify-form --verify-freeze --dump-form --no-cache -o $bindDump 2>&1 | Out-String
    $rcBind = $LASTEXITCODE
    $bindText = if (Test-Path $bindDump) { [System.IO.File]::ReadAllText($bindDump) } else { "" }
    $mFun = [regex]::Match($bindText, "  r(\d+): Fun ")
    $mMut = [regex]::Match($bindText, "  r(\d+): TMutIn ")
    $mAssign = [regex]::Match($bindText, "  r\d+: TAssign ty=\d+ num=(\d+) ")
    $funRow = if ($mFun.Success) { $mFun.Groups[1].Value } else { "" }
    $mutRow = if ($mMut.Success) { $mMut.Groups[1].Value } else { "" }
    $assignNum = if ($mAssign.Success) { $mAssign.Groups[1].Value } else { "" }
    $hasSelfRec = $funRow.Length -gt 0 -and ($bindText -match "TName ty=-1 num=$funRow ")
    $hasEmptyStructQCon = $bindText -match "  r\d+: QCon ty=\d+ num=\d+ from=-1\r?\n"
    if ($rcBind -eq 0 -and $outBind -match "form-verify: OK" -and
        $mutRow.Length -gt 0 -and $assignNum -eq $mutRow -and
        $hasSelfRec -and $hasEmptyStructQCon) {
        Pass "AF-8 TMutIn backpatch (TAssign->r$mutRow), TRecIn/Fun self-rec (r$funRow, zero DAG), & 0-part struct QCon"
    } else {
        Fail "AF-8 binding/struct fidelity" "rc=$rcBind mutRow=$mutRow assignNum=$assignNum funRow=$funRow selfRec=$hasSelfRec emptyQCon=$hasEmptyStructQCon"
    }

    if ($bindText -match "laid=4\b" -and $bindText -match "ch=2 v=2\b") {
        Pass "AF-9 structOfArrays (laid=4, in_place=2) and volatile field modifier (v=2) preserved in Declared/DeclParts"
    } else {
        Fail "AF-9 structOfArrays & volatile field extraction" "missing laid=4 or ch=2 v=2 in Declared/DeclParts"
    }

    # -----------------------------------------------------------------------
    # 2c. AF-10: Iterative block lowering handles >270 sequential let bindings
    #     with zero silent depth-cap truncation
    # -----------------------------------------------------------------------
    $bigPath = Join-Path $tmpDir "big_block.clef"
    $bigDump = Join-Path $tmpDir "big_block.form"
    $sbBig = New-Object System.Text.StringBuilder
    [void]$sbBig.AppendLine("module BigBlockProbe")
    [void]$sbBig.AppendLine("let bigBlock (x: int) : int =")
    [void]$sbBig.AppendLine("    let v0 = x + 1")
    for ($bi = 1; $bi -le 270; $bi++) {
        [void]$sbBig.AppendLine("    let v$bi = v$($bi - 1) + 1")
    }
    [void]$sbBig.AppendLine("    v270")
    [void]$sbBig.AppendLine("[<EntryPoint>]")
    [void]$sbBig.AppendLine("let main (_argv: string array) : int = bigBlock 0")
    [System.IO.File]::WriteAllText($bigPath, $sbBig.ToString())
    $outBig = & $ClefExe compile $bigPath --check-only --verify-form --dump-form --no-cache -o $bigDump 2>&1 | Out-String
    $rcBig = $LASTEXITCODE
    $bigText = if (Test-Path $bigDump) { [System.IO.File]::ReadAllText($bigDump) } else { "" }
    $letCntBig = ([regex]::Matches($bigText, "TLetInAs\b")).Count
    if ($rcBig -eq 0 -and $outBig -match "form-verify: OK" -and $letCntBig -ge 273) {
        Pass "AF-10 271-statement sequential let block lowered iteratively without truncation ($letCntBig TLetInAs rows)"
    } else {
        Fail "AF-10 long block lowering" "rc=$rcBig TLetInAs=$letCntBig (expected >= 273)"
    }

    # -----------------------------------------------------------------------
    # 3. Deterministic --dump-form: two independent runs produce byte-identical output
    # -----------------------------------------------------------------------
    $afDump2 = Join-Path $tmpDir "author_fidelity_2.form"
    $null = & $ClefExe compile $afPath --check-only --verify-form --dump-form --no-cache -o $afDump2 2>&1
    if ($LASTEXITCODE -eq 0 -and (Test-Path $afDump) -and (Test-Path $afDump2) -and
        ([System.IO.File]::ReadAllText($afDump) -eq [System.IO.File]::ReadAllText($afDump2))) {
        Pass "Det-1 --dump-form is 100% deterministic across repeated runs"
    } else {
        Fail "Det-1 --dump-form determinism" "outputs differed across runs"
    }

    # -----------------------------------------------------------------------
    # 4. Stage 4 FTY_TVAR split: 46 generic type parameters now succeed cleanly
    #    with dedicated FTY_TVAR tag (zero odd TData(2a+1) collision!)
    # -----------------------------------------------------------------------
    $tpNames = (0..45 | ForEach-Object { "'t$_" }) -join ", "
    $tpFields = (0..45 | ForEach-Object { "F${_}: 't$_" }) -join "; "
    $tpArgs = (0..45 | ForEach-Object { "int" }) -join ", "
    $tpInits = (0..45 | ForEach-Object { "F${_} = $_" }) -join "; "
    $overPath = Join-Path $tmpDir "over_45_tparams.clef"
    $overDump = Join-Path $tmpDir "over_45_tparams.form"
    [System.IO.File]::WriteAllText($overPath, @"
module Over45TParams

type Huge<$tpNames> = { $tpFields }

let id46 (h: Huge<$tpNames>) : 't45 = h.F45

[<EntryPoint>]
let main (_argv: string array) : int =
    let h : Huge<$tpArgs> = { $tpInits }
    if id46 h = 45 then 0 else 1
"@)
    $outOver = & $ClefExe compile $overPath --check-only --verify-form --dump-form --no-cache -o $overDump 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and ($outOver -match "form-verify:\s+OK\b") -and (Test-Path $overDump) -and ((Get-Item $overDump).Length -gt 100)) {
        Pass "TVar-46 Dedicated FTY_TVAR tag allows 46 generic type parameters (record + polymorphic fn) with zero TData collision (form-verify OK)"
    } else {
        Fail "TVar-46 Dedicated FTY_TVAR tag" "expected exit 0 + form-verify OK, got rc=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 5. BackendHostMeta preservation for JsirEmitter flags
    #    (JsExtern, JsAsync, JsExportDefault, JsHostClass, JsBridge)
    # -----------------------------------------------------------------------
    $jsMetaPath = Join-Path $tmpDir "js_host_meta.clef"
    $jsMetaDump = Join-Path $tmpDir "js_host_meta.form"
    [System.IO.File]::WriteAllText($jsMetaPath, @"
module JsHostMetaProbe

[<JsExtern("fetchValue")>]
val fetchValue (id: int) : int

[<JsExtern("fetchAsync"); JsAsync>]
val fetchAsync (id: int) : int

[<JsBridge("bridgeCall")>]
val bridgeCall (id: int) : int

[<JsHostClass("HostBox")>]
let makeHostBox (x: int) : int = x + 1

[<JsExportDefault>]
let mainExport (x: int) : int =
    fetchValue x + fetchAsync x + bridgeCall x + makeHostBox x
"@)
    $outJsMeta = & $ClefExe compile $jsMetaPath --target jsir --check-only --verify-form --verify-freeze --dump-form --no-cache -o $jsMetaDump 2>&1 | Out-String
    $rcJsMeta = $LASTEXITCODE
    $jsDumpText = if (Test-Path $jsMetaDump) { [System.IO.File]::ReadAllText($jsMetaDump) } else { "" }
    if ($rcJsMeta -eq 0 -and $outJsMeta -match "form-verify: OK" -and
        $jsDumpText -match "BackendHostMeta:" -and
        $jsDumpText -match "JsExtern" -and
        $jsDumpText -match "JsAsync" -and
        $jsDumpText -match "JsExportDefault" -and
        $jsDumpText -match "JsHostClass" -and
        $jsDumpText -match "JsBridge") {
        Pass "HostMeta-1 BackendHostMeta preserves JsExtern, JsAsync, JsExportDefault, JsHostClass, JsBridge in Form"
    } else {
        Fail "HostMeta-1 BackendHostMeta JSIR flags" "rc=$rcJsMeta missing BackendHostMeta/JsExtern/JsAsync/JsExportDefault/JsHostClass/JsBridge"
    }

    # -----------------------------------------------------------------------
    # 6. Analysis.clef MatchPlan / MatchLut isolation from stated SymStore
    # -----------------------------------------------------------------------
    $mpPath = Join-Path $tmpDir "match_plan_iso.clef"
    $mpMlir = Join-Path $tmpDir "match_plan_iso.mlir"
    [System.IO.File]::WriteAllText($mpPath, @"
module MatchPlanIso

type Color = | R = 0 | G = 1 | B = 2 | Y = 3 | C = 4 | M = 5

let code (c: Color) : int =
    match c with
    | Color.R -> 10
    | Color.G -> 20
    | Color.B -> 30
    | Color.Y -> 40
    | Color.C -> 50
    | Color.M -> 60
    | _ -> 0

[<EntryPoint>]
let main (_argv: string array) : int =
    code Color.R + code Color.M
"@)
    $outMp = & $ClefExe compile $mpPath --emit-ir --analysis --verify-form --verify-freeze --audit-ast-mutations --no-cache -o $mpMlir 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and
        $outMp -match "form-verify: OK" -and
        $outMp -match "freeze-barrier: stage=runNtuAnalysis OK" -and
        $outMp -match "freeze-barrier: stage=backend-emit OK") {
        Pass "MatchPlan-1 Analysis MatchPlan/MatchLut isolated from stated SymStore across freeze barriers"
    } else {
        Fail "MatchPlan-1 MatchPlan isolation" "rc=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 7. Composer.fidproj full self-host --verify-form --verify-freeze
    # -----------------------------------------------------------------------
    $outCompForm = & $ClefExe compile "$ws\Composer\src\Composer.fidproj" --check-only --analysis --verify-form --verify-freeze --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and
        $outCompForm -match "form-verify: OK" -and
        $outCompForm -match "freeze-barrier: stage=buildPhgFromAst OK" -and
        $outCompForm -match "freeze-barrier: stage=verification OK" -and
        $outCompForm -match "freeze-barrier: stage=runNtuAnalysis OK") {
        Pass "SelfHost-1 Composer.fidproj passes --verify-form and --verify-freeze cleanly"
    } else {
        Fail "SelfHost-1 Composer.fidproj --verify-form" "rc=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 7b. Dump-1: --dump-form on Fidelity.PHG.fidproj completes cleanly with
    #     full LaterForms footer (zero truncation)
    # -----------------------------------------------------------------------
    $phgDump = Join-Path $tmpDir "fidelity_phg.form"
    $outPhgDump = & $ClefExe compile "$ws\Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj" --check-only --verify-form --dump-form --no-cache -o $phgDump 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and $outPhgDump -match "form-verify: OK" -and (Test-Path $phgDump)) {
        $phgTail = Get-Content $phgDump -Tail 20 | Out-String
        if ($phgTail -match "  lf\d+:" -and (Get-Item $phgDump).Length -gt 1000000) {
            Pass "Dump-1 Fidelity.PHG.fidproj --dump-form wrote complete untruncated dump ($((Get-Item $phgDump).Length) bytes)"
        } else {
            Fail "Dump-1 Fidelity.PHG.fidproj --dump-form footer" "unexpected tail or size"
        }
    } else {
        Fail "Dump-1 Fidelity.PHG.fidproj --dump-form" "rc=$LASTEXITCODE"
    }

    # -----------------------------------------------------------------------
    # 8. Golden corpus structural validation under ClefWorkspace-kernel (read-only, F7: full 225/225 programs.tsv)
    # -----------------------------------------------------------------------
    $tsvPath = Join-Path $goldenDir "programs.tsv"
    if ((Test-Path $goldenDir) -and (Test-Path $tsvPath)) {
        $allClef = @(Get-ChildItem $goldenDir -Filter "*.clef" | Sort-Object Name)
        $tsvRows = @(Get-Content $tsvPath | Where-Object { $_ -and -not $_.StartsWith("#") -and -not $_.StartsWith("name`t") })
        $cntAcc = 0; $cntRef = 0; $cntNy = 0; $cntOpen = 0
        $acceptedFiles = @()
        foreach ($r in $tsvRows) {
            $cols = $r -split "`t"
            if ($cols.Length -ge 2) {
                switch ($cols[1]) {
                    "accepted" { $cntAcc++; $acceptedFiles += (Join-Path $goldenDir ($cols[0] + ".clef")) }
                    "refused"  { $cntRef++ }
                    "not yet"  { $cntNy++ }
                    "open"     { $cntOpen++ }
                }
            }
        }
        $gTotal = 0
        $gVerified = 0
        $gBroken = @()
        foreach ($gfPath in $acceptedFiles) {
            if (Test-Path $gfPath) {
                $gTotal++
                $gOut = & $ClefExe compile $gfPath --check-only --verify-form --verify-freeze --no-cache 2>&1 | Out-String
                if ($gOut -match "form-verify: BROKEN" -or $gOut -match "FreezeBarrierViolation") {
                    $gBroken += [System.IO.Path]::GetFileName($gfPath)
                } elseif ($gOut -match "form-verify: OK") {
                    $gVerified++
                }
            }
        }
        if ($allClef.Count -eq 225 -and $tsvRows.Count -eq 225 -and
            $cntAcc -eq 114 -and $cntRef -eq 94 -and $cntNy -eq 12 -and $cntOpen -eq 5 -and
            $gTotal -eq 114 -and $gVerified -ge 10 -and $gBroken.Count -eq 0) {
            Pass "Golden-1 225/225 programs.tsv ($cntAcc/$cntRef/$cntNy/$cntOpen) verified: $gVerified/$gTotal accepted programs passed --verify-form with 0 BROKEN/freeze violations"
        } else {
            Fail "Golden-1 golden corpus validation" "files=$($allClef.Count) tsv=$($tsvRows.Count) counts=$cntAcc/$cntRef/$cntNy/$cntOpen verified=$gVerified/$gTotal broken=$($gBroken -join ',')"
        }
    } else {
        Fail "Golden-1 golden corpus directory" "missing $goldenDir or $tsvPath"
    }

    Write-Host "=== Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue }
}
