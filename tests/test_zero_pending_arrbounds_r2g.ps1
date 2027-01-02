param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)
$ErrorActionPreference = "Continue"

$tmpDir = Join-Path (Join-Path $PSScriptRoot "../.artifacts") ("clef_arrbounds_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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

function Run-Check([string]$fileName, [string]$code, [string[]]$extraArgs = @()) {
    $path = Join-Path $tmpDir $fileName
    [System.IO.File]::WriteAllText($path, $code)
    $argsList = @("compile", $path, "--check-only", "--analysis", "--no-cache") + $extraArgs
    $out = (& $ClefExe @argsList 2>&1 | Out-String)
    $rc = $LASTEXITCODE
    $pend = -1
    $viol = -1
    $disch = -1
    $total = -1
    $pendArr = -1
    if ($out -match "obligations:\s*(\d+)/(\d+)\s+discharged\s+\((\d+)\s+violated,\s*(\d+)\s+pending\)") {
        $disch = [int]$Matches[1]
        $total = [int]$Matches[2]
        $viol = [int]$Matches[3]
        $pend = [int]$Matches[4]
    } elseif ($out -match "obligations:\s*(\d+)/(\d+)\s+discharged") {
        $disch = [int]$Matches[1]
        $total = [int]$Matches[2]
        if ($disch -eq $total) {
            $viol = 0
            $pend = 0
        }
    }
    if ($out -match "totalPending=(\d+)") {
        $pend = [int]$Matches[1]
        if ($viol -lt 0 -and $total -ge 0 -and $disch -ge 0) {
            $viol = $total - $disch - $pend
        }
    }
    if ($out -match "pending-arrbounds:\s*total=\d+\s+discharged=\d+\s+pending=(\d+)") { $pendArr = [int]$Matches[1] } elseif ($out -match "pendingByKind=\[[^\]]*ArrBounds:(\d+)") {
        $pendArr = [int]$Matches[1]
    } elseif ($pend -eq 0) {
        $pendArr = 0
    }
    return [pscustomobject]@{
        ExitCode = $rc
        Pending = $pend
        Violated = $viol
        Discharged = $disch
        Total = $total
        PendingArrBounds = $pendArr
        Output = $out
        ShadowOk = ($out -match "shadow-kernel:\s+OK\b.*diffs=0\b" -and $out -match "rejectedCerts=0\b" -and $out -match "emittedDiffs=0\b")
    }
}

function Test-HasDiagAt([object]$res, [string]$diagRegex, [string]$fileName, [int]$lineNum) {
    $escaped = [regex]::Escape($fileName)
    return ($res.ExitCode -ne 0) -and ($res.Output -match $diagRegex) -and ($res.Output -match "$escaped`:$lineNum`:")
}

function Test-ExactPendingSite([object]$res, [string]$fnName, [int]$expectedArrPending) {
    $escapedFn = [regex]::Escape($fnName)
    return ($res.ExitCode -eq 0) -and ($res.Violated -eq 0) -and ($res.Pending -eq $expectedArrPending) -and ($res.PendingArrBounds -eq $expectedArrPending) -and ($res.Output -match "::\s+$escapedFn\b")
}

try {
    Write-Host "=== Gap 2 Phase B (General ArrBounds Solver Inference B1/B2/B3 + Soundness) R2G Battery ==="
    Write-Host "Compiler: $ClefExe"

    # -----------------------------------------------------------------------
    # POSITIVE 1 (B1): Immutable .Length & record-field .Length Or-guard survive writes & calls (symbolic!)
    # -----------------------------------------------------------------------
    $r1 = Run-Check "pos_b1_imm_len_guard.clef" @"
module PosB1ImmLenGuard

type AstLike = { Kind: int array; Data: int array }

let bumpWrite (b: int array) (x: int) : unit =
    require (b.Length > 0)
    b.[0] <- x + 1

let testDirectGuard (a: int array) (b: int array) (i: int) : int =
    require (b.Length > 0)
    if i < 0 || i >= a.Length then 0
    else
        b.[0] <- i + 1
        bumpWrite b i
        a.[i]

let testRecFieldGuard (ast: AstLike) (b: int array) (i: int) : int =
    require (b.Length > 0)
    if i < 0 || i >= ast.Kind.Length then 0
    else
        b.[0] <- i + 1
        bumpWrite b i
        ast.Kind.[i]

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length > 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let a : int array = Array.zeroCreate n
    let b : int array = Array.zeroCreate 2
    let ast : AstLike = { Kind = a; Data = b }
    testDirectGuard a b argv.Length + testRecFieldGuard ast b argv.Length
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r1.ExitCode -eq 0 -and $r1.Pending -eq 0 -and $r1.ShadowOk) {
        Pass "B1-1 Immutable a.Length and ast.Kind.Length Or-guards survive writes + calls (0 pending, shadow OK)"
    } else {
        Fail "B1-1 Immutable .Length Or-guards survive writes" "rc=$($r1.ExitCode) pend=$($r1.Pending) shadow=$($r1.ShadowOk) out=$($r1.Output.Substring(0, [Math]::Min(400, $r1.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 2 (B1): Pure affine `let pos = i * 4 + 2` survives element writes & discharges arr.[pos]
    # -----------------------------------------------------------------------
    $r2 = Run-Check "pos_b1_affine_def.clef" @"
module PosB1AffineDef

let testAffineSurvivesWrite (arr: int array) (scratch: int array) (i: int) : int =
    require (0 <= i && i <= 10000 && i * 4 + 3 < arr.Length && scratch.Length >= 2)
    let pos = i * 4 + 2
    scratch.[0] <- 7
    scratch.[1] <- 9
    let mutable k = 0
    while k < 1 do
        invariant (0 <= k && k <= 1)
        decreases (1 - k)
        scratch.[k] <- k + 1
        k <- k + 1
    arr.[pos]

[<EntryPoint>]
let main (argv: string array) : int =
    let idx = if argv.Length >= 0 && argv.Length <= 100 then argv.Length else 0
    let a : int array = Array.zeroCreate 500
    let s : int array = Array.zeroCreate 4
    testAffineSurvivesWrite a s idx
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r2.ExitCode -eq 0 -and $r2.Pending -eq 0 -and $r2.ShadowOk) {
        Pass "B1-2 Pure affine let pos = i * 4 + 2 survives array writes & unrelated loop updates (0 pending, shadow OK)"
    } else {
        Fail "B1-2 Pure affine let survives writes" "rc=$($r2.ExitCode) pend=$($r2.Pending) shadow=$($r2.ShadowOk) out=$($r2.Output.Substring(0, [Math]::Min(400, $r2.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 2b (B1): Deferred Or-clause over immutable ast.Kind.Length survives array write (feScalarClause!)
    # -----------------------------------------------------------------------
    $r2b = Run-Check "pos_b1_deferred_or_rec_len.clef" @"
module PosB1DeferredOrRecLen

type AstMini = { Kind: int array; Scratch: int array }

let testDeferredOrSurvivesWrite (ast: AstMini) (flag: int) (i: int) : int =
    require (ast.Scratch.Length >= 2 && i >= 0 && (flag = 0 || i < ast.Kind.Length))
    ast.Scratch.[0] <- 42
    if flag <> 0 then ast.Kind.[i] else 0

[<EntryPoint>]
let main (argv: string array) : int =
    let idx = if argv.Length >= 0 && argv.Length < 1000 then argv.Length else 0
    let ast : AstMini = { Kind = Array.zeroCreate (idx + 4); Scratch = Array.zeroCreate 2 }
    testDeferredOrSurvivesWrite ast 1 idx
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r2b.ExitCode -eq 0 -and $r2b.Pending -eq 0 -and $r2b.ShadowOk) {
        Pass "B1-3 Deferred Or-clause over immutable ast.Kind.Length survives array writes via feScalarClause (0 pending, shadow OK)"
    } else {
        Fail "B1-3 Deferred Or-clause over ast.Kind.Length" "rc=$($r2b.ExitCode) pend=$($r2b.Pending) shadow=$($r2b.ShadowOk) out=$($r2b.Output.Substring(0, [Math]::Min(400, $r2b.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 3 (B2): Heap SoA record with type invariant (equal + delta +1 + fixed-len)
    # -----------------------------------------------------------------------
    $r3 = Run-Check "pos_b2_heap_soa_inv.clef" @"
module PosB2HeapSoaInv

type HeapSoA =
    { A: int array
      B: int array
      C: int array
      Meta: int array }
    invariant (B.Length = A.Length && C.Length = A.Length + 1 && Meta.Length = 4)

let readSiblings (r: HeapSoA) (i: int) : int =
    if i < 0 || i >= r.A.Length then 0
    else
        r.B.[i] + r.C.[i + 1] + r.Meta.[2]

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 5 else 5
    let r : HeapSoA =
        { A = Array.zeroCreate n
          B = Array.zeroCreate n
          C = Array.zeroCreate (n + 1)
          Meta = Array.zeroCreate 4 }
    readSiblings r argv.Length
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r3.ExitCode -eq 0 -and $r3.Pending -eq 0 -and $r3.ShadowOk) {
        Pass "B2-1 Heap SoA record type invariant (B=A, C=A+1, Meta=4) lazily discharges sibling + fixed accesses (0 pending, shadow OK)"
    } else {
        Fail "B2-1 Heap SoA record type invariant" "rc=$($r3.ExitCode) pend=$($r3.Pending) shadow=$($r3.ShadowOk) out=$($r3.Output.Substring(0, [Math]::Min(400, $r3.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 3b (B2): Lazy-invariant heap SoA record clamping if-join (if n <= 0 then 0 elif n <= r.A.Length then n else r.A.Length)
    # -----------------------------------------------------------------------
    $r3b = Run-Check "pos_b2_lazy_clamp_join.clef" @"
module PosB2LazyClampJoin

let literal HDR_LEN = 7

type LazySoA =
    { A: int array
      B: int array
      C: int array
      Hdr: int array }
    invariant (B.Length = A.Length && C.Length = A.Length && Hdr.Length = HDR_LEN)

let copySlice (srcCb: LazySoA) (dstCb: LazySoA) (s0: int) (s1: int) : int =
    let rawCnt = srcCb.Hdr.[0]
    let lim = if rawCnt <= 0 then 0 elif rawCnt <= srcCb.A.Length then rawCnt else srcCb.A.Length
    if s0 < 0 || s1 < s0 || s1 > lim then -1
    else
        let mutable k = s0
        while k < s1 do
            invariant (s0 <= k && k <= s1)
            decreases (s1 - k)
            let v0 = srcCb.A.[k]
            let v1 = srcCb.B.[k]
            let dstI = dstCb.Hdr.[0]
            if dstI >= 0 && dstI < dstCb.A.Length then
                dstCb.A.[dstI] <- v0
                dstCb.B.[dstI] <- v1
                dstCb.C.[dstI] <- srcCb.C.[k]
            k <- k + 1
        0

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let r : LazySoA =
        { A = Array.zeroCreate n
          B = Array.zeroCreate n
          C = Array.zeroCreate n
          Hdr = Array.zeroCreate HDR_LEN }
    copySlice r r 0 n
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r3b.ExitCode -eq 0 -and $r3b.Pending -eq 0 -and $r3b.ShadowOk) {
        Pass "B2-2 Lazy-invariant clamping if-join (lim <= srcCb.A.Length) discharges all sibling reads & writes (0 pending, shadow OK)"
    } else {
        Fail "B2-2 Lazy-invariant clamping if-join" "rc=$($r3b.ExitCode) pend=$($r3b.Pending) shadow=$($r3b.ShadowOk) out=$($r3b.Output.Substring(0, [Math]::Min(400, $r3b.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 4 (B3-Houdini): while loop with match + explicit invariant on one var synthesizes unannotated counter
    # -----------------------------------------------------------------------
    $r4 = Run-Check "pos_b3_houdini_match_partial.clef" @"
module PosB3HoudiniMatch

type Tag =
    | Zero = 0
    | One = 1
    | Two = 2

type RecBuf = { A: int array }

let sumWithMatch (r: RecBuf) (t: Tag) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < r.A.Length do
        invariant (acc >= 0)
        let v =
            match t with
            | Tag.Zero -> r.A.[i]
            | Tag.One -> r.A.[i]
            | _ -> 0
        if v >= 0 && acc < 1000000 then acc <- acc + 1
        i <- i + 1
    acc

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let r : RecBuf = { A = Array.zeroCreate n }
    sumWithMatch r Tag.One
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r4.ExitCode -eq 0 -and $r4.Pending -eq 0 -and $r4.ShadowOk) {
        Pass "B3-1 HoudiniLoops synthesizes symbolic 0 <= i <= r.A.Length alongside match + explicit invariant (0 pending, shadow OK)"
    } else {
        Fail "B3-1 HoudiniLoops match + explicit invariant" "rc=$($r4.ExitCode) pend=$($r4.Pending) shadow=$($r4.ShadowOk) out=$($r4.Output.Substring(0, [Math]::Min(400, $r4.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 4b (B3-Houdini): while loop with match + stride (i + 3 < r.A.Length) + auxiliary counter j <= i
    # -----------------------------------------------------------------------
    $r4b = Run-Check "pos_b3_houdini_stride_aux.clef" @"
module PosB3HoudiniStrideAux

type Mode =
    | A = 0
    | B = 1

type RecBuf2 = { A: int array; Out: int array } invariant (Out.Length = A.Length)

let packStride4 (r: RecBuf2) (m: Mode) : int =
    let mutable i = 0
    let mutable j = 0
    while i + 3 < r.A.Length do
        invariant (j >= 0)
        let v =
            match m with
            | Mode.A -> r.A.[i + 3]
            | _ -> r.A.[i]
        if v > 0 then
            r.Out.[j] <- v
            j <- j + 1
        i <- i + 4
    j

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 8 else 8
    let r : RecBuf2 = { A = Array.zeroCreate n; Out = Array.zeroCreate n }
    packStride4 r Mode.A
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r4b.ExitCode -eq 0 -and $r4b.Pending -eq 0 -and $r4b.ShadowOk) {
        Pass "B3-1b HoudiniLoops synthesizes stride (i + 3 < r.A.Length) + aux j <= i alongside match + explicit invariant (0 pending, shadow OK)"
    } else {
        Fail "B3-1b HoudiniLoops stride + aux + match" "rc=$($r4b.ExitCode) pend=$($r4b.Pending) shadow=$($r4b.ShadowOk) out=$($r4b.Output.Substring(0, [Math]::Min(400, $r4b.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 5 (B3-BoundsModeShift): Interprocedural RecFldLtLen on internal record helper
    # -----------------------------------------------------------------------
    $r5 = Run-Check "pos_b3_interproc_recfld.clef" @"
module PosB3InterprocRecFld

type MySoA =
    { A: int array
      B: int array }
    invariant (B.Length = A.Length)

let helperGetB (r: MySoA) (i: int) : int =
    r.B.[i]

let callerFn (r: MySoA) (idx: int) : int =
    if idx >= 0 && idx < r.A.Length then helperGetB r idx else 0

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 6 else 6
    let r : MySoA = { A = Array.zeroCreate n; B = Array.zeroCreate n }
    callerFn r argv.Length
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    # @spec-test: rule.saturation.closure@0239
    $r5Merged = Run-Check "pos_b3_interproc_recfld_merged.clef" (Get-Content -Raw (Join-Path $tmpDir "pos_b3_interproc_recfld.clef")) @("--verify-freeze", "--verify-form", "--shadow-kernel", "--jobs", "4")
    if ($r5Merged.ShadowOk -and $r5Merged.ExitCode -eq $r5.ExitCode -and $r5Merged.Discharged -eq $r5.Discharged -and $r5Merged.Pending -eq $r5.Pending -and $r5Merged.Violated -eq 0 -and $r5.ExitCode -eq 0 -and $r5.Pending -eq 0 -and $r5.ShadowOk) {
        Pass "B3-2 Interprocedural RecFldLtLen synthesized on helperGetB(r, i) and discharged at caller (0 pending, shadow OK)"
    } else {
        Fail "B3-2 Interprocedural RecFldLtLen" "rc=$($r5.ExitCode) pend=$($r5.Pending) shadow=$($r5.ShadowOk) out=$($r5.Output.Substring(0, [Math]::Min(400, $r5.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 6 (B3-BoundsModeShift): Interprocedural ArrMinLen on fixed-slot helper
    # -----------------------------------------------------------------------
    $r6 = Run-Check "pos_b3_interproc_minlen.clef" @"
module PosB3InterprocMinLen

let readSlot3 (st: int array) : int =
    st.[3]

let caller (st: int array) : int =
    require (st.Length >= 8)
    readSlot3 st

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 8 else 8
    let st : int array = Array.zeroCreate n
    caller st
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r6.ExitCode -eq 0 -and $r6.Pending -eq 0 -and $r6.ShadowOk) {
        Pass "B3-3 Interprocedural ArrMinLen synthesized on fixed-slot st.[3] helper and discharged at caller (0 pending, shadow OK)"
    } else {
        Fail "B3-3 Interprocedural ArrMinLen" "rc=$($r6.ExitCode) pend=$($r6.Pending) shadow=$($r6.ShadowOk) out=$($r6.Output.Substring(0, [Math]::Min(400, $r6.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE 1 (Soundness): Mutable array binding MUST NOT retain stale .Length after reassignment
    # -----------------------------------------------------------------------
    $n1 = Run-Check "neg_mut_arr_rebind.clef" @"
module NegMutArrRebind

let badMutRebind (i: int) : int =
    require (i >= 0)
    let mutable a : int array = Array.zeroCreate 10
    if i < a.Length then
        a <- Array.zeroCreate 2
        a.[i]
    else 0

[<EntryPoint>]
let main (_argv: string array) : int = badMutRebind 5
"@
    if (($n1.ExitCode -ne 0 -and ($n1.Output -match "CCS8483|CCS8482")) -or ($n1.ExitCode -eq 0 -and $n1.Pending -gt 0)) {
        Pass "NEG-1 Mutable array binding does NOT retain stale .Length after reassignment (rc=$($n1.ExitCode), pend=$($n1.Pending))"
    } else {
        Fail "NEG-1 Mutable array binding unsoundly discharged or wrong error!" "rc=$($n1.ExitCode) pend=$($n1.Pending) out=$($n1.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE 2 (Soundness): Mutable record field MUST NOT be treated as ccStableField
    # -----------------------------------------------------------------------
    $n2 = Run-Check "neg_mut_rec_field.clef" @"
module NegMutRecField

type MutRec = { mutable A: int array }

let shrink (m: MutRec) : unit =
    m.A <- Array.zeroCreate 1

let badMutField (m: MutRec) (i: int) : int =
    if i < 0 || i >= m.A.Length then 0
    else
        shrink m
        m.A.[i]

[<EntryPoint>]
let main (_argv: string array) : int =
    let m : MutRec = { A = Array.zeroCreate 10 }
    badMutField m 5
"@
    if (($n2.ExitCode -ne 0 -and ($n2.Output -match "CCS8483|CCS8482")) -or ($n2.ExitCode -eq 0 -and $n2.Pending -gt 0)) {
        Pass "NEG-2 Mutable record field m.A is NOT treated as stable across mutation (rc=$($n2.ExitCode), pend=$($n2.Pending))"
    } else {
        Fail "NEG-2 Mutable record field unsoundly discharged or wrong error!" "rc=$($n2.ExitCode) pend=$($n2.Pending) out=$($n2.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE 3 (Soundness): Impure `let v = a.[0]` MUST NOT survive `a.[0] <- 0` as a pure Def
    # -----------------------------------------------------------------------
    $n3 = Run-Check "neg_impure_elem_def.clef" @"
module NegImpureElemDef

let badElemDef (a: int array) : int =
    require (a.Length >= 2)
    ensure fun r -> r = a.[0]
    let v = a.[0]
    a.[0] <- 0
    v

[<EntryPoint>]
let main (_argv: string array) : int =
    let a : int array = Array.zeroCreate 2
    a.[0] <- 7
    badElemDef a
"@
    if ($n3.ExitCode -ne 0 -and ($n3.Output -match "CCS8483|CCS8482")) {
        Pass "NEG-3 Impure let v = a.[0] does NOT survive a.[0] <- 0 (rejected with CCS8483/CCS8482)"
    } else {
        Fail "NEG-3 Impure element read def unsoundly accepted!" "rc=$($n3.ExitCode) out=$($n3.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE 4 (Soundness): Violated type invariant on heap SoA record MUST fail closed
    # -----------------------------------------------------------------------
    $n4 = Run-Check "neg_violated_heap_inv.clef" @"
module NegViolatedHeapInv

type HeapSoABad =
    { A: int array
      B: int array }
    invariant (B.Length = A.Length)

[<EntryPoint>]
let main (_argv: string array) : int =
    let r : HeapSoABad = { A = Array.zeroCreate 5; B = Array.zeroCreate 3 }
    r.A.Length
"@
    if ($n4.ExitCode -ne 0 -and ($n4.Output -match "CCS8482|CCS8483")) {
        Pass "NEG-4 Violated heap SoA type invariant fails closed (CCS8482/CCS8483)"
    } else {
        Fail "NEG-4 Violated heap SoA type invariant not rejected!" "rc=$($n4.ExitCode) out=$($n4.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE 5 (Soundness): Public/uncalled library function with unguarded r.A.[i] MUST remain pending
    # -----------------------------------------------------------------------
    $n5 = Run-Check "neg_open_world_unguarded.clef" @"
module NegOpenWorldUnguarded

type RecOpen = { A: int array }

let publicGet (r: RecOpen) (i: int) : int =
    r.A.[i]
"@
    if (($n5.ExitCode -ne 0 -and ($n5.Output -match "CCS8483|CCS8482")) -or ($n5.ExitCode -eq 0 -and $n5.Pending -ge 1)) {
        Pass "NEG-5 Public/open-world unguarded r.A.[i] remains pending / not falsely discharged (rc=$($n5.ExitCode), pend=$($n5.Pending))"
    } else {
        Fail "NEG-5 Open-world unguarded access falsely discharged or wrong error!" "rc=$($n5.ExitCode) pend=$($n5.Pending) out=$($n5.Output)"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 7 (B2-3): Multi-hop anchor chain (B = A + 1 && C = B + 1) discharges r.C.[i + 2]
    # -----------------------------------------------------------------------
    $r7 = Run-Check "pos_b2_multihop_chain.clef" @"
module PosB2MultiHopChain

type Chain3 =
    { A: int array
      B: int array
      C: int array }
    invariant (B.Length = A.Length + 1 && C.Length = B.Length + 1)

let readC (r: Chain3) (i: int) : int =
    if i < 0 || i >= r.A.Length then 0
    else r.C.[i + 2]

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let r : Chain3 = { A = Array.zeroCreate n; B = Array.zeroCreate (n + 1); C = Array.zeroCreate (n + 2) }
    readC r argv.Length
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r7.ExitCode -eq 0 -and $r7.Pending -eq 0 -and $r7.ShadowOk) {
        Pass "B2-3 Multi-hop anchor chain (B=A+1, C=B+1) lazily discharges r.C.[i+2] (0 pending, shadow OK)"
    } else {
        Fail "B2-3 Multi-hop anchor chain" "rc=$($r7.ExitCode) pend=$($r7.Pending) shadow=$($r7.ShadowOk) out=$($r7.Output.Substring(0, [Math]::Min(400, $r7.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 8 (B2-4): Lazy-invariant r.A.Length in return, Binop, and call argument positions
    # -----------------------------------------------------------------------
    $r8 = Run-Check "pos_b2_lazy_len_exprs.clef" @"
module PosB2LazyLenExprs

let literal ZERO_K = 0

type ExactZero =
    { A: int array }
    invariant (A.Length = ZERO_K)

type Pair4 =
    { A: int array
      B: int array }
    invariant (A.Length = 4 && B.Length = A.Length)

let need4 (n: int) : int =
    require (n = 4)
    n

let checkZero (r: ExactZero) : int =
    ensure fun res -> res = 0
    r.A.Length

let checkRet (r: Pair4) : int =
    ensure fun res -> res = 4
    r.A.Length

let checkBinop (r: Pair4) : int =
    ensure fun res -> res = 8
    r.A.Length + r.B.Length

let checkArg (r: Pair4) : int =
    need4 r.A.Length

[<EntryPoint>]
let main (_argv: string array) : int =
    let z : ExactZero = { A = Array.zeroCreate 0 }
    let p : Pair4 = { A = Array.zeroCreate 4; B = Array.zeroCreate 4 }
    checkZero z + checkRet p + checkBinop p + checkArg p
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r8.ExitCode -eq 0 -and $r8.Pending -eq 0 -and $r8.ShadowOk) {
        Pass "B2-4 Lazy-invariant .Length in return, Binop, and call-arg positions proves all contracts (0 pending, shadow OK)"
    } else {
        Fail "B2-4 Lazy-invariant .Length expression positions" "rc=$($r8.ExitCode) pend=$($r8.Pending) shadow=$($r8.ShadowOk) out=$($r8.Output.Substring(0, [Math]::Min(400, $r8.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE 9 (B3-4): 3-level RecFldLtLen + RecFldSumLeLen + write-disjoint nested while
    # -----------------------------------------------------------------------
    $r9 = Run-Check "pos_b3_deep_sum_nested.clef" @"
module PosB3DeepSumNested

type Leaf = { Data: int array }
type Mid = { L: Leaf }
type Top = { M: Mid }

let getDeep (t: Top) (i: int) : int = t.M.L.Data.[i]

let getSum (l: Leaf) (off: int) (len: int) : int =
    let mutable s = 0
    let mutable k = 0
    while k < len do
        invariant (0 <= k)
        let mutable w = 0
        while w < 2 do
            w <- w + 1
        s <- s + l.Data.[off + k]
        k <- k + 1
    s

let caller (t: Top) (i: int) : int =
    if i >= 0 && i + 4 <= t.M.L.Data.Length then
        getDeep t i + getSum t.M.L i 4
    else 0

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 8 else 8
    let t : Top = { M = { L = { Data = Array.zeroCreate n } } }
    caller t argv.Length
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")

    if ($r9.ExitCode -eq 0 -and $r9.Pending -eq 0 -and $r9.ShadowOk) {
        Pass "B3-4 3-level RecFldLtLen + RecFldSumLeLen + write-disjoint nested while loop (0 pending, shadow OK)"
    } else {
        Fail "B3-4 Deep RecFldLtLen + RecFldSumLeLen + nested while" "rc=$($r9.ExitCode) pend=$($r9.Pending) shadow=$($r9.ShadowOk) out=$($r9.Output.Substring(0, [Math]::Min(400, $r9.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE 6 (Soundness): Houdini Match when-guard mutation across arms MUST NOT discharge!
    # -----------------------------------------------------------------------
    $n6 = Run-Check "neg_match_when_guard_mut.clef" @"
module NegMatchWhenGuardMut

let badMatchGuard (a: int array) (t: int) : int =
    require (a.Length >= 5)
    let mutable i = 0
    let mutable k = 0
    while k < 3 do
        match t with
        | 0 when (i <- -1; false) -> i <- 0
        | _ -> ()
        k <- k + 1
    a.[i]

[<EntryPoint>]
let main (_argv: string array) : int =
    let a : int array = Array.zeroCreate 5
    badMatchGuard a 0
"@
    if (($n6.ExitCode -ne 0 -and ($n6.Output -match "CCS8483|CCS8482")) -or ($n6.ExitCode -eq 0 -and $n6.Pending -ge 1)) {
        Pass "NEG-6 Match when-guard side effect across arms does NOT unsoundly discharge a.[-1] (rc=$($n6.ExitCode), pend=$($n6.Pending))"
    } else {
        Fail "NEG-6 Match when-guard mutation unsoundly discharged!" "rc=$($n6.ExitCode) pend=$($n6.Pending) out=$($n6.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE 7 (Soundness): Nested mutable field inside immutable record MUST NOT survive mutation!
    # -----------------------------------------------------------------------
    $n7 = Run-Check "neg_nested_mut_rec_field.clef" @"
module NegNestedMutRecField

type Inner = { mutable A: int array }
type Outer = { Sub: Inner }

let shrink (x: Inner) : unit = x.A <- Array.zeroCreate 1

let badDirect (o: Outer) (i: int) : int =
    if i < 0 || i >= o.Sub.A.Length then 0
    else
        shrink o.Sub
        o.Sub.A.[i]

let badDeferred (o: Outer) (flag: int) (i: int) : int =
    require (i >= 0 && (flag = 0 || i < o.Sub.A.Length))
    shrink o.Sub
    if flag <> 0 then o.Sub.A.[i] else 0

[<EntryPoint>]
let main (_argv: string array) : int =
    let o : Outer = { Sub = { A = Array.zeroCreate 10 } }
    badDirect o 5 + badDeferred o 1 5
"@
    if ($n7.Pending -ge 2) {
        Pass "NEG-7 Nested mutable field Outer.Sub.A is NOT treated as stable (rc=$($n7.ExitCode), pend=$($n7.Pending))"
    } else {
        Fail "NEG-7 Nested mutable field unsoundly discharged!" "rc=$($n7.ExitCode) pend=$($n7.Pending) out=$($n7.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE 8 (Soundness): byref<Box> parameter mutated before b.A.[i] MUST NOT discharge!
    # -----------------------------------------------------------------------
    $n8 = Run-Check "neg_byref_rec_param.clef" @"
module NegByrefRecParam

type Box = { A: int array }

let shrinkBox (b: byref<Box>) : unit = b <- { A = Array.zeroCreate 1 }

let badHelper (b: byref<Box>) (i: int) : int =
    shrinkBox &b
    b.A.[i]

let caller (i: int) : int =
    let mutable b : Box = { A = Array.zeroCreate 10 }
    if i >= 0 && i < b.A.Length then badHelper &b i else 0

[<EntryPoint>]
let main (_argv: string array) : int = caller 5
"@
    if (($n8.ExitCode -ne 0 -and ($n8.Output -match "CCS8483|CCS8482")) -or ($n8.ExitCode -eq 0 -and $n8.Pending -ge 1)) {
        Pass "NEG-8 byref<Box> parameter mutated before b.A.[i] does NOT discharge (rc=$($n8.ExitCode), pend=$($n8.Pending))"
    } else {
        Fail "NEG-8 byref<Box> parameter unsoundly discharged!" "rc=$($n8.ExitCode) pend=$($n8.Pending) out=$($n8.Output)"
    }

    # =======================================================================
    # STAGE 5B-2a (PHASE B+): Per-Premise + Recursive-SCC BoundsModeShift,
    # Immutable .Length Immunity, & Immutable-Field-Only Type Invariants
    # =======================================================================

    # -----------------------------------------------------------------------
    # POSITIVE B+1 (D1): Per-premise discharge — proved st.[3] & b.[j] discharge while unproved a.[i] stays pending!
    # -----------------------------------------------------------------------
    $bp1 = Run-Check "pos_bp1_per_premise.clef" @"
module PosBp1PerPremise

let mixedHelper (st: int array) (b: int array) (j: int) (a: int array) (i: int) : int =
    st.[3] + b.[j] + a.[i]

let caller (st: int array) (b: int array) (j: int) (a: int array) (i: int) : int =
    require (st.Length >= 8 && 0 <= j && j < b.Length)
    mixedHelper st b j a i

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 100 then argv.Length else 0
    let st : int array = Array.zeroCreate (n + 8)
    let b : int array = Array.zeroCreate (n + 4)
    let a : int array = Array.zeroCreate (n + 4)
    let idx = if argv.Length > 0 then argv.[0].Length else 0
    caller st b n a idx
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    # @spec-test: rule.saturation.closure@0239
    $bp1Merged = Run-Check "pos_bp1_per_premise_merged.clef" (Get-Content -Raw (Join-Path $tmpDir "pos_bp1_per_premise.clef")) @("--verify-freeze", "--verify-form", "--shadow-kernel", "--jobs", "4")
    if ($bp1Merged.ShadowOk -and $bp1Merged.ExitCode -eq $bp1.ExitCode -and $bp1Merged.Discharged -eq $bp1.Discharged -and $bp1Merged.Pending -eq $bp1.Pending -and $bp1Merged.Violated -eq 0 -and $bp1.Pending -eq 1 -and $bp1.ShadowOk -and ($bp1.Output -match 'a\.\[i\]') -and -not ($bp1.Output -match 'st\.\[3\]\s*\n\s*\|\s*\^')) {
        Pass "BP1-1 Per-premise BoundsModeShift discharges proved st.[3] + b.[j] while keeping ONLY unproved a.[i] pending (pend=1, shadow OK)"
    } else {
        Fail "BP1-1 Per-premise BoundsModeShift" "rc=$($bp1.ExitCode) pend=$($bp1.Pending) shadow=$($bp1.ShadowOk) out=$($bp1.Output.Substring(0, [Math]::Min(400, $bp1.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+1 (D1 Soundness): Site needing BOTH GeZero AND LtLen MUST NOT discharge if only one holds!
    # -----------------------------------------------------------------------
    $nbp1 = Run-Check "neg_bp1_partial_site_sound.clef" @"
module NegBp1PartialSiteSound

let readIdx (a: int array) (i: int) : int =
    a.[i]

let callerOnlyGe0 (a: int array) (i: int) : int =
    require (i >= 0)
    readIdx a i

let readIdx2 (a: int array) (i: int) : int =
    a.[i]

let callerOnlyLtLen (a: int array) (i: int) : int =
    require (i < a.Length)
    readIdx2 a i

[<EntryPoint>]
let main (argv: string array) : int =
    let a : int array = Array.zeroCreate 8
    callerOnlyGe0 a argv.Length + callerOnlyLtLen a (argv.Length - 2)
"@
    if ($nbp1.Pending -ge 2 -or ($nbp1.ExitCode -ne 0 -and ($nbp1.Output -match "CCS8483|CCS8482"))) {
        Pass "NEG-BP1 Site requiring BOTH 0 <= i and i < a.Length does NOT discharge when only one premise holds (rc=$($nbp1.ExitCode), pend=$($nbp1.Pending))"
    } else {
        Fail "NEG-BP1 Partial site unsoundly discharged!" "rc=$($nbp1.ExitCode) pend=$($nbp1.Pending) out=$($nbp1.Output)"
    }

    # -----------------------------------------------------------------------
    # POSITIVE B+2 (D1): Recursive-SCC BoundsModeShift (self-recursive tree walker + fixed slot)
    # -----------------------------------------------------------------------
    $bp2 = Run-Check "pos_bp2_rec_scc_walk.clef" @"
module PosBp2RecSccWalk

type AstTree =
    { Kind: int array
      F1: int array
      F2: int array }
    invariant (F1.Length = Kind.Length && F2.Length = Kind.Length)

let rec walk (ast: AstTree) (st: int array) (nid: int) : int =
    let k = ast.Kind.[nid]
    let c1 = ast.F1.[nid]
    let c2 = ast.F2.[nid]
    let slot = st.[2]
    let s1 = if c1 >= 0 && c1 < ast.Kind.Length then walk ast st c1 else 0
    let s2 = if nid > 0 then walk ast st (nid - 1) else 0
    k + c2 + slot + s1 + s2

let runWalk (ast: AstTree) (st: int array) (root: int) : int =
    require (st.Length >= 8)
    if root >= 0 && root < ast.Kind.Length then walk ast st root else 0

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let ast : AstTree = { Kind = Array.zeroCreate n; F1 = Array.zeroCreate n; F2 = Array.zeroCreate n }
    let st : int array = Array.zeroCreate 8
    runWalk ast st argv.Length
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($bp2.ExitCode -eq 0 -and $bp2.Pending -eq 0 -and $bp2.ShadowOk) {
        Pass "BP1-2 Recursive-SCC BoundsModeShift discharges recursive walker ast.Kind/F1/F2.[nid] + st.[2] (0 pending, shadow OK)"
    } else {
        Fail "BP1-2 Recursive-SCC BoundsModeShift" "rc=$($bp2.ExitCode) pend=$($bp2.Pending) shadow=$($bp2.ShadowOk) out=$($bp2.Output.Substring(0, [Math]::Min(400, $bp2.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE B+3 (D1): Multi-hop + mutual-recursion SCC (A -> B -> C + even <-> odd)
    # -----------------------------------------------------------------------
    $bp3 = Run-Check "pos_bp3_multihop_mutual_scc.clef" @"
module PosBp3MultihopMutualScc

type Inner3 = { Flags: int array }
type Mid3 = { Fn: Inner3 }
type Top3 = { Core: Mid3 }

let leafRead (sym: Top3) (st: int array) (fi: int) : int =
    sym.Core.Fn.Flags.[fi] + st.[4]

let rec evenStep (sym: Top3) (st: int array) (fi: int) : int =
    let v = leafRead sym st fi
    if fi > 0 then v + oddStep sym st (fi - 1) else v
and oddStep (sym: Top3) (st: int array) (fi: int) : int =
    let v = sym.Core.Fn.Flags.[fi] + st.[4]
    if fi > 0 then v + evenStep sym st (fi - 1) else v

let entryHelper (sym: Top3) (st: int array) (fi: int) : int =
    if fi >= 0 && fi < sym.Core.Fn.Flags.Length && st.Length >= 8 then
        evenStep sym st fi
    else 0

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let sym : Top3 = { Core = { Fn = { Flags = Array.zeroCreate n } } }
    let st : int array = Array.zeroCreate 8
    entryHelper sym st argv.Length
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($bp3.ExitCode -eq 0 -and $bp3.Pending -eq 0 -and $bp3.ShadowOk) {
        Pass "BP1-3 Multi-hop + mutual-recursion SCC (evenStep <-> oddStep -> leafRead) with 3-level sym.Core.Fn.Flags.[fi] + st.[4] (0 pending, shadow OK)"
    } else {
        Fail "BP1-3 Multi-hop + mutual-recursion SCC" "rc=$($bp3.ExitCode) pend=$($bp3.Pending) shadow=$($bp3.ShadowOk) out=$($bp3.Output.Substring(0, [Math]::Min(400, $bp3.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+2 (D1 Soundness): Recursive call passing nid + 1 unguarded MUST NOT discharge!
    # -----------------------------------------------------------------------
    $nbp2 = Run-Check "neg_bp2_rec_unguarded_step.clef" @"
module NegBp2RecUnguardedStep

type AstTreeBad = { Kind: int array; F1: int array } invariant (F1.Length = Kind.Length)

let rec badWalk (ast: AstTreeBad) (nid: int) : int =
    let k = ast.Kind.[nid]
    if k > 0 then badWalk ast (nid + 1) else k

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let ast : AstTreeBad = { Kind = Array.zeroCreate n; F1 = Array.zeroCreate n }
    if argv.Length >= 0 && argv.Length < ast.Kind.Length then badWalk ast argv.Length else 0
"@
    if ($nbp2.Pending -ge 1 -or ($nbp2.ExitCode -ne 0 -and ($nbp2.Output -match "CCS8483|CCS8482"))) {
        Pass "NEG-BP2 Recursive call with unguarded nid + 1 does NOT discharge ast.Kind.[nid] (rc=$($nbp2.ExitCode), pend=$($nbp2.Pending))"
    } else {
        Fail "NEG-BP2 Unsound recursive step discharged!" "rc=$($nbp2.ExitCode) pend=$($nbp2.Pending) out=$($nbp2.Output)"
    }

    # -----------------------------------------------------------------------
    # POSITIVE B+4 (D2): Immutable .Length + deferred Or-clause + affine let survive
    #                    unrelated mutable field writes, element writes, helper calls, & while loops!
    # -----------------------------------------------------------------------
    $bp4 = Run-Check "pos_bp4_imm_len_immunity.clef" @"
module PosBp4ImmLenImmunity

type MixedState =
    { mutable Count: int
      Kind: int array
      Aux: int array }

let sideHelper (st: MixedState) (scratch: int array) (x: int) : unit =
    require (scratch.Length >= 2)
    st.Count <- st.Count + 1
    scratch.[0] <- x

let testImmunity (st: MixedState) (scratch: int array) (arr: int array) (flag: int) (n: int) : int =
    require (scratch.Length >= 4 && st.Aux.Length = st.Kind.Length && 0 <= n && n <= 1000 && n * 2 + 1 < arr.Length)
    require (flag = 0 || n < st.Kind.Length)
    let pos = n * 2 + 1
    let v0 = arr.[n * 2]
    st.Count <- st.Count + 1
    scratch.[1] <- v0
    sideHelper st scratch n
    let mutable k = 0
    while k < 3 do
        invariant (0 <= k && k <= 3)
        decreases (3 - k)
        st.Count <- st.Count + k
        scratch.[k] <- k + 1
        sideHelper st scratch k
        k <- k + 1
    let r1 = arr.[pos]
    let r2 = if flag <> 0 then st.Kind.[n] + st.Aux.[n] else 0
    r1 + r2

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 100 then argv.Length else 0
    let st : MixedState = { Count = 0; Kind = Array.zeroCreate (n + 4); Aux = Array.zeroCreate (n + 4) }
    let sc : int array = Array.zeroCreate 4
    let arLen = n * 2 + 4
    let ar : int array = Array.zeroCreate arLen
    if st.Aux.Length = st.Kind.Length && n < st.Kind.Length && n * 2 + 1 < ar.Length then testImmunity st sc ar 1 n else 0
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($bp4.ExitCode -eq 0 -and $bp4.Pending -eq 0 -and $bp4.ShadowOk) {
        Pass "BP2-1 Immutable .Length + deferred Or-clause + affine let survive indexed reads, field writes, calls, & while loops (0 pending, shadow OK)"
    } else {
        Fail "BP2-1 Immutable .Length immunity" "rc=$($bp4.ExitCode) pend=$($bp4.Pending) shadow=$($bp4.ShadowOk) out=$($bp4.Output.Substring(0, [Math]::Min(400, $bp4.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+3 (D2 Soundness): Mutable array / mutable field / byref in loop MUST STILL invalidate!
    # -----------------------------------------------------------------------
    $nbp3 = Run-Check "neg_bp3_mut_in_loop.clef" @"
module NegBp3MutInLoop

type MutHolder = { mutable Buf: int array }

let shrinkArr (a: byref<int array>) : unit =
    a <- Array.zeroCreate 1

let badMutLoop (h: MutHolder) (i: int) : int =
    require (i >= 0 && i < h.Buf.Length)
    let mutable k = 0
    while k < 2 do
        h.Buf <- Array.zeroCreate 1
        k <- k + 1
    h.Buf.[i]

let badByrefCall (i: int) : int =
    let mutable a : int array = Array.zeroCreate 10
    if i >= 0 && i < a.Length then
        shrinkArr &a
        a.[i]
    else 0

[<EntryPoint>]
let main (_argv: string array) : int =
    let h : MutHolder = { Buf = Array.zeroCreate 10 }
    badMutLoop h 5 + badByrefCall 5
"@
    if ($nbp3.Pending -ge 2 -or ($nbp3.ExitCode -ne 0 -and ($nbp3.Output -match "CCS8483|CCS8482"))) {
        Pass "NEG-BP3 Mutable field in while loop and byref<int array> reassignment STILL invalidate (rc=$($nbp3.ExitCode), pend=$($nbp3.Pending))"
    } else {
        Fail "NEG-BP3 Mutable array/field in loop unsoundly discharged!" "rc=$($nbp3.ExitCode) pend=$($nbp3.Pending) out=$($nbp3.Output)"
    }

    # -----------------------------------------------------------------------
    # POSITIVE B+5 (D3): Mixed mutable/immutable record with immutable-field-only type invariant!
    # -----------------------------------------------------------------------
    $bp5 = Run-Check "pos_bp5_mixed_rec_type_inv.clef" @"
module PosBp5MixedRecTypeInv

type MixedSoA =
    { mutable Cursor: int
      mutable Tag: int
      A: int array
      B: int array
      Hdr: int array }
    invariant (B.Length = A.Length && Hdr.Length = 4)

let bumpAndRead (m: MixedSoA) (i: int) : int =
    if i < 0 || i >= m.A.Length then 0
    else
        m.Cursor <- m.Cursor + 1
        m.Tag <- 7
        m.B.[i] + m.Hdr.[2]

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let m : MixedSoA = { Cursor = 0; Tag = 0; A = Array.zeroCreate n; B = Array.zeroCreate n; Hdr = Array.zeroCreate 4 }
    bumpAndRead m argv.Length
"@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($bp5.ExitCode -eq 0 -and $bp5.Pending -eq 0 -and $bp5.ShadowOk) {
        Pass "BP3-1 Mixed mutable/immutable record with immutable-field-only type invariant discharges sibling + fixed accesses (0 pending, shadow OK)"
    } else {
        Fail "BP3-1 Mixed mutable/immutable record type invariant" "rc=$($bp5.ExitCode) pend=$($bp5.Pending) shadow=$($bp5.ShadowOk) out=$($bp5.Output.Substring(0, [Math]::Min(400, $bp5.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+4 (D3 Soundness): Mixed record whose type invariant references a mutable field MUST fail CCS8489!
    # -----------------------------------------------------------------------
    $nbp4 = Run-Check "neg_bp4_mixed_rec_mut_ref.clef" @"
module NegBp4MixedRecMutRef

type BadMixed =
    { mutable Cursor: int
      A: int array }
    invariant (Cursor >= 0 && A.Length >= 4)

[<EntryPoint>]
let main (_argv: string array) : int =
    let m : BadMixed = { Cursor = 0; A = Array.zeroCreate 4 }
    m.A.Length
"@
    if ($nbp4.ExitCode -ne 0 -and ($nbp4.Output -match "CCS8489")) {
        Pass "NEG-BP4 Type invariant referencing mutable field on mixed record STILL fails closed with CCS8489"
    } else {
        Fail "NEG-BP4 Type invariant referencing mutable field NOT rejected with CCS8489!" "rc=$($nbp4.ExitCode) out=$($nbp4.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+5 (D3 Soundness): Nested mutable field referenced transitively in type invariant MUST fail CCS8489!
    # -----------------------------------------------------------------------
    $nbp5 = Run-Check "neg_bp5_nested_mut_inv.clef" @"
module NegBp5NestedMutInv

type InnerMut = { mutable A: int array }
type OuterImm =
    { Sub: InnerMut }
    invariant (Sub.A.Length >= 4)

[<EntryPoint>]
let main (_argv: string array) : int =
    let o : OuterImm = { Sub = { A = Array.zeroCreate 4 } }
    o.Sub.A.Length
"@
    if ($nbp5.ExitCode -ne 0 -and ($nbp5.Output -match "CCS8489")) {
        Pass "NEG-BP5 Type invariant referencing nested mutable field Sub.A STILL fails closed with CCS8489"
    } else {
        Fail "NEG-BP5 Type invariant referencing nested mutable field NOT rejected with CCS8489!" "rc=$($nbp5.ExitCode) out=$($nbp5.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+6 (Red-Team D1): Open-world recursive SCC MUST NOT discharge!
    # -----------------------------------------------------------------------
    $nbp6 = Run-Check "neg_bp6_open_rec_scc.clef" @"
module NegBp6OpenRecScc

let rec openWalk (a: int array) (i: int) : int =
    let v = a.[i]
    if i > 0 then v + openWalk a (i - 1) else v
"@
    if ($nbp6.Pending -ge 1 -or ($nbp6.ExitCode -ne 0 -and ($nbp6.Output -match "CCS8483|CCS8482"))) {
        Pass "NEG-BP6 Open-world recursive SCC does NOT discharge a.[i] (rc=$($nbp6.ExitCode), pend=$($nbp6.Pending))"
    } else {
        Fail "NEG-BP6 Open-world recursive SCC unsoundly discharged!" "rc=$($nbp6.ExitCode) pend=$($nbp6.Pending) out=$($nbp6.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+7 (Red-Team D1): Self-justifying dead mutual cycle with zero base case MUST NOT discharge!
    # -----------------------------------------------------------------------
    $nbp7 = Run-Check "neg_bp7_dead_cycle_no_base.clef" @"
module NegBp7DeadCycleNoBase

let rec deadA (a: int array) (i: int) : int =
    a.[i] + deadB a i
and deadB (a: int array) (i: int) : int =
    a.[i] + deadA a i

[<EntryPoint>]
let main (_argv: string array) : int =
    0
"@
    if ($nbp7.Pending -ge 2 -or ($nbp7.ExitCode -ne 0 -and ($nbp7.Output -match "CCS8483|CCS8482"))) {
        Pass "NEG-BP7 Self-justifying dead mutual cycle with zero base-case callers does NOT discharge (rc=$($nbp7.ExitCode), pend=$($nbp7.Pending))"
    } else {
        Fail "NEG-BP7 Dead mutual cycle unsoundly discharged!" "rc=$($nbp7.ExitCode) pend=$($nbp7.Pending) out=$($nbp7.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+8 (Red-Team D1): Mutual SCC where oddStep passes unguarded fi + 1 MUST NOT discharge!
    # -----------------------------------------------------------------------
    $nbp8 = Run-Check "neg_bp8_mutual_bad_arm.clef" @"
module NegBp8MutualBadArm

type InnerBad = { Flags: int array }
type TopBad = { Core: InnerBad }

let rec evenOk (sym: TopBad) (fi: int) : int =
    let v = sym.Core.Flags.[fi]
    if fi > 0 then v + oddBad sym (fi - 1) else v
and oddBad (sym: TopBad) (fi: int) : int =
    let v = sym.Core.Flags.[fi]
    if v > 0 then v + evenOk sym (fi + 1) else v

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 100 then argv.Length + 4 else 4
    let sym : TopBad = { Core = { Flags = Array.zeroCreate n } }
    if argv.Length >= 0 && argv.Length < sym.Core.Flags.Length then evenOk sym argv.Length else 0
"@
    if ($nbp8.Pending -ge 2 -or ($nbp8.ExitCode -ne 0 -and ($nbp8.Output -match "CCS8483|CCS8482"))) {
        Pass "NEG-BP8 Mutual SCC where oddBad passes unguarded fi + 1 does NOT discharge (rc=$($nbp8.ExitCode), pend=$($nbp8.Pending))"
    } else {
        Fail "NEG-BP8 Unsound mutual SCC discharged!" "rc=$($nbp8.ExitCode) pend=$($nbp8.Pending) out=$($nbp8.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+9 (Red-Team D3): Mixed record structural equality (`r = r`) in type invariant MUST fail CCS8489!
    # -----------------------------------------------------------------------
    $nbp9 = Run-Check "neg_bp9_mixed_rec_struct_eq.clef" @"
module NegBp9MixedRecStructEq

type InnerMut2 = { mutable X: int; Y: int }
type OuterEq =
    { Sub1: InnerMut2
      Sub2: InnerMut2 }
    invariant (Sub1 = Sub2)

[<EntryPoint>]
let main (_argv: string array) : int =
    let a : InnerMut2 = { X = 1; Y = 2 }
    let o : OuterEq = { Sub1 = a; Sub2 = a }
    o.Sub1.Y
"@
    if ($nbp9.ExitCode -ne 0 -and ($nbp9.Output -match "CCS8489")) {
        Pass "NEG-BP9 Mixed record structural equality on mutable-containing sub-record fails closed with CCS8489"
    } else {
        Fail "NEG-BP9 Mixed record structural equality NOT rejected with CCS8489!" "rc=$($nbp9.ExitCode) out=$($nbp9.Output)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+10 (Red-Team D1 + IncrementalCache): Warm .fnproof cache replay on out-of-bounds
    # recursive function badWalk b (i + 1) MUST keep b.A.[i] pending (NEVER falsely discharged)!
    # -----------------------------------------------------------------------
    $cBadDir = Join-Path $tmpDir "neg_bp10_cache"
    $cBadCache = Join-Path $cBadDir "cache"
    New-Item -ItemType Directory -Path $cBadDir -Force | Out-Null
    $cBadProj = Join-Path $cBadDir "BadRecCache.fidproj"
    $cBadSrc = Join-Path $cBadDir "Main.clef"
    [System.IO.File]::WriteAllText($cBadProj, @"
[package]
name = "BadRecCache"
version = "0.7.0"
[compilation]
target = "executable"
[build]
output_kind = "executable"
sources = ["Main.clef"]
"@)
    [System.IO.File]::WriteAllText($cBadSrc, @"
module BadRecCache

type Box = { A: int array }

let rec badWalk (b: Box) (i: int) : int =
    if i < 10 then b.A.[i] + badWalk b (i + 1) else 0

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 100 then argv.Length + 1 else 1
    let b : Box = { A = Array.zeroCreate n }
    badWalk b 0
"@)
    $outCold10 = (& $ClefExe compile $cBadProj --check-only --analysis --timings --cache-dir $cBadCache --dump-pending-arrbounds 2>&1 | Out-String)
    $pendCold10 = if ($outCold10 -match "pending-arrbounds:.*pending=(\d+)") { [int]$Matches[1] } else { -1 }
    # Edit main slightly (leave badWalk identical so Tier-1 misses and Tier-2 .fnproof loads!)
    [System.IO.File]::WriteAllText($cBadSrc, @"
module BadRecCache

type Box = { A: int array }

let rec badWalk (b: Box) (i: int) : int =
    if i < 10 then b.A.[i] + badWalk b (i + 1) else 0

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 100 then argv.Length + 1 else 1
    let b : Box = { A = Array.zeroCreate n }
    badWalk b 0 + 1
"@)
    $outWarm10 = (& $ClefExe compile $cBadProj --check-only --analysis --timings --cache-dir $cBadCache --dump-pending-arrbounds 2>&1 | Out-String)
    $pendWarm10 = if ($outWarm10 -match "pending-arrbounds:.*pending=(\d+)") { [int]$Matches[1] } else { -1 }
    if ($pendCold10 -eq 1 -and $pendWarm10 -eq 1) {
        Pass "NEG-BP10 Warm .fnproof cache replay on out-of-bounds recursive badWalk b (i + 1) stays pending (cold=$pendCold10, warm=$pendWarm10)"
    } else {
        Fail "NEG-BP10 Warm .fnproof cache replay unsoundly discharged badWalk!" "cold=$pendCold10 warm=$pendWarm10 outWarm=$($outWarm10.Substring(0, [Math]::Min(500, $outWarm10.Length)))"
    }

    # -----------------------------------------------------------------------
    # POSITIVE B+1-4 (D1 + IncrementalCache): Warm .fnproof build on SAFE recursive goodWalk STILL discharges!
    # -----------------------------------------------------------------------
    $cGoodDir = Join-Path $tmpDir "pos_bp14_cache"
    $cGoodCache = Join-Path $cGoodDir "cache"
    New-Item -ItemType Directory -Path $cGoodDir -Force | Out-Null
    $cGoodProj = Join-Path $cGoodDir "GoodRecCache.fidproj"
    $cGoodSrc = Join-Path $cGoodDir "Main.clef"
    [System.IO.File]::WriteAllText($cGoodProj, @"
[package]
name = "GoodRecCache"
version = "0.7.0"
[compilation]
target = "executable"
[build]
output_kind = "executable"
sources = ["Main.clef"]
"@)
    [System.IO.File]::WriteAllText($cGoodSrc, @"
module GoodRecCache

type Box = { A: int array }

let rec goodWalk (b: Box) (i: int) : int =
    let v = b.A.[i]
    if i > 0 then v + goodWalk b (i - 1) else v

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 100 then argv.Length + 2 else 2
    let b : Box = { A = Array.zeroCreate n }
    if argv.Length >= 0 && argv.Length < b.A.Length then goodWalk b argv.Length else 0
"@)
    $outCold14 = (& $ClefExe compile $cGoodProj --check-only --analysis --timings --cache-dir $cGoodCache --dump-pending-arrbounds 2>&1 | Out-String)
    $pendCold14 = if ($outCold14 -match "pending-arrbounds:.*pending=(\d+)") { [int]$Matches[1] } else { -1 }
    [System.IO.File]::WriteAllText($cGoodSrc, @"
module GoodRecCache

type Box = { A: int array }

let rec goodWalk (b: Box) (i: int) : int =
    let v = b.A.[i]
    if i > 0 then v + goodWalk b (i - 1) else v

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 100 then argv.Length + 2 else 2
    let b : Box = { A = Array.zeroCreate n }
    if argv.Length >= 0 && argv.Length < b.A.Length then goodWalk b argv.Length + 1 else 0
"@)
    $outWarm14 = (& $ClefExe compile $cGoodProj --check-only --analysis --timings --cache-dir $cGoodCache --dump-pending-arrbounds 2>&1 | Out-String)
    $pendWarm14 = if ($outWarm14 -match "pending-arrbounds:.*pending=(\d+)") { [int]$Matches[1] } else { -1 }
    if ($pendCold14 -eq 0 -and $pendWarm14 -eq 0) {
        Pass "BP1-4 Warm .fnproof build on SAFE recursive goodWalk preserves 0-pending discharge across main edit (cold=$pendCold14, warm=$pendWarm14)"
    } else {
        Fail "BP1-4 Warm .fnproof build on SAFE recursive goodWalk" "cold=$pendCold14 warm=$pendWarm14 outWarm=$($outWarm14.Substring(0, [Math]::Min(500, $outWarm14.Length)))"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+11 (Red-Team D3): CCS8489 rejects Option/List/Result of mutable record & Array equality in type invariant!
    # -----------------------------------------------------------------------
    $nbp11a = Run-Check "neg_bp11a_opt_mut_eq.clef" @"
module NegBp11a
type Inner = { mutable Y: int }
type BadOpt = { O: Inner option; A: int array } invariant (O = O)
"@
    $nbp11b = Run-Check "neg_bp11b_list_mut_eq.clef" @"
module NegBp11b
type Inner = { mutable Y: int }
type BadList = { L: Inner list; A: int array } invariant (L = L)
"@
    $nbp11c = Run-Check "neg_bp11c_res_mut_eq.clef" @"
module NegBp11c
type Inner = { mutable Y: int }
type BadRes = { R: Result<Inner, int>; A: int array } invariant (R = R)
"@
    $nbp11d = Run-Check "neg_bp11d_arr_eq.clef" @"
module NegBp11d
type BadArrEq = { A: int array; B: int array } invariant (A = B)
"@
    if ($nbp11a.ExitCode -ne 0 -and ($nbp11a.Output -match "CCS8489") -and
        $nbp11b.ExitCode -ne 0 -and ($nbp11b.Output -match "CCS8489") -and
        $nbp11c.ExitCode -ne 0 -and ($nbp11c.Output -match "CCS8489") -and
        $nbp11d.ExitCode -ne 0 -and ($nbp11d.Output -match "CCS8489")) {
        Pass "NEG-BP11 CCS8489 rejects Option<Mut>, List<Mut>, Result<Mut,int>, and Array=Array structural equality in type invariants"
    } else {
        Fail "NEG-BP11 CCS8489 container/array equality bypass!" "a=$($nbp11a.ExitCode) b=$($nbp11b.ExitCode) c=$($nbp11c.ExitCode) d=$($nbp11d.ExitCode)"
    }

    # -----------------------------------------------------------------------
    # NEGATIVE B+12 (Red-Team D3): CCS8489 rejects nested record/option containing Array under structural equality!
    # -----------------------------------------------------------------------
    $nbp12a = Run-Check "neg_bp12a_rec_arr_eq.clef" @"
module NegBp12a
type HasArr = { A: int array }
type OuterArrEq = { H1: HasArr; H2: HasArr } invariant (H1 = H2)
"@
    $nbp12b = Run-Check "neg_bp12b_opt_arr_eq.clef" @"
module NegBp12b
type OuterOptArrEq = { O1: int array option; O2: int array option } invariant (O1 = O2)
"@
    if ($nbp12a.ExitCode -ne 0 -and ($nbp12a.Output -match "CCS8489") -and
        $nbp12b.ExitCode -ne 0 -and ($nbp12b.Output -match "CCS8489")) {
        Pass "NEG-BP12 CCS8489 rejects nested record/option containing Array under structural equality in type invariants"
    } else {
        Fail "NEG-BP12 CCS8489 nested array equality bypass!" "a=$($nbp12a.ExitCode) outA=$($nbp12a.Output) b=$($nbp12b.ExitCode) outB=$($nbp12b.Output)"
    }

    # -----------------------------------------------------------------------
    # STAGE 5B-2b Solver Rules: Record-alias field-length coupling & symbolic modulo upper bound (`0 <= x % n < n`)
    # -----------------------------------------------------------------------
    $recAliasPosSrc = @'
module RecAliasModPos

type Inner =
    { A: int array
      B: int array }
    invariant (A.Length = B.Length)

type Outer =
    { mutable Rows: Inner }

let appendViaAlias (o: Outer) (k: int) : int =
    ensure fun r -> r = -1 || r < o.Rows.A.Length
    if k < 0 then -1
    else
        let r = o.Rows
        if k >= r.A.Length then -1
        else
            r.A.[k] <- 1
            r.B.[k] <- 2
            k

let readViaAlias (o: Outer) (k: int) : int =
    require (0 <= k && k < o.Rows.A.Length)
    let r = o.Rows
    r.A.[k] + r.B.[k]

let modBucket (a: int array) (site: int) : int =
    let n = a.Length
    if site < 0 || n <= 0 then -1
    else
        let b = site % n
        a.[b]

[<EntryPoint>]
let main _ = 0
'@
    $raPos = Run-Check "pos_rec_alias_and_mod.clef" $recAliasPosSrc @("--shadow-kernel")
    if ($raPos.ExitCode -eq 0 -and $raPos.Pending -eq 0 -and $raPos.ShadowOk) {
        Pass "WAVE1-SOLVER-POS record-alias field-length coupling + symbolic modulo bounds (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "WAVE1-SOLVER-POS record-alias/mod failed!" "rc=$($raPos.ExitCode) pend=$($raPos.Pending) shadow=$($raPos.ShadowOk) out=$($raPos.Output)"
    }

    $recAliasNegSrc = @'
module RecAliasNeg

type Inner =
    { A: int array
      B: int array }
    invariant (A.Length = B.Length)

type Outer =
    { mutable Rows: Inner }

let badMutateAfterAlias (o: Outer) (k: int) : int =
    ensure fun r -> r = -1 || r < o.Rows.A.Length
    if k < 0 || k >= o.Rows.A.Length then -1
    else
        let r = o.Rows
        o.Rows <- { A = Array.zeroCreate 0; B = Array.zeroCreate 0 }
        r.A.[k] <- 1
        k

[<EntryPoint>]
let main _ = 0
'@
    $raNeg = Run-Check "neg_rec_alias_mutated.clef" $recAliasNegSrc
    if ($raNeg.ExitCode -ne 0 -and ($raNeg.Output -match "CCS8483")) {
        Pass "WAVE1-SOLVER-NEG1 mutable field reassignment after record alias rejected fail-closed (CCS8483)"
    } else {
        Fail "WAVE1-SOLVER-NEG1 mutable field reassignment after record alias was NOT rejected!" "rc=$($raNeg.ExitCode) out=$($raNeg.Output)"
    }

    $modNegSrc = @'
module ModNeg
let badModNeg (a: int array) (site: int) : int =
    let n = a.Length
    if n <= 0 then -1
    else
        let b = site % n
        a.[b]
[<EntryPoint>]
let main _ = 0
'@
    $modNeg = Run-Check "neg_mod_signed.clef" $modNegSrc
    if ($modNeg.Pending -ge 1) {
        Pass "WAVE1-SOLVER-NEG2 possibly-negative modulo index stays unsettled (pending=$($modNeg.Pending))"
    } else {
        Fail "WAVE1-SOLVER-NEG2 possibly-negative modulo index was falsely discharged!" "rc=$($modNeg.ExitCode) pend=$($modNeg.Pending) out=$($modNeg.Output)"
    }

    # -----------------------------------------------------------------------
    # -----------------------------------------------------------------------
    # STAGE 5B Wave 2A: ProofKernel Soundness Fix + 4 General Solver Rules (POS & NEG)
    # -----------------------------------------------------------------------
    # Soundness fix (feRewriteQAndIdxVar drops stale relations on oldKey when rewriting loop-mutated var)
    $w2aSndNeg = Run-Check "neg_w2a_rewrite_stale_rel.clef" @'
module NegW2aRewriteStaleRel

let badLoopShift (a: int array) (i0: int) : int =
    require (0 <= i0 && i0 < a.Length)
    let mutable x = i0
    let mutable k = 0
    while k < 2 do
        invariant (0 <= k && k <= 2)
        decreases (2 - k)
        x <- x + 5
        k <- k + 1
    a.[x]

[<EntryPoint>]
let main _ = 0
'@
    if ($w2aSndNeg.Pending -ge 1 -or ($w2aSndNeg.ExitCode -ne 0 -and ($w2aSndNeg.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2A-SOUNDNESS-NEG mutated loop var drops stale pre-loop relations (rc=$($w2aSndNeg.ExitCode), pend=$($w2aSndNeg.Pending))"
    } else {
        Fail "WAVE2A-SOUNDNESS-NEG mutated loop var falsely retained pre-loop bound!" "rc=$($w2aSndNeg.ExitCode) pend=$($w2aSndNeg.Pending) out=$($w2aSndNeg.Output)"
    }

    # Rule #1: Relational lower-bound closure for constant/upper-bounded ccArrIdxLtLen
    $w2aR1Pos = Run-Check "pos_w2a_rule1_rel_ltlen.clef" @'
module PosW2aRule1RelLtLen

let readViaMid (a: int array) (n: int) : int =
    require (n >= 5 && n <= a.Length)
    a.[0] + a.[4]

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 5 && argv.Length < 1000 then argv.Length else 5
    let a : int array = Array.zeroCreate n
    readViaMid a n
'@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($w2aR1Pos.ExitCode -eq 0 -and $w2aR1Pos.Pending -eq 0 -and $w2aR1Pos.ShadowOk) {
        Pass "WAVE2A-RULE1-POS relational lower-bound closure for ccArrIdxLtLen (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "WAVE2A-RULE1-POS relational ltLen failed!" "rc=$($w2aR1Pos.ExitCode) pend=$($w2aR1Pos.Pending) shadow=$($w2aR1Pos.ShadowOk) out=$($w2aR1Pos.Output)"
    }

    $w2aR1Neg = Run-Check "neg_w2a_rule1_rel_ltlen.clef" @'
module NegW2aRule1RelLtLen

let readViaMidOffByOne (a: int array) (n: int) : int =
    require (n >= 4 && n <= a.Length)
    a.[4]

[<EntryPoint>]
let main _ = 0
'@
    if ($w2aR1Neg.Pending -ge 1 -or ($w2aR1Neg.ExitCode -ne 0 -and ($w2aR1Neg.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2A-RULE1-NEG off-by-one relational ltLen stays unsettled (rc=$($w2aR1Neg.ExitCode), pend=$($w2aR1Neg.Pending))"
    } else {
        Fail "WAVE2A-RULE1-NEG off-by-one relational ltLen falsely discharged!" "rc=$($w2aR1Neg.ExitCode) pend=$($w2aR1Neg.Pending) out=$($w2aR1Neg.Output)"
    }

    # Rule #2: Relational lower-bound closure for ge0
    $w2aR2Pos = Run-Check "pos_w2a_rule2_rel_ge0.clef" @'
module PosW2aRule2RelGe0

let readRelGe0 (a: int array) (lo: int) (idx: int) : int =
    require (lo >= 2 && lo <= idx && idx < a.Length)
    a.[idx - 2]

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 4 && argv.Length < 1000 then argv.Length else 4
    let a : int array = Array.zeroCreate n
    readRelGe0 a 2 3
'@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($w2aR2Pos.ExitCode -eq 0 -and $w2aR2Pos.Pending -eq 0 -and $w2aR2Pos.ShadowOk) {
        Pass "WAVE2A-RULE2-POS relational lower-bound closure for ge0 (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "WAVE2A-RULE2-POS relational ge0 failed!" "rc=$($w2aR2Pos.ExitCode) pend=$($w2aR2Pos.Pending) shadow=$($w2aR2Pos.ShadowOk) out=$($w2aR2Pos.Output)"
    }

    $w2aR2Neg = Run-Check "neg_w2a_rule2_rel_ge0.clef" @'
module NegW2aRule2RelGe0

let readRelGe0OffByOne (a: int array) (lo: int) (idx: int) : int =
    require (lo >= 1 && lo <= idx && idx < a.Length)
    a.[idx - 2]

[<EntryPoint>]
let main _ = 0
'@
    if ($w2aR2Neg.Pending -ge 1 -or ($w2aR2Neg.ExitCode -ne 0 -and ($w2aR2Neg.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2A-RULE2-NEG off-by-one relational ge0 stays unsettled (rc=$($w2aR2Neg.ExitCode), pend=$($w2aR2Neg.Pending))"
    } else {
        Fail "WAVE2A-RULE2-NEG off-by-one relational ge0 falsely discharged!" "rc=$($w2aR2Neg.ExitCode) pend=$($w2aR2Neg.Pending) out=$($w2aR2Neg.Output)"
    }

    # Rule #3: BoundsModeShift closed-world unreachable-caller filtering
    $w2aR3Pos = Run-Check "pos_w2a_rule3_dead_caller.clef" @'
module PosW2aRule3DeadCaller

let helperGet (a: int array) (i: int) : int =
    a.[i]

let deadBadCaller (a: int array) (bad: int) : int =
    helperGet a bad

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let a : int array = Array.zeroCreate n
    if argv.Length >= 0 && argv.Length < a.Length then helperGet a argv.Length else 0
'@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($w2aR3Pos.ExitCode -eq 0 -and $w2aR3Pos.Pending -eq 0 -and $w2aR3Pos.ShadowOk) {
        Pass "WAVE2A-RULE3-POS closed-world unreachable caller ignored during BoundsModeShift (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "WAVE2A-RULE3-POS unreachable caller filtering failed!" "rc=$($w2aR3Pos.ExitCode) pend=$($w2aR3Pos.Pending) shadow=$($w2aR3Pos.ShadowOk) out=$($w2aR3Pos.Output)"
    }

    $w2aR3Neg = Run-Check "neg_w2a_rule3_live_bad_caller.clef" @'
module NegW2aRule3LiveBadCaller

let helperGet (a: int array) (i: int) : int =
    a.[i]

let liveBadCaller (a: int array) (bad: int) : int =
    helperGet a bad

[<EntryPoint>]
let main (argv: string array) : int =
    let a : int array = Array.zeroCreate 4
    liveBadCaller a argv.Length
'@
    if ($w2aR3Neg.Pending -ge 1) {
        Pass "WAVE2A-RULE3-NEG reachable unchecked caller still blocks BoundsModeShift discharge (pend=$($w2aR3Neg.Pending))"
    } else {
        Fail "WAVE2A-RULE3-NEG reachable bad caller was falsely discharged!" "rc=$($w2aR3Neg.ExitCode) pend=$($w2aR3Neg.Pending) out=$($w2aR3Neg.Output)"
    }

    # Rule #4: AssignVar self-shift relational preservation (vh <- vh + off)
    $w2aR4Pos = Run-Check "pos_w2a_rule4_self_shift.clef" @'
module PosW2aRule4SelfShift

let writeThree (a: int array) (p0: int) : int =
    if p0 >= 0 && p0 <= a.Length - 3 then
        let mutable p = p0
        a.[p] <- 1
        p <- p + 1
        a.[p] <- 2
        p <- p + 1
        a.[p] <- 3
        p
    else -1

[<EntryPoint>]
let main _ =
    let a : int array = Array.zeroCreate 8
    writeThree a 2
'@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($w2aR4Pos.ExitCode -eq 0 -and $w2aR4Pos.Pending -eq 0 -and $w2aR4Pos.ShadowOk) {
        Pass "WAVE2A-RULE4-POS AssignVar self-shift relational preservation (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "WAVE2A-RULE4-POS AssignVar self-shift failed!" "rc=$($w2aR4Pos.ExitCode) pend=$($w2aR4Pos.Pending) shadow=$($w2aR4Pos.ShadowOk) out=$($w2aR4Pos.Output)"
    }

    $w2aR4Neg = Run-Check "neg_w2a_rule4_self_shift_oob.clef" @'
module NegW2aRule4SelfShiftOob

let writeThreeOob (a: int array) (p0: int) : int =
    if p0 >= 0 && p0 <= a.Length - 2 then
        let mutable p = p0
        a.[p] <- 1
        p <- p + 1
        a.[p] <- 2
        p <- p + 1
        a.[p] <- 3
        p
    else -1

[<EntryPoint>]
let main _ = 0
'@
    if ($w2aR4Neg.Pending -ge 1 -or ($w2aR4Neg.ExitCode -ne 0 -and ($w2aR4Neg.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2A-RULE4-NEG off-by-one self-shift write stays unsettled (rc=$($w2aR4Neg.ExitCode), pend=$($w2aR4Neg.Pending))"
    } else {
        Fail "WAVE2A-RULE4-NEG off-by-one self-shift write falsely discharged!" "rc=$($w2aR4Neg.ExitCode) pend=$($w2aR4Neg.Pending) out=$($w2aR4Neg.Output)"
    }

    # Rule #4 Soundness Regression: self-shift MUST NOT resurrect dropped `a.[x]` relational edges!
    $w2aR4IdxNeg = Run-Check "neg_w2a_rule4_self_shift_arridx.clef" @'
module NegW2aRule4SelfShiftArrIdx

let badOob (a: int array) (b: int array) : int =
    require (a.Length >= 4 && b.Length = 2)
    let mutable x = 1
    if x <= a.[x] && a.[x] <= x then
        x <- x + 1
        prove (0 <= a.[x] && a.[x] < b.Length)
        b.[a.[x]]
    else 0

[<EntryPoint>]
let main _ =
    let a = mutable [ 0; 1; 999; 0 ]
    let b = mutable [ 10; 20 ]
    badOob a b
'@
    if ($w2aR4IdxNeg.ExitCode -ne 0 -and ($w2aR4IdxNeg.Output -match "CCS8483|CCS8482")) {
        Pass "WAVE2A-RULE4-NEG-ARRIDX self-shift does not resurrect dropped a.[x] relation (rc=$($w2aR4IdxNeg.ExitCode))"
    } else {
        Fail "WAVE2A-RULE4-NEG-ARRIDX self-shift falsely resurrected dropped a.[x] relation!" "rc=$($w2aR4IdxNeg.ExitCode) pend=$($w2aR4IdxNeg.Pending) out=$($w2aR4IdxNeg.Output)"
    }

    # Rule #4 Soundness Regression: negative shift & offset index `a.[x + 1]` MUST NOT resurrect!
    $w2aR4OffNeg = Run-Check "neg_w2a_rule4_self_shift_idxoff.clef" @'
module NegW2aRule4SelfShiftIdxOff

let badOff (a: int array) : int =
    require (a.Length >= 5)
    let mutable x = 1
    if a.[x + 1] <= x then
        x <- x + 1
        prove (a.[x + 1] <= x - 1)
        0
    else 0

[<EntryPoint>]
let main _ =
    let a = mutable [ 0; 0; 1; 999; 0 ]
    badOff a
'@
    if ($w2aR4OffNeg.ExitCode -ne 0 -and ($w2aR4OffNeg.Output -match "CCS8483|CCS8482")) {
        Pass "WAVE2A-RULE4-NEG-ARRIDX-OFF self-shift does not resurrect dropped a.[x+1] relation (rc=$($w2aR4OffNeg.ExitCode))"
    } else {
        Fail "WAVE2A-RULE4-NEG-ARRIDX-OFF self-shift falsely resurrected dropped a.[x+1] relation!" "rc=$($w2aR4OffNeg.ExitCode) pend=$($w2aR4OffNeg.Pending) out=$($w2aR4OffNeg.Output)"
    }

    # Rule #3 Soundness Regression: caller reachable from [<JsExportDefault>] MUST NOT be treated as dead!
    $w2aR3JsNeg = Run-Check "neg_w2a_rule3_jsexport_reach.clef" @'
module NegW2aRule3JsExportReach

let helper (a: int array) (idx: int) : int =
    a.[idx]

let badCaller (a: int array) : int =
    helper a 99

[<JsExportDefault>]
let jsEntry (a: int array) : int =
    badCaller a

[<EntryPoint>]
let main _ =
    let a = mutable [ 10; 20 ]
    helper a 0
'@
    if ($w2aR3JsNeg.Pending -ge 1) {
        Pass "WAVE2A-RULE3-NEG-JSEXPORT [<JsExportDefault>] caller keeps helper unsettled (pend=$($w2aR3JsNeg.Pending))"
    } else {
        Fail "WAVE2A-RULE3-NEG-JSEXPORT [<JsExportDefault>] caller was falsely treated as dead!" "rc=$($w2aR3JsNeg.ExitCode) pend=$($w2aR3JsNeg.Pending) out=$($w2aR3JsNeg.Output)"
    }

    # Rule #3 Soundness Regression: caller reachable from [<JsHostClass>] MUST NOT be treated as dead!
    $w2aR3HostNeg = Run-Check "neg_w2a_rule3_jshost_reach.clef" @'
module NegW2aRule3JsHostReach

let helper (a: int array) (idx: int) : int =
    a.[idx]

let badCaller (a: int array) : int =
    helper a 99

[<JsHostClass>]
let jsHostFn (a: int array) : int =
    badCaller a

[<EntryPoint>]
let main _ =
    let a = mutable [ 10; 20 ]
    helper a 0
'@
    if ($w2aR3HostNeg.Pending -ge 1) {
        Pass "WAVE2A-RULE3-NEG-JSHOST [<JsHostClass>] caller keeps helper unsettled (pend=$($w2aR3HostNeg.Pending))"
    } else {
        Fail "WAVE2A-RULE3-NEG-JSHOST [<JsHostClass>] caller was falsely treated as dead!" "rc=$($w2aR3HostNeg.ExitCode) pend=$($w2aR3HostNeg.Pending) out=$($w2aR3HostNeg.Output)"
    }

    # SyntaxKinds.strContains O(1)-stack iterative regression (must not stack overflow on 30KB string)
    $w2aStrFile = Join-Path $tmpDir "pos_w2a_strcontains_30kb.clef"
    $w2aStrExe = Join-Path $tmpDir "pos_w2a_strcontains_30kb.exe"
    Set-Content -Path $w2aStrFile -Encoding UTF8 -Value @'
module PosW2aStrContains30Kb

let strContains (s: string) (sub: string) : bool =
    let sl = s.Length
    let bl = sub.Length
    if bl = 0 then true
    elif bl > sl then false
    else
        let lim = sl - bl
        let mutable i = 0
        let mutable found = false
        while i <= lim && not found do
            invariant (0 <= i && i <= lim + 1)
            decreases (lim + 1 - i)
            let mutable j = 0
            let mutable k = i
            let mutable m = true
            while j < bl && k < sl && m do
                invariant (0 <= j && j <= bl && i <= k && k <= sl)
                decreases (bl - j)
                if int s.[k] <> int sub.[j] then m <- false
                j <- j + 1
                k <- k + 1
            if m && j = bl then found <- true
            i <- i + 1
        found

[<EntryPoint>]
let main _ =
    let buf : int array = Array.create 30000 65
    let big = String.fromBytes buf 30000
    if strContains big "ZZZ" then 1
    elif strContains big "AAA" then 0
    else 2
'@
    $strBuildOut = (& $ClefExe compile $w2aStrFile -o $w2aStrExe --no-cache 2>&1 | Out-String)
    $strBuildRc = $LASTEXITCODE
    $strRunRc = -1
    if ($strBuildRc -eq 0 -and (Test-Path $w2aStrExe)) {
        & $w2aStrExe | Out-Null
        $strRunRc = $LASTEXITCODE
    }
    if ($strBuildRc -eq 0 -and $strRunRc -eq 0) {
        Pass "WAVE2A-STRCONTAINS-ITERATIVE O(1)-stack strContains succeeds on 30KB string without stack overflow"
    } else {
        Fail "WAVE2A-STRCONTAINS-ITERATIVE failed!" "buildRc=$strBuildRc runRc=$strRunRc out=$strBuildOut"
    }

    # -----------------------------------------------------------------------
    # STAGE 5B Wave 2B-1 General Solver Rules R2G (Min/Max join, Lazy SoA Length join, Band upper-bound)
    # -----------------------------------------------------------------------
    $w2b1MinMaxPos = Run-Check "pos_w2b1_minmax_soa_band.clef" @'
module PosW2b1MinMaxSoaBand

type TwinSoA =
    { A: int array
      B: int array }
    invariant (B.Length = A.Length)

let testMinMaxJoin (a: int array) (n: int) : int =
    require (a.Length > 0)
    let lo = max 0 n
    let hi = min lo (a.Length - 1)
    a.[hi]

let testLazySoaJoin (t: TwinSoA) (flag: int) (i: int) : int =
    let lim = if flag <> 0 then t.A.Length else t.B.Length
    if i >= 0 && i < lim then t.A.[i] + t.B.[i]
    else 0

let testBandUpperBound (a: int array) (x: int) : int =
    require (a.Length >= 256)
    let idx = x &&& 255
    let mutable k = 0
    k <- x &&& 127
    a.[idx] + a.[k]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 256
    let b = Array.zeroCreate 256
    let t : TwinSoA = { A = a; B = b }
    testMinMaxJoin a 5 + testLazySoaJoin t 1 3 + testBandUpperBound a 999
'@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($w2b1MinMaxPos.ExitCode -eq 0 -and $w2b1MinMaxPos.Pending -eq 0 -and $w2b1MinMaxPos.ShadowOk) {
        Pass "WAVE2B1-RULES-POS Min/Max branch join + lazy SoA length join + Band non-negative upper bound (pending=0, shadow OK)"
    } else {
        Fail "WAVE2B1-RULES-POS failed!" "rc=$($w2b1MinMaxPos.ExitCode) pend=$($w2b1MinMaxPos.Pending) shadow=$($w2b1MinMaxPos.ShadowOk) out=$($w2b1MinMaxPos.Output)"
    }

    # Negative: Band with negative mask MUST NOT assume >= 0 or <= mask
    $w2b1BandNegMask = Run-Check "neg_w2b1_band_neg_mask.clef" @'
module NegW2b1BandNegMask

let badNegMask (a: int array) (x: int) : int =
    require (a.Length >= 16)
    let idx = x &&& (-1)
    a.[idx]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 16
    badNegMask a (-5)
'@
    if ($w2b1BandNegMask.Pending -ge 1 -or ($w2b1BandNegMask.ExitCode -ne 0 -and ($w2b1BandNegMask.Output -match "CCS8483|CCS8482|CCS8350"))) {
        Pass "WAVE2B1-BAND-NEG-MASK negative mask (-1) stays unsettled (rc=$($w2b1BandNegMask.ExitCode), pend=$($w2b1BandNegMask.Pending))"
    } else {
        Fail "WAVE2B1-BAND-NEG-MASK negative mask falsely discharged!" "rc=$($w2b1BandNegMask.ExitCode) pend=$($w2b1BandNegMask.Pending) out=$($w2b1BandNegMask.Output)"
    }

    # Negative: Band with off-by-one mask (mask = a.Length) MUST NOT discharge a.[x &&& a.Length]
    $w2b1BandOob = Run-Check "neg_w2b1_band_oob.clef" @'
module NegW2b1BandOob

let badOobMask (a: int array) (x: int) : int =
    require (a.Length = 16)
    let idx = x &&& 16
    a.[idx]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 16
    badOobMask a 31
'@
    if ($w2b1BandOob.Pending -ge 1 -or ($w2b1BandOob.ExitCode -ne 0 -and ($w2b1BandOob.Output -match "CCS8483|CCS8482|CCS8350"))) {
        Pass "WAVE2B1-BAND-NEG-OOB mask == a.Length stays unsettled (rc=$($w2b1BandOob.ExitCode), pend=$($w2b1BandOob.Pending))"
    } else {
        Fail "WAVE2B1-BAND-NEG-OOB mask == a.Length falsely discharged!" "rc=$($w2b1BandOob.ExitCode) pend=$($w2b1BandOob.Pending) out=$($w2b1BandOob.Output)"
    }

    # Negative: AssignVar Band MUST NOT resurrect stale relation on mutated variable
    $w2b1BandAssignNeg = Run-Check "neg_w2b1_band_assign_stale.clef" @'
module NegW2b1BandAssignStale

let badAssignStale (a: int array) (x: int) : int =
    require (a.Length = 8)
    let mutable m = 3
    m <- x &&& 15
    a.[m]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 8
    badAssignStale a 15
'@
    if ($w2b1BandAssignNeg.Pending -ge 1 -or ($w2b1BandAssignNeg.ExitCode -ne 0 -and ($w2b1BandAssignNeg.Output -match "CCS8483|CCS8482|CCS8350"))) {
        Pass "WAVE2B1-BAND-NEG-ASSIGN AssignVar with mask 15 on len 8 stays unsettled (rc=$($w2b1BandAssignNeg.ExitCode), pend=$($w2b1BandAssignNeg.Pending))"
    } else {
        Fail "WAVE2B1-BAND-NEG-ASSIGN AssignVar falsely discharged!" "rc=$($w2b1BandAssignNeg.ExitCode) pend=$($w2b1BandAssignNeg.Pending) out=$($w2b1BandAssignNeg.Output)"
    }

    # Negative: min(x, a.Length) can equal a.Length (off-by-one) -> MUST NOT discharge a.[hi]
    $w2b1MinOob = Run-Check "neg_w2b1_min_oob.clef" @'
module NegW2b1MinOob

let badMinOob (a: int array) (n: int) : int =
    require (a.Length > 0)
    let lo = max 0 n
    let hi = min lo a.Length
    a.[hi]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 4
    badMinOob a 10
'@
    if ($w2b1MinOob.Pending -ge 1 -or ($w2b1MinOob.ExitCode -ne 0 -and ($w2b1MinOob.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-MINMAX-NEG-OOB min(max(0, n), a.Length) off-by-one stays unsettled (rc=$($w2b1MinOob.ExitCode), pend=$($w2b1MinOob.Pending))"
    } else {
        Fail "WAVE2B1-MINMAX-NEG-OOB off-by-one min falsely discharged!" "rc=$($w2b1MinOob.ExitCode) pend=$($w2b1MinOob.Pending) out=$($w2b1MinOob.Output)"
    }

    # Wave 2B-1 Review Soundness Regressions:
    # 1. Min/Max with overflowing arithmetic operands MUST NOT discharge ArrBounds or false ensures
    $w2b1MinOvfLet = Run-Check "neg_w2b1_min_ovf_let.clef" @'
module NegW2b1MinOvfLet

let badMinOvf (a: int array) (y: int) : int =
    require (a.Length > 0 && y >= 0)
    let m = min (a.Length - 1) (y + 1)
    a.[m]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    let big = (1 <<< 62) + ((1 <<< 62) - 1)
    if big >= 0 then badMinOvf a big else 0
'@
    if ($w2b1MinOvfLet.Pending -ge 1 -or ($w2b1MinOvfLet.ExitCode -ne 0 -and ($w2b1MinOvfLet.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-MIN-OVERFLOW-LET min(a.Length-1, y+1) wraparound stays unsettled (rc=$($w2b1MinOvfLet.ExitCode), pend=$($w2b1MinOvfLet.Pending))"
    } else {
        Fail "WAVE2B1-MIN-OVERFLOW-LET overflowing min falsely discharged!" "rc=$($w2b1MinOvfLet.ExitCode) pend=$($w2b1MinOvfLet.Pending) out=$($w2b1MinOvfLet.Output)"
    }

    $w2b1MinOvfAsg = Run-Check "neg_w2b1_min_ovf_asg.clef" @'
module NegW2b1MinOvfAsg

let badMinOvfAsg (a: int array) (y: int) : int =
    require (a.Length = 10 && y >= 0)
    let mutable m = 0
    m <- min 5 (y + 1)
    a.[m]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    let big = (1 <<< 62) + ((1 <<< 62) - 1)
    if big >= 0 then badMinOvfAsg a big else 0
'@
    if ($w2b1MinOvfAsg.Pending -ge 1 -or ($w2b1MinOvfAsg.ExitCode -ne 0 -and ($w2b1MinOvfAsg.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-MIN-OVERFLOW-ASG AssignVar min(5, y+1) wraparound stays unsettled (rc=$($w2b1MinOvfAsg.ExitCode), pend=$($w2b1MinOvfAsg.Pending))"
    } else {
        Fail "WAVE2B1-MIN-OVERFLOW-ASG overflowing AssignVar min falsely discharged!" "rc=$($w2b1MinOvfAsg.ExitCode) pend=$($w2b1MinOvfAsg.Pending) out=$($w2b1MinOvfAsg.Output)"
    }

    $w2b1MaxUdfLet = Run-Check "neg_w2b1_max_udf_let.clef" @'
module NegW2b1MaxUdfLet

let badMaxUdf (a: int array) (y: int) : int =
    require (a.Length > 0 && y <= a.Length - 1)
    let m = max 0 (y - 1)
    a.[m]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    let neg = 0 - (1 <<< 62) - (1 <<< 62)
    if neg <= a.Length - 1 then badMaxUdf a neg else 0
'@
    if ($w2b1MaxUdfLet.Pending -ge 1 -or ($w2b1MaxUdfLet.ExitCode -ne 0 -and ($w2b1MaxUdfLet.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-MAX-UNDERFLOW-LET max(0, y-1) underflow stays unsettled (rc=$($w2b1MaxUdfLet.ExitCode), pend=$($w2b1MaxUdfLet.Pending))"
    } else {
        Fail "WAVE2B1-MAX-UNDERFLOW-LET underflowing max falsely discharged!" "rc=$($w2b1MaxUdfLet.ExitCode) pend=$($w2b1MaxUdfLet.Pending) out=$($w2b1MaxUdfLet.Output)"
    }

    $w2b1MinNegMin = Run-Check "neg_w2b1_min_negmin.clef" @'
module NegW2b1MinNegMin

let badMinNeg (a: int array) (y: int) : int =
    require (a.Length = 10 && y <= 0)
    let m = min 5 (-y)
    a.[m]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    let neg = 0 - (1 <<< 62) - (1 <<< 62)
    if neg <= 0 then badMinNeg a neg else 0
'@
    if ($w2b1MinNegMin.Pending -ge 1 -or ($w2b1MinNegMin.ExitCode -ne 0 -and ($w2b1MinNegMin.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-MIN-NEGMIN-LET min(5, -INT64_MIN) stays unsettled (rc=$($w2b1MinNegMin.ExitCode), pend=$($w2b1MinNegMin.Pending))"
    } else {
        Fail "WAVE2B1-MIN-NEGMIN-LET min(5, -y) falsely discharged!" "rc=$($w2b1MinNegMin.ExitCode) pend=$($w2b1MinNegMin.Pending) out=$($w2b1MinNegMin.Output)"
    }

    $w2b1MinEns = Run-Check "neg_w2b1_min_ovf_ensure.clef" @'
module NegW2b1MinOvfEnsure

let badMinEnsure (y: int) : int =
    require (y >= 0)
    ensure (fun r -> r >= 0)
    let m = min 5 (y + 1)
    m

[<EntryPoint>]
let main _ =
    let big = (1 <<< 62) + ((1 <<< 62) - 1)
    if big >= 0 then badMinEnsure big else 0
'@
    if ($w2b1MinEns.ExitCode -ne 0 -and ($w2b1MinEns.Output -match "CCS8483|PostconditionUnsettled")) {
        Pass "WAVE2B1-MIN-OVERFLOW-ENSURE unsound ensure on min(5, y+1) rejected (rc=$($w2b1MinEns.ExitCode))"
    } else {
        Fail "WAVE2B1-MIN-OVERFLOW-ENSURE false ensure on overflowing min proved!" "rc=$($w2b1MinEns.ExitCode) out=$($w2b1MinEns.Output)"
    }

    $w2b1MinInIf = Run-Check "neg_w2b1_min_in_if_ovf.clef" @'
module NegW2b1MinInIfOvf

let badMinInIf (a: int array) (y: int) (c: bool) : int =
    require (a.Length = 10 && y >= 0)
    let m = if c then min 5 (y + 1) else 0
    a.[m]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    let big = (1 <<< 62) + ((1 <<< 62) - 1)
    if big >= 0 then badMinInIf a big true else 0
'@
    if ($w2b1MinInIf.Pending -ge 1 -or ($w2b1MinInIf.ExitCode -ne 0 -and ($w2b1MinInIf.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-MIN-IN-IF-OVERFLOW if c then min 5 (y+1) else 0 stays unsettled (rc=$($w2b1MinInIf.ExitCode), pend=$($w2b1MinInIf.Pending))"
    } else {
        Fail "WAVE2B1-MIN-IN-IF-OVERFLOW nested min overflow falsely discharged!" "rc=$($w2b1MinInIf.ExitCode) pend=$($w2b1MinInIf.Pending) out=$($w2b1MinInIf.Output)"
    }

    # 2. Post-evaluation mutation in Band & Min/Max operands MUST NOT use post-mutation values for earlier operands
    $w2b1BandPostLet = Run-Check "neg_w2b1_band_post_let.clef" @'
module NegW2b1BandPostLet

let badBandPost (a: int array) : int =
    require (a.Length = 10)
    let mutable m = 99
    let idx = m &&& (m <- 3; -1)
    a.[idx]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    badBandPost a
'@
    if ($w2b1BandPostLet.Pending -ge 1 -or ($w2b1BandPostLet.ExitCode -ne 0 -and ($w2b1BandPostLet.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-BAND-POST-EVAL-LET m &&& (m <- 3; -1) stays unsettled (rc=$($w2b1BandPostLet.ExitCode), pend=$($w2b1BandPostLet.Pending))"
    } else {
        Fail "WAVE2B1-BAND-POST-EVAL-LET post-eval mutation in Band Let falsely discharged!" "rc=$($w2b1BandPostLet.ExitCode) pend=$($w2b1BandPostLet.Pending) out=$($w2b1BandPostLet.Output)"
    }

    $w2b1BandPostAsg = Run-Check "neg_w2b1_band_post_asg.clef" @'
module NegW2b1BandPostAsg

let badBandPostAsg (a: int array) : int =
    require (a.Length = 10)
    let mutable m = 99
    let mutable idx = 0
    idx <- m &&& (m <- 3; -1)
    a.[idx]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    badBandPostAsg a
'@
    if ($w2b1BandPostAsg.Pending -ge 1 -or ($w2b1BandPostAsg.ExitCode -ne 0 -and ($w2b1BandPostAsg.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-BAND-POST-EVAL-ASG AssignVar m &&& (m <- 3; -1) stays unsettled (rc=$($w2b1BandPostAsg.ExitCode), pend=$($w2b1BandPostAsg.Pending))"
    } else {
        Fail "WAVE2B1-BAND-POST-EVAL-ASG post-eval mutation in Band AssignVar falsely discharged!" "rc=$($w2b1BandPostAsg.ExitCode) pend=$($w2b1BandPostAsg.Pending) out=$($w2b1BandPostAsg.Output)"
    }

    $w2b1BandPostSym = Run-Check "neg_w2b1_band_post_sym.clef" @'
module NegW2b1BandPostSym

let badBandPostSym (a: int array) (x: int) : int =
    require (a.Length > 0)
    let mutable m = a.Length + 5
    let idx = m &&& (m <- 0; x)
    a.[idx]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    badBandPostSym a (-1)
'@
    if ($w2b1BandPostSym.Pending -ge 1 -or ($w2b1BandPostSym.ExitCode -ne 0 -and ($w2b1BandPostSym.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-BAND-POST-EVAL-SYM symbolic m &&& (m <- 0; x) stays unsettled (rc=$($w2b1BandPostSym.ExitCode), pend=$($w2b1BandPostSym.Pending))"
    } else {
        Fail "WAVE2B1-BAND-POST-EVAL-SYM symbolic post-eval mutation in Band falsely discharged!" "rc=$($w2b1BandPostSym.ExitCode) pend=$($w2b1BandPostSym.Pending) out=$($w2b1BandPostSym.Output)"
    }

    $w2b1MinPostMut = Run-Check "neg_w2b1_min_post_mut.clef" @'
module NegW2b1MinPostMut

let badMinPostMut (a: int array) : int =
    require (a.Length = 10)
    let k = 5
    let mutable m = -5
    let r = min m (m <- 3; k)
    a.[r]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    badMinPostMut a
'@
    if ($w2b1MinPostMut.Pending -ge 1 -or ($w2b1MinPostMut.ExitCode -ne 0 -and ($w2b1MinPostMut.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-MIN-POST-EVAL-MUT min m (m <- 3; k) stays unsettled (rc=$($w2b1MinPostMut.ExitCode), pend=$($w2b1MinPostMut.Pending))"
    } else {
        Fail "WAVE2B1-MIN-POST-EVAL-MUT post-eval mutation in min falsely discharged!" "rc=$($w2b1MinPostMut.ExitCode) pend=$($w2b1MinPostMut.Pending) out=$($w2b1MinPostMut.Output)"
    }

    $w2b1MaxPostMut = Run-Check "neg_w2b1_max_post_mut.clef" @'
module NegW2b1MaxPostMut

let badMaxPostMut (a: int array) : int =
    require (a.Length = 10)
    let k = 0
    let mutable m = 99
    let r = max m (m <- 3; k)
    a.[r]

[<EntryPoint>]
let main _ =
    let a = Array.zeroCreate 10
    badMaxPostMut a
'@
    if ($w2b1MaxPostMut.Pending -ge 1 -or ($w2b1MaxPostMut.ExitCode -ne 0 -and ($w2b1MaxPostMut.Output -match "CCS8483|CCS8482"))) {
        Pass "WAVE2B1-MAX-POST-EVAL-MUT max m (m <- 3; k) stays unsettled (rc=$($w2b1MaxPostMut.ExitCode), pend=$($w2b1MaxPostMut.Pending))"
    } else {
        Fail "WAVE2B1-MAX-POST-EVAL-MUT post-eval mutation in max falsely discharged!" "rc=$($w2b1MaxPostMut.ExitCode) pend=$($w2b1MaxPostMut.Pending) out=$($w2b1MaxPostMut.Output)"
    }

    # Positive: exact i64 endpoint tightening `x <> INT64_MIN => x >= INT64_MIN + 1` makes `0 - x` and `-x` overflow-safe
    $w2b1Int64MinNeq = Run-Check "pos_w2b1_int64min_neq.clef" @'
module PosW2b1Int64MinNeq

let safeAbsSub (x: int) : int =
    ensure (fun r -> r >= 0)
    if x = -9223372036854775808 then 0
    else if x < 0 then 0 - x else x

let safeAbsNeg (x: int) : int =
    ensure (fun r -> r >= 0)
    if x = -9223372036854775808 then 0
    else if x < 0 then -x else x

[<EntryPoint>]
let main _ =
    safeAbsSub (-42) + safeAbsNeg (-7)
'@ @("--verify-freeze", "--verify-form", "--shadow-kernel")
    if ($w2b1Int64MinNeq.ExitCode -eq 0 -and $w2b1Int64MinNeq.Pending -eq 0 -and $w2b1Int64MinNeq.ShadowOk) {
        Pass "WAVE2B1-INT64MIN-NEQ-POS x <> INT64_MIN discharges 0 - x and -x non-overflow (pending=0, shadow OK)"
    } else {
        Fail "WAVE2B1-INT64MIN-NEQ-POS failed!" "rc=$($w2b1Int64MinNeq.ExitCode) pend=$($w2b1Int64MinNeq.Pending) shadow=$($w2b1Int64MinNeq.ShadowOk) out=$($w2b1Int64MinNeq.Output)"
    }


    # -----------------------------------------------------------------------
    # Wave 2C-2 Soundness Regression (LinScratch / LinMeta4 clobbering across
    # ccJoinBranches -> ccAssumePred on loop-body `x <- if a + b <= c then ...`)
    # -----------------------------------------------------------------------
    $linScratchNegSrc = @"
module Wave2c2LinScratchSoundness

let bad (a: int) (b: int) (c: int) : int =
    require (1 <= a && a <= 10 && 1 <= b && b <= 10 && 1 <= c && c <= 10)
    let mutable x = 0
    while x = 0 do
        invariant (0 <= x && x <= 10)
        x <- if a + b <= c then 1 else 2
        if a = 5 && b = 5 && c = 5 then
            prove (1 = 0)
    x

let main (_args: string array) : int =
    bad 5 5 5
"@
    $linScratchPath = Join-Path $tmpDir "wave2c2_linscratch_neg.clef"
    [System.IO.File]::WriteAllText($linScratchPath, $linScratchNegSrc)
    $outLinScratch = (& $ClefExe compile $linScratchPath --check-only --analysis --no-cache 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0 -and ($outLinScratch -match "CCS8482")) {
        Pass "WAVE2C2-LINSCRATCH-SOUNDNESS loop-body if-assign cannot clobber LinScratch to prove (1 = 0) (CCS8482 refuted)"
    } else {
        Fail "WAVE2C2-LINSCRATCH-SOUNDNESS expected CCS8482 refutation!" "rc=$LASTEXITCODE out=$outLinScratch"
    }


    # -----------------------------------------------------------------------
    # ARCH STAGE A1 — Root Cause #1: Constant-Stride 2D / Linear-Product Indexing (Cardinal Sin #9)
    # -----------------------------------------------------------------------
    $rc1PosSrc = @'
module ArchA1Rc1Pos

let literal K_STRIDE = 15

let rc1_alloc (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 100000 && 0 <= i && i < n && 0 <= j && j < 15)
    let arr : int array = Array.zeroCreate (n * 15)
    let a = arr.[i * 15 + j]
    let b = arr.[15 * i + j]
    let c = arr.[j + i * 15]
    let d = arr.[i * K_STRIDE + j]
    let e = arr.[j + K_STRIDE * i]
    let f = arr.[i * 15 + 3]
    let g = arr.[3 + 15 * i]
    a + b + c + d + e + f + g

let rc1_req (arr: int array) (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 100000 && arr.Length >= n * K_STRIDE && 0 <= i && i <= n - 1 && 0 <= j && j <= K_STRIDE - 1)
    arr.[i * K_STRIDE + j] + arr.[j + i * K_STRIDE]

let rc1_cond_alloc (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 100000 && 0 <= i && i < n && 0 <= j && j < K_STRIDE)
    let arr : int array = Array.zeroCreate (if n > 0 then n * K_STRIDE else 1)
    arr.[i * K_STRIDE + j] + arr.[j + K_STRIDE * i]

let rc1_let_alias_alloc (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 100000 && 0 <= i && i < n && 0 <= j && j < K_STRIDE)
    let sz = n * K_STRIDE
    let arr : int array = Array.zeroCreate sz
    arr.[i * K_STRIDE + j] + arr.[j + K_STRIDE * i]

let rc1_append_let_alias (a: int array) (b: int array) : int array =
    let na = a.Length
    let nb = b.Length
    let tot = na + nb
    if tot <= 0 || (na <= 0 && nb <= 0) then []
    else
        let seed = if na > 0 then a.[0] else b.[0]
        let out = Array.create tot seed
        let mutable j = 0
        while j < nb && na + j < tot do
            invariant (0 <= j && j <= nb)
            decreases (nb - j)
            out.[na + j] <- b.[j]
            j <- j + 1
        out

[<EntryPoint>]
let main _ = 0
'@
    $rc1Pos = Run-Check "pos_arch_a1_rc1_2d_stride.clef" $rc1PosSrc @("--shadow-kernel")
    if ($rc1Pos.ExitCode -eq 0 -and $rc1Pos.Pending -eq 0 -and $rc1Pos.ShadowOk) {
        Pass "ARCH-A1-RC1-POS 2D constant-stride indexing across all commutative/associative spellings + let literal (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "ARCH-A1-RC1-POS failed!" "rc=$($rc1Pos.ExitCode) pend=$($rc1Pos.Pending) shadow=$($rc1Pos.ShadowOk) out=$($rc1Pos.Output.Substring(0, [Math]::Min(600, $rc1Pos.Output.Length)))"
    }

    $rc1Neg1 = Run-Check "neg_arch_a1_rc1_i_oob.clef" @'
module ArchA1Rc1Neg1
let f (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 1000 && 0 <= i && i <= n && 0 <= j && j < 15)
    let arr : int array = Array.zeroCreate (n * 15)
    arr.[i * 15 + j]
[<EntryPoint>]
let main _ = 0
'@
    $rc1Neg2 = Run-Check "neg_arch_a1_rc1_j_oob.clef" @'
module ArchA1Rc1Neg2
let f (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 1000 && 0 <= i && i < n && 0 <= j && j <= 15)
    let arr : int array = Array.zeroCreate (n * 15)
    arr.[i * 15 + j]
[<EntryPoint>]
let main _ = 0
'@
    $rc1Neg3 = Run-Check "neg_arch_a1_rc1_i_neg.clef" @'
module ArchA1Rc1Neg3
let f (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 1000 && -1 <= i && i < n && 0 <= j && j < 15)
    let arr : int array = Array.zeroCreate (n * 15)
    arr.[i * 15 + j]
[<EntryPoint>]
let main _ = 0
'@
    $rc1Neg4 = Run-Check "neg_arch_a1_rc1_j_neg.clef" @'
module ArchA1Rc1Neg4
let f (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 1000 && 0 <= i && i < n && -1 <= j && j < 15)
    let arr : int array = Array.zeroCreate (n * 15)
    arr.[i * 15 + j]
[<EntryPoint>]
let main _ = 0
'@
    $rc1Neg5 = Run-Check "neg_arch_a1_rc1_short_arr.clef" @'
module ArchA1Rc1Neg5
let f (arr: int array) (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 1000 && arr.Length = n * 15 - 1 && 0 <= i && i < n && 0 <= j && j < 15)
    arr.[i * 15 + j]
[<EntryPoint>]
let main _ = 0
'@
    $rc1Neg6 = Run-Check "neg_arch_a1_rc1_k0.clef" @'
module ArchA1Rc1Neg6
let f (arr: int array) (n: int) (i: int) (j: int) : int =
    require (n >= 1 && n <= 1000 && arr.Length = n * 0 && 0 <= i && i < n && 0 <= j && j <= 0)
    arr.[i * 0 + j]
[<EntryPoint>]
let main _ = 0
'@
    if ($rc1Neg1.Pending -ge 1 -and $rc1Neg2.Pending -ge 1 -and $rc1Neg3.Pending -ge 1 -and
        $rc1Neg4.Pending -ge 1 -and $rc1Neg5.Pending -ge 1 -and ($rc1Neg6.Pending -ge 1 -or ($rc1Neg6.ExitCode -ne 0 -and ($rc1Neg6.Output -match "CCS848[23]|violated")))) {
        Pass "ARCH-A1-RC1-NEG all 6 adversarial 2D stride negatives (i=N, j=K, i=-1, j=-1, len=N*K-1, K=0) stay unsettled or violated"
    } else {
        Fail "ARCH-A1-RC1-NEG bypass!" "p1=$($rc1Neg1.Pending) p2=$($rc1Neg2.Pending) p3=$($rc1Neg3.Pending) p4=$($rc1Neg4.Pending) p5=$($rc1Neg5.Pending) p6=$($rc1Neg6.Pending) rc6=$($rc1Neg6.ExitCode)"
    }

    # -----------------------------------------------------------------------
    # ARCH STAGE A1 — Root Cause #2: Array-Length Non-Overflow Axiom (PK_MAX_ARR_LEN) + ccAssumePred Overflow Soundness
    # -----------------------------------------------------------------------
    $rc2PosSrc = @'
module ArchA1Rc2Pos

let rc2_alloc_nplus2 (bs: int array) : int =
    let n = bs.Length
    let out : int array = Array.zeroCreate (if n > 0 then n + 2 else 4)
    out.[0]

let rc2_md_loop (src: int array) (s: int) (e: int) : int =
    if 0 <= s && s < e && e <= src.Length then
        let mutable p = s + 1
        let mutable acc = 0
        while p < e do
            invariant (s + 1 <= p && p <= e)
            decreases (e - p)
            acc <- acc + src.[p]
            p <- p + 1
        acc
    else 0

let rc2_slice_add_bounded (ex: int array) (dStart: int) (dCnt: int) : int =
    if 0 <= dStart && 0 <= dCnt && dStart <= ex.Length && dCnt <= ex.Length && dStart + dCnt <= ex.Length then
        let dEnd = dStart + dCnt
        let mutable i = 0
        let mutable acc = 0
        while i < dCnt do
            invariant (0 <= i && i <= dCnt && dStart + i <= dEnd)
            decreases (dCnt - i)
            acc <- acc + ex.[dStart + i]
            i <- i + 1
        acc
    else 0

let rc2_slice_sub (ex: int array) (dStart: int) (dCnt: int) : int =
    if 0 <= dStart && 0 <= dCnt && dStart <= ex.Length - dCnt then
        let mutable i = 0
        let mutable acc = 0
        while i < dCnt do
            invariant (0 <= i && i <= dCnt)
            decreases (dCnt - i)
            acc <- acc + ex.[dStart + i]
            i <- i + 1
        acc
    else 0

let rc2_slice_req (ex: int array) (dStart: int) (dCnt: int) : int =
    require (0 <= dStart && 0 <= dCnt && dStart + dCnt <= ex.Length)
    let mutable i = 0
    let mutable acc = 0
    while i < dCnt do
        invariant (0 <= i && i <= dCnt)
        decreases (dCnt - i)
        acc <- acc + ex.[dStart + i]
        i <- i + 1
    acc

let rc2_minus1 (a: int array) (i: int) : int =
    if i >= 0 && i < a.Length - 1 then a.[i] + a.[i + 1] else 0

let rc2_y_bounded (a: int array) (y: int) : int =
    require (a.Length = 10 && 0 <= y && y <= a.Length)
    if y + 1 < 5 then a.[y + 1] else 0

let rc2_ro_align (a: int array) (j: int) : int =
    let ro = j * 4
    if ro < 0 || ro + 3 >= a.Length then 0
    else a.[ro] + a.[ro + 1] + a.[ro + 2] + a.[ro + 3]

let rc2_diff_alloc (data: int array) (first: int) (stop: int) : int =
    if first <= 0 || stop <= first || stop > data.Length || first > stop - 6 then 0
    else
        let width = stop - first
        let a : int array = Array.zeroCreate width
        a.[0]

[<EntryPoint>]
let main _ = 0
'@
    $rc2Pos = Run-Check "pos_arch_a1_rc2_arrlen_axiom.clef" $rc2PosSrc @("--shadow-kernel")
    if ($rc2Pos.ExitCode -eq 0 -and $rc2Pos.Pending -eq 0 -and $rc2Pos.ShadowOk) {
        Pass "ARCH-A1-RC2-POS PK_MAX_ARR_LEN non-overflow axiom + slice equivalence + tnum alignment + diff alloc (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "ARCH-A1-RC2-POS failed!" "rc=$($rc2Pos.ExitCode) pend=$($rc2Pos.Pending) shadow=$($rc2Pos.ShadowOk) out=$($rc2Pos.Output.Substring(0, [Math]::Min(600, $rc2Pos.Output.Length)))"
    }

    $rc2NegYPlus1 = Run-Check "neg_arch_a1_rc2_yplus1_overflow.clef" @'
module ArchA1Rc2NegYPlus1

let f (a: int array) (y: int) : int =
    require (a.Length = 10 && y >= 0)
    if y + 1 < 5 then a.[y + 1] else 0

[<EntryPoint>]
let main _ = 0
'@
    if ($rc2NegYPlus1.Pending -ge 1 -or ($rc2NegYPlus1.ExitCode -ne 0 -and ($rc2NegYPlus1.Output -match "CCS848[23]"))) {
        Pass "ARCH-A1-RC2-NEG1 unbounded if y + 1 < 5 wraparound stays unsettled (rc=$($rc2NegYPlus1.ExitCode), pend=$($rc2NegYPlus1.Pending))"
    } else {
        Fail "ARCH-A1-RC2-NEG1 unbounded y + 1 < 5 falsely discharged!" "rc=$($rc2NegYPlus1.ExitCode) pend=$($rc2NegYPlus1.Pending) out=$($rc2NegYPlus1.Output)"
    }

    $rc2NegSliceWrap = Run-Check "neg_arch_a1_rc2_slice_wrap.clef" @'
module ArchA1Rc2NegSliceWrap

let f (ex: int array) (dStart: int) (dCnt: int) : int =
    if dStart >= 0 && dCnt >= 0 && dStart + dCnt <= ex.Length then
        if dCnt > 0 then ex.[dStart] else 0
    else 0

[<EntryPoint>]
let main _ = 0
'@
    if ($rc2NegSliceWrap.Pending -ge 1 -or ($rc2NegSliceWrap.ExitCode -ne 0 -and ($rc2NegSliceWrap.Output -match "CCS848[23]"))) {
        Pass "ARCH-A1-RC2-NEG2 open-world unbounded dStart + dCnt <= ex.Length wraparound stays unsettled (rc=$($rc2NegSliceWrap.ExitCode), pend=$($rc2NegSliceWrap.Pending))"
    } else {
        Fail "ARCH-A1-RC2-NEG2 unbounded dStart + dCnt falsely discharged!" "rc=$($rc2NegSliceWrap.ExitCode) pend=$($rc2NegSliceWrap.Pending)"
    }

    # -----------------------------------------------------------------------
    # ARCH STAGE A1 — Root Cause #3: Multi-Level Immutable Field Projection + Pure-Call ensure Transparency
    # -----------------------------------------------------------------------
    $rc3aPosSrc = @'
module ArchA1Rc3aPos

type LeafSoa =
    { ParamStart: int array
      ParamCnt: int array
      NameOff: int array }
    invariant (ParamStart.Length = ParamCnt.Length && ParamCnt.Length = NameOff.Length)

type MidRec = { Fn: LeafSoa }
type TopRec = { Core: MidRec }

let rc3a_direct (sym: TopRec) (fi: int) : int =
    if fi >= 0 && fi < sym.Core.Fn.ParamStart.Length then
        sym.Core.Fn.ParamCnt.[fi] + sym.Core.Fn.NameOff.[fi]
    else 0

let rc3a_aliased (sym: TopRec) (fi: int) : int =
    if fi >= 0 && fi < sym.Core.Fn.ParamStart.Length then
        let c = sym.Core
        c.Fn.ParamCnt.[fi] + c.Fn.NameOff.[fi]
    else 0

let rc3a_helper (sym: TopRec) (fi: int) : int =
    sym.Core.Fn.ParamCnt.[fi] + sym.Core.Fn.NameOff.[fi]

[<EntryPoint>]
let main (argv: string array) : int =
    let n = if argv.Length >= 0 && argv.Length < 1000 then argv.Length + 4 else 4
    let leaf : LeafSoa =
        { ParamStart = Array.zeroCreate n
          ParamCnt = Array.zeroCreate n
          NameOff = Array.zeroCreate n }
    let sym : TopRec = { Core = { Fn = leaf } }
    if argv.Length >= 0 && argv.Length < sym.Core.Fn.ParamStart.Length then
        rc3a_helper sym argv.Length
    else 0
'@
    $rc3aPos = Run-Check "pos_arch_a1_rc3a_multilevel_rec.clef" $rc3aPosSrc @("--shadow-kernel")
    if ($rc3aPos.ExitCode -eq 0 -and $rc3aPos.Pending -eq 0 -and $rc3aPos.ShadowOk) {
        Pass "ARCH-A1-RC3A-POS 3-level immutable record field projection direct + aliased + interproc sibling (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "ARCH-A1-RC3A-POS failed!" "rc=$($rc3aPos.ExitCode) pend=$($rc3aPos.Pending) shadow=$($rc3aPos.ShadowOk) out=$($rc3aPos.Output.Substring(0, [Math]::Min(600, $rc3aPos.Output.Length)))"
    }

    $rc3bPosSrc = @'
module ArchA1Rc3bPos

let slotIdx (k: int) : int =
    ensure (fun r -> 0 <= r && r < 64)
    if k >= 0 && k < 64 then k else 0

let tokStart (tok: int array) (vt: int) : int =
    ensure (fun r -> 0 <= r)
    if vt >= 0 && vt < tok.Length then
        let v = tok.[vt]
        if v >= 0 then v else 0
    else 0

let validIdx (a: int array) (k: int) : int =
    require (a.Length > 0)
    ensure (fun r -> 0 <= r && r < a.Length)
    if k >= 0 && k < a.Length then k else 0

let rc3b_direct (st: int array) (src: int array) (tok: int array) (vt: int) (k: int) : int =
    require (st.Length >= 64 && src.Length > 0)
    let a = st.[slotIdx 3]
    let b = if tokStart tok vt < src.Length then src.[tokStart tok vt] else 0
    let c = src.[validIdx src k]
    a + b + c

[<EntryPoint>]
let main _ = 0
'@
    $rc3bPos = Run-Check "pos_arch_a1_rc3b_pure_call_ensure.clef" $rc3bPosSrc @("--shadow-kernel")
    if ($rc3bPos.ExitCode -eq 0 -and $rc3bPos.Pending -eq 0 -and $rc3bPos.ShadowOk) {
        Pass "ARCH-A1-RC3B-POS pure-call ensure inline transparency (st.[slotIdx 3], src.[tokStart tok vt], src.[validIdx src k]) (pending=0, shadow-kernel OK diffs=0)"
    } else {
        Fail "ARCH-A1-RC3B-POS failed!" "rc=$($rc3bPos.ExitCode) pend=$($rc3bPos.Pending) shadow=$($rc3bPos.ShadowOk) out=$($rc3bPos.Output.Substring(0, [Math]::Min(600, $rc3bPos.Output.Length)))"
    }

    $rc3NegMut = Run-Check "neg_arch_a1_rc3_mut_mid.clef" @'
module ArchA1Rc3NegMut
type LeafSoa =
    { ParamStart: int array
      ParamCnt: int array }
    invariant (ParamStart.Length = ParamCnt.Length)
type MutMid = { mutable Fn: LeafSoa }
type TopMut = { Core: MutMid }
let f (sym: TopMut) (other: LeafSoa) (fi: int) : int =
    if fi >= 0 && fi < sym.Core.Fn.ParamStart.Length then
        sym.Core.Fn <- other
        sym.Core.Fn.ParamCnt.[fi]
    else 0
[<EntryPoint>]
let main _ = 0
'@
    $rc3NegImpure = Run-Check "neg_arch_a1_rc3_impure_call.clef" @'
module ArchA1Rc3NegImpure
let mutCall (g: int array) : int =
    ensure (fun r -> 0 <= r)
    if g.Length > 0 then
        g.[0] <- g.[0] + 1
        let v = g.[0]
        if v >= 0 then v else 0
    else 0
let f (src: int array) (g: int array) : int =
    if mutCall g < src.Length then src.[mutCall g] else 0
[<EntryPoint>]
let main _ = 0
'@
    $rc3NegWriteInv = Run-Check "neg_arch_a1_rc3_readonly_invalidated.clef" @'
module ArchA1Rc3NegWriteInv
let tokStart (tok: int array) (vt: int) : int =
    ensure (fun r -> 0 <= r)
    if vt >= 0 && vt < tok.Length then
        let v = tok.[vt]
        if v >= 0 then v else 0
    else 0
let f (src: int array) (tok: int array) (vt: int) : int =
    if tokStart tok vt < src.Length then
        if tok.Length > 0 then tok.[0] <- 999999
        src.[tokStart tok vt]
    else 0
[<EntryPoint>]
let main _ = 0
'@
    if ($rc3NegMut.Pending -ge 1 -and $rc3NegImpure.Pending -ge 1 -and $rc3NegWriteInv.Pending -ge 1) {
        Pass "ARCH-A1-RC3-NEG mutable intermediate field, impure call, and array-write-invalidated read-only call all stay unsettled"
    } else {
        Fail "ARCH-A1-RC3-NEG bypass!" "mut=$($rc3NegMut.Pending) impure=$($rc3NegImpure.Pending) writeInv=$($rc3NegWriteInv.Pending)"
    }

    # -----------------------------------------------------------------------
    # ARCH STAGE A1 REVIEW — Soundness Regressions (ccExtractCallEnsureConstHi,
    # ccJoinBranches, ccEvalArithJoined, short-circuit &&/||, match bool scrutinee,
    # HoudiniLoops) + Cardinal Sin #9 2-pass conjunct ordering + RC1 type invariant + depth-4 rec
    # -----------------------------------------------------------------------
    $revNeg1 = Run-Check "neg_arch_a1_rev_ensure_consthi_mut.clef" @'
module ArchA1RevNeg1
type Box = { mutable X: int }
let mutBox (b: Box) (dummy: int array) : int =
    require (dummy.Length > 0)
    ensure (fun r -> r <= 10)
    let _ = dummy.[0]
    b.X <- 999999
    10
let bad (b: Box) (a: int array) (dummy: int array) : int =
    require (a.Length = 11 && dummy.Length > 0)
    if b.X < mutBox b dummy && (dummy.[0] <- 1; true) then
        prove (b.X < 10)
        if b.X >= 0 then a.[b.X] else 0
    else 0
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    if ((Test-HasDiagAt $revNeg1 "CCS8483|ContractUnsettled|ContractFalsifiable" "neg_arch_a1_rev_ensure_consthi_mut.clef" 12) -and $revNeg1.PendingArrBounds -eq 1 -and ($revNeg1.Output -match "::\s+bad\b")) {
        Pass "ARCH-A1-REV-NEG1 ccExtractCallEnsureConstHi rejects b.X < mutBox b dummy when mutBox writes b.X (CCS8483@L12, pendArr=1::bad)"
    } else {
        Fail "ARCH-A1-REV-NEG1 ccExtractCallEnsureConstHi soundness bypass!" "rc=$($revNeg1.ExitCode) pend=$($revNeg1.Pending) pendArr=$($revNeg1.PendingArrBounds) out=$($revNeg1.Output)"
    }

    $revNeg2a = Run-Check "neg_arch_a1_rev_join_if_wrap.clef" @'
module ArchA1RevNeg2a
let bad (a: int array) (y: int) : int =
    require (a.Length = 10 && y >= 0)
    let m = if y + 1 < 5 then y else 0
    a.[m]
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    $revNeg2b = Run-Check "neg_arch_a1_rev_join_ensure_wrap.clef" @'
module ArchA1RevNeg2b
let bad (y: int) : int =
    require (y >= 0)
    ensure (fun r -> r <= 3)
    let m = if y + 1 < 5 then y else 0
    m
[<EntryPoint>]
let main _ = 0
'@
    if ((Test-ExactPendingSite $revNeg2a "bad" 1) -and (Test-HasDiagAt $revNeg2b "CCS8483|PostconditionUnsettled|ContractFalsifiable" "neg_arch_a1_rev_join_ensure_wrap.clef" 4)) {
        Pass "ARCH-A1-REV-NEG2 ccJoinBranches / ccEvalArithJoined reject wrapping if y + 1 < 5 (exact pendArr=1::bad, ensure CCS8483@L4)"
    } else {
        Fail "ARCH-A1-REV-NEG2 ccJoinBranches/ccEvalArithJoined bypass!" "p2a=$($revNeg2a.Pending) pa2a=$($revNeg2a.PendingArrBounds) rc2b=$($revNeg2b.ExitCode)"
    }

    $revNeg3a = Run-Check "neg_arch_a1_rev_shortcircuit_and.clef" @'
module ArchA1RevNeg3a
let bad (a: int array) (y: int) : bool =
    require (a.Length = 10 && y >= 0)
    y + 1 < 5 && a.[y] = 0
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    $revNeg3b = Run-Check "neg_arch_a1_rev_shortcircuit_or.clef" @'
module ArchA1RevNeg3b
let bad (a: int array) (y: int) : bool =
    require (a.Length = 10 && y >= 0)
    y + 1 >= 5 || a.[y] = 0
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    if ((Test-ExactPendingSite $revNeg3a "bad" 1) -and (Test-ExactPendingSite $revNeg3b "bad" 1)) {
        Pass "ARCH-A1-REV-NEG3 short-circuit && and || reject wrapping y + 1 < 5 (exact pendArr=1::bad each)"
    } else {
        Fail "ARCH-A1-REV-NEG3 short-circuit &&/|| wraparound bypass!" "pAnd=$($revNeg3a.PendingArrBounds) pOr=$($revNeg3b.PendingArrBounds)"
    }

    $revNeg4a = Run-Check "neg_arch_a1_rev_match_bool.clef" @'
module ArchA1RevNeg4a
let bad (a: int array) (y: int) : int =
    require (a.Length = 10 && y >= 0)
    match y + 1 < 5 with
    | true -> a.[y]
    | false -> 0
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    $revNeg4b = Run-Check "neg_arch_a1_rev_match_when_joined.clef" @'
module ArchA1RevNeg4b
let bad (a: int array) (y: int) : int =
    require (a.Length = 10 && y >= 0)
    let m =
        match y with
        | _ when y + 1 < 5 -> y
        | _ -> 0
    prove (m <= 3)
    a.[m]
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    if ((Test-ExactPendingSite $revNeg4a "bad" 1) -and (Test-HasDiagAt $revNeg4b "CCS8483|ContractUnsettled|ContractFalsifiable" "neg_arch_a1_rev_match_when_joined.clef" 8) -and $revNeg4b.PendingArrBounds -eq 1 -and ($revNeg4b.Output -match "::\s+bad\b")) {
        Pass "ARCH-A1-REV-NEG4 match bool scrutinee and ccEvalArithJoined match when-guard reject wrapping y + 1 < 5 (exact site)"
    } else {
        Fail "ARCH-A1-REV-NEG4 match wraparound bypass!" "p4a=$($revNeg4a.PendingArrBounds) rc4b=$($revNeg4b.ExitCode) p4b=$($revNeg4b.PendingArrBounds)"
    }

    $revNeg5 = Run-Check "neg_arch_a1_rev_houdini_wrap.clef" @'
module ArchA1RevNeg5
let bad (a: int array) (y: int) : int =
    require (a.Length = 10 && y >= 0)
    let mutable k = 0
    let mutable idx = 0
    while k < 1 do
        if y + 1 < 5 then idx <- y
        k <- k + 1
    a.[idx]
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    if (Test-ExactPendingSite $revNeg5 "bad" 1) {
        Pass "ARCH-A1-REV-NEG5 HoudiniLoops rejects wrapping if y + 1 < 5 inside while loop (exact pendArr=1::bad)"
    } else {
        Fail "ARCH-A1-REV-NEG5 HoudiniLoops wraparound bypass!" "rc=$($revNeg5.ExitCode) pend=$($revNeg5.Pending) pendArr=$($revNeg5.PendingArrBounds)"
    }

    $revPos1 = Run-Check "pos_arch_a1_rev_sin9_and_deep.clef" @'
module ArchA1RevPos1

let literal K = 15

type Grid =
    { Rows: int
      Data: int array }
    invariant (Rows >= 0 && Rows <= 100000 && Data.Length = Rows * K)

let getCell (g: Grid) (i: int) (j: int) : int =
    if 0 <= i && i < g.Rows && 0 <= j && j < K then
        g.Data.[i * K + j]
    else 0

type LeafSoa =
    { A: int array
      B: int array }
    invariant (A.Length = B.Length)
type L3 = { Leaf: LeafSoa }
type L2 = { M3: L3 }
type L1 = { M2: L2 }

let read4 (r: L1) (i: int) : int =
    if i >= 0 && i < r.M2.M3.Leaf.A.Length then
        r.M2.M3.Leaf.B.[i]
    else 0

let conjunctOrderSym (edges: int array) (i: int) : int =
    if i >= 0 && i + 3 < edges.Length && i + 3 >= 0 then
        edges.[i] + edges.[i + 1] + edges.[i + 2] + edges.[i + 3]
    else 0

[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ($revPos1.ExitCode -eq 0 -and $revPos1.Pending -eq 0 -and $revPos1.ShadowOk) {
        Pass "ARCH-A1-REV-POS1 RC1 type invariant N*K + depth-4 rec field projection + Cardinal Sin #9 2-pass conjunct ordering (pending=0, shadow OK)"
    } else {
        Fail "ARCH-A1-REV-POS1 failed!" "rc=$($revPos1.ExitCode) pend=$($revPos1.Pending) shadow=$($revPos1.ShadowOk) out=$($revPos1.Output.Substring(0, [Math]::Min(600, $revPos1.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # ARCH STAGE A1.5 — Adversarial Soundness (S1-S6 + Alias), G35-ZERO-CAPS,
    # Stack Safety & Scratch Isolation R2G Battery
    # -----------------------------------------------------------------------

    # S1: Runtime logical simplification (true-OR, false-AND, bool-eq, deferred clause)
    $a15S1NegOr = Run-Check "neg_a15_s1_or.clef" @'
module A15S1NegOr
let bad (x: int) (i: int) : unit =
    if x + 1 < x || i = 0 then
        prove (i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1NegAnd = Run-Check "neg_a15_s1_and.clef" @'
module A15S1NegAnd
let bad (x: int) (i: int) : unit =
    if not (x + 1 >= x && i <> 0) then
        prove (i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1NegEq = Run-Check "neg_a15_s1_booleq.clef" @'
module A15S1NegEq
let bad (x: int) (i: int) : unit =
    if (x + 1 < x) = (i <> 0) then
        prove (i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1NegDef = Run-Check "neg_a15_s1_deferred.clef" @'
module A15S1NegDef
let bad (x: int) (i: int) (flag: bool) : unit =
    if flag = (x + 1 < x || i = 0) then
        if flag then
            prove (i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1Pos = Run-Check "pos_a15_s1_safe.clef" @'
module A15S1Pos
let okOr (x: int) (i: int) : unit =
    require (x <= 9223372036854775806)
    if x + 1 < x || i = 0 then
        prove (i = 0)
let okAnd (x: int) (i: int) : unit =
    require (x <= 9223372036854775806)
    if not (x + 1 >= x && i <> 0) then
        prove (i = 0)
let okEq (x: int) (i: int) : unit =
    require (x <= 9223372036854775806)
    if (x + 1 < x) = (i <> 0) then
        prove (i = 0)
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-HasDiagAt $a15S1NegOr "CCS8483" "neg_a15_s1_or.clef" 4) -and
        (Test-HasDiagAt $a15S1NegAnd "CCS8483" "neg_a15_s1_and.clef" 4) -and
        (Test-HasDiagAt $a15S1NegEq "CCS8483" "neg_a15_s1_booleq.clef" 4) -and
        (Test-HasDiagAt $a15S1NegDef "CCS8483" "neg_a15_s1_deferred.clef" 5) -and
        $a15S1Pos.ExitCode -eq 0 -and $a15S1Pos.Pending -eq 0 -and $a15S1Pos.ShadowOk) {
        Pass "A1.5-S1 runtime true-OR / false-AND / bool-eq / deferred-clause require arithmetic safety + safe positive control"
    } else {
        Fail "A1.5-S1 failed!" "or=$($a15S1NegOr.ExitCode) and=$($a15S1NegAnd.ExitCode) eq=$($a15S1NegEq.ExitCode) def=$($a15S1NegDef.ExitCode) pos=$($a15S1Pos.ExitCode)/$($a15S1Pos.Pending)/$($a15S1Pos.ShadowOk)"
    }

    # S2: abs(a - b) with unbounded operands + INT64_MIN + safe positive control
    $a15S2Neg = Run-Check "neg_a15_s2_abs.clef" @'
module A15S2Neg
let bad (a: int) (b: int) : unit =
    if abs (a - b) <= 1 then
        prove (a <= b + 1)
[<EntryPoint>]
let main _ = 0
'@
    $a15S2NegMin = Run-Check "neg_a15_s2_abs_min.clef" @'
module A15S2NegMin
let badMin (a: int) (b: int) : unit =
    require (b = 0)
    if abs (a - b) <= 1 then
        prove (b <= a + 1)
[<EntryPoint>]
let main _ = 0
'@
    $a15S2Pos = Run-Check "pos_a15_s2_abs_safe.clef" @'
module A15S2Pos
let ok (a: int) (b: int) : unit =
    require (a >= -1000 && a <= 1000 && b >= -1000 && b <= 1000)
    if abs (a - b) <= 1 then
        prove (a <= b + 1 && b <= a + 1)
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-HasDiagAt $a15S2Neg "CCS8483" "neg_a15_s2_abs.clef" 4) -and
        (Test-HasDiagAt $a15S2NegMin "CCS8483" "neg_a15_s2_abs_min.clef" 5) -and
        $a15S2Pos.ExitCode -eq 0 -and $a15S2Pos.Pending -eq 0 -and $a15S2Pos.ShadowOk) {
        Pass "A1.5-S2 abs(a - b) withholds difference projection without safe operand & non-INT64_MIN evidence + safe positive control"
    } else {
        Fail "A1.5-S2 failed!" "neg=$($a15S2Neg.ExitCode) negMin=$($a15S2NegMin.ExitCode) pos=$($a15S2Pos.ExitCode)/$($a15S2Pos.Pending)"
    }

    # S3: Checked affine-bound projection at signed extrema
    $a15S3NegMax = Run-Check "neg_a15_s3_max.clef" @'
module A15S3NegMax
let bad (x: int) : unit =
    if x >= 0 && x - 1 <= 9223372036854775807 then
        prove (1 = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S3NegMin = Run-Check "neg_a15_s3_min.clef" @'
module A15S3NegMin
let bad (x: int) : unit =
    if x <= 0 && x + 1 >= -9223372036854775807 - 1 then
        prove (1 = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S3Pos = Run-Check "pos_a15_s3_checked.clef" @'
module A15S3Pos
let ok (x: int) : unit =
    if x >= 0 && x - 1 <= 10 then
        prove (x <= 11)
    if x >= 0 && x - 1 < 10 then
        prove (x <= 10)
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-HasDiagAt $a15S3NegMax "CCS8482" "neg_a15_s3_max.clef" 4) -and
        (Test-HasDiagAt $a15S3NegMin "CCS8482" "neg_a15_s3_min.clef" 4) -and
        $a15S3Pos.ExitCode -eq 0 -and $a15S3Pos.Pending -eq 0 -and $a15S3Pos.ShadowOk) {
        Pass "A1.5-S3 checked affine endpoint projection prevents signed-extrema artificial contradiction + positive control"
    } else {
        Fail "A1.5-S3 failed!" "max=$($a15S3NegMax.ExitCode) min=$($a15S3NegMin.ExitCode) pos=$($a15S3Pos.ExitCode)/$($a15S3Pos.Pending)"
    }

    # S4: Product bound invalidated after mutable record-field or indexed mutation
    $a15S4NegField = Run-Check "neg_a15_s4_field.clef" @'
module A15S4NegField
type MutScale = { mutable K: int }
let bad (s: MutScale) (sAlias: MutScale) (a: int) (big: int) (y: int) : unit =
    require (a >= 0 && s.K >= 1 && big >= 1)
    if a <= 50 / s.K then
        sAlias.K <- big
        if s.K >= 1 && y >= a * s.K then
            prove (y >= 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S4NegIdx = Run-Check "neg_a15_s4_idx.clef" @'
module A15S4NegIdx
let bad (scales: int array) (a: int) (big: int) (y: int) : unit =
    require (scales.Length = 4 && a >= 0 && scales.[0] >= 1 && big >= 1)
    if a <= 50 / scales.[0] then
        scales.[0] <- big
        if scales.[0] >= 1 && y >= a * scales.[0] then
            prove (y >= 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S4Pos = Run-Check "pos_a15_s4_imm.clef" @'
module A15S4Pos
let ok (a: int) (c: int) (y: int) : unit =
    require (a >= 0 && c >= 1)
    if a <= 50 / c then
        if y >= a * c then
            prove (y >= 0)
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-HasDiagAt $a15S4NegField "CCS8483" "neg_a15_s4_field.clef" 8) -and
        (Test-HasDiagAt $a15S4NegIdx "CCS8483" "neg_a15_s4_idx.clef" 7) -and
        $a15S4Pos.ExitCode -eq 0 -and $a15S4Pos.Pending -eq 0 -and $a15S4Pos.ShadowOk) {
        Pass "A1.5-S4 synthetic product bound invalidated by field/alias & indexed mutation + immutable positive control"
    } else {
        Fail "A1.5-S4 failed!" "fld=$($a15S4NegField.ExitCode) idx=$($a15S4NegIdx.ExitCode) pos=$($a15S4Pos.ExitCode)/$($a15S4Pos.Pending)"
    }

    # S5: Shadowed global literal in callee ensure on writing-suffix projection path
    $a15S5Neg = Run-Check "neg_a15_s5_shadow.clef" @'
module A15S5Neg
let literal limit = 1
let f (limit: int) : int =
    ensure (fun r -> r <= limit)
    limit
let bad (x: int) (dummy: int array) : unit =
    require (dummy.Length > 0)
    if x < f 100 && (dummy.[0] <- 1; true) then
        prove (x < 1)
[<EntryPoint>]
let main _ = 0
'@
    $a15S5Pos = Run-Check "pos_a15_s5_const.clef" @'
module A15S5Pos
let literal MAX_CAP = 10
let g () : int =
    ensure (fun r -> r <= MAX_CAP)
    5
let ok (x: int) (dummy: int array) : unit =
    require (dummy.Length > 0)
    if x < g () && (dummy.[0] <- 1; true) then
        prove (x < 10)
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-HasDiagAt $a15S5Neg "CCS8483" "neg_a15_s5_shadow.clef" 9) -and
        $a15S5Pos.ExitCode -eq 0 -and $a15S5Pos.Pending -eq 0 -and $a15S5Pos.ShadowOk) {
        Pass "A1.5-S5 callee ensure constant extraction respects parameter shadowing over global literal + positive control"
    } else {
        Fail "A1.5-S5 failed!" "neg=$($a15S5Neg.ExitCode) pos=$($a15S5Pos.ExitCode)/$($a15S5Pos.Pending)"
    }

    # S6: ListLen & unchecked View NOT silently bounded by 2^47, vs contiguous Array/String + RT3A_01 unbounded counter
    $a15S6NegList = Run-Check "neg_a15_s6_listlen.clef" @'
module A15S6NegList
let bad (xs: int list) : unit =
    prove (List.length xs <= 140737488355328)
[<EntryPoint>]
let main _ = 0
'@
    $a15S6NegView = Run-Check "neg_a15_s6_viewlen.clef" @'
module A15S6NegView
let bad (v: View<int>) : unit =
    prove (v.Length <= 140737488355328)
[<EntryPoint>]
let main _ = 0
'@
    $a15S6NegCounter = Run-Check "neg_a15_s6_unbounded_counter.clef" @'
module A15S6NegCounter
let badCounter (arr: int array) (n: int) : int =
    require (n >= 0)
    let mutable s = 0
    let mutable i = 0
    while i < n do
        if i < arr.Length then
            s <- s + arr.[i]
        i <- i + 4
    s
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    $a15S6Pos = Run-Check "pos_a15_s6_arr_str.clef" @'
module A15S6Pos
let ok (arr: int array) (s: string) (n: int) : int =
    require (n >= 0 && n <= arr.Length)
    prove (arr.Length <= 140737488355328 && s.Length <= 140737488355328)
    let mutable acc = 0
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n + 3)
        acc <- acc + arr.[i]
        i <- i + 4
    acc
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-HasDiagAt $a15S6NegList "CCS8483" "neg_a15_s6_listlen.clef" 3) -and
        (Test-HasDiagAt $a15S6NegView "CCS8483" "neg_a15_s6_viewlen.clef" 3) -and
        (Test-ExactPendingSite $a15S6NegCounter "badCounter" 1) -and
        $a15S6Pos.ExitCode -eq 0 -and $a15S6Pos.Pending -eq 0 -and $a15S6Pos.ShadowOk) {
        Pass "A1.5-S6 PK_MAX_ARR_LEN withheld on ListLen/unchecked View & unbounded counter, proved on Array/String"
    } else {
        Fail "A1.5-S6 failed!" "list=$($a15S6NegList.ExitCode) view=$($a15S6NegView.ExitCode) ctr=$($a15S6NegCounter.PendingArrBounds) pos=$($a15S6Pos.ExitCode)/$($a15S6Pos.Pending)"
    }

    # Axis 2.2 + Sin #9: 3-wave conjunction & permutations + 25-clause false-OR non-exponential check
    $a15Wave3 = Run-Check "pos_a15_wave3_perms.clef" @'
module A15Wave3Perms
let p1 (a: int array) (x: int) (y: int) : int =
    if x + 1 < a.Length && x + 1 >= y + 1 && y <= 10 && y >= 0 && x >= 0 then
        a.[x + 1]
    else 0
let p2 (a: int array) (x: int) (y: int) : int =
    if x >= 0 && y >= 0 && y <= 10 && x + 1 >= y + 1 && x + 1 < a.Length then
        a.[x + 1]
    else 0
let p3 (a: int array) (x: int) (y: int) : int =
    if y <= 10 && x + 1 < a.Length && x >= 0 && x + 1 >= y + 1 && y >= 0 then
        a.[x + 1]
    else 0
let p4DeMorgan (a: int array) (x: int) (y: int) : int =
    if x + 1 >= a.Length || x + 1 < y + 1 || y > 10 || y < 0 || x < 0 then 0
    else a.[x + 1]
let p5NoExpBlowup (x: int) : int =
    if x + 1 < 0 || x + 2 < 0 || x + 3 < 0 || x + 4 < 0 || x + 5 < 0 ||
       x + 6 < 0 || x + 7 < 0 || x + 8 < 0 || x + 9 < 0 || x + 10 < 0 ||
       x + 11 < 0 || x + 12 < 0 || x + 13 < 0 || x + 14 < 0 || x + 15 < 0 ||
       x + 16 < 0 || x + 17 < 0 || x + 18 < 0 || x + 19 < 0 || x + 20 < 0 ||
       x + 21 < 0 || x + 22 < 0 || x + 23 < 0 || x + 24 < 0 || x + 25 < 0 then 0
    else 1
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ($a15Wave3.ExitCode -eq 0 -and $a15Wave3.Pending -eq 0 -and $a15Wave3.ShadowOk) {
        Pass "A1.5-WAVE3 3-wave conjunction, all permutations, De Morgan false-OR, and 25-term OR chain (pending=0, O(N), shadow OK)"
    } else {
        Fail "A1.5-WAVE3 failed!" "rc=$($a15Wave3.ExitCode) pend=$($a15Wave3.Pending) shadow=$($a15Wave3.ShadowOk)"
    }

    # Axis 2.1: Closed-world chain beyond 16 edges + >62 params + open-world negative
    $cwLines = New-Object System.Collections.Generic.List[string]
    $cwLines.Add("module A15CwChain20")
    $cwLines.Add("let h20 (a: int array) (n: int) (i: int) : int =")
    $cwLines.Add("    if i >= 0 && i < n && i < a.Length then a.[i] + (if n + 1 > 0 then 1 else 0) else 0")
    for ($hop = 19; $hop -ge 1; $hop--) {
        $nextHop = $hop + 1
        $cwLines.Add("let h$hop (a: int array) (n: int) (i: int) : int = h$nextHop a n i")
    }
    $cwLines.Add("let h20Check (a: int array) (n: int) : unit = prove (n <= 140737488355328)")
    $cwLines.Add("let h19Check (a: int array) (n: int) : unit = h20Check a n")
    for ($hop = 18; $hop -ge 1; $hop--) {
        $nextHop = $hop + 1
        $cwLines.Add("let h${hop}Check (a: int array) (n: int) : unit = h${nextHop}Check a n")
    }
    $pDecl = (0..64 | ForEach-Object { "(p$_ : int)" }) -join " "
    $pArgs = (0..63 | ForEach-Object { "0" }) -join " "
    $cwLines.Add("let wide65 $pDecl : unit = prove (p64 <= 140737488355328)")
    $cwLines.Add("let bigPad (n: int) : unit = prove (n <= 140737488355328 + 5000000 && n >= -(140737488355328 + 5000000))")
    $cwLines.Add("[<EntryPoint>]")
    $cwLines.Add("let main _ =")
    $cwLines.Add("    let a : int array = Array.zeroCreate 8")
    $cwLines.Add("    h1Check a a.Length")
    $cwLines.Add("    wide65 $pArgs a.Length")
    $cwLines.Add("    bigPad (a.Length + 5000000)")
    $cwLines.Add("    h1 a a.Length 0")
    $a15CwPos = Run-Check "pos_a15_cw_chain20_wide65.clef" ($cwLines -join "`n") @("--shadow-kernel")
    $a15CwNegOpen = Run-Check "neg_a15_cw_open.clef" @'
module A15CwNegOpen
let publicEntry (n: int) : unit =
    prove (n <= 140737488355328)
[<EntryPoint>]
let main _ = 0
'@
    $a15CwNegMod = Run-Check "neg_a15_cw_modular_div.clef" @'
module A15CwNegMod
let modularDiv (n: int) : int =
    prove (n <> 0)
    100 / n
[<EntryPoint>]
let main _ = modularDiv 5
'@
    if ($a15CwPos.ExitCode -eq 0 -and $a15CwPos.Pending -eq 0 -and $a15CwPos.ShadowOk -and
        (Test-HasDiagAt $a15CwNegOpen "CCS8483" "neg_a15_cw_open.clef" 3) -and
        (Test-HasDiagAt $a15CwNegMod "CCS8483" "neg_a15_cw_modular_div.clef" 3)) {
        Pass "A1.5-CW closed-world >16-edge chain, 65-param helper & >4MiB offset converge cleanly + open-world & modular-div rejected"
    } else {
        Fail "A1.5-CW failed!" "pos=$($a15CwPos.ExitCode)/$($a15CwPos.Pending)/$($a15CwPos.ShadowOk) negOpen=$($a15CwNegOpen.ExitCode) negMod=$($a15CwNegMod.ExitCode)"
    }

    # Axis 2.5 + 3.4: Deep constant-pattern (64 arms), deep ensure (>32 conjuncts), and deep field chain
    $patArms = (0..63 | ForEach-Object { "$_" }) -join " | "
    $ensConj = "r <= 10 && " + ((0..39 | ForEach-Object { "r >= 0" }) -join " && ")
    $a15DeepPos = Run-Check "pos_a15_deep_pat_ens_field.clef" @"
module A15DeepPos
let deepEnsure (dummy: int array) : int =
    require (dummy.Length > 0)
    ensure (fun r -> $ensConj)
    let _ = dummy.[0]
    5
let deepPat (a: int array) (x: int) : int =
    require (a.Length = 64)
    match x with
    | $patArms -> a.[x]
    | _ -> 0
let useDeepEnsure (x: int) (dummy: int array) : unit =
    require (dummy.Length > 0)
    if x < deepEnsure dummy && (dummy.[0] <- 1; true) then
        prove (x < 10)
[<EntryPoint>]
let main _ = 0
"@ @("--shadow-kernel")
    if ($a15DeepPos.ExitCode -eq 0 -and $a15DeepPos.Pending -eq 0 -and $a15DeepPos.ShadowOk) {
        Pass "A1.5-DEEP 64-arm constant pattern + 41-conjunct ensure projection converge cleanly (pending=0, shadow OK)"
    } else {
        Fail "A1.5-DEEP failed!" "rc=$($a15DeepPos.ExitCode) pend=$($a15DeepPos.Pending) shadow=$($a15DeepPos.ShadowOk)"
    }

    # Axis 4.2: Nested linear assignment + branch simulation preserving outer scratch contents
    $a15NestedLinPos = Run-Check "pos_a15_nested_lin_branch.clef" @'
module A15NestedLinBranch
let nestedStep (a: int array) (n: int) (flag: bool) : int =
    require (n >= 0 && n <= a.Length)
    let mutable i = 0
    let mutable acc = 0
    while i < n do
        invariant (0 <= i && i <= n)
        let lim = min (i + 1) n
        let nextI = if flag then lim else min (i + 1) n
        acc <- acc + a.[i]
        i <- nextI
    acc
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ($a15NestedLinPos.ExitCode -eq 0 -and $a15NestedLinPos.Pending -eq 0 -and $a15NestedLinPos.ShadowOk) {
        Pass "A1.5-NESTED-LIN nested linear assignment + min/if branch simulation preserves outer scratch (pending=0, shadow OK)"
    } else {
        Fail "A1.5-NESTED-LIN failed!" "rc=$($a15NestedLinPos.ExitCode) pend=$($a15NestedLinPos.Pending) shadow=$($a15NestedLinPos.ShadowOk)"
    }

    # Axis 1.7 + 3.5: Alias provenance (mutable alias/field must NOT inherit canonical length) + deep 10-hop immutable field chain
    $a15AliasNeg = Run-Check "neg_a15_alias_prov.clef" @'
module A15AliasNeg
type PairSoa =
    { A: int array
      B: int array }
    invariant (A.Length = B.Length)
type MutWrap = { mutable Inner: PairSoa }
let bad (w: MutWrap) (w2: MutWrap) (other: PairSoa) (i: int) : int =
    if i >= 0 && i < w.Inner.A.Length then
        let sub = w.Inner
        w2.Inner <- other
        w.Inner.B.[i]
    else 0
[<EntryPoint>]
let main _ = 0
'@ @("--dump-pending-arrbounds")
    $a15AliasPos = Run-Check "pos_a15_alias_deep_field.clef" @'
module A15AliasDeepPos
type Leaf =
    { A: int array
      B: int array }
    invariant (A.Length = B.Length)
type L1 = { F: Leaf }
type L2 = { F: L1 }
type L3 = { F: L2 }
type L4 = { F: L3 }
type L5 = { F: L4 }
type L6 = { F: L5 }
type L7 = { F: L6 }
type L8 = { F: L7 }
let ok (top: L8) (i: int) : int =
    if i >= 0 && i < top.F.F.F.F.F.F.F.F.A.Length then
        let mid = top.F.F.F.F
        mid.F.F.F.F.B.[i]
    else 0
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-ExactPendingSite $a15AliasNeg "bad" 1) -and
        $a15AliasPos.ExitCode -eq 0 -and $a15AliasPos.Pending -eq 0 -and $a15AliasPos.ShadowOk) {
        Pass "A1.5-ALIAS alias provenance rejects mutable field chain + deep 8-level immutable alias chain discharges (pending=0, shadow OK)"
    } else {
        Fail "A1.5-ALIAS failed!" "neg=$($a15AliasNeg.ExitCode)/$($a15AliasNeg.PendingArrBounds) pos=$($a15AliasPos.ExitCode)/$($a15AliasPos.Pending)/$($a15AliasPos.ShadowOk)"
    }

    # A1.5-S1-WAKE: Deferred runtime clauses woken via ccWakeDeferredBoolClauses MUST NOT use mathematical arithmetic
    $a15S1WakeOrImp = Run-Check "neg_a15_s1_wake_or_imp.clef" @'
module A15S1WakeOrImp
let bad (x: int) (i: int) (k: int) : unit =
    if x + 1 < x || i = 0 then
        prove (k <> 0 || i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1WakeWhile = Run-Check "neg_a15_s1_wake_while.clef" @'
module A15S1WakeWhile
let bad (x: int) (i: int) : unit =
    if x + 1 < x || i = 0 then
        let mutable t = 0
        while t < 1 do
            invariant (t >= 0 && t <= 1)
            decreases (1 - t)
            t <- t + 1
        prove (i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1WakeAnd = Run-Check "neg_a15_s1_wake_and.clef" @'
module A15S1WakeAnd
let bad (x: int) (i: int) (k: int) : unit =
    if not (x + 1 >= x && i <> 0) then
        prove (k <> 0 || i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1WakeEq = Run-Check "neg_a15_s1_wake_eq.clef" @'
module A15S1WakeEq
let bad (x: int) (i: int) (k: int) : unit =
    if (x + 1 < x) = (i <> 0) then
        prove (k <> 0 || i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1WakePos = Run-Check "pos_a15_s1_wake_safe.clef" @'
module A15S1WakePos
let ok (x: int) (i: int) (k: int) : unit =
    require (x <= 9223372036854775806)
    if x + 1 < x || i = 0 then
        prove (k <> 0 || i = 0)
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-HasDiagAt $a15S1WakeOrImp "CCS8483" "neg_a15_s1_wake_or_imp.clef" 4) -and
        (Test-HasDiagAt $a15S1WakeWhile "CCS8483" "neg_a15_s1_wake_while.clef" 9) -and
        (Test-HasDiagAt $a15S1WakeAnd "CCS8483" "neg_a15_s1_wake_and.clef" 4) -and
        (Test-HasDiagAt $a15S1WakeEq "CCS8483" "neg_a15_s1_wake_eq.clef" 4) -and
        $a15S1WakePos.ExitCode -eq 0 -and $a15S1WakePos.Pending -eq 0 -and $a15S1WakePos.ShadowOk) {
        Pass "A1.5-S1-WAKE ccWakeDeferredBoolClauses enforces runtime arithmetic provenance on OR/AND/BoolEq + safe positive control"
    } else {
        Fail "A1.5-S1-WAKE failed!" "or=$($a15S1WakeOrImp.ExitCode) wh=$($a15S1WakeWhile.ExitCode) and=$($a15S1WakeAnd.ExitCode) eq=$($a15S1WakeEq.ExitCode) pos=$($a15S1WakePos.ExitCode)/$($a15S1WakePos.Pending)"
    }

    # A1.5-S1-CALL: Pure user call with overflowing argument `id_pure (x + 1) < x || i = 0` MUST NOT bypass runtime safety
    $a15S1CallNeg = Run-Check "neg_a15_s1_call_arg_ovf.clef" @'
module A15S1CallNeg
let id_pure (a: int) : int =
    ensure (fun r -> r = a)
    a
let bad (x: int) (i: int) : unit =
    if id_pure (x + 1) < x || i = 0 then
        prove (i = 0)
[<EntryPoint>]
let main _ = 0
'@
    $a15S1CallPos = Run-Check "pos_a15_s1_call_arg_safe.clef" @'
module A15S1CallPos
let id_pure (a: int) : int =
    ensure (fun r -> r = a)
    a
let ok (x: int) (i: int) : unit =
    require (x <= 9223372036854775806)
    if id_pure (x + 1) < x || i = 0 then
        prove (i = 0)
[<EntryPoint>]
let main _ = 0
'@ @("--shadow-kernel")
    if ((Test-HasDiagAt $a15S1CallNeg "CCS8483" "neg_a15_s1_call_arg_ovf.clef" 7) -and
        $a15S1CallPos.ExitCode -eq 0 -and $a15S1CallPos.Pending -eq 0 -and $a15S1CallPos.ShadowOk) {
        Pass "A1.5-S1-CALL ccEvalArithSafePure validates call arguments before folding/e-graph + safe positive control"
    } else {
        Fail "A1.5-S1-CALL failed!" "neg=$($a15S1CallNeg.ExitCode) pos=$($a15S1CallPos.ExitCode)/$($a15S1CallPos.Pending)/$($a15S1CallPos.ShadowOk)"
    }

    # A1.5-CW-ORDER: Closed-world parameter inference is declaration-order independent for compound `if` arguments
    $a15CwOrder = Run-Check "pos_a15_cw_decl_order.clef" @'
module A15CwOrder
let cw_helper2 (y: int) (a: int array) : int =
    if y >= 0 && y + 1 < a.Length then a.[y] else 0
let cw_helper1 (x: int) (c: bool) (a: int array) : int =
    cw_helper2 (if c then x else 0) a
let rec cw_rec_caller (x: int) (c: bool) (a: int array) : int =
    cw_rec_callee (if c then x else 0) a
and cw_rec_callee (y: int) (a: int array) : int =
    if y >= 0 && y + 1 < a.Length then a.[y] else 0
[<EntryPoint>]
let main _ =
    let a : int array = Array.zeroCreate 10
    let r1 = cw_helper1 a.Length true a
    let r2 = cw_rec_caller a.Length true a
    r1 + r2
'@ @("--shadow-kernel")
    if ($a15CwOrder.ExitCode -eq 0 -and $a15CwOrder.Pending -eq 0 -and $a15CwOrder.ShadowOk) {
        Pass "A1.5-CW-ORDER closed-world parameter propagation with `if` args is declaration-order independent (pending=0, shadow OK)"
    } else {
        Fail "A1.5-CW-ORDER failed!" "rc=$($a15CwOrder.ExitCode) pend=$($a15CwOrder.Pending) shadow=$($a15CwOrder.ShadowOk)"
    }


    # @spec-test: rule.saturation.equivalence@0239
    # Keep each pair on one URI. The second document must invalidate the first.
    $cases = [Collections.Generic.List[object]]::new()
    function Add-RevisionPair($name, $good, $bad) {
        $cases.Add(@{Name=$name; Good=$good; Bad=$bad})
    }
    $prefix = @'
module Compound
type R = { V: int; B: bool }
let id_pure (a: int) : int =
    ensure (fun r -> r = a)
    a
let f (r: R) (x: int) (i: int) (k: int) : unit =
'@
    $forms = [ordered]@{
        local = '(let z = x + 1 in z < x)'
        alias = '(let z = x + 1 in let w = z in w < x)'
        value = '{ r with V = x + 1 }.V < x'
        flag = '{ r with B = x + 1 < x }.B'
        call = '(let z = id_pure (x + 1) in z < x)'
    }
    foreach ($key in $forms.Keys) {
        $bad = @"
$prefix

    if $($forms[$key]) || i = 0 then
        prove (k <> 0 || i = 0)
[<EntryPoint>]
let main _ = 0
"@
        Add-RevisionPair $key ($bad.Replace('    if ', "    require (x <= 9223372036854775806)`n    if ")) $bad
    }

    $branch = @'
module Branch
let f (x: int) (i: int) (k: int) : unit =
    require (x >= 0)
    if (if k = 0 then x + 1 else x + 1) < 0 || i = 0 then
        prove (k <> 0 || i = 0)
[<EntryPoint>]
let main _ = 0
'@
    Add-RevisionPair branch ($branch.Replace('x >= 0','x >= 0 && x <= 9223372036854775806')) $branch

    # @spec-test: rule.saturation.dependencies@0239
    $read = @'
module Argument
let read (a: int array) (x: int) : int =
    if x >= 0 && x < a.Length then a.[x] else 0
let f (a: int array) (b: int array) : unit =
    require (a.Length > 0 && b.Length > 0)
    if read a (if b.[0] > 0 then 1 else 0) < 10 then
        b.[0] <- 0
        prove (read a (if b.[0] > 0 then 1 else 0) < 10)
[<EntryPoint>]
let main _ = 0
'@
    Add-RevisionPair indexed ($read.Replace('b.[0] <- 0','let v = b.[0]')) $read

    # @spec-test: rule.saturation.identity@0239
    $product = @'
module Snapshot
type Scale = { mutable K: int }
let f (s: Scale) (a: int) (y: int) : unit =
    require (a >= 0 && s.K >= 1)
    let k0 = s.K
    if a <= 50 / k0 then
        s.K <- 9223372036854775807
        let k1 = s.K
        if k1 >= 1 && y >= a * k1 then
            prove (y >= 0)
[<EntryPoint>]
let main _ = 0
'@
    Add-RevisionPair snapshot ($product.Replace('mutable ', '').Replace('s.K <- ', '// ')) $product

    # @spec-test: rule.saturation.revision@0239
    $revision = @'
module Revision
let g (n: int) : int =
    ensure (fun r -> r <= 10)
    10
let f (x: int) (dummy: int array) : unit =
    require (dummy.Length > 0)
    if x < g dummy.[0] && (dummy.[0] <- 1; true) then
        prove (x < 10)
[<EntryPoint>]
let main _ = 0
'@
    Add-RevisionPair ensure $revision ($revision.Replace('<= 10','<= 20').Replace('    10','    20'))

    # @spec-test: rule.saturation.unbounded@0239
    $u = (1..20 | ForEach-Object { "    let u$_ = if c then u$($_-1) else u$($_-1)" }) -join "`n"
    $interval = @"
module IntervalDiamond
let helper (y: int) (a: int array) : int =
    if y >= 0 && y + 1 < a.Length then
        prove (y < a.Length)
        a.[y]
    else 0
let run (a: int array) (c: bool) : int =
    let u0 = a.Length
$u
    helper u20 a
[<EntryPoint>]
let main (argv: string array) =
    let a : int array = Array.zeroCreate 10
    run a (argv.Length = 1)
"@
    $x = (1..18 | ForEach-Object { "    let x$_ = x$($_-1) &&& x$($_-1)" }) -join "`n"
    $bits = @"
module BitsDiamond
let f (a: int) : unit =
    let x0 = a &&& 254
$x
    prove ((x18 &&& 1) = 0)
[<EntryPoint>]
let main _ = 0
"@
    Add-RevisionPair bits $bits ($bits.Replace('254','255'))
    $length = @'
module Length
let f (a: int array) (s: string) : unit =
    prove (a.Length <= 1073741824 && s.Length <= 1073741824)
[<EntryPoint>]
let main _ = 0
'@
    function Test-ProofSite($name, $code, $reject, [string[]]$options = @()) {
        $file = "p0_$name.clef"
        $r = Run-Check $file $code $options
        $line = ($code.Substring(0, $code.IndexOf('prove (')) -split "`n").Count
        if ($reject) {
            $site = [regex]::Escape($file) + ':' + $line + ':'
            $ok = $r.ExitCode -ne 0 -and $r.Output -match "error\[CCS8483\] \[ContractUnsettled\][^\n]*\n[^\n]*$site"
        } else {
            $ok = $r.ExitCode -eq 0 -and $r.Pending -eq 0 -and $r.Violated -eq 0
        }
        if ($ok) { Pass "P0 $name" } else { Fail "P0 $name" $r.Output }
    }
    Test-ProofSite length32 $length $false @('--target','mcu')
    Test-ProofSite length64 $length $true
    Test-ProofSite length32over ($length.Replace('1073741824','1073741823')) $true @('--target','mcu')
    $iv = Run-Check 'p0_interval.clef' $interval
    $ivBad = Run-Check 'p0_interval_open.clef' ($interval.Replace('helper u20 a','helper (a.[0]) a'))
    if ($iv.ExitCode -eq 0 -and $iv.Pending -eq 0 -and ($ivBad.Pending -eq 1) -and (Test-HasDiagAt $ivBad 'CCS8483' 'p0_interval_open.clef' 4)) {
        Pass 'P0 interval diamond'
    } else { Fail 'P0 interval diamond' "$($iv.Output) $($ivBad.Output)" }

    foreach ($case in $cases) {
        Test-ProofSite "$($case.Name)_good" $case.Good $false
        Test-ProofSite "$($case.Name)_bad" $case.Bad $true
    }

    # Standalone LSP documents have no selected target. They cannot assume a
    # physical ceiling, but explicit bounds and constant diamonds still work.
    Add-RevisionPair length ($length.Replace('    prove', "    require (a.Length <= 1073741824 && s.Length <= 1073741824)`n    prove")) $length
    $known = $interval.Replace('u0 = a.Length','u0 = 10')
    Add-RevisionPair interval $known ($interval.Replace('helper u20 a','helper (a.[0]) a'))
    Add-RevisionPair unknownWidth $known $interval
    $physical = $length.Replace('1073741824','140737488355328')
    Add-RevisionPair unknownCeiling ($physical.Replace('    prove', "    require (a.Length <= 140737488355328 && s.Length <= 140737488355328)`n    prove")) $physical

    $psi = [Diagnostics.ProcessStartInfo]::new($ClefExe, 'lsp')
    $psi.UseShellExecute = $false
    $psi.StandardInputEncoding = [Text.UTF8Encoding]::new($false)
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $proc = [Diagnostics.Process]::Start($psi)
    try {
        function Send-Rpc($method, $params, $id = $null) {
            $msg = @{jsonrpc='2.0'; method=$method; params=$params}
            if ($null -ne $id) { $msg.id = $id }
            $json = $msg | ConvertTo-Json -Compress -Depth 8
            $size = [Text.Encoding]::UTF8.GetByteCount($json)
            $proc.StandardInput.Write("Content-Length: $size`r`n`r`n$json")
            $proc.StandardInput.Flush()
        }
        function Read-Rpc {
            $stream = $proc.StandardOutput.BaseStream
            $frame = [Collections.Generic.List[byte]]::new()
            do {
                $byte = $stream.ReadByte()
                if ($byte -lt 0) { throw 'Unexpected LSP EOF' }
                $frame.Add($byte)
            } until ($frame.Count -ge 4 -and $frame[-4] -eq 13 -and $frame[-3] -eq 10 -and $frame[-2] -eq 13 -and $frame[-1] -eq 10)
            if ([Text.Encoding]::ASCII.GetString($frame.ToArray()) -notmatch 'Content-Length: (\d+)') { throw 'Missing LSP message length' }
            $body = [byte[]]::new([int]$Matches[1])
            $stream.ReadExactly($body, 0, $body.Length)
            [Text.Encoding]::UTF8.GetString($body) | ConvertFrom-Json
        }
        Send-Rpc initialize @{capabilities=@{}} 1
        do { $msg = Read-Rpc } until ($msg.id -eq 1)
        Send-Rpc initialized @{}
        $path = Join-Path $tmpDir 'revisions.clef'
        $uri = ([uri]$path).AbsoluteUri
        $version = 0
        $previousRevision = -1
        foreach ($case in $cases) {
            foreach ($mode in 'Good','Bad','Good') {
                $code = $case[$mode]
                $version++
                $doc = @{uri=$uri; version=$version}
                if ($version -eq 1) {
                    [IO.File]::WriteAllText($path, $code)
                    $doc.languageId = 'clef'
                    $doc.text = $code
                    Send-Rpc textDocument/didOpen @{textDocument=$doc}
                } else {
                    Send-Rpc textDocument/didChange @{textDocument=$doc; contentChanges=@(@{text=$code})}
                }
                $diags = @()
                $published = $false
                do {
                    $msg = Read-Rpc
                    if ($msg.method -eq 'textDocument/publishDiagnostics' -and $msg.params.uri -eq $uri) {
                        $published = $true
                        $diags += $msg.params.diagnostics
                    }
                } until ($msg.method -eq 'clef/workspaceUpdated' -and $msg.params.uri -eq $uri)
                $line = ($code.Substring(0, $code.IndexOf('prove (')) -split "`n").Count - 1
                $ok = if ($mode -eq 'Good') { $diags.Count -eq 0 } else {
                    $diags.Count -eq 1 -and $diags[0].code -eq 'CCS8483' -and $diags[0].range.start.line -eq $line
                }
                $label = "P0 LSP $($case.Name) $mode v$version"
                $fresh = $msg.params.revision -gt $previousRevision
                $previousRevision = $msg.params.revision
                if ($fresh -and $published -and $ok) { Pass $label } else { Fail $label ($diags | ConvertTo-Json -Depth 6) }
            }
        }
        Send-Rpc shutdown @{} 2
        do { $msg = Read-Rpc } until ($msg.id -eq 2)
        Send-Rpc exit @{}
    } catch { Fail 'P0 LSP' $_ } finally {
        $proc.StandardInput.Close()
        if (!$proc.WaitForExit(5000)) { $proc.Kill() }
        $proc.Dispose()
    }

    Write-Host "=== Gap 2 Phase B+ R2G Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
