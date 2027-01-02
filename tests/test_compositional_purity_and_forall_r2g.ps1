param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)
$ErrorActionPreference = "Continue"

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_gap1_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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

function Invoke-Clef([string[]]$ArgList, [int]$TimeoutMs = 120000) {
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

function Check-Pos([string]$name, [string]$code) {
    $srcPath = Join-Path $tmpDir ($name + ".clef")
    [System.IO.File]::WriteAllText($srcPath, $code)
    $r = Invoke-Clef -ArgList @("compile", $srcPath, "--check-only", "--analysis", "--no-cache")
    $ctOk = ($r.Output -match "contracts:\s+(\d+)/(\d+)\s+proved" -and $Matches[1] -eq $Matches[2])
    $noViol = ($r.Output -notmatch "\b[1-9]\d*\s+violated\b")
    $noDivPend = ($r.Output -notmatch "DivNonZero:[1-9]")
    $satOk = ($r.Output -match "sat:\s+0\b")
    if ($r.ExitCode -eq 0 -and $r.Output -match "check:\s+OK" -and $ctOk -and $noViol -and $noDivPend -and $satOk) {
        Pass $name
    } else {
        Fail $name ("rc=$($r.ExitCode) out=" + ($r.Output.Trim() -replace "`r?`n", " | "))
    }
}

function Check-Neg([string]$name, [string]$code, [string]$diagCode) {
    $srcPath = Join-Path $tmpDir ($name + ".clef")
    [System.IO.File]::WriteAllText($srcPath, $code)
    $r = Invoke-Clef -ArgList @("compile", $srcPath, "--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r.ExitCode -ne 0 -and $r.Output -match $diagCode) {
        Pass $name
    } else {
        Fail $name ("expected $diagCode, rc=$($r.ExitCode) out=" + ($r.Output.Trim() -replace "`r?`n", " | "))
    }
}

function Check-E2E([string]$name, [string]$code, [string]$expectStdout) {
    $srcPath = Join-Path $tmpDir ($name + ".clef")
    $exePath = Join-Path $tmpDir ($name + ".exe")
    [System.IO.File]::WriteAllText($srcPath, $code)
    $rChk = Invoke-Clef -ArgList @("compile", $srcPath, "--check-only", "--analysis", "--no-cache", "--verify-freeze", "--verify-form", "--shadow-kernel")
    $chkOk = ($rChk.ExitCode -eq 0) `
        -and ($rChk.Output -match "check:\s+OK") `
        -and ($rChk.Output -match "form-verify:\s+OK") `
        -and ($rChk.Output -match "freeze-barrier:\s+stage=buildPhgFromAst\s+OK") `
        -and ($rChk.Output -match "freeze-barrier:\s+stage=verification\s+OK") `
        -and ($rChk.Output -match "shadow-kernel:\s+OK[^\r\n]*diffs=0\b") `
        -and ($rChk.Output -match "rejectedCerts=0\b") `
        -and ($rChk.Output -match "form-kernel:\s+YES[^\r\n]*diffs=0\b")
    $rBuild = Invoke-Clef -ArgList @("compile", $srcPath, "--no-cache", "-o", $exePath)
    $runOk = $false
    $actualOut = ""
    if ($rBuild.ExitCode -eq 0 -and (Test-Path $exePath)) {
        $actualOut = (& $exePath | Out-String).Trim()
        $runOk = ($LASTEXITCODE -eq 0) -and ($actualOut -eq $expectStdout)
    }
    if ($chkOk -and $runOk) {
        Pass $name
    } else {
        Fail $name ("chkOk=$chkOk (rc=$($rChk.ExitCode)) buildRc=$($rBuild.ExitCode) runOk=$runOk actual='$actualOut' expect='$expectStdout' chkOut=" + ($rChk.Output.Trim() -replace "`r?`n", " | "))
    }
}

try {
    Write-Host "=== Gap 1: Observational Purity, Compositional ensure Inference, & Quantified Collection Facts R2G ==="
    Write-Host "Compiler: $ClefExe"

    # -----------------------------------------------------------------------
    # CP-1: Array.forall, View.forall / ReadOnlyView.forall, List.forall, Seq.forall
    #       inside require / ensure / prove
    # -----------------------------------------------------------------------
    $cp1Code = @'
module CP1ForallStdlib

let divAtArray (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length)
    require (Array.forall (fun x -> x >= 1) a)
    ensure (fun r -> r >= 1)
    let q = 100 / a.[i]
    let _ = q
    prove (for k in 0 .. a.Length - 1 -> a.[k] >= 1)
    a.[i]

let divAtView (v: View<int>) (i: int) : int =
    require (0 <= i && i < v.Length)
    require (View.forall (fun x -> x >= 1) (View.asReadOnly v))
    ensure (fun r -> r >= 1)
    let q = 100 / v.[i]
    let _ = q
    v.[i]

let divAtRoView (v: ReadOnlyView<int>) (i: int) : int =
    require (0 <= i && i < v.Length)
    require (ReadOnlyView.forall (fun x -> x >= 1) v)
    ensure (fun r -> r >= 1)
    let q = 100 / v.[i]
    let _ = q
    v.[i]

let proveArrayForallGoal (a: int array) : int array =
    require (for k in 0 .. a.Length - 1 -> a.[k] >= 1)
    ensure (fun r -> Array.forall (fun x -> x >= 1) r)
    prove (Array.forall (fun x -> x >= 1) a)
    a

let listForallRoundtrip (xs: list<int>) : list<int> =
    require (List.forall (fun x -> x >= 1) xs)
    ensure (fun r -> List.forall (fun x -> x >= 1) r)
    prove (for x in xs -> x >= 1)
    let ys = List.map (fun x -> 100 / x) xs
    let _ = ys
    xs

let seqForallRoundtrip (s: Seq<int>) : Seq<int> =
    require (Seq.forall (fun x -> x >= 1) s)
    ensure (fun r -> Seq.forall (fun x -> x >= 1) r)
    prove (for x in s -> x >= 1)
    s

[<EntryPoint>]
let main (_argv: string array) : int =
    let a = [ 2; 4; 5 ]
    let v = View.ofArray a
    let r1 = divAtArray a 1
    let r2 = divAtView v 2
    let r3 = divAtRoView (View.asReadOnly v) 0
    let xs = List.of a
    let _ = listForallRoundtrip xs
    let s = Array.toSeq a
    let _ = seqForallRoundtrip s
    let _ = proveArrayForallGoal a
    Console.writeln (Format.int (r1 + r2 + r3))
    0
'@
    Check-Pos "CP-1_StdlibForallContracts" $cp1Code

    # -----------------------------------------------------------------------
    # CP-2: Custom user-written myForall (local mutables + while + decreases + invariant + ensure)
    #       Zero hardcoded name!
    # -----------------------------------------------------------------------
    $cp2Code = @'
module CP2UserMyForall

let myForall (pred: int -> bool) (a: int array) : bool =
    ensure (fun r -> r = (for k in 0 .. a.Length - 1 -> pred a.[k]))
    let n = a.Length
    let mutable ok = true
    let mutable i = 0
    while i < n && ok do
        invariant (0 <= i && i <= n)
        invariant (ok = (for k in 0 .. i - 1 -> pred a.[k]))
        decreases (n - i)
        let cur = i
        if not (pred a.[cur]) then ok <- false
        i <- cur + 1
    ok

let safeGetAndDiv (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length)
    require (myForall (fun x -> x >= 1) a)
    ensure (fun r -> r >= 1)
    let q = 100 / a.[i]
    let _ = q
    a.[i]

let establishMyForall (a: int array) : int array =
    require (for k in 0 .. a.Length - 1 -> a.[k] >= 1)
    ensure (fun r -> r.Length = a.Length && myForall (fun x -> x >= 1) r)
    prove (myForall (fun x -> x >= 1) a)
    a

[<EntryPoint>]
let main (_argv: string array) : int =
    let a = [ 2; 5; 10 ]
    let b = establishMyForall a
    let v = safeGetAndDiv b 2
    Console.writeln (Format.int v)
    0
'@
    Check-Pos "CP-2_CustomUserMyForall" $cp2Code

    # -----------------------------------------------------------------------
    # CP-3: Negative soundness tests (MUST fail closed with CCS8480)
    # -----------------------------------------------------------------------
    Check-Neg "CP-3a_MutateInputArrayInRequire" @'
module CP3a
let badMutArr (a: int array) : bool =
    if a.Length > 0 then a.[0] <- 0
    true
let f (a: int array) : int =
    require (badMutArr a)
    a.Length
'@ "CCS8480"

    Check-Neg "CP-3b_MutateCapturedRefInRequire" @'
module CP3b
let gCell : ref<int> = ref 0
let badMutRef (x: int) : bool =
    gCell := !gCell + x
    x > 0
let f (x: int) : int =
    require (badMutRef x)
    x
'@ "CCS8480"

    Check-Neg "CP-3c_ImpureLambdaToArrayForall" @'
module CP3c
let f (a: int array) : int =
    let mutable cnt = 0
    let helper (xs: int array) : int =
        require (Array.forall (fun x -> cnt <- cnt + 1; x > 0) xs)
        xs.Length
    helper a
'@ "CCS8480"

    Check-Neg "CP-3c2_ImpureLambdaToUserMyForall" @'
module CP3c2
let myForall (pred: int -> bool) (a: int array) : bool =
    ensure (fun r -> r = (for k in 0 .. a.Length - 1 -> pred a.[k]))
    let n = a.Length
    let mutable ok = true
    let mutable i = 0
    while i < n && ok do
        invariant (0 <= i && i <= n)
        invariant (ok = (for k in 0 .. i - 1 -> pred a.[k]))
        decreases (n - i)
        let cur = i
        if not (pred a.[cur]) then ok <- false
        i <- cur + 1
    ok
let f (a: int array) : int =
    let mutable cnt = 0
    let helper (xs: int array) : int =
        require (myForall (fun x -> cnt <- cnt + 1; x > 0) xs)
        xs.Length
    helper a
'@ "CCS8480"

    Check-Neg "CP-3d_NonTerminatingWhileWithoutDecreases" @'
module CP3d
let badLoop (n: int) : bool =
    let mutable i = 0
    while i < n do
        i <- i + 1
    true
let f (n: int) : int =
    require (badLoop n)
    n
'@ "CCS8480"

    # -----------------------------------------------------------------------
    # CP-4: Quantified propagation across filter, init, and map
    # -----------------------------------------------------------------------
    $cp4Code = @'
module CP4FilterInitMap

let safeDiv100 (x: int) : int =
    require (x > 0)
    ensure (fun r -> r >= 0)
    100 / x

let testFilter (a: int array) : int =
    let res = Array.filter (fun x -> x > 0) a
    prove (for x in res -> x > 0)
    prove (Array.forall (fun x -> x > 0) res)
    if res.Length > 0 then 100 / res.[0] else 0

let testInit (n: int) : int =
    require (n >= 1)
    let res = Array.init n (fun i -> i + 1)
    prove (res.Length = n)
    prove (for k in 0 .. n - 1 -> res.[k] >= 1)
    prove (Array.forall (fun x -> x >= 1) res)
    100 / res.[0]

let testMapLambda (a: int array) : int array =
    require (Array.forall (fun x -> x >= 1) a)
    ensure (fun r -> r.Length = a.Length)
    Array.map (fun x -> safeDiv100 x) a

let testMapNamed (a: int array) : int array =
    require (Array.forall (fun x -> x >= 1) a)
    ensure (fun r -> r.Length = a.Length)
    Array.map safeDiv100 a

[<EntryPoint>]
let main (_argv: string array) : int =
    let raw = [ -3; 0; 4; 5 ]
    let fRes = testFilter raw
    let iRes = testInit 3
    let pos = [ 2; 4; 5 ]
    let m1 = testMapLambda pos
    let m2 = testMapNamed pos
    Console.writeln (Format.int (fRes + iRes + m1.Length + m2.Length))
    0
'@
    Check-Pos "CP-4_FilterInitMapQuantified" $cp4Code

    # -----------------------------------------------------------------------
    # CP-5: Native compilation, --verify-freeze --verify-form --shadow-kernel
    #       (diffs=0, rejectedCerts=0) AND native execution for CP-1, CP-2, CP-4
    # -----------------------------------------------------------------------
    Check-E2E "CP-5a_E2E_CP1" $cp1Code "11"
    Check-E2E "CP-5b_E2E_CP2" $cp2Code "10"
    Check-E2E "CP-5c_E2E_CP4" $cp4Code "131"

    # -----------------------------------------------------------------------
    # CP-6: Existential combinators (Array/View/ReadOnlyView/List/Seq.exists)
    # -----------------------------------------------------------------------
    $cp6Code = @'
module CP6ExistsCombinators

let divArr (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && not (Array.exists (fun x -> x <= 0) a))
    100 / a.[i]

let divView (v: View<int>) (i: int) : int =
    require (0 <= i && i < v.Length && not (View.exists (fun x -> x <= 0) v))
    100 / v.[i]

let divRoView (v: ReadOnlyView<int>) (i: int) : int =
    require (0 <= i && i < v.Length && not (ReadOnlyView.exists (fun x -> x <= 0) v))
    100 / v.[i]

let listExistsNeg (xs: list<int>) : bool =
    require (not (List.exists (fun x -> x <= 0) xs))
    ensure (fun r -> r = true)
    List.forall (fun x -> x > 0) xs

let seqExistsNeg (s: Seq<int>) : bool =
    require (not (Seq.exists (fun x -> x <= 0) s))
    ensure (fun r -> r = true)
    Seq.forall (fun x -> x > 0) s
'@
    Check-Pos "CP-6_ExistsCombinators" $cp6Code

    # -----------------------------------------------------------------------
    # CP-7: Compositional ensure propagation in executable code (if / let)
    # -----------------------------------------------------------------------
    $cp7Code = @'
module CP7ExecutableEnsure

let myForall (pred: int -> bool) (a: int array) : bool =
    ensure (fun r -> r = (for k in 0 .. a.Length - 1 -> pred a.[k]))
    let n = a.Length
    let mutable ok = true
    let mutable i = 0
    while i < n && ok do
        invariant (0 <= i && i <= n && (ok = (for k in 0 .. i - 1 -> pred a.[k])))
        decreases (n - i)
        let cur = i
        if not (pred a.[cur]) then ok <- false
        i <- cur + 1
    ok

let execUser (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length)
    let ok = myForall (fun x -> x >= 1) a
    if ok then 100 / a.[i] else 0

let execArr (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length)
    let ok = Array.forall (fun x -> x >= 1) a
    if ok then 100 / a.[i] else 0

let execExists (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length)
    let bad = Array.exists (fun x -> x <= 0) a
    if not bad then 100 / a.[i] else 0
'@
    Check-Pos "CP-7_ExecutableEnsurePropagation" $cp7Code

    # -----------------------------------------------------------------------
    # CP-8: Named pure predicates, outer capture, Cardinal Sin #9 symmetry,
    #       and direct-return filter/map pipelines
    # -----------------------------------------------------------------------
    $cp8Code = @'
module CP8NamedPredAndPipelines

let isPos (x: int) : bool = x > 0

let safePos (x: int) : int =
    require (x > 0)
    100 / x

let divNamed (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && Array.forall isPos a)
    100 / a.[i]

let divGeOuter (a: int array) (i: int) (m: int) : int =
    require (m >= 1 && 0 <= i && i < a.Length && Array.forall (fun x -> x >= m) a)
    100 / a.[i]

let divSwappedCmp (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && Array.forall (fun x -> 1 <= x) a)
    100 / a.[i]

let filterArrDirect (a: int array) : int array =
    ensure (fun r -> r.Length <= a.Length && (for x in r -> x > 0))
    Array.filter isPos a

let filterListDirect (xs: list<int>) : list<int> =
    ensure (fun r -> for x in r -> x > 0)
    List.filter isPos xs

let filterThenMapArr (a: int array) : int array =
    let pos = Array.filter isPos a
    Array.map safePos pos

let filterThenMapList (xs: list<int>) : list<int> =
    let pos = List.filter isPos xs
    List.map safePos pos
'@
    Check-Pos "CP-8_NamedPredCaptureAndPipelines" $cp8Code

    # -----------------------------------------------------------------------
    # CP-3e..j: Adversarial negative soundness checks
    # -----------------------------------------------------------------------
    Check-Neg "CP-3e_MutRecParamInRequire" @'
module CP3eMutRec
type Box = { mutable V: int }
let mutBox (b: Box) : bool =
    b.V <- 1
    true
let f (b: Box) : int =
    require (mutBox b)
    1
'@ "CCS8480"

    Check-Neg "CP-3f_ImpureNamedPredToArrayForall" @'
module CP3fImpureNamedPred
type Counter = { mutable N: int }
let gCnt : Counter = { N = 0 }
let impurePred (x: int) : bool =
    gCnt.N <- gCnt.N + 1
    x > 0
let f (a: int array) : int =
    require (Array.forall impurePred a)
    1
'@ "CCS8480"

    Check-Neg "CP-3g_NonTermRecInRequire" @'
module CP3gNonTermRec
let rec loopInf (n: int) : bool =
    if n = 0 then true else loopInf (n + 1)
let f (n: int) : int =
    require (loopInf n)
    1
'@ "CCS8480|CCS8486"

    Check-Neg "CP-3h_CaptureGuardBlocksShadowedBinder" @'
module CP3hCaptureGuard
let badCapture (a: int array) (k: int) (i: int) : int =
    require (0 <= i && i < a.Length && Array.forall (fun x -> x >= k) a)
    100 / a.[i]
'@ "CCS8483|DivisorNonZero"

    Check-Neg "CP-3i_ZeroAllowedDivMustFail" @'
module CP3iZeroAllowed
let badDiv (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && Array.forall (fun x -> x >= 0) a)
    100 / a.[i]
'@ "CCS8483|DivisorNonZero"

    Check-Neg "CP-3j_MapMissingElementPrecondMustFail" @'
module CP3jMapMissingPrecond
let safePos (x: int) : int =
    require (x > 0)
    100 / x
let badMap (a: int array) : int array =
    Array.map safePos a
'@ "CCS8483|PreconditionUnsettled"

    Check-Neg "CP-3k_MutateParamViewInRequire" @'
module CP3kMutView
let mutView (v: View<int>) : bool =
    if v.Length > 0 then v.[0] <- 0
    true
let f (v: View<int>) : int =
    require (mutView v)
    1
'@ "CCS8480"

    Check-Neg "CP-3l_ImpureClosureInProve" @'
module CP3lImpureInProve
let f (a: int array) : int =
    let mutable c = 0
    prove (Array.forall (fun x -> c <- c + 1; x >= 0) a || true)
    c
'@ "CCS8480"

    Check-Pos "CP-9_FreshLocalBufAndNestedObsPure" @'
module CP9FreshBufNested
let localBufCheck (a: int array) : bool =
    ensure (fun r -> r = (for k in 0 .. a.Length - 1 -> a.[k] >= 1))
    let n = a.Length
    let buf = Array.zeroCreate n
    let mutable ok = true
    let mutable i = 0
    while i < n && ok do
        invariant (0 <= i && i <= n && (ok = (for k in 0 .. i - 1 -> a.[k] >= 1)))
        decreases (n - i)
        let cur = i
        buf.[cur] <- a.[cur]
        if a.[cur] < 1 then ok <- false
        i <- cur + 1
    ok

let useLocalBuf (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && localBufCheck a)
    100 / a.[i]

let isGe1 (x: int) : bool = x >= 1

let allGe1 (a: int array) : bool =
    ensure (fun r -> r = (for k in 0 .. a.Length - 1 -> a.[k] >= 1))
    Array.forall isGe1 a

let useNested (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && allGe1 a)
    100 / a.[i]
'@

    Check-Pos "CP-10_EmptyCollectionForall" @'
module CP10EmptyColl
let emptyArrOk () : bool =
    let a : int array = []
    prove (Array.forall (fun x -> x > 0) a)
    true
let emptyListOk () : bool =
    let xs : list<int> = Empty
    prove (List.forall (fun x -> x > 0) xs)
    true
'@

    # -----------------------------------------------------------------------
    # CP-11: Executable opaque HOF havoc soundness (MUST fail closed with CCS8483!)
    #        Prevents runtime 0xC0000094 divide-by-zero when an opaque `pred`
    #        mutates record fields, captured/module mutables, or array QFacts!
    # -----------------------------------------------------------------------
    Check-Neg "CP-11a_ExecHofMutBoxMustHavoc" @'
module CP11aHofMutBox
type Box = { mutable V: int }
let badHof (pred: int -> bool) (b: Box) : int =
    require (b.V > 0)
    let _ = pred b.V
    100 / b.V
'@ "CCS8483|DivisorNonZero"

    Check-Neg "CP-11b_ExecHofMutBoxEnsureMustHavoc" @'
module CP11bHofMutBoxEns
type Box = { mutable V: int }
let badHof (pred: int -> bool) (b: Box) : int =
    require (b.V > 0)
    ensure (fun r -> r > 0)
    let _ = pred b.V
    b.V
'@ "CCS8483|PostconditionUnsettled"

    Check-Neg "CP-11c_ExecHofEscapingMutMustHavoc" @'
module CP11cHofEscMut
let badHofLocal () : int =
    let mutable x = 5
    let run (p: int -> bool) : int =
        if x > 0 then
            let _ = p x
            100 / x
        else 0
    run (fun _ -> x <- 0; true)
'@ "CCS8483|DivisorNonZero"

    Check-Neg "CP-11d_ExecHofIfCondMustHavoc" @'
module CP11dHofIf
type Box = { mutable V: int }
let badHofIf (pred: int -> bool) (b: Box) : int =
    require (b.V > 0)
    if pred b.V then 100 / b.V else 0
'@ "CCS8483|DivisorNonZero"

    Check-Neg "CP-11e_ExecHofIfAndCondMustNotReassume" @'
module CP11eHofIfAnd
type Box = { mutable V: int }
let badHofIfAnd (pred: int -> bool) (b: Box) : int =
    if b.V > 0 && pred b.V then 100 / b.V else 0
'@ "CCS8483|DivisorNonZero"

    Check-Neg "CP-11f_ExecHofNonParamQFactMustHavoc" @'
module CP11fHofQFact
let badHofQFact (pred: int -> bool) (a: int array) : int =
    require (a.Length > 0 && (for x in a -> x > 0))
    let _ = pred a.[0]
    100 / a.[0]
'@ "CCS8483|DivisorNonZero"

    Check-Neg "CP-11g_ExecHofWhileBoxMustHavoc" @'
module CP11gHofWhile
type Box = { mutable V: int }
let badHofWhile (pred: int -> bool) (b: Box) (n: int) : int =
    require (b.V > 0 && n >= 0)
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        decreases (n - i)
        if pred b.V then
            let _ = 100 / b.V
            ()
        i <- i + 1
    0
'@ "CCS8483|DivisorNonZero"

    Check-Neg "CP-11h_ArenaFromArrayInRequire" @'
module CP11hArenaFromArr
let badArena (a: int array) : bool =
    let ar = Arena.fromArray a
    let _ = ar
    true
let f (a: int array) : int =
    require (badArena a)
    a.Length
'@ "CCS8480"

    # -----------------------------------------------------------------------
    # CP-12..16: Named-pred exists, obs-pure loop-pred composition, Array.init
    #            named fn, Seq.map element-require, and collection-domain myForall
    # -----------------------------------------------------------------------
    Check-Pos "CP-12_NamedPredArrAndListExists" @'
module CP12NamedExists
let isNonPos (x: int) : bool = x <= 0
let divArr (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && not (Array.exists isNonPos a))
    100 / a.[i]
let listNeg (xs: list<int>) : bool =
    require (not (List.exists isNonPos xs))
    ensure (fun r -> r = true)
    List.forall (fun x -> x > 0) xs
let arrExistsGoal (a: int array) : bool =
    require (Array.forall (fun x -> x > 0) a)
    ensure (fun r -> r = false)
    Array.exists isNonPos a
'@

    Check-Pos "CP-13_ObsPureLoopPredComposition" @'
module CP13ObsPureLoopPred
let predWithLoop (x: int) : bool =
    ensure (fun r -> r = (x >= 1))
    let mutable acc = 0
    let mutable j = 0
    while j < 1 do
        invariant (0 <= j && j <= 1 && acc = j)
        decreases (1 - j)
        acc <- acc + 1
        j <- j + 1
    x >= acc
let useForall (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && Array.forall predWithLoop a)
    100 / a.[i]
let useFilter (a: int array) : int =
    let res = Array.filter predWithLoop a
    prove (for x in res -> x >= 1)
    if res.Length > 0 then 100 / res.[0] else 0
'@

    Check-Pos "CP-14_ArrayInitNamedFnElemRequireAndEnsure" @'
module CP14ArrInitNamed
let mkPos (i: int) : int =
    require (0 <= i && i < 1000)
    ensure (fun r -> r >= 1)
    i + 1
let f (n: int) : int =
    require (1 <= n && n <= 1000)
    let a = Array.init n mkPos
    prove (a.Length = n)
    100 / a.[0]
'@

    Check-Pos "CP-15a_SeqMapNamedElemRequire" @'
module CP15aSeqMapNamed
let safePos (x: int) : int =
    require (x > 0)
    100 / x
let f (s: Seq<int>) : Seq<int> =
    require (Seq.forall (fun x -> x > 0) s)
    Seq.map safePos s
'@

    Check-Neg "CP-15b_SeqMapMissingPrecondMustFail" @'
module CP15bSeqMapMissing
let safePos (x: int) : int =
    require (x > 0)
    100 / x
let f (s: Seq<int>) : Seq<int> =
    Seq.map safePos s
'@ "CCS8483|PreconditionUnsettled"

    Check-Pos "CP-16_UserMyForallCollectionDomainEnsure" @'
module CP16MyForallColl
let myForallColl (pred: int -> bool) (a: int array) : bool =
    ensure (fun r -> r = (for x in a -> pred x))
    let n = a.Length
    let mutable ok = true
    let mutable i = 0
    while i < n && ok do
        invariant (0 <= i && i <= n && (ok = (for k in 0 .. i - 1 -> pred a.[k])))
        decreases (n - i)
        let cur = i
        if not (pred a.[cur]) then ok <- false
        i <- cur + 1
    ok
let useIt (a: int array) (i: int) : int =
    require (0 <= i && i < a.Length && myForallColl (fun x -> x >= 1) a)
    100 / a.[i]
'@

    Write-Host ""
    Write-Host "SUMMARY: $passed/$($passed + $failed) passed"
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue }
}
