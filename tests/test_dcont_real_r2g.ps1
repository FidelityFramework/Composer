param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$work = New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot ('clef_real_dcont_' + [guid]::NewGuid().ToString('N')))
$results = [ordered]@{}

function CheckJson([string]$file) {
    $stdout = & $ClefExe compile $file --check-only --analysis --no-cache --diag-format json 2>&1
    $rc = $LASTEXITCODE
    $raw = $stdout -join [Environment]::NewLine
    $j = $raw | ConvertFrom-Json -ErrorAction Stop
    if ($j.ok -isnot [bool] -or $null -eq $j.diagnostics) { throw "Invalid compiler diagnostic JSON for $file (rc=$rc): $raw" }
    return @{ ok = $j.ok; rc = $rc; diagnostics = @($j.diagnostics) }
}

function Record([string]$name, [bool]$pass, [string]$detail) {
    $results.Add($name, $pass)
    $tag = if ($pass) { 'GREEN' } else { 'RED' }
    Write-Host "[$tag] $name  $detail"
}

function CompileFailure([string]$name, [string]$file, $res) {
    $errors = @($res.diagnostics | Where-Object severity -eq error)
    $missing = @($errors | Where-Object { $_.code -ceq 'CCS0039' -and $_.message -match "\('(create|yieldCut|step|clone|abort)'\)" })
    $details = ($errors | ForEach-Object { "$($_.line):$($_.col) $($_.code) $($_.message)" }) -join ' | '
    # Unknown DCont types also erase case-bound values and the branch result.
    $unexpected = @($errors | Where-Object {
        $_ -notin $missing -and
        !($_.code -ceq 'CCS0039' -and $_.message -match "Undefined type name \('DCont(Handle|Step)'\)") -and
        !($_.code -ceq 'CCS0001' -and $_.message -ceq 'Pattern does not match scrutinee type' -and $_.snippet -match '^\s*\| DCont') -and
        !($_.code -ceq 'CCS0039' -and $_.message -match "identifier \('value'\)" -and $_.snippet -match 'Format\.int value') -and
        !($name -like 'DC02_*' -and $_.code -ceq 'CCS0001' -and $_.message -ceq "Type mismatch: expected 'int', got 'unit'" -and $_.snippet.Trim() -ceq 'baseVal + a + b)')
    })
    if ($ExpectRed -and ($missing.Count -eq 0 -or $res.ok -or $res.rc -eq 0 -or $unexpected.Count -gt 0)) {
        throw "Unverified baseline for $file : $details"
    }
    Record $name $false $details
}

function RunNativeStdout([string]$name, [string]$src, [string]$expectedStdout) {
    $file = Join-Path $work "$name.clef"
    $exe = Join-Path $work "$name.exe"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --no-cache -o $exe 2>&1
    if ($LASTEXITCODE -ne 0) {
        CompileFailure $name $file (CheckJson $file)
        if (-not $ExpectRed) { Write-Host ($cOut -join [Environment]::NewLine) }
        return
    }
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Compiler produced no executable for $name" }
    $start = [Diagnostics.ProcessStartInfo]::new($exe)
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $proc.StandardOutput.ReadToEndAsync()
        $stderr = $proc.StandardError.ReadToEndAsync()
        if (-not $proc.WaitForExit(15000)) {
            $proc.Kill()
            $proc.WaitForExit()
            throw "$name timed out in native execution"
        }
        $out = $stdout.Result.Replace([Environment]::NewLine, [string][char]10).TrimEnd([char]10)
        $pass = $proc.ExitCode -eq 0 -and $out -ceq $expectedStdout
        if ($ExpectRed -and !$pass) { throw "Unexpected native failure for $name (rc=$($proc.ExitCode), stdout='$out', stderr='$($stderr.Result)')" }
        Record $name $pass "rc=$($proc.ExitCode) stdout='$out' stderr='$($stderr.Result)'"
    } finally { $proc.Dispose() }
}

function RunNegativeCode([string]$name, [string]$expectedCode, [string]$src) {
    $file = Join-Path $work "$name.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errors = @($res.diagnostics | Where-Object severity -eq error)
    if (!$res.ok -and $res.rc -ne 0 -and $errors.Count -gt 0 -and
        @($errors | Where-Object code -cne $expectedCode).Count -eq 0) {
        Record $name $true $expectedCode
    } else {
        CompileFailure $name $file $res
    }
}

function TestNegCodeBool([string]$tag, [string]$expectedCode, [string]$src) {
    $file = Join-Path $work "$tag.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errors = @($res.diagnostics | Where-Object severity -eq error)
    return (!$res.ok -and $res.rc -ne 0 -and $errors.Count -gt 0 -and
        @($errors | Where-Object code -cne $expectedCode).Count -eq 0)
}

function TestPosCheckBool([string]$tag, [string]$src) {
    $file = Join-Path $work "$tag.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $res = CheckJson $file
    $errors = @($res.diagnostics | Where-Object severity -eq error)
    return ($res.ok -and $res.rc -eq 0 -and $errors.Count -eq 0)
}

function TestNegCompileMsgBool([string]$tag, [string]$pattern, [string]$forbidPattern, [string]$src) {
    $file = Join-Path $work "$tag.clef"
    $exe = Join-Path $work "$tag.exe"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --no-cache -o $exe 2>&1
    $rc = $LASTEXITCODE
    $raw = ($cOut -join ' | ')
    $hasPat = $raw -match $pattern
    $hasForbid = if ($forbidPattern) { $raw -match $forbidPattern } else { $false }
    return ($rc -ne 0 -and $hasPat -and (-not $hasForbid))
}

function TestNativeStdoutBool([string]$tag, [string]$src, [string]$expectedStdout) {
    $file = Join-Path $work "$tag.clef"
    $exe = Join-Path $work "$tag.exe"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    $cOut = & $ClefExe compile $file --no-cache -o $exe 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) { return $false }
    $start = [Diagnostics.ProcessStartInfo]::new($exe)
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $proc.StandardOutput.ReadToEndAsync()
        $stderr = $proc.StandardError.ReadToEndAsync()
        if (-not $proc.WaitForExit(15000)) { $proc.Kill(); $proc.WaitForExit(); return $false }
        $out = $stdout.Result.Replace([Environment]::NewLine, [string][char]10).TrimEnd([char]10)
        return ($proc.ExitCode -eq 0 -and $out -ceq $expectedStdout)
    } finally { $proc.Dispose() }
}

$header = @'
module DContBattery
open Clef.Core.Actors

'@

# Keep each driver's dynamic step at a single call site. DC10 separately
# exercises the statically visible repeated consumption of a single binding.
$driver = @'
let advance (h: DContHandle<int,int,int>) (n: int) = DCont.step h n

let yielded (step: DContStep<int,int>) =
    match step with
    | DContSuspended value ->
        Console.write (Format.int value)
        Console.write ","
    | _ -> Console.write "wrong-yield,"

let completed (step: DContStep<int,int>) =
    match step with
    | DContCompleted value -> Console.write (Format.int value)
    | _ -> Console.write "wrong-completion"

'@

try {
    $sequential = ($header + $driver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h = DCont.create 3 (fun () ->
        let baseVal = 100
        let a = DCont.yieldCut 1 10
        let b = DCont.yieldCut 2 20
        let c = DCont.yieldCut 3 30
        baseVal + a + b + c)
    yielded (advance h 0)
    yielded (advance h 1)
    yielded (advance h 2)
    completed (advance h 3)
    0
'@)
    RunNativeStdout 'DC01_SequentialMultiCutNative' $sequential '10,20,30,106'

    RunNativeStdout 'DC02_BranchIfAndMatchAcrossCutsNative' ($header + $driver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let run (flag: bool) =
        let h = DCont.create 4 (fun () ->
            let baseVal = 40
            let a =
                if flag then DCont.yieldCut 1 11
                else DCont.yieldCut 2 22
            let b =
                match a with
                | 3 -> DCont.yieldCut 3 (baseVal + a)
                | _ -> DCont.yieldCut 4 (baseVal - a)
            baseVal + a + b)
        yielded (advance h 0)
        yielded (advance h (if flag then 3 else 7))
        completed (advance h 9)
    run true
    Console.write ","
    run false
    0
'@) '11,43,52,22,33,56'

    RunNativeStdout 'DC03_WhileLoopCutNative' ($header + $driver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h = DCont.create 1 (fun () ->
        let mutable i = 0
        let mutable acc = 0
        while i < 3 do
            let delta = DCont.yieldCut 1 i
            acc <- acc + delta
            i <- i + 1
        acc)
    yielded (advance h 0)
    yielded (advance h 4)
    yielded (advance h 7)
    completed (advance h 10)
    0
'@) '0,1,2,21'

    RunNativeStdout 'DC04_ForLoopCutNative' ($header + $driver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h = DCont.create 1 (fun () ->
        let mutable acc = 0
        for i = 1 to 3 do
            let delta = DCont.yieldCut 1 i
            acc <- acc + delta
        acc)
    yielded (advance h 0)
    yielded (advance h 5)
    yielded (advance h 11)
    completed (advance h 21)
    0
'@) '1,2,3,37'

    RunNativeStdout 'DC05_MultiShotCloneDivergenceNative' ($header + $driver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h = DCont.create 1 (fun () ->
        let x = 10
        let delta = DCont.yieldCut 1 x
        x + delta)
    match advance h 0 with
    | DContSuspended 10 ->
        let c = DCont.clone h
        completed (advance h 5)
        Console.write ","
        completed (advance c 100)
    | _ -> Console.write "wrong-yield"
    0
'@) '15,110'

    RunNativeStdout 'DC06_MultiShotNestedCloneNative' ($header + $driver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h = DCont.create 2 (fun () ->
        let a = DCont.yieldCut 1 10
        let b = DCont.yieldCut 2 (10 + a)
        a * 10 + b)
    yielded (advance h 0)
    let c1 = DCont.clone h
    yielded (advance c1 5)
    let c2 = DCont.clone c1
    yielded (advance h 9)
    completed (advance h 1)
    Console.write ","
    completed (advance c1 2)
    Console.write ","
    completed (advance c2 3)
    0
'@) '10,15,19,91,52,53'

    RunNativeStdout 'DC07_AbortAndCutClaimOnceNative' ($header + $driver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h = DCont.create 1 (fun () -> DCont.yieldCut 1 4)
    match advance h 0 with
    | DContSuspended 4 ->
        Console.write (if DCont.abort h then "true," else "false,")
        Console.write (if DCont.abort h then "true," else "false,")
        match advance h 1 with
        | DContAborted -> Console.write "aborted"
        | _ -> Console.write "wrong-step"
    | _ -> Console.write "wrong-yield"
    0
'@) 'true,false,aborted'

    RunNativeStdout 'DC08_SingleShotRuntimeDoubleStepAbortedNative' ($header + $driver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h = DCont.create 1 (fun () ->
        Console.write "entered,"
        let a = DCont.yieldCut 1 7
        a + 10)
    yielded (advance h 0)
    completed (advance h 5)
    match advance h 99 with
    | DContAborted -> Console.write ",aborted"
    | _ -> Console.write ",wrong-step"
    0
'@) 'entered,7,15,aborted'

    RunNegativeCode 'DC09_Neg_OutOfRangeCut_CCS8364' 'CCS8364' ($header + @'
let invalid () : DContHandle<int,int,int> =
    DCont.create 2 (fun () -> DCont.yieldCut 5 0)
'@)

    RunNegativeCode 'DC10_Neg_StaticDoubleStep_CCS8365' 'CCS8365' ($header + @'
let invalid () =
    let h : DContHandle<int,int,int> = DCont.create 1 (fun () -> DCont.yieldCut 1 4)
    let _ = DCont.step h 1
    DCont.step h 2
'@)

    RunNegativeCode 'DC11_Neg_CloneCapturesCHandleOrMutable_CCS8366' 'CCS8366' ($header + @'
let invalid (seed: int) =
    let mutable outer = seed
    let h : DContHandle<int,int,int> = DCont.create 1 (fun () ->
        let n = DCont.yieldCut 1 outer
        outer <- outer + n
        outer)
    DCont.clone h
'@)

    $name = 'DC12_MlirHygiene_IndexSwitchAndZeroCast'
    $file = Join-Path $work 'DC01_SequentialMultiCutNative.clef'
    $mlir = Join-Path $work "$name.mlir"
    $cOut = & $ClefExe compile $file --emit-mlir --no-cache -o $mlir 2>&1
    if ($LASTEXITCODE -ne 0) {
        CompileFailure $name $file (CheckJson $file)
        if (-not $ExpectRed) { Write-Host ($cOut -join [Environment]::NewLine) }
    } else {
        $ir = Get-Content -LiteralPath $mlir -Raw
        $switches = [regex]::Matches($ir, '\bscf\.index_switch\b').Count
        $casts = [regex]::Matches($ir, '\bunrealized_conversion_cast\b').Count
        $intrinsics = [regex]::Matches($ir, '\bDCont\.').Count
        Record $name ($switches -gt 0 -and $casts -eq 0 -and $intrinsics -eq 0) "index_switch=$switches casts=$casts DCont=$intrinsics"
    }

    # --- Wave-5 Audit Regression Pins (DC13..DC22) ---

    $fmtDriver = @'
let advance (h: DContHandle<int,int,int>) (n: int) = DCont.step h n

let stepFmt (step: DContStep<int,int>) =
    match step with
    | DContSuspended v ->
        Console.write "S("
        Console.write (Format.int v)
        Console.write ");"
    | DContCompleted v ->
        Console.write "C("
        Console.write (Format.int v)
        Console.write ");"
    | DContAborted -> Console.write "A;"

'@

    # DC13 (F1-01): LetTup with outer shadowing (both across cut and cut-free)
    RunNativeStdout 'DC13_LetTupOuterShadowingNative' ($header + $fmtDriver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let p1 = 900
    let p2 = 800
    let h1 = DCont.create 1 (fun () ->
        let (p1, p2) = (10, 20)
        let r = DCont.yieldCut 1 p1
        p1 + p2 + r)
    stepFmt (advance h1 0)
    stepFmt (advance h1 5)
    let a = 900
    let b = 800
    let h2 = DCont.create 1 (fun () ->
        let r = DCont.yieldCut 1 1
        let (a, b) = (10, 20)
        a + b + r)
    stepFmt (advance h2 0)
    stepFmt (advance h2 5)
    0
'@) 'S(10);C(35);S(1);C(35);'

    # DC14 (F1-02): Match binding across cut + inner for/lambda shadowing live let
    RunNativeStdout 'DC14_MatchAndInnerForLambdaShadowNative' ($header + $fmtDriver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let mv = 999
    let h1 = DCont.create 1 (fun () ->
        match Some 42 with
        | Some mv ->
            let r = DCont.yieldCut 1 mv
            mv + r
        | None -> 0)
    stepFmt (advance h1 0)
    stepFmt (advance h1 8)
    let x = 777
    let h2 = DCont.create 1 (fun () ->
        let x = 100
        let r = DCont.yieldCut 1 x
        let mutable s = 0
        for x = 1 to 3 do
            s <- s + x
        x + s + r)
    stepFmt (advance h2 0)
    stepFmt (advance h2 5)
    let h3 = DCont.create 1 (fun () ->
        let x = 10
        let r = DCont.yieldCut 1 x
        let f = fun (x: int) -> x * 2
        let _ = f 3
        x + 10 + r)
    stepFmt (advance h3 0)
    stepFmt (advance h3 1)
    0
'@) 'S(42);C(50);S(100);C(111);S(10);C(21);'

    # DC15 (F1-03): Lexical shadowing in branch & outer capture before inner shadow
    RunNativeStdout 'DC15_LexicalShadowAndOuterCaptureNative' ($header + $fmtDriver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h1 = DCont.create 1 (fun () ->
        let x = 10
        if true then
            let x = 99
            let _ = DCont.yieldCut 1 x
            ()
        else ()
        x)
    stepFmt (advance h1 0)
    stepFmt (advance h1 0)
    let x = 100
    let h2 = DCont.create 1 (fun () ->
        let y = x
        let _ = DCont.yieldCut 1 y
        let x = 5
        x + y)
    stepFmt (advance h2 0)
    stepFmt (advance h2 0)
    0
'@) 'S(99);C(10);S(100);C(105);'

    # DC16 (F1-05): CCS8366 on : struct, noCopy in BOTH DCont.cloneFrame and DCont.clone
    $dc16a = TestNegCodeBool 'DC16a_CloneFrameNoCopy' 'CCS8366' ($header + @'
type OwnedHandle : struct, noCopy = { Fd: int }
let invalid (oh: OwnedHandle) =
    let f = DCont.frame 1 (fun (x: int) -> oh.Fd + x)
    let g = DCont.cloneFrame f
    DCont.resume g 1
'@)
    $dc16b = TestNegCodeBool 'DC16b_CloneNoCopy' 'CCS8366' ($header + @'
type OwnedHandle : struct, noCopy = { Fd: int }
let invalid (oh: OwnedHandle) =
    let h : DContHandle<int,int,int> = DCont.create 1 (fun () ->
        let r = DCont.yieldCut 1 oh.Fd
        oh.Fd + r)
    DCont.clone h
'@)
    Record 'DC16_Neg_NoCopyStructCloneFrameAndClone_CCS8366' ($dc16a -and $dc16b) "cloneFrame=$dc16a clone=$dc16b"

    # DC17 (F1-06): CCS8365 alias/loop double-step + mutable reassign clean
    $dc17a = TestNegCodeBool 'DC17a_AliasDoubleStep' 'CCS8365' ($header + @'
let invalid () =
    let h : DContHandle<int,int,int> = DCont.create 1 (fun () -> DCont.yieldCut 1 1)
    let h2 = h
    let _ = DCont.step h 0
    DCont.step h2 0
'@)
    $dc17b = TestNegCodeBool 'DC17b_LoopDoubleStep' 'CCS8365' ($header + @'
let invalid () =
    let h : DContHandle<int,int,int> = DCont.create 1 (fun () -> DCont.yieldCut 1 1)
    for i = 1 to 2 do
        let _ = DCont.step h i
        ()
'@)
    $dc17c = TestPosCheckBool 'DC17c_MutReassignClean' ($header + @'
let valid () =
    let mutable h : DContHandle<int,int,int> = DCont.create 0 (fun () -> 1)
    let _ = DCont.step h 0
    h <- DCont.create 0 (fun () -> 2)
    let _ = DCont.step h 0
    0
'@)
    Record 'DC17_LinearAliasLoop_CCS8365_AndMutReassignClean' ($dc17a -and $dc17b -and $dc17c) "alias=$dc17a loop=$dc17b mutClean=$dc17c"

    # DC18 (F1-07): Pool reclamation > 4096 frames + stale handle ABA returns DContAborted
    RunNativeStdout 'DC18_PoolReclaim4200AndAbaNative' ($header + $fmtDriver + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let mutable ok = 0
    let mutable fail = 0
    let mutable stale : DContHandle<int,int,int> = { Id = 0; State = 0; CutClaim = 0 }
    for i = 1 to 4200 do
        let h = DCont.create 1 (fun () ->
            let r = DCont.yieldCut 1 i
            r + i)
        if i = 1 then stale <- h
        match advance h 0 with
        | DContSuspended v ->
            if v = i then
                match advance h 10 with
                | DContCompleted c ->
                    if c = i + 10 then ok <- ok + 1 else fail <- fail + 1
                | _ -> fail <- fail + 1
            else fail <- fail + 1
        | _ -> fail <- fail + 1
    let aba =
        match advance stale 0 with
        | DContAborted -> "ABA_OK"
        | _ -> "ABA_BAD"
    Console.write "ok="
    Console.write (Format.int ok)
    Console.write ",fail="
    Console.write (Format.int fail)
    Console.write ","
    Console.write aba
    0
'@) 'ok=4200,fail=0,ABA_OK'

    # DC19 (F1-08): 40 distinct DCont.create sites of same handle type (zero CCS8488)
    $dc19Lines = New-Object System.Collections.Generic.List[string]
    $dc19Exp = 0
    for ($i = 1; $i -le 40; $i++) {
        $dc19Lines.Add("    let h$i = DCont.create 1 (fun () -> let r = DCont.yieldCut 1 $i; r + $i)")
        $dc19Lines.Add("    match advance h$i 0 with | DContSuspended v -> sum <- sum + v | _ -> ()")
        $dc19Lines.Add("    match advance h$i 1 with | DContCompleted v -> sum <- sum + v | _ -> ()")
        $dc19Exp += $i + ($i + 1)
    }
    $dc19Src = $header + $fmtDriver + @"
[<EntryPoint>]
let main (_args: array<string>) : int =
    let mutable sum = 0
$($dc19Lines -join "`n")
    Console.write (Format.int sum)
    0
"@
    RunNativeStdout 'DC19_FortyCreateSitesSameHandleTypeNative' $dc19Src "$dc19Exp"

    # DC20 (F1-09 + F1-11 + F1-14 + F1-15): unit param, clone(if), literal cut expr + type annot
    RunNativeStdout 'DC20_UnitParamCloneIfAndLiteralCutNative' ($header + $fmtDriver + @'
let literal CUT1 = 1

[<EntryPoint>]
let main (_args: array<string>) : int =
    let hUnit = DCont.create 1 (fun (u: unit) ->
        let r = DCont.yieldCut 1 10
        let _ = u
        r + 1)
    stepFmt (advance hUnit 0)
    stepFmt (advance hUnit 10)
    let cond = true
    let h1 = DCont.create 1 (fun () -> let r = DCont.yieldCut 1 10; r + 100)
    let h2 = DCont.create 1 (fun () -> let r = DCont.yieldCut 1 20; r + 200)
    stepFmt (advance h1 0)
    stepFmt (advance h2 0)
    let c = DCont.clone (if cond then h1 else h2)
    stepFmt (advance c 7)
    stepFmt (advance h1 3)
    let hLit = DCont.create 1 (fun () ->
        let r = (DCont.yieldCut (CUT1 + 0) 10 : int)
        r + 5)
    stepFmt (advance hLit 0)
    stepFmt (advance hLit 7)
    0
'@) 'S(10);C(11);S(10);S(20);C(107);C(103);S(10);C(12);'

    # DC21 (F1-10 / F3-02): Unsupported DCont.create shape diagnostic message accuracy
    $dc21a = TestNegCompileMsgBool 'DC21a_NonLambdaCreate' 'Delimited continuation' 'Turn fuel' ($header + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let f () = 1
    let h : DContHandle<int,int,int> = DCont.create 0 f
    match DCont.step h 0 with
    | DContSuspended v -> v
    | DContCompleted v -> v
    | DContAborted -> 0
'@)
    $dc21b = TestNegCompileMsgBool 'DC21b_LiveStringAcrossCut' 'Delimited continuation' 'Turn fuel' ($header + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let h : DContHandle<int,int,int> = DCont.create 1 (fun () ->
        let s = "hello"
        let r = DCont.yieldCut 1 10
        r + s.Length)
    match DCont.step h 0 with
    | DContSuspended v -> v
    | DContCompleted v -> v
    | DContAborted -> 0
'@)
    Record 'DC21_Neg_UnsupportedShapeDiagMessage' ($dc21a -and $dc21b) "nonLambda=$dc21a liveString=$dc21b"

    # DC22 (F1-12 + F1-13): DCont.abort on noCopy -> CCS8367 + nested create & flat struct/tuple across cut
    $dc22a = TestNegCodeBool 'DC22a_AbortNoCopy' 'CCS8367' ($header + @'
type OwnedHandle : struct, noCopy = { Fd: int }
let invalid (oh: OwnedHandle) =
    let h : DContHandle<int,int,int> = DCont.create 1 (fun () ->
        let r = DCont.yieldCut 1 oh.Fd
        oh.Fd + r)
    DCont.abort h
'@)
    $dc22b = TestNativeStdoutBool 'DC22b_NestedStructTuple' ($header + $fmtDriver + @'
type PairRec : struct = { A: int; B: int }

[<EntryPoint>]
let main (_args: array<string>) : int =
    let hOuter = DCont.create 1 (fun () ->
        let recVal : PairRec = { A = 12; B = 30 }
        let tupVal = (7, true)
        let hInner = DCont.create 1 (fun () ->
            let iv = DCont.yieldCut 1 3
            iv + 1)
        let innerOut =
            match advance hInner 0 with
            | DContSuspended y ->
                match advance hInner (y + 2) with
                | DContCompleted c -> c
                | _ -> 0
            | _ -> 0
        let r = DCont.yieldCut 1 innerOut
        let (tn, tb) = tupVal
        recVal.A + recVal.B + (if tb then tn else 0) + r)
    stepFmt (advance hOuter 0)
    stepFmt (advance hOuter 10)
    0
'@) 'S(6);C(59);'
    Record 'DC22_AbortNoCopy_CCS8367_AndNestedStructTupleNative' ($dc22a -and $dc22b) "abortNoCopy=$dc22a nestedStructTuple=$dc22b"

    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    if ($total -ne 22) { throw "Expected 22 cases, ran $total" }
    Write-Host "Summary: $green/$total GREEN"
    if ($ExpectRed) {
        if ($green -ne 0) { exit 1 }
        Write-Host "RED baseline confirmed ($total/$total RED)."
        exit 0
    }
    if ($green -ne $total) { exit 1 }
    exit 0
} finally {
    $path = [IO.Path]::GetFullPath($work.FullName)
    if ([IO.Path]::GetDirectoryName($path) -eq $PSScriptRoot -and $work.Name -match '^clef_real_dcont_[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}
