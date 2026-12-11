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
    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    if ($total -ne 12) { throw "Expected 12 cases, ran $total" }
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
