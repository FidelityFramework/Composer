param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$work = New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot ('clef_live_actor_' + [guid]::NewGuid().ToString('N')))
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
    $expectedMissing = switch -Wildcard ($name) {
        'LR06_*' { 'runSystem', 'currentToken', 'superviseFault' }
        'LR07_*' { 'runSystem', 'currentToken', 'superviseFault' }
        'LR08_*' { 'var', 'set', 'map1', 'map2', 'stabilize', 'read' }
        default { 'runSystem' }
    }
    $missing = @($errors | Where-Object {
        $_.code -ceq 'CCS0039' -and
        $_.message -cmatch "^Undefined function or constructor \('([^']+)'\)$" -and
        $expectedMissing -ccontains $Matches[1]
    })
    $details = ($errors | ForEach-Object { "$($_.line):$($_.col) $($_.code) $($_.message)" }) -join ' | '
    if ($ExpectRed -and ($missing.Count -eq 0 -or $missing.Count -ne $errors.Count -or $res.ok -or $res.rc -eq 0)) {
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

$header = @'
module ActorRuntimeBattery
open Clef.Core.Actors
open Clef.Core.Reactors
open Clef.Core.SI

'@

try {
    RunNativeStdout 'LR01_LiveSpawnDistinctSelfAndTellNative' ($header + @'
let handle (state: int) (msg: int) =
    let me : ActorRef<int> = Actor.self ()
    Console.write (Format.int me.Slot)
    Console.write "="
    Console.writeln (Format.int msg)
    state

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn handle 0 with
        | Ok a ->
            match Actor.spawn handle 0 with
            | Ok b ->
                match Actor.tell a 11 with
                | Ok _ ->
                    match Actor.tell b 22 with
                    | Ok _ -> 0
                    | Error _ -> 1
                | Error _ -> 2
            | Error _ -> 3
        | Error _ -> 4)
'@) "0=11`n1=22"

    RunNativeStdout 'LR02_LivePostAndReplySuspendsAndResumesCallerNative' ($header + @'
let doubleRequest (state: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok (req * 2)
    state

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn doubleRequest 0 with
        | Ok b ->
            let caller (state: int) (message: int) =
                let x = state + message
                match Actor.postAndReply b 21 with
                | Ok answer -> Console.writeln (Format.int (answer + x))
                | Error _ -> Console.writeln "rpc-error"
                state
            match Actor.spawn caller 5 with
            | Ok a ->
                match Actor.tell a 3 with
                | Ok _ -> 0
                | Error _ -> 1
            | Error _ -> 2
        | Error _ -> 3)
'@) '50'

    RunNativeStdout 'LR03_LiveChainedRpcAtoBtoCNative' ($header + @'
let leaf (state: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    Console.write "C,"
    ReplyToken.reply tok (req * 2)
    state

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn leaf 0 with
        | Ok c ->
            let middle (state: int) (msg: int * ReplyToken<int>) =
                let (req, tok) = msg
                Console.write "B>,"
                let answer =
                    match Actor.postAndReply c (req + 1) with
                    | Ok n -> state + n
                    | Error _ -> -100
                Console.write "<B,"
                ReplyToken.reply tok answer
                state
            match Actor.spawn middle 5 with
            | Ok b ->
                let caller (state: int) (msg: int) =
                    Console.write "A>,"
                    match Actor.postAndReply b msg with
                    | Ok n -> Console.writeln (Format.int (state + n))
                    | Error _ -> Console.writeln "rpc-error"
                    state
                match Actor.spawn caller 3 with
                | Ok a ->
                    match Actor.tell a 10 with
                    | Ok _ -> 0
                    | Error _ -> 1
                | Error _ -> 2
            | Error _ -> 3
        | Error _ -> 4)
'@) 'A>,B>,C,<B,30'

    RunNativeStdout 'LR04_LiveOwnedRpcRefusalRecoversRequestNative' ($header + @'
let sink (state: int) (msg: int) = state + msg

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn sink 0 with
        | Ok target ->
            let caller (state: int) (msg: int) =
                let request = state + msg
                let mutable credit = true
                while credit do
                    match Actor.tell target 0 with
                    | Ok _ -> ()
                    | Error _ -> credit <- false
                match Actor.tryPostAndReplyOwned 1<ms> target request with
                | Error (RpcOwnedTimeout recovered) -> Console.writeln (Format.int recovered)
                | Error (RpcOwnedAdmissionRefused recovered) -> Console.writeln (Format.int recovered)
                | _ -> Console.writeln "unexpected-rpc-result"
                state
            match Actor.spawn caller 7100 with
            | Ok a ->
                match Actor.tell a 23 with
                | Ok _ -> 0
                | Error _ -> 1
            | Error _ -> 2
        | Error _ -> 3)
'@) '7123'

    RunNativeStdout 'LR05_LiveArmTimerAndQuiescedCancelNative' ($header + @'
let cancelSecond (state: int) (msg: int * ReplyToken<int>) =
    let (operation, tok) = msg
    let result =
        match PlatformAsync.cancel tok.Caller operation with
        | QuiescedNow -> 1
        | _ -> 0
    ReplyToken.reply tok result
    state

let handle (registrar: ActorRef<int * ReplyToken<int>>) (state: int) (msg: int) =
    match msg with
    | 1 ->
        let _ = Actor.armTimer 5<ms> 77
        let second = Actor.armTimer 1000<ms> 88
        match Actor.postAndReply registrar second with
        | Ok 1 -> Console.writeln "quiesced"
        | _ -> Console.writeln "cancel-error"
    | tag -> Console.writeln (Format.int tag)
    state

[<EntryPoint>]
let main (_args: array<string>) : int =
    let rc = Actor.runSystem 64 (fun () ->
        match Actor.spawn cancelSecond 0 with
        | Ok registrar ->
            match Actor.spawn (fun state msg -> handle registrar state msg) 0 with
            | Ok a ->
                match Actor.tell a 1 with
                | Ok _ -> 0
                | Error _ -> 1
            | Error _ -> 2
        | Error _ -> 3)
    Console.writeln "drained"
    rc
'@) "quiesced`n77`ndrained"

    RunNativeStdout 'LR06_LiveProsperoRestartAndStaleTokenRejectedNative' ($header + @'
let handle (state: int) (msg: int) =
    Console.writeln (Format.int msg)
    state

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn handle 0 with
        | Error _ -> 1
        | Ok a ->
            let tok0 : IncarnationToken = Prospero.currentToken a
            let d = Prospero.superviseFault a OneForOne 3 1000<ms>
            let tok1 : IncarnationToken = Prospero.currentToken a
            if tok1.Gen = tok0.Gen + 1 then
                match Actor.sendWithToken tok0 1 with
                | Ok _ -> 2
                | Error _ ->
                    Console.writeln "stale-rejected"
                    match Actor.tell a 2 with
                    | Ok () -> 0
                    | Error _ -> 3
            else 4)
'@) "stale-rejected`n2"

    RunNativeStdout 'LR07_LiveProsperoOneForAllAndRestForOneNative' ($header + @'
let handle (state: int) (msg: int) = state + msg

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn handle 0 with
        | Error _ -> 1
        | Ok a ->
            match Actor.spawn handle 0 with
            | Error _ -> 2
            | Ok b ->
                match Actor.spawn handle 0 with
                | Error _ -> 3
                | Ok c ->
                    let gen (target: ActorRef<int>) =
                        let token : IncarnationToken = Prospero.currentToken target
                        token.Gen
                    let ga0 = gen a
                    let gb0 = gen b
                    let gc0 = gen c
                    let _ = Prospero.superviseFault b RestForOne 3 1000<ms>
                    let ga1 = gen a
                    let gb1 = gen b
                    let gc1 = gen c
                    if ga1 = ga0 && gb1 = gb0 + 1 && gc1 = gc0 + 1 then
                        Console.writeln "rest-for-one:b,c"
                        let _ = Prospero.superviseFault a OneForAll 3 1000<ms>
                        if gen a = ga1 + 1 && gen b = gb1 + 1 && gen c = gc1 + 1 then
                            Console.writeln "one-for-all:a,b,c"
                            0
                        else 4
                    else 5)
'@) "rest-for-one:b,c`none-for-all:a,b,c"

    RunNativeStdout 'LR08_LiveIncrementalCutoffDiamondNative' ($header + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let mutable cRuns = 0
    let x = Incremental.var 0
    let y = Incremental.var 0
    let a = Incremental.map1 (fun p q -> p = q) x (fun v -> v % 2)
    let b = Incremental.map1 (fun p q -> p = q) y (fun v -> v)
    let c = Incremental.map2 (fun p q -> p = q) a b (fun av bv ->
        cRuns <- cRuns + 1
        av + bv)
    let snapshot () =
        let _ = Incremental.stabilize ()
        Console.write (Format.int (Incremental.read c))
        Console.write ","
        Console.write (Format.int cRuns)
    snapshot ()
    Console.write ","
    Incremental.set x 2
    Incremental.set y 1
    snapshot ()
    Console.write ","
    Incremental.set x 4
    snapshot ()
    0
'@) '0,1,1,2,1,2'

    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    if ($total -ne 8) { throw "Expected 8 cases, ran $total" }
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
    if ([IO.Path]::GetDirectoryName($path) -eq $PSScriptRoot -and $work.Name -match '^clef_live_actor_[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}
