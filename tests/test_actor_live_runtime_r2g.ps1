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

    # --- Wave-5 Audit Regression Pins (LR09..LR20) ---

    # LR09 (F2-02): laSubst lexical shadowing
    RunNativeStdout 'LR09_LiveLaSubstShadowingNative' ($header + @'
let echo (s: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok (req + 100)
    s

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn echo 0 with
        | Ok b ->
            let caller (s: int) (m: int) =
                let m = m + 50
                match Actor.postAndReply b m with
                | Ok m ->
                    Console.write "reply="
                    Console.write (Format.int m)
                | Error _ -> Console.write "err"
                s
            match Actor.spawn caller 0 with
            | Ok a ->
                let _ = Actor.tell a 7
                0
            | Error _ -> 1
        | Error _ -> 2)
'@) 'reply=157'

    # LR10 (F2-03): Short-circuit && and || RPC without invoking spy
    RunNativeStdout 'LR10_LiveShortCircuitAndOrRpcNative' ($header + @'
let spy (s: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    Console.write "SPY!"
    ReplyToken.reply tok req
    s + 1

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn spy 0 with
        | Ok sp ->
            let caller (s: int) (m: int) =
                let r1 = (m > 100) && (match Actor.postAndReply sp m with | Ok _ -> true | Error _ -> false)
                let r2 = (m < 100) || (match Actor.postAndReply sp m with | Ok _ -> true | Error _ -> false)
                Console.write (if r1 then "T" else "F")
                Console.write (if r2 then "T" else "F")
                s
            match Actor.spawn caller 0 with
            | Ok a ->
                let _ = Actor.tell a 5
                0
            | Error _ -> 1
        | Error _ -> 2)
'@) 'FT'

    # LR11 (F2-04 + F2-25): Hygienic Incremental.map2 & unannotated bool inference
    RunNativeStdout 'LR11_LiveIncrementalHygienicMap2AndBoolInferNative' ($header + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    let x = Incremental.var 10
    let y = Incremental.var 20
    let sum = Incremental.map2 (fun a b -> a = b) x y (fun rtK1 b -> rtK1 + b)
    let bVar = Incremental.var true
    let inv = Incremental.map1 (fun p q -> p = q) bVar (fun v -> not v)
    let _ = Incremental.stabilize ()
    Console.write (Format.int (Incremental.read sum))
    Console.write ","
    Console.write (if Incremental.read inv then "T" else "F")
    Incremental.set bVar false
    let _ = Incremental.stabilize ()
    Console.write ","
    Console.write (if Incremental.read inv then "T" else "F")
    0
'@) '30,F,T'

    # LR12 (F2-05): Sustained 4200 RPC turns with live-across ActorRef<int>
    RunNativeStdout 'LR12_LiveSustained4200RpcTurnsNative' ($header + @'
let echo (s: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok (req + 1)
    s

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 20000 (fun () ->
        match Actor.spawn echo 0 with
        | Ok e ->
            let looper (s: int) (msg: int) =
                let me : ActorRef<int> = Actor.self ()
                match Actor.postAndReply e msg with
                | Ok next ->
                    if next >= 4200 then
                        Console.write "DONE:"
                        Console.write (Format.int next)
                    else
                        let _ = Actor.tell me next
                        ()
                | Error _ -> Console.write "ERR"
                s + 1
            match Actor.spawn looper 0 with
            | Ok l ->
                let _ = Actor.tell l 0
                0
            | Error _ -> 1
        | Error _ -> 2)
'@) 'DONE:4200'

    # LR13 (F2-06 + F3-06): Monotonic BootEpoch across sequential runs + nested Actor.runSystem
    RunNativeStdout 'LR13_LiveMonotonicBootEpochAndNestedRunSystemNative' ($header + @'
let sink (s: int) (m: int) =
    Console.write "M("
    Console.write (Format.int m)
    Console.write ");"
    s + m

[<EntryPoint>]
let main (_args: array<string>) : int =
    let mutable savedRef : ActorRef<int> = { BootEpoch = 1; Slot = 0 }
    let ep1 = Actor.runSystem 32 (fun () ->
        match Actor.spawn sink 0 with
        | Ok a ->
            savedRef <- a
            a.BootEpoch
        | Error _ -> -1)
    let ep2 = Actor.runSystem 32 (fun () ->
        match Actor.spawn sink 0 with
        | Ok b ->
            let staleRes =
                match Actor.tell savedRef 99 with
                | Error _ -> "REJ"
                | Ok _ -> "ACC"
            Console.write staleRes
            Console.write ";"
            let _ = Actor.tell b 10
            let _ = Actor.runSystem 16 (fun () ->
                let _ = Actor.tell b 20
                0)
            let _ = Actor.tell b 30
            b.BootEpoch
        | Error _ -> -1)
    Console.write "E="
    Console.write (Format.int ep1)
    Console.write ","
    Console.write (Format.int ep2)
    0
'@) 'REJ;M(10);M(20);M(30);E=1,2'

    # LR14 (F2-07 + F3-03): Full 16/16 mailbox control-plane timer delivery + zeroed words
    RunNativeStdout 'LR14_LiveFullMailboxCtrlTimerAndZeroedWordsNative' ($header + @'
type MsgRec : struct = { Tag: int; Secret: int }

let worker (s: int) (m: MsgRec) =
    if m.Tag = 1 then
        let _ = Actor.armTimer 5<ms> 77
        s
    elif m.Tag = 77 then
        Console.write "tm="
        Console.write (Format.int m.Tag)
        Console.write ",sec="
        Console.write (Format.int m.Secret)
        Console.write ";"
        s + 1
    else
        s + 1

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 128 (fun () ->
        match Actor.spawn worker 0 with
        | Ok w ->
            let mutable okCnt = 0
            let mutable rejCnt = 0
            match Actor.tell w { Tag = 1; Secret = 12345 } with
            | Ok _ -> okCnt <- okCnt + 1
            | Error RpcAdmissionRefused -> rejCnt <- rejCnt + 1
            | Error _ -> ()
            for i = 2 to 17 do
                match Actor.tell w { Tag = 2; Secret = 99999 } with
                | Ok _ -> okCnt <- okCnt + 1
                | Error RpcAdmissionRefused -> rejCnt <- rejCnt + 1
                | Error _ -> ()
            Console.write "fill="
            Console.write (Format.int okCnt)
            Console.write ",rej="
            Console.write (Format.int rejCnt)
            Console.write ";"
            0
        | Error _ -> 1)
'@) 'fill=16,rej=1;tm=77,sec=0;'

    # LR15 (F2-08): Runtime self-RPC refusal
    RunNativeStdout 'LR15_LiveRuntimeSelfRpcRefusalNative' ($header + @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        let mutable selfBox : ActorRef<int * ReplyToken<int>> = { BootEpoch = 1; Slot = 0 }
        let behav (s: int) (msg: int * ReplyToken<int>) =
            let (req, tok) = msg
            if req = 1 then
                match Actor.postAndReply selfBox 2 with
                | Error RpcAdmissionRefused -> Console.write "SELF_REFUSED"
                | Error _ -> Console.write "OTHER_ERR"
                | Ok _ -> Console.write "UNEXPECTED_OK"
            ReplyToken.reply tok req
            s
        match Actor.spawn behav 0 with
        | Ok a ->
            selfBox <- a
            let caller (s: int) (m: int) =
                let _ = Actor.postAndReply a m
                s
            match Actor.spawn caller 0 with
            | Ok c ->
                let _ = Actor.tell c 1
                0
            | Error _ -> 1
        | Error _ -> 2)
'@) 'SELF_REFUSED'

    # LR16 (F2-09 + F2-10 + F2-24): Fail-closed diagnostics (aux=-7) + wrapper block helper
    $lr16a = TestNegCompileMsgBool 'LR16a_EntryPostAndReply' 'Live actor or incremental' 'Turn fuel' ($header + @'
let echo (s: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok req
    s

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 32 (fun () ->
        match Actor.spawn echo 0 with
        | Ok b ->
            match Actor.postAndReply b 1 with
            | Ok v -> v
            | Error _ -> 0
        | Error _ -> 1)
'@)
    $lr16b = TestNegCompileMsgBool 'LR16b_17WordReply' 'Live actor or incremental' 'Turn fuel' ($header + @'
type Big17 : struct = {
    W0: int; W1: int; W2: int; W3: int; W4: int; W5: int; W6: int; W7: int;
    W8: int; W9: int; W10: int; W11: int; W12: int; W13: int; W14: int; W15: int; W16: int
}
let echo (s: int) (msg: int * ReplyToken<Big17>) =
    let (_, tok) = msg
    ReplyToken.reply tok { W0=0;W1=1;W2=2;W3=3;W4=4;W5=5;W6=6;W7=7;W8=8;W9=9;W10=10;W11=11;W12=12;W13=13;W14=14;W15=15;W16=16 }
    s
[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 16 (fun () ->
        match Actor.spawn echo 0 with
        | Ok _ -> 0
        | Error _ -> 1)
'@)
    $lr16c = TestNegCompileMsgBool 'LR16c_17WordIncVar' 'Live actor or incremental' 'Turn fuel' ($header + @'
type Big17 : struct = {
    W0: int; W1: int; W2: int; W3: int; W4: int; W5: int; W6: int; W7: int;
    W8: int; W9: int; W10: int; W11: int; W12: int; W13: int; W14: int; W15: int; W16: int
}
[<EntryPoint>]
let main (_args: array<string>) : int =
    let v = Incremental.var { W0=0;W1=1;W2=2;W3=3;W4=4;W5=5;W6=6;W7=7;W8=8;W9=9;W10=10;W11=11;W12=12;W13=13;W14=14;W15=15;W16=16 }
    let r = Incremental.read v
    r.W0
'@)
    $lr16d = TestNativeStdoutBool 'LR16d_WrapperBlockHelper' ($header + @'
let echo (s: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok (req * 3)
    s

let helper (b: ActorRef<int * ReplyToken<int>>) (s: int) (m: int) =
    match Actor.postAndReply b m with
    | Ok v -> Console.write (Format.int (v + s))
    | Error _ -> Console.write "ERR"
    s

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn echo 0 with
        | Ok b ->
            match Actor.spawn (fun s m -> let m2 = m + 1; helper b s m2) 10 with
            | Ok a ->
                let _ = Actor.tell a 4
                0
            | Error _ -> 1
        | Error _ -> 2)
'@) '25'
    Record 'LR16_LiveFailClosedAuxDiagAndWrapperBlockNative' ($lr16a -and $lr16b -and $lr16c -and $lr16d) "entry=$lr16a rep17=$lr16b inc17=$lr16c wrap=$lr16d"

    # LR17 (F2-11 + F2-12 + F2-13 + F3-04): Prospero retireToken -> RpcCalleeStopped, self-restart state reset, Temporary & neg window
    $lr17a = TestNativeStdoutBool 'LR17a_RetireStopped' ($header + @'
let slowCallee (s: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok req
    s

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn slowCallee 0 with
        | Ok callee ->
            let caller (s: int) (m: int) =
                match Actor.postAndReply callee m with
                | Error RpcCalleeStopped -> Console.write "STOPPED"
                | Error RpcCalleeCrashed -> Console.write "CRASHED"
                | Error _ -> Console.write "OTHER"
                | Ok _ -> Console.write "OK"
                s
            let killer (s: int) (m: int) =
                let tok : IncarnationToken = Prospero.currentToken callee
                Prospero.retireToken tok
                s
            match Actor.spawn caller 0 with
            | Ok c ->
                match Actor.spawn killer 0 with
                | Ok k ->
                    let _ = Actor.tell c 1
                    let _ = Actor.tell k 1
                    0
                | Error _ -> 1
            | Error _ -> 2
        | Error _ -> 3)
'@) 'STOPPED'
    $lr17b = TestNativeStdoutBool 'LR17b_SelfRestartAndSuperviseEdge' ($header + @'
let worker (s: int) (m: int) =
    if m = 1 then
        let me : ActorRef<int> = Actor.self ()
        let _ = Prospero.superviseFault me OneForOne 3 1000<ms>
        999
    else
        Console.write (Format.int s)
        Console.write ","
        s + m

let idle (s: int) (m: int) = s + m

let dirStr (d: SupervisorDirective) =
    match d with
    | DirRestart -> "R"
    | DirStop -> "S"
    | DirEscalate -> "E"
    | DirRetire -> "T"

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn worker 7 with
        | Ok w ->
            let _ = Actor.tell w 1
            let _ = Actor.runSystem 16 (fun () -> 0)
            let _ = Actor.tell w 2
            match Actor.spawn idle 0 with
            | Ok a ->
                match Actor.spawn idle 0 with
                | Ok b ->
                    let d1 = Prospero.superviseFault a Temporary 0 1000<ms>
                    let d2 = Prospero.superviseFault b OneForOne 3 (-1<ms>)
                    Console.write (dirStr d1)
                    Console.write ","
                    Console.write (dirStr d2)
                    0
                | Error _ -> 1
            | Error _ -> 2
        | Error _ -> 3)
'@) 'S,E7,'
    Record 'LR17_LiveProsperoRetireSelfRestartAndSuperviseEdgeNative' ($lr17a -and $lr17b) "retireStopped=$lr17a selfRestartAndEdge=$lr17b"

    # LR18 (F2-14 + F3-05): Timer 42 + PlatformAsync.submit 42 -> cancel/onComplete completes op cleanly
    RunNativeStdout 'LR18_LiveTimerAndPlatformAsyncSameTagNative' ($header + @'
let worker (s: int) (m: int) =
    if m = 1 then
        let me : ActorRef<int> = Actor.self ()
        let tok : IncarnationToken = Prospero.currentToken me
        let _ = Actor.armTimer 5<ms> 42
        PlatformAsync.submit tok 42
        let st1 =
            match PlatformAsync.cancel tok 42 with
            | CancelPending -> "P"
            | QuiescedNow -> "Q"
        PlatformAsync.onComplete tok 42
        Console.write st1
        Console.write ","
        s
    elif m = 42 then
        Console.write "T42"
        s + 1
    else s

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn worker 0 with
        | Ok w ->
            let _ = Actor.tell w 1
            0
        | Error _ -> 1)
'@) 'P,T42'

    # LR19 (F2-17 + F2-18 + F2-19 + F2-20): Non-Block RPC, two RPCs in one expr, struct State/local/Req + owned RPC + local shadow
    $lr19a = TestNativeStdoutBool 'LR19a_MultiRpcAndStructOwned' ($header + @'
type StRec : struct = { Base: int; Tag: int }
type ReqRec : struct = { X: int; Y: int }

let responder (s: int) (msg: ReqRec * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok (req.X + req.Y)
    s

let fullSink (s: int) (m: ReqRec) = s + m.X

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 128 (fun () ->
        match Actor.spawn responder 0 with
        | Ok b ->
            match Actor.spawn fullSink 0 with
            | Ok sink ->
                let nonBlock (s: int) (m: int) =
                    match Actor.postAndReply b { X = m; Y = 1 } with
                    | Ok v -> Console.write (Format.int v); Console.write ","; s
                    | Error _ -> s
                let multiAndStruct (s: StRec) (m: int) =
                    let loc : StRec = { Base = s.Base + m; Tag = 9 }
                    let sum2 =
                        (match Actor.postAndReply b { X = 1; Y = 2 } with | Ok v -> v | Error _ -> 0) +
                        (match Actor.postAndReply b { X = 3; Y = 4 } with | Ok v -> v | Error _ -> 0)
                    let mutable fill = true
                    while fill do
                        match Actor.tell sink { X = 0; Y = 0 } with
                        | Ok _ -> ()
                        | Error _ -> fill <- false
                    let recov =
                        match Actor.tryPostAndReplyOwned 1<ms> sink { X = 50; Y = 6 } with
                        | Error (RpcOwnedAdmissionRefused r) -> r.X + r.Y
                        | Error (RpcOwnedTimeout r) -> r.X + r.Y
                        | _ -> -1
                    Console.write (Format.int (loc.Base + loc.Tag + sum2 + recov))
                    s
                match Actor.spawn nonBlock 0 with
                | Ok a1 ->
                    match Actor.spawn multiAndStruct { Base = 100; Tag = 1 } with
                    | Ok a2 ->
                        let _ = Actor.tell a1 10
                        let _ = Actor.tell a2 5
                        0
                    | Error _ -> 1
                | Error _ -> 2
            | Error _ -> 3
        | Error _ -> 4)
'@) '11,180'
    $lr19b = TestNativeStdoutBool 'LR19b_LocalWorkerShadow' ($header + @'
let echo (s: int) (msg: int * ReplyToken<int>) =
    let (r, t) = msg
    ReplyToken.reply t (r + 100)
    s

let worker (b: ActorRef<int * ReplyToken<int>>) (s: int) (m: int) =
    match Actor.postAndReply b m with
    | Ok v -> s + v
    | Error _ -> s

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        let worker (s: int) (m: int) =
            Console.write (Format.int (s + m))
            s + m
        match Actor.spawn worker 10 with
        | Ok a ->
            let _ = Actor.tell a 5
            0
        | Error _ -> 1)
'@) '15'
    Record 'LR19_LiveNonBlockMultiRpcStructOwnedAndLocalShadowNative' ($lr19a -and $lr19b) "multiStructOwned=$lr19a localShadow=$lr19b"

    # LR20 (F2-21 + F2-22 + F2-23): unit/tag-only DU + eval order + single-eval wrapper + tuple capture + dead runSystem
    $lr20a = TestNativeStdoutBool 'LR20a_UnitTagDuAndInc' ($header + @'
type SignalKind : struct =
    | Ping
    | Pong

let unitActor (s: int) (_m: unit) =
    Console.write "U,"
    s + 1

let duActor (s: int) (m: SignalKind) =
    match m with
    | Ping -> Console.write "PI,"
    | Pong -> Console.write "PO,"
    s + 1

[<EntryPoint>]
let main (_args: array<string>) : int =
    let uVar = Incremental.var ()
    let duVar = Incremental.var Ping
    let duMap = Incremental.map1 (fun a b -> a = b) duVar (fun k -> match k with | Ping -> Pong | Pong -> Ping)
    let _ = Incremental.stabilize ()
    let _ : unit = Incremental.read uVar
    match Incremental.read duMap with
    | Pong -> Console.write "IPO,"
    | Ping -> Console.write "IPI,"
    Actor.runSystem 32 (fun () ->
        match Actor.spawn unitActor 0 with
        | Ok ua ->
            match Actor.spawn duActor 0 with
            | Ok da ->
                let _ = Actor.tell ua ()
                let _ = Actor.tell da Ping
                let _ = Actor.tell da Pong
                0
            | Error _ -> 1
        | Error _ -> 2)
'@) 'IPO,U,PI,PO,'
    $lr20b = TestNativeStdoutBool 'LR20b_EvalOrderWrapperTuple' ($header + @'
let echo (s: int) (msg: int * ReplyToken<int>) =
    let (r, t) = msg
    ReplyToken.reply t r
    s

let wrapHelper (b: ActorRef<int * ReplyToken<int>>) (k: int) (s: int) (m: int) =
    match Actor.postAndReply b (k + m) with
    | Ok v -> Console.write (Format.int v); Console.write ";"
    | Error _ -> ()
    s

[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn echo 0 with
        | Ok b ->
            let tup = (10, 20)
            let orderActor (s: int) (m: int) =
                let (t1, t2) = tup
                let _ = Actor.postAndReply (Console.write "TGT,"; b) (Console.write "REQ;"; t1 + t2 + m)
                s
            match Actor.spawn orderActor 0 with
            | Ok a1 ->
                match Actor.spawn (fun s m -> wrapHelper b (Console.write "K;"; 5) s m) 0 with
                | Ok a2 ->
                    let _ = Actor.tell a1 1
                    let _ = Actor.tell a2 2
                    0
                | Error _ -> 1
            | Error _ -> 2
        | Error _ -> 3)
'@) 'TGT,REQ;K;7;'
    $lr20c = TestNativeStdoutBool 'LR20c_DeadRunSystemSingleImg' ($header + @'
let deadHelper () =
    Actor.runSystem 8 (fun () -> 0)

[<EntryPoint>]
let main (_args: array<string>) : int =
    let me : ActorRef<int> = Actor.self ()
    match Actor.tell me 1 with
    | Error RpcAdmissionRefused ->
        Console.write "SINGLE_IMG_OK"
        0
    | _ ->
        Console.write "SINGLE_IMG_BAD"
        1
'@) 'SINGLE_IMG_OK'
    Record 'LR20_LiveUnitTagDuEvalOrderWrapperTupleAndDeadRunSystemNative' ($lr20a -and $lr20b -and $lr20c) "unitDu=$lr20a evalWrapTup=$lr20b deadRun=$lr20c"

    $green = @($results.Values | Where-Object { $_ }).Count
    $total = $results.Count
    if ($total -ne 20) { throw "Expected 20 cases, ran $total" }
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
