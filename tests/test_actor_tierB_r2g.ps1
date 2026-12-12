param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [switch]$ExpectRed
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ClefExe = (Get-Item -LiteralPath $ClefExe).FullName
$work = New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot ('clef_actor_tierB_' + [guid]::NewGuid().ToString('N')))
$results = [ordered]@{}

function Record([string]$name, [bool]$pass, [string]$detail, [bool]$verifiedRed = $false) {
    $results.Add($name, $pass)
    $tag = if ($pass) { 'GREEN' } else { 'RED' }
    Write-Host "[$tag] $name  $detail"
    if ($ExpectRed -and !$pass -and !$verifiedRed) { throw "Unverified baseline for $name" }
}

function Source([string]$tag, [string]$src) {
    $file = Join-Path $work "$tag.clef"
    [IO.File]::WriteAllText($file, $src, [Text.UTF8Encoding]::new($false))
    return $file
}

function ReadDiagnostics($stdout, [int]$rc, [string]$file) {
    $j = ($stdout -join [Environment]::NewLine) | ConvertFrom-Json
    if ($j.ok -isnot [bool] -or $null -eq $j.diagnostics) { throw "Invalid diagnostic JSON for $file (rc=$rc)" }
    $errors = @($j.diagnostics | Where-Object severity -eq error)
    $detail = ($errors | ForEach-Object { "$($_.code) $($_.message)" } | Select-Object -Unique) -join ' | '
    if (!$detail) { $detail = "rc=$rc, errors=0" }
    return @{ ok = $j.ok; rc = $rc; errors = $errors; sat = $j.summary.proofTables.satCount; detail = $detail }
}

function CheckJson([string]$file) {
    $stdout = & $ClefExe compile $file --check-only --analysis --no-cache --diag-format json 2>&1
    return ReadDiagnostics $stdout $LASTEXITCODE $file
}

function Rejected($res, [string]$code, [string]$message = '.') {
    return (!$res.ok -and $res.rc -ne 0 -and $res.errors.Count -gt 0 -and
        @($res.errors | Where-Object { $_.code -cnotmatch $code -or $_.message -notmatch $message }).Count -eq 0)
}

# Match the highlighted token as well as the code. Include recovery diagnostics from
# the unsupported operator, one-argument spawn, and unresolved CE builder.
function KnownCompileFailure([string]$name, $res) {
    $expected = switch -Regex ($name) {
        '^TB0[123]_' { if ($res.detail -notmatch 'Turn fuel check cannot be elided') { return $false }; 'CCS0001@turnStrictFuel' }
        '^TB04_' { 'CCS0010@! CCS0001@a CCS0001@Error CCS0001@Ok' }
        '^TB05_' { 'CCS0039@receive' }
        '^TB07_' { 'CCS0039@ActorBehavior CCS0001@beh CCS0001@spawn CCS0039@spawnState CCS0001@Error CCS0001@Ok CCS0039@b CCS0001@b' }
        '^TB(08|09|10)_' { 'CCS0039@postAndReplyContract' }
        '^TB11_' { 'CCS8492@{ CCS0039@observe CCS0001@sum CCS0001@picked' }
        '^TB12_' { 'CCS0039@observe' }
        '^TB13_' { 'CCS0039@observe CCS0039@unobserve' }
        '^TB15_' { if ($res.detail -notmatch 'unsupported payload type') { return $false }; 'CCS0001@var CCS0001@map1 CCS0039@observe CCS0001@read CCS0001@set' }
        default { return $false }
    }
    if ($res.ok -or $res.rc -eq 0 -or !$res.errors.Count) { return $false }
    $actual = foreach ($e in $res.errors) {
        if ($e.col -lt 1 -or $e.col - 1 + $e.length -gt $e.snippet.Length) { return $false }
        $token = $e.snippet.Substring($e.col - 1, $e.length)
        "$($e.code)@$token"
    }
    return !(Compare-Object ($expected.Split(' ') | Sort-Object -Unique) ($actual | Sort-Object -Unique) -CaseSensitive)
}

function NativeOutput([string]$exe) {
    $start = [Diagnostics.ProcessStartInfo]::new($exe)
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $proc.StandardOutput.ReadToEndAsync()
        $stderr = $proc.StandardError.ReadToEndAsync()
        if (!$proc.WaitForExit(15000)) { $proc.Kill(); $proc.WaitForExit(); throw "$exe timed out" }
        $out = $stdout.Result.Replace([Environment]::NewLine, [string][char]10).TrimEnd([char]10)
        return @{ rc = $proc.ExitCode; stdout = $out; stderr = $stderr.Result }
    } finally { $proc.Dispose() }
}

function CompileFailure([string]$name, $res) {
    Record $name $false $res.detail (KnownCompileFailure $name $res)
}

function RunPositive([string]$name, [string]$src, [string]$expected, [switch]$Mlir, [switch]$FuelIr, [switch]$Analysis) {
    $file = Source $name $src
    if ($Analysis) {
        $res = CheckJson $file
        if (!$res.ok -or $res.rc -ne 0 -or $res.errors.Count) { CompileFailure $name $res; return }
        if ($res.sat -ne 0) {
            Record $name $false "analysis satCount=$($res.sat)"
            return
        }
    }
    if ($Mlir -or $FuelIr) {
        $irFile = Join-Path $work "$name.mlir"
        $out = & $ClefExe compile $file --no-cache --emit-mlir --diag-format json -o $irFile 2>&1
        if ($LASTEXITCODE -ne 0) { CompileFailure $name (ReadDiagnostics $out $LASTEXITCODE $file); return }
        $ir = [IO.File]::ReadAllText($irFile)
        if ($ir -notmatch '\bfunc\.func\b') { throw "$name produced no MLIR functions" }
        $casts = [regex]::Matches($ir, 'unrealized_conversion_cast').Count
        if ($FuelIr) {
            $leaks = [regex]::Matches($ir, 'turnStrictFuel').Count
            # Include generic quoted operations and operations with SSA results.
            $ops = [regex]::Matches($ir, '(?m)^\s*(?:%[^=\r\n]+?\s*=\s*)?"?(?<dialect>[a-zA-Z_]\w*)\.(?<op>\w+)')
            $standard = 'builtin', 'func', 'scf', 'arith', 'cf', 'index', 'memref', 'llvm', 'math', 'vector'
            $custom = @($ops | Where-Object {
                $_.Groups['dialect'].Value -cnotin $standard -or $_.Groups['op'].Value -match 'fuel'
            }).Count
            Record $name ($casts -eq 0 -and $leaks -eq 0 -and $custom -eq 0) "casts=$casts turnStrictFuel=$leaks customFuel=$custom"
            return
        }
        if ($casts) { Record $name $false "casts=$casts"; return }
    }
    $exe = Join-Path $work "$name.exe"
    $out = & $ClefExe compile $file --no-cache --diag-format json -o $exe 2>&1
    if ($LASTEXITCODE -ne 0) {
        $res = ReadDiagnostics $out $LASTEXITCODE $file
        if ($name -like 'TB12_*' -and (KnownCompileFailure $name $res)) {
            # Exercise read independently while the missing observe API masks its behavior.
            $control = Source 'TB12_read_control' ($src.Replace('Incremental.observe y', '()'))
            $log = & $ClefExe compile $control --no-cache -o $exe 2>&1
            if ($LASTEXITCODE -ne 0) { throw "TB12 read control failed to compile: $log" }
            $run = NativeOutput $exe
            Record $name $false "$($res.detail); read control rc=$($run.rc) stdout='$($run.stdout)'" ($run.rc -eq 0 -and $run.stdout -ceq '0,0')
        } else { CompileFailure $name $res }
        return
    }
    $run = NativeOutput $exe
    Record $name ($run.rc -eq 0 -and $run.stdout -ceq $expected) "rc=$($run.rc) stdout='$($run.stdout)' stderr='$($run.stderr)'"
}

$header = @'
module M
open Clef.Core.Actors
open Clef.Core.Reactors
open Clef.Core.SI

'@
$entry = @'
[<EntryPoint>]
let main (_args: array<string>) : int =

'@
$dynamic = @'
let run (fuel: int) (n: int) =
    Actor.turnStrictFuel fuel (fun () ->
        let mutable acc = 0
        let mutable i = 0
        while i < n do
            acc <- acc + i
            i <- i + 1
        acc)

'@

try {
    RunPositive 'TB01_DynamicTurnFuelExhaustedNative' ($header + $dynamic + $entry + @'
    match run 10 5 with
    | Ok v ->
        Console.write "ok="
        Console.write (Format.int v)
        match run 10 500 with
        | Error RpcBudgetFault ->
            Console.write ",fault=BudgetFault"
            0
        | _ -> 1
    | Error _ -> 2
'@) 'ok=10,fault=BudgetFault'

    $rpcMain = @'
[<EntryPoint>]
let main (_args: array<string>) : int =
    Actor.runSystem 64 (fun () ->
        match Actor.spawn server 0 with
        | Error _ -> 1
        | Ok srv ->
            let caller (s: int) (m: int) =
                CALL
                s
            match Actor.spawn caller 0 with
            | Error _ -> 2
            | Ok a ->
                match Actor.tell a 1 with
                | Ok _ -> 0
                | Error _ -> 3)
'@
    $worker = @'
let server (s: int) (msg: int * ReplyToken<int>) =
    let (n, tok) = msg
    match Actor.turnStrictFuel 8 (fun () ->
        let mutable acc = 0
        let mutable i = 0
        while i < n do
            acc <- acc + i
            i <- i + 1
        acc) with
    | Ok ans -> ReplyToken.reply tok ans
    | Error _ -> ReplyToken.reply tok (-1)
    s

'@
    $call = @'
match Actor.postAndReply srv 200 with
                | Error RpcBudgetFault -> Console.write "caller=BudgetFault"
                | _ -> Console.write "unexpected"
'@
    RunPositive 'TB02_DynamicTurnFuelInsideActorClaimsFateBudgetFaultNative' ($header + $worker + $rpcMain.Replace('CALL', $call)) 'caller=BudgetFault'

    RunPositive 'TB03_DynamicTurnFuelMlirHygiene' ($header + $dynamic.Replace('turnStrictFuel fuel','turnStrictFuel 10') + $entry + @'
    match Actor.turnStrictFuel 100 (fun () ->
        let mutable i = 0
        while i < 5 do
            invariant (0 <= i && i <= 5)
            decreases (5 - i)
            i <- i + 1
        i) with
    | Ok n ->
        match run 10 n with
        | Ok v -> v
        | Error _ -> 1
    | Error _ -> 2
'@) -FuelIr

    $twoMessages = @'
    Actor.runSystem 64 (fun () ->
        match Actor.spawn handle 0 with
        | Error _ -> 1
        | Ok a ->
            match SEND1 with
            | Error _ -> 2
            | Ok _ ->
                match SEND2 with
                | Ok _ -> 0
                | Error _ -> 3)
'@
    $handle = @'
let handle (s: int) (msg: int) =
    Console.write (Format.int (msg * 3))
    Console.write ","
    s

'@
    RunPositive 'TB04_InfixTellOperatorNative' ($header + $handle + $entry + $twoMessages.Replace('SEND1','a <! 7').Replace('SEND2','a <! 14')) '21,42,'
    $handle = @'
let handle (s: int) (m1: int) =
    Console.write "first="
    Console.write (Format.int m1)
    let k = m1 * 10
    let m2 : int = Actor.receive ()
    Console.write ",combined="
    Console.write (Format.int (k + m2))
    s

'@
    RunPositive 'TB05_ParkedActorReceiveSuspendsAndResumesNative' ($header + $handle + $entry + $twoMessages.Replace('SEND1','Actor.tell a 3').Replace('SEND2','Actor.tell a 7')) 'first=3,combined=37'

    $server = @'
let server (s: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok (req + 5)
    s

'@
    $call = @'
let a : Result<int, RpcFault> = Actor.postAndReply srv m
                let b : Result<int, RpcFault> = Actor.postAndReplySupervised 50<ms> srv m
                ()
'@
    $file = Source 'TB06_dump' ($header + $server + $rpcMain.Replace('CALL', $call))
    $res = CheckJson $file
    $dump = (& $ClefExe compile $file --check-only --no-cache --dump-rpc-wait 2>&1) -join ' | '
    $rc = $LASTEXITCODE
    $neg = CheckJson (Source 'TB06_match' ($header + @'
let classify<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | WaitClass -> 1
    | _ -> 0
'@))
    $acyclic = $dump.Contains('RpcWait: AcyclicStatic')
    $supervised = $dump.Contains('RpcWait: Unresolved(RequestedSupervision)')
    $checked = $res.ok -and $res.rc -eq 0 -and !$res.errors.Count -and $rc -eq 0 -and (Rejected $neg '^CCS8503$')
    Record 'TB06_PhgRpcWaitClassAnnotation' ($checked -and $acyclic -and $supervised) "dump rc=$rc acyclic=$acyclic supervised=$supervised match=$($neg.detail)" ($checked -and !$acyclic -and !$supervised)

    RunPositive 'TB07_ActorSpawnBehaviorSignatureNative' ($header + $entry + @'
    Actor.runSystem 64 (fun () ->
        let beh : ActorBehavior<int> = fun (m: int) ->
            Console.write (Format.int (m + 100))
            Console.write ","
        match Actor.spawn beh with
        | Error _ -> 1
        | Ok a ->
            match Actor.spawnState (fun s m ->
                Console.write (Format.int (s + m))
                s + m) 10 with
            | Error _ -> 2
            | Ok b ->
                let _ = Actor.tell a 5
                let _ = Actor.tell b 2
                let _ = Actor.tell b 3
                0)
'@) '105,1215'

    $helper = @'
let needAtLeast15 (x: int) =
    require (x >= 15)
    x

'@
    $call = @'
let result : Result<int, RpcFault> = Actor.postAndReplyContract (fun r -> r >= 0) (fun r rep -> rep >= r + 5) srv 10
                match result with
                | Ok ans -> Console.write (Format.int (needAtLeast15 ans))
                | Error _ -> Console.write "unexpected"
'@
    $contract = $header + $helper + $server + $rpcMain.Replace('CALL', $call)
    RunPositive 'TB08_DependentReplyContractPositiveNative' $contract '15' -Analysis
    $name = 'TB09_Neg_CalleeViolatesReplyEnsure_CCS8483'
    $res = CheckJson (Source $name ($contract.Replace('tok (req + 5)', 'tok (req + 1)')))
    Record $name (Rejected $res '^CCS8483$') $res.detail (KnownCompileFailure $name $res)
    $name = 'TB10_Neg_CallerAssumesUnprovedReplyProperty_CCS8483'
    $res = CheckJson (Source $name ($contract.Replace('15','100')))
    Record $name (Rejected $res '^CCS8483$') $res.detail (KnownCompileFailure $name $res)

    RunPositive 'TB11_IncrementalCeApplicativeAndMonadicNative' ($header + $entry + @'
    let x = Incremental.var 10
    let y = Incremental.var 20
    let route = Incremental.var 0
    let left = Incremental.var 100
    let right = Incremental.var 200
    let sum = incremental {
        let! a = x
        let! b = y
        return a + b
    }
    let picked = incremental {
        let! r = route
        let! v = if r = 0 then left else right
        return v
    }
    Incremental.observe sum
    Incremental.observe picked
    Console.write "sum="
    Console.write (Format.int (Incremental.read sum))
    Incremental.set x 15
    Console.write ","
    Console.write (Format.int (Incremental.read sum))
    Console.write ";pick="
    Console.write (Format.int (Incremental.read picked))
    Incremental.set route 1
    Console.write ","
    Console.write (Format.int (Incremental.read picked))
    Incremental.set right 250
    Console.write ","
    Console.write (Format.int (Incremental.read picked))
    Incremental.set left 777
    if Incremental.read picked = 250 then 0 else 1
'@) 'sum=30,35;pick=100,200,250'

    RunPositive 'TB12_AutoStabilizeWithoutManualCallNative' ($header + $entry + @'
    let x = Incremental.var 2
    let y = Incremental.map1 (fun a b -> a = b) x (fun v -> v * 10)
    Incremental.observe y
    Console.write (Format.int (Incremental.read y))
    Incremental.set x 5
    Console.write ","
    Console.write (Format.int (Incremental.read y))
    0
'@) '20,50'

    RunPositive 'TB13_DemandGatingSkipsUndemandedNative' ($header + $entry + @'
    let x = Incremental.var 1
    let mutable runs = 0
    let y = Incremental.map1 (fun a b -> a = b) x (fun v ->
        runs <- runs + 1
        v * 2)
    Incremental.set x 2
    let _ = Incremental.stabilize ()
    Console.write "r0="
    Console.write (Format.int runs)
    Incremental.observe y
    let v1 = Incremental.read y
    Console.write ",r1="
    Console.write (Format.int runs)
    Console.write ",v1="
    Console.write (Format.int v1)
    Incremental.unobserve y
    Incremental.set x 3
    let _ = Incremental.stabilize ()
    Console.write ",r2="
    Console.write (Format.int runs)
    0
'@) 'r0=0,r1=1,v1=4,r2=1'

    $fn = CheckJson (Source 'TB14_function' ($header + 'let bad () = Incremental.var (fun (x: int) -> x + 1)'))
    $record = CheckJson (Source 'TB14_record' ($header + @'
type Opaque : struct, noEquality = { V: int }
let bad () = Incremental.var { V = 1 }
'@))
    Record 'TB14_Neg_IncrementalEqualityConstraint' ((Rejected $fn '^CCS0001$' 'equality') -and
        (Rejected $record '^CCS0001$' 'equality')) "function=$($fn.detail) record=$($record.detail)" ((Rejected $fn '^CCS0001$' 'unsupported payload type') -and $record.ok -and $record.rc -eq 0 -and !$record.errors.Count)

    RunPositive 'TB15_IncrementalSignalAndTensorPayloadNative' (@'
module M
open Clef.Core.Reactors
dimension Length
dimension Time
measure s : Time
measure m : Length
axis t : Time
axis Batch

'@ + $entry + @'
    let p : Signal<t, s, m> = Signal.of4 0.5<s> 1.0<m> 2.0<m> 3.0<m> 4.0<m>
    let q : Signal<t, s, m> = Signal.of4 0.5<s> 2.0<m> 4.0<m> 6.0<m> 8.0<m>
    let a : Tensor<float<1>, [Batch]> = Tensor.fill 2 3.0
    let b : Tensor<float<1>, [Batch]> = Tensor.fill 2 9.0
    let sigNode = Incremental.var p
    let tensorNode = Incremental.var a
    let sigElem = Incremental.map1 (fun u v -> u = v) sigNode (fun v -> Signal.get v 2)
    let tensorElem = Incremental.map1 (fun u v -> u = v) tensorNode (fun v -> Tensor.get1 v 1)
    Incremental.observe sigElem
    Incremental.observe tensorElem
    if Incremental.read sigElem = 3.0<m> && Incremental.read tensorElem = 3.0 then
        Incremental.set sigNode q
        Incremental.set tensorNode b
        if Incremental.read sigElem = 6.0<m> && Incremental.read tensorElem = 9.0 then
            Console.write "signal=6,tensor=9"
            0
        else 1
    else 2
'@) 'signal=6,tensor=9' -Mlir

    # incAlloc takes two dependency slots. A partial application currently fails on arity.
    $details = foreach ($call in 'DContRuntime.dcrtAlloc 1 1', 'ActorRuntime.rtBoot ()', 'IncrementalRuntime.incAlloc 0 0') {
        $tag = ($call -split ' ')[0]
        $res = CheckJson (Source "TB16_$tag" ($header + "let access () = $call"))
        @{ pass = (Rejected $res '^CCS\d+$' 'internal|inaccessible|not accessible|visibility|private'); admitted = $res.ok -and $res.rc -eq 0 -and !$res.errors.Count; detail = "$tag=$($res.detail)" }
    }
    Record 'TB16_Neg_InternalRuntimeModuleIsolation' (@($details | Where-Object { !$_.pass }).Count -eq 0) ($details.detail -join ' | ') (@($details | Where-Object { !$_.admitted }).Count -eq 0)

    RunPositive 'TB17_ArrayZeroCreateMultiFieldStructNative' ($header + @'
type Cell : struct = { A: int; B: int; C: int; D: int }

let verify (arr: Cell array) =
    let mutable ok = true
    for i = 0 to arr.Length - 1 do
        let c = arr.[i]
        if c.A <> 0 || c.B <> 0 || c.C <> 0 || c.D <> 0 then ok <- false
    arr.[0] <- { A = 11; B = 22; C = 33; D = 44 }
    let first = arr.[0]
    ok && first.A = 11 && first.B = 22 && first.C = 33 && first.D = 44 && arr.[1].A = 0

let dynamic (n: int) =
    let arr : Cell array = Array.zeroCreate n
    arr.Length = n && verify arr

'@ + $entry + @'
    let arr : Cell array = Array.zeroCreate 4
    let empty : Cell array = Array.zeroCreate 0
    let initial = arr.[0].A
    if arr.Length = 4 && verify arr && dynamic 16 then
        Console.write "ok="
        Console.write (Format.int initial)
        Console.write ","
        Console.write (Format.int arr.[0].A)
        Console.write ","
        Console.write (Format.int arr.[1].A)
        Console.write ","
        Console.write (Format.int empty.Length)
        0
    else 1
'@) 'ok=0,11,0,0' -Mlir

    $name = 'TB18_Neg_FirstClassCHandleEscape_CCS8371'
    $res = CheckJson (Source $name ($header + @'
type Wrap : struct = { H: CHandle<int> }
let escape (target: ActorRef<Wrap>) (h: CHandle<int>) =
    Actor.tell target { H = h }
'@))
    Record $name (Rejected $res '^CCS8371$') $res.detail

    $green = @($results.Values | Where-Object { $_ }).Count
    if ($results.Count -ne 18) { throw "Expected 18 cases, ran $($results.Count)" }
    Write-Host "Summary: $green/18 GREEN"
    if ($ExpectRed) {
        foreach ($key in $results.Keys) {
            if ($results[$key] -ne ($key -match '^TB1[78]_')) { exit 1 }
        }
        Write-Host 'RED baseline confirmed (TB01..TB16 RED, TB17..TB18 GREEN).'
        exit 0
    }
    if ($green -ne 18) { exit 1 }
    exit 0
} finally {
    $path = [IO.Path]::GetFullPath($work.FullName)
    if ([IO.Path]::GetDirectoryName($path) -eq $PSScriptRoot -and $work.Name -match '^clef_actor_tierB_[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}
