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
    $warnings = @($j.diagnostics | Where-Object severity -eq warning)
    $detail = ($errors | ForEach-Object { "$($_.code) $($_.message)" } | Select-Object -Unique) -join ' | '
    if (!$detail) { $detail = "rc=$rc, errors=0" }
    return @{ ok = $j.ok; rc = $rc; errors = $errors; warnings = $warnings; sat = $j.summary.proofTables.satCount; detail = $detail }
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

    # Helper for Wave 7 regression pins (TB19..TB29): compiles & runs a native binary without calling Record.
    function CompileAndRun([string]$tag, [string]$src, [switch]$Mlir, [switch]$Analysis) {
        $f = Source $tag $src
        $sat = 0
        if ($Analysis) {
            $chk = CheckJson $f
            if (!$chk.ok -or $chk.rc -ne 0 -or $chk.errors.Count) {
                return @{ pass = $false; detail = "analysis: $($chk.detail)" }
            }
            $sat = $chk.sat
            if ($sat -ne 0) { return @{ pass = $false; detail = "analysis satCount=$sat" } }
        }
        $casts = 0
        if ($Mlir) {
            $irF = Join-Path $work "$tag.mlir"
            $out = & $ClefExe compile $f --no-cache --emit-mlir --diag-format json -o $irF 2>&1
            if ($LASTEXITCODE -ne 0) { return @{ pass = $false; detail = "mlir: $((ReadDiagnostics $out $LASTEXITCODE $f).detail)" } }
            $ir = [IO.File]::ReadAllText($irF)
            if ($ir -notmatch '\bfunc\.func\b') { return @{ pass = $false; detail = 'mlir produced no functions' } }
            $casts = [regex]::Matches($ir, 'unrealized_conversion_cast').Count
            if ($casts -ne 0) { return @{ pass = $false; detail = "casts=$casts" } }
        }
        $exe = Join-Path $work "$tag.exe"
        $out = & $ClefExe compile $f --no-cache --diag-format json -o $exe 2>&1
        if ($LASTEXITCODE -ne 0) { return @{ pass = $false; detail = "compile: $((ReadDiagnostics $out $LASTEXITCODE $f).detail)" } }
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $run = NativeOutput $exe
        $sw.Stop()
        return @{ pass = ($run.rc -eq 0); rc = $run.rc; stdout = $run.stdout; stderr = $run.stderr; ms = $sw.ElapsedMilliseconds; casts = $casts; sat = $sat; detail = "rc=$($run.rc) stdout='$($run.stdout)' stderr='$($run.stderr)' ms=$($sw.ElapsedMilliseconds)" }
    }

    # TB19 (T1-01, T1-12): Parenthesized runtime module bypasses blocked with CCS0039; local value shadow allowed.
    $tb19Negs = foreach ($expr in '(ActorRuntime).rtFuel.[0] <- 0', '(DContRuntime).dcrtAlloc 1 1', '(IncrementalRuntime).incBegin ()') {
        $tag = ($expr -replace '[^A-Za-z0-9]+', '_').Trim('_')
        $r = CheckJson (Source "TB19_$tag" ($header + "let f () = $expr"))
        @{ pass = (Rejected $r '^CCS0039$' 'internal|inaccessible|not accessible|visibility|private'); detail = "$tag=$($r.detail)" }
    }
    $tb19Pos = CompileAndRun 'TB19_shadow' ($header + @'
type Box : struct = { X: int }
'@ + $entry + @'
    let ActorRuntime : Box = { X = 42 }
    Console.write (Format.int ActorRuntime.X)
    0
'@)
    $tb19Ok = (@($tb19Negs | Where-Object { !$_.pass }).Count -eq 0) -and $tb19Pos.pass -and ($tb19Pos.stdout -ceq '42')
    Record 'TB19_FencingParenBypassBlockedAndLocalShadowAllowed' $tb19Ok ((($tb19Negs.detail -join ' | ') + " | shadow=$($tb19Pos.detail)"))

    # TB20 (T1-02): 1-arg Actor.spawn of local function capturing outer struct & scalar survives stack clobbering.
    RunPositive 'TB20_OneArgSpawnLocalClosureEscapeNative' ($header + @'
type Cfg : struct = { Mul: int; Add: int }
let clobber (n: int) : int =
    let a = n + 1
    let b = a * 2
    let c = b + 3
    let d = c * 4
    let e = d + 5
    a + b + c + d + e

let spawnHelper (log: int array) : Result<ActorRef<int>, RpcFault> =
    let cfg : Cfg = { Mul = 3; Add = 2 }
    let baseVal = 4
    let locBeh (m: int) =
        log.[0] <- m + baseVal + cfg.Mul + cfg.Add
    Actor.spawn locBeh

'@ + $entry + @'
    let log : int array = Array.zeroCreate 4
    let rc = Actor.runSystem 64 (fun () ->
        match spawnHelper log with
        | Error _ -> 1
        | Ok a ->
            let _ = clobber 999
            let _ = Actor.tell a 7
            let _ = clobber 12345
            0)
    Console.write (Format.int log.[0])
    rc
'@) '16'

    # TB21 (T1-03). Nonnegative counts are a proof obligation even across calls.
    # @spec-test: rule.arena.alloc-capacity-required@0223
    $arenaFixture = $header + @'
type Cell : struct = { A: int; B: int; C: int; D: int }
let makeView (n: int) : int =
    let ar = Arena.create 4096
    let v : View<Cell> = Arena.alloc ar n
    v.Length

'@ + $entry + @'
    let ar = Arena.create 4096
    let v : View<Cell> = Arena.alloc ar 4
    let initA = v.[0].A
    v.[0] <- { A = 11; B = 22; C = 33; D = 44 }
    let vt : View<int * int> = Arena.alloc ar 4
    let (t0a, t0b) = vt.[0]
    vt.[0] <- (77, 88)
    let (t1a, t1b) = vt.[1]
    let emptyLen = makeView 0
    if v.[0].B = 22 && v.[0].C = 33 && v.[0].D = 44 && t0a = 0 && t0b = 0 && t1a = 0 && t1b = 0 then
        Console.write (Format.int initA)
        Console.write ","
        Console.write (Format.int v.[0].A)
        Console.write ","
        Console.write (Format.int v.[1].A)
        Console.write ";"
        Console.write (Format.int t1a)
        Console.write ","
        Console.write (Format.int t1b)
        Console.write ";"
        Console.write (Format.int emptyLen)
        0
    else 1
'@
    RunPositive 'TB21_ArenaAllocBoxedStructAndTupleNative' $arenaFixture '0,11,0;0,0;0' -Mlir
    $badArena = Source 'TB21_NegativeCount' ($arenaFixture.Replace('makeView 0', 'makeView (-3)'))
    $badIr = Join-Path $work 'TB21_NegativeCount.mlir'
    $badOutput = & $ClefExe compile $badArena --no-cache --emit-mlir --diag-format json -o $badIr 2>&1
    $negative = ReadDiagnostics $badOutput $LASTEXITCODE $badArena
    Record 'TB21_NegativeCount' ((Rejected $negative '^CCS8483$' 'length') -and !(Test-Path -LiteralPath $badIr)) $negative.detail

    # TB22 (T1-04, T1-05): BudgetFault supervision restart resets state, and nested inner turnStrictFuel leaves actor alive.
    $tb22a = CompileAndRun 'TB22_sup' ($header + @'
let worker (s: int) (msg: int * ReplyToken<int>) =
    let (n, tok) = msg
    if n < 0 then
        ReplyToken.reply tok s
        s + 1
    else
        match Actor.turnStrictFuel 5 (fun () ->
            let mutable acc = 0
            let mutable i = 0
            while i < n do
                acc <- acc + i
                i <- i + 1
            acc) with
        | Ok v ->
            ReplyToken.reply tok (s + v)
            s + 1
        | Error _ ->
            ReplyToken.reply tok (-99)
            s + 1

'@ + $entry + @'
    Actor.runSystem 64 (fun () ->
        match Actor.spawn worker 100 with
        | Error _ -> 1
        | Ok w ->
            let sup (st: int) (m: int) =
                match Actor.postAndReply w (-1) with
                | Ok v0 ->
                    match Actor.postAndReply w 500 with
                    | Error RpcBudgetFault ->
                        match Prospero.superviseFault w OneForOne 3 1000<ms> with
                        | DirRestart ->
                            match Actor.postAndReply w (-1) with
                            | Ok v1 ->
                                Console.write (Format.int v0)
                                Console.write ",DirRestart,"
                                Console.write (Format.int v1)
                            | Error _ -> Console.write "err2"
                        | _ -> Console.write "badDir"
                    | _ -> Console.write "expectedFault"
                | Error _ -> Console.write "err0"
                st
            match Actor.spawn sup 0 with
            | Error _ -> 2
            | Ok s ->
                let _ = Actor.tell s 1
                0)
'@)
    $tb22b = CompileAndRun 'TB22_nested' ($header + @'
let spin (n: int) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < n do
        acc <- acc + i
        i <- i + 1
    acc

let worker (s: int) (msg: int * ReplyToken<int>) =
    let (n, tok) = msg
    let r =
        if n = 1 then
            match Actor.turnStrictFuel 20 (fun () ->
                match Actor.turnStrictFuel 3 (fun () -> spin 10) with
                | Error RpcBudgetFault -> 42
                | _ -> 0) with
            | Ok v -> v
            | Error _ -> -1
        else
            s + n
    ReplyToken.reply tok r
    s + 1

'@ + $entry + @'
    Actor.runSystem 64 (fun () ->
        match Actor.spawn worker 10 with
        | Error _ -> 1
        | Ok w ->
            let caller (st: int) (m: int) =
                match Actor.postAndReply w 1 with
                | Ok v1 ->
                    match Actor.postAndReply w 5 with
                    | Ok v2 ->
                        Console.write (Format.int v1)
                        Console.write ","
                        Console.write (Format.int v2)
                    | Error _ -> Console.write "dead2"
                | Error _ -> Console.write "dead1"
                st
            match Actor.spawn caller 0 with
            | Error _ -> 2
            | Ok c ->
                let _ = Actor.tell c 1
                0)
'@)
    Record 'TB22_BudgetFaultSupervisionAndNestedInnerTurnNative' ($tb22a.pass -and $tb22a.stdout -ceq '100,DirRestart,100' -and $tb22b.pass -and $tb22b.stdout -ceq '42,16') "sup=$($tb22a.detail) | nested=$($tb22b.detail)"

    # TB23 (T1-06, T1-07, T1-08, T1-10): Huge for bounds, bulk Array.zeroCreate, huge for-in (<100ms), and named fn ref.
    $tb23 = CompileAndRun 'TB23_fuel' ($header + @'
let work () : int =
    let mutable acc = 0
    let mutable i = 0
    while i < 10 do
        acc <- acc + i
        i <- i + 1
    acc

let runUp (lo: int) : Result<int, RpcFault> =
    Actor.turnStrictFuel 5 (fun () ->
        let mutable acc = 0
        for i = lo to 0 do
            acc <- acc + 1
        acc)

let runDown (hi: int) : Result<int, RpcFault> =
    Actor.turnStrictFuel 5 (fun () ->
        let mutable acc = 0
        for i = hi downto 0 do
            acc <- acc + 1
        acc)

let runBulk () : Result<int, RpcFault> =
    Actor.turnStrictFuel 2 (fun () ->
        let a : int array = Array.zeroCreate 1000000
        a.Length)

let runForIn (arr: int array) : Result<int, RpcFault> =
    Actor.turnStrictFuel 3 (fun () ->
        let mutable acc = 0
        for x in arr do
            acc <- acc + x
        acc)

'@ + $entry + @'
    let r1 = match runUp (-2000000000000000000) with | Error RpcBudgetFault -> 1 | _ -> 0
    let r2 = match runDown 2000000000000000000 with | Error RpcBudgetFault -> 1 | _ -> 0
    let r3 = match runBulk () with | Error RpcBudgetFault -> 1 | _ -> 0
    let big : int array = Array.zeroCreate 2000000
    let r4 = match runForIn big with | Error RpcBudgetFault -> 1 | _ -> 0
    let r5 = match Actor.turnStrictFuel 20 work with | Ok v -> v | Error _ -> -1
    let r6 = match Actor.turnStrictFuel 5 work with | Error RpcBudgetFault -> 1 | _ -> 0
    Console.write (Format.int r1)
    Console.write ","
    Console.write (Format.int r2)
    Console.write ","
    Console.write (Format.int r3)
    Console.write ","
    Console.write (Format.int r4)
    Console.write ","
    Console.write (Format.int r5)
    Console.write ","
    Console.write (Format.int r6)
    0
'@)
    Record 'TB23_DynamicFuelHugeForBoundsBulkForInAndNamedFnNative' ($tb23.pass -and $tb23.stdout -ceq '1,1,1,1,45,1' -and $tb23.ms -lt 2000) $tb23.detail

    # TB24 (T1-09, T1-11, T1-12): Top-level val ActorBehavior with receive, unannotated struct receive, and outside-actor diag.
    $tb24Pos = CompileAndRun 'TB24_pos' ($header + @'
type Pair : struct = { X: int; Y: int }

let topValBeh : ActorBehavior<int> =
    fun (m1: int) ->
        let m2 : int = Actor.receive ()
        Console.write (Format.int (m1 * 10 + m2))
        Console.write ";"

let structBeh (s: int) (p1: Pair) =
    let p2 = Actor.receive ()
    Console.write (Format.int (p1.X + p2.X))
    Console.write ","
    Console.write (Format.int (p1.Y + p2.Y))
    s

'@ + $entry + @'
    Actor.runSystem 64 (fun () ->
        match Actor.spawn topValBeh with
        | Error _ -> 1
        | Ok a ->
            match Actor.spawn structBeh 0 with
            | Error _ -> 2
            | Ok b ->
                let _ = Actor.tell a 3
                let _ = Actor.tell a 7
                let _ = Actor.tell b { X = 10; Y = 20 }
                let _ = Actor.tell b { X = 5; Y = 6 }
                0)
'@)
    $tb24Neg = CheckJson (Source 'TB24_neg' ($header + $entry + @'
    let x : int = Actor.receive ()
    x
'@))
    Record 'TB24_TopValBehaviorReceiveUnannotatedStructAndOutsideDiag' ($tb24Pos.pass -and $tb24Pos.stdout -ceq '37;15,26' -and (Rejected $tb24Neg '^CCS0001$' 'Actor\.receive')) "pos=$($tb24Pos.detail) | neg=$($tb24Neg.detail)"

    # TB25 (T2-01): Non-live 2-arg and 1-arg inline spawn violating postAndReplyContract both fail with CCS8483.
    $tb25Two = CheckJson (Source 'TB25_2arg' ($header + @'
let test () =
    match Actor.spawn (fun (s: int) (msg: int * ReplyToken<int>) ->
        let (req, tok) = msg
        ReplyToken.reply tok (req - 1)
        s) 0 with
    | Ok srv ->
        let _ : Result<int, RpcFault> = Actor.postAndReplyContract (fun r -> r >= 0) (fun r rep -> rep >= r + 5) srv 10
        0
    | Error _ -> 1
'@))
    $tb25One = CheckJson (Source 'TB25_1arg' ($header + @'
let test () =
    match Actor.spawn (fun (msg: int * ReplyToken<int>) ->
        let (req, tok) = msg
        ReplyToken.reply tok (req - 1)) with
    | Ok srv ->
        let _ : Result<int, RpcFault> = Actor.postAndReplyContract (fun r -> r >= 0) (fun r rep -> rep >= r + 5) srv 10
        0
    | Error _ -> 1
'@))
    Record 'TB25_Neg_NonLiveInlineSpawnReplyContract_CCS8483' ((Rejected $tb25Two '^CCS8483$') -and (Rejected $tb25One '^CCS8483$')) "2arg=$($tb25Two.detail) | 1arg=$($tb25One.detail)"

    # TB26 (T2-05, T2-06): Live inline-lambda & suspending top-level reply contract positive (sat=0, 15,15) + pred type mismatch CCS0001.
    $tb26Pos = CompileAndRun 'TB26_pos' ($header + @'
let needAtLeast15 (x: int) =
    require (x >= 15)
    x

let suspServer (s: int) (msg: int * ReplyToken<int>) =
    let (req1, tok1) = msg
    ReplyToken.reply tok1 (req1 + 5)
    let (req2, tok2) = Actor.receive ()
    ReplyToken.reply tok2 (req2 + 5)
    s

'@ + $entry + @'
    Actor.runSystem 64 (fun () ->
        match Actor.spawn (fun (s: int) (msg: int * ReplyToken<int>) ->
            let (req, tok) = msg
            ReplyToken.reply tok (req + 5)
            s) 0 with
        | Error _ -> 1
        | Ok srv1 ->
            match Actor.spawn suspServer 0 with
            | Error _ -> 2
            | Ok srv2 ->
                let caller (s: int) (m: int) =
                    let r1 : Result<int, RpcFault> = Actor.postAndReplyContract (fun r -> r >= 0) (fun r rep -> rep >= r + 5) srv1 10
                    match r1 with
                    | Ok a1 ->
                        let r2 : Result<int, RpcFault> = Actor.postAndReplyContract (fun r -> r >= 0) (fun r rep -> rep >= r + 5) srv2 10
                        match r2 with
                        | Ok a2 ->
                            Console.write (Format.int (needAtLeast15 a1))
                            Console.write ","
                            Console.write (Format.int (needAtLeast15 a2))
                        | Error _ -> Console.write "err2"
                    | Error _ -> Console.write "err1"
                    s
                match Actor.spawn caller 0 with
                | Error _ -> 3
                | Ok c ->
                    let _ = Actor.tell c 1
                    0)
'@) -Analysis
    $tb26Neg = CheckJson (Source 'TB26_neg' ($header + @'
let server (s: int) (msg: int * ReplyToken<int>) =
    let (req, tok) = msg
    ReplyToken.reply tok (req + 5)
    s

let test () =
    match Actor.spawn server 0 with
    | Ok srv ->
        let _ : Result<int, RpcFault> = Actor.postAndReplyContract (fun (r: string) -> true) (fun (r: int) (a: int) -> a >= r + 5) srv 10
        0
    | Error _ -> 1
'@))
    Record 'TB26_LiveInlineAndSuspendingReplyContractAndPredTypeCheck' ($tb26Pos.pass -and $tb26Pos.stdout -ceq '15,15' -and $tb26Pos.sat -eq 0 -and (Rejected $tb26Neg '^CCS0001$')) "pos=$($tb26Pos.detail) sat=$($tb26Pos.sat) | neg=$($tb26Neg.detail)"

    # TB27 (T2-07, T3-01, T3-02, T2-11): --dump-rpc-wait 1-based line:col matches CLEF7010, parked receive dumped, OrderedCyclic(3).
    $tb27File = Source 'TB27_rpcwait' ($header + @'
let parked (s: int) (m1: int) =
    let m2 : int = Actor.receive ()
    s + m1 + m2

let dynCall (target: ActorRef<int * ReplyToken<int>>) (x: int) =
    let _ : Result<int, RpcFault> = Actor.postAndReply target x
    let _ : Result<int, RpcFault> = Actor.postAndReplyWithPriority 3 target x
    0
'@)
    $tb27Res = CheckJson $tb27File
    $tb27Dump = (& $ClefExe compile $tb27File --check-only --no-cache --dump-rpc-wait 2>&1) -join "`n"
    $tb27Rc = $LASTEXITCODE
    $tb27Warns = @($tb27Res.warnings | Where-Object code -eq 'CLEF7010')
    $tb27RecvWarn = @($tb27Warns | Where-Object { $_.snippet -match 'Actor\.receive' })
    $tb27DynWarn = @($tb27Warns | Where-Object { $_.snippet -match 'Actor\.postAndReply\b' })
    $tb27LocMatch = $tb27RecvWarn.Count -gt 0 -and $tb27DynWarn.Count -gt 0 -and
        $tb27Dump.Contains("TB27_rpcwait.clef:$($tb27RecvWarn[0].line):$($tb27RecvWarn[0].col)") -and
        $tb27Dump.Contains("TB27_rpcwait.clef:$($tb27DynWarn[0].line):$($tb27DynWarn[0].col)")
    $tb27Ordered = $tb27Dump.Contains('RpcWait: OrderedCyclic(3)')
    Record 'TB27_RpcWaitOneBasedLineColReceiveWarnAndOrderedCyclic' ($tb27Res.ok -and $tb27Res.rc -eq 0 -and $tb27Rc -eq 0 -and $tb27LocMatch -and $tb27Ordered) "rc=$tb27Rc warns=$($tb27Warns.Count) locMatch=$tb27LocMatch ordered=$tb27Ordered"

    # TB28. Real division by zero has no value (0047, 0107). Keep that
    # case in the checker and exercise both finite transitions natively.
    $incrementalFixture = $header + @'
axis Batch
'@ + $entry + @'
    let intermediate = -2.5
    let fVar = Incremental.var 1.0
    let fOut = Incremental.map1 (fun a b -> a = b) fVar (fun v -> v)
    let tVar = Incremental.var (Tensor.fill 2 1.0 : Tensor<float<1>, [Batch]>)
    let tOut = Incremental.map1 (fun a b -> a = b) tVar (fun v -> Tensor.get1 v 0)
    Incremental.observe fOut
    Incremental.observe tOut
    let _ = Incremental.read fOut
    let _ = Incremental.read tOut
    Incremental.set fVar intermediate
    let fm = Incremental.read fOut
    Incremental.set fVar 42.0
    let fv = Incremental.read fOut
    Incremental.set tVar (Tensor.fill 2 intermediate : Tensor<float<1>, [Batch]>)
    let tm = Incremental.read tOut
    Incremental.set tVar (Tensor.fill 2 42.0 : Tensor<float<1>, [Batch]>)
    let tv = Incremental.read tOut

    let sel = Incremental.var 0
    let tupVar = Incremental.var (10, 999)
    let b1 = Incremental.bind sel (fun k ->
        if k = 0 then
            incremental {
                let! p = tupVar
                return p
            }
        else
            Incremental.var (1, 2))
    Incremental.observe b1
    let _ = Incremental.read b1
    Incremental.set sel 1
    let _ = Incremental.read b1
    let x = Incremental.var 10
    let mid = Incremental.map1 (fun a b -> a = b) x (fun v -> if v > 0 then 10 else 10)
    let mutable downRuns = 0
    let down = Incremental.map1 (fun a b -> a = b) mid (fun v ->
        downRuns <- downRuns + 1
        v * 2)
    Incremental.observe down
    let v1 = Incremental.read down
    Incremental.set x 20
    let v2 = Incremental.read down
    if fm = -2.5 && tm = -2.5 && fv = 42.0 && tv = 42.0 && v1 = 20 && v2 = 20 then
        Console.write "42,42;runs="
        Console.write (Format.int downRuns)
        0
    else 1
'@
    $zeroDiv = Source 'TB28_UndefinedReal' ($incrementalFixture.Replace('let intermediate = -2.5', 'let intermediate = 0.0 / 0.0'))
    $undefined = CheckJson $zeroDiv
    Record 'TB28_UndefinedReal' (Rejected $undefined '^CLEF4036$' 'division by zero') $undefined.detail
    RunPositive 'TB28_IncrementalRecoveryAndRecycledTailCutoffNative' $incrementalFixture '42,42;runs=1'

    # TB29 (T2-08, T2-09, T2-10): Dead observe helper keeps static demand, : equality anchors to user file, 4-input applicative CE + .a cutoff.
    $tb29Dead = CompileAndRun 'TB29_deadobs' ($header + @'
let deadHelper (n: Incremental<int>) =
    Incremental.observe n

'@ + $entry + @'
    let x = Incremental.var 2
    let mutable runs = 0
    let y = Incremental.map1 (fun a b -> a = b) x (fun v ->
        runs <- runs + 1
        v * 10)
    let _ = Incremental.stabilize ()
    let r0 = runs
    let v1 = Incremental.read y
    Incremental.set x 5
    let v2 = Incremental.read y
    Console.write (Format.int r0)
    Console.write ","
    Console.write (Format.int v1)
    Console.write ","
    Console.write (Format.int v2)
    0
'@)
    $tb29EqFile = Source 'TB29_eq' ($header + @'
let bad () =
    incremental {
        return (fun (x: int) -> x + 1)
    }
'@)
    $tb29Eq = CheckJson $tb29EqFile
    $tb29EqOk = (Rejected $tb29Eq '^CCS0001$' 'equality') -and
        (@($tb29Eq.errors | Where-Object { $_.file -match 'TB29_eq\.clef$' -and $_.file -notmatch 'Reactors\.clef' }).Count -gt 0)
    $tb29App = CompileAndRun 'TB29_app4' ($header + @'
type Rec : struct = { a: Incremental<int>; k: int }
'@ + $entry + @'
    let x = Incremental.var 1
    let y = Incremental.var 2
    let z = Incremental.var 3
    let w = Incremental.var 4
    let r : Rec = { a = y; k = 100 }
    let mutable runs = 0
    let sum = incremental {
        let! a = x
        let! b = r.a
        let! c = z
        let! d = w
        runs <- runs + 1
        return a + b + c + d + r.k
    }
    let mutable downRuns = 0
    let down = Incremental.map1 (fun u v -> u = v) sum (fun v ->
        downRuns <- downRuns + 1
        v * 2)
    Incremental.observe down
    let v1 = Incremental.read down
    Incremental.set x 2
    Incremental.set y 1
    let v2 = Incremental.read down
    Incremental.set w 10
    let v3 = Incremental.read down
    Console.write (Format.int v1)
    Console.write ","
    Console.write (Format.int v2)
    Console.write ","
    Console.write (Format.int v3)
    Console.write ";runs="
    Console.write (Format.int runs)
    Console.write ",down="
    Console.write (Format.int downRuns)
    0
'@)
    Record 'TB29_IncrementalDeadObserveStaticRootDiagLocAnd4LetBang' ($tb29Dead.pass -and $tb29Dead.stdout -ceq '1,20,50' -and $tb29EqOk -and $tb29App.pass -and $tb29App.stdout -ceq '220,220,232;runs=3,down=2') "dead=$($tb29Dead.detail) | eq=$($tb29Eq.detail) | app4=$($tb29App.detail)"

    $expectedCases = 31
    $green = @($results.Values | Where-Object { $_ }).Count
    if ($results.Count -ne $expectedCases) { throw "Expected $expectedCases cases, ran $($results.Count)" }
    Write-Host "Summary: $green/$expectedCases GREEN"
    if ($ExpectRed) {
        foreach ($key in $results.Keys) {
            if ($key -match '^TB(0[1-9]|1[0-8])_' -and $results[$key] -ne ($key -match '^TB1[78]_')) { exit 1 }
        }
        Write-Host 'RED baseline confirmed (TB01..TB16 RED, TB17..TB18 GREEN).'
        exit 0
    }
    if ($green -ne $expectedCases) { exit 1 }
    exit 0
} finally {
    $path = [IO.Path]::GetFullPath($work.FullName)
    if ([IO.Path]::GetDirectoryName($path) -eq $PSScriptRoot -and $work.Name -match '^clef_actor_tierB_[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}
