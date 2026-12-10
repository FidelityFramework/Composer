param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_clsp_e2e_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp -Force | Out-Null

$passed = 0
$failed = 0

function Assert-Check([string]$Name, [bool]$Cond, [string]$Detail) {
    if ($Cond) {
        Write-Host "[PASS] $Name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $Name :: $Detail"
        $script:failed++
    }
}

function Run-Proc([string]$Exe, [string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(30000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Test-ProofAccept([string]$Name, [string]$Code, [string]$ExpectedOut, [int]$MinDischargedObs = 0, [int]$MinProvedContracts = 1) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    Set-Content -Path $srcFile -NoNewline -Value $Code

    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-Check $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    $anText = $rAn.Stdout + "`n" + $rAn.Stderr
    if ($MinDischargedObs -gt 0) {
        if ($anText -match "obligations:\s*(\d+)/(\d+)\s*discharged") {
            $dis = [int]$Matches[1]
            if ($dis -lt $MinDischargedObs) {
                Assert-Check $Name $false "expected >= $MinDischargedObs discharged obligations, got $dis :: $anText"
                return
            }
        } else {
            Assert-Check $Name $false "missing obligations analysis summary :: $anText"
            return
        }
    }
    if ($MinProvedContracts -gt 0) {
        if ($anText -match "contracts:\s*(\d+)/(\d+)\s*proved") {
            $pr = [int]$Matches[1]
            $tot = [int]$Matches[2]
            if ($pr -lt $MinProvedContracts -or $pr -ne $tot) {
                Assert-Check $Name $false "expected >= $MinProvedContracts proved contracts (all proved), got $pr/$tot :: $anText"
                return
            }
        } else {
            Assert-Check $Name $false "missing contracts analysis summary :: $anText"
            return
        }
    }

    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) {
        Assert-Check $Name $false "native compile failed (rc=$($rBin.ExitCode)): $($rBin.Stderr)"
        return
    }
    $rRun = Run-Proc $exeFile @()
    $actual = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $actual -ne $ExpectedOut) {
        Assert-Check $Name $false "native run rc=$($rRun.ExitCode) expected='$ExpectedOut' got='$actual'"
        return
    }
    Assert-Check $Name $true ""
}

function Test-ProofReject([string]$Name, [string]$Code, [string]$ExpectedCode) {
    $srcFile = Join-Path $tmp "$Name.clef"
    Set-Content -Path $srcFile -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        Assert-Check $Name $false "expected rejection with $ExpectedCode, but compilation SUCCEEDED (BYPASS!)"
        return
    }
    if ($combined -notmatch [regex]::Escape($ExpectedCode)) {
        Assert-Check $Name $false "expected diagnostic $ExpectedCode, got rc=$($r.ExitCode) output: $combined"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # CLSP_01: Positive — Nested `let rec loop` with require/ensure/decreases using immutable capture `n` & discharging `arr.[i]` bounds!
    Test-ProofAccept "CLSP_01_nested_rec_contracts_and_bounds" @"
module Clsp01

let sumPrefix (arr: int array) (n: int) : int =
    require (n >= 0 && n <= arr.Length)
    let rec loop (acc: int) (i: int) : int =
        require (i >= 0 && i <= n && acc >= 0)
        decreases (n - i)
        ensure fun r -> r >= 0
        if i >= n then acc
        else
            let v = arr.[i]
            let nextAcc = if v >= 0 then acc + v else acc
            loop nextAcc (i + 1)
    loop 0 0

[<EntryPoint>]
let main (_: string array) : int =
    let xs = [| 1; 2; 3; 4 |]
    Console.writeln (Format.int (sumPrefix xs 4))
    0
"@ "10" 1 3

    # CLSP_02a: Positive — Stack closure passed to HOF discharges `OB_DIV_NONZERO` & `ensure` statically inside closure!
    Test-ProofAccept "CLSP_02a_closure_div_obligation_hof" @"
module Clsp02a

let applyPos (f: int -> int) (v: int) : int =
    f v

let run () : int =
    let k = 100
    let divK =
        fun (x: int) ->
            ensure fun r -> r >= 0
            if x > 0 then k / x else 0
    applyPos divK 4

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run ()))
    0
"@ "25" 1 2

    # CLSP_02b: Positive — Direct nested function with `require (x > 0)` discharges `k / x` (`OB_DIV_NONZERO`) & `ensure`!
    Test-ProofAccept "CLSP_02b_nested_fn_require_div" @"
module Clsp02b

let run () : int =
    let k = 100
    let divK (x: int) : int =
        require (x > 0)
        ensure fun r -> r >= 0
        k / x
    divK 4

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run ()))
    0
"@ "25" 1 3

    # CLSP_02c: Negative — Behavioral subtyping: closure carrying `require (x > 0)` MUST NOT escape into uncontracted HOF!
    Test-ProofReject "CLSP_02c_behavioral_subtyping_escape_reject" @"
module Clsp02c

let applyAny (f: int -> int) (v: int) : int = f v

let run () : int =
    let k = 100
    let divK =
        fun (x: int) ->
            require (x > 0)
            k / x
    applyAny divK 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run ()))
    0
"@ "CCS8483"

    # CLSP_08: Negative — Calling a nested fn that mutates outer `total` MUST havoc caller's stale `total = 0` fact!
    Test-ProofReject "CLSP_08_nested_mut_capture_caller_havoc" @"
module Clsp08

let run () : int =
    let mutable total = 0
    let addTen () : unit =
        total <- total + 10
    addTen ()
    prove (total = 0)
    total

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run ()))
    0
"@ "CCS8483"

    # CLSP_03a: Negative — `prove (1 = 2)` inside nested local function MUST be rejected with CCS8482!
    Test-ProofReject "CLSP_03a_nested_fn_refuted_prove" @"
module Clsp03a

let outer (x: int) : int =
    let helper (y: int) : int =
        prove (1 = 2)
        y + 1
    helper x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (outer 5))
    0
"@ "CCS8482"

    # CLSP_03b: Negative — `prove (1 = 2)` inside anonymous closure MUST be rejected with CCS8482!
    Test-ProofReject "CLSP_03b_anon_closure_refuted_prove" @"
module Clsp03b

let apply (f: int -> int) (x: int) : int = f x

let outer (x: int) : int =
    let f =
        fun (y: int) ->
            prove (1 = 2)
            y + 1
    apply f x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (outer 5))
    0
"@ "CCS8482"

    # CLSP_04: Negative — Calling nested local function violating its `require (y >= 0)` MUST be rejected with CCS8482!
    Test-ProofReject "CLSP_04_nested_fn_require_violation" @"
module Clsp04

let outer () : int =
    let helper (y: int) : int =
        require (y >= 0)
        y + 1
    helper (-1)

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (outer ()))
    0
"@ "CCS8482"

    # CLSP_05a: Negative — Nested local function violating its own `ensure fun r -> r >= 0` MUST be rejected with CCS8482!
    Test-ProofReject "CLSP_05a_nested_fn_ensure_violation" @"
module Clsp05a

let outer () : int =
    let helper (y: int) : int =
        ensure fun r -> r >= 0
        -1
    helper 5

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (outer ()))
    0
"@ "CCS8482"

    # CLSP_05b: Negative — Unsettled `prove (y > 10)` inside anonymous closure MUST be rejected with CCS8483!
    Test-ProofReject "CLSP_05b_closure_unsettled_prove" @"
module Clsp05b

let apply (f: int -> int) (x: int) : int = f x

let outer (x: int) : int =
    let f =
        fun (y: int) ->
            prove (y > 10)
            y
    apply f x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (outer 5))
    0
"@ "CCS8483"

    # CLSP_06: Negative — Mutable capture `m = 5` mutated after closure creation must NOT carry stale fact `m = 5` into closure!
    Test-ProofReject "CLSP_06_mut_capture_not_stale" @"
module Clsp06

let apply (f: int -> int) (x: int) : int = f x

let outer () : int =
    let mutable m = 5
    let f =
        fun (x: int) ->
            prove (m = 5)
            x + m
    m <- 9
    apply f 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (outer ()))
    0
"@ "CCS8483"

    # CLSP_07a: Negative — T4 `Trace.ensureSameBranches` MUST catch secret-dependent branch hidden inside a nested local function!
    Test-ProofReject "CLSP_07a_t4_nested_secret_branch_reject" @"
module Clsp07a

let leakyOuter (pub: int) (sec: int) : int =
    let step (v: int) : int =
        if v > 0 then pub + 1 else pub + 2
    step sec

prove leaky_ct (pub: int) (s1: int) (s2: int) =
    Trace.ensureSameBranches (Trace.of (leakyOuter pub s1), Trace.of (leakyOuter pub s2))

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (leakyOuter 10 1))
    0
"@ "CCS8482"

    # CLSP_07b: Positive — T4 `Trace.ensureSameBranches` accepts a branchless nested local function!
    Test-ProofAccept "CLSP_07b_t4_nested_branchless_accept" @"
module Clsp07b

let ctOuter (pub: int) (sec: int) : int =
    let step (v: int) : int =
        (v ^^^ pub) + 3
    step sec

prove ct_ok (pub: int) (s1: int) (s2: int) =
    Trace.ensureSameBranches (Trace.of (ctOuter pub s1), Trace.of (ctOuter pub s2))

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (ctOuter 10 7))
    0
"@ "16" 0 1

    Write-Host "========================================"
    Write-Host "Phase 0 Closure Proofs E2E: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
