param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_pk1_rt_" + [guid]::NewGuid().ToString("N"))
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

function Test-Accept([string]$Name, [string]$Code, [string]$ExpectedOut) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $irFile  = Join-Path $tmp "$Name.mlir"
    Set-Content -Path $srcFile -NoNewline -Value $Code

    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-Check $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    $rIr = Run-Proc $ClefExe @("compile", $srcFile, "--emit-ir", "-o", $irFile)
    if ($rIr.ExitCode -ne 0) {
        Assert-Check $Name $false "emit-ir failed (rc=$($rIr.ExitCode)): $($rIr.Stderr)"
        return
    }
    $irText = Get-Content -Path $irFile -Raw
    if ($irText -match "unrealized_conversion_cast") {
        Assert-Check $Name $false "forbidden unrealized_conversion_cast found in MLIR"
        return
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

function Test-Reject([string]$Name, [string]$Code, [string]$ExpectedRegex) {
    $srcFile = Join-Path $tmp "$Name.clef"
    Set-Content -Path $srcFile -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        Assert-Check $Name $false "expected rejection ($ExpectedRegex), but compilation SUCCEEDED (SOUNDNESS BYPASS!)"
        return
    }
    if ($combined -notmatch $ExpectedRegex) {
        Assert-Check $Name $false "expected '$ExpectedRegex', got rc=$($r.ExitCode) output: $combined"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # =========================================================================
    # Workstream 1A: Sound Loop & Interprocedural Havoc Attacks
    # =========================================================================

    # PK1_RT_01: Nested while inside for calling 2-level nested closure mutating outer mutable + array
    Test-Reject "PK1_RT_01_nested_while_in_for_2level_closure_mut" @"
module Pk1Rt01

let bad () : int =
    let mutable m = 10
    let arr = [| 5; 6 |]
    let outer () : unit =
        let inner () : unit =
            m <- 99
            arr.[0] <- 77
        inner ()
    for i = 0 to 1 do
        let mutable k = 0
        while k < 1 do
            outer ()
            k <- k + 1
    prove (m = 10)
    m + arr.[0]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad ()))
    0
"@ "CCS848[23]"

    # PK1_RT_02: Indirect closure stored in record field called inside while loop
    Test-Reject "PK1_RT_02_indirect_closure_in_record_field_inside_while" @"
module Pk1Rt02

type Holder = { Fn: int -> int }

let bad () : int =
    let mutable m = 1
    let bump (d: int) : int =
        m <- m + d
        m
    let h : Holder = { Fn = bump }
    let mutable i = 0
    while i < 2 do
        let _ = h.Fn 1
        i <- i + 1
    prove (m = 1)
    m

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad ()))
    0
"@ "CCS848[23]"

    # PK1_RT_03: Heap alias field mutation (b2 = b; b2.n <- 99 invalidates b.n)
    Test-Reject "PK1_RT_03_heap_alias_field_mutation_forward" @"
module Pk1Rt03

type Box = { mutable n: int }

let bad (b: Box) : int =
    require (b.n = 1)
    let b2 = b
    b2.n <- 99
    prove (b.n = 1)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 1 }
    Console.writeln (Format.int (bad b))
    0
"@ "CCS848[23]"

    # PK1_RT_04: Heap alias field mutation reverse direction (b2 = b; b.n <- 99 invalidates b2.n)
    Test-Reject "PK1_RT_04_heap_alias_field_mutation_reverse" @"
module Pk1Rt04

type Box = { mutable n: int }

let bad (b: Box) : int =
    let b2 = b
    require (b2.n = 1)
    b.n <- 99
    prove (b2.n = 1)
    b2.n

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 1 }
    Console.writeln (Format.int (bad b))
    0
"@ "CCS848[23]"

    # PK1_RT_05: Transitive 3-hop callee record field mutation (f -> g -> h mutates b.n)
    Test-Reject "PK1_RT_05_transitive_3hop_callee_record_mutation" @"
module Pk1Rt05

type Box = { mutable n: int; mutable tag: int }

let h (b: Box) : unit =
    b.n <- 77

let g (b: Box) : unit =
    h b

let f (b: Box) : unit =
    g b

let bad () : int =
    let b : Box = { n = 1; tag = 42 }
    f b
    prove (b.n = 1)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad ()))
    0
"@ "CCS848[23]"

    # PK1_RT_06: Disjoint field b.tag preserved across transitive callee mutating ONLY b.n!
    Test-Accept "PK1_RT_06_disjoint_field_preserved_across_callee" @"
module Pk1Rt06

type Box = { mutable n: int; mutable tag: int }

let h (b: Box) : unit =
    b.n <- 77

let f (b: Box) : unit =
    h b

let good () : int =
    let b : Box = { n = 1; tag = 42 }
    f b
    prove (b.tag = 42)
    b.tag

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (good ()))
    0
"@ "42"

    # =========================================================================
    # Workstream 1B: Total decreases & Loop Invariant Attacks
    # =========================================================================

    # PK1_RT_07: while decreases stagnant (i never advances) MUST reject CCS8487
    Test-Reject "PK1_RT_07_while_decreases_stagnant_reject" @"
module Pk1Rt07

let bad (n: int) : int =
    require (n >= 0 && n <= 100)
    let mutable i = 0
    while i < n do
        invariant (i >= 0 && i <= n)
        decreases (n - i)
        i <- i
    i

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 5))
    0
"@ "CCS8487"

    # PK1_RT_08: while decreases negative on entry MUST reject CCS8487
    Test-Reject "PK1_RT_08_while_decreases_negative_on_entry_reject" @"
module Pk1Rt08

let bad (n: int) : int =
    require (n >= 0 && n <= 10)
    let mutable i = 0
    while i < n do
        invariant (i >= 0 && i <= n)
        decreases (i - 100)
        i <- i + 1
    i

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 5))
    0
"@ "CCS8487"

    # PK1_RT_09: for loop invariant false inductive step MUST reject CCS8482/CCS8483
    Test-Reject "PK1_RT_09_for_invariant_false_inductive_step_reject" @"
module Pk1Rt09

let bad (n: int) : int =
    require (n >= 1 && n <= 10)
    let mutable acc = 0
    for i = 0 to n - 1 do
        invariant (acc = 0)
        acc <- acc + 1
    acc

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 3))
    0
"@ "CCS848[23]"

    # PK1_RT_10: Top-level runtime let rec with non-decreasing measure MUST reject CCS8487
    Test-Reject "PK1_RT_10_runtime_let_rec_nondecreasing_reject" @"
module Pk1Rt10

let rec bad (n: int) : int =
    require (n >= 0)
    decreases n
    if n <= 0 then 0
    else bad n

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 0))
    0
"@ "CCS8487"

    # PK1_RT_11: Sound verified while loop with invariant + decreases + overflow-safe ensure
    Test-Accept "PK1_RT_11_while_invariant_plus_decreases_full_accept" @"
module Pk1Rt11

let countUp (n: int) : int =
    require (n >= 0 && n <= 1000)
    ensure fun r -> r >= 0 && r <= n
    let mutable i = 0
    let mutable acc = 0
    while i < n do
        invariant (i >= 0 && i <= n && acc >= 0 && acc <= i)
        decreases (n - i)
        acc <- acc + 1
        i <- i + 1
    acc

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (countUp 7))
    0
"@ "7"

    # =========================================================================
    # Workstream 1C: Strict Purity (CCS8480), Totality (CCS8486), Definedness (CCS8481)
    # =========================================================================

    # PK1_RT_12: Impure user helper mutating record field called inside require MUST reject CCS8480!
    Test-Reject "PK1_RT_12_impure_user_helper_mutating_record_in_require" @"
module Pk1Rt12

type Box = { mutable n: int }

let mutateBox (b: Box) : int =
    b.n <- 99
    0

let sneaky (b: Box) : int =
    require (mutateBox b = 0)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 1 }
    Console.writeln (Format.int (sneaky b))
    0
"@ "CCS8480"

    # PK1_RT_13: Transitive Console I/O helper called inside prove MUST reject CCS8480!
    Test-Reject "PK1_RT_13_transitive_impure_console_io_helper_in_prove" @"
module Pk1Rt13

let logIt (x: int) : int =
    Console.writeln "leak"
    x

let wrap (x: int) : int = logIt x

prove sneaky () =
    prove (wrap 1 = 1)

[<EntryPoint>]
let main (_: string array) : int = 0
"@ "CCS8480"

    # PK1_RT_14: Direct Console.writeln inside require MUST reject CCS8480!
    Test-Reject "PK1_RT_14_direct_console_writeln_in_require" @"
module Pk1Rt14

let bad (x: int) : int =
    require (Console.writeln "hi"; x > 0)
    x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 1))
    0
"@ "CCS8480"

    # PK1_RT_15: Reversed short-circuit division guard MUST reject CCS8481!
    Test-Reject "PK1_RT_15_reversed_shortcircuit_div_guard_reject" @"
module Pk1Rt15

let bad (a: int) (b: int) : int =
    require ((a / b > 0) && b <> 0)
    a

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 10 2))
    0
"@ "CCS8481"

    # PK1_RT_16: Disjunctive `||` short-circuit guard (`b = 0 || a / b >= 0`) MUST ACCEPT!
    Test-Accept "PK1_RT_16_or_guard_definedness_accept" @"
module Pk1Rt16

let good (a: int) (b: int) : int =
    require (b = 0 || a / b >= 0)
    if b = 0 then 0 else a / b

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (good 20 4))
    0
"@ "5"

    # PK1_RT_17: `if b <> 0 then a / b >= 0 else true` guarded definedness MUST ACCEPT!
    Test-Accept "PK1_RT_17_if_guard_definedness_accept" @"
module Pk1Rt17

let good (a: int) (b: int) : int =
    require (if b <> 0 then a / b >= 0 else true)
    if b <> 0 then a / b else 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (good 18 3))
    0
"@ "6"

    # PK1_RT_18: Recursive runtime function without decreases called in ensure MUST reject CCS8486!
    Test-Reject "PK1_RT_18_recursive_fn_without_decreases_in_ensure_reject" @"
module Pk1Rt18

let rec badRec (n: int) : int =
    if n <= 0 then 0 else badRec (n - 1)

let f (x: int) : int =
    ensure (badRec x = 0)
    0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 3))
    0
"@ "CCS8486"

    # =========================================================================
    # Workstream 1D: Signature Behavioral Subtyping (CCS8460) Attacks
    # =========================================================================

    # PK1_RT_19: Valid behavioral subtyping with renamed params (weaker require, stronger ensure)
    Test-Accept "PK1_RT_19_sig_subtyping_renamed_params_valid_accept" @"
module Pk1Rt19

signature IncSig =
    val inc (a: int) : int
        require (a >= 0 && a <= 1000)
        ensure fun r -> r >= a
end

module IncImpl : IncSig =
    let inc (x: int) : int =
        require (x >= -10 && x <= 2000)
        ensure fun res -> res >= x + 1
        x + 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (IncImpl.inc 41))
    0
"@ "42"

    # PK1_RT_20: Missing ensure on implementation violating signature ensure MUST reject CCS8460!
    Test-Reject "PK1_RT_20_sig_subtyping_missing_impl_ensure_reject" @"
module Pk1Rt20

signature PosSig =
    val f (x: int) : int
        require (x >= 0 && x <= 100)
        ensure fun r -> r > 0
end

module BadImpl : PosSig =
    let f (x: int) : int =
        require (x >= 0 && x <= 100)
        x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (BadImpl.f 5))
    0
"@ "CCS8460"

    # =========================================================================
    # Workstream 1E: Contract.old Aliasing, check...else Continuation, Overflow Soundness
    # =========================================================================

    # PK1_RT_21: Contract.old with aliased mutation (b2 = b; b2.n <- b2.n + 5) MUST reject stale equality!
    Test-Reject "PK1_RT_21_contract_old_with_alias_mutation_reject" @"
module Pk1Rt21

type Box = { mutable n: int }

let sneaky (b: Box) : int =
    require (b.n >= 0 && b.n <= 1000)
    ensure (b.n = Contract.old b.n)
    let b2 = b
    b2.n <- b2.n + 5
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 10 }
    Console.writeln (Format.int (sneaky b))
    0
"@ "CCS848[23]"

    # PK1_RT_22: Bare check ... else without continuation inside if branch MUST reject CCS8484!
    Test-Reject "PK1_RT_22_check_else_bare_in_if_reject" @"
module Pk1Rt22

let bad (x: int) : int =
    if x > 0 then
        check (x > 10) else -1
    else 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 5))
    0
"@ "CCS8484"

    # PK1_RT_23: Unbounded unary negation (-Int64.MinValue wraps!) MUST reject CCS8483!
    Test-Reject "PK1_RT_23_unbounded_unary_negation_overflow_reject" @"
module Pk1Rt23

let badNeg (x: int) : int =
    ensure fun r -> r = 0 - x
    -x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (badNeg 5))
    0
"@ "CCS8483"

    # PK1_RT_24: Unbounded multiplication (x * x can wrap i64!) MUST reject CCS8483!
    Test-Reject "PK1_RT_24_unbounded_mul_overflow_reject" @"
module Pk1Rt24

let badSq (x: int) : int =
    require (x >= 0)
    ensure fun r -> r >= 0
    x * x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (badSq 5))
    0
"@ "CCS8483"

    # =========================================================================
    # Red-Team Round 2: Fresh Adversarial Attacks on Subtle Edge Cases
    # =========================================================================

    # PK1_RT_25: Bare check ... else without continuation inside match arm MUST reject CCS8484!
    Test-Reject "PK1_RT_25_check_else_bare_in_match_arm_reject" @"
module Pk1Rt25

let bad (x: int) : int =
    match x with
    | 0 -> check (x = 0) else -1
    | _ -> 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 0))
    0
"@ "CCS8484"

    # PK1_RT_26: Bare check ... else without continuation inside lambda body MUST reject CCS8484!
    Test-Reject "PK1_RT_26_check_else_bare_in_lambda_reject" @"
module Pk1Rt26

let bad (x: int) : int =
    let f = fun (y: int) -> check (y > 0) else -1
    f x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 1))
    0
"@ "CCS8484"

    # PK1_RT_27: Contract.old inside require MUST reject CCS8484!
    Test-Reject "PK1_RT_27_contract_old_inside_require_reject" @"
module Pk1Rt27

type Box = { mutable n: int }

let bad (b: Box) : int =
    require (Contract.old b.n >= 0)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 1 }
    Console.writeln (Format.int (bad b))
    0
"@ "CCS8484"

    # PK1_RT_28: Contract.old inside loop invariant MUST reject CCS8484!
    Test-Reject "PK1_RT_28_contract_old_inside_invariant_reject" @"
module Pk1Rt28

type Box = { mutable n: int }

let bad (b: Box) : int =
    let mutable i = 0
    while i < 1 do
        invariant (Contract.old b.n >= 0)
        i <- i + 1
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 1 }
    Console.writeln (Format.int (bad b))
    0
"@ "CCS8484"

    # PK1_RT_29: Guarded `if b <> 0` then-branch safe, but else-branch divides by zero -> MUST reject CCS8481!
    Test-Reject "PK1_RT_29_if_else_branch_div_zero_reject" @"
module Pk1Rt29

let bad (a: int) (b: int) : int =
    require (if b <> 0 then a / b >= 0 else a / b >= 0)
    a

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad 10 2))
    0
"@ "CCS8481"

    # PK1_RT_30: Reversed array bounds guard in contract MUST reject CCS8481!
    Test-Reject "PK1_RT_30_reversed_array_bounds_guard_reject" @"
module Pk1Rt30

let bad (arr: int array) (i: int) : int =
    require (arr.[i] > 0 && i >= 0 && i < arr.Length)
    0

[<EntryPoint>]
let main (_: string array) : int =
    let xs = [| 1; 2 |]
    Console.writeln (Format.int (bad xs 0))
    0
"@ "CCS8481"

    # PK1_RT_31: Unbounded subtraction (Int64.MinValue - 1 wraps to MaxValue!) MUST reject CCS8483!
    Test-Reject "PK1_RT_31_unbounded_sub_overflow_reject" @"
module Pk1Rt31

let badSub (x: int) : int =
    ensure fun r -> r < x
    x - 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (badSub 5))
    0
"@ "CCS8483"

    # PK1_RT_32: Array.blit mutation inside require MUST reject CCS8480!
    Test-Reject "PK1_RT_32_array_blit_in_require_reject" @"
module Pk1Rt32

let bad (a: int array) (b: int array) : int =
    require (a.Length >= 1 && b.Length >= 1 && (Array.blit a 0 b 0 1; true))
    0

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 1 |]
    let b = [| 2 |]
    Console.writeln (Format.int (bad a b))
    0
"@ "CCS8480"

    Write-Host "========================================"
    Write-Host "Phase 1 ProofKernel Red-Team Suite: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
