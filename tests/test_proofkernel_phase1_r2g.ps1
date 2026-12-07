param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_pk1_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-ProofAccept([string]$Name, [string]$Code, [string]$ExpectedOut, [int]$MinProvedContracts = 1, [bool]$RunNative = $true, [bool]$AllowDynamicChecks = $false) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    Set-Content -Path $srcFile -NoNewline -Value $Code

    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-Check $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    $anText = $rAn.Stdout + "`n" + $rAn.Stderr
    if ($MinProvedContracts -gt 0) {
        if ($anText -match "contracts:\s*(\d+)/(\d+)\s*proved") {
            $pr = [int]$Matches[1]
            $tot = [int]$Matches[2]
            if ($pr -lt $MinProvedContracts -or ((-not $AllowDynamicChecks) -and $pr -ne $tot)) {
                Assert-Check $Name $false "expected >= $MinProvedContracts proved contracts (all proved), got $pr/$tot :: $anText"
                return
            }
        } else {
            Assert-Check $Name $false "missing contracts analysis summary :: $anText"
            return
        }
    }

    if ($RunNative) {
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
    }
    Assert-Check $Name $true ""
}

function Test-ProofReject([string]$Name, [string]$Code, [string]$ExpectedRegex) {
    $srcFile = Join-Path $tmp "$Name.clef"
    Set-Content -Path $srcFile -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only")
    $combined = ($r.Stdout + "`n" + $r.Stderr).Trim()
    if ($r.ExitCode -eq 0) {
        Assert-Check $Name $false "expected rejection ($ExpectedRegex), but compiled cleanly!"
        return
    }
    if ($combined -notmatch $ExpectedRegex) {
        Assert-Check $Name $false "rejected with wrong diagnostic (expected /$ExpectedRegex/): $combined"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # =========================================================================
    # WORKSTREAM 1A — Sound Loop & Interprocedural Havoc
    # =========================================================================

    # PK1_01: while loop mutates captured mutable x via nested closure inc ()
    Test-ProofReject "PK1_01_while_closure_capture_havoc" @'
[<EntryPoint>]
let main (_: string array) : int =
    let mutable x = 0
    let inc () : unit =
        x <- x + 1
    let mutable i = 0
    while i < 3 do
        inc ()
        i <- i + 1
    prove (x = 0)
    Console.writeln (Format.int (x))
    0
'@ "CCS848[23]"

    # PK1_02: while loop calls helper mutating record field b.v
    Test-ProofReject "PK1_02_while_callee_rec_havoc" @'
type Box = { mutable v: int }

let bump (b: Box) : unit =
    b.v <- b.v + 1

[<EntryPoint>]
let main (_: string array) : int =
    let b = { v = 10 }
    let mutable i = 0
    while i < 2 do
        bump b
        i <- i + 1
    prove (b.v = 10)
    Console.writeln (Format.int (b.v))
    0
'@ "CCS848[23]"

    # PK1_03: helper mutates array argument -> invalidates caller qFacts
    Test-ProofReject "PK1_03_callee_array_havoc_qfact" @'
let zeroFirst (a: int array) : unit =
    require (a.Length > 0)
    a.[0] <- 0

let bad (a: int array) : int =
    require (a.Length > 0)
    require (for x in a -> x > 0)
    zeroFirst a
    prove (a.[0] > 0)
    a.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 5; 6 |]
    Console.writeln (Format.int (bad a))
    0
'@ "CCS848[23]"

    # PK1_04: indirect first-class closure mutates captured record field
    Test-ProofReject "PK1_04_indirect_closure_rec_havoc" @'
type Box = { mutable v: int }

let applyThunk (f: unit -> unit) (b: Box) : int =
    require (b.v = 10)
    f ()
    prove (b.v = 10)
    b.v

[<EntryPoint>]
let main (_: string array) : int =
    let b = { v = 10 }
    let f = fun () -> b.v <- 99
    Console.writeln (Format.int (applyThunk f b))
    0
'@ "CCS848[23]"

    # PK1_05: pure helper inside while loop preserves unmodified scalar & record facts
    Test-ProofAccept "PK1_05_while_pure_helper_frame" @'
type Box = { mutable v: int }

let add1 (k: int) : int =
    require (k >= 0 && k <= 1000)
    ensure fun r -> r = k + 1
    k + 1

[<EntryPoint>]
let main (_: string array) : int =
    let x = 5
    let b = { v = 10 }
    let mutable i = 0
    while i < 3 do
        invariant (0 <= i && i <= 3)
        let _ = add1 i
        i <- i + 1
    prove (x = 5 && b.v = 10)
    Console.writeln (Format.int (x + b.v))
    0
'@ "15" 2

    # =========================================================================
    # WORKSTREAM 1B — Total Decreases & Full Loop Verification
    # =========================================================================

    # PK1_06: top-level runtime let rec with non-decreasing measure -> CCS8487
    Test-ProofReject "PK1_06_toplevel_letrec_bad_decreases" @'
let rec spin (n: int) : int =
    require (n >= 0)
    decreases n
    if n = 0 then 0 else spin n

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (spin 0))
    0
'@ "CCS8487"

    # PK1_07: top-level runtime let rec with valid decreases + overflow-free ensure -> ACCEPT
    Test-ProofAccept "PK1_07_toplevel_letrec_good_decreases" @'
let rec sumTo (n: int) : int =
    require (n >= 0 && n <= 1000)
    decreases n
    ensure fun r -> r >= 0 && r <= n * 1000
    if n = 0 then 0
    else
        let s = sumTo (n - 1)
        n + s

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (sumTo 5))
    0
'@ "15" 3

    # PK1_08: while loop with valid invariant + loop-header decreases (n - i)
    Test-ProofAccept "PK1_08_while_header_decreases_valid" @'
let countUp (n: int) : int =
    require (n >= 0 && n <= 1000)
    ensure fun r -> r = n
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        decreases (n - i)
        i <- i + 1
    i

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (countUp 7))
    0
'@ "7" 3

    # PK1_09: while loop with stagnant decreases (n - i) -> CCS8487
    Test-ProofReject "PK1_09_while_header_decreases_stagnant" @'
let badLoop (n: int) : int =
    require (n >= 0 && n <= 1000)
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        decreases (n - i)
        i <- i
    i

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (badLoop 3))
    0
'@ "CCS8487"

    # PK1_10a: for loop with valid 3-obligation inductive invariant (including loop-var bound!)
    Test-ProofAccept "PK1_10a_for_invariant_valid" @'
let sumFor (n: int) : int =
    require (n >= 0 && n <= 100)
    ensure fun r -> r >= 0
    let mutable acc = 0
    for i = 0 to n do
        invariant (acc >= 0)
        invariant (acc <= i * 100)
        acc <- acc + i
    acc

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (sumFor 4))
    0
'@ "10" 3

    # PK1_10b: for loop with broken inductive invariant -> CCS8482/CCS8483
    Test-ProofReject "PK1_10b_for_invariant_invalid" @'
let badFor (n: int) : int =
    require (n >= 1 && n <= 100)
    let mutable acc = 0
    for i = 0 to n do
        invariant (acc = 0)
        acc <- acc + 1
    acc

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (badFor 3))
    0
'@ "CCS848[23]"

    # =========================================================================
    # WORKSTREAM 1C — Strict Purity (CCS8480) & Guarded Definedness (CCS8481)
    # =========================================================================

    # PK1_11a: while loop inside contract -> CCS8480
    Test-ProofReject "PK1_11a_purity_while_in_contract" @'
let f (x: int) : int =
    require (let _ = (while x < 0 do ()); x > 0)
    x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 1))
    0
'@ "CCS8480"

    # PK1_11b: mutation inside contract -> CCS8480
    Test-ProofReject "PK1_11b_purity_assign_in_contract" @'
let f (x: int) : int =
    let mutable m = 0
    prove (let _ = (m <- 1); x = x)
    x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 1))
    0
'@ "CCS8480"

    # PK1_11c: extern FFI call inside contract -> CCS8480
    Test-ProofReject "PK1_11c_purity_extern_in_contract" @'
[<FidelityExtern("c", "abs", Ret = Sint32)>]
val cAbs (x: int) : int

let f (x: int) : int =
    require (cAbs x >= 0)
    x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 1))
    0
'@ "CCS8480"

    # PK1_12: non-total recursive function (missing decreases) called inside prove -> CCS8486
    Test-ProofReject "PK1_12_nontotal_rec_in_contract" @'
let rec divLoop (x: int) : int =
    if x = 0 then 0 else divLoop (x - 1)

prove badTotal (x: int) =
    prove (divLoop x = divLoop x)

[<EntryPoint>]
let main (_: string array) : int =
    0
'@ "CCS8486"

    # PK1_13a: unguarded division inside contract -> CCS8481
    Test-ProofReject "PK1_13a_undef_div_in_contract" @'
let f (a: int) (b: int) : int =
    require (a / b > 0)
    a

[<EntryPoint>]
let main (_: string array) : int =
    0
'@ "CCS8481"

    # PK1_13b: unguarded array indexing inside contract -> CCS8481
    Test-ProofReject "PK1_13b_undef_index_in_contract" @'
let f (xs: int array) (i: int) : int =
    require (xs.[i] > 0)
    0

[<EntryPoint>]
let main (_: string array) : int =
    0
'@ "CCS8481"

    # PK1_14: properly left-to-right guarded division & array indexing -> ACCEPT
    Test-ProofAccept "PK1_14_guarded_definedness_valid" @'
let safeDiv (a: int) (b: int) : int =
    require (b <> 0 && a / b >= 0)
    a / b

let safeHead (xs: int array) (i: int) : int =
    require (0 <= i && i < xs.Length && xs.[i] > 0)
    ensure fun r -> r > 0
    xs.[i]

[<EntryPoint>]
let main (_: string array) : int =
    let xs = [| 7; 8 |]
    if xs.[0] > 0 then
        Console.writeln (Format.int (safeDiv 10 2 + safeHead xs 0))
    0
'@ "12" 2

    # =========================================================================
    # WORKSTREAM 1D — Signature Behavioral Subtyping (CCS8460) & Extern Contracts
    # =========================================================================

    # PK1_15: module strengthens signature require -> CCS8460
    Test-ProofReject "PK1_15_sig_stronger_require" @'
signature NonNeg =
    val f (x: int) : int
        require (x >= 0)
        ensure fun r -> r >= 0
end

module BadImpl : NonNeg =
    let f (x: int) : int =
        require (x > 5)
        ensure fun r -> r >= 0
        x

[<EntryPoint>]
let main (_: string array) : int =
    0
'@ "CCS8460"

    # PK1_16: module weakens signature ensure -> CCS8460
    Test-ProofReject "PK1_16_sig_weaker_ensure" @'
signature NonNeg =
    val f (x: int) : int
        require (x >= 0)
        ensure fun r -> r >= 0
end

module BadImpl : NonNeg =
    let f (x: int) : int =
        require (x >= 0)
        ensure fun r -> r >= -1
        x - 1

[<EntryPoint>]
let main (_: string array) : int =
    0
'@ "CCS8460"

    # PK1_17: valid contravariant require + covariant ensure + sig prove law -> ACCEPT
    Test-ProofAccept "PK1_17_sig_subtyping_valid" @'
signature PosOp =
    val f (a: int) : int
        require (a >= 1 && a <= 1000)
        ensure fun r -> r >= 0
    prove f_nonneg (a: int) =
        require (a >= 1 && a <= 1000)
        ensure (a + 1 >= 2)
end

module GoodImpl : PosOp =
    let f (x: int) : int =
        require (x >= 0 && x <= 1000)
        ensure fun r -> r >= 1
        x + 1
    prove f_nonneg (x: int) =
        require (x >= 1 && x <= 1000)
        ensure (x + 1 >= 2)

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (GoodImpl.f 5))
    0
'@ "6" 3

    # PK1_18a: extern val require violated at call site -> CCS8482
    Test-ProofReject "PK1_18a_extern_require_violated" @'
[<FidelityExtern("c", "abs", Ret = Sint32)>]
val extPos (x: int) : int
    require (x > 0)
    ensure fun r -> r >= 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (extPos 0))
    0
'@ "CCS8482"

    # PK1_18b: extern val require satisfied + ensure assumed at caller -> ACCEPT
    Test-ProofAccept "PK1_18b_extern_ensure_assumed" @'
[<FidelityExtern("c", "abs", Ret = Sint32)>]
val extPos (x: int) : int
    require (x > 0)
    ensure fun r -> r >= 1

[<EntryPoint>]
let main (_: string array) : int =
    let y = extPos 5
    prove (y >= 1)
    0
'@ "" 2 $false

    # =========================================================================
    # WORKSTREAM 1E — Contract.old, check ... else Continuation, & Strict Overflow
    # =========================================================================

    # PK1_19a: Contract.old valid inside ensure after record field mutation
    Test-ProofAccept "PK1_19a_contract_old_valid" @'
type Counter = { mutable n: int }

let incCounter (c: Counter) : unit =
    require (c.n >= 0 && c.n <= 1000)
    ensure (c.n = Contract.old c.n + 1)
    c.n <- c.n + 1

[<EntryPoint>]
let main (_: string array) : int =
    let c = { n = 41 }
    incCounter c
    Console.writeln (Format.int (c.n))
    0
'@ "42" 2

    # PK1_19b: Contract.old outside ensure (in require) -> CCS8484
    Test-ProofReject "PK1_19b_contract_old_outside_ensure" @'
let bad (x: int) : int =
    require (Contract.old x >= 0)
    x

[<EntryPoint>]
let main (_: string array) : int =
    0
'@ "CCS8484"

    # PK1_20: check P else errExpr as final expression with no continuation -> CCS8484
    Test-ProofReject "PK1_20_check_else_no_continuation" @'
let badCheck (x: int) : int =
    check (x > 0) else -1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (badCheck 5))
    0
'@ "CCS8484"

    # PK1_21: check P else errExpr WITH continuation -> ACCEPT
    Test-ProofAccept "PK1_21_check_else_with_continuation" @'
let goodCheck (x: int) : int =
    require (x >= -1000 && x <= 1000)
    check (x > 0) else -1
    x + 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (goodCheck 5))
    0
'@ "6" 1 $true $true

    # PK1_22: Cardinal Sin #7 strict overflow soundness — unbounded runtime x + 1 cannot prove r > x!
    Test-ProofReject "PK1_22_unbounded_runtime_overflow_soundness" @'
let incUnbounded (x: int) : int =
    ensure fun r -> r > x
    x + 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (incUnbounded 5))
    0
'@ "CCS8483"

    # PK1_23: Bounded runtime x + 1 discharges overflow statically (0 runtime cost) & proves r > x!
    Test-ProofAccept "PK1_23_bounded_runtime_overflow_discharged" @'
let incBounded (x: int) : int =
    require (x >= -1000000 && x <= 1000000)
    ensure fun r -> r > x
    x + 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (incBounded 5))
    0
'@ "6" 2

    Write-Host ""
    Write-Host "Phase 1 R2G Summary: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
