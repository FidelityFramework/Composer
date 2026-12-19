param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_p3a_rt_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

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
    if (-not $p.WaitForExit(45000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Parse-Obligations([string]$Text) {
    if ($Text -match 'obligations:\s*(\d+)/(\d+)\s+discharged(?:\s*\((\d+)\s+violated)?') {
        $d = [int]$matches[1]
        $t = [int]$matches[2]
        $v = if ($matches[3]) { [int]$matches[3] } else { 0 }
        return [pscustomobject]@{ Discharged = $d; Total = $t; Violated = $v; Found = $true }
    }
    return [pscustomobject]@{ Discharged = 0; Total = 0; Violated = 0; Found = $false }
}

function Test-AllDischarged([string]$Name, [string]$Code, [int]$MinTotal = 1) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -ne 0) {
        $script:fail++
        $failures.Add("$Name :: check-only failed (rc=$($r.ExitCode)): $($combined.Trim())")
        Write-Host "[FAIL] $Name (check-only)" -ForegroundColor Red
        return
    }
    $ob = Parse-Obligations $combined
    if (-not $ob.Found -or $ob.Total -lt $MinTotal -or $ob.Discharged -ne $ob.Total -or $ob.Violated -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected 100% discharged (total>=$MinTotal, 0 violated), got $($ob.Discharged)/$($ob.Total) (violated=$($ob.Violated))")
        Write-Host "[FAIL] $Name (discharged=$($ob.Discharged)/$($ob.Total))" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($ob.Discharged)/$($ob.Total) discharged)" -ForegroundColor Green
}

function Test-MustNotDischarge([string]$Name, [string]$Code, [int]$MaxDischarged = 0) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    $ob = Parse-Obligations $combined
    if (-not $ob.Found -or $ob.Total -lt 1) {
        $script:fail++
        $failures.Add("$Name :: expected >= 1 obligation, got $($ob.Total): $($combined.Trim())")
        Write-Host "[FAIL] $Name (no obligations)" -ForegroundColor Red
        return
    }
    if ($ob.Discharged -gt $MaxDischarged) {
        $script:fail++
        $failures.Add("$Name :: SOUNDNESS BUG! Unsoundly discharged $($ob.Discharged)/$($ob.Total) (max allowed=$MaxDischarged)")
        Write-Host "[FAIL] $Name (UNSOUND DISCHARGE $($ob.Discharged)/$($ob.Total))" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name (safely pending: $($ob.Discharged)/$($ob.Total))" -ForegroundColor Green
}

# Allocation checks and the index have separate standings. Require the specific
# access to stay pending and fail compilation, then prove the valid control.
# @spec-test: rule.mutable-storage.reads-same-value@0040, rule.saturation.evidence@0239
function Test-RebindBounds([string]$Name, [string]$Code, [int]$Line, [int]$Column, [switch]$Guard) {
    $src = Join-Path $tmpDir "$Name.clef"
    $ir = Join-Path $tmpDir "$Name.mlir"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--emit-ir", "--analysis", "--no-cache", "-o", $ir)
    $combined = $r.Stdout + "`n" + $r.Stderr
    $ob = Parse-Obligations $combined
    $anchor = [regex]::Escape("$Name.clef:${Line}:$Column")
    if ($r.ExitCode -eq 0 -or (Test-Path $ir) -or !$ob.Found -or $ob.Discharged -ne ($ob.Total - 1) -or
        $combined -notmatch "error\[CCS8483\] \[ArrayBoundsUnsettled\][^\n]*\s+--> [^\n]*$anchor\b") {
        $script:fail++
        $failures.Add("$Name expected rejection of the indexed access at ${Line}:$Column. $combined")
        Write-Host "[FAIL] $Name" -ForegroundColor Red
    } else {
        $script:pass++
        Write-Host "[PASS] $Name (index pending, emission rejected)" -ForegroundColor Green
    }
    $good = if ($Guard) { $Code.Replace('    a.[7]', '    if a.Length > 7 then a.[7] else 0') }
            else { $Code.Replace('Array.zeroCreate 2', 'Array.zeroCreate 8') }
    Test-AllDischarged "${Name}_control" $good 5
}

function Test-Reject([string]$Name, [string]$Code, [string]$ExpectedRegex) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        $script:fail++
        $failures.Add("$Name :: expected rejection ($ExpectedRegex), but SUCCEEDED!")
        Write-Host "[FAIL] $Name (unexpected accept)" -ForegroundColor Red
        return
    }
    if ($combined -notmatch $ExpectedRegex) {
        $script:fail++
        $failures.Add("$Name :: expected '$ExpectedRegex', got rc=$($r.ExitCode): $($combined.Trim())")
        Write-Host "[FAIL] $Name (wrong diagnostic)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name" -ForegroundColor Green
}

try {
    # 1. Machine-int wraparound attack: `while i < n` with `i <- i + 4` can overflow `i64` if `n = Int64.MaxValue`!
    Test-MustNotDischarge "RT3A_01_neg_while_step4_under_lt_overflow_attack" @'
module Rt3a01

let badStep4 (arr: int array) (n: int) : int =
    require (n >= 0 && n <= arr.Length)
    let mutable s = 0
    let mutable i = 0
    while i < n do
        s <- s + arr.[i]
        i <- i + 4
    s
'@ 0

    # 2. Negative initial counter `i = -2` with `i <- i + 1` MUST NOT infer `i >= 0`!
    Test-MustNotDischarge "RT3A_02_neg_while_negative_start_inc_attack" @'
module Rt3a02

let badStart (arr: int array) : int =
    let mutable s = 0
    let mutable i = -2
    while i < arr.Length do
        s <- s + arr.[i]
        i <- i + 1
    s
'@ 0

    # 3. Mutated upper-bound variable `n <- n + 10` inside `while i < n` MUST havoc `n <= arr.Length`!
    Test-MustNotDischarge "RT3A_03_neg_while_mutated_upper_bound_attack" @'
module Rt3a03

let badMutBound (arr: int array) : int =
    let mutable n = arr.Length
    let mutable s = 0
    let mutable i = 0
    while i < n do
        s <- s + arr.[i]
        n <- n + 10
        i <- i + 1
    s
'@ 0

    # 4. Nested lambda mutating loop counter inside `while` MUST fail-closed!
    Test-MustNotDischarge "RT3A_04_neg_while_nested_lambda_mutates_counter_attack" @'
module Rt3a04

let badLam (arr: int array) : int =
    let mutable s = 0
    let mutable i = 0
    while i < arr.Length do
        let f = fun () -> i <- -1
        f ()
        s <- s + arr.[i]
        i <- i + 1
    s
'@ 0

    # 5. Decrementing loop without `i >= 0` guard MUST NOT discharge!
    Test-MustNotDischarge "RT3A_05_neg_while_dec_without_ge0_underflow_attack" @'
module Rt3a05

let badDec (arr: int array) : int =
    let mutable s = 0
    let mutable i = arr.Length - 1
    while i <> -100 do
        s <- s + arr.[i]
        i <- i - 1
    s
'@ 0

    # 6. Decrementing loop starting at `i = arr.Length` (off-by-one OOB!) MUST NOT discharge!
    Test-MustNotDischarge "RT3A_06_neg_while_dec_starts_at_length_oob_attack" @'
module Rt3a06

let badDecStart (arr: int array) : int =
    let mutable s = 0
    let mutable i = arr.Length
    while i >= 0 do
        s <- s + arr.[i]
        i <- i - 1
    s
'@ 0

    # 7. 35-deep nested `if` hiding `i <- -10` inside `while` exceeds depth cap (>32) -> MUST fail closed!
    $deepIf = "i <- -10"
    for ($d = 0; $d -lt 35; $d++) { $deepIf = "(if flag then $deepIf else ())" }
    Test-MustNotDischarge "RT3A_07_neg_while_deep_nesting_35_reset_counter_attack" @"
module Rt3a07

let badDeep (arr: int array) (flag: bool) : int =
    let mutable s = 0
    let mutable i = 0
    while i < arr.Length do
        s <- s + arr.[i]
        $deepIf
        i <- i + 1
    s
"@ 0

    # 8. >16 mutated vars in `while` with 18th resetting `i <- -1` exceeds var cap -> MUST fail closed!
    $mutDecls = (1..17 | ForEach-Object { "    let mutable m$_ = 0" }) -join "`n"
    $mutIncs  = (1..17 | ForEach-Object { "        m$_ <- m$_ + 1" }) -join "`n"
    Test-MustNotDischarge "RT3A_08_neg_while_over_16_mut_vars_reset_attack" @"
module Rt3a08

let bad18 (arr: int array) (flag: bool) : int =
$mutDecls
    let mutable s = 0
    let mutable i = 0
    while i < arr.Length do
        s <- s + arr.[i]
$mutIncs
        if flag then i <- -1 else i <- i + 1
    s
"@ 0

    # 9. Reassigning array variable `a <- Array.zeroCreate 2` inside `while` MUST havoc `a.Length = 8`!
    Test-RebindBounds "RT3A_09_neg_while_reassigned_array_var_attack" @'
module Rt3a09

let badRebindArr () : int =
    let mutable a : int array = Array.zeroCreate 8
    let mutable s = 0
    let mutable i = 0
    while i < 8 do
        s <- s + a.[i]
        a <- Array.zeroCreate 2
        i <- i + 1
    s
'@ 8 18

    # 10. Strided SoA off-by-one `ast.[o + 8]` with `nid * 8 + 7 < ast.Length` MUST NOT discharge!
    Test-MustNotDischarge "RT3A_10_neg_stride_off_by_one_ast_index_attack" @'
module Rt3a10

let badStride8 (ast: int array) (nid: int) : int =
    require (nid >= 0 && nid * 8 + 7 < ast.Length)
    let o = nid * 8
    ast.[o + 8]
'@ 0

    # 11. Strided SoA missing `nid >= 0` MUST NOT discharge!
    Test-MustNotDischarge "RT3A_11_neg_stride_negative_nid_attack" @'
module Rt3a11

let badNegNid (ast: int array) (nid: int) : int =
    require (nid * 8 + 7 < ast.Length)
    let o = nid * 8
    ast.[o]
'@ 0

    # 12. SIMD lane `lane <= 4` (off-by-one) inside `while i + 4 <= cnt` MUST NOT discharge `arr.[i + lane]`!
    Test-MustNotDischarge "RT3A_12_neg_simd_lane_out_of_range_attack" @'
module Rt3a12

let badLane4 (arr: int array) (cnt: int) (lane: int) : int =
    require (cnt >= 0 && cnt <= arr.Length && lane >= 0 && lane <= 4)
    let mutable s = 0
    let mutable i = 0
    while i + 4 <= cnt do
        s <- s + arr.[i + lane]
        i <- i + 4
    s
'@ 0

    # 13. SIMD lane `lane >= -1` (can be negative!) MUST NOT discharge `arr.[i + lane]`!
    Test-MustNotDischarge "RT3A_13_neg_simd_lane_negative_attack" @'
module Rt3a13

let badLaneNeg (arr: int array) (cnt: int) (lane: int) : int =
    require (cnt >= 0 && cnt <= arr.Length && lane >= -1 && lane < 4)
    let mutable s = 0
    let mutable i = 0
    while i + 4 <= cnt do
        s <- s + arr.[i + lane]
        i <- i + 4
    s
'@ 0

    # 14. `Array.filter` can return empty array even when input has Length 4 -> MUST NOT discharge `c.[0]`!
    Test-MustNotDischarge "RT3A_14_neg_array_filter_assumed_same_len_attack" @'
module Rt3a14

let badFilterIdx () : int =
    let a = [| 1; 2; 3; 4 |]
    let c = Array.filter (fun x -> x > 10) a
    c.[0]
'@ 1  # Note: NK_ARR_LIT has 1 OB_REGION_LIFETIME static; c.[0] OB_ARR_BOUNDS MUST remain pending (so <= 1 discharged total)!

    # 15. Shift by constant 64 MUST reject CCS8350!
    Test-Reject "RT3A_15_neg_shift_by_64_const_reject" @'
module Rt3a15

let bad64 (x: int) : int = x <<< 64
'@ "CCS8350"

    # 16. Shift by known negative variable MUST reject CCS8350!
    Test-Reject "RT3A_16_neg_shift_by_negative_var_reject" @'
module Rt3a16

let badNegShift (x: int) (s: int) : int =
    require (s < 0)
    x >>> s
'@ "CCS8350"

    # 17. Unbounded shift variable MUST stay pending (0 discharged)!
    Test-MustNotDischarge "RT3A_17_neg_shift_unbounded_var_not_discharged" @'
module Rt3a17

let dynShift (x: int) (s: int) : int = x <<< s
'@ 0

    # 18. Shift `0 <= s <= 64` (off-by-one!) MUST stay pending (0 discharged)!
    Test-MustNotDischarge "RT3A_18_neg_shift_le_64_off_by_one_not_discharged" @'
module Rt3a18

let offShift (x: int) (s: int) : int =
    require (s >= 0 && s <= 64)
    x <<< s
'@ 0

    # 19. Modulo by known zero variable MUST reject CCS8350!
    Test-Reject "RT3A_19_neg_mod_by_zero_var_reject" @'
module Rt3a19

let badMod (x: int) (d: int) : int =
    require (d = 0)
    x % d
'@ "CCS8350"

    # 20. Structural buffer-length contract defense (Analysis.clef:2095 regression guard): passing undersized array MUST reject CCS8482!
    Test-Reject "RT3A_20_neg_undersized_array_call_refuted_ccs8482" @'
module Rt3a20

let read7 (buf: int array) : int =
    require (buf.Length >= 8)
    buf.[7]

let caller () : int =
    let small : int array = Array.zeroCreate 4
    read7 small
'@ "CCS8482"

    # 21. Sin #9 Symmetry: commuted guard (`arr.Length > i`), commuted step (`1 + i`), commuted add (`lane + i`), commuted mul (`8 * nid`) MUST ALL discharge 100%!
    Test-AllDischarged "RT3A_21_pos_sin9_symmetry_commuted_while_and_add" @'
module Rt3a21

let symLoop (arr: int array) (lane: int) : int =
    require (lane >= 0 && lane < 4)
    let mutable s = 0
    let mutable i = 0
    while arr.Length >= 4 + i do
        s <- s + arr.[lane + i]
        i <- 4 + i
    while arr.Length > i do
        s <- s + arr.[i]
        i <- 1 + i
    s

let symStride (ast: int array) (nid: int) : int =
    require (0 <= nid && 7 + 8 * nid < ast.Length)
    let o = 8 * nid
    ast.[o] + ast.[7 + o]
'@ 4

    # 22. Positive: 2D array-of-arrays nested counted `while` loops discharge 100%!
    Test-AllDischarged "RT3A_22_pos_nested_while_2d_bounds" @'
module Rt3a22

let sumTwo (a: int array) (b: int array) : int =
    let mutable s = 0
    let mutable i = 0
    while i < a.Length do
        let mutable j = 0
        while j < b.Length do
            s <- s + a.[i] + b.[j]
            j <- j + 1
        i <- i + 1
    s
'@ 2

    # 23. Positive: mixed `i <- i + 1` and `i <- i + 0` inside `while i < arr.Length` (both dir=1, maxStep=1) discharges 100%!
    Test-AllDischarged "RT3A_23_pos_while_inc_step0_and_step1_mixed_ok" @'
module Rt3a23

let mixStep (arr: int array) (flag: bool) : int =
    let mutable s = 0
    let mutable i = 0
    while i < arr.Length do
        s <- s + arr.[i]
        if flag then i <- i + 1 else i <- i + 0
    s
'@ 1

    # 24. Negative soundness: unknown variable step `i <- i + step` (step could be negative!) MUST NOT discharge!
    Test-MustNotDischarge "RT3A_24_neg_while_step_var_unknown_not_discharged" @'
module Rt3a24

let dynStep (arr: int array) (step: int) : int =
    let mutable s = 0
    let mutable i = 0
    while i < arr.Length do
        s <- s + arr.[i]
        i <- i + step
    s
'@ 0

    # 25. Round 2: Sequential mutable array reassignment shrinks length (`8 -> 2`) -> MUST NOT discharge `a.[7]`!
    Test-RebindBounds "RT3A_25_neg_seq_reassigned_array_var_oob" @'
module Rt3a25

let badSeqRebind () : int =
    let mutable a : int array = Array.zeroCreate 8
    a <- Array.zeroCreate 2
    a.[7]
'@ 6 5

    # 26. Round 2: Shadowed `let a` shrinks length (`8 -> 2`) -> `a.[7]` MUST reject CCS8350!
    Test-Reject "RT3A_26_neg_shadowed_array_let_oob" @'
module Rt3a26

let badShadowArr () : int =
    let a : int array = Array.zeroCreate 8
    let a : int array = Array.zeroCreate 2
    a.[7]
'@ "CCS8350"

    # 27. Round 2: Closure mutating captured array variable MUST havoc `a.Length = 8`!
    Test-RebindBounds "RT3A_27_neg_closure_mutated_array_len_havoc" @'
module Rt3a27

let badClosRebind () : int =
    let mutable a : int array = Array.zeroCreate 8
    let shrink = fun () -> a <- Array.zeroCreate 2
    shrink ()
    a.[7]
'@ 7 5 -Guard

    # 28. Round 2: Cached `let n = a.Length` before loop where `a` is reassigned MUST NOT discharge `a.[i]`!
    Test-RebindBounds "RT3A_28_neg_while_reassigned_array_cached_len" @'
module Rt3a28

let badCachedLen () : int =
    let mutable a : int array = Array.zeroCreate 8
    let n = a.Length
    let mutable s = 0
    let mutable i = 0
    while i < n do
        s <- s + a.[i]
        a <- Array.zeroCreate 2
        i <- i + 1
    s
'@ 9 18

    Write-Host "`nPhase 3A Red-Team Summary: $pass/$($pass + $fail) passed, $fail failed." -ForegroundColor $(if ($fail -eq 0) { 'Green' } else { 'Red' })
    if ($fail -gt 0) {
        $failures | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
        exit 1
    }
} finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
