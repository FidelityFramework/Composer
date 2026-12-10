param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_p3a_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-AllDischarged([string]$Name, [string]$Code, [int]$MinTotal = 1, [string]$ExpectedOut = "") {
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
    if ($ExpectedOut -ne "") {
        $exe = Join-Path $tmpDir "$Name.exe"
        $rc = Run-Proc $ClefExe @("compile", $src, "-o", $exe)
        if ($rc.ExitCode -ne 0) {
            $script:fail++
            $failures.Add("$Name :: native compile failed (rc=$($rc.ExitCode)): $($rc.Stderr.Trim())")
            Write-Host "[FAIL] $Name (native compile)" -ForegroundColor Red
            return
        }
        $rr = Run-Proc $exe @()
        if ($rr.ExitCode -ne 0 -or $rr.Stdout.Trim() -ne $ExpectedOut) {
            $script:fail++
            $failures.Add("$Name :: native run expected '$ExpectedOut', got rc=$($rr.ExitCode) '$($rr.Stdout.Trim())'")
            Write-Host "[FAIL] $Name (native run)" -ForegroundColor Red
            return
        }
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
    # 1. Local Array.zeroCreate constant indices 0..7 all discharged (0 annotations!)
    Test-AllDischarged "P3A_01_local_zeroCreate_const_index_all_discharged" @'
module P3a01

let sumBuf () : int =
    let b : int array = Array.zeroCreate 8
    b.[0] <- 1
    b.[1] <- 2
    b.[2] <- 3
    b.[7] <- 4
    b.[0] + b.[1] + b.[2] + b.[7]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (sumBuf ()))
    0
'@ 8 "10"

    # 2. Array literal and Array.create length propagation
    Test-AllDischarged "P3A_02_arr_lit_and_create_length_propagation" @'
module P3a02

let f (n: int) : int =
    require (n >= 4)
    let a = [| 10; 20; 30; 40 |]
    let b = Array.create n 5
    a.[0] + a.[3] + b.[0] + b.[3]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 6))
    0
'@ 4 "60"

    # 3. Automatic while i < arr.Length (NO invariant!)
    Test-AllDischarged "P3A_03_while_lt_arr_length_auto_bounds" @'
module P3a03

let sumArr (arr: int array) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < arr.Length do
        acc <- acc + arr.[i]
        i <- i + 1
    acc

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 3; 4; 5 |]
    Console.writeln (Format.int (sumArr a))
    0
'@ 1 "12"

    # 4. Automatic while i < n with require (n <= arr.Length)
    Test-AllDischarged "P3A_04_while_lt_n_with_n_le_arr_length" @'
module P3a04

let fillPrefix (arr: int array) (n: int) : int =
    require (n >= 0 && n <= arr.Length)
    let mutable i = 0
    while i < n do
        arr.[i] <- i + 1
        i <- i + 1
    let mutable s = 0
    let mutable j = 0
    while j < n do
        s <- s + arr.[j]
        j <- j + 1
    s

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate 5
    Console.writeln (Format.int (fillPrefix a 4))
    0
'@ 2 "10"

    # 5. Stride-4 SIMD loop `while i + 4 <= arr.Length` discharges i..i+3 automatically
    Test-AllDischarged "P3A_05_while_stride4_simd_loop_bounds" @'
module P3a05

let sum4 (arr: int array) : int =
    let mutable s = 0
    let mutable i = 0
    while i + 4 <= arr.Length do
        s <- s + arr.[i] + arr.[i + 1] + arr.[i + 2] + arr.[i + 3]
        i <- i + 4
    while i < arr.Length do
        s <- s + arr.[i]
        i <- i + 1
    s

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 1; 2; 3; 4; 5 |]
    Console.writeln (Format.int (sum4 a))
    0
'@ 5 "15"

    # 6. Decrementing counted reverse scan `i = arr.Length - 1; while i >= 0 do ...; i <- i - 1`
    Test-AllDischarged "P3A_06_while_decrementing_reverse_scan" @'
module P3a06

let sumRev (arr: int array) : int =
    let mutable s = 0
    let mutable i = arr.Length - 1
    while i >= 0 do
        s <- s + arr.[i]
        i <- i - 1
    s

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 2; 4; 6 |]
    Console.writeln (Format.int (sumRev a))
    0
'@ 1 "12"

    # 7. Counted `for i = 0 to arr.Length - 1` discharges `arr.[i]`
    Test-AllDischarged "P3A_07_for_loop_0_to_len_minus_1" @'
module P3a07

let sumFor (arr: int array) : int =
    let mutable s = 0
    for i = 0 to arr.Length - 1 do
        s <- s + arr.[i]
    s

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 10; 20; 30 |]
    Console.writeln (Format.int (sumFor a))
    0
'@ 1 "60"

    # 8. Strided SoA AST indexing `let o = nid * 8; ast.[o + 0..7]`
    Test-AllDischarged "P3A_08_strided_soa_ast_indexing" @'
module P3a08

let readNode (ast: int array) (nid: int) : int =
    require (nid >= 0 && nid * 8 + 7 < ast.Length)
    let o = nid * 8
    ast.[o] + ast.[o + 1] + ast.[o + 2] + ast.[o + 7]

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate 16
    a.[8] <- 1
    a.[9] <- 2
    a.[10] <- 3
    a.[15] <- 4
    Console.writeln (Format.int (readNode a 1))
    0
'@ 8 "10"

    # 9. Collection length propagation (`Array.init`, `Array.map`, `Array.filter`)
    Test-AllDischarged "P3A_09_array_init_map_filter_length_propagation" @'
module P3a09

let run (n: int) : int =
    require (n >= 3)
    let a = Array.init n (fun i -> i + 1)
    let b = Array.map (fun x -> x * 2) a
    let c = Array.filter (fun x -> x > 2) b
    let mutable s = b.[0] + b.[2]
    let mutable i = 0
    while i < c.Length do
        s <- s + c.[i]
        i <- i + 1
    s

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run 3))
    0
'@ 3 "18"

    # 10. SIMD lane offset `arr.[i + lane]` inside `while i + 4 <= cnt` (`cnt <= arr.Length`, `0 <= lane < 4`)
    Test-AllDischarged "P3A_10_simd_lane_offset_in_bounds" @'
module P3a10

let pickLane (arr: int array) (cnt: int) (lane: int) : int =
    require (cnt >= 0 && cnt <= arr.Length && lane >= 0 && lane < 4)
    let mutable acc = 0
    let mutable i = 0
    while i + 4 <= cnt do
        acc <- acc + arr.[i + lane]
        i <- i + 4
    acc

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 10; 20; 30; 40; 50; 60; 70; 80 |]
    Console.writeln (Format.int (pickLane a 8 2))
    0
'@ 1 "100"

    # 11. `OB_DIV_NONZERO` from loop guard, `k + 1`, and positive `arr.Length`
    Test-AllDischarged "P3A_11_div_nonzero_and_mod_from_bounds" @'
module P3a11

let avg (arr: int array) (k: int) : int =
    require (arr.Length > 0 && k >= 0)
    let mutable s = 0
    let mutable i = 0
    while i < arr.Length do
        s <- s + arr.[i] / (k + 1)
        i <- i + 1
    (s / arr.Length) + (s % (k + 1))

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 10; 20; 30 |]
    Console.writeln (Format.int (avg a 1))
    0
'@ 4 "10"

    # 12. `OB_BITWISE_BOUNDS` (`<<<` / `>>>`) discharged for `0 <= shift < 64`
    Test-AllDischarged "P3A_12_shift_bounds_0_to_63_discharged" @'
module P3a12

let pack (x: int) (k: int) (lane: int) : int =
    require (lane >= 0 && lane < 4)
    let s1 = x <<< 3
    let s2 = s1 >>> (k &&& 63)
    let s3 = s2 <<< (lane * 8)
    s3

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (pack 8 3 1))
    0
'@ 3 "2048"

    # 13. Negative: constant index OOB on `Array.zeroCreate 8` MUST reject CCS8350
    Test-Reject "P3A_13_neg_const_index_oob_zeroCreate_reject" @'
module P3a13

let bad () : int =
    let b : int array = Array.zeroCreate 8
    b.[8]
'@ "CCS8350"

    # 14. Negative: negative constant index on `Array.zeroCreate 8` MUST reject CCS8350
    Test-Reject "P3A_14_neg_const_index_negative_reject" @'
module P3a14

let bad () : int =
    let b : int array = Array.zeroCreate 8
    b.[-1]
'@ "CCS8350"

    # 15. Negative soundness: off-by-one `while i <= arr.Length` MUST NOT discharge `arr.[i]`
    Test-MustNotDischarge "P3A_15_neg_while_off_by_one_le_length_not_discharged" @'
module P3a15

let offByOne (arr: int array) : int =
    let mutable s = 0
    let mutable i = 0
    while i <= arr.Length do
        s <- s + arr.[i]
        i <- i + 1
    s
'@ 0

    # 16. Negative soundness: decrementing loop starting at 0 (`while i < arr.Length do ...; i <- i - 1`) MUST NOT discharge
    Test-MustNotDischarge "P3A_16_neg_while_unbounded_decrement_not_discharged" @'
module P3a16

let decBad (arr: int array) : int =
    let mutable s = 0
    let mutable i = 0
    while i < arr.Length do
        s <- s + arr.[i]
        i <- i - 1
    s
'@ 0

    # 17. Negative soundness: branch resetting `i <- -5` inside while MUST NOT infer `i >= 0`
    Test-MustNotDischarge "P3A_17_neg_while_reset_negative_in_branch_not_discharged" @'
module P3a17

let resetBad (arr: int array) (flag: bool) : int =
    let mutable s = 0
    let mutable i = 0
    while i < arr.Length do
        s <- s + arr.[i]
        if flag then i <- -5 else i <- i + 1
    s
'@ 0

    # 18. Negative soundness: `while i + 4 <= arr.Length` with `arr.[i + 4]` MUST NOT discharge
    Test-MustNotDischarge "P3A_18_neg_stride4_offset4_not_discharged" @'
module P3a18

let badStride (arr: int array) : int =
    let mutable s = 0
    let mutable i = 0
    while i + 4 <= arr.Length do
        s <- s + arr.[i + 4]
        i <- i + 4
    s
'@ 0

    # 19. Negative: negative shift amount `x <<< -1` MUST reject CCS8350
    Test-Reject "P3A_19_neg_shift_negative_reject" @'
module P3a19

let badShift (x: int) : int =
    x <<< -1
'@ "CCS8350"

    # 20. Negative: shift amount `>= 64` MUST reject CCS8350
    Test-Reject "P3A_20_neg_shift_ge_64_reject" @'
module P3a20

let badShift64 (x: int) (s: int) : int =
    require (s >= 64)
    x >>> s
'@ "CCS8350"

    # 21. Negative: division by known zero MUST reject CCS8350
    Test-Reject "P3A_21_neg_div_by_zero_reject" @'
module P3a21

let badDiv (x: int) : int =
    let d = 0
    x / d
'@ "CCS8350"

    # 22. Self-hosted Composer.fidproj static obligation discharge >= 30% (0 violated)!
    $compFid = "C:\wk\ClefWorkspace\Composer\src\Composer.fidproj"
    $rComp = Run-Proc $ClefExe @("compile", $compFid, "--check-only", "--analysis")
    $cOut = $rComp.Stdout + "`n" + $rComp.Stderr
    $obC = Parse-Obligations $cOut
    $pct = if ($obC.Total -gt 0) { [Math]::Round((100.0 * $obC.Discharged) / $obC.Total, 2) } else { 0.0 }
    if ($rComp.ExitCode -eq 0 -and $obC.Found -and $obC.Violated -eq 0 -and $pct -ge 30.0) {
        $pass++
        Write-Host "[PASS] P3A_22_composer_self_host_discharge_ge_30_pct ($($obC.Discharged)/$($obC.Total) = $pct%)" -ForegroundColor Green
    } else {
        $fail++
        $failures.Add("P3A_22_composer_self_host_discharge_ge_30_pct :: rc=$($rComp.ExitCode) discharged=$($obC.Discharged)/$($obC.Total) ($pct%), violated=$($obC.Violated)")
        Write-Host "[FAIL] P3A_22_composer_self_host_discharge_ge_30_pct ($($obC.Discharged)/$($obC.Total) = $pct%)" -ForegroundColor Red
    }

    Write-Host "`nPhase 3A R2G Summary: $pass/$($pass + $fail) passed, $fail failed." -ForegroundColor $(if ($fail -eq 0) { 'Green' } else { 'Red' })
    if ($fail -gt 0) {
        $failures | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
        exit 1
    }
} finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
