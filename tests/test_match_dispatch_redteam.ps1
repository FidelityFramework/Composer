param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspExe  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_md_rt_" + [guid]::NewGuid().ToString("N"))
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

function Run-Proc([string]$Exe, [string[]]$ArgList, [string]$StdinText = $null) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    if ($null -ne $StdinText) { $psi.RedirectStandardInput = $true }
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    if ($null -ne $StdinText) {
        $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($StdinText)
        $p.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
        $p.StandardInput.Close()
    }
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(30000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Frame-Lsp([string]$Json) {
    $len = [System.Text.UTF8Encoding]::new($false).GetByteCount($Json)
    return "Content-Length: $len`r`n`r`n$Json"
}

function Run-LspSession([string]$DocUri, [string]$DocCode, [string[]]$Requests) {
    $escCode = $DocCode.Replace('\', '\\').Replace('"', '\"').Replace("`r", "").Replace("`n", '\n')
    $escUri  = $DocUri.Replace('\', '\\').Replace('"', '\"')
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append((Frame-Lsp '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"processId":1,"rootUri":null,"capabilities":{}}}'))
    [void]$sb.Append((Frame-Lsp '{"jsonrpc":"2.0","method":"initialized","params":{}}'))
    [void]$sb.Append((Frame-Lsp "{`"jsonrpc`":`"2.0`",`"method`":`"textDocument/didOpen`",`"params`":{`"textDocument`":{`"uri`":`"$escUri`",`"languageId`":`"clef`",`"version`":1,`"text`":`"$escCode`"}}}"))
    foreach ($req in $Requests) { [void]$sb.Append((Frame-Lsp $req)) }
    [void]$sb.Append((Frame-Lsp '{"jsonrpc":"2.0","id":999,"method":"shutdown","params":null}'))
    [void]$sb.Append((Frame-Lsp '{"jsonrpc":"2.0","method":"exit","params":null}'))
    $res = Run-Proc $LspExe @() $sb.ToString()
    $msgs = @{}
    $raw = $res.Stdout
    $idx = 0
    while ($idx -lt $raw.Length) {
        $hdr = $raw.IndexOf("Content-Length:", $idx)
        if ($hdr -lt 0) { break }
        $sep = $raw.IndexOf("`r`n`r`n", $hdr)
        if ($sep -lt 0) { break }
        $clen = [int]$raw.Substring($hdr + 15, $sep - ($hdr + 15)).Trim()
        $bodyStart = $sep + 4
        $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($raw.Substring($bodyStart))
        if ($bytes.Length -lt $clen) { break }
        $json = [System.Text.UTF8Encoding]::new($false).GetString($bytes, 0, $clen)
        $idx = $bodyStart + $json.Length
        if ($json -match '"id"\s*:\s*(\d+)') { $msgs[[int]$Matches[1]] = $json }
    }
    return $msgs
}

function Extract-FnIr([string]$IrText, [string]$FnName) {
    $pat = "(?ms)func\.func\s+@(?:clef_)?" + [regex]::Escape($FnName) + "\b.*?\n  \}"
    if ($IrText -match $pat) { return $Matches[0] }
    return ""
}

function Test-NativeIr([string]$Name, [string]$Code, [string]$ExpectedOut, [scriptblock]$IrCheck = $null) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $irFile  = Join-Path $tmp "$Name.mlir"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $rIr = Run-Proc $ClefExe @("compile", $srcFile, "--emit-ir", "-o", $irFile)
    if ($rIr.ExitCode -ne 0) { Assert-Check $Name $false "emit-ir failed: $($rIr.Stderr)"; return }
    $irText = [System.IO.File]::ReadAllText($irFile)
    if ($irText -match "unrealized_conversion_cast") { Assert-Check $Name $false "unrealized_conversion_cast found"; return }
    if ($null -ne $IrCheck) {
        $err = & $IrCheck $irText
        if ($err) { Assert-Check $Name $false "IR check: $err"; return }
    }
    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) { Assert-Check $Name $false "compile failed: $($rBin.Stderr)"; return }
    $rRun = Run-Proc $exeFile @()
    $actual = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $actual -ne $ExpectedOut) {
        Assert-Check $Name $false "run rc=$($rRun.ExitCode) expected='$ExpectedOut' got='$actual'"
        return
    }
    Assert-Check $Name $true ""
}

function Test-Check([string]$Name, [string]$Code, [bool]$ShouldPass, [string]$DiagRegex = "") {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    $txt = "$($r.Stdout)`n$($r.Stderr)"
    if ($ShouldPass) {
        Assert-Check $Name ($r.ExitCode -eq 0) "expected PASS got rc=$($r.ExitCode): $txt"
    } else {
        $ok = ($r.ExitCode -ne 0) -and (-not $DiagRegex -or $txt -match $DiagRegex)
        Assert-Check $Name $ok "expected FAIL ($DiagRegex) got rc=$($r.ExitCode): $txt"
    }
}

function Test-CpuJsir([string]$Name, [string]$Code, [string]$ExpectedOut) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $mjsFile = Join-Path $tmp "$Name.mjs"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) { Assert-Check $Name $false "native compile failed: $($rBin.Stderr)"; return }
    $rRun = Run-Proc $exeFile @()
    if ($rRun.ExitCode -ne 0 -or $rRun.Stdout.Trim() -ne $ExpectedOut) {
        Assert-Check $Name $false "cpu mismatch expected='$ExpectedOut' got='$($rRun.Stdout.Trim())'"
        return
    }
    $rJs = Run-Proc $ClefExe @("compile", $srcFile, "--target", "jsir", "-o", $mjsFile)
    if ($rJs.ExitCode -ne 0) { Assert-Check $Name $false "jsir compile failed: $($rJs.Stderr)"; return }
    $rNode = Run-Proc "node" @($mjsFile)
    if ($rNode.ExitCode -ne 0 -or $rNode.Stdout.Trim() -ne $ExpectedOut) {
        Assert-Check $Name $false "jsir mismatch expected='$ExpectedOut' got='$($rNode.Stdout.Trim())' err=$($rNode.Stderr)"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # RT_01: Exact span 63 (bitmask) vs span 64 (simd4) boundary + extreme Int64 values
    Test-NativeIr "RT_01_Span63VsSpan64Boundary" @'
module Rt01
let span63 (k: int) : int =
    match k with
    | -30 | 0 | 33 -> 1
    | _ -> 0
let span64 (k: int) : int =
    match k with
    | -30 | 0 | 34 -> 1
    | _ -> 0
[<EntryPoint>]
let main (_: string array) : int =
    let mn = (-9223372036854775807) - 1
    let mx = 9223372036854775807
    let a = span63 (-30) + span63 0 * 2 + span63 33 * 4 + span63 (-31) * 8 + span63 34 * 16 + span63 mn * 32 + span63 mx * 64
    let b = span64 (-30) + span64 0 * 2 + span64 34 * 4 + span64 (-31) * 8 + span64 33 * 16 + span64 mn * 32 + span64 mx * 64
    Console.writeln (Format.int (a * 100 + b))
    0
'@ "707" {
        param($ir)
        $f63 = Extract-FnIr $ir "span63"
        $f64 = Extract-FnIr $ir "span64"
        if ($f63 -notmatch "arith\.shrui") { return "span63 did not use DP_BITMASK_O1" }
        if ($f64 -notmatch "vector<4xi64>") { return "span64 did not use DP_SIMD4_EQ" }
        return $null
    }

    # RT_02: 3-leaf & 5-leaf DP_SIMD4_EQ idempotent lane padding (0, -1, Min, Max MUST NOT false-match!)
    Test-NativeIr "RT_02_Simd4OddLeafCountNoFalseMatch" @'
module Rt02
let simd5 (k: int) : int =
    match k with
    | 11 | 200 | 3000 | 40000 | 500000 -> 1
    | _ -> 0
[<EntryPoint>]
let main (_: string array) : int =
    let mn = (-9223372036854775807) - 1
    let mx = 9223372036854775807
    let hits = simd5 11 + simd5 200 * 2 + simd5 3000 * 4 + simd5 40000 * 8 + simd5 500000 * 16
    let miss = simd5 0 + simd5 (-1) + simd5 mn + simd5 mx + simd5 12
    Console.writeln (Format.int (hits * 10 + miss))
    0
'@ "310" {
        param($ir)
        $fn = Extract-FnIr $ir "simd5"
        $cnt = ([regex]::Matches($fn, "vector<4xi64>")).Count
        if ($cnt -lt 2) { return "expected >=2 vector<4xi64> chunks for 5-leaf OR, got $cnt" }
        return $null
    }

    # RT_03: Bit 63 set in 64-bit bitmask (mask is Int64.MinValue ||| 1)
    Test-NativeIr "RT_03_BitmaskBit63SignedMinValue" @'
module Rt03
let edge63 (k: int) : int =
    match k with
    | 0 | 63 -> 1
    | _ -> 0
[<EntryPoint>]
let main (_: string array) : int =
    let r = edge63 0 + edge63 63 * 2 + edge63 64 * 4 + edge63 (-1) * 8 + edge63 62 * 16 + edge63 1 * 32
    Console.writeln (Format.int r)
    0
'@ "3" {
        param($ir)
        $fn = Extract-FnIr $ir "edge63"
        if ($fn -notmatch "arith\.shrui") { return "expected bitmask for 0 | 63" }
        return $null
    }

    # RT_04: Duplicate / overlapping tags across arms (first-arm-wins in direct switch, arm-LUT switch, and LUT!)
    Test-NativeIr "RT_04_DuplicateOverlappingTagsFirstArmWins" @'
module Rt04
let dupDirect (k: int) (x: int) : int =
    match k with
    | 1 -> x + 10
    | 2 -> x + 20
    | 2 -> x + 999
    | 3 -> x + 30
    | _ -> x + 40
let dupOrArmLut (k: int) (x: int) : int =
    match k with
    | 1 | 2 -> x + 10
    | 2 | 3 -> x + 20
    | _ -> x + 30
let dupConstLut (k: int) : int =
    match k with
    | 1 | 2 -> 10
    | 2 | 3 -> 20
    | _ -> 30
[<EntryPoint>]
let main (_: string array) : int =
    let r = dupDirect 2 1 + dupOrArmLut 2 1 + dupOrArmLut 3 1 + dupConstLut 2 + dupConstLut 3
    Console.writeln (Format.int r)
    0
'@ "83"

    # RT_05: Dense multi-OR match with computed arm bodies -> arm-index LUT + scf.index_switch, ZERO body duplication!
    Test-NativeIr "RT_05_MultiOrArmIndexLutZeroDuplication" @'
module Rt05
let helper (x: int) : int =
    let mutable acc = 1
    let mutable i = 0
    while i < 7 do
        acc <- acc + x
        i <- i + 1
    acc
let multiOr (k: int) (x: int) : int =
    match k with
    | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 -> helper x + 10
    | 10 | 12 | 14 | 16 -> helper x + 20
    | 20 | 25 | 30 -> helper x + 30
    | _ -> helper x + 40
[<EntryPoint>]
let main (_: string array) : int =
    let s = multiOr 5 2 + multiOr 14 2 + multiOr 25 2 + multiOr 99 2
    Console.writeln (Format.int s)
    0
'@ "160" {
        param($ir)
        $fn = Extract-FnIr $ir "multiOr"
        if ($fn -notmatch "memref\.get_global @__phg_lut_") { return "expected arm-index LUT load in @multiOr" }
        if ($fn -notmatch "scf\.index_switch") { return "expected scf.index_switch in @multiOr" }
        if ($fn -match "memref\.alloca") { return "forbidden memref.alloca in @multiOr" }
        $calls = ([regex]::Matches($fn, "func\.call @(?:clef_)?helper\b")).Count
        if ($calls -ne 4) { return "expected helper called once per arm (4 total, zero body duplication), got $calls" }
        return $null
    }

    # RT_06: Large 64-bit tags (> Int32.MaxValue) MUST NOT alias via 32-bit index_cast truncation!
    Test-NativeIr "RT_06_Large64BitTagsNoTruncation" @'
module Rt06
let bigTag (k: int) : int =
    match k with
    | 5000000000 -> 100
    | 705032704 -> 200
    | 0 -> 300
    | _ -> 400
[<EntryPoint>]
let main (_: string array) : int =
    let r = bigTag 5000000000 + bigTag 705032704 + bigTag 0 + bigTag 4294967296
    Console.writeln (Format.int r)
    0
'@ "1000"

    # RT_07: Unit-returning & value-returning 32-arm dense switch + JSIR parity
    Test-CpuJsir "RT_07_UnitAndValueDenseSwitchParity" @'
module Rt07
let sideEffectSwitch (k: int) (acc: int array) : unit =
    match k with
    | 0 -> acc.[0] <- acc.[0] + 1
    | 1 -> acc.[0] <- acc.[0] + 2
    | 2 -> acc.[0] <- acc.[0] + 4
    | 3 -> acc.[0] <- acc.[0] + 8
    | 4 -> acc.[0] <- acc.[0] + 16
    | _ -> acc.[0] <- acc.[0] + 32
[<EntryPoint>]
let main (_: string array) : int =
    let acc : int array = Array.zeroCreate 1
    sideEffectSwitch 0 acc
    sideEffectSwitch 2 acc
    sideEffectSwitch 4 acc
    sideEffectSwitch 99 acc
    Console.writeln (Format.int acc.[0])
    0
'@ "53"

    # RT_08: Guarded arm ordering & call count parity on BOTH CPU and JSIR
    Test-CpuJsir "RT_08_GuardedArmOrderCpuVsJsir" @'
module Rt08
let tick (c: int array) (cond: bool) : bool =
    c.[0] <- c.[0] + 1
    cond
let evalG (c: int array) (k: int) (v: int) : int =
    match k with
    | 1 when tick c (v > 10) -> 100
    | 1 -> 200
    | 2 | 3 when tick c (v = 5) -> 300
    | 2 | 3 -> 400
    | _ -> 500
[<EntryPoint>]
let main (_: string array) : int =
    let c : int array = Array.zeroCreate 1
    let s = evalG c 1 5 + evalG c 1 20 + evalG c 3 5 + evalG c 2 9 + evalG c 9 5
    Console.writeln (Format.int (s * 10 + c.[0]))
    0
'@ "15004"

    # RT_09: T4 Trace.ensureSameBranches on secret-dependent match MUST reject (CCS8482!)
    Test-Check "RT_09_T4SecretMatchStillRejected" @'
module Rt09
let leaky (sec: int) : int =
    match sec with
    | 1 | 5 | 20 -> 10
    | _ -> 20
prove p_leaky (s1: int) (s2: int) =
    Trace.ensureSameBranches (Trace.of (leaky s1), Trace.of (leaky s2))
[<EntryPoint>]
let main (_: string array) : int = leaky 0
'@ $false "CCS8482"

    # RT_10: T4 branchless region + public DP_BITMASK_O1 emits 0 arith.select
    Test-NativeIr "RT_10_T4PublicBitmaskZeroSelect" @'
module Rt10
let ctOp (sec: int) (pub: int) : int =
    let mask =
        match pub with
        | 1 | 5 | 20 -> 1
        | _ -> 0
    sec ^^^ mask
prove p_ct (s1: int) (s2: int) (pub: int) =
    Trace.ensureSameBranches (Trace.of (ctOp s1 pub), Trace.of (ctOp s2 pub))
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (ctOp 7 5 * 10 + ctOp 7 2))
    0
'@ "67" {
        param($ir)
        $fn = Extract-FnIr $ir "ctOp"
        if ($fn -notmatch "arith\.shrui") { return "expected DP_BITMASK_O1 in @ctOp" }
        if ($fn -match "arith\.select") { return "forbidden arith.select in T4 @ctOp" }
        return $null
    }

    # RT_11: ProofKernel soundness: | 0 | 1 -> prove (x <> 0) MUST FAIL!
    Test-Check "RT_11_ProofKernelOrContainingZeroMustFail" @'
module Rt11
let badDiv (x: int) : int =
    match x with
    | 0 | 1 ->
        prove (x <> 0)
        100 / x
    | _ -> 0
[<EntryPoint>]
let main (_: string array) : int = badDiv 1
'@ $false "CCS848[23]"

    # RT_12: ProofKernel soundness: guarded | 0 when flag > 0 -> ... MUST NOT negate x <> 0 into arm 1!
    Test-Check "RT_12_ProofKernelGuardedPriorArmNotNegated" @'
module Rt12
let badGuarded (x: int) (flag: int) : int =
    match x with
    | 0 when flag > 0 -> 0
    | n ->
        prove (x <> 0)
        100 / x
[<EntryPoint>]
let main (_: string array) : int = badGuarded 1 1
'@ $false "CCS8483"

    # RT_13: ProofKernel soundness: OR containing wildcard MUST fail closed (NOT narrow x = 1!)
    Test-Check "RT_13_ProofKernelOrWithWildcardFailClosed" @'
module Rt13
let badWildOr (x: int) : int =
    match x with
    | 1 | _ ->
        prove (x = 1)
        x
[<EntryPoint>]
let main (_: string array) : int = badWildOr 1
'@ $false "CCS8483"

    # RT_14: ProofKernel positive: unguarded OR-arm negated + bound var `n` inherits `n <> 0`!
    Test-Check "RT_14_ProofKernelOrNegationAndBoundVarAlias" @'
module Rt14
let okDiv (x: int) : int =
    match x with
    | 0 | 5 -> 0
    | n ->
        prove (n <> 0 && x <> 5)
        100 / n
[<EntryPoint>]
let main (_: string array) : int = okDiv 4 - 25
'@ $true

    # RT_15: [<Literal>] bool pattern on CPU + JSIR
    Test-CpuJsir "RT_15_LiteralBoolPatternCpuVsJsir" @'
module Rt15
let [<Literal>] YES = true
let [<Literal>] NO = false
let toInt (b: bool) : int =
    match b with
    | YES -> 42
    | NO -> 7
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (toInt true * 100 + toInt false))
    0
'@ "4207"

    # RT_16: clef-lsp PN_SELW bit-8 isUnsigned non-corruption check
    $rt16Code = @'
module Rt16
let f (k: int) : int =
    require (k >= 0 && k <= 200)
    match k with
    | 1 | 2 | 5 -> 10
    | _ -> 20
[<EntryPoint>]
let main (_: string array) : int = f 2 - 10
'@
    $rt16Uri = "file:///C:/tmp/rt16.clef"
    $rt16Msgs = Run-LspSession $rt16Uri $rt16Code @(
        "{`"jsonrpc`":`"2.0`",`"id`":20,`"method`":`"textDocument/inlayHint`",`"params`":{`"textDocument`":{`"uri`":`"$rt16Uri`"},`"range`":{`"start`":{`"line`":0,`"character`":0},`"end`":{`"line`":10,`"character`":0}}}}"
    )
    Assert-Check "RT_16_LspUnsignedBit8PreservedWithDispatch" ($rt16Msgs[20] -match ': u8 \[0\.\.200\]' -and $rt16Msgs[20] -match 'O\(1\) bitmask') "got: $($rt16Msgs[20])"

    # RT_17: clef-lsp codeAction emits catch-all quick-fix on non-exhaustive match
    $rt17Code = @'
module Rt17
let partialMatch (k: int) : int =
    match k with
    | 1 -> 10
    | 2 -> 20
[<EntryPoint>]
let main (_: string array) : int = partialMatch 1 - 10
'@
    $rt17Uri = "file:///C:/tmp/rt17.clef"
    $rt17Msgs = Run-LspSession $rt17Uri $rt17Code @(
        "{`"jsonrpc`":`"2.0`",`"id`":21,`"method`":`"textDocument/codeAction`",`"params`":{`"textDocument`":{`"uri`":`"$rt17Uri`"},`"range`":{`"start`":{`"line`":2,`"character`":4},`"end`":{`"line`":2,`"character`":10}},`"context`":{`"diagnostics`":[]}}}"
    )
    Assert-Check "RT_17_LspCodeActionNonExhaustiveQuickFix" ($rt17Msgs[21] -match 'catch-all' -and $rt17Msgs[21] -match 'zero-alloca') "got: $($rt17Msgs[21])"

    # RT_18: Self-hosted TypeChecker tcAstTok dogfood emits arm-index LUT + scf.index_switch!
    $irComp = Join-Path $tmp "composer_dogfood.mlir"
    $rDog = Run-Proc $ClefExe @("compile", "C:\wk\ClefWorkspace\Composer\src\Composer.fidproj", "--emit-ir", "-o", $irComp)
    if ($rDog.ExitCode -ne 0) {
        Assert-Check "RT_18_SelfHostDogfoodTcAstTok" $false "Composer emit-ir failed: $($rDog.Stderr)"
    } else {
        $compIr = [System.IO.File]::ReadAllText($irComp)
        $fnTc = Extract-FnIr $compIr "tcAstTok"
        $okDog = ($fnTc -match "memref\.get_global @__phg_lut_") -and ($fnTc -match "scf\.index_switch") -and ($fnTc -notmatch "memref\.alloca")
        Assert-Check "RT_18_SelfHostDogfoodTcAstTok" $okDog "tcAstTok IR missing arm-LUT/index_switch or has alloca"
    }

} finally {
    Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "MatchDispatch Red-Team Summary: $passed passed, $failed failed (total $($passed + $failed))"
if ($failed -gt 0) { exit 1 } else { exit 0 }
