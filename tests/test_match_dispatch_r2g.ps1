param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspExe  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_md_r2g_" + [guid]::NewGuid().ToString("N"))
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
    foreach ($req in $Requests) {
        [void]$sb.Append((Frame-Lsp $req))
    }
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
        $lenStr = $raw.Substring($hdr + 15, $sep - ($hdr + 15)).Trim()
        $clen = [int]$lenStr
        $bodyStart = $sep + 4
        # Extract by UTF-8 byte count safely
        $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($raw.Substring($bodyStart))
        if ($bytes.Length -lt $clen) { break }
        $json = [System.Text.UTF8Encoding]::new($false).GetString($bytes, 0, $clen)
        $idx = $bodyStart + $json.Length
        if ($json -match '"id"\s*:\s*(\d+)') {
            $msgs[[int]$Matches[1]] = $json
        }
    }
    return $msgs
}

function Extract-FnIr([string]$IrText, [string]$FnName) {
    $pat = "(?ms)func\.func\s+@(?:clef_)?" + [regex]::Escape($FnName) + "\b.*?\n  \}"
    if ($IrText -match $pat) { return $Matches[0] }
    return ""
}

function Test-NativeAndIr([string]$Name, [string]$Code, [string]$ExpectedOut, [scriptblock]$IrCheck = $null) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $irFile  = Join-Path $tmp "$Name.mlir"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))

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
    $irText = [System.IO.File]::ReadAllText($irFile)
    if ($irText -match "unrealized_conversion_cast") {
        Assert-Check $Name $false "forbidden unrealized_conversion_cast in MLIR"
        return
    }
    if ($null -ne $IrCheck) {
        $err = & $IrCheck $irText
        if ($err) {
            Assert-Check $Name $false "IR check failed: $err"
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

function Test-CheckOnly([string]$Name, [string]$Code, [bool]$ShouldPass, [string]$ExpectedDiagRegex = "") {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    $combined = "$($rAn.Stdout)`n$($rAn.Stderr)"
    if ($ShouldPass) {
        if ($rAn.ExitCode -ne 0) {
            Assert-Check $Name $false "expected PASS but got rc=$($rAn.ExitCode): $combined"
        } else {
            Assert-Check $Name $true ""
        }
    } else {
        if ($rAn.ExitCode -eq 0) {
            Assert-Check $Name $false "expected FAIL ($ExpectedDiagRegex) but passed!"
        } elseif ($ExpectedDiagRegex -and ($combined -notmatch $ExpectedDiagRegex)) {
            Assert-Check $Name $false "failed with wrong diagnostic (expected /$ExpectedDiagRegex/): $combined"
        } else {
            Assert-Check $Name $true ""
        }
    }
}

function Test-CpuVsJsir([string]$Name, [string]$Code, [string]$ExpectedOut) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $mjsFile = Join-Path $tmp "$Name.mjs"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))

    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) { Assert-Check $Name $false "native compile failed: $($rBin.Stderr)"; return }
    $rRun = Run-Proc $exeFile @()
    $cpuOut = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $cpuOut -ne $ExpectedOut) {
        Assert-Check $Name $false "native output mismatch expected='$ExpectedOut' got='$cpuOut'"
        return
    }

    $moduleFile = Join-Path $tmp "$Name.module.clef"
    Set-Content -LiteralPath $moduleFile -NoNewline -Value $Code.Replace('[<EntryPoint>]', '')
    $rJs = Run-Proc $ClefExe @("compile", $moduleFile, "--target", "jsir", "-o", $mjsFile)
    if ($rJs.ExitCode -ne 0 -or -not (Test-Path $mjsFile)) {
        Assert-Check $Name $false "jsir compile failed (rc=$($rJs.ExitCode)): $($rJs.Stderr)"
        return
    }
    $rNode = Run-Proc "node" @("--input-type=module", "-e", 'import {pathToFileURL} from "node:url"; const m = await import(pathToFileURL(process.argv[1])); process.exitCode = m.main([]);', $mjsFile)
    $jsOut = $rNode.Stdout.Trim()
    if ($rNode.ExitCode -ne 0 -or $jsOut -ne $ExpectedOut) {
        Assert-Check $Name $false "jsir run rc=$($rNode.ExitCode) expected='$ExpectedOut' got='$jsOut' err=$($rNode.Stderr)"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # =========================================================================
    # MD_01..MD_03: literal pattern matching, OR-group, & precedence
    # =========================================================================
    Test-NativeAndIr "MD_01_LiteralPatternMatch" @'
module Md01
let literal NK_A = 10
let literal NK_B = 20
let literal NK_C = 30
let classify (k: int) : int =
    match k with
    | NK_A -> 1
    | NK_B -> 2
    | NK_C -> 3
    | _ -> 99
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (classify 10 * 1000 + classify 20 * 100 + classify 30 * 10 + classify 7))
    0
'@ "1329"

    Test-NativeAndIr "MD_02_LiteralOrGroup" @'
module Md02
let literal NK_A = 3
let literal NK_B = 7
let literal NK_C = 19
let literal NK_D = 42
let isHot (k: int) : int =
    match k with
    | NK_A | NK_B | NK_C | NK_D -> 1
    | _ -> 0
[<EntryPoint>]
let main (_: string array) : int =
    let s = isHot 3 + isHot 7 * 10 + isHot 19 * 100 + isHot 42 * 1000 + isHot 5 * 10000
    Console.writeln (Format.int s)
    0
'@ "1111"

    Test-NativeAndIr "MD_03_LiteralPrecedenceVsDuAndVar" @'
module Md03
let literal TAG_RED = 77
type Color =
    | Green
    | Blue
let testDu (c: Color) : int =
    match c with
    | Green -> 11
    | Blue -> 22
let testIntLit (x: int) : int =
    match x with
    | TAG_RED -> 33
    | other -> other + 1
let testNoCrossMatch (c: Color) : int =
    match c with
    | TAG_RED -> 5
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (testDu Green * 10000 + testDu Blue * 100 + testIntLit 77 + testIntLit 5 + testNoCrossMatch Blue))
    0
'@ "112244"

    # =========================================================================
    # MD_04..MD_05: Bounded | OR-group -> O(1) T4-safe bitmask (0 scf.if, 0 arith.select)
    # =========================================================================
    Test-NativeAndIr "MD_04_BitmaskO1IrShape" @'
module Md04
let inGroup (k: int) : int =
    match k with
    | 2 | 5 | 17 | 31 | 60 -> 1
    | _ -> 0
[<EntryPoint>]
let main (_: string array) : int =
    let r = inGroup 2 + inGroup 5 * 2 + inGroup 17 * 4 + inGroup 31 * 8 + inGroup 60 * 16 + inGroup 0 * 32 + inGroup 61 * 64 + inGroup (-1) * 128
    Console.writeln (Format.int r)
    0
'@ "31" {
        param($ir)
        $fn = Extract-FnIr $ir "inGroup"
        if (-not $fn) { return "missing @inGroup" }
        if ($fn -notmatch "arith\.shrui") { return "expected arith.shrui bitmask test in @inGroup" }
        if ($fn -match "arith\.select.*%.*%.*%.*i64") { return "forbidden i64 arith.select shift clamp in T4-safe bitmask" }
        $ifCount = ([regex]::Matches($fn, "scf\.if")).Count
        if ($ifCount -gt 1) { return "expected <=1 scf.if in @inGroup (0 inside pattern test), got $ifCount" }
        return $null
    }

    Test-NativeAndIr "MD_05_BitmaskNegativeAndExtremeEdges" @'
module Md05
let inNegSpan (k: int) : int =
    match k with
    | -30 | 0 | 33 -> 1
    | _ -> 0
[<EntryPoint>]
let main (_: string array) : int =
    let minI64 = (-9223372036854775807) - 1
    let maxI64 = 9223372036854775807
    let r = inNegSpan (-30) + inNegSpan 0 * 2 + inNegSpan 33 * 4 + inNegSpan (-31) * 8 + inNegSpan 34 * 16 + inNegSpan minI64 * 32 + inNegSpan maxI64 * 64
    Console.writeln (Format.int r)
    0
'@ "7" {
        param($ir)
        $fn = Extract-FnIr $ir "inNegSpan"
        if (-not $fn) { return "missing @inNegSpan" }
        if ($fn -notmatch "arith\.shrui") { return "expected arith.shrui in @inNegSpan" }
        if ($fn -notmatch "arith\.andi") { return "expected arith.andi safe shift mask in @inNegSpan" }
        return $null
    }

    # =========================================================================
    # MD_06: Sparse | OR-group -> vector<4xi64> parallel compare (0 scf.if per alt)
    # =========================================================================
    Test-NativeAndIr "MD_06_Simd4SparseOrPattern" @'
module Md06
let sparse4 (k: int) : int =
    match k with
    | 10 | 500 | 4096 | 99999 -> 1
    | _ -> 0
let sparse3 (k: int) : int =
    match k with
    | 10 | 500 | 4096 -> 1
    | _ -> 0
[<EntryPoint>]
let main (_: string array) : int =
    let a = sparse4 10 + sparse4 500 * 2 + sparse4 4096 * 4 + sparse4 99999 * 8 + sparse4 0 * 16 + sparse4 501 * 32
    let b = sparse3 10 + sparse3 500 * 2 + sparse3 4096 * 4 + sparse3 0 * 8 + sparse3 (-1) * 16
    Console.writeln (Format.int (a * 100 + b))
    0
'@ "1507" {
        param($ir)
        $fn = Extract-FnIr $ir "sparse4"
        if (-not $fn) { return "missing @sparse4" }
        if ($fn -notmatch "vector<4xi64>") { return "expected vector<4xi64> parallel compare in @sparse4" }
        if ($fn -notmatch "vector\.broadcast") { return "expected vector.broadcast in @sparse4" }
        $ifCount = ([regex]::Matches($fn, "scf\.if")).Count
        if ($ifCount -gt 1) { return "expected <=1 scf.if in @sparse4, got $ifCount" }
        return $null
    }

    # =========================================================================
    # MD_07..MD_08: Dense 24-arm int match & 6-case DU match -> scf.index_switch, 0 alloca
    # =========================================================================
    Test-NativeAndIr "MD_07_Dense24ArmIndexSwitch" @'
module Md07
let dispatch24 (k: int) (x: int) : int =
    match k with
    | 0 -> x + 1
    | 1 -> x + 2
    | 2 -> x + 3
    | 3 -> x + 4
    | 4 -> x + 5
    | 5 -> x + 6
    | 6 -> x + 7
    | 7 -> x + 8
    | 8 -> x + 9
    | 9 -> x + 10
    | 10 -> x + 11
    | 11 -> x + 12
    | 12 -> x + 13
    | 13 -> x + 14
    | 14 -> x + 15
    | 15 -> x + 16
    | 16 -> x + 17
    | 17 -> x + 18
    | 18 -> x + 19
    | 19 -> x + 20
    | 20 -> x + 21
    | 21 -> x + 22
    | 22 -> x + 23
    | 23 -> x + 24
    | _ -> x - 1
[<EntryPoint>]
let main (_: string array) : int =
    let s = dispatch24 0 10 + dispatch24 17 10 + dispatch24 23 10 + dispatch24 99 10
    Console.writeln (Format.int s)
    0
'@ "82" {
        param($ir)
        $fn = Extract-FnIr $ir "dispatch24"
        if (-not $fn) { return "missing @dispatch24" }
        if ($fn -notmatch "scf\.index_switch") { return "expected scf.index_switch in @dispatch24" }
        if ($fn -match "memref\.alloca") { return "forbidden memref.alloca in @dispatch24" }
        return $null
    }

    Test-NativeAndIr "MD_08_SixCaseDuIndexSwitch" @'
module Md08
type Shape =
    | Dot
    | Line of int
    | Rect of int * int
    | Tri of int
    | Circle of int
    | Ring of int * int
let score (s: Shape) : int =
    match s with
    | Dot -> 1
    | Line a -> a + 2
    | Rect (w, h) -> w * h
    | Tri b -> b * 3
    | Circle r -> r * r
    | Ring (a, b) -> a + b
[<EntryPoint>]
let main (_: string array) : int =
    let tot = score Dot + score (Line 5) + score (Rect (3, 4)) + score (Tri 2) + score (Circle 4) + score (Ring (7, 8))
    Console.writeln (Format.int tot)
    0
'@ "57" {
        param($ir)
        $fn = Extract-FnIr $ir "score"
        if (-not $fn) { return "missing @score" }
        if ($fn -notmatch "scf\.index_switch") { return "expected scf.index_switch in @score" }
        if ($fn -match "memref\.alloca") { return "forbidden memref.alloca in @score" }
        return $null
    }

    # =========================================================================
    # MD_09..MD_10: Pure constant LUT O(1) & guarded when-fallback ordering
    # =========================================================================
    Test-NativeAndIr "MD_09_PureConstLutO1" @'
module Md09
let costOf (k: int) : int =
    match k with
    | 1 -> 10
    | 2 -> 25
    | 3 -> 40
    | 4 -> 55
    | 5 -> 70
    | 6 -> 85
    | _ -> -1
[<EntryPoint>]
let main (_: string array) : int =
    let s = costOf 1 + costOf 3 + costOf 6 + costOf 0 + costOf 99
    Console.writeln (Format.int s)
    0
'@ "133" {
        param($ir)
        $fn = Extract-FnIr $ir "costOf"
        if (-not $fn) { return "missing @costOf" }
        if ($fn -notmatch "memref\.get_global @__phg_lut_") { return "expected @__phg_lut_ O(1) LUT load in @costOf" }
        if ($fn -match "memref\.alloca") { return "forbidden memref.alloca in @costOf" }
        return $null
    }

    Test-NativeAndIr "MD_10_WhenGuardShortCircuitOrder" @'
module Md10
let bump (calls: int array) (v: int) : bool =
    calls.[0] <- calls.[0] + 1
    v > 10
let evalGuarded (calls: int array) (k: int) (v: int) : int =
    match k with
    | 1 when bump calls v -> 100
    | 1 -> 200
    | 2 when bump calls v -> 300
    | _ -> 400
[<EntryPoint>]
let main (_: string array) : int =
    let calls : int array = Array.zeroCreate 1
    let r1 = evalGuarded calls 1 5
    let r2 = evalGuarded calls 1 20
    let r3 = evalGuarded calls 3 99
    Console.writeln (Format.int (r1 + r2 + r3 + calls.[0]))
    0
'@ "702"

    # =========================================================================
    # MD_11..MD_13: ProofKernel NK_MATCH parity (positive + exact negative CCS8482)
    # =========================================================================
    Test-CheckOnly "MD_11_ProofKernelLiteralAndOrEnsure" @'
module Md11
let literal TAG_A = 4
let literal TAG_B = 8
let f (x: int) : int =
    ensure fun r -> r >= 4 && r <= 8
    match x with
    | TAG_A | TAG_B -> x
    | _ -> 5
[<EntryPoint>]
let main (_: string array) : int =
    f 4 - 4
'@ $true

    Test-CheckOnly "MD_12_ProofKernelNegatedPriorArmDivZero" @'
module Md12
let safeDiv (x: int) : int =
    match x with
    | 0 -> 0
    | n ->
        prove (x <> 0)
        100 / x
[<EntryPoint>]
let main (_: string array) : int =
    safeDiv 5 - 20
'@ $true

    Test-CheckOnly "MD_13_ProofKernelRefuteFalseMatchArm" @'
module Md13
let literal TAG_FIVE = 5
let bad (x: int) : int =
    match x with
    | TAG_FIVE ->
        prove (x = 0)
        0
    | _ -> 1
[<EntryPoint>]
let main (_: string array) : int =
    bad 5
'@ $false "CCS8482"

    # =========================================================================
    # MD_14..MD_15: JSIR parity (literal, NK_PAT_OR, guarded arms)
    # =========================================================================
    Test-CpuVsJsir "MD_14_JsirLiteralAndOrParity" @'
module Md14
let literal K1 = 3
let literal K2 = 9
let literal K3 = 27
let classify (x: int) : int =
    match x with
    | K1 | K2 -> 10
    | K3 -> 20
    | _ -> 30
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (classify 3 + classify 9 * 10 + classify 27 * 100 + classify 5 * 1000))
    0
'@ "32110"

    Test-CpuVsJsir "MD_15_JsirGuardedMatchParity" @'
module Md15
let literal TAG = 7
let evalCheck (x: int) (flag: int) : int =
    match x with
    | TAG when flag > 0 -> 100
    | TAG -> 200
    | 1 | 2 when flag > 0 -> 300
    | 1 | 2 -> 400
    | _ -> 500
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (evalCheck 7 1 + evalCheck 7 0 + evalCheck 2 1 + evalCheck 1 0 + evalCheck 9 1))
    0
'@ "1500"

    # =========================================================================
    # MD_16..MD_20: clef-lsp design-time diagnostics
    # =========================================================================
    $lspCode = @'
module MdLsp
let classify (k: int) (flag: int) : int =
    require (k >= 0 && k <= 200)
    let r =
        match k with
        | 1 | 2 | 5 -> 10
        | _ -> 20
    let mutable acc = 0
    let mutable i = 0
    while i < 4 do
        let g =
            match k with
            | 1 when flag > 0 -> 1
            | _ -> 2
        acc <- acc + g
        i <- i + 1
    r + acc
[<EntryPoint>]
let main (_: string array) : int =
    classify 2 1 - 18
'@
    $lspUri = "file:///C:/tmp/md_lsp_test.clef"
    $escLspUri = $lspUri
    $lspMsgs = Run-LspSession $lspUri $lspCode @(
        "{`"jsonrpc`":`"2.0`",`"id`":10,`"method`":`"clef/hypergraph`",`"params`":{`"textDocument`":{`"uri`":`"$escLspUri`"}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":11,`"method`":`"textDocument/hover`",`"params`":{`"textDocument`":{`"uri`":`"$escLspUri`"},`"position`":{`"line`":4,`"character`":9}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":12,`"method`":`"textDocument/hover`",`"params`":{`"textDocument`":{`"uri`":`"$escLspUri`"},`"position`":{`"line`":9,`"character`":5}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":13,`"method`":`"textDocument/inlayHint`",`"params`":{`"textDocument`":{`"uri`":`"$escLspUri`"},`"range`":{`"start`":{`"line`":0,`"character`":0},`"end`":{`"line`":20,`"character`":0}}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":14,`"method`":`"clef/gutter`",`"params`":{`"textDocument`":{`"uri`":`"$escLspUri`"}}}"
    )

    # MD_17: clef/hypergraph stats include dispatch plan summary counts
    $hgJson = $lspMsgs[10]
    Assert-Check "MD_17_LspHypergraphDispatchStats" ($null -ne $hgJson -and $hgJson -match '"matchBitmaskO1"\s*:\s*[1-9]' -and $hgJson -match '"matchAllocaFallback"\s*:\s*[1-9]' -and $hgJson -match '"loopsScalar"\s*:\s*[1-9]') "got: $hgJson"

    # MD_16: clef/nodeDetail returns dispatchPlan + dispatchPlanName + fallbackReason + vectorized AND preserves widthBits!
    $ndReq = @()
    # Probe nodeIds 1..40 in a second session to inspect both a match node and the u8 parameter k
    for ($nid = 1; $nid -le 35; $nid++) {
        $ndReq += "{`"jsonrpc`":`"2.0`",`"id`":$(100 + $nid),`"method`":`"clef/nodeDetail`",`"params`":{`"nodeId`":$nid}}"
    }
    $ndMsgs = Run-LspSession $lspUri $lspCode $ndReq
    $foundDispatchDetail = $false
    $foundU8WidthPreserved = $false
    foreach ($kv in $ndMsgs.GetEnumerator()) {
        if ($kv.Key -ge 101 -and $kv.Key -le 135) {
            $v = $kv.Value
            if ($v -match '"dispatchPlan"\s*:\s*[1-9]' -and $v -match '"dispatchPlanName"\s*:\s*"' -and $v -match '"fallbackReason"\s*:' -and $v -match '"vectorized"\s*:') {
                $foundDispatchDetail = $true
            }
            if ($v -match '"widthBits"\s*:\s*8\b' -and $v -match '"rangeMax"\s*:\s*200') {
                $foundU8WidthPreserved = $true
            }
        }
    }
    Assert-Check "MD_16_LspNodeDetailDispatchAndWidthBits" ($foundDispatchDetail -and $foundU8WidthPreserved) "dispatch=$foundDispatchDetail u8Width=$foundU8WidthPreserved"

    # MD_18: textDocument/hover on `match` (line 4) and `while` (line 9) shows settled plan
    $hovMatch = $lspMsgs[11]
    $hovWhile = $lspMsgs[12]
    Assert-Check "MD_18_LspHoverMatchAndWhile" ($null -ne $hovMatch -and $hovMatch -match 'Dispatch|lut_o1|index_switch|bitmask_o1|direct_chain' -and $null -ne $hovWhile -and $hovWhile -match 'loop_scalar|Loop|Dispatch') "match=$hovMatch`nwhile=$hovWhile"

    # MD_19: textDocument/inlayHint emits dispatch plan hints (including when guard fallback)
    $inlayJson = $lspMsgs[13]
    Assert-Check "MD_19_LspInlayHintDispatchPlans" ($null -ne $inlayJson -and ($inlayJson -match 'bitmask|index_switch|lut|direct_chain') -and ($inlayJson -match 'alloca fallback.*when guard')) "got: $inlayJson"

    # MD_20: clef/gutter emits fallback hint marker on loop-nested DP_ALLOCA_FALLBACK match
    $gutterJson = $lspMsgs[14]
    Assert-Check "MD_20_LspGutterLoopFallbackMarker" ($null -ne $gutterJson -and $gutterJson -match 'alloca fallback|when guard|dispatch') "got: $gutterJson"

} finally {
    Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "MatchDispatch R2G Summary: $passed passed, $failed failed (total $($passed + $failed))"
if ($failed -gt 0) { exit 1 } else { exit 0 }
