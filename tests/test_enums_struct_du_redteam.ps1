param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspExe  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_es_rt_" + [guid]::NewGuid().ToString("N"))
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
        $clen = [int]($raw.Substring($hdr + 15, $sep - ($hdr + 15)).Trim())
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
        Assert-Check $Name $false "emit-ir failed: $($rIr.Stderr)"
        return
    }
    $irText = [System.IO.File]::ReadAllText($irFile)
    if ($irText -match "unrealized_conversion_cast") {
        Assert-Check $Name $false "unrealized_conversion_cast found in MLIR"
        return
    }
    if ($null -ne $IrCheck) {
        $err = & $IrCheck $irText "$($rAn.Stdout)`n$($rAn.Stderr)"
        if ($err) {
            Assert-Check $Name $false "IR/analysis check failed: $err"
            return
        }
    }
    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) {
        Assert-Check $Name $false "native compile failed: $($rBin.Stderr)"
        return
    }
    $rRun = Run-Proc $exeFile @()
    $actual = $rRun.Stdout.Trim()
    Assert-Check $Name ($rRun.ExitCode -eq 0 -and $actual -eq $ExpectedOut) "rc=$($rRun.ExitCode) expected='$ExpectedOut' actual='$actual'"
}

function Test-Reject([string]$Name, [string]$Code, [string]$Pattern) {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = "$($r.Stdout)`n$($r.Stderr)"
    Assert-Check $Name (($r.ExitCode -ne 0) -and ($combined -match $Pattern)) "expected rc!=0 & /$Pattern/, got rc=$($r.ExitCode): $combined"
}

try {
    # @spec-test: rule.enumeration.constant-names-differ@0057, rule.enumeration.constant-value@0057, rule.enumeration.constant-computable@0077
    # @spec-test: rule.match.required@0043, rule.enumeration.open@0057
    Test-Reject "Enum_MissingCase" "module E`ntype Color = | Red = 1 | Green = 2`nlet f (c: Color) : int = match c with | Color.Red -> 1" "CCS8483.*Color\.Green"
    Test-Reject "DU_MissingCase" "module E`ntype Shape = | Circle of int | Square of int | Dot`nlet f (s: Shape) : int = match s with | Circle r -> r | Square w -> w" "CCS8483.*Shape\.Dot"
    Test-Reject "Array_MissingLengths" "module E`nlet f (xs: int array) : int = match xs with | [] -> 0" "CCS8521.*NonExhaustiveContiguousMatch"
    Test-Reject "Enum_Float" "module E`ntype Kind = | A = 1.5 | B = 2" "CLEF4020"
    Test-Reject "Enum_Mixed" "module E`ntype Kind = | A = 1 | B = 'x'" "CLEF4020"
    Test-Reject "Enum_Reverse" "module E`ntype Kind = | A = 'x' | B = 1" "CLEF4020"
    Test-Reject "Enum_Bool" "module E`ntype Kind = | A = true" "CLEF4020"
    Test-Reject "Enum_Forward" "module E`ntype Kind = | A = B + 1 | B = 0" "CLEF4020"
    Test-Reject "Enum_Self" "module E`ntype Kind = | A = A + 1" "CLEF4020"
    Test-Reject "Enum_Nested" "module E`ntype Kind = | A = 1 + 2.25" "CLEF4020"
    Test-Reject "Enum_String" "module E`ntype Kind = | A = `"text`"" "CLEF4020"
    Test-Reject "Enum_Duplicate" "module E`ntype Kind = | A = 0 | A = 1" "CLEF4019"
    Test-Reject "Enum_Divide" "module E`ntype Kind = | A = 1 / 0" "CLEF4021"
    Test-Reject "Enum_Shift" "module E`ntype Kind = | A = 1 <<< 64" "CLEF4021"
    Test-Reject "Enum_Overflow" "module E`ntype Kind = | A = 9223372036854775807 + 1" "CLEF4021"
    Test-Reject "Enum_WrongKind" "module E`ntype Kind = | A = if 1 then 1 else 2" "CLEF4020"
    Test-Reject "Enum_NoValue" "module E`ntype Kind = | A = if true then 1 / 0 else 2" "CLEF4021"

    # @spec-test: rule.enumeration.constant-computable@0077, rule.saturation.delta@0239, rule.division.required@0044
    # Reuse one source path so a changed literal must invalidate the case.
    $revFile = Join-Path $tmp "EnumRevision.clef"
    $step = 0
    foreach ($case in @(
        @('false', 'x / 2', ''),
        @('true', 'x / 2', 'CLEF4021'),
        @('false', 'x / 2', ''),
        @('false', '1 / x', 'DivisorNonZeroUnsettled'),
        @('false', '1 <<< x', 'ShiftCountUnsettled'),
        @('false', 'x / 2', '')
    )) {
        $step++
        $source = "module Revision`nlet literal useBad = $($case[0])`ntype E = | A = if useBad then 1 / 0 else 3`nlet f (x: int) : int = $($case[1])"
        [IO.File]::WriteAllText($revFile, $source, [Text.UTF8Encoding]::new($false))
        foreach ($cold in $false, $true) {
            $ir = Join-Path $tmp "EnumRevision$step-$cold.mlir"
            $options = @("compile", $revFile, "--emit-ir", "--analysis", "-o", $ir)
            if ($cold) { $options += "--no-cache" }
            $result = Run-Proc $ClefExe $options
            $text = "$($result.Stdout)`n$($result.Stderr)"
            $ok = if ($case[2]) {
                $result.ExitCode -ne 0 -and !(Test-Path $ir) -and $text.Contains($case[2])
            } else {
                $result.ExitCode -eq 0 -and (Test-Path $ir) -and $text.Contains("2/2 discharged")
            }
            Assert-Check "EnumRevision$step-cold=$cold" $ok $text
        }
    }

    # RT_M2_01: Exact signed/unsigned boundary exactBits & widthBits via clef-lsp nodeDetail
    $bCode = @'
module Rt01
type U8E  = | A = 0 | B = 255
type U9E  = | A = 0 | B = 256
type S8E  = | A = -128 | B = 127
type S9E  = | A = -129 | B = 0
type S2E  = | A = -1 | B = 1
type U17E = | A = 0 | B = 70000
[<EntryPoint>]
let main (_: string array) : int = 0
'@
    $bUri = "file:///C:/temp/rt01.clef"
    $bReqs = @(
        "{`"jsonrpc`":`"2.0`",`"id`":10,`"method`":`"clef/nodeDetail`",`"params`":{`"textDocument`":{`"uri`":`"$bUri`"},`"position`":{`"line`":1,`"character`":6}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":11,`"method`":`"clef/nodeDetail`",`"params`":{`"textDocument`":{`"uri`":`"$bUri`"},`"position`":{`"line`":2,`"character`":6}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":12,`"method`":`"clef/nodeDetail`",`"params`":{`"textDocument`":{`"uri`":`"$bUri`"},`"position`":{`"line`":3,`"character`":6}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":13,`"method`":`"clef/nodeDetail`",`"params`":{`"textDocument`":{`"uri`":`"$bUri`"},`"position`":{`"line`":4,`"character`":6}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":14,`"method`":`"clef/nodeDetail`",`"params`":{`"textDocument`":{`"uri`":`"$bUri`"},`"position`":{`"line`":5,`"character`":6}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":15,`"method`":`"clef/nodeDetail`",`"params`":{`"textDocument`":{`"uri`":`"$bUri`"},`"position`":{`"line`":6,`"character`":6}}}"
    )
    $bm = Run-LspSession $bUri $bCode $bReqs
    $bOk = ($bm[10] -match '"widthBits":8,"exactBits":8,"isUnsigned":true') -and
           ($bm[11] -match '"widthBits":16,"exactBits":9,"isUnsigned":true') -and
           ($bm[12] -match '"widthBits":8,"exactBits":8,"isUnsigned":false') -and
           ($bm[13] -match '"widthBits":16,"exactBits":9,"isUnsigned":false') -and
           ($bm[14] -match '"widthBits":8,"exactBits":2,"isUnsigned":false') -and
           ($bm[15] -match '"widthBits":32,"exactBits":17,"isUnsigned":true')
    Assert-Check "RT_M2_01_SignedVsUnsignedBoundary_LspExactBits" $bOk "10=$($bm[10]) 11=$($bm[11]) 12=$($bm[12]) 13=$($bm[13]) 14=$($bm[14]) 15=$($bm[15])"

    # RT_M2_02: Negative constant cast into unsigned enum -> CCS8012
    Test-Reject "RT_M2_02_Neg_EnumCast_NegativeIntoUnsigned" @'
module Rt02
type ByteE = | Lo = 0 | Hi = 255
let bad () : ByteE = enum<ByteE>(-1)
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8012"

    # RT_M2_03: Unbounded symbolic cast -> fail-closed CCS8482
    Test-Reject "RT_M2_03_Neg_EnumCast_SymbolicUnbounded" @'
module Rt03
type ByteE = | Lo = 0 | Hi = 255
let bad (x: int) : ByteE = enum<ByteE>(x)
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8482"

    # RT_M2_04: Partial lower bound only -> fail-closed CCS8482
    Test-Reject "RT_M2_04_Neg_EnumCast_PartialBoundOnlyLo" @'
module Rt04
type ByteE = | Lo = 0 | Hi = 255
let bad (x: int) : ByteE =
    require (x >= 0)
    enum<ByteE>(x)
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8482"

    # RT_M2_05: Partial upper bound only -> fail-closed CCS8482
    Test-Reject "RT_M2_05_Neg_EnumCast_PartialBoundOnlyHi" @'
module Rt05
type ByteE = | Lo = 0 | Hi = 255
let bad (x: int) : ByteE =
    require (x <= 255)
    enum<ByteE>(x)
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8482"

    # RT_M2_06: Signed enum out-of-range -129 -> CCS8012
    Test-Reject "RT_M2_06_Neg_EnumCast_SignedOutOfRange" @'
module Rt06
type S8E = | Lo = -128 | Hi = 127
let bad () : S8E = enum<S8E>(-129)
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8012"

    # RT_M2_07: Signed enum exact boundary cast (-128..127)
    Test-NativeAndIr "RT_M2_07_EnumCast_SignedExactBoundary" @'
module Rt07
type S8E = | Lo = -128 | Hi = 127
let castS8 (x: int) : S8E =
    require (-128 <= x && x <= 127)
    enum<S8E>(x)
[<EntryPoint>]
let main (_: string array) : int =
    let a = castS8 (-128)
    let b = castS8 127
    Console.writeln (Format.int (int a + int b))
    0
'@ "-1"

    # RT_M2_08: Escaping struct payload DU via return -> CCS8023
    Test-Reject "RT_M2_08_Neg_StructPayloadDu_EscapeReturn" @'
module Rt08
type Small : struct = | A of int | B of int * int
let bad (x: int) : Small = A x
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8023"

    # RT_M2_09: Escaping struct payload DU via array store -> CCS8023
    Test-Reject "RT_M2_09_Neg_StructPayloadDu_EscapeArray" @'
module Rt09
type Small : struct = | A of int | B of int
let bad (x: int) : int =
    let arr = [| A x |]
    match arr.[0] with | A v -> v | B v -> v
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8023"

    # RT_M2_10: Escaping struct payload DU via closure capture -> CCS8023
    Test-Reject "RT_M2_10_Neg_StructPayloadDu_EscapeClosure" @'
module Rt10
type Small : struct = | A of int | B of int
let bad (x: int) : int -> int =
    let s = A x
    fun y -> match s with | A v -> v + y | B v -> v - y
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8023"

    # RT_M2_11: struct tag-only DU return IS allowed (unboxed scalar, 0 memref.alloc)
    Test-NativeAndIr "RT_M2_11_StructTagOnlyDu_ReturnAllowed" @'
module Rt11
type Flag : struct = | Off | On
let mkFlag (k: int) : Flag = if k > 0 then On else Off
[<EntryPoint>]
let main (_: string array) : int =
    let a = match mkFlag 1 with | On -> 7 | Off -> 2
    let b = match mkFlag 0 with | On -> 7 | Off -> 2
    Console.writeln (Format.int (a * 10 + b))
    0
'@ "72" {
        param($ir, $an)
        $fnIr = Extract-FnIr $ir "mkFlag"
        if ($fnIr -match "memref\.alloc\b") { return "tag-only struct DU must not allocate: $fnIr" }
        return $null
    }

    # RT_M2_12: Non-struct payload DU escaping into array -> heap safe across loop
    Test-NativeAndIr "RT_M2_12_PayloadDu_EscapeViaArray_HeapSafe" @'
module Rt12
type Item = | One of int | Two of int * int
let buildAndSum () : int =
    let arr : Item array = [| One 1; Two (2, 3); One 4; Two (5, 6) |]
    let mutable s = 0
    for i = 0 to 3 do
        let v = match arr.[i] with | One x -> x | Two (a, b) -> a + b
        s <- s + v
    s
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (buildAndSum ()))
    0
'@ "21"

    # RT_M2_13: Non-struct payload DU escaping into closure -> heap safe
    Test-NativeAndIr "RT_M2_13_PayloadDu_EscapeViaClosure_HeapSafe" @'
module Rt13
type Item = | One of int | Two of int * int
let makeAdder (k: int) : int -> int =
    let v = if k > 0 then Two (k, 10) else One 5
    fun y -> match v with | One a -> a + y | Two (a, b) -> a + b + y
[<EntryPoint>]
let main (_: string array) : int =
    let f = makeAdder 7
    Console.writeln (Format.int (f 3))
    0
'@ "20"

    # RT_M2_14: Non-struct payload DU escaping into record field -> heap safe
    Test-NativeAndIr "RT_M2_14_PayloadDu_EscapeViaRecord_HeapSafe" @'
module Rt14
type Item = | One of int | Two of int * int
type Holder = { mutable Val: Item }
let run () : int =
    let h = { Val = Two (8, 9) }
    match h.Val with | One x -> x | Two (a, b) -> a * b
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run ()))
    0
'@ "72"

    # RT_M2_15: 100,000-iteration loop with local PLC_STACK payload DU -> memref.alloca_scope, 0 memref.alloc, 0 stack overflow!
    Test-NativeAndIr "RT_M2_15_Loop100k_StackPayloadDu_AllocaScope" @'
module Rt15
type Shape = | Circle of int | Rect of int * int
let run100k () : int =
    let mutable acc = 0
    for i = 1 to 100000 do
        let s = if (i &&& 1) = 0 then Circle 2 else Rect (3, 4)
        let a = match s with | Circle r -> r * r | Rect (w, h) -> w * h
        acc <- acc + a
    acc
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run100k ()))
    0
'@ "800000" {
        param($ir, $an)
        $fnIr = Extract-FnIr $ir "run100k"
        if ($fnIr -match "memref\.alloc\b") { return "run100k must NOT heap-allocate: $fnIr" }
        if ($fnIr -notmatch "memref\.alloca_scope") { return "run100k MUST reclaim stack per iteration via portable memref.alloca_scope: $fnIr" }
        if ($fnIr -match "llvm\.|!llvm\.ptr") { return "run100k leaked forbidden llvm dialect: $fnIr" }
        if ($fnIr -notmatch "memref\.alloca\b") { return "run100k expected memref.alloca: $fnIr" }
        return $null
    }

    # RT_M2_16: T4 Trace.ensureSameBranches rejects secret enum branch -> CCS8482
    Test-Reject "RT_M2_16_Neg_T4_SecretEnumBranchRejected" @'
module Rt16
type Color = | Red = 0 | Green = 1 | Blue = 2
let leak (sec: Color) : int =
    match sec with
    | Color.Red -> 1
    | _ -> 2
prove leak_ct (c1: Color) (c2: Color) =
    Trace.ensureSameBranches (Trace.of (leak c1), Trace.of (leak c2))
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8482"

    # RT_M2_17: PN_SELW 7-field coexistence (exactBits + isUnsigned + inLoop + dispatchPlan)
    Test-NativeAndIr "RT_M2_17_PnSelw_7FieldCoexistence" @'
module Rt17
type Op = | A = 0 | B = 1 | C = 2 | D = 3 | E = 4
let sumOps (arr: Op array) : int =
    let mutable acc = 0
    for i = 0 to arr.Length - 1 do
        let v =
            match arr.[i] with
            | Op.A | Op.C | Op.E -> 10
            | _ -> 1
        acc <- acc + v
    acc
[<EntryPoint>]
let main (_: string array) : int =
    let a : Op array = [| Op.A; Op.B; Op.C; Op.D; Op.E |]
    Console.writeln (Format.int (sumOps a))
    0
'@ "32" {
        param($ir, $an)
        if ($an -notmatch "dispatch:.*[1-9]\s+bitmask") { return "expected bitmask dispatch inside loop, got: $an" }
        return $null
    }

    # RT_M2_18: JSIR rejects >53-bit enum -> CCS8012
    $bigJsSrc = Join-Path $tmp "RT_M2_18.clef"
    $bigJsOut = Join-Path $tmp "RT_M2_18.mlir"
    [System.IO.File]::WriteAllText($bigJsSrc, @'
module Rt18
type Huge = | Lo = 0 | Hi = 18014398509481984
[<EntryPoint>]
let main (_: string array) : int = int Huge.Lo
'@, [System.Text.UTF8Encoding]::new($false))
    $rBig = Run-Proc $ClefExe @("compile", $bigJsSrc, "--target", "jsir", "--emit-ir", "-o", $bigJsOut)
    Assert-Check "RT_M2_18_Neg_Jsir_EnumGt53BitsRejected" (($rBig.ExitCode -ne 0) -and ("$($rBig.Stdout)`n$($rBig.Stderr)" -match "CCS8012")) "rc=$($rBig.ExitCode) out=$($rBig.Stdout) err=$($rBig.Stderr)"

    # RT_M2_19: FPGA target emits exact i2 hardware port width for 3-case enum Color
    $fpgaSrc = Join-Path $tmp "RT_M2_19.clef"
    $fpgaOut = Join-Path $tmp "RT_M2_19.mlir"
    [System.IO.File]::WriteAllText($fpgaSrc, @'
module Rt19
type Color = | Red = 0 | Green = 1 | Blue = 2
let idColor (c: Color) : Color = c
'@, [System.Text.UTF8Encoding]::new($false))
    $rFpga = Run-Proc $ClefExe @("compile", $fpgaSrc, "--target", "fpga", "-o", $fpgaOut)
    $fpgaText = if (Test-Path $fpgaOut) { [System.IO.File]::ReadAllText($fpgaOut) } else { "" }
    Assert-Check "RT_M2_19_Fpga_ExactEnumBitWidth" ($rFpga.ExitCode -eq 0 -and ($fpgaText -match 'hw\.module @idColor\(in %c : i2, out result : i2\)') -and ($fpgaText -match 'hw\.output %\w+ : i2')) "rc=$($rFpga.ExitCode) fpga=$fpgaText"

    # RT_M2_20: Enum match with guarded wildcard tail MUST fail closed -> CCS8483
    Test-Reject "RT_M2_20_Neg_EnumMatch_GuardedWildcardNotExhaustive" @'
module Rt20
type Color = | Red = 0 | Green = 1
let bad (c: Color) (x: int) : int =
    ensure fun r -> r >= 0
    match c with
    | Color.Red -> 1
    | _ when x > 0 -> 2
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8483"

    # RT_M2_21: 50,000-iteration while loop with local PLC_STACK payload DU -> memref.alloca_scope, 0 memref.alloc, 0 stack overflow
    Test-NativeAndIr "RT_M2_21_WhileLoop50k_StackPayloadDu_AllocaScope" @'
module Rt21
type Pair = | Single of int | Both of int * int
let runWhile50k () : int =
    let mutable i = 0
    let mutable sum = 0
    while i < 50000 do
        let p = if (i &&& 1) = 0 then Single 1 else Both (2, 3)
        let v = match p with | Single x -> x | Both (a, b) -> a + b
        sum <- sum + v
        i <- i + 1
    sum
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (runWhile50k ()))
    0
'@ "150000" {
        param($ir, $an)
        $fnIr = Extract-FnIr $ir "runWhile50k"
        if ($fnIr -match "memref\.alloc\b") { return "runWhile50k must NOT heap-allocate: $fnIr" }
        if ($fnIr -notmatch "memref\.alloca_scope") { return "runWhile50k MUST emit portable memref.alloca_scope: $fnIr" }
        if ($fnIr -match "llvm\.|!llvm\.ptr") { return "runWhile50k leaked forbidden llvm dialect: $fnIr" }
        return $null
    }

    # RT_M2_22: Unsigned enum emits arith.cmpi ult vs signed enum emitting arith.cmpi slt
    Test-NativeAndIr "RT_M2_22_UnsignedVsSigned_EnumCmpIr" @'
module Rt22
type UEnum = | A = 0 | B = 200
type SEnum = | A = -10 | B = 10
let cmpU (x: UEnum) (y: UEnum) : int = if x < y then 1 else 0
let cmpS (x: SEnum) (y: SEnum) : int = if x < y then 1 else 0
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (cmpU UEnum.A UEnum.B * 10 + cmpS SEnum.A SEnum.B))
    0
'@ "11" {
        param($ir, $an)
        $uIr = Extract-FnIr $ir "cmpU"
        $sIr = Extract-FnIr $ir "cmpS"
        if ($uIr -notmatch "arith\.cmpi\s+ult") { return "unsigned enum must use arith.cmpi ult: $uIr" }
        if ($sIr -notmatch "arith\.cmpi\s+slt") { return "signed enum must use arith.cmpi slt: $sIr" }
        return $null
    }

    Write-Host ""
    Write-Host "Enums & Struct DU Red-Team Summary: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}
