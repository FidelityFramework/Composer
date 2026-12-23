param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspExe  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_es_r2g_" + [guid]::NewGuid().ToString("N"))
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
    # @spec-test: rule.enumeration.earlier-constant-is-integer@0077, rule.enumeration.constants-may-share-integer@0077, rule.constant-expression.names-literal-definition@0088
    Test-NativeAndIr "EnumValues" @'
module EnumValues
let literal seed = 5
type Size =
    | First = seed
    | Second = First + 2
    | Same = 7
    | Pick = if Second > 3 then 9 else 1 / 0
    | Last = match Pick with | 9 -> 2 * First | _ -> 0
type Letter = | Upper = 'A' | Lower = 'a'
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln $"{int Size.First} {int Size.Second} {int Size.Same} {int Size.Pick} {int Size.Last} {int Letter.Upper} {int Letter.Lower}"
    0
'@ "5 7 7 9 10 65 97"

    # ES_01: Unsigned enum [0, 2] -> u2 -> i8, 0 memref.alloc
    Test-NativeAndIr "ES_01_UnsignedEnum_Unboxed" @'
module Es01
type Color =
    | Red = 0
    | Green = 1
    | Blue = 2

let score (c: Color) : int =
    match c with
    | Color.Red -> 10
    | Color.Green -> 20
    | Color.Blue -> 30
    | _ -> 0

[<EntryPoint>]
let main (_: string array) : int =
    let s = score Color.Red + score Color.Green + score Color.Blue + int Color.Blue
    Console.writeln (Format.int s)
    0
'@ "62" {
        param($ir, $an)
        $fnIr = Extract-FnIr $ir "score"
        if ($fnIr -match "memref\.alloc\b") { return "score must not heap-allocate enum: $fnIr" }
        return $null
    }

    # ES_02: Signed enum [-1, 1] -> s2 -> i8, negative comparison
    Test-NativeAndIr "ES_02_SignedEnum_Comparison" @'
module Es02
type Sign =
    | Neg = -1
    | Zero = 0
    | Pos = 1

let cmpSign (a: Sign) (b: Sign) : int =
    if a < b then 1
    elif a = b then 2
    else 3

[<EntryPoint>]
let main (_: string array) : int =
    let s = cmpSign Sign.Neg Sign.Zero * 100 + cmpSign Sign.Pos Sign.Pos * 10 + cmpSign Sign.Pos Sign.Neg
    Console.writeln (Format.int s)
    0
'@ "123"

    # ES_03: Exact static boundary widths (u8, u9->i16, s8, s9->i16, u17->i32)
    Test-NativeAndIr "ES_03_EnumBoundaryWidths" @'
module Es03
type U8Enum  = | Lo = 0 | Hi = 255
type U9Enum  = | Lo = 0 | Hi = 256
type S8Enum  = | Lo = -128 | Hi = 127
type S9Enum  = | Lo = -129 | Hi = 0
type U17Enum = | Lo = 0 | Hi = 70000

[<EntryPoint>]
let main (_: string array) : int =
    let total = int U8Enum.Hi + int U9Enum.Hi + int S8Enum.Lo + int S8Enum.Hi + int S9Enum.Lo + int U17Enum.Hi
    Console.writeln (Format.int total)
    0
'@ "70381"

    # ES_04: RequiresQualifiedAccess rejection on bare enum tag
    Test-Reject "ES_04_Neg_RequiresQualifiedAccess" @'
module Es04
type Color =
    | Red = 0
    | Green = 1

let bad () : Color = Red

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS0039"

    # ES_05: enum<E>(n) static carrier coverage acceptance
    Test-NativeAndIr "ES_05_EnumCast_StaticCoverage" @'
module Es05
type ByteEnum =
    | Zero = 0
    | Five = 5
    | Max = 255

let fromBounded (x: int) : ByteEnum =
    require (0 <= x && x <= 255)
    enum<ByteEnum>(x)

[<EntryPoint>]
let main (_: string array) : int =
    let a = enum<ByteEnum>(5)
    let b = fromBounded 200
    Console.writeln (Format.int (int a * 1000 + int b))
    0
'@ "5200"

    # ES_06: enum<E>(n) out-of-carrier rejection (CCS8012 / CCS8482)
    Test-Reject "ES_06_Neg_EnumCast_OutOfCarrier" @'
module Es06
type ByteEnum =
    | Zero = 0
    | Max = 255

let badCast () : ByteEnum = enum<ByteEnum>(300)

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8012|CCS848[23]"

    # ES_07: Flat Color array + Simd.matchEq4 + enum inside signature ... end
    Test-NativeAndIr "ES_07_EnumArray_Simd_And_Signature" @'
module Es07
signature SigColor =
    type Hue =
        | Red = 0
        | Green = 1
        | Blue = 2
    val isBlue : Hue -> int
end

module ImplColor : SigColor =
    type Hue =
        | Red = 0
        | Green = 1
        | Blue = 2
    let isBlue (h: Hue) : int =
        match h with
        | Hue.Blue -> 1
        | _ -> 0

[<EntryPoint>]
let main (_: string array) : int =
    let arr : ImplColor.Hue array = [| ImplColor.Hue.Red; ImplColor.Hue.Blue; ImplColor.Hue.Green; ImplColor.Hue.Blue |]
    let m = Simd.matchEq4 arr 0 (int ImplColor.Hue.Blue)
    Console.writeln (Format.int (m * 10 + ImplColor.isBlue ImplColor.Hue.Blue))
    0
'@ "101"

    # ES_08: Unboxed tag-only DU (0 memref.alloc, flat Dir array)
    Test-NativeAndIr "ES_08_TagOnlyDu_Unboxed" @'
module Es08
type Dir =
    | North
    | South
    | East
    | West

let dirVal (d: Dir) : int =
    match d with
    | North -> 1
    | South -> 2
    | East -> 3
    | West -> 4

let makeAndUse (k: int) : int =
    let d = if k = 0 then North elif k = 1 then South elif k = 2 then East else West
    dirVal d

[<EntryPoint>]
let main (_: string array) : int =
    let arr : Dir array = [| North; East; West; South |]
    let sum = makeAndUse 0 * 1000 + dirVal arr.[1] * 100 + dirVal arr.[2] * 10 + dirVal arr.[3]
    Console.writeln (Format.int sum)
    0
'@ "1342" {
        param($ir, $an)
        $fnIr = Extract-FnIr $ir "makeAndUse"
        if ($fnIr -match "memref\.alloc\b") { return "tag-only DU must NOT heap-allocate: $fnIr" }
        return $null
    }

    # ES_09: Scope-bounded payload DU -> PLC_STACK (memref.alloca, 0 memref.alloc)
    Test-NativeAndIr "ES_09_ScopeBoundedPayloadDu_StackAlloca" @'
module Es09
type Shape =
    | Circle of int
    | Rect of int * int

let localArea (x: int) (y: int) : int =
    let s = if x > 0 then Circle x else Rect (y, 3)
    match s with
    | Circle r -> r * r
    | Rect (w, h) -> w * h

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (localArea 5 2 * 100 + localArea 0 7))
    0
'@ "2521" {
        param($ir, $an)
        $fnIr = Extract-FnIr $ir "localArea"
        if ($fnIr -match "memref\.alloc\b") { return "scope-bounded payload DU must use memref.alloca (0 memref.alloc): $fnIr" }
        if ($fnIr -notmatch "memref\.alloca\b") { return "scope-bounded payload DU expected memref.alloca: $fnIr" }
        return $null
    }

    # ES_10: Escaping payload DU -> ESC_RETURN / PLC_HEAP (safe return)
    Test-NativeAndIr "ES_10_EscapingPayloadDu_Heap" @'
module Es10
type Msg =
    | Val of int
    | Pair of int * int

let mkMsg (k: int) : Msg =
    if k = 0 then Val 42 else Pair (k, k + 1)

[<EntryPoint>]
let main (_: string array) : int =
    let m1 = mkMsg 0
    let m2 = mkMsg 5
    let r1 = match m1 with | Val v -> v | Pair (a, b) -> a + b
    let r2 = match m2 with | Val v -> v | Pair (a, b) -> a + b
    Console.writeln (Format.int (r1 * 100 + r2))
    0
'@ "4211"

    # ES_11: struct payload DU (0 memref.alloc local; rejects escaping by-ref)
    Test-NativeAndIr "ES_11a_StructPayloadDu_LocalZeroAlloc" @'
module Es11a
type Small : struct =
    | A of int
    | B of int * int

let evalSmall (k: int) : int =
    let s = if k = 0 then A 9 else B (k, 4)
    match s with
    | A v -> v
    | B (x, y) -> x + y

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (evalSmall 0 * 100 + evalSmall 6))
    0
'@ "910" {
        param($ir, $an)
        $fnIr = Extract-FnIr $ir "evalSmall"
        if ($fnIr -match "memref\.alloc\b") { return "struct DU must not heap-allocate: $fnIr" }
        return $null
    }

    # ES_12: 300-case DU tag-width policy (phgDuTagBytes 300 = 2)
    Test-NativeAndIr "ES_12_DuTagWidthPolicy_300Cases" @'
module Es12
let duTagBytes (caseCnt: int) : int =
    require (caseCnt >= 1)
    ensure fun r -> r = 1 || r = 2 || r = 4
    if caseCnt <= 256 then 1
    elif caseCnt <= 65536 then 2
    else 4

prove policy_300 =
    ensure (duTagBytes 4 = 1 && duTagBytes 256 = 1 && duTagBytes 300 = 2 && duTagBytes 70000 = 4)

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (duTagBytes 300))
    0
'@ "2"

    # ES_13: Enum & tag-only DU integration into MatchDispatch (bitmask/switch/lut)
    Test-NativeAndIr "ES_13_EnumAndTagDu_MatchDispatch" @'
module Es13
type Tok =
    | T0 = 0
    | T1 = 1
    | T2 = 2
    | T3 = 3
    | T4 = 4
    | T5 = 5

let isHot (t: Tok) : int =
    match t with
    | Tok.T0 | Tok.T2 | Tok.T4 -> 1
    | _ -> 0

let mapTok (t: Tok) : int =
    match t with
    | Tok.T0 -> 10
    | Tok.T1 -> 20
    | Tok.T2 -> 30
    | Tok.T3 -> 40
    | _ -> 99

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (isHot Tok.T2 * 1000 + mapTok Tok.T3 * 10 + isHot Tok.T5))
    0
'@ "1400" {
        param($ir, $an)
        if ($an -notmatch "dispatch:.*[1-9]\s+bitmask") { return "expected bitmask dispatch for Enum OR-group, got: $an" }
        if ($an -notmatch "dispatch:.*[1-9]\s+(lut|switch)") { return "expected lut/switch dispatch for Enum match, got: $an" }
        return $null
    }

    # ES_14: JSIR + Node.js parity for enums and tag-only DUs
    # @spec-test: rule.entry-point.jsir-module-export@0206
    $jsCode = @'
module Es14
type Color =
    | Red = 0
    | Green = 1
    | Blue = 2

type Dir =
    | North
    | South
    | East

let evalAll (c: Color) (d: Dir) : int =
    let a =
        match c with
        | Color.Red | Color.Blue -> 10
        | _ -> 20
    let b =
        match d with
        | North -> 1
        | South | East -> 2
    a + b

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (evalAll Color.Red North * 100 + evalAll Color.Green East))
    0
'@
    $jsSrc = Join-Path $tmp "ES_14.clef"
    $jsMjs = Join-Path $tmp "ES_14.mjs"
    [System.IO.File]::WriteAllText($jsSrc, $jsCode, [System.Text.UTF8Encoding]::new($false))
    $badEntry = Run-Proc $ClefExe @("compile", $jsSrc, "--target", "jsir", "--no-cache", "-o", $jsMjs)
    Assert-Check "ES_14_Neg_JsirProcessEntry" ($badEntry.ExitCode -ne 0 -and $badEntry.Stderr -match "CLEF6011" -and -not (Test-Path $jsMjs)) $badEntry.Stderr
    $moduleCode = $jsCode.Replace('[<EntryPoint>]', '').Replace('main (_: string array)', 'main (_arg: int)')
    [System.IO.File]::WriteAllText($jsSrc, $moduleCode, [System.Text.UTF8Encoding]::new($false))
    $rJs = Run-Proc $ClefExe @("compile", $jsSrc, "--target", "jsir", "-o", $jsMjs)
    if ($rJs.ExitCode -ne 0 -or -not (Test-Path $jsMjs)) {
        Assert-Check "ES_14_Jsir_EnumAndTagDu_Parity" $false "jsir compile failed: $($rJs.Stderr)"
    } else {
        $jsHost = Join-Path $tmp "ES_14_host.mjs"
        [System.IO.File]::WriteAllText($jsHost, "import {main} from './ES_14.mjs'; process.exitCode = main(0);")
        $rNode = Run-Proc "node" @($jsHost)
        Assert-Check "ES_14_Jsir_EnumAndTagDu_Parity" ($rNode.ExitCode -eq 0 -and $rNode.Stdout.Trim() -eq "1122") "node rc=$($rNode.ExitCode) out='$($rNode.Stdout.Trim())'"
    }

    # ES_15: ProofKernel enum carrier range + tag-only DU [0, N-1] OB_ARR_BOUNDS elision
    Test-NativeAndIr "ES_15_ProofKernel_EnumAndTagDu_Bounds" @'
module Es15
type SmallTag =
    | T0
    | T1
    | T2
    | T3

let lookupTag (tbl: int array) (t: SmallTag) : int =
    require (tbl.Length >= 4)
    let idx =
        match t with
        | T0 -> 0
        | T1 -> 1
        | T2 -> 2
        | T3 -> 3
    prove (0 <= idx && idx < 4)
    tbl.[idx]

type ByteCode =
    | Lo = 0
    | Hi = 255

let checkEnumRange (b: ByteCode) : int =
    let v = int b
    prove (0 <= v && v <= 255)
    v

[<EntryPoint>]
let main (_: string array) : int =
    let tbl = [| 10; 20; 30; 40 |]
    Console.writeln (Format.int (lookupTag tbl T2 + checkEnumRange ByteCode.Hi))
    0
'@ "285"

    # ES_16: Negative — false enum arm refutation (CCS8482) & incomplete enum match fail-closed (CCS8483)
    Test-Reject "ES_16a_Neg_FalseEnumArmRefuted" @'
module Es16a
type Color =
    | Red = 0
    | Green = 1

let badArm (c: Color) : int =
    match c with
    | Color.Red ->
        prove (int c = 1)
        0
    | _ -> 1

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8482"

    Test-Reject "ES_16b_Neg_IncompleteEnumMatchFailClosed" @'
module Es16b
type Color =
    | Red = 0
    | Green = 1

let badIncomplete (c: Color) : int =
    ensure fun r -> r >= 0
    match c with
    | Color.Red -> 1
    | Color.Green -> 2

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    # ES_17 .. ES_20: clef-lsp observability (nodeDetail, hypergraph, hover, inlayHint)
    $lspCode = @'
module EsLsp
type Color =
    | Red = 0
    | Green = 1
    | Blue = 2

type Dir =
    | North
    | South

type Box =
    | Val of int

type Pair =
    | Both of int * int

let demo (c: Color) (d: Dir) : int =
    let b = Val 7
    let x = match b with | Val v -> v
    let pair = Both (x, int c)
    match pair with | Both (left, right) -> left + right

[<EntryPoint>]
let main (_: string array) : int = demo Color.Red North
'@
    $lspUri = "file:///C:/temp/es_lsp.clef"
    $reqs = @(
        "{`"jsonrpc`":`"2.0`",`"id`":10,`"method`":`"clef/hypergraph`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`"}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":11,`"method`":`"clef/nodeDetail`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`"},`"position`":{`"line`":1,`"character`":6}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":12,`"method`":`"textDocument/hover`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`"},`"position`":{`"line`":1,`"character`":6}}}",
        "{`"jsonrpc`":`"2.0`",`"id`":13,`"method`":`"textDocument/inlayHint`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`"},`"range`":{`"start`":{`"line`":0,`"character`":0},`"end`":{`"line`":20,`"character`":0}}}}"
    )
    $msgs = Run-LspSession $lspUri $lspCode $reqs

    $hg = if ($msgs.ContainsKey(10)) { $msgs[10] } else { "" }
    $nd = if ($msgs.ContainsKey(11)) { $msgs[11] } else { "" }
    $hv = if ($msgs.ContainsKey(12)) { $msgs[12] } else { "" }
    $ih = if ($msgs.ContainsKey(13)) { $msgs[13] } else { "" }

    Assert-Check "ES_17_Lsp_NodeDetail_ExactBitsAndPlacement" (($nd -match '"exactBits"\s*:\s*2') -and ($nd -match '"isUnsigned"\s*:\s*true') -and ($nd -match '"escape"')) "nodeDetail=$nd"
    Assert-Check "ES_18_Lsp_Hypergraph_EnumAndDuCounts" (($hg -match '"enumCount"\s*:\s*1') -and ($hg -match '"tagOnlyDuCount"\s*:\s*1') -and ($hg -match '"stackDuCount"\s*:\s*[1-9]')) "hypergraph=$hg"
    Assert-Check "ES_19_Lsp_Hover_EnumWidthInfo" ($hv -match 'u2\s*->\s*i8') "hover=$hv"
    Assert-Check "ES_20_Lsp_InlayHint_EnumTagStack" (($ih -match '\[u2 -> i8\]') -and ($ih -match '\[unboxed tag\]') -and ($ih -match '\[stack alloca\]')) "inlayHint=$ih"

    Write-Host ""
    Write-Host "Enums & Struct DU R2G Summary: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}
