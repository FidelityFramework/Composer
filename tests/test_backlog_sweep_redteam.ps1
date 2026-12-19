param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\_stage_backlog\clef_s1.exe",
    [switch]$Strict
)
$ErrorActionPreference = "Stop"

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_backlog_rt_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

$passed = 0
$failed = 0

function Run-Proc([string]$Exe, [string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = ($ArgList | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $stdout = $p.StandardOutput.ReadToEnd()
    $stderr = $p.StandardError.ReadToEnd()
    $p.WaitForExit()
    return @{ ExitCode = $p.ExitCode; Stdout = $stdout; Stderr = $stderr }
}

function Record-Result([string]$Name, [bool]$Ok, [string]$Detail) {
    if ($Ok) {
        $script:passed++
        Write-Host "  [PASS] $Name" -ForegroundColor Green
    } else {
        $script:failed++
        Write-Host "  [FAIL] $Name :: $Detail" -ForegroundColor Red
    }
}

function Test-CheckOnly([string]$Name, [string]$Code) {
    $f = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($f, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $f, "--check-only", "--analysis", "--no-cache")
    if ($r.ExitCode -eq 0) { Record-Result $Name $true "" }
    else {
        $snip = (("$($r.Stdout)`n$($r.Stderr)").Trim() -split "`r?`n" | Select-Object -First 6) -join " | "
        Record-Result $Name $false "rc=$($r.ExitCode) $snip"
    }
}

function Test-NativeRun([string]$Name, [string]$Code, [string]$ExpectedOut) {
    $f = Join-Path $tmp "$Name.clef"
    $exe = Join-Path $tmp "$Name.exe"
    [System.IO.File]::WriteAllText($f, $Code, [System.Text.UTF8Encoding]::new($false))
    $rc = Run-Proc $ClefExe @("compile", $f, "--no-cache", "-o", $exe)
    if ($rc.ExitCode -ne 0) {
        $snip = (("$($rc.Stdout)`n$($rc.Stderr)").Trim() -split "`r?`n" | Select-Object -First 6) -join " | "
        Record-Result $Name $false "compile rc=$($rc.ExitCode) $snip"
        return
    }
    $rr = Run-Proc $exe @()
    $got = $rr.Stdout.Trim()
    if ($rr.ExitCode -eq 0 -and $got -eq $ExpectedOut) { Record-Result $Name $true "" }
    else { Record-Result $Name $false "run rc=$($rr.ExitCode) got='$got' exp='$ExpectedOut' err=$($rr.Stderr)" }
}

function Test-DualRun([string]$Name, [string]$Code, [string]$ExpectedOut) {
    $f = Join-Path $tmp "$Name.clef"
    $exe = Join-Path $tmp "$Name.exe"
    $mjs = Join-Path $tmp "$Name.mjs"
    [System.IO.File]::WriteAllText($f, $Code, [System.Text.UTF8Encoding]::new($false))
    $rcN = Run-Proc $ClefExe @("compile", $f, "--no-cache", "-o", $exe)
    if ($rcN.ExitCode -ne 0) {
        $snip = (("$($rcN.Stdout)`n$($rcN.Stderr)").Trim() -split "`r?`n" | Select-Object -First 6) -join " | "
        Record-Result $Name $false "native compile rc=$($rcN.ExitCode) $snip"
        return
    }
    $rrN = Run-Proc $exe @()
    $gotN = $rrN.Stdout.Trim()
    if ($rrN.ExitCode -ne 0 -or $gotN -ne $ExpectedOut) {
        Record-Result $Name $false "native run rc=$($rrN.ExitCode) got='$gotN' exp='$ExpectedOut'"
        return
    }
    $rcJ = Run-Proc $ClefExe @("compile", $f, "--target", "jsir", "--no-cache", "-o", $mjs)
    if ($rcJ.ExitCode -ne 0) {
        $snip = (("$($rcJ.Stdout)`n$($rcJ.Stderr)").Trim() -split "`r?`n" | Select-Object -First 6) -join " | "
        Record-Result $Name $false "jsir compile rc=$($rcJ.ExitCode) $snip"
        return
    }
    $rrJ = Run-Proc "node" @($mjs)
    $gotJ = $rrJ.Stdout.Trim()
    if ($rrJ.ExitCode -eq 0 -and $gotJ -eq $ExpectedOut) { Record-Result $Name $true "" }
    else { Record-Result $Name $false "jsir run rc=$($rrJ.ExitCode) got='$gotJ' exp='$ExpectedOut' err=$($rrJ.Stderr)" }
}

function Test-NegDiag([string]$Name, [string]$Code, [string]$MustMatchRegex, [string]$MustNotMatchRegex = "") {
    $f = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($f, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $f, "--check-only", "--analysis", "--no-cache")
    $all = "$($r.Stdout)`n$($r.Stderr)"
    $okExit = $r.ExitCode -ne 0
    $okMatch = $all -match $MustMatchRegex
    $okNot = ($MustNotMatchRegex -eq "") -or (-not ($all -match $MustNotMatchRegex))
    if ($okExit -and $okMatch -and $okNot) { Record-Result $Name $true "" }
    else {
        $snip = ($all.Trim() -split "`r?`n" | Select-Object -First 6) -join " | "
        Record-Result $Name $false "rc=$($r.ExitCode) match=$okMatch notMatch=$okNot :: $snip"
    }
}

Write-Host "=== Backlog Adversarial Red-Team Suite using $ClefExe ==="

# RT01a: 3-level transitive ceExtends + direct override priority (+1 beats inherited)
Test-NativeRun "RT01a_CeExtendsTransitiveAndOverride" @'
module Rt01a

type Acc = { mutable V: int }

module GrandBase : ceBuilder, ceFlatYield =
    [<CustomOperation("add")>]
    let Add (a: Acc) (x: int) : unit = a.V <- a.V + x
    [<CustomOperation("bump")>]
    let Bump (a: Acc) (x: int) : unit = a.V <- a.V + x
    let Run (a: Acc) : int = a.V

module MidBase : ceBuilder, ceFlatYield, ceExtends(GrandBase) =
    [<CustomOperation("mul")>]
    let Mul (a: Acc) (x: int) : unit = a.V <- a.V * x

module Leaf : ceBuilder, ceFlatYield, ceExtends(MidBase) =
    let Init () : Acc = { V = 1 }
    [<CustomOperation("bump")>]
    let Bump (a: Acc) (x: int) : unit = a.V <- a.V + x * 10

let leaf_call () : int =
    Leaf {
        add 4
        mul 2
        bump 3
    }

[<EntryPoint>]
let main (_: string array) : int =
    let r = leaf_call ()
    Console.writeln (Format.int r)
    0
'@ "40"

# RT01b: Diamond ceExtends conflicting distinct ops MUST tie -> CCS8493
Test-NegDiag "RT01b_CeExtendsDiamondAmbiguity" @'
module Rt01b

type Acc = { mutable V: int }

module LeftB : ceBuilder, ceFlatYield =
    [<CustomOperation("poke")>]
    let Poke (a: Acc) (x: int) : unit = a.V <- a.V + x
    let Run (a: Acc) : int = a.V

module RightB : ceBuilder, ceFlatYield =
    [<CustomOperation("poke")>]
    let Poke (a: Acc) (x: int) : unit = a.V <- a.V + x * 2
    let Run (a: Acc) : int = a.V

module ChildB : ceBuilder, ceFlatYield, ceExtends(LeftB, RightB) =
    let Init () : Acc = { V = 0 }

let f () : int = ChildB { poke 5 }
'@ "CCS8493"

# RT02: Generic CE op forwarding type params rejects out-of-set arg with CCS8502
Test-NegDiag "RT02_GenericCeOpForwardingNeg" @'
module Rt02

type BtnTag = | BtnTag
type ElAcc<'Tag> = { mutable Acc: int }

let applyPart<'Tag, 'V when 'V : (int | string)> (acc: ElAcc<'Tag>) (v: 'V) : unit =
    match 'V with
    | int -> acc.Acc <- acc.Acc + v
    | string -> acc.Acc <- acc.Acc + v.Length

module btn : ceBuilder, ceFlatYield =
    let Init () : ElAcc<BtnTag> = { Acc = 0 }
    [<CustomOperation("addVal")>]
    let AddVal<'Tag, 'V when 'V : (int | string)> (acc: ElAcc<'Tag>) (v: 'V) : unit =
        applyPart<'Tag, 'V> acc v
    let Run (acc: ElAcc<BtnTag>) : int = acc.Acc

let bad () : int = btn { addVal true }
'@ "CCS8490|CCS8502"

# RT03a: Poly phantom let reused at TWO distinct tags (ButtonTag + InputTag) AND capturing local `locked`
Test-DualRun "RT03a_PolyPhantomMultiTagAndCapture" @'
module Rt03a

type ButtonTag = | ButtonTag
type InputTag = | InputTag
type DivTag = | DivTag
type FormControlTag<'T when 'T : (ButtonTag | InputTag)> = 'T
type NamedTag<'T when 'T : (ButtonTag | InputTag | DivTag)> = 'T
type Part<'Tag> = { Code: int }

let name<'Tag> (s: string) : Part<NamedTag<'Tag>> = { Code = s.Length }
let disabled<'Tag> (flag: bool) : Part<FormControlTag<'Tag>> = { Code = if flag then 100 else 1 }

module Part =
    let batch<'Tag> (parts: Part<'Tag> array) : Part<'Tag> =
        let mutable total = 0
        let mutable i = 0
        while i < parts.Length do
            total <- total + parts.[i].Code
            i <- i + 1
        { Code = total }

let useButton (parts: Part<ButtonTag> array) : int = parts.[0].Code
let useInput (parts: Part<InputTag> array) : int = parts.[0].Code

[<EntryPoint>]
let main (_: string array) : int =
    let locked = true
    let fieldAttrs = Part.batch [ name "abc"; disabled locked ]
    let a = useButton [ fieldAttrs ]
    let b = useInput [ fieldAttrs ]
    Console.writeln $"{Format.int a}|{Format.int b}"
    0
'@ "103|103"

# RT03b: Negative soundness — passing fieldAttrs (ButtonTag | InputTag) to DivTag MUST emit CCS8502
Test-NegDiag "RT03b_PolyPhantomOutOfMeetNeg" @'
module Rt03b

type ButtonTag = | ButtonTag
type InputTag = | InputTag
type DivTag = | DivTag
type FormControlTag<'T when 'T : (ButtonTag | InputTag)> = 'T
type NamedTag<'T when 'T : (ButtonTag | InputTag | DivTag)> = 'T
type Part<'Tag> = { Code: int }

let name<'Tag> (s: string) : Part<NamedTag<'Tag>> = { Code = s.Length }
let disabled<'Tag> (flag: bool) : Part<FormControlTag<'Tag>> = { Code = if flag then 100 else 1 }

module Part =
    let batch<'Tag> (parts: Part<'Tag> array) : Part<'Tag> = { Code = parts.Length }

let useDiv (parts: Part<DivTag> array) : int = parts.[0].Code

let bad () : int =
    let fieldAttrs = Part.batch [ name "abc"; disabled false ]
    useDiv [ fieldAttrs ]
'@ "CCS8502"

# RT03c: Negative soundness — empty array meet MUST emit CCS8502 at the let binding immediately
Test-NegDiag "RT03c_PolyPhantomEmptyMeetNeg" @'
module Rt03c

type ButtonTag = | ButtonTag
type InputTag = | InputTag
type OnlyBtn<'T when 'T : (ButtonTag)> = 'T
type OnlyInp<'T when 'T : (InputTag)> = 'T
type Part<'Tag> = { Code: int }

let bAttr<'Tag> () : Part<OnlyBtn<'Tag>> = { Code = 1 }
let iAttr<'Tag> () : Part<OnlyInp<'Tag>> = { Code = 2 }

module Part =
    let batch<'Tag> (parts: Part<'Tag> array) : Part<'Tag> = { Code = parts.Length }

let bad () : int =
    let impossible = Part.batch [ bAttr (); iAttr () ]
    0
'@ "CCS8502"

# RT03d: Negative soundness — mutable let value restriction MUST reject with CCS8506
Test-NegDiag "RT03d_PolyPhantomMutableValueRestriction" @'
module Rt03d

type ButtonTag = | ButtonTag
type InputTag = | InputTag
type FormControlTag<'T when 'T : (ButtonTag | InputTag)> = 'T
type Part<'Tag> = { Code: int }

let disabled<'Tag> (flag: bool) : Part<FormControlTag<'Tag>> = { Code = if flag then 100 else 1 }

module Part =
    let batch<'Tag> (parts: Part<'Tag> array) : Part<'Tag> = { Code = parts.Length }

let bad () : int =
    let mutable m = Part.batch [ disabled false ]
    0
'@ "CCS8506"

# RT04: Real type mismatch inside return! reports real line (NOT 1:1!)
Test-NegDiag "RT04_ReturnBangRealSpanNotLine1" @'
module Rt04

type Report = { Code: int }

module ResultCe : ceBuilder =
    let Bind (m: Result<'A, string>) (f: 'A -> Result<'B, string>) : Result<'B, string> =
        match m with
        | Ok a -> f a
        | Error e -> Error e
    let Return (x: 'T) : Result<'T, string> = Ok x
    let ReturnFrom (m: Result<'T, string>) : Result<'T, string> = m

let bad (ok: bool) : Result<Report, string> =
    ResultCe {
        if not ok then
            return! Ok "wrong payload"
        else
            return { Code = 1 }
    }
'@ "CCS0001" ":1:1"

# RT05a: Cardinal Sin #9 equivalent spellings for BUG-053 and BUG-062
Test-CheckOnly "RT05a_CardinalSin9Spellings" @'
module Rt05a

let searchAlt1 (hLen: int) (nLen: int) : bool =
    require (hLen >= 0 && nLen >= 0)
    if nLen <= 0 then true
    elif hLen < nLen then false
    else
        let limit = 1 + (hLen - nLen)
        let mutable i = 0
        while i < limit do
            invariant (i >= 0 && i <= limit)
            decreases (limit - i)
            i <- i + 1
        i = limit

let scanMut (at: int) (len: int) (flag: bool) : int =
    require (at >= 0 && at < len)
    ensure fun r -> r > at && r <= len
    let mutable nextAt = at
    let p0 = if len >= at + 2 then at + 2 else len
    prove (p0 >= at + 1 && p0 <= len)
    nextAt <-
        if flag then p0
        elif len > at + 1 then at + 1
        else len
    nextAt
'@

# RT05b: Negative soundness — broken BUG-062 branch (`else at`) MUST be rejected
Test-NegDiag "RT05b_IfElifBrokenEnsureRefuted" @'
module Rt05b

let badScan (at: int) (len: int) (flag: bool) : int =
    require (at >= 0 && at < len)
    ensure fun r -> r > at && r <= len
    let nextAt =
        if flag then len
        else at
    nextAt
'@ "CCS848[23]"

# @spec-test: rule.width-inference.no-silent-overflow@0234
Test-NegDiag "RT06_RejectImplicitSignedWrap" @'
module Overflow
let wrap () : int =
    let maxI64 = 9223372036854775807
    maxI64 + 1
'@ "CCS8012|CLEF3064"

# RT06: Native and JSIR parity at the representable boundaries.
Test-DualRun "RT06_Jsir64BitEdgeParity" @'
module Rt06

let bigOps (seed: int) : int =
    let maxI64 = 9223372036854775807
    let minI64 = (-maxI64) - 1
    let back = (maxI64 - 1) + 1
    let nearMin = minI64 + 1
    let shl62 = 1 <<< 62
    let shr62 = shl62 >>> 62
    let negShr = (-1) >>> 5
    let huge = 7008389123564042227
    let negDiv = (-huge) / 1000
    let negMod = (-huge) % 1000
    let normIdx = huge - 7008389123564042225
    let arr = [ 10; 20; 30; 40 ]
    let v = arr.[normIdx]
    let cmpOk = if 42 < huge && huge > 42 && back = maxI64 && nearMin = -maxI64 && shr62 = 1 && negShr = -1 then 1 else 0
    (negDiv &&& 255) + (negMod ||| 0) + v + cmpOk + (~~~0) + seed

[<EntryPoint>]
let main (_: string array) : int =
    let r = bigOps 7
    let flt = 3.5 + 2.25
    let fltOk = if flt > 5.7 && flt < 5.8 then 1 else 0
    Console.writeln $"{Format.int r}|{Format.int fltOk}"
    0
'@ "56|1"

# RT07: Negative soundness — BUG-056 witness reclamation MUST NOT skip broken type invariants on records
Test-NegDiag "RT07_ClosedSetRecordTypeInvStillChecked" @'
module Rt07

type Tag1 = | Tag1
type Tag2 = | Tag2
type PosPart<'T> =
    { Code: int }
    invariant fun p -> (p.Code > 0)

let badAttr<'T when 'T : (Tag1 | Tag2)> () : PosPart<'T> =
    { Code = 0 }
'@ "CCS848[23]"

# RT08: Negative float literal, scientific float literal, and escaped string literal in Dual Native + JSIR
Test-DualRun "RT08_LiteralNegSciAndEscStr" @'
module Rt08

let literal NEG_PI = -3.14159
let literal EPS = 1e-3
let literal ESC = "a\"b"

[<EntryPoint>]
let main (_: string array) : int =
    let x = NEG_PI + EPS
    let ok = if x < -3.14 && x > -3.15 then 1 else 0
    Console.writeln $"{ESC}|{Format.int ok}"
    0
'@ 'a"b|1'

# RT09: Nested module missing member names member, never cascades Undefined 'Outer'
Test-NegDiag "RT09_NestedModMissingMember" @'
module Rt09

module Outer =
    let ok (x: int) : int = x

let bad () : int = Outer.nope 1
'@ "nope" "Undefined value or identifier \('Outer'\)"

# RT10: Module-qualified zero-arg empty array stored in record field (FieldKind.ModZeroArgFn)
Test-NativeRun "RT10_ModZeroArgArrInRecordField" @'
module Rt10

module Sentinels =
    let emptySlots : int array = Array.zeroCreate 0

type Op = { Id: int; Slots: int array }

let mk (id: int) : Op = { Id = id; Slots = Sentinels.emptySlots }

[<EntryPoint>]
let main (_: string array) : int =
    let op = mk 12
    Console.writeln (Format.int (op.Id + op.Slots.Length))
    0
'@ "12"

# RT11a: Chained unparenthesized `|> fun` + `|> id` in Dual Native + JSIR
Test-DualRun "RT11a_ChainedPipeFunId" @'
module Rt11a

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        5
        |> fun x -> x + 2
        |> id
        |> fun y -> y * 3
    Console.writeln (Format.int r)
    0
'@ "21"

# RT11b: Negative soundness — div-by-zero inside callee-position piped lambda MUST be caught
Test-NegDiag "RT11b_CalleeLambdaDivZero" @'
module Rt11b

let bad (x: int) : int =
    x |> fun y -> y / 0
'@ "CCS835[01]|CCS848[23]|Division"

# RT11c: Negative soundness — nested piped lambda false prove MUST be caught
Test-NegDiag "RT11c_NestedCalleeLambdaFalseProve" @'
module Rt11c

let bad (a: int) (b: int) : int =
    a |> fun x -> b |> fun y ->
        prove (x = y)
        y
'@ "CCS848[23]"

Write-Host ""
Write-Host "Backlog Red-Team Summary: passed=$passed, failed=$failed (total=$($passed + $failed))" -ForegroundColor $(if ($failed -eq 0) { "Green" } else { "Yellow" })
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
if ($Strict -and $failed -gt 0) { exit 1 }
exit 0
