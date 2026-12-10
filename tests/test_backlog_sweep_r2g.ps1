# Spec-Verbatim Red-to-Green Battery for Open Backlog (BUG-047..BUG-053, BUG-055..BUG-058, BUG-062, BUG-065..BUG-068)
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_backlog_r2g_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp -Force | Out-Null

$passed = 0
$failed = 0

function Record-Result([string]$Name, [bool]$Ok, [string]$Detail) {
    if ($Ok) {
        Write-Host "  [PASS] $Name"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $Name :: $Detail"
        $script:failed++
    }
}

function Run-Proc([string]$Exe, [string[]]$ArgList, [int]$TimeoutMs = 30000) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($TimeoutMs)) {
        try { $p.Kill() } catch {}
        return [pscustomobject]@{ ExitCode = -1; Stdout = ""; Stderr = "TIMEOUT" }
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Test-CheckOnly([string]$Name, [string]$Code, [switch]$AllowWarnings) {
    $f = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($f, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $f, "--check-only", "--analysis", "--no-cache")
    $all = "$($r.Stdout)`n$($r.Stderr)"
    $hasWarn = (-not $AllowWarnings) -and ($all -match "warning\[CCS")
    if ($r.ExitCode -eq 0 -and -not $hasWarn) {
        Record-Result $Name $true ""
    } else {
        $snip = ($all.Trim() -split "`r?`n" | Select-Object -First 6) -join " | "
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
    if ($rr.ExitCode -eq 0 -and $got -eq $ExpectedOut) {
        Record-Result $Name $true ""
    } else {
        Record-Result $Name $false "run rc=$($rr.ExitCode) got='$got' exp='$ExpectedOut' err=$($rr.Stderr)"
    }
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
    if ($rrJ.ExitCode -eq 0 -and $gotJ -eq $ExpectedOut) {
        Record-Result $Name $true ""
    } else {
        Record-Result $Name $false "jsir run rc=$($rrJ.ExitCode) got='$gotJ' exp='$ExpectedOut' err=$($rrJ.Stderr)"
    }
}

function Test-NegDiag([string]$Name, [string]$Code, [string]$MustMatchRegex, [string]$MustNotMatchRegex = "") {
    $f = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($f, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $f, "--check-only", "--analysis", "--no-cache")
    $all = "$($r.Stdout)`n$($r.Stderr)"
    $okExit = $r.ExitCode -ne 0
    $okMatch = $all -match $MustMatchRegex
    $okNot = ($MustNotMatchRegex -eq "") -or (-not ($all -match $MustNotMatchRegex))
    if ($okExit -and $okMatch -and $okNot) {
        Record-Result $Name $true ""
    } else {
        $snip = ($all.Trim() -split "`r?`n" | Select-Object -First 6) -join " | "
        Record-Result $Name $false "rc=$($r.ExitCode) match=$okMatch notMatch=$okNot :: $snip"
    }
}

Write-Host "=== Backlog R2G Suite (16 Open Bugs) using $ClefExe ==="

# BUG-047: Generic Run<'Tag> returning concrete ViewNode inside [<CeBuilder; CeFlatYield; CeImplicitYield>] + [<CeExtends>]
Test-NativeRun "BUG047_GenericRunImplicitYield" @'
module Bug047

type DivTag = | DivTag
type BtnTag = | BtnTag
type ViewNode = { TagId: int; ChildSum: int }
type ElAcc<'Tag> = { TagId: int; mutable Sum: int }

[<CeBuilder; CeFlatYield; CeImplicitYield>]
module ElementBase =
    let Yield (acc: ElAcc<'Tag>) (child: ViewNode) : unit =
        acc.Sum <- acc.Sum + child.TagId + child.ChildSum
    let Run<'Tag> (acc: ElAcc<'Tag>) : ViewNode =
        { TagId = acc.TagId; ChildSum = acc.Sum }

[<CeBuilder; CeFlatYield; CeImplicitYield; CeExtends(ElementBase)>]
module div =
    let Init () : ElAcc<DivTag> = { TagId = 10; Sum = 0 }

[<CeBuilder; CeFlatYield; CeImplicitYield; CeExtends(ElementBase)>]
module button =
    let Init () : ElAcc<BtnTag> = { TagId = 3; Sum = 0 }

let build () : ViewNode =
    div {
        button { () }
        button { () }
    }

[<EntryPoint>]
let main (_: string array) : int =
    let v = build ()
    Console.writeln (Format.int (v.TagId + v.ChildSum))
    0
'@ "16"

# BUG-048: Generic CE op forwarding type parameters ('Tag, 'V) to another generic closed-set callee
Test-NativeRun "BUG048_GenericCeOpForwarding" @'
module Bug048

type BtnTag = | BtnTag
type ElAcc<'Tag> = { mutable Acc: int }

let score<'V when 'V : (int | string)> (v: 'V) : int =
    match 'V with
    | int -> v
    | string -> v.Length

let applyPart<'Tag, 'V when 'V : (int | string)> (acc: ElAcc<'Tag>) (v: 'V) : unit =
    acc.Acc <- acc.Acc + score<'V> v

[<CeBuilder; CeFlatYield>]
module btn =
    let Init () : ElAcc<BtnTag> = { Acc = 0 }
    [<CustomOperation("addVal")>]
    let AddVal<'Tag, 'V when 'V : (int | string)> (acc: ElAcc<'Tag>) (v: 'V) : unit =
        applyPart<'Tag, 'V> acc v
    let Run (acc: ElAcc<BtnTag>) : int = acc.Acc

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        btn {
            addVal 10
            addVal "hello"
        }
    Console.writeln (Format.int r)
    0
'@ "15"

# BUG-049: Closed-set array meet & phantom generalization (`let fieldAttrs = Part.batch [ name "email"; disabled false ]`) + generic implicit yield
Test-NativeRun "BUG049_ClosedSetArrayMeetAndBatch" @'
module Bug049

type ButtonTag = | ButtonTag
type InputTag = | InputTag
type DivTag = | DivTag

type FormControlTag<'T when 'T : (ButtonTag | InputTag)> = 'T
type NamedTag<'T when 'T : (ButtonTag | InputTag | DivTag)> = 'T

type Part<'Tag> = { Code: int }

let name<'Tag> (s: string) : Part<NamedTag<'Tag>> =
    { Code = s.Length }

let disabled<'Tag> (flag: bool) : Part<FormControlTag<'Tag>> =
    { Code = if flag then 100 else 1 }

module Part =
    let batch<'Tag> (parts: Part<'Tag> array) : Part<'Tag> =
        let mutable total = 0
        let mutable i = 0
        while i < parts.Length do
            total <- total + parts.[i].Code
            i <- i + 1
        { Code = total }

type ViewNode = { Score: int }
type ElAcc = { mutable Score: int }

let show<'T when 'T : (ViewNode | int)> (cond: bool) (v: 'T) : ViewNode =
    match 'T with
    | ViewNode -> if cond then v else { Score = 0 }
    | int -> if cond then { Score = v } else { Score = 0 }

[<CeBuilder; CeFlatYield; CeImplicitYield>]
module button =
    let Init (parts: Part<ButtonTag> array) : ElAcc =
        let mutable s = 0
        let mutable i = 0
        while i < parts.Length do
            s <- s + parts.[i].Code
            i <- i + 1
        { Score = s }
    let Yield (acc: ElAcc) (child: ViewNode) : unit =
        acc.Score <- acc.Score + child.Score
    let Run (acc: ElAcc) : ViewNode = { Score = acc.Score }

[<EntryPoint>]
let main (_: string array) : int =
    let fieldAttrs = Part.batch [ name "email"; disabled false ]
    let v =
        button [ fieldAttrs; Part.batch [ name "go"; disabled true ] ] {
            show true 7
        }
    Console.writeln (Format.int v.Score)
    0
'@ "115"

# BUG-050: Beta-inlined Return preserves Result<'T, string> error type in unannotated let
Test-NativeRun "BUG050_BetaInlineReturnResultErrTy" @'
module Bug050

[<CeBuilder>]
module ResultCe =
    let Bind (m: Result<'A, string>) (f: 'A -> Result<'B, string>) : Result<'B, string> =
        match m with
        | Ok a -> f a
        | Error e -> Error e
    let Return (x: 'T) : Result<'T, string> = Ok x
    let ReturnFrom (m: Result<'T, string>) : Result<'T, string> = m

let step (x: int) : Result<int, string> =
    if x > 0 then Ok (x + 1) else Error "neg"

let unannotCheck () =
    ResultCe {
        let! a = step 41
        return a
    }

[<EntryPoint>]
let main (_: string array) : int =
    match unannotCheck () with
    | Ok v -> Console.writeln (Format.int v)
    | Error e -> Console.writeln e
    0
'@ "42"

# BUG-051: [<CeExtends>] with > 1024 total inherited ops (35 builders x 35 ops = 1225 > SYM_CE_OP_CAP)
$sb51 = New-Object System.Text.StringBuilder
[void]$sb51.AppendLine("module Bug051")
[void]$sb51.AppendLine("type Acc = { mutable V: int }")
[void]$sb51.AppendLine("[<CeBuilder; CeFlatYield>]")
[void]$sb51.AppendLine("module BaseEl =")
for ($k = 1; $k -le 35; $k++) {
    [void]$sb51.AppendLine("    [<CustomOperation(`"op$k`")>]")
    [void]$sb51.AppendLine("    let Op$k (a: Acc) (x: int) : unit = a.V <- a.V + x")
}
[void]$sb51.AppendLine("    let Run (a: Acc) : int = a.V")
for ($b = 1; $b -le 35; $b++) {
    [void]$sb51.AppendLine("[<CeBuilder; CeFlatYield; CeExtends(BaseEl)>]")
    [void]$sb51.AppendLine("module tag$b =")
    [void]$sb51.AppendLine("    let Init () : Acc = { V = $b }")
}
[void]$sb51.AppendLine("[<EntryPoint>]")
[void]$sb51.AppendLine("let main (_: string array) : int =")
[void]$sb51.AppendLine("    let r = tag35 { op35 7 }")
[void]$sb51.AppendLine("    Console.writeln (Format.int r)")
[void]$sb51.AppendLine("    0")
Test-NativeRun "BUG051_CeExtendsOver1024Ops" ($sb51.ToString()) "42"

# BUG-052: `return! Error $"..."` inside monadic CE `if/else` infers enclosing Result<Report, string>
Test-NativeRun "BUG052_ReturnBangErrorInterpStr" @'
module Bug052

type Report = { Code: int }

[<CeBuilder>]
module ResultCe =
    let Bind (m: Result<'A, string>) (f: 'A -> Result<'B, string>) : Result<'B, string> =
        match m with
        | Ok a -> f a
        | Error e -> Error e
    let Return (x: 'T) : Result<'T, string> = Ok x
    let ReturnFrom (m: Result<'T, string>) : Result<'T, string> = m

let checkAdmit (ok: bool) (code: int) : Result<Report, string> =
    ResultCe {
        if not ok then
            return! Error $"bad {code}"
        else
            return { Code = code }
    }

[<EntryPoint>]
let main (_: string array) : int =
    match checkAdmit false 7 with
    | Ok r -> Console.writeln (Format.int r.Code)
    | Error e -> Console.writeln e
    0
'@ "bad 7"

# BUG-053: `elif nLen > hLen then false else let limit = hLen - nLen + 1; while i < limit do invariant (i >= 0 && i <= limit)`
Test-CheckOnly "BUG053_ElifNegatedLinearDiffLoopEntry" @'
module Bug053

let search (hLen: int) (nLen: int) : bool =
    require (hLen >= 0 && nLen >= 0)
    if nLen <= 0 then true
    elif nLen > hLen then false
    else
        let limit = hLen - nLen + 1
        let mutable i = 0
        while i < limit do
            invariant (i >= 0 && i <= limit)
            decreases (limit - i)
            i <- i + 1
        i = limit
'@

# BUG-055: JSIR 64-bit `int` multiplication & bitwise precision parity with native `i64`
Test-DualRun "BUG055_Jsir64BitIntParity" @'
module Bug055

let fnv64 (x: int) : int =
    let basis = 1469598103934665603
    let prime = 1099511628211
    let h1 = (basis ^^^ x) * prime
    let h2 = (h1 ^^^ (h1 >>> 33)) * prime
    h2

[<EntryPoint>]
let main (_: string array) : int =
    let a = fnv64 42
    let b = fnv64 43
    let diff = if a <> b then 1 else 0
    Console.writeln $"{Format.int a}|{Format.int b}|{Format.int diff}"
    0
'@ "7008389123564042227|7011659071146530966|1"

# BUG-056: Large closed-set alias (40 members x 60 generic fns = 2400 > SYM_CS_MEM_CAP=2048)
$sb56 = New-Object System.Text.StringBuilder
[void]$sb56.AppendLine("module Bug056")
$tNames = @()
for ($i = 1; $i -le 40; $i++) {
    [void]$sb56.AppendLine("type Tag$i = | Tag$i")
    $tNames += "Tag$i"
}
[void]$sb56.AppendLine("type BigElTag<'T when 'T : ($($tNames -join ' | '))> = 'T")
[void]$sb56.AppendLine("type Part<'T> = { Code: int }")
for ($f = 1; $f -le 60; $f++) {
    [void]$sb56.AppendLine("let attr$f<'T> (x: int) : Part<BigElTag<'T>> = { Code = x + $f }")
}
[void]$sb56.AppendLine("[<EntryPoint>]")
[void]$sb56.AppendLine("let main (_: string array) : int =")
[void]$sb56.AppendLine("    let p : Part<Tag40> = attr60<Tag40> 2")
[void]$sb56.AppendLine("    Console.writeln (Format.int p.Code)")
[void]$sb56.AppendLine("    0")
Test-NativeRun "BUG056_LargeClosedSetAliasComposition" ($sb56.ToString()) "62"

# BUG-057: `[<Literal>]` float & string constants
Test-DualRun "BUG057_LiteralFloatAndString" @'
module Bug057

let [<Literal>] PI = 3.14159265358979323846
let [<Literal>] GREET = "hello"

let area (r: float) : float = PI * r * r

[<EntryPoint>]
let main (_: string array) : int =
    let a = area 2.0
    let ok = if a > 12.56 && a < 12.57 then 1 else 0
    Console.writeln $"{GREET}|{Format.int ok}"
    0
'@ "hello|1"

# BUG-058: Missing module member diagnostic names member instead of `Undefined value or identifier ('Mod')`
Test-NegDiag "BUG058_MissingModuleMemberDiag" @'
module Bug058

module Dom =
    let setClass (x: int) : int = x + 1

let f () : int = Dom.toggleClass 1
'@ "toggleClass" "Undefined value or identifier \('Dom'\)"

# BUG-062: ProofKernel joins relational bounds across `if/elif/else` expression values
Test-CheckOnly "BUG062_IfElifElseRelationalBoundsJoin" @'
module Bug062

let scanNext (at: int) (len: int) (flag: bool) : int =
    require (at >= 0 && at < len)
    ensure fun r -> r > at && r <= len
    let p0 = if at + 2 <= len then at + 2 else len
    prove (p0 >= at + 1 && p0 <= len)
    let nextAt =
        if flag then p0
        elif at + 1 < len then at + 1
        else len
    nextAt
'@

# BUG-065: Zero-arg `Array.zeroCreate 0` stored in record field compiles cleanly without memref<?xi8> vs memref<?xi64> mismatch
Test-NativeRun "BUG065_ZeroArgArrInRecordField" @'
module Bug065

let emptyRefSlot : int array = Array.zeroCreate 0

type PartOp = { Tag: int; RefSlot: int array }

let makeOp (t: int) : PartOp =
    { Tag = t; RefSlot = emptyRefSlot }

[<EntryPoint>]
let main (_: string array) : int =
    let op = makeOp 9
    Console.writeln (Format.int (op.Tag + op.RefSlot.Length))
    0
'@ "9"

# BUG-066: Unparenthesized `|> fun x -> ...` parses and runs cleanly
Test-NativeRun "BUG066_UnparenPipeFun" @'
module Bug066

[<Struct>]
type Bolder =
    {
        P1: array<int>
        P2: array<int>
    }
    invariant fun x -> (x.P1.Length = x.P2.Length)

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        {
            P1 = [ 1; 2 ]
            P2 = [ 3; 4 ]
        }
        |> fun x -> x
        |> fun x -> x.P1.Length + x.P2.Length
    Console.writeln (Format.int r)
    0
'@ "4"

# BUG-067: Polymorphic builtin `id : 'T -> 'T` works across int, string, records on Native & JSIR
Test-DualRun "BUG067_BuiltinId" @'
module Bug067

type Pt = { X: int; Y: int }

[<EntryPoint>]
let main (_: string array) : int =
    let a = 42 |> id
    let s = "ok" |> id
    let p = { X = 3; Y = 4 } |> id
    Console.writeln $"{Format.int a}|{s}|{Format.int (p.X + p.Y)}"
    0
'@ "42|ok|7"

# BUG-068: Soundness Hole — callee-position `NodeKind.Lambda` (`x |> (fun y -> ...)`) MUST check type invariants & contracts
Test-NegDiag "BUG068_CalleeLambdaTypeInvariant" @'
module Bug068

[<Struct>]
type Bolder =
    {
        P1: array<int>
        P2: array<int>
    }
    invariant fun x -> (x.P1.Length = x.P2.Length)

do
    {
        P1 = [ ]
        P2 = [ ]
    }
    |> (fun x -> { x with P1 = [ 5 ] })
    |> ignore
'@ "CCS848[23]"

Test-NegDiag "BUG068b_CalleeLambdaProveRefuted" @'
module Bug068b

let f (n: int) : int =
    n |> (fun x ->
        prove (x > 0)
        x)
'@ "CCS848[23]"

Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "Backlog R2G Summary: passed=$passed, failed=$failed (total=$($passed + $failed))"
if ($Strict -and $failed -gt 0) { exit 1 }
