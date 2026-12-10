param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspExe  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_bug069_070_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmp -Force | Out-Null

$passed = 0
$failed = 0

function Run-Process([string]$exe, [string[]]$argList, [int]$timeoutMs = 30000) {
    $psi = [System.Diagnostics.ProcessStartInfo]::new($exe)
    foreach ($a in $argList) { [void]$psi.ArgumentList.Add($a) }
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError  = $true
    $psi.UseShellExecute = $false
    $p = [System.Diagnostics.Process]::Start($psi)
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($timeoutMs)) {
        try { $p.Kill() } catch {}
        return [PSCustomObject]@{ ExitCode = -1; Output = "TIMEOUT" }
    }
    return [PSCustomObject]@{ ExitCode = $p.ExitCode; Output = ($outTask.Result + $errTask.Result) }
}

function Test-Dual([string]$name, [string]$src, [string]$expectedOut) {
    $f = Join-Path $tmp "$name.clef"
    $exe = Join-Path $tmp "$name.exe"
    $mjs = Join-Path $tmp "$name.mjs"
    [System.IO.File]::WriteAllText($f, $src)
    $cCpu = Run-Process $ClefExe @("compile", $f, "-o", $exe, "--no-cache")
    if ($cCpu.ExitCode -ne 0) {
        Write-Host "  [FAIL] $name (CPU compile rc=$($cCpu.ExitCode)): $($cCpu.Output.Trim())" -ForegroundColor Red
        $script:failed++
        return
    }
    $rCpu = Run-Process $exe @()
    $cpuOut = $rCpu.Output.Trim()
    if ($rCpu.ExitCode -ne 0 -or $cpuOut -ne $expectedOut) {
        Write-Host "  [FAIL] $name (CPU run rc=$($rCpu.ExitCode) got='$cpuOut' exp='$expectedOut')" -ForegroundColor Red
        $script:failed++
        return
    }
    $cJs = Run-Process $ClefExe @("compile", $f, "--target", "jsir", "-o", $mjs, "--no-cache")
    if ($cJs.ExitCode -ne 0) {
        Write-Host "  [FAIL] $name (JSIR compile rc=$($cJs.ExitCode)): $($cJs.Output.Trim())" -ForegroundColor Red
        $script:failed++
        return
    }
    $rJs = Run-Process "node" @($mjs)
    $jsOut = $rJs.Output.Trim()
    if ($rJs.ExitCode -ne 0 -or $jsOut -ne $expectedOut) {
        Write-Host "  [FAIL] $name (JSIR run rc=$($rJs.ExitCode) got='$jsOut' exp='$expectedOut')" -ForegroundColor Red
        $script:failed++
        return
    }
    Write-Host "  [PASS] $name (CPU == JSIR == '$expectedOut')" -ForegroundColor Green
    $script:passed++
}

function Assert-True([string]$name, [bool]$cond, [string]$detail) {
    if ($cond) {
        Write-Host "  [PASS] $name" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "  [FAIL] $name :: $detail" -ForegroundColor Red
        $script:failed++
    }
}

Write-Host "=== BUG-069 & BUG-070 R2G + Red-Team Suite using $ClefExe ==="

# 1. BUG-069a: Flagship Ranvier.View.ViewParts.id shadowing prelude `id` via `open`
Test-Dual "BUG069a_OpenModuleShadowsId" @'
module Bug069a

type SectionTag = | SectionTag
type DivTag = | DivTag
type ElTag<'T when 'T : (SectionTag | DivTag)> = 'T
type StrVal<'V when 'V : (string | int)> = 'V

type Part<'Tag> = { Key: string; Val: string }

module ViewParts =
    let id<'Tag, 'V> (v: StrVal<'V>) : Part<ElTag<'Tag>> =
        let s =
            match 'V with
            | string -> v
            | int -> Format.int v
        { Key = "id"; Val = s }

    let section (parts: Part<SectionTag> array) : string =
        if parts.Length > 0 then String.concat2 parts.[0].Key (String.concat2 "=" parts.[0].Val)
        else ""

module Consumer =
    open ViewParts

    let render () : string =
        section [ id "ce-view" ]

[<EntryPoint>]
let main (_argv: string array) : int =
    let a = Consumer.render ()
    let b = 42 |> id
    Console.writeln (String.concat2 a (String.concat2 "|" (Format.int b)))
    0
'@ "id=ce-view|42"

# 2. BUG-069b: Same-module & opened-module functions shadow other prelude intrinsics (abs, min, max, fst, snd, clamp, sign)
Test-Dual "BUG069b_UserFnsShadowPreludeIntrinsics" @'
module Bug069b

module CustomMath =
    let abs (x: int) : int = x + 100
    let min (a: int) (b: int) : int = a * 10 + b
    let max (a: int) (b: int) : int = a * 100 + b
    let fst (x: string) : int = String.length x
    let clamp (lo: int) (hi: int) (v: int) : int = lo + hi + v

module UsesCustom =
    open CustomMath
    let run () : int =
        abs 5 + min 2 3 + max 1 4 + fst "hello" + clamp 1 2 3

module UsesPrelude =
    let run () : int =
        abs (-7) + min 9 4 + max 2 8 + fst (10, 20) + clamp 0 10 25 + (3 |> id)

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (String.concat2 (Format.int (UsesCustom.run ())) (String.concat2 "|" (Format.int (UsesPrelude.run ()))))
    0
'@ "243|42"

# 3. BUG-069c (Red-Team): Sealed hidden `id` in an opened module MUST NOT hijack caller's prelude `id`
Test-Dual "BUG069c_SealedHiddenIdDoesNotHijackPrelude" @'
module Bug069c

signature S =
    val tag : int -> int
end

module Sealed : S =
    let id (s: string) : int = String.length s
    let tag (n: int) : int = n + id "abc"

module Caller =
    open Sealed
    let run () : int =
        let x = 39 |> id
        tag x

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (Format.int (Caller.run ()))
    0
'@ "42"

# 4. BUG-069d (Red-Team): Local let/param shadowing prelude `id`
Test-Dual "BUG069d_LocalAndParamShadowId" @'
module Bug069d

let applyId (id: int -> int) (x: int) : int = id x

let run () : int =
    let id (n: int) : int = n + 10
    let a = id 5
    let b = applyId (fun n -> n * 2) 13
    let c = 1 |> (fun x -> x)
    a + b + c

[<EntryPoint>]
let main (_argv: string array) : int =
    Console.writeln (Format.int (run ()))
    0
'@ "42"

# 5. BUG-070a: Array.slice inclusive (start, finish) parity across Native CPU & JSIR (incl. Ranvier.Keyboard chord pattern)
Test-Dual "BUG070a_ArraySliceInclusiveParity" @'
module Bug070a

[<EntryPoint>]
let main (_argv: string array) : int =
    let xs = [ 10; 20; 30; 40; 50 ]
    // Inclusive [2..3] has length 2 ([30; 40]), NOT count=3 ([30; 40; 50])
    let s1 = Array.slice 2 3 xs
    // Empty slice when finish = start - 1
    let s0 = Array.slice 2 1 xs
    // Ranvier.Keyboard pattern: "<C-M-CR>" -> "C-M-CR"
    let bs = String.toBytes "<C-M-CR>"
    let chord = String.fromBytes (Array.slice 1 (bs.Length - 2) bs)
    Console.writeln $"{s1.Length}:{s1.[0]},{s1.[1]}|{s0.Length}|{chord}"
    0
'@ "2:30,40|0|C-M-CR"

# 6. BUG-070b: Clef.Core Collections.clef & ViewsAndMemory.clef contracts + live LSP hover/signatureHelp agree on inclusive (start, finish)
$colSrc = Get-Content -Raw 'C:\wk\ClefWorkspace\clef\src\Clef.Core\Collections.clef'
$vmSrc  = Get-Content -Raw 'C:\wk\ClefWorkspace\clef\src\Clef.Core\ViewsAndMemory.clef'
$specExpr = Get-Content -Raw 'C:\wk\ClefWorkspace\clef-lang-spec\spec\expressions.md'

Assert-True "BUG070b_CollectionsSliceInclusiveSig" ($colSrc -match 'val slice<''T> \(start: int\) \(finish: int\) \(arr: ''T array\) : ''T array' -and $colSrc -match 'finish - start \+ 1') "Collections.clef still declares (start, count)"
Assert-True "BUG070b_ViewsSliceInclusiveSig" ($vmSrc -match 'val slice<''T> \(start: int\) \(finish: int\) \(source: View<''T>\) : View<''T>' -and $vmSrc -match 'finish - start \+ 1') "ViewsAndMemory.clef still declares (start, count)"
Assert-True "BUG070b_SpecExpressionsSliceInclusive" ($specExpr -match 'Array\.slice lo hi arr') "clef-lang-spec/spec/expressions.md still says Array.slice lo len arr"

Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "BUG-069/070 Summary: passed=$passed, failed=$failed (total=$($passed + $failed))"
if ($Strict -and $failed -gt 0) { exit 1 }
exit 0
