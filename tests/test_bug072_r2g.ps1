# Locked Red-to-Green + Adversarial Test Suite for BUG-072
# (CeElaborator [<CeImplicitYield>] unqualified sibling / opened module function calls)
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_bug072_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

function Assert-Test {
    param([string]$Name, [scriptblock]$Body)
    try {
        $err = & $Body
        if ($null -eq $err -or $err -eq "") {
            Write-Host "  [PASS] $Name" -ForegroundColor Green
            $script:pass++
        } else {
            Write-Host "  [FAIL] $Name :: $err" -ForegroundColor Red
            $script:fail++
        }
    } catch {
        Write-Host "  [FAIL] $Name :: EXCEPTION $($_.Exception.Message)" -ForegroundColor Red
        $script:fail++
    }
}

function Run-CheckNoWarnAndParity {
    param([string]$Tag, [string]$Src, [string]$Expected)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))

    # 1. Check-only + analysis (0 errors, 0 CCS0020 warnings, 0 violated)
    $chkOut = (& $ClefExe compile $f --check-only --analysis --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "check-only failed: $chkOut" }
    if ($chkOut -match "CCS0020|warning\[") { return "unexpected warning (CCS0020 / discarded child): $chkOut" }
    if ($chkOut -match "[1-9]\d*\s+violated" -or $chkOut -notmatch "sat:\s*0") { return "analysis violated: $chkOut" }

    # 2. Native CPU compile & run
    $exe = Join-Path $tmpDir "$Tag.exe"
    $cpuBuild = (& $ClefExe compile $f -o $exe --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "CPU compile failed: $cpuBuild" }
    $cpuOut = ((& $exe 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "CPU run exit=$LASTEXITCODE out=$cpuOut" }

    # 3. JSIR compile & run under Node
    $mjs = Join-Path $tmpDir "$Tag.mjs"
    $jsBuild = (& $ClefExe compile $f --target jsir -o $mjs --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "JSIR compile failed: $jsBuild" }
    $jsOut = ((& node $mjs 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "JSIR run exit=$LASTEXITCODE out=$jsOut" }

    if ($cpuOut -ne $Expected) { return "CPU mismatch: expected '$Expected', got '$cpuOut'" }
    if ($jsOut -ne $Expected) { return "JSIR mismatch: expected '$Expected', got '$jsOut'" }
    return ""
}

Write-Host "=== BUG-072 R2G Suite using $ClefExe ==="

# 1. BUG072a: Exact repro — nested module sibling function called unqualified inside [<CeImplicitYield>] CE
Assert-Test "BUG072a_NestedModSiblingImplicitYield" {
    $src = @'
module TestBug072a

type ViewNode = { Tag: int; Sum: int }
type NavAcc = { Data: int array }

[<CeFlatYield; CeImplicitYield>]
module nav =
    let Init () : NavAcc = { Data = Array.zeroCreate 2 }
    let YieldInto (acc: NavAcc) (child: ViewNode) : unit =
        acc.Data.[0] <- acc.Data.[0] + 1
        acc.Data.[1] <- acc.Data.[1] + child.Sum
    let Run (acc: NavAcc) : ViewNode = { Tag = acc.Data.[0]; Sum = acc.Data.[1] }

module DashboardsApp =
    let navButton (idx: int) (weight: int) : ViewNode =
        { Tag = idx; Sum = weight }

    let create () : ViewNode =
        nav {
            navButton 0 10
            navButton 1 20
            navButton 2 30
        }

[<EntryPoint>]
let main (argv: string array) : int =
    let r = DashboardsApp.create ()
    Console.writeln $"{Format.int r.Tag}:{Format.int r.Sum}"
    0
'@
    Run-CheckNoWarnAndParity "bug072a" $src "3:60"
}

# 2. BUG072b: Opened module helper called unqualified inside [<CeImplicitYield>] CE (both top-level & nested module)
Assert-Test "BUG072b_OpenedModHelperImplicitYield" {
    $src = @'
module TestBug072b

type ViewNode = { Tag: int; Sum: int }
type NavAcc = { Data: int array }

[<CeFlatYield; CeImplicitYield>]
module nav =
    let Init () : NavAcc = { Data = Array.zeroCreate 2 }
    let YieldInto (acc: NavAcc) (child: ViewNode) : unit =
        acc.Data.[0] <- acc.Data.[0] + 1
        acc.Data.[1] <- acc.Data.[1] + child.Sum
    let Run (acc: NavAcc) : ViewNode = { Tag = acc.Data.[0]; Sum = acc.Data.[1] }

module UiHelpers =
    let badge (w: int) : ViewNode = { Tag = 1; Sum = w }

module Page =
    open UiHelpers
    let build () : ViewNode =
        nav {
            badge 7
            badge 8
        }

[<EntryPoint>]
let main (argv: string array) : int =
    let r = Page.build ()
    Console.writeln $"{Format.int r.Tag}:{Format.int r.Sum}"
    0
'@
    Run-CheckNoWarnAndParity "bug072b" $src "2:15"
}

# 3. BUG072c: Nested module sibling shadows top-level function with different return type
Assert-Test "BUG072c_NestedModShadowsTopLevel" {
    $src = @'
module TestBug072c

type ViewNode = { Tag: int; Sum: int }
type NavAcc = { Data: int array }

[<CeFlatYield; CeImplicitYield>]
module nav =
    let Init () : NavAcc = { Data = Array.zeroCreate 2 }
    let YieldInto (acc: NavAcc) (child: ViewNode) : unit =
        acc.Data.[0] <- acc.Data.[0] + 1
        acc.Data.[1] <- acc.Data.[1] + child.Sum
    let Run (acc: NavAcc) : ViewNode = { Tag = acc.Data.[0]; Sum = acc.Data.[1] }

// Top-level `item` returns int (not implicitly yielded by `nav`)
let item (n: int) : int = n * 2

module CardApp =
    // Sibling `item` shadows top-level `item` and returns ViewNode!
    let item (n: int) : ViewNode = { Tag = 1; Sum = n + 100 }
    let build () : ViewNode =
        nav {
            item 5
            item 6
        }

[<EntryPoint>]
let main (argv: string array) : int =
    let r = CardApp.build ()
    let t = item 4
    Console.writeln $"{Format.int r.Tag}:{Format.int r.Sum}|{Format.int t}"
    0
'@
    Run-CheckNoWarnAndParity "bug072c" $src "2:211|8"
}

# 4. BUG072d: Zero-arg sibling helper (NodeKind.Var) + qualified zero-arg helper (NodeKind.Field) + later open precedence
Assert-Test "BUG072d_ZeroArgAndOpenPrecedence" {
    $src = @'
module TestBug072d

type ViewNode = { Tag: int; Sum: int }
type NavAcc = { Data: int array }

[<CeFlatYield; CeImplicitYield>]
module nav =
    let Init () : NavAcc = { Data = Array.zeroCreate 2 }
    let YieldInto (acc: NavAcc) (child: ViewNode) : unit =
        acc.Data.[0] <- acc.Data.[0] + 1
        acc.Data.[1] <- acc.Data.[1] + child.Sum
    let Run (acc: NavAcc) : ViewNode = { Tag = acc.Data.[0]; Sum = acc.Data.[1] }

module M1 =
    let piece (n: int) : int = n
    let sep : ViewNode = { Tag = 1; Sum = 9 }

module M2 =
    let piece (n: int) : ViewNode = { Tag = 1; Sum = n * 10 }

module App =
    open M1
    open M2
    let divider : ViewNode = { Tag = 1; Sum = 3 }
    let build () : ViewNode =
        nav {
            divider
            M1.sep
            piece 4
        }

[<EntryPoint>]
let main (argv: string array) : int =
    let r = App.build ()
    Console.writeln $"{Format.int r.Tag}:{Format.int r.Sum}"
    0
'@
    Run-CheckNoWarnAndParity "bug072d" $src "3:52"
}

# 5. BUG072e: Static record builder inside nested module referencing sibling Bind/Return functions
Assert-Test "BUG072e_NestedModRecordBuilder" {
    $src = @'
module TestBug072e

type OptRec = { Bind: int option -> (int -> int option) -> int option; Return: int -> int option }

module NestedOpt =
    let optBind (m: int option) (f: int -> int option) : int option =
        match m with
        | Some v -> f v
        | None -> None
    let optReturn (x: int) : int option = Some x
    let compute (a: int option) (b: int option) : int option =
        let opt = { Bind = optBind; Return = optReturn }
        opt {
            let! x = a
            let! y = b
            return x + y
        }

[<EntryPoint>]
let main (argv: string array) : int =
    let r1 = Option.defaultValue (-1) (NestedOpt.compute (Some 17) (Some 25))
    let r2 = Option.defaultValue (-1) (NestedOpt.compute (Some 17) None)
    Console.writeln $"{Format.int r1}|{Format.int r2}"
    0
'@
    Run-CheckNoWarnAndParity "bug072e" $src "42|-1"
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "BUG-072 Summary: passed=$($script:pass), failed=$($script:fail) (total=$($script:pass + $script:fail))"
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
