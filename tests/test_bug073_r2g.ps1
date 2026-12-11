# Locked Red-to-Green + Adversarial Test Suite for BUG-073
# (4-Point Lifetime Lattice Stack/alloca_scope, Deterministic memref.dealloc, Box Reclamation, & No-Heap MCU Enforcement)
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_bug073_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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

function Emit-Mlir {
    param([string]$Tag, [string]$Src, [string[]]$ExtraArgs = @())
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $out = (& $ClefExe compile $f --emit-ir --no-cache @ExtraArgs 2>&1) -join "`n"
    return @{ Exit = $LASTEXITCODE; Text = $out; Path = $f }
}

function Extract-FnMlir {
    param([string]$Mlir, [string]$FnName)
    $m = [regex]::Match($Mlir, "(?ms)^  func\.func\s+(?:private\s+)?@$FnName\b.*?^  \}")
    if (-not $m.Success) { return "" }
    return $m.Value
}

function Compile-And-Run-Parity {
    param([string]$Tag, [string]$Src, [string]$Expected)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $chkOut = (& $ClefExe compile $f --check-only --analysis --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "check-only failed: $chkOut" }
    if ($chkOut -match "[1-9]\d*\s+violated" -or $chkOut -notmatch "sat:\s*0") { return "analysis violated: $chkOut" }

    $exe = Join-Path $tmpDir "$Tag.exe"
    $cpuBuild = (& $ClefExe compile $f -o $exe --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "CPU compile failed: $cpuBuild" }
    $cpuOut = ((& $exe 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "CPU run exit=$LASTEXITCODE out=$cpuOut" }
    if ($cpuOut -ne $Expected) { return "CPU mismatch: expected '$Expected', got '$cpuOut'" }

    $mjs = Join-Path $tmpDir "$Tag.mjs"
    $jsBuild = (& $ClefExe compile $f --target jsir -o $mjs --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "JSIR compile failed: $jsBuild" }
    $jsOut = ((& node $mjs 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "JSIR run exit=$LASTEXITCODE out=$jsOut" }
    if ($jsOut -ne $Expected) { return "JSIR mismatch: expected '$Expected', got '$jsOut'" }
    return ""
}

Write-Host "=== BUG-073 R2G Suite using $ClefExe ==="

# 1. BUG073a: Stack promotion for large int array (1024), byte array (256), float array literal, and Array.create
Assert-Test "BUG073a_StackPromoteLargeFloatByteArrays" {
    $src = @'
module TestBug073a

let sumFloats (xs: float array) : float =
    let mutable acc = 0.0
    let mutable i = 0
    while i < xs.Length do
        invariant (i >= 0 && i <= xs.Length)
        decreases (xs.Length - i)
        acc <- acc + xs.[i]
        i <- i + 1
    acc

let work (seed: int) : int =
    let buf : int array = Array.zeroCreate 1024
    buf.[0] <- seed
    buf.[1023] <- seed + 1
    let flags : bool array = Array.zeroCreate 256
    flags.[0] <- true
    flags.[255] <- true
    let filled : int array = Array.create 64 3
    let lons : float array = [ -165.0; -140.0; 140.0; 165.0; 10.0 ]
    let fsum = int (sumFloats lons)
    let bsum = (if flags.[0] then 7 else 0) + (if flags.[255] then 5 else 0)
    buf.[0] + buf.[1023] + bsum + filled.[63] + fsum

[<EntryPoint>]
let main (argv: string array) : int =
    Console.writeln (Format.int (work 20))
    0
'@
    $r = Emit-Mlir "bug073a" $src
    if ($r.Exit -ne 0) { return "emit-ir failed: $($r.Text)" }
    $fnIr = Extract-FnMlir $r.Text "clef_work"
    if ($fnIr -eq "") { return "clef_work not found in MLIR" }
    if ($fnIr -match 'memref\.alloc\(') { return "clef_work still emitted memref.alloc instead of memref.alloca!`n$fnIr" }
    if ($fnIr -notmatch 'memref\.alloca\(\) : memref<1024xi64>') { return "1024-element int array not stack-promoted to memref.alloca" }
    if ($fnIr -notmatch 'memref\.alloca\(\) : memref<256xi8>') { return "256-byte octet array not stack-promoted to memref.alloca" }
    if ($fnIr -notmatch 'memref\.alloca\(\) : memref<5xi64>') { return "5-element float array literal not stack-promoted to memref.alloca" }
    Compile-And-Run-Parity "bug073a_run" $src "66"
}

# 2. BUG073b: Loop-local scratch array promotes to memref.alloca + llvm.intr.stacksave/stackrestore (zero stack overflow over 50k iters)
Assert-Test "BUG073b_LoopStackAllocaWithStacksave" {
    $src = @'
module TestBug073b

let loopScratch (iters: int) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < iters do
        let scratch : int array = Array.zeroCreate 256
        scratch.[0] <- i
        scratch.[255] <- 1
        acc <- acc + scratch.[0] + scratch.[255]
        i <- i + 1
    acc

[<EntryPoint>]
let main (argv: string array) : int =
    Console.writeln (Format.int (loopScratch 50000))
    0
'@
    $r = Emit-Mlir "bug073b" $src
    if ($r.Exit -ne 0) { return "emit-ir failed: $($r.Text)" }
    $fnIr = Extract-FnMlir $r.Text "clef_loopScratch"
    if ($fnIr -match 'memref\.alloc\(') { return "loopScratch still emitted memref.alloc!" }
    if ($fnIr -notmatch 'memref\.alloca\(\) : memref<256xi64>') { return "loopScratch did not emit memref.alloca" }
    if ($fnIr -notmatch 'memref\.alloca_scope') {
        return "loopScratch missing portable memref.alloca_scope around loop-body memref.alloca!"
    }
    if ($fnIr -match 'llvm\.|!llvm\.ptr') {
        return "loopScratch leaked forbidden target dialect '$($Matches[0])' into middle-end MLIR!"
    }
    Compile-And-Run-Parity "bug073b_run" $src "1250025000"
}

# 3. BUG073c: Dynamic-size local buffers (DashboardsKit.upper pattern) emit deterministic memref.dealloc at scope exit
Assert-Test "BUG073c_DynamicScopeExitDeallocUpper" {
    $src = @'
module TestBug073c

let upper (s: string) : string =
    let bs = String.toBytes s
    let out : int array = Array.zeroCreate bs.Length
    let mutable i = 0
    while i < bs.Length do
        invariant (i >= 0 && i <= bs.Length)
        decreases (bs.Length - i)
        let c = bs.[i]
        out.[i] <- if c >= 97 && c <= 122 then c - 32 else c
        i <- i + 1
    String.fromBytes out

[<EntryPoint>]
let main (argv: string array) : int =
    let mutable totalLen = 0
    let mutable k = 0
    while k < 20000 do
        let u = upper "hello-clef"
        totalLen <- totalLen + String.length u
        k <- k + 1
    let sample = upper "hello"
    Console.writeln $"{sample}|{Format.int totalLen}"
    0
'@
    $r = Emit-Mlir "bug073c" $src
    if ($r.Exit -ne 0) { return "emit-ir failed: $($r.Text)" }
    $fnIr = Extract-FnMlir $r.Text "clef_upper"
    $deallocCnt = ([regex]::Matches($fnIr, 'memref\.dealloc\b')).Count
    if ($deallocCnt -lt 2) {
        return "clef_upper expected >= 2 memref.dealloc (for local bs and out), got $deallocCnt"
    }
    Compile-And-Run-Parity "bug073c_run" $src "HELLO|200000"
}

# 4. BUG073d: Interpolated string & Format.int/Format.float/String.concat2 temporaries in loop emit memref.dealloc
Assert-Test "BUG073d_InterpStringLoopDealloc" {
    $src = @'
module TestBug073d

let runLoop (n: int) : int =
    let mutable total = 0
    let mutable i = 0
    while i < n do
        let msg = $"frame={Format.int i}|v={Format.float (float i * 0.5)}"
        total <- total + String.length msg
        i <- i + 1
    total

[<EntryPoint>]
let main (argv: string array) : int =
    Console.writeln (Format.int (runLoop 10000))
    0
'@
    $r = Emit-Mlir "bug073d" $src
    if ($r.Exit -ne 0) { return "emit-ir failed: $($r.Text)" }
    $fnIr = Extract-FnMlir $r.Text "clef_runLoop"
    $deallocCnt = ([regex]::Matches($fnIr, 'memref\.dealloc\b')).Count
    if ($deallocCnt -lt 4) {
        return "clef_runLoop expected >= 4 memref.dealloc for intermediate Format/concat2/msg temporaries, got $deallocCnt"
    }
    Compile-And-Run-Parity "bug073d_run" $src "176670"
}

# 5. BUG073e: Soundness guard — escaping strings, arrays, views, records MUST NOT be prematurely deallocated or stack-promoted
Assert-Test "BUG073e_EscapingValuesSoundnessGuard" {
    $src = @'
module TestBug073e

type Holder = { Label: string; Values: float array }

let makeHolder (n: int) : Holder =
    let lbl = $"item-{Format.int n}"
    let arr : float array = [ float n; float (n + 1); float (n + 2) ]
    { Label = lbl; Values = arr }

let sliceSurvives (n: int) : int =
    let buf : int array = Array.zeroCreate 64
    buf.[10] <- n
    buf.[11] <- n + 5
    let v : View<int> = View.ofArray buf
    v.[10] + v.[11]

let clobber () : int =
    let t : int array = Array.zeroCreate 512
    t.[0] <- 999999
    t.[511] <- 888888
    t.[0] + t.[511]

[<EntryPoint>]
let main (argv: string array) : int =
    let h = makeHolder 42
    let _ = clobber ()
    let s = sliceSurvives 100
    Console.writeln $"{h.Label}|{Format.float h.Values.[0]},{Format.float h.Values.[2]}|{Format.int s}"
    0
'@
    $r = Emit-Mlir "bug073e" $src
    if ($r.Exit -ne 0) { return "emit-ir failed: $($r.Text)" }
    $fnIr = Extract-FnMlir $r.Text "clef_makeHolder"
    if ($fnIr -match 'memref\.alloca\(\) : memref<3xi64>') {
        return "makeHolder unsafely stack-promoted escaping float array!"
    }
    Compile-And-Run-Parity "bug073e_run" $src "item-42|42,44|205"
}

# 6. BUG073f: @__phg_box_ref slot reclamation free-list present & local StrArr in loop recycles safely
Assert-Test "BUG073f_BoxRefSlotReclamation" {
    $src = @'
module TestBug073f

let loopStrArr (n: int) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < n do
        let pair : string array = [ "alpha"; "beta" ]
        acc <- acc + String.length pair.[0] + String.length pair.[1]
        i <- i + 1
    acc

[<EntryPoint>]
let main (argv: string array) : int =
    Console.writeln (Format.int (loopStrArr 10000))
    0
'@
    $r = Emit-Mlir "bug073f" $src
    if ($r.Exit -ne 0) { return "emit-ir failed: $($r.Text)" }
    if ($r.Text -notmatch '@__phg_free_box_ref') {
        return "Missing @__phg_free_box_ref slot reclamation helper in MLIR"
    }
    $fnIr = Extract-FnMlir $r.Text "clef_loopStrArr"
    if ($fnIr -notmatch '@__phg_free_box_ref') {
        return "clef_loopStrArr did not call @__phg_free_box_ref to reclaim local boxed string slots"
    }
    Compile-And-Run-Parity "bug073f_run" $src "90000"
}

# 7. BUG073g: No-heap freestanding --target mcu allows Stack/Flash arrays but rejects escaping Dynamic heap alloc with CCS8030
Assert-Test "BUG073g_NoHeapMcuTargetEnforcement" {
    $okSrc = @'
module TestBug073gOk
let sumStack (x: int) : int =
    let buf : int array = Array.zeroCreate 32
    buf.[0] <- x
    buf.[31] <- x + 1
    buf.[0] + buf.[31]
[<EntryPoint>]
let main () : int =
    sumStack 10
'@
    $rOk = Emit-Mlir "bug073g_ok" $okSrc @("--target", "mcu")
    if ($rOk.Exit -ne 0) { return "Stack-only MCU program unexpectedly rejected: $($rOk.Text)" }
    if ($rOk.Text -match 'memref\.alloc\(') { return "Stack-only MCU program emitted memref.alloc!" }

    $badSrc = @'
module TestBug073gBad
let leakHeap (n: int) : int array =
    let arr : int array = Array.zeroCreate n
    arr
[<EntryPoint>]
let main () : int =
    let a = leakHeap 16
    a.Length
'@
    $rBad = Emit-Mlir "bug073g_bad" $badSrc @("--target", "mcu")
    if ($rBad.Exit -eq 0 -or $rBad.Text -notmatch 'CCS8030') {
        return "Expected CCS8030 on freestanding --target mcu dynamic heap allocation, got exit=$($rBad.Exit) out=$($rBad.Text)"
    }
    return ""
}

# 8. BUG073h: Real-world DashboardsShowcase.fidproj — zero allocs in drawLandmasses, memref.dealloc emitted in upper & overall
Assert-Test "BUG073h_DashboardsShowcaseReduction" {
    $dash = "C:\wk\ClefWorkspace\Ranvier\examples\dashboards\DashboardsShowcase.fidproj"
    if (-not (Test-Path -LiteralPath $dash)) { return "DashboardsShowcase.fidproj not found" }
    $mlir = (& $ClefExe compile $dash --emit-ir --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "DashboardsShowcase emit-ir failed" }
    $deallocTotal = ([regex]::Matches($mlir, 'memref\.dealloc\b')).Count
    if ($deallocTotal -eq 0) { return "DashboardsShowcase still has memref.dealloc = 0!" }
    $dlIr = Extract-FnMlir $mlir "clef_m34_drawLandmasses"
    if ($dlIr -match 'memref\.alloc\(') { return "clef_m34_drawLandmasses still has memref.alloc (should be 0 Stack/Flash)!" }
    $upIr = Extract-FnMlir $mlir "clef_m28_upper"
    if ($upIr -notmatch 'memref\.dealloc\b') { return "clef_m28_upper missing memref.dealloc!" }
    return ""
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "BUG-073 Summary: passed=$($script:pass), failed=$($script:fail) (total=$($script:pass + $script:fail))"
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
