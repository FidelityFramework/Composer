param(
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe')
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0

function Assert-Ok([string]$name, [bool]$cond, [string]$detail = "") {
    if ($cond) {
        Write-Host "  [PASS] $name" -ForegroundColor Green
        $script:pass++
    } else {
        Write-Host "  [FAIL] $name :: $detail" -ForegroundColor Red
        $script:fail++
    }
}

function Find-MlirOpt() {
    foreach ($r in @((Join-Path $env:LOCALAPPDATA 'Composer\toolchains'), (Join-Path $env:LOCALAPPDATA 'Clef\toolchains'))) {
        if (-not (Test-Path $r)) { continue }
        $dirs = Get-ChildItem $r -Directory -Filter "mlir-*" | Sort-Object Name -Descending
        foreach ($d in $dirs) {
            $cand = Join-Path $d.FullName "bin\mlir-opt.exe"
            if (Test-Path $cand) { return $cand }
        }
    }
    throw "mlir-opt.exe not found"
}

$mlirOpt = Find-MlirOpt
$tmpDir = Join-Path $env:TEMP ("clef_backend_r2g_" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

try {
    Write-Host "=== BUG-054: JSIR CallKind.Ignore in expression positions ==="
    $f54 = Join-Path $tmpDir "bug054.clef"
    $p54 = Join-Path $tmpDir "bug054.fidproj"
    $js54 = Join-Path $tmpDir "bug054.mjs"
    @'
module Bug054

let bump (buf: int array) (delta: int) : int =
    if buf.Length >= 1 then
        buf.[0] <- buf.[0] + delta
        buf.[0]
    else 0

let applyIf (flag: bool) (buf: int array) : unit =
    if flag then bump buf 10 |> ignore

let applyMatch (k: int) (buf: int array) : unit =
    match k with
    | 1 -> bump buf 5 |> ignore
    | _ -> ()

let applyLam (buf: int array) : unit =
    let f = fun (x: int) -> bump buf x |> ignore
    f 7

[<EntryPoint>]
let main () : int =
    let buf : int array = Array.zeroCreate 1
    applyIf true buf
    applyIf false buf
    applyMatch 1 buf
    applyMatch 2 buf
    applyLam buf
    Console.writeln $"SUM={buf.[0]}"
    0
'@ | Set-Content -Path $f54 -Encoding UTF8
    @'
[package]
name = "Bug054"
version = "0.1.0"
[compilation]
target = "executable"
[build]
output = "bug054"
output_kind = "executable"
sources = ["bug054.clef"]
'@ | Set-Content -Path $p54 -Encoding UTF8

    $natOut54 = (& $ClefExe run $p54 2>&1) -join "`n"
    Assert-Ok "BUG-054 native SUM=22" ($LASTEXITCODE -eq 0 -and $natOut54 -match "SUM=22") $natOut54
    & $ClefExe compile $p54 --target jsir -o $js54 2>&1 | Out-Null
    $jsOut54 = if ($LASTEXITCODE -eq 0 -and (Test-Path $js54)) { (& node $js54 2>&1) -join "`n" } else { "JSIR_COMPILE_FAIL" }
    Assert-Ok "BUG-054 jsir SUM=22" ($jsOut54 -match "SUM=22") $jsOut54

    Write-Host "=== BUG-059: Native Format.float & string interpolation ==="
    $f59 = Join-Path $tmpDir "bug059.clef"
    $p59 = Join-Path $tmpDir "bug059.fidproj"
    @'
module Bug059

// Use libc's IEEE inputs so formatting does not depend on undefined real constants.
[<FidelityExtern("c", "atof", Ret = Float64)>]
val parseSpecial ([<NullTerminated>] value: string) : float

[<EntryPoint>]
let main () : int =
    let a = 3.85
    let b = -0.25
    let c = 0.001
    let d = 42.0
    let z = 0.0
    let nz = -0.0
    let big = 6.022e23
    let tiny = 1.5e-6
    let nanV = parseSpecial "NAN"
    let posInf = parseSpecial "INF"
    let negInf = parseSpecial "-INF"
    Console.writeln $"a={a} b={Format.float b} c={c} d={d} z={z} nz={nz}"
    Console.writeln $"big={big} tiny={tiny}"
    Console.writeln $"spec={nanV},{posInf},{negInf}"
    Console.writeln $"neq={nanV <> nanV},{nanV <> a},{a <> nanV},{a <> a},{a <> b},{z <> nz}"
    let least = parseSpecial "4.9406564584124654e-324"
    let greatest = parseSpecial "1.7976931348623157e308"
    let next = parseSpecial "1.0000000000000002"
    Console.writeln $"extremes={least},{greatest},{next}"
    0
'@ | Set-Content -Path $f59 -Encoding UTF8
    @'
[package]
name = "Bug059"
version = "0.1.0"
[compilation]
target = "executable"
[build]
output = "bug059"
output_kind = "executable"
sources = ["bug059.clef"]
'@ | Set-Content -Path $p59 -Encoding UTF8

    # @spec-test: rule.real-constant.must-have-value@0134
    $bad59 = Join-Path $tmpDir "bad059.clef"
    foreach ($numerator in @("0.0", "1.0", "-1.0")) {
        "module InvalidReal`nlet invalid () : float = $numerator / 0.0" | Set-Content -Path $bad59 -Encoding UTF8
        $reject59 = (& $ClefExe compile $bad59 --check-only --no-cache 2>&1) -join "`n"
        Assert-Ok "BUG-059 reject $numerator / 0.0" ($LASTEXITCODE -ne 0 -and $reject59 -match 'CLEF4036') $reject59
    }
    $natOut59 = (& $ClefExe run $p59 2>&1) -join "`n"
    # @spec-test: rule.interpolated-string.real-text@0079, rule.interpolated-string.real-form@0079
    Assert-Ok "BUG-059 decimal point and signed zero" ($LASTEXITCODE -eq 0 -and $natOut59 -cmatch '(?m)^a=3\.85 b=-0\.25 c=0\.001 d=42\.0 z=0\.0 nz=0\.0\r?$') $natOut59
    Assert-Ok "BUG-059 scientific and plain decimal" ($natOut59 -cmatch '(?m)^big=6\.022e\+23 tiny=0\.0000015\r?$') $natOut59
    Assert-Ok "BUG-059 smallest subnormal, largest finite and successor of one" ($natOut59 -cmatch '(?m)^extremes=5e-324,1\.7976931348623157e\+308,1\.0000000000000002\r?$') $natOut59
    Assert-Ok "BUG-127 unordered inequality and finite controls" ($natOut59 -cmatch '(?m)^neq=true,true,true,false,true,false\r?$') $natOut59
    Assert-Ok "BUG-059 special (NaN,Infinity,-Infinity)" ($natOut59 -match "spec=NaN,Infinity,-Infinity") $natOut59

    Write-Host "=== BUG-060: FidelityExtern sub-64-bit Ret = Uint8/Sint8/Uint16/Sint16/Uint32 ==="
    $f60 = Join-Path $tmpDir "bug060.clef"
    $p60 = Join-Path $tmpDir "bug060.fidproj"
    $ir60 = Join-Path $tmpDir "bug060.mlir"
    @'
module Bug060

[<FidelityExtern("testlib", "ret_u8", Ret = Uint8)>]
val ret_u8 () : int

[<FidelityExtern("testlib", "ret_i8", Ret = Sint8)>]
val ret_i8 () : int

[<FidelityExtern("testlib", "ret_u16", Ret = Uint16)>]
val ret_u16 () : int

[<FidelityExtern("testlib", "ret_i16", Ret = Sint16)>]
val ret_i16 () : int

[<FidelityExtern("testlib", "ret_u32", Ret = Uint32)>]
val ret_u32 () : int

[<FidelityExtern("testlib", "ret_i32", Ret = Sint32)>]
val ret_i32 () : int

[<EntryPoint>]
let main () : int =
    ret_u8 () + ret_i8 () + ret_u16 () + ret_i16 () + ret_u32 () + ret_i32 ()
'@ | Set-Content -Path $f60 -Encoding UTF8
    @'
[package]
name = "Bug060"
version = "0.1.0"
[compilation]
target = "executable"
[build]
output = "bug060"
output_kind = "executable"
sources = ["bug060.clef"]
'@ | Set-Content -Path $p60 -Encoding UTF8

    & $ClefExe compile $p60 --emit-ir -o $ir60 2>&1 | Out-Null
    $mlir60 = if (Test-Path $ir60) { Get-Content $ir60 -Raw } else { "" }
    Assert-Ok "BUG-060 Ret=Uint8 -> i8 + extui" ($mlir60 -match "func\.func private @ret_u8\(\) -> i8" -and $mlir60 -match "arith\.extui .* : i8 to i64") "missing i8/extui"
    Assert-Ok "BUG-060 Ret=Sint8 -> i8 + extsi" ($mlir60 -match "func\.func private @ret_i8\(\) -> i8" -and $mlir60 -match "arith\.extsi .* : i8 to i64") "missing i8/extsi"
    Assert-Ok "BUG-060 Ret=Uint16 -> i16 + extui" ($mlir60 -match "func\.func private @ret_u16\(\) -> i16" -and $mlir60 -match "arith\.extui .* : i16 to i64") "missing i16/extui"
    Assert-Ok "BUG-060 Ret=Sint16 -> i16 + extsi" ($mlir60 -match "func\.func private @ret_i16\(\) -> i16" -and $mlir60 -match "arith\.extsi .* : i16 to i64") "missing i16/extsi"
    Assert-Ok "BUG-060 Ret=Uint32 -> i32 + extui" ($mlir60 -match "func\.func private @ret_u32\(\) -> i32" -and $mlir60 -match "arith\.extui .* : i32 to i64") "missing i32/extui"
    Assert-Ok "BUG-060 Ret=Sint32 -> i32 + extsi" ($mlir60 -match "func\.func private @ret_i32\(\) -> i32" -and $mlir60 -match "arith\.extsi .* : i32 to i64") "missing i32/extsi"
    $optErr60 = (& $mlirOpt --mlir-disable-threading --verify-diagnostics $ir60 -o (Join-Path $tmpDir "bug060.out.mlir") 2>&1) -join "`n"
    Assert-Ok "BUG-060 mlir-opt verifies cleanly" ($LASTEXITCODE -eq 0) $optErr60

    Write-Host "=== BUG-061: Duplicate FidelityExtern C symbol aliasing ==="
    $f61 = Join-Path $tmpDir "bug061.clef"
    $p61 = Join-Path $tmpDir "bug061.fidproj"
    $ir61 = Join-Path $tmpDir "bug061.mlir"
    @'
module Bug061

[<FidelityExtern("testlib", "c_set_clip", Ret = Uint8)>]
val set_clip_buf ([<Abi(Sint64)>] ren: int) ([<Abi(Uint8)>] rectBuf: inref<int array>) : int

[<FidelityExtern("testlib", "c_set_clip", Ret = Uint8)>]
val set_clip_ptr ([<Abi(Sint64)>] ren: int) ([<Abi(Sint64)>] rectPtr: int) : int

[<EntryPoint>]
let main () : int =
    let buf : int array = Array.zeroCreate 16
    let a = set_clip_buf 1 buf
    let b = set_clip_ptr 1 0
    a + b
'@ | Set-Content -Path $f61 -Encoding UTF8
    @'
[package]
name = "Bug061"
version = "0.1.0"
[compilation]
target = "executable"
[build]
output = "bug061"
output_kind = "executable"
sources = ["bug061.clef"]
'@ | Set-Content -Path $p61 -Encoding UTF8

    & $ClefExe compile $p61 --emit-ir -o $ir61 2>&1 | Out-Null
    $mlir61 = if (Test-Path $ir61) { Get-Content $ir61 -Raw } else { "" }
    $declMatches = ([regex]::Matches($mlir61, "func\.func private @c_set_clip\(")).Count
    Assert-Ok "BUG-061 single func.func private @c_set_clip" ($declMatches -eq 1) "found $declMatches declarations"
    $optErr61 = (& $mlirOpt --mlir-disable-threading $ir61 -o (Join-Path $tmpDir "bug061.out.mlir") 2>&1) -join "`n"
    Assert-Ok "BUG-061 mlir-opt verifies cleanly" ($LASTEXITCODE -eq 0) $optErr61

    Write-Host "=== BUG-063: JSIR __clef_run_entry propagates non-zero exit code ==="
    $f63 = Join-Path $tmpDir "bug063.clef"
    $p63 = Join-Path $tmpDir "bug063.fidproj"
    $js63 = Join-Path $tmpDir "bug063.mjs"
    @'
module Bug063

[<EntryPoint>]
let main () : int =
    Console.writeln "EXIT_42"
    42
'@ | Set-Content -Path $f63 -Encoding UTF8
    @'
[package]
name = "Bug063"
version = "0.1.0"
[compilation]
target = "executable"
[build]
output = "bug063"
output_kind = "executable"
sources = ["bug063.clef"]
'@ | Set-Content -Path $p63 -Encoding UTF8

    & $ClefExe compile $p63 --target jsir -o $js63 2>&1 | Out-Null
    $jsOut63 = (& node $js63 2>&1) -join "`n"
    $jsExit63 = $LASTEXITCODE
    Assert-Ok "BUG-063 jsir node exit code == 42" ($jsExit63 -eq 42 -and $jsOut63 -match "EXIT_42") "exit=$jsExit63 out=$jsOut63"

    Write-Host "=== BUG-064: AccessLattice rejects ReadOnly array literal in mutated record field ==="
    $f64Neg = Join-Path $tmpDir "bug064_neg.clef"
    @'
module Bug064Neg

type Box = { Arr: int array }

let makeBox () : Box =
    { Arr = [ 1; 2; 3 ] }

[<EntryPoint>]
let main () : int =
    let b = makeBox ()
    b.Arr.[0] <- 42
    b.Arr.[0]
'@ | Set-Content -Path $f64Neg -Encoding UTF8
    $diag64 = (& $ClefExe compile $f64Neg --check-only --analysis --no-cache --diag-format json 2>&1) -join "`n"
    $exit64Neg = $LASTEXITCODE
    Assert-Ok "BUG-064 negative rejects with CCS8022" ($exit64Neg -ne 0 -and $diag64 -match "CCS8022") "exit=$exit64Neg diag=$diag64"

    $f64Mut = Join-Path $tmpDir "bug064_mut.clef"
    @'
module Bug064Mut

type Box = { Arr: int array }

let makeBox () : Box =
    { Arr = mutable [ 1; 2; 3 ] }

[<EntryPoint>]
let main () : int =
    let b = makeBox ()
    b.Arr.[0] <- 42
    Console.writeln $"VAL={b.Arr.[0]}"
    0
'@ | Set-Content -Path $f64Mut -Encoding UTF8
    $out64Mut = (& $ClefExe run $f64Mut 2>&1) -join "`n"
    Assert-Ok "BUG-064 positive mutable [...] in mutated field VAL=42" ($LASTEXITCODE -eq 0 -and $out64Mut -match "VAL=42") $out64Mut

    $f64Ro = Join-Path $tmpDir "bug064_ro.clef"
    @'
module Bug064Ro

type Cfg = { Weights: int array }

let makeCfg () : Cfg =
    { Weights = [ 10; 20; 30 ] }

[<EntryPoint>]
let main () : int =
    let c = makeCfg ()
    Console.writeln $"READ={c.Weights.[1]}"
    0
'@ | Set-Content -Path $f64Ro -Encoding UTF8
    $out64Ro = (& $ClefExe run $f64Ro 2>&1) -join "`n"
    Assert-Ok "BUG-064 positive read-only [...] in read-only field READ=20" ($LASTEXITCODE -eq 0 -and $out64Ro -match "READ=20") $out64Ro
} finally {
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "R2G SUMMARY: PASSED=$($script:pass) FAILED=$($script:fail)"
if ($script:fail -gt 0) { exit 1 } else { exit 0 }
