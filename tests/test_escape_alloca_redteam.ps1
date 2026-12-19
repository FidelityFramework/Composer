#Requires -Version 7.0
# Adversarial Red-Team Suite for Escape Analysis & Stack-Alloca Promotion
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ClefExe = if ($env:CLEF_EXE) { $env:CLEF_EXE } else { Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe' }
if (-not (Test-Path -LiteralPath $ClefExe)) { throw "clef.exe not found at $ClefExe" }

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_escape_rt_" + [System.Guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Pass([string]$name) {
    $script:passed++
    Write-Host "  [PASS] $name"
}
function Fail([string]$name, [string]$reason) {
    $script:failed++
    Write-Host "  [FAIL] $name : $reason"
}

function Get-FnMlir([string]$mlir, [string]$fnName) {
    $pat = "(?ms)func\.func[^\r\n]*@clef_" + [regex]::Escape($fnName) + "\b.*?^\s*\}"
    $m = [regex]::Match($mlir, $pat)
    if ($m.Success) { return $m.Value }
    return ""
}

try {
    Write-Host "=== Escape Analysis & Stack-Alloca Promotion Red-Team Suite ==="

    $src = @'
module EscapeRedTeam

type Box = { Tag: int; Data: int array }
type Sink = { mutable Saved: int array }

let sinkArr (s: Sink) (a: int array) : int =
    s.Saved <- a
    a.[0]

// RT_E1: NK_CHECK branch escapes local array via mutable record field
let rtCheckPredEscape (s: Sink) (x: int) : int =
    let a = Array.zeroCreate 8
    a.[0] <- 777
    a.[1] <- 888
    check (x > 0) then
        let _ = sinkArr s a
        x
    else -1

// RT_E2: Nested NK_CHECK inside if/match arm escapes local array via record
let rtNestedCheckMatchEscape (k: int) (n: int) : Box =
    let a = Array.zeroCreate 8
    a.[0] <- 401
    a.[1] <- 402
    match k with
    | 1 ->
        check (n > 99) then { Tag = 0; Data = Array.zeroCreate 2 }
        else { Tag = 1; Data = a }
    | _ ->
        if k = 2 then
            check (n > 99) then { Tag = 0; Data = Array.zeroCreate 2 }
            else { Tag = 2; Data = a }
        else
            { Tag = 3; Data = Array.zeroCreate 2 }

// RT_E3: 3-hop callee chain ending in NK_CHECK else escape
let hop3 (arr: int array) (x: int) : int array =
    check (x > 0) then Array.zeroCreate 2 else arr

let hop2 (arr: int array) (x: int) : int array = hop3 arr x
let hop1 (arr: int array) (x: int) : int array = hop2 arr x

let rtThreeHopCheckEscape (x: int) : int array =
    let a = Array.zeroCreate 8
    a.[0] <- 505
    a.[1] <- 606
    hop1 a x

// RT_E4: NK_LET_TUP shadowing fails closed (must NOT mis-promote outer a)
let makePair () : int array * int =
    let p = Array.zeroCreate 8
    p.[0] <- 999
    (p, 1)

let rtLetTupShadow () : int array =
    let a = Array.zeroCreate 8
    a.[0] <- 111
    let (a, _y) = makePair ()
    a

// RT_E5: Lambda capturing local array and only indexing arr.[0] inside body
let rtLambdaCaptureReadOnly () : unit -> int =
    let a = Array.zeroCreate 8
    a.[0] <- 31337
    fun () -> a.[0]

// RT_E7: Record update `{ b with Data = a }` and Option.Some inside expression
let rtRecordUpdateEscape (b: Box) : Box =
    let a = Array.zeroCreate 8
    a.[0] <- 2025
    { b with Data = a }

let rtOptionSomeEscape (flag: int) : int array option =
    let a = Array.zeroCreate 8
    a.[0] <- 4096
    if flag > 0 then Some a else None

// Stack clobberer (legitimately stack-promoted)
let clobberStack (seed: int) : int =
    let s = Array.zeroCreate 16
    let mutable i = 0
    while i < 16 do
        s.[i] <- seed + i * 17
        i <- i + 1
    s.[0] + s.[15]

[<EntryPoint>]
let main (_argv: string array) : int =
    let sink = { Saved = Array.zeroCreate 1 }
    let _ = rtCheckPredEscape sink 1
    let _ = clobberStack 999999
    let saved = sink.Saved
    if saved.Length <> 8 then 10
    elif saved.[0] <> 777 || saved.[1] <> 888 then 11
    else
        let b1 = rtNestedCheckMatchEscape 1 0
        let _ = clobberStack 888888
        let b2 = rtNestedCheckMatchEscape 2 0
        let _ = clobberStack 777777
        if b1.Data.[0] <> 401 || b2.Data.[0] <> 401 then 12
        else
            let h = rtThreeHopCheckEscape 0
            let _ = clobberStack 666666
            if h.[0] <> 505 || h.[1] <> 606 then 13
            else
                let s = rtLetTupShadow ()
                let _ = clobberStack 555555
                if s.[0] <> 999 then 14
                else
                    let fn = rtLambdaCaptureReadOnly ()
                    let _ = clobberStack 444444
                    if fn () <> 31337 then 15
                    else
                        let baseBox = { Tag = 0; Data = Array.zeroCreate 2 }
                        let u = rtRecordUpdateEscape baseBox
                        let _ = clobberStack 333333
                        if u.Data.[0] <> 2025 then 16
                        else
                            match rtOptionSomeEscape 1 with
                            | Some oa ->
                                let _ = clobberStack 222222
                                if oa.[0] <> 4096 then 17 else 0
                            | None -> 18
'@
    $f1 = Join-Path $tmpDir "escape_rt.clef"
    $e1 = Join-Path $tmpDir "escape_rt.exe"
    [System.IO.File]::WriteAllText($f1, $src)

    $mlirLines = & $ClefExe compile $f1 --emit-ir 2>&1
    if ($LASTEXITCODE -ne 0) { throw "escape_rt.clef failed to emit MLIR: $($mlirLines -join "`n")" }
    $mlir = $mlirLines -join "`n"

    $mustHeapFns = @(
        @{ Test = 'RT_E1_check_pred_escape'; Fn = 'rtCheckPredEscape' },
        @{ Test = 'RT_E2_nested_check_match_escape'; Fn = 'rtNestedCheckMatchEscape' },
        @{ Test = 'RT_E3_three_hop_check_escape'; Fn = 'rtThreeHopCheckEscape' },
        @{ Test = 'RT_E4_let_tup_shadow_fail_closed'; Fn = 'rtLetTupShadow' },
        @{ Test = 'RT_E5_lambda_capture_readonly_escape'; Fn = 'rtLambdaCaptureReadOnly' },
        @{ Test = 'RT_E7a_record_update_escape'; Fn = 'rtRecordUpdateEscape' },
        @{ Test = 'RT_E7b_option_some_escape'; Fn = 'rtOptionSomeEscape' }
    )
    foreach ($item in $mustHeapFns) {
        $fnBody = Get-FnMlir $mlir $item.Fn
        if ($fnBody -eq "") {
            Fail $item.Test "function @clef_$($item.Fn) not found in MLIR"
        } elseif ($fnBody -match "memref\.alloca\(\) : memref<8xi64>") {
            Fail $item.Test "UNSAFE memref.alloca() : memref<8xi64> emitted in @clef_$($item.Fn)"
        } else {
            Pass $item.Test
        }
    }

    $cOut = & $ClefExe compile $f1 -o $e1 2>&1
    if ($LASTEXITCODE -ne 0) {
        Fail "RT_E8_native_runtime_survives_clobber" "compile failed ($LASTEXITCODE): $($cOut -join "`n")"
    } else {
        & $e1
        if ($LASTEXITCODE -eq 0) { Pass "RT_E8_native_runtime_survives_clobber" }
        else { Fail "RT_E8_native_runtime_survives_clobber" "exited with code $LASTEXITCODE" }
    }

    # RT_E6: struct payload DU escaping via NK_CHECK predicate must emit exact CCS8023
    $srcDuPred = @'
module StructDuPredEscape

type SmallDu : struct =
    | Empty
    | Leaf of int

let takeDu (d: SmallDu) : int =
    match d with
    | Empty -> 0
    | Leaf v -> v

let badPred (x: int) : int =
    let d = Leaf 42
    check (takeDu d > 0) then x else -1

[<EntryPoint>]
let main (_argv: string array) : int = badPred 1
'@
    $fDu = Join-Path $tmpDir "du_pred_escape.clef"
    [System.IO.File]::WriteAllText($fDu, $srcDuPred)
    $outDu = (& $ClefExe compile $fDu --check-only 2>&1) | Out-String
    if ($LASTEXITCODE -ne 0 -and $outDu -match "CCS8023") {
        Pass "RT_E6_struct_du_check_pred_escape_ccs8023"
    } else {
        Fail "RT_E6_struct_du_check_pred_escape_ccs8023" "expected CCS8023 rejection (exit=$LASTEXITCODE): $outDu"
    }

    Write-Host "Summary: passed=$passed, failed=$failed"
    if ($failed -gt 0) { exit 1 }
    exit 0
} finally {
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
}
