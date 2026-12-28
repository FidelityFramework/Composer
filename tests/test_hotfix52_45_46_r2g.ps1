#Requires -Version 7.0
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$WorkspaceRoot = "C:\wk\ClefWorkspace-hotfix52"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $ClefExe)) {
    throw "Clef compiler not found at: $ClefExe"
}

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_hotfix52_r2g_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp -Force | Out-Null

$passed = 0
$failed = 0

function Assert-Check([string]$Name, [bool]$Cond, [string]$Detail) {
    if ($Cond) {
        Write-Host "  [PASS] $Name"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $Name :: $Detail"
        $script:failed++
    }
}

function Run-Proc([string]$Exe, [string[]]$ArgList, [int]$TimeoutMs = 90000) {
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
        throw "Timeout ($TimeoutMs ms): $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{
        ExitCode = $p.ExitCode
        Stdout   = $o.Result
        Stderr   = $e.Result
        Combined = "$($o.Result)`n$($e.Result)"
    }
}

function Extract-FnIr([string]$IrText, [string]$FnPattern) {
    $pat = "(?ms)func\.func\s+@[^\s(]*" + $FnPattern + "[^\s(]*\([^)]*\).*?\n  \}"
    $m = [regex]::Match($IrText, $pat)
    if ($m.Success) { return $m.Value }
    return ""
}

Write-Host "=== Hotfix #52 / #46 / #45 & PHG Zero-Cap Red-to-Green Suite ==="
Write-Host "Compiler: $ClefExe"

try {
    # -------------------------------------------------------------------------
    # 1. Issue #52: > 2,500 signature elements (val + behavioral contracts + closed-set)
    # -------------------------------------------------------------------------
    $sb52 = New-Object System.Text.StringBuilder
    [void]$sb52.AppendLine("module TestHotfix52")
    [void]$sb52.AppendLine("")
    # 13 signatures x 205 vals each = 2,665 signature elements (> 2,500, well past 2,048!)
    for ($s = 0; $s -lt 13; $s++) {
        [void]$sb52.AppendLine("signature Sig$s =")
        for ($v = 0; $v -lt 205; $v++) {
            if ($s -eq 12 -and $v -eq 200) {
                # Closed-set constrained val past index 2,600
                [void]$sb52.AppendLine("    val pick_cs<'T when 'T : (int | bool)> (x: 'T) : 'T")
            } elseif ($s -eq 12 -and $v -eq 201) {
                # Contracted val past index 2,600 (exercises SigNodeBase replacement)
                [void]$sb52.AppendLine("    val checkedInc (x: int) : int")
                [void]$sb52.AppendLine("        require (0 <= x && x <= 1000000)")
                [void]$sb52.AppendLine("        ensure fun r -> r = x + 1")
            } else {
                [void]$sb52.AppendLine("    val f_${s}_${v} (x: int) : int")
            }
        }
        [void]$sb52.AppendLine("end")
    }
    [void]$sb52.AppendLine("module Impl12 : Sig12 =")
    for ($v = 0; $v -lt 205; $v++) {
        if ($v -eq 200) {
            [void]$sb52.AppendLine("    let pick_cs<'T when 'T : (int | bool)> (x: 'T) : 'T = x")
        } elseif ($v -eq 201) {
            [void]$sb52.AppendLine("    let checkedInc (x: int) : int =")
            [void]$sb52.AppendLine("        require (0 <= x && x <= 1000000)")
            [void]$sb52.AppendLine("        ensure fun r -> r = x + 1")
            [void]$sb52.AppendLine("        x + 1")
        } else {
            [void]$sb52.AppendLine("    let f_12_${v} (x: int) : int = x + $v")
        }
    }
    [void]$sb52.AppendLine("[<EntryPoint>]")
    [void]$sb52.AppendLine("let main (_: string array) : int =")
    [void]$sb52.AppendLine("    let a = Impl12.f_12_204 10")
    [void]$sb52.AppendLine("    let b = Impl12.pick_cs 7")
    [void]$sb52.AppendLine("    let c = Impl12.checkedInc 41")
    [void]$sb52.AppendLine("    Console.writeln `$""{a}:{b}:{c}""")
    [void]$sb52.AppendLine("    0")

    $f52 = Join-Path $tmp "t52_over2600.clef"
    $e52 = Join-Path $tmp "t52_over2600.exe"
    [System.IO.File]::WriteAllText($f52, $sb52.ToString(), [System.Text.UTF8Encoding]::new($false))

    $r52Chk = Run-Proc $ClefExe @("compile", $f52, "--check-only", "--analysis", "--no-cache")
    $ok52Chk = ($r52Chk.ExitCode -eq 0) -and ($r52Chk.Combined -notmatch "CCS8514")
    Assert-Check "H52_Over2600SigElems_CheckOnly_ZeroCCS8514" $ok52Chk "rc=$($r52Chk.ExitCode) out=$($r52Chk.Combined.Substring(0, [Math]::Min(500, $r52Chk.Combined.Length)))"

    if ($ok52Chk) {
        $r52Bin = Run-Proc $ClefExe @("compile", $f52, "-o", $e52, "--no-cache")
        if ($r52Bin.ExitCode -eq 0) {
            $r52Run = Run-Proc $e52 @()
            Assert-Check "H52_Over2600SigElems_NativeExec" ($r52Run.ExitCode -eq 0 -and $r52Run.Stdout.Trim() -eq "214:7:42") "rc=$($r52Run.ExitCode) out='$($r52Run.Stdout.Trim())'"
        } else {
            Assert-Check "H52_Over2600SigElems_NativeExec" $false "compile failed: $($r52Bin.Combined)"
        }
    } else {
        Assert-Check "H52_Over2600SigElems_NativeExec" $false "skipped because check-only failed"
    }

    # Negative check past index 2048: closed-set violation at sigElemIdx > 2500 MUST still be rejected!
    $sb52Neg = New-Object System.Text.StringBuilder
    [void]$sb52Neg.AppendLine("module TestHotfix52Neg")
    for ($s = 0; $s -lt 11; $s++) {
        [void]$sb52Neg.AppendLine("signature Pad$s =")
        for ($v = 0; $v -lt 210; $v++) {
            [void]$sb52Neg.AppendLine("    val p_${s}_${v} (x: int) : int")
        }
        [void]$sb52Neg.AppendLine("end")
    }
    [void]$sb52Neg.AppendLine("signature HighSig =")
    [void]$sb52Neg.AppendLine("    val onlyIntBool<'T when 'T : (int | bool)> (x: 'T) : 'T")
    [void]$sb52Neg.AppendLine("end")
    [void]$sb52Neg.AppendLine("module HighImpl : HighSig =")
    [void]$sb52Neg.AppendLine("    let onlyIntBool<'T when 'T : (int | bool)> (x: 'T) : 'T = x")
    [void]$sb52Neg.AppendLine("[<EntryPoint>]")
    [void]$sb52Neg.AppendLine("let main (_: string array) : int =")
    [void]$sb52Neg.AppendLine("    let _ = HighImpl.onlyIntBool 3.14")
    [void]$sb52Neg.AppendLine("    0")
    $f52Neg = Join-Path $tmp "t52_neg_high_cs.clef"
    [System.IO.File]::WriteAllText($f52Neg, $sb52Neg.ToString(), [System.Text.UTF8Encoding]::new($false))
    $r52Neg = Run-Proc $ClefExe @("compile", $f52Neg, "--check-only", "--diag-format", "json", "--no-cache")
    Assert-Check "H52_HighIndex_ClosedSetRejection_NoCCS8514" (($r52Neg.ExitCode -ne 0) -and ($r52Neg.Combined -notmatch "CCS8514") -and ($r52Neg.Combined -match "CCS850")) "rc=$($r52Neg.ExitCode) out=$($r52Neg.Combined.Substring(0, [Math]::Min(400, $r52Neg.Combined.Length)))"

    # Negative check 2 past index 2048: behavioral subtyping violation (`ensure` mismatch) at sigElemIdx > 2500 MUST fire CCS8460 (not CCS8514)!
    $sb52SubNeg = New-Object System.Text.StringBuilder
    [void]$sb52SubNeg.AppendLine("module TestHotfix52SubNeg")
    for ($s = 0; $s -lt 11; $s++) {
        [void]$sb52SubNeg.AppendLine("signature PadS$s =")
        for ($v = 0; $v -lt 210; $v++) {
            [void]$sb52SubNeg.AppendLine("    val ps_${s}_${v} (x: int) : int")
        }
        [void]$sb52SubNeg.AppendLine("end")
    }
    [void]$sb52SubNeg.AppendLine("signature HighContractSig =")
    [void]$sb52SubNeg.AppendLine("    val inc (x: int) : int")
    [void]$sb52SubNeg.AppendLine("        require (0 <= x && x <= 1000000)")
    [void]$sb52SubNeg.AppendLine("        ensure fun r -> r = x + 1")
    [void]$sb52SubNeg.AppendLine("end")
    [void]$sb52SubNeg.AppendLine("module BadContractImpl : HighContractSig =")
    [void]$sb52SubNeg.AppendLine("    let inc (x: int) : int =")
    [void]$sb52SubNeg.AppendLine("        require (0 <= x && x <= 1000000)")
    [void]$sb52SubNeg.AppendLine("        ensure fun r -> r = x + 2")
    [void]$sb52SubNeg.AppendLine("        x + 2")
    $f52SubNeg = Join-Path $tmp "t52_neg_high_sub.clef"
    [System.IO.File]::WriteAllText($f52SubNeg, $sb52SubNeg.ToString(), [System.Text.UTF8Encoding]::new($false))
    $r52SubNeg = Run-Proc $ClefExe @("compile", $f52SubNeg, "--check-only", "--diag-format", "json", "--no-cache")
    Assert-Check "H52_HighIndex_ContractSubtypingRejection_NoCCS8514" (($r52SubNeg.ExitCode -ne 0) -and ($r52SubNeg.Combined -notmatch "CCS8514") -and ($r52SubNeg.Combined -match "CCS8460")) "rc=$($r52SubNeg.ExitCode) out=$($r52SubNeg.Combined.Substring(0, [Math]::Min(400, $r52SubNeg.Combined.Length)))"

    # -------------------------------------------------------------------------
    # 2. Issue #46: Unbox Generic Result<Struct, Enum> Returns (0 allocs, MLIR + Native + Tight Loop RSS)
    # -------------------------------------------------------------------------
    $src46 = @'
module TestHotfix46

type FrameError =
    | TooShort = 1
    | BadMagic = 2
    | BadChecksum = 3

type FrameKind =
    | Data = 0
    | Ack = 1
    | Ping = 2

type FrameHeader : struct =
    { Version: int
      Kind: FrameKind
      Flags: int
      PayloadLen: int
      SeqNum: int }

type MetaWrap : struct =
    { Header: FrameHeader
      IsUrgent: bool }

type SingleId : struct =
    { Id: int }

type Tagged<'T> : struct =
    { Tag: int
      Payload: 'T }

let okOf<'T, 'E> (v: 'T) : Result<'T, 'E> = Ok v
let errOf<'T, 'E> (e: 'E) : Result<'T, 'E> = Error e

let decodeSingle (x: int) : Result<SingleId, FrameError> =
    if x < 0 then Error FrameError.BadMagic
    else Ok { Id = x * 3 + 1 }

let decodeHeader (magic: int) (seq: int) (len: int) : Result<FrameHeader, FrameError> =
    if len < 4 then Error FrameError.TooShort
    elif magic <> 0xAB then Error FrameError.BadMagic
    elif (seq + len) % 17 = 13 then Error FrameError.BadChecksum
    else
        let h : FrameHeader =
            { Version = 2
              Kind = if seq % 3 = 0 then FrameKind.Ping elif seq % 2 = 0 then FrameKind.Ack else FrameKind.Data
              Flags = len &&& 7
              PayloadLen = len - 4
              SeqNum = seq }
        Ok h

let decodeNested (magic: int) (seq: int) (len: int) : Result<MetaWrap, FrameError> =
    match decodeHeader magic seq len with
    | Error e -> Error e
    | Ok h ->
        let h2 = { h with SeqNum = h.SeqNum + 1 }
        Ok { Header = h2; IsUrgent = h2.Flags > 3 }

let decodeGeneric (x: int) : Result<Tagged<FrameHeader>, FrameError> =
    match decodeHeader 0xAB x 12 with
    | Error e -> errOf e
    | Ok h -> okOf { Tag = x + 100; Payload = h }

let optHeader (ok: bool) (seq: int) : Option<FrameHeader> =
    if ok then Some { Version = 1; Kind = FrameKind.Data; Flags = 2; PayloadLen = 8; SeqNum = seq }
    else None

[<EntryPoint>]
let main (_: string array) : int =
    let mutable okSum = 0
    let mutable errSum = 0
    let mutable i = 0
    while i < 1000000 do
        match decodeHeader 0xAB i (4 + (i &&& 15)) with
        | Ok { Version = v; Kind = k; Flags = fl; PayloadLen = pl; SeqNum = sq } ->
            okSum <- okSum + v + int k + fl + pl + (sq &&& 7)
        | Error e ->
            errSum <- errSum + int e
        i <- i + 1
    let n1 =
        match decodeNested 0xAB 5 10 with
        | Ok m -> m.Header.SeqNum * 10 + (if m.IsUrgent then 1 else 0)
        | Error e -> -int e
    let g1 =
        match decodeGeneric 4 with
        | Ok t -> t.Tag + t.Payload.PayloadLen
        | Error e -> -int e
    let o1 =
        match optHeader true 77 with
        | Some h -> h.SeqNum
        | None -> -1
    let s1 =
        match decodeSingle 12 with
        | Ok sid -> sid.Id
        | Error e -> -int e
    let initR : Result<FrameHeader, FrameError> = Error FrameError.TooShort
    let arrR : Result<FrameHeader, FrameError> array = Array.create 2 initR
    arrR.[0] <- decodeHeader 0xAB 5 10
    let a1 =
        match arrR.[0] with
        | Ok h -> h.SeqNum
        | Error e -> -int e
    let eqOk = (decodeHeader 0xAB 5 10) = (decodeHeader 0xAB 5 10)
    let eqNe = (decodeHeader 0xAB 5 10) <> (decodeHeader 0x00 5 10)
    let eqBit = (if eqOk then 1 else 0) * 10 + (if eqNe then 1 else 0)
    Console.writeln $"{okSum}:{errSum}:{n1}:{g1}:{o1}:{eqBit}:{s1}:{a1}"
    0
'@
    $f46 = Join-Path $tmp "t46_unboxed_result.clef"
    $ir46 = Join-Path $tmp "t46_unboxed_result.mlir"
    $exe46 = Join-Path $tmp "t46_unboxed_result.exe"
    [System.IO.File]::WriteAllText($f46, $src46, [System.Text.UTF8Encoding]::new($false))

    $r46Ir = Run-Proc $ClefExe @("compile", $f46, "--emit-ir", "-o", $ir46, "--no-cache")
    if ($r46Ir.ExitCode -ne 0) {
        Assert-Check "H46_UnboxedResult_MlirZeroAlloc" $false "emit-ir failed: $($r46Ir.Combined)"
    } else {
        $mlir46 = [System.IO.File]::ReadAllText($ir46)
        $fnDec = Extract-FnIr $mlir46 "decodeHeader"
        $fnNest = Extract-FnIr $mlir46 "decodeNested"
        $fnGen = Extract-FnIr $mlir46 "decodeGeneric"
        $fnOpt = Extract-FnIr $mlir46 "optHeader"
        $fnSingle = Extract-FnIr $mlir46 "decodeSingle"
        $hasBadAlloc = ($fnDec -match 'memref\.alloc\b|@__phg_box_') -or
                       ($fnNest -match 'memref\.alloc\b|@__phg_box_') -or
                       ($fnGen -match 'memref\.alloc\b|@__phg_box_') -or
                       ($fnOpt -match 'memref\.alloc\b|@__phg_box_') -or
                       ($fnSingle -match 'memref\.alloc\b|@__phg_box_')
        $hasVecRet = ($fnDec -match '-> vector<\d+xi64>') -and ($fnNest -match '-> vector<\d+xi64>') -and ($fnGen -match '-> vector<\d+xi64>') -and ($fnOpt -match '-> vector<\d+xi64>') -and ($fnSingle -match '-> vector<2xi64>')
        $hasCast = $mlir46 -match 'unrealized_conversion_cast'
        Assert-Check "H46_UnboxedResult_MlirZeroAlloc" ((-not $hasBadAlloc) -and $hasVecRet -and (-not $hasCast)) "hasBadAlloc=$hasBadAlloc hasVecRet=$hasVecRet hasCast=$hasCast`ndecodeHeader:`n$fnDec"
    }

    $r46Bin = Run-Proc $ClefExe @("compile", $f46, "-o", $exe46, "--no-cache")
    if ($r46Bin.ExitCode -eq 0) {
        $psi46 = New-Object System.Diagnostics.ProcessStartInfo
        $psi46.FileName = $exe46
        $psi46.UseShellExecute = $false
        $psi46.RedirectStandardOutput = $true
        $psi46.RedirectStandardError = $true
        $p46 = [System.Diagnostics.Process]::Start($psi46)
        $o46 = $p46.StandardOutput.ReadToEndAsync()
        $e46 = $p46.StandardError.ReadToEndAsync()
        $peakRss = [int64]0
        while (-not $p46.WaitForExit(10)) {
            try {
                $p46.Refresh()
                if ($p46.PeakWorkingSet64 -gt $peakRss) { $peakRss = $p46.PeakWorkingSet64 }
            } catch {}
        }
        try {
            $p46.Refresh()
            if ($p46.PeakWorkingSet64 -gt $peakRss) { $peakRss = $p46.PeakWorkingSet64 }
        } catch {}
        $parts = $o46.Result.Trim().Split(':')
        $rssOk = $peakRss -lt (64L * 1024L * 1024L)
        $ok46Run = ($p46.ExitCode -eq 0) -and ($parts.Length -eq 8) -and
                   ([int64]$parts[0] -gt 0) -and ([int64]$parts[1] -gt 0) -and
                   ($parts[2] -eq "60") -and ($parts[3] -eq "112") -and
                   ($parts[4] -eq "77") -and ($parts[5] -eq "11") -and
                   ($parts[6] -eq "37") -and ($parts[7] -eq "5") -and $rssOk
        Assert-Check "H46_UnboxedResult_NativeExec_1MLoop" $ok46Run "rc=$($p46.ExitCode) out='$($o46.Result.Trim())' peakRssMB=$([Math]::Round($peakRss/1MB,2))"
    } else {
        Assert-Check "H46_UnboxedResult_NativeExec_1MLoop" $false "native compile failed: $($r46Bin.Combined)"
    }

    # -------------------------------------------------------------------------
    # 3. Issue #45: --target mcu Result<Struct, Enum> + Contracts + Framing (NO spurious CLEF7027)
    # -------------------------------------------------------------------------
    $src45 = @'
module TestHotfix45Mcu

type RadioErr =
    | ShortBuffer = 1
    | BadSync = 2
    | InvalidLength = 3

type PacketType =
    | Telemetry = 0
    | Command = 1
    | Beacon = 2

type FrameHeader : struct =
    { Sync: int
      PktType: PacketType
      PayloadOff: int
      PayloadLen: int }

let parseFrameHeader (buf: ReadOnlyView<int>) (offset: int) : Result<FrameHeader, RadioErr> =
    require (offset >= 0)
    if offset + 4 > buf.Length then
        Error RadioErr.ShortBuffer
    else
        let b0 = buf.[offset]
        let b1 = buf.[offset + 1]
        let b2 = buf.[offset + 2]
        let b3 = buf.[offset + 3]
        if b0 <> 0xA5 then
            Error RadioErr.BadSync
        elif b3 < 0 || offset + 4 + b3 > buf.Length then
            Error RadioErr.InvalidLength
        else
            let pt =
                if b1 = 0 then PacketType.Telemetry
                elif b1 = 1 then PacketType.Command
                else PacketType.Beacon
            Ok { Sync = b0; PktType = pt; PayloadOff = offset + 4; PayloadLen = b3 }

let handleFrame (buf: ReadOnlyView<int>) : int =
    require (buf.Length >= 0)
    ensure fun r -> r >= -3
    match parseFrameHeader buf 0 with
    | Error RadioErr.ShortBuffer -> -1
    | Error RadioErr.BadSync -> -2
    | Error _ -> -3
    | Ok hdr ->
        if hdr.PayloadOff >= 0 && hdr.PayloadOff < buf.Length && hdr.PayloadLen > 0 then
            let v = buf.[hdr.PayloadOff]
            let s = if v >= 0 then v else 0
            let k =
                match hdr.PktType with
                | PacketType.Telemetry -> 0
                | PacketType.Command -> 1
                | _ -> 2
            let sum = s + hdr.PayloadLen + k
            if sum >= 0 then sum else 0
        else
            if hdr.PayloadLen >= 0 then hdr.PayloadLen else 0

[<EntryPoint>]
let main () : int =
    let raw : int array = Array.zeroCreate 16
    raw.[0] <- 0xA5
    raw.[1] <- 1
    raw.[2] <- 0
    raw.[3] <- 2
    raw.[4] <- 42
    raw.[5] <- 99
    let v : ReadOnlyView<int> = View.slice 0 15 raw
    handleFrame v
'@
    $f45 = Join-Path $tmp "t45_mcu_framing.clef"
    $ir45 = Join-Path $tmp "t45_mcu_framing.mlir"
    $objM33 = Join-Path $tmp "t45_m33.o"
    $objM7 = Join-Path $tmp "t45_m7.o"
    [System.IO.File]::WriteAllText($f45, $src45, [System.Text.UTF8Encoding]::new($false))

    $r45Ir = Run-Proc $ClefExe @("compile", $f45, "--target", "mcu", "--emit-ir", "-o", $ir45, "--no-cache")
    $ok45Ir = ($r45Ir.ExitCode -eq 0) -and ($r45Ir.Combined -notmatch "CLEF7027")
    if ($ok45Ir) {
        $mlir45 = [System.IO.File]::ReadAllText($ir45)
        $fnP45 = Extract-FnIr $mlir45 "parseFrameHeader"
        $fnH45 = Extract-FnIr $mlir45 "handleFrame"
        $fnM45 = Extract-FnIr $mlir45 "main"
        $hasAlloc45 = ($fnP45 -match 'memref\.alloc\b|@__phg_box_') -or
                      ($fnH45 -match 'memref\.alloc\b|@__phg_box_') -or
                      ($fnM45 -match 'memref\.alloc\b|@__phg_box_')
        $hasVec45 = ($fnP45 -match '-> vector<5xi64>')
        Assert-Check "H45_McuFraming_ZeroCLEF7027_ZeroAlloc" ((-not $hasAlloc45) -and $hasVec45) "hasAlloc45=$hasAlloc45 hasVec45=$hasVec45`n$fnP45"
    } else {
        Assert-Check "H45_McuFraming_ZeroCLEF7027_ZeroAlloc" $false "rc=$($r45Ir.ExitCode) out=$($r45Ir.Combined)"
    }

    $r45M33 = Run-Proc $ClefExe @("compile", $f45, "--target", "mcu", "--mcpu", "cortex-m33", "-o", $objM33, "--no-cache")
    Assert-Check "H45_McuFraming_CortexM33_ObjEmit" (($r45M33.ExitCode -eq 0) -and (Test-Path $objM33) -and ((Get-Item $objM33).Length -gt 0)) "rc=$($r45M33.ExitCode) out=$($r45M33.Combined)"

    $r45M7 = Run-Proc $ClefExe @("compile", $f45, "--target", "mcu", "--mcpu", "cortex-m7", "-o", $objM7, "--no-cache")
    Assert-Check "H45_McuFraming_CortexM7_ObjEmit" (($r45M7.ExitCode -eq 0) -and (Test-Path $objM7) -and ((Get-Item $objM7).Length -gt 0)) "rc=$($r45M7.ExitCode) out=$($r45M7.Combined)"

    # Negative check 1: genuine Arena.reset use-after-reset MUST STILL fire CLEF7027!
    $src45NegArena = @'
module TestHotfix45NegArena
[<EntryPoint>]
let main (_: string array) : int =
    let a = Arena.create 256
    let v : View<int> = Arena.alloc a 4
    v.[0] <- 7
    Arena.reset a
    v.[0]
'@
    $f45NegA = Join-Path $tmp "t45_neg_arena.clef"
    [System.IO.File]::WriteAllText($f45NegA, $src45NegArena, [System.Text.UTF8Encoding]::new($false))
    $r45NegA = Run-Proc $ClefExe @("compile", $f45NegA, "--check-only", "--diag-format", "json", "--no-cache")
    Assert-Check "H45_Neg_GenuineArenaReset_CLEF7027" (($r45NegA.ExitCode -ne 0) -and ($r45NegA.Combined -match "CLEF7027")) "rc=$($r45NegA.ExitCode) out=$($r45NegA.Combined)"

    # Negative check 2: genuine dynamic heap allocation on --target mcu MUST STILL fire CLEF7027 / CCS8030!
    $src45NegHeap = @'
module TestHotfix45NegHeap
let allocDyn (n: int) : int array =
    require (n > 0)
    Array.zeroCreate n
[<EntryPoint>]
let main () : int =
    let a = allocDyn 16
    a.Length
'@
    $f45NegH = Join-Path $tmp "t45_neg_mcu_heap.clef"
    [System.IO.File]::WriteAllText($f45NegH, $src45NegHeap, [System.Text.UTF8Encoding]::new($false))
    $r45NegH = Run-Proc $ClefExe @("compile", $f45NegH, "--target", "mcu", "--emit-ir", "--no-cache")
    Assert-Check "H45_Neg_McuDynamicHeap_CLEF7027" (($r45NegH.ExitCode -ne 0) -and ($r45NegH.Combined -match "CLEF7027|CCS8030")) "rc=$($r45NegH.ExitCode) out=$($r45NegH.Combined)"

    # -------------------------------------------------------------------------
    # 4. Deliverable 2: PHG Zero-Cap Sweep (PhgForm Units > 2048, no FORM_MAX_GROW / WS_MAX_SLAB_CAP, PHG purity)
    # -------------------------------------------------------------------------
    $phgDir = Join-Path $WorkspaceRoot "Fidelity.PHG\src\Fidelity.PHG"
    $phgFiles = Get-ChildItem -Path $phgDir -Filter *.clef
    $purityHits = $phgFiles | Select-String -Pattern 'VmSoaTable|extern\s+let'
    Assert-Check "D2_PhgPurity_ZeroVmSoaOrExtern" ($null -eq $purityHits -or @($purityHits).Count -eq 0) "Found purity violations: $purityHits"

    $capHits = Select-String -Path @(
        (Join-Path $phgDir "PhgForm.clef"),
        (Join-Path $phgDir "PhgCertEmitted.clef")
    ) -Pattern 'WS_MAX_SLAB_CAP|FORM_MAX_GROW_'
    Assert-Check "D2_PhgZeroCap_NoArbitraryCeilings" ($null -eq $capHits -or @($capHits).Count -eq 0) "Found arbitrary ceilings: $($capHits -join '; ')"

    # Runtime demand-growth test: > 2,500 units in FormSoA via formBeginUnit
    $phgProjDir = Join-Path $tmp "phg_uncap_test"
    New-Item -ItemType Directory -Path $phgProjDir -Force | Out-Null
    $phgSrc = @'
module TestPhgFormUnitsUncap
open Fidelity.PHG.PhgForm

[<EntryPoint>]
let main (_: string array) : int =
    let f = formSoaCreate 64
    let mutable ok = true
    let mutable i = 0
    while i < 2600 && ok do
        let u = formBeginUnit f
        if u <> i then ok <- false
        i <- i + 1
    let ovf = f.Counts.[FC_OVERFLOW]
    let uCnt = f.Counts.[FC_UNIT]
    let uCap = f.Units.StartRow.Length
    Console.writeln $"{ok}:{ovf}:{uCnt}:{uCap >= 2600}"
    0
'@
    $phgClef = Join-Path $phgProjDir "Main.clef"
    $phgFidproj = Join-Path $phgProjDir "TestPhgUncap.fidproj"
    $phgExe = Join-Path $phgProjDir "TestPhgUncap.exe"
    $phgRef = (Join-Path $WorkspaceRoot "Fidelity.PHG\src\Fidelity.PHG\Fidelity.PHG.fidproj").Replace('\', '/')
    $fidprojTxt = @"
[package]
name = "TestPhgUncap"
version = "0.1.0"

[compilation]
output_kind = "console"

[dependencies]
"Fidelity.PHG" = { path = "$phgRef" }

[build]
sources = ["Main.clef"]
"@
    [System.IO.File]::WriteAllText($phgClef, $phgSrc, [System.Text.UTF8Encoding]::new($false))
    [System.IO.File]::WriteAllText($phgFidproj, $fidprojTxt, [System.Text.UTF8Encoding]::new($false))
    $rPhgBin = Run-Proc $ClefExe @("compile", $phgFidproj, "-o", $phgExe, "--no-cache")
    if ($rPhgBin.ExitCode -eq 0) {
        $rPhgRun = Run-Proc $phgExe @()
        Assert-Check "D2_PhgForm_2600Units_UnboundedGrowth" ($rPhgRun.ExitCode -eq 0 -and $rPhgRun.Stdout.Trim() -eq "true:0:2600:true") "rc=$($rPhgRun.ExitCode) out='$($rPhgRun.Stdout.Trim())'"
    } else {
        Assert-Check "D2_PhgForm_2600Units_UnboundedGrowth" $false "compile failed: $($rPhgBin.Combined)"
    }

    # -------------------------------------------------------------------------
    # 5. Round-2 Adversarial Regressions (D1 nested 1-word struct, D2 MCU fail-closed containers/closures, D3 copy-update side effects)
    # -------------------------------------------------------------------------
    $srcR2D1 = @'
module TestR2D1NestedSingleWord

type Err =
    | Fail = 1
    | Range = 2

type Inner : struct =
    { V: int }

type Outer : struct =
    { I: Inner }

type Wrap1<'T> : struct =
    { X: 'T }

type Pair : struct =
    { O: Outer
      Y: int }

type FrameHdr : struct =
    { Sync: int
      Len: int }

type Envelope : struct =
    { Hdr: FrameHdr }

let mkOuter (v: int) : Result<Outer, Err> =
    if v < 0 then Error Err.Fail
    else Ok { I = { V = v } }

let mkGeneric (v: int) : Result<Wrap1<Inner>, Err> =
    if v < 0 then Error Err.Range
    else Ok { X = { V = v + 1 } }

let mkPair (v: int) (y: int) : Result<Pair, Err> =
    if v < 0 then Error Err.Fail
    else Ok { O = { I = { V = v } }; Y = y }

let mkEnvelope (s: int) (l: int) : Result<Envelope, Err> =
    if l < 0 then Error Err.Range
    else Ok { Hdr = { Sync = s; Len = l } }

[<EntryPoint>]
let main (_: string array) : int =
    let a =
        match mkOuter 11 with
        | Ok { I = { V = v } } -> v
        | Error _ -> -1
    let b =
        match mkGeneric 20 with
        | Ok w -> w.X.V
        | Error _ -> -1
    let c =
        match mkPair 30 40 with
        | Ok p -> p.O.I.V + p.Y
        | Error _ -> -1
    let d =
        match mkEnvelope 5 6 with
        | Ok e -> e.Hdr.Sync + e.Hdr.Len
        | Error _ -> -1
    let eqOk = ({ I = { V = 7 } } : Outer) = ({ I = { V = 7 } } : Outer)
    let eqNe = ({ I = { V = 7 } } : Outer) <> ({ I = { V = 8 } } : Outer)
    Console.writeln $"{a}:{b}:{c}:{d}:{eqOk}:{eqNe}"
    0
'@
    $fR2D1 = Join-Path $tmp "r2_d1_host.clef"
    $irR2D1 = Join-Path $tmp "r2_d1_host.mlir"
    $exeR2D1 = Join-Path $tmp "r2_d1_host.exe"
    [System.IO.File]::WriteAllText($fR2D1, $srcR2D1, [System.Text.UTF8Encoding]::new($false))
    $rR2D1Ir = Run-Proc $ClefExe @("compile", $fR2D1, "--emit-ir", "-o", $irR2D1, "--no-cache")
    if ($rR2D1Ir.ExitCode -eq 0) {
        $mlirD1 = [System.IO.File]::ReadAllText($irR2D1)
        $fnO = Extract-FnIr $mlirD1 "mkOuter"
        $fnG = Extract-FnIr $mlirD1 "mkGeneric"
        $fnP = Extract-FnIr $mlirD1 "mkPair"
        $fnE = Extract-FnIr $mlirD1 "mkEnvelope"
        $hasAllocD1 = ($fnO -match 'memref\.alloc\b|@__phg_box_') -or
                      ($fnG -match 'memref\.alloc\b|@__phg_box_') -or
                      ($fnP -match 'memref\.alloc\b|@__phg_box_') -or
                      ($fnE -match 'memref\.alloc\b|@__phg_box_')
        $hasVecD1 = ($fnO -match '-> vector<2xi64>') -and
                    ($fnG -match '-> vector<2xi64>') -and
                    ($fnP -match '-> vector<3xi64>') -and
                    ($fnE -match '-> vector<3xi64>')
        Assert-Check "R2_D1_Host_NestedSingleWord_ZeroAlloc" ((-not $hasAllocD1) -and $hasVecD1) "hasAllocD1=$hasAllocD1 hasVecD1=$hasVecD1`n$fnO`n$fnG`n$fnP`n$fnE"
    } else {
        Assert-Check "R2_D1_Host_NestedSingleWord_ZeroAlloc" $false "rc=$($rR2D1Ir.ExitCode) out=$($rR2D1Ir.Combined)"
    }
    $rR2D1Bin = Run-Proc $ClefExe @("compile", $fR2D1, "-o", $exeR2D1, "--no-cache")
    if ($rR2D1Bin.ExitCode -eq 0) {
        $rR2D1Run = Run-Proc $exeR2D1 @()
        Assert-Check "R2_D1_Host_NestedSingleWord_Exec" ($rR2D1Run.ExitCode -eq 0 -and $rR2D1Run.Stdout.Trim() -eq "11:21:70:11:true:true") "rc=$($rR2D1Run.ExitCode) out='$($rR2D1Run.Stdout.Trim())'"
    } else {
        Assert-Check "R2_D1_Host_NestedSingleWord_Exec" $false "compile failed: $($rR2D1Bin.Combined)"
    }

    # D1 on --target mcu (Cortex-M33 .o MUST have zero malloc / __phg_box_* symbols)
    $srcR2D1Mcu = @'
module TestR2D1Mcu
type Err =
    | Fail = 1
type Inner : struct =
    { V: int }
type Outer : struct =
    { I: Inner }
type Wrap1<'T> : struct =
    { X: 'T }
let mkOuter (v: int) : Result<Outer, Err> =
    if v < 0 then Error Err.Fail
    else Ok { I = { V = v } }
let mkWrap (v: int) : Result<Wrap1<Inner>, Err> =
    if v < 0 then Error Err.Fail
    else Ok { X = { V = v + 2 } }
[<EntryPoint>]
let main () : int =
    let arr : Outer array = Array.zeroCreate 4
    arr.[0] <- { I = { V = 10 } }
    let a =
        match mkOuter arr.[0].I.V with
        | Ok o -> o.I.V
        | Error _ -> -1
    let b =
        match mkWrap a with
        | Ok w -> w.X.V
        | Error _ -> -2
    a + b
'@
    $fR2D1Mcu = Join-Path $tmp "r2_d1_mcu.clef"
    $objR2D1Mcu = Join-Path $tmp "r2_d1_mcu.o"
    [System.IO.File]::WriteAllText($fR2D1Mcu, $srcR2D1Mcu, [System.Text.UTF8Encoding]::new($false))
    $rR2D1Mcu = Run-Proc $ClefExe @("compile", $fR2D1Mcu, "--target", "mcu", "--mcpu", "cortex-m33", "-o", $objR2D1Mcu, "--no-cache")
    if ($rR2D1Mcu.ExitCode -eq 0 -and (Test-Path $objR2D1Mcu)) {
        $objBytes = [System.IO.File]::ReadAllBytes($objR2D1Mcu)
        $objAscii = [System.Text.Encoding]::ASCII.GetString($objBytes)
        $hasBadSym = ($objAscii.Contains("__phg_box_") -or $objAscii.Contains("malloc"))
        Assert-Check "R2_D1_Mcu_NestedSingleWord_ZeroHeapSymbols" (-not $hasBadSym) "Found malloc/__phg_box_ in Cortex-M33 .o!"
    } else {
        Assert-Check "R2_D1_Mcu_NestedSingleWord_ZeroHeapSymbols" $false "rc=$($rR2D1Mcu.ExitCode) out=$($rR2D1Mcu.Combined)"
    }

    # D2: --target mcu MUST fail closed with CLEF7027/CCS8030 on boxed containers/closures/refs of Result<Struct, Enum>
    $d2Cases = @(
        @{ Name = "ArrCreate"; Code = @'
module TestD2ArrCreate
type RadioErr = | BadSync = 1
type FrameHeader : struct = { Sync: int; Len: int }
[<EntryPoint>]
let main () : int =
    let r : Result<FrameHeader, RadioErr> = Ok { Sync = 1; Len = 2 }
    let xs : Result<FrameHeader, RadioErr> array = Array.create 4 r
    match xs.[0] with | Ok f -> f.Len | Error _ -> -1
'@ },
        @{ Name = "ArrZeroCreateOption"; Code = @'
module TestD2ArrZeroOption
type FrameHeader : struct = { Sync: int; Len: int }
[<EntryPoint>]
let main () : int =
    let xs : Option<FrameHeader> array = Array.zeroCreate 4
    match xs.[0] with | Some f -> f.Len | None -> 0
'@ },
        @{ Name = "ArrZeroCreateStruct"; Code = @'
module TestD2ArrZeroStruct
type FrameHeader : struct = { Sync: int; Len: int }
[<EntryPoint>]
let main () : int =
    let xs : FrameHeader array = Array.zeroCreate 4
    xs.[0].Len
'@ },
        @{ Name = "ArrLit"; Code = @'
module TestD2ArrLit
type RadioErr = | BadSync = 1
type FrameHeader : struct = { Sync: int; Len: int }
[<EntryPoint>]
let main () : int =
    let xs : Result<FrameHeader, RadioErr> array = [| Ok { Sync = 1; Len = 2 }; Error RadioErr.BadSync |]
    match xs.[0] with | Ok f -> f.Len | Error _ -> -1
'@ },
        @{ Name = "ClosureCap"; Code = @'
module TestD2ClosureCap
type RadioErr = | BadSync = 1
type FrameHeader : struct = { Sync: int; Len: int }
let apply (f: int -> int) (x: int) : int = f x
[<EntryPoint>]
let main () : int =
    let r : Result<FrameHeader, RadioErr> = Ok { Sync = 1; Len = 2 }
    apply (fun x -> match r with | Ok f -> f.Len + x | Error _ -> x) 3
'@ },
        @{ Name = "LocalRef"; Code = @'
module TestD2LocalRef
type RadioErr = | BadSync = 1
type FrameHeader : struct = { Sync: int; Len: int }
[<EntryPoint>]
let main () : int =
    let r = ref (Ok ({ Sync = 1; Len = 2 } : FrameHeader) : Result<FrameHeader, RadioErr>)
    match !r with | Ok f -> f.Len | Error _ -> -1
'@ }
    )
    $d2AllOk = $true
    $d2Msgs = [System.Collections.Generic.List[string]]::new()
    foreach ($c in $d2Cases) {
        $fc = Join-Path $tmp ("r2_d2_" + $c.Name + ".clef")
        $oc = Join-Path $tmp ("r2_d2_" + $c.Name + ".o")
        [System.IO.File]::WriteAllText($fc, $c.Code, [System.Text.UTF8Encoding]::new($false))
        $rChk = Run-Proc $ClefExe @("compile", $fc, "--target", "mcu", "--check-only", "--no-cache")
        $rObj = Run-Proc $ClefExe @("compile", $fc, "--target", "mcu", "--mcpu", "cortex-m33", "-o", $oc, "--no-cache")
        $okChk = ($rChk.ExitCode -ne 0) -and ($rChk.Combined -match "CLEF7027|CCS8030")
        $okObj = ($rObj.ExitCode -ne 0) -and ($rObj.Combined -match "CLEF7027|CCS8030")
        if (-not ($okChk -and $okObj)) {
            $d2AllOk = $false
            $d2Msgs.Add("$($c.Name): chk=($($rChk.ExitCode)) obj=($($rObj.ExitCode)) out=$($rObj.Combined)")
        }
    }
    Assert-Check "R2_D2_Mcu_BoxedContainersAndClosures_FailClosed" $d2AllOk ($d2Msgs -join "`n")

    # D3: Single-word : struct copy-update MUST evaluate side-effecting base expression before field update
    $srcR2D3 = @'
module TestR2D3CopyUpdateSideEffect

type TokenId : struct =
    { Id: int }

type NestedId : struct =
    { Inner: TokenId }

type BoundedId : struct =
    { B: int }
    invariant (B >= 0 && B <= 100)

[<EntryPoint>]
let main (_: string array) : int =
    let mutable hits1 = 0
    let getBase () : TokenId =
        hits1 <- hits1 + 1
        { Id = 1 }
    let t1 = { getBase () with Id = 99 }

    let mutable hits2 = 0
    let getNested () : NestedId =
        hits2 <- hits2 + 1
        { Inner = { Id = 2 } }
    let t2 = { getNested () with Inner = { Id = 77 } }

    let mutable hits3 = 0
    let getBounded () : BoundedId =
        hits3 <- hits3 + 1
        { B = 3 }
    let t3 = { getBounded () with B = 42 }

    Console.writeln $"{hits1}:{t1.Id}:{hits2}:{t2.Inner.Id}:{hits3}:{t3.B}"
    0
'@
    $fR2D3 = Join-Path $tmp "r2_d3_copy_update.clef"
    $exeR2D3 = Join-Path $tmp "r2_d3_copy_update.exe"
    [System.IO.File]::WriteAllText($fR2D3, $srcR2D3, [System.Text.UTF8Encoding]::new($false))
    $rR2D3Bin = Run-Proc $ClefExe @("compile", $fR2D3, "-o", $exeR2D3, "--no-cache")
    if ($rR2D3Bin.ExitCode -eq 0) {
        $rR2D3Run = Run-Proc $exeR2D3 @()
        Assert-Check "R2_D3_SingleWordCopyUpdate_PreservesBaseSideEffect" ($rR2D3Run.ExitCode -eq 0 -and $rR2D3Run.Stdout.Trim() -eq "1:99:1:77:1:42") "rc=$($rR2D3Run.ExitCode) out='$($rR2D3Run.Stdout.Trim())'"
    } else {
        Assert-Check "R2_D3_SingleWordCopyUpdate_PreservesBaseSideEffect" $false "compile failed: $($rR2D3Bin.Combined)"
    }
}
finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "=== Summary: $passed passed, $failed failed ==="
if ($failed -ne 0) { exit 1 }
exit 0
