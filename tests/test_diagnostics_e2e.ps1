param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$ClefxExe = "$env:LOCALAPPDATA\Clef\bin\clefx.exe",
    [string]$ClefLspExe = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tmp = Join-Path $env:TEMP ("clef_diag_e2e_" + [guid]::NewGuid().ToString("N"))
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
        $p.StandardInput.Write($StdinText)
        $p.StandardInput.Close()
    }
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(30000)) {
        try { $p.Kill() } catch {}
        throw "Process timed out: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{
        ExitCode = $p.ExitCode
        Stdout = $outTask.Result
        Stderr = $errTask.Result
    }
}

try {
    # -----------------------------------------------------------------
    # DIAG_01: Multi-file .fidproj exact file:line:col + snippet + caret + hint
    # -----------------------------------------------------------------
    $mfDir = Join-Path $tmp "multifile"
    New-Item -ItemType Directory -Path $mfDir -Force | Out-Null
    Set-Content -Path (Join-Path $mfDir "Lib.clef") -NoNewline -Value @"
module MultiDiag.Lib

let helper (x: int) : int = x + 1
"@
    Set-Content -Path (Join-Path $mfDir "App.clef") -NoNewline -Value @"
module MultiDiag.App
open MultiDiag.Lib

let bad (h: JsRef<string>) : int = h + 1

[<EntryPoint>]
let main (_: string array) : int = helper 41
"@
    Set-Content -Path (Join-Path $mfDir "Multi.fidproj") -NoNewline -Value @"
[package]
name = "MultiDiag"
version = "0.1.0"

[build]
sources = ["Lib.clef", "App.clef"]
output_kind = "console"
"@
    $r1 = Run-Proc $ClefExe @("compile", (Join-Path $mfDir "Multi.fidproj"), "--check-only")
    $hasErrHdr = $r1.Stderr -match "error\[CCS8091\] \[ForeignOpForbidden\]:"
    $hasFileLoc = $r1.Stderr -match "App\.clef:4:"
    $hasSnippet = $r1.Stderr -match "4 \| let bad \(h: JsRef<string>\)"
    $hasCaret = $r1.Stderr -match "\|" -and $r1.Stderr -match "\^"
    $hasHint = $r1.Stderr -match "  = hint: "
    # Ensure no duplicate raw unformatted CCS8091 spam line
    $ccs8091Lines = @($r1.Stderr -split "`r?`n" | Where-Object { $_ -match "CCS8091" })
    Assert-Check "DIAG_01 multi-file CLI text diagnostic" ($r1.ExitCode -ne 0 -and $hasErrHdr -and $hasFileLoc -and $hasSnippet -and $hasCaret -and $hasHint -and $ccs8091Lines.Count -eq 1) "rc=$($r1.ExitCode) count=$($ccs8091Lines.Count)`n$($r1.Stderr)"

    # -----------------------------------------------------------------
    # DIAG_02: Boundary Grade (CCS8090) + ReadOnly mutation (CCS8020) + Foreign Subsumption (CCS8092)
    # -----------------------------------------------------------------
    $fGrade = Join-Path $tmp "bad_grade.clef"
    Set-Content -Path $fGrade -NoNewline -Value @"
module BadGrade

[<JsExtern("Math.abs")>]
val jsAbs (x: int) : int

[<GradeZero>]
let pureCaller (x: int) : int = jsAbs x

[<EntryPoint>]
let main (_: string array) : int = pureCaller 5
"@
    $r2a = Run-Proc $ClefExe @("compile", $fGrade, "--check-only")
    Assert-Check "DIAG_02a GradeZero boundary CCS8090" ($r2a.ExitCode -ne 0 -and ($r2a.Stderr -match "error\[CCS8090\] \[BoundaryGradeViolation\]:") -and ($r2a.Stderr -match "bad_grade\.clef:7:") -and ($r2a.Stderr -match "= hint:")) "rc=$($r2a.ExitCode)`n$($r2a.Stderr)"

    $fAccess = Join-Path $tmp "bad_access.clef"
    Set-Content -Path $fAccess -NoNewline -Value @"
module BadAccess

let mutateRo ([<ReadOnly>] a: int array) : unit =
    a.[0] <- 99

[<EntryPoint>]
let main (_: string array) : int = 0
"@
    $r2b = Run-Proc $ClefExe @("compile", $fAccess, "--check-only")
    Assert-Check "DIAG_02b ReadOnly mutation CCS8020" ($r2b.ExitCode -ne 0 -and ($r2b.Stderr -match "error\[CCS8020\] \[ImmutableMutation\]:") -and ($r2b.Stderr -match "bad_access\.clef:4:") -and ($r2b.Stderr -match "= hint:")) "rc=$($r2b.ExitCode)`n$($r2b.Stderr)"

    $fSub = Join-Path $tmp "bad_sub.clef"
    Set-Content -Path $fSub -NoNewline -Value @"
module BadSub

let widen (h: JsRef<int>) : JsValue = h

[<EntryPoint>]
let main (_: string array) : int = 0
"@
    $r2c = Run-Proc $ClefExe @("compile", $fSub, "--check-only")
    Assert-Check "DIAG_02c Foreign subsumption CCS8092" ($r2c.ExitCode -ne 0 -and ($r2c.Stderr -match "error\[CCS8092\] \[ForeignSubsumptionForbidden\]:") -and ($r2c.Stderr -match "bad_sub\.clef:3:") -and ($r2c.Stderr -match "= hint:")) "rc=$($r2c.ExitCode)`n$($r2c.Stderr)"

    # -----------------------------------------------------------------
    # DIAG_03: Proof refuted (CCS8482) and Proof unsettled (CCS8483)
    # -----------------------------------------------------------------
    $fRef = Join-Path $tmp "bad_proof_refuted.clef"
    Set-Content -Path $fRef -NoNewline -Value @"
module BadProofRef

prove broken (x: int) =
    require (x > 0)
    ensure (x < 0)

[<EntryPoint>]
let main (_: string array) : int = 0
"@
    $r3a = Run-Proc $ClefExe @("compile", $fRef, "--check-only")
    Assert-Check "DIAG_03a Proof refuted CCS8482" ($r3a.ExitCode -ne 0 -and ($r3a.Stderr -match "error\[CCS8482\] \[PostconditionRefuted\]:") -and ($r3a.Stderr -match "bad_proof_refuted\.clef:5:") -and ($r3a.Stderr -match "= hint:")) "rc=$($r3a.ExitCode)`n$($r3a.Stderr)"

    $fUns = Join-Path $tmp "bad_proof_unsettled.clef"
    Set-Content -Path $fUns -NoNewline -Value @"
module BadProofUns

prove openBound (x: int) =
    ensure (x > 10)

[<EntryPoint>]
let main (_: string array) : int = 0
"@
    $r3b = Run-Proc $ClefExe @("compile", $fUns, "--check-only")
    Assert-Check "DIAG_03b Proof unsettled CCS8483" ($r3b.ExitCode -ne 0 -and ($r3b.Stderr -match "error\[CCS8483\] \[PostconditionUnsettled\]:") -and ($r3b.Stderr -match "bad_proof_unsettled\.clef:4:") -and ($r3b.Stderr -match "= hint:")) "rc=$($r3b.ExitCode)`n$($r3b.Stderr)"

    # -----------------------------------------------------------------
    # DIAG_04: Static obligation violated (CCS8350 DivisorNonZero)
    # -----------------------------------------------------------------
    $fDiv = Join-Path $tmp "bad_div0.clef"
    Set-Content -Path $fDiv -NoNewline -Value @"
module BadDiv0

let boom () : int = 10 / 0

[<EntryPoint>]
let main (_: string array) : int = boom ()
"@
    $r4 = Run-Proc $ClefExe @("compile", $fDiv, "--check-only")
    Assert-Check "DIAG_04 Obligation div-by-zero CCS8350" ($r4.ExitCode -ne 0 -and ($r4.Stderr -match "error\[CCS8350\] \[DivisorNonZero\]:") -and ($r4.Stderr -match "bad_div0\.clef:3:") -and ($r4.Stderr -match "= hint:")) "rc=$($r4.ExitCode)`n$($r4.Stderr)"

    # -----------------------------------------------------------------
    # DIAG_05: Machine-readable JSON output on failure
    # -----------------------------------------------------------------
    $r5 = Run-Proc $ClefExe @("compile", (Join-Path $mfDir "Multi.fidproj"), "--check-only", "--diag-format", "json")
    $j5 = $null
    try { $j5 = $r5.Stdout | ConvertFrom-Json } catch {}
    $ok5 = ($r5.ExitCode -ne 0) -and ($null -ne $j5) -and ($j5.schemaVersion -eq 1) -and ($j5.ok -eq $false) -and ($j5.summary.errors -ge 1) -and ($j5.diagnostics.Count -ge 1) -and ($j5.diagnostics[0].code -eq "CCS8091") -and ($j5.diagnostics[0].line -eq 4) -and ($j5.diagnostics[0].file -match "App\.clef") -and ($j5.diagnostics[0].hint.Length -gt 0) -and ($j5.diagnostics[0].snippet -match "let bad") -and ($r5.Stderr.Trim().Length -eq 0)
    Assert-Check "DIAG_05 --diag-format json on failure" $ok5 "rc=$($r5.ExitCode) stdout=$($r5.Stdout) stderr=$($r5.Stderr)"

    # -----------------------------------------------------------------
    # DIAG_06: JSON + --analysis on passing Composer.fidproj (20 files, 33k LOC)
    # -----------------------------------------------------------------
    $composerFidproj = Join-Path $root "src\Composer.fidproj"
    $r6a = Run-Proc $ClefExe @("compile", $composerFidproj, "--check-only", "--diag-format", "json")
    $j6 = $null
    try { $j6 = $r6a.Stdout | ConvertFrom-Json } catch {}
    $ok6a = ($r6a.ExitCode -eq 0) -and ($null -ne $j6) -and ($j6.schemaVersion -eq 1) -and ($j6.ok -eq $true) -and ($j6.diagnostics.Count -eq 0) -and ($j6.summary.functions.total -gt 500) -and ($j6.summary.contracts.proved -gt 500) -and ($j6.summary.obligations.total -gt 0)
    Assert-Check "DIAG_06a --diag-format json on Composer.fidproj" $ok6a "rc=$($r6a.ExitCode) stdout=$($r6a.Stdout)"

    $r6b = Run-Proc $ClefExe @("compile", $composerFidproj, "--check-only", "--analysis")
    $ok6b = ($r6b.ExitCode -eq 0) -and ($r6b.Stdout -match "check: OK") -and ($r6b.Stdout -match "analysis: \d+ fn \(\d+ grade0, \d+ jsExtern, \d+ cExtern\) \| obligations: \d+/\d+ discharged.* \| contracts: \d+/\d+ proved")
    Assert-Check "DIAG_06b --check-only --analysis on Composer.fidproj" $ok6b "rc=$($r6b.ExitCode) stdout=$($r6b.Stdout)"

    # -----------------------------------------------------------------
    # DIAG_07: clefx script diagnostics & REPL #analysis
    # -----------------------------------------------------------------
    $fScript = Join-Path $tmp "bad_script.clefx"
    Set-Content -Path $fScript -NoNewline -Value @"
module BadScript
let x : int = unknownVar + 1
[<EntryPoint>]
let main (_: string array) : int = x
"@
    $r7a = Run-Proc $ClefxExe @($fScript, "--check-only")
    Assert-Check "DIAG_07a clefx script structured diagnostic" ($r7a.ExitCode -ne 0 -and ($r7a.Stderr -match "error\[CCS0039\] \[UndefinedIdent\]:") -and ($r7a.Stderr -match "bad_script\.clefx:2:")) "rc=$($r7a.ExitCode)`n$($r7a.Stderr)"

    $replIn = "let add (x: int) (y: int) : int = x + y`n#analysis`n#quit`n"
    $r7b = Run-Proc $ClefxExe @() $replIn
    Assert-Check "DIAG_07b clefx REPL #analysis" ($r7b.ExitCode -eq 0 -and ($r7b.Stdout -match "val add :") -and ($r7b.Stdout -match "analysis: 1 fn")) "rc=$($r7b.ExitCode) stdout=$($r7b.Stdout)"

    # -----------------------------------------------------------------
    # DIAG_08: clef-lsp unified diagnostics (CCS8090 + hint) & Boundary hover
    # -----------------------------------------------------------------
    $lspFile = Join-Path $tmp "lsp_boundary.clef"
    $lspText = "module LspBoundary`n`n[<JsExtern(`"Math.abs`")>]`nval jsAbs (x: int) : int`n`n[<GradeZero>]`nlet pureFn (x: int) : int = x + 1`n`n[<GradeZero>]`nlet badPure (x: int) : int = jsAbs x`n`n[<EntryPoint>]`nlet main (_: string array) : int = pureFn 1`n"
    Set-Content -Path $lspFile -NoNewline -Value $lspText
    $lspUri = "file:///" + ($lspFile -replace '\\', '/')

    function Make-LspMsg([string]$Json) {
        $len = [System.Text.Encoding]::UTF8.GetByteCount($Json)
        return "Content-Length: $len`r`n`r`n$Json"
    }
    $escText = ($lspText -replace '\\', '\\' -replace '"', '\"' -replace "`n", '\n')
    $lspPayload = ""
    $lspPayload += Make-LspMsg '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"rootUri":null,"capabilities":{}}}'
    $lspPayload += Make-LspMsg '{"jsonrpc":"2.0","method":"initialized","params":{}}'
    $lspPayload += Make-LspMsg "{`"jsonrpc`":`"2.0`",`"method`":`"textDocument/didOpen`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`",`"languageId`":`"clef`",`"version`":1,`"text`":`"$escText`"}}}"
    # Hover over jsAbs on line 3 col 5 and pureFn on line 6 col 5
    $lspPayload += Make-LspMsg "{`"jsonrpc`":`"2.0`",`"id`":2,`"method`":`"textDocument/hover`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`"},`"position`":{`"line`":3,`"character`":5}}}"
    $lspPayload += Make-LspMsg "{`"jsonrpc`":`"2.0`",`"id`":3,`"method`":`"textDocument/hover`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`"},`"position`":{`"line`":6,`"character`":5}}}"
    $lspPayload += Make-LspMsg '{"jsonrpc":"2.0","id":4,"method":"shutdown","params":null}'
    $lspPayload += Make-LspMsg '{"jsonrpc":"2.0","method":"exit","params":null}'

    $r8 = Run-Proc $ClefLspExe @() $lspPayload
    $hasLsp8090 = ($r8.Stdout -match '"code":"CCS8090"') -and ($r8.Stdout -match 'hint:')
    $hasHoverJsExt = $r8.Stdout -match '\*\*Boundary:\*\* `\[<JsExtern>\]`'
    $hasHoverGrade0 = $r8.Stdout -match '\*\*Boundary:\*\* `\[<GradeZero>\]`'
    Assert-Check "DIAG_08 clef-lsp unified CCS8090 + Boundary hover" ($hasLsp8090 -and $hasHoverJsExt -and $hasHoverGrade0) "has8090=$hasLsp8090 jsExt=$hasHoverJsExt g0=$hasHoverGrade0`n$($r8.Stdout)"
}
finally {
    Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "Diagnostics E2E Summary: $passed passed, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
