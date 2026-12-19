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

let gradeZero pureCaller (x: int) : int = jsAbs x

[<EntryPoint>]
let main (_: string array) : int = pureCaller 5
"@
    $r2a = Run-Proc $ClefExe @("compile", $fGrade, "--check-only")
    Assert-Check "DIAG_02a GradeZero boundary CCS8090" ($r2a.ExitCode -ne 0 -and ($r2a.Stderr -match "error\[CCS8090\] \[BoundaryGradeViolation\]:") -and ($r2a.Stderr -match "bad_grade\.clef:6:") -and ($r2a.Stderr -match "= hint:")) "rc=$($r2a.ExitCode)`n$($r2a.Stderr)"

    $fAccess = Join-Path $tmp "bad_access.clef"
    Set-Content -Path $fAccess -NoNewline -Value @"
module BadAccess

let mutateRo (a: inref<int array>) : unit =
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
    $ccs8482Lines = @($r3a.Stderr -split "`r?`n" | Where-Object { $_ -match "CCS8482" })
    Assert-Check "DIAG_03a Proof refuted CCS8482 (single formatted line)" ($r3a.ExitCode -ne 0 -and $ccs8482Lines.Count -eq 1 -and ($r3a.Stderr -match "error\[CCS8482\] \[PostconditionRefuted\]:") -and ($r3a.Stderr -match "bad_proof_refuted\.clef:5:") -and ($r3a.Stderr -match "= hint:")) "rc=$($r3a.ExitCode) cnt=$($ccs8482Lines.Count)`n$($r3a.Stderr)"

    # An unconstrained integer has a concrete counterexample. Keep its diagnostic
    # distinct from an unsupported proof for which the kernel found no witness.
    $fFalse = Join-Path $tmp "bad_proof_falsifiable.clef"
    Set-Content -Path $fFalse -NoNewline -Value @"
module BadProofFalse

prove openBound (x: int) =
    ensure (x > 10)

[<EntryPoint>]
let main (_: string array) : int = 0
"@
    $r3c = Run-Proc $ClefExe @("compile", $fFalse, "--check-only")
    $falsifiableLines = @($r3c.Stderr -split "`r?`n" | Where-Object { $_ -match "CCS8483" })
    Assert-Check "DIAG_03c Falsifiable CCS8483 (single formatted line)" ($r3c.ExitCode -ne 0 -and $falsifiableLines.Count -eq 1 -and ($r3c.Stderr -match "error\[CCS8483\] \[ContractFalsifiable\]:") -and ($r3c.Stderr -match "bad_proof_falsifiable\.clef:4:") -and ($r3c.Stderr -match "= hint:")) "rc=$($r3c.ExitCode) cnt=$($falsifiableLines.Count)`n$($r3c.Stderr)"

    $fUns = Join-Path $tmp "bad_proof_unsettled.clef"
    Set-Content -Path $fUns -NoNewline -Value @"
module BadProofUns

prove openBound (a: int array) =
    ensure (a.Length > 10)

[<EntryPoint>]
let main (_: string array) : int = 0
"@
    $r3b = Run-Proc $ClefExe @("compile", $fUns, "--check-only")
    $ccs8483Lines = @($r3b.Stderr -split "`r?`n" | Where-Object { $_ -match "CCS8483" })
    Assert-Check "DIAG_03b Proof unsettled CCS8483 (single formatted line)" ($r3b.ExitCode -ne 0 -and $ccs8483Lines.Count -eq 1 -and ($r3b.Stderr -match "error\[CCS8483\] \[PostconditionUnsettled\]:") -and ($r3b.Stderr -match "bad_proof_unsettled\.clef:4:") -and ($r3b.Stderr -match "= hint:")) "rc=$($r3b.ExitCode) cnt=$($ccs8483Lines.Count)`n$($r3b.Stderr)"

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
    $lspText = "module LspBoundary`n`n[<JsExtern(`"Math.abs`")>]`nval jsAbs (x: int) : int`n`n`nlet gradeZero pureFn (x: int) : int = x + 1`n`n`nlet gradeZero badPure (x: int) : int = jsAbs x`n`n[<EntryPoint>]`nlet main (_: string array) : int = pureFn 1`n"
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
    # Hover over jsAbs on line 3 col 5 and pureFn on line 6 col 16
    $lspPayload += Make-LspMsg "{`"jsonrpc`":`"2.0`",`"id`":2,`"method`":`"textDocument/hover`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`"},`"position`":{`"line`":3,`"character`":5}}}"
    $lspPayload += Make-LspMsg "{`"jsonrpc`":`"2.0`",`"id`":3,`"method`":`"textDocument/hover`",`"params`":{`"textDocument`":{`"uri`":`"$lspUri`"},`"position`":{`"line`":6,`"character`":16}}}"
    $lspPayload += Make-LspMsg '{"jsonrpc":"2.0","id":4,"method":"shutdown","params":null}'
    $lspPayload += Make-LspMsg '{"jsonrpc":"2.0","method":"exit","params":null}'

    $r8 = Run-Proc $ClefLspExe @() $lspPayload
    $hasLsp8090 = ($r8.Stdout -match '"code":"CCS8090"') -and ($r8.Stdout -match 'badPure') -and ($r8.Stdout -match 'hint:')
    $hasHoverJsExt = $r8.Stdout -match '\*\*Boundary:\*\* `\[<JsExtern>\]`'
    $hasHoverGrade0 = $r8.Stdout -match '\*\*Boundary:\*\* `gradeZero`'
    Assert-Check "DIAG_08 clef-lsp unified CCS8090 + Boundary hover" ($hasLsp8090 -and $hasHoverJsExt -and $hasHoverGrade0) "has8090=$hasLsp8090 jsExt=$hasHoverJsExt g0=$hasHoverGrade0`n$($r8.Stdout)"

    # -----------------------------------------------------------------
    # DIAG_09: Token-quoted message + "Did you mean?" typo suggestion (CLI + JSON)
    # -----------------------------------------------------------------
    $fTypo = Join-Path $tmp "bad_typo.clef"
    Set-Content -Path $fTypo -NoNewline -Value @"
module BadTypo

type MyRecord = { value: int }
let computeTotal (x: int) : int = x + 1

[<EntryPoint>]
let main (_: string array) : int = computeTotl 41
"@
    $r9a = Run-Proc $ClefExe @("compile", $fTypo, "--check-only")
    $ok9a = ($r9a.ExitCode -ne 0) -and ($r9a.Stderr -match "Undefined function or constructor \('computeTotl'\)") -and ($r9a.Stderr -match "  = hint: Did you mean 'computeTotal'\?")
    Assert-Check "DIAG_09a CLI token-quoted message + Did you mean?" $ok9a "rc=$($r9a.ExitCode)`n$($r9a.Stderr)"

    $r9b = Run-Proc $ClefExe @("compile", $fTypo, "--check-only", "--diag-format", "json")
    $j9 = $null
    try { $j9 = $r9b.Stdout | ConvertFrom-Json } catch {}
    $ok9b = ($r9b.ExitCode -ne 0) -and ($null -ne $j9) -and ($j9.diagnostics.Count -ge 1) -and ($j9.diagnostics[0].message -match "computeTotl") -and ($j9.diagnostics[0].hint -eq "Did you mean 'computeTotal'?")
    Assert-Check "DIAG_09b JSON token-quoted message + Did you mean?" $ok9b "rc=$($r9b.ExitCode) stdout=$($r9b.Stdout)"

    # -----------------------------------------------------------------
    # DIAG_10: Previously orphaned TypeChecker spans (CCS8485 erased at runtime + CCS8350 negative array)
    # -----------------------------------------------------------------
    $fErased = Join-Path $tmp "bad_erased.clef"
    Set-Content -Path $fErased -NoNewline -Value @"
module BadErased

prove lemmaPos (x: int) =
    require (x > 0)
    ensure (x >= 1)

[<EntryPoint>]
let main (_: string array) : int =
    lemmaPos 5
    0
"@
    $r10a = Run-Proc $ClefExe @("compile", $fErased, "--check-only", "--diag-format", "json")
    $j10a = $null
    try { $j10a = $r10a.Stdout | ConvertFrom-Json } catch {}
    $ok10a = ($r10a.ExitCode -ne 0) -and ($null -ne $j10a) -and ($j10a.diagnostics.Count -ge 1) -and ($j10a.diagnostics[0].code -eq "CCS8485") -and ($j10a.diagnostics[0].line -eq 9)
    Assert-Check "DIAG_10a Erased contract at runtime span (CCS8485)" $ok10a "rc=$($r10a.ExitCode) stdout=$($r10a.Stdout)"

    $fNegArr = Join-Path $tmp "bad_neg_arr.clef"
    Set-Content -Path $fNegArr -NoNewline -Value @"
module BadNegArr

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate (-5)
    a.Length
"@
    $r10b = Run-Proc $ClefExe @("compile", $fNegArr, "--check-only", "--diag-format", "json")
    $j10b = $null
    try { $j10b = $r10b.Stdout | ConvertFrom-Json } catch {}
    $ok10b = ($r10b.ExitCode -ne 0) -and ($null -ne $j10b) -and ($j10b.diagnostics.Count -ge 1) -and ($j10b.diagnostics[0].code -eq "CCS8350") -and ($j10b.diagnostics[0].line -eq 5)
    Assert-Check "DIAG_10b Negative Array.zeroCreate span (CCS8350)" $ok10b "rc=$($r10b.ExitCode) stdout=$($r10b.Stdout)"

    # -----------------------------------------------------------------
    # DIAG_11: --color always vs --color never (and default piped)
    # -----------------------------------------------------------------
    $escChar = [char]27
    $r11a = Run-Proc $ClefExe @("compile", $fTypo, "--check-only", "--color", "always")
    $r11b = Run-Proc $ClefExe @("compile", $fTypo, "--check-only", "--color", "never")
    $ok11 = ($r11a.Stderr.Contains("$escChar[1;31m")) -and ($r11a.Stderr.Contains("$escChar[32m")) -and (-not $r11b.Stderr.Contains($escChar)) -and (-not $r9a.Stderr.Contains($escChar))
    Assert-Check "DIAG_11 --color always/never & clean piped default" $ok11 "alwaysHasEsc=$($r11a.Stderr.Contains($escChar)) neverHasEsc=$($r11b.Stderr.Contains($escChar))"

    # -----------------------------------------------------------------
    # DIAG_12: T2/T3/T4 proof breakdown in JSON & --analysis + IO-error JSON fallback
    # -----------------------------------------------------------------
    $ok12a = ($null -ne $j6) -and (($j6.summary.contracts.t2Proved + $j6.summary.contracts.t3Kernel + $j6.summary.contracts.t4Product) -eq $j6.summary.contracts.proved) -and ($r6b.Stdout -match "\(\d+ T2, \d+ T3, \d+ T4\)")
    Assert-Check "DIAG_12a T2/T3/T4 proof breakdown in JSON & --analysis" $ok12a "json=$($r6a.Stdout) text=$($r6b.Stdout)"

    $r12b = Run-Proc $ClefExe @("compile", (Join-Path $tmp "does_not_exist.fidproj"), "--check-only", "--diag-format", "json")
    $j12b = $null
    try { $j12b = $r12b.Stdout | ConvertFrom-Json } catch {}
    $ok12b = ($r12b.ExitCode -ne 0) -and ($null -ne $j12b) -and ($j12b.schemaVersion -eq 1) -and ($j12b.ok -eq $false) -and ($j12b.diagnostics.Count -eq 1) -and ($j12b.diagnostics[0].category -eq "IoError")
    Assert-Check "DIAG_12b Missing-file IO error emits valid JSON" $ok12b "rc=$($r12b.ExitCode) stdout=$($r12b.Stdout)"

    # -----------------------------------------------------------------
    # DIAG_13: Expected-token syntax error (CCS0010) + preceding line context
    # -----------------------------------------------------------------
    $fSyn = Join-Path $tmp "bad_syntax.clef"
    Set-Content -Path $fSyn -NoNewline -Value @"
module BadSyntax

let f (x: int) : int =
    if x > 0
        1
    else 2
"@
    $r13 = Run-Proc $ClefExe @("compile", $fSyn, "--check-only")
    $ok13 = ($r13.ExitCode -ne 0) -and ($r13.Stderr -match "error\[CCS0010\] \[SyntaxError\]: Syntax error: expected 'then', found '1'") -and ($r13.Stderr -match "4 \|     if x > 0") -and ($r13.Stderr -match "5 \|         1")
    Assert-Check "DIAG_13 Expected-token syntax error + preceding line context" $ok13 "rc=$($r13.ExitCode)`n$($r13.Stderr)"

    # -----------------------------------------------------------------
    # DIAG_14: ContractChecker CCS8486 LemmaNotTotal exact span + JSON
    # -----------------------------------------------------------------
    $fTot = Join-Path $tmp "bad_lemma_total.clef"
    Set-Content -Path $fTot -NoNewline -Value @"
module BadLemmaTotal

prove rec noDec (n: int) =
    require (n >= 0)
    ensure (n >= 0)

[<EntryPoint>]
let main (_: string array) : int = 0
"@
    $r14 = Run-Proc $ClefExe @("compile", $fTot, "--check-only", "--diag-format", "json")
    $j14 = $null
    try { $j14 = $r14.Stdout | ConvertFrom-Json } catch {}
    $ok14 = ($r14.ExitCode -ne 0) -and ($null -ne $j14) -and ($j14.diagnostics.Count -ge 1) -and ($j14.diagnostics[0].code -eq "CCS8486") -and ($j14.diagnostics[0].category -eq "LemmaNotTotal") -and ($j14.diagnostics[0].line -eq 3) -and ($j14.diagnostics[0].hint -match "decreases")
    Assert-Check "DIAG_14 ContractChecker CCS8486 LemmaNotTotal exact span" $ok14 "rc=$($r14.ExitCode) stdout=$($r14.Stdout)"

    # -----------------------------------------------------------------
    # DIAG_15: Record field typo suggestion ("Did you mean '.value'?")
    # -----------------------------------------------------------------
    $fFld = Join-Path $tmp "bad_field_typo.clef"
    Set-Content -Path $fFld -NoNewline -Value @"
module BadFieldTypo

type Box = { value: int }
let read (b: Box) : int = b.valeu

[<EntryPoint>]
let main (_: string array) : int = 0
"@
    $r15 = Run-Proc $ClefExe @("compile", $fFld, "--check-only")
    $ok15 = ($r15.ExitCode -ne 0) -and ($r15.Stderr -match "Record type does not define this field \('valeu'\)") -and ($r15.Stderr -match "  = hint: Did you mean '\.value'\?")
    Assert-Check "DIAG_15 Record field typo suggestion" $ok15 "rc=$($r15.ExitCode)`n$($r15.Stderr)"

    # -----------------------------------------------------------------
    # DIAG_16: clef-lsp One-Click Quick Fixes (typo + Pure-NTU width type)
    # -----------------------------------------------------------------
    $qfFile = Join-Path $tmp "lsp_quickfix.clef"
    $qfText = "module LspQuickFix`n`nlet computeTotal (x: int) : int = x + 1`nlet badWidth (y: int32) : int = y`nlet callTypo () : int = computeTotl 41`n"
    Set-Content -Path $qfFile -NoNewline -Value $qfText
    $qfUri = "file:///" + ($qfFile -replace '\\', '/')
    $escQf = ($qfText -replace '\\', '\\' -replace '"', '\"' -replace "`n", '\n')
    $qfPayload = ""
    $qfPayload += Make-LspMsg '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"rootUri":null,"capabilities":{}}}'
    $qfPayload += Make-LspMsg '{"jsonrpc":"2.0","method":"initialized","params":{}}'
    $qfPayload += Make-LspMsg "{`"jsonrpc`":`"2.0`",`"method`":`"textDocument/didOpen`",`"params`":{`"textDocument`":{`"uri`":`"$qfUri`",`"languageId`":`"clef`",`"version`":1,`"text`":`"$escQf`"}}}"
    $qfPayload += Make-LspMsg "{`"jsonrpc`":`"2.0`",`"id`":2,`"method`":`"textDocument/codeAction`",`"params`":{`"textDocument`":{`"uri`":`"$qfUri`"},`"range`":{`"start`":{`"line`":3,`"character`":17},`"end`":{`"line`":3,`"character`":22}},`"context`":{`"diagnostics`":[]}}}"
    $qfPayload += Make-LspMsg "{`"jsonrpc`":`"2.0`",`"id`":3,`"method`":`"textDocument/codeAction`",`"params`":{`"textDocument`":{`"uri`":`"$qfUri`"},`"range`":{`"start`":{`"line`":4,`"character`":24},`"end`":{`"line`":4,`"character`":35}},`"context`":{`"diagnostics`":[]}}}"
    $qfPayload += Make-LspMsg '{"jsonrpc":"2.0","id":4,"method":"shutdown","params":null}'
    $qfPayload += Make-LspMsg '{"jsonrpc":"2.0","method":"exit","params":null}'

    $r16 = Run-Proc $ClefLspExe @() $qfPayload
    $hasQfWidth = ($r16.Stdout -match "Replace with Pure-NTU 'int'") -and ($r16.Stdout -match '"newText":"int"')
    $hasQfTypo = ($r16.Stdout -match "Replace with 'computeTotal'") -and ($r16.Stdout -match '"newText":"computeTotal"')
    Assert-Check "DIAG_16 clef-lsp Quick Fixes (typo + Pure-NTU width)" ($hasQfWidth -and $hasQfTypo) "width=$hasQfWidth typo=$hasQfTypo`n$($r16.Stdout)"
}
finally {
    Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "Diagnostics E2E Summary: $passed passed, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
