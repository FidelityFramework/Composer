# Wave 2B Locked Red-to-Green Acceptance Battery
# Covers:
#   2B.1 — #if / #else / #endif conditional compilation + built-ins (FIDELITY, COMPILED) + CLEF2001/2010/2011 (Sets 0021, 0221)
#   2B.2 — #line directive + __LINE__ / __SOURCE_FILE__ / __SOURCE_DIRECTORY__ literals (Sets 0021, 0236)
#   2B.3 — #nowarn (4 spellings, warnings-only, CLEF2012 on error/unknown/retired) (Set 0236)
#   2B.4 — CLI --warnaserror, --define, --override & .fidproj [compilation] settings/disagreement (Sets 0006, 0221)

param([string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe")
$ErrorActionPreference = 'Continue'
$tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ("clef-wave2b-r2g-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

$passed = 0
$failed = 0

function Run-Check([string]$Name, [string]$Source, [bool]$ExpectOk, [string]$ExpectCode = "", [string[]]$ExtraArgs = @()) {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    [IO.File]::WriteAllText($file, $Source, [Text.UTF8Encoding]::new($false))
    $argsList = @("compile", $file, "--check-only", "--analysis", "--no-cache") + $ExtraArgs
    $out = & $ClefExe @argsList 2>&1 | Out-String
    $rc = $LASTEXITCODE
    if ($ExpectOk) {
        if ($rc -eq 0) {
            Write-Host "[PASS] $Name (accepted)"
            $script:passed++
        } else {
            Write-Host "[FAIL] $Name (expected OK, got exit=$rc):`n$out"
            $script:failed++
        }
    } else {
        if ($rc -ne 0 -and ($ExpectCode -eq "" -or $out.Contains($ExpectCode))) {
            Write-Host "[PASS] $Name (rejected with $ExpectCode)"
            $script:passed++
        } else {
            Write-Host "[FAIL] $Name (expected exit!=0 & '$ExpectCode', got exit=$rc):`n$out"
            $script:failed++
        }
    }
}

function Run-Native([string]$Name, [string]$Source, [string[]]$ExtraArgs = @()) {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    $exe  = Join-Path $tmpRoot ($Name + ".exe")
    [IO.File]::WriteAllText($file, $Source, [Text.UTF8Encoding]::new($false))
    $argsList = @("compile", $file, "--no-cache", "-o", $exe) + $ExtraArgs
    $buildOut = & $ClefExe @argsList 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Name (native compile failed, exit=$LASTEXITCODE):`n$buildOut"
        $script:failed++
        return
    }
    $runOut = & $exe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[PASS] $Name (native compile & run OK)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $Name (native runtime exit=$LASTEXITCODE):`n$runOut"
        $script:failed++
    }
}

try {
    # --- 2B.1: Conditional compilation (#if / #else / #endif) + built-ins (Sets 0021, 0221) ---
    Run-Native "T1a_E2E_ConditionalIfElseNative" @"
module T1a
[<EntryPoint>]
let main () : int =
#if FIDELITY && COMPILED // native compiled branch
    let x = 42
#else
    let x = "unterminated string or invalid syntax in discarded branch
    (* unclosed comment in discarded branch
#endif
    if x = 42 then 0 else 1
"@

    # T1b: JSIR target has FIDELITY = false, COMPILED = true
    $t1bFile = Join-Path $tmpRoot "T1b_Jsir.clef"
    $t1bMjs  = Join-Path $tmpRoot "T1b_Jsir.mjs"
    [IO.File]::WriteAllText($t1bFile, @"
module T1b
[<EntryPoint>]
let main () : int =
#if !FIDELITY && COMPILED
    Console.writeln "JSIR_OK"
#else
    Console.writeln "WRONG_BRANCH"
#endif
    0
"@, [Text.UTF8Encoding]::new($false))
    $t1bBuild = & $ClefExe compile $t1bFile --target jsir --no-cache -o $t1bMjs 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] T1b_E2E_ConditionalIfJsir (jsir compile failed):`n$t1bBuild"
        $script:failed++
    } else {
        $t1bOut = ((node $t1bMjs 2>&1) -join "`n").Trim()
        if ($LASTEXITCODE -eq 0 -and $t1bOut -eq "JSIR_OK") {
            Write-Host "[PASS] T1b_E2E_ConditionalIfJsir (Node.js: $t1bOut)"
            $script:passed++
        } else {
            Write-Host "[FAIL] T1b_E2E_ConditionalIfJsir (rc=$LASTEXITCODE out='$t1bOut')"
            $script:failed++
        }
    }

    # T1c: .fidproj defines + known_defines + boolean operator precedence + nested #if
    $t1cDir = Join-Path $tmpRoot "t1c_proj"
    New-Item -ItemType Directory -Path $t1cDir -Force | Out-Null
    $t1cProj = Join-Path $t1cDir "T1c.fidproj"
    $t1cSrc  = Join-Path $t1cDir "Program.clef"
    $t1cExe  = Join-Path $t1cDir "T1c.exe"
    [IO.File]::WriteAllText($t1cProj, @"
[package]
name = "T1c"
version = "0.1.0"

[compilation]
target = "cpu"
defines = [ "DEBUG" ]
known_defines = [ "DEBUG", "TRACE" ]

[build]
output_kind = "executable"
sources = [ "Program.clef" ]
"@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText($t1cSrc, @"
module T1c
[<EntryPoint>]
let main () : int =
    let a =
#if FIDELITY && DEBUG
        10
#else
        99
#endif
    let b =
#if !DEBUG || TRACE
        99
#else
        20
#endif
    let c =
#if ( DEBUG || TRACE ) && ! TRACE
        30
#else
    #if DEBUG
        99
    #endif
        88
#endif
    if a = 10 && b = 20 && c = 30 then 0 else 1
"@, [Text.UTF8Encoding]::new($false))
    $t1cBuild = & $ClefExe compile $t1cProj --no-cache -o $t1cExe 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] T1c_E2E_FidprojDefinesAndBoolPrec (compile failed):`n$t1cBuild"
        $script:failed++
    } else {
        $null = & $t1cExe 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[PASS] T1c_E2E_FidprojDefinesAndBoolPrec (native compile & run OK)"
            $script:passed++
        } else {
            Write-Host "[FAIL] T1c_E2E_FidprojDefinesAndBoolPrec (runtime exit=$LASTEXITCODE)"
            $script:failed++
        }
    }

    # T1d: CLI --define fills in
    Run-Native "T1d_E2E_CliDefineFillsIn" @"
module T1d
[<EntryPoint>]
let main () : int =
#if FEATURE_X
    0
#else
    1
#endif
"@ @("--define", "FEATURE_X")

    # T1e-T1j: Negative directive diagnostics (CLEF2010, CLEF2011, CLEF2001)
    Run-Check "T1e_Neg_UndeclaredSymbol" @"
module T1e
#if DEUBG
let x = 1
#endif
let y = 2
"@ $false "CLEF2010"

    Run-Check "T1f_Neg_UnclosedIf" @"
module T1f
#if FIDELITY
let x = 1
"@ $false "CLEF2011"

    Run-Check "T1g_Neg_StrayElse" @"
module T1g
#else
let x = 1
"@ $false "CLEF2011"

    Run-Check "T1h_Neg_DuplicateElse" @"
module T1h
#if FIDELITY
let x = 1
#else
let x = 2
#else
let x = 3
#endif
"@ $false "CLEF2011"

    Run-Check "T1i_Neg_StrayEndif" @"
module T1i
let x = 1
#endif
"@ $false "CLEF2011"

    Run-Check "T1j_Neg_DirectiveSharesLine" @"
module T1j
#if FIDELITY
let x = 1
#else let y = 2
#endif
"@ $false "CLEF2001"

    # --- 2B.2: __LINE__, __SOURCE_FILE__, __SOURCE_DIRECTORY__ & #line (Sets 0021, 0236) ---
    Run-Native "T2a_E2E_SourceLocationLiterals" @"
module T2a
prove line_is_positive =
    ensure (__LINE__ = 3)

[<EntryPoint>]
let main () : int =
    let ln : int = __LINE__
    let fn : string = __SOURCE_FILE__
    let dir : string = __SOURCE_DIRECTORY__
    let loc = `$"{fn}:{ln}"
    if ln = 7 && String.length fn > 0 && String.length dir > 0 && String.length loc > String.length fn then 0 else 1
"@

    Run-Native "T2b_E2E_LineDirectiveAdjustsMacros" @"
module T2b
[<EntryPoint>]
let main () : int =
#line 100 "virtual.clef"
    let ln1 : int = __LINE__
    let ln2 : int = __LINE__
    let fn : string = __SOURCE_FILE__
    if ln1 = 100 && ln2 = 101 && fn = "virtual.clef" then 0 else 1
"@

    # T2c: #line adjusts diagnostic file and line reporting
    $t2cFile = Join-Path $tmpRoot "T2c_LineDiag.clef"
    [IO.File]::WriteAllText($t2cFile, @"
module T2c
#line 250 "mapped_src.clef"
let bad () : int = "not_an_int"
"@, [Text.UTF8Encoding]::new($false))
    $t2cOut = & $ClefExe compile $t2cFile --check-only --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $t2cOut.Contains("mapped_src.clef:250")) {
        Write-Host "[PASS] T2c_Neg_LineDirectiveAdjustsDiag (reported mapped_src.clef:250)"
        $script:passed++
    } else {
        Write-Host "[FAIL] T2c_Neg_LineDirectiveAdjustsDiag (expected mapped_src.clef:250, exit=$LASTEXITCODE):`n$t2cOut"
        $script:failed++
    }

    # --- 2B.3: #nowarn 4 spellings + warnings-only CLEF2012 (Set 0236) ---
    Run-Check "T3a_Pos_NoWarnAllFourSpellings" @"
module T3a
/// @deprecated: use newFn1
let old1 () : int = 1
/// @experimental: preview api
let exp1 () : int = 2
[<MustUse>]
let must1 () : int = 3

#nowarn "CLEF2003"
#nowarn CLEF2002
#nowarn "6004"
let ok () : int =
    must1 ()
    old1 () + exp1 ()
"@ $true "" @("--warnaserror")

    Run-Check "T3a2_Pos_NoWarnBareNumber" @"
module T3a2
/// @deprecated: use newFn
let oldFn () : int = 1
#nowarn 2003
let ok () : int = oldFn ()
"@ $true "" @("--warnaserror")

    Run-Check "T3b_Neg_NoWarnErrorCodeRefused" @"
module T3b
#nowarn "CLEF3049"
let x = 1
"@ $false "CLEF2012"

    Run-Check "T3b2_Neg_NoWarnBareErrorNumRefused" @"
module T3b2
#nowarn 3049
let x = 1
"@ $false "CLEF2012"

    Run-Check "T3c_Neg_NoWarnUnknownOrRetiredRefused" @"
module T3c
#nowarn "CCS9999"
let x = 1
"@ $false "CLEF2012"

    # @spec-test: rule.entry-point.placement-and-type@0206
    Run-Check EntryValid "module App`n[<EntryPoint>]`nlet start (_: string array) : int = 0" $true
    Run-Check EntryWildcard "module App`n[<EntryPoint>]`nlet main _ = 0" $true
    Run-Check EntryContext "module App`n[<EntryPoint>]`nlet main args = args.Length" $true
    Run-Check EntryTwice "module App`n[<EntryPoint>]`nlet first (_: string array) : int = 0`n[<EntryPoint>]`nlet second (_: string array) : int = 1" $false "CLEF6010"
    Run-Check EntryArgument "module App`n[<EntryPoint>]`nlet start (x: int) : int = x" $false "CLEF6010"
    Run-Check EntryResult "module App`n[<EntryPoint>]`nlet start (_: string array) : string = `"bad`"" $false "CLEF6010"
    Run-Check EntryInferred "module App`n[<EntryPoint>]`nlet start (_: string array) = false" $false "CLEF6010"
    Run-Check EntryExtra "module App`n[<EntryPoint>]`nlet start (_: string array) (x: int) : int = x" $false "CLEF6010"
    Run-Check EntryDo "module App`n[<EntryPoint>]`ndo Console.writeln `"bad`"" $false "CLEF6010"

    # --- 2B.4: --warnaserror, .fidproj disagreement & --override (Set 0006) ---
    $t4aFile = Join-Path $tmpRoot "T4a_WarnAsError.clef"
    $t4aExe  = Join-Path $tmpRoot "T4a_WarnAsError.exe"
    [IO.File]::WriteAllText($t4aFile, @"
module T4a
/// @deprecated: old helper
let oldFn () : int = 7
[<EntryPoint>]
let main () : int = oldFn ()
"@, [Text.UTF8Encoding]::new($false))
    # @spec-test: rule.setting.command-line.only-where-permitted@0006
    foreach ($bad in '--chek-only', '--no-such-flag', '--warnaserror=maybe', '-Z') {
        foreach ($before in $true, $false) {
            $ir = Join-Path $tmpRoot "wrong$bad$before.mlir"
            $inputs = if ($before) { @($bad, $t4aFile) } else { @($t4aFile, $bad) }
            $err = & $ClefExe compile @inputs --emit-ir --no-cache -o $ir 2>&1 | Out-String
            if ($LASTEXITCODE -eq 2 -and $err.Contains($bad) -and !(Test-Path $ir)) {
                $passed++
                Write-Host "[PASS] unknown option $bad before=$before"
            } else {
                $failed++
                Write-Host "[FAIL] unknown option $bad before=$before $err"
            }
        }
    }
    $t4aOut = & $ClefExe compile $t4aFile --warnaserror --no-cache -o $t4aExe 2>&1 | Out-String
    $t4aRc = $LASTEXITCODE
    $t4aNoArt = -not (Test-Path $t4aExe)
    if ($t4aRc -ne 0 -and $t4aOut.Contains("warning[") -and $t4aNoArt) {
        Write-Host "[PASS] T4a_Neg_WarnAsErrorStopsArtifact (warning stayed warning, exit=$t4aRc, no artifact)"
        $script:passed++
    } else {
        Write-Host "[FAIL] T4a_Neg_WarnAsErrorStopsArtifact (rc=$t4aRc noArt=$t4aNoArt):`n$t4aOut"
        $script:failed++
    }

    # T4b: .fidproj target="cpu" vs CLI --target jsir without --override -> error
    $t4bOut = & $ClefExe compile $t1cProj --target jsir --check-only --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $t4bOut.Contains("target")) {
        Write-Host "[PASS] T4b_Neg_CliFidprojDisagreementRefused (rejected target disagreement)"
        $script:passed++
    } else {
        Write-Host "[FAIL] T4b_Neg_CliFidprojDisagreementRefused (expected exit!=0 mentioning target, got exit=$LASTEXITCODE):`n$t4bOut"
        $script:failed++
    }

    # T4c: .fidproj target="cpu" vs CLI --target jsir --override -> succeeds & reports override
    $t4cMjs = Join-Path $tmpRoot "t4c.mjs"
    $t4cOut = & $ClefExe compile $t1cProj --target jsir --override --no-cache -o $t4cMjs 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and $t4cOut.Contains("target") -and $t4cOut.Contains("cpu") -and $t4cOut.Contains("jsir")) {
        Write-Host "[PASS] T4c_Pos_CliOverrideUsesOptionAndReports (override reported & succeeded)"
        $script:passed++
    } else {
        Write-Host "[FAIL] T4c_Pos_CliOverrideUsesOptionAndReports (exit=$LASTEXITCODE):`n$t4cOut"
        $script:failed++
    }

    # --- Red-Team Adversarial Battery (16 cases) ---

    # RT1: Short-circuit `||` MUST still validate undeclared RHS symbol (`CLEF2010`)
    Run-Check "RT1_Neg_ShortCircuitOrUndeclared" @"
module RT1
#if FIDELITY || DEUBG
let x = 1
#endif
[<EntryPoint>]
let main () : int = 0
"@ $false "CLEF2010"

    # RT2: Short-circuit `&&` MUST still validate undeclared RHS symbol (`CLEF2010`)
    Run-Check "RT2_Neg_ShortCircuitAndUndeclared" @"
module RT2
#if !FIDELITY && DEUBG
let x = 1
#endif
[<EntryPoint>]
let main () : int = 0
"@ $false "CLEF2010"

    # RT3: Nested negation + parens + horizontal whitespace `#if ! ( ! FIDELITY )`
    Run-Native "RT3_E2E_NestedNegParensSpaces" @"
module RT3
#if ! ( ! FIDELITY )
let v = 42
#else
let v = 0
#endif
[<EntryPoint>]
let main () : int = if v = 42 then 0 else 1
"@

    # RT4: Mid-line `#endif` on active line -> `CLEF2001`
    Run-Check "RT4_Neg_MidLineEndif" @"
module RT4
#if FIDELITY
let x = 1 #endif
[<EntryPoint>]
let main () : int = x
"@ $false "CLEF2001"

    # RT5: `#if` / `#else` / `#endif` inside strings and `//` / `//{ ... }//` comments MUST NOT trigger `CLEF2001`
    Run-Native "RT5_E2E_HashIfInStringsAndCommentsAllowed" @"
module RT5
let s = "#if #else #endif"
let x = 10 // #if #else #endif
[<EntryPoint>]
let main () : int = if s.Length = 16 && x = 10 then 0 else 1
"@

    # RT6: Unclosed nested `#if` inside discarded `#else` branch -> `CLEF2011` (discarded branch still balances `#if`/`#endif`)
    Run-Check "RT6_Neg_UnclosedNestedIfInDiscardedBranch" @"
module RT6
#if FIDELITY
let ok = 1
#else
#if FIDELITY
let dead = "unclosed"
#endif
[<EntryPoint>]
let main () : int = ok
"@ $false "CLEF2011"

    # RT7: `#nowarn` applies ONLY to remainder of file — warning BEFORE `#nowarn 2003` MUST still fire under `--warnaserror` (1 warning, not 2!)
    Run-Check "RT7_Neg_WarningBeforeNoWarnNotSuppressed" @"
module RT7
/// @deprecated: old fn
let oldFn () : int = 1
let before = oldFn ()
#nowarn 2003
let after = oldFn ()
[<EntryPoint>]
let main () : int = before + after
"@ $false "1 warning(s)" @("--warnaserror")

    # RT8: Multi-code `#nowarn 2002 2003 // trailing comment` suppresses both warnings under `--warnaserror`
    Run-Check "RT8_Pos_MultiCodeNoWarnWithComment" @"
module RT8
#nowarn 2002 2003 // suppress experimental + deprecated
/// @experimental: preview fn
let expFn () : int = 1
/// @deprecated: old fn
let oldFn () : int = 2
[<EntryPoint>]
let main () : int = expFn () + oldFn ()
"@ $true "" @("--warnaserror")

    # RT9: Empty `#nowarn` with no arguments -> `CLEF2012`
    Run-Check "RT9_Neg_EmptyNoWarnRefused" @"
module RT9
#nowarn
[<EntryPoint>]
let main () : int = 0
"@ $false "CLEF2012"

    # RT10: Retired legacy warning code `#nowarn "CCS8902"` -> `CLEF2012`
    Run-Check "RT10_Neg_RetiredLegacyCodeRefused" @"
module RT10
#nowarn "CCS8902"
[<EntryPoint>]
let main () : int = 0
"@ $false "CLEF2012"

    # RT11: Line-only `#line 50` updates `__LINE__` while preserving physical `__SOURCE_FILE__`, and short `# 75 "hash_line.clef"` updates both
    Run-Native "RT11_E2E_LineOnlyAndHashShortForm" @"
module RT11
#line 50
let l1 = __LINE__
let f1 = __SOURCE_FILE__
# 75 "hash_line.clef"
let l2 = __LINE__
let f2 = __SOURCE_FILE__
[<EntryPoint>]
let main () : int =
    if l1 = 50 && f1 = "RT11_E2E_LineOnlyAndHashShortForm.clef" && l2 = 75 && f2 = "hash_line.clef" then 0 else 1
"@

    # RT12: `.fidproj` `warnings_as_errors = true` + CLI `--warnaserror=off` without/with `--override`
    $rt12Dir = Join-Path $tmpRoot "rt12_proj"
    New-Item -ItemType Directory -Path $rt12Dir -Force | Out-Null
    $rt12Proj = Join-Path $rt12Dir "Rt12.fidproj"
    $rt12Src  = Join-Path $rt12Dir "Main.clef"
    [IO.File]::WriteAllText($rt12Proj, @"
[package]
name = "Rt12"
version = "0.1.0"

[compilation]
target = "cpu"
warnings_as_errors = true
defines = [ "ALPHA" ]

[build]
sources = [ "Main.clef" ]
"@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText($rt12Src, @"
module Rt12
/// @deprecated: old
let oldFn () : int = 5
#if ALPHA
let v = oldFn ()
#else
let v = 0
#endif
[<EntryPoint>]
let main () : int = if v = 5 then 0 else 1
"@, [Text.UTF8Encoding]::new($false))
    $rt12Dis = & $ClefExe compile $rt12Proj --warnaserror=off --check-only --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $rt12Dis.Contains("warnings_as_errors")) {
        Write-Host "[PASS] RT12a_Neg_WarnAsErrorDisagreementRefused (refused without --override)"
        $script:passed++
    } else {
        Write-Host "[FAIL] RT12a_Neg_WarnAsErrorDisagreementRefused (rc=$LASTEXITCODE):`n$rt12Dis"
        $script:failed++
    }
    $rt12Ovr = & $ClefExe compile $rt12Proj --warnaserror=off --override --check-only --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and $rt12Ovr.Contains("warnings_as_errors") -and $rt12Ovr.Contains("on") -and $rt12Ovr.Contains("off")) {
        Write-Host "[PASS] RT12b_Pos_WarnAsErrorOverrideReported (override succeeded & reported)"
        $script:passed++
    } else {
        Write-Host "[FAIL] RT12b_Pos_WarnAsErrorOverrideReported (rc=$LASTEXITCODE):`n$rt12Ovr"
        $script:failed++
    }

    # RT13: `.fidproj` `defines = [ "ALPHA" ]` vs CLI `--define BETA` without/with `--override` (and ALPHA remains declared!)
    $rt13Dis = & $ClefExe compile $rt12Proj --define BETA --check-only --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $rt13Dis.Contains("defines")) {
        Write-Host "[PASS] RT13a_Neg_DefinesDisagreementRefused (refused without --override)"
        $script:passed++
    } else {
        Write-Host "[FAIL] RT13a_Neg_DefinesDisagreementRefused (rc=$LASTEXITCODE):`n$rt13Dis"
        $script:failed++
    }
    $rt13Ovr = & $ClefExe compile $rt12Proj --define BETA --override --check-only --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and $rt13Ovr.Contains("ALPHA") -and $rt13Ovr.Contains("BETA")) {
        Write-Host "[PASS] RT13b_Pos_DefinesOverrideKeepsProjSymbolDeclared (override reported & ALPHA=false cleanly)"
        $script:passed++
    } else {
        Write-Host "[FAIL] RT13b_Pos_DefinesOverrideKeepsProjSymbolDeclared (rc=$LASTEXITCODE):`n$rt13Ovr"
        $script:failed++
    }

    # RT14: `--diag-format json` under `--warnaserror` -> `"ok":false` AND `"severity":"warning"` (warning stays warning!)
    $rt14Out = & $ClefExe compile $t4aFile --check-only --warnaserror --diag-format json --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $rt14Out.Contains('"ok":false') -and $rt14Out.Contains('"severity":"warning"') -and $rt14Out.Contains('ObsoleteApiUsed')) {
        Write-Host "[PASS] RT14_Neg_JsonDiagWarnAsErrorKeepsWarningSeverity (ok=false, severity=warning)"
        $script:passed++
    } else {
        Write-Host "[FAIL] RT14_Neg_JsonDiagWarnAsErrorKeepsWarningSeverity (rc=$LASTEXITCODE):`n$rt14Out"
        $script:failed++
    }

    # RT15: JSIR execution of `__LINE__`, `__SOURCE_FILE__`, `__SOURCE_DIRECTORY__`, `#line` in Node.js
    $rt15File = Join-Path $tmpRoot "RT15_JsirMacros.clef"
    $rt15Mjs  = Join-Path $tmpRoot "RT15_JsirMacros.mjs"
    [IO.File]::WriteAllText($rt15File, @"
module RT15
#line 300 "js_virtual.clef"
let ln = __LINE__
let sf = __SOURCE_FILE__
let sd = __SOURCE_DIRECTORY__
[<EntryPoint>]
let main () : int =
    if ln = 300 && sf = "js_virtual.clef" && sd.Length > 0 then
        Console.writeln $"{sf}:{ln}"
        0
    else
        Console.writeln "BAD"
        1
"@, [Text.UTF8Encoding]::new($false))
    $rt15Comp = & $ClefExe compile $rt15File --target jsir -o $rt15Mjs --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] RT15_E2E_JsirSourceLocationMacros (compile failed):`n$rt15Comp"
        $script:failed++
    } else {
        $rt15Node = (& node $rt15Mjs 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0 -and $rt15Node.Contains("js_virtual.clef:300")) {
            Write-Host "[PASS] RT15_E2E_JsirSourceLocationMacros (Node.js: $rt15Node)"
            $script:passed++
        } else {
            Write-Host "[FAIL] RT15_E2E_JsirSourceLocationMacros (node rc=$LASTEXITCODE out='$rt15Node')"
            $script:failed++
        }
    }

    # RT16: `.clefx` script via `clefx`: `COMPILED` is `false` (declared, NOT `CLEF2010`) and `FIDELITY` is `true`
    $ClefxExe = Join-Path (Split-Path $ClefExe -Parent) "clefx.exe"
    $rt16File = Join-Path $tmpRoot "RT16_ScriptBuiltins.clefx"
    [IO.File]::WriteAllText($rt16File, @"
#if COMPILED
let bad = 1 + "nope"
#else
#if FIDELITY
let ok = 123
#else
let ok = 0
#endif
#endif
[<EntryPoint>]
let main () : int =
    Console.writeln (Format.int ok)
    0
"@, [Text.UTF8Encoding]::new($false))
    $rt16Out = (& $ClefxExe $rt16File 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -and $rt16Out.Contains("123")) {
        Write-Host "[PASS] RT16_E2E_ClefxScriptCompiledFalseFidelityTrue (clefx output: $rt16Out)"
        $script:passed++
    } else {
        Write-Host "[FAIL] RT16_E2E_ClefxScriptCompiledFalseFidelityTrue (rc=$LASTEXITCODE out='$rt16Out')"
        $script:failed++
    }

    # --- Red-Team Round 2 (Multi-file isolation, Erased contracts, Tier-1 cache soundness, Negated parens) ---

    # RT17: Multi-file `#nowarn` isolation — `#nowarn 2003` in FileA MUST NOT suppress deprecation warning in FileB!
    $rt17Dir = Join-Path $tmpRoot "rt17_multifile"
    New-Item -ItemType Directory -Path $rt17Dir -Force | Out-Null
    $rt17Proj = Join-Path $rt17Dir "Rt17.fidproj"
    [IO.File]::WriteAllText($rt17Proj, @"
[package]
name = "Rt17"
version = "0.1.0"

[build]
sources = [ "FileA.clef", "FileB.clef" ]
"@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText((Join-Path $rt17Dir "FileA.clef"), @"
module FileA
#nowarn 2003
#line 500 "fake_a.clef"
/// @deprecated: old helper
let oldFn () : int = 7
let suppressedInA = oldFn ()
"@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText((Join-Path $rt17Dir "FileB.clef"), @"
module FileB
open FileA
let leakedInB = oldFn ()
[<EntryPoint>]
let main () : int = suppressedInA + leakedInB
"@, [Text.UTF8Encoding]::new($false))
    $rt17Out = & $ClefExe compile $rt17Proj --check-only --warnaserror --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and $rt17Out.Contains("FileB.clef") -and $rt17Out.Contains("1 warning(s)")) {
        Write-Host "[PASS] RT17_Neg_MultiFileNoWarnDoesNotLeak (FileB.clef warning preserved, FileA suppressed)"
        $script:passed++
    } else {
        Write-Host "[FAIL] RT17_Neg_MultiFileNoWarnDoesNotLeak (rc=$LASTEXITCODE):`n$rt17Out"
        $script:failed++
    }

    # RT18: Multi-file `#line` isolation — `#line 500 "fake_a.clef"` in FileA MUST NOT affect FileB's `__LINE__` / `__SOURCE_FILE__`
    $rt18Dir = Join-Path $tmpRoot "rt18_line_iso"
    New-Item -ItemType Directory -Path $rt18Dir -Force | Out-Null
    $rt18Proj = Join-Path $rt18Dir "Rt18.fidproj"
    $rt18Exe  = Join-Path $rt18Dir "Rt18.exe"
    [IO.File]::WriteAllText($rt18Proj, @"
[package]
name = "Rt18"
version = "0.1.0"

[build]
sources = [ "FileA.clef", "FileB.clef" ]
"@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText((Join-Path $rt18Dir "FileA.clef"), @"
module FileA
#line 500 "fake_a.clef"
let aLine = __LINE__
let aFile = __SOURCE_FILE__
"@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText((Join-Path $rt18Dir "FileB.clef"), @"
module FileB
open FileA
let bLine = __LINE__
let bFile = __SOURCE_FILE__
[<EntryPoint>]
let main () : int =
    if aLine = 500 && aFile = "fake_a.clef" && bLine = 3 && bFile = "FileB.clef" then 0 else 1
"@, [Text.UTF8Encoding]::new($false))
    $rt18Comp = & $ClefExe compile $rt18Proj --no-cache -o $rt18Exe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0) {
        & $rt18Exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[PASS] RT18_E2E_MultiFileLineDirectiveIsolated (FileA=fake_a.clef:500, FileB=FileB.clef:3)"
            $script:passed++
        } else {
            Write-Host "[FAIL] RT18_E2E_MultiFileLineDirectiveIsolated (exe exit=$LASTEXITCODE)"
            $script:failed++
        }
    } else {
        Write-Host "[FAIL] RT18_E2E_MultiFileLineDirectiveIsolated (compile failed):`n$rt18Comp"
        $script:failed++
    }

    # RT19: Source-location literal `__LINE__` inside erased `ensure` contract discharged statically (`sat: 0`)
    Run-Check "RT19_Pos_SourceLocationInErasedContract" @"
module RT19
#line 100 "proof_loc.clef"
let lineAt102 () : int =
    ensure fun r -> r >= 100
    __LINE__
[<EntryPoint>]
let main () : int = if lineAt102 () = 102 then 0 else 1
"@ $true

    # RT20: Tier-1 cache soundness when `.fidproj` `[compilation] defines` changes without touching `.clef`
    $rt20Dir = Join-Path $tmpRoot "rt20_cache"
    New-Item -ItemType Directory -Path $rt20Dir -Force | Out-Null
    $rt20Cache = Join-Path $rt20Dir "cache"
    $rt20Proj  = Join-Path $rt20Dir "Rt20.fidproj"
    $rt20Src   = Join-Path $rt20Dir "Main.clef"
    $rt20Exe   = Join-Path $rt20Dir "Rt20.exe"
    [IO.File]::WriteAllText($rt20Src, @"
module Rt20
#if V1
let code = 11
#else
let code = 22
#endif
[<EntryPoint>]
let main () : int = code
"@, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText($rt20Proj, @"
[package]
name = "Rt20"
version = "0.1.0"

[compilation]
defines = [ "V1" ]
known_defines = [ "V1" ]

[build]
sources = [ "Main.clef" ]
"@, [Text.UTF8Encoding]::new($false))
    $null = & $ClefExe compile $rt20Proj --cache-dir $rt20Cache -o $rt20Exe 2>&1
    & $rt20Exe
    $rc1 = $LASTEXITCODE
    [IO.File]::WriteAllText($rt20Proj, @"
[package]
name = "Rt20"
version = "0.1.0"

[compilation]
defines = []
known_defines = [ "V1" ]

[build]
sources = [ "Main.clef" ]
"@, [Text.UTF8Encoding]::new($false))
    $null = & $ClefExe compile $rt20Proj --cache-dir $rt20Cache -o $rt20Exe 2>&1
    & $rt20Exe
    $rc2 = $LASTEXITCODE
    if ($rc1 -eq 11 -and $rc2 -eq 22) {
        Write-Host "[PASS] RT20_E2E_Tier1CacheInvalidatesOnFidprojDefinesChange (V1->11, none->22)"
        $script:passed++
    } else {
        Write-Host "[FAIL] RT20_E2E_Tier1CacheInvalidatesOnFidprojDefinesChange (expected 11 then 22, got $rc1 then $rc2)"
        $script:failed++
    }

    # RT21: Negated compound parenthesized `#if !(FIDELITY && !COMPILED)`
    Run-Native "RT21_E2E_NegatedCompoundParens" @"
module RT21
#if !(FIDELITY && !COMPILED)
let ans = 99
#else
let ans = 0
#endif
[<EntryPoint>]
let main () : int = if ans = 99 then 0 else 1
"@

    Write-Host "`nSummary: passed=$passed failed=$failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
}
