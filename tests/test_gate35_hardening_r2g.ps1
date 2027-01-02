param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)
$ErrorActionPreference = "Continue"

$ws = "C:\wk\ClefWorkspace"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_gate35_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$passed = 0
$failed = 0

function Pass([string]$name) {
    $script:passed++
    Write-Host "[PASS] $name"
}

function Fail([string]$name, [string]$detail) {
    $script:failed++
    Write-Host "[FAIL] $name : $detail"
}

function Invoke-ClefMeasured([string[]]$ArgList, [int]$TimeoutMs = 120000, [string]$ForallLimit = "", [int]$SampleMs = 15) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    if ($ForallLimit) { $psi.Environment["CLEF_FORALL_UNROLL_LIMIT"] = $ForallLimit }
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = [System.Diagnostics.Process]::Start($psi)
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    [long]$peakBytes = 0
    while (-not $proc.HasExited) {
        try {
            $proc.Refresh()
            if ($proc.PeakWorkingSet64 -gt $peakBytes) { $peakBytes = $proc.PeakWorkingSet64 }
        } catch {}
        if ($sw.ElapsedMilliseconds -gt $TimeoutMs) {
            try { $proc.Kill($true) } catch {}
            $sw.Stop()
            return [pscustomobject]@{
                ExitCode = -999
                WallMs = $sw.ElapsedMilliseconds
                PeakMB = [math]::Round($peakBytes / 1MB, 1)
                Output = "TIMEOUT after $TimeoutMs ms"
            }
        }
        # PeakWorkingSet64 is the OS high-water mark. Wait on process exit
        # between reads so the sampler does not extend the measured runtime.
        if ($proc.WaitForExit($SampleMs)) { break }
    }
    try {
        $proc.Refresh()
        if ($proc.PeakWorkingSet64 -gt $peakBytes) { $peakBytes = $proc.PeakWorkingSet64 }
    } catch {}
    $sw.Stop()
    $stdout = $outTask.GetAwaiter().GetResult()
    $stderr = $errTask.GetAwaiter().GetResult()
    return [pscustomobject]@{
        ExitCode = $proc.ExitCode
        WallMs = [math]::Ceiling($sw.Elapsed.TotalMilliseconds)
        PeakBytes = $peakBytes
        PeakMB = [math]::Round($peakBytes / 1MB, 1)
        Output = ($stdout + "`n" + $stderr)
    }
}

try {
    Write-Host "=== Gate 3.5 (P0 Hardening, Zero-Cap All Tables, Exponential Budgets, Dual-Mode RSS, TheoremApp Cut, 0.7.0) R2G Battery ==="
    Write-Host "Compiler: $ClefExe"

    # -----------------------------------------------------------------------
    # G35-1: Static Hot-Path Allocation Lint
    #   - Zero certBufCreate / liveCertLedgerCreate / Array.zeroCreate (PK_AUDIT_CP_CAP
    #     inside ProofWitnessChecker.clef hot audit functions
    #   - Zero certBufCreate inside certBufGrow (PhgCertEmitted.clef)
    #   - Zero pkCutSatStoreCreate inside pkCutSatSolveDepthPooled (CutSat.clef)
    # -----------------------------------------------------------------------
    $pwcPath = Join-Path $ws "clef\src\Clef.Compiler.Service\Verification\ProofKernel\ProofWitnessChecker.clef"
    $pwcText = [System.IO.File]::ReadAllText($pwcPath)
    $shadowIdx = $pwcText.IndexOf("let pkShadowVerifyWithSummaries")
    if ($shadowIdx -lt 0) { $shadowIdx = $pwcText.IndexOf("let pkShadowVerifyProject") }
    $pwcHotRaw = if ($shadowIdx -gt 0) { $pwcText.Substring(0, $shadowIdx) } else { $pwcText }
    $pwcHot = [regex]::Replace($pwcHotRaw, "//[^\r\n]*", "")
    $pwcBad = [regex]::Matches($pwcHot, "\b(certBufCreate|liveCertLedgerCreate|workingScratchCreate)\b|Array\.zeroCreate\s*\(\s*PK_AUDIT_CP_CAP")

    $pcePath = Join-Path $ws "PHG\src\PHG\PhgCertEmitted.clef"
    $pceText = [System.IO.File]::ReadAllText($pcePath)
    $growIdx = $pceText.IndexOf("let certBufGrow ")
    $growRaw = if ($growIdx -ge 0) { $pceText.Substring($growIdx, [Math]::Min(1800, $pceText.Length - $growIdx)) } else { "" }
    $growSlice = [regex]::Replace($growRaw, "//[^\r\n]*", "")
    $growBad = $growSlice -match "\bcertBufCreate\b"

    $csPath = Join-Path $ws "clef\src\Clef.Compiler.Service\Verification\ProofKernel\CutSat.clef"
    $csText = [System.IO.File]::ReadAllText($csPath)
    $pooledIdx = $csText.IndexOf("let rec pkCutSatSolveDepthPooled ")
    $unpooledIdx = $csText.IndexOf("let pkCutSatSolveUnsatPooled ")
    $pooledRaw = if ($pooledIdx -ge 0 -and $unpooledIdx -gt $pooledIdx) { $csText.Substring($pooledIdx, $unpooledIdx - $pooledIdx) } else { "" }
    $pooledSlice = [regex]::Replace($pooledRaw, "//[^\r\n]*", "")
    $pooledBad = $pooledSlice -match "\bpkCutSatStoreCreate\b"

    if ($pwcBad.Count -eq 0 -and (-not $growBad) -and (-not $pooledBad)) {
        Pass "G35-1 Static hot-path allocation lint (0 per-call CertBuf/LiveCertLedger/WorkingScratch/CutSat/CP leaks)"
    } else {
        Fail "G35-1 Static hot-path allocation lint" "pwcBad=$($pwcBad.Count) growBad=$growBad pooledBad=$pooledBad"
    }

    # -----------------------------------------------------------------------
    # G35-2 + G35-ZERO-CAPS: PHG Purity (PHG001-PHG003), Absolute Zero Legacy Caps,
    #                        & 0.7.0 Semver Coherence
    # -----------------------------------------------------------------------
    $phgSrcDir = Join-Path $ws "PHG\src\PHG"
    $purityHits = Get-ChildItem -Path $phgSrcDir -Filter "*.clef" | Select-String -Pattern "\bVmSoaTable\b|\bextern\s+let\b"
    $srcRoots = @(
        (Join-Path $ws "PHG\src"),
        (Join-Path $ws "clef\src"),
        (Join-Path $ws "Alex\src"),
        (Join-Path $ws "Composer\src")
    )
    $allClefSrc = $srcRoots | ForEach-Object { Get-ChildItem -Path $_ -Recurse -Filter "*.clef" }
    $capPattern = "SYM_[A-Z0-9_]+_CAP|\bSYM_CAP\b|SymRegion\.[A-Za-z0-9_]+Base|FORM_MAX_GROW_|FORM_LOC_CAP|WS_MAX_SLAB_CAP|DIR_[A-Z0-9_]+_CAP|OPEN_[A-Z0-9_]+_CAP|SYM_ZI_WORDS|SYM_HASH_.*_MASK|Array\.zeroCreate.*TypeRangeMax|\bPK_AUDIT_CP_CAP\b|\bCC_INC_FN_CAP\b|\bCOND_EDGE_CAP\b|\bCOND_EDGE_CACHE_CAP\b|\bCC_INC_OBS_CAP\b|\bCC_INC_CTS_CAP\b|\bMG_DIM_CAP\b|\bMG_MEAS_CAP\b|\bMG_TERM_CAP\b|\bDOC_MAX_ENTRIES\b|\bDOC_MAX_DOCTESTS\b|\bHOST_DAG_MAX_PROJS\b|\bHOST_DAG_MAX_DEPS\b|\bHOST_DAG_MAX_SRCS\b|\bWS_MAX_MEMBERS\b|\bWS_MAX_PACKAGES\b|\bWS_MAX_SOURCES\b|\bCORE_IDX_CAP\b|\bLSP_OPEN_CAP\b"
    $capHits = $allClefSrc | Select-String -Pattern $capPattern

    $allVerFiles = $srcRoots | ForEach-Object { Get-ChildItem -Path $_ -Recurse -Include "*.fidproj","*.clef" }
    $staleVerHits = $allVerFiles | Select-String -Pattern "0\.5\.1|0\.6\.0|0\.6\.1|0\.7\.0(?!\.\d)|0\.7\.0\.1|0\.7\.0\.2|0\.7\.0\.3|0\.8\.0"
    $verOut = (& $ClefExe --version 2>&1 | Out-String).Trim()

    if ((-not $purityHits -or $purityHits.Count -eq 0) -and
        (-not $capHits -or $capHits.Count -eq 0) -and
        (-not $staleVerHits -or $staleVerHits.Count -eq 0) -and
        $verOut -eq "clef 0.7.0.4 (pure-Clef native toolchain, zero-.NET)") {
        Pass "G35-2/ZERO-CAPS PHG purity (0 hits), ZERO legacy caps across all 4 repos (0 hits), & 0.7.0.4 version coherence"
    } else {
        Fail "G35-2/ZERO-CAPS" "purity=$(if ($purityHits) {$purityHits.Count} else {0}) caps=$(if ($capHits) {$capHits.Count} else {0}) staleVer=$(if ($staleVerHits) {$staleVerHits.Count} else {0}) ver='$verOut'"
    }

    # -----------------------------------------------------------------------
    # G35-3: Unbounded EnumCase (>2,200), Const (>2,200), & Record (>1,200) R2G
    # -----------------------------------------------------------------------
    $unbSrc = Join-Path $tmpDir "unbounded_tables.clef"
    $unbExe = Join-Path $tmpDir "unbounded_tables.exe"
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("module UnboundedTablesTest")
    [void]$sb.AppendLine("type BigEnum =")
    for ($i = 0; $i -lt 2300; $i++) {
        [void]$sb.AppendLine("    | EC_$i = $i")
    }
    for ($i = 0; $i -lt 2300; $i++) {
        [void]$sb.AppendLine("let literal K_$i = $i")
    }
    for ($i = 0; $i -lt 1250; $i++) {
        [void]$sb.AppendLine("type Rec_${i} = { F_${i}: int }")
    }
    [void]$sb.AppendLine("let bigLocals (x: int) : int =")
    [void]$sb.AppendLine("    let v0 = x")
    for ($i = 1; $i -le 1100; $i++) {
        [void]$sb.AppendLine("    let v$i = v$($i-1) + 1")
    }
    [void]$sb.AppendLine("    v1100")
    [void]$sb.AppendLine("[<EntryPoint>]")
    [void]$sb.AppendLine("let main (_argv: string array) : int =")
    [void]$sb.AppendLine("    let e = BigEnum.EC_2299")
    [void]$sb.AppendLine("    let r : Rec_1249 = { F_1249 = K_2299 }")
    [void]$sb.AppendLine("    if int e = 2299 && r.F_1249 = 2299 && bigLocals 0 = 1100 then 0 else 1")
    [System.IO.File]::WriteAllText($unbSrc, $sb.ToString())

    $resUnb = Invoke-ClefMeasured -ArgList @("compile", $unbSrc, "--no-cache", "--verify-freeze", "--verify-form", "--shadow-kernel", "-o", $unbExe) -TimeoutMs 180000
    $unbRunRc = -1
    if ($resUnb.ExitCode -eq 0 -and (Test-Path $unbExe)) {
        & $unbExe | Out-Null
        $unbRunRc = $LASTEXITCODE
    }
    if ($resUnb.ExitCode -eq 0 -and $resUnb.Output -notmatch "CCS8514" -and $resUnb.Output -match "form-verify:\s+OK\b" -and $resUnb.Output -match "shadow-kernel:\s+OK\b" -and $unbRunRc -eq 0) {
        Pass "G35-3 Unbounded 2,300 EnumCase + 2,300 Const + 1,250 Record + 1,100 FormBuilder locals compiled (0 CCS8514, form/shadow OK) & ran clean ($($resUnb.WallMs) ms, $($resUnb.PeakMB) MB)"
    } else {
        Fail "G35-3 Unbounded tables R2G" "compileRc=$($resUnb.ExitCode) runRc=$unbRunRc wall=$($resUnb.WallMs)ms rss=$($resUnb.PeakMB)MB out=$($resUnb.Output.Substring(0, [Math]::Min(350, $resUnb.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # G35-4: 5 Exponential Blowup Stress Fixtures (each Wall < 5000ms & Peak RSS < 500 MB)
    #        Every fixture MUST parse & typecheck cleanly (0 lex, 0 parse, 0 syntax/type errors)
    #        and genuinely exercise its target verification loop!
    # -----------------------------------------------------------------------
    $stressFixtures = @(
        @{
            Name = "Or26BoolEq"
            ExpectProved = $false
            Code = @"
module StressOr26
let checkTransition (a: int) (b: int) : bool =
    require (
        (a = 0 && b = 1) || (a = 1 && b = 2) || (a = 2 && b = 3) || (a = 3 && b = 4) ||
        (a = 4 && b = 5) || (a = 5 && b = 6) || (a = 6 && b = 7) || (a = 7 && b = 8) ||
        (a = 8 && b = 9) || (a = 9 && b = 10) || (a = 10 && b = 11) || (a = 11 && b = 12) ||
        (a = 12 && b = 13) || (a = 13 && b = 14) || (a = 14 && b = 15) || (a = 15 && b = 16) ||
        (a = 16 && b = 17) || (a = 17 && b = 18) || (a = 18 && b = 19) || (a = 19 && b = 20) ||
        (a = 20 && b = 21) || (a = 21 && b = 22) || (a = 22 && b = 23) || (a = 23 && b = 24) ||
        (a = 24 && b = 25) || (a = 25 && b = 26)
    )
    ensure fun r -> r = true
    b = a + 1
[<EntryPoint>]
let main (_argv: string array) : int = if checkTransition 0 1 then 0 else 1
"@
        },
        @{
            Name = "CutSat20Neq"
            ExpectProved = $false
            Code = @"
module StressCutSat20
let checkNeq (a: int) : int =
    require (a >= 0 && a <= 20 &&
             a <> 1 && a <> 2 && a <> 3 && a <> 4 && a <> 5 &&
             a <> 6 && a <> 7 && a <> 8 && a <> 9 && a <> 10 &&
             a <> 11 && a <> 12 && a <> 13 && a <> 14 && a <> 15 &&
             a <> 16 && a <> 17 && a <> 18 && a <> 19 && a <> 20)
    ensure fun r -> r = 0
    a
[<EntryPoint>]
let main (_argv: string array) : int = checkNeq 0
"@
        },
        @{
            Name = "While20If"
            ExpectProved = $false
            Code = @"
module StressWhile20If
let runLoop (n: int) (m: int) : int =
    require (0 <= n && n <= 10)
    ensure fun r -> r >= 0
    let mutable i = 0
    let mutable s = 0
    while i < n do
        invariant (0 <= i && i <= n && s >= 0)
        decreases (n - i)
        if (m &&& 1) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 2) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 4) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 8) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 16) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 32) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 64) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 128) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 256) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 512) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 1024) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 2048) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 4096) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 8192) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 16384) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 32768) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 65536) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 131072) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 262144) <> 0 then s <- s + 1 else s <- s + 0
        if (m &&& 524288) <> 0 then s <- s + 1 else s <- s + 0
        i <- i + 1
    s
[<EntryPoint>]
let main (_argv: string array) : int = if runLoop 3 5 >= 0 then 0 else 1
"@
        },
        @{
            Name = "LinearDag25"
            ExpectProved = $true
            Code = @"
module StressLinearDag25
let dag25 (x0: int) : int =
    require (x0 >= 0 && x0 <= 1)
    ensure fun r -> r >= 0 && r <= 33554432
    let x1 = x0 + x0
    let x2 = x1 + x1
    let x3 = x2 + x2
    let x4 = x3 + x3
    let x5 = x4 + x4
    let x6 = x5 + x5
    let x7 = x6 + x6
    let x8 = x7 + x7
    let x9 = x8 + x8
    let x10 = x9 + x9
    let x11 = x10 + x10
    let x12 = x11 + x11
    let x13 = x12 + x12
    let x14 = x13 + x13
    let x15 = x14 + x14
    let x16 = x15 + x15
    let x17 = x16 + x16
    let x18 = x17 + x17
    let x19 = x18 + x18
    let x20 = x19 + x19
    let x21 = x20 + x20
    let x22 = x21 + x21
    let x23 = x22 + x22
    let x24 = x23 + x23
    let x25 = x24 + x24
    x25
[<EntryPoint>]
let main (_argv: string array) : int = if dag25 0 = 0 then 0 else 1
"@
        },
        @{
            Name = "Forall1e9"
            ExpectProved = $true
            Code = @"
/// @spec-test: rule.saturation.unbounded@0239, rule.saturation.incomplete@0239, rule.arithmetic.integer-exact@0044
module StressForall1e9
let checkHugeForall () : int =
    ensure (for i in 0 .. 1000000000 -> (i * i) % 2 = i % 2)
    0
[<EntryPoint>]
let main (_argv: string array) : int = checkHugeForall ()
"@
        }
    )

    $stressAllOk = $true
    $stressSummary = @()
    foreach ($fx in $stressFixtures) {
        $fxPath = Join-Path $tmpDir ("stress_" + $fx.Name + ".clef")
        [System.IO.File]::WriteAllText($fxPath, $fx.Code)
        $res = Invoke-ClefMeasured -ArgList @("compile", $fxPath, "--check-only", "--analysis", "--no-cache") -TimeoutMs 15000
        $noSyntaxErr = ($res.Output -notmatch "CCS0010|CCS0039|CCS0001") -and ($res.ExitCode -eq 0 -or ($res.Output -match "0 lex, 0 parse" -and $res.Output -match "CCS8483"))
        $verdictOk = if ($fx.ExpectProved) { $res.ExitCode -eq 0 -and ($res.Output -match "check:\s+OK") } else { $noSyntaxErr }
        $ok = ($res.WallMs -lt 5000) -and ($res.PeakMB -lt 500) -and ($res.ExitCode -ne -999) -and $verdictOk
        if (-not $ok) { $stressAllOk = $false }
        $stressSummary += "$($fx.Name):rc=$($res.ExitCode),$($res.WallMs)ms,$($res.PeakMB)MB,synOk=$noSyntaxErr"
    }
    # A concrete unroll may stop only on request. A symbolic cover needs no unroll.
    $fxPath = Join-Path $tmpDir "residues.clef"
    $proofArgs = @("compile", $fxPath, "--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    $huge = ($stressFixtures | Where-Object Name -eq "Forall1e9").Code
    foreach ($case in @(
        @{ Name = "Affine"; Body = "0 .. 1000000000 -> (18 * i + 17) % 17 = i % 17"; Limit = "1"; Code = "" },
        @{ Name = "Negative"; Body = "-5 .. 3 -> (i * i) % 2 = i % 2"; Limit = "0"; Code = "CCS8482" },
        @{ Name = "NonIdentity"; Body = "0 .. 13 -> (i * i) % 3 = i % 3"; Limit = "0"; Code = "CCS8482" },
        @{ Name = "Stepped"; Body = "0 .. 2 .. 1000000000 -> i % 2 = 0"; Limit = "1"; Code = "CCS8483" },
        @{ Name = "Descending"; Body = "9 .. -2 .. 0 -> i % 2 = 0"; Limit = "1"; Code = "CCS8482" },
        @{ Name = "Limited"; Body = "0 .. 20 -> (i * i) % 2 = (i % 2) * (i % 2)"; Limit = "1"; Code = "CCS8483" },
        @{ Name = "Unlimited"; Body = "0 .. 20 -> (i * i) % 2 = (i % 2) * (i % 2)"; Limit = "0"; Code = "" }
    )) {
        [IO.File]::WriteAllText($fxPath, $huge.Replace("0 .. 1000000000 -> (i * i) % 2 = i % 2", $case.Body))
        $res = Invoke-ClefMeasured -ArgList $proofArgs -TimeoutMs 15000 -ForallLimit $case.Limit
        $doc = $res.Output | ConvertFrom-Json -ErrorAction SilentlyContinue
        $ok = if ($case.Code) {
            $res.ExitCode -eq 1 -and $doc.diagnostics.code -contains $case.Code
        } else {
            $res.ExitCode -eq 0 -and $doc.summary.contracts.proved -eq 1
        }
        if ($case.Code -eq "CCS8483") {
            $ok = $ok -and $doc.saturation.stop -eq "incomplete" -and $doc.saturation.limits.forallUnroll -eq 1 -and $doc.saturation.incompleteStops.forallUnroll -gt 0
        } else {
            $ok = $ok -and $doc.saturation.incompleteStops.forallUnroll -eq 0
        }
        if (!$ok) { $stressAllOk = $false; $stressSummary += "$($case.Name):rc=$($res.ExitCode),codes=$($doc.diagnostics.code)" }
    }
    if ($stressAllOk) {
        Pass "G35-4 All 5 exponential blowup stress fixtures bounded (<5s & <500MB each): $($stressSummary -join '; ')"
    } else {
        Fail "G35-4 Exponential blowup stress fixtures" ($stressSummary -join "; ")
    }

    # -----------------------------------------------------------------------
    # G35-5: Dual-Mode (--shadow-kernel OFF & ON) Peak-RSS & Dossier Gate on Composer.fidproj
    # -----------------------------------------------------------------------
    $compProj = Join-Path $ws "Composer\src\Composer.fidproj"
    $dossierPath = Join-Path $tmpDir "composer_g35_dossier.json"

    # Use the same interval as the isolated cold runs for both full builds.
    $resOff = Invoke-ClefMeasured -SampleMs 100 -ArgList @("compile", $compProj, "--check-only", "--analysis", "--no-cache") -TimeoutMs 300000
    $offContractsOk = $false
    if ($resOff.Output -match "contracts:\s*(\d+)/(\d+)\s+proved") {
        $offContractsOk = ($Matches[1] -eq $Matches[2]) -and ([int]$Matches[2] -gt 40000)
    }
    $offPendingSumOk = $false
    if ($resOff.Output -match "analysis:\s+pendingByKind=\[(.*?)\]\s+totalPending=(\d+)") {
        $sum = 0
        foreach ($m in [regex]::Matches($Matches[1], ":(\d+)")) { $sum += [int]$m.Groups[1].Value }
        $offPendingSumOk = ($sum -eq [int]$Matches[2])
    }
    $offOk = ($resOff.ExitCode -eq 0) -and ($resOff.WallMs -le 98000) -and ($resOff.PeakBytes -gt 0) -and ($resOff.PeakBytes -lt 6800MB) -and $offContractsOk -and $offPendingSumOk -and ($resOff.Output -match "0 violated") -and ($resOff.Output -match "sat:\s*0\b")
    Write-Host "  [OFF metrics] wall=$($resOff.WallMs)ms peakRSS=$($resOff.PeakMB)MB"
    ($resOff.Output -split "`r?`n") | Where-Object { $_ -match "^(analysis:|check:)" } | ForEach-Object { Write-Host "    $_" }
    if ($offOk) {
        Pass "G35-5a Composer.fidproj (--shadow-kernel OFF): $($resOff.WallMs)ms, PeakRSS=$($resOff.PeakMB) MiB (<6800 MiB), 100% proved, 0 violated, sat:0"
    } else {
        Fail "G35-5a Composer.fidproj (--shadow-kernel OFF)" "rc=$($resOff.ExitCode) wall=$($resOff.WallMs)ms rss=$($resOff.PeakMB)MB ctOk=$offContractsOk pbOk=$offPendingSumOk"
    }

    $resOn = Invoke-ClefMeasured -SampleMs 100 -ArgList @("compile", $compProj, "--check-only", "--analysis", "--no-cache", "--verify-freeze", "--verify-form", "--shadow-kernel", "--emit-dossier", $dossierPath) -TimeoutMs 360000
    $onContractsOk = $false
    if ($resOn.Output -match "contracts:\s*(\d+)/(\d+)\s+proved") {
        $onContractsOk = ($Matches[1] -eq $Matches[2]) -and ([int]$Matches[2] -gt 40000)
    }
    $onPendingSumOk = $false
    if ($resOn.Output -match "shadow-kernel:\s+pendingByKind=\[(.*?)\]\s+totalPending=(\d+)") {
        $sum = 0
        foreach ($m in [regex]::Matches($Matches[1], ":(\d+)")) { $sum += [int]$m.Groups[1].Value }
        $onPendingSumOk = ($sum -eq [int]$Matches[2])
    }
    $formMemOk = $false
    $formMemMB = -1.0
    if ($resOn.Output -match "formMemMB=([0-9.]+)") {
        $formMemMB = [double]$Matches[1]
        $formMemOk = ($formMemMB -le 220.0)
    }
    $dossierOk = (Test-Path $dossierPath) -and ((Get-Item $dossierPath).Length -gt 1024)
    $shadowZeroFail = ($resOn.Output -match "shadow-kernel:\s+OK\b.*diffs=0\b") -and
                      ($resOn.Output -match "uncoveredObs=0\b") -and
                      ($resOn.Output -match "uncoveredCts=0\b") -and
                      ($resOn.Output -match "uncoveredDecls=0\b") -and
                      ($resOn.Output -match "rejectedCerts=0\b") -and
                      ($resOn.Output -match "emittedDiffs=0\b")
    $formKernelClean = ($resOn.Output -match "form-kernel:.*impure=0\b.*cycles=0\b.*vac=0\b.*diffs=0\b")
    $onOk = ($resOn.ExitCode -eq 0) -and ($resOn.WallMs -le 98000) -and ($resOn.PeakBytes -gt 0) -and ($resOn.PeakBytes -lt 7700MB) -and $onContractsOk -and $onPendingSumOk -and $formMemOk -and $dossierOk -and $shadowZeroFail -and $formKernelClean -and ($resOn.Output -match "0 violated") -and ($resOn.Output -match "sat:\s*0\b")
    Write-Host "  [ON metrics] wall=$($resOn.WallMs)ms peakRSS=$($resOn.PeakMB)MB"
    ($resOn.Output -split "`r?`n") | Where-Object { $_ -match "^(analysis:|shadow-kernel:|form-kernel:|form-verify:|freeze-verify:|check:|dossier:)" } | ForEach-Object { Write-Host "    $_" }
    if ($onOk) {
        Pass "G35-5b Composer.fidproj (--shadow-kernel ON + dossier): $($resOn.WallMs)ms, PeakRSS=$($resOn.PeakMB) MiB (<7700 MiB), formMemMB=$formMemMB (<=220), shadow-kernel OK (0 diffs/0 rejected), form-kernel clean (0 diffs/0 impure/0 cycles/0 vac)"
    } else {
        Fail "G35-5b Composer.fidproj (--shadow-kernel ON + dossier)" "rc=$($resOn.ExitCode) wall=$($resOn.WallMs)ms rss=$($resOn.PeakMB)MB ctOk=$onContractsOk pbOk=$onPendingSumOk formMem=$formMemMB dossier=$dossierOk shadow0=$shadowZeroFail fkClean=$formKernelClean"
    }

    # -----------------------------------------------------------------------
    # G35-6: TheoremApp Real CDAG_STEP_BY_CUT Verification
    # -----------------------------------------------------------------------
    $thmSrc = Join-Path $tmpDir "theorem_app_cut.clef"
    [System.IO.File]::WriteAllText($thmSrc, @"
module TheoremAppCutTest

prove lemmaIncPos (x: int) : unit =
    require (x >= 0 && x < 1000000)
    ensure (x + 1 > 0)
    ()

let useLemma (n: int) : int =
    require (n >= 0 && n < 1000000)
    ensure fun r -> r > 0
    prove (lemmaIncPos n)
    n + 1

[<EntryPoint>]
let main (_argv: string array) : int =
    if useLemma 5 = 6 then 0 else 1
"@)
    $resThm = Invoke-ClefMeasured -ArgList @("compile", $thmSrc, "--check-only", "--analysis", "--no-cache", "--verify-freeze", "--verify-form", "--shadow-kernel") -TimeoutMs 60000
    $epcPath = Join-Path $ws "clef\src\Clef.Compiler.Service\Verification\Contracts\ExprAndPredChecker.clef"
    $epcCutHits = (Select-String -Path $epcPath -Pattern "pkEmitBoundSequentCut").Count
    if ($resThm.ExitCode -eq 0 -and
        $resThm.Output -match "shadow-kernel:\s+OK\b.*diffs=0\b" -and
        $resThm.Output -match "live-families=\[[^\]]*18:[1-9]" -and
        $resThm.Output -match "rejectedCerts=0\b" -and
        $resThm.Output -match "emittedDiffs=0\b" -and
        $resThm.Output -match "contracts:\s*7/7\s+proved" -and
        $resThm.Output -match "form-kernel:.*impure=0\b.*cycles=0\b.*vac=0\b.*diffs=0\b" -and
        $epcCutHits -ge 2) {
        Pass "G35-6 TheoremApp emits genuine CDAG_STEP_BY_CUT (family 18 verified by certVerifyBoundOne; pkEmitBoundSequentCut wired at $epcCutHits sites; shadow-kernel OK 0 diffs)"
    } else {
        Fail "G35-6 TheoremApp CDAG_STEP_BY_CUT" "rc=$($resThm.ExitCode) epcCutHits=$epcCutHits out=$($resThm.Output.Substring(0, [Math]::Min(500, $resThm.Output.Length)))"
    }

    # -----------------------------------------------------------------------
    # G35-7: Clef.LSP Multi-Edit Stateful `symStoreReset` Regression Test
    # -----------------------------------------------------------------------
    $lspBin = Join-Path (Split-Path $ClefExe -Parent) "clef-lsp.exe"
    if (-not (Test-Path $lspBin)) { $lspBin = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe" }
    $lspTestJs = Join-Path $tmpDir "test_lsp_reset.mjs"
    $lspDocPath = Join-Path $tmpDir "lsp_reset_probe.clef"
    [System.IO.File]::WriteAllText($lspTestJs, @"
import { spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const lspBin = process.argv[2];
const docPath = process.argv[3];
const docUri = pathToFileURL(docPath).href;

const proc = spawn(lspBin, [], { stdio: ['pipe', 'pipe', 'pipe'] });
let buf = Buffer.alloc(0);
const diagEvents = [];
const waiters = [];

function checkWaiters() {
  for (let i = waiters.length - 1; i >= 0; i--) {
    if (waiters[i].pred()) {
      const w = waiters.splice(i, 1)[0];
      clearTimeout(w.timer);
      w.resolve();
    }
  }
}

proc.stdout.on('data', (chunk) => {
  buf = Buffer.concat([buf, chunk]);
  while (true) {
    const hdrEnd = buf.indexOf('\r\n\r\n');
    if (hdrEnd < 0) break;
    const hdr = buf.slice(0, hdrEnd).toString('utf8');
    const m = /Content-Length:\s*(\d+)/i.exec(hdr);
    if (!m) break;
    const len = parseInt(m[1], 10);
    if (buf.length < hdrEnd + 4 + len) break;
    const body = buf.slice(hdrEnd + 4, hdrEnd + 4 + len).toString('utf8');
    buf = buf.slice(hdrEnd + 4 + len);
    try {
      const msg = JSON.parse(body);
      if (msg.method === 'textDocument/publishDiagnostics') {
        if (msg.params?.uri === docUri) {
          diagEvents.push(msg.params.diagnostics || []);
        } else {
          diagEvents.push({ extraUri: msg.params?.uri || '', diags: msg.params?.diagnostics || [] });
        }
        checkWaiters();
      } else if (msg.id === 1 || msg.id === 99) {
        diagEvents.push({ respId: msg.id });
        checkWaiters();
      }
    } catch {}
  }
});

function send(obj) {
  const s = JSON.stringify(obj);
  const b = Buffer.from(s, 'utf8');
  proc.stdin.write('Content-Length: ' + b.length + '\r\n\r\n');
  proc.stdin.write(b);
}

function waitFor(pred, ms = 15000) {
  if (pred()) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timeout waiting for LSP')), ms);
    waiters.push({ pred, resolve, timer });
  });
}

const v1 = 'module LspResetProbe\nlet f (x: int) : int =\n    require (x > 0 && x < 1000000)\n    ensure fun r -> r > 0\n    x + 1\n[<EntryPoint>]\nlet main (_a: string array) : int = f 2\n';
const v2 = 'module LspResetProbe\nlet f (x: int) : int =\n    require (x > 0 && x < 1000000)\n    ensure fun r -> r > 100\n    x + 1\n[<EntryPoint>]\nlet main (_a: string array) : int = f 2\n';
const v3 = 'module LspResetProbe\ntype Pair = { A: int; B: int }\nlet g (p: Pair) : int = p.A + p.B\nlet f (x: int) : int =\n    require (x > 0 && x < 1000000)\n    ensure fun r -> r > 0\n    x + 1\n[<EntryPoint>]\nlet main (_a: string array) : int = g { A = f 2; B = 1 }\n';

try {
  send({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { processId: process.pid, rootUri: null, capabilities: {} } });
  await waitFor(() => diagEvents.some(e => e.respId === 1));
  send({ jsonrpc: '2.0', method: 'initialized', params: {} });

  const countDiags = () => diagEvents.filter(e => Array.isArray(e));
  send({ jsonrpc: '2.0', method: 'textDocument/didOpen', params: { textDocument: { uri: docUri, languageId: 'clef', version: 1, text: v1 } } });
  await waitFor(() => countDiags().length >= 1);
  const d1 = countDiags()[0];

  send({ jsonrpc: '2.0', method: 'textDocument/didChange', params: { textDocument: { uri: docUri, version: 2 }, contentChanges: [{ text: v2 }] } });
  await waitFor(() => countDiags().length >= 2);
  const d2 = countDiags()[1];

  send({ jsonrpc: '2.0', method: 'textDocument/didChange', params: { textDocument: { uri: docUri, version: 3 }, contentChanges: [{ text: v3 }] } });
  await waitFor(() => countDiags().length >= 3);
  const d3 = countDiags()[2];

  // Force live LspOpenSoA reallocation past initial 32-doc capacity (36 distinct open documents)!
  const countExtra = () => diagEvents.filter(e => e && typeof e.extraUri === 'string');
  for (let k = 0; k < 36; k++) {
    const u = pathToFileURL(docPath + '.extra_' + k + '.clef').href;
    const src = 'module ExtraDoc' + k + '\nlet v (x: int) : int = x + ' + k + '\n[<EntryPoint>]\nlet main (_a: string array) : int = v 1\n';
    send({ jsonrpc: '2.0', method: 'textDocument/didOpen', params: { textDocument: { uri: u, languageId: 'clef', version: 1, text: src } } });
    await waitFor(() => countExtra().length >= k + 1);
  }
  const extraOk = countExtra().length === 36 && countExtra().every(e => e.diags.length === 0);

  send({ jsonrpc: '2.0', id: 99, method: 'shutdown', params: null });
  await waitFor(() => diagEvents.some(e => e.respId === 99), 5000).catch(() => {});
  send({ jsonrpc: '2.0', method: 'exit', params: null });
  proc.kill();

  const ok = d1.length === 0 && d2.length >= 1 && d3.length === 0 && extraOk;
  console.log('LSP_MULTI_EDIT_RESULT ok=' + ok + ' d1=' + d1.length + ' d2=' + d2.length + ' d3=' + d3.length + ' extraDocs=' + countExtra().length);
  process.exit(ok ? 0 : 1);
} catch (err) {
  proc.kill();
  console.error('LSP_MULTI_EDIT_ERR:', err.message);
  process.exit(2);
}
"@)
    if (Test-Path $lspBin) {
        $lspOut = & node $lspTestJs $lspBin $lspDocPath 2>&1 | Out-String
        if ($LASTEXITCODE -eq 0 -and $lspOut -match "LSP_MULTI_EDIT_RESULT ok=true d1=0 d2=[1-9]\d* d3=0 extraDocs=36") {
            Pass "G35-7 Clef.LSP multi-edit stateful symStoreReset + LspOpenSoA >32-doc live realloc regression (v1=0 -> v2=err -> v3=0, 36/36 extra docs)"
        } else {
            Fail "G35-7 Clef.LSP multi-edit stateful symStoreReset" "rc=$LASTEXITCODE out=$($lspOut.Trim())"
        }
    } else {
        Fail "G35-7 Clef.LSP multi-edit stateful symStoreReset" "clef-lsp.exe not found at $lspBin"
    }

    Write-Host "=== Gate 3.5 Summary: $passed passed, $failed failed ==="
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
