param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef-dev.exe",
    [int[]]$Masks = @(0, 255),
    [int]$Runs = 3,
    [switch]$SkipAudit
)
$ErrorActionPreference = 'Stop'

$proj = "C:\wk\ClefWorkspace\Composer\src\Composer.fidproj"
$outTmp = Join-Path $env:TEMP ("clef_ablate_out_" + [System.Guid]::NewGuid().ToString("N") + ".txt")
$errTmp = Join-Path $env:TEMP ("clef_ablate_err_" + [System.Guid]::NewGuid().ToString("N") + ".txt")

function Measure-Single([int]$mask, [switch]$Audit) {
    $cArgs = @("compile", $proj, "--check-only", "--analysis", "--timings", "--no-cache", "--fold-mask", "$mask")
    if ($Audit) { $cArgs += "--audit-proofs" }
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $ClefExe -ArgumentList $cArgs -NoNewWindow -PassThru -RedirectStandardOutput $outTmp -RedirectStandardError $errTmp
    $peak = 0L
    while (-not $p.HasExited) {
        try {
            $p.Refresh()
            if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 }
        } catch {}
        Start-Sleep -Milliseconds 10
    }
    $sw.Stop()
    $p.WaitForExit()
    try { if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 } } catch {}
    $ec = $p.ExitCode
    $p.Dispose()
    $stdout = if (Test-Path $outTmp) { [System.IO.File]::ReadAllText($outTmp) } else { "" }
    $stderr = if (Test-Path $errTmp) { [System.IO.File]::ReadAllText($errTmp) } else { "" }
    $combined = $stdout + "`n" + $stderr
    $contractsMs = -1
    if ($combined -match 'contracts=(\d+)ms') { $contractsMs = [int]$Matches[1] }
    $disch = -1; $obTot = -1
    if ($combined -match 'obligations:\s*(\d+)/(\d+)') { $disch = [int]$Matches[1]; $obTot = [int]$Matches[2] }
    $ctPr = -1; $ctTot = -1
    if ($combined -match 'contracts:\s*(\d+)/(\d+)') { $ctPr = [int]$Matches[1]; $ctTot = [int]$Matches[2] }
    $hits = -1
    if ($combined -match 'cache:\s*(\d+)\s*hits') { $hits = [int]$Matches[1] }
    $sat = -1
    if ($combined -match 'sat:\s*(\d+)') { $sat = [int]$Matches[1] }
    $audOk = -1; $audFail = -1
    if ($combined -match 'audited:\s*(\d+),\s*failed:\s*(\d+)') { $audOk = [int]$Matches[1]; $audFail = [int]$Matches[2] }
    return @{
        ExitCode = $ec
        WallMs = [int]$sw.ElapsedMilliseconds
        ContractsMs = $contractsMs
        PeakMB = [math]::Round($peak / 1MB, 1)
        Discharged = $disch
        ObTotal = $obTot
        CtProved = $ctPr
        CtTotal = $ctTot
        CacheHits = $hits
        Sat = $sat
        Audited = $audOk
        AuditFailed = $audFail
        Combined = $combined
    }
}

try {
    Write-Host "| Mask | Hex | Cold Wall (med ms) | Contracts (med ms) | Peak RSS (med MB) | Discharged | Contracts Proved | Cache Hits | Sat | Audit (ok/fail) |"
    Write-Host "| ---: | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |"
    $results = @()
    foreach ($m in $Masks) {
        $walls = @(); $cts = @(); $rsss = @()
        $last = $null
        for ($r = 0; $r -lt $Runs; $r++) {
            $res = Measure-Single -mask $m
            if ($res.ExitCode -ne 0) {
                Write-Host "ERROR: mask=$m exited with $($res.ExitCode)"
                Write-Host $res.Combined
                exit 1
            }
            $walls += $res.WallMs
            $cts += $res.ContractsMs
            $rsss += $res.PeakMB
            $last = $res
        }
        $medIdx = [int][math]::Floor($Runs / 2)
        $medWall = ($walls | Sort-Object)[$medIdx]
        $medCt = ($cts | Sort-Object)[$medIdx]
        $medRss = ($rsss | Sort-Object)[$medIdx]
        $audStr = "skipped"
        if (-not $SkipAudit) {
            $ar = Measure-Single -mask $m -Audit
            if ($ar.ExitCode -ne 0 -or $ar.AuditFailed -ne 0) {
                Write-Host "AUDIT FAIL: mask=$m exit=$($ar.ExitCode) audited=$($ar.Audited) failed=$($ar.AuditFailed)"
                Write-Host $ar.Combined
                exit 1
            }
            $audStr = "$($ar.Audited)/$($ar.AuditFailed)"
        }
        $hex = "0x{0:X2}" -f $m
        Write-Host ("| {0} | `{1}` | {2} ms | {3} ms | {4:N1} MB | {5}/{6} | {7}/{8} | {9} | {10} | {11} |" -f $m, $hex, $medWall, $medCt, $medRss, $last.Discharged, $last.ObTotal, $last.CtProved, $last.CtTotal, $last.CacheHits, $last.Sat, $audStr)
        $results += [PSCustomObject]@{ Mask = $m; WallMs = $medWall; ContractsMs = $medCt; PeakMB = $medRss }
    }
    if ($results.Count -ge 2) {
        $b = $results[0]
        Write-Host ""
        Write-Host "Deltas vs first mask ($($b.Mask)):"
        for ($k = 1; $k -lt $results.Count; $k++) {
            $c = $results[$k]
            $dWall = $c.WallMs - $b.WallMs
            $dCt = $c.ContractsMs - $b.ContractsMs
            $pctCt = if ($b.ContractsMs -gt 0) { [math]::Round(100.0 * $dCt / $b.ContractsMs, 1) } else { 0.0 }
            $dRss = [math]::Round($c.PeakMB - $b.PeakMB, 1)
            $pctRss = if ($b.PeakMB -gt 0) { [math]::Round(100.0 * $dRss / $b.PeakMB, 1) } else { 0.0 }
            Write-Host ("  mask {0} vs {1}: Wall {2:+#;-#;0} ms | Contracts {3:+#;-#;0} ms ({4:+#0.0;-#0.0;0.0}%) | RSS {5:+#0.0;-#0.0;0.0} MB ({6:+#0.0;-#0.0;0.0}%)" -f $c.Mask, $b.Mask, $dWall, $dCt, $pctCt, $dRss, $pctRss)
        }
    }
    exit 0
} finally {
    Remove-Item -LiteralPath $outTmp,$errTmp -Force -ErrorAction SilentlyContinue
}
