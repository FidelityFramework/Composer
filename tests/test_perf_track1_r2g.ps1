param(
    [string]$ClefBin = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspBin  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_perf_track1_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
$passed = 0
$failed = 0

function Assert-True([bool]$cond, [string]$msg) {
    if ($cond) {
        Write-Host "  [PASS] $msg" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "  [FAIL] $msg" -ForegroundColor Red
        $script:failed++
    }
}

function Invoke-ClefCheck([string]$filePath, [string]$cacheDir, [string]$dossierPath = "") {
    $args = @("compile", $filePath, "--check-only", "--cache-dir", $cacheDir)
    if ($dossierPath.Length -gt 0) {
        $args += @("--emit-dossier", $dossierPath)
    }
    $out = (& $ClefBin @args 2>&1) -join "`n"
    return [pscustomobject]@{
        ExitCode = $LASTEXITCODE
        Output   = $out
    }
}

function New-LspSession {
    $psi = [System.Diagnostics.ProcessStartInfo]::new($LspBin)
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $session = [pscustomobject]@{
        Proc   = $proc
        Stdin  = $proc.StandardInput.BaseStream
        Stdout = $proc.StandardOutput.BaseStream
        NextId = 1
    }
    Send-LspJson $session (@{ jsonrpc="2.0"; id=($session.NextId++); method="initialize"; params=@{ rootUri=$null; capabilities=@{} } } | ConvertTo-Json -Depth 6 -Compress)
    $null = Read-LspUntilId $session 1
    Send-LspJson $session (@{ jsonrpc="2.0"; method="initialized"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)
    return $session
}

function Send-LspJson($session, [string]$json) {
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    $hdr = [System.Text.Encoding]::ASCII.GetBytes("Content-Length: $($bytes.Length)`r`n`r`n")
    $frame = New-Object byte[] ($hdr.Length + $bytes.Length)
    [Array]::Copy($hdr, 0, $frame, 0, $hdr.Length)
    [Array]::Copy($bytes, 0, $frame, $hdr.Length, $bytes.Length)
    $session.Stdin.Write($frame, 0, $frame.Length)
    $session.Stdin.Flush()
}

function Read-LspMessage($session) {
    $hdrBytes = New-Object System.Collections.Generic.List[byte]
    while ($true) {
        $b = $session.Stdout.ReadByte()
        if ($b -lt 0) { throw "Unexpected EOF from clef-lsp" }
        $hdrBytes.Add([byte]$b)
        $n = $hdrBytes.Count
        if ($n -ge 4 -and $hdrBytes[$n-4] -eq 13 -and $hdrBytes[$n-3] -eq 10 -and $hdrBytes[$n-2] -eq 13 -and $hdrBytes[$n-1] -eq 10) { break }
    }
    $hdrText = [System.Text.Encoding]::ASCII.GetString($hdrBytes.ToArray())
    if ($hdrText -notmatch "Content-Length:\s*(\d+)") { throw "Bad LSP header: $hdrText" }
    $len = [int]$Matches[1]
    $buf = New-Object byte[] $len
    $got = 0
    while ($got -lt $len) {
        $r = $session.Stdout.Read($buf, $got, $len - $got)
        if ($r -le 0) { throw "Truncated LSP body" }
        $got += $r
    }
    return (([System.Text.Encoding]::UTF8.GetString($buf)) | ConvertFrom-Json)
}

function Read-LspUntilMethod($session, [string]$methodName) {
    $msgs = @()
    while ($true) {
        $m = Read-LspMessage $session
        $msgs += $m
        if ($m.method -eq $methodName) { return ,$msgs }
    }
}

function Read-LspUntilId($session, [int]$idVal) {
    while ($true) {
        $m = Read-LspMessage $session
        if ($null -ne $m.id -and [int]$m.id -eq $idVal) { return $m }
    }
}

function Close-LspSession($session) {
    try {
        $sid = $session.NextId++
        Send-LspJson $session (@{ jsonrpc="2.0"; id=$sid; method="shutdown"; params=$null } | ConvertTo-Json -Compress)
        Send-LspJson $session (@{ jsonrpc="2.0"; method="exit"; params=$null } | ConvertTo-Json -Compress)
        $null = $session.Proc.WaitForExit(3000)
    } catch {}
    if (-not $session.Proc.HasExited) { try { $session.Proc.Kill() } catch {} }
}

function Open-LspDoc($session, [string]$uri, [string]$text) {
    Send-LspJson $session (@{ jsonrpc="2.0"; method="textDocument/didOpen"; params=@{ textDocument=@{ uri=$uri; languageId="clef"; version=1; text=$text } } } | ConvertTo-Json -Depth 6 -Compress)
    $msgs = Read-LspUntilMethod $session "clef/workspaceUpdated"
    $diag = ($msgs | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    return [pscustomobject]@{ Update=$msgs[-1].params; Diags=$diag.diagnostics }
}

function Edit-LspDoc($session, [string]$uri, [int]$ver, [string]$text) {
    Send-LspJson $session (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$uri; version=$ver }; contentChanges=@(@{ text=$text }) } } | ConvertTo-Json -Depth 6 -Compress)
    $msgs = Read-LspUntilMethod $session "clef/workspaceUpdated"
    $diag = ($msgs | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    return [pscustomobject]@{ Update=$msgs[-1].params; Diags=$diag.diagnostics }
}

function Get-LspHypergraph($session, [string]$uri) {
    $qid = $session.NextId++
    Send-LspJson $session (@{ jsonrpc="2.0"; id=$qid; method="clef/hypergraph"; params=@{ uri=$uri } } | ConvertTo-Json -Depth 5 -Compress)
    return (Read-LspUntilId $session $qid).result
}

try {
    Write-Host "=== Track 1 Red-to-Green Suite (Incremental Proof Invalidation & Telemetry) ==="

    # ------------------------------------------------------------------
    # T1-01 & T1-02: Type-invariant isolation (both body edit & unused helper addition) + CLI Dossier telemetry
    # ------------------------------------------------------------------
    Write-Host "`n[T1-01 / T1-02] Type-invariant modDigest isolation (LSP + CLI Dossier)"
    function Make-InvDoc([int]$bonus, [bool]$addUnused) {
        $sb = [System.Text.StringBuilder]::new()
        [void]$sb.AppendLine("module InvIsolationTest")
        [void]$sb.AppendLine("[<Struct>]")
        [void]$sb.AppendLine("type Box = { N: int } invariant (0 <= N && N <= 100)")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let readBox (b: Box) : int =")
        [void]$sb.AppendLine("    ensure fun r -> r >= 0 && r <= 100")
        [void]$sb.AppendLine("    b.N")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let mkBox (v: int) : Box =")
        [void]$sb.AppendLine("    require (v >= 0 && v <= 100)")
        [void]$sb.AppendLine("    { N = v }")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let bumpBox (b: Box) : int =")
        [void]$sb.AppendLine("    ensure fun r -> r >= 1")
        [void]$sb.AppendLine("    b.N + 1")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let helperUnrel (x: int) : int =")
        [void]$sb.AppendLine("    x + $bonus")
        for ($i = 1; $i -le 12; $i++) {
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine("let work$i (n: int) : int =")
            [void]$sb.AppendLine("    require (n >= $i && n <= 1000)")
            [void]$sb.AppendLine("    ensure fun r -> r >= $i")
            [void]$sb.AppendLine("    n + $i - $i")
        }
        if ($addUnused) {
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine("let __unusedHelper (z: int) : int = z + 7")
        }
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("[<EntryPoint>]")
        [void]$sb.AppendLine("let main () : int = work1 1")
        return $sb.ToString()
    }

    $invFile = Join-Path $tmpDir "t1_inv.clef"
    $invUri = "file:///" + ($invFile -replace '\\','/')
    $invDoc0 = Make-InvDoc 1 $false
    [System.IO.File]::WriteAllText($invFile, $invDoc0)

    $s1 = New-LspSession
    $r0 = Open-LspDoc $s1 $invUri $invDoc0
    Assert-True ($r0.Diags.Count -eq 0 -and $r0.Update.incCacheMisses -ge 16) "T1-01 setup: Type-invariant project compiles cleanly (misses=$($r0.Update.incCacheMisses))"
    $invDoc1 = Make-InvDoc 2 $false
    $r1 = Edit-LspDoc $s1 $invUri 2 $invDoc1
    Assert-True ($r1.Diags.Count -eq 0) "T1-01: Unrelated body edit compiles with 0 diags"
    Assert-True ($r1.Update.incCacheHits -ge 14 -and $r1.Update.incCacheMisses -le 2) "T1-01: Body edit in uncontracted helper keeps >=14 unchanged fns warm despite type invariant (hits=$($r1.Update.incCacheHits), misses=$($r1.Update.incCacheMisses))"

    $invDoc2 = Make-InvDoc 2 $true
    $r2 = Edit-LspDoc $s1 $invUri 3 $invDoc2
    Assert-True ($r2.Diags.Count -eq 0) "T1-02: Unused helper addition compiles with 0 diags"
    Assert-True ($r2.Update.incCacheHits -ge 15 -and $r2.Update.incCacheMisses -le 2) "T1-02: Adding unused helper keeps >=15 existing fns warm despite type invariant (hits=$($r2.Update.incCacheHits), misses=$($r2.Update.incCacheMisses))"
    Close-LspSession $s1

    # Also test CLI --emit-dossier + .fnproof incremental cache hit telemetry!
    $invCache = Join-Path $tmpDir "cache_inv"
    New-Item -ItemType Directory -Path $invCache -Force | Out-Null
    $invDos0 = Join-Path $tmpDir "inv_dos0.json"
    $invDos1 = Join-Path $tmpDir "inv_dos1.json"
    [System.IO.File]::WriteAllText($invFile, $invDoc0)
    $c0 = Invoke-ClefCheck $invFile $invCache $invDos0
    Assert-True ($c0.ExitCode -eq 0) "T1-01cli setup: CLI initial check with dossier succeeds"
    [System.IO.File]::WriteAllText($invFile, $invDoc1)
    $c1 = Invoke-ClefCheck $invFile $invCache $invDos1
    $jDos1 = (Get-Content $invDos1 -Raw) | ConvertFrom-Json
    $hasCliTel = ($null -ne $jDos1.summary.incCacheHits) -and ($null -ne $jDos1.summary.incCacheMisses)
    Assert-True ($c1.ExitCode -eq 0 -and $hasCliTel -and [int]$jDos1.summary.incCacheHits -ge 14 -and [int]$jDos1.summary.incCacheMisses -le 2) "T1-01cli: CLI --emit-dossier reports incCacheHits=$($jDos1.summary.incCacheHits), incCacheMisses=$($jDos1.summary.incCacheMisses)"

    # ------------------------------------------------------------------
    # T1-03: Non-rewrite DeclProve lemma edit does NOT poison unrelated functions
    # ------------------------------------------------------------------
    Write-Host "`n[T1-03] Non-rewrite DeclProve isolation"
    function Make-ProveDoc([int]$loA) {
        $sb = [System.Text.StringBuilder]::new()
        [void]$sb.AppendLine("module ProveIsoTest")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("prove thmNonRw (x: int) =")
        [void]$sb.AppendLine("    require (x > $loA)")
        [void]$sb.AppendLine("    ensure (x > 0)")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("prove thmConst (a: int) =")
        [void]$sb.AppendLine("    require (a >= 10)")
        [void]$sb.AppendLine("    ensure (a + 1 >= 11)")
        for ($i = 1; $i -le 12; $i++) {
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine("let fnItem$i (v: int) : int =")
            [void]$sb.AppendLine("    require (v >= $i && v <= 10000)")
            [void]$sb.AppendLine("    ensure fun r -> r >= $i")
            [void]$sb.AppendLine("    v + $i - $i")
        }
        return $sb.ToString()
    }
    $prFile = Join-Path $tmpDir "t1_prove.clef"
    $prUri = "file:///" + ($prFile -replace '\\','/')
    $prDoc0 = Make-ProveDoc 5
    [System.IO.File]::WriteAllText($prFile, $prDoc0)
    $s2 = New-LspSession
    $pr0 = Open-LspDoc $s2 $prUri $prDoc0
    Assert-True ($pr0.Diags.Count -eq 0) "T1-03 setup: Prove project compiles with 0 diags"
    $pr1 = Edit-LspDoc $s2 $prUri 2 (Make-ProveDoc 3)
    Assert-True ($pr1.Diags.Count -eq 0) "T1-03: Edited non-rewrite DeclProve compiles cleanly"
    Assert-True ($pr1.Update.incCacheHits -ge 13 -and $pr1.Update.incCacheMisses -eq 1) "T1-03: Editing non-rewrite prove keeps all 12 runtime fns + thmConst warm (hits=$($pr1.Update.incCacheHits), misses=$($pr1.Update.incCacheMisses))"
    Close-LspSession $s2

    # ------------------------------------------------------------------
    # T1-04: CondPrems synthesis folds into callee fnIface instead of rwChainDigest
    # ------------------------------------------------------------------
    Write-Host "`n[T1-04] CondPrems isolation from unrelated functions"
    function Make-CondDoc([int]$kOff) {
        $sb = [System.Text.StringBuilder]::new()
        [void]$sb.AppendLine("module CondIsoTest")
        for ($i = 1; $i -le 10; $i++) {
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine("let unrelatedBefore$i (n: int) : int =")
            [void]$sb.AppendLine("    require (n >= $i && n <= 10000)")
            [void]$sb.AppendLine("    ensure fun r -> r >= $i")
            [void]$sb.AppendLine("    n")
        }
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let readAt (buf: int array) (i: int) : int =")
        [void]$sb.AppendLine("    buf.[i + $kOff]")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let useReadAt (buf: int array) (i: int) : int =")
        [void]$sb.AppendLine("    if i >= 0 && i + 2 < buf.Length then readAt buf i else 0")
        for ($i = 1; $i -le 10; $i++) {
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine("let unrelatedAfter$i (n: int) : int =")
            [void]$sb.AppendLine("    require (n >= $i && n <= 10000)")
            [void]$sb.AppendLine("    ensure fun r -> r >= $i")
            [void]$sb.AppendLine("    n + $i - $i")
        }
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("[<EntryPoint>]")
        [void]$sb.AppendLine("let main () : int =")
        [void]$sb.AppendLine("    let b : int array = Array.zeroCreate 8")
        [void]$sb.AppendLine("    useReadAt b 1")
        return $sb.ToString()
    }
    $cdFile = Join-Path $tmpDir "t1_cond.clef"
    $cdUri = "file:///" + ($cdFile -replace '\\','/')
    $cdDoc0 = Make-CondDoc 0
    [System.IO.File]::WriteAllText($cdFile, $cdDoc0)
    $s3 = New-LspSession
    $cd0 = Open-LspDoc $s3 $cdUri $cdDoc0
    Assert-True ($cd0.Diags.Count -eq 0) "T1-04 setup: CondPrems project compiles cleanly"
    $cd1 = Edit-LspDoc $s3 $cdUri 2 (Make-CondDoc 1)
    Assert-True ($cd1.Diags.Count -eq 0) "T1-04: CondPrems edit compiles cleanly"
    Assert-True ($cd1.Update.incCacheHits -ge 19 -and $cd1.Update.incCacheMisses -le 3) "T1-04: Changing helper CondPrems invalidates only helper + caller, keeping >=19 unrelated before/after fns warm (hits=$($cd1.Update.incCacheHits), misses=$($cd1.Update.incCacheMisses))"
    Close-LspSession $s3

    # ------------------------------------------------------------------
    # T1-05: Per-function caching when signature ... end AND refined HOF (RfnCnt > 0) exist
    # ------------------------------------------------------------------
    Write-Host "`n[T1-05] Per-function caching enabled despite SigCnt > 0 and RfnCnt > 0"
    function Make-SigRfnDoc([int]$editVal) {
        $sb = [System.Text.StringBuilder]::new()
        [void]$sb.AppendLine("signature PosOps =")
        [void]$sb.AppendLine("    val bump (x: int) : int")
        [void]$sb.AppendLine("        require (x >= 0 && x <= 10000)")
        [void]$sb.AppendLine("        ensure fun r -> r >= 0")
        [void]$sb.AppendLine("end")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("module PosImpl : PosOps =")
        [void]$sb.AppendLine("    let bump (x: int) : int =")
        [void]$sb.AppendLine("        require (x >= 0 && x <= 10000)")
        [void]$sb.AppendLine("        ensure fun r -> r >= 1")
        [void]$sb.AppendLine("        x + 1")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let applyPos (f: (x: int -> require (x >= 0) -> ensure (fun r -> r >= 0) -> int)) (a: int) : int =")
        [void]$sb.AppendLine("    require (a >= 0 && a <= 10000)")
        [void]$sb.AppendLine("    ensure fun r -> r >= 0")
        [void]$sb.AppendLine("    f a")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let targetEdit (v: int) : int =")
        [void]$sb.AppendLine("    require (v >= 0 && v <= 10000)")
        [void]$sb.AppendLine("    ensure fun r -> r >= 0")
        [void]$sb.AppendLine("    v + $editVal - $editVal")
        for ($i = 1; $i -le 12; $i++) {
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine("let ord$i (k: int) : int =")
            [void]$sb.AppendLine("    require (k >= $i && k <= 10000)")
            [void]$sb.AppendLine("    ensure fun r -> r >= $i")
            [void]$sb.AppendLine("    k + $i - $i")
        }
        return $sb.ToString()
    }
    $srFile = Join-Path $tmpDir "t1_sigrfn.clef"
    $srUri = "file:///" + ($srFile -replace '\\','/')
    $srDoc0 = Make-SigRfnDoc 1
    [System.IO.File]::WriteAllText($srFile, $srDoc0)
    $s4 = New-LspSession
    $sr0 = Open-LspDoc $s4 $srUri $srDoc0
    Assert-True ($sr0.Diags.Count -eq 0) "T1-05 setup: Signature + refined HOF file compiles cleanly"
    $sr1 = Edit-LspDoc $s4 $srUri 2 (Make-SigRfnDoc 5)
    Assert-True ($sr1.Diags.Count -eq 0) "T1-05: Body edit compiles cleanly"
    Assert-True ($sr1.Update.incCacheHits -ge 13 -and $sr1.Update.incCacheMisses -le 2) "T1-05: Per-fn cache hits >=13 functions even when SigCnt > 0 and RfnCnt > 0 (hits=$($sr1.Update.incCacheHits), misses=$($sr1.Update.incCacheMisses))"
    Close-LspSession $s4

    # ------------------------------------------------------------------
    # T1-06: Targeted PhgTheoremStore retention across uncontracted DeclFn edit
    # ------------------------------------------------------------------
    Write-Host "`n[T1-06] PhgTheoremStore retained on unrelated DeclFn edit"
    function Make-ThmDoc([int]$fnAdd, [int]$cAdd) {
        @"
module ThmRetentionTest

let uncontractedLeaf (x: int) : int =
    require (x >= 0 && x <= 1000)
    x + $fnAdd

let arithA (x: int) (y: int) : int =
    require (x >= 1 && x <= 100 && y >= 1 && y <= 100)
    ensure fun r -> r >= 2 && (x * y >= 1)
    (x * y) + 1

let arithB (a: int) (b: int) : int =
    require (a >= 1 && a <= 100 && b >= 1 && b <= 100)
    ensure fun r -> r >= 2 && (a * b >= 1)
    (a * b) + 2

let arithC (p: int) (q: int) : int =
    require (p >= 1 && p <= 100 && q >= 1 && q <= 100)
    ensure fun r -> r >= 2 && (p * q >= 1)
    let dummy = $cAdd
    prove (p * q >= 1)
    (p * q) + 3
"@
    }
    $thFile = Join-Path $tmpDir "t1_thm.clef"
    $thUri = "file:///" + ($thFile -replace '\\','/')
    $thDoc0 = Make-ThmDoc 1 3
    [System.IO.File]::WriteAllText($thFile, $thDoc0)
    $s5 = New-LspSession
    $th0 = Open-LspDoc $s5 $thUri $thDoc0
    $hyp0 = Get-LspHypergraph $s5 $thUri
    $thmCnt0 = [int]$hyp0.stats.thmCount
    Assert-True ($th0.Diags.Count -eq 0 -and $thmCnt0 -gt 0) "T1-06 setup: Cold open populated PhgTheoremStore (thmCount=$thmCnt0, t3Hits=$($hyp0.stats.thmCacheHits))"
    $th1 = Edit-LspDoc $s5 $thUri 2 (Make-ThmDoc 2 4)
    $hyp1 = Get-LspHypergraph $s5 $thUri
    $thmCnt1 = [int]$hyp1.stats.thmCount
    $t3Hits1 = [int]$hyp1.stats.thmCacheHits
    Assert-True ($th1.Diags.Count -eq 0 -and $thmCnt1 -ge $thmCnt0 -and $t3Hits1 -ge 1) "T1-06: Uncontracted DeclFn edit retains pure theorems in PhgTheoremStore & hits on arithC (thmBefore=$thmCnt0, thmAfter=$thmCnt1, t3Hits1=$t3Hits1)"
    Close-LspSession $s5

    # ------------------------------------------------------------------
    # Negative Soundness Regression Suite (Warm .fnproof cache MUST invalidate cleanly!)
    # ------------------------------------------------------------------
    Write-Host "`n[T1-07..T1-13] Negative Soundness Invalidation Battery (warm cache must reject with exact CCS codes)"

    function Assert-WarmNegInvalidates([string]$id, [string]$v1Src, [string]$v2Src, [string]$expectCode, [bool]$expectDiagnostic = $true) {
        $f = Join-Path $tmpDir "${id}.clef"
        $cDir = Join-Path $tmpDir "cache_$id"
        New-Item -ItemType Directory -Path $cDir -Force | Out-Null
        [System.IO.File]::WriteAllText($f, $v1Src)
        $r1 = Invoke-ClefCheck $f $cDir
        Assert-True ($r1.ExitCode -eq 0) "${id} setup: v1 compiles clean (warm cache populated)"
        [System.IO.File]::WriteAllText($f, $v2Src)
        $r2 = Invoke-ClefCheck $f $cDir
        if ($expectDiagnostic) {
            Assert-True ($r2.ExitCode -ne 0 -and $r2.Output.Contains($expectCode)) "${id}: v2 rejects after warm cache with $expectCode (rc=$($r2.ExitCode))"
        } else {
            Assert-True ($r2.ExitCode -ne 0) "${id}: v2 rejects cleanly (rc=$($r2.ExitCode))"
        }
    }

    # T1-07: Weaken callee ensure
    $t7v1 = @"
module NegCallee
let step (x: int) : int =
    require (x >= 0 && x <= 10000)
    ensure fun r -> r >= 5
    x + 5
let caller (x: int) : int =
    require (x >= 0 && x <= 10000)
    ensure fun r -> r >= 5
    step x
"@
    $t7v2 = @"
module NegCallee
let step (x: int) : int =
    require (x >= 0 && x <= 10000)
    ensure fun r -> r >= 0
    x
let caller (x: int) : int =
    require (x >= 0 && x <= 10000)
    ensure fun r -> r >= 5
    step x
"@
    Assert-WarmNegInvalidates "T1-07" $t7v1 $t7v2 "CCS848"

    # T1-08: Weakening helper called by type invariant invalidates type user!
    $t8v1 = @"
module NegTypeInvHelper
require isStrongInv (x: int) = x >= 10
[<Struct>]
type Clamp = { V: int } invariant (isStrongInv V)
let useClamp (c: Clamp) : int =
    ensure fun r -> r >= 10
    c.V
"@
    $t8v2 = @"
module NegTypeInvHelper
require isStrongInv (x: int) = x >= 1
[<Struct>]
type Clamp = { V: int } invariant (isStrongInv V)
let useClamp (c: Clamp) : int =
    ensure fun r -> r >= 10
    c.V
"@
    Assert-WarmNegInvalidates "T1-08" $t8v1 $t8v2 "CCS848"

    # T1-09: Edit/weaken prove rewrite rule used implicitly by downstream proof
    $t9v1 = @"
module NegRwRule
type IntList =
    | Nil
    | Cons of int * IntList

let rec append (xs: IntList) (ys: IntList) : IntList =
    decreases xs
    match xs with
    | Nil -> ys
    | Cons (h, t) -> Cons (h, append t ys)

prove rec appendRightId (xs: IntList) =
    decreases xs
    ensure (append xs Nil = xs)
    match xs with
    | Nil -> ()
    | Cons (h, t) ->
        prove (appendRightId t)
        append (Cons (h, t)) Nil
        |> Proof.equals (Cons (h, append t Nil))
        |> Proof.equals (Cons (h, t))
        |> ignore

prove checkDownstream (xs: IntList) =
    ensure (append xs Nil = xs)
"@
    $t9v2 = @"
module NegRwRule
type IntList =
    | Nil
    | Cons of int * IntList

let rec append (xs: IntList) (ys: IntList) : IntList =
    decreases xs
    match xs with
    | Nil -> ys
    | Cons (h, t) -> Cons (h, append t ys)

prove appendRightId (xs: IntList) =
    ensure (append Nil Nil = Nil)

prove checkDownstream (xs: IntList) =
    ensure (append xs Nil = xs)
"@
    Assert-WarmNegInvalidates "T1-09" $t9v1 $t9v2 "CCS848"

    # T1-10: Tighten helper CondPrems (`buf.[i]` -> `buf.[i + 5]`) invalidates caller's closed bounds discharge!
    $t10File = Join-Path $tmpDir "T1-10.clef"
    $t10Cache = Join-Path $tmpDir "cache_T1-10"
    New-Item -ItemType Directory -Path $t10Cache -Force | Out-Null
    $t10Dos1 = Join-Path $tmpDir "t10_dos1.json"
    $t10Dos2 = Join-Path $tmpDir "t10_dos2.json"
    $t10v1 = @"
module NegCondPrem
let readItem (buf: int array) (i: int) : int =
    buf.[i]
let useRead (buf: int array) (i: int) : int =
    if i >= 0 && i < buf.Length then readItem buf i else 0
[<EntryPoint>]
let main () : int =
    let a : int array = Array.zeroCreate 8
    useRead a 4
"@
    $t10v2 = $t10v1.Replace("buf.[i]", "buf.[i + 5]")
    [System.IO.File]::WriteAllText($t10File, $t10v1)
    $r10_1 = Invoke-ClefCheck $t10File $t10Cache $t10Dos1
    $j10_1 = (Get-Content $t10Dos1 -Raw) | ConvertFrom-Json
    [System.IO.File]::WriteAllText($t10File, $t10v2)
    $r10_2 = Invoke-ClefCheck $t10File $t10Cache $t10Dos2
    $j10_2 = (Get-Content $t10Dos2 -Raw) | ConvertFrom-Json
    Assert-True ($r10_1.ExitCode -eq 0 -and [int]$j10_1.summary.obligationsPending -eq 0 -and [int]$j10_2.summary.obligationsPending -gt 0) "T1-10: Tightening callee CondPrems from buf.[i] to buf.[i+5] invalidates caller & drops obligation back to pending (pending1=$($j10_1.summary.obligationsPending), pending2=$($j10_2.summary.obligationsPending))"

    # T1-11: Tighten signature contract beyond implementation ensure -> CCS8460
    $t11v1 = @"
signature S =
    val f (x: int) : int
        require (x >= 0 && x <= 10000)
        ensure fun r -> r >= 0
end
module M : S =
    let f (x: int) : int =
        require (x >= 0 && x <= 10000)
        ensure fun r -> r >= 1
        x + 1
"@
    $t11v2 = @"
signature S =
    val f (x: int) : int
        require (x >= 0 && x <= 10000)
        ensure fun r -> r >= 10
end
module M : S =
    let f (x: int) : int =
        require (x >= 0 && x <= 10000)
        ensure fun r -> r >= 1
        x + 1
"@
    Assert-WarmNegInvalidates "T1-11" $t11v1 $t11v2 "CCS8460"

    # T1-12: Weaken refined HOF parameter ensure on caller
    $t12v1 = @"
module NegRfnHof
let applyPos (f: (x: int -> require (x >= 0) -> ensure (fun r -> r >= 5) -> int)) (a: int) : int =
    require (a >= 0)
    ensure fun r -> r >= 5
    f a
"@
    $t12v2 = @"
module NegRfnHof
let applyPos (f: (x: int -> require (x >= 0) -> ensure (fun r -> r >= 0) -> int)) (a: int) : int =
    require (a >= 0)
    ensure fun r -> r >= 5
    f a
"@
    Assert-WarmNegInvalidates "T1-12" $t12v1 $t12v2 "CCS848"

    # T1-13: LSP edit pure branching DeclFn unfolded inside cached predicate -> MUST catch broken prove!
    Write-Host "`n[T1-13] LSP selective theorem eviction when branching DeclFn changes"
    $t13File = Join-Path $tmpDir "t13_thm_branch.clef"
    $t13Uri = "file:///" + ($t13File -replace '\\','/')
    $t13v1 = @"
module NegBranchFn
let chooseVal (k: int) : int =
    if k = 0 then 10 else 20
let checkChoose (k: int) : int =
    require (k = 0)
    ensure fun r -> r = 10
    chooseVal k
"@
    $t13v2 = @"
module NegBranchFn
let chooseVal (k: int) : int =
    if k = 0 then 99 else 20
let checkChoose (k: int) : int =
    require (k = 0)
    ensure fun r -> r = 10
    chooseVal k
"@
    [System.IO.File]::WriteAllText($t13File, $t13v1)
    $s13 = New-LspSession
    $r13_1 = Open-LspDoc $s13 $t13Uri $t13v1
    Assert-True ($r13_1.Diags.Count -eq 0) "T1-13 setup: Branching DeclFn check compiles clean"
    $r13_2 = Edit-LspDoc $s13 $t13Uri 2 $t13v2
    Assert-True ($r13_2.Diags.Count -ge 1 -and ($r13_2.Diags[0].code -eq "CCS8482" -or $r13_2.Diags[0].code -eq "CCS8483")) "T1-13: Editing branching DeclFn invalidates dependent theorem & rejects ($($r13_2.Diags[0].code))"
    Close-LspSession $s13

    Write-Host ("`n=== Track 1 R2G Summary: {0} passed, {1} failed ===" -f $passed, $failed)
    if ($failed -gt 0) { exit 1 } else { exit 0 }
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
