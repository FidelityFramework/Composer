$ErrorActionPreference = "Stop"

$clefExe = Join-Path $env:LOCALAPPDATA "Clef\bin\clef.exe"
$lspExe  = Join-Path $env:LOCALAPPDATA "Clef\bin\clef-lsp.exe"
if (-not (Test-Path $clefExe)) { throw "Missing $clefExe" }
if (-not (Test-Path $lspExe))  { throw "Missing $lspExe" }

$passed = 0
$failed = 0
function Assert-True([bool]$cond, [string]$msg) {
    if ($cond) {
        Write-Host "  [PASS] $msg"
        $script:passed++
    } else {
        Write-Host "  [FAIL] $msg" -ForegroundColor Red
        $script:failed++
    }
}

function Invoke-ClefCheck([string]$srcFile, [string]$cacheDir, [string]$dossierPath = "") {
    $args = @("compile", $srcFile, "--check-only", "--analysis", "--cache-dir", $cacheDir)
    if ($dossierPath.Length -gt 0) { $args += @("--emit-dossier", $dossierPath) }
    $out = (& $clefExe @args 2>&1 | Out-String)
    $rc = $LASTEXITCODE
    return @{ ExitCode = $rc; Output = $out }
}

function Encode-LspFrame([string]$json) {
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    $hdr = [System.Text.Encoding]::ASCII.GetBytes("Content-Length: $($bytes.Length)`r`n`r`n")
    $frame = New-Object byte[] ($hdr.Length + $bytes.Length)
    [Array]::Copy($hdr, 0, $frame, 0, $hdr.Length)
    [Array]::Copy($bytes, 0, $frame, $hdr.Length, $bytes.Length)
    return $frame
}

function New-LspSession {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $lspExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $s = @{ Proc = $proc; In = $proc.StandardInput.BaseStream; Out = $proc.StandardOutput.BaseStream }
    $init = @{ jsonrpc="2.0"; id=1; method="initialize"; params=@{ processId=1; rootUri=$null; capabilities=@{} } } | ConvertTo-Json -Depth 5 -Compress
    $fr = Encode-LspFrame $init
    $s.In.Write($fr, 0, $fr.Length); $s.In.Flush()
    $null = Read-LspUntilId $s 1
    $notif = @{ jsonrpc="2.0"; method="initialized"; params=@{} } | ConvertTo-Json -Depth 4 -Compress
    $fr2 = Encode-LspFrame $notif
    $s.In.Write($fr2, 0, $fr2.Length); $s.In.Flush()
    return $s
}

function Read-LspMsg($s) {
    $hdrBytes = New-Object System.Collections.Generic.List[byte]
    $b = 0
    while ($true) {
        $b = $s.Out.ReadByte()
        if ($b -lt 0) { throw "LSP EOF while reading header" }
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
        $r = $s.Out.Read($buf, $got, $len - $got)
        if ($r -le 0) { throw "LSP EOF while reading body" }
        $got += $r
    }
    return ([System.Text.Encoding]::UTF8.GetString($buf) | ConvertFrom-Json)
}

function Read-LspUntilId($s, [int]$id) {
    for ($k = 0; $k -lt 64; $k++) {
        $m = Read-LspMsg $s
        if ($null -ne $m.id -and [int]$m.id -eq $id) { return $m }
    }
    throw "Timeout waiting for LSP id=$id"
}

function Read-LspUntilUpdated($s) {
    $diags = @()
    for ($k = 0; $k -lt 64; $k++) {
        $m = Read-LspMsg $s
        if ($m.method -eq "textDocument/publishDiagnostics") { $diags = @($m.params.diagnostics) }
        if ($m.method -eq "clef/workspaceUpdated") { return @{ Update = $m.params; Diags = $diags } }
    }
    throw "Timeout waiting for clef/workspaceUpdated"
}

function Open-LspDoc($s, [string]$uri, [string]$text) {
    $msg = @{ jsonrpc="2.0"; method="textDocument/didOpen"; params=@{ textDocument=@{ uri=$uri; languageId="clef"; version=1; text=$text } } } | ConvertTo-Json -Depth 6 -Compress
    $fr = Encode-LspFrame $msg
    $s.In.Write($fr, 0, $fr.Length); $s.In.Flush()
    return Read-LspUntilUpdated $s
}

function Edit-LspDoc($s, [string]$uri, [int]$ver, [string]$text) {
    $msg = @{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$uri; version=$ver }; contentChanges=@(@{ text=$text }) } } | ConvertTo-Json -Depth 6 -Compress
    $fr = Encode-LspFrame $msg
    $s.In.Write($fr, 0, $fr.Length); $s.In.Flush()
    return Read-LspUntilUpdated $s
}

function Get-LspHypergraph($s, [string]$uri, [int]$id = 50) {
    $msg = @{ jsonrpc="2.0"; id=$id; method="clef/hypergraph"; params=@{ uri=$uri } } | ConvertTo-Json -Depth 5 -Compress
    $fr = Encode-LspFrame $msg
    $s.In.Write($fr, 0, $fr.Length); $s.In.Flush()
    return (Read-LspUntilId $s $id).result
}

function Close-LspSession($s) {
    try {
        $msg = @{ jsonrpc="2.0"; id=999; method="shutdown"; params=@{} } | ConvertTo-Json -Depth 4 -Compress
        $fr = Encode-LspFrame $msg
        $s.In.Write($fr, 0, $fr.Length); $s.In.Flush()
        $null = Read-LspUntilId $s 999
        $ex = @{ jsonrpc="2.0"; method="exit"; params=@{} } | ConvertTo-Json -Depth 4 -Compress
        $fr2 = Encode-LspFrame $ex
        $s.In.Write($fr2, 0, $fr2.Length); $s.In.Flush()
        $s.Proc.WaitForExit(3000) | Out-Null
    } finally {
        if (-not $s.Proc.HasExited) { $s.Proc.Kill() }
    }
}

$tmpDir = Join-Path $env:TEMP ("clef_track1_rt_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

Write-Host "=== Track 1 Adversarial Red-Team Suite ==="

try {
    # ------------------------------------------------------------------
    # RT1-01: Coarse-ensure branching DeclFn unfolding MUST invalidate callers
    # ------------------------------------------------------------------
    Write-Host "`n[RT1-01] Coarse-ensure branching DeclFn unfolding invalidation"
    $rt1File = Join-Path $tmpDir "rt1_branch.clef"
    $rt1Cache = Join-Path $tmpDir "cache_rt1"
    New-Item -ItemType Directory -Path $rt1Cache -Force | Out-Null
    $rt1v1 = @"
module RtBranch
let pick (x: int) : int =
    ensure fun r -> r >= 0
    if x > 0 then 10 else 20
let caller () : int =
    ensure fun r -> r = 10
    pick 5
"@
    $rt1v2 = $rt1v1.Replace("then 10 else 20", "then 15 else 20")
    [System.IO.File]::WriteAllText($rt1File, $rt1v1)
    $r1 = Invoke-ClefCheck $rt1File $rt1Cache
    Assert-True ($r1.ExitCode -eq 0) "RT1-01 setup: Coarse-ensure branching DeclFn compiles clean"
    [System.IO.File]::WriteAllText($rt1File, $rt1v2)
    $r2 = Invoke-ClefCheck $rt1File $rt1Cache
    Assert-True ($r2.ExitCode -ne 0 -and ($r2.Output.Contains("CCS8482") -or $r2.Output.Contains("CCS8483"))) "RT1-01: Editing coarse-ensure branching body invalidates caller & rejects (rc=$($r2.ExitCode))"

    # ------------------------------------------------------------------
    # RT1-02: Transitive type-invariant container (Wrapper -> Inner -> invariant)
    #         invalidates Wrapper users while keeping unrelated functions warm!
    # ------------------------------------------------------------------
    Write-Host "`n[RT1-02] Transitive type-invariant container invalidation + unrelated isolation"
    $rt2File = Join-Path $tmpDir "rt2_transinv.clef"
    $rt2Cache = Join-Path $tmpDir "cache_rt2"
    $rt2D1 = Join-Path $tmpDir "rt2_d1.json"
    $rt2D2 = Join-Path $tmpDir "rt2_d2.json"
    New-Item -ItemType Directory -Path $rt2Cache -Force | Out-Null
    $rt2v1 = @"
module RtTransInv
type Inner = { n: int }
    invariant fun x -> x.n >= 5
type Wrapper = { inner: Inner }
let u1 (a: int) : int =
    require (a >= 0 && a <= 1000)
    ensure fun r -> r >= 1
    a + 1
let u2 (a: int) : int =
    require (a >= 0 && a <= 1000)
    ensure fun r -> r >= 2
    a + 2
let u3 (a: int) : int =
    require (a >= 0 && a <= 1000)
    ensure fun r -> r >= 3
    a + 3
let u4 (a: int) : int =
    require (a >= 0 && a <= 1000)
    ensure fun r -> r >= 4
    a + 4
let u5 (a: int) : int =
    require (a >= 0 && a <= 1000)
    ensure fun r -> r >= 5
    a + 5
let useWrapper (w: Wrapper) : int =
    ensure fun r -> r >= 5
    let inner = w.inner
    inner.n
"@
    $rt2v2 = $rt2v1.Replace("x.n >= 5", "x.n >= 0")
    [System.IO.File]::WriteAllText($rt2File, $rt2v1)
    $r2a = Invoke-ClefCheck $rt2File $rt2Cache $rt2D1
    Assert-True ($r2a.ExitCode -eq 0) "RT1-02 setup: Transitive invariant container compiles clean"
    [System.IO.File]::WriteAllText($rt2File, $rt2v2)
    $r2b = Invoke-ClefCheck $rt2File $rt2Cache $rt2D2
    $d2b = Get-Content $rt2D2 -Raw | ConvertFrom-Json
    Assert-True ($r2b.ExitCode -ne 0 -and ($r2b.Output.Contains("CCS8482") -or $r2b.Output.Contains("CCS8483"))) "RT1-02: Weakening transitive Inner invariant invalidates useWrapper & rejects (rc=$($r2b.ExitCode))"
    Assert-True ([int]$d2b.summary.incCacheHits -ge 5) "RT1-02: 5 unrelated functions stay warm despite Inner invariant edit (hits=$($d2b.summary.incCacheHits), misses=$($d2b.summary.incCacheMisses))"

    # ------------------------------------------------------------------
    # RT1-03: Chained DeclRequire (f -> isValid -> isPos) invalidation
    # ------------------------------------------------------------------
    Write-Host "`n[RT1-03] Chained DeclRequire invalidation"
    $rt3File = Join-Path $tmpDir "rt3_reqchain.clef"
    $rt3Cache = Join-Path $tmpDir "cache_rt3"
    New-Item -ItemType Directory -Path $rt3Cache -Force | Out-Null
    $rt3v1 = @"
module RtReqChain
require isPos (x: int) = x >= 5
require isValid (x: int) = isPos x
let useReq (x: int) : int =
    require (isValid x)
    ensure fun r -> r >= 5
    x
"@
    $rt3v2 = $rt3v1.Replace("x >= 5", "x >= 0")
    # Keep useReq ensure at r >= 5
    $rt3v2 = @"
module RtReqChain
require isPos (x: int) = x >= 0
require isValid (x: int) = isPos x
let useReq (x: int) : int =
    require (isValid x)
    ensure fun r -> r >= 5
    x
"@
    [System.IO.File]::WriteAllText($rt3File, $rt3v1)
    $r3a = Invoke-ClefCheck $rt3File $rt3Cache
    Assert-True ($r3a.ExitCode -eq 0) "RT1-03 setup: Chained DeclRequire compiles clean"
    [System.IO.File]::WriteAllText($rt3File, $rt3v2)
    $r3b = Invoke-ClefCheck $rt3File $rt3Cache
    Assert-True ($r3b.ExitCode -ne 0 -and $r3b.Output.Contains("CCS8483")) "RT1-03: Weakening transitive DeclRequire invalidates useReq & rejects with CCS8483 (rc=$($r3b.ExitCode))"

    # ------------------------------------------------------------------
    # RT1-04: 10 consecutive CLI body edits (match + LetTup + Forall + ensure)
    #         verify 100% cache hits on unchanged fns + in-place .fnproof slab reuse!
    # ------------------------------------------------------------------
    Write-Host "`n[RT1-04] 10 consecutive CLI edits: steady hits, match/LetTup/Forall invariance, in-place slab reuse"
    $rt4File = Join-Path $tmpDir "rt4_slab.clef"
    $rt4Cache = Join-Path $tmpDir "cache_rt4"
    New-Item -ItemType Directory -Path $rt4Cache -Force | Out-Null
    function Make-SlabDoc([int]$k) {
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.AppendLine("module RtSlab")
        [void]$sb.AppendLine("let [<Literal>] BASE_LIM = 10")
        [void]$sb.AppendLine("let targetFn (a: int) : int =")
        [void]$sb.AppendLine("    require (a >= 10 && a <= 10000)")
        [void]$sb.AppendLine("    ensure fun r -> r >= 10")
        [void]$sb.AppendLine("    let q = (a + $k) / 2")
        [void]$sb.AppendLine("    q * 2 + 10")
        [void]$sb.AppendLine("let tupFn (x: int) (y: int) : int =")
        [void]$sb.AppendLine("    require (x >= 0 && x <= 1000 && y >= 0 && y <= 1000)")
        [void]$sb.AppendLine("    ensure fun r -> r >= 0")
        [void]$sb.AppendLine("    let (a, b) = (x, y)")
        [void]$sb.AppendLine("    let _ = a + b")
        [void]$sb.AppendLine("    x + y")
        [void]$sb.AppendLine("let matchFn (n: int) : int =")
        [void]$sb.AppendLine("    require (n >= 0 && n <= 100)")
        [void]$sb.AppendLine("    ensure fun r -> r >= 1")
        [void]$sb.AppendLine("    match n with")
        [void]$sb.AppendLine("    | 0 -> 1")
        [void]$sb.AppendLine("    | v -> v + 1")
        [void]$sb.AppendLine("let forallFn (arr: int array) : int =")
        [void]$sb.AppendLine("    require (arr.Length >= 4)")
        [void]$sb.AppendLine("    ensure fun r -> r >= 4")
        [void]$sb.AppendLine("    prove (for i in 0 .. 2 -> i >= 0 && i < arr.Length)")
        [void]$sb.AppendLine("    arr.Length")
        for ($i = 1; $i -le 10; $i++) {
            [void]$sb.AppendLine("let steady$i (x: int) : int =")
            [void]$sb.AppendLine("    require (x >= 0 && x <= 1000)")
            [void]$sb.AppendLine("    ensure fun r -> r >= $i")
            [void]$sb.AppendLine("    x + $i")
        }
        return $sb.ToString()
    }
    $d0Path = Join-Path $tmpDir "rt4_d0.json"
    [System.IO.File]::WriteAllText($rt4File, (Make-SlabDoc 0))
    $r4Init = Invoke-ClefCheck $rt4File $rt4Cache $d0Path
    $d0 = Get-Content $d0Path -Raw | ConvertFrom-Json
    $baseIface = $d0.package.callableInterfaceDigest
    Assert-True ($r4Init.ExitCode -eq 0) "RT1-04 setup: 14-fn match/LetTup/Forall/ensure file compiles clean"
    $fncFile = Get-ChildItem -Path $rt4Cache -Filter "*.fnproof" | Select-Object -First 1
    $sizeAfter1 = if ($fncFile) { $fncFile.Length } else { 0 }
    $allSteady = $true
    $badDetail = ""
    for ($step = 1; $step -le 10; $step++) {
        $dPath = Join-Path $tmpDir "rt4_d$step.json"
        [System.IO.File]::WriteAllText($rt4File, (Make-SlabDoc ($step * 2)))
        $rs = Invoke-ClefCheck $rt4File $rt4Cache $dPath
        $ds = Get-Content $dPath -Raw | ConvertFrom-Json
        if ($rs.ExitCode -ne 0 -or [int]$ds.summary.incCacheHits -ne 13 -or [int]$ds.summary.incCacheMisses -ne 1 -or $ds.package.callableInterfaceDigest -ne $baseIface) {
            $allSteady = $false
            $badDetail = "step=$step rc=$($rs.ExitCode) hits=$($ds.summary.incCacheHits) misses=$($ds.summary.incCacheMisses) iface=$($ds.package.callableInterfaceDigest) vs $baseIface"
            break
        }
    }
    $fncFileAfter = Get-ChildItem -Path $rt4Cache -Filter "*.fnproof" | Select-Object -First 1
    $sizeAfter10 = if ($fncFileAfter) { $fncFileAfter.Length } else { 0 }
    Assert-True $allSteady "RT1-04: All 10 consecutive body edits (including multi-digit token shifts) got exact hits=13, misses=1 & identical callableInterfaceDigest ($badDetail)"
    Assert-True ($sizeAfter1 -gt 0 -and $sizeAfter10 -eq $sizeAfter1) "RT1-04: In-place slab reuse kept .fnproof size constant across 10 edits ($sizeAfter1 -> $sizeAfter10 bytes)"

    # ------------------------------------------------------------------
    # RT1-05: 4-way SIMD SwissTable PhgTheoremStore stress (40 pure theorems
    #         + 1 runtime DeclFn theorem + selective eviction)
    # ------------------------------------------------------------------
    Write-Host "`n[RT1-05] 4-way SIMD SwissTable PhgTheoremStore stress & selective eviction"
    function Make-StressThmDoc([int]$branchRet, [int]$dummyEdit) {
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.AppendLine("module RtThmStress")
        [void]$sb.AppendLine("let branchVal (x: int) : int =")
        [void]$sb.AppendLine("    if x > 0 then $branchRet else 1")
        [void]$sb.AppendLine("let usesBranch () : int =")
        [void]$sb.AppendLine("    prove (branchVal 5 >= 10)")
        [void]$sb.AppendLine("    branchVal 5")
        for ($i = 1; $i -le 36; $i++) {
            [void]$sb.AppendLine("let pureThm$i (a: int) (b: int) : int =")
            [void]$sb.AppendLine("    require (a >= $i && a <= 200 && b >= $i && b <= 200)")
            [void]$sb.AppendLine("    ensure fun r -> r >= $($i * $i) && (a * b >= $($i * $i))")
            [void]$sb.AppendLine("    a * b")
        }
        [void]$sb.AppendLine("let probePure (a: int) (b: int) : int =")
        [void]$sb.AppendLine("    require (a >= 1 && a <= 200 && b >= 1 && b <= 200)")
        [void]$sb.AppendLine("    ensure fun r -> r >= 1 && (a * b >= 1)")
        [void]$sb.AppendLine("    let d = $dummyEdit")
        [void]$sb.AppendLine("    prove (a * b >= 1)")
        [void]$sb.AppendLine("    a * b")
        return $sb.ToString()
    }
    $rt5File = Join-Path $tmpDir "rt5_thmstress.clef"
    $rt5Uri = "file:///" + ($rt5File -replace '\\','/')
    $s5 = New-LspSession
    $doc5a = Make-StressThmDoc 10 1
    [System.IO.File]::WriteAllText($rt5File, $doc5a)
    $res5a = Open-LspDoc $s5 $rt5Uri $doc5a
    $hyp5a = Get-LspHypergraph $s5 $rt5Uri 51
    Assert-True ($res5a.Diags.Count -eq 0 -and [int]$hyp5a.stats.thmCount -ge 35) "RT1-05 setup: 4-way SIMD PhgTheoremStore populated >=35 theorems (thmCount=$($hyp5a.stats.thmCount))"
    # Edit branchVal (10 -> 12, still valid) + probePure dummy (1 -> 2): pure theorems stay warm & hit, branch theorem evicted!
    $res5b = Edit-LspDoc $s5 $rt5Uri 2 (Make-StressThmDoc 12 2)
    $hyp5b = Get-LspHypergraph $s5 $rt5Uri 52
    Assert-True ($res5b.Diags.Count -eq 0 -and [int]$hyp5b.stats.thmCacheHits -ge 1 -and [int]$hyp5b.stats.thmCount -ge 35) "RT1-05: Selective eviction retains >=35 pure theorems and hits on probePure (thmCount=$($hyp5b.stats.thmCount), t3Hits=$($hyp5b.stats.thmCacheHits))"
    # Now break branchVal (12 -> 5 < 10): usesBranch MUST fail with CCS8482/CCS8483!
    $res5c = Edit-LspDoc $s5 $rt5Uri 3 (Make-StressThmDoc 5 2)
    $hasErr5c = $res5c.Diags.Count -ge 1 -and ($res5c.Diags[0].code -eq "CCS8482" -or $res5c.Diags[0].code -eq "CCS8483")
    Assert-True $hasErr5c "RT1-05: Breaking branchVal evicts dependent theorem & catches usesBranch violation ($($res5c.Diags[0].code))"
    Close-LspSession $s5

} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`n=== Track 1 Red-Team Summary: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
