param(
    [string]$ClefBin = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspBin  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_perf_simd_lsp_r2g_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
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

try {
    Write-Host "=== Wave 1-4 R2G Suite (SIMD, Stack Promotion, Incremental LSP) ==="

    # ------------------------------------------------------------------
    # T1: Simd.findEq4 runtime correctness + pure-SSA AVX2 MLIR
    # ------------------------------------------------------------------
    Write-Host "`n[T1] Simd.findEq4 correctness & pure-SSA vector MLIR"
    $t1Src = @'
module TestSimdFindEq4

[<EntryPoint>]
let main (_argv: string array) : int =
    let a : int array = Array.zeroCreate 11
    a.[0] <- 10
    a.[1] <- 20
    a.[2] <- 30
    a.[3] <- 40
    a.[4] <- 50
    a.[5] <- 60
    a.[6] <- 70
    a.[7] <- 80
    a.[8] <- 90
    a.[9] <- 100
    a.[10] <- 110
    let r0 = Simd.findEq4 a 0 11 10
    let r1 = Simd.findEq4 a 0 11 20
    let r2 = Simd.findEq4 a 0 11 30
    let r3 = Simd.findEq4 a 0 11 40
    let rTail = Simd.findEq4 a 0 11 110
    let rMiss = Simd.findEq4 a 0 11 999
    let rOff = Simd.findEq4 a 5 6 90
    let rEmpty = Simd.findEq4 a 0 0 10
    if r0 = 0 && r1 = 1 && r2 = 2 && r3 = 3 && rTail = 10 && rMiss = -1 && rOff = 3 && rEmpty = -1 then 0 else 1
'@
    $t1Path = Join-Path $tmpDir "t1_findeq4.clef"
    $t1Exe  = Join-Path $tmpDir "t1_findeq4.exe"
    [System.IO.File]::WriteAllText($t1Path, $t1Src)
    $t1Ir = (& $ClefBin compile $t1Path --emit-ir 2>&1) -join "`n"
    Assert-True ($LASTEXITCODE -eq 0) "T1: Simd.findEq4 compiles cleanly"
    Assert-True ($t1Ir -match "vector\.broadcast") "T1: MLIR emits hoisted vector.broadcast"
    Assert-True ($t1Ir -match "scf\.while") "T1: MLIR emits pure-SSA scf.while loop"
    & $ClefBin compile $t1Path -o $t1Exe 2>&1 | Out-Null
    Assert-True ($LASTEXITCODE -eq 0 -and (Test-Path $t1Exe)) "T1: Native binary built"
    & $t1Exe
    Assert-True ($LASTEXITCODE -eq 0) "T1: Simd.findEq4 runtime returns exact lane/tail/offset/miss results"

    # ------------------------------------------------------------------
    # T2: Stack-promoted Array.zeroCreate + vectorized CK_ARR_ZERO / CK_ARR_BLIT
    # ------------------------------------------------------------------
    Write-Host "`n[T2] Stack-promoted Array.zeroCreate & vectorized CK_ARR_ZERO / CK_ARR_BLIT"
    $t2Src = @'
module TestVecZeroBlit

let sumLocal (seed: int) : int =
    let scratch : int array = Array.zeroCreate 8
    scratch.[0] <- seed
    scratch.[7] <- seed + 5
    scratch.[0] + scratch.[1] + scratch.[7]

[<EntryPoint>]
let main (_argv: string array) : int =
    let s = sumLocal 10
    let src : int array = Array.zeroCreate 19
    let dst : int array = Array.zeroCreate 22
    let mutable i = 0
    while i < 19 do
        src.[i] <- i * 3 + 1
        i <- i + 1
    dst.[0] <- 777
    dst.[20] <- 888
    Array.blit src 0 dst 1 19
    let mutable ok = (s = 25) && (dst.[0] = 777) && (dst.[20] = 888)
    let mutable j = 0
    while j < 19 do
        if dst.[1 + j] <> j * 3 + 1 then ok <- false
        j <- j + 1
    if ok then 0 else 1
'@
    $t2Path = Join-Path $tmpDir "t2_vec.clef"
    $t2Exe  = Join-Path $tmpDir "t2_vec.exe"
    [System.IO.File]::WriteAllText($t2Path, $t2Src)
    $t2Ir = (& $ClefBin compile $t2Path --emit-ir 2>&1) -join "`n"
    Assert-True ($LASTEXITCODE -eq 0) "T2: Stack zeroCreate + blit compiles cleanly"
    Assert-True ($t2Ir -match "memref\.alloca\(\) : memref<8xi64>") "T2: Non-escaping Array.zeroCreate 8 promoted to PLC_STACK memref.alloca"
    Assert-True ($t2Ir -match "vector\.store") "T2: MLIR emits AVX2 vector.store for CK_ARR_ZERO / CK_ARR_BLIT"
    Assert-True ($t2Ir -match "vector\.load") "T2: MLIR emits AVX2 vector.load for CK_ARR_BLIT"
    & $ClefBin compile $t2Path -o $t2Exe 2>&1 | Out-Null
    Assert-True ($LASTEXITCODE -eq 0 -and (Test-Path $t2Exe)) "T2: Native binary built"
    & $t2Exe
    Assert-True ($LASTEXITCODE -eq 0) "T2: Stack-promoted zeroCreate & unaligned 19-elem blit runtime exact"

    # ------------------------------------------------------------------
    # T3: Live clef-lsp.exe Incremental Checking, PremiseBreak=0, Bounds, -32801 & Coalescing
    # ------------------------------------------------------------------
    Write-Host "`n[T3] Live clef-lsp.exe fine-grained incremental checking & EditorRevision protocol"
    $lspFile = Join-Path $tmpDir "lsp_inc.clef"
    $lspUri  = "file:///" + ($lspFile -replace '\\','/')

    function Make-LspDoc([int]$limVal, [int]$calleeMin, [int]$f0BodyBonus, [bool]$breakF0) {
        $f0Ens = if ($breakF0) { "ensure fun r -> r < 0" } else { "ensure fun r -> r >= 10" }
        $sb = [System.Text.StringBuilder]::new()
        [void]$sb.AppendLine("module LspIncTest")
        [void]$sb.AppendLine("let literal MAX_LIM = $limVal")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let callee (x: int) : int =")
        [void]$sb.AppendLine("    require (x >= $calleeMin)")
        [void]$sb.AppendLine("    ensure fun r -> r >= $calleeMin")
        [void]$sb.AppendLine("    x")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let caller (x: int) : int =")
        [void]$sb.AppendLine("    require (x >= 5)")
        [void]$sb.AppendLine("    callee x")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let limUser (x: int) : int =")
        [void]$sb.AppendLine("    require (x >= 0 && x < MAX_LIM)")
        [void]$sb.AppendLine("    ensure fun r -> r < 10")
        [void]$sb.AppendLine("    x")
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine("let targetFn (a: int) : int =")
        [void]$sb.AppendLine("    require (a >= 10 && a <= 10000)")
        [void]$sb.AppendLine("    $f0Ens")
        [void]$sb.AppendLine("    let q = (a + $f0BodyBonus) / 2")
        [void]$sb.AppendLine("    q * 2 + 10")
        for ($i = 1; $i -le 10; $i++) {
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine("let helper$i (n: int) : int =")
            [void]$sb.AppendLine("    require (n >= $i && n <= 100)")
            [void]$sb.AppendLine("    ensure fun r -> r >= $i")
            [void]$sb.AppendLine("    let arr : int array = Array.zeroCreate 8")
            [void]$sb.AppendLine("    arr.[0] <- n")
            [void]$sb.AppendLine("    arr.[0] / 2 + n")
        }
        return $sb.ToString()
    }

    $psi = [System.Diagnostics.ProcessStartInfo]::new($LspBin)
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $stdin = $proc.StandardInput.BaseStream
    $stdout = $proc.StandardOutput.BaseStream

    function Encode-LspFrame([string]$json) {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
        $hdr = [System.Text.Encoding]::ASCII.GetBytes("Content-Length: $($bytes.Length)`r`n`r`n")
        $frame = New-Object byte[] ($hdr.Length + $bytes.Length)
        [Array]::Copy($hdr, 0, $frame, 0, $hdr.Length)
        [Array]::Copy($bytes, 0, $frame, $hdr.Length, $bytes.Length)
        return $frame
    }

    function Send-Lsp([string]$json) {
        $frame = Encode-LspFrame $json
        $stdin.Write($frame, 0, $frame.Length)
        $stdin.Flush()
    }

    function Read-LspMessage() {
        $hdrBytes = New-Object System.Collections.Generic.List[byte]
        while ($true) {
            $b = $stdout.ReadByte()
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
            $r = $stdout.Read($buf, $got, $len - $got)
            if ($r -le 0) { throw "Truncated LSP body" }
            $got += $r
        }
        $txt = [System.Text.Encoding]::UTF8.GetString($buf)
        return ($txt | ConvertFrom-Json)
    }

    function Read-UntilMethod([string]$methodName) {
        $msgs = @()
        while ($true) {
            $m = Read-LspMessage
            $msgs += $m
            if ($m.method -eq $methodName) { return ,$msgs }
        }
    }

    function Read-UntilId([int]$idVal) {
        $msgs = @()
        while ($true) {
            $m = Read-LspMessage
            $msgs += $m
            if ($null -ne $m.id -and [int]$m.id -eq $idVal) { return $m }
        }
    }

    # 1. Initialize
    Send-Lsp (@{ jsonrpc="2.0"; id=1; method="initialize"; params=@{ rootUri=$null; capabilities=@{} } } | ConvertTo-Json -Depth 6 -Compress)
    $initResp = Read-UntilId 1
    Assert-True ($initResp.result.serverInfo.name -eq "clef-lsp-selfhost") "T3.1: clef-lsp initialized ($($initResp.result.serverInfo.version))"
    Send-Lsp (@{ jsonrpc="2.0"; method="initialized"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)

    # 2. didOpen (cold check — 14 functions)
    $doc0 = Make-LspDoc 10 5 0 $false
    [System.IO.File]::WriteAllText($lspFile, $doc0)
    Send-Lsp (@{ jsonrpc="2.0"; method="textDocument/didOpen"; params=@{ textDocument=@{ uri=$lspUri; languageId="clef"; version=1; text=$doc0 } } } | ConvertTo-Json -Depth 6 -Compress)
    $mOpen = Read-UntilMethod "clef/workspaceUpdated"
    $upd0 = $mOpen[-1].params
    $diag0 = ($mOpen | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    Assert-True ($diag0.diagnostics.Count -eq 0) "T3.2: Initial valid file has 0 diagnostics"
    Assert-True ($upd0.incCacheHits -eq 0 -and $upd0.incCacheMisses -ge 14) "T3.2: Cold didOpen populates cache (hits=$($upd0.incCacheHits), misses=$($upd0.incCacheMisses))"

    # 3. Query clef/obligations -> verify real loBound/hiBound/hasBounds!
    Send-Lsp (@{ jsonrpc="2.0"; id=2; method="clef/obligations"; params=@{ uri=$lspUri; revision=$upd0.revision } } | ConvertTo-Json -Depth 5 -Compress)
    $obResp = Read-UntilId 2
    $boundedItems = @($obResp.result.items | Where-Object { $_.hasBounds -eq $true -and ($_.loBound -eq 2 -or $_.hiBound -eq 2) })
    Assert-True ($boundedItems.Count -ge 1) "T3.3: clef/obligations emits real loBound/hiBound/hasBounds=true (bounded count=$($boundedItems.Count))"

    # 4. Edit ONLY targetFn body (valid edit) -> verify O(1) incremental cache hits & < 50ms latency!
    $doc1 = Make-LspDoc 10 5 4 $false
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Send-Lsp (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$lspUri; version=2 }; contentChanges=@(@{ text=$doc1 }) } } | ConvertTo-Json -Depth 6 -Compress)
    $mEdit1 = Read-UntilMethod "clef/workspaceUpdated"
    $sw.Stop()
    $upd1 = $mEdit1[-1].params
    $diag1 = ($mEdit1 | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    Assert-True ($diag1.diagnostics.Count -eq 0) "T3.4: Body-only edit has 0 diagnostics"
    Assert-True ($upd1.incCacheHits -ge 13 -and $upd1.incCacheMisses -eq 1) "T3.4: Body-only edit re-checks ONLY 1 fn & hits cache for >=13 unchanged fns (hits=$($upd1.incCacheHits), misses=$($upd1.incCacheMisses), $($sw.ElapsedMilliseconds)ms)"
    Assert-True ($sw.ElapsedMilliseconds -lt 100) "T3.4: Body-only incremental LSP edit latency < 100ms ($($sw.ElapsedMilliseconds)ms)"

    # 5. Inject contract error into targetFn -> verify CCS8482/CCS8483 reported immediately while unchanged fns hit cache!
    $doc2 = Make-LspDoc 10 5 4 $true
    Send-Lsp (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$lspUri; version=3 }; contentChanges=@(@{ text=$doc2 }) } } | ConvertTo-Json -Depth 6 -Compress)
    $mEdit2 = Read-UntilMethod "clef/workspaceUpdated"
    $upd2 = $mEdit2[-1].params
    $diag2 = ($mEdit2 | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    Assert-True ($diag2.diagnostics.Count -ge 1 -and ($diag2.diagnostics[0].code -eq "CCS8482" -or $diag2.diagnostics[0].code -eq "CCS8483")) "T3.5: Refuted edit emits exact contract diagnostic ($($diag2.diagnostics[0].code))"
    Assert-True ($upd2.incCacheHits -ge 13 -and $upd2.incCacheMisses -eq 1) "T3.5: Refuted edit still reuses >=13 unchanged fns (hits=$($upd2.incCacheHits), misses=$($upd2.incCacheMisses))"

    # 6. PremiseBreak = 0: tighten callee precondition (5 -> 20) -> caller MUST invalidate & fail!
    $doc3 = Make-LspDoc 10 20 4 $false
    Send-Lsp (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$lspUri; version=4 }; contentChanges=@(@{ text=$doc3 }) } } | ConvertTo-Json -Depth 6 -Compress)
    $mEdit3 = Read-UntilMethod "clef/workspaceUpdated"
    $upd3 = $mEdit3[-1].params
    $diag3 = ($mEdit3 | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    Assert-True ($diag3.diagnostics.Count -ge 1 -and ($diag3.diagnostics[0].code -eq "CCS8482" -or $diag3.diagnostics[0].code -eq "CCS8483")) "T3.6: PremiseBreak=0: tightening callee require invalidates caller & catches broken call ($($diag3.diagnostics[0].code))"
    Assert-True ($upd3.incCacheHits -ge 11) "T3.6: Unrelated helper fns still hit cache on callee interface edit (hits=$($upd3.incCacheHits), misses=$($upd3.incCacheMisses))"

    # 7. Module literal constant edit (`MAX_LIM = 10 -> 20`) -> limUser MUST invalidate & fail!
    $doc4 = Make-LspDoc 20 5 4 $false
    Send-Lsp (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$lspUri; version=5 }; contentChanges=@(@{ text=$doc4 }) } } | ConvertTo-Json -Depth 6 -Compress)
    $mEdit4 = Read-UntilMethod "clef/workspaceUpdated"
    $upd4 = $mEdit4[-1].params
    $diag4 = ($mEdit4 | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    Assert-True ($diag4.diagnostics.Count -ge 1 -and ($diag4.diagnostics[0].code -eq "CCS8482" -or $diag4.diagnostics[0].code -eq "CCS8483")) "T3.7: Editing literal MAX_LIM invalidates limUser & catches broken ensure ($($diag4.diagnostics[0].code))"

    # 8. EditorRevision -32801 stale generation rejection!
    Send-Lsp (@{ jsonrpc="2.0"; id=9; method="clef/obligations"; params=@{ uri=$lspUri; revision=1 } } | ConvertTo-Json -Depth 5 -Compress)
    $staleResp = Read-UntilId 9
    Assert-True ($null -ne $staleResp.error -and [int]$staleResp.error.code -eq -32801) "T3.8: Stale revision query rejected with JSON-RPC -32801 ContentModified (code=$($staleResp.error.code))"

    # 9. Cooperative didChange burst coalescing (3 rapid frames written atomically -> coalesced to latest rev!)
    $docBurst1 = Make-LspDoc 10 5 10 $false
    $docBurst2 = Make-LspDoc 10 5 12 $false
    $docBurst3 = Make-LspDoc 10 5 14 $false
    $f1 = Encode-LspFrame (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$lspUri; version=6 }; contentChanges=@(@{ text=$docBurst1 }) } } | ConvertTo-Json -Depth 6 -Compress)
    $f2 = Encode-LspFrame (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$lspUri; version=7 }; contentChanges=@(@{ text=$docBurst2 }) } } | ConvertTo-Json -Depth 6 -Compress)
    $f3 = Encode-LspFrame (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$lspUri; version=8 }; contentChanges=@(@{ text=$docBurst3 }) } } | ConvertTo-Json -Depth 6 -Compress)
    $burst = New-Object byte[] ($f1.Length + $f2.Length + $f3.Length)
    [Array]::Copy($f1, 0, $burst, 0, $f1.Length)
    [Array]::Copy($f2, 0, $burst, $f1.Length, $f2.Length)
    [Array]::Copy($f3, 0, $burst, $f1.Length + $f2.Length, $f3.Length)
    $revBeforeBurst = [int]$upd4.revision
    $stdin.Write($burst, 0, $burst.Length)
    $stdin.Flush()
    $mBurst = Read-UntilMethod "clef/workspaceUpdated"
    $updBurst = $mBurst[-1].params
    Assert-True ([int]$updBurst.revision -eq ($revBeforeBurst + 3)) "T3.9: 3-frame atomic didChange burst coalesced directly to revision $($revBeforeBurst + 3) (got $($updBurst.revision))"

    # Shutdown cleanly
    Send-Lsp (@{ jsonrpc="2.0"; id=99; method="shutdown"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)
    $null = Read-UntilId 99
    Send-Lsp (@{ jsonrpc="2.0"; method="exit"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)
    $proc.WaitForExit(3000) | Out-Null
    Assert-True ($proc.ExitCode -eq 0) "T3.10: clef-lsp clean shutdown exitCode=0"
} finally {
    if ($proc -and -not $proc.HasExited) { $proc.Kill() }
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`nR2G Summary: $passed passed, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
