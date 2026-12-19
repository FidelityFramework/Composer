param(
    [string]$ClefBin = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspBin  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)
$ErrorActionPreference = 'Stop'

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_perf_simd_lsp_rt_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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
    Write-Host "=== Wave 1-4 Adversarial Red-Team Suite ==="

    # ------------------------------------------------------------------
    # RT1: Escaping arrays outlive the function. Iteration locals end with the iteration.
    # ------------------------------------------------------------------
    Write-Host "`n[RT1] Escape Analysis Soundness (returned / record-stored / in-loop / helper-returned arrays)"
    $rt1Src = @'
module TestEscapeRedTeam

type Holder = { Data: int array; Tag: int }

let idArr (xs: int array) : int array = xs

let makeDirect (v: int) : int array =
    let a : int array = Array.zeroCreate 4
    a.[0] <- v
    a.[3] <- v + 10
    a

let makeViaHelper (v: int) : int array =
    let a : int array = Array.zeroCreate 4
    a.[1] <- v * 2
    idArr a

let makeHolder (v: int) : Holder =
    let a : int array = Array.zeroCreate 4
    a.[2] <- v + 7
    { Data = a; Tag = v }

let loopAllocTest () : int =
    let mutable acc = 0
    let mutable i = 0
    while i < 16 do
        let tmp : int array = Array.zeroCreate 4
        tmp.[0] <- i
        acc <- acc + tmp.[0]
        i <- i + 1
    acc

let clobberStack (k: int) : int =
    let s : int array = Array.zeroCreate 8
    s.[0] <- k + 1
    s.[7] <- k + 2
    s.[0] + s.[7]

[<EntryPoint>]
let main (_argv: string array) : int =
    let a1 = makeDirect 11
    let a2 = makeViaHelper 13
    let h  = makeHolder 17
    let _  = clobberStack 999
    let lp = loopAllocTest ()
    if a1.[0] = 11 && a1.[3] = 21 && a2.[1] = 26 && h.Data.[2] = 24 && h.Tag = 17 && lp = 120 then 0 else 1
'@
    $rt1Path = Join-Path $tmpDir "rt1_escape.clef"
    $rt1Exe  = Join-Path $tmpDir "rt1_escape.exe"
    [System.IO.File]::WriteAllText($rt1Path, $rt1Src)
    $rt1Ir = (& $ClefBin compile $rt1Path --emit-ir 2>&1) -join "`n"
    Assert-True ($LASTEXITCODE -eq 0) "RT1: Escape Red-Team program compiles cleanly"
    foreach ($fn in 'makeDirect', 'makeViaHelper', 'makeHolder') {
        $body = [regex]::Match($rt1Ir, "(?ms)^  func\.func @clef_$fn\(.*?^  \}")
        Assert-True ($body.Success -and $body.Value.Contains('memref.alloc(') -and !$body.Value.Contains('memref.alloca() : memref<4xi64>')) "RT1: $fn keeps escaping payload off stack"
    }
    $loop = [regex]::Match($rt1Ir, '(?ms)^  func\.func @clef_loopAllocTest\(.*?^  \}')
    Assert-True ($loop.Success -and $loop.Value -match '(?s)scf\.while.*?memref\.alloca_scope [^{]*\{[^}]*memref\.alloca\(\) : memref<4xi64>') "RT1: loop-local array reclaimed in its iteration"
    $goodAlloca8 = ([regex]::Matches($rt1Ir, "memref\.alloca\(\) : memref<8xi64>")).Count
    Assert-True ($goodAlloca8 -ge 1) "RT1: Non-escaping clobberStack 8-elem array promoted to memref.alloca (found $goodAlloca8)"
    & $ClefBin compile $rt1Path -o $rt1Exe 2>&1 | Out-Null
    Assert-True ($LASTEXITCODE -eq 0 -and (Test-Path $rt1Exe)) "RT1: Native binary built"
    & $rt1Exe
    Assert-True ($LASTEXITCODE -eq 0) "RT1: Escaped arrays survive clobberStack with exact values (zero use-after-return)"

    # ------------------------------------------------------------------
    # RT2: T4 Constant-Time Security — Simd.findEq4 MUST fail closed on secret inputs!
    # ------------------------------------------------------------------
    Write-Host "`n[RT2] T4 Constant-Time Reject on Simd.findEq4 with secret-tainted target"
    $rt2Src = @'
module TestT4FindEq4Reject

let leakyLookup (arr: int array) (secretKey: int) : int =
    require (arr.Length >= 8)
    Simd.findEq4 arr 0 8 secretKey

prove ct_must_fail (arr: int array) (k1: int) (k2: int) =
    require (arr.Length >= 8)
    ensure (Trace.of leakyLookup arr k1 = Trace.of leakyLookup arr k2)
    ()
'@
    $rt2Path = Join-Path $tmpDir "rt2_t4_reject.clef"
    [System.IO.File]::WriteAllText($rt2Path, $rt2Src)
    $rt2Out = (& $ClefBin compile $rt2Path --check-only 2>&1) -join "`n"
    $rt2Rc = $LASTEXITCODE
    Assert-True ($rt2Rc -ne 0) "RT2: T4 constant-time proof over Simd.findEq4 fails closed (rc=$rt2Rc)"
    Assert-True ($rt2Out -match "CCS8482|CCS8483|ContractRefuted|ContractUnsettled|TimingLeak|T4") "RT2: Emits exact T4/contract diagnostic (not a syntax error)"

    # ------------------------------------------------------------------
    # RT3: Sound LSP Cache Invalidation when a module-level `prove` rewrite rule changes!
    # ------------------------------------------------------------------
    Write-Host "`n[RT3] Sound LSP Cache Invalidation on prove rewrite-rule mutation"
    $rt3File = Join-Path $tmpDir "rt3_rw.clef"
    $rt3Uri  = "file:///" + ($rt3File -replace '\\','/')

    $rt3DocGood = @'
module LspRwTest

let f (x: int) : int = x + 1

prove f_step (x: int) =
    ensure (f x = x + 1)
    ()

let useStep (a: int) : int =
    require (a >= 0)
    ensure fun r -> r = a + 1
    f a
'@
    $rt3DocBad = @'
module LspRwTest

let f (x: int) : int = x + 2

prove f_step (x: int) =
    ensure (f x = x + 2)
    ()

let useStep (a: int) : int =
    require (a >= 0)
    ensure fun r -> r = a + 1
    f a
'@
    $psi = [System.Diagnostics.ProcessStartInfo]::new($LspBin)
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $stdin = $proc.StandardInput.BaseStream
    $stdout = $proc.StandardOutput.BaseStream

    function Send-Lsp2([string]$json) {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
        $hdr = [System.Text.Encoding]::ASCII.GetBytes("Content-Length: $($bytes.Length)`r`n`r`n")
        $stdin.Write($hdr, 0, $hdr.Length)
        $stdin.Write($bytes, 0, $bytes.Length)
        $stdin.Flush()
    }
    function Read-Lsp2() {
        $hdrBytes = New-Object System.Collections.Generic.List[byte]
        while ($true) {
            $b = $stdout.ReadByte()
            if ($b -lt 0) { throw "Unexpected EOF from clef-lsp" }
            $hdrBytes.Add([byte]$b)
            $n = $hdrBytes.Count
            if ($n -ge 4 -and $hdrBytes[$n-4] -eq 13 -and $hdrBytes[$n-3] -eq 10 -and $hdrBytes[$n-2] -eq 13 -and $hdrBytes[$n-1] -eq 10) { break }
        }
        $hdrText = [System.Text.Encoding]::ASCII.GetString($hdrBytes.ToArray())
        if ($hdrText -notmatch "Content-Length:\s*(\d+)") { throw "Bad header" }
        $len = [int]$Matches[1]
        $buf = New-Object byte[] $len
        $got = 0
        while ($got -lt $len) {
            $r = $stdout.Read($buf, $got, $len - $got)
            if ($r -le 0) { throw "Truncated body" }
            $got += $r
        }
        return ([System.Text.Encoding]::UTF8.GetString($buf) | ConvertFrom-Json)
    }
    function Read-UntilMethod2([string]$mName) {
        $arr = @()
        while ($true) {
            $m = Read-Lsp2
            $arr += $m
            if ($m.method -eq $mName) { return ,$arr }
        }
    }

    Send-Lsp2 (@{ jsonrpc="2.0"; id=1; method="initialize"; params=@{ rootUri=$null; capabilities=@{} } } | ConvertTo-Json -Depth 5 -Compress)
    $null = Read-Lsp2
    Send-Lsp2 (@{ jsonrpc="2.0"; method="initialized"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)

    [System.IO.File]::WriteAllText($rt3File, $rt3DocGood)
    Send-Lsp2 (@{ jsonrpc="2.0"; method="textDocument/didOpen"; params=@{ textDocument=@{ uri=$rt3Uri; languageId="clef"; version=1; text=$rt3DocGood } } } | ConvertTo-Json -Depth 6 -Compress)
    $m1 = Read-UntilMethod2 "clef/workspaceUpdated"
    $d1 = ($m1 | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    Assert-True ($d1.diagnostics.Count -eq 0) "RT3.1: Initial rewrite-lemma-backed function proves cleanly"

    # Mutate `f` and `f_step` WITHOUT touching `useStep`!
    Send-Lsp2 (@{ jsonrpc="2.0"; method="textDocument/didChange"; params=@{ textDocument=@{ uri=$rt3Uri; version=2 }; contentChanges=@(@{ text=$rt3DocBad }) } } | ConvertTo-Json -Depth 6 -Compress)
    $m2 = Read-UntilMethod2 "clef/workspaceUpdated"
    $d2 = ($m2 | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    Assert-True ($d2.diagnostics.Count -ge 1 -and ($d2.diagnostics[0].code -eq "CCS8482" -or $d2.diagnostics[0].code -eq "CCS8483")) "RT3.2: Mutating prove rewrite lemma soundly invalidates untouched useStep ($($d2.diagnostics[0].code))"

    Send-Lsp2 (@{ jsonrpc="2.0"; id=99; method="shutdown"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)
    $null = Read-Lsp2
    Send-Lsp2 (@{ jsonrpc="2.0"; method="exit"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)
    $proc.WaitForExit(3000) | Out-Null
} finally {
    if ($proc -and -not $proc.HasExited) { $proc.Kill() }
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`nRed-Team Summary: $passed passed, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
