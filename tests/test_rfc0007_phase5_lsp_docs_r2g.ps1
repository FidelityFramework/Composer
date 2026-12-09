param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$LspExe  = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $ClefExe)) { throw "ClefExe not found: $ClefExe" }
if (-not (Test-Path $LspExe))  { throw "LspExe not found: $LspExe" }

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_rfc0007_p5_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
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

$sampleDoc = @'
module LayoutDemo

type AbiKind =
    | Void = 0
    | I32 = 1
    | I64 = 2

[<Struct>] type ModId = { Raw: int } invariant (1 <= Raw && Raw <= 4095)
[<Struct>] type Arity = { Raw: int } invariant (0 <= Raw && Raw <= 255)

[<Struct; StructLayout(LayoutKind.BitPacked)>]
type FnMeta = {
    AbiRet    : AbiKind
    Owner     : ModId
    IsGeneric : bool
    Arity     : Arity
}

[<Struct; StructLayout(Alignment = AlignmentKind.CacheLine)>]
type FnTable = {
    NameHash : View<int>
    DeclNode : View<int>
    Flags    : View<int>
    Meta     : View<FnMeta>
    BindPose : ReadOnlyView<int>
} invariant (
    DeclNode.Length = NameHash.Length && Flags.Length = NameHash.Length && Meta.Length = NameHash.Length && BindPose.Length = NameHash.Length &&
    View.disjoint NameHash DeclNode && View.disjoint NameHash Flags && View.disjoint NameHash Meta && View.disjoint NameHash BindPose &&
    View.disjoint DeclNode Flags && View.disjoint DeclNode Meta && View.disjoint DeclNode BindPose &&
    View.disjoint Flags Meta && View.disjoint Flags BindPose && View.disjoint Meta BindPose
)

[<Struct>]
type SharedTable = {
    A : View<int>
    B : View<int>
} invariant (B.Length = A.Length)

[<Struct>]
type Packet = {
    Header  : View<int>
    Payload : View<int>
}

let dummy (m: FnMeta) : int = m.Owner.Raw
'@

$sampleFile = Join-Path $tmpDir "LayoutDemo.clef"
[System.IO.File]::WriteAllText($sampleFile, $sampleDoc, (New-Object System.Text.UTF8Encoding($false)))
$sampleUri = "file:///" + ($sampleFile -replace '\\', '/')

$proc = $null
try {
    Write-Host "=== RFC 0007 Phase 5: Zero-Cost Design-Time Layout Projection (LSP, Dossier, SourceDocs) ==="

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $LspExe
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
        return ([System.Text.Encoding]::UTF8.GetString($buf) | ConvertFrom-Json)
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
        while ($true) {
            $m = Read-LspMessage
            if ($null -ne $m.id -and [int]$m.id -eq $idVal) { return $m }
        }
    }

    Send-Lsp (@{ jsonrpc="2.0"; id=1; method="initialize"; params=@{ rootUri=$null; capabilities=@{} } } | ConvertTo-Json -Depth 6 -Compress)
    $null = Read-UntilId 1
    Send-Lsp (@{ jsonrpc="2.0"; method="initialized"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)

    Send-Lsp (@{ jsonrpc="2.0"; method="textDocument/didOpen"; params=@{ textDocument=@{ uri=$sampleUri; languageId="clef"; version=1; text=$sampleDoc } } } | ConvertTo-Json -Depth 6 -Compress)
    $mOpen = Read-UntilMethod "clef/workspaceUpdated"
    $diag0 = ($mOpen | Where-Object { $_.method -eq "textDocument/publishDiagnostics" })[-1].params
    Assert-True ($diag0.diagnostics.Count -eq 0) "P5_00: LayoutDemo.clef opens with 0 diagnostics"

    # Find exact 0-based line numbers for each type
    $lines = $sampleDoc -split "`r?`n"
    function Find-Line([string]$pat) {
        for ($i = 0; $i -lt $lines.Length; $i++) { if ($lines[$i] -match $pat) { return $i } }
        return -1
    }
    $lnFnMeta = Find-Line "^type FnMeta\b"
    $lnFnTable = Find-Line "^type FnTable\b"
    $lnShared = Find-Line "^type SharedTable\b"
    $lnPacket = Find-Line "^type Packet\b"

    # P5-01: Hover on BitPacked FnMeta
    Send-Lsp (@{ jsonrpc="2.0"; id=10; method="textDocument/hover"; params=@{ textDocument=@{ uri=$sampleUri }; position=@{ line=$lnFnMeta; character=6 } } } | ConvertTo-Json -Depth 6 -Compress)
    $hMeta = (Read-UntilId 10).result.contents.value
    Assert-True ($hMeta -match "Settled Layout: BitPacked" -and $hMeta -match "23/32 bits" -and $hMeta -match "ZeroInhabited: no" -and $hMeta -match "FPGA i23" -and $hMeta -match "biased \+1") "P5_01: Hover on FnMeta projects BitPacked 23/32b, ZeroInhabited: no, FPGA i23, and per-field bit ranges/bias"

    # P5-02: Hover on Tier-2 FnTable
    Send-Lsp (@{ jsonrpc="2.0"; id=11; method="textDocument/hover"; params=@{ textDocument=@{ uri=$sampleUri }; position=@{ line=$lnFnTable; character=6 } } } | ConvertTo-Json -Depth 6 -Compress)
    $hTbl = (Read-UntilId 11).result.contents.value
    Assert-True ($hTbl -match "Settled Layout: StructOfArrays \(inferred, disjoint\)" -and $hTbl -match "5 columns, shared length \(6 words vs 10\)" -and $hTbl -match "CacheLine-aligned") "P5_02: Hover on FnTable projects Tier-2 StructOfArrays (disjoint), 6 words vs 10, CacheLine-aligned"

    # P5-03: Hover on Tier-1 SharedTable
    Send-Lsp (@{ jsonrpc="2.0"; id=12; method="textDocument/hover"; params=@{ textDocument=@{ uri=$sampleUri }; position=@{ line=$lnShared; character=6 } } } | ConvertTo-Json -Depth 6 -Compress)
    $hShared = (Read-UntilId 12).result.contents.value
    Assert-True ($hShared -match "Settled Layout: StructOfArrays \(inferred, shared length\)" -and $hShared -match "2 columns, shared length \(3 words vs 4\)") "P5_03: Hover on SharedTable projects Tier-1 StructOfArrays (shared length)"

    # P5-04: Hover on ordinary view struct Packet -> strictly neutral Sequential Views
    Send-Lsp (@{ jsonrpc="2.0"; id=13; method="textDocument/hover"; params=@{ textDocument=@{ uri=$sampleUri }; position=@{ line=$lnPacket; character=6 } } } | ConvertTo-Json -Depth 6 -Compress)
    $hPkt = (Read-UntilId 13).result.contents.value
    Assert-True ($hPkt -match "Settled Layout: Sequential Views" -and $hPkt -notmatch "missed|warning|consider|optimize") "P5_04: Hover on Packet projects strictly neutral 'Settled Layout: Sequential Views'"

    # P5-05: InlayHint on BitPacked FnMeta
    Send-Lsp (@{ jsonrpc="2.0"; id=14; method="textDocument/inlayHint"; params=@{ textDocument=@{ uri=$sampleUri } } } | ConvertTo-Json -Depth 6 -Compress)
    $inlayJson = ((Read-UntilId 14).result | ConvertTo-Json -Depth 5 -Compress)
    Assert-True ($inlayJson -match "BitPacked 23/32b") "P5_05: InlayHint projects [BitPacked 23/32b] on FnMeta"

    # P5-06: CodeLens on Tier-2 FnTable and Tier-1 SharedTable
    Send-Lsp (@{ jsonrpc="2.0"; id=15; method="textDocument/codeLens"; params=@{ textDocument=@{ uri=$sampleUri } } } | ConvertTo-Json -Depth 6 -Compress)
    $lensJson = ((Read-UntilId 15).result | ConvertTo-Json -Depth 5 -Compress)
    Assert-True ($lensJson -match "StructOfArrays \(inferred, disjoint\)" -and $lensJson -match "StructOfArrays \(inferred, shared length\)") "P5_06: CodeLens projects Tier-2 and Tier-1 StructOfArrays titles"

    Send-Lsp (@{ jsonrpc="2.0"; id=99; method="shutdown"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)
    $null = Read-UntilId 99
    Send-Lsp (@{ jsonrpc="2.0"; method="exit"; params=@{} } | ConvertTo-Json -Depth 4 -Compress)
    $proc.WaitForExit(3000) | Out-Null

    # P5-07: clef doc --emit-json & --llms emit settled layout projections
    $docJsonPath = Join-Path $tmpDir "doc.json"
    $llmsPath = Join-Path $tmpDir "llms.md"
    & $ClefExe doc $sampleFile --emit-json $docJsonPath --llms $llmsPath --no-cache 2>&1 | Out-Null
    $docTxt = if (Test-Path $docJsonPath) { [System.IO.File]::ReadAllText($docJsonPath) } else { "" }
    $llmsTxt = if (Test-Path $llmsPath) { [System.IO.File]::ReadAllText($llmsPath) } else { "" }
    Assert-True ($docTxt -match '"FnMeta"' -and $docTxt -match 'BitPacked' -and $docTxt -match 'StructOfArrays' -and $docTxt -match 'Sequential Views') "P5_07: clef doc JSON projects settled layouts for FnMeta, FnTable, SharedTable, Packet"
    Assert-True ($llmsTxt -match 'FnMeta' -and $llmsTxt -match 'BitPacked' -and $llmsTxt -match 'StructOfArrays') "P5_08: clef doc --llms projects settled layout summary"

    # P5-09: clef compile --emit-dossier emits layouts & invalidates CallableInterfaceDigest when layout changes!
    $dos1Path = Join-Path $tmpDir "dos1.json"
    $dos2Path = Join-Path $tmpDir "dos2.json"
    $sample2File = Join-Path $tmpDir "LayoutDemo2.clef"
    $sampleDoc2 = $sampleDoc -replace 'LayoutKind\.BitPacked', 'LayoutKind.Sequential'
    [System.IO.File]::WriteAllText($sample2File, $sampleDoc2, (New-Object System.Text.UTF8Encoding($false)))
    & $ClefExe compile $sampleFile --check-only --emit-dossier $dos1Path --no-cache 2>&1 | Out-Null
    & $ClefExe compile $sample2File --check-only --emit-dossier $dos2Path --no-cache 2>&1 | Out-Null
    $dos1 = if (Test-Path $dos1Path) { [System.IO.File]::ReadAllText($dos1Path) | ConvertFrom-Json } else { $null }
    $dos2 = if (Test-Path $dos2Path) { [System.IO.File]::ReadAllText($dos2Path) | ConvertFrom-Json } else { $null }
    Assert-True ($null -ne $dos1 -and $null -ne $dos1.layouts -and $dos1.layouts.Count -ge 4) "P5_09: Dossier JSON emits settled layouts array (count=$($dos1.layouts.Count))"
    Assert-True ($null -ne $dos1 -and $null -ne $dos2 -and $dos1.package.callableInterfaceDigest -ne $dos2.package.callableInterfaceDigest) "P5_10: Changing BitPacked -> Sequential invalidates CallableInterfaceDigest ($($dos1.package.callableInterfaceDigest) vs $($dos2.package.callableInterfaceDigest))"
} finally {
    if ($proc -and -not $proc.HasExited) { $proc.Kill() }
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "Phase 5 Summary: $passed passed, $failed failed"
if ($failed -ne 0) { exit 1 }
