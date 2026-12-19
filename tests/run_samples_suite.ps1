[CmdletBinding()]
param(
    [string]$ClefExe = (Join-Path (Split-Path $PSScriptRoot -Parent) '.artifacts\clef.exe'),
    [string]$SamplesRoot = (Join-Path (Split-Path $PSScriptRoot -Parent) 'samples')
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $ClefExe)) {
    Write-Error "clef executable not found at: $ClefExe"
    exit 2
}
if (-not (Test-Path -LiteralPath $SamplesRoot)) {
    Write-Error "samples directory not found at: $SamplesRoot"
    exit 2
}

$resolvedRoot = (Resolve-Path -LiteralPath $SamplesRoot).Path
$fidprojs = Get-ChildItem -Path $resolvedRoot -Recurse -Filter '*.fidproj' | Sort-Object FullName

$acceptTotal = 0
$acceptPass = 0
$rejectTotal = 0
$rejectPass = 0
$failures = New-Object System.Collections.Generic.List[string]

$semanticCodePattern = 'CCS(8706|8710|8020|8021|8022|8040|8482|8483|8486|0001)'

foreach ($fp in $fidprojs) {
    $rel = $fp.FullName.Substring($resolvedRoot.Length + 1)
    $isReject = ($rel -match '(^|[\\/])reject([\\/]|$)')

    $outLines = & $ClefExe compile $fp.FullName --check-only 2>&1
    $exitCode = $LASTEXITCODE
    $outText = ($outLines | ForEach-Object { $_.ToString() }) -join ' | '

    if ($isReject) {
        $rejectTotal++
        if ($exitCode -ne 0 -and $outText -match $semanticCodePattern) {
            $rejectPass++
        } else {
            $failures.Add("FAIL [REJECT] exit=$exitCode $rel :: $outText")
        }
    } else {
        $acceptTotal++
        if ($exitCode -eq 0) {
            $acceptPass++
        } else {
            $failures.Add("FAIL [ACCEPT] exit=$exitCode $rel :: $outText")
        }
    }
}

$nativeSamples = @(
    'console\FidelityHelloWorld\01_HelloWorldDirect\HelloWorld.fidproj',
    'console\FidelityHelloWorld\02_HelloWorldSaturated\HelloWorld.fidproj',
    'console\FidelityHelloWorld\05_AddNumbers\AddNumbers.fidproj',
    'console\FidelityHelloWorld\07_BitsTest\BitsTest.fidproj',
    'console\FidelityHelloWorld\08_Option\Option.fidproj',
    'console\FidelityHelloWorld\09_Result\Result.fidproj',
    'console\FidelityHelloWorld\10_Records\Records.fidproj',
    'console\FidelityHelloWorld\13_Recursion\RecursionSimple.fidproj',
    'console\FidelityHelloWorld\20_ArraySurface\ArraySurface.fidproj',
    'console\FidelityHelloWorld\20_BasicRegion\BasicRegion.fidproj',
    'console\FidelityHelloWorld\21_RegionPassing\RegionPassing.fidproj',
    'console\FidelityHelloWorld\23_RecordSurface\RecordSurface.fidproj'
)

$nativeTotal = $nativeSamples.Count
$nativePass = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_samples_native_" + [System.Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    foreach ($rel in $nativeSamples) {
        $fpPath = Join-Path $resolvedRoot $rel
        $exeName = ($rel -replace '[\\/:\.]', '_') + '.exe'
        $exePath = Join-Path $tmpDir $exeName

        $cOut = (& $ClefExe compile $fpPath -o $exePath 2>&1 | ForEach-Object { $_.ToString() }) -join ' | '
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exePath)) {
            $failures.Add("FAIL [NATIVE_COMPILE] exit=$LASTEXITCODE $rel :: $cOut")
            continue
        }

        $rOut = (& $exePath 2>&1 | ForEach-Object { $_.ToString() }) -join ' | '
        if ($LASTEXITCODE -eq 0) {
            $nativePass++
        } else {
            $failures.Add("FAIL [NATIVE_EXEC] exit=$LASTEXITCODE $rel :: $rOut")
        }
    }
} finally {
    if (Test-Path -LiteralPath $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

foreach ($f in $failures) {
    Write-Host $f
}

Write-Host "accept=$acceptPass/$acceptTotal, reject=$rejectPass/$rejectTotal, native_exec=$nativePass/$nativeTotal"

if ($acceptPass -eq $acceptTotal -and $rejectPass -eq $rejectTotal -and $nativePass -eq $nativeTotal -and $failures.Count -eq 0) {
    exit 0
} else {
    exit 1
}
