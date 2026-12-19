[CmdletBinding()]
param(
    [string]$MlirPath = (Join-Path $PSScriptRoot 'clef.mlir.gz'),
    [string]$OutExe = (Join-Path (Split-Path -Parent $PSScriptRoot) '.artifacts\clef.exe'),
    [string]$LlvmDir = $env:LLVM_DIR,
    [string]$MlirDir = $env:MLIR_DIR,
    [string]$WinSdkLibDir = $env:WIN_SDK_LIB_DIR,
    [ValidateRange(0, 3)]
    [int]$OptLevel = 0,
    [string]$Cpu = 'x86-64-v3',
    [string]$Triple = 'x86_64-pc-windows-msvc',
    [switch]$SkipHashCheck,
    [switch]$Dogfood,
    [switch]$Install,
    [switch]$KeepTemps
)

$ErrorActionPreference = 'Stop'

# If invoked under PowerShell 7 on Linux/macOS, delegate cleanly to compile-mlir.sh
if (-not $IsWindows -and $env:OS -ne 'Windows_NT') {
    $shScript = Join-Path $PSScriptRoot 'compile-mlir.sh'
    $shArgs = @($shScript, '--mlir', $MlirPath, '-o', $OutExe, '-O', "$OptLevel", '--cpu', $Cpu)
    if ($LlvmDir) { $shArgs += @('--llvm-dir', $LlvmDir) }
    if ($MlirDir) { $shArgs += @('--mlir-dir', $MlirDir) }
    if ($SkipHashCheck) { $shArgs += '--skip-hash-check' }
    if ($Dogfood) { $shArgs += '--dogfood' }
    if ($Install) { $shArgs += '--install' }
    if ($KeepTemps) { $shArgs += '--keep-temps' }
    & bash @shArgs
    exit $LASTEXITCODE
}

function Find-Tool([string]$ToolName, [string]$PreferredDir, [string]$FallbackDir, [string]$ToolchainPrefix) {
    $candidates = New-Object System.Collections.Generic.List[string]
    foreach ($d in @($PreferredDir, $FallbackDir)) {
        if (-not [string]::IsNullOrWhiteSpace($d)) {
            $candidates.Add((Join-Path $d $ToolName))
            $candidates.Add((Join-Path (Join-Path $d 'bin') $ToolName))
        }
    }
    $cmd = Get-Command $ToolName -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { $candidates.Add($cmd.Source) }
    $candidates.Add((Join-Path 'C:\Program Files\LLVM\bin' $ToolName))

    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) { return $c }
    }

    foreach ($root in @($env:COMPOSER_TOOLCHAIN_DIR, (Join-Path $env:LOCALAPPDATA 'Composer\toolchains'), (Join-Path $env:LOCALAPPDATA 'Clef\toolchains'))) {
        if ([string]::IsNullOrWhiteSpace($root) -or -not (Test-Path -LiteralPath $root)) { continue }
        $dirs = Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue |
            Where-Object { -not $ToolchainPrefix -or $_.Name.StartsWith($ToolchainPrefix, [System.StringComparison]::OrdinalIgnoreCase) } |
            Sort-Object Name -Descending
        foreach ($sub in $dirs) {
            $cand = Join-Path (Join-Path $sub.FullName 'bin') $ToolName
            if (Test-Path -LiteralPath $cand) { return $cand }
        }
    }
    return ''
}

function Find-WinSdkLib([string]$SubRel, [string]$ExplicitDir) {
    if (-not [string]::IsNullOrWhiteSpace($ExplicitDir)) {
        $c = Join-Path $ExplicitDir $SubRel
        if (Test-Path -LiteralPath $c) { return $c }
    }
    $kitsRoot = 'C:\Program Files (x86)\Windows Kits\10\Lib'
    if (Test-Path -LiteralPath $kitsRoot) {
        $vers = Get-ChildItem -LiteralPath $kitsRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
        foreach ($v in $vers) {
            $c = Join-Path $v.FullName $SubRel
            if (Test-Path -LiteralPath $c) { return $c }
        }
    }
    return ''
}

function Verify-MlirHash([string]$GzOrMlirPath, [string]$UncompressedMlirPath) {
    $shaFile = Join-Path (Split-Path -Parent $GzOrMlirPath) 'clef.mlir.sha256'
    if (-not (Test-Path -LiteralPath $shaFile)) { return }
    $expected = @{}
    foreach ($line in (Get-Content -LiteralPath $shaFile)) {
        if ($line -match '^([0-9a-fA-F]{64})\s+(.+)$') {
            $expected[$Matches[2].Trim()] = $Matches[1].ToLowerInvariant()
        }
    }
    $leaf = Split-Path -Leaf $GzOrMlirPath
    if ($expected.ContainsKey($leaf)) {
        $actualGz = (Get-FileHash -Algorithm SHA256 -LiteralPath $GzOrMlirPath).Hash.ToLowerInvariant()
        if ($actualGz -ne $expected[$leaf]) {
            throw "SHA-256 mismatch for $leaf! expected=$($expected[$leaf]) actual=$actualGz"
        }
    }
    if ($expected.ContainsKey('clef.mlir')) {
        $actualRaw = (Get-FileHash -Algorithm SHA256 -LiteralPath $UncompressedMlirPath).Hash.ToLowerInvariant()
        if ($actualRaw -ne $expected['clef.mlir']) {
            throw "SHA-256 mismatch for decompressed clef.mlir! expected=$($expected['clef.mlir']) actual=$actualRaw"
        }
        Write-Host "Verified MLIR SHA-256: $($actualRaw.Substring(0, 16))..."
    }
}

function Patch-LlvmIrWindows([string]$InPath, [string]$OutPath, [string]$TargetTriple) {
    # Pass 1: inspect existing Win32 console declarations and @main signature
    $hasGetStdHandle = $false
    $hasSetConsoleOutputCP = $false
    $hasSetConsoleCP = $false
    $hasGetConsoleMode = $false
    $hasSetConsoleMode = $false
    $hasMain = $false
    $mainTakesArgv = $false

    $sr = [System.IO.StreamReader]::new($InPath, [System.Text.Encoding]::ASCII)
    try {
        while ($null -ne ($line = $sr.ReadLine())) {
            if ($line.Length -ge 18 -and $line.StartsWith('de', [System.StringComparison]::Ordinal)) {
                if ($line -eq 'declare i64 @GetStdHandle(i32)' -or $line -eq 'declare i64 @__composer_win_GetStdHandle(i32)') { $hasGetStdHandle = $true }
                elseif ($line -eq 'declare i32 @SetConsoleOutputCP(i32)') { $hasSetConsoleOutputCP = $true }
                elseif ($line -eq 'declare i32 @SetConsoleCP(i32)') { $hasSetConsoleCP = $true }
                elseif ($line -eq 'declare i32 @GetConsoleMode(ptr, ptr)') { $hasGetConsoleMode = $true }
                elseif ($line -eq 'declare i32 @SetConsoleMode(ptr, i32)') { $hasSetConsoleMode = $true }
                elseif ($line.StartsWith('define i32 @main()', [System.StringComparison]::Ordinal)) { $hasMain = $true }
                elseif ($line.StartsWith('define i32 @main(i32', [System.StringComparison]::Ordinal)) { $hasMain = $true; $mainTakesArgv = $true }
            }
        }
    } finally { $sr.Dispose() }

    $llvmCEmitDef = @'
@__clef_llvmc_h = internal global ptr null, align 8
@__clef_llvmc_x86 = internal global i32 0, align 4
@__clef_llvmc_arm = internal global i32 0, align 4
@__lc_empty = private unnamed_addr constant [1 x i8] c"\00"
@__lc_x0 = private unnamed_addr constant [28 x i8] c"LLVMInitializeX86TargetInfo\00"
@__lc_x1 = private unnamed_addr constant [24 x i8] c"LLVMInitializeX86Target\00"
@__lc_x2 = private unnamed_addr constant [26 x i8] c"LLVMInitializeX86TargetMC\00"
@__lc_x3 = private unnamed_addr constant [28 x i8] c"LLVMInitializeX86AsmPrinter\00"
@__lc_x4 = private unnamed_addr constant [27 x i8] c"LLVMInitializeX86AsmParser\00"
@__lc_a0 = private unnamed_addr constant [28 x i8] c"LLVMInitializeARMTargetInfo\00"
@__lc_a1 = private unnamed_addr constant [24 x i8] c"LLVMInitializeARMTarget\00"
@__lc_a2 = private unnamed_addr constant [26 x i8] c"LLVMInitializeARMTargetMC\00"
@__lc_a3 = private unnamed_addr constant [28 x i8] c"LLVMInitializeARMAsmPrinter\00"
@__lc_ctx = private unnamed_addr constant [18 x i8] c"LLVMContextCreate\00"
@__lc_buf = private unnamed_addr constant [41 x i8] c"LLVMCreateMemoryBufferWithContentsOfFile\00"
@__lc_prs = private unnamed_addr constant [21 x i8] c"LLVMParseIRInContext\00"
@__lc_set = private unnamed_addr constant [14 x i8] c"LLVMSetTarget\00"
@__lc_tgt = private unnamed_addr constant [24 x i8] c"LLVMGetTargetFromTriple\00"
@__lc_tm  = private unnamed_addr constant [24 x i8] c"LLVMCreateTargetMachine\00"
@__lc_emt = private unnamed_addr constant [28 x i8] c"LLVMTargetMachineEmitToFile\00"
@__lc_dtm = private unnamed_addr constant [25 x i8] c"LLVMDisposeTargetMachine\00"
@__lc_dmd = private unnamed_addr constant [18 x i8] c"LLVMDisposeModule\00"
@__lc_dct = private unnamed_addr constant [19 x i8] c"LLVMContextDispose\00"
declare ptr @LoadLibraryA(ptr)
declare ptr @GetProcAddress(ptr, ptr)
define internal ptr @__lc_sym(ptr %h, ptr %n) {
  %p = call ptr @GetProcAddress(ptr %h, ptr %n)
  ret ptr %p
}
define i32 @__clef_llvm_emit_obj(i64 %dllI, i64 %llI, i64 %triI, i64 %cpuI, i64 %objI, i32 %isArm) {
entry:
  %dllP = inttoptr i64 %dllI to ptr
  %llP = inttoptr i64 %llI to ptr
  %triP = inttoptr i64 %triI to ptr
  %cpuP = inttoptr i64 %cpuI to ptr
  %objP = inttoptr i64 %objI to ptr
  %h0 = load ptr, ptr @__clef_llvmc_h, align 8
  %needLoad = icmp eq ptr %h0, null
  br i1 %needLoad, label %doLoad, label %haveH
doLoad:
  %hNew = call ptr @LoadLibraryA(ptr %dllP)
  store ptr %hNew, ptr @__clef_llvmc_h, align 8
  br label %haveH
haveH:
  %h = phi ptr [ %h0, %entry ], [ %hNew, %doLoad ]
  %hNull = icmp eq ptr %h, null
  br i1 %hNull, label %failLoad, label %probeChk
probeChk:
  %probe = icmp eq i32 %isArm, 4
  br i1 %probe, label %probeLibrary, label %initChk
probeLibrary:
  %emit = call ptr @__lc_sym(ptr %h, ptr @__lc_emt)
  %missing = icmp eq ptr %emit, null
  br i1 %missing, label %failLoad, label %probeOk
probeOk:
  ret i32 0
failLoad:
  ret i32 10
initChk:
  %wantArm = icmp ne i32 %isArm, 0
  br i1 %wantArm, label %chkArm, label %chkX86
chkX86:
  %ix = load i32, ptr @__clef_llvmc_x86, align 4
  %needX = icmp eq i32 %ix, 0
  br i1 %needX, label %doX86, label %runEmit
doX86:
  %fx0 = call ptr @__lc_sym(ptr %h, ptr @__lc_x0)
  call void %fx0()
  %fx1 = call ptr @__lc_sym(ptr %h, ptr @__lc_x1)
  call void %fx1()
  %fx2 = call ptr @__lc_sym(ptr %h, ptr @__lc_x2)
  call void %fx2()
  %fx3 = call ptr @__lc_sym(ptr %h, ptr @__lc_x3)
  call void %fx3()
  %fx4 = call ptr @__lc_sym(ptr %h, ptr @__lc_x4)
  call void %fx4()
  store i32 1, ptr @__clef_llvmc_x86, align 4
  br label %runEmit
chkArm:
  %ia = load i32, ptr @__clef_llvmc_arm, align 4
  %needA = icmp eq i32 %ia, 0
  br i1 %needA, label %doArm, label %runEmit
doArm:
  %fa0 = call ptr @__lc_sym(ptr %h, ptr @__lc_a0)
  call void %fa0()
  %fa1 = call ptr @__lc_sym(ptr %h, ptr @__lc_a1)
  call void %fa1()
  %fa2 = call ptr @__lc_sym(ptr %h, ptr @__lc_a2)
  call void %fa2()
  %fa3 = call ptr @__lc_sym(ptr %h, ptr @__lc_a3)
  call void %fa3()
  store i32 1, ptr @__clef_llvmc_arm, align 4
  br label %runEmit
runEmit:
  %fCtx = call ptr @__lc_sym(ptr %h, ptr @__lc_ctx)
  %fBuf = call ptr @__lc_sym(ptr %h, ptr @__lc_buf)
  %fPrs = call ptr @__lc_sym(ptr %h, ptr @__lc_prs)
  %fSet = call ptr @__lc_sym(ptr %h, ptr @__lc_set)
  %fTgt = call ptr @__lc_sym(ptr %h, ptr @__lc_tgt)
  %fTm  = call ptr @__lc_sym(ptr %h, ptr @__lc_tm)
  %fEmt = call ptr @__lc_sym(ptr %h, ptr @__lc_emt)
  %fDtm = call ptr @__lc_sym(ptr %h, ptr @__lc_dtm)
  %fDmd = call ptr @__lc_sym(ptr %h, ptr @__lc_dmd)
  %fDct = call ptr @__lc_sym(ptr %h, ptr @__lc_dct)
  %ctx = call ptr %fCtx()
  %pBuf = alloca ptr, align 8
  %pMod = alloca ptr, align 8
  %pTgt = alloca ptr, align 8
  %pErr = alloca ptr, align 8
  store ptr null, ptr %pErr, align 8
  %rc1 = call i32 %fBuf(ptr %llP, ptr %pBuf, ptr %pErr)
  %ok1 = icmp eq i32 %rc1, 0
  br i1 %ok1, label %s2, label %fail1
fail1:
  call void %fDct(ptr %ctx)
  ret i32 11
s2:
  %mb = load ptr, ptr %pBuf, align 8
  %rc2 = call i32 %fPrs(ptr %ctx, ptr %mb, ptr %pMod, ptr %pErr)
  %ok2 = icmp eq i32 %rc2, 0
  br i1 %ok2, label %s3, label %fail2
fail2:
  call void %fDct(ptr %ctx)
  ret i32 12
s3:
  %mod = load ptr, ptr %pMod, align 8
  call void %fSet(ptr %mod, ptr %triP)
  %rc3 = call i32 %fTgt(ptr %triP, ptr %pTgt, ptr %pErr)
  %ok3 = icmp eq i32 %rc3, 0
  br i1 %ok3, label %s4, label %fail3
fail3:
  call void %fDmd(ptr %mod)
  call void %fDct(ptr %ctx)
  ret i32 13
s4:
  %tgt = load ptr, ptr %pTgt, align 8
  %tm = call ptr %fTm(ptr %tgt, ptr %triP, ptr %cpuP, ptr @__lc_empty, i32 0, i32 0, i32 0)
  %tmNull = icmp eq ptr %tm, null
  br i1 %tmNull, label %fail4, label %s5
fail4:
  call void %fDmd(ptr %mod)
  call void %fDct(ptr %ctx)
  ret i32 14
s5:
  %rc5 = call i32 %fEmt(ptr %tm, ptr %mod, ptr %objP, i32 1, ptr %pErr)
  call void %fDtm(ptr %tm)
  call void %fDmd(ptr %mod)
  call void %fDct(ptr %ctx)
  ret i32 %rc5
}
'@

    $argvDef64 = @'
define { ptr, ptr, i64, [1 x i64], [1 x i64] } @__phg_c_argv_at(i64 %argvAddr, i64 %idx) {
entry:
  %argvPtr = inttoptr i64 %argvAddr to ptr
  %slot = getelementptr ptr, ptr %argvPtr, i64 %idx
  %cstr = load ptr, ptr %slot, align 8
  %isNull = icmp eq ptr %cstr, null
  br i1 %isNull, label %empty, label %scan
empty:
  %e0 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } poison, ptr null, 0
  %e1 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %e0, ptr null, 1
  %e2 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %e1, i64 0, 2
  %e3 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %e2, i64 0, 3, 0
  %e4 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %e3, i64 1, 4, 0
  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } %e4
scan:
  %len = phi i64 [ 0, %entry ], [ %lenNext, %scanCont ]
  %cp = getelementptr i8, ptr %cstr, i64 %len
  %ch = load i8, ptr %cp, align 1
  %done = icmp eq i8 %ch, 0
  br i1 %done, label %retBlk, label %scanCont
scanCont:
  %lenNext = add i64 %len, 1
  br label %scan
retBlk:
  %s0 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } poison, ptr %cstr, 0
  %s1 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s0, ptr %cstr, 1
  %s2 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s1, i64 0, 2
  %s3 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s2, i64 %len, 3, 0
  %s4 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s3, i64 1, 4, 0
  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } %s4
}
'@

    $cstrDef64 = @'
define i64 @__phg_cstr_try_zero_copy(ptr %alloc, ptr %aligned, i64 %off, i64 %len, i64 %stride) {
entry:
  ret i64 0
}
'@

    $explicitBzeroDef64 = @'
define internal void @__phg_explicit_bzero_bytes(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %len) noinline nounwind {
entry:
  %empty = icmp sle i64 %len, 0
  br i1 %empty, label %done, label %prep
prep:
  %base = getelementptr i8, ptr %aligned, i64 %off
  %has8 = icmp sge i64 %len, 8
  br i1 %has8, label %wloop, label %bchk
wloop:
  %wi = phi i64 [ 0, %prep ], [ %wi_n, %wloop ]
  %wp = getelementptr i8, ptr %base, i64 %wi
  store volatile i64 0, ptr %wp, align 1
  %wi_n = add i64 %wi, 8
  %wrem = sub i64 %len, %wi_n
  %wmore = icmp sge i64 %wrem, 8
  br i1 %wmore, label %wloop, label %bchk
bchk:
  %bi0 = phi i64 [ 0, %prep ], [ %wi_n, %wloop ]
  %bmore0 = icmp slt i64 %bi0, %len
  br i1 %bmore0, label %bloop, label %done
bloop:
  %bi = phi i64 [ %bi0, %bchk ], [ %bi_n, %bloop ]
  %bp = getelementptr i8, ptr %base, i64 %bi
  store volatile i8 0, ptr %bp, align 1
  %bi_n = add i64 %bi, 1
  %bmore = icmp slt i64 %bi_n, %len
  br i1 %bmore, label %bloop, label %done
done:
  ret void
}
'@

    $seenFreeDecl = $false
    $seenMallocDecl = $false

    # VM arena runtime ABI: mirrors LlvmLowering.clef emitVm*Def with isWin = true.
    # Host imports are declared at most once (slots 0-5); slot 6 guards @__clef_vm_empty.
    $vmDeclLines = @(
        'declare ptr @VirtualAlloc(ptr, i64, i32, i32)',
        'declare i32 @VirtualFree(ptr, i64, i32)',
        'declare ptr @mmap(ptr, i64, i32, i32, i32, i64)',
        'declare i32 @mprotect(ptr, i64, i32)',
        'declare i32 @madvise(ptr, i64, i32)',
        'declare i32 @munmap(ptr, i64)'
    )
    $vmSeen = @{}
    function Write-VmDeclOnce([int]$k) {
        if (-not $vmSeen.ContainsKey($k)) { $sw.WriteLine($vmDeclLines[$k]); $vmSeen[$k] = $true }
    }
    function Write-VmEmptyOnce {
        if (-not $vmSeen.ContainsKey(6)) { $sw.WriteLine('@__clef_vm_empty = internal global i64 0, align 8'); $vmSeen[6] = $true }
    }

    $vmRangeGuard = @'
entry:
  %offNeg = icmp slt i64 %elemOff, 0
  %cntNonPos = icmp sle i64 %elemCnt, 0
  %room = sub i64 %sz, %elemOff
  %tooLong = icmp sgt i64 %elemCnt, %room
  %nullBase = icmp eq ptr %aligned, null
  %bad0 = or i1 %offNeg, %cntNonPos
  %bad1 = or i1 %bad0, %tooLong
  %bad = or i1 %bad1, %nullBase
  br i1 %bad, label %reject, label %go
reject:
  ret i32 0
go:
  %idx = add i64 %off, %elemOff
  %p = getelementptr i64, ptr %aligned, i64 %idx
  %bytes = mul i64 %elemCnt, 8
'@

    $vmReserveDef = @'
define { ptr, ptr, i64, [1 x i64], [1 x i64] } @__clef_vm_reserve_i64(i64 %elemLen) {
entry:
  %bytes = mul i64 %elemLen, 8
  %nonPos = icmp sle i64 %elemLen, 0
  br i1 %nonPos, label %empty, label %doReserve
doReserve:
  %p = call ptr @VirtualAlloc(ptr null, i64 %bytes, i32 8192, i32 1)
  %failed = icmp eq ptr %p, null
  br i1 %failed, label %empty, label %ok
ok:
  %v0 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } poison, ptr %p, 0
  %v1 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %v0, ptr %p, 1
  %v2 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %v1, i64 0, 2
  %v3 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %v2, i64 %elemLen, 3, 0
  %v4 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %v3, i64 1, 4, 0
  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } %v4
empty:
  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } { ptr @__clef_vm_empty, ptr @__clef_vm_empty, i64 0, [1 x i64] [i64 0], [1 x i64] [i64 1] }
}
'@

    $vmCommitDef = "define i32 @__clef_vm_commit_i64(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %elemOff, i64 %elemCnt) {`n" + $vmRangeGuard + "`n" + @'
  %q = call ptr @VirtualAlloc(ptr %p, i64 %bytes, i32 4096, i32 4)
  %ok = icmp ne ptr %q, null
  %r = zext i1 %ok to i32
  ret i32 %r
}
'@

    $vmDecommitDef = "define i32 @__clef_vm_decommit_i64(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %elemOff, i64 %elemCnt) {`n" + $vmRangeGuard + "`n" + @'
  %rc = call i32 @VirtualFree(ptr %p, i64 %bytes, i32 16384)
  %ok = icmp ne i32 %rc, 0
  %r = zext i1 %ok to i32
  ret i32 %r
}
'@

    $vmReleaseDef = @'
define i32 @__clef_vm_release_i64(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride) {
entry:
  %szNonPos = icmp sle i64 %sz, 0
  %allocNull = icmp eq ptr %alloc, null
  %isEmpty = icmp eq ptr %alloc, @__clef_vm_empty
  %skip0 = or i1 %szNonPos, %allocNull
  %skip = or i1 %skip0, %isEmpty
  br i1 %skip, label %noop, label %doRelease
noop:
  ret i32 1
doRelease:
  %bytes = mul i64 %sz, 8
  %rc = call i32 @VirtualFree(ptr %alloc, i64 0, i32 32768)
  %ok = icmp ne i32 %rc, 0
  %r = zext i1 %ok to i32
  ret i32 %r
}
'@

    $emittedWinIoDecls = $false
    $sr = [System.IO.StreamReader]::new($InPath, [System.Text.Encoding]::ASCII)
    $sw = [System.IO.StreamWriter]::new($OutPath, $false, [System.Text.Encoding]::ASCII)
    $sw.NewLine = "`n"
    try {
        $sw.WriteLine("target triple = `"$TargetTriple`"")
        $sw.WriteLine('target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"')
        while ($null -ne ($line = $sr.ReadLine())) {
            if ($line.Contains('@__composer_win_') -and $line -match '^(declare | +[^"@;]*call )') {
                $line = $line.Replace('@__composer_win_', '@')
            }
            if ($line.Length -ge 8 -and $line.StartsWith('declare ', [System.StringComparison]::Ordinal)) {
                switch -Exact ($line) {
                    'declare i32 @__phg_write_stdout(ptr, ptr, i64, i64, i64, i64)' {
                        if (-not $emittedWinIoDecls) {
                            if (-not $hasGetStdHandle) { $sw.WriteLine('declare i64 @GetStdHandle(i32)') }
                            $sw.WriteLine('declare i32 @WriteFile(ptr, ptr, i32, ptr, ptr)')
                            $emittedWinIoDecls = $true
                        }
                        $sw.WriteLine("define i32 @__phg_write_stdout(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %len) {`n  %hi = call i64 @GetStdHandle(i32 -11)`n  %h = inttoptr i64 %hi to ptr`n  %p = getelementptr i8, ptr %aligned, i64 %off`n  %len32 = trunc i64 %len to i32`n  %written = alloca i32, align 4`n  %ok = call i32 @WriteFile(ptr %h, ptr %p, i32 %len32, ptr %written, ptr null)`n  ret i32 %ok`n}")
                    }
                    'declare i32 @__phg_write_stderr(ptr, ptr, i64, i64, i64, i64)' {
                        if (-not $emittedWinIoDecls) {
                            if (-not $hasGetStdHandle) { $sw.WriteLine('declare i64 @GetStdHandle(i32)') }
                            $sw.WriteLine('declare i32 @WriteFile(ptr, ptr, i32, ptr, ptr)')
                            $emittedWinIoDecls = $true
                        }
                        $sw.WriteLine("define i32 @__phg_write_stderr(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %len) {`n  %hi = call i64 @GetStdHandle(i32 -12)`n  %h = inttoptr i64 %hi to ptr`n  %p = getelementptr i8, ptr %aligned, i64 %off`n  %len32 = trunc i64 %len to i32`n  %written = alloca i32, align 4`n  %ok = call i32 @WriteFile(ptr %h, ptr %p, i32 %len32, ptr %written, ptr null)`n  ret i32 %ok`n}")
                    }
                    'declare { ptr, ptr, i64, [1 x i64], [1 x i64] } @__phg_c_argv_at(i64, i64)' { $sw.WriteLine($argvDef64) }
                    'declare i64 @__phg_cstr_try_zero_copy(ptr, ptr, i64, i64, i64)' { $sw.WriteLine($cstrDef64) }
                    'declare void @__phg_explicit_bzero_bytes(ptr, ptr, i64, i64, i64, i64)' { $sw.WriteLine($explicitBzeroDef64) }
                    'declare void @__phg_c_free(i64)' {
                        if (-not $seenFreeDecl) { $sw.WriteLine('declare void @free(ptr)'); $seenFreeDecl = $true }
                        $sw.WriteLine("define internal void @__phg_c_free(i64 %p) nounwind {`n  %ptr = inttoptr i64 %p to ptr`n  call void @free(ptr %ptr)`n  ret void`n}")
                    }
                    'declare i64 @__phg_c_free_u(i64)' {
                        if (-not $seenFreeDecl) { $sw.WriteLine('declare void @free(ptr)'); $seenFreeDecl = $true }
                        $sw.WriteLine("define internal i64 @__phg_c_free_u(i64 %p) nounwind {`n  %ptr = inttoptr i64 %p to ptr`n  call void @free(ptr %ptr)`n  ret i64 0`n}")
                    }
                    'declare i64 @__phg_c_malloc(i64)' {
                        if (-not $seenMallocDecl) { $sw.WriteLine('declare ptr @malloc(i64)'); $seenMallocDecl = $true }
                        $sw.WriteLine("define internal i64 @__phg_c_malloc(i64 %n) nounwind {`n  %ptr = call ptr @malloc(i64 %n)`n  %r = ptrtoint ptr %ptr to i64`n  ret i64 %r`n}")
                    }
                    'declare void @free(ptr)' {
                        if (-not $seenFreeDecl) { $sw.WriteLine('declare void @free(ptr)'); $seenFreeDecl = $true }
                    }
                    'declare ptr @malloc(i64)' {
                        if (-not $seenMallocDecl) { $sw.WriteLine('declare ptr @malloc(i64)'); $seenMallocDecl = $true }
                    }
                    'declare void @__clef_atomic_store_release_at_i64(ptr, ptr, i64, i64, i64, i64, i64)' {
                        $sw.WriteLine(@'
define internal void @__clef_atomic_store_release_at_i64(ptr %a, ptr %p, i64 %off, i64 %sz, i64 %st, i64 %idx, i64 %v) alwaysinline {
  %eff = add i64 %off, %idx
  %ep = getelementptr i64, ptr %p, i64 %eff
  store atomic i64 %v, ptr %ep release, align 8
  ret void
}
'@)
                    }
                    'declare i64 @__clef_atomic_xchg_acqrel_at_i64(ptr, ptr, i64, i64, i64, i64, i64)' {
                        $sw.WriteLine(@'
define internal i64 @__clef_atomic_xchg_acqrel_at_i64(ptr %a, ptr %p, i64 %off, i64 %sz, i64 %st, i64 %idx, i64 %v) alwaysinline {
  %eff = add i64 %off, %idx
  %ep = getelementptr i64, ptr %p, i64 %eff
  %old = atomicrmw xchg ptr %ep, i64 %v acq_rel, align 8
  ret i64 %old
}
'@)
                    }
                    'declare i32 @__clef_llvm_emit_obj(i64, i64, i64, i64, i64, i32)' { $sw.WriteLine($llvmCEmitDef) }
                    'declare { ptr, ptr, i64, [1 x i64], [1 x i64] } @__clef_vm_reserve_i64(i64)' { Write-VmEmptyOnce; Write-VmDeclOnce 0; $sw.WriteLine($vmReserveDef) }
                    'declare i32 @__clef_vm_commit_i64(ptr, ptr, i64, i64, i64, i64, i64)' { Write-VmEmptyOnce; Write-VmDeclOnce 0; $sw.WriteLine($vmCommitDef) }
                    'declare i32 @__clef_vm_decommit_i64(ptr, ptr, i64, i64, i64, i64, i64)' { Write-VmEmptyOnce; Write-VmDeclOnce 1; $sw.WriteLine($vmDecommitDef) }
                    'declare i32 @__clef_vm_release_i64(ptr, ptr, i64, i64, i64)' { Write-VmEmptyOnce; Write-VmDeclOnce 1; $sw.WriteLine($vmReleaseDef) }
                    'declare i32 @open(i64, i32, i32)' {
                        $sw.WriteLine("declare i32 @_open(ptr, i32, i32)`ndefine i32 @open(i64 %p, i32 %f, i32 %m) {`n  %ptr = inttoptr i64 %p to ptr`n  %acc = and i32 %f, 3`n  %cbit = and i32 %f, 64`n  %hasC = icmp ne i32 %cbit, 0`n  %wc = select i1 %hasC, i32 256, i32 0`n  %tbit = and i32 %f, 512`n  %hasT = icmp ne i32 %tbit, 0`n  %wt = select i1 %hasT, i32 512, i32 0`n  %f1 = or i32 %acc, %wc`n  %f2 = or i32 %f1, %wt`n  %wf = or i32 %f2, 32768`n  %r = call i32 @_open(ptr %ptr, i32 %wf, i32 384)`n  ret i32 %r`n}")
                    }
                    'declare i32 @close(i32)' { $sw.WriteLine("declare i32 @_close(i32)`ndefine i32 @close(i32 %fd) {`n  %r = call i32 @_close(i32 %fd)`n  ret i32 %r`n}") }
                    'declare i64 @lseek(i32, i64, i32)' { $sw.WriteLine("declare i64 @_lseeki64(i32, i64, i32)`ndefine i64 @lseek(i32 %fd, i64 %o, i32 %w) {`n  %r = call i64 @_lseeki64(i32 %fd, i64 %o, i32 %w)`n  ret i64 %r`n}") }
                    'declare i64 @read(i32, i64, i64)' { $sw.WriteLine("declare i32 @_read(i32, ptr, i32)`ndefine i64 @read(i32 %fd, i64 %buf, i64 %cnt) {`n  %ptr = inttoptr i64 %buf to ptr`n  %c32 = trunc i64 %cnt to i32`n  %r32 = call i32 @_read(i32 %fd, ptr %ptr, i32 %c32)`n  %r64 = sext i32 %r32 to i64`n  ret i64 %r64`n}") }
                    'declare i64 @write(i32, i64, i64)' { $sw.WriteLine("declare i32 @_write(i32, ptr, i32)`ndefine i64 @write(i32 %fd, i64 %buf, i64 %cnt) {`n  %ptr = inttoptr i64 %buf to ptr`n  %c32 = trunc i64 %cnt to i32`n  %r32 = call i32 @_write(i32 %fd, ptr %ptr, i32 %c32)`n  %r64 = sext i32 %r32 to i64`n  ret i64 %r64`n}") }
                    'declare i32 @unlink(i64)' { $sw.WriteLine("declare i32 @_unlink(ptr)`ndefine i32 @unlink(i64 %p) {`n  %ptr = inttoptr i64 %p to ptr`n  %r = call i32 @_unlink(ptr %ptr)`n  ret i32 %r`n}") }
                    'declare i32 @isatty(i32)' { $sw.WriteLine("declare i32 @_isatty(i32)`ndefine i32 @isatty(i32 %fd) {`n  %r = call i32 @_isatty(i32 %fd)`n  ret i32 %r`n}") }
                    'declare i32 @__composer_posix_poll(i64, i64, i32)' { $sw.WriteLine('define i32 @__composer_posix_poll(i64 %a, i64 %b, i32 %c) { ret i32 0 }') }
                    'declare i32 @__composer_posix_clock_gettime(i32, i64)' { $sw.WriteLine('define i32 @__composer_posix_clock_gettime(i32 %a, i64 %b) { ret i32 -1 }') }
                    'declare i64 @__composer_posix_readlink(i64, i64, i64)' { $sw.WriteLine('define i64 @__composer_posix_readlink(i64 %a, i64 %b, i64 %c) { ret i64 -1 }') }
                    'declare i32 @__composer_posix_mkdir(i64, i32)' { $sw.WriteLine('define i32 @__composer_posix_mkdir(i64 %a, i32 %b) { ret i32 -1 }') }
                    'declare i32 @__composer_posix_rmdir(i64)' { $sw.WriteLine('define i32 @__composer_posix_rmdir(i64 %a) { ret i32 -1 }') }
                    'declare i32 @__composer_posix_symlink(i64, i64)' { $sw.WriteLine("define i32 @__composer_posix_symlink(i64 %t, i64 %l) {`n  ret i32 -1`n}") }
                    'declare i32 @__composer_posix_fork()' { $sw.WriteLine("define i32 @__composer_posix_fork() {`n  ret i32 -1`n}") }
                    'declare i32 @__composer_posix_waitpid(i32, i64, i32)' { $sw.WriteLine("define i32 @__composer_posix_waitpid(i32 %pid, i64 %st, i32 %opt) {`n  ret i32 -1`n}") }
                    'declare i32 @dup2(i32, i32)' { $sw.WriteLine("declare i32 @_dup2(i32, i32)`ndefine i32 @dup2(i32 %a, i32 %b) {`n  %r = call i32 @_dup2(i32 %a, i32 %b)`n  ret i32 %r`n}") }
                    'declare i64 @strdup(i64)' { $sw.WriteLine("declare ptr @_strdup(ptr)`ndefine i64 @strdup(i64 %p) {`n  %ptr = inttoptr i64 %p to ptr`n  %dup = call ptr @_strdup(ptr %ptr)`n  %r = ptrtoint ptr %dup to i64`n  ret i64 %r`n}") }
                    'declare i32 @__composer_posix_execvp(i64, i64)' { $sw.WriteLine("define i32 @__composer_posix_execvp(i64 %f, i64 %a) {`n  ret i32 -1`n}") }
                    'declare void @_exit(i32)' { $sw.WriteLine("define void @_exit(i32 %c) {`n  call void @ExitProcess(i32 %c)`n  unreachable`n}") }
                    'declare i32 @chmod(i64, i32)' { $sw.WriteLine("declare i32 @_chmod(ptr, i32)`ndefine i32 @chmod(i64 %p, i32 %m) {`n  %ptr = inttoptr i64 %p to ptr`n  %r = call i32 @_chmod(ptr %ptr, i32 %m)`n  ret i32 %r`n}") }
                    'declare i32 @access(i64, i32)' { $sw.WriteLine("declare i32 @_access(ptr, i32)`ndefine i32 @access(i64 %p, i32 %m) {`n  %ptr = inttoptr i64 %p to ptr`n  %r = call i32 @_access(ptr %ptr, i32 %m)`n  ret i32 %r`n}") }
                    default {
                        $vmK = [System.Array]::IndexOf($vmDeclLines, $line)
                        if ($vmK -ge 0) { Write-VmDeclOnce $vmK } else { $sw.WriteLine($line) }
                    }
                }
            } else {
                $sw.WriteLine($line)
            }
        }
        $sw.WriteLine('')
        $sw.WriteLine('declare void @ExitProcess(i32)')
        $sw.WriteLine('@_fltused = global i32 1')
        $sw.WriteLine("define void @__chkstk() {`n  ret void`n}")
        $sw.WriteLine('define ptr @memset(ptr %dst, i32 %val, i64 %len) noinline nobuiltin nounwind {')
        $sw.WriteLine('entry:')
        $sw.WriteLine('  %z = icmp eq i64 %len, 0')
        $sw.WriteLine('  br i1 %z, label %done, label %prep')
        $sw.WriteLine('prep:')
        $sw.WriteLine('  %b = trunc i32 %val to i8')
        $sw.WriteLine('  %b64 = zext i8 %b to i64')
        $sw.WriteLine('  %w = mul i64 %b64, 72340172838076673')
        $sw.WriteLine('  %v0 = insertelement <4 x i64> undef, i64 %w, i32 0')
        $sw.WriteLine('  %vw = shufflevector <4 x i64> %v0, <4 x i64> undef, <4 x i32> zeroinitializer')
        $sw.WriteLine('  %has32 = icmp uge i64 %len, 32')
        $sw.WriteLine('  br i1 %has32, label %vloop, label %qchk')
        $sw.WriteLine('vloop:')
        $sw.WriteLine('  %vi = phi i64 [ 0, %prep ], [ %vi_n, %vloop ]')
        $sw.WriteLine('  %vp = getelementptr i8, ptr %dst, i64 %vi')
        $sw.WriteLine('  store <4 x i64> %vw, ptr %vp, align 1')
        $sw.WriteLine('  %vi_n = add i64 %vi, 32')
        $sw.WriteLine('  %vrem = sub i64 %len, %vi_n')
        $sw.WriteLine('  %vmore = icmp uge i64 %vrem, 32')
        $sw.WriteLine('  br i1 %vmore, label %vloop, label %qchk')
        $sw.WriteLine('qchk:')
        $sw.WriteLine('  %qi0 = phi i64 [ 0, %prep ], [ %vi_n, %vloop ]')
        $sw.WriteLine('  %qrem0 = sub i64 %len, %qi0')
        $sw.WriteLine('  %has8 = icmp uge i64 %qrem0, 8')
        $sw.WriteLine('  br i1 %has8, label %qloop, label %bchk')
        $sw.WriteLine('qloop:')
        $sw.WriteLine('  %qi = phi i64 [ %qi0, %qchk ], [ %qi_n, %qloop ]')
        $sw.WriteLine('  %qp = getelementptr i8, ptr %dst, i64 %qi')
        $sw.WriteLine('  store i64 %w, ptr %qp, align 1')
        $sw.WriteLine('  %qi_n = add i64 %qi, 8')
        $sw.WriteLine('  %qrem = sub i64 %len, %qi_n')
        $sw.WriteLine('  %qmore = icmp uge i64 %qrem, 8')
        $sw.WriteLine('  br i1 %qmore, label %qloop, label %bchk')
        $sw.WriteLine('bchk:')
        $sw.WriteLine('  %bi0 = phi i64 [ %qi0, %qchk ], [ %qi_n, %qloop ]')
        $sw.WriteLine('  %bmore0 = icmp ult i64 %bi0, %len')
        $sw.WriteLine('  br i1 %bmore0, label %bloop, label %done')
        $sw.WriteLine('bloop:')
        $sw.WriteLine('  %bi = phi i64 [ %bi0, %bchk ], [ %bi_n, %bloop ]')
        $sw.WriteLine('  %bp = getelementptr i8, ptr %dst, i64 %bi')
        $sw.WriteLine('  store i8 %b, ptr %bp, align 1')
        $sw.WriteLine('  %bi_n = add i64 %bi, 1')
        $sw.WriteLine('  %bmore = icmp ult i64 %bi_n, %len')
        $sw.WriteLine('  br i1 %bmore, label %bloop, label %done')
        $sw.WriteLine('done:')
        $sw.WriteLine('  ret ptr %dst')
        $sw.WriteLine('}')
        $sw.WriteLine('define ptr @memcpy(ptr %dst, ptr %src, i64 %len) noinline nobuiltin nounwind {')
        $sw.WriteLine('entry:')
        $sw.WriteLine('  %has32 = icmp uge i64 %len, 32')
        $sw.WriteLine('  br i1 %has32, label %vloop, label %qchk')
        $sw.WriteLine('vloop:')
        $sw.WriteLine('  %vi = phi i64 [ 0, %entry ], [ %vi_n, %vloop ]')
        $sw.WriteLine('  %vsp = getelementptr i8, ptr %src, i64 %vi')
        $sw.WriteLine('  %vdp = getelementptr i8, ptr %dst, i64 %vi')
        $sw.WriteLine('  %vv = load <4 x i64>, ptr %vsp, align 1')
        $sw.WriteLine('  store <4 x i64> %vv, ptr %vdp, align 1')
        $sw.WriteLine('  %vi_n = add i64 %vi, 32')
        $sw.WriteLine('  %vrem = sub i64 %len, %vi_n')
        $sw.WriteLine('  %vmore = icmp uge i64 %vrem, 32')
        $sw.WriteLine('  br i1 %vmore, label %vloop, label %qchk')
        $sw.WriteLine('qchk:')
        $sw.WriteLine('  %qi0 = phi i64 [ 0, %entry ], [ %vi_n, %vloop ]')
        $sw.WriteLine('  %qrem0 = sub i64 %len, %qi0')
        $sw.WriteLine('  %has8 = icmp uge i64 %qrem0, 8')
        $sw.WriteLine('  br i1 %has8, label %qloop, label %bchk')
        $sw.WriteLine('qloop:')
        $sw.WriteLine('  %qi = phi i64 [ %qi0, %qchk ], [ %qi_n, %qloop ]')
        $sw.WriteLine('  %qsp = getelementptr i8, ptr %src, i64 %qi')
        $sw.WriteLine('  %qdp = getelementptr i8, ptr %dst, i64 %qi')
        $sw.WriteLine('  %qv = load i64, ptr %qsp, align 1')
        $sw.WriteLine('  store i64 %qv, ptr %qdp, align 1')
        $sw.WriteLine('  %qi_n = add i64 %qi, 8')
        $sw.WriteLine('  %qrem = sub i64 %len, %qi_n')
        $sw.WriteLine('  %qmore = icmp uge i64 %qrem, 8')
        $sw.WriteLine('  br i1 %qmore, label %qloop, label %bchk')
        $sw.WriteLine('bchk:')
        $sw.WriteLine('  %bi0 = phi i64 [ %qi0, %qchk ], [ %qi_n, %qloop ]')
        $sw.WriteLine('  %bmore0 = icmp ult i64 %bi0, %len')
        $sw.WriteLine('  br i1 %bmore0, label %bloop, label %done')
        $sw.WriteLine('bloop:')
        $sw.WriteLine('  %bi = phi i64 [ %bi0, %bchk ], [ %bi_n, %bloop ]')
        $sw.WriteLine('  %bsp = getelementptr i8, ptr %src, i64 %bi')
        $sw.WriteLine('  %bdp = getelementptr i8, ptr %dst, i64 %bi')
        $sw.WriteLine('  %bv = load i8, ptr %bsp, align 1')
        $sw.WriteLine('  store i8 %bv, ptr %bdp, align 1')
        $sw.WriteLine('  %bi_n = add i64 %bi, 1')
        $sw.WriteLine('  %bmore = icmp ult i64 %bi_n, %len')
        $sw.WriteLine('  br i1 %bmore, label %bloop, label %done')
        $sw.WriteLine('done:')
        $sw.WriteLine('  ret ptr %dst')
        $sw.WriteLine('}')
        $sw.WriteLine('define ptr @memmove(ptr %dst, ptr %src, i64 %len) noinline nobuiltin nounwind {')
        $sw.WriteLine('entry:')
        $sw.WriteLine('  %z = icmp eq i64 %len, 0')
        $sw.WriteLine('  %eq = icmp eq ptr %dst, %src')
        $sw.WriteLine('  %nop = or i1 %z, %eq')
        $sw.WriteLine('  br i1 %nop, label %done, label %chk')
        $sw.WriteLine('chk:')
        $sw.WriteLine('  %di = ptrtoint ptr %dst to i64')
        $sw.WriteLine('  %si = ptrtoint ptr %src to i64')
        $sw.WriteLine('  %gt = icmp ugt i64 %di, %si')
        $sw.WriteLine('  %diff = sub i64 %di, %si')
        $sw.WriteLine('  %ov = icmp ult i64 %diff, %len')
        $sw.WriteLine('  %bwd = and i1 %gt, %ov')
        $sw.WriteLine('  br i1 %bwd, label %bwd_qchk, label %dofwd')
        $sw.WriteLine('dofwd:')
        $sw.WriteLine('  %r = tail call ptr @memcpy(ptr %dst, ptr %src, i64 %len) nobuiltin')
        $sw.WriteLine('  ret ptr %r')
        $sw.WriteLine('bwd_qchk:')
        $sw.WriteLine('  %okq0 = icmp uge i64 %diff, 8')
        $sw.WriteLine('  %hasq0 = icmp uge i64 %len, 8')
        $sw.WriteLine('  %doq0 = and i1 %okq0, %hasq0')
        $sw.WriteLine('  br i1 %doq0, label %bwd_qloop, label %bwd_bchk')
        $sw.WriteLine('bwd_qloop:')
        $sw.WriteLine('  %qi = phi i64 [ %len, %bwd_qchk ], [ %qi_n, %bwd_qloop ]')
        $sw.WriteLine('  %qi_n = sub i64 %qi, 8')
        $sw.WriteLine('  %qsp = getelementptr i8, ptr %src, i64 %qi_n')
        $sw.WriteLine('  %qdp = getelementptr i8, ptr %dst, i64 %qi_n')
        $sw.WriteLine('  %qv = load i64, ptr %qsp, align 1')
        $sw.WriteLine('  store i64 %qv, ptr %qdp, align 1')
        $sw.WriteLine('  %qmore = icmp uge i64 %qi_n, 8')
        $sw.WriteLine('  br i1 %qmore, label %bwd_qloop, label %bwd_bchk')
        $sw.WriteLine('bwd_bchk:')
        $sw.WriteLine('  %bi0 = phi i64 [ %len, %bwd_qchk ], [ %qi_n, %bwd_qloop ]')
        $sw.WriteLine('  %bmore0 = icmp ugt i64 %bi0, 0')
        $sw.WriteLine('  br i1 %bmore0, label %bwd_bloop, label %done')
        $sw.WriteLine('bwd_bloop:')
        $sw.WriteLine('  %bi = phi i64 [ %bi0, %bwd_bchk ], [ %bi_n, %bwd_bloop ]')
        $sw.WriteLine('  %bi_n = sub i64 %bi, 1')
        $sw.WriteLine('  %bsp = getelementptr i8, ptr %src, i64 %bi_n')
        $sw.WriteLine('  %bdp = getelementptr i8, ptr %dst, i64 %bi_n')
        $sw.WriteLine('  %bv = load i8, ptr %bsp, align 1')
        $sw.WriteLine('  store i8 %bv, ptr %bdp, align 1')
        $sw.WriteLine('  %bmore = icmp ugt i64 %bi_n, 0')
        $sw.WriteLine('  br i1 %bmore, label %bwd_bloop, label %done')
        $sw.WriteLine('done:')
        $sw.WriteLine('  ret ptr %dst')
        $sw.WriteLine('}')
        if ($hasMain) {
            $sw.WriteLine('declare i32 @_setmode(i32, i32)')
            if (-not $hasSetConsoleOutputCP) { $sw.WriteLine('declare i32 @SetConsoleOutputCP(i32)') }
            if (-not $hasSetConsoleCP) { $sw.WriteLine('declare i32 @SetConsoleCP(i32)') }
            if (-not $hasGetStdHandle -and -not $emittedWinIoDecls) { $sw.WriteLine('declare i64 @GetStdHandle(i32)') }
            if (-not $hasGetConsoleMode) { $sw.WriteLine('declare i32 @GetConsoleMode(ptr, ptr)') }
            if (-not $hasSetConsoleMode) { $sw.WriteLine('declare i32 @SetConsoleMode(ptr, i32)') }
            $sw.WriteLine("define private void @__clef_win_enable_vt(i32 %stdId) {`n  %hi = call i64 @GetStdHandle(i32 %stdId)`n  %h = inttoptr i64 %hi to ptr`n  %m = alloca i32, align 4`n  store i32 0, ptr %m, align 4`n  %ok = call i32 @GetConsoleMode(ptr %h, ptr %m)`n  %isOk = icmp ne i32 %ok, 0`n  br i1 %isOk, label %set_vt, label %done_vt`nset_vt:`n  %cur = load i32, ptr %m, align 4`n  %nxt = or i32 %cur, 4`n  %sres = call i32 @SetConsoleMode(ptr %h, i32 %nxt)`n  br label %done_vt`ndone_vt:`n  ret void`n}")
            if ($mainTakesArgv) {
                $sw.WriteLine("declare i32 @_configure_narrow_argv(i32)`ndeclare ptr @__p___argc()`ndeclare ptr @__p___argv()`ndefine void @composer_entry() {`n  %sm0 = call i32 @_setmode(i32 0, i32 32768)`n  %sm1 = call i32 @_setmode(i32 1, i32 32768)`n  %cpOut = call i32 @SetConsoleOutputCP(i32 65001)`n  %cpIn = call i32 @SetConsoleCP(i32 65001)`n  call void @__clef_win_enable_vt(i32 -11)`n  call void @__clef_win_enable_vt(i32 -12)`n  %cfg = call i32 @_configure_narrow_argv(i32 1)`n  %pargc = call ptr @__p___argc()`n  %argc = load i32, ptr %pargc, align 4`n  %pargv = call ptr @__p___argv()`n  %argv = load ptr, ptr %pargv, align 8`n  %argv64 = ptrtoint ptr %argv to i64`n  %rc = call i32 @main(i32 %argc, i64 %argv64)`n  call void @ExitProcess(i32 %rc)`n  unreachable`n}")
            } else {
                $sw.WriteLine("define void @composer_entry() {`n  %sm0 = call i32 @_setmode(i32 0, i32 32768)`n  %sm1 = call i32 @_setmode(i32 1, i32 32768)`n  %cpOut = call i32 @SetConsoleOutputCP(i32 65001)`n  %cpIn = call i32 @SetConsoleCP(i32 65001)`n  call void @__clef_win_enable_vt(i32 -11)`n  call void @__clef_win_enable_vt(i32 -12)`n  %rc = call i32 @main()`n  call void @ExitProcess(i32 %rc)`n  unreachable`n}")
            }
        }
    } finally {
        $sr.Dispose()
        $sw.Dispose()
    }
}

function Emit-ObjViaLlvmCDll([string]$DllPath, [string]$LlPath, [string]$TargetTriple, [string]$TargetCpu, [string]$ObjPath, [int]$OptLvl) {
    if (-not ('ClefLlvmCBridge' -as [type])) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class ClefLlvmCBridge {
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Ansi)]
    static extern IntPtr LoadLibraryA(string lpFileName);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Ansi)]
    static extern IntPtr GetProcAddress(IntPtr hModule, string procName);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate void VoidFn();
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate IntPtr CtxCreateFn();
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate void PtrVoidFn(IntPtr p);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate int CreateMemBufFn([MarshalAs(UnmanagedType.LPStr)] string path, out IntPtr outBuf, out IntPtr outMsg);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate int ParseIrFn(IntPtr ctx, IntPtr memBuf, out IntPtr outMod, out IntPtr outMsg);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate void SetTargetFn(IntPtr mod, [MarshalAs(UnmanagedType.LPStr)] string triple);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate int GetTargetFn([MarshalAs(UnmanagedType.LPStr)] string triple, out IntPtr outTgt, out IntPtr outMsg);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate IntPtr CreateTmFn(IntPtr tgt, [MarshalAs(UnmanagedType.LPStr)] string triple, [MarshalAs(UnmanagedType.LPStr)] string cpu, [MarshalAs(UnmanagedType.LPStr)] string feat, int optLevel, int reloc, int codeModel);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate int EmitFileFn(IntPtr tm, IntPtr mod, [MarshalAs(UnmanagedType.LPStr)] string file, int fileType, out IntPtr outMsg);

    static T Sym<T>(IntPtr h, string name) where T : Delegate {
        IntPtr p = GetProcAddress(h, name);
        if (p == IntPtr.Zero) throw new InvalidOperationException("Missing LLVM-C symbol: " + name);
        return Marshal.GetDelegateForFunctionPointer<T>(p);
    }

    public static void EmitObject(string dllPath, string llPath, string triple, string cpu, string objPath, int optLevel) {
        IntPtr h = LoadLibraryA(dllPath);
        if (h == IntPtr.Zero) throw new InvalidOperationException("LoadLibraryA failed for " + dllPath);
        Sym<VoidFn>(h, "LLVMInitializeX86TargetInfo")();
        Sym<VoidFn>(h, "LLVMInitializeX86Target")();
        Sym<VoidFn>(h, "LLVMInitializeX86TargetMC")();
        Sym<VoidFn>(h, "LLVMInitializeX86AsmPrinter")();
        Sym<VoidFn>(h, "LLVMInitializeX86AsmParser")();

        IntPtr ctx = Sym<CtxCreateFn>(h, "LLVMContextCreate")();
        IntPtr buf, mod, tgt, err = IntPtr.Zero;
        try {
            if (Sym<CreateMemBufFn>(h, "LLVMCreateMemoryBufferWithContentsOfFile")(llPath, out buf, out err) != 0)
                throw new InvalidOperationException("LLVMCreateMemoryBufferWithContentsOfFile failed: " + Marshal.PtrToStringAnsi(err));
            if (Sym<ParseIrFn>(h, "LLVMParseIRInContext")(ctx, buf, out mod, out err) != 0)
                throw new InvalidOperationException("LLVMParseIRInContext failed: " + Marshal.PtrToStringAnsi(err));
            try {
                Sym<SetTargetFn>(h, "LLVMSetTarget")(mod, triple);
                if (Sym<GetTargetFn>(h, "LLVMGetTargetFromTriple")(triple, out tgt, out err) != 0)
                    throw new InvalidOperationException("LLVMGetTargetFromTriple failed: " + Marshal.PtrToStringAnsi(err));
                IntPtr tm = Sym<CreateTmFn>(h, "LLVMCreateTargetMachine")(tgt, triple, cpu, "", optLevel, 0, 0);
                if (tm == IntPtr.Zero) throw new InvalidOperationException("LLVMCreateTargetMachine returned null");
                try {
                    if (Sym<EmitFileFn>(h, "LLVMTargetMachineEmitToFile")(tm, mod, objPath, 1, out err) != 0)
                        throw new InvalidOperationException("LLVMTargetMachineEmitToFile failed: " + Marshal.PtrToStringAnsi(err));
                } finally {
                    Sym<PtrVoidFn>(h, "LLVMDisposeTargetMachine")(tm);
                }
            } finally {
                Sym<PtrVoidFn>(h, "LLVMDisposeModule")(mod);
            }
        } finally {
            Sym<PtrVoidFn>(h, "LLVMContextDispose")(ctx);
        }
    }
}
"@
    }
    [ClefLlvmCBridge]::EmitObject($DllPath, $LlPath, $TargetTriple, $TargetCpu, $ObjPath, $OptLvl)
}

if (-not (Test-Path -LiteralPath $MlirPath)) {
    throw "Input MLIR not found: $MlirPath"
}
$MlirPath = (Resolve-Path -LiteralPath $MlirPath).Path

$mlirOpt   = Find-Tool 'mlir-opt.exe'       $MlirDir $LlvmDir 'mlir-'
$mlirTrans = Find-Tool 'mlir-translate.exe' $MlirDir $LlvmDir 'mlir-'
$llc       = Find-Tool 'llc.exe'            $LlvmDir $MlirDir 'llvm-'
$llvmCDll  = Find-Tool 'LLVM-C.dll'         $LlvmDir $MlirDir 'llvm-'
$lldLink   = Find-Tool 'lld-link.exe'       $LlvmDir $MlirDir 'llvm-'
$k32       = Find-WinSdkLib 'um\x64\kernel32.Lib' $WinSdkLibDir
$ucrt      = Find-WinSdkLib 'ucrt\x64\ucrt.lib'   $WinSdkLibDir

$missing = @()
if (-not $mlirOpt)   { $missing += 'mlir-opt.exe' }
if (-not $mlirTrans) { $missing += 'mlir-translate.exe' }
if (-not $llc -and -not $llvmCDll) { $missing += 'llc.exe (or LLVM-C.dll)' }
if (-not $lldLink)   { $missing += 'lld-link.exe' }
if (-not $k32)       { $missing += 'Windows SDK um\x64\kernel32.Lib' }
if (-not $ucrt)      { $missing += 'Windows SDK ucrt\x64\ucrt.lib' }
if ($missing.Count -gt 0) {
    throw ("Missing required LLVM/MLIR or Windows SDK tools: {0}. Pass -LlvmDir <path> (and -MlirDir <path> if separate) or ensure tools are on PATH." -f ($missing -join ', '))
}

Write-Host "Using mlir-opt:       $mlirOpt"
Write-Host "Using mlir-translate: $mlirTrans"
Write-Host ("Using codegen:        " + $(if ($llc) { $llc } else { "LLVM-C.dll ($llvmCDll)" }))
Write-Host "Using lld-link:       $lldLink"

$outDir = Split-Path -Parent $OutExe
if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}
$workDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_mlir_bootstrap_" + $PID + "_" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $workDir -Force | Out-Null

$swTotal = [System.Diagnostics.Stopwatch]::StartNew()
try {
    $rawMlir = $MlirPath
    if ($MlirPath.EndsWith('.gz', [System.StringComparison]::OrdinalIgnoreCase)) {
        $rawMlir = Join-Path $workDir 'clef.mlir'
        $inFs = [System.IO.File]::OpenRead($MlirPath)
        $outFs = [System.IO.File]::Create($rawMlir)
        try {
            $gz = New-Object System.IO.Compression.GZipStream($inFs, [System.IO.Compression.CompressionMode]::Decompress)
            try { $gz.CopyTo($outFs) } finally { $gz.Dispose() }
        } finally {
            $outFs.Dispose()
            $inFs.Dispose()
        }
    }
    if (-not $SkipHashCheck) {
        Verify-MlirHash -GzOrMlirPath $MlirPath -UncompressedMlirPath $rawMlir
    }

    $optBc     = Join-Path $workDir 'clef.opt.bc.mlir'
    $rawLl     = Join-Path $workDir 'clef.raw.ll'
    $patchedLl = Join-Path $workDir 'clef.ll'
    $objPath   = Join-Path $workDir 'clef.obj'

    Write-Host '[1/5] mlir-opt (lowering MLIR dialects -> LLVM dialect bytecode)...'
    $pipeline = 'builtin.module(expand-strided-metadata,lower-affine,convert-vector-to-llvm,convert-scf-to-cf,convert-cf-to-llvm{index-bitwidth=64},finalize-memref-to-llvm{index-bitwidth=64},convert-math-to-llvm,convert-index-to-llvm{index-bitwidth=64},convert-arith-to-llvm{index-bitwidth=64},convert-func-to-llvm{index-bitwidth=64},reconcile-unrealized-casts)'
    & $mlirOpt --mlir-disable-threading --verify-each=false "--pass-pipeline=$pipeline" --emit-bytecode $rawMlir -o $optBc
    if ($LASTEXITCODE -ne 0) { throw "mlir-opt failed (exit $LASTEXITCODE)" }

    Write-Host '[2/5] mlir-translate (--mlir-to-llvmir)...'
    & $mlirTrans --mlir-to-llvmir $optBc -o $rawLl
    if ($LASTEXITCODE -ne 0) { throw "mlir-translate failed (exit $LASTEXITCODE)" }

    Write-Host '[3/5] Patching Windows PE runtime & entry stubs into LLVM IR...'
    Patch-LlvmIrWindows -InPath $rawLl -OutPath $patchedLl -TargetTriple $Triple

    Write-Host "[4/5] Emitting native object ($Triple / $Cpu / -O$OptLevel)..."
    if ($llc) {
        & $llc -filetype=obj "-O$OptLevel" "-mtriple=$Triple" "-mcpu=$Cpu" $patchedLl -o $objPath
        if ($LASTEXITCODE -ne 0) { throw "llc failed (exit $LASTEXITCODE)" }
    } else {
        Emit-ObjViaLlvmCDll -DllPath $llvmCDll -LlPath $patchedLl -TargetTriple $Triple -TargetCpu $Cpu -ObjPath $objPath -OptLvl $OptLevel
    }

    Write-Host '[5/5] Direct linking with lld-link (zero Clang driver)...'
    & $lldLink /Brepro /machine:x64 /entry:composer_entry /subsystem:console /nodefaultlib /stack:8388608,8388608 "/out:$OutExe" $objPath $k32 $ucrt
    if ($LASTEXITCODE -ne 0) { throw "lld-link failed (exit $LASTEXITCODE)" }

    $swTotal.Stop()
    $outSize = (Get-Item -LiteralPath $OutExe).Length
    $outSha  = (Get-FileHash -Algorithm SHA256 -LiteralPath $OutExe).Hash
    Write-Host ("Bootstrapped Clef compiler: {0} ({1:N0} bytes, SHA-256={2}) in {3:N1}s" -f $OutExe, $outSize, $outSha, $swTotal.Elapsed.TotalSeconds)

    if ($Dogfood) {
        $fidproj = Join-Path (Split-Path -Parent $PSScriptRoot) 'src\Composer.fidproj'
        if (-not (Test-Path -LiteralPath $fidproj)) {
            throw "Cannot dogfood: $fidproj not found"
        }
        Write-Host '[Dogfood 1/2] Checking Composer.fidproj with freshly bootstrapped compiler...'
        $chkOut = & $OutExe compile $fidproj --check-only --analysis --no-cache 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0 -or ($chkOut -notmatch 'sat:\s*0\b')) {
            Write-Host $chkOut
            throw "Dogfood check failed (exit=$LASTEXITCODE)"
        }
        Write-Host ($chkOut.Trim())

        Write-Host '[Dogfood 2/2] Self-compiling Composer.fidproj to Stage-2 native binary...'
        $stage2 = Join-Path $workDir 'clef-dogfood-stage2.exe'
        & $OutExe compile $fidproj --no-cache -o $stage2
        if ($LASTEXITCODE -ne 0) { throw "Dogfood Stage-2 self-compile failed (exit $LASTEXITCODE)" }
        $s2Sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $stage2).Hash
        Write-Host ("Dogfood Stage-2 verified: {0:N0} bytes, SHA-256={1} (matches Stage-1: {2})" -f (Get-Item -LiteralPath $stage2).Length, $s2Sha, ($s2Sha -eq $outSha))
    }

    if ($Install) {
        $binDir = Join-Path $env:LOCALAPPDATA 'Clef\bin'
        if (-not (Test-Path -LiteralPath $binDir)) { New-Item -ItemType Directory -Path $binDir -Force | Out-Null }
        foreach ($name in @('clef.exe', 'clefx.exe', 'clef-lsp.exe')) {
            $dst = Join-Path $binDir $name
            $bak = $dst + '.old'
            if (Test-Path -LiteralPath $bak) { try { Remove-Item -LiteralPath $bak -Force } catch {} }
            try { Copy-Item -LiteralPath $OutExe -Destination $dst -Force }
            catch {
                if (Test-Path -LiteralPath $dst) { Move-Item -LiteralPath $dst -Destination $bak -Force }
                Copy-Item -LiteralPath $OutExe -Destination $dst -Force
            }
        }
        Write-Host "Installed pure-Clef binaries to $binDir (clef.exe, clefx.exe, clef-lsp.exe)"
        $coreSrc = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'clef\src\Clef.Core'
        if (Test-Path -LiteralPath (Join-Path $coreSrc 'Clef.Core.fidproj')) {
            $coreDst = Join-Path $env:LOCALAPPDATA 'Clef\core'
            if (-not (Test-Path -LiteralPath $coreDst)) { New-Item -ItemType Directory -Path $coreDst -Force | Out-Null }
            Get-ChildItem -LiteralPath $coreDst -Filter '*.clef' -ErrorAction SilentlyContinue | Remove-Item -Force
            Copy-Item -Path (Join-Path $coreSrc 'Clef.Core.fidproj') -Destination $coreDst -Force
            Copy-Item -Path (Join-Path $coreSrc '*.clef') -Destination $coreDst -Force
            Write-Host "Installed Clef.Core prelude to $coreDst"
        }
    }
} finally {
    if ($KeepTemps) {
        Write-Host "Kept temporary build artifacts in: $workDir"
    } else {
        Remove-Item -LiteralPath $workDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
