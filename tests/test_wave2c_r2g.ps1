# Wave 2C Locked Red-to-Green Acceptance Battery
# Covers:
#   2C.1 — String.byteLength / String.charLength / String.isEmpty / String.tryItem / String.indexOf /
#          String.ofChars / String.toChars / String.tryFromBytes (UTF-8 validation + snapshot isolation) (Set 0219)
#   2C.2 — String.ofInt / String.ofFloat / ParseError / Int.parse / Float.parse (Set 0237)
#   2C.3 — String as immutable array<char>: s.[i], s.[lo..hi], c :: rest, [ a; b; c ], for c in s, s.[0] <- 'x' CCS8020 (Set 0068)
#   2C.4 — Arena.allocAligned, Arena.tryAlloc*, arena.floor sentinel, &arena, post-reset invalidation CLEF7027 (Set 0223)

param([string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'))
$ErrorActionPreference = 'Continue'
$tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ("clef-wave2c-r2g-" + [Guid]::NewGuid().ToString("N"))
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

function Run-Jsir([string]$Name, [string]$Source, [string]$ExpectOut = "JSIR_OK") {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    $mjs  = Join-Path $tmpRoot ($Name + ".mjs")
    [IO.File]::WriteAllText($file, $Source.Replace('[<EntryPoint>]', ''), [Text.UTF8Encoding]::new($false))
    $buildOut = & $ClefExe compile $file --target jsir --no-cache -o $mjs 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Name (jsir compile failed, exit=$LASTEXITCODE):`n$buildOut"
        $script:failed++
        return
    }
    $nodeOut = (& node --input-type=module -e 'import {pathToFileURL} from "node:url"; const m = await import(pathToFileURL(process.argv[1])); process.exitCode = m.main([]);' $mjs 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -and $nodeOut.Contains($ExpectOut)) {
        Write-Host "[PASS] $Name (Node.js: $nodeOut)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $Name (node rc=$LASTEXITCODE out='$nodeOut')"
        $script:failed++
    }
}

try {
    # --- 2C.1: String length semantics, UTF-8 ops & snapshot byte conversions (Set 0219) ---

    Run-Native "T1a_E2E_StringByteVsCharLengthNative" @"
module T1a
[<EntryPoint>]
let main (_: string array) : int =
    let s = "Hello, 世界!"
    let bLen = String.byteLength s
    let cLen = String.charLength s
    let em = String.isEmpty ""
    let nonEm = String.isEmpty s
    if bLen = 14 && cLen = 10 && em && not nonEm then 0 else 1
"@

    Run-Jsir "T1b_E2E_StringByteVsCharLengthJsir" @"
module T1b
[<EntryPoint>]
let main (_: string array) : int =
    let s = "Hello, 世界!"
    let e = "😀"
    let ok =
        String.byteLength s = 14 &&
        String.charLength s = 10 &&
        String.byteLength e = 4 &&
        String.charLength e = 1 &&
        String.isEmpty "" &&
        not (String.isEmpty s)
    if ok then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "T1c_E2E_StringTryFromBytesValidAndInvalid" @"
module T1c
[<EntryPoint>]
let main (_: string array) : int =
    let b1 : int array = Array.zeroCreate 2
    b1.[0] <- 72
    b1.[1] <- 105
    let r1 = String.tryFromBytes b1
    b1.[0] <- 65
    let ok1 = match r1 with | Some s -> s = "Hi" | None -> false
    let r2 = String.tryFromBytes [ 228; 184; 150 ]
    let ok2 = match r2 with | Some s -> s = "世" | None -> false
    let rBad1 = String.tryFromBytes [ 255 ]
    let rBad2 = String.tryFromBytes [ 192; 128 ]
    let rBad3 = String.tryFromBytes [ 237; 160; 128 ]
    let rBad4 = String.tryFromBytes [ 228; 184 ]
    let okBad = Option.isNone rBad1 && Option.isNone rBad2 && Option.isNone rBad3 && Option.isNone rBad4
    let orig = "Hello"
    let snap = String.toBytes orig
    snap.[0] <- 88
    let okSnap = orig = "Hello"
    if ok1 && ok2 && okBad && okSnap then 0 else 1
"@

    Run-Jsir "T1d_E2E_StringTryFromBytesJsir" @"
module T1d
[<EntryPoint>]
let main (_: string array) : int =
    let b1 : int array = Array.zeroCreate 2
    b1.[0] <- 72
    b1.[1] <- 105
    let r1 = String.tryFromBytes b1
    b1.[0] <- 65
    let ok1 = match r1 with | Some s -> s = "Hi" | None -> false
    let r2 = String.tryFromBytes [ 228; 184; 150 ]
    let ok2 = match r2 with | Some s -> s = "世" | None -> false
    let okBad =
        Option.isNone (String.tryFromBytes [ 255 ]) &&
        Option.isNone (String.tryFromBytes [ 192; 128 ]) &&
        Option.isNone (String.tryFromBytes [ 237; 160; 128 ])
    if ok1 && ok2 && okBad then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "T1e_E2E_StringTryItemIndexOfOfChars" @"
module T1e
[<EntryPoint>]
let main (_: string array) : int =
    let s = "Hello, 世界!"
    let okItem =
        (match String.tryItem 7 s with | Some c -> c = '世' | None -> false) &&
        Option.isNone (String.tryItem 10 s) &&
        Option.isNone (String.tryItem (-1) s)
    let okIdx =
        (match String.indexOf '世' s with | Some i -> i = 7 | None -> false) &&
        Option.isNone (String.indexOf 'z' s)
    let built = String.ofChars [ 'a'; '世' ]
    let cs = String.toChars built
    let okChars = built = "a世" && cs.Length = 2 && cs.[0] = 'a' && cs.[1] = '世'
    if okItem && okIdx && okChars then 0 else 1
"@

    # --- 2C.2: String.ofInt / String.ofFloat / ParseError / Int.parse / Float.parse (Set 0237) ---

    Run-Native "T2a_E2E_StringOfIntAndOfFloatNative" @"
module T2a
[<EntryPoint>]
let main (_: string array) : int =
    let a = String.ofInt (-42)
    let b = String.ofInt 0
    let c = String.ofFloat 0.000001
    let d = String.ofFloat 3.5
    if a = "-42" && b = "0" && c = "0.000001" && d = "3.5" then 0 else 1
"@

    Run-Jsir "T2b_E2E_StringOfIntAndOfFloatJsir" @"
module T2b
[<EntryPoint>]
let main (_: string array) : int =
    let ok =
        String.ofInt (-42) = "-42" &&
        String.ofInt 0 = "0" &&
        String.ofFloat 0.000001 = "0.000001" &&
        String.ofFloat 3.5 = "3.5"
    if ok then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    # @spec-test: rule.string.numeric-format-supplied@0237, rule.interpolated-string.real-exponent-bounds@0195
    $realText = @'
module RealText
let exact (v: float) (expected: string) : bool =
    String.ofFloat v = expected && $"{v}" = expected

[<EntryPoint>]
let main (_: string array) : int =
    let ok =
        exact 0.0 "0.0" &&
        exact (-0.0) "0.0" &&
        exact (-42.0) "-42.0" &&
        exact 1.0e-7 "1e-7" &&
        exact 1.0e-6 "0.000001" &&
        exact 1.5e-6 "0.0000015" &&
        exact 1.0e20 "100000000000000000000.0" &&
        exact 1.0e21 "1e+21" &&
        exact 1.2345678901234567 "1.2345678901234567"
    if ok then
        Console.writeln "REAL_OK"
        0
    else 1
'@
    Run-Native "T2b_RealTextNative" $realText
    Run-Jsir "T2b_RealTextJsir" $realText "REAL_OK"

    Run-Native "T2c_E2E_IntParseNative" @"
module T2c
let checkRes (r: Result<int, ParseError>) (expectTag: int) (expectVal: int) : bool =
    match r with
    | Ok v -> expectTag = 0 && v = expectVal
    | Error Empty -> expectTag = 1
    | Error InvalidSyntax -> expectTag = 2
    | Error Overflow -> expectTag = 3

[<EntryPoint>]
let main (_: string array) : int =
    let ok =
        checkRes (Int.parse "42") 0 42 &&
        checkRes (Int.parse "-42") 0 (-42) &&
        checkRes (Int.parse "+7") 0 7 &&
        checkRes (Int.parse "0") 0 0 &&
        checkRes (Int.parse "9223372036854775807") 0 9223372036854775807 &&
        checkRes (Int.parse "") 1 0 &&
        checkRes (Int.parse "abc") 2 0 &&
        checkRes (Int.parse "-") 2 0 &&
        checkRes (Int.parse "12a") 2 0 &&
        checkRes (Int.parse "9223372036854775808") 3 0 &&
        checkRes (Int.parse "-9223372036854775809") 3 0
    if ok then 0 else 1
"@

    Run-Native "T2d_E2E_FloatParseNative" @"
module T2d
let checkF (r: Result<float, ParseError>) (expectTag: int) (expectVal: float) : bool =
    match r with
    | Ok v -> expectTag = 0 && v = expectVal
    | Error Empty -> expectTag = 1
    | Error InvalidSyntax -> expectTag = 2
    | Error Overflow -> expectTag = 3

[<EntryPoint>]
let main (_: string array) : int =
    let ok =
        checkF (Float.parse "3.5") 0 3.5 &&
        checkF (Float.parse "-1.25e2") 0 (-125.0) &&
        checkF (Float.parse "") 1 0.0 &&
        checkF (Float.parse "abc") 2 0.0 &&
        checkF (Float.parse "NaN") 2 0.0 &&
        checkF (Float.parse "Infinity") 2 0.0 &&
        checkF (Float.parse "1e99999") 3 0.0
    if ok then 0 else 1
"@

    Run-Jsir "T2e_E2E_IntAndFloatParseJsir" @"
module T2e
let checkI (r: Result<int, ParseError>) (tag: int) (v0: int) : bool =
    match r with
    | Ok v -> tag = 0 && v = v0
    | Error Empty -> tag = 1
    | Error InvalidSyntax -> tag = 2
    | Error Overflow -> tag = 3

let checkF (r: Result<float, ParseError>) (tag: int) (v0: float) : bool =
    match r with
    | Ok v -> tag = 0 && v = v0
    | Error Empty -> tag = 1
    | Error InvalidSyntax -> tag = 2
    | Error Overflow -> tag = 3

[<EntryPoint>]
let main (_: string array) : int =
    let ok =
        checkI (Int.parse "42") 0 42 &&
        checkI (Int.parse "") 1 0 &&
        checkI (Int.parse "abc") 2 0 &&
        checkI (Int.parse "9223372036854775808") 3 0 &&
        checkF (Float.parse "3.5") 0 3.5 &&
        checkF (Float.parse "") 1 0.0 &&
        checkF (Float.parse "abc") 2 0.0 &&
        checkF (Float.parse "1e99999") 3 0.0
    if ok then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "T2f_Neg_ParseErrorNonExhaustive" @"
module T2f
let f (e: ParseError) : int =
    match e with
    | Empty -> 0
[<EntryPoint>]
let main (_: string array) : int = f ParseError.Empty
"@ $false "CCS8483"

    # --- 2C.3: String as immutable array<char> (Set 0068) ---

    Run-Native "T3a_E2E_StringIndexAndSliceNative" @"
module T3a
[<EntryPoint>]
let main (_: string array) : int =
    let s = "世界!"
    let c0 = s.[0]
    let c1 = s.[1]
    let c2 = s.[2]
    let sl1 = s.[1..]
    let sl2 = s.[0..1]
    let sl3 = s.[..1]
    let slEmpty = s.[2..1]
    if c0 = '世' && c1 = '界' && c2 = '!' && sl1 = "界!" && sl2 = "世界" && sl3 = "世界" && slEmpty = "" then 0 else 1
"@

    Run-Native "T3b_E2E_StringConsAndArrayPatternsNative" @"
module T3b
let rec countChars (s: string) : int =
    match s with
    | _ :: rest -> 1 + countChars rest
    | _ -> 0

[<EntryPoint>]
let main (_: string array) : int =
    let s = "世界!"
    let okCons =
        match s with
        | c :: rest -> c = '世' && rest = "界!"
        | _ -> false
    let okArr =
        match s with
        | [ a; b; c ] -> a = '世' && b = '界' && c = '!'
        | _ -> false
    let okRec = countChars s = 3
    if okCons && okArr && okRec then 0 else 1
"@

    Run-Native "T3c_E2E_StringForLoopCharsNative" @"
module T3c
[<EntryPoint>]
let main (_: string array) : int =
    let s = "世界!"
    let mutable sum = 0
    let mutable cnt = 0
    for c in s do
        sum <- sum + int c
        cnt <- cnt + 1
    if cnt = 3 && sum = (int '世' + int '界' + int '!') then 0 else 1
"@

    Run-Jsir "T3d_E2E_StringIndexSliceConsForJsir" @"
module T3d
[<EntryPoint>]
let main (_: string array) : int =
    let s = "世界!"
    let okIdx = s.[0] = '世' && s.[1] = '界' && s.[2] = '!'
    let okSlice = s.[1..] = "界!" && s.[0..1] = "世界" && s.[2..1] = ""
    let okCons = match s with | c :: rest -> c = '世' && rest = "界!" | _ -> false
    let okArr = match s with | [ a; b; c ] -> a = '世' && b = '界' && c = '!' | _ -> false
    let mutable cnt = 0
    for c in s do
        if int c > 0 then cnt <- cnt + 1
    if okIdx && okSlice && okCons && okArr && cnt = 3 then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "T3e_Neg_StringElementAssignForbidden" @"
module T3e
[<EntryPoint>]
let main (_: string array) : int =
    let s = "abc"
    s.[0] <- 'x'
    0
"@ $false "CCS8020"

    # --- 2C.4: Arena.allocAligned, Arena.tryAlloc*, floor sentinel, &arena, CLEF7027 (Set 0223) ---

    # @spec-test: rule.arena.alloc-capacity-required@0223, rule.arena.floor-sentinel@0223
    function Test-ArenaCapacity([string]$Name, [string]$Body, [bool]$Fits) {
        $file = Join-Path $tmpRoot "capacity_$Name.clef"
        $ir = Join-Path $tmpRoot "capacity_$Name.mlir"
        $source = "module Capacity`nlet f (x: int) : int =`n    " + $Body.Replace(';', "`n    ")
        [IO.File]::WriteAllText($file, $source, [Text.UTF8Encoding]::new($false))
        $out = & $ClefExe compile $file --emit-ir --analysis --no-cache -o $ir 2>&1 | Out-String
        $accepted = $LASTEXITCODE -eq 0 -and (Test-Path $ir)
        $rejected = $LASTEXITCODE -ne 0 -and !(Test-Path $ir) -and $out.Contains('error[CCS8483] [ArenaCapacityUnsettled]')
        if (($Fits -and $accepted) -or (!$Fits -and $rejected)) {
            $script:passed++
            Write-Host "[PASS] capacity_$Name"
        } else {
            $script:failed++
            Write-Host "[FAIL] capacity_$Name (expected fit=$Fits) $out"
        }
    }

    Test-ArenaCapacity single 'let a = Arena.create 1;let v : View<int> = Arena.alloc a 1;v.Length' $true
    Test-ArenaCapacity oversize 'let a = Arena.create 1;let v : View<int> = Arena.alloc a 2;v.Length' $false
    Test-ArenaCapacity cumulative 'let a = Arena.create 1;let v : View<int> = Arena.alloc a 1;let u : View<int> = Arena.alloc a 1;v.Length + u.Length' $false
    Test-ArenaCapacity exactPair 'let a = Arena.create 2;let v : View<int> = Arena.alloc a 1;let u : View<int> = Arena.alloc a 1;v.Length + u.Length' $true
    Test-ArenaCapacity floor 'let a = Arena.createWithFloor 1 1;let v : View<int> = Arena.alloc a 1;v.Length' $false
    Test-ArenaCapacity floorFit 'let a = Arena.createWithFloor 2 1;let v : View<int> = Arena.alloc a 1;v.Length' $true
    Test-ArenaCapacity reset 'let a = Arena.create 10;let v : View<int> = Arena.alloc a 10;Arena.reset a;let u : View<int> = Arena.alloc a 10;u.Length' $true
    Test-ArenaCapacity floorReset 'let a = Arena.createWithFloor 10 1;let v : View<int> = Arena.alloc a 9;Arena.reset a;let u : View<int> = Arena.alloc a 10;u.Length' $false
    Test-ArenaCapacity alias 'let a = Arena.create 1;let b = a;let u : View<int> = Arena.alloc b 1;let v : View<int> = Arena.alloc a 1;u.Length + v.Length' $false
    Test-ArenaCapacity aliasFit 'let a = Arena.create 2;let b = a;let u : View<int> = Arena.alloc b 1;let v : View<int> = Arena.alloc a 1;u.Length + v.Length' $true
    Test-ArenaCapacity variable 'require (x >= 0);let a = Arena.create 16;let v : View<int> = Arena.alloc a x;v.Length' $false
    Test-ArenaCapacity affine 'require (x >= 0);require (x <= 100000);let a = Arena.create (2 * x + 8);let v : View<int> = Arena.alloc a x;let u : View<int> = Arena.alloc a x;v.Length + u.Length' $true
    Test-ArenaCapacity affineBad 'require (x >= 0);require (x <= 100000);let a = Arena.create x;let v : View<int> = Arena.alloc a x;let u : View<int> = Arena.alloc a x;v.Length + u.Length' $false
    Test-ArenaCapacity align 'let mutable a = Arena.create 2;let v : View<int> = Arena.alloc &a 1;let u : View<int> = Arena.allocAligned &a 1 16;v.Length + u.Length' $false
    Test-ArenaCapacity alignFit 'let mutable a = Arena.create 16;let v : View<int> = Arena.alloc &a 1;let u : View<int> = Arena.allocAligned &a 1 16;v.Length + u.Length' $true
    Test-ArenaCapacity scaleOver 'let a = Arena.create 1;let v : View<int> = Arena.alloc a 2305843009213693952;v.Length' $false
    Test-ArenaCapacity octets 'let a = Arena.create 1;let v : View<bool> = Arena.allocFill a 8 false;v.Length' $true
    Test-ArenaCapacity mixed 'let a = Arena.create 1;let v : View<bool> = Arena.allocFill a 1 false;let u : View<int> = Arena.allocInit a 1 (fun i -> i);v.Length + u.Length' $false
    # @spec-test: rule.match.other-arms-not-evaluated@0030, rule.arena.alloc-capacity-required@0223
    Test-ArenaCapacity branch 'let a = Arena.create 1;let y = if x = 0 then Arena.alloc a 1 else Arena.alloc a 1;y.Length' $true
    Test-ArenaCapacity branchOver 'let a = Arena.create 1;let y = if x = 0 then Arena.alloc a 1 else Arena.alloc a 2;y.Length' $false
    Test-ArenaCapacity branchTail 'let a = Arena.create 3;let y = if x = 0 then Arena.alloc a 1 else Arena.alloc a 2;let u : View<int> = Arena.alloc a 1;u.Length' $true
    Test-ArenaCapacity branchTailOver 'let a = Arena.create 2;let y = if x = 0 then Arena.alloc a 1 else Arena.alloc a 2;let u : View<int> = Arena.alloc a 1;u.Length' $false
    Test-ArenaCapacity branchNested 'let a = Arena.create 3;let y = if x = 0 then Arena.alloc a 2 elif x = 1 then Arena.alloc a 1 else Arena.alloc a 2;let u : View<int> = Arena.alloc a 1;u.Length' $true
    Test-ArenaCapacity branchNestedOver 'let a = Arena.create 3;let y = if x = 0 then Arena.alloc a 2 elif x = 1 then Arena.alloc a 3 else Arena.alloc a 1;let u : View<int> = Arena.alloc a 1;u.Length' $false
    Test-ArenaCapacity matchFit 'let a = Arena.create 3;let y = match x with | 0 -> Arena.alloc a 2 | 1 -> Arena.alloc a 1 | _ -> Arena.alloc a 2;let u : View<int> = Arena.alloc a 1;u.Length' $true
    Test-ArenaCapacity matchOver 'let a = Arena.create 3;let y = match x with | 0 -> Arena.alloc a 2 | 1 -> Arena.alloc a 3 | _ -> Arena.alloc a 2;let u : View<int> = Arena.alloc a 1;u.Length' $false
    Test-ArenaCapacity branchBoth 'let a = Arena.create 2;let y = if x = 0 then (Arena.alloc a 1, Arena.alloc a 1) else (Arena.alloc a 1, Arena.alloc a 1);0' $true
    Test-ArenaCapacity branchBothOver 'let a = Arena.create 1;let y = if x = 0 then (Arena.alloc a 1, Arena.alloc a 1) else (Arena.alloc a 1, Arena.alloc a 1);0' $false
    Test-ArenaCapacity guard 'let a = Arena.create 1;let y = if (Arena.alloc a 1).Length > x then Arena.alloc a 1 else Arena.alloc a 1;y.Length' $false
    Test-ArenaCapacity guardFit 'let a = Arena.create 2;let y = if (Arena.alloc a 1).Length > x then Arena.alloc a 1 else Arena.alloc a 1;y.Length' $true
    Test-ArenaCapacity matchGuard 'let a = Arena.create 1;let y = match x with | 0 when (Arena.alloc a 1).Length > x -> Arena.alloc a 1 | _ -> Arena.alloc a 1;y.Length' $false
    Test-ArenaCapacity matchGuardFit 'let a = Arena.create 2;let y = match x with | 0 when (Arena.alloc a 1).Length > x -> Arena.alloc a 1 | _ -> Arena.alloc a 1;y.Length' $true
    Test-ArenaCapacity separateChoices 'let a = Arena.create 1;let y = if x = 0 then Arena.alloc a 1 else Arena.alloc a 1;let z = if x <> 0 then Arena.alloc a 1 else Arena.alloc a 1;y.Length' $false
    Test-ArenaCapacity condReset 'let a = Arena.create 1;let v : View<int> = Arena.alloc a 1;if x > 0 then Arena.reset a;let u : View<int> = Arena.alloc a 1;u.Length' $false
    Test-ArenaCapacity try 'let mutable a = Arena.create 1;let _ = Arena.tryAlloc &a 1;let v : View<int> = Arena.alloc &a 1;v.Length' $false
    Test-ArenaCapacity byref 'let mutable a = Arena.create 1;let v : View<int> = Arena.alloc &a 1;v.Length' $true
    Test-ArenaCapacity from 'let b : int array = Array.zeroCreate 2;let mutable a = Arena.fromArray b;let v : View<int> = Arena.alloc &a 2;v.Length' $true
    Test-ArenaCapacity fromBad 'let b : int array = Array.zeroCreate 2;let mutable a = Arena.fromArray b;let v : View<int> = Arena.alloc &a 3;v.Length' $false
    Test-ArenaCapacity separate 'let a = Arena.create 1;let b = Arena.create 1;let u : View<int> = Arena.alloc b 1;let v : View<int> = Arena.alloc a 1;u.Length + v.Length' $true
    Test-ArenaCapacity init 'let a = Arena.create 1;let v : View<int> = Arena.allocInit a 2 (fun i -> i);v.Length' $false

    # @spec-test: rule.arena.try-alloc-supplied@0223
    Run-Native "T4_TryAllocLargeCount" @"
module HugeCount
[<EntryPoint>]
let main (_: string array) : int =
    let mutable a = Arena.create 2
    let mutable calls = 0
    let huge = Arena.tryAllocInit &a 2305843009213693952 (fun i -> calls <- calls + 1; i)
    let negative = Arena.tryAlloc &a (-1)
    if Option.isNone huge && Option.isNone negative && calls = 0 && Arena.remaining &a = 2 then 0 else 1
"@

    # @spec-test: rule.arena.reset-invalidates-views@0223, rule.scope.innermost@0046
    function Test-Reset([string]$Name, [string]$Body, [bool]$Valid = $false, [string]$Code = "CLEF7027") {
        $source = "module ResetCase`nlet f (x: int) : int =`n    " + $Body.Replace(';', "`n    ")
        Run-Check "reset_$Name" $source $Valid $Code
    }

    Test-Reset AliasReset 'let a = Arena.create 2;let v : View<int> = Arena.alloc a 2;let b = a;Arena.reset b;v.[0]'
    Test-Reset AliasSource 'let a = Arena.create 2;let b = a;let v : View<int> = Arena.alloc b 2;Arena.reset a;v.[0]'
    Test-Reset TwoAliases 'let a = Arena.create 2;let b = a;let c = b;let v : View<int> = Arena.alloc c 2;Arena.reset b;v.[0]'
    Test-Reset AliasFresh 'let a = Arena.create 2;let b = a;let v : View<int> = Arena.alloc b 2;Arena.reset a;let u : View<int> = Arena.alloc b 2;u.[0]' $true
    Test-Reset OtherAlias 'let a = Arena.create 2;let other = Arena.create 2;let b = other;let v : View<int> = Arena.alloc a 2;Arena.reset b;v.[0]' $true
    Test-Reset Shadowed 'let a = Arena.create 2;let v : View<int> = Arena.alloc a 2;let a = Arena.create 2;Arena.reset a;v.[0]' $true
    Test-Reset ConditionalAlias 'let a = Arena.create 2;let b = a;let v : View<int> = Arena.alloc a 2;if x > 0 then Arena.reset b;v.[0]'
    $columns = (0..71 | ForEach-Object { "let v$_ : View<int> = Arena.alloc a 1;" }) -join ''
    Test-Reset ManyViews "let a = Arena.create 128;${columns}Arena.reset a;v71.[0]"
    Test-Reset ManyViewsBeforeReset "let a = Arena.create 128;${columns}let saved = v71.[0];Arena.reset a;saved" $true
    $guards = (0..65 | ForEach-Object { ('    ' * $_) + "if x > $_ then;" }) -join ''
    $nested = $guards + ('    ' * 66) + 'Arena.reset a;'
    Test-Reset DeepReset "let a = Arena.create 2;let v : View<int> = Arena.alloc a 2;${nested}v.[0]"
    Test-Reset DeepOther "let a = Arena.create 2;let b = Arena.create 2;let v : View<int> = Arena.alloc b 2;${nested}v.[0]" $true

    Test-Reset NegativeFloor 'let a = Arena.createWithFloor 1 (-1);Arena.floor a' $false "CCS8350"
    Test-Reset CapacityOverflow 'let a = Arena.create 2305843009213693952;Arena.remaining a' $false "CCS8350"
    Test-ArenaCapacity badFloor 'let a = Arena.createWithFloor 1 2;Arena.floor a' $false
    Test-ArenaCapacity fullFloor 'let a = Arena.createWithFloor 2 2;Arena.floor a' $true

    Run-Native "T4a_E2E_ArenaAllocAlignedAndByRefNative" @"
module T4a
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 1024
    let v : View<int> = Arena.allocAligned &arena 64 16
    v.[0] <- 77
    let first = v.[0]
    let remBefore = Arena.remaining &arena
    Arena.reset &arena
    let remAfter = Arena.remaining &arena
    if first = 77 && remAfter > remBefore && remAfter = 1024 then 0 else 1
"@

    Run-Check "T4b_Neg_ArenaAllocAlignedBadAlign" @"
module T4b
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 128
    let v : View<int> = Arena.allocAligned &arena 16 3
    v.[0]
"@ $false "CCS8350"

    Run-Check "T4c_Neg_ArenaAllocAlignedFromArrayUnderAligned" @"
module T4c
[<EntryPoint>]
let main (_: string array) : int =
    let backing = Array.zeroCreate<int> 128
    let mutable arena = Arena.fromArray backing
    let v : View<int> = Arena.allocAligned &arena 16 64
    v.[0]
"@ $false "CCS8534"

    Run-Check "T4d_Neg_ArenaAllocAlignedNonZeroInhabited" @"
module T4d
type NonZero : struct = { Val: int } invariant (Val > 0)
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 128
    let v : View<NonZero> = Arena.allocAligned &arena 4 16
    v.[0].Val
"@ $false "CCS8530"

    Run-Native "T4e_E2E_ArenaTryAllocAllFourNative" @"
module T4e
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 16
    let ok1 =
        match Arena.tryAlloc &arena 8 with
        | Some v -> v.Length = 8 && v.[0] = 0
        | None -> false
    let remMid = Arena.remaining &arena
    let failTooBig = Option.isNone (Arena.tryAlloc &arena 100)
    let remUnchanged = Arena.remaining &arena = remMid
    let okFill =
        match Arena.tryAllocFill &arena 4 99 with
        | Some vf -> vf.Length = 4 && vf.[3] = 99
        | None -> false
    Arena.reset &arena
    let okInit =
        match Arena.tryAllocInit &arena 4 (fun i -> i * 10) with
        | Some vi -> vi.Length = 4 && vi.[3] = 30
        | None -> false
    let okAligned =
        match Arena.tryAllocAligned &arena 4 16 with
        | Some va -> va.Length = 4 && va.[0] = 0
        | None -> false
    let failAlignedTooBig = Option.isNone (Arena.tryAllocAligned &arena 100 16)
    if ok1 && failTooBig && remUnchanged && okFill && okInit && okAligned && failAlignedTooBig then 0 else 1
"@

    Run-Jsir "T4f_E2E_ArenaTryAllocJsir" @"
module T4f
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 16
    let ok1 = match Arena.tryAlloc &arena 8 with | Some v -> v.Length = 8 | None -> false
    let remMid = Arena.remaining &arena
    let failBig = Option.isNone (Arena.tryAlloc &arena 100) && Arena.remaining &arena = remMid
    let okFill = match Arena.tryAllocFill &arena 4 55 with | Some v -> v.[2] = 55 | None -> false
    Arena.reset &arena
    let okInit = match Arena.tryAllocInit &arena 4 (fun i -> i + 1) with | Some v -> v.[3] = 4 | None -> false
    let okAl = match Arena.tryAllocAligned &arena 4 16 with | Some v -> v.Length = 4 | None -> false
    if ok1 && failBig && okFill && okInit && okAl then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "T4g_E2E_ArenaFloorSentinelPreservedOnReset" @"
module T4g
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.createWithFloor 32 4
    let remInit = Arena.remaining &arena
    let fl = Arena.floor &arena
    let v : View<int> = Arena.alloc &arena 4
    v.[0] <- 42
    let remAfterAlloc = Arena.remaining &arena
    Arena.reset &arena
    let remAfterReset = Arena.remaining &arena
    if fl = 4 && remInit = 28 && remAfterAlloc = 24 && remAfterReset = 28 then 0 else 1
"@

    Run-Check "T4h_Neg_ArenaUseAfterResetRefused" @"
module T4h
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 64
    let v : View<int> = Arena.alloc &arena 4
    Arena.reset &arena
    v.[0]
"@ $false "CLEF7027"

    Run-Check "T4i_Neg_ArenaDerivedAliasUseAfterResetRefused" @"
module T4i
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 64
    let v : View<int> = Arena.alloc &arena 4
    let ro = View.asReadOnly v
    Arena.reset &arena
    ro.[0]
"@ $false "CLEF7027"

    # --- Red-Team Round 1: Astral UTF-8, numeric edge cases, & Arena borrow/control-flow ---

    Run-Native "RT1a_E2E_AstralEmojiUtf8Native" @"
module RT1a
[<EntryPoint>]
let main (_: string array) : int =
    let s = "a😀b"
    let okLen = String.byteLength s = 6 && String.charLength s = 3
    let okIdx = s.[0] = 'a' && s.[1] = '😀' && s.[1] = '\U0001F600' && s.[2] = 'b'
    let okSl = s.[1..2] = "😀b" && s.[1..1] = "😀" && s.[5..9] = ""
    let okCons = match "😀!" with | c :: rest -> c = '😀' && rest = "!" | _ -> false
    let okArr = match s with | [ a; b; c ] -> a = 'a' && b = '😀' && c = 'b' | _ -> false
    let mutable cnt = 0
    let mutable sum = 0
    for c in s do
        cnt <- cnt + 1
        sum <- sum + int c
    let okLoop = cnt = 3 && sum = (97 + 128512 + 98)
    let built = String.ofChars [ 'a'; '😀'; 'b' ]
    let cs = String.toChars built
    let okRt = built = s && cs.Length = 3 && cs.[1] = '😀'
    let okValid4 = match String.tryFromBytes [ 240; 159; 152; 128 ] with | Some e -> e = "😀" | None -> false
    let okEmpty = match String.tryFromBytes (Array.zeroCreate<int> 0) with | Some e -> e = "" | None -> false
    let okBad =
        Option.isNone (String.tryFromBytes [ 244; 144; 128; 128 ]) &&
        Option.isNone (String.tryFromBytes [ 240; 130; 130; 172 ]) &&
        Option.isNone (String.tryFromBytes [ -1 ]) &&
        Option.isNone (String.tryFromBytes [ 256 ])
    if okLen && okIdx && okSl && okCons && okArr && okLoop && okRt && okValid4 && okEmpty && okBad then 0 else 1
"@

    Run-Jsir "RT1b_E2E_AstralEmojiUtf8Jsir" @"
module RT1b
[<EntryPoint>]
let main (_: string array) : int =
    let s = "a😀b"
    let okLen = String.byteLength s = 6 && String.charLength s = 3
    let okIdx = s.[0] = 'a' && s.[1] = '😀' && s.[1] = '\U0001F600' && s.[2] = 'b'
    let okSl = s.[1..2] = "😀b" && s.[1..1] = "😀" && s.[5..9] = ""
    let okCons = match "😀!" with | c :: rest -> c = '😀' && rest = "!" | _ -> false
    let okArr = match s with | [ a; b; c ] -> a = 'a' && b = '😀' && c = 'b' | _ -> false
    let mutable cnt = 0
    let mutable sum = 0
    for c in s do
        cnt <- cnt + 1
        sum <- sum + int c
    let okLoop = cnt = 3 && sum = (97 + 128512 + 98)
    let built = String.ofChars [ 'a'; '😀'; 'b' ]
    let cs = String.toChars built
    let okRt = built = s && cs.Length = 3 && cs.[1] = '😀'
    let okValid4 = match String.tryFromBytes [ 240; 159; 152; 128 ] with | Some e -> e = "😀" | None -> false
    let okEmpty = match String.tryFromBytes (Array.zeroCreate<int> 0) with | Some e -> e = "" | None -> false
    let okBad =
        Option.isNone (String.tryFromBytes [ 244; 144; 128; 128 ]) &&
        Option.isNone (String.tryFromBytes [ 240; 130; 130; 172 ]) &&
        Option.isNone (String.tryFromBytes [ -1 ]) &&
        Option.isNone (String.tryFromBytes [ 256 ])
    if okLen && okIdx && okSl && okCons && okArr && okLoop && okRt && okValid4 && okEmpty && okBad then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Native "RT2a_E2E_ParseEdgeCasesNative" @"
module RT2a
let isOkInt (r: Result<int, ParseError>) (v0: int) : bool =
    match r with | Ok v -> v = v0 | Error _ -> false
let isErrInt (r: Result<int, ParseError>) (e0: ParseError) : bool =
    match r with | Ok _ -> false | Error e -> e = e0
let isOkFlt (r: Result<float, ParseError>) (v0: float) : bool =
    match r with | Ok v -> v = v0 | Error _ -> false
let isErrFlt (r: Result<float, ParseError>) (e0: ParseError) : bool =
    match r with | Ok _ -> false | Error e -> e = e0

[<EntryPoint>]
let main (_: string array) : int =
    let minI = -9223372036854775807 - 1
    let okI =
        isOkInt (Int.parse "-9223372036854775808") minI &&
        isOkInt (Int.parse "000000000000000000000042") 42 &&
        isOkInt (Int.parse "-0") 0 &&
        isErrInt (Int.parse " 42") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "42 ") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "+") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "1_000") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "0x10") ParseError.InvalidSyntax
    let okF =
        isOkFlt (Float.parse ".5") 0.5 &&
        isOkFlt (Float.parse "5.") 5.0 &&
        isOkFlt (Float.parse "0.0") 0.0 &&
        isOkFlt (Float.parse "-0.0") 0.0 &&
        isOkFlt (Float.parse "1e-99999") 0.0 &&
        isErrFlt (Float.parse "-1e99999") ParseError.Overflow &&
        isErrFlt (Float.parse "1e") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse "1e+") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse "1.2.3") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse ".") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse " 1.0") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse "1.0 ") ParseError.InvalidSyntax
    if okI && okF then 0 else 1
"@

    Run-Jsir "RT2b_E2E_ParseEdgeCasesJsir" @"
module RT2b
let isOkInt (r: Result<int, ParseError>) (v0: int) : bool =
    match r with | Ok v -> v = v0 | Error _ -> false
let isErrInt (r: Result<int, ParseError>) (e0: ParseError) : bool =
    match r with | Ok _ -> false | Error e -> e = e0
let isOkFlt (r: Result<float, ParseError>) (v0: float) : bool =
    match r with | Ok v -> v = v0 | Error _ -> false
let isErrFlt (r: Result<float, ParseError>) (e0: ParseError) : bool =
    match r with | Ok _ -> false | Error e -> e = e0

[<EntryPoint>]
let main (_: string array) : int =
    let okI =
        isOkInt (Int.parse "000000000000000000000042") 42 &&
        isOkInt (Int.parse "-0") 0 &&
        isErrInt (Int.parse " 42") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "42 ") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "+") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "1_000") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "0x10") ParseError.InvalidSyntax &&
        isErrInt (Int.parse "9223372036854775808") ParseError.Overflow &&
        isErrInt (Int.parse "-9223372036854775809") ParseError.Overflow
    let okF =
        isOkFlt (Float.parse ".5") 0.5 &&
        isOkFlt (Float.parse "5.") 5.0 &&
        isOkFlt (Float.parse "0.0") 0.0 &&
        isOkFlt (Float.parse "-0.0") 0.0 &&
        isOkFlt (Float.parse "1e-99999") 0.0 &&
        isErrFlt (Float.parse "-1e99999") ParseError.Overflow &&
        isErrFlt (Float.parse "1e") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse "1e+") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse "1.2.3") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse ".") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse " 1.0") ParseError.InvalidSyntax &&
        isErrFlt (Float.parse "1.0 ") ParseError.InvalidSyntax
    if okI && okF then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "RT3a_Neg_ArenaAllocOnInRefForbidden" @"
module RT3a
let bad (a: inref<Arena>) : int =
    let v : View<int> = Arena.alloc a 4
    v.[0]
[<EntryPoint>]
let main (_: string array) : int = 0
"@ $false "CCS8020"

    Run-Check "RT3b_Neg_ArenaResetOnInRefForbidden" @"
module RT3b
let bad (a: inref<Arena>) : unit =
    Arena.reset a
[<EntryPoint>]
let main (_: string array) : int = 0
"@ $false "CCS8020"

    Run-Native "RT3c_E2E_ArenaReadOnlyOpsOnInRefAllowed" @"
module RT3c
let inspect (a: inref<Arena>) : int =
    Arena.remaining a + Arena.floor a
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.createWithFloor 32 4
    if inspect &arena = 32 then 0 else 1
"@

    Run-Jsir "RT3d_E2E_ArenaNegLenAndFloorJsir" @"
module RT3d
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.createWithFloor 32 4
    let r0 = Arena.remaining &arena
    let f0 = Arena.floor &arena
    let negFail = Option.isNone (Arena.tryAlloc &arena (-1))
    let r1 = Arena.remaining &arena
    let okA = match Arena.tryAlloc &arena 8 with | Some v -> v.Length = 8 | None -> false
    Arena.reset &arena
    let r2 = Arena.remaining &arena
    if r0 = 28 && f0 = 4 && negFail && r1 = 28 && okA && r2 = 28 then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "RT3e_Neg_ArenaTryAllocAlignedBadAlign" @"
module RT3e
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 128
    match Arena.tryAllocAligned &arena 16 3 with
    | Some v -> v.[0]
    | None -> 0
"@ $false "CCS8350"

    Run-Check "RT3f_Neg_ArenaTryAllocMatchUseAfterReset" @"
module RT3f
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 64
    match Arena.tryAlloc &arena 4 with
    | Some v ->
        Arena.reset &arena
        v.[0]
    | None -> 0
"@ $false "CLEF7027"

    Run-Check "RT3g_Neg_ArenaConditionalResetInvalidates" @"
module RT3g
let f (cond: bool) : int =
    let mutable arena = Arena.create 64
    let v : View<int> = Arena.alloc &arena 4
    if cond then Arena.reset &arena
    v.[0]
[<EntryPoint>]
let main (_: string array) : int = f true
"@ $false "CLEF7027"

    Run-Check "RT3h_Neg_ArenaPreLoopViewInvalidatedByLoopReset" @"
module RT3h
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 64
    let v : View<int> = Arena.alloc &arena 4
    for i = 0 to 2 do
        Arena.reset &arena
    v.[0]
"@ $false "CLEF7027"

    Run-Check "RT3i_Neg_ArenaElemBorrowUseAfterReset" @"
module RT3i
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 64
    let v : View<int> = Arena.alloc &arena 4
    let r = View.itemRef v 0
    Arena.reset &arena
    r
"@ $false "CLEF7027"

    Run-Native "RT3j_E2E_ArenaLoopLocalResetAndReallocAllowed" @"
module RT3j
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 64
    let mutable acc = 0
    for i = 1 to 5 do
        let v : View<int> = Arena.alloc &arena 4
        v.[0] <- i * 10
        acc <- acc + v.[0]
        Arena.reset &arena
    let v2 : View<int> = Arena.alloc &arena 4
    v2.[0] <- 7
    let negNone = Option.isNone (Arena.tryAlloc &arena (-1))
    if acc = 150 && v2.[0] = 7 && negNone then 0 else 1
"@

    Run-Check "RT3k_Neg_ArenaAllocOnImmutableBindingByAmp" @"
module RT3k
[<EntryPoint>]
let main (_: string array) : int =
    let arena = Arena.create 64
    let v : View<int> = Arena.alloc &arena 4
    v.[0]
"@ $false "CCS8020"

    Run-Check "RT3l_Neg_ArenaAllocInitOnInRefForbidden" @"
module RT3l
let bad (a: inref<Arena>) : int =
    let v = Arena.allocInit a 4 (fun i -> i)
    v.[0]
[<EntryPoint>]
let main (_: string array) : int = 0
"@ $false "CCS8020"

    # --- Red-Team Round 2: Nested StrCons, multi-byte mix, independent arenas, callback-on-None ---

    Run-Native "RT4a_E2E_NestedStrConsAndMultiByteMixNative" @"
module RT4a
[<EntryPoint>]
let main (_: string array) : int =
    let s = "é世é😀é"
    let okLen = String.byteLength s = 13 && String.charLength s = 5
    let okIdx =
        (match String.indexOf 'é' s with | Some i -> i = 0 | None -> false) &&
        (match String.indexOf '😀' s with | Some i -> i = 3 | None -> false)
    let okNested =
        match s with
        | a :: b :: rest -> a = 'é' && b = '世' && rest = "é😀é"
        | _ -> false
    let emptyChars = String.toChars ""
    let emptyStr = String.ofChars emptyChars
    let okEmpty = emptyChars.Length = 0 && emptyStr = ""
    if okLen && okIdx && okNested && okEmpty then 0 else 1
"@

    Run-Jsir "RT4b_E2E_NestedStrConsAndMultiByteMixJsir" @"
module RT4b
[<EntryPoint>]
let main (_: string array) : int =
    let s = "é世é😀é"
    let okLen = String.byteLength s = 13 && String.charLength s = 5
    let okIdx =
        (match String.indexOf 'é' s with | Some i -> i = 0 | None -> false) &&
        (match String.indexOf '😀' s with | Some i -> i = 3 | None -> false)
    let okNested =
        match s with
        | a :: b :: rest -> a = 'é' && b = '世' && rest = "é😀é"
        | _ -> false
    let emptyChars = String.toChars ""
    let emptyStr = String.ofChars emptyChars
    let okEmpty = emptyChars.Length = 0 && emptyStr = ""
    if okLen && okIdx && okNested && okEmpty then Console.writeln "JSIR_OK" else Console.writeln "BAD"
    0
"@

    Run-Check "RT4c_Neg_ArenaSliceAliasUseAfterReset" @"
module RT4c
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 64
    let v : View<int> = Arena.alloc &arena 8
    let sl = v.[1..4]
    Arena.reset &arena
    sl.[0]
"@ $false "CLEF7027"

    Run-Check "RT4d_Neg_TwoArenasResetOneInvalidatesItsView" @"
module RT4d
[<EntryPoint>]
let main (_: string array) : int =
    let mutable a1 = Arena.create 64
    let mutable a2 = Arena.create 64
    let v1 : View<int> = Arena.alloc &a1 4
    let v2 : View<int> = Arena.alloc &a2 4
    Arena.reset &a1
    v1.[0] + v2.[0]
"@ $false "CLEF7027"

    Run-Native "RT4e_E2E_TwoArenasResetOtherPreservesFirstView" @"
module RT4e
[<EntryPoint>]
let main (_: string array) : int =
    let mutable a1 = Arena.create 64
    let mutable a2 = Arena.create 64
    let v1 : View<int> = Arena.alloc &a1 4
    let v2 : View<int> = Arena.alloc &a2 4
    v1.[0] <- 11
    v2.[0] <- 22
    let x2 = v2.[0]
    Arena.reset &a2
    if v1.[0] = 11 && x2 = 22 then 0 else 1
"@

    Run-Native "RT4f_E2E_TryAllocInitDoesNotInvokeCallbackOnExhaustion" @"
module RT4f
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 4
    let mutable calls = 0
    let r = Arena.tryAllocInit &arena 8 (fun i -> calls <- calls + 1; i)
    let okNone = Option.isNone r
    let okNoCalls = calls = 0
    let okRem = Arena.remaining &arena = 4
    let okAlNone = Option.isNone (Arena.tryAllocAligned &arena 8 64)
    let okRem2 = Arena.remaining &arena = 4
    if okNone && okNoCalls && okRem && okAlNone && okRem2 then 0 else 1
"@

    Run-Check "RT4g_Neg_ArenaTryAllocNonZeroInhabitedRefused" @"
module RT4g
type Pos : struct = { N: int } invariant (N > 0)
[<EntryPoint>]
let main (_: string array) : int =
    let mutable arena = Arena.create 64
    let r : Option<View<Pos>> = Arena.tryAlloc &arena 4
    if Option.isSome r then 1 else 0
"@ $false "CCS8530"

    Write-Host "`nSummary: passed=$passed failed=$failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
}
