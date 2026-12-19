param(
    [string]$ClefExe = "clef"
)
$ErrorActionPreference = "Stop"

$tmpRoot = Join-Path ([IO.Path]::GetTempPath()) ("clef-spine-gaps-r2g-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpRoot | Out-Null

$passed = 0
$failed = 0

function Run-Check([string]$Name, [string]$Source, [bool]$ExpectOk, [string]$ExpectCode = "") {
    $file = Join-Path $tmpRoot ($Name + ".clef")
    [IO.File]::WriteAllText($file, $Source, [Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $file --check-only --analysis --no-cache --diag-format json 2>&1 | Out-String
    $ec = $LASTEXITCODE
    if ($ExpectOk) {
        if ($ec -eq 0) {
            Write-Host "[PASS] $Name (accepted as expected)"
            $script:passed++
        } else {
            Write-Host "[FAIL] $Name (expected OK, got exit=$ec):`n$out"
            $script:failed++
        }
    } else {
        if ($ec -ne 0 -and ($ExpectCode -eq "" -or $out.Contains($ExpectCode))) {
            Write-Host "[PASS] $Name (rejected with $ExpectCode)"
            $script:passed++
        } else {
            Write-Host "[FAIL] $Name (expected exit!=0 containing '$ExpectCode', got exit=$ec):`n$out"
            $script:failed++
        }
    }
}

try {
    # Gap 1 (Set 0230): [<IncrementalCutoff>] retired -> CCS0040 / CLEF6003
    Run-Check "T1_Neg_IncrementalCutoffRetired" @"
module T1
[<IncrementalCutoff>]
let f (x: int) : int = x + 1
"@ $false "CCS0040"

    # Gap 1b (Set 0228): [<RpcPriority>] and [<SupervisedRpc>] retired -> CCS0040 / CLEF6003
    Run-Check "T2a_Neg_RpcPriorityRetired" @"
module T2a
[<RpcPriority>]
let g (x: int) : int = x
"@ $false "CCS0040"

    Run-Check "T2b_Neg_SupervisedRpcRetired" @"
module T2b
[<SupervisedRpc>]
let h (x: int) : int = x
"@ $false "CCS0040"

    # Gap 2 (Set 0018): literal tab (0x09) refused -> CLEF2009
    $tabSrc = "module T3`nlet f (x: int) : int =`n`tx + 1`n"
    Run-Check "T3_Neg_TabCharRefused" $tabSrc $false "CLEF2009"

    Run-Check "T3b_Pos_EscapedTabInStringAllowed" @"
module T3b
let s : string = "a\tb"
let main () : int = String.byteLength s
"@ $true

    $tabCmtSrc = "module T3c`n// comment`twith`ttab`nlet main () : int = 0`n"
    Run-Check "T3c_Pos_TabInLineCommentAllowed" $tabCmtSrc $true

    # Gap 3 (Set 0235): ref-return local escape refused -> CCS8023 / CLEF7003
    Run-Check "T4a_Neg_RefReturnLocalEscape" @"
module T4a
let bad () : byref<int> =
    let mutable n = 0
    &n
"@ $false "CCS8023"

    Run-Check "T4b_Neg_RefReturnCondLocalEscape" @"
module T4b
let badCond (r: byref<int>) (c: bool) : byref<int> =
    let mutable n = 0
    if c then r else &n
"@ $false "CCS8023"

    Run-Check "T4c_Neg_InRefReturnLocalEscape" @"
module T4c
let badIn () : inref<int> =
    let n = 42
    &n
"@ $false "CCS8023"

    Run-Check "T4d_Pos_RefReturnInputParam" @"
module T4d
let idRef (r: byref<int>) : byref<int> = r
let pickRef (a: byref<int>) (b: byref<int>) (c: bool) : byref<int> =
    if c then a else b
"@ $true

    Run-Check "T4e_Neg_RefReturnLocalFieldEscape" @"
module T4e
type Pair = { mutable First: int; mutable Second: int }
let badFld () : byref<int> =
    let mutable p = { First = 1; Second = 2 }
    &p.First
"@ $false "CCS8023"

    Run-Check "T4f_Neg_RefReturnAliasLocal" @"
module T4f
let badAlias () : byref<int> =
    let mutable n = 0
    let r = &n
    r
"@ $false "CCS8023"

    Run-Check "T4g_Neg_RefReturnByValParam" @"
module T4g
let badVal (x: int) : inref<int> = &x
"@ $false "CCS8023"

    Run-Check "T4h_Pos_RefReturnParamField" @"
module T4h
type Pair = { mutable First: int; mutable Second: int }
let firstRef (p: byref<Pair>) : byref<int> = &p.First
let firstInRef (p: inref<Pair>) : inref<int> = &p.First
"@ $true

    Run-Check "T4i_Neg_RefReturnInRefWidenField" @"
module T4i
type Pair = { mutable First: int; mutable Second: int }
let badWiden (p: inref<Pair>) : byref<int> = &p.First
"@ $false "CCS8022"

    Run-Check "T4j_Neg_RefReturnCopiedParamLocal" @"
module T4j
let badCopy (p: byref<int>) : byref<int> =
    let mutable copy = p
    &copy
"@ $false "CCS8023"

    Run-Check "T4k_Neg_RefReturnCallWithLocalRef" @"
module T4k
let idRef (r: byref<int>) : byref<int> = r
let badCall () : byref<int> =
    let mutable n = 0
    idRef &n
"@ $false "CCS8023"

    Run-Check "T4l_Neg_RefReturnShadowParam" @"
module T4l
let badShadow (p: byref<int>) : byref<int> =
    let mutable n = 0
    let p = &n
    p
"@ $false "CCS8023"

    Run-Check "T4m_Pos_RefReturnMatchInput" @"
module T4m
let pickMatch (a: byref<int>) (b: byref<int>) (c: bool) : byref<int> =
    match c with
    | true -> a
    | false -> b
"@ $true

    Run-Check "T4n_Neg_RefReturnMatchLocal" @"
module T4n
let badMatch (a: byref<int>) (c: bool) : byref<int> =
    let mutable n = 0
    match c with
    | true -> a
    | false -> &n
"@ $false "CCS8023"

    # Gap 4 (Set 0234): Atomic.load accepts inref<int> and &immut; Atomic.store refuses inref
    Run-Check "T5a_Pos_AtomicLoadInRef" @"
module T5a
let readInRef (r: inref<int>) : int = Atomic.Acquire.load r
let readImmut () : int =
    let x = 42
    Atomic.SeqCst.load &x
"@ $true

    Run-Check "T5b_Neg_AtomicStoreInRef" @"
module T5b
let badStore (r: inref<int>) : unit = Atomic.Release.store r 1
"@ $false "CCS8020"

    # Gap 5 (Set 0231): View.sameLength5 / View.disjointAll5 erased-only -> CCS8485 / CLEF5001
    Run-Check "T6a_Neg_ViewSameLength5AtRuntime" @"
module T6a
open Clef.Core.StructOfArrays
let bad (a: ReadOnlyView<int>) (b: ReadOnlyView<int>) (c: ReadOnlyView<int>) (d: ReadOnlyView<int>) (e: ReadOnlyView<int>) : bool =
    View.sameLength5 a b c d e
"@ $false "CCS8485"

    Run-Check "T6b_Pos_ViewSameLength5InContract" @"
module T6b
open Clef.Core.StructOfArrays
let ok (a: ReadOnlyView<int>) (b: ReadOnlyView<int>) (c: ReadOnlyView<int>) (d: ReadOnlyView<int>) (e: ReadOnlyView<int>) : int =
    require (View.sameLength5 a b c d e)
    a.Length
"@ $true

    Run-Check "T6c_Neg_ViewDisjointAll5AtRuntime" @"
module T6c
open Clef.Core.StructOfArrays
let bad (a: View<int>) (b: View<int>) (c: View<int>) (d: View<int>) (e: View<int>) : bool =
    View.disjointAll5 a b c d e
"@ $false "CCS8485"

    # Red-Team Round 1: Adversarial Ref-Return, Field-Borrow, Tab, Generic, Lambda, and ProofKernel Equivalence
    Run-Check "RT1_Neg_MultiHopCondAlias" @"
module RT1
let badMultiHop (p: byref<int>) (c: bool) : byref<int> =
    let mutable n = 0
    let r1 = if c then p else &n
    let r2 = r1
    r2
"@ $false "CCS8023"

    Run-Check "RT2_Neg_MatchPatShadowInRef" @"
module RT2
let badPatShadow (p: inref<int>) (x: int) : inref<int> =
    match x with
    | p -> &p
"@ $false "CCS8023"

    Run-Check "RT3a_Neg_NestedLocalFieldEscape" @"
module RT3a
type Inner = { mutable V: int }
type Outer = { mutable I: Inner }
let badNestedLocal () : byref<int> =
    let mutable o = { I = { V = 1 } }
    &o.I.V
"@ $false "CCS8023"

    Run-Check "RT3b_Neg_NestedByValParamEscape" @"
module RT3b
type Inner = { mutable V: int }
type Outer = { mutable I: Inner }
let badNestedByVal (o: Outer) : byref<int> = &o.I.V
"@ $false "CCS8023"

    Run-Check "RT3c_Pos_NestedByRefParamField" @"
module RT3c
type Inner = { mutable V: int }
type Outer = { mutable I: Inner }
let okNestedParam (o: byref<Outer>) : byref<int> = &o.I.V
"@ $true

    Run-Check "RT4a_Neg_LocalArrayElemRefEscape" @"
module RT4a
let badLocalArr () : byref<int> =
    let a : int array = Array.zeroCreate 4
    &a.[0]
"@ $false "CCS8023"

    Run-Check "RT4b_Pos_ParamViewElemRef" @"
module RT4b
let okParamView (v: View<int>) : byref<int> =
    require (v.Length > 0)
    &v.[0]
"@ $true

    Run-Check "RT5_Neg_GenericByValRefEscape" @"
module RT5
let badGeneric<'T> (x: 'T) : inref<'T> = &x
let main () : int =
    let r = badGeneric 42
    r
"@ $false "CCS8023"

    Run-Check "RT6_Neg_NestedLocalFnRefEscape" @"
module RT6
let outer () : int =
    let badLocal () : byref<int> =
        let mutable n = 1
        &n
    let r = badLocal ()
    r
"@ $false "CCS8023"

    Run-Check "RT7_Neg_InferredRetLocalRefEscape" @"
module RT7
let badInferred () =
    let mutable n = 0
    &n
"@ $false "CCS8023"

    Run-Check "RT8_Neg_ImmutFieldWidenToByRef" @"
module RT8
type RoPair = { First: int; Second: int }
let badImmutFld (p: byref<RoPair>) : byref<int> = &p.First
"@ $false "CCS8022"

    $tabMidSrc = "module RT9a`nlet`tx = 1`n"
    Run-Check "RT9a_Neg_TabMidLineRefused" $tabMidSrc $false "CLEF2009"

    $tabBlkCmtSrc = "module RT9b`n//{ block`tcomment }//`nlet main () : int = 0`n"
    Run-Check "RT9b_Pos_TabInBlockCommentAllowed" $tabBlkCmtSrc $true

    Run-Check "RT10_Pos_ProofKernelLetIfCalleeEnsure" @"
module RT10
let helper (x: int) : int =
    ensure fun r -> r >= 0 && r <= 2
    if x < 0 then 0 elif x > 2 then 2 else x

let formA (c: bool) (x: int) : int =
    ensure fun r -> r >= 0 && r <= 2
    let res = if c then helper x else 0
    res

let formB (c: bool) (x: int) : int =
    ensure fun r -> r >= 0 && r <= 2
    if c then
        let res = helper x
        res
    else 0
"@ $true

    # RT11: End-to-end native compile & execute for String.byteLength on escaped tab string ("a\tb" -> 3 bytes)
    $rt11Src = Join-Path $tmpRoot "RT11_ByteLen.clef"
    $rt11Exe = Join-Path $tmpRoot "RT11_ByteLen.exe"
    [IO.File]::WriteAllText($rt11Src, @"
module RT11_ByteLen
[<EntryPoint>]
let main (_argv: string array) : int =
    let s : string = "a\tb"
    if String.byteLength s = 3 then 0 else 1
"@, [Text.UTF8Encoding]::new($false))
    $rt11BuildOut = & $ClefExe compile $rt11Src --no-cache -o $rt11Exe 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] RT11_E2E_StringByteLength (compile failed):`n$rt11BuildOut"
        $script:failed++
    } else {
        & $rt11Exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[PASS] RT11_E2E_StringByteLength (compiled & returned 0 for String.byteLength `"a\tb`" = 3)"
            $script:passed++
        } else {
            Write-Host "[FAIL] RT11_E2E_StringByteLength (runtime exit=$LASTEXITCODE)"
            $script:failed++
        }
    }

    Write-Host "`nSummary: passed=$passed failed=$failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
}
