# Wave 3F Red-to-Green Acceptance & Adversarial Red-Team Suite
# Covers Sets 0084, 0100, 0158, 0122, 0123, 0137, 0141, 0146, 0151, 0152, 0153, 0218:
#   3F.1 Octet literals `"abc"B` and `'a'B` (Set 0084)
#   3F.2 User-defined infix & prefix operators (Sets 0100, 0158)
#   3F.3 Explicit type application `f<T1, _>` (Set 0122)
#   3F.4 `let inline` generic ops & `let rec inline` refusal (Sets 0123, 0137)
#   3F.5 Active patterns: single-case, partial, multi-case, parameterized, purity (Set 0141)
#   3F.6 Members, operator members, customEquality/customComparison, member constraints, member-level generics (Sets 0146, 0151, 0152, 0153, 0218)
# @spec-test: rule.literal.octet.string-type@0084, rule.literal.octet.character-type@0084
# @spec-test: rule.operator.name-in-parentheses@0100, rule.operator-definition.first-character@0100, rule.operator-definition.not-language-operator@0100
# @spec-test: rule.prefix-operator-definition.allowed@0158, rule.prefix-operator.is-application@0158, rule.prefix-operator.precedence@0158
# @spec-test: rule.type-application.adjacent@0122, rule.type-application.listed-only@0122, rule.type-application.argument-count@0122
# @spec-test: rule.inline.operand-generic@0123, rule.inline.requirement-carries@0123, rule.inline.not-recursive@0137
# @spec-test: rule.active-pattern.single-case@0141, rule.active-pattern.partial@0141, rule.active-pattern.multi-case@0141, rule.active-pattern.no-multi-case-partial@0141, rule.active-pattern.must-be-pure@0141
# @spec-test: rule.member.instance.call@0146, rule.member.static.call@0146, rule.member.no-field-or-case-clash@0146, rule.member.names-differ@0146
# @spec-test: rule.operator-member.binary@0151, rule.operator-member.unary@0151, rule.operator-member.excluded@0151, rule.operator-member.lookup@0151, rule.operator-member.unambiguous@0151
# @spec-test: rule.custom-equality.defines-eq@0152, rule.custom-equality.member-required@0152, rule.custom-equality.semantics@0152, rule.custom-comparison.member-required@0152, rule.custom-comparison.semantics@0152, rule.custom-comparison.supplies-equality@0152, rule.comparison-traits.valid-combinations@0152
# @spec-test: rule.member-constraint.satisfied@0153, rule.member-constraint.required@0153, rule.member-constraint.direct-call@0153, rule.member-constraint.with-closed-set@0153
# @spec-test: rule.member.positional-arguments@0218, rule.member.generic-parameters@0218

param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_wave3f_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null

$passed = 0
$failed = 0

function Run-CheckNeg([string]$name, [string]$code, [string]$expectedDiag, [string[]]$extraArgs = @()) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code)
    $out = (& $ClefExe compile $src --check-only --analysis --no-cache @extraArgs 2>&1) -join "`n"
    $ec = $LASTEXITCODE
    if ($ec -ne 0 -and $out -match $expectedDiag) {
        Write-Host "[PASS] $name (rejected with $expectedDiag)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected fail+$expectedDiag, got exit=$ec):`n$out"
        $script:failed++
    }
}

function Run-CheckPos([string]$name, [string]$code, [string[]]$extraArgs = @()) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code)
    $out = (& $ClefExe compile $src --check-only --analysis --no-cache @extraArgs 2>&1) -join "`n"
    $ec = $LASTEXITCODE
    if ($ec -eq 0 -and $out -notmatch '\b[1-9]\d*\s+violated\b' -and $out -notmatch 'sat:\s*[1-9]') {
        Write-Host "[PASS] $name (accepted)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected accept, got exit=$ec):`n$out"
        $script:failed++
    }
}

function Run-E2ENative([string]$name, [string]$code, [string]$expectedOut = "") {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    $exe = Join-Path $dir "Test.exe"
    [System.IO.File]::WriteAllText($src, $code)
    $cout = (& $ClefExe compile $src --analysis --no-cache -o $exe 2>&1) -join "`n"
    $cec = $LASTEXITCODE
    if ($cec -ne 0 -or -not (Test-Path $exe)) {
        Write-Host "[FAIL] $name (compile failed exit=$cec):`n$cout"
        $script:failed++
        return
    }
    $rout = (& $exe 2>&1) -join "`n"
    $rec = $LASTEXITCODE
    if ($rec -eq 0 -and ($expectedOut -eq "" -or $rout.Trim() -eq $expectedOut)) {
        Write-Host "[PASS] $name (native compile & run OK)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (native run exit=$rec, expected='$expectedOut', got='$($rout.Trim())')"
        $script:failed++
    }
}

function Run-E2EJsir([string]$name, [string]$code, [string]$expectedOut) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    $js = Join-Path $dir "Test.mjs"
    [System.IO.File]::WriteAllText($src, $code)
    $cout = (& $ClefExe compile $src --target jsir --analysis --no-cache -o $js 2>&1) -join "`n"
    $cec = $LASTEXITCODE
    if ($cec -ne 0 -or -not (Test-Path $js)) {
        Write-Host "[FAIL] $name (JSIR compile failed exit=$cec):`n$cout"
        $script:failed++
        return
    }
    $rout = (& node $js 2>&1) -join "`n"
    $rec = $LASTEXITCODE
    if ($rec -eq 0 -and $rout.Trim() -eq $expectedOut) {
        Write-Host "[PASS] $name (JSIR compile & run OK)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (JSIR run exit=$rec, expected='$expectedOut', got='$($rout.Trim())')"
        $script:failed++
    }
}

function Run-E2EBoth([string]$name, [string]$code, [string]$expectedOut) {
    Run-E2ENative "${name}_native" $code $expectedOut
    Run-E2EJsir "${name}_jsir" $code $expectedOut
}

Write-Host "=== Wave 3F.1: Octet Literals (Set 0084) ==="

Run-E2EBoth "3f1_octet_literals_e2e" @'
let classify (b: int) : int =
    match b with
    | 'a'B -> 1
    | '\n'B -> 2
    | '\255'B -> 3
    | _ -> 0

let main () : int =
    let bs : array<int> = "abc"B
    let empty : array<int> = ""B
    let c : int = 'a'B
    let eq = bs = [97; 98; 99]
    let esc = "\n\065\255"B
    Console.writeln $"{bs.Length},{bs.[0]},{bs.[2]},{empty.Length},{c},{eq},{esc.[0]},{esc.[1]},{esc.[2]},{classify 'a'B},{classify 10},{classify 255},{classify 65}"
    0
'@ "3,97,99,0,97,true,10,65,255,1,2,3,0"

Run-CheckNeg "3f1_octet_non_ascii_str_neg" @'
let x = "é"B
let main () : int = 0
'@ "CLEF2008"

Run-CheckNeg "3f1_octet_non_ascii_char_neg" @'
let x = 'é'B
let main () : int = 0
'@ "CLEF2008"

Write-Host "=== Wave 3F.2: User-Defined Infix & Prefix Operators (Sets 0100, 0158) ==="

Run-E2EBoth "3f2_custom_infix_and_prefix_ops_e2e" @'
let (+++) (a: int) (b: int) : int = a * 10 + b
let ( *+* ) (a: int) (b: int) : int = a * b + 1
let rec (^^) (a: int) (n: int) : int =
    if n <= 0 then 1
    else a * (a ^^ (n - 1))

let (!!) (x: int) : int = x * 2
let (~~) (x: int) : int = x + 10
let (!?) (x: int) : bool = x > 0
let inc (x: int) : int = x + 1

let main () : int =
    let r1 = 2 +++ 3
    let r2 = (+++) 4 5
    // Precedence: `*+*` binds tighter than `+`
    let r3 = 1 + 2 *+* 3
    let r4 = 2 ^^ 5
    let r5 =
        let (+++) (x: int) (y: int) : int = x + y + 100
        2 +++ 3
    let r6 = !!21
    let r7 = (!!) 7
    let r8 = inc !!3
    let r9 = ~~5
    let r10 = !?3
    Console.writeln $"{r1},{r2},{r3},{r4},{r5},{r6},{r7},{r8},{r9},{r10}"
    0
'@ "23,45,8,32,105,42,14,7,15,true"

Run-CheckNeg "3f2_redef_lang_op_plus_neg" @'
let (+) (a: int) (b: int) : int = a - b
let main () : int = 0
'@ "CLEF4034"

Run-CheckNeg "3f2_redef_lang_op_pipe_neg" @'
let (|>) (a: int) (b: int) : int = a + b
let main () : int = 0
'@ "CLEF4034"

Run-CheckNeg "3f2_redef_lang_op_bnot_neg" @'
let (~~~) (x: int) : int = x
let main () : int = 0
'@ "CLEF4034"

Run-CheckNeg "3f2_bad_first_char_neg" @'
let ($+) (a: int) (b: int) : int = a + b
let main () : int = 0
'@ "CLEF4033"

Run-CheckNeg "3f2_bang_eq_refused_neg" @'
let (!=) (a: int) (b: int) : bool = a <> b
let main () : int = 0
'@ "CLEF4033"

Write-Host "=== Wave 3F.3: Explicit Type Application f<T1, _> (Set 0122) ==="

Run-E2EBoth "3f3_type_application_wildcard_e2e" @'
let id<'a> (x: 'a) : 'a = x
let pr<'a, 'b> (x: 'a) (y: 'b) : 'a * 'b = (x, y)

let main () : int =
    let a = id<int> 42
    let f = id<int>
    let b = f 7
    let p1 = pr<int, _> 1 "hi"
    let p2 = pr<_, string> 9 "ok"
    let (x1, s1) = p1
    let (x2, s2) = p2
    Console.writeln $"{a},{b},{x1},{s1},{x2},{s2}"
    0
'@ "42,7,1,hi,9,ok"

Run-CheckNeg "3f3_tyapp_no_list_neg" @'
let f (x: int) : int = x + 1
let main () : int =
    let r = f<int> 3
    r
'@ "CLEF4026"

Run-CheckNeg "3f3_tyapp_wrong_arity_neg" @'
let id<'a> (x: 'a) : 'a = x
let main () : int =
    let r = id<int, string> 3
    r
'@ "CLEF4025"

Write-Host "=== Wave 3F.4: Inline Definitions & Recursive Inline Refusal (Sets 0123, 0137) ==="

Run-E2EBoth "3f4_inline_generic_ops_e2e" @'
measure m

let inline double x = x + x
let inline square x = x * x
let inline twice x = double (double x)
let twiceInt x = double (double x)

let inline sumUpTo (n: int) : int =
    let rec loop (i: int) (acc: int) : int =
        if i <= 0 then acc else loop (i - 1) (acc + i)
    loop n 0

let main () : int =
    let a = double 2
    let b = double 1.5
    let c = double "ab"
    let d : float<m^2> = square 2.0<m>
    let e = twice 3
    let f = twice 1.5
    let g = twiceInt 5
    let h = sumUpTo 4
    Console.writeln $"{a},{b},{c},{float d},{e},{f},{g},{h}"
    0
'@ "4,3,abab,4,12,6,20,10"

Run-CheckNeg "3f4_rec_inline_refused_neg" @'
let rec inline countdown (n: int) : int =
    if n <= 0 then 0 else countdown (n - 1)
let main () : int = countdown 3
'@ "CLEF4027"

Run-CheckNeg "3f4_inline_rec_refused_neg" @'
let inline rec countdown (n: int) : int =
    if n <= 0 then 0 else countdown (n - 1)
let main () : int = countdown 3
'@ "CLEF4027"

Run-CheckNeg "3f4_inline_bad_type_neg" @'
let inline double x = x + x
let main () : int =
    let _ = double true
    0
'@ "CCS8003|CCS0001"

Write-Host "=== Wave 3F.5: Active Patterns (Set 0141) ==="

Run-E2EBoth "3f5_active_patterns_e2e" @'
let (|Abs|) (x: int) : int = if x < 0 then -x else x
let (|Pair|) (x: int) : int * int = (x, x * 2)
let (|Add|) (k: int) (x: int) : int = x + k
let (|Even|_|) (x: int) : Option<int> = if x % 2 = 0 then Some (x / 2) else None
let (|MultipleOf|_|) (n: int) (x: int) : Option<int> =
    if n <> 0 && x % n = 0 then Some (x / n) else None
let (|Neg|Zero|Pos|) (x: int) =
    if x < 0 then Neg (-x)
    elif x = 0 then Zero
    else Pos x
let (|C0|C1|C2|C3|C4|C5|C6|C7|) (x: int) =
    match x % 8 with
    | 0 -> C0
    | 1 -> C1
    | 2 -> C2
    | 3 -> C3
    | 4 -> C4
    | 5 -> C5
    | 6 -> C6
    | _ -> C7

let classifySign (x: int) : int =
    match x with
    | Neg n -> -100 - n
    | Zero -> 0
    | Pos n -> 100 + n

let classify8 (x: int) : int =
    match x with
    | C0 -> 0 | C1 -> 1 | C2 -> 2 | C3 -> 3 | C4 -> 4 | C5 -> 5 | C6 -> 6 | C7 -> 7

let main () : int =
    let (Abs a) = -7
    let (Pair (p1, p2)) = 5
    let rAdd = match 10 with | Add 5 n -> n
    let rEv = match 6 with | Even k -> k | _ -> -1
    let rOdd = match 7 with | Even k -> k | _ -> -1
    let rConj =
        match 12 with
        | MultipleOf 3 _ & MultipleOf 4 _ -> 1
        | _ -> 0
    let s1 = classifySign (-4)
    let s2 = classifySign 0
    let s3 = classifySign 9
    let c7 = classify8 15
    Console.writeln $"{a},{p1},{p2},{rAdd},{rEv},{rOdd},{rConj},{s1},{s2},{s3},{c7}"
    0
'@ "7,5,10,15,3,-1,1,-104,0,109,7"

Run-CheckNeg "3f5_multi_case_partial_neg" @'
let (|A|B|_|) (x: int) = if x = 0 then A else B
let main () : int = 0
'@ "CLEF4041"

Run-CheckNeg "3f5_impure_active_pattern_neg" @'
let (|Loud|) (x: int) : int =
    Console.writeln "side effect"
    x
let main () : int =
    let (Loud v) = 1
    v
'@ "CLEF4042"

Write-Host "=== Wave 3F.6: Members, Operator Members, Custom Eq/Cmp, Member Constraints & Member Generics ==="

Run-E2EBoth "3f6_members_ops_custom_cmp_constraints_e2e" @'
type Vec2 : struct =
    { X: float; Y: float }
    member this.LengthSq = this.X * this.X + this.Y * this.Y
    member this.Scale (s: float) = { X = this.X * s; Y = this.Y * s }
    member this.Speak () : string = "vec2"
    static member Zero = { X = 0.0; Y = 0.0 }
    static member (+) (a: Vec2, b: Vec2) = { X = a.X + b.X; Y = a.Y + b.Y }
    static member (*) (a: Vec2, s: float) = { X = a.X * s; Y = a.Y * s }
    static member (~-) (a: Vec2) = { X = -a.X; Y = -a.Y }
    static member Id<'T> (x: 'T) : 'T = x

type Vec3 : struct =
    { X: float; Y: float; Z: float }
    static member Zero = { X = 0.0; Y = 0.0; Z = 0.0 }

type Scalar : struct =
    { S: float }
    static member (*) (s: Scalar, v: Vec2) = { X = s.S * v.X; Y = s.S * v.Y }

type Id : customEquality, noComparison =
    { Raw: int; Tag: string }
    static member (=) (a: Id, b: Id) : bool = a.Raw = b.Raw

type RevInt : customComparison =
    { Val: int }
    static member CompareTo (a: RevInt, b: RevInt) : Comparison =
        if a.Val > b.Val then Comparison.Less
        elif a.Val < b.Val then Comparison.More
        else Comparison.Equal

let inline doubleVal x = x + x
let zeroOf<'a when 'a : (static member Zero : 'a)> () : 'a = 'a.Zero
let speakOf<'a when 'a : (member Speak : unit -> string)> (x: 'a) : string = x.Speak ()
let rec repeatAdd<'a when 'a : (static member (+) : 'a * 'a -> 'a)> (n: int) (x: 'a) : 'a =
    if n <= 1 then x else x + repeatAdd<'a> (n - 1) x
let originOf<'T when 'T : (Vec2 | Vec3) and 'T : (static member Zero : 'T)> () : 'T = 'T.Zero

let main () : int =
    let v1 = { X = 3.0; Y = 4.0 }
    let v2 = { X = 1.0; Y = 2.0 }
    let z = zeroOf<Vec2> ()
    let oz = originOf<Vec3> ()
    let sum = v1 + v2
    let sc1 = v1 * 2.0
    let sc2 = { S = 3.0 } * v2
    let neg = -v2
    let dbl = doubleVal v2
    let rep = repeatAdd<Vec2> 3 v2
    let id1 = { Raw = 5; Tag = "a" }
    let id2 = { Raw = 5; Tag = "b" }
    let id3 = { Raw = 6; Tag = "a" }
    let r1 = { Val = 10 }
    let r2 = { Val = 20 }
    let r3 = { Val = 10 }
    let mId = Vec2.Id<int> 99
    Console.writeln $"{v1.LengthSq},{z.X},{oz.Z},{sum.X},{sum.Y},{sc1.X},{sc2.Y},{neg.X},{dbl.X},{rep.Y},{speakOf<Vec2> v1},{id1 = id2},{id1 <> id3},{r1 < r2},{r2 < r1},{r1 = r3},{mId}"
    0
'@ "25,0,0,4,6,6,6,-1,2,6,vec2,true,true,false,true,true,99"

Run-CheckNeg "3f6_op_member_eq_without_custom_eq_neg" @'
type Bad =
    { X: int }
    static member (=) (a: Bad, b: Bad) : bool = a.X = b.X
let main () : int = 0
'@ "CLEF4038"

Run-CheckNeg "3f6_op_member_lt_excluded_neg" @'
type Bad =
    { X: int }
    static member (<) (a: Bad, b: Bad) : bool = a.X < b.X
let main () : int = 0
'@ "CLEF4038"

Run-CheckNeg "3f6_op_member_ambiguous_neg" @'
type A =
    { X: int }
    static member (+) (a: A, b: B) : int = a.X + b.Y
and B =
    { Y: int }
    static member (+) (a: A, b: B) : int = a.X - b.Y
let main () : int =
    let _ = { X = 1 } + { Y = 2 }
    0
'@ "CLEF4037"

Run-CheckNeg "3f6_custom_eq_alone_invalid_combo_neg" @'
type Bad : customEquality =
    { Raw: int }
    static member (=) (a: Bad, b: Bad) : bool = a.Raw = b.Raw
let main () : int = 0
'@ "CLEF4009"

Run-CheckNeg "3f6_no_eq_custom_cmp_invalid_combo_neg" @'
type Bad : noEquality, customComparison =
    { Raw: int }
    static member CompareTo (a: Bad, b: Bad) : Comparison = Comparison.Equal
let main () : int = 0
'@ "CLEF4009"

Run-CheckNeg "3f6_custom_eq_missing_member_neg" @'
type Bad : customEquality, noComparison = { Raw: int }
let main () : int = 0
'@ "CLEF4010"

Run-CheckNeg "3f6_custom_cmp_wrong_return_neg" @'
type Bad : customComparison =
    { Raw: int }
    static member CompareTo (a: Bad, b: Bad) : int = a.Raw - b.Raw
let main () : int = 0
'@ "CLEF4010"

Run-CheckNeg "3f6_member_constraint_not_met_call_neg" @'
let zeroOf<'a when 'a : (static member Zero : 'a)> () : 'a = 'a.Zero
let main () : int =
    let _ = zeroOf<string> ()
    0
'@ "CLEF3030"

Run-CheckNeg "3f6_member_constraint_closed_set_def_neg" @'
type Vec2 =
    { X: float; Y: float }
    static member Zero = { X = 0.0; Y = 0.0 }
let bad<'T when 'T : (Vec2 | string) and 'T : (static member Zero : 'T)> () : 'T = 'T.Zero
let main () : int = 0
'@ "CLEF3030"

Write-Host "=== Wave 3F Adversarial Red-Team Round 1 ==="

Run-E2EBoth "3f_rt1_octet_unannotated_triple_arith_e2e" @'
let main () : int =
    let empty = ""B
    let tri = """XY"""B
    let sum = 'a'B + 1
    Console.writeln $"{empty.Length},{tri.Length},{tri.[0]},{tri.[1]},{sum}"
    0
'@ "0,2,88,89,98"

Run-CheckNeg "3f_rt1_octet_triple_non_ascii_neg" @'
let x = """é"""B
let main () : int = 0
'@ "CLEF2008"

Run-CheckNeg "3f_rt1_octet_char_trigraph_256_neg" @'
let x = '\256'B
let main () : int = 0
'@ "CLEF2008"

Run-CheckNeg "3f_rt1_octet_char_unicode_esc_neg" @'
let x = '\u0041'B
let main () : int = 0
'@ "CLEF2008"

Run-E2EBoth "3f_rt1_ops_assoc_chain_hof_e2e" @'
let (~~~~) (x: int) : int = x + 3
let (!!) (x: int) : int = x * 2
let (^^) (a: int) (b: int) : int = a * 10 + b

let main () : int =
    let a = ~~~~10
    let b = !! !!5
    let c = !!(1 + 2)
    // `^` custom ops are right-associative: 1 ^^ (2 ^^ 3) = 1 ^^ 23 = 33
    let d = 1 ^^ 2 ^^ 3
    let xs = Array.map (!!) [1; 2; 3]
    Console.writeln $"{a},{b},{c},{d},{xs.[0]},{xs.[1]},{xs.[2]}"
    0
'@ "13,20,6,33,2,4,6"

Run-CheckNeg "3f_rt1_redef_bang_neg" @'
let (!) (x: int) : int = x
let main () : int = 0
'@ "CLEF4034"

Run-CheckNeg "3f_rt1_redef_tilde_neg" @'
let (~) (x: int) : int = x
let main () : int = 0
'@ "CLEF4033"

Run-E2EBoth "3f_rt1_tyapp_qualified_and_inline_multi_e2e" @'
module M =
    let pr<'a, 'b> (x: 'a) (y: 'b) : 'a * 'b = (x, y)

type V =
    { X: int }
    static member (~-) (a: V) : V = { X = -a.X }
    static member (~+) (a: V) : V = { X = a.X + 100 }
    static member (~~~) (a: V) : V = { X = ~~~a.X }

let inline addPair a b = a + b
let inline negIt x = -x

let main () : int =
    let (p1, p2) = M.pr<int, _> 7 "ok"
    let s1 = addPair 3 4
    let s2 = addPair 1.5 2.5
    let s3 = addPair "a" "b"
    let n1 = negIt 5
    let n2 = negIt 2.5
    let v = { X = 4 }
    let nv = negIt v
    let pv = +v
    let bv = ~~~v
    Console.writeln $"{p1},{p2},{s1},{s2},{s3},{n1},{n2},{nv.X},{pv.X},{bv.X}"
    0
'@ "7,ok,7,4,ab,-5,-2.5,-4,104,-5"

Run-CheckNeg "3f_rt1_non_inline_fixes_int_neg" @'
let inline double x = x + x
let twiceInt x = double x
let main () : int =
    let _ = twiceInt 1.5
    0
'@ "CCS0001"

Run-CheckNeg "3f_rt1_local_rec_inline_neg" @'
let main () : int =
    let rec inline f (n: int) : int = if n <= 0 then 0 else f (n - 1)
    f 3
'@ "CLEF4027"

Run-CheckNeg "3f_rt1_standalone_tyapp_arity_neg" @'
let id<'a> (x: 'a) : 'a = x
let main () : int =
    let f = id<int, string>
    0
'@ "CLEF4025"

Run-CheckNeg "3f_rt1_standalone_tyapp_nolist_neg" @'
let f (x: int) : int = x
let main () : int =
    let g = f<int>
    0
'@ "CLEF4026"

Run-CheckNeg "3f_rt1_qualified_tyapp_nolist_neg" @'
module M =
    let f (x: int) : int = x
let main () : int =
    let r = M.f<int> 1
    r
'@ "CLEF4026"

Run-CheckNeg "3f_rt1_qualified_tyapp_arity_neg" @'
module M =
    let id<'a> (x: 'a) : 'a = x
let main () : int =
    let r = M.id<int, string> 1
    r
'@ "CLEF4025"

Run-E2EBoth "3f_rt1_active_pat_guards_and_module_e2e" @'
module AP =
    let (|Even|_|) (x: int) : Option<int> = if x % 2 = 0 then Some (x / 2) else None
    let (|Both|OnlyA|OnlyB|) (p: int * int) =
        let (a, b) = p
        if a > 0 && b > 0 then Both (a, b)
        elif a > 0 then OnlyA a
        else OnlyB b

open AP

let testGuard (x: int) : int =
    match x with
    | Even k when k > 3 -> k
    | Even _ -> -1
    | _ -> 0

let main () : int =
    let g1 = testGuard 10
    let g2 = testGuard 4
    let g3 = testGuard 5
    let c1 = match (2 + 4) with | Even k -> k | _ -> 99
    let c2 = match (3 + 4) with | Even k -> k | _ -> 99
    let m1 = match (3, 4) with | Both (a, b) -> a + b | OnlyA a -> a | OnlyB b -> b
    let m2 = match (0, 9) with | Both (a, b) -> a + b | OnlyA a -> a | OnlyB b -> b
    Console.writeln $"{g1},{g2},{g3},{c1},{c2},{m1},{m2}"
    0
'@ "5,-1,0,3,99,7,9"

Run-CheckNeg "3f_rt1_multi_active_pat_non_exhaustive_neg" @'
let (|Neg|Zero|Pos|) (x: int) =
    if x < 0 then Neg (-x) elif x = 0 then Zero else Pos x
let f (x: int) : int =
    match x with
    | Neg n -> n
    | Zero -> 0
let main () : int = f 1
'@ "CCS8520|CLEF4043|NonExhaustive"

Run-E2EBoth "3f_rt1_enum_union_custom_eq_fn_field_and_or_constr_e2e" @'
type Color =
    | Red = 0
    | Blue = 1
    member this.IsRed : bool = this = Color.Red
    static member Default : Color = Color.Red

type Handler : customEquality, noComparison =
    { Key: int; Run: int -> int }
    static member (=) (a: Handler, b: Handler) : bool = a.Key = b.Key

type Tag : customEquality, customComparison =
    | Lo of int
    | Hi of int
    static member (=) (a: Tag, b: Tag) : bool =
        match a, b with
        | Lo x, Lo y -> x = y
        | Hi x, Hi y -> x = y
        | _ -> false
    static member CompareTo (a: Tag, b: Tag) : Comparison =
        let va = match a with | Lo x -> x | Hi x -> x + 100
        let vb = match b with | Lo x -> x | Hi x -> x + 100
        if va < vb then Comparison.Less elif va > vb then Comparison.More else Comparison.Equal

type Box : struct =
    { X: int }
    member this.Pair<'U> (u: 'U) : int * 'U = (this.X, u)
    static member (+) (a: Box, b: int) : Box = { X = a.X + b }

let rec repeatAdd<'a when 'a : (static member (+) : 'a * 'a -> 'a)> (n: int) (x: 'a) : 'a =
    if n <= 1 then x else x + repeatAdd<'a> (n - 1) x

let addEither<'a, 'b, 'c when ('a or 'b) : (static member (+) : 'a * 'b -> 'c)> (a: 'a) (b: 'b) : 'c = a + b

let main () : int =
    let c = Color.Default
    let h1 = { Key = 7; Run = fun x -> x + 1 }
    let h2 = { Key = 7; Run = fun x -> x * 2 }
    let h3 = { Key = 8; Run = fun x -> x }
    let t1 = Lo 5
    let t2 = Hi 1
    let cmp = compare t1 t2
    let isLess = cmp = Comparison.Less
    let b = { X = 10 }
    let (bx, bs) = b.Pair<string> "hi"
    let (bx2, bi) = b.Pair 42
    let rInt = repeatAdd<int> 4 5
    let rFlt = repeatAdd<float> 3 1.5
    let bSum = addEither<Box, int, Box> b 5
    Console.writeln $"{c.IsRed},{h1 = h2},{h1 <> h3},{t1 = Lo 5},{t1 <= t2},{t2 >= t1},{isLess},{bx},{bs},{bx2},{bi},{rInt},{rFlt},{bSum.X}"
    0
'@ "true,true,true,true,true,true,true,10,hi,10,42,20,4.5,15"

Run-CheckNeg "3f_rt1_op_member_and_excluded_neg" @'
type Bad =
    { X: int }
    static member (&&) (a: Bad, b: Bad) : bool = true
let main () : int = 0
'@ "CLEF4038"

Run-CheckNeg "3f_rt1_no_cmp_custom_cmp_combo_neg" @'
type Bad : noComparison, customComparison =
    { X: int }
    static member CompareTo (a: Bad, b: Bad) : Comparison = Comparison.Equal
let main () : int = 0
'@ "CLEF4009"

Run-CheckNeg "3f_rt1_custom_cmp_on_enum_neg" @'
type E : customComparison =
    | A = 0
    | B = 1
let main () : int = 0
'@ "CLEF4010"

Run-CheckNeg "3f_rt1_custom_eq_inferred_bad_ret_neg" @'
type Bad : customEquality, noComparison =
    { X: int }
    static member (=) (a: Bad, b: Bad) = a.X + b.X
let main () : int = 0
'@ "CLEF4010"

Run-CheckNeg "3f_rt1_member_clashes_with_field_neg" @'
type Bad =
    { X: int }
    member this.X = 1
let main () : int = 0
'@ "CLEF3016"

Run-CheckNeg "3f_rt1_duplicate_member_name_neg" @'
type Bad =
    { X: int }
    member this.F (a: int) : int = a
    member this.F (a: float) : float = a
let main () : int = 0
'@ "CLEF3017"

Write-Host "=== Wave 3F Adversarial Red-Team Round 2 ==="

# RT2.1: Non-adjacent `a < b` is comparison, NOT type application; adjacent `id<int>` is type application
Run-E2EBoth "3f_rt2_non_adjacent_lt_vs_tyapp_e2e" @'
let id<'T> (x: 'T) : 'T = x
let main () : int =
    let a = 3
    let b = 5
    let cmp1 = a < b
    let v = id<int> 42
    Console.writeln $"{cmp1},{v}"
    0
'@ "true,42"

# RT2.2: Custom operators in module (opened & qualified) + float/string/record operands + unary ~- / ~+ / ~~~ / ** operator members
Run-E2EBoth "3f_rt2_module_ops_and_unary_pow_members_e2e" @'
module Ops =
    let (+++) (a: float) (b: float) : float = a + b + 0.5
    let (<~>) (a: string) (b: string) : string = a + "-" + b
    let (!!) (x: int) : int = x * 3

open Ops

type Scale =
    { V: int }
    static member (~-) (a: Scale) : Scale = { V = -a.V }
    static member (~+) (a: Scale) : Scale = { V = a.V + 1 }
    static member (~~~) (a: Scale) : Scale = { V = a.V ^^^ 15 }
    static member ( ** ) (a: Scale, b: Scale) : Scale = { V = a.V * b.V }

let main () : int =
    let f = 1.0 +++ 2.0
    let s = "clef" <~> "3f"
    let q = (+++) 2.0 3.0
    let p = !!4
    let a = { V = 3 }
    let b = { V = 2 }
    let c = { V = 4 }
    let negA = -a
    let posA = +a
    let notA = ~~~a
    let pow = a ** b ** c
    Console.writeln $"{f},{s},{q},{p},{negA.V},{posA.V},{notA.V},{pow.V}"
    0
'@ "3.5,clef-3f,5.5,12,-3,4,12,24"

# RT2.3: Active pattern used inside generic/inline functions + nested irrefutable tuple active pattern
Run-E2EBoth "3f_rt2_active_pat_in_inline_and_generic_e2e" @'
let (|Small|Big|) (x: int) =
    if x < 10 then Small x else Big (x - 10)

let (|Pair|) (x: int) = (x, x + 1)

let inline classifyPlus<'T> (x: int) (tag: 'T) =
    match x with
    | Small n -> (n, tag)
    | Big m -> (m * 10, tag)

let main () : int =
    let (a, t1) = classifyPlus 4 "sm"
    let (b, t2) = classifyPlus 13 "bg"
    let (Pair (p1, p2)) = 20
    Console.writeln $"{a},{t1},{b},{t2},{p1},{p2}"
    0
'@ "4,sm,30,bg,20,21"

# RT2.4: DU static & instance members + member constraints on DU and Enum + positional-only multi-arg member
Run-E2EBoth "3f_rt2_du_enum_members_and_constraints_e2e" @'
type Shape =
    | Circle of int
    | Rect of int * int
    member this.Area : int =
        match this with
        | Circle r -> r * r
        | Rect (w, h) -> w * h
    static member Zero : Shape = Circle 0
    static member MakeRect (w: int) (h: int) : Shape = Rect (w, h)

type Mode =
    | Idle = 0
    | Active = 1
    static member Zero : Mode = Mode.Idle
    member this.Code : int =
        match this with
        | Mode.Idle -> 0
        | Mode.Active -> 7

let zeroOf<'a when 'a : (static member Zero : 'a)> () : 'a = 'a.Zero

let main () : int =
    let zShape = zeroOf<Shape> ()
    let zMode = zeroOf<Mode> ()
    let r = Shape.MakeRect 3 4
    let m = Mode.Active
    Console.writeln $"{zShape.Area},{r.Area},{zMode.Code},{m.Code}"
    0
'@ "0,12,0,7"

# RT2.5: Optional `?x` member parameter rejected (Set 0218 positional-only)
Run-CheckNeg "3f_rt2_optional_member_param_neg" @'
type Client =
    { Host: string }
    member this.Send (payload: string, ?timeout: int) : int = 0
let main () : int = 0
'@ "CCS|CLEF"

# RT2.6: Member constraint not met on DU (missing static member Zero)
Run-CheckNeg "3f_rt2_member_constraint_du_missing_neg" @'
type NoZero =
    | One of int
let zeroOf<'a when 'a : (static member Zero : 'a)> () : 'a = 'a.Zero
let main () : int =
    let _ = zeroOf<NoZero> ()
    0
'@ "CLEF3030"

# RT2.7: Member constraint wrong return type on static member
Run-CheckNeg "3f_rt2_member_constraint_wrong_sig_neg" @'
type BadZero =
    { V: int }
    static member Zero : int = 0
let zeroOf<'a when 'a : (static member Zero : 'a)> () : 'a = 'a.Zero
let main () : int =
    let _ = zeroOf<BadZero> ()
    0
'@ "CLEF3030"

Write-Host "=== Wave 3F Adversarial Red-Team Round 3 ==="

# RT3.1: Integrated stress test combining octet literals, custom ops, explicit type app, inline, active patterns, customComparison & member generics
Run-E2EBoth "3f_rt3_integrated_all_wave3f_e2e" @'
let (<+>) (a: int) (b: int) : int = a * 10 + b
let (~~) (x: int) : int = x + 100

let inline sumTwo a b = a + b
let pick<'A, 'B> (x: 'A) (y: 'B) : 'A = x

let (|DivBy|_|) (d: int) (x: int) =
    if d <> 0 && x % d = 0 then Some (x / d) else None

type Score : customEquality, customComparison =
    { S: int }
    static member (+) (a: Score, b: Score) : Score = { S = a.S + b.S }
    static member (=) (a: Score, b: Score) : bool = a.S = b.S
    static member CompareTo (a: Score, b: Score) : Comparison =
        if a.S < b.S then Comparison.Less
        elif a.S > b.S then Comparison.More
        else Comparison.Equal
    static member Wrap<'T> (x: 'T) : 'T * int = (x, 1)

let main () : int =
    let hdr = "OK"B
    let opv = (2 <+> 5) + (~~ 3)
    let p = pick<int, _> hdr.[0] "ignored"
    let s1 = { S = 10 }
    let s2 = { S = 20 }
    let s3 = sumTwo s1 s2
    let (w, n) = Score.Wrap<string> "ok"
    let m =
        match s3.S with
        | DivBy 3 q & DivBy 5 r -> q + r
        | _ -> -1
    let cmpOk = s1 < s2 && s3 > s2 && s3 = { S = 30 } && (compare s1 s2 = Comparison.Less)
    Console.writeln $"{hdr.Length},{opv},{p},{s3.S},{w},{n},{m},{cmpOk}"
    0
'@ "2,128,79,30,ok,1,16,true"

Run-CheckNeg "3f_rt3_single_tilde_prefix_neg" @'
let (~@) (x: int) : int = x + 1
let main () : int = 0
'@ "CLEF4033"

# RT3.2: Member-level generic wrong type-arg count (CLEF4025) & non-generic member type-app (CLEF4026)
Run-CheckNeg "3f_rt3_member_tyapp_arity_neg" @'
type Box =
    { V: int }
    static member Id<'T> (x: 'T) : 'T = x
let main () : int =
    let _ = Box.Id<int, string> 1
    0
'@ "CLEF4025"

Run-CheckNeg "3f_rt3_member_tyapp_nolist_neg" @'
type Box =
    { V: int }
    static member Inc (x: int) : int = x + 1
let main () : int =
    let _ = Box.Inc<int> 1
    0
'@ "CLEF4026"

# RT3.3: Indirectly impure active pattern rejected with CLEF4042
Run-CheckNeg "3f_rt3_active_pat_indirect_impure_neg" @'
let logIt (x: int) : unit = Console.writeln $"{x}"
let (|Logged|_|) (x: int) =
    logIt x
    if x > 0 then Some x else None
let main () : int =
    match 5 with
    | Logged n -> n
    | _ -> 0
'@ "CLEF4042"

Write-Host "=== Wave 3F Adversarial Red-Team Round 4 ==="

# RT4.1: Nested active-pattern matches with compound scrutinees + prefix op tighter than binary +
Run-E2EBoth "3f_rt4_nested_ap_and_prefix_prec_e2e" @'
let (!>) (x: int) : int = x * 10
let (|Even|_|) (x: int) = if x % 2 = 0 then Some (x / 2) else None
let (|Big|_|) (x: int) = if x >= 5 then Some (x - 5) else None

let main () : int =
    let prec = !> 3 + 4
    let r =
        match 10 + 4 with
        | Even h ->
            match h + 3 with
            | Big d -> d * 100 + h
            | _ -> -1
        | _ -> -2
    Console.writeln $"{prec},{r}"
    0
'@ "34,507"

# RT4.2: Generic record with customEquality + customComparison + operator member
Run-E2EBoth "3f_rt4_generic_record_custom_eq_cmp_e2e" @'
type Box<'T> : customEquality, customComparison =
    { Val: 'T }
    static member (=) (a: Box<'T>, b: Box<'T>) : bool = a.Val = b.Val
    static member CompareTo (a: Box<'T>, b: Box<'T>) : Comparison = compare a.Val b.Val

let main () : int =
    let a = { Val = 10 }
    let b = { Val = 20 }
    let eq = a = { Val = 10 }
    let lt = a < b
    let gt = b > a
    Console.writeln $"{eq},{lt},{gt}"
    0
'@ "true,true,true"

Write-Host "=== Wave 3F Adversarial Red-Team Round 5 ==="

# RT5.1: Generic DU with customEquality + operator member (+) + multiple instantiations
Run-E2EBoth "3f_rt5_generic_du_custom_eq_op_e2e" @'
type Wrap<'T> : customEquality, noComparison =
    | One of 'T
    static member (=) (a: Wrap<'T>, b: Wrap<'T>) : bool =
        match a, b with
        | One x, One y -> x = y
    static member (+) (a: Wrap<int>, b: Wrap<int>) : Wrap<int> =
        match a, b with
        | One x, One y -> One (x + y)

let main () : int =
    let a = One 4
    let b = One 6
    let c = a + b
    let s1 = One "hi"
    let s2 = One "hi"
    let eqI = c = One 10
    let eqS = s1 = s2
    Console.writeln $"{eqI},{eqS}"
    0
'@ "true,true"

# RT5.2: Prefix operator + infix operator + explicit wildcard type app in single pipeline
Run-E2EBoth "3f_rt5_ops_and_wildcard_tyapp_pipe_e2e" @'
let (!++) (x: int) : int = x + 1
let (<*>) (a: int) (b: int) : int = a * b + 1
let second<'A, 'B> (a: 'A) (b: 'B) : 'B = b

let main () : int =
    let x = !++ 4 <*> !++ 2
    let y = second<_, int> "skip" x
    Console.writeln $"{y}"
    0
'@ "16"

Write-Host ""
Write-Host "Summary: passed=$passed failed=$failed"
Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
if ($failed -gt 0) { exit 1 } else { exit 0 }
