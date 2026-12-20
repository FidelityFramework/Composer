#load "PlacementChecks.fsx"

open System.IO
open PhgSaturation
open PlacementChecks

let prelude = """module Probe
let identity (a: Arena) : Arena = a
let reset (a: Arena) : unit = Arena.reset a
let relay (a: Arena) : unit = reset a
let observe (a: Arena) : int = Arena.remaining a
let second (a: Arena) (b: Arena) : unit = reset b
let apply (f: Arena -> unit) (a: Arena) : unit = f a
let maybe (a: Arena) (n: int) : unit =
    if n > 0 then Arena.reset a
let spend (a: Arena) : unit =
    let _ = Arena.tryAlloc a 1
    ()
let demo (x: int) : int =
    require (x >= 0)
    """

let checkSource name (source: string) (diagnostic: string) =
    test name (fun () ->
        File.WriteAllText(Path.Combine(work, "Probe.clef"), source)
        let ir = Path.Combine(work, name + ".mlir")
        let rc, stdout, stderr = invoke work ["compile"; "Probe.clef"; "--emit-ir"; "--analysis"; "--no-cache"; "-o"; ir]
        let report = stdout + stderr
        if diagnostic = "" then
            require (rc = 0 && File.Exists ir && report.Contains "sat: 0") report
        else
            require (rc <> 0 && not (File.Exists ir) && report.Contains diagnostic) report)

let checkCase name (body: string) = checkSource name (prelude + body.Replace(";", "\n    "))
let stale = "error[CLEF7027]"
let capacity = "[ArenaCapacityUnsettled]"
let setup = "let a = Arena.create 2;let v : View<int> = Arena.alloc a 1;"
let next = ";let u : View<int> = Arena.alloc a 1;u.[0]"

try
    // @spec-test: rule.min-max.supplied@0082, rule.require.obligation@0038
    let growth name expr =
        checkSource name $"module Probe\nlet literal Limit = 1152921504606846975 - 24\nlet reserve (m: int) : int =\n    require (m >= 0 && m <= Limit)\n    m\nlet caller (n: int) : int =\n    require (n >= 0 && n < Limit)\n    {expr}"
    growth "boundLocal" "let m = min Limit (n * 2) in reserve m" ""
    growth "boundDirect" "reserve (min Limit (n * 2))" ""
    growth "boundReverse" "reserve (min (n * 2) Limit)" ""
    growth "boundNested" "reserve (max 0 (min Limit (n * 2)))" ""
    growth "boundWrongSide" "reserve (max Limit (n * 2))" "CCS8483"
    growth "boundTooLarge" "reserve (max 1152921504606846976 n)" "CCS8482"

    // @spec-test: rule.literal-definition.computed-when-read@0087, rule.literal-definition.constant@0087, rule.division.required@0044
    let literalCase name expr =
        checkSource name $"module Probe\nlet literal Columns = 4\nlet literal Slots = {expr}\nlet demo (x: int) : int = Slots"
    literalCase "namedDivisor" "128 / Columns - 8" ""
    literalCase "skippedDivisor" "if Columns = 4 then 8 else 128 / 0" ""
    literalCase "zeroDivisor" "128 / (Columns - 4)" "CLEF4015"
    literalCase "literalOverflow" "9223372036854775807 + Columns" "CLEF4015"
    // @spec-test: rule.arena.reset-invalidates-views@0223, rule.saturation.dependencies@0239
    for name, call in [
        "direct", "Arena.reset a"
        "helper", "reset a"
        "transitive", "relay a"
        "alias", "let b = a;reset b"
        "conditional", "maybe a x"
        "callback", "apply reset a"
        "second", "let b = Arena.create 1;second b a"
        "loop", "for i = 1 to x do reset a"
    ] do checkCase name (setup + call + ";v.[0]") stale
    checkCase "observer" (setup + "let _ = observe a;v.[0]") ""
    checkCase "independent" (setup + "let b = Arena.create 1;second a b;v.[0]") ""
    checkCase "noReclaim" (setup + "spend a;v.[0]") ""
    // @spec-test: rule.arena.alloc-capacity-required@0223, rule.arena.floor-sentinel@0223
    checkCase "readOnly" (setup + "let _ = observe a" + next) ""
    checkCase "afterReset" (setup + "relay a" + next.Replace("alloc a 1", "alloc a 2")) ""
    checkCase "possibleReset" (setup + "maybe a x" + next.Replace("alloc a 1", "alloc a 2")) capacity
    checkCase "fallible" (setup + "spend a" + next) capacity
    checkCase "reserved" (setup.Replace("create 2", "createWithFloor 2 1") + "relay a" + next.Replace("alloc a 1", "alloc a 2")) capacity
    // @spec-test: rule.closure.immutable-and-ref-capture@0217, rule.arena.reset-invalidates-views@0223
    checkCase "capture" (setup + "let run (t: int) : unit = Arena.reset a;run 0;v.[0]") stale
    checkCase "capturedAlias" (setup + "let b = a;let run (t: int) : unit = reset b;run 0;v.[0]") stale
    checkCase "observerCapture" (setup + "let run (t: int) : int = observe a;let _ = run 0;v.[0]") ""
    checkCase "untakenCapture" (setup + "let run (t: int) : unit = reset a;v.[0]") ""
    checkCase "returned" (setup + "let b = identity a;Arena.reset b;v.[0]") stale
    checkCase "returnedRelay" (setup + "let b = identity a;reset b;v.[0]") stale
    checkCase "selected" (setup + "let b = Arena.create 1;let c = if x = 1 then a else b;reset c;v.[0]") stale
    checkCase "selectedArg" (setup + "let b = Arena.create 1;reset (if x = 0 then a else b);v.[0]") stale
    checkCase "freshReturn" (setup + "let b = identity a;let _ = observe b;v.[0]") ""
    // @spec-test: rule.arena.alloc-capacity-required@0223, rule.width-inference.no-silent-overflow@0234
    let bounded n = $"require (x <= {n});let a = Arena.create 4;let v : View<int> = Arena.alloc a x;v.Length"
    checkCase "bounded" (bounded 4) ""
    checkCase "boundedOver" (bounded 5) capacity
    checkCase "boundedPair" "require (x <= 4);let a = Arena.create 8;let y : View<int> = Arena.alloc a x;let z : View<int> = Arena.alloc a x;y.Length + z.Length" ""
    checkCase "boundedPairOver" "require (x <= 5);let a = Arena.create 8;let y : View<int> = Arena.alloc a x;let z : View<int> = Arena.alloc a x;y.Length + z.Length" capacity
    let size = "let a = Arena.create x;let v : View<int> = Arena.alloc a x;v.Length"
    checkCase "upperOverflow" ("require (x <= 1152921504606846976);" + size) "CLEF3064"
    checkCase "exactOverflow" ("require (x = 1152921504606846976);" + size) "CLEF3064"
    checkCase "scaledOverflow" ("require (x = 576460752303423488);" + size.Replace("create x", "create (x * 2)")) "CLEF3064"
    checkCase "safeEdge" ("require (x <= 1152921504606846975);" + size) ""
    // @spec-test: rule.width-inference.unbounded-refused@0170, rule.width-inference.boundary-coverage@0170
    checkCase "unbounded" size "CLEF3065"
    checkCase "reverseScale" ("require (x = 576460752303423488);" + size.Replace("create x", "create (2 * x)")) "CLEF3064"
    checkCase "upperSum" ("require (x <= 1152921504606846975);" + size.Replace("create x", "create (x + 1)")) "CLEF3064"
    checkCase "column" "require (x <= 2147483647);let n = if x > 0 then x else 1;let a = Arena.create ((n + 8) * 4 + 16);let v : View<int> = Arena.alloc a n;v.Length" ""
    checkCase "branch" "require (x <= 100000);let a = Arena.create x;let y : View<int> = if x = 1 then Arena.alloc a x else Arena.alloc a x;y.Length" ""
    checkCase "branchThen" "require (x <= 100000);let a = Arena.create (x + 1);let y : View<int> = if x = 1 then Arena.alloc a x else Arena.alloc a x;let z : View<int> = Arena.alloc a 1;y.Length + z.Length" ""
    checkCase "both" "require (x <= 100000);let a = Arena.create x;let y = if x = 1 then (Arena.alloc a x, Arena.alloc a x) else (Arena.alloc a x, Arena.alloc a x);0" capacity
    checkCase "bothFit" "require (x <= 100000);let a = Arena.create (2 * x);let y = if x = 1 then (Arena.alloc a x, Arena.alloc a x) else (Arena.alloc a x, Arena.alloc a x);0" ""
    checkCase "different" "require (x <= 100000);let a = Arena.create x;let y : View<int> = if x = 1 then Arena.alloc a x else Arena.alloc a (x + 1);y.Length" capacity
    checkCase "twoChoices" "require (x <= 100000);let a = Arena.create x;let y : View<int> = if x = 1 then Arena.alloc a x else Arena.alloc a x;let z : View<int> = if x = 2 then Arena.alloc a x else Arena.alloc a x;0" capacity
    // @spec-test: rule.match.other-arms-not-evaluated@0030, rule.arena.alloc-capacity-required@0223, rule.arena.reset-invalidates-views@0223
    checkCase "armNested" "require (x <= 1000);let a = Arena.create x;let v : View<int> = if x > 3 then (if x > 5 then Arena.alloc a x else Arena.alloc a x) else Arena.alloc a x;v.Length" ""
    checkCase "doubleNested" "require (x <= 1000);let a = Arena.create x;let v : View<int> = if x > 3 then (if x > 5 then Arena.alloc a (x + 1) else Arena.alloc a x) else Arena.alloc a x;v.Length" capacity
    checkCase "twoThen" "require (x <= 1000);let a = Arena.create (2 * x);let v : View<int> = if x = 1 then Arena.alloc a x else Arena.alloc a x;let w : View<int> = if x > 1 then Arena.alloc a x else Arena.alloc a x;v.Length + w.Length" ""
    checkCase "mixed" "require (x <= 1000);let a = Arena.create (x + 1);let v : View<int> = if x = 1 then Arena.alloc a x else Arena.alloc a 1;let w : View<int> = Arena.alloc a 2;w.Length" capacity
    checkCase "aliasBranch" "require (x <= 1000);let a = Arena.create x;let b = a;let v : View<int> = if x = 1 then Arena.alloc a x else Arena.alloc b x;v.Length" ""
    checkCase "captureRelay" "require (x <= 1000);let a = Arena.create 1;let v : View<int> = Arena.alloc a 1;let run (i:int) : unit = reset a;let g = run;g 0;v.[0]" stale
    checkCase "branchRead" "require (x <= 1000);let a = Arena.create 1;let v : View<int> = Arena.alloc a 1;let b = Arena.create 1;let w : View<int> = Arena.alloc b 1;let t = if x > 0 then v else w;reset b;t.[0]" stale
    checkCase "matchKnown" "require (x <= 1000);let a = Arena.create x;let v : View<int> = match x with | 0 -> Arena.alloc a x | _ -> Arena.alloc a x;v.Length" ""

    // @spec-test: rule.conditional.is-match@0030, rule.saturation.identity@0239, rule.arena.alloc-capacity-required@0223
    let nested = "require (x <= 1000);let a = Arena.create x;let v : View<int> = if x = 1 then (if x > 0 then Arena.alloc a x else Arena.alloc a x) else Arena.alloc a x;v.Length"
    checkCase "nestedImpossible" nested ""
    checkCase "nestedImpossibleAffine" (nested.Replace("create x", "create (2 * x + 1)")) ""
    checkCase "nestedLiveOver" (nested.Replace("x > 0 then Arena.alloc a x", "x > 0 then Arena.alloc a (x + 1)")) capacity
    checkCase "unusedTerm" "require (x <= 1000);let a = Arena.create (x + 1);let v : View<int> = Arena.alloc a 1;v.Length" ""
    checkCase "unusedTermOver" "require (x <= 1000);let a = Arena.create (x + 1);let v : View<int> = Arena.alloc a 2;v.Length" capacity
    checkCase "twoTerms" "require (x <= 1000);let y = x + 1;let a = Arena.create (x + y);let v : View<int> = Arena.alloc a y;v.Length" ""
    checkCase "differentBinding" "require (x <= 1000);let a = Arena.create x;let y = x + 1;let v : View<int> = Arena.alloc a y;v.Length" capacity
    checkCase "mutableCount" "require (x <= 1000);let mutable y = x;let a = Arena.create y;y <- x + 1;let v : View<int> = Arena.alloc a y;v.Length" capacity

finally
    Directory.Delete(work, true)
if failures <> 0 then failwithf "%d cursor cases failed" failures
