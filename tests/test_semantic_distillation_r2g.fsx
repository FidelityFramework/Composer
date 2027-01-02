open System
open System.Diagnostics
open System.IO
open System.Text
open System.Text.Json
open System.Text.RegularExpressions

let compiler, pairedOnly =
    match fsi.CommandLineArgs.[1..] with
    | [| "--compiler"; path |] -> path, false
    | [| "--compiler"; path; "--paired-only" |] -> path, true
    | _ -> failwith "Expected --compiler PATH [--paired-only]"

let (</>) a b = Path.Combine(a, b)
let root = __SOURCE_DIRECTORY__ </> "semantic_distillation"

let isolated action =
    let work = Directory.CreateTempSubdirectory "clef-r2g-"
    try action work.FullName
    finally work.Delete true

let expect label expected actual =
    if actual <> expected then failwithf "%s expected %A, got %A" label expected actual

let single label items =
    expect (label + " count") 1 (Array.length items)
    items.[0]

let split (separator: string) (value: string) = value.Split(separator, StringSplitOptions.None)
let names value = if value = "-" then [||] else split "," value
let read path = (File.ReadAllText path).ReplaceLineEndings "\n"
let prop (name: string) (node: JsonElement) = node.GetProperty name
let num key node = (prop key node).GetInt32()
let str key node = (prop key node).GetString()
let flag key node = (prop key node).GetBoolean()
let items key node = (prop key node).EnumerateArray() |> Seq.toArray
let numbers (node: JsonElement) =
    node.EnumerateObject() |> Seq.map (fun p -> p.Name, p.Value.GetInt32()) |> Map.ofSeq

let fields (lines: string array) (prefix: string) =
    let line = lines |> Array.filter (fun s -> s.StartsWith(prefix, StringComparison.Ordinal)) |> single prefix
    line.Split(' ')
    |> Array.choose (fun token ->
        match token.Split('=', 2) with
        | [| key; value |] -> Some (key, value)
        | _ -> None)
    |> Map.ofArray

let run args =
    let info = ProcessStartInfo(compiler, UseShellExecute = false, RedirectStandardOutput = true,
                                RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8,
                                StandardErrorEncoding = Encoding.UTF8)
    for arg in args do info.ArgumentList.Add arg
    use child = Process.Start info
    let stdout = child.StandardOutput.ReadToEndAsync()
    let stderr = child.StandardError.ReadToEndAsync()
    child.WaitForExit()
    child.ExitCode, (stdout.Result + "\n" + stderr.Result).ReplaceLineEndings("\n").Split('\n')

type Result =
    { Exit: int
      Report: JsonElement
      Lines: string array
      Dossier: string }

let compile (path: string) work mode =
    let dossier = work </> (Path.GetFileNameWithoutExtension path + "-" + mode + ".json")
    let noCache = mode = "serial" || mode = "merged"
    let cache = work </> (if noCache then "cache-" + mode else "cache")
    let jobs = if mode = "merged" then "4" else "1"
    let rc, lines =
        run [ "compile"; path; "--check-only"; "--analysis"; "--jobs"; jobs; "--shadow-kernel"
              "--diag-format"; "json"; "--emit-dossier"; dossier; "--cache-dir"; cache
              if noCache then "--no-cache" ]
    let documents = lines |> Array.filter (fun s -> s.TrimStart().StartsWith "{")
    if documents.Length <> 1 then failwithf "Expected one JSON, exit %d, got %A" rc (Array.truncate 5 lines)
    use doc = JsonDocument.Parse documents.[0]
    let report = doc.RootElement.Clone()
    expect "schema" 1 (num "schemaVersion" report)
    expect "saturation" 0 (report |> prop "summary" |> prop "proofTables" |> num "satCount")
    { Exit = rc; Report = report; Lines = lines; Dossier = dossier }

let rejection code line col category (path: string) result =
    let report = result.Report
    let summary = prop "summary" report
    expect "rejection" (1, false, 1) (result.Exit, flag "ok" report, num "errors" summary)
    let d = items "diagnostics" report |> single "diagnostics"
    expect "diagnostic" (code, category, "error", line, col)
        (str "code" d, str "category" d, str "severity" d, num "line" d, num "col" d)
    expect "diagnostic filename" (Path.GetFileName path) (Path.GetFileName((str "file" d).Replace('\\','/')))
    expect "diagnostic source" ((read path).Split('\n').[line-1].Trim()) ((str "snippet" d).Trim())
    if category = "ArrayBoundsUnsettled" || category = "SliceBoundsUnsettled" then
        let obs = prop "obligations" summary
        expect "only the targeted bounds obligation may remain open" (1, 0, num "total" obs - 1)
            (num "pending" obs, num "violated" obs, num "discharged" obs)

let obligations label total pending summary =
    let expected = Map ["total", total; "discharged", total - pending; "pending", pending; "violated", 0]
    expect label expected (summary |> prop "obligations" |> numbers)

let positive name owners claims algebras kinds (source: string) result =
    let bounds, contracts, decls = names owners, names claims, names algebras
    // Pin each access to its enclosing function, even when two sites have the same proof.
    let mutable owner = ""
    let actualOwners =
        [| for line in source.Split('\n') do
               let def = Regex.Match(line, @"^let (?:rec )?(\w+) ")
               if def.Success then owner <- def.Groups.[1].Value
               for _ in 1 .. (split ".[" (split "//" line).[0]).Length - 1 do yield owner |]
    expect "access owners" bounds actualOwners
    let matches pattern = Regex.Matches(source, pattern, RegexOptions.Multiline)
    expect "algebra declarations" decls (matches @"^\s*algebra (\w+) =" |> Seq.map (fun m -> m.Groups.[1].Value) |> Seq.toArray)
    let report = result.Report
    let summary = prop "summary" report
    for d in items "diagnostics" report do failwithf "%s %s at %d:%d" (str "code" d) (str "category" d) (num "line" d) (num "col" d)
    expect "acceptance" (0, true, 0) (result.Exit, flag "ok" report, num "errors" summary)
    let powers = match name with "power_rounded" -> 3 | "power_exact" -> 5 | _ -> 0
    let divisors = match name with "actual_ops_safe" | "stride_admissible" -> 2 | _ -> 0
    let ops = match name with "actual_ops_safe" | "shift_signed" -> 3 | "check_projection" -> 1 | _ -> powers + divisors
    // Generic collection specialization adds typed witnesses from the prelude.
    let prelude = Option.isSome kinds && (name = "array_exists" || (name = "array_forall" && source.Contains "Array.forall"))
    let total = match kinds with None -> bounds.Length + ops | Some counts -> counts |> Map.values |> Seq.sum
    let count = contracts.Length + (if not prelude then 0 elif name = "array_forall" then 138 else 135)
    obligations "obligations" total 0 summary
    let cs = prop "contracts" summary
    expect "contracts" (count, count) (num "total" cs, num "proved" cs)
    for key in ["refuted"; "unsettled"; "unknown"; "vacuous"; "falsifiable"] do expect key 0 (num key cs)
    let sat = prop "saturation" report
    expect "proof closure" ("closure", 0) (str "stop" sat, sat |> prop "incompleteStops" |> num "total")
    let tel = prop "kernelTelemetry" sat
    expect "source units" (if name = "algebra_wide" || prelude then 2 else 1) (tel |> prop "form" |> num "units")
    let obs = prop "obligationsByKind" tel
    let families = prop "certsByFamily" tel
    let quantified = (matches @"^\s*prove\s+\(for\s+").Count
    match kinds with
    | None ->
        expect "bounds obligations" bounds.Length (num "ArrBounds" obs)
        if powers > 0 then expect "power obligations" powers (num "RealRange" obs)
        if divisors > 0 then expect "divisor obligations" divisors (num "DivNonZero" obs)
        expect "sequence certificates" (bounds.Length + quantified + powers + divisors) (num "7" families)
    | Some counts ->
        expect "paired obligations" counts (numbers obs |> Map.filter (fun _ n -> n <> 0))
        if prelude then expect "collection sequence certificates" (if name = "array_forall" then 111 else 106) (num "7" families)
        elif num "7" families < bounds.Length + quantified then failwith "Missing paired sequence certificates"
    if name = "flagship" then expect "return equality certificate" 1 (num "4" families)
    expect "algebra certificates" decls.Length (num "12" families)
    let measures = (matches @"^(?:dimension|measure) ").Count
    if measures > 0 then expect "measure declarations" measures (num "8" families)
    let needs = total + count + decls.Length + measures
    let shadow = fields result.Lines "shadow-kernel: OK "
    for key in ["needs"; "certs"; "checked"; "bound"] do expect key needs (int shadow.[key])
    for key in ["diffs"; "stops"] do expect key 0 (int shadow.[key])
    let live = fields result.Lines "shadow-kernel: live-families="
    expect "settled" (total, count) (int live.["settledObs"], int live.["settledCts"])
    for key in ["uncoveredObs"; "uncoveredCts"; "uncoveredDecls"; "rejectedCerts"; "emittedDiffs"] do
        expect key 0 (int live.[key])
    let form = fields result.Lines (if powers > 0 then "form-kernel: NO " else "form-kernel: YES ")
    let verdict, reason = if powers > 0 then "NotYet", "OtherOperations" else "Yes", "OK"
    expect "Form" (verdict, reason, "0", "0") (form.["verdict"], form.["reason"], form.["diffs"], form.["pend"])
    if measures > 0 then expect "Form measures" measures (int form.["decl"])
    if decls.Length > 0 then
        expect "live algebra certificates" (sprintf "[12:%d]" decls.Length) live.["live-families"]
        for key in ["needs"; "discharged"; "formPrem"; "decl"] do expect ("Form " + key) decls.Length (int form.[key])
    use dossier = JsonDocument.Parse(File.ReadAllText result.Dossier)
    let proof = dossier.RootElement
    expect "proof bypass" false (flag "emergencySkipProofs" proof)
    expect "dossier truncation" false (proof |> prop "truncation" |> flag "truncated")
    expect "dossier admission" "admitted" (str "admissionVerdict" proof)
    let checks = items "checks" proof
    expect "dossier check count" count checks.Length
    let sites =
        [| for c in checks do
               let fn = str "function" c
               if not prelude || List.contains fn ["inlineCase"; "helperCase"; "extract"] then
                   yield fn + "." + str "kind" c |]
    expect "contract sites" (Array.sort contracts) (Array.sort sites)
    [| for c in checks do
           expect ("contract " + string (num "site" c)) "discharged" (str "status" c)
           yield str "function" c, str "kind" c, num "site" c, num "predSite" c, str "tier" c |]
    |> Array.sort

let checkAccessSites (path: string) (source: string) work =
    // Corrupt one endpoint at a time to catch a missing proof hidden by a duplicate elsewhere.
    for number, access in Regex.Matches(source, @"\.\[([^\]]+)\]") |> Seq.indexed do
        let probe = work </> sprintf "access-%d" number
        Directory.CreateDirectory probe |> ignore
        let target = probe </> Path.GetFileName path
        let bad = if access.Groups.[1].Value.Contains ".." then ".[-1..0]" else ".[-1]"
        let prefix = source.Substring(0, access.Index)
        File.WriteAllText(target, prefix + bad + source.Substring(access.Index + access.Length))
        let line = prefix.Split('\n').Length
        let column = access.Index - prefix.LastIndexOf('\n') + 3
        compile target probe "serial" |> rejection "CCS8350" line column "ArrayIndexBounds" target

let readPinned path =
    let source = read path
    if not (source.StartsWith "/// @spec-test: rule.") then failwithf "%s missing traceability pin" path
    source

let sourceFor name work =
    let original = readPinned (root </> (name + ".clef"))
    let source =
        match name with
        | "boolean_chain" | "boolean_false" ->
            let depth = if name = "boolean_chain" then 1024 else 1025
            let prefix = "    prove ("
            let i = original.IndexOf(prefix, StringComparison.Ordinal) + prefix.Length
            original.Substring(0, i) + "\n        " + String.replicate depth "not (" + "x > 0"
            + String(')', depth + 1) + original.Substring(original.IndexOf('\n', i))
        | "arithmetic_chain" | "arithmetic_false" ->
            original.Replace("x + 0 =", "x" + String.replicate 1025 " + 0" + " =")
        | "linear_chain" ->
            let chain = [for i in 1..8192 -> sprintf "let id%d (x: int) : int = id%d x" i (i-1)]
            let start = original.IndexOf("let id1 ", StringComparison.Ordinal)
            let rest = original.IndexOf("let same ", StringComparison.Ordinal)
            original.Substring(0, start) + String.concat "\n" chain + "\n\n"
            + original.Substring(rest).Replace("id24 x", "id8192 x")
        | "deep" | "dag" ->
            // Eleven distinct wrappers give the DAG 2^11 paths.
            let depth = if name = "deep" then 1025 else 11
            let wrapper = original.Split('\n') |> Array.filter (fun s -> s.StartsWith "let guard1 ") |> single "wrapper"
            let chain = [for i in 1..depth -> wrapper.Replace("guard1", "guard" + string i).Replace("guard0", "guard" + string (i-1))]
            original.Replace(wrapper, String.concat "\n" chain).Replace("if guard1 ", sprintf "if guard%d " depth)
        | _ -> original
    let path = work </> (name + ".clef")
    File.WriteAllText(path, source)
    if name <> "algebra_wide" then path, source
    else
        let first = "algebra_units" </> "First.clef"
        let firstUnit = readPinned (root </> first)
        Directory.CreateDirectory(work </> "algebra_units") |> ignore
        File.WriteAllText(work </> first, firstUnit)
        let project = name + ".fidproj"
        File.Copy(root </> project, work </> project)
        work </> project, firstUnit + "\n" + source

let runCase name outcome first second third work =
    let path, source = sourceFor name work
    let result = compile path work "serial"
    match outcome with
    | "reject" ->
        let d = items "diagnostics" result.Report |> single name
        expect name (1, false, int first, "error") (result.Exit, flag "ok" result.Report, num "line" d, str "severity" d)
        if not (List.contains (str "code" d) ["CCS8350"; "CCS8482"; "CCS8483"]) then failwithf "Unexpected shift diagnostic %s" (str "code" d)
    | "ok" ->
        let validate = positive name first second third None source
        let sites = validate result
        checkAccessSites path source work
        if List.contains name ["flagship"; "actual_opaque_bound"; "empty_slice"; "symbolic_empty_slice"; "max_endpoint"] then
            expect "four-worker contract replay" sites (compile path work "merged" |> validate)
        if name = "matrix" then
            for mode, origin in ["cold", "kernel"; "warm", "cache"; "merged", "shard"] do
                let replay = compile path work mode
                expect (mode + " contract replay") sites (validate replay)
                let origins =
                    replay.Report |> prop "saturation" |> items "rounds"
                    |> Array.choose (fun row ->
                        match row.TryGetProperty "origin" with
                        | true, value -> Some (value.GetString())
                        | _ -> None)
                if not (Array.contains origin origins) || (mode = "cold" && Array.contains "cache" origins) then
                    failwithf "%s replay expected %s, got %A" mode origin origins
    | code -> rejection code (int first) (int second) third path result

let pairedCase directory (name: string) side outcome first second third work =
    expect "pair polarity" (not (name.StartsWith "reject_")) (outcome = "ok")
    let parts separator text =
        let pair = split separator text
        expect "source fragments" 2 pair.Length
        pair.[0], pair.[1]
    let common, cases = readPinned (directory </> (name + ".clef")) |> parts "let inlineCase "
    let direct, rest = parts "\n\n// Extracted\n" cases
    let helper, main = parts "\n\nlet main " rest
    expect "extracted consumer" 2 (split "let helperCase " helper).Length
    let body = if side = "inline" then "let inlineCase " + direct else helper
    let source = common + body + "\n\nlet main " + main
    let path = work </> (name + "_" + side + ".clef")
    File.WriteAllText(path, source)
    let result = compile path work "serial"
    if outcome <> "ok" then rejection outcome (int first) (int second) third path result
    else
        let kinds =
            names third
            |> Array.map (fun entry ->
                match entry.Split('*') with
                | [| kind |] -> kind, 1
                | [| kind; count |] -> kind, int count
                | _ -> failwithf "Malformed obligation kind %s" entry)
            |> Array.groupBy fst |> Array.map (fun (kind, entries) -> kind, Array.sumBy snd entries)
            |> Map.ofArray
        positive name first second "-" (Some kinds) source result |> ignore
        checkAccessSites path source work

let control work name source code =
    let path = work </> (name + ".clef")
    File.WriteAllText(path, source + "\nlet main () : int = 0\n")
    let result = compile path work "serial"
    let errors = items "diagnostics" result.Report |> Array.map (fun d -> str "code" d, num "line" d)
    let line = source.Substring(0, source.LastIndexOf("prove (", StringComparison.Ordinal)).Split('\n').Length
    let expected = if code = "" then (0, true, [||]) else (1, false, [|code, line|])
    expect name expected (result.Exit, flag "ok" result.Report, errors)

// @spec-test: rule.mutable-storage.reads-same-value@0040
let postwriteControls work =
    let alias = "let r = { V = 1 }\nlet s = r\n"
    let update = alias + "prove (s.V = 1)\nr.V <- s.V + 1"
    let scalar = "let mutable x = 1\nx <- x + 1"
    let separate = "let r = { V = 1 }\nlet s = { V = 2 }\nr.V <- 3"
    let index = "require (0 <= i && i < a.Length)\n"
    let cases =
        [
            ("stale", "()", update, "s.V = 1", "CCS8483")
            ("fresh", "()", update, "s.V = 2", "CCS8483")
            ("untracked", "()", alias + "r.V <- s.V + 1", "r.V = s.V + 1", "CCS8483")
            ("same", "()", update, "r.V = s.V", "")
            ("self_field", "()", "let r = { V = 1 }\nr.V <- r.V + 1", "r.V = 2", "")
            ("parameter", "(k: int)", "require (k < 100)\nlet r = { V = 1 }\nr.V <- k + 1", "r.V = k + 1", "")
            ("immutable_field", "(s: Source)", "require (s.W < 100)\nlet r = { V = 1 }\nr.V <- s.W + 1", "r.V = s.W + 1", "")
            ("index_alias", "(a: int array) (i: int) (j: int)", index + "require (0 <= j && j < a.Length)\nrequire (a.[j] < 100)\na.[i] <- a.[j] + 1", "a.[i] = a.[j] + 1", "CCS8483")
            ("index_scalar", "(a: int array) (i: int) (k: int)", index + "require (k < 100)\na.[i] <- k + 1", "a.[i] = k + 1", "")
            ("self_cell", "()", scalar, "x = 2", "")
            ("self_equation", "()", scalar, "x = x + 1", "CCS8482")
            ("alias_literal", "()", alias + "r.V <- 3", "s.V = 1", "CCS8483")
            ("distinct", "()", separate, "s.V = 2", "CCS8483")
            ("distinct_false", "()", separate, "s.V = 3", "CCS8483")
            ("copy", "()", "let r = { V = 1 }\nlet s = { r }\nr.V <- 3", "s.V = 3", "CCS8483")
            ("reference_reverse", "()", "let mutable x = 1\nlet p = &x\np <- 1\nx <- p + 1", "p = 1", "CCS8483")
            ("field_ref", "()", "let r = { V = 1 }\nlet p = &r.V\np <- 1\nr.V <- p + 1", "p = 1", "CCS8483")
            ("array_through_alias", "(a: int array) (i: int)", index + "require (a.[i] < 100)\nlet s = a\na.[i] <- s.[i] + 1", "a.[i] = s.[i] + 1", "CCS8483")
            ("cell_join", "(c: bool)", "let mutable x = 1\nlet p = &x\np <- 1\nif c then x <- p + 1", "p = 1", "CCS8483")
            ("field_join", "(c: bool)", "let r = { V = 1 }\nlet p = &r.V\np <- 1\nif c then r.V <- p + 1", "p = 1", "CCS8483")
            ("index_direct", "(a: int array)", "require (a.Length > 0)\nlet p = &a.[0]\np <- 1\na.[0] <- p + 1", "p = 1", "CCS8483")
            ("index_ref", "(a: int array)", "require (a.Length > 0)\nlet p = &a.[0]\np <- 1\nif a.Length > 0 then a.[0] <- p + 1", "p = 1", "CCS8483")
            ("mask", "(k: int)", "require (k >= 0)\nlet mutable x = 1\nx <- x &&& k", "x <= k", "")
            ("remainder", "(k: int) (n: int)", "require (k > 0 && n >= 0)\nlet mutable x = n % k", "x < k", "")
            ("copy_read", "()", "let r = { V = 1 }\nlet s = { r }", "s.V = 1", "")
            ("side_effect", "()", "let mutable x = 1\nlet mutable y = 0\ny <- x + (x <- 2; x)", "y = x + x", "CCS8483")
            ("reference_fresh", "()", "let mutable x = 1\nlet p = &x\np <- x + 1", "x = 2", "CCS8483")
            ("reference_equation", "()", "let mutable x = 1\nlet p = &x\np <- x + 1", "p = x + 1", "CCS8483")
            ("reference_value", "()", "let mutable x = 1\nlet p = &x\np <- x + 1", "p = 2", "")
            ("nested_write", "()", "let mutable x = 1\nlet mutable y = 0\ny <-\n    x <- 2\n    x + 1", "y = x + 2", "CCS8483")
            ("copy_update", "()", "let r = { V = 1 }\nlet s = { r with V = 2 }", "s.V = 2", "")
            ("reference", "()", "let mutable x = 1\nlet p = &x\np <- x + 1", "x = 1", "CCS8483")
        ]
    for name, args, body, claim, code in cases do
        let source =
            "module Fixture\n\ntype Cell = { mutable V: int }\ntype Source = { W: int }\n\n"
            + "let verifyCase " + args + " : int =\n    " + body.Replace("\n", "\n    ")
            + "\n    prove (" + claim + ")\n    0\n"
        control work name source code
    printfn "PASS post-write controls (%d/%d)" cases.Length cases.Length

// @spec-test: rule.mutable-storage.reads-same-value@0040, rule.index.required@0062
let referenceControls work =
    let field = "(r: Cell) (p: byref<int>)"
    let array = "(a: int array) (p: byref<int>)"
    let caller = "\nlet caller () : int =\n    let r = { V = 1 }\n    update r &r.V\n"
    let cases =
        [
            ("field_to_ref", field, "require (r.V < 100)\np <- r.V + 1", "p = r.V + 1")
            ("ref_to_field", field, "require (p < 100)\nr.V <- p + 1", "r.V = p + 1")
            ("element_to_ref", array, "require (a.Length > 0 && a.[0] < 100)\np <- a.[0] + 1", "p = a.[0] + 1")
            ("ref_to_element", array, "require (a.Length > 0 && p < 100)\na.[0] <- p + 1", "a.[0] = p + 1")
            ("ref_to_ref", "(p: byref<int>) (q: byref<int>)", "require (q < 100)\np <- q + 1", "p = q + 1")
            ("ref_to_inref", "(p: byref<int>) (q: inref<int>)", "require (q = 1)\np <- 2", "q = 1")
            ("outref_field", "(r: Cell) (p: outref<int>)", "require (r.V = 1)\np <- 2", "r.V = 1")
            ("inref_field", "(r: Cell) (p: inref<int>)", "require (p = 1)\nr.V <- 2", "p = 1")
            ("field_stale", field, "require (r.V = 1)\np <- 2", "r.V = 1")
            ("element_stale", array, "require (a.Length > 0 && a.[0] = 1)\np <- 2", "a.[0] = 1")
            ("ref_stale", array, "require (a.Length > 0 && p = 1)\na.[0] <- 2", "p = 1")
            ("branch_ref", field, "require (r.V = 1)\nif p > 0 then p <- 2", "r.V = 1")
            ("branch_field", field, "require (p = 1)\nif r.V > 0 then r.V <- 2", "p = 1")
            ("outref_element", "(a: int array) (p: outref<int>)", "require (a.Length > 0 && a.[0] = 1)\np <- 2", "a.[0] = 1")
            ("ref_self_ok", "(p: byref<int>)", "require (p = 1)\np <- p + 1", "p = 2")
            ("ref_snapshot_ok", "(p: byref<int>) (k: int)", "require (k = 7)\np <- 1", "k = 7")
            ("ref_independent_length_ok", array, "require (a.Length > 0)\np <- 1", "a.Length > 0")
            ("ref_to_local", field, "let q = &r.V\nq <- 1\np <- 2", "q = 1")
            ("ref_two_terms", "(p: byref<int>) (q: byref<int>) (k: int)", "require (0 <= q && q < 10 && 0 <= k && k < 10)\np <- q + k", "p = q + k")
            ("inref_branch", "(r: Cell) (p: inref<int>)", "require (p = 1)\nif r.V > 0 then r.V <- 2", "p = 1")
            ("scalar_ref_ok", "(p: byref<int>) (k: int)", "require (k < 100)\np <- k + 1", "p = k + 1")
            ("index_ok", "(a: int array) (i: int)", "require (0 <= i && i < a.Length)\na.[i] <- 1", "a.[i] = 1")
            ("other_ref_ok", array + " (i: int)", "require (0 <= i && i < a.Length)\na.[i] <- 1", "a.[i] = 1")
        ]
    let indexSetups =
        [
            ("local", "()", "let a = mutable [0; 0]\nlet p = &a.[0]", "p")
            ("parameter", array, "", "p")
            ("inref", "(a: int array) (p: inref<int>)", "", "p")
            ("nested", "(a: int array)", "require (a.Length > 0)", "a.[0]")
            ("offset", array, "require (p >= 0 && p < 100)", "p + 0")
        ]
    let programs =
        [ for name, args, body, claim in cases do
              yield name, args, body + "\nprove (" + claim + ")\n0"
          for label, args, setup, idx in indexSetups do
              let guard = $"if 0 <= {idx} && {idx} < a.Length then"
              for value in [0; 1] do
                  let body =
                      (if setup = "" then "" else setup + "\n")
                      + $"{guard}\n    a.[{idx}] <- 1\n    {guard}\n        prove (a.[{idx}] = {value})\n"
                      + "        0\n    else 0\nelse 0"
                  yield $"index_{label}_{value}", args, body ]
    for name, args, body in programs do
        let source =
            "module Fixture\n\ntype Cell = { mutable V: int }\n\nlet update " + args
            + " : int =\n    " + body.Replace("\n", "\n    ") + "\n"
            + (if name = "field_to_ref" then caller else "")
        control work name source (if name.EndsWith "_ok" then "" else "CCS8483")
    printfn "PASS reference controls (%d/%d)" programs.Length programs.Length

let witnessControls work =
    let dump = work </> "operators.form"
    let rc, _ =
        run ["compile"; root </> "replay" </> "IntegerOperators.clef"; "--check-only"; "--no-cache"
             "--verify-form"; "--verify-freeze"; "--dump-form"; "-o"; dump]
    expect "freeze integer operators" 0 rc
    let ops = Regex.Matches(read dump, @" TPrimAs ty=\d+ num=(\d+) ") |> Seq.map (fun m -> m.Groups.[1].Value) |> Seq.toList
    expect "integer addition and integer-exponent power marks" ["1"; "169"] ops
    printfn "PASS frozen integer operator identity"
    for name, verdict, guards, proved in ["bounded", "Yes", 0, 2; "unbounded", "NotYet", 2, 0; "unsupported", "NotYet", 2, 0] do
        let result = compile (__SOURCE_DIRECTORY__ </> "form_real_enclosures" </> (name + ".clef")) work "serial"
        expect name (0, true, 0) (result.Exit, flag "ok" result.Report, (items "diagnostics" result.Report).Length)
        let form = fields result.Lines "form-kernel: "
        expect name (verdict, guards, proved, 0) (form.["verdict"], int form.["nbang"], int form.["formPrem"], int form.["diffs"])
    for name, total, pending, col in ["positive", 9, 0, 0; "reject_eq", 1, 1, 5; "reject_head", 5, 3, 5
                                      "reject_order", 2, 1, 14; "reject_store", 1, 1, 5] do
        let result = compile (__SOURCE_DIRECTORY__ </> "generic_index_witness" </> (name + ".clef")) work "serial"
        let report = result.Report
        let summary = prop "summary" report
        obligations name total pending summary
        if pending > 0 then
            let d = items "diagnostics" report |> single name
            expect name (1, false, "CCS8483", "ArrayBoundsUnsettled", 6, col)
                (result.Exit, flag "ok" report, str "code" d, str "category" d, num "line" d, num "col" d)
        else
            let cs = prop "contracts" summary
            let count = report |> prop "saturation" |> prop "kernelTelemetry" |> prop "obligationsByKind" |> num "ArrBounds"
            expect name (0, true, 7, 8, 8) (result.Exit, flag "ok" report, count, num "total" cs, num "proved" cs)
    printfn "PASS real enclosures and generic index witnesses (8/8)"

let files dir =
    Directory.GetFiles(dir, "*.clef") |> Array.map Path.GetFileNameWithoutExtension |> Array.sort

let runFixtures () =
    let rows =
        File.ReadAllLines(root </> "cases.tsv")
        |> Array.map (fun line ->
            let row = line.Split('\t')
            let pair = row.[0].StartsWith "pair/"
            expect "manifest row width" (if pair then 6 else 5) row.Length
            if pair then row.[0] <- row.[0].Substring 5
            pair, row)
    let pairs, regular = rows |> Array.partition fst
    let mutable failed = 0
    if not pairedOnly then
        expect "fixture inventory" (files root |> Array.filter ((<>) "Replay"))
            (regular |> Array.map (fun (_, row) -> row.[0]) |> Array.sort)
        for _, row in regular do
            try
                isolated (runCase row.[0] row.[1] row.[2] row.[3] row.[4])
                printfn "PASS %s" row.[0]
            with ex ->
                printfn "FAIL %s %s" row.[0] ex.Message
                failed <- failed + 1
        printfn "%d/%d passed" (regular.Length - failed) regular.Length
    let directory = __SOURCE_DIRECTORY__ </> "semantic_distillation_axis2"
    let fixtures = files directory
    if fixtures.Length = 0 then failwith "Empty paired fixture inventory"
    expect "paired inventory" [|for name in fixtures do yield name, "helper"; yield name, "inline"|]
        (pairs |> Array.map (fun (_, row) -> row.[0], row.[1]) |> Array.sort)
    let mutable failures = Set.empty
    let mutable direct, extracted = 0, 0
    for _, row in pairs do
        let name, side = row.[0], row.[1]
        try
            isolated (pairedCase directory name side row.[2] row.[3] row.[4] row.[5])
            printfn "PASS %s %s" name side
            if side = "inline" then direct <- direct + 1 else extracted <- extracted + 1
        with ex ->
            printfn "FAIL %s %s %s" name side ex.Message
            failures <- Set.add name failures
    printfn "%d/%d pairs passed (%d inline, %d helper)" (fixtures.Length - failures.Count) fixtures.Length direct extracted
    if failed > 0 || not failures.IsEmpty then exit 1

isolated postwriteControls
isolated referenceControls
isolated witnessControls
runFixtures ()
