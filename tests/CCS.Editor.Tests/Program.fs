module Clef.Compiler.Editor.Tests

open System
open System.IO
open System.Threading
open Clef.Compiler.Editor

let check condition message = if not condition then failwith message
let equal expected actual = check (expected = actual) $"Expected {expected}; got {actual}"
let get (value: 'a option) = value |> Option.defaultWith (fun () -> failwith "Expected a current result")

let root = Path.Combine(Path.GetTempPath(), "ccs-editor-tests-" + Guid.NewGuid().ToString("N"))

let write (name: string) (text: string) =
    let file = Path.Combine(root, name)
    Directory.CreateDirectory(Path.GetDirectoryName file) |> ignore
    File.WriteAllText(file, text)
    Path.GetFullPath(file).Replace('\\', '/')

let inputFileChecks () =
    let common = write "declarations/sources/Common.clef" "module Common\nlet value = 1\n"
    let alternate = write "declarations/sources/Alternate.clef" "module Common\nlet value = 2\n"
    let left = write "code/Left.clef" "module Left\nlet value = Common.value\n"
    let right = write "code/Right.clef" "module Right\nlet value = Common.value\n"
    let main = write "app/Main.clef" "module Main\nlet value = Left.value + Right.value\n"
    let manifest dependencies sources =
        $"[package]\nname = \"input-files\"\n[compilation]\ntarget = \"library\"\n[dependencies]\n{dependencies}\n[build]\nsources = [{sources}]\noutput_kind = \"library\"\n"
    let commonManifest = write "declarations/deep/Common.fidproj" (manifest "" "\"../sources/Common.clef\"")
    let commonDependency = "common = { path = \"../declarations/deep/Common.fidproj\" }"
    let leftManifest = write "manifests/Left.fidproj" (manifest commonDependency "\"../code/Left.clef\"")
    let rightManifest = write "manifests/Right.fidproj" (manifest commonDependency "\"../code/Right.clef\"")
    let mainManifest = write "app/App.fidproj" (manifest
        "left = { path = \"../manifests/Left.fidproj\" }\nright = { path = \"../manifests/Right.fidproj\" }" "\"Main.clef\"")
    let session = EditorSession(mainManifest)
    let first = session.CheckAsync(Map.empty).Result |> get
    check first.Failure.IsNone $"Dependency fixture failed: {first.Failure}"
    equal [common; left; right; main] (first.Sources |> List.map (fun s -> s.FilePath))
    equal (Set.ofList [mainManifest; leftManifest; rightManifest; commonManifest; common; left; right; main]) (Set.ofList first.InputFiles)
    equal first.InputFiles.Length (Set.count (Set.ofList first.InputFiles))
    File.WriteAllText(commonManifest, manifest "" "\"../sources/Alternate.clef\"")
    let next = session.CheckAsync(Map.empty).Result |> get
    check (List.contains alternate next.InputFiles) "Manifest edit did not replace the watched source."
    check (not (List.contains common next.InputFiles)) "Removed source remained in the current input set."
    equal [alternate; left; right; main] (next.Sources |> List.map (fun s -> s.FilePath))
    session.CloseAsync().GetAwaiter().GetResult()
    printfn "PASS exact external manifest/source inputs, diamond dependencies, and manifest edit"

let volatileEditAndHoverChecks () =
    let src = "module EditorSample\nlet add x y = x + y\n[<EntryPoint>]\nlet main _ = add 20 22\n"
    let mainFile = write "hover/Main.clef" src
    let proj = write "hover/Sample.fidproj" "[package]\nname = \"EditorSample\"\n[compilation]\ntarget = \"cpu\"\n[build]\nsources = [\"Main.clef\"]\noutput_kind = \"console\"\n"
    let session = EditorSession(proj)
    let s1 = session.CheckAsync(Map.empty).Result |> get
    check s1.Failure.IsNone $"Sample check failed: {s1.Failure}"
    let errs1 = s1.Diagnostics |> List.filter (fun d -> d.EffectiveSeverity = "Error")
    check errs1.IsEmpty $"Expected clean check; got {errs1}"
    let retained = EditorViewJson.snapshot s1

    // Unsaved volatile edit introducing a type mismatch must advance revision and leave disk untouched
    let broken = src.Replace("add 20 22", "add 20 \"bad\"")
    let s2 = session.CheckAsync(Map.ofList [ mainFile, broken ]).Result |> get
    check (s2.Revision > s1.Revision) "Volatile edit did not advance revision"
    let errs2 = s2.Diagnostics |> List.filter (fun d -> d.EffectiveSeverity = "Error")
    check (not errs2.IsEmpty) "Type error in volatile edit was not surfaced"

    // Unsaved repair restores clean diagnostics and never mutated disk or prior snapshot
    let s3 = session.CheckAsync(Map.empty).Result |> get
    check (s3.Revision > s2.Revision) "Repair did not advance revision"
    let errs3 = s3.Diagnostics |> List.filter (fun d -> d.EffectiveSeverity = "Error")
    check errs3.IsEmpty $"Repair did not clear diagnostics: {errs3}"
    equal src (File.ReadAllText mainFile)
    equal retained (EditorViewJson.snapshot s1)
    session.CloseAsync().GetAwaiter().GetResult()
    printfn "PASS volatile edit, type diagnostic surfacing, unsaved repair, and immutable snapshots"

let proofReceiptCancellationCheck () =
    let ob : ObligationView = {
        Id = "ob_cancel_test"
        NodeId = 0
        Kind = "DivisorNonZero"
        Logic = "QF_LIA"
        Statement = "divisor is non-zero"
        Source = "test.clef:1:1"
        Refs = []
        Range = None
        Premises = []
        SmtLib = Some "(reset)\n(set-logic QF_LIA)\n(declare-const x Int)\n(assert (and (>= x 1) (<= x 10)))\n(assert (= x 0))\n(check-sat)\n"
        QueryHash = Some "hash-cancel-test"
        MissingPremises = []
        PremisesSmtLib = None
        Role = None
        TrustedBase = []
        Obligation = Fidelity.PHG.PhgBehavioralStores.PhgObligation(0, 0, Fidelity.PHG.PhgBehavioralStores.PhgObligationKind.DivisorNonZero, Fidelity.PHG.PhgBehavioralStores.PhgObligationStatus.PendingSolver, 1L, 10L, 64)
    }
    use cancelled = new CancellationTokenSource()
    cancelled.Cancel()
    let mutable caught = false
    try
        ProofReceipts.checkAsync ob cancelled.Token |> fun t -> t.GetAwaiter().GetResult() |> ignore
    with :? OperationCanceledException -> caught <- true
    check caught "Caller cancellation must propagate as OperationCanceledException."
    printfn "PASS ProofReceipts cancellation boundary"

[<EntryPoint>]
let main _ =
    Directory.CreateDirectory root |> ignore
    try
        inputFileChecks ()
        volatileEditAndHoverChecks ()
        proofReceiptCancellationCheck ()
        LifetimeChecks.run ()
        JsonRpcChecks.run ()
        printfn "All CCS.Editor + Lattice.Server checks passed."
        0
    finally
        try Directory.Delete(root, true) with _ -> ()
