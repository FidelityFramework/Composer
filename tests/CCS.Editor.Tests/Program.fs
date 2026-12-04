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

let incrementalParityAndLatencyBenchmark () =
    let sampleProj =
        Path.GetFullPath(
            Path.Combine(
                AppContext.BaseDirectory,
                "..", "..", "..", "..", "..",
                "samples", "console", "FidelityHelloWorld", "15d_SequenceAdditive", "SequenceAdditive.fidproj"))
    let projPath, mainFile, origText, targetToken =
        if File.Exists sampleProj then
            let dir = Path.GetDirectoryName sampleProj
            let mf = Path.GetFullPath(Path.Combine(dir, "SequenceAdditive.clef")).Replace('\\', '/')
            sampleProj, mf, File.ReadAllText mf, "yield 1"
        else
            let src = "module BenchSample\nlet helper a b = a + b\n[<EntryPoint>]\nlet main _ =\n    let x = helper 10 20\n    x\n"
            let mf = write "bench/Main.clef" src
            let p = write "bench/Bench.fidproj" "[package]\nname = \"BenchSample\"\n[compilation]\ntarget = \"cpu\"\n[build]\nsources = [\"Main.clef\"]\noutput_kind = \"console\"\n"
            p, mf, src, "helper 10 20"

    let incSession = EditorSession(projPath)
    let coldWarmup = incSession.CheckAsync(Map.empty).Result |> get
    check coldWarmup.Failure.IsNone $"Initial incremental check failed: {coldWarmup.Failure}"
    let fileCount = coldWarmup.Sources.Length

    // Pick a concrete hover coordinate on the main file from the initial snapshot
    let mutable hoverLine = 0
    let mutable hoverCol = 0
    let mainLines = origText.Split('\n')
    for li = 0 to mainLines.Length - 1 do
        let idx = mainLines.[li].IndexOf("main", StringComparison.Ordinal)
        if hoverLine = 0 && idx >= 0 then
            hoverLine <- li
            hoverCol <- idx

    let timesMs = Array.zeroCreate<float> 50
    let mutable lastEditedText = origText
    let mutable lastSnap = coldWarmup
    let mutable lastHover : HoverView option = None
    for step = 1 to 50 do
        let replacement =
            if targetToken = "yield 1" then $"yield {step}"
            else $"helper {step} 20"
        let edited =
            let i = origText.IndexOf(targetToken, StringComparison.Ordinal)
            if i >= 0 then origText.Substring(0, i) + replacement + origText.Substring(i + targetToken.Length)
            else origText + $"\n// edit {step}\n"
        lastEditedText <- edited
        let sw = System.Diagnostics.Stopwatch.StartNew()
        let snap = incSession.CheckAsync(Map.ofList [ mainFile, edited ]).Result |> get
        let hover = incSession.TryHover(snap.Revision, mainFile, hoverLine, hoverCol)
        sw.Stop()
        timesMs.[step - 1] <- sw.Elapsed.TotalMilliseconds
        lastSnap <- snap
        lastHover <- hover
        check snap.Failure.IsNone $"Incremental edit #{step} failed: {snap.Failure}"

    // Exact parity check against a brand-new cold EditorSession on edit #50
    let coldSession = EditorSession(projPath)
    let coldSnap = coldSession.CheckAsync(Map.ofList [ mainFile, lastEditedText ]).Result |> get
    let coldHover = coldSession.TryHover(coldSnap.Revision, mainFile, hoverLine, hoverCol)
    equal (coldSnap.Diagnostics |> List.map (fun d -> d.Code, d.EffectiveSeverity, d.Range))
          (lastSnap.Diagnostics |> List.map (fun d -> d.Code, d.EffectiveSeverity, d.Range))
    equal coldSnap.Obligations.Length lastSnap.Obligations.Length
    equal (coldHover |> Option.map (fun h -> h.Kind, h.Type, h.Name))
          (lastHover |> Option.map (fun h -> h.Kind, h.Type, h.Name))

    Array.Sort(timesMs)
    let p50 = timesMs.[24]
    let p95 = timesMs.[47]
    let minMs = timesMs.[0]
    let maxMs = timesMs.[49]
    incSession.CloseAsync().GetAwaiter().GetResult()
    coldSession.CloseAsync().GetAwaiter().GetResult()
    printfn "PASS 50-edit incremental parity & latency (%d files): min=%.2f ms, p50=%.2f ms, p95=%.2f ms, max=%.2f ms" fileCount minMs p50 p95 maxMs

[<EntryPoint>]
let main _ =
    Directory.CreateDirectory root |> ignore
    try
        inputFileChecks ()
        volatileEditAndHoverChecks ()
        proofReceiptCancellationCheck ()
        incrementalParityAndLatencyBenchmark ()
        LifetimeChecks.run ()
        JsonRpcChecks.run ()
        printfn "All CCS.Editor + Lattice.Server checks passed."
        0
    finally
        try Directory.Delete(root, true) with _ -> ()
