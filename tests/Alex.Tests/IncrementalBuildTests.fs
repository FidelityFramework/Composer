module Alex.Tests.IncrementalBuildTests

open System
open System.IO
open System.Diagnostics
open Fidelity.Data.JSON
module J = Core.JsonEncoding
open System.Threading
open System.Threading.Tasks
open Xunit
open Core.Types.Pipeline
open Core.IncrementalBuild

let private good result = Result.defaultWith failwith result
let private await task = (task: System.Threading.Tasks.Task<_>).GetAwaiter().GetResult()
let private errors diagnostics =
    diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)

let private context =
    { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = "owned-by-generation"; IntermediatesDir = None
      SolverObserver = Core.Observation.emptyObserver ()
      TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
      PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
      DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = false; ExternLibraries = Set.empty
      NativeLink = NativeLinkOptions.Empty; EmbeddedTarget = None; XtensaTarget = None; Deploy = false }

let private source insertion includeFirst second =
    "module IncrementalFixture\n" + insertion +
    (if includeFirst then "let first () = true\n" else "") +
    "let second () = " + second + "\n[<EntryPoint>]\nlet main _ =\n    " +
    (if includeFirst then "if first () then (if second () then 0 else 1) else 2\n"
     else "if second () then 0 else 1\n")

let private request source =
    let checkedSource = MemoryWitnessTests.checkMemoryProgram source "incremental-fixture.clef"
    Assert.Empty(errors checkedSource.Diagnostics)
    let revision = Fixtures.publish checkedSource.Graph
    let proof = Core.ProofDispatch.dischargeSource revision None |> good
    { Revision = revision; SourceProof = proof; Target = Core.Types.Dialects.CPU; Context = context }

let private objects accepted =
    let document = J.parse(File.ReadAllText accepted.ObjectManifest)
    (document |> J.field "regions" |> J.asArray)
    |> Seq.map (fun row -> (row |> J.field "Identity" |> J.asText),
                           ((row |> J.field "BitcodePath" |> J.asText), (row |> J.field "BitcodeSha256" |> J.asText)))
    |> Map.ofSeq

/// Each region's LTO cache entries (name, digest, created by this link).
let private cacheEntries accepted =
    let document = J.parse(File.ReadAllText accepted.ObjectManifest)
    (document |> J.field "regions" |> J.asArray)
    |> Seq.map (fun row ->
        (row |> J.field "Identity" |> J.asText),
        (row |> J.field "CacheEntries" |> J.asArray |> List.map (fun entry ->
            (entry |> J.field "Name" |> J.asText), (entry |> J.field "Sha256" |> J.asText), (entry |> J.field "Created" |> J.asBoolean))))
    |> Map.ofSeq

/// The exact tools a generation launched, and the cache it linked against.
let private launched accepted =
    let document = J.parse(File.ReadAllText accepted.ObjectManifest)
    document |> J.field "launched" |> J.asArray |> List.map (fun row -> row |> J.field "Name" |> J.asText) |> Set.ofList

let private cacheFiles accepted =
    let document = J.parse(File.ReadAllText accepted.ObjectManifest)
    let directory = document |> J.field "cache" |> J.field "Directory" |> J.asText
    Directory.GetFiles(directory, "llvmcache-*")
    |> Array.filter (fun path -> Path.GetFileName path <> "llvmcache.timestamp")
    |> Array.map (fun path -> Path.GetFileName path, (File.ReadAllBytes path |> System.Security.Cryptography.SHA256.HashData |> Convert.ToHexString, File.GetLastWriteTimeUtc path))
    |> Map.ofArray

let private fst3 (value, _, _) = value
let private snd3 (_, value, _) = value

let private runJson (value: Core.IncrementalBuild.Run) =
    J.object [ "Generation", J.int64 value.Generation; "SourceVersion", J.text value.SourceVersion
               "ExitCode", J.integer value.ExitCode; "StandardOutput", J.text value.StandardOutput
               "StandardError", J.text value.StandardError ] |> J.serialize

[<Fact>]
let ``failed session construction releases its directory lease before collection`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-failed-construction-" + Guid.NewGuid().ToString("N"))
    // Warm constructor/close before excluding incidental finalization from the
    // actual failure/retry interval. Collection is not a recovery operation.
    do
        use warm = new Session(directory + "-warm")
        warm.Reserve "warm" |> ignore
    let manifest = Path.Combine(directory, "current.json")
    Directory.CreateDirectory manifest |> ignore
    Assert.True(GC.TryStartNoGCRegion(64L * 1024L * 1024L, true), "Could not establish the no-GC construction control")
    try
        let failure = Record.Exception(fun () ->
            use unexpected = new Session(directory)
            unexpected.Reserve "unexpected" |> ignore)
        Assert.NotNull failure
        Assert.True(failure :? IOException || failure :? UnauthorizedAccessException, failure.ToString())
        Directory.Delete manifest
        use replacement = new Session(directory)
        replacement.Reserve "immediate-retry" |> ignore
        Assert.ThrowsAny<IOException>(fun () ->
            use duplicate = new Session(directory)
            duplicate.Reserve "must-be-excluded" |> ignore) |> ignore
    finally GC.EndNoGCRegion()

[<Fact>]
let ``directory ownership excludes replacement until admitted work and close join`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-construction-close-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    let held = TaskCompletionSource<Result<unit, string>>(TaskCreationOptions.RunContinuationsAsynchronously)
    let work = session.OwnAsync(CancellationToken.None, fun _ -> held.Task)
    let closing = session.CloseAsync()
    try
        Assert.False(closing.IsCompleted, "Close cannot release a directory while its admitted operation is held")
        Assert.ThrowsAny<IOException>(fun () ->
            use premature = new Session(directory)
            premature.Reserve "too-early" |> ignore) |> ignore
    finally held.TrySetResult(Ok ()) |> ignore
    work.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> good
    closing.WaitAsync(TimeSpan.FromSeconds 10.).GetAwaiter().GetResult()
    Assert.Same(closing, session.CloseAsync())
    use replacement = new Session(directory)
    replacement.Reserve "joined-replacement" |> ignore

[<Fact>]
let ``changed input at final acceptance withholds an otherwise completed native artifact`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-refused-inputs-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    let ticket = session.Reserve "input-change-during-backend"
    let mutable validations = 0
    let validate () =
        validations <- validations + 1
        if validations = 1 then Ok () else Error "test input receipt changed during backend work"
    match session.BuildValidatedAsync(ticket, request (source "" true "false"), validate, CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("input receipt changed", reason)
    | Ok _ -> failwith "Changed input obtained publication authority"
    Assert.Equal(2, validations)
    Assert.True session.Current.IsNone
    let manifest = J.parse(File.ReadAllText session.ManifestPath)
    Assert.Equal("failed", (manifest |> J.field "status" |> J.asText))
    Assert.Empty(Directory.GetFiles(directory, "accepted.json", SearchOption.AllDirectories))

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``retirement releases lease but a held native build cannot publish into its replacement`` failPersistence =
    let directory = Path.Combine(Path.GetTempPath(), "composer-retired-build-" + Guid.NewGuid().ToString("N"))
    let session = new Session(directory)
    let dispose () = (session :> IDisposable).Dispose()
    use entered = new ManualResetEventSlim(false)
    use released = new ManualResetEventSlim(false)
    let input = request (source "" true "false")
    let validate () =
        entered.Set()
        if released.Wait(TimeSpan.FromSeconds 60.) then Ok () else Error "Test did not release held validation"
    let pending = session.BuildValidatedAsync(session.Reserve "held-build", input, validate, CancellationToken.None)
    try
        Assert.True(entered.Wait(TimeSpan.FromSeconds 60.), "Build did not reach the validation barrier")
        if failPersistence then
            File.Delete session.ManifestPath
            Directory.CreateDirectory session.ManifestPath |> ignore
        let closing = session.CloseAsync()
        Assert.Same(closing, session.CloseAsync())
        Assert.True session.Current.IsNone
        Assert.False(closing.IsCompleted, "Close must join the held native callback before reporting even a persistence failure")
        Assert.ThrowsAny<IOException>(fun () ->
            use replacement = new Session(directory)
            replacement.Reserve "too-early" |> ignore) |> ignore
        released.Set()
        match pending.WaitAsync(TimeSpan.FromSeconds 90.) |> await with
        | Error reason -> Assert.True(reason.Contains "superseded" || reason.Contains "canceled", reason)
        | Ok _ -> failwith "Retired build became current"
        if failPersistence then
            let failure = Assert.ThrowsAny<IOException>(fun () -> closing.WaitAsync(TimeSpan.FromSeconds 90.).GetAwaiter().GetResult())
            Directory.Delete session.ManifestPath
            Assert.Same(failure, Record.Exception(Action dispose))
        else closing.WaitAsync(TimeSpan.FromSeconds 90.).GetAwaiter().GetResult()
        use replacement = new Session(directory)
        replacement.Reserve "replacement-owner" |> ignore
        let replacementStatus = File.ReadAllText replacement.ManifestPath
        Assert.True session.Current.IsNone
        Assert.Empty(Directory.GetFiles(directory, "program", SearchOption.AllDirectories))
        Assert.Empty(Directory.GetFiles(directory, "accepted.json", SearchOption.AllDirectories))
        Assert.Same(closing, session.CloseAsync())
        Assert.Equal(replacementStatus, File.ReadAllText replacement.ManifestPath)
    finally
        released.Set()
        try pending.WaitAsync(TimeSpan.FromSeconds 90.) |> await |> ignore with _ -> ()
        try dispose () with _ -> ()

[<Fact>]
let ``execution withdraws corrupted missing and changed-input current artifacts`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-refused-run-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    let input = request (source "" true "true")
    let build label = session.BuildAsync(session.Reserve label, input, CancellationToken.None) |> await |> good
    let assertWithdrawn () =
        Assert.True session.Current.IsNone
        let manifest = J.parse(File.ReadAllText session.ManifestPath)
        Assert.Equal("failed", (manifest |> J.field "status" |> J.asText))
        Assert.Equal("", (manifest |> J.field "artifact" |> J.asText))
    build "changed-input-during-run" |> ignore
    let mutable checks = 0
    let validate _ =
        checks <- checks + 1
        if checks = 1 then Ok () else Error "input changed during execution"
    match session.RunValidatedAsync([], validate, CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("input changed", reason)
    | Ok _ -> failwith "Execution accepted changed inputs"
    Assert.Equal(2, checks)
    assertWithdrawn()
    let corrupted = build "corrupted-elf"
    File.AppendAllText(corrupted.ArtifactPath, "changed executable")
    Assert.True(session.RunCurrentAsync([], CancellationToken.None) |> await |> Result.isError)
    assertWithdrawn()
    let deleted = build "missing-elf"
    File.Delete deleted.ArtifactPath
    Assert.True(session.RunCurrentAsync([], CancellationToken.None) |> await |> Result.isError)
    assertWithdrawn()

[<Fact>]
let ``retirement keeps directory ownership until a held native build has completed`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-close-join-" + Guid.NewGuid().ToString("N"))
    let session = new Session(directory)
    let dispose () = (session :> IDisposable).Dispose()
    use entered = new ManualResetEventSlim(false)
    use released = new ManualResetEventSlim(false)
    let validate () =
        entered.Set()
        if released.Wait(TimeSpan.FromSeconds 60.) then Ok () else Error "Test did not release owned build"
    let input = request (source "" true "true")
    let pending = session.BuildValidatedAsync(session.Reserve "held-build", input, validate, CancellationToken.None)
    let mutable closing: System.Threading.Tasks.Task option = None
    try
        Assert.True(entered.Wait(TimeSpan.FromSeconds 60.), "Build did not reach its actual validation callback")
        let join = System.Threading.Tasks.Task.Run(Action dispose)
        closing <- Some join
        // Reserve's refusal observes retirement through the same gate. It does
        // not infer physical completion from elapsed time or task scheduling.
        let retired () =
            try session.Reserve "retirement-probe" |> ignore; false
            with :? ObjectDisposedException -> true
        Assert.True(SpinWait.SpinUntil(Func<bool> retired, TimeSpan.FromSeconds 5.), "Session did not retire")
        Assert.True session.Current.IsNone
        Assert.ThrowsAny<IOException>(fun () ->
            use replacement = new Session(directory)
            replacement.Reserve "must-not-acquire-before-join" |> ignore) |> ignore
        Assert.False(join.IsCompleted, "Dispose released ownership while its native build callback remained held")
        released.Set()
        Assert.True(pending.WaitAsync(TimeSpan.FromSeconds 90.) |> await |> Result.isError)
        join.WaitAsync(TimeSpan.FromSeconds 90.).GetAwaiter().GetResult()
        use replacement = new Session(directory)
        replacement.Reserve "after-physical-join" |> ignore
        Assert.Empty(Directory.GetFiles(directory, "accepted.json", SearchOption.AllDirectories))
    finally
        released.Set()
        try pending.WaitAsync(TimeSpan.FromSeconds 90.) |> await |> ignore with _ -> ()
        closing |> Option.iter (fun task -> try task.WaitAsync(TimeSpan.FromSeconds 90.).GetAwaiter().GetResult() with _ -> ())
        try dispose () with _ -> ()

[<Fact>]
let ``canceling a process joins its actual exit and both output streams`` () =
    let start = ProcessStartInfo("dotnet", UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
    start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "native-tool-fixture", "NativeToolFixture.dll"))
    start.ArgumentList.Add "--ready-sleep"
    use child = new Process(StartInfo = start)
    Assert.True(child.Start())
    use cancellation = new CancellationTokenSource()
    try
        Assert.Equal("ready", child.StandardOutput.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult())
        let stdout = child.StandardOutput.ReadToEndAsync()
        let stderr = child.StandardError.ReadToEndAsync()
        cancellation.Cancel()
        let pending = ProcessLifetime.collectAsync child stdout stderr cancellation.Token
        Assert.ThrowsAnyAsync<OperationCanceledException>(fun () -> pending :> Task).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() |> ignore
        Assert.True child.HasExited
        Assert.True stdout.IsCompletedSuccessfully
        Assert.True stderr.IsCompletedSuccessfully
        Assert.Equal("", stdout.Result)
        Assert.Equal("error-ready\n", stderr.Result)
    finally
        if not child.HasExited then child.Kill(true)
        Assert.True(child.WaitForExit 5000, "Test child remained alive after cleanup")

[<Fact>]
let ``canceled process collection retains each independently held output cleanup`` () =
    let start = ProcessStartInfo("dotnet", UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
    start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "native-tool-fixture", "NativeToolFixture.dll"))
    start.ArgumentList.Add "--streams"
    use child = new Process(StartInfo = start)
    Assert.True(child.Start())
    let releaseOut = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let releaseError = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let stdout = task {
        let! text = child.StandardOutput.ReadToEndAsync()
        do! releaseOut.Task
        return text
    }
    let stderr = task {
        let! text = child.StandardError.ReadToEndAsync()
        do! releaseError.Task
        return text
    }
    use cancellation = new CancellationTokenSource()
    try
        Assert.True(child.WaitForExit 5000)
        cancellation.Cancel()
        let pending = ProcessLifetime.collectAsync child stdout stderr cancellation.Token
        Assert.False(pending.IsCompleted, "Canceled exit cannot release either output owner")
        releaseOut.TrySetResult() |> ignore
        Assert.Equal("out", stdout.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult())
        Assert.False(pending.IsCompleted, "The independent stderr cleanup is still held")
        releaseError.TrySetResult() |> ignore
        Assert.ThrowsAnyAsync<OperationCanceledException>(fun () -> pending :> Task).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() |> ignore
        Assert.Equal("err", stderr.Result)
    finally
        releaseOut.TrySetResult() |> ignore
        releaseError.TrySetResult() |> ignore
        if not child.HasExited then child.Kill(true)
        child.WaitForExit 5000 |> ignore
        Task.WhenAll([| stdout; stderr |]).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() |> ignore

[<Fact>]
let ``close joins a caller cancellation callback after the operation body has completed`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-callback-join-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    use caller = new CancellationTokenSource()
    use entered = new ManualResetEventSlim(false)
    use callbackEntered = new ManualResetEventSlim(false)
    use releaseCallback = new ManualResetEventSlim(false)
    let releaseOperation = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let bodyReturned = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let mutable registration = Unchecked.defaultof<CancellationTokenRegistration>
    let pending = session.OwnAsync(caller.Token, fun cancellation -> task {
        registration <- cancellation.Register(fun () ->
            callbackEntered.Set()
            Assert.True(releaseCallback.Wait(TimeSpan.FromSeconds 10.), "Test did not release the cancellation callback"))
        entered.Set()
        do! releaseOperation.Task
        bodyReturned.TrySetResult() |> ignore
        return Ok ()
    })
    let mutable canceling: Task option = None
    try
        Assert.True(entered.Wait(TimeSpan.FromSeconds 5.))
        let cancel = Task.Run(Action caller.Cancel)
        canceling <- Some cancel
        Assert.True(callbackEntered.Wait(TimeSpan.FromSeconds 5.))
        releaseOperation.TrySetResult() |> ignore
        bodyReturned.Task.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        let closing = session.CloseAsync()
        Assert.False(closing.IsCompleted, "Operation return is not callback completion")
        Assert.False(pending.IsCompleted, "Caller-triggered cancellation callback must remain owned")
        Assert.ThrowsAny<IOException>(fun () ->
            use replacement = new Session(directory)
            replacement.Reserve "callback-still-owned" |> ignore) |> ignore
        releaseCallback.Set()
        cancel.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        pending.WaitAsync(TimeSpan.FromSeconds 5.) |> await |> good
        closing.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        use replacement = new Session(directory)
        replacement.Reserve "callback-drained" |> ignore
    finally
        releaseOperation.TrySetResult() |> ignore
        releaseCallback.Set()
        try pending.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> ignore with _ -> ()
        canceling |> Option.iter (fun task -> try task.WaitAsync(TimeSpan.FromSeconds 10.).GetAwaiter().GetResult() with _ -> ())
        registration.Dispose()

[<Fact>]
let ``cvc5 deadline joins actual exit and an independently held input owner`` () =
    let solver = Clef.Compiler.Utilities.HostTools.findSolver (Environment.GetEnvironmentVariable "PATH")
    let start = ProcessStartInfo(solver, UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true)
    start.ArgumentList.Add "--lang=smt2"
    use child = new Process(StartInfo = start)
    Assert.True(child.Start())
    let output = child.StandardOutput.ReadToEndAsync()
    let errors = child.StandardError.ReadToEndAsync()
    let releaseInput = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let writer = task {
        do! releaseInput.Task
        child.StandardInput.Close()
    }
    use deadline = new CancellationTokenSource(TimeSpan.FromMilliseconds 50.)
    let pending = Composer.Hosting.ProcessLifetime.collectAsync child output errors (Some(writer :> Task)) deadline.Token
    try
        Assert.True(child.WaitForExit 5000, "Deadline did not terminate the actual solver")
        Task.WhenAll([| output; errors |]).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() |> ignore
        Assert.True deadline.IsCancellationRequested
        Assert.False(pending.IsCompleted, "Exited cvc5 does not release the held input owner")
        releaseInput.SetResult()
        Assert.ThrowsAnyAsync<OperationCanceledException>(fun () -> pending :> Task).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() |> ignore
        Assert.True writer.IsCompletedSuccessfully
    finally
        releaseInput.TrySetResult() |> ignore
        if not child.HasExited then child.Kill(true)
        child.WaitForExit 5000 |> ignore
        try pending.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() |> ignore with _ -> ()

[<Fact>]
let ``output failure preserves its identity after every other input and output owner joins`` () =
    let start = ProcessStartInfo("dotnet", UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
    start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "native-tool-fixture", "NativeToolFixture.dll"))
    start.ArgumentList.Add "--streams"
    use child = new Process(StartInfo = start)
    Assert.True(child.Start())
    let expected = IOException "output cleanup failed"
    let releaseError = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let releaseInput = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let output: Task<string> = task {
        let! _ = child.StandardOutput.ReadToEndAsync()
        return raise expected
    }
    let errors = task {
        let! text = child.StandardError.ReadToEndAsync()
        do! releaseError.Task
        return text
    }
    let pending = Composer.Hosting.ProcessLifetime.collectAsync child output errors (Some(releaseInput.Task :> Task)) CancellationToken.None
    try
        Assert.True(child.WaitForExit 5000)
        Assert.ThrowsAsync<IOException>(fun () -> output :> Task).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() |> ignore
        Assert.False(pending.IsCompleted)
        releaseError.SetResult()
        Assert.Equal("err", errors.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult())
        Assert.False(pending.IsCompleted, "Input cleanup remains held after both readers settle")
        releaseInput.SetResult()
        let actual = Assert.ThrowsAsync<IOException>(fun () -> pending :> Task).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        Assert.Same(expected, actual)
    finally
        releaseError.TrySetResult() |> ignore
        releaseInput.TrySetResult() |> ignore
        if not child.HasExited then child.Kill(true)
        child.WaitForExit 5000 |> ignore
        try pending.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() |> ignore with _ -> ()

[<Fact>]
let ``reservation before deferred run invocation refuses the old artifact before launch validation`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-reserve-launch-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    session.BuildAsync(session.Reserve "accepted", request (source "" true "true"), CancellationToken.None) |> await |> good |> ignore
    use entered = new ManualResetEventSlim(false)
    use released = new ManualResetEventSlim(false)
    let mutable validations = 0
    let validate _ = Interlocked.Increment(&validations) |> ignore; Ok ()
    let pending = Task.Run<Result<Run, string>>(Func<Task<Result<Run, string>>>(fun () -> task {
        entered.Set()
        Assert.True(released.Wait(TimeSpan.FromSeconds 10.))
        return! session.RunValidatedAsync([], validate, CancellationToken.None)
    }))
    try
        Assert.True(entered.Wait(TimeSpan.FromSeconds 5.))
        session.Reserve "before-source-write" |> ignore
        Assert.True session.Current.IsNone
        released.Set()
        match pending.WaitAsync(TimeSpan.FromSeconds 10.) |> await with
        | Error reason -> Assert.Contains("No accepted artifact", reason)
        | Ok _ -> failwith "Deferred old artifact acquired launch authority"
        Assert.Equal(0, validations)
    finally
        released.Set()
        try pending.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> ignore with _ -> ()

[<Fact>]
let ``project close joins both owners and preserves both independent failures`` () =
    let source = TaskCompletionSource<Result<unit, string>>(TaskCreationOptions.RunContinuationsAsynchronously)
    let native = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let nativeFailure = IOException "native lease close failed"
    let pending = Core.CompilationOrchestrator.ProjectLifetime.joinAsync source.Task native.Task
    try
        // A failed native owner cannot release the still-held source owner.
        native.SetException nativeFailure
        Assert.False(pending.IsCompleted)
        source.SetResult(Error "source physical close failed")
        let failure = Assert.ThrowsAsync<AggregateException>(fun () -> pending :> Task).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        Assert.Equal(2, failure.InnerExceptions.Count)
        Assert.Contains(failure.InnerExceptions, fun error -> error.Message = "source physical close failed")
        Assert.Contains(failure.InnerExceptions, fun error -> error = (nativeFailure :> exn))
    finally
        source.TrySetResult(Ok ()) |> ignore
        native.TrySetResult() |> ignore
        try pending.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() with _ -> ()

[<Fact>]
let ``source close failure still waits for native cleanup`` () =
    let source = Task.FromResult(Error "source physical close failed")
    let native = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let pending = Core.CompilationOrchestrator.ProjectLifetime.joinAsync source native.Task
    try
        Assert.False(pending.IsCompleted)
        native.SetResult()
        let failure = Assert.ThrowsAsync<InvalidOperationException>(fun () -> pending :> Task).WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        Assert.Equal("source physical close failed", failure.Message)
    finally
        native.TrySetResult() |> ignore
        try pending.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult() with _ -> ()

[<Fact>]
let ``a real launch that wins reservation remains owned and its old generation is withdrawn`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-launch-wins-" + Guid.NewGuid().ToString("N"))
    use started = new ManualResetEventSlim(false)
    use released = new ManualResetEventSlim(false)
    let mutable launches = 0
    let launch (childProcess: Process) =
        let actual = childProcess.Start()
        Assert.True actual
        Interlocked.Increment(&launches) |> ignore
        started.Set()
        Assert.True(released.Wait(TimeSpan.FromSeconds 10.), "Test did not release the real launcher")
        actual
    use session = new Session(directory, launch)
    let accepted = session.BuildAsync(session.Reserve "initial", request (source "" true "true"), CancellationToken.None) |> await |> good
    let pending = Task.Run<Result<Run, string>>(Func<Task<Result<Run, string>>>(fun () -> session.RunCurrentAsync([], CancellationToken.None)))
    try
        Assert.True(started.Wait(TimeSpan.FromSeconds 5.), "The actual Process.Start did not run")
        Assert.Equal(1, launches)
        // The actual launch has already won. Reservation may now withdraw its
        // result but cannot rewrite history into a never-started execution.
        released.Set()
        session.Reserve "after-actual-launch" |> ignore
        Assert.True session.Current.IsNone
        match pending.WaitAsync(TimeSpan.FromSeconds 10.) |> await with
        | Ok completed ->
            // A fast program may also complete its final acceptance before the
            // reservation. That receipt remains explicitly its old generation.
            Assert.Equal(accepted.Generation, completed.Generation)
            Assert.Equal(0, completed.ExitCode)
        | Error reason -> Assert.Contains("superseded", reason)
        Assert.Equal(1, launches)
        session.CloseAsync().WaitAsync(TimeSpan.FromSeconds 10.).GetAwaiter().GetResult()
    finally
        released.Set()
        try pending.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> ignore with _ -> ()

[<Fact>]
let ``real source edits retain unaffected witnesses and native objects with fresh proof and current execution`` () =
    let evidence = Environment.GetEnvironmentVariable("COMPOSER_INCREMENTAL_EVIDENCE") |> Option.ofObj
    let directory = Path.Combine(Option.defaultValue (Path.GetTempPath()) evidence, "composer-incremental-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    evidence |> Option.iter (fun root -> File.WriteAllText(Path.Combine(root, "last-session.txt"), directory))
    let firstIdentity, secondIdentity = "callable:IncrementalFixture:first", "callable:IncrementalFixture:second"
    let build version (text: string) exitCode =
        let ticket = session.Reserve version
        Assert.True session.Current.IsNone
        File.WriteAllText(Path.Combine(directory, version + ".clef"), text)
        let result = session.BuildAsync(ticket, request text, CancellationToken.None) |> await |> good
        Assert.Equal(version, session.Current.Value.SourceVersion)
        let executed = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
        Assert.Equal(exitCode, executed.ExitCode)
        Assert.Equal("", executed.StandardOutput)
        Assert.Equal("", executed.StandardError)
        Assert.Equal(result.Generation, executed.Generation)
        File.WriteAllText(Path.Combine(Path.GetDirectoryName result.ArtifactPath, "run.json"), runJson executed)
        result
    let initialSource = source "" true "false"
    let cold = build "cold" initialSource 1
    Assert.Contains(firstIdentity, cold.CompiledObjects)
    Assert.Contains(secondIdentity, cold.CompiledObjects)
    Assert.Empty cold.Witnesses.Retained
    let coldObjects = objects cold
    // The route launches only the manifest-verified MLIR, opt and LLD tools;
    // llc, llvm-link and C drivers are refused before any process starts.
    Assert.Equal<Set<string>>(set ["ld.lld"; "mlir-opt"; "mlir-translate"; "opt"], launched cold)
    let coldCache = cacheEntries cold
    for identity in [firstIdentity; secondIdentity] do
        let entry = Assert.Single(coldCache[identity])
        let _, _, created = entry
        Assert.True(created, identity + " generated its first cache entry")
    let coldFiles = cacheFiles cold
    let unchanged = build "unchanged" initialSource 1
    for identity in [firstIdentity; secondIdentity] do
        Assert.Contains(identity, unchanged.Witnesses.Retained)
        Assert.Equal(0, unchanged.Witnesses.WitnessedNodes[identity])
        Assert.Contains(identity, unchanged.ReusedObjects)
        Assert.Equal(coldObjects[identity], (objects unchanged)[identity])
        let name, digest, created = Assert.Single((cacheEntries unchanged)[identity])
        Assert.False created
        Assert.Equal(coldFiles[name], (cacheFiles unchanged)[name])
        let coldName, coldDigest, _ = coldCache[identity].Head
        Assert.Equal((coldName, coldDigest), (name, digest))
    let beforeEdit = cacheFiles unchanged
    let edited = build "body-edit" (source "" true "true") 0
    Assert.Contains(firstIdentity, edited.Witnesses.Retained)
    Assert.Contains(firstIdentity, edited.ReusedObjects)
    Assert.Contains(secondIdentity, edited.Witnesses.Changed)
    Assert.Contains(secondIdentity, edited.CompiledObjects)
    Assert.Equal(coldObjects[firstIdentity], (objects edited)[firstIdentity])
    Assert.NotEqual(coldObjects[secondIdentity], (objects edited)[secondIdentity])
    // Differential reuse journey: the unchanged region's cache entry is the
    // same file, untouched; only the edited region generated a new entry.
    let editedCache = cacheEntries edited
    let firstName, firstDigest, firstCreated = Assert.Single(editedCache[firstIdentity])
    Assert.False firstCreated
    Assert.Equal(beforeEdit[firstName], (cacheFiles edited)[firstName])
    Assert.Equal((fst3 coldCache[firstIdentity].Head, snd3 coldCache[firstIdentity].Head), (firstName, firstDigest))
    let secondName, _, secondCreated = Assert.Single(editedCache[secondIdentity])
    Assert.True secondCreated
    Assert.False(beforeEdit.ContainsKey secondName)
    let createdNow = (cacheFiles edited) |> Map.filter (fun name _ -> not (beforeEdit.ContainsKey name)) |> Map.keys |> Set.ofSeq
    Assert.Contains(secondName, createdNow)
    Assert.DoesNotContain(firstName, createdNow)
    Assert.Equal<Set<string>>(set ["ld.lld"; "mlir-opt"; "mlir-translate"; "opt"], launched edited)
    let inserted = build "inserted-declaration" (source "let unused () = false\n" true "true") 0
    for identity in [firstIdentity; secondIdentity] do
        Assert.Contains(identity, inserted.Witnesses.Retained)
        Assert.Contains(identity, inserted.ReusedObjects)
        Assert.Equal((objects edited)[identity], (objects inserted)[identity])
    let docShifted = build "doc-comment-shift" (source "/// Header doc comment shifting SourceRange lines.\n/// Second doc comment line.\n\n" true "true") 0
    for identity in [firstIdentity; secondIdentity] do
        Assert.Contains(identity, docShifted.Witnesses.Retained)
        Assert.Contains(identity, docShifted.ReusedObjects)
        Assert.Equal((objects inserted)[identity], (objects docShifted)[identity])
    let deleted = build "deleted-function" (source "" false "true") 0
    Assert.Contains(firstIdentity, deleted.Witnesses.Retired)
    Assert.Contains(firstIdentity, deleted.RetiredObjects)
    Assert.False((objects deleted).ContainsKey firstIdentity)
    Assert.Contains(secondIdentity, deleted.ReusedObjects)

    let invalidTicket = session.Reserve "invalid-edit"
    let invalidSource = source "" false "missingName"
    File.WriteAllText(Path.Combine(directory, "invalid-edit.clef"), invalidSource)
    let invalid = MemoryWitnessTests.checkMemoryProgram invalidSource "incremental-fixture.clef"
    Assert.NotEmpty(errors invalid.Diagnostics)
    session.Reject(invalidTicket, "source check refused invalid edit") |> ignore
    Assert.True session.Current.IsNone
    match session.RunCurrentAsync([], CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("No accepted artifact", reason)
    | Ok _ -> failwith "Invalid edit executed an older artifact"
    Assert.True(File.Exists deleted.ArtifactPath)

    let staleRequest = request (source "" false "false")
    let staleTicket = session.Reserve "superseded-build"
    let pending = session.BuildAsync(staleTicket, staleRequest, CancellationToken.None)
    let latestTicket = session.Reserve "latest-edit"
    match pending |> await with
    | Error reason -> Assert.Contains("superseded", reason)
    | Ok _ -> failwith "Superseded build became current"
    Assert.True session.Current.IsNone
    let manifest = J.parse(File.ReadAllText session.ManifestPath)
    Assert.Equal("latest-edit", (manifest |> J.field "sourceVersion" |> J.asText))
    Assert.Equal("pending", (manifest |> J.field "status" |> J.asText))
    let final = session.BuildAsync(latestTicket, request (source "" false "true"), CancellationToken.None) |> await |> good
    Assert.Contains(secondIdentity, final.ReusedObjects)
    Assert.Equal((objects deleted)[secondIdentity], (objects final)[secondIdentity])
    Assert.Equal(0, (session.RunCurrentAsync([], CancellationToken.None) |> await |> good).ExitCode)

    let bitcodePath, _ = (objects final)[secondIdentity]
    File.AppendAllText(bitcodePath, "deliberate retained bitcode corruption")
    let corruptTicket = session.Reserve "corrupted-prior-object"
    match session.BuildAsync(corruptTicket, request (source "" false "true"), CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("Retained bitcode is missing or changed", reason)
    | Ok _ -> failwith "Corrupted retained bitcode was accepted"
    Assert.True session.Current.IsNone
    Assert.Equal(final.ArtifactSha256, File.ReadAllBytes final.ArtifactPath |> System.Security.Cryptography.SHA256.HashData |> Convert.ToHexString)

[<Fact>]
let ``unchanged original program closures retain objects with combined bitcode and fresh environment proof`` () =
    let evidence = Environment.GetEnvironmentVariable("COMPOSER_INCREMENTAL_EVIDENCE") |> Option.ofObj
    let directory = Path.Combine(Option.defaultValue Fixtures.scratchRoot evidence, "closures-session-" + Guid.NewGuid().ToString("N"))
    let projectDirectory = Path.Combine(directory, "project")
    Directory.CreateDirectory projectDirectory |> ignore
    let templatePath = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../samples/console/FidelityHelloWorld/04a_ProgramClosures/ProgramClosures.fidproj"))
    let projectPath = Path.Combine(projectDirectory, "ProgramClosures.fidproj")
    File.WriteAllText(projectPath, Fixtures.rewritePlatformProject (File.ReadAllText templatePath))
    File.Copy(Path.Combine(Path.GetDirectoryName templatePath, "ProgramClosures.clef"), Path.Combine(projectDirectory, "ProgramClosures.clef"), true)
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject projectPath |> good
    Assert.Empty(errors checkedProject.CheckResult.Diagnostics)
    let native = checkedProject.CheckResult.Graph
    let revision = Fixtures.publish native
    use session = new Session(directory)
    evidence |> Option.iter (fun root -> File.WriteAllText(Path.Combine(root, "last-closures-session.txt"), directory))
    let build version revision libraries =
        let ticket = session.Reserve version
        // This is the unchanged published revision gate: source and MLIR solver
        // receipts are fresh, while the program's semantic contracts are equal.
        let proof = Core.ProofDispatch.dischargeSource revision None |> good
        let request = { Revision = revision; SourceProof = proof; Target = Core.Types.Dialects.CPU; Context = { context with ExternLibraries = libraries } }
        let accepted = session.BuildAsync(ticket, request, CancellationToken.None) |> await |> good
        let run = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
        Assert.Equal(0, run.ExitCode)
        Assert.Equal("formed\nformed\nformed\nstart\nfirst\nsecond\nalias\nshared\n", run.StandardOutput)
        Assert.Equal("", run.StandardError)
        File.WriteAllText(Path.Combine(Path.GetDirectoryName accepted.ArtifactPath, "run.json"), runJson run)
        let proofDirectory = Directory.GetDirectories(Path.GetDirectoryName accepted.ArtifactPath, "program.proof-*") |> Assert.Single
        let document = J.parse(File.ReadAllText(Path.Combine(proofDirectory, "artifact-receipt.json")))
        let receipt = document
        Assert.Equal(3, (receipt |> J.field "WritableEnvironments" |> J.asArray |> List.length))
        let lowered = (receipt |> J.field "LoweredEnvironments" |> J.asArray) |> Seq.toList |> Assert.Single
        Assert.Equal(7, (lowered |> J.field "Calls" |> J.asArray |> List.length))
        Assert.True(File.Exists(Path.Combine(proofDirectory, "MemoryMap.vo")))
        accepted
    let linkArguments (accepted: Accepted) =
        File.ReadAllText accepted.ObjectManifest |> J.parse |> J.field "link" |> J.field "Arguments"
        |> J.asArray |> List.map J.asText
    let alexOutput (accepted: Accepted) =
        File.ReadAllText(Path.Combine(Path.GetDirectoryName accepted.ObjectManifest, "07_output.mlir"))

    let cold = build "closures-cold" revision context.ExternLibraries
    let retained = build "closures-unchanged" revision context.ExternLibraries
    Assert.Empty retained.CompiledObjects
    Assert.Equal<Map<string, string * string>>(objects cold, objects retained)
    Assert.Equal(cold.CompiledObjects.Length, retained.ReusedObjects.Length)

    Assert.DoesNotContain("m", revision.Emission.Boundary.Links)
    Assert.DoesNotContain("-lm", linkArguments cold)
    Assert.DoesNotContain("-lm", linkArguments retained)
    let hostLink = build "closures-host-link" revision (Set.add "m" context.ExternLibraries)
    Assert.Contains("-lm", linkArguments hostLink)
    Assert.Equal(alexOutput retained, alexOutput hostLink)

    let published = { revision.Emission.Boundary with Links = Set.add "m" revision.Emission.Boundary.Links }
    let withPublishedLink = { revision with Emission = { revision.Emission with Boundary = published } }
    Assert.Empty(Fidelity.PSG.Integrity.check withPublishedLink)
    let witnessed =
        Alex.Generation.generate { Revision = withPublishedLink; Target = Alex.Target.CPU }
        |> Result.mapError _.Reason |> good
    Assert.Equal<Set<string>>(published.Links, witnessed.Links)
    let publishedLink = build "closures-published-link" withPublishedLink context.ExternLibraries
    Assert.Contains("-lm", linkArguments publishedLink)

// Classified boundary control (#114):
// 1. Absent union payload (`Error false`) is refused at source checking by
//    Baker's N3-SOURCE-INACTIVITY rule (`CCS8414`).
// 2. Present union payload (`Ok first`) publishes `CallableBranches` with
//    `WholeRevision` scope and one `Common` witness region, rebuilds its whole
//    witnessed scope across revisions, completes paired source/MLIR solver
//    discharge, and rejects another revision's proof receipt, while native ELF
//    admission remains gated at `ArtifactProof.prepare` on the 2-byte union
//    carrier `AllocStatic`.
[<Fact>]
let ``Result branch authority rebuilds its whole scope and rejects another revisions proof receipt`` () =
    let tag : Clef.Compiler.NativeTypedTree.NativeTypes.NumericRepresentation =
        { Name = "int8"; Capability = "native"; Family = "int"; Bits = 8
          MinMagnitude = "-128"; MaxMagnitude = "127"; Boundary = "wrap" }
    let absentPayloadText =
        "module BranchAuthorityFixture\n" +
        "let first (value: bool) = value\n" +
        "let fallback (value: bool) = false\n" +
        "let input () : Result<bool -> bool, bool> = Error false\n" +
        "[<EntryPoint>]\nlet main _ = if Result.defaultValue fallback (input ()) true then 0 else 1\n"
    let refusedSource =
        MemoryWitnessTests.checkMemoryProgramWithRepresentations [tag] absentPayloadText "branch-absent-payload.clef"
    let refusedErrors = errors refusedSource.Diagnostics
    let refusedMessages = refusedErrors |> List.map _.Message
    Assert.Equal(2, refusedErrors.Length)
    Assert.All(refusedErrors, fun diagnostic -> Assert.Equal("CCS8414", diagnostic.Code))
    Assert.Contains(refusedMessages, fun msg -> msg.Contains("A callable projection names an absent union payload; it needs source inactivity evidence before demand may be excluded.", StringComparison.Ordinal))
    Assert.Contains(refusedMessages, fun msg -> msg.Contains("The aggregate result requires one exact closed unit application and its original returned constructor.", StringComparison.Ordinal))
    Assert.True(Clef.Compiler.NativeService.hasErrors refusedSource)
    let text invert =
        "module BranchAuthorityFixture\n" +
        "let first (value: bool) = " + (if invert then "not value" else "value") + "\n" +
        "let fallback (value: bool) = false\n" +
        "let input () : Result<bool -> bool, bool> = Ok first\n" +
        "[<EntryPoint>]\nlet main _ = if Result.defaultValue fallback (input ()) true then 0 else 1\n"
    let request invert =
        let source =
            MemoryWitnessTests.checkMemoryProgramWithRepresentations [tag] (text invert) "branch-native.clef"
        Assert.Empty(errors source.Diagnostics)
        let revision = Fixtures.publish source.Graph
        Assert.Empty(Fidelity.PSG.Integrity.check revision)
        let proof = Core.ProofDispatch.dischargeSource revision None |> good
        { Revision = revision; SourceProof = proof; Target = Core.Types.Dialects.CPU; Context = context }
    let initial = request false
    let changed = request true
    for input in [initial; changed] do
        let authority = input.Revision.Codata.CallableBranches
        Assert.Equal(Fidelity.PSG.CallableBranchScope.WholeRevision, authority.Scope)
        Assert.NotEmpty authority.Observations
        Assert.Equal(authority, input.Revision.Emission.Callable.Branches)
        let regions = input.Revision.Codata.WitnessSegmentation.Value.Regions
        Assert.Equal(Fidelity.PSG.WitnessRegionKind.Common, (Assert.Single regions).Flavor)
    Assert.NotEqual(initial.SourceProof.Evidence.Invocation, changed.SourceProof.Evidence.Invocation)
    let directory = Path.Combine(Fixtures.scratchRoot, "composer-result-branch-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let coldWitnessed =
            Core.Witnessing.witnessSelective initial.Revision initial.Target (Some directory) (Some initial.SourceProof) None
            |> Result.mapError _.Reason
            |> good
        Assert.Empty coldWitnessed.Statistics.Retained
        Assert.Equal<string list>(["common"], coldWitnessed.Statistics.Changed)
        let coldProof = coldWitnessed.Outcome.Input.Catalog.Value.Proof.Value
        let coldMlir = Core.ProofDispatch.dischargeMlir coldProof (Some directory) |> good
        Core.WitnessArtifacts.validateProof coldWitnessed.Outcome.Input.Catalog.Value.Scope { coldProof with Mlir = Some coldMlir } |> good
        let editedWitnessed =
            Core.Witnessing.witnessSelective changed.Revision changed.Target (Some directory) (Some changed.SourceProof) (Some coldWitnessed.State)
            |> Result.mapError _.Reason
            |> good
        Assert.Empty editedWitnessed.Statistics.Retained
        Assert.Equal<string list>(["common"], editedWitnessed.Statistics.Changed)
        let editedProof = editedWitnessed.Outcome.Input.Catalog.Value.Proof.Value
        let editedMlir = Core.ProofDispatch.dischargeMlir editedProof (Some directory) |> good
        Core.WitnessArtifacts.validateProof editedWitnessed.Outcome.Input.Catalog.Value.Scope { editedProof with Mlir = Some editedMlir } |> good
        match Core.WitnessArtifacts.validateProof editedWitnessed.Outcome.Input.Catalog.Value.Scope { editedProof with Source = Some initial.SourceProof; Mlir = Some editedMlir } with
        | Result.Error reason -> Assert.Contains("different graph snapshot", reason, StringComparison.Ordinal)
        | Result.Ok () -> failwith "A foreign revision source proof receipt was accepted by witness proof validation."
        use session = new Session(directory)
        let mismatched = { changed with SourceProof = initial.SourceProof }
        match session.BuildAsync(session.Reserve "stale-proof", mismatched, CancellationToken.None) |> await with
        | Error reason -> Assert.Contains("Source proof receipt belongs to another published revision", reason, StringComparison.Ordinal)
        | Ok _ -> failwith "A prior revision's proof receipt authorized the changed Result branch"
        Assert.True session.Current.IsNone
        match session.BuildAsync(session.Reserve "branch-ok-artifact-gate", initial, CancellationToken.None) |> await with
        | Error reason -> Assert.Contains("Artifact claim admission: Unsupported required artifact typed memory operation: AllocStatic", reason, StringComparison.Ordinal)
        | Ok _ -> failwith "Local Result union carrier AllocStatic was admitted without an EnvironmentArtifacts plan"
        Assert.True session.Current.IsNone
        Assert.True(session.RunCurrentAsync([], CancellationToken.None) |> await |> Result.isError)
    finally
        if Directory.Exists directory then Directory.Delete(directory, true)
