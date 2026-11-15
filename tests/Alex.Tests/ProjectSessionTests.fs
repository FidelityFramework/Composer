module Alex.Tests.ProjectSessionTests

open System
open System.IO
open Fidelity.Data.JSON
module J = Core.JsonEncoding
open System.Threading
open System.Threading.Tasks
open Xunit
open Core.CompilationOrchestrator

let private good result = Result.defaultWith failwith result
let private await (work: System.Threading.Tasks.Task<_>) = work.GetAwaiter().GetResult()
let private expectDiagnosticRefusal (result: Result<'a, string>) =
    match result with
    | Error reason when reason.Contains("deliberate proof tool refusal after diagnostic handoff", StringComparison.Ordinal) -> ()
    | Error reason -> failwithf "Unexpected diagnostic proof refusal: %s" reason
    | Ok _ -> failwith "The deliberately refused proof tool unexpectedly succeeded"
let private awaitHandoff (entered: Task<BuildCapture>) (build: Task<Result<'a, string>>) =
    let first = Task.WhenAny(entered :> Task, build :> Task).WaitAsync(TimeSpan.FromSeconds 30.) |> await
    if first = (build :> Task) then
        match await build with
        | Error reason -> failwithf "Build refused before diagnostic handoff: %s" reason
        | Ok _ -> failwith "Build completed before diagnostic handoff"
    await entered
let private objects (accepted: Core.IncrementalBuild.Accepted) =
    let document = J.parse(File.ReadAllText accepted.ObjectManifest)
    (document |> J.field "regions" |> J.asArray)
    |> Seq.map (fun row ->
        let identity = (row |> J.field "Identity" |> J.asText)
        let path = (row |> J.field "BitcodePath" |> J.asText)
        let expected = (row |> J.field "BitcodeSha256" |> J.asText)
        let actual = File.ReadAllBytes path |> System.Security.Cryptography.SHA256.HashData |> Convert.ToHexString
        Assert.True(String.Equals(expected, actual, StringComparison.OrdinalIgnoreCase))
        identity, (path, expected))
    |> Map.ofSeq
let private fixtureFor realComparisons =
    let root = Environment.GetEnvironmentVariable("COMPOSER_INCREMENTAL_EVIDENCE") |> Option.ofObj |> Option.defaultValue Fixtures.scratchRoot
    let directory = Path.Combine(root, "project-session-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    let template = Path.GetFullPath(__SOURCE_DIRECTORY__ + "/../../samples/console/FidelityHelloWorld/04a_ProgramClosures/ProgramClosures.fidproj")
    let projectPath = Path.Combine(directory, "IncrementalFixture.fidproj")
    let project =
        File.ReadAllText(template).Replace("ProgramClosures", "IncrementalFixture")
        |> Fixtures.rewritePlatformProject
    File.WriteAllText(projectPath, project)
    let sourcePath = Path.Combine(directory, "IncrementalFixture.clef")
    let text value =
        if realComparisons then
            let comparison = match value with "true" -> "left < right" | "false" -> "left > right" | other -> other
            "module IncrementalFixture\nlet first (left: float) (right: float) = left < right\nlet second (left: float) (right: float) = " + comparison +
            "\n[<EntryPoint>]\nlet main _ = if first 1.25 2.5 then (if second 1.25 2.5 then 0 else 1) else 2\n"
        else "module IncrementalFixture\nlet first () = true\nlet second () = " + value + "\n[<EntryPoint>]\nlet main _ = if first () then (if second () then 0 else 1) else 2\n"
    File.WriteAllText(sourcePath, text "false")
    let options =
        { ProjectPath = projectPath; OutputPath = None; ArtifactsDirectory = None
          TargetTriple = None; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
          KeepIntermediates = false; PruneIntermediates = false; EmitMLIROnly = false; EmitLLVMOnly = false
          Verbose = false; ShowTiming = false; TreatWarningsAsErrors = false; Deploy = false }
    directory, sourcePath, text, options

let private fixture () = fixtureFor false

/// Binary input controls do not assert that this empty archive implements a function.
let private archiveFixture mapping =
    let root =
        Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../artifacts/explicit-archive-inputs"))

    let directory = Path.Combine(root, Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    let archive = Path.Combine(directory, "libcall_twice.a")
    File.WriteAllBytes(archive, System.Text.Encoding.ASCII.GetBytes("!<arch>\n"))
    let project = Path.Combine(directory, "ArchiveInput.fidproj")
    File.WriteAllText(Path.Combine(directory, "ArchiveInput.clef"), "module ArchiveInput\nlet value = 0\n")

    File.WriteAllText(
        project,
        "[package]\nname=\"ArchiveInput\"\n[compilation]\ntarget=\"cpu\"\n[build]\nsources=[\"ArchiveInput.clef\"]\n[link]\nlibraries=[\"call_twice\"]\narchives="
        + mapping
        + "\n"
    )

    project, archive

[<Fact>]
let ``explicit archive bytes change sourceVersion while timestamps do not`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let first = Core.ProjectInputs.capture project |> good
    Assert.Contains(archive, Core.ProjectInputs.dependencies first)
    let input = Core.ProjectInputs.archives first |> List.exactlyOne
    Assert.Equal(archive, input.Path)
    File.SetLastWriteTimeUtc(archive, File.GetLastWriteTimeUtc(archive).AddSeconds(2.0))
    let timestampOnly = Core.ProjectInputs.capture project |> good
    Assert.Equal(Core.ProjectInputs.identity first, Core.ProjectInputs.identity timestampOnly)
    File.AppendAllText(archive, "changed")
    let changed = Core.ProjectInputs.capture project |> good
    Assert.NotEqual<string>(Core.ProjectInputs.identity first, Core.ProjectInputs.identity changed)
    Assert.NotEqual<string>(input.Sha256, (Core.ProjectInputs.archives changed |> List.exactlyOne).Sha256)

    match Core.ProjectInputs.validateCurrent first with
    | Error reason -> Assert.Contains("changed", reason)
    | Ok _ -> failwith "Changed archive retained current input authority"

[<Fact>]
let ``selected archive byte event withdraws its generation and restoration needs a fresh ticket`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let snapshot = Core.ProjectInputs.capture project |> good
    let original = File.ReadAllBytes archive
    use native = new Core.IncrementalBuild.Session(Path.Combine(Path.GetDirectoryName project, "event-session"))
    let ticket = native.Reserve "selected-archive"
    let bound = native.BindSourceVersion(ticket, Core.ProjectInputs.identity snapshot) |> good
    let received = TaskCompletionSource<Core.ProjectInputs.ArchiveChange>(TaskCreationOptions.RunContinuationsAsynchronously)
    use watch =
        Core.ProjectInputs.watchArchives snapshot (fun change ->
            if native.InvalidateInputs(bound, Core.ProjectInputs.identity snapshot, "Selected archive input changed; reserve and build a new generation") then
                received.TrySetResult change |> ignore)
        |> good
    File.AppendAllText(archive, "changed-archive-bytes")
    let change = received.Task.WaitAsync(TimeSpan.FromSeconds 10.) |> await
    Assert.Equal(archive, change.Path)
    Assert.Equal((Core.ProjectInputs.archives snapshot).Head.Sha256, change.ExpectedSha256)
    Assert.NotEqual<string option>(Some change.ExpectedSha256, change.ObservedSha256)
    File.WriteAllBytes(archive, original)
    Core.ProjectInputs.validateCurrent snapshot |> good
    match native.BindSourceVersion(bound, Core.ProjectInputs.identity snapshot) with
    | Error reason -> Assert.Equal("Cannot bind a superseded or consumed build generation", reason)
    | Ok _ -> failwith "Archive restoration revived the withdrawn ticket"
    let fresh = native.Reserve "restored-archive"
    native.BindSourceVersion(fresh, Core.ProjectInputs.identity snapshot) |> good |> ignore

[<Fact>]
let ``selected archive observer ignores equal bytes timestamps and unrelated archives`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let snapshot = Core.ProjectInputs.capture project |> good
    let observed = TaskCompletionSource<Core.ProjectInputs.ArchiveChange>(TaskCreationOptions.RunContinuationsAsynchronously)
    use watch = Core.ProjectInputs.watchArchives snapshot (fun change -> observed.TrySetResult change |> ignore) |> good
    let bytes = File.ReadAllBytes archive
    File.SetLastWriteTimeUtc(archive, File.GetLastWriteTimeUtc(archive).AddSeconds(2.))
    let replacement = Path.Combine(Path.GetDirectoryName project, "same-bytes.a")
    File.WriteAllBytes(replacement, bytes)
    File.Move(replacement, archive, true)
    File.WriteAllText(Path.Combine(Path.GetDirectoryName project, "unselected.a"), "unrelated archive bytes")
    Assert.False(observed.Task.Wait(TimeSpan.FromMilliseconds 350.), "Same-byte or unrelated event withdrew selected input authority")
    Core.ProjectInputs.validateCurrent snapshot |> good
    // A positive event also proves the same live subscription was installed.
    File.AppendAllText(archive, "selected-change")
    observed.Task.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> ignore

[<Fact>]
let ``selected archive deletion produces an exact missing-byte receipt`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let snapshot = Core.ProjectInputs.capture project |> good
    let observed = TaskCompletionSource<Core.ProjectInputs.ArchiveChange>(TaskCreationOptions.RunContinuationsAsynchronously)
    use watch = Core.ProjectInputs.watchArchives snapshot (fun change -> observed.TrySetResult change |> ignore) |> good
    File.Delete archive
    let change = observed.Task.WaitAsync(TimeSpan.FromSeconds 10.) |> await
    Assert.Equal(archive, change.Path)
    Assert.True(change.ObservedSha256.IsNone)

[<Fact>]
let ``initial archive change subscriber can reserve on another thread without holding close gate`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let options =
        { ProjectPath = project; OutputPath = None; ArtifactsDirectory = None
          TargetTriple = None; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
          KeepIntermediates = false; PruneIntermediates = false; EmitMLIROnly = false; EmitLLVMOnly = false
          Verbose = false; ShowTiming = false; TreatWarningsAsErrors = false; Deploy = false }
    let beforeWatch () = File.AppendAllText(archive, "changed-after-capture")
    use session = new ProjectSession(options, Path.Combine(Path.GetDirectoryName project, "initial-observation"), ignore, beforeWatch)
    let completed = TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously)
    use subscription = session.InputChanged.Subscribe(fun _ ->
        let reservation = Task.Run(fun () -> session.Reserve "subscriber-reservation")
        completed.TrySetResult(reservation.Wait(TimeSpan.FromSeconds 5.)) |> ignore)
    // The synchronous initial observe must release closeGate before publishing.
    // A failed build is expected: this is an input/lifetime control, not a native fixture.
    session.BuildAsync(CancellationToken.None) |> await |> ignore
    Assert.True(completed.Task.WaitAsync(TimeSpan.FromSeconds 5.) |> await,
        "Initial archive publication held closeGate while a subscriber reserved on another thread")

let private callOptionalPairLlvmIr =
    String.concat "\n" [
        "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""
        "target triple = \"x86_64-unknown-linux-gnu\""
        ""
        "define i32 @call_optional_pair(ptr %first, ptr %second) nounwind {"
        "entry:"
        "  %has_first = icmp ne ptr %first, null"
        "  br i1 %has_first, label %call_first, label %after_first"
        ""
        "call_first:"
        "  call void %first()"
        "  br label %after_first"
        ""
        "after_first:"
        "  %sel1 = select i1 %has_first, i32 1, i32 0"
        "  %has_second = icmp ne ptr %second, null"
        "  br i1 %has_second, label %call_second, label %after_second"
        ""
        "call_second:"
        "  call void %second()"
        "  br label %after_second"
        ""
        "after_second:"
        "  %sel2 = select i1 %has_second, i32 2, i32 0"
        "  %res = or i32 %sel1, %sel2"
        "  ret i32 %res"
        "}"
        ""
    ]

[<Fact>]
let ``project session archive event revokes accepted code and restores only through a new build`` () =
    let directory = Path.Combine(Fixtures.scratchRoot, "ffi-archive-events-20261016", "integration-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    let emptyToolDir = Path.Combine(directory, "empty-toolchain")
    Directory.CreateDirectory emptyToolDir |> ignore
    match
        Fixtures.buildManifestArchiveWithOverride
            (Some emptyToolDir)
            (Path.Combine(directory, "refused-build"))
            "libcall_optional_pair.a"
            "optional_pair.o"
            [ "call_optional_pair" ]
            callOptionalPairLlvmIr
    with
    | Error reason -> Assert.Equal("Toolchain tool missing: opt", reason)
    | Ok _ -> failwith "Manifest archive builder accepted a missing toolchain binary"
    let archiveReceipt =
        Fixtures.buildManifestArchive
            (Path.Combine(directory, "native-build"))
            "libcall_optional_pair.a"
            "optional_pair.o"
            [ "call_optional_pair" ]
            callOptionalPairLlvmIr
    Assert.True(File.Exists archiveReceipt.ReceiptPath)
    Assert.Equal(Composer.Hosting.NativeToolchain.identity, archiveReceipt.ManifestSha256)
    Assert.Equal<string list>([ "opt"; "ld.lld" ], archiveReceipt.Tools |> List.map _.Name)
    let archive = Path.Combine(directory, "libcall_optional_pair.a")
    let original = File.ReadAllBytes archiveReceipt.ArchivePath
    Assert.Equal(archiveReceipt.ArchiveSha256, System.Security.Cryptography.SHA256.HashData original |> Convert.ToHexString)
    File.WriteAllBytes(archive, original)
    let writeAuthorityPath = Path.Combine(directory, "write-authority.clef")
    let loadingAuthorityPath = Path.Combine(directory, "loading-authority.clef")
    let typesPath = Path.Combine(directory, "Types.clef")
    let bindingsPath = Path.Combine(directory, "OptionalMultiNative.clef")
    let mainPath = Path.Combine(directory, "Main.clef")
    let sourceLabel = archiveReceipt.SourcePath.Replace('\\', '/')
    File.WriteAllText(writeAuthorityPath, Fixtures.writeAuthoritySource)
    File.WriteAllText(
        loadingAuthorityPath,
        String.concat "\n" [
            "module OptionalMultiNativeLoading"
            ""
            "type ProcessLinkContract ="
            "  { Identity: string"
            "    Version: string"
            "    Source: string"
            "    Library: string"
            "    Runtime: string"
            "    Os: string"
            "    Arch: string"
            "    LoadAt: string"
            "    LiveUntil: string"
            "    Unloading: string"
            "    ExportedLibrary: string }"
            ""
            "let contract: ProcessLinkContract ="
            "  { Identity = \"optional-multislot-process-image\""
            "    Version = \"optional-multislot-fixture-v1\""
            sprintf "    Source = \"%s\"" sourceLabel
            "    Library = \"call_optional_pair\""
            "    Runtime = \"libc\""
            "    Os = \"linux\""
            "    Arch = \"x86_64\""
            "    LoadAt = \"ProcessStartup\""
            "    LiveUntil = \"ProcessTermination\""
            "    Unloading = \"Forbidden\""
            "    ExportedLibrary = \"Forbidden\" }"
            ""
        ]
    )
    File.WriteAllText(
        typesPath,
        "module Fidelity.OptionalMultiNative.Types\n\n// Generated by Farscape — Shared type definitions\n"
    )
    File.WriteAllText(
        bindingsPath,
        String.concat "\n" [
            "module Fidelity.OptionalMultiNative"
            ""
            "open Fidelity.OptionalMultiNative.Types"
            "open BAREWire.Descriptors"
            ""
            "type Callback_Fidelity_002E_OptionalMultiNative_003A__003A_OptionalCallbackEntry = {"
            "    Invoke: FnPtr<unit -> unit>"
            "}"
            ""
            "let Callback_Fidelity_002E_OptionalMultiNative_003A__003A_OptionalCallbackEntryDescriptor : Expr<CallbackDescriptor> ="
            "    <@"
            "        { Record = \"Callback_Fidelity_002E_OptionalMultiNative_003A__003A_OptionalCallbackEntry\""
            "          Field = \"Invoke\""
            "          Signature ="
            "            { CName = \"Fidelity.OptionalMultiNative::OptionalCallback\""
            "              Parameters = [||]"
            "              ReturnType = Void"
            "              CallingConvention = CDecl"
            "              OwnershipTransfer = Undeclared } }"
            "    @>"
            ""
            "[<FidelityExtern(\"call_optional_pair\", \"call_optional_pair\")>]"
            "let call_optional_pair (first: option<FnPtr<unit -> unit>>) (second: option<FnPtr<unit -> unit>>) : int ="
            "    NativeDefault.zeroed ()"
            ""
            "let call_optional_pairDescriptor : Expr<FunctionDescriptor> ="
            "    <@"
            "        { CName = \"call_optional_pair\""
            "          Parameters ="
            "            [|"
            "              { Name = \"first\"; Type = Entry \"Fidelity.OptionalMultiNative.call_optional_pairCallback0InvocationContract\"; PassBy = Value }"
            "              { Name = \"second\"; Type = Entry \"Fidelity.OptionalMultiNative.call_optional_pairCallback1InvocationContract\"; PassBy = Value }"
            "            |]"
            "          ReturnType = Integer (Signed, 32)"
            "          CallingConvention = CDecl"
            "          OwnershipTransfer = Undeclared }"
            "    @>"
            ""
            "let call_optional_pairCallback0Scope : Expr<ScopedCallbackDescriptor> ="
            "    <@"
            "        { BAREWire.Descriptors.ScopedCallbackDescriptor.Binding = \"Fidelity.OptionalMultiNative.call_optional_pair\""
            "          Parameter = \"first\" }"
            "    @>"
            ""
            "let call_optional_pairCallback0InvocationContract : Expr<CallbackInvocationContract> ="
            "    <@"
            "        { Binding = \"Fidelity.OptionalMultiNative.call_optional_pair\""
            "          Parameter = 0"
            "          Signature ="
            "            { Parameters = [||]"
            "              ReturnType = Void"
            "              CallingConvention = CDecl }"
            "          Hypothesis ="
            "            { Identity = \"fixture.call_optional_pair.first.callback\""
            "              Version = \"optional-multislot-fixture-v1\""
            sprintf "              Source = \"%s\" }" sourceLabel
            "          Scope = \"Fidelity.OptionalMultiNative.call_optional_pairCallback0Scope\" }"
            "    @>"
            ""
            "let call_optional_pairCallback0AbsenceContract : Expr<CallbackAbsenceContract> ="
            "    <@"
            "        { BAREWire.Descriptors.CallbackAbsenceContract.Binding = \"Fidelity.OptionalMultiNative.call_optional_pair\""
            "          Parameter = 0"
            "          Hypothesis ="
            "            { Identity = \"fixture.call_optional_pair.first.absence\""
            "              Version = \"optional-multislot-fixture-v1\""
            sprintf "              Source = \"%s\" } }" sourceLabel
            "    @>"
            ""
            "let call_optional_pairCallback1Scope : Expr<ScopedCallbackDescriptor> ="
            "    <@"
            "        { BAREWire.Descriptors.ScopedCallbackDescriptor.Binding = \"Fidelity.OptionalMultiNative.call_optional_pair\""
            "          Parameter = \"second\" }"
            "    @>"
            ""
            "let call_optional_pairCallback1InvocationContract : Expr<CallbackInvocationContract> ="
            "    <@"
            "        { Binding = \"Fidelity.OptionalMultiNative.call_optional_pair\""
            "          Parameter = 1"
            "          Signature ="
            "            { Parameters = [||]"
            "              ReturnType = Void"
            "              CallingConvention = CDecl }"
            "          Hypothesis ="
            "            { Identity = \"fixture.call_optional_pair.second.callback\""
            "              Version = \"optional-multislot-fixture-v1\""
            sprintf "              Source = \"%s\" }" sourceLabel
            "          Scope = \"Fidelity.OptionalMultiNative.call_optional_pairCallback1Scope\" }"
            "    @>"
            ""
            "let call_optional_pairCallback1AbsenceContract : Expr<CallbackAbsenceContract> ="
            "    <@"
            "        { BAREWire.Descriptors.CallbackAbsenceContract.Binding = \"Fidelity.OptionalMultiNative.call_optional_pair\""
            "          Parameter = 1"
            "          Hypothesis ="
            "            { Identity = \"fixture.call_optional_pair.second.absence\""
            "              Version = \"optional-multislot-fixture-v1\""
            sprintf "              Source = \"%s\" } }" sourceLabel
            "    @>"
            ""
        ]
    )
    File.WriteAllText(
        mainPath,
        String.concat "\n" [
            "module OptionalSlotsSomeNone"
            ""
            "let callback () ="
            "    let text = \"slot-callback\\n\""
            "    let _ = Sys.write 1 text.Bytes text.Length"
            "    ()"
            ""
            "[<EntryPoint>]"
            "let main _ ="
            "    let present = Some (FnPtr.ofFunction callback)"
            "    let absent: option<FnPtr<unit -> unit>> = None"
            "    let result = Fidelity.OptionalMultiNative.call_optional_pair present absent"
            "    if result = 1 then 0 else 41"
            ""
        ]
    )
    let project = Path.Combine(directory, "SomeNone.fidproj")
    let bareWirePath = Fixtures.bareWireBindingMetadataProjectPath.Replace('\\', '/')
    let archiveNormalized = archive.Replace('\\', '/')
    File.WriteAllText(
        project,
        String.concat "\n" [
            "[package]"
            "name = \"OptionalSlotsSomeNone\""
            "version = \"0.1.0\""
            "[compilation]"
            "target = \"cpu\""
            "memory_model = \"stack_only\""
            "[build]"
            "output_kind = \"console\""
            "output = \"optional-slots-SomeNone\""
            "sources = [\"write-authority.clef\", \"loading-authority.clef\", \"Types.clef\", \"OptionalMultiNative.clef\", \"Main.clef\"]"
            "[platform]"
            "description = \"WriteAuthority.description\""
            "loading = \"OptionalMultiNativeLoading.contract\""
            "runtime_model = \"libc\""
            "os = \"linux\""
            "arch = \"x86_64\""
            "[link]"
            "libraries = [\"c\", \"call_optional_pair\"]"
            sprintf "archives = { call_optional_pair = \"%s\" }" archiveNormalized
            "[dependencies]"
            sprintf "BAREWire = { path = \"%s\" }" bareWirePath
            ""
        ]
    )
    let options =
        { ProjectPath = project; OutputPath = None; ArtifactsDirectory = None
          TargetTriple = None; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
          KeepIntermediates = false; PruneIntermediates = false; EmitMLIROnly = false; EmitLLVMOnly = false
          Verbose = false; ShowTiming = false; TreatWarningsAsErrors = false; Deploy = false }
    use session = new ProjectSession(options, Path.Combine(directory, "session"))
    let changed = TaskCompletionSource<Core.ProjectInputs.ArchiveChange>(TaskCreationOptions.RunContinuationsAsynchronously)
    use subscription = session.InputChanged.Subscribe(fun (_, change) -> changed.TrySetResult change |> ignore)
    let first = session.BuildAsync(CancellationToken.None) |> await |> good
    Assert.Equal(Some first, session.Current)
    let firstRun = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
    Assert.Equal(0, firstRun.ExitCode)
    Assert.Equal("slot-callback\n", firstRun.StandardOutput)
    File.AppendAllText(archive, "archive-event-counterexample")
    let receipt = changed.Task.WaitAsync(TimeSpan.FromSeconds 10.) |> await
    Assert.Equal(archive, receipt.Path)
    Assert.True(session.Current.IsNone, "Selected archive event retained accepted native code")
    match session.RunCurrentAsync([], CancellationToken.None) |> await with
    | Error reason -> Assert.Equal("No accepted artifact for the current source generation", reason)
    | Ok _ -> failwith "Archive-invalidated code was launched"
    File.WriteAllBytes(archive, original)
    Assert.True(session.Current.IsNone, "Restoring archive bytes revived old authority")
    let restored = session.BuildAsync(CancellationToken.None) |> await |> good
    Assert.True(restored.Generation > first.Generation)
    Assert.Equal(first.SourceVersion, restored.SourceVersion)
    let restoredRun = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
    Assert.Equal(0, restoredRun.ExitCode)
    Assert.Equal("slot-callback\n", restoredRun.StandardOutput)
    Assert.True((original = File.ReadAllBytes archiveReceipt.ArchivePath), "The shared accepted archive was modified")

[<Fact>]
let ``explicit archive links its selected absolute file without library lookup`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let snapshot = Core.ProjectInputs.capture project |> good

    let options =
        { Core.Types.Pipeline.NativeLinkOptions.Empty with
            Archives = Core.ProjectInputs.archives snapshot
        }

    let owner =
        typeof<Core.Types.Pipeline.NativeLinkOptions>.Assembly.GetType("BackEnd.LLVM.Codegen")

    let method =
        owner.GetMethod(
            "linkArguments",
            System.Reflection.BindingFlags.Static
            ||| System.Reflection.BindingFlags.NonPublic
        )

    let arguments =
        method.Invoke(
            null,
            [|
                box "x86_64-unknown-linux-gnu"
                box Core.Types.Dialects.DeploymentMode.Freestanding
                box (Set.singleton "call_twice")
                box options
                box [ "current.o" ]
                box "archive-output"
            |]
        )
        :?> string list

    Assert.Contains(archive, arguments)
    Assert.DoesNotContain("-lcall_twice", arguments)

[<Theory>]
[<InlineData("{other=\"libcall_twice.a\"}", "must name a declared")>]
[<InlineData("{call_twice=3}", "must be a non-empty path string")>]
[<InlineData("[]", "archives to be a table")>]
let ``explicit archive malformed declaration refuses`` (mapping: string) (reason: string) =
    let project, _ = archiveFixture mapping

    match Core.ProjectInputs.capture project with
    | Error error -> Assert.Contains(reason, error)
    | Ok _ -> failwith "Malformed archive declaration was accepted"

[<Fact>]
let ``explicit archive missing file refuses without search fallback`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    File.Delete archive

    match Core.ProjectInputs.capture project with
    | Error reason -> Assert.Contains("Explicit archive input refused", reason)
    | Ok _ -> failwith "Missing archive was accepted"

[<Fact>]
let ``explicit dependency archive refuses instead of silently dropping its input`` () =
    let project, _ = archiveFixture "{}"
    let dependency = Path.Combine(Path.GetDirectoryName project, "Dependency.fidproj")

    File.WriteAllText(
        dependency,
        "[package]\nname=\"Dependency\"\n[compilation]\ntarget=\"library\"\n[link]\nlibraries=[\"call_twice\"]\narchives={call_twice=\"libcall_twice.a\"}\n"
    )

    File.AppendAllText(project, "[dependencies]\nDependency={path=\"Dependency.fidproj\"}\n")

    match Core.ProjectInputs.capture project with
    | Error reason -> Assert.Contains("Dependency archive declarations are unsupported", reason)
    | Ok _ -> failwith "Dependency archive input was silently dropped"

[<Fact>]
let ``explicit archive change during the link attempt refuses`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let snapshot = Core.ProjectInputs.capture project |> good

    let options =
        { Core.Types.Pipeline.NativeLinkOptions.Empty with
            Archives = Core.ProjectInputs.archives snapshot
        }

    let root = Composer.Hosting.ManagedTools.create ()
    let mutable attempted = false

    let owner =
        { root with
            Start =
                fun _ ->
                    attempted <- true
                    File.AppendAllText(archive, "changed-during-link")
                    Error "deliberate controlled link attempt; no native tool launched"
        }

    let result =
        BackEnd.LLVM.Codegen.linkBitcode
            owner
            (fun _ -> Ok ())
            { Bitcode = [ "held-module.bc" ]
              Output = Path.Combine(Path.GetDirectoryName project, "held-output")
              Target = "x86_64-unknown-linux-gnu"
              Mode = Core.Types.Dialects.DeploymentMode.Freestanding
              Libraries = Set.singleton "call_twice"
              Options = options
              Cpu = None
              Cache = None
              InputSet = Path.Combine(Path.GetDirectoryName project, "held.link-inputs")
              StorageScript = Path.Combine(Path.GetDirectoryName project, "held.storage.ld") }
            []
        |> Result.map ignore

    Assert.True attempted

    match result with
    | Error reason -> Assert.Contains("Explicit archive inputs changed", reason)
    | Ok _ -> failwith "Archive change during linking was accepted"

    root.RetireAsync() |> Async.RunSynchronously |> good

[<Fact>]
let ``explicit archive link consumes its frozen bytes across source ABA`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let original = File.ReadAllBytes archive
    let snapshot = Core.ProjectInputs.capture project |> good

    let options =
        { Core.Types.Pipeline.NativeLinkOptions.Empty with
            Archives = Core.ProjectInputs.archives snapshot
        }

    let root = Composer.Hosting.ManagedTools.create ()
    let mutable attempted = false

    let owner =
        { root with
            Start =
                fun request ->
                    attempted <- true
                    File.AppendAllText(archive, "temporary-source-change")

                    let arguments =
                        match request.Arguments with
                        | Composer.Hosting.ToolArguments.Arguments values -> values
                        | Composer.Hosting.ToolArguments.CommandLine _ -> failwith "Archive link unexpectedly used a command-line string"

                    let linked =
                        arguments
                        |> List.find (fun path -> path.EndsWith(".a", StringComparison.Ordinal))

                    Assert.NotEqual<string>(archive, linked)
                    Assert.Equal<byte>(original, File.ReadAllBytes linked)
                    File.WriteAllBytes(archive, original)
                    Error "deliberate controlled snapshot link attempt"
        }

    let result =
        BackEnd.LLVM.Codegen.linkBitcode
            owner
            (fun _ -> Ok ())
            { Bitcode = [ "held-module.bc" ]
              Output = Path.Combine(Path.GetDirectoryName project, "held-output")
              Target = "x86_64-unknown-linux-gnu"
              Mode = Core.Types.Dialects.DeploymentMode.Freestanding
              Libraries = Set.singleton "call_twice"
              Options = options
              Cpu = None
              Cache = None
              InputSet = Path.Combine(Path.GetDirectoryName project, "held.link-inputs")
              StorageScript = Path.Combine(Path.GetDirectoryName project, "held.storage.ld") }
            []
        |> Result.map ignore

    Assert.True attempted

    match result with
    | Error reason -> Assert.Contains("deliberate controlled snapshot link attempt", reason)
    | Ok _ -> failwith "Controlled link attempt unexpectedly produced an artifact"

    Core.ProjectInputs.validateCurrent snapshot |> good
    root.RetireAsync() |> Async.RunSynchronously |> good

[<Fact>]
let ``explicit archive change before run refuses before process launch`` () =
    let project, archive = archiveFixture "{call_twice=\"libcall_twice.a\"}"
    let snapshot = Core.ProjectInputs.capture project |> good
    let directory = Path.GetDirectoryName project
    // A held accepted-state fixture exercises the execution validator only;
    // it does not assert source discharge, ELF admission or native execution.
    let artifact = Path.Combine(directory, "held-artifact")
    File.WriteAllBytes(artifact, [| 1uy |])

    let accepted: Core.IncrementalBuild.Accepted =
        {
            Generation = 1L
            SourceVersion = Core.ProjectInputs.identity snapshot
            ArtifactPath = artifact
            ArtifactSha256 =
                File.ReadAllBytes artifact
                |> System.Security.Cryptography.SHA256.HashData
                |> Convert.ToHexString
            ObjectManifest = ""
            Witnesses =
                {
                    Changed = []
                    Retained = []
                    Retired = []
                    WitnessedNodes = Map.empty
                }
            CompiledObjects = []
            ReusedObjects = []
            RetiredObjects = []
        }

    let mutable launched = false

    use session =
        new Core.IncrementalBuild.Session(
            Path.Combine(directory, "run"),
            (fun _ ->
                launched <- true
                false)
        )

    let held =
        typeof<Core.IncrementalBuild.Session>
            .GetFields(
                System.Reflection.BindingFlags.Instance
                ||| System.Reflection.BindingFlags.NonPublic
            )
        |> Array.filter (fun field -> field.FieldType = typeof<Core.IncrementalBuild.Accepted option>)
        |> Array.exactlyOne

    held.SetValue(session, Some accepted)
    File.AppendAllText(archive, "changed-before-run")

    let result =
        session.RunValidatedAsync([], (fun _ -> Core.ProjectInputs.validateCurrent snapshot), CancellationToken.None)
        |> await

    Assert.False launched
    Assert.True session.Current.IsNone

    match result with
    | Error reason -> Assert.Contains("changed", reason)
    | Ok _ -> failwith "Changed archive launched the held artifact"

[<Fact>]
let ``diagnostic capture is demanded after reservation and precedes every native proof tool`` () =
    let directory, source, _, options = fixture ()
    File.WriteAllText(source, "module IncrementalFixture\nlet unused (value: int) = value + 1\n[<EntryPoint>]\nlet main _ = 0\n")
    let root = Composer.Hosting.ManagedTools.create()
    let captures = ResizeArray<BuildCapture>()
    let mutable launches = 0
    let rec instrument (owner: Composer.Hosting.ToolOwner) =
        { owner with
            Start = fun _ ->
                launches <- launches + 1
                Assert.Single captures |> ignore
                Error "deliberate proof tool refusal after diagnostic handoff"
            OpenScope = fun () -> owner.OpenScope() |> Result.map instrument }
    let capture value = async {
        let! cancellation = Async.CancellationToken
        Assert.False(cancellation.CanBeCanceled)
        Assert.Equal(0, launches)
        captures.Add(good value)
    }
    use session = new ProjectSession(options, Path.Combine(directory, "capture"), instrument root, capture = capture)
    Assert.Empty captures
    let ticket = session.Reserve "diagnostic-demand"
    Assert.Empty captures
    let result = session.BuildAsync(ticket, CancellationToken.None) |> await
    expectDiagnosticRefusal result
    Assert.True(launches > 0)
    let captured = Assert.Single captures
    let checkedInputs = Core.ProjectInputs.capture options.ProjectPath |> good
    Assert.Equal(Core.ProjectInputs.identity checkedInputs, captured.SourceVersion)
    Assert.Equal(captured.Demand, captured.Delivery.Transaction.TargetCursor.Subscription)
    Assert.Equal(1UL, captured.Delivery.Transaction.TargetRevision.Ordinal)
    Assert.StartsWith(captured.Delivery.Transaction.TargetRevision.Session + ":", captured.Demand)
    Assert.Empty(Fidelity.PSG.OccurrenceDelivery.check captured.Delivery)
    Assert.Single(captured.Delivery.Sections) |> ignore
    for body in captured.Delivery.Sections.Head.Occurrences.Values do
        Assert.True body.Body.IsReachable
        match body.Body.Kind with
        | Fidelity.PSG.SemanticKind.Binding("unused", _, _, _) -> failwith "Inactive body entered diagnostic scope."
        | _ -> ()
    Assert.True(root.RetireAsync() |> Async.RunSynchronously |> Result.isOk)

[<Fact>]
let ``diagnostic refusal control rejects an earlier input refusal`` () =
    let early = "Project input snapshot refused: missing input"
    let error = Assert.ThrowsAny<Exception>(fun () -> expectDiagnosticRefusal (Error early : Result<unit, string>))
    Assert.Contains(early, error.Message)

[<Fact>]
let ``project close cancels native ownership while accepted diagnostic handoff drains independently`` () =
    let directory, source, _, options = fixture ()
    File.WriteAllText(source, "module IncrementalFixture\n[<EntryPoint>]\nlet main _ = 0\n")
    let root = Composer.Hosting.ManagedTools.create()
    let entered = TaskCompletionSource<BuildCapture>(TaskCreationOptions.RunContinuationsAsynchronously)
    let release = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let mutable seals = 0
    let mutable launches = 0
    let rec instrument (owner: Composer.Hosting.ToolOwner) =
        { owner with
            Start = fun _ -> Interlocked.Increment(&launches) |> ignore; Error "native launch after cancellation"
            Seal = fun () -> Interlocked.Increment(&seals) |> ignore; owner.Seal()
            OpenScope = fun () -> owner.OpenScope() |> Result.map instrument }
    let capture value = async {
        let captured = good value
        let! cancellation = Async.CancellationToken
        Assert.False(cancellation.CanBeCanceled)
        entered.TrySetResult captured |> ignore
        do! release.Task |> Async.AwaitTask
        Assert.False(cancellation.IsCancellationRequested)
    }
    let session = new ProjectSession(options, Path.Combine(directory, "capture-drain"), instrument root, capture = capture)
    let build = session.BuildAsync(session.Reserve "capture-before-close", CancellationToken.None)
    try
        let captured = awaitHandoff entered.Task build
        let close = session.CloseAsync()
        Assert.True(Volatile.Read(&seals) > 0, "Project native ownership was not sealed immediately")
        Assert.False(close.IsCompleted, "Close discarded an accepted diagnostic handoff")
        Assert.Equal(0, Volatile.Read(&launches))
        release.TrySetResult() |> ignore
        close.WaitAsync(TimeSpan.FromSeconds 10.).GetAwaiter().GetResult()
        match build.WaitAsync(TimeSpan.FromSeconds 10.) |> await with
        | Error reason -> Assert.Equal("Project generation was canceled", reason)
        | Ok _ -> failwith "Build unexpectedly succeeded after project close"
        Assert.Equal(0, Volatile.Read(&launches))
        Assert.NotEmpty captured.Delivery.Sections.Head.Occurrences
        Assert.True(session.Current.IsNone)
    finally
        release.TrySetResult() |> ignore
        session.CloseAsync().GetAwaiter().GetResult()
        root.RetireAsync() |> Async.RunSynchronously |> good

[<Theory>]
[<InlineData(true)>]
[<InlineData(false)>]
let ``missing project dependencies refuse before diagnostic handoff with their exact reason`` missingPlatform =
    let directory, _, _, options = fixture ()
    let missing = Path.Combine(directory, if missingPlatform then "missing-platform.fidproj" else "missing-barewire.fidproj").Replace('\\', '/')
    let lines = File.ReadAllLines options.ProjectPath
    let changed =
        lines |> Array.collect (fun line ->
            if line.TrimStart().StartsWith("platform =", StringComparison.Ordinal) then
                if missingPlatform then [| sprintf "platform = { path = \"%s\" }" missing |]
                else [| sprintf "barewire = { path = \"%s\" }" missing; line |]
            else [| line |])
    File.WriteAllLines(options.ProjectPath, changed)
    let entered = TaskCompletionSource<BuildCapture>(TaskCreationOptions.RunContinuationsAsynchronously)
    let capture value = async { entered.TrySetResult(good value) |> ignore }
    use session = new ProjectSession(options, Path.Combine(directory, "missing-input"), capture = capture)
    let build = session.BuildAsync(session.Reserve "missing-input", CancellationToken.None)
    let error = Assert.Throws<Exception>(fun () -> awaitHandoff entered.Task build |> ignore)
    let expected =
        if missingPlatform then sprintf "Platform .fidproj not found: %s" missing
        else sprintf "Dependency 'barewire' .fidproj not found: %s. Check the path in your .fidproj dependencies." missing
    Assert.Equal("Build refused before diagnostic handoff: Project input snapshot refused: " + expected, error.Message)
    Assert.False entered.Task.IsCompleted

[<Fact>]
let ``failed project construction does not retain its native directory owner`` () =
    let directory, _, _, options = fixture ()
    let sessionDirectory = Path.Combine(directory, "failed-project-construction")
    do
        use warm = new ProjectSession(options, Path.Combine(directory, "warm"))
        warm.Reserve "warm" |> ignore
    Assert.True(GC.TryStartNoGCRegion(64L * 1024L * 1024L, true), "Could not establish the no-GC project construction control")
    try
        let invalid = { options with ProjectPath = "" }
        Assert.ThrowsAny<ArgumentException>(fun () ->
            use unexpected = new ProjectSession(invalid, sessionDirectory)
            unexpected.Reserve "unexpected" |> ignore) |> ignore
        use replacement = new ProjectSession(options, sessionDirectory)
        replacement.Reserve "immediate-project-retry" |> ignore
        Assert.ThrowsAny<IOException>(fun () ->
            use duplicate = new ProjectSession(options, sessionDirectory)
            duplicate.Reserve "must-be-excluded" |> ignore) |> ignore
    finally GC.EndNoGCRegion()

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``workspace construction failure joins native ownership and preserves cleanup faults`` failPersistence =
    let directory = Path.Combine(Path.GetTempPath(), "composer-workspace-construction-" + Guid.NewGuid().ToString("N"))
    let native = new Core.IncrementalBuild.Session(directory)
    let held = TaskCompletionSource<Result<unit, string>>(TaskCreationOptions.RunContinuationsAsynchronously)
    let work = native.OwnAsync(CancellationToken.None, fun _ -> held.Task)
    use entered = new ManualResetEventSlim(false)
    let original = InvalidOperationException("workspace construction failed")
    if failPersistence then
        File.Delete native.ManifestPath
        Directory.CreateDirectory native.ManifestPath |> ignore
    let constructing = Task.Run(Func<Clef.Compiler.Project.ProjectWorkspace<unit>>(fun () ->
        ProjectLifetime.initializeWorkspace native (fun () ->
            entered.Set()
            raise original)))
    try
        Assert.True(entered.Wait(TimeSpan.FromSeconds 10.), "Workspace factory did not enter")
        Assert.False(constructing.IsCompleted, "Construction failure returned before the native owner joined")
        Assert.ThrowsAny<IOException>(fun () ->
            use premature = new FileStream(Path.Combine(directory, ".session.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None)
            premature.Flush()) |> ignore
        held.TrySetResult(Ok ()) |> ignore
        work.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> good
        let failure = Record.Exception(fun () -> constructing.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> ignore)
        if failPersistence then
            let aggregate = Assert.IsType<AggregateException>(failure)
            Assert.Contains(aggregate.InnerExceptions, fun error -> error = (original :> exn))
            Assert.Contains(aggregate.InnerExceptions, fun error -> error :? IOException)
            Directory.Delete native.ManifestPath
        else Assert.Same(original, failure)
        use replacement = new Core.IncrementalBuild.Session(directory)
        replacement.Reserve "after-construction-cleanup" |> ignore
    finally
        held.TrySetResult(Ok ()) |> ignore
        try constructing.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> ignore with _ -> ()
        try (native :> IDisposable).Dispose() with _ -> ()

[<Fact>]
let ``concurrent reservations keep the final native and checker pair buildable`` () =
    let directory, _, _, options = fixture ()
    use firstEntered = new ManualResetEventSlim(false)
    use releaseFirst = new ManualResetEventSlim(false)
    let admission label =
        if label = "first" then
            firstEntered.Set()
            Assert.True(releaseFirst.Wait(TimeSpan.FromSeconds 30.), "Test did not release the first reservation notification")
    use session = new ProjectSession(options, Path.Combine(directory, "session"), admission)
    let first = System.Threading.Tasks.Task.Run<Core.IncrementalBuild.Ticket>(System.Func<System.Threading.Tasks.Task<_>>(fun () -> session.ReserveAsync "first"))
    try
        Assert.True(firstEntered.Wait(TimeSpan.FromSeconds 5.), "First native reservation did not reach its notification")
        // Complete the second admission while the first caller is suspended
        // before observing acknowledgement. This forces the old split-order
        // counterexample without relying on scheduler timing.
        let finalTicket = session.ReserveAsync("second").WaitAsync(TimeSpan.FromSeconds 10.) |> await
        releaseFirst.Set()
        let firstTicket = first.WaitAsync(TimeSpan.FromSeconds 10.) |> await
        let built = session.BuildAsync(finalTicket, CancellationToken.None).WaitAsync(TimeSpan.FromSeconds 90.) |> await |> good
        Assert.Equal(built.Generation, session.Current.Value.Generation)
        Assert.Equal(1, (session.RunCurrentAsync([], CancellationToken.None).WaitAsync(TimeSpan.FromSeconds 10.) |> await |> good).ExitCode)
        Assert.True(session.BuildAsync(firstTicket, CancellationToken.None).WaitAsync(TimeSpan.FromSeconds 10.) |> await |> Result.isError)
        Assert.Equal(built.Generation, session.Current.Value.Generation)
    finally
        releaseFirst.Set()
        try first.WaitAsync(TimeSpan.FromSeconds 10.) |> await |> ignore with _ -> ()

[<Fact>]
let ``project receipts reject changed manifests and checker text even after disk restoration`` () =
    let directory, sourcePath, text, options = fixture ()
    let snapshot = Core.ProjectInputs.capture options.ProjectPath |> good
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject options.ProjectPath |> good
    Core.ProjectInputs.validateChecked snapshot checkedProject |> good
    File.WriteAllText(sourcePath, text "true")
    Assert.True(Core.ProjectInputs.validateCurrent snapshot |> Result.isError)
    File.WriteAllText(sourcePath, text "false")
    Core.ProjectInputs.validateCurrent snapshot |> good
    let mixedRead = { checkedProject with SourceFiles = checkedProject.SourceFiles |> List.map (fun (path, contents) -> if path = sourcePath then path, text "true" else path, contents) }
    Assert.True(Core.ProjectInputs.validateChecked snapshot mixedRead |> Result.isError)
    File.AppendAllText(options.ProjectPath, "\n# edited manifest\n")
    Assert.True(Core.ProjectInputs.validateCurrent snapshot |> Result.isError)
    let changed = Core.ProjectInputs.capture options.ProjectPath |> good
    Assert.NotEqual<string>(Core.ProjectInputs.identity snapshot, Core.ProjectInputs.identity changed)
    let receipt = Path.Combine(directory, "input-receipt.json")
    Core.ProjectInputs.write receipt snapshot
    let document = J.parse(File.ReadAllText receipt)
    let files = (document |> J.field "files" |> J.asArray) |> Seq.map (fun row -> (row |> J.field "Path" |> J.asText)) |> Seq.toList
    Assert.Contains(options.ProjectPath, files)
    Assert.Contains(sourcePath, files)
    Assert.Contains(files, fun path -> path.EndsWith("Fidelity.Platform.fidproj", StringComparison.Ordinal))

[<Fact>]
let ``project receipts require the complete actual metadata reads even with equal options`` () =
    let _, _, _, options = fixture ()
    let snapshot = Core.ProjectInputs.capture options.ProjectPath |> good
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject options.ProjectPath |> good
    Core.ProjectInputs.validateChecked snapshot checkedProject |> good
    let manifest = checkedProject.InputFiles |> List.find (fun (path, _) -> path = options.ProjectPath)
    let changedReads = checkedProject.InputFiles |> List.map (fun (path, contents) ->
        if path = fst manifest then path, contents + "\n# different bytes read during checking\n" else path, contents)
    // Source, parsed options and on-disk bytes are all unchanged in these three
    // counterexamples. Only the retained evidence of the actual read differs.
    for incomplete in
        [ changedReads
          checkedProject.InputFiles |> List.filter (fun (path, _) -> path <> fst manifest)
          manifest :: checkedProject.InputFiles ] do
        Assert.True(Core.ProjectInputs.validateChecked snapshot { checkedProject with InputFiles = incomplete } |> Result.isError)
    Core.ProjectInputs.validateCurrent snapshot |> good

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``project host checks fresh disk edits and never runs invalid or unannounced generations`` realComparisons =
    let directory, sourcePath, text, options = fixtureFor realComparisons
    use session = new ProjectSession(options, Path.Combine(directory, "session"))
    let cold = session.BuildAsync(CancellationToken.None) |> await |> good
    let coldObjects = objects cold
    Assert.Equal(64, cold.SourceVersion.Length)
    Assert.Equal(1, (session.RunCurrentAsync([], CancellationToken.None) |> await |> good).ExitCode)
    let unchanged = session.BuildAsync(CancellationToken.None) |> await |> good
    Assert.Equal(cold.SourceVersion, unchanged.SourceVersion)
    Assert.Contains("callable:IncrementalFixture:first", unchanged.ReusedObjects)
    Assert.Contains("callable:IncrementalFixture:second", unchanged.ReusedObjects)
    Assert.Equal(0, unchanged.Witnesses.WitnessedNodes["callable:IncrementalFixture:first"])
    let unchangedObjects = objects unchanged
    for identity in ["callable:IncrementalFixture:first"; "callable:IncrementalFixture:second"] do
        Assert.Equal(coldObjects[identity], unchangedObjects[identity])
    let edit = session.Reserve "scalar-body-edit"
    Assert.True session.Current.IsNone
    File.WriteAllText(sourcePath, text "true")
    let edited = session.BuildAsync(edit, CancellationToken.None) |> await |> good
    Assert.NotEqual<string>(cold.SourceVersion, edited.SourceVersion)
    Assert.Contains("callable:IncrementalFixture:first", edited.ReusedObjects)
    Assert.Contains("callable:IncrementalFixture:second", edited.CompiledObjects)
    let editedObjects = objects edited
    Assert.Equal(coldObjects["callable:IncrementalFixture:first"], editedObjects["callable:IncrementalFixture:first"])
    Assert.NotEqual(coldObjects["callable:IncrementalFixture:second"], editedObjects["callable:IncrementalFixture:second"])
    Assert.Equal(0, (session.RunCurrentAsync([], CancellationToken.None) |> await |> good).ExitCode)
    File.WriteAllText(sourcePath, text "false")
    match session.RunCurrentAsync([], CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("changed", reason)
    | Ok _ -> failwith "Unannounced source edit ran the old artifact"
    Assert.True session.Current.IsNone
    let invalid = session.Reserve "invalid"
    File.WriteAllText(sourcePath, text "missingName")
    Assert.True(session.BuildAsync(invalid, CancellationToken.None) |> await |> Result.isError)
    Assert.True session.Current.IsNone
    File.WriteAllText(sourcePath, text "true")
    let superseded = session.Reserve "superseded-check"
    let latest = session.Reserve "latest-check"
    Assert.True(session.BuildAsync(superseded, CancellationToken.None) |> await |> Result.isError)
    Assert.True session.Current.IsNone
    let accepted = session.BuildAsync(latest, CancellationToken.None) |> await |> good
    Assert.Equal(edited.SourceVersion, accepted.SourceVersion)
    Assert.Equal(0, (session.RunCurrentAsync([], CancellationToken.None) |> await |> good).ExitCode)
    Assert.True(File.Exists(Path.Combine(directory, "session", "inputs", accepted.SourceVersion + ".json")))

[<Fact>]
let ``project disposal persistence failure releases its directory and retires accepted authority`` () =
    let directory, _, _, options = fixture ()
    let sessionDirectory = Path.Combine(directory, "session")
    let session = new ProjectSession(options, sessionDirectory)
    let dispose () = (session :> IDisposable).Dispose()
    try
        let ticket = session.Reserve "accepted-before-disposal"
        session.BuildAsync(ticket, CancellationToken.None) |> await |> good |> ignore
        Assert.True session.Current.IsSome
        File.Delete session.ManifestPath
        Directory.CreateDirectory session.ManifestPath |> ignore
        Assert.ThrowsAny<IOException>(Action dispose) |> ignore
        Assert.True session.Current.IsNone
        Assert.Throws<ObjectDisposedException>(fun () -> session.Reserve "retired" |> ignore) |> ignore
        Assert.True(session.RunCurrentAsync([], CancellationToken.None) |> await |> Result.isError)
        Directory.Delete session.ManifestPath
        Assert.True(session.BuildAsync(ticket, CancellationToken.None) |> await |> Result.isError)
        // A real replacement must acquire the original directory, not a renamed copy.
        use replacement = new ProjectSession(options, sessionDirectory)
        replacement.Reserve "replacement-owner" |> ignore
        let manifest = J.parse(File.ReadAllText replacement.ManifestPath)
        Assert.Equal("replacement-owner", (manifest |> J.field "sourceVersion" |> J.asText))
        Assert.True session.Current.IsNone
    finally
        try dispose () with _ -> ()

[<Fact>]
let ``project repeated failed disposal reports original error without writing replacement status`` () =
    let directory, _, _, options = fixture ()
    let sessionDirectory = Path.Combine(directory, "session")
    let session = new ProjectSession(options, sessionDirectory)
    let dispose () = (session :> IDisposable).Dispose()
    try
        File.Delete session.ManifestPath
        Directory.CreateDirectory session.ManifestPath |> ignore
        let original = Assert.ThrowsAny<IOException>(Action dispose)
        Directory.Delete session.ManifestPath
        Assert.Same(original, Record.Exception(Action dispose))
        use replacement = new ProjectSession(options, sessionDirectory)
        replacement.Reserve "replacement-owner" |> ignore
        let replacementStatus = File.ReadAllText replacement.ManifestPath
        Assert.Same(original, Record.Exception(Action dispose))
        Assert.Equal(replacementStatus, File.ReadAllText replacement.ManifestPath)
        Assert.ThrowsAny<IOException>(fun () -> new ProjectSession(options, sessionDirectory) |> ignore) |> ignore
    finally
        try dispose () with _ -> ()

/// Composer #126: a failed library check through a session (the daemon's
/// Composer tools) returns every diagnostic with its code, message and source
/// span, the same lines `composer compile` writes to stderr for that input.
let private twoErrorLibrary () =
    let root = Environment.GetEnvironmentVariable("COMPOSER_INCREMENTAL_EVIDENCE") |> Option.ofObj |> Option.defaultValue Fixtures.scratchRoot
    let directory = Path.Combine(root, "two-error-library-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    let platform = Fixtures.defaultPlatformProjectPath
    let projectPath = Path.Combine(directory, "TwoErrors.fidproj")
    File.WriteAllText(projectPath,
        "[package]\nname = \"TwoErrors\"\nversion = \"0.1.0\"\n[compilation]\ntarget = \"cpu\"\n[dependencies]\n"
        + sprintf "platform = { path = \"%s\" }\n" (platform.Replace('\\', '/'))
        + "[build]\nsources = [\"TwoErrors.clef\"]\noutput = \"two_errors\"\noutput_kind = \"library\"\n")
    let sourcePath = Path.Combine(directory, "TwoErrors.clef")
    File.WriteAllText(sourcePath, "module TwoErrors\n\nlet count: int = \"not a number\"\n\nlet total () = missingName + 1\n")
    let options =
        { ProjectPath = projectPath; OutputPath = None; ArtifactsDirectory = Some(Path.Combine(directory, "cli"))
          TargetTriple = None; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
          KeepIntermediates = false; PruneIntermediates = false; EmitMLIROnly = false; EmitLLVMOnly = false
          Verbose = false; ShowTiming = false; TreatWarningsAsErrors = false; Deploy = false }
    directory, sourcePath, options

let private lines (text: string) = text.Replace("\r\n", "\n").Split('\n') |> Array.toList

[<Fact>]
let ``failed library compile through a session reports every diagnostic with code, message and span exactly as the CLI`` () =
    let directory, sourcePath, options = twoErrorLibrary ()
    // The CLI reference for the same input: diagnostics are written to stderr.
    // Tests in this assembly run serially, so the redirected writer is ours alone.
    let captured = new StringWriter()
    let original = Console.Error
    Console.SetError captured
    let exitCode =
        try compileProject options
        finally Console.SetError original
    Assert.Equal(1, exitCode)
    let ansi = System.Text.RegularExpressions.Regex("\u001b\\[[0-9;]*m")
    let cli = lines (captured.ToString()) |> List.map (fun line -> ansi.Replace(line, ""))

    use session = new ProjectSession({ options with ArtifactsDirectory = None }, Path.Combine(directory, "session"))
    let reason =
        match session.BuildAsync(CancellationToken.None) |> await with
        | Error reason -> reason
        | Ok _ -> failwith "A library with two source errors was accepted"
    let reported = lines reason
    Assert.Equal("Compilation failed with 2 error(s)", reported.Head)
    let block = reported.Tail

    // Both errors, each with its code, message and recorded source span.
    let headers = block |> List.indexed |> List.filter (fun (_, line) -> line.StartsWith("TwoErrors.clef:", StringComparison.Ordinal))
    Assert.Equal(2, headers.Length)
    let header = System.Text.RegularExpressions.Regex(@"^TwoErrors\.clef:(\d+): error (CCS\d{4}): (.+)$")
    let rows =
        headers |> List.map (fun (index, line) ->
            let parsed = header.Match line
            Assert.True(parsed.Success, sprintf "Diagnostic line lacks location, code or message: %s" line)
            let span = block[index + 1]
            Assert.StartsWith(sprintf "    span: %s(%s," sourcePath parsed.Groups[1].Value, span)
            int parsed.Groups[1].Value, parsed.Groups[2].Value, parsed.Groups[3].Value)
    Assert.Equal<(int * string) list>([ 3, "CCS8003"; 5, "CCS8009" ], rows |> List.map (fun (line, code, _) -> line, code) |> List.sort)
    Assert.Contains(rows, fun (line, _, message) -> line = 3 && message.StartsWith("Type mismatch", StringComparison.Ordinal))
    Assert.Contains(rows, fun (line, _, message) -> line = 5 && message.Contains("'missingName' is not defined", StringComparison.Ordinal))
    // The CLI's count summary, which also counts the platform's unreachable infos.
    Assert.Equal("", block[block.Length - 2])
    Assert.StartsWith("  2 errors", block[block.Length - 1])

    // Every reported line is the CLI's own stderr text, contiguous and in order.
    let start = cli |> List.tryFindIndex ((=) block.Head)
    Assert.True(start.IsSome, sprintf "The CLI did not write the session's first diagnostic line:\n%s" (String.concat "\n" cli))
    Assert.Equal<string list>(block, cli |> List.skip start.Value |> List.truncate block.Length)

    File.WriteAllText(sourcePath, "module TwoErrors\n\nlet count: int = 1\n\nlet total () = count + 1\n")
    use cleanDiagnostics = new StringWriter()
    use cleanOutput = new StringWriter()
    let originalOutput = Console.Out
    Console.SetError cleanDiagnostics
    Console.SetOut cleanOutput
    let cleanExitCode =
        try compileProject options
        finally
            Console.SetError original
            Console.SetOut originalOutput
    Assert.Equal(0, cleanExitCode)
    Assert.Contains("0 errors", ansi.Replace(cleanOutput.ToString(), ""))
