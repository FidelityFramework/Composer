module NativeToolOwnerTests

open System
open System.Diagnostics
open System.IO
open System.Threading
open System.Threading.Tasks
open Composer.Hosting
open Xunit

let private good result = Result.defaultWith failwith result
let private observe work = Async.StartAsTask(work, cancellationToken = CancellationToken.None)
let private join (work: Task<'T>) = work.WaitAsync(TimeSpan.FromSeconds 10.).GetAwaiter().GetResult()
let private host = Environment.GetEnvironmentVariable "DOTNET_HOST_PATH" |> Option.ofObj |> Option.defaultValue "dotnet"

[<Fact>]
let ``native tool manifest verifies the installed parity binaries`` () =
    ManagedTools.withOwner (fun owner ->
        let names = NativeToolchain.manifest |> List.map _.Name
        let receipt = NativeToolchain.verify owner None names |> good
        Assert.Equal(NativeToolchain.identity, receipt.ManifestSha256)
        Assert.Equal<string list>(names, receipt.Tools |> List.map _.Name)
        for tool in receipt.Tools do
            let expected = NativeToolchain.manifest |> List.find (fun item -> item.Name = tool.Name)
            Assert.Equal(expected.Sha256, tool.Sha256)
        Ok ()) |> good

[<Fact>]
let ``native tool manifest gives exact missing version and digest refusals`` () =
    let installed = ManagedTools.withOwner (fun owner -> NativeToolchain.verify owner None ["opt"]) |> good
    let tool = List.exactlyOne installed.Tools
    let root = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../test-results/scratch/toolchain-" + Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory root |> ignore
    let mutable version = "different version"
    let mutable starts = 0
    let rec owner: ToolOwner =
        { Start = fun _ ->
              starts <- starts + 1
              Ok (OwnedTool.create (fun () -> async { return Ok { ExitCode = 0; StandardOutput = version; StandardError = "" } }) (fun () -> async { return Ok () }))
          OpenScope = fun () -> Ok owner
          Seal = ignore
          RetireAsync = fun () -> async { return Ok () } }
    try
        let verify () = NativeToolchain.verify owner (Some root) ["opt"]
        Assert.Equal(Error "Toolchain tool missing: opt", verify())
        Assert.Equal(0, starts)
        let path = Path.Combine(root, Path.GetFileName tool.Path)
        File.WriteAllText(path, "not the pinned binary")
        let actual = System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes path) |> Convert.ToHexString |> _.ToLowerInvariant()
        let digestRefusal = sprintf "Toolchain sha256 mismatch for opt: expected %s, got %s" tool.Sha256 actual
        Assert.Equal(Error digestRefusal, verify())
        Assert.Equal(0, starts)
        File.Copy(tool.Path, path, true)
        Assert.Equal(Error (sprintf "Toolchain version mismatch for opt: expected substring %s, got different version" tool.Version), verify())
        Assert.Equal(1, starts)
        version <- "LLVM version " + tool.Version
        let receipt = verify () |> good
        Assert.Equal<NativeToolchain.VerifiedTool>({ tool with Path = path }, List.exactlyOne receipt.Tools)
        File.WriteAllText(path, "not the pinned binary")
        let bound = NativeToolchain.bind receipt ignore owner
        Assert.Equal(Error digestRefusal, Tool.runSynchronously bound (ToolRequest.create "opt" ["--version"]))
        Assert.Equal(2, starts)
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``bound owner launches verified paths and refuses drivers before any start`` () =
    let receipt = ManagedTools.withOwner (fun owner -> NativeToolchain.verify owner None ["opt"]) |> good
    let verifiedOpt = List.exactlyOne receipt.Tools
    let started = ResizeArray<string>()
    let rec owner: ToolOwner =
        { Start = fun request ->
              started.Add request.Executable
              Ok (OwnedTool.create (fun () -> async { return Ok { ExitCode = 0; StandardOutput = ""; StandardError = "" } }) (fun () -> async { return Ok () }))
          OpenScope = fun () -> Ok owner
          Seal = ignore
          RetireAsync = fun () -> async { return Ok () } }
    let recorded = ResizeArray<string>()
    let bound = NativeToolchain.bind receipt (fun tool -> recorded.Add tool.Path) owner
    let run executable = Tool.runSynchronously bound (ToolRequest.create executable ["--version"])
    for driver in ["llc"; "llvm-link"; "clang"; "/usr/bin/llc"; "gcc"] do
        Assert.Equal(Error ("Native tool refused by the LLVM-family route: " + Path.GetFileName driver), run driver)
    Assert.Equal(Error "Native tool is not verified for this gate: ld.lld", run "ld.lld")
    let otherPath = Path.Combine(Path.GetDirectoryName verifiedOpt.Path, "unverified", Path.GetFileName verifiedOpt.Path)
    Assert.Equal(Error (sprintf "Native tool %s is not its verified path %s" otherPath verifiedOpt.Path), run otherPath)
    Assert.Empty started
    run "opt" |> good |> ignore
    run "rocq" |> good |> ignore
    let child = bound.OpenScope() |> good
    Assert.Equal(Error "Native tool refused by the LLVM-family route: llc", Tool.runSynchronously child (ToolRequest.create "llc" []))
    Tool.runSynchronously child (ToolRequest.create "opt" []) |> good |> ignore
    Assert.Equal<string list>([verifiedOpt.Path; "rocq"; verifiedOpt.Path], List.ofSeq started)
    Assert.Equal<string list>([verifiedOpt.Path; verifiedOpt.Path], List.ofSeq recorded)

[<Fact>]
let ``differential region route pins exactly MLIR lowering opt and the format linker`` () =
    Assert.Equal<string list>(["mlir-opt"; "mlir-translate"; "opt"; "ld.lld"], BackEnd.LLVM.DifferentialRegions.tools "x86_64-unknown-linux-gnu")
    Assert.Equal<string list>(["mlir-opt"; "mlir-translate"; "opt"; "wasm-ld"], BackEnd.LLVM.DifferentialRegions.tools "wasm32-unknown-unknown")
    let manifest = NativeToolchain.manifest |> List.map _.Name |> Set.ofList
    Assert.True(Set.isSubset (set (BackEnd.LLVM.DifferentialRegions.tools "x86_64-unknown-linux-gnu")) manifest)
    for name in NativeToolchain.refused do Assert.DoesNotContain(name, manifest)
    ManagedTools.withOwner (fun owner ->
        let receipt = BackEnd.LLVM.DifferentialRegions.verifiedTools owner "x86_64-unknown-linux-gnu" |> good
        Assert.Equal<string list>(["mlir-opt"; "mlir-translate"; "opt"; "ld.lld"], receipt.Tools |> List.map _.Name)
        Ok ()) |> good

[<Fact>]
let ``differential region ELF observer refuses truncated string tables with Result`` () =
    let path = Path.Combine(Path.GetTempPath(), "composer-elf-strtab-" + Guid.NewGuid().ToString("N") + ".o")
    try
        // 32-bit little-endian ELF with 2 section headers (symtab at 0 linking strtab at 1) and 2 symtab entries (32 bytes),
        // where strtab declares Offset = 200, Size = 64 beyond the 164-byte file.
        let bytes = Array.zeroCreate<byte> 164
        bytes[0] <- 0x7Fuy; bytes[1] <- 0x45uy; bytes[2] <- 0x4Cuy; bytes[3] <- 0x46uy
        bytes[4] <- 1uy; bytes[5] <- 1uy
        BitConverter.GetBytes(52u).CopyTo(bytes, 32)  // e_shoff = 52
        BitConverter.GetBytes(40us).CopyTo(bytes, 46) // e_shentsize = 40
        BitConverter.GetBytes(2us).CopyTo(bytes, 48)  // e_shnum = 2
        // Section 0 (at 52): SHT_SYMTAB (kind = 2), offset = 132, size = 32, link = 1, entsize = 16
        BitConverter.GetBytes(2u).CopyTo(bytes, 52 + 4)
        BitConverter.GetBytes(132u).CopyTo(bytes, 52 + 16)
        BitConverter.GetBytes(32u).CopyTo(bytes, 52 + 20)
        BitConverter.GetBytes(1u).CopyTo(bytes, 52 + 24)
        BitConverter.GetBytes(16u).CopyTo(bytes, 52 + 36)
        // Section 1 (at 92): SHT_STRTAB (kind = 3), offset = 200 (past file end), size = 64
        BitConverter.GetBytes(3u).CopyTo(bytes, 92 + 4)
        BitConverter.GetBytes(200u).CopyTo(bytes, 92 + 16)
        BitConverter.GetBytes(64u).CopyTo(bytes, 92 + 20)
        // Symbol 1 (at 132 + 16 = 148): st_name = 1, st_info = 1 (STT_OBJECT), st_shndx = 1
        BitConverter.GetBytes(1u).CopyTo(bytes, 148)
        bytes[148 + 12] <- 1uy
        BitConverter.GetBytes(1us).CopyTo(bytes, 148 + 14)
        File.WriteAllBytes(path, bytes)
        match BackEnd.LLVM.DifferentialRegions.definedSymbols path with
        | Error reason -> Assert.Contains("Truncated ELF string table in an LTO cache entry", reason)
        | Ok syms -> failwithf "Expected truncated ELF string table refusal, got %A" syms
    finally
        if File.Exists path then File.Delete path

[<Fact>]
let ``summarizeBitcode preserves both operation and cleanup errors when File.Exists is false`` () =
    let root = Path.Combine(Path.GetTempPath(), "composer-summarize-bitcode-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory root |> ignore
    try
        let llvmPath = Path.Combine(root, "module.ll")
        let bcPath = Path.ChangeExtension(llvmPath, ".bc")
        let tmpPath = bcPath + ".summary.tmp"
        File.WriteAllText(llvmPath, "target triple = \"x86_64-unknown-linux-gnu\"\n")
        // Create a directory at tmpPath so File.Exists(tmpPath) is false while File.Delete(tmpPath) fails with UnauthorizedAccessException.
        Directory.CreateDirectory tmpPath |> ignore
        Assert.False(File.Exists tmpPath)
        let expectedCleanupError =
            try
                File.Delete tmpPath
                failwith "Expected File.Delete on a directory to fail"
            with ex -> "Bitcode realization failed: " + ex.Message
        let expectedSummaryArgs = (ToolRequest.create "opt" [ "-passes=no-op-module"; "-module-summary"; "-module-hash"; bcPath; "-o"; tmpPath ]).Arguments
        let mutable calls = 0
        let rec owner: ToolOwner =
            { Start = fun request ->
                  let call = Interlocked.Increment(&calls)
                  let output =
                      if request.Arguments = expectedSummaryArgs then
                          Assert.Equal(2, call)
                          Assert.Equal("opt", request.Executable)
                          { ExitCode = 1; StandardOutput = ""; StandardError = "synthetic opt summary failure" }
                      else
                          Assert.Equal(1, call)
                          { ExitCode = 0; StandardOutput = ""; StandardError = "" }
                  Ok (OwnedTool.create (fun () -> async { return Ok output }) (fun () -> async { return Ok () }))
              OpenScope = fun () -> Ok owner
              Seal = ignore
              RetireAsync = fun () -> async { return Ok () } }
        match BackEnd.LLVM.Codegen.realizeBitcode owner llvmPath "x86_64-unknown-linux-gnu" [] None [] with
        | Error reason ->
            Assert.Equal(2, calls)
            Assert.Contains("opt failed (1): synthetic opt summary failure", reason)
            Assert.Contains("; " + expectedCleanupError, reason)
        | Ok path -> failwithf "Expected dual operation and cleanup error, got %s" path
    finally
        if Directory.Exists root then Directory.Delete(root, true)

[<Fact>]
let ``an unstarted demand acquires no native process and sealing refuses launch`` () =
    let mutable starts = 0
    let owner = ManagedTools.createWithLauncher (fun child -> Interlocked.Increment(&starts) |> ignore; child.Start())
    let demand = Tool.run owner (ToolRequest.create host ["--info"])
    Assert.Equal(0, starts)
    owner.Seal()
    let result = observe demand |> join
    Assert.True(Result.isError result)
    Assert.Equal(0, starts)
    owner.RetireAsync() |> observe |> join |> good

[<Theory>]
[<InlineData(-1)>]
[<InlineData(-2)>]
[<InlineData(Int32.MinValue)>]
let ``an invalid timeout is refused before any actual launch`` timeout =
    let mutable starts = 0
    let owner = ManagedTools.createWithLauncher (fun child -> Interlocked.Increment(&starts) |> ignore; child.Start())
    let request = { ToolRequest.create host ["--info"] with TimeoutMilliseconds = Some timeout }
    let result = owner.Start request
    match result with
    | Error reason -> Assert.Contains("nonnegative", reason)
    | Ok _ -> failwith "An invalid timeout acquired a native child"
    Assert.Equal(0, starts)
    owner.RetireAsync() |> observe |> join |> good

[<Fact>]
let ``sealing joins the launch registration boundary and retains the real child`` () =
    use entered = new ManualResetEventSlim(false)
    use released = new ManualResetEventSlim(false)
    let mutable started = None
    let owner = ManagedTools.createWithLauncher (fun child ->
        let result = child.Start()
        started <- Some child.Id
        entered.Set()
        if not (released.Wait(TimeSpan.FromSeconds 10.)) then failwith "Test did not release the real launch"
        result)
    let launching = Task.Run(fun () -> owner.Start (ToolRequest.create host ["--info"]))
    try
        Assert.True(entered.Wait(TimeSpan.FromSeconds 5.))
        let sealing = Task.Run(fun () -> owner.Seal())
        Assert.False(sealing.Wait(50), "Seal must not pass an unfinished real launch registration")
        released.Set()
        let child = join launching |> good
        sealing.WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        owner.RetireAsync() |> observe |> join |> good
        child.Await() |> observe |> join |> good |> ignore
        Assert.True(Result.isError (owner.Start (ToolRequest.create host ["--info"])))
        Assert.True(started.IsSome)
    finally
        released.Set()
        owner.Seal()
        owner.RetireAsync() |> observe |> join |> good

[<Fact>]
let ``a launch failure acquires no ownership and does not poison retirement`` () =
    let owner = ManagedTools.create()
    let nonexistent = System.IO.Path.Combine(System.IO.Path.GetTempPath(), Guid.NewGuid().ToString("N"), "missing-tool")
    Assert.True(Result.isError (owner.Start (ToolRequest.create nonexistent [])))
    owner.RetireAsync() |> observe |> join |> good
    owner.RetireAsync() |> observe |> join |> good

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``a launcher failure after actual start joins the acquired process before returning`` throwsAfterStart =
    let mutable actual: Process option = None
    let owner = ManagedTools.createWithLauncher (fun child ->
        Assert.True(child.Start(), "The real runtime process must start")
        actual <- Some (Process.GetProcessById child.Id)
        if throwsAfterStart then invalidOp "failure after actual native launch"
        false)
    try
        let outcome = owner.Start (ToolRequest.create host ["--info"])
        match outcome with
        | Ok _ -> failwith "A failing launcher was reported as successful"
        | Error reason ->
            if throwsAfterStart then Assert.Contains("failure after actual native launch", reason)
            else Assert.Contains("Could not start native tool", reason)
        let child = actual |> Option.defaultWith (fun () -> failwith "No actual native process was acquired")
        Assert.True(child.HasExited, "Start returned its launch error before the acquired process exited")
        owner.RetireAsync() |> observe |> join |> good
        owner.RetireAsync() |> observe |> join |> good
    finally
        actual |> Option.iter (fun child ->
            try
                if not child.HasExited then child.Kill(true)
                Assert.True(child.WaitForExit 5000, "Fixture cleanup did not join its exact native process")
            finally child.Dispose())
        owner.Seal()
        owner.RetireAsync() |> observe |> join |> good

[<Fact>]
let ``a completed result is retained for repeated cold observations after retirement`` () =
    let owner = ManagedTools.create()
    let child = owner.Start (ToolRequest.create host ["--info"]) |> good
    let first = child.Await() |> observe |> join |> good
    Assert.Equal(0, first.ExitCode)
    Assert.Contains(".NET", first.StandardOutput)
    owner.RetireAsync() |> observe |> join |> good
    let again = child.Await() |> observe |> join |> good
    Assert.Equal(first, again)

[<Fact>]
let ``closing a project tool scope stops a stuck native child while its sibling remains live`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-native-scope-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    let fixture = Path.Combine(AppContext.BaseDirectory, "native-tool-fixture", "NativeToolFixture.dll")
    Assert.True(File.Exists fixture, "The portable native-tool fixture must be built and copied")
    let worker = ManagedTools.create()
    let mutable projectScope = None
    let openProjectScope () =
        let scope = worker.OpenScope()
        projectScope <- scope |> Result.toOption
        scope
    let projectParent = { worker with OpenScope = openProjectScope }
    use session = new Core.IncrementalBuild.Session(Path.Combine(directory, "session"), projectParent)
    let project = projectScope |> Option.defaultWith (fun () -> failwith "Session did not acquire its project scope")
    let sibling = worker.OpenScope() |> good
    let request marker = ToolRequest.create host [fixture; "--hold"; marker]
    let readProcess marker =
        Assert.True(SpinWait.SpinUntil((fun () -> File.Exists marker), TimeSpan.FromSeconds 5.), "Managed child did not publish its live identity")
        Process.GetProcessById(Int32.Parse(File.ReadAllText marker))
    let projectMarker = Path.Combine(directory, "project.pid")
    let siblingMarker = Path.Combine(directory, "sibling.pid")
    let running = session.OwnAsync(CancellationToken.None, fun _ ->
        // Model a backend already blocked on synchronous external tool work.
        // Only its explicit owner can retire it; caller cancellation is ignored.
        Task.Run(fun () -> Tool.runSynchronously project (request projectMarker)))
    let siblingChild = sibling.Start (request siblingMarker) |> good
    try
        use projectProcess = readProcess projectMarker
        use siblingProcess = readProcess siblingMarker
        Assert.False(projectProcess.HasExited)
        Assert.False(siblingProcess.HasExited)
        session.CloseAsync().WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        Assert.True(projectProcess.HasExited, "Project close returned before the exact native child exited")
        let output = running |> join |> good
        Assert.Contains("owned child ready", output.StandardOutput)
        Assert.Contains("owned child error stream ready", output.StandardError)
        Assert.False(siblingProcess.HasExited, "Project close retired an unrelated worker scope")
        Assert.True(Result.isError (project.Start (ToolRequest.create host ["--info"])))
        Assert.True(Result.isError (project.OpenScope()))
        let stillAvailable = Tool.run sibling (ToolRequest.create host ["--info"]) |> observe |> join |> good
        Assert.Equal(0, stillAvailable.ExitCode)
        worker.Seal()
        Assert.True(Result.isError (sibling.Start (ToolRequest.create host ["--info"])))
        Assert.True(Result.isError (sibling.OpenScope()))
        worker.RetireAsync() |> observe |> join |> good
        Assert.True(siblingProcess.HasExited, "Parent retirement did not reach its remaining native descendant")
        siblingChild.Await() |> observe |> join |> good |> ignore
    finally
        worker.Seal()
        worker.RetireAsync() |> observe |> join |> good
        running |> join |> ignore
        session.CloseAsync().WaitAsync(TimeSpan.FromSeconds 5.).GetAwaiter().GetResult()
        Directory.Delete(directory, true)
