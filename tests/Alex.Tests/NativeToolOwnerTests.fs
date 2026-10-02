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
