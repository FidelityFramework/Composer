module NativeToolOwnerTests

open System
open System.Diagnostics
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
