module Clef.Compiler.Editor.LifetimeChecks

open System
open System.Diagnostics
open System.Threading
open System.Threading.Tasks
open Lattice.Server

let private check condition message = if not condition then failwith message
let private signal<'T> () = TaskCompletionSource<'T>(TaskCreationOptions.RunContinuationsAsynchronously)
let private wait (work: Task<'T>) = work.WaitAsync(TimeSpan.FromSeconds 15.).GetAwaiter().GetResult()
let private join (work: Task) = work.WaitAsync(TimeSpan.FromSeconds 15.).GetAwaiter().GetResult()

let private cacheInvalidationJoins () =
    let owner = ProofTaskOwnership()
    let source = new CancellationTokenSource()
    let entered, release = signal<unit> (), signal<unit> ()
    let callbackEntered, callbackRelease = signal<unit> (), signal<unit> ()
    use registration = source.Token.Register(fun () ->
        callbackEntered.TrySetResult () |> ignore
        wait callbackRelease.Task)
    let work: Task<int> = owner.Own(fun () -> task {
        entered.TrySetResult () |> ignore
        do! release.Task
        return 42
    })
    let mutable cache = Map.ofList ["exact-query", work]
    wait entered.Task
    cache <- Map.empty
    let retired = owner.Retire source
    owner.Seal()
    let closing = owner.JoinAsync()
    try
        wait callbackEntered.Task
        check cache.IsEmpty "Regression must clear the query cache."
        check (not retired.IsCompleted && not closing.IsCompleted) "Cache invalidation forgot an owned proof or callback."
        let mutable refused = false
        try owner.Own(fun () -> Task.FromResult 0) |> ignore
        with :? InvalidOperationException -> refused <- true
        check refused "Close must seal proof admission."
        release.TrySetResult () |> ignore
        check (wait work = 42) "Invalidation replaced the physical task's result."
        check (not closing.IsCompleted) "Proof completion forgot a held cancellation callback."
    finally
        release.TrySetResult () |> ignore
        callbackRelease.TrySetResult () |> ignore
        join closing
    printfn "PASS proof cache withdrawal retains owned work, callbacks and sealed close"

let private replacementAndCancellation () =
    let owner = ProofTaskOwnership()
    let previous = new CancellationTokenSource()
    let oldRelease, newRelease = signal<unit> (), signal<unit> ()
    let oldWork = owner.Own(fun () -> oldRelease.Task)
    let retired = owner.Retire previous
    let current = owner.Own(fun () -> newRelease.Task)
    try
        oldRelease.TrySetResult () |> ignore
        wait retired
        check (not current.IsCompleted) "Retiring one generation should not complete the next generation's work."
        let cancelled = new CancellationTokenSource()
        cancelled.Cancel()
        let cancelledWork = owner.Own(fun () -> Task.FromCanceled<int>(cancelled.Token))
        let mutable observed = false
        try wait cancelledWork |> ignore
        with :? OperationCanceledException -> observed <- true
        check observed "Owned task cancellation must remain cancellation."
        cancelled.Dispose()
    finally
        oldRelease.TrySetResult () |> ignore
        newRelease.TrySetResult () |> ignore
        owner.Seal()
        join (owner.JoinAsync())
    wait oldWork
    printfn "PASS replacement retires its own jobs and cancelled tasks settle ownership"

let private retiredFaultRemainsVisible () =
    let owner = ProofTaskOwnership()
    let source = new CancellationTokenSource()
    let release = signal<unit> ()
    let original = InvalidOperationException("held retired proof fault")
    let work: Task<int> = owner.Own(fun () -> task {
        do! release.Task
        return raise original
    })
    let retired = owner.Retire source
    owner.Seal()
    let closing = owner.JoinAsync()
    release.TrySetResult () |> ignore
    let mutable observed = false
    try wait work |> ignore
    with error -> observed <- obj.ReferenceEquals(error, original)
    check observed "Proof fault identity changed or disappeared."
    wait retired
    let checkFault (joined: Task) =
        let mutable reported = false
        try join joined
        with :? AggregateException as errors ->
            reported <- errors.Flatten().InnerExceptions |> Seq.exists (fun error -> obj.ReferenceEquals(error, original))
        check reported "Close lost a retired proof failure after joining cleanup."
    checkFault closing
    checkFault (owner.JoinAsync())
    printfn "PASS retired proof failure remains visible through repeated close joins"

let faultClassificationChecks () =
    let contains original (error: exn) =
        match error with
        | :? AggregateException as errors ->
            errors.Flatten().InnerExceptions |> Seq.exists (fun item -> obj.ReferenceEquals(item, original))
        | _ -> obj.ReferenceEquals(error, original)
    let outcome (work: Task) =
        try join work; None
        with error -> Some error
    let failures = ResizeArray<string>()
    let run name factory original expectedCancellation =
        let owner = ProofTaskOwnership()
        let work: Task<int> = owner.Own factory
        owner.Seal()
        let observed = outcome work
        let closed = outcome (owner.JoinAsync())
        let repeated = outcome (owner.JoinAsync())
        let correct =
            if expectedCancellation then
                work.IsCanceled && not work.IsFaulted && closed.IsNone && repeated.IsNone
            else
                work.IsFaulted && not work.IsCanceled &&
                [observed; closed; repeated] |> List.forall (Option.exists (contains original))
        if correct then printfn "PASS proof terminal classification: %s" name
        else
            let message = $"{name}: faulted={work.IsFaulted}; canceled={work.IsCanceled}; observed={observed}; close={closed}"
            failures.Add message
            printfn "FAIL proof terminal classification: %s" message
    for requested in [false; true] do
        use source = new CancellationTokenSource()
        if requested then source.Cancel()
        let original = OperationCanceledException("faulted task remains a fault", source.Token)
        run $"faulted OCE, token requested={requested}" (fun () -> Task.FromException<int>(original)) original false
    let factoryError = OperationCanceledException("synchronous factory failure")
    run "synchronous factory OCE" (fun () -> raise factoryError) factoryError false
    let ordinaryError = InvalidOperationException("ordinary factory failure")
    run "synchronous ordinary factory fault" (fun () -> raise ordinaryError) ordinaryError false
    use cancelled = new CancellationTokenSource()
    cancelled.Cancel()
    run "genuinely canceled task" (fun () -> Task.FromCanceled<int>(cancelled.Token))
        (OperationCanceledException(cancelled.Token)) true

    let owner = ProofTaskOwnership()
    let held = signal<int> ()
    let original = OperationCanceledException("retired faulted task remains owned")
    let work = owner.Own(fun () -> held.Task)
    let retired = owner.Retire(new CancellationTokenSource())
    owner.Seal()
    let closing = owner.JoinAsync()
    check (not closing.IsCompleted) "Retirement must keep the unobserved physical task owned."
    held.TrySetException original |> ignore
    wait retired
    // Deliberately do not await the returned observation before closing: clearing
    // a cache or losing the observer cannot remove this fault from its owner.
    let closed = outcome closing
    let repeated = outcome (owner.JoinAsync())
    let retiredCorrect = work.IsFaulted && not work.IsCanceled &&
                         [closed; repeated] |> List.forall (Option.exists (contains original))
    work.Exception |> ignore
    if retiredCorrect then printfn "PASS proof terminal classification: retired unobserved faulted OCE"
    else failures.Add $"retired faulted OCE: faulted={work.IsFaulted}; canceled={work.IsCanceled}; close={closed}"
    check (failures.Count = 0) (String.concat "\n" failures)

let private actualSolverJoinsInput () =
    use cancellation = new CancellationTokenSource()
    let entered, release = signal<Process> (), signal<unit> ()
    let query = "(set-logic QF_LIA)\n(assert false)\n(check-sat)"
    let obligation: ObligationView =
        { Id = "editor_input_join"; NodeId = 1; Kind = "dispatch-test"; Logic = "QF_LIA"
          Statement = "dispatch lifetime test"; Source = "test"; Refs = []; Range = None; Premises = []
          SmtLib = Some query; QueryHash = Some "editor_input_join"; MissingPremises = []
          PremisesSmtLib = None; Role = None; TrustedBase = [] }
    let collect (child: Process) stdout stderr (input: Task option) token = task {
        // The production writer really ran. Keep its ownership boundary open
        // independently of the child process and redirected output readers.
        do! input.Value
        let heldInput: Task = task { do! release.Task }
        cancellation.Cancel()
        let draining = Composer.Hosting.ProcessLifetime.collectAsync child stdout stderr (Some heldInput) token
        entered.TrySetResult child |> ignore
        return! draining
    }
    let work = ProofDispatch.checkAsyncWithCollector collect "cvc5" obligation cancellation.Token
    try
        let child = wait entered.Task
        join (child.WaitForExitAsync(CancellationToken.None))
        check child.HasExited "Cancelled solver must actually exit."
        check (not work.IsCompleted) "Editor returned cancellation before the owned input task joined."
    finally release.TrySetResult () |> ignore
    let mutable observed = false
    try wait work |> ignore
    with :? OperationCanceledException -> observed <- true
    check observed "After cleanup, caller cancellation must remain cancellation."
    printfn "PASS actual editor cvc5 cancellation joins exit and retained input ownership"

let run () =
    cacheInvalidationJoins ()
    replacementAndCancellation ()
    retiredFaultRemainsVisible ()
    faultClassificationChecks ()
    actualSolverJoinsInput ()
