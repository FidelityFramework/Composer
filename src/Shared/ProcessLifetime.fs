namespace Composer.Hosting

open System
open System.Diagnostics
open System.Runtime.ExceptionServices
open System.Threading
open System.Threading.Tasks

/// Physical ownership only. Start the exact redirected I/O tasks without a
/// cancellation token; cancellation revokes the wait, never their cleanup.
module internal ProcessLifetime =
    let collectAsync (childProcess: Process) (stdout: Task<string>) (stderr: Task<string>)
            (stdin: Task option) (cancellation: CancellationToken) = task {
        let failures = ResizeArray<exn>()
        try
            cancellation.ThrowIfCancellationRequested()
            do! childProcess.WaitForExitAsync cancellation
        with error -> failures.Add error
        try
            if not childProcess.HasExited then childProcess.Kill(true)
        with error -> failures.Add error
        // A kill request or a timeout cannot manufacture physical completion.
        try do! childProcess.WaitForExitAsync CancellationToken.None
        with error -> failures.Add error
        let streams =
            [| yield stdout :> Task
               yield stderr :> Task
               yield! stdin |> Option.toArray |]
        let drained = Task.WhenAll streams
        try do! drained
        with error ->
            if isNull drained.Exception then failures.Add error
            else failures.AddRange(drained.Exception.Flatten().InnerExceptions)
        match failures.Count with
        | 0 -> return stdout.Result, stderr.Result
        | 1 ->
            ExceptionDispatchInfo.Capture(failures[0]).Throw()
            return Unchecked.defaultof<string * string>
        | _ -> return raise (AggregateException("Process exit or I/O cleanup failed.", failures))
    }
