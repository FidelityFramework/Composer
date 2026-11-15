module JsonRpcChecks

open System
open System.Buffers
open System.Collections.Generic
open System.IO.Pipes
open System.Text
open System.Threading
open System.Threading.Tasks
open Fidelity.Data.JSON
open Lattice.Server
open StreamJsonRpc
open StreamJsonRpc.Protocol

module J = Core.JsonEncoding

let private check condition message = if not condition then failwith message

// StreamJsonRpc's default target discovery exposes public CLR methods. Keep
// this fixture public so its attributed hold method is actually registered.
type CancellationTarget(entered: TaskCompletionSource<JsonValue>, cancelled: TaskCompletionSource<unit>) =
    [<JsonRpcMethod("hold")>]
    member _.Hold(parameters: JsonValue, cancellation: CancellationToken) = task {
        entered.TrySetResult parameters |> ignore
        try
            do! Task.Delay(Timeout.Infinite, cancellation)
            return JsonValue.Null
        finally
            if cancellation.IsCancellationRequested then cancelled.TrySetResult () |> ignore
    }

let run () =
    let rawFormatter = FidelityJsonFormatter()
    let tryDecode text = rawFormatter.TryDeserialize(ReadOnlySequence<byte>(Encoding.UTF8.GetBytes(text: string)))
    let decode text = tryDecode text |> Result.defaultWith failwith
    let tryEncode message =
        let writer = ArrayBufferWriter<byte>()
        rawFormatter.TrySerialize(writer, message)
        |> Result.map (fun () -> Encoding.UTF8.GetString(writer.WrittenSpan) |> J.parse)
    let encode message = tryEncode message |> Result.defaultWith failwith
    for id in ["9007199254740993"; "9223372036854775807"; "-9223372036854775808"; "\"a\\\"b\""; "null"] do
        let request = decode ($"{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"initialize\",\"params\":{{\"rootUri\":null}}}}") :?> JsonRpcRequest
        check (not request.IsNotification) "An explicit request id became a notification."
        let result = JsonRpcResult(RequestId = request.RequestId, Result = box (J.object ["value", J.int64 Int64.MaxValue]))
        let response = encode result
        check (J.field "id" response = J.parse id) "The RPC identifier lost numeric precision or string identity."
        check (J.field "result" response |> J.field "value" |> J.asInt64 = Int64.MaxValue) "The explicit payload lost integer precision."
    let notification = decode "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}" :?> JsonRpcRequest
    check notification.IsNotification "An id-free notification would receive a response."
    check (notification.ArgumentCount = 1) "The LSP parameter object was expanded into reflected fields."
    let mutable parameter: obj = null
    check (notification.TryGetArgumentByNameOrIndex("parameters", 0, typeof<JsonValue>, &parameter)) "The explicit parameter object was not dispatchable."
    check (unbox<JsonValue> parameter = J.object []) "The dispatched parameter object changed."
    for malformed in [
        "{"; "[]"; "{\"jsonrpc\":\"1.0\",\"method\":\"initialize\"}"
        "{\"jsonrpc\":\"2.0\",\"id\":1.5,\"method\":\"initialize\"}"
        "{\"jsonrpc\":\"2.0\",\"id\":9223372036854775808,\"method\":\"initialize\"}"
        "{\"jsonrpc\":\"2.0\",\"method\":\"initialize\",\"params\":false}"
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":null,\"error\":{\"code\":-1,\"message\":\"bad\"}}" ] do
        check (Result.isError (tryDecode malformed)) "Malformed JSON-RPC input was accepted."
    check (Result.isError (tryEncode (JsonRpcResult(RequestId = RequestId(1L), Result = box {| hidden = "not a wire schema" |}))))
        "An arbitrary CLR object crossed the explicit JSON boundary."

    // The actual transport must still deliver $/cancelRequest to the exact
    // running request. A local cancelled wait alone cannot satisfy this check.
    let pipeName = "lattice-json-check-" + Guid.NewGuid().ToString("N")
    use serverPipe = new NamedPipeServerStream(pipeName, PipeDirection.InOut, 1, PipeTransmissionMode.Byte, PipeOptions.Asynchronous)
    use clientPipe = new NamedPipeClientStream(".", pipeName, PipeDirection.InOut, PipeOptions.Asynchronous)
    use timeout = new CancellationTokenSource(TimeSpan.FromSeconds 10.)
    let connected = serverPipe.WaitForConnectionAsync(timeout.Token)
    clientPipe.ConnectAsync(timeout.Token).GetAwaiter().GetResult()
    connected.GetAwaiter().GetResult()
    use serverHandler = new HeaderDelimitedMessageHandler(serverPipe, serverPipe, FidelityJsonFormatter())
    use clientHandler = new HeaderDelimitedMessageHandler(clientPipe, clientPipe, FidelityJsonFormatter())
    use server = new JsonRpc(serverHandler)
    use client = new JsonRpc(clientHandler)
    let entered = TaskCompletionSource<JsonValue>(TaskCreationOptions.RunContinuationsAsynchronously)
    let cancelled = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    server.AddLocalRpcTarget(CancellationTarget(entered, cancelled))
    let hold = typeof<CancellationTarget>.GetMethod("Hold")
    check (not (isNull hold) && hold.IsPublic) "The remote hold fixture is not publicly discoverable."
    let signature = hold.GetParameters()
    check (signature.Length = 2 && signature[0].ParameterType = typeof<JsonValue> &&
           signature[1].ParameterType = typeof<CancellationToken>)
        "The remote hold fixture lost its explicit payload or injected cancellation parameter."
    let registered = server.GetJsonRpcMethodAttribute("hold", ReadOnlySpan<System.Reflection.ParameterInfo>(signature, 0, 1))
    check (not (isNull registered) && registered.Name = "hold") "The actual RPC target has no registered hold method."
    server.CancelLocallyInvokedMethodsWhenConnectionIsClosed <- true
    server.StartListening()
    client.StartListening()
    use requestCancellation = new CancellationTokenSource()
    let parameters = Dictionary<string, obj>()
    parameters.Add("marker", box (J.text "carried cancellation"))
    let work = client.InvokeWithParameterObjectAsync<JsonValue>("hold", parameters, requestCancellation.Token)
    let unexpected = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let outcome = work.ContinueWith(
        (fun (completed: Task<JsonValue>) ->
            if not completed.IsCanceled || not requestCancellation.IsCancellationRequested then
                unexpected.TrySetResult () |> ignore),
        CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default)
    let waitForRemote phase (signal: Task) =
        let next = Task.WhenAny([| signal; unexpected.Task :> Task; server.Completion; client.Completion |])
        next.WaitAsync(timeout.Token).GetAwaiter().GetResult() |> ignore
        if signal.IsCompleted then signal.GetAwaiter().GetResult()
        elif unexpected.Task.IsCompleted then
            work.GetAwaiter().GetResult() |> ignore
            failwith ($"The RPC request completed before remote {phase}.")
        else
            let connection = if server.Completion.IsCompleted then server.Completion else client.Completion
            connection.GetAwaiter().GetResult()
            failwith ($"The RPC connection closed before remote {phase}.")
    try
        waitForRemote "entry" entered.Task
        check (entered.Task.GetAwaiter().GetResult() = J.object ["marker", J.text "carried cancellation"])
            "The remote method did not receive the exact explicit parameter object."
        requestCancellation.Cancel()
        waitForRemote "cancellation" cancelled.Task
        let mutable observed = false
        try work.WaitAsync(timeout.Token).GetAwaiter().GetResult() |> ignore
        with :? OperationCanceledException -> observed <- true
        check observed "The cancelled request did not complete as cancellation."
        outcome.GetAwaiter().GetResult()
    finally
        requestCancellation.Cancel()
    printfn "PASS Fidelity.Data LSP envelopes, exact ids, notifications, strict payloads and actual request cancellation"
