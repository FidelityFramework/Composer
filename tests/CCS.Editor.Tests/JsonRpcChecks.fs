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

type private CancellationTarget(entered: TaskCompletionSource<unit>, cancelled: TaskCompletionSource<unit>) =
    [<JsonRpcMethod("hold")>]
    member _.Hold(_parameters: JsonValue, cancellation: CancellationToken) = task {
        entered.TrySetResult () |> ignore
        try
            do! Task.Delay(Timeout.Infinite, cancellation)
            return JsonValue.Null
        finally
            if cancellation.IsCancellationRequested then cancelled.TrySetResult () |> ignore
    }

let run () =
    let formatter = FidelityJsonFormatter() :> IJsonRpcMessageFormatter
    let decode text = formatter.Deserialize(ReadOnlySequence<byte>(Encoding.UTF8.GetBytes(text: string)))
    let encode message =
        let writer = ArrayBufferWriter<byte>()
        formatter.Serialize(writer, message)
        Encoding.UTF8.GetString(writer.WrittenSpan) |> J.parse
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
        let mutable refused = false
        try decode malformed |> ignore with _ -> refused <- true
        check refused "Malformed JSON-RPC input was accepted."
    let mutable reflected = false
    try encode (JsonRpcResult(RequestId = RequestId(1L), Result = box {| hidden = "not a wire schema" |})) |> ignore
    with _ -> reflected <- true
    check reflected "An arbitrary CLR object crossed the explicit JSON boundary."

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
    let entered = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    let cancelled = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
    server.AddLocalRpcTarget(CancellationTarget(entered, cancelled))
    server.CancelLocallyInvokedMethodsWhenConnectionIsClosed <- true
    server.StartListening()
    client.StartListening()
    use requestCancellation = new CancellationTokenSource()
    let parameters = Dictionary<string, obj>()
    parameters.Add("marker", box (J.text "carried cancellation"))
    let work = client.InvokeWithParameterObjectAsync<JsonValue>("hold", parameters, requestCancellation.Token)
    entered.Task.WaitAsync(timeout.Token).GetAwaiter().GetResult()
    requestCancellation.Cancel()
    cancelled.Task.WaitAsync(timeout.Token).GetAwaiter().GetResult()
    let mutable observed = false
    try work.WaitAsync(timeout.Token).GetAwaiter().GetResult() |> ignore
    with :? OperationCanceledException -> observed <- true
    check observed "The cancelled request did not complete as cancellation."
    printfn "PASS Fidelity.Data LSP envelopes, exact ids, notifications, strict payloads and actual request cancellation"
