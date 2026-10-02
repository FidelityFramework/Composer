namespace Lattice.Server

open System
open System.Buffers
open System.Collections.Generic
open System.Text
open Fidelity.Data.JSON
open StreamJsonRpc
open StreamJsonRpc.Protocol

module J = Core.JsonEncoding

/// The transport receives one explicitly decoded LSP parameter object. It does
/// not deserialize that object into arbitrary CLR records or discover fields.
type private LspRequest(parameters: JsonValue option) =
    inherit JsonRpcRequest()
    member _.Parameters = parameters
    override _.ArgumentCount = if parameters.IsSome then 1 else 0
    override _.TryGetArgumentByNameOrIndex(_name, position, _typeHint, value: byref<obj>) =
        match position, parameters with
        | 0, Some parameters -> value <- box parameters; true
        | _ -> value <- null; false

/// Explicit JSON-RPC/LSP codec. StreamJsonRpc owns framing, dispatch and carried
/// request cancellation; Fidelity.Data alone reads and writes JSON values.
/// The package's unused JSON serializers remain a hosted dependency boundary.
type internal FidelityJsonFormatter() =
    let mutable encoding: Encoding = UTF8Encoding(false, true)
    let optional name = function
        | JsonValue.Object fields -> fields |> List.rev |> List.tryPick (fun (key, value) -> if key = name then Some value else None)
        | _ -> invalidOp "JSON-RPC messages must be objects."
    let readId = function
        | JsonValue.Null -> RequestId.Null
        | JsonValue.String value -> RequestId(value)
        | value -> RequestId(J.asInt64 value)
    let writeId (id: RequestId) =
        if id.Number.HasValue then J.int64 id.Number.Value
        elif id.IsNull || id.IsEmpty then JsonValue.Null
        else J.text id.String
    let payload (value: obj) =
        match value with
        | null -> JsonValue.Null
        | :? JsonValue as value -> value
        | :? RequestId as value -> writeId value
        | _ -> invalidOp "Lattice RPC payloads require an explicit Fidelity.Data JSON value."
    let encode (message: JsonRpcMessage) =
        let version = "jsonrpc", J.text "2.0"
        match message with
        | :? JsonRpcRequest as request ->
            let parameters =
                match request with
                | :? LspRequest as request -> request.Parameters
                | _ when not (isNull request.NamedArguments) ->
                    request.NamedArguments |> Seq.map (fun pair -> pair.Key, payload pair.Value) |> Seq.toList |> J.object |> Some
                | _ when not (isNull request.ArgumentsList) ->
                    request.ArgumentsList |> Seq.map payload |> Seq.toList |> JsonValue.Array |> Some
                | _ -> None
            J.object [
                version
                if not request.RequestId.IsEmpty then "id", writeId request.RequestId
                "method", J.text request.Method
                match parameters with Some value -> "params", value | None -> () ]
        | :? JsonRpcResult as result ->
            J.object [version; "id", writeId result.RequestId; "result", payload result.Result]
        | :? JsonRpcError as error ->
            let detail = error.Error
            J.object [version; "id", writeId error.RequestId; "error", J.object [
                "code", J.integer (int detail.Code)
                "message", J.text detail.Message
                // Runtime exception objects are never reflected onto the wire.
                match detail.Data with :? JsonValue as value -> "data", value | _ -> () ]]
        | _ -> invalidOp "Unsupported JSON-RPC message type."
    let decode (bytes: ReadOnlySequence<byte>) (textEncoding: Encoding) : JsonRpcMessage =
        let document = bytes.ToArray() |> textEncoding.GetString |> J.parse
        if J.field "jsonrpc" document <> J.text "2.0" then invalidOp "Expected JSON-RPC version 2.0."
        let id = optional "id" document |> Option.map readId |> Option.defaultValue RequestId.NotSpecified
        match optional "method" document with
        | Some methodValue ->
            let methodName = J.asText methodValue
            let parameters = optional "params" document
            match parameters with
            | Some (JsonValue.Object _) | None -> ()
            | _ -> invalidOp "Lattice LSP parameters must be an object."
            if methodName = "$/cancelRequest" then
                let parameters = parameters |> Option.defaultWith (fun () -> invalidOp "Cancellation requires an id.")
                let arguments = Dictionary<string, obj>()
                arguments.Add("id", box (J.field "id" parameters |> readId))
                JsonRpcRequest(Method = methodName, RequestId = id, NamedArguments = arguments)
            else
                LspRequest(parameters, Method = methodName, RequestId = id)
        | None ->
            if id.IsEmpty then invalidOp "JSON-RPC responses require an id."
            match optional "result" document, optional "error" document with
            | Some result, None -> JsonRpcResult(RequestId = id, Result = box result)
            | None, Some error ->
                JsonRpcError(RequestId = id, Error = JsonRpcError.ErrorDetail(
                    Code = enum<JsonRpcErrorCode> (J.field "code" error |> J.asInt32),
                    Message = (J.field "message" error |> J.asText),
                    Data = (optional "data" error |> Option.map box |> Option.defaultValue null)))
            | _ -> invalidOp "JSON-RPC responses require exactly one result or error."
    interface IJsonRpcMessageFormatter with
        member _.Deserialize bytes = decode bytes encoding
        member _.Serialize(writer, message) =
            let bytes = encode message |> J.serialize |> encoding.GetBytes
            bytes.AsSpan().CopyTo(writer.GetSpan(bytes.Length))
            writer.Advance(bytes.Length)
        member _.GetJsonText message = encode message |> J.serialize |> box
    interface IJsonRpcMessageTextFormatter with
        member _.Encoding
            with get () = encoding
            and set value =
                if isNull value then nullArg "value"
                encoding <- value
        member _.Deserialize(bytes, textEncoding) = decode bytes textEncoding
