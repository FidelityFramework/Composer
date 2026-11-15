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
    let mutable configurationError: string option = None
    let mutable lastEncodeError: string option = None
    let requireObject = function
        | JsonValue.Object fields -> Ok fields
        | _ -> Error "JSON-RPC messages must be objects."
    let optional name = function
        | JsonValue.Object fields ->
            Ok (fields |> List.rev |> List.tryPick (fun (key, value) -> if key = name then Some value else None))
        | _ -> Error "JSON-RPC messages must be objects."
    let requireField name document =
        optional name document
        |> Result.bind (function
            | Some value -> Ok value
            | None -> Error (sprintf "Missing required JSON field '%s'." name))
    let requireText = function
        | JsonValue.String text -> Ok text
        | _ -> Error "Expected JSON string."
    let requireInt64 value =
        match JsonValue.tryAsInt64 value with
        | Some n -> Ok n
        | None -> Error "Expected an exact JSON int64."
    let requireInt32 value =
        requireInt64 value
        |> Result.bind (fun n ->
            if n >= int64 Int32.MinValue && n <= int64 Int32.MaxValue then Ok (int n)
            else Error "Expected 32-bit integer JSON number.")
    let readId = function
        | JsonValue.Null -> Ok RequestId.Null
        | JsonValue.String value -> Ok (RequestId(value))
        | value -> requireInt64 value |> Result.map (fun n -> RequestId(n))
    let writeId (id: RequestId) =
        if id.Number.HasValue then J.int64 id.Number.Value
        elif id.IsNull || id.IsEmpty then JsonValue.Null
        else J.text id.String
    let payload (value: obj) : Result<JsonValue, string> =
        match value with
        | null -> Ok JsonValue.Null
        | :? JsonValue as value -> Ok value
        | :? RequestId as value -> Ok (writeId value)
        | _ -> Error "Lattice RPC payloads require an explicit Fidelity.Data JSON value."
    let mapList f items =
        let rec loop acc = function
            | [] -> Ok (List.rev acc)
            | x :: rest ->
                match f x with
                | Ok y -> loop (y :: acc) rest
                | Error err -> Error err
        loop [] items
    member _.LastEncodeError = lastEncodeError
    member _.ConfigurationError = configurationError
    member _.TrySetEncoding(value: Encoding) : Result<unit, string> =
        if isNull value then
            let err = "IJsonRpcMessageTextFormatter.Encoding cannot be null."
            configurationError <- Some err
            Error err
        else
            configurationError <- None
            encoding <- value
            Ok ()
    member _.TryEncode(message: JsonRpcMessage) : Result<JsonValue, string> =
        match configurationError with
        | Some err -> Error err
        | None ->
        let version = "jsonrpc", J.text "2.0"
        match message with
        | :? JsonRpcRequest as request ->
            let parametersResult =
                match request with
                | :? LspRequest as request -> Ok request.Parameters
                | _ when not (isNull request.NamedArguments) ->
                    request.NamedArguments
                    |> Seq.toList
                    |> mapList (fun pair -> payload pair.Value |> Result.map (fun v -> pair.Key, v))
                    |> Result.map (J.object >> Some)
                | _ when not (isNull request.ArgumentsList) ->
                    request.ArgumentsList
                    |> Seq.toList
                    |> mapList payload
                    |> Result.map (JsonValue.Array >> Some)
                | _ -> Ok None
            parametersResult
            |> Result.map (fun parameters ->
                J.object [
                    version
                    if not request.RequestId.IsEmpty then "id", writeId request.RequestId
                    "method", J.text request.Method
                    match parameters with Some value -> "params", value | None -> () ])
        | :? JsonRpcResult as result ->
            payload result.Result
            |> Result.map (fun r -> J.object [version; "id", writeId result.RequestId; "result", r])
        | :? JsonRpcError as error ->
            let detail = error.Error
            Ok (J.object [version; "id", writeId error.RequestId; "error", J.object [
                "code", J.integer (int detail.Code)
                "message", J.text detail.Message
                // Runtime exception objects are never reflected onto the wire.
                match detail.Data with :? JsonValue as value -> "data", value | _ -> () ]])
        | _ -> Error "Unsupported JSON-RPC message type."
    member _.TryDecode(bytes: ReadOnlySequence<byte>, textEncoding: Encoding) : Result<JsonRpcMessage, string> =
        if isNull textEncoding then Error "IJsonRpcMessageTextFormatter textEncoding cannot be null."
        else
        match configurationError with
        | Some err -> Error err
        | None ->
        let text =
            try Ok (bytes.ToArray() |> textEncoding.GetString)
            with ex -> Error ex.Message
        text
        |> Result.bind Json.parse
        |> Result.bind (fun document ->
            requireObject document
            |> Result.bind (fun _ -> requireField "jsonrpc" document)
            |> Result.bind (fun ver ->
                if ver <> J.text "2.0" then Error "Expected JSON-RPC version 2.0."
                else Ok ())
            |> Result.bind (fun () ->
                optional "id" document
                |> Result.bind (function
                    | Some rawId -> readId rawId
                    | None -> Ok RequestId.NotSpecified))
            |> Result.bind (fun id ->
                optional "method" document
                |> Result.bind (function
                    | Some methodValue ->
                        requireText methodValue
                        |> Result.bind (fun methodName ->
                            optional "params" document
                            |> Result.bind (fun parameters ->
                                match parameters with
                                | Some (JsonValue.Object _) | None ->
                                    if methodName = "$/cancelRequest" then
                                        match parameters with
                                        | None -> Error "Cancellation requires an id."
                                        | Some paramObj ->
                                            requireField "id" paramObj
                                            |> Result.bind readId
                                            |> Result.map (fun cancelId ->
                                                let arguments = Dictionary<string, obj>()
                                                arguments.Add("id", box cancelId)
                                                JsonRpcRequest(Method = methodName, RequestId = id, NamedArguments = arguments) :> JsonRpcMessage)
                                    else
                                        Ok (LspRequest(parameters, Method = methodName, RequestId = id) :> JsonRpcMessage)
                                | _ -> Error "Lattice LSP parameters must be an object."))
                    | None ->
                        if id.IsEmpty then Error "JSON-RPC responses require an id."
                        else
                            optional "result" document
                            |> Result.bind (fun resOpt ->
                                optional "error" document
                                |> Result.bind (fun errOpt ->
                                    match resOpt, errOpt with
                                    | Some result, None ->
                                        Ok (JsonRpcResult(RequestId = id, Result = box result) :> JsonRpcMessage)
                                    | None, Some error ->
                                        requireField "code" error
                                        |> Result.bind requireInt32
                                        |> Result.bind (fun code ->
                                            requireField "message" error
                                            |> Result.bind requireText
                                            |> Result.bind (fun msg ->
                                                optional "data" error
                                                |> Result.map (fun dataOpt ->
                                                    JsonRpcError(RequestId = id, Error = JsonRpcError.ErrorDetail(
                                                        Code = enum<JsonRpcErrorCode> code,
                                                        Message = msg,
                                                        Data = (dataOpt |> Option.map box |> Option.defaultValue null))) :> JsonRpcMessage)))
                                    | _ -> Error "JSON-RPC responses require exactly one result or error.")))))
    member this.TryDeserialize(bytes: ReadOnlySequence<byte>) : Result<JsonRpcMessage, string> =
        this.TryDecode(bytes, encoding)
    member this.TrySerialize(writer: IBufferWriter<byte>, message: JsonRpcMessage) : Result<unit, string> =
        this.TryEncode message
        |> Result.map (fun encoded ->
            let bytes = encoded |> J.serialize |> encoding.GetBytes
            bytes.AsSpan().CopyTo(writer.GetSpan(bytes.Length))
            writer.Advance(bytes.Length))
    interface IJsonRpcMessageFormatter with
        member this.Deserialize bytes =
            match this.TryDecode(bytes, encoding) with
            | Ok message -> message
            | Error reason ->
                JsonRpcError(Error = JsonRpcError.ErrorDetail(Code = JsonRpcErrorCode.InvalidRequest, Message = reason)) :> JsonRpcMessage
        member this.Serialize(writer, message) =
            match this.TrySerialize(writer, message) with
            | Ok () ->
                lastEncodeError <- None
            | Error reason ->
                lastEncodeError <- Some reason
                let idValue =
                    match message with
                    | :? JsonRpcRequest as req when not req.RequestId.IsEmpty -> writeId req.RequestId
                    | :? JsonRpcResult as res -> writeId res.RequestId
                    | :? JsonRpcError as err -> writeId err.RequestId
                    | _ -> JsonValue.Null
                let refusalEnvelope =
                    J.object [
                        "jsonrpc", J.text "2.0"
                        "id", idValue
                        "error", J.object [
                            "code", J.integer (int JsonRpcErrorCode.InternalError)
                            "message", J.text reason ] ]
                let bytes = refusalEnvelope |> J.serialize |> encoding.GetBytes
                bytes.AsSpan().CopyTo(writer.GetSpan(bytes.Length))
                writer.Advance(bytes.Length)
        member this.GetJsonText message =
            match this.TryEncode message with
            | Ok encoded -> encoded |> J.serialize |> box
            | Error reason -> reason |> box
    interface IJsonRpcMessageTextFormatter with
        member this.Encoding
            with get () = encoding
            and set value =
                match this.TrySetEncoding value with
                | Ok () -> ()
                | Error reason -> Console.Error.WriteLine reason
        member this.Deserialize(bytes, textEncoding) =
            match this.TryDecode(bytes, textEncoding) with
            | Ok message -> message
            | Error reason ->
                JsonRpcError(Error = JsonRpcError.ErrorDetail(Code = JsonRpcErrorCode.InvalidRequest, Message = reason)) :> JsonRpcMessage
