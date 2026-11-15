/// Explicit JSON values for hosted evidence formats. Schema owners construct
/// their fields; this module performs no reflection or runtime type discovery.
module Core.JsonEncoding

open Fidelity.Data.JSON

let text value = if isNull value then JsonValue.Null else JsonValue.String value
let integer (value: int) = JsonValue.ofInt64 (int64 value)
let int64 value = JsonValue.ofInt64 value
let uint64 value = JsonValue.ofUInt64 value
let bigint (value: bigint) =
    value.ToString(System.Globalization.CultureInfo.InvariantCulture)
    |> JsonNumberLiteral.tryCreate
    |> Result.map JsonValue.NumberLiteral
    |> Result.defaultWith invalidOp
let boolean value = JsonValue.Bool value
let number value = JsonValue.Number value
let object fields = JsonValue.Object fields
let list encode values = values |> List.map encode |> JsonValue.Array
let array encode values = values |> Array.toList |> list encode
let optional encode value = value |> Option.map encode |> Option.defaultValue JsonValue.Null
let guid (value: System.Guid) = text (value.ToString("D"))
let timestamp (value: System.DateTimeOffset) = text (value.ToString("O", System.Globalization.CultureInfo.InvariantCulture))
let serialize value = Json.serialize value
let pretty value = Json.serializePretty value

/// Required fields retain the existing readers' refusal semantics. The last
/// duplicate property has the same meaning as at the former hosted boundary.
let tryField name = function
    | JsonValue.Object fields ->
        match fields |> List.rev |> List.tryPick (fun (key, value) -> if key = name then Some value else None) with
        | Some value -> Ok value
        | None -> Error ("Missing JSON field: " + name)
    | _ -> Error "Expected a JSON object."

let tryAsText = function
    | JsonValue.String value -> Ok value
    | _ -> Error "Expected a JSON string."

let tryAsInt64 value =
    match JsonValue.tryAsInt64 value with
    | Some number -> Ok number
    | None -> Error "Expected an exact JSON int64."

let tryAsInt32 value =
    tryAsInt64 value
    |> Result.bind (fun number ->
        if number < -2147483648L || number > 2147483647L then Error "JSON integer is outside int32."
        else Ok (int number))

let tryAsBoolean = function
    | JsonValue.Bool value -> Ok value
    | _ -> Error "Expected a JSON boolean."

let tryAsGuid value =
    tryAsText value
    |> Result.bind (fun text ->
        match System.Guid.TryParse text with
        | true, guid -> Ok guid
        | false, _ -> Error ("Expected a JSON GUID: " + text))

let tryAsArray = function
    | JsonValue.Array values -> Ok values
    | _ -> Error "Expected a JSON array."

let tryParse text =
    Json.parse text

let field name value = tryField name value |> Result.defaultWith invalidOp
let asText value = tryAsText value |> Result.defaultWith invalidOp
let asInt64 value = tryAsInt64 value |> Result.defaultWith invalidOp
let asInt32 value = tryAsInt32 value |> Result.defaultWith invalidOp
let asBoolean value = tryAsBoolean value |> Result.defaultWith invalidOp
let asGuid value = value |> asText |> System.Guid.Parse
let asArray value = tryAsArray value |> Result.defaultWith invalidOp

let parse text = Json.parseOrFail text
