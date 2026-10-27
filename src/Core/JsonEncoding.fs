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
let field name = function
    | JsonValue.Object fields ->
        fields |> List.rev |> List.tryPick (fun (key, value) -> if key = name then Some value else None)
        |> Option.defaultWith (fun () -> invalidOp ("Missing JSON field: " + name))
    | _ -> invalidOp "Expected a JSON object."

let asText = function
    | JsonValue.String value -> value
    | _ -> invalidOp "Expected a JSON string."

let asInt64 value = JsonValue.tryAsInt64 value |> Option.defaultWith (fun () -> invalidOp "Expected an exact JSON int64.")
let asInt32 value =
    let number = asInt64 value
    if number < -2147483648L || number > 2147483647L then invalidOp "JSON integer is outside int32."
    int number

let asBoolean = function
    | JsonValue.Bool value -> value
    | _ -> invalidOp "Expected a JSON boolean."

let asGuid value = value |> asText |> System.Guid.Parse

let asArray = function
    | JsonValue.Array values -> values
    | _ -> invalidOp "Expected a JSON array."

let parse text = Json.parseOrFail text
