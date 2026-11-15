/// Per-region reuse of verified source proof verdicts (Composer #122, gate D10).
///
/// A verdict is reused only when everything it depends on is unchanged: the
/// Baker-published regions that own its obligation (identity and support
/// fingerprint), the exact solver query, and the solver executable and
/// arguments. Any change is a different key and a fresh dispatch. Entries are
/// persisted in the project's differential cache directory, so a new session
/// over that directory (including after a process restart) reloads them. Each
/// entry is sealed with an HMAC under a cache-local key. An entry that is
/// unreadable, unsealed, mismatched or names another key is rejected and set
/// aside, and its verdict is dispatched again: the cache fails closed.
///
/// This covers the source proof stage (premises, per-clause non-vacuity and
/// the discharge). The witnessed-MLIR and linked-artifact stages still run
/// fresh for every link.
module Core.ProofReuse

open System
open System.IO
open System.Globalization
open System.Security.Cryptography
open System.Text
open Fidelity.PSG
open Core.Types.WitnessArtifacts
module J = Core.JsonEncoding

let private schema = "composer-source-proof-v2"

let private sha256 (text: string) = SHA256.HashData(Encoding.UTF8.GetBytes text) |> Convert.ToHexString

let private encode (values: string list) =
    values |> List.map (fun (value: string) -> value.Length.ToString(CultureInfo.InvariantCulture) + ":" + value) |> String.concat ""

/// The Baker-published regions an obligation belongs to, each with its support
/// fingerprint, sorted. Their identities and fingerprints enter every key.
type Support = { Regions: (string * string) list }

/// The Baker region that owns each reusable obligation of this revision. An
/// obligation is owned by a scalar callable region when every program node its
/// relations constrain (`ObligationSources`) is a member of that one region
/// and the region contains no numeric comparison operation. Its identity and
/// proof support fingerprint enter its keys. Every other
/// obligation is unsupported for reuse. Baker derives the common fingerprint
/// from the whole revision's node identities, so it is never the same in another
/// check ("Common remains freshly witnessed"): those obligations are absent here,
/// run fresh every time and are never stored.
let supports (revision: Revision) : Map<string, Support> =
    match revision.Codata.WitnessSegmentation with
    | None -> Map.empty
    | Some segmentation ->
        let scalar =
            segmentation.Regions
            |> List.filter (fun region ->
                region.Flavor = WitnessRegionKind.ScalarCallable
                && match region.ProofSupportCoverage with
                   | ProofSupportCoverage.Local _ -> true
                   | _ -> false)
        revision.CurrentClaims
        |> Map.toList
        |> List.groupBy (fun (_, info) -> info.Id)
        |> List.choose (fun (id, nodes) ->
            match nodes with
            | [ node, _ ] ->
                // The claim node is not a witnessed occurrence; the program
                // nodes its relations constrain are.
                let constrained = revision.ObligationSources.TryFind node |> Option.defaultValue [] |> List.concat
                match scalar |> List.filter (fun region -> constrained |> List.forall region.Members.Contains) with
                | [ owner ] when not constrained.IsEmpty -> Some(id, { Regions = [ owner.Identity, CanonicalProofSupportDigest.value owner.CanonicalProofSupportDigest ] })
                | _ -> None
            | _ -> None)
        |> Map.ofList

/// Exactly what one stored verdict depends on.
type Key = {
    Stage: string
    Anchor: string
    Source: string
    Support: Support
    QuerySha256: string
    Executable: string
    ExecutableSha256: string
    Arguments: string list
    Expected: string
}

let private keyFields (key: Key) =
    [ schema; key.Stage; key.Anchor; key.Source
      key.Support.Regions |> List.map (fun (identity, fingerprint) -> encode [ identity; fingerprint ]) |> encode
      key.QuerySha256; key.Executable; key.ExecutableSha256; encode key.Arguments; key.Expected ]

/// The entry file name: the digest of every key field.
let name (key: Key) = sha256 (encode (keyFields key))

/// One verified verdict: what the solver printed for this exact query, and the
/// invocation that first established it.
type Entry = {
    Key: Key
    SolverVersion: string
    StandardOutput: string
    StandardError: string
    Invocation: Guid
    Recorded: DateTimeOffset
}

type Lookup =
    | Hit of Entry
    | Miss
    | Rejected of reason: string

let private content (entry: Entry) =
    encode (keyFields entry.Key @ [ entry.SolverVersion; entry.StandardOutput; entry.StandardError
                                    entry.Invocation.ToString("D"); entry.Recorded.ToString("O", CultureInfo.InvariantCulture) ])

let private json (entry: Entry) (seal: string) =
    let key = entry.Key
    J.object [
        "schema", J.text schema
        "stage", J.text key.Stage; "anchor", J.text key.Anchor; "source", J.text key.Source
        "support", key.Support.Regions |> J.list (fun (identity, digest) -> J.object [ "region", J.text identity; "canonicalProofSupportDigest", J.text digest ])
        "querySha256", J.text key.QuerySha256
        "solver", J.object [ "executable", J.text key.Executable; "sha256", J.text key.ExecutableSha256
                             "arguments", J.list J.text key.Arguments; "version", J.text entry.SolverVersion ]
        "expected", J.text key.Expected
        "standardOutput", J.text entry.StandardOutput; "standardError", J.text entry.StandardError
        "invocation", J.guid entry.Invocation; "recorded", J.timestamp entry.Recorded
        "seal", J.text seal ]

type private ResultBuilder() =
    member _.Return(x: 'T) : Result<'T, string> = Ok x
    member _.ReturnFrom(m: Result<'T, string>) : Result<'T, string> = m
    member _.Bind(m: Result<'T, string>, f: 'T -> Result<'U, string>) : Result<'U, string> = Result.bind f m
    member _.Zero() : Result<unit, string> = Ok ()

let private result = ResultBuilder()
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let private parse text : Result<Entry * string, string> =
    result {
        let! document = J.tryParse text
        let field name = J.tryField name document
        let fieldText name = field name |> Result.bind J.tryAsText
        let! entrySchema = fieldText "schema"
        if entrySchema <> schema then
            return! Error "entry has another schema"
        else
            let! solver = field "solver"
            let solverText name = J.tryField name solver |> Result.bind J.tryAsText
            let! stage = fieldText "stage"
            let! anchor = fieldText "anchor"
            let! source = fieldText "source"
            let! supportRows = field "support" |> Result.bind J.tryAsArray
            let! regions =
                supportRows
                |> mapList (fun row ->
                    result {
                        let! region = J.tryField "region" row |> Result.bind J.tryAsText
                        let! digest = J.tryField "canonicalProofSupportDigest" row |> Result.bind J.tryAsText
                        return region, digest
                    })
            let! querySha256 = fieldText "querySha256"
            let! executable = solverText "executable"
            let! executableSha256 = solverText "sha256"
            let! argumentValues = J.tryField "arguments" solver |> Result.bind J.tryAsArray
            let! arguments = argumentValues |> mapList J.tryAsText
            let! expected = fieldText "expected"
            let! solverVersion = solverText "version"
            let! standardOutput = fieldText "standardOutput"
            let! standardError = fieldText "standardError"
            let! invocation = field "invocation" |> Result.bind J.tryAsGuid
            let! recordedText = fieldText "recorded"
            let! recorded =
                match DateTimeOffset.TryParse(recordedText, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind) with
                | true, value -> Ok value
                | false, _ -> Error ("Invalid ISO-8601 timestamp: " + recordedText)
            let! seal = fieldText "seal"
            let key =
                { Stage = stage; Anchor = anchor; Source = source
                  Support = { Regions = regions }
                  QuerySha256 = querySha256
                  Executable = executable; ExecutableSha256 = executableSha256
                  Arguments = arguments
                  Expected = expected }
            let entry =
                { Key = key; SolverVersion = solverVersion
                  StandardOutput = standardOutput; StandardError = standardError
                  Invocation = invocation
                  Recorded = recorded }
            return entry, seal
    }

let private writeAtomically (path: string) (bytes: byte array) =
    let temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp"
    try
        use output = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None, 4096, FileOptions.WriteThrough)
        output.Write(bytes, 0, bytes.Length)
        output.Flush(true)
        output.Close()
        File.Move(temporary, path, true)
    finally
        if File.Exists temporary then File.Delete temporary

/// The persisted verdict store of one project's differential cache directory.
/// The owning session's directory lease makes it single-writer.
type Cache private (directory: string, secret: Result<byte array, string>) =
    let entries = Path.Combine(directory, "entries")
    let rejected = Path.Combine(directory, "rejected")
    let pathOf key = Path.Combine(entries, name key + ".json")
    let seal (secret: byte array) entry = HMACSHA256.HashData(secret, Encoding.UTF8.GetBytes(content entry)) |> Convert.ToHexString

    /// Set aside a rejected entry; it is evidence, not a source of verdicts.
    let quarantine (path: string) =
        try
            Directory.CreateDirectory rejected |> ignore
            File.Move(path, Path.Combine(rejected, Path.GetFileNameWithoutExtension path + "-" + Guid.NewGuid().ToString("N") + ".json"))
        with _ -> (try File.Delete path with _ -> ())

    /// Open (or create) the cache under `directory`. A missing key is created.
    /// An unusable directory or a malformed key never throws: the cache then
    /// refuses every lookup and store, and every verdict runs fresh.
    static member Open(directory: string) =
        let directory = Path.GetFullPath directory
        let keyPath = Path.Combine(directory, "cache.key")
        let secret =
            try
                Directory.CreateDirectory(Path.Combine(directory, "entries")) |> ignore
                if not (File.Exists keyPath) then
                    writeAtomically keyPath (RandomNumberGenerator.GetBytes 32)
                    if not (OperatingSystem.IsWindows()) then
                        File.SetUnixFileMode(keyPath, UnixFileMode.UserRead ||| UnixFileMode.UserWrite)
                let bytes = File.ReadAllBytes keyPath
                if bytes.Length = 32 then Ok bytes else Error (sprintf "cache key '%s' is malformed" keyPath)
            with error -> Error (sprintf "proof cache '%s' is unusable: %s" directory error.Message)
        new Cache(directory, secret)

    member _.Directory = directory

    member _.TryFind(key: Key) : Lookup =
        match secret with
        | Error reason -> Rejected reason
        | Ok secret ->
            let path = pathOf key
            if not (File.Exists path) then Miss
            else
                let verdict =
                    try
                        match parse (File.ReadAllText path) with
                        | Error reason -> Rejected ("entry is unreadable: " + reason)
                        | Ok (entry, stored) ->
                            let expected = Convert.FromHexString(seal secret entry)
                            let actual = try Convert.FromHexString stored with _ -> [||]
                            if not (CryptographicOperations.FixedTimeEquals(ReadOnlySpan expected, ReadOnlySpan actual)) then
                                Rejected "entry seal does not match its content"
                            elif entry.Key <> key then Rejected "entry is stored under another key"
                            else Hit entry
                    with error -> Rejected ("entry is unreadable: " + error.Message)
                match verdict with
                | Rejected _ -> quarantine path
                | _ -> ()
                verdict

    /// Record a verdict the solver has just established for this invocation.
    member _.Store(entry: Entry) : Result<unit, string> =
        match secret with
        | Error reason -> Error reason
        | Ok secret ->
            try
                writeAtomically (pathOf entry.Key) (Encoding.UTF8.GetBytes(J.pretty (json entry (seal secret entry))))
                Ok ()
            with error -> Error ("proof cache store failed: " + error.Message)

/// How one source proof run used the cache.
type Item = { Stage: string; Anchor: string; Regions: string list; Entry: string; Invocation: Guid option }

type Report = {
    /// Verdicts taken from verified entries, with the invocation that established them.
    Reused: Item list
    /// Verdicts the solver established in this run (and stored when verified).
    Fresh: Item list
    /// Entries refused and set aside, with the reason; their verdicts ran fresh.
    Rejected: (string * string) list
    /// Obligations without an eligible scalar owner: never reused or stored.
    Unsupported: string list
    /// Whether the discharge query split into independent per-obligation blocks.
    DischargeSplit: bool
}

let reportJson (report: Report) =
    let item (value: Item) =
        J.object [ "stage", J.text value.Stage; "anchor", J.text value.Anchor; "regions", J.list J.text value.Regions
                   "entry", J.text value.Entry; "invocation", J.optional J.guid value.Invocation ]
    J.object [ "schema", J.integer 1
               "reused", J.list item report.Reused; "fresh", J.list item report.Fresh
               "rejected", report.Rejected |> J.list (fun (entry, reason) -> J.object [ "entry", J.text entry; "reason", J.text reason ])
               "unsupported", J.list J.text report.Unsupported; "dischargeSplit", J.boolean report.DischargeSplit ]

/// The published discharge query as one independent block per obligation, in
/// inventory order. Each block starts at its obligation's anchor comment and
/// ends with `(check-sat)` and `(reset)`, so its verdict does not depend on any
/// other block. Any other shape, or a split that does not reassemble to the
/// exact query, is None and the discharge runs whole.
let blocks (obligations: ObligationInfo list) (query: string) : string list option =
    if obligations.IsEmpty then None
    else
        let headers = obligations |> List.map (fun ob -> "; " + ob.Id + ": ")
        let rec starts from acc = function
            | [] -> Some (List.rev acc)
            | (header: string) :: rest ->
                let index = query.IndexOf(header, from, StringComparison.Ordinal)
                if index < 0 then None else starts (index + header.Length) (index :: acc) rest
        match starts 0 [] headers with
        | Some (first :: _ as positions) when first = 0 ->
            let ends = (positions |> List.tail |> List.map (fun index -> index - 2)) @ [ query.Length ]
            let pieces = List.map2 (fun (start: int) (finish: int) -> if finish < start then None else Some (query.Substring(start, finish - start))) positions ends
            if pieces |> List.exists Option.isNone then None
            else
                let pieces = pieces |> List.choose id
                let independent = pieces |> List.forall (fun piece -> piece.TrimEnd().EndsWith("(check-sat)\n(reset)", StringComparison.Ordinal))
                if independent && String.concat "\n\n" pieces = query then Some pieces else None
        | _ -> None
