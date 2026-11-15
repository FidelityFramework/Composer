module Alex.Tests.JsonEvidenceTests

open System
open Xunit
open Core.Types.WitnessArtifacts
open Fidelity.Data.JSON
module J = Core.JsonEncoding

[<Fact>]
let ``writable commitment keeps exact addresses and extents above float precision`` () =
    let value: BAREWire.Platform.WritableCommitment =
        { Space = "native"; Section = ".data"; Address = 9007199254740993L
          UsedSize = Int64.MaxValue; AllocationSize = Int64.MaxValue
          Objects = [| { Name = "state"; Address = 9007199254740995L; Length = 9007199254740997L } |] }
    let text = value |> BackEnd.LLVM.StorageCommitment.encodeCommitment |> J.serialize
    Assert.Contains("9007199254740993", text)
    Assert.Contains("9223372036854775807", text)
    let parsed = J.parse text
    Assert.Equal(value.Address, parsed |> J.field "Address" |> J.asInt64)
    Assert.Equal(value.AllocationSize, parsed |> J.field "AllocationSize" |> J.asInt64)
    let object = parsed |> J.field "Objects" |> J.asArray |> Assert.Single
    Assert.Equal(value.Objects[0].Length, object |> J.field "Length" |> J.asInt64)

[<Fact>]
let ``proof receipt preserves the declared external JSON schema`` () =
    let evidence: ProofStageEvidence =
        { Invocation = Guid.Parse "01234567-89ab-cdef-0123-456789abcdef"
          Stage = "source"; InputSha256 = "input"; QuerySha256 = "query"
          Tools = [{ Executable = "/solver"; Sha256 = "tool"; Version = "v1"; Arguments = ["--lang=smt2"] }]
          Outcomes = [{ Anchor = "claim"; Source = "main.clef:1"; Verdict = "unsat" }]
          StandardOutput = "unsat\n"; StandardError = "" }
    let expected = J.parse """{"Invocation":"01234567-89ab-cdef-0123-456789abcdef","Stage":"source","InputSha256":"input","QuerySha256":"query","Tools":[{"Executable":"/solver","Sha256":"tool","Version":"v1","Arguments":["--lang=smt2"]}],"Outcomes":[{"Anchor":"claim","Source":"main.clef:1","Verdict":"unsat"}],"StandardOutput":"unsat\n","StandardError":""}"""
    let actual = evidence |> Core.ProofEvidenceJson.stage |> J.pretty |> J.parse
    Assert.Equal<JsonValue>(expected, actual)

[<Fact>]
let ``manifest reading refuses numeric coercion and preserves duplicate property semantics`` () =
    let parsed = J.parse """{"generation":1,"generation":9007199254740993}"""
    Assert.Equal(9007199254740993L, parsed |> J.field "generation" |> J.asInt64)
    Assert.Equal(Ok 9007199254740993L, parsed |> J.tryField "generation" |> Result.bind J.tryAsInt64)
    for invalid in ["1.5"; "1e3"; "9223372036854775808"] do
        Assert.Throws<InvalidOperationException>(fun () -> J.parse invalid |> J.asInt64 |> ignore) |> ignore
        Assert.Equal(Error "Expected an exact JSON int64.", J.tryParse invalid |> Result.bind J.tryAsInt64)
    Assert.Throws<InvalidOperationException>(fun () -> J.parse "{}" |> J.field "generation" |> ignore) |> ignore
    Assert.Equal(Error "Missing JSON field: generation", J.tryParse "{}" |> Result.bind (J.tryField "generation"))
    Assert.Equal(Error "JSON integer is outside int32.", J.tryParse "2147483648" |> Result.bind J.tryAsInt32)
    Assert.Equal(Error "Expected a JSON GUID: not-a-guid", J.tryParse "\"not-a-guid\"" |> Result.bind J.tryAsGuid)

[<Fact>]
let ``proof reuse cache parses valid entries and rejects malformed schema or field types with Result`` () =
    let root = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "composer-proof-reuse-json-" + Guid.NewGuid().ToString("N"))
    try
        let cache = Core.ProofReuse.Cache.Open root
        let key: Core.ProofReuse.Key =
            { Stage = "source"; Anchor = "claim-1"; Source = "main.clef:1"
              Support = { Regions = [ "region-1", "digest-1" ] }
              QuerySha256 = "query-sha"; Executable = "/usr/bin/cvc5"; ExecutableSha256 = "exe-sha"
              Arguments = [ "--lang=smt2" ]; Expected = "unsat" }
        let entry: Core.ProofReuse.Entry =
            { Key = key; SolverVersion = "cvc5 1.2"; StandardOutput = "unsat\n"; StandardError = ""
              Invocation = Guid.NewGuid(); Recorded = DateTimeOffset.UtcNow }
        Assert.Equal(Ok (), cache.Store entry)
        match cache.TryFind key with
        | Core.ProofReuse.Lookup.Hit actual -> Assert.Equal(entry.Invocation, actual.Invocation)
        | other -> failwith (sprintf "Expected cache hit, got %O" other)
        let entryPath = System.IO.Path.Combine(root, "entries", Core.ProofReuse.name key + ".json")
        System.IO.File.WriteAllText(entryPath, """{"schema":"wrong-schema"}""")
        match cache.TryFind key with
        | Core.ProofReuse.Lookup.Rejected reason -> Assert.Equal("entry is unreadable: entry has another schema", reason)
        | other -> failwith (sprintf "Expected schema rejection, got %O" other)
        System.IO.File.WriteAllText(entryPath, """{"schema":"composer-source-proof-v2"}""")
        match cache.TryFind key with
        | Core.ProofReuse.Lookup.Rejected reason -> Assert.Equal("entry is unreadable: Missing JSON field: solver", reason)
        | other -> failwith (sprintf "Expected missing field rejection, got %O" other)
    finally
        if System.IO.Directory.Exists root then System.IO.Directory.Delete(root, true)

[<Fact>]
let ``session Create and TryReserve return Result on lease contention blank labels and closed sessions`` () =
    let root = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "composer-session-create-" + Guid.NewGuid().ToString("N"))
    let mutable sealedCount = 0
    let mutable retiredCount = 0
    let rec tools: Composer.Hosting.ToolOwner =
        { Start = fun _ -> Error "not used"
          OpenScope = fun () ->
              Ok { Start = fun _ -> Error "not used"
                   OpenScope = fun () -> tools.OpenScope()
                   Seal = fun () -> sealedCount <- sealedCount + 1
                   RetireAsync = fun () -> async { retiredCount <- retiredCount + 1; return Ok () } }
          Seal = ignore
          RetireAsync = fun () -> async { return Ok () } }
    try
        let first =
            match Core.IncrementalBuild.Session.Create(root, tools) with
            | Ok s -> s
            | Error err -> failwith ("Expected Session.Create to succeed, got: " + err)
        Assert.Equal(Error "A source version identity is required", first.TryReserve "")
        let firstTicket =
            match first.TryReserve "gen-1" with
            | Ok ticket -> ticket
            | Error err -> failwith ("Expected TryReserve to succeed, got: " + err)
        Assert.True(first.IsCurrent firstTicket)
        // Duplicate session in the same directory must return Error and retire its opened tool scope.
        match Core.IncrementalBuild.Session.Create(root, tools) with
        | Error reason -> Assert.Contains("Session initialization refused:", reason)
        | Ok duplicate ->
            (duplicate :> IDisposable).Dispose()
            failwith "Expected duplicate Session.Create to return Error on lease contention"
        Assert.Equal(1, sealedCount)
        Assert.Equal(1, retiredCount)
        // If status persistence fails during TryReserve, the previous ticket must still be withdrawn.
        System.IO.File.Delete first.ManifestPath
        System.IO.Directory.CreateDirectory first.ManifestPath |> ignore
        match first.TryReserve "gen-2" with
        | Error reason -> Assert.Contains("Session reservation refused:", reason)
        | Ok _ -> failwith "Expected TryReserve to return Error when manifest path is a directory"
        Assert.False(first.IsCurrent firstTicket)
        Assert.True(first.Current.IsNone)
        System.IO.Directory.Delete first.ManifestPath
        let thirdTicket =
            match first.TryReserve "gen-3" with
            | Ok ticket -> ticket
            | Error err -> failwith ("Expected TryReserve gen-3 to succeed, got: " + err)
        Assert.True(first.IsCurrent thirdTicket)
        System.IO.File.Delete first.ManifestPath
        System.IO.Directory.CreateDirectory first.ManifestPath |> ignore
        match first.TryReject(thirdTicket, "workspace error") with
        | Error reason ->
            Assert.Contains("workspace error; status persistence failed:", reason)
        | Ok _ -> failwith "Expected TryReject to return Error"
        Assert.Equal(Error "Cannot bind a superseded or consumed build generation", first.BindSourceVersion(thirdTicket, "bound"))
        Assert.True(first.Current.IsNone)
        System.IO.Directory.Delete first.ManifestPath
        let fourthTicket = first.Reserve "gen-4"
        System.IO.File.Delete first.ManifestPath
        System.IO.Directory.CreateDirectory first.ManifestPath |> ignore
        Assert.ThrowsAny<Exception>(Action(fun () -> first.Reject(fourthTicket, "legacy error") |> ignore)) |> ignore
        Assert.Equal(Error "Cannot bind a superseded or consumed build generation", first.BindSourceVersion(fourthTicket, "bound"))
        Assert.True(first.Current.IsNone)
        System.IO.Directory.Delete first.ManifestPath
        Assert.Throws<ArgumentException>(fun () -> first.Reserve "" |> ignore) |> ignore
        (first :> IDisposable).Dispose()
        Assert.Equal(Error "Build session is closing or closed", first.TryReserve "after-dispose")
        Assert.Throws<ObjectDisposedException>(fun () -> first.Reserve "after-dispose" |> ignore) |> ignore
    finally
        if System.IO.Directory.Exists root then System.IO.Directory.Delete(root, true)
