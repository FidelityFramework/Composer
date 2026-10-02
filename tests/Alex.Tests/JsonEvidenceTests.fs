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
    for invalid in ["1.5"; "1e3"; "9223372036854775808"] do
        Assert.Throws<InvalidOperationException>(fun () -> J.parse invalid |> J.asInt64 |> ignore) |> ignore
    Assert.Throws<InvalidOperationException>(fun () -> J.parse "{}" |> J.field "generation" |> ignore) |> ignore
