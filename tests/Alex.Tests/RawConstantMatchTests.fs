module Alex.Tests.RawConstantMatchTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Tests.Fixtures
module Zipper = Alex.Traversal.PSGZipper
module Publication = Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission
module Published = Clef.Compiler.Baker.Ingredients.PublishedFactRows

// This fixture declares its complete numeric offer locally. Full-width literal
// acceptance is independent of a host default or the shared narrow fixture.
let private normalizedProgram category =
    let authority = """module MatchAuthority
type WidthDeclaration = { Name: string; Bits: int }
type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }
type TargetCore = { Runtime: string; Widths: WidthDeclaration array; Representations: Representation array }
type PlatformDescription = { Id: string; Core: TargetCore option }
let description: PlatformDescription = {
    Id = "normalized-match"
    Core = Some {
        Runtime = "libc"
        Widths = [| { Name="Pointer"; Bits=64 }; { Name="Register"; Bits=64 } |]
        Representations = [|
            { Name="int8"; Capability="native"; Family="int"; Bits=8; MinMagnitude="-128"; MaxMagnitude="127"; Boundary="wrap" }
            { Name="uint8"; Capability="native"; Family="uint"; Bits=8; MinMagnitude="0"; MaxMagnitude="255"; Boundary="wrap" }
            { Name="int64"; Capability="native"; Family="int"; Bits=64; MinMagnitude="-9223372036854775808"; MaxMagnitude="9223372036854775807"; Boundary="wrap" }
            { Name="uint64"; Capability="native"; Family="uint"; Bits=64; MinMagnitude="0"; MaxMagnitude="18446744073709551615"; Boundary="wrap" } |] } }
"""
    let representation name family bits minimum maximum : NumericRepresentation =
        { Name=name; Family=family; Bits=bits; Capability="native"; MinMagnitude=minimum; MaxMagnitude=maximum; Boundary="wrap" }
    let offers =
        [ representation "int8" "int" 8 "-128" "127"
          representation "uint8" "uint" 8 "0" "255"
          representation "int64" "int" 64 "-9223372036854775808" "9223372036854775807"
          representation "uint64" "uint" 64 "0" "18446744073709551615" ]
    let platform : PlatformContext =
        { PlatformId="normalized-match"; Dimensions=Map.ofList ["Pointer",64; "Register",64]
          Representations=offers |> List.map (fun offer -> offer.Name,offer) |> Map.ofList; EndpointReturns=Map.empty
          PlatformLibraryPath=None; PlatformLoading = None; PlatformDescription =Some "MatchAuthority.description"; PlatformArchitecture=None; PlatformOS=None
          PlatformSourcePaths=Set.singleton (System.IO.Path.GetFullPath "match-authority.clef"); Predicates=Map.empty; FreestandingStartup=None; SubstrateKind=None
          RuntimeModel=Some RuntimeModel.Libc; AvailableMemorySpaces=[]; DefaultMemorySpace=None
          ClockFrequencyMhz=None; NsPerWeightUnit=None ; ProjectMemoryPolicy = None}
    let parameterType, literal, expected =
        match category with
        | "bool" -> "bool", "true", "arith.constant true"
        | "int64" -> "int", "-1099511627779", "arith.constant -1099511627779 : i64"
        | _ -> "int", "1099511627779", "arith.constant 1099511627779 : i64"
    let source = sprintf "module NormalizedMatch\nlet choose (value: %s) =\n    match value with\n    | %s -> true\n    | _ -> false\n[<EntryPoint>]\nlet main _ = if choose (%s) then 0 else 1\n" parameterType literal literal
    let parse source path =
        match Clef.Compiler.NativeService.parseStringWithDefaults source path with
        | Clef.Compiler.NativeService.ParseSuccess input -> input
        | Clef.Compiler.NativeService.ParseError errors -> failwithf "Match fixture parse failed: %A" errors
    let checkedProgram = Clef.Compiler.NativeService.checkParsedInputsWithPlatform
                            [parse authority "match-authority.clef"; parse source "normalized-match.clef"] (Some platform)
    let errors = checkedProgram.Diagnostics |> List.filter (fun diagnostic ->
        diagnostic.Severity = Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    prepareSource checkedProgram.Graph, expected

[<Theory>]
[<InlineData("bool")>]
[<InlineData("int64")>]
[<InlineData("uint64")>]
let ``source normalized constant decisions retain exact full width values through the registry`` category =
    let graph, expected = normalizedProgram category
    let rawConstants = graph.Nodes.Values |> Seq.filter (fun node ->
        node.IsReachable &&
        (match node.Kind with
        | SemanticKind.CaseElimination(_, arms) -> arms |> List.exists (fun arm -> match arm.Pattern with Pattern.Const _ -> true | _ -> false)
        | _ -> false))
    Assert.Empty rawConstants
    let numeric = Publication.tryNumeric graph |> Result.defaultWith failwith
    let comparison = numeric.Operations.Values |> Seq.filter (fun operation -> operation.Kind = NumericOperationKind.Equal && graph.Nodes[operation.Site].IsReachable) |> Assert.Single
    let expectedSlot, expectedForm =
        match category with
        | "bool" -> SettledSlot.Bool, NumericOperationForm.Boolean
        | "int64" -> SettledSlot.Integer(64,Some "int64"), NumericOperationForm.Integer true
        | _ -> SettledSlot.Integer(64,Some "uint64"), NumericOperationForm.Integer false
    Assert.Equal(Some expectedSlot, comparison.OperationCarrier)
    Assert.Equal(expectedForm, comparison.Form)
    let revision = publish graph
    let sourceProof = Core.ProofDispatch.dischargeSource revision None |> Result.defaultWith failwith
    let witnessed, _ = witness revision Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> Result.defaultWith failwith
    let verified = Alex.Tests.Fixtures.mlirOpt ["--verify-each"] (Alex.Tests.Fixtures.requirePortableText witnessed.Text)
    Assert.Contains(expected, verified)
