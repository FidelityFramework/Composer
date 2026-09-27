module Alex.Tests.LambdaOccurrenceTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Tests.Fixtures
module Zipper = Alex.Traversal.PSGZipper

[<Fact>]
let ``ordinary omission and callable components give exact occurrence owned arguments`` () =
    let project = System.IO.Path.GetFullPath(System.IO.Path.Combine(__SOURCE_DIRECTORY__, "../NativeCallbacks/CallableArgumentComponents.fidproj"))
    let checkedProject =
        match Clef.Compiler.Project.ProjectChecker.checkProject project with
        | Result.Ok value -> value
        | Result.Error reason -> failwith reason
    let errors = checkedProject.CheckResult.Diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic = Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    let graph = checkedProject.CheckResult.Graph
    let declaration = graph.Codata.Value.CallableEmission.Declarations.Values |> Seq.filter (fun value ->
        value.Lookup = value.Implementation &&
        (value.Parameters |> List.map (fun (name, _, _) -> name)) = ["unused"; "callback"; "used"]) |> Assert.Single
    let formal name = declaration.Parameters |> List.find (fun (actual, _, _) -> actual = name) |> fun (_, _, id) -> psg id
    let otherOwner = graph.Codata.Value.CallableEmission.Arguments.Keys |> Seq.find ((<>) declaration.Implementation) |> psg
    let implementation = psg declaration.Implementation
    let graph = publish graph
    let position = Zipper.create graph implementation |> require "Missing admitted lambda"
    let owners = Zipper.enclosingLambdaIds position
    let platform = (coeffects graph 64).TargetPlatform
    let values id = Alex.Traversal.Values.valuesOf platform graph owners id
    Assert.Empty(values (formal "unused"))
    Assert.Equal<SSA list>([Arg 0; Arg 1], values (formal "callback"))
    Assert.Equal<SSA list>([Arg 2], values (formal "used"))
    Assert.Throws<System.InvalidOperationException>(fun () ->
        Alex.Traversal.Values.resultOf platform graph owners (formal "unused") |> ignore) |> ignore
    Assert.Throws<System.InvalidOperationException>(fun () ->
        Alex.Traversal.Values.resultOf platform graph owners (formal "callback") |> ignore) |> ignore
    Assert.Throws<System.InvalidOperationException>(fun () ->
        Alex.Traversal.Values.valuesOf platform graph [] (formal "used") |> ignore) |> ignore
    Assert.Throws<System.InvalidOperationException>(fun () ->
        Alex.Traversal.Values.valuesOf platform graph [otherOwner; implementation] (formal "used") |> ignore) |> ignore
