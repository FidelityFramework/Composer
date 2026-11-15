module Alex.Tests.KernelModuleTests

[<Xunit.Fact>]
let ``AIE backend formats its target LLVM attribute without the Alex portable guard`` () =
    let target = Alex.Dialects.Core.Types.RawMLIR "func.func private @target() attributes {llvm.emit_c_interface}"
    let text = BackEnd.AIE.KernelRealization.formatTargetModule (Ok 64) (Some "aie") [target] |> Result.defaultWith failwith
    Xunit.Assert.Equal("module @aie {\n  func.func private @target() attributes {llvm.emit_c_interface}\n}",text)

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Tests.Fixtures
module Publication = Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission
module Published = Clef.Compiler.Baker.Ingredients.PublishedFactRows

let private aieOpt (text:string) =
    let selected = System.Environment.GetEnvironmentVariable "AIE_OPT_PATH"
    let executable =
        if System.String.IsNullOrWhiteSpace selected then
            System.IO.Path.Combine(System.Environment.GetFolderPath(System.Environment.SpecialFolder.UserProfile),"aie-toolchain","bin","aie-opt")
        else selected
    let start=System.Diagnostics.ProcessStartInfo(executable,UseShellExecute=false,RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true)
    start.ArgumentList.Add "--verify-each"
    use child=new System.Diagnostics.Process(StartInfo=start)
    if not(child.Start()) then failwith "Cannot start native aie-opt."
    let stdout,stderr=child.StandardOutput.ReadToEndAsync(),child.StandardError.ReadToEndAsync()
    child.StandardInput.Write text
    child.StandardInput.Close()
    if not(child.WaitForExit 20000) then child.Kill(true); failwith "Native AIE verification timed out."
    Assert.True(child.ExitCode=0,sprintf "aie-opt rejected the complete target realization:\n%s\n%s" (stderr.GetAwaiter().GetResult()) text)
    stdout.GetAwaiter().GetResult()

let private checkWithUse expression alterAuthority additionalSource =
    let authority = """namespace Fidelity.Platform.Contracts
type KernelTarget = { Device: string; Columns: int; ShimRow: int; ComputeRow: int; FifoDepth: int; Iterations: int; Inputs: string array; Result: string }
type WidthDeclaration = { Name: string; Bits: int }
type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }
type TargetCore = { Arch: string; Runtime: string; Widths: WidthDeclaration array; Representations: Representation array }
type PlatformDescription = { Id: string; Core: TargetCore option }
module KernelAuthority =
    let target: KernelTarget = { Device="npu2"; Columns=8; ShimRow=0; ComputeRow=2; FifoDepth=2; Iterations=1; Inputs=[|"int16";"int16"|]; Result="int32" }
    let description: PlatformDescription = {
        Id="kernel-witness"
        Core=Some {
            Arch="xdna2"; Runtime="xdna"
            Widths=[| {Name="Pointer";Bits=32}; {Name="Register";Bits=16} |]
            Representations=[|
                {Name="int16";Capability="native";Family="int";Bits=16;MinMagnitude="-32768";MaxMagnitude="32767";Boundary="wrap"}
                {Name="uint16";Capability="native";Family="uint";Bits=16;MinMagnitude="0";MaxMagnitude="65535";Boundary="wrap"}
                {Name="int32";Capability="native";Family="int";Bits=32;MinMagnitude="-2147483648";MaxMagnitude="2147483647";Boundary="wrap"}
                {Name="uint32";Capability="native";Family="uint";Bits=32;MinMagnitude="0";MaxMagnitude="4294967295";Boundary="wrap"} |] } }
"""
    let representation name family bits minimum maximum : NumericRepresentation =
        {Name=name;Family=family;Bits=bits;Capability="native";MinMagnitude=minimum;MaxMagnitude=maximum;Boundary="wrap"}
    let offers = [representation "int16" "int" 16 "-32768" "32767"; representation "uint16" "uint" 16 "0" "65535"
                  representation "int32" "int" 32 "-2147483648" "2147483647"; representation "uint32" "uint" 32 "0" "4294967295"]
    let context : PlatformContext =
        { PlatformId="kernel-witness"; Dimensions=Map.ofList["Pointer",32;"Register",16]
          Representations=offers |> List.map (fun offer -> offer.Name,offer) |> Map.ofList; EndpointReturns=Map.empty
          PlatformLibraryPath=None; PlatformLoading = None; PlatformDescription =Some "Fidelity.Platform.Contracts.KernelAuthority.description"
          PlatformArchitecture=Some "xdna2"; PlatformOS=None
          PlatformSourcePaths=Set.singleton(System.IO.Path.GetFullPath "kernel-authority.clef")
          Predicates=Map.empty;FreestandingStartup=None;SubstrateKind=Some SubstrateKind.NPU;RuntimeModel=Some RuntimeModel.XDNA
          AvailableMemorySpaces=[];DefaultMemorySpace=None;ClockFrequencyMhz=None;NsPerWeightUnit=None ; ProjectMemoryPolicy = None}
    let sourceTemplate = """module KernelComputation
type Shape = { Elements: int; Grain: int }
type ElementKernel = { Compute: int -> int -> int; Shape: Shape }
let calculate (left: int) (right: int) = EXPRESSION
[<KernelModule>]
let kernel: ElementKernel = { Compute=calculate; Shape={Elements=64;Grain=16} }
"""
    let source = sourceTemplate.Replace("EXPRESSION",expression)
    let parse (text:string) path =
        match Clef.Compiler.NativeService.parseStringWithDefaults text path with
        | Clef.Compiler.NativeService.ParseSuccess input -> input
        | Clef.Compiler.NativeService.ParseError errors -> failwithf "Kernel source fixture parse failed: %A" errors
    // Declaration-root flavor is selected per source module. A demanded
    // ordinary-use control needs its own module, so the earlier KernelModule
    // does not become the sole flavor of a module also containing main.
    let inputs =
        [parse (alterAuthority authority) "kernel-authority.clef"; parse source "kernel-computation.clef"] @
        (if System.String.IsNullOrWhiteSpace additionalSource then []
         else [parse additionalSource "kernel-ordinary-use.clef"])
    Clef.Compiler.NativeService.checkParsedInputsWithPlatform inputs (Some context)

let private check expression alterAuthority = checkWithUse expression alterAuthority ""

let private fixture expression =
    let checkedProgram=check expression id
    let errors=checkedProgram.Diagnostics |> List.filter (fun diagnostic -> diagnostic.Severity=Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.True(errors.IsEmpty,sprintf "Kernel source was not admitted: %A" errors)
    let graph=checkedProgram.Graph
    let spatial=Publication.trySpatial graph |> Result.defaultWith failwith
    graph,Assert.Single spatial.Kernels.Values

[<Theory>]
[<InlineData("changed")>]
[<InlineData("duplicate")>]
[<InlineData("removed")>]
let ``numeric invocation authority retains exact kernel ingress payload and membership`` defect =
    let graph,_=fixture "left * right"
    let rowIndex,row,ingress=graph.Edges |> List.indexed |> List.choose (fun (index,edge) ->
        match edge.Role with EdgeRole.KernelIngress ingress -> Some(index,edge,ingress) | _ -> None) |> Assert.Single
    let receipt=graph.RangeContextFacts |> Option.defaultWith (fun () -> failwith "Kernel range issuance is absent.")
    Assert.True(Clef.Compiler.Baker.Recipes.KernelDeclarations.read graph ingress.Site = Ok ingress)
    Assert.True(Clef.Compiler.Baker.Ingredients.NumericValues.rangeContextCurrent graph receipt)
    Assert.True(Clef.Compiler.PSGSaturation.SemanticGraph.NumericPublication.project graph |> Result.isOk)
    let edges=
        match defect with
        | "changed" ->
            let first=ingress.Inputs.Head
            Assert.NotEqual(ValueRange.point 0I,first.Range)
            let changed={ingress with Inputs={first with Range=ValueRange.point 0I}::ingress.Inputs.Tail}
            graph.Edges |> List.mapi (fun index edge -> if index = rowIndex then {edge with Role=EdgeRole.KernelIngress changed} else edge)
        | "duplicate" -> graph.Edges @ [row]
        | "removed" -> graph.Edges |> List.indexed |> List.choose (fun (index,edge) -> if index <> rowIndex then Some edge else None)
        | _ -> failwith "Unknown ingress defect."
    let changed={graph with Edges=edges}
    Assert.Same(graph.Nodes,changed.Nodes)
    let expected=if defect="changed" then "Kernel ingress declaration, ordered formals, transport or source authority changed" else "Exactly one source kernel ingress row is required"
    match Clef.Compiler.Baker.Recipes.KernelDeclarations.read changed ingress.Site with
    | Error reason -> Assert.Contains(expected,reason)
    | Ok _ -> failwith "Changed kernel ingress remained admitted."
    Assert.False(Clef.Compiler.Baker.Ingredients.NumericValues.rangeContextCurrent changed receipt)
    match Clef.Compiler.PSGSaturation.SemanticGraph.NumericPublication.project changed with
    | Error failures -> Assert.Contains(failures,fun failure -> failure.Reason.Contains "Invocation-context range premises changed")
    | Ok _ -> failwith "Numeric publication ignored changed kernel ingress evidence."
    let restored={changed with Edges=graph.Edges}
    Assert.True(Clef.Compiler.Baker.Ingredients.NumericValues.rangeContextCurrent restored receipt)
    Assert.True(Clef.Compiler.PSGSaturation.SemanticGraph.NumericPublication.project restored |> Result.isOk)

[<Theory>]
[<InlineData("left * right", "muli", 1)>]
[<InlineData("right - left", "subi", 1)>]
[<InlineData("let product = left * right in product + left", "addi", 2)>]
let ``complete source kernel expression survives portable token and backend scalar realization`` expression opcode operationCount =
    let graph,plan=fixture expression
    let operations=plan.Steps |> List.choose (function KernelScalarStep.Operation operation -> Some operation | _ -> None)
    Assert.Equal(operationCount,operations.Length)
    Assert.Equal<int list>([16;16],plan.Ingress.Inputs |> List.map _.Representation.Bits)
    Assert.Equal(32,plan.Ingress.Output.Representation.Bits)
    Assert.Equal<int list>([0;16;32;48],plan.Tiles |> List.map _.Offset)
    let scalar=BackEnd.AIE.KernelRealization.scalarFunction (Published.mapKernelModuleWitness plan) |> Result.defaultWith failwith
    let verified=Alex.Tests.Fixtures.mlirOpt ["--verify-each"] ("module {\n"+scalar+"\n}")
    Assert.Contains("arith."+opcode,verified)
    if expression="right - left" then
        let operation=Assert.Single operations
        let actualNames=operation.Operands |> List.map (fun operand ->
            match graph.Nodes[operand.Actual].Kind with SemanticKind.VarRef(name,_) -> name | _ -> failwith "Expected exact source formal reference.")
        Assert.Equal<string list>(["right";"left"],actualNames)
    let revision=publish graph
    let proof=Core.ProofDispatch.dischargeSource revision None |> Result.defaultWith failwith
    let witnessed,_=witness revision Core.Types.Dialects.NPU None Set.empty (Some proof) |> Result.defaultWith failwith
    let tokens=witnessed.Operations |> List.choose (function MLIROp.SpatialModule(Fidelity.PSG.SpatialModuleWitness.Kernel declaration) -> Some declaration | _ -> None)
    Assert.Equal<Fidelity.PSG.KernelModuleWitness list>([Published.mapKernelModuleWitness plan],tokens)
    Assert.DoesNotContain("aie.device",(Alex.Tests.Fixtures.requirePortableText witnessed.Text))
    Assert.DoesNotContain(witnessed.Operations,fun operation -> match operation with MLIROp.RawMLIR _ -> true | _ -> false)
    Alex.Tests.Fixtures.mlirOpt ["--verify-each"] (Alex.Tests.Fixtures.requirePortableText witnessed.Text) |> ignore
    let _,targetText,_=BackEnd.AIE.KernelRealization.realize unrealizedBackendContext witnessed |> Result.defaultWith failwith
    Assert.Contains("aie.device(npu2)",targetText)
    Assert.Contains("arith."+opcode,targetText)
    Assert.Contains("memref<16xi16>",targetText)
    Assert.Contains("memref<16xi32>",targetText)
    Assert.Contains("(%host_0: memref<64xi16>, %host_1: memref<64xi16>, %host_2: memref<64xi32>)",targetText)
    let target=aieOpt targetText
    Assert.Contains("arith."+opcode,target)

[<Theory>]
[<InlineData("shape")>]
[<InlineData("ordered-operand")>]
[<InlineData("missing-proof")>]
[<InlineData("missing-ingress")>]
[<InlineData("transport-declaration")>]
[<InlineData("source-authority")>]
[<InlineData("held-transport")>]
let ``spatial source publication rejects changed shape compute order or proof`` defect =
    let graph,plan=fixture "right - left"
    let changed=
        match defect with
        | "shape" ->
            let node=graph.Nodes[plan.GrainSite]
            {graph with Nodes=graph.Nodes.Add(node.Id,{node with Kind=SemanticKind.Literal(NativeLiteral.Int(8L,NTUKind.NTUint(NTUWidth.Fixed 16)))})}
        | "ordered-operand" ->
            let operation=plan.Steps |> List.choose (function KernelScalarStep.Operation operation -> Some operation | _ -> None) |> Assert.Single
            let node=graph.Nodes[operation.Site]
            let kind=match node.Kind with SemanticKind.Application(callee,args) -> SemanticKind.Application(callee,List.rev args) | _ -> failwith "Expected source operation."
            {graph with Nodes=graph.Nodes.Add(node.Id,{node with Kind=kind})}
        | "missing-ingress" ->
            {graph with Edges=graph.Edges |> List.filter (fun edge -> match edge.Role with EdgeRole.KernelIngress _ -> false | _ -> true)}
        | "transport-declaration" ->
            let declaration=graph.Nodes[plan.Ingress.Inputs.Head.Declaration]
            let fields=match declaration.Kind with SemanticKind.RecordExpr(fields,_) -> fields | _ -> failwith "Expected exact transport representation."
            let bits=fields |> List.find (fst >> (=) "Bits") |> snd
            let node=graph.Nodes[bits]
            let kind=match node.Kind with SemanticKind.Literal(NativeLiteral.Int(_,kind)) -> SemanticKind.Literal(NativeLiteral.Int(8L,kind)) | _ -> failwith "Expected exact declared transport bits."
            {graph with Nodes=graph.Nodes.Add(bits,{node with Kind=kind})}
        | "source-authority" ->
            let declaration=graph.Nodes[plan.Ingress.Target]
            {graph with Nodes=graph.Nodes.Add(declaration.Id,{declaration with Range={declaration.Range with File="unselected-authority.clef"}})}
        | "held-transport" ->
            let first=plan.Ingress.Inputs.Head
            let ingress={plan.Ingress with Inputs={first with Range=ValueRange.point 0I}::plan.Ingress.Inputs.Tail}
            let changedPlan={plan with Ingress=ingress}
            let edges=
                graph.Edges |> List.map (fun edge ->
                    match edge.Role with
                    | EdgeRole.KernelIngress held when held.Site=plan.Site -> {edge with Role=EdgeRole.KernelIngress ingress}
                    | EdgeRole.KernelModule held when held.Site=plan.Site -> {edge with Role=EdgeRole.KernelModule changedPlan}
                    | EdgeRole.SpatialModuleDomain domain -> {edge with Role=EdgeRole.SpatialModuleDomain {domain with Kernels=domain.Kernels |> List.map (fun held -> if held.Site=plan.Site then changedPlan else held)}}
                    | _ -> edge)
            {graph with Edges=edges}
        | _ -> {graph with Nodes=graph.Nodes.Remove plan.Obligations.Head}
    match Clef.Compiler.PSGSaturation.SemanticGraph.SpatialPublication.project changed with
    | Result.Error errors -> Assert.NotEmpty errors
    | Result.Ok _ -> failwith "Changed spatial premises retained publication."

[<Fact>]
let ``kernel output transport cannot replace the complete mathematical result range`` () =
    let checkedProgram=check "left * right" (fun authority -> authority.Replace("Result=\"int32\"", "Result=\"int16\""))
    let graph=checkedProgram.Graph
    let mathematicalResults=graph.Nodes.Values |> Seq.filter (fun node ->
        match node.Kind with SemanticKind.Application _ when node.Range.File.EndsWith("kernel-computation.clef") -> true | _ -> false) |> Seq.toList
    Assert.Contains(mathematicalResults, fun node -> node.ValueRange |> Option.exists (fun range -> not(ValueRange.contains (ValueRange.twosComplement 16) range)))
    match Clef.Compiler.PSGSaturation.SemanticGraph.SpatialPublication.project graph with
    | Result.Error errors -> Assert.Contains(errors,fun error -> error.Reason.Contains("output representation and range coverage"))
    | Result.Ok _ -> failwith "Narrow output transport silently replaced or truncated the mathematical result."

[<Fact>]
let ``new runtime compute use retracts external-only ingress without replacing actual ranges`` () =
    let graph,plan=fixture "left * right"
    let reference=plan.Ingress.ComputePath |> Seq.find (fun id ->
        match graph.Nodes[id].Kind with SemanticKind.VarRef(_,Some binding) -> binding=plan.ComputeBinding | _ -> false)
    let original=graph.Nodes[plan.Result]
    let site=NodeId.fresh()
    let arguments=[plan.ElementsSite;plan.GrainSite]
    let call={original with Id=site;Kind=SemanticKind.Application(reference,arguments);Children=reference::arguments;Parent=Some plan.Scope;IsReachable=true}
    let changed={graph with Nodes=graph.Nodes.Add(site,call)}
    match Clef.Compiler.Baker.Recipes.KernelDeclarations.read changed plan.Site with
    | Result.Error _ -> ()
    | Result.Ok _ -> failwith "A new ordinary invocation retained a declaration-only external input contract."

[<Fact>]
let ``a kernel declaration whose ingress does not settle is reported at its site`` () =
    let checkedProgram = check "left * right" (fun authority -> authority.Replace("Inputs=[|\"int16\";\"int16\"|]", "Inputs=[|\"int16\"|]"))
    let reported =
        checkedProgram.Diagnostics |> List.filter (fun diagnostic ->
            diagnostic.Code = "CCS8403" && diagnostic.Message.StartsWith "Kernel ingress requires further settlement: ")
    let diagnostic = Assert.Single reported
    Assert.Contains("Kernel transport input order must correspond exactly to the Compute formals.", diagnostic.Message)
    Assert.Equal(
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error,
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic)
    let site = Assert.Single diagnostic.RelatedNodes
    match checkedProgram.Graph.Nodes[site].Kind with
    | SemanticKind.Binding(_, _, _, Some DeclRoot.KernelModule) -> ()
    | other -> failwithf "The ingress diagnostic names %A, not the kernel declaration." other
    Assert.DoesNotContain(checkedProgram.Graph.Edges, fun edge -> match edge.Role with EdgeRole.KernelIngress _ -> true | _ -> false)

[<Fact>]
let ``kernel compute stored in a demanded native callable record loses external only ingress`` () =
    // The unchanged kernel is a source-admitted control under the same selected
    // NPU authority. This probe adds a demanded ordinary use of its Compute;
    // it does not assume host program-image residence for kernel code.
    let baseline, plan = fixture "left * right"
    publish baseline |> ignore
    Assert.Contains(baseline.Edges, fun edge ->
        match edge.Role with
        | EdgeRole.KernelIngress ingress -> ingress.Site = plan.Site
        | _ -> false)

    let checkedProgram = checkWithUse "left * right" id """
module OrdinaryKernelUse
open KernelComputation
type Holder = { Entry: FnPtr<int -> int -> int> }
[<EntryPoint>]
let main _ =
    let holder: Holder = { Entry = FnPtr.ofFunction calculate }
    FnPtr.invoke holder.Entry 3 4
"""
    let graph = checkedProgram.Graph
    Assert.Contains(graph.DeclarationRoots, fun (_, role) -> role = DeclRoot.KernelModule)
    Assert.Contains(graph.DeclarationRoots, fun (_, role) -> role = DeclRoot.EntryPoint)
    let expected =
        "Kernel ingress requires further settlement: Kernel Compute used outside its declaration path requires a callable/transport instantiation contract."
    let reported = checkedProgram.Diagnostics |> List.filter (fun diagnostic -> diagnostic.Code = "CCS8403")
    let diagnostic = Assert.Single reported
    Assert.Equal(expected, diagnostic.Message)
    Assert.Equal(
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error,
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic)
    let site = Assert.Single diagnostic.RelatedNodes
    let declaration = graph.Nodes[site]
    match declaration.Kind with
    | SemanticKind.Binding("kernel", _, _, Some DeclRoot.KernelModule) -> ()
    | other -> failwithf "The Compute residence diagnostic is not located at its kernel declaration: %A" other
    Assert.Equal(declaration.Range, diagnostic.Range)
    Assert.DoesNotContain(graph.Edges, fun edge ->
        match edge.Role with EdgeRole.KernelIngress _ -> true | _ -> false)
    // The exact owner refusal above is required even if later domains also
    // report missing ingress; those secondary refusals cannot satisfy this test.
    match tryPublish graph with
    | Result.Error reason -> Assert.Contains("Source emission admission:", reason)
    | Result.Ok _ -> failwith "Kernel Compute reached publication through an ordinary native callable record without its joint transport contract."
