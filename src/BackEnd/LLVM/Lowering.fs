/// LLVM Lowering - MLIR dialect lowering to LLVM dialect
///
/// This module handles MLIR-to-LLVM IR conversion:
/// - Dialect lowering via mlir-opt (memref, scf, cf, index, func, arith → llvm)
/// - mlir-translate to LLVM IR
///
/// When Composer becomes self-hosted, this module gets replaced with
/// native MLIR dialect lowering.
module BackEnd.LLVM.Lowering

open System.IO

/// Lower MLIR to LLVM IR using mlir-opt and mlir-translate
let lowerToLLVMWithOwner owner (mlirPath: string) (llvmPath: string) (triple: string) (pointerBits: int option) : Result<unit, string> =
    // Set index width BEFORE converting memrefs/functions. A late LLVM
    // target triple cannot repair already materialized i64 descriptors.
    // The width is the declared core's Pointer dimension, never assumed.
    match pointerBits with
    | None ->
        Error (sprintf "PSG settlement (platform resolution) did not settle the Pointer width for LLVM lowering of target %s: the declared core has no Pointer dimension, so no index bitwidth can be selected" triple)
    | Some width ->
    try
        let isCortexM = triple.StartsWith("thumbv8m.main-") || triple.StartsWith("thumbv7em-")
        let isXtensa = triple.StartsWith("xtensa")
        if (isCortexM || isXtensa) && width <> 32 then failwith "This MCU target requires a declared 32-bit Pointer dimension."
        let source = File.ReadAllText mlirPath
        // The data layout strings are the target's own, obtained from
        // `opt -mtriple=<triple> -passes=no-op-module` on an empty module rather
        // than hand-written; the Xtensa one was read from the 22.1.8 build.
        let attributes =
            if isCortexM then
                sprintf " attributes {llvm.target_triple = \"%s\", llvm.data_layout = \"e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64\"} " triple
            elif isXtensa then
                sprintf " attributes {llvm.target_triple = \"%s\", llvm.data_layout = \"e-m:e-p:32:32-i8:8:32-i16:16:32-i64:64-n32\"} " triple
            else " "
        let targetedPath = Path.ChangeExtension(mlirPath, ".target.mlir")
        let brace = source.IndexOf('{')
        if brace < 0 then failwith "Expected an MLIR module."
        File.WriteAllText(targetedPath, source.Substring(0, brace).TrimEnd() + attributes + source.Substring(brace))
        let mlirPath = targetedPath
        let indexPass name = sprintf "%s{index-bitwidth=%d}" name width
        // Target realization uses stock dialect conversions. Callable and FFI
        // semantics must already be settled in the PSG and witnessed faithfully.
        // memref is converted before expand-strided-metadata. That pass's rewrite
        // driver also runs folders, and it folded the witnessed memref.load of a
        // one-byte constant global to its byte (#38), erasing a checked-text
        // literal's published source read; the earlier conversion preserved the
        // LLVM load in the checked-text diagnostic. Any
        // subview the partial conversion cannot lower stays behind for the
        // expansion, the second conversion lowers the expansion's output, and
        // reconcile-unrealized-casts closes the cast chains the two leave.
        let passes =
            [ indexPass "finalize-memref-to-llvm"; "expand-strided-metadata"; indexPass "finalize-memref-to-llvm"
              "convert-scf-to-cf"; "convert-cf-to-llvm"
              indexPass "convert-index-to-llvm"; indexPass "convert-func-to-llvm"
              indexPass "convert-arith-to-llvm"
              "reconcile-unrealized-casts"; "canonicalize" ]
        let pipeline = "builtin.module(" + String.concat "," passes + ")"
        let optimized = Composer.Hosting.Tool.runSynchronously owner (Composer.Hosting.ToolRequest.create "mlir-opt" ["--pass-pipeline=" + pipeline; mlirPath]) |> Result.defaultWith failwith
        if optimized.ExitCode <> 0 then
            Error (sprintf "mlir-opt failed: %s" optimized.StandardError)
        else
            let request = { Composer.Hosting.ToolRequest.create "mlir-translate" ["--mlir-to-llvmir"] with StandardInput = Some optimized.StandardOutput }
            let translated = Composer.Hosting.Tool.runSynchronously owner request |> Result.defaultWith failwith
            if translated.ExitCode <> 0 then
                Error (sprintf "mlir-translate failed: %s" translated.StandardError)
            else
                File.WriteAllText(llvmPath, translated.StandardOutput)
                Ok ()
    with ex ->
        Error (sprintf "MLIR lowering failed: %s" ex.Message)

let lowerToLLVM mlirPath llvmPath triple pointerBits =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> lowerToLLVMWithOwner owner mlirPath llvmPath triple pointerBits)

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Alex.Dialects.Core.Serialize
open Core.Types.Pipeline

/// The one selected-backend carrier recipe. The observer queries these same
/// target fields against the actual linked data layout; neither consumer owns
/// another source placement rule.
[<RequireQualifiedAccess>]
type ResourceField = Tag of int | BytePadding of int | OpaquePointer

type ResourceCarrier = { Fields: ResourceField list; PayloadIndex: int }

let internal resourceCarrier (model: ResourceConversionModel) =
    let before = model.PayloadOffset - model.TagBytes
    let after = model.OptionBytes - model.PayloadOffset - model.HandleBytes
    if model.TagBits <= 0 || model.TagBits % 8 <> 0 || model.TagBytes <> model.TagBits / 8
       || before < 0 || after < 0 then
        Error "the source resource placement has no exact selected-backend carrier"
    else
        Ok { Fields = [yield ResourceField.Tag model.TagBits
                       if before > 0 then yield ResourceField.BytePadding before
                       yield ResourceField.OpaquePointer
                       if after > 0 then yield ResourceField.BytePadding after]
             PayloadIndex = if before > 0 then 2 else 1 }

let private resourceCarrierType carrier =
    carrier.Fields |> List.map (function
        | ResourceField.Tag bits -> sprintf "i%d" bits
        | ResourceField.BytePadding bytes -> sprintf "!llvm.array<%d x i8>" bytes
        | ResourceField.OpaquePointer -> "!llvm.ptr")
    |> String.concat ", " |> sprintf "!llvm.struct<(%s)>"

/// This renderer receives the original witnessed source envelope. It consumes
/// the source's current conversion/cleanup models and never constructs them.
let private resourceRenderer (context: BackEndContext) (source: BackEndInput) =
    let refuse reason = invalidOp ("LLVM resource realization: " + reason)
    let catalog = source.Catalog |> Option.defaultWith (fun () -> refuse "the current source catalog is absent")
    let revision = Alex.Correspondence.graph catalog.Scope
    let boundary = revision.Emission.Boundary
    let evidence = boundary.ResourceEvidence |> Option.defaultWith (fun () -> refuse "the current independent source resource evidence is absent")
    if Set.ofList evidence.Accesses <> Set.ofSeq boundary.ResourceAccesses.Keys
       || evidence.Accesses.Length <> boundary.ResourceAccesses.Count then
        refuse "the issued resource access census differs from the current independent source evidence"
    let original = OperationStructure.flatten source.Operations
    let requireCitizen citizen =
        match revision.CurrentClaims.TryFind citizen, catalog.Proof with
        | Some current, Some proof when List.contains current revision.Obligations ->
            match proof.Source with
            | Some receipt when List.contains current receipt.Obligations -> current
            | _ -> refuse "a resource claim has no exact current source checker receipt"
        | _ -> refuse "a resource conversion or cleanup claim is absent from the current required proof inventory"
    let resourceDeclaration identity =
        match boundary.ResourceDeclarations.TryFind identity with
        | Some declaration when declaration.Identity = identity -> declaration
        | _ -> refuse "the original resource declaration is absent"
    let currentImport identity =
        boundary.Imports.TryFind identity |> Option.defaultWith (fun () -> refuse "the original resource import is absent")
    let acquisition site =
        match boundary.Calls.TryFind site with
        | Some call when call.Site = site && call.Entry.IsNone && call.ResultAdaptation.IsNone ->
            match call.Resource with
            | Some(BoundaryResourceUse.AcquireNullable resource) ->
                let declaration = resourceDeclaration resource.Declaration
                let imported = currentImport call.Import
                if imported.Binding <> declaration.Acquisition
                   || imported.Result <> Some(BoundaryScalar.ResourceHandle(resource.Declaration, true))
                   || call.Result <> imported.Result then
                    refuse "the acquisition differs from its original direct import and nullable result"
                let conversion =
                    match (requireCitizen resource.Conversion).Body with
                    | ObligationBody.ResourceConversion model -> model
                    | _ -> refuse "the conversion citizen has a different required proof body"
                let cleanup =
                    match (requireCitizen resource.Cleanup).Body with
                    | ObligationBody.ResourceCleanup model -> model
                    | _ -> refuse "the cleanup citizen has a different required proof body"
                if conversion.Acquisition <> site || conversion.Declaration <> resource.Declaration
                   || conversion.Import <> call.Import || conversion.OptionType <> declaration.ResultType
                   || conversion.HandleType <> declaration.HandleType || conversion.PointerBits <> declaration.PointerBits
                   || conversion.Core <> evidence.Core
                   || conversion.SelectedPointerBits <> conversion.PointerBits
                   || cleanup.Acquisition <> site || cleanup.Declaration <> resource.Declaration
                   || cleanup.Release <> declaration.Release || cleanup.Conversion <> resource.Conversion
                   || cleanup.ConversionModel <> conversion then
                    refuse "the current proof bodies differ from the exact acquisition, declaration or conversion arms"
                if source.PointerBits <> Ok conversion.SelectedPointerBits
                   || context.TargetPointerBits <> Some conversion.SelectedPointerBits then
                    refuse "the selected target differs from the source-proved resource pointer width"
                call, resource, declaration, imported, conversion, cleanup
            | _ -> refuse "the original call has no nullable acquisition account"
        | _ -> refuse "the original direct acquisition is absent"
    let layout site =
        let _, resource, declaration, _, model, _ = acquisition site
        let tagType =
            match SettledScalar.tryType resource.Tag with
            | Some(TInt(IntWidth bits) as ty) when bits = model.TagBits -> ty
            | _ -> refuse "the tag differs from its exact source discriminant carrier"
        let representation = Alex.CodeGeneration.TypeMapping.typeOfIdentity revision declaration.ResultType |> Result.defaultWith refuse
        match representation with
        | TResourceOption(ValueRepresentation.Union(cases, Some(offset, bytes, alignment))) when
            cases.Length = model.CaseCount && offset = model.PayloadOffset
            && bytes = model.OptionBytes && alignment = model.OptionAlignment
            && resource.NoneCase = model.NoneCase && resource.SomeCase = model.SomeCase
            && resource.NoneCase >= 0 && resource.SomeCase >= 0
            && resource.NoneCase < cases.Length && resource.SomeCase < cases.Length ->
            let _, nonePayload = cases[resource.NoneCase]
            let _, somePayload = cases[resource.SomeCase]
            match nonePayload, somePayload with
            | [], [ValueRepresentation.Scalar(SettledSlot.CHandle(handleType, bits, handleAlignment))] when
                handleType = declaration.HandleType && bits = model.PointerBits
                && bits > 0 && bits % 8 = 0 && model.HandleBytes = bits / 8
                && handleAlignment = model.HandleAlignment && handleAlignment > 0
                && model.TagBits > 0 && model.TagBits % 8 = 0 && model.TagBytes = model.TagBits / 8
                && offset >= model.TagBytes && offset % handleAlignment = 0
                && bytes >= offset + model.HandleBytes && alignment > 0 ->
                let carrier = resourceCarrier model |> Result.defaultWith refuse
                representation, resourceCarrierType carrier, tagType, carrier.PayloadIndex, model
            | _ -> refuse "the opaque payload differs from its original source placement or handle carrier"
        | _ -> refuse "the resource Option differs from its exact source union placement"
    let access site kind (sourceValue: Val) =
        let row =
            boundary.ResourceAccesses.TryFind site
            |> Option.defaultWith (fun () -> refuse "an original resource read has no current access account")
        BoundaryAbi.resourceAccessAt boundary site row.Source kind |> Result.defaultWith refuse |> ignore
        let _, _, declaration, _, _, cleanup = acquisition row.Acquisition
        if Ok sourceValue.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision row.Source then
            refuse "the resource read operand differs from its exact source subject representation"
        row, declaration, cleanup
    let valueName (value: Val) = ssaToString value.SSA
    fun operation ->
        if not (List.contains operation original) then
            refuse "resource intent differs from its original witnessed operation"
        match operation with
        | ResourceImport imported ->
            if currentImport imported.Identity <> imported then
                refuse "the deferred import differs from the complete current source import inventory"
            let ids =
                (List.map snd imported.Parameters @ Option.toList imported.Result)
                |> List.choose (function BoundaryScalar.ResourceHandle(identity, _) -> Some identity | _ -> None)
                |> List.distinct
            let declaration =
                match ids with
                | [identity] -> resourceDeclaration identity
                | _ -> refuse "a resource import has no unique original resource declaration"
            let parameter scalar =
                match scalar with
                | BoundaryScalar.ResourceHandle(identity, false) when identity = declaration.Identity -> "!llvm.ptr"
                | BoundaryScalar.Integer _ | BoundaryScalar.Boolean -> BoundaryAbi.scalarType scalar |> Result.bind (typeToString source.PointerBits) |> Result.defaultWith refuse
                | _ -> refuse "the resource import has an unsupported native parameter"
            let result =
                match imported.Result with
                | Some(BoundaryScalar.ResourceHandle(identity, true)) when
                    identity = declaration.Identity && imported.Binding = declaration.Acquisition -> "!llvm.ptr"
                | None when imported.Binding = declaration.Release -> "()"
                | Some(BoundaryScalar.Integer(32, true)) when imported.Binding = declaration.Release -> "i32"
                | _ -> refuse "the resource import differs from the acquisition/release ABI"
            sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol)
                (imported.Parameters |> List.map (snd >> parameter) |> String.concat ", ") result
        | ResourceCall(site, arguments, result) ->
            let call = boundary.Calls.TryFind site |> Option.defaultWith (fun () -> refuse "the current resource call is absent")
            if call.Entry.IsSome || call.Arguments.Length <> arguments.Length then
                refuse "resource calls require their original direct ordered actual vector"
            List.zip call.Arguments arguments |> List.iter (fun (operand, value) ->
                let expected =
                    match operand.Abi with
                    | BoundaryScalar.ResourceHandle _ -> Alex.CodeGeneration.TypeMapping.valueTypeAt revision operand.Actual
                    | scalar -> BoundaryAbi.scalarType scalar
                if Ok value.Type <> expected then refuse "a resource actual differs from its source carrier")
            match call.Resource, result with
            | Some(BoundaryResourceUse.AcquireNullable _), Some result ->
                let _, _, _, imported, _, _ = acquisition site
                let representation, targetType, tagType, payloadIndex, model = layout site
                if result.Type <> representation then refuse "the converted result differs from its source Option carrier"
                let arm nonnull =
                    match model.Arms |> List.filter (fun arm -> arm.NativeNonNull = nonnull) with
                    | [arm] -> arm
                    | _ -> refuse "the source conversion lacks its exact native alternatives"
                let none = arm false
                let some = arm true
                if none.CaseOrdinal <> model.NoneCase || none.PayloadOrigin.IsSome
                   || some.CaseOrdinal <> model.SomeCase || some.PayloadOrigin <> Some site then
                    refuse "the actual native alternatives differ from the source conversion arms"
                let prefix = sprintf "%%__clef_resource_%d" (NodeId.value site)
                let tag = typeToString source.PointerBits tagType |> Result.defaultWith refuse
                let nativeArguments = arguments |> List.map valueName |> String.concat ", "
                let argumentTypes = arguments |> List.map (fun value -> typeToString source.PointerBits value.Type |> Result.defaultWith refuse) |> String.concat ", "
                String.concat "\n" [
                    sprintf "%s_native = llvm.call @%s(%s) : (%s) -> !llvm.ptr" prefix (symbolName imported.Symbol) nativeArguments argumentTypes
                    sprintf "%s_null = llvm.mlir.zero : !llvm.ptr" prefix
                    sprintf "%s_nonnull = llvm.icmp \"ne\" %s_native, %s_null : !llvm.ptr" prefix prefix prefix
                    sprintf "%s_none = arith.constant %d : %s" prefix none.CaseOrdinal tag
                    sprintf "%s_some = arith.constant %d : %s" prefix some.CaseOrdinal tag
                    sprintf "%s_tag = arith.select %s_nonnull, %s_some, %s_none : %s" prefix prefix prefix prefix tag
                    sprintf "%s_aggregate = llvm.mlir.undef : %s" prefix targetType
                    sprintf "%s_tagged = llvm.insertvalue %s_tag, %s_aggregate[0] : %s" prefix prefix prefix targetType
                    sprintf "%s = llvm.insertvalue %s_native, %s_tagged[%d] : %s" (valueName result) prefix prefix payloadIndex targetType ]
            | Some(BoundaryResourceUse.ReleaseOwned release), releaseResult ->
                let _, _, declaration, _, _, cleanup = acquisition release.Acquisition
                let imported = currentImport call.Import
                let validResult =
                    match releaseResult, imported.Result with
                    | None, None -> call.Result.IsNone && call.ResultAdaptation.IsNone
                    | Some raw, Some(BoundaryScalar.Integer(32, true)) ->
                        call.Result = imported.Result && raw.Type = TInt(IntWidth 32)
                    | _ -> false
                match call.Arguments, arguments with
                | [operand], [value] when
                    release.Declaration = declaration.Identity && imported.Binding = declaration.Release
                    && validResult
                    && operand.Abi = BoundaryScalar.ResourceHandle(declaration.Identity, false)
                    && operand.Adaptation.IsNone ->
                    let kind =
                        match boundary.ResourceAccesses.TryFind operand.Actual with
                        | Some row when row.Kind = BoundaryResourceAccessKind.OptionPayload -> row.Kind
                        | _ -> BoundaryResourceAccessKind.ImmutableAlias
                    let row, _, _ = access operand.Actual kind value
                    if row.Acquisition <> release.Acquisition || row.Cleanup <> release.Cleanup
                       || not (cleanup.Points |> List.exists (fun point ->
                           point.Site = site && point.Port = EvaluationPort.Exit
                           && point.Event = Some(ResourceFlowEvent.Release(operand.Actual, declaration.Release)))) then
                        refuse "the release differs from its current completed event and handle lineage"
                    match releaseResult with
                    | None ->
                        sprintf "llvm.call @%s(%s) : (!llvm.ptr) -> ()" (symbolName imported.Symbol) (valueName value)
                    | Some raw ->
                        sprintf "%s = llvm.call @%s(%s) : (!llvm.ptr) -> i32" (valueName raw) (symbolName imported.Symbol) (valueName value)
                | _ -> refuse "the release lacks its exact unary nonnull handle actual"
            | _ -> refuse "the call has no exact resource conversion/release result account"
        | ResourceOptionTag(site, sourceValue, None) ->
            let row, _, _ = access site BoundaryResourceAccessKind.OptionTag sourceValue
            let representation, _, _, _, _ = layout row.Acquisition
            if sourceValue.Type <> representation then refuse "the selected match has a different original Option carrier"
            match revision.Nodes.TryFind site with
            | Some { Kind = SemanticKind.CaseElimination(_, [_]) } ->
                sprintf "// source-selected resource match %d" (NodeId.value site)
            | _ -> refuse "an unused tag result requires the original source-selected singleton match"
        | ResourceOptionTag(site, sourceValue, Some result) ->
            let row, _, _ = access site BoundaryResourceAccessKind.OptionTag sourceValue
            let representation, targetType, tagType, _, _ = layout row.Acquisition
            if sourceValue.Type <> representation || result.Type <> tagType then
                refuse "the resource discriminant differs from its current source carrier"
            sprintf "%s = llvm.extractvalue %s[0] : %s" (valueName result) (valueName sourceValue) targetType
        | ResourceOptionPayload(site, sourceValue, result) ->
            let row, _, _ = access site BoundaryResourceAccessKind.OptionPayload sourceValue
            let representation, targetType, _, payloadIndex, model = layout row.Acquisition
            if sourceValue.Type <> representation || Ok result.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision site then
                refuse "the resource payload differs from its current source carrier"
            if row.Selection.IsEmpty || not (row.Selection |> List.exists (fun selection -> selection.CaseOrdinal = Some model.SomeCase)) then
                refuse "the opaque payload lacks its actual source nonnull case selection"
            sprintf "%s = llvm.extractvalue %s[%d] : %s" (valueName result) (valueName sourceValue) payloadIndex targetType
        | ResourceAlias(site, sourceValue) ->
            let row, _, _ = access site BoundaryResourceAccessKind.ImmutableAlias sourceValue
            if Ok sourceValue.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision site then
                refuse "the immutable alias changes its original resource representation"
            sprintf "// exact immutable resource alias %d from %d" (NodeId.value site) (NodeId.value row.Source)
        | _ -> refuse "an unsupported operation requested resource realization"

let internal renderResourceOperation (context: BackEndContext) (source: BackEndInput) operation =
    resourceRenderer context source operation

let private extractBufferPointerLines (prefix: string) (bufferSSA: SSA) =
    [ sprintf "%s_base, %s_offset, %s_size, %s_stride = memref.extract_strided_metadata %s : memref<?xi8> -> memref<i8>, index, index, index"
          prefix prefix prefix prefix (ssaToString bufferSSA)
      sprintf "%s_base_address = memref.extract_aligned_pointer_as_index %s_base : memref<i8> -> index" prefix prefix
      sprintf "%s_address = arith.addi %s_base_address, %s_offset : index" prefix prefix prefix
      sprintf "%s_bits = arith.index_castui %s_address : index to i64" prefix prefix
      sprintf "%s_pointer = llvm.inttoptr %s_bits : i64 to !llvm.ptr" prefix prefix ]

let private convertOptionalEntrySlots
    (refusePrefix: string)
    (pointerBits: Result<int, string>)
    (revision: Revision)
    (original: MLIROp list)
    (call: BoundaryCall)
    (arguments: Val list)
    (slots: OptionalEntrySlot list) =
    let refuse reason = invalidOp (refusePrefix + reason)
    let expectedSlots =
        call.Arguments |> List.mapi (fun ordinal operand ->
            operand.OptionalEntry |> Option.map (fun choice ->
                match choice with
                | BoundaryOptionalEntryChoice.Direct selected ->
                    match selected.CaseOrdinal with
                    | 0 ->
                        let selected, _, model, _ = BoundaryAbi.optionalEntryAbsenceConversionAt revision call ordinal operand |> Result.defaultWith refuse
                        ordinal, Choice1Of2(selected, Choice2Of2 model)
                    | _ ->
                        let selected, _, model = BoundaryAbi.optionalEntryConversionAt revision call ordinal operand |> Result.defaultWith refuse
                        ordinal, Choice1Of2(selected, Choice1Of2 model)
                | BoundaryOptionalEntryChoice.Conditional _ ->
                    let selection, tagProjection, selectedRow, whenTrueIsSome, (presentSelected, _, presentModel), (absentSelected, _, _, _) =
                        BoundaryAbi.optionalEntryConditionalAt revision call ordinal operand |> Result.defaultWith refuse
                    ordinal, Choice2Of2(selection, tagProjection, selectedRow, whenTrueIsSome, presentSelected, presentModel, absentSelected))) |> List.choose id
    if List.map fst expectedSlots <> List.map _.Ordinal slots then
        refuse "the optional slot inventory differs from the exact original receiver ordinals"
    List.zip expectedSlots slots |> List.map (fun ((ordinal, plan), slot) ->
        let operand = call.Arguments[ordinal]
        let originalValue = arguments[ordinal]
        if slot.Ordinal <> ordinal
           || operand.Adaptation.IsSome
           || Ok originalValue.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision operand.Actual then
            refuse "the optional slot changed its exact case, citizen, Option operand or canonical closed code"
        let name = sprintf "%%__clef_optional_%d_%d" (NodeId.value call.Site) ordinal
        let text =
            match plan, slot.Choice with
            | Choice1Of2(selected, model), OptionalEntrySlotChoice.Direct arm ->
                if arm.CaseOrdinal <> selected.CaseOrdinal || arm.Claim <> selected.Obligation then
                    refuse "the optional slot changed its exact case, citizen, Option operand or canonical closed code"
                match model, arm.CaseOrdinal, arm.Code with
                | Choice1Of2 model, 1, Some code ->
                    let _, symbol, signature =
                        Alex.Patterns.FunctionPointerPatterns.closedFunctionAddress revision model.Formation |> Result.defaultWith refuse
                    let constants = original |> List.choose (function
                        | MLIROp.FuncOp(FuncConstant(ssa, target, ty)) when
                            ssa = code.SSA && target = symbol && ty = signature -> Some ssa
                        | _ -> None)
                    if code.Type <> signature || constants.Length <> 1 then
                        refuse "the optional slot changed its canonical closed code"
                    sprintf "%s = builtin.unrealized_conversion_cast %s : %s to !llvm.ptr"
                        name (ssaToString code.SSA) (typeToString pointerBits signature |> Result.defaultWith refuse)
                | Choice2Of2 _, 0, None -> sprintf "%s = llvm.mlir.zero : !llvm.ptr" name
                | _ -> refuse "the optional slot code presence differs from its exact case and source-plan body"
            | Choice2Of2(selection, tagProjection, selectedRow, whenTrueIsSome, presentSelected, presentModel, absentSelected),
              OptionalEntrySlotChoice.Conditional(actualSelection, tag, whenTrue, whenFalse) ->
                let expectedTagType = Alex.CodeGeneration.TypeMapping.valueTypeAt revision tagProjection |> Result.defaultWith refuse
                if actualSelection <> selection
                   || tag.Type <> expectedTagType
                   || (match tag.Type with TInt(IntWidth _) -> false | _ -> true) then
                    refuse "the conditional optional slot changed its exact selection or tag carrier"
                let presentArm, absentArm =
                    if whenTrueIsSome then whenTrue, whenFalse
                    else whenFalse, whenTrue
                if presentArm.CaseOrdinal <> 1 || presentArm.Claim <> presentSelected.Obligation
                   || absentArm.CaseOrdinal <> 0 || absentArm.Claim <> absentSelected.Obligation then
                    refuse "the optional slot changed its exact case, citizen, Option operand or canonical closed code"
                match presentArm.Code, absentArm.Code with
                | Some code, None ->
                    let _, symbol, signature =
                        Alex.Patterns.FunctionPointerPatterns.closedFunctionAddress revision presentModel.Formation |> Result.defaultWith refuse
                    let expectedCode =
                        { SSA = Alex.Traversal.Values.aggregateComponent call.Site selectedRow.Slot ordinal 14
                          Type = signature }
                    let constants = original |> List.choose (function
                        | MLIROp.FuncOp(FuncConstant(ssa, target, ty)) when
                            ssa = code.SSA && target = symbol && ty = signature -> Some ssa
                        | _ -> None)
                    if code <> expectedCode || constants.Length <> 1 then
                        refuse "the optional slot changed its canonical closed code"
                    let tagTy = typeToString pointerBits tag.Type |> Result.defaultWith refuse
                    String.concat "\n" [
                        sprintf "%s_code = builtin.unrealized_conversion_cast %s : %s to !llvm.ptr"
                            name (ssaToString code.SSA) (typeToString pointerBits signature |> Result.defaultWith refuse)
                        sprintf "%s_null = llvm.mlir.zero : !llvm.ptr" name
                        sprintf "%s_some = arith.constant 1 : %s" name tagTy
                        sprintf "%s_cond = arith.cmpi eq, %s, %s_some : %s" name (ssaToString tag.SSA) name tagTy
                        sprintf "%s = llvm.select %s_cond, %s_code, %s_null : i1, !llvm.ptr" name name name name
                    ]
                | _ -> refuse "the optional slot code presence differs from its exact case and source-plan body"
            | _ -> refuse "the optional slot choice differs from its published source account"
        ordinal, name, text)

/// Realize the source-selected code or absence. The Option actual and per-use
/// citizen remain explicit in the original neutral operation.
let internal optionalEntryRenderer (context: BackEndContext) (source: BackEndInput) operation =
    let refuse reason = invalidOp ("LLVM optional entry realization: " + reason)
    let catalog = source.Catalog |> Option.defaultWith (fun () -> refuse "the current source catalog is absent")
    let revision = Alex.Correspondence.graph catalog.Scope
    let boundary = revision.Emission.Boundary
    let original = OperationStructure.flatten source.Operations
    if not (List.contains operation original) then refuse "the intent differs from its original witnessed operation"
    if source.PointerBits <> Ok 64 || context.TargetPointerBits <> Some 64 then
        refuse "the source-declared and selected pointer dimensions are not the admitted 64-bit profile"
    let currentImport identity =
        boundary.Imports.TryFind identity |> Option.defaultWith (fun () -> refuse "the current receiving import is absent")
    let nativeType = function
        | BoundaryScalar.Entry _ -> "!llvm.ptr"
        | scalar -> BoundaryAbi.scalarType scalar |> Result.bind (typeToString source.PointerBits) |> Result.defaultWith refuse
    let parameters (imported: BoundaryImport) = imported.Parameters |> List.map (snd >> nativeType) |> String.concat ", "
    let results (imported: BoundaryImport) =
        imported.Result |> Option.map nativeType |> Option.defaultValue "()"
    match operation with
    | MLIROp.FuncOp(BoundaryFuncDecl(imported, actualParameters, actualResults)) ->
        if currentImport imported.Identity <> imported || imported.CallingConvention <> "CDecl"
           || Ok actualParameters <> BoundaryAbi.parametersIn boundary imported
           || Ok actualResults <> BoundaryAbi.results imported then
            refuse "the declaration differs from its complete current source signature"
        let calls = boundary.Calls.Values |> Seq.filter (fun call -> call.Import = imported.Identity) |> Seq.toList
        if calls.IsEmpty || (calls |> List.exists (fun call ->
            not (call.Arguments |> List.exists (fun argument -> argument.OptionalEntry.IsSome)))) then
            refuse "the receiving import mixes optional and ordinary call pathways"
        sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) (parameters imported) (results imported)
    | OptionalEntryCall(site, arguments, slots, actualResults) ->
        let call = boundary.Calls.TryFind site |> Option.defaultWith (fun () -> refuse "the current source call is absent")
        let imported = currentImport call.Import
        if call.Entry.IsSome || call.Resource.IsSome || call.Result <> imported.Result
           || imported.CallingConvention <> "CDecl" || arguments.Length <> call.Arguments.Length
           || (call.Arguments |> List.map (fun operand -> operand.Formal, operand.Abi)) <> imported.Parameters
           || Ok (actualResults |> List.map _.Type) <> BoundaryAbi.results imported then
            refuse "the direct call differs from its original full ordered signature"
        if call.Arguments |> List.exists (fun operand ->
            operand.OptionalEntry.IsNone && match operand.Abi with BoundaryScalar.Entry _ -> true | _ -> false) then
            refuse "the first optional entry profile does not mix optional and plain callback operands"
        if slots.IsEmpty then
            refuse "the optional slot inventory differs from the exact original receiver ordinals"
        let converted = convertOptionalEntrySlots "LLVM optional entry realization: " source.PointerBits revision original call arguments slots
        call.Arguments |> List.mapi (fun ordinal operand -> ordinal, operand)
        |> List.iter (fun (ordinal, operand) ->
            if operand.OptionalEntry.IsNone && Ok arguments[ordinal].Type <> BoundaryAbi.scalarTypeIn boundary operand.Abi then
                refuse "an ordinary operand changed its published native carrier")
        let actualArguments = arguments |> List.mapi (fun ordinal value ->
            converted |> List.tryPick (fun (position, name, _) -> if position = ordinal then Some name else None)
            |> Option.defaultValue (ssaToString value.SSA)) |> String.concat ", "
        let assignment =
            match actualResults with
            | [] -> ""
            | [value] -> ssaToString value.SSA + " = "
            | _ -> refuse "the optional call has more than one native result"
        String.concat "\n" ((converted |> List.map (fun (_, _, text) -> text)) @
            [sprintf "%sllvm.call @%s(%s) : (%s) -> %s" assignment (symbolName imported.Symbol)
                actualArguments (parameters imported) (results imported)])
    | _ -> refuse "an unsupported operation requested optional entry realization"

/// Realize the exact source-issued mutable borrow, retaining the caller's
/// descriptor offset and actual count. Pointer spelling stays in this backend.
let private writableRenderer (context: BackEndContext) (source: BackEndInput) operation =
    let refuse reason = invalidOp ("LLVM writable boundary realization: " + reason)
    let catalog = source.Catalog |> Option.defaultWith (fun () -> refuse "the current source catalog is absent")
    let revision = Alex.Correspondence.graph catalog.Scope
    let boundary = revision.Emission.Boundary
    if source.PointerBits <> Ok 64 || context.TargetPointerBits <> Some 64 then
        refuse "the first writable profile requires the source-declared and selected 64-bit pointer dimension"
    let signature (imported: BoundaryImport) =
        BoundaryAdmission.writableSignature imported
        |> Option.defaultWith (fun () -> refuse "the writable profile requires byte buffer/count or signed-32 scalar/buffer/count with its declared result")
    let nativeParameters (imported: BoundaryImport) =
        imported.Parameters |> List.map (function
            | _, BoundaryScalar.WritableBytes _ -> "!llvm.ptr"
            | _, BoundaryScalar.Integer(bits, _) -> sprintf "i%d" bits
            | _ -> refuse "the admitted writable signature contains an unrealized native parameter")
        |> String.concat ", "
    let currentImport identity =
        boundary.Imports.TryFind identity |> Option.defaultWith (fun () -> refuse "the exact source import is absent")
    match operation with
    | MLIROp.FuncOp(BoundaryFuncDecl(imported, parameters, results)) ->
        let current = currentImport imported.Identity
        if current <> imported || Ok parameters <> BoundaryAbi.parametersIn boundary imported || Ok results <> BoundaryAbi.results imported then
            refuse "the writable declaration differs from its original neutral signature"
        signature imported |> ignore
        let resultType = if imported.Result.IsNone then "()" else "i64"
        sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) (nativeParameters imported) resultType
    | WritableBufferCall(site, arguments, result) ->
        let call = boundary.Calls.TryFind site |> Option.defaultWith (fun () -> refuse "the exact source call is absent")
        let imported = currentImport call.Import
        let declaration, bufferOrdinal, countOrdinal = signature imported
        let borrow = boundary.WritableBufferUses.TryFind(site, bufferOrdinal) |> Option.defaultWith (fun () -> refuse "the exact source buffer use is absent")
        if call.Site <> site || call.Entry.IsSome || call.Resource.IsSome || call.Result <> imported.Result
           || (call.Result.IsNone && call.ResultAdaptation.IsSome)
           || Ok (result |> Option.toList |> List.map (fun (value: Val) -> value.Type)) <> BoundaryAbi.results imported
           || borrow.Call <> site || borrow.Declaration <> declaration || borrow.Parameter <> bufferOrdinal || borrow.CountParameter <> countOrdinal
           || (call.Arguments |> List.map (fun argument -> argument.Formal, argument.Abi)) <> imported.Parameters
           || arguments.Length <> call.Arguments.Length || Ok (List.map (fun (value: Val) -> value.Type) arguments) <> BoundaryAbi.parametersIn boundary imported then
            refuse "the direct invocation differs from its original ordered byte buffer/count account"
        match List.tryItem bufferOrdinal call.Arguments, List.tryItem countOrdinal call.Arguments,
              List.tryItem bufferOrdinal arguments with
        | Some buffer, Some count, Some bufferValue when
            buffer.Actual = borrow.Buffer && count.Actual = borrow.Count && buffer.Adaptation.IsNone ->
            let prefix = sprintf "%%__clef_writable_%d" (NodeId.value site)
            let resultPrefix = result |> Option.map (fun value -> ssaToString value.SSA + " = ") |> Option.defaultValue ""
            let resultType = if result.IsNone then "()" else "i64"
            let nativeArguments =
                arguments
                |> List.mapi (fun ordinal value ->
                    if ordinal = bufferOrdinal then prefix + "_pointer" else ssaToString value.SSA)
                |> String.concat ", "
            String.concat "\n" (
                extractBufferPointerLines prefix bufferValue.SSA
                @ [ sprintf "%sllvm.call @%s(%s) : (%s) -> %s"
                        resultPrefix (symbolName imported.Symbol) nativeArguments (nativeParameters imported) resultType ])
        | _ -> refuse "the buffer/count actuals differ from their exact current source incidence"
    | _ -> refuse "an unsupported operation requested writable boundary realization"

/// Realize source-published read-only byte crossings, buffer absence options,
/// borrowed result views, and mixed boundary buffer calls.
let internal boundaryBufferRenderer (context: BackEndContext) (source: BackEndInput) operation =
    let refuse reason = invalidOp ("LLVM boundary buffer realization: " + reason)
    let catalog = source.Catalog |> Option.defaultWith (fun () -> refuse "the current source catalog is absent")
    let revision = Alex.Correspondence.graph catalog.Scope
    let boundary = revision.Emission.Boundary
    let original = OperationStructure.flatten source.Operations
    if not (List.contains operation original) then refuse "the intent differs from its original witnessed operation"
    if source.PointerBits <> Ok 64 || context.TargetPointerBits <> Some 64 then
        refuse "the source-declared and selected pointer dimensions are not the admitted 64-bit profile"
    let currentImport identity =
        boundary.Imports.TryFind identity |> Option.defaultWith (fun () -> refuse "the current source import is absent")
    let nativeType = function
        | BoundaryScalar.ReadOnlyBytes _
        | BoundaryScalar.WritableBytes _
        | BoundaryScalar.BorrowedBytes _
        | BoundaryScalar.Entry _
        | BoundaryScalar.ResourceHandle _ -> "!llvm.ptr"
        | scalar -> BoundaryAbi.scalarType scalar |> Result.bind (typeToString source.PointerBits) |> Result.defaultWith refuse
    let parameters (imported: BoundaryImport) = imported.Parameters |> List.map (snd >> nativeType) |> String.concat ", "
    let results (imported: BoundaryImport) =
        imported.Result |> Option.map nativeType |> Option.defaultValue "()"
    let rec callbackTypeToString (ty: MLIRType) =
        match ty with
        | TOpaqueHandle _ -> "!llvm.ptr"
        | TFunc(paramTypes, resultTypes) ->
            let pStr = paramTypes |> List.map callbackTypeToString |> String.concat ", "
            let rStr =
                match resultTypes with
                | [] -> "()"
                | [single] -> callbackTypeToString single
                | many -> sprintf "(%s)" (many |> List.map callbackTypeToString |> String.concat ", ")
            sprintf "(%s) -> %s" pStr rStr
        | other -> typeToString source.PointerBits other |> Result.defaultWith refuse
    let isBoundaryBufferDeclaration (imported: BoundaryImport) =
        let isBorrowedResourceDeclaration =
            BoundaryAbi.importCarriesResourceHandle boundary imported
            && not (
                boundary.ResourceDeclarations.Values
                |> Seq.exists (fun decl -> decl.Acquisition = imported.Binding || decl.Release = imported.Binding))
        isBorrowedResourceDeclaration
        || (imported.Parameters |> List.exists (function _, BoundaryScalar.ReadOnlyBytes _ -> true | _ -> false))
        || (imported.Result |> Option.exists (function BoundaryScalar.BorrowedBytes _ -> true | _ -> false))
        || (boundary.Calls.Values |> Seq.exists (fun call ->
            call.Import = imported.Identity
            && ((call.Arguments |> List.exists (fun operand ->
                    operand.BufferAbsence.IsSome
                    || (match operand.Abi with BoundaryScalar.ReadOnlyBytes _ -> true | _ -> false)))
                || (call.Result |> Option.exists (function BoundaryScalar.BorrowedBytes _ -> true | _ -> false))
                || ((call.Arguments |> List.exists (fun operand -> match operand.Abi with BoundaryScalar.WritableBytes _ -> true | _ -> false))
                    && (call.Arguments |> List.exists (fun operand -> operand.OptionalEntry.IsSome))))))
    let validateBorrowedHandle (imported: BoundaryImport) (formal: NodeId) (decl: NodeId) (nullable: bool) =
        match boundary.ResourceDeclarations.TryFind decl with
        | Some res when res.Identity = decl && res.PointerBits = 64 -> ()
        | _ ->
            if decl <> formal || (BoundaryAbi.borrowedCHandleRepAt revision imported decl nullable).IsNone then
                refuse "a borrowed resource handle parameter lacks its source declaration or settled handle representation"
    match operation with
    | MLIROp.FuncOp(BoundaryFuncDecl(imported, actualParameters, actualResults)) ->
        if currentImport imported.Identity <> imported || imported.CallingConvention <> "CDecl"
           || not (isBoundaryBufferDeclaration imported) then
            refuse "the declaration differs from its complete current source signature"
        BoundaryAbi.validateImportCarriersIn boundary imported |> Result.defaultWith refuse
        if Ok actualParameters <> BoundaryAbi.parametersIn boundary imported
           || Ok actualResults <> BoundaryAbi.resultsIn boundary imported then
            refuse "the declaration differs from its complete current source signature"
        sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) (parameters imported) (results imported)
    | ResourceImport imported ->
        if currentImport imported.Identity <> imported || imported.CallingConvention <> "CDecl"
           || not (isBoundaryBufferDeclaration imported) then
            refuse "the declaration differs from its complete current source signature"
        BoundaryAbi.validateImportCarriersIn boundary imported |> Result.defaultWith refuse
        imported.Parameters |> List.iter (fun (formal, scalar) ->
            match scalar with
            | BoundaryScalar.ResourceHandle(decl, nullable) -> validateBorrowedHandle imported formal decl nullable
            | _ -> ())
        sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) (parameters imported) (results imported)
    | BoundaryBufferCall(site, arguments, optionalEntries, bufferAbsences, actualResults) ->
        let call = boundary.Calls.TryFind site |> Option.defaultWith (fun () -> refuse "the current source call is absent")
        let imported = currentImport call.Import
        if call.Site <> site || call.Entry.IsSome || call.Resource.IsSome || call.Result <> imported.Result
           || imported.CallingConvention <> "CDecl" || arguments.Length <> call.Arguments.Length
           || (call.Arguments |> List.map (fun operand -> operand.Formal, operand.Abi)) <> imported.Parameters then
            refuse "the direct call differs from its original full ordered signature"
        let convertedOptional =
            convertOptionalEntrySlots "LLVM boundary buffer realization: " source.PointerBits revision original call arguments optionalEntries
        let expectedAbsences =
            call.Arguments |> List.mapi (fun ordinal operand ->
                operand.BufferAbsence |> Option.map (fun choice ->
                    match choice with
                    | BoundaryBufferAbsenceChoice.Direct _ ->
                        let selected = BoundaryAbi.bufferAbsenceConversionAt revision call ordinal operand |> Result.defaultWith refuse
                        ordinal, Choice1Of2 selected
                    | BoundaryBufferAbsenceChoice.Conditional _ ->
                        let selection, tagProjection, selectedRow, whenTrueIsSome, presentSelected, absentSelected =
                            BoundaryAbi.bufferAbsenceConditionalAt revision call ordinal operand |> Result.defaultWith refuse
                        ordinal, Choice2Of2(selection, tagProjection, selectedRow, whenTrueIsSome, presentSelected, absentSelected))) |> List.choose id
        if List.map fst expectedAbsences <> List.map _.BufferOrdinal bufferAbsences then
            refuse "the buffer absence slot inventory differs from the exact original receiver ordinals"
        let validateReadOnlyCrossing ordinal (operand: BoundaryOperand) =
            match operand.Abi with
            | BoundaryScalar.ReadOnlyBytes _ ->
                let roDecl, row = BoundaryAbi.readOnlyBufferUseAt revision call ordinal operand |> Result.defaultWith refuse
                match row.Crossing with
                | BoundaryReadOnlyBufferCrossing.ExplicitZeroCopy(_, countNode, _, _) ->
                    let countOk =
                        roDecl.CountFormal
                        |> Option.bind (fun cf -> roDecl.Formals |> List.tryFindIndex ((=) cf))
                        |> Option.bind (fun fi -> List.tryItem fi call.Arguments)
                        |> Option.exists (fun arg -> arg.Actual = countNode)
                    if not countOk then refuse "the explicit zero-copy read-only buffer count actual differs from its source account"
                | BoundaryReadOnlyBufferCrossing.StaticImageNulBorrowed(poolEntry, staticOrigin, byteLength, _) ->
                    let poolOk =
                        match revision.StaticStringPool with
                        | Some pool ->
                            match pool.Entries |> List.tryItem poolEntry with
                            | Some entry ->
                                List.contains staticOrigin entry.NodeIds
                                && entry.Offset >= 0 && entry.Length >= 0
                                && entry.StorageLength >= entry.Length + 1
                                && bigint entry.Length = byteLength
                            | None -> false
                        | None -> false
                    if not poolOk then refuse "the static-image NUL-borrowed read-only buffer differs from its static string pool entry"
                | BoundaryReadOnlyBufferCrossing.CallScopedNulStaged(stagingBuffer, capacity, byteLength, _) ->
                    if byteLength < 0I || bigint capacity <> byteLength + 1I || stagingBuffer = row.Buffer then
                        refuse "the call-scoped NUL-staged read-only buffer differs from its staging capacity or source buffer"
            | _ -> ()
        let convertedAbsences =
            List.zip expectedAbsences bufferAbsences |> List.map (fun ((ordinal, plan), slot) ->
                let operand = call.Arguments[ordinal]
                let originalValue = arguments[ordinal]
                if slot.BufferOrdinal <> ordinal
                   || operand.Adaptation.IsSome
                   || Ok originalValue.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision operand.Actual then
                    refuse "the buffer absence slot changed its exact case, citizen, Option operand or payload buffer"
                let prefix = sprintf "%%__clef_absence_%d_%d" (NodeId.value site) ordinal
                match plan, slot.Plan with
                | Choice1Of2 selected, BufferAbsenceSlotChoice.Direct arm ->
                    if arm.CaseOrdinal <> selected.CaseOrdinal || arm.Claim <> selected.Obligation then
                        refuse "the buffer absence slot changed its exact case, citizen, Option operand or payload buffer"
                    match arm.CaseOrdinal, arm.Buffer, selected.Payload with
                    | 0, None, None ->
                        ordinal, prefix, sprintf "%s = llvm.mlir.zero : !llvm.ptr" prefix
                    | 1, Some bufVal, Some payloadId when
                        bufVal.Type = TMemRef(TInt(IntWidth 8))
                        && Ok bufVal.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt revision payloadId ->
                        validateReadOnlyCrossing ordinal operand
                        ordinal, prefix + "_pointer", String.concat "\n" (extractBufferPointerLines prefix bufVal.SSA)
                    | _ -> refuse "the buffer absence slot payload differs from its exact case and source account"
                | Choice2Of2(selection, tagProjection, _, whenTrueIsSome, presentSelected, absentSelected),
                  BufferAbsenceSlotChoice.Conditional(actualSelection, tag, whenTrue, whenFalse) ->
                    let expectedTagType = Alex.CodeGeneration.TypeMapping.valueTypeAt revision tagProjection |> Result.defaultWith refuse
                    if actualSelection <> selection
                       || tag.Type <> expectedTagType
                       || (match tag.Type with TInt(IntWidth _) -> false | _ -> true) then
                        refuse "the conditional buffer absence slot changed its exact selection or tag carrier"
                    let presentArm, absentArm =
                        if whenTrueIsSome then whenTrue, whenFalse
                        else whenFalse, whenTrue
                    if presentArm.CaseOrdinal <> 1 || presentArm.Claim <> presentSelected.Obligation
                       || absentArm.CaseOrdinal <> 0 || absentArm.Claim <> absentSelected.Obligation then
                        refuse "the buffer absence slot changed its exact case, citizen, Option operand or payload buffer"
                    match presentArm.Buffer, absentArm.Buffer, presentSelected.Payload with
                    | Some bufVal, None, Some payloadId when
                        bufVal.Type = TMemRef(TInt(IntWidth 8))
                        && Ok bufVal.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt revision payloadId ->
                        validateReadOnlyCrossing ordinal operand
                        let tagTy = typeToString source.PointerBits tag.Type |> Result.defaultWith refuse
                        let lines =
                            extractBufferPointerLines (prefix + "_present") bufVal.SSA
                            @ [ sprintf "%s_null = llvm.mlir.zero : !llvm.ptr" prefix
                                sprintf "%s_some = arith.constant 1 : %s" prefix tagTy
                                sprintf "%s_cond = arith.cmpi eq, %s, %s_some : %s" prefix (ssaToString tag.SSA) prefix tagTy
                                sprintf "%s = llvm.select %s_cond, %s_present_pointer, %s_null : i1, !llvm.ptr" prefix prefix prefix prefix ]
                        ordinal, prefix, String.concat "\n" lines
                    | _ -> refuse "the conditional buffer absence slot payload differs from its exact case and source account"
                | _ -> refuse "the buffer absence slot choice differs from its published source account")
        let directConversions =
            call.Arguments |> List.mapi (fun ordinal operand ->
                if operand.OptionalEntry.IsSome && operand.BufferAbsence.IsSome then
                    refuse "a boundary operand cannot hold both optional-entry and buffer-absence conversions"
                elif operand.OptionalEntry.IsSome || operand.BufferAbsence.IsSome then
                    None
                else
                    let value = arguments[ordinal]
                    match operand.Abi with
                    | BoundaryScalar.ReadOnlyBytes _ ->
                        validateReadOnlyCrossing ordinal operand
                        if value.Type <> TMemRef(TInt(IntWidth 8)) then
                            refuse "a read-only buffer operand changed its published memref<?xi8> carrier"
                        let prefix = sprintf "%%__clef_readonly_%d_%d" (NodeId.value site) ordinal
                        Some(ordinal, prefix + "_pointer", String.concat "\n" (extractBufferPointerLines prefix value.SSA))
                    | BoundaryScalar.WritableBytes declId ->
                        match boundary.WritableBufferDeclarations.TryFind declId, boundary.WritableBufferUses.TryFind(site, ordinal) with
                        | Some wbDecl, Some borrow when
                            wbDecl.Identity = declId && wbDecl.Descriptor = imported.Identity
                            && wbDecl.Declaration = imported.Binding && wbDecl.Parameter = ordinal
                            && wbDecl.BufferFormal = operand.Formal && borrow.Call = site
                            && borrow.Declaration = declId && borrow.Parameter = ordinal
                            && borrow.CountParameter = wbDecl.CountParameter
                            && borrow.Buffer = operand.Actual && operand.Adaptation.IsNone
                            && (call.Arguments |> List.tryItem borrow.CountParameter |> Option.exists (fun countArg ->
                                countArg.Actual = borrow.Count && countArg.Formal = wbDecl.CountFormal))
                            && value.Type = TMemRef(TInt(IntWidth 8)) ->
                            let prefix = sprintf "%%__clef_writable_%d_%d" (NodeId.value site) ordinal
                            Some(ordinal, prefix + "_pointer", String.concat "\n" (extractBufferPointerLines prefix value.SSA))
                        | _ -> refuse "a writable buffer operand lacks its exact current declaration and per-use account"
                    | BoundaryScalar.Entry invocation ->
                        let expectedSig = BoundaryAbi.tryCallbackSignatureTypeAt revision invocation |> Result.defaultWith refuse
                        if value.Type <> expectedSig then
                            refuse "a callback entry operand changed its published signature carrier"
                        if boundary.ClosedEntries.ContainsKey operand.Actual then
                            let _, _, closedSig = Alex.Patterns.FunctionPointerPatterns.closedFunctionAddress revision operand.Actual |> Result.defaultWith refuse
                            if closedSig <> expectedSig then
                                refuse "a closed callback entry operand disagrees with its published callback invocation signature"
                        let name = sprintf "%%__clef_entry_%d_%d" (NodeId.value site) ordinal
                        let castLine =
                            sprintf "%s = builtin.unrealized_conversion_cast %s : %s to !llvm.ptr"
                                name (ssaToString value.SSA) (callbackTypeToString expectedSig)
                        Some(ordinal, name, castLine)
                    | BoundaryScalar.ResourceHandle(decl, nullable) ->
                        validateBorrowedHandle imported operand.Formal decl nullable
                        let expectedType = Alex.CodeGeneration.TypeMapping.valueTypeAt revision operand.Actual
                        let handleShapeOk =
                            not nullable
                            && (match value.Type with TOpaqueHandle(_, 64, alignment) when alignment > 0 -> true | _ -> false)
                        if Ok value.Type <> expectedType || not handleShapeOk then
                            refuse "a borrowed resource handle operand changed its published source handle carrier"
                        None
                    | BoundaryScalar.BorrowedBytes _ ->
                        refuse "a borrowed result view carrier cannot appear as a boundary call argument"
                    | scalar ->
                        if Ok value.Type <> BoundaryAbi.scalarTypeIn boundary scalar then
                            refuse "an ordinary operand changed its published native carrier"
                        None) |> List.choose id
        let allConverted = convertedOptional @ convertedAbsences @ directConversions
        let nativeArgAt ordinal (value: Val) =
            allConverted
            |> List.tryPick (fun (position, name, _) -> if position = ordinal then Some name else None)
            |> Option.defaultValue (ssaToString value.SSA)
        let actualArguments = arguments |> List.mapi nativeArgAt |> String.concat ", "
        let preludeLines = allConverted |> List.sortBy (fun (ordinal, _, _) -> ordinal) |> List.map (fun (_, _, text) -> text)
        match call.Result with
        | Some(BoundaryScalar.BorrowedBytes declId) ->
            match boundary.BorrowedResultViewDeclarations.TryFind declId with
            | Some d when (match d.Contract.Extent with BAREWire.Descriptors.BorrowedExtent.CompanionCall _ -> true | _ -> false) ->
                refuse "companion-call borrowed result view formation requires source-published placement"
            | _ -> ()
            let bvDecl, _ = BoundaryAbi.borrowedResultViewAt revision call |> Result.defaultWith refuse
            match actualResults with
            | [result] when BoundaryAbi.matchesBorrowedResultViewAt revision site result.Type ->
                let prefix = sprintf "%%__clef_borrowed_%d" (NodeId.value site)
                let callLine =
                    sprintf "%s_ptr = llvm.call @%s(%s) : (%s) -> !llvm.ptr"
                        prefix (symbolName imported.Symbol) actualArguments (parameters imported)
                let extentLines =
                    match bvDecl.Contract.Extent with
                    | BAREWire.Descriptors.BorrowedExtent.NulTerminated ->
                        [ sprintf "%s_zero = arith.constant 0 : i64" prefix
                          sprintf "%s_one = arith.constant 1 : i64" prefix
                          sprintf "%s_zero_i8 = arith.constant 0 : i8" prefix
                          sprintf "%s_null = llvm.mlir.zero : !llvm.ptr" prefix
                          sprintf "%s_nonnull = llvm.icmp \"ne\" %s_ptr, %s_null : !llvm.ptr" prefix prefix prefix
                          sprintf "%s_extent = scf.if %s_nonnull -> (i64) {" prefix prefix
                          sprintf "  %s_scan = scf.while (%s_idx = %s_zero) : (i64) -> i64 {" prefix prefix prefix
                          sprintf "    %s_elem = llvm.getelementptr %s_ptr[%s_idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8" prefix prefix prefix
                          sprintf "    %s_byte = llvm.load volatile %s_elem : !llvm.ptr -> i8" prefix prefix
                          sprintf "    %s_more = arith.cmpi ne, %s_byte, %s_zero_i8 : i8" prefix prefix prefix
                          sprintf "    scf.condition(%s_more) %s_idx : i64" prefix prefix
                          "  } do {"
                          sprintf "  ^bb0(%s_cur: i64):" prefix
                          sprintf "    %s_next = arith.addi %s_cur, %s_one : i64" prefix prefix prefix
                          sprintf "    scf.yield %s_next : i64" prefix
                          "  }"
                          sprintf "  scf.yield %s_scan : i64" prefix
                          "} else {"
                          sprintf "  scf.yield %s_zero : i64" prefix
                          "}" ]
                    | BAREWire.Descriptors.BorrowedExtent.CompanionCall _ ->
                        refuse "companion-call borrowed result view formation requires source-published placement"
                let descriptor = "!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>"
                let targetMemRef = typeToString source.PointerBits result.Type |> Result.defaultWith refuse
                let baseDescLines =
                    [ sprintf "%s_desc0 = llvm.mlir.zero : %s" prefix descriptor
                      sprintf "%s_desc1 = llvm.insertvalue %s_ptr, %s_desc0[0] : %s" prefix prefix prefix descriptor
                      sprintf "%s_desc2 = llvm.insertvalue %s_ptr, %s_desc1[1] : %s" prefix prefix prefix descriptor
                      sprintf "%s_desc3 = llvm.insertvalue %s_extent, %s_desc2[3, 0] : %s" prefix prefix prefix descriptor
                      sprintf "%s_stride = arith.constant 1 : i64" prefix
                      sprintf "%s_complete = llvm.insertvalue %s_stride, %s_desc3[4, 0] : %s" prefix prefix prefix descriptor ]
                let descLines =
                    match result.Type with
                    | TMemRef(TInt(IntWidth 8)) ->
                        baseDescLines
                        @ [ sprintf "%s = builtin.unrealized_conversion_cast %s_complete : %s to %s" (ssaToString result.SSA) prefix descriptor targetMemRef ]
                    | TMemRefStatic(bytes, TInt(IntWidth elemBits)) ->
                        let pointerBytes =
                            match source.PointerBits with
                            | Ok pointerBits when elemBits > 0 && pointerBits > 0 && pointerBits % elemBits = 0 ->
                                pointerBits / elemBits
                            | _ -> refuse "target pointer width is unavailable for borrowed result view layout"
                        let settledLayoutUnion =
                            call.SourceTypes.TryFind site
                            |> Option.orElseWith (fun () -> revision.Emission.Numeric.SourceTypes.TryFind site)
                            |> Option.bind revision.Emission.Numeric.Layouts.TryFind
                        let settledOptionPlacement =
                            match revision.Emission.Numeric.OccurrenceRepresentations.TryFind site, settledLayoutUnion with
                            | Some(Ok(ValueRepresentation.Buffer(Some repBytes, ValueRepresentation.Scalar(SettledSlot.Integer(slotBits, _))))),
                              Some(SettledLayout.Union([(_, None); (_, Some(SettledSlot.Pointer words))], Some payloadOffset, Some lBytes, Some optAlign))
                                when slotBits = elemBits && bytes = repBytes && lBytes = repBytes
                                     && words > 0 && optAlign > 0 && payloadOffset > 0
                                     && payloadOffset % optAlign = 0
                                     && repBytes >= payloadOffset + words * pointerBytes ->
                                Some(payloadOffset, repBytes, optAlign)
                            | Some(Ok(ValueRepresentation.Union([(_, []); (_, [ValueRepresentation.Buffer(None, ValueRepresentation.Scalar(SettledSlot.Integer(slotBits, _)))])], Some(payloadOffset, repBytes, optAlign)))),
                              Some(SettledLayout.Union([(_, None); (_, Some(SettledSlot.Pointer words))], Some lOffset, Some lBytes, Some lAlign))
                                when slotBits = elemBits && bytes = repBytes
                                     && words > 0 && lOffset = payloadOffset && lBytes = repBytes && lAlign = optAlign
                                     && optAlign > 0 && payloadOffset > 0 && payloadOffset % optAlign = 0
                                     && repBytes >= payloadOffset + words * pointerBytes ->
                                Some(payloadOffset, repBytes, optAlign)
                            | Some(Ok(ValueRepresentation.Union([(_, []); (_, [ValueRepresentation.Buffer(None, ValueRepresentation.Scalar(SettledSlot.Integer(slotBits, _)))])], Some(payloadOffset, repBytes, optAlign)))),
                              None
                                when slotBits = elemBits && bytes = repBytes
                                     && optAlign > 0 && payloadOffset > 0 && payloadOffset % optAlign = 0
                                     && repBytes > payloadOffset && (repBytes - payloadOffset) % pointerBytes = 0 ->
                                Some(payloadOffset, repBytes, optAlign)
                            | _ -> None
                        match settledOptionPlacement with
                        | Some(payloadOffset, _, optAlign) ->
                            baseDescLines
                            @ [ sprintf "%s = memref.alloca() {alignment = %d : i64} : %s" (ssaToString result.SSA) optAlign targetMemRef
                                sprintf "%s_u_desc = builtin.unrealized_conversion_cast %s : %s to %s" prefix (ssaToString result.SSA) targetMemRef descriptor
                                sprintf "%s_u_ptr = llvm.extractvalue %s_u_desc[1] : %s" prefix prefix descriptor
                                sprintf "%s_tag_some = arith.constant 1 : i8" prefix
                                sprintf "%s_tag_none = arith.constant 0 : i8" prefix
                                sprintf "%s_tag = llvm.select %s_nonnull, %s_tag_some, %s_tag_none : i1, i8" prefix prefix prefix prefix
                                sprintf "llvm.store %s_tag, %s_u_ptr : i8, !llvm.ptr" prefix prefix
                                sprintf "%s_pay_off = arith.constant %d : i64" prefix payloadOffset
                                sprintf "%s_pay_ptr = llvm.getelementptr %s_u_ptr[%s_pay_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8" prefix prefix prefix
                                sprintf "llvm.store %s_complete, %s_pay_ptr : %s, !llvm.ptr" prefix prefix descriptor ]
                        | None ->
                            refuse "borrowed result view static option union carrier lacks a settled two-case union layout"
                    | _ ->
                        refuse "the borrowed result view carrier differs from its source-settled byte view representation"
                String.concat "\n" (preludeLines @ [callLine] @ extentLines @ descLines)
            | _ -> refuse "the borrowed result view carrier differs from its source-settled byte view representation"
        | _ ->
            if Ok (actualResults |> List.map _.Type) <> BoundaryAbi.resultsIn boundary imported then
                refuse "the direct call result differs from its original source signature"
            let assignment =
                match actualResults with
                | [] -> ""
                | [value] -> ssaToString value.SSA + " = "
                | _ -> refuse "the boundary buffer call has more than one native result"
            String.concat "\n" (preludeLines @
                [sprintf "%sllvm.call @%s(%s) : (%s) -> %s" assignment (symbolName imported.Symbol)
                    actualArguments (parameters imported) (results imported)])
    | _ -> refuse "an unsupported operation requested boundary buffer realization"

/// RFC3629-v1 is a trusted operational primitive over one private byte snapshot.
/// Its finite state scan grants no range, allocation or memory-access authority.
let private utf8Renderer (source: BackEndInput) operation =
    let revision = source.Catalog |> Option.map (fun catalog -> Alex.Correspondence.graph catalog.Scope)
                   |> Option.defaultWith (fun () -> invalidOp "Checked text lacks its current source catalog")
    let refuse reason = invalidOp ("LLVM checked text: " + reason)
    if not (OperationStructure.flatten source.Operations |> List.contains operation) then
        refuse "intent differs from its original witnessed operation"
    match operation with
    | Utf8SnapshotRetire(site, snapshot) ->
        match revision.Emission.Memory.Operations.TryFind site with
        | Some(MemoryWitnessOperation.SnapshotRetirement witness)
            when witness.Site = site && witness.Construction.Retirement = site
                 && Ok snapshot.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt revision witness.Construction.Snapshot ->
            match witness.Storage with
            | MemoryCheckedSnapshotStorage.Empty empty when
                empty.Snapshot=witness.Construction.Snapshot && empty.Owner=witness.Construction.Owner &&
                revision.Emission.Memory.Operations.TryFind empty.Site=Some(MemoryWitnessOperation.EmptySnapshot empty) ->
                sprintf "// checked-text empty snapshot %s discarded at source %d; no backing exists"
                    (ssaToString snapshot.SSA) (NodeId.value site)
            | MemoryCheckedSnapshotStorage.Allocated {Residence=MemoryResidence.Stack _} ->
                sprintf "// checked-text snapshot %s retired logically at source %d; stack scope owns physical reclamation"
                    (ssaToString snapshot.SSA) (NodeId.value site)
            | _ -> refuse "retirement has no admitted source storage residence"
        | _ -> refuse "retirement lacks its exact current source witness"
    | Utf8Validate(site, snapshot, result) ->
        let witness =
            match revision.Emission.Memory.Operations.TryFind site with
            | Some(MemoryWitnessOperation.Utf8Validation witness)
                when witness.Site = site && witness.Construction.Validation = site
                     && witness.Construction.Validator = "RFC3629-v1"
                     && witness.Copy.Source = witness.Construction.Input && witness.Copy.Count = witness.Construction.Length
                     && Ok snapshot.Type = Alex.CodeGeneration.TypeMapping.representationType witness.SourceCarrier
                     && Ok result.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt revision site -> witness
            | _ -> refuse "validation lacks its exact current source snapshot, named validator or boolean carrier"
        let currentStorage =
            match witness.Storage with
            | MemoryCheckedSnapshotStorage.Allocated allocation ->
                revision.Emission.Memory.Operations.TryFind allocation.Site=Some(MemoryWitnessOperation.ArrayAllocation allocation)
            | MemoryCheckedSnapshotStorage.Empty empty ->
                empty.Snapshot=witness.Construction.Snapshot && empty.Owner=witness.Construction.Owner &&
                empty.Count=witness.Copy.CountOperand.Reference && witness.Copy.Allocation=Some empty.Site &&
                witness.Copy.CountCarrier.Range=ValueRange.Bounded(0I,0I) &&
                revision.Emission.Memory.Operations.TryFind empty.Site=Some(MemoryWitnessOperation.EmptySnapshot empty)
        if revision.Emission.Memory.ArrayCopies.TryFind witness.Copy.Site <> Some witness.Copy || not currentStorage then
            refuse "validation has no current independent snapshot copy and storage"
        let prefix = sprintf "%%__clef_utf8_%d_" (NodeId.value site)
        let name role = prefix + role
        let state value = name ("s" + string value)
        let byte value = name ("b" + string value)
        let bufferType = typeToString source.PointerBits snapshot.Type |> Result.defaultWith refuse
        let constants =
            [ for value in 0..8 -> sprintf "%s = arith.constant %d : i8" (state value) value ]
        let byteConstants =
            [ 127; 128; 143; 159; 160; 191; 194; 223; 224; 225; 236; 237; 238; 239; 240; 241; 243; 244; 144 ]
            |> List.map (fun value -> sprintf "%s = arith.constant %d : i8" (byte value) value)
        let range role lower upper =
            [ sprintf "%s = arith.cmpi uge, %s, %s : i8" (name (role + "_lo")) (name "byte") (byte lower)
              sprintf "%s = arith.cmpi ule, %s, %s : i8" (name (role + "_hi")) (name "byte") (byte upper)
              sprintf "%s = arith.andi %s, %s : i1" (name role) (name (role + "_lo")) (name (role + "_hi")) ]
        let ranges =
            [ "continuation",128,191; "lead2",194,223; "lead3a",225,236; "lead3b",238,239
              "lead4",241,243; "afterE0",160,191; "afterED",128,159
              "afterF0",144,191; "afterF4",128,143 ]
            |> List.collect (fun (role, lower, upper) -> range role lower upper)
        let leadSelections =
            [ "lead2",1; "lead3a",2; "lead3b",2; "lead4",3; "isE0",4; "isED",5; "isF0",6; "isF4",7; "ascii",0 ]
            |> List.mapi (fun index (condition, next) ->
                sprintf "%s = arith.select %s, %s, %s : i8" (name ("leadChoice" + string index)) (name condition)
                    (state next) (if index = 0 then state 8 else name ("leadChoice" + string (index - 1))))
        let continuations =
            [ 1,"continuation",0; 2,"continuation",1; 3,"continuation",2
              4,"afterE0",1; 5,"afterED",1; 6,"afterF0",2; 7,"afterF4",2 ]
            |> List.collect (fun (previous, condition, next) ->
                [ sprintf "%s = arith.select %s, %s, %s : i8" (name ("next" + string previous)) (name condition) (state next) (state 8)
                  sprintf "%s = arith.cmpi eq, %s, %s : i8" (name ("was" + string previous)) (name "state") (state previous)
                  sprintf "%s = arith.select %s, %s, %s : i8" (name ("fold" + string previous)) (name ("was" + string previous))
                      (name ("next" + string previous)) (if previous = 1 then name "fromStart" else name ("fold" + string (previous - 1))) ])
        let body =
            [ sprintf "%s = memref.load %s[%s] : %s" (name "byte") (ssaToString snapshot.SSA) (name "index") bufferType
              sprintf "%s = arith.cmpi ule, %s, %s : i8" (name "ascii") (name "byte") (byte 127) ]
            @ ranges
            @ ([ "isE0",224; "isED",237; "isF0",240; "isF4",244 ] |> List.map (fun (role, value) ->
                sprintf "%s = arith.cmpi eq, %s, %s : i8" (name role) (name "byte") (byte value)))
            @ leadSelections
            @ [ sprintf "%s = arith.cmpi eq, %s, %s : i8" (name "was0") (name "state") (state 0)
                sprintf "%s = arith.select %s, %s, %s : i8" (name "fromStart") (name "was0") (name "leadChoice8") (state 8) ]
            @ continuations
            @ [ sprintf "scf.yield %s : i8" (name "fold7") ]
        let resultOperation =
            match result.Type with
            | TInt(IntWidth 1) -> sprintf "%s = arith.andi %s, %s : i1" (ssaToString result.SSA) (name "valid") (name "valid")
            | _ -> refuse "validation has no admitted settled boolean carrier"
        constants @ byteConstants
        @ [ sprintf "%s = arith.constant 0 : index" (name "zero")
            sprintf "%s = arith.constant 1 : index" (name "one")
            sprintf "%s = memref.dim %s, %s : %s" (name "length") (ssaToString snapshot.SSA) (name "zero") bufferType
            sprintf "%s = scf.for %s = %s to %s step %s iter_args(%s = %s) -> (i8) {\n%s\n    }"
                (name "final") (name "index") (name "zero") (name "length") (name "one") (name "state") (state 0)
                (body |> List.map (fun line -> "      " + line) |> String.concat "\n")
            sprintf "%s = arith.cmpi eq, %s, %s : i8" (name "valid") (name "final") (state 0)
            resultOperation ]
        |> String.concat "\n    "
    | _ -> refuse "unsupported intent"

/// A source-owned empty snapshot has no backing. Only this selected backend
/// realizes its defined descriptor; it is never a foreign absence value.
let internal emptyBufferRenderer (context:BackEndContext) (source:BackEndInput) operation =
    let refuse reason = invalidOp ("LLVM empty checked snapshot: " + reason)
    let triple=context.TargetTripleOverride |> Option.defaultWith(fun () -> refuse "selected target is absent")
    if (TargetProfiles.libcAmd64 context triple).IsNone || source.PointerBits<>Ok 64 then
        refuse "only the selected Linux AMD64 libc target admits the descriptor"
    let catalog=source.Catalog |> Option.defaultWith(fun () -> refuse "current source catalog is absent")
    let revision=Alex.Correspondence.graph catalog.Scope
    if not(OperationStructure.flatten source.Operations |> List.contains operation) then
        refuse "intent differs from its original witnessed operation"
    match operation with
    | EmptyBuffer(site,result) ->
        match revision.Emission.Memory.Operations.TryFind site with
        | Some(MemoryWitnessOperation.EmptySnapshot empty) when
            empty.Site=site && result.Type=TMemRef(TInt(IntWidth 8)) &&
            Ok result.Type=Alex.CodeGeneration.TypeMapping.valueTypeAt revision site &&
            revision.Emission.Numeric.SourceTypes.TryFind site=Some empty.SourceType &&
            (revision.Emission.Numeric.Values.TryFind empty.Count |> Option.exists(fun value -> value.Site=empty.Count && value.Range=ValueRange.Bounded(0I,0I))) &&
            (revision.Emission.Memory.Operations.Values |> Seq.exists(function
                | MemoryWitnessOperation.Utf8Validation validation ->
                    validation.Storage=MemoryCheckedSnapshotStorage.Empty empty &&
                    validation.Construction.Snapshot=empty.Snapshot && validation.Construction.Owner=empty.Owner &&
                    validation.Copy.CountOperand.Reference=empty.Count && validation.Copy.Allocation=Some empty.Site &&
                    (match revision.Emission.Memory.Operations.TryFind validation.Construction.Text with
                     | Some(MemoryWitnessOperation.StringView view) ->
                         view.Site=validation.Construction.Text && view.Checked=Some validation.Construction &&
                         view.Snapshot=empty.Snapshot && view.Owner=empty.Owner &&
                         view.Direction=MemoryStringViewDirection.FromBytes && view.Declaration=empty.Declaration &&
                         view.Element=SettledSlot.Integer(8,Some view.Representation.Name) &&
                         revision.Emission.Numeric.Elements.TryFind empty.Site=Some view.Element
                     | _ -> false)
                | _ -> false)) ->
            let prefix=sprintf "%%__clef_empty_%d" (NodeId.value site)
            let descriptor="!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>"
            String.concat "\n    " [
                sprintf "%s_zero = llvm.mlir.zero : %s" prefix descriptor
                sprintf "%s_one = arith.constant 1 : i64" prefix
                sprintf "%s_complete = llvm.insertvalue %s_one, %s_zero[4, 0] : %s" prefix prefix prefix descriptor
                sprintf "%s = builtin.unrealized_conversion_cast %s_complete : %s to memref<?xi8>" (ssaToString result.SSA) prefix descriptor ]
        | _ -> refuse "intent lacks its exact current zero-count source storage witness"
    | _ -> refuse "unsupported intent"

/// Target-only composition. The caller supplies source validation before any
/// unresolved access is realized; portable container grammar remains in Alex.
let private renderOperations pointer moduleName indexWidthAgreement mmioOperation resourceOperation operations =
    let rec render operation =
        match containerFrame pointer operation |> Result.defaultWith invalidOp with
        | Some parts -> renderParts parts
        | None ->
            match operation with
            | MLIROp.ArithOp(ConstI(result, value, TIndex)) ->
                let refuse width reason =
                    invalidOp (sprintf "LLVM index constant %s at width %s: %s" (ssaToString result) width reason)
                let width =
                    match pointer with
                    | Ok width when width > 0 -> width
                    | Ok width -> refuse (string width) "requires a settled positive pointer width"
                    | Error reason -> refuse "unsettled" ("requires a settled positive pointer width: " + reason)
                indexWidthAgreement result width
                if value < -(1I <<< (width - 1)) || value >= (1I <<< width) then
                    refuse (string width) "value lies outside the declared signed/unsigned range"
                let physical =
                    if value >= bigint System.Int64.MinValue && value <= bigint System.Int64.MaxValue then value
                    elif width = 64 && value >= (1I <<< 63) then value - (1I <<< 64)
                    else refuse (string width) "no physical signed 64-bit index representative exists"
                sprintf "%s = arith.constant %s : index" (ssaToString result)
                    (physical.ToString(System.Globalization.CultureInfo.InvariantCulture))
            | ResourceImport _ | ResourceCall _ | ResourceOptionTag _ | ResourceOptionPayload _ | ResourceAlias _ -> resourceOperation operation
            | WritableBufferCall _ -> resourceOperation operation
            | OptionalEntryCall _ -> resourceOperation operation
            | BoundaryBufferCall _ -> resourceOperation operation
            | Utf8Validate _ | Utf8SnapshotRetire _ | EmptyBuffer _ -> resourceOperation operation
            | MLIROp.FuncOp(BoundaryFuncDecl _) -> resourceOperation operation
            | MLIROp.MmioLoad(site, result, address, bits) ->
                mmioOperation site bits true operation
                let pointerWidth = pointer |> Result.defaultWith invalidOp
                let prefix = sprintf "%%__clef_mmio_%d" (NodeId.value site)
                sprintf "%s_address = arith.index_castui %s : index to i%d\n    %s_pointer = llvm.inttoptr %s_address : i%d to !llvm.ptr\n    %s = llvm.load volatile %s_pointer {alignment = %d : i64} : !llvm.ptr -> i%d"
                    prefix (ssaToString address) pointerWidth prefix prefix pointerWidth
                    (ssaToString result) prefix (bits / 8) bits
            | MLIROp.MmioStore(site, value, address, bits) ->
                mmioOperation site bits false operation
                let pointerWidth = pointer |> Result.defaultWith invalidOp
                let prefix = sprintf "%%__clef_mmio_%d" (NodeId.value site)
                sprintf "%s_address = arith.index_castui %s : index to i%d\n    %s_pointer = llvm.inttoptr %s_address : i%d to !llvm.ptr\n    llvm.store volatile %s, %s_pointer {alignment = %d : i64} : i%d, !llvm.ptr"
                    prefix (ssaToString address) pointerWidth prefix prefix pointerWidth
                    (ssaToString value) prefix (bits / 8) bits
            | MLIROp.RawMLIR text -> text // Source escapes were checked before backend realization.
            | _ ->
                let children = OperationStructure.flatten [operation]
                if children |> List.exists (function MmioLoad _ | MmioStore _ -> true | _ -> false) then
                    invalidOp "LLVM MMIO target realization has no portable frame for its enclosing operation"
                if children |> List.exists (function ResourceImport _ | ResourceCall _ | ResourceOptionTag _ | ResourceOptionPayload _ | ResourceAlias _ | WritableBufferCall _ | OptionalEntryCall _ | BoundaryBufferCall _ -> true | _ -> false) then
                    invalidOp "LLVM resource target realization has no portable frame for its enclosing operation"
                opToString pointer operation |> Result.defaultWith invalidOp
    and renderParts parts =
        parts |> List.map (function
            | ContainerPart.Text text -> text
            | Children(prefix, separator, children) -> children |> List.map (fun child -> prefix + render child) |> String.concat separator
            | NamedChildren(prefix, separator, arguments, children) ->
                let body = children |> List.map (fun child -> prefix + render child) |> String.concat separator
                arguments |> List.indexed |> List.rev
                |> List.fold (fun (text:string) (ordinal,name) -> text.Replace(sprintf "%%arg%d" ordinal,sprintf "%%%s" name)) body)
        |> String.concat ""
    moduleFrame moduleName operations |> renderParts

/// Low-level formatter for operations already created by this backend. It grants
/// no source, proof or execution authority and cannot realize source MMIO.
let internal renderRealizedModule pointer moduleName operations =
    try
        renderOperations pointer moduleName (fun _ _ -> ())
            (fun _ _ _ _ -> invalidOp "Unresolved MMIO intent requires its current source access account")
            (fun operation ->
                match operation with
                | MLIROp.FuncOp(BoundaryFuncDecl(declaration, _, _)) when
                    not (declaration.Parameters |> List.exists (function _, (BoundaryScalar.WritableBytes _ | BoundaryScalar.ReadOnlyBytes _) -> true | _ -> false))
                    && not (declaration.Result |> Option.exists (function BoundaryScalar.BorrowedBytes _ -> true | _ -> false)) ->
                    opToString pointer operation |> Result.defaultWith invalidOp
                | _ -> invalidOp "Unresolved boundary intent requires its current conversion accounts") operations |> Ok
    with error -> Error("LLVM target formatting: " + error.Message)

/// Only the selected backend composes target leaves with portable container
/// frames. The source input and its portable-text status remain unchanged.
let renderTargetModule (context: BackEndContext) (source: BackEndInput) operations =
    try
        let catalog = source.Catalog |> Option.defaultWith (fun () -> invalidOp "LLVM target text requires the current source catalog")
        let revision = Alex.Correspondence.graph catalog.Scope
        BoundaryAdmission.validateEntryArguments revision |> Result.defaultWith invalidOp
        WitnessedInput.validate source |> Result.defaultWith invalidOp
        let sourceOperations = OperationStructure.flatten source.Operations
        let mmioOperation site bits read operation =
            let pointerWidth = source.PointerBits |> Result.defaultWith invalidOp
            if context.TargetPointerBits <> Some pointerWidth then
                invalidOp "LLVM target realization differs from the source-declared pointer width"
            if not (List.contains operation sourceOperations) then
                invalidOp "LLVM MMIO intent differs from its original witnessed operation"
            match revision.Foreign.Mmio.TryFind site, revision.Codata.Mmio.TryFind site with
            | Some declared, Some evidence when
                declared.Site = site && evidence.Bits = bits && (bits = 8 || bits = 16 || bits = 32)
                && declared.Operation = evidence.Operation
                && declared.Operation.StartsWith((if read then "read" else "write"), System.StringComparison.Ordinal)
                && declared.Arguments.Length = (if read then 1 else 2) -> ()
            | _ -> invalidOp "LLVM MMIO intent lacks its exact current source access account"
        let isBoundaryBufferDeclaration (declaration: BoundaryImport) =
            let isBorrowedResourceDeclaration =
                BoundaryAbi.importCarriesResourceHandle revision.Emission.Boundary declaration
                && not (
                    revision.Emission.Boundary.ResourceDeclarations.Values
                    |> Seq.exists (fun decl -> decl.Acquisition = declaration.Binding || decl.Release = declaration.Binding))
            isBorrowedResourceDeclaration
            || (declaration.Parameters |> List.exists (function _, BoundaryScalar.ReadOnlyBytes _ -> true | _ -> false))
            || (declaration.Result |> Option.exists (function BoundaryScalar.BorrowedBytes _ -> true | _ -> false))
            || (revision.Emission.Boundary.Calls.Values |> Seq.exists (fun call ->
                call.Import = declaration.Identity
                && ((call.Arguments |> List.exists (fun operand ->
                        operand.BufferAbsence.IsSome
                        || (match operand.Abi with BoundaryScalar.ReadOnlyBytes _ -> true | _ -> false)))
                    || (call.Result |> Option.exists (function BoundaryScalar.BorrowedBytes _ -> true | _ -> false))
                    || ((call.Arguments |> List.exists (fun operand -> match operand.Abi with BoundaryScalar.WritableBytes _ -> true | _ -> false))
                        && (call.Arguments |> List.exists (fun operand -> operand.OptionalEntry.IsSome))))))
        let boundaryOperation operation =
            match operation with
            | Utf8Validate _ | Utf8SnapshotRetire _ -> utf8Renderer source operation
            | EmptyBuffer _ -> emptyBufferRenderer context source operation
            | BoundaryBufferCall _ -> boundaryBufferRenderer context source operation
            | MLIROp.FuncOp(BoundaryFuncDecl(declaration, _, _)) when isBoundaryBufferDeclaration declaration ->
                boundaryBufferRenderer context source operation
            | ResourceImport declaration when isBoundaryBufferDeclaration declaration ->
                boundaryBufferRenderer context source operation
            | OptionalEntryCall _ -> optionalEntryRenderer context source operation
            | MLIROp.FuncOp(BoundaryFuncDecl(declaration, _, _)) when
                revision.Emission.Boundary.Calls.Values |> Seq.exists (fun call ->
                    call.Import = declaration.Identity && (call.Arguments |> List.exists (fun operand -> operand.OptionalEntry.IsSome))) ->
                optionalEntryRenderer context source operation
            | WritableBufferCall _ -> writableRenderer context source operation
            | MLIROp.FuncOp(BoundaryFuncDecl(declaration, _, _)) when
                declaration.Parameters |> List.exists (function _, BoundaryScalar.WritableBytes _ -> true | _ -> false) ->
                writableRenderer context source operation
            | MLIROp.FuncOp(BoundaryFuncDecl _) -> opToString source.PointerBits operation |> Result.defaultWith invalidOp
            | _ -> resourceRenderer context source operation
        let indexWidthAgreement result width =
            if context.TargetPointerBits <> Some width then
                let targetBitsDesc = match context.TargetPointerBits with Some b -> sprintf "Some %d" b | None -> "None"
                invalidOp (sprintf "LLVM index constant %s at width %d: target pointer width %s differs from the source-declared pointer width"
                    (ssaToString result) width targetBitsDesc)
        renderOperations source.PointerBits source.ModuleName indexWidthAgreement mmioOperation boundaryOperation operations |> Ok
    with error -> Error("LLVM target realization: " + error.Message)

/// Target storage consumes the source-owned entry slot and typed intrinsic
/// incidence. Pointer spelling exists only in this LLVM realization.
let realizeEntryStorage (context: BackEndContext) (input: BackEndInput) =
    let refuse reason =
        invalidOp ("LLVM native-entry storage: " + reason)

    try
        input.Catalog
        |> Option.iter (fun catalog ->
            let revision = Alex.Correspondence.graph catalog.Scope
            BoundaryAdmission.validateEntryArguments revision |> Result.defaultWith invalidOp)
        let operations =
            input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)

        let declarations =
            operations
            |> List.choose (function
                | MLIROp.NativeEntrySlotDecl(name, storage, entry, signature) -> Some(name, storage, entry, signature)
                | _ -> None)

        let required =
            input.WritableStorage
            |> List.filter (fun (_, entry) ->
                match entry.Shape with
                | ProgramStorageShape.NativeEntry _ -> true
                | _ -> false)

        let reserved (name: string) =
            name.StartsWith("__clef_native_entry_slot_", System.StringComparison.Ordinal)

        let escaped operation =
            match operation with
            | MLIROp.FuncOp(FuncDecl(name, _, _, _, _))
            | MLIROp.FuncOp(FuncCall(_, name, _))
            | MLIROp.FuncOp(FuncConstant(_, name, _)) -> reserved name
            | MLIROp.FuncOp(FuncDef(name, _, _, _, _))
            | MLIROp.NoUnwindFunction(FuncDef(name, _, _, _, _)) -> reserved name
            | _ -> false

        // Reject solver-contained placeholders before interpreting module inventory.
        let rec refuseSolverStorage operation =
            match operation with
            | MLIROp.SMTOp(SMTSolver body) ->
                for child in body do
                    for nested in Core.WitnessArtifacts.flatten child do
                        match nested with
                        | MLIROp.NativeEntrySlotDecl _
                        | MLIROp.NativeEntrySlotStore _
                        | MLIROp.NativeEntrySlotLoad _ ->
                            refuse "a native storage placeholder occurs inside a solver container"
                        | _ when escaped nested ->
                            refuse "a native storage placeholder occurs inside a solver container"
                        | _ -> refuseSolverStorage nested
            | _ -> ()

        List.iter refuseSolverStorage operations

        if
            (required |> List.sort)
            <> (declarations
                |> List.map (fun (name, storage, _, _) -> name, storage)
                |> List.sort)
        then
            refuse "the selected source inventory and typed slot declarations disagree"

        if operations |> List.exists escaped then
            refuse "an unowned or escaped compiler storage placeholder was emitted"

        if declarations.IsEmpty then
            if
                operations
                |> List.exists (function
                    | MLIROp.NativeEntrySlotStore _
                    | MLIROp.NativeEntrySlotLoad _ -> true
                    | _ -> false)
            then
                refuse "a typed storage operation has no owning declaration"

            Ok input
        else
            let triple =
                context.TargetTripleOverride
                |> Option.defaultWith (fun () -> refuse "the selected target is absent")

            if
                context.DeploymentMode <> Core.Types.Dialects.DeploymentMode.Console
                || (TargetProfiles.libcAmd64 context triple).IsNone
                || input.PointerBits <> Ok 64
            then
                refuse "only the selected Linux AMD64 libc executable admits this storage realization"

            let catalog =
                input.Catalog
                |> Option.defaultWith (fun () -> refuse "the current source catalog is absent")

            let graph = Alex.Correspondence.graph catalog.Scope
            let boundary = graph.Emission.Boundary
            BoundaryAdmission.validateLoading boundary context |> Result.defaultWith refuse
            let current = graph.Emission.Storage.ProgramStorage

            let scalar =
                function
                | BoundaryScalar.Integer(bits, _) -> TInt(IntWidth bits)
                | BoundaryScalar.Boolean -> TInt(IntWidth 1)
                | BoundaryScalar.Entry _ -> refuse "an imported-entry slot with a nested callback carrier requires its own physical correspondence"
                | BoundaryScalar.ResourceHandle _ -> refuse "a resource signature requires its exact direct conversion and cleanup account; imported-entry storage is not admitted"
                | BoundaryScalar.WritableBytes _ -> refuse "a writable borrow requires its exact direct call; imported-entry storage is not admitted"
                | BoundaryScalar.ReadOnlyBytes _ -> refuse "a read-only buffer requires its exact direct call; imported-entry storage is not admitted"
                | BoundaryScalar.BorrowedBytes _ -> refuse "a borrowed result view requires its exact direct call; imported-entry storage is not admitted"

            let nativeSlots =
                declarations
                |> List.map (fun (name, storage, formation, signature) ->
                    let binding =
                        match storage.Identity with
                        | ProgramStorageIdentity.BindingSlot binding -> binding
                        | _ -> refuse "an entry slot is not an original program binding"

                    if
                        current.Entries.TryFind storage.Identity <> Some storage
                        || storage.Shape <> ProgramStorageShape.NativeEntry formation
                        || not (graph.Emission.Storage.SlotAuthorities.Contains binding)
                    then
                        refuse "a declaration differs from its current source slot/initializer authority"

                    let entry =
                        boundary.Entries.TryFind formation
                        |> Option.defaultWith (fun () -> refuse "the original entry is absent")

                    if
                        entry.Formation <> formation
                        || not (entry.Transport.Contains binding)
                        || storage.SourceType <> entry.SourceType
                    then
                        refuse "the slot lost its original entry, complete source signature or immutable transport"

                    let imported =
                        boundary.Imports.TryFind entry.Import
                        |> Option.defaultWith (fun () -> refuse "the exact import is absent")

                    let expected =
                        TFunc(
                            List.map (snd >> scalar) imported.Parameters,
                            imported.Result |> Option.map scalar |> Option.toList
                        )

                    if signature <> expected then
                        refuse "the typed storage signature differs from the exact native import"

                    if storage.Bytes <> 8 || storage.Alignment <> 8 then
                        refuse "the source slot extent/alignment differs from the actual target pointer storage"

                    let byteView = TMemRefStatic(storage.Bytes, TInt(IntWidth 8))

                    let globals =
                        operations
                        |> List.choose (function
                            | MLIROp.GlobalMemref(found, ty, authority) when found = name -> Some(ty, authority)
                            | _ -> None)

                    if globals <> [ byteView, Some storage ] then
                        refuse "a slot lacks its exact source-owned byte declaration"

                    let addresses =
                        operations
                        |> List.choose (function
                            | MLIROp.MemRefOp(GetGlobal(value, found, ty)) when found = name ->
                                if ty <> byteView then
                                    refuse "a slot address has a changed container type"

                                Some value
                            | _ -> None)
                        |> Set.ofList

                    let values =
                        operations
                        |> List.choose (function
                            | MLIROp.FuncOp(FuncConstant(value, symbol, ty)) when
                                symbol = imported.Symbol && ty = signature
                                ->
                                match value with
                                | V(node, _) when node = NodeId.value formation -> Some value
                                | _ -> None
                            | _ -> None)
                        |> Set.ofList

                    let stores =
                        operations
                        |> List.choose (function
                            | MLIROp.NativeEntrySlotStore(identity, entry, destination, value) when
                                identity = storage.Identity
                                ->
                                if
                                    entry <> formation
                                    || destination.Type <> byteView
                                    || not (addresses.Contains destination.SSA)
                                    || value.Type <> signature
                                    || not (values.Contains value.SSA)
                                then
                                    refuse
                                        "the initializer store lost its exact slot, original formation or native signature"

                                Some(destination.SSA, value.SSA)
                            | _ -> None)

                    if stores.Length <> 1 then
                        refuse "the slot lacks exactly one source initializer store"

                    operations
                    |> List.iter (function
                        | MLIROp.NativeEntrySlotLoad(identity, entryId, source, result) when
                            identity = storage.Identity
                            ->
                            let node =
                                match result.SSA with
                                | V(node, _) -> NodeId node
                                | _ -> refuse "a reload result has no original source occurrence"

                            if
                                entryId <> formation
                                || source.Type <> byteView
                                || not (addresses.Contains source.SSA)
                                || result.Type <> signature
                                || not (entry.Transport.Contains node)
                            then
                                refuse "a reload lost its exact slot, entry transport or native signature"
                        | MLIROp.MemRefOp(Load(_, address, _, _, _))
                        | MLIROp.MemRefOp(Store(_, address, _, _, _)) when addresses.Contains address ->
                            refuse "an ordinary memory operation escaped the typed entry slot protocol"
                        | _ -> ())

                    storage.Identity, (name, storage, formation, signature, addresses))
                |> Map.ofList

            if nativeSlots.Count <> declarations.Length then
                refuse "a source entry slot has duplicate declarations"

            let named =
                nativeSlots.Values |> Seq.map (fun (name, _, _, _, _) -> name) |> Set.ofSeq

            if named.Count <> declarations.Length then
                refuse "two entry slots share an emitted global name"

            if (named |> Seq.map symbolName |> Set.ofSeq).Count <> declarations.Length then
                refuse "two entry slots share a serialized global name"

            let lookup identity formation =
                let slot =
                    nativeSlots.TryFind identity
                    |> Option.defaultWith (fun () -> refuse "a typed operation names an undeclared slot")

                let _, _, actual, _, _ = slot

                if actual <> formation then
                    refuse "a typed operation names a different entry formation"

                slot

            let valueName = ssaToString
            let symbolName = symbolName
            let signatureName ty = typeToString input.PointerBits ty |> Result.defaultWith refuse

            let rec transform operation =
                match operation with
                | MLIROp.NativeEntrySlotDecl _ -> []
                | MLIROp.GlobalMemref(name, _, _) when named.Contains name ->
                    let _, storage, _, _, _ =
                        nativeSlots.Values |> Seq.find (fun (found, _, _, _, _) -> found = name)

                    [
                        MLIROp.RawMLIR(
                            sprintf
                                "llvm.mlir.global internal @%s() {alignment = %d : i64} : !llvm.ptr {\n  %%initial = llvm.mlir.zero : !llvm.ptr\n  llvm.return %%initial : !llvm.ptr\n}"
                                (symbolName name)
                                storage.Alignment
                        )
                    ]
                | MLIROp.MemRefOp(GetGlobal(value, name, _)) when named.Contains name ->
                    [
                        MLIROp.RawMLIR(
                            sprintf "%s = llvm.mlir.addressof @%s : !llvm.ptr" (valueName value) (symbolName name)
                        )
                    ]
                | MLIROp.NativeEntrySlotStore(identity, formation, destination, value) ->
                    let _, _, _, signature, _ = lookup identity formation
                    let stored = valueName destination.SSA + "_native_entry_store"

                    [
                        MLIROp.RawMLIR(
                            sprintf
                                "%s = builtin.unrealized_conversion_cast %s : %s to !llvm.ptr\nllvm.store %s, %s : !llvm.ptr, !llvm.ptr"
                                stored
                                (valueName value.SSA)
                                (signatureName signature)
                                stored
                                (valueName destination.SSA)
                        )
                    ]
                | MLIROp.NativeEntrySlotLoad(identity, formation, source, result) ->
                    let _, _, _, signature, _ = lookup identity formation
                    let loaded = valueName result.SSA + "_native_entry_load"

                    [
                        MLIROp.RawMLIR(
                            sprintf
                                "%s = llvm.load %s : !llvm.ptr -> !llvm.ptr\n%s = builtin.unrealized_conversion_cast %s : !llvm.ptr to %s"
                                loaded
                                (valueName source.SSA)
                                (valueName result.SSA)
                                loaded
                                (signatureName signature)
                        )
                    ]
                | MLIROp.FuncOp(FuncDef(name, args, results, body, visible)) ->
                    [
                        MLIROp.FuncOp(FuncDef(name, args, results, body |> List.collect transform, visible))
                    ]
                | MLIROp.NoUnwindFunction(FuncDef(name, args, results, body, visible)) ->
                    [
                        MLIROp.NoUnwindFunction(FuncDef(name, args, results, body |> List.collect transform, visible))
                    ]
                | MLIROp.SCFOp(If(condition, yes, no, result)) ->
                    [
                        MLIROp.SCFOp(
                            If(
                                condition,
                                yes |> List.collect transform,
                                no |> Option.map (List.collect transform),
                                result
                            )
                        )
                    ]
                | MLIROp.SCFOp(While(condition, body)) ->
                    [
                        MLIROp.SCFOp(While(List.collect transform condition, List.collect transform body))
                    ]
                | MLIROp.SCFOp(For(induction, lower, upper, step, body)) ->
                    [
                        MLIROp.SCFOp(For(induction, lower, upper, step, List.collect transform body))
                    ]
                | MLIROp.SCFOp(IndexSwitch(selector, cases, fallback, results)) ->
                    [
                        MLIROp.SCFOp(
                            IndexSwitch(
                                selector,
                                List.map (fun (tag, body) -> tag, List.collect transform body) cases,
                                List.collect transform fallback,
                                results
                            )
                        )
                    ]
                | MLIROp.HWOp(HWModule(name, inputs, outputs, body)) ->
                    [ MLIROp.HWOp(HWModule(name, inputs, outputs, List.collect transform body)) ]
                | MLIROp.SMTOp(SMTSolver body) -> [ MLIROp.SMTOp(SMTSolver(List.collect transform body)) ]
                | MLIROp.Block(label, body) -> [ MLIROp.Block(label, body |> List.collect transform) ]
                | MLIROp.Region body -> [ MLIROp.Region(body |> List.collect transform) ]
                | operation -> [ operation ]

            let realized = input.Operations |> List.collect transform

            if
                realized
                |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
                |> List.exists (function
                    | MLIROp.NativeEntrySlotDecl _
                    | MLIROp.NativeEntrySlotStore _
                    | MLIROp.NativeEntrySlotLoad _ -> true
                    | _ -> false)
            then
                refuse "a compiler storage placeholder escaped target realization"

            Ok
                { input with
                    Operations = realized
                }
    with error ->
        Error error.Message
