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

type RealizationError = string

module private Result =
    let bind f r = Microsoft.FSharp.Core.Result.bind f r
    let map f r = Microsoft.FSharp.Core.Result.map f r
    let mapError f r = Microsoft.FSharp.Core.Result.mapError f r
    let isOk r = Microsoft.FSharp.Core.Result.isOk r
    let bindError (f: 'E1 -> Result<'T, 'E2>) (r: Result<'T, 'E1>) : Result<'T, 'E2> =
        match r with
        | Ok v -> Ok v
        | Error e -> f e

type private ResultBuilder() =
    member _.Return(x) = Ok x
    member _.ReturnFrom(m: Result<'T, 'E>) = m
    member _.Bind(m: Result<'T, 'E>, f: 'T -> Result<'U, 'E>) = Result.bind f m
    member _.Zero() = Ok ()
    member _.Combine(a: Result<unit, 'E>, f: unit -> Result<'T, 'E>) =
        match a with
        | Ok () -> f ()
        | Error e -> Error e
    member _.Delay(f: unit -> Result<'T, string>) = f
    member _.Run(f: unit -> Result<'T, string>) =
        try f ()
        with error -> Error error.Message
    member _.TryFinally(body: unit -> Result<'T, 'E>, compensation: unit -> unit) =
        try body () finally compensation ()
    member _.While(guard: unit -> bool, body: unit -> Result<unit, 'E>) =
        let mutable state = Ok ()
        while Result.isOk state && guard () do
            state <- body ()
        state
    member this.For(sequence: seq<'T>, body: 'T -> Result<unit, 'E>) =
        use enumerator = sequence.GetEnumerator()
        this.While((fun () -> enumerator.MoveNext()), (fun () -> body enumerator.Current))

let private result = ResultBuilder()

let private mapList (f: 'T -> Result<'U, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f head with
            | Ok value -> loop (value :: acc) tail
            | Error err -> Error err
    loop [] items

let private mapListIndexed (f: int -> 'T -> Result<'U, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop index acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f index head with
            | Ok value -> loop (index + 1) (value :: acc) tail
            | Error err -> Error err
    loop 0 [] items

let private chooseListIndexed (f: int -> 'T -> Result<'U option, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop index acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f index head with
            | Ok (Some value) -> loop (index + 1) (value :: acc) tail
            | Ok None -> loop (index + 1) acc tail
            | Error err -> Error err
    loop 0 [] items

let private collectList (f: 'T -> Result<'U list, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc |> List.concat)
        | head :: tail ->
            match f head with
            | Ok values -> loop (values :: acc) tail
            | Error err -> Error err
    loop [] items

let private iterList (f: 'T -> Result<unit, 'E>) (items: 'T list) : Result<unit, 'E> =
    let rec loop = function
        | [] -> Ok ()
        | head :: tail ->
            match f head with
            | Ok () -> loop tail
            | Error err -> Error err
    loop items

let private requireOption (error: string) (opt: 'T option) : Result<'T, string> =
    match opt with
    | Some value -> Ok value
    | None -> Error error

/// Lower MLIR to LLVM IR using mlir-opt and mlir-translate
let lowerToLLVMWithOwner owner (mlirPath: string) (llvmPath: string) (triple: string) (pointerBits: int option) : Result<unit, RealizationError> =
    // Set index width BEFORE converting memrefs/functions. A late LLVM
    // target triple cannot repair already materialized i64 descriptors.
    // The width is the declared core's Pointer dimension, never assumed.
    match pointerBits with
    | None ->
        Error (sprintf "PSG settlement (platform resolution) did not settle the Pointer width for LLVM lowering of target %s: the declared core has no Pointer dimension, so no index bitwidth can be selected" triple)
    | Some width ->
        result {
            let isCortexM = triple.StartsWith("thumbv8m.main-") || triple.StartsWith("thumbv7em-")
            let isXtensa = triple.StartsWith("xtensa")
            if (isCortexM || isXtensa) && width <> 32 then
                return! Error "MLIR lowering failed: This MCU target requires a declared 32-bit Pointer dimension."
            let! source =
                try Ok (File.ReadAllText mlirPath)
                with ex -> Error ("MLIR lowering failed: " + ex.Message)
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
            if brace < 0 then
                return! Error "MLIR lowering failed: Expected an MLIR module."
            do!
                try
                    File.WriteAllText(targetedPath, source.Substring(0, brace).TrimEnd() + attributes + source.Substring(brace))
                    Ok ()
                with ex -> Error ("MLIR lowering failed: " + ex.Message)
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
                (if source.Contains("async.execute ") then
                    ["async-to-async-runtime"; "async-runtime-ref-counting"; "convert-async-to-llvm"] else [])
                @ [ indexPass "finalize-memref-to-llvm"; "expand-strided-metadata"; indexPass "finalize-memref-to-llvm"
                    "convert-scf-to-cf"; "convert-cf-to-llvm"
                    indexPass "convert-index-to-llvm"; indexPass "convert-func-to-llvm"
                    indexPass "convert-arith-to-llvm"
                    "reconcile-unrealized-casts"; "canonicalize" ]
            let pipeline = "builtin.module(" + String.concat "," passes + ")"
            let! optimized =
                Composer.Hosting.Tool.runSynchronously owner (Composer.Hosting.ToolRequest.create "mlir-opt" ["--pass-pipeline=" + pipeline; mlirPath])
                |> Result.mapError (fun msg -> "MLIR lowering failed: " + msg)
            if optimized.ExitCode <> 0 then
                return! Error (sprintf "mlir-opt failed: %s" optimized.StandardError)
            let request = { Composer.Hosting.ToolRequest.create "mlir-translate" ["--mlir-to-llvmir"] with StandardInput = Some optimized.StandardOutput }
            let! translated =
                Composer.Hosting.Tool.runSynchronously owner request
                |> Result.mapError (fun msg -> "MLIR lowering failed: " + msg)
            if translated.ExitCode <> 0 then
                return! Error (sprintf "mlir-translate failed: %s" translated.StandardError)
            do!
                try
                    File.WriteAllText(llvmPath, translated.StandardOutput)
                    Ok ()
                with ex -> Error ("MLIR lowering failed: " + ex.Message)
            return ()
        }

let lowerToLLVM mlirPath llvmPath triple pointerBits =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> lowerToLLVMWithOwner owner mlirPath llvmPath triple pointerBits)

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Alex.Dialects.Core.Serialize
open Core.Types.Pipeline

// Every SSA name an operation mentions, as a result or an operand, read from the typed
// operation value itself (nested regions included); no operation text is parsed. It pins
// a value to its exact producer and consumer positions within one emitted body. The walk
// fails closed: opaque MLIR text (`RawMLIR`) can name any SSA invisibly and is refused in
// a checked body, and a value of a kind the walk does not understand is refused rather
// than skipped. Leaves are SSA names, text, numbers and enumerations; containers are
// unions, records, tuples, sequences and key/value pairs.
let rec internal typedValueMentions (value: obj) : Result<SSA list, RealizationError> =
    match value with
    | null -> Ok []
    | :? SSA as ssa -> Ok [ssa]
    | :? MLIROp as operation when (match operation with MLIROp.RawMLIR _ -> true | _ -> false) ->
        Error "Environment artifact correspondence: Checked body holds opaque MLIR text; only typed portable operations are admitted."
    | :? string -> Ok []
    | :? System.Collections.IEnumerable as items ->
        collectList typedValueMentions [ for item in items -> item ]
    | _ ->
        let ty = value.GetType()
        if ty.IsPrimitive || ty.IsEnum || ty = typeof<bigint> || ty = typeof<decimal> then Ok []
        elif FSharp.Reflection.FSharpType.IsUnion ty then FSharp.Reflection.FSharpValue.GetUnionFields(value, ty) |> snd |> Array.toList |> collectList typedValueMentions
        elif FSharp.Reflection.FSharpType.IsRecord ty then FSharp.Reflection.FSharpValue.GetRecordFields value |> Array.toList |> collectList typedValueMentions
        elif FSharp.Reflection.FSharpType.IsTuple ty then FSharp.Reflection.FSharpValue.GetTupleFields value |> Array.toList |> collectList typedValueMentions
        elif ty.IsGenericType && ty.GetGenericTypeDefinition() = typedefof<System.Collections.Generic.KeyValuePair<_, _>> then
            [ ty.GetProperty("Key").GetValue value; ty.GetProperty("Value").GetValue value ] |> collectList typedValueMentions
        else Error (sprintf "Environment artifact correspondence: Checked body holds a value of type %s outside the typed operation vocabulary." ty.FullName)


/// The one selected-backend carrier recipe. The observer queries these same
/// target fields against the actual linked data layout; neither consumer owns
/// another source placement rule.
[<RequireQualifiedAccess>]
type ResourceField = Tag of int | BytePadding of int | OpaquePointer

type ResourceCarrier = { Fields: ResourceField list; PayloadIndex: int }

let internal resourceCarrier (model: ResourceConversionModel) : Result<ResourceCarrier, RealizationError> =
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
let private resourceRenderer (context: BackEndContext) (source: BackEndInput) (operation: MLIROp) : Result<string, string> =
    let refuse reason = Error ("LLVM resource realization: " + reason)
    result {
        let! catalog =
            match source.Catalog with
            | Some c -> Ok c
            | None -> refuse "the current source catalog is absent"
        let revision = Alex.Correspondence.graph catalog.Scope
        let boundary = revision.Emission.Boundary
        let! evidence =
            match boundary.ResourceEvidence with
            | Some e -> Ok e
            | None -> refuse "the current independent source resource evidence is absent"
        if Set.ofList evidence.Accesses <> Set.ofSeq boundary.ResourceAccesses.Keys
           || evidence.Accesses.Length <> boundary.ResourceAccesses.Count then
            return! refuse "the issued resource access census differs from the current independent source evidence"
        let original = OperationStructure.flatten source.Operations
        let requireCitizen citizen =
            match revision.CurrentClaims.TryFind citizen, catalog.Proof with
            | Some current, Some proof when List.contains current revision.Obligations ->
                match proof.Source with
                | Some receipt when List.contains current receipt.Obligations -> Ok current
                | _ -> refuse "a resource claim has no exact current source checker receipt"
            | _ -> refuse "a resource conversion or cleanup claim is absent from the current required proof inventory"
        let resourceDeclaration identity =
            match boundary.ResourceDeclarations.TryFind identity with
            | Some declaration when declaration.Identity = identity -> Ok declaration
            | _ -> refuse "the original resource declaration is absent"
        let currentImport identity =
            match boundary.Imports.TryFind identity with
            | Some imp -> Ok imp
            | None -> refuse "the original resource import is absent"
        let acquisition site =
            result {
                match boundary.Calls.TryFind site with
                | Some call when call.Site = site && call.Entry.IsNone && call.ResultAdaptation.IsNone ->
                    match call.Resource with
                    | Some(BoundaryResourceUse.AcquireNullable resource) ->
                        let! declaration = resourceDeclaration resource.Declaration
                        let! imported = currentImport call.Import
                        if imported.Binding <> declaration.Acquisition
                           || imported.Result <> Some(BoundaryScalar.ResourceHandle(resource.Declaration, true))
                           || call.Result <> imported.Result then
                            return! refuse "the acquisition differs from its original direct import and nullable result"
                        let! convOb = requireCitizen resource.Conversion
                        let! conversion =
                            match convOb.Body with
                            | ObligationBody.ResourceConversion model -> Ok model
                            | _ -> refuse "the conversion citizen has a different required proof body"
                        let! cleanOb = requireCitizen resource.Cleanup
                        let! cleanup =
                            match cleanOb.Body with
                            | ObligationBody.ResourceCleanup model -> Ok model
                            | _ -> refuse "the cleanup citizen has a different required proof body"
                        if conversion.Acquisition <> site || conversion.Declaration <> resource.Declaration
                           || conversion.Import <> call.Import || conversion.OptionType <> declaration.ResultType
                           || conversion.HandleType <> declaration.HandleType || conversion.PointerBits <> declaration.PointerBits
                           || conversion.Core <> evidence.Core
                           || conversion.SelectedPointerBits <> conversion.PointerBits
                           || cleanup.Acquisition <> site || cleanup.Declaration <> resource.Declaration
                           || cleanup.Release <> declaration.Release || cleanup.Conversion <> resource.Conversion
                           || cleanup.ConversionModel <> conversion then
                            return! refuse "the current proof bodies differ from the exact acquisition, declaration or conversion arms"
                        if source.PointerBits <> Ok conversion.SelectedPointerBits
                           || context.TargetPointerBits <> Some conversion.SelectedPointerBits then
                            return! refuse "the selected target differs from the source-proved resource pointer width"
                        return call, resource, declaration, imported, conversion, cleanup
                    | _ -> return! refuse "the original call has no nullable acquisition account"
                | _ -> return! refuse "the original direct acquisition is absent"
            }
        let layout site =
            result {
                let! _, resource, declaration, _, model, _ = acquisition site
                let! tagType =
                    match SettledScalar.tryType resource.Tag with
                    | Some(TInt(IntWidth bits) as ty) when bits = model.TagBits -> Ok ty
                    | _ -> refuse "the tag differs from its exact source discriminant carrier"
                let! representation =
                    Alex.CodeGeneration.TypeMapping.valueTypeAt revision site
                    |> Result.bindError refuse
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
                        let! carrier = resourceCarrier model |> Result.bindError refuse
                        return representation, resourceCarrierType carrier, tagType, carrier.PayloadIndex, model
                    | _ -> return! refuse "the opaque payload differs from its original source placement or handle carrier"
                | _ -> return! refuse "the resource Option differs from its exact source union placement"
            }
        let access site kind (sourceValue: Val) =
            result {
                let! row =
                    match boundary.ResourceAccesses.TryFind site with
                    | Some r -> Ok r
                    | None -> refuse "an original resource read has no current access account"
                do! BoundaryAbi.resourceAccessAt boundary site row.Source kind |> Result.map ignore |> Result.bindError refuse
                let! _, _, declaration, _, _, cleanup = acquisition row.Acquisition
                if Ok sourceValue.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision row.Source then
                    return! refuse "the resource read operand differs from its exact source subject representation"
                return row, declaration, cleanup
            }
        let valueName (value: Val) = ssaToString value.SSA
        if not (List.contains operation original) then
            return! refuse "resource intent differs from its original witnessed operation"
        match operation with
        | ResourceImport imported ->
            let! currentImp = currentImport imported.Identity
            if currentImp <> imported then
                return! refuse "the deferred import differs from the complete current source import inventory"
            let ids =
                (List.map snd imported.Parameters @ Option.toList imported.Result)
                |> List.choose (function BoundaryScalar.ResourceHandle(identity, _) -> Some identity | _ -> None)
                |> List.distinct
            let! declaration =
                match ids with
                | [identity] -> resourceDeclaration identity
                | _ -> refuse "a resource import has no unique original resource declaration"
            let parameter scalar =
                match scalar with
                | BoundaryScalar.ResourceHandle(identity, false) when identity = declaration.Identity -> Ok "!llvm.ptr"
                | BoundaryScalar.Integer _ | BoundaryScalar.Boolean ->
                    BoundaryAbi.scalarType scalar |> Result.bind (typeToString source.PointerBits) |> Result.bindError refuse
                | _ -> refuse "the resource import has an unsupported native parameter"
            let! resStr =
                match imported.Result with
                | Some(BoundaryScalar.ResourceHandle(identity, true)) when
                    identity = declaration.Identity && imported.Binding = declaration.Acquisition -> Ok "!llvm.ptr"
                | None when imported.Binding = declaration.Release -> Ok "()"
                | Some(BoundaryScalar.Integer(32, true)) when imported.Binding = declaration.Release -> Ok "i32"
                | _ -> refuse "the resource import differs from the acquisition/release ABI"
            let! paramStrs = imported.Parameters |> mapList (snd >> parameter)
            return sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) (String.concat ", " paramStrs) resStr
        | ResourceCall(site, arguments, callResult) ->
            let! call =
                match boundary.Calls.TryFind site with
                | Some c -> Ok c
                | None -> refuse "the current resource call is absent"
            if call.Entry.IsSome || call.Arguments.Length <> arguments.Length then
                return! refuse "resource calls require their original direct ordered actual vector"
            do!
                List.zip call.Arguments arguments
                |> iterList (fun (operand, value) ->
                    let expected =
                        match operand.Abi with
                        | BoundaryScalar.ResourceHandle _ -> Alex.CodeGeneration.TypeMapping.valueTypeAt revision operand.Actual
                        | scalar -> BoundaryAbi.scalarType scalar
                    if Ok value.Type <> expected then refuse "a resource actual differs from its source carrier"
                    else Ok ())
            match call.Resource, callResult with
            | Some(BoundaryResourceUse.AcquireNullable _), Some resVal ->
                let! _, _, _, imported, _, _ = acquisition site
                let! representation, targetType, tagType, payloadIndex, model = layout site
                if resVal.Type <> representation then
                    return! refuse "the converted result differs from its source Option carrier"
                let arm nonnull =
                    match model.Arms |> List.filter (fun arm -> arm.NativeNonNull = nonnull) with
                    | [arm] -> Ok arm
                    | _ -> refuse "the source conversion lacks its exact native alternatives"
                let! none = arm false
                let! some = arm true
                if none.CaseOrdinal <> model.NoneCase || none.PayloadOrigin.IsSome
                   || some.CaseOrdinal <> model.SomeCase || some.PayloadOrigin <> Some site then
                    return! refuse "the actual native alternatives differ from the source conversion arms"
                let prefix = sprintf "%%__clef_resource_%d" (NodeId.value site)
                let! tag = typeToString source.PointerBits tagType |> Result.bindError refuse
                let nativeArguments = arguments |> List.map valueName |> String.concat ", "
                let! argTypeList = arguments |> mapList (fun value -> typeToString source.PointerBits value.Type |> Result.bindError refuse)
                let argumentTypes = String.concat ", " argTypeList
                return String.concat "\n" [
                    sprintf "%s_native = llvm.call @%s(%s) : (%s) -> !llvm.ptr" prefix (symbolName imported.Symbol) nativeArguments argumentTypes
                    sprintf "%s_null = llvm.mlir.zero : !llvm.ptr" prefix
                    sprintf "%s_nonnull = llvm.icmp \"ne\" %s_native, %s_null : !llvm.ptr" prefix prefix prefix
                    sprintf "%s_none = arith.constant %d : %s" prefix none.CaseOrdinal tag
                    sprintf "%s_some = arith.constant %d : %s" prefix some.CaseOrdinal tag
                    sprintf "%s_tag = arith.select %s_nonnull, %s_some, %s_none : %s" prefix prefix prefix prefix tag
                    sprintf "%s_aggregate = llvm.mlir.undef : %s" prefix targetType
                    sprintf "%s_tagged = llvm.insertvalue %s_tag, %s_aggregate[0] : %s" prefix prefix prefix targetType
                    sprintf "%s = llvm.insertvalue %s_native, %s_tagged[%d] : %s" (valueName resVal) prefix prefix payloadIndex targetType ]
            | Some(BoundaryResourceUse.ReleaseOwned release), releaseResult ->
                let! _, _, declaration, _, _, cleanup = acquisition release.Acquisition
                let! imported = currentImport call.Import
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
                    let! row, _, _ = access operand.Actual kind value
                    if row.Acquisition <> release.Acquisition || row.Cleanup <> release.Cleanup
                       || not (cleanup.Points |> List.exists (fun point ->
                           point.Site = site && point.Port = EvaluationPort.Exit
                           && point.Event = Some(ResourceFlowEvent.Release(operand.Actual, declaration.Release)))) then
                        return! refuse "the release differs from its current completed event and handle lineage"
                    match releaseResult with
                    | None ->
                        return sprintf "llvm.call @%s(%s) : (!llvm.ptr) -> ()" (symbolName imported.Symbol) (valueName value)
                    | Some raw ->
                        return sprintf "%s = llvm.call @%s(%s) : (!llvm.ptr) -> i32" (valueName raw) (symbolName imported.Symbol) (valueName value)
                | _ -> return! refuse "the release lacks its exact unary nonnull handle actual"
            | _ -> return! refuse "the call has no exact resource conversion/release result account"
        | ResourceOptionTag(site, sourceValue, None) ->
            let! row, _, _ = access site BoundaryResourceAccessKind.OptionTag sourceValue
            let! representation, _, _, _, _ = layout row.Acquisition
            if sourceValue.Type <> representation then
                return! refuse "the selected match has a different original Option carrier"
            match revision.Nodes.TryFind site with
            | Some { Kind = SemanticKind.CaseElimination(_, [_]) } ->
                return sprintf "// source-selected resource match %d" (NodeId.value site)
            | _ -> return! refuse "an unused tag result requires the original source-selected singleton match"
        | ResourceOptionTag(site, sourceValue, Some resVal) ->
            let! row, _, _ = access site BoundaryResourceAccessKind.OptionTag sourceValue
            let! representation, targetType, tagType, _, _ = layout row.Acquisition
            if sourceValue.Type <> representation || resVal.Type <> tagType then
                return! refuse "the resource discriminant differs from its current source carrier"
            return sprintf "%s = llvm.extractvalue %s[0] : %s" (valueName resVal) (valueName sourceValue) targetType
        | ResourceOptionPayload(site, sourceValue, resVal) ->
            let! row, _, _ = access site BoundaryResourceAccessKind.OptionPayload sourceValue
            let! representation, targetType, _, payloadIndex, model = layout row.Acquisition
            if sourceValue.Type <> representation || Ok resVal.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision site then
                return! refuse "the resource payload differs from its current source carrier"
            if row.Selection.IsEmpty || not (row.Selection |> List.exists (fun selection -> selection.CaseOrdinal = Some model.SomeCase)) then
                return! refuse "the opaque payload lacks its actual source nonnull case selection"
            return sprintf "%s = llvm.extractvalue %s[%d] : %s" (valueName resVal) (valueName sourceValue) payloadIndex targetType
        | ResourceAlias(site, sourceValue) ->
            let! row, _, _ = access site BoundaryResourceAccessKind.ImmutableAlias sourceValue
            if Ok sourceValue.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision site then
                return! refuse "the immutable alias changes its original resource representation"
            return sprintf "// exact immutable resource alias %d from %d" (NodeId.value site) (NodeId.value row.Source)
        | _ -> return! refuse "an unsupported operation requested resource realization"
    }

let internal renderResourceOperation (context: BackEndContext) (source: BackEndInput) operation : Result<string, RealizationError> =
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
    (slots: OptionalEntrySlot list) : Result<(int * string * string) list, string> =
    let refuse reason = Error (refusePrefix + reason)
    result {
        let! expectedSlots =
            call.Arguments
            |> chooseListIndexed (fun ordinal operand ->
                match operand.OptionalEntry with
                | None -> Ok None
                | Some choice ->
                    match choice with
                    | BoundaryOptionalEntryChoice.Direct selected ->
                        match selected.CaseOrdinal with
                        | 0 ->
                            BoundaryAbi.optionalEntryAbsenceConversionAt revision call ordinal operand
                            |> Result.bindError refuse
                            |> Result.map (fun (selected, _, model, _) -> Some (ordinal, Choice1Of2(selected, Choice2Of2 model)))
                        | _ ->
                            BoundaryAbi.optionalEntryConversionAt revision call ordinal operand
                            |> Result.bindError refuse
                            |> Result.map (fun (selected, _, model) -> Some (ordinal, Choice1Of2(selected, Choice1Of2 model)))
                    | BoundaryOptionalEntryChoice.Conditional _ ->
                        BoundaryAbi.optionalEntryConditionalAt revision call ordinal operand
                        |> Result.bindError refuse
                        |> Result.map (fun (selection, tagProjection, selectedRow, whenTrueIsSome, (presentSelected, _, presentModel), (absentSelected, _, _, _)) ->
                            Some (ordinal, Choice2Of2(selection, tagProjection, selectedRow, whenTrueIsSome, presentSelected, presentModel, absentSelected))))
        if List.map fst expectedSlots <> List.map _.Ordinal slots then
            return! refuse "the optional slot inventory differs from the exact original receiver ordinals"
        return!
            List.zip expectedSlots slots
            |> mapList (fun ((ordinal, plan), slot) ->
                result {
                    let operand = call.Arguments[ordinal]
                    let originalValue = arguments[ordinal]
                    if slot.Ordinal <> ordinal
                       || operand.Adaptation.IsSome
                       || Ok originalValue.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision operand.Actual then
                        return! refuse "the optional slot changed its exact case, citizen, Option operand or canonical closed code"
                    let name = sprintf "%%__clef_optional_%d_%d" (NodeId.value call.Site) ordinal
                    let! text =
                        match plan, slot.Choice with
                        | Choice1Of2(selected, model), OptionalEntrySlotChoice.Direct arm ->
                            if arm.CaseOrdinal <> selected.CaseOrdinal || arm.Claim <> selected.Obligation then
                                refuse "the optional slot changed its exact case, citizen, Option operand or canonical closed code"
                            else
                                match model, arm.CaseOrdinal, arm.Code with
                                | Choice1Of2 model, 1, Some code ->
                                    result {
                                        let! _, symbol, signature =
                                            Alex.Patterns.FunctionPointerPatterns.closedFunctionAddress revision model.Formation
                                            |> Result.bindError refuse
                                        let constants = original |> List.choose (function
                                            | MLIROp.FuncOp(FuncConstant(ssa, target, ty)) when
                                                ssa = code.SSA && target = symbol && ty = signature -> Some ssa
                                            | _ -> None)
                                        if code.Type <> signature || constants.Length <> 1 then
                                            return! refuse "the optional slot changed its canonical closed code"
                                        let! sigStr = typeToString pointerBits signature |> Result.bindError refuse
                                        return sprintf "%s = builtin.unrealized_conversion_cast %s : %s to !llvm.ptr"
                                            name (ssaToString code.SSA) sigStr
                                    }
                                | Choice2Of2 _, 0, None -> Ok (sprintf "%s = llvm.mlir.zero : !llvm.ptr" name)
                                | _ -> refuse "the optional slot code presence differs from its exact case and source-plan body"
                        | Choice2Of2(selection, tagProjection, selectedRow, whenTrueIsSome, presentSelected, presentModel, absentSelected),
                          OptionalEntrySlotChoice.Conditional(actualSelection, tag, whenTrue, whenFalse) ->
                            result {
                                let! expectedTagType =
                                    Alex.CodeGeneration.TypeMapping.valueTypeAt revision tagProjection
                                    |> Result.bindError refuse
                                if actualSelection <> selection
                                   || tag.Type <> expectedTagType
                                   || (match tag.Type with TInt(IntWidth _) -> false | _ -> true) then
                                    return! refuse "the conditional optional slot changed its exact selection or tag carrier"
                                let presentArm, absentArm =
                                    if whenTrueIsSome then whenTrue, whenFalse
                                    else whenFalse, whenTrue
                                if presentArm.CaseOrdinal <> 1 || presentArm.Claim <> presentSelected.Obligation
                                   || absentArm.CaseOrdinal <> 0 || absentArm.Claim <> absentSelected.Obligation then
                                    return! refuse "the optional slot changed its exact case, citizen, Option operand or canonical closed code"
                                match presentArm.Code, absentArm.Code with
                                | Some code, None ->
                                    let! _, symbol, signature =
                                        Alex.Patterns.FunctionPointerPatterns.closedFunctionAddress revision presentModel.Formation
                                        |> Result.bindError refuse
                                    let expectedCode =
                                        { SSA = Alex.Traversal.Values.aggregateComponent call.Site selectedRow.Slot ordinal 14
                                          Type = signature }
                                    let constants = original |> List.choose (function
                                        | MLIROp.FuncOp(FuncConstant(ssa, target, ty)) when
                                            ssa = code.SSA && target = symbol && ty = signature -> Some ssa
                                        | _ -> None)
                                    if code <> expectedCode || constants.Length <> 1 then
                                        return! refuse "the optional slot changed its canonical closed code"
                                    let! tagTy = typeToString pointerBits tag.Type |> Result.bindError refuse
                                    let! sigStr = typeToString pointerBits signature |> Result.bindError refuse
                                    return String.concat "\n" [
                                        sprintf "%s_code = builtin.unrealized_conversion_cast %s : %s to !llvm.ptr"
                                            name (ssaToString code.SSA) sigStr
                                        sprintf "%s_null = llvm.mlir.zero : !llvm.ptr" name
                                        sprintf "%s_some = arith.constant 1 : %s" name tagTy
                                        sprintf "%s_cond = arith.cmpi eq, %s, %s_some : %s" name (ssaToString tag.SSA) name tagTy
                                        sprintf "%s = llvm.select %s_cond, %s_code, %s_null : i1, !llvm.ptr" name name name name
                                    ]
                                | _ -> return! refuse "the optional slot code presence differs from its exact case and source-plan body"
                            }
                        | _ -> refuse "the optional slot choice differs from its published source account"
                    return ordinal, name, text
                })
    }

/// Realize the source-selected code or absence. The Option actual and per-use
/// citizen remain explicit in the original neutral operation.
let internal optionalEntryRenderer (context: BackEndContext) (source: BackEndInput) operation : Result<string, RealizationError> =
    let refuse reason = Error ("LLVM optional entry realization: " + reason)
    result {
        let! catalog =
            match source.Catalog with
            | Some c -> Ok c
            | None -> refuse "the current source catalog is absent"
        let revision = Alex.Correspondence.graph catalog.Scope
        let boundary = revision.Emission.Boundary
        let original = OperationStructure.flatten source.Operations
        if not (List.contains operation original) then
            return! refuse "the intent differs from its original witnessed operation"
        if source.PointerBits <> Ok 64 || context.TargetPointerBits <> Some 64 then
            return! refuse "the source-declared and selected pointer dimensions are not the admitted 64-bit profile"
        let currentImport identity =
            match boundary.Imports.TryFind identity with
            | Some imp -> Ok imp
            | None -> refuse "the current receiving import is absent"
        let nativeType = function
            | BoundaryScalar.Entry _ -> Ok "!llvm.ptr"
            | scalar -> BoundaryAbi.scalarType scalar |> Result.bind (typeToString source.PointerBits) |> Result.bindError refuse
        let parameters (imported: BoundaryImport) =
            imported.Parameters |> mapList (snd >> nativeType) |> Result.map (String.concat ", ")
        let results (imported: BoundaryImport) =
            match imported.Result with
            | None -> Ok "()"
            | Some scalar -> nativeType scalar
        match operation with
        | MLIROp.FuncOp(BoundaryFuncDecl(imported, actualParameters, actualResults)) ->
            let! currentImp = currentImport imported.Identity
            if currentImp <> imported || imported.CallingConvention <> "CDecl"
               || Ok actualParameters <> BoundaryAbi.parametersIn boundary imported
               || Ok actualResults <> BoundaryAbi.results imported then
                return! refuse "the declaration differs from its complete current source signature"
            let calls = boundary.Calls.Values |> Seq.filter (fun call -> call.Import = imported.Identity) |> Seq.toList
            if calls.IsEmpty || (calls |> List.exists (fun call ->
                not (call.Arguments |> List.exists (fun argument -> argument.OptionalEntry.IsSome)))) then
                return! refuse "the receiving import mixes optional and ordinary call pathways"
            let! paramStr = parameters imported
            let! resStr = results imported
            return sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) paramStr resStr
        | OptionalEntryCall(site, arguments, slots, actualResults) ->
            let! call =
                match boundary.Calls.TryFind site with
                | Some c -> Ok c
                | None -> refuse "the current source call is absent"
            let! imported = currentImport call.Import
            if call.Entry.IsSome || call.Resource.IsSome || call.Result <> imported.Result
               || imported.CallingConvention <> "CDecl" || arguments.Length <> call.Arguments.Length
               || (call.Arguments |> List.map (fun operand -> operand.Formal, operand.Abi)) <> imported.Parameters
               || Ok (actualResults |> List.map _.Type) <> BoundaryAbi.results imported then
                return! refuse "the direct call differs from its original full ordered signature"
            if call.Arguments |> List.exists (fun operand ->
                operand.OptionalEntry.IsNone && match operand.Abi with BoundaryScalar.Entry _ -> true | _ -> false) then
                return! refuse "the first optional entry profile does not mix optional and plain callback operands"
            if slots.IsEmpty then
                return! refuse "the optional slot inventory differs from the exact original receiver ordinals"
            let! converted = convertOptionalEntrySlots "LLVM optional entry realization: " source.PointerBits revision original call arguments slots
            do!
                call.Arguments
                |> List.mapi (fun ordinal operand -> ordinal, operand)
                |> iterList (fun (ordinal, operand) ->
                    if operand.OptionalEntry.IsNone && Ok arguments[ordinal].Type <> BoundaryAbi.scalarTypeIn boundary operand.Abi then
                        refuse "an ordinary operand changed its published native carrier"
                    else Ok ())
            let actualArguments = arguments |> List.mapi (fun ordinal value ->
                converted |> List.tryPick (fun (position, name, _) -> if position = ordinal then Some name else None)
                |> Option.defaultValue (ssaToString value.SSA)) |> String.concat ", "
            let! assignment =
                match actualResults with
                | [] -> Ok ""
                | [value] -> Ok (ssaToString value.SSA + " = ")
                | _ -> refuse "the optional call has more than one native result"
            let! paramStr = parameters imported
            let! resStr = results imported
            return String.concat "\n" ((converted |> List.map (fun (_, _, text) -> text)) @
                [sprintf "%sllvm.call @%s(%s) : (%s) -> %s" assignment (symbolName imported.Symbol)
                    actualArguments paramStr resStr])
        | _ -> return! refuse "an unsupported operation requested optional entry realization"
    }

/// Realize the exact source-issued mutable borrow, retaining the caller's
/// descriptor offset and actual count. Pointer spelling stays in this backend.
let private writableRenderer (context: BackEndContext) (source: BackEndInput) operation : Result<string, string> =
    let refuse reason = Error ("LLVM writable boundary realization: " + reason)
    result {
        let! catalog =
            match source.Catalog with
            | Some c -> Ok c
            | None -> refuse "the current source catalog is absent"
        let revision = Alex.Correspondence.graph catalog.Scope
        let boundary = revision.Emission.Boundary
        if source.PointerBits <> Ok 64 || context.TargetPointerBits <> Some 64 then
            return! refuse "the first writable profile requires the source-declared and selected 64-bit pointer dimension"
        let signature (imported: BoundaryImport) =
            match BoundaryAdmission.writableSignature imported with
            | Some s -> Ok s
            | None -> refuse "the writable profile requires byte buffer/count or signed-32 scalar/buffer/count with its declared result"
        let nativeParameters (imported: BoundaryImport) =
            imported.Parameters
            |> mapList (function
                | _, BoundaryScalar.WritableBytes _ -> Ok "!llvm.ptr"
                | _, BoundaryScalar.Integer(bits, _) -> Ok (sprintf "i%d" bits)
                | _ -> refuse "the admitted writable signature contains an unrealized native parameter")
            |> Result.map (String.concat ", ")
        let currentImport identity =
            match boundary.Imports.TryFind identity with
            | Some imp -> Ok imp
            | None -> refuse "the exact source import is absent"
        match operation with
        | MLIROp.FuncOp(BoundaryFuncDecl(imported, parameters, results)) ->
            let! current = currentImport imported.Identity
            if current <> imported || Ok parameters <> BoundaryAbi.parametersIn boundary imported || Ok results <> BoundaryAbi.results imported then
                return! refuse "the writable declaration differs from its original neutral signature"
            let! _ = signature imported
            let! paramStr = nativeParameters imported
            let resultType = if imported.Result.IsNone then "()" else "i64"
            return sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) paramStr resultType
        | WritableBufferCall(site, arguments, callResult) ->
            let! call =
                match boundary.Calls.TryFind site with
                | Some c -> Ok c
                | None -> refuse "the exact source call is absent"
            let! imported = currentImport call.Import
            let! declaration, bufferOrdinal, countOrdinal = signature imported
            let! borrow =
                match boundary.WritableBufferUses.TryFind(site, bufferOrdinal) with
                | Some b -> Ok b
                | None -> refuse "the exact source buffer use is absent"
            if call.Site <> site || call.Entry.IsSome || call.Resource.IsSome || call.Result <> imported.Result
               || (call.Result.IsNone && call.ResultAdaptation.IsSome)
               || Ok (callResult |> Option.toList |> List.map (fun (value: Val) -> value.Type)) <> BoundaryAbi.results imported
               || borrow.Call <> site || borrow.Declaration <> declaration || borrow.Parameter <> bufferOrdinal || borrow.CountParameter <> countOrdinal
               || (call.Arguments |> List.map (fun argument -> argument.Formal, argument.Abi)) <> imported.Parameters
               || arguments.Length <> call.Arguments.Length || Ok (List.map (fun (value: Val) -> value.Type) arguments) <> BoundaryAbi.parametersIn boundary imported then
                return! refuse "the direct invocation differs from its original ordered byte buffer/count account"
            match List.tryItem bufferOrdinal call.Arguments, List.tryItem countOrdinal call.Arguments,
                  List.tryItem bufferOrdinal arguments with
            | Some buffer, Some count, Some bufferValue when
                buffer.Actual = borrow.Buffer && count.Actual = borrow.Count && buffer.Adaptation.IsNone ->
                let prefix = sprintf "%%__clef_writable_%d" (NodeId.value site)
                let resultPrefix = callResult |> Option.map (fun value -> ssaToString value.SSA + " = ") |> Option.defaultValue ""
                let resultType = if callResult.IsNone then "()" else "i64"
                let nativeArguments =
                    arguments
                    |> List.mapi (fun ordinal value ->
                        if ordinal = bufferOrdinal then prefix + "_pointer" else ssaToString value.SSA)
                    |> String.concat ", "
                let! paramStr = nativeParameters imported
                return String.concat "\n" (
                    extractBufferPointerLines prefix bufferValue.SSA
                    @ [ sprintf "%sllvm.call @%s(%s) : (%s) -> %s"
                            resultPrefix (symbolName imported.Symbol) nativeArguments paramStr resultType ])
            | _ -> return! refuse "the buffer/count actuals differ from their exact current source incidence"
        | _ -> return! refuse "an unsupported operation requested writable boundary realization"
    }

/// Realize source-published read-only byte crossings, buffer absence options,
/// borrowed result views, and mixed boundary buffer calls.
/// The renderer and native stack census share the same source-selected option
/// container geometry. This accounts for target storage introduced by the typed
/// borrowed-result intent; it does not grant another lifetime or placement.
let internal borrowedResultOptionPlacement (source: BackEndInput) (call: BoundaryCall) (resVal: Val) = result {
    let! catalog = match source.Catalog with Some catalog -> Ok catalog | None -> Error "Borrowed option storage lacks its current catalog."
    let revision = Alex.Correspondence.graph catalog.Scope
    let site = call.Site
    let refuse reason = Error ("LLVM borrowed option storage: " + reason)
    if revision.Emission.Boundary.Calls.TryFind site <> Some call || not (BoundaryAbi.matchesBorrowedResultViewAt revision site resVal.Type) then
        return! refuse "the call or result differs from its current published account"
    let! _ = BoundaryAbi.borrowedResultViewAt revision call
    let! bytes, elemBits =
        match resVal.Type with
        | TMemRefStatic(bytes, TInt(IntWidth elemBits)) -> Ok(bytes, elemBits)
        | _ -> refuse "the result has no static option container"
    let! pointerBytes =
        match source.PointerBits with
        | Ok pointerBits when elemBits > 0 && pointerBits > 0 && pointerBits % elemBits = 0 ->
            Ok (pointerBits / elemBits)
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
    return! settledOptionPlacement |> function
        | Some placement -> Ok placement
        | None -> refuse "the static option carrier lacks its settled two-case union layout"
}

/// Read the companion call's existing source-owned numeric claims. A native
/// descriptor may consume a length only when that exact call has a bounded,
/// nonnegative result contract; the backend introduces no runtime policy.
let internal companionExtentClaims (revision: Fidelity.PSG.Revision) (call: BoundaryCall) = result {
    let refuse reason = Error ("LLVM companion extent: " + reason)
    let! imported = revision.Emission.Boundary.Imports.TryFind call.Import |> function
        | Some imported -> Ok imported
        | None -> refuse "the current import is absent"
    let! account =
        revision.Emission.Numeric.ForeignResultUses |> List.filter (fun row ->
            row.Application.Call = call.Site && row.Application.Declaration = imported.Binding)
        |> function [account] -> Ok account | _ -> refuse "the exact source result account is absent or ambiguous"
    let! hypothesis = account.Application.Hypothesis |> function
        | Some hypothesis when List.contains hypothesis revision.Emission.Boundary.ResultHypotheses -> Ok hypothesis
        | _ -> refuse "the current source result hypothesis is absent"
    if (account.Application.Arguments |> List.map (fun arg -> arg.Index, arg.Node)) <> (call.Arguments |> List.map _.Actual |> List.indexed)
       || List.map fst account.Claims <> [ForeignResultProofRole.LogicalCoverage; ForeignResultProofRole.AbiNarrowing] then
        return! refuse "the source actuals or coverage claims changed"
    let! lower, upper =
        match hypothesis.Lower, hypothesis.Upper with
        | ForeignResultBound.Constant lower, ForeignResultBound.Constant upper when lower >= 0I && upper >= lower && upper <= bigint System.Int64.MaxValue -> Ok(lower, upper)
        | _ -> refuse "the source hypothesis does not establish a finite nonnegative byte length"
    return! account.Claims |> mapList (fun (role, citizen) -> result {
        match revision.CurrentClaims.TryFind citizen with
        | Some info ->
            match info.Body with
            | ObligationBody.ForeignResultCoverage model when model.Application = account.Application && model.Role = role
                  && model.ResultRange = ValueRange.Bounded(lower, upper) -> return info
            | _ -> return! refuse "the exact result coverage citizen changed"
        | None -> return! refuse "the exact result coverage citizen is absent"
    })
}

let internal boundaryBufferRenderer (context: BackEndContext) (source: BackEndInput) operation : Result<string, RealizationError> =
    let refuse reason = Error ("LLVM boundary buffer realization: " + reason)
    result {
        let! catalog =
            match source.Catalog with
            | Some c -> Ok c
            | None -> refuse "the current source catalog is absent"
        let revision = Alex.Correspondence.graph catalog.Scope
        let boundary = revision.Emission.Boundary
        let original = OperationStructure.flatten source.Operations
        if not (List.contains operation original) then
            return! refuse "the intent differs from its original witnessed operation"
        if source.PointerBits <> Ok 64 || context.TargetPointerBits <> Some 64 then
            return! refuse "the source-declared and selected pointer dimensions are not the admitted 64-bit profile"
        let currentImport identity =
            match boundary.Imports.TryFind identity with
            | Some imp -> Ok imp
            | None -> refuse "the current source import is absent"
        let nativeType = function
            | BoundaryScalar.ReadOnlyBytes _
            | BoundaryScalar.WritableBytes _
            | BoundaryScalar.BorrowedBytes _
            | BoundaryScalar.Entry _
            | BoundaryScalar.ResourceHandle _ -> Ok "!llvm.ptr"
            | scalar -> BoundaryAbi.scalarType scalar |> Result.bind (typeToString source.PointerBits) |> Result.mapError (fun reason -> "LLVM boundary buffer realization: " + reason)
        let fixedType = function
            | BoundaryFixedType.EntryPointer 64 -> Ok "!llvm.ptr"
            | BoundaryFixedType.Integer(bits, _) when bits > 0 && bits <= 64 -> Ok(sprintf "i%d" bits)
            | _ -> refuse "a fixed native slot has no admitted source ABI width"
        let parameters (imported: BoundaryImport) =
            BoundaryAbi.nativeSlots imported |> Result.bind (mapList (function
                | Choice1Of2(_, (_, abi)) -> nativeType abi
                | Choice2Of2(_, _, abi) -> fixedType abi)) |> Result.map (String.concat ", ")
        let results (imported: BoundaryImport) =
            if BoundaryAbi.isSharedBufferAcquisitionImport revision imported then
                Ok "!llvm.ptr"
            else
                match imported.Result with
                | None -> Ok "()"
                | Some scalar -> nativeType scalar
        let rec callbackTypeToString (ty: MLIRType) : Result<string, string> =
            match ty with
            | TOpaqueHandle _ -> Ok "!llvm.ptr"
            | TFunc(paramTypes, resultTypes) ->
                result {
                    let! pList = paramTypes |> mapList callbackTypeToString
                    let pStr = String.concat ", " pList
                    let! rStr =
                        match resultTypes with
                        | [] -> Ok "()"
                        | [single] -> callbackTypeToString single
                        | many ->
                            many |> mapList callbackTypeToString |> Result.map (String.concat ", " >> sprintf "(%s)")
                    return sprintf "(%s) -> %s" pStr rStr
                }
            | other -> typeToString source.PointerBits other |> Result.mapError (fun reason -> "LLVM boundary buffer realization: " + reason)
        let isSharedBufferImport (imported: BoundaryImport) = BoundaryAbi.isSharedBufferImport revision imported
        let sharedRegionDescriptor = "!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>"
        let isBoundaryBufferDeclaration (imported: BoundaryImport) =
            let isBorrowedResourceDeclaration =
                BoundaryAbi.importCarriesResourceHandle boundary imported
                && not (
                    boundary.ResourceDeclarations.Values
                    |> Seq.exists (fun decl -> decl.Acquisition = imported.Binding || decl.Release = imported.Binding))
            isSharedBufferImport imported
            || not imported.FixedSentinels.IsEmpty
            || isBorrowedResourceDeclaration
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
            | Some res when res.Identity = decl && res.PointerBits = 64 -> Ok ()
            | _ ->
                if decl <> formal || (BoundaryAbi.borrowedCHandleRepAt revision imported decl nullable).IsNone then
                    refuse "a borrowed resource handle parameter lacks its source declaration or settled handle representation"
                else Ok ()
        let formBorrowedView (call: BoundaryCall) (resVal: Val) prefix = result {
            let descriptor = "!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>"
            let! targetMemRef = typeToString source.PointerBits resVal.Type |> Result.bindError refuse
            let baseDescLines =
                [ sprintf "%s_desc0 = llvm.mlir.zero : %s" prefix descriptor
                  sprintf "%s_desc1 = llvm.insertvalue %s_ptr, %s_desc0[0] : %s" prefix prefix prefix descriptor
                  sprintf "%s_desc2 = llvm.insertvalue %s_ptr, %s_desc1[1] : %s" prefix prefix prefix descriptor
                  sprintf "%s_desc3 = llvm.insertvalue %s_extent, %s_desc2[3, 0] : %s" prefix prefix prefix descriptor
                  sprintf "%s_stride = arith.constant 1 : i64" prefix
                  sprintf "%s_complete = llvm.insertvalue %s_stride, %s_desc3[4, 0] : %s" prefix prefix prefix descriptor ]
            let! descLines =
                match resVal.Type with
                | TMemRef(TInt(IntWidth 8)) ->
                    Ok (baseDescLines
                        @ [ sprintf "%s = builtin.unrealized_conversion_cast %s_complete : %s to %s" (ssaToString resVal.SSA) prefix descriptor targetMemRef ])
                | TMemRefStatic(_, TInt _) ->
                    result {
                        let! payloadOffset, _, optAlign = borrowedResultOptionPlacement source call resVal
                        return
                            baseDescLines
                            @ [ sprintf "%s = memref.alloca() {alignment = %d : i64} : %s" (ssaToString resVal.SSA) optAlign targetMemRef
                                sprintf "%s_u_desc = builtin.unrealized_conversion_cast %s : %s to %s" prefix (ssaToString resVal.SSA) targetMemRef descriptor
                                sprintf "%s_u_ptr = llvm.extractvalue %s_u_desc[1] : %s" prefix prefix descriptor
                                sprintf "%s_tag_some = arith.constant 1 : i8" prefix
                                sprintf "%s_tag_none = arith.constant 0 : i8" prefix
                                sprintf "%s_tag = llvm.select %s_nonnull, %s_tag_some, %s_tag_none : i1, i8" prefix prefix prefix prefix
                                sprintf "llvm.store %s_tag, %s_u_ptr : i8, !llvm.ptr" prefix prefix
                                sprintf "%s_pay_off = arith.constant %d : i64" prefix payloadOffset
                                sprintf "%s_pay_ptr = llvm.getelementptr %s_u_ptr[%s_pay_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8" prefix prefix prefix
                                sprintf "llvm.store %s_complete, %s_pay_ptr : %s, !llvm.ptr" prefix prefix descriptor ]
                    }
                | _ ->
                    refuse "the borrowed result view carrier differs from its source-settled byte view representation"
            return descLines
        }
        let companionViews (call: BoundaryCall) (results: Val list) =
            boundary.BorrowedResultViewUses.Values
            |> Seq.filter (fun view -> view.CompanionCall = Some call.Site)
            |> Seq.toList
            |> collectList (fun view -> result {
                let! borrowed =
                    match boundary.Calls.TryFind view.Call with
                    | Some borrowed -> Ok borrowed
                    | None -> refuse "the companion extent lost its original borrowed call"
                let! _, current = BoundaryAbi.borrowedResultViewAt revision borrowed
                if current <> view then return! refuse "the companion extent changed its source view account"
                let! _ = companionExtentClaims revision call
                let! resultValue =
                    original |> List.choose (function
                        | BoundaryBufferCall(site, _, _, _, [value]) when site = view.Call -> Some value
                        | _ -> None)
                    |> function [value] -> Ok value | _ -> refuse "the companion extent lacks its unique original view result"
                let! count, bits, signed =
                    match results, call.Result with
                    | [count], Some(BoundaryScalar.Integer(bits, signed)) when bits > 0 && bits <= 64 && count.Type = TInt(IntWidth bits) ->
                        Ok(count, bits, signed)
                    | _ -> refuse "the companion extent lacks its original integer result"
                let prefix = sprintf "%%__clef_borrowed_%d" (NodeId.value view.Call)
                let extent =
                    if bits = 64 then sprintf "%s_extent = arith.addi %s, %s_zero : i64" prefix (ssaToString count.SSA) prefix
                    else sprintf "%s_extent = arith.%s %s : i%d to i64" prefix (if signed then "extsi" else "extui") (ssaToString count.SSA) bits
                let! formation = formBorrowedView borrowed resultValue prefix
                return
                    [ sprintf "%s_zero = arith.constant 0 : i64" prefix
                      extent
                      sprintf "%s_null = llvm.mlir.zero : !llvm.ptr" prefix
                      sprintf "%s_nonnull = llvm.icmp \"ne\" %s_ptr, %s_null : !llvm.ptr" prefix prefix prefix ] @ formation
            })
        match operation with
        | MLIROp.FuncOp(BoundaryFuncDecl(imported, actualParameters, actualResults)) ->
            let! currentImp = currentImport imported.Identity
            if currentImp <> imported || imported.CallingConvention <> "CDecl"
               || not (isBoundaryBufferDeclaration imported) then
                return! refuse "the declaration differs from its complete current source signature"
            if isSharedBufferImport imported then
                let! _ = BoundaryAdmission.sharedBufferSignature revision imported |> Result.bindError refuse
                if Ok actualParameters <> BoundaryAbi.tryParametersInRevision revision imported
                   || Ok actualResults <> BoundaryAbi.tryResultsInRevision revision imported then
                    return! refuse "the shared-buffer declaration differs from its complete current source signature"
            else
                do! BoundaryAbi.validateImportCarriersIn boundary imported |> Result.bindError refuse
                if Ok actualParameters <> BoundaryAbi.parametersIn boundary imported
                   || Ok actualResults <> BoundaryAbi.resultsIn boundary imported then
                    return! refuse "the declaration differs from its complete current source signature"
            let! paramStr = parameters imported
            let! resStr = results imported
            return sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) paramStr resStr
        | ResourceImport imported ->
            let! currentImp = currentImport imported.Identity
            if currentImp <> imported || imported.CallingConvention <> "CDecl"
               || not (isBoundaryBufferDeclaration imported) then
                return! refuse "the declaration differs from its complete current source signature"
            do! BoundaryAbi.validateImportCarriersIn boundary imported |> Result.bindError refuse
            do!
                imported.Parameters
                |> iterList (fun (formal, scalar) ->
                    match scalar with
                    | BoundaryScalar.ResourceHandle(decl, nullable) -> validateBorrowedHandle imported formal decl nullable
                    | _ -> Ok ())
            let! paramStr = parameters imported
            let! resStr = results imported
            return sprintf "llvm.func @%s(%s) -> %s" (symbolName imported.Symbol) paramStr resStr
        | BoundaryBufferCall(site, arguments, optionalEntries, bufferAbsences, actualResults) ->
            let! call =
                match boundary.Calls.TryFind site with
                | Some c -> Ok c
                | None -> refuse "the current source call is absent"
            let! imported = currentImport call.Import
            if call.Site <> site || call.Entry.IsSome || call.Resource.IsSome || call.Result <> imported.Result
               || imported.CallingConvention <> "CDecl" || arguments.Length <> call.Arguments.Length
               || (call.Arguments |> List.map (fun operand -> operand.Formal, operand.Abi)) <> imported.Parameters then
                return! refuse "the direct call differs from its original full ordered signature"
            let! isSharedCall, isSharedAcquisition =
                BoundaryAbi.validateSharedBufferCallAt revision call |> Result.bindError refuse
            let! sharedViewUse, sharedAcquisitionValue =
                if not isSharedCall then Ok(None, None)
                else
                    result {
                        let! isAcquisitionImport = BoundaryAdmission.sharedBufferSignature revision imported |> Result.bindError refuse
                        if isAcquisitionImport <> isSharedAcquisition then
                            return! refuse "the shared-buffer call differs from its import's published region role"
                        elif not optionalEntries.IsEmpty || not bufferAbsences.IsEmpty then
                            return! refuse "a shared-buffer region call cannot carry optional-entry or buffer-absence slots"
                        let matchingViews =
                            boundary.SharedBufferViewUses.Values
                            |> Seq.filter (fun viewUse ->
                                viewUse.RegionAcquisitionCall = site
                                || viewUse.RegionReleaseCall = Some site
                                || List.contains site viewUse.SyncCalls
                                || List.contains site viewUse.ForeignUseCalls)
                            |> Seq.toList
                        match matchingViews with
                        | [ viewUse ] ->
                            let acqValues =
                                original |> List.choose (function
                                    | BoundaryBufferCall(acqSite, _, _, _, [ acqResult ]) when acqSite = viewUse.RegionAcquisitionCall ->
                                        Some acqResult
                                    | _ -> None)
                            match acqValues with
                            | [ acqVal ] -> return Some viewUse, Some acqVal
                            | _ -> return! refuse "the shared-buffer call lacks its unique witnessed region acquisition operation"
                        | _ -> return! refuse "the shared-buffer call lacks its unique BoundarySharedBufferViewUse account"
                    }
            let! convertedOptional =
                convertOptionalEntrySlots "LLVM boundary buffer realization: " source.PointerBits revision original call arguments optionalEntries
            let! expectedAbsences =
                call.Arguments
                |> chooseListIndexed (fun ordinal operand ->
                    match operand.BufferAbsence with
                    | None -> Ok None
                    | Some choice ->
                        match choice with
                        | BoundaryBufferAbsenceChoice.Direct _ ->
                            BoundaryAbi.bufferAbsenceConversionAt revision call ordinal operand
                            |> Result.bindError refuse
                            |> Result.map (fun selected -> Some (ordinal, Choice1Of2 selected))
                        | BoundaryBufferAbsenceChoice.Conditional _ ->
                            BoundaryAbi.bufferAbsenceConditionalAt revision call ordinal operand
                            |> Result.bindError refuse
                            |> Result.map (fun (selection, tagProjection, selectedRow, whenTrueIsSome, presentSelected, absentSelected) ->
                                Some (ordinal, Choice2Of2(selection, tagProjection, selectedRow, whenTrueIsSome, presentSelected, absentSelected))))
            if List.map fst expectedAbsences <> List.map _.BufferOrdinal bufferAbsences then
                return! refuse "the buffer absence slot inventory differs from the exact original receiver ordinals"
            let validateReadOnlyCrossing ordinal (operand: BoundaryOperand) =
                match operand.Abi with
                | BoundaryScalar.ReadOnlyBytes _ ->
                    result {
                        let! roDecl, row = BoundaryAbi.readOnlyBufferUseAt revision call ordinal operand |> Result.bindError refuse
                        match row.Crossing with
                        | BoundaryReadOnlyBufferCrossing.ExplicitZeroCopy(_, countNode, _, _) ->
                            let countOk =
                                roDecl.CountFormal
                                |> Option.bind (fun cf -> roDecl.Formals |> List.tryFindIndex ((=) cf))
                                |> Option.bind (fun fi -> List.tryItem fi call.Arguments)
                                |> Option.exists (fun arg -> arg.Actual = countNode)
                            if not countOk then
                                return! refuse "the explicit zero-copy read-only buffer count actual differs from its source account"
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
                            if not poolOk then
                                return! refuse "the static-image NUL-borrowed read-only buffer differs from its static string pool entry"
                        | BoundaryReadOnlyBufferCrossing.CallScopedNulStaged(stagingBuffer, capacity, byteLength, _) ->
                            if byteLength < 0I || bigint capacity <> byteLength + 1I || stagingBuffer = row.Buffer then
                                return! refuse "the call-scoped NUL-staged read-only buffer differs from its staging capacity or source buffer"
                    }
                | _ -> Ok ()
            let! convertedAbsences =
                List.zip expectedAbsences bufferAbsences
                |> mapList (fun ((ordinal, plan), slot) ->
                    result {
                        let operand = call.Arguments[ordinal]
                        let originalValue = arguments[ordinal]
                        if slot.BufferOrdinal <> ordinal
                           || operand.Adaptation.IsSome
                           || Ok originalValue.Type <> Alex.CodeGeneration.TypeMapping.valueTypeAt revision operand.Actual then
                            return! refuse "the buffer absence slot changed its exact case, citizen, Option operand or payload buffer"
                        let prefix = sprintf "%%__clef_absence_%d_%d" (NodeId.value site) ordinal
                        match plan, slot.Plan with
                        | Choice1Of2 selected, BufferAbsenceSlotChoice.Direct arm ->
                            if arm.CaseOrdinal <> selected.CaseOrdinal || arm.Claim <> selected.Obligation then
                                return! refuse "the buffer absence slot changed its exact case, citizen, Option operand or payload buffer"
                            match arm.CaseOrdinal, arm.Buffer, selected.Payload with
                            | 0, None, None ->
                                return ordinal, prefix, sprintf "%s = llvm.mlir.zero : !llvm.ptr" prefix
                            | 1, Some bufVal, Some payloadId when
                                bufVal.Type = TMemRef(TInt(IntWidth 8))
                                && Ok bufVal.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt revision payloadId ->
                                do! validateReadOnlyCrossing ordinal operand
                                return ordinal, prefix + "_pointer", String.concat "\n" (extractBufferPointerLines prefix bufVal.SSA)
                            | _ -> return! refuse "the buffer absence slot payload differs from its exact case and source account"
                        | Choice2Of2(selection, tagProjection, _, whenTrueIsSome, presentSelected, absentSelected),
                          BufferAbsenceSlotChoice.Conditional(actualSelection, tag, whenTrue, whenFalse) ->
                            let! expectedTagType =
                                Alex.CodeGeneration.TypeMapping.valueTypeAt revision tagProjection
                                |> Result.bindError refuse
                            if actualSelection <> selection
                               || tag.Type <> expectedTagType
                               || (match tag.Type with TInt(IntWidth _) -> false | _ -> true) then
                                return! refuse "the conditional buffer absence slot changed its exact selection or tag carrier"
                            let presentArm, absentArm =
                                if whenTrueIsSome then whenTrue, whenFalse
                                else whenFalse, whenTrue
                            if presentArm.CaseOrdinal <> 1 || presentArm.Claim <> presentSelected.Obligation
                               || absentArm.CaseOrdinal <> 0 || absentArm.Claim <> absentSelected.Obligation then
                                return! refuse "the buffer absence slot changed its exact case, citizen, Option operand or payload buffer"
                            match presentArm.Buffer, absentArm.Buffer, presentSelected.Payload with
                            | Some bufVal, None, Some payloadId when
                                bufVal.Type = TMemRef(TInt(IntWidth 8))
                                && Ok bufVal.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt revision payloadId ->
                                do! validateReadOnlyCrossing ordinal operand
                                let! tagTy = typeToString source.PointerBits tag.Type |> Result.bindError refuse
                                let lines =
                                    extractBufferPointerLines (prefix + "_present") bufVal.SSA
                                    @ [ sprintf "%s_null = llvm.mlir.zero : !llvm.ptr" prefix
                                        sprintf "%s_some = arith.constant 1 : %s" prefix tagTy
                                        sprintf "%s_cond = arith.cmpi eq, %s, %s_some : %s" prefix (ssaToString tag.SSA) prefix tagTy
                                        sprintf "%s = llvm.select %s_cond, %s_present_pointer, %s_null : i1, !llvm.ptr" prefix prefix prefix prefix ]
                                return ordinal, prefix, String.concat "\n" lines
                            | _ -> return! refuse "the conditional buffer absence slot payload differs from its exact case and source account"
                        | _ -> return! refuse "the buffer absence slot choice differs from its published source account"
                    })
            let! directConversions =
                call.Arguments
                |> chooseListIndexed (fun ordinal operand ->
                    result {
                        if operand.OptionalEntry.IsSome && operand.BufferAbsence.IsSome then
                            return! refuse "a boundary operand cannot hold both optional-entry and buffer-absence conversions"
                        elif operand.OptionalEntry.IsSome || operand.BufferAbsence.IsSome then
                            return None
                        else
                            let value = arguments[ordinal]
                            match operand.Abi with
                            | BoundaryScalar.ReadOnlyBytes _ ->
                                do! validateReadOnlyCrossing ordinal operand
                                if value.Type <> TMemRef(TInt(IntWidth 8)) then
                                    return! refuse "a read-only buffer operand changed its published memref<?xi8> carrier"
                                let prefix = sprintf "%%__clef_readonly_%d_%d" (NodeId.value site) ordinal
                                return Some(ordinal, prefix + "_pointer", String.concat "\n" (extractBufferPointerLines prefix value.SSA))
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
                                    return Some(ordinal, prefix + "_pointer", String.concat "\n" (extractBufferPointerLines prefix value.SSA))
                                | _ -> return! refuse "a writable buffer operand lacks its exact current declaration and per-use account"
                            | BoundaryScalar.Entry invocation ->
                                let! expectedSig =
                                    BoundaryAbi.tryCallbackSignatureTypeAt revision invocation
                                    |> Result.bindError refuse
                                if value.Type <> expectedSig then
                                    return! refuse "a callback entry operand changed its published signature carrier"
                                if boundary.ClosedEntries.ContainsKey operand.Actual then
                                    let! _, _, closedSig =
                                        Alex.Patterns.FunctionPointerPatterns.closedFunctionAddress revision operand.Actual
                                        |> Result.bindError refuse
                                    if closedSig <> expectedSig then
                                        return! refuse "a closed callback entry operand disagrees with its published callback invocation signature"
                                let name = sprintf "%%__clef_entry_%d_%d" (NodeId.value site) ordinal
                                let! cbSigStr = callbackTypeToString expectedSig
                                let castLine =
                                    sprintf "%s = builtin.unrealized_conversion_cast %s : %s to !llvm.ptr"
                                        name (ssaToString value.SSA) cbSigStr
                                return Some(ordinal, name, castLine)
                            | BoundaryScalar.ResourceHandle(decl, false) when
                                isSharedCall && decl = operand.Formal
                                && BoundaryAbi.isSharedBufferFormalAt revision imported operand.Formal false ->
                                let! expectedType =
                                    BoundaryAbi.sharedBufferFormalStructTypeAt revision imported operand.Formal false
                                    |> Result.bindError refuse
                                match expectedType, sharedAcquisitionValue with
                                | TStruct(_, Some bytes), Some acqVal when
                                    value.Type = expectedType && value = acqVal && operand.Adaptation.IsNone && bytes.Size > 0 ->
                                    // The region view is the byte-addressed memref<Nxi8> this leg
                                    // formed at acquisition; its aligned pointer is the C `void*`.
                                    let prefix = sprintf "%%__clef_region_%d_%d" (NodeId.value site) ordinal
                                    let! memrefTy = typeToString source.PointerBits value.Type |> Result.bindError refuse
                                    return Some(ordinal, prefix + "_pointer", String.concat "\n" [
                                        sprintf "%s_desc = builtin.unrealized_conversion_cast %s : %s to %s"
                                            prefix (ssaToString value.SSA) memrefTy sharedRegionDescriptor
                                        sprintf "%s_pointer = llvm.extractvalue %s_desc[1] : %s" prefix prefix sharedRegionDescriptor ])
                                | _ ->
                                    return! refuse "a shared-buffer region operand changed its settled StructDescriptor memref carrier"
                            | BoundaryScalar.ResourceHandle(decl, nullable) ->
                                do! validateBorrowedHandle imported operand.Formal decl nullable
                                let expectedType = Alex.CodeGeneration.TypeMapping.valueTypeAt revision operand.Actual
                                if Ok value.Type <> expectedType || operand.Adaptation.IsSome then
                                    return! refuse "a borrowed resource handle operand changed its published source handle carrier"
                                if not nullable then
                                    match value.Type with
                                    | TOpaqueHandle(_, 64, alignment) when alignment > 0 -> return None
                                    | _ -> return! refuse "a borrowed handle lacks its published opaque pointer carrier"
                                else
                                    let declared = BoundaryAbi.borrowedCHandleRepAt revision imported operand.Formal true
                                    let actual = revision.Emission.Numeric.OccurrenceRepresentations.TryFind operand.Actual
                                    match declared, actual, value.Type with
                                    | Some(ValueRepresentation.Union([("None", []); ("Some", [ValueRepresentation.Scalar(SettledSlot.CHandle(_, bits, align))])], Some(offset, bytes, alignment)) as representation),
                                      Some(Ok actual), TMemRefStatic(actualBytes, TInt(IntWidth 8))
                                        when actual = representation && actualBytes = bytes && bits = 64 && align = 8
                                             && alignment >= align && offset >= 1 && offset % align = 0
                                             && bytes >= offset + bits / 8 ->
                                        // The ordinary source union owns its byte placement. Read
                                        // the payload only on Some; None may have no initialized payload.
                                        let prefix = sprintf "%%__clef_handle_%d_%d" (NodeId.value site) ordinal
                                        let! ty = typeToString source.PointerBits value.Type |> Result.bindError refuse
                                        return Some(ordinal, prefix + "_pointer", String.concat "\n" [
                                            sprintf "%s_zero = arith.constant 0 : index" prefix
                                            sprintf "%s_tag = memref.load %s[%s_zero] : %s" prefix (ssaToString value.SSA) prefix ty
                                            sprintf "%s_some = arith.constant 1 : i8" prefix
                                            sprintf "%s_present = arith.cmpi eq, %s_tag, %s_some : i8" prefix prefix prefix
                                            sprintf "%s_pointer = scf.if %s_present -> (!llvm.ptr) {" prefix prefix
                                            sprintf "  %s_address = memref.extract_aligned_pointer_as_index %s : %s -> index" prefix (ssaToString value.SSA) ty
                                            sprintf "  %s_bits = arith.index_castui %s_address : index to i64" prefix prefix
                                            sprintf "  %s_base = llvm.inttoptr %s_bits : i64 to !llvm.ptr" prefix prefix
                                            sprintf "  %s_slot = llvm.getelementptr %s_base[%d] : (!llvm.ptr) -> !llvm.ptr, i8" prefix prefix offset
                                            sprintf "  %s_payload = llvm.load %s_slot {alignment = %d : i64} : !llvm.ptr -> !llvm.ptr" prefix prefix align
                                            sprintf "  scf.yield %s_payload : !llvm.ptr" prefix
                                            "} else {"
                                            sprintf "  %s_null = llvm.mlir.zero : !llvm.ptr" prefix
                                            sprintf "  scf.yield %s_null : !llvm.ptr" prefix
                                            "}" ])
                                    | _ -> return! refuse "a nullable borrowed handle lacks its exact ordinary Option placement"
                            | BoundaryScalar.BorrowedBytes _ ->
                                return! refuse "a borrowed result view carrier cannot appear as a boundary call argument"
                            | scalar ->
                                if Ok value.Type <> BoundaryAbi.scalarTypeIn boundary scalar then
                                    return! refuse "an ordinary operand changed its published native carrier"
                                return None
                    })
            let allConverted = convertedOptional @ convertedAbsences @ directConversions
            let nativeArgAt ordinal (value: Val) =
                allConverted
                |> List.tryPick (fun (position, name, _) -> if position = ordinal then Some name else None)
                |> Option.defaultValue (ssaToString value.SSA)
            let sourceArguments = arguments |> List.mapi nativeArgAt
            let! nativeSlots = BoundaryAbi.nativeSlots imported |> Result.bindError refuse
            let! fixedValues = nativeSlots |> chooseListIndexed (fun ordinal slot ->
                match slot with
                | Choice1Of2 _ -> Ok None
                | Choice2Of2(_, value, abi) -> result {
                    let! ty = fixedType abi
                    let name = sprintf "%%__clef_fixed_%d_%d" (NodeId.value site) ordinal
                    let lines =
                        match abi with
                        | BoundaryFixedType.EntryPointer _ when value = 0 -> [sprintf "%s = llvm.mlir.zero : !llvm.ptr" name]
                        | BoundaryFixedType.EntryPointer _ ->
                            [sprintf "%s_bits = arith.constant %d : i64" name value
                             sprintf "%s = llvm.inttoptr %s_bits : i64 to !llvm.ptr" name name]
                        | BoundaryFixedType.Integer _ -> [sprintf "%s = arith.constant %d : %s" name value ty]
                    return Some(ordinal, name, lines)
                  })
            let actualArguments = nativeSlots |> List.indexed |> List.map (fun (ordinal, slot) ->
                match slot with
                | Choice1Of2(source, _) -> sourceArguments[source]
                | Choice2Of2 _ -> fixedValues |> List.find (fun (position, _, _) -> position = ordinal) |> fun (_, name, _) -> name) |> String.concat ", "
            let preludeLines =
                (allConverted |> List.sortBy (fun (ordinal, _, _) -> ordinal) |> List.map (fun (_, _, text) -> text))
                @ (fixedValues |> List.collect (fun (_, _, lines) -> lines))
            let! paramStr = parameters imported
            match call.Result with
            | Some(BoundaryScalar.BorrowedBytes _) ->
                let! bvDecl, _ = BoundaryAbi.borrowedResultViewAt revision call |> Result.bindError refuse
                match actualResults with
                | [resVal] when BoundaryAbi.matchesBorrowedResultViewAt revision site resVal.Type ->
                    let prefix = sprintf "%%__clef_borrowed_%d" (NodeId.value site)
                    let callLine =
                        sprintf "%s_ptr = llvm.call @%s(%s) : (%s) -> !llvm.ptr"
                            prefix (symbolName imported.Symbol) actualArguments paramStr
                    let! extentLines =
                        match bvDecl.Contract.Extent with
                        | BAREWire.Descriptors.BorrowedExtent.NulTerminated ->
                            Ok [ sprintf "%s_zero = arith.constant 0 : i64" prefix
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
                            Ok []
                    let! descLines =
                        match bvDecl.Contract.Extent with
                        | BAREWire.Descriptors.BorrowedExtent.NulTerminated -> formBorrowedView call resVal prefix
                        | BAREWire.Descriptors.BorrowedExtent.CompanionCall _ -> Ok []
                    return String.concat "\n" (preludeLines @ [callLine] @ extentLines @ descLines)
                | _ -> return! refuse "the borrowed result view carrier differs from its source-settled byte view representation"
            | _ when isSharedAcquisition ->
                // The region acquisition returns the C `void*` of the mapped
                // region; this leg forms the byte-addressed memref<Nxi8> view
                // whose extent N is the settled StructDescriptor layout size.
                let! expectedResults = BoundaryAbi.tryResultsInRevision revision imported |> Result.bindError refuse
                let validAcqResultScalar =
                    match imported.Result with
                    | Some(BoundaryScalar.Integer(64, false)) -> true
                    | Some(BoundaryScalar.ResourceHandle(declaration, false)) -> declaration = imported.Binding
                    | _ -> false
                match expectedResults, actualResults, sharedViewUse with
                | [TStruct(_, Some bytes) as structTy], [resVal], Some viewUse when
                    validAcqResultScalar && resVal.Type = structTy && bytes.Size > 0
                    && (match boundary.SharedBufferPlacements.TryFind viewUse.PlacementDeclaration with
                        | Some pl -> pl.Placement.StructLayout.Layout.Size = bytes.Size && pl.Placement.StructLayout.Layout.Alignment = bytes.Align
                        | None -> false) ->
                    let prefix = sprintf "%%__clef_region_%d" (NodeId.value site)
                    let! memrefTy = typeToString source.PointerBits structTy |> Result.bindError refuse
                    let callLine =
                        sprintf "%s_ptr = llvm.call @%s(%s) : (%s) -> !llvm.ptr"
                            prefix (symbolName imported.Symbol) actualArguments paramStr
                    let d = sharedRegionDescriptor
                    let descriptorLines =
                        [ sprintf "%s_desc0 = llvm.mlir.undef : %s" prefix d
                          sprintf "%s_desc1 = llvm.insertvalue %s_ptr, %s_desc0[0] : %s" prefix prefix prefix d
                          sprintf "%s_desc2 = llvm.insertvalue %s_ptr, %s_desc1[1] : %s" prefix prefix prefix d
                          sprintf "%s_offset = arith.constant 0 : i64" prefix
                          sprintf "%s_desc3 = llvm.insertvalue %s_offset, %s_desc2[2] : %s" prefix prefix prefix d
                          sprintf "%s_extent = arith.constant %d : i64" prefix bytes.Size
                          sprintf "%s_desc4 = llvm.insertvalue %s_extent, %s_desc3[3, 0] : %s" prefix prefix prefix d
                          sprintf "%s_stride = arith.constant 1 : i64" prefix
                          sprintf "%s_desc5 = llvm.insertvalue %s_stride, %s_desc4[4, 0] : %s" prefix prefix prefix d
                          sprintf "%s = builtin.unrealized_conversion_cast %s_desc5 : %s to %s"
                              (ssaToString resVal.SSA) prefix d memrefTy ]
                    return String.concat "\n" (preludeLines @ [ callLine ] @ descriptorLines)
                | _ -> return! refuse "the shared-buffer region acquisition result differs from its settled StructDescriptor carrier"
            | _ ->
                if Ok (actualResults |> List.map _.Type) <> BoundaryAbi.resultsIn boundary imported then
                    return! refuse "the direct call result differs from its original source signature"
                let! assignment =
                    match actualResults with
                    | [] -> Ok ""
                    | [value] -> Ok (ssaToString value.SSA + " = ")
                    | _ -> refuse "the boundary buffer call has more than one native result"
                let! resStr = results imported
                let! formations = companionViews call actualResults
                return String.concat "\n" (preludeLines @
                    [sprintf "%sllvm.call @%s(%s) : (%s) -> %s" assignment (symbolName imported.Symbol)
                        actualArguments paramStr resStr] @ formations)
        | _ -> return! refuse "an unsupported operation requested boundary buffer realization"
    }

/// RFC3629-v1 is a trusted operational primitive over one private byte snapshot.
/// Its finite state scan grants no range, allocation or memory-access authority.
let private utf8Renderer (source: BackEndInput) operation : Result<string, string> =
    let refuse reason = Error ("LLVM checked text: " + reason)
    result {
        let! revision =
            match source.Catalog with
            | Some catalog -> Ok (Alex.Correspondence.graph catalog.Scope)
            | None -> Error "Checked text lacks its current source catalog"
        if not (OperationStructure.flatten source.Operations |> List.contains operation) then
            return! refuse "intent differs from its original witnessed operation"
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
                    return sprintf "// checked-text empty snapshot %s discarded at source %d; no backing exists"
                        (ssaToString snapshot.SSA) (NodeId.value site)
                | MemoryCheckedSnapshotStorage.Allocated {Residence=MemoryResidence.Stack _} ->
                    return sprintf "// checked-text snapshot %s retired logically at source %d; stack scope owns physical reclamation"
                        (ssaToString snapshot.SSA) (NodeId.value site)
                | _ -> return! refuse "retirement has no admitted source storage residence"
            | _ -> return! refuse "retirement lacks its exact current source witness"
        | Utf8Validate(site, snapshot, resVal) ->
            let! witness =
                match revision.Emission.Memory.Operations.TryFind site with
                | Some(MemoryWitnessOperation.Utf8Validation witness)
                    when witness.Site = site && witness.Construction.Validation = site
                         && witness.Construction.Validator = "RFC3629-v1"
                         && witness.Copy.Source = witness.Construction.Input && witness.Copy.Count = witness.Construction.Length
                         && Ok snapshot.Type = Alex.CodeGeneration.TypeMapping.representationType witness.SourceCarrier
                         && Ok resVal.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt revision site -> Ok witness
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
                return! refuse "validation has no current independent snapshot copy and storage"
            let prefix = sprintf "%%__clef_utf8_%d_" (NodeId.value site)
            let name role = prefix + role
            let state value = name ("s" + string value)
            let byte value = name ("b" + string value)
            let! bufferType = typeToString source.PointerBits snapshot.Type |> Result.bindError refuse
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
            let! resultOperation =
                match resVal.Type with
                | TInt(IntWidth 1) -> Ok (sprintf "%s = arith.andi %s, %s : i1" (ssaToString resVal.SSA) (name "valid") (name "valid"))
                | _ -> refuse "validation has no admitted settled boolean carrier"
            return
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
        | _ -> return! refuse "unsupported intent"
    }

/// A source-owned empty snapshot has no backing. Only this selected backend
/// realizes its defined descriptor; it is never a foreign absence value.
let internal emptyBufferRenderer (context:BackEndContext) (source:BackEndInput) operation : Result<string, RealizationError> =
    let refuse reason = Error ("LLVM empty checked snapshot: " + reason)
    result {
        let! triple =
            match context.TargetTripleOverride with
            | Some t -> Ok t
            | None -> refuse "selected target is absent"
        if (TargetProfiles.libcAmd64 context triple).IsNone || source.PointerBits<>Ok 64 then
            return! refuse "only the selected Linux AMD64 libc target admits the descriptor"
        let! catalog =
            match source.Catalog with
            | Some c -> Ok c
            | None -> refuse "current source catalog is absent"
        let revision=Alex.Correspondence.graph catalog.Scope
        if not(OperationStructure.flatten source.Operations |> List.contains operation) then
            return! refuse "intent differs from its original witnessed operation"
        match operation with
        | EmptyBuffer(site,resVal) ->
            match revision.Emission.Memory.Operations.TryFind site with
            | Some(MemoryWitnessOperation.EmptySnapshot empty) when
                empty.Site=site && resVal.Type=TMemRef(TInt(IntWidth 8)) &&
                Ok resVal.Type=Alex.CodeGeneration.TypeMapping.valueTypeAt revision site &&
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
                return String.concat "\n    " [
                    sprintf "%s_zero = llvm.mlir.zero : %s" prefix descriptor
                    sprintf "%s_one = arith.constant 1 : i64" prefix
                    sprintf "%s_complete = llvm.insertvalue %s_one, %s_zero[4, 0] : %s" prefix prefix prefix descriptor
                    sprintf "%s = builtin.unrealized_conversion_cast %s_complete : %s to memref<?xi8>" (ssaToString resVal.SSA) prefix descriptor ]
            | _ -> return! refuse "intent lacks its exact current zero-count source storage witness"
        | _ -> return! refuse "unsupported intent"
    }

/// Target-only composition. The caller supplies source validation before any
/// unresolved access is realized; portable container grammar remains in Alex.
let private renderOperations opaqueTypes pointer moduleName indexWidthAgreement mmioOperation resourceOperation operations : Result<string, string> =
    let rec render operation : Result<string, string> =
        result {
            let! partsOpt = containerFrameWithOpaqueTypes pointer opaqueTypes operation
            match partsOpt with
            | Some parts -> return! renderParts parts
            | None ->
                match operation with
                | MLIROp.ArithOp(ConstI(resSSA, value, TIndex)) ->
                    let refuse width reason =
                        Error (sprintf "LLVM index constant %s at width %s: %s" (ssaToString resSSA) width reason)
                    let! width =
                        match pointer with
                        | Ok width when width > 0 -> Ok width
                        | Ok width -> refuse (string width) "requires a settled positive pointer width"
                        | Error reason -> refuse "unsettled" ("requires a settled positive pointer width: " + reason)
                    do! indexWidthAgreement resSSA width
                    if value < -(1I <<< (width - 1)) || value >= (1I <<< width) then
                        return! refuse (string width) "value lies outside the declared signed/unsigned range"
                    let! physical =
                        if value >= bigint System.Int64.MinValue && value <= bigint System.Int64.MaxValue then Ok value
                        elif width = 64 && value >= (1I <<< 63) then Ok (value - (1I <<< 64))
                        else refuse (string width) "no physical signed 64-bit index representative exists"
                    return sprintf "%s = arith.constant %s : index" (ssaToString resSSA)
                        (physical.ToString(System.Globalization.CultureInfo.InvariantCulture))
                | ResourceImport _ | ResourceCall _ | ResourceOptionTag _ | ResourceOptionPayload _ | ResourceAlias _ ->
                    return! resourceOperation operation
                | WritableBufferCall _ -> return! resourceOperation operation
                | OptionalEntryCall _ -> return! resourceOperation operation
                | BoundaryBufferCall _ -> return! resourceOperation operation
                | Utf8Validate _ | Utf8SnapshotRetire _ | EmptyBuffer _ -> return! resourceOperation operation
                | MLIROp.MemRefOp _ -> return! resourceOperation operation
                | MLIROp.FuncOp(BoundaryFuncDecl _) -> return! resourceOperation operation
                | MLIROp.MmioLoad(site, resSSA, address, bits) ->
                    do! mmioOperation site bits true operation
                    let! pointerWidth = pointer
                    let prefix = sprintf "%%__clef_mmio_%d" (NodeId.value site)
                    return sprintf "%s_address = arith.index_castui %s : index to i%d\n    %s_pointer = llvm.inttoptr %s_address : i%d to !llvm.ptr\n    %s = llvm.load volatile %s_pointer {alignment = %d : i64} : !llvm.ptr -> i%d"
                        prefix (ssaToString address) pointerWidth prefix prefix pointerWidth
                        (ssaToString resSSA) prefix (bits / 8) bits
                | MLIROp.MmioStore(site, value, address, bits) ->
                    do! mmioOperation site bits false operation
                    let! pointerWidth = pointer
                    let prefix = sprintf "%%__clef_mmio_%d" (NodeId.value site)
                    return sprintf "%s_address = arith.index_castui %s : index to i%d\n    %s_pointer = llvm.inttoptr %s_address : i%d to !llvm.ptr\n    llvm.store volatile %s, %s_pointer {alignment = %d : i64} : i%d, !llvm.ptr"
                        prefix (ssaToString address) pointerWidth prefix prefix pointerWidth
                        (ssaToString value) prefix (bits / 8) bits
                | MLIROp.RawMLIR text -> return text // Source escapes were checked before backend realization.
                | _ ->
                    let children = OperationStructure.flatten [operation]
                    if children |> List.exists (function MmioLoad _ | MmioStore _ -> true | _ -> false) then
                        return! Error "LLVM MMIO target realization has no portable frame for its enclosing operation"
                    if children |> List.exists (function ResourceImport _ | ResourceCall _ | ResourceOptionTag _ | ResourceOptionPayload _ | ResourceAlias _ | WritableBufferCall _ | OptionalEntryCall _ | BoundaryBufferCall _ -> true | _ -> false) then
                        return! Error "LLVM resource target realization has no portable frame for its enclosing operation"
                    return! opToStringWithOpaqueTypes pointer opaqueTypes operation
        }
    and renderParts parts : Result<string, string> =
        parts
        |> mapList (function
            | ContainerPart.Text text -> Ok text
            | Children(prefix, separator, children) ->
                children
                |> mapList (fun child -> render child |> Result.map (fun r -> prefix + r))
                |> Result.map (String.concat separator)
            | NamedChildren(prefix, separator, arguments, children) ->
                children
                |> mapList (fun child -> render child |> Result.map (fun r -> prefix + r))
                |> Result.map (fun renderedChildren ->
                    let body = String.concat separator renderedChildren
                    arguments |> List.indexed |> List.rev
                    |> List.fold (fun (text:string) (ordinal,name) -> text.Replace(sprintf "%%arg%d" ordinal,sprintf "%%%s" name)) body))
        |> Result.map (String.concat "")
    moduleFrame moduleName operations |> renderParts

/// Low-level formatter for operations already created by this backend. It grants
/// no source, proof or execution authority and cannot realize source MMIO.
let internal renderRealizedModule pointer moduleName operations : Result<string, RealizationError> =
    renderOperations Map.empty pointer moduleName (fun _ _ -> Ok ())
        (fun _ _ _ _ -> Error "Unresolved MMIO intent requires its current source access account")
        (fun operation ->
            match operation with
            | MLIROp.MemRefOp _ -> opToString pointer operation
            | MLIROp.FuncOp(BoundaryFuncDecl(declaration, _, _)) when
                not (declaration.Parameters |> List.exists (function _, (BoundaryScalar.WritableBytes _ | BoundaryScalar.ReadOnlyBytes _) -> true | _ -> false))
                && not (declaration.Result |> Option.exists (function BoundaryScalar.BorrowedBytes _ -> true | _ -> false)) ->
                opToString pointer operation
            | _ -> Error "Unresolved boundary intent requires its current conversion accounts") operations
    |> Result.mapError (fun msg -> "LLVM target formatting: " + msg)

/// Only the selected backend composes target leaves with portable container
/// frames. The source input and its portable-text status remain unchanged.
let renderTargetModule (context: BackEndContext) (source: BackEndInput) operations : Result<string, RealizationError> =
    result {
        let! catalog =
            match source.Catalog with
            | Some c -> Ok c
            | None -> Error "LLVM target text requires the current source catalog"
        let revision = Alex.Correspondence.graph catalog.Scope
        do! BoundaryAdmission.validateEntryArguments revision
        do! WitnessedInput.validate source
        // Only current source-selected handle slots receive the target pointer
        // spelling. This map cannot replace integer widths or create storage.
        let! opaqueTypes =
            Seq.append revision.Emission.Numeric.TypeRepresentations.Values revision.Emission.Numeric.OccurrenceRepresentations.Values
            |> Seq.choose (function
                | Ok(ValueRepresentation.Scalar(SettledSlot.CHandle(identity, bits, alignment))) -> Some(identity, bits, alignment)
                | _ -> None)
            |> Seq.distinct |> Seq.toList
            |> mapList (fun (identity, bits, alignment) -> result {
                if source.PointerBits <> Ok bits || context.TargetPointerBits <> Some bits ||
                   bits <= 0 || bits % 8 <> 0 || alignment <> bits / 8 then
                    return! Error "Opaque handle slot differs from the declared target pointer carrier."
                return TOpaqueHandle(identity, bits, alignment), "!llvm.ptr"
              }) |> Result.map Map.ofList
        let sourceOperations = OperationStructure.flatten source.Operations
        // Opaque frame fields have a settled byte address, not an MLIR memref
        // element type. Preserve the typed source inventory and realize only
        // closed, zero-index pointer loads/stores at the exact witnessed view.
        let opaqueViews = sourceOperations |> List.choose (function
            | MLIROp.MemRefOp(MemRefOp.View(view, buffer, offset, (TMemRefStatic(bytes, TInt(IntWidth 8)) as sourceType),
                                          (TMemRefStatic(1, (TOpaqueHandle(_, bits, _) as element)) as viewType))) as operation ->
                Some(operation, view, buffer, offset, bytes, sourceType, viewType, element, bits)
            | _ -> None)
        let! opaqueFieldText =
            if opaqueViews.IsEmpty then Ok Map.empty else result {
                let! mentions = typedValueMentions source.Operations
                let mentions = mentions |> List.countBy id |> Map.ofList
                let witnessed operation = result {
                    if (sourceOperations |> List.filter ((=) operation)).Length <> 1 then
                        return! Error "Opaque frame field operation is absent or duplicated."
                    let rows = catalog.Emissions |> List.filter (fun row ->
                        OperationStructure.flatten (row.InlineOps @ row.TopLevelOps) |> List.contains operation)
                    if rows.IsEmpty then return! Error "Opaque frame field lacks its current catalog occurrence."
                    for row in rows do
                        do! Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence
                }
                let indexConstant name expected =
                    sourceOperations |> List.filter (function
                        | MLIROp.ArithOp(ArithOp.ConstI(actual, _, TIndex)) -> actual = name
                        | _ -> false)
                    |> function
                        | [MLIROp.ArithOp(ArithOp.ConstI(_, value, TIndex))] when expected value -> Ok value
                        | _ -> Error "Opaque frame field lacks its exact witnessed index constant."
                let! rows = opaqueViews |> collectList (fun (operation, view, buffer, offset, bytes, sourceType, viewType, element, bits) -> result {
                    do! witnessed operation
                    if not (opaqueTypes.ContainsKey element) then
                        return! Error "Opaque frame field has no published handle carrier."
                    let! _ = indexConstant offset (fun value -> value >= 0I && value + bigint (bits / 8) <= bigint bytes)
                    let uses = sourceOperations |> List.choose (function
                        | MLIROp.MemRefOp(MemRefOp.LoadAligned(value, actual, [zero], ty, shape, alignment)) as op
                            when actual = view && ty = element && shape = viewType -> Some(op, true, value, zero, alignment)
                        | MLIROp.MemRefOp(MemRefOp.StoreAligned(value, actual, [zero], ty, shape, alignment)) as op
                            when actual = view && ty = element && shape = viewType -> Some(op, false, value, zero, alignment)
                        | _ -> None)
                    if uses.IsEmpty || mentions.TryFind view <> Some(uses.Length + 1) then
                        return! Error "Opaque frame field view escapes its exact pointer load/store inventory."
                    let! useText = uses |> mapList (fun (op, read, value, zero, alignment) -> result {
                        do! witnessed op
                        let! _ = indexConstant zero ((=) 0I)
                        if alignment <> 1 then return! Error "Opaque frame field differs from its witnessed packed access alignment."
                        let text =
                            if read then sprintf "%s = llvm.load %s {alignment = %d : i64} : !llvm.ptr -> !llvm.ptr"
                                            (ssaToString value) (ssaToString view) alignment
                            else sprintf "llvm.store %s, %s {alignment = %d : i64} : !llvm.ptr, !llvm.ptr"
                                            (ssaToString value) (ssaToString view) alignment
                        return op, text
                      })
                    let! sourceText = typeToString source.PointerBits sourceType
                    let name suffix = ssaToString view + "_opaque_" + suffix
                    let descriptor = sprintf "!llvm.struct<(ptr, ptr, i%d, array<1 x i%d>, array<1 x i%d>)>" bits bits bits
                    let lines = [
                        sprintf "%s = builtin.unrealized_conversion_cast %s : %s to %s" (name "descriptor") (ssaToString buffer) sourceText descriptor
                        sprintf "%s = llvm.extractvalue %s[1] : %s" (name "base") (name "descriptor") descriptor
                        sprintf "%s = llvm.extractvalue %s[2] : %s" (name "offset") (name "descriptor") descriptor
                        sprintf "%s = arith.index_castui %s : index to i%d" (name "shift") (ssaToString offset) bits
                        sprintf "%s = arith.addi %s, %s : i%d" (name "byte") (name "offset") (name "shift") bits
                        sprintf "%s = llvm.getelementptr %s[%s] : (!llvm.ptr, i%d) -> !llvm.ptr, i8" (ssaToString view) (name "base") (name "byte") bits ]
                    return (operation, String.concat "\n    " lines) :: useText
                  })
                if rows.Length <> (rows |> List.map fst |> List.distinct |> List.length) then
                    return! Error "Opaque frame field has duplicate target realizations."
                return Map.ofList rows
              }
        let mmioOperation site bits read operation =
            result {
                let! pointerWidth = source.PointerBits
                if context.TargetPointerBits <> Some pointerWidth then
                    return! Error "LLVM target realization differs from the source-declared pointer width"
                if not (List.contains operation sourceOperations) then
                    return! Error "LLVM MMIO intent differs from its original witnessed operation"
                match revision.Foreign.Mmio.TryFind site, revision.Codata.Mmio.TryFind site with
                | Some declared, Some evidence when
                    declared.Site = site && evidence.Bits = bits && (bits = 8 || bits = 16 || bits = 32)
                    && declared.Operation = evidence.Operation
                    && declared.Operation.StartsWith((if read then "read" else "write"), System.StringComparison.Ordinal)
                    && declared.Arguments.Length = (if read then 1 else 2) -> return ()
                | _ -> return! Error "LLVM MMIO intent lacks its exact current source access account"
            }
        let isBoundaryBufferDeclaration (declaration: BoundaryImport) =
            let isBorrowedResourceDeclaration =
                BoundaryAbi.importCarriesResourceHandle revision.Emission.Boundary declaration
                && not (
                    revision.Emission.Boundary.ResourceDeclarations.Values
                    |> Seq.exists (fun decl -> decl.Acquisition = declaration.Binding || decl.Release = declaration.Binding))
            BoundaryAbi.isSharedBufferImport revision declaration
            || not declaration.FixedSentinels.IsEmpty
            || isBorrowedResourceDeclaration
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
        let regionRows = revision.Emission.Memory.Operations.Values |> Seq.choose(function MemoryWitnessOperation.Region row -> Some row | _ -> None) |> Seq.toList
        let regionOperation operation = result {
            let matching = regionRows |> List.filter(fun row ->
                match operation,row.Kind with
                | MLIROp.MemRefOp(MemRefOp.AllocStatic(destination,_,_)),(MemoryRegionKind.Create|MemoryRegionKind.CopyOut) -> destination=Alex.Traversal.Values.value row.Site 0
                | MLIROp.MemRefOp(MemRefOp.Dealloc(operand,_)),(MemoryRegionKind.Release|MemoryRegionKind.RetireCopy) ->
                    row.Operand |> Option.exists(fun site -> catalog.Emissions |> List.exists(fun emission ->
                        emission.Occurrence.Focus.Id=site && (match emission.Result with Alex.Traversal.TransferTypes.TRValue value -> value.SSA=operand | _ -> false)))
                | _ -> false)
            match operation,matching with
            | ResourceImport imported,[] ->
                let runtimes=regionRows |> List.choose _.Runtime |> List.distinct
                if runtimes |> List.exists(fun runtime -> runtime.Acquire=imported.Identity) then
                    return Some(sprintf "llvm.func @%s(!llvm.ptr, i64, i32, i32, i32, i64) -> !llvm.ptr" (symbolName imported.Symbol))
                elif runtimes |> List.exists(fun runtime -> runtime.Release=imported.Identity) then
                    return Some(sprintf "llvm.func @%s(!llvm.ptr, i64) -> i32" (symbolName imported.Symbol))
                else return None
            | _,[] -> return None
            | _,[row] ->
                let! runtime=match row.Runtime with Some value -> Ok value | None -> Error "Region realization lacks its source OS memory contract."
                let prefix=sprintf "%%__clef_region_%d" (NodeId.value row.Site)
                let descriptor="!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>"
                let constant name bits value=sprintf "%s_%s = arith.constant %d : i%d" prefix name value bits
                let contract=runtime.Contract
                let lines=ResizeArray<string>()
                lines.Add(constant "bytes" 64 row.Capacity)
                match operation with
                | MLIROp.MemRefOp(MemRefOp.AllocStatic(destination,ty,_)) ->
                    let! ty=typeToString source.PointerBits ty
                    let imported=revision.Emission.Boundary.Imports[runtime.Acquire]
                    lines.Add(constant "address" 64 contract.Address)
                    lines.Add(sprintf "%s_hint = llvm.inttoptr %s_address : i64 to !llvm.ptr" prefix prefix)
                    for name,bits,value in ["protection",32,contract.Protection;"flags",32,contract.Flags;"fd",32,contract.FileDescriptor;"offset",64,contract.Offset] do
                        lines.Add(constant name bits value)
                    lines.Add(sprintf "%s_pointer = llvm.call @%s(%s_hint, %s_bytes, %s_protection, %s_flags, %s_fd, %s_offset) : (!llvm.ptr, i64, i32, i32, i32, i64) -> !llvm.ptr" prefix (symbolName imported.Symbol) prefix prefix prefix prefix prefix prefix)
                    lines.Add(sprintf "%s_address_result = llvm.ptrtoint %s_pointer : !llvm.ptr to i64" prefix prefix)
                    lines.Add(constant "failure" 64 contract.FailureValue)
                    lines.Add(sprintf "%s_valid = arith.cmpi ne, %s_address_result, %s_failure : i64" prefix prefix prefix)
                    lines.Add(sprintf "cf.assert %s_valid, \"region allocation failed\"" prefix)
                    lines.Add(sprintf "%s_empty = llvm.mlir.zero : %s" prefix descriptor)
                    lines.Add(sprintf "%s_allocated = llvm.insertvalue %s_pointer, %s_empty[0] : %s" prefix prefix prefix descriptor)
                    lines.Add(sprintf "%s_aligned = llvm.insertvalue %s_pointer, %s_allocated[1] : %s" prefix prefix prefix descriptor)
                    lines.Add(constant "length" 64 (int64 row.Length))
                    lines.Add(sprintf "%s_sized = llvm.insertvalue %s_length, %s_aligned[3, 0] : %s" prefix prefix prefix descriptor)
                    lines.Add(constant "stride" 64 1L)
                    lines.Add(sprintf "%s_complete = llvm.insertvalue %s_stride, %s_sized[4, 0] : %s" prefix prefix prefix descriptor)
                    lines.Add(sprintf "%s = builtin.unrealized_conversion_cast %s_complete : %s to %s" (ssaToString destination) prefix descriptor ty)
                | MLIROp.MemRefOp(MemRefOp.Dealloc(operand,ty)) ->
                    let! ty=typeToString source.PointerBits ty
                    let imported=revision.Emission.Boundary.Imports[runtime.Release]
                    lines.Add(sprintf "%s_descriptor = builtin.unrealized_conversion_cast %s : %s to %s" prefix (ssaToString operand) ty descriptor)
                    lines.Add(sprintf "%s_pointer = llvm.extractvalue %s_descriptor[0] : %s" prefix prefix descriptor)
                    lines.Add(sprintf "%s_status = llvm.call @%s(%s_pointer, %s_bytes) : (!llvm.ptr, i64) -> i32" prefix (symbolName imported.Symbol) prefix prefix)
                    lines.Add(constant "success" 32 contract.ReleaseSuccess)
                    lines.Add(sprintf "%s_valid = arith.cmpi eq, %s_status, %s_success : i32" prefix prefix prefix)
                    lines.Add(sprintf "cf.assert %s_valid, \"region release failed\"" prefix)
                | _ -> return! Error "Region realization lost its selected memory operation."
                return Some(String.concat "\n    " lines)
            | _ -> return! Error "Region realization has ambiguous storage ownership."
        }
        let ordinaryBoundaryOperation operation =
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
            | MLIROp.FuncOp(BoundaryFuncDecl _) -> opToString source.PointerBits operation
            | MLIROp.MemRefOp _ ->
                match opaqueFieldText.TryFind operation with
                | Some text -> Ok text
                | None -> opToStringWithOpaqueTypes source.PointerBits opaqueTypes operation
            | _ -> resourceRenderer context source operation
        let boundaryOperation operation = result {
            let! realized=regionOperation operation
            match realized with
            | Some text -> return text
            | None -> return! ordinaryBoundaryOperation operation
        }
        let indexWidthAgreement resSSA width =
            if context.TargetPointerBits <> Some width then
                let targetBitsDesc = match context.TargetPointerBits with Some b -> sprintf "Some %d" b | None -> "None"
                Error (sprintf "LLVM index constant %s at width %d: target pointer width %s differs from the source-declared pointer width"
                    (ssaToString resSSA) width targetBitsDesc)
            else Ok ()
        return! renderOperations opaqueTypes source.PointerBits source.ModuleName indexWidthAgreement mmioOperation boundaryOperation operations
    }
    |> Result.mapError (fun msg -> "LLVM target realization: " + msg)

/// Target storage consumes the source-owned entry slot and typed intrinsic
/// incidence. Pointer spelling exists only in this LLVM realization.
type AsyncWork = { Site: NodeId; Call: MLIROp; Delivery: MLIROp }
type AsyncJoin = { Site: NodeId; Function: string; Children: AsyncWork list }

/// Enclose each published child call and its delivery in one runtime task.
/// All launches precede the join; no child gains an ordering dependency.
let realizeAsyncJoins (joins: AsyncJoin list) (input: BackEndInput) : Result<BackEndInput, RealizationError> =
    result {
        let seen = System.Collections.Generic.HashSet<NodeId>()
        let transform operation =
            result {
                match operation with
                | MLIROp.FuncOp(FuncDef(name,parameters,returns,body,visibility)) ->
                    let selected = joins |> List.filter(fun join -> join.Function=name)
                    if selected.IsEmpty then return operation else
                    let! intervals = selected |> collectList(fun join ->
                        result {
                            if not(seen.Add join.Site) then return! Error "Async join has multiple owning definitions." else
                            let position expected =
                                match body |> List.indexed |> List.filter(fun (_,op) -> op=expected) with
                                | [(index,_)] -> Ok index
                                | _ -> Error "Async child call or delivery lacks a unique position in its settled function."
                            return! join.Children |> mapListIndexed(fun ordinal child ->
                                result {
                                    let! first = position child.Call
                                    let! last = position child.Delivery
                                    if first>last then return! Error "Async child delivery precedes its activation." else
                                    return first,last,join,ordinal,child
                                })
                        })
                    let ordered = intervals |> List.sortBy(fun (first,_,_,_,_) -> first)
                    if ordered |> List.pairwise |> List.exists(fun ((_,last,_,_,_),(first,_,_,_,_)) -> last>=first) then
                        return! Error "Async child operation intervals overlap."
                    else
                    let token site = sprintf "%%__clef_async_%d" (NodeId.value site)
                    let output = ResizeArray<MLIROp>()
                    let mutable cursor = 0
                    for first,last,join,ordinal,child in ordered do
                        body |> List.skip cursor |> List.take(first-cursor) |> List.iter output.Add
                        let! rendered = body |> List.skip first |> List.take(last-first+1) |> mapList(opToString input.PointerBits)
                        output.Add(RawMLIR(sprintf "%s = async.execute {\n%s\nasync.yield\n}" (token child.Site) (String.concat "\n" rendered)))
                        if ordinal=join.Children.Length-1 then
                            for work in join.Children do output.Add(RawMLIR(sprintf "async.await %s : !async.token" (token work.Site)))
                        cursor <- last+1
                    body |> List.skip cursor |> List.iter output.Add
                    return MLIROp.FuncOp(FuncDef(name,parameters,returns,List.ofSeq output,visibility))
                | _ -> return operation
            }
        let! operations = input.Operations |> mapList transform
        if seen.Count<>joins.Length then return! Error "Async join has no emitted owning definition." else
        return {input with Operations=operations;Text=NeedsTargetRealization}
    }

let realizeEntryStorage (context: BackEndContext) (input: BackEndInput) : Result<BackEndInput, RealizationError> =
    let refuse reason =
        Error ("LLVM native-entry storage: " + reason)

    result {
        match input.Catalog with
        | Some catalog ->
            let revision = Alex.Correspondence.graph catalog.Scope
            do! BoundaryAdmission.validateEntryArguments revision
        | None -> ()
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
                body
                |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
                |> iterList (fun nested ->
                    match nested with
                    | MLIROp.NativeEntrySlotDecl _
                    | MLIROp.NativeEntrySlotStore _
                    | MLIROp.NativeEntrySlotLoad _ ->
                        refuse "a native storage placeholder occurs inside a solver container"
                    | _ when escaped nested ->
                        refuse "a native storage placeholder occurs inside a solver container"
                    | _ -> refuseSolverStorage nested)
            | _ -> Ok ()

        do! iterList refuseSolverStorage operations

        if
            (required |> List.sort)
            <> (declarations
                |> List.map (fun (name, storage, _, _) -> name, storage)
                |> List.sort)
        then
            return! refuse "the selected source inventory and typed slot declarations disagree"

        if operations |> List.exists escaped then
            return! refuse "an unowned or escaped compiler storage placeholder was emitted"

        if declarations.IsEmpty then
            if
                operations
                |> List.exists (function
                    | MLIROp.NativeEntrySlotStore _
                    | MLIROp.NativeEntrySlotLoad _ -> true
                    | _ -> false)
            then
                return! refuse "a typed storage operation has no owning declaration"

            return input
        else
            let! triple =
                match context.TargetTripleOverride with
                | Some t -> Ok t
                | None -> refuse "the selected target is absent"

            if
                context.DeploymentMode <> Core.Types.Dialects.DeploymentMode.Console
                || (TargetProfiles.libcAmd64 context triple).IsNone
                || input.PointerBits <> Ok 64
            then
                return! refuse "only the selected Linux AMD64 libc executable admits this storage realization"

            let! catalog =
                match input.Catalog with
                | Some c -> Ok c
                | None -> refuse "the current source catalog is absent"

            let graph = Alex.Correspondence.graph catalog.Scope
            let boundary = graph.Emission.Boundary
            do! BoundaryAdmission.validateLoading boundary context |> Result.bindError refuse
            let current = graph.Emission.Storage.ProgramStorage

            let scalar =
                function
                | BoundaryScalar.Integer(bits, _) -> Ok (TInt(IntWidth bits))
                | BoundaryScalar.Boolean -> Ok (TInt(IntWidth 1))
                | BoundaryScalar.Entry _ -> refuse "an imported-entry slot with a nested callback carrier requires its own physical correspondence"
                | BoundaryScalar.ResourceHandle _ -> refuse "a resource signature requires its exact direct conversion and cleanup account; imported-entry storage is not admitted"
                | BoundaryScalar.WritableBytes _ -> refuse "a writable borrow requires its exact direct call; imported-entry storage is not admitted"
                | BoundaryScalar.ReadOnlyBytes _ -> refuse "a read-only buffer requires its exact direct call; imported-entry storage is not admitted"
                | BoundaryScalar.BorrowedBytes _ -> refuse "a borrowed result view requires its exact direct call; imported-entry storage is not admitted"

            let! nativeSlotPairs =
                declarations
                |> mapList (fun (name, storage, formation, signature) ->
                    result {
                        let! binding =
                            match storage.Identity with
                            | ProgramStorageIdentity.BindingSlot binding -> Ok binding
                            | _ -> refuse "an entry slot is not an original program binding"

                        if
                            current.Entries.TryFind storage.Identity <> Some storage
                            || storage.Shape <> ProgramStorageShape.NativeEntry formation
                            || not (graph.Emission.Storage.SlotAuthorities.Contains binding)
                        then
                            return! refuse "a declaration differs from its current source slot/initializer authority"

                        let! entry =
                            match boundary.Entries.TryFind formation with
                            | Some e -> Ok e
                            | None -> refuse "the original entry is absent"

                        if
                            entry.Formation <> formation
                            || not (entry.Transport.Contains binding)
                            || storage.SourceType <> entry.SourceType
                        then
                            return! refuse "the slot lost its original entry, complete source signature or immutable transport"

                        let! imported =
                            match boundary.Imports.TryFind entry.Import with
                            | Some imp -> Ok imp
                            | None -> refuse "the exact import is absent"

                        let! paramTypes = imported.Parameters |> mapList (snd >> scalar)
                        let! resTypes =
                            match imported.Result with
                            | None -> Ok []
                            | Some s -> scalar s |> Result.map List.singleton
                        let expected = TFunc(paramTypes, resTypes)

                        if signature <> expected then
                            return! refuse "the typed storage signature differs from the exact native import"

                        if storage.Bytes <> 8 || storage.Alignment <> 8 then
                            return! refuse "the source slot extent/alignment differs from the actual target pointer storage"

                        let byteView = TMemRefStatic(storage.Bytes, TInt(IntWidth 8))

                        let globals =
                            operations
                            |> List.choose (function
                                | MLIROp.GlobalMemref(found, ty, authority) when found = name -> Some(ty, authority)
                                | _ -> None)

                        if globals <> [ byteView, Some storage ] then
                            return! refuse "a slot lacks its exact source-owned byte declaration"

                        let! addressList =
                            operations
                            |> chooseListIndexed (fun _ op ->
                                match op with
                                | MLIROp.MemRefOp(GetGlobal(value, found, ty)) when found = name ->
                                    if ty <> byteView then
                                        refuse "a slot address has a changed container type"
                                    else
                                        Ok (Some value)
                                | _ -> Ok None)
                        let addresses = Set.ofList addressList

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

                        let! stores =
                            operations
                            |> chooseListIndexed (fun _ op ->
                                match op with
                                | MLIROp.NativeEntrySlotStore(identity, entryId, destination, value) when
                                    identity = storage.Identity
                                    ->
                                    if
                                        entryId <> formation
                                        || destination.Type <> byteView
                                        || not (addresses.Contains destination.SSA)
                                        || value.Type <> signature
                                        || not (values.Contains value.SSA)
                                    then
                                        refuse
                                            "the initializer store lost its exact slot, original formation or native signature"
                                    else
                                        Ok (Some(destination.SSA, value.SSA))
                                | _ -> Ok None)

                        if stores.Length <> 1 then
                            return! refuse "the slot lacks exactly one source initializer store"

                        do!
                            operations
                            |> iterList (function
                                | MLIROp.NativeEntrySlotLoad(identity, entryId, source, resVal) when
                                    identity = storage.Identity
                                    ->
                                    match resVal.SSA with
                                    | V(node, _) ->
                                        let node = NodeId node
                                        if
                                            entryId <> formation
                                            || source.Type <> byteView
                                            || not (addresses.Contains source.SSA)
                                            || resVal.Type <> signature
                                            || not (entry.Transport.Contains node)
                                        then
                                            refuse "a reload lost its exact slot, entry transport or native signature"
                                        else Ok ()
                                    | _ -> refuse "a reload result has no original source occurrence"
                                | MLIROp.MemRefOp(Load(_, address, _, _, _))
                                | MLIROp.MemRefOp(Store(_, address, _, _, _)) when addresses.Contains address ->
                                    refuse "an ordinary memory operation escaped the typed entry slot protocol"
                                | _ -> Ok ())

                        return storage.Identity, (name, storage, formation, signature, addresses)
                    })
            let nativeSlots = Map.ofList nativeSlotPairs

            if nativeSlots.Count <> declarations.Length then
                return! refuse "a source entry slot has duplicate declarations"

            let named =
                nativeSlots.Values |> Seq.map (fun (name, _, _, _, _) -> name) |> Set.ofSeq

            if named.Count <> declarations.Length then
                return! refuse "two entry slots share an emitted global name"

            if (named |> Seq.map symbolName |> Set.ofSeq).Count <> declarations.Length then
                return! refuse "two entry slots share a serialized global name"

            let lookup identity formation =
                match nativeSlots.TryFind identity with
                | None -> refuse "a typed operation names an undeclared slot"
                | Some slot ->
                    let _, _, actual, _, _ = slot
                    if actual <> formation then
                        refuse "a typed operation names a different entry formation"
                    else
                        Ok slot

            let valueName = ssaToString
            let symbolName = symbolName
            let signatureName ty = typeToString input.PointerBits ty |> Result.bindError refuse

            let rec transform operation : Result<MLIROp list, string> =
                match operation with
                | MLIROp.NativeEntrySlotDecl _ -> Ok []
                | MLIROp.GlobalMemref(name, _, _) when named.Contains name ->
                    let _, storage, _, _, _ =
                        nativeSlots.Values |> Seq.find (fun (found, _, _, _, _) -> found = name)

                    Ok [
                        MLIROp.RawMLIR(
                            sprintf
                                "llvm.mlir.global internal @%s() {alignment = %d : i64} : !llvm.ptr {\n  %%initial = llvm.mlir.zero : !llvm.ptr\n  llvm.return %%initial : !llvm.ptr\n}"
                                (symbolName name)
                                storage.Alignment
                        )
                    ]
                | MLIROp.MemRefOp(GetGlobal(value, name, _)) when named.Contains name ->
                    Ok [
                        MLIROp.RawMLIR(
                            sprintf "%s = llvm.mlir.addressof @%s : !llvm.ptr" (valueName value) (symbolName name)
                        )
                    ]
                | MLIROp.NativeEntrySlotStore(identity, formation, destination, value) ->
                    result {
                        let! _, _, _, signature, _ = lookup identity formation
                        let! sigStr = signatureName signature
                        let stored = valueName destination.SSA + "_native_entry_store"
                        return [
                            MLIROp.RawMLIR(
                                sprintf
                                    "%s = builtin.unrealized_conversion_cast %s : %s to !llvm.ptr\nllvm.store %s, %s : !llvm.ptr, !llvm.ptr"
                                    stored
                                    (valueName value.SSA)
                                    sigStr
                                    stored
                                    (valueName destination.SSA)
                            )
                        ]
                    }
                | MLIROp.NativeEntrySlotLoad(identity, formation, source, resVal) ->
                    result {
                        let! _, _, _, signature, _ = lookup identity formation
                        let! sigStr = signatureName signature
                        let loaded = valueName resVal.SSA + "_native_entry_load"
                        return [
                            MLIROp.RawMLIR(
                                sprintf
                                    "%s = llvm.load %s : !llvm.ptr -> !llvm.ptr\n%s = builtin.unrealized_conversion_cast %s : !llvm.ptr to %s"
                                    loaded
                                    (valueName source.SSA)
                                    (valueName resVal.SSA)
                                    loaded
                                    sigStr
                            )
                        ]
                    }
                | MLIROp.FuncOp(FuncDef(name, args, results, body, visible)) ->
                    collectList transform body
                    |> Result.map (fun b -> [ MLIROp.FuncOp(FuncDef(name, args, results, b, visible)) ])
                | MLIROp.NoUnwindFunction(FuncDef(name, args, results, body, visible)) ->
                    collectList transform body
                    |> Result.map (fun b -> [ MLIROp.NoUnwindFunction(FuncDef(name, args, results, b, visible)) ])
                | MLIROp.SCFOp(If(condition, yes, no, resOpt)) ->
                    result {
                        let! yesBody = collectList transform yes
                        let! noBody =
                            match no with
                            | None -> Ok None
                            | Some branch -> collectList transform branch |> Result.map Some
                        return [ MLIROp.SCFOp(If(condition, yesBody, noBody, resOpt)) ]
                    }
                | MLIROp.SCFOp(While(condition, body)) ->
                    result {
                        let! condBody = collectList transform condition
                        let! loopBody = collectList transform body
                        return [ MLIROp.SCFOp(While(condBody, loopBody)) ]
                    }
                | MLIROp.SCFOp(For(induction, lower, upper, step, body)) ->
                    collectList transform body
                    |> Result.map (fun b -> [ MLIROp.SCFOp(For(induction, lower, upper, step, b)) ])
                | MLIROp.SCFOp(IndexSwitch(selector, cases, fallback, results)) ->
                    result {
                        let! transformedCases =
                            cases
                            |> mapList (fun (tag, body) ->
                                collectList transform body |> Result.map (fun b -> tag, b))
                        let! transformedFallback = collectList transform fallback
                        return [ MLIROp.SCFOp(IndexSwitch(selector, transformedCases, transformedFallback, results)) ]
                    }
                | MLIROp.HWOp(HWModule(name, inputs, outputs, body)) ->
                    collectList transform body
                    |> Result.map (fun b -> [ MLIROp.HWOp(HWModule(name, inputs, outputs, b)) ])
                | MLIROp.SMTOp(SMTSolver body) ->
                    collectList transform body
                    |> Result.map (fun b -> [ MLIROp.SMTOp(SMTSolver b) ])
                | MLIROp.Block(label, body) ->
                    collectList transform body
                    |> Result.map (fun b -> [ MLIROp.Block(label, b) ])
                | MLIROp.Region body ->
                    collectList transform body
                    |> Result.map (fun b -> [ MLIROp.Region b ])
                | operation -> Ok [ operation ]

            let! realized = collectList transform input.Operations

            if
                realized
                |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
                |> List.exists (function
                    | MLIROp.NativeEntrySlotDecl _
                    | MLIROp.NativeEntrySlotStore _
                    | MLIROp.NativeEntrySlotLoad _ -> true
                    | _ -> false)
            then
                return! refuse "a compiler storage placeholder escaped target realization"

            return
                { input with
                    Operations = realized
                }
    }
