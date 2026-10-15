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
        let passes =
            [ "expand-strided-metadata"; indexPass "finalize-memref-to-llvm"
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

/// Target-only composition. The caller supplies source validation before any
/// unresolved access is realized; portable container grammar remains in Alex.
let private renderOperations pointer moduleName mmioOperation operations =
    let rec render operation =
        match containerFrame pointer operation with
        | Some parts -> renderParts parts
        | None ->
            match operation with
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
                let pending = OperationStructure.flatten [operation] |> List.exists (function MmioLoad _ | MmioStore _ -> true | _ -> false)
                if pending then invalidOp "LLVM MMIO target realization has no portable frame for its enclosing operation"
                opToString pointer operation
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
        renderOperations pointer moduleName
            (fun _ _ _ _ -> invalidOp "Unresolved MMIO intent requires its current source access account") operations |> Ok
    with error -> Error("LLVM target formatting: " + error.Message)

/// Only the selected backend composes target leaves with portable container
/// frames. The source input and its portable-text status remain unchanged.
let renderTargetModule (context: BackEndContext) (source: BackEndInput) operations =
    try
        WitnessedInput.validate source |> Result.defaultWith invalidOp
        let catalog = source.Catalog |> Option.defaultWith (fun () -> invalidOp "LLVM target text requires the current source catalog")
        let revision = Alex.Correspondence.graph catalog.Scope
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
        renderOperations source.PointerBits source.ModuleName mmioOperation operations |> Ok
    with error -> Error("LLVM target realization: " + error.Message)

/// Target storage consumes the source-owned entry slot and typed intrinsic
/// incidence. Pointer spelling exists only in this LLVM realization.
let realizeEntryStorage (context: BackEndContext) (input: BackEndInput) =
    let refuse reason =
        invalidOp ("LLVM native-entry storage: " + reason)

    try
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
            let signatureName = typeToString input.PointerBits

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
