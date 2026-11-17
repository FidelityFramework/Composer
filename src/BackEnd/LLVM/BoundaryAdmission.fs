/// Admit only the scalar C ABI for which the backend has a physical realization.
/// Baker already owns declarations, signedness, ranges and adaptation proofs.
module BackEnd.LLVM.BoundaryAdmission

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

/// Only a current per-use source plan may reach target realization. Its source
/// receipt alone never fulfills the corresponding native conversion claim.
let internal validateEntryArguments (revision: Revision) =
    revision.Emission.Boundary.Calls.Values
    |> Seq.toList
    |> List.fold (fun state call ->
        call.Arguments |> List.mapi (fun ordinal operand -> ordinal, operand)
        |> List.fold (fun state (ordinal, operand) ->
            state |> Result.bind (fun () ->
                match operand.OptionalEntry with
                | None -> Ok()
                | Some (BoundaryOptionalEntryChoice.Direct selected) when selected.CaseOrdinal = 0 -> BoundaryAbi.optionalEntryAbsenceConversionAt revision call ordinal operand |> Result.map ignore
                | Some (BoundaryOptionalEntryChoice.Direct _) -> BoundaryAbi.optionalEntryConversionAt revision call ordinal operand |> Result.map ignore
                | Some (BoundaryOptionalEntryChoice.Conditional _) -> BoundaryAbi.optionalEntryConditionalAt revision call ordinal operand |> Result.map ignore)) state) (Ok())

/// The selected backend's finite writable ABI profiles. Source ordinals and
/// adaptation authority remain in the current declaration and call accounts.
let internal writableSignature (imported: BoundaryImport) =
    match imported.Parameters, imported.Result with
    | [_, BoundaryScalar.WritableBytes identity; _, BoundaryScalar.Integer(64, false)], result
        when result.IsNone || result = Some(BoundaryScalar.Integer(64, true)) -> Some(identity, 0, 1)
    | [_, BoundaryScalar.Integer(32, true); _, BoundaryScalar.WritableBytes identity; _, BoundaryScalar.Integer(64, false)],
        Some(BoundaryScalar.Integer(64, true)) -> Some(identity, 1, 2)
    | _ -> None

/// The selected backend's shared-buffer region profile: CDecl, source region
/// formals crossing as the region's aligned `void*`, unextended 32/64-bit
/// integer carriers, and (for a region acquisition) a pointer-width result.
/// Placement, layout, view-use and obligation facts remain source-published;
/// this returns whether the import is the region acquisition.
let internal sharedBufferSignature (revision: Revision) (imported: BoundaryImport) : Result<bool, string> =
    if revision.Platform.Pointer <> Ok 64 then
        Error "the shared-buffer region profile requires the admitted 64-bit pointer dimension"
    elif not (BoundaryAbi.isSharedBufferImport revision imported) then
        Error "the import is not a published shared-buffer region import"
    else
        match BoundaryAbi.sharedBufferIntegrityIn revision |> Result.bind (fun () -> BoundaryAbi.validateSharedBufferFormalsIn revision imported) with
        | Error reason -> Error reason
        | Ok () ->
            let isAcquisition = BoundaryAbi.isSharedBufferAcquisitionImport revision imported
            let parameterOk (formal, scalar) =
                let sourceIsSharedStruct =
                    imported.SourceTypes.TryFind formal
                    |> Option.exists (BoundaryAbi.isSharedBufferStructType revision)
                if sourceIsSharedStruct then
                    match scalar with
                    | BoundaryScalar.ResourceHandle(declaration, false) ->
                        declaration = formal && BoundaryAbi.isSharedBufferFormalAt revision imported formal false
                    | _ -> false
                else
                    match scalar with
                    | BoundaryScalar.ResourceHandle(declaration, nullable) ->
                        (revision.Emission.Boundary.ResourceDeclarations.TryFind declaration
                         |> Option.exists (fun decl -> decl.Identity = declaration && decl.PointerBits = 64 && not nullable))
                        || (declaration = formal && (BoundaryAbi.borrowedCHandleRepAt revision imported formal nullable).IsSome)
                    | BoundaryScalar.ReadOnlyBytes identity ->
                        match revision.Emission.Boundary.ReadOnlyBufferDeclarations.TryFind identity with
                        | Some row -> row.Identity = identity && row.Declaration = imported.Binding
                        | None -> false
                    | BoundaryScalar.WritableBytes identity ->
                        match revision.Emission.Boundary.WritableBufferDeclarations.TryFind identity with
                        | Some row -> row.Identity = identity && row.Declaration = imported.Binding
                        | None -> false
                    | BoundaryScalar.Integer((32 | 64), _) -> true
                    | _ -> false
            let resultOk =
                match imported.Result with
                | None -> not isAcquisition
                | Some(BoundaryScalar.Integer(64, false)) when isAcquisition -> true
                | Some(BoundaryScalar.ResourceHandle(declaration, false)) when isAcquisition && declaration = imported.Binding -> true
                | Some(BoundaryScalar.Integer((32 | 64), _)) -> not isAcquisition
                | Some _ -> false
            if imported.CallingConvention <> "CDecl" then
                Error "the shared-buffer region import requires the CDecl calling convention"
            elif not (List.forall parameterOk imported.Parameters) then
                Error "a shared-buffer parameter is neither its source region formal nor an admitted carrier"
            elif not resultOk then
                Error "the shared-buffer result is neither the acquisition's pointer-width region handle nor an unextended 32/64-bit integer carrier"
            else
                Ok isAcquisition

/// Read the current source loading account; runtime availability and ABI
/// compatibility alone grant no native entry residence.
let internal validateLoading (boundary: BoundaryEmissionProjection) (context: BackEndContext) =
    let calls =
        boundary.Calls.Values
        |> Seq.filter (fun call -> call.Entry.IsSome)
        |> Seq.toList

    let customImports =
        boundary.Imports.Values
        |> Seq.filter (fun imported -> imported.Library <> "c")
        |> Seq.toList

    let fail reason =
        Error("Boundary entry loading: " + reason)

    if boundary.Entries.IsEmpty && boundary.ClosedEntries.IsEmpty && boundary.CallbackInvocations.IsEmpty
       && calls.IsEmpty && customImports.IsEmpty && context.NativeLink.Archives.IsEmpty then
        Ok()
    else
        match boundary.Loading with
        | None -> fail "the current source loading account is absent"
        | Some loading ->
            let contract = loading.Contract

            let runtime =
                context.TargetTripleOverride |> Option.bind (TargetProfiles.libcAmd64 context)

            if
                [
                    contract.Identity
                    contract.Version
                    contract.Source
                    contract.Library
                    loading.Selector
                ]
                |> List.exists System.String.IsNullOrWhiteSpace
            then
                fail "the external loading assumption has incomplete identity, version, source or selector"
            elif context.DeploymentMode <> Core.Types.Dialects.Console then
                fail "the selected artifact is not a process executable; exported-library entry loading is unsupported"
            elif runtime.IsNone && (TargetProfiles.windowsAmd64Console context).IsNone then
                fail "the actual target/runtime is not the admitted Linux AMD64 libc process"
            elif
                (if (TargetProfiles.windowsAmd64Console context).IsSome then
                    contract.Runtime <> "win32" || contract.Os <> "windows" || contract.Arch <> "x86_64"
                    || contract.Library <> "kernel32" || not boundary.Imports.IsEmpty
                    || not boundary.Entries.IsEmpty || not boundary.ClosedEntries.IsEmpty
                    || not boundary.CallbackInvocations.IsEmpty || not calls.IsEmpty
                 else contract.Runtime <> "libc" || contract.Os <> "linux" || contract.Arch <> "x86_64")
            then
                fail "the stated library/runtime/OS/architecture differs from the actual Console libc link recipe"
            elif
                (contract.Library <> "c"
                 && not (context.ExternLibraries.Contains contract.Library))
                || (customImports
                    |> List.exists (fun imported -> imported.Library <> contract.Library))
            then
                fail "the custom import library differs from the exact selected source loading contract or actual link libraries"
            elif context.NativeLink.Archives |> List.exists (fun input -> input.Library <> contract.Library) then
                fail "the explicit archive differs from the exact selected source loading library"
            elif contract.Library <> "c" &&
                (match context.NativeLink.Archives with
                 | [input] -> not (System.IO.Path.IsPathRooted input.Path) || System.String.IsNullOrWhiteSpace input.Sha256
                 | _ -> true) then
                fail "the custom library has no exact explicitly selected static archive input"
            elif
                contract.LoadAt <> "ProcessStartup"
                || contract.LiveUntil <> "ProcessTermination"
                || contract.Unloading <> "Forbidden"
                || contract.ExportedLibrary <> "Forbidden"
            then
                fail "the stated load, residence, unloading or exported-library policy is unsupported"
            else
                let entryFailure =
                    boundary.Entries
                    |> Map.toList
                    |> List.tryPick (fun (formation, entry) ->
                        if
                            entry.Formation <> formation
                            || entry.Loading <> loading.Identity
                            || not (entry.Transport.Contains formation)
                        then
                            Some "an entry lacks its exact current formation/loading/transport account"
                        else
                            match boundary.Imports.TryFind entry.Import with
                            | Some imported when
                                imported.Identity = entry.Import
                                && imported.Binding = entry.Declaration
                                && imported.Library = contract.Library
                                ->
                                None
                            | _ -> Some "an entry lacks its exact declared import under the selected loading library")

                let callFailure =
                    calls
                    |> List.tryPick (fun call ->
                        match boundary.Entries.TryFind call.Entry.Value with
                        | Some entry when entry.Import = call.Import && entry.Transport.Contains call.Callee -> None
                        | _ -> Some "an invocation lacks its exact current entry/import/callee transport account")

                match entryFailure |> Option.orElse callFailure with
                | Some reason -> fail reason
                | None -> Ok()

/// This initial SysV AMD64 profile uses unextended i32/i64 C carriers. Narrow
/// integers and Boolean need explicit argument AND result extension attributes;
/// admitting them from their signless MLIR types would lose source ABI facts.
/// LLVM ABI attributes: https://llvm.org/docs/LangRef.html#parameter-attributes
let regionImports (revision:Revision) =
    revision.Emission.Memory.Operations.Values |> Seq.choose(function MemoryWitnessOperation.Region row -> row.Runtime | _ -> None)
    |> Seq.toList |> List.distinct

let isRegionImport (revision:Revision) identity =
    regionImports revision |> List.exists(fun runtime -> runtime.Acquire=identity || runtime.Release=identity)

/// A finite libc mapping realization, bound to the generated declarations.
let validateRegionImports (revision:Revision) =
    regionImports revision |> List.fold(fun state runtime -> state |> Result.bind(fun () ->
        match revision.Emission.Boundary.Imports.TryFind runtime.Acquire,revision.Emission.Boundary.Imports.TryFind runtime.Release with
        | Some acquire,Some release ->
            let contract=runtime.Contract
            let acquisition =
                match acquire.Parameters |> List.map snd,acquire.Result with
                | [BoundaryScalar.ResourceHandle(_,true);BoundaryScalar.Integer(64,false);BoundaryScalar.Integer(32,true)
                   BoundaryScalar.Integer(32,true);BoundaryScalar.Integer(32,true);BoundaryScalar.Integer(64,true)],Some(BoundaryScalar.Integer(64,false)) -> true
                | _ -> false
            let retirement =
                match release.Parameters |> List.map snd,release.Result with
                | [BoundaryScalar.ResourceHandle(_,false);BoundaryScalar.Integer(64,false)],Some(BoundaryScalar.Integer(32,true)) -> true
                | _ -> false
            if not(acquisition && retirement && acquire.Library="c" && release.Library="c" && acquire.Symbol="mmap" && release.Symbol="munmap"
                   && acquire.CallingConvention="CDecl" && release.CallingConvention="CDecl" && revision.Platform.Pointer=Ok 64
                   && contract.Address=0L && contract.Protection=3L && contract.Flags=34L && contract.FileDescriptor= -1L && contract.Offset=0L
                   && contract.FailureValue= -1L && contract.ReleaseSuccess=0L && contract.FailureAction="Abort") then
                Error "Region storage requires its exact declared Linux libc private-anonymous mmap/munmap profile."
            else Ok()
        | _ -> Error "Region storage lost its generated mapping imports.")) (Ok())

let private validatePlain (input: BackEndInput) (context: BackEndContext) =
    let resourceImports = input.Operations |> List.choose (function ResourceImport declaration -> Some declaration | _ -> None)
    let imports = input.Operations |> List.choose (function
        | MLIROp.FuncOp(BoundaryFuncDecl(declaration, _, _)) -> Some declaration
        | _ -> None) |> fun portable -> portable @ resourceImports
    let runtime = context.TargetTripleOverride |> Option.bind (TargetProfiles.libcAmd64 context)
    let revision =
        input.Catalog
        |> Option.map (fun catalog -> Alex.Correspondence.graph catalog.Scope)
    let boundary =
        revision
        |> Option.map _.Emission.Boundary
    let unsupportedInteger = function
        | BoundaryScalar.Integer((32 | 64), _) -> false
        | _ -> true
    let unsupportedResultScalar (enclosingImport: BoundaryImport) = function
        | BoundaryScalar.BorrowedBytes identity ->
            match boundary |> Option.bind (fun current -> current.BorrowedResultViewDeclarations.TryFind identity) with
            | Some row -> row.Identity <> identity || row.Declaration <> enclosingImport.Binding
            | None -> true
        | scalar -> unsupportedInteger scalar
    let unsupportedParameterScalar (enclosingImport: BoundaryImport) = function
        | BoundaryScalar.ReadOnlyBytes identity ->
            match boundary |> Option.bind (fun current -> current.ReadOnlyBufferDeclarations.TryFind identity) with
            | Some row -> row.Identity <> identity || row.Declaration <> enclosingImport.Binding
            | None -> true
        | BoundaryScalar.WritableBytes identity ->
            match boundary |> Option.bind (fun current -> current.WritableBufferDeclarations.TryFind identity) with
            | Some row -> row.Identity <> identity || row.Declaration <> enclosingImport.Binding
            | None -> true
        | BoundaryScalar.BorrowedBytes _ -> true
        | BoundaryScalar.ResourceHandle(identity, nullable) ->
            match revision, boundary with
            | Some rev, Some current ->
                let isLifecycle =
                    current.ResourceDeclarations.Values
                    |> Seq.exists (fun decl -> decl.Acquisition = enclosingImport.Binding || decl.Release = enclosingImport.Binding)
                isLifecycle
                || not (
                    (current.ResourceDeclarations.TryFind identity
                     |> Option.exists (fun decl -> decl.Identity = identity && decl.PointerBits = 64))
                    || (enclosingImport.Parameters
                        |> List.exists (fun (formal, s) ->
                            s = BoundaryScalar.ResourceHandle(identity, nullable)
                            && identity = formal
                            && (BoundaryAbi.borrowedCHandleRepAt rev enclosingImport formal nullable).IsSome)))
                || (BoundaryAbi.validateImportCarriersIn current enclosingImport |> Result.isError)
                || (current.Calls.Values |> Seq.exists (fun call -> call.Import = enclosingImport.Identity && call.Resource.IsSome))
            | _ -> true
        | BoundaryScalar.Entry invocation ->
            match revision, boundary |> Option.bind (fun current -> current.CallbackInvocations.TryFind invocation) with
            | Some rev, Some callback ->
                let current = rev.Emission.Boundary
                callback.Identity <> invocation
                || callback.Import <> enclosingImport.Identity
                || callback.Signature.CallingConvention <> "CDecl"
                || (BoundaryAbi.tryCallbackSignatureTypeAt rev invocation |> Result.isError)
                || (callback.Signature.Parameters
                    |> List.mapi (fun ordinal scalar ->
                        match scalar with
                        | BoundaryScalar.ReadOnlyBytes decl ->
                            match current.CountedEntryArrays.TryFind decl with
                            | Some counted ->
                                counted.Identity <> decl || counted.Invocation <> invocation || counted.Contract.Argument <> ordinal
                            | None -> true
                        | BoundaryScalar.ResourceHandle(decl, nullable) ->
                            not (
                                (current.ResourceDeclarations.TryFind decl
                                 |> Option.exists (fun r -> r.Identity = decl && r.PointerBits = 64))
                                || (decl = callback.Formal
                                    && (BoundaryAbi.callbackHandleRepAt rev enclosingImport callback.Formal ordinal nullable).IsSome))
                        | _ -> unsupportedInteger scalar)
                    |> List.exists id)
                || (callback.Signature.Result |> Option.exists unsupportedInteger)
            | _ -> true
        | scalar -> unsupportedInteger scalar
    let spatial = input.Operations |> List.exists (function MLIROp.SpatialModule _ -> true | _ -> false)
    let entryImports =
        input.Operations
        |> Seq.collect Core.WitnessArtifacts.flatten
        |> Seq.collect (function
            | MLIROp.FuncOp(FuncConstant(_, symbol, _)) ->
                imports |> List.filter (fun imported -> imported.Symbol = symbol) |> List.map _.Identity
            | _ -> [])
        |> Set.ofSeq

    let loading =
        match boundary with
        | None when not entryImports.IsEmpty || (imports |> List.exists (fun imported -> imported.Library <> "c")) ->
            Error "Boundary entry loading: a native function constant has no current source catalog"
        | None -> Ok()
        | Some boundary ->
            if entryImports |> Set.exists (fun imported ->
                boundary.Entries |> Map.exists (fun _ entry -> entry.Import = imported) |> not) then
                Error "Boundary entry loading: a native function constant has no source-issued entry account for its exact import"
            elif
                boundary.Entries
                |> Map.exists (fun _ entry ->
                    boundary.Imports.TryFind entry.Import
                    |> Option.exists (fun imported -> not (List.contains imported imports)))
            then
                Error "Boundary entry loading: an entry has no exact witnessed boundary declaration"
            else
                validateLoading boundary context

    let signatureFailure =
        let activeBoundary = boundary |> Option.defaultValue Fidelity.PSG.Empty.boundary
        let tryResultsIn current (declaration: BoundaryImport) =
            match declaration.Result with
            | None -> Ok []
            | Some scalar -> BoundaryAbi.tryScalarTypeIn current Set.empty scalar |> Result.map List.singleton
        input.Operations
        |> List.tryPick (function
            | MLIROp.FuncOp(BoundaryFuncDecl(declaration, parameters, results)) ->
                let expected =
                    match revision with
                    | Some rev when BoundaryAbi.isSharedBufferImport rev declaration ->
                        BoundaryAbi.tryParametersInRevision rev declaration, BoundaryAbi.tryResultsInRevision rev declaration
                    | _ -> BoundaryAbi.tryParametersIn activeBoundary declaration, tryResultsIn activeBoundary declaration
                match expected with
                | Ok expectedParameters, Ok expectedResults ->
                    if parameters <> expectedParameters || results <> expectedResults then
                        Some $"Boundary '{declaration.Symbol}' physical declaration differs from its current source signature"
                    else
                        None
                | Error _, _
                | _, Error _ ->
                    Some $"Boundary '{declaration.Symbol}' has no exact source-issued physical signature"
            | _ -> None)

    let resourceFailure (imported: BoundaryImport) =
        let fail reason = Some $"Resource boundary '{imported.Symbol}': {reason}"
        match revision, boundary with
        | _, None
        | None, _ -> fail "the current source catalog is absent"
        | Some rev, Some current when current.Imports.TryFind imported.Identity <> Some imported ->
            fail "the deferred import differs from its complete current source declaration"
        | Some rev, Some current ->
            let isLifecycleBinding =
                List.contains imported resourceImports
                && (current.ResourceDeclarations.Values
                    |> Seq.exists (fun decl -> decl.Acquisition = imported.Binding || decl.Release = imported.Binding))
            let identities =
                (List.map snd imported.Parameters @ Option.toList imported.Result)
                |> List.choose (function BoundaryScalar.ResourceHandle(identity, _) -> Some identity | _ -> None)
                |> List.distinct
            if isLifecycleBinding then
                match identities with
                | [identity] ->
                    match current.ResourceDeclarations.TryFind identity with
                    | Some declaration when declaration.Identity = identity && declaration.PointerBits = 64 ->
                        let signature =
                            if imported.Binding = declaration.Acquisition then
                                imported.Result = Some(BoundaryScalar.ResourceHandle(identity, true))
                                && (imported.Parameters |> List.forall (fun (_, scalar) ->
                                    match scalar with
                                    | BoundaryScalar.Integer _ -> not (unsupportedInteger scalar)
                                    | BoundaryScalar.Boolean -> true
                                    | _ -> false))
                            elif imported.Binding = declaration.Release then
                                declaration.ReleaseOrdinal = 0
                                && (imported.Result.IsNone || imported.Result = Some(BoundaryScalar.Integer(32, true)))
                                && imported.Parameters = [declaration.ReleaseFormal, BoundaryScalar.ResourceHandle(identity, false)]
                            else false
                        if not signature then fail "the native signature differs from the exact acquisition/unary-void release profile"
                        elif current.Calls.Values |> Seq.exists (fun call ->
                            call.Import = imported.Identity
                            && (call.Entry.IsSome ||
                                (match call.Resource with
                                 | Some(BoundaryResourceUse.AcquireNullable resource) ->
                                     imported.Binding <> declaration.Acquisition || resource.Declaration <> identity
                                 | Some(BoundaryResourceUse.ReleaseOwned resource) ->
                                     imported.Binding <> declaration.Release || resource.Declaration <> identity
                                 | None -> true))) then
                            fail "an invocation lacks its exact direct resource conversion and cleanup account"
                        else None
                    | _ -> fail "the selected target has no exact current opaque resource declaration"
                | _ -> fail "the native signature has no unique source resource declaration"
            else
                let validResult =
                    match imported.Result with
                    | Some(BoundaryScalar.ResourceHandle _) -> false
                    | Some scalar -> not (unsupportedResultScalar imported scalar)
                    | None -> true
                let validParameters =
                    imported.Parameters
                    |> List.forall (fun (formal, scalar) ->
                        match scalar with
                        | BoundaryScalar.ResourceHandle(identity, nullable) ->
                            (current.ResourceDeclarations.TryFind identity
                             |> Option.exists (fun decl -> decl.Identity = identity && decl.PointerBits = 64))
                            || (identity = formal && (BoundaryAbi.borrowedCHandleRepAt rev imported formal nullable).IsSome)
                        | _ -> not (unsupportedParameterScalar imported scalar))
                if not validResult || not validParameters || (BoundaryAbi.validateImportCarriersIn current imported |> Result.isError) then
                    fail "the native signature has no exact current borrowed resource handle or carrier declaration"
                elif current.Calls.Values |> Seq.exists (fun call -> call.Import = imported.Identity && call.Resource.IsSome) then
                    fail "a borrowed resource handle call has an unexpected lifecycle conversion or cleanup account"
                else
                    None

    let sharedBufferFailure (imported: BoundaryImport) =
        let fail reason = Some $"Shared-buffer boundary '{imported.Symbol}': {reason}"
        match revision, boundary with
        | _, None
        | None, _ -> fail "the current source catalog is absent"
        | Some _, Some current when current.Imports.TryFind imported.Identity <> Some imported ->
            fail "the import differs from its exact current source declaration"
        | Some rev, Some current ->
            match sharedBufferSignature rev imported with
            | Error reason -> fail reason
            | Ok isAcquisition ->
                let calls = current.Calls.Values |> Seq.filter (fun call -> call.Import = imported.Identity) |> Seq.toList
                let callFailure =
                    calls |> List.tryPick (fun call ->
                        if call.Entry.IsSome || call.Resource.IsSome || call.Result <> imported.Result then
                            Some "an invocation carries an entry, resource lifecycle or result account outside its region role"
                        else
                            match BoundaryAbi.validateSharedBufferCallAt rev call with
                            | Ok(true, acquisition) when acquisition = isAcquisition -> None
                            | Ok _ -> Some "an invocation differs from its published BoundarySharedBufferViewUse region role"
                            | Error reason -> Some reason)
                match callFailure with
                | Some reason -> fail reason
                | None -> None

    let writableFailure (imported: BoundaryImport) =
        let fail reason = Some $"Writable boundary '{imported.Symbol}': {reason}"
        match boundary with
        | None -> fail "the current source catalog is absent"
        | Some current when current.Imports.TryFind imported.Identity <> Some imported ->
            fail "the import differs from its exact current source declaration"
        | Some current ->
            match writableSignature imported with
            | Some(identity, bufferOrdinal, countOrdinal) ->
                let bufferFormal = imported.Parameters[bufferOrdinal] |> fst
                let countFormal = imported.Parameters[countOrdinal] |> fst
                match current.WritableBufferDeclarations.TryFind identity with
                | Some declaration when declaration.Declaration = imported.Binding
                                        && declaration.Parameter = bufferOrdinal && declaration.CountParameter = countOrdinal
                                        && declaration.BufferFormal = bufferFormal && declaration.CountFormal = countFormal ->
                    let calls = current.Calls |> Map.toList |> List.filter (fun (_, call) -> call.Import = imported.Identity)
                    if calls.IsEmpty then fail "the writable import has no exact direct source invocation"
                    elif calls |> List.exists (fun (site, call) ->
                        match current.WritableBufferUses.TryFind(site, bufferOrdinal),
                              List.tryItem bufferOrdinal call.Arguments, List.tryItem countOrdinal call.Arguments with
                        | Some borrow, Some buffer, Some count ->
                            borrow.Call <> site || borrow.Declaration <> identity || borrow.Parameter <> bufferOrdinal || borrow.CountParameter <> countOrdinal
                            || borrow.Buffer <> buffer.Actual || borrow.Count <> count.Actual
                            || buffer.Abi <> BoundaryScalar.WritableBytes identity || buffer.Adaptation.IsSome
                            || count.Abi <> BoundaryScalar.Integer(64, false)
                            || (call.Arguments |> List.map (fun argument -> argument.Formal, argument.Abi)) <> imported.Parameters
                            || call.Entry.IsSome || call.Resource.IsSome || call.Result <> imported.Result
                            || (imported.Result.IsNone && call.ResultAdaptation.IsSome)
                        | _ -> true) then
                        fail "an invocation lost its exact direct buffer/count use or declared result"
                    else None
                | _ -> fail "the import differs from its exact source writable declaration and native ordinals"
            | _ -> fail "the writable realization requires byte buffer/count or signed-32 scalar/buffer/count with its declared result"

    if loading.IsError then loading
    elif signatureFailure.IsSome then Error signatureFailure.Value
    elif spatial then Error "LLVM has no realization of source spatial declarations; select their declared hardware or kernel backend."
    else
        imports |> List.tryPick (fun declaration ->
            if runtime.IsNone then
                Some $"Boundary '{declaration.Symbol}' has no admitted C ABI realization for the selected target/runtime"
            elif input.PointerBits <> Ok 64 then
                Some $"Boundary '{declaration.Symbol}' witnessed pointer dimension disagrees with the selected 64-bit ABI"
            elif declaration.CallingConvention <> "CDecl" then
                Some $"Boundary '{declaration.Symbol}' requires an unimplemented calling convention: {declaration.CallingConvention}"
            elif revision |> Option.exists(fun revision -> isRegionImport revision declaration.Identity) then None
            elif revision |> Option.exists (fun rev -> BoundaryAbi.isSharedBufferImport rev declaration) then
                sharedBufferFailure declaration
            elif List.contains declaration resourceImports then resourceFailure declaration
            elif declaration.Parameters |> List.exists (function _, BoundaryScalar.WritableBytes _ -> true | _ -> false) then
                writableFailure declaration
            else
                let badParam =
                    declaration.Parameters
                    |> List.map snd
                    |> List.tryFind (unsupportedParameterScalar declaration)
                let badResult =
                    declaration.Result
                    |> Option.filter (unsupportedResultScalar declaration)
                Option.orElse badParam badResult |> Option.map (fun scalar ->
                    match scalar with
                    | BoundaryScalar.Entry _ ->
                        $"Boundary '{declaration.Symbol}' requires an exact source-issued CDecl entry account with unextended 32/64-bit integer carriers"
                    | _ ->
                        $"Boundary '{declaration.Symbol}' requires ABI realization for {scalar}; the LLVM SysV AMD64 profile currently realizes only signed/unsigned 32- and 64-bit scalar carriers"))
        |> function Some reason -> Error reason | None -> IntrinsicWriteRealization.validate input context

let validate (input: BackEndInput) (context: BackEndContext) =
    let admission =
        input.Catalog
        |> Option.map (fun catalog -> Alex.Correspondence.graph catalog.Scope)
        |> Option.map (fun revision ->
            validateEntryArguments revision |> Result.bind (fun () ->
                let regions = revision.Emission.Memory.Operations.Values |> Seq.choose (function
                    | MemoryWitnessOperation.Region row when row.Kind=MemoryRegionKind.Create || row.Kind=MemoryRegionKind.CopyOut -> Some row
                    | _ -> None) |> Seq.toList
                match regions |> List.tryFind(fun row -> row.Runtime.IsNone) with
                | None -> validateRegionImports revision
                | Some row -> Error(sprintf "Region storage at %d has no source-published OS allocation/release boundary contract." (NodeId.value row.Site))))
        |> Option.defaultValue (Ok())
    admission |> Result.bind (fun () -> validatePlain input context)
