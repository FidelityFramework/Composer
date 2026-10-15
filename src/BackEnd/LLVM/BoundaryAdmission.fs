/// Admit only the scalar C ABI for which the backend has a physical realization.
/// Baker already owns declarations, signedness, ranges and adaptation proofs.
module BackEnd.LLVM.BoundaryAdmission

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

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
            elif runtime.IsNone then
                fail "the actual target/runtime is not the admitted Linux AMD64 libc process"
            elif
                contract.Runtime <> "libc"
                || contract.Os <> "linux"
                || contract.Arch <> "x86_64"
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
let validate (input: BackEndInput) (context: BackEndContext) =
    let imports = input.Operations |> List.choose (function
        | MLIROp.FuncOp(BoundaryFuncDecl(declaration, _, _)) -> Some declaration
        | _ -> None)
    let runtime = context.TargetTripleOverride |> Option.bind (TargetProfiles.libcAmd64 context)
    let boundary =
        input.Catalog
        |> Option.map (fun catalog -> (Alex.Correspondence.graph catalog.Scope).Emission.Boundary)
    let unsupportedInteger = function
        | BoundaryScalar.Integer((32 | 64), _) -> false
        | _ -> true
    let unsupportedScalar = function
        | BoundaryScalar.Entry invocation ->
            match boundary |> Option.bind (fun current -> current.CallbackInvocations.TryFind invocation) with
            | Some callback ->
                callback.Signature.CallingConvention <> "CDecl"
                || (callback.Signature.Parameters @ Option.toList callback.Signature.Result
                    |> List.exists unsupportedInteger)
            | None -> true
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
        input.Operations
        |> List.tryPick (function
            | MLIROp.FuncOp(BoundaryFuncDecl(declaration, parameters, results)) ->
                try
                    let expected =
                        match boundary with
                        | Some current -> BoundaryAbi.parametersIn current declaration
                        | None -> BoundaryAbi.parameters declaration

                    if parameters <> expected || results <> BoundaryAbi.results declaration then
                        Some $"Boundary '{declaration.Symbol}' physical declaration differs from its current source signature"
                    else
                        None
                with _ ->
                    Some $"Boundary '{declaration.Symbol}' has no exact source-issued physical signature"
            | _ -> None)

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
            else
                let scalars = List.map snd declaration.Parameters @ Option.toList declaration.Result
                scalars |> List.tryFind unsupportedScalar |> Option.map (fun scalar ->
                    match scalar with
                    | BoundaryScalar.Entry _ ->
                        $"Boundary '{declaration.Symbol}' requires an exact source-issued CDecl entry account with unextended 32/64-bit integer carriers"
                    | _ ->
                        $"Boundary '{declaration.Symbol}' requires ABI realization for {scalar}; the LLVM SysV AMD64 profile currently realizes only signed/unsigned 32- and 64-bit scalar carriers"))
        |> function Some reason -> Error reason | None -> IntrinsicWriteRealization.validate input context
