module BackEnd.LLVM.WindowsAbi

open System
open System.IO
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

type private ResultBuilder() =
    member _.Return(x: 'T) : Result<'T, string> = Ok x
    member _.ReturnFrom(m: Result<'T, string>) : Result<'T, string> = m
    member _.Bind(m: Result<'T, string>, f: 'T -> Result<'U, string>) : Result<'U, string> = Result.bind f m
    member _.Zero() : Result<unit, string> = Ok ()
    member _.Delay(f: unit -> Result<'T, string>) : unit -> Result<'T, string> = f
    member _.Run(f: unit -> Result<'T, string>) : Result<'T, string> = f ()
    member this.Combine(m: Result<unit, string>, f: unit -> Result<'T, string>) : Result<'T, string> = this.Bind(m, f)
    member _.While(guard: unit -> bool, body: unit -> Result<unit, string>) : Result<unit, string> =
        let mutable state = Ok ()
        while Result.isOk state && guard () do
            state <- body ()
        state
    member this.For(xs: seq<'T>, body: 'T -> Result<unit, string>) : Result<unit, string> =
        use e = xs.GetEnumerator()
        this.While((fun () -> e.MoveNext()), (fun () -> body e.Current))

let private result = ResultBuilder()
let private require condition message : Result<unit, string> = if condition then Ok () else Error message
let private needOption message : 'T option -> Result<'T, string> = function Some value -> Ok value | None -> Error message
let private ioOp (f: unit -> 'T) : Result<'T, string> =
    try Ok (f ())
    with :? IOException | :? UnauthorizedAccessException | :? ArgumentException | :? NotSupportedException as ex -> Error ex.Message

type Entry = { Minimum: bigint; Maximum: bigint }
type Evidence = { InputSha256: string; SourceBitcodeSha256: string; StartupBitcodeSha256: string }

let admit (input: BackEndInput) (context: BackEndContext) : Result<Entry, string> =
    result {
        do! require ((TargetProfiles.windowsAmd64Console context).IsSome) "Windows source ABI requires the explicit Win32 AMD64 console platform"
        let! revision =
            input.Catalog |> Option.map (fun catalog -> Alex.Correspondence.graph catalog.Scope)
            |> needOption "Windows source ABI lacks its current source catalog"
        do! require (revision.Platform.Pointer = Ok 64 && revision.Platform.Register = Ok 64
                     && (revision.Emission.Boundary.Loading |> Option.exists (fun loading -> loading.Contract.Os = "windows" && loading.Contract.Runtime = "win32" && loading.Contract.Library = "kernel32")))
                "Windows source ABI disagrees with the current source platform"
        let! startup = revision.Emission.Storage.Startup |> needOption "Windows source ABI lacks source-owned program initialization"
        let! entryNode = revision.Nodes.TryFind startup.EntryLambda |> needOption "Windows source ABI entry lambda is absent from graph"
        match entryNode.Kind with
        | SemanticKind.Lambda([(_, _, formal)], _, [], _, _) when revision.Emission.Callable.UnitNodes.Contains formal -> ()
        | _ -> return! Error "Windows source ABI requires a no-argument unit entry; use let main ()"
        do! require (startup.Symbol = "main") "Windows source ABI requires the source-owned main startup"
        match input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
              |> List.choose (function FuncOp(FuncDef("main", parameters, results, _, _)) -> Some(parameters, results) | _ -> None) with
        | [([(_, TInt(IntWidth 32))], [TInt(IntWidth 64)])] -> ()
        | _ -> return! Error "Windows source ABI requires a no-argument, register-width integer entry; use let main ()"
        let range = revision.Nodes.TryFind startup.OriginalBody |> Option.bind _.ValueRange
        match range with
        | Some(ValueRange.Bounded(minimum, maximum)) when minimum >= -2147483648I && maximum <= 2147483647I && minimum <= maximum ->
            return { Minimum = minimum; Maximum = maximum }
        | _ -> return! Error "Windows exit status requires a current source range wholly inside signed 32-bit values"
    }
    |> Result.mapError (fun msg ->
        if msg.StartsWith("Windows exit status", StringComparison.Ordinal) then msg
        else "Windows source ABI: " + msg)

/// The source program's register-width result is narrowed only after the current
/// source range gate. Win32 receives the same 32-bit two's-complement status.
let startupLlvm = """target triple = "x86_64-pc-windows-msvc"
@_fltused = constant i32 0
@llvm.used = appending global [1 x ptr] [ptr @_fltused], section "llvm.metadata"
declare i64 @main(i32)
declare dllimport void @ExitProcess(i32) noreturn
define void @composer_entry() noreturn {
  %status = call i64 @main(i32 0)
  %exit = trunc i64 %status to i32
  call void @ExitProcess(i32 %exit)
  unreachable
}
"""

let observeWithBoundary (helpers: Set<string>) (writeHelpers: Set<string>) (foreignImports: Map<string, string list * string>) (indirectCalls: Map<string, (string list * string) list>) path : Result<Evidence, string> =
    result {
        let! membersOpt = EnvironmentLLVM.LinkInputSet.members path
        let! members = membersOpt |> needOption "Windows source link requires separate program and startup modules"
        do! require (members.Length = 2 && (members |> List.map fst |> List.distinct |> List.length) = 2) "Windows source link requires exactly two distinct modules"
        let! linesArr = ioOp (fun () -> File.ReadAllLines path)
        let lines = Array.toList linesArr
        do! require ((lines |> List.filter (fun line -> line.StartsWith("linker\t", StringComparison.Ordinal))) = ["linker\tlld-link"]) "Windows source requires the direct lld-link recipe"
        for argument in ["/machine:x64"; "/subsystem:console"; "/entry:composer_entry"; "/nodefaultlib"; "/out:{output}"] do
            do! require (List.contains ("argument\t" + argument) lines) ("Missing Windows link requirement: " + argument)
        let! image = EnvironmentLLVM.observe path
        do! require (image.DataLayout.Split('-') |> Array.contains "m:w") "Windows source linker inputs lack the Windows data layout"
        let single name =
            image.Functions |> List.filter (fun fn -> fn.Symbol = name) |> function
            | [fn] -> Ok fn
            | _ -> Error ("Missing or ambiguous Windows ABI definition: " + name)
        let! main = single "main"
        do! require ((main.Parameters |> List.map _.IntegerBits) = [Some 32] && main.Result.IntegerBits = Some 64 && main.CallingConvention = 0u && not main.Variadic) "Windows main linker-input signature differs"
        let! startup = single "composer_entry"
        do! require (startup.Parameters.IsEmpty && startup.Result.Kind = 0 && startup.CallingConvention = 0u && not startup.Variadic && startup.Blocks = 1)
                "Windows startup linker-input signature differs"
        match startup.Instructions with
        | [call; narrow; exit; ending] ->
            do! require (call.Opcode = 45 && call.Callee = Some "main" && call.Operands = [EnvironmentLLVM.Integer(32, 0L)] && call.Bits = 64)
                    "Windows startup does not call the current scalar entry"
            do! require (narrow.Opcode = 30 && narrow.Bits = 32 && narrow.Operands = [EnvironmentLLVM.Computed call.Index]) "Windows startup status conversion differs"
            do! require (exit.Opcode = 45 && exit.Callee = Some "ExitProcess" && exit.Operands = [EnvironmentLLVM.Computed narrow.Index]) "Windows startup exit operand differs"
            do! require (ending.Opcode = 7) "Windows startup must terminate after ExitProcess"
            for instruction, resultTy in [call, "i64"; exit, "void"] do
                do! require (instruction.CallSignature |> Option.exists (fun signature ->
                        signature.CallingConvention = 0u && not signature.Variadic
                        && (signature.Parameters |> List.map _.Spelling) = ["i32"] && signature.Result.Spelling = resultTy))
                        "Windows startup call ABI differs"
        | _ -> return! Error "Windows startup has additional or missing instructions"
        let defined = image.Functions |> List.map _.Symbol |> Set.ofList
        do! require (Set.isEmpty (Set.intersect helpers writeHelpers)) "Windows runtime helper accounts overlap"
        do! require (Set.isSubset helpers defined) "Windows requirement helper is missing"
        do! require (Set.isSubset writeHelpers defined) "Windows intrinsic write helper is missing"
        do! require (indirectCalls |> Map.forall (fun caller _ -> defined.Contains caller && caller <> "composer_entry" && not (helpers.Contains caller) && not (writeHelpers.Contains caller)))
                "Windows indirect-call inventory names an absent or runtime-owned function"
        let verifyHelperStackAlloca label (fn: EnvironmentLLVM.Function) =
            let allocas = fn.Instructions |> List.filter (fun row -> row.Opcode = 26)
            require
                (match allocas with
                 | [] -> true
                 | [row] ->
                     row.Block = 0
                     && row.AddressSpace = Some 0u
                     && (row.MemoryType |> Option.map _.Spelling) = Some "i32"
                     && (match row.Operands with [EnvironmentLLVM.Integer((32 | 64), 1L)] -> true | _ -> false)
                     && row.Alignment > 0 && row.Alignment <= 16
                 | _ -> false)
                label
        for fn in image.Functions do
            if helpers.Contains fn.Symbol then
                do! require (fn.Parameters |> List.map _.IntegerBits = [Some 1] && fn.Result.Kind = 0 && fn.CallingConvention = 0u && not fn.Variadic)
                        "Windows requirement helper signature differs"
                do! verifyHelperStackAlloca "Windows requirement helper stack allocation differs" fn
                let imports = fn.Instructions |> List.choose _.Callee |> List.filter (defined.Contains >> not) |> List.distinct |> List.sort
                do! require (imports = ["ExitProcess";"GetStdHandle";"WriteFile"]) "Windows requirement helper imports differ"
                for instruction in fn.Instructions do
                    let expected =
                        match instruction.Callee with
                        | Some "ExitProcess" -> Some(["i32"],"void")
                        | Some "GetStdHandle" -> Some(["i32"],"ptr")
                        | Some "WriteFile" -> Some(["ptr";"ptr";"i32";"ptr";"ptr"],"i32")
                        | _ -> None
                    match expected with
                    | Some (parameters, resultTy) ->
                        do! require (instruction.CallSignature |> Option.exists (fun signature ->
                                signature.CallingConvention = 0u && not signature.Variadic
                                && (signature.Parameters |> List.map _.Spelling) = parameters && signature.Result.Spelling = resultTy))
                                "Windows requirement import ABI differs"
                    | None -> ()
            if writeHelpers.Contains fn.Symbol then
                do! require ((fn.Parameters |> List.map _.Spelling) = ["i64";"ptr";"ptr";"i64";"i64";"i64";"i64"]
                             && fn.Result.Spelling = "i64" && fn.CallingConvention = 0u && not fn.Variadic)
                        "Windows intrinsic write helper signature differs"
                do! verifyHelperStackAlloca "Windows intrinsic write helper stack allocation differs" fn
                let imports = fn.Instructions |> List.choose _.Callee |> List.filter (defined.Contains >> not) |> List.distinct |> List.sort
                do! require (imports = ["GetStdHandle";"WriteFile"]) "Windows intrinsic write helper imports differ"
                for instruction in fn.Instructions do
                    let expected =
                        match instruction.Callee with
                        | Some "GetStdHandle" -> Some(["i32"],"ptr")
                        | Some "WriteFile" -> Some(["ptr";"ptr";"i32";"ptr";"ptr"],"i32")
                        | _ -> None
                    match expected with
                    | Some (parameters, resultTy) ->
                        do! require (instruction.CallSignature |> Option.exists (fun signature ->
                                signature.CallingConvention = 0u && not signature.Variadic
                                && (signature.Parameters |> List.map _.Spelling) = parameters && signature.Result.Spelling = resultTy))
                                "Windows intrinsic write import ABI differs"
                    | None -> ()
            let isUserFunction =
                fn.Symbol <> "composer_entry" && not (helpers.Contains fn.Symbol) && not (writeHelpers.Contains fn.Symbol)
            let observedIndirectSignatures = ResizeArray<string list * string>()
            for instruction in fn.Instructions do
                do! require (instruction.Opcode <> 5 && instruction.Opcode <> 67) "Windows source profile contains an unsupported call form (invoke or callbr)"
                if instruction.Opcode = 45 then
                    let isIndirect =
                        match instruction.CallTarget with
                        | Some(EnvironmentLLVM.Parameter _ | EnvironmentLLVM.Computed _) -> true
                        | _ -> false
                    if isIndirect then
                        do! require isUserFunction
                                (sprintf "Windows runtime or startup function contains an indirect call (%s)" fn.Symbol)
                        match instruction.CallSignature with
                        | Some signature when signature.CallingConvention = 0u && not signature.Variadic ->
                            observedIndirectSignatures.Add(signature.Parameters |> List.map _.Spelling, signature.Result.Spelling)
                        | _ ->
                            return! Error (sprintf "Windows source profile contains an unsupported indirect call ABI (%s)" fn.Symbol)
                    else
                        do! require (instruction.Callee |> Option.exists (fun callee ->
                                defined.Contains callee || (fn.Symbol = "composer_entry" && callee = "ExitProcess")
                                || (helpers.Contains fn.Symbol && List.contains callee ["ExitProcess";"GetStdHandle";"WriteFile"])
                                || (writeHelpers.Contains fn.Symbol && List.contains callee ["GetStdHandle";"WriteFile"])
                                || (isUserFunction
                                    && (match foreignImports.TryFind callee with
                                        | Some(expectedParams, expectedResult) ->
                                            instruction.CallSignature |> Option.exists (fun signature ->
                                                signature.CallingConvention = 0u && not signature.Variadic
                                                && (signature.Parameters |> List.map _.Spelling) = expectedParams
                                                && signature.Result.Spelling = expectedResult)
                                        | None -> false))))
                                (sprintf "Windows source profile contains an unsupported foreign call (%s -> %s)" fn.Symbol (defaultArg instruction.Callee "<unknown>"))
            let remainingIndirect = ResizeArray(indirectCalls.TryFind fn.Symbol |> Option.defaultValue [])
            for signature in observedIndirectSignatures do
                let index = remainingIndirect.IndexOf signature
                do! require (index >= 0)
                        (sprintf "Windows source profile indirect call inventory differs in %s (unexpected (%s) -> %s)"
                            fn.Symbol (String.concat ", " (fst signature)) (snd signature))
                remainingIndirect.RemoveAt index
        let program, runtime = members[0], members[1]
        let! runtimeImage = EnvironmentLLVM.observe (fst runtime)
        do! require (runtimeImage.Functions = [startup]) "Windows startup module contains additional code"
        return { InputSha256 = image.Sha256; SourceBitcodeSha256 = snd program; StartupBitcodeSha256 = snd runtime }
    }
    |> Result.mapError (fun msg -> "Windows ABI observation: " + msg)

let observeWithRuntime (helpers: Set<string>) (writeHelpers: Set<string>) path =
    observeWithBoundary helpers writeHelpers Map.empty Map.empty path

let observeWithHelpers (helpers: Set<string>) path = observeWithRuntime helpers Set.empty path

let observe path = observeWithHelpers Set.empty path

let compileOwnedSource owner observer llvmPath output libraries options cpu storage pool immutable : Result<unit, string> =
    result {
        let runtimePath = Path.ChangeExtension(llvmPath, ".windows-startup.ll")
        do! ioOp (fun () -> File.WriteAllText(runtimePath, startupLlvm))
        let! plans = WindowsStorage.plan storage
        let! progBitcode = Codegen.realizeBitcode owner llvmPath WindowsLink.target plans pool immutable
        let! runtimeBitcode = Codegen.realizeBitcode owner runtimePath WindowsLink.target [] None []
        let inputs = [ progBitcode; runtimeBitcode ]
        let! _ =
            Codegen.linkBitcode owner observer
                { Bitcode = inputs; Output = output; Target = WindowsLink.target; Mode = Core.Types.Dialects.Console
                  Libraries = libraries; Options = options; Cpu = cpu; Cache = None
                  InputSet = Path.ChangeExtension(llvmPath, ".windows-inputs"); StorageScript = Path.ChangeExtension(llvmPath, ".storage.ld") } storage
        return ()
    }
    |> Result.mapError (fun msg -> "Windows source link: " + msg)

let compileOwned owner observer llvmPath output libraries options cpu storage pool =
    compileOwnedSource owner observer llvmPath output libraries options cpu storage pool []

let compile owner observer llvmPath output libraries options cpu =
    compileOwned owner observer llvmPath output libraries options cpu [] None
