module BackEnd.LLVM.WindowsAbi

open System
open System.IO
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

let private require condition message = if not condition then invalidOp message
let private need = function Ok value -> value | Error reason -> invalidOp reason

type Entry = { Minimum: bigint; Maximum: bigint }
type Evidence = { InputSha256: string; SourceBitcodeSha256: string; StartupBitcodeSha256: string }

let admit (input: BackEndInput) (context: BackEndContext) =
    try
        require ((TargetProfiles.windowsAmd64Console context).IsSome) "Windows source ABI requires the explicit Win32 AMD64 console platform"
        let revision = input.Catalog |> Option.map (fun catalog -> Alex.Correspondence.graph catalog.Scope)
                       |> Option.defaultWith (fun () -> invalidOp "Windows source ABI lacks its current source catalog")
        require (revision.Platform.Pointer = Ok 64 && revision.Platform.Register = Ok 64
                 && (revision.Emission.Boundary.Loading |> Option.exists (fun loading -> loading.Contract.Os = "windows" && loading.Contract.Runtime = "win32" && loading.Contract.Library = "kernel32")))
            "Windows source ABI disagrees with the current source platform"
        let startup = revision.Emission.Storage.Startup |> Option.defaultWith (fun () -> invalidOp "Windows source ABI lacks source-owned program initialization")
        match revision.Nodes[startup.EntryLambda].Kind with
        | SemanticKind.Lambda([(_, _, formal)], _, [], _, _) when revision.Emission.Callable.UnitNodes.Contains formal -> ()
        | _ -> invalidOp "Windows source ABI requires a no-argument unit entry; use let main ()"
        require (startup.Symbol = "main") "Windows source ABI requires the source-owned main startup"
        match input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
              |> List.choose (function FuncOp(FuncDef("main", parameters, results, _, _)) -> Some(parameters, results) | _ -> None) with
        | [([(_, TInt(IntWidth 32))], [TInt(IntWidth 64)])] -> ()
        | _ -> invalidOp "Windows source ABI requires a no-argument, register-width integer entry; use let main ()"
        let range = revision.Nodes.TryFind startup.OriginalBody |> Option.bind _.ValueRange
        match range with
        | Some(ValueRange.Bounded(minimum, maximum)) when minimum >= -2147483648I && maximum <= 2147483647I && minimum <= maximum ->
            Ok { Minimum = minimum; Maximum = maximum }
        | _ -> Error "Windows exit status requires a current source range wholly inside signed 32-bit values"
    with error -> Error("Windows source ABI: " + error.Message)

/// The source program's register-width result is narrowed only after the current
/// source range gate. Win32 receives the same 32-bit two's-complement status.
let startupLlvm = """target triple = "x86_64-pc-windows-msvc"
declare i64 @main(i32)
declare dllimport void @ExitProcess(i32) noreturn
define void @composer_entry() noreturn {
  %status = call i64 @main(i32 0)
  %exit = trunc i64 %status to i32
  call void @ExitProcess(i32 %exit)
  unreachable
}
"""

let observeWithHelpers (helpers: Set<string>) path =
    try
        let members = EnvironmentLLVM.LinkInputSet.members path |> need
                      |> Option.defaultWith (fun () -> invalidOp "Windows source link requires separate program and startup modules")
        require (members.Length = 2 && (members |> List.map fst |> List.distinct |> List.length) = 2) "Windows source link requires exactly two distinct modules"
        let lines = File.ReadAllLines path |> Array.toList
        require ((lines |> List.filter (fun line -> line.StartsWith("linker\t", StringComparison.Ordinal))) = ["linker\tlld-link"]) "Windows source requires the direct lld-link recipe"
        for argument in ["/machine:x64"; "/subsystem:console"; "/entry:composer_entry"; "/nodefaultlib"; "/out:{output}"] do
            require (List.contains ("argument\t" + argument) lines) ("Missing Windows link requirement: " + argument)
        let image = EnvironmentLLVM.observe path |> need
        require (image.DataLayout.Split('-') |> Array.contains "m:w") "Windows source linker inputs lack the Windows data layout"
        let single name = image.Functions |> List.filter (fun fn -> fn.Symbol = name) |> function
                          | [fn] -> fn | _ -> invalidOp ("Missing or ambiguous Windows ABI definition: " + name)
        let main = single "main"
        require ((main.Parameters |> List.map _.IntegerBits) = [Some 32] && main.Result.IntegerBits = Some 64 && main.CallingConvention = 0u && not main.Variadic) "Windows main linker-input signature differs"
        let startup = single "composer_entry"
        require (startup.Parameters.IsEmpty && startup.Result.Kind = 0 && startup.CallingConvention = 0u && not startup.Variadic && startup.Blocks = 1)
            "Windows startup linker-input signature differs"
        match startup.Instructions with
        | [call; narrow; exit; ending] ->
            require (call.Opcode = 45 && call.Callee = Some "main" && call.Operands = [EnvironmentLLVM.Integer(32, 0L)] && call.Bits = 64)
                "Windows startup does not call the current scalar entry"
            require (narrow.Opcode = 30 && narrow.Bits = 32 && narrow.Operands = [EnvironmentLLVM.Computed call.Index]) "Windows startup status conversion differs"
            require (exit.Opcode = 45 && exit.Callee = Some "ExitProcess" && exit.Operands = [EnvironmentLLVM.Computed narrow.Index]) "Windows startup exit operand differs"
            require (ending.Opcode = 7) "Windows startup must terminate after ExitProcess"
            for instruction, result in [call, "i64"; exit, "void"] do
                require (instruction.CallSignature |> Option.exists (fun signature ->
                    signature.CallingConvention = 0u && not signature.Variadic
                    && (signature.Parameters |> List.map _.Spelling) = ["i32"] && signature.Result.Spelling = result))
                    "Windows startup call ABI differs"
        | _ -> invalidOp "Windows startup has additional or missing instructions"
        let defined = image.Functions |> List.map _.Symbol |> Set.ofList
        require (Set.isSubset helpers defined) "Windows requirement helper is missing"
        for fn in image.Functions do
            if helpers.Contains fn.Symbol then
                require (fn.Parameters |> List.map _.IntegerBits = [Some 1] && fn.Result.Kind = 0 && fn.CallingConvention = 0u && not fn.Variadic)
                    "Windows requirement helper signature differs"
                let imports = fn.Instructions |> List.choose _.Callee |> List.filter (defined.Contains >> not) |> List.sort
                require (imports = ["ExitProcess";"GetStdHandle";"WriteFile"]) "Windows requirement helper imports differ"
                for instruction in fn.Instructions do
                    let expected =
                        match instruction.Callee with
                        | Some "ExitProcess" -> Some(["i32"],"void")
                        | Some "GetStdHandle" -> Some(["i32"],"ptr")
                        | Some "WriteFile" -> Some(["ptr";"ptr";"i32";"ptr";"ptr"],"i32")
                        | _ -> None
                    expected |> Option.iter (fun (parameters,result) ->
                        require (instruction.CallSignature |> Option.exists (fun signature ->
                            signature.CallingConvention = 0u && not signature.Variadic
                            && (signature.Parameters |> List.map _.Spelling) = parameters && signature.Result.Spelling = result))
                            "Windows requirement import ABI differs")
            for instruction in fn.Instructions do
                require (instruction.Opcode <> 5 && instruction.Opcode <> 67) "Windows scalar source profile contains an unsupported call form (invoke or callbr)"
                if instruction.Opcode = 45 then
                    require (instruction.Callee |> Option.exists (fun callee ->
                        defined.Contains callee || (fn.Symbol = "composer_entry" && callee = "ExitProcess")
                        || (helpers.Contains fn.Symbol && List.contains callee ["ExitProcess";"GetStdHandle";"WriteFile"])))
                        "Windows scalar source profile contains an unsupported foreign or indirect call"
        let program, runtime = members[0], members[1]
        let runtimeImage = EnvironmentLLVM.observe (fst runtime) |> need
        require (runtimeImage.Functions = [startup]) "Windows startup module contains additional code"
        Ok { InputSha256 = image.Sha256; SourceBitcodeSha256 = snd program; StartupBitcodeSha256 = snd runtime }
    with error -> Error("Windows ABI observation: " + error.Message)

let observe path = observeWithHelpers Set.empty path

let compileOwnedSource owner observer llvmPath output libraries options cpu storage pool immutable =
    try
        let runtimePath = Path.ChangeExtension(llvmPath, ".windows-startup.ll")
        File.WriteAllText(runtimePath, startupLlvm)
        let plans = WindowsStorage.plan storage |> need
        let inputs =
            [ Codegen.realizeBitcode owner llvmPath WindowsLink.target plans pool immutable |> need
              Codegen.realizeBitcode owner runtimePath WindowsLink.target [] None [] |> need ]
        Codegen.linkBitcode owner observer
            { Bitcode = inputs; Output = output; Target = WindowsLink.target; Mode = Core.Types.Dialects.Console
              Libraries = libraries; Options = options; Cpu = cpu; Cache = None
              InputSet = Path.ChangeExtension(llvmPath, ".windows-inputs"); StorageScript = Path.ChangeExtension(llvmPath, ".storage.ld") } storage
        |> Result.map ignore
    with error -> Error("Windows source link: " + error.Message)

let compileOwned owner observer llvmPath output libraries options cpu storage pool =
    compileOwnedSource owner observer llvmPath output libraries options cpu storage pool []

let compile owner observer llvmPath output libraries options cpu =
    compileOwned owner observer llvmPath output libraries options cpu [] None
