/// Bounded observation of the actual LLVM module supplied to the native linker.
/// Numeric instruction identities are local to a function; no source meaning is
/// recovered from names or LLVM text. Unsupported pointer computations stay visible.
module BackEnd.LLVM.EnvironmentLLVM

open System
open System.IO
open System.Runtime.InteropServices
open System.Security.Cryptography

type Operand =
    | Parameter of int
    | Global of string
    | Integer of bits: int * value: int64
    | Address of int64
    | Aggregate of Operand list
    | Insert of aggregate: Operand * value: Operand * indices: int list
    | Expression of opcode: int * operands: Operand list
    | Unknown
    | Computed of int

type Instruction = { Index: int; Opcode: int; Bits: int; Alignment: int; Operands: Operand list; Callee: string option; CallTarget: Operand option }
type Function = { Symbol: string; ParameterCount: int; Blocks: int; Instructions: Instruction list }
type Image = { Sha256: string; DataLayout: string; Functions: Function list; GlobalReferences: string list }

module private C =
    [<Literal>]
    let Library = "libLLVM.so"
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMContextCreate()
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern void LLVMContextDispose(nativeint context)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMCreateMemoryBufferWithContentsOfFile([<MarshalAs(UnmanagedType.LPUTF8Str)>] string path, nativeint& buffer, nativeint& error)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMParseBitcodeInContext2(nativeint context, nativeint buffer, nativeint& llvmModule)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern void LLVMDisposeMemoryBuffer(nativeint buffer)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern void LLVMDisposeModule(nativeint llvmModule)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern void LLVMDisposeMessage(nativeint message)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetDataLayoutStr(nativeint llvmModule)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstFunction(nativeint llvmModule)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetNextFunction(nativeint fn)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstGlobal(nativeint llvmModule)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetNextGlobal(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetInitializer(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstGlobalAlias(nativeint llvmModule)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstGlobalIFunc(nativeint llvmModule)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetValueName2(nativeint value, unativeint& length)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMCountParams(nativeint fn)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetParam(nativeint fn, uint32 index)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstBasicBlock(nativeint fn)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetNextBasicBlock(nativeint block)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstInstruction(nativeint block)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetNextInstruction(nativeint instruction)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMGetInstructionOpcode(nativeint instruction)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMGetConstOpcode(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMGetNumOperands(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetOperand(nativeint value, uint32 index)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIsAConstantInt(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int64 LLVMConstIntGetSExtValue(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMTypeOf(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMGetTypeKind(nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetIntTypeWidth(nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIsAGlobalValue(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIsAConstantStruct(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIsAConstantExpr(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIsAInsertValueInst(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetNumIndices(nativeint instruction)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetIndices(nativeint instruction)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetAlignment(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetNumArgOperands(nativeint call)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetCalledValue(nativeint call)

let private hash path = use stream = File.OpenRead path in SHA256.HashData stream |> Convert.ToHexString

let observe path : Result<Image, string> =
    try
        let before = hash path
        let context = C.LLVMContextCreate()
        if context = 0n then invalidOp "Cannot create LLVM observation context."
        let mutable buffer, llvmModule, error = 0n, 0n, 0n
        try
            if C.LLVMCreateMemoryBufferWithContentsOfFile(path, &buffer, &error) <> 0 then invalidOp (Marshal.PtrToStringUTF8 error)
            if C.LLVMParseBitcodeInContext2(context, buffer, &llvmModule) <> 0 then invalidOp "Cannot read the actual target bitcode."
            let layout = Marshal.PtrToStringUTF8(C.LLVMGetDataLayoutStr llvmModule)
            if String.IsNullOrWhiteSpace layout then invalidOp "Target bitcode lacks its actual data layout."
            let name value =
                let mutable length = 0un
                let pointer = C.LLVMGetValueName2(value, &length)
                if length > 65536un then invalidOp "LLVM name exceeds bounded observation."
                Marshal.PtrToStringUTF8(pointer, int length)
            let chain first next =
                Seq.unfold (fun value -> if value = 0n then None else Some(value, next value)) first |> Seq.toList
            let bits value =
                let ty = C.LLVMTypeOf value
                if C.LLVMGetTypeKind ty = 8 then int(C.LLVMGetIntTypeWidth ty) else 0
            if C.LLVMGetFirstGlobalAlias llvmModule <> 0n || C.LLVMGetFirstGlobalIFunc llvmModule <> 0n then
                invalidOp "Global aliases and indirect-function exports require separate environment correspondence."
            let rec globalReferences depth value =
                if value = 0n then []
                elif depth > 32 then invalidOp "Global initializer exceeds bounded operand observation."
                elif C.LLVMIsAGlobalValue value <> 0n then [name value]
                else [for index in 0 .. C.LLVMGetNumOperands value - 1 do yield! globalReferences (depth + 1) (C.LLVMGetOperand(value, uint32 index))]
            let references = chain (C.LLVMGetFirstGlobal llvmModule) C.LLVMGetNextGlobal |> List.collect (fun value -> globalReferences 0 (C.LLVMGetInitializer value))
            let functions = chain (C.LLVMGetFirstFunction llvmModule) C.LLVMGetNextFunction |> List.choose (fun fn ->
                let blocks = chain (C.LLVMGetFirstBasicBlock fn) C.LLVMGetNextBasicBlock
                if blocks.IsEmpty then None else
                let instructions = blocks |> List.collect (fun block -> chain (C.LLVMGetFirstInstruction block) C.LLVMGetNextInstruction)
                if instructions.Length > 100000 then invalidOp "Function exceeds bounded instruction observation."
                let instructionIds = instructions |> List.mapi (fun index value -> value, index) |> Map.ofList
                let parameters = [0 .. int(C.LLVMCountParams fn) - 1] |> List.map (fun index -> C.LLVMGetParam(fn, uint32 index), index) |> Map.ofList
                let rec operand depth value =
                    if depth > 32 then invalidOp "LLVM aggregate exceeds bounded operand observation."
                    let at index = operand (depth + 1) (C.LLVMGetOperand(value, uint32 index))
                    match parameters.TryFind value with
                    | Some index -> Parameter index
                    | None when C.LLVMIsAConstantInt value <> 0n ->
                        let width = bits value
                        if width > 64 then Unknown else Integer(width, C.LLVMConstIntGetSExtValue value)
                    | None when C.LLVMIsAGlobalValue value <> 0n -> Global(name value)
                    | None when C.LLVMIsAConstantStruct value <> 0n -> Aggregate [for i in 0 .. C.LLVMGetNumOperands value - 1 -> at i]
                    | None when C.LLVMIsAConstantExpr value <> 0n && C.LLVMGetConstOpcode value = 40 ->
                        match at 0 with Integer(_, address) -> Address address | _ -> Unknown
                    | None when C.LLVMIsAConstantExpr value <> 0n ->
                        Expression(C.LLVMGetConstOpcode value, [for i in 0 .. C.LLVMGetNumOperands value - 1 -> at i])
                    | None when C.LLVMIsAInsertValueInst value <> 0n ->
                        let count = int(C.LLVMGetNumIndices value)
                        let indices = C.LLVMGetIndices value
                        Insert(at 0, at 1, [for index in 0 .. count - 1 -> Marshal.ReadInt32(indices, index * 4)])
                    | None -> instructionIds.TryFind value |> Option.map Computed |> Option.defaultValue Unknown
                let rows = instructions |> List.mapi (fun index instruction ->
                    let opcode = C.LLVMGetInstructionOpcode instruction
                    let count = if opcode = 45 then int(C.LLVMGetNumArgOperands instruction) else C.LLVMGetNumOperands instruction
                    let operands = [for i in 0 .. count - 1 -> operand 0 (C.LLVMGetOperand(instruction, uint32 i))]
                    { Index = index; Opcode = opcode; Bits = (if opcode = 28 then bits (C.LLVMGetOperand(instruction, 0u)) else bits instruction)
                      Alignment = (if opcode = 27 || opcode = 28 then int(C.LLVMGetAlignment instruction) else 0)
                      Operands = operands; Callee = if opcode = 45 then Some(name (C.LLVMGetCalledValue instruction)) else None
                      CallTarget = if opcode = 45 then Some(operand 0 (C.LLVMGetCalledValue instruction)) else None })
                Some { Symbol = name fn; ParameterCount = parameters.Count; Blocks = blocks.Length; Instructions = rows })
            if hash path <> before then invalidOp "Bitcode changed during observation."
            Ok { Sha256 = before; DataLayout = layout; Functions = functions; GlobalReferences = references }
        finally
            if error <> 0n then C.LLVMDisposeMessage error
            if llvmModule <> 0n then C.LLVMDisposeModule llvmModule
            if buffer <> 0n then C.LLVMDisposeMemoryBuffer buffer
            C.LLVMContextDispose context
    with error -> Error("Environment LLVM observation: " + error.Message)

/// Read aggregate operands already present in LLVM, including nested descriptor
/// insertion. No absent field receives a value or a default.
let private startsWith prefix values = List.length prefix <= List.length values && List.take (List.length prefix) values = prefix

let rec field indices value =
    match indices, value with
    | [], _ -> Some value
    | index :: tail, Aggregate fields -> List.tryItem index fields |> Option.bind (field tail)
    | _, Insert(_, replacement, path) when startsWith path indices -> field (List.skip path.Length indices) replacement
    | _, Insert(previous, _, path) when not (startsWith indices path) -> field indices previous
    | _ -> None
