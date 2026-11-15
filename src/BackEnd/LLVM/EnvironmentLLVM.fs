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
    | Extract of aggregate: Operand * indices: int list
    | Expression of opcode: int * operands: Operand list
    | NullPointer
    | Unknown
    | Computed of int

/// Native type observations, not inferred storage layouts. Spelling retains
/// types outside the scalar subset without assigning them a convenient width.
type MemoryType = { Kind: int; IntegerBits: int option; Spelling: string }
type CallSignature = { Parameters: MemoryType list; Result: MemoryType; CallingConvention: uint32; Variadic: bool }
type StructureLayout = { Type: MemoryType; Bytes: uint64; Alignment: uint32; Offsets: uint64 list; Elements: MemoryType list }
type PhiIncoming = { Value: Operand; Predecessor: int }
type Instruction = {
    Index: int; Block: int; Opcode: int; Bits: int; Alignment: int
    Operands: Operand list; Callee: string option; CallTarget: Operand option
    BranchCondition: Operand option; PhiIncoming: PhiIncoming list
    MemoryType: MemoryType option; AddressSpace: uint32 option; InBounds: bool option
    Comparison: int option; CallSignature: CallSignature option
}
// This inventory does not certify execution. BranchCondition is specific to
// br; InBounds is not a complete GEP flag inventory. AddressSpace describes
// scalar alloca/GEP results only, and None never means address space zero.
/// IDs are function-local ordinals. Successor order comes from LLVM's
/// terminator API; conditional branches retain true then false destinations.
type Block = { Index: int; Instructions: int list; Terminator: int; Successors: int list }
type Function = {
    Symbol: string; ParameterCount: int; Blocks: int; Instructions: Instruction list; ControlFlow: Block list
    Parameters: MemoryType list; Result: MemoryType; CallingConvention: uint32; Variadic: bool
}
type ByteGlobal = { Symbol: string; Bytes: byte list; Alignment: int; Constant: bool }
/// Actual pointer-valued global storage; neither functionhood nor residence is inferred.
type PointerGlobal = {
    Symbol: string; Alignment: int; Constant: bool; AddressSpace: uint32
    NullInitializer: bool; Linkage: int; Visibility: int; Type: MemoryType
}
type Image = {
    Sha256: string; DataLayout: string; Functions: Function list
    GlobalReferences: string list; ByteGlobals: ByteGlobal list; PointerGlobals: PointerGlobal list
    StructureLayouts: StructureLayout list
    /// Explicit backend carrier queries against this module's actual data
    /// layout, distinct from aggregate types still present in its instructions.
    RequestedResourceLayouts: StructureLayout list
}

module private C =
    [<Literal>]
    let Library = Composer.Hosting.NativeLibraries.Llvm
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
    extern nativeint LLVMGlobalGetValueType(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMIsNull(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMGetLinkage(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMGetVisibility(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMIsGlobalConstant(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIsAConstantDataSequential(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetAsString(nativeint value, unativeint& length)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint64 LLVMGetArrayLength2(nativeint valueType)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMGetICmpPredicate(nativeint instruction)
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
    extern nativeint LLVMGetReturnType(nativeint functionType)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetFunctionCallConv(nativeint fn)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMIsFunctionVarArg(nativeint functionType)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstBasicBlock(nativeint fn)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetNextBasicBlock(nativeint block)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetBasicBlockTerminator(nativeint block)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetNumSuccessors(nativeint terminator)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetSuccessor(nativeint terminator, uint32 index)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMIsConditional(nativeint branch)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetCondition(nativeint branch)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMCountIncoming(nativeint phi)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetIncomingValue(nativeint phi, uint32 index)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetIncomingBlock(nativeint phi, uint32 index)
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
    extern nativeint LLVMGetElementType(nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetIntTypeWidth(nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMPrintTypeToString(nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetPointerAddressSpace(nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetAllocatedType(nativeint instruction)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetGEPSourceElementType(nativeint instruction)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMIsInBounds(nativeint instruction)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIsAGlobalValue(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern int LLVMIsDeclaration(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIsAConstantStruct(nativeint value)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetAggregateElement(nativeint value, uint32 index)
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
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetCalledFunctionType(nativeint call)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMGetInstructionCallConv(nativeint call)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMCountParamTypes(nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern void LLVMGetParamTypes(nativeint ty, [<Out>] nativeint[] types)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMGetModuleDataLayout(nativeint llvmModule)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint64 LLVMABISizeOfType(nativeint layout, nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMABIAlignmentOfType(nativeint layout, nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint32 LLVMCountStructElementTypes(nativeint ty)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern void LLVMGetStructElementTypes(nativeint ty, [<Out>] nativeint[] elements)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern uint64 LLVMOffsetOfElement(nativeint layout, nativeint ty, uint32 ordinal)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMIntTypeInContext(nativeint context, uint32 bits)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMPointerTypeInContext(nativeint context, uint32 addressSpace)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMArrayType2(nativeint element, uint64 count)
    [<DllImport(Library, CallingConvention=CallingConvention.Cdecl)>]
    extern nativeint LLVMStructTypeInContext(nativeint context, [<In>] nativeint[] elements, uint32 count, int packed)


let private hash path = use stream = File.OpenRead path in SHA256.HashData stream |> Convert.ToHexString

/// The exact input of one multi-region LLD link: the ordered region bitcode
/// with digests, and the linker recipe that consumes them. There is no merged
/// module (ledger COMBINED-MODULE-TOOL); observation reads every member, and the
/// statement's own SHA-256 is the observed identity a proof receipt names.
module LinkInputSet =
    let header = "fidelity-lld-input-set-v1"

    let private field (value: string) =
        if value.IndexOfAny [| '\t'; '\n'; '\r' |] >= 0 then invalidOp ("Link input set field contains a separator: " + value)
        value

    let write (path: string) (linker: string) (arguments: string list) (bitcode: string list) =
        if List.length bitcode < 2 then invalidOp "A link input set states two or more region bitcode modules."
        let members = bitcode |> List.map Path.GetFullPath
        if List.distinct members <> members then invalidOp "Region bitcode appears more than once in one link."
        let lines =
            [ yield header
              yield "linker\t" + field linker
              for argument in arguments -> "argument\t" + field argument
              for item in members -> "bitcode\t" + hash item + "\t" + field item ]
        File.WriteAllText(path, String.concat "\n" lines + "\n")

    /// None for an ordinary bitcode file; the members for a stated set.
    let members (path: string) : Result<(string * string) list option, string> =
        try
            let prefix = Text.Encoding.UTF8.GetBytes(header + "\n")
            let leading =
                use stream = File.OpenRead path
                let buffer = Array.zeroCreate<byte> prefix.Length
                buffer[0 .. stream.Read(buffer, 0, buffer.Length) - 1]
            if leading <> prefix then Ok None
            else
                let rows =
                    File.ReadAllText(path).Split('\n', StringSplitOptions.RemoveEmptyEntries)
                    |> Array.skip 1 |> Array.toList |> List.map (fun line -> line.Split('\t') |> Array.toList)
                if rows |> List.exists (function ["linker"; _] | ["argument"; _] | ["bitcode"; _; _] -> false | _ -> true) then
                    invalidOp "Malformed link input set row."
                let members = rows |> List.choose (function ["bitcode"; digest; item] -> Some(item, digest) | _ -> None)
                if members.Length < 2 then invalidOp "A link input set states fewer than two region bitcode modules."
                Ok(Some members)
        with error -> Error("Link input set: " + error.Message)

let private observeModule (requested: Lowering.ResourceCarrier list) path : Result<Image * Set<string>, string> =
    match Composer.Hosting.NativeLibraries.registerLlvm typeof<Image>.Assembly with
    | Error reason -> Error("Environment LLVM observation: " + reason)
    | Ok () ->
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
            let memoryType ty =
                let kind = C.LLVMGetTypeKind ty
                let printed = C.LLVMPrintTypeToString ty
                if printed = 0n then invalidOp "Cannot observe LLVM memory element type."
                try
                    let spelling = Marshal.PtrToStringUTF8 printed
                    if spelling.Length > 65536 then invalidOp "LLVM memory element type exceeds bounded observation."
                    { Kind = kind; IntegerBits = if kind = 8 then Some(int(C.LLVMGetIntTypeWidth ty)) else None
                      Spelling = spelling }
                finally C.LLVMDisposeMessage printed
            if C.LLVMGetFirstGlobalAlias llvmModule <> 0n || C.LLVMGetFirstGlobalIFunc llvmModule <> 0n then
                invalidOp "Global aliases and indirect-function exports require separate environment correspondence."
            let rec globalReferences depth value =
                if value = 0n then []
                elif depth > 32 then invalidOp "Global initializer exceeds bounded operand observation."
                elif C.LLVMIsAGlobalValue value <> 0n then [name value]
                else [for index in 0 .. C.LLVMGetNumOperands value - 1 do yield! globalReferences (depth + 1) (C.LLVMGetOperand(value, uint32 index))]
            // llvm.used and llvm.compiler.used are linker retention directives in
            // llvm.metadata; they never place an address in program storage.
            let retention value = let symbol = name value in symbol = "llvm.used" || symbol = "llvm.compiler.used"
            let references =
                chain (C.LLVMGetFirstGlobal llvmModule) C.LLVMGetNextGlobal
                |> List.filter (retention >> not)
                |> List.collect (fun value -> globalReferences 0 (C.LLVMGetInitializer value))
            let byteGlobals = chain (C.LLVMGetFirstGlobal llvmModule) C.LLVMGetNextGlobal |> List.choose (fun value ->
                let initializer = C.LLVMGetInitializer value
                if initializer = 0n then None else
                let initializerType = C.LLVMTypeOf initializer
                if C.LLVMGetTypeKind initializerType <> 11 then None else
                let element = C.LLVMGetElementType initializerType
                if C.LLVMGetTypeKind element <> 8 || C.LLVMGetIntTypeWidth element <> 8u then None else
                let bytes =
                    if C.LLVMIsAConstantDataSequential initializer <> 0n then
                        let mutable length = 0un
                        let data = C.LLVMGetAsString(initializer, &length)
                        if data = 0n then None else
                        if length > 1048576un then invalidOp "LLVM byte initializer exceeds bounded observation."
                        let bytes = Array.zeroCreate<byte> (int length)
                        Marshal.Copy(data, bytes, 0, bytes.Length)
                        Some(List.ofArray bytes)
                    elif C.LLVMIsNull initializer <> 0 && C.LLVMIsGlobalConstant value <> 0 then
                        // LLVM canonicalizes an actual all-zero constant array
                        // as ConstantAggregateZero rather than a byte string.
                        let length = C.LLVMGetArrayLength2 initializerType
                        if length > 1048576UL then invalidOp "LLVM byte initializer exceeds bounded observation."
                        Some(List.replicate (int length) 0uy)
                    else None
                bytes |> Option.map(fun bytes ->
                    { Symbol = name value; Bytes = bytes; Alignment = int(C.LLVMGetAlignment value)
                      Constant = C.LLVMIsGlobalConstant value <> 0 }))
            let pointerGlobals = chain (C.LLVMGetFirstGlobal llvmModule) C.LLVMGetNextGlobal |> List.choose (fun value ->
                let ty = C.LLVMGlobalGetValueType value
                if C.LLVMGetTypeKind ty <> 12 then None else
                let initializer = C.LLVMGetInitializer value
                Some { Symbol = name value; Alignment = int(C.LLVMGetAlignment value)
                       Constant = C.LLVMIsGlobalConstant value <> 0
                       AddressSpace = C.LLVMGetPointerAddressSpace(C.LLVMTypeOf value)
                       NullInitializer = initializer <> 0n && C.LLVMIsNull initializer <> 0
                       Linkage = C.LLVMGetLinkage value; Visibility = C.LLVMGetVisibility value
                       Type = memoryType ty })
            let readStructure ty =
                if C.LLVMGetTypeKind ty <> 10 then None else
                    let count = int(C.LLVMCountStructElementTypes ty)
                    if count > 1024 then invalidOp "LLVM structure exceeds bounded layout observation."
                    let elements = Array.zeroCreate<nativeint> count
                    C.LLVMGetStructElementTypes(ty, elements)
                    // Only the finite scalar/pointer/byte-padding carrier is
                    // queried here; opaque or scalable foreign types receive no
                    // invented fixed layout and remain outside this inventory.
                    let fixedElement element =
                        match C.LLVMGetTypeKind element with
                        | 8 | 12 -> true
                        | 11 ->
                            let item = C.LLVMGetElementType element
                            C.LLVMGetTypeKind item = 8 && C.LLVMGetIntTypeWidth item = 8u
                        | _ -> false
                    if count > 0 && (elements |> Array.forall fixedElement) then
                        let data = C.LLVMGetModuleDataLayout llvmModule
                        Some { Type = memoryType ty; Bytes = C.LLVMABISizeOfType(data, ty)
                               Alignment = C.LLVMABIAlignmentOfType(data, ty)
                               Offsets = [for ordinal in 0 .. count - 1 -> C.LLVMOffsetOfElement(data, ty, uint32 ordinal)]
                               Elements = elements |> Array.map memoryType |> Array.toList }
                    else None
            let requestedLayouts = requested |> List.map (fun carrier ->
                let fields = carrier.Fields |> List.map (function
                    | Lowering.ResourceField.Tag bits -> C.LLVMIntTypeInContext(context, uint32 bits)
                    | Lowering.ResourceField.BytePadding bytes -> C.LLVMArrayType2(C.LLVMIntTypeInContext(context, 8u), uint64 bytes)
                    | Lowering.ResourceField.OpaquePointer -> C.LLVMPointerTypeInContext(context, 0u)) |> List.toArray
                let ty = C.LLVMStructTypeInContext(context, fields, uint32 fields.Length, 0)
                readStructure ty |> Option.defaultWith (fun () -> invalidOp "Cannot query the exact selected-backend resource carrier."))
            let structureLayouts = ResizeArray<StructureLayout>()
            let observeStructure ty =
                readStructure ty |> Option.iter (fun row -> if not (structureLayouts.Contains row) then structureLayouts.Add row)
            let functions = chain (C.LLVMGetFirstFunction llvmModule) C.LLVMGetNextFunction |> List.choose (fun fn ->
                let blocks = chain (C.LLVMGetFirstBasicBlock fn) C.LLVMGetNextBasicBlock
                if blocks.IsEmpty then None else
                let blockIds = blocks |> List.mapi (fun index block -> block, index) |> Map.ofList
                let blockId block = blockIds.TryFind block |> Option.defaultWith (fun () -> invalidOp "LLVM control edge leaves its observed function.")
                let blockInstructions = blocks |> List.map (fun block -> chain (C.LLVMGetFirstInstruction block) C.LLVMGetNextInstruction)
                let instructions = List.concat blockInstructions
                if instructions.Length > 100000 then invalidOp "Function exceeds bounded instruction observation."
                let instructionIds = instructions |> List.mapi (fun index value -> value, index) |> Map.ofList
                let instructionBlocks = blockInstructions |> List.mapi (fun block values -> values |> List.map (fun value -> value, block)) |> List.concat |> Map.ofList
                let controlFlow = blocks |> List.mapi (fun index block ->
                    let terminator = C.LLVMGetBasicBlockTerminator block
                    if terminator = 0n then invalidOp "Observed LLVM block has no terminator."
                    { Index = index; Instructions = blockInstructions[index] |> List.map (fun value -> instructionIds[value])
                      Terminator = instructionIds[terminator]
                      Successors = [for ordinal in 0 .. int(C.LLVMGetNumSuccessors terminator) - 1 -> blockId (C.LLVMGetSuccessor(terminator, uint32 ordinal))] })
                let parameters = [0 .. int(C.LLVMCountParams fn) - 1] |> List.map (fun index -> C.LLVMGetParam(fn, uint32 index), index) |> Map.ofList
                let rec operand depth value =
                    if depth > 32 then invalidOp "LLVM aggregate exceeds bounded operand observation."
                    let at index = operand (depth + 1) (C.LLVMGetOperand(value, uint32 index))
                    match parameters.TryFind value with
                    | Some index -> Parameter index
                    | None when C.LLVMIsAConstantInt value <> 0n ->
                        let width = bits value
                        if width > 64 then Unknown else Integer(width, C.LLVMConstIntGetSExtValue value)
                    | None when C.LLVMGetTypeKind(C.LLVMTypeOf value) = 12 && C.LLVMIsNull value <> 0 -> NullPointer
                    | None when C.LLVMIsAGlobalValue value <> 0n -> Global(name value)
                    | None when C.LLVMIsAConstantStruct value <> 0n -> Aggregate [for i in 0 .. C.LLVMGetNumOperands value - 1 -> at i]
                    | None when C.LLVMGetTypeKind(C.LLVMTypeOf value)=11 && not(instructionIds.ContainsKey value) ->
                        let count=C.LLVMGetArrayLength2(C.LLVMTypeOf value)
                        if count>1024UL then invalidOp "LLVM constant array exceeds bounded operand observation."
                        Aggregate [
                            for index in 0 .. int count-1 do
                                let element=C.LLVMGetAggregateElement(value,uint32 index)
                                yield if element=0n then Unknown else operand (depth+1) element
                        ]
                    | None when C.LLVMIsAConstantExpr value <> 0n && C.LLVMGetConstOpcode value = 40 ->
                        match at 0 with Integer(_, address) -> Address address | _ -> Unknown
                    | None when C.LLVMIsAConstantExpr value <> 0n ->
                        Expression(C.LLVMGetConstOpcode value, [for i in 0 .. C.LLVMGetNumOperands value - 1 -> at i])
                    | None when instructionIds.ContainsKey value && C.LLVMGetInstructionOpcode value = 53 ->
                        let count = int(C.LLVMGetNumIndices value)
                        let indices = C.LLVMGetIndices value
                        Extract(at 0, [for index in 0 .. count - 1 -> Marshal.ReadInt32(indices, index * 4)])
                    | None when C.LLVMIsAInsertValueInst value <> 0n ->
                        let count = int(C.LLVMGetNumIndices value)
                        let indices = C.LLVMGetIndices value
                        Insert(at 0, at 1, [for index in 0 .. count - 1 -> Marshal.ReadInt32(indices, index * 4)])
                    | None -> instructionIds.TryFind value |> Option.map Computed |> Option.defaultValue Unknown
                let rows = instructions |> List.mapi (fun index instruction ->
                    let rawOpcode = C.LLVMGetInstructionOpcode instruction
                    // LLVM 23 splits the former branch opcode into unconditional
                    // and conditional variants. Keep the observer's existing
                    // branch kind stable for all correspondence consumers.
                    let opcode = if rawOpcode = 70 || rawOpcode = 71 then 2 else rawOpcode
                    observeStructure (C.LLVMTypeOf instruction)
                    let signature =
                        if opcode <> 45 then None else
                        let ty = C.LLVMGetCalledFunctionType instruction
                        let parameterTypes = Array.zeroCreate<nativeint> (int(C.LLVMCountParamTypes ty))
                        C.LLVMGetParamTypes(ty, parameterTypes)
                        Some { Parameters = parameterTypes |> Array.map memoryType |> Array.toList
                               Result = memoryType(C.LLVMGetReturnType ty)
                               CallingConvention = C.LLVMGetInstructionCallConv instruction
                               Variadic = C.LLVMIsFunctionVarArg ty <> 0 }
                    let count = if opcode = 45 then int(C.LLVMGetNumArgOperands instruction) else C.LLVMGetNumOperands instruction
                    let operands = [for i in 0 .. count - 1 -> operand 0 (C.LLVMGetOperand(instruction, uint32 i))]
                    { Index = index; Block = instructionBlocks[instruction]; Opcode = opcode; Bits = (if opcode = 28 then bits (C.LLVMGetOperand(instruction, 0u)) else bits instruction)
                      Alignment = (if opcode = 26 || opcode = 27 || opcode = 28 then int(C.LLVMGetAlignment instruction) else 0)
                      Operands = operands; Callee = if opcode = 45 then Some(name (C.LLVMGetCalledValue instruction)) else None
                      CallTarget = if opcode = 45 then Some(operand 0 (C.LLVMGetCalledValue instruction)) else None
                      BranchCondition = if rawOpcode = 71 || (rawOpcode = 2 && C.LLVMIsConditional instruction <> 0) then Some(operand 0 (C.LLVMGetCondition instruction)) else None
                      PhiIncoming = if opcode = 44 then
                                        [for ordinal in 0 .. int(C.LLVMCountIncoming instruction) - 1 ->
                                            { Value = operand 0 (C.LLVMGetIncomingValue(instruction, uint32 ordinal))
                                              Predecessor = blockId (C.LLVMGetIncomingBlock(instruction, uint32 ordinal)) }]
                                    else []
                      MemoryType = if opcode = 26 then Some(memoryType (C.LLVMGetAllocatedType instruction))
                                   elif opcode = 27 then Some(memoryType (C.LLVMTypeOf instruction))
                                   elif opcode = 28 then Some(memoryType (C.LLVMTypeOf(C.LLVMGetOperand(instruction, 0u))))
                                   elif opcode = 29 then Some(memoryType (C.LLVMGetGEPSourceElementType instruction)) else None
                      AddressSpace = if (opcode = 26 || opcode = 29) && C.LLVMGetTypeKind(C.LLVMTypeOf instruction) = 12 then
                                         Some(C.LLVMGetPointerAddressSpace(C.LLVMTypeOf instruction))
                                     else None
                      InBounds = if opcode = 29 then Some(C.LLVMIsInBounds instruction <> 0) else None
                      Comparison = if opcode = 42 then Some(C.LLVMGetICmpPredicate instruction) else None
                      CallSignature = signature })
                let signature = C.LLVMGlobalGetValueType fn
                Some { Symbol = name fn; ParameterCount = parameters.Count; Blocks = blocks.Length; Instructions = rows; ControlFlow = controlFlow
                       Parameters = [for ordinal in 0 .. parameters.Count - 1 -> memoryType(C.LLVMTypeOf(C.LLVMGetParam(fn, uint32 ordinal)))]
                       Result = memoryType(C.LLVMGetReturnType signature)
                       CallingConvention = C.LLVMGetFunctionCallConv fn; Variadic = C.LLVMIsFunctionVarArg signature <> 0 })
            let declared =
                chain (C.LLVMGetFirstGlobal llvmModule) C.LLVMGetNextGlobal
                |> List.filter (fun value -> C.LLVMIsDeclaration value <> 0) |> List.map name |> Set.ofList
            if hash path <> before then invalidOp "Bitcode changed during observation."
            Ok({ Sha256 = before; DataLayout = layout; Functions = functions; GlobalReferences = references
                 ByteGlobals = byteGlobals; PointerGlobals = pointerGlobals; StructureLayouts = List.ofSeq structureLayouts
                 RequestedResourceLayouts = requestedLayouts }, declared)
        finally
            if error <> 0n then C.LLVMDisposeMessage error
            if llvmModule <> 0n then C.LLVMDisposeModule llvmModule
            if buffer <> 0n then C.LLVMDisposeMemoryBuffer buffer
            C.LLVMContextDispose context
    with error -> Error("Environment LLVM observation: " + error.Message)

/// The union of a stated region set as LLD receives it. Every definition has
/// exactly one owning region; a name defined twice (including local names that
/// a merge would have renamed) is ambiguous and refused, never chosen.
let private union identity (modules: (Image * Set<string>) list) =
    let images = List.map fst modules
    let layout = images.Head.DataLayout
    if images |> List.exists (fun image -> image.DataLayout <> layout) then invalidOp "Region bitcode modules disagree on the target data layout."
    let unique what (symbols: string list) =
        symbols |> List.countBy id |> List.tryFind (snd >> (<) 1)
        |> Option.iter (fun (symbol, _) -> invalidOp (sprintf "Region bitcode set defines %s '%s' more than once." what symbol))
    let functions = images |> List.collect _.Functions
    unique "function" (functions |> List.map _.Symbol)
    let bytes = images |> List.collect _.ByteGlobals
    unique "byte global" (bytes |> List.map _.Symbol)
    let definitions, declarations =
        modules |> List.collect (fun (image, declared) -> image.PointerGlobals |> List.map (fun row -> declared.Contains row.Symbol, row))
        |> List.partition (fst >> not)
    let definitions = List.map snd definitions
    unique "pointer global" (definitions |> List.map _.Symbol)
    let defined = definitions |> List.map _.Symbol |> Set.ofList
    let external =
        declarations |> List.map snd |> List.filter (fun row -> not (defined.Contains row.Symbol)) |> List.distinct
    unique "external pointer declaration" (external |> List.map _.Symbol)
    { Sha256 = identity; DataLayout = layout; Functions = functions
      GlobalReferences = images |> List.collect _.GlobalReferences
      ByteGlobals = bytes; PointerGlobals = definitions @ external
      StructureLayouts = images |> List.collect _.StructureLayouts |> List.distinct
      RequestedResourceLayouts = images.Head.RequestedResourceLayouts }

let internal observeResourceCarriers (requested: Lowering.ResourceCarrier list) path : Result<Image, string> =
    match LinkInputSet.members path with
    | Error reason -> Error("Environment LLVM observation: " + reason)
    | Ok None -> observeModule requested path |> Result.map fst
    | Ok(Some members) ->
        try
            let identity = hash path
            let current () =
                members |> List.iter (fun (item, digest) ->
                    if not (File.Exists item) || hash item <> digest then invalidOp ("Stated region bitcode is missing or changed: " + item))
            current ()
            let modules = members |> List.map (fun (item, _) -> observeModule requested item |> Result.defaultWith invalidOp)
            current ()
            if hash path <> identity then invalidOp "Link input set changed during observation."
            Ok(union identity modules)
        with error -> Error("Environment LLVM observation: " + error.Message)

let observe path = observeResourceCarriers [] path

/// Read aggregate operands already present in LLVM, including nested descriptor
/// insertion. No absent field receives a value or a default.
let private startsWith prefix values = List.length prefix <= List.length values && List.take (List.length prefix) values = prefix

let rec field indices value =
    match indices, value with
    | [], _ -> Some value
    | _, Extract(aggregate, path) -> field (path @ indices) aggregate
    | index :: tail, Aggregate fields -> List.tryItem index fields |> Option.bind (field tail)
    | _, Insert(_, replacement, path) when startsWith path indices -> field (List.skip path.Length indices) replacement
    | _, Insert(previous, _, path) when not (startsWith indices path) -> field indices previous
    | _ -> None
