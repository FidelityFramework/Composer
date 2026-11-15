/// Linux ELF commitment of source-owned writable program objects. Source and
/// Alex supply identities/layout/spaces; this backend owns sections and target
/// ABI correspondence. Capacity is checked against actual linked regions.
module BackEnd.LLVM.StorageCommitment

open System
open System.IO
open System.Runtime.InteropServices
open System.Text
open BAREWire.Platform
open Fidelity.PSG
module J = Core.JsonEncoding

type RealizationError = string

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

let private chooseList (f: 'T -> Result<'U option, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f head with
            | Ok (Some value) -> loop (value :: acc) tail
            | Ok None -> loop acc tail
            | Error err -> Error err
    loop [] items

let private chooseArray (f: 'T -> Result<'U option, 'E>) (items: 'T array) : Result<'U array, 'E> =
    let acc = ResizeArray<'U>()
    let mutable index = 0
    let mutable err = None
    while index < items.Length && err.IsNone do
        match f items[index] with
        | Ok (Some value) ->
            acc.Add value
            index <- index + 1
        | Ok None ->
            index <- index + 1
        | Error e ->
            err <- Some e
    match err with
    | Some e -> Error e
    | None -> Ok (acc.ToArray())

/// Persist the existing target commitment schema with exact address/extent
/// numbers. JSON does not choose a floating-point representation for them.
let encodeCommitment (value: WritableCommitment) =
    let object (value: WritableObject) =
        J.object [ "Name", J.text value.Name; "Address", J.int64 value.Address; "Length", J.int64 value.Length ]
    J.object [ "Space", J.text value.Space; "Section", J.text value.Section; "Address", J.int64 value.Address
               "UsedSize", J.int64 value.UsedSize; "AllocationSize", J.int64 value.AllocationSize
               "Objects", J.array object value.Objects ]

type RegionPlan = {
    Section: string
    Reservation: WritableReservation
    Globals: (string * ProgramStorageEntry) list
}

let plan (triple: string) (globals: (string * ProgramStorageEntry) list) : Result<RegionPlan list, RealizationError> =
    result {
        if isNull triple then
            return! Error "Writable storage requires an explicit section correspondence for the selected backend target"
        let target = triple.Split('-')
        if not globals.IsEmpty && (target.Length < 3 || target[2] <> "linux") then
            return! Error "Writable storage requires an explicit section correspondence for the selected backend target"
        if globals |> List.map fst |> List.distinct |> List.length <> globals.Length then
            return! Error "Writable symbols are not unique"
        if globals |> List.map (snd >> _.Identity) |> List.distinct |> List.length <> globals.Length then
            return! Error "Writable source identities are not unique"
        let! plans =
            globals
            |> List.groupBy (fun (_, entry) -> entry.SpaceNode)
            |> mapList (fun (_, members) ->
                result {
                    let space = (snd members.Head).Space
                    if members |> List.exists (fun (_, entry) -> entry.Space <> space) then
                        return! Error "One source space has contradictory declarations"
                    // This is the Linux ELF profile's normative correspondence. SRAM
                    // and other target spaces require their own backend realization.
                    let! section =
                        if space.Kind = MemoryKind.Data then Ok ".data"
                        elif space.Kind = MemoryKind.Bss then Ok ".bss"
                        else Error (sprintf "Linux ELF has no admitted program-storage section for declared kind '%s'" space.Kind)
                    let requests =
                        members
                        |> List.map (fun (symbol, entry) ->
                            ({ Name = symbol; Length = int64 entry.Bytes; Alignment = entry.Alignment }: StorageRequest))
                        |> List.toArray
                    match WritableStorage.reserve space requests with
                    | Error findings ->
                        let detail = findings |> Array.map (fun f -> sprintf "%s (%s): %s" f.Subject f.Kind f.Message) |> String.concat "; "
                        return! Error (sprintf "Writable reservation failed: %s" detail)
                    | Ok reservation ->
                        return { Section = section; Reservation = reservation; Globals = members }
                })
        if plans |> List.map _.Section |> List.distinct |> List.length <> plans.Length then
            return! Error "Distinct declared spaces cannot share one ELF section without an explicit joint ownership contract"
        return plans
    }
    |> Result.mapError (fun msg -> "Writable target mapping failed: " + msg)

module private LLVM =
    [<Literal>]
    let Library = Composer.Hosting.NativeLibraries.Llvm
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMContextCreate()
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMContextDispose(nativeint context)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern int LLVMCreateMemoryBufferWithContentsOfFile([<MarshalAs(UnmanagedType.LPUTF8Str)>] string path, nativeint& buffer, nativeint& error)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMDisposeMemoryBuffer(nativeint buffer)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMDisposeMessage(nativeint message)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern int LLVMParseBitcodeInContext2(nativeint context, nativeint buffer, nativeint& llvmModule)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMDisposeModule(nativeint llvmModule)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMGetDataLayoutStr(nativeint llvmModule)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMCreateTargetData([<MarshalAs(UnmanagedType.LPUTF8Str)>] string dataLayout)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMDisposeTargetData(nativeint targetData)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMGetNamedGlobal(nativeint llvmModule, [<MarshalAs(UnmanagedType.LPUTF8Str)>] string name)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstFunction(nativeint llvmModule)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMGetNextFunction(nativeint fn)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMCreateStringAttribute(nativeint context, [<MarshalAs(UnmanagedType.LPUTF8Str)>] string key, uint32 keyLength, [<MarshalAs(UnmanagedType.LPUTF8Str)>] string value, uint32 valueLength)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMAddAttributeAtIndex(nativeint fn, uint32 index, nativeint attribute)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMGlobalGetValueType(nativeint globalValue)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern uint64 LLVMABISizeOfType(nativeint targetData, nativeint valueType)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern uint32 LLVMABIAlignmentOfType(nativeint targetData, nativeint valueType)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern int LLVMIsGlobalConstant(nativeint globalValue)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern int LLVMIsDeclaration(nativeint globalValue)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMSetSection(nativeint globalValue, [<MarshalAs(UnmanagedType.LPUTF8Str)>] string section)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMSetAlignment(nativeint globalValue, uint32 alignment)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMSetLinkage(nativeint globalValue, int linkage)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMSetVisibility(nativeint globalValue, int visibility)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMSetUnnamedAddress(nativeint globalValue, int unnamedAddress)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern int LLVMGetLinkage(nativeint globalValue)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMGetFirstUse(nativeint value)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMTypeOf(nativeint value)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMArrayType2(nativeint elementType, uint64 count)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMConstArray2(nativeint elementType, [<In>] nativeint[] values, uint64 count)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMAddGlobal(nativeint llvmModule, nativeint valueType, [<MarshalAs(UnmanagedType.LPUTF8Str)>] string name)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMSetInitializer(nativeint globalValue, nativeint initializer)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMGetInitializer(nativeint globalValue)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern int LLVMGetNumOperands(nativeint value)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern nativeint LLVMGetOperand(nativeint value, uint32 index)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMDeleteGlobal(nativeint globalValue)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern int LLVMWriteBitcodeToFile(nativeint llvmModule, [<MarshalAs(UnmanagedType.LPUTF8Str)>] string path)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern void LLVMGetVersion(uint32& major, uint32& minor, uint32& patch)
    [<DllImport(Library, CallingConvention = CallingConvention.Cdecl)>]
    extern int LLVMVerifyModule(nativeint llvmModule, int action, nativeint& error)

/// Work on the actual target-filled bitcode, using the installed LLVM C API.
/// No LLVM/MLIR text substitution supplies layout or symbol correspondence.
let realizeBitcodeWithTargetPolicy (precommittedStack: bool) (sections: Map<string,string>) owner (path: string) (plans: RegionPlan list) (pool: StaticStringPool option) (immutable: (string * MemoryArrayLiteralWitness) list) : Result<unit, RealizationError> =
    if not precommittedStack && plans.IsEmpty && pool.IsNone && immutable.IsEmpty then Ok () else
    result {
        do! Composer.Hosting.NativeLibraries.registerLlvm typeof<RegionPlan>.Assembly
        let mutable major, minor, patch = 0u, 0u, 0u
        LLVM.LLVMGetVersion(&major, &minor, &patch)
        let! version = Composer.Hosting.Tool.runSynchronously owner (Composer.Hosting.ToolRequest.create "opt" ["--version"])
        if version.ExitCode <> 0 || not (version.StandardOutput.Contains(sprintf "version %d.%d.%d" major minor patch, StringComparison.Ordinal)) then
            return! Error (sprintf "LLVM library %d.%d.%d and selected opt version disagree: %s%s" major minor patch version.StandardOutput version.StandardError)
        let context = LLVM.LLVMContextCreate()
        if context = 0n then
            return! Error "LLVM context creation failed"
        let mutable buffer, llvmModule, targetData, error = 0n, 0n, 0n, 0n
        try
            if LLVM.LLVMCreateMemoryBufferWithContentsOfFile(path, &buffer, &error) <> 0 then
                return! Error (Marshal.PtrToStringUTF8 error)
            if LLVM.LLVMParseBitcodeInContext2(context, buffer, &llvmModule) <> 0 then
                return! Error "LLVM cannot parse the target bitcode"
            if precommittedStack then
                let noStackProbe = LLVM.LLVMCreateStringAttribute(context, "no-stack-arg-probe", 18u, "", 0u)
                let mutable fn = LLVM.LLVMGetFirstFunction llvmModule
                while fn <> 0n do
                    if LLVM.LLVMIsDeclaration fn = 0 then
                        LLVM.LLVMAddAttributeAtIndex(fn, 0xFFFFFFFFu, noStackProbe)
                    fn <- LLVM.LLVMGetNextFunction fn
            let layout = Marshal.PtrToStringUTF8(LLVM.LLVMGetDataLayoutStr llvmModule)
            if String.IsNullOrWhiteSpace layout then
                return! Error "Target bitcode has no data layout"
            targetData <- LLVM.LLVMCreateTargetData layout
            if targetData = 0n then
                return! Error "LLVM cannot create target data layout"
            for region in plans do
                for name, entry in region.Globals do
                    let globalValue = LLVM.LLVMGetNamedGlobal(llvmModule, name)
                    if globalValue = 0n || LLVM.LLVMIsDeclaration globalValue <> 0 then
                        return! Error (sprintf "Source writable allocation '%s' is absent from target bitcode" name)
                    if LLVM.LLVMIsGlobalConstant globalValue <> 0 then
                        return! Error (sprintf "Source writable allocation '%s' became constant" name)
                    let valueType = LLVM.LLVMGlobalGetValueType globalValue
                    if LLVM.LLVMABISizeOfType(targetData, valueType) <> uint64 entry.Bytes then
                        return! Error (sprintf "Target ABI extent disagrees with source storage '%s'" name)
                    if LLVM.LLVMABIAlignmentOfType(targetData, valueType) > uint32 entry.Alignment then
                        return! Error (sprintf "Target ABI alignment exceeds source storage '%s'" name)
                    LLVM.LLVMSetSection(globalValue, region.Section)
                    LLVM.LLVMSetAlignment(globalValue, uint32 entry.Alignment)
                    // Hidden link anchors preserve exact artifact identity;
                    // they are not exported source declarations or preemptible
                    // data. Distinct allocation addresses remain significant.
                    LLVM.LLVMSetLinkage(globalValue, 0)
                    LLVM.LLVMSetVisibility(globalValue, 1)
                    LLVM.LLVMSetUnnamedAddress(globalValue, 0)
            // Source-owned writable and immutable identities share the same
            // retention inventory with any existing llvm.used contributions.
            let writable =
                plans |> List.collect (fun region ->
                    region.Globals |> List.map (fun (name, _) -> LLVM.LLVMGetNamedGlobal(llvmModule, name)))
            let! immutableRetained =
                immutable
                |> mapList (fun (name, entry) ->
                    result {
                        if entry.Initializers.IsNone then
                            return! Error (sprintf "Immutable source object '%s' has no source initializer" name)
                        do!
                            match entry.Residence with
                            | MemoryResidence.ImmutableProgram _ -> Ok ()
                            | _ -> Error (sprintf "Immutable source object '%s' has no immutable program residence" name)
                        if entry.Length < 0 || entry.ElementBytes <= 0 || entry.Initializers.Value.Length <> entry.Length then
                            return! Error (sprintf "Immutable source object '%s' has inconsistent source extent" name)
                        return name, int64 entry.Length * int64 entry.ElementBytes, Some entry.Alignment
                    })
            let retained =
                (pool |> Option.map (fun value -> value.Symbol, int64 value.Size, None) |> Option.toList)
                @ immutableRetained
            if retained |> List.map (fun (name, _, _) -> name) |> List.distinct |> List.length <> retained.Length then
                return! Error "Immutable source symbols are not unique"
            if not retained.IsEmpty || not writable.IsEmpty then
                let! globals =
                    retained
                    |> chooseList (fun (name, size, alignment) ->
                        result {
                            if size < 0 || (size = 0 && alignment.IsNone) then
                                return! Error (sprintf "Immutable source object '%s' has no positive extent" name)
                            let globalValue = LLVM.LLVMGetNamedGlobal(llvmModule, name)
                            if globalValue = 0n || LLVM.LLVMIsDeclaration globalValue <> 0 then
                                return! Error (sprintf "Admitted immutable object '%s' is absent from target bitcode" name)
                            if LLVM.LLVMIsGlobalConstant globalValue = 0 then
                                return! Error (sprintf "Admitted immutable object '%s' became writable" name)
                            let valueType = LLVM.LLVMGlobalGetValueType globalValue
                            if LLVM.LLVMABISizeOfType(targetData, valueType) <> uint64 size then
                                return! Error (sprintf "Target immutable extent differs from source inventory '%s'" name)
                            match sections.TryFind name with
                            | Some section ->
                                LLVM.LLVMSetSection(globalValue, section)
                                pool |> Option.filter (fun source -> source.Symbol = name)
                                     |> Option.iter (fun source -> LLVM.LLVMSetAlignment(globalValue, uint32 source.Alignment))
                            | _ -> ()
                            match alignment with
                            | Some required when required <= 0 || LLVM.LLVMABIAlignmentOfType(targetData, valueType) > uint32 required ->
                                return! Error (sprintf "Target ABI alignment exceeds immutable source storage '%s'" name)
                            | _ -> ()
                            if not (List.contains (LLVM.LLVMGetLinkage globalValue) [8;9]) then
                                return! Error (sprintf "Immutable object '%s' has unexpected nonlocal linkage" name)
                            if size = 0 then
                                // A zero logical extent is not a physical backing
                                // commitment. Address observation still needs a contract.
                                if LLVM.LLVMGetFirstUse globalValue <> 0n then
                                    return! Error (sprintf "Zero-extent immutable object '%s' has target uses without backing authority" name)
                                return None
                            else
                                return Some(globalValue, alignment)
                        })
                // LLVM private linkage suppresses the symbol table entry.
                // Internal + llvm.used keeps exact local artifact identity;
                // it neither exports these objects nor changes readonly bytes.
                globals |> List.iter (fun (globalValue, alignment) ->
                        LLVM.LLVMSetLinkage(globalValue,8)
                        LLVM.LLVMSetVisibility(globalValue,0)
                        LLVM.LLVMSetUnnamedAddress(globalValue,0)
                        alignment |> Option.iter (uint32 >> fun value -> LLVM.LLVMSetAlignment(globalValue, value)))
                let existing = LLVM.LLVMGetNamedGlobal(llvmModule, "llvm.used")
                let! prior =
                    if existing = 0n then Ok []
                    else
                        let initializer = LLVM.LLVMGetInitializer existing
                        if initializer = 0n then Error "Existing llvm.used has no initializer"
                        else Ok [ for index in 0 .. LLVM.LLVMGetNumOperands initializer - 1 -> LLVM.LLVMGetOperand(initializer, uint32 index) ]
                let values = (prior @ writable @ (globals |> List.map fst)) |> List.distinct |> List.toArray
                if values.Length > 0 then
                    let pointerType = LLVM.LLVMTypeOf values[0]
                    if values |> Array.exists (fun value -> LLVM.LLVMTypeOf value <> pointerType) then
                        return! Error "Source retention requires one target pointer address space"
                    if existing <> 0n then LLVM.LLVMDeleteGlobal existing
                    let count = uint64 values.Length
                    let used=LLVM.LLVMAddGlobal(llvmModule,LLVM.LLVMArrayType2(pointerType,count),"llvm.used")
                    LLVM.LLVMSetInitializer(used,LLVM.LLVMConstArray2(pointerType,values,count))
                    LLVM.LLVMSetLinkage(used,7)
                    LLVM.LLVMSetSection(used,"llvm.metadata")
            if error <> 0n then LLVM.LLVMDisposeMessage error; error <- 0n
            if LLVM.LLVMVerifyModule(llvmModule, 2, &error) <> 0 then
                return! Error (Marshal.PtrToStringUTF8 error)
            if LLVM.LLVMWriteBitcodeToFile(llvmModule, path) <> 0 then
                return! Error "LLVM cannot save committed target bitcode"
            return ()
        finally
            if error <> 0n then LLVM.LLVMDisposeMessage error
            if targetData <> 0n then LLVM.LLVMDisposeTargetData targetData
            if llvmModule <> 0n then LLVM.LLVMDisposeModule llvmModule
            if buffer <> 0n then LLVM.LLVMDisposeMemoryBuffer buffer
            LLVM.LLVMContextDispose context
    }
    |> Result.mapError (fun msg -> "LLVM storage realization failed: " + msg)

let realizeBitcodeWithSectionPolicy (sections: Map<string,string>) owner (path: string) (plans: RegionPlan list) (pool: StaticStringPool option) (immutable: (string * MemoryArrayLiteralWitness) list) =
    realizeBitcodeWithTargetPolicy false sections owner path plans pool immutable

let realizeBitcodeWithSections poolSection owner path plans (pool: StaticStringPool option) immutable =
    let sections = match poolSection, pool with Some section, Some source -> Map.ofList [source.Symbol, section] | _ -> Map.empty
    realizeBitcodeWithSectionPolicy sections owner path plans pool immutable

let realizeBitcodeWithOwnedObjects owner path plans pool immutable =
    realizeBitcodeWithSections None owner path plans pool immutable

let realizeBitcodeWithOwnedPool owner path plans pool =
    realizeBitcodeWithOwnedObjects owner path plans pool []

let realizeBitcodeWithPool path plans pool =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> realizeBitcodeWithOwnedPool owner path plans pool)

let realizeBitcode path plans = realizeBitcodeWithPool path plans None

/// Align the complete standard output sections, retaining all runtime/linker
/// contributions. A supplied linker script remains the owner's placement;
/// the same artifact observer checks it instead of silently replacing it.
let linkerScript path (plans: RegionPlan list) : Result<string option, RealizationError> =
    try
        if isNull (box plans) || plans.IsEmpty then Ok None else
        let sections = plans |> List.sortBy (fun plan -> if plan.Section = ".data" then 0 else 1) |> List.map (fun plan ->
            let space = plan.Reservation.Space
            let origin = space.Base |> Option.map (fun value -> sprintf "0x%X" value) |> Option.defaultValue (sprintf "ALIGN(%d)" space.Alignment)
            let storage = if plan.Section = ".bss" then " (NOLOAD)" else ""
            let common = if plan.Section = ".bss" then " *(COMMON)" else ""
            sprintf "  %s %s%s : { *(%s %s.*)%s }" plan.Section origin storage plan.Section plan.Section common)
        File.WriteAllText(path, "SECTIONS {\n" + String.concat "\n" sections + "\n}\nINSERT AFTER .rodata;\n")
        Ok (Some path)
    with error ->
        Error (sprintf "LLVM storage realization failed: %s" error.Message)

type private ElfSection = {
    Index: int
    NameOffset: uint64
    Kind: uint64
    Flags: uint64
    Address: int64
    Offset: int64
    Length: int64
    Link: int
    EntrySize: int64
}

/// Observe the final ELF bytes. Both 32/64-bit and both byte orders have exact
/// bounded reads; corrupt/unsupported tables fail instead of supplying defaults.
let observeElf (path: string) : Result<Map<string, WritableRegion>, RealizationError> =
    result {
        let! bytes =
            try Ok (File.ReadAllBytes path)
            with error -> Error error.Message
        if bytes.Length < 52 || bytes[0..3] <> [| 0x7Fuy; 0x45uy; 0x4Cuy; 0x46uy |] then
            return! Error "Expected ELF image"
        let! is64 =
            match bytes[4] with
            | 1uy -> Ok false
            | 2uy -> Ok true
            | _ -> Error "Unsupported ELF word class"
        let! little =
            match bytes[5] with
            | 1uy -> Ok true
            | 2uy -> Ok false
            | _ -> Error "Unsupported ELF byte order"
        let unsigned (offset: int64) count =
            if offset < 0L || offset > int64 bytes.Length - int64 count then
                Error "Truncated ELF table"
            else
                let mutable value = 0UL
                for index in 0 .. count - 1 do
                    let shift = (if little then index else count - index - 1) * 8
                    value <- value ||| (uint64 bytes[int offset + index] <<< shift)
                Ok value
        let exact value =
            if value > uint64 Int64.MaxValue then Error "ELF value exceeds the exact storage observer extent"
            else Ok (int64 value)
        let word offset = unsigned offset (if is64 then 8 else 4)
        let! shoffRaw = unsigned (if is64 then 40L else 32L) (if is64 then 8 else 4)
        let! shoff = exact shoffRaw
        let! entrySizeRaw = unsigned (if is64 then 58L else 46L) 2
        let! entrySize = exact entrySizeRaw
        let! rawCount = unsigned (if is64 then 60L else 48L) 2
        let! rawNames = unsigned (if is64 then 62L else 50L) 2
        if entrySize < (if is64 then 64L else 40L) then
            return! Error "ELF section entry is too short"
        let section index =
            result {
                if index < 0 || int64 index > (Int64.MaxValue - shoff) / entrySize then
                    return! Error "ELF section index overflows"
                let at = shoff + int64 index * entrySize
                if at < 0L || at > int64 bytes.Length - entrySize then
                    return! Error "Truncated ELF section table"
                let! nameOffset = unsigned at 4
                let! kind = unsigned (at + 4L) 4
                let! flags = word (at + 8L)
                let! addrRaw = word (at + (if is64 then 16L else 12L))
                let! address = exact addrRaw
                let! offRaw = word (at + (if is64 then 24L else 16L))
                let! offset = exact offRaw
                let! lenRaw = word (at + (if is64 then 32L else 20L))
                let! length = exact lenRaw
                let! linkRaw = unsigned (at + (if is64 then 40L else 24L)) 4
                let! entRaw = word (at + (if is64 then 56L else 36L))
                let! entSize = exact entRaw
                return {
                    Index = index; NameOffset = nameOffset; Kind = kind
                    Flags = flags; Address = address; Offset = offset
                    Length = length; Link = int linkRaw; EntrySize = entSize
                }
            }
        let! first = section 0
        let! count = if rawCount = 0UL then Ok first.Length else exact rawCount
        let nameIndex = if rawNames = 65535UL then first.Link else int rawNames
        if count <= 0L || shoff < 0L || shoff > int64 bytes.Length || count > (int64 bytes.Length - shoff) / entrySize || count > int64 Int32.MaxValue then
            return! Error "ELF section count exceeds the image"
        let! sectionList = [ 0 .. int count - 1 ] |> mapList section
        let sections = List.toArray sectionList
        let! phoffRaw = unsigned (if is64 then 32L else 28L) (if is64 then 8 else 4)
        let! phoff = exact phoffRaw
        let! phsizeRaw = unsigned (if is64 then 54L else 42L) 2
        let! phsize = exact phsizeRaw
        let! phcount = unsigned (if is64 then 56L else 44L) 2
        if phcount = 65535UL then
            return! Error "Extended ELF program-header count requires an explicit observer implementation"
        if phcount > 0UL && (phsize < (if is64 then 56L else 32L) || phoff > int64 bytes.Length || int64 phcount > (int64 bytes.Length - phoff) / phsize) then
            return! Error "Truncated ELF program-header table"
        let! loads =
            [ 0L .. int64 phcount - 1L ]
            |> chooseList (fun index ->
                result {
                    let at = phoff + index * phsize
                    let! pType = unsigned at 4
                    if pType <> 1UL then return None
                    else
                        let! flags = unsigned (at + (if is64 then 4L else 24L)) 4
                        let! addrRaw = word (at + (if is64 then 16L else 8L))
                        let! address = exact addrRaw
                        let! extRaw = word (at + (if is64 then 40L else 20L))
                        let! extent = exact extRaw
                        if extent > Int64.MaxValue - address then
                            return! Error "ELF mapped extent overflows"
                        return Some (address, address + extent, flags)
                })
        if nameIndex < 0 || nameIndex >= sections.Length then
            return! Error "ELF section-name table is missing"
        let name (table: ElfSection) offset =
            result {
                let! offset = exact offset
                if table.Kind <> 3UL || table.Offset < 0L || table.Length < 0L || table.Offset > int64 bytes.Length - table.Length || offset < 0L || offset >= table.Length then
                    return! Error "ELF string offset is outside its table"
                let start = table.Offset + offset
                let mutable ending = start
                while ending < table.Offset + table.Length && bytes[int ending] <> 0uy do ending <- ending + 1L
                if ending = table.Offset + table.Length then
                    return! Error "Unterminated ELF symbol name"
                return Encoding.UTF8.GetString(bytes, int start, int (ending - start))
            }
        let! namesList = sections |> Array.toList |> mapList (fun row -> name sections[nameIndex] row.NameOffset)
        let names = List.toArray namesList
        let objects = ResizeArray<int * WritableObject>()
        for symbols in sections do
            if symbols.Kind = 2UL || symbols.Kind = 11UL then
                let minimum = if is64 then 24L else 16L
                if symbols.EntrySize < minimum || symbols.Length % symbols.EntrySize <> 0L ||
                   symbols.Offset < 0L || symbols.Offset > int64 bytes.Length - symbols.Length ||
                   symbols.Link < 0 || symbols.Link >= sections.Length then
                    return! Error "Malformed ELF symbol table"
                let strings = sections[symbols.Link]
                for ordinal in 0L .. symbols.Length / symbols.EntrySize - 1L do
                    let at = symbols.Offset + ordinal * symbols.EntrySize
                    let! nameOff = unsigned at 4
                    let! symbolName = name strings nameOff
                    let! info = unsigned (at + (if is64 then 4L else 12L)) 1
                    let! secIdxRaw = unsigned (at + (if is64 then 6L else 14L)) 2
                    let sectionIndex = int secIdxRaw
                    let! addrRaw = word (at + (if is64 then 8L else 4L))
                    let! address = exact addrRaw
                    let! sizeRaw = word (at + (if is64 then 16L else 8L))
                    let! size = exact sizeRaw
                    if info &&& 15UL = 1UL && size > 0L && sectionIndex > 0 && sectionIndex < sections.Length then
                        objects.Add(sectionIndex, { Name = symbolName; Address = address; Length = size })
        let! rows =
            sections
            |> chooseArray (fun row ->
                result {
                    if row.Flags &&& 2UL = 0UL then return None else
                    if row.Length > Int64.MaxValue - row.Address then
                        return! Error "ELF section extent overflows"
                    let ending = row.Address + row.Length
                    let mapped = loads |> List.filter (fun (start, finish, _) -> start <= row.Address && ending <= finish)
                    let overlaps = loads |> List.filter (fun (start, finish, _) -> start < ending && row.Address < finish)
                    if mapped.IsEmpty then
                        return! Error (sprintf "Allocated ELF section '%s' has no complete mapped load region" names[row.Index])
                    let writable = row.Flags &&& 1UL <> 0UL
                    let executable = row.Flags &&& 4UL <> 0UL
                    if overlaps |> List.exists (fun (_, _, flags) -> flags &&& 4UL = 0UL || (writable && flags &&& 2UL = 0UL) || (executable && flags &&& 1UL = 0UL)) then
                        return! Error (sprintf "ELF load permissions disagree with allocated section '%s'" names[row.Index])
                    // A writable source object cannot acquire executable access
                    // through a broader load mapping despite innocuous SHF flags.
                    let access =
                        if executable || overlaps |> List.exists (fun (_, _, flags) -> flags &&& 1UL <> 0UL) then Access.ReadExecute
                        elif writable then Access.ReadWrite else Access.ReadOnly
                    return Some(names[row.Index],
                        { Section = names[row.Index]; Address = row.Address; Length = row.Length
                          Allocated = true; Access = access
                          Objects = objects |> Seq.filter (fst >> (=) row.Index) |> Seq.map snd |> Seq.distinct |> Seq.toArray })
                })
        if rows |> Array.map fst |> Array.distinct |> Array.length <> rows.Length then
            return! Error "ELF allocated section names are not unique"
        return Map.ofArray rows
    }
    |> Result.mapError (fun msg -> "Writable ELF observation failed: " + msg)

let verifyNative path plans : Result<WritableCommitment list, RealizationError> =
    if List.isEmpty plans then Ok [] else
    observeElf path |> Result.bind (fun regions ->
        let results = plans |> List.map (fun plan ->
            match regions.TryFind plan.Section with
            | None -> Error(sprintf "Missing mapped writable section %s" plan.Section)
            | Some region ->
                WritableStorage.commit plan.Reservation plan.Section region
                |> Result.mapError (fun findings ->
                    let detail = findings |> Array.map (fun f -> sprintf "%s (%s): %s" f.Subject f.Kind f.Message) |> String.concat "; "
                    sprintf "Writable region commitment failed: %s" detail))
        results |> List.fold (fun accumulated result ->
            match accumulated, result with
            | Ok values, Ok value -> Ok(value :: values)
            | Error reason, _ | _, Error reason -> Error reason) (Ok [])
        |> Result.map List.rev)
