/// Project inputs and BAREWire declarations for the ROM-loaded Xtensa image path.
///
/// The Cortex-M resolver in Target.fs insists on flash at address zero and on a
/// vector table of contiguous U32 handler addresses. Both are false here, so
/// this is a separate resolver rather than a relaxation of that one -- a
/// relaxation would weaken the Cortex-M checks to accommodate a target that
/// does not share its shape.
module BackEnd.MCU.XtensaTarget

open System
open System.IO
open System.Text.RegularExpressions
open Fidelity.Data.TOML
open BAREWire.Hardware
open BAREWire.Platform
open Core.Types.Pipeline
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Clef.Compiler.PSGSaturation.SemanticGraph.PlatformResolution

let private required label = function
    | Some v -> Ok v
    | None -> Error ("Missing or malformed " + label)

let private symbol (s: string) : Result<string, string> =
    if not (Regex.IsMatch(s, "^[A-Za-z_][A-Za-z0-9_]*$")) then Error ("Invalid native symbol: " + s)
    else Ok s

let private mapList f items =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] items

/// The ten named entries of an Xtensa vector block, with their offsets from
/// VECBASE. Names rather than slot indices: these are not interchangeable
/// positions in an array, and "slot 15" has no meaning on this core.
let vectorOffsets =
    Map.ofList [
        "window", 0x000          // overflow/underflow; 6 x 64-byte entries
        "level2", 0x180
        "level3", 0x1C0
        "level4", 0x200
        "level5", 0x240
        "debug", 0x280           // level 6
        "nmi", 0x2C0             // level 7
        "kernel", 0x300
        "user", 0x340            // level-1 interrupts arrive here too
        "double", 0x3C0
    ]

/// The entries an image must supply. The window vectors are not optional: a
/// call that exhausts the register window traps into them, which ordinary
/// nested calls do. The user vector is where level-1 interrupts and genuine
/// exceptions both arrive, so an image without one cannot survive either.
let requiredVectorEntries = [ "window"; "user" ]

/// True when the selected platform's core is an Xtensa target. Takes the
/// graph's DeclaredCore, which is what platform resolution yields.
let isXtensa (core: DeclaredCore option) =
    match core with
    | Some c -> c.Arch.StartsWith("xtensa", StringComparison.Ordinal)
    | None -> false

type private ResultBuilder() =
    member _.Bind(x, f) = Result.bind f x
    member _.Return(x) = Ok x
    member _.ReturnFrom(x) = x

let private result = ResultBuilder()

let resolve (projectPath: string) (graph: SemanticGraph) : Result<XtensaTarget, string> =
    result {
        let projectPath = Path.GetFullPath projectPath
        let projectDir = Path.GetDirectoryName projectPath
        let onProject p = Path.GetFullPath(p, projectDir)
        let! doc = Toml.parse (File.ReadAllText projectPath)
        let str key = Toml.getString key doc |> required key
        let strings key =
            match Toml.getValue key doc with
            | None -> Ok []
            | Some (TomlValue.Array xs) ->
                xs |> mapList (function TomlValue.String s when s <> "" -> Ok s | _ -> Error ("Expected strings: " + key))
            | _ -> Error ("Expected array: " + key)

        let! platform = resolve graph |> required "BAREWire PlatformDescription"
        let! core = platform.Core |> required "platform core"
        if not (isXtensa (Some core)) then
            return! Error (sprintf "The Xtensa image backend was selected for architecture '%s'" core.Arch)
        else
            let! pointerBits =
                core.Widths |> List.tryFind (fun w -> w.Name = "Pointer") |> Option.map (fun w -> w.Bits)
                |> required "declared Pointer width"
            if pointerBits <> 32 then
                return! Error (sprintf "This Xtensa image path is 32-bit; the core declares %d-bit pointers" pointerBits)
            else
                let declarations =
                    graph.Nodes |> Map.toList |> List.choose (fun (_, node) ->
                        match node.Kind with
                        | SemanticKind.Binding _ ->
                            node.Children |> List.tryLast |> Option.bind (recordOf graph)
                            |> Option.bind (fun (record, fields) ->
                                match record.Type with
                                | NativeType.TApp (tc, _) when tc.Name.Split('.') |> Array.last = "XtensaImageDescriptor" -> Some fields
                                | _ -> None)
                        | _ -> None)
                let! fields =
                    match declarations with
                    | [fields] -> Ok fields
                    | _ -> Error "Declare exactly one BAREWire XtensaImageDescriptor"
                let field name reader =
                    fields |> List.tryFind (fst >> (=) name) |> Option.bind (snd >> reader graph)
                    |> required ("XtensaImageDescriptor." + name)
                let! sram0Space = field "Sram0Space" stringOf
                let! sram1Space = field "Sram1Space" stringOf
                let! sram1DataBase = field "Sram1DataBase" int64Of
                let! dataLimit = field "DataLimit" int64Of
                let! sram2Space = field "Sram2Space" stringOf
                let! flashStoreSpace = field "FlashStoreSpace" stringOf
                let! sram1InstructionBytes = field "Sram1InstructionBytes" int64Of
                let! vectorLayout = field "VectorLayout" stringOf
                let! vectorAlignment = field "VectorAlignment" int64Of
                let! stackBytes = field "StackBytes" int64Of
                let! entrySymbolRaw = field "EntrySymbol" stringOf
                let! entrySymbol = symbol entrySymbolRaw
                let! partNumber = field "PartNumber" stringOf
                let! chipId = field "ChipId" int64Of
                let! minChipRevFull = field "MinChipRevFull" int64Of
                let! maxChipRevFull = field "MaxChipRevFull" int64Of
                let! spiMode = field "SpiMode" int64Of
                let! spiSpeed = field "SpiSpeed" int64Of
                let! spiSize = field "SpiSize" int64Of
                let! hashAppended = field "HashAppended" int64Of
                let image: XtensaImageDescriptor = {
                    Sram0Space = sram0Space
                    Sram1Space = sram1Space
                    Sram1DataBase = sram1DataBase
                    DataLimit = dataLimit
                    Sram2Space = sram2Space
                    FlashStoreSpace = flashStoreSpace
                    Sram1InstructionBytes = int sram1InstructionBytes
                    VectorLayout = vectorLayout
                    VectorAlignment = int vectorAlignment
                    StackBytes = int stackBytes
                    EntrySymbol = entrySymbol
                    PartNumber = partNumber
                    ChipId = int chipId
                    MinChipRevFull = int minChipRevFull
                    MaxChipRevFull = int maxChipRevFull
                    SpiMode = int spiMode
                    SpiSpeed = int spiSpeed
                    SpiSize = int spiSize
                    HashAppended = int hashAppended
                }
                let spaces: MemorySpace array = platform.Spaces |> List.map memorySpace |> List.toArray
                let memoryProjection: PlatformDescription = {
                    Id = platform.Id; DisplayName = platform.Id; Substrate = "mcu"; Core = None
                    Spaces = spaces; Surfaces = [||]; Buffers = [||]; Transports = [||]; Notes = [||]; Limits = [||]
                    ProgramLifetime = platform.ProgramLifetime |> Option.map (fun roles -> {
                        Immutable = roles.Immutable.Space.Name
                        Mutable = roles.Mutable |> Option.map (fun role -> role.Space.Name)
                    })
                    Lifecycle = { Clocks = [||]; Resets = [||]; Entry = image.EntrySymbol; Teardown = ""; Persistence = Persistence.Volatile }
                }
                let findings = Check.run memoryProjection
                if findings.Length <> 0 then
                    let detail = findings |> Array.map (fun f -> sprintf "%s (%s): %s" f.Subject f.Kind f.Message) |> String.concat "; "
                    return! Error (sprintf "BAREWire memory declaration: %s" detail)
                else
                    let space name = spaces |> Array.tryFind (fun s -> s.Name = name) |> required ("memory space " + name)
                    let! sram0 = space image.Sram0Space
                    let! sram1 = space image.Sram1Space
                    let! sram2 = space image.Sram2Space
                    let! flashStore = space image.FlashStoreSpace
                    if sram0.Kind <> MemoryKind.Sram || sram1.Kind <> MemoryKind.Sram || sram2.Kind <> MemoryKind.Sram then
                        return! Error "The Xtensa image requires three declared SRAM banks"
                    elif sram0.Access <> Access.ReadExecute || sram1.Access <> Access.ReadExecute then
                        return! Error "Instruction-bus SRAM windows must declare read/execute access"
                    elif sram2.Access <> Access.ReadWrite then
                        return! Error "Data-bus-only SRAM must declare read/write access"
                    elif image.Sram1DataBase <= 0L || image.Sram1DataBase + sram1.Capacity > 0x100000000L then
                        return! Error "The shared bank's data-bus base must place the whole bank inside the 32-bit address extent"
                    else
                        let! sram0Origin = sram0.Base |> required ("base of " + sram0.Name)
                        let! sram1Origin = sram1.Base |> required ("base of " + sram1.Name)
                        let! sram2Origin = sram2.Base |> required ("base of " + sram2.Name)
                        let sram2End = sram2Origin + sram2.Capacity
                        if image.DataLimit <= image.Sram1DataBase || image.DataLimit > sram2End || image.DataLimit % 16L <> 0L then
                            return! Error "DataLimit must lie inside the data-bus SRAM extent, above the shared bank's data base, on a 16-byte boundary"
                        elif flashStore.Base <> Some 0L then
                            return! Error "The flash store is addressed by offset; its declared base must be 0"
                        else
                            let extentError =
                                [ sram0, sram0Origin; sram1, sram1Origin; sram2, sram2Origin ]
                                |> List.tryPick (fun (s, origin) ->
                                    if origin < 0L || origin + s.Capacity > 0x100000000L then
                                        Some (sprintf "%s exceeds the 32-bit address extent" s.Name)
                                    else None)
                            match extentError with
                            | Some err -> return! Error err
                            | None ->
                                let layouts = readDescriptors graph
                                let! layout =
                                    match layouts.Layouts |> List.filter (fun l -> l.Name = image.VectorLayout) with
                                    | [layout] -> Ok layout
                                    | _ -> Error "VectorLayout must name exactly one BAREWire StructDescriptor"
                                let! vecSize = layout.Size |> required "vector size"
                                let! vecAlign = layout.Alignment |> required "vector natural alignment"
                                let vectors: StructDescriptor = {
                                    Name = layout.Name; Documentation = None; MayAlias = false; FlexibleArray = None
                                    Layout = { Size = vecSize; Alignment = vecAlign
                                               Fields = layout.PhysicalFields |> List.map (fun f -> {
                                                   Name = f.Name; Repr = f.Repr; Count = f.Count; Offset = f.Offset
                                                   Access = AccessKind.ReadOnly; BitFields = [||]; Documentation = None }) |> List.toArray }
                                }
                                let vecFieldOk =
                                    match vectors.Layout.Fields with
                                    | [| f |] when f.Repr = Repr.U8 && f.Offset = 0 && f.Count = 1024 && vectors.Layout.Size = 1024 -> true
                                    | _ -> false
                                if not vecFieldOk then
                                    return! Error "An Xtensa vector block is one contiguous U8[1024] of code, not a handler-address table"
                                elif image.VectorAlignment <> 1024 then
                                    return! Error "VECBASE placement requires 1024-byte alignment"
                                else
                                    let! startupRaw = str "embedded.startup"
                                    let startup = onProject startupRaw
                                    if Path.GetExtension(startup) <> ".S" || not (File.Exists startup) then
                                        return! Error "embedded.startup must name an owned .S assembly source"
                                    else
                                        let! entryTable = Toml.getTable "embedded.vector_entries" doc |> required "embedded.vector_entries"
                                        let! entryList =
                                            entryTable
                                            |> Map.toList
                                            |> mapList (fun (name, value) ->
                                                if not (Map.containsKey name vectorOffsets) then
                                                    Error (sprintf "Unknown Xtensa vector entry '%s'; expected one of %s"
                                                        name (vectorOffsets |> Map.toList |> List.map fst |> String.concat ", "))
                                                else
                                                    match value with
                                                    | TomlValue.String s -> symbol s |> Result.map (fun sym -> name, sym)
                                                    | _ -> Error "Vector entry must be a symbol")
                                        let entries = Map.ofList entryList
                                        let missingRequired =
                                            requiredVectorEntries
                                            |> List.tryPick (fun name ->
                                                if not (Map.containsKey name entries) then
                                                    Some (sprintf "The '%s' vector entry is mandatory on this core" name)
                                                else None)
                                        match missingRequired with
                                        | Some err -> return! Error err
                                        | None ->
                                            if entries |> Map.exists (fun _ handler -> handler = image.EntrySymbol) then
                                                return! Error "The entry symbol is reached by the ROM loader's jump, not through a vector entry"
                                            else
                                                let! providedLibs = strings "embedded.provided_libraries"
                                                let! recoveryRaw = str "embedded.recovery"
                                                let recoveryDir = onProject recoveryRaw
                                                let! features = strings "embedded.features"
                                                return {
                                                    PlatformId = platform.Id; Image = image; Vectors = vectors
                                                    Sram0 = sram0; Sram1 = sram1; Sram1DataBase = image.Sram1DataBase; DataLimit = image.DataLimit
                                                    Sram2 = sram2; FlashStore = flashStore
                                                    StartupSource = startup
                                                    ProvidedLibraries = Set.ofList providedLibs
                                                    VectorEntries = entries
                                                    RecoveryDirectory = recoveryDir
                                                    ToolDirectory = Toml.getString "embedded.tool_directory" doc |> Option.map onProject
                                                    Cpu = (if String.IsNullOrWhiteSpace core.CpuModel then None else Some core.CpuModel)
                                                    Features = features
                                                }
    }
