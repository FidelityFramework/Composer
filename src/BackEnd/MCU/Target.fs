/// Project inputs and BAREWire declarations for the owned Cortex-M image path.
module BackEnd.MCU.Target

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

let triple = function
    | CortexMProfile.CortexM33SoftFloat -> "thumbv8m.main-none-eabi"
    | CortexMProfile.Stm32H747HardFloat -> "thumbv7em-none-eabihf"

let cpu = function
    | CortexMProfile.CortexM33SoftFloat -> "cortex-m33"
    | CortexMProfile.Stm32H747HardFloat -> "cortex-m7"

let floatAbi = function
    | CortexMProfile.CortexM33SoftFloat -> "soft"
    | CortexMProfile.Stm32H747HardFloat -> "hard"

let reservedVectorSlots = function
    | CortexMProfile.CortexM33SoftFloat -> [8;9;10;13]
    | CortexMProfile.Stm32H747HardFloat -> [7;8;9;10;13]

/// The existing probe owns an RA6 J-Link transaction, never an STM32 one.
let requireProbeSupport = function
    | CortexMProfile.CortexM33SoftFloat -> Ok ()
    | CortexMProfile.Stm32H747HardFloat ->
        Error "STM32H747 supports image builds only; Composer has no STM32 ST-LINK deployment or device transaction"

type private ResultBuilder() =
    member _.Bind(x, f) = Result.bind f x
    member _.Return(x) = Ok x
    member _.ReturnFrom(x) = x

let private result = ResultBuilder()

let resolve (projectPath: string) (graph: SemanticGraph) : Result<EmbeddedTarget, string> =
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
        let! profile =
            match core.Arch, core.Triple, core.CpuModel with
            | "arm_cortex_m33", "thumbv8m.main-none-eabi", "cortex-m33" -> Ok CortexMProfile.CortexM33SoftFloat
            | "arm_cortex_m7", "thumbv7em-none-eabihf", "cortex-m7" -> Ok CortexMProfile.Stm32H747HardFloat
            | _ -> Error "The MCU image backend requires the declared Cortex-M33 soft-float or STM32H747 Cortex-M7 FPv5-D16 hard-float target"
        if core.Widths |> List.tryFind (fun width -> width.Name = "Pointer") |> Option.map (fun width -> width.Bits) <> Some 32 then
            return! Error "Cortex-M images require a declared 32-bit Pointer dimension"
        else
            let declarations =
                graph.Nodes |> Map.toList |> List.choose (fun (_, node) ->
                    match node.Kind with
                    | SemanticKind.Binding _ ->
                        node.Children |> List.tryLast |> Option.bind (recordOf graph)
                        |> Option.bind (fun (record, fields) ->
                            match record.Type with
                            | NativeType.TApp (tc, _) when tc.Name.Split('.') |> Array.last = "CortexMImageDescriptor" -> Some fields
                            | _ -> None)
                    | _ -> None)
            let! fields =
                match declarations with
                | [fields] -> Ok fields
                | _ -> Error "Declare exactly one BAREWire CortexMImageDescriptor"
            let field name reader =
                fields |> List.tryFind (fst >> (=) name) |> Option.bind (snd >> reader graph) |> required ("CortexMImageDescriptor." + name)
            let! flashSpace = field "FlashSpace" stringOf
            let! ramSpace = field "RamSpace" stringOf
            let! vectorLayout = field "VectorLayout" stringOf
            let! vectorAlignment = field "VectorAlignment" int64Of
            let! stackBytes = field "StackBytes" int64Of
            let! entrySymbolRaw = field "EntrySymbol" stringOf
            let! entrySymbol = symbol entrySymbolRaw
            let! debugDevice = field "DebugDevice" stringOf
            let! partNumber = field "PartNumber" stringOf
            let! partNumberAddress = field "PartNumberAddress" int64Of
            let! preservedOptionAddress = field "PreservedOptionAddress" int64Of
            let! preservedOptionBytes = field "PreservedOptionBytes" int64Of
            let image: CortexMImageDescriptor = {
                FlashSpace = flashSpace; RamSpace = ramSpace
                VectorLayout = vectorLayout; VectorAlignment = int vectorAlignment
                StackBytes = int stackBytes; EntrySymbol = entrySymbol
                DebugDevice = debugDevice; PartNumber = partNumber
                PartNumberAddress = partNumberAddress
                PreservedOptionAddress = preservedOptionAddress
                PreservedOptionBytes = int preservedOptionBytes
            }
            let spaces: MemorySpace array =
                platform.Spaces |> List.map memorySpace |> List.toArray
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
                let! flash = space image.FlashSpace
                let! ram = space image.RamSpace
                if flash.Kind <> MemoryKind.Flash || flash.Access <> Access.ReadExecute || ram.Kind <> MemoryKind.Sram || ram.Access <> Access.ReadWrite then
                    return! Error "Image requires executable flash and read/write SRAM"
                else
                    let origin (s: MemorySpace) = s.Base |> required ("base of " + s.Name)
                    let! flashOrigin = origin flash
                    let! ramOrigin = origin ram
                    if [flashOrigin, flash.Capacity; ramOrigin, ram.Capacity] |> List.exists (fun (o, cap) -> o < 0L || o + cap > 0x100000000L) then
                        return! Error "Image space exceeds 32-bit address extent"
                    else
                        let! () =
                            match profile with
                            | CortexMProfile.CortexM33SoftFloat ->
                                if flashOrigin <> 0L then Error "This reset profile requires code flash at zero"
                                else Ok ()
                            | CortexMProfile.Stm32H747HardFloat ->
                                if flash.Name <> "flash-bank1" || flashOrigin <> 0x08000000L || flash.Capacity <> 0x100000L then
                                    Error "STM32H747 first image requires the complete 1 MiB flash-bank1 at 0x08000000"
                                else
                                    match ram.Name, ramOrigin, ram.Capacity with
                                    | "dtcm", 0x20000000L, 0x20000L
                                    | "axi-sram", 0x24000000L, 0x80000L -> Ok ()
                                    | _ -> Error "STM32H747 requires the complete 128 KiB DTCM at 0x20000000 or 512 KiB AXI SRAM at 0x24000000"
                        if image.StackBytes <= 0 || int64 image.StackBytes >= ram.Capacity || image.StackBytes % 8 <> 0 || (ramOrigin + ram.Capacity) % 8L <> 0L then
                            return! Error "Invalid Cortex-M stack reservation"
                        else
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
                            let checkedLayout = Validator.validate Abi.armAapcs vectors
                            if not checkedLayout.Agrees then
                                return! Error (Validator.explain checkedLayout)
                            else
                                let vectorFieldsOk =
                                    match vectors.Layout.Fields with
                                    | [| f |] when f.Repr = Repr.U32 && f.Offset = 0 && f.Count >= 16 && f.Count <= 512 && vectors.Layout.Size = f.Count * 4 -> true
                                    | _ -> false
                                if not vectorFieldsOk then
                                    return! Error "Cortex-M vectors must be one contiguous U32 array"
                                else
                                    let alignment = image.VectorAlignment
                                    if alignment < 128 || alignment &&& (alignment - 1) <> 0 || alignment < vectors.Layout.Size then
                                        return! Error "Invalid VTOR placement alignment"
                                    else
                                        let! () =
                                            match profile with
                                            | CortexMProfile.CortexM33SoftFloat ->
                                                if image.PartNumber.Length < 1 || image.PartNumber.Length > 16 || image.PartNumberAddress < 0L || image.PartNumberAddress % 4L <> 0L || image.PartNumberAddress + 16L > 0x100000000L then
                                                    Error "Invalid RA6 part-number register extent"
                                                else Ok ()
                                            | CortexMProfile.Stm32H747HardFloat ->
                                                if image.VectorLayout <> "ArmV7MVectors" || vectors.Layout.Size <> 166 * 4 || alignment <> 1024 then
                                                    Error "STM32H747 requires ArmV7MVectors with 166 words and 1024-byte placement alignment"
                                                elif image.DebugDevice <> "STM32H747XIH6" || image.PartNumber <> "STM32H747XIH6" || image.PartNumberAddress <> 0x5C001000L then
                                                    Error "STM32H747 requires the STM32H747XIH6 identity declaration and DBGMCU_IDC at 0x5C001000"
                                                elif image.PreservedOptionAddress <> 0x5200201CL || image.PreservedOptionBytes <> 48 then
                                                    Error "STM32H747 requires the declared 48-byte bank-1 option-register observation window at 0x5200201C"
                                                else Ok ()
                                        if image.PreservedOptionBytes <= 0 || image.PreservedOptionBytes > 4096 || image.PreservedOptionBytes % 4 <> 0 || image.PreservedOptionAddress < 0L || image.PreservedOptionAddress % 4L <> 0L || image.PreservedOptionAddress + int64 image.PreservedOptionBytes > 0x100000000L then
                                            return! Error "Invalid preserved-option extent"
                                        else
                                            let! startupRaw = str "embedded.startup"
                                            let startup = onProject startupRaw
                                            if Path.GetExtension(startup) <> ".S" || not (File.Exists startup) then
                                                return! Error "embedded.startup must name an owned .S assembly source"
                                            else
                                                let! entryAbi = str "embedded.entry_abi"
                                                if entryAbi <> "clef-empty-string-array32" then
                                                    return! Error "Unsupported embedded entry ABI"
                                                else
                                                    let! handlerTable = Toml.getTable "embedded.vector_handlers" doc |> required "embedded.vector_handlers"
                                                    let! handlerList =
                                                        handlerTable
                                                        |> Map.toList
                                                        |> mapList (fun (slot, value) ->
                                                            match Int32.TryParse slot with
                                                            | false, _ -> Error "Vector slot must be an integer"
                                                            | true, index ->
                                                                if index < 1 || index >= vectors.Layout.Size / 4 || List.contains index (reservedVectorSlots profile) then
                                                                    Error "Invalid/reserved vector slot"
                                                                else
                                                                    match value with
                                                                    | TomlValue.String name -> symbol name |> Result.map (fun s -> index, s)
                                                                    | _ -> Error "Vector handler must be a symbol")
                                                    let handlers = Map.ofList handlerList
                                                    if Map.tryFind 1 handlers <> Some image.EntrySymbol then
                                                        return! Error "Reset vector must match the platform entry symbol"
                                                    else
                                                        let! providedLibs = strings "embedded.provided_libraries"
                                                        let! recoveryRaw = str "embedded.recovery"
                                                        let recoveryDir = onProject recoveryRaw
                                                        let watchTable = Toml.getTable "embedded.watch" doc |> Option.defaultValue Map.empty |> Map.toList
                                                        let! watchList =
                                                            watchTable
                                                            |> mapList (fun (name, value) ->
                                                                symbol name
                                                                |> Result.bind (fun sym ->
                                                                    match value with
                                                                    | TomlValue.Integer n when n > 0L && n <= 64L -> Ok (sym, int n)
                                                                    | _ -> Error "Watch extent must be 1..64 words"))
                                                        return {
                                                            PlatformId = platform.Id; Profile = profile; Image = image; Vectors = vectors; Flash = flash; Ram = ram
                                                            StartupSource = startup; ProvidedLibraries = Set.ofList providedLibs
                                                            VectorHandlers = handlers; RecoveryDirectory = recoveryDir
                                                            ToolDirectory = Toml.getString "embedded.tool_directory" doc |> Option.map onProject
                                                            ProbeLibrary = Toml.getString "embedded.probe_library" doc |> Option.map onProject
                                                            WatchSymbols = Map.ofList watchList
                                                        }
    }
