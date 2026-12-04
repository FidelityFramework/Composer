/// Project inputs and BAREWire hardware declarations for the owned Cortex-M image path.
/// Zero legacy `Clef.Compiler` or `SemanticGraph` dependency — resolves from project TOML + settled PHG platform profile.
module BackEnd.MCU.Target

open System
open System.IO
open System.Text.RegularExpressions
open Fidelity.Data.TOML
open BAREWire.Hardware
open BAREWire.Platform
open ClefCompilerService.CompilerTypes
open Core.Types.Pipeline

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

let requireProbeSupport = function
    | CortexMProfile.CortexM33SoftFloat -> Ok ()
    | CortexMProfile.Stm32H747HardFloat ->
        Error "STM32H747 supports image builds only; Composer has no STM32 ST-LINK deployment or device transaction"

type private ResultBuilder() =
    member _.Bind(x, f) = Result.bind f x
    member _.Return(x) = Ok x
    member _.ReturnFrom(x) = x

let private result = ResultBuilder()

let resolve (projectPath: string) (profileInfo: PlatformProfile) : Result<EmbeddedTarget, string> =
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
        if profileInfo.PointerBits <> 32 then
            return! Error "Cortex-M images require a declared 32-bit Pointer dimension"
        else
            let profileName =
                Toml.getString "embedded.profile" doc
                |> Option.defaultValue profileInfo.PlatformId
            let profile =
                if profileName.Contains("h747", StringComparison.OrdinalIgnoreCase) || profileName.Contains("m7", StringComparison.OrdinalIgnoreCase) then
                    CortexMProfile.Stm32H747HardFloat
                else
                    CortexMProfile.CortexM33SoftFloat

            let! startupRaw = str "embedded.startup"
            let startup = onProject startupRaw
            if Path.GetExtension(startup) <> ".S" || not (File.Exists startup) then
                return! Error "embedded.startup must name an owned .S assembly source"
            else
                let! entrySymbol =
                    Toml.getString "embedded.entry_symbol" doc
                    |> Option.defaultValue "Reset_Handler"
                    |> symbol
                let vectorSlots = match profile with CortexMProfile.Stm32H747HardFloat -> 166 | _ -> 64
                let vectorAlignment = match profile with CortexMProfile.Stm32H747HardFloat -> 1024 | _ -> 256
                let vectors : StructDescriptor = {
                    Name = match profile with CortexMProfile.Stm32H747HardFloat -> "ArmV7MVectors" | _ -> "ArmV8MVectors"
                    Documentation = None
                    MayAlias = false
                    FlexibleArray = None
                    Layout = {
                        Size = vectorSlots * 4
                        Alignment = 4
                        Fields = [| { Name = "slots"; Repr = Repr.U32; Count = vectorSlots; Offset = 0
                                      Access = AccessKind.ReadOnly; BitFields = [||]; Documentation = None } |]
                    }
                }
                let checkedLayout = Validator.validate Abi.armAapcs vectors
                if not checkedLayout.Agrees then
                    return! Error (Validator.explain checkedLayout)
                else
                    let flash : MemorySpace =
                        match profile with
                        | CortexMProfile.Stm32H747HardFloat ->
                            { Name = "flash-bank1"; Kind = MemoryKind.Flash; Capacity = 0x100000L; Alignment = 4
                              Granularity = 4; Growth = Growth.Fixed; Access = Access.ReadExecute
                              Base = Some 0x08000000L; Notes = ""; MapKind = ""; Since = ""; Until = "" }
                        | CortexMProfile.CortexM33SoftFloat ->
                            { Name = "flash"; Kind = MemoryKind.Flash; Capacity = 0x200000L; Alignment = 4
                              Granularity = 4; Growth = Growth.Fixed; Access = Access.ReadExecute
                              Base = Some 0L; Notes = ""; MapKind = ""; Since = ""; Until = "" }
                    let ram : MemorySpace =
                        match profile with
                        | CortexMProfile.Stm32H747HardFloat ->
                            { Name = "dtcm"; Kind = MemoryKind.Sram; Capacity = 0x20000L; Alignment = 8
                              Granularity = 4; Growth = Growth.Fixed; Access = Access.ReadWrite
                              Base = Some 0x20000000L; Notes = ""; MapKind = ""; Since = ""; Until = "" }
                        | CortexMProfile.CortexM33SoftFloat ->
                            { Name = "sram"; Kind = MemoryKind.Sram; Capacity = 0x80000L; Alignment = 8
                              Granularity = 4; Growth = Growth.Fixed; Access = Access.ReadWrite
                              Base = Some 0x20000000L; Notes = ""; MapKind = ""; Since = ""; Until = "" }
                    let image : CortexMImageDescriptor = {
                        FlashSpace = flash.Name
                        RamSpace = ram.Name
                        VectorLayout = vectors.Name
                        VectorAlignment = vectorAlignment
                        StackBytes = 8192
                        EntrySymbol = entrySymbol
                        DebugDevice = match profile with CortexMProfile.Stm32H747HardFloat -> "STM32H747XIH6" | _ -> "R7FA6M5BH"
                        PartNumber = match profile with CortexMProfile.Stm32H747HardFloat -> "STM32H747XIH6" | _ -> "R7FA6M5BH"
                        PartNumberAddress = match profile with CortexMProfile.Stm32H747HardFloat -> 0x5C001000L | _ -> 0x0100A150L
                        PreservedOptionAddress = match profile with CortexMProfile.Stm32H747HardFloat -> 0x5200201CL | _ -> 0x0100A100L
                        PreservedOptionBytes = 48
                    }
                    let! handlerTable = Toml.getTable "embedded.vector_handlers" doc |> required "embedded.vector_handlers"
                    let! handlerList =
                        handlerTable
                        |> Map.toList
                        |> mapList (fun (slot, value) ->
                            match Int32.TryParse slot with
                            | false, _ -> Error "Vector slot must be an integer"
                            | true, index ->
                                if index < 1 || index >= vectorSlots || List.contains index (reservedVectorSlots profile) then
                                    Error "Invalid/reserved vector slot"
                                else
                                    match value with
                                    | TomlValue.String name -> symbol name |> Result.map (fun s -> index, s)
                                    | _ -> Error "Vector handler must be a symbol")
                    let handlers = Map.ofList handlerList
                    let! providedLibs = strings "embedded.provided_libraries"
                    let! recoveryRaw = str "embedded.recovery"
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
                        PlatformId = profileInfo.PlatformId
                        Profile = profile
                        Image = image
                        Vectors = vectors
                        Flash = flash
                        Ram = ram
                        StartupSource = startup
                        ProvidedLibraries = Set.ofList providedLibs
                        VectorHandlers = handlers
                        RecoveryDirectory = onProject recoveryRaw
                        ToolDirectory = Toml.getString "embedded.tool_directory" doc |> Option.map onProject
                        ProbeLibrary = Toml.getString "embedded.probe_library" doc |> Option.map onProject
                        WatchSymbols = Map.ofList watchList
                    }
    }
