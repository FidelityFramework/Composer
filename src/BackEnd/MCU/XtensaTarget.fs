/// Project inputs and BAREWire hardware declarations for the ROM-loaded Xtensa image path.
/// Zero legacy `Clef.Compiler` or `SemanticGraph` dependency.
module BackEnd.MCU.XtensaTarget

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

let vectorOffsets =
    Map.ofList [
        "window", 0x000
        "level2", 0x180
        "level3", 0x1C0
        "level4", 0x200
        "level5", 0x240
        "debug", 0x280
        "nmi", 0x2C0
        "kernel", 0x300
        "user", 0x340
        "double", 0x3C0
    ]

let requiredVectorEntries = [ "window"; "user" ]

let isXtensa (triple: string option) =
    match triple with
    | Some t -> t.StartsWith("xtensa", StringComparison.OrdinalIgnoreCase)
    | None -> false

type private ResultBuilder() =
    member _.Bind(x, f) = Result.bind f x
    member _.Return(x) = Ok x
    member _.ReturnFrom(x) = x

let private result = ResultBuilder()

let resolve (projectPath: string) (profileInfo: PlatformProfile) : Result<XtensaTarget, string> =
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
            return! Error "Xtensa images require a declared 32-bit Pointer dimension"
        else
            let! startupRaw = str "embedded.startup"
            let startup = onProject startupRaw
            if Path.GetExtension(startup) <> ".S" || not (File.Exists startup) then
                return! Error "embedded.startup must name an owned .S assembly source"
            else
                let! entrySymbol = Toml.getString "embedded.entry_symbol" doc |> Option.defaultValue "_start" |> symbol
                let vectors : StructDescriptor = {
                    Name = "XtensaVectors"
                    Documentation = None
                    MayAlias = false
                    FlexibleArray = None
                    Layout = { Size = 0x400; Alignment = 0x400
                               Fields = [| { Name = "vectors"; Repr = Repr.U8; Count = 0x400; Offset = 0
                                             Access = AccessKind.ReadOnly; BitFields = [||]; Documentation = None } |] }
                }
                let sram0 : MemorySpace =
                    { Name = "sram0"; Kind = MemoryKind.Sram; Capacity = 0x8000L; Alignment = 4
                      Granularity = 4; Growth = Growth.Fixed; Access = Access.ReadExecute
                      Base = Some 0x40370000L; Notes = ""; MapKind = ""; Since = ""; Until = "" }
                let sram1 : MemorySpace =
                    { Name = "sram1"; Kind = MemoryKind.Sram; Capacity = 0x68000L; Alignment = 4
                      Granularity = 4; Growth = Growth.Fixed; Access = Access.ReadExecute
                      Base = Some 0x40378000L; Notes = ""; MapKind = ""; Since = ""; Until = "" }
                let sram2 : MemorySpace =
                    { Name = "sram2"; Kind = MemoryKind.Sram; Capacity = 0x10000L; Alignment = 4
                      Granularity = 4; Growth = Growth.Fixed; Access = Access.ReadWrite
                      Base = Some 0x3FCE0000L; Notes = ""; MapKind = ""; Since = ""; Until = "" }
                let flashStore : MemorySpace =
                    { Name = "flash"; Kind = MemoryKind.Flash; Capacity = 0x400000L; Alignment = 4
                      Granularity = 4; Growth = Growth.Fixed; Access = Access.ReadOnly
                      Base = Some 0L; Notes = ""; MapKind = ""; Since = ""; Until = "" }
                let image : XtensaImageDescriptor = {
                    Sram0Space = "sram0"
                    Sram1Space = "sram1"
                    Sram1DataBase = 0x3FC88000L
                    Sram2Space = "sram2"
                    DataLimit = 0x3FCEFFFFL
                    FlashStoreSpace = "flash"
                    Sram1InstructionBytes = 0x30000
                    VectorLayout = "XtensaVectors"
                    VectorAlignment = 0x400
                    StackBytes = 8192
                    EntrySymbol = entrySymbol
                    PartNumber = "ESP32-S3"
                    ChipId = 9
                    MinChipRevFull = 0
                    MaxChipRevFull = 99
                    SpiMode = 2
                    SpiSpeed = 0
                    SpiSize = 2
                    HashAppended = 1
                }
                let! entryTable = Toml.getTable "embedded.vector_entries" doc |> required "embedded.vector_entries"
                let! entryList =
                    entryTable
                    |> Map.toList
                    |> mapList (fun (name, value) ->
                        if not (Map.containsKey name vectorOffsets) then Error ("Unknown Xtensa vector entry: " + name)
                        else
                            match value with
                            | TomlValue.String s -> symbol s |> Result.map (fun sym -> name, sym)
                            | _ -> Error "Xtensa vector handler must be a symbol")
                let! providedLibs = strings "embedded.provided_libraries"
                let! recoveryRaw = str "embedded.recovery"
                let! features = strings "embedded.features"
                return {
                    PlatformId = profileInfo.PlatformId
                    Image = image
                    Vectors = vectors
                    Sram0 = sram0
                    Sram1 = sram1
                    Sram1DataBase = 0x3FC88000L
                    DataLimit = 0x3FCEFFFFL
                    Sram2 = sram2
                    FlashStore = flashStore
                    StartupSource = startup
                    ProvidedLibraries = Set.ofList providedLibs
                    VectorEntries = Map.ofList entryList
                    RecoveryDirectory = onProject recoveryRaw
                    ToolDirectory = Toml.getString "embedded.tool_directory" doc |> Option.map onProject
                    Cpu = Toml.getString "embedded.cpu" doc
                    Features = features
                }
    }
