/// Build a ROM-loadable ESP32-S3 image from Clef-generated LLVM IR.
///
/// The shape follows Image.fs deliberately: optimize, refuse constructs this
/// profile cannot support, assemble the owned startup, link with a generated
/// script, verify the result against the declarations, then write build
/// evidence. What differs is every check's content, and the toolchain.
///
/// Toolchain note. Per Farscape's toolchain-sovereignty division, clang is
/// confined to Farscape's offline archive production and takes no part in
/// lowering. This path therefore uses `opt`, `llc`, `llvm-mc` and `ld.lld`
/// only -- `llvm-mc` rather than clang's integrated assembler for the startup
/// source, and an in-process image writer rather than esptool.
///
/// STATUS: unexercised. No Xtensa-capable LLVM is installed, so this has never
/// been run end to end. The ELF segment reader and the image writer it feeds
/// are tested independently; the subprocess sequence is not.
module BackEnd.MCU.XtensaImage

open System
open System.IO
open System.Buffers.Binary
open System.Text.RegularExpressions
open Core.Types.Pipeline

/// EM_XTENSA. Image.fs checks for 40 (EM_ARM) in the same position.
[<Literal>]
let ElfMachineXtensa = 94

/// PT_LOAD
[<Literal>]
let private ProgramTypeLoad = 1u

type private ResultBuilder() =
    member _.Bind(x, f) = Result.bind f x
    member _.Return(x) = Ok x
    member _.ReturnFrom(x) = x
    member _.Zero() = Ok ()
    member _.Delay(f: unit -> Result<'a, 'e>) = f
    member _.Run(f: unit -> Result<'a, 'e>) = f ()
    member _.Combine(r: Result<unit, 'e>, f: unit -> Result<'a, 'e>) =
        match r with
        | Ok () -> f ()
        | Error e -> Error e

let private result = ResultBuilder()

let symbols (text: string) : Result<Map<string, uint32>, string> =
    let rec loop acc (matches: Match list) =
        match matches with
        | [] -> Ok (Map.ofList acc)
        | m :: rest ->
            match UInt32.TryParse(m.Groups.[1].Value, Globalization.NumberStyles.HexNumber, Globalization.CultureInfo.InvariantCulture) with
            | true, addr -> loop ((m.Groups.[2].Value, addr) :: acc) rest
            | false, _ -> Error (sprintf "Malformed symbol address '%s' for '%s'" m.Groups.[1].Value m.Groups.[2].Value)
    Regex.Matches(text, @"(?m)^([0-9a-fA-F]+)\s+\w\s+(\S+)$")
    |> Seq.cast<Match>
    |> Seq.toList
    |> loop []

/// One loadable piece of a linked ELF32: where it goes and what goes there.
type LoadSegment = {
    VirtualAddress: uint32
    /// Bytes present in the file. A segment whose memory size exceeds this has
    /// a zero-fill tail (.bss), which an ESP image must not try to carry.
    FileBytes: int
    MemoryBytes: int
    FileOffset: int
    Data: byte array
}

/// The machine check is separate from the segment reader so that the reader is
/// architecture-neutral and can be exercised against any ELF32 LE file.
let requireXtensaElf (elf: byte array) : Result<unit, string> =
    if elf.Length < 52 then Error "Truncated ELF header"
    else
        let machine = int (BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan(elf).Slice(18, 2)))
        if machine <> ElfMachineXtensa then
            Error (sprintf "Expected ELF32 Xtensa (machine %d), got %d" ElfMachineXtensa machine)
        else Ok ()

/// Read the ELF32 little-endian program headers. The ESP image's segments are
/// exactly the PT_LOAD segments, so this is the projection rather than a
/// flattened `objcopy -O binary`, which would lose the load addresses the ROM
/// loader needs.
let readLoadSegments (elf: byte array) : Result<LoadSegment list, string> =
    if elf.Length < 52 then Error "Truncated ELF header"
    elif elf.[0..3] <> [| 0x7Fuy; 0x45uy; 0x4Cuy; 0x46uy |] then Error "Not an ELF file"
    elif elf.[4] <> 1uy then Error "Expected ELF32"
    elif elf.[5] <> 1uy then Error "Expected little-endian ELF"
    else
        let u16 offset = int (BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan(elf).Slice(offset, 2)))
        let u32 offset = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(elf).Slice(offset, 4))
        let programHeaderOffset = int (u32 28)
        let entrySize, count = u16 42, u16 44
        if entrySize < 32 then Error (sprintf "Unexpected program header size %d" entrySize)
        else
            let rec loop i acc =
                if i = count then Ok (List.rev acc)
                else
                    let header = programHeaderOffset + i * entrySize
                    if header + 32 > elf.Length then Error "Truncated program header table"
                    elif u32 header = ProgramTypeLoad then
                        let fileOffset = int (u32 (header + 4))
                        let virtualAddress = u32 (header + 8)
                        let fileBytes = int (u32 (header + 16))
                        let memoryBytes = int (u32 (header + 20))
                        if fileOffset + fileBytes > elf.Length then
                            Error (sprintf "PT_LOAD at 0x%08X runs past the file" virtualAddress)
                        else
                            let seg = { VirtualAddress = virtualAddress
                                        FileBytes = fileBytes
                                        MemoryBytes = memoryBytes
                                        FileOffset = fileOffset
                                        Data = elf.[fileOffset .. fileOffset + fileBytes - 1] }
                            loop (i + 1) (seg :: acc)
                    else
                        loop (i + 1) acc
            loop 0 []

/// Check a linked ELF and its container against the declarations.
let verify (target: XtensaTarget) (elf: byte array) (image: byte array) (table: Map<string, uint32>) : Result<EspImage.Parsed, string> =
    result {
        let! windows = XtensaLayout.windows target
        do! requireXtensaElf elf
        let! segments = readLoadSegments elf
        if List.isEmpty segments then
            return! Error "Linked image has no loadable segments"
        else
            let inWindow (address: int64) (length: int64) =
                let within origin extent = address >= origin && address + length <= origin + extent
                within windows.IramOrigin windows.IramBytes || within windows.DramOrigin windows.DramBytes
            let segError =
                segments
                |> List.tryPick (fun segment ->
                    if segment.FileBytes > 0 && not (inWindow (int64 segment.VirtualAddress) (int64 segment.FileBytes)) then
                        Some (sprintf "Loadable segment at 0x%08X (%d bytes) lies outside the declared IRAM and DRAM windows"
                            segment.VirtualAddress segment.FileBytes)
                    elif segment.MemoryBytes > segment.FileBytes && segment.FileBytes > 0 then
                        Some (sprintf "Segment at 0x%08X declares %d bytes in memory but %d in the file; the ROM loader does not zero-fill, so .bss must be a separate NOLOAD section that startup clears"
                            segment.VirtualAddress segment.MemoryBytes segment.FileBytes)
                    else None)
            match segError with
            | Some err -> return! Error err
            | None ->
                let vectorSize = target.Vectors.Layout.Size
                match segments |> List.tryFind (fun s -> int64 s.VirtualAddress = windows.IramOrigin) |> Option.map _.VirtualAddress with
                | None -> return! Error "No loadable segment begins at the instruction window's origin, where the vector block belongs"
                | Some vectorAddress ->
                    if vectorAddress % uint32 target.Image.VectorAlignment <> 0u then
                        return! Error (sprintf "Vector block at 0x%08X is not %d-byte aligned; VECBASE ignores those low bits"
                            vectorAddress target.Image.VectorAlignment)
                    else
                        let entryError =
                            target.VectorEntries
                            |> Seq.tryPick (fun (KeyValue(name, handler)) ->
                                match Map.tryFind name XtensaTarget.vectorOffsets with
                                | None -> Some (sprintf "Unknown vector entry '%s'" name)
                                | Some offset ->
                                    match Map.tryFind handler table with
                                    | None -> Some (sprintf "Missing vector handler symbol: %s" handler)
                                    | Some address when address < vectorAddress || address >= vectorAddress + uint32 vectorSize ->
                                        Some (sprintf "Vector handler %s at 0x%08X lies outside the %d-byte vector block at 0x%08X"
                                            handler address vectorSize vectorAddress)
                                    | Some address when address <> vectorAddress + uint32 offset ->
                                        Some (sprintf "Vector entry '%s' must be at VECBASE+0x%03X (0x%08X); %s is at 0x%08X"
                                            name offset (vectorAddress + uint32 offset) handler address)
                                    | _ -> None)
                        match entryError with
                        | Some err -> return! Error err
                        | None ->
                            let elfEntry = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(elf).Slice(24, 4))
                            match Map.tryFind target.Image.EntrySymbol table with
                            | None -> return! Error (sprintf "Missing entry symbol: %s" target.Image.EntrySymbol)
                            | Some entrySymbol ->
                                if elfEntry <> entrySymbol then
                                    return! Error (sprintf "ELF entry 0x%08X disagrees with %s at 0x%08X" elfEntry target.Image.EntrySymbol entrySymbol)
                                else
                                    let! parsed = EspImage.verify image
                                    if parsed.EntryAddress <> elfEntry then
                                        return! Error (sprintf "Image header entry 0x%08X disagrees with the ELF entry 0x%08X" parsed.EntryAddress elfEntry)
                                    elif parsed.ChipId <> target.Image.ChipId then
                                        return! Error (sprintf "Image header chip id %d disagrees with the declared %d" parsed.ChipId target.Image.ChipId)
                                    elif int64 image.Length > target.FlashStore.Capacity then
                                        return! Error (sprintf "Image is %d bytes; the declared flash store holds %d" image.Length target.FlashStore.Capacity)
                                    else
                                        return parsed
    }

let build llPath (ctx: BackEndContext) (target: XtensaTarget) : Result<string, string> =
    result {
        let core = target.Image
        if ctx.TargetPointerBits <> Some 32 then
            return! Error "The Xtensa image target is 32-bit"
        else
            match ctx.TargetTripleOverride with
            | None -> return! Error "The Xtensa image target requires a declared triple"
            | Some triple ->
                if not (triple.StartsWith("xtensa", StringComparison.Ordinal)) then
                    return! Error (sprintf "The Xtensa image backend was given the triple '%s'" triple)
                elif ctx.NativeLink <> NativeLinkOptions.Empty then
                    return! Error "The MCU image backend owns linking; remove hosted link overrides"
                elif not (Set.isSubset ctx.ExternLibraries target.ProvidedLibraries) then
                    return! Error (sprintf "Unprovided MCU native libraries: [%s]" (Set.difference ctx.ExternLibraries target.ProvidedLibraries |> Set.toList |> String.concat "; "))
                else
                    let elfPath = Path.GetFullPath ctx.OutputPath
                    let outDir = Path.GetDirectoryName elfPath
                    let boot = Path.Combine(outDir, "boot")
                    let artifact ext = Path.ChangeExtension(elfPath, ext)
                    let evidencePath = artifact "build-evidence.json"
                    if File.Exists evidencePath then File.Delete evidencePath

                    let! _ = XtensaLayout.generate target boot
                    let text = File.ReadAllText llPath
                    if not (text.Contains(sprintf "target triple = \"%s\"" triple)) then
                        return! Error (sprintf "Missing pre-lowering target selection for %s" triple)
                    else
                        let tool name =
                            match target.ToolDirectory with
                            | Some directory -> Path.Combine(directory, name)
                            | None -> name
                        let run name args = Tools.run ctx.NativeTools (tool name) args None |> Result.map ignore

                        let optimized = artifact "ll"
                        do! run "opt" [ "-S"; "-passes=default<O2>"; llPath; "-o"; optimized ]
                        if Regex.IsMatch(File.ReadAllText optimized, @"\b(?:invoke|landingpad|resume)\b") then
                            return! Error "This MCU profile has no exception unwinder"
                        else
                            let! selection =
                                match target.Features, target.Cpu with
                                | _ :: _ as features, _ -> Ok [ "-mattr=" + String.Join(",", features |> List.map (fun f -> "+" + f)) ]
                                | [], Some cpu -> Ok [ "-mcpu=" + cpu ]
                                | [], None -> Error "Declare either a CPU model or the -mattr features for this Xtensa part"
                            let assembly = artifact "s"
                            do! run "llc" ([ "-mtriple=" + triple ] @ selection @ [ "-O=2"; "-filetype=asm"; optimized; "-o"; assembly ])
                            let obj = artifact "o"
                            do! run "llvm-mc" ([ "-triple=" + triple ] @ selection @ [ "-filetype=obj"; assembly; "-o"; obj ])
                            let startup = Path.Combine(boot, "startup.o")
                            do! run "llvm-mc" ([ "-triple=" + triple ] @ selection @
                                               [ "-filetype=obj"; "-I"; boot; target.StartupSource; "-o"; startup ])
                            do! run "ld.lld" [ "--static"; "--fatal-warnings"; "--gc-sections"
                                               "--entry=" + core.EntrySymbol
                                               "-T"; Path.Combine(boot, "memory.ld")
                                               "-Map=" + artifact "map"
                                               startup; obj; "-o"; elfPath ]
                            let! _ = Tools.run ctx.NativeTools (tool "llvm-objdump") [ "-d"; elfPath ] (Some (artifact "disassembly.txt"))
                            let! _ = Tools.run ctx.NativeTools (tool "llvm-readelf") [ "-h"; "-l"; "-S"; elfPath ] (Some (artifact "elf-report.txt"))
                            let! undefined = Tools.run ctx.NativeTools (tool "llvm-nm") [ "--undefined-only"; elfPath ] None
                            if not (String.IsNullOrWhiteSpace undefined) then
                                return! Error ("Unresolved MCU symbols: " + undefined)
                            else
                                let! symOut = Tools.run ctx.NativeTools (tool "llvm-nm") [ "-n"; elfPath ] (Some (artifact "symbols.txt"))
                                let! table = symbols symOut
                                let elf = File.ReadAllBytes elfPath
                                let! loadSegments = readLoadSegments elf
                                let header: EspImage.Header = {
                                    EntryAddress = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(elf).Slice(24, 4))
                                    ChipId = core.ChipId
                                    MinChipRevFull = core.MinChipRevFull
                                    MaxChipRevFull = core.MaxChipRevFull
                                    SpiMode = core.SpiMode
                                    SpiSpeed = core.SpiSpeed
                                    SpiSize = core.SpiSize
                                    HashAppended = core.HashAppended <> 0
                                }
                                let! image =
                                    loadSegments
                                    |> List.filter (fun s -> s.FileBytes > 0)
                                    |> List.map (fun s -> { EspImage.LoadAddress = s.VirtualAddress; EspImage.Data = s.Data })
                                    |> EspImage.build header
                                let binary = artifact "bin"
                                File.WriteAllBytes(binary, image)
                                let! parsed = verify target elf image table
                                Tools.writeJson evidencePath
                                    (Core.JsonEncoding.object [
                                        "artifact", Core.JsonEncoding.text (Path.GetFileName elfPath)
                                        "sha256", Core.JsonEncoding.text (Tools.sha256 elf); "binarySha256", Core.JsonEncoding.text (Tools.sha256 image)
                                        "binaryBytes", Core.JsonEncoding.integer image.Length; "segmentCount", Core.JsonEncoding.integer parsed.SegmentCount
                                        "entryAddress", Core.JsonEncoding.text (sprintf "0x%08X" parsed.EntryAddress)
                                        "chipId", Core.JsonEncoding.uint64 (uint64 parsed.ChipId)
                                        "vectorBytes", Core.JsonEncoding.integer target.Vectors.Layout.Size; "stackBytes", Core.JsonEncoding.integer core.StackBytes
                                        "platform", Core.JsonEncoding.text target.PlatformId; "orchestrator", Core.JsonEncoding.text "Composer"
                                        "unresolvedSymbols", Core.JsonEncoding.list Core.JsonEncoding.text []
                                        "toolchain", Core.JsonEncoding.text "llvm (opt/llc/llvm-mc/ld.lld); no clang in the lowering path"
                                        "boardExecution", Core.JsonEncoding.text "not established by this build" ])
                                printfn "ESP image verified: %d bytes, %d segments, %d-byte vector block; BAREWire layout and SRAM partition passed"
                                    image.Length parsed.SegmentCount (target.Vectors.Layout.Size)
                                return elfPath
    }
