module BackEnd.MCU.Image

open System
open System.IO
open System.Text.RegularExpressions
open System.Buffers.Binary
open Core.Types.Pipeline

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
    Regex.Matches(text, @"(?m)^([0-9a-fA-F]+)\s+\w\s+(\S+)$") |> Seq.cast<Match> |> Seq.toList |> loop []

let verify (target: EmbeddedTarget) (elf: byte array) (image: byte array) table : Result<unit, string> =
    result {
        let! ramOrigin = Layout.origin target.Ram
        let! flashOrigin = Layout.origin target.Flash
        let word offset = BinaryPrimitives.ReadUInt32LittleEndian(image.AsSpan(offset, 4))
        if image.Length < target.Vectors.Layout.Size || int64 image.Length > target.Flash.Capacity then
            return! Error "Invalid flash image extent"
        elif elf.Length < 52 || elf.[0..5] <> [|127uy;69uy;76uy;70uy;1uy;1uy|] || BinaryPrimitives.ReadUInt16LittleEndian(elf.AsSpan(18,2)) <> 40us then
            return! Error "Expected little-endian ELF32 ARM image"
        elif target.Profile = CortexMProfile.Stm32H747HardFloat && BinaryPrimitives.ReadUInt32LittleEndian(elf.AsSpan(36,4)) &&& 0x600u <> 0x400u then
            return! Error "STM32H747 requires an ELF image marked for the hard-float procedure-call ABI"
        elif word 0 <> uint32 (ramOrigin + target.Ram.Capacity) || word 0 % 8u <> 0u then
            return! Error "Bad initial MSP"
        elif BinaryPrimitives.ReadUInt32LittleEndian(elf.AsSpan(24,4)) <> word 4 then
            return! Error "ELF entry and reset vector disagree"
        else
            let handlerError =
                target.VectorHandlers
                |> Seq.tryPick (fun (KeyValue(slot, name)) ->
                    match Map.tryFind name table with
                    | None -> Some ("Missing vector handler: " + name)
                    | Some address when word (4 * slot) <> (address ||| 1u) ->
                        Some (sprintf "Wrong vector %d: %s" slot name)
                    | _ -> None)
            match handlerError with
            | Some err -> return! Error err
            | None ->
                let slotError =
                    [ 1 .. target.Vectors.Layout.Size / 4 - 1 ]
                    |> List.tryPick (fun slot ->
                        let value = word (4 * slot)
                        if List.contains slot (Target.reservedVectorSlots target.Profile) then
                            if value <> 0u then Some (sprintf "Reserved vector %d must be zero" slot) else None
                        elif value &&& 1u = 0u || int64 (value &&& ~~~1u) < flashOrigin || int64 (value &&& ~~~1u) >= flashOrigin + int64 image.Length then
                            Some (sprintf "Invalid Thumb vector %d" slot)
                        else None)
                match slotError with
                | Some err -> return! Error err
                | None -> return ()
    }

let private verifyM7Attributes path (report: string) : Result<unit, string> =
    [ "ARMv7E-M", @"Tag_CPU_arch:\s+v7E-M\b"
      "FPv5-D16", @"Tag_FP_arch:\s+FPv5/FP-D16 for ARMv8\b"
      "VFP argument registers", @"Tag_ABI_VFP_args:\s+VFP registers\b" ]
    |> List.tryPick (fun (label, pattern) ->
        if not (Regex.IsMatch(report, pattern)) then Some (sprintf "STM32H747 object %s does not declare %s" path label)
        else None)
    |> function
        | Some err -> Error err
        | None -> Ok ()

let build llPath (ctx: BackEndContext) (target: EmbeddedTarget) : Result<string, string> =
    result {
        let elfPath = Path.GetFullPath ctx.OutputPath
        let outDir = Path.GetDirectoryName elfPath
        let boot = Path.Combine(outDir, "boot")
        let artifact ext = Path.ChangeExtension(elfPath, ext)
        let evidencePath = artifact "build-evidence.json"
        // A failed attempt must not leave an older build marked eligible for deploy.
        if File.Exists evidencePath then File.Delete evidencePath
        let triple, cpu, floatAbi = Target.triple target.Profile, Target.cpu target.Profile, Target.floatAbi target.Profile
        if ctx.TargetTripleOverride <> Some triple || ctx.TargetPointerBits <> Some 32 || ctx.TargetCpu <> Some cpu then
            return! Error "Cortex-M image target must agree with the declared triple, CPU and 32-bit pointers"
        elif ctx.NativeLink <> NativeLinkOptions.Empty then
            return! Error "The MCU image backend owns linking; remove hosted link overrides"
        elif not (Set.isSubset ctx.ExternLibraries target.ProvidedLibraries) then
            return! Error (sprintf "Unprovided MCU native libraries: [%s]" (Set.difference ctx.ExternLibraries target.ProvidedLibraries |> Set.toList |> String.concat "; "))
        else
            do! Layout.generate target boot
            let text = File.ReadAllText llPath
            let signature = Regex.Match(text, @"define i32 @main\(([^)]*)\)")
            if not signature.Success || (signature.Groups.[1].Value.Split(',') |> Array.map (fun p -> p.Trim().Split(' ').[0])) <> [|"ptr";"ptr";"i32";"i32";"i32"|] then
                return! Error "Clef entry ABI changed: review the owned startup adapter before linking"
            elif not (text.Contains("target triple = \"" + triple + "\"")) then
                return! Error "Missing pre-lowering MCU target selection"
            else
                let run tool args = Tools.run ctx.NativeTools tool args None |> Result.map ignore
                let! binutils = Tools.armToolDirectory target.ToolDirectory
                let tool name = Path.Combine(binutils, "arm-none-eabi-" + name)
                let optimized = artifact "ll"
                do! run "opt" ["-S"; "-passes=default<O2>"; llPath; "-o"; optimized]
                if Regex.IsMatch(File.ReadAllText optimized, @"\b(?:invoke|landingpad|resume)\b") then
                    return! Error "This MCU profile has no exception unwinder"
                else
                    let obj = artifact "o"
                    let features, fpu =
                        match target.Profile with
                        | CortexMProfile.CortexM33SoftFloat -> [], []
                        | CortexMProfile.Stm32H747HardFloat -> ["-mattr=+fp-armv8d16,+fp64,-neon"], ["-mfpu=fpv5-d16"]
                    do! run "llc" (["-mtriple=" + triple; "-mcpu=" + cpu; "-float-abi=" + floatAbi; "-O=2"; "-filetype=obj"; optimized; "-o"; obj] @ features)
                    let startup = Path.Combine(boot, "startup.o")
                    do! run (tool "as") (["-mcpu=" + cpu; "-mthumb"; "-mfloat-abi=" + floatAbi; "-I"; boot; target.StartupSource; "-o"; startup] @ fpu)
                    do!
                        if target.Profile = CortexMProfile.Stm32H747HardFloat then
                            result {
                                let! objReport = Tools.run ctx.NativeTools (tool "readelf") ["-A"; obj] None
                                do! verifyM7Attributes obj objReport
                                let! startupReport = Tools.run ctx.NativeTools (tool "readelf") ["-A"; startup] None
                                do! verifyM7Attributes startup startupReport
                            }
                        else Ok ()
                    do! run "ld.lld" ["--static"; "--fatal-warnings"; "--gc-sections"; "--entry=" + target.Image.EntrySymbol; "-T"; Path.Combine(boot,"memory.ld"); "-Map=" + artifact "map"; startup; obj; "-o"; elfPath]
                    let binary = artifact "bin"
                    do! run (tool "objcopy") ["-O"; "binary"; elfPath; binary]
                    let! _ = Tools.run ctx.NativeTools (tool "objdump") ["-d"; elfPath] (Some (artifact "disassembly.txt"))
                    let! report = Tools.run ctx.NativeTools (tool "readelf") ["-h";"-l";"-S";"-A";elfPath] (Some (artifact "elf-report.txt"))
                    do!
                        if target.Profile = CortexMProfile.Stm32H747HardFloat then verifyM7Attributes elfPath report
                        else Ok ()
                    let! undefined = Tools.run ctx.NativeTools (tool "nm") ["--undefined-only";elfPath] None
                    if not (String.IsNullOrWhiteSpace undefined) then
                        return! Error ("Unresolved MCU symbols: " + undefined)
                    else
                        let! symOut = Tools.run ctx.NativeTools (tool "nm") ["-n";elfPath] (Some (artifact "symbols.txt"))
                        let! table = symbols symOut
                        let image, elf = File.ReadAllBytes binary, File.ReadAllBytes elfPath
                        do! verify target elf image table
                        Tools.writeJson evidencePath
                            (Core.JsonEncoding.object [
                                "artifact", Core.JsonEncoding.text (Path.GetFileName elfPath)
                                "sha256", Core.JsonEncoding.text (Tools.sha256 elf); "binarySha256", Core.JsonEncoding.text (Tools.sha256 image)
                                "binaryBytes", Core.JsonEncoding.integer image.Length; "vectorCount", Core.JsonEncoding.integer (target.Vectors.Layout.Size / 4)
                                "stackBytes", Core.JsonEncoding.integer target.Image.StackBytes; "targetTriple", Core.JsonEncoding.text triple
                                "cpu", Core.JsonEncoding.text cpu; "floatAbi", Core.JsonEncoding.text floatAbi
                                "platform", Core.JsonEncoding.text target.PlatformId; "orchestrator", Core.JsonEncoding.text "Composer"
                                "unresolvedSymbols", Core.JsonEncoding.list Core.JsonEncoding.text []
                                "boardExecution", Core.JsonEncoding.text "not established by this build" ])
                        printfn "MCU image verified: %d bytes, %d vectors; BAREWire layout and entry ABI passed" image.Length (target.Vectors.Layout.Size / 4)
                        return elfPath
    }
