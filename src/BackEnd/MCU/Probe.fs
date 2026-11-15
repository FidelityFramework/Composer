/// Direct managed orchestration of the installed vendor SDK. No Python bridge,
/// C shim, generated command script, option-memory payload, or firmware update.
module BackEnd.MCU.Probe

open System
open System.IO
open System.Runtime.InteropServices
open System.Text
open System.Threading
open Core.Types.Pipeline
module J = Core.JsonEncoding

[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type private Call0 = delegate of unit -> int
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type private Call1 = delegate of int -> int
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type private OpenCall = delegate of unit -> nativeint
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type private CommandCall = delegate of nativeint * nativeint * int -> int
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type private ReadCall = delegate of uint32 * uint32 * nativeint * uint32 -> int
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type private DownloadCall = delegate of nativeint * uint32 -> int

let private export<'T when 'T :> Delegate> library name = Marshal.GetDelegateForFunctionPointer<'T>(NativeLibrary.GetExport(library, name))

let private mapList f items =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] items

type private Connection private (target: EmbeddedTarget, library: nativeint, initialOpened: bool) =
    let mutable opened = initialOpened
    let mutable disposed = false
    let call0 name = (export<Call0> library name).Invoke()
    let utf8 text action =
        let ptr = Marshal.StringToCoTaskMemUTF8 text
        try action ptr finally Marshal.FreeCoTaskMem ptr
    let command text : Result<unit, string> =
        let output = Marshal.AllocHGlobal 1024
        try
            Marshal.WriteByte(output, 0uy)
            let code = utf8 text (fun input -> (export<CommandCall> library "JLINKARM_ExecCommand").Invoke(input, output, 1024))
            if code < 0 then Error (sprintf "J-Link %s: %s" text (Marshal.PtrToStringUTF8 output))
            else Ok ()
        finally Marshal.FreeHGlobal output
    let read (address: uint32) (count: int) (width: int) : Result<byte array, string> =
        let buffer = Marshal.AllocHGlobal count
        try
            let got = (export<ReadCall> library "JLINKARM_ReadMemEx").Invoke(address, uint32 count, buffer, uint32 width)
            if got <> count then Error (sprintf "J-Link short read at 0x%X: %d/%d" address got count)
            else
                let bytes = Array.zeroCreate<byte> count
                Marshal.Copy(buffer, bytes, 0, count)
                Ok bytes
        finally Marshal.FreeHGlobal buffer
    let close () : Result<unit, string> =
        if disposed then Ok ()
        else
            let code = if opened then call0 "JLINKARM_Close" else 0
            NativeLibrary.Free library
            disposed <- true
            if code < 0 then Error (sprintf "J-Link close failed with code %d" code)
            else Ok ()
    static member Connect(target: EmbeddedTarget, programming: bool) : Result<Connection, string> =
        Target.requireProbeSupport target.Profile
        |> Result.bind (fun () -> Tools.probeLibrary target.ProbeLibrary)
        |> Result.bind (fun libPath ->
            let library = NativeLibrary.Load libPath
            let probe = new Connection(target, library, false)
            let initResult =
                probe.ExecCommand "SuppressGUI 1"
                |> Result.bind (fun () -> probe.ExecCommand "DisableAutoUpdateFW")
                |> Result.bind (fun () ->
                    let error = (export<OpenCall> library "JLINKARM_Open").Invoke()
                    if error <> 0n then Error (Marshal.PtrToStringUTF8 error)
                    else
                        probe.MarkOpened()
                        probe.ExecCommand ("device = " + if programming then target.Image.DebugDevice else "Cortex-M33")
                        |> Result.bind (fun () ->
                            if (export<Call1> library "JLINKARM_TIF_Select").Invoke(1) < 0 then Error "J-Link SWD unavailable"
                            elif (export<Call1> library "JLINKARM_SetSpeed").Invoke(4000) < 0 then Error "J-Link SWD speed selection failed"
                            elif (export<Call0> library "JLINKARM_Connect").Invoke() < 0 then Error "J-Link SWD connection failed"
                            else
                                probe.Read(uint32 target.Image.PartNumberAddress, 16, 4)
                                |> Result.bind (fun partBytes ->
                                    let part = Encoding.ASCII.GetString(partBytes).Trim()
                                    if part <> target.Image.PartNumber then Error ("Unexpected silicon part: " + part)
                                    else Ok ())))
            match initResult with
            | Ok () -> Ok probe
            | Error err ->
                match probe.Close() with
                | Ok () -> Error err
                | Error closeErr -> Error (err + "; " + closeErr))
    member private _.MarkOpened() = opened <- true
    member private _.ExecCommand(text: string) = command text
    member _.Read(address, count, width) : Result<byte array, string> = read address count width
    member _.Options() : Result<byte array, string> = read (uint32 target.Image.PreservedOptionAddress) target.Image.PreservedOptionBytes 4
    member _.Snapshot() : Result<Fidelity.Data.JSON.JsonValue, string> =
        read 0xe000ed00u 4 4
        |> Result.bind (fun cpuidBytes ->
        read 0xe000ed08u 4 4
        |> Result.bind (fun vtorBytes ->
        read (uint32 target.Image.PreservedOptionAddress) target.Image.PreservedOptionBytes 4
        |> Result.map (fun optBytes ->
            J.object [ "utc", J.timestamp DateTimeOffset.UtcNow; "part", J.text target.Image.PartNumber
                       "probe", J.uint64 (uint64 (uint32 (call0 "JLINKARM_GetSN")))
                       "halted", J.boolean (call0 "JLINKARM_IsHalted" <> 0)
                       "cpuid", J.uint64 (uint64 (BitConverter.ToUInt32(cpuidBytes)))
                       "vtor", J.uint64 (uint64 (BitConverter.ToUInt32(vtorBytes)))
                       "preservedOptions", J.text (Convert.ToHexStringLower(optBytes)) ])))
    member _.Reset() : Result<unit, string> =
        if call0 "JLINKARM_Reset" < 0 then Error "J-Link reset failed"
        elif call0 "JLINKARM_Go" < 0 then Error "J-Link go failed"
        else Ok ()
    member _.Download(path) : Result<unit, string> =
        Layout.origin target.Flash
        |> Result.bind (fun flashOrigin ->
            if call0 "JLINKARM_Halt" < 0 then Error "Cannot halt before code download"
            else
                let result = utf8 path (fun ptr -> (export<DownloadCall> library "JLINK_DownloadFile").Invoke(ptr, uint32 flashOrigin))
                if result < 0 then Error "J-Link code-flash download failed"
                else Ok ())
    member _.Close() : Result<unit, string> = close ()
    interface IDisposable with
        member _.Dispose() =
            match close () with
            | Ok () -> ()
            | Error err -> Console.Error.WriteLine("J-Link close failure during dispose: " + err)

type private ResultBuilder() =
    member _.Return(x: 'T) : Result<'T, string> = Ok x
    member _.ReturnFrom(m: Result<'T, string>) : Result<'T, string> = m
    member _.Bind(m: Result<'T, string>, f: 'T -> Result<'U, string>) : Result<'U, string> = Result.bind f m
    member _.Zero() : Result<unit, string> = Ok ()

let private result = ResultBuilder()
let private ioOp (f: unit -> 'T) : Result<'T, string> =
    try Ok (f ())
    with
    | :? IOException | :? UnauthorizedAccessException | :? ArgumentException | :? NotSupportedException as ex -> Error ex.Message

let private readImage (probe: Connection) address size : Result<byte array, string> =
    let offsets = [ for offset in 0 .. 65536 .. size - 1 -> offset ]
    offsets
    |> mapList (fun offset -> probe.Read(address + uint32 offset, min 65536 (size - offset), 1))
    |> Result.map Array.concat

let private validateRecovery (target: EmbeddedTarget) : Result<unit, string> =
    result {
        let! flashOrigin = Layout.origin target.Flash
        let! manifestText = ioOp (fun () -> File.ReadAllText(Path.Combine(target.RecoveryDirectory, "manifest.json")))
        let! root = J.tryParse manifestText
        let! part = J.tryField "part" root |> Result.bind J.tryAsText
        if part <> target.Image.PartNumber then
            return! Error "Recovery image belongs to another part"
        else
            let! regions = J.tryField "regions" root |> Result.bind J.tryAsArray
            let! decodedRegions =
                regions
                |> mapList (fun region ->
                    result {
                        let! name = J.tryField "file" region |> Result.bind J.tryAsText
                        if Path.GetFileName name <> name then
                            return! Error "Invalid recovery filename"
                        else
                            let! expectedBytes = J.tryField "bytes" region |> Result.bind J.tryAsInt32
                            let! expectedSha = J.tryField "sha256" region |> Result.bind J.tryAsText
                            let! bytes = ioOp (fun () -> File.ReadAllBytes(Path.Combine(target.RecoveryDirectory, name)))
                            if bytes.Length <> expectedBytes || Tools.sha256 bytes <> expectedSha then
                                return! Error ("Invalid recovery hash/extent: " + name)
                            elif name = "code-flash.bin" then
                                let! baseAddr = J.tryField "base" region |> Result.bind J.tryAsInt64
                                let! expectedInt64 = J.tryField "bytes" region |> Result.bind J.tryAsInt64
                                return Some (baseAddr, expectedInt64)
                            else
                                return None
                    })
            if not (decodedRegions |> List.exists (function Some (baseAddr, bytesLen) -> baseAddr = flashOrigin && bytesLen = target.Flash.Capacity | None -> false)) then
                return! Error "Recovery manifest must contain the complete original code flash"
            else
                return ()
    }

let private currentImage (target: EmbeddedTarget) elfPath : Result<byte array * Map<string, uint32>, string> =
    result {
        let! evidenceText = ioOp (fun () -> File.ReadAllText(Path.ChangeExtension(elfPath, "build-evidence.json")))
        let! e = J.tryParse evidenceText
        let! orchestrator = J.tryField "orchestrator" e |> Result.bind J.tryAsText
        let! platform = J.tryField "platform" e |> Result.bind J.tryAsText
        if orchestrator <> "Composer" || platform <> target.PlatformId then
            return! Error "Build with Composer before using this artifact"
        else
            let! elf = ioOp (fun () -> File.ReadAllBytes elfPath)
            let! binary = ioOp (fun () -> File.ReadAllBytes(Path.ChangeExtension(elfPath, "bin")))
            let! expectedSha = J.tryField "sha256" e |> Result.bind J.tryAsText
            let! expectedBinSha = J.tryField "binarySha256" e |> Result.bind J.tryAsText
            let! expectedBinBytes = J.tryField "binaryBytes" e |> Result.bind J.tryAsInt32
            if Tools.sha256 elf <> expectedSha || Tools.sha256 binary <> expectedBinSha || binary.Length <> expectedBinBytes then
                return! Error "Image changed since Composer verified it; rebuild before deployment"
            else
                let! symbolsText = ioOp (fun () -> File.ReadAllText(Path.ChangeExtension(elfPath, "symbols.txt")))
                let! table = Image.symbols symbolsText
                do! Image.verify target elf binary table
                return binary, table
    }

let deploy (target: EmbeddedTarget) elfPath : Result<unit, string> =
    Target.requireProbeSupport target.Profile
    |> Result.bind (fun () -> validateRecovery target)
    |> Result.bind (fun () -> currentImage target elfPath)
    |> Result.bind (fun (binary, _) ->
    Layout.origin target.Flash
    |> Result.bind (fun flashOrigin ->
    Connection.Connect(target, true)
    |> Result.bind (fun probe ->
        use probe = probe
        probe.Options()
        |> Result.bind (fun before ->
        probe.Download(Path.ChangeExtension(elfPath, "bin"))
        |> Result.bind (fun () ->
        readImage probe (uint32 flashOrigin) binary.Length
        |> Result.bind (fun readback ->
            if readback <> binary then Error "Code-flash readback differs; target left halted"
            else
                probe.Options()
                |> Result.bind (fun afterOptions ->
                    if afterOptions <> before then Error "Preserved options changed; target left halted"
                    else
                        probe.Reset()
                        |> Result.bind (fun () ->
                        probe.Snapshot()
                        |> Result.map (fun snap ->
                            Tools.writeJson (Path.ChangeExtension(elfPath, "deployment.json"))
                                (J.object [ "binarySha256", J.text (Tools.sha256 binary); "readbackVerified", J.boolean true
                                            "optionsUnchanged", J.boolean true; "board", snap ])
                            printfn "Composer deployed and readback-verified %d code bytes; reset and running" binary.Length))))))
        |> fun outcome ->
            match probe.Close() with
            | Ok () -> outcome
            | Error closeErr ->
                match outcome with
                | Error err -> Error (err + "; " + closeErr)
                | Ok () -> Error closeErr)))

let device action seconds (target: EmbeddedTarget) elfPath : Result<unit, string> =
    Target.requireProbeSupport target.Profile
    |> Result.bind (fun () ->
        if not (List.contains action ["inspect";"watch";"capture";"reset";"restore"]) then
            Error "Device action must be inspect, watch, capture, reset or restore"
        else
            (if action = "restore" then validateRecovery target else Ok ())
            |> Result.bind (fun () ->
                if action = "watch" then currentImage target elfPath |> Result.map Some
                else Ok None)
            |> Result.bind (fun current ->
            Layout.origin target.Flash
            |> Result.bind (fun flashOrigin ->
            Layout.origin target.Ram
            |> Result.bind (fun ramOrigin ->
            Connection.Connect(target, (action = "restore"))
            |> Result.bind (fun probe ->
                use probe = probe
                let actionResult =
                    match action with
                    | "capture" ->
                        Directory.CreateDirectory target.RecoveryDirectory |> ignore
                        let regions = [ "code-flash", flashOrigin, int target.Flash.Capacity
                                        "watchdog-options", target.Image.PreservedOptionAddress, target.Image.PreservedOptionBytes ]
                        regions
                        |> mapList (fun (name, address, size) ->
                            readImage probe (uint32 address) size
                            |> Result.bind (fun bytes ->
                            readImage probe (uint32 address) size
                            |> Result.bind (fun secondRead ->
                                if secondRead <> bytes then Error ("Unstable recovery read: " + name)
                                else
                                    let path = Path.Combine(target.RecoveryDirectory, name + ".bin")
                                    if File.Exists path && File.ReadAllBytes path <> bytes then
                                        Error "Refusing to overwrite an earlier recovery image; select a different embedded.recovery directory"
                                    else
                                        Ok (path, bytes, J.object [ "file", J.text (name + ".bin"); "base", J.int64 address; "bytes", J.integer size; "sha256", J.text (Tools.sha256 bytes) ]))))
                        |> Result.map (fun captured ->
                            for path, bytes, _ in captured do File.WriteAllBytes(path, bytes)
                            Tools.writeJson (Path.Combine(target.RecoveryDirectory,"manifest.json"))
                                (J.object [ "part", J.text target.Image.PartNumber; "capturedUtc", J.timestamp DateTimeOffset.UtcNow
                                            "regions", captured |> List.toArray |> J.array (fun (_,_,row) -> row)
                                            "dataFlash", J.text "Not modified or backed up; erased reads are undefined (RA6M5 HW 50.16.2)." ])
                            printfn "Original code flash and option snapshot captured and double-read-verified")
                    | "restore" ->
                        let path = Path.Combine(target.RecoveryDirectory,"code-flash.bin")
                        let bytes = File.ReadAllBytes path
                        probe.Options()
                        |> Result.bind (fun options ->
                        probe.Download path
                        |> Result.bind (fun () ->
                        readImage probe (uint32 flashOrigin) bytes.Length
                        |> Result.bind (fun readback ->
                        probe.Options()
                        |> Result.bind (fun afterOptions ->
                            if readback <> bytes || afterOptions <> options then
                                Error "Restore verification failed; target left halted"
                            else
                                probe.Reset()
                                |> Result.map (fun () ->
                                    printfn "Original code restored and readback-verified; option memory unchanged")))))
                    | "reset" -> probe.Reset()
                    | "watch" ->
                        let binary, table = current.Value
                        readImage probe (uint32 flashOrigin) binary.Length
                        |> Result.bind (fun readback ->
                            if readback <> binary then Error "Board differs from the current verified image"
                            else
                                [ 1 .. max 1 (min 60 seconds) ]
                                |> mapList (fun _ ->
                                    target.WatchSymbols
                                    |> Map.toList
                                    |> mapList (fun (name, count) ->
                                        match Map.tryFind name table with
                                        | None -> Error ("Missing watch symbol: " + name)
                                        | Some address ->
                                            if int64 address < ramOrigin || int64 address + int64 (4 * count) > ramOrigin + target.Ram.Capacity then
                                                Error "Watch must stay within declared SRAM"
                                            else
                                                probe.Read(address, count * 4, 4)
                                                |> Result.map (fun bytes ->
                                                    name, ([| for i in 0 .. count - 1 -> BitConverter.ToUInt32(bytes, 4*i) |] |> J.array (uint64 >> J.uint64))))
                                    |> Result.bind (fun watchFields ->
                                        probe.Snapshot()
                                        |> Result.map (fun snap ->
                                            printfn "%s" (J.object [ "board", snap; "watches", J.object watchFields ] |> J.serialize)
                                            Thread.Sleep 1000)))
                                |> Result.map ignore)
                    | _ -> Ok ()
                actionResult
                |> Result.bind (fun () ->
                    if action <> "watch" then
                        probe.Snapshot()
                        |> Result.map (fun snap -> printfn "%s" (snap |> J.serialize))
                    else Ok ())
                |> fun outcome ->
                    match probe.Close() with
                    | Ok () -> outcome
                    | Error closeErr ->
                        match outcome with
                        | Error err -> Error (err + "; " + closeErr)
                        | Ok () -> Error closeErr)))))
