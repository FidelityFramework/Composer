/// Warm Resident Build Daemon (`composer daemon`) over local Named Pipes.
///
/// Keeps the entire PHG compiler stack hot in memory across invocations:
///   - Pooled `ClefCompilerService.NativeTypeChecker.CompilerWorkspace` (zero prelude re-interning)
///   - Pooled `Fidelity.PHG.Mlir.PhgMlirEmitter.MlirEmitterWorkspace` (zero buffer reallocs)
///   - Pre-loaded `LLVM-C.dll` + cached function delegates + initialized X86 targets
///   - Persistent warm `cvc5-1.3.0` stdin/stdout session (`(reset)` + `(echo)` framing)
///
/// Protocol (length-prefixed UTF-8 frames over `\\.\pipe\composer-phg-daemon-v1`):
///   Request:  int32 count, followed by `count` length-prefixed UTF-8 strings (`[cwd; arg0; arg1; ...]`)
///   Response: int32 exitCode, length-prefixed UTF-8 stdout, length-prefixed UTF-8 stderr
module Core.BuildDaemon

open System
open System.IO
open System.IO.Pipes
open System.Text
open System.Threading
open Core.CompilationOrchestrator

let [<Literal>] PipeName = "composer-phg-daemon-v1"

let private utf8 = UTF8Encoding(false)

let private writeFrame (stream: Stream) (text: string) =
    let bytes = utf8.GetBytes(text)
    let lenBuf = BitConverter.GetBytes(bytes.Length)
    stream.Write(lenBuf, 0, 4)
    if bytes.Length > 0 then stream.Write(bytes, 0, bytes.Length)

let private readExact (stream: Stream) (buf: byte[]) (count: int) : bool =
    let mutable offset = 0
    while offset < count do
        let n = stream.Read(buf, offset, count - offset)
        if n <= 0 then offset <- -1
        else offset <- offset + n
    offset = count

let private readInt32 (stream: Stream) : int option =
    let buf = Array.zeroCreate<byte> 4
    if readExact stream buf 4 then Some (BitConverter.ToInt32(buf, 0))
    else None

let private readFrame (stream: Stream) : string option =
    match readInt32 stream with
    | None -> None
    | Some len when len < 0 || len > 16 * 1024 * 1024 -> None
    | Some 0 -> Some ""
    | Some len ->
        let buf = Array.zeroCreate<byte> len
        if readExact stream buf len then Some (utf8.GetString(buf))
        else None

let private writeInt32 (stream: Stream) (v: int) =
    let buf = BitConverter.GetBytes(v)
    stream.Write(buf, 0, 4)

/// Try sending a request to a running local daemon.
/// Returns `Some (exitCode, stdout, stderr)` if the daemon handled it, or `None` if no daemon is listening.
let trySendRequest (timeoutMs: int) (cwd: string) (args: string[]) : (int * string * string) option =
    try
        use client = new NamedPipeClientStream(".", PipeName, PipeDirection.InOut, PipeOptions.None)
        client.Connect(timeoutMs)
        writeInt32 client (args.Length + 1)
        writeFrame client cwd
        for a in args do writeFrame client a
        client.Flush()
        match readInt32 client, readFrame client, readFrame client with
        | Some code, Some stdout, Some stderr -> Some (code, stdout, stderr)
        | _ -> None
    with _ ->
        None

/// Check whether a local build daemon is currently reachable.
let ping () : bool =
    match trySendRequest 150 (Directory.GetCurrentDirectory()) [| "__ping__" |] with
    | Some (0, _, _) -> true
    | _ -> false

/// Request a running daemon to shut down cleanly.
let stopDaemon () : bool =
    match trySendRequest 500 (Directory.GetCurrentDirectory()) [| "__stop__" |] with
    | Some (0, _, _) -> true
    | _ -> false

/// Run the warm resident build daemon loop in the current process until stopped.
let runServer (executeCompileInSession: WarmCompilationSession -> string -> string[] -> int) : int =
    // Warm up native toolchains & persistent cvc5 worker once at daemon startup!
    match Fidelity.PHG.Mlir.NativeToolchainRunner.discoverToolchain () with
    | Ok tools -> Fidelity.PHG.Mlir.NativeToolchainRunner.preloadLlvmC tools
    | Error _ -> ()
    Fidelity.PHG.Mlir.NativeToolchainRunner.warmupCvc5Persistent () |> ignore

    let session = WarmCompilationSession()
    let mutable running = true
    let consoleSync = obj ()

    use _cancelReg =
        let handler = ConsoleCancelEventHandler(fun _ ev ->
            ev.Cancel <- true
            running <- false
            stopDaemon () |> ignore)
        Console.CancelKeyPress.AddHandler(handler)
        { new IDisposable with
            member _.Dispose() = Console.CancelKeyPress.RemoveHandler(handler) }

    try
        while running do
            use server =
                new NamedPipeServerStream(
                    PipeName,
                    PipeDirection.InOut,
                    1,
                    PipeTransmissionMode.Byte,
                    PipeOptions.None)
            server.WaitForConnection()
            try
                match readInt32 server with
                | Some count when count >= 1 && count <= 1024 ->
                    let frames = Array.zeroCreate<string> count
                    let mutable ok = true
                    for i = 0 to count - 1 do
                        if ok then
                            match readFrame server with
                            | Some s -> frames.[i] <- s
                            | None -> ok <- false
                    if ok then
                        let cwd = frames.[0]
                        let reqArgs = if count > 1 then Array.sub frames 1 (count - 1) else Array.empty
                        if reqArgs.Length = 1 && reqArgs.[0] = "__ping__" then
                            writeInt32 server 0
                            writeFrame server "pong\n"
                            writeFrame server ""
                            server.Flush()
                        elif reqArgs.Length = 1 && reqArgs.[0] = "__stop__" then
                            running <- false
                            writeInt32 server 0
                            writeFrame server "stopping\n"
                            writeFrame server ""
                            server.Flush()
                        else
                            let exitCode, stdout, stderr =
                                lock consoleSync (fun () ->
                                    let prevOut = Console.Out
                                    let prevErr = Console.Error
                                    use outSw = new StringWriter()
                                    use errSw = new StringWriter()
                                    Console.SetOut(outSw)
                                    Console.SetError(errSw)
                                    try
                                        try
                                            let rc = executeCompileInSession session cwd reqArgs
                                            rc, outSw.ToString(), errSw.ToString()
                                        with ex ->
                                            1, outSw.ToString(), errSw.ToString() + $"Daemon compile exception: {ex.Message}\n"
                                    finally
                                        Console.SetOut(prevOut)
                                        Console.SetError(prevErr))
                            writeInt32 server exitCode
                            writeFrame server stdout
                            writeFrame server stderr
                            server.Flush()
                | _ -> ()
            with _ -> ()
            try
                if server.IsConnected then server.Disconnect()
            with _ -> ()
        0
    finally
        Fidelity.PHG.Mlir.NativeToolchainRunner.shutdownCvc5Persistent ()
