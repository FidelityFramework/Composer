module NativeToolFixture

open System
open System.IO
open System.Threading

/// A portable child that stays alive until its actual owning process stops it.
/// The marker is published only after the managed child has entered this mode.
[<EntryPoint>]
let main arguments =
    let recording = Path.Combine(AppContext.BaseDirectory, "solver-recording.json")
    if File.Exists recording then
        let config = Core.JsonEncoding.parse (File.ReadAllText recording)
        let solver = config |> Core.JsonEncoding.field "solver" |> Core.JsonEncoding.asText
        let log = config |> Core.JsonEncoding.field "log" |> Core.JsonEncoding.asText
        File.AppendAllText(log, String.concat " " arguments + "\n")
        let start = System.Diagnostics.ProcessStartInfo(solver, UseShellExecute = false)
        for argument in arguments do start.ArgumentList.Add argument
        use child = System.Diagnostics.Process.Start start
        child.WaitForExit()
        let tamperArchive =
            match config with
            | Fidelity.Data.JSON.JsonValue.Object fields ->
                fields |> List.rev |> List.tryPick (fun (key, value) ->
                    if key = "tamperArchive" then Some (Core.JsonEncoding.asText value) else None)
            | _ -> None
        if child.ExitCode = 0 && (arguments |> Array.exists (fun argument -> argument.EndsWith(".v", StringComparison.Ordinal))) then
            match tamperArchive with
            | Some archivePath ->
                use stream = File.Open(archivePath, FileMode.Append, FileAccess.Write)
                stream.WriteByte 0uy
            | None -> ()
        child.ExitCode
    else
        let scenario = Path.Combine(AppContext.BaseDirectory, "scenario.txt")
        let mode = if File.Exists scenario then File.ReadAllText scenario else ""
        match mode, arguments with
        | _, [| "--delayed-marker"; marker |] ->
            File.WriteAllText(marker + ".ready", "ready")
            Thread.Sleep 2000
            File.WriteAllText(marker, "survived")
            0
        | "slow-compiler", _ -> Thread.Sleep 1200; 0
        | "slow", _ -> Thread.Sleep Timeout.Infinite; 0
        | "success", _ -> Console.Write "expected\n"; 0
        | "failure", _ ->
            Console.Write "expected\n"
            Console.Error.Write "native failure\n"
            7
        | "large", _ ->
            for _ in 1 .. 10000 do
                Console.Write "stdout0123456789\n"
                Console.Error.Write "stderr0123456789\n"
            0
        | ("descendant" | "orphan"), [| marker |] ->
            let start = System.Diagnostics.ProcessStartInfo(Environment.ProcessPath, UseShellExecute = false)
            start.ArgumentList.Add "--delayed-marker"
            start.ArgumentList.Add marker
            use child = System.Diagnostics.Process.Start start
            while not (File.Exists(marker + ".ready")) && not child.HasExited do Thread.Sleep 10
            Console.Write "stdout is open\n"
            Console.Error.Write "stderr is open\n"
            if mode = "descendant" then child.WaitForExit()
            0
        | "arguments", _ ->
            Console.Write(string arguments.Length + "\n")
            for argument in arguments do Console.Write(argument + "\n")
            0
        | _, arguments ->
          match arguments with
          | [| "--streams" |] ->
              Console.Write "out"
              Console.Error.Write "err"
              0
          | [| "--ready-sleep" |] ->
              Console.Write "ready\n"
              Console.Error.Write "error-ready\n"
              Thread.Sleep Timeout.Infinite
              0
          | [| "--hold"; marker |] ->
              Console.WriteLine "owned child ready"
              Console.Error.WriteLine "owned child error stream ready"
              let temporary = marker + ".writing"
              File.WriteAllText(temporary, string Environment.ProcessId)
              File.Move(temporary, marker)
              Thread.Sleep Timeout.Infinite
              0
          | _ -> 2
