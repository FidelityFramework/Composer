module Lattice.Server.Program

open System
open StreamJsonRpc

[<EntryPoint>]
let main argv =
    try
        let option name fallback =
            match argv |> Array.tryFindIndex ((=) name) with
            | None -> Ok fallback
            | Some i when i + 1 >= argv.Length -> Error (sprintf "Missing value for %s" name)
            | Some i -> Ok argv[i + 1]
        match option "--project" "" |> Result.bind (fun project -> option "--solver" "" |> Result.map (fun solver -> project, solver)) with
        | Error message ->
            Console.Error.WriteLine(message)
            1
        | Ok (project, configuredSolver) ->
            // Design-time receipts come from clef, which resolves cvc5 itself
            // (Composer #128). An existing client may still pass --solver; it no
            // longer selects a solver, and the server says so rather than ignore it.
            if configuredSolver <> "" then
                Console.Error.WriteLine(
                    sprintf "--solver %s is retired: clef's design-time discharge runs %s" configuredSolver (Clef.Compiler.Editor.ProofReceipts.solver ()))
            let output = Console.OpenStandardOutput()
            // Compiler tracing belongs on stderr; stdout is reserved for LSP framing.
            Console.SetOut(Console.Error)
            let formatter = FidelityJsonFormatter()
            use handler = new HeaderDelimitedMessageHandler(output, Console.OpenStandardInput(), formatter)
            use rpc = new JsonRpc(handler)
            use server = new Server(rpc, project)
            rpc.AddLocalRpcTarget(server)
            rpc.CancelLocallyInvokedMethodsWhenConnectionIsClosed <- true
            rpc.StartListening()
            rpc.Completion.GetAwaiter().GetResult()
            0
    with ex ->
        Console.Error.WriteLine(ex.Message)
        1
