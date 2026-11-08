module Lattice.Server.Program

open System
open StreamJsonRpc

[<EntryPoint>]
let main argv =
    try
        let option name fallback =
            argv |> Array.tryFindIndex ((=) name)
            |> Option.map (fun i -> if i + 1 >= argv.Length then invalidArg name "Missing value" else argv[i + 1])
            |> Option.defaultValue fallback
        let project = option "--project" ""
        // Design-time receipts come from clef, which resolves cvc5 itself
        // (Composer #128). An existing client may still pass --solver; it no
        // longer selects a solver, and the server says so rather than ignore it.
        let configuredSolver = option "--solver" ""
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
