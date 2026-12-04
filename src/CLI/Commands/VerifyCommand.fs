module CLI.Commands.VerifyCommand

open System

/// Parsed arguments for the verify command (zero reflection, NativeAOT-ready).
type VerifyOptions = {
    Binary: string option
    NoHeap: bool
    MaxStack: int option
    ShowSymbolDeps: bool
}

let parseVerifyArgs (args: string[]) : Result<VerifyOptions, string> =
    let mutable binary : string option = None
    let mutable noHeap = false
    let mutable maxStack : int option = None
    let mutable showDeps = false
    let mutable err : string option = None
    let mutable i = 0
    while i < args.Length && err.IsNone do
        match args.[i] with
        | "--help" | "-h" ->
            err <- Some "Usage: composer verify --binary <path> [--no-heap] [--max-stack <bytes>] [--show-symbol-deps]"
        | "--binary" when i + 1 < args.Length ->
            binary <- Some args.[i + 1]; i <- i + 2
        | "--no-heap" ->
            noHeap <- true; i <- i + 1
        | "--max-stack" when i + 1 < args.Length ->
            match Int32.TryParse(args.[i + 1]) with
            | true, v -> maxStack <- Some v; i <- i + 2
            | false, _ -> err <- Some (sprintf "Invalid --max-stack integer: %s" args.[i + 1])
        | "--show-symbol-deps" ->
            showDeps <- true; i <- i + 1
        | other ->
            err <- Some (sprintf "Unknown verify option: %s" other)
    match err with
    | Some msg -> Error msg
    | None -> Ok { Binary = binary; NoHeap = noHeap; MaxStack = maxStack; ShowSymbolDeps = showDeps }

/// Verifies a compiled binary meets the specified constraints
let verify (args: VerifyOptions) =
    match args.Binary with
    | None ->
        printfn "Error: Binary path is required"
        1
    | Some binaryPath ->
        // No binary analysis exists behind these checks. Reporting a verdict without
        // evidence would be a fabricated pass, so every requested check is refused.
        let requested =
            [ if args.NoHeap then yield "zero heap allocations"
              match args.MaxStack with
              | Some limit -> yield sprintf "maximum stack usage below %d bytes" limit
              | None -> ()
              if args.ShowSymbolDeps then yield "external symbol dependencies" ]

        printfn "Error: composer verify has no binary analysis; it cannot establish %s for %s"
            (if requested.IsEmpty then "any property" else String.concat ", " requested) binaryPath
        1
