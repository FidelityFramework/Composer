/// ArtifactVerification — Closed-loop verification that generated artifacts are consistent
///
/// After producing HDL (.sv) and constraints (.xdc), verify that:
///   1. Every constrained port in the XDC exists as a port in the HDL module
///   2. Every I/O port in the HDL top-level module has a constraint in the XDC
///
/// Mismatches surface as Result.Error diagnostics BEFORE the user runs
/// synthesis tooling (Vivado, Yosys, etc.) where errors are harder to trace.
///
/// Uses zero-dependency Span/index scanning (XParsec retired).
module BackEnd.ArtifactVerification

open System
open System.IO

// ═══════════════════════════════════════════════════════════════════════════
// Zero-dependency character scanning primitives
// ═══════════════════════════════════════════════════════════════════════════

let inline private isIdentStart (c: char) = Char.IsLetter c || c = '_'
let inline private isIdentChar (c: char) = Char.IsLetterOrDigit c || c = '_'

let private skipSpaces (text: string) (pos: byref<int>) =
    while pos < text.Length && Char.IsWhiteSpace text.[pos] do
        pos <- pos + 1

let private tryReadIdent (text: string) (pos: byref<int>) : string option =
    if pos < text.Length && isIdentStart text.[pos] then
        let start = pos
        pos <- pos + 1
        while pos < text.Length && isIdentChar text.[pos] do
            pos <- pos + 1
        Some (text.Substring(start, pos - start))
    else
        None

let private trySkipDirection (text: string) (pos: byref<int>) : bool =
    let saved = pos
    match tryReadIdent text &pos with
    | Some ("input" | "output" | "inout") -> true
    | _ ->
        pos <- saved
        false

let private skipWidth (text: string) (pos: byref<int>) =
    if pos < text.Length && text.[pos] = '[' then
        let mutable depth = 0
        let mutable cont = true
        while cont && pos < text.Length do
            match text.[pos] with
            | '[' -> depth <- depth + 1; pos <- pos + 1
            | ']' ->
                depth <- depth - 1
                pos <- pos + 1
                if depth = 0 then cont <- false
            | _ -> pos <- pos + 1

let private skipToNewline (text: string) (pos: byref<int>) =
    while pos < text.Length && text.[pos] <> '\n' do
        pos <- pos + 1
    if pos < text.Length && text.[pos] = '\n' then
        pos <- pos + 1

// ═══════════════════════════════════════════════════════════════════════════
// SV module name extraction
// ═══════════════════════════════════════════════════════════════════════════

/// Find all "module <Name>(" declarations in SV text; the last is the top-level.
/// CIRCT emits modules bottom-up: leaf modules first, top-level last.
let findTopModuleName (svText: string) : Result<string, string> =
    let mutable pos = 0
    let mutable lastModule = None

    while pos < svText.Length do
        if pos + 7 <= svText.Length && String.CompareOrdinal(svText, pos, "module ", 0, 7) = 0 then
            let mutable scan = pos + 7
            skipSpaces svText &scan
            match tryReadIdent svText &scan with
            | Some name ->
                skipSpaces svText &scan
                if scan < svText.Length && svText.[scan] = '(' then
                    lastModule <- Some name
            | None -> ()
        skipToNewline svText &pos

    match lastModule with
    | Some name -> Ok name
    | None -> Error "No module declaration found in SystemVerilog output"

// ═══════════════════════════════════════════════════════════════════════════
// SV port extraction
// ═══════════════════════════════════════════════════════════════════════════

/// Extract port names from a CIRCT-generated SystemVerilog module declaration.
let extractSVModulePorts (svText: string) (moduleName: string) : Result<Set<string>, string> =
    let modulePrefix = sprintf "module %s(" moduleName
    match svText.IndexOf(modulePrefix, StringComparison.Ordinal) with
    | -1 -> Error (sprintf "Module '%s' not found in SystemVerilog output" moduleName)
    | startIdx ->
        let afterOpen = startIdx + modulePrefix.Length
        match svText.IndexOf(");", afterOpen, StringComparison.Ordinal) with
        | -1 -> Error (sprintf "Module '%s' port list not terminated with );" moduleName)
        | closeIdx ->
            let portListText = svText.Substring(afterOpen, closeIdx - afterOpen)
            let mutable pos = 0
            let ports = ResizeArray<string>()

            while pos < portListText.Length do
                skipSpaces portListText &pos
                if pos < portListText.Length then
                    if trySkipDirection portListText &pos then
                        skipSpaces portListText &pos
                    skipWidth portListText &pos
                    skipSpaces portListText &pos
                    if pos < portListText.Length then
                        match tryReadIdent portListText &pos with
                        | Some name -> ports.Add(name)
                        | None -> pos <- pos + 1
                    skipToNewline portListText &pos

            if ports.Count = 0 then
                Error (sprintf "No ports found in module '%s' declaration" moduleName)
            else
                Ok (Set.ofSeq ports)

// ═══════════════════════════════════════════════════════════════════════════
// XDC port extraction
// ═══════════════════════════════════════════════════════════════════════════

/// Extract all port names from constraint file via [get_ports {name}].
/// Text that is not a get_ports clause is skipped; a get_ports clause whose
/// operand is not {identifier} is an error, never a silently dropped constraint.
let extractConstraintPorts (constraintText: string) : Result<Set<string>, string> =
    let ports = ResizeArray<string>()
    let mutable pos = 0
    let mutable failure = None

    while failure.IsNone && pos < constraintText.Length do
        if pos + 9 <= constraintText.Length && String.CompareOrdinal(constraintText, pos, "get_ports", 0, 9) = 0 then
            let clausePos = pos
            pos <- pos + 9
            skipSpaces constraintText &pos
            if pos < constraintText.Length && constraintText.[pos] = '{' then
                pos <- pos + 1
                match tryReadIdent constraintText &pos with
                | Some name when pos < constraintText.Length && constraintText.[pos] = '}' ->
                    pos <- pos + 1
                    if not (ports.Contains(name)) then
                        ports.Add(name)
                | _ ->
                    failure <- Some (sprintf "backend (FPGA artifact verification) cannot read the get_ports clause at character %d of the constraints: expected get_ports {identifier}" clausePos)
            else
                failure <- Some (sprintf "backend (FPGA artifact verification) cannot read the get_ports clause at character %d of the constraints: expected get_ports {identifier}" clausePos)
        else
            pos <- pos + 1

    match failure with
    | Some reason -> Error reason
    | None -> Ok (Set.ofSeq ports)

// ═══════════════════════════════════════════════════════════════════════════
// Closed-loop verification
// ═══════════════════════════════════════════════════════════════════════════

/// Verify that HDL port names and constraint port names are consistent.
/// Finds the top-level module automatically (last module in CIRCT output).
/// Returns Ok with summary on success, Error with diagnostic on mismatch.
let verifyArtifacts (svPath: string) (xdcPath: string) : Result<string, string> =
    let svText = File.ReadAllText(svPath)
    let xdcText = File.ReadAllText(xdcPath)

    findTopModuleName svText
    |> Result.bind (fun topModule ->
        extractSVModulePorts svText topModule
        |> Result.bind (fun svPorts ->
          extractConstraintPorts xdcText
          |> Result.bind (fun xdcPorts ->
            let xdcOnly = Set.difference xdcPorts svPorts
            let svOnly = Set.difference svPorts xdcPorts

            if Set.isEmpty xdcOnly && Set.isEmpty svOnly then
                Ok (sprintf "Verified: %d HDL ports match %d constraints (module %s)"
                        (Set.count svPorts) (Set.count xdcPorts) topModule)
            else
                let sb = System.Text.StringBuilder()
                sb.AppendLine("Artifact verification failed: HDL/constraint port mismatch") |> ignore
                sb.AppendLine(sprintf "  HDL module: %s (%s)" topModule svPath) |> ignore
                sb.AppendLine(sprintf "  Constraints: %s" xdcPath) |> ignore

                if not (Set.isEmpty xdcOnly) then
                    sb.AppendLine() |> ignore
                    sb.AppendLine("  Ports constrained but missing from HDL module:") |> ignore
                    for p in xdcOnly do
                        sb.AppendLine(sprintf "    - %s" p) |> ignore
                    sb.AppendLine("  (Constraint will be ignored by synthesis — coeffect bug)") |> ignore

                if not (Set.isEmpty svOnly) then
                    sb.AppendLine() |> ignore
                    sb.AppendLine("  HDL ports without constraints (will be left unconnected):") |> ignore
                    for p in svOnly do
                        sb.AppendLine(sprintf "    - %s" p) |> ignore
                    sb.AppendLine("  (Add [<Pin>] attributes or check PlatformPinResolution)") |> ignore

                Error (sb.ToString().TrimEnd()))))
