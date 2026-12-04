/// CLI Output — Colored diagnostic formatting for terminal output.
///
/// Formats `ClefCompilerService.CompilerTypes.CompilerDiag` diagnostics using
/// Thuja's Color/Style vocabulary (zero legacy `Clef.Compiler` dependency).
module CLI.Output

open System
open ClefArena.SyntaxKinds
open ClefCompilerService.CompilerTypes
open Thuja
open Thuja.Styles

// ═══════════════════════════════════════════════════════════════════════════
// ANSI Bridge — Thuja.Color -> SGR escape sequences
// ═══════════════════════════════════════════════════════════════════════════

let mutable private useColor =
    Environment.GetEnvironmentVariable("NO_COLOR") |> isNull

let disableColor () = useColor <- false

let private fg (color: Color) =
    match color with
    | Reset -> "\x1b[0m"
    | Ansi code -> $"\x1b[38;5;{code}m"
    | Rgb (r, g, b) -> $"\x1b[38;2;{r};{g};{b}m"

let private rst = "\x1b[0m"

let private c (color: Color) (text: string) =
    if useColor then fg color + text + rst
    else text

let private dim (text: string) =
    if useColor then "\x1b[2m" + text + rst
    else text

let private errorColor = Color.Red
let private warningColor = Color.Yellow
let private infoColor = Color.Blue

// ═══════════════════════════════════════════════════════════════════════════
// Path & Source Position Formatting
// ═══════════════════════════════════════════════════════════════════════════

let private relativizePath (projectDir: string option) (filePath: string) =
    match projectDir with
    | None -> filePath
    | Some dir ->
        let normDir = dir.TrimEnd('/').TrimEnd('\\').Replace('\\', '/')
        let normFile = filePath.Replace('\\', '/')
        if normFile.StartsWith(normDir, StringComparison.OrdinalIgnoreCase) then
            normFile.Substring(normDir.Length).TrimStart('/')
        else
            let parts = normFile.Split('/')
            if parts.Length >= 3 then String.Join("/", parts.[parts.Length - 3..])
            else normFile

let private byteOffsetToLineCol (src: byte[]) (offset: int) : int * int =
    let limit = min offset src.Length
    let mutable line = 1
    let mutable col = 1
    let mutable i = 0
    while i < limit do
        if src.[i] = '\n'B then
            line <- line + 1
            col <- 1
        else
            col <- col + 1
        i <- i + 1
    line, col

let private diagCodeString (code: int) : string =
    $"CCS{code:D4}"

let private diagMessage (code: int) : string =
    match code with
    | CompilerDiagCode.TypeMismatch -> "Type mismatch"
    | CompilerDiagCode.SyntaxError -> "Syntax error"
    | CompilerDiagCode.UndefinedIdent -> "Undefined identifier, type, module, or field"
    | CompilerDiagCode.OperatorMismatch -> "Operator type mismatch"
    | CompilerDiagCode.OffsideIndentation -> "Offside indentation error"
    | CompilerDiagCode.TightApplication -> "Successive arguments require whitespace or tuple syntax"
    | CompilerDiagCode.NotNumeric -> "Operand is not numeric"
    | CompilerDiagCode.ConversionNotNumeric -> "Conversion source is not numeric"
    | CompilerDiagCode.NtuTypeMismatch -> "Native type universe unification mismatch"
    | CompilerDiagCode.ArityMismatch -> "Function or constructor arity mismatch"
    | CompilerDiagCode.InfiniteType -> "Occurs-check failed (infinite type)"
    | CompilerDiagCode.TupleMismatch -> "Tuple arity or element kind mismatch"
    | CompilerDiagCode.ByrefMismatch -> "Byref/inref kind mismatch"
    | CompilerDiagCode.UnresolvedMeasure -> "Unresolved unit-of-measure constraint"
    | CompilerDiagCode.RangeOverflow -> "Integer range coeffect overflow"
    | CompilerDiagCode.MeasureMismatch -> "Unit-of-measure dimension mismatch"
    | CompilerDiagCode.MeasureNoIntSolution -> "No integer unit-of-measure exponent solution"
    | CompilerDiagCode.MeasureNotInScope -> "Undeclared unit-of-measure name"
    | CompilerDiagCode.CyclicMeasure -> "Cyclic unit-of-measure abbreviation"
    | CompilerDiagCode.MeasureVarInLiteral -> "Measure variable cannot appear on numeric literal"
    | CompilerDiagCode.MeasureExpOutOfRange -> "Measure exponent is rational or out of range"
    | CompilerDiagCode.UnusedPlatformKey -> "Retired or unused platform key"
    | CompilerDiagCode.InvalidPlatformWidth -> "Undeclared or invalid platform Register/Pointer bit width"
    | CompilerDiagCode.UnsupportedSigFile -> "Unsupported signature file construct"
    | CompilerDiagCode.UnresolvedSrtp -> "Unresolved static member (SRTP) constraint"
    | _ -> $"Compiler diagnostic {code}"

let private interimWarnings : Set<int> = set [ 8019 ]

let private promoted (warnaserror: bool) (diag: CompilerDiag) : bool =
    warnaserror && not (Set.contains diag.Code interimWarnings)

let private resolveLocation (check: CheckResult) (diag: CompilerDiag) : string * int * int * int * int =
    let f = diag.FileIndex
    if f >= 0 && f < check.FileNames.Length && f < check.FileArenas.Length then
        let file = check.FileNames.[f]
        let arena = check.FileArenas.[f]
        let baseId = if f < check.Revision.FileNodeBases.Length then check.Revision.FileNodeBases.[f] else 0
        let localId = diag.NodeId - baseId
        let startOff, endOff =
            if localId >= 0 && localId < arena.NodeCount then
                let tok = arena.Nodes.[localId].Token
                if tok >= 0 && tok < arena.TokenCount then
                    let t = arena.Tokens.[tok]
                    t.Start, t.Start + t.Length
                else 0, 0
            else 0, 0
        let sl, sc = byteOffsetToLineCol arena.Source startOff
        let el, ec = byteOffsetToLineCol arena.Source endOff
        file, sl, sc, el, ec
    else
        "<unknown>", 1, 1, 1, 1

let private isReachableDiag (check: CheckResult) (diag: CompilerDiag) : bool =
    diag.NodeId >= 0 && diag.NodeId < check.Revision.TotalNodeCount &&
    Fidelity.PHG.PhgRevision.Bitset.test check.Revision.Reachable diag.NodeId

/// Effective severity aligned with Composer's reachability rule:
/// unreachable diagnostics in unreferenced platform/library files are demoted to Info
/// so only reachable (or owned-source) errors block compilation.
let private effectiveSeverity (projectDir: string option) (check: CheckResult) (diag: CompilerDiag) : byte =
    let file =
        let f = diag.FileIndex
        if f >= 0 && f < check.FileNames.Length then check.FileNames.[f] else "<unknown>"
    let isOwned =
        match projectDir with
        | Some dir ->
            let normDir = dir.TrimEnd('/', '\\').Replace('\\', '/')
            let normFile = file.Replace('\\', '/')
            normFile.StartsWith(normDir, StringComparison.OrdinalIgnoreCase)
        | None -> true
    if isOwned then
        diag.Severity
    else
        // Dependency / platform files: suppress file-root and unreachable diagnostics as Info
        let isFileRoot =
            diag.NodeId >= 0 && diag.NodeId < check.Revision.TotalNodeCount &&
            check.Revision.NodeKind.[diag.NodeId] = NodeKind.File
        if not isFileRoot && isReachableDiag check diag then
            diag.Severity
        else
            CompilerSeverity.Info

let private renderDiagnostic
    (paint: Color -> string -> string)
    (shade: string -> string)
    (warnaserror: bool)
    (projectDir: string option)
    (check: CheckResult)
    (diag: CompilerDiag) =
    let effSev = effectiveSeverity projectDir check diag
    let displaySev =
        if promoted warnaserror diag && effSev = CompilerSeverity.Warning then
            CompilerSeverity.Error
        else
            effSev

    let sevLabel, sevColor =
        match displaySev with
        | CompilerSeverity.Error -> "error", errorColor
        | CompilerSeverity.Warning -> "warning", warningColor
        | _ -> "info", infoColor

    let file, sl, sc, el, ec = resolveLocation check diag
    let path = relativizePath projectDir file
    let location = paint sevColor $"{path}:{sl}"
    let code = diagCodeString diag.Code
    let isReachable = isReachableDiag check diag
    let reachTag = if isReachable then "" else " " + shade "[unreachable]"

    [ $"{location}: {paint sevColor sevLabel} {paint sevColor code}: {diagMessage diag.Code}{reachTag}"
      $"    span: {file}({sl},{sc})-({el},{ec})" ]

let private plainPaint (_: Color) (text: string) = text

let private renderAll (paint: Color -> string -> string) (shade: string -> string) (warnaserror: bool) (projectDir: string option) (check: CheckResult) =
    let diags = [ for i = 0 to check.DiagCount - 1 do yield check.Diagnostics.[i] ]
    let errors = diags |> List.filter (fun d -> effectiveSeverity projectDir check d = CompilerSeverity.Error)
    let warnings = diags |> List.filter (fun d -> effectiveSeverity projectDir check d = CompilerSeverity.Warning)
    let infos = diags |> List.filter (fun d -> effectiveSeverity projectDir check d = CompilerSeverity.Info)
    // Print errors and warnings; suppress unreachable platform-library info noise unless errors exist
    let shown = errors @ warnings
    let lines = shown |> List.collect (renderDiagnostic paint shade warnaserror projectDir check)
    let counts =
        if warnaserror then
            let elevated, interim = warnings |> List.partition (promoted warnaserror)
            (List.length errors + List.length elevated, List.length interim, List.length infos)
        else
            (List.length errors, List.length warnings, List.length infos)
    lines, counts

let private renderSummary (paint: Color -> string -> string) (errors: int) (warnings: int) (infos: int) =
    if errors > 0 || warnings > 0 || infos > 0 then
        let plural n = if n > 1 then "s" else ""
        let parts =
            [ if errors > 0 then paint errorColor $"{errors} error{plural errors}"
              if warnings > 0 then paint warningColor $"{warnings} warning{plural warnings}"
              if infos > 0 then paint infoColor $"{infos} info" ]
        [ ""; "  " + String.Join("  ", parts) ]
    else []

let emitAllDiagnostics (warnaserror: bool) (projectDir: string option) (check: CheckResult) =
    let lines, counts = renderAll c dim warnaserror projectDir check
    for line in lines do Console.Error.WriteLine(line)
    counts

let emitSummary (errors: int) (warnings: int) (infos: int) =
    for line in renderSummary c errors warnings infos do Console.Error.WriteLine(line)

let renderDiagnostics (warnaserror: bool) (projectDir: string option) (check: CheckResult) =
    let lines, (errors, warnings, infos) = renderAll plainPaint id warnaserror projectDir check
    lines @ renderSummary plainPaint errors warnings infos, (errors, warnings, infos)
