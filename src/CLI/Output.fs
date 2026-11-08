/// CLI Output — Colored diagnostic formatting for terminal output.
///
/// Uses Thuja's Color/Style vocabulary so the palette carries forward
/// when Composer gains TUI mode. For now, bridges Thuja types to ANSI
/// SGR escape sequences for direct console output.
///
/// Design: structural markers (severity, code, location) are colorized;
/// message body stays in default terminal color for readability.
module CLI.Output

open System
open Thuja
open Thuja.Styles

// ═══════════════════════════════════════════════════════════════════════════
// ANSI Bridge — Thuja.Color → SGR escape sequences
// ═══════════════════════════════════════════════════════════════════════════

/// Color support: on by default, disabled by --no-color flag or NO_COLOR env var (https://no-color.org/)
let mutable private useColor =
    Environment.GetEnvironmentVariable("NO_COLOR") |> isNull

/// Disable colored output (called from CLI when --no-color is passed)
let disableColor () = useColor <- false

/// Convert a Thuja Color to its ANSI SGR foreground code
let private fg (color: Color) =
    match color with
    | Reset -> "\x1b[0m"
    | Ansi code -> sprintf "\x1b[38;5;%dm" code
    | Rgb (r, g, b) -> sprintf "\x1b[38;2;%d;%d;%dm" r g b

let private rst = "\x1b[0m"

/// Apply foreground color to a string segment
let private c (color: Color) (text: string) =
    if useColor then sprintf "%s%s%s" (fg color) text rst
    else text

/// Apply dim attribute
let private dim (text: string) =
    if useColor then sprintf "\x1b[2m%s%s" text rst
    else text

// ═══════════════════════════════════════════════════════════════════════════
// Palette — Thuja color definitions (shared with future TUI)
// ═══════════════════════════════════════════════════════════════════════════

let private errorColor = Color.Red
let private warningColor = Color.Yellow
let private infoColor = Color.Blue

// ═══════════════════════════════════════════════════════════════════════════
// Path Formatting
// ═══════════════════════════════════════════════════════════════════════════

/// Relativize a path against the project directory.
/// Project sources → relative path. Dependencies → last 3 segments.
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
            if parts.Length >= 3 then
                String.Join("/", parts.[parts.Length - 3..])
            else
                normFile

// ═══════════════════════════════════════════════════════════════════════════
// Diagnostic Formatting
// ═══════════════════════════════════════════════════════════════════════════

open Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics

/// The interim warnings `--warnaserror` does not promote (Dimensional_Range_Design.md, CS-12
/// ruling 5, step 5a): CCS8019, the width-spelling alias, while the corpus still carries the
/// spellings and the suffixes. This set is the promotion switch: step three of the ruling deletes
/// it with the alias, and a spelling is CCS8706, a suffix CCS8018, errors in their own right.
let private interimWarnings : Set<string> = set [ "CCS8019" ]

/// Whether `--warnaserror` promotes this warning: every warning but the interim ones.
let private promoted (warnaserror: bool) (diag: Diagnostic) : bool =
    warnaserror && not (Set.contains diag.Code interimWarnings)

/// The span the compiler recorded for one diagnostic, absolute and unrelativized,
/// in the parser's own "file(line,col)" position spelling. No span is invented
/// for a diagnostic the compiler did not locate.
let private spanLine (diag: Diagnostic) =
    let range = diag.Range
    if String.IsNullOrWhiteSpace range.File || range.Start.Line < 1 then None
    else Some (sprintf "    span: %s(%d,%d)-(%d,%d)" range.File range.Start.Line range.Start.Column range.End.Line range.End.Column)

/// One diagnostic as the CLI prints it: its located code and message line, then
/// its recorded source span. `paint` and `shade` colour the structural markers;
/// a refusal handed to a session caller uses the same lines without colour.
let private renderDiagnostic (paint: Color -> string -> string) (shade: string -> string) (warnaserror: bool) (projectDir: string option) (diag: Diagnostic) =
    let effectiveSev = Diagnostic.effectiveSeverity diag

    // When warnaserror is set, elevate reachable warnings to errors in display
    let displaySev =
        if promoted warnaserror diag && effectiveSev = NativeDiagnosticSeverity.Warning then
            NativeDiagnosticSeverity.Error
        else
            effectiveSev

    let sevLabel, sevColor =
        match displaySev with
        | NativeDiagnosticSeverity.Error   -> "error", errorColor
        | NativeDiagnosticSeverity.Warning -> "warning", warningColor
        | NativeDiagnosticSeverity.Info    -> "info", infoColor

    let path = relativizePath projectDir diag.Range.File
    let location = paint sevColor (sprintf "%s:%d" path diag.Range.Start.Line)

    let reachTag =
        match diag.Reachability with
        | Unreachable -> " " + shade "[unreachable]"
        | _ -> ""

    sprintf "%s: %s %s: %s%s" location (paint sevColor sevLabel) (paint sevColor diag.Code) diag.Message reachTag
    :: Option.toList (spanLine diag)

let private plainPaint (_: Color) (text: string) = text

/// Every diagnostic in effective-severity order (errors, warnings, then info) and
/// the counts the gate acts on. When warnaserror is set, reachable warnings are
/// elevated to errors in both display and counts.
let private renderAll (paint: Color -> string -> string) (shade: string -> string) (warnaserror: bool) (projectDir: string option) (diagnostics: Diagnostic list) =
    let errors = diagnostics |> List.filter (fun d -> Diagnostic.effectiveSeverity d = NativeDiagnosticSeverity.Error)
    let warnings = diagnostics |> List.filter (fun d -> Diagnostic.effectiveSeverity d = NativeDiagnosticSeverity.Warning)
    let infos = diagnostics |> List.filter (fun d -> Diagnostic.effectiveSeverity d = NativeDiagnosticSeverity.Info)
    let lines = errors @ warnings @ infos |> List.collect (renderDiagnostic paint shade warnaserror projectDir)

    // Counts reflect elevation; an interim warning stays a warning under --warnaserror
    let counts =
        if warnaserror then
            let elevated, interim = warnings |> List.partition (promoted warnaserror)
            (List.length errors + List.length elevated, List.length interim, List.length infos)
        else
            (List.length errors, List.length warnings, List.length infos)
    lines, counts

/// The parse errors of a project: one error line per message, in the diagnostic line format,
/// so a file that failed to parse is reported and counted like any other error. The parser's messages
/// carry their own position text; they carry no CCS code yet, because the lexer and parser family
/// takes its CCS codes with the step-4 mapping table (Dimensional_Vetting_Plan.md D3), and no code is
/// minted here in the meantime.
let private renderParse (paint: Color -> string -> string) (projectDir: string option) (parseErrors: Map<string, string list>) =
    parseErrors
    |> Map.toList
    |> List.collect (fun (file, messages) ->
        // The message is already located ("file(line,col): text", NativeService.parseString);
        // print it with the project-relative path so the line reads like every other diagnostic.
        let path = relativizePath projectDir file
        // The message reads "CCS0NNN: file(line,col): text"; print it as "error CCS0NNN: ..."
        messages |> List.map (fun message -> sprintf "%s %s" (paint errorColor "error") (message.Replace(file, path))))

let private renderSummary (paint: Color -> string -> string) (errors: int) (warnings: int) (infos: int) =
    if errors > 0 || warnings > 0 || infos > 0 then
        let plural n = if n > 1 then "s" else ""
        let parts =
            [ if errors > 0 then paint errorColor (sprintf "%d error%s" errors (plural errors))
              if warnings > 0 then paint warningColor (sprintf "%d warning%s" warnings (plural warnings))
              if infos > 0 then paint infoColor (sprintf "%d info" infos) ]
        [ ""; sprintf "  %s" (String.Join("  ", parts)) ]
    else []

/// Format and emit a single diagnostic to stderr.
/// Colored: location, severity label, diagnostic code.
/// Plain: message body and recorded span.
/// Dim: [unreachable] tag.
let emitDiagnostic (warnaserror: bool) (projectDir: string option) (diag: Diagnostic) =
    renderDiagnostic c dim warnaserror projectDir diag |> List.iter (eprintfn "%s")

/// Emit all diagnostics grouped by effective severity.
/// When warnaserror is set, reachable warnings are elevated to errors in both display and counts.
/// Returns (errors, warnings, infos) counts reflecting the elevation.
let emitAllDiagnostics (warnaserror: bool) (projectDir: string option) (diagnostics: Diagnostic list) =
    let lines, counts = renderAll c dim warnaserror projectDir diagnostics
    lines |> List.iter (eprintfn "%s")
    counts

/// Emit the parse errors of a project. Returns the number of error lines emitted.
let emitParseErrors (projectDir: string option) (parseErrors: Map<string, string list>) : int =
    let lines = renderParse c projectDir parseErrors
    lines |> List.iter (eprintfn "%s")
    List.length lines

/// Emit a summary line after diagnostics.
let emitSummary (errors: int) (warnings: int) (infos: int) =
    renderSummary c errors warnings infos |> List.iter (eprintfn "%s")

/// The exact lines `emitParseErrors` and `emitSummary` write, without colour,
/// with the parse error count. A session refusal carries these to its caller.
let renderParseErrors (projectDir: string option) (parseErrors: Map<string, string list>) =
    let lines = renderParse plainPaint projectDir parseErrors
    let count = List.length lines
    lines @ renderSummary plainPaint count 0 0, count

/// The exact lines `emitAllDiagnostics` and `emitSummary` write, without colour,
/// with the (errors, warnings, infos) counts the diagnostic gate acts on.
let renderDiagnostics (warnaserror: bool) (projectDir: string option) (diagnostics: Diagnostic list) =
    let lines, (errors, warnings, infos) = renderAll plainPaint id warnaserror projectDir diagnostics
    lines @ renderSummary plainPaint errors warnings infos, (errors, warnings, infos)
