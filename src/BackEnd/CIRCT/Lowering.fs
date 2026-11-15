/// CIRCT Lowering - Optimize and export hw/comb/seq MLIR
///
/// Alex elides directly to hw/comb/seq dialects for FPGA targets.
/// The backend only needs optimization + Verilog export:
///   1. circt-opt --canonicalize --cse       : Optimize hardware IR
///   2. circt-opt --lower-seq-to-sv --lower-hw-to-sv --export-verilog : Export
///
/// This is the FPGA equivalent of BackEnd/LLVM/Lowering.fs.
module BackEnd.CIRCT.Lowering

open System.IO

let internal circtOptPath =
    let envPath = System.Environment.GetEnvironmentVariable("CIRCT_OPT_PATH")
    if not (System.String.IsNullOrEmpty(envPath)) then envPath
    else "circt-opt"

/// Run an external tool, returning Ok () or Error with stderr
let internal runTool owner (tool: string) (args: string) : Result<unit, string> =
    try
        let request = { Composer.Hosting.ToolRequest.create tool [] with Arguments = Composer.Hosting.CommandLine args }
        Composer.Hosting.Tool.runSynchronously owner request
        |> Result.mapError (fun msg -> sprintf "%s failed: %s" tool msg)
        |> Result.bind (fun output ->
            if output.ExitCode <> 0 then
                Error (sprintf "%s failed (exit %d): %s" tool output.ExitCode output.StandardError)
            else
                Ok ())
    with
    | :? System.ComponentModel.Win32Exception ->
        Error (sprintf "%s not found. Ensure it is on PATH or set CIRCT_OPT_PATH." tool)
    | ex ->
        Error (sprintf "%s failed: %s" tool ex.Message)

/// Step 1: Optimize hw/comb/seq MLIR
/// Alex elides directly to hw/comb/seq — map residual arith ops to comb, then optimize.
let optimizeHW owner (mlirPath: string) (optimizedPath: string) : Result<unit, string> =
    let args = sprintf "%s --map-arith-to-comb --canonicalize --cse -o %s" mlirPath optimizedPath
    runTool owner circtOptPath args

/// Run an external tool, capturing stdout to a file
let internal runToolToFile owner (tool: string) (args: string) (outputPath: string) : Result<unit, string> =
    try
        let request = { Composer.Hosting.ToolRequest.create tool [] with Arguments = Composer.Hosting.CommandLine args }
        Composer.Hosting.Tool.runSynchronously owner request
        |> Result.mapError (fun msg -> sprintf "%s failed: %s" tool msg)
        |> Result.bind (fun output ->
            if output.ExitCode <> 0 then
                Error (sprintf "%s failed (exit %d): %s" tool output.ExitCode output.StandardError)
            else
                File.WriteAllText(outputPath, output.StandardOutput)
                Ok ())
    with
    | :? System.ComponentModel.Win32Exception ->
        Error (sprintf "%s not found. Ensure it is on PATH or set CIRCT_OPT_PATH." tool)
    | ex ->
        Error (sprintf "%s failed: %s" tool ex.Message)

/// Step 2: Export hw/comb/seq to SystemVerilog via SV dialect
/// --export-verilog writes SystemVerilog to stdout; -o /dev/null suppresses MLIR residual
let exportToVerilog owner (hwPath: string) (svPath: string) : Result<unit, string> =
    let args =
        sprintf "%s --lower-seq-to-sv --lower-hw-to-sv --export-verilog -o /dev/null"
            hwPath
    runToolToFile owner circtOptPath args svPath
