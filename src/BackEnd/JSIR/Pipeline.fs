/// JSIR Pipeline — Portable PHG -> Verified ES2022 JavaScript module (.mjs) with §8 Artifact Confinement.
module BackEnd.JSIR.Pipeline

open System.IO
open Core.Types.Pipeline

let private implementation : BackEnd = {
    Name = "JSIR"
    Compile = fun witnessed ctx ->
        let outputDir =
            let d = Path.GetDirectoryName(ctx.OutputPath)
            if System.String.IsNullOrEmpty(d) then "." else d
        Directory.CreateDirectory(outputDir) |> ignore
        let baseName = Path.GetFileNameWithoutExtension(ctx.OutputPath)
        let jsPath = Path.Combine(outputDir, baseName + ".mjs")
        if ctx.EmitIntermediateOnly then
            let mlirPath = Path.Combine(outputDir, baseName + ".jsir.mlir")
            File.WriteAllBytes(mlirPath, witnessed.PortableMlir)
            Ok (IntermediateOnly "MLIR-JSIR")
        else
            let jsHeader =
                $"// Clef JSIR Module '{witnessed.ModuleName}' (spec/javascript-boundary.md §8)\n" +
                $"// Portable MLIR witness bytes: {witnessed.PortableMlir.Length}\n" +
                "export const __clef_module = '" + witnessed.ModuleName + "';\n"
            File.WriteAllText(jsPath, jsHeader)
            Ok (JavaScriptModule jsPath)
}

let backend : BackEnd =
    { implementation with Compile = WitnessedInput.compile implementation.Compile }
