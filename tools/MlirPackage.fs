module MlirPackage

open System
open System.IO
open System.IO.Compression
open System.Security.Cryptography
open Composer.Hosting

let hashFile path =
    use stream = File.OpenRead path
    SHA256.HashData stream |> Convert.ToHexString |> _.ToLowerInvariant()

let verify directory (manifest: NativeToolSpecification list) =
    for tool in manifest do
        let path = Path.Combine(directory, "bin", tool.Name + ".exe")
        if not (File.Exists path) then failwithf "Missing MLIR tool: %s" path
        let actual = hashFile path
        if actual <> tool.Sha256 then
            failwithf "MLIR sha256 mismatch for %s: expected %s, got %s" tool.Name tool.Sha256 actual

let install archive destination manifest =
    let destination = Path.GetFullPath destination
    if Directory.Exists destination then
        verify destination manifest
    else
        let parent = Path.GetDirectoryName destination
        Directory.CreateDirectory parent |> ignore
        let staging = Path.Combine(parent, ".mlir-staging-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(Path.Combine(staging, "bin")) |> ignore
        try
            use zip = ZipFile.OpenRead archive
            for tool: NativeToolSpecification in manifest do
                let name = "bin/" + tool.Name + ".exe"
                let entries = zip.Entries |> Seq.filter (fun entry -> entry.FullName = name) |> Seq.toList
                match entries with
                | [entry] -> entry.ExtractToFile(Path.Combine(staging, "bin", tool.Name + ".exe"))
                | _ -> failwithf "MLIR package must contain exactly one %s" name
            verify staging manifest
            let license = zip.GetEntry "LICENSE.TXT"
            if isNull license then failwith "MLIR package is missing its upstream license."
            license.ExtractToFile(Path.Combine(staging, "LICENSE.TXT"))
            Directory.Move(staging, destination)
        finally
            if Directory.Exists staging then Directory.Delete(staging, true)
