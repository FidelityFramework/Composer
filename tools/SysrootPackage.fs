module SysrootPackage

open System
open System.IO
open System.Security.Cryptography
open System.Text.Json

let files = [
    "usr/lib/x86_64-linux-gnu/crt1.o"
    "usr/lib/x86_64-linux-gnu/crti.o"
    "usr/lib/x86_64-linux-gnu/crtn.o"
    "usr/lib/x86_64-linux-gnu/libc.so"
    "usr/lib/x86_64-linux-gnu/libc_nonshared.a"
    "lib/x86_64-linux-gnu/libc.so.6"
    "lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
    "lib64/ld-linux-x86-64.so.2"
]

type Receipt = { Target: string; Provenance: string; Files: Map<string, string> }

let private hash path =
    use input = File.OpenRead path
    Convert.ToHexString(SHA256.HashData input).ToLowerInvariant()

let private checkElf path =
    let bytes = File.ReadAllBytes path
    if bytes.Length < 20 || bytes[0..5] <> [|127uy; 69uy; 76uy; 70uy; 2uy; 1uy|] || bytes[18..19] <> [|62uy; 0uy|] then
        failwithf "Expected an ELF64 little-endian x86-64 target input: %s" path

let private inspect directory =
    files |> List.map (fun name ->
        let path = Path.Combine(directory, name)
        if not (File.Exists path) then failwithf "Missing target sysroot input: %s" path
        if name.EndsWith(".o") || name.EndsWith(".so.6") || name.EndsWith(".so.2") then checkElf path
        name, hash path) |> Map.ofList

let verify directory =
    let receipt = JsonSerializer.Deserialize<Receipt>(File.ReadAllText(Path.Combine(directory, "composer-sysroot.json")))
    if receipt.Target <> "x86_64-unknown-linux-gnu" || inspect directory <> receipt.Files then
        failwith "Target sysroot differs from its x86-64 Linux snapshot receipt."

let create source destination provenance =
    let destination = Path.GetFullPath destination
    if Directory.Exists destination then verify destination
    else
        let before = inspect source
        let parent = Path.GetDirectoryName destination
        Directory.CreateDirectory parent |> ignore
        let staging = Path.Combine(parent, ".sysroot-stage-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory staging |> ignore
        try
            for name in files do
                let output = Path.Combine(staging, name)
                Directory.CreateDirectory(Path.GetDirectoryName output) |> ignore
                // Stream the referent bytes: the snapshot contains no Linux symlinks.
                use input = File.OpenRead(Path.Combine(source, name))
                use target = File.Create output
                input.CopyTo target
            if inspect staging <> before || inspect source <> before then failwith "Target inputs changed during export."
            File.WriteAllText(Path.Combine(staging, "composer-sysroot.json"),
                JsonSerializer.Serialize({ Target = "x86_64-unknown-linux-gnu"; Provenance = provenance; Files = before }))
            Directory.Move(staging, destination)
        finally
            if Directory.Exists staging then Directory.Delete(staging, true)
