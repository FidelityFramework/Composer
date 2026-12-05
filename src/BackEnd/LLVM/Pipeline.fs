/// LLVM Pipeline — Composes stock MLIR lowering + target runtime realization + native codegen.
///
/// Pipeline:
///   Portable witnessed MLIR (07_output.mlir, zero llvm.*)
///     -> Two-sided correspondence validation ("Check first, then transform")
///     -> stock mlir-opt + mlir-translate -> LLVM IR (.ll)
///     -> target runtime realization (Windows kernel32 / Linux freestanding shims)
///     -> opt / LLVM-C / lld-link / ld.lld -> verified native binary
module BackEnd.LLVM.Pipeline

open System
open System.Collections.Concurrent
open System.IO
open System.Security.Cryptography
open System.Text
open Core.Types.Pipeline
open Core.Timing

/// Content-addressed native artifact cache keyed strictly by verified pure portable MLIR (`07_output.mlir`)
/// plus target/ABI parameters. Always consulted AFTER `WitnessedInput.compile` enforces `ALEX004` + correspondence.
module private NativeArtifactCache =
    let [<Literal>] private CacheVersion = "composer-native-cache-v1"
    let [<Literal>] private MaxMemoryEntries = 128
    let private memCache = ConcurrentDictionary<string, byte[]>(StringComparer.Ordinal)

    let private diskCacheDir =
        lazy (
            let local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData)
            if String.IsNullOrEmpty local then None
            else Some (Path.Combine(local, "Composer", "cache", "native-v1")))

    let isEnabled (ctx: BackEndContext) (isWindowsZeroCrt: bool) : bool =
        isWindowsZeroCrt
        && not ctx.EmitIntermediateOnly
        && ctx.IntermediatesDir.IsNone
        && Environment.GetEnvironmentVariable("COMPOSER_NO_CACHE") <> "1"

    let computeKey (witnessed: BackEndInput) (targetTriple: string) (pointerBits: int option) (ctx: BackEndContext) : string =
        use sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
        let addStr (s: string) =
            let b = Encoding.UTF8.GetBytes(s)
            sha.AppendData(b)
            sha.AppendData([| 0uy |])
        addStr CacheVersion
        addStr targetTriple
        addStr (pointerBits |> Option.map string |> Option.defaultValue "64")
        addStr (ctx.TargetCpu |> Option.defaultValue "")
        addStr (match ctx.DeploymentMode with
                | Core.Types.Dialects.DeploymentMode.Console -> "console"
                | Core.Types.Dialects.DeploymentMode.Freestanding -> "freestanding"
                | Core.Types.Dialects.DeploymentMode.Embedded -> "embedded"
                | Core.Types.Dialects.DeploymentMode.Library -> "library")
        addStr (if witnessed.UsesStdout then "stdout:1" else "stdout:0")
        sha.AppendData(witnessed.PortableMlir)
        Convert.ToHexStringLower(sha.GetHashAndReset())

    let tryGet (key: string) : byte[] option =
        match memCache.TryGetValue(key) with
        | true, bytes -> Some bytes
        | false, _ ->
            match diskCacheDir.Value with
            | None -> None
            | Some dir ->
                let p = Path.Combine(dir, key + ".bin")
                if File.Exists p then
                    try
                        let bytes = File.ReadAllBytes p
                        if bytes.Length >= 4 then
                            if memCache.Count >= MaxMemoryEntries then memCache.Clear()
                            memCache.[key] <- bytes
                            Some bytes
                        else None
                    with _ -> None
                else None

    let put (key: string) (artifactPath: string) : unit =
        try
            if File.Exists artifactPath then
                let bytes = File.ReadAllBytes artifactPath
                if bytes.Length >= 4 then
                    if memCache.Count >= MaxMemoryEntries then memCache.Clear()
                    memCache.[key] <- bytes
                    match diskCacheDir.Value with
                    | None -> ()
                    | Some dir ->
                        Directory.CreateDirectory dir |> ignore
                        let finalPath = Path.Combine(dir, key + ".bin")
                        if not (File.Exists finalPath) then
                            let tmpPath = finalPath + "." + Guid.NewGuid().ToString("N") + ".tmp"
                            File.WriteAllBytes(tmpPath, bytes)
                            try File.Move(tmpPath, finalPath, true)
                            with _ -> try File.Delete tmpPath with _ -> ()
        with _ -> ()

let private implementation : BackEnd = {
    Name = "LLVM"
    Compile = fun witnessed ctx ->
        let targetResult =
            match ctx.TargetTripleOverride with
            | Some triple -> Ok triple
            | None -> Codegen.getDefaultTarget ()

        match targetResult with
        | Error e -> Error e
        | Ok targetTriple ->
            let pointerBits = ctx.TargetPointerBits |> Option.orElse (Some witnessed.PointerBits)
            let isWindowsZeroCrt =
                (targetTriple.Contains("windows", StringComparison.OrdinalIgnoreCase) || targetTriple.Contains("mingw", StringComparison.OrdinalIgnoreCase))
                && OperatingSystem.IsWindows()
                && ctx.NativeLink = NativeLinkOptions.Empty
                && Set.isEmpty ctx.ExternLibraries

            let cacheKeyOpt =
                if NativeArtifactCache.isEnabled ctx isWindowsZeroCrt then
                    Some (NativeArtifactCache.computeKey witnessed targetTriple pointerBits ctx)
                else None

            match cacheKeyOpt |> Option.bind NativeArtifactCache.tryGet with
            | Some cachedBytes ->
                timePhase ctx.Timing "BackEnd.CacheHit" "Materializing cached native artifact" (fun () ->
                    ArtifactProof.publishObserved witnessed targetTriple ctx (fun observeBitcode provisional ->
                        observeBitcode "cache:portable-mlir-sha256"
                        |> Result.map (fun () -> File.WriteAllBytes(provisional, cachedBytes))))
            | None ->
                match ctx.IntermediatesDir with
                | Some dir ->
                    Directory.CreateDirectory dir |> ignore
                    File.WriteAllBytes(Path.Combine(dir, "07_output.mlir"), witnessed.PortableMlir)
                | None -> ()

                // Overlap LLVM-C.dll loading + X86 target initialization concurrently with out-of-process `mlir-opt | mlir-translate`!
                if isWindowsZeroCrt && not ctx.EmitIntermediateOnly then
                    match Fidelity.PHG.Mlir.NativeToolchainRunner.discoverToolchain () with
                    | Ok tools ->
                        System.Threading.Tasks.Task.Run(fun () ->
                            try Fidelity.PHG.Mlir.NativeToolchainRunner.preloadLlvmC tools with _ -> ()) |> ignore
                    | Error _ -> ()

                timePhase ctx.Timing "BackEnd.MLIRLower" "Lowering portable MLIR to LLVM IR" (fun () ->
                    Lowering.lowerBytesToLlvmIrWithOwner ctx.NativeTools witnessed.PortableMlir targetTriple pointerBits
                    |> Result.map (fun rawIr ->
                        Lowering.realizeTargetRuntimeLlvmText rawIr targetTriple ctx.DeploymentMode witnessed.UsesStdout))
                |> Result.bind (fun realizedIr ->
                    let llPathOpt =
                        let utf8NoBom = UTF8Encoding(false)
                        match ctx.IntermediatesDir with
                        | Some dir ->
                            let p = Path.Combine(dir, "08_output.ll")
                            File.WriteAllText(p, realizedIr, utf8NoBom)
                            Some p
                        | None when ctx.EmitIntermediateOnly || not isWindowsZeroCrt ->
                            let p = Core.Utilities.IntermediateWriter.scratchPath "output.ll"
                            File.WriteAllText(p, realizedIr, utf8NoBom)
                            Some p
                        | None -> None

                    if ctx.EmitIntermediateOnly then
                        Console.WriteLine("Stopped after LLVM IR generation (--emit-llvm)")
                        Ok (IntermediateOnly "LLVM IR")
                    elif isWindowsZeroCrt then
                        let res =
                            ArtifactProof.publishObserved witnessed targetTriple ctx (fun observeBitcode provisional ->
                                timePhase ctx.Timing "BackEnd.Link" "Linking provisional native binary" (fun () ->
                                    observeBitcode (llPathOpt |> Option.defaultValue "in-memory:llvm-ir")
                                    |> Result.bind (fun () ->
                                        let needsWinKernel32 =
                                            witnessed.UsesStdout
                                            || realizedIr.Contains("@GetProcessHeap", StringComparison.Ordinal)
                                            || realizedIr.Contains("@GetStdHandle", StringComparison.Ordinal)
                                        Codegen.compileWindowsZeroCrtExeFromIr ctx.NativeTools realizedIr provisional needsWinKernel32)))
                        match res, cacheKeyOpt with
                        | Ok (NativeBinary finalPath), Some key -> NativeArtifactCache.put key finalPath
                        | _ -> ()
                        res
                    else
                        let llPath = llPathOpt.Value
                        ArtifactProof.publishObserved witnessed targetTriple ctx (fun observeBitcode provisional ->
                            timePhase ctx.Timing "BackEnd.Link" "Linking provisional native binary" (fun () ->
                                Codegen.compileToNativeWithOwnedObserver
                                    ctx.NativeTools observeBitcode llPath provisional targetTriple
                                    ctx.DeploymentMode ctx.ExternLibraries ctx.NativeLink ctx.TargetCpu witnessed.UsesStdout)))
}

/// Two-sided portable correspondence is validated BEFORE any target lowering transform runs.
let backend : BackEnd =
    { implementation with Compile = WitnessedInput.compile implementation.Compile }
