module WindowsBoundaryTests

open System
open System.IO
open Xunit
open Composer.Hosting
open BackEnd.LLVM

let private scalarImportsProgram =
    [ "module WindowsBoundary"
      "open BAREWire.Descriptors"
      ""
      "[<FidelityExtern(\"kernel32\", \"SetLastError\")>]"
      "let SetLastError (code: int) : unit = NativeDefault.zeroed ()"
      ""
      "let SetLastErrorDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"SetLastError\""
      "         Parameters = [| { Name = \"code\"; Type = Integer(Unsigned, 32); PassBy = Value } |]"
      "         ReturnType = Void"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "[<FidelityExtern(\"kernel32\", \"GetLastError\")>]"
      "let GetLastError () : int = NativeDefault.zeroed ()"
      ""
      "let GetLastErrorDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"GetLastError\""
      "         Parameters = [||]"
      "         ReturnType = Integer(Unsigned, 32)"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "[<FidelityExtern(\"kernel32\", \"GetCurrentProcessId\")>]"
      "let GetCurrentProcessId () : int = NativeDefault.zeroed ()"
      ""
      "let GetCurrentProcessIdDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"GetCurrentProcessId\""
      "         Parameters = [||]"
      "         ReturnType = Integer(Unsigned, 32)"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "let main () ="
      "    SetLastError 42"
      "    let err = GetLastError ()"
      "    let pid = GetCurrentProcessId ()"
      "    if pid <> 0 && err = 42 then 37 else 1"
      "" ]
    |> String.concat "\n"

let private nativeEntryProgram =
    [ "module WindowsBoundary"
      "open BAREWire.Descriptors"
      ""
      "[<FidelityExtern(\"kernel32\", \"SetLastError\")>]"
      "let SetLastError (code: int) : unit = NativeDefault.zeroed ()"
      ""
      "let SetLastErrorDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"SetLastError\""
      "         Parameters = [| { Name = \"code\"; Type = Integer(Unsigned, 32); PassBy = Value } |]"
      "         ReturnType = Void"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "[<FidelityExtern(\"kernel32\", \"GetLastError\")>]"
      "let GetLastError () : int = NativeDefault.zeroed ()"
      ""
      "let GetLastErrorDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"GetLastError\""
      "         Parameters = [||]"
      "         ReturnType = Integer(Unsigned, 32)"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "let private getLastErrorSlot = FnPtr.ofExtern GetLastError"
      ""
      "let main () ="
      "    SetLastError 73"
      "    let err = FnPtr.invoke getLastErrorSlot ()"
      "    if err >= 0 && err <= 100 then err else 99"
      "" ]
    |> String.concat "\n"

let private resourceProgram =
    [ "module WindowsBoundary"
      "open BAREWire.Descriptors"
      ""
      "type CleanupGroup = private | OpaqueCleanupGroup"
      ""
      "[<FidelityExtern(\"kernel32\", \"CreateThreadpoolCleanupGroup\")>]"
      "let CreateThreadpoolCleanupGroup () : option<CHandle<CleanupGroup>> = NativeDefault.zeroed ()"
      ""
      "let CreateThreadpoolCleanupGroupDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"CreateThreadpoolCleanupGroup\""
      "         Parameters = [||]"
      "         ReturnType = Pointer 64"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "let CreateThreadpoolCleanupGroupResourceDescriptor : Expr<ResourceDescriptor> ="
      "    <@ { Resource = OwnedNullableReturn { Binding = \"WindowsBoundary.CloseThreadpoolCleanupGroup\"; Parameter = 0 }"
      "         Hypothesis = { Identity = \"win32.kernel32.threadpool_cleanup_group\"; Version = \"1\"; Source = \"Win32 CreateThreadpoolCleanupGroup/CloseThreadpoolCleanupGroup\" } } @>"
      ""
      "[<FidelityExtern(\"kernel32\", \"CloseThreadpoolCleanupGroup\")>]"
      "let CloseThreadpoolCleanupGroup (group: CHandle<CleanupGroup>) : unit = NativeDefault.zeroed ()"
      ""
      "let CloseThreadpoolCleanupGroupDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"CloseThreadpoolCleanupGroup\""
      "         Parameters = [| { Name = \"group\"; Type = Pointer 64; PassBy = Value } |]"
      "         ReturnType = Void"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "let main () ="
      "    match CreateThreadpoolCleanupGroup () with"
      "    | None -> 9"
      "    | Some group ->"
      "        CloseThreadpoolCleanupGroup group"
      "        37"
      "" ]
    |> String.concat "\n"

let private readOnlyBufferProgram =
    [ "module WindowsBoundary"
      "open BAREWire.Descriptors"
      ""
      "[<FidelityExtern(\"kernel32\", \"lstrlenA\")>]"
      "let lstrlenA (text: string) : int = NativeDefault.zeroed ()"
      ""
      "let lstrlenADescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"lstrlenA\""
      "         Parameters = [| { Name = \"text\"; Type = Pointer 64; PassBy = Value } |]"
      "         ReturnType = Integer(Signed, 32)"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "let lstrlenAReadOnlyBuffer : Expr<ReadOnlyBufferDescriptor> ="
      "    <@ { Binding = \"WindowsBoundary.lstrlenA\""
      "         Parameter = 0"
      "         Extent = UncountedNulTerminated"
      "         Content = Utf8Text"
      "         Retention = DuringCall"
      "         Hypothesis = { Identity = \"win32.kernel32.lstrlena.readonly\"; Version = \"1\"; Source = \"Win32 lstrlenA\" } } @>"
      ""
      "let main () ="
      "    let a = lstrlenA \"alpha\""
      "    let b = lstrlenA \"kernel32\""
      "    if a >= 0 && a <= 32 && b >= 0 && b <= 32 then a + b else 99"
      "" ]
    |> String.concat "\n"

let private mixedActivationProgram =
    [ "module WindowsBoundary"
      "open BAREWire.Descriptors"
      ""
      "type CleanupGroup = private | OpaqueCleanupGroup"
      ""
      "[<FidelityExtern(\"kernel32\", \"CreateThreadpoolCleanupGroup\")>]"
      "let CreateThreadpoolCleanupGroup () : option<CHandle<CleanupGroup>> = NativeDefault.zeroed ()"
      ""
      "let CreateThreadpoolCleanupGroupDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"CreateThreadpoolCleanupGroup\""
      "         Parameters = [||]"
      "         ReturnType = Pointer 64"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "let CreateThreadpoolCleanupGroupResourceDescriptor : Expr<ResourceDescriptor> ="
      "    <@ { Resource = OwnedNullableReturn { Binding = \"WindowsBoundary.CloseThreadpoolCleanupGroup\"; Parameter = 0 }"
      "         Hypothesis = { Identity = \"win32.kernel32.threadpool_cleanup_group\"; Version = \"1\"; Source = \"Win32 CreateThreadpoolCleanupGroup/CloseThreadpoolCleanupGroup\" } } @>"
      ""
      "[<FidelityExtern(\"kernel32\", \"CloseThreadpoolCleanupGroup\")>]"
      "let CloseThreadpoolCleanupGroup (group: CHandle<CleanupGroup>) : unit = NativeDefault.zeroed ()"
      ""
      "let CloseThreadpoolCleanupGroupDescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"CloseThreadpoolCleanupGroup\""
      "         Parameters = [| { Name = \"group\"; Type = Pointer 64; PassBy = Value } |]"
      "         ReturnType = Void"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "[<FidelityExtern(\"kernel32\", \"lstrlenA\")>]"
      "let lstrlenA (text: string) : int = NativeDefault.zeroed ()"
      ""
      "let lstrlenADescriptor : Expr<FunctionDescriptor> ="
      "    <@ { CName = \"lstrlenA\""
      "         Parameters = [| { Name = \"text\"; Type = Pointer 64; PassBy = Value } |]"
      "         ReturnType = Integer(Signed, 32)"
      "         CallingConvention = CDecl"
      "         OwnershipTransfer = Undeclared } @>"
      ""
      "let lstrlenAReadOnlyBuffer : Expr<ReadOnlyBufferDescriptor> ="
      "    <@ { Binding = \"WindowsBoundary.lstrlenA\""
      "         Parameter = 0"
      "         Extent = UncountedNulTerminated"
      "         Content = Utf8Text"
      "         Retention = DuringCall"
      "         Hypothesis = { Identity = \"win32.kernel32.lstrlena.readonly\"; Version = \"1\"; Source = \"Win32 lstrlenA\" } } @>"
      ""
      "let private checkResource () ="
      "    match CreateThreadpoolCleanupGroup () with"
      "    | None -> 0"
      "    | Some group ->"
      "        CloseThreadpoolCleanupGroup group"
      "        1"
      ""
      "let private apply (work: int -> int) (value: int) = work value"
      ""
      "let main () ="
      "    let values = [| 10; 20; 3 |]"
      "    values.[2] <- 5"
      "    let offset = 2"
      "    let shifted = fun value -> offset + value"
      "    let mutable acc = 0"
      "    acc <- apply shifted 2 + values.[0] + values.[1] + values.[2]"
      "    let len = lstrlenA \"ok\""
      "    let okResource = checkResource ()"
      "    if acc = 39 && len >= 0 && len <= 32 && len = 2 && okResource = 1 then 37 else 1"
      "" ]
    |> String.concat "\n"

let private fidprojText (quote: string -> string) profile bareWire localArchive =
    [ "[package]"
      "name=\"WindowsBoundary\""
      "version=\"0.1.0\""
      "[compilation]"
      "target=\"cpu\""
      "[dependencies]"
      sprintf "platform={path=%s}" (quote profile)
      sprintf "barewire={path=%s}" (quote bareWire)
      "[build]"
      "sources=[\"Program.clef\"]"
      "output_kind=\"console\""
      "[link]"
      "libraries=[\"kernel32\"]"
      sprintf "archives={kernel32=%s}" (quote localArchive)
      "" ]
    |> String.concat "\n"

[<Fact>]
let ``Windows console profile proves and executes Win32 kernel32 foreign imports native entries resources and buffers`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive, "Supply COMPOSER_TEST_KERNEL32.")
    let profile = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Windows_x86_64_Console/Fidelity.Platform.fidproj"))
    let bareWire = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../BAREWire/src/BAREWire.BindingMetadata.fidproj"))
    Assert.True(File.Exists profile, "Install the matching Windows source platform checkout.")
    Assert.True(File.Exists bareWire, "Install the matching BAREWire checkout.")
    let scratch = Path.Combine(Path.GetTempPath(), "windows boundary proof " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        let localArchive = Path.Combine(scratch, "kernel32.lib")
        File.Copy(archive, localArchive)
        let quote (value: string) = Core.JsonEncoding.serialize (Core.JsonEncoding.text value)
        ManagedTools.withOwner (fun owner ->
            let compileCase (label: string) (programText: string) =
                let caseDir = Path.Combine(scratch, label)
                Directory.CreateDirectory caseDir |> ignore
                let source = Path.Combine(caseDir, "Program.clef")
                let project = Path.Combine(caseDir, "Program.fidproj")
                let output = Path.Combine(caseDir, label + ".exe")
                File.WriteAllText(project, fidprojText quote profile bareWire localArchive)
                File.WriteAllText(source, programText)
                let request =
                    ToolRequest.create
                        "dotnet"
                        [ typeof<Codegen.LinkRequest>.Assembly.Location
                          "compile"
                          project
                          "-o"
                          output
                          "--artifacts-dir"
                          Path.Combine(caseDir, "artifacts")
                          "--no-color" ]
                let result = Tool.runSynchronously owner request |> Result.defaultWith failwith
                Assert.True(result.ExitCode = 0, label + ":\n" + result.StandardOutput + result.StandardError)
                output, caseDir

            // 1. Direct scalar Win32 foreign imports
            let scalarExe, scalarDir = compileCase "scalar-imports" scalarImportsProgram
            let scalarImports = Set.ofList [ "ExitProcess"; "GetCurrentProcessId"; "GetLastError"; "SetLastError" ]
            let scalarImage = PeArtifact.observeWithAllowedImports scalarImports scalarExe |> Result.defaultWith failwith
            Assert.Equal<string list>(Set.toList scalarImports, List.sort scalarImage.Imports)
            let scalarReceiptPath =
                Directory.GetFiles(scalarDir, "artifact-receipt.json", SearchOption.AllDirectories)
                |> Array.find (fun path -> (File.ReadAllText path).Contains(scalarImage.Sha256))
            let scalarReceiptText = File.ReadAllText scalarReceiptPath
            Assert.Equal("pe-rocq", Core.JsonEncoding.parse scalarReceiptText |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create scalarExe []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)

            // 2. Module-level NativeEntry imported slot
            let entryExe, entryDir = compileCase "native-entry" nativeEntryProgram
            let entryImports = Set.ofList [ "ExitProcess"; "GetLastError"; "SetLastError" ]
            let entryImage = PeArtifact.observeWithAllowedImports entryImports entryExe |> Result.defaultWith failwith
            Assert.Equal<string list>(Set.toList entryImports, List.sort entryImage.Imports)
            Assert.Contains(".cw00000", entryImage.Sections |> List.map _.Name)
            let entryReceiptPath =
                Directory.GetFiles(entryDir, "artifact-receipt.json", SearchOption.AllDirectories)
                |> Array.find (fun path -> (File.ReadAllText path).Contains(entryImage.Sha256))
            let entryReceiptText = File.ReadAllText entryReceiptPath
            Assert.Equal("pe-rocq", Core.JsonEncoding.parse entryReceiptText |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Contains("NativeEntries", entryReceiptText)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create entryExe []) |> Result.defaultWith failwith
                Assert.Equal(73, executed.ExitCode)

            // 3. Owned nullable Win32 resources (CreateThreadpoolCleanupGroup / CloseThreadpoolCleanupGroup)
            let resourceExe, resourceDir = compileCase "resources" resourceProgram
            let resourceImports =
                Set.ofList
                    [ "CloseThreadpoolCleanupGroup"
                      "CreateThreadpoolCleanupGroup"
                      "ExitProcess"
                      "GetStdHandle"
                      "WriteFile" ]
            let resourceImage = PeArtifact.observeWithAllowedImports resourceImports resourceExe |> Result.defaultWith failwith
            Assert.Equal<string list>(Set.toList resourceImports, List.sort resourceImage.Imports)
            let resourceReceiptPath =
                Directory.GetFiles(resourceDir, "artifact-receipt.json", SearchOption.AllDirectories)
                |> Array.find (fun path -> (File.ReadAllText path).Contains(resourceImage.Sha256))
            let resourceReceiptText = File.ReadAllText resourceReceiptPath
            Assert.Equal("pe-rocq", Core.JsonEncoding.parse resourceReceiptText |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Contains("Resources", resourceReceiptText)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create resourceExe []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)

            // 4. Read-only NUL-terminated Win32 buffer (lstrlenA)
            let bufferExe, bufferDir = compileCase "readonly-buffer" readOnlyBufferProgram
            let allowedBufferImports = Set.ofList [ "ExitProcess"; "GetStdHandle"; "WriteFile"; "lstrlenA" ]
            let bufferImage = PeArtifact.observeWithAllowedImports allowedBufferImports bufferExe |> Result.defaultWith failwith
            Assert.Contains("ExitProcess", bufferImage.Imports)
            Assert.Contains("lstrlenA", bufferImage.Imports)
            Assert.True(Set.isSubset (Set.ofList bufferImage.Imports) allowedBufferImports)
            Assert.Contains(".cstr", bufferImage.Sections |> List.map _.Name)
            let bufferReceiptPath =
                Directory.GetFiles(bufferDir, "artifact-receipt.json", SearchOption.AllDirectories)
                |> Array.find (fun path -> (File.ReadAllText path).Contains(bufferImage.Sha256))
            let bufferReceiptText = File.ReadAllText bufferReceiptPath
            Assert.Equal("pe-rocq", Core.JsonEncoding.parse bufferReceiptText |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Contains("BoundaryBuffers", bufferReceiptText)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create bufferExe []) |> Result.defaultWith failwith
                Assert.Equal(13, executed.ExitCode)

            // 5. Mixed stack array + local scalar + stack closure + readonly buffer + resource
            let mixedExe, mixedDir = compileCase "mixed-stack-boundary" mixedActivationProgram
            let allowedMixedImports =
                Set.ofList
                    [ "CloseThreadpoolCleanupGroup"
                      "CreateThreadpoolCleanupGroup"
                      "ExitProcess"
                      "GetStdHandle"
                      "WriteFile"
                      "lstrlenA" ]
            let mixedImage = PeArtifact.observeWithAllowedImports allowedMixedImports mixedExe |> Result.defaultWith failwith
            Assert.True(Set.isSubset (Set.ofList mixedImage.Imports) allowedMixedImports)
            let mixedReceiptPath =
                Directory.GetFiles(mixedDir, "artifact-receipt.json", SearchOption.AllDirectories)
                |> Array.find (fun path -> (File.ReadAllText path).Contains(mixedImage.Sha256))
            let mixedReceiptText = File.ReadAllText mixedReceiptPath
            Assert.Contains("stack_combined_0_capacity", mixedReceiptText)
            Assert.Contains("Declared Kernel32 foreign imports", mixedReceiptText)
            Assert.Contains("Resource null-conversion", mixedReceiptText)
            Assert.Contains("Read-only boundary buffer", mixedReceiptText)
            Assert.Contains("Environment no-release evidence", mixedReceiptText)
            Assert.DoesNotContain("Linux AMD64", mixedReceiptText)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create mixedExe []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)

            // 6. Negative refusal checks preserve pre-existing executable output
            let preservedBytes = File.ReadAllBytes scalarExe
            let expectCompileRefusal (label: string) (manifestText: string) (programText: string) =
                let negDir = Path.Combine(scratch, label)
                Directory.CreateDirectory negDir |> ignore
                let source = Path.Combine(negDir, "Program.clef")
                let project = Path.Combine(negDir, "Program.fidproj")
                let output = Path.Combine(negDir, label + ".exe")
                File.WriteAllBytes(output, preservedBytes)
                File.WriteAllText(project, manifestText)
                File.WriteAllText(source, programText)
                let request =
                    ToolRequest.create
                        "dotnet"
                        [ typeof<Codegen.LinkRequest>.Assembly.Location
                          "compile"
                          project
                          "-o"
                          output
                          "--artifacts-dir"
                          Path.Combine(negDir, "artifacts")
                          "--no-color" ]
                let result = Tool.runSynchronously owner request |> Result.defaultWith failwith
                Assert.NotEqual(0, result.ExitCode)
                Assert.Equal<byte[]>(preservedBytes, File.ReadAllBytes output)

            expectCompileRefusal
                "refuse-implicit-libc"
                (fidprojText quote profile bareWire localArchive)
                (scalarImportsProgram.Replace("[<FidelityExtern(\"kernel32\", \"GetCurrentProcessId\")>]", "[<FidelityExtern(\"c\", \"GetCurrentProcessId\")>]"))

            expectCompileRefusal
                "refuse-missing-link-library"
                ((fidprojText quote profile bareWire localArchive).Replace("libraries=[\"kernel32\"]", "libraries=[]"))
                scalarImportsProgram
            Ok ()) |> Result.defaultWith failwith
    finally
        if Directory.Exists scratch then
            Directory.Delete(scratch, true)
