module WindowsClosureTests

open System
open System.IO
open Xunit
open Composer.Hosting
open BackEnd.LLVM

let private programClosuresSource =
    [ "module WindowsClosures"
      "[<Measure>] type m"
      "let make (offset: int<m>) (unused: int) ="
      "    Console.writeln \"formed\""
      "    fun (value: int<m>) -> value + offset"
      "let first = make 3<m> (Console.writeln \"FAIL unused argument\"; 0)"
      "let second = make 4<m> 0"
      "let alias = first"
      "let unused = make 99<m> 0"
      "let main () ="
      "    Console.writeln \"start\""
      "    if first 1<m> = 4<m> then Console.writeln \"first\" else Console.writeln \"FAIL first\""
      "    if second 2<m> = 6<m> then Console.writeln \"second\" else Console.writeln \"FAIL second\""
      "    if alias 3<m> = 6<m> then Console.writeln \"alias\" else Console.writeln \"FAIL alias\""
      "    if first 5<m> = 8<m> then Console.writeln \"shared\" else Console.writeln \"FAIL shared\""
      "    37"
      "" ]
    |> String.concat "\n"

let private stackClosuresSource =
    [ "module WindowsClosures"
      "[<Measure>] type s"
      "let scalar offset ="
      "    let add value = offset + value"
      "    add 10 + add 20"
      "let recursive offset ="
      "    let rec sum count ="
      "        if count = 0 then offset"
      "        else offset + sum (count - 1)"
      "    sum 3"
      "let returned offset ="
      "    let make extra = fun value -> offset + extra + value"
      "    let first = make 3"
      "    let second = make 5"
      "    first 4 + second 6"
      "let nested offset ="
      "    let outer first ="
      "        let inner second = offset + first + second"
      "        inner 3"
      "    outer 2"
      "let keepText (text: string) (value: int) = String.length text + value"
      "let applyText (callback: int -> int) (used: int) = callback used"
      "let makeText (flag: bool) ="
      "    let text = if flag then \"hello\" else \"world!\""
      "    ((fun (value: int) -> keepText text value): int -> int)"
      "let functionValue (work: int -> int) ="
      "    let invoke value = work value"
      "    invoke 4 + invoke 6"
      "let measured (offset: float<1/s>) ="
      "    let add (value: float<1/s>) = offset + value"
      "    add 3.0<1/s>"
      "let main () ="
      "    let offset = 7"
      "    let mutable trace = 0"
      "    let emit = fun value -> trace <- trace * 10 + value; value"
      "    let ordered first second = offset + first + second"
      "    let orderedResult = (ordered: int -> int -> int) (emit 1) (emit 2)"
      "    let values = [| 0; 9 |]"
      "    values.[0] <- 7"
      "    let arraySum = values.[0] + values.[1]"
      "    let captured = fun value -> offset + value"
      "    let textClosureA = makeText false"
      "    let textClosureB = makeText true"
      "    if scalar 7 <> 44 then 21"
      "    elif recursive 7 <> 28 then 22"
      "    elif returned 7 <> 32 then 23"
      "    elif nested 7 <> 12 then 24"
      "    elif arraySum <> 16 then 25"
      "    elif applyText textClosureA 7 + applyText textClosureB 8 <> 26 then 26"
      "    elif functionValue captured <> 24 then 27"
      "    elif measured 2.0<1/s> <> 5.0<1/s> then 28"
      "    elif orderedResult <> 10 || trace <> 12 then 29"
      "    else 37"
      "" ]
    |> String.concat "\n"

let private callableCellsSource =
    [ "module WindowsClosures"
      "let mutable selected: int -> int -> int = fun left right -> left + right"
      "let add (left: int) (right: int) = left + right"
      "let subtract (left: int) (right: int) = left - right"
      "let invoke (work: int -> int -> int) (left: int) (right: int) : int ="
      "    let saved = work"
      "    saved left right"
      "let localSwitch (left: int) (right: int) ="
      "    let mutable localSelected: int -> int -> int = add"
      "    let first = localSelected left right"
      "    localSelected <- subtract"
      "    first * 10 + localSelected left right"
      "let main () ="
      "    let saved = selected"
      "    selected <- fun left right -> left - right"
      "    if invoke saved 7 3 = 10 && selected 7 3 = 4 && localSwitch 7 3 = 104 then 37 else 91"
      "" ]
    |> String.concat "\n"

let private fidprojText (quote: string -> string) profile localArchive =
    [ "[package]"
      "name=\"WindowsClosures\""
      "version=\"0.1.0\""
      "[compilation]"
      "target=\"cpu\""
      "[dependencies]"
      sprintf "platform={path=%s}" (quote profile)
      "[build]"
      "sources=[\"Program.clef\"]"
      "output_kind=\"console\""
      "[link]"
      "libraries=[\"kernel32\"]"
      sprintf "archives={kernel32=%s}" (quote localArchive)
      "" ]
    |> String.concat "\n"

[<Fact>]
let ``Windows console profile proves and executes program closures, stack environments, and callable cells`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive, "Supply COMPOSER_TEST_KERNEL32.")
    let profile = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Windows_x86_64_Console/Fidelity.Platform.fidproj"))
    Assert.True(File.Exists profile, "Install the matching Windows source platform checkout.")
    let scratch = Path.Combine(Path.GetTempPath(), "windows closure proof " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        let localArchive = Path.Combine(scratch, "kernel32.lib")
        File.Copy(archive, localArchive)
        let source = Path.Combine(scratch, "Program.clef")
        let project = Path.Combine(scratch, "Program.fidproj")
        let output = Path.Combine(scratch, "program.exe")
        let quote (value: string) = Core.JsonEncoding.serialize (Core.JsonEncoding.text value)
        File.WriteAllText(project, fidprojText quote profile localArchive)
        ManagedTools.withOwner (fun owner ->
            let compile () =
                let request = ToolRequest.create "dotnet" [typeof<Codegen.LinkRequest>.Assembly.Location; "compile"; project; "-o"; output; "--artifacts-dir"; Path.Combine(scratch, "artifacts"); "--no-color"]
                Tool.runSynchronously owner request |> Result.defaultWith failwith
            let receiptFor (image: PeArtifact.Image) =
                Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
                |> Array.map File.ReadAllText
                |> Array.find (fun text -> text.Contains(image.Sha256))

            // 1. Program-lifetime scalar closures (.cw00000-.cw00002 + .cstr)
            File.WriteAllText(source, programClosuresSource)
            let programResult = compile ()
            Assert.True(programResult.ExitCode = 0, programResult.StandardOutput + programResult.StandardError)
            let programImage = PeArtifact.observe output |> Result.defaultWith failwith
            for sectionName in [".cstr"; ".cw00000"; ".cw00001"; ".cw00002"] do
                Assert.Contains(programImage.Sections, fun section -> section.Name = sectionName)
            let programReceipt = receiptFor programImage
            Assert.Equal("pe-rocq", Core.JsonEncoding.parse programReceipt |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Contains("WritableEnvironments", programReceipt)
            Assert.Contains("LoweredEnvironments", programReceipt)
            Assert.Contains("environment_0_extent", programReceipt)
            Assert.Contains("environment_0_1_distinct", programReceipt)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
                Assert.Equal("formed\r\nformed\r\nformed\r\nstart\r\nfirst\r\nsecond\r\nalias\r\nshared\r\n".Replace("\r\n", "\n"), executed.StandardOutput.Replace("\r\n", "\n"))
                Assert.Equal("", executed.StandardError)

            // 2. Stack-allocated closures, shared mutable cell capture, and co-existing stack array
            File.WriteAllText(source, stackClosuresSource)
            let stackResult = compile ()
            Assert.True(stackResult.ExitCode = 0, stackResult.StandardOutput + stackResult.StandardError)
            let stackImage = PeArtifact.observe output |> Result.defaultWith failwith
            let stackReceipt = receiptFor stackImage
            Assert.Equal("pe-rocq", Core.JsonEncoding.parse stackReceipt |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Contains("stack_array_0_layout", stackReceipt)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
                Assert.Equal("", executed.StandardError)

            // 3. Program-lifetime and stack-scoped mutable callable cells
            File.WriteAllText(source, callableCellsSource)
            let cellResult = compile ()
            Assert.True(cellResult.ExitCode = 0, cellResult.StandardOutput + cellResult.StandardError)
            let cellImage = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Contains(cellImage.Sections, fun section -> section.Name = ".cw00000")
            let cellReceipt = receiptFor cellImage
            Assert.Equal("pe-rocq", Core.JsonEncoding.parse cellReceipt |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Contains("callable_cell_0_extent", cellReceipt)
            Assert.Contains("callable_cell_0_permissions", cellReceipt)
            Assert.Contains("callable_cell_0_capacity", cellReceipt)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
                Assert.Equal("", executed.StandardError)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(scratch, true)
