module WindowsSourceTests

open System
open System.IO
open System.Security.Cryptography
open Xunit
open Composer.Hosting
open BackEnd.LLVM
open Alex.Dialects.Core.Types

let private scalarMutationChecks project =
    let checkedProject = FrontEnd.ProjectLoader.load project |> Result.defaultWith failwith
    let revision = Core.Witnessing.publish checkedProject.CheckResult.Graph |> Result.defaultWith failwith
    let witnessed = Core.Witnessing.witness revision Core.Types.Dialects.CPU None (Set.singleton "kernel32") None
                    |> Result.mapError _.Reason |> Result.defaultWith failwith
    let input = witnessed.Input
    Assert.Equal(3, ScalarStorageArtifacts.prepare input |> List.length)
    let functions = input.Operations |> List.choose (function FuncOp(FuncDef(name, args, results, body, attrs)) -> Some(name, args, results, body, attrs) | _ -> None)
    for name, _, _, body, _ in functions do
        for position, operation in List.indexed body do
            match operation with
            | MemRefOp(MemRefOp.Store(_, pointer, indices, ty, slot)) ->
                let replace = MemRefOp(MemRefOp.Store(V(999999, 0), pointer, indices, ty, slot))
                let replacementValue = if ty = TInt(IntWidth 1) then 0I else 99I
                let changedBody = ArithOp(ArithOp.ConstI(V(999999, 0), replacementValue, ty)) :: (body |> List.mapi (fun index old -> if index = position then replace else old))
                let operations = input.Operations |> List.map (function
                    | FuncOp(FuncDef(symbol, args, results, _, attrs)) when symbol = name -> FuncOp(FuncDef(symbol, args, results, changedBody, attrs))
                    | other -> other)
                let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare {input with Operations = operations} |> ignore)
                Assert.Contains("source operand", error.Message)
            | _ -> ()
    let name, args, results, body, attrs = functions |> List.find (fun (name, _, _, _, _) -> name = "main")
    let stores = body |> List.indexed |> List.filter (fun (_, op) -> match op with MemRefOp(MemRefOp.Store _) -> true | _ -> false)
    Assert.Equal(3, stores.Length)
    let first, second = stores[0], stores[1]
    let swapped = body |> List.mapi (fun index op -> if index = fst first then snd second elif index = fst second then snd first else op)
    let altered newBody =
        let operations =
            input.Operations |> List.map (function
                | FuncOp(FuncDef(symbol, _, _, _, _)) when symbol = name -> FuncOp(FuncDef(name, args, results, newBody, attrs))
                | other -> other)
        {input with Operations = operations}
    let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare (altered swapped) |> ignore)
    Assert.Contains("startup order", error.Message)
    let readAt = body |> List.findIndex (function MemRefOp(MemRefOp.Load _) -> true | _ -> false)
    let readSequence = body |> List.skip (readAt - 2) |> List.take 3
    let moved = readSequence @ (body |> List.mapi (fun index op -> index, op) |> List.filter (fun (index, _) -> index < readAt - 2 || index > readAt) |> List.map snd)
    let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare (altered moved) |> ignore)
    Assert.Contains("precedes its initializer", error.Message)
    let dependencyStart = fst stores[1] + 1
    let dependencyCount = fst stores[2] - dependencyStart
    let dependency = body |> List.skip dependencyStart |> List.take dependencyCount
    Assert.Contains(dependency, fun operation -> match operation with SCFOp(SCFOp.If _) -> true | _ -> false)
    Assert.Contains(dependency, fun operation ->
        Core.WitnessArtifacts.flatten operation |> Seq.exists (function MemRefOp(MemRefOp.Load _) -> true | _ -> false))
    let beforeState = fst stores[0] + 1
    let reordered =
        (body |> List.take beforeState) @ dependency @
        (body |> List.skip beforeState |> List.take (dependencyStart - beforeState)) @
        (body |> List.skip (dependencyStart + dependencyCount))
    let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare (altered reordered) |> ignore)
    Assert.Contains("precedes its initializer", error.Message)
    let results, callee, arguments =
        body |> List.choose (function FuncOp(FuncCall(results, callee, arguments)) -> Some(results, callee, arguments) | _ -> None) |> List.exactlyOne
    let duplicate = FuncOp(FuncCall(results |> List.mapi (fun index value -> {value with SSA = V(999991, index)}),
                                   callee, arguments |> List.mapi (fun index value -> {value with SSA = Arg index})))
    let early = [ArithOp(ArithOp.ConstI(V(999990, 0), 1I, TInt(IntWidth 1)))
                 SCFOp(SCFOp.If(V(999990, 0), [duplicate; SCFOp(SCFOp.Yield [])], None, None))]
    let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare (altered (early @ body)) |> ignore)
    Assert.Contains("exactly one direct source entry call", error.Message)

[<Fact>]
let ``Windows source publication retains solver Rocq and native ABI gates`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive, "Supply COMPOSER_TEST_KERNEL32.")
    let profile = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Windows_x86_64_Console/Fidelity.Platform.fidproj"))
    Assert.True(File.Exists profile, "Install the matching Windows source platform checkout.")
    let scratch = Path.Combine(Path.GetTempPath(), "windows source proof " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        let localArchive = Path.Combine(scratch, "kernel32.lib")
        File.Copy(archive, localArchive)
        if not (OperatingSystem.IsWindows()) then
            File.SetUnixFileMode(localArchive, File.GetUnixFileMode(localArchive) ||| UnixFileMode.UserWrite)
        let source = Path.Combine(scratch, "Program.clef")
        let project = Path.Combine(scratch, "Program.fidproj")
        let output = Path.Combine(scratch, "program.exe")
        let quote (value: string) = Core.JsonEncoding.serialize (Core.JsonEncoding.text value)
        File.WriteAllText(project, sprintf """[package]
name="WindowsSource"
version="0.1.0"
[compilation]
target="cpu"
[dependencies]
platform={path=%s}
[build]
sources=["Program.clef"]
output_kind="console"
[link]
libraries=["kernel32"]
archives={kernel32=%s}
""" (quote profile) (quote localArchive))
        ManagedTools.withOwner (fun owner ->
            let compile environment =
                let request = ToolRequest.create "dotnet" [typeof<Codegen.LinkRequest>.Assembly.Location; "compile"; project; "-o"; output; "--artifacts-dir"; Path.Combine(scratch, "artifacts"); "--no-color"]
                Tool.runSynchronously owner { request with Environment = environment } |> Result.defaultWith failwith
            File.WriteAllText(source, "module WindowsSource\nlet main () = 37\n")
            let result = compile Map.empty
            Assert.True(result.ExitCode = 0, result.StandardOutput + result.StandardError)
            let image = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Equal<string list>(["ExitProcess"], image.Imports)
            let receipts = Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
            let receiptPath = Assert.Single receipts
            let receipt = Core.JsonEncoding.parse (File.ReadAllText receiptPath)
            Assert.Equal("pe-rocq", receipt |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Equal(SHA256.HashData(File.ReadAllBytes output) |> Convert.ToHexString, receipt |> Core.JsonEncoding.field "ArtifactSha256" |> Core.JsonEncoding.asText)
            Assert.Contains("windows_exit_range", File.ReadAllText receiptPath)
            Assert.DoesNotContain("Linux AMD64", File.ReadAllText receiptPath)
            Assert.True(File.Exists(Path.Combine(Path.GetDirectoryName receiptPath, "windows-entry.json")))
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
            let storageText = "module WindowsSource\nlet mutable choose = true\nlet mutable state = 37\nlet initial = if choose then state else 0\nlet main () =\n    state <- 41\n    if initial = 37 && state = 41 && \"retained pool\".Length = 13 then 37 else 1\n"
            File.WriteAllText(source, storageText)
            scalarMutationChecks project
            let storageResult = compile Map.empty
            Assert.True(storageResult.ExitCode = 0, storageResult.StandardOutput + storageResult.StandardError)
            let storageImage = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Contains(storageImage.Sections, fun section -> section.Name = ".cstr")
            Assert.Contains(storageImage.Sections, fun section -> section.Name.StartsWith(".cw"))
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
            let storageReceipt = Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
                                 |> Array.map File.ReadAllText |> Array.find (fun text -> text.Contains(storageImage.Sha256))
            Assert.Contains("pool_bytes_correspond", storageReceipt)
            Assert.Contains("scalar_storage_0_extent", storageReceipt)
            Assert.Contains("scalar_space_0_aggregate", storageReceipt)
            let arrayText = "module WindowsSource\nlet values = [| 11; 37; 19 |]\nlet other = [| -500; 2300; 3100 |]\nlet main () =\n    if values.[1] = 37 && other.[0] = -500 && values.Length = 3 && \"retained pool\".Length = 13 then 37 else 1\n"
            File.WriteAllText(source, arrayText)
            let checkedArrays = FrontEnd.ProjectLoader.load project |> Result.defaultWith failwith
            let arrayRevision = Core.Witnessing.publish checkedArrays.CheckResult.Graph |> Result.defaultWith failwith
            let arrayWitness = Core.Witnessing.witness arrayRevision Core.Types.Dialects.CPU None (Set.singleton "kernel32") None |> Result.mapError _.Reason |> Result.defaultWith failwith
            let arrayPlan = ArrayStorageArtifacts.prepare arrayWitness.Input
            Assert.Equal(2, arrayPlan.Arrays.Length)
            let sections = Codegen.immutableStorage arrayWitness.Input.Operations |> WindowsStorage.immutableSections None
            let reversed = Codegen.immutableStorage arrayWitness.Input.Operations |> List.rev |> WindowsStorage.immutableSections None
            Assert.Equal<Map<string,string>>(sections,reversed)
            Assert.Equal(2, ScalarStorageArtifacts.prepareWithViews arrayPlan.Views arrayWitness.Input |> List.length)
            let rec alterMemory change operation =
                let map = List.map (alterMemory change)
                match operation with
                | MemRefOp memory -> MemRefOp(change memory)
                | FuncOp(FuncDef(name,args,results,body,attrs)) -> FuncOp(FuncDef(name,args,results,map body,attrs))
                | SCFOp(SCFOp.If(condition,yes,no,result)) -> SCFOp(SCFOp.If(condition,map yes,Option.map map no,result))
                | SCFOp(SCFOp.While(before,after)) -> SCFOp(SCFOp.While(map before,map after))
                | SCFOp(SCFOp.For(index,lower,upper,step,body)) -> SCFOp(SCFOp.For(index,lower,upper,step,map body))
                | SCFOp(SCFOp.IndexSwitch(value,cases,fallback,result)) -> SCFOp(SCFOp.IndexSwitch(value,cases |> List.map (fun (tag,body)->tag,map body),map fallback,result))
                | Block(label,body) -> Block(label,map body)
                | Region body -> Region(map body)
                | _ -> operation
            for target in arrayPlan.Memory do
                let changed =
                    match target with
                    | MemRefOp.GetGlobal(result,name,ty) -> MemRefOp.GetGlobal(result,name + "_wrong",ty)
                    | MemRefOp.Cast(result,_,sourceTy,targetTy) -> MemRefOp.Cast(result,V(999980,0),sourceTy,targetTy)
                    | MemRefOp.Load(result,_,indices,ty,slot) -> MemRefOp.Load(result,V(999980,0),indices,ty,slot)
                    | MemRefOp.Dim(result,_,index,ty) -> MemRefOp.Dim(result,V(999980,0),index,ty)
                    | _ -> failwith "Unexpected array memory test inventory"
                let operations = arrayWitness.Input.Operations |> List.map (alterMemory (fun memory -> if memory = target then changed else memory))
                Assert.ThrowsAny<Exception>(fun () -> ArrayStorageArtifacts.prepare {arrayWitness.Input with Operations = operations} |> ignore) |> ignore
            let descriptor = ScalarStorageArtifacts.prepareWithViews arrayPlan.Views arrayWitness.Input |> List.head
            let store = descriptor.Memory |> List.find (function MemRefOp.Store _ -> true | _ -> false)
            let operations = arrayWitness.Input.Operations |> List.map (alterMemory (fun memory ->
                if memory <> store then memory else
                match memory with MemRefOp.Store(_,pointer,indices,ty,slot) -> MemRefOp.Store(V(999981,0),pointer,indices,ty,slot) | _ -> memory))
            Assert.ThrowsAny<Exception>(fun () -> ScalarStorageArtifacts.prepareWithViews arrayPlan.Views {arrayWitness.Input with Operations = operations} |> ignore) |> ignore
            let arrayResult = compile Map.empty
            Assert.True(arrayResult.ExitCode = 0, arrayResult.StandardOutput + arrayResult.StandardError)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
            let original = File.ReadAllBytes output
            let arrayImage = PeArtifact.observe output |> Result.defaultWith failwith
            let arrayReceipt = Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
                               |> Array.map File.ReadAllText |> Array.find (fun text -> text.Contains(arrayImage.Sha256))
            Assert.Contains("array_0_bytes", arrayReceipt)
            Assert.Contains("array_access_0_bounds", arrayReceipt)
            Assert.Contains("array_space_0_capacity", arrayReceipt)
            Assert.Contains("pool_bytes_correspond", arrayReceipt)
            let mutableText = "module WindowsSource\nlet mutable position = 1\nlet main () =\n    let values = [| 11; 37; 19 |]\n    values.[position] <- 300\n    if values.[position] = 300 then\n        position <- -1\n        37\n    else 2\n"
            File.WriteAllText(source, mutableText)
            let mutableChecked = FrontEnd.ProjectLoader.load project |> Result.defaultWith failwith
            let mutableRevision = Core.Witnessing.publish mutableChecked.CheckResult.Graph |> Result.defaultWith failwith
            let mutableWitness = Core.Witnessing.witness mutableRevision Core.Types.Dialects.CPU None (Set.singleton "kernel32") None |> Result.mapError _.Reason |> Result.defaultWith failwith
            let mutablePlan = ArrayStorageArtifacts.prepare mutableWitness.Input
            Assert.Single(mutablePlan.StackArrays) |> ignore
            Assert.NotEmpty(mutablePlan.DynamicBounds)
            let rec alterGuard change operation =
                let map = List.map (alterGuard change)
                match operation with
                | Assert _ -> change operation
                | FuncOp(FuncDef(name,args,results,body,attrs)) -> FuncOp(FuncDef(name,args,results,map body,attrs))
                | SCFOp(SCFOp.If(condition,yes,no,result)) -> SCFOp(SCFOp.If(condition,map yes,Option.map map no,result))
                | Block(label,body) -> Block(label,map body)
                | Region body -> Region(map body)
                | _ -> operation
            for change in [ (fun _ -> Region []); (function Assert(_,message) -> Assert(V(999979,0),message) | other -> other) ] do
                let operations = mutableWitness.Input.Operations |> List.map (alterGuard change)
                let error = Assert.ThrowsAny<Exception>(fun () -> ArrayStorageArtifacts.prepare {mutableWitness.Input with Operations = operations} |> ignore)
                Assert.Contains("Missing or duplicate exact source operation",error.Message)
            let operations = mutableWitness.Input.Operations |> List.map (alterGuard (fun guard -> SCFOp(SCFOp.If(V(999977,0),[guard],None,None))))
            let misplaced = Assert.ThrowsAny<Exception>(fun () -> ArrayStorageArtifacts.prepare {mutableWitness.Input with Operations = operations} |> ignore)
            Assert.Contains("same block",misplaced.Message)
            let rec delayGuards operation =
                let map body =
                    let guards, rest = body |> List.map delayGuards |> List.partition (function Assert _ -> true | _ -> false)
                    rest @ guards
                match operation with
                | FuncOp(FuncDef(name,args,results,body,attrs)) -> FuncOp(FuncDef(name,args,results,map body,attrs))
                | SCFOp(SCFOp.If(condition,yes,no,result)) -> SCFOp(SCFOp.If(condition,map yes,Option.map map no,result))
                | _ -> operation
            let operations = mutableWitness.Input.Operations |> List.map delayGuards
            let delayed = Assert.ThrowsAny<Exception>(fun () -> ArrayStorageArtifacts.prepare {mutableWitness.Input with Operations = operations} |> ignore)
            Assert.Contains("same block",delayed.Message)
            for target in mutablePlan.Memory do
                let changed = match target with
                              | MemRefOp.Alloca(result,ty,_) -> MemRefOp.Alloca(result,ty,Some 4096)
                              | MemRefOp.Store(_,pointer,indices,ty,slot) -> MemRefOp.Store(V(999978,0),pointer,indices,ty,slot)
                              | other -> other
                if changed <> target then
                    let operations = mutableWitness.Input.Operations |> List.map (alterMemory (fun memory -> if memory = target then changed else memory))
                    Assert.ThrowsAny<Exception>(fun () -> ArrayStorageArtifacts.prepare {mutableWitness.Input with Operations = operations} |> ignore) |> ignore
            let mutableResult = compile Map.empty
            Assert.True(mutableResult.ExitCode = 0, mutableResult.StandardOutput + mutableResult.StandardError)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
            let mutableImage = PeArtifact.observe output |> Result.defaultWith failwith
            let mutableReceiptPath = Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
                                     |> Array.find (fun path -> (File.ReadAllText path).Contains(mutableImage.Sha256))
            let mutableReceipt = File.ReadAllText mutableReceiptPath
            Assert.Contains("stack_array_0_layout", mutableReceipt)
            Assert.Contains("array_dynamic_0_guard", mutableReceipt)
            let linked = EnvironmentLLVM.observe (Path.Combine(Path.GetDirectoryName mutableReceiptPath,"windows-input-0.bc")) |> Result.defaultWith failwith
            WindowsStackStorage.verify mutableWitness.Input mutablePlan linked
            for change in [ (fun (row: EnvironmentLLVM.Instruction) -> {row with Alignment = 4096})
                            (fun row -> {row with Operands = [EnvironmentLLVM.Integer(64,4096L)]})
                            (fun row -> {row with Block = 999}) ] do
                let functions = linked.Functions |> List.map (fun fn ->
                    {fn with Instructions = fn.Instructions |> List.map (fun row -> if row.Opcode = 26 then change row else row)})
                let changed = {linked with Functions = functions}
                Assert.ThrowsAny<Exception>(fun () -> WindowsStackStorage.verify mutableWitness.Input mutablePlan changed) |> ignore
            let loopText = mutableText.Replace("values.[position] <- 300","while position < 3 do\n        values.[position] <- 300\n        position <- position + 1").Replace("if values.[position] = 300", "if values.[1] = 300")
            File.WriteAllText(source,loopText)
            let loopResult = compile Map.empty
            Assert.True(loopResult.ExitCode = 0,loopResult.StandardOutput + loopResult.StandardError)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37,executed.ExitCode)
            for index, readOnly in [-1,false;3,false;-1,true;3,true] do
                let text = mutableText.Replace("position = 1",sprintf "position = %d" index)
                let text = if readOnly then text.Replace("values.[position] <- 300","values.[1] <- 300") else text
                File.WriteAllText(source, text)
                let failureResult = compile Map.empty
                Assert.True(failureResult.ExitCode = 0, failureResult.StandardOutput + failureResult.StandardError)
                if OperatingSystem.IsWindows() then
                    let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                    Assert.Equal(1, executed.ExitCode)
                    Assert.Contains("Array index out of bounds", executed.StandardError)
            let localText = "module WindowsSource\nlet main () =\n    let mutable total = 0\n    let values = [| 11; 37; 19 |]\n    for index = 0 to 2 do\n        values.[index] <- 300\n        total <- 37\n    if total = 37 && values.[1] = 300 then 37 else 2\n"
            File.WriteAllText(source, localText)
            let localChecked = FrontEnd.ProjectLoader.load project |> Result.defaultWith failwith
            let localRevision = Core.Witnessing.publish localChecked.CheckResult.Graph |> Result.defaultWith failwith
            let localWitness = Core.Witnessing.witness localRevision Core.Types.Dialects.CPU None (Set.singleton "kernel32") None |> Result.mapError _.Reason |> Result.defaultWith failwith
            let localCells = LocalScalarArtifacts.prepare localWitness.Input
            Assert.Equal(2,localCells.Length)
            for cell in localCells do
                for target in cell.Memory do
                    let changed = match target with
                                  | MemRefOp.Alloca(result,ty,_) -> MemRefOp.Alloca(result,ty,Some 4096)
                                  | MemRefOp.Store(_,pointer,indices,ty,slot) -> MemRefOp.Store(V(999963,0),pointer,indices,ty,slot)
                                  | MemRefOp.Load(result,pointer,_,ty,slot) -> MemRefOp.Load(result,pointer,[V(999964,0)],ty,slot)
                                  | other -> other
                    let operations = localWitness.Input.Operations |> List.map (alterMemory (fun operation -> if operation=target then changed else operation))
                    Assert.NotEqual<MLIROp list>(localWitness.Input.Operations,operations)
                    let error = Assert.ThrowsAny<Exception>(fun () -> LocalScalarArtifacts.prepare {localWitness.Input with Operations=operations} |> ignore)
                    Assert.Contains("source operation",error.Message)
            let localResult = compile Map.empty
            Assert.True(localResult.ExitCode = 0, localResult.StandardOutput + localResult.StandardError)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
            let localImage = PeArtifact.observe output |> Result.defaultWith failwith
            let localReceiptPath = Directory.GetFiles(scratch,"artifact-receipt.json",SearchOption.AllDirectories) |> Array.find (fun path -> (File.ReadAllText path).Contains(localImage.Sha256))
            Assert.Contains("stack_scalar_0_layout",File.ReadAllText localReceiptPath)
            Assert.Contains("stack_combined_0_capacity",File.ReadAllText localReceiptPath)
            let localLinked = EnvironmentLLVM.observe (Path.Combine(Path.GetDirectoryName localReceiptPath,"windows-input-0.bc")) |> Result.defaultWith failwith
            let localArrays = ArrayStorageArtifacts.prepare localWitness.Input
            WindowsStackStorage.verifyWithLocals localWitness.Input localArrays localCells localLinked
            let tooSmall = {localArrays with StackArrays=localArrays.StackArrays |> List.map (fun array -> {array with Capacity=16L})}
            let budgetFailure = Assert.ThrowsAny<Exception>(fun () -> WindowsStackStorage.verifyWithLocals localWitness.Input tooSmall (localCells |> List.map (fun cell -> {cell with Capacity=16L})) localLinked)
            Assert.Contains("complete activation budget",budgetFailure.Message)
            for change in [ (fun (row: EnvironmentLLVM.Instruction) -> {row with Alignment=4096})
                            (fun row -> {row with Operands=[EnvironmentLLVM.Integer(64,2L)]})
                            (fun row -> {row with Block=1}) ] do
                let altered = {localLinked with Functions=localLinked.Functions |> List.map (fun fn -> {fn with Instructions=fn.Instructions |> List.map (fun row -> if row.Opcode=26 then change row else row)})}
                Assert.ThrowsAny<Exception>(fun () -> WindowsStackStorage.verifyWithLocals localWitness.Input localArrays localCells altered) |> ignore
            let scalarOnly = "module WindowsSource\nlet main () =\n    let mutable flag = false\n    let mutable value = 0\n    flag <- true\n    value <- 300\n    if flag && value = 300 then 37 else 2\n"
            let dynamicLimit = localText.Replace("let mutable total = 0","let mutable total = 0\n    let mutable limit = 2\n    limit <- 1").Replace("0 to 2","0 to limit")
            for text in [scalarOnly; dynamicLimit; localText.Replace("0 to 2","2 downto 0")] do
                File.WriteAllText(source,text)
                let result = compile Map.empty
                Assert.True(result.ExitCode=0,text+"\n"+result.StandardOutput+result.StandardError)
                if OperatingSystem.IsWindows() then
                    let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                    Assert.Equal(37,executed.ExitCode)
            let emptyAscending = localText.Replace("0 to 2","3 to 2").Replace("total = 37 && values.[1] = 300","total = 0 && values.[1] = 37")
            let deadBody = "module WindowsSource\nlet main () =\n    let mutable total = 0\n    while (total <- 37; false) do\n        let dead = [| 1; 2 |]\n        total <- dead.[99]\n    if false then\n        let unused = [| 1; 2; 3 |]\n        total <- unused.[99]\n    if total = 37 then 37 else 2\n"
            let boundEffects = "module WindowsSource\nlet main () =\n    let mutable total = 0\n    for index = (total <- 11; 3) to (total <- 37; 2) do\n        total <- 99\n    if total = 37 then 37 else 2\n"
            for text in [emptyAscending; emptyAscending.Replace("3 to 2","0 downto 1"); deadBody; boundEffects] do
                File.WriteAllText(source,text)
                let loaded = FrontEnd.ProjectLoader.load project |> Result.defaultWith failwith
                let revision = Core.Witnessing.publish loaded.CheckResult.Graph |> Result.defaultWith failwith
                Assert.DoesNotContain(revision.Nodes.Values,fun node -> node.IsReachable && match node.Kind with Fidelity.PSG.SemanticKind.WhileLoop _ -> true | _ -> false)
                let result = compile Map.empty
                Assert.True(result.ExitCode=0,text+"\n"+result.StandardOutput+result.StandardError)
                if OperatingSystem.IsWindows() then
                    let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                    Assert.Equal(37,executed.ExitCode)
            for range in ["-1 to 2";"0 to 3"] do
                File.WriteAllText(source,localText.Replace("0 to 2",range))
                let result = compile Map.empty
                Assert.True(result.ExitCode=0,result.StandardOutput+result.StandardError)
                if OperatingSystem.IsWindows() then
                    let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                    Assert.Equal(1,executed.ExitCode)
                    Assert.Contains("bounds",executed.StandardOutput+executed.StandardError)
            // Restore the immutable baseline used by the publication refusal checks.
            File.WriteAllText(source, arrayText)
            let restored = compile Map.empty
            Assert.True(restored.ExitCode = 0, restored.StandardOutput + restored.StandardError)
            let original = File.ReadAllBytes output
            for body, expected in ["let main () = 2147483648", "signed 32-bit"; "[<EntryPoint>]\nlet main _ = 37", "no-argument"] do
                File.WriteAllText(source, "module WindowsSource\n" + body + "\n")
                let rejected = compile Map.empty
                Assert.NotEqual(0, rejected.ExitCode)
                Assert.Contains(expected, rejected.StandardOutput + rejected.StandardError)
                Assert.Equal<byte[]>(original, File.ReadAllBytes output)
            File.WriteAllText(source, arrayText)
            let rejected = compile (Map.ofList ["COMPOSER_ROCQ", Path.Combine(scratch, "missing-rocq")])
            Assert.NotEqual(0, rejected.ExitCode)
            Assert.Equal<byte[]>(original, File.ReadAllBytes output)
            let wrapperDirectory = Path.Combine(scratch, "proof wrapper")
            Directory.CreateDirectory wrapperDirectory |> ignore
            for file in Directory.GetFiles(Path.Combine(AppContext.BaseDirectory, "native-tool-fixture")) do
                File.Copy(file, Path.Combine(wrapperDirectory, Path.GetFileName file))
            let wrapper = Path.Combine(wrapperDirectory, if OperatingSystem.IsWindows() then "NativeToolFixture.exe" else "NativeToolFixture")
            if not (OperatingSystem.IsWindows()) then
                File.SetUnixFileMode(wrapper, File.GetUnixFileMode(wrapper) ||| UnixFileMode.UserExecute)
            let rocq = ProofTools.resolve "rocq" |> Result.defaultWith failwith
            let log = Path.Combine(scratch, "rocq-arguments.log")
            File.WriteAllText(Path.Combine(wrapperDirectory, "solver-recording.json"),
                Core.JsonEncoding.object [
                    "solver", Core.JsonEncoding.text rocq
                    "log", Core.JsonEncoding.text log
                    "tamperArchive", Core.JsonEncoding.text localArchive
                ] |> Core.JsonEncoding.serialize)
            let environment = ProofTools.environment rocq |> Map.add "COMPOSER_ROCQ" wrapper
            let previousHash = SHA256.HashData(File.ReadAllBytes localArchive) |> Convert.ToHexString
            let rejected = compile environment
            Assert.NotEqual(0, rejected.ExitCode)
            Assert.True((rejected.StandardOutput + rejected.StandardError).Contains("archive", StringComparison.OrdinalIgnoreCase), rejected.StandardOutput + rejected.StandardError)
            Assert.NotEqual<string>(previousHash, SHA256.HashData(File.ReadAllBytes localArchive) |> Convert.ToHexString)
            Assert.Contains(".v", File.ReadAllText log)
            Assert.Equal<byte[]>(original, File.ReadAllBytes output)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(scratch, true)
