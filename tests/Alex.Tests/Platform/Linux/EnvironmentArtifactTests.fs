module Alex.Tests.EnvironmentArtifactTests

open System
open System.IO
open System.Diagnostics
open Fidelity.Data.JSON
module J = Core.JsonEncoding
module Snapshot = BackEnd.LLVM.EnvironmentArtifacts
module E = BackEnd.LLVM.EnvironmentLLVM
open Xunit
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

let private suiteDirectory = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "..", ".."))

let private good = function Ok value -> value | Error reason -> failwith reason

module private CompanionView =
    let integer bits : E.MemoryType = { Kind = 8; IntegerBits = Some bits; Spelling = sprintf "i%d" bits }
    let row index opcode bits operands : E.Instruction =
        { Index = index; Block = 0; Opcode = opcode; Bits = bits; Alignment = 0
          Operands = operands; Callee = None; CallTarget = None; BranchCondition = None
          PhiIncoming = []; MemoryType = None; AddressSpace = None; InBounds = None
          Comparison = None; CallSignature = None }
    let descriptor pointer count = E.Aggregate [pointer; pointer; E.Integer(64, 0L); E.Aggregate [count]; E.Aggregate [E.Integer(64, 1L)]]
    let fixture () : E.Function =
        let rows =
            [ row 1 45 0 [E.Parameter 0; E.Integer(32, 0L)]
              row 2 45 32 [E.Parameter 0; E.Integer(32, 0L)]
              row 3 32 64 [E.Computed 2]
              { row 4 26 0 [E.Integer(64, 48L)] with Alignment = 8; MemoryType = Some(integer 8) }
              { row 5 42 1 [E.Computed 1; E.NullPointer] with Comparison = Some 33 }
              row 6 46 8 [E.Computed 5; E.Integer(8, 1L); E.Integer(8, 0L)]
              { row 7 28 0 [E.Computed 6; E.Computed 4] with MemoryType = Some(integer 8) }
              { row 8 29 0 [E.Computed 4; E.Integer(64, 8L)] with MemoryType = Some(integer 8) }
              row 9 28 0 [descriptor (E.Computed 1) (E.Computed 3); E.Computed 8]
              { row 10 27 8 [E.Computed 4] with MemoryType = Some(integer 8) }
              { row 11 42 1 [E.Computed 10; E.Integer(8, 1L)] with Comparison = Some 32 }
              { row 12 45 0 [E.Computed 11] with Callee = Some "guard"; CallTarget = Some(E.Global "guard") }
              { row 21 27 0 [E.Computed 8] with MemoryType = Some { Kind = 10; IntegerBits = None; Spelling = "{ ptr, ptr, i64, [1 x i64], [1 x i64] }" } }
              { row 22 42 1 [E.Extract(E.Computed 21, [3; 0]); E.Integer(64, 0L)] with Comparison = Some 34 }
              { row 23 45 0 [E.Computed 22] with Callee = Some "guard"; CallTarget = Some(E.Global "guard") }
              { row 26 27 8 [E.Extract(E.Computed 21, [1])] with MemoryType = Some(integer 8) }
              { row 27 42 1 [E.Computed 26; E.Integer(8, 65L)] with Comparison = Some 32 }
              row 30 1 0 [E.Computed 27] ]
        { Symbol = "probe"; ParameterCount = 1; Blocks = 1; Instructions = rows
          ControlFlow = [{ Index = 0; Instructions = rows |> List.map _.Index; Terminator = 30; Successors = [] }]
          Parameters = [{ Kind = 12; IntegerBits = None; Spelling = "ptr" }]
          Result = integer 1; CallingConvention = 0u; Variadic = false }
    let verifyWithInvalidations invalidations fn =
        Snapshot.verifyCompanionView fn (Set.singleton "guard") 1 2 [0; 1] 8 48 8
            { TagCount = 1; PayloadCount = 1; Reads = [100, 0L]
              Consumers = [{ Expression = Snapshot.ReadValue 100; Constant = 65L; Bits = 8; Ordinal = 0; Count = 1 }] }
            invalidations
    let verify fn = verifyWithInvalidations [] fn
    let change index f (fn: E.Function) = { fn with Instructions = fn.Instructions |> List.map (fun row -> if row.Index = index then f row else row) }

[<Theory>]
[<InlineData("exact")>]
[<InlineData("offset32")>]
[<InlineData("wrong-pointer")>]
[<InlineData("wrong-count")>]
[<InlineData("wrong-field")>]
[<InlineData("wrong-owner")>]
[<InlineData("wrong-column")>]
[<InlineData("disconnected-null")>]
[<InlineData("wrong-tag-destination")>]
[<InlineData("wrong-payload-offset")>]
[<InlineData("wrong-allocation-size")>]
[<InlineData("unused-decoy")>]
[<InlineData("tag-clobber")>]
[<InlineData("payload-clobber")>]
[<InlineData("aggregate-escape")>]
[<InlineData("scaled-offset-clobber")>]
[<InlineData("out-of-bounds-load")>]
[<InlineData("dummy-read-redirect")>]
[<InlineData("unused-consumer")>]
[<InlineData("changed-consumer")>]
[<InlineData("read-before-invalidation")>]
[<InlineData("read-after-invalidation")>]
[<InlineData("borrowed-data-write")>]
[<InlineData("scaled-data-load")>]
[<InlineData("inverted-presence")>]
[<InlineData("bypassed-bounds")>]
[<InlineData("indirect-data-call")>]
let ``Companion borrowed view binds the exact native descriptor tag and operands`` shape =
    let original = CompanionView.fixture ()
    CompanionView.verify original |> good |> ignore
    let changed =
        match shape with
        | "exact" -> original
        | "offset32" -> original |> CompanionView.change 8 (fun row -> { row with Operands = [E.Computed 4; E.Integer(32, 8L)] })
        | "wrong-pointer" -> original |> CompanionView.change 9 (fun row -> { row with Operands = [CompanionView.descriptor (E.Parameter 0) (E.Computed 3); E.Computed 8] })
        | "wrong-count" -> original |> CompanionView.change 9 (fun row -> { row with Operands = [CompanionView.descriptor (E.Computed 1) (E.Integer(64, 3L)); E.Computed 8] })
        | "wrong-field" -> original |> CompanionView.change 9 (fun row -> { row with Operands = [E.Aggregate [E.Computed 1; E.Computed 1; E.Computed 3; E.Aggregate [E.Integer(64, 0L)]; E.Aggregate [E.Integer(64, 1L)]]; E.Computed 8] })
        | "wrong-owner" -> original |> CompanionView.change 2 (fun row -> { row with Operands = [E.Parameter 1; E.Integer(32, 0L)] })
        | "wrong-column" -> original |> CompanionView.change 2 (fun row -> { row with Operands = [E.Parameter 0; E.Integer(32, 1L)] })
        | "disconnected-null" -> original |> CompanionView.change 6 (fun row -> { row with Operands = [E.Integer(1, 1L); E.Integer(8, 1L); E.Integer(8, 0L)] })
        | "wrong-tag-destination" -> original |> CompanionView.change 7 (fun row -> { row with Operands = [E.Computed 6; E.NullPointer] })
        | "wrong-payload-offset" -> original |> CompanionView.change 8 (fun row -> { row with Operands = [E.Computed 4; E.Integer(64, 16L)] })
        | "wrong-allocation-size" -> original |> CompanionView.change 4 (fun row -> { row with Operands = [E.Integer(64, 40L)] })
        | "unused-decoy" -> original |> CompanionView.change 21 (fun row -> { row with Operands = [E.Parameter 0] })
        | "unused-consumer" -> original |> CompanionView.change 30 (fun row -> { row with Operands = [E.Integer(1, 0L)] })
        | "changed-consumer" -> original |> CompanionView.change 27 (fun row -> { row with Operands = [E.Integer(8, 65L); E.Integer(8, 65L)] })
        | "inverted-presence" -> original |> CompanionView.change 11 (fun row -> { row with Comparison = Some 33 })
        | "bypassed-bounds" -> original |> CompanionView.change 23 (fun row -> { row with Operands = [E.Integer(1, -1L)] })
        | "indirect-data-call" ->
            let call = { CompanionView.row 24 45 0 [] with CallTarget = Some(E.Extract(E.Computed 21, [1])) }
            let rows = call :: original.Instructions |> List.sortBy _.Index
            { original with Instructions = rows; ControlFlow = [{ original.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | "out-of-bounds-load" ->
            let address = { CompanionView.row 24 29 0 [E.Computed 4; E.Integer(64, 48L)] with MemoryType = Some(CompanionView.integer 8) }
            let load = { CompanionView.row 25 27 64 [E.Computed 24] with MemoryType = Some(CompanionView.integer 64) }
            let rows = address :: load :: original.Instructions |> List.sortBy _.Index
            { original with Instructions = rows; ControlFlow = [{ original.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | "dummy-read-redirect" ->
            let changed = original |> CompanionView.change 26 (fun row -> { row with Operands = [E.Parameter 0] })
            let dummy = { CompanionView.row 24 27 8 [E.Extract(E.Computed 21, [1])] with MemoryType = Some(CompanionView.integer 8) }
            let rows = dummy :: changed.Instructions |> List.sortBy _.Index
            { changed with Instructions = rows; ControlFlow = [{ changed.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | "read-before-invalidation" | "read-after-invalidation" ->
            let index = if shape = "read-before-invalidation" then 28 else 19
            let rows = CompanionView.row index 45 32 [] :: original.Instructions |> List.sortBy _.Index
            { original with Instructions = rows; ControlFlow = [{ original.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | "borrowed-data-write" ->
            let write = CompanionView.row 24 28 0 [E.Integer(8, 9L); E.Extract(E.Computed 21, [1])]
            let rows = write :: original.Instructions |> List.sortBy _.Index
            { original with Instructions = rows; ControlFlow = [{ original.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | "scaled-data-load" ->
            let address = { CompanionView.row 24 29 0 [E.Extract(E.Computed 21, [1]); E.Integer(64, 1L)] with MemoryType = Some(CompanionView.integer 64) }
            let load = { CompanionView.row 25 27 64 [E.Computed 24] with MemoryType = Some(CompanionView.integer 64) }
            let rows = address :: load :: original.Instructions |> List.sortBy _.Index
            { original with Instructions = rows; ControlFlow = [{ original.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | "tag-clobber" | "payload-clobber" ->
            let address = if shape = "tag-clobber" then E.Computed 4 else E.Computed 8
            let rows = CompanionView.row 24 28 0 [E.Integer(8, 7L); address] :: original.Instructions |> List.sortBy _.Index
            { original with Instructions = rows; ControlFlow = [{ original.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | "aggregate-escape" ->
            let rows = CompanionView.row 24 28 0 [E.Aggregate [E.Computed 4]; E.Parameter 0] :: original.Instructions |> List.sortBy _.Index
            { original with Instructions = rows; ControlFlow = [{ original.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | "scaled-offset-clobber" ->
            let alias = { CompanionView.row 24 29 0 [E.Computed 4; E.Integer(64, 1L)] with MemoryType = Some(CompanionView.integer 64) }
            let rows = alias :: CompanionView.row 25 28 0 [E.Integer(64, 9L); E.Computed 24] :: original.Instructions |> List.sortBy _.Index
            { original with Instructions = rows; ControlFlow = [{ original.ControlFlow.Head with Instructions = rows |> List.map _.Index }] }
        | _ -> failwith "Unknown mutation"
    let invalidations = match shape with "read-before-invalidation" -> [28] | "read-after-invalidation" -> [19] | _ -> []
    match shape, CompanionView.verifyWithInvalidations invalidations changed with
    | ("exact" | "offset32" | "read-before-invalidation"), Ok reads -> Assert.Equal<(int * int) list>([100, 26], reads)
    | ("exact" | "offset32" | "read-before-invalidation"), Error reason -> failwith reason
    | _, Error reason -> Assert.Contains("Borrowed view", reason)
    | _, Ok _ -> Assert.Fail("Artifact observer accepted mutation: " + shape)

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``Companion consumer preserves its source branch polarity`` swapped =
    let original = CompanionView.fixture ()
    let entry = original.Instructions |> List.filter (fun row -> row.Index < 12)
    let present = original.Instructions |> List.filter (fun row -> row.Index >= 12 && row.Index <= 26)
    let branch = { CompanionView.row 13 2 0 [] with BranchCondition = Some(E.Computed 11) }
    let yes = E.Computed 26
    let no = E.Integer(8, 0L)
    let phi =
        { CompanionView.row 30 44 8 [] with
            Block = 3
            PhiIncoming = [{ Value = (if swapped then no else yes); Predecessor = 1 }; { Value = (if swapped then yes else no); Predecessor = 2 }] }
    let rows = entry @ [branch] @ (present |> List.map (fun row -> { row with Block = 1 })) @
               [{ CompanionView.row 28 2 0 [] with Block = 1 }; { CompanionView.row 29 2 0 [] with Block = 2 }; phi
                { CompanionView.row 31 42 1 [E.Computed 30; E.Integer(8, 65L)] with Block = 3; Comparison = Some 32 }
                { CompanionView.row 32 1 0 [E.Computed 31] with Block = 3 }]
    let fn =
        { original with Instructions = rows; Blocks = 4
                        ControlFlow = [for block, terminator, successors in [0, 13, [1; 2]; 1, 28, [3]; 2, 29, [3]; 3, 32, []] do
                                            yield { Index = block; Instructions = rows |> List.filter (fun row -> row.Block = block) |> List.map _.Index; Terminator = terminator; Successors = successors }] }
    let expression = Snapshot.ReadChoice(Snapshot.ReadComparison(32, Snapshot.ReadTag 0, Snapshot.ReadConstant(8, 1L)), Snapshot.ReadValue 100, Snapshot.ReadConstant(8, 0L))
    let result = Snapshot.verifyCompanionView fn (Set.singleton "guard") 1 2 [0; 1] 8 48 8
                    { TagCount = 1; PayloadCount = 1; Reads = [100, 0L]
                      Consumers = [{ Expression = expression; Constant = 65L; Bits = 8; Ordinal = 0; Count = 1 }] } []
    if swapped then
        match result with Error reason -> Assert.Contains("source consumer", reason) | Ok _ -> Assert.Fail("Swapped source arms were accepted")
    else result |> good |> ignore

[<Theory>]
[<InlineData("exact")>]
[<InlineData("return")>]
[<InlineData("unreachable")>]
[<InlineData("wrong-syscall")>]
[<InlineData("no-effect")>]
let ``Borrowed guard requires the exact terminating effect on its false edge`` shape =
    let original = CompanionView.fixture ()
    let asm, constraints, number, status = BackEnd.LLVM.RequirementRealization.linuxFailureExit
    let exit =
        { CompanionView.row 2 45 64 [E.Integer(64, (if shape = "wrong-syscall" then 1L else number)); E.Integer(64, status)] with
            Block = 2; CallTarget = Some(E.InlineAssembly(asm, constraints, shape <> "no-effect", false, 0, false))
            CallSignature = Some { Parameters = [CompanionView.integer 64; CompanionView.integer 64]; Result = CompanionView.integer 64; CallingConvention = 0u; Variadic = false } }
    let rows =
        [{ CompanionView.row 0 2 0 [] with BranchCondition = Some(E.Parameter 0) }
         { CompanionView.row 1 1 0 [] with Block = 1 }
         if shape <> "unreachable" then exit
         { CompanionView.row 3 (if shape = "return" then 1 else 7) 0 [] with Block = 2 }]
    let fn =
        { original with Parameters = [CompanionView.integer 1]; Result = { Kind = 0; IntegerBits = None; Spelling = "void" }
                        Instructions = rows; Blocks = 3
                        ControlFlow = [{ Index = 0; Instructions = [0]; Terminator = 0; Successors = [1; 2] }
                                       { Index = 1; Instructions = [1]; Terminator = 1; Successors = [] }
                                       { Index = 2; Instructions = (rows |> List.filter (fun row -> row.Block = 2) |> List.map _.Index); Terminator = 3; Successors = [] }] }
    Assert.Equal((shape = "exact"), Snapshot.isNonReturningFalseGuard fn)

[<System.Runtime.InteropServices.UnmanagedFunctionPointer(System.Runtime.InteropServices.CallingConvention.Cdecl)>]
type private NativeAnswer = delegate of unit -> int

[<Fact>]
let ``LLD backend links hosted shared freestanding and scripted ARM artifacts and refuses invalid inputs`` () =
    let directory = Path.GetFullPath(Path.Combine(suiteDirectory, "../../test-results/scratch", "composer lld " + Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    try
        Composer.Hosting.ManagedTools.withOwner (fun owner ->
            let receipt = Composer.Hosting.NativeToolchain.verify owner None ["opt"; "ld.lld"] |> good
            let launched = ResizeArray<string>()
            let bound = Composer.Hosting.NativeToolchain.bind receipt (fun tool -> launched.Add tool.Name) owner
            let host = "x86_64-unknown-linux-gnu"
            let build name target (mode: Core.Types.Dialects.DeploymentMode) (text: string) options =
                let source = Path.Combine(directory, name + ".ll")
                let output = Path.Combine(directory, name)
                File.WriteAllText(source, text)
                let result = BackEnd.LLVM.Codegen.compileToNativeWithOwnedSourceObserver bound (fun _ -> Ok ()) source output target mode Set.empty options None [] None []
                result, output
            let invoke program =
                let info = ProcessStartInfo(program, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
                use child = Process.Start info
                let stdout, stderr = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
                if not (child.WaitForExit 10000) then
                    child.Kill true
                    failwith "Executable timed out"
                child.ExitCode, stdout.Result, stderr.Result
            let console = "@text = private constant [6 x i8] c\"hello\\00\"\ndeclare i32 @puts(ptr)\ndefine i32 @main(i32 %argc, ptr %argv) { %ignored = call i32 @puts(ptr @text) ret i32 0 }"
            let standalone = "define void @_start() noreturn { call void asm sideeffect \"syscall\", \"{rax},{rdi},~{rcx},~{r11},~{memory}\"(i64 60, i64 42) unreachable }"
            let result, program = build "host console" host Core.Types.Dialects.Console console NativeLinkOptions.Empty
            good result
            Assert.Equal((0, "hello\n", ""), invoke program)
            let result, program = build "freestanding" host Core.Types.Dialects.Freestanding standalone NativeLinkOptions.Empty
            good result
            Assert.Equal((42, "", ""), invoke program)
            let result, library = build "library.so" host Core.Types.Dialects.DeploymentMode.Library "define i32 @answer() { ret i32 42 }" NativeLinkOptions.Empty
            good result
            let handle = System.Runtime.InteropServices.NativeLibrary.Load library
            try
                let address = System.Runtime.InteropServices.NativeLibrary.GetExport(handle, "answer")
                let answer = System.Runtime.InteropServices.Marshal.GetDelegateForFunctionPointer<NativeAnswer> address
                Assert.Equal(42, answer.Invoke())
            finally System.Runtime.InteropServices.NativeLibrary.Free handle
            let script = Path.Combine(directory, "board layout.ld")
            File.WriteAllText(script, "ENTRY(_start)\nSECTIONS { . = 0x08000000; .text : { *(.text*) } }\n")
            let result, arm = build "embedded.elf" "thumbv8m.main-none-eabi" Core.Types.Dialects.Embedded "define void @_start() { ret void }" { NativeLinkOptions.Empty with LinkerScript = Some script }
            good result
            let image = File.ReadAllBytes arm
            Assert.Equal(1uy, image[4])
            Assert.Equal(40us, BitConverter.ToUInt16(image, 18))
            let entry = BitConverter.ToUInt32(image, 24)
            Assert.InRange(entry, 0x08000000u, 0x08000fffu)
            let reject (result, _) =
                match result with Error _ -> () | Ok () -> failwith "Expected link refusal"
            build "unresolved" host Core.Types.Dialects.Console "declare i32 @absent()\ndefine i32 @main() { %v = call i32 @absent() ret i32 %v }" NativeLinkOptions.Empty |> reject
            build "missing entry" host Core.Types.Dialects.Freestanding "define i32 @different() { ret i32 0 }" NativeLinkOptions.Empty |> reject
            build "missing runtime" "aarch64-unknown-linux-gnu" Core.Types.Dialects.Console "define i32 @main() { ret i32 0 }" NativeLinkOptions.Empty |> reject
            build "missing script" host Core.Types.Dialects.Embedded "define void @_start() { ret void }" { NativeLinkOptions.Empty with LinkerScript = Some(Path.Combine(directory, "missing.ld")) } |> reject
            build "unsupported image" "x86_64-pc-windows-gnu" Core.Types.Dialects.Console "define i32 @main() { ret i32 0 }" NativeLinkOptions.Empty |> reject
            build "conflicting target" host Core.Types.Dialects.Freestanding "target triple = \"aarch64-unknown-linux-gnu\"\ndefine void @_start() { ret void }" NativeLinkOptions.Empty |> reject
            Assert.Equal<Set<string>>(set ["opt"; "ld.lld"], Set.ofSeq launched)
            Ok ()) |> good
    finally Directory.Delete(directory, true)

let private staticSource plan = Snapshot.snapshotSource plan |> Option.defaultWith(fun () -> failwith "Expected the static source profile")
let private staticIdentity plan = Snapshot.snapshotIdentity plan |> Option.defaultWith(fun () -> failwith "Expected the static identity profile")
let private staticEvidence = function Snapshot.StaticSnapshotEvidence value -> value | _ -> failwith "Expected static lowered correspondence"

let private projectPath = Path.GetFullPath(Path.Combine(suiteDirectory, "../../samples/console/FidelityHelloWorld/04a_ProgramClosures/ProgramClosures.fidproj"))

let private witnessed project =
    let tempCopy =
        let text = File.ReadAllText project
        if text.Contains("/home/hhh/repos/Fidelity.Platform", StringComparison.Ordinal) then
            let dir = Path.Combine(Fixtures.scratchRoot, "composer-env-witnessed-" + Guid.NewGuid().ToString("N"))
            Directory.CreateDirectory dir |> ignore
            let sourceDir = Path.GetDirectoryName project
            for file in Directory.GetFiles(sourceDir, "*.clef") do
                File.Copy(file, Path.Combine(dir, Path.GetFileName file), true)
            let rewritten = Path.Combine(dir, Path.GetFileName project)
            File.WriteAllText(rewritten, Fixtures.rewritePlatformProject text)
            Some(dir, rewritten)
        else
            None
    try
        let projectToCheck = tempCopy |> Option.map snd |> Option.defaultValue project
        let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject projectToCheck |> good
        Assert.False(Clef.Compiler.NativeService.hasErrors checkedProject.CheckResult, sprintf "Source fixture checking failed: %A" checkedProject.CheckResult.Diagnostics)
        let native = checkedProject.CheckResult.Graph
        let revision = Fixtures.publish native
        let source = Core.ProofDispatch.dischargeSource revision None |> good
        let original, _ = Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some source) |> good
        let catalog = original.Catalog.Value
        let proof = catalog.Proof.Value
        let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
        revision, { original with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } }
    finally
        tempCopy |> Option.iter (fun (dir, _) -> if Directory.Exists dir then Directory.Delete(dir, true))

/// Explicit artifact diagnostic, invoked with the frozen source snapshot by the
/// integration driver. It is not a unit test that depends on an ignored fixture.
let captureWritableFixture (snapshotPath: string) (projectPath: string) (directory: string) =
    Directory.CreateDirectory directory |> ignore
    let projectInputs = Core.ProjectInputs.capture projectPath |> good
    Core.ProjectInputs.write (Path.Combine(directory, "project-inputs.json")) projectInputs
    let options = Clef.Compiler.Project.FidprojLoader.load projectPath |> good

    let resolved =
        Clef.Compiler.Project.SourceResolver.getSourcesAndLibraries options
        |> Result.mapError Clef.Compiler.Project.SourceResolutionError.format
        |> good

    let limits: Binary.Limits =
        {
            MaxBytes = 16000000
            MaxCollectionLength = 100000
            MaxDepth = 128
            MaxStringBytes = 1000000
            MaxBigIntegerBytes = 4096
            MaxValues = 10000000
        }

    let revision =
        File.ReadAllBytes snapshotPath
        |> Binary.decode limits
        |> Result.defaultWith (failwithf "%A")

    Assert.Empty(Integrity.check revision)
    let source = Core.ProofDispatch.dischargeSource revision (Some directory) |> good

    let selected =
        Core.Witnessing.witnessSelective
            revision
            Core.Types.Dialects.CPU
            None
            (Some source)
            None
        |> Result.mapError (fun refusal -> refusal.Reason)
        |> good

    let original = selected.Outcome.Input

    let catalog = original.Catalog.Value
    let proof = catalog.Proof.Value
    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good

    let input =
        { original with
            Catalog =
                Some
                    { catalog with
                        Proof = Some { proof with Mlir = Some mlir }
                    }
        }

    File.WriteAllText(Path.Combine(directory, "typed-operations.txt"), sprintf "%A" input.Operations)
    File.WriteAllText(Path.Combine(directory, "source.smt2"), source.Query)
    File.WriteAllText(Path.Combine(directory, "typed.smt2"), mlir.Query)

    let context: BackEndContext =
        {
            NativeTools = Composer.Hosting.ManagedTools.create ()
            SolverObserver = Core.Observation.emptyObserver ()
            Timing = Core.Timing.silent ()
            OutputPath = Path.Combine(directory, "fill-observation")
            IntermediatesDir = Some directory
            TargetTripleOverride = Some "x86_64-unknown-linux-gnu"
            TargetPointerBits = Some 64
            TargetCpu = None
            PlatformOS = Some "linux"
            RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
            DeploymentMode = Core.Types.Dialects.Console
            EmitIntermediateOnly = true
            ExternLibraries = Set.ofList resolved.LinkedLibraries
            NativeLink =
                { NativeLinkOptions.Empty with
                    Archives = Core.ProjectInputs.archives projectInputs
                }
            EmbeddedTarget = None
            XtensaTarget = None
            Deploy = false
        }

    let result = BackEnd.LLVM.Pipeline.backend.Compile input context |> good
    Core.ProjectInputs.validateCurrent projectInputs |> good
    File.WriteAllText(Path.Combine(directory, "result.txt"), sprintf "%A" result)
    input

let private sample = lazy (witnessed projectPath)

let private snapshotInputFor source =
    let checkedSource = MemoryWitnessTests.checkMemoryWriteProgram source "snapshot-artifact.clef"
    let errors = checkedSource.Diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    let revision = Fixtures.publish checkedSource.Graph
    let digest (bytes: byte array) = System.Security.Cryptography.SHA256.HashData bytes |> Convert.ToHexString
    let limits:Binary.Limits =
        {MaxBytes=16000000;MaxCollectionLength=100000;MaxDepth=128;MaxStringBytes=1000000;MaxBigIntegerBytes=4096;MaxValues=10000000}
    let sourceHash = source |> System.Text.Encoding.UTF8.GetBytes |> digest
    let inputHash () = Binary.encode limits revision |> Result.defaultWith (failwithf "%A") |> digest
    let before = inputHash ()
    let sourceProof = Core.ProofDispatch.dischargeSource revision None |> good
    let input, _ = Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
    let catalog = input.Catalog.Value
    let proof = catalog.Proof.Value
    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
    let after = inputHash ()
    Assert.Equal<string>(before,after)
    printfn "SNAPSHOT_INPUT source=%s publishedBefore=%s publishedAfter=%s" sourceHash before after
    { input with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } }

let private snapshotInput = lazy (snapshotInputFor "module RuntimeSnapshotArtifact\n[<EntryPoint>]\nlet main _ =\n    let input = [| 195; 169 |]\n    let text = String.fromBytes input\n    let _ = Sys.write 1 text.Bytes text.Length\n    0\n")

let private dynamicSnapshotInput = lazy (snapshotInputFor "module DynamicSnapshotWrite\nlet emit flag =\n    let n = if flag then 2 else 3\n    let input = Array.zeroCreate n\n    let text = String.fromBytes input\n    let result = Sys.write 1 text.Bytes text.Length\n    result\n[<EntryPoint>]\nlet main _ =\n    let first = emit true\n    let second = emit false\n    if first < 0 then 1 else if second < 0 then 1 else 0\n")

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``snapshot census admits only its exact validated copy`` dynamic =
    let input = if dynamic then dynamicSnapshotInput.Value else snapshotInput.Value
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let memory, boundary = revision.Emission.Memory, revision.Emission.Boundary
    let copySite, copy = memory.ArrayCopies |> Map.toList |> List.exactlyOne
    let sites = Snapshot.prepareSnapshot input |> good |> Option.get |> Snapshot.snapshotSites
    Assert.True(sites.Contains copySite)
    let counters = memory.Operations.Values |> Seq.choose (function MemoryWitnessOperation.LocalScalar row -> Some row | _ -> None) |> Seq.toList
    Assert.NotEmpty counters
    for counter in counters do
        Assert.Contains(counter.Site, sites)
        let missing = {revision with CurrentClaims=revision.CurrentClaims.Remove counter.Layout}
        let changed = {input with Catalog=Some {catalog with Scope=Alex.Correspondence.beginWholeGraphWitness missing}}
        match Snapshot.prepareSnapshot changed with
        | Error msg -> Assert.Contains("Missing current local scalar layout", msg)
        | Ok _ -> failwith "Expected prepareSnapshot to fail"
    let operations = Set.union (Set.ofSeq memory.Operations.Keys) (Set.ofSeq memory.ArrayCopies.Keys)
    let counts = boundary.IntrinsicWrites.Values |> Seq.map _.Count |> Set.ofSeq
    let extents = Set.ofSeq boundary.StringExtents.Keys
    BackEnd.LLVM.ArtifactProof.validateMemoryExtentCensus operations extents counts sites false |> good
    // Probe an extra copy key only in the census input, without publishing a fabricated revision.
    let extraCopy = NodeId -1
    Assert.False(operations.Contains extraCopy)
    match BackEnd.LLVM.ArtifactProof.validateMemoryExtentCensus (Set.add extraCopy operations) extents counts sites false with
    | Error msg -> Assert.Contains("memory extents outside bounded writes", msg)
    | Ok () -> failwith "Expected validateMemoryExtentCensus to fail"
    // Replace only the selected source offset; the snapshot owner must reject the changed copy.
    let changedMemory = { memory with ArrayCopies = memory.ArrayCopies.Add(copySite, { copy with SourceOffset = copy.Count }) }
    let changedRevision = { revision with Emission = { revision.Emission with Memory = changedMemory } }
    let changed = { input with Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness changedRevision } }
    match Snapshot.prepareSnapshot changed with
    | Error msg -> Assert.Contains("zero-based", msg)
    | Ok _ -> failwith "Expected prepareSnapshot to fail"
    let call = boundary.IntrinsicWrites.Values |> Seq.exactlyOne
    let missingViewBoundary = { boundary with ByteViews = boundary.ByteViews.Remove call.Buffer }
    let missingViewRevision = { revision with Emission = { revision.Emission with Boundary = missingViewBoundary } }
    let missingViewInput = { input with Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness missingViewRevision } }
    match Snapshot.prepareSnapshot missingViewInput with
    | Error msg ->
        Assert.Contains((if dynamic then "Dynamic snapshot write lacks its published byte view." else "Runtime snapshot write lacks its published byte view."), msg)
    | Ok _ -> failwith "Expected prepareSnapshot to fail when ByteViews[call.Buffer] is absent"
    if not dynamic then
        let missingExtentBoundary = { boundary with StringExtents = boundary.StringExtents.Remove call.Count }
        let missingExtentRevision = { revision with Emission = { revision.Emission with Boundary = missingExtentBoundary } }
        let missingExtentInput = { input with Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness missingExtentRevision } }
        match Snapshot.prepareSnapshot missingExtentInput with
        | Error msg -> Assert.Contains("Runtime snapshot write lacks its published string extent.", msg)
        | Ok _ -> failwith "Expected prepareSnapshot to fail when StringExtents[call.Count] is absent"

// Same explicit local descriptor vocabulary as the source foreign-reference
// controls. The actual generated custom archive is a separate integration gate.
let private writableFixtureInputForSource transform hasResult withFd (fdLiteral: string) capacity count =
  let source =
     """module WritableBoundaryFixture
type Signedness = Signed | Unsigned
type TypeRef = Integer of Signedness * int | Pointer of int | Void
type PassBy = Value | Reference
type CallConv = | CDecl
type Transfer = Borrowed | Undeclared
type ParameterInfo = { Name:string; Type:TypeRef; PassBy:PassBy }
type FunctionDescriptor = { CName:string; Parameters:ParameterInfo array; ReturnType:TypeRef; CallingConvention:CallConv; OwnershipTransfer:Transfer }
type ExternalExecutionHypothesis = { Identity:string; Version:string; Source:string }
type WritableBufferDescriptor = { Binding:string; Parameter:int; CountParameter:int; Hypothesis:ExternalExecutionHypothesis }
[<FidelityExtern("c", "fixture_fill")>]
let fill (buffer:int array) (count:int):unit = NativeDefault.zeroed ()
let fillDescriptor : Expr<FunctionDescriptor> = <@ {
    CName="fixture_fill"
    Parameters=[| { Name="buffer"; Type=Integer(Unsigned,8); PassBy=Reference }
                  { Name="count"; Type=Integer(Unsigned,64); PassBy=Value } |]
    ReturnType=Void; CallingConvention=CDecl; OwnershipTransfer=Undeclared } @>
let fillWritableBuffer0Descriptor : Expr<WritableBufferDescriptor> = <@ {
    Binding="WritableBoundaryFixture.fill"; Parameter=0; CountParameter=1
    Hypothesis={Identity="fixture.fill.borrow";Version="1";Source="source-owned inline writable contract"} } @>
[<EntryPoint>]
let main _ =
    let buffer = Array.zeroCreate 4
    fill buffer 3
    if buffer[0] = 102 then 0 else 1
"""

  let source =
      if not hasResult then source.Replace("\r\n", "\n")
      else
          source.Replace("\r\n", "\n")
              .Replace("(count:int):unit", "(count:int):int")
              .Replace("ReturnType=Void", "ReturnType=Integer(Signed,64)")
              .Replace("[<EntryPoint>]", """type ResultBound = Constant of int | Argument of int
 type ResultRole = | ReturnValue
 type ResultRangeDescriptor = { Binding:string; Role:ResultRole; Hypothesis:ExternalExecutionHypothesis; Lower:ResultBound; Upper:ResultBound }
 let fillResultRange : Expr<ResultRangeDescriptor> = <@ {
     Binding="WritableBoundaryFixture.fill"; Role=ReturnValue
     Hypothesis={Identity="fixture.fill.result";Version="1";Source="source-owned inline result contract"}
     Lower=Constant (-1); Upper=Argument 1 } @>
 [<EntryPoint>]""".Replace("\n ", "\n"))
              .Replace("    fill buffer 3\n    if buffer[0] = 102 then 0 else 1",
                       "    let result = fill buffer 3\n    if result < 0 then 11 elif result = 0 then 12 else if buffer[0] = 102 then 0 else 13")

  let source =
      if not withFd then source
      else
          source
              .Replace("let fill (buffer:int array)", "let fill (fd:int) (buffer:int array)")
              .Replace("Parameters=[| { Name=\"buffer\"", "Parameters=[| { Name=\"fd\"; Type=Integer(Signed,32); PassBy=Value }\n                  { Name=\"buffer\"")
              .Replace("Parameter=0; CountParameter=1", "Parameter=1; CountParameter=2")
              .Replace("Upper=Argument 1", "Upper=Argument 2")
              .Replace("fill buffer 3", "fill " + fdLiteral + " buffer 3")

  let source = source.Replace("Array.zeroCreate 4", sprintf "Array.zeroCreate %d" capacity)
                     .Replace(" buffer 3", sprintf " buffer %d" count)

  let checkedSource =
      MemoryWitnessTests.checkMemoryWriteProgram (transform source) "writable-artifact.clef"

  let errors =
      checkedSource.Diagnostics
      |> List.filter (fun diagnostic ->
          Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
              Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)

  Assert.Empty errors
  let revision = Fixtures.publish checkedSource.Graph
  let sourceReceipt = Core.ProofDispatch.dischargeSource revision None |> good

  let selected =
      Core.Witnessing.witnessSelective revision Core.Types.Dialects.CPU None (Some sourceReceipt) None
      |> Result.mapError (fun refusal -> refusal.Reason)
      |> good

  let original = selected.Outcome.Input
  let catalog = original.Catalog.Value
  let proof = catalog.Proof.Value
  let mlir = Core.ProofDispatch.dischargeMlir proof None |> good

  revision,
  { original with
      Catalog =
          Some
              { catalog with
                  Proof = Some { proof with Mlir = Some mlir }
              }
  }

let private writableFixtureInputForCounts hasResult withFd fdLiteral capacity count =
  writableFixtureInputForSource id hasResult withFd fdLiteral capacity count

let private writableFixtureInputFor hasResult withFd fdLiteral = writableFixtureInputForCounts hasResult withFd fdLiteral 4 3

let private writablePrefixFixtureInput count =
  let prefix (source: string) =
    source.Replace("if result < 0 then 11 elif result = 0 then 12 else if buffer[0] = 102 then 0 else 13",
                   "if result < 0 then 11\n    elif result = 0 then 12\n    else\n        let prefix = eager (Array.sub buffer 0 result)\n        prefix.Length")
  writableFixtureInputForSource prefix true true "0" 1024 count

let private writableCheckedTextFixtureInput =
  lazy
    (let checkedPrefix (source: string) =
       source.Replace("if result < 0 then 11 elif result = 0 then 12 else if buffer[0] = 102 then 0 else 13",
                      "if result < 0 then 11\n    elif result = 0 then 12\n    else\n        let prefix = eager (Array.sub buffer 0 result)\n        match String.tryFromBytes prefix with\n        | ValueSome text -> text.Length\n        | ValueNone -> 14")
     writableFixtureInputForSource checkedPrefix true true "0" 1024 3)

let writableFixtureInput = lazy (writableFixtureInputFor false false "0")
let writableResultFixtureInput = lazy (writableFixtureInputFor true false "0")
let posixWritableFixtureInput = lazy (writableFixtureInputFor true true "0")
let private negativePosixWritableFixtureInput = lazy (writableFixtureInputFor true true "(-1)")

// Passive current-data controls only. No target optional-entry conversion,
// foreign execution or complete source-revision admission is claimed here.
let private entryArgumentInput optional =
  let revision, original = writableFixtureInput.Value
  let site, call = revision.Emission.Boundary.Calls |> Map.toList |> List.exactlyOne
  let operand =
    { call.Arguments.Head with
        Abi = BoundaryScalar.Entry(NodeId 90001)
        Adaptation = None
        OptionalEntry = optional |> Option.map BoundaryOptionalEntryChoice.Direct }
  let boundary =
    { revision.Emission.Boundary with
        Calls = Map.ofList [site,
          {call with Arguments = [operand]
                     Participants = Set.union call.Participants (optional |> Option.map _.Transport |> Option.defaultValue Set.empty)}]
        ClosedEntries = Map.empty }
  let revision = {revision with Emission = {revision.Emission with Boundary = boundary}}
  let catalog = original.Catalog.Value
  {original with Catalog = Some {catalog with Scope = Alex.Correspondence.beginWholeGraphWitness revision}}

let private entryConsumerContext () : BackEndContext =
  { NativeTools = Composer.Hosting.ManagedTools.create (); Timing = Core.Timing.silent ()
    SolverObserver = Core.Observation.emptyObserver ()
    OutputPath = "unused-optional-entry-control"; IntermediatesDir = None
    TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64
    TargetCpu = None; PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
    DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = true
    ExternLibraries = Set.empty; NativeLink = NativeLinkOptions.Empty
    EmbeddedTarget = None; XtensaTarget = None; Deploy = false }

[<Fact>]
let ``plain native entry argument does not trigger optional conversion refusal`` () =
  let input = entryArgumentInput None
  let call = (Alex.Correspondence.graph input.Catalog.Value.Scope).Emission.Boundary.Calls.Values |> Seq.exactlyOne
  Assert.True(call.Arguments.Head.OptionalEntry.IsNone)
  Assert.Equal(BoundaryScalar.Entry(NodeId 90001), call.Arguments.Head.Abi)
  // No ClosedEntry is supplied: this checks only the passive account barrier.
  Assert.Empty(Snapshot.prepareClosedCallbacks input |> good)

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional native entry consumers refuse Some and None before plain entry emission`` present =
  let account: BoundaryOptionalEntry =
    { Construction = NodeId 90002; CaseOrdinal = if present then 1 else 0
      Payload = if present then Some(NodeId 90003) else None
      Formation = if present then Some(NodeId 90004) else None
      Transport = Set.singleton (NodeId 90002)
      Obligation = NodeId 90005 }
  let input = entryArgumentInput (Some account)
  let operations = input.Operations
  let text = input.Text
  let reason =
    if present then "Optional native-entry boundary conversion requires target-pathway authority; this consumer does not admit it."
    else "Optional native-entry absence conversion lacks its exact current source account."
  match Snapshot.prepareClosedCallbacks input with
  | Error msg -> Assert.Equal(reason, msg)
  | Ok _ -> failwith "Expected prepareClosedCallbacks to fail"
  match Snapshot.prepareNativeEntry input with
  | Error msg -> Assert.Equal(reason, msg)
  | Ok _ -> failwith "Expected prepareNativeEntry to fail"
  let context = entryConsumerContext ()
  match BackEnd.LLVM.BoundaryAdmission.validate input context with
  | Error actual -> Assert.Equal(reason, actual)
  | Ok () -> failwith "Optional entry acquired native ABI admission."
  match BackEnd.LLVM.Lowering.renderTargetModule context input input.Operations with
  | Error actual -> Assert.Equal("LLVM target realization: " + reason, actual)
  | Ok emitted -> failwithf "Optional entry acquired target text: %s" emitted
  match BackEnd.LLVM.Lowering.realizeEntryStorage context input with
  | Error actual -> Assert.Equal(reason, actual)
  | Ok _ -> failwith "Optional entry acquired native storage realization."
  Assert.Equal<MLIROp list>(operations, input.Operations)
  Assert.Equal(text, input.Text)

[<Fact>]
let ``conditional optional native entry refuses without assigned tag projection`` () =
  let present: BoundaryOptionalEntry =
    { Construction = NodeId 90002; CaseOrdinal = 1; Payload = Some(NodeId 90003); Formation = Some(NodeId 90004)
      Transport = Set.singleton(NodeId 90002); Obligation = NodeId 90005 }
  let absent = {present with Construction = NodeId 90006; CaseOrdinal = 0; Payload = None; Formation = None; Obligation = NodeId 90007}
  let original = entryArgumentInput (Some present)
  let catalog = original.Catalog.Value
  let graph = Alex.Correspondence.graph catalog.Scope
  let boundary = graph.Emission.Boundary
  let call = boundary.Calls.Values |> Seq.exactlyOne
  let operand = {call.Arguments.Head with OptionalEntry = Some (BoundaryOptionalEntryChoice.Conditional(NodeId 90008, NodeId 90009, present, absent))}
  let changed = {graph with Emission={graph.Emission with Boundary={boundary with Calls=boundary.Calls.Add(call.Site, {call with Arguments=[operand]})}}}
  let input = {original with Catalog=Some {catalog with Scope=Alex.Correspondence.beginWholeGraphWitness changed}}
  let (NodeId siteId) = call.Site
  let reason = sprintf "Conditional optional-entry conversion at boundary call %d operand 0 requires source-authored assigned tag projection and both arm conversions." siteId
  match Snapshot.prepareClosedCallbacks input with
  | Error msg -> Assert.Equal(reason, msg)
  | Ok _ -> failwith "Expected prepareClosedCallbacks to fail"
  match BackEnd.LLVM.BoundaryAdmission.validate input (entryConsumerContext ()) with
  | Error actual -> Assert.Equal(reason, actual)
  | Ok () -> failwith "An unassigned conditional entry acquired native ABI admission."
  Assert.Equal<MLIROp list>(original.Operations, input.Operations)
  Assert.Equal(original.Text, input.Text)

[<Fact>]
let ``runtime snapshot artifact retains complete source and typed memory accounts`` () =
    let input = snapshotInput.Value
    let plan = Snapshot.prepareSnapshot input |> good |> Option.get
    Assert.Equal(2L, (staticIdentity plan).Count)
    Assert.Equal<byte list>([0xC3uy; 0xA9uy], (staticSource plan).Bytes)
    Assert.Equal(5, (Snapshot.snapshotClaims plan).Count)
    Assert.True((Snapshot.snapshotSites plan).Count > 5)
    Assert.True((Snapshot.snapshotMemory plan).Length > 10)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Fact>]
let ``scalar program environments have production artifact correspondence`` () =
    let graph, input = sample.Value
    match BackEnd.LLVM.ArtifactProof.prepare input with
    | Ok _ -> ()
    | Error reason ->
        failwithf "%s\nLayouts: %A\nInstances: %A\nReservations: %A" reason graph.Codata.EnvironmentLayouts graph.Emission.Callable.ProgramInstances
            graph.Emission.Storage.EnvironmentReservations

let private tryAlteredCore includeEmissions (input: BackEndInput) change =
    let catalog = input.Catalog.Value
    let rec rewrite operation =
        match operation with
        | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
            change (MLIROp.FuncOp(FuncDef(name, parameters, results, List.map rewrite body, visibility)))
        | MLIROp.SCFOp(SCFOp.While(before, after)) ->
            change (MLIROp.SCFOp(SCFOp.While(List.map rewrite before, List.map rewrite after)))
        | MLIROp.SCFOp(SCFOp.If(condition, yes, no, result)) ->
            change (MLIROp.SCFOp(SCFOp.If(condition, List.map rewrite yes, Option.map (List.map rewrite) no, result)))
        | other -> change other
    let operations = List.map rewrite input.Operations
    let definitions = catalog.Units |> List.collect _.Definitions |> List.map (fun row -> { row with Operation = rewrite row.Operation })
    let textResult =
        match input.Text with
        | NeedsTargetRealization -> Ok NeedsTargetRealization
        | Available _ -> Alex.Dialects.Core.Serialize.moduleToString input.PointerBits input.ModuleName.Value operations |> Result.map Available
    textResult |> Result.bind (fun text ->
        Core.WitnessArtifacts.createWithProof catalog.Proof.Value catalog.Scope catalog.Activation definitions operations text input.WritableStorage
        |> Result.bind (fun catalog ->
            if not includeEmissions then Ok catalog
            else
                input.Catalog.Value.Emissions
                |> List.map (fun row -> { row with InlineOps = List.map rewrite row.InlineOps; TopLevelOps = List.map rewrite row.TopLevelOps })
                |> fun rows -> Core.WitnessArtifacts.withEmissions rows catalog)
        |> Result.map (fun catalog -> { input with Operations = operations; Text = text; Catalog = Some catalog }))

let private alteredCore includeEmissions (input: BackEndInput) change =
    tryAlteredCore includeEmissions input change |> good

let private altered input change = alteredCore false input change
let private tryAltered input change = tryAlteredCore false input change

[<Theory>]
[<InlineData(false, 0L)>]
[<InlineData(true, 0L)>]
[<InlineData(false, 1L)>]
[<InlineData(true, 1L)>]
let ``checked text constant index correspondence reads current occurrence receipts`` useIndex (number: int64) =
    let revision, original = writableCheckedTextFixtureInput.Value
    let validation =
        revision.Emission.Memory.Operations.Values
        |> Seq.choose (function MemoryWitnessOperation.Utf8Validation row -> Some row | _ -> None)
        |> Assert.Single
    let copy = revision.Emission.Memory.ArrayCopies[validation.Construction.Snapshot]
    let cell =
        revision.SourceReadings.BindingUses |> Map.toList
        |> List.filter (fun (site, row) -> copy.Participants.Contains site && row.Class = SourceBindingClass.MutableCell && not row.IsProgramSlotIntent)
        |> List.map (snd >> _.Binding) |> List.distinct |> Assert.Single
    let receipt = original.Catalog.Value.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = cell) |> Assert.Single
    let index =
        receipt.InlineOps |> List.choose (function
            | MLIROp.MemRefOp(MemRefOp.Store(_, _, [index], _, _)) -> Some index
            | _ -> None) |> Assert.Single
    let mutable reached = 0
    let changed = alteredCore true original (function
        | MLIROp.IndexOp(IndexOp.IndexConst(result, 0L)) when result = index ->
            reached <- reached + 1
            if useIndex then MLIROp.IndexOp(IndexOp.IndexConst(result, number))
            else MLIROp.ArithOp(ArithOp.ConstI(result, bigint number, TIndex))
        | operation -> operation)
    Assert.True(reached >= 3, sprintf "Module, catalog definition and current occurrence must all be rewritten; reached %d" reached)
    if number = 0L then
        Assert.True((Snapshot.prepareWritableBuffer changed |> good).IsSome)
    else
        match Snapshot.prepareWritableBuffer changed with
        | Error msg -> Assert.Contains("Checked text cursor initialization changed its zero cell index.", msg)
        | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

[<Fact>]
let ``writable byte probe refuses a congruent out of range payload`` () =
    let _, original = writableFixtureInput.Value
    let mutable reached = false
    let changed = altered original (function
        | MLIROp.ArithOp(ArithOp.ConstI(result, value, (TInt(IntWidth 8) as ty))) when value = 102I ->
            reached <- true
            MLIROp.ArithOp(ArithOp.ConstI(result, 358I, ty))
        | operation -> operation)
    Assert.True reached
    match Snapshot.prepareWritableBuffer changed with
    | Error msg -> Assert.Contains("Writable artifact requires the original byte-102 observation profile.", msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

[<Theory>]
[<InlineData("allocation", "memory inventory is incomplete")>]
[<InlineData("global", "immutable array inventory differs")>]
let ``runtime snapshot artifact refuses incomplete or changed typed memory`` (defect, reason) =
    let input = snapshotInput.Value
    let mutable reached = false
    if defect = "global" then
        let changed = tryAltered input (function
            | MLIROp.GlobalArray(symbol, shape, literal) ->
                reached <- true
                let values = literal.Initializers.Value |> List.map (function
                    | NativeLiteral.Int(195L, kind) -> NativeLiteral.Int(194L, kind)
                    | value -> value)
                MLIROp.GlobalArray(symbol, shape, {literal with Initializers = Some values})
            | operation -> operation)
        Assert.True reached
        match changed with
        | Error msg -> Assert.Contains(reason, msg)
        | Ok _ -> failwith "Expected WitnessArtifacts.createWithProof to refuse changed global array"
    else
        let changed = altered input (function
            | MLIROp.MemRefOp(MemRefOp.AllocaDynamic _) ->
                reached <- true
                MLIROp.ArithOp(ArithOp.ConstI(Alex.Traversal.Values.undefined, 0I, TInt(IntWidth 8)))
            | operation -> operation)
        Assert.True reached
        match Snapshot.prepareSnapshot changed with
        | Error msg -> Assert.Contains(reason, msg)
        | Ok _ -> failwith "Expected prepareSnapshot to fail"

[<Theory>]
[<InlineData("allocation")>]
[<InlineData("store")>]
[<InlineData("offset")>]
[<InlineData("startup")>]
[<InlineData("scalar")>]
let ``same carrier substitutions do not retain environment artifact authority`` defect =
    let _, original = sample.Value
    let symbols = original.WritableStorage |> List.map fst
    Assert.True(symbols.Length >= 2)
    let scalarInput =
        if defect <> "scalar" then None
        else
            let call = Snapshot.prepare original |> good |> Option.get |> Snapshot.calls |> List.head
            original.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
            |> List.choose (function
                | MLIROp.FuncOp(FuncCall(_, callee, arguments)) when callee = call.Callee -> Some ((List.last arguments).SSA)
                | _ -> None)
            |> List.head |> Some
    let mutable changed = false
    let input = altered original (fun operation ->
        match operation with
        | MLIROp.FuncOp(FuncDef("main", parameters, results, body, visibility)) when defect = "startup" ->
            let calls = body |> List.indexed |> List.filter (fun (_, operation) -> match operation with MLIROp.FuncOp(FuncCall(_, name, _)) -> name.EndsWith(".make", StringComparison.Ordinal) | _ -> false)
            Assert.True(calls.Length >= 2)
            let left, right = fst calls[0], fst calls[1]
            changed <- true
            let altered = body |> List.mapi (fun index operation -> if index = left then body[right] elif index = right then body[left] else operation)
            MLIROp.FuncOp(FuncDef("main", parameters, results, altered, visibility))
        | MLIROp.MemRefOp(MemRefOp.GetGlobal(result, symbol, ty)) when defect = "allocation" && symbol = symbols[0] ->
            changed <- true
            MLIROp.MemRefOp(MemRefOp.GetGlobal(result, symbols[1], ty))
        | MLIROp.MemRefOp(MemRefOp.StoreAligned(Arg _, target, indices, ty, storage, alignment)) when defect = "store" ->
            changed <- true
            MLIROp.MemRefOp(MemRefOp.StoreAligned(V(-1, 0), target, indices, ty, storage, alignment))
        | MLIROp.ArithOp(ArithOp.ConstI((V(_, lane) as result), value, TIndex)) when value = 0I && defect = "offset" && lane = 4016 ->
            changed <- true
            MLIROp.ArithOp(ArithOp.ConstI(result, 1I, TIndex))
        | MLIROp.ArithOp(ArithOp.ConstI(result, value, (TInt _ as ty))) when scalarInput = Some result ->
            changed <- true
            MLIROp.ArithOp(ArithOp.ConstI(result, value + 1I, ty))
        | other -> other)
    Assert.True(changed, "The mutation did not reach the current source-owned environment")
    match BackEnd.LLVM.ArtifactProof.prepare input with
    | Error reason -> Assert.Contains("Environment artifact correspondence", reason)
    | Ok _ -> failwith "A substituted environment operand retained artifact authority"

let private run executable arguments =
    let start = ProcessStartInfo(executable, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
    for argument in arguments do start.ArgumentList.Add argument
    use child = new Process(StartInfo = start)
    Assert.True(child.Start())
    let output, errors = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
    let exited = child.WaitForExit 20000
    if not exited then child.Kill true
    Assert.True(exited, "The current artifact/tool did not terminate")
    let stdout, stderr = output.GetAwaiter().GetResult(), errors.GetAwaiter().GetResult()
    Assert.True(child.ExitCode = 0, sprintf "%s exited %d: %s" executable child.ExitCode stderr)
    stdout

let private observeByteInitializer declaration =
    let directory=Path.GetFullPath(Path.Combine(suiteDirectory,"../../artifacts/ffi-utf8-20261016/byte-initializer-tests",Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    try
        let source,bitcode=Path.Combine(directory,"input.ll"),Path.Combine(directory,"input.bc")
        File.WriteAllText(source,declaration+"\ndefine i32 @main() { ret i32 0 }\n")
        Composer.Hosting.ManagedTools.withOwner(fun owner ->
            let result=Composer.Hosting.Tool.runSynchronously owner
                           (Composer.Hosting.ToolRequest.create "opt" ["-mtriple=x86_64-unknown-linux-gnu";"-passes=no-op-module";source;"-o";bitcode]) |> good
            Assert.Equal(0,result.ExitCode)
            Ok ()) |> good
        BackEnd.LLVM.EnvironmentLLVM.observe bitcode |> good
    finally Directory.Delete(directory,true)

/// Realize each LLVM text as target bitcode in one scratch directory.
let private withBitcode (modules: string list) action =
    let directory=Path.GetFullPath(Path.Combine(suiteDirectory,"../../test-results/scratch/link-input-set",Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    try
        let bitcode =
            modules |> List.mapi (fun ordinal text ->
                let source,bitcode=Path.Combine(directory,sprintf "region-%d.ll" ordinal),Path.Combine(directory,sprintf "region-%d.bc" ordinal)
                File.WriteAllText(source,"target triple = \"x86_64-unknown-linux-gnu\"\n"+text)
                run "opt" ["-mtriple=x86_64-unknown-linux-gnu";"-passes=no-op-module";"-module-summary";"-module-hash";source;"-o";bitcode] |> ignore
                bitcode)
        action directory bitcode
    finally Directory.Delete(directory,true)

[<Fact>]
let ``global reference observer excludes linker retention but keeps an actual initializer escape`` () =
    let retained = "@env = internal global i8 0\n@llvm.used = appending global [1 x ptr] [ptr @env], section \"llvm.metadata\"\ndefine i32 @main() { ret i32 0 }\n"
    withBitcode [retained; retained + "@escape = global ptr @env\n"] (fun _ bitcode ->
        let images = bitcode |> List.map (BackEnd.LLVM.EnvironmentLLVM.observe >> good)
        Assert.DoesNotContain("env", images[0].GlobalReferences)
        Assert.Equal<string list>(["env"], images[1].GlobalReferences))

[<Fact>]
let ``link input set observes every region module without a merged module`` () =
    let caller = "declare i32 @leaf(i32)\ndefine i32 @main() {\n  %r = call i32 @leaf(i32 41)\n  ret i32 %r\n}\n@shared = external global ptr\n"
    let leaf = "define i32 @leaf(i32 %x) {\n  %y = add i32 %x, 1\n  ret i32 %y\n}\n@shared = global ptr null\n@bytes = private constant [2 x i8] c\"ok\"\n"
    withBitcode [caller; leaf] (fun directory bitcode ->
        let set = Path.Combine(directory, "current.link-inputs")
        BackEnd.LLVM.EnvironmentLLVM.LinkInputSet.write set "ld.lld" ["--lto-O0"; "{output}"] bitcode |> good
        let image = BackEnd.LLVM.EnvironmentLLVM.observe set |> good
        Assert.Equal(File.ReadAllBytes set |> System.Security.Cryptography.SHA256.HashData |> Convert.ToHexString, image.Sha256)
        Assert.Equal<string list>(["main"; "leaf"], image.Functions |> List.map _.Symbol)
        Assert.Equal<string list>(["bytes"], image.ByteGlobals |> List.map _.Symbol)
        // The definition, not the other region's declaration, describes @shared.
        let shared = image.PointerGlobals |> List.filter (fun row -> row.Symbol = "shared") |> Assert.Single
        Assert.True shared.NullInitializer
        File.AppendAllText(bitcode[1], "changed")
        match BackEnd.LLVM.EnvironmentLLVM.observe set with
        | Error reason -> Assert.Contains("Stated region bitcode is missing or changed", reason)
        | Ok _ -> failwith "A changed region module kept its link input observation")

[<Fact>]
let ``link input set refuses a definition owned by two regions`` () =
    let leaf = "define internal i32 @leaf(i32 %x) {\n  ret i32 %x\n}\ndefine i32 @entry() {\n  %r = call i32 @leaf(i32 1)\n  ret i32 %r\n}\n"
    withBitcode [leaf; leaf.Replace("@entry", "@other")] (fun directory bitcode ->
        let set = Path.Combine(directory, "current.link-inputs")
        BackEnd.LLVM.EnvironmentLLVM.LinkInputSet.write set "ld.lld" [] bitcode |> good
        match BackEnd.LLVM.EnvironmentLLVM.observe set with
        | Error reason -> Assert.Contains("Region bitcode set defines function 'leaf' more than once", reason)
        | Ok _ -> failwith "An ambiguous local definition received one observed identity")

[<Theory>]
[<InlineData(1)>]
[<InlineData(4)>]
let ``byte global observer reads exact actual aggregate zero initializer`` length =
    let image=observeByteInitializer (sprintf "@zero = private constant [%d x i8] zeroinitializer, align 1" length)
    let row=image.ByteGlobals |> List.filter(fun row -> row.Symbol="zero") |> Assert.Single
    Assert.True(row.Constant)
    Assert.Equal(1,row.Alignment)
    Assert.Equal<byte list>(List.replicate length 0uy,row.Bytes)

[<Theory>]
[<InlineData("@zero = private constant [1 x i16] zeroinitializer, align 2")>]
[<InlineData("@zero = external constant [1 x i8]")>]
[<InlineData("@zero = private constant [1 x i8] undef, align 1")>]
let ``byte global observer never defaults a nonbyte missing or unknown initializer`` declaration =
    let image=observeByteInitializer declaration
    Assert.DoesNotContain(image.ByteGlobals,fun row -> row.Symbol="zero")

// Only intermediate LLVM is produced here. Native publication/execution belongs
// to the controller's current-artifact session gate.
let private lowerSnapshot input family =
    let plan = Snapshot.prepareSnapshot input |> good |> Option.get
    let directory = Path.GetFullPath(Path.Combine(suiteDirectory, "../../artifacts", family, Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    let context: BackEndContext =
        { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = Path.Combine(directory, "unused"); IntermediatesDir = Some directory
          SolverObserver = Core.Observation.emptyObserver ()
          TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
          PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
          DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = true
          ExternLibraries = Set.empty; NativeLink = NativeLinkOptions.Empty
          EmbeddedTarget = None; XtensaTarget = None; Deploy = false }
    BackEnd.LLVM.Pipeline.backend.Compile input context |> good |> ignore
    let llvm = Directory.GetFiles(directory, "*.ll") |> Assert.Single
    let bitcode = Path.Combine(directory, "actual.bc")
    run "opt" ["-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; llvm; "-o"; bitcode] |> ignore
    let evidence = Snapshot.verifySnapshotBitcode bitcode plan |> good
    input, plan, directory, File.ReadAllText llvm, evidence

let private snapshotLowered = lazy (lowerSnapshot snapshotInput.Value "snapshot-artifact")
let private dynamicSnapshotLowered = lazy (lowerSnapshot dynamicSnapshotInput.Value "dynamic-snapshot-artifact")
let private dynamicHighSnapshotInput =
    lazy (snapshotInputFor "module DynamicHighSnapshotWrite\nlet emit flag =\n    let n = if flag then 128 else 200\n    let input = Array.zeroCreate n\n    let text = String.fromBytes input\n    Sys.write 1 text.Bytes text.Length\n[<EntryPoint>]\nlet main _ =\n    let first = emit true\n    let second = emit false\n    if first < 0 then 1 else if second < 0 then 1 else 0\n")
let private dynamicHighSnapshotLowered = lazy (lowerSnapshot dynamicHighSnapshotInput.Value "dynamic-high-snapshot-artifact")

[<Fact>]
let ``dynamic snapshot compares high octet counts at their declared native width`` () =
    let input, _, directory, _, evidence = dynamicHighSnapshotLowered.Value
    match evidence with
    | Snapshot.DynamicSnapshotEvidence actual ->
        Assert.Equal(128L, actual.TrueCount)
        Assert.Equal(200L, actual.FalseCount)
        Assert.Equal(128I, actual.Minimum)
        Assert.Equal(200I, actual.Maximum)
    | _ -> failwith "Expected the dynamic snapshot profile"
    let observed = BackEnd.LLVM.EnvironmentLLVM.observe (Path.Combine(directory, "actual.bc")) |> good
    let incoming = observed.Functions |> List.collect (fun fn -> fn.Instructions |> List.collect _.PhiIncoming)
    Assert.Contains(incoming, fun row -> row.Value = BackEnd.LLVM.EnvironmentLLVM.Integer(8, -56L))
    let artifactPlan = BackEnd.LLVM.ArtifactProof.prepare input |> good
    let image: BackEnd.LLVM.ArtifactProof.ObservedImage =
        { Sha256 = "dynamic-high-render-only"; Sections = []; Loads = []; Pool = None; Needed = []; Dynamic = []; Symbols = [] }
    let proof, _ = BackEnd.LLVM.ArtifactProof.render "ELF" artifactPlan image [] None (Some evidence) |> good
    Assert.Contains("snapshot_conditional_copy_bounds", proof)
    BackEnd.LLVM.ArtifactProof.checkWith "rocq" (Path.Combine(directory, "dynamic-conditional-render")) proof |> good |> ignore

[<Fact>]
let ``dynamic zero snapshot retains actual selected counts and independent storage`` () =
    let input, plan, directory, _, evidence = dynamicSnapshotLowered.Value
    Assert.True((Snapshot.snapshotSource plan).IsNone)
    Assert.True((Snapshot.snapshotIdentity plan).IsNone)
    Assert.Equal(4, (Snapshot.snapshotClaims plan).Count)
    let artifactPlan = BackEnd.LLVM.ArtifactProof.prepare input |> good
    match evidence with
    | Snapshot.DynamicSnapshotEvidence actual ->
        Assert.Equal(2L, actual.TrueCount)
        Assert.Equal(3L, actual.FalseCount)
        Assert.Equal(2I, actual.Minimum)
        Assert.Equal(3I, actual.Maximum)
        Assert.NotEqual(actual.SourceAllocation, actual.Allocation)
        Assert.NotEqual(actual.FillIndexCell, actual.CopyIndexCell)
        Assert.True actual.ClosedPointers
    | _ -> failwith "Dynamic source was relabeled as an immutable static snapshot"
    // Actual lowered evidence and source receipts; this empty image exercises
    // only conditional arithmetic rendering, never linked ELF admission.
    let image:BackEnd.LLVM.ArtifactProof.ObservedImage =
        {Sha256="dynamic-render-only";Sections=[];Loads=[];Pool=None;Needed=[];Dynamic=[];Symbols=[]}
    let proof, _ = BackEnd.LLVM.ArtifactProof.render "ELF" artifactPlan image [] None (Some evidence) |> good
    Assert.Contains("snapshot_conditional_copy_bounds",proof)
    Assert.DoesNotContain("snapshot_observed_order",proof)
    BackEnd.LLVM.ArtifactProof.checkWith "rocq" (Path.Combine(directory,"dynamic-conditional-render")) proof |> good |> ignore

[<Theory>]
[<InlineData("count", "allocation lost its actual selected count")>]
[<InlineData("branch", "selected true/false count correspondence")>]
[<InlineData("zero", "zero initialization changed")>]
[<InlineData("storage", "write pointer/descriptor/actual count changed")>]
[<InlineData("early-exit", "loop exit bypasses its own header")>]
[<InlineData("extra", "complete instruction inventory changed")>]
[<InlineData("whole-loop-bypass", "loop exit bypasses its own header")>]
[<InlineData("stale-guard-load", "guard does not freshly read its index in the header")>]
[<InlineData("initialization-reset", "initialization is not in its unique preheader")>]
[<InlineData("internal-cycle", "loop body contains an internal cycle")>]
[<InlineData("pointer-phi", "pointer escaped its exact access inventory")>]
[<InlineData("external-cycle", "control flow contains a cycle outside its two exact loop backedges")>]
let ``dynamic zero snapshot refuses altered actual count initialization and control`` (defect, reason) =
    let _, plan, directory, original, _ = dynamicSnapshotLowered.Value
    let _,_,_,_,_,functionName,_,_ = Snapshot.snapshotDynamicFacts plan |> Option.get
    let start = original.IndexOf("define i32 @"+functionName+"(",StringComparison.Ordinal)
    Assert.True(start >= 0)
    let finish = original.IndexOf("\n}\n",start,StringComparison.Ordinal)+3
    Assert.True(finish > start)
    let body = original.Substring(start,finish-start)
    let changedBody =
        match defect with
        | "count" -> body.Replace("%9 = alloca i8, i64 %8", "%9 = alloca i8, i64 3")
        | "branch" -> body.Replace("phi i8 [ 3, %3 ], [ 2, %2 ]", "phi i8 [ 2, %3 ], [ 3, %2 ]")
        | "zero" -> body.Replace("store i8 0, ptr %25", "store i8 65, ptr %25")
        | "storage" -> body.Replace("i64 1, ptr %43, ptr %43, i64 0", "i64 1, ptr %9, ptr %9, i64 0")
        | "early-exit" -> body.Replace("  br label %21\n\n21:", "  br label %27\n\n21:").Replace("phi i1 [ false, %20 ], [ %19, %17 ]", "phi i1 [ %19, %17 ]")
        | "extra" -> body.Replace("  ret i32 %76", "  %unused = add i32 %76, 0\n  ret i32 %76")
        | "whole-loop-bypass" -> body.Replace("  br label %11\n\n11:", "  br i1 %0, label %11, label %27\n\n11:")
        | "stale-guard-load" ->
            body.Replace("  %12 = load i8, ptr %10, align 1\n", "").Replace("  br label %11\n\n11:", "  %12 = load i8, ptr %10, align 1\n  br label %11\n\n11:")
        | "initialization-reset" ->
            body.Replace("  store i8 0, ptr %10, align 1\n", "").Replace("  %12 = load i8, ptr %10, align 1", "  store i8 0, ptr %10, align 1\n  %12 = load i8, ptr %10, align 1")
        | "internal-cycle" ->
            body.Replace("  br label %21\n\n21:", "  br label %14\n\n21:").Replace("phi i1 [ false, %20 ], [ %19, %17 ]", "phi i1 [ %19, %17 ]")
        | "pointer-phi" ->
            body.Replace("%22 = phi i1 [ false, %20 ], [ %19, %17 ]", "%22 = phi ptr [ %9, %20 ], [ null, %17 ]").Replace("call void @__clef_requirement_1(i1 %22)", "call void @__clef_requirement_1(i1 true)")
        | "external-cycle" ->
            System.Text.RegularExpressions.Regex.Replace(body,"  br label %37\\n\\n37:[^\\n]*\\n  br label %39", "  br label %39")
                .Replace("[ %36, %37 ]","[ %36, %35 ]")
                .Replace("  ret i32 %76", "  br i1 %0, label %41, label %external_return\n\nexternal_return:\n  ret i32 %76")
        | _ -> failwith "Unknown dynamic snapshot perturbation"
    Assert.NotEqual<string>(body,changedBody)
    // Named local identifiers permit a valid moved-load fixture without LLVM's
    // textual numbering-order constraint; observation uses structural IDs.
    let named = System.Text.RegularExpressions.Regex.Replace(changedBody,@"%(\d+)\b","%fixture_$1")
    let named = System.Text.RegularExpressions.Regex.Replace(named,@"(?m)^(\d+):","fixture_$1:")
    let changed = original.Remove(start,finish-start).Insert(start,named)
    Assert.NotEqual<string>(original,changed)
    let source = Path.Combine(directory, "changed-"+defect+".ll")
    let bitcode = Path.ChangeExtension(source,".bc")
    File.WriteAllText(source,changed)
    run "opt" ["-mtriple=x86_64-unknown-linux-gnu";"-passes=no-op-module";source;"-o";bitcode] |> ignore
    match Snapshot.verifySnapshotBitcode bitcode plan with
    | Error refusal -> Assert.Contains(reason, refusal)
    | Ok _ -> failwith "Changed actual dynamic snapshot retained artifact authority"

[<Fact>]
let ``runtime snapshot artifact checks actual LLVM copy completion and byte source`` () =
    let _, plan, _, _, evidence = snapshotLowered.Value
    let evidence = staticEvidence evidence
    Assert.Equal((staticIdentity plan).Count, evidence.Count)
    Assert.True evidence.ClosedPointers
    Assert.True(evidence.Initialization < evidence.Read && evidence.Read < evidence.Copy && evidence.Copy < evidence.Increment)
    Assert.NotEmpty evidence.CheckerSha256
    Assert.NotEmpty evidence.ObserverLibrarySha256

[<Fact>]
let ``runtime snapshot rendered actual ordinal facts pass Rocq`` () =
    let input, snapshot, directory, _, evidence = snapshotLowered.Value
    let plan = BackEnd.LLVM.ArtifactProof.prepare input |> good
    let source = staticSource snapshot
    // Only the ordinal evidence is actual lowered LLVM here. This synthetic
    // section exercises rendering; it does not establish linked ELF admission.
    let image:BackEnd.LLVM.ArtifactProof.ObservedImage =
        { Sha256 = "synthetic-render-control"
          Sections = [{ Name = ".rodata"; Address = 4096I; Offset = 0; Bytes = source.Bytes; Flags = 2UL }]
          Loads = [{ Address = 4096I; MemorySize = bigint source.Bytes.Length; Offset = 0I; FileSize = bigint source.Bytes.Length; Flags = 4UL }]
          Pool = Some { Symbol = source.Symbol; Section = 0; Address = 4096I; Offset = 0; Size = source.Bytes.Length }
          Needed = []; Dynamic = []; Symbols = [] }
    let proof, _ = BackEnd.LLVM.ArtifactProof.render "ELF" plan image [] None (Some evidence) |> good
    BackEnd.LLVM.ArtifactProof.checkWith "rocq" (Path.Combine(directory, "actual-ordinal-render")) proof |> good |> ignore

/// Realize one snapshot module through the single bitcode route.
let private realizeSnapshot owner source inventory =
    BackEnd.LLVM.Codegen.realizeBitcode owner source "x86_64-unknown-linux-gnu" [] None inventory

[<Fact>]
let ``runtime snapshot immutable source retains its exact local object identity`` () =
    let input, plan, directory, llvm, _ = snapshotLowered.Value
    let source = Path.Combine(directory, "retained.ll")
    let target = Path.Combine(directory, "retained")
    File.WriteAllText(source, llvm)
    let inventory = BackEnd.LLVM.Codegen.immutableStorage input.Operations
    Assert.Single inventory |> ignore
    let bitcode =
        Composer.Hosting.ManagedTools.withOwner (fun owner ->
            realizeSnapshot owner source inventory
            |> Result.bind (fun bitcode ->
                BackEnd.LLVM.Codegen.linkBitcode owner (fun _ -> Ok ())
                    { Bitcode = [bitcode]; Output = target; Target = "x86_64-unknown-linux-gnu"; Mode = Core.Types.Dialects.Console
                      Libraries = Set.empty; Options = NativeLinkOptions.Empty; Cpu = None; Cache = None
                      InputSet = Path.Combine(directory, "retained.link-inputs"); StorageScript = Path.Combine(directory, "retained.storage.ld") } []
                |> Result.map (fun _ -> bitcode)))
        |> good
    Assert.Equal(Path.ChangeExtension(source, ".bc"), bitcode)
    // LLD's ThinLTO code generation keeps the exact local identity in the image.
    let symbols = run "readelf" ["--wide"; "--symbols"; target]
    Assert.Contains((staticSource plan).Symbol, symbols)
    let objectRow = symbols.Split('\n') |> Array.filter (fun row -> row.Contains((staticSource plan).Symbol) && row.Contains(" OBJECT ")) |> Assert.Single
    Assert.Contains("OBJECT  LOCAL  DEFAULT", objectRow)
    let observed = BackEnd.LLVM.EnvironmentLLVM.observe bitcode |> good
    let disassembled = run "llvm-dis" [bitcode; "-o"; "-"]
    Assert.Contains(" = module: (path:", disassembled)
    // The cache key needs the module hash; an all-zero hash is never cached.
    Assert.DoesNotContain("hash: (0, 0, 0, 0, 0)", disassembled)
    Assert.Matches(" = module: \\(path: \"[^\"]*\", hash: \\([0-9]+, [0-9]+, [0-9]+, [0-9]+, [0-9]+\\)\\)", disassembled)
    let actual = observed.ByteGlobals |> List.filter (fun row -> row.Symbol = (staticSource plan).Symbol) |> Assert.Single
    Assert.Equal<byte list>((staticSource plan).Bytes, actual.Bytes)
    Assert.True actual.Constant
    Assert.Equal((staticSource plan).Alignment, actual.Alignment)

[<Fact>]
let ``region bitcode rejects malformed LLVM before emitting a summary`` () =
    let _, _, directory, _, _ = snapshotLowered.Value
    let source = Path.Combine(directory, "invalid-summary.ll")
    File.WriteAllText(source, "this is not LLVM IR\n")
    let result = Composer.Hosting.ManagedTools.withOwner (fun owner -> realizeSnapshot owner source [])
    match result with
    | Error reason -> Assert.Contains("expected top-level entity", reason)
    | Ok _ -> failwith "Malformed LLVM acquired a region bitcode receipt."
    Assert.False(File.Exists(Path.ChangeExtension(source, ".bc")))

[<Fact>]
let ``runtime snapshot retention joins an existing llvm used inventory`` () =
    let input, plan, directory, llvm, _ = snapshotLowered.Value
    let inventory = BackEnd.LLVM.Codegen.immutableStorage input.Operations
    let symbol = (staticSource plan).Symbol
    let source = Path.Combine(directory, "retention-existing-used.ll")
    File.WriteAllText(source, llvm + "\n@llvm.used = appending global [1 x ptr] [ptr @" + symbol + "], section \"llvm.metadata\"\n")
    let bitcode = Composer.Hosting.ManagedTools.withOwner (fun owner -> realizeSnapshot owner source inventory) |> good
    let disassembled = run "llvm-dis" [bitcode; "-o"; "-"]
    let used = disassembled.Split('\n') |> Array.filter (fun row -> row.StartsWith("@llvm.used = ", StringComparison.Ordinal)) |> Assert.Single
    Assert.Equal(1, System.Text.RegularExpressions.Regex.Matches(used, "@" + System.Text.RegularExpressions.Regex.Escape symbol + "\\b").Count)

[<Theory>]
[<InlineData("missing", "absent from target bitcode")>]
[<InlineData("extent", "extent differs")>]
[<InlineData("writable", "became writable")>]
[<InlineData("nonlocal", "nonlocal linkage")>]
let ``runtime snapshot retention refuses changed actual immutable declarations`` (defect, reason) =
    let input, plan, directory, llvm, _ = snapshotLowered.Value
    let inventory = BackEnd.LLVM.Codegen.immutableStorage input.Operations
    let symbol = (staticSource plan).Symbol
    let changed =
        match defect with
        | "missing" -> llvm.Replace("@" + symbol, "@unowned_source")
        | "extent" -> llvm.Replace("[2 x i8] c\"\\C3\\A9\"", "[3 x i8] c\"\\C3\\A9\\00\"")
        | "writable" -> llvm.Replace("@" + symbol + " = private constant", "@" + symbol + " = private global")
        | "nonlocal" -> llvm.Replace("@" + symbol + " = private constant", "@" + symbol + " = constant")
        | other -> failwithf "Unknown retention change: %s" other
    Assert.NotEqual<string>(llvm, changed)
    let source = Path.Combine(directory, "retention-" + defect + ".ll")
    File.WriteAllText(source, changed)
    let result = Composer.Hosting.ManagedTools.withOwner (fun owner -> realizeSnapshot owner source inventory)
    match result with
    | Error refusal -> Assert.Contains(reason, refusal)
    | Ok _ -> failwith "Changed immutable declaration acquired source-object retention authority."

[<Theory>]
[<InlineData("bytes", "source global bytes")>]
[<InlineData("allocation", "allocation count")>]
[<InlineData("initialization", "zero index initialization")>]
[<InlineData("guard", "index/count loop guard")>]
[<InlineData("increment", "unit index increment")>]
[<InlineData("write-pointer", "write pointer")>]
[<InlineData("write-count", "write pointer")>]
[<InlineData("copy", "copied byte store")>]
[<InlineData("extra-memory", "zero index initialization")>]
[<InlineData("order", "native write can occur before complete loop exit")>]
let ``runtime snapshot artifact refuses altered actual LLVM memory and bounds`` (defect, reason) =
    let _, plan, directory, original, _ = snapshotLowered.Value
    let regex expression = System.Text.RegularExpressions.Regex(expression)
    let allocation = (regex @"(%\d+) = alloca i8, i64 2, align 1").Match(original).Groups[1].Value
    let cell = (regex @"(%\d+) = alloca i8, i64 1, align 1").Match(original).Groups[1].Value
    Assert.NotEmpty allocation
    Assert.NotEmpty cell
    let changed =
        match defect with
        | "bytes" -> original.Replace(@"\C3\A9", @"\C2\A9")
        | "allocation" -> original.Replace("alloca i8, i64 2, align 1", "alloca i8, i64 3, align 1")
        | "initialization" -> original.Replace("store i8 0, ptr " + cell, "store i8 1, ptr " + cell)
        | "guard" -> (regex "icmp ult i8").Replace(original, "icmp ule i8", 1)
        | "increment" -> (regex @"add i8 (%\d+), 1").Replace(original, "add i8 $1, 2", 1)
        | "write-pointer" -> original.Replace("ptr " + allocation + ", ptr " + allocation, "ptr " + cell + ", ptr " + cell)
        | "write-count" -> original.Replace("i64 0, i64 2, i64 1, i64 2)", "i64 0, i64 2, i64 1, i64 1)")
        | "copy" -> (regex @"store i8 %\d+, (ptr %\d+, align 1)").Replace(original, "store i8 0, $1", 1)
        | "extra-memory" -> original.Replace("store i8 0, ptr " + cell + ", align 1", "store i8 0, ptr " + cell + ", align 1\n  store i8 0, ptr " + cell + ", align 1")
        | "order" ->
            let write = (regex @"(?m)^  %\d+ = call i64 @__clef_sys_write_[^\r\n]+").Match(original)
            Assert.True write.Success
            let call = (regex @"%\d+ =").Replace(write.Value, "%early_write =", 1)
            let without = original.Remove(write.Index, write.Length)
            let initialization = without.IndexOf("store i8 0, ptr " + cell, StringComparison.Ordinal)
            Assert.True(initialization >= 0)
            without.Substring(0, initialization) +
                (regex @"(?m)^  br label %(\d+)").Replace(without.Substring(initialization), call + "\n$0", 1)
        | other -> failwithf "Unknown LLVM snapshot mutation: %s" other
    Assert.NotEqual<string>(original, changed)
    let source = Path.Combine(directory, "changed-" + defect + ".ll")
    let bitcode = Path.ChangeExtension(source, ".bc")
    File.WriteAllText(source, changed)
    run "opt" ["-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; source; "-o"; bitcode] |> ignore
    match Snapshot.verifySnapshotBitcode bitcode plan with
    | Error refusal -> Assert.Contains(reason, refusal)
    | Ok _ -> failwith "Changed actual linker input retained the previous snapshot authority."

let private compile input directory =
    Directory.CreateDirectory directory |> ignore
    let output = Path.Combine(directory, "program")
    let context: BackEndContext =
        { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = output; IntermediatesDir = Some directory
          SolverObserver = Core.Observation.emptyObserver ()
          TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
          PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
          DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = false
          ExternLibraries = Set.empty; NativeLink = NativeLinkOptions.Empty
          EmbeddedTarget = None; XtensaTarget = None; Deploy = false }
    BackEnd.LLVM.Pipeline.backend.Compile input context |> good |> ignore
    let proof = Directory.GetDirectories(directory, "program.proof-*") |> Assert.Single
    output, proof

let private linked = lazy (
    let graph, input = sample.Value
    let directory = Path.Combine(Path.GetTempPath(), "composer-environment-artifact-" + Guid.NewGuid().ToString("N"))
    let output, proof = compile input directory
    graph, input, output, proof)

let private exactScalarFixture kind seed directory =
    Directory.CreateDirectory directory |> ignore
    let source =
        if kind = "signed" then
            let sample = File.ReadAllText(Path.Combine(Path.GetDirectoryName projectPath, "ProgramClosures.clef"))
            let replaceOnce (before: string) (after: string) (text: string) =
                Assert.Equal(2, text.Split([| before |], StringSplitOptions.None).Length)
                text.Replace(before, after)
            sample
            |> replaceOnce "let first = make 3<m> " ("let first = make (" + seed + "<m>) ")
            |> replaceOnce "if first 1<m> = 4<m>" "if first 5<m> = 1<m>"
            |> replaceOnce "if alias 3<m> = 6<m>" "if alias 7<m> = 3<m>"
            |> replaceOnce "if first 5<m> = 8<m>" "if first 9<m> = 5<m>"
        else
            let ty, zero, second, expression, condition =
                match kind with
                | "unsigned" -> "int", "0", "2", "offset + value", "first 0 = " + seed
                // One immutable local literal feeds every invocation: a legitimately shared constant.
                | "shared" -> "int", "0", "2", "offset + value", "first shared = " + seed
                | "narrow" -> "int", "0", "1073741824", "offset + value", "first 0 = " + seed
                | "bool" -> "bool", "false", "false", "if offset then value else false", "first true"
                | _ -> failwith "Unknown scalar fixture"
            let argument, binding = if kind = "shared" then "shared", "    let shared = " + zero + "\n" else zero, ""
            "module ProgramClosures\nlet make (offset: " + ty + ") (unused: " + ty + ") =\n"
            + "    Console.writeln \"formed\"\n    fun (value: " + ty + ") -> " + expression + "\n"
            + "let first = make (" + seed + ") (Console.writeln \"unused\"; " + zero + ")\n"
            + "let second = make " + second + " " + zero + "\nlet alias = first\nlet unused = make " + zero + " " + zero + "\n"
            + "[<EntryPoint>]\nlet main _ =\n" + binding + "    if " + condition + " then Console.writeln \"first\" else Console.writeln \"bad\"\n"
            + "    if second " + argument + " = " + second + " then Console.writeln \"second\" else Console.writeln \"bad\"\n"
            + "    if alias " + argument + " = (" + seed + ") then Console.writeln \"alias\" else Console.writeln \"bad\"\n    0\n"
    let project = Path.Combine(directory, "ProgramClosures.fidproj")
    File.WriteAllText(project, File.ReadAllText projectPath)
    File.WriteAllText(Path.Combine(directory, "ProgramClosures.clef"), source)
    let revision, input = witnessed project
    let expected = if kind = "bool" then 1I else System.Numerics.BigInteger.Parse(seed, Globalization.CultureInfo.InvariantCulture)
    let layout = revision.Codata.EnvironmentLayouts.Values |> Assert.Single
    let slot = layout.Slots |> Assert.Single
    let bits =
        match slot.Field.Slot with
        | SettledSlot.Integer(bits, _) when kind <> "bool" -> bits
        | SettledSlot.Bool when kind = "bool" -> 1
        | other -> failwithf "Expected the source-owned copied scalar slot, got %A" other
    match kind with
    | "unsigned" | "shared" -> Assert.Equal(64, bits)
    | "narrow" -> Assert.Equal(32, bits)
    | "bool" -> Assert.Equal(1, bits)
    | "signed" -> () // Slot/call width consistency, not independent native width evidence.
    | _ -> failwith "Unknown scalar fixture"
    let literalKind =
        revision.Nodes.Values
        |> Seq.exists (fun node ->
            match kind, node.Kind with
            | ("unsigned" | "shared"), SemanticKind.Literal(NativeLiteral.UInt(value, _)) -> bigint value = expected
            | ("signed" | "narrow"), SemanticKind.Literal(NativeLiteral.Int(value, _)) -> bigint value = expected
            | "bool", SemanticKind.Literal(NativeLiteral.Bool true) -> true
            | _ -> false)
    Assert.True(literalKind, "The checked source must retain the intended literal kind and exact value")
    if kind = "signed" then
        let negative =
            revision.Nodes.Values |> Seq.choose (fun node ->
                match node.Kind with
                | SemanticKind.Literal(NativeLiteral.Int(value, _)) when value < 0L -> Some(bigint value)
                | _ -> None) |> Assert.Single
        Assert.Equal(expected, negative)
    let calls =
        try Snapshot.prepare input |> good |> Option.get |> Snapshot.calls
        with _ ->
            printfn "CONSTI_PREPARE_SLOT %A" slot
            input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
            |> List.iter (function
                | MLIROp.FuncOp(FuncCall(results, callee, arguments)) ->
                    printfn "CONSTI_PREPARE_CALL results=%A callee=%s arguments=%A" results callee arguments
                | _ -> ())
            reraise()
    let matches = calls |> List.filter (fun call -> call.Scalar = expected)
    let selected = if kind = "signed" then matches |> Assert.Single else matches |> List.head
    Assert.Equal(bits, selected.Bits)
    let siblings =
        calls |> List.filter (fun call -> call.Callee = selected.Callee && call.Site <> selected.Site)
        |> List.map _.Scalar |> List.sort
    if kind = "signed" then Assert.Equal<bigint list>([4I; 99I], siblings)
    printfn "CONSTI_SOURCE kind=%s value=%s declaredBits=%d selectedSite=%A selectedPosition=%d matchingCalls=%d callCount=%d siblingScalars=%A" kind (expected.ToString(Globalization.CultureInfo.InvariantCulture)) bits selected.Site selected.Position matches.Length calls.Length siblings
    input

let private exactScalarLowered =
    [ "unsigned", "18446744073709551612"; "signed", "-4"; "bool", "true"; "narrow", "-4"; "shared", "18446744073709551612" ]
    |> List.map (fun (kind, seed) ->
        kind, lazy (
            let directory = Path.GetFullPath(Path.Combine(suiteDirectory, "../../artifacts/consti-scalar", kind, Guid.NewGuid().ToString("N")))
            let input = exactScalarFixture kind seed directory
            let _, proof = compile input directory
            input, Snapshot.prepare input |> good |> Option.get, directory, proof))
    |> Map.ofList

[<Theory>]
[<InlineData("unsigned")>]
[<InlineData("signed")>]
[<InlineData("bool")>]
[<InlineData("narrow")>]
[<InlineData("shared")>]
let ``source scalar correspondence retains exact signed and unsigned native representatives`` kind =
    let _, plan, _, proof = exactScalarLowered[kind].Value
    let expected = match kind with "unsigned" | "shared" -> 18446744073709551612I | "signed" | "narrow" -> -4I | _ -> 1I
    Assert.Contains(Snapshot.calls plan, fun call -> call.Scalar = expected)
    let actual = Snapshot.verifyBitcode (Path.Combine(proof, "link-input.bc")) plan |> good
    Assert.Contains(actual.Calls, fun call -> call.Scalar = expected)

/// A literal bound once by an immutable local alias feeds every invocation in the entry
/// body: one producer, three verified consumers. The admitted family keeps shared use;
/// it refuses a second producer or any other mention of the constant.
[<Fact>]
let ``shared literal actual keeps one producer across its verified calls`` () =
    let input, plan, _, _ = exactScalarLowered["shared"].Value
    let revision = Alex.Correspondence.graph input.Catalog.Value.Scope
    let layout = revision.Codata.EnvironmentLayouts.Values |> Assert.Single
    let implementationSymbol = Alex.CodeGeneration.CallableSymbols.tryBinding revision layout.Implementation |> Option.get
    let invocations = Snapshot.calls plan |> List.filter (fun call -> call.Callee = implementationSymbol)
    Assert.Equal(3, invocations.Length)
    Assert.All(invocations, fun call -> Assert.Equal(0I, call.Scalar); Assert.Equal(8, call.Bits))
    let literal =
        revision.Emission.Callable.Calls.Values
        |> Seq.filter (fun call -> call.Implementation = layout.Implementation)
        |> Seq.map (fun call -> List.zip call.Parameters call.Arguments |> List.pick (fun ((_, _, formal), actual) -> if formal <> layout.Formal then Some(revision.Emission.Callable.AliasTargets[actual]) else None))
        |> Seq.distinct |> Assert.Single
    Assert.Equal(SemanticKind.Literal(NativeLiteral.Int(0L, NTUKind.NTUint(NTUWidth.Resolved WidthDimension.Register))), revision.Nodes[literal].Kind)
    let constant = Alex.Traversal.Values.value literal (Alex.Traversal.Values.Family - 1)
    let entry = invocations |> List.map _.Function |> List.distinct |> Assert.Single
    let body =
        input.Catalog.Value.Units |> List.collect _.Definitions |> List.pick (fun row ->
            match row.Operation with
            | MLIROp.FuncOp(FuncDef(name, _, _, body, _)) when name = entry -> Some body
            | _ -> None)
    Assert.Equal(1, body |> List.filter (function MLIROp.ArithOp(ArithOp.ConstI(result, _, _)) -> result = constant | _ -> false) |> List.length)
    Assert.Equal(3, body |> List.filter (function MLIROp.FuncOp(FuncCall(_, _, arguments)) -> arguments |> List.exists (fun argument -> argument.SSA = constant) | _ -> false) |> List.length)

/// The shared fixture's one constant has exactly three verified consumers, the
/// implementation calls in the entry body. Each control adds one typed mention of that
/// constant to the module operations and to the catalog definition: a fourth consumer the
/// verifier never checks, or a second definition of the same value at another width. The
/// per-call observer still finds its unique carrier-typed constant, so only the inventory
/// over every position that mentions the constant can refuse. The exact-duplicate control
/// marks the boundary: an identical second `arith.constant` is refused by the per-call
/// unique-constant requirement before the inventory runs.
[<Theory>]
[<InlineData("shared-extra-consumer", "Scalar constant is defined or used outside its exact extension or call.")>]
[<InlineData("shared-second-producer", "Scalar constant is defined or used outside its exact extension or call.")>]
[<InlineData("shared-duplicate-producer", "This bounded lowering observer requires the source call's concrete scalar constant.")>]
let ``shared literal correspondence refuses another producer or consumer of its constant`` (defect: string, reason: string) =
    let original, plan, _, _ = exactScalarLowered["shared"].Value
    let revision = Alex.Correspondence.graph original.Catalog.Value.Scope
    let layout = revision.Codata.EnvironmentLayouts.Values |> Assert.Single
    let implementationSymbol = Alex.CodeGeneration.CallableSymbols.tryBinding revision layout.Implementation |> Option.get
    let invocations = Snapshot.calls plan |> List.filter (fun call -> call.Callee = implementationSymbol)
    Assert.Equal(3, invocations.Length)
    let entry = invocations |> List.map _.Function |> List.distinct |> Assert.Single
    let literal =
        revision.Emission.Callable.Calls.Values
        |> Seq.filter (fun call -> call.Implementation = layout.Implementation)
        |> Seq.map (fun call -> List.zip call.Parameters call.Arguments |> List.pick (fun ((_, _, formal), actual) -> if formal <> layout.Formal then Some(revision.Emission.Callable.AliasTargets[actual]) else None))
        |> Seq.distinct |> Assert.Single
    let constant = Alex.Traversal.Values.value literal (Alex.Traversal.Values.Family - 1)
    let narrowType, wideType = TInt(IntWidth 8), TInt(IntWidth 64)
    let producer = MLIROp.ArithOp(ArithOp.ConstI(constant, 0I, narrowType))
    let consumes = function
        | MLIROp.FuncOp(FuncCall(_, callee, arguments)) -> callee = implementationSymbol && arguments |> List.exists (fun argument -> argument.SSA = constant)
        | _ -> false
    let mutable reached = 0
    // `altered` rewrites the module operations and the catalog definitions through the
    // catalog constructor, which admits typed operations nested in a body; both copies of
    // the entry definition must change.
    let inEntry edit =
        altered original (fun operation ->
            match operation with
            | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when name = entry ->
                Assert.Equal(1, body |> List.filter ((=) producer) |> List.length)
                Assert.Equal(3, body |> List.filter consumes |> List.length)
                reached <- reached + 1
                MLIROp.FuncOp(FuncDef(name, parameters, results, edit body, visibility))
            | operation -> operation)
    let after predicate operation (body: MLIROp list) = List.insertAt (List.findIndexBack predicate body + 1) operation body
    let changed =
        match defect with
        | "shared-extra-consumer" ->
            // A fourth well-typed reader of the shared constant, after its last verified call.
            inEntry (after consumes (MLIROp.ArithOp(ArithOp.ExtUI(Alex.Traversal.Values.value literal 302, constant, narrowType, wideType))))
        | "shared-second-producer" ->
            // The same value defined again under the same name at the field width, right after
            // its producer: invisible to the per-call carrier-typed constant count.
            inEntry (after ((=) producer) (MLIROp.ArithOp(ArithOp.ConstI(constant, 0I, wideType))))
        | "shared-duplicate-producer" ->
            // An identical second constant: counted, and refused, by the per-call requirement.
            inEntry (after ((=) producer) producer)
        | other -> failwithf "Unknown shared constant mutation: %s" other
    Assert.Equal(2, reached)
    match Snapshot.prepare changed with
    | Error msg -> Assert.Contains(reason, msg)
    | Ok _ -> failwith "Expected prepare to fail"

/// `EnvironmentArtifacts` pins constants and meet values by walking the typed operation
/// value for every SSA it mentions and refusing any container it does not understand.
/// This enumerates the current portable operation vocabulary by reflection and checks that
/// every reachable field type is one the walk understands: SSA names, text, numbers,
/// enumerations, unions, records, tuples, sequences and key/value pairs. A new container
/// kind fails here before it could hide an SSA from the walk.
[<Fact>]
let ``scalar correspondence walk covers the complete portable operation vocabulary`` () =
    let visited = System.Collections.Generic.HashSet<Type>()
    let unknown = ResizeArray<string>()
    let sequences = [ typedefof<list<_>>; typedefof<option<_>>; typedefof<Set<_>>; typedefof<Map<_, _>>; typedefof<System.Collections.Generic.KeyValuePair<_, _>>; typedefof<seq<_>> ]
    let rec visit (ty: Type) (path: string) =
        if visited.Add ty then
            if ty = typeof<SSA> || ty = typeof<string> || ty.IsPrimitive || ty.IsEnum || ty = typeof<bigint> || ty = typeof<decimal> then ()
            elif ty.IsArray then visit (ty.GetElementType()) (path + "[]")
            elif ty.IsGenericType && List.contains (ty.GetGenericTypeDefinition()) sequences then
                for argument in ty.GetGenericArguments() do visit argument (path + "<" + argument.Name + ">")
            elif FSharp.Reflection.FSharpType.IsUnion ty then
                for case in FSharp.Reflection.FSharpType.GetUnionCases ty do
                    for field in case.GetFields() do visit field.PropertyType (path + "." + case.Name + "." + field.Name)
            elif FSharp.Reflection.FSharpType.IsRecord ty then
                for field in FSharp.Reflection.FSharpType.GetRecordFields ty do visit field.PropertyType (path + "." + field.Name)
            elif FSharp.Reflection.FSharpType.IsTuple ty then
                for element in FSharp.Reflection.FSharpType.GetTupleElements ty do visit element (path + "*")
            else unknown.Add(sprintf "%s at %s" ty.FullName path)
    visit typeof<MLIROp> "MLIROp"
    Assert.True(visited.Count > 50, sprintf "The vocabulary walk reached only %d types" visited.Count)
    Assert.Empty unknown

[<Fact>]
let ``source scalar correspondence refuses a different declared native width`` () =
    let _, _, directory, proof = exactScalarLowered["signed"].Value
    let input = exactScalarFixture "narrow" "-4" (Path.Combine(directory, "different-width"))
    let plan = Snapshot.prepare input |> good |> Option.get
    match Snapshot.verifyBitcode (Path.Combine(proof, "link-input.bc")) plan with
    | Error reason -> Assert.Contains("Lowered initialization store changed its value, pointer, width or alignment.", reason)
    | Ok _ -> failwith "Native width mismatch retained source correspondence"

[<Theory>]
[<InlineData("actual")>]
[<InlineData("expected")>]
let ``high scalar correspondence refuses a changed actual or source value`` defect =
    let _, plan, directory, proof = exactScalarLowered["unsigned"].Value
    let original = Path.Combine(proof, "link-input.bc")
    let checkedPath, checkedPlan =
        if defect = "expected" then
            let changed = exactScalarFixture "unsigned" "18446744073709551613" (Path.Combine(directory, "changed-source"))
            original, Snapshot.prepare changed |> good |> Option.get
        else
            let source, bitcode = Path.Combine(directory, "changed-actual.ll"), Path.Combine(directory, "changed-actual.bc")
            run "llvm-dis" [original; "-o"; source] |> ignore
            let before = File.ReadAllText source
            let after = before.Replace("i64 -4)", "i64 -3)")
            Assert.NotEqual<string>(before, after)
            File.WriteAllText(source, after)
            run "opt" ["-passes=no-op-module"; source; "-o"; bitcode] |> ignore
            bitcode, plan
    match Snapshot.verifyBitcode checkedPath checkedPlan with
    | Error reason -> Assert.Contains("Lowered invocation changed its allocation, descriptor component or scalar actual.", reason)
    | Ok _ -> failwith "Changed scalar retained its source correspondence"

/// The unsigned fixture holds its literal 2 narrower (i8) than the copied scalar
/// formal (i64): CCS publishes one widening meet for that call and operand, and
/// Alex transcribes it as the extension the call reads. Each control changes one
/// published or emitted fact of that meet; the verifier must name the refusal.
[<Theory>]
[<InlineData("meet-missing", "Scalar actual carrier differs from its formal width without a published meet.")>]
[<InlineData("meet-consumer", "Published scalar meet names a different consumer or operand.")>]
[<InlineData("meet-width", "Published scalar meet does not widen the scalar actual to its exact formal width.")>]
[<InlineData("meet-from", "Published scalar meet does not start at the actual's published carrier.")>]
[<InlineData("meet-truncate", "Published scalar meet is not an integer extension.")>]
[<InlineData("meet-signed", "Call lost its exact source-published scalar extension.")>]
[<InlineData("extension-source", "Call lost its exact source-published scalar extension.")>]
[<InlineData("extension-width", "Call lost its exact source-published scalar extension.")>]
[<InlineData("extension-after-call", "Scalar extension does not precede its call.")>]
[<InlineData("constant-width", "This bounded lowering observer requires the source call's concrete scalar constant.")>]
[<InlineData("negative-unsigned", "Scalar extension does not preserve the exact source literal.")>]
[<InlineData("no-meet-direct", "Scalar actual carrier differs from its formal width without a published meet.")>]
[<InlineData("implementation-formal-width", "Implementation formals differ from their source-published carriers.")>]
[<InlineData("duplicate-producer", "Scalar extension value is defined or used outside its exact call.")>]
[<InlineData("extra-consumer", "Scalar extension value is defined or used outside its exact call.")>]
[<InlineData("constant-after-extension", "Scalar constant does not precede its extension or call.")>]
[<InlineData("raw-use-body", "Checked body holds opaque MLIR text; only typed portable operations are admitted.")>]
[<InlineData("raw-use-nested", "Checked body holds opaque MLIR text; only typed portable operations are admitted.")>]
let ``source scalar meet correspondence refuses a changed published meet or extension`` (defect: string, reason: string) =
    let original, plan, _, _ = exactScalarLowered["unsigned"].Value
    let catalog = original.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let call = Snapshot.calls plan |> List.filter (fun call -> call.Scalar = 2I) |> Assert.Single
    let site = call.Site
    let meet = revision.Codata.Meets[site] |> Assert.Single
    Assert.Equal(MeetKind.ExtendUnsigned, meet.Adapt)
    Assert.Equal((8, 64), (meet.From, meet.To))
    let operand = meet.Operand
    let adapted = Alex.Traversal.Values.meetValue site 0
    let constant = Alex.Traversal.Values.value operand (Alex.Traversal.Values.Family - 1)
    let narrowType, wideType = TInt(IntWidth 8), TInt(IntWidth 64)
    let extension = MLIROp.ArithOp(ArithOp.ExtUI(adapted, constant, narrowType, wideType))
    let callOf (results: Val list) = results |> List.exists (fun result -> result.SSA = Alex.Traversal.Values.value site 0)
    // The implementation lambda's own scalar formal: published as physical component 1
    // with an i8 carrier, which is what LambdaWitness emits its second parameter from.
    let layout = revision.Codata.EnvironmentLayouts.Values |> Assert.Single
    let implementationSymbol = Alex.CodeGeneration.CallableSymbols.tryBinding revision layout.Implementation |> Option.get
    let scalarFormal, implementationBody =
        match revision.Nodes[layout.Implementation].Kind with
        | SemanticKind.Lambda(parameters, body, _, _, _) ->
            parameters |> List.map (fun (_, _, id) -> id) |> List.filter ((<>) layout.Formal) |> Assert.Single, body
        | other -> failwithf "Expected the implementation lambda, got %A" other
    Assert.Equal<int list>([1], revision.Emission.Callable.Arguments[layout.Implementation][scalarFormal])
    Assert.Equal(Result.Ok narrowType, Alex.CodeGeneration.TypeMapping.valueTypeAt revision scalarFormal)
    let implementationActuals =
        revision.Emission.Callable.Calls.Values
        |> Seq.filter (fun call -> call.Implementation = layout.Implementation)
        |> Seq.map (fun call ->
            List.zip call.Parameters call.Arguments
            |> List.pick (fun ((_, _, formal), actual) -> if formal = scalarFormal then Some(Alex.Traversal.Values.value actual (Alex.Traversal.Values.Family - 1)) else None))
        |> Set.ofSeq
    Assert.Equal(3, implementationActuals.Count)
    let implementationExtension = Alex.Traversal.Values.meetValue implementationBody 0
    let withScope revision (input: BackEndInput) =
        { input with Catalog = Some { input.Catalog.Value with Scope = Alex.Correspondence.beginWholeGraphWitness revision } }
    let withMeets meets = withScope { revision with Codata = { revision.Codata with Meets = meets } } original
    let withMeet changed = withMeets (revision.Codata.Meets.Add(site, [changed]))
    let mutable reached = 0
    let counting change operation =
        let next = change operation
        if next <> operation then reached <- reached + 1
        next
    let rewritten change = altered original (counting change)
    // Opaque text nested in a function body is refused by the catalog constructor
    // (`Core.WitnessArtifacts.createWithProof`: "nested definition has no module-unit
    // ownership"), which `altered` goes through. A direct record copy of the catalog
    // bypasses that constructor, so these controls rewrite the module operations and
    // the catalog definitions themselves; the verifier must refuse without that barrier.
    let rewrittenDirectly change =
        let change = counting change
        let rec rewrite operation =
            match operation with
            | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
                change (MLIROp.FuncOp(FuncDef(name, parameters, results, List.map rewrite body, visibility)))
            | MLIROp.SCFOp(SCFOp.If(condition, yes, no, result)) ->
                change (MLIROp.SCFOp(SCFOp.If(condition, List.map rewrite yes, Option.map (List.map rewrite) no, result)))
            | other -> change other
        let units = catalog.Units |> List.map (fun unit ->
            { unit with Definitions = unit.Definitions |> List.map (fun row -> { row with Operation = rewrite row.Operation })
                        Operations = List.map rewrite unit.Operations })
        { original with Operations = List.map rewrite original.Operations; Catalog = Some { catalog with Units = units } }
    let changed =
        match defect with
        | "meet-missing" -> withMeets (revision.Codata.Meets.Remove site)
        | "meet-consumer" -> withMeet { meet with Consumer = NodeId(-1) }
        | "meet-width" -> withMeet { meet with To = 32 }
        | "meet-from" -> withMeet { meet with From = 16 }
        | "meet-truncate" -> withMeet { meet with Adapt = MeetKind.Truncate }
        | "meet-signed" -> withMeet { meet with Adapt = MeetKind.ExtendSigned }
        | "extension-source" ->
            rewritten (fun operation ->
                if operation = extension then MLIROp.ArithOp(ArithOp.ExtUI(adapted, Alex.Traversal.Values.value operand 0, TInt(IntWidth 8), TInt(IntWidth 64)))
                else operation)
        | "extension-width" ->
            rewritten (fun operation ->
                if operation = extension then MLIROp.ArithOp(ArithOp.ExtUI(adapted, constant, TInt(IntWidth 16), TInt(IntWidth 64)))
                else operation)
        | "extension-after-call" ->
            rewritten (function
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when List.contains extension body ->
                    let without = body |> List.filter ((<>) extension)
                    let position = without |> List.findIndex (function
                        | MLIROp.FuncOp(FuncCall(results, _, _)) -> results |> List.exists (fun result -> result.SSA = Alex.Traversal.Values.value site 0)
                        | _ -> false)
                    MLIROp.FuncOp(FuncDef(name, parameters, results, List.insertAt (position + 1) extension without, visibility))
                | operation -> operation)
        | "constant-width" ->
            rewritten (function
                | MLIROp.ArithOp(ArithOp.ConstI(result, value, TInt(IntWidth 8))) when result = constant -> MLIROp.ArithOp(ArithOp.ConstI(result, value, TInt(IntWidth 64)))
                | operation -> operation)
        | "negative-unsigned" ->
            // The published literal and its constant both become -2 while the meet still
            // extends unsigned: the exact number would not survive that extension.
            let node = revision.Nodes[operand]
            let kind =
                match node.Kind with
                | SemanticKind.Literal(NativeLiteral.Int(2L, native)) -> SemanticKind.Literal(NativeLiteral.Int(-2L, native))
                | other -> failwithf "Expected the literal 2 at the meet operand, got %A" other
            rewritten (function
                | MLIROp.ArithOp(ArithOp.ConstI(result, value, ty)) when result = constant && value = 2I -> MLIROp.ArithOp(ArithOp.ConstI(result, -2I, ty))
                | operation -> operation)
            |> withScope { revision with Nodes = revision.Nodes.Add(operand, { node with Kind = kind }) }
        | "no-meet-direct" ->
            // Coherent emission without the meet: the literal's constant and the call read
            // i64 directly, while the source still publishes the literal's carrier as i8.
            rewritten (function
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when List.contains extension body ->
                    MLIROp.FuncOp(FuncDef(name, parameters, results, body |> List.filter ((<>) extension), visibility))
                | MLIROp.FuncOp(FuncCall(results, callee, arguments)) when callOf results ->
                    MLIROp.FuncOp(FuncCall(results, callee, arguments |> List.map (fun argument -> if argument.SSA = adapted then { SSA = constant; Type = wideType } else argument)))
                | MLIROp.ArithOp(ArithOp.ConstI(result, value, ty)) when result = constant && ty = narrowType -> MLIROp.ArithOp(ArithOp.ConstI(result, value, wideType))
                | operation -> operation)
            |> withScope { revision with Codata = { revision.Codata with Meets = revision.Codata.Meets.Remove site } }
        | "implementation-formal-width" ->
            // The implementation's second formal, every invocation and every function type
            // agree on i64, and the body reads the formal directly; the source still
            // publishes the formal's carrier as i8.
            let rec retype ty =
                match ty with
                | TFunc(parameters, results) -> TFunc(parameters |> List.map (fun parameter -> if parameter = narrowType then wideType else retype parameter), List.map retype results)
                | other -> other
            let revalue (value: Val) = { value with Type = retype value.Type }
            rewritten (function
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when name = implementationSymbol ->
                    let widened = body |> List.choose (function
                        | MLIROp.ArithOp(ArithOp.ExtUI(result, Arg 1, _, _)) when result = implementationExtension -> None
                        | MLIROp.ArithOp(ArithOp.AddI(result, left, right, ty)) when right = implementationExtension -> Some(MLIROp.ArithOp(ArithOp.AddI(result, left, Arg 1, ty)))
                        | operation -> Some operation)
                    MLIROp.FuncOp(FuncDef(name, parameters |> List.map (fun (ssa, ty) -> ssa, (if ssa = Arg 1 then wideType else ty)), List.map retype results, widened, visibility))
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
                    MLIROp.FuncOp(FuncDef(name, parameters, List.map retype results, body, visibility))
                | MLIROp.FuncOp(FuncCall(results, callee, arguments)) ->
                    MLIROp.FuncOp(FuncCall(List.map revalue results, callee, arguments |> List.map (fun argument -> if implementationActuals.Contains argument.SSA then { argument with Type = wideType } else revalue argument)))
                | MLIROp.FuncOp(FuncConstant(ssa, symbol, ty)) -> MLIROp.FuncOp(FuncConstant(ssa, symbol, retype ty))
                | MLIROp.FuncOp(Return values) -> MLIROp.FuncOp(Return(List.map revalue values))
                | MLIROp.ArithOp(ArithOp.ConstI(result, value, ty)) when implementationActuals.Contains result && ty = narrowType -> MLIROp.ArithOp(ArithOp.ConstI(result, value, wideType))
                | operation -> operation)
        | "duplicate-producer" ->
            // A second operation also defines the meet value, before the exact extension.
            rewritten (function
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when List.contains extension body ->
                    let position = body |> List.findIndex ((=) extension)
                    MLIROp.FuncOp(FuncDef(name, parameters, results, List.insertAt position (MLIROp.ArithOp(ArithOp.ConstI(adapted, 2I, wideType))) body, visibility))
                | operation -> operation)
        | "extra-consumer" ->
            // The meet value is also read after the call, by a well-typed truncation.
            rewritten (function
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when List.contains extension body ->
                    let position = body |> List.findIndex (function MLIROp.FuncOp(FuncCall(results, _, _)) -> callOf results | _ -> false)
                    let extra = MLIROp.ArithOp(ArithOp.TruncI(Alex.Traversal.Values.value site 300, adapted, wideType, narrowType))
                    MLIROp.FuncOp(FuncDef(name, parameters, results, List.insertAt (position + 1) extra body, visibility))
                | operation -> operation)
        | "constant-after-extension" ->
            rewritten (function
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when List.contains extension body ->
                    let literal = body |> List.find (function MLIROp.ArithOp(ArithOp.ConstI(result, _, _)) -> result = constant | _ -> false)
                    let without = body |> List.filter ((<>) literal)
                    let position = without |> List.findIndex ((=) extension)
                    MLIROp.FuncOp(FuncDef(name, parameters, results, List.insertAt (position + 1) literal without, visibility))
                | operation -> operation)
        | "raw-use-body" ->
            // Opaque text reads the meet value after the call: invisible to a typed walk
            // unless the walk refuses opaque text in a checked body.
            let raw = MLIROp.RawMLIR(sprintf "%s = arith.trunci %s : i64 to i8" (Alex.Dialects.Core.Serialize.ssaToString (Alex.Traversal.Values.value site 300)) (Alex.Dialects.Core.Serialize.ssaToString adapted))
            rewrittenDirectly (function
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when List.contains extension body ->
                    let position = body |> List.findIndex (function MLIROp.FuncOp(FuncCall(results, _, _)) -> callOf results | _ -> false)
                    MLIROp.FuncOp(FuncDef(name, parameters, results, List.insertAt (position + 1) raw body, visibility))
                | operation -> operation)
        | "raw-use-nested" ->
            // The same opaque text hidden inside an scf.if region of the entry body, where the
            // implementation calls read their constants.
            let entrySymbol = Alex.CodeGeneration.CallableSymbols.tryBinding revision revision.Emission.Storage.Startup.Value.SourceLambda |> Option.get
            let shared = implementationActuals |> Seq.head
            let raw = MLIROp.RawMLIR(sprintf "%s = arith.extui %s : i8 to i64" (Alex.Dialects.Core.Serialize.ssaToString (Alex.Traversal.Values.value site 301)) (Alex.Dialects.Core.Serialize.ssaToString shared))
            rewrittenDirectly (function
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) when name = entrySymbol ->
                    let mutable nested = false
                    let body = body |> List.map (function
                        | MLIROp.SCFOp(SCFOp.If(condition, yes, no, result)) when not nested ->
                            nested <- true
                            MLIROp.SCFOp(SCFOp.If(condition, List.insertAt 0 raw yes, no, result))
                        | operation -> operation)
                    Assert.True(nested, "The entry body must hold an scf.if region to hide the text in")
                    MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility))
                | operation -> operation)
        | other -> failwithf "Unknown scalar meet mutation: %s" other
    let publishedOnly = Set.ofList [ "meet-missing"; "meet-consumer"; "meet-width"; "meet-from"; "meet-truncate"; "meet-signed" ]
    if not (publishedOnly.Contains defect) then
        Assert.True(reached >= 2, sprintf "Module and catalog definition must both be rewritten; reached %d" reached)
    match Snapshot.prepare changed with
    | Error msg -> Assert.Contains(reason, msg)
    | Ok _ -> failwith "Expected prepare to fail"

[<Fact>]
let ``high scalar receipt remains an exact number and old int64 readers refuse it`` () =
    let _, _, _, proof = exactScalarLowered["unsigned"].Value
    let receipt = J.parse(File.ReadAllText(Path.Combine(proof, "artifact-receipt.json")))
    let scalars =
        receipt |> J.field "LoweredEnvironments" |> J.asArray
        |> List.collect (fun row -> row |> J.field "Calls" |> J.asArray)
        |> List.map (J.field "Scalar")
    let high = scalars |> List.filter (fun value -> J.serialize value = "18446744073709551612")
    Assert.NotEmpty high
    for value in high do
        match value with JsonValue.NumberLiteral _ -> () | _ -> failwith "Exact scalar must remain a JSON number token"
        let refusal = Assert.ThrowsAny<Exception>(fun () -> J.asInt64 value |> ignore)
        Assert.Equal("Expected an exact JSON int64.", refusal.Message)
    for value in [0L; 42L; -4L; Int64.MinValue; Int64.MaxValue] do
        Assert.Equal(J.serialize (J.int64 value), J.serialize (J.bigint (bigint value)))

[<Fact>]
let ``fresh scalar environments execute with current LLVM ELF and Rocq evidence`` () =
    let graph, input, program, evidence = linked.Value
    Assert.Equal("formed\nformed\nformed\nstart\nfirst\nsecond\nalias\nshared\n", run program [])
    let document = J.parse(File.ReadAllText(Path.Combine(evidence, "artifact-receipt.json")))
    let receipt = document
    let objects = (receipt |> J.field "WritableEnvironments" |> J.asArray) |> Seq.toList
    Assert.Equal(input.WritableStorage.Length, objects.Length)
    Assert.Equal(objects.Length, objects |> List.map (fun object -> (object |> J.field "Address" |> J.asInt64)) |> List.distinct |> List.length)
    let lowered = (receipt |> J.field "LoweredEnvironments" |> J.asArray) |> Seq.toList |> Assert.Single
    Assert.True((lowered |> J.field "NoRelease" |> J.asBoolean))
    Assert.Equal(7, (lowered |> J.field "Calls" |> J.asArray |> List.length))
    Assert.True(File.Exists(Path.Combine(evidence, "link-input.bc")))
    Assert.True(File.Exists(Path.Combine(evidence, "MemoryMap.vo")))
    let checkedAnchors = (receipt |> J.field "Claims" |> J.asArray) |> Seq.map (fun item -> (item |> J.field "Anchor" |> J.asText)) |> Set.ofSeq
    let solverOnly = (receipt |> J.field "SolverOnlyAnchors" |> J.asArray) |> Seq.map J.asText |> Set.ofSeq
    for info in graph.Obligations do
        match info.Body with
        | ObligationBody.ProgramInitializationOrder _ | ObligationBody.EnvironmentStorageReservation _ | ObligationBody.ContinuationLayout _ ->
            Assert.Contains(info.Id, checkedAnchors)
            Assert.DoesNotContain(info.Id, solverOnly)
        | _ -> ()

[<Theory>]
[<InlineData("allocation")>]
[<InlineData("scalar")>]
[<InlineData("store-pointer")>]
[<InlineData("call-pointer")>]
[<InlineData("global-escape")>]
[<InlineData("return-escape")>]
let ``actual lowered operand substitutions retract environment proof`` defect =
    let _, input, _, evidence = linked.Value
    let plan = BackEnd.LLVM.EnvironmentArtifacts.prepare input |> good |> Option.defaultWith (fun () -> failwith "No environment plan")
    let objects = BackEnd.LLVM.EnvironmentArtifacts.objects plan
    let expected = BackEnd.LLVM.EnvironmentArtifacts.calls plan |> List.find (fun call -> call.Object = objects.Head.Symbol)
    let directory = Path.Combine(Path.GetTempPath(), "composer-environment-mutation-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let source, changed = Path.Combine(directory, "changed.ll"), Path.Combine(directory, "changed.bc")
        run "llvm-dis" [Path.Combine(evidence, "link-input.bc"); "-o"; source] |> ignore
        let lines = File.ReadAllLines source
        let mutable applied = false
        let lines = lines |> Array.map (fun line ->
            if not applied && defect = "return-escape" && line.Contains(" call ") && line.Contains("ptr @" + objects.Head.Symbol) then
                applied <- true
                let returned = line.TrimStart().Split(' ')[0]
                line + sprintf "\n  %%environment_return = extractvalue { ptr, { ptr, ptr, i64, [1 x i64], [1 x i64] } } %s, 1, 1\n  call void @free(ptr %%environment_return)" returned
            elif not applied && (defect = "allocation" || defect = "scalar") && line.Contains(" call ") && line.Contains("ptr @" + objects.Head.Symbol) then
                applied <- true
                if defect = "allocation" then line.Replace("ptr @" + objects.Head.Symbol, "ptr @" + objects[1].Symbol)
                else line.Replace(sprintf "i%d %s)" expected.Bits (expected.Scalar.ToString(Globalization.CultureInfo.InvariantCulture)), sprintf "i%d %s)" expected.Bits ((expected.Scalar + 1I).ToString(Globalization.CultureInfo.InvariantCulture)))
            elif not applied && defect = "store-pointer" && line.TrimStart().StartsWith("store i", StringComparison.Ordinal) then
                applied <- true
                line.Replace("ptr %1", "ptr %0")
            elif not applied && defect = "call-pointer" && line.TrimStart().StartsWith("store i", StringComparison.Ordinal) then
                applied <- true
                line + "\n  call void %1()"
            else line)
        let lines =
            if defect = "global-escape" then
                applied <- true
                Array.append lines [|"@environment_escape = private global ptr @" + objects.Head.Symbol|]
            elif defect = "return-escape" then Array.append lines [|"declare void @free(ptr)"|]
            else lines
        Assert.True applied
        let original = File.ReadAllText source
        File.WriteAllLines(source, lines)
        Assert.NotEqual<string>(original, File.ReadAllText source)
        run "opt" ["-passes=no-op-module"; source; "-o"; changed] |> ignore
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBitcode changed plan with
        | Error reason -> Assert.Contains("Environment", reason)
        | Ok _ -> failwith "A well-typed substituted linker input retained source authority"
    finally Directory.Delete(directory, true)

let private lowerWritableFixture family input =
  let plan = Snapshot.prepareWritableBuffer input |> good |> Option.get
  BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

  let directory =
      Path.GetFullPath(
          Path.Combine(
              suiteDirectory,
              "../../artifacts",
              family,
              Guid.NewGuid().ToString("N")
          )
      )

  Directory.CreateDirectory directory |> ignore

  let context: BackEndContext =
      {
          NativeTools = Composer.Hosting.ManagedTools.create ()
          SolverObserver = Core.Observation.emptyObserver ()
          Timing = Core.Timing.silent ()
          OutputPath = Path.Combine(directory, "unused")
          IntermediatesDir = Some directory
          TargetTripleOverride = Some "x86_64-unknown-linux-gnu"
          TargetPointerBits = Some 64
          TargetCpu = None
          PlatformOS = Some "linux"
          RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
          DeploymentMode = Core.Types.Dialects.Console
          EmitIntermediateOnly = true
          ExternLibraries = Set.singleton "c"
          NativeLink = NativeLinkOptions.Empty
          EmbeddedTarget = None
          XtensaTarget = None
          Deploy = false
      }

  BackEnd.LLVM.Pipeline.backend.Compile input context |> good |> ignore
  let llvm = Directory.GetFiles(directory, "*.ll") |> Assert.Single
  let bitcode = Path.Combine(directory, "actual.bc")

  run
      "opt"
      [
          "-mtriple=x86_64-unknown-linux-gnu"
          "-passes=no-op-module"
          llvm
          "-o"
          bitcode
      ]
  |> ignore

  let evidence = Snapshot.verifyWritableBufferBitcode bitcode plan |> good
  plan, directory, File.ReadAllText llvm, evidence

let private writableLowered = lazy (writableFixtureInput.Value |> snd |> lowerWritableFixture "writable-buffer-observer")
let private writableResultLowered = lazy (writableResultFixtureInput.Value |> snd |> lowerWritableFixture "writable-buffer-observer")
let private posixWritableLowered =
    lazy (posixWritableFixtureInput.Value |> snd |> lowerWritableFixture "ffi-resource-owned/posix-buffer-prep/observer/inline")
let private negativePosixWritableLowered =
    lazy (negativePosixWritableFixtureInput.Value |> snd |> lowerWritableFixture "ffi-resource-owned/libc-read-error-20261016/observer")

let private singletonWritableFixture = lazy (writableFixtureInputForCounts true true "0" 1024 1024)
let private singletonWritableLowered = lazy (singletonWritableFixture.Value |> snd |> lowerWritableFixture "ffi-utf8-20261016/writable-singleton/observer")

let private writablePrefixFixtures =
    [ 1; 3; 1024 ]
    |> List.map (fun count -> count, lazy (writablePrefixFixtureInput count))
    |> Map.ofList

let private writablePrefixLowered =
    writablePrefixFixtures
    |> Map.map (fun count fixture ->
        lazy
            (fixture.Value
             |> snd
             |> lowerWritableFixture (sprintf "ffi-utf8-20261016/writable-singleton/prefix-%d" count)))

let private writableCheckedTextLowered =
    lazy
        (writableCheckedTextFixtureInput.Value
         |> snd
         |> lowerWritableFixture "ffi-utf8-20261016/read-prefix-text/observer")

[<Fact>]
let ``writable checked text retains current runtime prefix snapshot and proof accounts`` () =
    let revision, input = writableCheckedTextFixtureInput.Value
    let plan, _, _, observed = writableCheckedTextLowered.Value
    let checkedPlan = Snapshot.writableBufferCheckedText plan |> Option.get
    let checkedEvidence = observed.CheckedText |> Option.get
    let validation =
        revision.Emission.Memory.Operations.Values
        |> Seq.choose (function MemoryWitnessOperation.Utf8Validation row -> Some row | _ -> None)
        |> Assert.Single
    let snapshot = revision.Emission.Memory.ArrayCopies[validation.Construction.Snapshot]
    let prefix =
        revision.Emission.Memory.ArrayCopies.Values
        |> Seq.filter (fun copy -> copy.Site <> snapshot.Site)
        |> Assert.Single
    let source = revision.Emission.Callable.AliasTargets[snapshot.Source]
    match revision.Nodes[source].Kind, revision.Nodes[source].Children with
    | SemanticKind.EagerExpr copied, [ child ] when copied = child -> Assert.Equal(prefix.Site, copied)
    | _ -> failwith "Checked text lost its exact eager copied-prefix source"
    Assert.Equal(ValueRange.Bounded(0I, 3I), prefix.CountCarrier.Range)
    Assert.Equal(ValueRange.Bounded(1I, 3I), snapshot.CountCarrier.Range)
    Assert.NotEqual(prefix.Allocation, snapshot.Allocation)
    Assert.Empty(Snapshot.checkedTextSources checkedPlan)
    Assert.True checkedEvidence.Count.IsNone
    Assert.True checkedEvidence.RuntimeExtent.IsSome
    Assert.True checkedEvidence.ClosedPointers
    Assert.True observed.ClosedPointers
    let prefixClaims = Snapshot.writableBufferClaims plan |> Map.keys |> Set.ofSeq
    let checkedClaims = Snapshot.checkedTextClaims checkedPlan |> Map.keys |> Set.ofSeq
    Assert.NotEmpty prefixClaims
    Assert.NotEmpty checkedClaims
    Assert.Empty(Set.intersect prefixClaims checkedClaims)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Theory>]
[<InlineData("bound", "Checked text validator guard no longer bounds its exact snapshot extent.")>]
[<InlineData("source-pointer", "Checked text validator byte address is not its exact private snapshot/current scan cursor.")>]
[<InlineData("copy-completion", "Checked text loop exit has an unaccounted incoming edge.")>]
let ``writable checked text refuses changed scan and incomplete snapshot copy`` (defect, reason) =
    let plan, directory, original, _ = writableCheckedTextLowered.Value
    let exactlyOne pattern =
        System.Text.RegularExpressions.Regex.Matches(original, pattern)
        |> Seq.cast<System.Text.RegularExpressions.Match>
        |> Assert.Single
    let guard =
        exactlyOne @"(?m)^(?<start>[ \t]*%\w+ = icmp )slt(?<tail> i64 (?<index>%\w+), %\w+)[ \t]*$"
    let changed =
        if defect = "copy-completion" then
            let escaped value = System.Text.RegularExpressions.Regex.Escape value
            let address =
                exactlyOne
                    (@"(?m)^\s*%\w+ = getelementptr inbounds(?: nuw)? i8, ptr (?<base>%\w+), i64 "
                     + escaped guard.Groups["index"].Value + @"[ \t]*$")
            let allocation = exactlyOne (@"(?m)^\s*" + escaped address.Groups["base"].Value + @" = alloca i8, i64 (?<extent>%\w+), align 1[ \t]*$")
            let extent = exactlyOne (@"(?m)^\s*" + escaped allocation.Groups["extent"].Value + @" = zext i8 (?<count>%\w+) to i64[ \t]*$")
            let bound = exactlyOne (@"(?m)^\s*(?<condition>%\w+) = icmp ult i8 (?<cursor>%\w+), " + escaped extent.Groups["count"].Value + @"[ \t]*$")
            let branch = exactlyOne (@"(?m)^\s*br i1 " + escaped bound.Groups["condition"].Value + @", label %\w+, label %(?<exit>\w+)[ \t]*$")
            let load = exactlyOne (@"(?m)^\s*" + escaped bound.Groups["cursor"].Value + @" = load i8, ptr (?<cell>%\w+), align 1[ \t]*$")
            let initial = exactlyOne (@"(?m)^(?<store>[ \t]*store i8 0, ptr " + escaped load.Groups["cell"].Value + @", align 1\r?\n)(?<indent>[ \t]*)br label %(?<header>\w+)[ \t]*$")
            let changedInitial =
                initial.Groups["store"].Value + initial.Groups["indent"].Value
                + "br i1 true, label %" + branch.Groups["exit"].Value + ", label %" + initial.Groups["header"].Value
            original.Remove(initial.Index, initial.Length).Insert(initial.Index, changedInitial)
        elif defect = "bound" then
            original.Remove(guard.Index, guard.Length)
                .Insert(guard.Index, guard.Groups["start"].Value + "sle" + guard.Groups["tail"].Value)
        else
            let address =
                exactlyOne
                    (@"(?m)^(?<start>[ \t]*%\w+ = getelementptr inbounds(?: nuw)? i8, ptr )(?<base>%\w+)(?<tail>, i64 "
                     + System.Text.RegularExpressions.Regex.Escape guard.Groups["index"].Value + @")[ \t]*$")
            let allocations =
                System.Text.RegularExpressions.Regex.Matches(original, @"(?m)^[ \t]*(?<result>%\w+) = alloca i8, i64 %\w+, align 1[ \t]*$")
                |> Seq.cast<System.Text.RegularExpressions.Match>
                |> Seq.toList
            Assert.Equal(2, allocations.Length)
            Assert.Contains(allocations, fun allocation -> allocation.Groups["result"].Value = address.Groups["base"].Value)
            let prefix =
                allocations
                |> List.filter (fun allocation -> allocation.Groups["result"].Value <> address.Groups["base"].Value)
                |> Assert.Single
            original.Remove(address.Index, address.Length)
                .Insert(address.Index, address.Groups["start"].Value + prefix.Groups["result"].Value + address.Groups["tail"].Value)
    Assert.NotEqual<string>(original, changed)
    let path = Path.Combine(directory, "checked-prefix-" + defect + ".ll")
    let bitcode = Path.ChangeExtension(path, ".bc")
    File.WriteAllText(path, changed)
    run "opt" ["-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; path; "-o"; bitcode] |> ignore
    match Snapshot.verifyWritableBufferBitcode bitcode plan with
    | Error refusal -> Assert.Contains(reason, refusal)
    | Ok _ -> failwith "Changed runtime checked-text scan retained its original source authority"

[<Theory>]
[<InlineData("construction", "Checked text snapshot construction lost its exact current guard requirement.")>]
[<InlineData("source", "Checked text source read lost its exact current bound requirement.")>]
[<InlineData("destination", "Checked text destination write lost its exact current bound requirement.")>]
[<InlineData("none", "Checked text None case lost its exact current tag assertion.")>]
let ``writable checked text refuses changed current guard requirement`` (role, reason) =
    let plan, directory, original, observed = writableCheckedTextLowered.Value
    let matches pattern text =
        System.Text.RegularExpressions.Regex.Matches(text, pattern)
        |> Seq.cast<System.Text.RegularExpressions.Match>
        |> Seq.toList
    let exactlyOne pattern text = matches pattern text |> Assert.Single
    let escaped value = System.Text.RegularExpressions.Regex.Escape value
    let definition =
        matches @"(?ms)^define [^\r\n]*\{.*?^\}" original
        |> List.filter (fun row -> (row.Value.Split('\n')[0]).Contains("@" + observed.Function + "("))
        |> Assert.Single
    let body = definition.Value
    let scan = exactlyOne @"(?m)^\s*%\w+ = icmp slt i64 (?<cursor>%\w+), %\w+[ \t]*$" body
    let scanAddress = exactlyOne (@"(?m)^\s*%\w+ = getelementptr inbounds(?: nuw)? i8, ptr (?<base>%\w+), i64 " + escaped scan.Groups["cursor"].Value + @"[ \t]*$") body
    let snapshot = scanAddress.Groups["base"].Value
    let allocations = matches @"(?m)^\s*(?<result>%\w+) = alloca i8, i64 %\w+, align 1[ \t]*$" body
    Assert.Equal(2, allocations.Length)
    let prefix = allocations |> List.filter(fun row -> row.Groups["result"].Value<>snapshot) |> Assert.Single
    let none = exactlyOne @"(?m)^\s*%\w+ = phi i64 \[ 14, %(?<block>\w+) \], \[ %\w+, %\w+ \][ \t]*$" body
    let block =
        matches @"(?ms)^(?<label>\w+):[^\r\n]*\r?\n(?<body>.*?)(?=^\w+:|^\}|\z)" body
        |> List.filter(fun row ->
            match role with
            | "construction" -> row.Value.Contains(snapshot + " = alloca i8,")
            | "source" | "destination" ->
                let pointer = if role="source" then prefix.Groups["result"].Value else snapshot
                let addresses = matches (@"(?m)^\s*(?<address>%\w+) = getelementptr inbounds(?: nuw)? i8, ptr " + escaped pointer + @", i64 %\w+[ \t]*$") row.Value
                addresses |> List.exists(fun address ->
                    let pointer = escaped address.Groups["address"].Value
                    let access = if role="source" then @"load i8, ptr " + pointer else @"store i8 %\w+, ptr " + pointer
                    System.Text.RegularExpressions.Regex.IsMatch(row.Value,access + @", align 1"))
            | "none" -> row.Groups["label"].Value=none.Groups["block"].Value
            | _ -> false)
        |> Assert.Single
    let call = exactlyOne @"(?m)^[ \t]*call void @__clef_requirement_\w+\(i1 (?<operand>%\w+)\)[ \t]*$" block.Value
    let operand = call.Groups["operand"]
    let position = definition.Index + block.Index + operand.Index
    let changed = original.Remove(position,operand.Length).Insert(position,"true")
    Assert.NotEqual<string>(original,changed)
    let path = Path.Combine(directory,"checked-prefix-requirement-" + role + ".ll")
    let bitcode = Path.ChangeExtension(path,".bc")
    File.WriteAllText(path,changed)
    run "opt" ["-mtriple=x86_64-unknown-linux-gnu";"-passes=no-op-module";path;"-o";bitcode] |> ignore
    match Snapshot.verifyWritableBufferBitcode bitcode plan with
    | Error refusal -> Assert.Contains(reason,refusal)
    | Ok _ -> failwith "Changed runtime checked-text requirement retained source correspondence"

[<Theory>]
[<InlineData(1)>]
[<InlineData(3)>]
[<InlineData(1024)>]
let ``guarded writable prefix observes current copy count capacity and exclusive receipt`` count =
    let revision, input = writablePrefixFixtures[count].Value
    let plan, _, _, observed = writablePrefixLowered[count].Value

    let prefix =
        match observed.Caller with
        | Snapshot.PrefixEvidence row -> row
        | _ -> failwith "Prefix was classified as probe"

    let copy = revision.Emission.Memory.ArrayCopies.Values |> Assert.Single
    let result = observed.Result.Value
    Assert.Equal(1024L, observed.Capacity)
    Assert.Equal(int64 count, observed.Count)
    Assert.Equal(ValueRange.Bounded(0I, bigint count), revision.Emission.Numeric.Values[copy.Count].Range)

    Assert.Equal(
        ValueRange.Bounded(1I, bigint count),
        revision.Emission.Numeric.Values[copy.CountOperand.Reference].Range
    )

    Assert.NotEqual(copy.Count, copy.CountOperand.Reference)
    let countBits = match revision.Emission.Numeric.Values[copy.Count].Slot with SettledSlot.Integer(bits,_) -> bits | _ -> failwith "Missing current count carrier"
    Assert.Equal(countBits, prefix.CountBits)
    let countAdaptation = Alex.Traversal.TransferTypes.meetFor revision copy.Count copy.Count
    Assert.Equal(countAdaptation.IsSome, prefix.CountAdaptation.IsSome)
    Assert.Equal(4, prefix.Coverage.Length)
    let refined = revision.Emission.Numeric.Values[copy.CountOperand.Reference].Obligations |> List.exactlyOne
    Assert.Equal(revision.CurrentClaims[refined].Id, prefix.RefinedCoverage)
    Assert.Equal(10, (Snapshot.writableBufferClaims plan).Count)
    Assert.True observed.ClosedPointers
    Assert.True(result.ZeroBranch < prefix.Allocation)
    Assert.True(prefix.Allocation < prefix.Copy && prefix.Read < prefix.Copy)
    Assert.NotEqual(prefix.LoopHeader, prefix.LoopExit)
    Assert.True(result.ByteResult.IsNone)
    let encoded = BackEnd.LLVM.ArtifactProof.encodeWritableBufferEvidence observed
    Assert.Equal("Prefix", encoded |> J.field "Profile" |> J.asText)
    Assert.Equal(prefix.RefinedCoverage, encoded |> J.field "Prefix" |> J.field "RefinedCoverage" |> J.asText)
    Assert.Equal(prefix.CountBits, encoded |> J.field "Prefix" |> J.field "CountBits" |> J.asInt64 |> int)
    Assert.Equal(prefix.CountValue, encoded |> J.field "Prefix" |> J.field "CountValue" |> J.asInt64 |> int)
    Assert.Equal(J.optional J.integer None, encoded |> J.field "Result" |> J.field "ByteResult")

    Assert.ThrowsAny<Exception>(fun () -> encoded |> J.field "ReadSite" |> ignore)
    |> ignore

    Assert.Equal(prefix.CopySite, encoded |> J.field "Prefix" |> J.field "CopySite" |> J.asInt64 |> int)

    Assert.Equal<string list>(
        prefix.Coverage,
        encoded
        |> J.field "Prefix"
        |> J.field "Coverage"
        |> J.asArray
        |> List.map J.asText
    )

    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Fact>]
let ``guarded writable prefix refuses changed refined count scope and withdrawn support`` () =
    let revision, original = writablePrefixFixtures[1024].Value
    let copy = revision.Emission.Memory.ArrayCopies.Values |> Assert.Single
    let catalog = original.Catalog.Value

    let refuses expected changed =
        let input =
            { original with
                Catalog =
                    Some
                        { catalog with
                            Scope = Alex.Correspondence.beginWholeGraphWitness changed
                        }
            }

        match Snapshot.prepareWritableBuffer input with
        | Error msg -> Assert.Contains(expected, msg)
        | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

    let changedCopy =
        { copy with
            CountOperand =
                { copy.CountOperand with
                    Reference = copy.Count
                }
        }

    refuses
        "Writable prefix changed its exact outer/refined count, scope or source copy account."
        { revision with
            Emission =
                { revision.Emission with
                    Memory =
                        { revision.Emission.Memory with
                            ArrayCopies = revision.Emission.Memory.ArrayCopies.Add(copy.Site, changedCopy)
                        }
                }
        }

    let allocation =
        match revision.Emission.Memory.Operations[copy.Allocation.Value] with
        | MemoryWitnessOperation.ArrayAllocation row -> row
        | _ -> failwith "Missing prefix allocation"

    let wrongResidence =
        match allocation.Residence with
        | MemoryResidence.Stack(_, space) -> MemoryResidence.Stack(copy.Site, space)
        | _ -> failwith "Expected stack allocation"

    let changedAllocation =
        MemoryWitnessOperation.ArrayAllocation
            { allocation with
                Residence = wrongResidence
            }

    refuses
        "Writable prefix changed its exact outer/refined count, scope or source copy account."
        { revision with
            Emission =
                { revision.Emission with
                    Memory =
                        { revision.Emission.Memory with
                            Operations = revision.Emission.Memory.Operations.Add(allocation.Site, changedAllocation)
                        }
                }
        }

    let claim =
        revision.CurrentClaims
        |> Map.toList
        |> List.find (fun (citizen, _) ->
            revision.ObligationSources.TryFind citizen
            |> Option.exists (
                List.exists (function
                    | first :: _ -> first = allocation.Site
                    | _ -> false)
            ))
        |> fst

    refuses
        "Writable prefix lost its exact current layout/capacity/index/address citizens."
        { revision with
            CurrentClaims = revision.CurrentClaims.Remove claim
        }

    let refined =
        revision.Emission.Numeric.Values[copy.CountOperand.Reference].Obligations
        |> List.exactlyOne

    let storageCitizens =
        revision.CurrentClaims
        |> Map.toList
        |> List.filter (fun (citizen, _) ->
            revision.ObligationSources.TryFind citizen
            |> Option.exists (
                List.exists (function
                    | first :: _ -> first = allocation.Site
                    | _ -> false)
            ))

    Assert.Equal(4, storageCitizens.Length)

    let changedSupport =
        { revision with
            ObligationSources = revision.ObligationSources.Remove refined
        }

    for citizen, info in storageCitizens do
        Assert.Equal(info, changedSupport.CurrentClaims[citizen])

    refuses "Writable prefix refined count lost its exact current numeric citizen or source support." changedSupport

[<Fact>]
let ``writable memory census refuses overlap unclaimed and duplicate physical operations`` () =
    let revision, _ = writablePrefixFixtures[1024].Value
    let copy = revision.Emission.Memory.ArrayCopies.Values |> Assert.Single
    let one, two = copy.Site, copy.Allocation.Value

    let method =
        typeof<Snapshot.WritableBufferEvidence>.Assembly
            .GetType("BackEnd.LLVM.EnvironmentArtifacts")
            .GetMethod(
                "validateWritableMemoryInventory",
                System.Reflection.BindingFlags.Static
                ||| System.Reflection.BindingFlags.NonPublic
            )

    Assert.NotNull method

    let invoke required parts actual =
        method.Invoke(null, [| box required; box parts; box actual |])
        |> unbox<Result<unit, string>>

    let empty: MemRefOp list = []
    invoke (Set.ofList [ one; two ]) [ Set.singleton one, empty; Set.singleton two, empty ] empty |> good

    let refuses expected required parts actual =
        match invoke required parts actual with
        | Error msg -> Assert.Contains(expected, msg)
        | Ok () -> failwith "Expected validateWritableMemoryInventory to fail"

    refuses
        "Writable owners claimed the same source memory site twice."
        (Set.singleton one)
        [ Set.singleton one, empty; Set.singleton one, empty ]
        empty

    refuses
        "Writable source memory inventory contains an unclaimed or extra operation/copy."
        (Set.ofList [ one; two ])
        [ Set.singleton one, empty ]
        empty

    let operation = MemRefOp.Alloca(V(-1, 0), TMemRefStatic(1, TInt(IntWidth 8)), None)
    invoke (Set.singleton one) [ Set.singleton one, [ operation ] ] [ operation ] |> good

    refuses
        "Writable typed memory multiset contains an omitted, duplicated or unaccounted operation."
        (Set.singleton one)
        [ Set.singleton one, [ operation; operation ] ]
        [ operation ]

[<Fact>]
let ``guarded writable prefix refuses another zero extension source and hybrid probe`` () =
    let revision, original = writablePrefixFixtures[1024].Value

    let equality =
        revision.Emission.Numeric.Operations.Values
        |> Seq.find (fun row ->
            row.Kind = NumericOperationKind.Equal
            && row.Operands.Length = 2
            && (row.Operands[1].Adaptation
                |> Option.exists (fun meet -> meet.Adapt = MeetKind.ExtendUnsigned)))

    let _, destination =
        Alex.Traversal.TransferTypes.meetFor revision equality.Site equality.Operands[1].Actual
        |> Option.get

    let mutable reached = 0

    let rec change operation =
        match operation with
        | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
            MLIROp.FuncOp(
                FuncDef(
                    name,
                    parameters,
                    results,
                    MLIROp.ArithOp(ArithOp.ConstI(V(2147483000, 0), 0I, TInt(IntWidth 8))) :: body,
                    visibility
                )
            )
        | MLIROp.SCFOp(SCFOp.If(condition, yes, no, result)) ->
            MLIROp.SCFOp(SCFOp.If(condition, List.map change yes, Option.map (List.map change) no, result))
        | MLIROp.ArithOp(ArithOp.ExtUI(actual, _, from, target)) when actual = destination ->
            reached <- reached + 1
            MLIROp.ArithOp(ArithOp.ExtUI(actual, V(2147483000, 0), from, target))
        | other -> other

    let changed = altered original change
    Assert.True(reached > 0, "The exact current zero-operand extension must be changed")

    match Snapshot.prepareWritableBuffer changed with
    | Error msg -> Assert.Contains("Writable comparison lost its exact source-selected operand adaptation.", msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

    let hybrid (source: string) =
        source.Replace(
            "if result < 0 then 11 elif result = 0 then 12 else if buffer[0] = 102 then 0 else 13",
            "if result < 0 then 11\n    elif result = 0 then 12\n    else\n        let prefix = eager (Array.sub buffer 0 result)\n        if buffer[0] = 102 then prefix.Length else 13"
        )

    let _, input = writableFixtureInputForSource hybrid true true "0" 1024 3

    match Snapshot.prepareWritableBuffer input with
    | Error msg -> Assert.Contains("Writable prefix escaped through its source return instead of yielding Length.", msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

[<Fact>]
let ``guarded writable prefix refuses an unowned physical pointer exposure`` () =
    let plan, directory, text, _ = writablePrefixLowered[1024].Value

    let renamed =
        System.Text.RegularExpressions.Regex.Replace(text, @"%(\d+)\b", "%escape_$1")
        |> fun source -> System.Text.RegularExpressions.Regex.Replace(source, @"(?m)^(\d+):", "escape_$1:")

    let assemble label (source: string) =
        let path = Path.Combine(directory, label + ".ll")
        let bitcode = Path.ChangeExtension(path, ".bc")
        File.WriteAllText(path, source)

        run
            "opt"
            [
                "-mtriple=x86_64-unknown-linux-gnu"
                "-passes=no-op-module"
                path
                "-o"
                bitcode
            ]
        |> ignore

        bitcode

    Snapshot.verifyWritableBufferBitcode (assemble "prefix-renamed-positive" renamed) plan
    |> good
    |> ignore

    let allocation =
        System.Text.RegularExpressions.Regex.Matches(
            renamed,
            @"(?m)^\s*(?<destination>%\w+) = alloca i8, i64 %\w+, align 1"
        )
        |> Seq.cast<System.Text.RegularExpressions.Match>
        |> Assert.Single

    let exposure =
        "\n  %unowned_prefix_address = ptrtoint ptr "
        + allocation.Groups["destination"].Value
        + " to i64"

    let escaped = renamed.Replace(allocation.Value, allocation.Value + exposure)
    Assert.NotEqual<string>(renamed, escaped)

    match Snapshot.verifyWritableBufferBitcode (assemble "prefix-unowned-pointer" escaped) plan with
    | Error reason ->
        Assert.Contains("Writable prefix pointer escaped its exact source stack scope and access inventory.", reason)
    | Ok _ -> failwith "Unowned prefix address exposure retained current artifact authority"

[<Theory>]
[<InlineData(1)>]
[<InlineData(3)>]
[<InlineData(1024)>]
let ``guarded writable prefix refuses a changed physical copy bound`` count =
    let plan, directory, text, _ = writablePrefixLowered[count].Value

    let regex pattern =
        System.Text.RegularExpressions.Regex.Matches(text, pattern)
        |> Seq.cast<System.Text.RegularExpressions.Match>
        |> Assert.Single

    let allocation = regex @"(?m)^\s*%\w+ = alloca i8, i64 (?<count>%\w+), align 1\s*$"
    let extent =
        regex (
            @"(?m)^\s*"
            + System.Text.RegularExpressions.Regex.Escape allocation.Groups["count"].Value
            + @" = zext i(?<bits>\d+) (?<value>%\w+) to i64\s*$"
        )

    let guard =
        regex (
            @"icmp ult i"
            + extent.Groups["bits"].Value
            + @" %\w+, "
            + System.Text.RegularExpressions.Regex.Escape extent.Groups["value"].Value
            + @"\b"
        )

    let changed =
        text
            .Remove(guard.Index, guard.Length)
            .Insert(guard.Index, System.Text.RegularExpressions.Regex.Replace(guard.Value, @", %\w+$", ", 0"))

    Assert.NotEqual<string>(text, changed)
    let path = Path.Combine(directory, "prefix-changed-copy-bound.ll")
    let bitcode = Path.ChangeExtension(path, ".bc")
    File.WriteAllText(path, changed)

    run
        "opt"
        [
            "-mtriple=x86_64-unknown-linux-gnu"
            "-passes=no-op-module"
            path
            "-o"
            bitcode
        ]
    |> ignore

    match Snapshot.verifyWritableBufferBitcode bitcode plan with
    | Error reason -> Assert.Contains("Writable prefix lost its exact result-bounded copy guard.", reason)
    | Ok _ -> failwith "Changed physical copy bound retained current artifact authority"

[<Fact>]
let ``guarded writable prefix refuses native call before complete zero initialization`` () =
    let plan, directory, text, observed = writablePrefixLowered[1024].Value

    let regex (pattern: string) (source: string) =
        System.Text.RegularExpressions.Regex.Matches(source, pattern)
        |> Seq.cast<System.Text.RegularExpressions.Match>
        |> Assert.Single

    let renamed =
        System.Text.RegularExpressions.Regex.Replace(text, @"%(\d+)\b", "%initorder_$1")
        |> fun source -> System.Text.RegularExpressions.Regex.Replace(source, @"(?m)^(\d+):", "initorder_$1:")

    let assemble label (source: string) =
        let path = Path.Combine(directory, label + ".ll")
        let bitcode = Path.ChangeExtension(path, ".bc")
        File.WriteAllText(path, source)

        run
            "opt"
            [
                "-mtriple=x86_64-unknown-linux-gnu"
                "-passes=no-op-module"
                path
                "-o"
                bitcode
            ]
        |> ignore

        bitcode

    Snapshot.verifyWritableBufferBitcode (assemble "prefix-initorder-renamed-positive" renamed) plan
    |> good
    |> ignore

    let functionText =
        regex
            ("(?ms)(?<header>^define [^\n]* @"
             + System.Text.RegularExpressions.Regex.Escape observed.Function
             + @"\([^\n]*\) \{\n)(?<body>.*?)(?<ending>^\})")
            renamed

    let body = "initorder_entry:\n" + functionText.Groups["body"].Value

    let labels =
        System.Text.RegularExpressions.Regex.Matches(body, @"(?m)^(?<name>[A-Za-z_][\w.]*):[^\r\n]*\r?\n")
        |> Seq.cast<System.Text.RegularExpressions.Match>
        |> Seq.toList

    let blocks =
        labels
        |> List.mapi (fun index label ->
            let start = label.Index + label.Length

            let finish =
                if index + 1 = labels.Length then
                    body.Length
                else
                    labels[index + 1].Index

            label.Groups["name"].Value, body.Substring(start, finish - start))

    let blockContaining (token: string) =
        blocks
        |> List.filter (fun (_, content) -> content.Contains(token, StringComparison.Ordinal))
        |> Assert.Single

    let entry, entryBody = blocks.Head

    let cell =
        regex @"(?m)^\s*(?<cell>%\w+) = alloca i32, i64 1, align 4\s*$" entryBody
        |> fun found -> found.Groups["cell"].Value

    let initial =
        regex
            ("(?m)^[ \t]*store i32 0, ptr "
             + System.Text.RegularExpressions.Regex.Escape cell
             + @", align 4[ \t]*\r?\n")
            entryBody

    let branchTarget content =
        System.Text.RegularExpressions.Regex.Match(content, @"(?m)^[ \t]*br label %(?<target>\w+)[ \t]*\r?$")

    let header = (branchTarget entryBody).Groups["target"].Value
    Assert.NotEmpty header
    let native, _ = blockContaining ("call i64 @" + observed.Symbol + "(")

    let requirement, requirementBody =
        blockContaining "call void @__clef_requirement_2("

    let helper =
        regex @"(?m)^[ \t]*call void @__clef_requirement_2\([^\r\n]*\r?\n" requirementBody

    let continuation = requirementBody.Substring(helper.Index + helper.Length)
    let destination = "initorder_after_fill"
    Assert.DoesNotContain(blocks, fun (name, _) -> name = destination)

    let changedEntry =
        entryBody.Remove(initial.Index, initial.Length)
        |> fun content ->
            System.Text.RegularExpressions.Regex.Replace(
                content,
                @"(?m)^[ \t]*br label %"
                + System.Text.RegularExpressions.Regex.Escape header
                + @"[ \t]*\r?$",
                "  br label %" + native
            )

    let headerBody = blocks |> List.find (fun (name, _) -> name = header) |> snd

    let changedHeader =
        System.Text.RegularExpressions.Regex.Replace(
            headerBody,
            @"(?m)(br i1 [^\r\n]*, label %)"
            + System.Text.RegularExpressions.Regex.Escape native
            + @"[ \t]*\r?$",
            System.Text.RegularExpressions.MatchEvaluator(fun found -> found.Groups[1].Value + destination)
        )

    Assert.NotEqual<string>(entryBody, changedEntry)
    Assert.NotEqual<string>(headerBody, changedHeader)

    let changedRequirement =
        requirementBody.Substring(0, helper.Index + helper.Length)
        + initial.Value
        + "  br label %"
        + header
        + "\n"

    // Splitting destination setup adds one br. Coalesce only the existing
    // init predicate's unconditional edge into its requirement/body block,
    // retaining its phi, helper, accesses and exact backedge unchanged.
    let initHelper, initHelperBody = blockContaining "call void @__clef_requirement_1("

    let predicate, predicateBody =
        blocks
        |> List.filter (fun (_, content) ->
            let branch = branchTarget content
            branch.Success && branch.Groups["target"].Value = initHelper)
        |> Assert.Single

    let changedPredicate =
        System.Text.RegularExpressions.Regex.Replace(
            predicateBody,
            @"(?m)^[ \t]*br label %"
            + System.Text.RegularExpressions.Regex.Escape initHelper
            + @"[ \t]*\r?\n",
            System.Text.RegularExpressions.MatchEvaluator(fun _ -> initHelperBody)
        )

    Assert.NotEqual<string>(predicateBody, changedPredicate)

    let replacements =
        Map.ofList
            [
                entry, changedEntry
                header, changedHeader
                requirement, changedRequirement
                predicate, changedPredicate
            ]

    let changedBody =
        blocks
        |> List.collect (fun (name, content) ->
            if name = initHelper then
                []
            else
                [ name, replacements.TryFind name |> Option.defaultValue content ]
                @ (if name = requirement then
                       [ destination, continuation ]
                   else
                       []))
        |> List.map (fun (name, content) -> name + ":\n" + content)
        |> String.concat ""

    let changedFunction =
        functionText.Groups["header"].Value
        + changedBody
        + functionText.Groups["ending"].Value

    let changed =
        renamed.Remove(functionText.Index, functionText.Length).Insert(functionText.Index, changedFunction)

    Assert.NotEqual<string>(renamed, changed)

    match Snapshot.verifyWritableBufferBitcode (assemble "prefix-native-before-initialization" changed) plan with
    | Error reason -> Assert.Contains("Writable native call precedes complete source zero initialization.", reason)
    | Ok _ -> failwith "Native call before complete zero initialization retained current artifact authority"

[<Fact>]
let ``guarded writable prefix refuses changed numeric comparison target width`` () =
    let plan, directory, text, _ = writablePrefixLowered[3].Value

    let flags =
        System.Reflection.BindingFlags.Public
        ||| System.Reflection.BindingFlags.NonPublic

    let field name (record: obj) =
        let fields =
            Microsoft.FSharp.Reflection.FSharpType.GetRecordFields(record.GetType(), flags)

        let index = fields |> Array.findIndex (fun field -> field.Name = name)
        Microsoft.FSharp.Reflection.FSharpValue.GetRecordFields(record, flags)[index]

    let replace name replacement (record: obj) =
        let fields =
            Microsoft.FSharp.Reflection.FSharpType.GetRecordFields(record.GetType(), flags)

        let values = Microsoft.FSharp.Reflection.FSharpValue.GetRecordFields(record, flags)

        let changed =
            values
            |> Array.mapi (fun index value -> if fields[index].Name = name then replacement else value)

        Assert.Contains(fields, fun field -> field.Name = name)
        Microsoft.FSharp.Reflection.FSharpValue.MakeRecord(record.GetType(), changed, flags)

    let caller = field "Caller" (box plan)

    let case, values =
        Microsoft.FSharp.Reflection.FSharpValue.GetUnionFields(caller, caller.GetType(), flags)

    Assert.Equal("WritablePrefix", case.Name)
    let prefix = Assert.Single values
    let numeric = field "Numeric" prefix |> unbox<NumericWitnessProjection>
    let read = field "Read" prefix |> unbox<MemoryArrayAccessWitness>
    let operation = numeric.Operations[read.Bounds.Upper]

    let carrier =
        operation.OperationCarrier
        |> Option.defaultWith (fun () -> failwith "Missing current comparison carrier")

    let bits, format =
        match carrier with
        | SettledSlot.Integer(bits, format) -> bits, format
        | _ -> failwith "Missing current integer comparison carrier"

    Assert.Equal(32, bits)
    let changedCarrier = SettledSlot.Integer(64, format)

    let changedOperation =
        { operation with
            OperationCarrier = Some changedCarrier
        }

    let changedNumeric =
        { numeric with
            Operations = numeric.Operations.Add(operation.Site, changedOperation)
        }

    let changedPrefix = replace "Numeric" (box changedNumeric) prefix

    let changedCaller =
        Microsoft.FSharp.Reflection.FSharpValue.MakeUnion(case, [| changedPrefix |], flags)

    let changedPlan =
        replace "Caller" changedCaller (box plan) |> unbox<Snapshot.WritableBufferPlan>

    let path = Path.Combine(directory, "prefix-operation-width.ll")
    let bitcode = Path.ChangeExtension(path, ".bc")
    File.WriteAllText(path, text)

    run
        "opt"
        [
            "-mtriple=x86_64-unknown-linux-gnu"
            "-passes=no-op-module"
            path
            "-o"
            bitcode
        ]
    |> ignore

    Snapshot.verifyWritableBufferBitcode bitcode plan |> good |> ignore

    match Snapshot.verifyWritableBufferBitcode bitcode changedPlan with
    | Error reason -> Assert.Contains("Writable prefix bound changed its current operand adaptation.", reason)
    | Ok _ -> failwith "Changed numeric comparison width retained current artifact authority"

[<Theory>]
[<InlineData(4, 2)>]
[<InlineData(1024, 1024)>]
let ``finite writable singleton observes current capacity count and selected loop carrier`` (capacity, count) =
    let revision, input, (_, _, _, observed) =
        if capacity = 1024 then
            let revision, input = singletonWritableFixture.Value
            revision, input, singletonWritableLowered.Value
        else
            let revision, input = writableFixtureInputForCounts true true "0" capacity count
            revision, input, lowerWritableFixture "ffi-utf8-20261016/writable-singleton/observer" input
    let useRow = revision.Emission.Boundary.WritableBufferUses.Values |> Assert.Single
    Assert.Equal(ValueRange.Bounded(bigint count, bigint count), revision.Emission.Numeric.Values[useRow.Count].Range)
    Assert.Equal(int64 capacity, observed.Capacity)
    Assert.Equal(int64 count, observed.Count)
    Assert.True observed.ClosedPointers
    Assert.Equal(6, (Snapshot.prepareWritableBuffer input |> good |> Option.get |> Snapshot.writableBufferClaims).Count)
    if capacity = 1024 then
        let allocation = match revision.Emission.Memory.Operations[useRow.Allocation] with MemoryWitnessOperation.ArrayAllocation row -> row | _ -> failwith "Missing allocation"
        let init = allocation.Construction.Initialization.Value
        Assert.Equal(SettledSlot.Integer(32, Some "unsigned32"), revision.Emission.Numeric.Values[init.Index].Slot)
        Assert.Contains(revision.Codata.Meets[init.Index], fun meet -> meet.Consumer = init.Index && meet.Operand = init.Initial && meet.From = 8 && meet.To = 32 && meet.Adapt = MeetKind.ExtendUnsigned)

[<Fact>]
let ``finite writable singleton refuses changed source initialization and physical counter storage`` () =
    let revision, original = singletonWritableFixture.Value
    let plan, directory, text, _ = singletonWritableLowered.Value
    let useRow = revision.Emission.Boundary.WritableBufferUses.Values |> Assert.Single
    let allocation = match revision.Emission.Memory.Operations[useRow.Allocation] with MemoryWitnessOperation.ArrayAllocation row -> row | _ -> failwith "Missing allocation"
    let init = allocation.Construction.Initialization.Value
    let catalog = original.Catalog.Value
    let changed = {revision with Codata = {revision.Codata with Meets = revision.Codata.Meets.Remove init.Index}}
    let input = {original with Catalog = Some {catalog with Scope = Alex.Correspondence.beginWholeGraphWitness changed}}
    match Snapshot.prepareWritableBuffer input with
    | Error msg -> Assert.Contains("Writable initialization counter adaptation differs from its current source account.", msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to fail"
    let renamed = System.Text.RegularExpressions.Regex.Replace(text, @"%(\d+)\b", "%singleton_$1")
                  |> fun source -> System.Text.RegularExpressions.Regex.Replace(source, @"(?m)^(\d+):", "singleton_$1:")
    let assemble label (source: string) =
        let path = Path.Combine(directory, label + ".ll")
        let bitcode = Path.ChangeExtension(path, ".bc")
        File.WriteAllText(path, source)
        run "opt" ["-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; path; "-o"; bitcode] |> ignore
        bitcode
    Snapshot.verifyWritableBufferBitcode (assemble "renamed-positive" renamed) plan |> good |> ignore
    let expected = "alloca i32, i64 1, align 4"
    Assert.Equal(1, System.Text.RegularExpressions.Regex.Matches(renamed, System.Text.RegularExpressions.Regex.Escape expected).Count)
    let changed = renamed.Replace(expected, "alloca i64, i64 1, align 4")
    match Snapshot.verifyWritableBufferBitcode (assemble "wrong-counter-storage" changed) plan with
    | Error reason -> Assert.Contains("Writable linker input lost its distinct initialization index cell.", reason)
    | Ok _ -> failwith "Wrong physical counter allocation retained current selected carrier authority"

[<Fact>]
let ``finite writable artifact observes original allocation call and fresh byte read`` () =
    let _, _, _, observed = writableLowered.Value
    let probe = match observed.Caller with Snapshot.ProbeEvidence row -> row | _ -> failwith "Probe was classified as prefix"
    Assert.Equal(4L, observed.Capacity)
    Assert.Equal(3L, observed.Count)
    Assert.Equal(0L, probe.ReadIndex)
    Assert.Equal(102L, probe.ComparedByte)
    Assert.Equal("fixture.fill.borrow", observed.Hypothesis.Identity)
    Assert.Equal("1", observed.Hypothesis.Version)
    Assert.True(observed.NativeCall < probe.Read)
    Assert.True observed.ClosedPointers
    Assert.NotEmpty observed.CountCoverage
    Assert.NotEmpty observed.StorageCoverage

[<Fact>]
let ``finite writable result retains separate current claims and ordinary result branches`` () =
    let _, input = writableResultFixtureInput.Value
    let plan, _, _, observed = writableResultLowered.Value
    let result = observed.Result |> Option.get
    let probe = match observed.Caller with Snapshot.ProbeEvidence row -> row | _ -> failwith "Probe was classified as prefix"
    Assert.Equal(6, (Snapshot.writableBufferClaims plan).Count)
    Assert.Equal(2, result.Coverage.Length)
    Assert.Equal("fixture.fill.result", result.Hypothesis.Identity)
    Assert.NotEqual<string>(observed.Hypothesis.Identity, result.Hypothesis.Identity)
    Assert.Equal(32, result.LogicalBits)
    Assert.Equal(8, result.ObservedBits)
    Assert.True(observed.NativeCall < result.LogicalAdaptation)
    Assert.True(result.LogicalAdaptation < result.NegativeComparison)
    Assert.True(result.ZeroAdaptation.Value < result.ZeroComparison)
    Assert.True(result.ZeroBranch < probe.Read)
    Assert.True observed.ClosedPointers
    let receipt = BackEnd.LLVM.ArtifactProof.encodeWritableBufferEvidence observed
    let encoded = receipt |> J.field "Result"
    Assert.Equal(result.LogicalAdaptation, encoded |> J.field "LogicalAdaptation" |> J.asInt64 |> int)
    Assert.Equal(result.ZeroAdaptation.Value, encoded |> J.field "ZeroAdaptation" |> J.asInt64 |> int)
    Assert.Equal(result.NegativeBranch, encoded |> J.field "NegativeBranch" |> J.asInt64 |> int)
    Assert.Equal(result.ZeroBranch, encoded |> J.field "ZeroBranch" |> J.asInt64 |> int)
    Assert.Equal("fixture.fill.result", encoded |> J.field "Hypothesis" |> J.field "Identity" |> J.asText)
    Assert.Equal<string list>(result.Coverage, encoded |> J.field "Coverage" |> J.asArray |> List.map J.asText)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Fact>]
let ``finite POSIX writable artifact retains source ordinals scalar carrier and result claims`` () =
    let revision, input = posixWritableFixtureInput.Value
    let plan = Snapshot.prepareWritableBuffer input |> good |> Option.get
    let useRow = revision.Emission.Boundary.WritableBufferUses.Values |> Assert.Single
    let call = revision.Emission.Boundary.Calls[useRow.Call]
    Assert.Equal(1, useRow.Parameter)
    Assert.Equal(2, useRow.CountParameter)
    Assert.Equal(3, call.Arguments.Length)
    Assert.Equal(BoundaryScalar.Integer(32, true), call.Arguments[0].Abi)
    let claims = Snapshot.writableBufferClaims plan |> Map.toList |> List.map snd
    // Two allocation layout/capacity claims plus the four foreign claims.
    // The fd scalar uses its current ordinary owner; it adds no claim collector.
    Assert.Equal(2, claims |> List.filter (fun info -> match info.Body with ObligationBody.ContinuationLayout _ | ObligationBody.CapacityFits _ -> true | _ -> false) |> List.length)
    Assert.Equal(4, claims |> List.filter (fun info -> match info.Body with ObligationBody.IntegerRepresentationCoverage _ | ObligationBody.ForeignResultCoverage _ -> true | _ -> false) |> List.length)
    let account = revision.Emission.Numeric.ForeignResultUses |> Assert.Single
    Assert.Equal(ForeignResultBound.Argument useRow.CountParameter, account.Application.Hypothesis.Value.Upper)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Theory>]
[<InlineData(false, 0L)>]
[<InlineData(true, -1L)>]
let ``finite POSIX writable artifact observes complete native fd buffer count vector`` (negative, expected) =
    let _, _, _, observed =
        if negative then negativePosixWritableLowered.Value else posixWritableLowered.Value
    let fd = observed.Fd |> Option.get
    Assert.Equal(1, observed.BufferParameter)
    Assert.Equal(2, observed.CountParameter)
    Assert.Equal(0, fd.Ordinal)
    Assert.Equal(32, fd.AbiBits)
    Assert.Equal(expected, fd.Value)
    Assert.True observed.ClosedPointers
    Assert.Equal(2, observed.Result.Value.Coverage.Length)
    let encoded = BackEnd.LLVM.ArtifactProof.encodeWritableBufferEvidence observed
    Assert.Equal(1L, encoded |> J.field "BufferParameter" |> J.asInt64)
    Assert.Equal(2L, encoded |> J.field "CountParameter" |> J.asInt64)
    Assert.Equal(32L, encoded |> J.field "Fd" |> J.field "AbiBits" |> J.asInt64)
    Assert.Equal(expected, encoded |> J.field "Fd" |> J.field "Value" |> J.asInt64)

[<Theory>]
[<InlineData("(-1)", -1L)>]
[<InlineData("(-2147483648)", -2147483648L)>]
[<InlineData("2147483647", 2147483647L)>]
let ``finite POSIX writable artifact admits current signed32 singleton fd literals`` (literal, expected: int64) =
    let revision, input =
        if expected = -1L then negativePosixWritableFixtureInput.Value
        else writableFixtureInputFor true true literal
    let useRow = revision.Emission.Boundary.WritableBufferUses.Values |> Assert.Single
    let call = revision.Emission.Boundary.Calls[useRow.Call]
    let fd = call.Arguments[0]
    let account = revision.Emission.Numeric.Values[fd.Actual]
    Assert.Equal(ValueRange.Bounded(bigint expected, bigint expected), account.Range)
    Assert.Equal(BoundaryScalar.Integer(32, true), fd.Abi)
    let bits =
        match account.Slot with
        | SettledSlot.Integer(bits, _) -> bits
        | other -> failwithf "Source fd has no settled integer slot: %A" other
    match fd.Adaptation, Alex.Traversal.TransferTypes.meetFor revision call.Site fd.Actual with
    | None, None -> Assert.Equal(32, bits)
    | Some expectedMeet, Some(current, _) ->
        Assert.Equal(expectedMeet, current)
        Assert.Equal(call.Site, current.Consumer)
        Assert.Equal(fd.Actual, current.Operand)
        Assert.Equal(bits, current.From)
        Assert.Equal(32, current.To)
        Assert.Equal((if bits < 32 then MeetKind.ExtendSigned else MeetKind.Truncate), current.Adapt)
    | _ -> failwith "The source fd lost its exact current scalar adaptation"
    let plan = Snapshot.prepareWritableBuffer input |> good |> Option.get
    Assert.Equal(6, (Snapshot.writableBufferClaims plan).Count)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Theory>]
[<InlineData("non-singleton")>]
[<InlineData("below")>]
[<InlineData("above")>]
let ``finite POSIX writable artifact refuses fd domains outside a signed32 singleton`` defect =
    let revision, original = posixWritableFixtureInput.Value
    let useRow = revision.Emission.Boundary.WritableBufferUses.Values |> Assert.Single
    let call = revision.Emission.Boundary.Calls[useRow.Call]
    let fd = call.Arguments[0]
    let numeric = revision.Emission.Numeric
    let account = numeric.Values[fd.Actual]
    let range =
        match defect with
        | "non-singleton" -> ValueRange.Bounded(0I, 1I)
        | "below" ->
            let value = bigint Int32.MinValue - 1I
            ValueRange.Bounded(value, value)
        | "above" ->
            let value = bigint Int32.MaxValue + 1I
            ValueRange.Bounded(value, value)
        | other -> failwithf "Unknown fd source domain %s" other
    let values = numeric.Values.Add(fd.Actual, { account with Range = range })
    let changed = { revision with Emission = { revision.Emission with Numeric = { numeric with Values = values } } }
    let catalog = original.Catalog.Value
    let input = { original with Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness changed } }
    match Snapshot.prepareWritableBuffer input with
    | Error msg -> Assert.Contains("Writable fd requires a current singleton within its declared signed32 ABI.", msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

[<Fact>]
let ``finite POSIX writable artifact refuses changed typed negative fd literal`` () =
    let revision, original = negativePosixWritableFixtureInput.Value
    let useRow = revision.Emission.Boundary.WritableBufferUses.Values |> Assert.Single
    let call = revision.Emission.Boundary.Calls[useRow.Call]
    let fd = call.Arguments[0]
    Assert.Equal(ValueRange.Bounded(-1I, -1I), revision.Emission.Numeric.Values[fd.Actual].Range)
    let mutable reached = 0
    let input = altered original (function
        | MLIROp.ArithOp(ArithOp.ConstI(destination, value, nativeType)) when value = -1I ->
            reached <- reached + 1
            MLIROp.ArithOp(ArithOp.ConstI(destination, 0I, nativeType))
        | other -> other)
    // altered rewrites both the emitted module and its catalog definition.
    Assert.Equal(2, reached)
    match Snapshot.prepareWritableBuffer input with
    | Error msg -> Assert.Contains("Writable fd lost its exact source literal.", msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

[<Theory>]
[<InlineData("source-meet", "Writable fd adaptation differs from its original source account")>]
[<InlineData("wrong-upper", "Writable result differs from its exact current hypothesis, ordered actuals or claim roles")>]
let ``finite POSIX writable artifact refuses changed current scalar meet and count relation`` (defect, reason) =
    let revision, original = posixWritableFixtureInput.Value
    let useRow = revision.Emission.Boundary.WritableBufferUses.Values |> Assert.Single
    let call = revision.Emission.Boundary.Calls[useRow.Call]
    let fd = call.Arguments[0]
    let changed =
        if defect = "source-meet" then
            let expected = fd.Adaptation |> Option.get
            let meets = revision.Codata.Meets[call.Site]
            Assert.Contains(expected, meets)
            let altered = meets |> List.map (fun meet -> if meet = expected then { meet with From = meet.From + 1 } else meet)
            Assert.NotEqual<Meet list>(meets, altered)
            { revision with Codata = { revision.Codata with Meets = revision.Codata.Meets.Add(call.Site, altered) } }
        else
            let numeric = revision.Emission.Numeric
            let account = numeric.ForeignResultUses |> Assert.Single
            let hypothesis = account.Application.Hypothesis.Value
            Assert.Equal(ForeignResultBound.Argument useRow.CountParameter, hypothesis.Upper)
            let application = { account.Application with Hypothesis = Some { hypothesis with Upper = ForeignResultBound.Argument 0 } }
            let account = { account with Application = application }
            { revision with Emission = { revision.Emission with Numeric = { numeric with ForeignResultUses = [ account ] } } }
    let catalog = original.Catalog.Value
    // Exercise this reader directly: retain the typed operations while replacing
    // the current graph facts it must compare them against.
    let input = { original with Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness changed } }
    match Snapshot.prepareWritableBuffer input with
    | Error msg -> Assert.Contains(reason, msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

[<Theory>]
[<InlineData("fd-value", "ordered native argument vector or fd scalar")>]
[<InlineData("negative-fd-value", "ordered native argument vector or fd scalar")>]
[<InlineData("fd-type", "exact native byte-pointer/count/result signature")>]
[<InlineData("order", "exact native byte-pointer/count/result signature")>]
[<InlineData("missing", "exact native byte-pointer/count/result signature")>]
[<InlineData("extra", "exact native byte-pointer/count/result signature")>]
let ``finite POSIX writable artifact refuses changed native scalar type and ordered vector`` (defect, reason) =
    let negative = defect = "negative-fd-value"
    let plan, directory, original, _ =
        if negative then negativePosixWritableLowered.Value else posixWritableLowered.Value
    let regex expression = System.Text.RegularExpressions.Regex(expression)
    let value = if negative then "-1" else "0"
    let call = (regex (@"(?m)^  %\d+ = call i64 @fixture_fill\(i32 " + value + @", ptr (%\d+), i64 3\)")).Match(original)
    let declaration = "declare i64 @fixture_fill(i32, ptr, i64)"
    Assert.True(call.Success, "The actual finite fd profile must expose its checked native i32 literal operand.")
    Assert.Contains(declaration, original)
    let changed =
        match defect with
        | "fd-value" -> original.Replace(call.Value, call.Value.Replace("i32 0,", "i32 1,"))
        | "negative-fd-value" -> original.Replace(call.Value, call.Value.Replace("i32 -1,", "i32 0,"))
        | "fd-type" -> original.Replace("@fixture_fill(i32", "@fixture_fill(i64")
        | "order" ->
            original
                .Replace(call.Value, call.Value.Replace("i32 0, ptr " + call.Groups[1].Value, "ptr " + call.Groups[1].Value + ", i32 0"))
                .Replace(declaration, "declare i64 @fixture_fill(ptr, i32, i64)")
        | "missing" ->
            original.Replace(call.Value, call.Value.Replace("i32 0, ", ""))
                .Replace(declaration, "declare i64 @fixture_fill(ptr, i64)")
        | "extra" ->
            original.Replace(call.Value, call.Value.Replace("i64 3)", "i64 3, i32 0)"))
                .Replace(declaration, "declare i64 @fixture_fill(i32, ptr, i64, i32)")
        | other -> failwithf "Unknown POSIX writable observer control %s" other
    Assert.NotEqual<string>(original, changed)
    let changed = System.Text.RegularExpressions.Regex.Replace(changed, @"%(\d+)\b", "%fixture_$1")
    let changed = System.Text.RegularExpressions.Regex.Replace(changed, @"(?m)^(\d+):", "fixture_$1:")
    let path = Path.Combine(directory, "changed-" + defect + ".ll")
    let bitcode = Path.ChangeExtension(path, ".bc")
    File.WriteAllText(path, changed)
    run "opt" [ "-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; path; "-o"; bitcode ] |> ignore
    match Snapshot.verifyWritableBufferBitcode bitcode plan with
    | Error refusal -> Assert.Contains(reason, refusal)
    | Ok _ -> failwith "Changed actual POSIX writable vector retained its original source authority."

[<Theory>]
[<InlineData("missing")>]
[<InlineData("result-type")>]
let ``finite writable result refuses missing or changed typed native result`` defect =
    let _, original = writableResultFixtureInput.Value
    let mutable reached = false
    let rewriteOp = function
        | WritableBufferCall(site, arguments, Some result) ->
            reached <- true
            WritableBufferCall(site, arguments,
                if defect = "missing" then None else Some { result with Type = TInt(IntWidth 32) })
        | other -> other
    let rec rewriteTree operation =
        match operation with
        | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
            rewriteOp (MLIROp.FuncOp(FuncDef(name, parameters, results, List.map rewriteTree body, visibility)))
        | MLIROp.SCFOp(SCFOp.While(before, after)) ->
            rewriteOp (MLIROp.SCFOp(SCFOp.While(List.map rewriteTree before, List.map rewriteTree after)))
        | MLIROp.SCFOp(SCFOp.If(condition, yes, no, result)) ->
            rewriteOp (MLIROp.SCFOp(SCFOp.If(condition, List.map rewriteTree yes, Option.map (List.map rewriteTree) no, result)))
        | other -> rewriteOp other
    let catalogResult = tryAltered original rewriteOp
    Assert.True reached
    match catalogResult with
    | Error msg -> Assert.Contains("writable invocation inventory", msg)
    | Ok _ -> failwith "Expected WitnessArtifacts.createWithProof to refuse missing or changed typed native result"
    let catalog = original.Catalog.Value
    let bypassedUnits =
        catalog.Units |> List.map (fun unit ->
            { unit with
                Operations = List.map rewriteTree unit.Operations
                Definitions = unit.Definitions |> List.map (fun row -> { row with Operation = rewriteTree row.Operation }) })
    let bypassedInput =
        { original with
            Operations = List.map rewriteTree original.Operations
            Catalog = Some { catalog with Units = bypassedUnits } }
    match Snapshot.prepareWritableBuffer bypassedInput with
    | Error msg -> Assert.Contains("Writable result differs from its exact typed native result signature.", msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to refuse bypassed missing or changed typed native result"

[<Theory>]
[<InlineData("LogicalCoverage")>]
[<InlineData("AbiNarrowing")>]
let ``finite writable result refuses withdrawal of its exact current result proof`` role =
    let revision, original = writableResultFixtureInput.Value
    let account = revision.Emission.Numeric.ForeignResultUses |> Assert.Single
    let citizen = account.Claims |> List.find (fun (actual, _) -> string actual = role) |> snd
    let info = revision.CurrentClaims[citizen]
    let catalog = original.Catalog.Value
    let proof = catalog.Proof.Value
    let changed = { proof with Obligations = proof.Obligations |> List.filter (fun held -> held <> info) }
    Assert.Equal(proof.Obligations.Length - 1, changed.Obligations.Length)
    let input = { original with Catalog = Some { catalog with Proof = Some changed } }
    match Snapshot.prepareWritableBuffer input with
    | Error msg -> Assert.Contains("Writable result coverage is absent or stale", msg)
    | Ok _ -> failwith "Expected prepareWritableBuffer to fail"

[<Theory>]
[<InlineData("count", "requested native count")>]
[<InlineData("pointer", "actual allocation or descriptor offset")>]
[<InlineData("zero", "exact zero fill")>]
[<InlineData("read-order", "fresh byte read is not after the completed native call")>]
[<InlineData("comparison", "exact observed source byte")>]
[<InlineData("extra-memory", "original fresh byte read")>]
[<InlineData("loop-bypass", "initialization exit bypasses its complete loop")>]
[<InlineData("result-logical", "raw-to-logical adaptation")>]
[<InlineData("result-raw-consumer", "raw result escaped its exact source-selected adaptation inventory")>]
[<InlineData("result-zero-adaptation", "zero-arm adaptation or comparison")>]
[<InlineData("result-negative", "negative comparison")>]
[<InlineData("result-zero", "zero-arm adaptation or comparison")>]
[<InlineData("result-positive-read", "confined to the original positive result arm")>]
[<InlineData("result-error-code", "negative/remaining alternatives")>]
[<InlineData("result-eof-code", "zero/positive alternatives")>]
[<InlineData("result-positive-code", "observed-byte success/failure alternatives")>]
[<InlineData("result-return", "return its original observed-byte branch")>]
[<InlineData("result-extra-memory", "original fresh byte read")>]
let ``finite writable artifact refuses changed actual byte storage call and read`` (defect: string, reason) =
    let plan, directory, original, _ =
        if defect.StartsWith("result-", StringComparison.Ordinal) then writableResultLowered.Value
        else writableLowered.Value

    let regex pattern =
        System.Text.RegularExpressions.Regex(pattern)

    let allocation =
        (regex @"(%\d+) = alloca i8, i64 4, align 1").Match(original).Groups[1].Value

    let cell =
        (regex @"(%\d+) = alloca i8, i64 1, align 1").Match(original).Groups[1].Value

    let fillAddress =
        (regex (
            @"(%\d+) = getelementptr inbounds(?: nuw)? i8, ptr "
            + System.Text.RegularExpressions.Regex.Escape allocation
            + @", i64 %\d+"
        ))
            .Match(original)
            .Groups[1].Value

    let call = (regex @"(?m)^  (?:%\d+ = )?call (?:void|i64) @fixture_fill\([^\r\n]*\)").Match(original)

    let fresh =
        (regex (
            @"(?m)^  (%\d+) = load i8, ptr "
            + System.Text.RegularExpressions.Regex.Escape allocation
            + @", align 1"
        ))
            .Match(original)

    Assert.NotEmpty allocation
    Assert.NotEmpty cell
    Assert.NotEmpty fillAddress
    Assert.True call.Success
    Assert.True fresh.Success

    // Both zero-arm controls must mutate the same result-derived value and its
    // controlling branch; an unrelated byte comparison is not this evidence.
    let rewriteResultZeroArm changeComparison =
        let resultCall = (regex @"(%\d+) = call i64 @fixture_fill\b").Match(call.Value)
        Assert.True resultCall.Success
        let raw = resultCall.Groups[1].Value
        let pattern =
            @"(?m)^  (?<adapted>%\d+) = trunc i64 "
            + System.Text.RegularExpressions.Regex.Escape raw
            + @" to i8\r?\n  (?<comparison>%\d+) = icmp eq i8 \k<adapted>, 0\r?\n  br i1 \k<comparison>, label %\d+, label %\d+"
        let arm = (regex pattern).Matches(original) |> Seq.cast<System.Text.RegularExpressions.Match> |> Assert.Single
        let before, after =
            if changeComparison then
                let adapted = arm.Groups["adapted"].Value
                "icmp eq i8 " + adapted + ", 0", "icmp ne i8 " + adapted + ", 0"
            else
                "trunc i64 " + raw + " to i8", "trunc i64 0 to i8"
        let changedArm = arm.Value.Replace(before, after)
        Assert.NotEqual<string>(arm.Value, changedArm)
        original.Remove(arm.Index, arm.Length).Insert(arm.Index, changedArm)

    let changed =
        match defect with
        | "count" -> original.Replace(call.Value, call.Value.Replace("i64 3)", "i64 2)"))
        | "pointer" -> original.Replace("ptrtoint ptr " + allocation + " to i64", "ptrtoint ptr " + cell + " to i64")
        | "zero" -> original.Replace("store i8 0, ptr " + fillAddress, "store i8 1, ptr " + fillAddress)
        | "read-order" -> original.Remove(call.Index, call.Length).Replace(fresh.Value, fresh.Value + "\n" + call.Value)
        | "comparison" -> (regex @"icmp eq i8 (%\d+), 102").Replace(original, "icmp eq i8 $1, 101", 1)
        | "extra-memory" ->
            original.Replace(fresh.Value, fresh.Value + "\n  %extra_read = load i8, ptr " + allocation + ", align 1")
        | "result-raw-consumer" ->
            let raw = (regex @"(%\d+) = call i64 @fixture_fill").Match(original).Groups[1].Value
            Assert.NotEmpty raw
            original.Replace(call.Value, call.Value + "\n  %extra_result = icmp eq i64 " + raw + ", 0")
        | "result-logical" -> (regex @"trunc i64 (%\d+) to i32").Replace(original, "trunc i64 0 to i32", 1)
        | "result-zero-adaptation" -> rewriteResultZeroArm false
        | "result-negative" -> (regex @"icmp slt i32").Replace(original, "icmp sgt i32", 1)
        | "result-zero" -> rewriteResultZeroArm true
        | "result-positive-read" ->
            (regex @"(icmp eq i8 %\d+, 0\r?\n  br i1 %\d+, label %)(\d+)(, label %)(\d+)")
                .Replace(original, "$1$4$3$2", 1)
        | "result-error-code" -> original.Replace("[ 11,", "[ 10,")
        | "result-eof-code" -> original.Replace("[ 12,", "[ 10,")
        | "result-positive-code" -> original.Replace("[ 13,", "[ 10,")
        | "result-return" -> (regex @"ret i8 %\d+").Replace(original, "ret i8 0", 1)
        | "result-extra-memory" -> original.Replace(fresh.Value, fresh.Value + "\n  %extra_read = load i8, ptr " + allocation + ", align 1")
        | "loop-bypass" ->
            let loop =
                (regex @"icmp ult i8 %\d+, 4\r?\n  br i1 %\d+, label %(\d+), label %(\d+)").Match(original)

            let initial =
                (regex @"(?m)^  br label %(\d+)")
                    .Match(
                        original,
                        original.IndexOf("define i8 @WritableBoundaryFixture.main", StringComparison.Ordinal)
                    )

            Assert.True loop.Success
            Assert.True initial.Success

            original
                .Remove(initial.Index, initial.Length)
                .Insert(
                    initial.Index,
                    "  br i1 false, label %"
                    + initial.Groups[1].Value
                    + ", label %"
                    + loop.Groups[2].Value
                )
        | other -> failwithf "Unknown writable observer control %s" other

    Assert.NotEqual<string>(original, changed)
    // Named locals preserve well-typed LLVM when a side-effecting call moves.
    let changed =
        System.Text.RegularExpressions.Regex.Replace(changed, @"%(\d+)\b", "%fixture_$1")

    let changed =
        System.Text.RegularExpressions.Regex.Replace(changed, @"(?m)^(\d+):", "fixture_$1:")

    let path = Path.Combine(directory, "changed-" + defect + ".ll")
    let bitcode = Path.ChangeExtension(path, ".bc")
    File.WriteAllText(path, changed)

    run
        "opt"
        [
            "-mtriple=x86_64-unknown-linux-gnu"
            "-passes=no-op-module"
            path
            "-o"
            bitcode
        ]
    |> ignore

    match Snapshot.verifyWritableBufferBitcode bitcode plan with
    | Error refusal -> Assert.Contains(reason, refusal)
    | Ok _ -> failwith "Changed actual writable linker input retained the original source authority."

[<Theory>]
[<InlineData("bool")>]
[<InlineData("changed-seed")>]
let ``additional settled scalar copies keep distinct instances and source constants`` kind =
    let directory = Path.Combine(Fixtures.scratchRoot, "composer-environment-scalar-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let source =
            if kind = "bool" then """module ProgramClosures
let make (offset: bool) (unused: bool) =
    Console.writeln "formed"
    fun (value: bool) -> if offset then value else false
let first = make true (Console.writeln "FAIL unused argument"; false)
let second = make false false
let alias = first
let unused = make false false
[<EntryPoint>]
let main _ =
    Console.writeln "start"
    if first true then Console.writeln "first" else Console.writeln "FAIL first"
    if second true then Console.writeln "FAIL second" else Console.writeln "second"
    if alias true then Console.writeln "alias" else Console.writeln "FAIL alias"
    if first false then Console.writeln "FAIL shared" else Console.writeln "shared"
    0
"""
            else
                File.ReadAllText(Path.Combine(Path.GetDirectoryName projectPath, "ProgramClosures.clef"))
                    .Replace("make 3<m>", "make 8<m>")
                    .Replace("first 1<m> = 4<m>", "first 1<m> = 9<m>")
                    .Replace("alias 3<m> = 6<m>", "alias 3<m> = 11<m>")
                    .Replace("first 5<m> = 8<m>", "first 5<m> = 13<m>")
        let project = Path.Combine(directory, "ProgramClosures.fidproj")
        File.WriteAllText(project, Fixtures.rewritePlatformProject (File.ReadAllText projectPath))
        File.WriteAllText(Path.Combine(directory, "ProgramClosures.clef"), source)
        let graph, input = witnessed project
        BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
        let plan = BackEnd.LLVM.EnvironmentArtifacts.prepare input |> good |> Option.get
        if kind = "bool" then
            let slot = (BackEnd.LLVM.EnvironmentArtifacts.layout plan).Slots |> Assert.Single
            Assert.Equal(CaptureSlotKind.Scalar SettledSlot.Bool, slot.Holds)
            Assert.Equal(Some 1, slot.Field.Size)
            Assert.True(BackEnd.LLVM.EnvironmentArtifacts.calls plan |> List.forall (fun call -> call.Bits = 1))
        else
            let _, original, _, evidence = linked.Value
            let previous = BackEnd.LLVM.EnvironmentArtifacts.prepare original |> good |> Option.get
            Assert.Equal<NodeId list>(BackEnd.LLVM.EnvironmentArtifacts.objects previous |> List.map _.Allocation,
                                      BackEnd.LLVM.EnvironmentArtifacts.objects plan |> List.map _.Allocation)
            match BackEnd.LLVM.EnvironmentArtifacts.verifyBitcode (Path.Combine(evidence, "link-input.bc")) plan with
            | Error reason -> Assert.Contains("scalar actual", reason)
            | Ok _ -> failwith "The previous captured scalar retained authority after the source seed changed"
        let program, evidence = compile input directory
        Assert.Equal("formed\nformed\nformed\nstart\nfirst\nsecond\nalias\nshared\n", run program [])
        let receipt = J.parse(File.ReadAllText(Path.Combine(evidence, "artifact-receipt.json")))
        let objects = (receipt |> J.field "WritableEnvironments" |> J.asArray) |> Seq.toList
        Assert.Equal(3, objects.Length)
        Assert.Equal(3, objects |> List.map (fun object -> (object |> J.field "Address" |> J.asInt64)) |> List.distinct |> List.length)
    finally Directory.Delete(directory, true)

// Farscape #109: a program-long mutable callable cell is admitted by its own
// correspondence, keyed to its inventory entry, not by the closed scalar-copy
// environment profile. The positive control is the committed native fixture.
module CallableCellCorrespondence =
    let private functionSnapshotsPath =
        Path.GetFullPath(Path.Combine(suiteDirectory, "../NativeCallbacks/FunctionSnapshots.fidproj"))

    let private snapshots = lazy (witnessed functionSnapshotsPath)

    let private withRevision (input: BackEndInput) revision =
        { input with Catalog = input.Catalog |> Option.map (fun catalog -> { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness revision }) }

    let private refusal (action: unit -> Result<'a, string>) =
        match action () with
        | Error msg -> msg
        | Ok _ -> failwith "Expected refusal"

    let private cell () =
        let revision, input = snapshots.Force()
        let plan = Snapshot.prepareCallableCells input |> good |> List.exactlyOne
        revision, input, plan

    let private stackCell () =
        let directory = Path.Combine(Fixtures.scratchRoot, "callable-stack-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory directory |> ignore
        try
            let source = File.ReadAllText(Path.ChangeExtension(functionSnapshotsPath, ".clef"))
            let source = source.Replace("    if invoke saved 7 3 = 10", "    let mutable selectedBoolean = fun () -> false\n    let savedBoolean = selectedBoolean\n    selectedBoolean <- fun () -> true\n    if savedBoolean () = false && selectedBoolean () = true && invoke saved 7 3 = 10")
            File.WriteAllText(Path.Combine(directory, "FunctionSnapshots.clef"), source)
            let project = Path.Combine(directory, "FunctionSnapshots.fidproj")
            let platform = Path.GetFullPath(Path.Combine(Path.GetDirectoryName(functionSnapshotsPath), "../../../Fidelity.Platform/Environments/Linux/x86_64/Fidelity.Platform.CompilerSurface.fidproj"))
            let projectText = File.ReadAllText(functionSnapshotsPath).Replace("../../../Fidelity.Platform/Environments/Linux/x86_64/Fidelity.Platform.CompilerSurface.fidproj", platform)
            File.WriteAllText(project, projectText |> Fixtures.rewritePlatformProject)
            let revision, input = witnessed project
            let binding, storage =
                revision.Emission.Callable.MutableStorage |> Map.toList
                |> List.find (fun (binding, _) -> revision.Codata.Escapes.TryFind binding = Some EscapeKind.StackScoped)
            revision, input, binding, storage
        finally Directory.Delete(directory, true)

    [<Fact>]
    let ``stack callable cell operations enter artifact proof`` () =
        let _, input, binding, storage = stackCell ()
        let value = Alex.Traversal.Values.value
        let cellType = TMemRefStatic(1, TIndex)
        let cell = value binding 0
        let memory = Snapshot.prepareStackCallableCellMemory input |> good
        Assert.Contains(MemRefOp.Alloca(cell, cellType, None), memory)
        let store site = MemRefOp.Store(value site 3, cell, [value site 2], TIndex, cellType)
        Assert.Contains(store binding, memory)
        Assert.NotEmpty storage.Writes
        for write in storage.Writes do Assert.Contains(store write.Site, memory)
        Assert.NotEmpty storage.Reads
        for read in storage.Reads do Assert.Contains(MemRefOp.Load(value read 1, cell, [value read 0], TIndex, cellType), memory)
        BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

    [<Fact>]
    let ``stack callable cell refuses a different write alternative`` () =
        let revision, input, binding, storage = stackCell ()
        let write = storage.Writes |> List.head
        let altered = { write with Alternative = storage.Alternatives.Length }
        let changedStorage = { storage with Writes = altered :: List.tail storage.Writes }
        let callable = revision.Emission.Callable
        let changed = { revision with Emission = { revision.Emission with Callable = { callable with MutableStorage = callable.MutableStorage.Add(binding, changedStorage) } } }
        Assert.Equal("Callable cell artifact correspondence: A cell write stores a discriminator other than its published alternative.",
                     refusal (fun () -> Snapshot.prepareStackCallableCellMemory (withRevision input changed)))

    [<Fact>]
    let ``stack callable cell refuses a read before its initializer`` () =
        let _, input, binding, storage = stackCell ()
        let value = Alex.Traversal.Values.value
        let cellType = TMemRefStatic(1, TIndex)
        let cell = value binding 0
        let initOp = MLIROp.MemRefOp(MemRefOp.Store(value binding 3, cell, [value binding 2], TIndex, cellType))
        let readSite = storage.Reads |> Set.minElement
        let readOp = MLIROp.MemRefOp(MemRefOp.Load(value readSite 1, cell, [value readSite 0], TIndex, cellType))
        let rec moveBeforeInit operations =
            let mapped = List.map rewriteOp operations
            if List.contains initOp mapped && List.contains readOp mapped then
                mapped |> List.collect (fun op ->
                    if op = readOp then []
                    elif op = initOp then [readOp; initOp]
                    else [op])
            else mapped
        and rewriteOp = function
            | MLIROp.FuncOp(FuncDef(name, ps, rs, body, vis)) -> MLIROp.FuncOp(FuncDef(name, ps, rs, moveBeforeInit body, vis))
            | MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body, vis)) -> MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, moveBeforeInit body, vis))
            | MLIROp.SCFOp(SCFOp.If(c, yes, no, r)) -> MLIROp.SCFOp(SCFOp.If(c, moveBeforeInit yes, Option.map moveBeforeInit no, r))
            | MLIROp.SCFOp(SCFOp.IndexSwitch(s, cases, d, r)) -> MLIROp.SCFOp(SCFOp.IndexSwitch(s, List.map (fun (k, b) -> k, moveBeforeInit b) cases, moveBeforeInit d, r))
            | MLIROp.SCFOp(SCFOp.While(c, b)) -> MLIROp.SCFOp(SCFOp.While(moveBeforeInit c, moveBeforeInit b))
            | MLIROp.SCFOp(SCFOp.For(i, l, u, s, b)) -> MLIROp.SCFOp(SCFOp.For(i, l, u, s, moveBeforeInit b))
            | other -> other
        let reordered = { input with Operations = List.map rewriteOp input.Operations }
        Assert.Equal("Callable cell artifact correspondence: A stack cell read precedes or is unreachable from its initializer.",
                     refusal (fun () -> Snapshot.prepareStackCallableCellMemory reordered))

    [<Fact>]
    let ``stack callable cell refuses a write before its initializer`` () =
        let _, input, binding, storage = stackCell ()
        let value = Alex.Traversal.Values.value
        let cellType = TMemRefStatic(1, TIndex)
        let cell = value binding 0
        let initOp = MLIROp.MemRefOp(MemRefOp.Store(value binding 3, cell, [value binding 2], TIndex, cellType))
        let write = storage.Writes |> List.head
        let writeOp = MLIROp.MemRefOp(MemRefOp.Store(value write.Site 3, cell, [value write.Site 2], TIndex, cellType))
        let rec moveBeforeInit operations =
            let mapped = List.map rewriteOp operations
            if List.contains initOp mapped && List.contains writeOp mapped then
                mapped |> List.collect (fun op ->
                    if op = writeOp then []
                    elif op = initOp then [writeOp; initOp]
                    else [op])
            else mapped
        and rewriteOp = function
            | MLIROp.FuncOp(FuncDef(name, ps, rs, body, vis)) -> MLIROp.FuncOp(FuncDef(name, ps, rs, moveBeforeInit body, vis))
            | MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body, vis)) -> MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, moveBeforeInit body, vis))
            | MLIROp.SCFOp(SCFOp.If(c, yes, no, r)) -> MLIROp.SCFOp(SCFOp.If(c, moveBeforeInit yes, Option.map moveBeforeInit no, r))
            | MLIROp.SCFOp(SCFOp.IndexSwitch(s, cases, d, r)) -> MLIROp.SCFOp(SCFOp.IndexSwitch(s, List.map (fun (k, b) -> k, moveBeforeInit b) cases, moveBeforeInit d, r))
            | MLIROp.SCFOp(SCFOp.While(c, b)) -> MLIROp.SCFOp(SCFOp.While(moveBeforeInit c, moveBeforeInit b))
            | MLIROp.SCFOp(SCFOp.For(i, l, u, s, b)) -> MLIROp.SCFOp(SCFOp.For(i, l, u, s, moveBeforeInit b))
            | other -> other
        let reordered = { input with Operations = List.map rewriteOp input.Operations }
        Assert.Equal("Callable cell artifact correspondence: A stack cell write precedes or is unreachable from its initializer.",
                     refusal (fun () -> Snapshot.prepareStackCallableCellMemory reordered))

    [<Fact>]
    let ``stack callable cell refuses conditional initialization that does not dominate subsequent access`` () =
        let _, input, binding, _ = stackCell ()
        let value = Alex.Traversal.Values.value
        let cellType = TMemRefStatic(1, TIndex)
        let cell = value binding 0
        let initOp = MLIROp.MemRefOp(MemRefOp.Store(value binding 3, cell, [value binding 2], TIndex, cellType))
        let rec wrapInit operations =
            operations |> List.map (fun op ->
                if op = initOp then MLIROp.SCFOp(SCFOp.If(value binding 3, [initOp], None, None))
                else rewriteOp op)
        and rewriteOp = function
            | MLIROp.FuncOp(FuncDef(name, ps, rs, body, vis)) -> MLIROp.FuncOp(FuncDef(name, ps, rs, wrapInit body, vis))
            | MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body, vis)) -> MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, wrapInit body, vis))
            | MLIROp.SCFOp(SCFOp.If(c, yes, no, r)) -> MLIROp.SCFOp(SCFOp.If(c, wrapInit yes, Option.map wrapInit no, r))
            | MLIROp.SCFOp(SCFOp.IndexSwitch(s, cases, d, r)) -> MLIROp.SCFOp(SCFOp.IndexSwitch(s, List.map (fun (k, b) -> k, wrapInit b) cases, wrapInit d, r))
            | MLIROp.SCFOp(SCFOp.While(c, b)) -> MLIROp.SCFOp(SCFOp.While(wrapInit c, wrapInit b))
            | MLIROp.SCFOp(SCFOp.For(i, l, u, s, b)) -> MLIROp.SCFOp(SCFOp.For(i, l, u, s, wrapInit b))
            | other -> other
        let wrapped = { input with Operations = List.map rewriteOp input.Operations }
        Assert.Equal("Callable cell artifact correspondence: A stack cell write precedes or is unreachable from its initializer.",
                     refusal (fun () -> Snapshot.prepareStackCallableCellMemory wrapped))

    [<Fact>]
    let ``stack callable cell refuses conditional initialization that does not dominate subsequent read`` () =
        let _, input, binding, storage = stackCell ()
        let value = Alex.Traversal.Values.value
        let cellType = TMemRefStatic(1, TIndex)
        let cell = value binding 0
        let initOp = MLIROp.MemRefOp(MemRefOp.Store(value binding 3, cell, [value binding 2], TIndex, cellType))
        let writeOps =
            storage.Writes
            |> List.map (fun write -> MLIROp.MemRefOp(MemRefOp.Store(value write.Site 3, cell, [value write.Site 2], TIndex, cellType)))
            |> Set.ofList
        let rec wrapInitAndWrites operations =
            let mapped = List.map rewriteOp operations
            if List.contains initOp mapped then
                let branchOps = initOp :: (mapped |> List.filter writeOps.Contains)
                mapped |> List.collect (fun op ->
                    if op = initOp then [MLIROp.SCFOp(SCFOp.If(value binding 3, branchOps, None, None))]
                    elif writeOps.Contains op then []
                    else [op])
            else mapped
        and rewriteOp = function
            | MLIROp.FuncOp(FuncDef(name, ps, rs, body, vis)) -> MLIROp.FuncOp(FuncDef(name, ps, rs, wrapInitAndWrites body, vis))
            | MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body, vis)) -> MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, wrapInitAndWrites body, vis))
            | MLIROp.SCFOp(SCFOp.If(c, yes, no, r)) -> MLIROp.SCFOp(SCFOp.If(c, wrapInitAndWrites yes, Option.map wrapInitAndWrites no, r))
            | MLIROp.SCFOp(SCFOp.IndexSwitch(s, cases, d, r)) -> MLIROp.SCFOp(SCFOp.IndexSwitch(s, List.map (fun (k, b) -> k, wrapInitAndWrites b) cases, wrapInitAndWrites d, r))
            | MLIROp.SCFOp(SCFOp.While(c, b)) -> MLIROp.SCFOp(SCFOp.While(wrapInitAndWrites c, wrapInitAndWrites b))
            | MLIROp.SCFOp(SCFOp.For(i, l, u, s, b)) -> MLIROp.SCFOp(SCFOp.For(i, l, u, s, wrapInitAndWrites b))
            | other -> other
        let wrapped = { input with Operations = List.map rewriteOp input.Operations }
        Assert.Equal("Callable cell artifact correspondence: A stack cell read precedes or is unreachable from its initializer.",
                     refusal (fun () -> Snapshot.prepareStackCallableCellMemory wrapped))

    [<Fact>]
    let ``program callable cell is admitted by its own storage correspondence`` () =
        let revision, input, plan = cell ()
        let storage = revision.Emission.Callable.MutableStorage[plan.Binding]
        Assert.Equal(Snapshot.callableCellSymbol plan.Binding, plan.Symbol)
        Assert.Equal(Snapshot.ProgramCallableCell, Snapshot.writableOwner revision plan.Entry)
        Assert.Equal(2 * (1 + storage.Writes.Length + storage.Reads.Count), plan.Memory.Length)
        Assert.True((Snapshot.prepare input |> good).IsNone, "The closed scalar-copy environment correspondence must not claim a callable cell.")
        BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

    [<Fact>]
    let ``program callable cell refuses without its program-long residence`` () =
        let revision, input, plan = cell ()
        let changed = { revision with Codata = { revision.Codata with Escapes = revision.Codata.Escapes.Add(plan.Binding, EscapeKind.StackScoped) } }
        Assert.Equal("Callable cell artifact correspondence: The cell lacks its published program-long residence.",
                     refusal (fun () -> Snapshot.prepareCallableCells (withRevision input changed)))

    [<Fact>]
    let ``program callable cell refuses without its exact startup initializer`` () =
        let revision, input, plan = cell ()
        let storage = revision.Emission.Storage
        let startup = storage.Startup.Value
        let changed =
            { revision with
                Emission =
                    { revision.Emission with
                        Storage = { storage with Startup = Some { startup with Initializers = startup.Initializers |> List.filter (fun row -> row.Binding <> plan.Binding) } } } }
        Assert.Equal("Callable cell artifact correspondence: The cell has no exact startup initializer.",
                     refusal (fun () -> Snapshot.prepareCallableCells (withRevision input changed)))

    [<Fact>]
    let ``program callable cell refuses a write of another alternative`` () =
        let revision, input, plan = cell ()
        let write = revision.Emission.Callable.MutableStorage[plan.Binding].Writes |> List.head
        let tag = Alex.Traversal.Values.value write.Site 3
        let rec swap operation =
            match operation with
            | MLIROp.IndexOp(IndexOp.IndexConst(ssa, value)) when ssa = tag -> MLIROp.IndexOp(IndexOp.IndexConst(ssa, value + 1L))
            | MLIROp.FuncOp(FuncDef(symbol, parameters, results, body, visibility)) -> MLIROp.FuncOp(FuncDef(symbol, parameters, results, List.map swapNested body, visibility))
            | other -> other
        and swapNested operation = swap operation
        let changed = { input with Operations = input.Operations |> List.map swap }
        Assert.Equal("Callable cell artifact correspondence: A cell write stores a discriminator other than its published alternative.",
                     refusal (fun () -> Snapshot.prepareCallableCells changed))

    [<Fact>]
    let ``program callable cell refuses an order account that omits a published use`` () =
        // A consistently reconstructed account: the omitted read's use and phase rows, its
        // constraint nodes and its phase in the proof formula are all withdrawn together,
        // so only the exact-use correspondence can notice the omission.
        let revision, input, plan = cell ()
        let storage = revision.Emission.Callable.MutableStorage[plan.Binding]
        let order = revision.Emission.Storage.ProgramInitializationOrders[plan.Binding]
        let omitted = storage.Reads |> Set.minElement
        let participants =
            order.Participants |> List.filter (fun p ->
                not ((p.Role = ParticipantRole.InitializationUse || p.Role = ParticipantRole.InitializationPhase) && p.Group = omitted))
        let proof = revision.CurrentClaims[order.Claim]
        let phases = participants |> List.filter (fun p -> p.Role = ParticipantRole.InitializationPhase) |> List.map (fun p -> p.Ordinal)
        let reduced =
            match proof.Body with
            | ObligationBody.ProgramInitializationOrder(initializer, count, _) -> { proof with Body = ObligationBody.ProgramInitializationOrder(initializer, count, phases) }
            | _ -> failwith "The cell's order claim is not an initialization-order formula."
        let changed =
            { revision with
                CurrentClaims = revision.CurrentClaims.Add(order.Claim, reduced)
                Obligations = revision.Obligations |> List.map (fun info -> if info = proof then reduced else info)
                ObligationSources = revision.ObligationSources.Add(order.Claim, [participants |> List.map (fun p -> p.Node)])
                Emission =
                    { revision.Emission with
                        Storage =
                            { revision.Emission.Storage with
                                ProgramInitializationOrders = revision.Emission.Storage.ProgramInitializationOrders.Add(plan.Binding, { order with Participants = participants }) } } }
        Assert.Equal("Callable cell artifact correspondence: The cell's order account does not name exactly its published reads and write destinations.",
                     refusal (fun () -> Snapshot.prepareCallableCells (withRevision input changed)))

    [<Fact>]
    let ``writable storage outside every correspondence stays unclaimed`` () =
        let revision, _, plan = cell ()
        let scalar = { plan.Entry with Shape = ProgramStorageShape.Scalar SettledSlot.Bool }
        Assert.Equal(Snapshot.Unclaimed, Snapshot.writableOwner revision scalar)

    // Alex witness of the program-long cell (Farscape #109, step 3 controls): the
    // published rows produce the global, the startup write, every write and every read.
    [<Fact>]
    let ``program callable cell is witnessed as a global with its startup write, writes and reads`` () =
        let revision, input, plan = cell ()
        let storage = revision.Emission.Callable.MutableStorage[plan.Binding]
        let cellType = TMemRefStatic(1, TIndex)
        let value = Alex.Traversal.Values.value
        let all = input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
        let count operation = all |> List.filter ((=) operation) |> List.length
        Assert.Equal(1, all |> List.filter (function
                            | MLIROp.GlobalMemref(name, ty, Some authority) -> name = plan.Symbol && ty = cellType && authority = plan.Entry
                            | _ -> false) |> List.length)
        Assert.Equal(ProgramStorageShape.CallableCell None, plan.Entry.Shape)
        let written (cellRef: SSA) (constants: NodeId) (write: MutableCallableWrite) =
            Assert.Equal(1, count (MLIROp.MemRefOp(MemRefOp.GetGlobal(cellRef, plan.Symbol, cellType))))
            Assert.Equal(1, count (MLIROp.IndexOp(IndexOp.IndexConst(value constants 3, int64 write.Alternative))))
            Assert.Equal(1, count (MLIROp.MemRefOp(MemRefOp.Store(value constants 3, cellRef, [value constants 2], TIndex, cellType))))
        written (value plan.Binding 0) plan.Binding storage.Initializer
        for write in storage.Writes do written (value write.Site 5) write.Site write
        Assert.NotEmpty storage.Reads
        for read in storage.Reads do
            Assert.Equal(1, count (MLIROp.MemRefOp(MemRefOp.GetGlobal(value read 5, plan.Symbol, cellType))))
            Assert.Equal(1, count (MLIROp.MemRefOp(MemRefOp.Load(value read 1, value read 5, [value read 0], TIndex, cellType))))

    [<Fact>]
    let ``program callable cell without its published residence is refused before any witness`` () =
        let revision, _, plan = cell ()
        let changed = { revision with Codata = { revision.Codata with Escapes = revision.Codata.Escapes.Remove plan.Binding } }
        let refused =
            match Core.ProofDispatch.dischargeSource changed None with
            | Error reason -> reason
            | Ok source ->
                match Fixtures.witness changed Core.Types.Dialects.CPU None Set.empty (Some source) with
                | Error reason -> reason
                | Ok _ -> "witnessed"
        // PSG integrity owns this refusal: a CallableCell entry requires its binding's
        // program-long lifetime, so Alex never receives the revision.
        Assert.StartsWith("The revision is not well formed.", refused)
        Assert.Contains("The callable cell lacks exactly one published Codata.MutableCallableStorage row for its binding with the same source type and environment bytes, or a program-long lifetime.", refused)

    [<Fact>]
    let ``lowered intermediate directories retain paired source premise and refutation receipts under one invocation`` () =
        let _, _, staticSnapDir, _, _ = snapshotLowered.Value
        let _, _, dynSnapDir, _, _ = dynamicSnapshotLowered.Value
        let _, _, dynHighSnapDir, _, _ = dynamicHighSnapshotLowered.Value
        let _, writableDir, _, _ = writableLowered.Value
        let _, writableResultDir, _, _ = writableResultLowered.Value
        let _, posixWritableDir, _, _ = posixWritableLowered.Value
        let _, negPosixWritableDir, _, _ = negativePosixWritableLowered.Value
        let _, singletonWritableDir, _, _ = singletonWritableLowered.Value
        let _, prefix1Dir, _, _ = writablePrefixLowered[1].Value
        let _, prefix3Dir, _, _ = writablePrefixLowered[3].Value
        let _, prefix1024Dir, _, _ = writablePrefixLowered[1024].Value
        let _, checkedTextDir, _, _ = writableCheckedTextLowered.Value

        let fixtures =
            [
                "snapshot-static", snapshotInput.Value, staticSnapDir, 0, 0
                "snapshot-dynamic-2-3", dynamicSnapshotInput.Value, dynSnapDir, 1, 2
                "snapshot-dynamic-128-200", dynamicHighSnapshotInput.Value, dynHighSnapDir, 1, 2
                "writable-void", snd writableFixtureInput.Value, writableDir, 0, 0
                "writable-result", snd writableResultFixtureInput.Value, writableResultDir, 2, 16
                "posix-writable", snd posixWritableFixtureInput.Value, posixWritableDir, 2, 16
                "negative-posix-writable", snd negativePosixWritableFixtureInput.Value, negPosixWritableDir, 2, 16
                "singleton-writable", snd singletonWritableFixture.Value, singletonWritableDir, 2, 16
                "writable-prefix-1", snd writablePrefixFixtures[1].Value, prefix1Dir, 2, 16
                "writable-prefix-3", snd writablePrefixFixtures[3].Value, prefix3Dir, 2, 16
                "writable-prefix-1024", snd writablePrefixFixtures[1024].Value, prefix1024Dir, 2, 16
                "writable-checked-text", snd writableCheckedTextFixtureInput.Value, checkedTextDir, 2, 16
            ]

        for name, input, directory, expectedConditional, expectedNonVacuity in fixtures do
            let catalog = input.Catalog.Value
            let proof = catalog.Proof.Value
            let source = proof.Source.Value
            let invocation = source.Evidence.Invocation
            let invocationText = invocation.ToString()
            Core.ProofDispatch.validateSourceArtifacts source (Some directory) |> good
            let conditional = Core.WitnessArtifacts.conditionalPremises source.Obligations |> good
            let nonVacuity = Core.WitnessArtifacts.conditionalNonVacuity source.Obligations |> good
            Assert.Equal(expectedConditional, conditional.Length)
            Assert.Equal(expectedConditional, source.Premises.Length)
            Assert.Equal(expectedNonVacuity, nonVacuity.Length)
            Assert.Equal(expectedNonVacuity, source.NonVacuity.Length)
            let psgDischargeJson = File.ReadAllText(Path.Combine(directory, "06c_psg_discharge.json"))
            let mlirDischargeJson = File.ReadAllText(Path.Combine(directory, "09_mlir_discharge.json"))
            let witnessUnitsJson = File.ReadAllText(Path.Combine(directory, "10_witness_units.json"))
            Assert.Contains("\"Invocation\": \"" + invocationText + "\"", psgDischargeJson)
            Assert.Contains("\"Invocation\": \"" + invocationText + "\"", mlirDischargeJson)
            Assert.Contains("\"Invocation\": \"" + invocationText + "\"", witnessUnitsJson)
            Assert.Equal(source.Query, File.ReadAllText(Path.Combine(directory, "06b_obligations.smt2")))
            for index, ((obligation, query), premiseEvidence) in List.zip conditional source.Premises |> List.indexed do
                let prefix = sprintf "06c_psg_premises_%d" index
                let premiseJson = File.ReadAllText(Path.Combine(directory, prefix + ".json"))
                Assert.Equal(query, File.ReadAllText(Path.Combine(directory, prefix + ".smt2")))
                Assert.Equal(invocation, premiseEvidence.Invocation)
                Assert.Equal("psg-premises", premiseEvidence.Stage)
                Assert.Equal<(string * string * string) list>(
                    [ obligation.Id, obligation.Source, "sat" ],
                    premiseEvidence.Outcomes |> List.map (fun (o: Core.Types.WitnessArtifacts.ProofOutcome) -> o.Anchor, o.Source, o.Verdict))
                Assert.Contains("\"Invocation\": \"" + invocationText + "\"", premiseJson)
                Assert.Contains("\"Anchor\": \"" + obligation.Id + "\"", premiseJson)
                Assert.Contains("\"Verdict\": \"sat\"", premiseJson)
                Assert.Contains(
                    (obligation.Id, obligation.Source, "unsat"),
                    source.Evidence.Outcomes |> List.map (fun (o: Core.Types.WitnessArtifacts.ProofOutcome) -> o.Anchor, o.Source, o.Verdict))
                Assert.Contains("\"Anchor\": \"" + obligation.Id + "\"", mlirDischargeJson)
            for index, ((obligation, query), nonVacuityEvidence) in List.zip nonVacuity source.NonVacuity |> List.indexed do
                let prefix = sprintf "06c_psg_nonvacuity_%d" index
                let smt2Path = Path.Combine(directory, prefix + ".smt2")
                let stdoutPath = Path.Combine(directory, prefix + ".stdout")
                let stderrPath = Path.Combine(directory, prefix + ".stderr")
                let jsonPath = Path.Combine(directory, prefix + ".json")
                let fileSha256 (path: string) =
                    Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes path))
                let smt2Hash = fileSha256 smt2Path
                let stdoutHash = fileSha256 stdoutPath
                let stderrHash = fileSha256 stderrPath
                let jsonHash = fileSha256 jsonPath
                let nonVacuityJson = File.ReadAllText jsonPath
                Assert.Equal(query, File.ReadAllText smt2Path)
                Assert.Equal(smt2Hash, nonVacuityEvidence.InputSha256)
                Assert.Equal(smt2Hash, nonVacuityEvidence.QuerySha256)
                Assert.Equal(nonVacuityEvidence.StandardOutput, File.ReadAllText stdoutPath)
                Assert.Equal(nonVacuityEvidence.StandardError, File.ReadAllText stderrPath)
                Assert.Equal(invocation, nonVacuityEvidence.Invocation)
                Assert.Equal("psg-nonvacuity", nonVacuityEvidence.Stage)
                Assert.Equal<(string * string * string) list>(
                    [ obligation.Id, obligation.Source, "sat" ],
                    nonVacuityEvidence.Outcomes |> List.map (fun (o: Core.Types.WitnessArtifacts.ProofOutcome) -> o.Anchor, o.Source, o.Verdict))
                Assert.Contains("\"Invocation\": \"" + invocationText + "\"", nonVacuityJson)
                Assert.Contains("\"Anchor\": \"" + obligation.Id + "\"", nonVacuityJson)
                Assert.Contains("\"Verdict\": \"sat\"", nonVacuityJson)
                printfn "CENSUS_RECEIPT fixture=%s index=%d obligation=%s smt2=%s.smt2 smt2_sha256=%s stdout=%s.stdout stdout_sha256=%s stderr=%s.stderr stderr_sha256=%s json=%s.json json_sha256=%s"
                    name index obligation.Id prefix smt2Hash prefix stdoutHash prefix stderrHash prefix jsonHash
            printfn "CENSUS_FIXTURE name=%s dir=%s invocation=%s obligations=%d conditional=%d nonvacuity=%d"
                name directory invocationText source.Obligations.Length conditional.Length nonVacuity.Length

        // Exact-reason negative controls for both SnapshotBorrowBound and ForeignResultCoverage:
        let checkNegativeControls (input: BackEndInput) (loweredDir: string) =
            let catalog = input.Catalog.Value
            let proof = catalog.Proof.Value
            let source = proof.Source.Value
            let missingPremiseSource =
                Core.Types.WitnessArtifacts.SourceProofReceipt(
                    source.Revision,
                    source.Obligations,
                    source.Query,
                    source.Evidence,
                    [],
                    source.NonVacuity)
            let missingEnvelope = { proof with Source = Some missingPremiseSource }
            Assert.Equal(
                Error "Witness proof envelope: PSG conditional discharge lacks exact satisfiable-premise evidence",
                Core.WitnessArtifacts.validateProof catalog.Scope missingEnvelope)
            Assert.Equal(
                Error "Witness proof envelope: PSG conditional discharge lacks exact satisfiable-premise evidence",
                Core.ProofDispatch.writeSourceArtifacts missingPremiseSource None)

            let missingNonVacuitySource =
                Core.Types.WitnessArtifacts.SourceProofReceipt(
                    source.Revision,
                    source.Obligations,
                    source.Query,
                    source.Evidence,
                    source.Premises,
                    [])
            let missingNonVacuityEnvelope = { proof with Source = Some missingNonVacuitySource }
            Assert.Equal(
                Error "Witness proof envelope: PSG conditional discharge lacks exact non-vacuity evidence",
                Core.WitnessArtifacts.validateProof catalog.Scope missingNonVacuityEnvelope)
            Assert.Equal(
                Error "Witness proof envelope: PSG conditional discharge lacks exact non-vacuity evidence",
                Core.ProofDispatch.writeSourceArtifacts missingNonVacuitySource None)

            let foreignInvocationPremiseSource =
                Core.Types.WitnessArtifacts.SourceProofReceipt(
                    source.Revision,
                    source.Obligations,
                    source.Query,
                    source.Evidence,
                    source.Premises |> List.map (fun p -> { p with Invocation = Guid.NewGuid() }),
                    source.NonVacuity)
            let foreignInvocationEnvelope = { proof with Source = Some foreignInvocationPremiseSource }
            Assert.Equal(
                Error "Witness proof envelope: PSG conditional discharge lacks exact satisfiable-premise evidence",
                Core.WitnessArtifacts.validateProof catalog.Scope foreignInvocationEnvelope)

            let tempDir = Path.Combine(Path.GetTempPath(), "composer-proof-neg-" + Guid.NewGuid().ToString("N"))
            Directory.CreateDirectory tempDir |> ignore
            try
                for file in Directory.GetFiles(loweredDir, "06*") do
                    File.Copy(file, Path.Combine(tempDir, Path.GetFileName file))
                let premiseJsonPath = Path.Combine(tempDir, "06c_psg_premises_0.json")
                let originalJson = File.ReadAllText premiseJsonPath
                File.WriteAllText(premiseJsonPath, originalJson.Replace(source.Evidence.Invocation.ToString(), Guid.NewGuid().ToString()))
                Assert.Equal(
                    Error (sprintf "PSG premise receipt '06c_psg_premises_0.json' in '%s' does not match invocation '%O'" tempDir source.Evidence.Invocation),
                    Core.ProofDispatch.validateSourceArtifacts source (Some tempDir))
                File.Delete premiseJsonPath
                Assert.Equal(
                    Error (sprintf "PSG proof receipt '06c_psg_premises_0.json' is missing from '%s'" tempDir),
                    Core.ProofDispatch.validateSourceArtifacts source (Some tempDir))
            finally
                if Directory.Exists tempDir then Directory.Delete(tempDir, true)

        checkNegativeControls dynamicSnapshotInput.Value dynSnapDir
        checkNegativeControls (snd writableResultFixtureInput.Value) writableResultDir

module StackClosureEnvironmentCorrespondence =
    let private callableArgumentComponentsPath =
        Path.GetFullPath(Path.Combine(suiteDirectory, "../NativeCallbacks/CallableArgumentComponents.fidproj"))

    let private callEffectsPath =
        Path.GetFullPath(Path.Combine(suiteDirectory, "../NativeCallbacks/CallEffects.fidproj"))

    let private cacSnapshot = lazy (witnessed callableArgumentComponentsPath)
    let private callEffectsSnapshot = lazy (witnessed callEffectsPath)
    let private witnessInlineCompilerSurface (name: string) (outputName: string) (source: string) =
        let directory = Path.Combine(Fixtures.scratchRoot, outputName + "-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory directory |> ignore
        try
            File.WriteAllText(Path.Combine(directory, name + ".clef"), source)
            let project = Path.Combine(directory, name + ".fidproj")
            let platform =
                Path.GetFullPath(
                    Path.Combine(
                        Path.GetDirectoryName(callableArgumentComponentsPath),
                        "../../../Fidelity.Platform/Environments/Linux/x86_64/Fidelity.Platform.CompilerSurface.fidproj"))
                    .Replace('\\', '/')
            let projectText =
                File.ReadAllText(callableArgumentComponentsPath)
                    .Replace("CallableArgumentComponents", name)
                    .Replace("callable-argument-components", outputName)
                    .Replace("../../../Fidelity.Platform/Environments/Linux/x86_64/Fidelity.Platform.CompilerSurface.fidproj", platform)
            File.WriteAllText(project, projectText)
            let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject project |> good
            let relevant = checkedProject.CheckResult.Diagnostics |> List.filter (fun diagnostic -> diagnostic.Range.File.Contains name)
            Assert.False(Clef.Compiler.NativeService.hasErrors checkedProject.CheckResult, sprintf "Source fixture checking failed: %A" relevant)
            let revision = Fixtures.publish checkedProject.CheckResult.Graph
            let sourceProof = Core.ProofDispatch.dischargeSource revision None |> good
            let original, _ = Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
            let catalog = original.Catalog.Value
            let proof = catalog.Proof.Value
            let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
            revision, { original with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } }
        finally
            if Directory.Exists directory then Directory.Delete(directory, true)

    let private nestedEnvironmentSnapshot =
        lazy (
            witnessInlineCompilerSurface
                "NestedEnvironmentCapture"
                "nested-env-capture"
                "module NestedEnvironmentCapture\nlet make (offset: int) =\n    let first value = value + offset\n    let second value = first value + 1\n    second 8\n[<EntryPoint>]\nlet main _ =\n    if make 7 + make 11 = 36 then 0 else 91\n")

    let private capturedValueViewSnapshot =
        lazy (
            witnessInlineCompilerSurface
                "CapturedValueView"
                "captured-value-view"
                "module CapturedValueView\nlet keep (text: string) (value: int) = value + 1\nlet apply (unused: bool) (callback: int -> int) (used: int) = callback used\nlet make (flag: bool) =\n    let text = if flag then \"hello\" else \"world!\"\n    ((fun (value: int) -> keep text value): int -> int)\n[<EntryPoint>]\nlet main _ =\n    let first = make false\n    let second = make true\n    let a = apply false first 7\n    let b = apply true second 8\n    if a + b = 17 then 0 else 1\n")

    let private withRevision (input: BackEndInput) revision =
        { input with Catalog = input.Catalog |> Option.map (fun catalog -> { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness revision }) }

    let private refusal (action: unit -> Result<'a, string>) =
        match action () with
        | Error msg -> msg
        | Ok _ -> failwith "Expected refusal"

    [<Fact>]
    let ``stack closure environment views enter artifact proof for CallableArgumentComponents`` () =
        let _, input = cacSnapshot.Force()
        Assert.True((Snapshot.prepare input |> good).IsNone)
        let plan = Snapshot.prepareStackEnvironments input None |> good |> Option.get
        let memory = Snapshot.stackEnvironmentMemory plan
        Assert.True(memory |> List.exists (function MemRefOp.View _ -> true | _ -> false))
        Assert.True(memory |> List.exists (function MemRefOp.Alloca _ -> true | _ -> false))
        Assert.True(memory |> List.exists (function MemRefOp.StoreAligned _ -> true | _ -> false))
        Assert.True(memory |> List.exists (function MemRefOp.LoadAligned _ -> true | _ -> false))
        BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

    [<Fact>]
    let ``stack closure cell-view operations enter artifact proof for CallEffects`` () =
        let _, input = callEffectsSnapshot.Force()
        Assert.True((Snapshot.prepare input |> good).IsNone)
        let plan = Snapshot.prepareStackEnvironments input None |> good |> Option.get
        let memory = Snapshot.stackEnvironmentMemory plan
        Assert.True(memory |> List.exists (function MemRefOp.View _ -> true | _ -> false))
        Assert.True(memory |> List.exists (function MemRefOp.LoadAligned _ -> true | _ -> false))
        Assert.True(memory |> List.exists (function MemRefOp.StoreAligned _ -> true | _ -> false))
        BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

    let private rewriteOperations (input: BackEndInput) (mapOp: MLIROp -> MLIROp) =
        let rec rewrite operations = List.map rewriteOne operations
        and rewriteOne operation =
            let updated =
                match operation with
                | MLIROp.FuncOp(FuncDef(name, ps, rs, body, vis)) -> MLIROp.FuncOp(FuncDef(name, ps, rs, rewrite body, vis))
                | MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body, vis)) -> MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, rewrite body, vis))
                | MLIROp.SCFOp(SCFOp.If(c, yes, no, r)) -> MLIROp.SCFOp(SCFOp.If(c, rewrite yes, Option.map rewrite no, r))
                | MLIROp.SCFOp(SCFOp.IndexSwitch(s, cases, d, r)) -> MLIROp.SCFOp(SCFOp.IndexSwitch(s, List.map (fun (k, b) -> k, rewrite b) cases, rewrite d, r))
                | MLIROp.SCFOp(SCFOp.While(c, b)) -> MLIROp.SCFOp(SCFOp.While(rewrite c, rewrite b))
                | MLIROp.SCFOp(SCFOp.For(i, l, u, s, b)) -> MLIROp.SCFOp(SCFOp.For(i, l, u, s, rewrite b))
                | other -> other
            mapOp updated
        let operations = rewrite input.Operations
        let text =
            match input.Text with
            | NeedsTargetRealization -> NeedsTargetRealization
            | Available _ -> Available(Alex.Dialects.Core.Serialize.moduleToString input.PointerBits input.ModuleName.Value operations |> good)
        let catalog = input.Catalog.Value
        let definitions = catalog.Units |> List.collect _.Definitions |> List.map (fun row -> { row with Operation = rewriteOne row.Operation })
        let updatedCatalog =
            Core.WitnessArtifacts.createWithProof catalog.Proof.Value catalog.Scope catalog.Activation definitions operations text input.WritableStorage
            |> Result.bind (Core.WitnessArtifacts.withEmissions catalog.Emissions)
            |> good
        { input with Operations = operations; Text = text; Catalog = Some updatedCatalog }

    let private firstReachableReadNode (revision: Revision) =
        revision.Nodes.Values
        |> Seq.pick (fun node ->
            match node.Kind with
            | SemanticKind.EnvironmentRead _ when node.IsReachable -> Some node.Id
            | _ -> None)

    [<Fact>]
    let ``stack closure environment refuses a changed read offset constant`` () =
        let revision, input = cacSnapshot.Force()
        let offsetSSA = Alex.Traversal.Values.value (firstReachableReadNode revision) 2
        let altered =
            rewriteOperations input (function
                | MLIROp.ArithOp(ArithOp.ConstI(ssa, _, TIndex)) when ssa = offsetSSA ->
                    MLIROp.ArithOp(ArithOp.ConstI(ssa, 1I, TIndex))
                | other -> other)
        Assert.Equal("Environment artifact correspondence: Stack environment access offset constant is missing or duplicated.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))
        let error =
            match BackEnd.LLVM.ArtifactProof.prepare altered with
            | Error message -> message
            | Ok _ -> failwith "Expected ArtifactProof.prepare refusal"
        Assert.Equal("Artifact claim admission: Environment artifact correspondence: Stack environment access offset constant is missing or duplicated.", error)

    [<Fact>]
    let ``stack closure environment refuses a changed layout extent proof`` () =
        let revision, input = cacSnapshot.Force()
        let plan = Snapshot.prepareStackEnvironments input None |> good |> Option.get
        let layout = plan.Layouts |> List.head
        let claimId = layout.Obligations |> List.exactlyOne
        let original = revision.CurrentClaims[claimId]
        let alteredBody =
            match original.Body with
            | ObligationBody.ContinuationLayout(slots, bytes, align) ->
                ObligationBody.ContinuationLayout(slots, bytes + 8, align)
            | _ -> failwith "Unexpected stack environment layout obligation body"
        let alteredClaim = { original with Body = alteredBody }
        let changed =
            { revision with
                CurrentClaims = revision.CurrentClaims.Add(claimId, alteredClaim)
                Obligations = revision.Obligations |> List.map (fun info -> if info = original then alteredClaim else info) }
        let changedInput = withRevision input changed
        Assert.Equal("Environment artifact correspondence: Stack environment layout proof differs from its settled slot geometry.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments changedInput None))
        let error =
            match BackEnd.LLVM.ArtifactProof.prepare changedInput with
            | Error message -> message
            | Ok _ -> failwith "Expected ArtifactProof.prepare refusal"
        Assert.Equal("Artifact claim admission: Witness artifact catalog: current whole-graph witness run requires exactly one whole-module unit", error)

    [<Fact>]
    let ``stack closure environment refuses an altered view frame carrier`` () =
        let revision, input = cacSnapshot.Force()
        let viewSSA = Alex.Traversal.Values.value (firstReachableReadNode revision) 3
        let altered =
            rewriteOperations input (function
                | MLIROp.MemRefOp(MemRefOp.View(res, src, off, _, destTy)) when res = viewSSA ->
                    MLIROp.MemRefOp(MemRefOp.View(res, src, off, TMemRefStatic(2, TInt(IntWidth 8)), destTy))
                | other -> other)
        Assert.Equal("Environment artifact correspondence: Stack environment access field view is missing or duplicated.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))
        let error =
            match BackEnd.LLVM.ArtifactProof.prepare altered with
            | Error message -> message
            | Ok _ -> failwith "Expected ArtifactProof.prepare refusal"
        Assert.Equal("Artifact claim admission: Environment artifact correspondence: Stack environment access field view is missing or duplicated.", error)

    [<Fact>]
    let ``stack closure environment constructor refuses an altered stored operand`` () =
        let revision, input = cacSnapshot.Force()
        let createNode =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(_, _ :: _) when node.IsReachable -> Some node.Id
                | _ -> None)
        let targetSSA = Alex.Traversal.Values.continuationValue createNode 1 1
        let bogusSSA = Alex.Traversal.Values.value createNode 99
        let altered =
            rewriteOperations input (function
                | MLIROp.MemRefOp(MemRefOp.StoreAligned(_, target, idx, ty, vty, align)) when target = targetSSA ->
                    MLIROp.MemRefOp(MemRefOp.StoreAligned(bogusSSA, target, idx, ty, vty, align))
                | other -> other)
        Assert.Equal("Environment artifact correspondence: Stack environment constructor field store is missing or duplicated.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))
        let error =
            match BackEnd.LLVM.ArtifactProof.prepare altered with
            | Error message -> message
            | Ok _ -> failwith "Expected ArtifactProof.prepare refusal"
        Assert.Equal("Artifact claim admission: Environment artifact correspondence: Stack environment constructor field store is missing or duplicated.", error)

    [<Fact>]
    let ``stack closure cell environment write refuses an altered stored operand`` () =
        let revision, input = callEffectsSnapshot.Force()
        let writeNode =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentWrite _ when node.IsReachable -> Some node.Id
                | _ -> None)
        let targetSSA = Alex.Traversal.Values.value writeNode 1
        let bogusSSA = Alex.Traversal.Values.value writeNode 99
        let altered =
            rewriteOperations input (function
                | MLIROp.MemRefOp(MemRefOp.Store(_, target, idx, ty, vty)) when target = targetSSA ->
                    MLIROp.MemRefOp(MemRefOp.Store(bogusSSA, target, idx, ty, vty))
                | other -> other)
        Assert.Equal("Environment artifact correspondence: Stack environment cell value store is missing or duplicated.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))
        let error =
            match BackEnd.LLVM.ArtifactProof.prepare altered with
            | Error message -> message
            | Ok _ -> failwith "Expected ArtifactProof.prepare refusal"
        Assert.Equal("Artifact claim admission: Environment artifact correspondence: Stack environment cell value store is missing or duplicated.", error)

    [<Fact>]
    let ``stack closure environment refuses constructor TRValue for nested EnvironmentView capture`` () =
        let revision, input = nestedEnvironmentSnapshot.Force()
        let _, sourceId =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(owner, initializers) when node.IsReachable ->
                    let layout = revision.Codata.EnvironmentLayouts[owner]
                    initializers |> List.tryPick (fun (sId, srcId) ->
                        let slot = layout.Slots |> List.find (fun s -> s.Source = sId)
                        match slot.Holds with
                        | CaptureSlotKind.EnvironmentView _ -> Some(node.Id, srcId)
                        | _ -> None)
                | _ -> None)
        let catalog = input.Catalog.Value
        let forgedValue : Alex.Dialects.Core.Types.Val = { SSA = Alex.Traversal.Values.value sourceId 0; Type = TMemRefStatic(8, TInt(IntWidth 8)) }
        let updatedEmissions =
            catalog.Emissions
            |> List.filter (fun row -> row.Occurrence.Focus.Id <> sourceId)
            |> fun rest ->
                let original = catalog.Emissions |> List.find (fun row -> row.Occurrence.Focus.Id = sourceId)
                { original with Result = Alex.Traversal.TransferTypes.TRValue forgedValue } :: rest
        let updatedCatalog = Core.WitnessArtifacts.withEmissions updatedEmissions catalog |> good
        let altered = { input with Catalog = Some updatedCatalog }
        Assert.Equal("Environment artifact correspondence: Stack environment constructor nested capture requires a callable instance.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))

    [<Fact>]
    let ``stack closure environment refuses a slot whose settled field width differs from its kind`` () =
        let revision, input = callEffectsSnapshot.Force()
        let plan = Snapshot.prepareStackEnvironments input None |> good |> Option.get
        let layout, targetSlot, origSz =
            plan.Layouts |> List.pick (fun candidate ->
                candidate.Slots |> List.tryPick (fun slot ->
                    match slot.Field.Size with
                    | Some sz when sz > 1 -> Some(candidate, slot, sz)
                    | _ -> None))
        let newSz = if origSz > 8 then origSz - 8 else origSz - 1
        let updatedSlots =
            layout.Slots |> List.map (fun slot ->
                if slot.Source = targetSlot.Source then
                    { slot with Field = { slot.Field with Size = Some newSz } }
                else slot)
        let updatedLayout = { layout with Slots = updatedSlots }
        let claimId = layout.Obligations |> List.exactlyOne
        let originalClaim = revision.CurrentClaims[claimId]
        let updatedBody =
            match originalClaim.Body with
            | ObligationBody.ContinuationLayout(triples, bytes, align) ->
                let targetIdx = layout.Slots |> List.findIndex (fun s -> s.Source = targetSlot.Source)
                let bumped =
                    triples |> List.mapi (fun idx (off, sz, al) ->
                        if idx = targetIdx then (off, newSz, al) else (off, sz, al))
                ObligationBody.ContinuationLayout(bumped, bytes, align)
            | _ -> failwith "Unexpected stack environment layout obligation body"
        let updatedClaim = { originalClaim with Body = updatedBody }
        let changed =
            { revision with
                Codata = { revision.Codata with EnvironmentLayouts = revision.Codata.EnvironmentLayouts.Add(layout.Owner, updatedLayout) }
                CurrentClaims = revision.CurrentClaims.Add(claimId, updatedClaim)
                Obligations = revision.Obligations |> List.map (fun info -> if info = originalClaim then updatedClaim else info) }
        Assert.Equal("Environment artifact correspondence: Stack environment slot width differs from its settled field size.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments (withRevision input changed) None))

    let private rebaseCatalog changed operations text writable (catalog: Core.Types.WitnessArtifacts.Catalog) =
        let scope = Alex.Correspondence.beginWholeGraphWitness changed
        let rebaseOccurrence (occurrence: Alex.Correspondence.Occurrence) =
            let focus = changed.Nodes.TryFind occurrence.Focus.Id |> Option.defaultValue occurrence.Focus
            { occurrence with Scope = scope; Focus = focus }
        let definitions =
            operations |> List.choose (fun op ->
                catalog.Units |> List.collect _.Definitions |> List.tryPick (fun row ->
                    match row.Operation, op with
                    | MLIROp.FuncOp(FuncDef(a, _, _, _, _)), MLIROp.FuncOp(FuncDef(b, _, _, _, _)) when a = b ->
                        Some { row with Operation = op; Occurrence = rebaseOccurrence row.Occurrence }
                    | MLIROp.NoUnwindFunction(FuncDef(a, _, _, _, _)), MLIROp.NoUnwindFunction(FuncDef(b, _, _, _, _)) when a = b ->
                        Some { row with Operation = op; Occurrence = rebaseOccurrence row.Occurrence }
                    | a, b when a = b ->
                        Some { row with Operation = op; Occurrence = rebaseOccurrence row.Occurrence }
                    | _ -> None))
        let emissions =
            catalog.Emissions |> List.map (fun row ->
                { row with Occurrence = rebaseOccurrence row.Occurrence })
        Core.WitnessArtifacts.create scope catalog.Activation definitions operations text writable
        |> Result.bind (Core.WitnessArtifacts.withEmissions emissions)
        |> good

    [<Fact>]
    let ``stack closure environment constructor refuses an altered cast source operand`` () =
        let revision, input = capturedValueViewSnapshot.Force()
        Assert.True((Snapshot.prepare input |> good).IsNone)
        Assert.True((Snapshot.prepareStackEnvironments input None |> good).IsSome)
        BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
        let createNode, ordinal, valueId =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(owner, initializers) when node.IsReachable ->
                    let layout = revision.Codata.EnvironmentLayouts[owner]
                    initializers |> List.indexed |> List.tryPick (fun (idx, (sId, vId)) ->
                        let slot = layout.Slots |> List.find (fun s -> s.Source = sId)
                        match slot.Holds with
                        | CaptureSlotKind.ValueView _ -> Some(node.Id, idx, vId)
                        | _ -> None)
                | _ -> None)
        let viewSSA = Alex.Traversal.Values.continuationValue createNode (ordinal + 1) 1
        let castSSA = Alex.Traversal.Values.continuationValue createNode (ordinal + 1) 3
        let bogusSSA = Alex.Traversal.Values.value createNode 99
        let staticType = TMemRefStatic(5, TInt(IntWidth 8))
        let fieldType = TMemRef(TInt(IntWidth 8))
        let rec rewriteOps ops =
            ops |> List.collect (function
                | MLIROp.MemRefOp(MemRefOp.StoreAligned(_, target, idx, ty, vty, align))
                    when target = viewSSA && ty = fieldType ->
                    [ MLIROp.MemRefOp(MemRefOp.Cast(castSSA, bogusSSA, staticType, fieldType))
                      MLIROp.MemRefOp(MemRefOp.StoreAligned(castSSA, target, idx, ty, vty, align)) ]
                | MLIROp.FuncOp(FuncDef(n, p, r, body, v)) -> [ MLIROp.FuncOp(FuncDef(n, p, r, rewriteOps body, v)) ]
                | MLIROp.NoUnwindFunction(FuncDef(n, p, r, body, v)) -> [ MLIROp.NoUnwindFunction(FuncDef(n, p, r, rewriteOps body, v)) ]
                | MLIROp.Block(label, body) -> [ MLIROp.Block(label, rewriteOps body) ]
                | MLIROp.Region body -> [ MLIROp.Region(rewriteOps body) ]
                | MLIROp.SCFOp(SCFOp.If(cond, yes, no, res)) -> [ MLIROp.SCFOp(SCFOp.If(cond, rewriteOps yes, Option.map rewriteOps no, res)) ]
                | MLIROp.SCFOp(SCFOp.While(before, after)) -> [ MLIROp.SCFOp(SCFOp.While(rewriteOps before, rewriteOps after)) ]
                | MLIROp.SCFOp(SCFOp.For(i, lo, hi, step, body)) -> [ MLIROp.SCFOp(SCFOp.For(i, lo, hi, step, rewriteOps body)) ]
                | other -> [ other ])
        let newOperations = rewriteOps input.Operations
        Assert.NotEqual<MLIROp list>(input.Operations, newOperations)
        let text = Alex.Dialects.Core.Serialize.moduleToString input.PointerBits input.ModuleName.Value newOperations |> good |> Available
        let catalog = input.Catalog.Value
        let emissions =
            catalog.Emissions |> List.map (fun row ->
                if row.Occurrence.Focus.Id = valueId then
                    match row.Result with
                    | Alex.Traversal.TransferTypes.TRValue value ->
                        { row with Result = Alex.Traversal.TransferTypes.TRValue { value with Type = staticType } }
                    | _ -> failwith "Expected TRValue for ValueView capture initializer"
                else row)
        let definitions =
            catalog.Units |> List.collect _.Definitions |> List.map (fun row ->
                { row with Operation = rewriteOps [ row.Operation ] |> List.exactlyOne })
        let updatedCatalog =
            Core.WitnessArtifacts.createWithProof catalog.Proof.Value catalog.Scope catalog.Activation definitions newOperations text input.WritableStorage
            |> Result.bind (Core.WitnessArtifacts.withEmissions emissions)
            |> good
        let altered = { input with Operations = newOperations; Text = text; Catalog = Some updatedCatalog }
        Assert.Equal("Environment artifact correspondence: Stack environment field store cast is missing or duplicated.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))
        let error =
            match BackEnd.LLVM.ArtifactProof.prepare altered with
            | Error message -> message
            | Ok _ -> failwith "Expected ArtifactProof.prepare refusal"
        Assert.Equal("Artifact claim admission: Environment artifact correspondence: Stack environment field store cast is missing or duplicated.", error)

    [<Fact>]
    let ``stack closure environment refuses a same-function access before its constructor store`` () =
        let revision, input = cacSnapshot.Force()
        let createNode, owner, slotId =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(owner, (sId, _) :: _) when node.IsReachable -> Some(node.Id, owner, sId)
                | _ -> None)
        let readNode =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentRead(env, sId) when node.IsReachable && sId = slotId && revision.Codata.EnvironmentOrigins.TryFind env = Some owner -> Some node
                | _ -> None)
        let ctorAnchor = Alex.Traversal.Values.continuationValue createNode 1 0
        let readS = Alex.Traversal.Values.value readNode.Id
        let extracted = ResizeArray<MLIROp>()
        let rec stripRead = function
            | MLIROp.ArithOp(ArithOp.ConstI(ssa, _, TIndex)) as op when ssa = readS 2 || ssa = readS 4 ->
                extracted.Add op; None
            | MLIROp.MemRefOp(MemRefOp.View(ssa, _, _, _, _)) as op when ssa = readS 3 ->
                extracted.Add op; None
            | MLIROp.MemRefOp(MemRefOp.LoadAligned(ssa, _, _, _, _, _)) as op when ssa = readS 0 ->
                extracted.Add op; None
            | MLIROp.FuncOp(FuncDef(n, p, r, body, v)) -> Some(MLIROp.FuncOp(FuncDef(n, p, r, List.choose stripRead body, v)))
            | MLIROp.NoUnwindFunction(FuncDef(n, p, r, body, v)) -> Some(MLIROp.NoUnwindFunction(FuncDef(n, p, r, List.choose stripRead body, v)))
            | other -> Some other
        let stripped = List.choose stripRead input.Operations
        let rec chaseTarget nodeId remaining =
            if remaining <= 0 then nodeId
            else
                match revision.Emission.Callable.AliasTargets.TryFind nodeId with
                | Some candidate when candidate <> nodeId -> chaseTarget candidate (remaining - 1)
                | _ ->
                    match revision.Nodes.TryFind nodeId with
                    | Some { Kind = SemanticKind.VarRef(_, Some refTarget) } when refTarget <> nodeId -> chaseTarget refTarget (remaining - 1)
                    | _ -> nodeId
        let ctorFrameSSA =
            match revision.Codata.EnvironmentDestinations.TryFind createNode with
            | Some dest ->
                let destRoot = chaseTarget dest 16
                match revision.Nodes.TryFind destRoot with
                | Some { Kind = SemanticKind.EnvironmentAllocate _ } -> Alex.Traversal.Values.value destRoot 0
                | _ ->
                    let ownerFuncId =
                        input.Catalog.Value.Units |> List.collect _.Definitions
                        |> List.pick (fun row ->
                            if Core.WitnessArtifacts.flatten row.Operation |> Seq.exists (function MLIROp.ArithOp(ArithOp.ConstI(ssa, _, TIndex)) -> ssa = ctorAnchor | _ -> false) then
                                Some row.Occurrence.Focus.Id
                            else None)
                    match revision.Emission.Callable.Arguments.TryFind ownerFuncId |> Option.bind (Map.tryFind destRoot) with
                    | Some [ formalIndex ] -> Arg formalIndex
                    | _ -> failwith "Expected unique formal index or local allocation for EnvironmentDestination"
            | None -> Alex.Traversal.Values.value createNode 0
        let movedOps =
            extracted |> Seq.toList |> List.map (function
                | MLIROp.MemRefOp(MemRefOp.View(res, _, off, envTy, destTy)) ->
                    MLIROp.MemRefOp(MemRefOp.View(res, ctorFrameSSA, off, envTy, destTy))
                | other -> other)
        let rec insertBeforeCtorAnchor ops =
            ops |> List.collect (function
                | MLIROp.ArithOp(ArithOp.ConstI(ssa, _, TIndex)) as op when ssa = ctorAnchor ->
                    movedOps @ [op]
                | MLIROp.FuncOp(FuncDef(n, p, r, body, v)) -> [MLIROp.FuncOp(FuncDef(n, p, r, insertBeforeCtorAnchor body, v))]
                | MLIROp.NoUnwindFunction(FuncDef(n, p, r, body, v)) -> [MLIROp.NoUnwindFunction(FuncDef(n, p, r, insertBeforeCtorAnchor body, v))]
                | other -> [other])
        let newOperations = insertBeforeCtorAnchor stripped
        let envSource =
            match revision.Codata.EnvironmentDestinations.TryFind createNode with
            | Some dest -> dest
            | None -> createNode
        let updatedReadNode = { readNode with Kind = SemanticKind.EnvironmentRead(envSource, slotId) }
        let changed = { revision with Nodes = revision.Nodes.Add(readNode.Id, updatedReadNode) }
        let text = Alex.Dialects.Core.Serialize.moduleToString input.PointerBits input.ModuleName.Value newOperations |> good |> Available
        let updatedCatalog = rebaseCatalog changed newOperations text input.WritableStorage input.Catalog.Value
        let altered = { input with Operations = newOperations; Text = text; Catalog = Some updatedCatalog }
        Assert.Equal("Environment artifact correspondence: Stack environment access precedes or is unreachable from its constructor store.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))

    [<Fact>]
    let ``stack closure scalar environment write refuses an altered StoreAligned operand`` () =
        let revision, input = cacSnapshot.Force()
        let readNode =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentRead _ when node.IsReachable -> Some node
                | _ -> None)
        let env, slotId = match readNode.Kind with SemanticKind.EnvironmentRead(e, s) -> e, s | _ -> failwith "Expected EnvironmentRead"
        let readS = Alex.Traversal.Values.value readNode.Id
        let fieldType =
            input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
            |> List.pick (function
                | MLIROp.MemRefOp(MemRefOp.LoadAligned(res, _, _, ty, _, _)) when res = readS 0 -> Some ty
                | _ -> None)
        let sourceId =
            input.Catalog.Value.Emissions
            |> List.pick (fun row ->
                match row.Result with
                | Alex.Traversal.TransferTypes.TRValue value
                    when value.Type = fieldType
                         && (Alex.Traversal.TransferTypes.meetFor revision readNode.Id row.Occurrence.Focus.Id).IsNone ->
                    Some row.Occurrence.Focus.Id
                | _ -> None)
        let bogusSSA = Alex.Traversal.Values.value readNode.Id 99
        let rewritten =
            rewriteOperations input (function
                | MLIROp.MemRefOp(MemRefOp.LoadAligned(res, target, idx, ty, vty, align)) when res = readS 0 ->
                    MLIROp.MemRefOp(MemRefOp.StoreAligned(bogusSSA, target, idx, ty, vty, align))
                | other -> other)
        let updatedReadNode = { readNode with Kind = SemanticKind.EnvironmentWrite(env, slotId, sourceId) }
        let changed = { revision with Nodes = revision.Nodes.Add(readNode.Id, updatedReadNode) }
        let updatedCatalog = rebaseCatalog changed rewritten.Operations rewritten.Text input.WritableStorage rewritten.Catalog.Value
        let altered = { rewritten with Catalog = Some updatedCatalog }
        Assert.Equal("Environment artifact correspondence: Stack environment field store is missing or duplicated.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))

    [<Fact>]
    let ``stack closure environment accepts independent frame instances of the same owner in one function`` () =
        let revision, input = cacSnapshot.Force()
        let createNode, owner, initializers =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(o, ((_, _) :: _ as inits)) when node.IsReachable ->
                    Some(node.Id, o, inits)
                | _ -> None)
        let layout = revision.Codata.EnvironmentLayouts[owner]
        let slotId = fst initializers.Head
        let readNode =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentRead(env, sId) when node.IsReachable && sId = slotId && revision.Codata.EnvironmentOrigins.TryFind env = Some owner -> Some node
                | _ -> None)
        let firstAnchor = Alex.Traversal.Values.continuationValue createNode 1 0
        let readS = Alex.Traversal.Values.value readNode.Id
        let extracted = ResizeArray<MLIROp>()
        let rec stripRead = function
            | MLIROp.ArithOp(ArithOp.ConstI(ssa, _, TIndex)) as op when ssa = readS 2 || ssa = readS 4 ->
                extracted.Add op; None
            | MLIROp.MemRefOp(MemRefOp.View(ssa, _, _, _, _)) as op when ssa = readS 3 ->
                extracted.Add op; None
            | MLIROp.MemRefOp(MemRefOp.LoadAligned(ssa, _, _, _, _, _)) as op when ssa = readS 0 ->
                extracted.Add op; None
            | MLIROp.FuncOp(FuncDef(n, p, r, body, v)) -> Some(MLIROp.FuncOp(FuncDef(n, p, r, List.choose stripRead body, v)))
            | MLIROp.NoUnwindFunction(FuncDef(n, p, r, body, v)) -> Some(MLIROp.NoUnwindFunction(FuncDef(n, p, r, List.choose stripRead body, v)))
            | other -> Some other
        let stripped = List.choose stripRead input.Operations
        let rec chaseTarget nodeId remaining =
            if remaining <= 0 then nodeId
            else
                match revision.Emission.Callable.AliasTargets.TryFind nodeId with
                | Some candidate when candidate <> nodeId -> chaseTarget candidate (remaining - 1)
                | _ ->
                    match revision.Nodes.TryFind nodeId with
                    | Some { Kind = SemanticKind.VarRef(_, Some refTarget) } when refTarget <> nodeId -> chaseTarget refTarget (remaining - 1)
                    | _ -> nodeId
        let frame1SSA =
            match revision.Codata.EnvironmentDestinations.TryFind createNode with
            | Some dest ->
                let destRoot = chaseTarget dest 16
                match revision.Nodes.TryFind destRoot with
                | Some { Kind = SemanticKind.EnvironmentAllocate _ } -> Alex.Traversal.Values.value destRoot 0
                | _ ->
                    let ownerFuncId =
                        input.Catalog.Value.Units |> List.collect _.Definitions
                        |> List.pick (fun row ->
                            if Core.WitnessArtifacts.flatten row.Operation |> Seq.exists (function MLIROp.ArithOp(ArithOp.ConstI(ssa, _, TIndex)) -> ssa = firstAnchor | _ -> false) then
                                Some row.Occurrence.Focus.Id
                            else None)
                    match revision.Emission.Callable.Arguments.TryFind ownerFuncId |> Option.bind (Map.tryFind destRoot) with
                    | Some [ formalIndex ] -> Arg formalIndex
                    | _ -> failwith "Expected unique formal index or local allocation for EnvironmentDestination"
            | None -> Alex.Traversal.Values.value createNode 0
        let movedReadOps =
            extracted |> Seq.toList |> List.map (function
                | MLIROp.MemRefOp(MemRefOp.View(res, _, off, envTy, destTy)) ->
                    MLIROp.MemRefOp(MemRefOp.View(res, frame1SSA, off, envTy, destTy))
                | other -> other)
        let secondCreateId = NodeId 990001
        let secondReadId = NodeId 990002
        let frame2SSA = Alex.Traversal.Values.value secondCreateId 0
        let secondReadS = Alex.Traversal.Values.value secondReadId
        let envType = TMemRefStatic(layout.Bytes, TInt(IntWidth 8))
        let condSSA = Alex.Traversal.Values.value secondCreateId 98
        let secondReadOps =
            extracted |> Seq.toList |> List.map (function
                | MLIROp.ArithOp(ArithOp.ConstI(ssa, v, TIndex)) when ssa = readS 2 ->
                    MLIROp.ArithOp(ArithOp.ConstI(secondReadS 2, v, TIndex))
                | MLIROp.ArithOp(ArithOp.ConstI(ssa, v, TIndex)) when ssa = readS 4 ->
                    MLIROp.ArithOp(ArithOp.ConstI(secondReadS 4, v, TIndex))
                | MLIROp.MemRefOp(MemRefOp.View(ssa, _, _, envTy, destTy)) when ssa = readS 3 ->
                    MLIROp.MemRefOp(MemRefOp.View(secondReadS 3, frame2SSA, secondReadS 2, envTy, destTy))
                | MLIROp.MemRefOp(MemRefOp.LoadAligned(ssa, _, _, ty, vty, align)) when ssa = readS 0 ->
                    MLIROp.MemRefOp(MemRefOp.LoadAligned(secondReadS 0, secondReadS 3, [secondReadS 4], ty, vty, align))
                | other -> other)
        let secondCreateOps =
            [ yield MLIROp.MemRefOp(MemRefOp.Alloca(frame2SSA, envType, Some layout.Alignment))
              for idx, _ in List.indexed initializers do
                  let firstS = Alex.Traversal.Values.continuationValue createNode (idx + 1)
                  let secondS = Alex.Traversal.Values.continuationValue secondCreateId (idx + 1)
                  let storedSSA, fieldType, viewType =
                      input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
                      |> List.pick (function
                          | MLIROp.MemRefOp(MemRefOp.StoreAligned(stored, target, [zero], ty, vty, 1))
                              when target = firstS 1 && zero = firstS 2 -> Some(stored, ty, vty)
                          | _ -> None)
                  let off =
                      input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
                      |> List.pick (function
                          | MLIROp.ArithOp(ArithOp.ConstI(ssa, offsetVal, TIndex)) when ssa = firstS 0 -> Some offsetVal
                          | _ -> None)
                  yield MLIROp.ArithOp(ArithOp.ConstI(secondS 0, off, TIndex))
                  yield MLIROp.MemRefOp(MemRefOp.View(secondS 1, frame2SSA, secondS 0, envType, viewType))
                  yield MLIROp.ArithOp(ArithOp.ConstI(secondS 2, 0I, TIndex))
                  yield MLIROp.MemRefOp(MemRefOp.StoreAligned(storedSSA, secondS 1, [secondS 2], fieldType, viewType, 1))
              yield! secondReadOps ]
        let lastFirstStoreTarget = Alex.Traversal.Values.continuationValue createNode initializers.Length 1
        let hasFirstAnchor ops = ops |> List.exists (function MLIROp.ArithOp(ArithOp.ConstI(ssa, _, TIndex)) -> ssa = firstAnchor | _ -> false)
        let rec insertAfterFirstCtor ops =
            if hasFirstAnchor ops then
                ops |> List.collect (function
                    | MLIROp.MemRefOp(MemRefOp.StoreAligned(_, target, _, _, _, _)) as op when target = lastFirstStoreTarget ->
                        [ op ] @ movedReadOps @ [ MLIROp.ArithOp(ArithOp.ConstI(condSSA, 1I, TInt(IntWidth 1))); MLIROp.SCFOp(SCFOp.If(condSSA, secondCreateOps, None, None)) ]
                    | other -> [ other ])
            else
                ops |> List.map (function
                    | MLIROp.FuncOp(FuncDef(n, p, r, body, v)) -> MLIROp.FuncOp(FuncDef(n, p, r, insertAfterFirstCtor body, v))
                    | MLIROp.NoUnwindFunction(FuncDef(n, p, r, body, v)) -> MLIROp.NoUnwindFunction(FuncDef(n, p, r, insertAfterFirstCtor body, v))
                    | other -> other)
        let newOperations = insertAfterFirstCtor stripped
        let envSource =
            match revision.Codata.EnvironmentDestinations.TryFind createNode with
            | Some dest -> dest
            | None -> createNode
        let firstReadUpdated = { readNode with Kind = SemanticKind.EnvironmentRead(envSource, slotId) }
        let secondCreateNode = { revision.Nodes[createNode] with Id = secondCreateId; Kind = SemanticKind.EnvironmentCreate(owner, initializers) }
        let secondReadNode = { readNode with Id = secondReadId; Kind = SemanticKind.EnvironmentRead(secondCreateId, slotId) }
        let changed =
            { revision with
                Nodes = revision.Nodes.Add(readNode.Id, firstReadUpdated).Add(secondCreateId, secondCreateNode).Add(secondReadId, secondReadNode)
                Codata =
                    { revision.Codata with
                        Escapes = revision.Codata.Escapes.Add(secondCreateId, EscapeKind.StackScoped)
                        EnvironmentOrigins = revision.Codata.EnvironmentOrigins.Add(secondCreateId, owner) } }
        let text = Alex.Dialects.Core.Serialize.moduleToString input.PointerBits input.ModuleName.Value newOperations |> good |> Available
        let updatedCatalog = rebaseCatalog changed newOperations text input.WritableStorage input.Catalog.Value
        let altered = { input with Operations = newOperations; Text = text; Catalog = Some updatedCatalog }
        Assert.True((Snapshot.prepareStackEnvironments altered None |> good).IsSome)

    [<Fact>]
    let ``stack closure environment refuses constructor TRValue for Sequence capture`` () =
        let revision, input = capturedValueViewSnapshot.Force()
        let owner, slotId, element =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(o, initializers) when node.IsReachable ->
                    let layout = revision.Codata.EnvironmentLayouts[o]
                    initializers |> List.tryPick (fun (sId, _) ->
                        let slot = layout.Slots |> List.find (fun s -> s.Source = sId)
                        match slot.Holds with
                        | CaptureSlotKind.ValueView el -> Some(o, sId, el)
                        | _ -> None)
                | _ -> None)
        let layout = revision.Codata.EnvironmentLayouts[owner]
        let updatedSlots =
            layout.Slots |> List.map (fun slot ->
                if slot.Source = slotId then { slot with Holds = CaptureSlotKind.ValueView(TypeIdentity.Sequence element) }
                else slot)
        let changed =
            { revision with
                Codata = { revision.Codata with EnvironmentLayouts = revision.Codata.EnvironmentLayouts.Add(owner, { layout with Slots = updatedSlots }) } }
        let updatedCatalog = rebaseCatalog changed input.Operations input.Text input.WritableStorage input.Catalog.Value
        let altered = { input with Catalog = Some updatedCatalog }
        Assert.Equal("Environment artifact correspondence: Stack environment constructor sequence capture requires an actual sequence operand.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))

    [<Fact>]
    let ``stack closure environment refuses a TStruct value capture with mismatched alignment`` () =
        let revision, input = capturedValueViewSnapshot.Force()
        let slotSource =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(o, initializers) when node.IsReachable ->
                    let layout = revision.Codata.EnvironmentLayouts[o]
                    initializers |> List.tryPick (fun (sId, _) ->
                        let slot = layout.Slots |> List.find (fun s -> s.Source = sId)
                        match slot.Holds with
                        | CaptureSlotKind.ValueView _ -> Some slot.Source
                        | _ -> None)
                | _ -> None)
        let pointerBytes = match input.PointerBits with Ok bits -> bits / 8 | _ -> 8
        let bogusStruct = Ok(ValueRepresentation.Record([ "p", ValueRepresentation.Scalar(SettledSlot.Integer(32, None)) ], Some([ 0 ], 5 * pointerBytes, 4)))
        let numeric = revision.Emission.Numeric
        let changed =
            { revision with
                Emission =
                    { revision.Emission with
                        Numeric = { numeric with OccurrenceRepresentations = numeric.OccurrenceRepresentations.Add(slotSource, bogusStruct) } } }
        Assert.Equal("Environment artifact correspondence: Stack environment struct value capture disagrees with its descriptor width.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments (withRevision input changed) None))

    [<Fact>]
    let ``stack closure cell environment write refuses a local TMemRef allocation operand`` () =
        let revision, input = callEffectsSnapshot.Force()
        let valueId =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentWrite(env, slotId, vId) when node.IsReachable ->
                    let layout = revision.Codata.EnvironmentLayouts[revision.Codata.EnvironmentOrigins[env]]
                    let slot = layout.Slots |> List.find (fun s -> s.Source = slotId)
                    match slot.Holds with
                    | CaptureSlotKind.CellView _ -> Some vId
                    | _ -> None
                | _ -> None)
        let catalog = input.Catalog.Value
        let emissions =
            catalog.Emissions |> List.map (fun row ->
                if row.Occurrence.Focus.Id = valueId then
                    match row.Result with
                    | Alex.Traversal.TransferTypes.TRValue value ->
                        { row with Result = Alex.Traversal.TransferTypes.TRValue { value with Type = TMemRef value.Type } }
                    | _ -> failwith "Expected TRValue for EnvironmentWrite operand"
                else row)
        let updatedCatalog = Core.WitnessArtifacts.withEmissions emissions catalog |> good
        let altered = { input with Catalog = Some updatedCatalog }
        Assert.Equal("Environment artifact correspondence: Stack environment cell write cannot override a dynamic view with a local allocation.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))

    [<Fact>]
    let ``stack closure cell environment constructor refuses cell allocation placed after constructor store`` () =
        let revision, input = callEffectsSnapshot.Force()
        let createNode, ordinal, sourceId =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(owner, initializers) when node.IsReachable ->
                    let layout = revision.Codata.EnvironmentLayouts[owner]
                    initializers |> List.indexed |> List.tryPick (fun (idx, (sId, srcId)) ->
                        let slot = layout.Slots |> List.find (fun s -> s.Source = sId)
                        match slot.Holds with
                        | CaptureSlotKind.CellView _ -> Some(node.Id, idx, srcId)
                        | _ -> None)
                | _ -> None)
        let rec chase id remaining =
            if remaining <= 0 then id
            else
                match revision.Emission.Callable.AliasTargets.TryFind id with
                | Some candidate when candidate <> id -> chase candidate (remaining - 1)
                | _ ->
                    match revision.Nodes.TryFind id with
                    | Some { Kind = SemanticKind.VarRef(_, Some refTarget) } when refTarget <> id -> chase refTarget (remaining - 1)
                    | _ -> id
        let cellSSA = Alex.Traversal.Values.value (chase sourceId 16) 0
        let viewSSA = Alex.Traversal.Values.continuationValue createNode (ordinal + 1) 1
        let extracted = ResizeArray<MLIROp>()
        let rec extractAlloca = function
            | MLIROp.MemRefOp(MemRefOp.Alloca(res, _, _)) as op when res = cellSSA ->
                extracted.Add op; None
            | MLIROp.FuncOp(FuncDef(n, p, r, body, v)) -> Some(MLIROp.FuncOp(FuncDef(n, p, r, List.choose extractAlloca body, v)))
            | MLIROp.NoUnwindFunction(FuncDef(n, p, r, body, v)) -> Some(MLIROp.NoUnwindFunction(FuncDef(n, p, r, List.choose extractAlloca body, v)))
            | MLIROp.Block(l, body) -> Some(MLIROp.Block(l, List.choose extractAlloca body))
            | MLIROp.Region body -> Some(MLIROp.Region(List.choose extractAlloca body))
            | MLIROp.SCFOp(SCFOp.If(c, y, n, res)) -> Some(MLIROp.SCFOp(SCFOp.If(c, List.choose extractAlloca y, Option.map (List.choose extractAlloca) n, res)))
            | MLIROp.SCFOp(SCFOp.While(b, a)) -> Some(MLIROp.SCFOp(SCFOp.While(List.choose extractAlloca b, List.choose extractAlloca a)))
            | MLIROp.SCFOp(SCFOp.For(i, lo, hi, s, b)) -> Some(MLIROp.SCFOp(SCFOp.For(i, lo, hi, s, List.choose extractAlloca b)))
            | other -> Some other
        let stripped = List.choose extractAlloca input.Operations
        let movedAlloca = extracted |> Seq.toList
        Assert.NotEmpty(movedAlloca)
        let rec insertAfterStore ops =
            ops |> List.collect (function
                | MLIROp.MemRefOp(MemRefOp.StoreAligned(_, target, _, _, _, _)) as op when target = viewSSA ->
                    [ op ] @ movedAlloca
                | MLIROp.FuncOp(FuncDef(n, p, r, body, v)) -> [ MLIROp.FuncOp(FuncDef(n, p, r, insertAfterStore body, v)) ]
                | MLIROp.NoUnwindFunction(FuncDef(n, p, r, body, v)) -> [ MLIROp.NoUnwindFunction(FuncDef(n, p, r, insertAfterStore body, v)) ]
                | MLIROp.Block(l, body) -> [ MLIROp.Block(l, insertAfterStore body) ]
                | MLIROp.Region body -> [ MLIROp.Region(insertAfterStore body) ]
                | MLIROp.SCFOp(SCFOp.If(c, y, n, res)) -> [ MLIROp.SCFOp(SCFOp.If(c, insertAfterStore y, Option.map insertAfterStore n, res)) ]
                | MLIROp.SCFOp(SCFOp.While(b, a)) -> [ MLIROp.SCFOp(SCFOp.While(insertAfterStore b, insertAfterStore a)) ]
                | MLIROp.SCFOp(SCFOp.For(i, lo, hi, s, b)) -> [ MLIROp.SCFOp(SCFOp.For(i, lo, hi, s, insertAfterStore b)) ]
                | other -> [ other ])
        let newOperations = insertAfterStore stripped
        Assert.NotEqual<MLIROp list>(input.Operations, newOperations)
        let text = Alex.Dialects.Core.Serialize.moduleToString input.PointerBits input.ModuleName.Value newOperations |> good |> Available
        let updatedCatalog = rebaseCatalog revision newOperations text input.WritableStorage input.Catalog.Value
        let altered = { input with Operations = newOperations; Text = text; Catalog = Some updatedCatalog }
        Assert.Equal("Environment artifact correspondence: Stack environment cell allocation must precede its constructor store.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))

    [<Fact>]
    let ``stack closure cell environment constructor refuses TMemRefStatic capture without borrowed cell origin`` () =
        let revision, input = callEffectsSnapshot.Force()
        let sourceId =
            revision.Nodes.Values
            |> Seq.pick (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(owner, initializers) when node.IsReachable ->
                    let layout = revision.Codata.EnvironmentLayouts[owner]
                    initializers |> List.tryPick (fun (sId, srcId) ->
                        let slot = layout.Slots |> List.find (fun s -> s.Source = sId)
                        match slot.Holds with
                        | CaptureSlotKind.CellView _ -> Some srcId
                        | _ -> None)
                | _ -> None)
        let catalog = input.Catalog.Value
        let emissions =
            catalog.Emissions |> List.map (fun row ->
                if row.Occurrence.Focus.Id = sourceId then
                    match row.Result with
                    | Alex.Traversal.TransferTypes.TRValue ({ Type = TMemRef elem } as value) ->
                        { row with Result = Alex.Traversal.TransferTypes.TRValue { value with Type = TMemRefStatic(1, elem) } }
                    | _ -> failwith "Expected TRValue TMemRef for CellView constructor capture"
                else row)
        let updatedCatalog = Core.WitnessArtifacts.withEmissions emissions catalog |> good
        let altered = { input with Catalog = Some updatedCatalog }
        Assert.Equal("Environment artifact correspondence: Stack environment cell capture lacks its mutable binding or borrowed cell origin.",
                     refusal (fun () -> Snapshot.prepareStackEnvironments altered None))
