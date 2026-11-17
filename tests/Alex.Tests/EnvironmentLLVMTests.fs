module Alex.Tests.EnvironmentLLVMTests

open System
open System.Diagnostics
open System.IO
open Xunit

module LLVM = BackEnd.LLVM.EnvironmentLLVM

// These are observation tests only. They do not admit a source program, link
// native code, or weaken the lazy artifact refusal.
let private diamond =
    String.concat "\n"
        [ "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""
          "target triple = \"x86_64-unknown-linux-gnu\""
          "define i1 @lazy_protocol(i1 %ready) {"
          "entry:"
          "  %cell = alloca i8, i64 2, align 1"
          "  store i1 false, ptr %cell, align 1"
          "  %cached = getelementptr i8, ptr %cell, i32 1"
          "  br i1 %ready, label %hot, label %cold"
          "hot:"
          "  %read = load i1, ptr %cached, align 1"
          "  br label %join"
          "cold:"
          "  store i1 true, ptr %cached, align 1"
          "  br label %join"
          "join:"
          "  %result = phi i1 [ false, %hot ], [ true, %cold ]"
          "  ret i1 %result"
          "}"
          "" ]

let private observe (text: string) =
    let directory = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "..", "..", "artifacts", "llvm-observation", Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    try
        let source, bitcode = Path.Combine(directory, "input.ll"), Path.Combine(directory, "input.bc")
        File.WriteAllText(source, text)
        let start = ProcessStartInfo("opt", UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
        for argument in [ "-passes=no-op-module"; source; "-o"; bitcode ] do
            start.ArgumentList.Add argument
        use child = new Process(StartInfo = start)
        Assert.True(child.Start(), "LLVM fixture assembler did not start")
        let stdout, stderr = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
        let exited = child.WaitForExit 20000
        if not exited then
            child.Kill true
            child.WaitForExit 5000 |> ignore
        Assert.True(exited, "LLVM fixture assembler exceeded 20 seconds")
        let output, errors = stdout.GetAwaiter().GetResult(), stderr.GetAwaiter().GetResult()
        Assert.True(child.ExitCode = 0, sprintf "LLVM fixture is invalid (%d): %s%s" child.ExitCode errors output)
        match LLVM.observe bitcode with
        | Ok image -> image
        | Error reason -> failwith reason
    finally
        Directory.Delete(directory, true)

[<Fact>]
let ``zero initialized native descriptor retains its exact aggregate fields`` () =
    let image = observe "target datalayout = \"e-p:64:64-i64:64-n8:16:32:64-S128\"\ndefine { ptr, ptr, i64, [1 x i64], [1 x i64] } @zero() { ret { ptr, ptr, i64, [1 x i64], [1 x i64] } zeroinitializer }"
    let returned = image.Functions |> List.find (fun fn -> fn.Symbol = "zero") |> _.Instructions |> List.find (fun row -> row.Opcode = 1)
    let value = Assert.Single returned.Operands
    Assert.Equal(Some LLVM.NullPointer, LLVM.field [0] value)
    Assert.Equal(Some LLVM.NullPointer, LLVM.field [1] value)
    for path in [[2]; [3; 0]; [4; 0]] do
        Assert.Equal(Some(LLVM.Integer(64, 0L)), LLVM.field path value)

let private resourceConsumers nested escape =
    let nestedLines = [
        "target datalayout = \"e-p:64:64-i64:64-n8:16:32:64-S128\""
        "declare ptr @acquire()"
        "declare void @release(ptr)"
        "declare void @escape({ptr})"
        "define void @resource() {"
        "  %pointer = call ptr @acquire()"
        "  %nonnull = icmp ne ptr %pointer, null"
        "  %option = insertvalue {i8, {ptr}} undef, ptr %pointer, 1, 0"
        "  %part = extractvalue {i8, {ptr}} %option, 1"
        "  call void @escape({ptr} %part)"
        "  call void @release(ptr %pointer)"
        "  ret void"
        "}" ]
    let flatLines = [
        "target datalayout = \"e-p:64:64-i64:64-n8:16:32:64-S128\""
        "declare ptr @acquire()"
        "declare void @release(ptr)"
        "declare void @escape({i8, ptr})"
        "declare void @tag(i8)"
        "define void @resource() {"
        "  %pointer = call ptr @acquire()"
        "  %nonnull = icmp ne ptr %pointer, null"
        "  %tagged = insertvalue {i8, ptr} undef, i8 1, 0"
        "  %option = insertvalue {i8, ptr} %tagged, ptr %pointer, 1"
        "  %tag = extractvalue {i8, ptr} %option, 0"
        "  call void @tag(i8 %tag)"
        "  %payload = extractvalue {i8, ptr} %option, 1"
        "  call void @release(ptr %payload)"
        (if escape then "  call void @escape({i8, ptr} %option)" else "")
        "  ret void"
        "}" ]
    let text = String.concat "\n" (if nested then nestedLines else flatLines)
    let implementation = (observe text).Functions |> List.find (fun row -> row.Symbol = "resource")
    let call symbol = implementation.Instructions |> List.find (fun row -> row.Callee = Some symbol)
    let comparison = implementation.Instructions |> List.find (fun row -> row.Opcode = 42)
    let owner = typeof<LLVM.Image>.Assembly.GetType("BackEnd.LLVM.EnvironmentArtifacts", true)
    let check = owner.GetMethod("verifyResourceConsumers", Reflection.BindingFlags.Static ||| Reflection.BindingFlags.NonPublic ||| Reflection.BindingFlags.Public)
    Assert.NotNull check
    // Actual IR observation only: these indices confer no source/proof admission.
    check.Invoke(null, [| box (call "acquire").Index; box comparison.Index; box (Set.singleton (call "release").Index); box implementation |]) :?> Result<unit, string>

[<Fact>]
let ``resource aggregate observation permits tag and exact payload extraction`` () =
    match resourceConsumers false false with
    | Ok() -> ()
    | Error reason -> failwith reason

[<Fact>]
let ``resource aggregate observation refuses aggregate escape`` () =
    match resourceConsumers false true with
    | Error reason -> Assert.Equal("Resource lowered opaque pointer escapes its conversion/release inventory.", reason)
    | Ok() -> failwith "An aggregate containing the acquired pointer escaped its conversion/release inventory"

[<Fact>]
let ``resource aggregate observation refuses unresolved subaggregate escape`` () =
    match resourceConsumers true true with
    | Error reason -> Assert.Equal("Resource lowered opaque pointer escapes its conversion/release inventory.", reason)
    | Ok() -> failwith "An unresolved subaggregate containing the acquired pointer escaped its conversion/release inventory"

[<Fact>]
let ``function signature readback retains unused formals result convention and variadic status`` () =
    let image =
        observe (String.concat "\n" [
            "target datalayout = \"e-p:64:64-i64:64-n8:16:32:64-S128\""
            "define fastcc i64 @typed(i64 %unused, i32 %value) { ret i64 7 }"
            "define i32 @variadic(i8 %fixed, ...) { ret i32 0 }"
            "define void @no_result() { ret void }"
            "" ])
    let functionValue name = image.Functions |> List.find (fun value -> value.Symbol = name)
    let integer bits: LLVM.MemoryType = { Kind = 8; IntegerBits = Some bits; Spelling = "i" + string bits }
    let typed = functionValue "typed"
    Assert.Equal(2, typed.ParameterCount)
    Assert.Equal<LLVM.MemoryType list>([integer 64; integer 32], typed.Parameters)
    Assert.Equal(integer 64, typed.Result)
    Assert.Equal(8u, typed.CallingConvention)
    Assert.False typed.Variadic
    let variadic = functionValue "variadic"
    Assert.Equal<LLVM.MemoryType list>([integer 8], variadic.Parameters)
    Assert.Equal(integer 32, variadic.Result)
    Assert.Equal(0u, variadic.CallingConvention)
    Assert.True variadic.Variadic
    let noResult = functionValue "no_result"
    Assert.Empty noResult.Parameters
    let voidType: LLVM.MemoryType = { Kind = 0; IntegerBits = None; Spelling = "void" }
    Assert.Equal(voidType, noResult.Result)
    Assert.Equal(0u, noResult.CallingConvention)
    Assert.False noResult.Variadic

[<Theory>]
[<InlineData("branch-successors")>]
[<InlineData("phi-predecessors")>]
[<InlineData("alloca-element")>]
[<InlineData("gep-element")>]
[<InlineData("alloca-alignment")>]
let ``control and allocation changes remain visible in the observed functions`` change =
    let before, after =
        match change with
        | "branch-successors" -> "br i1 %ready, label %hot, label %cold", "br i1 %ready, label %cold, label %hot"
        | "phi-predecessors" -> "phi i1 [ false, %hot ], [ true, %cold ]", "phi i1 [ false, %cold ], [ true, %hot ]"
        | "alloca-element" -> "alloca i8, i64 2, align 1", "alloca i16, i64 2, align 1"
        | "gep-element" -> "getelementptr i8, ptr %cell, i32 1", "getelementptr i16, ptr %cell, i32 1"
        | "alloca-alignment" -> "alloca i8, i64 2, align 1", "alloca i8, i64 2, align 2"
        | unknown -> failwithf "Unknown observation mutation: %s" unknown
    Assert.Contains(before, diamond)
    let original, changed = observe diamond, observe (diamond.Replace(before, after))
    Assert.NotEqual<LLVM.Function list>(original.Functions, changed.Functions)

[<Fact>]
let ``Boolean literal control retains its width and signed extracted value`` () =
    let original = observe diamond
    let changed = observe (diamond.Replace("store i1 false, ptr %cell", "store i1 true, ptr %cell"))
    Assert.NotEqual<LLVM.Function list>(original.Functions, changed.Functions)
    let initialization (image: LLVM.Image) =
        let functionValue = Assert.Single image.Functions
        functionValue.Instructions
        |> List.find (fun instruction -> instruction.Opcode = 28)
        |> _.Operands
        |> List.head
    Assert.Equal(LLVM.Integer(1, 0L), initialization original)
    Assert.Equal(LLVM.Integer(1, -1L), initialization changed)

[<Fact>]
let ``diamond readback retains exact control memory facts and stable local identities`` () =
    let original, repeated = observe diamond, observe diamond
    Assert.Equal<LLVM.Function list>(original.Functions, repeated.Functions)
    let functionValue = Assert.Single original.Functions
    Assert.Equal("lazy_protocol", functionValue.Symbol)
    Assert.Equal(1, functionValue.ParameterCount)
    Assert.Equal(4, functionValue.Blocks)
    let expectedControl: LLVM.Block list =
        [ { Index = 0; Instructions = [0; 1; 2; 3]; Terminator = 3; Successors = [1; 2] }
          { Index = 1; Instructions = [4; 5]; Terminator = 5; Successors = [3] }
          { Index = 2; Instructions = [6; 7]; Terminator = 7; Successors = [3] }
          { Index = 3; Instructions = [8; 9]; Terminator = 9; Successors = [] } ]
    Assert.Equal<LLVM.Block list>(expectedControl, functionValue.ControlFlow)
    Assert.Equal<int list>([0 .. 9], functionValue.Instructions |> List.map _.Index)
    Assert.Equal<int list>([0; 0; 0; 0; 1; 1; 2; 2; 3; 3], functionValue.Instructions |> List.map _.Block)
    let instructions = functionValue.Instructions
    Assert.Equal(2, instructions[3].Opcode)
    Assert.Equal(2, instructions[5].Opcode)
    Assert.Equal(2, instructions[7].Opcode)
    Assert.Equal(Some(LLVM.Parameter 0), instructions[3].BranchCondition)
    Assert.True(instructions |> List.filter (fun row -> row.Index <> 3) |> List.forall (fun row -> row.BranchCondition.IsNone))
    let incoming: LLVM.PhiIncoming list =
        [ { Value = LLVM.Integer(1, 0L); Predecessor = 1 }
          { Value = LLVM.Integer(1, -1L); Predecessor = 2 } ]
    Assert.Equal<LLVM.PhiIncoming list>(incoming, instructions[8].PhiIncoming)
    Assert.True(instructions |> List.filter (fun row -> row.Index <> 8) |> List.forall (fun row -> row.PhiIncoming.IsEmpty))
    let elementType: LLVM.MemoryType = { Kind = 8; IntegerBits = Some 8; Spelling = "i8" }
    Assert.Equal(Some elementType, instructions[0].MemoryType)
    Assert.Equal(Some elementType, instructions[2].MemoryType)
    Assert.Equal<LLVM.Operand list>([LLVM.Integer(64, 2L)], instructions[0].Operands)
    Assert.Equal<LLVM.Operand list>([LLVM.Computed 0; LLVM.Integer(32, 1L)], instructions[2].Operands)
    Assert.Equal(1, instructions[0].Alignment)
    Assert.Equal(Some 0u, instructions[0].AddressSpace)
    Assert.Equal(Some 0u, instructions[2].AddressSpace)
    Assert.Equal(None, instructions[0].InBounds)
    Assert.Equal(Some false, instructions[2].InBounds)

[<Fact>]
let ``scalar pointer address space and inbounds are actual LLVM observations`` () =
    let source =
        diamond.Replace("alloca i8, i64 2, align 1", "alloca i8, i64 2, align 1, addrspace(3)")
               .Replace("ptr %", "ptr addrspace(3) %")
               .Replace("getelementptr i8", "getelementptr inbounds i8")
    let functionValue = (observe source).Functions |> Assert.Single
    let allocation = functionValue.Instructions |> List.find (fun row -> row.Opcode = 26)
    let address = functionValue.Instructions |> List.find (fun row -> row.Opcode = 29)
    Assert.Equal(Some 3u, allocation.AddressSpace)
    Assert.Equal(Some 3u, address.AddressSpace)
    Assert.Equal(Some true, address.InBounds)
    let elementType: LLVM.MemoryType = { Kind = 8; IntegerBits = Some 8; Spelling = "i8" }
    Assert.Equal(Some elementType, address.MemoryType)

[<Fact>]
let ``inline assembly termination retains its actual effect and calling convention`` () =
    let asm, constraints, number, status = BackEnd.LLVM.RequirementRealization.linuxFailureExit
    let text = sprintf "target triple = \"x86_64-unknown-linux-gnu\"\ndefine void @stop() {\n  %%result = call i64 asm sideeffect \"%s\", \"%s\"(i64 %d, i64 %d)\n  unreachable\n}\n" asm constraints number status
    let image = observe text
    Assert.Equal("x86_64-unknown-linux-gnu", image.TargetTriple)
    let call = (Assert.Single image.Functions).Instructions |> List.find (fun row -> row.Opcode = 45)
    Assert.Equal(Some(LLVM.InlineAssembly(asm, constraints, true, false, 0, false)), call.CallTarget)
    Assert.Equal<LLVM.Operand list>([LLVM.Integer(64, number); LLVM.Integer(64, status)], call.Operands)

[<Fact>]
let ``vector pointer GEP retains its source type without a scalar address space`` () =
    let source =
        String.concat "\n"
            [ "target datalayout = \"e-p:64:64-i64:64-n8:16:32:64-S128\""
              "define <2 x ptr> @vector_gep(<2 x ptr> %base) {"
              "entry:"
              "  %field = getelementptr i8, <2 x ptr> %base, <2 x i64> <i64 1, i64 2>"
              "  ret <2 x ptr> %field"
              "}"
              "" ]
    let functionValue = (observe source).Functions |> Assert.Single
    let address = functionValue.Instructions |> List.find (fun row -> row.Opcode = 29)
    let elementType: LLVM.MemoryType = { Kind = 8; IntegerBits = Some 8; Spelling = "i8" }
    Assert.Equal(Some elementType, address.MemoryType)
    Assert.Equal(None, address.AddressSpace)
    Assert.Equal(Some false, address.InBounds)
