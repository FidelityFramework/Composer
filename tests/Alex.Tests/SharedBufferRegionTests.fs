/// Composer#117 (Farscape#205/#206): the Linux CPU LLVM leg realizes Alex#59's
/// shared-buffer region declarations and calls, and the artifact boundary
/// consumes the five FS9220-FS9223 placement claims with their source
/// UNSAT(H and not C), SAT(H) and per-conjunct SAT(not C_i) receipts.
module Alex.Tests.SharedBufferRegionTests

open System
open System.IO
open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

let private good = function Ok value -> value | Error reason -> failwith reason

let private target output =
    { NativeTools = Composer.Hosting.ManagedTools.create (); Timing = Core.Timing.silent (); OutputPath = output; IntermediatesDir = None
      SolverObserver = Core.Observation.emptyObserver ()
      TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
      PlatformOS = Some "linux"; RuntimeModel = Some RuntimeModel.Libc; DeploymentMode = Core.Types.Dialects.Console
      EmitIntermediateOnly = false; ExternLibraries = Set.empty; NativeLink = NativeLinkOptions.Empty
      EmbeddedTarget = None; XtensaTarget = None; Deploy = false }

/// Source platform authority: one view-backed `shared_mmap` space and the
/// `ring_schema` buffer the placement names (clef#159 fixture vocabulary).
let private authority = """module WriteAuthority
type WidthDeclaration = { Name: string; Bits: int }
type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }
type TargetCore = { Arch: string; Os: string; Runtime: string; Triple: string; Endianness: string; WordSizeBits: int; Widths: WidthDeclaration array; Representations: Representation array }
type MemorySpace = { Name: string; Kind: string; Capacity: int; Alignment: int; Granularity: int; Growth: string; Access: string; Base: int option; Notes: string; MapKind: string; Since: string; Until: string }
type ProgramLifetimeSpaces = { Immutable: string; Mutable: string option }
type Contract = { Floor: int; AtMost: string }
type Endpoint = { Name: string; Location: string; Address: string; Contracts: Contract array }
type BoundarySurface = { Endpoints: Endpoint array }
type BufferSchema = { Name: string; Schema: string; Capacity: int; Framing: string; Delimiter: int; TrimDelimiter: bool; Space: string; Lifetime: string; Access: string; Slot: int }
type PlatformDescription = { Id: string; Core: TargetCore option; Spaces: MemorySpace array; ProgramLifetime: ProgramLifetimeSpaces option; Surfaces: BoundarySurface array; Buffers: BufferSchema array }
let rodata = { Name = "rodata"; Kind = "rodata"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = "fixed"; Access = "r"; Base = None; Notes = ""; MapKind = ""; Since = ""; Until = "" }
let write = { Name = "write"; Location = "syscall-number"; Address = "1"; Contracts = [| { Floor = -4095; AtMost = "count" } |] }
let description = { Id = "intrinsic-write-test"
                    Core = Some { Arch = "x86_64"; Os = "linux"; Runtime = "libc"; Triple = "x86_64-unknown-linux-gnu"; Endianness = "little"; WordSizeBits = 64; Widths = [| { Name = "Pointer"; Bits = 64 }; { Name = "Register"; Bits = 64 } |]; Representations = [| { Name = "octet"; Capability = "native"; Family = "uint"; Bits = 8; MinMagnitude = "0"; MaxMagnitude = "255"; Boundary = "wrap" }; { Name = "signed32"; Capability = "native"; Family = "int"; Bits = 32; MinMagnitude = "-2147483648"; MaxMagnitude = "2147483647"; Boundary = "wrap" }; { Name = "signed64"; Capability = "native"; Family = "int"; Bits = 64; MinMagnitude = "-9223372036854775808"; MaxMagnitude = "9223372036854775807"; Boundary = "wrap" }; { Name = "unsigned32"; Capability = "native"; Family = "uint"; Bits = 32; MinMagnitude = "0"; MaxMagnitude = "4294967295"; Boundary = "wrap" }; { Name = "unsigned64"; Capability = "native"; Family = "uint"; Bits = 64; MinMagnitude = "0"; MaxMagnitude = "18446744073709551615"; Boundary = "wrap" } |] }
                    Spaces = [| rodata; { Name = "shared_mmap"; Kind = "view-backed"; Capacity = 65536; Alignment = 16; Granularity = 16; Growth = "fixed"; Access = "rw"; Base = None; Notes = ""; MapKind = ""; Since = ""; Until = "" } |]; ProgramLifetime = Some { Immutable = "rodata"; Mutable = None }; Surfaces = [| { Endpoints = [| write |] } |]; Buffers = [| { Name = "ring_schema"; Schema = "RingSlot"; Capacity = 4096; Framing = "fixed"; Delimiter = -1; TrimDelimiter = false; Space = "shared_mmap"; Lifetime = "scope"; Access = "rw"; Slot = 0 } |] }
"""

let private program = """module SharedBufferFixture

type Signedness = Signed | Unsigned
type TypeRef = Integer of Signedness * int | Bool | Pointer of int | Void
type PassBy = Value | Reference
type CallConv = | CDecl
type Transfer = | Borrowed | Undeclared
type ParameterInfo = { Name: string; Type: TypeRef; PassBy: PassBy }
type FunctionDescriptor = { CName: string; Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv; OwnershipTransfer: Transfer }

type BitFieldDescriptor = { Name: string; Position: int; Width: int; Access: string }
type FieldDescriptor = { Name: string; Offset: int; Repr: string; Count: int; Access: string; BitFields: BitFieldDescriptor array; Documentation: string option }
type PeripheralLayout = { Size: int; Alignment: int; Fields: FieldDescriptor array }
type StructDescriptor = { Name: string; Layout: PeripheralLayout; MayAlias: bool; Documentation: string option }
type MemorySpaceDescriptor = {
    Space: string
    MemoryRegion: string
    Access: string
    ByteOrder: string
    ElementSize: int
    ElementCount: int
    RegionByteExtent: int
    RegionAlignment: int
    RegionLifetimeDepth: int
    LibraryRetentionDepth: int
}
type ViewLayoutDescriptor = { Schema: string; Element: string; Alignment: int; Access: string }
type SharedBufferPlacement = {
    Name: string
    SpaceDescriptor: MemorySpaceDescriptor
    SpaceOffset: int
    StructLayout: StructDescriptor
    ViewLayout: ViewLayoutDescriptor
    MeasuredElementSize: int
    LayoutAlignment: int
    LayoutByteOrder: string
    HasRawPointerFields: bool
    HasVerifiedExports: bool
    MappedDepth: int
    FirstUseDepth: int
    LastUseDepth: int
    LibraryRetentionEndDepth: int
    UnmapDepth: int
    LeakedAtExit: bool
    ConcurrentClefMutation: bool
    LibraryMutatesBuffer: bool
    OverlappingMutableShare: bool
    MaxAccessedElementIndex: int
}
type SharedBufferRegionDescriptor = {
    Placement: string
    Acquire: string
    Release: string option
    Sync: string array
    ForeignUses: string array
}

type RingSlot = { Seq: int; mutable Payload: int }

let ringLayoutDescriptor: Expr<StructDescriptor> = <@ {
    Name = "RingSlot"
    Layout = {
        Size = 8
        Alignment = 4
        Fields = [|
            { Name = "Seq"; Offset = 0; Repr = "i32"; Count = 1; Access = "rw"; BitFields = [||]; Documentation = None }
            { Name = "Payload"; Offset = 4; Repr = "i32"; Count = 1; Access = "rw"; BitFields = [||]; Documentation = None }
        |]
    }
    MayAlias = false
    Documentation = None
} @>

let ringPlacementDescriptor: Expr<SharedBufferPlacement> = <@ {
    Name = "ring_slot"
    SpaceDescriptor = {
        Space = "shared_mmap"
        MemoryRegion = "dma"
        Access = "ExclusiveMutable"
        ByteOrder = "little"
        ElementSize = 8
        ElementCount = 16
        RegionByteExtent = 128
        RegionAlignment = 16
        RegionLifetimeDepth = 2
        LibraryRetentionDepth = 3
    }
    SpaceOffset = 0
    StructLayout = {
        Name = "RingSlot"
        Layout = {
            Size = 8
            Alignment = 4
            Fields = [|
                { Name = "Seq"; Offset = 0; Repr = "i32"; Count = 1; Access = "rw"; BitFields = [||]; Documentation = None }
                { Name = "Payload"; Offset = 4; Repr = "i32"; Count = 1; Access = "rw"; BitFields = [||]; Documentation = None }
            |]
        }
        MayAlias = false
        Documentation = None
    }
    ViewLayout = {
        Schema = "ring_schema"
        Element = "i32"
        Alignment = 4
        Access = "rw"
    }
    MeasuredElementSize = 8
    LayoutAlignment = 4
    LayoutByteOrder = "little"
    HasRawPointerFields = false
    HasVerifiedExports = true
    MappedDepth = 1
    FirstUseDepth = 2
    LastUseDepth = 3
    LibraryRetentionEndDepth = 4
    UnmapDepth = 5
    LeakedAtExit = false
    ConcurrentClefMutation = false
    LibraryMutatesBuffer = false
    OverlappingMutableShare = false
    MaxAccessedElementIndex = 15
} @>

let ringRegionDescriptor: Expr<SharedBufferRegionDescriptor> = <@ {
    Placement = "ring_slot"
    Acquire = "SharedBufferFixture.mmapRing"
    Release = Some "SharedBufferFixture.munmapRing"
    Sync = [| "SharedBufferFixture.msyncRing" |]
    ForeignUses = [| "SharedBufferFixture.ringKick" |]
} @>

[<FidelityExtern("c", "mmap_ring")>]
let mmapRing (fd: int) : RingSlot = NativeDefault.zeroed ()
let mmapRingDescriptor: Expr<FunctionDescriptor> = <@ {
    CName = "mmap_ring"
    Parameters = [| { Name = "fd"; Type = Integer (Signed, 32); PassBy = Value } |]
    ReturnType = Pointer 64; CallingConvention = CDecl; OwnershipTransfer = Undeclared } @>

[<FidelityExtern("c", "msync_ring")>]
let msyncRing (slot: RingSlot) : unit = NativeDefault.zeroed ()
let msyncRingDescriptor: Expr<FunctionDescriptor> = <@ {
    CName = "msync_ring"
    Parameters = [| { Name = "slot"; Type = Pointer 64; PassBy = Value } |]
    ReturnType = Void; CallingConvention = CDecl; OwnershipTransfer = Undeclared } @>

[<FidelityExtern("c", "ring_kick")>]
let ringKick (slot: RingSlot) : unit = NativeDefault.zeroed ()
let ringKickDescriptor: Expr<FunctionDescriptor> = <@ {
    CName = "ring_kick"
    Parameters = [| { Name = "slot"; Type = Pointer 64; PassBy = Value } |]
    ReturnType = Void; CallingConvention = CDecl; OwnershipTransfer = Undeclared } @>

[<FidelityExtern("c", "munmap_ring")>]
let munmapRing (slot: RingSlot) : unit = NativeDefault.zeroed ()
let munmapRingDescriptor: Expr<FunctionDescriptor> = <@ {
    CName = "munmap_ring"
    Parameters = [| { Name = "slot"; Type = Pointer 64; PassBy = Value } |]
    ReturnType = Void; CallingConvention = CDecl; OwnershipTransfer = Undeclared } @>

[<EntryPoint>]
let main _ =
    let slot = mmapRing 3
    slot.Payload <- 1080
    let projected = slot.Seq + slot.Payload
    msyncRing slot
    ringKick slot
    munmapRing slot
    if projected = 0 then 0 else 1
"""

let private formatDiagnostics (diagnostics: Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic list) =
    diagnostics |> List.map (fun d -> sprintf "%s: %s" d.Code d.Message) |> String.concat "; "

/// Check the fixture as a real project: a libc platform library owning the
/// description, and the executable that maps, writes, kicks, reads, syncs and releases.
let private checkFixture () =
    let root = Path.Combine(Fixtures.scratchRoot, "composer-shared-buffer-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory root |> ignore
    try
        let write name (text: string) = File.WriteAllText(Path.Combine(root, name), text)
        write "Platform.clef" authority
        write "Main.clef" program
        write "Platform.fidproj" "[package]\nname = \"Platform\"\n[compilation]\ntarget = \"cpu\"\n[build]\noutput_kind = \"library\"\nsources = [\"Platform.clef\"]\n[platform]\nruntime_model = \"libc\"\ndescription = \"WriteAuthority.description\"\n"
        write "App.fidproj" "[package]\nname = \"App\"\n[compilation]\ntarget = \"cpu\"\nmemory_model = \"stack_only\"\n[build]\noutput_kind = \"executable\"\nsources = [\"Main.clef\"]\n[dependencies]\nplatform = { path = \"Platform.fidproj\" }\n"
        let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject (Path.Combine(root, "App.fidproj")) |> good
        Assert.False(Clef.Compiler.NativeService.hasErrors checkedProject.CheckResult,
                     sprintf "Shared-buffer fixture checking failed: %s" (formatDiagnostics checkedProject.CheckResult.Diagnostics))
        checkedProject.CheckResult.Graph
    finally
        if Directory.Exists root then Directory.Delete(root, true)

let private fixture = lazy (
    let revision = Fixtures.publish (checkFixture ())
    Assert.Equal(62, Fidelity.PSG.Revision.Schema)
    Assert.Equal(Fidelity.PSG.Revision.Schema, revision.Header.Schema)
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    let source = Core.ProofDispatch.dischargeSource revision None |> good
    let selected =
        Core.Witnessing.witnessSelective revision Core.Types.Dialects.CPU None (Some source) None
        |> Result.mapError (fun refusal -> refusal.Reason) |> good
    let input = selected.Outcome.Input
    let catalog = input.Catalog.Value
    let proof = catalog.Proof.Value
    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
    revision, { input with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } }, source)

let rec private flatten op =
    match op with
    | MLIROp.FuncOp(FuncDef(_, _, _, body, _))
    | MLIROp.NoUnwindFunction(FuncDef(_, _, _, body, _))
    | MLIROp.Block(_, body)
    | MLIROp.Region body -> op :: (body |> List.collect flatten)
    | MLIROp.SCFOp(SCFOp.If(_, t, e, _)) -> op :: ((t @ Option.defaultValue [] e) |> List.collect flatten)
    | MLIROp.SCFOp(SCFOp.While(b, a)) -> op :: ((b @ a) |> List.collect flatten)
    | MLIROp.SCFOp(SCFOp.For(_, _, _, _, b)) -> op :: (b |> List.collect flatten)
    | _ -> [ op ]

let rec private replaceOperation target replacement op =
    match op with
    | o when o = target -> replacement
    | MLIROp.FuncOp(FuncDef(name, ps, rs, body, vis)) ->
        MLIROp.FuncOp(FuncDef(name, ps, rs, List.map (replaceOperation target replacement) body, vis))
    | MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body, vis)) ->
        MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, List.map (replaceOperation target replacement) body, vis))
    | MLIROp.Block(label, body) ->
        MLIROp.Block(label, List.map (replaceOperation target replacement) body)
    | MLIROp.Region body ->
        MLIROp.Region(List.map (replaceOperation target replacement) body)
    | o -> o

let private declarationOf (input: BackEndInput) symbol =
    input.Operations |> List.collect flatten |> List.find (function
        | MLIROp.FuncOp(BoundaryFuncDecl(imported, _, _)) -> imported.Symbol = symbol
        | _ -> false)

let private callOf (revision: Fidelity.PSG.Revision) (input: BackEndInput) symbol =
    input.Operations |> List.collect flatten |> List.find (function
        | MLIROp.BoundaryBufferCall(site, _, _, _, _) ->
            match revision.Emission.Boundary.Calls.TryFind site with
            | Some call ->
                revision.Emission.Boundary.Imports.TryFind call.Import |> Option.exists (fun imported -> imported.Symbol = symbol)
            | None -> false
        | _ -> false)

let private withRevision (input: BackEndInput) (revision: Fidelity.PSG.Revision) =
    { input with Catalog = Some { input.Catalog.Value with Scope = Alex.Correspondence.beginWholeGraphWitness revision } }

[<Fact>]
let ``source dispatch retains SAT(H) and every SAT(not C_i) for the five FS9220-FS9223 placement claims`` () =
    let revision, _, source = fixture.Force()
    let shared =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with
            | Fidelity.PSG.ObligationBody.SharedBufferPlacementObligation placement -> Some(info, placement)
            | _ -> None)
    Assert.Equal(5, shared.Length)
    for info, placement in shared do
        let anchored (evidence: Core.Types.WitnessArtifacts.ProofStageEvidence) =
            evidence.Outcomes |> List.filter (fun outcome -> outcome.Anchor = info.Id)
        Assert.Equal("unsat", (Assert.Single(anchored source.Evidence)).Verdict)
        Assert.Equal("sat", (Assert.Single(source.Premises |> List.collect anchored)).Verdict)
        let clauses = source.NonVacuity |> List.collect anchored
        Assert.Equal((BAREWire.Platform.Obligations.conclusionConjuncts placement).Length, clauses.Length)
        Assert.All(clauses, fun outcome -> Assert.Equal("sat", outcome.Verdict))

[<Fact>]
let ``LLVM leg realizes region acquisition, foreign-use, sync and release with byte-addressed StructDescriptor views`` () =
    let revision, input, _ = fixture.Force()
    let context = target "unused"
    BackEnd.LLVM.BoundaryAdmission.validate input context |> good
    let commonRegion =
        input.Catalog.Value.Regions
        |> List.filter (fun r -> r.Region.Flavor = Fidelity.PSG.WitnessRegionKind.Common)
        |> Assert.Single
    Assert.Equal(5, commonRegion.ConsumedClaims.Length)
    Assert.All(commonRegion.ConsumedClaims, fun claim -> Assert.False(claim.Reusable))
    let render op = BackEnd.LLVM.Lowering.boundaryBufferRenderer context input op |> good

    Assert.Equal("llvm.func @mmap_ring(i32) -> !llvm.ptr", render (declarationOf input "mmap_ring"))
    Assert.Equal("llvm.func @ring_kick(!llvm.ptr) -> ()", render (declarationOf input "ring_kick"))
    Assert.Equal("llvm.func @msync_ring(!llvm.ptr) -> ()", render (declarationOf input "msync_ring"))
    Assert.Equal("llvm.func @munmap_ring(!llvm.ptr) -> ()", render (declarationOf input "munmap_ring"))

    let acquire = render (callOf revision input "mmap_ring")
    Assert.Contains("llvm.call @mmap_ring", acquire)
    Assert.Contains(") -> !llvm.ptr", acquire)
    Assert.Contains("llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>", acquire)
    Assert.Contains("_extent = arith.constant 8 : i64", acquire)
    Assert.Contains("to memref<8xi8>", acquire)
    let sync = render (callOf revision input "msync_ring")
    Assert.Contains("memref<8xi8> to !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>", sync)
    Assert.Contains("llvm.extractvalue", sync)
    Assert.Contains("llvm.call @msync_ring(", sync)

    let directory = Path.Combine(Fixtures.scratchRoot, "composer-shared-buffer-llvm-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let assembleBitcode name (llContent: string) =
            let llFile = Path.Combine(directory, name + ".ll")
            let bcFile = Path.Combine(directory, name + ".bc")
            File.WriteAllText(llFile, llContent)
            let tripleFlag = if llContent.Contains("target datalayout =") then "" else "-mtriple=x86_64-unknown-linux-gnu "
            let psi = Diagnostics.ProcessStartInfo("opt", sprintf "%s-passes=no-op-module %s -o %s" tripleFlag llFile bcFile,
                                                   UseShellExecute = false, RedirectStandardError = true)
            use opt = Diagnostics.Process.Start psi
            let err = opt.StandardError.ReadToEnd()
            opt.WaitForExit()
            Assert.True((opt.ExitCode = 0), err)
            bcFile

        let mlirPath = Path.Combine(directory, "module.mlir")
        let llPath = Path.Combine(directory, "lowered.ll")
        File.WriteAllText(mlirPath, BackEnd.LLVM.Lowering.renderTargetModule context input input.Operations |> good)
        BackEnd.LLVM.Lowering.lowerToLLVM mlirPath llPath "x86_64-unknown-linux-gnu" (Some 64) |> good
        let llText = File.ReadAllText(llPath)
        let bcPath = assembleBitcode "lowered" llText
        let plan = BackEnd.LLVM.EnvironmentArtifacts.prepareBoundaryBuffers input |> good |> Option.get
        Assert.Equal(5, (BackEnd.LLVM.EnvironmentArtifacts.boundaryBufferSharedClaims plan).Count)
        let evidence = BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode bcPath plan |> good
        let roles = evidence.Calls |> Array.choose (fun call -> call.SharedBuffer |> Option.map _.Role) |> Array.sort
        Assert.Equal<string array>([| "acquisition"; "foreign-use"; "release"; "sync" |], roles)
        for call in evidence.Calls do
            let shared = call.SharedBuffer.Value
            Assert.Equal("ring_slot", shared.Placement)
            Assert.Equal(8, shared.Size)
            Assert.Equal(4, shared.Alignment)
            Assert.Equal("little", shared.ByteOrder)
            Assert.Equal(5, shared.Obligations.Length)

        // Bitcode negative 1: big-endian artifact DataLayout is refused against a little-endian placement.
        let bigLlText =
            if llText.Contains("target datalayout = \"e-") then
                llText.Replace("target datalayout = \"e-", "target datalayout = \"E-")
            else
                llText.Replace("source_filename = \"LLVMDialectModule\"", "source_filename = \"LLVMDialectModule\"\ntarget datalayout = \"E-m:e-i64:64-n8:16:32:64-S128\"")
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode (assembleBitcode "big" bigLlText) plan with
        | Error reason -> Assert.Contains("Shared-buffer placement byte order differs from the artifact data layout endianness.", reason)
        | Ok _ -> failwith "Expected verifyBoundaryBufferBitcode to refuse mismatched bitcode endianness"

        // Bitcode negative 2: replacing the sync call's extracted region pointer with another non-null pointer is refused.
        let forgedPtrLlText =
            Text.RegularExpressions.Regex.Replace(llText, @"call void @msync_ring\(ptr %[^)]+\)", "call void @msync_ring(ptr @__forged_region)")
            + "\n@__forged_region = internal global i64 0, align 8\n"
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode (assembleBitcode "forged-ptr" forgedPtrLlText) plan with
        | Error reason -> Assert.Contains("Shared-buffer consumer call operand does not extract the aligned pointer of its acquisition descriptor.", reason)
        | Ok _ -> failwith "Expected verifyBoundaryBufferBitcode to refuse a consumer call with a forged non-null pointer"

        // Bitcode negative 3: swapping msync_ring after munmap_ring violates acquisition-before-use-before-release bracketing.
        let syncMatch = Text.RegularExpressions.Regex.Match(llText, @"call void @msync_ring\(ptr %[^)]+\)")
        let unmapMatch = Text.RegularExpressions.Regex.Match(llText, @"call void @munmap_ring\(ptr %[^)]+\)")
        Assert.True(syncMatch.Success && unmapMatch.Success)
        let swappedOrderLlText =
            llText
                .Replace(syncMatch.Value, "__SWAP_PLACEHOLDER__")
                .Replace(unmapMatch.Value, syncMatch.Value)
                .Replace("__SWAP_PLACEHOLDER__", unmapMatch.Value)
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode (assembleBitcode "swapped-order" swappedOrderLlText) plan with
        | Error reason -> Assert.Contains("Shared-buffer region call order in bitcode violates acquisition-before-use-before-release bracketing.", reason)
        | Ok _ -> failwith "Expected verifyBoundaryBufferBitcode to refuse sync-after-release ordering in bitcode"

        // Bitcode negative 4: shifting a projection GEP offset outside the settled field offsets (4 -> 6) is refused.
        let badOffsetLlText =
            Text.RegularExpressions.Regex.Replace(llText, @"getelementptr i8, ptr (%[^\s,]+), i(32|64) 4", "getelementptr i8, ptr $1, i$2 6")
        Assert.False((llText = badOffsetLlText))
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode (assembleBitcode "bad-offset" badOffsetLlText) plan with
        | Error reason -> Assert.Contains("Shared-buffer lowered projection load or store count, ordering, width or field byte offset differs from its settled StructDescriptor account.", reason)
        | Ok _ -> failwith "Expected verifyBoundaryBufferBitcode to refuse an out-of-layout field byte offset"

        // Bitcode negative 5: mutating getelementptr i8 to getelementptr i32 on a non-zero offset projection GEP is refused fail-closed.
        let badElemGepLlText =
            Text.RegularExpressions.Regex.Replace(llText, @"getelementptr i8, ptr (%[^\s,]+), i(32|64) 4", "getelementptr i32, ptr $1, i$2 4")
        Assert.False((llText = badElemGepLlText))
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode (assembleBitcode "bad-elem-gep" badElemGepLlText) plan with
        | Error reason -> Assert.Contains("Shared-buffer lowered projection pointer derivation or instruction use is not a byte-addressed region field access.", reason)
        | Ok _ -> failwith "Expected verifyBoundaryBufferBitcode to refuse a non-i8 element GEP on a shared-buffer region"
    finally
        if Directory.Exists directory then Directory.Delete(directory, true)

    // The artifact proof consumes every placement claim exactly once.
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Fact>]
let ``LLVM leg refuses changed region carriers, roles and unaccounted claims`` () =
    let revision, input, _ = fixture.Force()
    let context = target "unused"

    // 1. Acquisition view extent changed from the settled 8-byte StructDescriptor (hits Lowering.fs acquisition extent check).
    match callOf revision input "mmap_ring" with
    | MLIROp.BoundaryBufferCall(site, arguments, slots, absences, [ result ]) as original ->
        let widened =
            match result.Type with
            | TStruct(fields, Some bytes) -> TStruct(fields, Some { bytes with Size = 16 })
            | _ -> failwith "Expected a settled TStruct acquisition carrier"
        let mutated = MLIROp.BoundaryBufferCall(site, arguments, slots, absences, [ { result with Type = widened } ])
        let mutatedInput = { input with Operations = List.map (replaceOperation original mutated) input.Operations }
        match BackEnd.LLVM.Lowering.boundaryBufferRenderer context mutatedInput mutated with
        | Error reason -> Assert.Contains("the shared-buffer region acquisition result differs from its settled StructDescriptor carrier", reason)
        | Ok text -> failwithf "Expected widened acquisition extent refusal, realized:\n%s" text
    | _ -> Assert.Fail("Expected BoundaryBufferCall with one result for mmap_ring")

    // 2. Consumer call passed a different SSA of the same TStruct type (swapped region identity) is refused.
    match callOf revision input "msync_ring" with
    | MLIROp.BoundaryBufferCall(site, [ region ], slots, absences, results) as original ->
        let swapped = MLIROp.BoundaryBufferCall(site, [ { region with SSA = V(999999, 0) } ], slots, absences, results)
        let swappedInput = { input with Operations = List.map (replaceOperation original swapped) input.Operations }
        match BackEnd.LLVM.Lowering.boundaryBufferRenderer context swappedInput swapped with
        | Error reason -> Assert.Contains("a shared-buffer region operand changed its settled StructDescriptor memref carrier", reason)
        | Ok text -> failwithf "Expected swapped region SSA refusal, realized:\n%s" text
    | _ -> Assert.Fail("Expected BoundaryBufferCall with one region argument for msync_ring")

    // 3. A view use that copies (Copies = 1) is refused with the exact non-zero copy diagnostic.
    let boundary = revision.Emission.Boundary
    let viewId, viewUse = boundary.SharedBufferViewUses |> Map.toList |> List.exactlyOne
    let copied = { revision with Emission = { revision.Emission with Boundary = { boundary with SharedBufferViewUses = Map.ofList [ viewId, { viewUse with Copies = 1 } ] } } }
    match BackEnd.LLVM.Lowering.boundaryBufferRenderer context (withRevision input copied) (callOf revision input "msync_ring") with
    | Error reason -> Assert.Contains("has non-zero Copies = 1", reason)
    | Ok text -> failwithf "Expected non-zero-copy refusal, realized:\n%s" text

    // 4. Withdrawing a cited FS9222 claim from CurrentClaims is refused by both prepareBoundaryBuffers and withConsumedClaims.
    let withdrawn = { revision with CurrentClaims = revision.CurrentClaims.Remove viewUse.LifetimeObligation }
    match BackEnd.LLVM.EnvironmentArtifacts.prepareBoundaryBuffers (withRevision input withdrawn) with
    | Error reason -> Assert.Contains("lacks valid shared-buffer obligations in CurrentClaims", reason)
    | Ok _ -> failwith "Expected prepareBoundaryBuffers to refuse a withdrawn shared-buffer claim"
    match Core.WitnessArtifacts.withConsumedClaims (withRevision input withdrawn).Catalog.Value with
    | Error reason -> Assert.Contains("shared-buffer placement consumption differs from the exact current required claims", reason)
    | Ok _ -> failwith "Expected withConsumedClaims to refuse a withdrawn shared-buffer claim"

    // 5. Dropping a shared-buffer obligation's SAT(not C_i) conjunct receipt causes ArtifactProof.prepare to refuse.
    let _, _, source = fixture.Force()
    let lifetimeId = revision.CurrentClaims[viewUse.LifetimeObligation].Id
    let sharedClauseIndex =
        source.NonVacuity
        |> List.findIndex (fun ev -> ev.Outcomes |> List.exists (fun o -> o.Anchor = lifetimeId))
    let withoutSharedClause =
        source.NonVacuity
        |> List.mapi (fun idx ev -> idx, ev)
        |> List.choose (fun (idx, ev) -> if idx = sharedClauseIndex then None else Some ev)
    let truncatedSource =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            source.Revision,
            source.Obligations,
            source.Query,
            source.Evidence,
            source.Premises,
            withoutSharedClause)
    let catalog = input.Catalog.Value
    let truncatedInput =
        { input with
            Catalog = Some { catalog with Proof = Some { catalog.Proof.Value with Source = Some truncatedSource } } }
    match BackEnd.LLVM.ArtifactProof.prepare truncatedInput with
    | Error reason -> Assert.Contains("PSG conditional discharge lacks exact non-vacuity evidence", reason)
    | Ok _ -> failwith "Expected ArtifactProof.prepare to refuse a missing shared-buffer SAT(not C_i) receipt"

    // 6. Tampering with the QuerySha256 of a shared-buffer SAT(not C_i) conjunct receipt is refused.
    let tamperedNonVacuity =
        source.NonVacuity
        |> List.mapi (fun idx ev ->
            if idx = sharedClauseIndex then { ev with QuerySha256 = String.replicate 64 "0" }
            else ev)
    let tamperedSource =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            source.Revision,
            source.Obligations,
            source.Query,
            source.Evidence,
            source.Premises,
            tamperedNonVacuity)
    let tamperedInput =
        { input with
            Catalog = Some { catalog with Proof = Some { catalog.Proof.Value with Source = Some tamperedSource } } }
    match BackEnd.LLVM.ArtifactProof.prepare tamperedInput with
    | Error reason -> Assert.Contains("PSG conditional discharge lacks exact non-vacuity evidence", reason)
    | Ok _ -> failwith "Expected ArtifactProof.prepare to refuse a tampered shared-buffer SAT(not C_i) query hash"

    // 7. Tampering with the QuerySha256 of a shared-buffer SAT(H) premise receipt is refused.
    let sharedPremiseIndex =
        source.Premises
        |> List.findIndex (fun ev -> ev.Outcomes |> List.exists (fun o -> o.Anchor = lifetimeId))
    let tamperedPremises =
        source.Premises
        |> List.mapi (fun idx ev ->
            if idx = sharedPremiseIndex then { ev with QuerySha256 = String.replicate 64 "0" }
            else ev)
    let tamperedPremiseSource =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            source.Revision,
            source.Obligations,
            source.Query,
            source.Evidence,
            tamperedPremises,
            source.NonVacuity)
    let tamperedPremiseInput =
        { input with
            Catalog = Some { catalog with Proof = Some { catalog.Proof.Value with Source = Some tamperedPremiseSource } } }
    match BackEnd.LLVM.ArtifactProof.prepare tamperedPremiseInput with
    | Error reason -> Assert.Contains("PSG conditional discharge lacks exact satisfiable-premise evidence", reason)
    | Ok _ -> failwith "Expected ArtifactProof.prepare to refuse a tampered shared-buffer SAT(H) premise query hash"

[<Fact>]
let ``shared-buffer region compiles links proves ELF receipt and executes zero-copy read write foreign-use sync and release`` () =
    let directory = Path.Combine(Fixtures.scratchRoot, "composer-shared-buffer-e2e-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let ringShimLlvmIr =
            String.concat "\n" [
                "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""
                "target triple = \"x86_64-unknown-linux-gnu\""
                ""
                "@ring_backing = internal global [2 x i32] [i32 52, i32 0], align 16"
                "@ring_kicked = internal global i32 0, align 4"
                "@ring_synced = internal global i32 0, align 4"
                ""
                "declare void @_exit(i32)"
                ""
                "define ptr @mmap_ring(i32 %fd) nounwind {"
                "entry:"
                "  ret ptr @ring_backing"
                "}"
                ""
                "define void @msync_ring(ptr %slot) nounwind {"
                "entry:"
                "  %ok_ptr = icmp eq ptr %slot, @ring_backing"
                "  %payload_ptr = getelementptr inbounds i8, ptr %slot, i64 4"
                "  %payload = load i32, ptr %payload_ptr, align 4"
                "  %ok_payload = icmp eq i32 %payload, 1080"
                "  %ok = and i1 %ok_ptr, %ok_payload"
                "  br i1 %ok, label %ok_sync, label %fail"
                "ok_sync:"
                "  store i32 1, ptr @ring_synced, align 4"
                "  ret void"
                "fail:"
                "  call void @_exit(i32 91)"
                "  ret void"
                "}"
                ""
                "define void @ring_kick(ptr %slot) nounwind {"
                "entry:"
                "  %ok_ptr = icmp eq ptr %slot, @ring_backing"
                "  %synced = load i32, ptr @ring_synced, align 4"
                "  %ok_synced = icmp eq i32 %synced, 1"
                "  %ok = and i1 %ok_ptr, %ok_synced"
                "  br i1 %ok, label %mutate, label %fail"
                "mutate:"
                "  store i32 1, ptr @ring_kicked, align 4"
                "  ret void"
                "fail:"
                "  call void @_exit(i32 92)"
                "  ret void"
                "}"
                ""
                "define void @munmap_ring(ptr %slot) nounwind {"
                "entry:"
                "  %ok_ptr = icmp eq ptr %slot, @ring_backing"
                "  %kicked = load i32, ptr @ring_kicked, align 4"
                "  %ok_kicked = icmp eq i32 %kicked, 1"
                "  %ok = and i1 %ok_ptr, %ok_kicked"
                "  br i1 %ok, label %done, label %fail"
                "done:"
                "  ret void"
                "fail:"
                "  call void @_exit(i32 93)"
                "  ret void"
                "}"
                ""
            ]
        let archiveReceipt =
            Fixtures.buildManifestArchive
                (Path.Combine(directory, "native"))
                "libring.a"
                "ring.o"
                [ "mmap_ring"; "msync_ring"; "ring_kick"; "munmap_ring" ]
                ringShimLlvmIr
        let sourceLabel = archiveReceipt.SourcePath.Replace('\\', '/')
        let archiveNormalized = archiveReceipt.ArchivePath.Replace('\\', '/')
        let write name (text: string) = File.WriteAllText(Path.Combine(directory, name), text)
        write "Platform.clef" authority
        write "Loading.clef" (String.concat "\n" [
            "module RingLoading"
            "type ProcessLinkContract = {"
            "    Identity: string; Version: string; Source: string; Library: string"
            "    Runtime: string; Os: string; Arch: string"
            "    LoadAt: string; LiveUntil: string; Unloading: string; ExportedLibrary: string }"
            "let contract: ProcessLinkContract = {"
            "    Identity = \"ring-shared-buffer-image\"; Version = \"v1\""
            sprintf "    Source = \"%s\"; Library = \"ring\"" sourceLabel
            "    Runtime = \"libc\"; Os = \"linux\"; Arch = \"x86_64\""
            "    LoadAt = \"ProcessStartup\"; LiveUntil = \"ProcessTermination\""
            "    Unloading = \"Forbidden\"; ExportedLibrary = \"Forbidden\" }"
        ])
        let ringProgram =
            program
                .Replace("FidelityExtern(\"c\",", "FidelityExtern(\"ring\",")
                .Replace("if projected = 0 then 0 else 1", "if projected = 1132 then 0 else 1")
        write "Main.clef" ringProgram
        write "App.fidproj" (String.concat "\n" [
            "[package]"
            "name = \"App\""
            "version = \"0.1.0\""
            "[compilation]"
            "target = \"cpu\""
            "memory_model = \"stack_only\""
            "[build]"
            "output_kind = \"console\""
            "output = \"shared-buffer-runtime\""
            "sources = [\"Platform.clef\", \"Loading.clef\", \"Main.clef\"]"
            "[platform]"
            "description = \"WriteAuthority.description\""
            "loading = \"RingLoading.contract\""
            "runtime_model = \"libc\""
            "os = \"linux\""
            "arch = \"x86_64\""
            "[link]"
            "libraries = [\"c\", \"ring\"]"
            sprintf "archives = { ring = \"%s\" }" archiveNormalized
        ])
        let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject (Path.Combine(directory, "App.fidproj")) |> good
        Assert.False(Clef.Compiler.NativeService.hasErrors checkedProject.CheckResult,
                     sprintf "Shared-buffer E2E fixture checking failed: %s" (formatDiagnostics checkedProject.CheckResult.Diagnostics))
        let revision = Fixtures.publish checkedProject.CheckResult.Graph
        Assert.Empty(Fidelity.PSG.Integrity.check revision)
        let source = Core.ProofDispatch.dischargeSource revision None |> good
        let selected =
            Core.Witnessing.witnessSelective revision Core.Types.Dialects.CPU None (Some source) None
            |> Result.mapError (fun refusal -> refusal.Reason) |> good
        let rawInput = selected.Outcome.Input
        let catalog = rawInput.Catalog.Value
        let proof = catalog.Proof.Value
        let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
        let input = { rawInput with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } }
        let outputPath = Path.Combine(directory, "shared-buffer-runtime")
        let archives =
            BackEnd.LLVM.Codegen.resolveArchives
                [ "c"; "ring" ]
                (Map.ofList [ "ring", archiveReceipt.ArchivePath ])
            |> good
        let compileCtx =
            { target outputPath with
                ExternLibraries = Set.ofList [ "c"; "ring" ]
                NativeLink = { NativeLinkOptions.Empty with Archives = archives } }
        let outcome =
            BackEnd.LLVM.DifferentialRegions.compile None (Path.Combine(directory, "lto-cache")) input compileCtx
            |> good
        match outcome.Artifact with
        | NativeBinary binaryPath -> Assert.Equal(outputPath, binaryPath)
        | other -> Assert.Fail(sprintf "Expected NativeBinary artifact, got: %s" (string other))
        let manifestJson = Core.JsonEncoding.parse (File.ReadAllText(outcome.ManifestPath))
        let commonManifestRegion =
            manifestJson
            |> Core.JsonEncoding.field "regions"
            |> Core.JsonEncoding.asArray
            |> List.filter (fun r -> (r |> Core.JsonEncoding.field "Identity" |> Core.JsonEncoding.asText) = "common")
            |> Assert.Single
        let consumedProofs =
            commonManifestRegion
            |> Core.JsonEncoding.field "ConsumedProofs"
            |> Core.JsonEncoding.asArray
        Assert.Equal(5, consumedProofs.Length)
        Assert.All(consumedProofs, fun p -> Assert.False(p |> Core.JsonEncoding.field "Reusable" |> Core.JsonEncoding.asBoolean))
        let expectedSharedIds =
            revision.Obligations
            |> List.choose (fun info ->
                match info.Body with
                | Fidelity.PSG.ObligationBody.SharedBufferPlacementObligation _ -> Some info.Id
                | _ -> None)
            |> Set.ofList
        let actualConsumedIds =
            consumedProofs
            |> List.map (fun p -> p |> Core.JsonEncoding.field "Identity" |> Core.JsonEncoding.asText)
            |> Set.ofList
        Assert.Equal<Set<string>>(expectedSharedIds, actualConsumedIds)
        let evidenceDir = Directory.GetDirectories(directory, "shared-buffer-runtime.proof-*") |> Assert.Single
        Assert.True(File.Exists(Path.Combine(evidenceDir, "MemoryMap.vo")))
        let receiptText = File.ReadAllText(Path.Combine(evidenceDir, "artifact-receipt.json"))
        Assert.Contains("\"SharedBuffer\"", receiptText)
        Assert.Contains("\"Placement\": \"ring_slot\"", receiptText)
        for role in [ "\"Role\": \"acquisition\""; "\"Role\": \"foreign-use\""; "\"Role\": \"sync\""; "\"Role\": \"release\"" ] do
            Assert.Contains(role, receiptText)
        let startInfo =
            Diagnostics.ProcessStartInfo(
                outputPath,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true)
        use proc = Diagnostics.Process.Start startInfo
        Assert.True(proc.WaitForExit(15000), "Compiled shared-buffer ELF binary timed out")
        Assert.Equal(0, proc.ExitCode)
    finally
        if Directory.Exists directory then Directory.Delete(directory, true)
