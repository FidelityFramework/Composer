module WindowsStorageTests

open Xunit
open BAREWire.Platform
open Fidelity.PSG
open BackEnd.LLVM

let private good = function Ok value -> value | Error reason -> failwith reason
let private space =
    { Name = "data"; Kind = MemoryKind.Data; Capacity = 8192L; Alignment = 4096; Granularity = 4096
      Growth = Growth.Fixed; Access = Access.ReadWrite; Base = None; Notes = ""; MapKind = ""; Since = ""; Until = "" }
let private entry id =
    { Identity = ProgramStorageIdentity.BindingSlot(NodeId id); SourceType = TypeIdentity.Error "physical-observer fixture"
      Shape = ProgramStorageShape.Scalar SettledSlot.Bool; Bytes = 1; Alignment = 1
      SpaceNode = NodeId 1; Space = space; Participants = Set.ofList [NodeId id; NodeId 1] }
let private globals = ["first", entry 2; "second", entry 3]
let private plans = WindowsStorage.plan globals |> good
let private image: PeArtifact.Image =
    { Sha256 = "fixture"; Machine = 0x8664UL; ImageBase = 0x140000000UL; ImageSize = 12288UL; Entry = 0UL; Imports = []; LoaderWrites = []
      Sections = plans |> List.mapi (fun index plan ->
          { Name = plan.Section; Rva = uint64(index + 1) * 4096UL; VirtualSize = 1UL
            Offset = (index + 1) * 512; Bytes = List.replicate 512 0uy; Characteristics = 0xc0000040UL }) }

[<Fact>]
let ``PE scalar commitment counts every page against one shared source space`` () =
    let commitments = WindowsStorage.verify image plans |> good
    Assert.Equal(8192L, commitments |> List.sumBy _.AllocationSize)
    Assert.All(commitments, fun commitment -> Assert.Equal(1L, (Assert.Single commitment.Objects).Length))
    let small = globals |> List.map (fun (name, row) -> name, {row with Space = {space with Capacity = 4096L}})
    let refused = WindowsStorage.verify image (WindowsStorage.plan small |> good)
    match refused with Error reason -> Assert.Contains("shared source space capacity", reason) | _ -> failwith "Each object independently acquired the whole space budget"

[<Theory>]
[<InlineData("extent")>]
[<InlineData("permissions")>]
[<InlineData("file-backing")>]
[<InlineData("missing")>]
[<InlineData("unexpected")>]
let ``PE scalar commitment refuses changed artifact correspondence`` mutation =
    let first = image.Sections.Head
    let changed =
        match mutation with
        | "extent" -> [{first with VirtualSize = 2UL}; image.Sections[1]]
        | "permissions" -> [{first with Characteristics = 0x40000040UL}; image.Sections[1]]
        | "file-backing" -> [{first with Bytes = []}; image.Sections[1]]
        | "missing" -> List.tail image.Sections
        | _ -> image.Sections @ [{first with Name = ".cw99999"; Rva = 12288UL}]
    Assert.True(WindowsStorage.verify {image with Sections = changed} plans |> Result.isError)

[<Fact>]
let ``PE loader writes cannot change source-owned bytes after verification`` () =
    Assert.True(WindowsStorage.verify {image with LoaderWrites = [4096UL, 8UL]} plans |> Result.isError)

[<Fact>]
let ``PE source mapping refuses ambiguous and non-Windows storage policy`` () =
    Assert.True(WindowsStorage.plan [globals.Head; globals.Head] |> Result.isError)
    for alter in [(fun (s: MemorySpace) -> {s with Kind = MemoryKind.Bss}); (fun s -> {s with Base = Some 4096L}); (fun s -> {s with Alignment = 8})] do
        Assert.True(WindowsStorage.plan (globals |> List.map (fun (name, row) -> name, {row with Space = alter row.Space})) |> Result.isError)

[<Theory>]
[<InlineData("bytes")>]
[<InlineData("extent")>]
[<InlineData("write")>]
[<InlineData("execute")>]
[<InlineData("alignment")>]
[<InlineData("allocation")>]
[<InlineData("allocation-rounding")>]
let ``PE pool correspondence refuses altered bytes layout or permissions`` mutation =
    let bytes = [65uy; 0uy] @ List.replicate 4094 0uy
    let pool: StaticStringPool =
        { Symbol = "source_pool"; Bytes = bytes; Alignment = 4096; Size = 4096; UsedSize = 2
          Entries = [{ NodeIds = [NodeId 4]; Content = "A"; Offset = 0; Length = 1; StorageLength = 2 }]
          SpaceName = "rodata"; Capacity = (if mutation="allocation-rounding" then 6000L else 4096L); SpaceAlignment = 4096; Granularity = 4096; DeclarationNode = NodeId 5 }
    let section = { image.Sections.Head with Name = ".cstr"; VirtualSize = 4096UL; Bytes = bytes; Characteristics = 0x40000040UL }
    let sourceImage = {image with Sections = [section]}
    WindowsStorage.pool sourceImage pool |> good |> ignore
    Assert.True(WindowsStorage.pool {sourceImage with LoaderWrites = [4096UL, 8UL]} pool |> Result.isError)
    let changed =
        match mutation with
        | "bytes" -> {section with Bytes = 66uy :: List.tail bytes}
        | "extent" -> {section with VirtualSize = 4095UL}
        | "write" -> {section with Characteristics = 0xc0000040UL}
        | "execute" -> {section with Characteristics = 0x60000040UL}
        | "allocation" -> {section with Bytes = bytes @ List.replicate 4096 0uy}
        | "allocation-rounding" -> {section with Bytes = bytes @ List.replicate 512 0uy}
        | _ -> {section with Rva = 4097UL}
    Assert.True(WindowsStorage.pool {sourceImage with Sections = [changed]} pool |> Result.isError)
    if mutation.StartsWith("allocation") then
        let larger = {sourceImage with Sections = [changed]}
        Assert.Throws<System.InvalidOperationException>(fun () -> WindowsArrayStorage.verify larger [] (Some pool) |> ignore) |> ignore
        let proof,names = WindowsArrayStorage.proof larger [] (Some {pool with Capacity = 8192L})
        Assert.Contains("windows_pool_allocation_capacity",names)
        Assert.Contains("8192 <= 8192",proof)

let private arrayFixture () =
    let source: MemoryArrayLiteralWitness =
        { Site = NodeId 7; Elements = [NodeId 8,None;NodeId 9,None]; Element = SettledSlot.Integer(8,Some "uint8")
          Length = 2; Residence = MemoryResidence.ImmutableProgram(NodeId 5)
          Initializers = Some [NativeLiteral.UInt(11UL,NTUKind.NTUuint(NTUWidth.Resolved WidthDimension.Register));NativeLiteral.UInt(37UL,NTUKind.NTUuint(NTUWidth.Resolved WidthDimension.Register))]
          Alignment = 1; ElementBytes = 1; Participants = Set.empty }
    let array: ArrayStorageArtifacts.Array =
        { Symbol = "array"; Source = source; Space = NodeId 5; Capacity = 4096L; Bytes = [11uy;37uy]; Claims = [] }
    let section = {image.Sections.Head with Name = WindowsStorage.arraySection 0; VirtualSize = 2UL; Bytes = [11uy;37uy] @ List.replicate 510 0uy; Characteristics = 0x40000040UL}
    array,{image with Sections = [section]}

[<Theory>]
[<InlineData("bytes")>]
[<InlineData("extent")>]
[<InlineData("write")>]
[<InlineData("execute")>]
[<InlineData("loader")>]
[<InlineData("missing")>]
[<InlineData("unexpected")>]
let ``PE immutable arrays reject changed source correspondence`` mutation =
    let array,image = arrayFixture ()
    WindowsArrayStorage.verify image [array] None |> ignore
    let section = image.Sections.Head
    let changed =
        match mutation with
        | "bytes" -> {image with Sections = [{section with Bytes = 0uy :: List.tail section.Bytes}]}
        | "extent" -> {image with Sections = [{section with VirtualSize = 3UL}]}
        | "write" -> {image with Sections = [{section with Characteristics = 0xc0000040UL}]}
        | "execute" -> {image with Sections = [{section with Characteristics = 0x60000040UL}]}
        | "loader" -> {image with LoaderWrites = [section.Rva,8UL]}
        | "missing" -> {image with Sections = []}
        | _ -> {image with Sections = image.Sections @ [{section with Name = ".ca99999"}]}
    Assert.ThrowsAny<System.Exception>(fun () -> WindowsArrayStorage.verify changed [array] None |> ignore) |> ignore

[<Fact>]
let ``PE immutable arrays share page budgets with the string pool`` () =
    let array,image = arrayFixture ()
    let pool: StaticStringPool =
        { Symbol = "pool"; Bytes = List.replicate 4096 0uy; Alignment = 4096; Size = 4096; UsedSize = 1
          Entries = []; SpaceName = "rodata"; Capacity = 4096L; SpaceAlignment = 4096; Granularity = 4096; DeclarationNode = array.Space }
    let section = {image.Sections.Head with Name = WindowsStorage.poolSection; Rva = 8192UL; VirtualSize = 4096UL; Bytes = pool.Bytes}
    let image = {image with Sections = image.Sections @ [section]}
    let error = Assert.Throws<System.InvalidOperationException>(fun () -> WindowsArrayStorage.verify image [array] (Some pool) |> ignore)
    Assert.Contains("shared immutable space capacity",error.Message)
    WindowsArrayStorage.verify image [{array with Capacity = 8192L}] (Some {pool with Capacity = 8192L}) |> ignore
