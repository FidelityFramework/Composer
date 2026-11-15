module BackEnd.LLVM.WindowsStorage

open BAREWire.Platform
open Fidelity.PSG

let private require condition message = if not condition then invalidOp message
let private need = function
    | Ok value -> value
    | Error (findings: StorageFinding[]) ->
        invalidOp (findings |> Array.map (fun f -> sprintf "%s (%s): %s" f.Subject f.Kind f.Message) |> String.concat "; ")
let poolSection = ".cstr"
let arraySection ordinal = sprintf ".ca%05d" ordinal
let allocationSize (section: PeArtifact.Section) =
    let bytes = max section.VirtualSize (uint64 section.Bytes.Length)
    int64 ((bytes + 4095UL) / 4096UL * 4096UL)
let immutableSections pool (arrays: (string * MemoryArrayLiteralWitness) list) =
    (pool |> Option.map (fun (source: StaticStringPool) -> source.Symbol, poolSection) |> Option.toList)
    @ (arrays |> List.sortBy (snd >> _.Site) |> List.mapi (fun index (name, _) -> name, arraySection index)) |> Map.ofList
let private unchangedByLoader (image: PeArtifact.Image) (section: PeArtifact.Section) =
    require (image.LoaderWrites |> List.forall (fun (address, size) ->
        address + size <= section.Rva || section.Rva + section.VirtualSize <= address))
        "PE loader fixups overlap source-owned storage"

// Each source object owns one complete section. VirtualSize is an independent
// final-image extent; file padding is counted as allocation, never object bytes.
let plan (globals: (string * ProgramStorageEntry) list) =
    try
        require (globals.Length <= 80) "Windows source storage exceeds the bounded PE section inventory"
        require ((globals |> List.map fst |> List.distinct |> List.length) = globals.Length) "Duplicate Windows storage symbol"
        require ((globals |> List.map (snd >> _.Identity) |> List.distinct |> List.length) = globals.Length) "Duplicate Windows storage identity"
        for _, members in globals |> List.groupBy (snd >> _.SpaceNode) do
            let space = (snd members.Head).Space
            require (members |> List.forall (fun (_, row) -> row.Space = space)) "Contradictory Windows storage space"
            require (space.Kind = MemoryKind.Data && space.Alignment = 4096 && space.Granularity = 4096 && space.Base.IsNone)
                "Windows storage requires relocatable page-aligned file-backed data"
            members |> List.map (fun (name, row) -> { Name = name; Length = int64 row.Bytes; Alignment = row.Alignment })
            |> List.toArray |> WritableStorage.reserve space |> need |> ignore
        globals |> List.mapi (fun ordinal (name, row) ->
            ({ Section = sprintf ".cw%05d" ordinal
               Reservation = WritableStorage.reserve row.Space [| { Name = name; Length = int64 row.Bytes; Alignment = row.Alignment } |] |> need
               Globals = [name, row] }: StorageCommitment.RegionPlan)) |> Ok
    with error -> Error("Windows storage plan: " + error.Message)

let verify (image: PeArtifact.Image) (plans: StorageCommitment.RegionPlan list) =
    try
        let expected = plans |> List.map _.Section |> Set.ofList
        require (image.Sections |> List.filter (fun section -> section.Name.StartsWith(".cw")) |> List.forall (fun section -> expected.Contains section.Name))
            "Unexpected Windows owned storage section"
        let commitments = plans |> List.map (fun plan ->
            let name, row = List.exactlyOne plan.Globals
            let section = image.Sections |> List.filter (fun section -> section.Name = plan.Section) |> List.exactlyOne
            require (section.VirtualSize = uint64 row.Bytes && section.VirtualSize <= uint64 section.Bytes.Length)
                "Windows source object extent differs from its complete file-backed section"
            require (section.Characteristics &&& 0xe0000000UL = 0xc0000000UL) "Windows source object is not read-write non-executable"
            unchangedByLoader image section
            let region: WritableRegion =
                { Section = section.Name; Address = int64 section.Rva; Length = int64 (max section.VirtualSize (uint64 section.Bytes.Length))
                  Allocated = true; Access = Access.ReadWrite
                  Objects = [| { Name = name; Address = int64 section.Rva; Length = int64 section.VirtualSize } |] }
            WritableStorage.commit plan.Reservation plan.Section region |> need)
        for _, members in List.zip plans commitments |> List.groupBy (fun (plan, _) -> (snd plan.Globals.Head).SpaceNode) do
            let space = (fst members.Head).Reservation.Space
            require (members |> List.sumBy (snd >> _.AllocationSize) <= space.Capacity)
                "Complete Windows storage allocations exceed the shared source space capacity"
        Ok commitments
    with error -> Error("Windows storage correspondence: " + error.Message)

let verifyNative path plans = PeArtifact.observe path |> Result.bind (fun image -> verify image plans)

let pool (image: PeArtifact.Image) (source: StaticStringPool) =
    try
        require (source.SpaceAlignment = 4096 && source.Granularity = 4096 && source.Size > 0 && source.Size % 4096 = 0
                 && int64 source.Size <= source.Capacity) "Windows pool requires a bounded page-granular source allocation"
        let ordinal, section = image.Sections |> List.indexed |> List.filter (fun (_, section) -> section.Name = poolSection) |> List.exactlyOne
        require (section.VirtualSize = uint64 source.Size && section.VirtualSize <= uint64 section.Bytes.Length)
            "Windows pool extent differs from its complete file-backed section"
        require (allocationSize section <= source.Capacity) "Complete Windows pool allocation exceeds its source space capacity"
        require (section.Characteristics &&& 0xe0000000UL = 0x40000000UL) "Windows pool must be read-only non-executable"
        unchangedByLoader image section
        require (section.Rva % uint64 source.SpaceAlignment = 0UL) "Windows pool space alignment differs"
        require (section.Bytes |> List.take source.Size = source.Bytes) "Windows pool bytes differ from the source inventory"
        Ok(ordinal, section)
    with error -> Error("Windows pool correspondence: " + error.Message)
