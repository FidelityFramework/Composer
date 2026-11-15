module BackEnd.LLVM.WindowsStorage

open BAREWire.Platform
open Fidelity.PSG

type private ResultBuilder() =
    member _.Return(x: 'T) : Result<'T, string> = Ok x
    member _.ReturnFrom(m: Result<'T, string>) : Result<'T, string> = m
    member _.Bind(m: Result<'T, string>, f: 'T -> Result<'U, string>) : Result<'U, string> = Result.bind f m
    member _.Zero() : Result<unit, string> = Ok ()
    member _.Delay(f: unit -> Result<'T, string>) : unit -> Result<'T, string> = f
    member _.Run(f: unit -> Result<'T, string>) : Result<'T, string> = f ()
    member this.Combine(m: Result<unit, string>, f: unit -> Result<'T, string>) : Result<'T, string> = this.Bind(m, f)
    member _.While(guard: unit -> bool, body: unit -> Result<unit, string>) : Result<unit, string> =
        let mutable state = Ok ()
        while Result.isOk state && guard () do
            state <- body ()
        state
    member this.For(xs: seq<'T>, body: 'T -> Result<unit, string>) : Result<unit, string> =
        use e = xs.GetEnumerator()
        this.While((fun () -> e.MoveNext()), (fun () -> body e.Current))

let private result = ResultBuilder()
let private require condition message : Result<unit, string> = if condition then Ok () else Error message
let private only message : 'T list -> Result<'T, string> = function [value] -> Ok value | _ -> Error message
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let private need = function
    | Ok value -> Ok value
    | Error (findings: StorageFinding[]) ->
        Error (findings |> Array.map (fun f -> sprintf "%s (%s): %s" f.Subject f.Kind f.Message) |> String.concat "; ")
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
let plan (globals: (string * ProgramStorageEntry) list) : Result<StorageCommitment.RegionPlan list, string> =
    result {
        do! require (globals.Length <= 80) "Windows source storage exceeds the bounded PE section inventory"
        do! require ((globals |> List.map fst |> List.distinct |> List.length) = globals.Length) "Duplicate Windows storage symbol"
        do! require ((globals |> List.map (snd >> _.Identity) |> List.distinct |> List.length) = globals.Length) "Duplicate Windows storage identity"
        for _, members in globals |> List.groupBy (snd >> _.SpaceNode) do
            let space = (snd members.Head).Space
            do! require (members |> List.forall (fun (_, row) -> row.Space = space)) "Contradictory Windows storage space"
            do! require (space.Kind = MemoryKind.Data && space.Alignment = 4096 && space.Granularity = 4096 && space.Base.IsNone)
                    "Windows storage requires relocatable page-aligned file-backed data"
            let! _ =
                members |> List.map (fun (name, row) -> { Name = name; Length = int64 row.Bytes; Alignment = row.Alignment })
                |> List.toArray |> WritableStorage.reserve space |> need
            ()
        return!
            globals |> List.indexed |> mapList (fun (ordinal, (name, row)) ->
                result {
                    let! reservation = WritableStorage.reserve row.Space [| { Name = name; Length = int64 row.Bytes; Alignment = row.Alignment } |] |> need
                    return ({ Section = sprintf ".cw%05d" ordinal
                              Reservation = reservation
                              Globals = [name, row] }: StorageCommitment.RegionPlan)
                })
    }
    |> Result.mapError (fun msg -> "Windows storage plan: " + msg)

let verify (image: PeArtifact.Image) (plans: StorageCommitment.RegionPlan list) =
    result {
        let expected = plans |> List.map _.Section |> Set.ofList
        do! require (image.Sections |> List.filter (fun section -> section.Name.StartsWith(".cw")) |> List.forall (fun section -> expected.Contains section.Name))
                "Unexpected Windows owned storage section"
        let! commitments =
            plans |> mapList (fun plan ->
                result {
                    let! name, row = plan.Globals |> only "Windows storage region plan must contain one exact global"
                    let! section = image.Sections |> List.filter (fun section -> section.Name = plan.Section) |> only "Missing or duplicate Windows owned storage section"
                    do! require (section.VirtualSize = uint64 row.Bytes && section.VirtualSize <= uint64 section.Bytes.Length)
                            "Windows source object extent differs from its complete file-backed section"
                    do! require (section.Characteristics &&& 0xe0000000UL = 0xc0000000UL) "Windows source object is not read-write non-executable"
                    do! unchangedByLoader image section
                    let region: WritableRegion =
                        { Section = section.Name; Address = int64 section.Rva; Length = int64 (max section.VirtualSize (uint64 section.Bytes.Length))
                          Allocated = true; Access = Access.ReadWrite
                          Objects = [| { Name = name; Address = int64 section.Rva; Length = int64 section.VirtualSize } |] }
                    return! WritableStorage.commit plan.Reservation plan.Section region |> need
                })
        for _, members in List.zip plans commitments |> List.groupBy (fun (plan, _) -> (snd plan.Globals.Head).SpaceNode) do
            let space = (fst members.Head).Reservation.Space
            do! require (members |> List.sumBy (snd >> _.AllocationSize) <= space.Capacity)
                    "Complete Windows storage allocations exceed the shared source space capacity"
        return commitments
    }
    |> Result.mapError (fun msg -> "Windows storage correspondence: " + msg)

let verifyNativeWithAllowedImports allowedImports path plans =
    PeArtifact.observeWithAllowedImports allowedImports path |> Result.bind (fun image -> verify image plans)

let verifyNative path plans = PeArtifact.observe path |> Result.bind (fun image -> verify image plans)

let pool (image: PeArtifact.Image) (source: StaticStringPool) : Result<int * PeArtifact.Section, string> =
    result {
        do! require (source.SpaceAlignment = 4096 && source.Granularity = 4096 && source.Size > 0 && source.Size % 4096 = 0
                     && int64 source.Size <= source.Capacity) "Windows pool requires a bounded page-granular source allocation"
        let! ordinal, section =
            image.Sections |> List.indexed |> List.filter (fun (_, section) -> section.Name = poolSection)
            |> only "Missing or duplicate Windows pool section"
        do! require (section.VirtualSize = uint64 source.Size && section.VirtualSize <= uint64 section.Bytes.Length)
                "Windows pool extent differs from its complete file-backed section"
        do! require (allocationSize section <= source.Capacity) "Complete Windows pool allocation exceeds its source space capacity"
        do! require (section.Characteristics &&& 0xe0000000UL = 0x40000000UL) "Windows pool must be read-only non-executable"
        do! unchangedByLoader image section
        do! require (section.Rva % uint64 source.SpaceAlignment = 0UL) "Windows pool space alignment differs"
        do! require (section.Bytes.Length >= source.Size && (section.Bytes |> List.take source.Size = source.Bytes)) "Windows pool bytes differ from the source inventory"
        return ordinal, section
    }
    |> Result.mapError (fun msg -> "Windows pool correspondence: " + msg)
