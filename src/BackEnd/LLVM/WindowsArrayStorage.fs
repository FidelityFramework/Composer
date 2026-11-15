module BackEnd.LLVM.WindowsArrayStorage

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
let private require condition message : Result<unit, string> =
    if condition then Ok () else Error ("Windows array storage: " + message)
let private only message : 'T list -> Result<'T, string> =
    function [value] -> Ok value | _ -> Error ("Windows array storage: " + message)
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let private allocated = WindowsStorage.allocationSize

let verifyWithSource
    (image: PeArtifact.Image)
    (arrays: ArrayStorageArtifacts.Array list)
    (pool: StaticStringPool option)
    (immutableSource: (string * EnvironmentArtifacts.SnapshotSourceObject * int64) option)
    : Result<(ArrayStorageArtifacts.Array * PeArtifact.Section) list, string> =
    result {
        do! require (arrays.Length <= 16) "Array inventory exceeds the bounded PE section budget"
        match pool with
        | Some source ->
            let! _ = WindowsStorage.pool image source
            ()
        | None -> ()
        match immutableSource with
        | Some(sectionName, source, capacity) ->
            do! require arrays.IsEmpty "Immutable snapshot/checked-text source cannot mix with general array inventory"
            do! require pool.IsNone "Immutable snapshot/checked-text source cannot mix with static string pool"
            let! section = image.Sections |> List.filter (fun section -> section.Name = sectionName) |> only "Missing or duplicate immutable source section"
            do! require (section.VirtualSize = uint64 source.Bytes.Length && section.Bytes.Length >= source.Bytes.Length) "Immutable source extent or file backing differs"
            do! require (section.Characteristics &&& 0xe0000000UL = 0x40000000UL) "Immutable source must be readonly and non-executable"
            do! require (section.Rva % uint64 source.Alignment = 0UL) "Immutable source alignment differs"
            do! require (List.take source.Bytes.Length section.Bytes = source.Bytes) "Immutable source bytes differ from the source initializer"
            do! require (image.LoaderWrites |> List.forall (fun (rva,size) -> rva+size <= section.Rva || section.Rva+section.VirtualSize <= rva)) "Loader writes overlap immutable source bytes"
            do! require (allocated section <= capacity) "Immutable source allocation exceeds its source space capacity"
        | None -> ()
        let expected =
            (arrays |> List.mapi (fun index _ -> WindowsStorage.arraySection index))
            @ (immutableSource |> Option.map (fun (sectionName, _, _) -> sectionName) |> Option.toList)
            |> Set.ofList
        do! require (image.Sections |> List.filter (fun section -> section.Name.StartsWith(".ca")) |> List.forall (fun section -> expected.Contains section.Name)) "Unexpected immutable array section"
        let! observed =
            arrays |> List.indexed |> mapList (fun (index, array) ->
                result {
                    let! section = image.Sections |> List.filter (fun section -> section.Name = WindowsStorage.arraySection index) |> only "Missing or duplicate immutable array section"
                    do! require (section.VirtualSize = uint64 array.Bytes.Length && section.Bytes.Length >= array.Bytes.Length) "Immutable array extent or file backing differs"
                    do! require (section.Characteristics &&& 0xe0000000UL = 0x40000000UL) "Immutable array must be readonly and non-executable"
                    do! require (section.Rva % uint64 array.Source.Alignment = 0UL) "Immutable array alignment differs"
                    do! require (List.take array.Bytes.Length section.Bytes = array.Bytes) "Immutable array bytes differ from the source initializer"
                    do! require (image.LoaderWrites |> List.forall (fun (rva,size) -> rva+size <= section.Rva || section.Rva+section.VirtualSize <= rva)) "Loader writes overlap immutable array bytes"
                    return array, section
                })
        for _, members in observed |> List.groupBy (fst >> _.Space) do
            let array = fst members.Head
            do! require (members |> List.forall (fun (other,_) -> other.Capacity = array.Capacity)) "Contradictory immutable space capacity"
            let! poolBytes =
                match pool |> Option.filter (fun pool -> pool.DeclarationNode = array.Space) with
                | None -> Ok 0L
                | Some p ->
                    result {
                        do! require (p.Capacity = array.Capacity) "Array and pool capacity differ"
                        let! _, section = WindowsStorage.pool image p
                        return allocated section
                    }
            do! require (poolBytes + (members |> List.sumBy (snd >> allocated)) <= array.Capacity) "Arrays and pool exceed their shared immutable space capacity"
        return observed
    }

let verify image arrays pool = verifyWithSource image arrays pool None

let proofWithSource image arrays pool immutableSource : Result<string * string list, string> =
    result {
        let! observed = verifyWithSource image arrays pool immutableSource
        let lines = ResizeArray<string>()
        let names = ResizeArray<string>()
        let lemma name body tactic =
            names.Add name
            lines.Add(sprintf "Lemma %s : %s. Proof. %s Qed.\nPrint Assumptions %s." name body tactic name)
        match pool with
        | Some source ->
            let! _, section = WindowsStorage.pool image source
            lemma "windows_pool_allocation_capacity" (sprintf "%d <= %d" (allocated section) source.Capacity) "lia."
        | None -> ()
        match immutableSource with
        | Some(sectionName, _, capacity) ->
            let! section = image.Sections |> List.filter (fun section -> section.Name = sectionName) |> only "Missing or duplicate immutable source section"
            lemma "windows_immutable_source_capacity" (sprintf "%d <= %d" (allocated section) capacity) "lia."
        | None -> ()
        for index,(array,section) in List.indexed observed do
            let prefix = sprintf "array_%d" index
            let render bytes = bytes |> List.map string |> String.concat "; "
            lemma (prefix+"_bytes") (sprintf "([%s] : list Z) = [%s]" (section.Bytes |> List.take array.Bytes.Length |> render) (render array.Bytes)) "reflexivity."
            lemma (prefix+"_extent") (sprintf "%d = %d" section.VirtualSize (array.Source.Length * array.Source.ElementBytes)) "reflexivity."
            lemma (prefix+"_alignment") (sprintf "Z.modulo %d %d = 0" section.Rva array.Source.Alignment) "vm_compute; reflexivity."
            lemma (prefix+"_permissions") (sprintf "Z.land %d 3758096384 = 1073741824" section.Characteristics) "vm_compute; reflexivity."
        for index,(_,members) in observed |> List.groupBy (fst >> _.Space) |> List.indexed do
            let array = fst members.Head
            let! poolBytes =
                match pool |> Option.filter (fun p -> p.DeclarationNode = array.Space) with
                | None -> Ok 0L
                | Some p ->
                    result {
                        let! _, section = WindowsStorage.pool image p
                        return allocated section
                    }
            lemma (sprintf "array_space_%d_capacity" index) (sprintf "%d <= %d" (poolBytes + (members |> List.sumBy (snd >> allocated))) array.Capacity) "lia."
        return String.concat "\n" lines + "\n", List.ofSeq names
    }

let proof image arrays pool = proofWithSource image arrays pool None
