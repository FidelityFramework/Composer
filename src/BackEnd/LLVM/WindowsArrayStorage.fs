module BackEnd.LLVM.WindowsArrayStorage

open Fidelity.PSG

let private require condition message = if not condition then invalidOp ("Windows array storage: " + message)
let private allocated = WindowsStorage.allocationSize

let verify (image: PeArtifact.Image) (arrays: ArrayStorageArtifacts.Array list) (pool: StaticStringPool option) =
    require (arrays.Length <= 16) "Array inventory exceeds the bounded PE section budget"
    pool |> Option.iter (fun source -> WindowsStorage.pool image source |> Result.defaultWith invalidOp |> ignore)
    let expected = arrays |> List.mapi (fun index _ -> WindowsStorage.arraySection index) |> Set.ofList
    require (image.Sections |> List.filter (fun section -> section.Name.StartsWith(".ca")) |> List.forall (fun section -> expected.Contains section.Name)) "Unexpected immutable array section"
    let observed = arrays |> List.mapi (fun index array ->
        let section = image.Sections |> List.filter (fun section -> section.Name = WindowsStorage.arraySection index) |> List.exactlyOne
        require (section.VirtualSize = uint64 array.Bytes.Length && section.Bytes.Length >= array.Bytes.Length) "Immutable array extent or file backing differs"
        require (section.Characteristics &&& 0xe0000000UL = 0x40000000UL) "Immutable array must be readonly and non-executable"
        require (section.Rva % uint64 array.Source.Alignment = 0UL) "Immutable array alignment differs"
        require (List.take array.Bytes.Length section.Bytes = array.Bytes) "Immutable array bytes differ from the source initializer"
        require (image.LoaderWrites |> List.forall (fun (rva,size) -> rva+size <= section.Rva || section.Rva+section.VirtualSize <= rva)) "Loader writes overlap immutable array bytes"
        array,section)
    for _, members in observed |> List.groupBy (fst >> _.Space) do
        let array = fst members.Head
        require (members |> List.forall (fun (other,_) -> other.Capacity = array.Capacity)) "Contradictory immutable space capacity"
        let poolBytes =
            pool |> Option.filter (fun pool -> pool.DeclarationNode = array.Space) |> Option.map (fun pool ->
                require (pool.Capacity = array.Capacity) "Array and pool capacity differ"
                let _,section = WindowsStorage.pool image pool |> Result.defaultWith invalidOp
                allocated section) |> Option.defaultValue 0L
        require (poolBytes + (members |> List.sumBy (snd >> allocated)) <= array.Capacity) "Arrays and pool exceed their shared immutable space capacity"
    observed

let proof image arrays pool =
    let observed = verify image arrays pool
    let lines = ResizeArray<string>()
    let names = ResizeArray<string>()
    let lemma name body tactic =
        names.Add name
        lines.Add(sprintf "Lemma %s : %s. Proof. %s Qed.\nPrint Assumptions %s." name body tactic name)
    pool |> Option.iter (fun source ->
        let _,section = WindowsStorage.pool image source |> Result.defaultWith invalidOp
        lemma "windows_pool_allocation_capacity" (sprintf "%d <= %d" (allocated section) source.Capacity) "lia.")
    for index,(array,section) in List.indexed observed do
        let prefix = sprintf "array_%d" index
        let render bytes = bytes |> List.map string |> String.concat "; "
        lemma (prefix+"_bytes") (sprintf "([%s] : list Z) = [%s]" (section.Bytes |> List.take array.Bytes.Length |> render) (render array.Bytes)) "reflexivity."
        lemma (prefix+"_extent") (sprintf "%d = %d" section.VirtualSize (array.Source.Length * array.Source.ElementBytes)) "reflexivity."
        lemma (prefix+"_alignment") (sprintf "Z.modulo %d %d = 0" section.Rva array.Source.Alignment) "vm_compute; reflexivity."
        lemma (prefix+"_permissions") (sprintf "Z.land %d 3758096384 = 1073741824" section.Characteristics) "vm_compute; reflexivity."
    for index,(_,members) in observed |> List.groupBy (fst >> _.Space) |> List.indexed do
        let array = fst members.Head
        let poolBytes = pool |> Option.filter (fun pool -> pool.DeclarationNode = array.Space) |> Option.map (fun pool ->
            WindowsStorage.pool image pool |> Result.defaultWith invalidOp |> snd |> allocated) |> Option.defaultValue 0L
        lemma (sprintf "array_space_%d_capacity" index) (sprintf "%d <= %d" (poolBytes + (members |> List.sumBy (snd >> allocated))) array.Capacity) "lia."
    String.concat "\n" lines + "\n",List.ofSeq names
