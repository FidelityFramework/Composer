module BackEnd.LLVM.WindowsStackStorage

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

[<Literal>]
let guardPageBytes = 4096L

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
    if condition then Ok () else Error ("Windows stack storage: " + message)
let private only message : 'T list -> Result<'T, string> =
    function [value] -> Ok value | _ -> Error ("Windows stack storage: " + message)
let private needOption message : 'T option -> Result<'T, string> =
    function Some value -> Ok value | None -> Error ("Windows stack storage: " + message)
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs
let private chooseList (f: 'T -> Result<'U option, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok (Some y) -> loop (y :: acc) rest
            | Ok None -> loop acc rest
            | Error err -> Error err
    loop [] xs

let private inventoryWithExtra (platformStackCapacity: int64 option) (input: BackEndInput) (plan: ArrayStorageArtifacts.Plan) (locals: LocalScalarArtifacts.Cell list) (extraMemory: MemRefOp list) =
    result {
        let! arrays =
            plan.StackArrays |> mapList (fun array ->
                result {
                    let! elemTy = SettledScalar.tryType array.Source.Element |> needOption "Unsupported stack array element"
                    let allocation = MemRefOp(MemRefOp.Alloca(Alex.Traversal.Values.value array.Source.Site 0,
                                        TMemRefStatic(array.Source.Length,elemTy),Some array.Source.Alignment))
                    let! owner =
                        input.Operations |> List.choose (function
                            | FuncOp(FuncDef(name,_,_,body,_))
                            | NoUnwindFunction(FuncDef(name,_,_,body,_)) when List.contains allocation body -> Some name
                            | _ -> None) |> only "Stack array lacks a unique owning function"
                    let bits = array.Source.ElementBytes * 8
                    return owner,(sprintf "i%d" bits,int64 array.Source.Length,array.Source.Alignment,array.Bytes.Length,array.Capacity,Some array.Source.Residence,true)
                })
        let! localEntries =
            locals |> mapList (fun cell ->
                result {
                    let! bits =
                        match SettledScalar.tryType cell.Source.Element with
                        | Some(TInt(IntWidth bits)) -> Ok bits
                        | _ -> Error "Windows stack storage: Unsupported scalar stack carrier"
                    return cell.Owner,(sprintf "i%d" bits,1L,cell.Source.Alignment,cell.Source.Bytes,cell.Capacity,Some cell.Source.Residence,true)
                })
        let baseEntries = arrays @ localEntries
        match platformStackCapacity with
        | Some expectedCap ->
            do! require (expectedCap > 0L && expectedCap <= WindowsLink.committedStackBytes) "Declared platform stack capacity is non-positive or exceeds committed PE stack"
            do! require (baseEntries |> List.forall (fun (_,(_,_,_,_,actualCap,_,_)) -> actualCap = expectedCap)) "Base stack entries disagree with declared platform stack capacity"
        | None -> ()
        let owners =
            baseEntries |> List.groupBy fst |> List.map (fun (owner, rows) ->
                let _,_,_,_,capacity,residenceOpt,_ = snd rows.Head
                owner, (capacity, residenceOpt)) |> Map.ofList
        let fallbackCapacity =
            platformStackCapacity
            |> Option.orElseWith (fun () -> baseEntries |> List.tryHead |> Option.map (fun (_,(_,_,_,_,cap,_,_)) -> cap))
        let! extraEntries =
            extraMemory |> chooseList (fun memOp ->
                result {
                    let! allocaShape =
                        match memOp with
                        | MemRefOp.Alloca(_, TMemRefStatic(count, element), alignOpt) -> Ok (Some(count, element, alignOpt))
                        | MemRefOp.Alloca(_, TMemRefScalar element, alignOpt) -> Ok (Some(1, element, alignOpt))
                        | MemRefOp.Alloca _ -> Error "Windows stack storage: unsupported dynamic or unranked stack allocation"
                        | _ -> Ok None
                    match allocaShape with
                    | None -> return None
                    | Some(count, element, alignOpt) ->
                        do! require (count > 0) "Stack allocation count must be positive"
                        let op = MemRefOp memOp
                        let! owner =
                            input.Operations |> List.choose (function
                                | FuncOp(FuncDef(name,_,_,body,_))
                                | NoUnwindFunction(FuncDef(name,_,_,body,_))
                                    when body |> List.exists (fun item -> Core.WitnessArtifacts.flatten item |> Seq.contains op) -> Some name
                                | _ -> None) |> only "Extra stack allocation lacks a unique owning function"
                        let! capacity, residenceOpt =
                            match owners.TryFind owner with
                            | Some(cap, res) -> Ok (cap, res)
                            | None ->
                                fallbackCapacity
                                |> needOption "missing declared platform stack capacity for extra frame allocation"
                                |> Result.map (fun cap -> cap, None)
                        let! spelling, bits =
                            match element with
                            | TInt(IntWidth width) -> Ok (sprintf "i%d" width, width)
                            | TIndex -> Ok ("i64", 64)
                            | TFloat F32 -> Ok ("float", 32)
                            | TFloat F64 -> Ok ("double", 64)
                            | _ -> Error "Windows stack storage: Unsupported extra stack allocation element"
                        let elemBytes = (bits + 7) / 8
                        let align = defaultArg alignOpt elemBytes
                        return Some(owner, (spelling, int64 count, align, count * elemBytes, capacity, residenceOpt, false))
                })
        return baseEntries @ extraEntries
    }

let verifyCompleteWithCapacity (platformStackCapacity: int64 option) (excludedFunctions: Set<string> option) input plan locals extraMemory (image: EnvironmentLLVM.Image) : Result<unit, string> =
    result {
        match platformStackCapacity with
        | Some expectedCap ->
            do! require (expectedCap > 0L && expectedCap <= WindowsLink.committedStackBytes) "Declared platform stack capacity is non-positive or exceeds committed PE stack"
        | None -> ()
        let! inv = inventoryWithExtra platformStackCapacity input plan locals extraMemory
        let byFunction = inv |> List.groupBy fst |> Map.ofList
        for KeyValue(name, entries) in byFunction do
            let _,_,_,_,capacity,residenceOpt,_ = snd entries.Head
            do! require (entries |> List.forall (fun (_,(_,_,_,_,actual,place,_)) -> actual=capacity && place=residenceOpt)) "Contradictory activation authority"
            let frameBytes = entries |> List.sumBy (fun (_,(_,_,_,bytes,_,_,_)) -> int64 ((bytes+15)/16*16))
            do! require (frameBytes <= capacity && frameBytes <= guardPageBytes && capacity <= WindowsLink.committedStackBytes)
                    "Objects exceed the complete activation budget or Windows guard-page/committed stack limit"
            let! fn = image.Functions |> List.filter (fun fn -> fn.Symbol = name) |> only "Missing or duplicate function in linker input"
            let actual = fn.Instructions |> List.filter (fun row -> row.Opcode = 26)
            do! require (actual.Length = entries.Length) "Linker input changed the complete local allocation inventory"
            let must allEntryBlock = entries |> List.forall (fun (_,(_,_,_,_,_,_,entryOnly)) -> entryOnly) |> (=) allEntryBlock
            let expected = entries |> List.map (fun (_, (spelling,count,alignment,_,_,_,_)) -> spelling,count,alignment) |> List.sort
            let! observedList =
                actual |> mapList (fun row ->
                    result {
                        do! require ((not (must true) || row.Block = 0) && row.AddressSpace = Some 0u) "Local array allocation must remain in the entry block and default address space"
                        let! spelling = row.MemoryType |> Option.map _.Spelling |> needOption "Missing stack allocation type"
                        do! require (match row.MemoryType with
                                     | Some ty when ty.IntegerBits.IsSome || ty.Spelling = "float" || ty.Spelling = "double" -> true
                                     | _ -> false) "Non-integer stack allocation"
                        let! count =
                            match row.Operands with
                            | [EnvironmentLLVM.Integer((32 | 64), count)] when count > 0L -> Ok count
                            | _ -> Error "Windows stack storage: Nonconstant stack allocation"
                        return spelling,count,row.Alignment
                    })
            let observed = observedList |> List.sort
            do! require (expected = observed) "Linker input changed array allocation type, count or alignment"
        match excludedFunctions with
        | Some excluded ->
            for fn in image.Functions do
                if not (excluded.Contains fn.Symbol) && not (byFunction.ContainsKey fn.Symbol) then
                    let unexpected = fn.Instructions |> List.filter (fun row -> row.Opcode = 26)
                    do! require unexpected.IsEmpty "Linker input changed the complete local allocation inventory"
        | None -> ()
    }

let verifyCompleteWithFrames (excludedFunctions: Set<string> option) input plan locals extraMemory image =
    verifyCompleteWithCapacity None excludedFunctions input plan locals extraMemory image

let verifyWithFrames input plan locals extraMemory image =
    verifyCompleteWithFrames None input plan locals extraMemory image

let verifyWithLocals input plan locals image = verifyWithFrames input plan locals [] image

let verify input plan image = verifyWithLocals input plan [] image

let observeCompleteWithCapacity (platformStackCapacity: int64 option) (excludedFunctions: Set<string> option) input (plan: ArrayStorageArtifacts.Plan) (locals: LocalScalarArtifacts.Cell list) (extraMemory: MemRefOp list) path : Result<unit, string> =
    if platformStackCapacity.IsSome || excludedFunctions.IsSome || not plan.StackArrays.IsEmpty || not locals.IsEmpty || not extraMemory.IsEmpty then
        EnvironmentLLVM.observe path |> Result.bind (verifyCompleteWithCapacity platformStackCapacity excludedFunctions input plan locals extraMemory)
    else
        Ok ()

let observeCompleteWithFrames (excludedFunctions: Set<string> option) input (plan: ArrayStorageArtifacts.Plan) (locals: LocalScalarArtifacts.Cell list) (extraMemory: MemRefOp list) path =
    observeCompleteWithCapacity None excludedFunctions input plan locals extraMemory path

let observeWithFrames input (plan: ArrayStorageArtifacts.Plan) (locals: LocalScalarArtifacts.Cell list) (extraMemory: MemRefOp list) path =
    observeCompleteWithFrames None input plan locals extraMemory path

let observeWithLocals input plan locals path = observeWithFrames input plan locals [] path

let observe input plan path = observeWithLocals input plan [] path

let proof (plan: ArrayStorageArtifacts.Plan) =
    let rows = plan.StackArrays |> List.mapi (fun index array ->
        let name = sprintf "stack_array_%d_layout" index
        sprintf "Lemma %s : %d = %d * %d /\\ %d <= %d. Proof. lia. Qed.\nPrint Assumptions %s.\n"
            name array.Bytes.Length array.Source.Length array.Source.ElementBytes array.Bytes.Length array.Capacity name,name)
    let capacity = plan.StackArrays |> List.groupBy (fun array -> array.Source.Residence) |> List.mapi (fun index (_,arrays) ->
        let name = sprintf "stack_activation_%d_capacity" index
        let bytes = arrays |> List.sumBy (fun array -> int64 ((array.Bytes.Length + 15) / 16 * 16))
        sprintf "Lemma %s : %d <= %d. Proof. lia. Qed.\nPrint Assumptions %s.\n" name bytes arrays.Head.Capacity name,name)
    let bounds = plan.DynamicBounds |> List.mapi (fun index length ->
        let name = sprintf "array_dynamic_%d_guard" index
        sprintf "Lemma %s : forall index : Z, andb (Z.leb 0 index) (Z.ltb index %d) = true -> 0 <= index /\\ index < %d. Proof. intros index H; apply Bool.andb_true_iff in H as [L U]; apply Z.leb_le in L; apply Z.ltb_lt in U; lia. Qed.\nPrint Assumptions %s.\n" name length length name,name)
    let all = rows @ capacity @ bounds
    (all |> List.map fst |> String.concat ""), (all |> List.map snd)

let proofWithCapacity (platformStackCapacity: int64 option) input plan (locals: LocalScalarArtifacts.Cell list) (extraMemory: MemRefOp list) : Result<string * string list, string> =
    result {
        let existing,names = proof plan
        let cells = locals |> List.mapi (fun index cell ->
            let name = sprintf "stack_scalar_%d_layout" index
            sprintf "Lemma %s : 0 < %d /\\ %d <= %d. Proof. lia. Qed.\nPrint Assumptions %s.\n" name cell.Source.Bytes cell.Source.Bytes cell.Capacity name,name)
        let! inv = inventoryWithExtra platformStackCapacity input plan locals extraMemory
        let combined = inv |> List.groupBy fst |> List.mapi (fun index (_,entries) ->
            let name = sprintf "stack_combined_%d_capacity" index
            let _,_,_,_,capacity,_,_ = snd entries.Head
            let bytes = entries |> List.sumBy (fun (_,(_,_,_,bytes,_,_,_)) -> int64 ((bytes+15)/16*16))
            sprintf "Lemma %s : %d <= %d /\\ %d <= %d /\\ %d <= %d. Proof. lia. Qed.\nPrint Assumptions %s.\n"
                name bytes capacity bytes guardPageBytes capacity WindowsLink.committedStackBytes name,name)
        return existing + ((cells@combined) |> List.map fst |> String.concat ""),names @ ((cells@combined) |> List.map snd)
    }

let proofWithFrames input plan locals extraMemory = proofWithCapacity None input plan locals extraMemory

let proofWithLocals input plan locals = proofWithFrames input plan locals []
