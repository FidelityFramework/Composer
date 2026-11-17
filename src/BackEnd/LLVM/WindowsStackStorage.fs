module BackEnd.LLVM.WindowsStackStorage

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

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

let private inventory (input: BackEndInput) (plan: ArrayStorageArtifacts.Plan) (locals: LocalScalarArtifacts.Cell list) =
    result {
        let! arrays =
            plan.StackArrays |> mapList (fun array ->
                result {
                    let! elemTy = SettledScalar.tryType array.Source.Element |> needOption "Unsupported stack array element"
                    let allocation = MemRefOp(MemRefOp.Alloca(Alex.Traversal.Values.value array.Source.Site 0,
                                        TMemRefStatic(array.Source.Length,elemTy),Some array.Source.Alignment))
                    let! owner =
                        input.Operations |> List.choose (function
                            | FuncOp(FuncDef(name,_,_,body,_)) when List.contains allocation body -> Some name
                            | _ -> None) |> only "Stack array lacks a unique owning function"
                    return owner,(array.Source.ElementBytes*8,int64 array.Source.Length,array.Source.Alignment,array.Bytes.Length,array.Capacity,array.Source.Residence)
                })
        let! localEntries =
            locals |> mapList (fun cell ->
                result {
                    let! bits =
                        match SettledScalar.tryType cell.Source.Element with
                        | Some(TInt(IntWidth bits)) -> Ok bits
                        | _ -> Error "Windows stack storage: Unsupported scalar stack carrier"
                    return cell.Owner,(bits,1L,cell.Source.Alignment,cell.Source.Bytes,cell.Capacity,cell.Source.Residence)
                })
        return arrays @ localEntries
    }

let verifyWithLocals input plan locals (image: EnvironmentLLVM.Image) : Result<unit, string> =
    result {
        let! inv = inventory input plan locals
        for name, entries in inv |> List.groupBy fst do
            let _,_,_,_,capacity,residence = snd entries.Head
            do! require (entries |> List.forall (fun (_,(_,_,_,_,actual,place)) -> actual=capacity && place=residence)) "Contradictory activation authority"
            do! require (entries |> List.sumBy (fun (_,(_,_,_,bytes,_,_)) -> int64 ((bytes+15)/16*16)) <= capacity) "Objects exceed the complete activation budget"
            let! fn = image.Functions |> List.filter (fun fn -> fn.Symbol = name) |> only "Missing or duplicate function in linker input"
            let actual = fn.Instructions |> List.filter (fun row -> row.Opcode = 26)
            do! require (actual.Length = entries.Length) "Linker input changed the complete local allocation inventory"
            let expected = entries |> List.map (fun (_, (bits,count,alignment,_,_,_)) -> bits,count,alignment) |> List.sort
            let! observedList =
                actual |> mapList (fun row ->
                    result {
                        do! require (row.Block = 0 && row.AddressSpace = Some 0u) "Local array allocation must remain in the entry block and default address space"
                        let! bits = row.MemoryType |> Option.bind _.IntegerBits |> needOption "Non-integer stack allocation"
                        let! count =
                            match row.Operands with
                            | [EnvironmentLLVM.Integer(64,count)] -> Ok count
                            | _ -> Error "Windows stack storage: Nonconstant stack allocation"
                        return bits,count,row.Alignment
                    })
            let observed = observedList |> List.sort
            do! require (expected = observed) "Linker input changed array allocation type, count or alignment"
    }

let verify input plan image = verifyWithLocals input plan [] image

let observeWithLocals input (plan: ArrayStorageArtifacts.Plan) (locals: LocalScalarArtifacts.Cell list) path : Result<unit, string> =
    if not plan.StackArrays.IsEmpty || not locals.IsEmpty then
        EnvironmentLLVM.observe path |> Result.bind (verifyWithLocals input plan locals)
    else
        Ok ()

let observe input plan path = observeWithLocals input plan [] path

/// Check the complete allocation inventory of each original source function,
/// including closure frames, region loop cells and async result arrays.
/// Runtime coroutine storage has a separate ABI.
let observeSourceStacks (input:BackEndInput) path =
    result {
        let! catalog=input.Catalog |> needOption "Async storage has no current source catalog"
        let graph=Alex.Correspondence.graph catalog.Scope
        let all=OperationStructure.flatten input.Operations
        let borrowedOption operation site output = result {
            do! require (input.PointerBits=Ok 64) "Borrowed option storage requires its supported 64-bit target profile"
            do! require (all |> List.filter ((=) operation) |> List.length=1) "Borrowed option storage has a duplicated or absent typed call"
            let! call=graph.Emission.Boundary.Calls.TryFind site |> needOption "Borrowed option storage has no current boundary call"
            let! emitted=catalog.Emissions |> List.filter(fun row -> row.Occurrence.Focus.Id=site)
                         |> only "Borrowed option storage has no unique current occurrence"
            do! Alex.Correspondence.validateOccurrence catalog.Scope emitted.Occurrence
            do! require (emitted.Result=Alex.Traversal.TransferTypes.TRValue output &&
                         (OperationStructure.flatten emitted.InlineOps |> List.filter ((=) operation) |> List.length=1))
                        "Borrowed option storage differs from its witnessed result or operation"
            let! _,bytes,alignment=Lowering.borrowedResultOptionPlacement input call output
            return 8,int64 bytes,alignment
        }
        let allocations=graph.Emission.Memory.Operations.Values |> Seq.choose(function MemoryWitnessOperation.ArrayAllocation row -> Some row | _ -> None) |> Seq.toList
        let dynamicCount destination =
            result {
                let! row =
                    allocations |> List.filter(fun row ->
                        catalog.Emissions |> List.exists(fun emitted ->
                            emitted.Occurrence.Focus.Id=row.Site
                            && (match emitted.Result with Alex.Traversal.TransferTypes.TRValue value -> value.SSA=destination | _ -> false)))
                    |> only "Dynamic async storage lacks its unique source allocation"
                match row.CountCarrier.Range with
                | ValueRange.Bounded(lo,hi) when lo=hi && lo>=0I && hi<=bigint System.Int64.MaxValue -> return int64 lo
                | _ -> return! Error "Async stack observation requires its exact source result count"
            }
        let! image=EnvironmentLLVM.observe path
        for operation in input.Operations do
            match operation with
            | FuncOp(FuncDef(name,_,_,body,_)) | NoUnwindFunction(FuncDef(name,_,_,body,_)) ->
                let! expected=OperationStructure.flatten body |> List.choose(function
                    | MemRefOp(Alloca(_,TMemRefStatic(count,TInt(IntWidth bits)),alignment)) ->
                        let alignment = match alignment with Some value -> value | None -> (bits+7)/8
                        Some(Ok(bits,int64 count,alignment))
                    | MemRefOp(AllocaDynamic(destination,_,TInt(IntWidth bits),alignment)) ->
                        Some(dynamicCount destination |> Result.map(fun count -> bits,count,alignment))
                    | MemRefOp(Alloca _ | AllocaDynamic _) -> Some(Error "Async stack observation has an unsupported allocation carrier")
                    | BoundaryBufferCall(site,_,_,_,[({Type=TMemRefStatic(_,TInt(IntWidth 8))} as output)]) as operation ->
                        Some(borrowedOption operation site output)
                    | _ -> None) |> mapList id
                if not expected.IsEmpty then
                    let! fn=image.Functions |> List.filter(fun fn -> fn.Symbol=name) |> only "Async stack owner is absent from the linker input"
                    let! actual=fn.Instructions |> List.filter(fun row -> row.Opcode=26) |> mapList(fun row ->
                        result {
                            do! require (row.AddressSpace=Some 0u) "Async stack allocation changed address space"
                            let! bits=row.MemoryType |> Option.bind _.IntegerBits |> needOption "Async stack allocation changed element type"
                            match row.Operands with
                            | [EnvironmentLLVM.Integer(64,count)] -> return bits,count,row.Alignment
                            | _ -> return! Error "Async stack allocation changed its constant capacity"
                        })
                    do! require (List.sort actual=List.sort expected) ("Async linker input changed the complete source stack allocation inventory in " + name)
            | _ -> ()
        return image
    }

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

let proofWithLocals input plan (locals: LocalScalarArtifacts.Cell list) : Result<string * string list, string> =
    result {
        let existing,names = proof plan
        let cells = locals |> List.mapi (fun index cell ->
            let name = sprintf "stack_scalar_%d_layout" index
            sprintf "Lemma %s : 0 < %d /\\ %d <= %d. Proof. lia. Qed.\nPrint Assumptions %s.\n" name cell.Source.Bytes cell.Source.Bytes cell.Capacity name,name)
        let! inv = inventory input plan locals
        let combined = inv |> List.groupBy fst |> List.mapi (fun index (_,entries) ->
            let name = sprintf "stack_combined_%d_capacity" index
            let _,_,_,_,capacity,_ = snd entries.Head
            let bytes = entries |> List.sumBy (fun (_,(_,_,_,bytes,_,_)) -> int64 ((bytes+15)/16*16))
            sprintf "Lemma %s : %d <= %d. Proof. lia. Qed.\nPrint Assumptions %s.\n" name bytes capacity name,name)
        return existing + ((cells@combined) |> List.map fst |> String.concat ""),names @ ((cells@combined) |> List.map snd)
    }
