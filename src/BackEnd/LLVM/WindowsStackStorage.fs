module BackEnd.LLVM.WindowsStackStorage

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

let private require condition message = if not condition then invalidOp ("Windows stack storage: " + message)

let private inventory (input: BackEndInput) (plan: ArrayStorageArtifacts.Plan) (locals: LocalScalarArtifacts.Cell list) =
        let arrays = plan.StackArrays |> List.map (fun array ->
            let allocation = MemRefOp(MemRefOp.Alloca(Alex.Traversal.Values.value array.Source.Site 0,
                                TMemRefStatic(array.Source.Length,SettledScalar.tryType array.Source.Element |> Option.get),Some array.Source.Alignment))
            let owner = input.Operations |> List.choose (function
                | FuncOp(FuncDef(name,_,_,body,_)) when List.contains allocation body -> Some name
                | _ -> None) |> List.exactlyOne
            owner,(array.Source.ElementBytes*8,int64 array.Source.Length,array.Source.Alignment,array.Bytes.Length,array.Capacity,array.Source.Residence))
        arrays @ (locals |> List.map (fun cell ->
            let bits = match SettledScalar.tryType cell.Source.Element with Some(TInt(IntWidth bits)) -> bits | _ -> invalidOp "Unsupported scalar stack carrier"
            cell.Owner,(bits,1L,cell.Source.Alignment,cell.Source.Bytes,cell.Capacity,cell.Source.Residence)))

let verifyWithLocals input plan locals (image: EnvironmentLLVM.Image) =
        for name, entries in inventory input plan locals |> List.groupBy fst do
            let _,_,_,_,capacity,residence = snd entries.Head
            require (entries |> List.forall (fun (_,(_,_,_,_,actual,place)) -> actual=capacity && place=residence)) "Contradictory activation authority"
            require (entries |> List.sumBy (fun (_,(_,_,_,bytes,_,_)) -> int64 ((bytes+15)/16*16)) <= capacity) "Objects exceed the complete activation budget"
            let fn = image.Functions |> List.filter (fun fn -> fn.Symbol = name) |> List.exactlyOne
            let actual = fn.Instructions |> List.filter (fun row -> row.Opcode = 26)
            require (actual.Length = entries.Length) "Linker input changed the complete local allocation inventory"
            let expected = entries |> List.map (fun (_, (bits,count,alignment,_,_,_)) -> bits,count,alignment) |> List.sort
            let observed = actual |> List.map (fun row ->
                require (row.Block = 0 && row.AddressSpace = Some 0u) "Local array allocation must remain in the entry block and default address space"
                let bits = row.MemoryType |> Option.bind _.IntegerBits |> Option.defaultWith (fun () -> invalidOp "Non-integer stack allocation")
                let count = match row.Operands with [EnvironmentLLVM.Integer(64,count)] -> count | _ -> invalidOp "Nonconstant stack allocation"
                bits,count,row.Alignment) |> List.sort
            require (expected = observed) "Linker input changed array allocation type, count or alignment"

let verify input plan image = verifyWithLocals input plan [] image

let observeWithLocals input (plan: ArrayStorageArtifacts.Plan) (locals: LocalScalarArtifacts.Cell list) path =
    if not plan.StackArrays.IsEmpty || not locals.IsEmpty then
        EnvironmentLLVM.observe path |> Result.defaultWith invalidOp |> verifyWithLocals input plan locals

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

let proofWithLocals input plan (locals: LocalScalarArtifacts.Cell list) =
    let existing,names = proof plan
    let cells = locals |> List.mapi (fun index cell ->
        let name = sprintf "stack_scalar_%d_layout" index
        sprintf "Lemma %s : 0 < %d /\\ %d <= %d. Proof. lia. Qed.\nPrint Assumptions %s.\n" name cell.Source.Bytes cell.Source.Bytes cell.Capacity name,name)
    let combined = inventory input plan locals |> List.groupBy fst |> List.mapi (fun index (_,entries) ->
        let name = sprintf "stack_combined_%d_capacity" index
        let _,_,_,_,capacity,_ = snd entries.Head
        let bytes = entries |> List.sumBy (fun (_,(_,_,_,bytes,_,_)) -> int64 ((bytes+15)/16*16))
        sprintf "Lemma %s : %d <= %d. Proof. lia. Qed.\nPrint Assumptions %s.\n" name bytes capacity name,name)
    existing + ((cells@combined) |> List.map fst |> String.concat ""),names @ ((cells@combined) |> List.map snd)
