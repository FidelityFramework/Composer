module BackEnd.LLVM.WindowsStackStorage

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

let private require condition message = if not condition then invalidOp ("Windows stack storage: " + message)

let verify (input: BackEndInput) (plan: ArrayStorageArtifacts.Plan) (image: EnvironmentLLVM.Image) =
    if not plan.StackArrays.IsEmpty then
        let owners = plan.StackArrays |> List.map (fun array ->
            let allocation = MemRefOp(MemRefOp.Alloca(Alex.Traversal.Values.value array.Source.Site 0,
                                TMemRefStatic(array.Source.Length,SettledScalar.tryType array.Source.Element |> Option.get),Some array.Source.Alignment))
            let owner = input.Operations |> List.choose (function
                | FuncOp(FuncDef(name,_,_,body,_)) when List.contains allocation body -> Some name
                | _ -> None) |> List.exactlyOne
            owner,array)
        for name, arrays in owners |> List.groupBy fst do
            let capacity = (snd arrays.Head).Capacity
            require (arrays |> List.forall (fun (_,array) -> array.Capacity = capacity)) "Contradictory activation capacity"
            require (arrays |> List.sumBy (fun (_,array) -> int64 ((array.Bytes.Length + 15) / 16 * 16)) <= capacity) "Arrays exceed the complete activation budget"
            let fn = image.Functions |> List.filter (fun fn -> fn.Symbol = name) |> List.exactlyOne
            let actual = fn.Instructions |> List.filter (fun row -> row.Opcode = 26)
            require (actual.Length = arrays.Length) "Linker input changed the complete local allocation inventory"
            let expected = arrays |> List.map (fun (_,array) -> array.Source.ElementBytes * 8, int64 array.Source.Length, array.Source.Alignment) |> List.sort
            let observed = actual |> List.map (fun row ->
                require (row.Block = 0 && row.AddressSpace = Some 0u) "Local array allocation must remain in the entry block and default address space"
                let bits = row.MemoryType |> Option.bind _.IntegerBits |> Option.defaultWith (fun () -> invalidOp "Non-integer stack allocation")
                let count = match row.Operands with [EnvironmentLLVM.Integer(64,count)] -> count | _ -> invalidOp "Nonconstant stack allocation"
                bits,count,row.Alignment) |> List.sort
            require (expected = observed) "Linker input changed array allocation type, count or alignment"

let observe input (plan: ArrayStorageArtifacts.Plan) path =
    if not plan.StackArrays.IsEmpty then
        EnvironmentLLVM.observe path |> Result.defaultWith invalidOp |> verify input plan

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
