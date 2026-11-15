module BackEnd.LLVM.LocalScalarArtifacts

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

type Cell = { Source: MemoryLocalScalarWitness; Owner: string; Capacity: int64; Memory: MemRefOp list; Claims: ObligationInfo list }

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
    if condition then Ok () else Error ("Local scalar correspondence: " + message)
let private only message : 'T list -> Result<'T, string> =
    function [value] -> Ok value | _ -> Error ("Local scalar correspondence: " + message)
let private needOption message : 'T option -> Result<'T, string> =
    function Some value -> Ok value | None -> Error ("Local scalar correspondence: " + message)
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let allocation (row: MemoryLocalScalarWitness) : Result<MemRefOp, string> =
    result {
        let! element = SettledScalar.tryType row.Element |> needOption "Unsettled local scalar"
        do! require (match element with TInt(IntWidth bits) -> List.contains bits [1;8;16;32;64] && row.Bytes=(bits+7)/8 | _ -> false) "Unsupported scalar layout"
        return MemRefOp.Alloca(Alex.Traversal.Values.value row.Site 0,TMemRefStatic(1,element),None)
    }

let claims (graph: Revision) (row: MemoryLocalScalarWitness) : Result<ObligationInfo list * int64, string> =
    result {
        let! layout = graph.CurrentClaims.TryFind row.Layout |> needOption "Missing current local scalar layout"
        let! capacity = graph.CurrentClaims.TryFind row.Capacity |> needOption "Missing current local scalar capacity"
        do! require (layout.Body=ObligationBody.ContinuationLayout([0,row.Bytes,row.Alignment],row.Bytes,row.Alignment)
                     && List.contains layout graph.Obligations && List.contains capacity graph.Obligations) "Missing exact scalar layout proof"
        let! available =
            match capacity.Body with
            | ObligationBody.CapacityFits(bytes,available) when bytes=int64 row.Bytes && bytes>0L && bytes<=available -> Ok available
            | _ -> Error "Local scalar correspondence: Local scalar capacity differs from its source extent"
        return [layout;capacity],available
    }

let internal requireOwnedCells (graph: Revision) sites memory : Result<Set<NodeId>, string> =
    result {
        for site in sites do
            let! row =
                match graph.Emission.Memory.Operations.TryFind site with
                | Some(MemoryWitnessOperation.LocalScalar row) when row.Site=site -> Ok row
                | _ -> Error "Local scalar correspondence: Profile counter lacks its current source witness"
            do! require (match row.Residence with MemoryResidence.Stack _ -> true | _ -> false)
                    "Profile counter lacks its source stack residence"
            let! allocOp = allocation row
            do! require (memory |> List.filter ((=) allocOp) |> List.length = 1)
                    "Profile counter lacks its unique exact allocation"
            let! _ = claims graph row
            ()
        return Set.ofList sites
    }

let internal prepareInArtifact (input: BackEndInput) : Result<Cell list, string> =
    result {
        let! catalog = input.Catalog |> needOption "Local scalar lacks its current source catalog"
        let graph = Alex.Correspondence.graph catalog.Scope
        let rows = graph.Emission.Memory.Operations.Values |> Seq.choose (function MemoryWitnessOperation.LocalScalar row -> Some row | _ -> None) |> Seq.toList
        let all = input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
        let exact operation = require (all |> List.filter ((=) operation) |> List.length=1) "Missing or duplicate exact source operation"
        let emission site =
            result {
                let! row = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id=site) |> only "Missing or duplicate local scalar emission"
                do! Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence
                return row
            }
        let value site =
            result {
                let! em = emission site
                match em.Result with
                | Alex.Traversal.TransferTypes.TRValue value -> return value
                | _ -> return! Error "Local scalar correspondence: Local scalar operand has no witnessed value"
            }
        let adapt site operand (raw: Val) =
            result {
                match Alex.Traversal.TransferTypes.meetFor graph site operand with
                | None -> return raw
                | Some(meet,destination) ->
                    let source,target = TInt(IntWidth meet.From),TInt(IntWidth meet.To)
                    do! require (raw.Type=source) "Scalar adaptation changed its input carrier"
                    let! conversion =
                        match meet.Adapt with
                        | MeetKind.ExtendUnsigned -> Ok (ArithOp.ExtUI(destination,raw.SSA,source,target))
                        | MeetKind.ExtendSigned -> Ok (ArithOp.ExtSI(destination,raw.SSA,source,target))
                        | MeetKind.Truncate -> Ok (ArithOp.TruncI(destination,raw.SSA,source,target))
                        | _ -> Error "Local scalar correspondence: Unsupported local scalar adaptation"
                    do! exact (ArithOp conversion)
                    return {SSA=destination;Type=target}
            }
        return!
            rows |> mapList (fun row ->
                result {
                    do! require (match row.Residence with MemoryResidence.Stack _ -> true | _ -> false) "Cell lacks a source stack residence"
                    let! element = SettledScalar.tryType row.Element |> needOption "Unsettled local scalar"
                    do! require (match element with TInt(IntWidth bits) -> List.contains bits [1;8;16;32;64] && row.Bytes=(bits+7)/8 | _ -> false) "Unsupported scalar layout"
                    let slot = TMemRefStatic(1,element)
                    let v = Alex.Traversal.Values.value row.Site
                    let! allocOp = allocation row
                    do! exact (MemRefOp allocOp)
                    let! owner,body =
                        input.Operations |> List.choose (function
                            | FuncOp(FuncDef(name,_,_,body,_))
                            | NoUnwindFunction(FuncDef(name,_,_,body,_)) when List.contains (MemRefOp allocOp) body -> Some(name,body)
                            | _ -> None) |> only "Cell lacks a unique owning function"
                    let! rawInit = value row.Initializer
                    let! initValue = adapt row.Site row.Initializer rawInit
                    do! require (initValue.Type=element) "Initializer differs from its source cell carrier"
                    let initial = MemRefOp.Store(initValue.SSA,v 0,[v 1],element,slot)
                    do! exact (IndexOp(IndexOp.IndexConst(v 1,0L)))
                    do! exact (MemRefOp initial)
                    let! initAt = body |> List.tryFindIndex ((=) (MemRefOp initial)) |> needOption "Initializer store is absent from owning body"
                    let! allocAt = body |> List.tryFindIndex ((=) (MemRefOp allocOp)) |> needOption "Allocation is absent from owning body"
                    do! require (allocAt < initAt) "Initialization precedes allocation"
                    let! readAccesses =
                        row.Reads |> Set.toList |> mapList (fun site ->
                            result {
                                do! require (match graph.Nodes.TryFind site with Some { Kind = SemanticKind.VarRef(_,Some target) } -> target=row.Site | _ -> false) "Read changed its source binding"
                                let r = Alex.Traversal.Values.value site
                                do! exact (IndexOp(IndexOp.IndexConst(r 0,0L)))
                                let! loaded = adapt site site {SSA=r 1;Type=element}
                                let! siteVal = value site
                                do! require (siteVal=loaded) "Read changed its source result"
                                return MemRefOp.Load(r 1,v 0,[r 0],element,slot)
                            })
                    let! writeAccesses =
                        row.Writes |> mapList (fun (site,operand) ->
                            result {
                                do! require (match graph.Nodes.TryFind site with Some { Kind = SemanticKind.Set(target,actual) } -> actual=operand && row.Reads.Contains target | _ -> false) "Write changed its source operand"
                                let! rawStored = value operand
                                let! stored = adapt site operand rawStored
                                do! require (stored.Type=element) "Write changed its source carrier"
                                let index = Alex.Traversal.Values.value site 0
                                do! exact (IndexOp(IndexOp.IndexConst(index,0L)))
                                return MemRefOp.Store(stored.SSA,v 0,[index],element,slot)
                            })
                    let accesses = readAccesses @ writeAccesses
                    for access in accesses do
                        do! exact (MemRefOp access)
                        let positions = body |> List.indexed |> List.choose (fun (index,op) -> if Core.WitnessArtifacts.flatten op |> Seq.contains (MemRefOp access) then Some index else None)
                        do! require (positions.Length=1 && positions.Head>initAt) "Access precedes initialization or escapes the owning function"
                    let! cellClaims,capacity = claims graph row
                    return {Source=row;Owner=owner;Capacity=capacity;Memory=allocOp::initial::accesses;Claims=cellClaims}
                })
    }

let prepare (input: BackEndInput) : Result<Cell list, string> =
    result {
        let! cells = prepareInArtifact input
        if not cells.IsEmpty then
            let! catalog = input.Catalog |> needOption "Local scalar lacks its current source catalog"
            do! Core.WitnessArtifacts.validate catalog.Scope input.Operations input.Text input.WritableStorage catalog
        return cells
    }
