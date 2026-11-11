module BackEnd.LLVM.LocalScalarArtifacts

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

type Cell = { Source: MemoryLocalScalarWitness; Owner: string; Capacity: int64; Memory: MemRefOp list; Claims: ObligationInfo list }
let private require condition message = if not condition then invalidOp ("Local scalar correspondence: " + message)

let allocation (row: MemoryLocalScalarWitness) =
    let element = SettledScalar.tryType row.Element |> Option.defaultWith (fun()->invalidOp "Unsettled local scalar")
    require (match element with TInt(IntWidth bits) -> List.contains bits [1;8;16;32;64] && row.Bytes=(bits+7)/8 | _ -> false) "Unsupported scalar layout"
    MemRefOp.Alloca(Alex.Traversal.Values.value row.Site 0,TMemRefStatic(1,element),None)

let claims (graph: Revision) (row: MemoryLocalScalarWitness) =
    let layout = graph.CurrentClaims.TryFind row.Layout |> Option.defaultWith (fun () -> invalidOp "Missing current local scalar layout")
    let capacity = graph.CurrentClaims.TryFind row.Capacity |> Option.defaultWith (fun () -> invalidOp "Missing current local scalar capacity")
    require (layout.Body=ObligationBody.ContinuationLayout([0,row.Bytes,row.Alignment],row.Bytes,row.Alignment)
             && List.contains layout graph.Obligations && List.contains capacity graph.Obligations) "Missing exact scalar layout proof"
    let available = match capacity.Body with
                    | ObligationBody.CapacityFits(bytes,available) when bytes=int64 row.Bytes && bytes>0L && bytes<=available -> available
                    | _ -> invalidOp "Local scalar capacity differs from its source extent"
    [layout;capacity],available

let internal requireOwnedCells (graph: Revision) sites memory =
    for site in sites do
        let row =
            match graph.Emission.Memory.Operations.TryFind site with
            | Some(MemoryWitnessOperation.LocalScalar row) when row.Site=site -> row
            | _ -> invalidOp "Local scalar correspondence: Profile counter lacks its current source witness"
        require (match row.Residence with MemoryResidence.Stack _ -> true | _ -> false)
            "Profile counter lacks its source stack residence"
        require (memory |> List.filter ((=) (allocation row)) |> List.length = 1)
            "Profile counter lacks its unique exact allocation"
        claims graph row |> ignore
    Set.ofList sites

let prepare (input: BackEndInput) =
    let catalog = input.Catalog.Value
    let graph = Alex.Correspondence.graph catalog.Scope
    let rows = graph.Emission.Memory.Operations.Values |> Seq.choose (function MemoryWitnessOperation.LocalScalar row -> Some row | _ -> None) |> Seq.toList
    let all = input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
    let exact operation = require (all |> List.filter ((=) operation) |> List.length=1) "Missing or duplicate exact source operation"
    let emission site =
        let row = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id=site) |> List.exactlyOne
        Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence |> Result.defaultWith invalidOp
        row
    let value site = match (emission site).Result with
                     | Alex.Traversal.TransferTypes.TRValue value -> value
                     | _ -> invalidOp "Local scalar operand has no witnessed value"
    let adapt site operand (raw: Val) =
        match Alex.Traversal.TransferTypes.meetFor graph site operand with
        | None -> raw
        | Some(meet,destination) ->
            let source,target = TInt(IntWidth meet.From),TInt(IntWidth meet.To)
            require (raw.Type=source) "Scalar adaptation changed its input carrier"
            let conversion = match meet.Adapt with
                             | MeetKind.ExtendUnsigned -> ArithOp.ExtUI(destination,raw.SSA,source,target)
                             | MeetKind.ExtendSigned -> ArithOp.ExtSI(destination,raw.SSA,source,target)
                             | MeetKind.Truncate -> ArithOp.TruncI(destination,raw.SSA,source,target)
                             | _ -> invalidOp "Unsupported local scalar adaptation"
            exact (ArithOp conversion)
            {SSA=destination;Type=target}
    let cells = rows |> List.map (fun row ->
        require (match row.Residence with MemoryResidence.Stack _ -> true | _ -> false) "Cell lacks a source stack residence"
        let element = SettledScalar.tryType row.Element |> Option.defaultWith (fun()->invalidOp "Unsettled local scalar")
        require (match element with TInt(IntWidth bits) -> List.contains bits [1;8;16;32;64] && row.Bytes=(bits+7)/8 | _ -> false) "Unsupported scalar layout"
        let slot = TMemRefStatic(1,element)
        let v = Alex.Traversal.Values.value row.Site
        let allocation = allocation row
        exact (MemRefOp allocation)
        let owner,body =
            input.Operations |> List.choose (function
                | FuncOp(FuncDef(name,_,_,body,_)) when List.contains (MemRefOp allocation) body -> Some(name,body)
                | _ -> None) |> List.exactlyOne
        let initValue = value row.Initializer |> adapt row.Site row.Initializer
        require (initValue.Type=element) "Initializer differs from its source cell carrier"
        let initial = MemRefOp.Store(initValue.SSA,v 0,[v 1],element,slot)
        exact (IndexOp(IndexOp.IndexConst(v 1,0L)))
        exact (MemRefOp initial)
        let initAt = body |> List.findIndex ((=) (MemRefOp initial))
        require ((body |> List.findIndex ((=) (MemRefOp allocation))) < initAt) "Initialization precedes allocation"
        let accesses =
            [ for site in row.Reads do
                  require (match graph.Nodes[site].Kind with SemanticKind.VarRef(_,Some target) -> target=row.Site | _ -> false) "Read changed its source binding"
                  let r = Alex.Traversal.Values.value site
                  exact (IndexOp(IndexOp.IndexConst(r 0,0L)))
                  let loaded = adapt site site {SSA=r 1;Type=element}
                  require (value site=loaded) "Read changed its source result"
                  yield MemRefOp.Load(r 1,v 0,[r 0],element,slot)
              for site,operand in row.Writes do
                  require (match graph.Nodes[site].Kind with SemanticKind.Set(target,actual) -> actual=operand && row.Reads.Contains target | _ -> false) "Write changed its source operand"
                  let stored = value operand |> adapt site operand
                  require (stored.Type=element) "Write changed its source carrier"
                  let index = Alex.Traversal.Values.value site 0
                  exact (IndexOp(IndexOp.IndexConst(index,0L)))
                  yield MemRefOp.Store(stored.SSA,v 0,[index],element,slot) ]
        for access in accesses do
            exact (MemRefOp access)
            let positions = body |> List.indexed |> List.choose (fun (index,op) -> if Core.WitnessArtifacts.flatten op |> Seq.contains (MemRefOp access) then Some index else None)
            require (positions.Length=1 && positions.Head>initAt) "Access precedes initialization or escapes the owning function"
        let claims,capacity = claims graph row
        {Source=row;Owner=owner;Capacity=capacity;Memory=allocation::initial::accesses;Claims=claims})
    if not cells.IsEmpty then Core.WitnessArtifacts.validate catalog.Scope input.Operations input.Text input.WritableStorage catalog |> Result.defaultWith invalidOp
    cells
