module BackEnd.LLVM.ArrayStorageArtifacts

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

type Array = { Symbol: string; Source: MemoryArrayLiteralWitness; Space: NodeId; Capacity: int64; Bytes: byte list; Claims: ObligationInfo list }
type Plan = { Arrays: Array list; StackArrays: Array list; Views: Map<NodeId, MLIRType>; Memory: MemRefOp list; Sites: Set<NodeId>; Bounds: (bigint * bigint * int) list; DynamicBounds: int list }
let empty = { Arrays = []; StackArrays = []; Views = Map.empty; Memory = []; Sites = Set.empty; Bounds = []; DynamicBounds = [] }
let objects plan = plan.Arrays @ plan.StackArrays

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
    if condition then Ok () else Error ("Array storage correspondence: " + message)
let private only message : 'T list -> Result<'T, string> =
    function [value] -> Ok value | _ -> Error ("Array storage correspondence: " + message)
let private needOption message : 'T option -> Result<'T, string> =
    function Some value -> Ok value | None -> Error ("Array storage correspondence: " + message)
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
let private collectList (f: 'T -> Result<'U list, string>) (xs: 'T list) : Result<'U list, string> =
    mapList f xs |> Result.map List.concat

/// Descriptor aliases preserve the source-owned storage. Check the published
/// conversion against its complete witnessed operation and result inventory.
let prepareReadOnlyViews (input: BackEndInput) =
    result {
        let! catalog = input.Catalog |> needOption "Read-only views lack their current source catalog"
        let graph = Alex.Correspondence.graph catalog.Scope
        let! rows =
            graph.Emission.Memory.Operations |> Map.toList |> chooseList (fun (site, operation) ->
                match operation with
                | MemoryWitnessOperation.ReadOnlyArrayView view -> result {
                    let! sourceType = Alex.CodeGeneration.TypeMapping.tryRepresentationType view.SourceCarrier
                    let! resultType = Alex.CodeGeneration.TypeMapping.tryRepresentationType view.ResultCarrier
                    let! sourceEmission =
                        catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = view.Source)
                        |> only "Read-only view lacks its unique source emission"
                    do! Alex.Correspondence.validateOccurrence catalog.Scope sourceEmission.Occurrence
                    let! source =
                        match sourceEmission.Result with
                        | Alex.Traversal.TransferTypes.TRValue value -> Ok value
                        | _ -> Error "Array storage correspondence: Read-only view source is not a witnessed value"
                    let! emitted = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = site)
                                   |> only "Read-only view lacks its unique emission"
                    do! Alex.Correspondence.validateOccurrence catalog.Scope emitted.Occurrence
                    do! require (site = view.Site && source.Type = sourceType) "Read-only view changed its published source descriptor"
                    let! resultValue =
                        match emitted.Result with
                        | Alex.Traversal.TransferTypes.TRValue value when value.Type = resultType -> Ok value
                        | _ -> Error "Array storage correspondence: Read-only view changed its result carrier"
                    let! expected =
                        match sourceType, resultType with
                        | TMemRef element, TMemRef target when element = target && source.SSA = resultValue.SSA -> Ok []
                        | TMemRefStatic(_, element), TMemRef target when element = target ->
                            Ok [MemRefOp.Cast(resultValue.SSA, source.SSA, sourceType, resultType)]
                        | _ -> Error "Array storage correspondence: Read-only view changed storage or element representation"
                    do! require (emitted.TopLevelOps.IsEmpty && emitted.InlineOps = List.map MLIROp.MemRefOp expected) "Read-only view changed its exact descriptor conversion"
                    return Some(site, expected)
                  }
                | _ -> Ok None)
        return rows |> List.map fst |> Set.ofList, rows |> List.collect snd
    }

let prepare (input: BackEndInput) : Result<Plan, string> =
    result {
        let! catalog = input.Catalog |> needOption "Array storage lacks its current source catalog"
        let graph = Alex.Correspondence.graph catalog.Scope
        let rows = graph.Emission.Memory.Operations
        let literals = rows.Values |> Seq.choose (function MemoryWitnessOperation.ArrayLiteral row -> Some row | _ -> None) |> Seq.sortBy _.Site |> Seq.toList
        if literals.IsEmpty then return empty else
        let all = input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
        let exact operation = require (all |> List.filter ((=) operation) |> List.length = 1) "Missing or duplicate exact source operation"
        let emission site =
            result {
                let! row = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = site) |> only "Missing or duplicate array emission"
                do! Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence
                return row
            }
        let ordered site =
            result {
                let! em = emission site
                let expected = em.InlineOps
                do! require (not expected.IsEmpty) "Missing ordered source emission"
                let rec occurrences (body: MLIROp list) =
                    let here = if body.Length < expected.Length then 0 else body |> List.windowed expected.Length |> List.filter ((=) expected) |> List.length
                    here + (body |> List.sumBy (function
                        | FuncOp(FuncDef(_,_,_,body,_)) | Block(_,body) | Region body -> occurrences body
                        | SCFOp(SCFOp.If(_,yes,no,_)) -> occurrences yes + (no |> Option.map occurrences |> Option.defaultValue 0)
                        | _ -> 0))
                do! require (occurrences input.Operations = 1) "Source initialization or guarded access lost its exact ordered frontier"
            }
        let value site =
            result {
                let! row = emission site
                match row.Result with
                | Alex.Traversal.TransferTypes.TRValue value -> return value
                | _ -> return! Error "Array storage correspondence: Array operand has no witnessed value"
            }
        let adapt site operand authority (raw: Val) =
            result {
                match authority, Alex.Traversal.TransferTypes.meetFor graph site operand with
                | None, None -> return raw
                | Some expected, Some(meet,destination) when expected = meet ->
                    let sourceType, targetType = TInt(IntWidth meet.From), TInt(IntWidth meet.To)
                    do! require (raw.Type = sourceType) "Array adaptation source carrier differs"
                    let! conversion =
                        match meet.Adapt with
                        | MeetKind.ExtendUnsigned -> Ok (ArithOp.ExtUI(destination,raw.SSA,sourceType,targetType))
                        | MeetKind.ExtendSigned -> Ok (ArithOp.ExtSI(destination,raw.SSA,sourceType,targetType))
                        | MeetKind.Truncate -> Ok (ArithOp.TruncI(destination,raw.SSA,sourceType,targetType))
                        | _ -> Error "Array storage correspondence: Unsupported source array adaptation"
                    do! exact (ArithOp conversion)
                    return { SSA = destination; Type = targetType }
                | _ -> return! Error "Array storage correspondence: Array adaptation differs from the published source meet"
            }
        let element (row: MemoryArrayLiteralWitness) =
            result {
                let! ty = SettledScalar.tryType row.Element |> needOption "Unsupported array element"
                do! require (match ty with TInt(IntWidth bits) -> List.contains bits [8;16;32;64] && row.ElementBytes = bits / 8 | _ -> false)
                        "Only settled byte-addressable integer arrays are admitted"
                return ty
            }
        let! arrays =
            literals |> mapList (fun row ->
                result {
                    let! space =
                        match row.Residence with
                        | MemoryResidence.ImmutableProgram space | MemoryResidence.Stack(_,space) -> Ok space
                        | _ -> Error "Array storage correspondence: Array residence needs a separate correspondence"
                    do! require (row.Length > 0 && row.Length <= 4096 && row.Elements.Length = row.Length && row.Alignment > 0) "Array extent or alignment is unsupported"
                    let! ty = element row
                    let! inits = row.Initializers |> needOption "Array lacks source initializer bytes"
                    let! bytes =
                        inits |> collectList (fun literal ->
                            result {
                                let! number =
                                    match literal with
                                    | NativeLiteral.Int(n, _) -> Ok (bigint n)
                                    | NativeLiteral.UInt(n, _) -> Ok (bigint n)
                                    | _ -> Error "Array storage correspondence: Unsupported array initializer"
                                let bits = row.ElementBytes * 8
                                do! require (number >= -(1I <<< (bits-1)) && number < (1I <<< bits)) "Array initializer exceeds its settled element"
                                return [for index in 0..row.ElementBytes-1 -> byte ((number >>> (index*8)) &&& 255I)]
                            })
                    do! require (bytes.Length = row.Length * row.ElementBytes) "Array initializer count differs"
                    let claims =
                        row.Participants |> Set.toList |> List.choose (fun id -> graph.CurrentClaims.TryFind id)
                        |> List.filter (fun claim -> match claim.Body with ObligationBody.CapacityFits _ | ObligationBody.ContinuationLayout _ -> true | _ -> false)
                    let layout = ObligationBody.ContinuationLayout([for index in 0..row.Length-1 -> index*row.ElementBytes,row.ElementBytes,row.Alignment],bytes.Length,row.Alignment)
                    do! require (claims |> List.filter (fun claim -> claim.Body = layout && List.contains claim graph.Obligations) |> List.length = 1) "Missing exact array layout proof"
                    let! capacity =
                        claims |> List.choose (fun claim ->
                            match claim.Body with
                            | ObligationBody.CapacityFits(size, capacity) when size = int64 bytes.Length && List.contains claim graph.Obligations -> Some capacity
                            | _ -> None) |> only "Missing or duplicate array capacity proof"
                    do! require (claims.Length = 2 && int64 bytes.Length <= capacity) "Incomplete array source proof inventory"
                    let symbol = Alex.Patterns.MemoryPatterns.staticValueName row.Site
                    match row.Residence with
                    | MemoryResidence.ImmutableProgram _ -> do! exact (GlobalArray(symbol,TMemRefStatic(row.Length,ty),row))
                    | _ -> do! ordered row.Site
                    return { Symbol = symbol; Source = row; Space = space; Capacity = capacity; Bytes = bytes; Claims = claims }
                })
        let! startup = graph.Emission.Storage.Startup |> needOption "Array storage lacks its settled startup"
        let! viewPairs =
            input.WritableStorage |> chooseList (fun (_, entry) ->
                match entry.Identity, entry.Shape with
                | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.ValueView _ ->
                    result {
                        let! init = startup.Initializers |> List.filter (fun row -> row.Binding = binding) |> only "Missing or duplicate array descriptor startup initializer"
                        let! array = arrays |> List.filter (fun array -> array.Source.Site = init.Initializer) |> only "Missing or duplicate source array for descriptor"
                        do! require (match array.Source.Residence with MemoryResidence.ImmutableProgram _ -> true | _ -> false) "Module descriptor cannot retain stack backing"
                        do! require (match graph.Nodes.TryFind binding with Some { Kind = SemanticKind.Binding(_,false,_,_) } -> true | _ -> false) "Array descriptor binding must be immutable"
                        let! elemTy = element array.Source
                        let ty = TMemRef elemTy
                        do! require (Alex.CodeGeneration.TypeMapping.valueTypeAt graph binding = Ok ty) "Array descriptor source type differs"
                        return Some(binding,ty)
                    }
                | _ -> Ok None)
        let views = Map.ofList viewPairs
        let source id =
            result {
                let! alias = graph.Emission.Callable.AliasTargets.TryFind id |> needOption "Array operand lacks a published alias"
                let! origin =
                    if arrays |> List.exists (fun array -> array.Source.Site = alias) then Ok alias else
                    result {
                        let! binding =
                            if views.ContainsKey alias then Ok alias else
                            match graph.Nodes.TryFind alias with
                            | Some { Kind = SemanticKind.VarRef(_,Some binding) } when views.ContainsKey binding -> Ok binding
                            | _ -> Error "Array storage correspondence: Array operand has no admitted source descriptor"
                        let! initRow = startup.Initializers |> List.tryFind (fun init -> init.Binding = binding) |> needOption "Array descriptor lacks its startup initializer"
                        return initRow.Initializer
                    }
                return! arrays |> List.tryFind (fun array -> array.Source.Site = origin) |> needOption "Array source object is absent"
            }
        let expected = ResizeArray<MemRefOp>()
        // Region correspondence separately checks accesses through region views
        // and function parameters. This owner retains literal-backed objects.
        let regionViews = rows.Values |> Seq.exists(function MemoryWitnessOperation.Region _ -> true | _ -> false)
        let bounds = ResizeArray<bigint * bigint * int>()
        let dynamicBounds = ResizeArray<int>()
        let sites = ResizeArray<NodeId>()
        for array in arrays do
            let row = array.Source
            let! elemTy = element row
            let staticType, dynamicType = TMemRefStatic(row.Length,elemTy), TMemRef elemTy
            let! resultVal = value row.Site
            do! require (resultVal.Type = dynamicType) "Array result carrier differs"
            let buffer = Alex.Traversal.Values.value row.Site 0
            match row.Residence with
            | MemoryResidence.ImmutableProgram _ -> expected.Add(MemRefOp.GetGlobal(buffer,array.Symbol,staticType))
            | MemoryResidence.Stack _ ->
                expected.Add(MemRefOp.Alloca(buffer,staticType,Some row.Alignment))
                for ordinal,(site,adaptation) in List.indexed row.Elements do
                    let index = Alex.Traversal.Values.arrayElementIndex row.Site ordinal
                    let! rawInitial = value site
                    let! initial = adapt row.Site site adaptation rawInitial
                    do! require (initial.Type = elemTy) "Mutable array initializer carrier differs"
                    do! exact (IndexOp(IndexOp.IndexConst(index,int64 ordinal)))
                    expected.Add(MemRefOp.Store(initial.SSA,buffer,[index],initial.Type,staticType))
            | _ -> return! Error "Array storage correspondence: Unsupported array residence"
            expected.Add(MemRefOp.Cast(resultVal.SSA,Alex.Traversal.Values.value row.Site 0,staticType,dynamicType))
            sites.Add row.Site
        for KeyValue(site, operation) in rows do
            let v = Alex.Traversal.Values.value site
            match operation with
            | MemoryWitnessOperation.ArrayExtent row when not regionViews || Result.isOk(source row.Source) ->
                let! array = source row.Source
                let! buffer = value row.Source
                let! resultVal = value site
                let! elemTy = element array.Source
                do! require (row.Element = array.Source.Element && buffer.Type = TMemRef elemTy
                             && row.Result.Range = ValueRange.Bounded(bigint array.Source.Length,bigint array.Source.Length)) "Array extent differs from its source object"
                do! exact (IndexOp(IndexOp.IndexConst(v 0,0L)))
                expected.Add(MemRefOp.Dim(v 1,buffer.SSA,v 0,buffer.Type))
                let! carrierTy = Alex.CodeGeneration.TypeMapping.scalarCarrierType row.Result
                do! exact (IndexOp(IndexOp.IndexCastU(resultVal.SSA,v 1,TIndex,carrierTy)))
                sites.Add site
            | MemoryWitnessOperation.ArrayAccess row when not regionViews || Result.isOk(source row.Buffer) ->
                let! array = source row.Buffer
                let! buffer = value row.Buffer
                let! index = value row.Bounds.Index
                let! elemTy = element array.Source
                do! require (row.Element = array.Source.Element
                             && row.Index = row.Bounds.Index && row.Buffer = row.Bounds.Buffer
                             && buffer.Type = TMemRef elemTy
                             && Ok index.Type = Alex.CodeGeneration.TypeMapping.scalarCarrierType row.Bounds.IndexCarrier
                             && graph.Emission.Storage.Requirements.TryFind row.Bounds.Requirement.Site = Some row.Bounds.Requirement)
                        "Array access differs from its exact source operands or bounds requirement"
                do! require (row.Bounds.ExtentCarrier.Range = ValueRange.Bounded(bigint array.Source.Length,bigint array.Source.Length)) "Array bounds extent differs"
                let! condition = value row.Bounds.Requirement.Condition
                do! require (condition.Type = TInt(IntWidth 1)) "Array guard is not Boolean"
                let guard = Assert(condition.SSA,row.Bounds.Requirement.Diagnostic)
                do! exact guard
                let! em = emission site
                let continuation = em.InlineOps
                do! require (not continuation.IsEmpty) "Missing source array continuation"
                let rec guarded (body: MLIROp list) =
                    let here =
                        match List.tryFindIndex ((=) guard) body with
                        | Some position ->
                            let suffix = body |> List.skip (position + 1)
                            suffix.Length >= continuation.Length && (suffix |> List.windowed continuation.Length |> List.contains continuation)
                        | None -> false
                    here || (body |> List.exists (function
                        | FuncOp(FuncDef(_,_,_,body,_)) | Block(_,body) | Region body -> guarded body
                        | SCFOp(SCFOp.If(_,yes,no,_)) -> guarded yes || (no |> Option.exists guarded)
                        | SCFOp(SCFOp.While(condition,body)) -> guarded condition || guarded body
                        | SCFOp(SCFOp.For(_,_,_,_,body)) -> guarded body
                        | SCFOp(SCFOp.IndexSwitch(_,cases,fallback,_)) -> guarded fallback || (cases |> List.exists (snd >> guarded))
                        | _ -> false))
                do! require (guarded input.Operations) "Array access is not after its exact guard in the same block"
                do! require (match index.Type,input.PointerBits with TInt(IntWidth bits),Ok pointerBits -> bits > 0 && bits <= pointerBits | _ -> false) "Array index exceeds the source pointer carrier"
                let cast = if row.Bounds.IndexUnsigned then IndexOp.IndexCastU(v 0,index.SSA,index.Type,TIndex) else IndexOp.IndexCastS(v 0,index.SSA,index.Type,TIndex)
                do! exact (IndexOp cast)
                match row.Value with
                | None ->
                    expected.Add(MemRefOp.Load(v 1,buffer.SSA,[v 0],elemTy,buffer.Type))
                    let! resultVal = adapt site site row.Adaptation {SSA = v 1; Type = elemTy}
                    let! siteVal = value site
                    do! require (siteVal = resultVal) "Array load result differs from its witnessed result"
                | Some stored ->
                    do! require (match array.Source.Residence with MemoryResidence.Stack _ -> true | _ -> false) "Store targets immutable backing"
                    let! rawStored = value stored
                    let! storedVal = adapt site stored row.Adaptation rawStored
                    do! require (storedVal.Type = elemTy) "Array store carrier differs"
                    expected.Add(MemRefOp.Store(storedVal.SSA,buffer.SSA,[v 0],storedVal.Type,buffer.Type))
                match row.Bounds.IndexCarrier.Range with
                | ValueRange.Bounded(lower,upper) when 0I <= lower && lower <= upper && upper < bigint array.Source.Length -> bounds.Add(lower,upper,array.Source.Length)
                | _ -> dynamicBounds.Add array.Source.Length
                sites.Add site
            | _ -> ()
        for operation in expected do do! exact (MemRefOp operation)
        let immutable, stack = arrays |> List.partition (fun array -> match array.Source.Residence with MemoryResidence.ImmutableProgram _ -> true | _ -> false)
        for _, members in stack |> List.groupBy (fun array -> array.Source.Residence) do
            let capacity = members.Head.Capacity
            do! require (members |> List.forall (fun array -> array.Capacity = capacity)) "Contradictory stack capacity"
            do! require (members |> List.sumBy (fun array ->
                let alignment = array.Source.Alignment
                int64 ((array.Bytes.Length + alignment - 1) / alignment * alignment)) <= capacity) "Mutable arrays exceed shared activation capacity"
        do! Core.WitnessArtifacts.validate catalog.Scope input.Operations input.Text input.WritableStorage catalog
        return { Arrays = immutable; StackArrays = stack; Views = views; Memory = List.ofSeq expected; Sites = Set.ofSeq sites; Bounds = List.ofSeq bounds; DynamicBounds = List.ofSeq dynamicBounds }
    }
