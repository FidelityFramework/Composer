module BackEnd.LLVM.ArrayStorageArtifacts

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

type Array = { Symbol: string; Source: MemoryArrayLiteralWitness; Space: NodeId; Capacity: int64; Bytes: byte list; Claims: ObligationInfo list }
type Plan = { Arrays: Array list; StackArrays: Array list; Views: Map<NodeId, MLIRType>; Memory: MemRefOp list; Sites: Set<NodeId>; Bounds: (bigint * bigint * int) list; DynamicBounds: int list }
let empty = { Arrays = []; StackArrays = []; Views = Map.empty; Memory = []; Sites = Set.empty; Bounds = []; DynamicBounds = [] }
let objects plan = plan.Arrays @ plan.StackArrays
let private require condition message = if not condition then invalidOp ("Array storage correspondence: " + message)

let prepare (input: BackEndInput) =
    let catalog = input.Catalog.Value
    let graph = Alex.Correspondence.graph catalog.Scope
    let rows = graph.Emission.Memory.Operations
    let literals = rows.Values |> Seq.choose (function MemoryWitnessOperation.ArrayLiteral row -> Some row | _ -> None) |> Seq.sortBy _.Site |> Seq.toList
    if literals.IsEmpty then empty else
    let all = input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
    let exact operation = require (all |> List.filter ((=) operation) |> List.length = 1) "Missing or duplicate exact source operation"
    let emission site =
        let row = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = site) |> List.exactlyOne
        Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence |> Result.defaultWith invalidOp
        row
    let ordered site =
        let expected = (emission site).InlineOps
        require (not expected.IsEmpty) "Missing ordered source emission"
        let rec occurrences (body: MLIROp list) =
            let here = if body.Length < expected.Length then 0 else body |> List.windowed expected.Length |> List.filter ((=) expected) |> List.length
            here + (body |> List.sumBy (function
                | FuncOp(FuncDef(_,_,_,body,_)) | Block(_,body) | Region body -> occurrences body
                | SCFOp(SCFOp.If(_,yes,no,_)) -> occurrences yes + (no |> Option.map occurrences |> Option.defaultValue 0)
                | _ -> 0))
        require (occurrences input.Operations = 1) "Source initialization or guarded access lost its exact ordered frontier"
    let value site =
        let row = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = site) |> List.exactlyOne
        Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence |> Result.defaultWith invalidOp
        match row.Result with Alex.Traversal.TransferTypes.TRValue value -> value | _ -> invalidOp "Array operand has no witnessed value"
    let adapt site operand authority (raw: Val) =
        match authority, Alex.Traversal.TransferTypes.meetFor graph site operand with
        | None, None -> raw
        | Some expected, Some(meet,destination) when expected = meet ->
            let sourceType, targetType = TInt(IntWidth meet.From), TInt(IntWidth meet.To)
            require (raw.Type = sourceType) "Array adaptation source carrier differs"
            let conversion =
                match meet.Adapt with
                | MeetKind.ExtendUnsigned -> ArithOp.ExtUI(destination,raw.SSA,sourceType,targetType)
                | MeetKind.ExtendSigned -> ArithOp.ExtSI(destination,raw.SSA,sourceType,targetType)
                | MeetKind.Truncate -> ArithOp.TruncI(destination,raw.SSA,sourceType,targetType)
                | _ -> invalidOp "Unsupported source array adaptation"
            exact (ArithOp conversion)
            { SSA = destination; Type = targetType }
        | _ -> invalidOp "Array adaptation differs from the published source meet"
    let element (row: MemoryArrayLiteralWitness) =
        let ty = SettledScalar.tryType row.Element |> Option.defaultWith (fun () -> invalidOp "Unsupported array element")
        require (match ty with TInt(IntWidth bits) -> List.contains bits [8;16;32;64] && row.ElementBytes = bits / 8 | _ -> false)
            "Only settled byte-addressable integer arrays are admitted"
        ty
    let arrays = literals |> List.map (fun row ->
        let space = match row.Residence with MemoryResidence.ImmutableProgram space | MemoryResidence.Stack(_,space) -> space | _ -> invalidOp "Array residence needs a separate correspondence"
        require (row.Length > 0 && row.Length <= 4096 && row.Elements.Length = row.Length && row.Alignment > 0) "Array extent or alignment is unsupported"
        let ty = element row
        let bytes = row.Initializers |> Option.defaultWith (fun () -> invalidOp "Array lacks source initializer bytes") |> List.collect (fun literal ->
            let number = match literal with NativeLiteral.Int(n, _) -> bigint n | NativeLiteral.UInt(n, _) -> bigint n | _ -> invalidOp "Unsupported array initializer"
            let bits = row.ElementBytes * 8
            require (number >= -(1I <<< (bits-1)) && number < (1I <<< bits)) "Array initializer exceeds its settled element"
            [for index in 0..row.ElementBytes-1 -> byte ((number >>> (index*8)) &&& 255I)])
        require (bytes.Length = row.Length * row.ElementBytes) "Array initializer count differs"
        let claims = row.Participants |> Set.toList |> List.choose (fun id -> graph.CurrentClaims.TryFind id)
                     |> List.filter (fun claim -> match claim.Body with ObligationBody.CapacityFits _ | ObligationBody.ContinuationLayout _ -> true | _ -> false)
        let layout = ObligationBody.ContinuationLayout([for index in 0..row.Length-1 -> index*row.ElementBytes,row.ElementBytes,row.Alignment],bytes.Length,row.Alignment)
        require (claims |> List.filter (fun claim -> claim.Body = layout && List.contains claim graph.Obligations) |> List.length = 1) "Missing exact array layout proof"
        let capacity = claims |> List.choose (fun claim ->
            match claim.Body with
            | ObligationBody.CapacityFits(size, capacity) when size = int64 bytes.Length && List.contains claim graph.Obligations -> Some capacity
            | _ -> None) |> List.exactlyOne
        require (claims.Length = 2 && int64 bytes.Length <= capacity) "Incomplete array source proof inventory"
        let symbol = Alex.Patterns.MemoryPatterns.staticValueName row.Site
        match row.Residence with
        | MemoryResidence.ImmutableProgram _ -> exact (GlobalArray(symbol,TMemRefStatic(row.Length,ty),row))
        | _ -> ordered row.Site
        { Symbol = symbol; Source = row; Space = space; Capacity = capacity; Bytes = bytes; Claims = claims })
    let startup = graph.Emission.Storage.Startup |> Option.get
    let views = input.WritableStorage |> List.choose (fun (_, entry) ->
        match entry.Identity, entry.Shape with
        | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.ValueView _ ->
            let init = startup.Initializers |> List.filter (fun row -> row.Binding = binding) |> List.exactlyOne
            let array = arrays |> List.filter (fun array -> array.Source.Site = init.Initializer) |> List.exactlyOne
            require (match array.Source.Residence with MemoryResidence.ImmutableProgram _ -> true | _ -> false) "Module descriptor cannot retain stack backing"
            require (match graph.Nodes[binding].Kind with SemanticKind.Binding(_,false,_,_) -> true | _ -> false) "Array descriptor binding must be immutable"
            let ty = TMemRef(element array.Source)
            require (Alex.CodeGeneration.TypeMapping.valueTypeAt graph binding = Ok ty) "Array descriptor source type differs"
            Some(binding,ty)
        | _ -> None) |> Map.ofList
    let source id =
        let alias = graph.Emission.Callable.AliasTargets.TryFind id |> Option.defaultWith (fun () -> invalidOp "Array operand lacks a published alias")
        let origin =
            if arrays |> List.exists (fun array -> array.Source.Site = alias) then alias else
            let binding =
                if views.ContainsKey alias then alias else
                match graph.Nodes[alias].Kind with SemanticKind.VarRef(_,Some binding) when views.ContainsKey binding -> binding | _ -> invalidOp "Array operand has no admitted source descriptor"
            startup.Initializers |> List.find (fun init -> init.Binding = binding) |> _.Initializer
        arrays |> List.find (fun array -> array.Source.Site = origin)
    let expected = ResizeArray<MemRefOp>()
    let bounds = ResizeArray<bigint * bigint * int>()
    let dynamicBounds = ResizeArray<int>()
    let sites = ResizeArray<NodeId>()
    for array in arrays do
        let row = array.Source
        let staticType, dynamicType = TMemRefStatic(row.Length,element row), TMemRef(element row)
        let result = value row.Site
        require (result.Type = dynamicType) "Array result carrier differs"
        let buffer = Alex.Traversal.Values.value row.Site 0
        match row.Residence with
        | MemoryResidence.ImmutableProgram _ -> expected.Add(MemRefOp.GetGlobal(buffer,array.Symbol,staticType))
        | MemoryResidence.Stack _ ->
            expected.Add(MemRefOp.Alloca(buffer,staticType,Some row.Alignment))
            for ordinal,(site,adaptation) in List.indexed row.Elements do
                let index = Alex.Traversal.Values.arrayElementIndex row.Site ordinal
                let initial = value site |> adapt row.Site site adaptation
                require (initial.Type = element row) "Mutable array initializer carrier differs"
                exact (IndexOp(IndexOp.IndexConst(index,int64 ordinal)))
                expected.Add(MemRefOp.Store(initial.SSA,buffer,[index],initial.Type,staticType))
        | _ -> invalidOp "Unsupported array residence"
        expected.Add(MemRefOp.Cast(result.SSA,Alex.Traversal.Values.value row.Site 0,staticType,dynamicType))
        sites.Add row.Site
    for KeyValue(site, operation) in rows do
        let v = Alex.Traversal.Values.value site
        match operation with
        | MemoryWitnessOperation.ArrayExtent row ->
            let array, buffer, result = source row.Source, value row.Source, value site
            require (row.Element = array.Source.Element && buffer.Type = TMemRef(element array.Source)
                     && row.Result.Range = ValueRange.Bounded(bigint array.Source.Length,bigint array.Source.Length)) "Array extent differs from its source object"
            exact (IndexOp(IndexOp.IndexConst(v 0,0L)))
            expected.Add(MemRefOp.Dim(v 1,buffer.SSA,v 0,buffer.Type))
            exact (IndexOp(IndexOp.IndexCastU(result.SSA,v 1,TIndex,Alex.CodeGeneration.TypeMapping.scalarCarrierType row.Result |> Result.defaultWith invalidOp)))
            sites.Add site
        | MemoryWitnessOperation.ArrayAccess row ->
            let array, buffer, index = source row.Buffer, value row.Buffer, value row.Bounds.Index
            require (row.Element = array.Source.Element
                     && row.Index = row.Bounds.Index && row.Buffer = row.Bounds.Buffer
                     && buffer.Type = TMemRef(element array.Source)
                     && Ok index.Type = Alex.CodeGeneration.TypeMapping.scalarCarrierType row.Bounds.IndexCarrier
                     && graph.Emission.Storage.Requirements.TryFind row.Bounds.Requirement.Site = Some row.Bounds.Requirement)
                "Array access differs from its exact source operands or bounds requirement"
            require (row.Bounds.ExtentCarrier.Range = ValueRange.Bounded(bigint array.Source.Length,bigint array.Source.Length)) "Array bounds extent differs"
            let condition = value row.Bounds.Requirement.Condition
            require (condition.Type = TInt(IntWidth 1)) "Array guard is not Boolean"
            let guard = Assert(condition.SSA,row.Bounds.Requirement.Diagnostic)
            exact guard
            let continuation = (emission site).InlineOps
            require (not continuation.IsEmpty) "Missing source array continuation"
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
            require (guarded input.Operations) "Array access is not after its exact guard in the same block"
            require (match index.Type,input.PointerBits with TInt(IntWidth bits),Ok pointerBits -> bits > 0 && bits <= pointerBits | _ -> false) "Array index exceeds the source pointer carrier"
            let cast = if row.Bounds.IndexUnsigned then IndexOp.IndexCastU(v 0,index.SSA,index.Type,TIndex) else IndexOp.IndexCastS(v 0,index.SSA,index.Type,TIndex)
            exact (IndexOp cast)
            match row.Value with
            | None ->
                expected.Add(MemRefOp.Load(v 1,buffer.SSA,[v 0],element array.Source,buffer.Type))
                let result = adapt site site row.Adaptation {SSA = v 1; Type = element array.Source}
                require (value site = result) "Array load result differs from its witnessed result"
            | Some stored ->
                require (match array.Source.Residence with MemoryResidence.Stack _ -> true | _ -> false) "Store targets immutable backing"
                let stored = value stored |> adapt site stored row.Adaptation
                require (stored.Type = element array.Source) "Array store carrier differs"
                expected.Add(MemRefOp.Store(stored.SSA,buffer.SSA,[v 0],stored.Type,buffer.Type))
            match row.Bounds.IndexCarrier.Range with
            | ValueRange.Bounded(lower,upper) when 0I <= lower && lower <= upper && upper < bigint array.Source.Length -> bounds.Add(lower,upper,array.Source.Length)
            | _ -> dynamicBounds.Add array.Source.Length
            sites.Add site
        | _ -> ()
    for operation in expected do exact (MemRefOp operation)
    let immutable, stack = arrays |> List.partition (fun array -> match array.Source.Residence with MemoryResidence.ImmutableProgram _ -> true | _ -> false)
    for _, members in stack |> List.groupBy (fun array -> array.Source.Residence) do
        let capacity = members.Head.Capacity
        require (members |> List.forall (fun array -> array.Capacity = capacity)) "Contradictory stack capacity"
        require (members |> List.sumBy (fun array ->
            let alignment = array.Source.Alignment
            int64 ((array.Bytes.Length + alignment - 1) / alignment * alignment)) <= capacity) "Mutable arrays exceed shared activation capacity"
    Core.WitnessArtifacts.validate catalog.Scope input.Operations input.Text input.WritableStorage catalog |> Result.defaultWith invalidOp
    { Arrays = immutable; StackArrays = stack; Views = views; Memory = List.ofSeq expected; Sites = Set.ofSeq sites; Bounds = List.ofSeq bounds; DynamicBounds = List.ofSeq dynamicBounds }
