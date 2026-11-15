/// CIRCT realization of the complete source Mealy contract. Source declaration
/// interpretation and pin assignment have already ended in Baker.
module BackEnd.CIRCT.HardwareRealization

open System.Globalization
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Alex.Dialects.Core.Serialize
open Core.Types.Pipeline
module Representation = Alex.CodeGeneration.TypeMapping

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
let private require condition reason : Result<unit, string> = if condition then Ok () else Error reason
let private needOption reason : 'T option -> Result<'T, string> = function Some value -> Ok value | None -> Error reason
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let private foldList (f: 'State -> 'T -> Result<'State, string>) (initial: 'State) (xs: 'T list) : Result<'State, string> =
    let rec loop state = function
        | [] -> Ok state
        | x :: rest ->
            match f state x with
            | Ok next -> loop next rest
            | Error err -> Error err
    loop initial xs

let private representationType rep = Representation.representationType rep

/// Target payloads remain in this backend; Alex supplies only neutral frames.
let internal formatTargetModule pointer moduleName operations : Result<string, string> =
    let rec operationText operation =
        result {
            let! frame = containerFrame pointer operation
            match frame with
            | Some parts -> return! partsText parts
            | None ->
                match operation with
                | RawMLIR text -> return text
                | MmioLoad _ | MmioStore _ -> return! Error "CIRCT MMIO target realization is not implemented for the selected backend"
                | _ -> return! opToString pointer operation
        }
    and partsText parts =
        parts |> mapList (function
            | Text text -> Ok text
            | Children(prefix, separator, children) ->
                children |> mapList (fun child -> operationText child |> Result.map (fun t -> prefix + t))
                |> Result.map (String.concat separator)
            | NamedChildren(prefix, separator, arguments, children) ->
                children |> mapList (fun child -> operationText child |> Result.map (fun t -> prefix + t))
                |> Result.map (fun rendered ->
                    let body = String.concat separator rendered
                    arguments |> List.indexed |> List.rev
                    |> List.fold (fun (text:string) (ordinal,name) -> text.Replace(sprintf "%%arg%d" ordinal,sprintf "%%%s" name)) body))
        |> Result.map (String.concat "")
    moduleFrame moduleName operations |> partsText

let private moduleFor (pointer: Result<int,string>) (stepSymbol: string) (plan: HardwareModuleWitness) : Result<MLIROp, string> =
    result {
        let operations = ResizeArray<MLIROp>()
        // Names are local to this backend-created hw.module region.
        let mutable next = 0
        let fresh () =
            let result = V(NodeId.value plan.Site, next)
            next <- next + 1
            result
        let append operation = operations.Add operation
        let hw operation = append (MLIROp.HWOp operation)
        let constant value ty =
            result {
                let res = fresh ()
                // Decimal text retains the source integer, including unsigned values
                // outside the tooling host's signed 64-bit range.
                let! tyStr = typeToString pointer ty
                append (MLIROp.RawMLIR(sprintf "%s = arith.constant %s : %s"
                            (ssaToString res) ((value:bigint).ToString(CultureInfo.InvariantCulture)) tyStr))
                return res
            }
        let bit = TInt(IntWidth 1)
        let! reset = plan.Pins.Reset |> needOption "Published hardware plan lacks its explicit reset."
        let clock = Arg 0
        let! one = constant 1I bit
        let resetSignal =
            if reset.IsExternal then
                if reset.ActiveHigh then Arg 1 else
                let inverted = fresh ()
                append (MLIROp.CombOp(CombXor(inverted, Arg 1, one, bit)))
                inverted
            else
                let initial, seen, active = fresh (), fresh (), fresh ()
                // CIRCT seq.compreg initial is an explicit immutable value. This
                // realizes the declared one-cycle POR; no device INIT default is assumed.
                // https://circt.llvm.org/docs/Dialects/Seq/#seqinitial-circtseqinitialop
                append (MLIROp.RawMLIR(sprintf "%s = seq.initial () {\n  %%zero = arith.constant 0 : i1\n  seq.yield %%zero : i1\n} : () -> !seq.immutable<i1>" (ssaToString initial)))
                append (MLIROp.RawMLIR(sprintf "%s = seq.compreg %s, %s initial %s : i1"
                            (ssaToString seen) (ssaToString one) (ssaToString clock) (ssaToString initial)))
                append (MLIROp.CombOp(CombXor(active, seen, one, bit)))
                active
        let! stateType = representationType plan.StateRepresentation
        let! resultType = representationType plan.ResultRepresentation
        let! stateFields =
            match stateType with TStruct(fields, _) -> Ok fields | _ -> Error "Source hardware state is not a record."
        do! require (plan.ResetFields.Length = stateFields.Length) "Published hardware reset fields differ from source state fields."
        let registers = stateFields |> List.map (fun (_, ty) -> fresh (), ty)
        let nextFields = stateFields |> List.map (fun _ -> fresh ())
        for field, (register, ty), nextState in List.zip3 plan.ResetFields registers nextFields do
            let! initial = constant field.Reset ty
            append (MLIROp.SeqOp(SeqCompreg(register, nextState, clock, Some(resetSignal, initial), ty)))
        let state = fresh ()
        hw (HWStructCreate(state, registers, stateType))
        let baseArgument = if reset.IsExternal then 2 else 1
        let! inputPairs =
            plan.InputPorts |> List.indexed |> mapList (fun (index, port) ->
                result {
                    let! repTy = representationType port.Representation
                    return port.Path, (Arg(baseArgument + index), repTy)
                })
        let inputs = Map.ofList inputPairs
        let rec pack path representation =
            result {
                let! ty = representationType representation
                match representation with
                | ValueRepresentation.Record(fields, _) ->
                    let! operands = fields |> mapList (fun (name, field) -> pack (path @ [name]) field)
                    let res = fresh ()
                    hw (HWStructCreate(res, operands, ty))
                    return res, ty
                | _ ->
                    match inputs.TryFind path with
                    | Some(value, actual) when actual = ty -> return value, ty
                    | _ -> return! Error "Published input port path does not retain its exact physical value."
            }
        let! packedInput =
            match plan.InputRepresentation with
            | Some rep -> pack [] rep |> Result.map List.singleton
            | None -> Ok []
        let arguments = (state, stateType) :: packedInput
        do! require (arguments.Length = plan.Parameters.Length) "Published hardware Step parameter count differs from its state/input contract."
        let instance = fresh ()
        let namedArguments = List.map2 (fun (name, _) (ssa, ty) -> name, ssa, ty) plan.Parameters arguments
        hw (HWInstance(instance, "step", stepSymbol, namedArguments, ["result", resultType]))
        let extract source sourceType name =
            result {
                let fieldType =
                    match sourceType with
                    | TStruct(fields, _) -> fields |> List.tryFind (fst >> (=) name) |> Option.map snd
                    | _ -> None
                let! fieldType = fieldType |> needOption "Published hardware port/result path lacks its field representation."
                let res = fresh ()
                hw (HWStructExtract(res, source, name, sourceType))
                return res, fieldType
            }
        let! nextState, output =
            if resultType = stateType then Ok ((instance, stateType), None)
            else
                result {
                    let! item1 = extract instance resultType "Item1"
                    let! item2 = extract instance resultType "Item2"
                    return item1, Some item2
                }
        List.zip stateFields nextFields |> List.iter (fun ((name, _), res) ->
            hw (HWStructExtract(res, fst nextState, name, snd nextState)))
        let! outputs =
            plan.OutputPorts |> mapList (fun port ->
                result {
                    let! source = output |> needOption "Published output ports lack their Step output component."
                    let! value, ty = port.Path |> foldList (fun (ssa, ty) field -> extract ssa ty field) source
                    let! expectedTy = representationType port.Representation
                    do! require (ty = expectedTy) "Published output port changed representation."
                    return value, ty
                })
        hw (HWOutput outputs)
        let! inputPortDeclarations =
            plan.InputPorts |> mapList (fun port ->
                representationType port.Representation |> Result.map (fun ty -> port.Name, ty))
        let ports =
            [yield plan.Pins.Clock.PortName, TSeqClock
             if reset.IsExternal then yield reset.PortName, bit
             yield! inputPortDeclarations]
        let! outputPorts =
            plan.OutputPorts |> mapList (fun port ->
                representationType port.Representation |> Result.map (fun ty -> port.Name, ty))
        return MLIROp.HWOp(HWModule(plan.Name, ports, outputPorts, List.ofSeq operations))
    }

let private declarations (input: BackEndInput) : Result<Map<NodeId, string>, string> =
    result {
        do! require (input.Text <> NeedsTargetRealization)
                "CIRCT MMIO target realization is not implemented for the selected backend"
        let! catalog = input.Catalog |> needOption "CIRCT realization requires the current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let published = graph.Emission.Spatial
        let plans = input.Operations |> List.choose (function MLIROp.SpatialModule(SpatialModuleWitness.Hardware plan) -> Some plan | _ -> None)
        do! require ((plans |> List.map _.Site |> List.sort) = (published.Hardware.Keys |> Seq.toList))
                "CIRCT input lost or duplicated a published hardware declaration."
        do! require (not (input.Operations |> List.exists (function
                | MLIROp.SpatialModule(SpatialModuleWitness.Kernel _)
                | MLIROp.FuncOp(BoundaryFuncDecl _ | IntrinsicWriteDecl _) -> true
                | _ -> false)))
                "CIRCT has no realization for kernel or foreign runtime declarations."
        let! pairs =
            plans |> mapList (fun plan ->
                result {
                    do! require (published.Hardware.TryFind plan.Site = Some plan) "CIRCT hardware plan differs from current source publication."
                    let! symbol =
                        Alex.CodeGeneration.CallableSymbols.tryBinding graph plan.Implementation
                        |> needOption "The source Step implementation lacks its published symbol."
                    let! parameterTypes = plan.StateRepresentation :: Option.toList plan.InputRepresentation |> mapList representationType
                    do! require (plan.Parameters.Length = parameterTypes.Length) "Published hardware Step parameter count differs from its state/input contract."
                    let expectedInputs = List.map2 (fun (name, _) ty -> name, ty) plan.Parameters parameterTypes
                    let! resultRep = representationType plan.ResultRepresentation
                    let expectedOutputs = ["result", resultRep]
                    match input.Operations |> List.choose (function MLIROp.HWOp(HWModule(name, inputs, outputs, _)) when name = symbol -> Some(inputs,outputs) | _ -> None) with
                    | [inputs,outputs] when inputs = expectedInputs && outputs = expectedOutputs ->
                        return plan.Site, symbol
                    | _ ->
                        return! Error "The witnessed Step declaration does not match the exact published hardware signature."
                })
        return Map.ofList pairs
    }

let validate (input: BackEndInput) (_context: BackEndContext) =
    declarations input
    |> Result.map ignore
    |> Result.mapError (fun msg -> "CIRCT hardware admission: " + msg)

let realize (input: BackEndInput) : Result<BackEndInput * string,string> =
    result {
        let! symbols = declarations input
        let! operations =
            input.Operations |> mapList (function
                | MLIROp.SpatialModule(SpatialModuleWitness.Kernel _) ->
                    Error "A kernel module has no CIRCT realization."
                | MLIROp.SpatialModule(SpatialModuleWitness.Hardware plan) ->
                    moduleFor input.PointerBits symbols[plan.Site] plan
                | operation -> Ok operation)
        let! text = formatTargetModule input.PointerBits input.ModuleName operations
        return { input with Operations = operations }, text
    }
    |> Result.mapError (fun msg -> "CIRCT hardware realization: " + msg)
