module Clef.Compiler.Editor.Tests

open System
open System.IO
open System.Security.Cryptography
open System.Text
open System.Threading
open System.Reflection
open Fidelity.Data.JSON
open Clef.Compiler.Editor
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.NativeTypedTree.DimensionAlgebra
open Clef.Compiler.PSGSaturation.SemanticGraph.Types

let check condition message = if not condition then failwith message
let equal expected actual = check (expected = actual) $"Expected {expected}; got {actual}"
let get (value: 'a option) = value |> Option.defaultWith (fun () -> failwith "Expected a current result")

let root = Path.Combine(Path.GetTempPath(), "ccs-editor-tests-" + Guid.NewGuid().ToString("N"))
let write (name: string) (text: string) =
    let file = Path.Combine(root, name)
    Directory.CreateDirectory(Path.GetDirectoryName file) |> ignore
    File.WriteAllText(file, text)
    file

let programLifetimeChecks () =
    ProgramLifetimeProjection.run (Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../Fixtures/ProgramLifetime")))
        (Path.Combine(root, "program-lifetime"))

let inputFileChecks () =
    let commonSources = [ "declarations/sources/Common.clef"; "declarations/sources/Alternate.clef" ]
    let common = write commonSources[0] "module Common\nlet value = 1\n"
    let alternate = write commonSources[1] "module Common\nlet value = 2\n"
    let left = write "code/Left.clef" "module Left\nlet value = Common.value\n"
    let right = write "code/Right.clef" "module Right\nlet value = Common.value\n"
    let main = write "app/Main.clef" "module Main\nlet value = Left.value + Right.value\n"
    let manifest dependencies sources =
        $"[package]\nname = \"input-files\"\n[compilation]\ntarget = \"library\"\n[dependencies]\n{dependencies}\n[build]\nsources = [{sources}]\noutput_kind = \"library\"\n"
    let commonManifest = write "declarations/deep/Common.fidproj" (manifest "" "\"../sources/Common.clef\"")
    let commonDependency = "common = { path = \"../declarations/deep/Common.fidproj\" }"
    let leftManifest = write "manifests/Left.fidproj" (manifest commonDependency "\"../code/Left.clef\"")
    let rightManifest = write "manifests/Right.fidproj" (manifest commonDependency "\"../code/Right.clef\"")
    let mainManifest = write "app/App.fidproj" (manifest
        "left = { path = \"../manifests/Left.fidproj\" }\nright = { path = \"../manifests/Right.fidproj\" }" "\"Main.clef\"")
    let session = EditorSession(mainManifest)
    let first = session.CheckAsync(Map.empty).Result |> get
    check first.Failure.IsNone $"Dependency fixture failed: {first.Failure}"
    equal [common; left; right; main] (first.Sources |> List.map (fun source -> source.FilePath))
    equal (Set.ofList [mainManifest; leftManifest; rightManifest; commonManifest; common; left; right; main]) (Set.ofList first.InputFiles)
    equal first.InputFiles.Length (Set.count (Set.ofList first.InputFiles))
    File.WriteAllText(commonManifest, manifest "" "\"../sources/Alternate.clef\"")
    let next = session.CheckAsync(Map.empty).Result |> get
    check (List.contains alternate next.InputFiles) "Manifest edit did not replace the watched source."
    check (not (List.contains common next.InputFiles)) "Removed source remained in the current input set."
    equal [alternate; left; right; main] (next.Sources |> List.map (fun source -> source.FilePath))
    File.Delete commonManifest
    let failed = session.CheckAsync(Map.empty).Result |> get
    check failed.Failure.IsSome "Deleted dependency manifest must fail the check."
    check (List.contains commonManifest failed.InputFiles) "Missing referenced manifest must remain observable for repair."
    printfn "PASS exact external manifest/source inputs, diamond dependencies, manifest edit and repair paths"

module Discharge = Clef.Compiler.Nanopass.ObligationDischarge
module ResourceProof = Fidelity.PSG.ResourceProof

/// The editor view of one compiler obligation, projected as Session.fs does.
let viewOf (info: ObligationInfo) : ObligationView =
    let query, missing =
        match Discharge.trySmtLib [ info ] with
        | Ok query -> Some query, []
        | Error rows -> None, rows |> List.collect _.MissingPremises
    { Id = info.Id; NodeId = 1; Kind = info.Kind; Logic = info.Logic; Statement = info.Statement
      Source = info.Source; Refs = info.Refs; Range = None; Premises = []
      SmtLib = query; QueryHash = query |> Option.map (Encoding.UTF8.GetBytes >> SHA256.HashData >> Convert.ToHexStringLower)
      MissingPremises = missing; PremisesSmtLib = None; Role = None; TrustedBase = []; Obligation = info }

let prove (obligation: ObligationView) =
    ProofReceipts.checkAsync obligation CancellationToken.None |> fun work -> work.GetAwaiter().GetResult()

/// The compiler run's refusal for one obligation: the text every editor detail must equal.
let compilerReason overrideProjection (info: ObligationInfo) =
    match Discharge.dischargeWithProjectionOverride overrideProjection [ info ] with
    | Ok _ -> None
    | Error reason -> Some reason

/// An editor result is clef's receipt: its detail is the compiler run's reason byte for byte.
let fromClef overrideProjection (info: ObligationInfo) (result: ProofResult) =
    let receipt = result.Receipt |> get
    equal info.Id receipt.ObligationId
    equal (compilerReason overrideProjection info) result.Detail
    equal receipt.Reason result.Detail
    equal (ProofReceipts.state receipt.Verdict) result.State

let proofChecks (obligation: ObligationView) =
    let real = prove obligation
    equal "proved" real.State
    equal None real.Detail
    equal obligation.QueryHash real.QueryHash
    fromClef (fun _ -> None) obligation.Obligation real
    let plain id body : ObligationInfo =
        { Id = id; Kind = "capacity-positive"; Logic = "QF_LIA"; Statement = "declared capacity is positive"
          Source = "editor.clef:3:5"; Refs = []; Body = body }
    let check' (info: ObligationInfo) expected =
        let result = prove (viewOf info)
        equal expected result.State
        fromClef (fun _ -> None) info result
        result
    check' (plain "editor_capacity_four" (ObligationBody.CapacityPositive 4)) "proved" |> ignore
    let refuted = check' (plain "editor_capacity_zero" (ObligationBody.CapacityPositive 0)) "refuted"
    equal (Some "Obligation 'editor_capacity_zero' (editor.clef:3:5) was not discharged: solver returned 'sat'") refuted.Detail
    let pending = check' (plain "editor_capacity_pending" (ObligationBody.Pending [ "read scope is unavailable" ])) "pending"
    equal (Some (Discharge.DesignTimeVerdict.Pending [ "read scope is unavailable" ])) (pending.Receipt |> Option.map _.Verdict)
    // A budget clef could not spend is clef's undecided verdict and wording, never a proof.
    let exhausted = { Discharge.DesignTimeBudget.PerQuery = TimeSpan.FromSeconds 2.; Discharge.DesignTimeBudget.Total = TimeSpan.Zero }
    let fresh = viewOf (plain ("editor_budget_" + Guid.NewGuid().ToString("N")) (ObligationBody.CapacityPositive 7919))
    let undecided = ProofReceipts.checkAsyncWith exhausted (fun _ -> None) fresh CancellationToken.None |> fun work -> work.GetAwaiter().GetResult()
    equal "unknown" undecided.State
    equal (Some "cvc5 was not run: the design-time budget of 0 ms was exhausted") undecided.Detail
    let previousSolver = Environment.GetEnvironmentVariable "CLEF_CVC5"
    try
        let missingSolver = Path.Combine(root, "missing-cvc5-" + Guid.NewGuid().ToString("N"))
        Environment.SetEnvironmentVariable("CLEF_CVC5", missingSolver)
        let unavailable = prove (viewOf (plain ("editor_no_solver_" + Guid.NewGuid().ToString("N")) (ObligationBody.CapacityPositive 4)))
        equal "unavailable" unavailable.State
        equal missingSolver unavailable.Solver
        equal (Some Discharge.DesignTimeVerdict.SolverUnavailable) (unavailable.Receipt |> Option.map _.Verdict)
        equal (unavailable.Receipt |> Option.bind _.Reason) unavailable.Detail
        check unavailable.Detail.IsSome "An unavailable solver must retain clef's reason."
        let wire = Lattice.Server.ProofView.verdict Discharge.DesignTimeVerdict.SolverUnavailable
        equal (Core.JsonEncoding.object [ "case", Core.JsonEncoding.text "SolverUnavailable" ]) wire
    finally
        Environment.SetEnvironmentVariable("CLEF_CVC5", previousSolver)
    use cancelled = new CancellationTokenSource()
    cancelled.Cancel()
    let mutable observed = false
    try ProofReceipts.checkAsync obligation cancelled.Token |> fun work -> work.GetAwaiter().GetResult() |> ignore
    with :? OperationCanceledException -> observed <- true
    check observed "Caller cancellation must not be reported as a solver verdict."
    printfn "PASS clef design-time receipts: proved/refuted/pending/undecided verbatim and cancellation boundaries"

/// Composer #128: a tautological clause, x >= 0 || x < 0, holds without any
/// premise. The editor's proof view shows clef's exact non-vacuity refusal,
/// the per-clause receipt and the typed verdict, and no wording of its own.
let tautologyProofViewChecks () =
    let x = ResourceProof.Expr.Variable "x"
    let zero = ResourceProof.Expr.Integer 0I
    let ten = ResourceProof.Expr.Integer 10I
    let projection conclusion : ResourceProof.Projection =
        { Declarations = [ "x", ResourceProof.Sort.Integer ]
          ParticipantRoles = [ "value", "x" ]
          Premises = ResourceProof.Expr.And [ ResourceProof.Expr.LessOrEqual(zero, x); ResourceProof.Expr.LessOrEqual(x, ten) ]
          Conclusion = conclusion
          Alternatives = [] }
    let info id statement : ObligationInfo =
        { Id = id; Kind = "editor-clause-control"; Logic = "QF_LIA"; Statement = statement
          Source = "tautology.clef:4:5"; Refs = []; Body = ObligationBody.CapacityPositive 1 }
    let tautological = info "editor_tautology" "x >= 0 || x < 0"
    let ordinary = info "editor_bounded" "0 <= x && x <= 10"
    let laws =
        Map.ofList [
            tautological.Id, projection (ResourceProof.Expr.Or [ ResourceProof.Expr.LessOrEqual(zero, x); ResourceProof.Expr.LessThan(x, zero) ])
            ordinary.Id, projection (ResourceProof.Expr.And [ ResourceProof.Expr.LessOrEqual(zero, x); ResourceProof.Expr.LessOrEqual(x, ten) ]) ]
    let overrideProjection (ob: ObligationInfo) = laws.TryFind ob.Id
    let run (ob: ObligationInfo) =
        ProofReceipts.checkAsyncWith ProofReceipts.budget overrideProjection (viewOf ob) CancellationToken.None
        |> fun work -> work.GetAwaiter().GetResult()

    // Control: the same premises with falsifiable clauses prove.
    let proved = run ordinary
    equal "proved" proved.State
    fromClef overrideProjection ordinary proved

    let refused = run tautological
    fromClef overrideProjection tautological refused
    let clause = "(or (<= 0 x) (< x 0))"
    let reason = sprintf "obligation editor_tautology (editor-clause-control) clause 0 is valid without premises: %s" clause
    equal "vacuous" refused.State
    equal (Some reason) refused.Detail
    let receipt = refused.Receipt |> get
    equal (Discharge.DesignTimeVerdict.ValidWithoutPremises(0, clause)) receipt.Verdict
    equal [ Some 0, Some clause, "unsat" ] (receipt.NonVacuity |> List.map (fun row -> row.ClauseIndex, row.Clause, row.Verdict))
    check (receipt.Premises.IsEmpty && receipt.Evidence.IsEmpty) "A vacuous clause must stop before premise and evidence queries."

    // The proof view the language server returns for this obligation.
    let field name value = Core.JsonEncoding.field name value
    let wire = Lattice.Server.ProofView.obligation (viewOf tautological) refused
    let status = field "status" wire
    equal (JsonValue.String "vacuous") (field "state" status)
    equal (JsonValue.String reason) (field "detail" status)
    let verdict = field "verdict" status
    equal (JsonValue.String "ValidWithoutPremises") (field "case" verdict)
    equal (JsonValue.String clause) (field "clause" verdict)
    equal (Core.JsonEncoding.integer 0) (field "clauseIndex" verdict)
    match field "nonVacuity" wire with
    | JsonValue.Array [ row ] ->
        equal (JsonValue.String "psg-nonvacuity") (field "stage" row)
        equal (Core.JsonEncoding.integer 0) (field "clauseIndex" row)
        equal (JsonValue.String clause) (field "clause" row)
        equal (JsonValue.String "unsat") (field "verdict" row)
        equal (JsonValue.Array [ JsonValue.String "x" ]) (field "participantVariables" row)
    | other -> failwith $"The proof view lost clef's per-clause receipt: {other}"
    equal (field "nonVacuity" wire) (field "clauseResults" wire)
    equal (JsonValue.Array []) (field "evidence" wire)
    let provedWire = Lattice.Server.ProofView.obligation (viewOf ordinary) proved
    equal JsonValue.Null (field "detail" (field "status" provedWire))
    let span = { FilePath = "/proof.clef"; StartLine = 3; StartCharacter = 4; EndLine = 3; EndCharacter = 8 }
    let located = { viewOf tautological with Range = Some span }
    for state, severity in ["refuted", 1; "vacuous", 1; "counterexample", 1; "pending", 3] do
        let detail = "clef's exact " + state + " reason"
        let result = { refused with State = state; Detail = Some detail }
        let file, diagnostic = Lattice.Server.ProofView.diagnostic located result |> get
        equal "/proof.clef" file
        equal (Core.JsonEncoding.integer severity) (field "severity" diagnostic)
        equal (JsonValue.String located.Id) (field "code" diagnostic)
        equal (JsonValue.String "CCS") (field "source" diagnostic)
        equal (JsonValue.String detail) (field "message" diagnostic)
        equal (Core.JsonEncoding.integer 3) (field "line" (field "start" (field "range" diagnostic)))
        equal (Core.JsonEncoding.integer 4) (field "character" (field "start" (field "range" diagnostic)))
    equal None (Lattice.Server.ProofView.diagnostic located proved)
    printfn "PASS tautological clause x >= 0 || x < 0 shows clef's exact non-vacuity refusal in the proof view"

let foreignProofChecks () =
    let id value =
        Clef.Compiler.NativeTypedTree.NativeTypes.NodeId value

    let hypothesis: ForeignResultHypothesis =
        {
            Quote = id 4
            Declaration = id 1
            Identity = "posix-read"
            Version = "profile-1"
            Source = "pilot/read"
            Lower = ForeignResultBound.Constant -1I
            Upper = ForeignResultBound.Argument 0
        }

    let model: ForeignResultCoverageModel =
        {
            Application =
                {
                    Declaration = id 1
                    Call = id 2
                    Context = [ id 5 ]
                    Hypothesis = Some hypothesis
                    Arguments =
                        [
                            {
                                Index = 0
                                Node = id 3
                                Enclosure = ValueRange.Bounded(4I, 4I)
                            }
                        ]
                }
            Role = ForeignResultProofRole.LogicalCoverage
            ResultRange = ValueRange.Bounded(-1I, 4I)
            Destination = ValueRange.Bounded(-8I, 7I)
            DestinationDeclaration = Some(id 6)
            Abi = Some(id 7)
            AbiRange = ValueRange.Bounded(-8I, 7I)
            AbiIdentity = Some "issued-abi"
            DestinationIdentity = Some "issued-destination"
        }

    let projection =
        typeof<EditorSnapshot>.Assembly.GetType("Clef.Compiler.Editor.Projection", true)

    let invoke name argument =
        let methodInfo =
            projection.GetMethod(name, BindingFlags.Static ||| BindingFlags.Public ||| BindingFlags.NonPublic)

        check (not (isNull methodInfo)) ("Existing editor projection missing: " + name)
        methodInfo.Invoke(null, [| argument |])

    let view (current: ForeignResultCoverageModel) =
        let info: ObligationInfo =
            {
                Id = "editor_foreign"
                Kind = "foreign-result-coverage"
                Logic = "QF_LIA"
                Statement = "conditional foreign result"
                Source = "read.clef:4:2"
                Refs = []
                Body = ObligationBody.ForeignResultCoverage current
            }

        let query, missing =
            match Clef.Compiler.Nanopass.ObligationDischarge.trySmtLib [ info ] with
            | Ok query -> Some query, []
            | Error rows -> None, rows |> List.collect _.MissingPremises

        let role, trusted =
            invoke "ledgerFields" (box info)
            :?> Result<string option * JsonValue list, string>
            |> Result.defaultWith failwith

        let premises = invoke "premisesQuery" (box info) :?> string option

        {
            Id = info.Id
            NodeId = 1
            Kind = info.Kind
            Logic = info.Logic
            Statement = info.Statement
            Source = info.Source
            Refs = []
            Range = None
            Premises = []
            SmtLib = query
            QueryHash =
                query
                |> Option.map (Encoding.UTF8.GetBytes >> SHA256.HashData >> Convert.ToHexStringLower)
            MissingPremises = missing
            PremisesSmtLib = premises
            Role = role
            TrustedBase = trusted
            Obligation = info
        }

    // Every foreign verdict is clef's receipt; its detail is the compiler run's reason.
    let run (candidate: ObligationView) =
        let result = prove candidate
        fromClef (fun _ -> None) candidate.Obligation result
        result

    let ready = view model
    equal (Some "logical-coverage") ready.Role
    equal 2 ready.TrustedBase.Length

    let field name =
        function
        | JsonValue.Object fields -> fields |> List.find (fst >> (=) name) |> snd
        | _ -> failwith "Compiler trusted-base entry is not an object."

    equal (JsonValue.String "external-execution-hypothesis") (field "kind" ready.TrustedBase[0])
    equal (JsonValue.String hypothesis.Identity) (field "identity" ready.TrustedBase[0])
    equal (JsonValue.String hypothesis.Version) (field "version" ready.TrustedBase[0])
    equal (JsonValue.String hypothesis.Source) (field "source" ready.TrustedBase[0])
    equal (JsonValue.String "stated-target-abi") (field "kind" ready.TrustedBase[1])
    equal (JsonValue.String "issued-abi") (field "identity" ready.TrustedBase[1])
    let proved = run ready
    equal "proved" proved.State
    equal None proved.Detail
    check (proved.Receipt |> Option.exists (fun receipt -> not receipt.Premises.IsEmpty && not receipt.NonVacuity.IsEmpty))
        "A conditional proof lost clef's premise and per-clause receipts."

    equal
        "refuted"
        (run (
            view
                { model with
                    Destination = ValueRange.Bounded(2I, 2I)
                }
        ))
            .State

    let contradictory =
        { model with
            Application =
                { model.Application with
                    Hypothesis =
                        Some
                            { hypothesis with
                                Lower = ForeignResultBound.Constant 5I
                                Upper = ForeignResultBound.Constant 4I
                            }
                }
        }

    equal "vacuous" (run (view contradictory)).State

    let empty =
        { model with
            Application =
                { model.Application with
                    Arguments =
                        [
                            { model.Application.Arguments.Head with
                                Enclosure = ValueRange.Empty
                            }
                        ]
                }
        }
    // The sole negated claim is unsat here too; accepting it without the
    // satisfiability query would incorrectly report a vacuous setup as proved.
    equal "vacuous" (run (view empty)).State

    let unknown =
        { model with
            Application =
                { model.Application with
                    Arguments =
                        [
                            { model.Application.Arguments.Head with
                                Enclosure = ValueRange.Unbounded
                            }
                        ]
                }
        }

    equal "pending" (run (view unknown)).State

    let missing =
        view
            { model with
                Application =
                    { model.Application with
                        Hypothesis = None
                    }
            }

    equal 1 missing.TrustedBase.Length
    equal "pending" (run missing).State
    printfn
        "PASS compiler foreign metadata and clef's conditional receipts: proved/refuted/vacuous/pending verbatim"

let proofDispatchChecks () =
    // Receipt mechanics use a plain compiler obligation; source correspondence
    // is established separately by the compiler-backed editor checks below.
    proofChecks (viewOf { Id = "editor_dispatch"; Kind = "capacity-positive"; Logic = "QF_LIA"
                          Statement = "dispatch test"; Source = "test"; Refs = []; Body = ObligationBody.CapacityPositive 2 })
    tautologyProofViewChecks ()
    foreignProofChecks ()
    LifetimeChecks.run ()

let dimensionalSolverChecks () =
    let basis owner name =
        Dimension.ofBase { Name = name; Module = [owner] }
    let m, s = basis "Units" "m", basis "Units" "s"
    let u = Dimension.ofVar { Id = 10001; Name = Some "u" }
    let v = Dimension.ofVar { Id = 10002; Name = Some "v" }
    let quotient left right = Dimension.mul left (Dimension.inv right)
    let cases = [
        "quotient", DimensionalRule.Quotient, m, s, Some (quotient m s), "proved"
        "corrupt quotient result", DimensionalRule.Quotient, m, s, Some m, "refuted"
        "product", DimensionalRule.Product, m, s, Some (Dimension.mul m s), "proved"
        "same dimension", DimensionalRule.SameDimension, m, m, Some m, "proved"
        "incompatible operands", DimensionalRule.SameDimension, m, s, Some m, "refuted"
        "corrupt sum result", DimensionalRule.SameDimension, m, m, Some s, "refuted"
        "comparison", DimensionalRule.Comparison, m, m, None, "proved"
        "incompatible comparison", DimensionalRule.Comparison, m, s, None, "refuted"
        "formal measure variables", DimensionalRule.Quotient, u, v, Some (quotient u v), "proved"
        "exchanged formal variables", DimensionalRule.Quotient, u, v, Some (quotient v u), "refuted"
        "module identity", DimensionalRule.Comparison, m, basis "Other" "m", None, "refuted"
        "cancellation", DimensionalRule.Quotient, m, m, Some (quotient m m), "proved"
        "missing result", DimensionalRule.Quotient, m, s, None, "refuted"
    ]
    for name, rule, left, right, result, expected in cases do
        let obligation: ObligationInfo =
            { Id = "dimensional_regression"; Kind = "dimension-regression"; Logic = "QF_LIA"
              Statement = name; Source = "dimensional solver regression"; Refs = []
              Body = ObligationBody.DimensionalRelation(rule, left, right, result) }
        let actual = prove (viewOf obligation)
        fromClef (fun _ -> None) obligation actual
        check (actual.State = expected) $"{name}: expected {expected}, got {actual.State}"
    printfn "PASS dimensional cvc5 laws, corrupt results, formal variables and module identity"

let realSolverChecks () =
    let rational text =
        match Clef.Compiler.NativeTypedTree.NativeTypes.ExactRational.tryParseDecimal text with
        | Ok value -> value
        | Error message -> failwith message
    let tenth, zero, one = rational "0.1", rational "0", rational "1"
    let roundedTenth = rational "0.1000000000000000055511151231257827021181583404541015625"
    for name, body, expected in [
        "exact decimal point", ObligationBody.RealLiteralRange(tenth, tenth, tenth), "proved"
        "host rounding cannot replace source range", ObligationBody.RealLiteralRange(tenth, roundedTenth, roundedTenth), "refuted"
        "declared bounds cover point", ObligationBody.RealRepresentationCoverage(tenth, tenth, zero, one), "proved"
        "declared capacity does not imply value fits", ObligationBody.RealRepresentationCoverage(rational "12", rational "12", zero, one), "refuted"
        "empty interval", ObligationBody.RealRepresentationCoverage(one, zero, zero, one), "refuted"
    ] do
        let obligation: ObligationInfo =
            { Id = "real_regression"; Kind = "real-regression"; Logic = "QF_LRA"
              Statement = name; Source = "real solver regression"; Refs = []; Body = body }
        let actual = prove (viewOf obligation)
        fromClef (fun _ -> None) obligation actual
        check (actual.State = expected) $"{name}: expected {expected}, got {actual.State}"
    printfn "PASS exact source-real QF_LRA ranges and representation coverage, including false claims"

let importVisibilityChecks () =
    let project = write "import-scope/Scope.fidproj" """[package]
name = "import-scope"
[compilation]
target = "cpu"
[build]
sources = ["Units.clef", "Main.clef"]
output_kind = "console"
"""
    let units = write "import-scope/Units.clef" """module Demo.Units
[<Measure>] type m
[<Measure>] type s
let speed (distance: float<m>) (elapsed: float<s>) = distance / elapsed
"""
    let source = """module Demo.Main
open Demo.Units
[<EntryPoint>]
let main argv =
    let velocity = speed 12.0<m> 3.0<s>
    if velocity > 0.0<m/s> then 0 else 1
"""
    let mainFile = write "import-scope/Main.clef" source
    let line = 4
    let column = source.Split('\n').[line].IndexOf("speed", StringComparison.Ordinal)
    let session = EditorSession(project)
    let successful (snapshot: EditorSnapshot) =
        check snapshot.Failure.IsNone $"Import fixture failed: {snapshot.Failure}"
        check snapshot.ParseFailures.IsEmpty $"Import fixture failed to parse: {snapshot.ParseFailures}"
        check (snapshot.Diagnostics |> List.forall (fun d -> d.EffectiveSeverity <> "Error"))
            $"Imported binding has errors: {snapshot.Diagnostics}"
        let dimensionProofs = snapshot.Obligations |> List.filter (fun obligation ->
            obligation.Kind.StartsWith("dimension-", StringComparison.Ordinal))
        let division = dimensionProofs |> List.tryFind (fun obligation ->
            obligation.Range |> Option.exists (fun range -> range.FilePath = units && range.StartLine = 3))
        check division.IsSome "The speed division has no compiler-generated dimensional obligation."
        let division = get division
        equal "QF_LIA" division.Logic
        check (division.Premises.Length >= 3) "Dimensional evidence must cite the operation and both operands."
        let application = dimensionProofs |> List.tryFind (fun obligation ->
            obligation.Kind = "dimension-application" &&
            (obligation.Range |> Option.exists (fun range -> range.FilePath = mainFile && range.StartLine = line)))
        check application.IsSome "The velocity call has no compiler-generated application obligation."
        let application = get application
        equal "QF_LIA" application.Logic
        check (application.Premises.Length >= 4) "Application evidence must connect the call, callee and actual arguments."
        check (application.Premises |> List.exists (fun premise ->
            premise.Range |> Option.exists (fun range -> range.FilePath = units && range.StartLine = 3)))
            "Application evidence lost the resolved speed definition in Units.clef."
        for obligation in dimensionProofs do
            let result = prove obligation
            equal "proved" result.State
        let speed = session.TryHover(snapshot.Revision, mainFile, line, column) |> get
        equal "float<m> -> float<s> -> float<m / s>" speed.Type
        let definition = speed.Definition |> get
        equal units definition.FilePath
        equal 3 definition.StartLine
        let declaration =
            (snapshot.Sources |> List.find (fun file -> file.FilePath = units)).Content.Split('\n').[3]
        for name, expectedType in
            [ "speed", "float<m> -> float<s> -> float<m / s>"
              "distance", "float<m>"
              "elapsed", "float<s>" ] do
            let start = declaration.IndexOf(name, StringComparison.Ordinal)
            for offset in 0 .. name.Length - 1 do
                let declared = session.TryHover(snapshot.Revision, units, 3, start + offset) |> get
                check (declared.Type = expectedType)
                    $"Declaration hover for {name} at column {start + offset}: expected {expectedType}; got {declared}"
        speed
    let first = session.CheckAsync(Map.empty).Result |> get
    equal [units; mainFile] (first.Sources |> List.map (fun file -> file.FilePath))
    let imported = successful first
    dimensionalSolverChecks ()
    let realProofs = first.Obligations |> List.filter (fun ob -> ob.Kind = "real-literal-range")
    equal 3 realProofs.Length
    for obligation in realProofs do
        equal "QF_LRA" obligation.Logic
        let actual = prove obligation
        equal "proved" actual.State
    realSolverChecks ()
    let retained = sprintf "%A" first
    let withoutOpen = source.Replace("open Demo.Units", "// open Demo.Units")
    let pending = session.CheckAsync(Map.ofList [mainFile, withoutOpen])
    check session.Current.IsNone "Import edit retained the previous current snapshot."
    check (session.TryHover(first.Revision, mainFile, line, column).IsNone)
        "Pending import edit served the old speed reference."
    let removed = pending.Result |> get
    check removed.Failure.IsNone $"Import removal failed to check: {removed.Failure}"
    check removed.ParseFailures.IsEmpty $"Commenting an import failed to parse: {removed.ParseFailures}"
    check (removed.Revision > first.Revision) "Import edit did not advance the revision."
    check (removed.Diagnostics |> List.exists (fun diagnostic ->
        diagnostic.Code = "CCS8009"
        && diagnostic.Severity = "Error" && diagnostic.EffectiveSeverity = "Error"
        && diagnostic.Message.Contains("speed", StringComparison.Ordinal)
        && (diagnostic.Range |> Option.exists (fun range ->
            range.FilePath = mainFile && range.StartLine = line && range.EndLine = line
            && range.StartCharacter <= column && range.EndCharacter >= column + "speed".Length))))
        $"Missing located, effective unknown-speed error after import removal: {removed.Diagnostics}"
    check (session.TryHover(first.Revision, mainFile, line, column).IsNone)
        "Completed import edit still accepted the old snapshot revision."
    let unresolved = session.TryHover(removed.Revision, mainFile, line, column)
    check unresolved.IsNone $"Unavailable speed must have no semantic hover or definition: {unresolved}"
    equal withoutOpen (removed.Sources |> List.find (fun file -> file.FilePath = mainFile)).Content
    equal source (File.ReadAllText mainFile)
    check (removed.Obligations |> List.forall (fun obligation ->
        obligation.Kind <> "dimension-application" ||
        (obligation.Range |> Option.forall (fun range -> range.FilePath <> mainFile || range.StartLine <> line))))
        "An unresolved speed reference retained a previous application obligation."
    equal retained (sprintf "%A" first)
    let restored = session.CheckAsync(Map.ofList [mainFile, source]).Result |> get
    check (restored.Revision > removed.Revision) "Restoring the import did not advance the revision."
    let recovered = successful restored
    equal imported.Definition recovered.Definition
    check (session.TryHover(removed.Revision, mainFile, line, column).IsNone)
        "Restoring the import retained a read from the failed revision."
    printfn "PASS unsaved import removal/restoration, located name error and fresh dimensional definition"

let integerLiteralChecks () =
    let project = write "integer-proofs/Integers.fidproj" """[package]
name = "integer-proofs"
[compilation]
target = "cpu"
[build]
sources = ["Main.clef"]
output_kind = "console"
"""
    let source = """module IntegerProofs
[<Measure>] type m
[<Measure>] type s
[<EntryPoint>]
let main _ =
    let distance = 12<m>
    let elapsed = 3<s>
    if distance > 0<m> && elapsed > 0<s> then 0 else 1
"""
    let file = write "integer-proofs/Main.clef" source
    let session = EditorSession(project)
    let checkedSnapshot overrides =
        let snapshot = session.CheckAsync(overrides).Result |> get
        check snapshot.Failure.IsNone $"Integer fixture failed: {snapshot.Failure}"
        check snapshot.ParseFailures.IsEmpty $"Integer fixture did not parse: {snapshot.ParseFailures}"
        check (snapshot.Diagnostics |> List.forall (fun d -> d.EffectiveSeverity <> "Error"))
            $"Integer fixture has errors: {snapshot.Diagnostics}"
        check (snapshot.Obligations |> List.forall (fun ob -> ob.Kind <> "integer-representation-coverage"))
            "A platform-free project fabricated a selected integer representation."
        snapshot
    let atLine line (snapshot: EditorSnapshot) =
        snapshot.Obligations |> List.filter (fun ob ->
            ob.Kind = "integer-literal-range" &&
            (ob.Range |> Option.exists (fun range -> range.FilePath = file && range.StartLine = line)))
    let prove (obligation: ObligationView) =
        equal "QF_LIA" obligation.Logic
        check (not obligation.Premises.IsEmpty) "Integer evidence lost its graph premises."
        let verdict = prove obligation
        equal "proved" verdict.State
    let first = checkedSnapshot Map.empty
    let pendingHover = session.TryHover(first.Revision, file, 5, 9) |> get
    let pendingRepresentation = pendingHover.SelectedRepresentation |> get
    check (pendingRepresentation.StartsWith("pending (", StringComparison.Ordinal))
        $"Platform-free integer did not expose its pending representation: {pendingHover}"
    check (first.Obligations |> List.exists (fun obligation ->
        obligation.MissingPremises |> List.exists pendingRepresentation.Contains))
        $"Pending representation did not retain a compiler blocker: {pendingRepresentation}"
    let platform = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj"))
    let backedProject = write "integer-backed/Integers.fidproj" $"""[package]
name = "integer-backed"
[compilation]
target = "cpu"
[dependencies]
platform = {{ path = "{platform}" }}
[build]
sources = ["Main.clef"]
output_kind = "console"
"""
    let backedFile = write "integer-backed/Main.clef" source
    let backedSession = EditorSession(backedProject)
    let backed = backedSession.CheckAsync(Map.empty).Result |> get
    check backed.Failure.IsNone $"Platform-backed fixture failed: {backed.Failure}"
    let backedHover = backedSession.TryHover(backed.Revision, backedFile, 5, 9) |> get
    check (backedHover.SelectedRepresentation |> Option.exists (fun representation -> representation.Contains("bit") && not (representation.StartsWith("pending"))))
        $"Platform-backed integer did not expose its settled representation: {backedHover}"
    backedSession.CloseAsync().GetAwaiter().GetResult() |> ignore
    for line in [5; 6] do
        let proofs = atLine line first
        equal 1 proofs.Length
        prove proofs.Head
    let oldDistance = (atLine 5 first).Head
    let changedSource = source.Replace("12<m>", "24<m>")
    let changed = checkedSnapshot (Map.ofList [file, changedSource])
    let newDistance = (atLine 5 changed).Head
    check (changed.Revision > first.Revision && newDistance.QueryHash <> oldDistance.QueryHash)
        "Changing an integer literal retained its previous proof query."
    prove newDistance
    let removedSource = changedSource.Replace("    let distance = 24<m>", "    // distance removed").Replace("distance > 0<m>", "0<m> > 0<m>")
    let removed = checkedSnapshot (Map.ofList [file, removedSource])
    check ((atLine 5 removed).IsEmpty) "A deleted integer binding retained its source obligation."
    equal source (File.ReadAllText file)
    printfn "PASS measured integer source obligations, cvc5 dispatch and fresh edit/removal queries"

let directCaptureChecks () =
    let project = write "direct-captures/Editor.fidproj" """[package]
name = "editor-direct-captures"
[compilation]
target = "cpu"
[build]
sources = ["Main.clef"]
output_kind = "console"
"""
    let source = """module DirectCaptures
[<Measure>] type m
[<EntryPoint>]
let main _ =
    let offset = 7<m>
    let shift (value: int<m>) = offset + value
    let plain (value: int<m>) = value
    let make () = fun (value: int<m>) -> offset + value
    let shifted = shift 3<m>
    let unchanged = plain 10<m>
    let produced = make () 3<m>
    if shifted = unchanged && produced = 10<m> then 0 else 1
"""
    let file = write "direct-captures/Main.clef" source
    let session = EditorSession(project)
    let snapshot = session.CheckAsync(Map.empty).Result |> get
    check snapshot.Failure.IsNone $"Direct capture fixture failed: {snapshot.Failure}"
    check snapshot.ParseFailures.IsEmpty $"Direct capture fixture did not parse: {snapshot.ParseFailures}"
    check (snapshot.Diagnostics |> List.forall (fun diagnostic -> diagnostic.EffectiveSeverity <> "Error"))
        $"Direct capture fixture has errors: {snapshot.Diagnostics}"
    let lines = source.Split('\n')
    let at (marker: string) (name: string) =
        let line = lines |> Array.findIndex (fun text -> text.Contains(marker, StringComparison.Ordinal))
        let column = lines[line].IndexOf(name, StringComparison.Ordinal)
        session.TryHover(snapshot.Revision, file, line, column) |> get
    for name, signature, declaration, reference in
        [ "shift", "int<m> -> int<m>", "let shift", "let shifted = shift"
          "plain", "int<m> -> int<m>", "let plain", "let unchanged = plain"
          "make", "unit -> int<m> -> int<m>", "let make", "let produced = make" ] do
        let definition = at declaration name
        let referenceLine = lines |> Array.findIndex (fun text -> text.Contains(reference, StringComparison.Ordinal))
        let referenceColumn = lines[referenceLine].LastIndexOf(name, StringComparison.Ordinal)
        let useSite = session.TryHover(snapshot.Revision, file, referenceLine, referenceColumn) |> get
        equal signature definition.Type
        equal signature useSite.Type
        equal "VarRef" useSite.Kind
        equal definition.Range (useSite.Definition |> get)
    equal "int<m>" (at "let produced" "produced").Type
    let capture = at "let offset" "offset"
    for marker in ["let shift"; "let make"] do
        let reference = at marker "offset"
        equal "VarRef" reference.Kind
        equal "int<m>" reference.Type
        equal capture.Range (reference.Definition |> get)
    printfn "PASS source callable signatures and capture origins for direct captures, captureless control and returned functions"

let closureEnvironmentChecks () =
    let project = write "closure-environments/Editor.fidproj" """[package]
name = "editor-closure-environments"
[compilation]
target = "cpu"
[build]
sources = ["Main.clef"]
output_kind = "console"
"""
    let source = """module ClosureEnvironments
[<Measure>] type m
[<Measure>] type s
[<EntryPoint>]
let main _ =
    let bias = 2<m>
    let mutable offset = 7<m>
    let mapper = fun (value: int<m>) -> value + offset + bias
    let mapped = Seq.map mapper (seq { yield 1<m> })
    let mutable total = 0<m>
    for value in mapped do total <- total + value
    if total = 10<m> then 0 else 1
"""
    let file = write "closure-environments/Main.clef" source
    let session = EditorSession(project)
    let atText (text: string) (snapshot: EditorSnapshot) (marker: string) (name: string) =
        let lines = text.Split('\n')
        let line = lines |> Array.findIndex (fun text -> text.Contains(marker, StringComparison.Ordinal))
        let column = lines[line].LastIndexOf(name, StringComparison.Ordinal)
        session.TryHover(snapshot.Revision, file, line, column) |> get
    let at snapshot marker name = atText source snapshot marker name
    let checkedSnapshot inputs =
        let snapshot = session.CheckAsync(inputs).Result |> get
        check snapshot.Failure.IsNone $"Closure environment fixture failed: {snapshot.Failure}"
        check snapshot.ParseFailures.IsEmpty $"Closure environment fixture did not parse: {snapshot.ParseFailures}"
        check (snapshot.Diagnostics |> List.forall (fun diagnostic -> diagnostic.EffectiveSeverity <> "Error"))
            $"Closure environment fixture has errors: {snapshot.Diagnostics}"
        snapshot
    let checkProjection snapshot =
        let mapper = at snapshot "let mapper" "mapper"
        let reference = at snapshot "let mapped" "mapper"
        equal "int<m> -> int<m>" mapper.Type
        equal mapper.Type reference.Type
        equal mapper.Range (reference.Definition |> get)
        equal "seq<int<m>>" (at snapshot "let mapped" "mapped").Type
        for name in ["offset"; "bias"] do
            let declaration = at snapshot (if name = "offset" then "let mutable offset" else "let bias") name
            let captured = at snapshot "let mapper" name
            // Hover is a source projection. The compiler's exact occurrence
            // relation preserves this reference even when its storage is read
            // through a materialized environment.
            equal "VarRef" captured.Kind
            equal (Some name) captured.Name
            equal "int<m>" captured.Type
            equal declaration.Range (captured.Definition |> get)
    let first = checkedSnapshot Map.empty
    checkProjection first
    let originalBiasRange = (at first "let bias" "bias").Range
    let retained = sprintf "%A" first
    let changed = source.Replace("offset = 7<m>", "offset = 7<s>")
    let invalid = session.CheckAsync(Map.ofList [file, changed]).Result |> get
    check invalid.Failure.IsNone $"Dimensional edit failed to produce a source snapshot: {invalid.Failure}"
    check (invalid.Diagnostics |> List.exists (fun diagnostic ->
        diagnostic.Code = "CCS8040" && diagnostic.EffectiveSeverity = "Error" &&
        (diagnostic.Range |> Option.exists (fun range -> range.FilePath = file && range.StartLine = 7))))
        $"Captured dimension mismatch lost its source diagnostic: {invalid.Diagnostics}"
    let repaired = checkedSnapshot Map.empty
    checkProjection repaired
    check (repaired.Revision > invalid.Revision) "Repair did not produce a fresh closure projection."
    let shadowedSource = source.Replace("    let mapper =", "    let bias = 3<m>\n    let mapper =")
    let shadowed = checkedSnapshot (Map.ofList [file, shadowedSource])
    let shadow = atText shadowedSource shadowed "bias = 3<m>" "bias"
    let capturedShadow = atText shadowedSource shadowed "let mapper" "bias"
    equal "VarRef" capturedShadow.Kind
    equal shadow.Range (capturedShadow.Definition |> get)
    check (shadow.Range <> originalBiasRange) "Shadowed capture reused the previous declaration identity."
    check (session.TryHover(repaired.Revision, file, 7, 4).IsNone) "The editor accepted a stale pre-shadow revision."
    let restored = checkedSnapshot Map.empty
    checkProjection restored
    equal retained (sprintf "%A" first)
    equal source (File.ReadAllText file)
    printfn "PASS materialized callback signatures, captured declaration identities and dimensional edit/repair"

let lazyCaptureChecks () =
    let project = write "lazy-captures/Editor.fidproj" """[package]
name = "editor-lazy-captures"
[compilation]
target = "cpu"
[build]
sources = ["Main.clef"]
output_kind = "console"
"""
    let source = """module LazyCaptures
[<Measure>] type m
[<Measure>] type s
[<EntryPoint>]
let main _ =
    let evaluationSeed = 7<m>
    let mutable cell = 3<m>
    let delayed = lazy (evaluationSeed + cell)
    ignore (Lazy.force delayed)
    0
"""
    let file = write "lazy-captures/Main.clef" source
    let session = EditorSession(project)
    let lines = source.Split('\n')
    let at (snapshot: EditorSnapshot) (marker: string) (name: string) =
        let line = lines |> Array.findIndex (fun text -> text.Contains(marker, StringComparison.Ordinal))
        let column = lines[line].IndexOf(name, StringComparison.Ordinal)
        session.TryHover(snapshot.Revision, file, line, column) |> get
    let verify (snapshot: EditorSnapshot) =
        check snapshot.Failure.IsNone $"Lazy source check failed: {snapshot.Failure}"
        check snapshot.ParseFailures.IsEmpty $"Lazy source parse failed: {snapshot.ParseFailures}"
        check (snapshot.Diagnostics |> List.forall (fun diagnostic -> diagnostic.EffectiveSeverity <> "Error"))
            $"Lazy source check has errors: {snapshot.Diagnostics}"
        for name, declaration in ["evaluationSeed", "let evaluationSeed"; "cell", "let mutable cell"] do
            let defined = at snapshot declaration name
            let captured = at snapshot "let delayed" name
            equal "VarRef" captured.Kind
            equal (Some name) captured.Name
            equal "int<m>" captured.Type
            equal (Some defined.Range) captured.Definition
    let first = session.CheckAsync(Map.empty).Result |> get
    verify first
    let retained = sprintf "%A" first
    let invalid = session.CheckAsync(Map.ofList [file, source.Replace("7<m>", "7<s>")]).Result |> get
    check (invalid.Diagnostics |> List.exists (fun diagnostic -> diagnostic.Code = "CCS8040" && diagnostic.EffectiveSeverity = "Error"))
        "Changing a lazy capture dimension lost its diagnostic."
    check (session.TryHover(first.Revision, file, 7, 24).IsNone) "A stale lazy capture hover remained available."
    let repaired = session.CheckAsync(Map.empty).Result |> get
    verify repaired
    equal retained (sprintf "%A" first)
    equal source (File.ReadAllText file)
    printfn "PASS lazy captured source references, dimensions, stale-revision rejection and edit/repair"

let sequenceApplicationChecks () =
    let project = write "sequence-applications/Editor.fidproj" """[package]
name = "editor-sequence-applications"
[compilation]
target = "cpu"
[build]
sources = ["Main.clef"]
output_kind = "console"
"""
    let source = """module SequenceApplications
[<Measure>] type m
[<Measure>] type s
[<EntryPoint>]
let main _ =
    let offset = 7<m>
    let mapper = fun (value: int<m>) -> value + offset
    let mapOperation: (int<m> -> int<m>) -> seq<int<m>> -> seq<int<m>> = Seq.map
    let storedMap = mapOperation mapper
    let mapped = storedMap (seq { yield 1<m> })
    let folder = fun (state: float<s>) (_: int<m>) -> state + 0.25<s>
    let afterFolder = Seq.fold folder
    let afterState = afterFolder 1.0<s>
    let observed = afterState mapped
    if observed = 1.25<s> then 0 else 1
"""
    let file = write "sequence-applications/Main.clef" source
    let session = EditorSession(project)
    let lines = source.Split('\n')
    let location (marker: string) (name: string) =
        let line = lines |> Array.findIndex (fun text -> text.Contains(marker, StringComparison.Ordinal))
        line, lines[line].LastIndexOf(name, StringComparison.Ordinal)
    let at (snapshot: EditorSnapshot) marker name =
        let line, column = location marker name
        session.TryHover(snapshot.Revision, file, line, column) |> get
    let checkedSnapshot inputs =
        let snapshot = session.CheckAsync(inputs).Result |> get
        check snapshot.Failure.IsNone $"Sequence application fixture failed: {snapshot.Failure}"
        check snapshot.ParseFailures.IsEmpty $"Sequence application fixture did not parse: {snapshot.ParseFailures}"
        check (snapshot.Diagnostics |> List.forall (fun diagnostic -> diagnostic.EffectiveSeverity <> "Error"))
            $"Sequence application fixture has errors: {snapshot.Diagnostics}"
        snapshot
    let checkProjection snapshot =
        let references =
            [ "mapper", "int<m> -> int<m>", "let mapper", "let storedMap"
              "mapOperation", "(int<m> -> int<m>) -> seq<int<m>> -> seq<int<m>>", "let mapOperation", "let storedMap"
              "storedMap", "seq<int<m>> -> seq<int<m>>", "let storedMap", "let mapped"
              "folder", "float<s> -> int<m> -> float<s>", "let folder", "let afterFolder"
              "afterFolder", "float<s> -> seq<int<m>> -> float<s>", "let afterFolder", "let afterState"
              "afterState", "seq<int<m>> -> float<s>", "let afterState", "let observed" ]
            |> List.map (fun (name, signature, declaration, reference) ->
                let declared = at snapshot declaration name
                let used = at snapshot reference name
                equal signature declared.Type
                equal signature used.Type
                equal (Some name) used.Name
                equal declared.Range (used.Definition |> get)
                declared, used)
        equal "seq<int<m>>" (at snapshot "let mapped" "mapped").Type
        equal "float<s>" (at snapshot "let observed" "observed").Type
        let offset = at snapshot "let offset" "offset"
        let captured = at snapshot "let mapper" "offset"
        equal "int<m>" captured.Type
        equal (Some "offset") captured.Name
        equal offset.Range (captured.Definition |> get)
        references, captured
    let first = checkedSnapshot Map.empty
    let originalProjection = checkProjection first
    let retained = sprintf "%A" (first, originalProjection)
    let changed = source.Replace("offset = 7<m>", "offset = 7<s>")
    let pending = session.CheckAsync(Map.ofList [file, changed])
    let line, column = location "let observed" "afterState"
    check (session.TryHover(first.Revision, file, line, column).IsNone)
        "A pending staged-callable edit served a stale source signature."
    let invalid = pending.Result |> get
    check invalid.Failure.IsNone $"Measured sequence edit failed to produce a source snapshot: {invalid.Failure}"
    check invalid.ParseFailures.IsEmpty $"Measured sequence edit did not parse: {invalid.ParseFailures}"
    let mapperLine, _ = location "let mapper" "offset"
    check (invalid.Diagnostics |> List.exists (fun diagnostic ->
        diagnostic.Code = "CCS8040" && diagnostic.EffectiveSeverity = "Error" &&
        (diagnostic.Range |> Option.exists (fun range -> range.FilePath = file && range.StartLine = mapperLine))))
        $"Staged sequence capture mismatch lost its source diagnostic: {invalid.Diagnostics}"
    check (invalid.Revision > first.Revision) "Measured edit did not advance the sequence snapshot revision."
    let repaired = checkedSnapshot Map.empty
    checkProjection repaired |> ignore
    check (repaired.Revision > invalid.Revision) "Repair did not produce a fresh staged sequence projection."
    check (session.TryHover(invalid.Revision, file, line, column).IsNone)
        "Repair still served a hover from the invalid source revision."
    equal retained (sprintf "%A" (first, originalProjection))
    equal source (File.ReadAllText file)
    printfn "PASS staged Seq source signatures, definition identities and measured edit/repair with stale-read rejection"

let loopObligationChecks () =
    let project = write "loop-obligations/Editor.fidproj" """[package]
name = "editor-loop-obligations"
[compilation]
target = "cpu"
[build]
sources = ["Main.clef"]
output_kind = "console"
"""
    let source = """module LoopObligations
let observed = seq {
    let mutable total = 0
    let mutable i = 1
    while i <= 6 do
        total <- total + i
        yield total
        i <- i + 1
}
[<EntryPoint>]
let main _ = ignore observed; 0
"""
    let file = write "loop-obligations/Main.clef" source
    let session = EditorSession(project)
    let checkedSnapshot text =
        let snapshot = session.CheckAsync(Map.ofList [file, text]).Result |> get
        check snapshot.Failure.IsNone $"Loop projection failed: {snapshot.Failure}"
        check snapshot.ParseFailures.IsEmpty $"Loop projection did not parse: {snapshot.ParseFailures}"
        check (snapshot.Diagnostics |> List.forall (fun diagnostic -> diagnostic.EffectiveSeverity <> "Error"))
            $"Loop projection has errors: {snapshot.Diagnostics}"
        snapshot
    let loops (snapshot: EditorSnapshot) =
        snapshot.Obligations |> List.filter (fun obligation ->
            obligation.Kind = "finite-loop-trip" || obligation.Kind = "additive-loop-invariant")
    let checkEvidence upper snapshot =
        let obligations = loops snapshot
        equal 2 obligations.Length
        let total = session.TryHover(snapshot.Revision, file, 2, 16) |> get
        equal (Some $"[0, {upper}]") total.ValueRange
        for obligation in obligations do
            equal (Some total.Range) obligation.Range
            check (List.contains obligation.Id total.ObligationIds) "The cell hover lost its obligation anchor."
            let hasPremise kind line =
                obligation.Premises |> List.exists (fun premise ->
                    premise.Kind = kind && premise.Range |> Option.exists (fun span -> span.FilePath = file && span.StartLine = line))
            check (hasPremise "Binding" 2 && hasPremise "Binding" 3 && hasPremise "WhileLoop" 4 && hasPremise "Set" 5 && hasPremise "Set" 7)
                $"The recurrence lost source premise navigation: {obligation.Premises}"
            let verdict = prove obligation
            equal "proved" verdict.State
        obligations
    let first = checkedSnapshot source
    let originalEvidence = checkEvidence 36 first
    let retained = sprintf "%A" first
    let narrowed = checkedSnapshot (source.Replace("i <= 6", "i <= 3"))
    let changedEvidence = checkEvidence 9 narrowed
    check (narrowed.Revision > first.Revision) "The bound edit retained the old revision."
    check ((originalEvidence |> List.find (fun item -> item.Kind = "additive-loop-invariant")).QueryHash <>
           (changedEvidence |> List.find (fun item -> item.Kind = "additive-loop-invariant")).QueryHash)
        "The bound edit retained the old recurrence query."
    let retracted = checkedSnapshot (source.Replace("total <- total + i", "total <- total * i"))
    check (List.isEmpty (loops retracted)) "A non-additive edit retained an obsolete recurrence obligation."
    check (session.TryHover(first.Revision, file, 2, 16).IsNone) "A stale recurrence hover remained current."
    let repaired = checkedSnapshot source
    checkEvidence 36 repaired |> ignore
    equal retained (sprintf "%A" first)
    equal source (File.ReadAllText file)
    printfn "PASS loop proof premises, source navigation, solver dispatch and unsaved bound/retraction/repair"

let callEffectRangeChecks () =
    let project = write "call-effects/Editor.fidproj" """[package]
name = "editor-call-effects"
[compilation]
target = "cpu"
[build]
sources = ["Main.clef"]
output_kind = "console"
"""
    let source = """module CallEffects
let callChangesState () =
    let mutable state: int = 1
    let change = fun () -> state <- 300
    if state < 10 then
        let observedBeforeCall = eager state
        change ()
        let observedAfterCall = eager state
        if observedBeforeCall < 10 then observedAfterCall else 0
    else state
let storedPredicate () =
    let mutable state: int = 1
    let wasSmall = eager (state < 10)
    state <- 300
    if wasSmall then
        let observedAfterPredicate = eager state
        observedAfterPredicate
    else state
[<EntryPoint>]
let main _ =
    if callChangesState () = 300 && storedPredicate () = 300 then 0 else 1
"""
    let file = write "call-effects/Main.clef" source
    let session = EditorSession(project)
    let validate (snapshot: EditorSnapshot) =
        check snapshot.Failure.IsNone $"Call effect fixture failed: {snapshot.Failure}"
        check snapshot.ParseFailures.IsEmpty $"Call effect fixture did not parse: {snapshot.ParseFailures}"
        check (snapshot.Diagnostics |> List.forall (fun diagnostic -> diagnostic.EffectiveSeverity <> "Error"))
            $"Call effect fixture has errors: {snapshot.Diagnostics}"
    let at (text: string) (marker: string) =
        let lines = text.Split('\n')
        let line = lines |> Array.findIndex (fun value -> value.Contains(marker, StringComparison.Ordinal))
        line, lines[line].LastIndexOf("state", StringComparison.Ordinal)
    let read (snapshot: EditorSnapshot) text marker =
        let line, column = at text marker
        let hover = session.TryHover(snapshot.Revision, file, line, column) |> get
        equal "VarRef" hover.Kind
        equal (Some "state") hover.Name
        equal "int" hover.Type
        hover
    let markers = ["let observedAfterCall"; "let observedAfterPredicate"]
    let first = session.CheckAsync(Map.empty).Result |> get
    validate first
    equal (Some "[1, 9]") (read first source "let observedBeforeCall").ValueRange
    let reads = markers |> List.map (read first source)
    for hover in reads do equal (Some "[1, 300]") hover.ValueRange
    let retained = EditorViewJson.snapshot first, List.map EditorViewJson.hover reads
    let changedSource = source.Replace("300", "700")
    let changedTask = session.CheckAsync(Map.ofList [file, changedSource])
    let line, column = at source markers.Head
    check (session.TryHover(first.Revision, file, line, column).IsNone)
        "A pending effect edit served a stale range."
    let changed = changedTask.Result |> get
    validate changed
    check (changed.Revision > first.Revision) "Effect edit did not advance the snapshot revision."
    equal (Some "[1, 9]") (read changed changedSource "let observedBeforeCall").ValueRange
    for marker in markers do
        equal (Some "[1, 700]") (read changed changedSource marker).ValueRange
    equal retained (EditorViewJson.snapshot first, List.map EditorViewJson.hover reads)
    equal source (File.ReadAllText file)
    printfn "PASS call-write and stored-predicate range invalidation, fresh hover and retained immutable snapshot"

let checks () =
    Directory.CreateDirectory(root) |> ignore
    let project = write "Editor.fidproj" """[package]
name = "editor-check"
version = "0.1.0"
[compilation]
target = "cpu"
[build]
sources = ["Measures.clef", "Use.clef"]
output = "editor-check"
output_kind = "console"
"""
    let measures = write "Measures.clef" """module Measures
[<Measure>] type m
[<Measure>] type s
let distance = 4.0<m>
let duration = 2.0<s>
"""
    let source = """module Use
open Measures
let speed = distance / duration
let shadow = 1.0<m>
let inner () =
    let shadow = 2.0<s>
    shadow
let outer = shadow
let message = "proof fixture"
[<EntryPoint>]
let main _ = if message = "proof fixture" then 0 else 1
"""
    let useFile = write "Use.clef" source
    let session = EditorSession(project)
    let first = session.CheckAsync(Map.empty).Result |> get
    check first.Failure.IsNone $"Project failed: {first.Failure}"
    check first.ParseFailures.IsEmpty $"Unexpected parse failures: {first.ParseFailures}"
    equal [measures; useFile] (first.Sources |> List.map (fun file -> file.FilePath))
    let hover line column = session.TryHover(first.Revision, useFile, line, column) |> get
    let speed = hover 2 5
    check (speed.Type.Contains("m") && speed.Type.Contains("s")) $"Missing inferred speed dimension: {speed.Type}"
    let inner = hover 6 6
    let outer = hover 7 13
    check (inner.Type.Contains("<s>")) $"Inner shadow lost seconds: {inner}"
    check (outer.Type.Contains("<m>")) $"Outer shadow lost metres: {outer}"
    equal 5 (inner.Definition |> get).StartLine
    equal 3 (outer.Definition |> get).StartLine
    check (inner.NodeId <> outer.NodeId) "Shadowed references must preserve separate identities."
    check (session.TryHover(first.Revision, useFile, 99, 0).IsNone) "No invented hover beyond source."
    printfn "PASS ordered project, inferred dimensions and shadowed reference lookup"

    check (not first.Obligations.IsEmpty) "Expected compiler-generated string obligations."
    let queried, pending = first.Obligations |> List.partition (fun obligation -> obligation.SmtLib.IsSome)
    check (Set.isSubset (set ["storage-reservation"; "view-containment"; "terminator-sentinel"; "dimension-quotient"])
        (queried |> List.map _.Kind |> Set.ofList)) $"String and dimensional obligations lost their queries: {queried |> List.map _.Kind}"
    for obligation in queried do
        let query = obligation.SmtLib |> get
        check (query.Contains("(check-sat)")) "Compiler obligation query is missing."
        check (query.Contains(obligation.Id)) "Query lost its compiler anchor."
        equal 64 (obligation.QueryHash |> get).Length
        check (not obligation.Premises.IsEmpty) "Obligation lost its graph dependencies."
    // This check selects no platform, so no integer width is settled. The compiler
    // publishes its numeric carrier obligations as pending with their missing premises;
    // the editor neither invents a query nor dispatches one.
    check (pending |> List.forall (fun obligation ->
        obligation.Kind = "numeric-carrier-coverage" || obligation.Kind = "numeric-operation-proof"))
        $"Only width-dependent numeric obligations may lack a query without a platform: {pending |> List.map _.Kind |> List.distinct}"
    for obligation in pending do
        check (not obligation.MissingPremises.IsEmpty) $"Pending obligation {obligation.Id} does not name its missing premises."
        check obligation.QueryHash.IsNone $"Pending obligation {obligation.Id} carries a query hash without a query."
        let result = prove obligation
        equal "pending" result.State
        equal None result.QueryHash
        fromClef (fun _ -> None) obligation.Obligation result
    printfn "PASS compiler-authored obligations, pending numeric carriers and premise projections"
    proofChecks (queried |> List.find (fun obligation -> obligation.Kind = "storage-reservation"))
    foreignProofChecks ()
    LifetimeChecks.run ()

    let retained = sprintf "%A" first
    let bad = source.Replace("let speed = distance / duration", "let speed = distance + duration")
    let secondTask = session.CheckAsync(Map.ofList [useFile, bad])
    check session.Current.IsNone "Pending check must immediately hide the previous snapshot."
    check (session.TryHover(first.Revision, useFile, 2, 5).IsNone) "Pending check served stale hover."
    let second = secondTask.Result |> get
    check (second.Revision > first.Revision) "Revision must advance."
    check (second.Diagnostics |> List.exists (fun d -> d.Severity = "Error")) $"Missing dimensional error: {second.Diagnostics}"
    check (second.Diagnostics |> List.exists (fun d -> d.Range |> Option.exists (fun r -> r.FilePath = useFile && r.StartLine = 2))) "Dimensional error lost its compiler source range."
    equal source (File.ReadAllText useFile)
    equal retained (sprintf "%A" first)
    let repaired = session.CheckAsync(Map.empty).Result |> get
    check (repaired.Diagnostics |> List.forall (fun d -> d.Severity <> "Error")) $"Errors did not clear: {repaired.Diagnostics}"
    printfn "PASS unsaved dimensional error, clearing and retained immutable snapshot"

    let unicodeLine = "let unicode () = let text = \"😀\" in text"
    let unicodeSource = source.Replace("\n", "\r\n") + unicodeLine + "\r\n"
    let unicodeSnapshot = session.CheckAsync(Map.ofList [useFile, unicodeSource]).Result |> get
    let line = unicodeSource.Split('\n').Length - 2
    let column = unicodeLine.LastIndexOf("text", StringComparison.Ordinal)
    let unicodeHover = session.TryHover(unicodeSnapshot.Revision, useFile, line, column) |> get
    equal (Some "text") unicodeHover.Name
    equal column unicodeHover.Range.StartCharacter
    equal (column + 4) unicodeHover.Range.EndCharacter
    equal unicodeSource (unicodeSnapshot.Sources |> List.find (fun file -> file.FilePath = useFile)).Content
    check (session.TryHover(unicodeSnapshot.Revision, useFile, line, column + 4)
        |> Option.forall (fun view -> view.NodeId <> unicodeHover.NodeId)) "Reference end must be exclusive."
    printfn "PASS UTF-16 columns, CRLF text preservation and exclusive ranges"

    let pending = session.CheckAsync(Map.empty)
    let invalidated = session.Invalidate() |> function Ok rev -> rev | Error err -> failwith err
    let _ = pending.Result
    check session.Current.IsNone "Invalidated check republished stale data."
    equal invalidated session.Revision
    printfn "PASS explicit invalidation rejects delayed reads"

    let parse = session.CheckAsync(Map.ofList [useFile, "module Use\nlet broken = (\n"]).Result |> get
    check (not parse.ParseFailures.IsEmpty) "Expected preserved parser failure messages."
    check (parse.ParseFailures |> List.exists (fun value -> value.FilePath = useFile)) "Parser failure lost file identity."
    printfn "PASS parser failures preserved without fabricated locations"

    let absent = EditorSession(Path.Combine(root, "Missing.fidproj")).CheckAsync(Map.empty).Result |> get
    check absent.Failure.IsSome "Missing project must be an explicit failure."
    equal [Path.Combine(root, "Missing.fidproj")] absent.InputFiles
    printfn "PASS project loading failure is explicit"
    inputFileChecks ()
    importVisibilityChecks ()
    integerLiteralChecks ()
    directCaptureChecks ()
    closureEnvironmentChecks ()
    lazyCaptureChecks ()
    sequenceApplicationChecks ()
    loopObligationChecks ()
    callEffectRangeChecks ()
    programLifetimeChecks ()
    StringEncodingChecks.run root

let inspectSample project =
    let session = EditorSession(project)
    let snapshot = session.CheckAsync(Map.empty).Result |> get
    printfn "Sample revision %d: %d sources, %d diagnostics, %d parse failures, %d obligations; failure=%A"
        snapshot.Revision snapshot.Sources.Length snapshot.Diagnostics.Length snapshot.ParseFailures.Length snapshot.Obligations.Length snapshot.Failure
    for diagnostic in snapshot.Diagnostics do printfn "%A" diagnostic
    for failure in snapshot.ParseFailures do printfn "%A" failure
    for source in snapshot.Sources do
        source.Content.Split('\n') |> Array.iteri (fun line text ->
            let column = text.IndexOf("velocity", StringComparison.Ordinal)
            if column >= 0 then printfn "Velocity at %s:%d: %A" source.FilePath (line + 1) (session.TryHover(snapshot.Revision, source.FilePath, line, column)))
    for obligation in snapshot.Obligations do
        let result = prove obligation
        printfn "Obligation %s: %s (%d premises); solver=%s" obligation.Id obligation.Statement obligation.Premises.Length result.State
        equal "proved" result.State
    check snapshot.Failure.IsNone "Sample project load failed."
    check snapshot.ParseFailures.IsEmpty "Sample parsing failed."
    check (snapshot.Diagnostics |> List.forall (fun d -> d.EffectiveSeverity <> "Error" || d.Code = "CCS8403")) "Sample has source compiler errors."
    check (not snapshot.Obligations.IsEmpty) "Sample has no compiler obligations."
    let selected (source: SourceFile) = snapshot.Obligations |> List.filter (fun obligation ->
        (obligation.Range |> Option.exists (fun span -> span.FilePath = source.FilePath)) ||
        (obligation.Premises |> List.exists (fun premise -> premise.Range |> Option.exists (fun span -> span.FilePath = source.FilePath))))
    let sampleSources = snapshot.Sources |> List.filter (selected >> List.isEmpty >> not)
    let visible = sampleSources |> List.collect selected |> List.map _.Id |> Set.ofList
    equal snapshot.Obligations.Length visible.Count
    let sampleSource = sampleSources |> List.maxBy (selected >> List.length)
    LiveCaptureChecks.sampleLatency project sampleSources sampleSource snapshot.Obligations.Length

[<EntryPoint>]
let main args =
    try
        try
            JsonRpcChecks.run ()
            match args with
            | [| "--live-capture"; server; evidence |] -> LiveCaptureChecks.run server evidence
            | [| "--sample"; project |] -> inspectSample project
            | [| "--proof-dispatch" |] -> proofDispatchChecks ()
            | [| "--tautology" |] -> tautologyProofViewChecks ()
            | [| "--direct-captures" |] -> directCaptureChecks ()
            | [| "--closure-environments" |] -> closureEnvironmentChecks ()
            | [| "--lazy-captures" |] -> lazyCaptureChecks ()
            | [| "--sequence-applications" |] -> sequenceApplicationChecks ()
            | [| "--loop-obligations" |] -> loopObligationChecks ()
            | [| "--call-effects" |] -> callEffectRangeChecks ()
            | [| "--program-lifetime" |] -> programLifetimeChecks ()
            | [| "--string-encoding" |] -> StringEncodingChecks.run root
            | [||] -> checks ()
            | _ -> failwith "Usage: CCS.Editor.Tests [--live-capture Lattice.Server.dll new-evidence-directory | --sample path.fidproj | --proof-dispatch | --tautology | --direct-captures | --closure-environments | --lazy-captures | --sequence-applications | --loop-obligations | --call-effects | --program-lifetime | --string-encoding]"
            0
        with error -> eprintfn "%O" error; 1
    finally if Directory.Exists root then Directory.Delete(root, true)
