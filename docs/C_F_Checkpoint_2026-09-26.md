# Clef and Composer architecture checkpoint

Rewritten on 2026-09-27 for the owner and for an auditor. It records what was built and refactored since the notch of that morning, where the tests went, the state of every suite, and the work that was in process when this document was written. The checkpoint of the notch is in the history of this file at Composer `6ce5532`.

## Purpose of the present effort

Work on the language surface is paused so that Alex can be cleaned as the architecture requires. Alex is the witness. It contains no transform, no analysis, no selection and no repair. The present effort places that rule in the build, in the published contract and in the tests.

The sample programs are the command-line integration tests of the compiler. They are reported here as a map of the language surface that compiles under the intended architecture. They are not a parity target. No count in this document was raised by weakening a check or a test.

## State

| Subject | State on 2026-09-27 |
| --- | --- |
| Components | Four repositories: `clef` (compiler service and Baker), `Fidelity.PSG` (published contract), `Alex` (witness), `Composer` (host and backends). Each build fails on a reference the architecture forbids. |
| Input of Alex | One value of type `Fidelity.PSG.Revision`. Alex references no compiler. |
| Output of the compiler service | One revision for each compilation, produced in one place. It contains every node, the entire edge set and every settled fact. |
| Validation of a revision | `Fidelity.PSG.Integrity.check`. Alex calls it at its entry. Composer calls it where a backend receives a catalog. The compiler service tests its own output with it. |
| Tests of Alex | 217 cases in the Alex repository, built from contract values. 217 pass. |
| Tests in Composer, `tests/Alex.Tests` | 300 cases. 290 pass. The 10 failures are compiler service errors. |
| Tests of the contract | 53 cases in `Fidelity.PSG`. 53 pass. |
| Samples | 1 of 51 compiles and runs. 50 fail to compile with compiler service errors, before Alex is called. |
| HelloProof | Design-time stage: 51 obligations, 51 `unsat`. The compile then fails with three `CCS8403` errors. |

## Components

| Component | Repository | Role | References | Build check |
| --- | --- | --- | --- | --- |
| Clef Compiler Service with Baker | `clef` | Parses and checks source. Elaborates and saturates the Program Semantic Graph (PSG). Produces one revision. | `Fidelity.PSG`, BAREWire | Rules in `clef/AGENTS.md` |
| Published contract | `Fidelity.PSG` | Declares the types of a revision and its structural rules. | BAREWire | `build/Contract.targets`: PSG001, PSG002, PSG003 |
| Alex | `Alex` | Reads a revision and emits MLIR operations. | `Fidelity.PSG`, `XParsec`, `FSharp.Core` | `build/Boundary.targets`: ALEX001, ALEX002, ALEX003 |
| Composer | `Composer` | Host. Gets the revision from the compiler service and passes it to Alex. Runs the solvers. Contains the backends and the sinks for intermediate files. | All of the above | `build/WitnessArchitecture.targets`: ARCH001, ARCH002 |

### Sequence of one compilation

| Step | Action | Location |
| --- | --- | --- |
| 1 | Composer reads the project and calls the compiler service. | `Composer/src/Core/CompilationOrchestrator.fs` |
| 2 | The compiler service checks the source. Baker elaborates and saturates the graph. Source settlement reports located errors (`CCS8403` and others) or succeeds. | `clef/src/Compiler` |
| 3 | The source obligations are sent to the solver. | `Composer/src/Core/ProofDispatch.fs`, `dischargeSource` |
| 4 | The compiler service produces one revision. | `clef/src/Compiler/PSGSaturation/Publication/RevisionPublication.fs`, `publish` |
| 5 | Composer passes the revision to Alex. | `Composer/src/Core/Witnessing.fs`, `witness` |
| 6 | Alex validates the revision, then emits operations, their text, correspondence records, the writable storage inventory and the obligation transcription. Alex performs no file access. | `Alex/src/Alex/Generation.fs`, `generate` |
| 7 | Composer builds the catalog with its proof envelope and sends the MLIR obligations to the solver. | `Composer/src/Core/WitnessArtifacts.fs`, `ProofDispatch.fs` |
| 8 | The backend entry validates the revision and the catalog. The backend produces the target artifact. | `Composer/src/Core/Types/Pipeline.fs`, `WitnessedInput.validate` |
| 9 | One sink writes each intermediate file. A file that was not written is reported, and the exit code is non-zero. | `Composer/src/Core/IntermediateSinks.fs` |

## Rule

Baker constructs. Publication copies. Alex emits from published facts. The backend produces the target form.

| Tier in Alex | Function | Excluded |
| --- | --- | --- |
| Element | Emits one typed operation. | Selection of a width, a storage policy or a meaning |
| Pattern | Composes Elements from published operands, adaptations, relations and guards. | Computation of a fact. Completion of a missing fact |
| Witness | Reads one node at its position in the Huet zipper and returns the output of its Pattern. | Reconstruction of an algorithm, type inference, search for a declaration, repair |

A fact that Alex needs and cannot read is missing from the revision. Baker writes the fact and publication copies it. A computation performed at publication is work owed to a Baker recipe (`clef/AGENTS.md`).

The design documents are the authority: `PRDs/C-Series-Acceptance.md`, `PRDs/M-01-DialectAdmission.md`, the clef-lang-spec chapters on backend lowering and numeric selection, and the clef-lang-site pages on the Baker Saturation Engine and Nanopass Navigation.

## Changes made

### 1. Decisions removed from Alex, up to the notch

The notch is clef `b77f888`, Composer `b655e38` with the assessment added at `896ef98`, and Fidelity.Platform `d7cc3b7`.

Before the notch, Alex selected representations, chose signedness, searched the graph for structure and built algorithms. The correction moved those decisions to Baker and added source settlement checks to the compiler service. A program with facts that Baker does not yet settle now fails to compile with a located error.

The independent assessment (`C_F_Independent_Assessment_2026-09-26.md`, section 4) measured the sixteen removals claimed by the first checkpoint: six complete, eight partial, two incomplete. The table with each row is in the history of this file at `6ce5532`. Two rows changed since then, in change 7.

### 2. Strict rule

The assessment measured the notch against the owner's rule: Alex reads the published PSG and nothing else. At the notch 79 of 88 middle-end source files referenced the compiler service, and witnesses called 23 of its functions.

### 3. Contract as its own project

See [Fidelity.PSG](#fidelitypsg).

### 4. One revision from the compiler service

| Item | Location |
| --- | --- |
| Assembly of a revision | `clef/src/Compiler/PSGSaturation/Publication/RevisionPublication.fs`, `publish` |
| 184 field-by-field copy functions, generated | `clef/src/Compiler/PSGSaturation/Publication/RevisionMappers.fs` |
| Generator | `clef/tools/PSGContract/GenerateMappers.fsx`. It stops and names the difference when a contract type and its compiler service counterpart differ in a case or a field. |

`publish` returns `Error` for a graph with no current source projection. The error text begins with `Source emission admission:`.

`publish` calls projection readers that compute. Each computation is owed to a Baker recipe. The list is in `Alex/docs/04_Debt.md`.

### 5. Alex as its own project

The 90 source files of Alex were copied from Composer `896ef98`. Each `open` of a compiler service namespace became `open Fidelity.PSG`.

| Change | Measure |
| --- | --- |
| References to the compiler service | 0. The build has no reference to it. |
| Reads of the emission projection wrapped in a `Result` | 69 sites in 32 files now read the field directly. The error branch at each site was deleted. |
| Calls to analysis functions | Replaced by reads of `revision.Foreign` and `revision.Demand`. |
| File access | 0. Text is returned as a value. |
| Entry | `Alex/src/Alex/Generation.fs`, `generate : Request -> Result<Witnessed, Refusal>` |

### 6. Composer passes the revision

| Item | Location |
| --- | --- |
| Getting the revision and passing it to Alex | `Composer/src/Core/Witnessing.fs` |
| Sinks | `Composer/src/Core/IntermediateSinks.fs`. One `MailboxProcessor` for each file. No coordinator. |
| Backends converted to contract types | `src/BackEnd/LLVM` (seven files), `src/BackEnd/CIRCT/HardwareRealization.fs`, `src/BackEnd/AIE/KernelRealization.fs` |
| Build check | `build/WitnessArchitecture.targets`. ARCH002 fails the build on any source under `src/MiddleEnd`. |

### 7. Two silent failures corrected in the compiler service

| Defect | Correction | Test |
| --- | --- | --- |
| A kernel declaration with an ingress error was dropped. | The error is reported as `CCS8403` at the declaration. `clef/src/Compiler/Nanopass/KernelDeclarations.fs`, `NativeTypedTree/NativeService.fs` | `KernelModuleTests` |
| An output component with no pin was dropped from the hardware plan. | It is an error, as it was for an input. `clef/src/Compiler/Baker/Recipes/HardwareModuleRecipes.fs` | `HardwareModuleTests`, two cases |

Each test failed on the old code and passes on the corrected code.

### 8. Entire edge set in the revision

`revision.Edges` contains the relations implied by node kinds and every relation Baker recorded, each with class and role (`RevisionPublication.fs`, `publishEdges`). For `01_HelloWorldDirect`: 5,797 nodes, 6,860 edges, 54 reachable nodes.

### 9. Structural rules and validation at each boundary

See [Fidelity.PSG](#fidelitypsg). Alex calls `Integrity.check` in `generate`. Composer calls it in `WitnessedInput.validate`. The compiler service tests call it in `PublicationContractCases.fs`.

### 10. Tests divided by the origin of their input

See [Tests](#tests).

### 11. Fixtures use the complete pipeline

A fixture that called single nanopasses by hand failed in the compiler service, which compares the rows of a graph with a fresh settlement. Composer fixtures now check a complete program (`Composer/tests/Alex.Tests/Fixtures.fs`, `checkProgram`). The two lazy test classes went from 1 of 14 passing to 14 of 14.

### 12. Defects found by the moved tests

| Defect | Location | State |
| --- | --- | --- |
| A declaration queued by a node that returned an error was emitted by the next node. | `Alex/src/Alex/Traversal/NanopassArchitecture.fs` | Corrected. Two test cases. |
| An operand with no registered type produced the error text for a type mismatch. | `Alex/src/Alex/Patterns/MemoryPatterns.fs`, `pMemoryBuffer` | Corrected. |
| Alex read a callable carrier from one of two tables that contain it, with no equality check. | Contract | `Integrity.check` now reports a difference between the two tables. |
| A conditional records an error for a branch that is not a declared child, then emits the conditional. | `Alex/src/Alex/Witnesses/ControlFlowWitness.fs`, `MatchWitness.fs` | Open. The transfer returns `Error` because the error is recorded. |

### 13. Test scripts converted

| Script in `Composer/tests` | State |
| --- | --- |
| `SMTTransferRegression.fsx` | Converted. 163 cases pass. |
| `MappedSpanRegression.fsx` | Converted. Passes. |
| `Infrastructure/WitnessArchitectureTests.fsx` | Updated to the present build check. 8 checks pass. |
| `MemoryIndexRegression.fsx`, `StaticStorageRegression.fsx` | Do not compile. Both test Alex functions with compiler service types. They belong in the Alex repository. Open. |

## Fidelity.PSG

Repository `~/repos/Fidelity.PSG`, namespace `Fidelity.PSG`. It references BAREWire and nothing else.

### Source files, in compile order

| File | Content |
| --- | --- |
| `Identity.fs` | `Position`, `SourceRange`, `ModulePath`, `NodeId`, `TypeParamId` |
| `Numeric.fs` | Widths, value ranges, NTU kinds, numeric representations, runtime model, type layout |
| `Dimension.fs` | Dimension algebra values |
| `TypeIdentity.fs` | Frozen type identities. No mutable type cell of the checker is published. |
| `Nodes.fs` | `SemanticKind` and the node payload types |
| `Settled.fs` | Settled slots, layouts, scalar carriers, index transports, numeric operations |
| `Edges.fs` | `EdgeClass`, `EdgeRole`, `Hyperedge` and the proof records the roles contain |
| `Codata.fs` | Codata tables and the seven emission projections |
| `Node.fs` | `SemanticNode` |
| `Empty.fs` | Empty value of each projection |
| `Revision.fs` | `Revision`, `RevisionHeader`, platform widths, foreign storage and demand projections |
| `IntegrityNamed.fs` | Every position in a revision that contains a node identity. Generated. |
| `Integrity.fs` | The structural rules |

### Structural rules

`Integrity.check` returns a list of violations. An empty list means the revision is well formed.

| Rule | Statement |
| --- | --- |
| Header | The schema version of the revision equals the version of the reader. |
| Filing | Each node is stored under its own identity. |
| Closure | Every identity in the revision is the identity of a node in the revision. |
| Coverage | Every node has a row in `Emission.Callable.ValueShapes`, `AliasTargets` and `Supports`. Every reachable node has a row in `Emission.Numeric.SourceTypes` and `OccurrenceRepresentations`. |
| Requirement | Every member of a `Required` set has its row. |
| Reference | A lazy value has an occurrence row, an occurrence has a layout row, and a lazy thunk declaration is the thunk of a layout. |
| Agreement | `CallableCarriers`, `CallableJoins`, `CallableFlows` and `MutableCallableStorage` are equal in `Codata` and in `Emission.Callable`. |

The closure rule covers 432 positions. `tools/GenerateIntegrity.fsx` generates the list from the compiled contract. A test compares the generated file with the generator output. The earlier hand-written list covered about 70 positions.

Each rule was measured on published revisions before it was added. Four revisions, the largest with 269,661 identities, produced 0 violations. The Composer suite publishes a revision in each source-backed test, and none failed validation.

### Build checks on the contract source

| Code | Fails the build when |
| --- | --- |
| PSG001 | A source names `Clef.Compiler` or `FSharp.Compiler`. |
| PSG002 | The project references a project other than BAREWire. |
| PSG003 | A source uses file access, process start, environment access, `ConditionalWeakTable` or `mutable`. |

### Notes

| Note | Detail |
| --- | --- |
| Type shape | The contract types have the same names and fields as the compiler service publication types. This limited the conversion of Alex to `open` lines and field reads. |
| Node identity | `NodeId` is an integer from a process-wide counter in the compiler service. One fixture produced node 429 in one run and 185 in another. Design: `Alex/docs/03_Node_Identity.md`. |
| Duplicate facts | Four tables are stored twice. A sequence is described by a frame in `Codata` and by a protocol in `Emission`. Alex reads one form. The contract checks equality for the four tables only. |
| Binary form | The revision is an in-memory F# value. No binary layout exists yet. |
| Placement | The contract was first placed in BAREWire. The owner directed it to its own project. |

## Tests

### Location by kind

| Kind | Repository | Input |
| --- | --- | --- |
| Pattern, witness or traversal with given facts | Alex, `tests/Alex.Tests` | Revision built from contract values |
| Source through publication to Alex, or a backend | Composer, `tests/Alex.Tests` | Clef source text |
| Structural rule or build check of the contract | Fidelity.PSG, `tests/Fidelity.PSG.Tests` | Revision built from contract values |
| Output of publication | clef, `tests/Clef.Compiler.Service.Tests` | Clef source text |
| Command-line integration | Composer, `samples` and `tests/regression` | Sample projects. Unchanged. |

### Movement

| Step | Result |
| --- | --- |
| Conversion of the Composer tests to a published revision | 482 cases, 361 passed. 32 cases failed because the conversion added source preparation to hand-built graphs. Eleven assertions lost strength. |
| Move of tests in the scope of Alex | 117 tests with 215 cases moved to the Alex repository. 16 files were deleted from Composer and 9 files kept their source-backed tests. |
| Assertions about the compiler service | 19 tests with 32 cases kept in Composer, `PublicationRefusalTests.fs`. |
| Assertions in neither repository | 10. Each requires the compiler service to accept or reject a hand-built graph. The compiler service reports errors for the unmodified fixture, so the assertion cannot be isolated. List: `Alex_Tests_Port_2026-09-27.md`. |
| Differences between a moved test and its text at `896ef98` | 12, each with its reason in `Alex/docs/05_Tests.md`. |
| Restored assertions | The eleven assertions were restored. A test of a missing fact has two parts: the publication error for the modified source graph, and the error Alex returns for a revision without the fact. |

Files deleted from `Composer/tests/Alex.Tests`: `AggregatePatternTests`, `CallableFlowTests`, `CallableSymbolTests`, `CallableTransportTests`, `ContinuationPatternTests`, `ControlFlowOccurrenceTests`, `EnvironmentPatternTests`, `FunctionResultTests`, `IndexPatternTests`, `IndexSwitchTests`, `MlirComponentTests`, `MutableClosureTests`, `SequenceTransportTests`, `UnionLayoutPatternTests`, `WitnessRegistryTests`, `ZipperTests`. Each is at `6ce5532`.

`Composer/samples`, `Composer/tests/regression` and `Composer/docs/PRDs` have 0 changes.

### Limit found by the reviews

A revision with a modified fact in the form Alex does not read, and the published row unmodified, produces no error in Alex. The compiler service reports an error for the corresponding graph, so a published revision does not have this defect. Affected tests: five cases of `SequenceTransportTests` and one of `MutableClosureTests`.

## Verification

### Suites

| Suite | Cases | Pass | Fail |
| --- | --- | --- | --- |
| Fidelity.PSG, `tests/Fidelity.PSG.Tests` | 53 | 53 | 0 |
| Alex, `tests/Alex.Tests` | 217 | 217 | 0 |
| Composer, `tests/Alex.Tests` | 300 | 290 | 10 |
| clef, `tests/Clef.Compiler.Service.Tests`, complete | 1,753 | 1,419 | 334 |

Composer failures: `ProgramSequencePatternTests` (6) and the two source-backed tests of `SequenceBoundaryTests` fail on `CCS8403` for a program with a sequence. `StringBoundaryTests` `toBytes` (1) and `StringComparisonWitnessTests` `alias` (1) are the failures recorded at the notch.

clef failures: the 334 are not classified. No failing test name concerns kernel declarations, hardware modules or publication, which are the areas changed since the notch. The notch was not built and run, so the count has no recorded baseline. The owner's baseline after the cleanup of 2026-09-26 was 300 failures of 1,605.

### Scoped commands of the notch

| Scope | At the notch | Now |
| --- | --- | --- |
| Composer `StringBoundaryTests`, `StringComparisonWitnessTests`, `ArtifactProofTests` | 44 of 46 | 44 of 46, same two failures |
| `MlirComponentTests` | 4 of 8 | 8 of 8, in the Alex repository |
| Composer `KernelModuleTests`, `HardwareModuleTests` | 18 of 18 | 21 of 21, three tests added |
| clef `ArrayConstructionCases` | 11 of 12 | 11 of 12, same failure |
| clef `PublicationContractCases` | New | 8 of 8 |
| `SMTTransferRegression.fsx` | 163 of 163 | 163 of 163 |

### Other test programs in Composer

All 14 other test projects build. They are executables. Six were run before work stopped.

| Program | Exit | First error |
| --- | --- | --- |
| `CCS.Editor.Tests` | 1 | `CCS8011` in its fixture |
| `NativeCallbacks.Tests` | 134 | `Unsupported required artifact typed memory operation: View` |
| `Mmio.Tests` | 134 | `Valid MMIO program failed` |
| `MCU.Tests`, `IOMap.Tests` | 134 | `IndexOutOfRangeException` at the start of `main`. Run with no arguments. |
| `DeviceAccess.Tests` | Stopped | 22 `PASS` lines before the stop |

Seven programs were not run. The state of these programs at the notch was not recorded, so no cause is assigned here.

### Samples

```sh
cd Composer/tests/regression
dotnet fsi Runner.fsx -- --jobs 8 --timeout 360 --results <directory>
```

| Outcome | Samples |
| --- | --- |
| Compiles and runs with the expected output | 1: `01_HelloWorldDirect` |
| Fails to compile with compiler service errors | 50 |

Alex is not called for the 50. Since the notch, seven files changed under `clef/src/Compiler`: the project file, the two publication files and the four files of change 7. The settlement and range code is unchanged.

| State | Compiled | Ran correctly | Source |
| --- | --- | --- | --- |
| Composer `d30145e`, 2026-09-26 13:44 | 21 of 48 | 21 | `docs/evidence/2026-09-26-manifest-audit.json` at that commit |
| clef `fd4ee1b`, Composer `b4f6396`, 2026-09-26 17:15 | 27 of 51 | 26 | `C_F_Completion_Ledger.md` |
| After the cleanup, evening of 2026-09-26 | 0 of 51 | 0 | Owner's baseline |
| Notch | 1 recorded | 1 | Checkpoint of the notch |
| After the separation, 2026-09-27 13:51 | 1 of 51 | 1 | Harness |
| After the division of the tests, 2026-09-27 18:49 | 1 of 51 | 1 | Harness |

The samples that compiled on 2026-09-26 compiled with decisions made in Alex. The error texts that now stop them were added to the compiler service at `fd4ee1b`, `38d184a` and `b77f888`. `CCS8011` dates from 2026-09-05.

| Error kind | Samples | Code | Owner |
| --- | --- | --- | --- |
| Range of a value is unobservable | 39 | `CCS8011`, `CCS8012` | Range analysis, and the source that bounds the value |
| Settlement domain missing | 37 | `CCS8403`, no source location | Consequence of the other errors |
| Numeric carrier unsettled | 36 | `CCS8403` NumericPublication | Baker numeric recipes |
| Borrow of string bytes unproved | 20 | `CCS8403` BoundaryEmission | `Baker/Recipes/BoundaryRecipes.fs`. It accepts program-resident immutable strings only. |
| Real operation without contract | 15 | `CCS8403` NumericPublication | Baker numeric operation recipes |
| Dispatch selector without carrier | 14 | `CCS8403` NumericPublication | Baker index transport |
| Callable convention unsettled | 11 | `CCS8403` | Baker callable recipes |
| Record field unsettled | 8 | `CCS8403` UnsettledField | Baker |
| Width-named type or suffixed literal in the source | 7 | `CCS8706`, `CCS8018`, `CCS8009` | The sample source |
| `Sys.readline` boundary unsettled | 4 | `CCS8403` BoundaryEmission | Baker |

| Location of the errors | Samples |
| --- | --- |
| Platform library only (`Console.clef`) | 6: `02_HelloWorldSaturated`, `03_HelloWorldHalfCurried`, `04_HelloWorldFullCurried`, `04a_ProgramClosures`, `04c_DefaultDemand`, `07_BitsTest` |
| Platform library and the sample source | 20 |
| Sample source only | 23 |
| Placement error with no code | 1: `08e_OptionFolds` |

`Linux/x86_64/Console.clef` has errors in 20 samples: write of a constructed string, read of a line, range of `s.Length`. `Linux/x86_64/Format.clef` has errors in 19 samples: ranges in the integer and float formatters.

`16_SeqOperations` takes 299 seconds to fail with 1,633 errors. The time is spent in the compiler service front end. The program generates 3,485 obligations.

Per-sample results are in [Appendix A](#appendix-a-samples).

### HelloProof

The script `ship-of-theseus/HelloProof/run.sh` uses a compiler pinned on 2026-08-31. The stages were run by hand with the present compiler. The artifacts were written to a separate directory. The tracked files of the harness are unchanged.

```sh
cd ship-of-theseus/HelloProof/sample
Composer compile HelloWorld.fidproj -k --artifacts-dir <directory> --output <directory>/helloworld
cvc5 --incremental <directory>/intermediates/06b_obligations.smt2
```

| Stage | Result |
| --- | --- |
| Obligations generated | 51. The harness record has 23. |
| Recorded obligation identities present | 23 of 23 |
| Design-time solver run | 51 of 51 `unsat` |
| Compile | Fails with three `CCS8403` errors in `Console.clef` |
| MLIR export, ELF cross-check, Rocq | Not run. No MLIR and no executable is produced. |

The 28 added obligations: numeric carrier coverage 15, integer literal range 4, integer representation coverage 4, intrinsic write proof 4, continuation layout 1. The three errors are the errors of `02_HelloWorldSaturated`. The work that makes the six library-only samples compile also makes HelloProof compile.

Obligation identities such as `intrinsic_write_4376` contain a node number from the process counter.

## Decisions that remain in Alex

Source: `Alex/docs/04_Debt.md`, assessment section 5 and Appendix A, and the reviews of 2026-09-27. A file-by-file measurement on the present source was started and stopped for this document.

| Decision or defect | Location | Measure |
| --- | --- | --- |
| Branch on the type of a node | `EagerPatterns`, `EnvironmentPatterns`, `ContinuationPatterns`, `MmioPatterns` | 5 sites |
| Index-cast signedness selected from a range | `Patterns/MemoryPatterns.fs`, `indexCastForRange`, called by `BorrowedViewPatterns.fs` | 1 function |
| Conversion signedness and float comparison order | `Patterns/ApplicationPatterns.fs` | Assessment section 5.3 |
| Record fields found by name. Collection layout and case numbers | `RecordPatterns`, `RecordWitness`, `CollectionPatterns` | Assessment section 5.3 |
| Shape found by structure | `StructuralWitness`, `TypeAnnotationWitness`, `VarRefWitness` | Assessment section 5.5 |
| Tag extraction and comparison chain built in the Pattern | `Patterns/ControlFlowPatterns.fs`, `pBuildMultipleMatchElimination` | 1 function, with mutable state |
| Traversal start nodes and their order | `Traversal/NanopassArchitecture.fs`, `runAllNanopasses` | 1 function |
| Silent failures | Assessment section 5.6 | 6 |
| Operations emitted after a recorded error | `ControlFlowWitness`, `MatchWitness` | 2 files |
| Exceptions in place of returned errors | `failwith`, `invalidOp` | 73 uses |
| Mutable state | `mutable`, reference cells, `ResizeArray`, assignment | 128 lines |
| Environment reads, console output, random identifier | | 3, 10, 1 |
| Target-specific forms in shared Patterns | Record, function and conditional Patterns | Assessment section 5.3 |

## Decisions that remain outside Baker

| Item | Location |
| --- | --- |
| Computation at publication | `RevisionPublication.fs` calls `WitnessEmission.tryRead`, `BorrowedViews.operation`, `MappedSpans.forLayout`, `MappedBindings.tryFindCall`, `Mmio.operation`, `ExplicitDemand.operand`, `ObligationDischarge.ofGraph` |
| Projection readers that compute | `CallableEmission`, `CallableIngress`, `OrdinaryDemand`, `StorageWitness`, `Meets`, `StringByteStorage`, `MemoryPublication`, `SpatialPublication` |
| Process-wide caches | `ConditionalWeakTable` in 14 or more readers |
| Backend reads operation values | `Composer/src/BackEnd`, `Core/WitnessArtifacts.fs` |
| Platform facts read again from declarations | `CompilationOrchestrator.fs`, `BackEnd/MCU/Target.fs`, `XtensaTarget.fs` |
| JSON through .NET libraries | Nine files in Composer, two in clef |

## Plan for the incremental build

Direction from the owner: the compiler service presents a new revision, Alex compares it with the previous one, emits again only the changed parts as MLIR segments, and the backend rebuilds the matching objects and links the ELF again. The revision is a binary buffer declared with BAREWire and passed with no copy. Reference: `Nanopass_Incremental_Contract_Direction.md`, sections 2.2, 2.5 and 2.6.

| Step | Deliverable | Owner | Acceptance |
| --- | --- | --- | --- |
| 1 | Node identity derived from source: the declaration by qualified name, and the position of the node inside the declaration. Region table with an identity hash and a content hash for each declaration. | Compiler service | Two compilations of one source in different process states produce equal identities. An edit to one function body changes one content hash. |
| 2 | Binary layout of the revision declared with BAREWire: fixed-width records, table of offsets, no machine addresses. The file on disk is the buffer. | `Fidelity.PSG`, BAREWire | Round trip equality with the in-memory revision. `Integrity.check` runs on the reader. A second process maps the buffer and reads it. |
| 3 | One generated read-only reader library for Alex, the sinks, Lattice and Bozzetto. | `Fidelity.PSG` | Alex reads the buffer with no deserialization step. |
| 4 | Witness units in the revision: start node, member nodes and the relations that cross the unit boundary. One zipper and one accumulator for each unit in Alex. | Decision 1 below | Alex verifies that every crossing edge in the edge set is listed by a unit. Output order is deterministic. |
| 5 | Comparison of two revisions by region identity and content hash. Alex emits again for changed units only. | Baker selects the changed regions. Alex compares hashes. | One body is edited in a program with independent functions. The unaffected function has 0 recipe and witness executions. |
| 6 | One MLIR segment and one object for each unit. Link with LLD. The manifest and the ELF are published together. | Composer backend | A cancelled or superseded job publishes nothing. |
| 7 | Sinks in separate processes map the buffer and write JSON through `Fidelity.Data`. | Composer | The compile time is independent of the sinks. |

Steps 1 and 2 come first. The present `NodeId` and the in-memory revision block every later step.

Measurement for step 4 (`Alex/tools/PlanMeasure.fsx`): with every crossing edge counted as a connection, the five start nodes of `01_HelloWorldDirect` form one group. The crossing relations are demand, boundary proof, numeric proof and initialization rows.

## Work in process at this point

| Item | State | Resume |
| --- | --- | --- |
| Alex test expansion: shared helpers defined once in `Build.fs`, every fixture a revision that passes `Integrity.check`, tests for `Generation.generate`, `Correspondence.validateOccurrence` and a positive `RequirementWitness` case | Started and stopped. The test tree was returned to the verified state, 217 of 217. No partial change is in the repository. | First item after the audit. Fixtures currently omit rows the rules require, and four rows contain `NodeId -1`. |
| Move of `MemoryIndexRegression.fsx` and `StaticStorageRegression.fsx` to Alex tests | Not started. Both scripts fail to compile in Composer. | With the item above |
| Build check tests for `Alex/build/Boundary.targets` | Not started. The contract has them in `GateTests.fs`. | With the item above |
| File-by-file measurement of decisions in Alex, Composer and publication | Started and stopped. No output. | After the audit, or replaced by the audit |
| Remaining seven Composer test programs | Not run | Run each, and record the first error |
| Classification of the 334 clef failures | Not started | Group by error text, as done for the samples |
| Vocabulary | Identifiers and documents written on 2026-09-27 use "refuse" and "refusal": type `Alex.Generation.Refusal`, `Fixtures.entryRefusal`, `PublicationRefusalTests.fs`, `Alex/docs/05_Tests.md`, `Alex_Tests_Port_2026-09-27.md`, `Composer/tests/Alex.Tests/README.md`, `Fidelity.PSG/README.md`. | Rename to error terms |
| Correction of `witnessBranchScope` to return an error and emit nothing | Not started | After the test expansion |

Nothing is committed. Every change since the heads below is in the working trees.

## Revisions and working trees

| Repository | Notch | Head | Uncommitted |
| --- | --- | --- | --- |
| clef | `b77f888` | `3b50410` | `RevisionPublication.fs`, `RevisionMappers.fs`, `GenerateMappers.fsx`, test project file, new `PublicationContractCases.fs` |
| Fidelity.PSG | None | `de9b6a9` | `Numeric.fs`, `Revision.fs`, project file, `README.md`. New: `Edges.fs`, `Empty.fs`, `Integrity.fs`, `IntegrityNamed.fs`, `tests/`, `tools/` |
| Alex | Copied from Composer `896ef98` | `85f071e` | `Generation.fs`, `MemoryPatterns.fs`, `NanopassArchitecture.fs`, `Boundary.targets`, `AGENTS.md`, `README.md`, `docs/04_Debt.md`. New: `docs/05_Tests.md`, `tests/`, `tools/PlanMeasure.fsx` |
| Composer | `b655e38`, `896ef98` | `6ce5532` | `src/Core/Types/Pipeline.fs`, 39 test files under `tests/Alex.Tests` changed or deleted, `Fixtures.fs`, test `README.md`, three test scripts, this document, `Alex_Tests_Port_2026-09-27.md` |
| Fidelity.Platform | `d7cc3b7` | `d7cc3b7` | None |
| BAREWire | None | `61b0bf7` | None |
| ship-of-theseus | None | `354a0f9` | 21 files modified before this work. None modified by this work. |

## Remaining work, in order of dependence

| Order | Work | Owner |
| --- | --- | --- |
| 1 | Remove each decision in Alex. Baker publishes the fact, or the code is deleted. Silent failures first. | Baker, Alex |
| 2 | Convert each computation at publication to a Baker recipe. | Baker |
| 3 | Make the platform library compile: constructed string write, borrow lifetime, `Sys.readline`, range of `s.Length` in `Console.clef`, and ranges in `Format.clef`. | Baker `BoundaryRecipes.fs`, range analysis |
| 4 | Correct the three failures of the notch: unused array binding, `toBytes` Meet, aliased extent. | Baker |
| 5 | Steps 1 to 7 of the incremental build plan. | As listed |
| 6 | Backend input as MLIR text and correspondence records. | Composer, Alex |
| 7 | JSON through `Fidelity.Data`. Compiler service intermediates through sinks. | Composer, clef |
| 8 | BorrowedView on settled facts. Target-specific forms out of shared Patterns. | Baker, Alex, Composer |
| 9 | Source constructions for the missing String operations, lazy values and sequences. | Baker |
| 10 | Artifact contracts for arrays, writable storage, frames and spatial artifacts under the three proof stages. | Composer backends |

Device execution is unchanged from the notch. HelloNappy is not restored.

## Decisions for the owner

### 1. Computation of the witness units

| | |
| --- | --- |
| Owner, 2026-09-27 | A revision contains the entire edge set. Alex analyzes it and determines where the zipper starts and the number of threads or processes. |
| Documents | Baker establishes independent work and Alex receives scopes with settled imports and exports (`Nanopass_Incremental_Contract_Direction.md`, 2.5 and 2.6). The emission traversal does not query the hyperedge set (`clef-lang-spec/spec/program-hypergraph.md`, section 5 item 2, and 5.1). |
| Option A | Baker publishes the units. Alex reads the entire edge set to verify them, starts one zipper for each unit and sets the worker count within the limit of the host. |
| Option B | Alex computes the units from the edge set. The contract declares which edge roles connect two declarations. |
| Recommendation | Option A |

### 2. Node identity

Design in `Alex/docs/03_Node_Identity.md`. Recommendation: build it as written. The hash function and width are chosen with BAREWire at step 2 of the plan.

### 3. Binary form

Four proposals in `Alex/docs/02_Revision_Contract.md`: offset-indexed layout, JSON rendered by a sink, offsets in place of addresses, one generated reader. Recommendation: accept the four.

### 4. One storage location for each fact

Recommendation: remove the duplicate tables and forms when the binary layout is declared.

### 5. Tests of the compiler service in Composer

`PublicationRefusalTests.fs`, `PublicationAdmissionTests.fs` and two tests of `CallableOperandTests.fs` call no code of Alex. Recommendation: move them to `clef/tests/Clef.Compiler.Service.Tests`.

## Open failures from the notch

| Test | Error | Correction |
| --- | --- | --- |
| clef `ArrayConstructionCases`, unused construction | `CCS8403`: a dynamic array requires one declared writable stack space | Correct the demand inventory in its source owner |
| Composer `StringBoundaryTests`, `toBytes` | `Published adaptation disagrees with its exact source numeric meet` | Publish the value node and the numeric operand of the store. The Pattern reads both. |
| Composer `StringComparisonWitnessTests`, `alias` | `AX4001`: emitted 64 bits, published 8 bits | Settle the adaptation at the sequence boundary in Baker |

## Appendix A. Samples

Result of each sample at Composer `d30145e` on 2026-09-26, result on 2026-09-27, and the error kinds reported.

| Sample | 2026-09-26 | Now | Error kinds |
| --- | --- | --- | --- |
| `01_HelloWorldDirect` | Compiled and ran | Compiles and executes | None |
| `02_HelloWorldSaturated` | Compiled and ran | Fails to compile | boundary: readline, boundary: string bytes |
| `03_HelloWorldHalfCurried` | Compiled and ran | Fails to compile | boundary: readline, boundary: string bytes |
| `04a_ProgramClosures` | Not selected | Fails to compile | boundary: string bytes |
| `04b_DimensionalClosures` | Not selected | Fails to compile | numeric: real operation, settlement domain absent |
| `04c_DefaultDemand` | Not selected | Fails to compile | boundary: string bytes |
| `04_HelloWorldFullCurried` | Fails to compile | Refused | boundary: readline, boundary: string bytes |
| `05_AddNumbers` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent |
| `06_AddNumbersInteractive` | Fails to compile | Refused | boundary: readline, boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent |
| `07_BitsTest` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `08a_OptionDefaults` | Fails to compile | Refused | callable, numeric: carrier, range not observable, record field, settlement domain absent |
| `08b_OptionDefaultWith` | Fails to compile | Refused | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent |
| `08c_OptionAlternatives` | Fails to compile | Refused | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent |
| `08d_OptionIteration` | Fails to compile | Refused | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent |
| `08e_OptionFolds` | Fails to compile | Refused | other |
| `08_Option` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `09a_ResultCallbacks` | Fails to compile | Refused | numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent |
| `09b_ResultElimination` | Fails to compile | Refused | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent |
| `09c_ResultCases` | Fails to compile | Refused | numeric: carrier, range not observable, record field, settlement domain absent |
| `09_Result` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `10a_ImperativeControl` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `10_Records` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `11a_DirectCaptures` | Fails to compile | Refused | numeric: carrier, numeric: real operation, range not observable, settlement domain absent |
| `11b_LoopCaptures` | Fails to compile | Refused | callable, numeric: carrier, range not observable, settlement domain absent |
| `11_Closures` | Fails to compile | Refused | boundary: string bytes, callable, numeric: carrier, range not observable, settlement domain absent |
| `12_HigherOrderFunctions` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `13_Recursion` | Fails to compile | Refused | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `14a_LazyScalarResults` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent |
| `14b_LazyStringViews` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `14_Lazy` | Compiled and ran | Fails to compile | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent |
| `15a_SequenceSemantics` | Compiled and ran | Fails to compile | callable, numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent |
| `15b_SequenceElements` | Compiled and ran | Fails to compile | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent |
| `15c_SequenceTemplateBorrows` | Compiled and ran | Fails to compile | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent |
| `15d_SequenceAdditive` | Compiled and ran | Fails to compile | numeric: carrier, numeric: dispatch selector, settlement domain absent |
| `15_SimpleSeq` | Fails to compile | Refused | boundary: string bytes, numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent |
| `16a_SequenceOperations` | Compiled and ran | Fails to compile | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent |
| `16b_SequenceCallbacks` | Fails to compile | Refused | numeric: carrier, numeric: dispatch selector, settlement domain absent |
| `16c_SequenceComposition` | Fails to compile | Refused | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent |
| `16d_SequenceCollect` | Compiled and ran | Fails to compile | callable, numeric: carrier, numeric: dispatch selector, settlement domain absent |
| `16e_SequenceSearch` | Fails to compile | Refused | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, sequence, settlement domain absent |
| `16f_SequenceOptions` | Compiled and ran | Fails to compile | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, sequence, settlement domain absent |
| `16g_SequenceStartup` | Fails to compile | Refused | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent |
| `16h_SequenceApplications` | Compiled and ran | Fails to compile | callable, numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent |
| `16_SeqOperations` | Fails to compile | Refused | boundary: string bytes, callable, numeric: carrier, numeric: dispatch selector, other, range not observable, record field, sequence, settlement domain absent |
| `17_ExternCall` | Fails to compile | Refused | source type or literal |
| `18_Generalization` | Fails to compile | Refused | range not observable, source type or literal |
| `19_ModuleValues` | Fails to compile | Refused | range not observable, source type or literal |
| `20_ArraySurface` | Fails to compile | Refused | other, range not observable, source type or literal |
| `21_RecordsAndTags` | Fails to compile | Refused | range not observable, source type or literal |
| `22_UnionPayloads` | Fails to compile | Refused | range not observable, source type or literal |
| `23_RecordSurface` | Fails to compile | Refused | range not observable, source type or literal |
