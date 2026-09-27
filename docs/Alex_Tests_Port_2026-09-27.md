# Division of the tests of Alex

Date: 2026-09-27. Scope: `tests/Alex.Tests` in this repository, and `tests/Alex.Tests` in the Alex repository. This document replaces the account of the first port of the same day. The sample programs under `samples`, their harness under `tests/regression` and the documents under `docs/PRDs` were not changed.

## What was done, in order

| Step | What happened | Result |
| --- | --- | --- |
| 1. Port | Alex left this repository and receives a published revision. Every test was changed to publish its graph through the compiler service. | 482 cases, 361 passed. 32 cases failed because the port added source preparation to graphs built by hand, and eleven assertions lost strength. |
| 2. Division | By the owner's decision, a test that scopes with Alex moved to the Alex repository, where it states its input as values of the contract. A test whose input is source text, or which enters a backend or a Core module, stayed here. | 117 tests with 215 cases left this project. |
| 3. Repair of what stayed | Fixtures that replayed a slice of the compiler pipeline by hand now check a complete program. Each retraction test has two halves. A catalog that enters a backend carries its proof. | The cases that failed in their fixture now reach their assertions. |
| 4. Publication tests | The assertions about the compiler service that a moved test could not keep were kept here, in `PublicationRefusalTests.fs`. | 19 tests with 32 cases. |

## Result in this repository

| Measure | Value |
| --- | --- |
| Cases | 300 |
| Passed | 290 |
| Failed | 10 |
| Revisions refused for their form, outside tests that require it | 0 |

| Failing test | Cases | Cause |
| --- | --- | --- |
| `ProgramSequencePatternTests` | 6 | The compiler service refuses the fixture program at numeric settlement (`CCS8403`): an integer carrier of a module-level sequence has no finite observable range. Recorded before the division. |
| `SequenceBoundaryTests`, the two source-backed tests | 2 | The compiler service does not settle a program that holds a sequence. With the complete pipeline the tests stop at the same refusal. Before the repair they failed in their fixture. |
| `StringBoundaryTests`, independent `toBytes` snapshots | 1 | `Published adaptation disagrees with its exact source numeric meet`. Recorded at the notch. |
| `StringComparisonWitnessTests`, callable extent `alias` | 1 | The witnessed carrier is 64 bits and the published carrier is 8 bits. Recorded at the notch. |

All ten are findings about the compiler service. None is a finding about Alex or about this repository.

## Result in the Alex repository

[[ALEX-COUNT]] The differences between each moved test and its text at `896ef98` are listed with their reasons in `Alex/docs/05_Tests.md`.

## The scoped oracles of the checkpoint

| Scope | Recorded at the notch | Now |
| --- | --- | --- |
| `StringBoundaryTests`, `StringComparisonWitnessTests`, `ArtifactProofTests` | 44 of 46 within the 54-case scope | 44 of 46, the same two failures |
| `MlirComponentTests` | 4 of 8 within the 54-case scope | 8 of 8, in the Alex repository. The four array-read cases failed source preparation at the notch. They now state their facts as contract values. |
| `KernelModuleTests`, `HardwareModuleTests` | 18 of 18 | 21 of 21, with three tests added on 2026-09-27 |
| clef `ArrayConstructionCases` | 11 of 12 | 11 of 12, the same failure |

## Files removed from this project

Sixteen files held only tests that moved: `AggregatePatternTests`, `CallableFlowTests`, `CallableSymbolTests`, `CallableTransportTests`, `ContinuationPatternTests`, `ControlFlowOccurrenceTests`, `EnvironmentPatternTests`, `FunctionResultTests`, `IndexPatternTests`, `IndexSwitchTests`, `MlirComponentTests`, `MutableClosureTests`, `SequenceTransportTests`, `UnionLayoutPatternTests`, `WitnessRegistryTests`, `ZipperTests`.

Nine files kept their source-backed tests and gave up the rest: `CallableOperandTests`, `EagerWitnessTests`, `LambdaOccurrenceTests`, `RawConstantMatchTests`, `RequirementTests`, `SequenceBoundaryTests`, `TraversalOccurrenceTests`, `UnitResultTests`, `WitnessArtifactTests`.

Every file is in the history of this repository at `6ce5532`.

## Assertions that neither repository holds

Ten assertions about the compiler service could not be kept. Each required the compiler service to settle or to refuse a graph built by hand. The compiler service refuses the unchanged fixture today, so the assertion cannot be separated from that refusal. Each moved test keeps its assertions about Alex.

| Test | Assertion | Refusal of the unchanged fixture |
| --- | --- | --- |
| `CallableSymbolTests`, anonymous closure identities | Preparation of the two anonymous closure graphs | A callable carrier is missing or does not match its source participants |
| `CallableOperandTests`, higher order, the row with a capture and no returned callable | No residual after settlement, and refusal of a removed carrier | The same |
| `CallableTransportTests`, intrinsic annotations, two rows | Preparation of the fixture | An integer carrier has no finite observable range |
| `CallableTransportTests`, continuation callable read, two rows | No residual, and preparation of the fixture | The same |
| `SequenceTransportTests`, forward | Refusal of a graph whose flow row was removed | The same, at the two state bindings |
| `SequenceTransportTests`, join | Acceptance of a graph whose join flow was narrowed | The same |
| `SequenceTransportTests`, raw frame formal | Acceptance of a graph with a forged flow row | The same |
| `SequenceTransportTests`, changed frame, four rows | Refusal with `Sequence family disagrees` | The same |
| `SequenceTransportTests`, changed generator formal and signature | Refusal with `Sequence family disagrees` | The same |
| `LambdaOccurrenceTests`, shared body | Preparation of the fixture | A callable carrier is missing or does not match its source participants |

These assertions return when the compiler service settles the constructs they concern. Their home is then the test project of the compiler service.

## Tests that examine the compiler service alone

`PublicationRefusalTests.fs`, `PublicationAdmissionTests.fs` and two tests of `CallableOperandTests.fs` examine what the compiler service settles and what it refuses to publish. They call no code of Alex. They stayed here so that no coverage was lost. The checkpoint lists their move to `clef/tests/Clef.Compiler.Service.Tests` as a decision for the owner.

## Repairs made to the compiler service on the same day

| Repair | File | Test |
| --- | --- | --- |
| A kernel declaration whose ingress does not settle is reported as `CCS8403` at its site. It was dropped. | clef `Nanopass/KernelDeclarations.fs`, `NativeTypedTree/NativeService.fs` | `KernelModuleTests`, a kernel declaration whose ingress does not settle is reported at its site |
| An output component with no pin is refused, as an input already was. It was dropped from the plan. | clef `Baker/Recipes/HardwareModuleRecipes.fs` | `HardwareModuleTests`, an output component without a pin cannot leave the hardware plan, two cases |

Each test was run against the old behaviour and failed, then against the repair and passed.
