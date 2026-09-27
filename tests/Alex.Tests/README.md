# Tests of the path from source to witness, and of the backends

This project holds the tests whose input is Clef source text, and the tests that enter a Composer backend or a Core module. The tests of Alex whose input is stated by hand moved to the Alex repository on 2026-09-27 (`Alex/tests/Alex.Tests`, described in `Alex/docs/05_Tests.md`). The project keeps its name, `Alex.Tests`, for the present.

The sample programs under `samples` and their harness under `tests/regression` are separate. They are the integration tests of the compiler as a command, and nothing in this project replaces them.

## How to run

```sh
dotnet test tests/Alex.Tests/Alex.Tests.fsproj
```

The tests run serially inside one process, because the compiler service draws node identities from a supply that is global to the process. Independent check jobs run in separate processes, as the [regression policy](../../docs/Regression_Check_Policy.md#concurrency-evidence-and-honest-outcomes) describes.

The project references Composer, which references the compiler service, the published contract and Alex. `mlir-opt` must be on the path. A missing or failing tool fails the test. Tests that discharge obligations need `cvc5`.

## What the project holds

| Kind | Files | What is examined |
| --- | --- | --- |
| Source carried to the witness | `NumericOperationTests`, `NumericPublicationTests`, `MemoryWitnessTests`, `StringBoundaryTests`, `StringComparisonWitnessTests`, `LazyOperandTests`, `LazyTransportTests`, `ProgramValuePatternTests`, `ProgramSequencePatternTests`, `IntrinsicWriteWitnessTests`, `ForeignDeclarationTests`, `KernelModuleTests`, `HardwareModuleTests`, and the source-backed tests of `EagerWitnessTests`, `LambdaOccurrenceTests`, `RawConstantMatchTests`, `RequirementTests`, `SequenceBoundaryTests`, `TraversalOccurrenceTests`, `UnitResultTests` | A program is checked by the compiler service, published as one revision, and witnessed by Alex. The test examines what Alex produced from the published facts. |
| Catalog, proof and backend | `WitnessArtifactTests`, `ArtifactProofTests`, `BoundaryAbiTests`, `WritableStorageTests`, `LLVMIntrinsicWriteTests`, `LLVMRequirementTests` | The catalog of a witnessing, its proof envelope, the backend entry, and target realization. |
| Publication | `PublicationAdmissionTests`, `PublicationRefusalTests`, two tests of `CallableOperandTests` | What the compiler service settles and what it refuses to publish. These examine the compiler service alone. |

## The form of a fixture

A fixture checks a complete program through the pipeline a compilation uses, and publishes it once.

| Helper in `Fixtures.fs` | Use |
| --- | --- |
| `checkProgram registerBits source path` | Checks a program under a platform description that offers every native integer representation. Returns the graph as the compiler service settled it. |
| `checkProgramWithSpaces registerBits source path` | The same, under a description that also declares an immutable and a writable program space. A program that initializes a value at module level needs it. |
| `checkScalarProgram source path` | Checks a program under a description with three representations. The numeric tests depend on its carriers. |
| `publish graph` | Publishes the revision. Every consumer in one test receives the same revision. |
| `publicationRefusal graph`, `refusePublication fragment graph` | The refusal of a graph that the compiler service does not publish. |
| `entryRefusal revision` | What Alex answers at its entry to a revision it must refuse. |
| `proofEnvelope scope` | The proof a catalog carries into a backend. |
| `mlirOpt arguments text` | Runs the MLIR tool over text serialized from operations. |

A fixture does not replay a slice of the pipeline by hand. The compiler service compares the rows a graph holds with a fresh settlement, and it refuses a graph that was settled in part.

## The form of a retraction test

A test that a fact is required has two halves.

| Half | What it requires |
| --- | --- |
| Publication | The source graph is changed, and the compiler service refuses to publish it. The test requires the reason. |
| Alex | The revision published from the unchanged source is copied with the same fact withdrawn, and given to the same Pattern, witness or entry. The test requires the refusal text Alex issues, no emitted operation and no bound operand. |

## What these tests do not establish

They do not establish acceptance of the language, native execution or the discharge of every proof stage. The sample programs and HelloProof are the oracles for those. A test here that passes shows that one source construct reaches the witness with its facts intact.
