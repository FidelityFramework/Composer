# Clef and Composer architecture checkpoint

Rewritten completely on 2026-09-28 between 01:24 and 01:50 EDT, for the owner and architect of the compiler and for the next engineer or auditor who takes up the work. It records the state of the work at that time. The text of 2026-09-26 is in the history of this file at Composer `a17795b`. The text of 2026-09-27 evening was never committed. A copy of it is at `/tmp/claude-1000/-home-hhh-repos-clef/78f2ebc8-0eb6-4102-8430-02b05bed4795/scratchpad/checkpoint/2026-09-28/checkpoint-before.md`, a temporary directory. The design is in the documents listed under [Design authority for this work](#design-authority-for-this-work). This text points to them and does not restate them.

## Purpose of the present effort

Work on the language surface is paused while Alex is cleaned with every check in force. The criterion is in `clef/AGENTS.md` and in the memory notes `alex-psg-rearchitecture-goals-and-limits.md` and `stop-the-world-alex-cleanup-purpose.md`. The samples are the command-line integration tests of the compiler and a map of the language surface. They are not a parity target. No count in this document was raised by weakening a check or a test.

Since 2026-09-27 the samples are brought up one at a time through the entire pipeline (memory note `vertical-slices-with-reuse-dividend.md`). The owner's goal, stated after the commit of step A: "stay with Opus agents to take this as far as you can. I really want to be see another legitimate compile/run of another sample." A legitimate run has every proof stage in force and nothing bypassed.

## Sources of the facts in this document

| Marker | Meaning |
| --- | --- |
| Verified | Established by a command of this rewrite on 2026-09-28 between 01:24 and 01:50: `git`, `grep`, `jq`, `cmp`, `wc`, the drift gate, or a read of the counters of a recorded TRX file. |
| Recorded | Taken from the logs of the implementer, reviewer and verifier runs of 2026-09-27 and 2026-09-28, with the time of each run. They are under `/tmp/claude-1000/-home-hhh-repos-clef/78f2ebc8-0eb6-4102-8430-02b05bed4795/scratchpad`, directories `step-A`, `step-A-review`, `step-A2` and `vertical/results`. That directory is temporary. Every figure this document relies on is written in this document. |
| Study | Taken from the result of a read-only study or verifier, or from the memory note that records it. Not re-checked, unless marked "checked". |
| Document | Taken from the named design document, specification chapter, paper or memory note. |

## State

| Subject | State on 2026-09-28 at 01:50 |
| --- | --- |
| Heads | clef `3f36e40` (step A, 2026-09-27 22:58). Fidelity.PSG `5476a6e`, Alex `9d3e87b` and Composer `a17795b` are unchanged since 2026-09-27 19:03. |
| Working trees | clef: the step A2a changeset. Alex and Composer: the cleanup changeset of 2026-09-27. Composer: two documents in addition. clef-lang-spec and arxiv-papers: document changes older than the present work. |
| clef suite, working tree | 1,759 cases, 1,425 passed, 334 failed. The 334 names equal the list of Appendix B. |
| Alex suite | 219 of 219 pass. |
| Composer `tests/Alex.Tests` | 290 of 300 pass. The 10 failed tests are the 10 listed under [Suites](#suites). |
| Composer build | 0 errors. |
| Samples | `01_HelloWorldDirect` compiles and runs. `04a_ProgramClosures` fails to compile with 5 errors CCS8403. `04c_DefaultDemand` and the reduced program of `04a` pass the compiler service, both solver stages and Alex, and the artifact stage reports an error for each. The other 48 samples were last compiled at clef `157a4bd`: 0 of them compiled. |
| Defect of step A | Present at the head. A class of programs that compiled at `157a4bd` fails to compile at `3f36e40`. |
| Owner decisions pending | Six, under [Decisions for the owner](#decisions-for-the-owner). |

## Repositories and working trees

Source: verified with `git log -1`, `git status --short`, `git diff --stat` and `stat`.

| Repository | Head | Date of head | Uncommitted |
| --- | --- | --- | --- |
| clef | `3f36e40` fix(ccs): string borrow origins and array extents range over demanded calls only | 2026-09-27 22:58 | 7 modified files and 1 new file, modified between 2026-09-28 00:00 and 00:15: the step A2a changeset. |
| Alex | `9d3e87b` continued retooling after extraction from Composer | 2026-09-27 19:03 | 18 modified files and 1 new file: the cleanup changeset. |
| Composer | `a17795b` retooling after Alex and PSG extraction | 2026-09-27 19:02 | `src/Core/WitnessArtifacts.fs` and `src/BackEnd/LLVM/RequirementRealization.fs`, of the cleanup changeset. `docs/C_F_Independent_Assessment_2026-09-26.md`, modified by another agent at 2026-09-27 19:20 and part of no changeset of this work. This document. |
| Fidelity.PSG | `5476a6e` continued retooling after extraction from Composer | 2026-09-27 19:03 | None |
| Fidelity.Platform | `d7cc3b7` Declare kernel transports and explicit console byte bounds | 2026-09-27 08:47 | None |
| BAREWire | `61b0bf7` Validate declared writable storage against complete native artifact regions | 2026-09-26 15:54 | None |
| clef-lang-spec | `0ad783d` Align capture, coverage diagnostics and lifetime contracts | 2026-09-26 18:35 | 17 modified files under `spec/`, 181 lines added and 135 removed, modified on 2026-09-26 between 19:17 and 19:20. The changes are in content, not whitespace. They predate the present work and were not reviewed for this document. |
| arxiv-papers | `daba9c6` Establish conditional conflict coloring certificates and exhaustive reference checks | 2026-09-26 15:49 | 10 modified files, 1,746 lines added and 1,711 removed, and 10 untracked paths under `research/`, modified between 2026-09-02 and 2026-09-26. The changes are in content. They predate the present work and were not reviewed for this document. |
| ship-of-theseus | `354a0f9` | 2026-09-04 08:12 | 21 files under `HelloProof`, modified before the present work: `EXTRACTION.md`, `sample/HelloWorld.fidproj`, the tracked intermediates under `sample/targets`, `targets/ledger.json`, `targets/artifact_checks.smt2`, `targets/rocq/.MemoryMap.aux`. No file was changed by the present work. |

The pointers of this document into `clef-lang-spec/spec/program-hypergraph.md` and `arxiv-papers/decidable-by-construction.md` refer to the working-tree text of those files. The working tree of `program-hypergraph.md` differs from its head in one note, line 64.

## Changesets in the working trees

### clef: step A2a

Source: verified with `git diff` and `cmp`. Gates recorded, with the TRX counters verified.

Proposed commit line: `refactor(ccs): one FormalDemand ingredient for borrow origins and array extents`

| File | What the thing is | What changed |
| --- | --- | --- |
| `src/Compiler/Baker/Ingredients/FormalDemand.fs`, new | Baker Ingredient | For a closed formal it returns the demanded inputs and the omitted inputs as two lists of call, ordinal and actual, ordered by call and then by ordinal, with the `OrdinaryUnusedActual` relations of the omissions. |
| `src/Compiler/Baker/Recipes/StringComparisonRecipes.fs`, `stringOrigin` | Origin enumeration of a string borrow | Reads the Ingredient. Its own walk over `CallableIngress` and `OrdinaryDemand.omittedCalls` is removed. |
| `src/Compiler/Baker/Ingredients/ArrayShapes.fs`, `reader` | Extent reader of arrays | Reads the Ingredient. Its own walk is removed. |
| `src/Compiler/PSGSaturation/SemanticGraph/OrdinaryDemand.fs` | Resident rows of ordinary demand | `omittedCalls` is replaced by `deferrals`, which returns the omission relations of each deferred node. |
| `src/Compiler/NativeTypedTree/NativeService.fs`, before line 1124 | Pass order | The recomputation `OrdinaryDemand.normalize` before `StringBorrows.normalize`, added by step A, is removed. The review of step A found no observed effect of it. |
| `src/Compiler/Clef.Compiler.Service.fsproj` | Compile order | `FormalDemand.fs` added after `OrdinaryDemand.fs`. |
| `tests/Clef.Compiler.Service.Tests/IntrinsicWriteCases.fs` | Tests | Two tests: a binding written by a demanded call and inside an omitted actual is a borrow origin with its pool entry, and the Ingredient returns the two lists apart and in order. The helpers `admittedResult` and `admittedSource` are renamed `graphAndProjection` and `graphAndProjectionOfSource`. The helper `admitted`, present at `157a4bd`, keeps its name. |
| `tests/Clef.Compiler.Service.Tests/NumericOperationCases.fs` | Test | "Nested string comparisons compile with no error". It fails when the recomputation at `src/Compiler/Nanopass/StringComparisons.fs` line 19 is removed (recorded: 1 of 1 failed). |

| Gate | Result | Time |
| --- | --- | --- |
| `dotnet build Composer/src/Composer.fsproj` | 0 errors, 3 warnings | 00:15 |
| clef classes `IntrinsicWriteCases`, `BoundaryEmissionCases`, `OrdinaryDemandCases` | 85 of 85 | 00:17 |
| clef suite | 1,759 cases, 1,425 passed, 334 failed. The failed names equal those of `3f36e40` and of Appendix B (verified by comparing the lists). | 00:18 |
| Alex suite | 219 of 219. Alex references `Fidelity.PSG`, XParsec and FSharp.Core only. | 00:09 |
| Composer `tests/Alex.Tests` | 300 cases, 290 passed, 10 failed, the same names. Measured before the last edit of `FormalDemand.fs` at 00:15 and not run after it. | 00:10 |
| Borrow rows | Equal byte for byte before and after the changeset for `01_HelloWorldDirect`, `04a_ProgramClosures`, `04c_DefaultDemand` and the probe programs (verified with `cmp`). | 00:19 |
| Samples | `01_HelloWorldDirect` compiles and prints `Hello, World!`. `04a` reports its 5 errors CCS8403. `04c` reports its artifact stage error. | 00:17 |

Not in this changeset, by its brief (`briefs/step-A2a-review-corrections.md`): the factory program of the review as a test, its control, and one test for each pass that moves an invocation. They belong to the change that follows owner decision 1.

### Alex and Composer: cleanup changeset of 2026-09-27

Source: verified with `git diff` in the text of 2026-09-27, and the file lists verified again on 2026-09-28.

Proposed commit lines:

- Alex: `refactor(alex): spell operations one to one, return region errors, read published rows in place of type, width and structure inspection`
- Composer: `fix(backend): match scf.for with its induction value`

| Change | Files | What changed |
| --- | --- | --- |
| One operation for one reinterpret cast | Alex `src/Alex/Dialects/Core/Serialize.fs`, `memrefOpToString` | One `MemRefOp.ReinterpretCast` value is written as one `memref.reinterpret_cast`. Before, it was written as an `arith.constant` and a `memref.view`. |
| Field access through a cast | Alex `src/Alex/Elements/MLIRAtomics.fs`, `pTypedExtract`, `pTypedInsert`, new `pSameElementAtBase` | A field of another element type or at a nonzero offset is an error. Such a field is read and written through `pTypedExtractView` and `pTypedInsertView`. |
| Tag of a match | Alex `src/Alex/Patterns/ControlFlowPatterns.fs`, `pBuildMultipleMatchElimination` | The tag is read through the cast only from a byte buffer. Any other form reaches the error branch. `Alex/docs/04_Debt.md` does not record this change. |
| Induction value of `scf.for` | Alex `Dialects/Core/Types.fs`, `Dialects/Core/Serialize.fs`, `Elements/SCFElements.fs`, `Patterns/ControlFlowPatterns.fs`, `Traversal/StaticStorageValidation.fs`, `Traversal/TransferTypes.fs`. Composer `src/Core/WitnessArtifacts.fs`, `src/BackEnd/LLVM/RequirementRealization.fs` | `SCFOp.For` declares its induction value as a named field. Before, the serializer shifted each operand by one position. No witness emits `scf.for` yet. |
| Tracing removed | Alex `Traversal/NanopassArchitecture.fs`, `Witnesses/ControlFlowWitness.fs`, `Witnesses/LambdaWitness.fs` | The 13 lines that read the environment or call `printfn` are removed. |
| Branch regions return errors | Alex `Witnesses/ControlFlowWitness.fs`, `Witnesses/MatchWitness.fs`, new `collectRegions` in `Traversal/NanopassArchitecture.fs` | A region that is absent from the graph or is not a declared child is an error, and the witness emits nothing. Test in `tests/Alex.Tests/Tests/ControlFlowOccurrenceTests.fs`. |
| Structure search removed | Alex `ControlFlowWitness.fs`, `MatchWitness.fs`, `Witnesses/BindingWitness.fs` | Five uses of `findLastValueNode` are removed. One use remains, in `Witnesses/LambdaWitness.fs` line 228. |
| Type inspection replaced by published rows | Alex `Patterns/EagerPatterns.fs`, `Patterns/EnvironmentPatterns.fs` | The Patterns read `Emission.Callable.ValueShapes` and `Emission.Callable.UnitNodes`. A missing value shape is an error. |
| Register write | Alex `Patterns/MmioPatterns.fs`, `pMmioIntrinsic` | The value is adapted by the published meet (`pSettledAdaptTo`), not by a width comparison. Two tests in the new `tests/Alex.Tests/Tests/MmioPatternTests.fs`. |
| Unused statistics | Alex `Traversal/CoverageValidation.fs` | `CoverageStats`, `calculateStats` and `formatStats` are deleted. |
| Debt register | Alex `docs/04_Debt.md` | Sections "Owed by Alex", "Owed by the contract" and "Retired" updated. |

Gates on 2026-09-27 between 22:07 and 22:27, with clef at `157a4bd` (recorded in the text of 2026-09-27): Alex 219 of 219, Composer `tests/Alex.Tests` 290 of 300 with the same 10 failed tests as before the changeset, Composer build 0 errors, `01_HelloWorldDirect` compiles and runs. The same counts were recorded with clef at `3f36e40` (22:54 and 22:55) and with the clef working tree (00:09 and 00:10).

## Commit `3f36e40` of clef, step A, and the defect its review found

Source: recorded. Step A logs of 2026-09-27 22:34 to 22:55, review runs of 23:05 to 23:24, probe outputs under `step-A-review/probe` and `step-A2/probe`. Anchors checked in the source.

Step A made `stringOrigin` (`src/Compiler/Baker/Recipes/StringComparisonRecipes.fs`) and `ArrayShapes.reader` exclude a call inside an omitted actual from the calls that reach a formal. The omission relations were added to the participants of the borrow rows. Two recomputations of the demand rows were added: one before `StringBorrows.normalize` in `NativeService.fs`, removed again by step A2a, and one after each comparison rewrite in `src/Compiler/Nanopass/StringComparisons.fs` line 19.

Gates of step A: Composer build 0 errors. clef suite 1,756 cases, 1,422 passed, 334 failed, no newly failed name. Alex 219 of 219. Composer `tests/Alex.Tests` 290 of 300 with the same names. `01_HelloWorldDirect` compiles and runs.

| Sample | At `157a4bd` | At `3f36e40` |
| --- | --- | --- |
| `04c_DefaultDemand` | 2 errors CCS8403 at `Console.clef` line 27, produced at `BoundaryRecipes.fs` lines 280 and 389 | No error from the compiler service. The artifact stage reports an error (under [Samples](#samples)). |
| `04a_ProgramClosures` | The same 2 errors | 5 errors CCS8403 (under [Samples](#samples)) |

The review (Opus reviewer, 2026-09-27 23:20) accepted step A with corrections (study). It found the exclusion of never-demanded calls sound: no case was found where an excluded call executes. It found the recomputation at `StringComparisons.fs` line 19 needed and without a test, and the recomputation before `StringBorrows` without observed effect. Step A2a made these corrections.

The defect the review found. The program is the review probe `step-A-review/probe/factory.fsx.template`, compiled with the platform fixture of `IntrinsicWriteCases.fs` and a writable `data` space:

```
module WriteFixture
let write (s: string) =
    let _ = Sys.write 1 s.Bytes s.Length
    ()
let make (offset: int) (unused: int) =
    fun (value: int) -> value + offset
let msg = "hello"
let first = make 3 (write msg; 0)
[<EntryPoint>]
let main _ =
    write msg
    if first 1 = 4 then 0 else 1
```

| Revision | Result |
| --- | --- |
| `157a4bd` | 0 errors |
| `3f36e40` | 3 errors CCS8403: "The complete string view, descriptor extent, actual/formal or intrinsic ABI evidence changed after source range settlement." (`BoundaryRecipes.fs` line 313), "The complete byte-origin/formal/actual or intrinsic ABI premises changed after source numeric settlement." (line 259), "A string.Bytes borrow requires complete intrinsic write-use or local guarded comparison lifetime proofs." (line 389) |
| `3f36e40`, the same program with a callee that returns no closure | 0 errors |
| Working tree | The program was not compiled on the working tree. The borrow rows are equal byte for byte to those of `3f36e40`, and `04a` reports the same errors by the same mechanism. |

Cause, from the recorded graphs of the probe at `3f36e40` (`step-A2/probe/mechanism-baseline.out`):

1. `stringOrigin` adds the call site of the omission to the participants of the borrow rows (`StringComparisonRecipes.fs` lines 51 to 54 at `3f36e40`). `StringBorrows.normalize` writes the rows at `NativeService.fs` line 1127 (`3f36e40`), line 1124 in the working tree.
2. `EnvironmentFactoryResults.prepare`, at `NativeService.fs` line 1222 (`3f36e40`) and line 1219 in the working tree, gives the identity of the call site to a `Sequential` and moves the call to a new node (`src/Compiler/Nanopass/EnvironmentFactoryResults.fs` line 171). In the probe, node 150 becomes `Sequential [214; 216]`, and the demand relation is then at site 216. In `04a`, node 5678 becomes `Sequential [6030; 6032]`, and the relation is at site 6032 with ordinal 2.
3. The late comparison in `BoundaryRecipes.fs` lines 251 to 259 (`currentEvidence`) runs the plan again, finds participant 216 where the resident rows name 150, and returns the error. The comparison is correct. No pass preserved the rows.

## Step A2: two stops

Source: briefs `briefs/step-A2-implementer.md` (2026-09-27 23:27) and `briefs/step-A2-revision-1.md` (23:41). Probes recorded under `step-A2/probe`. Anchors checked in the source.

Step A2 was to create the facts over several calls after the last pass that replaces structure on a participant of the borrow relation. It ended twice at a stop condition of its brief. No source change of step A2 is in the working tree. The working tree contains step A2a only.

| Stop | Time | Fact about the code | Anchors |
| --- | --- | --- | --- |
| 1 | 2026-09-27 23:38 | Range analysis reads the origins of the borrow rows before the first pass that moves an invocation. The incidence of the relation cannot be created after those passes unless range analysis runs again. | `RangeAnalysis.run` at `NativeService.fs` line 1141 (`3f36e40`) and 1138 (working tree). `EnvironmentFactoryResults.prepare` at line 1222 (`3f36e40`) and 1219 (working tree). |
| 2 | Before 2026-09-27 23:51, by the times of its probes (23:46) and of the brief of step A2a that answers it (23:51). The memory note `vertical-slices-with-reuse-dividend.md` records 2026-09-28 00:05. | The borrow rows store their participants as one untyped set, and again in `Sources`. A participant that must follow a moved invocation cannot be selected by a declared field or role. | `Participants: Set<NodeId>` in `BoundaryImport`, `BoundaryByteView`, `BoundaryStringExtent` and `IntrinsicWriteImport`: clef `src/Compiler/PSGSaturation/SemanticGraph/Types.fs` lines 700 to 748, Fidelity.PSG `src/Fidelity.PSG/Settled.fs` lines 94 to 143. |

Further facts established at stop 2:

- Two probe programs with the same row form need different results (recorded, `roles2-baseline.out`). In the probe "invocation role only", the resident rows name node 150 and the recomputed rows name node 216: the old identity must be replaced. In the probe "both roles", both name node 153 and the recomputed rows also name node 220: the old identity must be kept and the new one added.
- The demand rows follow a moved invocation by recomputation: `OrdinaryDemand.normalize` at `NativeService.fs` line 1248 (`3f36e40`) and 1245 (working tree). This is the implementer's recorded answer. The anchor was checked.
- Three passes move an invocation and give its old identity to a `Sequential`, each in its own code: `EnvironmentFactoryResults.fs` line 171, `LazyFactoryResults.fs` line 146, `SequenceFactoryResults.fs` line 426 (checked). `SequenceRuntime.normalizePrepared` moves none (recorded).

The design statements that bear on the stops are listed under owner decision 1. How a resident relation follows a moved invocation is that decision. Step A2a (brief `briefs/step-A2a-review-corrections.md`) made only the corrections of the review that do not depend on it.

## Components

Source: document (the text of 2026-09-27), each file confirmed to exist then.

| Component | Repository | Role | References | Build check |
| --- | --- | --- | --- | --- |
| Clef Compiler Service with Baker | `clef` | Parses and checks source. Elaborates and saturates the Program Semantic Graph (PSG). Produces one revision. | `Fidelity.PSG`, BAREWire | Rules in `clef/AGENTS.md` |
| Published contract | `Fidelity.PSG` | Declares the types of a revision and its structural rules. | BAREWire | `build/Contract.targets`: PSG001, PSG002, PSG003 |
| Alex | `Alex` | Reads a revision and emits MLIR operations. | `Fidelity.PSG`, XParsec, FSharp.Core | `build/Boundary.targets`: ALEX001, ALEX002, ALEX003 |
| Composer | `Composer` | Host. Passes the revision to Alex, runs the solver, contains the backends and the sinks for intermediate files. | All of the above | `build/WitnessArchitecture.targets`: ARCH001, ARCH002 |

| Stage of one compilation | Location in the code |
| --- | --- |
| Project read and compiler service called | `Composer/src/Core/CompilationOrchestrator.fs` |
| Source checked, graph elaborated and saturated, source settlement errors reported | `clef/src/Compiler` |
| Source obligations sent to the solver | `Composer/src/Core/ProofDispatch.fs`, `dischargeSource` |
| One revision produced | `clef/src/Compiler/PSGSaturation/Publication/RevisionPublication.fs`, `publish` |
| Revision passed to Alex | `Composer/src/Core/Witnessing.fs` |
| Revision validated with `Fidelity.PSG.Integrity.check`, operations and their records emitted | `Alex/src/Alex/Generation.fs`, `generate` |
| Catalog built, MLIR obligations sent to the solver | `Composer/src/Core/WitnessArtifacts.fs`, `ProofDispatch.fs` |
| Backend entry validated, target artifact produced | `Composer/src/Core/Types/Pipeline.fs`, `WitnessedInput.validate`, and `Composer/src/BackEnd/LLVM/ArtifactProof.fs` |
| Intermediate files written, one sink each | `Composer/src/Core/IntermediateSinks.fs` |

The rule of the components is in `clef/AGENTS.md`. The triage of an error against Alex, Baker and the contract is in memory note `error-triage-three-owners.md` and `Composer/docs/Nanopass_Incremental_Contract_Direction.md` section 8.

## Verification

### Suites

Source: recorded, with the TRX counters verified.

| Suite | Tree | Time | Cases | Passed | Failed |
| --- | --- | --- | --- | --- | --- |
| `Fidelity.PSG/tests/Fidelity.PSG.Tests` | heads, cleanup changeset | 2026-09-27 22:08 | 53 | 53 | 0 |
| `Alex/tests/Alex.Tests` | Alex working tree | 2026-09-28 00:09 | 219 | 219 | 0 |
| `Composer/tests/Alex.Tests` | clef working tree before its last edit at 00:15 | 2026-09-28 00:10 | 300 | 290 | 10 |
| `clef/tests/Clef.Compiler.Service.Tests` | clef working tree | 2026-09-28 00:18 | 1,759 | 1,425 | 334 |
| the same | `3f36e40` | 2026-09-27 23:31 | 1,756 | 1,422 | 334 |
| the same | `157a4bd` | 2026-09-27 22:20 | 1,753 | 1,419 | 334 |

The 334 failed names are the same in the three clef runs (verified). The 6 cases added since `157a4bd` pass. The owner's baseline after the cleanup of 2026-09-26 was 300 failures of 1,605 cases. The 334 names are in [Appendix B](#appendix-b-failed-tests-of-the-clef-suite). Their classification by error text is not started.

`dotnet build Composer/src/Composer.fsproj`: 0 errors and 3 warnings at 00:15 (recorded). The warnings recorded on 2026-09-27 are a package advisory (NU1902, `Microsoft.Build.Tasks.Git` 8.0.0) and an empty source link, both in `Fidelity.Data`.

The 10 failed tests of `Composer/tests/Alex.Tests` are the same in every run since before the cleanup changeset:

| Test | Cases | Error |
| --- | --- | --- |
| `ProgramSequencePatternTests`, "program binding forwards the actual witnessed pair without allocation or replay" | 1 | `CCS8403` from the compiler service for the program with a sequence |
| `ProgramSequencePatternTests`, "program references read exact template code and allocation without replaying formation" | 1 | `CCS8403`, the same |
| `ProgramSequencePatternTests`, "program sequence references refuse changed authority or occurrence without emitting operations", defects `foreign-focus`, `foreign-graph`, `startup`, `storage` | 4 | `CCS8403`, the same |
| `SequenceBoundaryTests`, "checked delegation retains origin and ownership without authorizing frame-less witnessing" | 1 | `CCS8403`, the same |
| `SequenceBoundaryTests`, "checked guarded loop retains evaluation facts without authorizing frame-less witnessing" | 1 | `CCS8403`, the same |
| `StringBoundaryTests`, "actual string conversions retain independent snapshot storage before subsequent mutation", direction `toBytes` | 1 | "Published adaptation disagrees with its exact source numeric meet." |
| `StringComparisonWitnessTests`, "actual registry witnesses source string extents through callable forms", form `alias` | 1 | `AX4001` at node 106: the witness result has carrier `TInt (IntWidth 64)`, the numeric publication requires `TInt (IntWidth 8)` |

### Samples

Source: recorded. Stage counts and MLIR operations verified with `grep` in the recorded intermediates.

The last run of the entire manifest was at clef `157a4bd`, on 2026-09-27 from 22:10 to 22:18, with `dotnet fsi Runner.fsx -- --jobs 8 --timeout 360 --results <directory>` in `Composer/tests/regression`. 1 of 51 samples compiled and ran: `01_HelloWorldDirect`. 50 failed to compile before Alex was called. The run changed no file of Composer. Since then only `01`, `04a` and `04c` were compiled: at `3f36e40` (22:55), on the working tree (00:16 to 00:17, and 01:01 by the study of step B), and the reduced program of `04a` on the working tree (00:36).

| Program | Tree and time | Compiler service | Source solver stage | Alex | MLIR solver stage | Artifact stage | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `01_HelloWorldDirect` | working tree, 01:01 | 0 errors | 37 of 37 `unsat` | MLIR emitted | 37 of 37 `unsat` | receipt written | prints `Hello, World!`, exit code 0 |
| `04a_ProgramClosures` | working tree, 01:01 | 5 errors | not run | not called | not run | not run | none |
| `04c_DefaultDemand` | working tree, 01:01 | 0 errors | 225 of 225 `unsat` | MLIR emitted | 225 of 225 `unsat` | error | none |
| Reduced program of `04a` | working tree, 00:36 | 0 errors | 124 of 124 `unsat` | MLIR emitted | 124 of 124 `unsat` | error | none |

| Program | Stage of the first error | Error text | Produced at |
| --- | --- | --- | --- |
| `04a_ProgramClosures` | Compiler service, source settlement | 5 errors CCS8403. Each text begins "Source settlement is required before witnessing: BoundaryEmission:". At `Console.clef` lines 27 and 34 it continues "The complete byte-origin/formal/actual or intrinsic ABI premises changed after source numeric settlement." At the same two lines it continues "A string.Bytes borrow requires complete intrinsic write-use or local guarded comparison lifetime proofs." At `src/Hardware/Descriptors.fs` line 3, the path as the compiler prints it, it continues "The complete string view, descriptor extent, actual/formal or intrinsic ABI evidence changed after source range settlement." | `clef/src/Compiler/Baker/Recipes/BoundaryRecipes.fs` lines 259, 389 and 313 |
| `04c_DefaultDemand` | Artifact stage | "Native artifact publication refused: Artifact claim admission: Unsupported required artifact typed memory operation: View" | `Composer/src/BackEnd/LLVM/ArtifactProof.fs` line 198 |
| Reduced program of `04a` | Artifact stage | "Native artifact publication refused: Artifact claim admission: Unsupported artifact family: writable program storage" | `ArtifactProof.fs` line 62 |

The reduced program of `04a` is `04a` without the omitted actual that writes a literal (verified, `vertical/results/verify-04a-evidence/04a_ProgramClosures/ProgramClosures.clef`):

```
module ProgramClosures
[<Measure>] type m
let make (offset: int<m>) =
    Console.writeln "formed"
    fun (value: int<m>) -> value + offset
let first = make 3<m>
let second = make 4<m>
let alias = first
let unused = make 99<m>
[<EntryPoint>]
let main _ =
    Console.writeln "start"
    if first 1<m> = 4<m> then Console.writeln "first" else Console.writeln "FAIL first"
    if second 2<m> = 6<m> then Console.writeln "second" else Console.writeln "FAIL second"
    if alias 3<m> = 6<m> then Console.writeln "alias" else Console.writeln "FAIL alias"
    if first 5<m> = 8<m> then Console.writeln "shared" else Console.writeln "FAIL shared"
    0
```

Its MLIR has 15 operations of writable program storage (verified): 3 `memref.global` of 1 byte, uninitialized (`__clef_static_value_6015`, `6019`, `6023`), 8 `memref.get_global` of them, 2 `memref.view` of 1 byte, 1 `memref.load` and 1 `memref.store`. No executable was linked.

Facts of `04c` from its study of 2026-09-27 23:44 by five read-only Opus agents (study, not re-checked):

- The MLIR has 83 memref operations. The pool and the write extents account for 71. The other 12 have no entry in `ArtifactProof.prepare`: 5 of the closure environment (allocation, 2 views, store, load) and 7 of the local mutable cell `current` (allocation, 3 stores, 3 loads).
- When those have entries, the obligation `closure_5775_environment` (`ContinuationLayout`) is an error at `ArtifactProof.fs` lines 235 to 238.
- The witnessed MLIR evaluates bindings and one demanded actual eagerly. A run would print "FAIL unused binding", swap three pairs of lines and print both "FAIL cell" lines.
- The published graph has 9 `Demand` relations, for formals, actuals and eager frontiers. None names a binding. `OrdinaryDemand.analyze` covers formals and actuals only.

Facts of `04a` from its census of 2026-09-28 00:04, `vertical/results/census-04a.md` (study, anchors verified by the census reader):

- One never-demanded actual contains a write: source line 9, node 5677, marked correctly by the graph. The literal "FAIL unused argument", node 5674, is reachable, has no storage proof and has no pool entry.
- There is no deferred binding and no mutable cell. The module bindings are evaluated at startup in order, published as the `Program*` relations.
- One storage family is new: the environment that `make` returns, three environments of 1 byte in the writable `data` space for the life of the program, allocated by the caller. The artifact stage has no entry for it.
- 120 obligations at `3f36e40`. None states that the backing allocation covers every use, that the program storage fits its declared space, or that each allocation resides in `data`. CCS computes the reservation (`ProgramStorage.fs` line 122) and creates no obligation for it. The allocations have no `Resides` edge.

Earlier results of the samples:

| State | Compiled | Ran correctly | Source |
| --- | --- | --- | --- |
| Composer `d30145e`, 2026-09-26 13:44 | 21 of 48 | 21 | `docs/evidence/2026-09-26-manifest-audit.json` at that commit |
| clef `fd4ee1b`, Composer `b4f6396`, 2026-09-26 17:15 | 27 of 51 | 26 | `C_F_Completion_Ledger.md` |
| After the cleanup, evening of 2026-09-26 | 0 of 51 | 0 | Owner's baseline |
| After the separation of Alex and the contract, 2026-09-27 13:51 | 1 of 51 | 1 | Harness |
| With the cleanup changeset, clef `157a4bd`, 2026-09-27 22:18 | 1 of 51 | 1 | Harness |
| clef `3f36e40` and the working tree, 01, 04a and 04c only | 1 of 3 | 1 | Recorded |

The samples that compiled on 2026-09-26 compiled with decisions made in Alex.

Error kinds of the run at `157a4bd`, by the number of samples that report each (a sample reports several). The owner of each repair is decided by the triage of the slice that reaches it.

| Error kind | Samples | Code | Reported by |
| --- | --- | --- | --- |
| Range of a value is not observable, or exceeds every declared representation | 39 | `CCS8011` (622 errors), `CCS8012` (4) | Range analysis |
| Settlement domain missing | 37 | `CCS8403` MemoryPublication and SpatialPublication, no source location | Publication checks |
| Numeric carrier unsettled | 36 | `CCS8403` NumericPublication | Numeric settlement |
| Borrow of string bytes unproved | 20 | `CCS8403` BoundaryEmission | `Baker/Recipes/BoundaryRecipes.fs`: 18 samples line 263, `04a` and `04c` line 280, all 20 line 389. At `3f36e40` `04c` reports none and `04a` reports lines 259, 313 and 389. |
| Real operation without contract | 15 | `CCS8403` NumericPublication | Numeric settlement of real operations |
| Dispatch selector without carrier | 14 | `CCS8403` NumericPublication | Numeric settlement of index transport |
| Callable convention unsettled | 11 | `CCS8403` | Callable settlement |
| Record field unsettled | 8 | `CCS8403` UnsettledField | Field settlement |
| Width-named type or suffixed literal in the source | 7 | `CCS8706`, `CCS8018`, `CCS8009` | The source check. The repair is in the sample source. |
| `Sys.readline` boundary unsettled | 4 | `CCS8403` BoundaryEmission | `BoundaryRecipes.fs` line 425 |
| Sequence protocol unsettled | 3 | `CCS8403` | Sequence settlement |
| Other | 3 | `16_SeqOperations`: continuation instance and frame layout not jointly established. `20_ArraySurface`: `CCS8711`. `08e_OptionFolds`: a placement error with no code. | Not triaged |

| Location of the located errors at `157a4bd` | Samples |
| --- | --- |
| Platform library only | 6: `02_HelloWorldSaturated`, `03_HelloWorldHalfCurried`, `04_HelloWorldFullCurried`, `04a_ProgramClosures`, `04c_DefaultDemand`, `07_BitsTest` |
| Platform library and the sample source | 20 |
| Sample source only | 23 |
| Error with no code and no location | 1: `08e_OptionFolds` |

| Platform file | Samples | Errors at `157a4bd` |
| --- | --- | --- |
| `Fidelity.Platform/Environments/Linux/x86_64/Console.clef` | 20 | 72: line 27 (the write of `s.Bytes` with `s.Length`, and the range of `s.Length`) and line 23 (`Sys.readline`) |
| `Fidelity.Platform/Environments/Linux/x86_64/Format.clef` | 19 | 1,575: ranges and carriers in the integer and float formatters |
| `Fidelity.Platform/Environments/Linux/x86_64/Parse.clef` | 1, `06_AddNumbersInteractive` | 58 |

The result of each sample is in [Appendix A](#appendix-a-samples).

### HelloProof

Source: recorded on 2026-09-27 at 22:11, with clef at `157a4bd`. Not run at `3f36e40` or on the working tree.

HelloProof (`ship-of-theseus/HelloProof`) is an oracle, not a design template. Its `run.sh` uses a Composer copy pinned on 2026-08-31 and rewrites tracked files, so it was not run. The stages were run by hand with the present compiler, outputs in a temporary directory.

| Stage | Result |
| --- | --- |
| Obligations generated | 51. The recorded ledger `HelloProof/targets/ledger.json` has 23. |
| Recorded obligation identities present | 23 of 23 |
| Design-time solver run | 51 of 51 `unsat` |
| Compile | Fails with three `CCS8403` errors: `Console.clef` line 27 twice (the borrow of `s.Bytes`) and line 23 (`Sys.readline`). These are the errors of `04_HelloWorldFullCurried` and `02_HelloWorldSaturated`. |
| Execution, `Prover.fsx`, MLIR export, ELF cross-check, Rocq | Not run. The compile produces no MLIR. |

The 28 obligations not in the ledger are: numeric carrier coverage 15, integer literal range 4, integer representation coverage 4, intrinsic write proof 4, continuation layout 1. The ledger's `layout_user_strings` has kind `memory-map-disjointness`, and the present compiler gives it kind `static-storage-layout`. The identities `intrinsic_write_4376_<ordinal>` and `closure_5674_environment` contain a node number from the process-wide counter of the compiler service.

### Drift gate

Source: verified. `clef/docs/fidelity/phg/drift-gate.sh` was run before and after this rewrite.

Both runs end with exit code 1 and the same five lines of retired vocabulary, none in this document: `Composer/src/BackEnd/CIRCT/HardwareRealization.fs` line 17, `clef-lang-spec/spec/error-handling.md` line 315, `Composer/samples/console/FidelityHelloWorld/11_Closures/Closures.fs` line 54, `Composer/tests/NullPollutionAudit.fsx` lines 5 and 100. The count of lines in scheduled code is 3,963 in both runs, as on 2026-09-27.

## Design authority for this work

| Subject | Document | Section |
| --- | --- | --- |
| The four tiers of proof | `arxiv-papers/decidable-by-construction.md` | 5.3, "The Graduated Verification Model" |
| Reusable laws, and the typed quotation as one form of a law | `arxiv-papers/decidable-by-construction.md` | 5.3.1 |
| Certificates and their reconstruction in another system | `arxiv-papers/decidable-by-construction.md` | 5.3.3 |
| Evidence as a derivation | `Composer/docs/Proof_Composition_Architecture.md` | "Evidence is a derivation, never a new axiom" (line 49) |
| Node coeffect and joint relation, roles, order and multiplicity, saturation, emission transport | `clef-lang-spec/spec/program-hypergraph.md` | Introduction, sections 1, 3, 5 and 7 |
| Discharge of obligation residence and platform residence | `clef-lang-spec/spec/program-hypergraph.md` | 6, rows "Obligation residence" and "Platform residence" (lines 129 and 130) |
| Preservation of a property through lowering | `clef-lang-spec/spec/conformance.md` | 6 (line 65) and 6.1 |
| Integrity of a closure through lowering, program-lifetime storage | `clef-lang-spec/spec/closure-representation.md` | 3.3 (lines 113 to 118) and 11, paragraph 3 (line 298) |
| Startup evaluation of module bindings | `clef-lang-spec/spec/program-structure-and-execution.md` | Lines 171 to 212 |
| Default demand | `clef-lang-spec/spec/expressions.md` | Lines 2862 to 2885 |
| Obligations as graph citizens | `Composer/docs/Obligation_Residency_Design.md` | 3 |
| Ingredients, recipes, fan-out and fold-in, reusable graph protocols | `clef/docs/fidelity/Baker_Saturation_Architecture.md` | 2, 2.2 and 3 (line 223) |
| The witness boundary | `Composer/docs/Thin_Middle_End_Design.md`, `Composer/docs/Alex_Architecture_Overview.md`, `clef-lang-spec/spec/backend-lowering-architecture.md` | Entire documents |
| The borrow through a formal, joint storage proof | `Composer/docs/Closure_Settlement_Contract.md` | Table of joint relationships, row "Input borrow", and lines 108 to 110 |
| Proof conditions of a closure | `Composer/docs/PRDs/C-01-Closures.md` | 14.4, lines 360 to 364 |
| Placement discipline and certificate routes | `Composer/docs/Lattice_Integration.md` | Lines 170 to 174 and 190 |
| The incremental build | `Composer/docs/Nanopass_Incremental_Contract_Direction.md` | 2.2, 2.5, 2.6 and 8 |
| Two classes of proof, and the owner's statements on them | Memory note `obligations-born-with-their-structure.md` | Entire note |

## First vertical slice: the string borrow in `Console.write`

The slice is the call `Sys.write STDOUT s.Bytes s.Length` in `Fidelity.Platform/Environments/Linux/x86_64/Console.clef` line 27, inside `Console.write (s: string)`. Every sample that writes a string reaches it.

### Errors of the slice by revision

Source: recorded.

| Program | At `157a4bd` | At `3f36e40` and on the working tree |
| --- | --- | --- |
| `04a_ProgramClosures` | 2 errors CCS8403 at line 27: "A string borrow origin has no unique program-resident immutable storage entry." (`BoundaryRecipes.fs` line 280) and the text of line 389 | 5 errors CCS8403 (under [Samples](#samples)) |
| `04c_DefaultDemand` | The same 2 errors | None |
| `02_HelloWorldSaturated`, `03_HelloWorldHalfCurried`, `04_HelloWorldFullCurried`, HelloProof | 3 errors CCS8403: line 263 and line 389 at `Console.clef` line 27, and line 425 at `Console.clef` line 23 | Not compiled |

At `157a4bd` the cause in `04a` and `04c` was two rules of demand for one population: `stringOrigin` counted a literal inside a never-demanded actual as an origin, and the static string pool (`src/Compiler/PSGSaturation/SemanticGraph/StaticStringLayout.fs` line 18) excludes it. Step A removed the disagreement. `02_HelloWorldSaturated` has a different cause (study): the actual of `s` is a constructed string, so `stringOrigin` returns no origin, and `Sys.readline` has no recipe.

### How proofs are created and decided today

Source: verified for the counts of `01`. Anchors marked "checked" were read in the source for this document. The rest is from the census of the step B brief (`briefs/step-B-brief.md` section 1, 2026-09-28 01:21) and from its two verifiers (`vertical/results/verify-step-B-evidence/verdict.md`, 01:40, and `vertical/results/verify-step-B-architecture.md`, 01:42). The evidence verifier found every anchor of the census correct and named the omissions added below (study).

- No proof is created when the graph is built. `src/Compiler/PSGSaturation/SemanticGraph/NodeBuilder.fs` has one store, for nodes (line 31), and its two build members set `Edges = []` (lines 151 and 167). `NativeService.fs` line 989 sets `Edges = specialization.Derivations` (checked on 2026-09-27).
- Every obligation node is built by `obligationNode` (`src/Compiler/Baker/Ingredients/Obligations.fs` lines 85 to 99) with a `Constrains` edge.
- The node-level obligations are created after saturation, at these points of the working tree: `ObligationElaboration.elaborate` at `NativeService.fs` line 1111, `ObligationElaboration.elaborateSettled` at lines 1170 and 1171, `NumericSettlement.normalize` at line 1338, `BoundarySettlement.normalize` at line 1341 (checked). The spanning families are created inside `RangeAnalysis.run` (line 1138), memory settlement (line 1339) and spatial settlement (line 1340).
- In `01_HelloWorldDirect`, `01_psg0.json` has 5,674 nodes, 4 edges and 0 obligation nodes. `05_psg2.json` has 5,797 nodes, 146 edges and 37 obligation nodes in eight kinds: storage reservation 3, view containment 3, terminator sentinel 3, integer literal range 3, integer representation coverage 3, numeric carrier coverage 13, intrinsic write proof 8, static storage layout 1. Measured at `157a4bd` and again on the working tree.
- Creation depends on demand. `ObligationElaboration.fs` line 49 creates the storage, view and sentinel proofs of a literal only if it is reachable and not deferred by demand (checked). The same condition is at lines 74, 284, 330 and 355 and at `NumericCarrierRecipes.fs` lines 76, 77, 160 and 161. The pool reads the same condition (`StaticStringLayout.fs` line 18, checked).
- In `04a` node 5674 and in `04c` node 5711, the literal "FAIL unused argument", are reachable and have no storage proof and no pool entry. The deferred integer literals of `04a` have range proofs and no coverage proof.
- Obligation nodes are created unreachable (`Obligations.fs` line 96, checked). The 37 obligation nodes of `05_psg2.json` of `01_HelloWorldDirect` are all marked unreachable (verified on 2026-09-27). `markUnreachable` (`Reachability.fs` lines 272 to 295) recomputes every mark from the declaration roots.
- The settlement passes delete every node they own, with its edges, before they fire again: `NumericSettlement.fs` lines 17 to 21 (checked), `BoundarySettlement.fs` lines 11 to 17, `MemorySettlement.fs` lines 12 to 16.
- The comment at `Types.fs` lines 221 and 222 states the invariant "every body is a proposition over literals" (checked).
- `numeric_carrier_4351` of `01` states the range [0, 13]. Node 4351 is `s.Length` in `Console.write`, and [0, 13] is the join over the two calls that reach the formal `s`. `intrinsic_write_4353_2` states the same range.
- Every solver verdict other than `unsat` is an error: `Composer/src/Core/ProofDispatch.fs` lines 117 to 123 (checked). `CompilationOrchestrator.fs` lines 253 to 262 return that error before Alex is called.
- `FoldIn.foldIn` builds the new nodes of a fold under the replacement map (`FoldIn.fs` lines 205 and 224 to 235), marks no reachability (lines 339 to 347) and resets the pool (line 323). It remaps `Sources` and `Target` of every current hyperedge through the replacement map, the `Constrains` edge of an obligation included (lines 326 to 335, checked), and not the node identities inside an `EdgeRole` payload (study of 2026-09-27). A proof created for a node that a later fold replaces then constrains the replacement.
- Obligation anchors are named by `slug`, the first three lowercase words of the text (`Obligations.fs` lines 62 to 67), and `uniquify` numbers collisions in fold order (lines 73 to 80) (checked).
- `ObligationInfo` in Fidelity.PSG (`src/Fidelity.PSG/Nodes.fs` lines 287 to 302) has no status or activity field (checked). `Proven: bool` is published in `NumericOperationProof`, `MemoryProof` and `SpatialProof` (`src/Fidelity.PSG/Edges.fs` lines 55, 169 and 211, checked). No reader of it was found in Alex or Composer (study).

Places where F# decides the outcome of a proof before an obligation exists, or creates the obligation only when an F# check passes:

| Location | What F# decides | Mark |
| --- | --- | --- |
| `src/Compiler/Baker/Recipes/BoundaryRecipes.fs` lines 263 to 285, `read` | Immutability of the borrow (the read-only use check), its residence (exactly one pool entry for each origin) and its lifetime (program residence of the pool). A failure is an error text, not a solver term. | checked |
| `BoundaryRecipes.fs` lines 320 to 331 | The four intrinsic write proofs are created only when every check of `read` succeeds. `Bytes.proofOutcome` at line 330 decides each outcome before any solver runs. | checked |
| `src/Compiler/Nanopass/ObligationElaboration.fs` lines 280 and 281, 295 to 297 | Integer literal range and representation coverage: error CCS8012 from an F# comparison | checked |
| `src/Compiler/Baker/Recipes/NumericCarrierRecipes.fs` lines 121 and 178 | Numeric carrier coverage is created only when the F# outcome is `Proven`. Numeric index coverage is checked in F#. | checked |
| `src/Compiler/Baker/Recipes/NumericOperationRecipes.fs` line 70 | Numeric operation proof: `Proven` is set at creation | checked |
| `NumericOperationRecipes.fs` line 138 | An operation whose proofs are not all `Proven` receives an error text | checked |
| `ObligationElaboration.fs` lines 343 to 345 | Real representation coverage: error CCS8012 from an F# comparison | checked |
| `ObligationElaboration.fs` lines 285 to 302 | Integer representation coverage is created only after F# declaration checks. CCS8204, CCS8206 and CCS8208 are reported without a proof. | study |
| `src/Compiler/Baker/Ingredients/Boundaries.fs` line 176, `BoundaryRecipes.fs` lines 474 and 475 | Boundary range coverage: the outcome is computed in F# and written into the `BoundaryProof` row (`Boundaries.fs` line 163) | study |
| `src/Compiler/Nanopass/ClosureEnvironmentSettlement.fs` lines 46 to 53, `programBacking` | Size and alignment of a program-lifetime environment against its space. `StaticLifetime` is set only when this succeeds. | checked |
| `src/Compiler/PSGSaturation/SemanticGraph/ProgramStorage.fs` lines 122 to 126 | A `Reservations` row exists only when `WritableStorage.reserve` returns `Ok`. No obligation is created for the reservation. | checked |
| `src/Compiler/PSGSaturation/SemanticGraph/ProgramStorageAuthority.fs` lines 68 to 75 | The program designation of a site requires exactly one candidate. The path is published as an unordered set without node kinds. | checked |
| `MemoryAccessRecipes.fs` lines 397 and 398, `ArrayMemoryRecipes.fs` lines 321 to 332, `HardwareModuleRecipes.fs` lines 224 to 237, `KernelModuleRecipes.fs` lines 141 to 197 | `Proven = true`, or `demand` or `require`, before creation | study |

The solver therefore receives no failing case from these families (the architecture verifier of the `04a` family brief, 2026-09-28 00:52, blocking finding).

### What the solver receives and produces

Source: verified on 2026-09-27 for the query text, the installed tools, the invocation and the certificates.

- The solver query of the borrow contains integer comparisons over constants only. In `01_HelloWorldDirect` the query of `intrinsic_write_4353_1` is `(and (and (<= 0 13) (= 13 13) (< 13 14)) (and (<= 0 0) (= 0 0) (< 0 1)))` in `QF_LIA`.
- cvc5 1.3.0 is installed (`/usr/bin/cvc5`). No Alethe checker is installed: `carcara`, `ethos`, `lfscc`, `veriT` and `z3` are not on the path.
- Composer calls cvc5 with `--lang=smt2 --tlimit=25000` (`Composer/src/Core/ProofDispatch.fs` line 134) and records for each obligation its anchor, its source and the verdict (line 126). It requests no proof.
- Rocq is used by the artifact stage: `ArtifactProof.fs` line 485 writes `MemoryMap.v`.

| Query | Command options | Exit | `unsat` | Proof steps | `hole` steps |
| --- | --- | --- | --- | --- | --- |
| `01_HelloWorldDirect`, 37 obligations | `--produce-proofs --proof-format=alethe` | 0 | 37 | 0, no proof printed | 0 |
| the same | `--produce-proofs --dump-proofs --proof-format=alethe` | 0 | 37 | 583 | 218 |
| the same | `--produce-proofs --dump-proofs --proof-format=alethe --proof-granularity=dsl-rewrite` | 0 | 37 | 634 | 0 |
| HelloProof, 51 obligations | `--incremental --dump-proofs --proof-format-mode=alethe` | 0 | 51 | 1,036 | 364 |
| the same | `--produce-proofs --dump-proofs --proof-format=alethe --proof-granularity=dsl-rewrite` | 0 | 51 | 1,136 | 12 |

The 12 `hole` steps that remain in the HelloProof query at `dsl-rewrite` granularity are in the four obligations that declare `Int` variables: `input_copy_bound_consolereadln`, `concat_comma_space`, `concat_dynamic` and `concat_bang`.

### Disagreements among the design documents

Source: document, located by the study `slice-v2:6bfb0b8f6bfc.json` and checked where a line is named.

| Subject | What the documents state |
| --- | --- |
| Residence of a constructed string and of the `Sys.readline` buffer | `Composer/docs/PRDs/F-02-ArenaAllocation.md` line 78: `memref.alloc`, "Allocate result (heap for now, arena later)". `F-03-PipeOperators.md` line 22 and `F-04-CurryingLambdas.md` line 48: `Console.readlnFrom &arena`, while the samples call `Console.readln()`. `clef-lang-spec/spec/special-attributes-and-types.md` lines 83 to 127: the buffer is lifted to the caller's frame by inline expansion. `Fidelity.Platform/Profiles/Linux_x86_64_Default/Description.clef` lines 18 to 29, `consoleReadln`: `Space = "arena"`, `Lifetime = Lifetime.Scope`. `Composer/docs/Obligation_Residency_Design.md` section 6: the residency work for `readln` is open. The owner decided the constructed string of `02` (heap). |
| Buffer of an intrinsic | `clef-lang-spec/spec/platform-bindings.md` line 375: "a scope-bounded stack array or program-lifetime static storage", and lines 34 to 55 type the buffer `array<byte, 'n, Stack>`. A heap-resident constructed string reaches `Sys.write` through `Console.write`. |
| `Sys.readline` | Not declared in the `Sys` module of `platform-bindings.md` (lines 34 to 55: `write`, `read`, `exit`). `Console.clef` line 23 calls it. |
| `Console.write` as `inline` | `platform-bindings.md` line 330 writes `let inline write`. `clef-lang-site/hugo/content/docs/design/structure-and-performance/getting-inline.md` states that `inline` on it is error CCS2001. The platform library defines a function. |

### Contract gaps and reader computations on the write path

Source: study `slice-v2:d9699f2a9a54.json`. The anchors marked "checked" were read in the source on 2026-09-27.

`01_HelloWorldDirect` transports a borrow with two literal origins: the view of node 4347 has `StaticOrigins = map [(NodeId 5656, 13); (NodeId 5659, 0)]` and the proof body `StringBorrowBound [(13, 13, 14); (0, 0, 1)]`. Alex represents a string formal as one block argument of type `memref<?xi8>` and reads no origin fact on this path.

| Gap in `Fidelity.PSG` | The search or recomputation that marks it |
| --- | --- |
| `StringBorrowBound of origins: (bigint * bigint * bigint) list` names no origin (`src/Fidelity.PSG/Nodes.fs` line 276, checked) | `BoundaryRecipes.fs` lines 279 to 285 and `ArtifactProof.fs` lines 174 to 179 rebuild the pairing by key order |
| No field links an origin to its `StaticStringEntry` (`Codata.fs` line 564, checked) | `Alex/src/Alex/Witnesses/LiteralWitness.fs` line 36 searches `pool.Entries` by node and content (checked) |
| `StaticOrigins: Map<NodeId, bigint>` has no demand qualifier (`Settled.fs` lines 117 and 125, checked) | The two rules of demand of `157a4bd` |
| No form for an origin that is not a literal | None. `BoundaryByteView` has only `StaticOrigins` and no lifetime or region row. |
| `ByScope` of the boundary projection does not list intrinsic write imports | `Alex/src/Alex/Patterns/PlatformPatterns.fs` line 51 filters `IntrinsicWriteImports` by scope (checked), and so do `Traversal/NanopassArchitecture.fs` and `Traversal/CoverageValidation.fs` |
| Two sources for the anchors of the pool global | `LiteralWitness.fs` lines 46 to 61 collect anchors from every entry, and `StaticStorageValidation.fs` compares them with the published row |

## Differences between the code and the design documents

Source: rows 1 to 5 from the text of 2026-09-27, still true at the working tree (anchors checked). Rows 6 to 12 found since, anchors checked unless marked.

| No. | Code location | What the code states or does | Design document and section |
| --- | --- | --- | --- |
| 1 | `clef/src/Compiler/PSGSaturation/SemanticGraph/Types.fs` lines 216 to 219 | Comment: "Obligations are minted at saturation by Baker, over the saturated graph" | `Composer/docs/Obligation_Residency_Design.md` section 3, "Elaboration": each recipe emits its obligation nodes with the structure it fans out |
| 2 | `clef/src/Compiler/NativeTypedTree/NativeService.fs` lines 1111, 1170, 1171, 1338 and 1341 (working tree) | Every obligation is created by one of four passes after saturation. `01_psg0.json` of `01_HelloWorldDirect` has 0 obligation nodes. | The same section |
| 3 | `clef/src/Compiler/PSGSaturation/SemanticGraph/BoundaryEmission.fs`, `project`, read at publication through `WitnessEmission.tryRead` (`Publication/RevisionPublication.fs` line 198) | Groups the calls and checks the four ordinals of each write proof when publication reads the projection. The header of `RevisionPublication.fs`, lines 10 to 13, records this as debt. | `clef/AGENTS.md`: "Publication copies rows that Baker wrote. A computation performed at publication is debt owed to a Baker recipe." |
| 4 | `clef/src/Compiler/Baker/Recipes/BoundaryRecipes.fs` lines 263 to 285 and 330 | Immutability, residence and lifetime of the borrow are F# checks. `Bytes.proofOutcome` decides each outcome before any solver runs. | `clef-lang-spec/spec/program-hypergraph.md` section 2, row "Participant roles and evidence", and section 4. `arxiv-papers/decidable-by-construction.md` 5.3.1. |
| 5 | `BoundaryRecipes.fs` lines 263 and 280 | Accepts only string literals as origins, each with exactly one program-resident immutable storage entry. The phrase "program-resident" occurs in no design document. | `Composer/docs/Closure_Settlement_Contract.md`, row "Input borrow" |
| 6 | clef `Types.fs` lines 700 to 748, Fidelity.PSG `Settled.fs` lines 94 to 143 | The borrow rows store participants as one untyped set, without roles, order or multiplicity. | `program-hypergraph.md` section 1 items 3 and 4, section 7 item 2: "A hyperedge SHALL retain the enumerated positions, roles, order, and multiplicity required by its interpretation." |
| 7 | `EnvironmentFactoryResults.fs` line 171, `LazyFactoryResults.fs` line 146, `SequenceFactoryResults.fs` line 426 | Each pass moves an invocation to a new identity and gives the old identity to a `Sequential`. Resident relations that name the invocation are not preserved. Only the demand rows are recomputed, at `NativeService.fs` line 1245. | `clef/docs/fidelity/Baker_Saturation_Architecture.md` section 3, line 223: "A pass scheduled after range or placement must preserve or recompute the appropriate facts explicitly". `program-hypergraph.md` section 3 item 1. |
| 8 | `ClosureEnvironmentSettlement.fs` lines 46 to 53, `ProgramStorage.fs` lines 122 to 126, `ProgramStorageAuthority.fs` lines 68 to 75 | F# decides the capacity, the alignment and the program designation of a program-lifetime environment before any obligation exists. | `decidable-by-construction.md` 5.3.1: the compiler "checks the theorem's premises". `Closure_Settlement_Contract.md` lines 108 to 110: "No pending capture requirement, preexisting unrelated witness or successful placement substitutes for the joint storage proof". |
| 9 | `ProgramStorage.fs` line 122 and the graph of `04a` (study) | The reservation of writable program storage is computed and no obligation states its layout or capacity. The environment allocations have no `Resides` edge. | `program-hypergraph.md` section 6, rows "Obligation residence" and "Platform residence" (lines 129 and 130). `clef-lang-spec/spec/program-structure-and-execution.md` lines 192 to 194. |
| 10 | `clef/src/Compiler/PSGSaturation/SemanticGraph/OrdinaryDemand.fs` line 37, `analyze`, and the graph of `04c` (study) | No demand relation names a binding. The witnessed MLIR of `04c` evaluates its bindings eagerly. | `clef-lang-spec/spec/expressions.md` lines 2862 to 2865: "Merely binding, passing or capturing that computation SHALL NOT force it". |
| 11 | `Fidelity.Platform/Profiles/Linux_x86_64_Default/Description.clef` line 56, `ProgramLifetime = Some { Immutable = "rodata"; Mutable = Some "data" }`, and the `EnvironmentResidence` relations of `04a` | Program-lifetime writable storage is placed in the declared space `data`. | `clef-lang-spec/spec/closure-representation.md` line 113, "Static storage (`.bss`-class, `memref.global`)", and line 118, "live in `.bss`". Recorded as a difference in wording. The space follows the platform declaration. |
| 12 | `clef/src/Compiler/PSGSaturation/Publication/RevisionPublication.fs` lines 205, 221 and 223 | Publication computes the obligation ledger (`ObligationDischarge.ofGraph`) and the solver query (`ObligationDischarge.smtLib`). | `clef/AGENTS.md`: "Publication copies rows that Baker wrote. A computation performed at publication is debt owed to a Baker recipe." |

## Work items, in order of dependence

Source: document and recorded state. Design of each item: [Design authority for this work](#design-authority-for-this-work).

| No. | Work | Owner | Repositories | Gates | State | Blocked by |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Commit the cleanup changeset | Owner | Alex, Composer | As recorded under [Changesets](#alex-and-composer-cleanup-changeset-of-2026-09-27) | Complete, uncommitted | Nothing |
| 2 | Commit step A2a | Owner | clef | As recorded under [Changesets](#clef-step-a2a) | Complete, uncommitted | Nothing |
| 3 | The moved invocation: the participants of the borrow rows follow an invocation that a later pass moves. With it: the factory program as a test with its control, and one test for each of the three passes. | Fidelity.PSG (roles, if decided now), then clef | Fidelity.PSG, clef | The factory program compiles with 0 errors. `04a` no longer reports its 5 errors, and its next error is triaged against Alex, Baker and the contract. The rows of `01` are unchanged. The suites keep the recorded counts. | Not started. Step A2 under revision 1 of its brief (`briefs/step-A2-revision-1.md`) ended at the condition on roles. | Owner decisions 1 and 4 |
| 4 | Step B: one nanopass creates every node-level proof over reachable nodes after assembly, after each fold and after each marking. Six changesets, in order: (1) a baseline, (2) discharge reads demand, (3) the nanopass with the storage, view and sentinel proofs of literals, (4) node-level proofs whose terms are in hand, (5) node-level proofs whose terms are bound at discharge, with the F# outcome checks removed, (6) write proof ordinals 0, 2 and -1. | clef, with Fidelity.PSG for the obligation row, Alex for the SMT transcription and Composer for the artifact stage | clef, Fidelity.PSG, Alex, Composer | For `01`: obligation kinds and statements, both solver stages, MLIR, receipt claims and output equal to the baseline. 9 literal proofs in `01_psg0.json`. The obligation identities of HelloProof equal. | Brief written at 01:21 (`briefs/step-B-brief.md`). Evidence verifier (01:40): not sound, 9 major and 6 minor issues, every quotation correct word for word. The changeset "discharge reads demand" changes the solver queries of `04a` and `04c`, and it changes a function that publication calls. The census omits five F# outcome sites and the deletion of owned proofs by the settlement passes. Architecture verifier (01:42): not sound, 1 blocking, 9 major and 3 minor issues. Blocking: the outcome "not required" is decided in F# by `OrdinaryDemand.tryDeferredOnly`, which is recomputed when read and is not a row. Major: several kinds the brief calls node-level read other nodes' later facts, a proof on a subject that a later fold replaces constrains the replacement, the brief depends on owner decision 1, and it places node-level proofs differently from the `04a` family brief. Startable without rework by that verdict: the baseline, and the first run over source-stated literals with its tests, gated on `01` and HelloProof. The brief was then rewritten twice from the verdicts (230 lines). Its changesets are now B0 to B8: B0 the baseline, with the reachable string literals of every manifest sample at the first and at the final graph; B1 the literal triples created by the nanopass at the first reachability marking, for every reachable literal, independent of demand; B2 the real literal range; B3 the integer literal range; B4 artifact claims from the pool's entries; B5 the `Resides` edge created by the pool; B6 identities from the text alone; B7 the fold and marking seam; B8 the kinds that are node-level under reading 1 of owner decision 6 only. Second architecture verification: not sound, 2 major and 6 minor issues, each with an exact correction; the corrections are applied and section B1 is complete for an implementer (lines 118 to 182 of the brief). That verification confirmed from the code: reachability is marked at `NativeService.fs` line 1020 with the literals of the platform library and of the program present; the triple of a never-demanded literal passes both solver stages and Alex; B1 does not need B4 in the same changeset; the gate script runs as written. Identities, settled by the brief's author from the code on 2026-09-28 (study, not re-checked): node identities come from two counters, `NodeId.fresh` (`NativeTypes.fs` lines 92 to 98, reset for each check at `NativeService.fs` line 2736) and `freshId` (`Elaboration.fs` lines 57 to 61, never reset). The earlier creation gives other identities to 162 nodes of the final graph of `01`, none of them reachable, and changes no value that a gate of `01` reads. The gate script (`vertical/results/step-B/gates.sh`, temporary) compares by anchor, by kind and source position, and by order of first occurrence, so that no gate depends on numbering or order; on copies it detected a deleted operation, a swap of operands and a changed constant. Section B1 is lines 104 to 187 of the brief. Not started. | B1 to B5: owner decision 4. B6 and B7: owner decisions 1 and 4. B8: owner decision 6. |
| 5 | Family of `04a`, from its census, in order: (1) the premise that every demanded call of `make` supplies an evaluated `offset`, (2) a layout and capacity obligation for writable program storage and a `Resides` relation for each allocation in `data`, (3) the relations that the backing allocations cover every use and that release is correct (`Composer/docs/PRDs/C-01-Closures.md` 14.4 lines 362 and 363), (4) backend claims for writable program storage, (5) backend claims for the environment accesses and `ContinuationLayout` | Fidelity.PSG, clef, Alex (SMT transcription), Composer backend | Fidelity.PSG, clef, Alex, Composer | `04a` and its reduced program compile, both solver stages and the artifact stage pass, and each prints its manifest output | Census complete. Family brief (`briefs/sample-04a-family-brief.md`) revised once and not sound. Not started. | Owner decisions 1, 2, 3 and 5. Item 3. |
| 6 | Step C: the borrow as one reusable law stated as a typed quotation, its reader, a contract case that names the law and binds its parameters to participants, the premises as solver terms, certificates recorded | clef, Fidelity.PSG, Fidelity.Platform (placement provisional), Composer | clef, Fidelity.PSG, Fidelity.Platform, Composer | Certificates with no `hole` step. The samples of step A unchanged. | Not started | Owner decision 2. Item 4. |
| 7 | Family of `04c`: 11 changesets of its study brief, demand of bindings first, then the cell, then storage in an activation | clef, Fidelity.PSG, Alex, Composer | the same | `04c` prints its manifest output | Study complete. Brief (`briefs/sample-04c-backend-brief.md`) not sound: 11 major issues. | Six open points in that brief, lines 223 to 228. Owner decision 3. |
| 8 | Slice of `02_HelloWorldSaturated`: constructed string in the declared heap space with its release, `Sys.readline` settled against the platform declaration. Then `03`, `04` and HelloProof. | clef, Fidelity.Platform | clef, Fidelity.Platform | `02`, `03`, `04` and HelloProof compile and run | Studied on 2026-09-27. Brief (`briefs/slice-02-brief.md`) not sound: 1 blocking and 25 major issues (study). | The owner's decisions on its 12 open points |
| 9 | Re-inspection of the Alex Elements, Patterns and Witnesses on the write path, and removal of the searches listed under [Contract gaps](#contract-gaps-and-reader-computations-on-the-write-path) as the contract gains the rows | Fidelity.PSG, Alex | Fidelity.PSG, Alex | Alex suite, samples unchanged | Not started | Item 6 |
| 10 | Next slices in manifest order: numeric carriers and ranges in `Console.clef` and `Format.clef`, then the sample sources | By triage | By triage | Per slice | Not started | Item 8 |
| 11 | Removal of each remaining decision in Alex, silent failures first, and conversion of each computation at publication to a Baker recipe | Baker, Alex | clef, Alex | Suites | Not started | In parallel with items 9 and 10 |
| 12 | Steps 1 to 7 of the incremental build plan | As listed there | clef, Fidelity.PSG, BAREWire, Alex, Composer | As listed there | Not started | Node identity and the binary layout first |
| 13 | Backend input as MLIR text and correspondence records. JSON through `Fidelity.Data`. Compiler service intermediates through sinks. | Composer, Alex, clef | the same | Suites | Not started | Item 12 |
| 14 | Artifact contracts for arrays, frames and spatial artifacts under the three proof stages. Writable program storage is part of item 5. | Composer backends | Composer | Samples | Not started | Owner decision 3 for writable storage. Item 12 by the recorded order. |
| 15 | Vocabulary: identifiers and documents that use "refuse" and "refusal": type `Alex.Generation.Refusal`, `Fixtures.entryRefusal`, `PublicationRefusalTests.fs`, `Alex/docs/05_Tests.md`, `Alex/docs/04_Debt.md`, `Composer/docs/Alex_Tests_Port_2026-09-27.md`, `Composer/tests/Alex.Tests/README.md`, `Fidelity.PSG/README.md`, test names in `Composer/tests/Alex.Tests`, the helper `admitted` in `IntrinsicWriteCases.fs` | Owner of each file | Alex, Composer, Fidelity.PSG, clef | Suites | Not started | Nothing |
| 16 | Alex test expansion (shared helpers once in `Build.fs`, every fixture a revision that passes `Integrity.check`), move of `Composer/tests/MemoryIndexRegression.fsx` and `StaticStorageRegression.fsx` to the Alex tests, build check tests for `Alex/build/Boundary.targets` | Alex | Alex, Composer | Alex suite | Started and stopped before 2026-09-27. No partial change is in the repositories. Fixtures omit rows the rules require, and four rows contain `NodeId -1`. | Nothing |
| 17 | The seven Composer test programs not run, and the classification of the 334 clef failures by error text | Composer, clef | Composer, clef | Recorded first error of each | Not started | Nothing |
| 18 | `docs/C_F_Independent_Assessment_2026-09-26.md` in Composer, and the ship-of-theseus working tree | Owner | Composer, ship-of-theseus | None | Uncommitted | The owner's choice to keep, restore or re-record |

Device execution is unchanged. HelloNappy is not restored.

## Decisions made

Source: the owner's words, relayed on 2026-09-27, and the decisions taken from the design without asking, as recorded in the memory notes named.

| Subject | Decision | Governs |
| --- | --- | --- |
| Tier 3 law as a typed quotation, an experiment | "use quotation for tier 3 and see how that tracks. This is good architectural experiment!" | Item 6 |
| Heap residence of the constructed string of `02` | "The point of this is to choose the appropriate form and for it to be deliberate. This isn't a performance test but the reflex in this simple case is heap." | Item 8 |
| Proofs for reachable nodes only | "Yes proofs are for reachable nodes only." | Item 4 |
| Tier 2 proofs in a separate nanopass | "It's possible that cross-applying node-level (tier 2) proofs are applied in a separate nano-pass but immediately following the creation of the nodes in scope." | Item 4 |
| Proofs built when a node enters the active compute graph | "As soon as the user adds code that 'pulls the thread' to make something that *was* unreachable part of the active compute graph - that is when you build the proofs in context for its use." | Items 4 and 6 |
| Saturation is not a fallback for node-level proofs | "I'm not really comfortable using saturation as a fallback for proof obligations." | Item 4 |
| Alethe certificates from cvc5, no Carcara | "use `cvc5 --produce-proofs --proof-format=alethe input.smt2 > proof.alethe` if you can. I'd prefer to not add Carcara if at all possible." The command as given prints no proof. `--dump-proofs --proof-granularity=dsl-rewrite` added produces the certificates measured above. | Item 6 |
| Lemma libraries that parallel source libraries | "that's an open issue that - at least for tier 2 shouldn't need to be answered. I was always thinking that was at most a tier 3 if not tier 4 concern" | Placement in item 6, provisional |
| Three owners of an error | "each new error names *either* a witness that is missing due to a conflated transform mixed into it ... AND/OR - the possibility that PSG saturation/elaboration is incomplete ... There's also the possibility that the contract in Fidelity.PSG is incomplete or incorrect in some way." | Every triage |
| The Checkpoint is state, not design | "I fear that the checkpoint is becoming a new design document. This is pretty much laid in in design docs" | This document |
| Identity of a literal's proof when several nodes have equal text | Decided from the oracle, not asked: one proof for the text, every node with that text a participant (memory note `vertical-slices-with-reuse-dividend.md`) | Item 4 |
| Space of the program-lifetime environments of `04a` | Decided from the design, not asked: `data`, because the platform profile names it (`Description.clef` line 56). The wording of `closure-representation.md` lines 113 and 118 is difference 11. | Item 5 |

## Decisions for the owner

### 1. Roles in the contract, and a relation that follows a moved invocation

| | |
| --- | --- |
| Question | When do roles enter the contract of a resident relation, and how does a resident relation follow a pass that moves an invocation to a new identity? |
| Option (a) | Roles later, with item 6. One step after the demand rows are final (`NativeService.fs` line 1245) establishes the participants of the borrow rows again from the final rows. Origins and extents are not written again. |
| Option (b) | Roles in the contract now, and one move protocol used by the three passes that move an invocation. |
| Option (c) | Roles in the contract now, and the participants established in one place after the demand rows are final. |
| Design statements | `program-hypergraph.md` section 1 item 3 (roles enumerated at elaboration before discharge), item 4 (order and multiplicity), section 3 item 1 (changed premises reconsidered or invalidated), section 7 item 2 (positions, roles, order and multiplicity retained). `Baker_Saturation_Architecture.md` section 2.2 (reusable graph protocols) and section 3 line 223 (a later pass preserves or recomputes explicitly). No text fixes the form or the time of roles in the contract (the second architecture verifier of the `04a` family brief, 2026-09-28 01:18). |
| Recommendation | Option (c). The specification requires roles and the `04a` relations need them now, and establishment in one place after the demand rows are final changes none of the three passes and needs no selection between replacing and keeping an identity. |
| Blocks | Item 3, and with it the defect of `3f36e40` and the 5 errors of `04a`. The relations of item 5. Item 4, whose architecture verifier found that its changesets depend on this decision. |

### 2. Foundation of the first tier 3 laws

| | |
| --- | --- |
| Question | Which foundation establishes the first tier 3 laws? |
| Option (a) | Rocq, in the theory the artifact stage checks today (`MemoryMap.v`, written by `ArtifactProof.fs` line 485). |
| Option (b) | cvc5, once for each law, with the certificate kept and never replayed. |
| Design statements | `decidable-by-construction.md` 5.3.1 (a law is established once, and the compiler supplies its parameters and checks its premises at the use site) and 5.3.3 (a solver result becomes a lemma in another system only through an accepted reconstruction or checking connection). `conformance.md` 6.1. `Proof_Composition_Architecture.md` "Evidence is a derivation, never a new axiom". `Lattice_Integration.md` line 190 (SMTCoq as one route). The owner's preference against Carcara, under [Decisions made](#decisions-made). |
| Recommendation | Rocq. A certificate that no checker replays would enter as an axiom, which `Proof_Composition_Architecture.md` excludes, and Rocq is already in the toolchain of the artifact stage. |
| Blocks | Item 6. The laws of item 5. Any report of a closure sample or of the string borrow as a run with every proof in force. |

### 3. Order of the backend claims for writable storage

| | |
| --- | --- |
| Question | Are the backend claims for writable program storage built now, or after the incremental build? |
| Option (a) | Now, as part of item 5. |
| Option (b) | After steps 1 to 7 of the incremental build plan, as the text of 2026-09-27 ordered them. |
| Design statements | `conformance.md` 6 (line 65). `program-hypergraph.md` 6, rows "Obligation residence" and "Platform residence" (lines 129 and 130). `Lattice_Integration.md` lines 170 to 174: the present placement discipline covers "fixed, read-only rodata", and other storage needs its own connected evidence. The order after the incremental build is recorded in the text of 2026-09-27 only, its remaining work items 10 and 12. |
| Recommendation | Now, because the dependency on the incremental build is a recorded order only and no technical dependency was found (memory note `vertical-slices-with-reuse-dividend.md`). |
| Blocks | The reduced program of `04a` at `ArtifactProof.fs` line 62. Items 5 and 7. |

### 4. Process for implementers

| | |
| --- | --- |
| Question | Do implementers build on top of the uncommitted changesets, or wait for the owner's commits? |
| Option (a) | Build on top of the uncommitted changesets of clef, Alex and Composer. |
| Option (b) | Wait for the commits. |
| Design statements | None in the design documents. The owner reviews all changes and makes all commits (`~/.claude/CLAUDE.md`). A commit is the owner's revert point (memory note `commits-are-revert-points.md`). |
| Recommendation | Wait. A changeset built on an uncommitted one has no revert point between the two and cannot be reviewed apart from it. |
| Blocks | Items 3, 4 and 5, and every other implementer step. |

### 5. The edge from MLIR to the executable

| | |
| --- | --- |
| Question | For the next sample reported as a run, does the receipt state the edge from MLIR to the executable as an assumption, as for `01_HelloWorldDirect` today, or is a re-check in the linked code required first? |
| Option (a) | The receipt states the assumption. `ArtifactProof.fs` lines 561 to 565 state today, second entry: "Clerical ELF/typed-operand extraction and compiler/backend lowering; no instruction-level semantic equivalence theorem". |
| Option (b) | A re-check in the linked code before another sample is reported as a run. |
| Design statements | `conformance.md` 6 line 65: "where it is not, the property SHALL be re-checked at the affected lowering edge". 6.1: a source-level result is not evidence for an unchecked lowering. `closure-representation.md` line 298: "Integrity is therefore substantiated through lowering, not re-derived after it". `program-hypergraph.md` 6, row "Obligation residence": re-derived from the artifact at build time and twin-paired. The second architecture verifier of the `04a` family brief found that `conformance.md` 6 decides the case unless the owner declares the edge certified. |
| Recommendation | Option (a) for this family, with the assumption named in the report of any run. `01_HelloWorldDirect` is reported as a run under the same assumption today, and naming it keeps the unchecked edge visible. |
| Blocks | The report of any run of the `04a` family and of `04c`. |

### 6. The rule that classes a proof as node-level or spanning

| | |
| --- | --- |
| Question | Which class has a bounds proof over the annotations of one node, when analysis computed an annotation from several nodes? Examples in `01_HelloWorldDirect`: the numeric carrier coverage of the formal `s`, whose range `[0, 13]` is the join over two calls; the representation coverage of an integer literal. |
| Reading 1, structural | The proof is node-level, because its statement is over the annotations of one subject. The tier 2 nanopass creates it with the node, by reference to the annotations. Discharge reads the settled values. A proof over a joint relation with participants in roles is spanning. |
| Reading 2, strict | Any term computed from other nodes makes the proof spanning. |
| Origin of reading 2 | A sentence in the working notes of this effort: "its validity depends on no other node's later fact". The sentence is not the owner's. Both verifiers of the step B brief applied it. |
| Design statements | `decidable-by-construction.md` 5.3: tier 2 is "bounds and local arithmetic conditions"; "A counter range in an actor can remain a Tier 2 obligation." `program-hypergraph.md` 1: the graph has a vertex annotation function (type, dimension, coeffect and lifetime annotations) and a hyperedge set with its own annotation. Owner, 2026-09-27: "Tier 1 of course is the types themselves (which may not have their width/precision determined yet) and tier 2 are those node-level concerns." |
| Consequence | Under reading 2, step B moves 12 of the 37 obligations of `01_HelloWorldDirect`: the literal triples and the integer literal ranges. Under reading 1 it moves 28 or more. |
| Recommendation | Reading 1. It follows the distinction the specification makes between the annotations of a node and a relation. |
| Blocks | Changeset B8 of the step B brief and the scope of B7. Changesets B1, B2 and B3 are node-level under both readings and do not depend on it. |

## Debt that remains

### In Alex

Source: `Alex/docs/04_Debt.md`, section "Owed by Alex". The counts marked "measured" were taken by `grep` on the Alex working tree on 2026-09-27.

| Item | Location | Measure |
| --- | --- | --- |
| Inspection of a type | `Patterns/ContinuationPatterns.fs` selects the write path from the type inside a published capture slot | 1 site |
| Silent failures | `Composer/docs/C_F_Independent_Assessment_2026-09-26.md`, section 5.6 | 6 sites |
| Exceptions in place of returned errors | Lines that contain `failwith` or `invalidOp` | 57 lines, measured |
| Mutable state in the traversal | `mutable`, reference cells, `ResizeArray`, assignment | 128 lines, recorded in the register |
| Random identifier | `Guid.NewGuid` in `Correspondence.beginWholeGraphWitness` | 1, measured |
| Value names from the counter | `Traversal/Values.fs` | 229 uses of `NodeId.value`, recorded |
| CIRCT operations emitted in Alex | `Elements/HWElements.fs`, `CombElements.fs`, `SeqElements.fs` and the FPGA branches of several Patterns | Owed to the CIRCT backend (`backend-lowering-architecture.md`, sections 2 and 7) |
| Serializer decisions | `Dialects/Core/Serialize.fs`: port names by text replacement, MMIO spelled as LLVM operations, literal storage decided at serialization | 3 cases |
| Raw text operation | `MLIROp.RawMLIR` from `Traversal/SMTTransfer.fs` | 3 comment lines |
| Match elimination built in the Pattern | `Patterns/ControlFlowPatterns.fs`, `pBuildMultipleMatchElimination` | 1 function |
| Structure search | `Witnesses/LambdaWitness.fs`, `findLastValueNode` | 1 use, measured |
| Emission after an error inside a region | `Witnesses/LambdaWitness.fs` | The conditional and match cases are corrected by the cleanup changeset |

Facts the contract does not declare, which Alex therefore computes (register section "Owed by the contract"): the slot of a union tag, conversions between numeric families, identity adaptation and the occurrence a meet is keyed by, omitted formals, the selected platform, the width of `Char` and `Unit` slots, and the signedness of a borrowed view index.

### Outside Alex

Source: verified by `grep` on 2026-09-27 for the first, third and fourth rows. The others are from the text of 2026-09-26.

| Item | Location |
| --- | --- |
| Computation at publication | `RevisionPublication.fs` calls `WitnessEmission.tryRead`, `BorrowedViews.operation`, `MappedSpans.forLayout`, `MappedBindings.tryFindCall`, `Mmio.operation`, `ExplicitDemand.operand` and `ObligationDischarge.ofGraph`, one call each. |
| Projection readers that compute | `CallableEmission`, `CallableIngress`, `OrdinaryDemand`, `StorageWitness`, `Meets`, `StringByteStorage`, `MemoryPublication`, `SpatialPublication`, `BoundaryEmission` |
| Process-wide caches | `ConditionalWeakTable` in 15 files under `clef/src/Compiler` |
| JSON through .NET libraries | `System.Text.Json` in 9 files under `Composer/src` and 1 under `clef/src` |
| Backend reads operation values | `Composer/src/BackEnd`, `Core/WitnessArtifacts.fs` |
| Platform facts read again from declarations | `CompilationOrchestrator.fs`, `BackEnd/MCU/Target.fs`, `BackEnd/MCU/XtensaTarget.fs` |

### Open failures from the notch

| Test | Error | Correction |
| --- | --- | --- |
| clef `ArrayConstructionCases`, "Unforced unused construction retains lazy default without demanding writable storage" | `CCS8403`: a dynamic array requires one declared writable stack space | Correct the demand inventory in its source owner. |
| Composer `StringBoundaryTests`, `toBytes` | "Published adaptation disagrees with its exact source numeric meet." | Publish the value node and the numeric operand of the store. The Pattern reads both. |
| Composer `StringComparisonWitnessTests`, `alias` | `AX4001`: emitted 64 bits, published 8 bits | Settle the adaptation at the sequence boundary in Baker. |

## Plan for the incremental build

Source: the text of 2026-09-27, unchanged. Reference: `Composer/docs/Nanopass_Incremental_Contract_Direction.md`, sections 2.2, 2.5 and 2.6. Memory note `psg-revision-contract-direction.md`.

| Step | Deliverable | Owner | Acceptance |
| --- | --- | --- | --- |
| 1 | Node identity derived from source: the declaration by qualified name and the position of the node inside it. Region table with an identity hash and a content hash for each declaration. | Compiler service | Two compilations of one source in different process states produce equal identities. An edit to one function body changes one content hash. |
| 2 | Binary layout of the revision declared with BAREWire: fixed-width records, table of offsets, no machine addresses. | `Fidelity.PSG`, BAREWire | Round trip equality with the in-memory revision. `Integrity.check` runs on the reader. A second process maps the buffer and reads it. |
| 3 | One generated read-only reader library for Alex, the sinks, Lattice and Bozzetto | `Fidelity.PSG` | Alex reads the buffer with no deserialization step. |
| 4 | Witness units in the revision: start node, member nodes and the relations that cross the unit boundary. One zipper and one accumulator for each unit. | See the questions below | Alex verifies that every crossing edge is listed by a unit. Output order is deterministic. |
| 5 | Comparison of two revisions by region identity and content hash. Alex emits again for changed units only. | Baker selects the changed regions. Alex compares hashes. | An unaffected function has 0 recipe and witness executions after an edit of another body. |
| 6 | One MLIR segment and one object for each unit. Link with LLD. | Composer backend | A cancelled or superseded job publishes nothing. |
| 7 | Sinks in separate processes map the buffer and write JSON through `Fidelity.Data`. | Composer | The compile time is independent of the sinks. |

Questions recorded for this plan in the text of 2026-09-27, with the recommendation given then. None was answered. They block only steps of this plan.

| Question | Recommendation given |
| --- | --- |
| Does Baker publish the units of witnessing (step 4), or does Alex compute them from the edge set? The owner said on 2026-09-27: "A revision contains the entire edge set. Alex analyzes it and determines where the zipper starts and the number of threads or processes." `Nanopass_Incremental_Contract_Direction.md` 2.5 and 2.6 and `program-hypergraph.md` 5 item 2 and 5.1 bear on it. | Baker publishes the units, and Alex verifies them against the entire edge set. |
| Node identity as designed in `Alex/docs/03_Node_Identity.md` | Build it as written. Hash function and width chosen with BAREWire at step 2. |
| Binary form: four proposals in `Alex/docs/02_Revision_Contract.md` | Accept the four. |
| Four tables of the revision stored twice (callable carriers, joins, flows, mutable storage) | Remove the duplicates when the binary layout is declared. |
| `PublicationRefusalTests.fs`, `PublicationAdmissionTests.fs` and two tests of `CallableOperandTests.fs` in Composer call no Alex code | Move them to `clef/tests/Clef.Compiler.Service.Tests`. |

## Not verified

- The facts the two verifiers of the step B brief added and this rewrite did not check, marked "study" in the table of F# decisions and in the list above it. Both verdicts were read at 01:43 and are recorded under work item 4.
- Composer `tests/Alex.Tests` after the last edit of `FormalDemand.fs` at 00:15.
- The factory program of the review on the working tree.
- The 48 samples other than `01`, `04a` and `04c` at `3f36e40` and on the working tree. HelloProof at `3f36e40` and on the working tree.
- The Fidelity.PSG suite after 2026-09-27 22:08. The contract has not changed since.
- The content of the uncommitted changes in clef-lang-spec and arxiv-papers.
- The reply of the step A reviewer. Its findings are taken from the step A2 brief and the memory note `vertical-slices-with-reuse-dividend.md`.
- The facts of the `04c` study and of the `04a` census marked "study" above, and the anchors marked "study" in the table of F# decisions.
- The counts of the verdicts on the `02` brief (1 blocking, 25 major) and of the evidence verifier of the `04a` family brief (6 major, every quotation correct word for word). Both are taken from the memory note. No result file was read.
- The first architecture verdict on the `04a` family brief states "One blocking issue, eleven major, four minor". Its list has 1 blocking, 10 major and 4 minor items. Both are recorded here. Its revision 2 (01:18) states 2 new major issues, 1 remaining major issue and 7 minor issues.

## Appendix A. Samples

Source: recorded. The run of 2026-09-27 22:10 to 22:18 at clef `157a4bd`, except the rows of `04a` and `04c`, which also give the result at `3f36e40` and on the working tree. The column 2026-09-26 is the result at Composer `d30145e`. An error kind is a row of the table of error kinds under [Samples](#samples). Location: "platform" is a file of `Fidelity.Platform`, "sample" is the sample source, "none" is an error with no source location. The error count is the number of error lines the compile reports.

| Sample | 2026-09-26 | At `157a4bd` | Error kinds | Location |
| --- | --- | --- | --- | --- |
| `01_HelloWorldDirect` | Compiled and ran | Compiles and runs with the expected output. The same on the working tree. | None |  |
| `02_HelloWorldSaturated` | Compiled and ran | Fails to compile, 3 errors | boundary: readline, boundary: string bytes | platform |
| `03_HelloWorldHalfCurried` | Compiled and ran | Fails to compile, 3 errors | boundary: readline, boundary: string bytes | platform |
| `04_HelloWorldFullCurried` | Failed to compile | Fails to compile, 3 errors | boundary: readline, boundary: string bytes | platform |
| `04a_ProgramClosures` | Not selected | Fails to compile, 2 errors. At `3f36e40` and on the working tree: 5 errors. | boundary: string bytes | platform |
| `04b_DimensionalClosures` | Not selected | Fails to compile, 4 errors | numeric: real operation, settlement domain absent | none, sample |
| `04c_DefaultDemand` | Not selected | Fails to compile, 2 errors. At `3f36e40` and on the working tree: compiles, and the artifact stage reports an error. | boundary: string bytes | platform |
| `05_AddNumbers` | Compiled and ran | Fails to compile, 257 errors | boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent | none, platform, sample |
| `06_AddNumbersInteractive` | Failed to compile | Fails to compile, 366 errors | boundary: readline, boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent | none, platform, sample |
| `07_BitsTest` | Compiled and ran | Fails to compile, 85 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform |
| `08_Option` | Compiled and ran | Fails to compile, 109 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `08a_OptionDefaults` | Failed to compile | Fails to compile, 132 errors | callable, numeric: carrier, range not observable, record field, settlement domain absent | none, sample |
| `08b_OptionDefaultWith` | Failed to compile | Fails to compile, 119 errors | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `08c_OptionAlternatives` | Failed to compile | Fails to compile, 118 errors | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `08d_OptionIteration` | Failed to compile | Fails to compile, 141 errors | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `08e_OptionFolds` | Failed to compile | Fails to compile, 1 error with no code | other: "Placement: the capture 'payload' of the bare integer kind has no source node whose held width the slot can read" | none |
| `09_Result` | Compiled and ran | Fails to compile, 109 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `09a_ResultCallbacks` | Failed to compile | Fails to compile, 172 errors | numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `09b_ResultElimination` | Failed to compile | Fails to compile, 239 errors | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `09c_ResultCases` | Failed to compile | Fails to compile, 55 errors | numeric: carrier, range not observable, record field, settlement domain absent | none, sample |
| `10_Records` | Compiled and ran | Fails to compile, 122 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `10a_ImperativeControl` | Compiled and ran | Fails to compile, 149 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `11_Closures` | Failed to compile | Fails to compile, 126 errors | boundary: string bytes, callable, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `11a_DirectCaptures` | Failed to compile | Fails to compile, 30 errors | numeric: carrier, numeric: real operation, range not observable, settlement domain absent | none, sample |
| `11b_LoopCaptures` | Failed to compile | Fails to compile, 11 errors | callable, numeric: carrier, range not observable, settlement domain absent | none, sample |
| `12_HigherOrderFunctions` | Compiled and ran | Fails to compile, 180 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `13_Recursion` | Failed to compile | Fails to compile, 210 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `14_Lazy` | Compiled and ran | Fails to compile, 106 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `14a_LazyScalarResults` | Compiled and ran | Fails to compile, 24 errors | boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent | none, platform, sample |
| `14b_LazyStringViews` | Compiled and ran | Fails to compile, 11 errors | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `15_SimpleSeq` | Failed to compile | Fails to compile, 380 errors | boundary: string bytes, numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, platform, sample |
| `15a_SequenceSemantics` | Compiled and ran | Fails to compile, 438 errors | callable, numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, sample |
| `15b_SequenceElements` | Compiled and ran | Fails to compile, 123 errors | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent | none, sample |
| `15c_SequenceTemplateBorrows` | Compiled and ran | Fails to compile, 134 errors | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, sample |
| `15d_SequenceAdditive` | Compiled and ran | Fails to compile, 170 errors | numeric: carrier, numeric: dispatch selector, settlement domain absent | none, sample |
| `16a_SequenceOperations` | Compiled and ran | Fails to compile, 722 errors | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent | none, sample |
| `16b_SequenceCallbacks` | Failed to compile | Fails to compile, 148 errors | numeric: carrier, numeric: dispatch selector, settlement domain absent | none, sample |
| `16c_SequenceComposition` | Failed to compile | Fails to compile, 731 errors | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, sample |
| `16d_SequenceCollect` | Compiled and ran | Fails to compile, 277 errors | callable, numeric: carrier, numeric: dispatch selector, settlement domain absent | none, sample |
| `16e_SequenceSearch` | Failed to compile | Fails to compile, 97 errors | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, sequence, settlement domain absent | none, sample |
| `16f_SequenceOptions` | Compiled and ran | Fails to compile, 296 errors | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, sequence, settlement domain absent | none, sample |
| `16g_SequenceStartup` | Failed to compile | Fails to compile, 65 errors | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, sample |
| `16h_SequenceApplications` | Compiled and ran | Fails to compile, 403 errors | callable, numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent | none, sample |
| `16_SeqOperations` | Failed to compile | Fails to compile, 1633 errors | boundary: string bytes, callable, numeric: carrier, numeric: dispatch selector, other, range not observable, record field, sequence, settlement domain absent | none, platform, sample |
| `17_ExternCall` | Failed to compile | Fails to compile, 4 errors | source type or literal | sample |
| `18_Generalization` | Failed to compile | Fails to compile, 23 errors | range not observable, source type or literal | platform, sample |
| `19_ModuleValues` | Failed to compile | Fails to compile, 21 errors | range not observable, source type or literal | platform, sample |
| `20_ArraySurface` | Failed to compile | Fails to compile, 34 errors | other, range not observable, source type or literal | platform, sample |
| `21_RecordsAndTags` | Failed to compile | Fails to compile, 24 errors | range not observable, source type or literal | platform, sample |
| `22_UnionPayloads` | Failed to compile | Fails to compile, 25 errors | range not observable, source type or literal | platform, sample |
| `23_RecordSurface` | Failed to compile | Fails to compile, 26 errors | range not observable, source type or literal | platform, sample |

## Appendix B. Failed tests of the clef suite

Source: recorded, `dotnet test clef/tests/Clef.Compiler.Service.Tests` on 2026-09-27 at 22:20 with a TRX log. The same 334 names failed at `3f36e40` (23:31) and on the working tree (2026-09-28 00:18), verified by comparing the lists. 334 failed cases in 200 test methods of 58 classes. A method is named once, without the parameters of its cases. Test names are quoted as they are in the code.

| Class | Failed cases | Test methods |
| --- | --- | --- |
| `OptionFoldCases` | 24 | Completed residual operands precede both branches and retain local capture and formal identities; Nested option and unit states preserve their own shapes; Pipes preserve their written evaluation order across the three argument boundary; Stored folds retain their actual application obligation participants; Both partial frontiers snapshot supplied values and retain shared captured storage; Bare aliases fields and staged applications instantiate state and payload independently; Every operand is eager and the folder consumes independent state and payload types only for Some; Function valued state remains behind the declared boundary after all supplied operands |
| `ResultEliminationCases` | 24 | Iteration consumes function and unit payloads without implicit extra invocation; Partial formation snapshots the supplied value and resolves residual references locally; Operands are eager while each eliminator uses only its selected payload and callback; Stored eliminators preserve resident ordinary application participants; Bare aliases and explicit schemes keep success and error types independent; Function valued defaults keep their declared boundary after every supplied operand; Pipes preserve their source operand order through elimination; Stored function defaults retain subsequent callable stages and capture identity |
| `ResultOperationCases` | 24 | Direct operations sequence inputs and preserve typed payloads in their own cases; Stored Result calls retain resident application obligation participants; Untouched function payload retains the closure value and its mutable capture; Both pipe directions preserve their written input order; Partial formation snapshots the callback and retains its shared capture identity; Bare aliases instantiate independent measures and explicit argument order through record fields; Module and local aliases specialize their declaration membership before DU realization |
| `BorrowedViewTests` | 21 | Returned helper closure cannot be forwarded through an unknown consumer; Nominal schema governs physical loads and synchronous capture placement; Synchronous callback activation retracts when its declaring or incoming authority changes; Borrowed view cannot be stored in an optional global; Partially applied view getter cannot be retained; One synchronous actual does not hide a retaining consumer alternative; Unknown function consumer cannot receive a borrowed capture; Fully saturated helper remains a synchronous borrower; Exactly resolved synchronous consumer retains borrowed capture scope; Borrowed view cannot be manufactured with a default value; Match branches cannot hide an escaping closure; One saturated use does not authorize retaining the same helper result; Write-only view rejects a load; Returned closure cannot carry a borrowed view out of a helper; Read-only view rejects a store; Immediately completed unit closure remains a synchronous borrower; Default record cannot manufacture a nested view; Closure capturing a view cannot enter a retaining callback consumer |
| `ProgramLifetimeCases` | 16 | Missing designation never falls back to a conventional rodata name; Immutable designation aliases retain the name expression and original space identity; Incomplete designation records fail at their retained declaration identity; Residence and concrete layout retain selected descriptor designation reference and space; Invalid named authority is rejected at its exact declaring expression; Named immutable image and optional mutable authority resolve actual declarations; A runtime factory cannot supply declaration authority; Duplicate named space is ambiguous and cannot authorize either declaration |
| `StringEncodingCases` | 15 | Encoding units are dimensionless before physical storage selection; Byte range alone does not admit an invalid UTF8 sequence<String>; Source only checking retains logical encoding without inventing physical storage; ASCII and multibyte text retain exact storage and source participants; Known later writes retain their source identity and conversion forms a distinct snapshot; Mutable bytes own a copy of their immutable source string; Alias writes cannot retain the original admissible element range; Unrelated wide integer array retains its own storage and global element range; Out of domain integers fail at the full encoding call<String>; Selected platform without an octet offering cannot invent encoding storage; Nonzero offset and empty slices retain exact source operands; An ordinary callable escape is not treated as a closed storage family |
| `MatchDecisionCases` | 13 | A failed final pattern or final guard terminates before an unselected result; Literal decisions retain typed equality and source guard fallthrough; Tuple components select payloads and bindings before their guard; Matching guards preserve same-tag fallthrough and stop after success; Generic union tuple payload retains wildcard field type and exact source binding; Wrong constructor skips both its payload read and guard; Record component failure bypasses later extraction and the source guard; A terminal refutable case returns a result only after its actual pattern requirement succeeds |
| `OptionDefaultWithCases` | 13 | Thunk snapshots preserve referenced mutable captures; All supplied operands precede elimination and any fallback invocation; A thunk returning successive functions preserves each stored invocation boundary; Factory and option are eager while the thunk call belongs only to None; Unit payloads retain their selection and conditional unit invocation; Forward pipe evaluates its option before constructing the fallback thunk; Partial formation snapshots the thunk value without invoking it; Defaults preserve payload dimensions and independently instantiate the thunk scheme; Function payloads preserve the two argument boundary in every callable form; Bare aliases and stored fields retain independently specialized composition; Stored measured applications retain ordinary participant obligations |
| `EnvironmentFactoryResultsCases` | 12 | Nested string capture reads the actual scoped environment formal; An opaque extra use retracts all destination preparation for the otherwise closed factory; Writable inventory accounts exact instances once and keeps the held scalar type; Direct immutable string capture requires backing rather than descriptor layout alone; Bare map front gives each captured callback result distinct caller storage and exact formation incidence; Environment factory preparation inserts only result storage and retains ordinary argument demand frontiers; Program callable instances retain distinct factory destinations and shared aliases; Returned string captures retain actual declared backing and distinct caller storage; Program callable authority retracts stale startup destination layout and capacity facts; String factory residence keeps exact aliases formals and actual call premises; Writable inventory retracts stale premises and rejects aggregate overflow; A mixed known and opaque callable alternative cannot acquire one factory destination |
| `CallableInstanceContinuationCases` | 10 | Changed source invocation or frame writer retracts the instantiated physical call; Fold-in preserves the complete original invocation behind a continuation call; Measured continuation invokes the same checked instance through its actual frame environment |
| `OptionClosureTests` | 10 | Stored Option operations carry a typed snapshot into a placed closure |
| `LoopRangeCases` | 9 | Missing control and cell premises retain explicit residuals; Unknown trip bounds remain residual without selecting a carrier; Multiplicative and coupled recurrences do not borrow an additive proof |
| `OptionDefaultsTests` | 9 | Stored measured applications retain their ordinary participant obligations; Both branches retain eager inputs and the same guarded option identity; Function payloads keep the two argument operation boundary; Partial formation snapshots the supplied value into one residual parameter; Negative measures and fractional numeric values survive different producers; Default values retain independent payload types and dimensions; Forward pipe evaluates its option before the fallback expression; Bare default aliases specialize across types and retain stored composition |
| `SequenceProgramCases` | 9 | Changed owning premises retract static instance instead of reusing cached metadata; Program aliases retain one template while independent values retain distinct allocations; Complete factory destinations retain distinct caller storage through aliases; Every enumeration owns fresh storage and preserves template uninitialized current |
| `OptionIterationCases` | 8 | The action factory and option are eager with invocation confined to Some; Partial formation snapshots the action while retaining its shared mutable capture; Stored measured iteration retains its resident application obligation; Nested function and unit payloads are passed as single action arguments; Bare aliases stored fields and partials preserve fresh measured and unit payloads |
| `CallableApplicationTests` | 7 | Staged calls preserve each original supplied computation and the returned callable identity; An opaque aggregate alternative prevents guessing its callable boundary; A generic higher order parameter preserves the supplied callable boundary; A known callable beside an opaque input cannot establish a bounded result; A bare Option operation calls its returned closure at a separate boundary |
| `NestedMatchCases` | 7 | Nested constructor decisions preserve all three cases; Source guards run after nested selection and retain later cases |
| `LazyEffectRangeCases` | 6 | Changed typed activation and cache premises retract stale finite bounds; Unbounded formation or unaccounted mutable access retains no finite permission; Unit factories retain their distinct invocation count |
| `SequenceContinuationMeetCases` | 6 | Frame writes retain the operand sign and exact selected storage; Formation meets scalar captures into placed slots without loading captured cells; Captured cell payload uses original held width and refined read range; Frame and current reads widen from the slot to the consumer representation |
| `CallableFlowCases` | 5 | Eager callable actual retains its demand marker in complete ingress and value flow; Changed actual invocation or alias retracts the retained complete boundary; Higher-order formal keeps every exact actual and complete call without inventing a storage frontier |
| `DirectCaptureCarrierTests` | 5 | Declared platform admission settles direct and recursive capture carriers; Changed direct capture premises retract the public carrier |
| `OptionAlternativesCases` | 5 | Bare aliases and stored function fields specialize independently; Thunk snapshots preserve shared mutable capture identity; Partial application snapshots the supplied value at formation |
| `SequenceAggregateCases` | 5 | Opaque use retracts current snapshot residence at the exact consumer; External snapshot retains successful pull activation layout and source identity; Returned snapshot needs a caller destination and is not granted local residence; Current owns exact settled Option bytes rather than a descriptor to temporary storage; Missing successful pull relation cannot allocate a current snapshot |
| `CallEffectRangeCases` | 4 | An unresolved callable cannot preserve mutable guards; A mutable callback argument cannot inherit its initial lambda's pure effects; Direct transitive recursive and known value calls invalidate only later observations; A write to another cell and a pure recursive call retain the guarded range |
| `ClosureValueTests` | 4 | A callback with no observed argument flow keeps the declared register width; Declared callback ABI follows another address and its indirect scalar results; Listener descriptors govern native callback entry scalar width and void result; Named native callback declarations stay direct |
| `FiniteRecurrenceCases` | 4 | An unproved snapshot or different ordered update cannot inherit the coupled certificate; Exhausted proof work remains pending and blocks platform representation commitment |
| `SequenceContinuationEvidenceCases` | 4 | Program cell residence cannot bypass missing authority or prove descriptor backing; A resident scalar program cell survives suspension with its exact startup authority |
| `StaticStringLayoutTests` | 4 | BAREWire settles exact UTF8 views with sentinels padding and duplicate contributors; Entry point layout cites the declaration and every contributing literal; Concrete layout counterexamples remain satisfiable rather than assumed away; Invalid platform storage facts block settlement without fallback |
| `DirectCaptureTests` | 3 | A mixed mutable frontier retains its cell and value captures; Annotated callees retain explicit operands in source order; Recursive direct calls forward the capture formal and preserve explicit operands |
| `FiniteCellRangeCases` | 3 | Unproved repetition or nonaffine writers cannot retain a finite proof |
| `RecursiveInstantiationCases` | 3 | Recursive generic calls infer distinct compound dimensions without changing their result types; Nested recursive accumulator specializes its complete declaration and self references; Mutual recursive instances retain all peer declarations at each inferred native type |
| `UnitLambdaCases` | 3 | Assignment-bodied unit lambda retains one formal and the original unit body; Captured unit lambda distinguishes its formal from shared mutable storage; A unit callable returning another unit callable preserves both boundaries |
| `CallableDispatchCases` | 2 | Stateless code promotion preserves the original effectful factory demand identity |
| `ClosedCallbackTests` | 2 | A binding adapter hides native arguments from a closed application handler; Different closed handlers retain distinct native entries |
| `EagerGraphCases` | 2 | Continuation rewriting reprojects demand onto actual live occurrences |
| `IntegerObligationTests` | 2 | No platform declaration produces no assumed string layout theorem; Signed and unsigned integer literal evidence is exact beyond narrow host widths |
| `LazyRangeCases` | 2 | Changed memoization or capture evidence cannot supply a cache range |
| `OptionValueTests` | 2 | Explicit Option type arguments still select the declared scheme for a bare value; A bare Option alias specializes independently across payload types and measures |
| `RangeLoopCases` | 2 | Unelaborated stepped and lexically bound ranges cannot masquerade as iterable sequences |
| `ResultPredicateCases` | 2 | Callable payloads retain their capture identity without extraction or invocation |
| `SequenceConsumerCases` | 2 | Fold keeps accumulator dimensions and representation independent from its input element; Eager consumer snapshots each supplied factory once before enumeration |
| `SequenceControlCases` | 2 | Shared effectful operands reuse one dominating producer within an evaluation epoch |
| `SequenceElementRangeCases` | 2 | Unknown input alternatives prevent narrowing even alongside a bounded owner |
| `SequencePullEffectCases` | 2 | Opaque and mixed sequence origins retain unknown invocation effects |
| `StorageWitnessCases` | 2 | Changed sequence family proof fails source publication with its occurrence; Sequence projection preserves exact family copies and program template identities |
| `ArrayConstructionCases` | 1 | Unforced unused construction retains lazy default without demanding writable storage |
| `ClosureEnvironmentCases` | 1 | Complete higher order invocation borrows the actual environment across all callable alternatives |
| `ComputationAdmissionCases` | 1 | An actual inner seq establishes its own yield context |
| `DimensionalTests` | 1 | Dimensional semantics |
| `ForeignReferenceTests` | 1 | Opaque foreign pointee marker is not a record laid out by its companion descriptor |
| `FunctionPointerTests` | 1 | Native address retains its named declaration and full invocation |
| `NominalIdentityCases` | 1 | A descriptor seeds only its exact nominal declaration and ambiguous names retain no authority |
| `OptionOperationTests` | 1 | Option HOFs settle to existing DU and conditional nodes before witnessing |
| `PipeEvaluationTests` | 1 | Chained Option pipes and piped partial intrinsics still decompose |
| `SequenceApplicationCases` | 1 | Both fold frontiers snapshot supplied values while retaining the callback's shared cell |
| `SequenceConsumptionCases` | 1 | Sequence elements initialize a real immutable source declaration for each successful pull |
| `SequenceFactoryResultsCases` | 1 | Mutable state declared inside the sequence remains internal while caller allocation gets a bounded residence |
| `SpecializationTraceCases` | 1 | Real recursive source seeds specialization correspondence in initial graph and preserves it through Baker |
