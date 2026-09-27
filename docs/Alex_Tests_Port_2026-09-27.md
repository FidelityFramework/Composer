# Port of Alex.Tests to the published revision

Date: 2026-09-27. Scope: `tests/Alex.Tests`, 42 of 46 files changed. No test was deleted, renamed or skipped. The count of test declarations is 244 before and 247 after, the difference being three tests added with the two compiler service fixes of the same day.

## Why the tests changed

Alex was removed from this repository and receives one published revision, a value of `Fidelity.PSG.Revision`. A test can no longer give Alex a graph of the compiler service. Each test now builds its source through the compiler service as before, publishes once with `Fixtures.publish`, and gives the same revision to every consumer.

## Results

The three scopes recorded in the checkpoint at the notch reproduce exactly.

| Scope | Recorded at the notch | After the port |
| --- | --- | --- |
| KernelModule, HardwareModule | 18 of 18 | 18 of 18 |
| StringBoundary, StringComparisonWitness, ArtifactProof, MlirComponent | 48 of 54 | 48 of 54, the same six failures with the same messages |
| clef `ArrayConstructionCases` | 11 of 12 | 11 of 12, the same failure |

The complete suite was not recorded at the notch. After the port it has 482 cases. 361 pass and 121 fail.

| Cause of failure | Cases | Basis |
| --- | --- | --- |
| Recorded at the notch | 6 | The checkpoint |
| Refused by source preparation, at a call unchanged since the notch | 60 | The compiler service and the fixture code are unchanged, so the refusal is the same |
| Test is stale against a commit made before the notch | 18 | Read from source at `896ef98`, with an independent check of each |
| The refusal is now issued by publication, with a different text | 5 | The same |
| Refused by source preparation that the port added | 32 | The port |
| Regression in Alex or in Composer | 0 | None found |

The notch itself was not built and run for this comparison. The second and third rows rest on reading and on the identity of code and inputs, and a run of the notch would confirm them.

## Decisions required

### 1. Tests that gave Alex an unprepared graph

At the notch, 32 cases built a graph by hand and gave it to a Pattern without source preparation. Alex accepted it. A revision exists only through publication, and publication requires a prepared graph, so the port added preparation. The compiler service refuses these fixtures as incomplete sources.

| Test class | Cases |
| --- | --- |
| IndexSwitchTests | 10 |
| EnvironmentPatternTests | 8 |
| RawConstantMatchTests | 5 |
| ProgramValuePatternTests | 5 |
| SequenceBoundaryTests | 2 |
| EagerWitnessTests | 1 |
| WitnessArtifactTests | 1 |

Two treatments are available, and they suit different tests.

| Treatment | Suits | Where the test resides |
| --- | --- | --- |
| Build the revision from contract values | A test of how a Pattern spells a fact it is given | The Alex repository. No compiler service is involved. |
| Complete the fixture as a valid source | A test that a source construct reaches the witness intact | This repository, through real publication |

### 2. Assertions about Alex after it refused an unpublished graph

The port changed what eleven assertions examine. In each case the old test gave Alex a graph that publication had refused, and asserted that Alex emitted nothing. Alex cannot be given such a graph now, so the property holds by construction and the assertion has no subject.

| Location | Change | Kind |
| --- | --- | --- |
| `TraversalOccurrenceTests.fs:111` | removed | Five assertions deleted, one placeholder added |
| `WitnessArtifactTests.fs:230` | weakened | The backend entry is no longer exercised. The remaining assertion cannot fail. |
| `WitnessArtifactTests.fs:275` | weakened | The same |
| `LazyTransportTests.fs:221` | weakened | The count of two is now one graph published twice |
| `LazyOperandTests.fs:167` | weakened | The assertion examines an accumulator no witness touched |
| `MemoryWitnessTests.fs:93` | removed | One assertion deleted |
| `CallableOperandTests.fs:366` | weakened | The remaining assertion holds by construction |
| `RequirementTests.fs:96` | removed | Two assertions no longer run for three of six defects |
| `ZipperTests.fs:33` | weakened | The assertion reads the source graph, because a revision holds no edge set |
| `SequenceBoundaryTests.fs:99` | weakened | The same |
| `RawConstantMatchTests.fs:73` | weakened | The raw graph is now prepared, and the comment was reworded |

These were not accepted and not rewritten. The treatment proposed is to state each as a test of publication, remove the assertion that cannot fail, and name the test for what it now examines.

The two entries that read the source graph point at a gap in the contract: a revision does not carry the edge set of the graph. The contract carries three projections of it (obligation sources, demand relations, and the emission projections). Whether the revision carries the whole edge set is part of the decision on its binary form.

### 3. Refusal texts that moved

Five cases assert the text `source Numeric publication is unavailable`. Alex issued it when the numeric projection could not be read. That condition cannot occur in a revision. Publication refuses the graph first, with the text `Source emission admission:` followed by the reason.

| Test | Cases |
| --- | --- |
| `NumericOperationTests`, refusal of missing or contradictory premises | 3 |
| `NumericPublicationTests`, missing or stale numeric publication | 2 |

The expected text was left as it was. Changing it is a change to an oracle and is the owner's to approve.

## Tests that are stale for reasons unrelated to the separation

These 18 cases fail at the notch for a reason that precedes it. Each entry names the commit that made the test stale.

| Test | Cases | Cause |
| --- | --- | --- |
| `ProgramSequencePatternTests` | 6 | The fixture source is refused by numeric settlement (`CCS8403`) before any witness runs |
| `WitnessArtifactTests`, erased boundary tags | 2 | A catalog without a proof envelope is refused since `b655e38` |
| `WitnessArtifactTests`, queued globals | 1 | The witness under test returns no value at a node that numeric settlement lists as a result site |
| `ForeignDeclarationTests` | 2 | The required-proof admission of `b655e38` runs before the refusal the test expects |
| `LambdaOccurrenceTests` | 2 | The traversal has not followed references since `a3159ef` |
| `SequenceBoundaryTests`, suspension boundaries | 2 | `SeqWitness` checks the constructor origin first since `a3159ef` |
| `ProgramValuePatternTests`, deduplication | 1 | A conflicting declaration is recorded as a diagnostic since `a3159ef`, and the test expects an exception |
| `RequirementTests`, selected singleton | 1 | A constant pattern is refused without condition since `b655e38` |
| `TraversalOccurrenceTests`, match scrutinee | 1 | The same refusal |

## Two fixes made on the same day, with their tests

| Fix | File | Test |
| --- | --- | --- |
| A kernel declaration whose ingress does not settle is reported as `CCS8403` at its site. It was dropped. | clef `Nanopass/KernelDeclarations.fs`, `NativeTypedTree/NativeService.fs` | `KernelModuleTests`, a kernel declaration whose ingress does not settle is reported at its site |
| An output component with no pin is refused, as an input already was. It was dropped from the plan. | clef `Baker/Recipes/HardwareModuleRecipes.fs` | `HardwareModuleTests`, an output component without a pin cannot leave the hardware plan, two cases |

Each test was run against the old behaviour and failed, then against the fix and passed.
