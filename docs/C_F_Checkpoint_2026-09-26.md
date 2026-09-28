# Clef and Composer architecture checkpoint

Rewritten completely on 2026-09-28 between 11:15 and 11:30 EDT, and brought to the notch of 11:31 the same day: the rows of the state, of the repositories, of the commits and of the work items state the heads of the notch. It records the state of the work for the owner and architect of the compiler and for the next engineer or auditor. The previous text, state of 2026-09-28 02:00, is in the history of this file at Composer `6908759`. The design is in the documents listed under [Design authority for this work](#design-authority-for-this-work). This text points to them and does not restate them.

`work/` below is `/home/hhh/.claude/projects/-home-hhh-repos-clef/work/`, the permanent directory of briefs, gate scripts, probes and recorded results. Its `INDEX.md` lists every file. It is outside every repository. `audit/` is `/home/hhh/.codex/audits/clef-2026-09-28/`, the records of the independent auditor.

## Purpose of the present effort

Work on the language surface is paused while Alex is cleaned with every check in force. The criterion is in `clef/AGENTS.md` and in the memory notes `alex-psg-rearchitecture-goals-and-limits.md` and `stop-the-world-alex-cleanup-purpose.md`. The samples are the command-line integration tests of the compiler and a map of the language surface. They are not a parity target. No count in this document was raised by weakening a check or a test.

The samples are brought up one at a time through the entire pipeline (memory note `vertical-slices-with-reuse-dividend.md`). The narrow command-line samples establish the baseline of the proof pipeline, and for them every check the design requires is built at every lowering edge (memory note `baseline-needs-full-pipeline-per-design.md`).

## Sources of the facts in this document

| Marker | Meaning |
| --- | --- |
| Reproduced | Established by a command of this rewrite on 2026-09-28 between 11:15 and 11:30: `git`, `grep`, `jq`, `cmp`, `wc`, `diff`, the drift gate. Code anchors read with `git show <head>:<file>` at the heads below. |
| Code | A finding from reading the code, by the agent named, at the revision named. Not re-read by this rewrite unless marked "reproduced". |
| Recorded | A test or gate result recorded by the agent named, at the time named, in the file named. Not run again by this rewrite. |
| Document | Taken from the named design document, specification chapter, paper or memory note. |

This rewrite ran no build, no test and no compiler, because an implementer is building in the working trees of clef and Fidelity.PSG.

## State

| Subject | State on 2026-09-28 at the notch, 11:31 |
| --- | --- |
| Heads | clef `302322e`, Fidelity.PSG `c481cfc` (contract schema 3), Composer `b950a0d`, Alex `0ec3564`. Fourteen commits since the previous text, under [Commits since the previous text](#commits-since-the-previous-text). |
| Work in progress | None. No agent is running. Every working tree is clean except this document in Composer. |
| Suites, last record | At the located diagnostics of the participant form, recorded by their implementer: contract 91 of 91, clef 1,780 cases with 1,446 passed and 334 failed, Alex 219 of 219, Composer `tests/Alex.Tests` 303 with 293 passed and 10 failed. No failed name gained since the baseline of 2026-09-27. |
| Samples | Last run of the entire manifest: clef `26b7913`, 2026-09-28 05:09, before four clef commits. 1 of 51 compiles and runs (`01_HelloWorldDirect`). 28 reach the final graph. Details under [Samples](#samples). |
| Other programs that compile and run | The three integration checks of the literal storage rows in Composer `tests/Alex.Tests/LiteralStorageArtifactTests.fs`, and the two probe programs of that change. Each is a conditional result: the edge from MLIR to the executable is not checked. |
| Defect of clef `3f36e40` | Present at the head. Its correction is the next changeset: work item 2. |
| Owner decisions pending | The open cases of the classification of proofs, under [Open cases that await the owner](#open-cases-that-await-the-owner). The owner deferred them until the work is at a rest. |

## Repositories and working trees

Source: reproduced with `git log -1`, `git status --short` and `git diff --shortstat` at 11:17, 11:20 and 11:28.

| Repository | Head | Date of head | Uncommitted |
| --- | --- | --- | --- |
| clef | `302322e` fix(ccs): report a call whose targets the participant form cannot state as a located CCS8403 at each string borrow site | 2026-09-28 | None |
| Fidelity.PSG | `c481cfc` fix(psg): require one callee argument and one parameter at each ordinal of a call | 2026-09-28 | None |
| Composer | `b950a0d` refactor(backend): read the storage premise's cases | 2026-09-28 10:54 | This document. |
| Alex | `0ec3564` refactor(alex): spell operations one to one, return region errors, read published rows in place of type, width and structure inspection | 2026-09-28 04:38 | None |
| Fidelity.Platform | `d7cc3b7` Declare kernel transports and explicit console byte bounds | 2026-09-27 08:47 | None |
| BAREWire | `61b0bf7` Validate declared writable storage against complete native artifact regions | 2026-09-26 15:54 | None |
| clef-lang-spec | `0ad783d` Align capture, coverage diagnostics and lifetime contracts | 2026-09-26 18:35 | 17 modified files under `spec/`, 181 lines added and 135 removed, unchanged since the previous text. They predate the present work and were not reviewed for this document. |
| arxiv-papers | `daba9c6` Establish conditional conflict coloring certificates and exhaustive reference checks | 2026-09-26 15:49 | 10 modified files, 1,746 lines added and 1,711 removed, and 10 untracked paths under `research/`, unchanged since the previous text. Not reviewed for this document. |
| ship-of-theseus | `354a0f9` | 2026-09-04 08:12 | 21 files under `HelloProof`, modified before the present work, unchanged. |

The pointers into `clef-lang-spec/spec/` and `arxiv-papers/` refer to the working-tree text of those files.

## Commits since the previous text

Source: reproduced with `git log` and `git show --stat` from clef `3f36e40`, Fidelity.PSG `5476a6e`, Composer `a17795b` and Alex `9d3e87b`. Line anchors in the tables of this section are at the present heads, reproduced with `git show`. Gates: recorded by the implementer of each change, files named. Reviews: recorded by the independent auditor in `audit/`.

| Time | Repository and commit | Change |
| --- | --- | --- |
| 04:37 | clef `26b7913` | One Ingredient for the demanded inputs and the omissions of a formal |
| 04:38 | Alex `0ec3564`, Composer `6908759` | The cleanup changeset of 2026-09-27. Composer `6908759` also committed the text of this document of 02:00 and `docs/C_F_Independent_Assessment_2026-09-26.md`. |
| 06:17 | clef `2f5d078` | The proofs of a string literal created by the tier 2 nanopass at the first reachability marking |
| 08:46 to 08:47 | Fidelity.PSG `b63b0ee`, clef `d8992ca`, Composer `f048c77` | A published row for each string literal: storage materialized, or not with its omissions as premise |
| 10:06 to 10:54 | Fidelity.PSG `1169baa`, clef `f2403b7`, Composer `b950a0d` | The participant form, the storage premise and the history rows. Behaviour unchanged. |
| 10:53 to 10:54 | Fidelity.PSG `43fb0a5`, clef `b18c848` | Pairing of omissions and of call targets in the participant form |
| before 11:31 | Fidelity.PSG `c481cfc`, clef `302322e` | The two limits of the participant form are located diagnostics; the contract rule requires one argument and one parameter at each ordinal of a call. Recorded under [Located diagnostics of the participant form](#located-diagnostics-of-the-participant-form). |

### One Ingredient for the demanded inputs and the omissions of a formal

clef `26b7913`. This is the changeset the previous text described as uncommitted, unchanged: new `src/Compiler/Baker/Ingredients/FormalDemand.fs`; `stringOrigin` in `Baker/Recipes/StringComparisonRecipes.fs` and `reader` in `Baker/Ingredients/ArrayShapes.fs` read it; `omittedCalls` in `PSGSaturation/SemanticGraph/OrdinaryDemand.fs` replaced by `deferrals`; the recomputation of the demand rows before `StringBorrows.normalize` in `NativeTypedTree/NativeService.fs` removed; two tests in `tests/Clef.Compiler.Service.Tests/IntrinsicWriteCases.fs` and one in `NumericOperationCases.fs`.

Gates, recorded 2026-09-28 00:09 to 00:19 in the text of 02:00: Composer build 0 errors; clef 1,759 cases, 1,425 passed, 334 failed with the names of the baseline; Alex 219 of 219; Composer 290 of 300 with the same 10 names; borrow rows equal byte for byte for `01`, `04a`, `04c` and the probe programs.

Review: the audit (`audit/AUDIT.md` finding 3) found that `FormalDemand` returned one union of omissions apart from the omitted inputs (`FormalDemand.fs` line 17 at `26b7913`), so that the omission that is the reason for an input was lost. Corrected by the participant form below.

### The cleanup changeset of 2026-09-27

Alex `0ec3564` (19 files, 278 lines added, 236 removed) and Composer `6908759` (`src/Core/WitnessArtifacts.fs`, `src/BackEnd/LLVM/RequirementRealization.fs`).

| Change | Anchor |
| --- | --- |
| One `MemRefOp.ReinterpretCast` is written as one `memref.reinterpret_cast` | Alex `src/Alex/Dialects/Core/Serialize.fs`, `memrefOpToString` |
| A field of another element type or at a nonzero offset is an error, and is read through a view | Alex `src/Alex/Elements/MLIRAtomics.fs`, `pTypedExtract`, `pTypedInsert`, `pSameElementAtBase` |
| The tag of a match is read through the cast only from a byte buffer | Alex `src/Alex/Patterns/ControlFlowPatterns.fs`, `pBuildMultipleMatchElimination` |
| `SCFOp.For` declares its induction value as a named field | Alex `Dialects/Core/Types.fs`, `Serialize.fs`, `Elements/SCFElements.fs`, `Traversal/StaticStorageValidation.fs`, `Traversal/TransferTypes.fs`; Composer `src/Core/WitnessArtifacts.fs`, `src/BackEnd/LLVM/RequirementRealization.fs` |
| Tracing by environment and `printfn` removed | Alex `Traversal/NanopassArchitecture.fs`, `Witnesses/ControlFlowWitness.fs`, `Witnesses/LambdaWitness.fs` |
| A branch region absent from the graph or not a declared child is an error | Alex `Witnesses/ControlFlowWitness.fs`, `Witnesses/MatchWitness.fs`, `collectRegions`; test `tests/Alex.Tests/Tests/ControlFlowOccurrenceTests.fs` |
| Five uses of `findLastValueNode` removed. One remains. | Alex `Witnesses/LambdaWitness.fs` line 228 (reproduced) |
| Patterns read `Emission.Callable.ValueShapes` and `Emission.Callable.UnitNodes` | Alex `Patterns/EagerPatterns.fs`, `Patterns/EnvironmentPatterns.fs` |
| A register write is adapted by the published meet | Alex `Patterns/MmioPatterns.fs`, `pMmioIntrinsic`; tests `tests/Alex.Tests/Tests/MmioPatternTests.fs` |
| Unused statistics deleted; debt register updated | Alex `Traversal/CoverageValidation.fs`; `docs/04_Debt.md` |

Gates, recorded 2026-09-27 22:07 to 22:27 and 2026-09-28 00:09 to 00:10: Alex 219 of 219; Composer 290 of 300 with the same 10 names; Composer build 0 errors; `01_HelloWorldDirect` compiles and runs. Review: none recorded.

### The proofs of a string literal created by the tier 2 nanopass

clef `2f5d078`.

| File | What changed |
| --- | --- |
| `src/Compiler/Nanopass/NodeProofs.fs`, new | `create` receives the new nodes as a value and creates one storage, view and sentinel proof for each text of the reachable string literals among them, every reachable node of that text a participant. |
| `NativeTypedTree/NativeService.fs` lines 1023 to 1029 | `NodeProofs.create` runs after the first reachability marking, in both branches (reproduced at `b18c848`). It is not called after a fold or a later marking. |
| `Baker/Recipes/ObligationRecipes.fs`, `literalTriple` and `literalResidence` | The triple is built over every participant of the text. The `Resides` edge of a literal is a separate recipe. |
| `Nanopass/ObligationElaboration.fs` | The late pass no longer creates the triple. It adds the residence of each literal that the pool places. |
| `PSGSaturation/SemanticGraph/Types.fs` lines 207 to 221 | The comment states that the nanopass creates the proofs of string literals and that the later passes create the others (reproduced). |
| `tests/Clef.Compiler.Service.Tests/IntrinsicWriteCases.fs` | Tests of the triples at the first marking |

Gates, recorded by the implementer of this change 05:09 to 05:37 in `work/step-B1/` (`before/`, `after/`, `allgates/`, `after-g3-failed.txt`), reproduced from those files with `diff` and `cmp`:

- clef suite: the same 334 failed names before and after. The audit quotes the counts as 1,429 passed of 1,763 (`audit/AUDIT.md` line 25).
- `01_HelloWorldDirect`: ledger, both solver stages (37 `unsat` each), MLIR, artifact claims and output equal. 9 obligations at the first graph, 37 at the final graph. `Hello, World!`, exit code 0.
- HelloProof: ledger and query equal; 15 obligations at the first graph.
- `04a` and `04c`: 3 obligations more each (the triple of the literal "FAIL unused argument"): `04a` 123, `04c` 228 with 228 `unsat` in both solver stages.
- Entire manifest: every reachable string literal of every sample with a final graph is a participant of a triple after the change, in all 28.
- Ledger and query hashes changed in ten samples that fail to compile: `06`, `12`, `13`, `14`, `14a`, `15`, `17`, `18`, `21`, `22`.

Review (`audit/AUDIT.md`):

- Finding 1, reproduced by the auditor with a probe: a literal that no demanded position reads passed both solver stages and failed at the artifact stage with "Artifact claim has no unique pool origin: storage_never_demanded". Corrected by the literal storage rows below.
- Finding 7: the gate script reported exit code 0 for an executable that exited 7. The gate script was corrected (`work/vertical/results/step-B/gates.sh`, revision 6, reads the exit code directly).
- Finding 8: the ten changed hashes are renamed anchors only. After an explicit identity mapping, no ledger field, SMT operator or numeral, or obligation body differs. The gate "gate-visible identities above the first-marking maximum" was already nonempty before the change in those ten samples.
- The seam at a fold and at a later marking is not implemented. `NodeProofs.create` cannot be called again as it is: its collision handling of anchors is local to one batch (`AUDIT.md` line 90).

### A published row for each string literal

Fidelity.PSG `b63b0ee` (schema 2), clef `d8992ca`, Composer `f048c77`.

| Repository | File | What changed |
| --- | --- | --- |
| Fidelity.PSG | `src/Fidelity.PSG/Codata.fs` lines 592 to 597 | `LiteralStorage`: `Materialized of entry` or `NotMaterialized of premise` |
| Fidelity.PSG | `src/Fidelity.PSG/Integrity.fs`, `IntegrityNamed.fs`, `Revision.fs` | A rule checks each row against the pool. Schema 2. |
| clef | `PSGSaturation/SemanticGraph/StaticStringLayout.fs`, `settle` (line 88) | Writes one row for each reachable literal from the demand reading that chooses the pool (`OrdinaryDemand.tryDeferrals`, line 89). |
| clef | `Publication/RevisionPublication.fs` lines 217 to 220, `RevisionMappers.fs` | Publication copies the rows. |
| clef | `Nanopass/EnvironmentFactoryResults.fs`, `LazyFactoryResults.fs`, `SequenceFactoryResults.fs`, `SequenceAggregateValues.fs`, `SequenceRuntime.fs`, `FoldIn.fs` | Each copies the rows unchanged. |
| Composer | `src/BackEnd/LLVM/ArtifactProof.fs`, `storageOf` (line 224) | The artifact stage reads the row. A literal without a row, a row naming an entry the pool does not have, and an empty premise are errors. The receipt lists every literal without storage with its premise (`UnmaterializedLiterals`, line 590). |
| Composer | `tests/Alex.Tests/LiteralStorageArtifactTests.fs`, new | The three integration checks under [Other programs that compile and run](#other-programs-that-compile-and-run). |

Gates, recorded by the implementer 08:25 to 08:42 in `work/literal-storage/` (`comparison.txt`, `integration-before.log`, `integration-after.log`, `completion-check-before.txt`): Composer build 0 errors; clef 1,765 cases, 1,431 passed, 334 failed, no name gained or lost; contract 63 of 63; Alex 219 of 219; Composer 302 with 292 passed and 10 failed, then 303 with 293 after the third integration check; the gates of `01` and HelloProof equal; the error of `04c` equal; the receipt of `01` lists no literal without storage. Before the change, the check of a text written by a demanded call and inside an omitted actual failed by its assertion.

Review (`audit/artifact-correspondence/REVIEW.md`): the defect of finding 1 is corrected for the programs exercised. Run by the auditor on the built assemblies, with hashes: the three integration checks 3 of 3, the contract suite 63 of 63. Limit: the premise of a row is written before the passes that move an invocation and is not written again, and the integrity rules do not compare an omission with the final demand relations (`Integrity.fs` line 111 at `b63b0ee`). The implementer's finding `work/literal-storage/moved-omission/FINDING.txt` shows the row naming site 5675 at ordinal 0 where the final relation names site 5900 at ordinal 1. That program reports 5 errors CCS8403 and publishes nothing.

### The participant form, the storage premise and the history rows

Fidelity.PSG `1169baa` (schema 3), clef `f2403b7`, Composer `b950a0d`.

| Repository | File | What changed |
| --- | --- | --- |
| Fidelity.PSG | `src/Fidelity.PSG/Participant.fs`, new | `ParticipantRole` (lines 5 to 46), `Participant = { Node; Role; Ordinal; Group }` (line 53), `ParticipantEvidence`, `Pending` or `Established` (lines 62 to 64), `BorrowHistory` (67), `OrdinaryOmission` (71), `StoragePremise`, `Pending` or `Established` (81 to 83), `StoragePremiseHistory` (87). Reproduced. |
| Fidelity.PSG | `src/Fidelity.PSG/Settled.fs` lines 124 and 133 | `BoundaryByteView.Participants` and `BoundaryStringExtent.Participants` are `ParticipantEvidence`. The other boundary rows keep `Participants: Set<NodeId>` (lines 48, 61, 81, 104, 149). Reproduced. |
| Fidelity.PSG | `Integrity.fs`, `Revision.fs` line 183 | Incidence rules for the two rows and the storage premise. Schema 3. |
| clef | `Baker/Ingredients/Participants.fs`, new; `FormalDemand.fs` | The Ingredient that writes the participants. Each omitted input keeps its own omissions. |
| clef | `StringBytes.fs`, `StringBorrowRecipes.fs`, `StringComparisonRecipes.fs`, `BoundaryRecipes.fs`, `MemoryExtentRecipes.fs`, `ArrayShapes.fs`, `Types.fs`, `RevisionMappers.fs` | The forms in the compiler service. The rows are still established early, at `NativeService.fs` line 1131. |
| clef | `PSGSaturation/SemanticGraph/WitnessEmission.fs` line 82 | The literal storage rows are part of the comparison of prepared roots (reproduced). |
| Composer | `src/BackEnd/LLVM/ArtifactProof.fs` lines 238 and 291 (`b950a0d`, 10:54) | A pending storage premise raises `invalidOp`; it is not read as absent storage (reproduced). |

Gates, recorded by the implementer at 10:02 in `work/step-A2-roles/results/stage1-comparison.txt`: build 0 errors, 3 warnings; clef 1,772 cases, 1,438 passed, 334 failed; contract 78 of 78; Alex 219 of 219; Composer 303, 293 passed, 10 failed; no failed name gained; the gates of `01`, HelloProof, `04a` and `04c` equal; the error texts of `04a`, of the program of the moved-omission finding and of HelloProof equal; the node sets of all 56 borrow rows of the probe programs and samples equal, each row established; the factory program and its control unchanged. Before the change the new contract and compiler service tests did not compile against the old forms (`work/step-A2-roles/a2-1/tests-before-after.txt`, `a2-2/tests-before-after.txt`).

Review (`audit/artifact-correspondence/STAGE1-REVIEW.md`): nested omissions lost the pairing of site and actual (`Participants.fs` lines 27 and 50 at `f2403b7`); the auditor's probe on the built assembly gave equal evidence for crossed actuals. Corrected by the next change. Run by the auditor: `PublicationContractCases` 10 of 10. `A2-BASELINE-UPDATE.md` had found, on the brief, that the comparison of prepared roots omitted the literal storage rows; this change includes them.

### Pairing of omissions and of call targets

Fidelity.PSG `43fb0a5`, clef `b18c848`.

| Repository | File | What changed |
| --- | --- | --- |
| Fidelity.PSG | `Integrity.fs` lines 185 to 205 and the omission rule | An omitted actual is in the group of its omission site at the same ordinal. A callee body is in the group of its lambda. Arguments and parameters are in the group of their call, at the same set of ordinals. |
| clef | `Baker/Ingredients/Participants.fs`, `ofTargets` | The site and ordinal of an omission identify its actual. A call whose targets have different argument or parameter lists, and a target with unequal numbers of arguments and parameters, raise `invalidOp` (lines 54 and 57, reproduced). |

Gates, recorded by the implementer at 10:52 in `work/step-A2-roles/pairing/targets-comparison.txt`: build 0 errors, 3 warnings; clef 1,778 cases, 1,444 passed, 334 failed; contract 88 of 88; Alex 219 of 219; Composer 303, 293 passed, 10 failed; all gates, error texts, node sets and probes equal. Before the change 4 contract tests and 7 compiler service tests failed by their assertions (`pairing/tests-before-after.txt`).

Review (`audit/artifact-correspondence/PAIRING-CORRECTIONS-REVIEW.md`): the collisions are corrected. Two gaps: the two new errors are exceptions, not located diagnostics; the contract accepts two parameters at one call and ordinal, because it compares sets of ordinals (`Integrity.fs` line 195). The auditor's probe on the built contract returned no violation for that case. Both gaps are part 1 of the work in progress.

### Located diagnostics of the participant form

Commits: clef `302322e`, Fidelity.PSG `c481cfc`. Source of every row: recorded by the implementer of the change in `work/step-A2-roles/part1/` (`comparison.txt`, `tests-before-after.txt`, `FINDINGS.txt`), except where a row states another source. Not reviewed by the independent auditor when this was written.

| Repository | Place | What changed |
| --- | --- | --- |
| clef | `Baker/Ingredients/Participants.fs` | `TargetFailure = UnequalCounts of call * target * arguments * parameters \| DifferentLists of call`. `ofTargets` returns `Result<Participant list, TargetFailure>`. The file contains no `invalidOp` (reproduced with `grep` at the head). |
| clef | `Baker/Recipes/StringComparisonRecipes.fs`, `StringBorrowRecipes.fs` | `stringOrigin`, `validLengthStructure` and `evidence` return the failure as a value. |
| clef | `Baker/Recipes/BoundaryRecipes.fs` | Reports the failure at each borrow site and at a length comparison, as CCS8403 with the range of the site and the call named. |
| clef | `PSGSaturation/SemanticGraph/WitnessEmission.fs`, `NativeTypedTree/NativeService.fs` | The conversion to CCS8403 is in `WitnessEmission.diagnostics`, so that a test reads it. |
| Fidelity.PSG | `src/Fidelity.PSG/Integrity.fs`, `README.md` | The rule requires one occurrence in the role of an argument and one in the role of a parameter at each ordinal in the group of a call. Schema 3, unchanged. |

| Gate | Before the change | After |
| --- | --- | --- |
| Composer build | 0 errors | 0 errors (reproduced at the head, 11:30) |
| clef suite | 1,778 cases, 1,444 passed, 334 failed | 1,780 cases, 1,446 passed, the same 334 failed |
| Contract suite | 88 of 88 | 91 of 91 |
| Alex tests, Composer tests | 219 of 219; 293 of 303 | equal |
| `01_HelloWorldDirect`, HelloProof, `04a`, `04c` | — | every comparison of the gate script equal; `01` prints `Hello, World!`, exit 0 |
| Node sets of the 56 borrow rows | — | equal |

Facts found with this change:

| Fact | Source |
| --- | --- |
| A source program reaches the case of a call with two targets: `let pick flag = if flag then write else other`, called as `(pick true) "hello"`. At clef `b18c848` the compiler stopped with an `InvalidOperationException`. At `302322e` it reports CCS8403 at both borrow sites, with the call named. | Reproduced by the implementer; programs in `work/step-A2-roles/part1/two-targets-probe.fsx` |
| Whether that program compiled before clef `b18c848` is not established. If it did, the participant form reports an error for a correct program, and the form needs a group for each pair of call and target. | Not verified |
| The early pass of the string borrow writes no row at a site with such a failure and reports nothing. The path of boundary settlement derives the failure again and reports it. | Code, implementer |
| Exceptions or defaults outside the participant form, reported and not changed: `FormalDemand.reader` can stop with `invalidOp` when the demand rows are not settled, and reads `call.Arguments[ordinal]` without a check; a formal whose callers are not all known is read as without origin; `materialize` calls `invalidOp` when the comparison construction fails; `localView` returns nothing when two constructions name one view. | Code, implementer, `work/step-A2-roles/part1/FINDINGS.txt` |
| Contract rules that do not count occurrences, not changed: one omission site stated twice in one group; a second occurrence in the role of the site; the number of bodies of a lambda. | Code, implementer, the same file |

## The defect of clef commit `3f36e40`

Present at the head. Recorded by the implementer of the work in progress at 11:08 on `b18c848`: the factory program reports 3 errors CCS8403 and its control 0 (`work/step-A2-roles/results/p1-before/factory.out`). Recorded at 10:52: `04a_ProgramClosures` reports its 5 errors CCS8403 with the texts of the baseline.

The factory program is `work/step-A-review/probe/factory.fsx.template`: a callee that returns a closure, called with an omitted argument that contains a write. A callee that returns a lazy value reports the same errors (`work/step-A2-roles/FINDING-sequence-factory.txt`, the program that qualifies). No program was found for the sequence factory (same file).

Mechanism, anchors reproduced at `b18c848` unless marked:

1. The borrow rows are written at `NativeService.fs` line 1131 (`StringBorrows.normalize`), with the site of each omission among their participants.
2. `EnvironmentFactoryResults.prepare` (line 1226), `LazyFactoryResults.prepare` (line 1230) and the sequence preparation (line 1235) give the identity of a call to a `Sequential` and the call a new identity: `EnvironmentFactoryResults.fs` lines 169 to 171 (reproduced), `LazyFactoryResults.fs` lines 144 to 146 and `SequenceFactoryResults.fs` lines 425 and 426 (code, verified by the author of `work/briefs/step-A2-roles-brief.md` at `d8992ca`; the three files are unchanged since, reproduced with `git diff`).
3. The demand rows follow by recomputation at line 1252. The borrow rows do not.
4. The comparison `currentEvidence` (`Baker/Recipes/BoundaryRecipes.fs` lines 252 to 260) finds the new identity and reports the errors. The comparison is correct.

The premise of a literal storage row has the same defect: written at line 1176 (`StaticStringLayout.settle`, `Established` at line 28), not written again after line 1252 (`work/literal-storage/moved-omission/FINDING.txt`).

State of the correction: the forms are committed (the two changes above). The establishment of the participants and of the storage premises in one place after the final demand rows, with history rows and the two guards that compare the current borrow rows and storage premises with a fresh derivation, is the fourth changeset of `work/briefs/step-A2-roles-brief.md` (lines 182 to 186). It is part 2 of `work/briefs/defect-correction-part-2-implementer.md` and starts after part 1 and the owner's commit. The test for the sequence factory is not part of it.

## Components

Source: document, the text of 2026-09-27.

| Component | Repository | Role | References | Build check |
| --- | --- | --- | --- | --- |
| Clef Compiler Service with Baker | `clef` | Parses and checks source. Elaborates and saturates the Program Semantic Graph (PSG). Produces one revision. | `Fidelity.PSG`, BAREWire | Rules in `clef/AGENTS.md` |
| Published contract | `Fidelity.PSG` | Declares the types of a revision and its structural rules. | BAREWire | `build/Contract.targets`: PSG001, PSG002, PSG003 |
| Alex | `Alex` | Reads a revision and emits MLIR operations. | `Fidelity.PSG`, XParsec, FSharp.Core | `build/Boundary.targets`: ALEX001, ALEX002, ALEX003 |
| Composer | `Composer` | Host. Passes the revision to Alex, runs the solver, contains the backends and the sinks for intermediate files. | All of the above | `build/WitnessArchitecture.targets`: ARCH001, ARCH002 |

The stages of one compilation, by file, are in the text of 02:00, section "Components". The triage of an error against Alex, Baker and the contract is in memory note `error-triage-three-owners.md` and `Composer/docs/Nanopass_Incremental_Contract_Direction.md` section 8.

## Verification

### Suites

| Suite | Tree | Time, recorded by | Cases | Passed | Failed |
| --- | --- | --- | --- | --- | --- |
| `Fidelity.PSG/tests/Fidelity.PSG.Tests` | pairing corrections, committed as `43fb0a5` | 10:52, implementer | 88 | 88 | 0 |
| `clef/tests/Clef.Compiler.Service.Tests` | the same, `b18c848` | 10:52, implementer | 1,778 | 1,444 | 334 |
| `Alex/tests/Alex.Tests` | `0ec3564` against the contract of that time | 10:52, implementer | 219 | 219 | 0 |
| `Composer/tests/Alex.Tests` | `b950a0d` | 10:52, implementer | 303 | 293 | 10 |
| `LiteralStorageArtifactTests` and the contract suite | clef `d8992ca`, Fidelity.PSG `b63b0ee`, Composer `f048c77` | 08:50, auditor, built assemblies | 3 and 63 | 3 and 63 | 0 |
| `PublicationContractCases` | clef `f2403b7` | 10:08, auditor | 10 | 10 | 0 |

The 334 failed names of the clef suite are the same at every record since 2026-09-27 22:20 (reproduced with `cmp` for the lists at `3f36e40`, after the literal storage rows and at the participant form). The list is `work/step-A/gate3-failed.txt`. Its classification by error text is not started. The 10 failed names of Composer are those of `work/step-A2/baseline-g5-failed.txt`: six in `ProgramSequencePatternTests` and two in `SequenceBoundaryTests` with CCS8403 from the compiler service for the program with a sequence; `StringBoundaryTests` direction `toBytes`, "Published adaptation disagrees with its exact source numeric meet."; `StringComparisonWitnessTests` form `alias`, AX4001 at node 106 (64 bits emitted, 8 published).

`dotnet build Composer/src/Composer.fsproj`: 0 errors and 3 warnings at 10:52 (recorded). The warnings recorded before are a package advisory (NU1902, `Microsoft.Build.Tasks.Git` 8.0.0) and an empty source link, both in `Fidelity.Data`.

### Samples

The last run of the entire manifest was at clef `26b7913`, Composer `6908759`, Alex `0ec3564`, Fidelity.PSG `5476a6e`, on 2026-09-28 at 05:09, by the implementer of the literal proofs, with `work/vertical/results/step-B/manifest.sh` (`work/step-B1/before/manifest.txt`). It was run again at 05:36 on the working tree of the literal proofs (`work/step-B1/after/manifest.txt`) with the same compile results. Every statement about the samples other than `01`, `04a` and `04c` is from these runs and is older than clef `d8992ca`, `f2403b7` and `b18c848`.

| Group | Samples | Result at `26b7913` |
| --- | --- | --- |
| Compiles and runs | 1: `01_HelloWorldDirect` | 37 of 37 `unsat` in each solver stage, prints `Hello, World!`, exit code 0 |
| Final graph written, artifact stage reports an error | 1: `04c_DefaultDemand` | 0 errors from the compiler service. "Native artifact publication refused: Artifact claim admission: Unsupported required artifact typed memory operation: View" (`ArtifactProof.fs` line 201 at `b950a0d`) |
| Final graph written, compiler service reports errors | 26: `02` to `04b`, `05` to `14b`, `15_SimpleSeq`, `17` to `23` | The error count of each equals its count at `157a4bd` in [Appendix A](#appendix-a-samples), except `04a` (5, as at `3f36e40`). Reproduced from `work/step-B1/allgates/`. |
| No final graph | 23: `08a` to `08e`, `09a` to `09c`, `11a`, `11b`, `15a` to `15d`, `16_SeqOperations`, `16a` to `16h` | Fails to compile. The error texts at `26b7913` were not recorded. At `157a4bd` their error kinds are those of Appendix A. |

Recorded at each commit since, by the implementers, for `01`, `04a`, `04c`, the reduced program of `04a` and HelloProof (`work/step-A2-roles/pairing/targets-comparison.txt`, `baseline/first-errors.txt`, `baseline/errors-*.txt`):

| Program | Result at `b18c848` (recorded 10:52) |
| --- | --- |
| `01_HelloWorldDirect` | Compiles and runs. Gates equal to `d8992ca`. |
| `04a_ProgramClosures` | 5 errors CCS8403: at `src/Hardware/Descriptors.fs` line 3, "The complete string view, descriptor extent, actual/formal or intrinsic ABI evidence changed after source range settlement."; at `Console.clef` lines 27 and 34, "The complete byte-origin/formal/actual or intrinsic ABI premises changed after source numeric settlement." and "A string.Bytes borrow requires complete intrinsic write-use or local guarded comparison lifetime proofs." (`BoundaryRecipes.fs` lines 323, 260 and 400 at `b18c848`). 123 obligations. |
| `04c_DefaultDemand` | Both solver stages 228 of 228 `unsat`. Artifact stage error as above. |
| Reduced program of `04a` (`work/vertical/results/verify-04a-evidence/`) | 0 errors from the compiler service. "Native artifact publication refused: Artifact claim admission: Unsupported artifact family: writable program storage" (`ArtifactProof.fs` line 65). |
| HelloProof, from a copy of `ship-of-theseus/HelloProof/sample` | 3 errors CCS8403: at `Console.clef` line 27, "Sys.write requires a proved string.Bytes read-only borrow; this bounded slice admits only immutable program-resident string origins." and the lifetime text of line 400; at line 23, "Intrinsic/system boundary Sys.readline requires CCS/Baker intrinsic boundary settlement (Layer 1)...". 51 obligations, 15 at the first graph. |

Facts of `04a` and `04c` from their studies of 2026-09-27 and 2026-09-28 are in the text of 02:00 (section "Samples"), in `work/vertical/results/census-04a.md` and in `work/studies/sample-04c-study-result.json`. They are older than the present heads.

Earlier results of the samples:

| State | Compiled | Ran correctly | Source |
| --- | --- | --- | --- |
| Composer `d30145e`, 2026-09-26 13:44 | 21 of 48 | 21 | `docs/evidence/2026-09-26-manifest-audit.json` at that commit |
| clef `fd4ee1b`, Composer `b4f6396`, 2026-09-26 17:15 | 27 of 51 | 26 | `C_F_Completion_Ledger.md` |
| After the cleanup, evening of 2026-09-26 | 0 of 51 | 0 | Owner's baseline |
| After the separation of Alex and the contract, 2026-09-27 13:51 | 1 of 51 | 1 | Harness |
| clef `157a4bd`, 2026-09-27 22:18 | 1 of 51 | 1 | Harness |
| clef `26b7913`, 2026-09-28 05:09 | 1 of 51 | 1 | `work/step-B1/before/manifest.txt` |

The samples that compiled on 2026-09-26 compiled with decisions made in Alex. The error kinds of the run at `157a4bd` and the platform files they are located in are in the text of 02:00, section "Samples".

### Other programs that compile and run

Each is a conditional result. The receipt states the edge from MLIR to the executable as an assumption, "Clerical ELF/typed-operand extraction and compiler/backend lowering; no instruction-level semantic equivalence theorem" (`ArtifactProof.fs` line 637 at `b950a0d`), and no check replaces it.

| Program | Anchor | Result |
| --- | --- | --- |
| A literal that no demanded position reads | `LiteralStorageArtifactTests.fs` line 137 | Compiles, links and runs; the receipt states its proofs without storage and the premise |
| The same literal demanded | line 166 | Compiles, links and runs; its proofs are claims of its pool entry |
| A text written by a demanded call and inside an omitted actual | line 181 | Runs; the receipt lists the occurrence without storage and the premise |
| The two probe programs of the literal storage rows | `work/literal-storage/probe/omitted`, `probe/demanded` | Compiled with the command-line compiler at 08:25: the first prints `kept`, the second `never demanded` and `kept`, each exit code 0 (`work/literal-storage/probe-after.txt`) |

The three checks passed 3 of 3 for the implementer (08:42) and for the auditor (08:50). They are part of the Composer counts at 10:52.

### HelloProof

HelloProof (`ship-of-theseus/HelloProof`) is an oracle, not a design template. Its `run.sh` uses a Composer copy pinned on 2026-08-31 and rewrites tracked files, so it was not run. Its compile from a copy is recorded above. The comparison of its obligations with the recorded ledger (51 against 23) and its kinds are in the text of 02:00, section "HelloProof", measured at `157a4bd`.

### What the solver receives and produces

Source: reproduced on 2026-09-27 at clef `157a4bd`, in the text of 02:00. Not measured since.

| Query | Command options | `unsat` | Proof steps | `hole` steps |
| --- | --- | --- | --- | --- |
| `01_HelloWorldDirect`, 37 obligations | `--produce-proofs --proof-format=alethe` | 37 | 0, no proof printed | 0 |
| the same | `--produce-proofs --dump-proofs --proof-format=alethe` | 37 | 583 | 218 |
| the same | `--produce-proofs --dump-proofs --proof-format=alethe --proof-granularity=dsl-rewrite` | 37 | 634 | 0 |
| HelloProof, 51 obligations | `--produce-proofs --dump-proofs --proof-format=alethe --proof-granularity=dsl-rewrite` | 51 | 1,136 | 12 |

cvc5 1.3.0 is installed. No Alethe checker is on the path. Composer calls cvc5 with `--lang=smt2 --tlimit=25000` and requests no proof (`Composer/src/Core/ProofDispatch.fs` line 134, per the audit, `AUDIT.md` line 122). No checker replays a certificate.

### Drift gate

Source: reproduced. `clef/docs/fidelity/phg/drift-gate.sh` was run before and after this rewrite.

Both runs end with exit code 1 and the same five lines of retired vocabulary, none in this document: `Composer/src/BackEnd/CIRCT/HardwareRealization.fs` line 17, `clef-lang-spec/spec/error-handling.md` line 315, `Composer/samples/console/FidelityHelloWorld/11_Closures/Closures.fs` line 54, `Composer/tests/NullPollutionAudit.fsx` lines 5 and 100. The count of lines in scheduled code is 3,965 in both runs (3,963 on 2026-09-28 01:50).

## Facts found about the code since the previous text

| Fact | Anchor | Kind |
| --- | --- | --- |
| The tier 2 nanopass creates only the proofs of string literals, only at the first reachability marking. The other obligations are created by passes after saturation: `ObligationElaboration.elaborate` (line 1118), `elaborateSettled` (1177), `NumericSettlement.normalize` (1345), `BoundarySettlement.normalize` (1348), and inside range analysis (1145), memory settlement (1346) and spatial settlement (1347). | `NativeService.fs` at `b18c848` | Reproduced |
| The literal storage row and its premise are written at line 1176, before the three passes that move an invocation (1226, 1230, 1235). The premise is written `Established` there. | `StaticStringLayout.fs` line 28 | Reproduced |
| The two new errors of the participant form are `invalidOp` exceptions with node numbers. `stringOrigin` calls the Ingredient directly, and no path turns the exception into a located diagnostic. | `Participants.fs` lines 54 and 57 | Reproduced (lines); code, auditor (paths) |
| The contract rule for arguments and parameters compares sets of ordinals. Two parameters at one call and ordinal produce no violation. | `Fidelity.PSG/src/Fidelity.PSG/Integrity.fs` line 195 at `43fb0a5`; `audit/artifact-correspondence/target-position-integrity-probe.txt` | Reproduced (code); recorded, auditor (probe) |
| On the 56 borrow rows of 13 probe programs and 4 programs of the manifest and the finding: no call resolves to more than one target; 28 rows have a lambda that is the target of more than one call. The participant form cannot state the arguments and parameters of a call with two different targets. | `work/step-A2-roles/pairing/FINDING-targets-form.txt`; `CallableOrigins.fs` lines 263 to 267 | Recorded and code, implementer |
| An early reader of the incidence was missing from the census of the brief of the participant form: the alias path of `MemoryAccessRecipes` reads the storage edge `Sources` through `StringByteStorage.evidence` and keeps them in `StringByteRange`. | `Baker/Recipes/MemoryAccessRecipes.fs` line 134 at `b18c848`; `audit/AUDIT.md` finding 2 | Code, auditor; line reproduced |
| Publication still computes: foreign views and layouts (`publishForeign`), explicit demand operands (`publishDemand`), relations implied by node kinds, the obligation ledger and the solver query. | `RevisionPublication.fs` lines 120, 152, 182, 205 and 228 at `b18c848` | Reproduced; `AUDIT.md` finding 4 |
| `WitnessEmission.tryRead` is a read of a prepared projection. The previous text listed it with the computations at publication. | `WitnessEmission.fs` line 93; `AUDIT.md` finding 4 | Code, auditor |
| Eight programs were tried for the sequence factory. The pass replaced the call in each, and each reports numeric, memory and spatial publication errors, also the program without a write. No final omission relation names the moved invocation after this pass, while it does after the closure and lazy factory passes. Why is not established. | `work/step-A2-roles/FINDING-sequence-factory.txt`; the causal statement corrected by `audit/artifact-correspondence/A2-BASELINE-UPDATE.md` | Recorded, implementer and auditor |
| Anchors named from a node identity change when an earlier pass creates a node. In ten failing samples the literal proofs renamed 2 to 83 anchors each. | `work/INDEX.md`; `AUDIT.md` finding 8 | Recorded |
| No term of a solver formula names the field of the published row it was taken from. | `work/INDEX.md` | Recorded, not located |
| A factory program compiles with its callee that returns no closure; with a lazy result it reports the same three errors as with a closure. | `work/step-A2-roles/results/p1-before/factory.out`; `work/step-A2-roles/FINDING-sequence-factory.txt`, last paragraph | Recorded, implementers |

The facts of the previous text on how proofs are created, on the solver input and on the contract gaps of the write path remain in the text of 02:00, sections "How proofs are created and decided today" and "Contract gaps and reader computations on the write path". Two of them changed: the literal triples now exist at the first graph (above), and a literal now has a published storage row (`Codata.fs` line 592), which Alex does not read: `Alex/src/Alex/Witnesses/LiteralWitness.fs` line 36 still searches `pool.Entries` by node and content (reproduced).

### Places where F# decides the outcome of a proof

Anchors reproduced at `b18c848` for the first seven rows; the others are from the text of 02:00 and not re-checked.

| Location | What F# decides |
| --- | --- |
| `Baker/Recipes/BoundaryRecipes.fs` lines 264 to 286, `read` | Immutability, residence (one pool entry for each origin) and lifetime of the borrow. A failure is an error text, not a solver term. |
| `BoundaryRecipes.fs` line 340 | `Bytes.proofOutcome` decides each intrinsic write outcome before any solver runs ("The intrinsic write obligation was refuted.") |
| `Nanopass/ObligationElaboration.fs` lines 285 and 301 | Integer literal range and representation coverage: CCS8012 from an F# comparison |
| `ObligationElaboration.fs` line 349 | Real representation coverage: CCS8012 from an F# comparison |
| `Baker/Recipes/NumericCarrierRecipes.fs` line 121 | Numeric carrier coverage is created only when the F# outcome is `Proven` |
| `PSGSaturation/SemanticGraph/ProgramStorage.fs` line 122 | A reservation row exists only when `WritableStorage.reserve` returns `Ok`. No obligation states the reservation. |
| `Nanopass/ClosureEnvironmentSettlement.fs` line 38, `programBacking` | Size and alignment of a program-lifetime environment against its space |
| `BoundaryRecipes.fs` line 486; `Baker/Ingredients/Boundaries.fs` line 176 | Boundary range coverage computed in F# and written into the row |
| `NumericOperationRecipes.fs` lines 70 and 138 | `Proven` set at creation; an error text when not all are `Proven` |
| `ProgramStorageAuthority.fs` lines 68 to 75 | The program designation of a site requires exactly one candidate |
| `MemoryAccessRecipes.fs`, `ArrayMemoryRecipes.fs`, `HardwareModuleRecipes.fs`, `KernelModuleRecipes.fs` | `Proven = true`, or `demand` or `require`, before creation (code, not checked) |

The solver therefore receives no failing case from these families.

### Disagreements among the design documents

Source: document, recorded in the text of 2026-09-27, unchanged.

| Subject | What the documents state |
| --- | --- |
| Residence of a constructed string and of the `Sys.readline` buffer | `Composer/docs/PRDs/F-02-ArenaAllocation.md` line 78: `memref.alloc`, "Allocate result (heap for now, arena later)". `F-03-PipeOperators.md` line 22 and `F-04-CurryingLambdas.md` line 48: `Console.readlnFrom &arena`, while the samples call `Console.readln()`. `clef-lang-spec/spec/special-attributes-and-types.md` lines 83 to 127: the buffer is lifted to the caller's frame by inline expansion. `Fidelity.Platform/Profiles/Linux_x86_64_Default/Description.clef` lines 18 to 29: `Space = "arena"`, `Lifetime = Lifetime.Scope`. `Composer/docs/Obligation_Residency_Design.md` section 6: open. |
| Buffer of an intrinsic | `clef-lang-spec/spec/platform-bindings.md` line 375: "a scope-bounded stack array or program-lifetime static storage"; lines 34 to 55 type the buffer `array<byte, 'n, Stack>`. A heap-resident constructed string reaches `Sys.write` through `Console.write`. |
| `Sys.readline` | Not declared in the `Sys` module of `platform-bindings.md` (lines 34 to 55). `Console.clef` line 23 calls it. |
| `Console.write` as `inline` | `platform-bindings.md` line 330 writes `let inline write`. `clef-lang-site/hugo/content/docs/design/structure-and-performance/getting-inline.md` states that `inline` on it is error CCS2001. The platform library defines a function. |

## Differences between the code and the design documents

Anchors at `b18c848`, reproduced unless marked. Rows 1 to 9 are taken from the previous text with their anchors updated; rows 10 to 14 were found since.

| No. | Code location | What the code states or does | Design document and section |
| --- | --- | --- | --- |
| 1 | `NativeService.fs` lines 1118, 1145, 1177, 1345 to 1348 | Every obligation other than the proofs of a string literal is created by a pass after saturation. The comment of `Types.fs` lines 216 to 221 now states this as the present state. | `Composer/docs/Obligation_Residency_Design.md` section 3, "Elaboration"; the owner's statement that every tier 2 proof is created in the nanopass (under [Decisions made](#decisions-made)) |
| 2 | `BoundaryEmission.fs`, `project`, read at publication through `WitnessEmission.tryRead` (`RevisionPublication.fs` line 198) | The previous text: groups the calls and checks the four ordinals of each write proof when publication reads the projection. The audit: `tryRead` is a read of a prepared projection (`AUDIT.md` finding 4). The two sources disagree; not resolved here. | `clef/AGENTS.md`: "Publication copies rows that Baker wrote. A computation performed at publication is debt owed to a Baker recipe." |
| 3 | `BoundaryRecipes.fs` lines 264 to 286 and 340 | Immutability, residence and lifetime of the borrow are F# checks. `Bytes.proofOutcome` decides each outcome before any solver runs. | `clef-lang-spec/spec/program-hypergraph.md` section 2, row "Participant roles and evidence", and section 4. `arxiv-papers/decidable-by-construction.md` 5.3.1. |
| 4 | `BoundaryRecipes.fs` lines 264 and 281 | Only string literals are origins, each with exactly one "program-resident" storage entry. The phrase occurs in no design document. | `Composer/docs/Closure_Settlement_Contract.md`, row "Input borrow" |
| 5 | `Fidelity.PSG/src/Fidelity.PSG/Settled.fs` lines 48, 61, 81, 104, 149 | The byte view and the extent rows have the participant form. The other boundary rows still keep an untyped set of participants. | `program-hypergraph.md` section 7 item 2: "A hyperedge SHALL retain the enumerated positions, roles, order, and multiplicity required by its interpretation." |
| 6 | `EnvironmentFactoryResults.fs` line 171, `LazyFactoryResults.fs` line 146, `SequenceFactoryResults.fs` line 426; `NativeService.fs` lines 1131, 1176, 1252 | Resident borrow rows and storage premises that name a moved invocation are not preserved or established again. Only the demand rows are recomputed. | `clef/docs/fidelity/Baker_Saturation_Architecture.md` section 3, line 223: "A pass scheduled after range or placement must preserve or recompute the appropriate facts explicitly". `program-hypergraph.md` section 3 item 1 and section 5.1. |
| 7 | `ClosureEnvironmentSettlement.fs` line 38, `ProgramStorage.fs` line 122, `ProgramStorageAuthority.fs` lines 68 to 75 (the last not re-checked) | F# decides the capacity, the alignment and the program designation of a program-lifetime environment before any obligation exists. | `decidable-by-construction.md` 5.3.1. `Closure_Settlement_Contract.md` lines 108 to 110. |
| 8 | `ProgramStorage.fs` line 122 and the graph of `04a` (recorded, census of 2026-09-28 00:04) | No obligation states the layout or capacity of writable program storage. The environment allocations have no `Resides` edge. | `program-hypergraph.md` section 6, rows "Obligation residence" and "Platform residence" (lines 129 and 130). `program-structure-and-execution.md` lines 192 to 194. |
| 9 | `OrdinaryDemand.fs`, `analyze`, and the graph of `04c` (recorded, study of 2026-09-27) | No demand relation names a binding. The witnessed MLIR of `04c` evaluates its bindings eagerly. | `clef-lang-spec/spec/expressions.md` lines 2862 to 2865: "Merely binding, passing or capturing that computation SHALL NOT force it". |
| 10 | `RevisionPublication.fs` lines 120, 152, 182, 205 and 228 | Publication computes foreign views, demand operands, implied relations, the obligation ledger and the solver query. | `clef/AGENTS.md`, as in row 2 |
| 11 | `Participants.fs` lines 54 and 57 | Two errors of a source relation are exceptions, not located diagnostics. | `program-hypergraph.md` section 3 item 4: "A known contradiction SHALL be diagnosed under Conformance §5". `clef/AGENTS.md`: "Failures must surface and be repaired at the owning source contract." |
| 12 | `Integrity.fs` line 195 | The rule compares sets of ordinals, so the multiplicity of occurrences at one position is not checked. | `program-hypergraph.md` section 1 item 4: "A relation SHALL preserve source order and multiplicity unless its declared interpretation justifies a permutation or identifies repeated occurrences." |
| 13 | `MemoryAccessRecipes.fs` line 134 | An alias of `s.Bytes` reads the early storage `Sources` and keeps them in a later fact (code, auditor). | `program-hypergraph.md` section 3 item 1: "Changed premises SHALL cause dependent conclusions to be reconsidered or invalidated." |
| 14 | `Fidelity.Platform/Profiles/Linux_x86_64_Default/Description.clef` line 56 and the `EnvironmentResidence` relations of `04a` (not re-checked) | Program-lifetime writable storage is placed in the declared space `data`. | `clef-lang-spec/spec/closure-representation.md` lines 113 and 118, "`.bss`-class". A difference in wording. |

## Work items, in order of dependence

Source: `work/INDEX.md`, "Work in order, from here", corrected with the records named. Design of each item: [Design authority for this work](#design-authority-for-this-work).

| No. | Work | Owner | Repositories | Gates | State | Blocked by |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Two gaps of the participant form: the two errors of `Participants.fs` become located diagnostics; the contract rule requires one argument and one parameter at each call and ordinal | clef, Fidelity.PSG | clef, Fidelity.PSG | `work/briefs/defect-correction-part-2-implementer.md`, "Gates of part 1": build, the four suites without a gained failed name, `01` gates equal and its run, the node sets of the borrow rows equal, factory 3 errors and `04a` 5 | Committed: clef `302322e`, Fidelity.PSG `c481cfc`. Records in `work/step-A2-roles/part1/`. | Nothing |
| 2 | Establishment of the participants and the storage premises in one place after the final demand rows, the history rows, and the guards that compare current evidence only. Corrects the defect of `3f36e40`. | clef, one test in Composer | clef, Composer | `work/briefs/step-A2-roles-brief.md` lines 184 to 186: the factory program compiles with 0 errors; `04a` reports none of its 5 errors and its first error is at the artifact stage; `01` and HelloProof gates equal | Not started. It is the first work after this notch. The sequence factory is not covered. | Nothing |
| 3 | The Checkpoint brought to the state after item 2 | Coordinator | Composer | `work/briefs/checkpoint-update-2026-09-28.md` as the form | Done for the notch of 11:31. To be done again after item 2. | Item 2 |
| 4 | The remaining tier 2 kinds created by the nanopass, the seam at a fold and a later marking, identities of anchors from the text alone, and removal of the places where F# decides an outcome | clef, with Fidelity.PSG, Alex and Composer | clef, Fidelity.PSG, Alex, Composer | `work/briefs/step-B-brief.md` section 7 | Its first changeset is committed (`2f5d078`). The rest must be read again against the owner's statement that every tier 2 proof is created in the nanopass. Whether the literal storage rows complete its changeset "artifact claims from the pool" is not verified. | Item 2 for the kinds that read participants |
| 5 | The storage family of `04a`: the environment a factory returns, its layout and capacity obligations, `Resides` relations, coverage of every use, backend claims for writable program storage | Fidelity.PSG, clef, Alex, Composer | the same | `04a` and its reduced program compile, pass both solver stages and the artifact stage, and print their manifest output | Not started. `work/briefs/sample-04a-family-brief.md` is not usable as written: three major issues of its second verification are not corrected (`work/vertical/results/verify-04a-architecture-2.md`); the audit adds the population of candidates (`AUDIT.md` finding 5). | Item 2. The open case of the lifetime coverage of a closure environment. |
| 6 | The re-check at the edge from MLIR to the executable, for `01` first | Composer backend | Composer | Every property of the receipt checked at the edge; the assumption at `ArtifactProof.fs` line 637 removed | Not started. No brief. | Nothing recorded |
| 7 | The first tier 3 law, established in Rocq, its proposition as a typed quotation | clef, Fidelity.PSG, Composer | the same | Law checked in Rocq; instance records its parameters, participants and discharged premises | Not started. No brief. | Item 4 |
| 8 | Family of `04c`: demand of bindings first, then the cell, then storage in an activation | clef, Fidelity.PSG, Alex, Composer | the same | `04c` prints its manifest output | Parked. `work/briefs/sample-04c-backend-brief.md` found not sound. | Items 2 and 4 |
| 9 | Slice of `02_HelloWorldSaturated`: constructed string in the declared heap space with its release, `Sys.readline` settled against the platform declaration; then `03`, `04`, HelloProof | clef, Fidelity.Platform | clef, Fidelity.Platform | `02`, `03`, `04` and HelloProof compile and run | Parked. `work/briefs/slice-02-brief.md` found not sound. | Item 4 |
| 10 | Re-inspection of the Alex Elements, Patterns and Witnesses on the write path; `LiteralWitness.fs` reads the literal storage row in place of its search | Alex | Alex | Alex suite, samples unchanged | Not started | Item 2 |
| 11 | Removal of each remaining decision in Alex, silent failures first; each computation at publication moved to a Baker recipe | Baker, Alex | clef, Alex | Suites | Not started | In parallel with item 10 |
| 12 | Steps 1 to 7 of the plan for the incremental build | As listed there | clef, Fidelity.PSG, BAREWire, Alex, Composer | As listed there | Not started. The audit recommends settling semantic completeness before freezing the binary layout (`AUDIT.md` line 132). | Node identity and the binary layout first |
| 13 | Vocabulary: identifiers and documents that use "refuse" and "refusal" (type `Alex.Generation.Refusal`, `Fixtures.entryRefusal`, `PublicationRefusalTests.fs`, `Alex/docs/05_Tests.md`, `Alex/docs/04_Debt.md`, `Composer/docs/Alex_Tests_Port_2026-09-27.md`, `Composer/tests/Alex.Tests/README.md`, `Fidelity.PSG/README.md`, test names in `Composer/tests/Alex.Tests`, the helper `admitted` in `IntrinsicWriteCases.fs`) | Owner of each file | Alex, Composer, Fidelity.PSG, clef | Suites | Not started | Nothing |
| 14 | Alex test expansion, move of `Composer/tests/MemoryIndexRegression.fsx` and `StaticStorageRegression.fsx`, build check tests for `Alex/build/Boundary.targets` | Alex | Alex, Composer | Alex suite | Started and stopped before 2026-09-27. No partial change is in the repositories. | Nothing |
| 15 | The seven Composer test programs not run, and the classification of the 334 clef failures by error text | Composer, clef | Composer, clef | Recorded first error of each | Not started | Nothing |
| 16 | The ship-of-theseus working tree | Owner | ship-of-theseus | None | Uncommitted | The owner's choice to keep, restore or re-record |

Completed since the previous text: the commits of the cleanup changeset and of the Ingredient for demanded inputs and omissions (items 1 and 2 of the previous text), and the commit of `docs/C_F_Independent_Assessment_2026-09-26.md` (in Composer `6908759`). Device execution is unchanged. HelloNappy is not restored.

## Decisions made

Source: the owner's words, in the memory notes named. Each line quotes the owner.

### 2026-09-27

| Subject | The owner's words | Memory note |
| --- | --- | --- |
| Tier 3 law as a typed quotation | "use quotation for tier 3 and see how that tracks. This is good architectural experiment!" | `vertical-slices-with-reuse-dividend.md` |
| Residence of the constructed string of `02` | "The point of this is to choose the appropriate form and for it to be deliberate. This isn't a performance test but the reflex in this simple case is heap." | the same |
| Alethe from cvc5, no Carcara | "use `cvc5 --produce-proofs --proof-format=alethe input.smt2 > proof.alethe` if you can. I'd prefer to not add Carcara if at all possible." | the same |
| Saturation is not a fallback for node-level proofs | "I'm not really comfortable using saturation as a fallback for proof obligations." | `obligations-born-with-their-structure.md` |
| Tier 2 in a separate nanopass | "It's possible that cross-applying node-level (tier 2) proofs are applied in a separate nano-pass but immediately following the creation of the nodes in scope." | the same |
| Proofs for reachable nodes only | "Yes proofs are for reachable nodes only." | the same |
| The event that creates a proof | "As soon as the user adds code that 'pulls the thread' to make something that *was* unreachable part of the active compute graph - that is when you build the proofs in context for its use." | the same |
| Lemma libraries that parallel source libraries | "that's an open issue that - at least for tier 2 shouldn't need to be answered. I was always thinking that was at most a tier 3 if not tier 4 concern" | the text of 2026-09-27 |
| Three owners of an error | "each new error names *either* a witness that is missing due to a conflated transform mixed into it ... AND/OR - the possibility that PSG saturation/elaboration is incomplete ... There's also the possibility that the contract in Fidelity.PSG is incomplete or incorrect in some way." | `error-triage-three-owners.md` |
| The Checkpoint is state, not design | "I fear that the checkpoint is becoming a new design document. This is pretty much laid in in design docs" | `checkpoint-is-state-not-design.md` |

### 2026-09-28: the six answers

| Question | The owner's words | Memory note |
| --- | --- | --- |
| 1. Roles in the contract and a relation that follows a moved invocation | "agreed with your recommendation". The recommendation: roles enter the contract now, as one participant form with role and ordinal; the participants of a relation are established in one place after the demand rows are final; no move protocol in the passes. `work/briefs/step-A2-roles-brief.md` lines 13 and 16 quote two sentences of that recommendation as the owner's. | `vertical-slices-with-reuse-dividend.md` |
| 2. Foundation of the first tier 3 laws | "... I'm leaning toward Rocq for all of it now tier 2, but that's still in the 'architectural direction concept' phase. I'm not unhappy with CVC5 and I like alethe but Rocq figures so prominently I like the idea of 'one stop shopping', so the answer to question 2 is yes for Rocq." | `rocq-foundation-direction.md` |
| 3. Backend claims for writable storage, now or after the incremental build | "Now." | `vertical-slices-with-reuse-dividend.md` |
| 4. Implementers on uncommitted changesets | "everything is committed so proceed." | the same |
| 5. The edge from MLIR to the executable | "I'm not sure of the question other than the design has settled this and we need this full pipeline to be settled for the design for these narrow CLI cases to establish a baseline." The design decides: `conformance.md` section 6. | `baseline-needs-full-pipeline-per-design.md` |
| 6. The rule that classes a proof | "Structural, but if you need a guide on this, as this is new reading, go back to the DBC whitepaper *and* review the DBC research in the research folder ... If after triangulating that with the clef-lang-spec and clef-lang-site you still come up unclear as to how to proceed, stop and ask." | `vertical-slices-with-reuse-dividend.md` |

### 2026-09-28: later statements

| Subject | The owner's words | Memory note |
| --- | --- | --- |
| Place of creation of a tier 2 proof over a relation | "I always imagined tier 2 in the nanopass. Period. If it's scoped that's when it's dispatched. I may be talked out of that by demands of the implementation, but that is my perspective now." | `obligations-born-with-their-structure.md` |
| "Is a proof over an operation and its operands node-level or a relation?" | "Second bullet - depends on the scope of the operation. (such as a delimited continuation or branch)" | the same |
| Plan of record for cvc5 and Rocq | "My original conceit was the CVC5 is well suited to the QF proofs that are decidable in tier 2 and may help with their 3 as well - fast, small and statically bindable in the future. Rocq I was seeing as 'callable' from the outside as an separate, distinct authority - my TCB. That may change, but that was the original plan." | `rocq-foundation-direction.md` |
| The open problem of proof | "The architecture documents already allow Rocq to justify reusable rules and check imported evidence while cvc5 handles supported arithmetic instances. The material gap is connecting a checked formula back to the program facts it claims to establish." | the same |
| The two generator scripts | "if it's scaffolding that's eventually removed once the full structure is in place, I'm all for it. I just don't want the entire apparatus to hinge on an F# script." | `answer-the-question-asked-no-unrequested-artifacts.md` |
| .NET reflection in that scaffolding | "... I don't have any issue on it being used at-arms-length for the purposes of .NET hosted 'scaffolding' but the limitation is to ensure that it remains something separate and not something that corrupts the architect[ure] of Clef and Fidelity Framework ..." | the same |
| No unrequested artifacts | "I'm not interested in stopping the work, but I didn't ask for a guide and didn't see one as part of the plan." | the same |
| Working files | "If there's something structural in your tmp working space you need to move it up into a place that's more permanent. You can't rely on /tmp/ paths to be there next time you pick up this work." | `working-files-permanent-location.md` |
| Direction of the work, after the owner asked how close the samples are | "I have noted closure movement work and that is absolutely critical. So stay with the integrity that is being embedded into a strict compute and proof resolution model in Baker and CCS." | `vertical-slices-with-reuse-dividend.md` |
| Labels in reports | "What is T1-T4? I'm not familiar?" | `report-in-plain-terms-with-pointers.md` |

The lifetime coverage of a closure environment is not answered. The owner deferred the other open cases until the work is at a rest.

## Choices made to proceed

These were decided by the coordinator or an implementer from the design, the code or an oracle, or taken from the audit. They are not decisions of the owner and are open to revision.

| Choice | Basis | Anchor |
| --- | --- | --- |
| One proof for the text of equal string literals, every node with that text a participant; the identity from the text alone | The oracle of HelloProof; not asked again | `vertical-slices-with-reuse-dividend.md`; `NodeProofs.fs` lines 11 to 15 |
| The program-lifetime environments of `04a` reside in `data` | The platform profile names it | `Description.clef` line 56; difference 14 |
| A literal without storage is a published row with its premise, and the artifact stage reads it; no unmatched anchor is skipped | Audit finding 1 | `Codata.fs` line 592; `ArtifactProof.fs` line 224 |
| The participant evidence is published with its status, `Pending` or `Established`, and nothing is published pending | `program-hypergraph.md` section 2, row "Participant roles and evidence" | `work/briefs/step-A2-roles-brief.md` lines 24 and 25, rows "Contract form" and "Storage premise" |
| Tests of the compiler service's own rows and diagnostics in `IntrinsicWriteCases.fs` | The memory note on test homes names no home for them | the same brief, line 23, row "Test homes" |
| The establishment step does not include a test of the sequence factory | No qualifying program was found. The coordinating agent made this choice on 2026-09-28 and reported it to the owner, who stated no objection. It is not a decision of the owner. The audit records it under its own heading. | `work/step-A2-roles/FINDING-sequence-factory.txt`; `audit/artifact-correspondence/A2-BASELINE-UPDATE.md`, "Owner's sequence coverage exception" |
| The division of work among Baker, cvc5, Rocq, Fidelity.PSG, Alex and the backend | The audit's recommendation, passed on by the owner without objection | `rocq-foundation-direction.md`, "Recommendation of the independent audit" |
| The working answers to the open cases | The audit | `audit/AUDIT.md` lines 92 to 108 |
| Gate comparisons independent of node numbering and order | Anchors change when a pass creates a node earlier | `work/vertical/results/step-B/gates.sh` and `manifest.sh`, revision 6 |

## Open cases that await the owner

Source: the cases the reading of the DBC sources left open, `work/vertical/results/dbc-reading-notes.md` section 8, with the statements for each answer. The working answer of each is the audit's (`audit/AUDIT.md` lines 96 to 108), not the owner's. Answered by the owner and not listed: the place of creation of a tier 2 relation (section 8, first case) and the class of a proof over an operation and its operands (second case).

| Case | Audit's working answer |
| --- | --- |
| A declared fact used as a term (ABI, capacity, layout): does the proof stay node-level or does the declaration become a participant? | A local judgment can cite a declaration as a versioned premise. Joint allocation fit stays joint. |
| Residence (`Resides`): tier, class, place of creation | A declared-authority relation with no solver. Baker writes the selection; the nanopass creates separate adequacy obligations. |
| Lifetime coverage of every use, retirement and release, the case of a closure environment included | Split: finite containment and order leaves tier 2, a reusable resource or retirement theorem tier 3, a relation between realizations tier 4. |
| Layout of a closure environment | Slot bounds can be local tier 2. Aggregate extent, disjointness, capture order and site correspondence keep the joint relation. |
| "Storage at one site is formed at most once" | Stated once per initialization, activation, binding instance or frame; arithmetic leaves may be tier 2. |
| A strictness obligation | Separate explicit demand from moving evaluation earlier. Registered rules and their arithmetic leaves; otherwise the suspension stays. |
| A refuted outcome computed by synthesis (CCS8012; `BoundaryRecipes.fs` line 340) | Keep the obligation and its disposition; generate failing well-formed instances for the arithmetic families checked by cvc5. |
| A proof whose subject is a set of nodes (the triple of equal texts; the count bound over every origin of a formal) | Share content arithmetic where its meaning permits, keep every occurrence; "every origin" needs a complete scoped collection. |
| A loop trip-count certificate | Certificate arithmetic tier 2; a reusable termination law tier 3. |
| Tier and method of the re-check at the edge from MLIR to the executable (that the check is required is settled) | Per property: extents and offsets by arithmetic checks; startup order by control-flow correspondence; execution refinement tier 4. |
| Which statement decides the tier where the paper and the specification differ | The normative domain contract for semantics, the owner's decisions for architecture. |

## Debt that remains

### In Alex

Source: `Alex/docs/04_Debt.md`, sections "Owed by Alex", "Owed by the contract" and "Retired". Alex is unchanged since `0ec3564`. The measures of the text of 02:00 apply: 57 lines with `failwith` or `invalidOp`, 128 lines of mutable state, 229 uses of `NodeId.value` in `Traversal/Values.fs`, one `Guid.NewGuid`, CIRCT operations emitted in Alex, three serializer decisions, one raw text operation, one structure search (`LambdaWitness.fs` line 228), the match elimination built in a Pattern, the silent failures of `Composer/docs/C_F_Independent_Assessment_2026-09-26.md` section 5.6. `LiteralWitness.fs` line 36 searches the pool where a published row exists.

### Outside Alex

| Item | Location |
| --- | --- |
| Computation at publication | `RevisionPublication.fs` lines 120, 152, 182, 205 and 228 (difference 10) |
| Projection readers that compute | `CallableEmission`, `CallableIngress`, `OrdinaryDemand`, `StorageWitness`, `Meets`, `StringByteStorage`, `MemoryPublication`, `SpatialPublication`, `BoundaryEmission` (text of 2026-09-27; `WitnessEmission.tryRead` is disputed, difference 2) |
| Process-wide caches | `ConditionalWeakTable` in 15 files under `clef/src/Compiler` (2026-09-27) |
| JSON through .NET libraries | `System.Text.Json` in 9 files under `Composer/src` and 1 under `clef/src` (2026-09-27) |
| Backend reads operation values; platform facts read again from declarations | `Composer/src/BackEnd`, `Core/WitnessArtifacts.fs`; `CompilationOrchestrator.fs`, `BackEnd/MCU/Target.fs`, `BackEnd/MCU/XtensaTarget.fs` |
| The assumption at the edge from MLIR to the executable | `ArtifactProof.fs` line 637 (work item 6) |
| Revision identity and the rewrite record | The revision has schema and producer, and no accepted-revision identity (`program-hypergraph.md` section 5.1) or implementation epoch (`Alex/docs/02_Revision_Contract.md` line 63). `AUDIT.md` line 132. |

### The two generator scripts

`clef/tools/PSGContract/GenerateMappers.fsx` writes `clef/src/Compiler/PSGSaturation/Publication/RevisionMappers.fs`. `Fidelity.PSG/tools/GenerateIntegrity.fsx` writes `Fidelity.PSG/src/Fidelity.PSG/IntegrityNamed.fs`. Both are run by hand at development time, by .NET reflection over compiled assemblies (reproduced: both files exist). No compilation of a Clef program runs a script. They are scaffolding for the revision as a value in memory and are removed when the binary layout of the revision declared with BAREWire exists (`Alex/docs/02_Revision_Contract.md`). No new mechanism depends on them.

### Open failures from the notch

| Test | Error | Correction |
| --- | --- | --- |
| clef `ArrayConstructionCases`, "Unforced unused construction retains lazy default without demanding writable storage" | `CCS8403`: a dynamic array requires one declared writable stack space | Correct the demand inventory in its source owner. |
| Composer `StringBoundaryTests`, `toBytes` | "Published adaptation disagrees with its exact source numeric meet." | Publish the value node and the numeric operand of the store. |
| Composer `StringComparisonWitnessTests`, `alias` | `AX4001`: emitted 64 bits, published 8 bits | Settle the adaptation at the sequence boundary in Baker. |

## Plan for the incremental build

Source: the text of 2026-09-27, unchanged. Reference: `Composer/docs/Nanopass_Incremental_Contract_Direction.md` sections 2.2, 2.5 and 2.6; memory note `psg-revision-contract-direction.md`.

| Step | Deliverable | Owner |
| --- | --- | --- |
| 1 | Node identity derived from source; region table with an identity hash and a content hash for each declaration | Compiler service |
| 2 | Binary layout of the revision declared with BAREWire | `Fidelity.PSG`, BAREWire |
| 3 | One generated read-only reader library | `Fidelity.PSG` |
| 4 | Witness units in the revision | Open question below |
| 5 | Comparison of two revisions by region identity and content hash | Baker selects, Alex compares |
| 6 | One MLIR segment and one object for each unit, linked with LLD | Composer backend |
| 7 | Sinks in separate processes | Composer |

The acceptance of each step, and five questions recorded with it, are in the text of 02:00, section "Plan for the incremental build". None of the questions was answered. They block only steps of this plan.

## Design authority for this work

| Subject | Document | Section |
| --- | --- | --- |
| The four tiers of proof | `arxiv-papers/decidable-by-construction.md` | 5.3, "The Graduated Verification Model" |
| Reusable laws, and the typed quotation as one form of a law | `arxiv-papers/decidable-by-construction.md` | 5.3.1 |
| Certificates and their reconstruction in another system | `arxiv-papers/decidable-by-construction.md` | 5.3.3 |
| Synthesis in the compiler service, check by the solver | `arxiv-papers/research/DBC/synthesis-versus-check-at-tier-2.md` | Entire note |
| Evidence as a derivation | `Composer/docs/Proof_Composition_Architecture.md` | "Evidence is a derivation, never a new axiom" (line 49) |
| Node coeffect and joint relation, roles, order and multiplicity, sound inference, emission transport | `clef-lang-spec/spec/program-hypergraph.md` | Introduction, sections 1, 3, 5, 5.1 and 7 |
| Discharge of obligation residence and platform residence | `clef-lang-spec/spec/program-hypergraph.md` | 6, rows "Obligation residence" and "Platform residence" (lines 129 and 130) |
| Diagnosis of a known contradiction | `clef-lang-spec/spec/conformance.md` | 5 |
| Preservation of a property through lowering | `clef-lang-spec/spec/conformance.md` | 6 (line 65) and 6.1 |
| Integrity of a closure through lowering, program-lifetime storage | `clef-lang-spec/spec/closure-representation.md` | 3.3 (lines 113 to 118) and 11, paragraph 3 (line 298) |
| Startup evaluation of module bindings | `clef-lang-spec/spec/program-structure-and-execution.md` | Lines 171 to 212 |
| Default demand | `clef-lang-spec/spec/expressions.md` | Lines 2862 to 2885 |
| Obligations as graph citizens | `Composer/docs/Obligation_Residency_Design.md` | 3 |
| Ingredients, recipes, fan-out and fold-in, reusable graph protocols, preservation after a later pass | `clef/docs/fidelity/Baker_Saturation_Architecture.md` | 2, 2.2 and 3 (line 223) |
| The witness boundary | `Composer/docs/Thin_Middle_End_Design.md`, `Composer/docs/Alex_Architecture_Overview.md`, `clef-lang-spec/spec/backend-lowering-architecture.md` | Entire documents |
| The contract and its version | `Fidelity.PSG/AGENTS.md`, `Fidelity.PSG/README.md`, `Alex/docs/02_Revision_Contract.md` | Entire documents |
| The borrow through a formal, joint storage proof | `Composer/docs/Closure_Settlement_Contract.md` | Table of joint relationships, row "Input borrow", and lines 108 to 110 |
| Proof conditions of a closure | `Composer/docs/PRDs/C-01-Closures.md` | 14.4, lines 360 to 364 |
| Placement discipline and certificate routes | `Composer/docs/Lattice_Integration.md` | Lines 170 to 174 and 190 |
| The incremental build | `Composer/docs/Nanopass_Incremental_Contract_Direction.md` | 2.2, 2.5, 2.6 and 8 |
| The owner's statements on the creation of proofs, their classes and the foundation | Memory notes `obligations-born-with-their-structure.md`, `rocq-foundation-direction.md` | Entire notes |

## Not verified

- Every suite and gate count of this document: recorded by the implementers or the auditor, not run by this rewrite.
- The content of the working trees of clef and Fidelity.PSG at 11:28.
- The 48 samples other than `01`, `04a` and `04c` after `26b7913`. The error texts at `26b7913` of the 23 samples without a final graph.
- Whether commit `2f5d078` equals the working tree on which the manifest after the literal proofs was measured at 05:36.
- The counts of the clef suite at the literal proofs (1,763 cases, 1,429 passed) are quoted from the audit; the implementer's file of that run contains the failed names only.
- The disagreement on `WitnessEmission.tryRead` (difference 2).
- The anchors of the last four rows of the table of F# decisions, and `ProgramStorageAuthority.fs` in difference 7, at `b18c848`.
- The facts of the studies of `04a` and `04c` at the present heads.
- Whether the owner agrees with the exclusion of the test of the sequence factory. The owner stated nothing on it.
- Whether the literal storage rows complete the changeset "artifact claims from the pool" of `work/briefs/step-B-brief.md`.
- The content of the uncommitted changes in clef-lang-spec and arxiv-papers.
- The solver and certificate measurements since 2026-09-27.

## Appendix A. Samples

Source: recorded. The run of 2026-09-27 22:10 to 22:18 at clef `157a4bd`; the column `26b7913` from `work/step-B1/before/manifest.txt` and `allgates/` (reproduced: "final graph" means the compile wrote `05_psg2.json`; the count is the number of lines with an error CCS in the compile log). The column 2026-09-26 is the result at Composer `d30145e`. Error kinds as named in the text of 02:00, section "Samples". Location: "platform" is a file of `Fidelity.Platform`, "sample" is the sample source, "none" is an error with no source location.

| Sample | 2026-09-26 | At `157a4bd` | At `26b7913` | Error kinds at `157a4bd` | Location |
| --- | --- | --- | --- | --- | --- |
| `01_HelloWorldDirect` | Compiled and ran | Compiles and runs | Compiles and runs | None | None |
| `02_HelloWorldSaturated` | Compiled and ran | 3 errors | final graph, 3 | boundary: readline, boundary: string bytes | platform |
| `03_HelloWorldHalfCurried` | Compiled and ran | 3 errors | final graph, 3 | boundary: readline, boundary: string bytes | platform |
| `04_HelloWorldFullCurried` | Failed to compile | 3 errors | final graph, 3 | boundary: readline, boundary: string bytes | platform |
| `04a_ProgramClosures` | Not selected | 2 errors | final graph, 5 | boundary: string bytes | platform |
| `04b_DimensionalClosures` | Not selected | 4 errors | final graph, 4 | numeric: real operation, settlement domain absent | none, sample |
| `04c_DefaultDemand` | Not selected | 2 errors | final graph, 0; artifact stage error | boundary: string bytes | platform |
| `05_AddNumbers` | Compiled and ran | 257 errors | final graph, 257 | boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent | none, platform, sample |
| `06_AddNumbersInteractive` | Failed to compile | 366 errors | final graph, 366 | boundary: readline, boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent | none, platform, sample |
| `07_BitsTest` | Compiled and ran | 85 errors | final graph, 85 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform |
| `08_Option` | Compiled and ran | 109 errors | final graph, 109 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `08a_OptionDefaults` | Failed to compile | 132 errors | no final graph | callable, numeric: carrier, range not observable, record field, settlement domain absent | none, sample |
| `08b_OptionDefaultWith` | Failed to compile | 119 errors | no final graph | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `08c_OptionAlternatives` | Failed to compile | 118 errors | no final graph | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `08d_OptionIteration` | Failed to compile | 141 errors | no final graph | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `08e_OptionFolds` | Failed to compile | 1 error with no code | no final graph | other: "Placement: the capture 'payload' of the bare integer kind has no source node whose held width the slot can read" | none |
| `09_Result` | Compiled and ran | 109 errors | final graph, 109 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `09a_ResultCallbacks` | Failed to compile | 172 errors | no final graph | numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `09b_ResultElimination` | Failed to compile | 239 errors | no final graph | callable, numeric: carrier, numeric: real operation, range not observable, record field, settlement domain absent | none, sample |
| `09c_ResultCases` | Failed to compile | 55 errors | no final graph | numeric: carrier, range not observable, record field, settlement domain absent | none, sample |
| `10_Records` | Compiled and ran | 122 errors | final graph, 122 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `10a_ImperativeControl` | Compiled and ran | 149 errors | final graph, 149 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `11_Closures` | Failed to compile | 126 errors | final graph, 126 | boundary: string bytes, callable, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `11a_DirectCaptures` | Failed to compile | 30 errors | no final graph | numeric: carrier, numeric: real operation, range not observable, settlement domain absent | none, sample |
| `11b_LoopCaptures` | Failed to compile | 11 errors | no final graph | callable, numeric: carrier, range not observable, settlement domain absent | none, sample |
| `12_HigherOrderFunctions` | Compiled and ran | 180 errors | final graph, 180 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `13_Recursion` | Failed to compile | 210 errors | final graph, 210 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `14_Lazy` | Compiled and ran | 106 errors | final graph, 106 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `14a_LazyScalarResults` | Compiled and ran | 24 errors | final graph, 24 | boundary: string bytes, numeric: carrier, numeric: real operation, range not observable, settlement domain absent | none, platform, sample |
| `14b_LazyStringViews` | Compiled and ran | 11 errors | final graph, 11 | boundary: string bytes, numeric: carrier, range not observable, settlement domain absent | none, platform, sample |
| `15_SimpleSeq` | Failed to compile | 380 errors | final graph, 380 | boundary: string bytes, numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, platform, sample |
| `15a_SequenceSemantics` | Compiled and ran | 438 errors | no final graph | callable, numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, sample |
| `15b_SequenceElements` | Compiled and ran | 123 errors | no final graph | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent | none, sample |
| `15c_SequenceTemplateBorrows` | Compiled and ran | 134 errors | no final graph | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, sample |
| `15d_SequenceAdditive` | Compiled and ran | 170 errors | no final graph | numeric: carrier, numeric: dispatch selector, settlement domain absent | none, sample |
| `16a_SequenceOperations` | Compiled and ran | 722 errors | no final graph | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent | none, sample |
| `16b_SequenceCallbacks` | Failed to compile | 148 errors | no final graph | numeric: carrier, numeric: dispatch selector, settlement domain absent | none, sample |
| `16c_SequenceComposition` | Failed to compile | 731 errors | no final graph | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, sample |
| `16d_SequenceCollect` | Compiled and ran | 277 errors | no final graph | callable, numeric: carrier, numeric: dispatch selector, settlement domain absent | none, sample |
| `16e_SequenceSearch` | Failed to compile | 97 errors | no final graph | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, sequence, settlement domain absent | none, sample |
| `16f_SequenceOptions` | Compiled and ran | 296 errors | no final graph | numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, sequence, settlement domain absent | none, sample |
| `16g_SequenceStartup` | Failed to compile | 65 errors | no final graph | numeric: carrier, numeric: dispatch selector, range not observable, settlement domain absent | none, sample |
| `16h_SequenceApplications` | Compiled and ran | 403 errors | no final graph | callable, numeric: carrier, numeric: dispatch selector, numeric: real operation, range not observable, settlement domain absent | none, sample |
| `16_SeqOperations` | Failed to compile | 1633 errors | no final graph | boundary: string bytes, callable, numeric: carrier, numeric: dispatch selector, other, range not observable, record field, sequence, settlement domain absent | none, platform, sample |
| `17_ExternCall` | Failed to compile | 4 errors | final graph, 4 | source type or literal | sample |
| `18_Generalization` | Failed to compile | 23 errors | final graph, 23 | range not observable, source type or literal | platform, sample |
| `19_ModuleValues` | Failed to compile | 21 errors | final graph, 21 | range not observable, source type or literal | platform, sample |
| `20_ArraySurface` | Failed to compile | 34 errors | final graph, 34 | other, range not observable, source type or literal | platform, sample |
| `21_RecordsAndTags` | Failed to compile | 24 errors | final graph, 24 | range not observable, source type or literal | platform, sample |
| `22_UnionPayloads` | Failed to compile | 25 errors | final graph, 25 | range not observable, source type or literal | platform, sample |
| `23_RecordSurface` | Failed to compile | 26 errors | final graph, 26 | range not observable, source type or literal | platform, sample |

## Appendix B. Failed tests of the clef suite

The 334 names are in `work/step-A/gate3-failed.txt`, one for each case, quoted as they are in the code. The same list failed at `157a4bd`, `3f36e40`, after the literal storage rows and at the participant form (reproduced with `cmp`), and no name was gained or lost at the pairing corrections (recorded). The table of the names by class is in the text of 02:00, Appendix B.
