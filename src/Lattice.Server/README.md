# Local Lattice server

This .NET 10 stdio server connects the [CCS editor read service](../CCS.Editor/README.md) to standard LSP. Build from the Composer directory so the inherited editor repository's SDK settings do not select the build environment:

```sh
dotnet build src/Lattice.Server/Lattice.Server.fsproj
dotnet src/Lattice.Server/bin/Debug/net10.0/Lattice.Server.dll \
  --project /absolute/path/to/HelloDimensionsProof.fidproj \
  --solver /absolute/path/to/cvc5
```

The second command is for an LSP client, which supplies framed requests on stdin. Compiler tracing goes to stderr. Without `--project`, initialization requires exactly one `.fidproj` in the client's workspace directory. Without `--solver`, dispatch uses `cvc5` on `PATH`.

The [VSCode client walkthrough](https://github.com/FidelityFramework/lattice-vscode/blob/fidelity/client/README.md) prepares a copy of [HelloDimensionsProof](../../samples/lattice/HelloDimensionsProof/README.md) and opens it in an Extension Development Host. There is no published server package to install yet.

## Implemented boundary

The server advertises full-document synchronization, UTF-16 positions, hover, definition and `experimental.clefProofs.version = 1`. CCS loads ordered sources and dependencies, resolves dimensions, constructs obligations and supplies source positions. The adapter publishes its located diagnostics with the effective severity chosen by CCS. Original severities and reachability remain in the editor snapshot; unreachable library diagnostics can appear as information.

Document edits atomically replace their text/version and invalidate the previous check and proof results. The server watches the snapshot's root, platform and dependency manifests and sources, including files outside the workspace. When the watch inventory changes, a settling check runs with the new watchers installed. This is local file observation, not an atomic filesystem snapshot or an incremental compiler. Missing parent directories and remote dependency acquisition need further workspace-service work.

Checks start after a 150 ms pause in input notifications, coalescing rapid edits while invalidation remains immediate. Identical proof queries share one in-flight or completed task within that check generation. Cancelling an individual proof request stops its wait for a compiler check or solver result, including an empty obligation inventory; it does not cancel the shared check or another caller's solver work. Changing inputs cancels the shared solver work and clears the cache. Results are not reused across generations.

CCS parser failures currently have file-associated messages but no structured diagnostic ranges. They appear in Lattice output and make semantic/proof requests report a check failure; the adapter does not invent a source position. Completion, references, semantic tokens, multiple projects and native build/debug commands are not advertised.

## Proof view contract, version 1

After the capability is negotiated, `clef/proofs` accepts `{ "textDocument": { "uri": "file:///…", "version": 1 } }`. The document must be open at that version. The response contains that same document identity, a session-local `checkGeneration`, the compiler assembly SHA-256 `compilerIdentity`, and `obligations` associated with the document through their source or premise ranges.

Each obligation carries its compiler `id`, `kind`, `logic`, `statement`, `source`, `refs`, rendered graph `premises`, optional `location`, and `missingPremises`. A ready obligation has exact compiler-generated `smtLib` and its SHA-256 `queryHash`. When clef cannot construct the query, both fields are JSON `null` and `missingPremises` retains clef's reasons. Clients must accept the nullable fields and preserve the obligation in the proof view.

Every verdict comes from clef's design-time discharge, `ObligationDischarge.designTimeReceipts` ([Composer #128](https://forge.spkez.dev/FidelityFramework/Composer/issues/128), [clef #134](https://forge.spkez.dev/FidelityFramework/clef/issues/134)). The server runs no solver of its own and words no verdict. clef runs each obligation through the same stages as the compiler run: SAT(not C_i) for every conclusion clause, participant relevance, SAT(H) for every premise query, then UNSAT(H and not C). The editor's budget is two seconds per solver query and five seconds per obligation, with at most two ready obligations in parallel. clef resolves cvc5 from `PATH`, then from its pinned toolchain paths. `--solver` is retired: the server reports that it was given and does not use it.

Each obligation also carries clef's receipt unchanged: `participants`, `ignoredParticipants`, and the `premiseChecks`, `nonVacuity` and `evidence` stage receipts (`stage`, `obligationId`, `clauseIndex`, `clause`, `participantVariables`, `verdict`, `query`). Its `status` contains `phase: "source"`, `state`, `detail`, `solver` and `verdict`. `detail` is clef's reason verbatim and is `null` only for a proved obligation. `verdict` is clef's typed verdict: `case` and its fields (`clauseIndex` and `clause`, `variables`, `blockers` or `stage`). `state` only classifies that verdict for display:

| State | clef verdict |
| --- | --- |
| `proved` | `Proved`: every clause is falsifiable, the premises are satisfiable, and the negated claim is unsat under them |
| `refuted` | `Refuted`: the evidence query returned `sat`, so a counterexample exists |
| `vacuous` | `VacuousPremises`, `ValidWithoutPremises` (a clause holds without any premise) or `IgnoresParticipants` |
| `pending` | `Pending`: source premises are unavailable, and `blockers` name what is missing |
| `unknown` | `Undecided`: the solver failed, gave an unexpected answer or exceeded the budget at the named stage |
| `not-dispatched` | Compiler errors prevent dispatch for this snapshot; there is no receipt |

The client also accepts `running` for a future progress response; this server currently returns completed batches. `clef/proofsChanged` invalidates displayed evidence when checking starts and requests a refresh when it completes. Superseded requests return LSP `ContentModified` (`-32801`); they cannot update the new snapshot. Client cancellation remains cancellation, not a verdict.

These results are temporary external dispatch evidence linked to compiler-authored graph obligations. They establish source properties under the encoded facts. They do not certify native lowering, emitted JavaScript, runtime inputs outside the premises, or the correctness of the SMT encoding itself. Preservation through lowering remains a separate compiler obligation.

## Focused validation

Run the CCS session and real cvc5 checks from Composer:

```sh
dotnet run --project tests/CCS.Editor.Tests/CCS.Editor.Tests.fsproj
```

From `lattice-vscode/client`, `node test/server-scheduling.cjs` checks shared dispatch, caller cancellation and edit invalidation against the built server. It substitutes a gated solver stub through `--solver`, which clef's design-time discharge does not consult, so its gated-dispatch cases need a gate on the clef run before they exercise scheduling again. It uses the admitted `04d_IncrementalScalarRegions` source and separately requires the current `HelloDimensionsProof` cohort to remain `not-dispatched` with its compiler settlement errors. That demonstration still needs captured-callable, dynamic string/input, real-arithmetic and memory/spatial premises; a passing transport test does not admit it. A controlled pending-check fixture also checks cancellation before compiler completion and survival of another caller, including an empty inventory. Run `npm run test:ccs-host` for the separate actual-cvc5 Extension Development Host gate; its source-admission result remains distinct. The [integration design](../../docs/Lattice_Integration.md) records the broader gates, including the missing shared native session and located parser diagnostics.
