# Incremental project sessions

`Core.CompilationOrchestrator.ProjectSession` builds a CPU `.fidproj` repeatedly in one process. Each attempt reads and checks the project afresh through Baker, publishes one current `Fidelity.PSG.Revision`, and discharges the complete current source, MLIR, and linked-artifact proof envelope. Baker's published regions authorize selective Alex witnessing and native object reuse. The initial independent cohort is capture-free named scalar leaf functions; unsupported or shared structure belongs to the common region.

Build Composer, then start the project host from the Composer repository:

```sh
dotnet build src/Composer.fsproj --no-restore
dotnet fsi tools/IncrementalProject.fsx samples/console/FidelityHelloWorld/04d_IncrementalScalarRegions/IncrementalScalarRegions.fidproj /tmp/composer-project-session
```

Type `build`, then `run`. Before editing a source or dependency file, type `reserve`; this immediately withdraws the accepted executable. Apply the edit, then type `build` and `run` again. `status` prints the current generation manifest; `quit` closes the session. A plain `build` reserves immediately before checking disk files. The host also refuses `run` if it discovers an unannounced disk edit.

In the sample, change only `let changeable () = false` to `true`. Its stdout changes from `stable\nbefore\n` to `stable\nafter\n`; `stable` remains an unchanged witness and object. Use a copy of the sample when keeping repository fixtures unchanged is desirable.

For an editor or another .NET host, construct `ProjectSession(options, directory)`, await `ReserveAsync(editLabel)` (or call its synchronous `Reserve` form) **before** applying an edit, then pass the returned ticket to `BuildAsync(ticket, cancellationToken)`. Only an `Ok Accepted` result grants a current executable. `RunCurrentAsync(arguments, cancellationToken)` verifies current input and executable identities and rejects superseded execution results. Await `CloseAsync` when finished; `IDisposable` joins the same close synchronously. CCS now owns the process-wide checking gate used by the CLI, project workspaces and editor projection. See the [October 1 adoption checkpoint](incremental-compilation/2026-10-01-workspace-adoption.md) for ownership and pending validation.

`current.json` is an atomically replaced status pointer. Pending, invalid, canceled, superseded, corrupted, or failed generations never identify a runnable current executable. Accepted `sourceVersion` is a SHA-256 identity over every resolved source and recursively resolved project/dependency/platform manifest, including source order. `inputs/<sourceVersion>.json` lists exact file hashes. The host compares the checker's actual read texts and options with the pre-check snapshot and rereads inputs after checking, before backend work, within acceptance, and before execution. Editors must reserve before edits: disk checks detect observed changes but are not a filesystem transaction or watcher.

Each private generation contains `accepted.json`, the complete proof receipts, `region-object-manifest.json`, region MLIR/LLVM/bitcode/object files, and the accepted executable. Retained object paths and SHA-256 hashes remain identical. Changed/retained/retired witness and object counters describe the actual work. A fresh combined bitcode module supplies artifact observation; the native linker consumes the exact current object list. The receipt explicitly trusts the existing LLVM lowering and `llc` realization boundary, and does not claim an instruction-equivalence theorem.

For `04d_IncrementalScalarRegions`, fresh checks of unchanged files retain both scalar witnesses and objects; the common region is witnessed and compiled again. Changing only `changeable` from `false` to `true` retains `stable` and rebuilds the changed scalar and common objects. The common fingerprint still conservatively includes the whole current graph, including fresh checker identities. Rebuilding the same already-published revision can reuse its common object as well; that is a different case from checking project files again.

The common region is witnessed afresh. A fresh project check can also change its complete source fingerprint through fresh generic identities, causing its object to be rebuilt even when files are unchanged. The initial reuse guarantee concerns eligible independent scalar functions; it does not promise zero compiler work for an unchanged project.

This API retains state within a live process. It does not reconstruct caches after restart, run a file watcher, selectively execute Baker recipes, or certify complete language coverage. The normal one-shot compiler remains available. Session output lives in its private directory; `CompilationOptions.OutputPath` is not an external deployment destination for this API.

The [September 30 proof-scope model](Proof_Composition_Architecture.md#incremental-proof-scope--september-30-model) fixes the next reuse boundary: Baker-authored complete dependencies grouped by computation region, shared/global scope and explicit unclassified coverage; batched checks of invalidated groups; and current evidence assembled across the required proof tiers and realization stages. Both full solver dispatches remain the implemented baseline. The measured subset savings are solver-cost evidence, not implemented proof caching or live-state HMR.

## Stale evidence and re-analysis

Staleness is a dependency transition. The affected code must lose its authority
to reuse witnesses or publish an accepted artifact, and its owning source
analysis must establish premises for the current expression before that authority
can return. The affected scope includes dependent claims and dependencies on the
absence of extra uses. Stable node identities or an unchanged solver query alone
cannot establish freshness. Where a complete smaller scope is unavailable, the
required scope remains the whole current graph.

There are two distinct publication boundaries. Baker first establishes current
facts and obligations; passive publication copies those rows into a PSG revision.
That revision can exist before external solver discharge. Source discharge then
precedes Alex witnessing, followed by MLIR and artifact checks before acceptance
of a runnable native artifact. Publishing a PSG value does not assert that all
its external proof obligations have already been discharged.

The required lifecycle is:

1. Reserve an edit and revoke the affected generation's authority before writing.
2. Identify the complete invalidated dependency scope and schedule its Baker owners.
3. Re-analyze the current expression, withdrawing obsolete claims and replacing
   them with current facts, obligations and scope evidence.
4. Publish the current revision and discharge the required source and realization
   proof stages. Unsupported premises, cancellation and failed discharge keep
   the affected output unavailable.
5. Permit reuse and final acceptance only for the current generation, current
   inputs, compatible scope and complete required evidence.

Today `ProjectSession.BuildAsync` conservatively performs a fresh whole-project
check before publication, complete source proof dispatch and selective region
reuse. A stale-contract error from an individual reader does **not** itself
enqueue an owning-pass repair or retry. General scheduling of only the affected
Baker recipes remains work to implement; refusal alone is not that scheduler.
The future driver must route invalidation to the owning recipes and handle
supersession without turning an unsupported claim into successful admission.

The local-cell continuation supplies a concrete boundary test. Reducing declared
storage capacity invalidates each retained allocation reservation before an
aggregate reservation is possible. The claims remain unresolved; they do not
disappear from the inventory. Fresh source analysis of two 40-byte allocations
then rejects a 79-byte space and admits an 80-byte payload reservation. This is
source reservation, not proof that a linked region including padding fits.

The numeric domain similarly retains a pending finite-cell review requirement
across repeated unsuccessful renewals, even if all current recurrence proof rows
have been deleted. Rebuilding the numeric domain cannot erase that dependency.
The owning recurrence recipe can restore current evidence, after which numeric
settlement may admit the graph again. These checks establish the rejection and
renewal contracts; they do not claim selective Baker scheduling is implemented.

## Standalone incremental foundation

[Fidelity.FSharp.Incremental](https://forge.spkez.dev/FidelityFramework/Fidelity.FSharp.Incremental)
supplies an MIT-licensed, independently implemented command/effect core and a
separate bounded .NET execution host, without FDA or IcedTasks runtime dependencies.
The current source integration pins `0.1.0-preview.6` at implementation commit
`3b86e2dac96ad55cb965341bfc04395061d09c46`. The
[October 1 workspace adoption checkpoint](incremental-compilation/2026-10-01-workspace-adoption.md)
records exact package hashes, CCS-owned whole-check sharing, lifetime repairs and
the observed pre-fix regressions. The first full Composer cohort retained all
369 prior test identities and passed all nine additions: **377/378 passed**, with
the same Result-callable native build failure. Auditor C1 then exposed a
concurrent reservation pairing defect; native and CCS admission are now ordered
together, without holding the boundary across acknowledgement waits. C4 extended
physical joins to proof-tool I/O and Lattice's retained solver ownership. The
repaired run passed **380/381**, including C1, before the preview.6 update. The
new library passed **108/108** with an exact owned Task bridge needed by retired
solver jobs. Final consumer validation against its aligned package hashes and
live worker promotion are separate, pending gates; full source/solver checks
above remain current.

The intended use is dependency bookkeeping, shared demand, invalidation and
owned work lifetime. Baker retains complete premises and semantic authority;
Composer retains proof discharge, artifact acceptance and execution admission.
An eligible library value is not an accepted proof receipt or executable.
Compiler/checker serialization, process-tree cleanup and retained-payload
lifetime remain explicit integration responsibilities.

The shared-workspace integration must validate reservation before writing,
shared consumers, late completion, selective reuse and actual cleanup against
its pinned library/compiler closure. Deferring `RunCurrentAsync` also moves its
invocation: current-artifact validation and actual launch must remain ordered
against reservation. A scheduling-time check or an unprotected eligibility read
before process start cannot preserve that boundary. Hold a scheduled operation,
reserve an edit, then release it and verify that the obsolete artifact never
launches; test the inverse ordering as well. Bozzetto's H1 adoption contract
assigns these consumer gates separately from the library's portable protocol.
