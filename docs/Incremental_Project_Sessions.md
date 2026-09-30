# Incremental project sessions

`Core.CompilationOrchestrator.ProjectSession` builds a CPU `.fidproj` repeatedly in one process. Each attempt reads and checks the project afresh through Baker, publishes one current `Fidelity.PSG.Revision`, and discharges the complete current source, MLIR, and linked-artifact proof envelope. Baker's published regions authorize selective Alex witnessing and native object reuse. The initial independent cohort is capture-free named scalar leaf functions; unsupported or shared structure belongs to the common region.

Build Composer, then start the project host from the Composer repository:

```sh
dotnet build src/Composer.fsproj --no-restore
dotnet fsi tools/IncrementalProject.fsx samples/console/FidelityHelloWorld/04d_IncrementalScalarRegions/IncrementalScalarRegions.fidproj /tmp/composer-project-session
```

Type `build`, then `run`. Before editing a source or dependency file, type `reserve`; this immediately withdraws the accepted executable. Apply the edit, then type `build` and `run` again. `status` prints the current generation manifest; `quit` closes the session. A plain `build` reserves immediately before checking disk files. The host also refuses `run` if it discovers an unannounced disk edit.

In the sample, change only `let changeable () = false` to `true`. Its stdout changes from `stable\nbefore\n` to `stable\nafter\n`; `stable` remains an unchanged witness and object. Use a copy of the sample when keeping repository fixtures unchanged is desirable.

For an editor or another .NET host, construct `ProjectSession(options, directory)`, call `Reserve(editLabel)` **before** applying an edit, then pass the returned ticket to `BuildAsync(ticket, cancellationToken)`. Only an `Ok Accepted` result grants a current executable. `RunCurrentAsync(arguments, cancellationToken)` verifies current input and executable identities and rejects superseded execution results. Dispose the session when finished. CLI and project-session checks share a process gate for CCS checking state; an unrelated direct CCS caller or CCS.Editor host must also serialize its own calls before cohosting them in the same process.

`current.json` is an atomically replaced status pointer. Pending, invalid, canceled, superseded, corrupted, or failed generations never identify a runnable current executable. Accepted `sourceVersion` is a SHA-256 identity over every resolved source and recursively resolved project/dependency/platform manifest, including source order. `inputs/<sourceVersion>.json` lists exact file hashes. The host compares the checker's actual read texts and options with the pre-check snapshot and rereads inputs after checking, before backend work, within acceptance, and before execution. Editors must reserve before edits: disk checks detect observed changes but are not a filesystem transaction or watcher.

Each private generation contains `accepted.json`, the complete proof receipts, `region-object-manifest.json`, region MLIR/LLVM/bitcode/object files, and the accepted executable. Retained object paths and SHA-256 hashes remain identical. Changed/retained/retired witness and object counters describe the actual work. A fresh combined bitcode module supplies artifact observation; the native linker consumes the exact current object list. The receipt explicitly trusts the existing LLVM lowering and `llc` realization boundary, and does not claim an instruction-equivalence theorem.

For `04d_IncrementalScalarRegions`, fresh checks of unchanged files retain both scalar witnesses and objects; the common region is witnessed and compiled again. Changing only `changeable` from `false` to `true` retains `stable` and rebuilds the changed scalar and common objects. The common fingerprint still conservatively includes the whole current graph, including fresh checker identities. Rebuilding the same already-published revision can reuse its common object as well; that is a different case from checking project files again.

The common region is witnessed afresh. A fresh project check can also change its complete source fingerprint through fresh generic identities, causing its object to be rebuilt even when files are unchanged. The initial reuse guarantee concerns eligible independent scalar functions; it does not promise zero compiler work for an unchanged project.

This API retains state within a live process. It does not reconstruct caches after restart, run a file watcher, selectively execute Baker recipes, or certify complete language coverage. The normal one-shot compiler remains available. Session output lives in its private directory; `CompilationOptions.OutputPath` is not an external deployment destination for this API.

The [September 30 proof-scope model](Proof_Composition_Architecture.md#incremental-proof-scope--september-30-model) fixes the next reuse boundary: Baker-authored complete dependencies grouped by computation region, shared/global scope and explicit unclassified coverage; batched checks of invalidated groups; and current evidence assembled across the required proof tiers and realization stages. Both full solver dispatches remain the implemented baseline. The measured subset savings are solver-cost evidence, not implemented proof caching or live-state HMR.
