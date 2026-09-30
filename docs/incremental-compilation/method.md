# How we measured and checked incremental compilation

The first question was concrete: after a small source edit, could the compiler retain the unaffected computation and still produce the correct current program? The next question was how much repeated solver work might be avoidable. We checked these separately because retaining an object and reusing proof evidence require different justification.

## Start with an observable edit

The `04d_IncrementalScalarRegions` project contains `stable` and `changeable` functions. We ran the real project driver through a cold build, a fresh unchanged build, and an edit changing only `changeable () = false` to `true`. The expected output changed from two lines, `stable` and `before`, to `stable` and `after`.

We inspected the actual linked-object manifests and rehashed their files. Both scalar objects retained the same paths and bytes on the unchanged build; only `stable` retained them after the edit. Common program structure was rebuilt in both fresh checks. We also checked native stdout and exit status, and kept the source, MLIR and artifact proof receipts distinct. Reuse counters alone would not establish any of this.

Each generation still performed full source checking and proof dispatch. Reserving the edit withdrew current execution authority before the source changed. Separate controls exercised invalid input, superseded completion and corrupted cached objects: those must not become the current executable. These observations concern executable sessions, not live state migration or hot replacement of running code.

The maintained [project-session tests](../../tests/Alex.Tests/ProjectSessionTests.fs) now apply this sequence to both Boolean bodies and real comparisons. From the Composer repository, run `dotnet test tests/Alex.Tests/Alex.Tests.fsproj --filter 'FullyQualifiedName~ProjectSessionTests'`. The tests read the linked-object manifest and hash the actual files before asserting retention, then execute the current program. The separate [04e sample](../../samples/console/FidelityHelloWorld/04e_RealComparisons/RealComparisons.clef) and [regression manifest](../../tests/regression/Manifest.toml) provide the six-operator stdout oracle. These are correctness/reuse checks; their test-run duration is not an incremental-compilation benchmark.

## Freeze the solver inputs

For the dispatch comparison, we used saved successful queries from 04a and 04d. Each sample had a source-proof stage and an MLIR-proof stage, with 138 or 43 claims respectively in each stage. The archive identifies the compiler binaries, source state, exact query bytes, ordered claim anchors, original receipts and cvc5 executable.

A script split the queries at their existing scope boundaries and checked that joining the slices reproduced the original bytes exactly. Each block retained its logic declaration, check and reset. We checked anchor order and counts as well as hashes: neither dropping a claim nor combining two into one could masquerade as a saving. Reset boundaries also mean these measurements do not demonstrate solver-state reuse between claims.

The checker was cvc5 1.3.0, invoked with `--lang=smt2 --tlimit=25000`. Accepted runs required successful process exit, empty stderr and the expected number of `unsat` outcomes for the refutation queries. A timeout, partial answer or setup failure was not counted as a faster result. An initial attempt to collect optional process CPU accounting failed; it supplied no accepted timing, and the complete experiment was restarted without that measurement.

## Measure packaging, then avoided work

First we held the complete claim inventory fixed and compared one process, eight batches and one process per claim. All processes ran serially. This showed the cost of packaging the same work differently; it did not show the benefit of skipping unaffected work.

We then dispatched deterministic subsets: one claim, or approximately 5%, 10%, 25%, 50% and 100% of each stage. The selected count was rounded up, and indexes were evenly spaced. These were controlled workload reductions, not dependency closures inferred by an implemented proof cache. A separate zero-claim case started no solver process.

A wall-clock stopwatch covered process startup, writing input, execution, exit and output collection. It excluded query preparation, compiler work, cache lookup and dependency analysis. Each configuration had one warmup followed by three measured repetitions; packaging and subset modes rotated their order. The host was not isolated, so these are directional pilot measurements rather than a characterization of latency tails or hardware-independent constants.

## Derive the delta without changing the denominator

For each subset repetition, we added its source and MLIR elapsed times. The reported combined result is the median of those paired sums. We compared it with the full-dispatch baseline from the same experiment, rather than mixing baselines from different runs or adding separately selected stage medians.

For example, the 04a approximately-10% row gives:

```text
full dispatch median:       139.775 ms
selected dispatch median:    17.345 ms
saving: (1 - 17.345 / 139.775) × 100 ≈ 87.6%
```

The [snapshot](2026-09-30-snapshot.md) rounds that directional ratio to 88% and retains the corresponding 04d comparison. Independently rounding displayed milliseconds can introduce a 0.001 ms subtraction difference; the recorded calculation used the unrounded paired values.

We also matched the three real 04d generations by receipt invocation. All 43 source and 43 MLIR query blocks remained byte-identical across the edit, although an object and stdout changed. Replaying the edited generation's complete queries cost a median 47.275 ms. That identifies solver work a future complete-support model might avoid. It does not establish permission to skip it: unchanged query text can omit a changed semantic dependency.

## What integrity does and does not establish

Source hashes bracketed validation, frozen compiler hashes identified native runs, and byte/count/order/verdict checks guarded the timing inputs and outputs. Full-suite comparisons used exact failing-name sets and sample inventories. A later broad run exposed a real capture-metadata regression missed by focused tests; the source shape was repaired and the unchanged kernel tests rerun. That failure remains part of the development record.

These checks make the measured comparison traceable. They do not prove complete compiler correctness, LLVM instruction equivalence or a production proof cache. The measured ratio concerns solver dispatch, not end-to-end compilation wall time. Before claiming an interactive speedup, we must measure dependency tracking, evidence assembly and the complete editor or REPL path too.

Future comparisons should retain the affected-work ratio while separating fresh-process startup from committed, resident execution. The current .NET/CLR host contributes scheduling and lifecycle constraints; this experiment does not isolate a CLR-imposed ceiling. Eventual self-hosting is an architectural goal whose benefit must be measured with the same semantic workload and acceptance gates. A host change alone is not evidence that less proof or compilation work was required.

The full logs, query fixtures, per-run timings and hash manifests remain in the development archive, outside this repository section. The snapshot includes representative excerpts so readers can follow the reasoning without carrying a transient forensic archive in the codebase. Local and LAN workers helped draft and review the account; their suggestions were checked against source and executable evidence.
