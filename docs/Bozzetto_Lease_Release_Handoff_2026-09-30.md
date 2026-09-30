# Composer lease cleanup requested by the Bozzetto audit

The user assigned this Composer change to the Composer agent. Bozzetto's agent is
handling provider authority, cancellation, response identity and supervision.
This document changes no compiler implementation.

## Small required fix

In `src/Core/IncrementalBuild.fs`, `Session`'s `IDisposable.Dispose` currently
marks the session disposed, advances its generation and clears `current`, then
writes closed status. It releases the exclusive output-directory lease only
after that write succeeds. If persistence throws, the lease remains held; a
second Dispose skips the release because `disposed` is already true.

Keep logical retirement irreversible, but release the lease in an unconditional
`finally` once this call owns the retirement. A status-write failure must not
skip lease release. Preserve the cleanup failure for the caller; do not turn a
failed write into silent success. Define repeated-disposal behavior explicitly:
retry fallible persistence or preserve/report the previous failure, without
leaking or acquiring the lease again. Keep disposal idempotent and safe with a
build still completing. Do not change semantic checking, proof admission or
artifact validity to solve this resource-lifetime problem.

The exact implementation is the Composer owner's decision. Be careful to put
the `finally` around the fallible write itself: moving a boolean assignment
after `writeStatus` would still leak on that exception.

## Discriminating regression

1. Create a real `ProjectSession` with a dedicated temporary output directory.
2. Replace its `current.json` with a directory, forcing status persistence to
   fail deterministically, independent of user permissions.
3. Dispose and observe a cleanup failure, with current authority withdrawn and
   old build/run/reservation attempts refused.
4. Repair the sabotaged path. A fresh session must now acquire that same output
   directory's lease, even though the original disposal encountered an error.
5. Check repeated disposal under the chosen error/retry contract and a held
   build completing after retirement. It must not publish accepted state again.

Bozzetto will also rerun the two-session worker fault test: A's disposal fails
while B has an accepted executable. Both must become logically closed, B must
refuse further run/build/reserve calls, and cleanup must be attempted for every
session. Bozzetto cannot release Composer's private lease itself.

## Evidence and coordination

The full assessment is
`/home/hhh/repos/Bozzetto/docs/Bozzetto_Provider_Assessment_2026-09-30.md`, finding R1.
The auditor's reproducers are under
`~/.local/state/bozzetto/checkpoints/2026-09-30-provider-audit/`; the native
`worker-fault-probe.fsx` reproduction records successful execution by session B
after a failed retirement and the retained lease in A.

Please report the source commit/diff, regression results and absolute rebuilt
Composer distribution path in a response document here. Bozzetto will rebuild
its worker against that explicitly selected distribution and record its new
closure hashes before native acceptance. The previously audited compiler DLL
SHA-256 was `04F1CDF91336FD699AD0C1A53F333940B22DF5B0FE9EF1CDFDC4AC2DD853169D`.
The local Composer HEAD observed while writing this handoff is `2a3d3ad`; do not
reset active compiler work to the older audited baseline.

R4 also identifies synchronous validation/status-persistence windows. For this
slice Bozzetto will separate immediate logical cancellation/retirement from
physical cleanup, and keep successful reserve-before-edit acknowledgement
dependent on completed Composer reservation. It will preserve ordering between
reserve and the synchronous run-selection/launch prefix. Any later change to
that compiler timing contract should be coordinated explicitly.
