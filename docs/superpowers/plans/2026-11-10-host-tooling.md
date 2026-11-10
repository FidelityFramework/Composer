# Composer host tooling implementation plan

Goal: bootstrap and exercise the managed Composer tooling on Linux and native Windows, before attempting Windows target/runtime support.

Composer is the entry point (`src/CLI/Program.fs`); clef supplies CCS and Alex consumes Fidelity.PSG. Build prerequisites are sibling clef, Alex, BAREWire, Fidelity.PSG, Fidelity.Data and Thuja repositories. Host OS is independent of the platform declared by a Clef project.

## Constraints and design

- Keep source semantics in CCS/Baker and witnessing in Alex; do not change target realization.
- Use .NET tooling automation, direct process argument lists and relocatable paths.
- Preserve pinned Linux native-tool hashes. Windows artifact admission needs its own verified binaries; never reuse Linux hashes or weaken verification.
- PR 1 extracts host tool paths, native-library selection and contributor bootstrap boundaries; PR 2 adds Windows behavior on top.
- Use a stable .NET 10 SDK; test actual Windows and WSL hosts. Record upstream build failures separately.
- Use the existing fresh clone; commit and push feature branches only. Publication is authorized by the task. If unavailable, retain issue/PR bodies and exact branch instructions locally.

## Tasks

1. Audit platform-specific tooling, APIs and dependencies; write the issue with file locations and ownership recommendations.
2. Add a dependency-free F# contributor driver for dependency checks/cloning, build and managed host checks. Pin SDK selection and document invocation.
3. Extract host executable lookup and LLVM library-name selection into Composer.Hosting modules. Route native tool verification and CLI lookup through them. Keep Linux behavior and native receipts intact.
4. Add Windows executable suffix/path comparison and explicit LLVM-C.dll loading policy; make diagnostics distinguish host readiness from target readiness.
5. Validate lookup, quoted/spaced paths, explicit missing overrides, guarded tool names and managed process execution. Run build and managed checks on Windows and WSL, with independent build outputs.
6. Review the whole stack, fix findings, commit PR 2 over PR 1, and publish or prepare upload artifacts.

## Review focus

Missing/empty PATH; executable paths with spaces; explicit overrides must not fall through; Windows .exe names must not bypass pinned/refused tools; Linux target paths must not become Windows host defaults. Existing native regression suites require Linux tools/targets and are not a Windows host readiness test.

## Findings / execution ledger

- Initial Windows build selected SDK 11 preview and failed NU1605. Pinning SDK 10 is a prerequisite, not a package downgrade workaround.
- clef tracks both NuGet.config and nuget.config; Windows cannot represent both. Record and resolve at its owning repository if it blocks bootstrap.
- SSH port 2222 timed out before authentication. Browser inventory exposes no connected Chrome tab surface; local publication files remain the guaranteed fallback.
- PR 1 Windows and WSL full managed build/help smoke passed. Both report the pre-existing XtensaImage.fs FS0025 warning; WSL clean parser generation also reports existing grammar conflicts.
- PR 2 adds Windows suffix/case/install-root policy, LLVM-C.dll selection, guarded native-manifest rejection, MCU/AIE lookup and doctor --host-only. Native resolver tests call a real OS function through the shared resolver, including an explicit missing-library negative control.
- Considered Partas.Build 0.8.2 from the supplied feed and its execution/hosting docs. Kept the small bootstrap BCL-only to avoid another restore dependency before workspace setup. Child exit status is checked explicitly; this decision does not prescribe the future build CLI framework.
- Browser control refused the Windows Chrome session because its URL could not be verified. No browser mutation was performed; use prepared publication artifacts.
