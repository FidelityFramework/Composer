# Fidelity.Data migration checkpoint — 2026-10-02

Recovery checkpoint on `integration/hosted-boundaries-20261002`, not a release.
The user requested a pause for resumption next week. Scope is replacing foreign
JSON implementations with Fidelity.Data, preserving existing behavior and only
deleting demonstrably unused JSON code. No subsystem retirement or redesign.

## Validated source

`7c9da09` migrates compiler artifacts, evidence and Alex test readers. The Release
build passed. The full Alex suite ran 401 tests: 400 passed; the existing
occurrence-218 callable-representation failure remains. Three added JSON
schema/exact-number tests passed. Receipts:

`~/.codex/work/bozzetto-resumption-2026-10-02/validation/fidelity-json/composer-{build,tests}.log`

## Work saved by this checkpoint

- Lattice explicit Fidelity.Data JSON-RPC formatter and server schemas.
- Formatter envelope, exact request-ID and real transport cancellation tests.
- Compiled `LiveCaptureChecks.fs` replaces the standalone `.fsx` scenario,
  preserving the source/hover/definition/proof/edit/repair/shutdown checks and
  using request IDs above 2^53.
- Explicit editor snapshot codecs and remaining standalone driver/script codecs.

These changes have **not passed a build or test gate**. The latest
`editor-build.log` reports FS0691 at `FidelityJsonFormatter.fs:98`; the subsequent
parenthesization fix is saved but has not been rebuilt. StreamJsonRpc framing,
dispatch and cancellation interoperability therefore remain unvalidated. Its
transitive serializer packages remain in the hosted SDK dependency closure.

## Resume

1. Read the Bozzetto handoff:
   [JSON migration checkpoint](../../Bozzetto/docs/JSON_Migration_Checkpoint_2026-10-02.md).
   Preserve the installed daemon. Follow Bozzetto's work-lease rules for builds
   and unfiltered suites; no FSI service is needed.
2. Build `tests/CCS.Editor.Tests/CCS.Editor.Tests.fsproj` in Release. Fix compile
   errors before claiming any new test coverage.
3. Run the compiled editor `--proof-dispatch` entry point, then
   `--live-capture <absolute Lattice.Server.dll> <new external evidence directory>`.
   Run the full editor suite too; its prior CCS8011 string-encoding fixture
   failure is recorded separately from the new formatter tests.
4. Build the NativeSequences, NativeCallbacks, SourceAdmission, Mmio,
   CortexMTargets and DeviceAccess test projects; execute their applicable whole
   suites. Review the remaining script conversions with their owning scenarios.
5. Complete the cross-repository JSON inventory and publish fresh integration
   checkpoints with exact evidence. Source pushes do not replace the installed
   daemon or constitute release acceptance.
