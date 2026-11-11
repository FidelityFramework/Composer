# Windows console executables

The LLVM backend admits `x86_64-pc-windows-msvc` console executables. The
`Windows_x86_64_Console` source platform admits scalar `let main ()` programs
whose current source result range fits a signed 32-bit exit status. Publication
requires the existing source/MLIR solver gates and a fresh PE/Rocq receipt.
The matching platform also declares 64-KiB budgets for a readonly string pool
and writable integer/Boolean program slots. These are application budgets,
not Windows memory limits.

## Prerequisites and verification

Provision the existing managed LLVM 23.1.3 tools and matching LLVM C API library
first (see [contributor setup](../CONTRIBUTING.md)). Supply an x64 Windows SDK `kernel32.lib` explicitly:

```powershell
dotnet fsi tools/Dev.fsx -- windows-target-tests 'C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/um/x64/kernel32.lib'
```

Install the Windows SDK through its official installer if this file is absent.
The SDK version in the example is not a compiler default. Import archives are
hashed by `Codegen.resolveArchives`, validated again and snapshotted for linking.
The compiler does not search an installed SDK, use `LIB`, invoke a compiler
driver, or silently add CRT libraries. SDK files are not redistributed here.
The tests compile source, check Rocq evidence and link on both hosts; PE execution is checked on Windows.
Linux LLVM admission now includes `lld-link`, the COFF personality of the same
checksum-pinned `lld` executable. Fresh `llvm-tools` installations extract its
official alias. Existing Linux installations from the ELF-only prerequisite can
add `bin/lld-link -> lld` to that verified installation, then rerun `llvm-tools`
with the original archive and `llvm-tests`; changed binaries still fail checks.

The test verifies PE32+/AMD64, Kernel32 imports, exact redirected output,
exit status, retained multi-module input observation and output-independent
recipe identity. Missing or changed archives and unsupported target options
must fail while preserving an existing output.

## Source project

With this project beside the sibling Fidelity.Platform checkout:

```toml
[package]
name = "WindowsHello"
version = "0.1.0"
[compilation]
target = "cpu"
[dependencies]
platform = { path = "../Fidelity.Platform/Profiles/Windows_x86_64_Console/Fidelity.Platform.fidproj" }
[build]
sources = ["Program.clef"]
output_kind = "console"
[link]
libraries = ["kernel32"]
archives = { kernel32 = "C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/um/x64/kernel32.lib" }
```

```fsharp
module WindowsHello
let main () = 37
```

Run `composer compile Program.fidproj -o program.exe`. Select the archive path
explicitly for the host; WSL can use the SDK archive through `/mnt/c/...`.
Use matching CCS, PSG schema 49 and Fidelity.Platform changes. Provision cvc5,
stock MLIR and Rocq as described in the contributor setup.

The existing source-owned physical entry is `i64 main(i32 unit)`. A separate
startup module passes the unit carrier and converts the proven bounded result
to the Win32 32-bit status. Command-line arguments are not supplied.

The proof directory retains solver evidence, `MemoryMap.v/.vo`,
`artifact-receipt.json` (stage `pe-rocq`), both observed bitcode inputs and
`windows-entry.json` with their hashes and the selected loading/archive contract.
PE sections are byte-accounted and bounded; machine-code equivalence, compiler
correctness, loader behavior and Kernel32 behavior remain explicit assumptions.
Missing proofs, stale linker inputs, malformed PE images and unsupported entry
contracts refuse publication without replacing an existing output.

Module scalar slots, their startup initialization and subsequent assignments
are admitted with exact source inventory and typed access correspondence.
String literals and standalone string lengths retain the same source pool,
sentinel, view and layout proofs as the ELF path. For example:

```fsharp
module WindowsStorage
let mutable state = 37
let main () =
    state <- 41
    if state = 41 && "retained pool".Length = 13 then 37 else 1
```

Each writable object occupies a dedicated file-backed PE section. The final
VirtualSize must equal the source extent; every page-rounded allocation counts
against the shared source space. The pool occupies a separate readonly section
whose extent and bytes must match the source plan. Loader relocations and import
fixups cannot overlap either kind of source storage. The proof directory also
records these commitments in `windows-storage.json`.

## Compartments

- `ElfLink.fs` owns the existing ELF startup, sysroot and libc recipe.
- `WindowsLink.fs` owns PE/COFF flags, explicit import inputs and option admission.
- `WindowsRuntime.fs` supplies an explicitly selected LLVM module. Callers
  realize it and their program separately, then pass both bitcode inputs through
  `Codegen.linkBitcode`. It is never automatically injected into source output.
- `WindowsAbi.fs` admits the source unit-entry/range contract, observes the exact
  startup calls and composes the two-module source link.
- `PeArtifact.fs` owns bounded PE headers, sections, imports and loader-directory
  admission plus PE-specific Rocq facts. `ArtifactProof.fs` retains shared gates.
- `WindowsStorage.fs` owns PE allocation layout, final-section correspondence
  and aggregate page budgets; `StorageCommitment.fs` retains ELF placement and
  the shared LLVM C API realization.
- `ScalarStorageArtifacts.fs` checks source scalar slots, exact store operands,
  zero-index accesses and startup ordering independently of the object format.
- `ArrayStorageArtifacts.fs` checks immutable and local mutable integer arrays,
  exact initialization/store operands and source-ordered bounds guards.
- `LocalScalarArtifacts.fs` checks source-owned local Boolean/integer cells,
  exact initialization, zero-index reads/writes and activation ownership.
- `WindowsArrayStorage.fs` checks immutable PE array sections and shared budgets.
  `WindowsStackStorage.fs` checks the actual LLVM local allocation inventory and
  emits bounded layout/capacity and conditional runtime-bounds Rocq claims.
- `WindowsRequirements.fs` owns UTF-8 stderr diagnostics and termination through
  Win32, including partial writes. A failed bounds requirement exits with status 1.
- `Codegen.fs` retains the common LLVM realization, archive freshness,
  observation, ThinLTO cache and direct LLD route.

The runtime contract is `i32 main()` with no arguments. `composer_entry` passes
its result to `ExitProcess`. `composer_windows_stdout(ptr, i32)` borrows a byte
buffer for one synchronous `WriteFile`, using `GetStdHandle(-11)`. It returns
false for missing/invalid handles, failed writes or partial writes. It does not
retry, translate newlines, close standard handles, or perform CRT initialization.
The target triple selects the Windows x64 calling convention.

References: [Windows x64 ABI](https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention),
[GetStdHandle](https://learn.microsoft.com/en-us/windows/console/getstdhandle),
[WriteFile](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-writefile),
[ExitProcess](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-exitprocess),
[LLD Windows support](https://lld.llvm.org/windows_support.html),
[PE format](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format),
[x64 unwind metadata](https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64).
The PE reader admits only version-1 unwind records with no handler, chain or frame
register, and register-push/small-stack-allocation codes. Other unwind forms are
rejected; this structural validation does not prove unwind/machine-code equivalence.

## Remaining target work

Immutable literal integer arrays and their module descriptor slots are admitted.
Local mutable literal integer arrays use CCS-published closed stack lifetimes;
their page-independent source backing budget is 1024 bytes per activation, with
16-byte allocation rounding. This budget excludes ABI frame overhead and is not
a proof against recursive stack exhaustion. LLVM allocations must remain static
and in the owning function's entry block. Runtime indices retain both bounds
checks before each read or write; negative indices and indices equal to length
terminate before accessing the backing. Conditional Rocq bounds claims do not
claim instruction-level equivalence.

General foreign-call ABI, module-level mutable backing, escaping/heap arrays,
dynamic allocation, adaptations beyond published integer extension/truncation,
general records/unions and richer entry contracts need separate correspondence.
Local scalar/counter storage uses explicit CCS stack accounts, including counters
introduced by source `for` loops. Scalars and arrays share the same activation
budget and complete LLVM allocation census. Addressed/captured cells and local
allocations inside branch/loop bodies require separate lifetime/placement accounts.
Ascending, descending and settled runtime-bound loops are covered. CCS prunes
statically empty counted loops and constant-selected dead bodies before numeric
and memory settlement, preserving ordered bound and guard evaluation. Mutable
or unknown conditions do not gain pruning authority from cached ranges. The
backend consumes the resulting source graph without manufacturing carriers for
unreachable values or weakening publication checks.
Pruning uses literal/immutable constants and the fresh counted-loop initialization
frontier; arithmetic requiring overflow settlement remains unpruned. Saturation
artifacts include `01a_dead_body_recipes.json` to retain source rewrite provenance.
Zero-fill-only PE sections are not admitted by this profile;
zero-valued source slots use retained file-backed sections. MinGW, ARM64, DLLs, custom CPU selection,
CRT startup, command-line arguments, exceptions and TLS are outside this slice.

Host prerequisite audit on Windows: managed smoke, process harness, LLVM/C API,
MLIR/cvc5, Rocq and Linux sysroot gates passed before this target work. These
checks cover the current CPU toolchain path; they do not certify every optional
hardware backend or all language regressions.
