# Contributor tooling

Start with **Composer**, the CLI/orchestrator. `clef` is CCS, a library used by
Composer; Alex witnesses the graph published by CCS. Building the host does not
require first producing a Clef executable.

Install Git and a stable .NET 10 SDK. For a per-user SDK installed with
`dotnet-install`, set `DOTNET_ROOT` to that installation and add it to PATH;
the managed fixture apphosts need the runtime location too.
From the Composer checkout root, on Linux
or Windows:

```text
dotnet fsi tools/Dev.fsx -- bootstrap
dotnet fsi tools/Dev.fsx -- smoke
```

`bootstrap` clones missing build dependencies as sibling directories and prints
their revisions. It never pulls, switches or resets existing checkouts. `check`
checks the layout without cloning; `build` builds the compiler; `test` builds
the compiler and runs managed host checks without LLVM, a shell, or target runtime files. `smoke`
builds, runs those checks, and launches the actual CLI's help through
`dotnet Composer.dll`, avoiding platform-dependent apphost names.

Keep the working directory at Composer so `global.json` selects .NET 10 rather
than an installed preview SDK. The driver supplies
`-p:FSharpCoreImplicitPackageVersion=10.1.401` to the entire build graph, matching
the explicit references in Composer, CCS and Fidelity.PSG. Without it, newer
SDK patch releases can give sibling projects incompatible implicit versions.
For manual builds use the same property. Build Windows and Linux checkouts in
separate directories: sharing `obj`/`bin` between hosts is unsupported.

The maintained source entry point is `src/CLI/Program.fs`. Build dependencies
are `clef`, `Alex`, `Fidelity.PSG`, `BAREWire`, `Fidelity.Data` and `Thuja`.
Sample/source checking additionally needs `Fidelity.Platform` and the
dependencies declared by each `.fidproj`. Bootstrap follows the current default
branches; its revision output is the record for reproducing a run, not a lockfile.

## Host and target boundaries

`Composer.Hosting/HostPlatform.fs` owns executable paths and host install roots.
`Composer.Hosting/NativeLibraries.fs` owns LLVM C API loading for the Composer
assembly. `COMPOSER_LLVM_LIBRARY` selects one library explicitly; a missing
selection must fail rather than load a different installation. P/Invoke
signatures remain beside the LLVM operations that use them. The library must
export the LLVM C API required by those operations; finding a library alone is
not proof of compatible bitcode or backend support.

Host portability does not admit a new target. Linux ELF startup objects,
loaders, sysroots and ABI checks belong to `BackEnd/LLVM`, selected by the
project's target. Separate Linux and Windows manifests pin specific binaries.
The Windows manifest admits MLIR and LLVM host tools. LLVM can produce bitcode
and relocatable objects; executable links still require the declared target's
startup objects, sysroot and runtime.
The managed host checks do not claim Windows executable/runtime support.

On Windows, native executable discovery uses `.exe`, PATH uses `;`, and managed
toolchain installations are searched under `%LOCALAPPDATA%/Composer/toolchains`.
No Linux `/mnt/apps` roots are searched. The LLVM C API loader tries `LLVM-C.dll`
then `LLVM.dll`; `COMPOSER_LLVM_LIBRARY` can select a specific compatible library.
This does not install LLVM or certify its exports/version.

After building, `dotnet src/bin/Debug/net10.0/Composer.dll doctor --host-only`
reports the running managed host without requiring LLVM or MSYS2. Use `doctor`
without that flag to inspect native backend executables. Neither result admits
a Windows output target. Unsupported hosts and tools fail manifest admission.

## Downstream tooling checks

Apply the companion clef, Fidelity.PSG and Fidelity.Data portability changes
before running these checks. clef retains only lowercase `nuget.config`,
including its vendored incremental-compiler feed; NuGet supplies the package
root. PSG generated sources use LF checkouts for byte-for-byte drift tests.

```text
dotnet fsi tools/Dev.fsx -- proof-tools
dotnet fsi tools/Dev.fsx -- source-tools
dotnet fsi tools/Dev.fsx -- downstream
dotnet fsi tools/Dev.fsx -- source-tests
dotnet fsi tools/Dev.fsx -- harness
dotnet fsi tools/Dev.fsx -- ccs-tests
dotnet fsi tools/Dev.fsx -- compiler-regressions
dotnet fsi tools/Dev.fsx -- linux-proof-tests
```

`proof-tools` installs the checksum-verified cvc5 1.3.0 host binary under the
current user's toolchain directory. `downstream` and `ccs-tests` append that
directory to their own PATH; they do not change the user's environment.
`source-tools` clones Fidelity.Platform for source/proof checking. New clones
enable Git long paths locally, since that repository contains long documentation
paths. For an existing incomplete Windows checkout, set `git config
core.longpaths true` there and restore the missing tracked files after checking
for local changes.

`downstream` runs focused CCS solver checks, the full Alex/PSG/BAREWire/Data
suites and Composer process checks. `ccs-tests` runs the broader CCS suite and
writes TRX results. `source-tests` exercises the three source-verdict cache tests
using cvc5. The separate project-session proof test also needs the reviewed
MLIR toolchain described below. SMT export is part of stock upstream MLIR.
Source-semantic failures are reported as failures, not skipped.
`harness` builds Composer and its process fixtures before running timeout, exit-code, argument,
pipe-drainage and descendant-cleanup checks. Linux sessions and Windows Job
Objects are isolated in the process host and Windows adapter.

## Regression suite entry points

Use this driver for retained portability tests; it owns builds, solver PATH setup
and child exit-code propagation. A failed build or test stops the command with a
nonzero exit. Do not rely on binaries left by an earlier manual build.

| Command | Scope and prerequisites |
| --- | --- |
| `test` | Managed host regressions and matching Windows/Linux admission mutations; builds Composer first. |
| `harness` | Portable process runner regressions; builds Composer and both process fixtures first. |
| `downstream` | CCS host/solver suites, full Alex/PSG/BAREWire/Data suites and process ownership checks. |
| `compiler-regressions` | Shared storage, string-origin, requirement, numeric publication, sequence, loop, initialization and callable-boundary regressions, plus Windows source-platform cases; works on both hosts with cvc5. |
| `ccs-tests` | Full CCS suite, including tests outside the portability selection; failures remain failures. |
| `source-tests` | Source proof reuse with cvc5. |
| `mlir-tests` | Package/admission/export controls and source proof reuse with installed MLIR/cvc5. |
| `llvm-tests` | Native admission, bitcode/linking and LLVM C API storage checks. |
| `rocq-tests` | Real Rocq success, failure and stale-proof controls. |
| `windows-target-tests <kernel32.lib>` | Complete Windows PE/ABI/storage/execution suite, including audit mutations; cross-compiles on Linux and executes on Windows. |
| `target-tests <sysroot>` | Linux target startup/sysroot validation and direct LLD checks on either host. |
| `linux-proof-tests` | Shared memory witnesses, writable/literal storage, local-cell and initialization proof regressions; requires Linux/WSL and installed proof/native tools. |
| `linux-boundary-tests` | Linux ELF execution, snapshot/writable-buffer/closure artifact proofs and refusal mutations; requires LLVM, MLIR, cvc5 and Rocq. Windows PE coverage is in windows-target-tests. |
| `alex-analysis <Bozzetto-checkout>` | Linux/WSL: required external Alex combined analyzer, through its full leased wrapper. Requires the Bozzetto lease service; missing tooling or refused leases fail the command. |

Target OS and host OS are separate. Keep Windows and WSL build outputs in
separate checkouts. Run commands sequentially within each checkout. The focused
commands state their scope; they do not replace the full CCS suite or hide its
unrelated failures. Compiler and Linux proof selections write TRX results.

AIE host tool discovery accepts Windows virtual environments under
`Lib/site-packages` and Linux `lib/python*/site-packages`. Set
`PEANO_INSTALL_DIR` to an explicit installation if multiple environments exist.
Tool invocations preserve argument boundaries and use the host PATH separator.
These checks do not certify an installed Peano/XRT toolchain or add Windows
target executable/runtime support. Native artifact and generated-executable
suites still require their declared target tools and runtime inputs.

## Windows MLIR prerequisite

Install the reviewed [Windows x64 MLIR 22.1.8 zip](https://forge.spkez.dev/attachments/8183e223-503a-4777-839a-a462a3e4c9d2) attached to
[tracking issue 139](https://forge.spkez.dev/FidelityFramework/Composer/issues/139#issuecomment-7254),
then exercise the real source-proof path:

```text
dotnet fsi tools/Dev.fsx -- mlir-tools C:/downloads/mlir-22.1.8-windows-x64.zip
dotnet fsi tools/Dev.fsx -- mlir-tests
```

The installer checks each executable against `NativeToolchain.Windows.fs`
before publishing a staged installation. It rejects changed existing tools
without overwriting them. It does not add persistent PATH entries. Composer
finds these tools under `%LOCALAPPDATA%/Composer/toolchains/mlir-22.1.8/bin`.
The tests cover package corruption, missing/changed tools, backend refusal,
stock SMT export with real cvc5 sat/unsat calibration, and the three source
proof-reuse cases. The existing project-session test additionally compiles a
native executable: with LLVM installed, it passes tool admission and reaches
the cross-target Linux console sysroot/startup-object requirement. That test
remains unchanged; it is not part of `mlir-tests`.

To build tools for review, install Visual Studio C++ Build Tools with its
CMake/Ninja component and Python 3 (required by upstream LLVM's build). Then:

```text
dotnet fsi tools/Dev.fsx -- mlir-build C:/mlir-build
```

This F# driver downloads the checksum-pinned official source archive, builds
stock `mlir-opt` and `mlir-translate` with MSVC, and packages the binaries with
the upstream license. It preserves its source/build directory for diagnosis
and incremental rebuilds. Use a fresh directory for provenance review;
an archive checksum does not certify subsequent local source edits.
DIA debugging support is disabled so ATL headers are not required.
No plugins, source patches or custom dialects are added. A different compiler,
source tree or build path can produce different executable hashes. Rebuilt
binaries must be reviewed and pinned separately; building never updates the
admission manifest or installs unreviewed outputs. See
`tools/MLIR-WINDOWS.md` for the reviewed build's provenance and scope.

## Windows LLVM prerequisite

Download the official
[LLVM 23.1.3 Windows x64 archive](https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.3/clang%2Bllvm-23.1.3-x86_64-pc-windows-msvc.tar.xz).
Use the full archive, not the Windows installer:

```text
dotnet fsi tools/Dev.fsx -- llvm-tools C:/downloads/clang+llvm-23.1.3-x86_64-pc-windows-msvc.tar.xz
dotnet fsi tools/Dev.fsx -- llvm-tests
```

The installer checks the archive SHA256
`9ee6a2192fbb30c776415af529927f76ca6b5d1d55699bb1315f9878e610b5b8`,
extracts only `opt.exe`, `llvm-dis.exe`, `ld.lld.exe`, `lld-link.exe`
and `LLVM-C.dll`, then checks each file before publishing its staged
installation under `%LOCALAPPDATA%/Composer/toolchains/llvm-23.1.3/bin`.
It verifies existing installations and refuses changed files without overwriting
them. It requires Windows x64 and Windows' `tar`; it does not modify PATH.
The official binaries require the Microsoft Visual C++ runtime.

Composer prefers the installed C API DLL. An explicit `COMPOSER_LLVM_LIBRARY`
override remains exact and does not fall back to this installation.
Storage realization checks the DLL's version against the admitted optimizer.
The executable hashes are pinned in `NativeToolchain.Windows.fs`; the C API
hash is pinned by `InstallLlvm.fsx`. Linux pins are unchanged.

`llvm-tests` checks admission, missing overrides, altered executable rejection,
bitcode roundtrip and ThinLTO summaries, direct LLD generation of a relocatable
ELF object, and Composer's C API storage realization through a non-ASCII path.
This establishes host compilation prerequisites without running target code or
using a Clang driver for Composer IR. The project-session proof test still
requires a Linux target sysroot/startup objects on Windows; Windows console
startup, linker recipes, ABI and runtime validation are covered separately by
`windows-target-tests` and the [Windows source profile](tools/WINDOWS-TARGET.md).

For Linux/WSL LLVM installation, a version-matched C API build, and portable
Linux target sysroot/startup snapshots, see [Linux target prerequisites](tools/LINUX-TARGET.md).

For the required Rocq artifact-proof tool on Windows and WSL, including setup,
executable overrides and rejection tests, see [Rocq prerequisites](tools/ROCQ.md).
For the initial explicit AMD64 PE/COFF backend and Win32 runtime module, see
[Windows executable and source profile](tools/WINDOWS-TARGET.md), including its
supported storage forms, required proof gates and remaining scope limits.

The contributor driver provides `sysroot-export <directory>` on Linux and
`target-tests <exported-sysroot>` on either host.
