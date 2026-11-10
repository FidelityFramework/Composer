# Contributor tooling

Start with **Composer**, the CLI/orchestrator. `clef` is CCS, a library used by
Composer; Alex witnesses the graph published by CCS. Building the host does not
require first producing a Clef executable.

Install Git and a stable .NET 10 SDK. From the Composer checkout root, on Linux
or Windows:

```text
dotnet fsi tools/Dev.fsx -- bootstrap
dotnet fsi tools/Dev.fsx -- smoke
```

`bootstrap` clones missing build dependencies as sibling directories and prints
their revisions. It never pulls, switches or resets existing checkouts. `check`
checks the layout without cloning; `build` builds the compiler; `test` runs
managed host checks without LLVM, a shell, or target runtime files. `smoke`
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
project's target. The native-tool manifest pins specific Linux binaries;
Windows needs separately reviewed hashes before running those artifact gates.
The managed host checks do not claim Windows executable/runtime support.

On Windows, native executable discovery uses `.exe`, PATH uses `;`, and managed
toolchain installations are searched under `%LOCALAPPDATA%/Composer/toolchains`.
No Linux `/mnt/apps` roots are searched. The LLVM C API loader tries `LLVM-C.dll`
then `LLVM.dll`; `COMPOSER_LLVM_LIBRARY` can select a specific compatible library.
This does not install LLVM or certify its exports/version.

After building, `dotnet src/bin/Debug/net10.0/Composer.dll doctor --host-only`
reports the running managed host without requiring LLVM or MSYS2. Use `doctor`
without that flag to inspect native backend executables. Neither result admits
a Windows output target. The pinned native artifact gate currently supports
Linux x64 only and reports that explicitly on other hosts.

Known upstream checkout issue: clef currently tracks both `NuGet.config` and
`nuget.config`. Windows reports a case collision; the lowercase version contains
the required `vendor/Fidelity.FSharp.Incremental` feed. The tested checkout
retained that feed and restored successfully. Do not arbitrarily remove either
file as a bootstrap step; canonicalizing it is a clef-owned follow-up.

The regression runner and native/compiler suites include Linux process-group,
shell and native-artifact tests. Run those in their supported Linux environment;
do not interpret the managed `test` command as their replacement.
