# Windows executable foundation

The low-level LLVM backend admits `x86_64-pc-windows-msvc` console executables.
This is not yet a Windows Clef source-publication profile. Source publication
still refuses targets without the required artifact proof correspondence.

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
The test runs the executable on Windows; elsewhere it checks linking only.
Linux LLVM admission now includes `lld-link`, the COFF personality of the same
checksum-pinned `lld` executable. Fresh `llvm-tools` installations extract its
official alias. Existing Linux installations from the ELF-only prerequisite can
add `bin/lld-link -> lld` to that verified installation, then rerun `llvm-tools`
with the original archive and `llvm-tests`; changed binaries still fail checks.

The test verifies PE32+/AMD64, Kernel32 imports, exact redirected output,
exit status, retained multi-module input observation and output-independent
recipe identity. Missing or changed archives and unsupported target options
must fail while preserving an existing output.

## Compartments

- `ElfLink.fs` owns the existing ELF startup, sysroot and libc recipe.
- `WindowsLink.fs` owns PE/COFF flags, explicit import inputs and option admission.
- `WindowsRuntime.fs` supplies an explicitly selected LLVM module. Callers
  realize it and their program separately, then pass both bitcode inputs through
  `Codegen.linkBitcode`. It is never automatically injected into source output.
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
[LLD Windows support](https://lld.llvm.org/windows_support.html).

## Remaining target work

Windows source platform and boundary ABI witnesses, source startup selection,
PE memory/import correspondence and Rocq artifact proof admission must be added
before general Clef source publication. Source-owned writable storage, static
string pools and immutable array storage are not admitted through this initial
Windows whole-program backend entry. MinGW, ARM64, DLLs, custom CPU selection,
CRT startup, command-line arguments, exceptions and TLS are outside this slice.

Host prerequisite audit on Windows: managed smoke, process harness, LLVM/C API,
MLIR/cvc5, Rocq and Linux sysroot gates passed before this target work. These
checks cover the current CPU toolchain path; they do not certify every optional
hardware backend or all language regressions.
