# Windows MLIR host tooling provenance

Scope: MLIR 22.1.8 tools for contributor validation and SMT-LIB proof export.
This does not admit Windows target code generation, linking or runtime calls.

Source: [official LLVM 22.1.8 release](https://github.com/llvm/llvm-project/releases/tag/llvmorg-22.1.8),
`llvm-project-22.1.8.src.tar.xz`, SHA256
`922f1817a0df7b1489272d18134ee0087a8b068828f87ac63b9861b1a9965888`.
The digest was checked against the release asset metadata before extraction.
The stock `mlir/lib/Target/SMTLIB/ExportSMTLIB.cpp` registers `--export-smtlib`.
There are no Clef-specific patches or plugins in this build.

Build host: Windows x64, Visual Studio 2026 Build Tools 18.5.1,
MSVC 19.50.35729.0 (toolset directory 14.50.35717), Ninja 1.12.1,
CMake 4.2.3-msvc3 bundled with Visual Studio. The `MlirBuild.fsx` recipe
records the build options in source: Release, X86 backend, MLIR project,
assertions/tests/DIA/zlib/zstd/libxml2/terminfo disabled, at most 12 compile
jobs and two link jobs. Python 3.14.4 is used by upstream's build machinery;
the contribution driver itself is F#.

The separately reviewed Windows executable digests are in
`src/Composer.Hosting/NativeToolchain.Windows.fs`. Linux retains its existing
manifest and identity. Windows `opt`, `llvm-dis` and linkers are supplied by
the separately pinned LLVM installation described in [contributor tooling](../CONTRIBUTING.md#windows-llvm-prerequisite).
The binding layer refuses unverified native tools on every host. Windows target
ABI and runtime validation are documented in [the Windows source profile](WINDOWS-TARGET.md).

The zip contains `bin/mlir-opt.exe`, `bin/mlir-translate.exe` and LLVM's
`LICENSE.TXT`. Installation checks executable contents, not just the archive
name or a version string. Package timestamps may differ; executable hashes
must match exactly. An independently rebuilt package that differs must not
be substituted by editing the installer to accept arbitrary hashes.

Reviewed package SHA256:
`e64e9645c940e514e05cc149d0022102186c9bb9374070edaede45644cc9430d`
(36,292,933 bytes). The tools depend on the Microsoft Visual C++ x64 runtime
(`MSVCP140`, `VCRUNTIME140`, `VCRUNTIME140_1`) and Windows system/UCRT libraries.
Install Microsoft's supported x64 Visual C++ Redistributable when those are
absent. The package does not bundle or substitute runtime DLLs.
