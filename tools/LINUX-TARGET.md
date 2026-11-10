# Linux host tools and explicit target inputs

LLVM host tools and target runtime files are separate prerequisites. Windows
can generate Linux ELF with its admitted LLVM tools and an explicit Linux
sysroot. It cannot run that ELF directly. These instructions add no Windows
target ABI, startup objects or runtime implementation.

## Linux/WSL LLVM and MLIR

Download these official release archives:

- [LLVM 23.1.3 Linux x64](https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.3/LLVM-23.1.3-Linux-X64.tar.zst),
  SHA256 `14d2f701eb68fb799001bdea6231048f3990690fa2f406d563555ff8f744daba`.
- [LLVM/MLIR 22.1.8 Linux x64](https://github.com/llvm/llvm-project/releases/download/llvmorg-22.1.8/LLVM-22.1.8-Linux-X64.tar.xz),
  SHA256 `df0e1ecf16caf3489a272a5eea4eec9b0d82878f6477fa309504f918a0006384`.

Run from the Composer directory in Linux/WSL with .NET 10 on PATH:

```sh
dotnet fsi tools/Dev.fsx -- llvm-tools /downloads/LLVM-23.1.3-Linux-X64.tar.zst
dotnet fsi tools/Dev.fsx -- mlir-tools /downloads/LLVM-22.1.8-Linux-X64.tar.xz
```

GNU tar, xz and zstd are required. The LLVM zstd archive uses a 1 GiB decoder
window; the installer passes `zstd --long=30`. Installers verify archive and
executable hashes, stage extraction and refuse changed existing files. The
release binaries match the existing Linux manifest exactly; no hashes or
versions were relaxed. Managed locations under `~/.local/toolchains` precede
PATH discovery, so the system LLVM installation need not change. The LLVM
package's `lld` binary is retained as the target of its `ld.lld` symlink.
Runtime dependencies include glibc, libstdc++, libgcc, libm and zlib.

The official Linux binary archive does not ship the LLVM C API shared library.
Storage realization needs the same full version as `opt`; a newer apt package
is not interchangeable. Download the official
[23.1.3 source archive](https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.3/llvm-project-23.1.3.src.tar.xz),
SHA256 `c44186a7762ed28954be72e5ff6df9808e0779d4f1bf014ecc4e7e211d31ee34`.
With a C/C++ compiler, CMake, Ninja and upstream's Python prerequisite installed:

```sh
dotnet fsi tools/Dev.fsx -- llvm-library-build /downloads/llvm-project-23.1.3.src.tar.xz "$HOME/.local/toolchains/llvm-library-23.1.3"
export COMPOSER_LLVM_LIBRARY="$HOME/.local/toolchains/llvm-library-23.1.3/build/lib/libLLVM.so"
dotnet fsi tools/Dev.fsx -- llvm-tests
dotnet fsi tools/Dev.fsx -- mlir-tests
```

The F# builder preserves source/build directories for incremental builds.
Use a fresh directory for provenance review: the archive checksum does not
certify later source edits. It builds the stock X86 LLVM shared library and
does not change admission manifests or system libraries. The explicit library
override is process environment configuration; Composer checks its version
against the admitted optimizer before storage realization.

## Export the Linux target sysroot

On Debian/Ubuntu x86-64 with `libc6:amd64` and `libc6-dev:amd64` installed:

```sh
dotnet fsi tools/Dev.fsx -- sysroot-export /mnt/c/clef-toolchains/linux-x64-sysroot
```

The exporter copies the installed crt1/crti/crtn objects, libc linker script,
libc_nonshared archive, libc and loader. It follows symlinks into ordinary
files so Windows needs no symlink privileges, verifies ELF class/architecture,
and writes OS/package provenance plus per-file SHA256 in
`composer-sysroot.json`. It refuses incomplete inputs or changed existing
snapshots and detects input changes during export. The receipt records a local
snapshot, not a vendor signature or a general-purpose SDK.

This snapshot covers the glibc x86-64 console link prerequisites. Additional
project libraries, headers, C++ runtimes and other target architectures require
their own explicit inputs. Its libc linker script keeps target-absolute paths;
LLD resolves those within the supplied sysroot.

On Windows, validate and use the snapshot:

```text
dotnet fsi tools/Dev.fsx -- target-tests C:/clef-toolchains/linux-x64-sysroot
dotnet src/bin/Debug/net10.0/Composer.dll compile path/to/project.fidproj --sysroot C:/clef-toolchains/linux-x64-sysroot
```

The test links real IR through the canonical backend twice: discovered startup
objects and explicit startup objects. It inspects ELF machine and interpreter,
rejects absent inputs and an empty root, and never executes target code.
The CLI also accepts `--link-start-file`, `--link-end-file`,
`--link-library-path` and `--dynamic-linker`; the last is a target path,
never a Windows path. No implicit sysroot or host-runtime fallback is added.

Full source compilation additionally requires the project's platform dependency,
cvc5 and the existing artifact-proof tools, including Rocq. Successful linking
does not imply that those later proof/publication gates have passed.
