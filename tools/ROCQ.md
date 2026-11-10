# Rocq artifact-proof prerequisite

Composer requires `rocq compile` and Stdlib (`ZArith`, `Lia`, `List`) to check
its generated artifact proofs. cvc5 source/MLIR checks do not replace this gate.
Rocq 9.1.0 is the tested host prerequisite; this adds no Windows target ABI or
runtime support. The current artifact model remains Linux AMD64 ELF.

## Discovery

Explicit paths passed to the proof checker stay exact. For the default `rocq`
command, Composer uses `COMPOSER_ROCQ` when set (a path to the executable), then
its managed `rocq-9.1.0/bin` directory, then PATH. Windows names receive `.exe`.
An unavailable explicit override fails without falling back to another tool.
The proof receipt still records the actual executable path, version, hash,
arguments, source hash and fresh checked-object hash. Rocq and its installed
libraries remain trusted dependencies; this is not a new proof trust policy.

## Windows x64

Install [7-Zip](https://www.7-zip.org/) with NSIS extraction support. Download
the **signed** Windows x86_64 installer from
[Rocq Platform 2026.07.0](https://github.com/rocq-prover/platform/releases/tag/2026.07.0):

`signed_Rocq-Platform-release-2026.07.0-version.9.1-Windows-x86_64.exe`

SHA256: `88e0c12d25762ab64325dbfff209416820bb46e01b92a51fe7b60a914eb8be68`.

From the Composer checkout:

```powershell
dotnet fsi tools/Dev.fsx -- rocq-tools C:\downloads\signed_Rocq-Platform-release-2026.07.0-version.9.1-Windows-x86_64.exe 'C:\Program Files\7-Zip\7z.exe'
dotnet fsi tools/Dev.fsx -- rocq-tests
```

The setup script checks the archive digest, extracts its `bin` and `lib` trees
and Rocq license documents into a staging directory, and compiles a real Stdlib
proof before publishing to `%LOCALAPPDATA%/Composer/toolchains/rocq-9.1.0`.
It does not execute the graphical installer or alter file associations.
A local file-digest receipt detects subsequent changes on repeated setup;
modified installations are refused rather than overwritten. The receipt is a
local installation record, not an additional vendor signature.

The Platform distribution needs its `bin` directory for DLL loading and its
`lib/findlib.conf` and `lib` directory for OCaml plugin discovery. Composer sets
PATH, OCAMLFIND_CONF and OCAMLPATH only on the Rocq process when this Windows
package layout is present. Keep the installation tree together; copying only
`rocq.exe` is insufficient. The package contains more libraries than Composer
requires, preserving the official distribution's dependency layout.

## Linux / WSL

Use the [official opam installation instructions](https://rocq-prover.org/install).
For an existing compatible switch, select its executable explicitly without
changing the active switch or global PATH:

```sh
export COMPOSER_ROCQ="$(opam var bin --switch=YOUR_SWITCH)/rocq"
dotnet fsi tools/Dev.fsx -- rocq-tests
```

The validated WSL installation uses Rocq core/runtime 9.1.0, OCaml 4.14.2 and
Stdlib 9.2.0. For a new isolated switch with opam and build prerequisites already
installed:

```sh
opam switch create composer-rocq-9.1.0 ocaml-base-compiler.4.14.2 --no-switch
opam install --switch=composer-rocq-9.1.0 rocq-core.9.1.0 rocq-stdlib.9.2.0
export COMPOSER_ROCQ="$(opam var bin --switch=composer-rocq-9.1.0)/rocq"
dotnet fsi tools/Dev.fsx -- rocq-tests
```

These commands build via opam; no Windows executable is invoked from WSL.
Version output alone is insufficient: `rocq-tests` calls the production artifact
checker, compiles a valid Stdlib arithmetic proof in a path with spaces, rejects
an invalid proof after deleting a previous `.vo`, and rejects a missing tool.
It is a separate provisioned test project; ordinary `Dev.fsx -- test` only runs
managed discovery checks. Full source publication also requires the earlier
cvc5, MLIR, LLVM C API and [target sysroot prerequisites](LINUX-TARGET.md).
