# OS-specific regression suites

Run `dotnet fsi tools/Dev.fsx -- test` from Composer. It builds the required
assemblies and selects `Windows/Suite.fsx` or `Linux/Suite.fsx`. Both retain the shared
host/process checks and shared receipt replacement/deletion/during-execution
mutations; OS-specific admission mutations live in their respective directories.
Use `compiler-regressions` for shared compiler and Windows source-platform
regressions, and `linux-proof-tests` for shared Linux proof/storage regressions.
The driver supplies the solver environment; do not reconstruct audit commands.

Target OS and host OS remain separate. `tests/WindowsTarget.Tests` checks PE
publication from either host and executes the result only on Windows;
`tests/LinuxTarget.Tests` checks the Linux target inputs. Use the documented
`windows-target-tests` and `target-tests` contributor commands to supply
their required SDK/sysroot inputs.
