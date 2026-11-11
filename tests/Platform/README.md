# OS-specific regression suites

Run `dotnet fsi tests/Platform/Windows/Suite.fsx` on Windows, or
`dotnet fsi tests/Platform/Linux/Suite.fsx` on Linux. Both retain the shared
host/process checks and shared receipt replacement/deletion/during-execution
mutations; OS-specific admission mutations live in their respective directories.
`tools/Dev.fsx -- test` selects the matching host suite.

Target OS and host OS remain separate. `tests/WindowsTarget.Tests` checks PE
publication from either host and executes the result only on Windows;
`tests/LinuxTarget.Tests` checks the Linux target inputs. Use the documented
`windows-target-tests` and `target-tests` contributor commands to supply
their required SDK/sysroot inputs.
