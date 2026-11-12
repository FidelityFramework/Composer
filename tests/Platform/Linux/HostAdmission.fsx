#load "../../../src/Composer.Hosting/HostPlatform.fs"

open System
open Composer.Hosting

if not (OperatingSystem.IsLinux()) then failwith "Run this suite on Linux."
let require label value = if not value then failwith label
for name in ["opt.exe.";"opt.exe ";"\"opt.exe\""] do
    require "Linux literal filenames retain their spelling" (HostPlatform.hasCanonicalExecutableSpelling name && HostPlatform.toolName name=name)
require "Linux executable names retain case" (HostPlatform.toolName "OPT"="OPT")
require "Linux executable names have no added suffix" (HostPlatform.executableName "opt"="opt")
printfn "Linux host admission checks passed."
