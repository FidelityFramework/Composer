#load "../../src/Composer.Hosting/HostPlatform.fs"
#load "../../src/Composer.Hosting/NativeLibraries.fs"

open System
open System.IO
open System.Runtime.InteropServices
open Composer.Hosting

type Marker = class end

module Probe =
    [<DllImport(NativeLibraries.Llvm, EntryPoint = "GetCurrentProcessId")>]
    extern uint32 WindowsPid()
    [<DllImport(NativeLibraries.Llvm, EntryPoint = "getpid")>]
    extern int LinuxPid()

// Exercise the actual resolver with a system library, without requiring LLVM.
let missing = fsi.CommandLineArgs |> Array.contains "--missing"
let selected =
    if missing then Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), "absent-library")
    elif OperatingSystem.IsWindows() then Path.Combine(Environment.SystemDirectory, "kernel32.dll")
    else "libc.so.6"
Environment.SetEnvironmentVariable("COMPOSER_LLVM_LIBRARY", selected)
NativeLibraries.registerLlvm typeof<Marker>.Assembly
NativeLibraries.registerLlvm typeof<Marker>.Assembly
try
    let pid = if OperatingSystem.IsWindows() then int (Probe.WindowsPid()) else Probe.LinuxPid()
    if missing then failwith "Missing explicit override fell through to another library"
    if pid <> Environment.ProcessId then failwithf "Incorrect native result: %d" pid
    printfn "Native resolver loaded the explicit host library and returned the actual process ID."
with :? DllNotFoundException as error when missing ->
    if not (error.Message.Contains selected) then failwith "Missing override diagnostic lost its path"
    printfn "Missing explicit native library refused without fallback."
