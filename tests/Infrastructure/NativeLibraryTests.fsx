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
let first = NativeLibraries.registerLlvm typeof<Marker>.Assembly
let second = NativeLibraries.registerLlvm typeof<Marker>.Assembly
if first <> second then failwith "Idempotent registration returned different results"
match second with
| Ok () when missing -> failwith "Missing explicit override fell through to another library"
| Error message when not missing -> failwithf "Unexpected native load error: %s" message
| Error message ->
    if not (message.Contains selected) then failwith "Missing override diagnostic lost its path"
    if Option.isSome (NativeLibraries.loadedLlvm ()) then failwith "Missing override recorded a loaded library"
    printfn "Missing explicit native library refused without fallback."
| Ok () ->
    let pid = if OperatingSystem.IsWindows() then int (Probe.WindowsPid()) else Probe.LinuxPid()
    if pid <> Environment.ProcessId then failwithf "Incorrect native result: %d" pid
    match NativeLibraries.loadedLlvm () with
    | Some (candidate, handle) when candidate = selected && handle <> 0n -> ()
    | None -> failwith "Native resolver did not record loaded library: None"
    | Some (candidate, handle) -> failwithf "Native resolver recorded unexpected library '%s' (handle 0x%x)" candidate (int64 handle)
    printfn "Native resolver loaded the explicit host library and returned the actual process ID."
