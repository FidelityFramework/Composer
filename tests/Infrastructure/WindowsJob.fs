module WindowsJob

open System
open System.ComponentModel
open System.Runtime.InteropServices

[<Struct; StructLayout(LayoutKind.Sequential)>]
type private BasicLimits =
    val mutable PerProcessTime: int64
    val mutable PerJobTime: int64
    val mutable Flags: uint32
    val mutable MinimumWorkingSet: unativeint
    val mutable MaximumWorkingSet: unativeint
    val mutable ActiveProcesses: uint32
    val mutable Affinity: unativeint
    val mutable Priority: uint32
    val mutable Scheduling: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type private IoCounters =
    val mutable ReadOperations: uint64
    val mutable WriteOperations: uint64
    val mutable OtherOperations: uint64
    val mutable ReadBytes: uint64
    val mutable WriteBytes: uint64
    val mutable OtherBytes: uint64

[<Struct; StructLayout(LayoutKind.Sequential)>]
type private ExtendedLimits =
    val mutable Basic: BasicLimits
    val mutable Io: IoCounters
    val mutable ProcessMemory: unativeint
    val mutable JobMemory: unativeint
    val mutable PeakProcessMemory: unativeint
    val mutable PeakJobMemory: unativeint

module private Native =
    [<DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)>]
    extern nativeint CreateJobObjectW(nativeint attributes, string name)
    [<DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)>]
    extern nativeint OpenJobObjectW(uint32 access, bool inheritHandle, string name)
    [<DllImport("kernel32.dll", SetLastError = true)>]
    extern bool SetInformationJobObject(nativeint job, int infoClass, ExtendedLimits& limits, uint32 length)
    [<DllImport("kernel32.dll", SetLastError = true)>]
    extern bool AssignProcessToJobObject(nativeint job, nativeint processHandle)
    [<DllImport("kernel32.dll", SetLastError = true)>]
    extern bool TerminateJobObject(nativeint job, uint32 code)
    [<DllImport("kernel32.dll")>]
    extern bool CloseHandle(nativeint handle)
    [<DllImport("kernel32.dll")>]
    extern nativeint GetCurrentProcess()

let private require success =
    if not success then raise (Win32Exception(Marshal.GetLastPInvokeError()))

let environmentVariable = "COMPOSER_PROCESS_JOB"

[<AllowNullLiteral>]
type Job private (handle: nativeint, name: string) =
    let mutable closed = false
    member _.Name = name
    member _.Terminate() = Native.TerminateJobObject(handle, 1u) |> require
    interface IDisposable with
        member _.Dispose() =
            if not closed then
                closed <- true
                Native.CloseHandle handle |> ignore
    static member Create() =
        let name = "Local\\Composer-" + Guid.NewGuid().ToString("N")
        let handle = Native.CreateJobObjectW(0n, name)
        require (handle <> 0n)
        try
            let mutable basic = Unchecked.defaultof<BasicLimits>
            basic.Flags <- 0x2000u // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            let mutable limits = Unchecked.defaultof<ExtendedLimits>
            limits.Basic <- basic
            Native.SetInformationJobObject(handle, 9, &limits, uint32 (Marshal.SizeOf<ExtendedLimits>())) |> require
            new Job(handle, name)
        with _ ->
            Native.CloseHandle handle |> ignore
            reraise ()

// Join before launching children. The runner retains the sole handle so its
// termination also kills descendants, even after this host has already exited.
let joinFromEnvironment () =
    let name = Environment.GetEnvironmentVariable environmentVariable
    if String.IsNullOrWhiteSpace name then failwith "Missing Windows process job identity"
    let handle = Native.OpenJobObjectW(1u, false, name)
    require (handle <> 0n)
    try Native.AssignProcessToJobObject(handle, Native.GetCurrentProcess()) |> require
    finally Native.CloseHandle handle |> ignore
