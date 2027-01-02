open System
open System.Diagnostics
open System.IO
open System.Text.Json
open System.Text.RegularExpressions

let compiler = fsi.CommandLineArgs |> Array.tryItem 1 |> Option.defaultValue "clef"
let work = Directory.CreateTempSubdirectory("a2b-")
let run file args =
    let info = ProcessStartInfo(file, UseShellExecute=false, RedirectStandardOutput=true, RedirectStandardError=true)
    for arg in args do info.ArgumentList.Add arg
    use child = Process.Start info
    let stdout = child.StandardOutput.ReadToEndAsync()
    let stderr = child.StandardError.ReadToEndAsync()
    child.WaitForExit()
    child.ExitCode, stdout.Result + "\n" + stderr.Result

let prop (name:string) (item:JsonElement) = item.GetProperty name
let number name item = (prop name item).GetInt32()
let check id suffix =
    let label = sprintf "O%02d%s" id suffix
    let path = Path.Combine(__SOURCE_DIRECTORY__, "a2b_occupancy", label + ".clef")
    let native = List.contains id [7;8;9;10;17;20]
    let common = ["compile"; path; "--no-cache"; "--jobs"; "1"; "--cache-dir";work.FullName]
    let rc, output = run compiler (common @ ["--check-only";"--analysis";"--shadow-kernel";"--verify-form";"--verify-freeze";"--diag-format";"json"])
    let lines = output.Split('\n') |> Array.filter (fun s -> s.StartsWith "{")
    if lines.Length <> 1 then failwithf "exit %d, missing analysis JSON\n%s" rc output
    use doc = JsonDocument.Parse lines.[0]
    let root = doc.RootElement
    let summary = prop "summary" root
    let codes = [for d in (prop "diagnostics" root).EnumerateArray() do (prop "code" d).GetString()]
    let require test message = if not test then failwith message
    require (number "satCount" (prop "proofTables" summary) = 0) "saturation"
    match id with
    | 11 | 12 | 13 | 14 | 15 | 16 | 18 | 19 ->
        let code, category =
            match id with
            | 14 | 18 -> "CCS8489", "TypeInvariantInvalidTarget"
            | 13 | 16 | 19 -> "CCS8483", "ArrayBoundsUnsettled"
            | 12 -> "CCS8350", "ArrayIndexBounds"
            | _ -> "CCS8482", "TypeInvariantRefuted"
        let categories = [for d in (prop "diagnostics" root).EnumerateArray() do (prop "category" d).GetString()]
        require (rc = 1 && codes = [code] && categories = [category])
            (sprintf "expected %s %s, exit %d diagnostics %A %A" code category rc codes categories)
        code
    | _ ->
        require (rc = 0 && (prop "ok" root).GetBoolean()) (sprintf "exit %d diagnostics %A" rc codes)
        for pattern in [@"shadow-kernel: OK .*diffs=0\b"; @"uncoveredObs=0 uncoveredCts=0 uncoveredDecls=0 rejectedCerts=0 emittedDiffs=0\b"; @"form-kernel: .*impure=0 cycles=0 vac=0 diffs=0\b"; @"freeze-barrier: stage=verification OK"] do
            require (Regex.IsMatch(output, pattern)) ("missing " + pattern)
        let ct = prop "contracts" summary
        require (number "proved" ct = number "total" ct) "unproved contract"
        let telemetry = root |> prop "saturation" |> prop "kernelTelemetry"
        let total = number "ArrBounds" (prop "obligationsByKind" telemetry)
        let pending = number "ArrBounds" (prop "pendingByKind" telemetry)
        if native then
            let exe = Path.Combine(work.FullName, label + (if OperatingSystem.IsWindows() then ".exe" else ""))
            let build, log = run compiler (common @ ["-o";exe])
            require (build = 0) log
            let result, _ = run exe []
            require (result = 0) (sprintf "native exit %d" result)
            "native"
        else
            let wanted = if id <= 3 && suffix = "" then 24 elif id <= 4 then 12 elif id = 5 then 2 else 3
            require (total = wanted && pending = 0) (sprintf "ArrBounds total=%d pending=%d" total pending)
            sprintf "%d/%d" total total

let mutable passed = 0
try
    for id in 1..20 do
        try
            let result = check id ""
            // A preceding declaration changes token and node indices. Exercise the alias alone too.
            let result = if id = 3 then result + " isolated " + check id "_isolated" else result
            printfn "PASS O%02d %s" id result
            passed <- passed + 1
        with ex -> printfn "FAIL O%02d %s" id ex.Message
finally
    work.Delete(true)
printfn "A2b occupancy %d/20" passed
if passed <> 20 then exit 1
