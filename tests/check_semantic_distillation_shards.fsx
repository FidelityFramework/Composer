// @spec-test: rule.saturation.identity@0239, rule.saturation.dependencies@0239
open System
open System.IO
open System.Diagnostics

let compiler = Path.GetFullPath fsi.CommandLineArgs.[1]
let fixtures = Path.Combine(__SOURCE_DIRECTORY__, "semantic_distillation_shard")
let work = Directory.CreateTempSubdirectory("clef-projections-").FullName
let file name = Path.Combine(work, name)
let writer = file "ProjectionWriter.exe"
let run exe args =
    let info = ProcessStartInfo(exe, UseShellExecute=false, CreateNoWindow=true, RedirectStandardOutput=true, RedirectStandardError=true)
    for arg in args do info.ArgumentList.Add arg
    use child = Process.Start(info)
    let stdout = child.StandardOutput.ReadToEndAsync()
    let stderr = child.StandardError.ReadToEndAsync()
    child.WaitForExit()
    child.ExitCode, stdout.Result + stderr.Result
let success = function
    | 0, _ -> ()
    | rc, msg -> failwithf "exit %d %s" rc msg
let check flag path =
    run compiler ["compile"; Path.Combine(fixtures,"Projection.clef"); "--check-only"; "--analysis"
                  "--no-cache"; flag; "1"; "2"; path]

try
    run compiler ["compile"; Path.Combine(fixtures,"ProjectionWriter.fidproj"); "--jobs"; "1"; "--no-cache"; "-o"; writer] |> success
    check "--internal-check-shard" (file "worker") |> success
    let bytes = File.ReadAllBytes(file "worker")
    let words = Array.init (bytes.Length / 8) (fun i -> BitConverter.ToInt64(bytes, i*8))
    let dictionary = 30 + int words.[30]
    let fn = dictionary + 5 * int words.[29] + 6 * int words.[12] + 11 * int words.[13] + 8 * int words.[14]
    let premise = fn + 3 + 5
    let snap = premise + 5 + 4 + 2
    let arg = snap + 2
    if words.[15..18] <> [|1L;1L;0L;0L|] || words.[fn+1] <> 2L || words.[premise] <> 6L ||
       words.[premise+2] <> 1L || words.[premise+4] <> 0L ||
       words.[snap-2..snap+1] <> [|0L;1L;0L;3L|] ||
       words.[arg+19] <> 0L || words.[arg+22] <> words.[premise+3] then
        failwith "expected a record projection and a three-argument recursive call"
    let mutable failures = 0
    let verify name valid (rows: int64 array) =
        File.WriteAllBytes(file "payload", Array.collect (fun (v:int64) -> BitConverter.GetBytes v) rows)
        run writer [file "payload"; file "test"] |> success
        let rc, msg = check "--internal-verify-shard" (file "test")
        if valid then
            success (rc, msg)
            printfn "accepted %s" name
        elif rc <> 0 && msg.Contains("shard verification rejected (fail-closed)") then
            printfn "rejected %s" name
        else
            failures <- failures + 1
            eprintfn "FAIL %s (exit %d) %s" name rc msg
    verify "original" true words
    for name, index, value in
        [ "scalar replaced by zero-offset length sentinel", premise+2, -1L
          "invalid sentinel", premise+2, -2L
          "missing scalar", premise+2, 3L
          "record as scalar", premise+2, 2L
          "wrong record", premise+1, 2L
          "sum missing second scalar", premise+3, -1L
          "wrong snapshot receiver", arg+19, 2L
          "absent snapshot receiver", arg+19, -2L
          "snapshot base not scalar", arg+4, 2L
          "invalid same parameter", arg+1, -2L
          "unpaired field", arg+22, -1L ] do
        let rows = Array.copy words
        if name = "sum missing second scalar" then
            rows.[premise] <- 7L
            rows.[premise+1] <- words.[dictionary+5]
        rows.[index] <- value
        verify name false rows
    // Drop the third argument in every column, preserving the wire framing.
    let short = Array.concat [words.[..snap]; [|2L|]; [| for i in 0..8 do yield! words.[arg+i*3..arg+i*3+1] |]; words.[arg+27..]]
    verify "snapshot arity" false short
    if failures <> 0 then failwithf "%d invalid projections accepted or misdiagnosed" failures
    printfn "PASS shard projections 13/13"
finally
    Directory.Delete(work, true)
