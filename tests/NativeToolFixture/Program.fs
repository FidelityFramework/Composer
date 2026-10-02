module NativeToolFixture

open System
open System.IO
open System.Threading

/// A portable child that stays alive until its actual owning process stops it.
/// The marker is published only after the managed child has entered this mode.
[<EntryPoint>]
let main arguments =
    match arguments with
    | [| "--hold"; marker |] ->
        Console.WriteLine "owned child ready"
        Console.Error.WriteLine "owned child error stream ready"
        let temporary = marker + ".writing"
        File.WriteAllText(temporary, string Environment.ProcessId)
        File.Move(temporary, marker)
        Thread.Sleep Timeout.Infinite
        0
    | _ -> 2
