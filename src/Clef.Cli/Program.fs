module Clef.Cli.Program

[<EntryPoint>]
let main (argv: string[]) : int =
    CLI.Program.run argv
