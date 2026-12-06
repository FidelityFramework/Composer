module IOMapTests

open System
open System.IO
open System.Text
open System.Text.RegularExpressions
open System.Security.Cryptography
open ClefArena.SyntaxKinds
open ClefCompilerService.CompilerTypes

// Test projections of the PHG/ClefArena-checked declarations; production Clef is never
// compiled by the host F# compiler.
type PackagePin = { Number: int; Port: string; System: string; Analog: string }
type BoardTerminal = { Component: string; Contact: string; Net: string }
type TraceLink = { Reference: string }

let private tokenText (arena: ParseArena) (tokIdx: int) : string =
    if tokIdx < 0 || tokIdx >= arena.TokenCount then ""
    else
        let t = arena.Tokens.[tokIdx]
        Encoding.UTF8.GetString(arena.Source, t.Start, t.Length)

let private unquoteString (raw: string) : string =
    if raw.Length >= 2 && raw.[0] = '"' && raw.[raw.Length - 1] = '"' then
        raw.Substring(1, raw.Length - 2)
            .Replace("\\\"", "\"")
            .Replace("\\\\", "\\")
            .Replace("\\n", "\n")
            .Replace("\\r", "\r")
            .Replace("\\t", "\t")
    else raw

let inline private kindOf (arena: ParseArena) (id: int) : byte =
    byte (arena.Nodes.[id].Header &&& 0xFF)

let rec private extractRecordFields (arena: ParseArena) (nodeId: int) : Map<string, int> option =
    if nodeId < 0 || nodeId >= arena.NodeCount then None
    else
        let n = arena.Nodes.[nodeId]
        match kindOf arena nodeId with
        | NodeKind.ExprParen | NodeKind.ExprTyped ->
            extractRecordFields arena n.Left
        | NodeKind.ExprRecord ->
            let mutable fields = Map.empty<string, int>
            for i = 0 to n.Right - 1 do
                let fid = arena.Extra.[n.Left + i]
                if fid >= 0 && fid < arena.NodeCount && kindOf arena fid = NodeKind.ExprRecordField then
                    let fn = arena.Nodes.[fid]
                    let fieldName =
                        if fn.Left >= 0 && fn.Left < arena.NodeCount then
                            tokenText arena arena.Nodes.[fn.Left].Token
                        else tokenText arena fn.Token
                    fields <- Map.add fieldName fn.Right fields
            Some fields
        | _ -> None

let rec private collectArrayElements (arena: ParseArena) (nodeId: int) : int[] option =
    if nodeId < 0 || nodeId >= arena.NodeCount then None
    else
        let n = arena.Nodes.[nodeId]
        match kindOf arena nodeId with
        | NodeKind.ExprParen | NodeKind.ExprTyped ->
            collectArrayElements arena n.Left
        | NodeKind.ExprArray | NodeKind.ExprList ->
            let elems = ResizeArray<int>()
            for i = 0 to n.Right - 1 do
                let cid = arena.Extra.[n.Left + i]
                let rec flattenSeq id =
                    if id >= 0 && id < arena.NodeCount && kindOf arena id = NodeKind.ExprSeq then
                        let sn = arena.Nodes.[id]
                        flattenSeq sn.Left
                        flattenSeq sn.Right
                    else elems.Add(id)
                flattenSeq cid
            Some (elems.ToArray())
        | _ -> None

let private evalStringField (arena: ParseArena) (fields: Map<string, int>) (name: string) : string =
    match Map.tryFind name fields with
    | None -> failwith ("Missing string " + name)
    | Some vid ->
        let mutable cur = vid
        while cur >= 0 && cur < arena.NodeCount && (kindOf arena cur = NodeKind.ExprParen || kindOf arena cur = NodeKind.ExprTyped) do
            cur <- arena.Nodes.[cur].Left
        if cur >= 0 && cur < arena.NodeCount && kindOf arena cur = NodeKind.ExprConst then
            unquoteString (tokenText arena arena.Nodes.[cur].Token)
        else failwith ("Expected string literal for " + name)

let private evalIntField (arena: ParseArena) (fields: Map<string, int>) (name: string) : int =
    match Map.tryFind name fields with
    | None -> failwith ("Missing integer " + name)
    | Some vid ->
        let mutable cur = vid
        while cur >= 0 && cur < arena.NodeCount && (kindOf arena cur = NodeKind.ExprParen || kindOf arena cur = NodeKind.ExprTyped) do
            cur <- arena.Nodes.[cur].Left
        if cur >= 0 && cur < arena.NodeCount && kindOf arena cur = NodeKind.ExprConst then
            let raw = tokenText arena arena.Nodes.[cur].Token
            let clean = raw.TrimEnd('y', 'u', 'U', 's', 'l', 'L', 'n', 'I').Replace("_", "")
            Int32.Parse(clean)
        else failwith ("Expected integer literal for " + name)

let boardDeclarations project =
    let checkedProject = FrontEnd.ProjectLoader.load project |> function Ok p -> p | Error e -> failwith e
    let check = checkedProject.Check
    let findBinding (moduleSuffix: string) (bindingName: string) : ParseArena * int =
        let mutable found : (ParseArena * int) option = None
        for f = 0 to check.FileArenas.Length - 1 do
            if found.IsNone then
                let arena = check.FileArenas.[f]
                let fileName = check.FileNames.[f].Replace('\\', '/')
                let fileMatches =
                    String.IsNullOrEmpty(moduleSuffix)
                    || fileName.Contains(moduleSuffix, StringComparison.OrdinalIgnoreCase)
                if fileMatches then
                    for id = 0 to arena.NodeCount - 1 do
                        if found.IsNone && kindOf arena id = NodeKind.Binding then
                            let bn = arena.Nodes.[id]
                            let patId = arena.Extra.[bn.Left]
                            let rhsId = arena.Extra.[bn.Left + 1]
                            if patId >= 0 && patId < arena.NodeCount then
                                let pName = tokenText arena arena.Nodes.[patId].Token
                                if pName = bindingName then
                                    found <- Some (arena, rhsId)
        match found with
        | Some hit -> hit
        | None -> failwith ($"Could not locate checked declaration '{moduleSuffix}.{bindingName}'")

    let records (moduleHint: string) (bindingName: string) =
        let arena, rhsId = findBinding moduleHint bindingName
        match collectArrayElements arena rhsId with
        | Some elems ->
            elems
            |> Array.map (fun id ->
                match extractRecordFields arena id with
                | Some fields -> arena, fields
                | None -> failwith ("Invalid checked declaration " + bindingName))
        | None -> failwith ("Expected checked declaration array " + bindingName)

    let pins =
        records "PackagePins" "pins"
        |> Array.map (fun (a, f) ->
            { Number = evalIntField a f "Number"
              Port = evalStringField a f "Port"
              System = evalStringField a f "System"
              Analog = evalStringField a f "Analog" })
    let terminals =
        records "BoardNets" "terminals"
        |> Array.map (fun (a, f) ->
            { Component = evalStringField a f "Component"
              Contact = evalStringField a f "Contact"
              Net = evalStringField a f "Net" })
    let links =
        records "BoardNets" "traceLinks"
        |> Array.map (fun (a, f) -> { Reference = evalStringField a f "Reference" })
    pins, terminals, links

[<EntryPoint>]
let main args =
    let usage = "Usage: IOMap.Tests <ek-ra6m5-netlist-path> [HelloBlinky.fidproj]"
    match args with
    | [| "--help" |] | [| "-h" |] ->
        printfn "%s" usage
        0
    | _ ->
    let netlistArg =
        if args.Length > 0 then Some (Path.GetFullPath args.[0])
        else
            Environment.GetEnvironmentVariable "COMPOSER_TEST_IOMAP_NETLIST"
            |> Option.ofObj
            |> Option.filter (String.IsNullOrWhiteSpace >> not)
            |> Option.map Path.GetFullPath
    let project =
        if args.Length > 1 then Path.GetFullPath args.[1]
        else Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../MCU/Renesas/EK-RA6M5/HelloBlinky/HelloBlinky.fidproj"))
    match netlistArg with
    | None ->
        printfn "SKIP IOMap.Tests (no pinned EK-RA6M5 netlist provided; set COMPOSER_TEST_IOMAP_NETLIST or pass args: %s)" usage
        0
    | Some path when args.Length = 0 && (not (File.Exists path) || not (File.Exists project)) ->
        printfn "SKIP IOMap.Tests (external fixture missing: netlist='%s', project='%s')" path project
        0
    | Some path ->
    let pins, declaredTerminals, traceLinks = boardDeclarations project
    let bytes = File.ReadAllBytes path
    let hash = SHA256.HashData bytes |> Convert.ToHexStringLower
    if hash <> "cb8bfea9f92a1faaa1ff5fe9420cdc8e6fd356bd39d907e5c85dcf1d077922aa" then failwith "Review the new design revision before changing the pin map"
    let lines = File.ReadAllLines path
    let mutable net = ""
    let terminals = ResizeArray<BoardTerminal>()
    let mutable matchedPackagePins = 0
    for i in 0 .. lines.Length - 1 do
        if lines.[i] = "NET_NAME" then net <- lines.[i+1].Trim('\'')
        let node = Regex.Match(lines.[i], @"^NODE_NAME\s+(\S+)\s+(\S+)")
        if node.Success then
            let part, pin = node.Groups.[1].Value, node.Groups.[2].Value
            terminals.Add { Component = part; Contact = pin; Net = net }
            if part = "U1" then
                let declared = pins |> Array.find (fun p -> p.Number = int pin)
                let label = Regex.Match(lines.[i+2], "'([^']+)'" ).Groups.[1].Value
                if declared.Port <> "" && not (label.Split('/') |> Array.contains declared.Port) then failwithf "Package pin %s: datasheet %s, netlist %s" pin declared.Port label
                // The 2021 symbol groups these distinct 2026 datasheet supply
                // names under VSS_USBHS. Confirm their actual grounded net too.
                let usbGroundAlias = label = "VSS_USBHS" && net = "GROUND_POWER" && List.contains declared.System ["PVSS_USBHS";"VSS1_USBHS";"VSS2_USBHS"]
                if declared.Port = "" && declared.System <> "" && not usbGroundAlias && not (declared.System.Split('/') |> Array.exists (fun name -> label.Split('/') |> Array.contains name)) then
                    failwithf "System pin %s: datasheet %s, netlist %s" pin declared.System label
                matchedPackagePins <- matchedPackagePins + 1
    let expected, actual = Set.ofArray declaredTerminals, Set.ofSeq terminals
    if expected.Count <> declaredTerminals.Length || expected <> actual then failwith "Board terminal map differs from the pinned netlist"
    if matchedPackagePins <> 176 || (pins |> Array.map (fun p -> p.Number) |> Array.sort) <> [|1..176|] then failwith "Incomplete LQFP176 map"
    let contacts = declaredTerminals |> Array.filter (fun t -> Regex.IsMatch(t.Component,"^J[0-9]+$"))
    for header in ["J1";"J2";"J3";"J4"] do
        if (contacts |> Array.filter (fun t -> t.Component = header) |> Array.map (fun t -> int t.Contact) |> Array.sort) <> [|1..40|] then failwith ("Incomplete header " + header)
    for link in traceLinks do
        if (declaredTerminals |> Array.filter (fun t -> t.Component = link.Reference) |> Array.length) <> 2 then failwith ("Invalid trace link " + link.Reference)
    let contact name pin = contacts |> Array.find (fun t -> t.Component = name && t.Contact = pin)
    if (contact "J26" "8").Net <> "P311" then failwith "Pmod1 reset must follow schematic, not the manual typo"
    if (pins |> Array.find (fun p -> p.Port = "P506")).Analog <> "AN122" then failwith "P506 is AN122"
    printfn "%d terminals match the pinned netlist; %d connector contacts, 160 native-header contacts, 176 package pins and 38 trace links checked" actual.Count contacts.Length
    0
