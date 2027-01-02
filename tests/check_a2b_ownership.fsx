// dotnet fsi --nologo --exec Composer/tests/check_a2b_ownership.fsx
// @spec-test: rule.saturation.identity@0239, rule.saturation.dependencies@0239
open System
open System.IO
open System.Text
open System.Text.RegularExpressions
open System.Security.Cryptography
open System.Collections.Generic

let root = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../.."))
let retired =
    [ 0, "TokCnt"; 2, "AstCnt"; 8, "ConstCnt"; 9, "FnCnt"; 11, "StrCnt"; 12, "StrBytes"
      26, "RecCnt"; 27, "RecFldCnt"; 28, "DuCnt"; 29, "DuCaseCnt"; 30, "TupCnt"
      31, "OptCnt"; 32, "ResCnt"; 33, "FnSigCnt"; 34, "LamCnt"; 36, "SigElemCnt"
      37, "ModCnt"; 54, "DiagCnt"; 55, "MeasCnt"; 56, "DimCnt" ]
let rx s = Regex(s, RegexOptions.Compiled ||| RegexOptions.CultureInvariant)
let spaces = rx @"\s+"
let compact s = spaces.Replace(s, "")
let trivia = rx """(?s)//[^\r\n]*|\(\*(?>\(\*(?<d>)|\*\)(?<-d>)|(?!\(\*|\*\)).)*(?(d)(?!))\*\)|"{3}.*?"{3}|@"(?:""|[^"])*"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\r\n])'"""
let blank (m: Match) = Regex.Replace(m.Value, @"[^\r\n]", " ")
let clean s = trivia.Replace(s, MatchEvaluator blank)
let named = rx @"\bStateSlot\s*\.\s*(\w+)"
let enumDecl = rx @"(?ms)^type\s+StateSlot\s*=\s*(.*?)(?=^\S|\z)"
let enumCase = rx @"\|\s*(\w+)\s*=\s*(\d+)"
let forbidden = HashSet<string>(List.map snd retired)
let stateType = File.ReadAllText(Path.Combine(root, "PHG/src/PHG/PhgTypes.clef")) |> clean
let cases = enumDecl.Match(stateType)
if not cases.Success then failwith "StateSlot declaration missing"
for m in enumCase.Matches(cases.Groups.[1].Value) do
    if List.exists (fun (slot, _) -> slot = int m.Groups.[2].Value) retired then
        forbidden.Add(m.Groups.[1].Value) |> ignore

// A state vector may also be called e.g. fSt or ctx.St. Infer other roots
// within each declaration so unrelated buffers called state remain independent.
let topLevel = rx @"(?m)(?=^(?:let|and|type|prove|require)\s)"
let ident = @"[a-zA-Z_][\w']*(?:[ \t]*\.[ \t]*[a-zA-Z_][\w']*)*"
// Look ahead so an outer access cannot hide a nested state index.
let indexed = rx (@"(?<![\w'.])(" + ident + @")(?=[\s)]*(?:\.\s*)?\[([^\]]*)\])")
let alias = rx (@"\blet\s+(?:mutable\s+)?([\w']+)\s*(?::\s*int\s+array\s*)?=\s*\(*\s*(" + ident + @")\s*\)*[ \t]*(?=\r?\n|;|\bin\b|\z)")
let vector = rx @"\blet\s+([\w']*(?:St|st)\w*)\s*(?::\s*int\s+array\s*)?=\s*Array\.zeroCreate\s+64\b"
let rawCall = rx (@"\bArray\s*\.\s*(?:get|set)\s+\(*\s*(" + ident + @")\b")
let stateIndex = rx @"^\(*stSlotIdx\(?(?:PHG\.PhgTypes\.)?StateSlot\.\w+\)*$"
let reset = rx @"\blet\s+mutable\s+(\w+)\s*=\s*0\s+while\s+\1\s*<\s*(?:64|st\.Length)\s+do\s+st\.\[\1\]\s*<-\s*0\s+\1\s*<-\s*\1\s*\+\s*1\b"
let inspect (source: string) report =
    let code = clean source
    for m in named.Matches(code) do
        if forbidden.Contains m.Groups.[1].Value then report m.Index m.Groups.[1].Value
    let mutable offset = 0
    for body in topLevel.Split(code) do
        if body.Contains '[' || body.Contains "Array." then
            let block = reset.Replace(body, MatchEvaluator blank)
            let roots = HashSet<string>([ "st"; "st1"; "st2"; "stProbe" ])
            let isState (key: string) = roots.Contains key || key.EndsWith(".St", StringComparison.Ordinal)
            for m in vector.Matches(block) do roots.Add(m.Groups.[1].Value) |> ignore
            let accesses = indexed.Matches(block)
            for m in accesses do
                if stateIndex.IsMatch(compact m.Groups.[2].Value) then roots.Add(compact m.Groups.[1].Value) |> ignore
            for m in alias.Matches(block) do
                if isState (compact m.Groups.[2].Value) then roots.Add(m.Groups.[1].Value) |> ignore
            // Demand an explicit, non-arithmetic enum projection. This also
            // rejects local slot aliases, computed indices and numeric offsets.
            for m in accesses do
                let key = compact m.Groups.[1].Value
                if isState key && not (stateIndex.IsMatch(compact m.Groups.[2].Value)) then
                    report (offset + m.Index) ("indirect " + key + ".[" + compact m.Groups.[2].Value + "]")
            for m in rawCall.Matches(block) do
                if isState (compact m.Groups.[1].Value) then report (offset + m.Index) (compact m.Value)
        offset <- offset + body.Length

let probes =
    [ for slot, name in retired do
          yield "let k = stSlotIdx StateSlot." + name
          yield sprintf "let a = st\n    let b = a\n    b.[%d] <- 1" slot
      yield "let k = 9\n    st.[k]"
      yield "stk.[st.[9]]"
      yield "st[9]"
      yield "prefixSnap.St.[0]"
      yield "st.[(stSlotIdx StateSlot.ExCnt) - 1]"
      yield "let a = ctx.St\n    Array.get a 9"
      yield "st.[stSlotIdx StateSlot.\n  FnCnt]" ]
let detects source =
    let mutable hit = false
    inspect source (fun _ _ -> hit <- true)
    hit
if not (List.forall detects probes) then failwith "Ownership audit missed a seeded retired access"
if detects "(* (* st.[9] *) *) \"StateSlot.FnCnt\" // st.[9]\nst.[stSlotIdx StateSlot.ExCnt] + hdr.[phgHdrSlot PhgHdrSlot.StrBytes]" then
    failwith "Ownership audit rejected an unrelated slot or trivia"

let issues = ResizeArray<string * int * string>()
let phgForbidden = rx @"\b(?:VmSoaTable|extern\s+let|Clef\s*\.|Alex\s*\.|Composer|ProofKernel|Verification)\b"
let formDecl = rx @"\btype\s+FormSoA\s*=\s*\{([^{}]*)\}"
let mutable forms = 0
let mutable fields = 0
let mutable files = 0
for repo in [ "PHG"; "clef"; "Alex"; "Composer" ] do
    let dir = Path.Combine(root, repo, "src")
    let sources = Directory.GetFiles(dir, "*.clef", SearchOption.AllDirectories) |> Array.sort
    if sources.Length = 0 then failwithf "No Clef sources in %s" repo
    for file in sources do
        files <- files + 1
        let source = File.ReadAllText(file)
        let report index what =
            let line = source.AsSpan(0, index).Count('\n') + 1
            issues.Add(Path.GetRelativePath(root, file).Replace('\\', '/'), line, what)
        inspect source report
        if repo = "PHG" then
            let code = clean source
            for m in phgForbidden.Matches(code) do report m.Index ("PHG dependency " + m.Value)
            for m in formDecl.Matches(code) do
                forms <- forms + 1
                let body = spaces.Replace(m.Groups.[1].Value, " ").Trim()
                fields <- Regex.Matches(body, ":").Count
                let hash = body |> Encoding.UTF8.GetBytes |> SHA256.HashData |> Convert.ToHexString
                if hash <> "78EA1C888BBB70A6272823274DF5A7AE773E809AEF74FA613F00A8FD56ABF3F4" then
                    report m.Index "FormSoA declaration differs from PHG 7fbe188"
if forms <> 1 || fields <> 31 then failwithf "FormSoA declarations=%d fields=%d" forms fields
let projects = Directory.GetFiles(Path.Combine(root, "PHG/src"), "*.fidproj", SearchOption.AllDirectories)
if projects.Length = 0 then failwith "No PHG project"
for file in projects do
    if Regex.IsMatch(File.ReadAllText file, @"(?i)(?<!\.)\b(?:Clef|Alex|Compiler|Composer|Verification|ProofKernel)\b") then
        issues.Add(Path.GetRelativePath(root, file), 1, "PHG project dependency")
printfn "A2b ownership: %d files, %d retired counts, %d/%d seeds rejected, FormSoA=%d fields" files retired.Length probes.Length probes.Length fields
for label, hits in issues |> Seq.groupBy (fun (_, _, why) -> why) |> Seq.sortBy fst do
    let file, line, _ = Seq.head hits
    printfn "%s: %d (first at %s:%d)" label (Seq.length hits) file line
if issues.Count > 0 then
    printfn "FAIL A2b ownership: %d findings" issues.Count
    exit 1
printfn "PASS A2b ownership and PHG purity"
