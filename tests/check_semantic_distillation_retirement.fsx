// Run with dotnet fsi --nologo --exec tests/check_semantic_distillation_retirement.fsx
// @spec-test: rule.saturation.equivalence@0239, rule.saturation.unbounded@0239
open System
open System.IO
open System.Text
open System.Text.RegularExpressions
open System.Security.Cryptography
open System.Collections.Generic

let root = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../.."))
let verification = "clef/src/Clef.Compiler.Service/Verification/"
let houdini = verification + "Contracts/HoudiniLoops.clef"
let bounds = verification + "Contracts/BoundsModeShift.clef"
let form = "PHG/src/PHG/PhgForm.clef"
let layout = "PHG/src/PHG/PhgSoaLayout.clef"
let driver = "Composer/src/Core/CompilationOrchestrator.clef"

let rx pattern = Regex(pattern, RegexOptions.Compiled ||| RegexOptions.CultureInvariant)
let spaces = rx @"\s+"
let compact s = spaces.Replace(s, "")
let lines (s: string) = s.Replace("\r", "").Split('\n')

// Preserve source lines. A nested block comment may contain fake code or quotes.
let trivia = rx """(?s)//[^\r\n]*|\(\*(?>\(\*(?<d>)|\*\)(?<-d>)|(?!\(\*|\*\)).)*(?(d)(?!))\*\)|"{3}.*?"{3}|@"(?:""|[^"])*"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\r\n])'"""
let clean (text: string) =
    trivia.Replace(text, MatchEvaluator(fun m ->
        if m.Value = "\"CLEF_FORALL_UNROLL_LIMIT\"" then m.Value
        else Regex.Replace(m.Value, @"[^\r\n]", " ")))

let retired =
    [ "ccIsFloatExpr"; "sdDemandsReal"; "sdOperands"; "SdOperands"
      "ccExprHasAbs"; "ccRwExprMentionsVar"; "ccRwTermSize"; "ccRwCountVar"; "ccUnwrapArrLitLen"; "pkAccumLinearIter"; "pkAccumLinear"; "pkAccumLinearPooled"
      "pkLinearPush"; "pkLinearNext"; "pkLinearSuspend"; "PkLinearFrame"; "PkLinearWork"
      "ccEvalArithInto"; "ccEvalArithOne"; "ccBetaOperator"; "ccObservedSumKey"; "ccUnwrapImmLocalAlias"; "ccPackRecFldPath"
      "ccArenaAffine"; "pkMatchIvPlusConst"; "pkExtractWhileGuard"; "pkAccumAlignInv"
      "pkCollectArrQueryExpr"; "pkCollectArrSumTerms"; "ccEvalArithBinopCombine"
      "pkTryConstIndex"; "pkMatchEqCountIf"; "pkMatchSimdEq4"; "ccIsBranchLeafExpr"; "ccFreshSelection"
      "ccExprIsStableMulOperand"; "ccIsDirectImmFieldLenDelta1"; "ccIsDirectImmFieldLen"; "ccIsInvConstInt"
      "ccBlockLiteralMask"; "ccJoinedIntervalOnly"; "ccIsTrivialSafeLeaf"; "ccIsTrivialOrNegIntLeaf"
      "ccWhileCondLowerBoundsStep"; "ccWhileCondUpperBoundsStep"
      "ccClonePredWithSub"; "ccCloneExprBetaSub"; "ccExtractEnsureBiconditional"; "ccFindEnsureBiconditionalForFn"
      "ccExtractPredEnsureConstHi"; "ccExtractCallEnsureConstHi"; "ccRangeIndexBinder"; "ccQuantifiedStep"; "ccOnProgression"
      "ccCanonBoolAtomKey"; "ccIsBoolConnective"; "ccSatCollectAtoms"; "ccSatEval64"; "ccSatTseitinEmitStore"
      "ccThmStart"; "ccThmPush"; "ccThmHashOne"; "ccThmHashExpr"; "ccThmSensitive"
      "ccCollectEqDisj"; "ccRecordCallRetEnsure"; "ccRecordCallRetEnsureSub"; "sdFindDefinition"; "sdReturnEquality"
      "ccGuardTerm"; "ccImmediateGuard"; "ccPremiseInputChanged"; "ccPremiseReads"; "ccClauseReads"; "ccPredHasForallOrHof"
      "ccCollectTriggerNodes"; "ccTriggerNodes"; "ccTriggerArgument"; "ccMatchHash"; "ccTriggerKey"; "ccSameTriggerTerm"
      "ccProjectCallBounds"; "ccGroundTriggerTerm"; "ccFindCallTrigger"; "ccScanFreeVarHash"; "ccPremiseValue"
      "ccConjuncts"; "ccFlattenAndConjunctsWithStk"; "ccUnwrapViewIdentity"
      "ccTrackedBoolVar"; "ccImmutableBool"; "ccQuickEvalAtom"
      "sdFieldLength"; "sdInvariantConstant"; "sdUnitLiteral"; "sdAdjacentLength"
      "ccPolyBuild"; "ccFloatPolyBuild"; "ccExprHasMul"; "ccCollectPolyVarMap"
      "ccSquareBinder"; "ccBitCollect"; "ccCollectParityGf2"; "ccStripParityMask1"; "ccExtractConstMask" ]
let retiredToken = rx (@"(?<![\w'])(" + String.concat "|" retired + @")(?![\w'])")

// The six reviewed kind reads are anchored to their owner, not their line number.
// The associated fields below carry only statement edges, binders or write sites.
let kindSites =
    [ "ccCollectAssignedScalarVars", "if loop < 0 || (ast.Kind.[loop] <> NodeKind.While && ast.Kind.[loop] <> NodeKind.For) then 0"
      "ccLoopTest", "if cond >= 0 && ast.Kind.[cond] = NodeKind.Block && ast.F2.[cond].Idx = 2 then"
      "ccLoopTest", "if before >= 0 && ast.Kind.[before] = NodeKind.AssignVar && test >= 0 && not (phgMayWrite ast test) then test else cond"
      "ccSynthCollectClampCands", "let k = (int ast.Kind.[o])"
      "ccSynthStepBody", "match toNodeKind ((int ast.Kind.[o])) with"
      "ccVerifyWhileInvPathSplit", "if sn >= 0 && sn < ast.Kind.Length && ast.Kind.[sn] = NodeKind.If then" ]
let cfgSites =
    let edges =
        [ "let bS = ast.F1.[o].Idx"; "let bC = ast.F2.[o].Idx"
          "let condN = ast.F1.[o].Idx"; "let thenN = ast.F2.[o].Idx"; "let elseN = ast.F3.[o].Idx"
          "let vt = ast.F1.[o].Idx"; "let rhsN = ast.F2.[o].Idx" ]
    let writes =
        [ "if ws >= 0 && ws < ast.F1.Length && ast.F1.[ws].Idx >= 0 then"
          "let wh = pkTokenKey src tok ast.F1.[ws].Idx" ]
    [ "ccCollectAssignedScalarVars", [ "let t = ast.F1.[site].Idx" ]
      "ccLoopTest", [ "let first = ast.F1.[cond].Idx" ]
      "ccSynthCollectClampCands", edges @
          [ "if k = (int NodeKind.Block) then"; "elif k = (int NodeKind.If) then"
            "elif k = (int NodeKind.AssignVar) then" ]
      "ccSynthStepBody", edges @ writes @ writes @
          [ "| NodeKind.Require | NodeKind.Ensure | NodeKind.Prove | NodeKind.Invariant | NodeKind.Decreases ->"
            "| NodeKind.Block ->"; "| NodeKind.Let ->"; "| NodeKind.AssignVar ->"; "| NodeKind.If ->"
            "| NodeKind.Match ->"; "| NodeKind.While | NodeKind.For ->"
            "let vt = ast.F1.[o].Idx"; "let rhsN = ast.F4.[o].Idx"
            "let scrutN = ast.F1.[o].Idx"; "let armStart = ast.F2.[o].Idx"; "let armCnt = ast.F3.[o].Idx"
            "let gN = ast.F2.[gArmN].Idx"; "let guardN = ast.F2.[armN].Idx"; "let bodyArmN = ast.F3.[armN].Idx" ]
      "ccVerifyWhileInvPathSplit",
          [ "ccAssumePredRuntime ast.F1.[branch].Idx positive src tok ast ex sym st fEnv relEnv fMeta fMeta fMeta 0 0"
            "let arm = if positive then ast.F2.[branch].Idx else ast.F3.[branch].Idx" ] ]
    |> List.collect (fun (name, sites) -> sites |> List.map (fun site -> name,site))

let decl = rx @"^(?:let|and)\s+(?:(?:rec|mutable|private|literal|inline)\s+)*(\w+)"
// Check the acquisition of a column, before any alias can hide the indexed read.
let rawAccess = rx @"(?<!\bLinSlot)\.\s*(?:Kind|F\d+)\b(?!\s*\.\s*Length\b)|\b(?:NodeKind|toNodeKind|parseIntVal)\b"
let localFunction = rx @"^(\s+)let\s+(?:rec\s+)?(\w+)\s+(?:\(|\w+\s*(?:=|\())"
let fingerprint owner line = owner, spaces.Replace(line, " ").Trim()
let checkHoudini report (source: string) =
    let remaining = Dictionary<_,_>()
    for (key, count) in kindSites @ cfgSites |> List.map (fun (n,s) -> fingerprint n s) |> List.countBy id do
        remaining.Add(key, count)
    let mutable owner = ""
    let mutable consumesAst = false
    let mutable nested = []
    for i, line in lines source |> Array.indexed do
        let binding = decl.Match(line)
        if binding.Success then
            owner <- binding.Groups.[1].Value
            consumesAst <- false
        consumesAst <- consumesAst || line.Contains("AstSoA")
        let indent = line.Length - line.TrimStart().Length
        if line.Trim().Length > 0 then
            nested <- nested |> List.skipWhile (fun (level, _) -> level >= indent)
        let local = localFunction.Match(line)
        if local.Success then nested <- (indent, local.Groups.[2].Value) :: nested
        let location = if nested.IsEmpty then owner else owner + "." + snd nested.Head
        let access = rawAccess.IsMatch(line)
        if access || (consumesAst && line.Contains("TokenKind")) then
            let key = fingerprint location line
            match remaining.TryGetValue(key) with
            | true, n when n > 0 -> remaining.[key] <- n - 1
            | _ -> report "B" (i+1) (location + " unreviewed decode: " + line.Trim())

// Verification still has syntax consumers for traversal, lowering and other
// theories. Pin their decoder sites to the module, owner and statement.
// An added, moved, renamed or duplicated decoder changes the inventory.
let expression = rx @"\b(?:TokenKind\s*\.\s*(?:Plus|Minus|Star|Slash|Mod|Pow|Shl|Shr|Band|Bor|Bxor|Bnot|And|Or|Not|Eq|Neq|Lt|Le|Gt|Ge)|NodeKind\s*\.\s*(?:Binop|Unary|Int|Bool|Forall)|VarKind\s*\.\s*ConstLit|parseIntVal)\b"
let syntaxInput = rx @"\b(?:AstSoA|VarKind\s*\.\s*ConstLit|parseIntVal|NodeKind\s*\.\s*(?:Binop|Unary|Int|Bool|Forall))\b|\.\s*(?:F\d+|Kind)\b(?!\s*\.\s*Length)"
let sourceColumn = rx @"\.\s*(?:F\d+|Kind|Aux)\b(?!\s*\.\s*Length)|\b(?:sdOperands|SdOperands|astAllocWorkRow|toNodeKind|toVarKind|NodeKind|CallKind\s*\.\s*(?:FnIndirect|FnLambda))\b"
let decoderInventory =
    [ "Contracts/AlgebraAndDivisor.clef", "D5A8C0B5FAD96FBC0794F60DB1E9F91A75770010EA2BC0E3ACC8B9CF0B66D3BC"
      "Contracts/AnfUnfold.clef", "E27DD1B61A3B13970B2D5AB63C7FE31401BDEDE5A81D98AD053F0E417936F3AC"
      "Contracts/BoundsModeShift.clef", "8791A90242D7E6018D17418BF5380D26F2638511A3714033BA6347653C7A6FE7"
      "Contracts/DContContractVerifier.clef", "D94BC9F5EEF1649162BD619DA6A890180BAC37099BD89705C93E572922428D60"
      "Contracts/DefinednessAndEnsures.clef", "364EC56724FCF78EB97065C162766239CA52EC23C9DD356630780F2C514AC27F"
      "Contracts/EMatchAndAuto.clef", "77C9B471462AAAB38D3361217E34AEA10A82836F9C9B84FA293D309F7E0193B8"
      "Contracts/EnvAndState.clef", "BD5D08A78346394F6FC0BDB65AEAA1B2DC9CEE945A221B94AE44C048BC8C5D6E"
      "Contracts/EvalAndAssume.clef", "303B9319FC2384ADA52D38D550BA3A077F94A973706ACE602BBC5216E5AB945E"
      "Contracts/ExprAndPredChecker.clef", "870D6309EA960F5F50EA43C007DD79007F717F2300B316DE1A90A81ACA5AC833"
      "Contracts/FloatGappa.clef", "AE9F0B7C7469C720338CDBAE438CEB0CF162F4E7F07E65D335777632FBB9F857"
      "Contracts/FormKernelDriver.clef", "C4AFCE8A0830DFB44C8E2C1FD80BE9E1C0EC50DEA4604614B8774DC751E8CD8A"
      "Contracts/IncrementalCache.clef", "0524924F2D801B887E768485BE04B493EAB1B5023061DEA07E8650C7C0788C32"
      "Contracts/PolyRingAndGroebner.clef", "BBB948A95CE1F0F09090E883C79DB26B898BE91492E18F2089E1BEA8BFA27744"
      "Contracts/QuadSosAndFunext.clef", "CD9512D9045954BB7DC07257A05FBECB812B7188DB7D838A436AB96984BCB9EC"
      "Contracts/TypeInvariants.clef", "56CEC8B8B9C671B0E2111F12A793C8CA8DF433BA67950F8E62D15C42F1ACC8E5"
      "ProofKernel/EGraphAndSimp.clef", "DDF52D754503A8DAC2B19F1310E77404BD3C6D0A661BF9DFEDAA8A33605A6F3A"
      "ProofKernel/KernelCore.clef", "418D0E5080B06FEFFE06B18DB0906860EE2E3A5B706A464C6D6A78DF381EF308"
      "ProofKernel/LiaAndTnum.clef", "9EF2DEFCAC0E5DEEBEBF3353FFA24E308277659BBBDF7063B861D8B0F76F1A83"
      "ProofKernel/ProofWitnessChecker.clef", "BCF57A1746E6EA86D4BA3DEA33C0AAD204452FE82749C175D1FC1A9CFC1DB4FF"
      "ProofKernel/RelationalProductPhg.clef", "6197E628ECDC745B895539DCDB99C95C8E1C1CAC74125FF1FF608139EA566952"
      "ProofKernel/RelationalStorage.clef", "8D31BF94A1EE532B115BE1211740113ED013CD4A4A81586910EE7BCE0A548617"
      "ProofKernel/SatDpll.clef", "85C7B3750F604743C5FF8D59CC876DD12C94450B316EE7923308BB0CE4D28692"
      "ProofKernel/SemanticDistillation.clef", "003E21D704532EC8CC83A09D772EE6009B4A3187764F06947F750DA6BFB7C5D7"
      "ProofKernel/SemanticObservations.clef", "1B32CBFD820AE14C83D34C17B63A7D09C077B7F6DF6F8151C111E05987F07B6A"
      "ProofKernel/SemanticPaths.clef", "BF11D88D214BD80C866513E66DC1539DD72340885353EBE98BA35F2BCE7C1024"
      "ProofKernel/SemanticPredicates.clef", "472164D3DE952DA0BA1CF43D728FF752553BB9E31BFDDD36B597693356D6F3AF"
      "ProofKernel/SemanticQueries.clef", "560CE99E9AD8171FDE149608D61FF8B3ED0912235F2860A76F5932B8CD16706E"
      "ProofKernel/SemanticReductions.clef", "D2A9ECF1FD1BC617C237753C8E802A0DA8B6ADDC1F4912B86B50B3800331CE44"
      "ProofKernel/SemanticValues.clef", "182C2745C46623EE9A8E440C877A6938A9720D43CCA6FCB9B723E76FDC7532B8" ] |> Map.ofList
// A structural approval cannot authorize decoding a numeric operation.
// These prohibitions apply independently of the inventory digest below.
let rawOperands = rx @"\b(?:sdOperands|SdOperands)\b"
let rawPartial = rx @"\b(?:TokenKind\s*\.\s*(?:And|Or|Shl|Shr|Slash|Mod|Pow)|tcArithmeticSite|pkSignedShlFits)\b"
let rawReal = rx @"\b(?:sdDemandsReal|ccIsFloatExpr)\b"
let rawColumn = rx @"\.\s*(?:Kind|F\d+|Aux)\b(?!\s*\.\s*Length)|\b(?:NodeKind|toNodeKind|toCallKind)\b"
let rawRecursive = rx @"^\s*(?:let\s+(?:private\s+)?rec|and)\s+"
let binaryArm = rx @"^\s*\|\s*NodeKind\s*\.\s*Binop\s*->"
let nextArm = rx @"^\s*\|"
let rawOperandRead = rx @"\.\s*F[123]\b(?!\s*\.\s*Length)|\b(?:tcArithmeticSite|tcLogicalSites|pkEmitBoundBits|BitwiseBounds)\b"
let checkBoundary (path:string) report source =
    let file = Path.GetFileNameWithoutExtension path
    let mutable owner = ""
    let mutable binaryIndent = -1
    let mutable recursive = false
    let mutable raw = false
    let mutable real = false
    for i,line in lines source |> Array.indexed do
        let binding = decl.Match line
        if binding.Success || line.StartsWith("type ") || line.StartsWith("prove ") then
            owner <- if binding.Success then binding.Groups.[1].Value else ""
            binaryIndent <- -1
            recursive <- false
            raw <- false
            real <- false
        recursive <- recursive || rawRecursive.IsMatch line
        raw <- raw || rawColumn.IsMatch line
        real <- real || line.Contains("isFloatTy") || line.Contains("SdDomain.Rounded")
        if rawOperands.IsMatch line || rawReal.IsMatch line then
            report "B" (i+1) ("raw operand or retired carrier decoder in " + owner)
        if owner = "ccCheckDefinedness" || owner = "ccCheckExprCore" then
            let indent = line.Length - line.TrimStart().Length
            if nextArm.IsMatch line && indent <= binaryIndent then binaryIndent <- -1
            if binaryArm.IsMatch line then binaryIndent <- indent
            if binaryIndent >= 0 && rawOperandRead.IsMatch line then
                report "B" (i+1) ("raw operand or direct shift discharge in " + owner)
        if (owner = "ccCheckDefinedness" || owner = "ccCheckExprCore" || owner = "ccCheckExpr" ||
            owner = "ccIsPureLeafPred" || owner = "ccAllDivisorsNonZero" || owner = "ccCheckShiftDemand") &&
           rawPartial.IsMatch line then
            report "B" (i+1) ("raw partial operation dispatch in " + owner)
        if owner = "ccExtentInputs" && (line.Contains("VarKind.ConstLit") || line.Contains(".Aux")) then
            report "B" (i+1) "raw constant in extent input"
        if (owner = "ccFloatLiteral" || owner = "ccParseFloatAttoNode" || owner = "sdUsesRoundedDomain" ||
            owner = "sdCarrierDomain" || owner = "ccCheckShiftDemand") &&
           (rawColumn.IsMatch line || rawOperands.IsMatch line || rawRecursive.IsMatch line) then
            report "B" (i+1) ("raw payload or domain traversal in " + owner)
        if (file = "SemanticObservations" || file = "EnvAndState") && recursive && real && raw then
            report "B" (i+1) ("recursive carrier decoder in " + owner)
            recursive <- false
let checkDecoders (path:string) report source =
    let sites = ResizeArray<int * string>()
    let mutable owner = ""
    let mutable raw = false
    let binding = ResizeArray<int * string>()
    let flush () =
        if raw || binding |> Seq.exists (fun (_,line) -> sourceColumn.IsMatch(line)) then
            for i,line in binding do
                if expression.IsMatch(line) || sourceColumn.IsMatch(line) then
                    sites.Add(i, owner + "|" + string (line.Length - line.TrimStart().Length) + "|" + compact line)
        binding.Clear()
        raw <- false
    for i,line in lines source |> Array.indexed do
        let m = decl.Match(line)
        if m.Success then
            flush ()
            owner <- m.Groups.[1].Value
        raw <- raw || syntaxInput.IsMatch(line)
        binding.Add(i+1,line)
    flush ()
    if sites.Count > 0 then
        let file = path.Substring(verification.Length)
        let digest =
            sites |> Seq.map snd |> String.concat "\n" |> Encoding.UTF8.GetBytes
            |> SHA256.HashData |> Convert.ToHexString
        if Map.tryFind file decoderInventory <> Some digest then
            report "B" (fst sites.[0]) (sprintf "unreviewed expression decoder %s %s" file digest)

// Every retained access belongs to one function. Identical statements in a
// function consume separate entries. No line numbers or ranges grant access.
let consumerModules =
    set [ "EvalAndAssume"; "ExprAndPredChecker"; "BoundsModeShift"; "EMatchAndAuto"
          "DefinednessAndEnsures"; "RelationalProductPhg"; "PolyRingAndGroebner"
          "ProofWitnessChecker"; "AlgebraAndDivisor"; "FloatGappa"; "QuadSosAndFunext"
          "KernelCore"; "EGraphAndSimp"; "EnvAndState" ]
let approvals =
    File.ReadLines(Path.Combine(__SOURCE_DIRECTORY__, "semantic_distillation/structural-access.tsv"))
    |> Seq.skip 1
    |> Seq.map (fun entry ->
        match entry.Split('\t') with
        | [| file; owner; purpose; statement |] when consumerModules.Contains file &&
              Set.contains purpose (set ["control"; "declaration"; "storage"; "trace"; "witness"; "diagnostic"]) &&
              statement.Contains("ast.Kind.[") && owner <> "" -> file, owner, statement
        | _ -> failwithf "Invalid structural access record %s" entry)
    |> Seq.countBy id |> Map.ofSeq
let kindRead = rx @"\bast\s*\.\s*Kind\b(?!\s*\.\s*Length\b)"
let checkOwnership (path:string) report source =
    let file = Path.GetFileNameWithoutExtension path
    if consumerModules.Contains file then
        let mutable remaining = approvals
        let mutable owner = ""
        for i,line in lines source |> Array.indexed do
            let binding = decl.Match line
            if binding.Success then owner <- binding.Groups.[1].Value
            if kindRead.IsMatch line then
                let key = file, owner, compact line
                match Map.tryFind key remaining with
                | Some n when n > 0 -> remaining <- Map.add key (n - 1) remaining
                | _ -> report "B" (i+1) ("unapproved source access in " + owner)
        if source.Contains("module Clef.Compiler.Service.Verification.") then
            for KeyValue((name,fn,site), count) in remaining do
                if name = file && count > 0 then report "B" 1 (sprintf "unused structural approval %s|%s|%s" name fn site)

// ANF lowering, a proof binder and the self parameter each construct one
// source reference. Mathematical substitution may never allocate syntax.
let sourceWriters =
    set [ "AnfUnfold", "ccAnfAllocAst", "letrow=astAllocWorkRowaststka1a2a3a4a5"
          "EnvAndState", "ccProofReference", "letrow=astAllocWorkRowastst(intkind)token00(intVarKind.Local)(-1)"
          "IncrementalCache", "ccSettleAllSoaRecs", "letselfN=astAllocWorkRowastst(intNodeKind.Var)selfTok0000" ]
let unsafeFallback =
    let grouping = @"\s*(?:\(\s*)*"
    rx (@"\b(?:Unsafe|Unsupported)\b\s*(?:->|then)" + grouping +
        @"(?:\w+\s*<-" + grouping + @")?(?:\w+\s*\.\s*)*" +
        @"(?:ccEval\w+|ccCheck\w+|pkAccum\w+|ast\w*\s*\.\s*Kind)\b")
let syntaxWriter = rx @"\b(?:astAllocWorkRow|astClone\w*|ccClone\w*|astCopyExpr\w*)\b"
let spelling = rx @"\b(?:tokEqLit|bytesEqLit|tokTextEq|tokenEqLit)\b"
let checkClosure (path:string) report (source:string) (original:string) =
    let rawLines = lines original
    let file = Path.GetFileNameWithoutExtension path
    let mutable owner = ""
    let mutable writes = sourceWriters
    for i,line in lines source |> Array.indexed do
        let binding = decl.Match line
        if binding.Success then owner <- binding.Groups.[1].Value
        if syntaxWriter.IsMatch line then
            let key = file, owner, compact line
            if not (writes.Contains key) then report "C" (i+1) ("syntax construction in " + owner)
            writes <- writes.Remove key
        if retiredToken.IsMatch line && not (binding.Success && List.contains owner retired) then
            report "C" (i+1) ("retired dependency in " + owner)
        if spelling.IsMatch line then
            // The entry point, discard pattern, mandatory CLEF3067 check and
            // resolved core quantifiers are the only literal dispatch sites.
            match file, owner, compact rawLines.[i] with
            | "EvalAndAssume", "ccSequenceQuantifier", ("elifbytesEqLitsrcf.NameOff.[fi]f.NameLen.[fi]\"forall\"thenSD_FORALL" | "elifbytesEqLitsrcf.NameOff.[fi]f.NameLen.[fi]\"exists\"thenSD_EXISTS")
            | "EMatchAndAuto", "ccEvalPredCore", "ifvt>=0&&rhs>=0&&not(tokEqLitsrctokvt\"_\")then"
            | "ExprAndPredChecker", "ccCheckExprCore", "tokEqLitsrctokast.F1.[rcObj].Idx\"RealSelect\"&&tokEqLitsrctokrcMem\"commit\"then"
            | "AnfUnfold", "checkContractsSlow", "if(intast.Kind.[dn])=(intNodeKind.DeclFn)&&ast.F1.[dn].Idx>=0&&tokEqLitsrctokast.F1.[dn].Idx\"main\"&&cCnts.[ccntSlotClauseCntSlot.Req]>0then"
            | "IncrementalCache", "checkContractsIncrementalSharded", "if(intast.Kind.[dn])=(intNodeKind.DeclFn)&&ast.F1.[dn].Idx>=0&&tokEqLitsrctokast.F1.[dn].Idx\"main\"&&cCnts.[ccntSlotClauseCntSlot.Req]>0then" -> ()
            | _ -> report "C" (i+1) ("name-dependent dispatch in " + owner)
    for m in unsafeFallback.Matches(source) do
        report "C" (lines (source.Substring(0, m.Index))).Length "unsafe semantic fallback"

// Field order, mutability, names and types are part of the reviewed storage shape.
let formFields =
    [ "mutable Core: FormCoreSlab"; "mutable Kid: FormKidSlab"; "mutable Chain: FormChainSlab"
      "mutable Units: FormUnitSlab"; "mutable TypeTbl: FormTypeSlab"; "mutable TyArgs: NodeIndex array"
      "mutable ConstTbl: FormConstSlab"; "mutable RealDecDigits: ByteTag array"; "mutable CtorTbl: FormCtorSlab"
      "mutable Decl: FormDeclSlab"; "mutable DeclPart: FormDeclPartSlab"; "mutable DeclMem: FormDeclMemSlab"
      "mutable Def: FormDefSlab"; "mutable DefParam: FormDefParamSlab"; "mutable Place: FormPlaceSlab"
      "mutable PlaceTypes: NodeIndex array"; "mutable Written: FormWrittenSlab"; "mutable Outside: FormOutsideSlab"
      "mutable OutOp: FormOutOpSlab"; "mutable LaterForm: FormLaterFormSlab"; "mutable LaterPart: FormLaterPartSlab"
      "mutable WConst: FormWConstSlab"; "FrontChecksMask: int array"; "mutable Meta: FormMetaSlab"
      "mutable InlinedRows: NodeIndex array"; "mutable InferredRows: NodeIndex array"; "mutable AddedNowRows: NodeIndex array"
      "mutable FormOfAst: NodeIndex array"; "TargetInfo: int array"; "FreezeDigest: int array"; "Counts: int array" ]
let formDecl = rx @"\btype\s+FormSoA\s*=\s*\{([^{}]*)\}"
let slabDecl = rx @"\btype\s+(Form\w+Slab)\s*=\s*\{([^{}]*)\}"
let checkForm report source =
    let forms = formDecl.Matches(source)
    if forms.Count <> 1 || (spaces.Replace(forms.[0].Groups.[1].Value, " ").Trim() <> String.concat " " formFields) then
        report "D" 1 "FormSoA differs from the 31 reviewed fields"
    let slabs =
        [ for m in slabDecl.Matches(source) -> m.Groups.[1].Value + ":" + compact m.Groups.[2].Value ]
        |> String.concat "|" |> Encoding.UTF8.GetBytes |> SHA256.HashData |> Convert.ToHexString
    if slabs <> "905CD0F42A8F6E7B360193C4B666E3385FF885E9042AC0CF56E1296A420BA14C" then
        report "D" 1 "Form slab storage differs from the 20 reviewed record layouts"

let phgForbidden = rx @"\b(?:VmSoaTable|extern\s+let|Clef\s*\.\s*Compiler|Compiler\s*\.\s*Service|ProofKernel|Verification|Composer)\b"
let projectDependency = rx @"(?i)\b(?:Clef[./\\]+Compiler|Compiler[./\\]+Service|Clef[/\\]+src|Verification|ProofKernel|Composer)\b"
let aliasLimit = rx @"(?i)\b(?:\w*depth|steps|hops|aliases|pathLen|projections)\s*[<>]=?\s*(?:[2-9]|[1-9][\d_]+)\b|\b(?:fldPath|rawFldPath)\s*>>>\s*(?:15|30|45)\b"
let capCounter = @"(?:\w*depth|rounds?|steps|iters?|iterations?|fuel|budget|candidates?|candCnt|candCount|conflicts?|instantiations?|unsatStep|origCnt|stepCnt|capacity|searchCapacity|candidateCapacity)"
let capNumber = @"(?:[1-9][\d_]*|0[xX][\da-fA-F_]+)\b"
let capIdentifier = @"(?:[\p{L}\p{Nl}_][\w\p{Nl}\p{Mc}\p{Cf}']*|``(?:[^`\r\n]|`(?!`))+``)"
let groupedAtom = rx (@"\(\s*(" + capIdentifier + @"|\w+)\s*\)")
let rec ungroupAtoms line =
    let next = groupedAtom.Replace(line, "$1")
    if next = line then line else ungroupAtoms next
let capTest = rx (@"(?i)\b(?:" + capCounter + @"\s*[<>]=?\s*" + capNumber + "|" + capNumber + @"\s*[<>]=?\s*" + capCounter + @"\b)")
let literalValue = rx (@"^\s*let\s+(literal\s+)?(" + capIdentifier + @")\s*(?::\s*int\s*)?=\s*(" + capNumber + @")\s*$")
let symbolicCap = rx (@"(?i)\b(" + capCounter + @")\s*[<>]=?\s*([a-z_]\w*)\b")
let witnessCounter = @"(?:i32Need|i64Need|bNeed|edgeCnt|nVars|vars|rows|cnt|varCnt|rowCnt|inCnt|curCnt|nxtCnt|finNxt|bestV|stateBox\s*\.\s*\[\s*0\s*\])"
let witnessComparison counter =
    let size = @"(?<size>" + counter + @")(?!\w)"
    let term = @"(?<limit>" + capNumber + "|" + capIdentifier + ")"
    rx (@"(?i)(?<!\w)(?:" + size + @"\s*[<>]=?\s*" + term + "|" + term + @"\s*[<>]=?\s*" + size + ")")
let witnessLimit = witnessComparison witnessCounter
// In these predicates every dimension matters, regardless of parameter or alias spelling.
let sizingPredicates =
    set [ "pkAuditLiaShape"; "pkAuditCutFits"; "pkAuditLiaReserveNext"; "pkAuditInputStride"
          "pkAuditEqualityWords"; "pkAuditCycleWords" ]
let sizingLimit = witnessComparison ("(?:" + witnessCounter + "|" + capIdentifier + ")")
// Classify arithmetic before comparing dimensions. Retain a symbolic
// operand whenever present, so backing lengths and checked machine limits
// stay symbolic. A constant expression cannot claim a minimum-one exemption.
let sizeArithmetic =
    let operand = @"(?:" + capIdentifier + "|" + capNumber + @"|0\b)"
    rx (@"(?<![\w.])(" + operand + @")\s*(?:[-+*/%]|<<<|>>>)\s*(" + operand + @")(?![\w.])")
let rec sizingAtoms (line:string) =
    let next =
        sizeArithmetic.Replace(line, MatchEvaluator(fun m ->
            let a, b = m.Groups.[1].Value, m.Groups.[2].Value
            if not (Char.IsDigit a.[0]) then a
            elif not (Char.IsDigit b.[0]) then b
            else "0x0")) |> ungroupAtoms
    if next = line then line else sizingAtoms next
let capBinding = rx (@"(?i)\blet\s+(?:(?:literal|mutable)\s+)?(?:\w*(?:max_?(?:steps|depth|rounds|iters|iterations|candidates|cands|conflicts|capacity)|_budget(?:_max)?|_unroll_limit)|fuel|budget|(?:depth|steps?|iteration|round|candidate|search|alias|path|hop|capacity|unroll)(?:Limit|Cap|Budget))\s*(?::\s*int\s*)?=\s*" + capNumber)
let checkCaps (path:string) report source =
    let constants = Dictionary<string,string>()
    let locals = Dictionary<string,string>()
    let mutable owner = ""
    for i,line in lines source |> Array.indexed do
        let binding = decl.Match(line)
        if binding.Success then
            owner <- binding.Groups.[1].Value
            locals.Clear()
        let line = ungroupAtoms line
        let line = if sizingPredicates.Contains owner then sizingAtoms line else line
        let value = literalValue.Match(line)
        if value.Success then
            let scope = if value.Groups.[1].Success then constants else locals
            scope.[value.Groups.[2].Value] <- value.Groups.[3].Value
        let statement = line.Trim()
        if path.EndsWith("/ProofWitnessChecker.clef", StringComparison.Ordinal) then
            // A precondition on a solver is just as much a ceiling as an early return.
            let limit = if sizingPredicates.Contains owner then sizingLimit else witnessLimit
            for m in limit.Matches(line) do
                let resolve name =
                    match locals.TryGetValue(name), constants.TryGetValue(name) with
                    | (true, n), _ | _, (true, n) -> name, n
                    | _ -> name, name
                let name, n = resolve m.Groups.["limit"].Value
                let name, n = if Char.IsDigit(n.[0]) then name, n else resolve m.Groups.["size"].Value
                if Char.IsDigit(n.[0]) then
                    let comparison = compact m.Value
                    let minimum =
                        (n = "1" && (comparison.EndsWith(">=" + name) || comparison.EndsWith("<" + name) ||
                                     comparison.StartsWith(name + "<=") ||
                                     (comparison.StartsWith(name + ">") && not (comparison.StartsWith(name + ">="))))) ||
                        (n = "4" && comparison = "i32Need>=" + name) ||
                        (owner = "pkAuditEqualityWords" && comparison = "words>=4") ||
                        (owner = "pkAuditInputStride" &&
                         (statement = "ensure fun r -> r >= width && r >= 8" || statement = "if width < 8 then 8 else width"))
                    let successor = owner = "pkAuditNegCycleWitness" &&
                                    statement = "let nextIdx = if i + 1 < edgeCnt then i + 1 else 0"
                    if not minimum && not successor then report "D" (i+1) ("fixed certificate size limit: " + m.Value)
        if not (statement.StartsWith("invariant ") || statement.StartsWith("require ") || statement.StartsWith("ensure ")) then
            let alias =
                path = bounds && (aliasLimit.Matches(line) |> Seq.exists (fun m ->
                    let cmp = compact m.Value
                    not (cmp.EndsWith("9223372036854775807"))))
            if alias then report "B" (i+1) ("fixed alias/path limit: " + statement)
            if capBinding.IsMatch(line) then report "D" (i+1) ("fixed budget: " + statement)
            for m in symbolicCap.Matches(line) do
                let name = m.Groups.[2].Value
                let fixedValue =
                    match locals.TryGetValue(name), constants.TryGetValue(name) with
                    | (true, n), _ | _, (true, n) -> Some n
                    | _ -> None
                // These follow from the exact float domain and the signed fuel product.
                match name, fixedValue with
                | "CC_POLYBOX_BISECT_STEPS", Some "26" when path.EndsWith("/PolyRingAndGroebner.clef") -> ()
                | "CC_BUDGET_CAP", Some "1073741824" when path.EndsWith("/DContContractVerifier.clef") -> ()
                | _, Some n ->
                    let gate = if path = bounds then "B" else "D"
                    report gate (i+1) (sprintf "fixed search limit: %s (%s)" m.Value n)
                | _ -> ()
            for m in capTest.Matches(line) do
                let test = compact m.Value
                // Bounded scratch slots fall back to a complete evaluator. Float scaling
                // ends at the representation limit of 2^20. Neither cuts off search.
                let envelope =
                    test.EndsWith("9223372036854775807") || test.EndsWith("9223372036854775804") ||
                    (path = verification + "Contracts/FloatGappa.clef" && owner = "ccFloatHalfUlpAtto" &&
                     statement = "while lim < maxMagLra && steps < 20 do") ||
                    (path = verification + "ProofKernel/ProofWitnessChecker.clef" &&
                     match owner, statement with
                     | "pkBridgeCutToCertBuf", "if inCnt < 1 || stepCnt < 1 || stepCnt > stOp.Length || stepCnt > stA.Length || stepCnt > stB.Length || stepCnt > stM1.Length || stepCnt > stM2.Length then -1"
                     | "pkAuditVerifyCuttingPlaneChain", "if stepCnt < 1 || stepCnt > stOp.Length || stepCnt > stA.Length || stepCnt > stB.Length || stepCnt > stM1.Length || stepCnt > stM2.Length ||"
                     | "pkAuditResolutionWitness", "if origCnt < 1 || stepCnt < 1 then false"
                     | "pkBridgeCdclLratToBoundCert", "if origCnt < 1 || not (liveCertEnsureBuf ledger 1 i32Need (origCnt + 2) (total + 2)) then -1" -> true
                     | _ -> false)
                if not alias && not envelope then report "D" (i+1) ("fixed search limit: " + m.Value)

let forallReader = rx @"(?ms)^let\s+configuredForallLimit\s*\(\s*\).*?(?=^\S|\z)"
let checkDriver report (source:string) =
    let code = compact (forallReader.Match(source).Value)
    let writes = Regex.Matches(compact source, @"State\.\[PHG_FORALL_UNROLL_LIMIT\]<-")
    if not (code.Contains("letvalue=hostReadEnvVar\"CLEF_FORALL_UNROLL_LIMIT\"letmutablelimit=0let") &&
            code.EndsWith("ifvalidthenlimitelse0") && writes.Count = 1 &&
            Regex.Matches(code, "limit<-").Count = 1 && code.Contains("limit<-limit*10+digit") &&
            (compact source).Contains("State.[PHG_FORALL_UNROLL_LIMIT]<-configuredForallLimit()")) then
        report "D" 1 "CLEF_FORALL_UNROLL_LIMIT must be opt-in and default to zero"

let checkQueries path report (code:string) (source:string) =
    let body name =
        Regex.Match(code, @"(?ms)^let\s+" + name + @"\b.*?(?=^\S|\z)").Value
    let pin name rule =
        let annotation = @"(?m)^///\s*@spec-rule:[^\r\n]*\b" + Regex.Escape(rule) + @"\b[^\r\n]*\r?\nlet\s+" + name + @"\b"
        if not (Regex.IsMatch(source, annotation)) then report "D" 1 (name + " missing " + rule)
    let pooled name pool count =
        let query = body name
        let borrow = @"\bsdBorrow\s+t\s*\.\s*" + pool + @"\b"
        if Regex.Matches(query,borrow).Count <> count ||
           Regex.IsMatch(query, @"\bArray\s*\.\s*(?:create|zeroCreate|init|copy|sub)\b") then
            report "D" 1 (name + " must reuse scoped " + pool + " storage")
    if path = verification + "ProofKernel/SemanticDistillation.clef" then
        pooled "sdOpenClause" "Clauses" 2
        pin "sdFreeBindings" "rule.saturation.revision@0239"
        let cache = compact (body "sdFreeBindings")
        if not (cache.Contains("&&t.DependencyRevision=ast.Checks.[0].Contracts.Revisionletindex=ifstablethenpkVisitt.Dependencies") &&
                (compact code).Contains("t.DependencyRevision<-ast.Checks.[0].Contracts.Revision")) then
            report "D" 1 "free binding cache requires the live contract revision"
    elif path = verification + "ProofKernel/SemanticPredicates.clef" then
        pooled "sdTriggerTerms" "Triggers" 1
        pin "sdTriggerTerms" "rule.saturation.dependencies@0239"

let inspect (path:string) (text:string) =
    let errors = ResizeArray<_>()
    let report gate line reason = errors.Add(gate, line, reason)
    let code = clean text
    let locate (pattern:Regex) rule =
        let mutable start, line = 0, 1
        for m in pattern.Matches(code) do
            for i = start to m.Index-1 do
                if code.[i] = '\n' then line <- line + 1
            start <- m.Index
            report rule line m.Value
    if path.StartsWith("PHG/src/") then
        if path.EndsWith(".fidproj") then
            let manifest = Regex.Replace(text, @"(?m)#[^\r\n]*", "")
            if projectDependency.IsMatch(manifest) then report "D" 1 "PHG project depends on compiler"
        else
            locate phgForbidden "D"
            if path = form then checkForm report code
            elif formDecl.IsMatch(code) then report "D" 1 "extra FormSoA declaration"
            if path = layout && not ((compact code).Contains("letconfigured=journal.State.[PHG_FORALL_UNROLL_LIMIT]ifconfigured>0&&configured<widththenconfiguredelsewidth")) then
                report "D" 1 "unconfigured forall budget must cover the full width"
    else
        locate retiredToken "A"
        if path = driver then checkDriver report code
        if path.StartsWith(verification) then
            checkBoundary path report code
            if path = houdini then checkHoudini report code
            else checkDecoders path report code
            checkOwnership path report code
            checkClosure path report code text
            checkCaps path report code
            checkQueries path report code text
    List.ofSeq errors

let read path = File.ReadAllText(Path.Combine(root,path))
let selfTest () =
    let mutable probes = 0
    let reject gate path source =
        probes <- probes + 1
        if inspect path source |> List.exists (fun (g,_,_) -> gate = g) |> not then
            failwithf "Gate %s missed probe %d in %s" gate probes path
    let accept path source =
        match inspect path source with
        | [] -> ()
        | failures -> failwithf "Unexpected rejection in %s: %A" path failures
    let sd = verification + "ProofKernel/SemanticDistillation.clef"
    let predicates = verification + "ProofKernel/SemanticPredicates.clef"
    let current = read sd
    reject "D" sd (current.Replace("sdBorrow t.Clauses size", "Array.zeroCreate size"))
    reject "D" sd (current.Replace("t.DependencyRevision = ast.Checks.[0].Contracts.Revision", "true"))
    reject "D" sd (current.Replace("rule.saturation.revision@0239", "missing"))
    let trigger = read predicates
    reject "D" predicates (trigger.Replace("sdBorrow t.Triggers 0", "Array.create 4 0"))
    reject "D" predicates (trigger.Replace("rule.saturation.dependencies@0239", "missing"))
    let added = verification + "ProofKernel/NewWrapper.clef"
    reject "C" added "let alias = Retired.ccPolyBuild\nlet wrap node = alias node"
    reject "C" added "let x = astAllocWorkRow\nlet wrap tree = x tree"
    reject "C" added "let check = function\n    | SdSafety.Unsafe ->\n        ccEvalPredCore n"
    reject "C" added "let eval = function\n    | SdSafety.Unsafe -> (ccEvalArith) n"
    reject "C" added "let eval = function\n    | SdSafety.Unsupported -> (result <- ((Legacy.ccCheckExpr n)))"
    reject "C" added "if safety = SdSafety.Unsafe then\n    result <- ( (* fallback *) pkAccumTerms n)"
    accept added "let eval = function\n    | SdSafety.Unsafe -> (unsettled n)\n    | _ -> ccEvalArith n"
    reject "C" added "let helper n = tokEqLit src tok n \"bypass\""
    for name in retired do
        reject "A" added ("let " + name + " x = x")
        reject "A" added ("let bridge x = Legacy." + name + " x\nlet outer x = bridge x")
    accept added "let text = \"pkAccumLinear\" // ccBetaOperator\n(* nested (* pkLinearPush *) ccArenaAffine *)"
    for body in
        [ "ast.Kind.[n]"; "renamed.Kind.[n]"; "let kinds = renamed.Kind\n    kinds.[n]"
          "let inner n = ast.F1.[n].Idx\n    inner n"; "let b = ast\n    b.F2.[n]"
          "match toNodeKind k with | NodeKind.Binop -> 1 | _ -> 0"
          "let op = TokenKind.Plus\n    op" ] do
        reject "B" houdini ("let decode (ast: AstSoA) =\n    " + body)
    for owner, site in kindSites do
        let approved = "let " + owner + " (ast: AstSoA) =\n    " + site
        accept houdini approved
        reject "B" houdini (approved + "\n    " + site)
        reject "B" houdini (approved.Replace(owner, "notApproved"))
        reject "B" houdini (approved.Replace("\n    ", "\n    let nested (x: int) =\n        "))
    accept houdini "let alias (ast: AstSoA) = ast.Kind.Length"
    accept houdini "let compareNormalized op = op = TokenKind.Lt"
    reject "B" bounds "while steps < 8 do"
    reject "B" bounds "let length = 8\n    while steps < length do"
    reject "D" added "let literal SOME_NAME = 12\nlet search depth = depth >= SOME_NAME"
    accept added "let search (depth: int) (remaining: int) = depth < remaining"
    reject "B" bounds "if fldDepth <= 3 then"
    reject "B" bounds "if fldDepth >= 2 then false else walk"
    reject "B" bounds "if pDepth >= 2 then false else walk"
    reject "D" added "if fldDepth >= 2 then false else walk"
    reject "B" bounds "if fldDepth >= (2) then false else walk"
    reject "D" added "if (fldDepth) >= ((2)) then false else walk"
    reject "D" added "if (2) <= (fldDepth) then false else walk"
    reject "D" added "let literal MAXIMUM = (32)\nlet search depth = depth >= (MAXIMUM)"
    let witness = verification + "ProofKernel/ProofWitnessChecker.clef"
    for owner, body in
        [ "pkAuditLiaShape", "width <= 8 && count <= 64"
          "pkAuditLiaShape", "count <= 64"
          "pkAuditLiaShape", "width <= 8"
          "pkAuditLiaShape", "width + 1 <= 8"
          "pkAuditLiaShape", "width <= (4 + 4)"
          "pkAuditCutFits", "(2 * 32) >= (steps + 1)"
          "pkAuditCycleWords", "let bound = (8 * 16)\n    if edges > bound then -1 else edges"
          "pkAuditLiaShape", "(``row count``) <= 64"
          "pkAuditCutFits", "let limit' = 64\n    if limit' < μέγεθος then false else true"
          "pkAuditCutFits", "require (renamed <= (8))"
          "pkAuditLiaReserveNext", "live < 64"
          "pkAuditEqualityWords", "if nodes > 256 then -1 else nodes"
          "pkAuditEqualityWords", "if 128 < edges then -1 else edges"
          "pkAuditCycleWords", "if edges > 128 then -1 else edges"
          "pkAuditCycleWords", "let ceiling = 128\n    if ceiling < links then -1 else links" ] do
        reject "D" witness ("let " + owner + " x =\n    " + body)
    accept witness "let pkAuditLiaShape width count = width > 0 && count <= (PHG_INDEX_MAX - count) / width"
    accept witness "let pkAuditInputStride width =\n    ensure fun r -> r >= width && r >= 8\n    if width < 8 then 8 else width"
    for snippet in
        [ "if i32Need <= 8388608 then"; "if bNeed <= 4_194_304 then"; "if edgeCnt <= 8388608 then"
          "if 8 >= varCnt then"; "while nxtCnt < 64 do"; "while curCnt < 64 do"; "if rows > 64 then"
          "if vars >= 8 then"; "require (0 <= inCnt && inCnt <= 64)"; "require (varCnt <= 8)"; "if cnt > 64 then false"
          "while stateBox.[0] < 64 do"; "if nVars > 1048576 then false"
          "let literal LIMIT = 64\nlet step nxtCnt = LIMIT > nxtCnt"; "let ceiling = 8\n    if varCnt <= ceiling then" ] do
        reject "D" witness snippet
    accept witness "if i32Need >= 1 && edgeCnt <= edges.Length && varCnt <= rowStride then"
    // Exercise the semantic rules alone. A fingerprint mismatch cannot make these probes pass.
    for file, snippet in
        [ "Contracts/ExprAndPredChecker", "let pick = sdOperands"
          "ProofKernel/SemanticValues", "let pair = sdOperands ast n"
          "ProofKernel/SemanticObservations", "let read (pair: SdOperands) = pair.Operation"
          "ProofKernel/SemanticPaths", "let pick = Legacy.sdOperands"
          "ProofKernel/SemanticDistillation", "let pick = sdOperands"
          "ProofKernel/SemanticReductions", "let pick = (sdOperands)"
          "Contracts/BoundsModeShift", "let pair = Legacy.sdOperands ast node"
          "Contracts/DefinednessAndEnsures", "let ccCheckDefinedness op = op = int TokenKind.Shl"
          "Contracts/ExprAndPredChecker", "let ccCheckExprCore op = op = int TokenKind.Mod"
          "Contracts/ExprAndPredChecker", "let ccCheckExprCore x =\n    | NodeKind.Binop -> x.F1.[i].Idx"
          "Contracts/DefinednessAndEnsures", "let ccCheckDefinedness x =\n    | NodeKind.Binop ->\n        let i = x.F3.[n]"
          "Contracts/DefinednessAndEnsures", "let ccCheckDefinedness x =\n    | NodeKind.Binop -> ccDischargeOblAtSite site ObligationKind.BitwiseBounds"
          "Contracts/DefinednessAndEnsures", "let ccCheckShiftDemand x = x.F3.[n].Idx"
          "Contracts/AlgebraAndDivisor", "let ccAllDivisorsNonZero op = op = int TokenKind.Slash"
          "Contracts/BoundsModeShift", "let ccExtentInputs x = x.Aux.[n]"
          "ProofKernel/SemanticValues", "let sdCarrierDomain x n = x.Kind.[n]"
          "Contracts/FloatGappa", "let ccParseFloatAttoNode source i = source.F5.[i]"
          "Contracts/EnvAndState", "let ccFloatLiteral tree n = tree.F4.[n].Idx"
          "ProofKernel/SemanticObservations", "let rec renamed t n = isFloatTy t.Ty.[n].Idx || renamed t t.F2.[n].Idx"
          "ProofKernel/SemanticObservations", "let sdUsesRoundedDomain tree n = tree.Kind.[n] = NodeKind.Float" ] do
        probes <- probes + 1
        let mutable caught = false
        checkBoundary (verification + file + ".clef") (fun g _ _ -> if g = "B" then caught <- true) snippet
        if not caught then failwithf "Gate B missed %s" snippet
    let emptyProof = "let pkAuditResolutionWitness sc =\n    if origCnt < 1 || stepCnt < 1 then false"
    accept witness emptyProof
    reject "D" witness (emptyProof.Replace("then false", "then false else walk"))
    reject "D" added "if origCnt < 1 || stepCnt < 1 then false"
    for path in [ added; bounds; verification + "Contracts/EvalAndAssume.clef"
                  verification + "ProofKernel/SemanticPaths.clef"; verification + "Contracts/DefinednessAndEnsures.clef"
                  verification + "Contracts/EMatchAndAuto.clef"; verification + "Contracts/ExprAndPredChecker.clef"
                  verification + "Contracts/PolyRingAndGroebner.clef"; verification + "ProofKernel/ProofWitnessChecker.clef" ] do
        reject "B" path "let alias tree n =\n    let kinds = tree.Kind\n    kinds.[n] = NodeKind.Forall"
        reject "B" path "let read a i =\n    let p = a.F4\n    let local j = p.[j].Idx\n    local i"
        reject "B" path "let choose tree n = tree.F1.[n].Idx = int TokenKind.Eq"
        reject "B" path "let coordinate tree n = (sdOperands tree n).Operation"
        reject "B" path "let split a n = a.Kind.[n] = NodeKind.Bool"
        reject "B" path "let create tree st a b = astAllocWorkRow tree st (int NodeKind.Unary) (int TokenKind.Not) a b 0 0"
        reject "B" path "let rec root x = x\nand branch tree n = tree.Aux.[n] >= 0"
        accept path "let solve op = op = int TokenKind.Eq || op = int TokenKind.And"
        reject "B" path "let pick renamed n = renamed.F1.[n].Idx"
        reject "B" path "let renamed ast n =\n    ast.Kind.[n] = NodeKind.Var && ast.F4.[n].Idx = int VarKind.ConstLit && ast.Aux.[n] >= 0"
        reject "B" path "let outer a n =\n    let kinds = a.F4\n    let values = a.Aux\n    toVarKind kinds.[n].Idx = VarKind.ConstLit && values.[n] >= 0"
        reject "B" path "let renamed (tree: AstSoA) n =\n    let op = tree.F1.[n].Idx\n    op = int TokenKind.Plus"
        reject "B" path "let outer a n =\n    let local b = b.Kind.[n] = NodeKind.Binop\n    local a"
        reject "B" path "let asNumber tree n = parseIntVal src tok tree.F1.[n].Idx"
        accept path "let query ast n = (sdScalarPlan ast n).Arithmetic = int TokenKind.Plus"
        if path <> added then
            let original = read path
            // Test the added decoder independently. The full source is
            // checked once below, even if other files already failed.
            let rejectAdded snippet =
                reject "B" path snippet
                reject "B" path (original + snippet)
            rejectAdded "\nlet beta a i = astAllocWorkRow a i 0 0 0 0 0 0"
            rejectAdded "\nlet literalAt t n = t.Kind.[n] = NodeKind.Var && t.F4.[n].Idx = int VarKind.ConstLit && t.Aux.[n] >= 0"
            rejectAdded "\nlet renamed tree n = tree.F1.[n].Idx = int TokenKind.Plus"
    for body in [ "if depth >= 12 then false"; "while rounds < 256 do"; "let literal PK_CDCL_MAX_CONFLICTS = 256"
                  "let literal QF_INST_BUDGET_MAX = 8"; "if unsatStep > 1048576 then -1"; "let budget = 32"
                  "if capacity >= 128 then false"; "while 24 > iterations do"; "let searchCap = 256" ] do
        reject "D" added body
    reject "D" (verification + "ProofKernel/ProofWitnessChecker.clef") "if nVars > 1048576 then false"
    accept added "let literal PK_CDCL_MAX_CONFLICTS = 0\nwhile depth < ast.Kind.Length do"
    let phg = "PHG/src/PHG/Added.clef"
    for body in [ "let t: VmSoaTable = table"; "extern\n    let f () : int"; "open Clef.Compiler.Service.Verification" ] do
        reject "D" phg body
    reject "D" "PHG/src/PHG/PHG.fidproj" "dependencies = [\"../Clef.Compiler.Service/project.fidproj\"]"
    let original = read form
    for field in [ "mutable Core: int"; "mutable Replacement: FormCoreSlab"; "mutable Core: FormCoreSlab\n      Extra: int" ] do
        reject "D" form (original.Replace(formFields.Head, field))
    reject "D" form (original.Replace("Con: ByteTag array", "Con: ByteTag array\n      Semantic: int array"))
    reject "D" driver ((read driver).Replace("if valid then limit else 0", "if valid then limit else 64"))
    reject "D" driver ((read driver).Replace("CLEF_FORALL_UNROLL_LIMIT", "UNREVIEWED_LIMIT"))
    reject "D" driver ((read driver).Replace("let mutable limit = 0", "let mutable limit = 32"))
    reject "D" driver (read driver + "\n    sym.Journal.State.[PHG_FORALL_UNROLL_LIMIT] <- 32")
    reject "D" layout ((read layout).Replace("then configured else width", "then configured else 32"))
    for file in consumerModules do
        let folder = if Set.contains file (set ["KernelCore"; "RelationalProductPhg"; "ProofWitnessChecker"; "EGraphAndSimp"]) then "ProofKernel/" else "Contracts/"
        let path = verification + folder + file + ".clef"
        let source = read path
        for injected in
            [ "let direct ast n = ast.Kind.[n] = NodeKind.Binop"
              "let alias t = let k = t.Kind in k"
              "let outer tree =\n    let nested x = x.F1.[0].Idx\n    nested tree"
              "let f x = (sdOperands x 0).Kind = NodeKind.Int" ] do
            reject "B" path (source + "\n" + injected)
        reject "C" path "let indirect = Legacy.ccRwTermSize\nlet wrapped n = indirect n"
    printfn "Retirement self-test: %d seeded violations rejected" probes

selfTest ()
let files =
    [ for folder in [ "clef/src"; "Composer/src"; "PHG/src" ] do
        for file in Directory.EnumerateFiles(Path.Combine(root,folder), "*", SearchOption.AllDirectories) do
            if file.EndsWith(".clef") || (folder = "PHG/src" && file.EndsWith(".fidproj")) then
                yield Path.GetRelativePath(root,file).Replace('\\','/') ]
    |> List.sort
for required in [ yield houdini; yield bounds; yield form; yield layout; yield driver; yield "PHG/src/PHG/PHG.fidproj"
                  for KeyValue(file,_) in decoderInventory do yield verification + file ] do
    if not (List.contains required files) then failwithf "Missing gate input: %s" required
let failures =
    [ for path in files do
        for gate, line, reason in inspect path (read path) do
            eprintfn "%s %s:%d %s" gate path line reason
            yield gate ]
for gate in [ "A"; "B"; "C"; "D" ] do
    printfn "Gate %s: %d violations" gate (failures |> List.filter ((=) gate) |> List.length)
if not failures.IsEmpty then exit 1
