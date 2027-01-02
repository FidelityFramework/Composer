param(
    [string]$ClefExe = (Join-Path $PSScriptRoot '..\.artifacts\clef.exe'),
    [string]$FarscapeJsirFidproj = 'C:\wk\ClefWorkspace\Farscape\src\Farscape.Jsir.fidproj'
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path $ClefExe)) {
    throw "Clef compiler not found at $ClefExe"
}
if (-not (Test-Path $FarscapeJsirFidproj)) {
    $legacyFarscape = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'Farscape\clef\Farscape.Jsir.fidproj'
    if (Test-Path $legacyFarscape) { $FarscapeJsirFidproj = $legacyFarscape }
}

$passed = 0
$failed = 0
function Pass($name) { $script:passed++; Write-Host "  [GREEN] $name" }
function Fail($name, $msg) { $script:failed++; Write-Host "  [RED]   $name : $msg" }

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_farscape_dom_" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    # -------------------------------------------------------------------------
    # DOM_01: Real Farscape.Jsir DOM Binding Generation (dom.d.ts + jsir_gen)
    # -------------------------------------------------------------------------
    $helpersJs = @'
export function asNode(el) {
  return el;
}
export function textAsNode(t) {
  return t;
}
'@
    $helpersJsPath = Join-Path $tmpDir 'dom_helpers.mjs'
    $helpersMlirPath = Join-Path $tmpDir 'dom_helpers.jsir.mlir'
    [System.IO.File]::WriteAllText($helpersJsPath, $helpersJs, [System.Text.UTF8Encoding]::new($false))

    $wslJsIn = "/mnt/" + $helpersJsPath.Substring(0, 1).ToLowerInvariant() + ($helpersJsPath.Substring(2) -replace '\\', '/')
    $wslMlirOut = "/mnt/" + $helpersMlirPath.Substring(0, 1).ToLowerInvariant() + ($helpersMlirPath.Substring(2) -replace '\\', '/')
    & wsl bash -lc "~/.local/bin/jsir_gen --input_file='$wslJsIn' --passes=source2ast,ast2jsir --output_file='$wslMlirOut'" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $helpersMlirPath)) {
        Fail "DOM_01_FarscapeRealDomGeneration" "jsir_gen failed (rc=$LASTEXITCODE)"
    } else {
        $genDir = Join-Path $tmpDir 'farscape_dom_gen'
        $appDir = Join-Path $tmpDir 'ranvier_dom_app'
        New-Item -ItemType Directory -Force -Path $genDir | Out-Null
        New-Item -ItemType Directory -Force -Path $appDir | Out-Null

        $rawMlir = [System.IO.File]::ReadAllText($helpersMlirPath)
        $mlirLit = $rawMlir.Replace('\', '\\').Replace('"', '\"').Replace("`r", '').Replace("`n", '\n')
        $farscapeRel = $FarscapeJsirFidproj -replace '\\', '/'

        $genFidproj = @"
[package]
name = "FarscapeDomGen"
version = "0.1.0"

[dependencies]
farscape_jsir = { path = "$farscapeRel" }

[build]
sources = ["Gen.clef"]
output_kind = "console"
"@
        $genClef = @"
module FarscapeDomGen

open Farscape.Jsir.Ingest
open Farscape.Jsir.Saturation
open Farscape.Jsir.XanthamWire

let emitMode (mode: string) : int =
    let mlirText = "$mlirLit"
    let jm = ingestJsirMlir mlirText
    let sat = saturateJsir jm
    let dts =
        "interface Document {\n"
        + "  createElement(tag: string): Element;\n"
        + "  createTextNode(data: string): Text;\n"
        + "  getElementById(id: string): Element | null;\n"
        + "}\n"
        + "interface Node {\n"
        + "  appendChild(child: Node): Node;\n"
        + "  removeChild(child: Node): Node;\n"
        + "}\n"
        + "interface Element {\n"
        + "  readonly tagName: string;\n"
        + "  className: string;\n"
        + "  setAttribute(name: string, value: string): void;\n"
        + "  removeAttribute(name: string): void;\n"
        + "  addEventListener(evType: string, listener: (ev: Event) => void): void;\n"
        + "}\n"
        + "interface Text {\n"
        + "  data: string;\n"
        + "}\n"
        + "interface Event {\n"
        + "  readonly eventType: string;\n"
        + "  preventDefault(): void;\n"
        + "}\n"
        + "declare var document: Document;\n"
        + "export declare function asNode(el: Element): Node;\n"
        + "export declare function textAsNode(t: Text): Node;\n"
    let dm = parseDtsDeclarations dts
    let ov : JsirOverrides = {
        Count = 15
        FnNames = [|
            "Document_createElement"; "Document_createTextNode"; "Document_getElementById";
            "Node_appendChild"; "Node_removeChild";
            "Element_get_tagName"; "Element_get_className"; "Element_set_className";
            "Element_setAttribute"; "Element_removeAttribute"; "Element_addEventListener";
            "Text_get_data"; "Text_set_data";
            "Event_get_eventType"; "document"
        |]
        ForcedTier = [|
            TIER_1_GUARDED; TIER_0_ELIDED; TIER_0_ELIDED;
            TIER_0_ELIDED; TIER_0_ELIDED;
            TIER_0_ELIDED; TIER_0_ELIDED; TIER_0_ELIDED;
            TIER_1_GUARDED; TIER_0_ELIDED; TIER_0_ELIDED;
            TIER_0_ELIDED; TIER_0_ELIDED;
            TIER_0_ELIDED; TIER_0_ELIDED
        |]
        ForcedReadOnly = [|
            0; 0; 1;
            0; 0;
            1; 1; 0;
            0; 0; 0;
            1; 0;
            1; 1
        |]
        Rationale = [|
            "W3C DOM createElement throws InvalidCharacterError on invalid tag name";
            "W3C DOM createTextNode is total and non-throwing";
            "W3C DOM getElementById returns Element | null, never undefined";
            "W3C DOM Node.appendChild audited on owned newly created nodes";
            "W3C DOM Node.removeChild audited on attached children";
            "W3C DOM Element.tagName is readonly string";
            "W3C DOM Element.className getter is readonly string";
            "W3C DOM Element.className setter is total";
            "W3C DOM Element.setAttribute throws InvalidCharacterError on invalid name";
            "W3C DOM Element.removeAttribute is total";
            "W3C DOM Element.addEventListener registers callback";
            "W3C DOM Text.data getter is readonly string";
            "W3C DOM Text.data setter is total";
            "W3C DOM Event.eventType getter is readonly string";
            "W3C DOM global document singleton"
        |]
    }
    let res = crossCheckAndEmitWithOverrides "Dom" "dom" dm jm sat ov
    if mode = "clef" then
        Console.write res.ClefSource
        0
    elif mode = "bridge" then
        Console.write (emitHostBridgeJs "dom" dm)
        0
    else
        let ok =
            res.WitnessCount = 18
            && res.BareWitnessBytes.Length > 6
            && res.BareWitnessBytes.[0] = 0x46
            && res.BareWitnessBytes.[1] = 0x4A
            && res.BareWitnessBytes.[2] = 0x53
            && res.BareWitnessBytes.[3] = 0x57
            && res.DiagCount = 0
        if ok then
            Console.writeln "BARE_FJSW_OK"
            0
        else
            Console.ewriteln (Format.int res.WitnessCount)
            1

[<EntryPoint>]
let main (args: string array) : int =
    if args.Length >= 1 then emitMode args.[0]
    else emitMode "check"
"@
        $genProjPath = Join-Path $genDir 'Gen.fidproj'
        $genClefPath = Join-Path $genDir 'Gen.clef'
        $genExePath = Join-Path $genDir 'farscape_dom_gen.exe'
        [System.IO.File]::WriteAllText($genProjPath, $genFidproj, [System.Text.UTF8Encoding]::new($false))
        [System.IO.File]::WriteAllText($genClefPath, $genClef, [System.Text.UTF8Encoding]::new($false))

        $compOut = (& $ClefExe compile $genProjPath -o $genExePath 2>&1) | Out-String
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $genExePath)) {
            Fail "DOM_01_FarscapeRealDomGeneration" "generator compile failed: $($compOut.Trim())"
        } else {
            $domClefText = (& $genExePath clef) -join "`n"
            $bridgeJsText = (& $genExePath bridge) -join "`n"
            $bareCheck = (& $genExePath check 2>&1) | Out-String
            if ($LASTEXITCODE -ne 0 -or -not $bareCheck.Contains("BARE_FJSW_OK")) {
                Fail "DOM_01_FarscapeRealDomGeneration" "BARE check failed: $($bareCheck.Trim())"
            } else {
                $domClefPath = Join-Path $appDir 'Dom.clef'
                $bridgeJsPath = Join-Path $appDir 'dom_host.mjs'
                [System.IO.File]::WriteAllText($domClefPath, $domClefText, [System.Text.UTF8Encoding]::new($false))
                [System.IO.File]::WriteAllText($bridgeJsPath, $bridgeJsText, [System.Text.UTF8Encoding]::new($false))
                Pass "DOM_01_FarscapeRealDomGeneration"

                # -------------------------------------------------------------------------
                # DOM_02: Pure-Clef Ranvier-Style Reactive Component -> JSIR -> Live DOM
                # -------------------------------------------------------------------------
                $reactiveClef = @'
module Reactive

type IntSignal = {
    mutable Value: int
    Subs: (unit -> unit) array
    mutable SubCount: int
}

type BoolSignal = {
    mutable Value: bool
    Subs: (unit -> unit) array
    mutable SubCount: int
}

let createIntSignal (init: int) : IntSignal =
    let subs : (unit -> unit) array = Array.zeroCreate 16
    { Value = init; Subs = subs; SubCount = 0 }

let getIntSignal (s: IntSignal) : int = s.Value

let setIntSignal (s: IntSignal) (next: int) : unit =
    if s.Value <> next then
        s.Value <- next
        let mutable i = 0
        while i < s.SubCount && i < s.Subs.Length do
            let cb = s.Subs.[i]
            cb ()
            i <- i + 1

let effectInt (s: IntSignal) (fn: int -> unit) : unit =
    let idx = s.SubCount
    if idx >= 0 && idx < s.Subs.Length then
        s.Subs.[idx] <- (fun () -> fn s.Value)
        s.SubCount <- idx + 1
        fn s.Value

let createBoolSignal (init: bool) : BoolSignal =
    let subs : (unit -> unit) array = Array.zeroCreate 16
    { Value = init; Subs = subs; SubCount = 0 }

let setBoolSignal (s: BoolSignal) (next: bool) : unit =
    if s.Value <> next then
        s.Value <- next
        let mutable i = 0
        while i < s.SubCount && i < s.Subs.Length do
            let cb = s.Subs.[i]
            cb ()
            i <- i + 1

let effectBool (s: BoolSignal) (fn: bool -> unit) : unit =
    let idx = s.SubCount
    if idx >= 0 && idx < s.Subs.Length then
        s.Subs.[idx] <- (fun () -> fn s.Value)
        s.SubCount <- idx + 1
        fn s.Value
'@
                $viewClef = @'
module View

open Dom
open Reactive

type Part =
    | Attr of string * string
    | ClassName of string
    | ReactiveClass of BoolSignal * string * string
    | OnClick of (JsRef<Event> -> unit)
    | StaticText of string
    | ReactiveIntText of IntSignal * (int -> string)
    | Child of string * Part array
    | ShowWhen of BoolSignal * string * Part array

type MountSlot = {
    mutable Mounted: bool
    mutable El: Option<JsRef<Element>>
}

let rec applyPart (parent: JsRef<Element>) (part: Part) : unit =
    match part with
    | Attr (k, v) ->
        let _ = Element_setAttribute parent k v
        ()
    | ClassName cls ->
        Element_set_className parent cls
    | ReactiveClass (sigB, whenTrue, whenFalse) ->
        effectBool sigB (fun b ->
            Element_set_className parent (if b then whenTrue else whenFalse))
    | OnClick handler ->
        Element_addEventListener parent "click" handler
    | StaticText s ->
        let tn = Document_createTextNode document s
        let _ = Node_appendChild (asNode parent) (textAsNode tn)
        ()
    | ReactiveIntText (sigI, fmt) ->
        let tn = Document_createTextNode document (fmt (getIntSignal sigI))
        let _ = Node_appendChild (asNode parent) (textAsNode tn)
        effectInt sigI (fun v -> Text_set_data tn (fmt v))
    | Child (tag, parts) ->
        match Document_createElement document tag with
        | Ok el ->
            let mutable i = 0
            while i < parts.Length do
                applyPart el parts.[i]
                i <- i + 1
            let _ = Node_appendChild (asNode parent) (asNode el)
            ()
        | Error _ -> ()
    | ShowWhen (sigB, tag, parts) ->
        let slot : MountSlot = { Mounted = false; El = None }
        effectBool sigB (fun show ->
            if show && not slot.Mounted then
                match Document_createElement document tag with
                | Ok el ->
                    let mutable i = 0
                    while i < parts.Length do
                        applyPart el parts.[i]
                        i <- i + 1
                    let _ = Node_appendChild (asNode parent) (asNode el)
                    slot.El <- Some el
                    slot.Mounted <- true
                | Error _ -> ()
            elif not show && slot.Mounted then
                match slot.El with
                | Some el ->
                    let _ = Node_removeChild (asNode parent) (asNode el)
                    slot.El <- None
                    slot.Mounted <- false
                | None -> ())

let mountById (id: string) (rootPart: Part) : bool =
    match Document_getElementById document id with
    | Some hostEl ->
        applyPart hostEl rootPart
        true
    | None -> false
'@
                $appClef = @'
module App

open Dom
open Reactive
open View

let gradeZero nextCount (cur: int) (step: int) : int = cur + step

let gradeZero isEven (n: int) : bool = (n % 2) = 0

let gradeZero formatCount (n: int) : string = String.concat2 "Count: " (Format.int n)

let mountCounter (rootId: string) : bool =
    let count = createIntSignal 0
    let evenSig = createBoolSignal true
    effectInt count (fun n -> setBoolSignal evenSig (isEven n))

    let root =
        Child ("div", [|
            ReactiveClass (evenSig, "counter even", "counter odd")
            Child ("span", [|
                ClassName "count-label"
                ReactiveIntText (count, formatCount)
            |])
            ShowWhen (evenSig, "span", [|
                ClassName "badge"
                StaticText "EVEN"
            |])
            Child ("button", [|
                ClassName "inc-btn"
                Attr ("data-role", "increment")
                OnClick (fun _ev -> setIntSignal count (nextCount (getIntSignal count) 1))
                StaticText "+"
            |])
            Child ("button", [|
                ClassName "reset-btn"
                OnClick (fun _ev -> setIntSignal count 0)
                StaticText "Reset"
            |])
        |])
    mountById rootId root

let tryBadElement () : Result<JsRef<Element>, JsValue> =
    Document_createElement document "123 invalid!"
'@
                $appFidproj = @'
[package]
name = "RanvierDomApp"
version = "0.1.0"

[build]
sources = ["Dom.clef", "Reactive.clef", "View.clef", "App.clef"]
output_kind = "library"
'@
                [System.IO.File]::WriteAllText((Join-Path $appDir 'Reactive.clef'), $reactiveClef, [System.Text.UTF8Encoding]::new($false))
                [System.IO.File]::WriteAllText((Join-Path $appDir 'View.clef'), $viewClef, [System.Text.UTF8Encoding]::new($false))
                [System.IO.File]::WriteAllText((Join-Path $appDir 'App.clef'), $appClef, [System.Text.UTF8Encoding]::new($false))
                [System.IO.File]::WriteAllText((Join-Path $appDir 'App.fidproj'), $appFidproj, [System.Text.UTF8Encoding]::new($false))

                $appMjsPath = Join-Path $appDir 'app.mjs'
                $appCompileOut = (& $ClefExe compile (Join-Path $appDir 'App.fidproj') --target jsir -o $appMjsPath 2>&1) | Out-String
                if ($LASTEXITCODE -ne 0 -or -not (Test-Path $appMjsPath)) {
                    Fail "DOM_02_RanvierReactiveDomComponentE2E" "JSIR compile failed (rc=$LASTEXITCODE): $($appCompileOut.Trim())"
                } else {
                    $appJsSrc = [System.IO.File]::ReadAllText($appMjsPath)
                    $userStart = $appJsSrc.IndexOf("export function createIntSignal")
                    $userCode = if ($userStart -ge 0) { $appJsSrc.Substring($userStart) } else { $appJsSrc }
                    $confinementOk = (-not ($userCode -match '\bnull\b')) -and (-not ($userCode -match '\bundefined\b'))

                    $bridgeUrl = "file:///" + ($bridgeJsPath -replace '\\', '/')
                    $helpersUrl = "file:///" + ($helpersJsPath -replace '\\', '/')
                    $appUrl = "file:///" + ($appMjsPath -replace '\\', '/')

                    $nodeDomScript = @"
import { installHostBridge } from '$bridgeUrl';
import { asNode, textAsNode } from '$helpersUrl';

// Minimal standards-faithful W3C DOM host (Node / Element / Text / Document / Event)
class DomText {
  constructor(data) { this.nodeType = 3; this.data = String(data); this.parentNode = null; }
  toHtml() { return this.data; }
}
class DomElement {
  constructor(tag) {
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.className = '';
    this.attrs = new Map();
    this.children = [];
    this.listeners = new Map();
    this.parentNode = null;
  }
  setAttribute(k, v) {
    if (!/^[a-zA-Z_:][a-zA-Z0-9_.:-]*$/.test(k)) throw new Error('InvalidCharacterError: bad attr ' + k);
    this.attrs.set(k, String(v));
  }
  removeAttribute(k) { this.attrs.delete(k); }
  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) { this.children.splice(idx, 1); child.parentNode = null; }
    return child;
  }
  addEventListener(evType, fn) {
    if (!this.listeners.has(evType)) this.listeners.set(evType, []);
    this.listeners.get(evType).push(fn);
  }
  dispatchClick() {
    const ev = { eventType: 'click', defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    for (const fn of (this.listeners.get('click') || [])) fn(ev);
  }
  queryByClass(cls) {
    if (this.className.split(/\s+/).includes(cls)) return this;
    for (const c of this.children) {
      if (c.nodeType === 1) {
        const hit = c.queryByClass(cls);
        if (hit) return hit;
      }
    }
    return null;
  }
  toHtml() {
    let attrStr = '';
    if (this.className) attrStr += ' class="' + this.className + '"';
    for (const [k, v] of this.attrs.entries()) attrStr += ' ' + k + '="' + v + '"';
    return '<' + this.tagName.toLowerCase() + attrStr + '>' + this.children.map(c => c.toHtml()).join('') + '</' + this.tagName.toLowerCase() + '>';
  }
}

const appRoot = new DomElement('div');
appRoot.setAttribute('id', 'app');
const domEnv = {
  document: {
    createElement(tag) {
      if (!/^[a-zA-Z][a-zA-Z0-9-]*$/.test(tag)) throw new Error('InvalidCharacterError: bad tag ' + tag);
      return new DomElement(tag);
    },
    createTextNode(data) { return new DomText(data); },
    getElementById(id) { return id === 'app' ? appRoot : null; }
  },
  asNode,
  textAsNode
};

installHostBridge(domEnv);

const app = await import('$appUrl');

// 1. Missing mount id returns false (null -> None)
const missingOk = app.mountCounter('does-not-exist') === false;

// 2. Real mount into #app
const mountedOk = app.mountCounter('app') === true;
const html0 = appRoot.toHtml();

// 3. Click '+' once -> Count: 1, class "counter odd", badge unmounted
const incBtn = appRoot.queryByClass('inc-btn');
const resetBtn = appRoot.queryByClass('reset-btn');
incBtn.dispatchClick();
const html1 = appRoot.toHtml();

// 4. Click '+' twice -> Count: 2, class "counter even", badge re-mounted
incBtn.dispatchClick();
const html2 = appRoot.toHtml();

// 5. Click 'Reset' -> Count: 0, class "counter even", badge present
resetBtn.dispatchClick();
const html3 = appRoot.toHtml();

// 6. Tier-1 exception interception: invalid tag name returns Result.Error (never throws)
const badRes = app.tryBadElement();

const ok =
  missingOk &&
  mountedOk &&
  html0.includes('<div class="counter even">') &&
  html0.includes('<span class="count-label">Count: 0</span>') &&
  html0.includes('<span class="badge">EVEN</span>') &&
  html0.includes('data-role="increment"') &&
  html1.includes('<div class="counter odd">') &&
  html1.includes('<span class="count-label">Count: 1</span>') &&
  !html1.includes('EVEN') &&
  html2.includes('<div class="counter even">') &&
  html2.includes('<span class="count-label">Count: 2</span>') &&
  html2.includes('<span class="badge">EVEN</span>') &&
  html3.includes('<span class="count-label">Count: 0</span>') &&
  html3.includes('<span class="badge">EVEN</span>') &&
  badRes.tag === 1 && String(badRes.error).includes('InvalidCharacterError');

if (ok) {
  console.log('RANVIER_FARSCAPE_DOM_OK');
} else {
  console.error('DOM_ASSERT_FAIL', { missingOk, mountedOk, html0, html1, html2, html3, badRes });
  process.exit(1);
}
"@
                    $nodeOut = (& node --input-type=module -e $nodeDomScript 2>&1) | Out-String
                    if ($LASTEXITCODE -eq 0 -and $nodeOut.Contains("RANVIER_FARSCAPE_DOM_OK") -and $confinementOk) {
                        Pass "DOM_02_RanvierReactiveDomComponentE2E"
                    } else {
                        Fail "DOM_02_RanvierReactiveDomComponentE2E" "rc=$LASTEXITCODE confinement=$confinementOk out=$($nodeOut.Trim())"
                    }
                }
            }
        }
    }

    # -------------------------------------------------------------------------
    # DOM_03: Negative Test — CCS8091 ForeignOpForbidden on JsRef / JsValue
    # -------------------------------------------------------------------------
    $negOpSrc = @'
module NegForeignOp
type Element = | Element

let badProp (el: JsRef<Element>) : int =
    el.tagName
'@
    $negOpFile = Join-Path $tmpDir 'neg_foreign_op.clef'
    [System.IO.File]::WriteAllText($negOpFile, $negOpSrc, [System.Text.UTF8Encoding]::new($false))
    $negOpOut = (& $ClefExe compile $negOpFile --target jsir --check-only 2>&1) | Out-String
    if ($LASTEXITCODE -ne 0 -and $negOpOut.Contains("CCS8091")) {
        Pass "DOM_03_ForeignOpForbiddenNegative_CCS8091"
    } else {
        Fail "DOM_03_ForeignOpForbiddenNegative_CCS8091" "expected CCS8091, rc=$LASTEXITCODE out=$($negOpOut.Trim())"
    }

    # -------------------------------------------------------------------------
    # DOM_04: Negative Test — CCS8092 ForeignSubsumptionForbidden (JsRef<Text> -> JsRef<Element>)
    # -------------------------------------------------------------------------
    $negSubSrc = @'
module NegForeignSub
type Element = | Element
type Text = | Text

let takesEl (el: JsRef<Element>) : unit = ()

let badPass (t: JsRef<Text>) : unit =
    takesEl t
'@
    $negSubFile = Join-Path $tmpDir 'neg_foreign_sub.clef'
    [System.IO.File]::WriteAllText($negSubFile, $negSubSrc, [System.Text.UTF8Encoding]::new($false))
    $negSubOut = (& $ClefExe compile $negSubFile --target jsir --check-only 2>&1) | Out-String
    if ($LASTEXITCODE -ne 0 -and $negSubOut.Contains("CCS8092")) {
        Pass "DOM_04_ForeignSubsumptionForbiddenNegative_CCS8092"
    } else {
        Fail "DOM_04_ForeignSubsumptionForbiddenNegative_CCS8092" "expected CCS8092, rc=$LASTEXITCODE out=$($negSubOut.Trim())"
    }

    # -------------------------------------------------------------------------
    # DOM_05: Negative Test — CCS8090 gradeZero touching JsRef<'T> or global document
    # -------------------------------------------------------------------------
    $negGradeSrc = @'
module NegForeignGrade
type Document = | Document

[<JsExtern("dom", "document", Tier = 0)>]
val document : JsRef<Document>

let gradeZero forbiddenDomTouch () : JsRef<Document> = document
'@
    $negGradeFile = Join-Path $tmpDir 'neg_foreign_grade.clef'
    [System.IO.File]::WriteAllText($negGradeFile, $negGradeSrc, [System.Text.UTF8Encoding]::new($false))
    $negGradeOut = (& $ClefExe compile $negGradeFile --target jsir --check-only 2>&1) | Out-String
    if ($LASTEXITCODE -ne 0 -and $negGradeOut.Contains("CCS8090")) {
        Pass "DOM_05_GradeZeroForeignSignatureNegative_CCS8090"
    } else {
        Fail "DOM_05_GradeZeroForeignSignatureNegative_CCS8090" "expected CCS8090, rc=$LASTEXITCODE out=$($negGradeOut.Trim())"
    }

    # -------------------------------------------------------------------------
    # DOM_06: §3.3 Higher-Order Callback Inbound Narrowing (rejects wrong foreign arg)
    # -------------------------------------------------------------------------
    $cbSrc = @'
module CallbackNarrow

[<JsExtern("cb_host", "onTick", Tier = 0)>]
val onTick (cb: int -> unit) : unit

type CounterBox = { mutable Hits: int; mutable Last: int }

let wireCounter () : CounterBox =
    let box : CounterBox = { Hits = 0; Last = 0 }
    onTick (fun n ->
        box.Hits <- box.Hits + 1
        box.Last <- n)
    box
'@
    $cbFile = Join-Path $tmpDir 'cb_narrow.clef'
    $cbMjs = Join-Path $tmpDir 'cb_narrow.mjs'
    [System.IO.File]::WriteAllText($cbFile, $cbSrc, [System.Text.UTF8Encoding]::new($false))
    $cbComp = (& $ClefExe compile $cbFile --target jsir -o $cbMjs 2>&1) | Out-String
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cbMjs)) {
        Fail "DOM_06_CallbackInboundNarrowing_Sec33" "compile failed: $($cbComp.Trim())"
    } else {
        $cbUrl = "file:///" + ($cbMjs -replace '\\', '/')
        $cbNode = @"
let registered = null;
globalThis.__clefHost = { onTick: (cb) => { registered = cb; } };
const m = await import('$cbUrl');
const box = m.wireCounter();
registered(42);
registered("not-an-int");
registered(null);
registered(3.5);
registered(99);
if (box.Hits === 2 && box.Last === 99) console.log('CB_NARROW_OK');
else { console.error('CB_NARROW_FAIL', box); process.exit(1); }
"@
        $cbOut = (& node --input-type=module -e $cbNode 2>&1) | Out-String
        if ($LASTEXITCODE -eq 0 -and $cbOut.Contains("CB_NARROW_OK")) {
            Pass "DOM_06_CallbackInboundNarrowing_Sec33"
        } else {
            Fail "DOM_06_CallbackInboundNarrowing_Sec33" "rc=$LASTEXITCODE out=$($cbOut.Trim())"
        }
    }
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir
}

Write-Host "Farscape DOM E2E: passed=$passed, failed=$failed"
if ($failed -gt 0) { exit 1 }
exit 0
