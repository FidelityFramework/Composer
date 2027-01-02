"""Shared strict oracle for both R2G entry points. Requires only Python 3."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent / "semantic_distillation"


def expect(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def single(items, label):
    expect(len(items), 1, f"{label} count")
    return items[0]


def fields(lines, prefix):
    line = single([s for s in lines if s.startswith(prefix)], prefix)
    return dict(token.split("=", 1) for token in line.split() if "=" in token)


def names(value):
    return [] if value == "-" else value.split(",")


def source_for(name, work):
    source = (ROOT / (name + ".clef")).read_text(encoding="utf-8")
    if not source.startswith("/// @spec-test: rule."):
        raise ValueError("missing traceability pin")
    if name in ("boolean_chain", "boolean_false"):
        depth = 1024 if name == "boolean_chain" else 1025
        prefix = "    prove ("
        start = source.index(prefix) + len(prefix)
        end = source.index("\n", start)
        source = source[:start] + "\n        " + "not (" * depth + "x > 0" + ")" * (depth + 1) + source[end:]
    if name in ("arithmetic_chain", "arithmetic_false"):
        source = source.replace("x + 0 =", "x" + " + 0" * 1025 + " =")
    if name == "linear_chain":
        start = source.index("let id1 ")
        end = source.index("let same ")
        depth = 8192
        chain = [f"let id{i} (x: int) : int = id{i-1} x" for i in range(1, depth + 1)]
        source = source[:start] + "\n".join(chain) + "\n\n" + source[end:].replace("id24 x", f"id{depth} x")
    if name in ("deep", "dag"):
        # Cross the former 1,024-step budget in two ways. The DAG has
        # 2**11 paths but only 11 distinct instantiated wrappers.
        depth = 1025 if name == "deep" else 11
        wrapper = single([s for s in source.splitlines() if s.startswith("let guard1 ")], "wrapper")
        chain = [wrapper.replace("guard1", f"guard{i}").replace("guard0", f"guard{i-1}")
                 for i in range(1, depth + 1)]
        source = source.replace(wrapper, "\n".join(chain)).replace("if guard1 ", f"if guard{depth} ")
    path = work / (name + ".clef")
    path.write_bytes(source.encode("utf-8"))
    if name == "algebra_wide":
        # The second source unit owns both top-level and nested algebras.
        first = Path("algebra_units/First.clef")
        unit = (ROOT / first).read_text(encoding="utf-8")
        if not unit.startswith("/// @spec-test: rule."):
            raise ValueError("missing first unit traceability pin")
        (work / first).parent.mkdir()
        (work / first).write_bytes(unit.encode("utf-8"))
        source = unit + "\n" + source
        path = path.with_suffix(".fidproj")
        path.write_bytes((ROOT / path.name).read_bytes())
    return path, source


def compile_case(compiler, path, work, mode):
    dossier = work / (path.stem + "-" + mode + ".json")
    command = [compiler, "compile", str(path), "--check-only", "--analysis",
               "--jobs", "4" if mode == "merged" else "1", "--shadow-kernel",
               "--diag-format", "json", "--emit-dossier", str(dossier),
               "--cache-dir", str(work / ("cache-" + mode if mode in ("serial", "merged") else "cache"))]
    if mode in ("serial", "merged"):
        command.append("--no-cache")
    proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace")
    lines = proc.stdout.splitlines()
    documents = [line for line in lines if line.lstrip().startswith("{")]
    if len(documents) != 1:
        raise ValueError(f"expected one analysis JSON, exit {proc.returncode}: {proc.stdout[:500]}")
    report = json.loads(documents[0])
    expect(report["schemaVersion"], 1, "schema")
    expect(report["summary"]["proofTables"]["satCount"], 0, "saturation")
    return proc.returncode, report, lines, dossier


def rejection(code, line, column, category, path, rc, report):
    expect(rc, 1, "compiler exit")
    expect(report["ok"], False, "accepted")
    expect(report["summary"]["errors"], 1, "errors")
    diag = single(report["diagnostics"], "diagnostics")
    actual = (diag["code"], diag["category"], diag["severity"], diag["line"], diag["col"])
    expect(actual, (code, category, "error", int(line), int(column)), "rejection")
    expect(Path(diag["file"].replace("\\", "/")).name, path.name, "diagnostic filename")
    expect(diag["snippet"].strip(), path.read_text(encoding="utf-8").splitlines()[int(line)-1].strip(),
           "diagnostic source")
    if category in ("ArrayBoundsUnsettled", "SliceBoundsUnsettled"):
        obs = report["summary"]["obligations"]
        expect((obs["pending"], obs["violated"], obs["discharged"]), (1, 0, obs["total"] - 1),
               "only the targeted bounds obligation may remain open")


def positive(case, source, rc, report, lines, dossier, *, kinds=None):
    _, _, owners, claims, algebras = case
    bounds, contracts, decls = names(owners), names(claims), names(algebras)
    # The analysis summary does not name discharged accesses. Pin each
    # source site to its enclosing function and require every one to close.
    actual_owners = []
    owner = None
    for line in source.splitlines():
        definition = re.match(r"let (?:rec )?(\w+) ", line)
        if definition:
            owner = definition.group(1)
        actual_owners.extend([owner] * line.partition("//")[0].count(".["))
    expect(actual_owners, bounds, "access owners")
    expect(re.findall(r"^\s*algebra (\w+) =", source, re.M), decls, "algebra declarations")
    for diag in report["diagnostics"]:
        raise ValueError(f'{diag["code"]} {diag["category"]} at {diag["line"]}:{diag["col"]}')
    expect((rc, report["ok"], report["summary"]["errors"]), (0, True, 0), "acceptance")
    summary = report["summary"]
    obs, cts = summary["obligations"], summary["contracts"]
    powers = {"power_rounded": 3, "power_exact": 5}.get(case[0], 0)
    divisors = {"actual_ops_safe": 2, "stride_admissible": 2}.get(case[0], 0)
    ops = {"actual_ops_safe": 3, "check_projection": 1, "shift_signed": 3}.get(case[0], powers + divisors)
    # Some paired expressions introduce implicit obligations, e.g. a
    # list-cons match reads elements without spelling an index in source.
    prelude = kinds is not None and (case[0] == "array_exists" or (case[0] == "array_forall" and "Array.forall" in source))
    total = len(bounds) + ops if kinds is None else sum(kinds.values())
    # Count typed generic witnesses, including comparison-constrained bodies.
    # Specializing forall adds three more checks.
    collection_checks = 138 if case[0] == "array_forall" else 135
    contract_count = len(contracts) + (collection_checks if prelude else 0)
    expect(obs, dict(total=total, discharged=total, pending=0, violated=0), "obligations")
    expect((cts["total"], cts["proved"]), (contract_count, contract_count), "contracts")
    for key in ("refuted", "unsettled", "unknown", "vacuous", "falsifiable"):
        expect(cts[key], 0, key)
    sat = report["saturation"]
    expect((sat["stop"], sat["incompleteStops"]["total"]), ("closure", 0), "proof closure")
    telemetry = sat["kernelTelemetry"]
    expect(telemetry["form"]["units"], 2 if case[0] == "algebra_wide" or prelude else 1, "source units")
    if kinds is None:
        expect(telemetry["obligationsByKind"]["ArrBounds"], len(bounds), "bounds obligations")
    else:
        actual = {k: v for k, v in telemetry["obligationsByKind"].items() if v}
        expect(actual, dict(kinds), "paired obligations")
    families = telemetry["certsByFamily"]
    quantified = len(re.findall(r"^\s*prove\s+\(for\s+", source, re.M))
    if kinds is None:
        if powers:
            expect(telemetry["obligationsByKind"]["RealRange"], powers, "power obligations")
        if divisors:
            expect(telemetry["obligationsByKind"]["DivNonZero"], divisors, "divisor obligations")
        expect(families["7"], len(bounds) + quantified + powers + divisors, "sequence certificates")
    elif prelude:
        expect(families["7"], 111 if case[0] == "array_forall" else 106, "collection sequence certificates")
    elif families["7"] < len(bounds) + quantified:
        raise ValueError("missing sequence certificates for paired accesses or quantifiers")
    if case[0] == "flagship":
        expect(families["4"], 1, "return equality certificate")
    expect(families["12"], len(decls), "algebra certificates")
    measure_decls = len(re.findall(r"^(?:dimension|measure) ", source, re.M))
    if measure_decls:
        expect(families["8"], measure_decls, "measure declarations")
    needs = total + contract_count + len(decls) + measure_decls
    shadow = fields(lines, "shadow-kernel: OK ")
    for key in ("needs", "certs", "checked", "bound"):
        expect(int(shadow[key]), needs, key)
    for key in ("diffs", "stops"):
        expect(int(shadow[key]), 0, key)
    live = fields(lines, "shadow-kernel: live-families=")
    expect((int(live["settledObs"]), int(live["settledCts"])), (total, contract_count), "settled")
    for key in ("uncoveredObs", "uncoveredCts", "uncoveredDecls", "rejectedCerts", "emittedDiffs"):
        expect(int(live[key]), 0, key)
    if measure_decls:
        expect(int(fields(lines, "form-kernel: YES ")["decl"]), measure_decls, "Form measures")
    if powers:
        # Form records power as an unsupported operation. The shadow
        # checker above must replay every range and contract certificate.
        form = fields(lines, "form-kernel: NO ")
        expect((form["verdict"], form["reason"], form["diffs"], form["pend"]),
               ("NotYet", "OtherOperations", "0", "0"), "Form power coverage")
    else:
        form = fields(lines, "form-kernel: YES ")
        expect((form["verdict"], form["reason"], form["diffs"], form["pend"]), ("Yes", "OK", "0", "0"), "Form")
    if decls:
        expect(live["live-families"], f"[12:{len(decls)}]", "live algebra certificates")
        for key in ("needs", "discharged", "formPrem", "decl"):
            expect(int(form[key]), len(decls), "Form " + key)
    proof = json.loads(dossier.read_text(encoding="utf-8"))
    expect(proof["emergencySkipProofs"], False, "proof bypass")
    expect(proof["truncation"]["truncated"], False, "dossier truncation")
    expect(proof["admissionVerdict"], "admitted", "dossier admission")
    checks = proof["checks"]
    expect(len(checks), contract_count, "dossier check count")
    local = [c for c in checks if not prelude or c["function"] in ("inlineCase", "helperCase", "extract")]
    expect(Counter(f'{c["function"]}.{c["kind"]}' for c in local), Counter(contracts), "contract sites")
    for check in checks:
        expect(check["status"], "discharged", "contract " + str(check["site"]))
    return sorted((c["function"], c["kind"], c["site"], c["predSite"], c["tier"]) for c in checks)


def check_access_sites(compiler, path, source, work):
    # A duplicate proof elsewhere must not hide an ignored site. Corrupt
    # one endpoint at a time, preserving the slice result type when needed.
    for number, access in enumerate(re.finditer(r"\.\[([^\]]+)\]", source)):
        probe = work / f"access-{number}"
        probe.mkdir()
        target = probe / path.name
        bad = ".[-1..0]" if ".." in access.group(1) else ".[-1]"
        text = source[:access.start()] + bad + source[access.end():]
        target.write_bytes(text.encode("utf-8"))
        line = source.count("\n", 0, access.start()) + 1
        column = access.start() - source.rfind("\n", 0, access.start()) + 3
        rc, report, _, _ = compile_case(compiler, target, probe, "serial")
        rejection("CCS8350", line, column, "ArrayIndexBounds", target, rc, report)


def run_case(compiler, case, work):
    name, outcome, first, second, third = case
    path, source = source_for(name, work)
    rc, report, lines, dossier = compile_case(compiler, path, work, "serial")
    if outcome == "reject":
        # Whole-number shifts have no language-level upper count limit.
        diag = single(report["diagnostics"], name)
        expect((rc, report["ok"], diag["line"], diag["severity"]), (1, False, int(first), "error"), name)
        if diag["code"] not in ("CCS8350", "CCS8482", "CCS8483"):
            raise ValueError(f"unexpected shift diagnostic {diag['code']}")
        return
    if outcome != "ok":
        rejection(outcome, first, second, third, path, rc, report)
        return
    expected = positive(case, source, rc, report, lines, dossier)
    check_access_sites(compiler, path, source, work)
    if name in ("flagship", "actual_opaque_bound", "empty_slice", "symbolic_empty_slice", "max_endpoint"):
        result = compile_case(compiler, path, work, "merged")
        expect(positive(case, source, *result), expected, "four-worker contract replay")
    if name == "matrix":
        # This case contains both array obligations and ordinary cacheable
        # contracts distributed across workers. Demand evidence of actual replay.
        for mode, origin in (("cold", "kernel"), ("warm", "cache"), ("merged", "shard")):
            result = compile_case(compiler, path, work, mode)
            expect(positive(case, source, *result), expected, mode + " contract replay")
            origins = {r.get("origin") for r in result[1]["saturation"]["rounds"]}
            if origin not in origins or (mode == "cold" and "cache" in origins):
                raise ValueError(f"{mode} replay expected {origin}, got {origins}")


def paired_source(path, side):
    # Keep the pair together for review, compile each side in isolation.
    # A rejected helper definition must not mask a valid inline control.
    source = path.read_text(encoding="utf-8")
    if not source.startswith("/// @spec-test: rule."):
        raise ValueError(f"{path.name}: missing traceability pin")
    common, cases = source.split("let inlineCase ")
    inline, rest = cases.split("\n\n// Extracted\n")
    helper, main = rest.split("\n\nlet main ")
    expect(helper.count("let helperCase "), 1, "extracted consumer")
    body = "let inlineCase " + inline if side == "inline" else helper
    return common + body + "\n\nlet main " + main


def manifest(paired):
    with (ROOT / "cases.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            is_pair = row[0].startswith("pair/")
            expect(len(row), 6 if is_pair else 5, "manifest row width")
            if is_pair == paired:
                row[0] = row[0][5:] if is_pair else row[0]
                yield row


def paired_cases(compiler):
    directory = ROOT.with_name("semantic_distillation_axis2")
    # Positive rows pin access owners, local contracts and obligation kinds.
    # Negative rows pin code, line, column and category in the isolated source.
    rows = list(manifest(True))
    files = sorted(directory.glob("*.clef"))
    if not files:
        raise ValueError("empty paired fixture inventory")
    expect(sorted((r[0], r[1]) for r in rows),
           [(p.stem, s) for p in files for s in ("helper", "inline")], "paired inventory")
    failed = set()
    passed = Counter()
    for name, side, outcome, first, second, third in rows:
        try:
            expect(outcome == "ok", not name.startswith("reject_"), "pair polarity")
            with tempfile.TemporaryDirectory(prefix="clef-axis2-") as directory_name:
                work = Path(directory_name)
                source = paired_source(directory / (name + ".clef"), side)
                path = work / (name + "_" + side + ".clef")
                path.write_bytes(source.encode("utf-8"))
                result = compile_case(compiler, path, work, "serial")
                if outcome != "ok":
                    rejection(outcome, first, second, third, path, *result[:2])
                else:
                    case = (name, "ok", first, second, "-")
                    kinds = Counter()
                    for item in names(third):
                        kind, _, count = item.partition("*")
                        kinds[kind] += int(count or "1")
                    positive(case, source, *result, kinds=kinds)
                    check_access_sites(compiler, path, source, work)
            print("PASS", name, side)
            passed[side] += 1
        except (ValueError, KeyError, IndexError, TypeError, OSError) as error:
            print("FAIL", name, side, error)
            failed.add(name)
    print(f"{len(files) - len(failed)}/{len(files)} pairs passed "
          f"({passed['inline']} inline, {passed['helper']} helper)")
    return int(bool(failed))


def postwrite_controls(compiler):
    # @spec-test: rule.mutable-storage.reads-same-value@0040
    alias = "let r = { V = 1 }\nlet s = r\n"
    update = alias + "prove (s.V = 1)\nr.V <- s.V + 1"
    scalar = "let mutable x = 1\nx <- x + 1"
    separate = "let r = { V = 1 }\nlet s = { V = 2 }\nr.V <- 3"
    index = "require (0 <= i && i < a.Length)\n"
    cases = [
        ("stale", "()", update, "s.V = 1", "CCS8483"),
        ("fresh", "()", update, "s.V = 2", "CCS8483"),
        ("untracked", "()", alias + "r.V <- s.V + 1", "r.V = s.V + 1", "CCS8483"),
        ("same", "()", update, "r.V = s.V", ""),
        ("self_field", "()", "let r = { V = 1 }\nr.V <- r.V + 1", "r.V = 2", ""),
        ("parameter", "(k: int)", "require (k < 100)\nlet r = { V = 1 }\nr.V <- k + 1", "r.V = k + 1", ""),
        ("immutable_field", "(s: Source)", "require (s.W < 100)\nlet r = { V = 1 }\nr.V <- s.W + 1", "r.V = s.W + 1", ""),
        ("index_alias", "(a: int array) (i: int) (j: int)",
         index + "require (0 <= j && j < a.Length)\nrequire (a.[j] < 100)\na.[i] <- a.[j] + 1", "a.[i] = a.[j] + 1", "CCS8483"),
        ("index_scalar", "(a: int array) (i: int) (k: int)", index + "require (k < 100)\na.[i] <- k + 1", "a.[i] = k + 1", ""),
        ("self_cell", "()", scalar, "x = 2", ""),
        ("self_equation", "()", scalar, "x = x + 1", "CCS8482"),
        ("alias_literal", "()", alias + "r.V <- 3", "s.V = 1", "CCS8483"),
        ("distinct", "()", separate, "s.V = 2", "CCS8483"),
        ("distinct_false", "()", separate, "s.V = 3", "CCS8483"),
        ("copy", "()", "let r = { V = 1 }\nlet s = { r }\nr.V <- 3", "s.V = 3", "CCS8483"),
        ("reference_reverse", "()", "let mutable x = 1\nlet p = &x\np <- 1\nx <- p + 1", "p = 1", "CCS8483"),
        ("field_ref", "()", "let r = { V = 1 }\nlet p = &r.V\np <- 1\nr.V <- p + 1", "p = 1", "CCS8483"),
        ("array_through_alias", "(a: int array) (i: int)", index + "require (a.[i] < 100)\nlet s = a\na.[i] <- s.[i] + 1", "a.[i] = s.[i] + 1", "CCS8483"),
        ("cell_join", "(c: bool)", "let mutable x = 1\nlet p = &x\np <- 1\nif c then x <- p + 1", "p = 1", "CCS8483"),
        ("field_join", "(c: bool)", "let r = { V = 1 }\nlet p = &r.V\np <- 1\nif c then r.V <- p + 1", "p = 1", "CCS8483"),
        ("index_direct", "(a: int array)", "require (a.Length > 0)\nlet p = &a.[0]\np <- 1\na.[0] <- p + 1", "p = 1", "CCS8483"),
        ("index_ref", "(a: int array)", "require (a.Length > 0)\nlet p = &a.[0]\np <- 1\nif a.Length > 0 then a.[0] <- p + 1", "p = 1", "CCS8483"),
        ("mask", "(k: int)", "require (k >= 0)\nlet mutable x = 1\nx <- x &&& k", "x <= k", ""),
        ("remainder", "(k: int) (n: int)", "require (k > 0 && n >= 0)\nlet mutable x = n % k", "x < k", ""),
        ("copy_read", "()", "let r = { V = 1 }\nlet s = { r }", "s.V = 1", ""),
        ("side_effect", "()", "let mutable x = 1\nlet mutable y = 0\ny <- x + (x <- 2; x)", "y = x + x", "CCS8483"),
        ("reference_fresh", "()", "let mutable x = 1\nlet p = &x\np <- x + 1", "x = 2", "CCS8483"),
        ("reference_equation", "()", "let mutable x = 1\nlet p = &x\np <- x + 1", "p = x + 1", "CCS8483"),
        ("reference_value", "()", "let mutable x = 1\nlet p = &x\np <- x + 1", "p = 2", ""),
        ("nested_write", "()", "let mutable x = 1\nlet mutable y = 0\ny <-\n    x <- 2\n    x + 1", "y = x + 2", "CCS8483"),
        ("copy_update", "()", "let r = { V = 1 }\nlet s = { r with V = 2 }", "s.V = 2", ""),
        ("reference", "()", "let mutable x = 1\nlet p = &x\np <- x + 1", "x = 1", "CCS8483"),
    ]
    with tempfile.TemporaryDirectory(prefix="clef-postwrite-") as directory:
        work = Path(directory)
        for name, args, body, claim, code in cases:
            path = work / (name + ".clef")
            prefix = ("module Fixture\n\ntype Cell = { mutable V: int }\ntype Source = { W: int }\n\n"
                      f"let verifyCase {args} : int =\n    " + body.replace("\n", "\n    ") + "\n")
            path.write_text(prefix + f"    prove ({claim})\n    0\n\nlet main () : int = 0\n", encoding="utf-8")
            rc, report, _, _ = compile_case(compiler, path, work, "serial")
            errors = [(d["code"], d["line"]) for d in report["diagnostics"]]
            expect((rc, report["ok"], errors),
                   (1, False, [(code, prefix.count("\n") + 1)]) if code else (0, True, []), name)
    print(f"PASS post-write controls ({len(cases)}/{len(cases)})")


def reference_controls(compiler):
    # @spec-test: rule.mutable-storage.reads-same-value@0040, rule.index.required@0062
    field = "(r: Cell) (p: byref<int>)"
    array = "(a: int array) (p: byref<int>)"
    caller = "\nlet caller () : int =\n    let r = { V = 1 }\n    update r &r.V\n"
    cases = [
        ("field_to_ref", field, "require (r.V < 100)\np <- r.V + 1", "p = r.V + 1"),
        ("ref_to_field", field, "require (p < 100)\nr.V <- p + 1", "r.V = p + 1"),
        ("element_to_ref", array, "require (a.Length > 0 && a.[0] < 100)\np <- a.[0] + 1", "p = a.[0] + 1"),
        ("ref_to_element", array, "require (a.Length > 0 && p < 100)\na.[0] <- p + 1", "a.[0] = p + 1"),
        ("ref_to_ref", "(p: byref<int>) (q: byref<int>)", "require (q < 100)\np <- q + 1", "p = q + 1"),
        ("ref_to_inref", "(p: byref<int>) (q: inref<int>)", "require (q = 1)\np <- 2", "q = 1"),
        ("outref_field", "(r: Cell) (p: outref<int>)", "require (r.V = 1)\np <- 2", "r.V = 1"),
        ("inref_field", "(r: Cell) (p: inref<int>)", "require (p = 1)\nr.V <- 2", "p = 1"),
        ("field_stale", field, "require (r.V = 1)\np <- 2", "r.V = 1"),
        ("element_stale", array, "require (a.Length > 0 && a.[0] = 1)\np <- 2", "a.[0] = 1"),
        ("ref_stale", array, "require (a.Length > 0 && p = 1)\na.[0] <- 2", "p = 1"),
        ("branch_ref", field, "require (r.V = 1)\nif p > 0 then p <- 2", "r.V = 1"),
        ("branch_field", field, "require (p = 1)\nif r.V > 0 then r.V <- 2", "p = 1"),
        ("outref_element", "(a: int array) (p: outref<int>)", "require (a.Length > 0 && a.[0] = 1)\np <- 2", "a.[0] = 1"),
        ("ref_self_ok", "(p: byref<int>)", "require (p = 1)\np <- p + 1", "p = 2"),
        ("ref_snapshot_ok", "(p: byref<int>) (k: int)", "require (k = 7)\np <- 1", "k = 7"),
        ("ref_independent_length_ok", array, "require (a.Length > 0)\np <- 1", "a.Length > 0"),
        ("ref_to_local", field, "let q = &r.V\nq <- 1\np <- 2", "q = 1"),
        ("ref_two_terms", "(p: byref<int>) (q: byref<int>) (k: int)", "require (0 <= q && q < 10 && 0 <= k && k < 10)\np <- q + k", "p = q + k"),
        ("inref_branch", "(r: Cell) (p: inref<int>)", "require (p = 1)\nif r.V > 0 then r.V <- 2", "p = 1"),
        ("scalar_ref_ok", "(p: byref<int>) (k: int)", "require (k < 100)\np <- k + 1", "p = k + 1"),
        ("index_ok", "(a: int array) (i: int)", "require (0 <= i && i < a.Length)\na.[i] <- 1", "a.[i] = 1"),
        ("other_ref_ok", array + " (i: int)", "require (0 <= i && i < a.Length)\na.[i] <- 1", "a.[i] = 1"),
    ]
    programs = [(name, args, body + "\nprove (" + claim + ")\n0") for name, args, body, claim in cases]
    for label, args, setup, idx in [
        ("local", "()", "let a = mutable [0; 0]\nlet p = &a.[0]", "p"),
        ("parameter", array, "", "p"),
        ("inref", "(a: int array) (p: inref<int>)", "", "p"),
        ("nested", "(a: int array)", "require (a.Length > 0)", "a.[0]"),
        ("offset", array, "require (p >= 0 && p < 100)", "p + 0"),
    ]:
        guard = f"if 0 <= {idx} && {idx} < a.Length then"
        for value in (0, 1):
            body = (setup + "\n" if setup else "") + (
                f"{guard}\n    a.[{idx}] <- 1\n    {guard}\n        prove (a.[{idx}] = {value})\n"
                "        0\n    else 0\nelse 0")
            programs.append((f"index_{label}_{value}", args, body))
    with tempfile.TemporaryDirectory(prefix="clef-reference-") as directory:
        work = Path(directory)
        for name, args, body in programs:
            source = ("module Fixture\n\ntype Cell = { mutable V: int }\n\n"
                      f"let update {args} : int =\n    " + body.replace("\n", "\n    ") + "\n")
            if name == "field_to_ref":
                source += caller
            path = work / (name + ".clef")
            path.write_text(source + "\nlet main () : int = 0\n", encoding="utf-8")
            rc, report, _, _ = compile_case(compiler, path, work, "serial")
            errors = [(d["code"], d["line"]) for d in report["diagnostics"]]
            line = source[:source.index("prove (")].count("\n") + 1
            expected = (0, True, []) if name.endswith("_ok") else (1, False, [("CCS8483", line)])
            expect((rc, report["ok"], errors), expected, name)
    print(f"PASS reference controls ({len(programs)}/{len(programs)})")


def witness_controls(compiler):
    with tempfile.TemporaryDirectory(prefix="clef-witness-") as directory:
        work = Path(directory)
        source = ROOT / "replay" / "IntegerOperators.clef"
        dump = work / "operators.form"
        result = subprocess.run([compiler, "compile", str(source), "--check-only", "--no-cache",
                                 "--verify-form", "--verify-freeze", "--dump-form", "-o", str(dump)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
        expect(result.returncode, 0, "freeze integer operators")
        ops = re.findall(r" TPrimAs ty=\d+ num=(\d+) ", dump.read_text(encoding="utf-8"))
        expect(ops, ["1", "169"], "integer addition and integer-exponent power marks")
        print("PASS frozen integer operator identity")
        for name, verdict, guards, proved in (("bounded", "Yes", 0, 2),
                                              ("unbounded", "NotYet", 2, 0),
                                              ("unsupported", "NotYet", 2, 0)):
            path = ROOT.parent / "form_real_enclosures" / (name + ".clef")
            rc, report, lines, _ = compile_case(compiler, path, work, "serial")
            expect((rc, report["ok"], report["diagnostics"]), (0, True, []), name)
            form = fields(lines, "form-kernel: ")
            expect((form["verdict"], int(form["nbang"]), int(form["formPrem"]), int(form["diffs"])),
                   (verdict, guards, proved, 0), name)
        for name, total, pending, col in (("positive", 9, 0, 0), ("reject_eq", 1, 1, 5),
                                          ("reject_head", 5, 3, 5), ("reject_order", 2, 1, 14),
                                          ("reject_store", 1, 1, 5)):
            path = ROOT.parent / "generic_index_witness" / (name + ".clef")
            rc, report, lines, _ = compile_case(compiler, path, work, "serial")
            expect(report["summary"]["obligations"],
                   dict(total=total, discharged=total - pending, pending=pending, violated=0), name)
            if pending:
                diag = single(report["diagnostics"], name)
                expect((rc, report["ok"], diag["code"], diag["category"], diag["line"], diag["col"]),
                       (1, False, "CCS8483", "ArrayBoundsUnsettled", 6, col), name)
            else:
                checks = report["summary"]["contracts"]
                count = report["saturation"]["kernelTelemetry"]["obligationsByKind"]["ArrBounds"]
                expect((rc, report["ok"], count, checks["total"], checks["proved"]), (0, True, 7, 8, 8), name)
    print("PASS real enclosures and generic index witnesses (8/8)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--paired-only", action="store_true")
    args = parser.parse_args()
    compiler = args.compiler
    postwrite_controls(compiler)
    reference_controls(compiler)
    witness_controls(compiler)
    if args.paired_only:
        return paired_cases(compiler)
    # Positive rows pin ordered bounds owners, contract sites and declarations.
    # Negatives pin one diagnostic's code, position and category.
    cases = list(manifest(False))
    fixtures = [p.stem for p in ROOT.glob("*.clef") if p.is_file() and p.name != "Replay.clef"]
    expect(sorted(row[0] for row in cases), sorted(fixtures), "fixture inventory")
    failures = []
    for case in cases:
        name = case[0]
        try:
            with tempfile.TemporaryDirectory(prefix="clef-r2g-") as directory:
                run_case(compiler, case, Path(directory))
            print("PASS", name)
        except (ValueError, KeyError, IndexError, TypeError, OSError) as error:
            failures.append(name)
            print("FAIL", name, error)
    print(f"{len(cases) - len(failures)}/{len(cases)} passed")
    paired_exit = paired_cases(compiler)
    return int(bool(failures) or paired_exit)


if __name__ == "__main__":
    raise SystemExit(main())
