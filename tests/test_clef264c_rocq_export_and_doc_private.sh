#!/usr/bin/env bash
set -euo pipefail

CLEF_BIN="${CLEF_BIN:-/home/hhh/repos/Composer/.artifacts/clef-264c2-s1}"
ROCQ_BIN="${ROCQ_BIN:-/usr/bin/rocq}"
WORK="$(mktemp -d "${TMPDIR:-/home/hhh/repos/Composer/artifacts/scratch}/clef264c-test.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

echo "=== Clef #264c Tier 2 -> Tier 4 Rocq export & doc --include-private suite (CLEF_BIN=$CLEF_BIN) ==="

check_rocq_zero_axioms() {
    local vfile="$1"
    local label="$2"
    local min_thms="${3:-1}"
    test -s "$vfile" || { echo "FAIL [$label]: missing or empty $vfile"; exit 1; }
    if grep -Eq '^\s*(Axiom|Admitted|Parameter)\b' "$vfile"; then
        echo "FAIL [$label]: forbidden Axiom/Admitted/Parameter declaration in $vfile"
        grep -En '^\s*(Axiom|Admitted|Parameter)\b' "$vfile"
        exit 1
    fi
    local thm_cnt
    thm_cnt=$(grep -Ec '^Theorem ' "$vfile" || true)
    if [ "$thm_cnt" -lt "$min_thms" ]; then
        echo "FAIL [$label]: expected >= $min_thms Theorem(s), got $thm_cnt"
        tail -n 10 "$vfile"
        exit 1
    fi
    local vdir vbase
    vdir="$(dirname "$vfile")"
    vbase="$(basename "$vfile" .v)"
    (cd "$vdir" && "$ROCQ_BIN" compile "${vbase}.v")
    # Verify Print Assumptions returns "Closed under the global context" for EVERY emitted Theorem!
    local checkv="$vdir/Check_${vbase}.v"
    {
        echo "Require Import ${vbase}."
        grep -E '^Theorem ' "$vfile" | awk '{print "Print Assumptions " $2 "."}'
    } > "$checkv"
    local out
    out="$(cd "$vdir" && "$ROCQ_BIN" compile -Q . "" "Check_${vbase}.v" 2>&1)"
    local closed_cnt
    closed_cnt=$(printf '%s\n' "$out" | grep -Fc 'Closed under the global context' || true)
    if [ "$closed_cnt" -ne "$thm_cnt" ]; then
        echo "FAIL [$label]: Print Assumptions closed_cnt=$closed_cnt != thm_cnt=$thm_cnt"
        printf '%s\n' "$out" | head -n 40
        exit 1
    fi
    echo "  [PASS] $label: rocq compile OK, $thm_cnt/$thm_cnt Theorem(s) Closed under the global context (0 axioms)"
}

# 1. Synthetic positive: constants, enums, tag-only DUs, nextGeneration, derTlvEnd, DeclProve, INT64_MIN, reserved words (`andb`/`orb`/`negb`), sanitized collision skipped cleanly
cat << 'CLEF' > "$WORK/SynthBridge.clef"
module SynthBridge

let literal GEN_MASK = 1048575
let literal STATE_ACTIVE = 1
let literal STATE_RETIRED = 2
let literal NEG_SENTINEL = -42

type Mode =
    | ModeInit = 0
    | ModeReady = 1
    | ModeDone = 2

type Phase =
    | PhaseOpen
    | PhaseClosed

let nextGeneration (gen: int) (maxGen: int) : int =
    require (1 <= gen && 1 <= maxGen && maxGen <= GEN_MASK)
    ensure fun ng ->
        (gen < maxGen || ng = maxGen) &&
        (gen >= maxGen || (ng = gen + 1 && ng <= maxGen))
    if gen >= maxGen then maxGen
    else gen + 1

let derTlvEnd (pos: int) (valStart: int) (valLen: int) (lim: int) : int =
    require (0 <= pos && pos < valStart && valStart <= 1048576 && 0 <= valLen && valLen <= 1048576 && lim <= 1048576 && valStart + valLen <= lim)
    ensure fun endOff -> endOff = valStart + valLen && pos < endOff && valStart <= endOff && endOff <= lim
    let endOff = valStart + valLen
    prove (endOff = valStart + valLen)
    endOff

let minI64Const (x: int) : int =
    require (x = -9223372036854775808)
    ensure fun r -> r < 0 && r = -9223372036854775808
    x

let reservedParamNames (andb: int) (orb: int) (negb: int) : int =
    require (andb >= 0 && orb >= 0 && negb >= 0 && andb <= 100 && orb <= 100 && negb <= 100)
    ensure fun r -> r >= 0 && r <= 300
    if andb > 0 && orb > 0 then andb + orb + negb
    else andb + orb

// Sanitized-name collision (`pos` -> `clef_pos` vs `clef_pos`): must be skipped cleanly, never emitting variable capture!
let collidingLocal (pos: int) : int =
    require (pos >= 0 && pos <= 100)
    ensure fun r -> r = pos
    let clef_pos = pos + 1
    pos

// Non-LIA function (bitwise): must be skipped cleanly with 0 axioms emitted
let nonLiaMask (x: int) : int =
    require (0 <= x && x <= 255)
    ensure fun r -> 0 <= r && r <= 255
    x &&& 255

prove tlv_additive_monotonic (a: int) (b: int) =
    require (0 <= a && a <= 1000 && 1 <= b && b <= 1000)
    let s = a + b
    ensure (a < s && s <= 2000)

let main (_argv: string array) : int = 0
CLEF

"$CLEF_BIN" compile "$WORK/SynthBridge.clef" --check-only --no-cache --emit-rocq "$WORK/SynthBridge.v"
check_rocq_zero_axioms "$WORK/SynthBridge.v" "P1 Synthetic Tier2->Tier4 Bridge" 5
# Confirm collidingLocal and nonLiaMask were skipped (never emitted)
if grep -q 'collidingLocal' "$WORK/SynthBridge.v"; then
    echo "FAIL [P1]: collidingLocal should have been skipped (B2 sanitized collision)"
    exit 1
fi
if grep -q 'nonLiaMask' "$WORK/SynthBridge.v"; then
    echo "FAIL [P1]: nonLiaMask should have been skipped (non-LIA bitwise)"
    exit 1
fi
grep -q '(-9223372036854775808)' "$WORK/SynthBridge.v" || { echo "FAIL [P1]: INT64_MIN literal missing"; exit 1; }
echo "  [PASS] P1b: INT64_MIN exact sign, reserved param hygiene, collidingLocal & nonLiaMask cleanly skipped"

# 2. Negative control: vacuous contract MUST fail-closed and NOT write .v
cat << 'CLEF' > "$WORK/VacuousBad.clef"
module VacuousBad
let badVacuous (x: int) : int =
    require (x > 10 && x < 5)
    ensure fun r -> r = 999
    x
let main (_argv: string array) : int = 0
CLEF

if "$CLEF_BIN" compile "$WORK/VacuousBad.clef" --check-only --no-cache --emit-rocq "$WORK/VacuousBad.v" 2>"$WORK/vac.err"; then
    echo "FAIL [N1]: --emit-rocq unexpectedly succeeded on vacuous contract"
    exit 1
fi
if [ -e "$WORK/VacuousBad.v" ]; then
    echo "FAIL [N1]: --emit-rocq wrote $WORK/VacuousBad.v despite vacuous contract"
    exit 1
fi
echo "  [PASS] N1 (vacuous contract): --emit-rocq refused fail-closed, no .v file emitted"

# 3. Positive control: `clef doc --show-pending --include-private` vs default public-only
cat << 'CLEF' > "$WORK/DocPriv.clef"
module DocPriv : signature
    val pubFn : int array -> int -> int
end =
    let privFn (arr: int array) (i: int) : int =
        arr.[i]

    let pubFn (arr: int array) (i: int) : int =
        privFn arr i + arr.[i]
CLEF

"$CLEF_BIN" doc "$WORK/DocPriv.clef" --show-pending --emit-json "$WORK/doc_pub.json"
"$CLEF_BIN" doc "$WORK/DocPriv.clef" --show-pending --include-private --emit-json "$WORK/doc_all.json"
python3 - "$WORK/doc_pub.json" "$WORK/doc_all.json" << 'PYEOF'
import json, sys
pub = json.load(open(sys.argv[1]))
all_d = json.load(open(sys.argv[2]))
pub_names = {it["name"] for m in pub.get("modules", []) for it in m.get("items", [])}
all_names = {it["name"] for m in all_d.get("modules", []) for it in m.get("items", [])}
assert "pubFn" in pub_names and "privFn" not in pub_names, f"pub_names={pub_names}"
assert "pubFn" in all_names and "privFn" in all_names, f"all_names={all_names}"
print(f"DOC_PRIV_OK pub={sorted(pub_names)} all={sorted(all_names)}")
PYEOF
echo "  [PASS] P2: clef doc --show-pending --include-private exposes private pending items (default stays public-only)"

# 4. Live read-only SafrSSL verification (Policy, Asn1, CAbi, Tls13 Rocq export + Pkix doc --include-private!)
if [ -d /home/hhh/repos/SafrSSL/src ]; then
    echo "=== Live Read-Only SafrSSL Verification ==="
    for pkg in \
        "Policy:/home/hhh/repos/SafrSSL/src/Policy/SafrSSL.Policy.fidproj:1" \
        "Asn1:/home/hhh/repos/SafrSSL/src/Asn1/SafrSSL.Asn1.fidproj:2" \
        "CAbi:/home/hhh/repos/SafrSSL/src/CAbi/SafrSSL.CAbi.fidproj:1" \
        "Tls13:/home/hhh/repos/SafrSSL/src/Tls13/SafrSSL.Tls13.fidproj:1"
    do
        name="${pkg%%:*}"
        rest="${pkg#*:}"
        proj="${rest%%:*}"
        min_t="${rest##*:}"
        "$CLEF_BIN" compile "$proj" --check-only --no-cache --emit-rocq "$WORK/SafrSSL_${name}.v"
        check_rocq_zero_axioms "$WORK/SafrSSL_${name}.v" "SafrSSL.${name} Tier2->Tier4 Rocq" "$min_t"
    done

    # Reconcile 100% of SafrSSL.Pkix pending obligations via clef doc --show-pending --include-private vs dossier!
    "$CLEF_BIN" compile /home/hhh/repos/SafrSSL/src/Pkix/SafrSSL.Pkix.fidproj --check-only --no-cache --emit-dossier "$WORK/pkix_dossier.json"
    "$CLEF_BIN" doc /home/hhh/repos/SafrSSL/src/Pkix/SafrSSL.Pkix.fidproj --show-pending --include-private --emit-json "$WORK/pkix_doc_all.json"
    python3 - "$WORK/pkix_dossier.json" "$WORK/pkix_doc_all.json" << 'PYEOF'
import json, sys
dos = json.load(open(sys.argv[1]))
doc = json.load(open(sys.argv[2]))
dos_pend = dos["summary"]["obligationsPending"]
dos_unattr = dos["summary"]["pendingUnattributed"]
dos_by_owner = sum(x["pendingTotal"] for x in dos["pendingByOwner"])
items = [it for m in doc.get("modules", []) for it in m.get("items", [])]
doc_pend = sum(it.get("projection", {}).get("obligations", {}).get("pending", 0) for it in items)
priv_pend = sum(it.get("projection", {}).get("obligations", {}).get("pending", 0) for it in items if it.get("visibility") != "public")
print(f"SAFRSSL_PKIX_RECONCILE dossier_pend={dos_pend} dossier_owners={dos_by_owner} unattr={dos_unattr} doc_include_private_pend={doc_pend} doc_private_pend={priv_pend} doc_items={len(items)}")
assert dos_unattr == 0 and dos_by_owner == dos_pend, "dossier pendingByOwner mismatch"
assert doc_pend == dos_pend, f"clef doc --include-private pending {doc_pend} != dossier {dos_pend}"
PYEOF
    echo "  [PASS] P3 (SafrSSL.Pkix): 100% pending reconciliation between dossier and clef doc --show-pending --include-private"
fi

echo "=== ALL #264c TESTS PASS ==="
