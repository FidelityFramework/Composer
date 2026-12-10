# ProofKernel & ContractChecker Optimization Waves Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate all eight audited algorithmic bottlenecks in Clef's in-process ProofKernel and ContractChecker (`O(N^2)` E-graph rebuilding, `feDropVar` E-graph wipes, 262K slab-copy snapshots, 32-vertex `O(V·E)` difference closure, 8-var/64-row Fourier-Motzkin, chronological DPLL + 60 eager probes, naive backtracking E-matching, and global-edge theorem caching) across five independently shippable, verified Waves while reducing net pooled RSS by ~680 KB.

**Architecture:** All 14 upgrades execute natively in-process inside `Clef.Compiler.Service.Verification` over flat, cache-line-aligned `StructOfArrays` (`View<int>`) arenas with 4-wide SIMD (`Simd.matchEq4`, `Simd.findEq4`, `Simd.anyNonZero4`, `Bits.ctz`) and zero external solver subprocesses. Every new kernel routine carries direct erased `require`/`ensure`/`decreases` contracts and fails closed on overflow/cap exhaustion; small-query fast paths (`FM <= 4 vars`, `64-bit truth table <= 6 atoms`, `1-hop feCheckRelLe`, `1-pass BCP`) protect small-input latency while unlocking 64-variable LIA, complete multi-atom CDCL(T), $2n$ Octagons, relational E-matching, and self-checking proof witnesses.

**Tech Stack:** Pure self-hosted Clef (`Clef.Compiler.Service`, `Composer`), `Fidelity.PHG` SoA layouts & `Simd.*`/`Bits.*` intrinsics, PowerShell Red-to-Green & Red-Team E2E harnesses, `Composer/build.ps1` 3-stage fixed-point bootstrapper, and `clef-lang-spec/build.ps1` 12 Pure-Clef CI gates + `extraction-drift-gate`.

**Spec:**
- Normative authority: `C:\wk\ClefWorkspace\clef-lang-spec\spec\erasable-contracts.md` (§1–§8)
- Research & audited baseline: [proof_kernel_optimization_research.md](file:///C:/Users/shaya/.gemini/antigravity/brain/72c36127-62e6-45a6-b17d-b6de1856f5b7/proof_kernel_optimization_research.md)
- Engineering standard: `clef-proofkernel-dev` (The Nine Cardinal Sins)

---

## Global Constraints

Every wave and every task inherits these verbatim constraints:
1. **In-process zero-axiom kernel (`spec/erasable-contracts.md` §7.3):** Zero external SAT/SMT solver subprocesses; strict tri-state (`ProofOutcome.Proved`, `ProofOutcome.Refuted`, `ProofOutcome.Unsettled`); `Unsettled` is NEVER promoted to `Proved`; rejected certificates/axioms emit `CCS8488`.
2. **Fail-closed lattice top `⊤` (Cardinal Sin #5):** Every overflow (`PK_SAFE_LIM = 1_000_000_000`, `PK_SAFE_SUM = 1_000_000_000_000_000`), depth cap, budget cap, trail cap, or table capacity overflow transitions conservatively to `Unsettled` / havoc / `sat++`, never silent no-op or `Proved`.
3. **Zero heap churn & columnar SoA (Cardinal Sin #2):** Bundle `View.slice` projections once per compile into `[<Struct; StructLayout(Alignment = AlignmentKind.CacheLine)>]` stores with `View.disjoint` invariants; zero `Array.zeroCreate` inside per-call hot helpers.
4. **Zero `sat > 0` or unexplained latency/RSS regressions (Cardinal Sin #6):** Every Wave Gate verifies `sat: 0` on `clef compile Composer/src/Composer.fidproj --check-only --analysis --no-cache` and records 4 warm runs (avg wall ms + peak WS MB) vs. baseline.
5. **Direct inline contracts & zero magic formatting (Cardinal Sins #7, #8, #9):** Attach `require`/`ensure`/`decreases` directly on runtime kernel functions; never weaken proofs/tests; never rely on operator-order workarounds (pin all 4 comparison orientations `<`/`<=`/`>`/`>=` and equivalent spellings in R2G tests).
6. **Exact compilation order (`clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj`):**
   `KernelCore` → `RelationalProductPhg` → `LiaAndTnum` → [`CutSat` (Wave 3)] → `EGraphAndSimp` → `SatDpll` → [`ProofWitnessChecker` (Wave 5)] → `EnvAndState` → `EvalAndAssume` → `AlgebraAndDivisor` → `QuadSosAndFunext` → `FloatGappa` → `PolyRingAndGroebner` → `EMatchAndAuto` → `TypeInvariants` → `DefinednessAndEnsures` → `HoudiniLoops` → `BoundsModeShift` → `ExprAndPredChecker` → `AnfUnfold` → `IncrementalCache`.
7. **Reversible Stage-0 bootstrap rule:** If any task dogfoods newly added syntax/intrinsics absent from `%LOCALAPPDATA%\Clef\bin\clef.exe`, use a temporary `try/finally` Stage-0 bootstrap restoring source byte-for-byte; never leave degraded workarounds in source.

---

## Review Focus

Five high-hazard failure modes implied by the spec & audit that every reviewer must verify are pinned by executable tests:
1. **Stale SSA E-graph equality leak on aliased/overflow mutation (pinned in Task 3 & Wave 1 Red-Team):** Mutating `r.f` via alias `r2.f` or mutating `a.[i]` when `FeOvfBit.Fld`/`FeOvfBit.Mut`/`FeOvfBit.Idx` is set MUST fall back to `ccResetEg` and reject stale equality `r.f = oldVal` (`CCS8482`/`CCS8483`).
2. **Two's-complement sign-bit (`bit 63`) unsound tightening in `tnum` ↔ interval reduced product (pinned in Task 1):** A negative or sign-unknown `tnum` (`(mask >>> 63) <> 0`, e.g., `x < 0 && (x &&& 1) = 0`) MUST NOT tighten signed `lo` to `>= 0` (must reject `prove (x >= 0)` with `CCS8482`/`CCS8483`).
3. **Silent `ex falso` loss under connected-component theorem-cache slicing AND unsat-core `Refuted` replay bug (pinned in Tasks 4 & 14):** (a) An unreachable branch with a disconnected relational contradiction (`a < b && b < a`) MUST still prove unrelated `x > 0` via upfront `relContradiction` check; (b) caching `Refuted` (`sat`) verdicts MUST NEVER match via an unsat-core subset key when additional hypotheses make the context `unsat`.
4. **Over-minimized online `DPLL(T)` theory conflict clause (pinned in Task 10 & Wave 3 Red-Team):** Dropping a necessary active literal from a learned T-conflict clause causes false `Proved`; multi-atom satisfiable boolean+LIA/EUF combinations MUST remain rejected (`CCS8482`/`CCS8483`) while unsatisfiable 7..16-atom combinations prove cleanly.
5. **Small-input slowdown or `sat > 0` saturation cliff on `Composer.fidproj` (pinned in every Wave Gate):** Tiny queries ($\le 4$-var LIA, $\le 6$-atom Bool, $N \le 16$ E-graphs, 1-hop `feCheckRelLe`) must stay on zero-overhead fast paths, and `EG_CAP`/`EG_TRAIL_CAP`/`REL_MAX` must maintain `sat: 0` on `--check-only --analysis --no-cache` across the full `Composer.fidproj` self-compile.

---

## File Structure & Responsibility Map

| File | Action | Wave(s) | Responsibility |
|---|---|---|---|
| `clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj` | Modify | W3, W5 | Register `CutSat.clef` (after `LiaAndTnum.clef`) and `ProofWitnessChecker.clef` (after `SatDpll.clef`). |
| `clef/src/Clef.Compiler.Service/Verification/ProofKernel/LiaAndTnum.clef` | Modify | W1, W3 | `[<Struct>] TnumVal`, optimal `pkTnumSub`/`pkTnumMul`, sign-safe reduced product, `VarGen` region in `FEnvStore`, FM $\le 4$ fast path + duplicate/subsumption check. |
| `clef/src/Clef.Compiler.Service/Verification/ProofKernel/CutSat.clef` | Create | W3 | Pure-integer `CutSAT` (5–64 vars, divisibility `d \| p`, `%`, `p <> 0`, Cooper/Omega cuts, participating-row core mask). |
| `clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef` | Modify | W1, W2, W4, W5 | 4-way SIMD SwissTable hashcons, CSR parent use-lists, `ClassNext` ring, batched `egUnionDeferred`/`egRebuild` + `Dirty` flush, `EG_TRAIL_CAP = 4096`, `RelEnvStore` CSR/Octagon regions (`REL_MAX = 768`), symbol buckets + Generic Join + semi-naive saturation, Flatt proof-forest LCA. |
| `clef/src/Clef.Compiler.Service/Verification/ProofKernel/SatDpll.clef` | Modify | W3 | Flat-SoA Kissat-style CDCL (`ClauseLit[4096]`, 2WL + blocking literals + 4-byte binary watches, 1-UIP, deterministic EVSIDS + phase saving, 1-pass BCP pre-check, online T-clause injection & resolution trail). |
| `clef/src/Clef.Compiler.Service/Verification/ProofKernel/ProofWitnessChecker.clef` | Create | W5 | Standalone ~500-line zero-axiom linear-time micro-checker for congruence LCA, CutSAT/Farkas cuts, negative-cycle edges, and CDCL resolution witnesses (`--audit-proofs`). |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef` | Modify | W1, W2 | SSA `VarGen` bumps in `feDropVarCore`/`ccHavocFieldNameHash`, unified `CcTrailSoA` replacing `ccPoolPush` slab copies, CSR adjacency + $2n$ Octagon edge insertion & rollback. |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef` | Modify | W2, W3, W4 | Lazy incremental potential difference & $2n$ Octagon query/contradiction engine, hybrid FM≤4 → `CutSAT` dispatch, bidirectional Nelson-Oppen merge queue. |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/AlgebraAndDivisor.clef` | Modify | W5 | Pooled polynomial scratch buffers eliminating per-op `Array.zeroCreate (CC_POLY_MAX * 4)`. |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/FloatGappa.clef` | Modify | W5 | 1st-order affine error forms (`errTerms[4]` + outward-rounded `remAtto`). |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/PolyRingAndGroebner.clef` | Modify | W1, W2, W3, W5 | $O(1)$ linear-equality row hash, connected-component slicing in `ccThmComputeKey`, lazy potential `feHasOctagonNegCycle`, nonlinear `grevlex` Buchberger (Gebauer-Möller), bivariate float Schur complement, `Proved`-only unsat-core theorem keying. |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/EMatchAndAuto.clef` | Modify | W3, W4 | Lazy 64-bit truth-table cube masking (`<= 6` atoms), lazy online `DPLL(T)` driver (`7..64` atoms), general CBQI-filtered triggers (`depth <= 2`), Nelson-Oppen equality dispatch. |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/HoudiniLoops.clef` | Modify | W1 | Monotone fixpoint Houdini (`<= CC_SYNTH_MAX_CANDS` or `12`-round cap retaining surviving fixpoint). |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/ExprAndPredChecker.clef` | Modify | W4 | KBO/size rule classification in `ccTryIndexRwRule` (unrestricted simplifying vs. capped expansive). |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/IncrementalCache.clef` | Modify | W5 | Generational live-function compaction on `Obs`/`Cts` slab high-water mark (replacing full cache wipe). |
| `Composer/src/Main.clef` & `Composer/src/Pipeline.clef` | Modify | W5 | Wire `--audit-proofs` CLI flag into verification pipeline and emit `CCS8488` on witness mismatch. |
| `Composer/tests/test_pk_wave{1..5}_{tN_r2g,redteam}.ps1` | Create | W1–W5 | Locked Red-to-Green suites and adversarial Red-Team suites per wave. |

---

## Baseline Capture (Run Once Before Wave 1)

- [ ] **Baseline Step 0: Record 4-run warm benchmark & zero-sat baseline**

Run:
```powershell
$clef = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
$proj = "C:\wk\ClefWorkspace\Composer\src\Composer.fidproj"
& $clef compile $proj --check-only --analysis --no-cache
for ($i = 1; $i -le 4; $i++) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $clef -ArgumentList "compile",$proj,"--check-only","--analysis" -NoNewWindow -Wait -PassThru
    $sw.Stop()
    Write-Host "Warm run $i : exit=$($p.ExitCode) wall=$($sw.ElapsedMilliseconds)ms"
}
```
Expected: Exit `0`, `| sat: 0` on `--no-cache`. Record baseline avg wall ms and peak WS MB in the wave log.

---

# WAVE 1 — Localized High-ROI Wins & E-Graph Core Indexing

**Wave 1 Outcome:** Zero-alloc `tnum` with sign-safe reduced product, $O(1)$ linear-eq extraction, monotone fixpoint Houdini, $O(1)$ SIMD SwissTable E-graph hashconsing + CSR parent use-lists + batched `egRebuild`, SSA variable generations eliminating `ccResetEg` wipes, and connected-component theorem-cache slicing.

### Task 1: Zero-Alloc `[<Struct>] TnumVal`, Sign-Safe Reduced Product, $O(1)$ Linear-Eq Hash & Fixpoint Houdini (`Opt 8a + 8b-fast + 8d`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/LiaAndTnum.clef:530-765`
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef:1324-1345`
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/PolyRingAndGroebner.clef:851-903`
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/HoudiniLoops.clef:40-46, 506-634`
- Test: `Composer/tests/test_pk_wave1_t1_r2g.ps1`

**Interfaces:**
- Consumes: `FeVarSoA`, `feHasLo`, `feHasHi`, `Bits.ctz`, `Simd.matchEq4`.
- Produces:
  - `[<Struct>] type TnumVal = { Val: int; Mask: int }` in `LiaAndTnum.clef`
  - `pkTnumSub (a: TnumVal) (b: TnumVal) : TnumVal`
  - `pkTnumMul (a: TnumVal) (b: TnumVal) : TnumVal`
  - `pkTnumTightenSignedBounds (t: TnumVal) (hasLo: bool) (lo: int) (hasHi: bool) (hi: int) (outLoHi: int array) : int` (bit 0 = tightened lo, bit 1 = tightened hi; **ONLY** tightens when `(t.Mask >>> 63) = 0`)
  - `pkTnumEvalVal (nid: int) ... : TnumVal` (zero-alloc core; existing `pkTnumEval` delegates to it)
  - `ccLinRowCanonHash (relEnv: RelEnvStore) (rowOff: int) (vc: int) : int` (order-independent hash of `(varH, |coeff|)` pairs)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave1_t1_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t1_tnum_sub_mul_mask`: `(a &&& 15) = a && (b &&& 3) = b => (((a * b) &&& 63) = (a * b))` and `((a * 4) &&& 3) = 0` and `(((x &&& 255) - (x &&& 15)) &&& 15) = 0`.
    2. `t1_tnum_interval_reduced_product`: `0 <= x && x <= 255 && (x &&& 1) = 1 => x >= 1 && x <= 255`; and `(x &&& 15) = x => 0 <= x && x <= 15`.
    3. `t1_houdini_4hop_chain`: loop with 4 interdependent mutable scalar counters (`a, b, c, d`) where candidate chain stabilizes on round 4 (previously dropped all invariants at `CC_SYNTH_MAX_ROUNDS = 3`).
  - Negative tests (`Test-FailClosed`, **Review Focus #2**):
    4. `t1_neg_tnum_signbit63_unsound_guard`: `require (x < 0 && (x &&& 1) = 0)` followed by `prove (x >= 0)` — MUST reject with `CCS8482` or `CCS8483`.
    5. `t1_neg_tnum_unknown_sign_guard`: `require ((x &&& 1) = 0)` (no sign bound!) followed by `prove (x >= 0)` — MUST reject with `CCS8483`.

- [ ] **Step 2: Run R2G test to confirm new positive cases start RED**
  - Run: `& "Composer\tests\test_pk_wave1_t1_r2g.ps1"`
  - Expected: `t1_tnum_sub_mul_mask`, `t1_tnum_interval_reduced_product`, `t1_houdini_4hop_chain` FAIL (unsettled `CCS8483`); negative tests pass.

- [ ] **Step 3: Implement zero-alloc `TnumVal`, CGO 2022 `pkTnumSub`/`pkTnumMul`, sign-safe reduced product, and inline 8-bit `prove` soundness lemmas in `LiaAndTnum.clef`**
  - Implement `pkTnumSub` via CGO 2022 optimal formula (`dv = a.Val - b.Val; alpha = dv + a.Mask; beta = dv - b.Mask; chi = alpha ^^^ beta; sigma = a.Mask ||| b.Mask ||| chi; { Val = dv &&& (~~~sigma); Mask = sigma }`).
  - Implement `pkTnumMul` using `Bits.ctz`-accelerated 64-bit shift-add decomposition (CGO 2022 optimal 33%-faster algorithm) with `decreases` measure.
  - Attach exhaustive 4-bit/8-bit `prove` lemmas verifying `pkTnumSub`, `pkTnumMul`, and `pkTnumTightenSignedBounds` soundness across negative two's-complement values.
  - Eliminate every `Array.zeroCreate 2` inside `pkTnumEvalVal` recursion.

- [ ] **Step 4: Replace $O(\text{LIN\_MAX}^2)$ linear-equality extraction in `PolyRingAndGroebner.clef:851-903` with `ccLinRowCanonHash` + fixed-size 128-slot stack hash bucket**
  - Hash `sum_k (mix(varH_k, abs(coeff_k)))` (XOR/sum commutative so variable order is irrelevant) to match `L <= rhs` with `-L <= -rhs` in $O(1)$ expected probes, verifying exact negation before adding the rule.

- [ ] **Step 5: Upgrade `ccSynthLoopInvariants` in `HoudiniLoops.clef:506-634` to monotone fixpoint**
  - Raise `CC_SYNTH_MAX_ROUNDS` from `3` to `12` (`decreases (12 - round)` with early exit when `not anyDropped`), and retain all surviving candidates whenever fixpoint is reached within 12 rounds (keeping fail-closed drop only if round 12 still drops).

- [ ] **Step 6: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave1_t1_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, and 100% PASS on `test_pk_wave1_t1_r2g.ps1`.

- [ ] **Step 7: Commit Task 1**
  - `git add clef/src/Clef.Compiler.Service/Verification/ Composer/tests/test_pk_wave1_t1_r2g.ps1`
  - `git commit -m "perf(proofkernel): zero-alloc TnumVal reduced product, O(1) lin-eq hash, fixpoint Houdini"`

---

### Task 2: E-Graph 4-Way SIMD SwissTable Hashcons, CSR Parent Use-Lists, Sibling Ring & Batched Rebuilding (`Opt 1`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef:28-810, 1260-1360, 1545-1600`
- Test: `Composer/tests/test_pk_wave1_t2_r2g.ps1`

**Interfaces:**
- Consumes: `RelEnvStore`, `Simd.matchEq4`, `Bits.ctz`, `egTrailWrite`, `egMark`, `egRollback`.
- Produces:
  - Updated `EG_TRAIL_CAP = 4096`, `EG_HASH_CAP = 2048` (512 buckets × 4 slots), `EG_USE_CAP = 4096`
  - New `RelEnvStore` views: `EgHashKey: View<int>`, `EgHashNode: View<int>`, `EgUseHead: View<int>`, `EgUseNode: View<int>`, `EgUseNext: View<int>`, `EgClassNext: View<int>`, `EgClassSize: View<int>` (disjoint `View.slice`s in `RelEnvStore`, zero heap allocs!)
  - `egHeaderSlot EgHeaderSlot.Dirty = 7` and `egEnsureRebuilt (eg: RelEnvStore) : unit` (auto-flush guard)
  - `egUnionDeferred (eg: RelEnvStore) (a: int) (b: int) : unit` (pushes `(a, b)` to `EgWl` and sets `Dirty = 1` without scanning)
  - `egRebuild (eg: RelEnvStore) : unit` (CSR parent-list + $O(1)$ SwissTable rebuild; zero `Array.zeroCreate 16`)
  - `egLookupRaw` ($O(1)$ 4-way SIMD SwissTable probe)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave1_t2_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t2_egraph_deep_congruence_chain`: 40-node congruence chain `x0 = x1 && ... && x19 = x20 => f(f(x0)) = f(f(x20))` plus `Store`/`RecUpd` over 30 distinct fields — verifies `Proved`, `sat: 0`, and wall time < 250 ms.
    2. `t2_egraph_rollback_isolation`: nested `if`/`match` branches asserting contradictory e-graph equalities in sibling branches (`if b then assume f(x)=1 else assume f(x)=2`), proving each branch independently without leaking hashcons/use-list/class-ring state across `egRollback`.
    3. `t2_egraph_deferred_query_flush`: multiple equalities assumed in a single `&&` chain followed immediately by constructor disjointness/injectivity check (verifies `egEnsureRebuilt` flushes automatically before any query).
  - Negative tests (`Test-FailClosed`):
    4. `t2_neg_egraph_branch_leak`: sibling branch tries to prove `f(x) = 1` from `then` branch inside `else` branch — MUST reject `CCS8483`.
    5. `t2_neg_ctor_injectivity_not_on_app`: `f(x) = f(y) => x = y` for general user function `f` — MUST reject `CCS8483`.

- [ ] **Step 2: Run R2G test to capture baseline & verify test harness**
  - Run: `& "Composer\tests\test_pk_wave1_t2_r2g.ps1"`

- [ ] **Step 3: Extend `RelEnvStore` layout in `EGraphAndSimp.clef` with compile-time layout `prove` theorem**
  - Add `EgHashKey[2048]`, `EgHashNode[2048]`, `EgUseHead[1024]`, `EgUseNode[4096]`, `EgUseNext[4096]`, `EgClassNext[1024]`, `EgClassSize[1024]`, `EgDirtySnap[16]`, and bump `EG_TRAIL_CAP` to `4096` (updating `EG_TOTAL_LEN`, `REL_ENV_LEN`, `REL_LIA_ALLOC_LEN` and verifying all `View.disjoint` invariants via compile-time `prove`).
  - Keep `egFind` read-only without path halving (union-by-rank guarantees depth $\le 10$ with zero rollback hazard).

- [ ] **Step 4: Implement $O(1)$ SwissTable `egLookupRaw` / `egHashInsert`, CSR parent use-list maintenance, `ClassNext` circular ring, and batched `egRebuild`**
  - On `egInternRaw`: probe 4-way SIMD SwissTable (max 16 buckets = 64 slots, fail-closed `SatCnt++` on full); on insert, link `cnt` into `EgUseHead[c_k]` for each canonical child `c0..c3`, set `EgClassNext[cnt] <- cnt`, `EgClassSize[cnt] <- 1`, and trail-log all index writes.
  - On `egUnionCore(win, lose)`: choose `win`/`lose` by `EgClassSize` (small-to-large), swap `EgClassNext[win]`/`EgClassNext[lose]` in 2 trail writes, walk *only* `EgUseHead[lose]` to collect affected parent nodes onto the rebuild worklist, and splice onto `EgUseHead[win]`.
  - In `egRebuild`: drain `EgWl`, re-canonicalize *only* touched parent nodes, re-insert into SwissTable, and push congruent twins to `EgWl` (zero full `0..cnt-1` scan, zero `Array.zeroCreate`).
  - Add `egEnsureRebuilt` at top of `egCheckEqual`, `egGetCtorTag`, `egGetBoolVal`, and contradiction checks.
  - Update `Store`/`RecUpd` lookups (`L1263`, `L1327`) and `egAccumLinear` (`L1546`) to iterate `EgClassNext` ring instead of `0..cnt-1`.

- [ ] **Step 5: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave1_t2_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, 100% PASS.

- [ ] **Step 6: Commit Task 2**
  - `git add clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef Composer/tests/test_pk_wave1_t2_r2g.ps1`
  - `git commit -m "perf(egraph): 4-way SIMD SwissTable hashcons, CSR parent lists, batched rebuild"`

---

### Task 3: SSA Variable Generations Eliminating `ccResetEg` Wipes (`Opt 2a`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/LiaAndTnum.clef` (`FEnvStore` + `FeRegion.VarGen`, 512 ints)
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef` (`egVarSym`, `egLookupVarGen`, `egInternVarGen`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef:2290-2425, 2950-3010` (`feDropVar`, `feDropVarCore`, `ccHavocFieldNameHash`, `ccPoolPush`/`Restore` packing `VarGen`)
- Test: `Composer/tests/test_pk_wave1_t3_r2g.ps1`

**Interfaces:**
- Consumes: `FEnvStore`, `FeVarSoA`, `FeOvfBit`, `egReset`, `egInternRaw`.
- Produces:
  - `feGetVarGen (fEnv: FEnvStore) (fMeta: int array) (vh: int) : int`
  - `feBumpVarGen (fEnv: FEnvStore) (fMeta: int array) (vh: int) : unit`
  - `egVarSym (vh: int) (gen: int) : int` (`if gen = 0 then vh else pkHashStep (pkHashStep vh 35) gen`)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave1_t3_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t3_ssa_survives_unrelated_scalar_mut`: assume `f(a) = g(b)` (pure EUF equality), then execute `let mutable i = 0; i <- i + 1; i <- i + 2`, then `prove (f(a) = g(b))` — previously wiped by `ccResetEg`!
    2. `t3_ssa_survives_in_loop_with_counter`: assume `f(cfg) = 42` before a `while` loop mutating `i` and `acc`, then `prove (f(cfg) = 42)` inside and after the loop.
    3. `t3_ssa_eg_cap_compaction_zero_sat`: sequential function with 150 scalar mutations while E-graph is active — verifies `egCnt > 768` triggers clean `ccResetEg` and exits with `sat: 0`.
  - Negative tests (`Test-FailClosed`, **Review Focus #1**):
    4. `t3_neg_ssa_mutated_var_no_leak`: `let mutable x = a; prove (f(x) = f(a)); x <- b; prove (f(x) = f(a))` — MUST reject `CCS8483`.
    5. `t3_neg_ssa_aliased_field_no_leak`: `r2 <- r1` alias mutation `r2.n <- 9` MUST bump generation of `r1.n` (or fall back to `ccResetEg` on `FeOvfBit.Fld`) and reject `prove (f(r1.n) = f(oldN))` (`CCS8483`).
    6. `t3_neg_ssa_array_write_no_leak`: `arr.[i] <- 99` MUST invalidate `arr.[j]` when `i` and `j` may alias and reject `prove (f(arr.[j]) = f(oldV))` (`CCS8483`).

- [ ] **Step 2: Run R2G test to confirm `t3_ssa_survives_*` start RED**
  - Run: `& "Composer\tests\test_pk_wave1_t3_r2g.ps1"`
  - Expected: `t3_ssa_survives_unrelated_scalar_mut` and `t3_ssa_survives_in_loop_with_counter` FAIL (`CCS8483`).

- [ ] **Step 3: Add `VarGen: View<int>` (`FE_VAR_MAX = 512`) to `FEnvStore` and wire `egVarSym` through E-graph interning**
  - Pack/unpack `VarGen` inside `ccPoolPush`/`ccPoolRestore` (verified by layout `prove` invariant).
  - Route every E-graph variable/field/index key lookup through `egVarSym vh (feGetVarGen fEnv fMeta vh)`.

- [ ] **Step 4: Replace unconditional `ccResetEg` in `feDropVar` (`EnvAndState.clef:2401`) with exact SSA generation bumping + fail-closed guards**
  - Bump `VarGen` for `vh` AND every dependent field/index key matched by `feDropVarCore` / `ccHavocFieldNameHash` / `feDropIndexedEntries`.
  - **Fail-closed fallback:** Call full `ccResetEg` whenever ANY of `(FeOvfBit.Mut ||| FeOvfBit.Fld ||| FeOvfBit.Idx)` is set, OR when `relEnv.Raw.[egHdrIdx EgHeaderSlot.Cnt] > 768` (preventing stale-generation `EG_CAP` saturation!).

- [ ] **Step 5: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave1_t3_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, 100% PASS.

- [ ] **Step 6: Commit Task 3**
  - `git add clef/src/Clef.Compiler.Service/Verification/ Composer/tests/test_pk_wave1_t3_r2g.ps1`
  - `git commit -m "perf(egraph): SSA variable generations replacing full ccResetEg wipes"`

---

### Task 4: Connected-Component Theorem Cache Slicing (`Opt 7a`) & Wave 1 Verification Gate

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/PolyRingAndGroebner.clef:1721-1853`
- Test: `Composer/tests/test_pk_wave1_t4_r2g.ps1`
- Test: `Composer/tests/test_pk_wave1_redteam.ps1`

**Interfaces:**
- Consumes: `RelEnvStore`, `PhgTheoremSoA`, `feHasOctagonNegCycle`.
- Produces:
  - `ccThmCollectRelComponent (goalKeys: int array) (goalCnt: int) (relEnv: RelEnvStore) (fMeta: int array) (outComp: int array) (outCnt: int array) : bool` (returns `false` on cap overflow → falls back to hashing all edges fail-closed)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave1_t4_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t4_thm_cache_hit_across_unrelated_rel_edges`: two functions/branches proving the exact same relational goal `x <= z` from `x <= y && y <= z`, where the second function adds 20 unrelated relational constraints `u0 <= u1 && ... && u19 <= u20` — assert `MinCacheHits >= 1`!
    2. `t4_ex_falso_disconnected_unsat` (**Review Focus #3a**): unreachable branch with `a < b && b < a` proving unrelated `x > 0` — MUST still prove (`exit 0`, `sat: 0`).
  - Negative test (`Test-FailClosed`):
    3. `t4_neg_missing_edge_no_stale_hit`: second function omits `y <= z` — MUST reject `CCS8483` (zero false cache hit!).

- [ ] **Step 2: Run R2G test to confirm `t4_thm_cache_hit_across_unrelated_rel_edges` starts RED**
  - Run: `& "Composer\tests\test_pk_wave1_t4_r2g.ps1"`
  - Expected: `t4_thm_cache_hit_across_unrelated_rel_edges` FAILS on `cache hits`.

- [ ] **Step 3: Implement connected-component slicing in `ccThmComputeKey` (`PolyRingAndGroebner.clef:1721-1853`)**
  - Before slicing, if `feHasOctagonNegCycle` (replaced by $O(1)$ `relContradiction` bit in Wave 2) is true, bypass cache and settle `Proved` (`ex falso` preserved!).
  - Otherwise, expand connected component of `goalKeys` over `relEnv.Edge` (cap 32 vertices; if exceeded, fail closed by hashing all edges as before), hash only edges inside the component in canonical `(alphaId(u), alphaId(v), delta, tag)` order.

- [ ] **Step 4: Run full Wave 1 Delivery & Adversarial Red-Team Gate**
  - Author `Composer/tests/test_pk_wave1_redteam.ps1` attacking: nested aliases + `FeOvfBit` saturation under SSA, `EG_TRAIL_CAP` exhaustion + rollback, sign-bit `63` `tnum` edge values (`Int64.MinValue`, `-1`, `0`), 4-orientation symmetry (`<`/`<=`/`>`/`>=`), disconnected `ex falso` vs. satisfiable sibling branches, and Houdini nested-loop/match fail-closed boundaries.
  - Run 3-stage fixed point & install: `& "Composer\build.ps1" -VerifyFixedPoint -Install`
  - Run all Wave 1 R2G + Red-Team + existing `Composer/tests/test_*_e2e.ps1` suites.
  - Run all 12 Pure-Clef CI gates + `extraction-drift-gate` via `clef-lang-spec/build.ps1 runners run --name <gate> --no-cache`.
  - Run 4 warm iterations of `Composer.fidproj --check-only --analysis` + verify `sat: 0` on `--no-cache`.
  - Expected: `Stage2 === Stage3` SHA-256 match, 12/12 CI gates exit `0`, 0 Red-Team issues, `sat: 0`, equal or faster warm wall time & RSS.

- [ ] **Step 5: Commit Wave 1 Gate**
  - `git add clef/ Composer/`
  - `git commit -m "feat(proofkernel): Wave 1 verified (E-graph SwissTable/CSR, SSA VarGen, TnumVal, CC-cache, Houdini)"`

---

# WAVE 2 — Trail-Based State Undo & Lazy Incremental Potential / $2n$ Octagon Engine

**Wave 2 Outcome:** Replaces 2.1 MB `ccPoolPush` slab copies with a 1.05 MB `CcTrailSoA` undo log (−1.05 MB RSS, 5×–20× faster small branches/SAT probes) and replaces per-query 32-vertex $O(V \cdot E)$ Bellman-Ford with lazy incremental potentials + $2n$ Split-Normal-Form Octagons (`±u ± v <= c`).

### Task 5: Unified `CcTrailSoA` Undo Log Replacing `ccPoolPush`/`Restore` Slab Copying (`Opt 2b`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef:37-53, 885-1180, 1295-1620, 2100-2650`
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef` (any direct `fEnv`/`relEnv` mutation sites routed through trail-logged writers)
- Test: `Composer/tests/test_pk_wave2_t5_r2g.ps1`

**Interfaces:**
- Consumes: `FEnvStore`, `RelEnvStore`, `CcPoolStore`, `egMark`, `egRollback`.
- Produces:
  - `CC_TRAIL_CAP = 65536`, `CcTrailSoA = { Target: View<int>; Slot: View<int>; OldVal: View<int> }` (`Target`: `0=fEnv`, `1=relEnv`, `2=fMeta`; packed `Target` into upper 2 bits of `Slot` so only 2 columns × `65536` = 1.05 MB!)
  - `ccTrailWriteFEnv (ccPool: CcPoolStore) (fEnv: FEnvStore) (slot: int) (newVal: int) : unit`
  - `ccTrailWriteRelEnv (ccPool: CcPoolStore) (relEnv: RelEnvStore) (slot: int) (newVal: int) : unit`
  - `ccPoolPush` / `ccPoolRestore` / `ccPoolPop` (O(1) push via 128-frame header `(trailTop, fMeta[0..7], egMark[0..3], fEnvHdr, relEnvHdr)`; O(Δ) rollback)
  - `ccPoolCaptureBranchDiff` for `ccPoolJoinIf` (reads modified variable slots from `[frameTrailBase..curTrailTop]` before rolling back `then` branch!)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave2_t5_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t5_deep_nested_if_join_preserves_common_bounds`: 10-level nested `if`/`else` joining shared bounds (`lo`, `hi`, `relEdge`, `neq`, `VarGen`) with zero slab overflow and `sat: 0`.
    2. `t5_trail_frame_stress_100_branches`: sequential 100-branch function verifying `ccPoolPush`/`Pop` restores exact `fMeta`, `fEnv`, `relEnv`, and `EgTrail` state.
  - Negative tests (`Test-FailClosed`):
    3. `t5_neg_no_then_to_else_leak_var_rel_lin_neq`: `then` branch assumes `x = 5 && a <= b && 2*u + v <= 10 && k <> 0`; `else` branch tries to prove any of those 4 facts — ALL 4 MUST reject `CCS8483`.
    4. `t5_neg_loop_havoc_rollback_clean`: speculative branch mutating 50 fields rolls back cleanly without corrupting outer field facts.

- [ ] **Step 2: Audit every direct write to `fEnv.Raw`, `fEnv.Var.*`, `relEnv.Raw`, `relEnv.Edge.*`, `relEnv.Neq.*` across `EnvAndState.clef` and `EvalAndAssume.clef`**
  - List all write helpers (`feAddLo`, `feAddHi`, `feAddEq`, `feAddRelLeTag`, `feDropVarCore`, `feAddMut`, `feAddFld`, `feBumpVarGen`, etc.) and ensure 100% route through `ccTrailWriteFEnv`/`ccTrailWriteRelEnv` when `depth > 0` (at `depth = 0`, write directly with **0 trail cost**!).

- [ ] **Step 3: Implement `CcTrailSoA`, `ccPoolPush`/`Restore`/`Pop`, and diff-based `ccPoolJoinIf` in `EnvAndState.clef`**
  - Replace `CC_SLAB_CAP = 262144` slab region inside `CcPoolStore` with `CcTrailSoA` (`2 * 65536 = 131072` ints, cutting ~1.05 MB from `CC_POOL_LEN`!).
  - On trail overflow (`trailTop >= CC_TRAIL_CAP`), record `SatMaskBit.Aux` and fail closed on the enclosing frame (conservative havoc on restore, never silent partial undo!).

- [ ] **Step 4: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave2_t5_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, 100% PASS, and measurably lower RSS.

- [ ] **Step 5: Commit Task 5**
  - `git add clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef Composer/tests/test_pk_wave2_t5_r2g.ps1`
  - `git commit -m "perf(contracts): trail-based CcTrailSoA undo replacing 262K slab snapshots"`

---

### Task 6: Dense CSR Adjacency & Lazy Incremental Potential Difference Graph (`Opt 3a`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef` (`RelEnvStore` CSR + potential views)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef:1549-1585` (`feAddRelLeTag`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef:25-205` (`feCheckRelLe`, `feCheckFloatRelLt`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/PolyRingAndGroebner.clef:1721-1925` (`feHasOctagonNegCycle`, `ccThmComputeKey` using $O(1)$ `relContradiction` & `OutHead` BFS)
- Test: `Composer/tests/test_pk_wave2_t6_r2g.ps1`

**Interfaces:**
- Consumes: `FEnvStore`, `RelEnvStore`, `CcTrailSoA`, `feFindOrAdd`, `egUnionDeferred`.
- Produces:
  - `RelGraphSoA` in `RelEnvStore`: `OutHead: View<int>` (`FE_VAR_MAX`), `EdgeNext: View<int>` (`REL_MAX`), `EdgeSrcV: View<int>`, `EdgeDstV: View<int>`, `Pi: View<int>` (`FE_VAR_MAX`), `PiFloatStrict: View<int>` (`FE_VAR_MAX`), header flags `RelPotDirty`, `RelContradiction`
  - `feEnsurePotentials (relEnv: RelEnvStore) (fMeta: int array) (ccPool: CcPoolStore) : bool` (lazy-on-first-query repair; returns `false` iff negative cycle detected → sets `RelContradiction = 1`!)
  - `feCheckRelLe` (uses dense `OutHead` CSR adjacency + `Bits.ctz` worklist over all `FE_VAR_MAX = 512` vertices, eliminating the 32-vertex drop and inner `Simd.findEq4`)
  - `fePropagateZeroSccToEg (fEnv: FEnvStore) (relEnv: RelEnvStore) (fMeta: int array) : unit` (pushes `egUnionDeferred(u, v)` whenever `u - v <= 0 && v - u <= 0`)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave2_t6_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t6_45_var_difference_chain`: 45-variable chain `v0 <= v1 && v1 <= v2 && ... && v44 <= v45 => v0 <= v45` (previously failed due to silent 32-vertex cap!).
    2. `t6_zero_scc_feeds_egraph`: `a <= b && b <= c && c <= a => f(a) = f(c)` (proves zero-weight SCC propagates into E-graph!).
    3. `t6_float_strict_chain`: `x < y && y <= z => x < z` over `float` (verifies 2-int lexicographic `(val, strict)` potentials).
  - Negative tests (`Test-FailClosed`):
    4. `t6_neg_potential_overflow_fail_closed`: chain of weights near `PK_SAFE_SUM / 2` MUST NOT wrap `int64` to prove a false inequality (`CCS8483`).
    5. `t6_neg_float_nonstrict_not_strict`: `x <= y && y <= z => x < z` MUST reject `CCS8483`.

- [ ] **Step 2: Run R2G test to confirm `t6_45_var_difference_chain` & `t6_zero_scc_feeds_egraph` start RED**
  - Run: `& "Composer\tests\test_pk_wave2_t6_r2g.ps1"`

- [ ] **Step 3: Implement `RelGraphSoA`, lazy `feEnsurePotentials`, CSR `feCheckRelLe`/`feCheckFloatRelLt`, and $O(1)$ `feHasOctagonNegCycle`**
  - On `feAddRelLeTag`: map `lhsH`/`rhsH` to dense `fEnv` slots `uV`/`vV`, prepend edge index to trail-logged `OutHead[uV]`, and set `RelPotDirty = 1` **only** if `Pi[uV] - Pi[vV] > delta` ($O(1)$ fast path when consistent!).
  - Guard all potential arithmetic with `pkAbs pi <= PK_SAFE_SUM / 2` (fail closed on overflow).
  - Replace `feHasOctagonNegCycle` full Bellman-Ford with `not (feEnsurePotentials relEnv fMeta ccPool)`.
  - Wire `ccThmComputeKey` BFS directly onto `OutHead`/`EdgeNext` and check `RelContradiction` in $O(1)$ upfront.

- [ ] **Step 4: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave2_t6_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, 100% PASS.

- [ ] **Step 5: Commit Task 6**
  - `git add clef/src/Clef.Compiler.Service/Verification/ Composer/tests/test_pk_wave2_t6_r2g.ps1`
  - `git commit -m "perf(difflogic): dense CSR adjacency and lazy incremental potential graph"`

---

### Task 7: $2n$ Split-Normal-Form Octagon Extension (`Opt 3b`) & Wave 2 Verification Gate

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef` (`REL_MAX = 768`, $2n$ vertex indexing `2*v` / `2*v + 1`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef` (`feAddOctSumLe`, `feAddOctNegSumLe`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef` (route `x + y <= c` / `x + y >= c` into $2n$ Octagon + tight $\lfloor d/2 \rfloor$ unary bound extraction into `fEnv.Var`)
- Test: `Composer/tests/test_pk_wave2_t7_r2g.ps1`
- Test: `Composer/tests/test_pk_wave2_redteam.ps1`

**Interfaces:**
- Consumes: `RelGraphSoA`, `feEnsurePotentials`, `feAddLo`, `feAddHi`, `pkFloorDiv`.
- Produces:
  - `feAddOctEdge (fEnv: FEnvStore) (relEnv: RelEnvStore) (fMeta: int array) (ccPool: CcPoolStore) (uLit: int) (vLit: int) (delta: int) : unit` (adds coherent pair `(uLit -> vLit, delta)` and `(vLit^^^1 -> uLit^^^1, delta)` + extracts `2*v <= d => v <= pkFloorDiv d 2` when `uLit = (vLit ^^^ 1)`)
  - `feCheckOctLe (fEnv: FEnvStore) (relEnv: RelEnvStore) (fMeta: int array) (uLit: int) (vLit: int) (needDelta: int) : bool`

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave2_t7_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t7_octagon_sum_chain_12_vars`: 12-variable octagonal system `x0 + x1 <= 10 && x1 >= 3 && ... => x0 <= 7` (exceeds 8-var FM cap, solved in $O(E)$ by $2n$ Octagon!).
    2. `t7_octagon_tight_integer_floor`: `x + y <= 5 && x - y <= 4 => x <= 4` (`2x <= 9 => x <= floor(9/2) = 4`!).
    3. `t7_octagon_all_4_orientations`: `x + y <= 10`, `10 >= x + y`, `x + y < 11`, `11 > x + y` all settle identically (Cardinal Sin #9!).
  - Negative test (`Test-FailClosed`):
    4. `t7_neg_octagon_tight_off_by_one`: `x + y <= 5 && x - y <= 4 => x <= 3` MUST reject `CCS8483`.

- [ ] **Step 2: Run R2G test to confirm `t7_octagon_sum_chain_12_vars` & `t7_octagon_tight_integer_floor` start RED**
  - Run: `& "Composer\tests\test_pk_wave2_t7_r2g.ps1"`

- [ ] **Step 3: Implement $2n$ Octagon coherent dual edges, `REL_MAX = 768`, and tight $\lfloor d/2 \rfloor$ closure**
  - Bump `REL_MAX` from `384` to `768` (+~24 KB RSS) so dual edges never trigger `SatMaskBit.Rel`.
  - Add inline `prove` theorem for tight integer half-rounding: `for d in -20 .. 20 -> 2 * (pkFloorDiv d 2) <= d && d < 2 * (pkFloorDiv d 2 + 1)`.

- [ ] **Step 4: Run full Wave 2 Delivery & Adversarial Red-Team Gate**
  - Author `Composer/tests/test_pk_wave2_redteam.ps1` attacking: trail rollback across nested `if`/`match`/loops, trail overflow fail-closed, negative-weight `pkFloorDiv` on odd negative sums (`2x <= -3 => x <= -2`), potential `int64` overflow boundary, float strict vs non-strict octagon mix, and `feDropVar` edge deletion coherence.
  - Run `& "Composer\build.ps1" -VerifyFixedPoint -Install`, all E2E suites, 12/12 CI gates + `extraction-drift-gate`, and 4 warm runs of `Composer.fidproj` (`sat: 0`, verifying net RSS drop from `CcTrailSoA`!).

- [ ] **Step 5: Commit Wave 2 Gate**
  - `git add clef/ Composer/`
  - `git commit -m "feat(proofkernel): Wave 2 verified (CcTrailSoA undo, lazy potentials, 2n Split-Normal-Form Octagon)"`

---

# WAVE 3 — Hybrid LIA (`CutSAT`) & Bare-Metal Kissat-Style Lazy CDCL(T)

**Wave 3 Outcome:** Lifts the 8-var / 64-row Fourier-Motzkin cliff to 64-variable exact integer `CutSAT` (with native `%` / divisibility `d | p` and disequalities), replaces 60 eager pairwise probes with lazy 64-bit truth-table cube masking, and upgrades chronological DPLL to flat-SoA Kissat-style lazy CDCL(T) completing multi-atom theory combinations for 7..64 atoms.

### Task 8: Hybrid QF_LIA — Keep FM≤4 Fast Path + Add Pure-Integer `CutSAT` (`Opt 4`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj:34-35` (register `Verification/ProofKernel/CutSat.clef` right after `LiaAndTnum.clef`)
- Create: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/CutSat.clef`
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/LiaAndTnum.clef:73-226` (add fast duplicate/subsumed row check to FM≤4 path)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef:232-520` (expand variable cone to 64 vars when dispatching to `CutSAT`; route $\le 4$-var non-divisibility queries to existing FM fast path!)
- Test: `Composer/tests/test_pk_wave3_t8_r2g.ps1`

**Interfaces:**
- Consumes: `pkGcd`, `pkFloorDiv`, `PK_SAFE_LIM`, `PK_SAFE_SUM`, `pkLiaCheckUnsatPooled`.
- Produces:
  - `PK_CS_MAX_VARS = 64`, `PK_CS_MAX_CONSTRS = 256`, `PK_CS_MAX_STEPS = 512`
  - `pkCutSatAddLe (cs: int array) (varIds: int array) (coeffs: int array) (tCnt: int) (rhs: int) (originMask: int) : bool`
  - `pkCutSatAddDiv (cs: int array) (divisor: int) (varIds: int array) (coeffs: int array) (tCnt: int) (rhs: int) (originMask: int) : bool` (`divisor | (sum c_i x_i + rhs)`)
  - `pkCutSatAddNeq (cs: int array) (varIds: int array) (coeffs: int array) (tCnt: int) (rhs: int) (originMask: int) : bool`
  - `pkCutSatSolveUnsat (cs: int array) (numVars: int) (outCoreMask: int array) : int` (`1 = UNSAT` with `outCoreMask.[0]` holding bitwise OR of participating input constraint `originMask`s, `0 = SAT or budget/overflow cap` fail-closed!)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave3_t8_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t8_cutsat_14_var_soa_slice_bounds`: 14-variable linear inequality system (modeling 7 disjoint SoA slices + header offset) — previously hit `varCnt <= 8` cliff!
    2. `t8_cutsat_fm_row_blowup_6_vars`: 6-variable system with 16 inequalities that exceeds FM's `maxR = 64` row cap — solved cleanly by `CutSAT`!
    3. `t8_cutsat_divisibility_and_mod`: `require (x % 4 = 0 && y % 4 = 0 && z = x + y)` → `prove (z % 4 = 0)` and `require (2 * x + 4 * y = 7)` → `prove (false)` (`CCS8482` on refutation / `ex falso` in unreachable branch).
    4. `t8_cutsat_disequality_squeeze`: `require (lo <= x && x <= lo + 2 && x <> lo && x <> lo + 2)` → `prove (x = lo + 1)`.
  - Negative tests (`Test-FailClosed`):
    5. `t8_neg_cutsat_satisfiable_14_vars`: relax one bound by 1 → MUST reject `CCS8483`.
    6. `t8_neg_cutsat_coeff_overflow_fail_closed`: adversarial large coefficients near `PK_SAFE_LIM` MUST fail closed (`CCS8483`), never wrap.

- [ ] **Step 2: Run R2G test to confirm positive cases 1–4 start RED**
  - Run: `& "Composer\tests\test_pk_wave3_t8_r2g.ps1"`

- [ ] **Step 3: Implement `Verification/ProofKernel/CutSat.clef` with inline contracts & exact integer resolution cuts**
  - Canonical variable order (sorted by alpha-index to prevent `Mariposa` jitter).
  - Model-constructing search over `v = 0 .. numVars-1`: compute tightest lower/upper/divisibility/disequality bounds for `v` from current partial assignment; pick minimal feasible integer `val[v]`, or resolve bound conflict via exact **Cooper/Omega cut** (`a*x <= P` + `b*x >= Q` → `b*P - a*Q >= 0`, GCD-tightened, merging `originMask = maskA ||| maskB` so `outCoreMask` is mathematically guaranteed complete!).
  - Strict `PK_SAFE_LIM` overflow checks and `decreases (PK_CS_MAX_STEPS - steps)` cap failing closed to `0`.

- [ ] **Step 4: Wire hybrid dispatch in `EvalAndAssume.clef:232-520`**
  - Keep `pkLiaCheckUnsatPooled` as the zero-overhead fast path when `vCnt <= 4` and no divisibility/disequality constraint is needed; fall through to `CutSAT` when `vCnt >= 5`, when FM saturates `maxR = 64`, or when `div`/`neq` constraints touch the cone.

- [ ] **Step 5: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave3_t8_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, 100% PASS.

- [ ] **Step 6: Commit Task 8**
  - `git add clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj clef/src/Clef.Compiler.Service/Verification/ Composer/tests/test_pk_wave3_t8_r2g.ps1`
  - `git commit -m "feat(proofkernel): add pure-integer CutSAT (64 vars, div/neq) behind FM<=4 fast path"`

---

### Task 9: Lazy 64-Bit Truth-Table Cube Masking & Flat-SoA Kissat-Style CDCL Core (`Opt 5a`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/SatDpll.clef:38-205`
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/PolyRingAndGroebner.clef:2225-2357`
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EMatchAndAuto.clef:1654-1752`
- Test: `Composer/tests/test_pk_wave3_t9_r2g.ps1`

**Interfaces:**
- Consumes: `PK_TT_M0..M5`, `Bits.ctz`, `CcPoolStore` (pooled CDCL scratch replacing 5 `Array.zeroCreate 65` calls).
- Produces:
  - `PK_CDCL_MAX_VARS = 128`, `PK_CDCL_CLAUSE_ARENA = 4096`, `PK_CDCL_MAX_CONFLICTS = 256`
  - `pkCdclInit (cdcl: int array) (numVars: int) : unit`
  - `pkCdclAddClause (cdcl: int array) (lits: int array) (litCnt: int) : bool` (arbitrary length; 2-literal clauses stored inline as 4-byte binary watches; $\ge 3$-literal clauses store 2 watched literals + cached **blocking literal**)
  - `pkCdclPropagate (cdcl: int array) : int` (returns `-1` ok or conflicting clause handle)
  - `pkCdclAnalyze1Uip (cdcl: int array) (conflictCl: int) (outBackjumpLvl: int array) : bool`
  - `pkCdclSolveUnsat (cdcl: int array) (outHitCap: int array) : int` (1-pass linear BCP pre-check → full 2WL + 1-UIP + deterministic EVSIDS + phase saving)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave3_t9_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t9_cdcl_20_var_pigeonhole_and_chain`: 20-variable structured boolean tautology / implication DAG that blows past `PK_SAT_DEC_CAP = 64` in chronological DPLL — solved in < 15 conflicts by 1-UIP CDCL!
    2. `t9_tt64_lazy_cube_masking`: 6-atom formula where propositional skeleton leaves only 3 satisfying rows, proving cleanly with $\le 3$ theory checks instead of 60 eager probes.
  - Negative test (`Test-FailClosed`):
    3. `t9_neg_cdcl_20_var_sat_counterexample`: flip 1 clause to make 20-var formula satisfiable — MUST reject `CCS8483`.

- [ ] **Step 2: Run R2G test to confirm `t9_cdcl_20_var_pigeonhole_and_chain` starts RED**
  - Run: `& "Composer\tests\test_pk_wave3_t9_r2g.ps1"`

- [ ] **Step 3: Implement pooled flat-SoA Kissat-style CDCL in `SatDpll.clef`**
  - Layout inside pooled `cdcl` scratch (~80 KB, zero heap allocs): `ClauseLit[4096]`, `BinWatchHead/Next/Other`, `WatchHead/Next/Blk/Cl`, `Val`, `Level`, `Reason`, `Trail`, `Activity` (EVSIDS with deterministic var-ID tie-break), `SavedPhase`, `Seen`.
  - Pre-check 1 linear BCP pass on unit clauses before initializing watch lists (zero slowdown on trivial 7–12 atom SAT!).
  - Replace 60-probe loop in `EMatchAndAuto.clef:1686-1709` with lazy `while satMask <> 0` row checking + bitwise `satMask <- satMask &&& (~~~conflictCubeMask)`.

- [ ] **Step 4: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave3_t9_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, 100% PASS.

- [ ] **Step 5: Commit Task 9**
  - `git add clef/src/Clef.Compiler.Service/Verification/ Composer/tests/test_pk_wave3_t9_r2g.ps1`
  - `git commit -m "perf(sat): flat-SoA Kissat 2WL CDCL with blocking literals and lazy 64-bit cube masking"`

---

### Task 10: Lazy Online `DPLL(T)` Theory Propagation & Certified T-Conflict Clauses (`Opt 5b`) & Wave 3 Gate

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/SatDpll.clef` (`pkCdclStepToModel` / `pkCdclInjectTheoryConflict`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EMatchAndAuto.clef:1710-1755` (online `DPLL(T)` loop for 7..64 atoms)
- Test: `Composer/tests/test_pk_wave3_t10_r2g.ps1`
- Test: `Composer/tests/test_pk_wave3_redteam.ps1`

**Interfaces:**
- Consumes: `pkCdclPropagate`, `pkCdclAnalyze1Uip`, `CcTrailSoA` (`ccPoolPush`/`Pop`), `feEnsurePotentials`, `pkCutSatSolveUnsat` (`outCoreMask`), `egEnsureRebuilt`.
- Produces:
  - `ccCdclTheoryCheckAndLearn (cdcl: int array) (atomNodes: int array) (atomCnt: int) ... : int` (`0 = T-SAT`, `1 = learned T-conflict clause injected`, `-1 = cap/overflow fail-closed`)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave3_t10_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t10_dpllt_10_atom_lia_disjunction`: 10-atom formula combining boolean disjunctions with multi-atom LIA/Octagon contradictions (`(x < y || y < z) && (z < x || ...)`) — previously missed because 7..16 atoms only checked single-atom theory units!
    2. `t10_dpllt_10_atom_euf_case_split`: 10-atom formula requiring congruence closure across disjunctive equalities `(a = b || c = d) && (f(a) <> f(b) || ...)`.
  - Negative tests (`Test-FailClosed`, **Review Focus #4**):
    3. `t10_neg_dpllt_10_atom_one_sat_branch`: 10-atom formula where 9 branches are T-UNSAT and 1 branch is T-SAT — MUST reject `CCS8483` (catches any over-minimized T-conflict clause!).

- [ ] **Step 2: Run R2G test to confirm `t10_dpllt_10_atom_*` start RED**
  - Run: `& "Composer\tests\test_pk_wave3_t10_r2g.ps1"`

- [ ] **Step 3: Implement lazy online `DPLL(T)` driver in `EMatchAndAuto.clef`**
  - On each propositional BCP fixpoint (at full model or decision checkpoints), push a fast `CcTrailSoA` frame, assume all assigned theory atoms tagged with their literal index `originBit = 1 <<< litIdx`, and check Octagon + E-Graph + `CutSAT`.
  - On T-UNSAT: construct the conflict clause using **ONLY** certified participating literals (`outCoreMask` from `CutSAT`, or full active theory decision trail when contradiction came from un-cored domain — **never** drop an uncertified literal!). Inject into `pkCdclInjectTheoryConflict` and resume 1-UIP backjumping.

- [ ] **Step 4: Run full Wave 3 Delivery & Adversarial Red-Team Gate**
  - Author `Composer/tests/test_pk_wave3_redteam.ps1` attacking: 64-var `CutSAT` cap & `PK_SAFE_LIM` overflow, negative modulo / divisibility (`(-7) % 4`), 1-UIP backjumping across multiple theory conflict levels, over-minimization trap tests (Review Focus #4), and 4-orientation symmetry.
  - Run `& "Composer\build.ps1" -VerifyFixedPoint -Install`, all E2E suites, 12/12 CI gates + `extraction-drift-gate`, and 4 warm runs of `Composer.fidproj` (`sat: 0`).

- [ ] **Step 5: Commit Wave 3 Gate**
  - `git add clef/ Composer/`
  - `git commit -m "feat(proofkernel): Wave 3 verified (CutSAT 64-var LIA + Flat-SoA Kissat lazy CDCL(T))"`

---

# WAVE 4 — Relational E-Matching, Semi-Naive Saturation & Bidirectional Nelson-Oppen

**Wave 4 Outcome:** Eliminates backtracking rewrite matching via symbol-bucket indexing + Generic Join + semi-naive round deltas + KBO rule classification + CBQI-filtered general triggers, and closes bidirectional EUF ↔ Octagon ↔ `CutSAT` ↔ `tnum` equality sharing.

### Task 11: Symbol-Bucket Relational E-Matching, Semi-Naive Saturation, KBO & General Triggers (`Opt 6`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef:2011-2221`
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/ExprAndPredChecker.clef:3362-3422` (`ccTryIndexRwRule`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EMatchAndAuto.clef:36-270`
- Test: `Composer/tests/test_pk_wave4_t11_r2g.ps1`

**Interfaces:**
- Consumes: `RelEnvStore`, `EgNodeCoreSoA`, `egUnionDeferred`, `egRebuild`.
- Produces:
  - `EgSymHead[256]` + `EgSymNext[EG_CAP]` (trail-logged intrusive per-`(Kind,Sym,Arity)` e-node buckets, iterated in deterministic node-ID order)
  - `egMatchFlatBucket` (direct bucket scan for flat 1-level patterns) and `egMatchGenericJoin` (worst-case optimal intersection for nested/non-linear patterns like `f(x, g(x, y))`)
  - `EgRewriteFlag`: `0 = CappedExpansive`, `1 = KboSimplifying` (computed in `ccTryIndexRwRule`; **never rejects** non-KBO rules!)
  - `EG_SIMP_MAX_ROUNDS = 6` with read-then-write batched apply + semi-naive watermark (`prevNodeCnt` + `mergedThisRound` 16-word bitset)
  - General trigger collector in `EMatchAndAuto.clef` covering `CallKind.User` and `NodeKind.Field` heads filtered by active goal symbols (CBQI relevance) with per-quantifier depth cap `<= 2`.

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave4_t11_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t11_nonlinear_pattern_rewrite_sat`: rewrite rule `f(x, g(x, y)) = y` fired over a 60-node E-graph with 4-step rewrite chain — verifies `Proved` and `sat: 0`.
    2. `t11_associative_non_kbo_rule_preserved`: associative law `op(op(a, b), c) = op(a, op(b, c))` still proves `op(op(x, y), z) = op(x, op(y, z))` (proves non-KBO rules are capped, never rejected!).
    3. `t11_general_call_trigger_quantifier`: `for x in xs -> p(x) > 0` instantiated automatically on `p(xs.[i])` without requiring an `NK_INDEX`-only body trigger.
  - Negative test (`Test-FailClosed`):
    4. `t11_neg_matching_loop_bounded_fail_closed`: cyclic rule `forall x. P(x) => P(f(x))` with unprovable goal `P(g(a))` terminates quickly, records `SatMaskBit.QfBudget`, and rejects `CCS8483` (never loops or hangs!).

- [ ] **Step 2: Run R2G test to confirm positive cases 1 & 3 start RED**
  - Run: `& "Composer\tests\test_pk_wave4_t11_r2g.ps1"`

- [ ] **Step 3: Implement symbol buckets, read-then-write batched `egApplySimpRulesBounded`, semi-naive watermark, Generic Join, KBO classifier, and CBQI-filtered general triggers**

- [ ] **Step 4: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave4_t11_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0` (on `Composer.fidproj` and positive tests), 100% PASS.

- [ ] **Step 5: Commit Task 11**
  - `git add clef/src/Clef.Compiler.Service/Verification/ Composer/tests/test_pk_wave4_t11_r2g.ps1`
  - `git commit -m "perf(ematch): symbol-bucket relational e-matching, semi-naive saturation, KBO & general triggers"`

---

### Task 12: Bidirectional Nelson-Oppen / Delayed Theory Combination & Wave 4 Verification Gate

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef` (`egDrainSharedEqs`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef` (`ccNelsonOppenPropagate`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EMatchAndAuto.clef` (invoke bounded Nelson-Oppen fixpoint `<= 4` rounds on mixed EUF+LIA+BV obligations)
- Test: `Composer/tests/test_pk_wave4_t12_r2g.ps1`
- Test: `Composer/tests/test_pk_wave4_redteam.ps1`

**Interfaces:**
- Consumes: `fePropagateZeroSccToEg`, `egUnionDeferred`, `egRebuild`, `pkCutSatSolveUnsat`, `pkTnumEvalVal`.
- Produces:
  - `ccNelsonOppenPropagate (fEnv: FEnvStore) (relEnv: RelEnvStore) (fMeta: int array) (ccPool: CcPoolStore) : bool` (bounded `<= 4` round equality-sharing loop across EUF ↔ Octagon ↔ `CutSAT` ↔ `tnum`; returns `true` iff contradiction discovered)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave4_t12_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t12_nelson_oppen_lia_euf_lia_pingpong`: `require (x <= y && y <= x && f(x) + 1 <= z && z <= f(y) + 1)` → `prove (g(z) = g(f(x) + 1))` (LIA/Octagon `x = y` → EUF `f(x) = f(y)` → LIA `z = f(x) + 1` → EUF `g(z) = g(f(x)+1)`!).
    2. `t12_nelson_oppen_tnum_euf_lia`: `require ((a &&& 1) = 1 && a <= 1 && a >= 0 && b = 1)` → `prove (f(a) = f(b))` (`tnum`+interval fixes `a = 1 = b` → EUF!).
  - Negative test (`Test-FailClosed`):
    3. `t12_neg_nelson_oppen_nonconvex_no_false_eq`: `require (0 <= x && x <= 1 && 0 <= y && y <= 1)` → `prove (f(x) = f(y))` MUST reject `CCS8483`.

- [ ] **Step 2: Run R2G test to confirm `t12_nelson_oppen_*` start RED**
  - Run: `& "Composer\tests\test_pk_wave4_t12_r2g.ps1"`

- [ ] **Step 3: Implement `ccNelsonOppenPropagate` with strict 4-round bound (`decreases (4 - round)`) and trail-safe equality sharing**

- [ ] **Step 4: Run full Wave 4 Delivery & Adversarial Red-Team Gate**
  - Author `Composer/tests/test_pk_wave4_redteam.ps1` attacking: matching-loop stress, non-linear pattern backtracking traps, KBO expansive cap exhaustion, non-convex integer disjunctions under Nelson-Oppen, and rollback isolation of shared equalities.
  - Run `& "Composer\build.ps1" -VerifyFixedPoint -Install`, all E2E suites, 12/12 CI gates + `extraction-drift-gate`, and 4 warm runs of `Composer.fidproj` (`sat: 0`).

- [ ] **Step 5: Commit Wave 4 Gate**
  - `git add clef/ Composer/`
  - `git commit -m "feat(proofkernel): Wave 4 verified (relational e-matching, semi-naive sat, bidirectional Nelson-Oppen)"`

---

# WAVE 5 — Nonlinear Gröbner, Affine `FloatGappa`, Unsat-Core Caching & Self-Checking Witnesses

**Wave 5 Outcome:** Adds degree $\le 3$ nonlinear `grevlex` Buchberger with Gebauer-Möller criteria, correlated 1st-order affine float error propagation, Flatt FMCAD 2022 congruence proof forests, `Proved`-only unsat-core theorem caching, generational incremental slab compaction, and an independent ~500-line `--audit-proofs` witness micro-checker.

### Task 13: Nonlinear `grevlex` Buchberger (Gebauer-Möller), Pooled Poly Scratch & Affine `FloatGappa` (`Opt 8b + 8c`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/AlgebraAndDivisor.clef` (pooled polynomial scratch buffers)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/PolyRingAndGroebner.clef:35-155, 719-1023` (bivariate float Schur complement + nonlinear degree $\le 3$ `grevlex` Buchberger with Gebauer-Möller Product/Chain filtering, pre-filtered on active nonlinear equalities)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/FloatGappa.clef:34-499` (1st-order affine error forms `errTerms[4]` + outward-rounded `remAtto`)
- Test: `Composer/tests/test_pk_wave5_t13_r2g.ps1`

**Interfaces:**
- Consumes: `CC_POLY_MAX`, `ccPolyBuild`, `ccPolyAddTerm`, `PK_SAFE_LIM`, `LRA_SCALE`.
- Produces:
  - `ccPolyCompareGrevlex (mA1..3) (mB1..3) : int`
  - `ccCheckGroebnerNonlinear (lN: int) (rN: int) ... : bool` (pre-filtered: exits in $O(1)$ if zero nonlinear equality hypotheses share variables with goal; caps: `32` basis polys, `64` S-pair reductions, `PK_SAFE_LIM` coeff guard)
  - `FloatAffineErr = { Ok: int; LoLra: int; HiLra: int; Sym0..3: int; Coeff0..3: int; RemAtto: int }` (pooled struct/slot layout)

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave5_t13_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t13_groebner_nonlinear_ideal`: `require (x * y = 1 && y * z = 1)` → `prove (x = z)` and `require (a * a + b * b = c * c)` → `prove ((a + b) * (a + b) - 2 * a * b = c * c)`.
    2. `t13_float_quad_inhomogeneous_schur`: `prove (x * x + y * y + x * y - 2.0 * x - 2.0 * y + 2.0 >= 0.0)`.
    3. `t13_float_gappa_affine_cancellation`: correlated `(x + y) - x` rounding error envelope tighter than uncorrelated interval sum!
  - Negative tests (`Test-FailClosed`):
    4. `t13_neg_groebner_nonmember`: `require (x * y = 1 && y * z = 1)` → `prove (x = z + 1)` MUST reject `CCS8483`.
    5. `t13_neg_affine_quad_cross_term_sound`: `(x + eps) * (y + eps)` MUST include conservative outward-rounded $\varepsilon^2$ in `RemAtto` and reject an overly tight `eps` bound (`CCS8483`).

- [ ] **Step 2: Run R2G test to confirm positive cases 1–3 start RED**
  - Run: `& "Composer\tests\test_pk_wave5_t13_r2g.ps1"`

- [ ] **Step 3: Implement pooled poly scratch, `grevlex` Buchberger (Gebauer-Möller), bivariate float Schur complement, and affine `FloatGappa`**

- [ ] **Step 4: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave5_t13_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, 100% PASS.

- [ ] **Step 5: Commit Task 13**
  - `git add clef/src/Clef.Compiler.Service/Verification/ Composer/tests/test_pk_wave5_t13_r2g.ps1`
  - `git commit -m "feat(algebra): nonlinear grevlex Groebner (Gebauer-Moller), float Schur, affine FloatGappa"`

---

### Task 14: Flatt Congruence Proof Forest, `Proved`-Only Unsat-Core Theorem Keying & Generational Slab Compaction (`Opt 7b-core + 7c`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/EGraphAndSimp.clef` (Flatt FMCAD 2022 non-compressed proof forest `PfParent`/`PfReason` + `egExplainLca`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/PolyRingAndGroebner.clef:1499-1853` (`PhgTheoremStore` secondary `Proved`-only unsat-core indexing)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/IncrementalCache.clef:1770-1810` (generational live-function compaction on `Obs`/`Cts` high-water mark)
- Test: `Composer/tests/test_pk_wave5_t14_r2g.ps1`

**Interfaces:**
- Consumes: `egUnionCore`, `pkCutSatSolveUnsat` (`outCoreMask`), `PhgTheoremSoA`, `IncrementalCache` slab headers.
- Produces:
  - `egExplainLca (eg: RelEnvStore) (a: int) (b: int) (outEdges: int array) (outCnt: int array) : bool` (Flatt FMCAD 2022 LCA proof extraction!)
  - `ccThmInsertProvedCore (ccPool: CcPoolStore) (goalHash: int) (corePremHash: int) (flags: int) : unit` (**strictly guarded by `require (verdict = ProofOutcome.Proved)`** — compile-time impossible to call for `Refuted`!)
  - `ccIncCompactSlabs (cache: IncCacheStore) : unit`

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave5_t14_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t14_unsat_core_cache_reuse`: function B has strictly stronger extra premises on the *same* connected variables as function A (`x <= y && y <= z && x >= 0` vs `x <= y && y <= z`), proving `x <= z` with a guaranteed unsat-core cache hit!
    2. `t14_slab_compaction_preserves_warm_hits`: incremental edit triggering slab high-water mark retains warm summary hits for unchanged functions instead of resetting cache to 0.
  - Negative test (`Test-FailClosed`, **Review Focus #3b**):
    3. `t14_neg_refuted_never_replayed_under_stronger_premises`: function A has `Refuted` (`sat`) under `x <= 10` for `prove (x <= 5)`; function B adds `x <= 4` and checks `prove (x <= 5)` — MUST prove (`exit 0`), never replay A's `Refuted`!

- [ ] **Step 2: Run R2G test to confirm `t14_unsat_core_cache_reuse` starts RED**
  - Run: `& "Composer\tests\test_pk_wave5_t14_r2g.ps1"`

- [ ] **Step 3: Implement Flatt proof forest, `Proved`-only unsat-core keying, and `ccIncCompactSlabs`**

- [ ] **Step 4: Verify `--check-only` on `Composer.fidproj` and re-run R2G test**
  - Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache`
  - Run: `& "Composer\tests\test_pk_wave5_t14_r2g.ps1"`
  - Expected: Exit `0`, `sat: 0`, 100% PASS.

- [ ] **Step 5: Commit Task 14**
  - `git add clef/src/Clef.Compiler.Service/Verification/ Composer/tests/test_pk_wave5_t14_r2g.ps1`
  - `git commit -m "feat(cache): Flatt proof-forest LCA, Proved-only unsat-core caching, slab compaction"`

---

### Task 15: Independent `--audit-proofs` Witness Micro-Checker (`Opt 7b-audit`) & Wave 5 Final Verification Gate

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj:36-37` (register `Verification/ProofKernel/ProofWitnessChecker.clef` right after `SatDpll.clef`)
- Create: `clef/src/Clef.Compiler.Service/Verification/ProofKernel/ProofWitnessChecker.clef` (~450–550 lines, zero dependency on `Contracts/*`)
- Modify: `Composer/src/Main.clef` & `Composer/src/Pipeline.clef` (parse `--audit-proofs`, forward flag into `st`, emit `CCS8488` if any witness fails linear replay)
- Test: `Composer/tests/test_pk_wave5_t15_r2g.ps1`
- Test: `Composer/tests/test_pk_wave5_redteam.ps1`

**Interfaces:**
- Consumes: `egExplainLca`, `CutSAT` cut log, Octagon negative-cycle edge trace, CDCL 1-UIP resolution trace.
- Produces:
  - `pkAuditCongruenceWitness (eg: RelEnvStore) (lhs: int) (rhs: int) (edges: int array) (edgeCnt: int) : bool`
  - `pkAuditNegCycleWitness (relEnv: RelEnvStore) (edges: int array) (edgeCnt: int) : bool` (verifies closed cycle with exact negative sum `< 0`)
  - `pkAuditFarkasOrCutWitness (rows: int array) (rhs: int array) (mults: int array) (cnt: int) (varCnt: int) : bool` (verifies `mults[i] >= 0`, `sum mults[i]*row[i] = 0`, `sum mults[i]*rhs[i] < 0` in overflow-checked exact integer arithmetic!)
  - `pkAuditResolutionWitness (clauses: int array) (steps: int array) (stepCnt: int) : bool`

- [ ] **Step 1: Write the failing R2G test `Composer/tests/test_pk_wave5_t15_r2g.ps1`**
  - Positive tests (`Test-PassZeroSat`):
    1. `t15_audit_proofs_flag_passes_all_theories`: run `clef compile <sample> --check-only --analysis --audit-proofs` covering congruence, octagon contradiction, CutSAT LIA, and CDCL(T) — exits `0`, `sat: 0`, prints witness audit count `audited > 0, failed: 0`.
    2. `t15_audit_proofs_selfhost_composer`: `clef compile Composer/src/Composer.fidproj --check-only --analysis --no-cache --audit-proofs` exits `0` with `sat: 0` and `failed: 0`!
  - Negative test (`Test-FailClosed`):
    3. `t15_neg_corrupted_witness_rejected_ccs8488`: unit-level negative test (via `prove` / harness) passing a tampered negative-cycle or non-zero Farkas sum to `pkAudit*Witness` returns `false` (rejects with `CCS8488`).

- [ ] **Step 2: Run R2G test to confirm `--audit-proofs` starts RED**
  - Run: `& "Composer\tests\test_pk_wave5_t15_r2g.ps1"`

- [ ] **Step 3: Implement `ProofWitnessChecker.clef` and wire `--audit-proofs` in `Main.clef` & `Pipeline.clef`**
  - Ensure **zero overhead** (~0%–1%) when `--audit-proofs` is OFF (witness recording skipped unless flag active; lightweight `originMask` still runs for unsat-core caching).
  - When `--audit-proofs` is ON, every UNSAT/Proved result from E-graph, Octagon, CutSAT, and CDCL is replayed linearly; any mismatch emits **`CCS8488`** (`KernelProofRejected`).

- [ ] **Step 4: Run Final Wave 5 Delivery, Full Benchmark Comparison & Adversarial Red-Team Gate**
  - Author `Composer/tests/test_pk_wave5_redteam.ps1` attacking: tampered Farkas multipliers (negative multiplier, overflow wrap, non-zero residual column), open-path non-cycle negative-sum witness, `Refuted` vs `Proved` cache isolation under unsat cores, nonlinear Buchberger coefficient swell, and affine float quadratic overflow.
  - Run `& "Composer\build.ps1" -VerifyFixedPoint -Install` (proving `Stage2 === Stage3` SHA-256).
  - Run `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile Composer\src\Composer.fidproj --check-only --analysis --no-cache --audit-proofs` (`sat: 0`, `failed: 0`).
  - Run ALL `Composer/tests/test_*_e2e.ps1`, ALL Wave 1–5 R2G + Red-Team suites, ALL 12 Pure-Clef CI gates + `extraction-drift-gate`, AND `clef-lang-spec/build.ps1 ci`.
  - Compare final 4-run warm benchmark (avg wall ms + peak WS MB) against Baseline Step 0 and record final delta report.

- [ ] **Step 5: Commit Wave 5 & Final Verification Tag**
  - `git add clef/ Composer/`
  - `git commit -m "feat(proofkernel): Wave 5 verified (nonlinear Groebner, affine FloatGappa, unsat-core cache, --audit-proofs)"`

---

## Wave Dependency Graph

```
Wave 1 (Localized High-ROI + E-Graph Core)
  T1 (TnumVal + LinEqHash + Houdini) ─┐
  T2 (E-Graph SwissTable + CSR)  ─────┼─► T3 (SSA VarGen) ─► T4 (CC-Cache + W1 Gate)
                                      │                              │
                                      ▼                              ▼
Wave 2 (Trail Undo + Lazy Potentials / 2n Octagon)
  T5 (CcTrailSoA −1MB RSS) ──► T6 (CSR Lazy Potentials + relContradiction) ──► T7 (2n Octagon + W2 Gate)
                                                                                       │
                                                                                       ▼
Wave 3 (Hybrid LIA + Bare-Metal CDCL(T))
  T8 (CutSAT 64-var behind FM<=4) ──► T9 (Kissat 2WL CDCL + Lazy TT64) ──► T10 (Online DPLL(T) + W3 Gate)
                                                                                       │
                                                                                       ▼
Wave 4 (Relational E-Matching + Nelson-Oppen)
  T11 (Symbol Buckets + GJ + Semi-Naive + KBO + General Triggers) ──► T12 (Bidirectional Nelson-Oppen + W4 Gate)
                                                                                       │
                                                                                       ▼
Wave 5 (Algebraic Completeness + Self-Checking Witnesses)
  T13 (grevlex Groebner + Affine Float) ──► T14 (Flatt LCA + Proved Unsat-Core + Compaction) ──► T15 (--audit-proofs + Final Gate)
```
