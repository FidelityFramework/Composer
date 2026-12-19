---
name: clef-proofkernel-dev
description: >-
  Use when designing, implementing, hardening, or red-teaming the pure-Clef self-hosted
  compiler and ProofKernel (`Fidelity.PHG`, `clef/src/Clef.Arena`, `clef/src/Clef.Compiler.Service`,
  `clef/src/Clef.Core`, `Alex`, `Composer`, `Verification/Contracts/*.clef`,
  `Verification/ProofKernel/*.clef`, `Frontend/TypeChecker/*.clef`, `ClefParser.clef`,
  `PhgTypes.clef`) — enforces the 9 Cardinal Sins, proof-first zero-cost contracts on
  runtime functions, vectorized SoA PHG passes, `@spec-*` traceability pins, and
  Red-to-Green + iterative Red-Team finish loops.
---

# Pure-Clef Compiler & ProofKernel Engineering Standard

Every feature in the pure-Clef compiler (`Fidelity.PHG`, `clef`, `Alex`, `Composer`) is **ProofKernel-first, vectorized SoA, zero-runtime-cost erased, spec-traced, and fail-closed**.

## Compiler correctness and test scope

Clef is an independently developed programming language with a self-hosting compiler. The ProofKernel uses abstract interpretation and mathematical reasoning to check program properties. In this skill, Red-Team testing means constructing synthetic Clef counterexamples and valid controls to check the local compiler against `clef-lang-spec`.

For each counterexample, identify the governing rule, the expected proof judgment or diagnostic, and the compiler phase that should enforce it. Check invalid fixtures through static analysis and compilation diagnostics. If the compiler unexpectedly accepts one, record the discrepancy without executing the invalid program. Use well-defined fixtures for native execution and compare observable results with the proved claims and expected language semantics.

Keep the full delivery loop below, including every negative test, positive control, backend check and verification gate.

## 1. The Nine Cardinal Sins (Hard Invariants)

1. **Zero ProofKernel gaps:** Every new language construct (closures, generics, containers, loops, signatures, externs, arithmetic, borrows) integrates fully into `Frontend/TypeChecker`, `Baker`, `Verification/Contracts`, `Verification/ProofKernel` (T2/T3/T4), and `Alex`/`Composer` lowering. Leaving a feature unverified or unhandled in the ProofKernel is a blocking defect.
2. **Zero scalar regressions or per-call SoA projection churn:** Keep tables columnar SoA, scan with 4-wide `Simd.matchEq4` + `Bits.ctz`, reuse pooled workspaces (`ccPool`), and bundle `View.slice` column projections **once per compile** into persistent `type ... : struct` stores (`SymStore`, `FEnvStore`, `RelEnvStore`, `CcPoolStore`) with `ensure fun r -> r.Raw.Length >= ...` postconditions. Never allocate `Array.zeroCreate` or slice SoA wrappers inside per-call hot helpers.
3. **Zero spec drift:** Read the governing `clef-lang-spec/spec/*.md` chapter and `spine/NNNN-*.md` change set verbatim before editing. Cite exact spine rule keys (`rule.*`) and `CCS8xxx`/`CLEFxxxx` diagnostic codes; stop immediately on any spec or proof conflict.
4. **Zero `unrealized_conversion_cast`, zero template/erased leaks, zero `LLVM` opt smuggling:** Emitted MLIR must contain zero `unrealized_conversion_cast`, zero unmonomorphized generic templates, and zero erased `prove`/`require` symbols; keep `LLVMCodeGenLevelNone`.
5. **Zero silent fail-open fallbacks — and zero premature artificial compute budgets:** Genuine soundness boundaries — `i64` arithmetic overflow (`PK_SAFE_LIM`, `PK_SAFE_SUM`), unsupported language constructs, physical backing-store exhaustion, and *detected* cycles/matching loops — MUST transition conservatively to lattice top `⊤` (havoc all mutable/field/qFact/indexed facts, or return `impure = true` / `ProofOutcome.Unsettled`), never silent no-op or `Proved`. **HOWEVER, do NOT invent arbitrary small step/depth/conflict/round/instantiation caps** (e.g., `QF_INST_BUDGET_MAX = 8`, `CC_AUTO_MAX_STEPS = 16`, `CC_AUTO_MAX_DEPTH = 2`, `PK_CS_MAX_STEPS = 512`, `PK_CDCL_MAX_CONFLICTS = 256`, `CC_SYNTH_MAX_ROUNDS = 12`, or `depth > 12/32` on finite ASTs) just to satisfy `decreases` or defensively throttle search before a real, measured, unoptimizable bottleneck is observed. Use real structural termination measures (finite `candCnt`, `ast.Kind.Length`, monomial order, active-call cycle sets) on finite/decidable passes, and cycle/matching-loop detection specifically on genuinely non-terminating/expansive rules.
6. **Zero silent latency/RSS or `sat > 0` regressions:** Benchmark 4 warm runs of `Composer.fidproj --check-only --analysis` (wall ms + peak working set MB) before and after changes, and verify **`sat: 0`** on `--check-only --analysis --no-cache` (`saveCompileCache` skips Tier-1 warm caching whenever `SatCnt > 0`, and migrating single arrays to per-column `View<int>`s multiplies tracked array/field/disjoint entries). When converting flat strided `int array` buffers to columnar SoA, divide element capacity by column count to avoid `4x–8x` RSS blowups.
7. **Never weaken the ProofKernel to keep existing Clef code "working":** When stricter soundness (`CCS8480`, `CCS8481`, `CCS8486`, `CCS8487`, sound havoc, strict `i64` non-overflow) rejects existing Clef code or tests that lacked `decreases`, purity, definedness guards, or overflow bounds, **tighten the Clef code/tests to discharge those obligations** as proof of safety.
8. **Zero disconnected sidecar proofs & zero tautological `check`s — contract runtime compiler functions directly:** Clef contracts (`require`, `ensure`, `decreases`), top-level `prove let` / `require let` helpers, and `check cond then A else B` are **100% erased at zero runtime cost**. Attach contracts directly to runtime `let` functions with **zero magic integers** instead of unconnected toy lemmas or post-hoc Rocq `.v` tautologies. **Never write a tautological `check cond then X else X` with identical branches** — use `prove`/`require`/`ensure` to assert facts without branching, and use `check ... then ... else` only when the two branches genuinely differ. **Offload new post-hoc Rocq `.v` proof authoring** from the default RFC/feature workflow — rely on self-hosted Clef inline proofs + `spine/`/`spec/` sync + existing `clef-lang-spec` CI as a passive regression gate, and use Rocq only when explicitly requested for pre-implementation meta-theory or extracted tables.
9. **Zero "magic formatting" or operator-order workarounds for ProofKernel bugs:** A ProofKernel that discharges `r <= 2047` but fails `r < SYM_MATCH_PLAN_CAP`, discharges `-1 <= r` but fails `r >= -1`, discharges `if c then let r = f() ...` but fails `let r = if c then f() else 0`, or discharges nested `if ... else (if ... else ...)` but fails `if ... elif ... else ...` has a **kernel normalization defect**. Rearranging operators, flipping comparison operands, replacing named `let literal` constants with raw decimals, or rewriting logically identical control flow to coax a discharge is a **failure**. Always treat syntactic sensitivity between semantically identical formulas as a ProofKernel bug — fix the kernel's normalization/reasoning (and add a Red-to-Green test pinning ALL equivalent spellings), never paper over it with fragile caller formatting!

## 2. Mathematical Algorithm Reinforcement Checklist

Before writing or refactoring any ProofKernel / compiler pass:

1. **Contract every runtime helper directly:**
   - Preconditions (`require`) on indices, lengths, table capacities, and solver envelopes (e.g. `0 <= lim && lim <= PK_SAFE_LIM`).
   - Postconditions (`ensure`) on return ranges, monotonic counters, and state-bracket restoration (`CurMod`, `InContract`, `LocCnt`).
   - Termination measures (`decreases`) using **true structural measures** (`candCnt - round`, `ast.Kind.Length - depth`, subterm size, active-visited set size) — never slap an arbitrary small counter budget onto a decidable solver loop just to discharge `decreases`.
2. **Prove solver arithmetic envelopes statically:**
   - Maintain a compile-time `prove` theorem relating `PK_SAFE_LIM`, `PK_SAFE_SUM`, max Fourier-Motzkin coefficient, and `i64` bounds so internal solver arithmetic can never silently wrap.
3. **Make data structures complete by construction (never rely on unproved global coupling):**
   - Store parallel 4-wide SIMD field-key/field-name columns + sticky fail-closed overflow bits so `ccHavocFieldName` invalidates every aliased/nested field path (`b2.n`, `a.b.c.n`, `arr.[0].n`) via `Simd.matchEq4` without assuming `base ∈ fEnv`.
   - Keep `ccPoolPush`/`ccPoolRestore` covering every mutable `fEnv`/`relEnv`/`fMeta` slot (including overflow flags) with a compile-time layout `prove` invariant.
4. **Prevent sentinel collisions and cross-walker AST drift:**
   - Keep unresolved discriminants distinct from valid enum values (never let zero-initialized arena slot `0` collide with a valid `CallKind.User` without an explicit resolved-type guard).
   - Verify sibling AST walkers (`ccCheckDefinedness`, `ccEvalPred`, `ccAssumePred`, `ccHavocAssigned`, `tcExprIsImpure`, `NodeKind.Check` continuation checks) handle the same expression/statement surface via explicit coverage bitmask proofs.
5. **Preserve 3-store fact homomorphisms:**
   - Any state snapshot or frame operation (`feSnapshotMutVars`, `Contract.old`) must preserve all active fact stores consistently (`fEnv` unary bounds + `relEnv` difference edges + `linEnv` linear inequalities).
6. **Preserve zero-bit soundness on biased representations:**
   - For `LayoutKind.BitPacked` structs, raw all-zero carrier bits decode to `0 + bias = loV`; any field with `loV <> 0` (including negative-crossing-zero ranges like `-5..5`) MUST settle `ZeroInhabited = false` (`loV <> 0 || hiV < 0 || not fZi`) so `Array.zeroCreate`/`Arena.alloc` can never silently fabricate non-zero logical values.

## 3. Mandatory End-to-End Delivery Loop

Execute every phase in order. A step is done only when its completion criterion holds verbatim:

1. **Spec & Plan Alignment:** Read governing `clef-lang-spec/spec/*.md` & `spine/NNNN-*.md` clauses verbatim; design function contracts (`require`/`ensure`/`decreases`) and data layouts mathematically before touching code.
   - *Done when:* Every target `SHALL` / `rule.*` / `CLEFxxxx` / `CCS8xxx` rule has a named algorithm, contract, and layout invariant.
2. **Lock Flagship Tests RED First:** Translate every normative clause and flagship example verbatim into an executable R2G suite (`Composer/tests/test_<phase>_r2g.ps1` or `.clef` tests under `clef/tests/`), checking **both** positive acceptance (`--check-only --analysis`, clean MLIR, native compile + stdout/exit match, JSIR emit) and negative rejection (exact `CCSxxxx`/`CLEFxxxx` code in `--diag-format json`). Run it before editing compiler code.
   - *Done when:* Every new capability test fails **RED** for the exact missing capability (zero parse/harness typos).
3. **Implement Proof-First, Dogfood Completely, & Iterate with `--check-only`:** Implement compiler changes with direct `require`/`ensure`/`decreases` (plus `prove let`/`require let`) on runtime functions, vectorized SoA passes, and accurate `/// @spec-rule:` / `/// @spec-diag:` / `/// @spec-test:` `@NNNN` pins.
   - **Complete dogfooding tracker:** When migrating/dogfooding a feature into the compiler, inventory **every** target site upfront and mark each off until **0 legacy sites remain**.
   - **Check-only iteration:** Between multi-file increments, verify with fast `clef compile Composer/src/Composer.fidproj --check-only --analysis --no-cache` — **do not recompile native binaries on every increment**. Save native + 3-stage fixed-point compilation for the end.
   - **Reversible Stage-0 bootstrap:** If compiler source dogfoods a newly added lowering absent from the previously installed `clef.exe`, use a temporary `try/finally` Stage-0 bootstrap script that restores source byte-for-byte after building `clef-stage0.exe`, then run `Composer/build.ps1 -ClefExe <stage0> -VerifyFixedPoint -Install` — never leave degraded workarounds in source.
   - *Done when:* `Composer/build.ps1 -VerifyFixedPoint -Install` proves `Stage2 === Stage3` SHA-256 and `clef compile Composer/src/Composer.fidproj --check-only --analysis --no-cache` exits `0` with `sat: 0` and all contracts proved.
4. **Green Full Verification Matrix & Traceability:** Run the new R2G suite, relevant `Composer/tests/test_*_e2e.ps1` suites, `clef-lang-spec/build.ps1 ci`, `extraction-drift-gate`, affected Pure-Clef runners in `clef-lang-spec/theories/runners.json` (`13` active verification suites: `composer-selfhost-fixedpoint`, `clef-t2-t3-t4-r2g-scorecard`, `clef-stage6-adversarial`, `clef-kernel-hardening`, `clef-rocq-clef-duel`, `clef-core-parity`, `alex-boundary-gate`, `composer-samples-gate`, `composer-jsir-e2e`, `composer-cpu-vs-jsir-diff`, `barewire-tests`, `farscape-c-tests`, `farscape-jsir-tests`), and `dotnet fsi --nologo --exec clef-lang-spec/scripts/trace-impl.fsx -- --write-matrix --require-pins`. Tighten any pre-existing tests lacking genuine obligations (Cardinal Sin #7).
   - *Done when:* 100% of targeted E2E suites, CI gates, and `trace-impl.fsx` (`0` warnings, `0` errors) exit `0`.
5. **Iterative Adversarial Red-Team Finish Loop:** Author adversarial tests attacking:
   - Nested/multi-hop/aliased interactions (e.g., `while` inside `for` calling nested/indirect closures, multi-hop alias/borrow chains, `a.b.c.n` nested record aliases, match-pattern shadowing, generic/lambda/inferred paths);
   - Real cycle/divergence traps & genuine soundness boundaries (actual cyclic mutual lemmas, self-triggering cyclic quantifier matching loops, expanding non-KBO rewrites, `i64` overflow envelopes, and physical store growth/boundary transitions) — **never** write negative tests asserting that valid acyclic proofs fail an artificial compute cap;
   - Reversed short-circuit guards, bare `check ... else` in `if`/`match`/`lambda`, transitive impure helpers (`Console.*`, `Array.blit`, record/array mutators), unbounded `+`/`-`/`*`/unary `-` wraparound;
   - Positive soundness-preserving cases proving zero false regressions.
   Fix every lifted issue, rebuild the 3-stage fixed point, and run a **fresh** adversarial round until a fresh round lifts **0 new issues**.
   - *Done when:* Fresh Red-Team round passes 100% with 0 new issues, followed by 3-stage fixed point + all E2E + CI gates green.
6. **Warm Benchmark & Forensic Post-Mortem:** Run 4 warm iterations of `Composer.fidproj --check-only --analysis` (avg ms + peak WS MB). For every bug or near-miss encountered during the phase, document why compiler proofs did not catch it and install a structural contract/invariant so the entire bug class cannot recur.
   - *Done when:* Warm benchmark recorded without unexplained regressions and every bug class has a structural fix.
