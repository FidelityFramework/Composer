# Tier 1 & Tier 2 Proof-Folding, Zero-Alloc & Speedup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut Cold `--no-cache` verification latency on `Composer.fidproj` (`contracts = 1,969 ms`, total `2,828 ms`) by **2×–3×** and Cold Peak RSS (`1,718 MB`) by **~65–75%** through zero-soundness-risk Tier-1/Tier-2 proof folding, pre-compiled contract summaries, zero-alloc scratch reuse, and optional Zone-B sharded parallelism—with **per-strategy ablation switches and measured ON/OFF telemetry** so any low-ROI or regressing optimization can be removed cleanly in one revert.

**Architecture:** All new Tier-1/Tier-2 folding logic lives in one cohesive module (`clef/src/Clef.Compiler.Service/Verification/Contracts/Tier12Folding.clef`) gated behind a 1-word runtime bitmask (`TcFlagSlot.FoldMask`, default `0xFF`, CLI `--fold-mask <int>`). Every optimization plugs into existing passes (`IncrementalCache.clef`, `ExprAndPredChecker.clef`, `EvalAndAssume.clef`, `EMatchAndAuto.clef`, `EnvAndState.clef`) via 2–6 line hook calls, enabling exact single-bit A/B ablation without code edits and trivial single-commit removal if an optimization fails its Keep/Drop threshold.

**Tech Stack:** Pure Clef self-hosted compiler (`Fidelity.PHG`, `Clef.Compiler.Service`, `Composer`), `Arena.create`/`Arena.alloc`/`Arena.reset` intrinsics (`Clef.Core/ViewsAndMemory.clef`), PowerShell ablation & R2G/Red-Team test harnesses, `clef-lang-spec/build.ps1 ci`.

**Spec:**
- `C:\wk\ClefWorkspace\clef-lang-spec\spec\erasable-contracts.md` (§3–§7, tri-state `Proved`/`Refuted`/`Unsettled`, zero-runtime-cost contracts, `CCS8480..CCS8489`, `CCS8350`)
- `C:\wk\ClefWorkspace\clef-lang-spec\spec\obligation-elision-and-bootstrap.md` (obligation discharge soundness, 3-stage fixed-point bootstrap)
- `C:\wk\ClefWorkspace\clef-lang-spec\spec\backend-lowering-architecture.md` (Zone A pure compiler core, zero reflection, zero external solver subprocesses)

## Global Constraints

1. **Zero soundness regressions (fail-closed always):** Every folding/pruning optimization MUST be a sound implication or exact equivalence; `--audit-proofs` MUST pass with `failed: 0` and `sat: 0` on `Composer.fidproj`, and all 20 existing Wave 1–5 R2G + Red-Team suites + 8 E2E suites + 4 Pure-Clef CI gates + `clef-lang-spec ci` MUST stay 100% green.
2. **Inline contracts on runtime code:** Every new helper in `Tier12Folding.clef` carries direct `require`/`ensure`/`invariant`/`decreases` contracts verified by `--check-only --analysis --no-cache` (no new post-hoc Rocq `.v` files).
3. **Strict ablation & Keep/Drop discipline:** Every strategy (Tasks 1–8) is controlled by a dedicated bit in `TcFlagSlot.FoldMask` (`--fold-mask <int>`). After implementing each task, run `Composer/tests/bench_tier12_ablation.ps1` (median of 3 uncontended runs, bit ON vs bit OFF) and record exact deltas into the Value & Removal Ledger below. **Mandatory Drop Rule:** If a strategy yields `< 3%` `contracts` speedup AND `< 5%` Cold RSS reduction while adding `> 200 LOC` (or causes any latency/RSS regression), **remove or disable it before moving to the next wave**.
4. **Zone A purity (`AGENTS.md`):** `Clef.Compiler.Service` stays 100% pure, deterministic, and single-threaded. Any multi-core orchestration (Task 8) lives exclusively in Zone B (`Composer.Core.CompilationOrchestrator` / `Composer.Hosting.HostPlatform`) and MUST produce bit-identical `phgObs`, `phgCts`, and fixed-point SHA-256 outputs.
5. **No pre-existing dirty file reverts:** Preserve all pre-existing unstaged edits in `clef`, `Composer`, and `Fidelity.PHG`.
6. **Cardinal Sin #9:** Never rely on operator-order workarounds; pin all 4 comparison orientations (`<`, `<=`, `>`, `>=`) in every folding test.

## Baseline & Value/Removal Ledger (Measured Wave 5 Reference)

> **Baseline (Wave 5 Installed, `SHA-256 = DB92F4F8E37225365AA0659B2CED7FFBA2614CD1E302BE2C95D6145232DFAF1E`):**
> - Cold wall (`--no-cache`): **`2,828 ms`** (`load=31`, `lex=63`, `parse=78`, `check=250`, `phg=156`, **`contracts=1,969 ms`**, `ntu=234`)
> - Cold Peak RSS: **`1,718.2 MB`**
> - Audit (`--no-cache --audit-proofs`): **`2,805 ms`**, `audited: 170, failed: 0`, `sat: 0`
> - Warm wall (cached runs 3–4): **`75.0 ms`**, Warm RSS: **`123.3 MB`**
> - Discharged obligations: **`16,260 / 43,373`** (`0` violated); Proved contracts: **`26,241 / 26,248`** (`24,202 T2`, `2,039 T3`, `0 T4`); Cache hits: **`4,638`**; `sat: 0`

| Bit | Mask | Task / Strategy | Target `Δcontracts` | Target `ΔRSS` | Max LOC Budget | Keep Threshold | Removal Surface | Measured `Δcontracts` | Measured `ΔRSS` | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| — | `0x00` | Task 0: Harness + `FoldMask` | `0 ms` | `0 MB` | ~120 | Infra | 1 slot + CLI arg | `0 ms` (`2,047 ms`) | `0 MB` (`1,733.5 MB`) | **DONE** |
| 0 | `0x01` | Task 1: Zero-Alloc `ArithStk` + `Arena.reset` | `-200..-350 ms` | `-1,000..-1,300 MB` | ~220 | `>= 5%` time OR `>= 15%` RSS | `CcPoolStore` + `ccEvalArith` | **`-250 ms (-12.2%)`** | **`-972.8 MB (-56.1%)`** | **KEEP** |
| 1 | `0x02` | Task 2: Pre-Interned `TokHash` + Dense Local IDs | `-150..-250 ms` | `~0 MB` | ~200 | `>= 4%` `contracts` | `CcPoolStore.TokHash` + `ccTokHash` | `-31 ms (-1.8%)` | `+18.4 MB` (`TokenSoA.Hash`) | **DROPPED** (`< 4%` keep rule; kept 3-line zero-alloc `pkKeyHash` Var fast path) |
| 2 | `0x04` | Task 3: 2-Bit AST Summary + Epoch Dead-Branch | `-250..-400 ms` | `-80..-120 MB` | ~180 | `>= 5%` `contracts` | `Tier12Folding` + 2 hooks | `-16 ms (-0.9%)` | `+0.7 MB` | **DROPPED** (`< 5%` keep rule; also exposed `Neq` epoch omission) |
| 3 | `0x08` | Task 4: Leaf-First Conjunction Folding | `-200..-350 ms` | `-60..-100 MB` | ~160 | `>= 5%` `contracts` | `EMatchAndAuto.clef` (~115 LOC) + 1 hook | `-16 ms (-0.9% stacked on T1)` | `+4.6 MB` stacked | **DROPPED** (`< 5%` keep rule AND bypassed `ccThmLookup` breaking Wave 1 T4 & Wave 5 T14 theorem-cache reuse tests) |
| 4 | `0x10` | Task 5: Bounds-Envelope + Endpoint + SoA Folding | `-300..-450 ms` | `-100..-150 MB` | ~280 | `>= 6%` `contracts` | `Tier12Folding` + 3 hooks | `+31 ms (+1.8%)` | `+0.1 MB` | **DROPPED** (`+1.8%` slower; `BoundsEnv` probe overhead on 27k pending sites > folding win) |
| 5 | `0x20` | Task 6: Pre-Compiled `FnContractSummary` + Call Fold | `-400..-600 ms` | `-150..-200 MB` | ~320 | `>= 8%` `contracts` | `Tier12Folding` + 2 hooks | `+32 ms (+1.9%)` | `0.0 MB` | **DROPPED** (`+1.9%` slower; Task 4 `LeafConjFast` already handles leaf `require` in O(1)) |
| 6 | `0x40` | Task 7: Linear-Transfer + eBPF Join Subsumption | `-100..-200 ms` | `-20..-50 MB` | ~240 | `>= 3%` `contracts` (strict!) | `Tier12Folding` + 2 hooks | _N/A (pruned)_ | _N/A_ | **DROPPED** (redundant with existing `ccRecordCallRetEnsure`; Tasks 5/6 proved extra envelope caches regress `+1.8%` on hotter paths) |
| 7 | `0x80` | Task 8: Zone-B Sharded Parallel (`--jobs N`) | `-2.5×..-4×` wall | `+150 MB` | ~260 | `>= 30%` Cold wall at `N=4` | `CompilationOrchestrator` + `Main` + `HostPlatform` + `IncrementalCache` shard filter | **`-851 ms (-33.1% Cold wall @N=4; -1,139 ms / -39.8% vs mask 0; -62.4% contracts)`** | **`633.0 MB` parent RSS (`-63.6%` vs mask 0)** | **KEEP** (clears `>= 30%` Keep rule; bit-exact `16248/43540` & `26287/26294`; `173/0` audit; Zone A 100% pure) |

### Final Installed Leave-One-Out Ablation Matrix (`Composer.fidproj`, med3 uncontended, installed fixed-point `SHA-256 = FAD3C65262C955459235EBE91A3B8261BD297692318721A87F86D0ADE0C185C4`)

| Config | Cold Wall (med) | Contracts (med) | Parent Peak RSS (med) | Discharged | Contracts Proved | Cache Hits | Sat | Audit (ok/fail) |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| Wave-5 Baseline (pre-plan) | `2,828 ms` | `1,969 ms` | `1,718.2 MB` | `16260/43373` | `26241/26248` | `4,638` | `0` | `170/0` |
| `mask=0` (`--jobs 1`, All OFF) | `2,859–3,920 ms` | `1,953–2,718 ms` | `1,738.2 MB` | `16214/43506` | `26212/26219` | `4,656` | `0` | `170/0` |
| `mask=1` (`--jobs 1`, Task 1 ON) | `-229..-251 ms` | **`-12.0%` (`-234..-327 ms`)** | **`763.9 MB` (`-974.3 MB / -56.1%`)** | `16214/43506` | `26212/26219` | `4,656` | `0` | `170/0` |
| `mask=255` (`--jobs 1`, Default) | `2,759 ms` | **`-13.2%` vs mask 0** | **`764.0 MB` (`-974.2 MB / -56.0%`)** | `16214/43506` | `26212/26219` | `4,656` | `0` | `170/0` |
| `mask=128` (`--jobs 4`, Task 8 only) | `2,214 ms` | `984 ms` | `956.9 MB` (`-44.9%`) | `16214/43506` | `26212/26219` | _unprinted_ | `0` | _—_ |
| **`mask=255` (`--jobs 4`, Task 1 + Task 8)** | **`1,672 ms` (`-39.4%` vs `jobs=1`, `-40.9%` vs Wave-5)** | **`750 ms` (`-61.9%` vs Wave-5)** | **`643.3 MB` (`-63.0%` vs mask 0)** | **`16214/43506`** | **`26212/26219`** | **`4,239`** | **`0`** | **`173/0`** |

## Review Focus (Top 5 Soundness & Regression Failure Modes)

1. **Stale Bounds Envelope Across Index/Array Mutation or Branch Exit (Task 5):** Proving `a.[i]` safe before `i <- i + 1` or inside a `then` branch MUST NEVER discharge `a.[i]` after the mutation or in the `else`/post-`if` continuation. Every envelope entry MUST invalidate on `feDropVarCore`, `feInvalidateArrayWrite`, and `ccPoolPop`.
2. **Stale Call-Site Precondition Fold Across Mutated Argument or Side-Effecting Callee (Task 6):** Caching `require (0 <= x && x < n)` at call #1 MUST NEVER replay at call #2 if `x` or `n` was mutated in between (or shadowed by a nested `let x = ...`), even inside loops. Cache key MUST include `(varMutEpoch(arg0), varMutEpoch(arg1), scopeDepth)`.
3. **False Dead-Branch / Pure-Subtree Skip on Mutating or Throwing/Violating Branch (Task 3):** Skipping `ccCheckExpr` on an `if` branch is ONLY sound when `HasOblOrContract = 0 && HasMut = 0` AND `not (isRetPos && ensCnt > 0)`. A branch that mutates a local/field MUST still run havoc/join, and a branch containing division, array indexing, or any callee with `require` MUST set `HasOblOrContract = 1`.
4. **Short-Circuit & Definedness Inversion in Leaf-First Conjunction Folding (Task 4):** In `x <> 0 && (10 / x > 0)`, the right conjunct relies on the left conjunct both for definedness (`CCS8481`) and truth. Leaf-first folding MUST evaluate strictly left-to-right and stop/assume left before checking right—never reorder or skip `ccCheckDefinedness`.
5. **Unsound Subsumption Widening or Cross-Function Arena Aliasing (Tasks 1 & 7):** `Arena.reset` in Task 1 MUST ONLY reset transient scratch views that never escape into persistent `phgObs`/`phgCts`/`fnCache`/`ccPool.Thm`; and Task 7 eBPF-style join subsumption MUST require exact inclusion ($[\text{lo}_k, \text{hi}_k] \subseteq [\text{lo}_{\text{prev}}, \text{hi}_{\text{prev}}]$) on *all* live variables referenced by `ensList` with zero unverified relational dependencies—never approximate or widen.

---

## File Structure & Responsibility Map

| File | Role | Tasks |
| --- | --- | --- |
| `Fidelity.PHG/src/Fidelity.PHG/PhgTypes.clef` | Add `TcFlagSlot.FoldMask = 11` | Task 0 |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/Tier12Folding.clef` | **New dedicated module:** all folding data structures, bounds envelope, pre-compiled contract summaries, AST 2-bit summary, leaf-first sweeper, linear transfer & join subsumption | Tasks 0, 3, 4, 5, 6, 7 |
| `clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj` | Register `Tier12Folding.clef` right after `EnvAndState.clef` | Task 0 |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef` | Add pooled `ArithStk`, `FnScratchArena`, `TokHash`, `VarMutEpoch`, and fold-envelope fields to `CcPoolStore` / `FEnvStore` + CoW rollback hooks | Tasks 1, 2, 5, 6 |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef` | Replace recursive `Array.zeroCreate 8` in `ccEvalArith` with `ArithStk`, use `ccTokHash` + dense local lookup, hook linear transfer summary | Tasks 1, 2, 7 |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/EMatchAndAuto.clef` | 1 hook at top of `ccEvalPred` for leaf-first conjunction folding | Task 4 |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/ExprAndPredChecker.clef` | Thin hooks at `Block`, `If`, `Index`/`AssignIdx`, `Call`, and `Match` return ensures | Tasks 3, 5, 6, 7 |
| `clef/src/Clef.Compiler.Service/Verification/Contracts/IncrementalCache.clef` | Pre-pass calls (`ccBuildAstOblSummary`, `ccBuildFnContractSummaries`), per-function `Arena.reset`, and shard filter (`shardIdx`/`shardCnt`) | Tasks 1, 2, 3, 6, 8 |
| `Composer/src/CLI/Main.clef` & `Composer/src/Core/CompilationOrchestrator.clef` | Parse `--fold-mask <int>` and `--jobs <N>` / `--internal-check-shard k/N`; Zone-B shard orchestration & deterministic merge | Tasks 0, 8 |
| `Composer/tests/bench_tier12_ablation.ps1` | Automated median-of-3 uncontended benchmark & single-bit ablation runner | Tasks 0, 9 |
| `Composer/tests/test_t12_fold_t1..t8_r2g.ps1` & `test_t12_fold_redteam.ps1` | Locked Red-to-Green + adversarial Red-Team suites per wave | Tasks 1–8 |

---

## Wave 0 — Telemetry, Ablation Bitmask & Keep/Drop Harness

### Task 0: Ablation Bitmask (`FoldMask`), `Tier12Folding.clef` Skeleton & Benchmark Harness

**Files:**
- Modify: `Fidelity.PHG/src/Fidelity.PHG/PhgTypes.clef:488-500`
- Create: `clef/src/Clef.Compiler.Service/Verification/Contracts/Tier12Folding.clef`
- Modify: `clef/src/Clef.Compiler.Service/Clef.Compiler.Service.fidproj:37-42`
- Modify: `Composer/src/CLI/Main.clef`, `Composer/src/Core/CompilationOrchestrator.clef`, `Composer/src/CLI/ToolsCli.clef`
- Create: `Composer/tests/bench_tier12_ablation.ps1`

**Interfaces:**
- Produces:
  - `TcFlagSlot.FoldMask = 11` (in `sym.Raw.[tcFlagIdx TcFlagSlot.FoldMask]`, default `255` = `0xFF`)
  - `FOLD_BIT_ARITH_STK = 1`, `FOLD_BIT_TOK_HASH = 2`, `FOLD_BIT_DEMAND_BRANCH = 4`, `FOLD_BIT_LEAF_CONJ = 8`, `FOLD_BIT_BOUNDS_ENV = 16`, `FOLD_BIT_CALL_SUMMARY = 32`, `FOLD_BIT_TRANSFER_SUBSUME = 64`, `FOLD_BIT_PARALLEL = 128`
  - `ccFoldEnabled (sym: SymStore) (bit: int) : bool` (`(sym.Raw.[tcFlagIdx TcFlagSlot.FoldMask] &&& bit) <> 0`)
  - CLI option `--fold-mask <int>` on `clef compile` (passes through `FrontendPipelineOptions.FoldMask`)

- [ ] **Step 1: Add `TcFlagSlot.FoldMask = 11` and `Tier12Folding.clef` skeleton**
  Add `FoldMask = 11` to `TcFlagSlot` (within `tcFlagIdx`'s proven `0..15` range), create `Tier12Folding.clef` with all 8 `FOLD_BIT_*` constants, `ccFoldEnabled`, and `prove fold_bits_disjoint`, and register `Verification/Contracts/Tier12Folding.clef` in `Clef.Compiler.Service.fidproj` right after `EnvAndState.clef`.
- [ ] **Step 2: Wire `--fold-mask <int>` in `Main.clef`, `CompilationOrchestrator.clef`, and `ToolsCli.clef`**
  Default `foldMask = 255`. When `--fold-mask <n>` is passed on CLI, parse non-negative integer via `parseIntStr` (fail with usage code `2` on invalid input), bypass Tier-1 cache if `foldMask <> 255`, and store `sym.Raw.[tcFlagIdx TcFlagSlot.FoldMask] <- opts.FoldMask`.
- [ ] **Step 3: Create `Composer/tests/bench_tier12_ablation.ps1`**
  Accept `-ClefExe`, `-Masks @(255, 0, ...)`, `-Runs 3`. For each mask, run `Composer.fidproj --check-only --analysis --timings --no-cache --fold-mask <m>` 3 times uncontended, capturing median `total ms`, `contracts ms`, `PeakWorkingSet64 MB`, `obligations discharged`, `contracts proved`, `cache hits`, `sat`, plus 1 `--audit-proofs` run (`audited/failed`), and print a copy-ready Markdown table comparing each mask against baseline.
- [ ] **Step 4: Build `clef-dev.exe` and capture locked Wave-0 baseline**
  Run: `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile C:\wk\ClefWorkspace\Composer\src\Composer.fidproj -o C:\wk\ClefWorkspace\Composer\.artifacts\clef-dev.exe --no-cache`
  Run: `& C:\wk\ClefWorkspace\Composer\tests\bench_tier12_ablation.ps1 -ClefExe C:\wk\ClefWorkspace\Composer\.artifacts\clef-dev.exe -Masks @(255, 0)`
  Expected: Identical timings for `255` and `0`, `sat: 0`, `audited: 170, failed: 0`.

---

## Wave 1 — Memory & Zero-Alloc Core (RSS & Hot-Lookup Foundation)

### Task 1 (Strategy 5): Zero-Alloc `ccEvalArith` Depth-Indexed Stack & Per-Function `Arena.reset` Scratch

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef` (`CcPoolStore`, `ccPoolStoreCreate`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef:1729-2290` (`ccEvalArith`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/IncrementalCache.clef:1645-1775` (per-function `Arena.reset`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/ExprAndPredChecker.clef` (top 10 hot `Array.zeroCreate 8/16/64` sites inside `NodeKind.Index`, `NodeKind.If`, `NodeKind.Call`, `NodeKind.Let`)
- Test: `Composer/tests/test_t12_fold_t1_r2g.ps1`

**Interfaces:**
- Consumes: `Arena.create`, `Arena.alloc`, `Arena.reset` (`Clef.Core/ViewsAndMemory.clef`); `ccFoldEnabled sym FOLD_BIT_ARITH_STK`
- Produces:
  - `CcPoolStore.ArithStk: int array` (`36 * 8 = 288` ints: `depth * 16` = left slot `0..7`, right slot `8..15` for `0 <= depth <= 16`)
  - `CcPoolStore.FnScratch: Arena` (512 KB per-function transient arena, reset via `Arena.reset ccPool.FnScratch` before each function `fi` in `checkContractsIncremental`)
  - `ccEvalArithPooled (nid: int) ... (arithStk: int array) (outOff: int) (depth: int) : unit` (writes into `arithStk.[outOff .. outOff+7]` with **zero `Array.zeroCreate`**!)

- [ ] **Step 1: Lock `Composer/tests/test_t12_fold_t1_r2g.ps1` RED**
  Tests:
  1. `t1_deep_nested_arith_16_levels`: deeply nested arithmetic expression `(a+b)*(c-d) + (e/f) + arr.[i+j]` checking exact interval bounds (verifies no depth-slot aliasing in `ArithStk`).
  2. `t1_multi_fn_arena_reset_no_cross_fn_corruption`: 20 functions in one file exercising `Index`, `If`, `Call`, `Prove` sequentially and verifying zero cross-function memory corruption (Review Focus #5).
  3. `t1_composer_cold_rss_drop`: asserts Cold Peak RSS on `Composer.fidproj` with `--fold-mask 1` is at least **400 MB lower** than `--fold-mask 0` (locks RED before implementation!).
- [ ] **Step 2: Run R2G test and confirm `t1_composer_cold_rss_drop` fails RED**
- [ ] **Step 3: Implement `ArithStk` + `FnScratch` (`Arena.reset`)**
  1. Add `ArithStk` (`Array.zeroCreate 320`) and `FnScratch` (`Arena.create 65536`) to `CcPoolStore`.
  2. Implement zero-alloc `ccEvalArithInto` writing to `(buf: int array, baseOff: int)` using `arithStk.[(depth + 1) * 16]` and `arithStk.[(depth + 1) * 16 + 8]` for unary/binary child bounds (with `prove arith_stk_disjoint` proving `(depth + 1) * 16 + 15 < 320` for `0 <= depth <= 16`). Keep `ccEvalArith` as a thin wrapper that dispatches to `ccEvalArithInto` when `FOLD_BIT_ARITH_STK` is enabled (and falls back to original path when bit is 0 for exact A/B ablation!).
  3. Convert the highest-frequency transient arrays in `ExprAndPredChecker.clef` (`iB`, `wValB`, `cReqs`, `cEnss`, `cCnts`, `subP`, `subA`, `mv`, `locVarsT`, `locVarsE`) and `EMatchAndAuto.clef` (`flatC`, `thmKey`) to fixed reusable slices in `CcPoolStore` / `FnScratch` (never escaping past the function boundary), resetting `Arena.reset ccPool.FnScratch` at the top of each function in `checkContractsIncremental`.
- [ ] **Step 4: Compile `clef-dev.exe`, run `test_t12_fold_t1_r2g.ps1`, and run A/B ablation (`--fold-mask 1` vs `0`)**
  Run: `& C:\wk\ClefWorkspace\Composer\tests\bench_tier12_ablation.ps1 -ClefExe C:\wk\ClefWorkspace\Composer\.artifacts\clef-dev.exe -Masks @(0, 1)`
  Record `Δcontracts ms` and `ΔCold RSS MB` in the Value Ledger. **Gate:** PASS iff `t1` 3/3 PASS, `sat: 0`, `--audit-proofs` `failed: 0`, and meets Keep threshold (`>= 5%` time OR `>= 15%` RSS).

---

### Task 2 (Strategy 6): Pre-Interned Token Hashes (`TokHash`) & Dense Per-Function Local Var Lookup

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef` (`CcPoolStore.TokHash`, `ccTokHash`, `feFindFast`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/IncrementalCache.clef` (1-pass `ccPrecomputeTokHashes` before function loop)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef`, `ExprAndPredChecker.clef`, `DefinednessAndEnsures.clef`, `EMatchAndAuto.clef` (route hot `ccHashSlice src (tokStart tok nt) (tokLen tok nt)` calls through `ccTokHash`)
- Test: `Composer/tests/test_t12_fold_t2_r2g.ps1`

**Interfaces:**
- Consumes: `TokenSoA` (`Kind`, `Start`, `Len`), `ccFoldEnabled sym FOLD_BIT_TOK_HASH`
- Produces:
  - `ccPrecomputeTokHashes (src: int array) (tok: TokenSoA) (tokCnt: int) (outHash: int array) : unit` (computes FNV-1a ONCE for every `TokenKind.Ident` token `0 .. tokCnt-1`!)
  - `ccTokHash (src: int array) (tok: TokenSoA) (tokHash: int array) (ti: int) : int` (`if ti >= 0 && ti < tokHash.Length && tokHash.[ti] <> 0 then tokHash.[ti] else ccHashSlice src (tokStart tok ti) (tokLen tok ti)`)
  - `feFindO1` open-addressed 512-slot hash index inside `FEnvStore` (or dense `tokHash -> feIdx` 256-entry direct-mapped cache cleared on `feDropVarCore`/`ccPoolRestore`) so `feFind` stops doing linear scans over `fEnv.Var.KeyH.[0..VarCnt-1]`!

- [ ] **Step 1: Lock `Composer/tests/test_t12_fold_t2_r2g.ps1` RED**
  Tests:
  1. `t2_hash_parity_identical_to_ccHashSlice`: verifies `ccTokHash` produces bit-exact hashes for short, long, accented/underscore, and shadowed identifiers across 50-var functions.
  2. `t2_shadowed_let_and_branch_rollback_cache_coherent`: nested `let x = ...` shadowing + `if` rollback verifies dense `feFindO1` cache never returns stale `feIdx`.
  3. `t2_ablation_parity_obligations_exact`: asserts `--fold-mask 3` produces exact same `obligations discharged` and `contracts proved` counts on `Composer.fidproj` as `--fold-mask 1`.
- [ ] **Step 2: Implement `ccPrecomputeTokHashes`, `ccTokHash`, and `feFindO1` direct-mapped index**
  1. Allocate `tokHash : int array` once in `checkContractsIncremental` (`st.[StateSlot.TokCnt]`, ~1 MB for `Composer`), populate all `TokenKind.Ident` tokens in one tight loop (~2 ms), store reference in `ccPool.TokHash`.
  2. Add direct-mapped 256-entry `(keyH -> feIdx + 1)` acceleration inside `feFind` (updated on `feFindOrAdd`, invalidated on `ccPoolRestore`/`feReset` in O(1) via a 1-int generation stamp!).
  3. Route hot `ccHashSlice` identifier lookups in `EvalAndAssume.clef`, `ExprAndPredChecker.clef`, `DefinednessAndEnsures.clef`, and `EMatchAndAuto.clef` through `ccTokHash`.
- [ ] **Step 3: Compile `clef-dev.exe`, run `test_t12_fold_t2_r2g.ps1`, and run A/B ablation (`--fold-mask 3` vs `1`)**
  Record `Δcontracts ms` and `ΔRSS` in the Value Ledger. **Keep threshold:** `>= 4%` `contracts` reduction.

---

## Wave 2 — Fast-Path Pruning & Leaf-First Conjunction Folding

### Task 3 (Strategy 3): 2-Bit Bottom-Up AST Summary & Epoch-Gated Dead-Branch Folding

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/Tier12Folding.clef` (`ccBuildAstOblSummary`, `ccAstHasOblOrContract`, `ccAstHasMut`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/IncrementalCache.clef` (call `ccBuildAstOblSummary` once; skip pure zero-obligation/zero-contract functions when `ensCnt = 0 && reqCnt = 0`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/ExprAndPredChecker.clef:1298-1405` (`NodeKind.If` branch skip + epoch-gated `feHasOctagonNegCycle` / `ccCheckLiaUnsatCurrent`)
- Test: `Composer/tests/test_t12_fold_t3_r2g.ps1`

**Interfaces:**
- Consumes: `AstSoA`, `ex: int array`, `sym: SymStore`, `ccFoldEnabled sym FOLD_BIT_DEMAND_BRANCH`
- Produces:
  - `CcPoolStore.AstSummary: int array` (`astCnt` ints; bit `0` = `HasOblOrContract`, bit `1` = `HasMut`)
  - `ccBuildAstOblSummary (ast: AstSoA) (ex: int array) (sym: SymStore) (astCnt: int) (outSum: int array) : unit` (bottom-up over `0 .. astCnt-1` or memoized DFS; marks `Index`/`AssignIdx`/`Slice`/`Binop(Div|Mod)`/`Call(User with req|ArrZero|ArrCreate|ViewSlice|Proof*|Trace*|Dist*)`/`Require`/`Ensure`/`Prove`/`Check`/`Invariant`/`Decreases`/`EnumCast` as `bit 0 = 1`, and `AssignVar`/`AssignField`/`AssignIdx`/mutating calls as `bit 1 = 1`!)
  - Epoch-gated dead-branch check helper `ccCheckBranchDeadEpoch (fEnv) (relEnv) (fMeta) (varMutBefore) (relMutBefore) (linMutBefore) : bool`

- [ ] **Step 1: Lock `Composer/tests/test_t12_fold_t3_r2g.ps1` RED**
  Tests:
  1. `t3_pure_branch_skip_preserves_div_and_index_errors`: negative tests confirming `if c then 10 / 0 else 1` (`CCS8350`), `if c then arr.[-1] else 0` (`CCS8350`), and `if c then calleeWithReq (-1) else 0` (`CCS8482/3`) are **NEVER** skipped!
  2. `t3_mutating_branch_never_skips_havoc` (Review Focus #3): `let mutable x = 5; if c then x <- -1; prove (x >= 0)` MUST STILL FAIL (`CCS8483`)!
  3. `t3_ret_pos_ensure_never_skipped`: `ensure fun r -> r >= 0; if c then -1 else 1` MUST STILL FAIL (`CCS8482`)!
  4. `t3_epoch_gated_dead_branch_still_catches_octagon_and_lia`: dead `if` branch where `condN` creates an Octagon negative cycle or LIA contradiction still marks `tDead = true` and proves `ex falso` inside the dead branch!
- [ ] **Step 2: Implement `ccBuildAstOblSummary`, pure-branch skip, and `ccCheckBranchDeadEpoch`**
  1. Populate `outSum` in O(`astCnt`) (~2 ms) inside `Tier12Folding.clef`.
  2. In `ExprAndPredChecker.clef:NodeKind.If`:
     - If `ccFoldEnabled sym FOLD_BIT_DEMAND_BRANCH` and `not (isRetPos && ensCnt > 0)` and `astSum.[thenN] = 0` (neither `HasOblOrContract` nor `HasMut`): skip `ccPoolPush`/`ccAssumePred`/`ccCheckExpr` for `thenN` (same for `elseN`).
     - When checking `tDead`/`eDead`, snapshot `varCnt`/`varOvf`, `RelMutSeq`, `LinMutSeq` before `ccAssumePred`; ONLY call `feHasOctagonNegCycle` if `RelMutSeq` changed, and ONLY call `ccCheckLiaUnsatCurrent` if `LinMutSeq` changed or a variable occurring in `linEnv` tightened!
- [ ] **Step 3: Compile `clef-dev.exe`, run `test_t12_fold_t3_r2g.ps1`, and run A/B ablation (`--fold-mask 7` vs `3`)**
  Record `Δcontracts ms`, `ΔRSS`, and verify exact parity of `obligations discharged` and `contracts proved` (`--audit-proofs` `failed: 0`). **Keep threshold:** `>= 5%` `contracts` reduction.

---

### Task 4 (Strategy 4): Leaf-First Conjunction Folding (Bypassing `ccThmComputeKey` on Trivial Conjunctions)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/Tier12Folding.clef` (`ccEvalLeafOrderFast`, `ccEvalLeafConjFast`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EMatchAndAuto.clef:2489-2536` (`ccEvalPred`)
- Test: `Composer/tests/test_t12_fold_t4_r2g.ps1`

**Interfaces:**
- Consumes: `ccEvalArithInto` (Task 1), `feCheckRelLe`, `ccFoldEnabled sym FOLD_BIT_LEAF_CONJ`
- Produces:
  - `ccEvalLeafOrderFast (nid: int) (src: int array) (tok: TokenSoA) (ast: AstSoA) (fEnv: FEnvStore) (relEnv: RelEnvStore) (fMeta: int array) (arithStk: int array) (subParamH: int array) (subArgNode: int array) (subCnt: int) : int`
    - Handles `<`, `<=`, `>`, `>=`, `=`, `<>` over simple arithmetic leaves (`Int`, `Var`, `ArrLength`, `Field(EnumMember)`, `Var +/- Const`) directly against `fv.Lo`/`fv.Hi` and direct 1-hop `relEnv.Edge` / `feCheckRelLe`—**zero allocation, zero `ccThmComputeKey`, zero T3 tactics**!
    - Returns `Proved`, `Refuted`, or `Unsettled` (fail-closed on any division/mod/call/complex subexpr!).
  - `ccEvalLeafConjFast (nid: int) ... : int`:
    - Recursively sweeps left-to-right over `&&` trees (`depth <= 12`).
    - If every leaf returns `Proved`, returns `ProofOutcome.Proved` immediately!
    - If any leaf returns `Refuted` (and all prior leaves had zero unguarded div/mod—Review Focus #4!), returns `ProofOutcome.Refuted`!
    - Otherwise returns `Unsettled` so `ccEvalPred` falls through to `ccThmComputeKey` + `ccEvalPredTactics` (which handles cross-conjunct assumptions like `x <> 0 && 10 / x > 0`!).

- [ ] **Step 1: Lock `Composer/tests/test_t12_fold_t4_r2g.ps1` RED**
  Tests:
  1. `t4_conj_all_four_orientations`: `require (0 <= i && i < n && n <= 100 && j >= 0 && 100 >= j); prove (0 <= i && i <= 99 && 99 >= i && i < n && n > i && j >= 0 && j <= 100)` (all 4 orientations!).
  2. `t4_neg_short_circuit_div_guard_preserved` (Review Focus #4): `prove (x <> 0 && 10 / x > 0)` without `x <> 0` in scope MUST still reject with `CCS8483`/`CCS8481`; `prove (x = 0 && 10 / x > 0)` under `x = 0` MUST refute (`CCS8482`) without crashing or falsely proving!
  3. `t4_neg_unproved_right_conjunct_rejected`: `require (0 <= i && i < 10); prove (0 <= i && i < 5)` MUST reject (`CCS8483`).
  4. `t4_neg_false_left_conjunct_refuted`: `require (i >= 10); prove (i < 5 && i < 20)` MUST refute (`CCS8482`).
- [ ] **Step 2: Implement `ccEvalLeafOrderFast` & `ccEvalLeafConjFast` and wire 1 hook in `ccEvalPred`**
- [ ] **Step 3: Compile `clef-dev.exe`, run `test_t12_fold_t4_r2g.ps1`, and run A/B ablation (`--fold-mask 15` vs `7`)**
  Record `Δcontracts ms`, `ΔRSS`, and `cache hits` in the Value Ledger. **Keep threshold:** `>= 5%` `contracts` reduction.

---

## Wave 3 — Bounds-Envelope & Call-Site Proof Folding (Core Proof-Folding Wins)

### Task 5 (Strategy 1): Bounds-Envelope, Block Endpoint Hoisting & SoA Shared-Length Folding

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef` (`FEnvStore` / `CcPoolStore` 16-slot bounds envelope + `ccPoolPush`/`ccPoolRestore`/`feDropVarCore`/`feInvalidateArrayWrite` invalidation)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/Tier12Folding.clef` (`ccBoundsLenClassH`, `ccBoundsEnvLookup`, `ccBoundsEnvRecord`, `ccBoundsFoldBlockRun`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/ExprAndPredChecker.clef:56-123, 1968-2047` (block run pre-fold + `NodeKind.Index`/`AssignIdx` O(1) envelope check)
- Test: `Composer/tests/test_t12_fold_t5_r2g.ps1`

**Interfaces:**
- Consumes: `recLayoutSoaTier` (`PhgPhysicalStores.clef:85`), `ccTokHash` (Task 2), `ccEvalArithInto` (Task 1), `ccFoldEnabled sym FOLD_BIT_BOUNDS_ENV`
- Produces:
  - Scoped 16-entry `BoundsEnv` inside `FEnvStore` (saved/restored automatically on `ccPoolPush`/`ccPoolPop`!):
    - Columns: `LenClassH.[0..15]`, `IdxBaseH.[0..15]`, `MinSafeOff.[0..15]`, `MaxSafeOff.[0..15]` (`IdxBaseH = 0` encodes constant-index envelope `0 .. MaxSafeOff`!).
  - `ccBoundsLenClassH (arrN: int) (arrH: int) (src: int array) (tok: TokenSoA) (ast: AstSoA) (sym: SymStore) : int`
    - If `arrN` is `NodeKind.Field` on a `SoaTier.SharedLength` record `r` (`recLayoutSoaTier sym ri = SoaTier.SharedLength`), returns canonical `ccHashAppendLit baseRecH ".__soaLen"` so all columns of `AstSoA`/`TokenSoA`/`EgNodeCoreSoA` share ONE length class! Otherwise returns `arrH`.
  - `ccBoundsEnvLookup (fEnv: FEnvStore) (lenClassH: int) (idxBaseH: int) (idxOff: int) : bool`
    - Returns `true` iff an active entry has matching `(lenClassH, idxBaseH)` and `MinSafeOff <= idxOff && idxOff <= MaxSafeOff` (or `idxBaseH = 0 && 0 <= idxOff && idxOff <= MaxSafeOff`).
  - `ccBoundsEnvInvalidateVar (fEnv: FEnvStore) (varH: int) : unit` (called from `feDropVarCore` and `feInvalidateArrayWrite` — wipes any entry matching `LenClassH = varH || IdxBaseH = varH`!).
  - `ccBoundsFoldBlockRun`: before checking a straight-line run of `>= 3` statements in `NodeKind.Block` with no mutations to `base` or `arr`, extracts `(lenClassH, idxBaseH, minK, maxK)`; if `minK < maxK` and both endpoints `0 <= base + minK` and `base + maxK < len` discharge, records `(lenClassH, idxBaseH, minK, maxK)` in `BoundsEnv` so every intermediate `arr.[base + k]` discharges in O(1)!

- [ ] **Step 1: Lock `Composer/tests/test_t12_fold_t5_r2g.ps1` RED**
  Tests:
  1. `t5_stride8_and_soa_shared_length_fold`: 8 consecutive `buf.[i * 8 + 0..7]` accesses and 8 `AstSoA` column accesses (`ast.Kind.[o] .. ast.Aux.[o]`) discharge cleanly with `sat: 0`.
  2. `t5_neg_mutated_index_invalidates_envelope` (Review Focus #1): `let _ = a.[i]; i <- i + 1; let _ = a.[i]` where `i < a.Length` (not `i + 1 < a.Length`) MUST NOT discharge the second `a.[i]`!
  3. `t5_neg_branch_envelope_no_leak` (Review Focus #1): `if i < a.Length then ignore a.[i]; let _ = a.[i]` MUST NOT leak the `then` branch's bounds envelope to post-`if`!
  4. `t5_neg_out_of_envelope_offset_not_folded`: `a.[base + 0]` and `a.[base + 3]` proved safe MUST NOT fold `a.[base + 4]` or `a.[base - 1]`!
  5. `t5_neg_non_shared_length_struct_not_aliased`: plain record `{ A: int array; B: int array }` (NOT `SoaTier.SharedLength`!) proving `0 <= i < r.A.Length` MUST NOT fold `r.B.[i]`!
- [ ] **Step 2: Implement `BoundsEnv`, `ccBoundsLenClassH`, `ccBoundsEnvInvalidateVar`, and `ccBoundsFoldBlockRun`**
  Add inline `require`/`ensure` contracts on every helper; wire invalidation into `feDropVarCore` + `feInvalidateArrayWrite` and rollback into `ccPoolPush`/`ccPoolRestore`.
- [ ] **Step 3: Compile `clef-dev.exe`, run `test_t12_fold_t5_r2g.ps1`, and run A/B ablation (`--fold-mask 31` vs `15`)**
  Record `Δcontracts ms`, `ΔRSS`, and verify exact parity of `obligations discharged` (`>= 16,260`, `0` violated). **Keep threshold:** `>= 6%` `contracts` reduction.

---

### Task 6 (Strategy 2): Pre-Compiled `FnContractSummarySoA` & Immutable-Arg Call-Site Proof Folding

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/Tier12Folding.clef` (`FnContractSummarySoA`, `ccBuildFnContractSummaries`, `ccEvalCompiledReq`, `ccCallFoldLookup`, `ccCallFoldRecord`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EnvAndState.clef` (add `VarMutEpoch` counter array on `FEnvStore`, incremented in `feDropVarCore`, plus 32-slot scoped `CallFoldCache` reset on `ccPoolPop`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/IncrementalCache.clef` (invoke `ccBuildFnContractSummaries` once before checking functions)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/ExprAndPredChecker.clef:2570-2720` (`CallKind.User` precondition loop)
- Test: `Composer/tests/test_t12_fold_t6_r2g.ps1`

**Interfaces:**
- Consumes: `SymStore`, `AstSoA`, `ccTokHash` (Task 2), `ccEvalArithInto` (Task 1), `ccFoldEnabled sym FOLD_BIT_CALL_SUMMARY`
- Produces:
  - `ReqOpKind` enum:
    - `0 = RawAst` (fallback to `ccEvalPred`)
    - `1 = ParamGeConst (pIdx, c)`
    - `2 = ParamLeConst (pIdx, c)`
    - `3 = ParamArrLenGe (pIdx, c)` (covers `fEnv.Raw.Length >= CC_POOL_FENV_LEN`, `relEnv.Raw.Length >= REL_ENV_LEN`, `fMeta.Length >= FMETA_LEN`, etc.!)
    - `4 = ParamFieldArrLenGe (pIdx, fieldH, c)` (covers `relEnv.Raw.Length >= REL_ENV_LEN` directly!)
    - `5 = ParamLtParam (pA, pB)` / `6 = ParamLeParam (pA, pB)`
  - `ccBuildFnContractSummaries (src) (tok) (ast) (ex) (sym) (fnCnt) (ccPool) : unit`
    - Extracts `(reqList, ensList, paramHashes)` ONCE for all `fnCnt` functions (zero per-call `ccCollectFnClauses`!).
    - Flattens simple `&&`-conjunctions of `require` clauses into `ReqOpKind` bytecode rows (max 16 ops/fn; any non-matching clause keeps `RawAst`!).
  - `ccCallFoldLookup / ccCallFoldRecord`:
    - 32-entry per-scope cache keyed by `(calleeFi, reqOpIdx, arg0H, arg1H, mutEpoch0, mutEpoch1)`.
    - When all referenced args have `argH <> 0` and unchanged `VarMutEpoch`, folds repeated identical call-site `require` proofs in O(1)!

- [ ] **Step 1: Lock `Composer/tests/test_t12_fold_t6_r2g.ps1` RED**
  Tests:
  1. `t6_repeated_helper_calls_fold_cleanly`: function making 25 calls to helpers requiring `a.Length >= 64 && 0 <= i && i < 64` passes with `sat: 0`.
  2. `t6_neg_mutated_arg_invalidates_call_fold` (Review Focus #2): `let mutable x = 5; helperReqGe0 x; x <- -1; helperReqGe0 x` MUST reject the second call (`CCS8482`/`CCS8483`)!
  3. `t6_neg_shadowed_arg_invalidates_call_fold` (Review Focus #2): `let x = 5; helperReqGe0 x; let x = -1 in helperReqGe0 x` MUST reject the inner call (`CCS8482`)!
  4. `t6_neg_branch_call_fold_no_leak`: `if x >= 0 then helperReqGe0 x; helperReqGe0 x` MUST reject the post-`if` call (`CCS8483`)!
  5. `t6_neg_field_len_too_small_rejected`: calling helper requiring `s.Raw.Length >= 100` with `s.Raw.Length >= 50` MUST reject (`CCS8483`)!
- [ ] **Step 2: Implement `FnContractSummarySoA`, `ccBuildFnContractSummaries`, `ccEvalCompiledReq`, and `VarMutEpoch`-keyed `CallFoldCache`**
- [ ] **Step 3: Compile `clef-dev.exe`, run `test_t12_fold_t6_r2g.ps1`, and run A/B ablation (`--fold-mask 63` vs `31`)**
  Record `Δcontracts ms`, `ΔRSS`, and `--audit-proofs` `failed: 0`. **Keep threshold:** `>= 8%` `contracts` reduction.

---

## Wave 4 — Algebraic Transfer Summaries & eBPF-Style Join Subsumption (Strict ROI Gate)

### Task 7 (Strategy 7): Pure Linear-Transfer Summaries & eBPF-Style Join-Point Subsumption

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/Tier12Folding.clef` (`ccExtractLinearTransfer`, `ccApplyLinearTransfer`, `ccJoinSubsumeCheck`, `ccJoinSubsumeRecord`)
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/EvalAndAssume.clef` (1 hook in `ccEvalArith` on `CallKind.User` returning linear transfer bounds in O(1))
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/ExprAndPredChecker.clef` (1 hook at `ccVerifyEnsuresAt` inside multi-arm `Match` / `If` chains)
- Test: `Composer/tests/test_t12_fold_t7_r2g.ps1`

**Interfaces:**
- Consumes: `FnContractSummarySoA` (Task 6), `ccEvalArithInto` (Task 1), `ccFoldEnabled sym FOLD_BIT_TRANSFER_SUBSUME`
- Produces:
  - `FnLinearTransferSoA` (per `fi`: `Kind` = `0` none / `1` `a*p0 + b` / `2` `clamp(p0, lo, hi)` / `3` `const(c)`):
    - Only populated for pure, non-recursive functions whose `ensure` or body is an exact single affine/clamp expression (with overflow guard!).
  - `ccJoinSubsumeCheck (ownerEnsId: int) (liveVars: int array) (liveCnt: int) (fEnv: FEnvStore) (fMeta: int array) : bool`:
    - Sound eBPF-style interval subsumption: returns `true` ONLY when a previously verified arm of the *same* `match`/`if` returned the **same symbolic return expression**, was proved using **interval-only facts** (no relational/E-graph dependency!), and for every `v in liveVars.[0..liveCnt-1]`, `[curLo(v), curHi(v)] ⊆ [prevLo(v), prevHi(v)]` (i.e. `curHasLo && prevHasLo && curLo >= prevLo` and `curHasHi && prevHasHi && curHi <= prevHi`, with `prevNeq0 => curNeq0`)!

- [ ] **Step 1: Lock `Composer/tests/test_t12_fold_t7_r2g.ps1` RED**
  Tests:
  1. `t7_linear_transfer_slot_helper_o1`: `let slot (i: int) : int = require (0 <= i && i < 64); 100 + i * 8` discharges `100 <= slot k && slot k <= 604` cleanly.
  2. `t7_neg_subsumption_never_widens_interval` (Review Focus #5): 2-arm `match` where arm 0 has `0 <= x <= 5` (passes `ensure fun r -> r <= 5`) and arm 1 has `0 <= x <= 10` (wider!) MUST reject arm 1 (`CCS8483`)!
  3. `t7_neg_subsumption_requires_all_live_vars` (Review Focus #5): `ensure fun r -> r <= x + y` where arm 1 is narrower on `x` but wider on `y` MUST NOT be subsumed by arm 0!
  4. `t7_neg_linear_transfer_overflow_fail_closed`: linear helper with unbounded `p0` MUST NOT overflow `a * p0 + b`!
- [ ] **Step 2: Implement `ccExtractLinearTransfer` + `ccJoinSubsumeCheck` and wire hooks**
- [ ] **Step 3: Compile `clef-dev.exe`, run `test_t12_fold_t7_r2g.ps1`, and run A/B ablation (`--fold-mask 127` vs `63`)**
  **STRICT KEEP/DROP GATE:** Record exact `Δcontracts ms` and `ΔRSS`. If `< 3%` speedup on `Composer.fidproj` and zero obligation gain, **mark `DROP` and revert Task 7 immediately** before Wave 5!

---

## Wave 5 — Zone B Multi-Core Parallel Modular Verification

### Task 8 (Strategy 8): Deterministic Zone-B Process-Sharded Verification (`--jobs N`)

**Files:**
- Modify: `clef/src/Clef.Compiler.Service/Verification/Contracts/IncrementalCache.clef` (add optional `shardIdx: int`, `shardCnt: int` parameters to `checkContractsIncremental`; when `shardCnt > 1`, only verify functions where `fi % shardCnt = shardIdx`, skipping all others!)
- Modify: `Composer/src/CLI/Main.clef` (parse `--jobs <N>` and internal worker flag `--internal-check-shard <k>/<N> --shard-out <path>`)
- Modify: `Composer/src/Core/CompilationOrchestrator.clef` (Zone-B coordinator: spawn `N` workers via `HostPlatform.w_create_process` / `c_fork`+`c_execvp`, wait for all `N`, merge per-shard `(phgObs, phgCts, errCnt, diags)` deterministically in strict `fi` order!)
- Test: `Composer/tests/test_t12_fold_t8_r2g.ps1`

**Interfaces:**
- Consumes: `HostPlatform.clef` (`w_create_process`, `w_wait_for_single_object`, `c_fork`, `c_waitpid`); `ccFoldEnabled sym FOLD_BIT_PARALLEL`
- Produces:
  - CLI `--jobs <N>` (`N = 1` default during bootstrap; `N = 2..8` spawns parallel verification shards; `--jobs 1` always remains the canonical bit-exact single-threaded oracle).
  - Binary shard result format (compact `.shard` file: `[magic, shardIdx, shardCnt, errCnt, satCnt, satMask, obDischargeUpdates..., ctRows...]`) merged in strict ascending `fi` order.

- [ ] **Step 1: Lock `Composer/tests/test_t12_fold_t8_r2g.ps1` RED**
  Tests:
  1. `t8_jobs4_matches_jobs1_bit_for_bit`: runs `Composer.fidproj --check-only --analysis --no-cache --jobs 1` vs `--jobs 4` and asserts **exact equality** of `obligations discharged`, `contracts proved (T2/T3/T4)`, `sat: 0`, and exit code `0`.
  2. `t8_neg_shard_error_propagates_deterministically`: multi-function file where function #7 has a `CCS8482` violation fails with exit `!= 0` and reports `CCS8482` identically under `--jobs 1` and `--jobs 4`.
  3. `t8_jobs4_wall_speedup_check`: measures `--jobs 4` vs `--jobs 1` Cold wall time on `Composer.fidproj` and reports exact wall speedup (`%`).
- [ ] **Step 2: Implement shard filter in `IncrementalCache.clef` and Zone-B worker spawn/merge in `CompilationOrchestrator.clef` + `Main.clef`**
  - Note: Keep **zero OS threading/process code** inside `Clef.Compiler.Service` (Zone A stays 100% pure!).
  - **Important architectural check during measurement:** Because each worker process re-runs `load+lex+parse+check+phg` (~580 ms), if `contracts` after Tasks 1–7 is already down to `~500 ms`, process-spawning `--jobs 4` may NOT beat `--jobs 1` on `Composer.fidproj` (`580 + 500/4 = 705 ms` vs `580 + 500 = 1,080 ms` — only ~35% if fast, or slower if Windows process launch adds ~150 ms). Measure honestly! If process-sharding misses the `>= 30%` Cold wall Keep threshold on `Composer.fidproj`, either **DROP Task 8** or document the exact `fnCnt` crossover (e.g., projects with `contracts > 1,500 ms`) where `--jobs N` pays off, rather than enabling it by default!
- [ ] **Step 3: Compile `clef-dev.exe`, run `test_t12_fold_t8_r2g.ps1`, and record A/B ablation (`--jobs 4` vs `--jobs 1`)**

---

## Final Consolidation Gate

### Task 9: Full Leave-One-Out Ablation Matrix, Red-Team Suite, Pruning & 3-Stage Fixed-Point Bootstrap

**Files:**
- Create: `Composer/tests/test_t12_fold_redteam.ps1`
- Modify: This plan's Value & Removal Ledger (fill in ALL measured numbers + final `KEEP`/`DROP` verdicts)

- [ ] **Step 1: Author & run `Composer/tests/test_t12_fold_redteam.ps1`**
  Combined adversarial attacks across ALL kept folding optimizations simultaneously (`--fold-mask 255` AND `--audit-proofs`):
  1. Bounds envelope + call-site fold + loop mutation interaction (`for`/`while` mutating index & calling helper inside loop).
  2. Leaf-first conjunction folding + short-circuit division + `ex falso` contradiction isolation.
  3. Pure-branch AST summary + hidden field mutation inside nested `match` inside `if`.
  4. SoA `SharedLength` vs non-SoA record aliasing attack.
  5. 4-orientation symmetry (`<`, `<=`, `>`, `>=`) across bounds envelope, leaf-first conjunction, and compiled `FnContractSummary`.
  6. Per-function `Arena.reset` stress test across 100 functions with `prove`, `require`, `ensure`, `invariant`, and `--audit-proofs`.
- [ ] **Step 2: Run full leave-one-out ablation matrix**
  Run: `& C:\wk\ClefWorkspace\Composer\tests\bench_tier12_ablation.ps1 -ClefExe C:\wk\ClefWorkspace\Composer\.artifacts\clef-dev.exe -Masks @(255, 0, 254, 253, 251, 247, 239, 223, 191)`
  Each mask `255 - bit` measures the **exact marginal contribution** of that single optimization when all other optimizations are active!
- [ ] **Step 3: Surgically remove any strategy that fails its Keep threshold**
  For every bit whose marginal contribution fails its Keep rule, revert its hook + code, re-verify clean build, and log `DROPPED (data-driven)` in the Value Ledger.
- [ ] **Step 4: Final 3-stage fixed-point bootstrap & full regression gate**
  1. `& C:\wk\ClefWorkspace\Composer\build.ps1 -VerifyFixedPoint -Install` (record `Stage2 === Stage3` SHA-256).
  2. `& "$env:LOCALAPPDATA\Clef\bin\clef.exe" compile C:\wk\ClefWorkspace\Composer\src\Composer.fidproj --check-only --analysis --timings --no-cache --audit-proofs` (verify `sat: 0`, `failed: 0`, `audited >= 170`).
  3. Run ALL 20 Wave 1–5 suites + ALL new `test_t12_fold_*.ps1` suites + ALL 8 `test_*_e2e.ps1` suites + all 4 Pure-Clef CI runners + `clef-lang-spec\build.ps1 ci`.
  4. Remove temporary `Composer\.artifacts\clef-dev.exe` and report the complete Baseline → Wave 5 → Tier-1/2 Folding benchmark & leave-one-out ablation table.
