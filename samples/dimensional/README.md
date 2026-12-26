# Dimensional vet programs

These examples pair programs that satisfy a dimensional rule with programs the compiler should reject. Some rules have only an acceptance case. Each `expect.toml` records the intended result for its project.

## Layout

```text
<rule>/{reject,accept}/
    Program.clef     the program: the common prelude of design note (g) plus the row's fragment,
                     ending in an [<EntryPoint>] main that returns 0
    <rule>.fidproj   cloned from BAREWire/samples/RoundTrip/RoundTrip.fidproj (name and source list
                     adjusted; the barewire dependency dropped)
    expect.toml      verdict, code, count, flags, pending, rule
```

Rules with no reject program (UoM-8, UoM-10, W-3, W-6, W-7, NS-4) have only `accept/`. W-7 (`+` on
strings concatenates, D5) and W-8 (the library schemes `abs`, `sign`, `min`, `max`, `clamp`, `floor`,
`ceiling`, `round`, `truncate`, `sqrt`, `atan2` over carrier and measure variables) were added with CS-9;
W-8/accept keeps `sqrt` and `atan2` typed but unwitnessed inside quotations, since a module value or a
top-level function is emitted whether or not `main` uses it. UoM-10 (added with
CS-6) is the generalisation row the sequence recommended: `let id (x: float<'u>) = x` used at `float<m>`
and `float<s>`, its scheme `float<'u> -> float<'u>`. W-3 is the differential
row: one `Program.clef` under two `.fidproj` platform contexts (Linux x86_64 and a Cortex-M33
descriptor), one table row each.

## Running

From the Composer root, check both sides of a rule with the self-hosted compiler.

```sh
clef check samples/dimensional/W-1/accept/W-1.fidproj
clef check samples/dimensional/W-1/reject/W-1.fidproj
```

Compare the rejection diagnostic with the [expected result](W-1/reject/expect.toml). A failed command alone cannot establish the reason for rejection. See the [sample suite](../README.md#check-the-suite) for the broader checks.

## Baseline readings

These historical results used the earlier `vet.sh` harness and apply only to the revisions recorded below.

- 2026-09-04, before any changeset: 4 of 45 rows match.
- 2026-09-04, after CS-4 (the numeric type carries its dimension; the unifier solves measures): 16 of 45.
  Read with care: UoM-2, UoM-3, UoM-4 and UoM-9 rejects and NS-1/reject are green because the interim
  `'T -> 'T -> 'T` operator type rejects `*` and `/` between different measures; they move again when the
  step-3 schemes land. NS-2/reject and NS-3/reject were rejected before only by an arity accident on
  annotated leaves; they are accepted until step 8 supplies the range coeffect, and their rows stay
  step-8-pending.
- 2026-09-04, after CS-5 (one spelling table): 17 of 45. NS-4/accept is green because `float64` is now a
  type spelling (the explicit IEEE-64 seal), not because step 8's design-time witness exists.
- 2026-09-04, after CS-6 (carrier variables, operator schemes, generalisation): 24 of 46; `vet.sh --through 2`
  judges 10 of 10. NS-1/reject moved back to accept as foreseen: the interim operator type that rejected it is
  gone, and its own rule waits on step 8.

**Reading after CS-8 (2026-09-04):** 24 of 46, 10 of 10 judged through step 2, identical to CS-7 except that the ten M rows now print the located `CCS8706` (the step-5 types `Stack`, `Flash`, `Peripheral` are not defined yet) as their first error instead of a later `CCS8009` or a Composer type-mapping failure. Baseline transcript: `vet-cs8.txt` in the session scratchpad.

**D10 (2026-09-04):** there is no width-named type and no width suffix (`Dimensional_Range_Design.md`). The W rows and the M rows' handles were rewritten to `int`; W-1 now rejects the spellings themselves (CCS8706), W-5 is the coverage check at an 8-bit register boundary the Contracts leaf declares, W-6 joins call-site ranges. Readings taken before this date used the retired spellings.
