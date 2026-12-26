# Composer Sample Suite

These examples exercise the self-hosted Clef compiler. Start with [HelloWorldDirect](console/FidelityHelloWorld/01_HelloWorldDirect/HelloWorld.fidproj) or explore the [dimensional checks](dimensional/README.md).

## The Sample Progression

The [console progression](console/FidelityHelloWorld/) exercises language and
compiler features. The table links those topics to their current PRD locations.
It is a design index. Check the project files for available examples and the test results for the compiler revision you are using.

### Sample topics and design references

| Phase | # | Sample | Key Features | PRD |
|-------|---|--------|--------------|-----|
| **A: Foundations** | 01 | HelloWorldDirect | Static strings, direct calls | [F-01](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-01-HelloWorldDirect) |
| | 02 | HelloWorldSaturated | Saturated calls, console input and greeting | [F-02](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-02-ArenaAllocation) |
| | 03 | HelloWorldHalfCurried | Forward pipe, named greeting function | [F-03](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-03-PipeOperators) |
| | 04 | HelloWorldFullCurried | Full currying, partial application | [F-04](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-04-CurryingLambdas) |
| | 05 | AddNumbers | Discriminated unions, pattern matching | [F-05](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-05-DiscriminatedUnions) |
| | 06 | AddNumbersInteractive | String parsing, arithmetic | [F-06](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-06-InteractiveParsing) |
| | 07 | BitsTest | Bitwise operations, shifts, comparisons and Boolean operators | [F-07](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-07-BitwiseOperators) |
| | 08 | Option | Option type, Some/None | [F-08](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-08-OptionType) |
| | 08a | [OptionDefaults](console/FidelityHelloWorld/08a_OptionDefaults/) | Eager fallback, stored defaults, nested/function/measured payloads | [C-04](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-C-04-CoreCollections) |
| | 08b | [OptionDefaultWith](console/FidelityHelloWorld/08b_OptionDefaultWith/) | Deferred defaults, thunk snapshots, mutable captures and unit effects | [C-04](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-C-04-CoreCollections) |
| | 09 | Result | Result type, Ok/Error | [F-09](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-09-ResultType) |
| | 10 | Records | Record types, copy-update, nesting | [F-10](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-F-10-RecordTypes) |
| **B: Functional** | 11 | Closures | Lambdas, capture analysis, mutable state | [C-01](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-C-01-Closures) |
| | 12 | HigherOrderFunctions | Functions as values, composition | [C-02](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-C-02-HigherOrderFunctions) |
| | 13 | Recursion | Tail recursion, mutual recursion | [C-03](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-C-03-Recursion) |
| **C: Lazy/Seq** | 14 | Lazy | `lazy { }`, `Lazy.force`, flat closures | [C-05](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-C-05-Lazy) |
| | 15 | SimpleSeq | `seq { }`, `yield`, state machines | [C-06](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-C-06-SimpleSeq) |
| | 16 | SeqOperations | Seq.map, filter, fold, collect | [C-07](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-C-07-SeqOperations) |
| **D: Async** | 17 | BasicAsync | Deferred execution and completion | [A-01](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-A-01-BasicAsync) |
| | 18 | AsyncAwait | `let!`, suspension coeffects | [A-02](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-A-02-AsyncAwait) |
| | 19 | AsyncParallel | `Async.Parallel` composition | [A-03](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-A-03-AsyncParallel) |
| **E: Regions** | 20 | BasicRegion | Region alloc/dispose, `NeedsCleanup` | [A-04](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-A-04-BasicRegion) |
| | 21 | RegionPassing | Region parameters, `BorrowedRegion` | [A-05](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-A-05-RegionPassing) |
| | 22 | RegionEscape | Escape analysis, `CopyOut` | [A-06](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-A-06-RegionEscape) |
| **F: Networking** | 23 | SocketBasics | TCP via `Sys.*` intrinsics | [I-01](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-I-01-SocketBasics) |
| | 24 | WebSocketEcho | WebSocket protocol | [I-02](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-I-02-WebSocketEcho) |
| **G: Desktop** | 25 | GTKWindow | GTK FFI, `ExternCall` | [D-01](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-D-01-GTKWindow) |
| | 26 | WebViewBasic | WebKitGTK WebView | [D-02](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-D-02-WebViewBasic) |
| **H: Threading** | 27 | BasicThread | `Thread.create`/`join` | [T-01](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-T-01-BasicThread) |
| | 28 | MutexSync | Mutex, `SyncPrimitive` | [T-02](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-T-02-MutexSync) |
| **I: Capstone** | 29 | BasicActor | Actor creation and message delivery | [T-03](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-T-03-BasicActor) |
| | 30 | ActorReply | Request/reply behavior | [T-04](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-T-04-ActorReply) |
| | 31 | ParallelActors | Multi-actor with regions | [T-05](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-T-05-ParallelActors) |

The [threading and actor PRDs](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/PRDs-README#threading-t-xx---concurrency)
record the corresponding design work. Their presence does not establish that
an application or target implements every operation.

## Run a sample

From the Composer repository root, use the installed `clef` executable.

```sh
clef run samples/console/FidelityHelloWorld/01_HelloWorldDirect/HelloWorld.fidproj
```

For an interactive sample, redirect the supplied input file.

```sh
cd samples/console/FidelityHelloWorld/02_HelloWorldSaturated
clef run HelloWorld.fidproj < HelloWorld.stdin
```

## Check the suite

The [PowerShell runner](../tests/run_samples_suite.ps1) checks the sample manifests, checks that rejection cases produce a recognized diagnostic, and compiles and runs a selected set of native programs. Run it from the repository root.

```powershell
./tests/run_samples_suite.ps1 -ClefExe (Get-Command clef).Source
```

A successful run covers the checks in that script. Where a fixture specifies exact output, a particular diagnostic or MLIR verification, check those requirements separately. Hardware deployment requires its own evidence.

## Further reading

- [Clef guides](https://clef-lang.com/docs/guides/)
- [Compiler design](https://clef-lang.com/docs/)
- [Language specification](https://clef-lang.com/spec/)

## License

MIT License - See [LICENSE](../LICENSE) for details.
