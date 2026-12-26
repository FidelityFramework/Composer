# Optional alternatives

This FidelityHello variant exercises `Option.orElse` and `Option.orElseWith`:
eager optional operands, deferred thunk invocation, pipe order, stored snapshots,
shared mutable captures, nested optional results, record/function payloads and
measured values with inverse dimensions. Capturing function values use ordinary
anonymous functions. The project depends on Platform's CompilerSurface.

From the Composer root, run the sample with the self-hosted compiler.

```sh
clef run samples/console/FidelityHelloWorld/08c_OptionAlternatives/OptionAlternatives.fidproj
```

Check the exit status and all seven output lines. The historical companion `tests/NativeCallbacks/OptionAlternatives.clef` covered the
larger branch/effect matrix. See the [coverage record](https://forge.brdpt.dev/FidelityFramework/Composer/wiki/Language_Coverage_Waypoints) for the original compiler revision and results.
