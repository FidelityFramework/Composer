# Optional actions

This FidelityHello variant exercises `Option.iter`: `Some` invokes its action once,
`None` skips it, and forming an action retains source evaluation order. It also
checks stored action identity, shared mutable captures, measured payloads with
inverse dimensions, and unit results that are bound, consumed or discarded.
The project depends on Platform's CompilerSurface.

From the Composer root, run the sample with the self-hosted compiler.

```sh
clef run samples/console/FidelityHelloWorld/08d_OptionIteration/OptionIteration.fidproj
```

The six fixed output lines accompany a zero exit status. The historical companion
`tests/NativeCallbacks/OptionIteration.clef` covered additional branch, generic
record and function-payload cases. Native verification is pending the compiler
implementation; adding this oracle does not assert that verification has passed.
