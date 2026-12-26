# Direct named captures

This FidelityHello variant exercises immutable direct capture elaboration through
Baker and Alex: repeated calls, recursive forwarding, returned anonymous closures,
bounded array descriptors and inverse dimensions. Check the native exit status and exact output.

From the Composer root, run the sample with the self-hosted compiler.

```sh
clef run samples/console/FidelityHelloWorld/11a_DirectCaptures/DirectCaptures.fidproj
```

The original companion `tests/NativeCallbacks/DirectCaptures.clef` added
shadowing, records, captured function values, nested named declarations and ordered
argument effects, then required stock MLIR verification as well as native execution.
The older `11_Closures` remains a separate oracle with its full Platform dependency.
