# Compiler authority boundary review

Read-only source inspection, October 1, 2026. These findings identify concrete
remaining work; no MCU mutation experiment or new native acceptance run was
performed for this review.

## MCU image declarations and captured inputs

`CompilationOrchestrator.backendContextWithCore` calls
[`Target.resolve`](../src/BackEnd/MCU/Target.fs) or
[`XtensaTarget.resolve`](../src/BackEnd/MCU/XtensaTarget.fs) for complete MCU
image builds. The device-operation path also calls the Cortex-M resolver.
Both resolvers accept the native CCS `SemanticGraph`, recognize image
declarations by source type name, and use CCS `PlatformResolution` expression
readers. Those readers follow bindings and conversions and rescan declarations.

This reconstructs source meaning outside Baker's published contract. Both
resolvers also reread the project file for startup/vector/library/tool options
after checking, without comparing that read with the captured project input.
That is an input-coherence gap; it is not a demonstrated mutation exploit.

The repair belongs at two boundaries:

1. Baker settles the image declaration and provenance into PSG rows.
   Publication copies those facts; it must not become the new expression walker.
2. Project capture retains typed backend options and file inputs. The backend
   consumes the published revision and those captured options.

Chip support, vector alignment, image layout validation, linker construction
and native tool execution remain legitimate backend responsibilities.

Discriminating checks should change `embedded.startup` or vector handlers
after checking and require the build to use its capture or refuse the change.
Missing or withdrawn image facts must be refused without native graph access.
Existing target-layout negative tests must remain intact.

The current incremental `ProjectSession.BuildAsync` explicitly admits CPU
targets only and retains capture validation. This MCU finding does not
establish a defect in the exercised x64 incremental acceptance path.

## Diagnostic-only graph coupling

[`DeviceAccessEvidence`](../src/Core/DeviceAccessEvidence.fs) writes MMIO
status, premises and source ranges from the native graph when intermediate
output is requested. No production consumer was found that treats this report
as proof or execution authority. The fields already exist in the published
PSG; producing the report from a revision after publication removes the
coupling without inventing semantics or extending the schema.

## Scope of the review

The inspected LLVM path invokes stock dialect conversions and rejects a
missing declared pointer width. No restored custom plugin was found there.
The prepared-publication identity fence includes sequence authority. These
bounded observations are not a whole-compiler correctness certificate.

Hosted orchestration and the self-hosting obligations are described in
[Bozzetto's minimal hosting architecture](../../Bozzetto/docs/Minimal_Hosting_Architecture.md).
