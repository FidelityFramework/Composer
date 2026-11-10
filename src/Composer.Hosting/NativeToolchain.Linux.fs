namespace Composer.Hosting

/// Artifact admission for the reviewed Linux tool binaries, not host discovery.
module LinuxNativeToolchain =
    type Specification = NativeToolSpecification

    let manifest = [
        { Name = "opt"; Version = "23.1.3"; Sha256 = "8d1896089e1c694d93f81a1d30f13cce2ff4c82dab9fc01e72a54a02f634ef01"; Directory = "llvm-23.1.3" }
        { Name = "ld.lld"; Version = "23.1.3"; Sha256 = "1bb1fd7c5ad0b108384da843887f4a5f5a7dd1e41ce0ddb5ae139cffb98988ae"; Directory = "llvm-23.1.3" }
        { Name = "lld-link"; Version = "23.1.3"; Sha256 = "1bb1fd7c5ad0b108384da843887f4a5f5a7dd1e41ce0ddb5ae139cffb98988ae"; Directory = "llvm-23.1.3" }
        { Name = "llvm-dis"; Version = "23.1.3"; Sha256 = "52a2775dd1e203a83420ea879111222f3aa6162c100e2039729c73b7d8f662a5"; Directory = "llvm-23.1.3" }
        { Name = "mlir-opt"; Version = "22.1.8"; Sha256 = "45092a31bf61175e2917ce59e12e71f8e287a73bb6bb241142b362f2c1e03850"; Directory = "mlir-22.1.8" }
        { Name = "mlir-translate"; Version = "22.1.8"; Sha256 = "d7b45c78ebde8830f3951f5f7845b9c584d33dcafebc93aafdc32ae53168fb65"; Directory = "mlir-22.1.8" }
    ]
