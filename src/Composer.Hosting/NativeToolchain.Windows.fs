namespace Composer.Hosting

module WindowsNativeToolchain =
    let manifest: NativeToolSpecification list = [
        { Name = "opt"; Version = "23.1.3"; Sha256 = "3356b9281f263f37e7ecea0600e9f1dacd103a318d75113d01b415604390a270"; Directory = "llvm-23.1.3" }
        { Name = "llvm-dis"; Version = "23.1.3"; Sha256 = "30b531ea6c0796eab2ef73a656cf21e0360463438f13603874d823f396b2cba6"; Directory = "llvm-23.1.3" }
        { Name = "ld.lld"; Version = "23.1.3"; Sha256 = "ccfe54db0d5164d3e05350606a464402c3bfedcba05deacbbdbfba82228933ac"; Directory = "llvm-23.1.3" }
        { Name = "lld-link"; Version = "23.1.3"; Sha256 = "ccfe54db0d5164d3e05350606a464402c3bfedcba05deacbbdbfba82228933ac"; Directory = "llvm-23.1.3" }
        { Name = "mlir-opt"; Version = "22.1.8"; Sha256 = "f7d7e3854edfdd71b1351663fd42171b15c4e9cd522619e6c2e241746158630f"; Directory = "mlir-22.1.8" }
        { Name = "mlir-translate"; Version = "22.1.8"; Sha256 = "2e155eb16462d8028fa284f42aac78fd945247da290decf10e7845bb9eb2b001"; Directory = "mlir-22.1.8" }
    ]
