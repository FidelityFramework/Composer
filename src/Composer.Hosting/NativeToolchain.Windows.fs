namespace Composer.Hosting

module WindowsNativeToolchain =
    let manifest: NativeToolSpecification list = [
        { Name = "mlir-opt"; Version = "22.1.8"; Sha256 = "f7d7e3854edfdd71b1351663fd42171b15c4e9cd522619e6c2e241746158630f"; Directory = "mlir-22.1.8" }
        { Name = "mlir-translate"; Version = "22.1.8"; Sha256 = "2e155eb16462d8028fa284f42aac78fd945247da290decf10e7845bb9eb2b001"; Directory = "mlir-22.1.8" }
    ]
