// mlir-opt goes through torch dialect and our pass.
#include "PeakMemoryPass.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::torch::Torch::TorchDialect>();

  registerPeakMemoryPass();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Peak memory analyzer\n", registry));
}
