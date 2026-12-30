#include "PeakMemoryPass.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace {

// Peak Memory pass structure
struct PeakMemoryPass
    : public PassWrapper<PeakMemoryPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PeakMemoryPass)

  StringRef getArgument() const final { return "torch-peak-memory"; }
  StringRef getDescription() const final {
    return "Estimate peak inference memory (for now: list the ops)";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    llvm::errs() << "function @" << func.getName() << "\n";

    int index = 0;

    // use walk() to visit every op inside the function.
    func.walk([&](Operation *op) {
      if (op == func.getOperation())
        return;

      // Some Ops without their own definition are named "torch.operator";
      // the real name is stored in its attribute;
      StringRef name = op->getName().getStringRef();
      if (auto generic = dyn_cast<torch::Torch::OperatorOp>(op))
        name = generic.getName();

      llvm::errs() << index++ << ": " << name << "\n";
    });

    llvm::errs() << "total ops: " << index << "\n";
    markAllAnalysesPreserved();
  }
};

} // end namespace

void registerPeakMemoryPass() { PassRegistration<PeakMemoryPass>(); }
