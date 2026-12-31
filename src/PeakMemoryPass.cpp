#include "PeakMemoryPass.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

using namespace mlir;

namespace {

// getTensorBytes()
// - Calculate number of bytes using tensor shape and data type
// - If shape or dtype is unknown, store nothing
std::optional<int64_t> getTensorBytes(torch::Torch::BaseTensorType type) {
  if (!type.areAllSizesKnown() || !type.hasDtype())
    return std::nullopt;

  Type dtype = type.getDtype();
  unsigned bits = 0;

  if (auto complex = dyn_cast<ComplexType>(dtype)){

    bits = 2 * complex.getElementType().getIntOrFloatBitWidth();
  } else if (dtype.isIntOrFloat()){

    bits = dtype.getIntOrFloatBitWidth();
  } else {

    return std::nullopt;
  }

  int64_t elements = 1;
  for (int64_t size : type.getSizes())
    elements *= size;

  // Round up to whole bytes
  // - a bool is 1 bit in MLIR but 1 byte in PyTorch.
  return elements * static_cast<int64_t>(llvm::divideCeil(bits, 8u));
}

double toMiB(int64_t bytes) { return bytes / (1024.0 * 1024.0); }

// Peak Memory pass structure
struct PeakMemoryPass : public PassWrapper<PeakMemoryPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PeakMemoryPass)

  StringRef getArgument() const final { return "torch-peak-memory"; }
  StringRef getDescription() const final { return "Estimate peak inference memory (for now: tensor sizes)"; }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    llvm::errs() << "function @" << func.getName() << "\n";

    int64_t inputBytes = 0, weightBytes = 0, activationBytes = 0;
    int weightCount = 0, unknownCount = 0;

    // - HEre, function arguments are the model inputs.
    for (Value arg : func.getArguments()) {
      auto type = dyn_cast<torch::Torch::BaseTensorType>(arg.getType());

      if (!type){
        continue;
      }
        
      if (std::optional<int64_t> bytes = getTensorBytes(type)){
        inputBytes += *bytes;
      } else {
        ++unknownCount;
      }
    }

    int index = 0;

    // use walk() to visit every op inside the function. I hate Lamda :]
    func.walk([&](Operation *op) {
      if (op == func.getOperation())
        return;

      // Some Ops without their own definition are named "torch.operator";
      // the real name is stored in its attribute;
      StringRef name = op->getName().getStringRef();
      if (auto generic = dyn_cast<torch::Torch::OperatorOp>(op))
        name = generic.getName();

      for (Value result : op->getResults()) {

        // Skip non-tensor outputs (Ints, lists and none) -> doesn't need memory allocation, skip
        auto type = dyn_cast<torch::Torch::BaseTensorType>(result.getType());
        if (!type)
          continue;

        // skip unknown dtype
        std::optional<int64_t> bytes = getTensorBytes(type);
        if (!bytes) {
          // Warning on unknown data types and count number of unknown types.
          op->emitWarning("unknown tensor size, not counted");
          ++unknownCount;
          continue;
        }

        // Literals are the weights and buffers stored in the model.
        if (isa<torch::Torch::ValueTensorLiteralOp>(op)) {
          weightBytes += *bytes;
          ++weightCount;
          continue;
        }

        activationBytes += *bytes;
        if (*bytes == 0)
          continue; // empty tensors would only add noise

        llvm::errs() << "#" << index << " " << name << " [";
        llvm::interleaveComma(type.getSizes(), llvm::errs());
        llvm::errs() << "] " << llvm::format("%.2f", toMiB(*bytes)) << " MiB\n";
      }
      ++index;
    });

    llvm::errs() << "inputs:      " << llvm::format("%.2f", toMiB(inputBytes))
                 << " MiB\n"
                 << "weights:     " << llvm::format("%.2f", toMiB(weightBytes))
                 << " MiB in " << weightCount << " tensors\n"
                 << "activations: "
                 << llvm::format("%.2f", toMiB(activationBytes))
                 << " MiB if nothing is ever freed\n"
                 << "unknown:     " << unknownCount << " tensors\n";
    markAllAnalysesPreserved();
  }
};

} // end namespace

void registerPeakMemoryPass() { PassRegistration<PeakMemoryPass>(); }
