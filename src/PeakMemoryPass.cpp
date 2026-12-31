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
#include <algorithm>
#include <vector>

using namespace mlir;

namespace {

// getTensorBytes()
// - Calculate number of bytes using tensor shape and data type
// - If shape or dtype is unknown, return nothing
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
  StringRef getDescription() const final { return "Estimate peak inference memory"; }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    llvm::errs() << "function @" << func.getName() << "\n";

    // Only straight-line code (a single block) is supported
    if (!llvm::hasSingleElement(func.getBody())) {
      func.emitError("expected a function with exactly one block");
      return signalPassFailure();
    }

    // Mark each op to its position in opIndex
    std::vector<Operation *> ops;
    DenseMap<Operation *, int> opIndex;

    for (Operation &op : func.getBody().front()) {
      if (op.getNumRegions() != 0) {
        op.emitError("control flow is not supported");
        return signalPassFailure();
      }

      opIndex[&op] = ops.size();
      ops.push_back(&op);
    }

    int64_t inputBytes = 0, weightBytes = 0;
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

    // freedAfter[i]: bytes of the activations whose last use is op i.
    std::vector<int64_t> freedAfter(ops.size(), 0);
    int64_t liveBytes = 0, peakBytes = 0, totalBytes = 0;
    int peakIndex = 0;
    StringRef peakName = "none";

    for (int index = 0, end = ops.size(); index < end; ++index) {
      Operation *op = ops[index];

      // Some Ops without their own definition are named "torch.operator";
      // the real name is stored in its attribute;
      StringRef name = op->getName().getStringRef();
      if (auto generic = dyn_cast<torch::Torch::OperatorOp>(op))
        name = generic.getName();

      // 1) Allocate the results while the operands are still alive.
      for (Value result : op->getResults()) {

        // Skip non-tensor outputs (ints, lists, none): no GPU tensor memory
        auto type = dyn_cast<torch::Torch::BaseTensorType>(result.getType());
        if (!type)
          continue;

        std::optional<int64_t> bytes = getTensorBytes(type);

        // Unknown shape or dtype: warn and count the tensor
        if (!bytes) {
          op->emitWarning("unknown tensor size, not counted");
          ++unknownCount;
          continue;
        }

        // Literals are the weights and buffers stored in the model.
        // They stay in memory for the whole run.
        if (isa<torch::Torch::ValueTensorLiteralOp>(op)) {
          weightBytes += *bytes;
          ++weightCount;
          continue;
        }

        // The last use is the highest index among the ops that read it.
        int lastUse = index;
        for (Operation *user : result.getUsers())
          lastUse = std::max(lastUse, opIndex.lookup(user));

        freedAfter[lastUse] += *bytes;
        liveBytes += *bytes;
        totalBytes += *bytes;

        if (*bytes == 0)
          continue; // empty tensors would only add noise

        llvm::errs() << llvm::format("#%-4d %-48s", index, name.str().c_str())
                     << llvm::format("%6.2f MiB  last use #%-4d", toMiB(*bytes),
                                     lastUse)
                     << llvm::format("  live %6.2f MiB\n", toMiB(liveBytes));
      }

      // 2) Record the peak bytes, index, and name
      if (liveBytes > peakBytes) {
        peakBytes = liveBytes;
        peakIndex = index;
        peakName = name;
      }

      // 3) Free the tensors that no later op needs
      liveBytes -= freedAfter[index];
    }

    llvm::errs() << "inputs:      " << llvm::format("%.2f", toMiB(inputBytes))
                 << " MiB\n"
                 << "weights:     " << llvm::format("%.2f", toMiB(weightBytes))
                 << " MiB in " << weightCount << " tensors\n"
                 << "activations: " << llvm::format("%.2f", toMiB(peakBytes))
                 << " MiB at the peak, op #" << peakIndex << " " << peakName
                 << "\n"
                 << "             ("
                 << llvm::format("%.2f", toMiB(totalBytes))
                 << " MiB if nothing were freed)\n"
                 << "total peak:  "
                 << llvm::format("%.2f",
                                 toMiB(inputBytes + weightBytes + peakBytes))
                 << " MiB\n"
                 << "unknown:     " << unknownCount << " tensors\n";
    markAllAnalysesPreserved();
  }
};

} // end namespace

void registerPeakMemoryPass() { PassRegistration<PeakMemoryPass>(); }
