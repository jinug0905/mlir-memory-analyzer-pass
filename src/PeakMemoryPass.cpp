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

// toMiB()
double toMiB(int64_t bytes) { return bytes / (1024.0 * 1024.0); }

// getTorchName()
// - return real name of Ops from its attribute
// - Some Ops without their own definition are named "torch.operator"
StringRef getTorchName(Operation *op) {
  if (auto generic = dyn_cast<torch::Torch::OperatorOp>(op))
    return generic.getName();
  return op->getName().getStringRef();
}

// isViewOp()
// - These ops that never allocate.Results just point into their operand's memory.
// - (reshape is left out on purpose, because it sometimes copies)
bool isViewOp(Operation *op) {
  return llvm::is_contained(
      {"torch.aten.view", "torch.aten.permute", "torch.aten.transpose.int",
       "torch.aten.select.int", "torch.aten.slice.Tensor",
       "torch.aten.unsqueeze", "torch.aten.squeeze.dim", "torch.aten.expand",
       "torch.aten.split.Tensor", "torch.aten.split_with_sizes",
       "torch.aten.chunk", "torch.aten.unbind.int", "torch.prim.ListUnpack"},
      getTorchName(op));
}

// isInPlaceCandidate()
// - These ops often run in place by Pytorch eager mode
// - option on like (inplace=True, +=).
bool isInPlaceCandidate(Operation *op) {
  return llvm::is_contained(
      {"torch.aten.relu", "torch.aten.add.Tensor", "torch.aten.hardswish",
       "torch.aten.hardsigmoid", "torch.aten.hardtanh", "torch.aten.silu"},
      getTorchName(op));
}

// findMemoryOwner()
// Trace back to the value that owns the memory

// %x = conv(...)        <- owns the memory
// %y = view(%x)
// %z = transpose(%y)    findMemoryOwner(%z) returns %x
Value findMemoryOwner(Value value, const DenseSet<Operation *> &sharing) {
  while (Operation *def = value.getDefiningOp()) {
    if (!sharing.contains(def))
      break;
    value = def->getOperand(0);
  }
  return value;
}

// findLastUse()
// last op that needs this value's memory

// findLastUse(%a, 5)
//  user #6 view (shares)        -> 6, follow %b
//    user #7 transpose (shares) -> 7, follow %c
//      user #9 mm (new memory)  -> 9, stop
// returns 9
int findLastUse(Value value, int lastUse,
                const DenseMap<Operation *, int> &opIndex,
                const DenseSet<Operation *> &sharing) {

  for (Operation *user : value.getUsers()) {
    lastUse = std::max(lastUse, opIndex.lookup(user));

    // passesOn: can this user's results still reach value's memory?
    // 1. user puts the value in a list.
    // 2. user shares memory, and it's this value's memory.

    //  %l = ListConstruct(%a, %b),             asking %a -> true  (the list holds %a)
    //  %r = add(%a, %b) (reuse-inplace=true),  asking %a -> true  (%r reuses %a)
    //  %r = add(%a, %b) (reuse-inplace=true),  asking %b -> false (%b is only read)
    //  %y = mm(%a, %w),                        asking %a -> false (%y is new memory)
    bool passesOn = isa<torch::Torch::PrimListConstructOp>(user) ||
                    (sharing.contains(user) && user->getOperand(0) == value);
    if (passesOn){
      for (Value result : user->getResults()){
        lastUse = findLastUse(result, lastUse, opIndex, sharing);
      }
    }
  }
  return lastUse;
}

// getTempBytes()
// - Memory an op uses only while it runs for temp space
// - It appears nowhere in the IR.
int64_t getTempBytes(Operation *op) {
  // On CUDA, max_pool2d also builds the position of every maximum
  // (int64, 8 bytes per output element), even though it returns only values.
  if (getTorchName(op) != "torch.aten.max_pool2d")
    return 0;

  auto type = dyn_cast<torch::Torch::BaseTensorType>(op->getResult(0).getType());
  if (!type || !type.areAllSizesKnown())
    return 0;

  int64_t elements = 1;
  for (int64_t size : type.getSizes())
    elements *= size;
  return elements * 8;
}

// Peak Memory pass structure
struct PeakMemoryPass : public PassWrapper<PeakMemoryPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PeakMemoryPass)

  StringRef getArgument() const final { return "torch-peak-memory"; }
  StringRef getDescription() const final { return "Estimate peak inference memory"; }

  // default constructor
  PeakMemoryPass() = default;

  // copy constructor
  PeakMemoryPass(const PeakMemoryPass &other) : PassWrapper(other) {}

  Option<bool> reuseInplace{
      *this, "reuse-inplace",
      llvm::cl::desc("Let relu, add, ... overwrite an input that dies there"),
      llvm::cl::init(false)};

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

    // Collects ops that need no new memory. where already exists
    // Views always and in-place
    DenseSet<Operation *> sharing;
    int reusedCount = 0;

    for (int index = 0, end = ops.size(); index < end; ++index) {
      Operation *op = ops[index];
      if (isViewOp(op)) {
        sharing.insert(op);
        continue;
      }
      if (!reuseInplace || !isInPlaceCandidate(op))
        continue;

      // op can overwrite its first operand only if all hold
      //  same type  - input and result match in shape and dtype
      //  activation - an op made the memory (not a model input or weight)
      //  dead after - nothing uses the memory after this op
      Value input = op->getOperand(0);
      Value owner = findMemoryOwner(input, sharing);
      Operation *def = owner.getDefiningOp();

      if (input.getType() == op->getResult(0).getType() && def &&
          isa<torch::Torch::BaseTensorType>(owner.getType()) &&
          !isa<torch::Torch::ValueTensorLiteralOp>(def) &&
          findLastUse(owner, 0, opIndex, sharing) == index)
        sharing.insert(op);
    }

    // freedAfter[i]: bytes of the activations whose last use is op i.
    std::vector<int64_t> freedAfter(ops.size(), 0);
    int64_t liveBytes = 0, peakBytes = 0, totalBytes = 0;
    int peakIndex = 0;
    StringRef peakName = "none";

    for (int index = 0, end = ops.size(); index < end; ++index) {
      Operation *op = ops[index];

      StringRef name = getTorchName(op);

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

        // Views and in-place results allocate nothing.
        if (sharing.contains(op)) {
          ++reusedCount;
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
        int lastUse = findLastUse(result, index, opIndex, sharing);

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

      // 2) Record the peak bytes, index, name, and Temporary memory if exist
      int64_t tempBytes = getTempBytes(op);
      if (tempBytes > 0)
        llvm::errs() << llvm::format("#%-4d %-48s", index, name.str().c_str())
                     << llvm::format("%6.2f MiB  temporary     ", toMiB(tempBytes))
                     << llvm::format("  live %6.2f MiB\n",
                                     toMiB(liveBytes + tempBytes));

      if (liveBytes + tempBytes > peakBytes) {
        peakBytes = liveBytes + tempBytes;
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
                 << "reused:      " << reusedCount
                 << " tensors needed no new memory\n"
                 << "unknown:     " << unknownCount << " tensors\n";
    markAllAnalysesPreserved();
  }
};

} // end namespace

void registerPeakMemoryPass() { PassRegistration<PeakMemoryPass>(); }
