cmake_minimum_required(VERSION 3.20)
project(peak-memory-analyzer LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# torch-mlir is expected next to this repo.
set(TORCH_MLIR_DIR "${CMAKE_SOURCE_DIR}/../torch-mlir" CACHE PATH "torch-mlir source folder")
set(TORCH_MLIR_BUILD "${TORCH_MLIR_DIR}/build")

# Use the MLIR that torch-mlir built, so the versions always match.
find_package(MLIR REQUIRED CONFIG PATHS "${TORCH_MLIR_BUILD}/lib/cmake/mlir" NO_DEFAULT_PATH)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(HandleLLVMOptions)  # same warning and assertion flags as LLVM
# LLVM is built without C++ RTTI, so our code must be too.
if(NOT LLVM_ENABLE_RTTI)
  add_compile_options(-fno-rtti)
endif()

include_directories(
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
  "${TORCH_MLIR_DIR}/include"                     # hand-written headers
  "${TORCH_MLIR_BUILD}/tools/torch-mlir/include"  # generated headers
)

add_executable(peak-mem-opt
  src/peak-mem-opt.cpp
  src/PeakMemoryPass.cpp
)

# torch-mlir does not export CMake targets, so link its libraries by path.
target_link_libraries(peak-mem-opt PRIVATE
  "${TORCH_MLIR_BUILD}/lib/libTorchMLIRTorchDialect.a"
  "${TORCH_MLIR_BUILD}/lib/libTorchMLIRTorchUtils.a"
  # What the torch dialect needs:
  MLIRCastInterfaces
  MLIRDialectUtils
  MLIRSparseTensorDialect
  # What our tool and pass need:
  MLIRFuncDialect
  MLIRIR
  MLIROptLib
  MLIRPass
)
