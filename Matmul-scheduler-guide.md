This page is intended as a high-level guide to the matmul scheduler.

# Matched patterns

Currently, the matmul scheduler matches fusion segments with a single matmul, signalled by the presence of an `MmaOp` expression. Additionally, there can be an epilogue (sequence of pointwise operations involving the MmaOp output), and multiple fusion output tensors. We currently do not support pointwise prologue fusion or multiple MmaOps. We also don't directly support using the same tensor as both the A and B operand (I think?). These restrictions may be lifted in the future.

# Basic Functions

The `MmaOp` is also used to generate an [mma PTX instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-multiply-accumulate-instructions), so the fundamental goal of the matmul scheduler is to efficiently load the operands, prepare the shapes to be used as inputs to these instructions, then prepare the outputs to be stored back to global memory.

The following is pseudocode for the `scheduleMatmul` function:
```c++
scheduleMatmul(TensorView* A, TensorView* B, MmaOp* mma, const std::vector<TensorView*>& outputs, MatmulParams& params) {
  // canonicalize axes of operands via merge/reorder to BMNK
  // 
}
```

# Details