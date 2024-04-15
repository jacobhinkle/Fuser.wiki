This page is intended as a high-level guide to the matmul scheduler. Its scope is confined to nvFuser; for an excellent guide to GEMMs in CUDA, please refer to the [CUTLASS documentation](https://github.com/NVIDIA/cutlass/blob/main/media/docs/efficient_gemm.md) then return here to see how we implement these using nvFuser concepts.

# Matmul patterns

Currently, the matmul scheduler matches fusion segments with a single matmul, signalled by the presence of an `MmaOp` expression. Additionally, there can be an epilogue (sequence of pointwise operations involving the MmaOp output), and multiple fusion output tensors. We currently do not support pointwise prologue fusion or multiple MmaOps. We also don't directly support using the same tensor as both the A and B operand (I think?). These restrictions may be lifted in the future.

# Basic Functions

The `MmaOp` is also used to generate an [mma PTX instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-multiply-accumulate-instructions), so the fundamental goal of the matmul scheduler is to efficiently load the operands, prepare the shapes to be used as inputs to these instructions, then prepare the outputs to be stored back to global memory.

The following is pseudocode for the `scheduleMatmul` function:
```c++
scheduleMatmul(TensorView* A, TensorView* B, MmaOp* mma, const std::vector<TensorView*>& outputs, MatmulParams& params) {
  // canonicalize axes of operands via merge/reorder to BMNK

  // Split operands to form CTA, warp, and instruction tiles

  // Cache and set MemoryType on smem operand buffers

  // Cache and set CacheOp to ldmatrix or ldmatrix.trans for instruction tile operand buffers

  // Grid swizzle

  // Split K dimension for split-K

  // cache smem after mma_result for epilogue unswizzling

  // swizzle operand smem buffers

  // inline

  // set double buffering of operands and rotate the main loop if needed
}
```

# Details

## Tiling

For [efficient GEMM in CUDA](https://github.com/NVIDIA/cutlass/blob/main/media/docs/efficient_gemm.md), we must employ tiling. We use three nested levels of tiling: CTA tiles, warp tiles, and instruction tiles (called "thread tiles" in the diagram below).

![Tile diagram from CUTLASS docs](https://github.com/NVIDIA/cutlass/raw/main/media/images/gemm-hierarchy-with-epilogue.png)

**CTA tiles** represent the amount of work done by each CTA. For example, if the CTA tile size is 128 by 128, then the fusion's output matrix of size $M\times N$ will be partitioned into square chunks of size $128\times 128$, with each chunk computed separately by an individual CTA (or multiple in the case of split-K).

**Warp tiles** represent the amount of data loaded from global memory at a time. We cannot necessarily load all the operand data for a CTA tile into registers at once, so we split it up into warp tiles, which we process serially.

**Instruction tiles** are the smallest tile size, with M, N, K dimensions at most 16 (as of Ampere). These are determined by the hardware for a particular instruction. We split the warp tile into instruction tiles and pass these directly to the `mma` PTX instruction.

Note that the **output tile** or **epilogue tile** is of size `cta_tile.m` by `cta_tile.n` and is held in registers. The output tile register buffer is filled as we loop over the K dimension in the main loop. We then perform a separate loop (or two, if unswizzling) and store these into the global memory output.

## Circular buffering and loop rotation

TODO

## Shared memory epilogue unswizzling

TODO

## Split-K

TODO