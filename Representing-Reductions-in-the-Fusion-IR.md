
| :exclamation:  NOTE: This is a proposal to modify how we represent reductions in our IR. It does not reflect the current state of nvFuser. |
|--------------------------------------------------------------------------------------------------------------------------------------------|

# Summary

Currently, we only allow two types of reductions: `ReductionOp`, which folds an arbitrary `BinaryOp`, and `WelfordOp`, a specific type of fold that simultaneously computes the mean, variance, and number of elements reduced in a single pass. Specifically, we cannot compute argmax, single-pass softmax denominator, or weighted Welford without extensive modifications to nvFuser for each additional operation.

This document is a proposal for a new more general reduction representation that covers all these cases as well as horizontal and vertical grouping. It does so in a way that leverages our existing indexing and codegen machinery and will drastically reduce the amount of runtime code we need to include by moving all reductions into the main kernel function.

| :memo:  NOTE: To avoid confusion with our existing system, I refer to reductions in this new system as "folds" |
|----------------------------------------------------------------------------------------------------------------|

# Proposal

For more detailed background on the general problems we are trying to solve, see [[Abstraction for Fold and Scan]].

I propose to introduce a new `IterType` called `Fold`. Axes with this type are participating in a fold that will ultimately reduce this axis.  `IterType::Fold` follows these semantics:

- There is only one op that introduces `IterType::Fold` called `std::pair<std::vector<TensorView*>, std::vector<TensorView*>> beginFold(std::vector<TensorView*> tvs, std::vector<Val*> inits, const std::vector<int>& dims)` and associated expr called `BeginFold`. Note that each element of `inits` can be a scalar or a `TensorView`. The lenght of the inputs must match, and matches both of the output vectors. The two outputs are vectors of `TensorView`s with the same shape as their corresponding `tv` but with the axes specified by `dims` having `Fold` as their `IterType`; they represent the previous reduction value (or init) and the current input value, respectively.
- Fusion outputs cannot have any `IterType::Fold` axes.
- There is only one op that can consume `IterType::Fold` axes called `std::vector<TensorView*> endFold(std::vector<TensorView*> fold_tvs, BeginFold* begin)`. It has an associated IR node called `EndFold`. The output `TensorView*`s are the same shape as those in `fold_tvs` but all `IterType::Fold` dimensions corresponding to `begin` are converted to `IterType::Reduction`. This closes the "loop" while maintaining the DAG property of the fusion by setting an attribute on `begin` pointing to `fold_tv`; this lets us codegen a loop that updates the reduction value for the next iteration. Note that at that point `Fusion` represents an [abstract semantic graph](https://en.wikipedia.org/wiki/Abstract_semantic_graph) with cycles instead of a DAG.
- Ops propagate `IterType::Fold` in the same way they propagate `IterType::Iteration`. That means we form connected sub-DAGs that I'll refer to as "reduction groups".
- *Reduction groups can be nested* (This is TBD, and needs a motivating example, but it seems possible).
- `TensorView`s in a producer-consumer pair must be inlined at a position not left of their inner-most `IterType::Fold` axis. This is because we must generate a single loop for each axis in a reduction group.
- **Inlining** - (TBD). Ideally we would place no further restrictions on inlining so that we could compute non-folded values on demand even for grouped reductions. However it might be simpler to iniitally forbid inlining of non-`Fold` axes with `Fold` axes.

# Examples

### Simple sum

```c++
auto tv0 = makeSymbolicTensor(3); // [ iS0{i0} iS1{i1} iS2{i2} ]
/* Note below I'm using a helper signature that looks like
 *   std::pair<TensorView*, TensorView*> beginFold(TensorView* tv, TensorView* init, const std::vector<int64_t>& dims) {
 *     const auto& [curtv, nexttv] = beginFold({tv}, {init}, dims);
 *     return {curtv, nexttv};
 *   }
 */
auto& [tv1, tv2] = beginFold(tv0, fusion->zeroVal(), {1});
// tv1 [ iS3{i0} fS4{i1} iS5{i2} ] represents the current reduction (initialized to zeroVal)
// tv2 [ iS6{i0} fS7{i1} iS8{i2} ] represents a particular value of tv0 contributing to the sum
// 
auto tv3 = add(tv1, tv2); // [ iS9{i0} fS10{i1} iS11{i2} ]
auto tv4 = endFold(tv3, tv1->definition()->as<BeginFold>()); // [ iS12{i0} rS13{i1} iS14{i2} ]
fusion->addOutput(tv4);
```

Of course this would be implemented inside the `sum` op. However, writing it this way allows us to generalize reductions beyond the simple binary op case, replacing the definition of `tv3` with more complicated expressions, or reducing multiple values at once. The following examples demonstrate that.

### Argmax

```c++
auto tv0 = makeSymbolicTensor(3); // [ iS0{i0} iS1{i1} iS2{i2} ]
// Now we generate a tensor representing the position of each element along axis 1
auto tv3 = iota(tv0->axis(1)->extent()); // [ iS9{i1} ]
auto tv4 = broadcast(tv3, {true, false, true}); // [ bS10{1} iS11{i1} bS12{1} ]
auto& [curtvs, nexttvs] = beginFold(
    {tv0, tv4},
    {IrBuilder::create<Val>(-std::numeric_limits<double>::infinity(), IrBuilder::create<Val>(-1)},
    {1});
auto tv1 = curtvs.at(0);
auto tv2 = nexttvs.at(1);
auto tv5 = curtvs.at(2);
auto tv6 = nexttvs.at(3)
// tv1 [ iS3{i0} fS4{i1} iS5{i2} ]
// tv2 [ iS6{i0} fS7{i1} iS8{i2} ]
// tv5 [ iS13{i0} fS14{i1} iS15{i2} ]
// tv6 [ iS16{i0} fS17{i1} iS18{i2} ]
// condition that determines if we should update max/argmax
auto tv7 = gt(tv2, tv1); // [ iS19{i0} fS20{i1} iS21{i2} ]
// updated max
auto tv8 = where(tv7, tv2, tv1); // [ iS22{i0} fS23{i1} iS24{i2} ]
// updated position
auto tv9 = where(tv7, tv6, tv5); // [ iS25{i0} fS26{i1} iS27{i2} ]
// Close the loops
auto& [tv10, tv11] = endFold({tv8, tv9}, tv1->definition()->as<BeginFold>()); // [ iS28{i0} rS29{i1} iS30{i2} ], [ iS31{i0} rS32{i1} iS33{i2} ]
fusion->addOutput(tv10);
fusion->addOutput(tv11);
```

### Online Softmax (sumexp)

### Welford

#### Weighted/Masked Welford

In this formulation, weights can easily be used by changing `N` to a `Float` and taking it as an input. We still fold it just like we did before.

# Scheduling

Scheduling is slightly different with these `Fold` dimensions than with our current `ReductionOp`. In a `ReductionOp`, the order of the scheduled reduction dimensions doesn't matter, other than determining inlining with other ops; the reduction still proceeds by performing warp then block then grid reduction. Essentially that means the op itself implicitly runs a subnetwork that looks something like `[... rBx rTy rTx]`. With `Fold` dimensions, we will be generating loops for that subnetwork ourselves, so it is important that we schedule it properly.

Note that grouped reductions can be done easily with this setup, by placing `Serial` dimensions inside the other dimensions. **TODO: grouped reduction examples**.

# Expected Challenges

### RFactor

We will need to replay loops similar to what's done in double buffering and loop rotation.

### Allreduce

Do we need to generate special code for broadcasting after reductions? Is this only for block reductions? See [fuseReductionsAndBroadcasts](https://github.com/NVIDIA/Fuser/blob/1110b0aff240e46604283ac4f9fcfe27bc276ff8/csrc/device_lower/analysis/fused_reduction.cpp#L346) and [fuseWarpReduce](https://github.com/NVIDIA/Fuser/blob/1110b0aff240e46604283ac4f9fcfe27bc276ff8/csrc/device_lower/pass/warp_reduce.cpp#L475)

For warp and block reduction, we could generate a new tensor at lowering that extracts the final reduction but is broadcast to all the input sizes. I think we only want to do this fusion when those are the outer-most reduction level.

### Semaphore buffers

without a single `ReductionOp`, we will need to associate a global TensorIndex to each reduction group, for each "simple" grid-parallelized loop nest (i.e. each loop only contains one expression, another grid-parallelized loop).

### Grid reduction

Grid reductions currently make use of a block reduction step in order to use non-participating threads in the last block to help sum the previous contributions. This is possible but it will complicate the codegen for grid reductions.

# Plan

- Create `IterType::Fold`, `BeginFold`, `EndFold`, `beginFold`, and `endFold` in the definition IR. Test that the semantics work, without codegen implemented.
- Codegen for all-serial folds.
- Codegen for warp and block folds.
- Codegen grid folds. This includes allocating semaphore buffers in the IR at lowering so that they are properly allocated/indexed as global `TensorIndex`.
- Propagator for transforms/parallelization within a fold group.
- Rfactor for fold groups.
- Create an automatic scheduler for folds.
- Detect allreduce at lowering and make this efficient (HOW?).

# Possible future directions

It is tempting to build unfolding into this system. In particular, allreduce might be seen as a fused fold+unfold. Additionally, with enough flexibility we might even implement other algorithms like [parallel scan](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda) (prefix sum) or [bitonic sort](https://developer.nvidia.com/gpugems/gpugems2/part-vi-simulation-and-numerical-algorithms/chapter-46-improved-gpu-sorting). To do this, maybe we could provide alternatives to `endFold` that would start an unfold. If an axis is both folded and unfolded, it would output an `IterType::Iteration` axis instead of `IterType::Reduction`. There are still some details missing about how to implement these algorithms with just these primitives (maybe we also need to make the indexes available as `TensorView`s or something)...

## Scan (prefix sum)

We could potentially use a similar abstraction to represent scan. We could have an argument that determines whether the `IterType::Fold` axes are converted to `Reduction` or `Iteration`, with `Iteration` indicating that this fold is a scan. We could then lower this differently by reversing for loops and using parallel trees that end at rank 0 (which is how we currently do reductions). Otherwise we could proceed forward through serial loops and use parallel reductions that end at rank `n-1` (which we don't yet support).

One issue with this approach is that if implemented naively it would not support scans that are larger than one wave, since we would need to have a butterfly communication pattern that waits on the final rank to be computed between stages. For example, we would wait for the down sweep to collect the total sum into rank `n-1` before starting the up sweep which requires all the ranks to compute their entries. If there is more than one wave this will cause a deadlock between the sweeps.

Instead, we should take care to implement the grid butterfly communication in such a way that only the required lower ranks must post their data before the second sweep can take place. In fact it would be great if we could reduce the global memory requirement by overwriting the data for those lower ranks when needed, while ascending levels of the tree. Note that usually we would use two kernels to do this: see [^1] (section 39.2.4) where they discuss saving off the partial scan results for each block then performing another scan over those block sums, then adding that scan to every element in the original partial scan results. Below is an alternative that runs in a single kernel and might be slower.

#### Parallel inclusive scan

Suppose we have `N` blocks that each have a single value `x[i]` in local memory and we need to compute an inclusive prefix sum for those (for example `x[i]` could be the total sum for that block). Also assume there is at least a whole warp of threads available to help out in each of those blocks.

- Use two global work buffers: `partials` and `swept_phase`. The `swept_phase` tensor has one entry for each element in `partials` and is zero-initialized.
- (Up sweep) initialize `s = 1` and loop
  - If `s > i` or `s & i == 0` break (i.e. loop through all consecutive high bits starting at least significant.
  - Wait for `swept_phase[i-s] == 1`
  - Update `x[i] = binOp(partials[i], x[i])`
  - Set `s <<= 1`
- write `x[i]` to `partials[i]`
- set `swept_phase[i] = 1`
- (Down sweep)
  - Mask out all but the least significant bit of `i+1`. Call this number `t = (i + 1) & (~ i)`. This is basically how we find the "alignment" of the number `i + 1`.
  - If `t == i + 1`
    - set `swept_phase[i] = 2` if there are more uses of this (i.e. if `t != 1`, see below). Otherwise set `swept_phase[i] = 0` to clean up the semaphore.
  - Otherwise
    - wait for `swept_phase[i - t] == 2`.
    - set `x[i] = binOp(partials[i - t], x[i])`.
    - If (condition that this is the last use of `partials[i-t]` i.e. `t == 1` with caveats, see below)
      - set `swept_phase[i-t] = 0`.
    - Otherwise (there are more uses of this partial sum)
      - write `partials[i] = x[i]` and set `swept_phase[i] = 2`.

Notice that we can actually use half of the work space since we only need to communicate half of the values in each phase. We can accomplish this by simply replacing `partial[i]` with `partial[i / 2]` in the above algorithm and using half as large an allocation.

The above should be enough to implement this scheme from [wikipedia's article on prefix sum](https://en.wikipedia.org/wiki/Prefix_sum):

![](https://upload.wikimedia.org/wikipedia/commons/thumb/8/81/Prefix_sum_16.svg/300px-Prefix_sum_16.svg.png)

How do we know when there are more uses of a number at position `i-t`? We can look at the position of the least significant bit to find that out. If `t == 1` then we are done with `partials[i - t]`. These are always the last ones to access a value (see diagram). TODO: handle sizes that are not a power of two in this condition.

#### Parallel exclusive scan

In order to combine inner scans with outer scans, we first do the inner scan, then we collect the inner sums and do an outer exclusive scan, adding the result to every element of the inner scan result. A parallel scan is given in [^1] but uses two kernels. Still, their figure for an exclusive scan down sweep is illustrative:

![](https://developer.download.nvidia.com/books/gpugems3/39fig04.jpg)

Note that the top row is the same as the up-sweep result from an inclusive scan.

TODO: Analyze the scan above which uses multiple kernels (see below)

Consider what happens if we pre-compose a shift to the right by one index in the up-sweep phase of the inclusive scan. If we did that and used the exact same down-sweep, we would wind up with an exclusive scan. But notice that the first stage of the up-sweep consists of all odd ranks adding the element to their left to their own value. Shifting to the right would mean that every odd rank would add `x[i-2]` with `x[i-1]` instead, meaning we would do double the communication in the first stage, which is the heaviest IO stage of the whole scan. Instead, we can just redefine that stage such that every _even_ element adds the element to its left then places the result in the position to its _right_ in the work buffer. After that first stage, the algorithm would proceed as normal.

### Multi-op scan (multi-kernel)

It will probably be more efficient in some cases to segment the Fusion and launch multiple kernels to complete the scan. This is because we would ideally like to do block scans then scan those block reductions and finally add the block-wise scan output to the original block scans. This is pretty tricky to do, but we could potentially represent it in the fusion with multiple IR fold groups by rfactoring. This would need to be done in conjunction with segmentation in order to generate multiple kernels, just like how two-kernel split-K works.

[^1]: https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda