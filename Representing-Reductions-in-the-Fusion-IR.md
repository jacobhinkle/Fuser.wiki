
| :exclamation:  NOTE: This is a proposal to modify how we represent reductions in our IR. It does not reflect the current state of nvFuser. |
|--------------------------------------------------------------------------------------------------------------------------------------------|

# Background

# Proposal

I propose to introduce a new `IterType` called `Fold`. Axes with this type are participating in a fold that will ultimately reduce this axis.  `IterType::Fold` follows these semantics:

- There is only one op that introduces `IterType::Fold` called `std::pair<TensorView*, TensorView*> beginFold(TensorView* tv, Val* init, const std::vector<int>& dims)` and associated expr called `BeginFold` with two inputs and two outputs. Note that `init` can be a scalar or a `TensorView`. The two outputs are `TensorView`s with the same shape as `tv` but with the axes specified by `dims` having `Fold` as their `IterType`; they represent the previous reduction value (or init) and the current input value, respectively.
- Fusion outputs cannot have any `IterType::Fold` axes.
- There is only one op that can consume `IterType::Fold` axes called `TensorView* endFold(TensorView* fold_tv, BeginFold* begin)`. It has an associated IR node called `EndFold`. The output `TensorView*` is the same shape as `fold_tv` but all `IterType::Fold` dimensions corresponding to `begin` are converted to `IterType::Reduction`. This closes the "loop" while maintaining the DAG property of the fusion by setting an attribute on `begin` pointing to `fold_tv`; this lets us codegen a loop that updates the reduction value for the next iteration.
- Ops propagate `IterType::Fold` in the same way they propagate `IterType::Iteration`. That means we form connected sub-DAGs that I'll refer to as "reduction groups".
- *Reduction groups can be nested* (This is TBD, and needs a motivating example, but it seems possible).
- `TensorView`s in a producer-consumer pair must be inlined at a position not left of their inner-most `IterType::Fold` axis. This is because we must generate a single loop for each axis in a reduction group.
- **Inlining** - (TBD). Ideally we would place no further restrictions on inlining so that we could compute non-folded values on demand even for grouped reductions. However it might be simpler to iniitally forbid inlining of non-`Fold` axes with `Fold` axes.

# Examples

### Simple sum

### Argmax

### Online Softmax (sumexp)

### Welford

# Expected Challenges

### RFactor

We will need to replay loops similar to what's done in double buffering and loop rotation.

### Allreduce

Do we need to generate special code for broadcasting after reductions? Is this only for block reductions? See [fuseReductionsAndBroadcasts](https://github.com/NVIDIA/Fuser/blob/1110b0aff240e46604283ac4f9fcfe27bc276ff8/csrc/device_lower/analysis/fused_reduction.cpp#L346) and [fuseWarpReduce](https://github.com/NVIDIA/Fuser/blob/1110b0aff240e46604283ac4f9fcfe27bc276ff8/csrc/device_lower/pass/warp_reduce.cpp#L475)

### Semaphore buffers

without a single `ReductionOp`, we will need to associate a global TensorIndex to each reduction group, for each "simple" grid-parallelized loop nest (i.e. each loop only contains one expression, another grid-parallelized loop).