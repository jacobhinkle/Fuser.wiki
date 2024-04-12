**NOTE: This is a proposal to modify how we represent reductions in our IR. It does not reflect the current state of nvFuser.**

# Background

# Proposal

I propose to introduce a new `IterType` called `Fold`. Axes with this type are participating in a fold that will ultimately reduce this axis.

# Expected Challenges

### RFactor

We will need to replay loops similar to what's done in double buffering and loop rotation.

### Allreduce

Do we need to generate special code for broadcasting after reductions? Is this only for block reductions? See [fuseReductionsAndBroadcasts](https://github.com/NVIDIA/Fuser/blob/1110b0aff240e46604283ac4f9fcfe27bc276ff8/csrc/device_lower/analysis/fused_reduction.cpp#L346) and [fuseWarpReduce](https://github.com/NVIDIA/Fuser/blob/1110b0aff240e46604283ac4f9fcfe27bc276ff8/csrc/device_lower/pass/warp_reduce.cpp#L475)

### Semaphore buffers

without a single `ReductionOp`, we will need to associate a global TensorIndex to each reduction group, for each "simple" grid-parallelized loop nest (i.e. each loop only contains one expression, another grid-parallelized loop).