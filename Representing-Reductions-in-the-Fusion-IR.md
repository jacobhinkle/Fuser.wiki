**NOTE: This is a proposal to modify how we represent reductions in our IR. It does not reflect the current state of nvFuser.**

# Background

# Proposal

I propose to introduce a new `IterType` called `Fold`. Axes with this type are participating in a fold that will ultimately reduce this axis.

# Expected Challenges

- **RFactor**