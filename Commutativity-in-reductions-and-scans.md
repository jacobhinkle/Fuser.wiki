The usual reduction operations (`sum`, `prod`, `min`, and `max` as well as their bitwise counterparts) are all __commutative__, meaning for all $x$ and $y$, $x \cdot y = y \cdot x$ where $\cdot$ represents the particular binary operation. In this note, I'll show what this entails and what we lose when studying _non-commutative_ binary operations.

## Example problem

As a simple example, consider a case where we are given a 2D array $T\in M^{2\times 2}$ whose entries are $a,b,c,d\in M$ for some space $M$:

$$
M = \left(\begin{array}{cc}
 a & b \\
 c & d
\end{array}\right)
$$

$M$ could be the real or natural numbers, a vector space, or any other space endowed with a binary operation $\cdot$. Initially we only assume the operation is _associative_. In nvfuser we would represent this tensor as something like `T0[ iS0{2} iS1{2} ]`.

## Multidimensional reduction and r-factor

Now suppose we want to reduce this tensor over both axes.

```c++
// t0: [ iS0{2} iS1{2} ]
auto t1 = reduce(t0, {0, 1});
// t1: [ rS0{2} rS1{2} ]
```

Associativity implies that all of the following are equal:

$$
\begin{align}
((a\cdot b)\cdot c)\cdot d&\quad \mbox{(left association)} \\
a\cdot(b\cdot(c\cdot d)) &\quad \mbox{(right association)} \\
(a\cdot b)\cdot (c\cdot d) &\quad \mbox{(hierarchical reduction)}
\end{align}
$$


## Axis reordering

## Scans
