The usual reduction operations (`sum`, `prod`, `min`, and `max` as well as their bitwise counterparts) all use __commutative__ operations, meaning for all $x$ and $y$, $x \cdot y = y \cdot x$ where $\cdot$ represents the particular binary operation. In this note, I'll show what this entails and what we lose when studying _non-commutative_ binary operations in relation to reduce and scan.

## Example problem

As a simple example, consider a case where we are given a 2D array $T\in M^{2\times 2}$ whose entries are $a,b,c,d\in M$ for some set $M$:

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

The ordering of inner and outer axes means that there is an implicit lexicographic ordering to elements of any tensor in nvfuser; in this case that ordering is simply $a, b, c, d$. A multidimensional reduction must preserve that order when feeding into the binary operation. Associativity implies that all of the following are equal:

$$
\begin{align}
((a\cdot b)\cdot c)\cdot d&\quad \mbox{(left association)} \\
a\cdot(b\cdot(c\cdot d)) &\quad \mbox{(right association)} \\
(a\cdot b)\cdot (c\cdot d) &\quad \mbox{(hierarchical reduction)} \\
(a\cdot (b\cdot c))\cdot d & \\
a\cdot((b\cdot c)\cdot d) &
\end{align}.
$$

These are all of the possible patterns (ignoring the fact that we can multiply any element by the identity if one exists). For an associative operation we commonly omit the parentheses because the result is independent of them; parentheses are merely a computational detail. Also notice that the "hierarchical reduction" above corresponds to

```c++
tv1->rFactor({1}); // reduce inner axis before outer axis
```

What we cannot do generally is reorder elements. For example, this is not necessarily equal to the desired reduction:

$$
(a\cdot c)\cdot (b\cdot d)
$$

Since the operation is associative this is the element $a\cdot c \cdot b \cdot d$ and it's easy to see that we have swapped elements $b$ and $c$ compared to the correct reduction value $a\cdot b \cdot c \cdot d$. However, notice that this is equivalent to the following computation:

```c++
tv1->rFactor({0}); // reduce axis 0 then axis 1
```

rFactoring the outer axes gives an incorrect result unless the binary operation is commutative. To summarize, **the implicit lexicographic ordering of tensor elements means unless the operation is commutative we can only rfactor inner axes**.

## Axis reordering

The leaf domain determines the order in which we loop over elements in a tensor. As mentioned above, the rfactor domain indicates the order in which we need to perform an associative non-commutative reduction. Still, one could imagine that we could perform a an outer reduction first then adjust it in some way that we can do the inner reduction afterword and preserve correctness. However, this is not possible for the same reason rfactor can only be applied to inner axes for non-commutative reductions. In other words, **a multidimensional reduction computes the same result as a sequence of single-axis reductions in inner-to-outer order.** In fact, computationally this is usually what is actually done, with these reductions fully inlined with one another, except we reorder grid dimensions to be outside block parallelized dimensions.

## Scans

We are used to thinking of scans in a single dimension. However, we can define scans over multiple dimensions using the lexicographic ordering. For our example above, this would be

$$
\mathrm{inclusiveScan}(T, \lbrace 0, 1\rbrace) = 
\left(\begin{array}{cc}
a & a\cdot b \\
a\cdot b \cdot c & a \cdot b\cdot c \cdot d
\end{array}\right).
$$

If we reordered the axes, we would instead compute this, which is incorrect:

$$
\mathrm{inclusiveIncorrectScan}(T, \lbrace 0, 1\rbrace) = 
\left(\begin{array}{cc}
a & a\cdot c\cdot b \\
a\cdot c & a\cdot c \cdot b \cdot d
\end{array}\right).
$$

This is incorrect since we have swapped $b$ and $c$. Note that it is incorrect even if $\cdot$ is commutative. In other words, **it is never safe to reorder axes or perform outer rFactor of a multi-dimensional scan operation**.

# Summary

To summarize, these are the supported scheduling operations (columns) for each definitional op (rows):

|            | merge | split | inner rFactor | outer rFactor | reorder |
|------------|-------|-------|---------------|---------------|---------|
| assoc. reduction | yes | yes | yes | no | no |
| assoc. + comm. reduction | yes | yes | yes | yes | yes |
| assoc. scan | yes | yes | yes | no | no |
| assoc. + comm. scan | yes | yes | yes | no | no |