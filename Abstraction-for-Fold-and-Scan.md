Let $(M, \cdot, e)$ be a [monoid](https://en.wikipedia.org/wiki/Monoid) whose objects are elements of the set $M$ and having binary operation $\cdot:M\times M\to M$ for which $e\in M$ is a left and right identity: $\forall x\in M, e\cdot x = x$ and $\forall x\in M, x\cdot e = x$. We will discuss associativity in this setting.

First, consider a rooted [binary tree](https://en.wikipedia.org/wiki/Binary_tree) $T$ where each node has at most two children which are ordered (left and right). We refer to a node without children as a "leaf". Further assume that each leaf node $l \in T$ contains a monoid element; defined by a function $d:\textrm{Leaf}(T)\to M$. Then we can define the [fold](https://en.wikipedia.org/wiki/Fold_(higher-order_function)) of the data $d$ with respect to the tree $T$ by introducing a recursively-defined function $f_d: \textrm{nodes}(T)\to M$:

$$
\begin{align}
f_d(n) &= \begin{cases}
d(n) & \mbox{$n$ is a leaf} \\
f_d(\textrm{left}(n)) \cdot e & \mbox{$n$ has left but not right child} \\
e \cdot f_d(\textrm{right}(n)) & \mbox{$n$ has right but not left child} \\
f_d(\textrm{left}(n)) \cdot f_d(\textrm{right}(n)) & {otherwise}
\end{cases} \\
\textrm{fold}(T, d) &= f_d(\textrm{root}(T))
\end{align}
$$

Notice that this `fold` operation essentially takes a tree with data attached to the leaves and propagates it such that data is now defined at every node (as the value $f_d(n)$. Then it extracts the data corresponding to the root node. This is a very familiar way to represent computation (cf. [abstract syntax trees](https://en.wikipedia.org/wiki/Abstract_syntax_tree)).


TODO: generalize to nodes with 1 child.

### Sequential sum

A non-parallel sum of three elements would look like this

```mermaid
graph TD;
  s0["sum 0"] --> 0;
  s0 --> x0["x[0]"];
  s1["sum 1"] --> s0;
  s1 --> x1["x[1]"];
  s2["sum 2 (final sum)"] --> s1;
  s2 --> x2["x[2]"];
```

### Hierarchical parallel sum

A parallel sum of three elements might look like this

```mermaid
graph TD;
  s0["sum X"] --> x0["x[0]"];
  s0 --> x1["x[1]"];
  s1["sum Y"] --> x2["x[2]"];
  s1 --> x3["x[3]"];
  s2["sum Z (total sum)"] --> s0;
  s2 --> s1;
```