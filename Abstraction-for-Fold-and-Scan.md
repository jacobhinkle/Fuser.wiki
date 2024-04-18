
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