# 0008 — Graph analysis: one `Graph` type, explicit conversion and reading rules

Date: 2026-12-08. Status: accepted for stage G1. Stages G2 to G5 (null models, tests, outputs,
strength and geometry null models) add their decisions to this record.

## Question

The SFB proposal (WP3a) asks for graph analysis of structural connectivity next to the
time-series connectivity that dirconn estimates. Structural matrices come from external tools,
for example MRtrix3 `tck2connectome` in Neurodesk. Functional matrices come from dirconn
estimators, some of them directed, antisymmetric, signed or complex. How should one module accept
both, without silent conversions that change the meaning of the values?

## Decision

**One subpackage, one input type.** `dirconn.graph` holds the {class}`~dirconn.graph.Graph` data
class, thresholding and graph metrics. Both kinds of connectivity become a `Graph`:
`Graph.from_connectivity` for a `Connectivity` result, `Graph.from_array` and
`dirconn.io.connectome.read_connectome` for an external matrix. Graph analysis is not an
estimator, so it is not in the method registry (the registry holds `TimeSeries -> Connectivity`
methods only). The terms are defined in [the glossary](../glossary.md).

**Dependencies.** The runtime dependency is networkx (BSD), in the extra `graph`
(`networkx>=3.0`: version 3.0 is the first with `directed_edge_swap`, which stage G2 needs). The
metrics without networkx (degree, strength, clustering, efficiency, path length, assortativity)
use numpy and scipy. bctpy is GPL-3.0; dirconn is BSD-3-Clause. bctpy is therefore a test-only
dependency (extra `dev`): the tests compare the metrics with it, and no library module imports
it or copies its code. netneurotools is not used because it depends on bctpy.

**Dependency direction.** `dirconn.graph` imports `dirconn.data`, `dirconn.stats` and, inside
`Graph.from_connectivity` only, `dirconn.methods` (for `method_info`; the estimators reach
`dirconn.diagnostics` from there). It does not import `io`, `viz`, `simulation`, `validation` or the
app layer. `dirconn.io.connectome`
imports `dirconn.graph`. A contract in `[tool.importlinter]` enforces this.

### Conversion rules (`Graph.from_connectivity`)

The rule depends on the `MethodInfo` of the method that made the result. No rule applies `abs()`
unless the user sets `policy`.

| Rule | MethodInfo | Methods (0.3) | Conversion | `policy` |
|---|---|---|---|---|
| R1 | directed, not antisymmetric, not signed, real | gc, mtgc, dtf, pdc, gpdc, rpdc, ssgc, te, adtf, tpdc, wdtf | `W[i, j] = A[i, j]`, directed. A negative value raises an error, or becomes 0 with `negative="zero"` (the number is recorded). | None |
| R2 | directed, antisymmetric; or any result with a `net_direction` step | psi, trgc | If `A[i, j] > 0`, edge `i -> j` with weight `A[i, j]`. One edge at most per pair. | None |
| R3 | antisymmetric, not directed | imcoh | `"magnitude"`: `W = |A|`, undirected. | required |
| R4 | signed, not antisymmetric | pcmci | `"positive"`: `A > 0` only; `"negative"`: `-A` where `A < 0`; `"magnitude"`: `|A|`. | required |
| R5 | not directed, not signed, real | (test estimators) | Undirected. The values must be symmetric within `rtol=1e-8, atol=1e-12`; the graph uses `(A + A.T) / 2`. | None |
| R6 | complex | (none registered) | `"abs"`: modulus, then R5. `"imag"`: imaginary part, then R3 with `imag_policy="magnitude"`. | required |
| R7 | method not registered | external | Error: use `Graph.from_array` and state `directed`. | — |

The sign conventions of R2 were checked before the implementation: psi is positive when `i` leads
`j` (`methods/coherency.py`), trgc is positive for a net predictive flow from `i` to `j`
(`methods/time_reversal.py`), and `Connectivity.net_direction` is positive when the influence of
`i` on `j` is stronger. `tests/graph/test_convert.py` fixes them on a simulated lagged system.

Other conversion rules: NaN on the diagonal becomes 0; NaN or infinite values elsewhere raise an
error; a frequency or time axis with more than one value must be selected (`freq`, `band`,
`time`); the rule, the policies and `negative` are recorded in the provenance.

### Reading rules (`read_connectome`)

| Rule | Input | Behavior |
|---|---|---|
| C1 | Not square, a cell that is not a number, NaN, inf or a negative value | Error. |
| C2 | Undirected and exactly symmetric | Full matrix; `triangle` is None or `"full"`. |
| C3 | Undirected, not symmetric, `triangle=None` | Error. If one triangle is 0, the message proposes `triangle="upper"` or `"lower"`. |
| C4 | `triangle="upper"` (or `"lower"`) | The strict lower (upper) triangle must be 0; the stored triangle is mirrored. |
| C5 | `directed=True` with a `triangle` | Error. |
| C6 | `header="auto"` | The first line is a header if one of its cells is not a number; the names must equal the labels. |
| C7 | `header=True` or `False` | As given; no inference. |

The function never mirrors a triangle by inference: `tck2connectome` without `-symmetric` writes
the upper triangle, but a sparse full matrix can also have a lower triangle of 0 by chance.
A lookup table must have the indices 1 to n (index 0, the background, is ignored), because the rows
of a `tck2connectome` matrix are the parcel indices after `labelconvert`. Coordinates need
`coord_units` (`"mm"` or `"m"`) because `ChannelMeta.pos` is in metres and MRtrix3 writes
millimetres. Values on the diagonal (streamlines that start and end in one parcel) become 0 with a
warning.

### Metrics

| Metric | Directed | Weighted | Definition | Disconnected graph |
|---|---|---|---|---|
| degree | in and out | weights not used | number of edges | valid |
| strength | in and out | required | sum of weights | valid |
| clustering | Fagiolo "total" | weights divided by the largest weight | Onnela (undirected), Fagiolo (directed); 0 for a node with fewer than 2 neighbours; graph value is the mean | valid |
| global_efficiency | directed paths | edge lengths | mean of `1 / d_ij` over all ordered pairs `i != j`; an unreachable pair adds 0 | valid |
| path_length | directed paths | edge lengths | mean of `d_ij` over all ordered pairs `i != j` | NaN, `invalid:disconnected`, unless connected (undirected) or strongly connected (directed); never on the largest component |
| betweenness | yes | edge lengths | networkx `normalized=True` | valid; unreachable pairs add 0 |
| modularity | error | yes | Q of the Louvain partition of networkx, resolution 1, with a required `seed` | valid; `invalid:no_edges` without edges |
| assortativity | out-degree of the source and in-degree of the target | error | Pearson correlation (Newman 2003) | `invalid:constant_degree` if a degree sequence has variance 0 |

**Edge lengths.** `normalize="max"` (default) divides the weights by the largest weight;
`length="inverse"` (default) gives `1 / w`, `length="neglog"` gives `-log(w)` and needs every
weight in (0, 1) after normalization. In a binary graph every edge has a length of 1.

**Differences from the Brain Connectivity Toolbox**, found by the cross-validation in
`tests/graph/test_metrics_bct.py` (bctpy 0.6, 20 seeds, 30 nodes, absolute tolerance 1e-10):

- Clustering, global efficiency, characteristic path length, strength and undirected
  assortativity agree with BCT.
- Betweenness: BCT counts ordered pairs; networkx `normalized=True` equals the BCT count divided
  by `(n-1)(n-2)` for both graph types.
- Directed assortativity: BCT `assortativity_bin(flag=1)` uses the undirected formula, which
  averages the variances of the two edge ends. dirconn uses the Pearson correlation of Newman
  (2003), as networkx `degree_assortativity_coefficient(x="out", y="in")`.
- bctpy 0.6 `strengths_dir` returns only `in + out`, although its docstring lists three outputs.
- bctpy has no function for the modularity of a given partition; the tests use the Newman formula.

### Thresholding

`threshold(graph, density=d)` keeps `k = floor(d * M + 0.5)` edges (at least 1), where `M` is the
number of possible edges. The candidate edges are the edges with a weight more than 0, sorted by
weight (largest first) and, for equal weights, by `(i, j)` in row-major order. Because the order
does not depend on the density, the edge sets of a density grid are nested. The default grid is
0.05 to 0.30 in steps of 0.05. Proportional thresholding has a known bias when the overall
connectivity strength differs between groups (van den Heuvel et al. 2017, NeuroImage 152:437);
report and control the overall strength in group comparisons.

### Warnings of the `Graph` constructor

- Fewer than 10 nodes: graph metrics have little meaning.
- A functional graph with sensor nodes: volume conduction adds spurious edges.

Derived graphs (`threshold`) do not repeat these warnings.

## Consequences

- A result of a new method is converted correctly as soon as its `MethodInfo` is correct; a new
  combination of flags raises an error instead of a guess.
- An external matrix must state `directed`, and an asymmetric undirected file must state its
  triangle. This costs one argument and prevents a wrong graph.
- Stage G2 adds the null models and the tests on top of `threshold` and the metrics; their rules
  will be added here.
