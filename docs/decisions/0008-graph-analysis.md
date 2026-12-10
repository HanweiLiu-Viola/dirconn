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
  are in the next section.

## Stage G2: degree null model and graph tests

Date: 2026-12-09. Status: accepted for stage G2. The rules T1 to T10 below are binding for
`dirconn.graph.nulls`, `dirconn.graph.testing` and the Type I calibration
(`dirconn.validation.graph_calibration`). They were fixed before the code and before the
calibration ran. The first calibration showed that the AUC test is anti-conservative. On
2026-12-10 the AUC became descriptive; T7, T9 and T10 below give the revised rules, and the last
section of this ADR records the change.

### Scope

`null_replicate(graph, null="degree", rng=..., n_swaps_per_edge=10)` makes one null replicate.
`graph_test(graph, metrics, seed=..., ...)` tests graph-level metrics against the `degree` null
model. Node-level metrics are not tested. The `strength` null model (stage G4) and the `geometry`
null model (stage G5) raise `NullModelError`.

### Own edge-swap implementation instead of networkx

The plan named `nx.double_edge_swap` and `nx.directed_edge_swap`. dirconn does not use them:

- Their `nswap` counts *successful* swaps, and they do not return the number of attempts. The
  diagnostics need the attempts and the acceptance rate (T3, T4).
- They add the new edges without attributes, so the weights do not move with the edges.
- `directed_edge_swap` is a three-node swap, not the two-edge swap of Maslov and Sneppen (2002)
  and of the Brain Connectivity Toolbox (`randmio_und`, `randmio_dir`).

dirconn implements the swaps with numpy and the standard library. The null model does not need
networkx. `networkx>=3.0` stays the floor of the `graph` extra for betweenness and modularity. A
`slow` test compares the mean clustering of the dirconn null model with the networkx functions.

### T1 Input graph and `binarize`

- `graph_test` checks the input graph, not the thresholded graphs. The graph must have at least
  2 different weights more than 0. Otherwise (a binary graph, a graph with one weight value, a
  graph without edges) the function raises `GraphInputError`: the row-major tie order of
  `threshold` alone would select the edges. Use `null_replicate` and `graph_metrics` directly for
  such a graph.
- If at a density the weights of edge `k` and edge `k + 1` in the threshold order are equal, the
  tie order selects some edges. The function does not raise an error. It issues one warning for
  all such densities and records the number of tied candidate edges at the cut (`ties_at_cut`).
- `binarize` (default True) sets the type of the thresholded graphs. The observed value and the
  null replicates of a density use the same thresholded graph, so they have the same type. The
  metric checks of `graph_metrics` run on the thresholded graph of the first density before any
  computation: for example, `binarize=False` with `assortativity` raises `GraphMetricError`.

### T2 Edge swap and its node constraints

- **Undirected.** Select two different edges `{u, v}` and `{x, y}` uniformly; with probability
  1/2 use `(y, x)` for the second edge. Remove `{u, v}` and `{x, y}`; add `{u, x}` and `{v, y}`.
  Accept only if `u, v, x, y` are four different nodes and `{u, x}` and `{v, y}` are not edges.
- **Directed.** Select two different edges `a -> b` and `c -> d` uniformly. Remove them; add
  `a -> d` and `c -> b`. Accept only if `a != c`, `b != d`, `a != d`, `c != b` and `a -> d` and
  `c -> b` are not edges.
- With these constraints an accepted swap removes 2 edges and adds 2 edges that were not present,
  so it always changes the edge set. Degrees (in-degrees and out-degrees) do not change.
- The directed two-edge swap cannot reverse a directed 3-cycle, so it does not connect all
  graphs with the same in-degrees and out-degrees (Rao, Jana and Bandyopadhyay 1996, Sankhya A
  58:225). The
  dirconn model uses it because it is the model of the Brain Connectivity Toolbox and of most
  published work. The Type I calibration measures the effect on the tests.

### T3 `n_swaps_per_edge`

- `n_swaps_per_edge` is the number of swap **attempts** per edge. One replicate attempts
  `n_swaps_per_edge * n_edges` swaps if it has 2 or more edges, and 0 swaps otherwise. Rejected
  attempts count. The number of successful swaps is a result.
- The user value is `L_user`; the reference level is `L_ref = max(100, 10 * L_user)`.
- The pilot levels are `{1, 2, 5, 10, 20, 50, 100, L_user, L_ref}`, sorted, without duplicates,
  with 20 pilot replicates at each level and density.

### T4 Mixing diagnostics

The three diagnostics find poor mixing. **None of them shows that the Markov chain has
converged.** The Type I calibration is the test of the null model.

- **D1, edge overlap** (`overlap_observed`): the number of edges that a
  replicate shares with the thresholded observed graph, divided by the number of observed
  edges. It measures how far the chain moved from its start. Plateau check: if
  `|mean D1(L_user) - mean D1(L_ref)| > 0.02` in the pilot run, the density is
  `"not_converged"`.
- **D2, between-replicate overlap**: the shared edges of two replicates divided by the number of
  edges. Pilot: all 190 pairs of the 20 replicates at `L_ref`. Main run: the pairs `(2q, 2q+1)`.
  It estimates the overlap of two independent draws from the null model. The excess overlap
  `D1(L_user) - D2(L_ref)` is near 0 for a well-mixed chain. D2 is reported; it does not issue a
  warning.
- **D3, metric stability**: for each metric and density, the Welch statistic of the difference
  of the pilot means at `L_user` and `L_ref`. If its absolute value is more than the two-sided
  normal quantile at `0.05 / (number of metrics * number of densities)`, the density is
  `"not_converged"`.
- **Unmixed replicate**: a main replicate with D1 more than `mean D1(L_ref) + 0.05`. It stays in
  the test; the number is reported, and a warning is issued if more than 5 % of the replicates of
  a density are unmixed.
- `mixing_status` of a density is `"ok"`, `"not_converged"` (D1 plateau or D3 fails) or
  `"degenerate"` (T6).

### T5 Weights in the degree null model

- A weight moves with its edge. The weight multiset of a replicate is exactly the weight
  multiset of the input graph.
- **Directed:** `a -> d` gets the weight of `a -> b`, and `c -> b` gets the weight of `c -> d`. The
  weight follows the source node, so **the out-strength of every node is kept exactly**; the
  in-strength is not kept. The directed weighted `degree` model therefore fixes the in-degrees,
  the out-degrees, the out-strengths and the weight multiset. It is not symmetric: reversing all
  edges gives a different null model. A statistic that depends only on out-strengths has no
  variance in this model and cannot be tested with it.
- **Undirected:** the strengths are not kept.
- The replicate diagnostics report `strength_mre_in` and `strength_mre_out` (mean relative error
  over the nodes with a strength more than 0). `graph_test` with `binarize=True` (the default)
  does not use weights.

### T6 Graphs without swaps and invalid values

| Case | `null_replicate` | `graph_test` |
|---|---|---|
| 0 edges | copy; `attempted = successful = 0`; acceptance rate, D1 and reciprocity NaN | the input check (T1) fails first; `threshold` keeps at least 1 edge |
| 1 edge | copy; `attempted = 0`; acceptance rate NaN; D1 = 1 | the density is `"degenerate"` |
| 2 or more edges, every attempt rejected | copy; acceptance rate 0; D1 = 1 | if no main replicate of a density has a successful swap, the density is `"degenerate"` and a warning is issued; every `T_r = T_obs`, so `p = 1` and `z` is NaN, and the rows stay in their family |
| observed value invalid | — | `status` is the observed status; `p`, `p_adj`, `z` are NaN; the row is not in a family |
| replicate value invalid | — | the replicate is not in the null distribution of the row; `n_valid` is smaller; `n_valid = 0` gives `status = "invalid:no_valid_null"` and `p = NaN`; `n_valid < 2` gives `z = NaN` |

`graph_test` issues at most one warning of each kind per call and lists the rows or densities in
it. The kinds are: ties at the cut, not converged, unmixed replicates, degenerate densities,
`n_valid / n_null < 0.95`, and p-value resolution (T7).

### T7 p-values and their resolution

For a row with the observed statistic `T_obs` and `R = n_valid` valid replicate statistics `T_r`:

- `p_greater = (1 + #{T_r >= T_obs}) / (1 + R)`, `p_less = (1 + #{T_r <= T_obs}) / (1 + R)`,
  two-sided `p = min(1, 2 * min(p_greater, p_less))`. A tie counts on both sides (conservative).
- `z = (T_obs - mean(T_r)) / sd(T_r, ddof=1)`; NaN if the standard deviation is 0 or `R < 2`.
- This is not the definition of `stats/contrast.py`, which counts `|null| >= |observed|`. The
  null distributions of graph metrics are often skewed, and a graph metric has no natural
  centre at 0, so the two tails are counted separately.
- The smallest p-value of a row is `p_min = 1 / (n_valid + 1)` (a column of the table). In each
  family with `m` valid p-values, a row with `p_min > alpha / m` cannot pass the strictest
  threshold of Benjamini–Hochberg or Bonferroni; one warning lists these rows and asks for a
  larger `n_null`.

**Family.** The single-density tests of all graph-level metrics of one graph and one null model
are one family (`role = "primary"`). `adjust_pvalues` corrects the family with `correction`; NaN
p-values are not in the family. The AUC rows (`role = "descriptive"`) have no p-value and are not
in the family (T9). Node-level metrics are not tested.

### T8 Same metric settings for observed and null graphs

One internal function computes the metrics of the observed graphs and of every replicate with the
same `metrics`, `normalize` and `length`. Only the Louvain seed differs: `seed` for the observed
graphs, and one integer drawn from the replicate stream after the swaps for a replicate (T9). The
observed metrics at all densities are computed before any replicate, so an invalid setting
(for example `length="neglog"` with weights more than 1) raises an error before the slow part.

### T9 Product null and random streams

- **AUC.** The AUC is the trapezoidal integral of a metric over the density grid (at least 2
  densities). The null distribution of the AUC is a **product null**: the replicates of
  different densities are independent, and each starts from the thresholded observed graph of its
  density. The AUC of replicate `r` integrates `T_r(d_1), ..., T_r(d_K)`. Only replicates that are
  valid at every density are in the AUC null distribution. If the observed value is invalid at a
  density, the AUC row has the status of the first such density.
- **The AUC is descriptive.** The AUC row has the observed AUC, the mean of the null AUC and the
  number of complete replicates. `null_sd`, `z`, `p`, `p_adj` and `p_min` are NaN, because the
  product null does not give a calibrated AUC test (see the known risk below and the last
  section).
- **Streams.** Every pair (replicate, density) has its own stream:
  - main replicate: `null_rng(seed, r, d) = default_rng(SeedSequence(seed,
    spawn_key=(0x4E554C4C, r, round(d * 10**6))))`;
  - pilot replicate: `SeedSequence(seed, spawn_key=(0x50494C54, level, q, round(d * 10**6)))`.
  A replicate does not depend on the other densities of the grid, on `n_null` or on the other
  pilot levels. `null_rng` is public, so one replicate can be made again on its own. This
  replaces the plan's "one generator `RNGController(seed).child(r)` for all densities in grid
  order".
- **Known risk.** The observed edge sets are nested over the densities, so the observed metric
  values of different densities are correlated. The product null has independent densities. Even
  if every density on its own is a draw from the null model, the variance of the observed AUC can
  be larger than the variance of the null AUC, and the AUC test can reject too often. The Type I
  calibration with the `iid` design tested this directly, and the risk occurred.

### T10 Type I calibration criterion

- **Cells.** The test of each metric and density, and the family-wise rejection (below) of the
  family. The descriptive AUC rows have no test and no cell. Each cell is judged at
  `alpha = 0.05` and at `alpha = 0.01`.
- **Counts.** For a test cell, `X` is the number of observed graphs with a valid `p <= alpha`, and
  `N` is the number of observed graphs with a valid `p`. For a family-wise cell, `X` is the number
  of observed graphs with at least one corrected rejection in the family (under the global null,
  the false discovery rate equals this family-wise rate), and `N` is the number of observed
  graphs.
- **Interval.** `[L, U]` is the exact Clopper–Pearson interval at the confidence level
  `1 - 0.05 / K`, where `K` is the number of cells of the family times 2 (the two alpha values).
- **Decision.** A cell passes if and only if `L <= alpha` or `U <= 1.5 * alpha`.
- A cell with `N < 100` is `"insufficient"`: it is reported with its `N` and is not judged.
- The calibration passes if every judged cell of the `iid` design (undirected and directed)
  passes. The `hetero` design is computed and reported with the same code; it does not change
  the decision. The smoke test in CI uses the same code.
- The criterion is fixed before the run. It is not changed after the results are known, and a
  failed cell is not hidden by a different seed.

### Revision of 2026-12-10: the AUC is descriptive

- **Result of the first calibration.** In the first design, the AUC tests were the primary family
  and the single-density tests were the exploratory family. In the `iid` design every judged AUC
  cell failed: at `alpha = 0.05` the AUC tests rejected 9.6 % to 23.6 % (undirected) and 9.2 % to
  21.4 % (directed) of the null graphs. Every single-density cell and both family-wise cells of
  the exploratory family passed. The full tables are in `docs/graph_validation.md` at commit
  `81bc0bc`.
- **Cause.** The known risk of T9: the observed z-scores of adjacent densities are correlated
  (up to 0.65), and the product null has independent densities. The variance of the observed AUC
  z-score was 1.2 to 2.5 instead of 1. `docs/graph_validation_findings.md` gives the numbers.
- **Decision (by the project owner).** The single-density tests become the primary family. The
  AUC stays in the table as a descriptive value without a p-value. A nested null for the AUC is
  not part of stage G2.
- **What did not change.** The T10 criterion (cells of a family, Clopper–Pearson interval at
  `1 - 0.05 / K`, `L <= alpha` or `U <= 1.5 * alpha`, `N < 100` not judged), the designs, the
  seeds and the null replicates. The single-density p-values and their correction are the same
  as in the first run, because their family has the same members.
- **Records.** The 1500 records of the first run were converted, not run again: the roles were
  renamed, the AUC p-values were removed, and the warning kinds were checked against the new
  rules (no record changed). Seven units, run again with the new code, gave records identical to
  the converted records (all fields except the run time).
