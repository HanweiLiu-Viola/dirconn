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
| local_efficiency | error | edge lengths `1 / cbrt(w)`; `length="inverse"` only | Wang et al. (2017), as BCT `efficiency_wei(local=True)`: in the neighbourhood of node `i`, the mean of `cbrt(w_ij * w_ik) / d_jk` over ordered pairs `j != k`; 0 for a node with fewer than 2 neighbours; graph value is the mean | valid; unreachable pairs add 0 |
| participation_coefficient | error | strengths; a binary graph uses edge counts | node level only: `1 - sum_m (s_im / s_i)^2` for a partition the caller gives (`communities=`), not fitted to the graph; 0 for an isolate | valid |

**Edge lengths.** `normalize="max"` (default) divides the weights by the largest weight;
`length="inverse"` (default) gives `1 / w`, `length="neglog"` gives `-log(w)` and needs every
weight in (0, 1) after normalization. In a binary graph every edge has a length of 1.

**Differences from the Brain Connectivity Toolbox**, found by the cross-validation in
`tests/graph/test_metrics_bct.py` (bctpy 0.6, 20 seeds, 30 nodes, absolute tolerance 1e-10):

- Clustering, global efficiency, characteristic path length, strength and undirected
  assortativity agree with BCT.
- Local efficiency and participation coefficient agree with BCT `efficiency_wei(local=True)` and
  `participation_coef` (`tests/graph/test_structural_metrics.py`, 3 seeds, 12 nodes, absolute
  tolerance 1e-10). `normalize="max"` gives the BCT value of the weights divided by the largest
  weight.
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

## Stage G3: outputs, command line, tutorial and image

Date: 2026-12-10. Status: accepted for stage G3. The rules G3-1 to G3-12 below were fixed before
the code. They are binding for `dirconn.io.graph_derivatives`, the `dirconn-graph` command and the
end-to-end check of functional graphs. Three details were added during the implementation, before
any result: the formula keys of G3-3 for the metrics other than degree, strength and clustering;
the reading rows of G3-7 (`read_connectome` reports a file that it cannot open as
`GraphInputError`); and the psi segment length of G3-12. The last section records the result of
G3-12.

### Scope

Stage G3 writes the result of `graph_test` as a derivatives dataset, adds the `dirconn-graph`
command, `plot_null`, a tutorial, a guide for Neurodesk, the `graph` extra in the Docker image and
an end-to-end check of functional graphs. It does not connect graph analysis to `dirconn-bids` and
does not add a group-level analysis.

### G3-1 Files and columns

One result is four files in `<out>/dirconn/sub-<label>[/ses-<label>]/<datatype>/`:

| File | Content |
|---|---|
| `*_desc-<desc>_metrics.tsv` | `GraphTestResult.table`, with the same columns in the same order (`role` is `primary` or `descriptive`) |
| `*_desc-<desc>_nodes.tsv` | node-level metrics, rule G3-2 |
| `*_desc-<desc>_null.nc` | `GraphTestResult.null_values`, rule G3-8 |
| `*_desc-<desc>_metrics.json` | the sidecar, written last, rule G3-4 |

`desc` is `graph` by default and contains letters and digits only, so two matrices of one
participant can have two results (`graphSift2`). The dataset root is the root of `dirconn-bids`
(`<out>/dirconn/`); `dataset_description.json` is written only if it does not exist.

### G3-2 Node labels and node-level metrics

- **Node labels** go to the sidecar field `nodes`: one entry for each node, in the order of the
  matrix rows, with `name` and the fields `index`, `region`, `hemisphere`, `atlas`, `x`, `y`, `z`
  that the input supplies.
- **Node-level metrics** go to `nodes.tsv`, a long table with the columns
  `node, metric, definition, density, value, status`. `node` is a `name` from the labels.
- `node_metrics_by_density(graph, metrics, *, densities, binarize, normalize, length, seed)`
  calls `node_metrics` on `threshold(graph, density=d, binarize=binarize)` for each density. These
  are the observed graphs of `graph_test`. `seed` is the Louvain seed, as for the observed graphs
  of `graph_test`.
- `write_graph_result(result, node_values, *, nodes, inputs, root, entities, datatype, desc,
  command, overwrite=False)` raises `ValueError` if the columns of `node_values` differ from the
  columns above, if its node names differ from the names of `nodes`, or if its densities differ
  from the density grid of `result`.
- The command runs `read_connectome`, then `node_metrics_by_density` (fast, so a wrong metric
  request fails before any replicate), then `graph_test`, then `write_graph_result`. The default
  node metrics are `degree` and `clustering`. Node-level metrics have no p-value.

### G3-3 Metric names and definitions

A metric name in an output has one meaning only.

| Requested | Undirected output | Directed output | `definition` |
|---|---|---|---|
| `degree` | `degree` | `in_degree`, `out_degree` (no `degree`) | the output name; the number of edges, weights not used |
| `strength` | `strength` | `in_strength`, `out_strength` | the output name; the sum of the weights |
| `clustering` | `clustering` | `clustering` | one of the four keys below |

- `clustering_und_bin`: binary undirected graph, local clustering of Watts and Strogatz (1998).
- `clustering_und_wei`: weighted undirected graph, Onnela et al. (2005), weights divided by the
  largest weight.
- `clustering_dir_bin`: binary directed graph, "total" clustering of Fagiolo (2007).
- `clustering_dir_wei`: weighted directed graph, Fagiolo (2007), weights divided by the largest
  weight.

The same rule applies to the other metrics whose formula depends on the graph type:

- `assortativity`: `assortativity_und` (Newman 2003) or `assortativity_dir_out_in` (out-degree of
  the source and in-degree of the target). Binary graphs only.
- `global_efficiency`, `local_efficiency`, `path_length`, `betweenness`, `modularity`, `community`
  (the node output of `modularity`) and `participation_coefficient`:
  `<name>_<und|dir>_<bin|wei>`. `modularity`, `community`, `local_efficiency` and
  `participation_coefficient` are undirected only.
  The settings `normalize` and `length` of a weighted graph are recorded next to the key, not in
  it.

The keys name the formulas of the "Metrics" section; no computation changes.
`metric_definition(metric, *, directed, weighted)` returns the key, and raises `GraphMetricError`
for a name that does not exist on the graph type (for example `degree` of a directed graph). The
thresholded graph at each density decides the graph type (`Graph.is_binary`): with
`binarize=True` the key always ends in `_bin`. The sidecar field `metric_definitions` gives the
key of each graph-level metric of `metrics.tsv` at each density.

### G3-4 Writing and overwriting

1. If one of the four target files exists and `overwrite` is False, stop with an error. The command
   does this check before any computation.
2. Write `metrics.tsv`, `nodes.tsv` and `null.nc` to a staging directory
   `.dirconn-graph-staging-<pid>-<random>/` in the target directory, and compute their SHA-256.
3. Write the sidecar to the staging directory. Its field `files` gives the name and the SHA-256 of
   each data file.
4. Delete the old sidecar at the target, if there is one. The old result is then incomplete.
5. Move the three data files to the target with `os.replace`.
6. Move the sidecar to the target with `os.replace`.
7. Delete the staging directory (`finally`).

If a step before step 4 fails, the old result stays complete. If a step from 4 to 6 fails, the
target has no sidecar and the result is incomplete. An old sidecar never marks new data files as
complete. Two processes must not write the same target at the same time.

### G3-5 Input files

The sidecar field `inputs` has the entries `matrix`, `labels` and `lut`. Each entry is null or has
`path` (as given), `resolved` (absolute path) and `sha256`.

### G3-6 Data type

`datatype` has no default, in the command and in `write_graph_result`. A connectome file can come
from DWI, fMRI, EEG or MEG, and the matrix does not tell which. The value must be a data type of
BIDS 1.9.0: `anat`, `beh`, `dwi`, `eeg`, `fmap`, `func`, `ieeg`, `meg`, `micr`, `motion`, `mrs`,
`nirs`, `perf`, `pet`. dirconn does not compare `datatype` with `kind`.

### G3-7 Errors of the command

Each stage catches only its expected exceptions. Other exceptions are errors in the program and
show their traceback.

| Stage | Caught | Exit code | Message |
|---|---|---|---|
| arguments | argparse | 2 | argparse |
| target check | (no exception: the files exist) | 1 | the existing files, and `--overwrite` |
| reading | `GraphInputError`, around `read_connectome` only (it also reports a file that it cannot open) | 1 | the message of the exception |
| reading | `OSError`, `UnicodeDecodeError` (a file that is not UTF-8), around `read_connectome` only | 1 | `cannot read <file>: <reason>` |
| computation | `GraphInputError`, `GraphMetricError`, `NullModelError`, `ImportError` (from `require_networkx`), around `node_metrics_by_density` and `graph_test` only | 1 | the message of the exception |
| writing | `OSError`, around `write_graph_result` only | 1 | `cannot write <path>: <reason>` |

`ValueError`, `KeyError` and `TypeError` are not caught. A `DirconnWarning` is printed to standard
error and copied to the sidecar field `warnings`.

### G3-8 The null file and the AUC

`null.nc` holds `null_values` only (dims `metric, density, replicate`; `engine="netcdf4"`,
`format="NETCDF4"`, as `dirconn.io.netcdf`). `null_auc` is not stored. It is rebuilt from
`null_values` with this rule, which the sidecar field `auc_rule` repeats:

- order: ascending `density` (the grid of `graph_test` is strictly increasing);
- integral: trapezoid, `sum((d[k+1] - d[k]) * (v[k] + v[k+1]) / 2)`;
- NaN: if a replicate is NaN at one density or more, its AUC is NaN. No interpolation, and no
  density is left out.

### G3-9 Reproducing the diagnostics

The table `diagnostics` (one row for each replicate) is not written. The sidecar field `reproduce`
holds what rebuilds it:

- pilot replicate `q` (0 to 19) of level `L` at density `d`: `pilot_rng(seed, L, q, d)`, spawn key
  `(PILOT_KEY, L, q, round(d * 10**6))`;
- main replicate `r` at density `d`: `null_rng(seed, r, d)`, spawn key
  `(NULL_KEY, r, round(d * 10**6))`;
- both start from the thresholded observed graph at `d`; after the swaps, the same generator gives
  the Louvain seed `int(rng.integers(2**32))`. The Louvain seed of an observed graph is `seed`;
- the constants `PILOT_KEY`, `NULL_KEY`, `DENSITY_KEY_SCALE`, the pilot levels, 20 pilot
  replicates for each level and the reference level;
- the flag `unmixed` of a main replicate uses `d1_ref` of the pilot run, which is in the sidecar
  field `mixing`.

The input files (checked with their SHA-256), all arguments of `read_connectome` and `graph_test`,
and the software versions of G3-10 are also needed. `pilot_rng` is exported from `dirconn.graph`.

### G3-10 Software

The sidecar field `software` gives the versions of Python, dirconn, numpy, scipy, pandas, xarray,
networkx (null if it is not installed), the netCDF4 package, the netCDF-C library and the HDF5
library it uses, and the platform string.

### G3-11 Tutorial and figures

- `examples/plot_19_graph_structural.py` uses a synthetic spatially embedded network. The text
  reports the p-values of the run. It does not say in advance that a test rejects. It says that a
  rejection shows that the observed graph differs from degree-preserving random graphs, that this
  result alone cannot separate spatial structure from topological structure, and that the result
  depends on the number of nodes, the decay of the weights and the noise. The `geometry` null
  model comes in stage G5.
- `network_graph` and `region_values` do not change. `network_graph` needs a `Connectivity`, and a
  surface map needs a display.

### G3-12 End-to-end check of functional graphs

The check measures the recovery of the hub, not the recovery of all edges.

- **Truth.** `cuneus-rh` (the hub) drives `precuneus-rh`, `insula-rh`, `lingual-rh` and
  `pericalcarine-rh`, each with `strength=0.4` and `delay_ms=10.0`. Oscillator dynamics: hub
  10 Hz, targets 15, 20, 25 and 30 Hz. `simulate(sfreq=100.0, n_times=12000, seed=s,
  snr_db=10.0, n_background=0, node_scale="unit")`, then `roi_observations(snr_db=10.0,
  seed=s + 1)`, as tutorial 1 (120 s). Seeds `s = 0, ..., 49`.
- **Hub out-degree recovery (gc).** `dirconn.gc(data, order="bic")`, `Graph.from_connectivity`
  (rule R1), `threshold(density=0.20)` (4 of 20 edges). Success: the node with the largest
  out-degree is unique and is the hub. A tie is a failure. The check does not ask whether the four
  edges are the true edges.
- **Hub direction recovery (psi).** `dirconn.psi(data, bands=[(1.0, 49.0)], segment_length=2.0)`
  (the full frequency range in one band; 2 s segments, as tutorials 9 and 10),
  `Graph.from_connectivity` (rule R2), no thresholding. Success: each of the four true pairs has
  the edge from the hub to the target. The check does not ask whether other pairs have edges.
  The first version of this rule had no `segment_length`. psi has no default for it, so the first
  attempt stopped with an error before any result; 2 s was then set, before the first result.
- **Criterion.** The lower limit of the Clopper–Pearson 95 % interval of the success count is at
  least 0.8, that is at least 46 of 50.
- The truth, the seeds and the criterion are fixed before the first run. If a check fails, the
  failure is reported; the settings do not change.

### Result of 2026-12-10: the psi check is an expected failure

- **Result of the first run.** gc hub out-degree recovery: 50 of 50, lower limit 0.929, **pass**.
  psi hub direction recovery: 44 of 50, lower limit 0.757, **criterion not met**. Five of the six
  failed seeds fail on `pericalcarine-rh` (30 Hz), one on `lingual-rh` (25 Hz).
- **Diagnostic** (post hoc, `validation/graph/psi_diagnostic/report.md`). No implementation error:
  psi equals an independent computation from MNE cross-spectra (difference 5e-16), the frequency
  bins (1 to 49 Hz, 0.5 Hz, ascending), the sign convention and rule R2 are correct. The cause is
  the simulated signal: in `y(t) = a1 y(t-1) + a2 y(t-2) + 0.4 x(t-1) + e(t)` the phase of the
  cross-spectrum is the delay plus the phase of the AR(2) polynomial of the target. Below the
  resonance of the target, the second term cancels most of the delay slope (94 % at 10 Hz for the
  30 Hz target). The expected psi of the four pairs from the model (0.836, 0.257, 0.091, 0.041)
  is within 10 % of the measured medians. With the measured spread, one seed succeeds with a
  probability of about 0.85, and 46 or more of 50 successes has a probability of about 0.13.
- **Decision (by the project owner).** The psi benchmark does not change: same simulation, band,
  seeds, success definition and criterion. Its test is marked `xfail(strict=True)`, and only the
  exception that reports the unmet criterion counts as the expected failure; any other exception
  fails the test, and a pass (XPASS) fails the run. The gc test is a normal test. Reports name the
  psi result "XFAIL, criterion not met", never "pass". This stage adds no replacement psi
  benchmark. An exploratory 8 to 12 Hz analysis in the diagnostic is not a criterion.
- **Reassess when** one of these changes: the psi estimator or the cross-spectra; the simulator
  or its AR(2) dynamics; the R2 conversion; or a new psi benchmark is designed in a later stage,
  with its settings and criterion fixed before its first run. A strict XPASS also forces a
  reassessment.
