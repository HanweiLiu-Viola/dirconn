# Glossary

The documentation, the docstrings, the error messages and the tutorials of dirconn use the terms
below with these meanings only. A concept has one term. The Chinese column gives the term that the
Chinese planning documents use.

## Graph analysis

| Term | Chinese | Definition |
|---|---|---|
| graph | 图 | A set of nodes and edges. In dirconn, a {class}`~dirconn.graph.Graph`. |
| directed graph | 有向图 | A graph in which the edge `i -> j` and the edge `j -> i` are different edges. |
| undirected graph | 无向图 | A graph in which an edge `i - j` has no direction. Its weight matrix is symmetric. |
| weight | 权重 | The value of an edge: a real number of 0 or more. A weight of 0 means that the edge is not present. |
| binary graph | 二值图 | A graph in which every present edge has a weight of 1. |
| weighted graph | 加权图 | A graph in which an edge can have a weight other than 1. |
| degree | 度 | The number of edges connected to a node. A directed graph has an in-degree (edges in) and an out-degree (edges out). |
| strength | 强度 | The sum of the weights of the edges connected to a node. A directed graph has an in-strength and an out-strength. |
| distance | 距离 | The spatial separation between two nodes, in metres, from the node coordinates. |
| length | 长度 | The cost to go along one edge. It comes from the weight (for example `1 / w`) and is used for shortest paths. |
| density | 密度 | The number of present edges divided by the number of possible edges: `n(n-1)/2` for an undirected graph, `n(n-1)` for a directed graph. |
| thresholding | 阈值化 | The operation that keeps some edges by a rule and removes the other edges. |
| connected | 连通 | An undirected graph is connected if a path joins every pair of nodes. |
| strongly connected | 强连通 | A directed graph is strongly connected if, for every ordered pair `(i, j)`, a directed path goes from `i` to `j`. |
| null model | 零模型 | A random graph model that keeps specified properties of a graph. |
| null replicate | 零模型副本 | One random graph generated from a null model. |
| edge swap | 换边 | An operation that exchanges the end points of two edges and keeps the degree of every node. |
| edge overlap | 边集重叠率 | The number of edges that a null replicate shares with the original graph, divided by the number of edges of the original graph. |
| graph-level metric | 图级指标 | A metric with one value for each graph. |
| node-level metric | 节点级指标 | A metric with one value for each node. |
| valid / invalid | 有效 / 无效 | A metric value is valid if the metric is defined on the graph. An invalid value is NaN and has a status `invalid:<reason>`. |
| primary test | 主检验 | A test of the area under the density curve (AUC) of a metric. Its result supports a conclusion. |
| exploratory test | 探索性检验 | A test at one density. Its result describes the data only. |
| correction family | 校正家族 | A set of p-values that are corrected together for multiple comparisons. |
