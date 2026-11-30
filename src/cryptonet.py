"""
cryptonet - shared network tools for the crypto correlation-network project.

Every analysis script (RQ1 static structure, RQ2 rolling windows, RQ3 portfolios) imports this
file, so all of them build and measure the networks the same way.

Conventions
  R   returns DataFrame: rows = days, columns = assets (tickers)
  C   correlation matrix as a DataFrame (assets x assets)
  graphs are networkx.Graph objects whose nodes are tickers and whose edges carry
      rho   Pearson correlation of the pair
      dist  correlation distance d_ij = sqrt(2 (1 - rho_ij))
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 2026
NULL_VERSION = 3   # raise whenever null_realisation changes, so cached ensembles are recomputed
NULL_RELABELLINGS = 200   # relabellings per null realisation for the excess sector assortativity
WINSOR_Q = 0.005   # winsorising quantile for the 'winsorised' correlation estimator


# --------------------------------------------------------------------------- data
def load_returns(path=DATA / "processed" / "logret_top70.csv") -> pd.DataFrame:
    """Daily log-returns; columns in liquidity-rank order (see data/README.md)."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_sectors(path=DATA / "sector_labels.csv") -> pd.Series:
    """Sector label per ticker, fixed before any network was built."""
    return pd.read_csv(path, keep_default_na=False).set_index("base")["sector"]


# --------------------------------------------------------------------------- matrices
def correlation(R) -> pd.DataFrame:
    X = np.asarray(R, dtype=float)
    names = list(R.columns) if isinstance(R, pd.DataFrame) else list(range(X.shape[1]))
    return pd.DataFrame(np.corrcoef(X, rowvar=False), index=names, columns=names)


def distance(C: pd.DataFrame) -> pd.DataFrame:
    """d_ij = sqrt(2 (1 - rho_ij)) (Mantegna 1999)."""
    return np.sqrt((2.0 * (1.0 - C)).clip(lower=0.0))


def offdiag(C) -> np.ndarray:
    A = np.asarray(C, dtype=float)
    return A[np.triu_indices(A.shape[0], 1)]


def mean_correlation(C) -> float:
    return float(offdiag(C).mean())


def node_mean_correlation(C: pd.DataFrame) -> pd.Series:
    """Average correlation of each asset with all the others."""
    A = C.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(A, np.nan)
    return pd.Series(np.nanmean(A, axis=1), index=C.index)


def market_mode_share(C) -> float:
    """lambda_1 / N: share of total variance carried by the largest eigenvalue (market mode)."""
    A = np.asarray(C, dtype=float)
    return float(np.linalg.eigvalsh(A)[-1] / A.shape[0])


def market_correlation(R: pd.DataFrame) -> pd.Series:
    """Correlation of each asset with the equal-weight market return m_t = mean_i r_{i,t}."""
    m = R.mean(axis=1).to_numpy()
    return pd.Series([np.corrcoef(R[c].to_numpy(), m)[0, 1] for c in R.columns], index=R.columns)


def market_residuals(R: pd.DataFrame) -> pd.DataFrame:
    """Remove the market mode: residuals of an OLS regression of every asset on the
    equal-weight market return m_t = mean_i r_{i,t} (with intercept)."""
    Y = R.to_numpy(dtype=float)
    m = Y.mean(axis=1)
    X = np.column_stack([np.ones_like(m), m])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return pd.DataFrame(Y - X @ beta, index=R.index, columns=R.columns)


def estimate_correlation(R, estimator: str = "pearson", q: float = WINSOR_Q) -> pd.DataFrame:
    """Correlation matrix with one of three estimators:
    pearson     the default;
    spearman    Pearson correlation of the ranks of each series;
    winsorised  Pearson after clipping each series at its q and 1 - q quantiles."""
    X = np.asarray(R, dtype=float)
    if estimator == "pearson":
        A = X
    elif estimator == "spearman":
        A = rankdata(X, axis=0)
    elif estimator == "winsorised":
        lo, hi = np.quantile(X, [q, 1 - q], axis=0)
        A = np.clip(X, lo, hi)
    else:
        raise ValueError(f"unknown estimator {estimator!r}")
    C = correlation(A)
    if isinstance(R, pd.DataFrame):
        C.index = C.columns = list(R.columns)
    return C


def partial_correlation(R: pd.DataFrame, estimator: str = "pearson") -> pd.DataFrame:
    """Correlation of every pair given the equal-weight market m_t, from one correlation matrix of
    (R, m) estimated with `estimator`:
        rho_ij|m = (rho_ij - rho_im rho_jm) / sqrt((1 - rho_im^2) (1 - rho_jm^2)).
    For Pearson this equals the correlation of market_residuals(R)."""
    X = np.column_stack([np.asarray(R, dtype=float), np.asarray(R, dtype=float).mean(axis=1)])
    A = estimate_correlation(X, estimator).to_numpy()
    c, cm = A[:-1, :-1], A[:-1, -1]
    P = (c - np.outer(cm, cm)) / np.sqrt(np.outer(1 - cm ** 2, 1 - cm ** 2))
    np.fill_diagonal(P, 1.0)
    return pd.DataFrame(P, index=list(R.columns), columns=list(R.columns))


# --------------------------------------------------------------------------- filtered graphs
def _attrs(A: np.ndarray, i: int, j: int) -> dict:
    rho = float(A[i, j])
    return {"rho": rho, "dist": float(np.sqrt(max(2.0 * (1.0 - rho), 0.0)))}


def mst(C: pd.DataFrame) -> nx.Graph:
    """Minimum spanning tree on the correlation distances: N - 1 edges (Mantegna 1999).

    scipy's minimum_spanning_tree reads every entry of a dense matrix within 1e-8 of zero as
    "no edge", so a pair with rho_ij = 1 (distance 0) would be left out and the tree would not
    be minimal. Every spanning tree has N - 1 edges, so adding the same constant to all
    distances does not change which tree is minimal; after adding 1 no entry is near zero.
    The edge attributes rho and dist are computed from C and are not affected."""
    names, A = list(C.index), C.to_numpy(dtype=float)
    D = np.sqrt(np.clip(2.0 * (1.0 - A), 0.0, None)) + 1.0   # +1 keeps rho_ij = 1 as an edge
    np.fill_diagonal(D, 0.0)                                 # no self-loops
    T = minimum_spanning_tree(D).tocoo()
    G = nx.Graph()
    G.add_nodes_from(names)
    for i, j in zip(T.row, T.col):
        G.add_edge(names[i], names[j], **_attrs(A, i, j))
    return G


def pmfg(C: pd.DataFrame) -> nx.Graph:
    """Planar Maximally Filtered Graph: 3(N - 2) edges (Tumminello et al. 2005).

    Pairs are added in order of decreasing correlation whenever the graph stays planar.
    Takes about 2 s for N = 70 (one planarity test per candidate pair)."""
    names, A = list(C.index), C.to_numpy(dtype=float)
    N = len(names)
    iu, ju = np.triu_indices(N, 1)
    order = np.argsort(-A[iu, ju], kind="stable")
    G = nx.Graph()
    G.add_nodes_from(range(N))
    target = 3 * (N - 2)
    for k in order:
        i, j = int(iu[k]), int(ju[k])
        G.add_edge(i, j)
        if not nx.is_planar(G):
            G.remove_edge(i, j)
        elif G.number_of_edges() == target:
            break
    P = nx.Graph()
    P.add_nodes_from(names)
    for i, j in G.edges:
        P.add_edge(names[i], names[j], **_attrs(A, i, j))
    return P


def threshold_graph(C: pd.DataFrame, theta: float) -> nx.Graph:
    """All pairs with rho_ij >= theta (for the percolation analysis)."""
    names, A = list(C.index), C.to_numpy(dtype=float)
    G = nx.Graph()
    G.add_nodes_from(names)
    iu, ju = np.triu_indices(len(names), 1)
    for i, j in zip(iu, ju):
        if A[i, j] >= theta:
            G.add_edge(names[i], names[j], **_attrs(A, i, j))
    return G


# --------------------------------------------------------------------------- measures
def tree_length(T: nx.Graph) -> float:
    """Normalised tree length L = (1 / (N - 1)) * sum of d_ij over MST edges (Onnela et al. 2003)."""
    return float(sum(d for _, _, d in T.edges(data="dist")) / (T.number_of_nodes() - 1))


def degree_centralization(G: nx.Graph) -> float:
    """Freeman degree centralisation sum_i (k_max - k_i) / ((N - 1)(N - 2)); 1 for a star.
    For a tree (fixed number of edges) it is a linear function of the largest degree."""
    k = np.array([d for _, d in G.degree()], dtype=float)
    N = len(k)
    return float((k.max() - k).sum() / ((N - 1) * (N - 2)))


def hub(G: nx.Graph) -> tuple:
    """(node, degree) of the highest-degree node (the first one in node order if several tie)."""
    return max(G.degree(), key=lambda x: x[1])


def hubs(G: nx.Graph) -> list:
    """All nodes of largest degree (more than one if they tie)."""
    k = max(d for _, d in G.degree())
    return [n for n, d in G.degree() if d == k]


def hub_label(G: nx.Graph) -> str:
    """'DOT (16)', or 'BTC, AAVE (6)' when several nodes tie for the largest degree."""
    return "%s (%d)" % (", ".join(map(str, hubs(G))), hub(G)[1])


def centralities(G: nx.Graph) -> pd.DataFrame:
    """Degree; strength = sum of rho; betweenness and closeness with d_ij as edge length;
    eigenvector centrality with rho as edge weight."""
    return pd.DataFrame({
        "degree": dict(G.degree()),
        "strength": dict(G.degree(weight="rho")),
        "betweenness": nx.betweenness_centrality(G, weight="dist"),
        "closeness": nx.closeness_centrality(G, distance="dist"),
        "eigenvector": nx.eigenvector_centrality_numpy(G, weight="rho"),
    })


def clustering(G: nx.Graph, weighted: bool = False) -> float:
    """Average local clustering coefficient (weighted version uses rho)."""
    return float(nx.average_clustering(G, weight="rho" if weighted else None))


def edge_overlap(A: nx.Graph, B: nx.Graph) -> float:
    """Share of the edges of A that are also edges of B."""
    eb = {frozenset(e) for e in B.edges}
    return sum(frozenset(e) in eb for e in A.edges) / A.number_of_edges()


def homophily(G: nx.Graph, labels: pd.Series) -> tuple:
    """Group homophily: (O, E, r) with O the share of links inside one group, E the share
    expected if links ignored the groups, E = sum_g (K_g / 2L)^2 (K_g: total degree of group g),
    and the assortativity coefficient r = (O - E) / (1 - E)."""
    lab = dict(labels)
    L = G.number_of_edges()
    within = sum(lab[u] == lab[v] for u, v in G.edges) / L
    K = defaultdict(float)
    for n, k in G.degree():
        K[lab[n]] += k
    expected = sum((k / (2 * L)) ** 2 for k in K.values())
    return within, expected, (within - expected) / (1 - expected)


def homophily_null(G: nx.Graph, labels: pd.Series, n: int = 1000, seed=SEED) -> np.ndarray:
    """r of n random relabellings of the nodes of G (group sizes kept)."""
    labels = labels.loc[list(G)]
    rng = np.random.default_rng(seed)
    vals = labels.to_numpy()
    return np.array([homophily(G, pd.Series(rng.permutation(vals), index=labels.index))[2]
                     for _ in range(n)], dtype=float)


def homophily_test(G: nx.Graph, labels: pd.Series, n: int = 1000, seed: int = SEED) -> tuple:
    """(O, E, r, p, excess): homophily, a one-sided p-value for r against n random relabellings
    of the nodes (group sizes kept), and the excess of r over the mean of those relabellings.

    The statistic is r, not O: with a dominant hub, O is large whenever the hub happens to sit
    in a large group, whereas r compares O with the E of the same labelling. Even r is not
    comparable between graphs of different shape: on a star, E depends on the group of the
    centre, and r is negative on average for any labelling. The excess removes that level, so
    it is the quantity to compare between graphs (real against null, window against window)."""
    labels = labels.loc[list(G)]
    within, expected, r = homophily(G, labels)
    null = homophily_null(G, labels, n, seed)
    return within, expected, r, (1 + int((null >= r).sum())) / (1 + n), r - float(null.mean())


def degree_sequence_null(G: nx.Graph, stat, n: int = 1000, seed: int = SEED,
                         swaps_per_edge: int = 10) -> np.ndarray:
    """stat(H) for n random graphs H with exactly the degrees of G (a degree-preserving randomisation).
    A tree is compared with uniformly random labelled trees with the same degrees (a shuffled
    Pruefer code in which node i appears k_i - 1 times); any other graph with double-edge swaps
    (no self-loops or multi-edges), which need not keep planarity."""
    rng = np.random.default_rng([seed, 2])
    nodes = list(G)
    if nx.is_tree(G):
        code = np.array([i for i, v in enumerate(nodes) for _ in range(G.degree(v) - 1)])
        names = dict(enumerate(nodes))

        def draw():
            return nx.relabel_nodes(nx.from_prufer_sequence(rng.permutation(code).tolist()), names)
    else:
        m = G.number_of_edges()

        def draw():
            H = nx.Graph(G.edges())
            nx.double_edge_swap(H, nswap=swaps_per_edge * m, max_tries=1000 * m,
                                seed=int(rng.integers(2 ** 31)))
            return H
    return np.array([stat(draw()) for _ in range(n)], dtype=float)


# --------------------------------------------------------------------------- communities
def louvain(G: nx.Graph, runs: int = 20, seed: int = SEED, resolution: float = 1.0):
    """Best of `runs` Louvain runs with edge weight rho (clipped at a tiny positive value).

    Returns (communities sorted by size, modularity Q of the best run, partitions of all runs)."""
    H = G.copy()
    for u, v, rho in G.edges(data="rho"):
        H.edges[u, v]["w"] = max(rho, 1e-9)
    found = []
    for s in range(runs):
        comms = nx.community.louvain_communities(H, weight="w", resolution=resolution, seed=seed + s)
        found.append((nx.community.modularity(H, comms, weight="w", resolution=resolution), comms))
    q, best = max(found, key=lambda x: x[0])
    # largest first; ties broken by the sorted member names, so the numbering does not depend on
    # Python's hash seed (the partition itself does not)
    return sorted(best, key=lambda c: (-len(c), sorted(map(str, c)))), float(q), [c for _, c in found]


def membership(comms, nodes) -> pd.Series:
    """Community index per node (0 = largest community)."""
    lab = {n: c for c, members in enumerate(comms) for n in members}
    return pd.Series([lab[n] for n in nodes], index=list(nodes))


def nmi(a, b) -> float:
    """Normalised mutual information NMI = 2 I(A;B) / (H(A) + H(B))."""
    a = pd.factorize(pd.Series(list(a)))[0]
    b = pd.factorize(pd.Series(list(b)))[0]
    M = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(M, (a, b), 1)
    P = M / len(a)
    pa, pb = P.sum(1), P.sum(0)
    nz = P > 0
    mi = float((P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz])).sum())
    ent = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
    denom = ent(pa) + ent(pb)
    return 2.0 * mi / denom if denom > 0 else 1.0


def partition_stability(partitions, nodes) -> float:
    """Mean pairwise NMI between the partitions found by different Louvain runs."""
    labs = [membership(p, nodes).to_numpy() for p in partitions]
    return float(np.mean([nmi(x, y) for x, y in combinations(labs, 2)]))


def nmi_permutation_test(part: pd.Series, labels: pd.Series, n: int = 1000, seed: int = SEED):
    """NMI between a partition and the sector labels, against n random relabellings that keep
    the sector sizes. Returns (nmi, null array, one-sided p)."""
    labels = labels.loc[part.index]
    real = nmi(part, labels)
    rng = np.random.default_rng(seed)
    null = np.array([nmi(part, rng.permutation(labels.to_numpy())) for _ in range(n)])
    return real, null, float((1 + (null >= real).sum()) / (1 + n))


def chance_corrected(value: float, null) -> float:
    """(value - mean(null)) / (1 - mean(null)). For the NMI against size-preserving relabellings
    this is the adjusted mutual information (AMI, Vinh et al. 2010), estimated by Monte Carlo."""
    mu = float(np.mean(null))
    return (value - mu) / (1 - mu)


def contingency(part: pd.Series, labels: pd.Series) -> pd.DataFrame:
    return pd.crosstab(part, labels.loc[part.index])


# --------------------------------------------------------------------------- bootstrap
def block_bootstrap_index(T: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Row indices of one moving-block bootstrap sample of length T."""
    starts = rng.integers(0, T - block + 1, size=int(np.ceil(T / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:T]


def bootstrap_mst(R: pd.DataFrame, n: int = 200, block: int = 20, seed: int = SEED) -> pd.DataFrame:
    """Hub (and all tied hubs), hub degree and normalised tree length of the MST in n
    moving-block bootstrap samples."""
    X, names = R.to_numpy(dtype=float), list(R.columns)
    rng = np.random.default_rng([seed, 1])
    rows = []
    for b in range(n):
        T = mst(correlation(pd.DataFrame(X[block_bootstrap_index(len(X), block, rng)], columns=names)))
        h, k = hub(T)
        rows.append({"b": b, "hub": h, "hubs": "|".join(hubs(T)), "hub_degree": k,
                     "tree_length": tree_length(T)})
    return pd.DataFrame(rows)


def hub_shares(hubs_column: pd.Series) -> pd.Series:
    """Share of resamples in which each coin is the hub, from bootstrap_mst()["hubs"];
    a tie between m coins counts 1/m for each of them."""
    w = defaultdict(float)
    for entry in hubs_column:
        tied = entry.split("|")
        for h in tied:
            w[h] += 1.0 / len(tied)
    return (pd.Series(w) / len(hubs_column)).sort_values(ascending=False)


# --------------------------------------------------------------------------- null models
def shuffle_columns(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute every asset's return series independently in time: keeps each marginal
    distribution, destroys all cross-correlation."""
    return np.column_stack([rng.permutation(X[:, i]) for i in range(X.shape[1])])


def surrogate(X: np.ndarray, rng: np.random.Generator, model: str = "shuffle") -> np.ndarray:
    """One surrogate return matrix.

    shuffle     (N0) every series permuted independently in time: same marginals, no co-movement.
    one_factor  (N1) r = alpha + beta m + eps with m the equal-weight market (OLS); the market part
                is kept and each residual series is permuted in time, so coins co-move only through
                the market (Bonanno et al. 2003)."""
    if model == "shuffle":
        return shuffle_columns(X, rng)
    if model == "one_factor":
        m = X.mean(axis=1)
        A = np.column_stack([np.ones_like(m), m])
        fit = A @ np.linalg.lstsq(A, X, rcond=None)[0]
        return fit + shuffle_columns(X - fit, rng)
    raise ValueError(f"unknown null model {model!r}")


def null_realisation(X: np.ndarray, r: int, model: str = "shuffle", seed: int = SEED,
                     with_pmfg: bool = True, louvain_runs: int = 20, estimator: str = "pearson",
                     labels=None) -> dict:
    """Statistics of realisation r of a null model (random stream seeded by (seed, r)): the two
    largest eigenvalues of the surrogate's correlation matrix and the graph statistics.
    With `labels` (one sector per column of X, in column order) also the sector assortativity r
    of the MST and PMFG, its excess over NULL_RELABELLINGS random relabellings of the same graph
    (streams (seed, r, 1) and (seed, r, 2)), and the NMI between the Louvain communities and the
    sectors."""
    rng = np.random.default_rng([seed, r])
    C = estimate_correlation(surrogate(X, rng, model), estimator)
    lam = np.linalg.eigvalsh(C.to_numpy())
    T = mst(C)
    h, k = hub(T)
    row = {"r": r, "mean_rho": mean_correlation(C), "lambda_1": float(lam[-1]), "lambda_2": float(lam[-2]),
           "tree_length": tree_length(T), "mst_max_degree": k, "mst_hub": h,
           "mst_centralization": degree_centralization(T)}
    lab = None if labels is None else pd.Series(list(labels))     # graph nodes are column positions
    if lab is not None:
        r_mst = homophily(T, lab)[2]
        row.update({"sector_r_mst": r_mst, "sector_excess_mst":
                    r_mst - float(homophily_null(T, lab, NULL_RELABELLINGS, [seed, r, 1]).mean())})
    if with_pmfg:
        P = pmfg(C)
        comms, q, _ = louvain(P, runs=louvain_runs, seed=seed)
        row.update({"pmfg_max_degree": hub(P)[1], "pmfg_clustering": clustering(P),
                    "pmfg_centralization": degree_centralization(P), "Q": q, "communities": len(comms)})
        if lab is not None:
            r_pmfg = homophily(P, lab)[2]
            row.update({"sector_r_pmfg": r_pmfg, "sector_excess_pmfg":
                        r_pmfg - float(homophily_null(P, lab, NULL_RELABELLINGS, [seed, r, 2]).mean()),
                        "sector_nmi": nmi(membership(comms, range(len(lab))), lab)})
    return row


def fingerprint(X: np.ndarray) -> str:
    """Short hash of the data, rounded so tiny floating-point differences between machines do not count."""
    return hashlib.sha1(np.ascontiguousarray(np.round(X, 10)).tobytes()).hexdigest()[:12]


def null_ensemble(R, n: int, cache, model: str = "shuffle", seed: int = SEED, with_pmfg: bool = True,
                  louvain_runs: int = 20, workers: int = 1, max_seconds: float | None = None,
                  estimator: str = "pearson", labels=None) -> pd.DataFrame:
    """Run (or resume) n realisations of a null model and return one row per realisation r < n.

    Finished realisations are appended to the CSV `cache`. The settings and a fingerprint of the
    data (and of the labels, if given) are stored next to it in `<cache>.meta.json`; a cache made
    with other settings or other data is discarded and recomputed, never reused. Realisation r
    always uses the random stream (seed, r), so the result does not depend on how the work was
    split or parallelised."""
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    meta_path = cache.with_name(cache.name + ".meta.json")
    X = np.asarray(R, dtype=float)
    meta = {"model": model, "seed": seed, "with_pmfg": with_pmfg, "louvain_runs": louvain_runs,
            "shape": list(X.shape), "data": fingerprint(X), "version": NULL_VERSION}
    if estimator != "pearson":
        meta["estimator"] = estimator
    if labels is not None:
        labels = tuple(str(x) for x in labels)
        meta["labels"] = hashlib.sha1("|".join(labels).encode()).hexdigest()[:12]
        meta["relabellings"] = NULL_RELABELLINGS
    old = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if old != meta:
        if cache.exists() and cache.stat().st_size > 0:
            print(f"{cache.name}: settings or data changed, recomputing")
        cache.write_text("")
        meta_path.write_text(json.dumps(meta, indent=1))
    done = set(pd.read_csv(cache)["r"]) if cache.stat().st_size > 0 else set()
    todo = [r for r in range(n) if r not in done]
    t0 = time.time()
    if todo:
        with open(cache, "a", newline="") as fh:
            writer = None
            pool = ProcessPoolExecutor(workers) if workers > 1 else None
            try:
                step = max(workers, 1)
                for start in range(0, len(todo), step):
                    batch = todo[start:start + step]
                    k = len(batch)
                    args = ([X] * k, batch, [model] * k, [seed] * k, [with_pmfg] * k, [louvain_runs] * k,
                            [estimator] * k, [labels] * k)
                    for row in (pool.map(null_realisation, *args) if pool else map(null_realisation, *args)):
                        if writer is None:
                            writer = csv.DictWriter(fh, fieldnames=list(row))
                            if fh.tell() == 0:
                                writer.writeheader()
                        writer.writerow(row)
                        fh.flush()
                    if max_seconds is not None and time.time() - t0 > max_seconds:
                        break
            finally:
                if pool:
                    pool.shutdown()
    out = pd.read_csv(cache)
    return out[out["r"] < n].drop_duplicates("r").sort_values("r").reset_index(drop=True)


def compare_to_null(observed: float, null, alternative: str = "two-sided") -> dict:
    """Mean, sd, z-score and empirical p-value of an observed statistic against null realisations:
    p = (1 + #{null values at least as extreme}) / (1 + n); smallest attainable p is 1 / (n + 1)."""
    null = np.asarray(null, dtype=float)
    mu, sd, n = float(null.mean()), float(null.std(ddof=1)), len(null)
    if alternative == "less":
        k = int((null <= observed).sum())
    elif alternative == "greater":
        k = int((null >= observed).sum())
    else:
        k = int((np.abs(null - mu) >= abs(observed - mu)).sum())
    return {"observed": float(observed), "null_mean": mu, "null_sd": sd,
            "z": (observed - mu) / sd if sd > 0 else np.nan, "p": (1 + k) / (1 + n), "n_null": n,
            "alternative": alternative}
