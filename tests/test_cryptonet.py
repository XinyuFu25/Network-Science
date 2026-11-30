"""
Unit tests for src/cryptonet.py: small examples with known answers, and checks against networkx.

Run:   python tests/test_cryptonet.py        (or: pytest tests)

The tests use small synthetic data (a few seconds in total); only the last one reads the project
data, and it is skipped when the data files are missing.
"""
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cryptonet as cn  # noqa: E402


def returns(T=300, N=12, seed=0, factor=0.7) -> pd.DataFrame:
    """T x N synthetic returns with one common factor; columns a0, a1, ..."""
    rng = np.random.default_rng(seed)
    X = factor * rng.standard_normal((T, 1)) + rng.standard_normal((T, N))
    return pd.DataFrame(X, columns=[f"a{i}" for i in range(N)])


def edge_set(G) -> set:
    return {frozenset(e) for e in G.edges}


def two_cliques(k=6, inside=0.9, bridge=0.1) -> nx.Graph:
    """Two k-cliques (nodes x0.. and y0..) joined by the single edge x0-y0; rho on every edge."""
    G = nx.Graph()
    for side in "xy":
        for i, j in combinations(range(k), 2):
            G.add_edge(f"{side}{i}", f"{side}{j}", rho=inside, dist=float(np.sqrt(2 * (1 - inside))))
    G.add_edge("x0", "y0", rho=bridge, dist=float(np.sqrt(2 * (1 - bridge))))
    return G


# --------------------------------------------------------------------------- matrices
def test_distance_known_values():
    C = pd.DataFrame([[1.0, 0.0, -1.0], [0.0, 1.0, 0.5], [-1.0, 0.5, 1.0]])
    D = cn.distance(C)
    assert D.iloc[0, 0] == 0.0                      # rho = 1
    assert np.isclose(D.iloc[0, 1], np.sqrt(2))     # rho = 0
    assert np.isclose(D.iloc[0, 2], 2.0)            # rho = -1
    assert np.isclose(D.iloc[1, 2], 1.0)            # rho = 0.5


def test_correlation_estimators():
    R = returns(seed=1)
    assert np.allclose(cn.correlation(R), R.corr())
    assert np.allclose(cn.estimate_correlation(R, "pearson"), R.corr())
    assert np.allclose(cn.estimate_correlation(R, "spearman"), R.corr(method="spearman"))
    lo, hi = np.quantile(R.to_numpy(), [0.05, 0.95], axis=0)
    assert np.allclose(cn.estimate_correlation(R, "winsorised", q=0.05), R.clip(lo, hi, axis=1).corr())
    assert np.allclose(cn.estimate_correlation(R, "winsorised", q=0.0), R.corr())
    assert list(cn.estimate_correlation(R, "spearman").index) == list(R.columns)
    try:
        cn.estimate_correlation(R, "kendall")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown estimator must raise ValueError")


def test_market_mode_and_mean_correlation():
    C = pd.DataFrame(np.full((5, 5), 0.5) + 0.5 * np.eye(5))      # all pairs rho = 0.5
    assert np.isclose(cn.mean_correlation(C), 0.5)
    assert np.allclose(cn.node_mean_correlation(C), 0.5)
    assert np.isclose(cn.market_mode_share(C), (1 + 4 * 0.5) / 5)  # lambda_1 = 1 + (N - 1) rho
    assert len(cn.offdiag(C)) == 10


def test_market_residuals_and_partial_correlation():
    R = returns(seed=2)
    E = cn.market_residuals(R)
    m = R.mean(axis=1).to_numpy()
    assert np.allclose(E.mean(axis=0), 0.0, atol=1e-12)          # intercept
    assert np.allclose(E.to_numpy().T @ m, 0.0, atol=1e-9)       # orthogonal to the market
    assert np.allclose(E.sum(axis=1), 0.0, atol=1e-9)            # the market average contains every asset
    assert np.allclose(cn.partial_correlation(R, "pearson"), cn.correlation(E), atol=1e-10)
    rho_m = cn.market_correlation(R)
    assert np.isclose(rho_m["a3"], np.corrcoef(R["a3"], m)[0, 1])


# --------------------------------------------------------------------------- filtered graphs
def networkx_mst(C: pd.DataFrame) -> set:
    D = cn.distance(C)
    G = nx.Graph()
    for i, j in combinations(range(len(C)), 2):
        G.add_edge(C.index[i], C.index[j], weight=float(D.iloc[i, j]))
    return edge_set(nx.minimum_spanning_tree(G))


def test_mst_matches_networkx():
    for seed in range(20):
        R = returns(T=120, N=5 + seed, seed=seed)
        C = cn.correlation(R)
        T = cn.mst(C)
        assert nx.is_tree(T) and T.number_of_edges() == len(C) - 1
        assert edge_set(T) == networkx_mst(C)
        for u, v, d in T.edges(data=True):
            assert np.isclose(d["rho"], C.loc[u, v]) and np.isclose(d["dist"], np.sqrt(2 * (1 - d["rho"])))


def test_mst_keeps_a_zero_distance_edge():
    """Two identical series (rho = 1, distance 0): scipy alone would read the 0 as 'no edge'."""
    R = returns(T=200, N=8, seed=3)
    R["a5"] = R["a2"]
    C = cn.correlation(R)
    assert cn.distance(C).loc["a2", "a5"] == 0.0
    T = cn.mst(C)
    assert nx.is_tree(T) and T.has_edge("a2", "a5")
    assert edge_set(T) == networkx_mst(C)


def test_pmfg_properties():
    R = returns(T=200, N=14, seed=4)
    C = cn.correlation(R)
    P, T = cn.pmfg(C), cn.mst(C)
    N = len(C)
    assert P.number_of_edges() == 3 * (N - 2) and nx.is_planar(P)
    assert edge_set(T) <= edge_set(P)                              # the MST lies inside the PMFG
    i, j = np.unravel_index(np.argmax(C.to_numpy() - 2 * np.eye(N)), (N, N))
    assert P.has_edge(C.index[i], C.index[j])                      # the strongest pair is always kept
    for u, v in combinations(C.index, 2):                          # maximal: no further edge fits
        if not P.has_edge(u, v):
            H = P.copy()
            H.add_edge(u, v)
            assert not nx.is_planar(H)
    assert cn.pmfg(C.iloc[:4, :4]).number_of_edges() == 6          # four nodes: the complete graph


def test_threshold_graph():
    C = cn.correlation(returns(seed=5))
    theta = 0.3
    G = cn.threshold_graph(C, theta)
    expected = {frozenset((u, v)) for u, v in combinations(C.index, 2) if C.loc[u, v] >= theta}
    assert edge_set(G) == expected and G.number_of_nodes() == len(C)


# --------------------------------------------------------------------------- measures
def test_tree_length_centralisation_and_hubs():
    path = nx.Graph()
    for (u, v), d in zip([("a", "b"), ("b", "c"), ("c", "d")], [1.0, 2.0, 3.0]):
        path.add_edge(u, v, dist=d, rho=1 - d ** 2 / 2)
    assert np.isclose(cn.tree_length(path), 2.0)
    assert cn.hub(path) == ("b", 2) and cn.hubs(path) == ["b", "c"]
    assert cn.hub_label(path) == "b, c (2)"
    star = nx.star_graph(5)
    assert np.isclose(cn.degree_centralization(star), 1.0)
    assert np.isclose(cn.degree_centralization(nx.cycle_graph(6)), 0.0)
    assert cn.hub(star) == (0, 5) and cn.hubs(star) == [0] and cn.hub_label(star) == "0 (5)"


def test_centralities_match_networkx():
    P = cn.pmfg(cn.correlation(returns(T=200, N=12, seed=6)))
    c = cn.centralities(P)
    assert list(c.columns) == ["degree", "strength", "betweenness", "closeness", "eigenvector"]
    assert (c["degree"] == pd.Series(dict(P.degree()))).all()
    strength = pd.Series({n: sum(d["rho"] for _, _, d in P.edges(n, data=True)) for n in P})
    assert np.allclose(c["strength"], strength.loc[c.index])
    assert np.allclose(c["betweenness"], pd.Series(nx.betweenness_centrality(P, weight="dist")).loc[c.index])
    assert np.allclose(c["closeness"], pd.Series(nx.closeness_centrality(P, distance="dist")).loc[c.index])
    assert (c["eigenvector"] > 0).all()
    star = nx.star_graph(6)
    nx.set_edge_attributes(star, 0.5, "rho")
    nx.set_edge_attributes(star, 1.0, "dist")
    assert (cn.centralities(star).idxmax() == 0).all()             # the centre leads all five measures
    assert np.isclose(cn.clustering(nx.complete_graph(5)), 1.0) and cn.clustering(star) == 0.0


def test_edge_overlap():
    A, B = nx.path_graph(4), nx.Graph([(0, 1), (2, 3), (0, 3)])
    assert np.isclose(cn.edge_overlap(A, B), 2 / 3)
    assert cn.edge_overlap(A, A) == 1.0


def test_homophily_hand_example_and_networkx():
    G = nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)])   # two triangles and a bridge
    labels = pd.Series(list("aaabbb"))
    O, E, r = cn.homophily(G, labels)
    assert np.isclose(O, 6 / 7) and np.isclose(E, 0.5) and np.isclose(r, 5 / 7)
    rng = np.random.default_rng(7)
    for _ in range(10):                                            # same definition as networkx
        H = nx.gnm_random_graph(15, 30, seed=int(rng.integers(1e6)))
        lab = pd.Series(rng.integers(0, 3, 15))
        nx.set_node_attributes(H, lab.to_dict(), "g")
        assert np.isclose(cn.homophily(H, lab)[2], nx.attribute_assortativity_coefficient(H, "g"))


def test_homophily_test_and_excess():
    G = two_cliques(6)
    labels = pd.Series({n: n[0] for n in G})
    O, E, r, p, excess = cn.homophily_test(G, labels, n=1000, seed=1)
    assert np.isclose(O, 30 / 31) and r > 0.9 and p < 0.02
    null = cn.homophily_null(G, labels, n=1000, seed=1)
    assert len(null) == 1000 and np.isclose(excess, r - null.mean())
    assert np.isclose(p, (1 + (null >= r).sum()) / 1001)
    assert np.array_equal(null, cn.homophily_null(G, labels, n=1000, seed=1))     # seeded
    # on a star r is negative for every labelling, so r must not be compared between graph shapes
    star = nx.star_graph(12)
    lab = pd.Series([0] * 5 + [1] * 4 + [2] * 4)
    assert (cn.homophily_null(star, lab, n=200, seed=2) < 0).all()


def test_degree_sequence_null_keeps_the_degrees():
    T = cn.mst(cn.correlation(returns(T=150, N=15, seed=8)))
    same_tree = cn.degree_sequence_null(T, lambda H: float(nx.is_tree(H) and dict(H.degree()) == dict(T.degree())), n=50)
    assert same_tree.all()
    P = cn.pmfg(cn.correlation(returns(T=150, N=15, seed=8)))
    same = cn.degree_sequence_null(P, lambda H: float(dict(H.degree()) == dict(P.degree())
                                                      and nx.number_of_selfloops(H) == 0), n=20)
    assert same.all()
    a = cn.degree_sequence_null(P, nx.degree_assortativity_coefficient, n=20)
    assert np.array_equal(a, cn.degree_sequence_null(P, nx.degree_assortativity_coefficient, n=20))   # seeded
    assert a.std() > 0                                             # and the graphs do differ


# --------------------------------------------------------------------------- communities
def test_louvain_two_cliques():
    G = two_cliques(5)
    comms, q, runs = cn.louvain(G, runs=5)
    assert [sorted(c) for c in comms] == [[f"x{i}" for i in range(5)], [f"y{i}" for i in range(5)]]
    assert np.isclose(q, nx.community.modularity(G, comms, weight="rho")) and len(runs) == 5
    assert np.isclose(cn.partition_stability(runs, list(G)), 1.0)
    part = cn.membership(comms, list(G))
    assert part["x3"] == 0 and part["y0"] == 1                     # ties in size: sorted member names decide
    tab = cn.contingency(part, pd.Series({n: n[0] for n in G}))
    assert tab.loc[0, "x"] == 5 and tab.loc[1, "y"] == 5 and tab.to_numpy().sum() == 10


def test_nmi_known_values():
    a = [0, 0, 0, 1, 1, 1]
    assert np.isclose(cn.nmi(a, a), 1.0)
    assert np.isclose(cn.nmi(a, [5, 5, 5, 2, 2, 2]), 1.0)                       # labels do not matter
    assert np.isclose(cn.nmi([0, 0, 1, 1], [0, 1, 0, 1]), 0.0)                  # independent
    b = [0, 0, 1, 1, 2, 2]                                                       # I = (2/3) ln 2
    expected = 2 * (2 / 3) * np.log(2) / (np.log(2) + np.log(3))
    assert np.isclose(cn.nmi(a, b), expected) and np.isclose(cn.nmi(b, a), expected)
    assert cn.nmi([0, 0, 0], [1, 1, 1]) == 1.0                                   # one group each


def test_nmi_permutation_test_and_chance_correction():
    part = pd.Series(np.repeat([0, 1, 2], 10), index=[f"n{i}" for i in range(30)])
    labels = pd.Series(np.repeat(["a", "b", "c"], 10), index=part.index)
    real, null, p = cn.nmi_permutation_test(part, labels, n=500)
    assert np.isclose(real, 1.0) and len(null) == 500 and np.isclose(p, 1 / 501)
    assert null.mean() < 0.2
    assert np.isclose(cn.chance_corrected(real, null), 1.0)
    assert np.isclose(cn.chance_corrected(null.mean(), null), 0.0)
    rng = np.random.default_rng(9)
    unrelated = pd.Series(rng.permutation(labels.to_numpy()), index=part.index)
    assert cn.nmi_permutation_test(part, unrelated, n=500)[2] > 0.01


# --------------------------------------------------------------------------- bootstrap
def test_block_bootstrap_index():
    idx = cn.block_bootstrap_index(103, 20, np.random.default_rng(10))
    assert len(idx) == 103 and idx.min() >= 0 and idx.max() < 103
    inside = np.arange(1, 103) % 20 != 0                           # positions that continue a block
    assert (np.diff(idx)[inside] == 1).all()


def test_bootstrap_mst_and_hub_shares():
    R = returns(T=200, N=10, seed=11)
    b = cn.bootstrap_mst(R, n=6, block=10)
    assert len(b) == 6 and list(b.columns) == ["b", "hub", "hubs", "hub_degree", "tree_length"]
    assert all(row.hub in row.hubs.split("|") for row in b.itertuples())
    assert b.equals(cn.bootstrap_mst(R, n=6, block=10))            # seeded
    shares = cn.hub_shares(pd.Series(["a|b", "a", "c"]))
    assert np.isclose(shares["a"], 0.5) and np.isclose(shares["b"], 1 / 6) and np.isclose(shares["c"], 1 / 3)
    assert np.isclose(shares.sum(), 1.0) and shares.index[0] == "a"


# --------------------------------------------------------------------------- null models
def test_surrogates_keep_what_they_should():
    X = returns(T=250, N=9, seed=12).to_numpy()
    S = cn.surrogate(X, np.random.default_rng(1), "shuffle")
    assert np.allclose(np.sort(S, axis=0), np.sort(X, axis=0)) and not np.allclose(S, X)
    assert abs(cn.mean_correlation(cn.correlation(S))) < 0.05      # co-movement is gone
    m = X.mean(axis=1)
    A = np.column_stack([np.ones_like(m), m])
    fit = A @ np.linalg.lstsq(A, X, rcond=None)[0]
    S1 = cn.surrogate(X, np.random.default_rng(1), "one_factor")
    assert np.allclose(np.sort(S1 - fit, axis=0), np.sort(X - fit, axis=0))    # residuals only reordered
    assert cn.mean_correlation(cn.correlation(S1)) > 0.2                       # the market part is kept
    assert abs(cn.mean_correlation(cn.correlation(S1 - fit))) < 0.05           # nothing left beyond the market
    try:
        cn.surrogate(X, np.random.default_rng(1), "two_factor")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown null model must raise ValueError")


def test_null_realisation():
    X = returns(T=150, N=10, seed=13).to_numpy()
    labels = tuple("ab" * 5)
    row = cn.null_realisation(X, 3, model="one_factor", labels=labels, louvain_runs=3)
    assert row == cn.null_realisation(X, 3, model="one_factor", labels=labels, louvain_runs=3)   # stream (seed, r)
    assert row["tree_length"] != cn.null_realisation(X, 4, model="one_factor", with_pmfg=False)["tree_length"]
    assert set(row) == {"r", "mean_rho", "lambda_1", "lambda_2", "tree_length", "mst_max_degree", "mst_hub",
                        "mst_centralization", "sector_r_mst", "sector_excess_mst", "pmfg_max_degree",
                        "pmfg_clustering", "pmfg_centralization", "Q", "communities", "sector_r_pmfg",
                        "sector_excess_pmfg", "sector_nmi"}
    plain = cn.null_realisation(X, 3, model="shuffle", with_pmfg=False)
    assert set(plain) == {"r", "mean_rho", "lambda_1", "lambda_2", "tree_length", "mst_max_degree", "mst_hub",
                          "mst_centralization"}
    # the same realisation recomputed by hand
    C = cn.correlation(cn.surrogate(X, np.random.default_rng([cn.SEED, 3]), "one_factor"))
    lam = np.linalg.eigvalsh(C.to_numpy())
    assert np.isclose(row["lambda_1"], lam[-1]) and np.isclose(row["lambda_2"], lam[-2])
    T = cn.mst(C)
    lab = pd.Series(list(labels))
    assert np.isclose(row["tree_length"], cn.tree_length(T)) and row["mst_max_degree"] == cn.hub(T)[1]
    assert np.isclose(row["sector_r_mst"], cn.homophily(T, lab)[2])
    null = cn.homophily_null(T, lab, cn.NULL_RELABELLINGS, [cn.SEED, 3, 1])
    assert np.isclose(row["sector_excess_mst"], row["sector_r_mst"] - null.mean())


def test_null_ensemble_cache():
    R = returns(T=120, N=8, seed=14)
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "null.csv"
        first = cn.null_ensemble(R, 4, cache, model="one_factor", with_pmfg=False)
        assert list(first["r"]) == [0, 1, 2, 3]
        text = cache.read_text()
        more = cn.null_ensemble(R, 6, cache, model="one_factor", with_pmfg=False)     # resumes: two new rows
        assert list(more["r"]) == list(range(6)) and cache.read_text().startswith(text)
        assert more.iloc[:4].equals(first)
        text = cache.read_text()
        again = cn.null_ensemble(R, 6, cache, model="one_factor", with_pmfg=False)    # nothing left to do
        assert cache.read_text() == text and again.equals(more)
        assert len(cn.null_ensemble(R, 3, cache, model="one_factor", with_pmfg=False)) == 3   # r < n only
        other = cn.null_ensemble(R * 2 + 0.01 * np.arange(len(R))[:, None], 6, cache, model="one_factor",
                                 with_pmfg=False)                                      # other data: recomputed
        assert not np.allclose(other["mean_rho"], more["mean_rho"])
        spearman = cn.null_ensemble(R, 6, cache, model="one_factor", with_pmfg=False, estimator="spearman")
        assert not np.allclose(spearman["tree_length"], more["tree_length"])          # other settings: recomputed
        parallel = cn.null_ensemble(R, 6, Path(tmp) / "parallel.csv", model="one_factor", with_pmfg=False,
                                    workers=2)
        serial = cn.null_ensemble(R, 6, Path(tmp) / "serial.csv", model="one_factor", with_pmfg=False)
        assert parallel.equals(serial) and np.allclose(serial["tree_length"], more["tree_length"])


def test_compare_to_null():
    null = np.arange(1, 100)                                       # 99 values, mean 50
    less = cn.compare_to_null(0, null, "less")
    assert np.isclose(less["p"], 1 / 100) and less["n_null"] == 99 and np.isclose(less["null_mean"], 50)
    assert np.isclose(less["z"], (0 - 50) / null.std(ddof=1))
    assert np.isclose(cn.compare_to_null(0, null, "greater")["p"], 1.0)
    assert np.isclose(cn.compare_to_null(0, null)["p"], 1 / 100)   # two-sided: distance from the null mean
    assert np.isclose(cn.compare_to_null(50, null)["p"], 1.0)
    skewed = np.array([1] * 90 + [20] * 10)                        # a skewed null: the two differ
    assert np.isclose(cn.compare_to_null(0, skewed, "less")["p"], 1 / 101)
    assert np.isclose(cn.compare_to_null(0, skewed)["p"], 11 / 101)


def test_fingerprint():
    X = returns(seed=15).to_numpy()
    f = cn.fingerprint(X)
    assert len(f) == 12 and f == cn.fingerprint(X.copy())
    assert f != cn.fingerprint(X + 1e-6)


# --------------------------------------------------------------------------- project data
def test_project_data():
    path = cn.DATA / "processed" / "logret_top70.csv"
    if not path.exists():
        print("    (data files not found: skipped)")
        return
    R = cn.load_returns()
    sectors = cn.load_sectors()
    assert R.shape == (1584, 70) and not R.isna().any().any()
    assert str(R.index[0].date()) == "2021-07-01" and str(R.index[-1].date()) == "2025-10-31"
    assert set(sectors.index) == set(R.columns) and sectors.nunique() == 6


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"ok    {name}")
        except Exception as e:   # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
