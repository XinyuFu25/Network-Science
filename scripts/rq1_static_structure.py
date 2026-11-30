#!/usr/bin/env python3
"""
RQ1 · Static structure of the crypto correlation network.

Steps 2 and 3 of the project plan:
  * Step 2: correlation and distance matrices for the full sample and each calendar year; minimum
    spanning tree (MST, N-1 edges) and planar maximally filtered graph (PMFG, 3N-6 edges); degree,
    strength, betweenness, closeness and eigenvector centrality; sector homophily and degree
    assortativity.
  * Null models: N0 time shuffle (the plan's null model) and N1 one-factor (Bonanno et al. 2003);
    both randomise the return series and rebuild the graphs. The eigenvalues of the correlation
    matrices are compared with the same two null models.
  * Step 3: Louvain on the PMFG, modularity against both null models, NMI and AMI with the sector
    labels, raw correlations against correlations with the market mode removed.
  * Robustness: block bootstrap of hubs and tree length; Spearman and winsorised correlations; the
    market mode removed in two ways; the 60 most liquid coins; Louvain resolutions 0.8 and 1.2 and
    five sets of Louvain seeds.

Run from any directory:   python scripts/rq1_static_structure.py

Inputs    data/processed/logret_top70.csv, data/sector_labels.csv
Outputs   results/rq1/figures (fig1-fig9), results/rq1/tables, results/rq1/graphs (GraphML, opens in Gephi)
Runtime   two to three minutes with the cached null ensembles in results/rq1/cache/; about an hour and
          a half to recompute them on one core (set WORKERS below to use more processes).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # no screen needed: every figure is written to results/rq1/figures
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cryptonet as cn  # noqa: E402
import netplot as npl  # noqa: E402

FIG, TAB = ROOT / "results/rq1/figures", ROOT / "results/rq1/tables"
GRAPHS, CACHE = ROOT / "results/rq1/graphs", ROOT / "results/rq1/cache"

N_NULL_MST = 1000         # null realisations for the MST statistics
N_NULL_KEY = 1000         # ... for the two PMFG ensembles the main statements rest on (section 4)
N_NULL_PMFG = 100         # ... for the other PMFG ensembles (about 2 s per PMFG)
LOUVAIN_RUNS = 20         # best of 20 Louvain runs, for real and null graphs alike
LOUVAIN_SEEDS = 5         # sets of Louvain runs in the resolution table of section 7
N_PERM = 1000             # relabellings for the NMI and homophily tests
N1_SIDE = {"tree_length": "less", "mst_max_degree": "less", "pmfg_max_degree": "less",   # direction of the
           "pmfg_clustering": "less", "Q": "greater"}                                    # statements against N1
N_BOOT, BLOCK = 200, 20   # block bootstrap: resamples and block length in days
WORKERS = 1               # processes for the null ensembles when the cache is missing


def show(table) -> None:
    """Print a table to the console."""
    print()
    print(table.to_string() if hasattr(table, "to_string") else table)


def main() -> None:
    for d in (FIG, TAB, TAB / "yearly", GRAPHS, CACHE):
        d.mkdir(parents=True, exist_ok=True)

    npl.style()
    pd.set_option("display.precision", 3)
    R = cn.load_returns()
    sectors = cn.load_sectors().loc[R.columns]
    nodes = list(R.columns)
    N, T_days = R.shape[1], R.shape[0]
    print(f"{N} assets, {T_days} daily returns, {R.index[0].date()} to {R.index[-1].date()}")
    print(sectors.value_counts().to_string())

    # --------------------------------------------------------------------------------------------
    # 1 · Correlation and distance matrices
    # --------------------------------------------------------------------------------------------
    #
    # For assets $i, j$ with daily log-returns $r_{i,t}$, $\rho_{ij}$ is the Pearson correlation
    # over the sample and
    #
    # $$d_{ij} = \sqrt{2\,(1-\rho_{ij})},$$
    #
    # a metric distance (Mantegna 1999): $d_{ij}=0$ for perfectly correlated assets and $\sqrt{2}$
    # for uncorrelated ones. The share of variance carried by the largest eigenvalue of the
    # correlation matrix, $\lambda_1/N$, measures how strongly a single market mode dominates;
    # $\rho_{i,m}$ is the correlation of coin $i$ with the equal-weight market return $m_t =
    # \frac{1}{N}\sum_i r_{i,t}$.

    C = cn.correlation(R)
    rho = cn.offdiag(C)
    rho_bar = cn.node_mean_correlation(C)
    rho_m = cn.market_correlation(R)
    C.round(4).to_csv(TAB / "correlation_full.csv")
    print(f"mean rho = {rho.mean():.3f} (min {rho.min():.3f}, max {rho.max():.3f}); "
          f"lambda_1/N = {cn.market_mode_share(C):.3f}")
    print("highest average correlation:  ", ", ".join(f"{k} {v:.2f}" for k, v in rho_bar.nlargest(5).items()))
    print("lowest average correlation:   ", ", ".join(f"{k} {v:.2f}" for k, v in rho_bar.nsmallest(5).items()))
    print("highest correlation with m:   ", ", ".join(f"{k} {v:.3f}" for k, v in rho_m.nlargest(5).items()))
    v1 = np.abs(np.linalg.eigh(C.to_numpy())[1][:, -1])
    print(f"m vs the portfolio weighted by the first eigenvector: correlation "
          f"{np.corrcoef(R.to_numpy() @ (v1 / v1.sum()), R.mean(axis=1))[0, 1]:.4f}; BTC vs m: {rho_m['BTC']:.3f}")

    order = (pd.DataFrame({"sector": sectors, "rho_bar": rho_bar})
             .assign(k=lambda d: d["sector"].map(npl.SECTOR_ORDER.index))
             .sort_values(["k", "rho_bar"], ascending=[True, False]).index)
    bounds = np.cumsum(sectors.value_counts().reindex(npl.SECTOR_ORDER).to_numpy())

    fig, ax = plt.subplots(figsize=(8.8, 8.4))
    A = C.loc[order, order].to_numpy(copy=True)
    np.fill_diagonal(A, np.nan)                   # rho_ii = 1 would dominate the colour scale
    cmap = npl.BLUES.with_extremes(bad=npl.SURFACE)
    im = ax.imshow(A, cmap=cmap, vmin=0.25, vmax=0.9, interpolation="nearest")
    for b in bounds[:-1]:
        ax.axhline(b - 0.5, color=npl.SURFACE, lw=1.6)
        ax.axvline(b - 0.5, color=npl.SURFACE, lw=1.6)
    ax.set_xticks(range(N), order, rotation=90, fontsize=5.5)
    ax.set_yticks(range(N), order, fontsize=5.5)
    ax.tick_params(length=0)
    for s, a, b in zip(npl.SECTOR_ORDER, np.r_[0, bounds[:-1]], bounds):
        ax.text(N + 0.8, (a + b - 1) / 2, npl.SECTOR_NAMES[s], va="center", ha="left", fontsize=8,
                color=npl.INK2, clip_on=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.03, pad=0.08)
    cb.set_label("Pearson correlation of daily log-returns (diagonal left blank)", fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Correlation matrix, full sample, grouped by sector (within a sector: by average correlation)")
    fig.savefig(FIG / "fig1_correlation_matrix.png")
    plt.close(fig)

    # --------------------------------------------------------------------------------------------
    # 2 · MST and PMFG, raw and with the market mode removed
    # --------------------------------------------------------------------------------------------
    #
    # The MST keeps the $N-1$ edges of smallest total distance that connect all assets. The PMFG
    # adds edges in order of decreasing correlation as long as the graph stays planar and ends
    # with $3(N-2)$ edges; it always contains the MST and keeps triangles and 4-cliques
    # (Tumminello et al. 2005). The normalised tree length
    #
    # $$L = \frac{1}{N-1}\sum_{(i,j)\in \mathrm{MST}} d_{ij}$$
    #
    # shrinks when the market moves together (Onnela et al. 2003).
    #
    # To look behind the common market factor, both graphs are also built from the residuals
    # $\varepsilon_{i,t}$ of $r_{i,t} = \alpha_i + \beta_i m_t + \varepsilon_{i,t}$ (OLS for each
    # coin); correlations of the residuals are partial correlations given the market.
    #
    # A random-matrix check tells how much of each correlation matrix is more than noise. For $N$
    # unrelated series of length $T$ the eigenvalues of the correlation matrix stay below the
    # Marchenko–Pastur edge $\lambda_+ = (1+\sqrt{N/T})^2$ (Laloux et al. 1999; Plerou et al.
    # 2002). The raw matrix cannot be held against that edge: the market mode $\lambda_1$ carries
    # about 60 % of the variance, which pushes every other eigenvalue down, and the share of
    # variance that is not market differs widely between coins. The benchmarks are therefore
    # simulated (section 4). The raw matrix is compared with the second eigenvalue of the
    # one-factor surrogates N1, which have no structure beyond the market by construction; the
    # market-removed matrix with the largest eigenvalue of its time-shuffled copies, which the
    # Marchenko–Pastur edge approximates. Eigenvalues above every simulated value carry
    # structure that the market factor does not explain.

    T, P = cn.mst(C), cn.pmfg(C)
    E = cn.market_residuals(R)
    C_res = cn.correlation(E)
    T_res, P_res = cn.mst(C_res), cn.pmfg(C_res)
    for Tm, Pm in [(T, P), (T_res, P_res)]:
        assert Tm.number_of_edges() == N - 1 and nx.is_tree(Tm)
        assert Pm.number_of_edges() == 3 * (N - 2) and nx.is_planar(Pm)
        assert all(Pm.has_edge(u, v) for u, v in Tm.edges)          # the MST lies inside the PMFG
    hub_T, k_T = cn.hub(T)
    hub_P, k_P = cn.hub(P)
    print(f"MST : L = {cn.tree_length(T):.3f}, hub {hub_T} (degree {k_T})")
    print(f"PMFG: hub {hub_P} (degree {k_P}), average clustering {cn.clustering(P):.3f}")
    print("largest PMFG degrees:", ", ".join(f"{n} {k}" for n, k in sorted(P.degree(), key=lambda x: -x[1])[:6]))
    neg = sum(r < 0 for *_, r in P_res.edges(data="rho"))
    print(f"market removed: mean residual correlation {cn.mean_correlation(C_res):.4f} (the market average contains "
          f"every coin, which alone gives about -1/(N-1) = {-1 / (N - 1):.4f}); MST hub {cn.hub_label(T_res)}, "
          f"PMFG hub {cn.hub_label(P_res)}; "
          f"{neg} of {P_res.number_of_edges()} PMFG edges have rho < 0 and get weight ~0 in Louvain")
    lam, lam_res = (np.linalg.eigvalsh(Cx.to_numpy())[::-1] for Cx in (C, C_res))      # largest first
    lam_plus = (1 + np.sqrt(N / T_days)) ** 2
    print("largest eigenvalues: raw", ", ".join(f"{x:.3f}" for x in lam[:5]), "| market removed",
          ", ".join(f"{x:.3f}" for x in lam_res[:5]), f"| Marchenko-Pastur edge {lam_plus:.3f} "
          f"({int((lam_res > lam_plus).sum())} market-removed eigenvalues above it)")
    for name, G in [("mst_full", T), ("pmfg_full", P), ("mst_market_removed", T_res), ("pmfg_market_removed", P_res)]:
        nx.write_graphml(G, GRAPHS / f"{name}.graphml")

    pos_T = nx.kamada_kawai_layout(T)
    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    npl.draw_network(ax, T, pos_T, sectors, sizes=npl.degree_sizes(T), edge_color=npl.MUTED, edge_width=0.8)
    ax.legend(handles=npl.sector_handles(sectors), loc="lower right", title="Sector (coins)",
              title_fontsize=8, alignment="left")
    ax.set_title(f"MST, full sample: {N} coins, {N - 1} edges, L = {cn.tree_length(T):.3f}. Marker area ∝ degree")
    fig.savefig(FIG / "fig2_mst_full.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    npl.draw_network(ax, P, pos_T, sectors, sizes=npl.degree_sizes(P), highlight=T.edges,
                     edge_width=0.35, label_size=6)
    extra = [Line2D([], [], color=npl.INK2, lw=1.0, label="MST edges"),
             Line2D([], [], color=npl.AXIS, lw=0.8, label="other PMFG edges")]
    ax.legend(handles=npl.sector_handles(sectors) + extra, loc="lower right", title="Sector (coins)",
              title_fontsize=8, alignment="left")
    ax.set_title(f"PMFG, full sample: {P.number_of_edges()} edges, drawn on the MST layout. Marker area ∝ degree")
    fig.savefig(FIG / "fig3_pmfg_full.png")
    plt.close(fig)

    # --------------------------------------------------------------------------------------------
    # 3 · Centrality: core coins and bridges
    # --------------------------------------------------------------------------------------------
    #
    # Five measures on both graphs: degree $k_i$; strength $s_i=\sum_{j} \rho_{ij}$ over
    # neighbours; betweenness and closeness with $d_{ij}$ as edge length; eigenvector centrality
    # with $\rho_{ij}$ as edge weight. The ranks are compared with each coin's average correlation
    # $\bar\rho_i$ with the other 69 coins, to see how much of "centrality" is simply co-movement
    # with the market.

    cent = pd.concat({"MST": cn.centralities(T), "PMFG": cn.centralities(P)}, axis=1)
    cent.columns = [f"{g}_{m}" for g, m in cent.columns]
    measures = list(cent.columns)
    cent.insert(0, "sector", sectors)
    cent.insert(1, "mean_rho", rho_bar)
    cent.insert(2, "rho_market", rho_m)
    cent.round(4).to_csv(TAB / "centrality_full.csv")
    ranks = cent[measures].rank(ascending=False, method="min").astype(int)
    top = ranks.mean(axis=1).nsmallest(15).index
    show(ranks.loc[top])

    sp = pd.Series({m: spearmanr(cent[m], cent["mean_rho"]).statistic for m in measures},
                   name="Spearman with mean_rho")
    sp.to_csv(TAB / "centrality_vs_mean_rho.csv")
    show(sp.to_frame().T.round(2))
    show(cent[measures].corr(method="spearman").round(2))

    def neighbour_mix(G, n):
        nb = list(G.neighbors(n))
        return len(nb), len({sectors[m] for m in nb}), np.mean([sectors[m] != sectors[n] for m in nb])

    bridges = (pd.DataFrame([(n, sectors[n], *neighbour_mix(T, n), cent.loc[n, "MST_betweenness"]) for n in T],
                            columns=["coin", "sector", "MST neighbours", "neighbour sectors",
                                     "cross-sector share", "MST betweenness"])
               .set_index("coin").sort_values("MST betweenness", ascending=False))
    bridges.head(10).round(3).to_csv(TAB / "mst_bridges_top10.csv")
    show(bridges.head(10).round(3))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.1, 1]})
    M = ranks.loc[top]
    ax1.imshow(M.to_numpy(), cmap=npl.BLUES_R, vmin=1, vmax=40, aspect="auto")
    ax1.set_xticks(range(M.shape[1]), [c.split("_")[1] for c in M.columns], rotation=40, ha="right", fontsize=7.5)
    ax1.set_yticks(range(len(top)), top, fontsize=8)
    ax1.set_xticks(np.arange(-0.5, M.shape[1]), minor=True)
    ax1.set_yticks(np.arange(-0.5, M.shape[0]), minor=True)
    ax1.grid(which="minor", color=npl.SURFACE, linewidth=1.5)
    ax1.tick_params(which="both", length=0)
    ax1.axvline(4.5, color=npl.SURFACE, lw=5)
    for x, g in [(2, "MST"), (7, "PMFG")]:
        ax1.text(x, -0.8, g, ha="center", va="bottom", fontsize=9, color=npl.INK)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = int(M.iat[i, j])
            ax1.text(j, i, v, ha="center", va="center", fontsize=6.5, color="white" if v <= 18 else npl.INK)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_title("Rank of the 15 most central coins (1 = most central)", pad=20)

    y = cent["PMFG_eigenvector"]
    for s in npl.SECTOR_ORDER:
        idx = sectors.index[sectors == s]
        ax2.scatter(rho_bar[idx], y[idx], marker=npl.SECTOR_MARKERS[s], c=npl.SECTOR_COLORS[s], s=38,
                    edgecolors=npl.SURFACE, linewidths=0.8, zorder=3)
    for n in y.nlargest(6).index.union(rho_bar.nsmallest(3).index):
        ax2.annotate(n, (rho_bar[n], y[n]), xytext={"THETA": (4, -9)}.get(n, (4, 2)),
                     textcoords="offset points", fontsize=7)
    ax2.grid(True)
    ax2.set_xlabel(r"average correlation with the other coins, $\bar\rho_i$")
    ax2.set_ylabel("PMFG eigenvector centrality")
    ax2.set_title(f"Centrality vs. average correlation (Spearman {sp['PMFG_eigenvector']:.2f})")
    ax2.legend(handles=npl.sector_handles(), loc="upper left")
    fig.savefig(FIG / "fig4_centrality.png")
    plt.close(fig)

    # --------------------------------------------------------------------------------------------
    # 4 · Null models: time shuffle (N0) and one-factor (N1)
    # --------------------------------------------------------------------------------------------
    #
    # Both null models keep chosen properties of the data and randomise the rest,
    #   then rebuild the MST and PMFG:
    #
    # * N0, time shuffle (the project plan's null model). Every coin's return series is permuted
    #   independently in time: each return distribution is kept, all co-movement is destroyed.
    #   $H_0$: the coins are unrelated.
    # * N1, one-factor (Bonanno, Caldarelli, Lillo & Mantegna 2003, *Phys. Rev. E* 68, 046130).
    #   Each coin keeps its estimated link to the market, $\hat\alpha_i + \hat\beta_i m_t$, and
    #   only its residual series is permuted in time. $H_0$: coins move together only through the
    #   common market factor. A structure that also appears under N1 is explained by the market;
    #   differences from N1 point to structure beyond it.
    #
    # The standard network null model rewires links with every degree kept.
    # That does not work here: an MST must stay a tree and a PMFG planar, so a rewired copy would
    # not be comparable. Randomising the return series and rebuilding the graphs keeps every
    # constraint. (Degree-preserving randomisation is used once, in section 6, for degree
    # assortativity.)
    #
    # 1,000 realisations for the MST statistics and for the two PMFG ensembles the main statements
    # rest on (N1 here, and N0 of the market-removed returns in section 5); 100 for the other
    # PMFG ensembles (about 2 s per PMFG). Louvain uses the best of 20 runs for real and null
    # graphs alike. Empirical p-values, $p = \dfrac{1 + \#\{\text{null values at least as
    # extreme}\}}{1 + n}$. Against N0 no direction is expected, and "extreme" means at least as
    # far from the null mean (two-sided). Against N1 every statement names a direction (shorter,
    # smaller, less clustered, more modular), so the p-value is one-sided in that direction, as
    # for the hub test; the same holds for the market-removed modularity against N0 and
    # for the sector statistics against N1 (sections 5 and 6). The side matters where a null
    # distribution is skewed, as the largest degree under N1 is. The smallest attainable value is
    # $1/(n+1)$: 0.001 with 1,000 realisations, 0.0099 with 100. Because many p-values sit at
    # that floor, the z-score (distance from the null mean in null standard deviations) is
    # listed next to each. The largest MST degree is reported instead of the degree
    # centralisation: for a tree the two are equivalent.
    #
    # Each realisation also records the two largest eigenvalues of its correlation matrix (for
    # the check announced in section 2) and, under N1, the sector assortativity of each graph,
    # its excess over relabellings of the same graph (section 6) and the NMI of its communities
    # with the sectors (section 5).
    #
    # Under N1 the PMFG statistics move together: realisations with a larger hub are less
    # modular, and the more clustered ones are less modular too (correlations printed below the
    # table). The real PMFG's smaller hub, lower clustering and higher modularity are therefore
    # not three independent differences from N1; together they say that the real graph is less
    # star-like.

    ens = {
        ("N0", "mst"): cn.null_ensemble(R, N_NULL_MST, CACHE / "null_shuffle_mst.csv", model="shuffle",
                                        with_pmfg=False, workers=WORKERS),
        ("N1", "mst"): cn.null_ensemble(R, N_NULL_MST, CACHE / "null_onefactor_mst.csv", model="one_factor",
                                        with_pmfg=False, workers=WORKERS, labels=sectors.to_numpy()),
        ("N0", "pmfg"): cn.null_ensemble(R, N_NULL_PMFG, CACHE / "null_shuffle_pmfg.csv", model="shuffle",
                                         louvain_runs=LOUVAIN_RUNS, workers=WORKERS),
        ("N1", "pmfg"): cn.null_ensemble(R, N_NULL_KEY, CACHE / "null_onefactor_pmfg.csv", model="one_factor",
                                         louvain_runs=LOUVAIN_RUNS, workers=WORKERS, labels=sectors.to_numpy()),
        ("N0 residuals", "pmfg"): cn.null_ensemble(E, N_NULL_KEY, CACHE / "null_shuffle_resid_pmfg.csv",
                                                   model="shuffle", louvain_runs=LOUVAIN_RUNS, workers=WORKERS),
    }
    assert [len(v) for v in ens.values()] == [N_NULL_MST, N_NULL_MST, N_NULL_PMFG, N_NULL_KEY, N_NULL_KEY]
    comms_raw, Q_raw, runs_raw = cn.louvain(P, runs=LOUVAIN_RUNS)

    statistics = {"MST normalised tree length": (cn.tree_length(T), "mst", "tree_length"),
                  "MST largest degree": (k_T, "mst", "mst_max_degree"),
                  "PMFG largest degree": (k_P, "pmfg", "pmfg_max_degree"),
                  "PMFG average clustering": (cn.clustering(P), "pmfg", "pmfg_clustering"),
                  "PMFG modularity Q": (Q_raw, "pmfg", "Q")}
    rows = []
    for name, (obs, kind, col) in statistics.items():
        row = {"statistic": name, "observed": obs}
        for tag, side in [("N0", "two-sided"), ("N1", N1_SIDE[col])]:
            t = cn.compare_to_null(obs, ens[tag, kind][col], side)
            row.update({f"{tag} mean": t["null_mean"], f"{tag} sd": t["null_sd"], f"{tag} z": t["z"], f"{tag} p": t["p"]})
        row["N1 p is one-sided for"] = {"less": "observed below N1", "greater": "observed above N1"}[N1_SIDE[col]]
        rows.append(row)
    tests = pd.DataFrame(rows).set_index("statistic")
    tests.to_csv(TAB / "null_model_tests.csv")
    show(tests)
    n1_hubs = ens["N1", "mst"].mst_hub.map(dict(enumerate(nodes))).value_counts(normalize=True)
    print("N1 MST hub:", ", ".join(f"{k} {v:.0%}" for k, v in n1_hubs.head(3).items()),
          f"| mean correlation: real {rho.mean():.3f}, N1 {ens['N1', 'mst'].mean_rho.mean():.3f}, N0 {ens['N0', 'mst'].mean_rho.mean():.4f}")
    n1_corr = ens["N1", "pmfg"][["pmfg_max_degree", "pmfg_clustering", "Q"]].corr()
    print(f"within N1 ({N_NULL_KEY} PMFGs): correlation of Q with the largest degree {n1_corr.loc['Q', 'pmfg_max_degree']:.2f}, "
          f"of Q with the clustering {n1_corr.loc['Q', 'pmfg_clustering']:.2f}, "
          f"of the clustering with the largest degree {n1_corr.loc['pmfg_clustering', 'pmfg_max_degree']:.2f}")

    # the spectrum against the simulated benchmarks of section 2
    lam2_n1, lam1_n0res = ens["N1", "mst"]["lambda_2"], ens["N0 residuals", "pmfg"]["lambda_1"]
    n_above = {"raw": int((lam[1:] > lam2_n1.max()).sum()), "market removed": int((lam_res > lam1_n0res.max()).sum())}
    spec = cn.compare_to_null(lam[1], lam2_n1, "greater")
    print(f"raw matrix: lambda_1/N = {lam[0] / N:.3f} (N1 mean {ens['N1', 'mst']['lambda_1'].mean() / N:.3f}); "
          f"lambda_2 = {lam[1]:.3f} against N1: mean {spec['null_mean']:.3f}, largest {lam2_n1.max():.3f}, "
          f"z = {spec['z']:.1f}, p = {spec['p']:.3f}; {n_above['raw']} eigenvalues beyond the market mode lie above every N1 lambda_2")
    print(f"market removed: lambda_1 = {lam_res[0]:.3f} against its time-shuffled copies: mean {lam1_n0res.mean():.3f}, "
          f"largest {lam1_n0res.max():.3f}; {n_above['market removed']} eigenvalues lie above every shuffled lambda_1")

    colors = {"N0": npl.SECTOR_COLORS["L1"], "N1": "#eb6834"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for ax, (name, (obs, kind, col)) in zip(axes.flat, statistics.items()):
        vals = {tag: ens[tag, kind][col].to_numpy(dtype=float) for tag in ["N0", "N1"]}
        lo = min(obs, *(v.min() for v in vals.values()))
        hi = max(obs, *(v.max() for v in vals.values()))
        span = hi - lo
        ax.set_xlim(lo - 0.08 * span, hi + 0.08 * span)
        ax.set_ylim(0, 1)
        # one bin grid per panel, shared by both nulls: integer bins for degrees, 60 bins otherwise,
        # so a null far narrower than the axis shows up as one or two solid bars instead of hairlines
        if col.endswith("max_degree"):
            edges = np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1.5)
        else:
            edges = np.linspace(lo, hi, 61)
        for tag, v in vals.items():
            counts, _ = np.histogram(v, bins=edges)
            ax.bar(edges[:-1], 0.5 * counts / counts.max(), width=np.diff(edges), align="edge",
                   color=colors[tag], edgecolor=npl.SURFACE, linewidth=0.5)
        ax.axvline(obs, color=npl.INK, lw=1.6)
        right_half = obs > lo + span / 2
        ax.annotate(f"observed {obs:.3g}", xy=(obs, 0.95), xycoords=("data", "axes fraction"),
                    xytext=(-5 if right_half else 5, 0), textcoords="offset points",
                    ha="right" if right_half else "left", va="top", fontsize=8)
        ax.set_title(name)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes.flat[5].axis("off")
    axes.flat[5].legend(handles=[Patch(color=colors["N0"], label="N0: time shuffle"),
                                 Patch(color=colors["N1"], label="N1: one-factor"),
                                 Line2D([], [], color=npl.INK, lw=1.6, label="observed")],
                        loc="center", fontsize=9, title="Distributions over null realisations",
                        title_fontsize=9)
    fig.suptitle(f"Observed networks against two null models ({N_NULL_MST:,} realisations each; "
                 f"{N_NULL_PMFG} for the PMFG statistics under N0)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_null_model.png")
    plt.close(fig)

    # --------------------------------------------------------------------------------------------
    # 5 · Communities and sector labels
    # --------------------------------------------------------------------------------------------
    #
    # Louvain (best of 20 runs, edge weight $\rho_{ij}$) on the PMFG, for raw and for
    # market-removed correlations. Agreement with the sectors uses the normalised mutual information,
    #
    # $$\mathrm{NMI}(A,B)=\frac{2\,I(A;B)}{H(A)+H(B)},$$
    #
    # tested against 1,000 random relabellings that keep the sector sizes. The NMI of a random
    # labelling grows with the number of communities, so it is also reported chance-corrected,
    #
    # $$\mathrm{AMI} = \frac{\mathrm{NMI} - \overline{\mathrm{NMI}}_{\text{relabel}}}{1 -
    # \overline{\mathrm{NMI}}_{\text{relabel}}},$$
    #
    # which is the adjusted mutual information (Vinh, Epps & Bailey 2010), estimated from the
    # relabellings. Stability is the mean NMI between the partitions of the 20 runs. For the raw
    # graph the NMI is also compared with N1: if sectors differed only in their market betas, a
    # market factor alone could produce communities that partly match the sectors. For the
    # market-removed graph N1 coincides with N0 (its market part is already gone), so only N0 is
    # used there.
    #
    # Whether there is community structure at all is tested on the market-removed graph, whose
    # modularity is compared with N0 (one-sided: more modular). The modularity of the raw graph
    # is not used for this: against N0 it is lower (every planar graph of unrelated series is
    # highly modular), and against N1 it is higher mostly because the real hub is smaller
    # (section 4). The p-values against N1 are one-sided as in section 4; the raw modularity
    # against N0 is two-sided.

    part_raw = cn.membership(comms_raw, nodes)
    comms_res, Q_res, runs_res = cn.louvain(P_res, runs=LOUVAIN_RUNS)
    part_res = cn.membership(comms_res, nodes)
    rows = {}
    for name, comms, Q, runs, part, nulls in [
            ("raw correlations", comms_raw, Q_raw, runs_raw, part_raw,
             {"N0": (ens["N0", "pmfg"], "two-sided"), "N1": (ens["N1", "pmfg"], "greater")}),
            ("market mode removed", comms_res, Q_res, runs_res, part_res,
             {"N0": (ens["N0 residuals", "pmfg"], "greater")})]:
        nm, nm_null, p_nm = cn.nmi_permutation_test(part, sectors, n=N_PERM)
        row = {"communities": len(comms), "community sizes": "/".join(str(len(c)) for c in comms), "Q": Q}
        for tag in ["N0", "N1"]:
            if tag in nulls:
                null, side = nulls[tag]
                t = cn.compare_to_null(Q, null.Q, side)
                row.update({f"Q {tag} mean": t["null_mean"], f"Q {tag} z": t["z"], f"Q {tag} p": t["p"]})
            else:
                row.update({f"Q {tag} mean": np.nan, f"Q {tag} z": np.nan, f"Q {tag} p": np.nan})
        row.update({"stability (mean NMI between runs)": cn.partition_stability(runs, nodes),
                    "NMI with sectors": nm, "NMI under relabelling (mean)": nm_null.mean(), "NMI p": p_nm,
                    "AMI with sectors": cn.chance_corrected(nm, nm_null)})
        if "N1" in nulls:
            t = cn.compare_to_null(nm, nulls["N1"][0].sector_nmi, "greater")
            row.update({"NMI with sectors, N1 mean": t["null_mean"], "NMI with sectors, N1 z": t["z"],
                        "NMI with sectors, N1 p": t["p"]})
        else:
            row.update({"NMI with sectors, N1 mean": np.nan, "NMI with sectors, N1 z": np.nan,
                        "NMI with sectors, N1 p": np.nan})
        rows[name] = row
    comm_summary = pd.DataFrame(rows)
    ami_raw, ami_res = comm_summary.loc["AMI with sectors"]
    comm_summary.to_csv(TAB / "communities_summary.csv")
    pd.DataFrame({"sector": sectors, "community_raw": part_raw + 1,
                  "community_market_removed": part_res + 1}).to_csv(TAB / "communities.csv")
    show(comm_summary)
    for name, part in [("raw", part_raw), ("market removed", part_res)]:
        print(f"\n{name}:")
        for c in sorted(part.unique()):
            members = part.index[part == c]
            print(f"  C{c + 1} ({len(members)}): " + ", ".join(members))

    pos_Pres = nx.kamada_kawai_layout(P_res)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.4))
    for ax, G, pos, part, Q, title in [
            (axes[0], P, pos_T, part_raw, Q_raw, "Raw correlations (layout of the MST in Fig. 2)"),
            (axes[1], P_res, pos_Pres, part_res, Q_res, "Market mode removed (Kamada-Kawai layout)")]:
        cc = npl.community_colors(part, sectors)
        npl.draw_network(ax, G, pos, sectors, colors={n: cc[part[n]] for n in G},
                         sizes=npl.degree_sizes(G, smax=180), edge_width=0.3, label_size=5.5)
        ax.legend(handles=npl.community_handles(part, sectors, cc), loc="upper left", bbox_to_anchor=(0, 0),
                  ncol=2, fontsize=7.5, title="Louvain community (coins): two largest sectors",
                  title_fontsize=8, alignment="left")
        ax.set_title(f"{title}\nPMFG with Louvain communities, Q = {Q:.3f}")
    fig.suptitle("Colour = community: a community takes its largest sector's colour unless a larger one already has it. "
                 "Marker shape = sector, as in Fig. 2.", x=0.01, y=1.0, ha="left", fontsize=8.5, color=npl.INK2)
    fig.savefig(FIG / "fig6_pmfg_communities.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, (title, part, col) in zip(axes, [("Raw correlations", part_raw, "raw correlations"),
                                             ("Market mode removed", part_res, "market mode removed")]):
        tab = cn.contingency(part, sectors).reindex(columns=npl.SECTOR_ORDER, fill_value=0)
        cmap = npl.BLUES.with_extremes(bad=npl.SURFACE)      # empty cells stay blank
        ax.imshow(np.ma.masked_equal(tab.to_numpy(), 0), cmap=cmap, vmin=0, vmax=tab.to_numpy().max(), aspect="auto")
        ax.set_xticks(np.arange(-0.5, tab.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, tab.shape[0]), minor=True)
        ax.grid(which="minor", color=npl.SURFACE, linewidth=2)
        ax.tick_params(which="minor", length=0)
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.iat[i, j]
                if v:
                    ax.text(j, i, v, ha="center", va="center", fontsize=8,
                            color="white" if v > 0.55 * tab.to_numpy().max() else npl.INK)
        ax.set_xticks(range(tab.shape[1]), [npl.SECTOR_NAMES[s] for s in tab.columns], rotation=25, ha="right")
        ax.set_yticks(range(tab.shape[0]), [f"C{c + 1} ({tab.loc[c].sum()})" for c in tab.index])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        s = comm_summary[col]
        ax.set_title(f"{title}\nQ = {s['Q']:.3f}, NMI = {s['NMI with sectors']:.3f}, AMI = {s['AMI with sectors']:.3f}")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_communities_vs_sectors.png")
    plt.close(fig)

    # --------------------------------------------------------------------------------------------
    # 6 · Sector homophily and degree assortativity
    # --------------------------------------------------------------------------------------------
    #
    # Homophily is measured by the share $O$ of links whose two ends lie in the same
    # sector, against the share expected if links ignored the sector,
    #
    # $$E = \sum_g \left(\frac{K_g}{2L}\right)^2,$$
    #
    # where $K_g$ is the total degree of sector $g$ and $2L$ the number of link ends. The
    # assortativity coefficient $r = (O-E)/(1-E)$ rescales the same comparison. Significance:
    # 1,000 random relabellings of the coins with the sector sizes kept, with $r$ as the test
    # statistic (with a dominant hub, $O$ alone is large whenever the hub happens to sit in a
    # large sector). The table also lists the excess of $r$ over the mean of those relabellings.
    #
    # For the MST and the raw PMFG the sector pattern is also compared with N1 (section 4), which
    # tells whether it is more than what coins' different market betas would produce. That
    # comparison uses the excess, not $r$ itself: on a star-like graph $E$ is dominated by the
    # sector of the hub, and $r$ is negative for almost any labelling (the line below the table
    # gives that level for the N1 graphs). The excess removes the level, so a graph of any shape
    # scores about zero when its links ignore the sectors.
    #
    # Degree assortativity tells whether hubs link to hubs. It is compared with
    # 1,000 random graphs with exactly the same degrees: uniformly random trees for the MST
    # (shuffled Prüfer codes), degree-preserving link swaps for the PMFGs (these need not stay
    # planar). If the random graphs give the same value, the degree correlation is a result of the
    # degree distribution.

    rows = {}
    n1 = {"MST": (ens["N1", "mst"], "mst"), "PMFG": (ens["N1", "pmfg"], "pmfg")}
    for name, G in [("MST", T), ("PMFG", P), ("PMFG, market removed", P_res)]:
        O, Ex, r, p, excess = cn.homophily_test(G, sectors, n=N_PERM)
        t = (cn.compare_to_null(excess, n1[name][0][f"sector_excess_{n1[name][1]}"], "greater") if name in n1
             else {"null_mean": np.nan, "z": np.nan, "p": np.nan})
        a = nx.degree_assortativity_coefficient(G)
        a_null = cn.degree_sequence_null(G, nx.degree_assortativity_coefficient, n=N_PERM)
        rows[name] = {"within-sector links O": O, "expected E": Ex, "sector assortativity r": r,
                      "p (relabelling)": p, "excess of r over relabelling": excess,
                      "excess under N1 (mean)": t["null_mean"], "excess vs N1: z": t["z"], "excess vs N1: p": t["p"],
                      "degree assortativity": a,
                      "degree assortativity, same degrees (mean)": a_null.mean(),
                      "degree assortativity p (same degrees)": cn.compare_to_null(a, a_null)["p"]}
    homo = pd.DataFrame(rows).T
    homo.to_csv(TAB / "homophily_assortativity.csv")
    show(homo)
    print("under N1, r itself is negative because of the star shape: " + "; ".join(
        f"{name} mean r {df[f'sector_r_{g}'].mean():.3f}, mean r of relabellings of the same graphs "
        f"{(df[f'sector_r_{g}'] - df[f'sector_excess_{g}']).mean():.3f}" for name, (df, g) in n1.items()))

    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x, w = np.arange(len(homo)), 0.36
    ax.bar(x - w / 2, homo["within-sector links O"], w, color=npl.SECTOR_COLORS["L1"], label="observed, O")
    ax.bar(x + w / 2, homo["expected E"], w, color=npl.MUTED, label="expected from the sectors' degrees, E")
    for i, (o, e) in enumerate(zip(homo["within-sector links O"], homo["expected E"])):
        ax.annotate(f"{o:.0%}", (i - w / 2, o), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.annotate(f"{e:.0%}", (i + w / 2, e), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, homo.index)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, 0.65)
    ax.grid(True, axis="y")
    ax.set_ylabel("links inside one sector")
    ax.legend(loc="upper right")
    ax.set_title("Sector homophily: links inside one sector, observed and expected")
    ax.set_xlabel(f"The p-values are not read off E: r = (O − E)/(1 − E) is tested against {N_PERM:,} random relabellings\n"
                  f"of the coins (largest p = {homo['p (relabelling)'].max():.3f}; all three r are positive).",
                  fontsize=7.5, color=npl.INK2, labelpad=8)
    fig.savefig(FIG / "fig8_homophily.png")
    plt.close(fig)

    # --------------------------------------------------------------------------------------------
    # 7 · Robustness to the correlation estimator
    # --------------------------------------------------------------------------------------------
    #
    # Pearson correlations react strongly to single extreme days, and crypto returns have heavy
    # tails. The tests of sections 4–6 against N1, the market-removed modularity against N0, the
    # agreement with the sectors and the sector homophily are therefore repeated with Spearman
    # rank correlations and with each coin's returns winsorised at its 0.5 % and 99.5 % quantiles
    # (`cn.WINSOR_Q`). The Pearson column uses the ensembles of section 4; the other columns have
    # their own, with 1,000 realisations for the MST statistics and 100 for the PMFG statistics
    # (the sector statistics under N1 are kept for Pearson only). The p-values are one-sided as
    # in section 4. The table also gives the eigenvalue counts of section 4 for every column, and
    # BTC's degree rank before and after the market mode is removed.
    #
    # The market mode is removed in two ways. *Residuals*: the OLS residuals of section 2, whose
    # correlations are then estimated with each estimator. *Partial correlations*: one correlation
    # matrix of the coins and $m_t$ with the same estimator, and
    #
    # $$\rho_{ij\mid m} =
    # \frac{\rho_{ij}-\rho_{im}\,\rho_{jm}}{\sqrt{(1-\rho_{im}^2)(1-\rho_{jm}^2)}}.$$
    #
    # For Pearson the two coincide; for Spearman and winsorised correlations only the second
    # removes the market with the same estimator throughout. A fourth column, *Pearson, top 60*,
    # repeats the Pearson analysis with the 60 most liquid coins, the lower end of the plan's
    # 60–70 coins (the market average then has 60 coins; edge and partition overlaps are taken
    # over the common coins). (No null ensemble is run for the partial-correlation graphs, so
    # their modularity is not reported.)
    #
    # The last table recomputes the agreement with the sectors for Louvain resolutions 0.8 and 1.2
    # (1 everywhere else) and for five sets of 20 Louvain runs (everywhere else the first set):
    # for a few graphs the best of 20 runs depends on the seeds. It lists the mean AMI over the
    # five sets and, for the 2025 graphs discussed in section 8, the smallest and the largest
    # p-value. Statements about changes of the AMI are kept only where they hold for all three
    # resolutions, and statements about significance only where they hold for every resolution
    # and every set of runs.

    ROBUST = {"Pearson": ("pearson", N), "Spearman": ("spearman", N), "Pearson, winsorised": ("winsorised", N),
              "Pearson, top 60": ("pearson", 60)}          # column: (estimator, number of coins)
    N_ROB_MST, N_ROB_PMFG = N_NULL_MST, N_NULL_PMFG

    def robustness_nulls(est, n_coins, Rx, Ex):
        if est == "pearson" and n_coins == N:
            return ens["N1", "mst"], ens["N1", "pmfg"], ens["N0 residuals", "pmfg"]
        tag = est if n_coins == N else f"{est}_top{n_coins}"
        kw = dict(louvain_runs=LOUVAIN_RUNS, workers=WORKERS, estimator=est)
        return (cn.null_ensemble(Rx, N_ROB_MST, CACHE / f"null_onefactor_mst_{tag}.csv", model="one_factor",
                                 with_pmfg=False, workers=WORKERS, estimator=est),
                cn.null_ensemble(Rx, N_ROB_PMFG, CACHE / f"null_onefactor_pmfg_{tag}.csv", model="one_factor", **kw),
                cn.null_ensemble(Ex, N_ROB_PMFG, CACHE / f"null_shuffle_resid_pmfg_{tag}.csv", model="shuffle", **kw))

    def btc_rank(G):
        return int(pd.Series(dict(G.degree())).rank(ascending=False, method="min")["BTC"])

    rows, base, graphs_rob = {}, None, {}
    for label, (est, n_coins) in ROBUST.items():
        Rx = R.iloc[:, :n_coins]                       # columns are in liquidity order
        Ex = E if n_coins == N else cn.market_residuals(Rx)
        nodes_x = list(Rx.columns)
        Cx, Crx, Cpx = cn.estimate_correlation(Rx, est), cn.estimate_correlation(Ex, est), cn.partial_correlation(Rx, est)
        Tx, Px, Prx, Ppx = cn.mst(Cx), cn.pmfg(Cx), cn.pmfg(Crx), cn.pmfg(Cpx)
        Trx, Tpx = cn.mst(Crx), cn.mst(Cpx)
        comms, Q, _ = cn.louvain(Px, runs=LOUVAIN_RUNS)
        comms_r, Qr, _ = cn.louvain(Prx, runs=LOUVAIN_RUNS)
        comms_p, _, _ = cn.louvain(Ppx, runs=LOUVAIN_RUNS)
        graphs_rob[label] = {"raw": Px, "residuals": Prx, "partial correlations": Ppx}
        part, part_r, part_p = (cn.membership(c, nodes_x) for c in (comms, comms_r, comms_p))
        nm, nul, _ = cn.nmi_permutation_test(part, sectors, n=N_PERM)
        nm_r, nul_r, _ = cn.nmi_permutation_test(part_r, sectors, n=N_PERM)
        nm_p, nul_p, _ = cn.nmi_permutation_test(part_p, sectors, n=N_PERM)
        if base is None:
            base = {"T": Tx, "P": Px, "part": part}
        n1m, n1p, n0r = robustness_nulls(est, n_coins, Rx, Ex)
        deg_rank = cn.centralities(Tx)["degree"].rank(ascending=False, method="min")
        pmfg_rank = cn.centralities(Px).rank(ascending=False, method="min")
        lam_x, lam_rx = (np.linalg.eigvalsh(M.to_numpy())[::-1] for M in (Cx, Crx))
        row = {"mean rho": cn.mean_correlation(Cx), "MST hub": cn.hub_label(Tx), "PMFG hub": cn.hub_label(Px),
               "BTC MST degree rank": int(deg_rank["BTC"]), "BTC PMFG degree rank": int(pmfg_rank.loc["BTC", "degree"]),
               "market removed: BTC MST degree rank": btc_rank(Trx),
               "market removed: BTC PMFG degree rank": btc_rank(Prx),
               "partial correlations: BTC MST degree rank": btc_rank(Tpx),
               "partial correlations: BTC PMFG degree rank": btc_rank(Ppx),
               "ETH worst PMFG rank (five measures)": int(pmfg_rank.loc["ETH"].max()),
               "MST edges shared with Pearson": cn.edge_overlap(Tx, base["T"]),
               "PMFG edges shared with Pearson": cn.edge_overlap(Px, base["P"]),
               "partition NMI with Pearson": cn.nmi(part, base["part"].loc[part.index]),
               "lambda_2": lam_x[1], "lambda_2: N1 mean": n1m["lambda_2"].mean(),
               "lambda_2: N1 largest": n1m["lambda_2"].max(),
               "eigenvalues beyond lambda_1 above every N1 lambda_2": int((lam_x[1:] > n1m["lambda_2"].max()).sum()),
               "market removed: eigenvalues above every shuffled lambda_1": int((lam_rx > n0r["lambda_1"].max()).sum())}
        for stat, obs, null, col in [("MST tree length", cn.tree_length(Tx), n1m, "tree_length"),
                                     ("MST largest degree", cn.hub(Tx)[1], n1m, "mst_max_degree"),
                                     ("PMFG largest degree", cn.hub(Px)[1], n1p, "pmfg_max_degree"),
                                     ("PMFG average clustering", cn.clustering(Px), n1p, "pmfg_clustering"),
                                     ("PMFG modularity Q", Q, n1p, "Q")]:
            t = cn.compare_to_null(obs, null[col], N1_SIDE[col])
            row.update({stat: obs, f"{stat}: N1 mean": t["null_mean"], f"{stat}: N1 z": t["z"], f"{stat}: N1 p": t["p"]})
        t = cn.compare_to_null(Qr, n0r["Q"], "greater")
        row.update({"market removed: Q": Qr, "market removed: Q N0 mean": t["null_mean"],
                    "market removed: Q N0 z": t["z"], "market removed: Q N0 p": t["p"],
                    "AMI with sectors": cn.chance_corrected(nm, nul),
                    "market removed: AMI with sectors": cn.chance_corrected(nm_r, nul_r),
                    "partial correlations: AMI with sectors": cn.chance_corrected(nm_p, nul_p)})
        for gname, G in [("MST", Tx), ("PMFG", Px), ("PMFG market removed", Prx), ("PMFG partial correlations", Ppx)]:
            O, E_sec, r, p, _ = cn.homophily_test(G, sectors, n=N_PERM)
            row.update({f"homophily {gname}: O": O, f"homophily {gname}: E": E_sec, f"homophily {gname}: r": r,
                        f"homophily {gname}: p": p})
        rows[label] = row
    robust = pd.DataFrame(rows)
    robust.to_csv(TAB / "estimator_robustness.csv")
    pd.set_option("display.max_rows", 80)
    show(robust)

    # Louvain resolution and seeds: AMI with the sectors for resolutions 0.8, 1 and 1.2 and for LOUVAIN_SEEDS
    # sets of Louvain runs (resolution 1 and the first set are used everywhere else)
    GAMMAS = [0.8, 1.0, 1.2]
    SEED_SETS = [cn.SEED + 100 * k for k in range(LOUVAIN_SEEDS)]
    agreement_of = {}                                  # the relabelling test is run once per partition

    def agreement(G, gamma, seed):
        """(AMI, p) of the Louvain communities of G with the sectors, for one set of Louvain runs"""
        comms, _, _ = cn.louvain(G, runs=LOUVAIN_RUNS, resolution=gamma, seed=seed)
        part = cn.membership(comms, list(G))
        key = (tuple(part.index), tuple(part))
        if key not in agreement_of:
            nm, nul, p = cn.nmi_permutation_test(part, sectors, n=N_PERM)
            agreement_of[key] = (cn.chance_corrected(nm, nul), p)
        return agreement_of[key]

    graphs_res = {(lab, var): G for lab, d in graphs_rob.items() for var, G in d.items()
                  if not (lab in ("Pearson", "Pearson, top 60") and var == "partial correlations")}   # = residuals for Pearson
    P_2025 = {lab: cn.pmfg(cn.estimate_correlation(R.loc["2025"], est))
              for lab, (est, n_coins) in ROBUST.items() if n_coins == N}                               # three estimators
    graphs_res.update({(f"2025, {lab}", "raw"): G for lab, G in P_2025.items()})
    seed_runs = {key + (gamma,): np.array([agreement(G, gamma, s) for s in SEED_SETS])   # rows: sets; columns: AMI, p
                 for gamma in GAMMAS for key, G in graphs_res.items()}
    res = {}
    for (lab, var, gamma), a in seed_runs.items():
        res[(lab, var, "AMI", gamma)] = a[:, 0].mean()
        if lab.startswith("2025"):
            res[(lab, var, "p, smallest", gamma)], res[(lab, var, "p, largest", gamma)] = a[:, 1].min(), a[:, 1].max()
    resolution = pd.Series(res).unstack(-1)
    resolution.index.names, resolution.columns.name = ["graph", "correlations", "value"], "resolution"
    resolution.to_csv(TAB / "louvain_resolution.csv")
    show(resolution)

    # --------------------------------------------------------------------------------------------
    # 8 · Year by year, and how stable the hubs are
    # --------------------------------------------------------------------------------------------
    #
    # Calendar-year windows (2021 covers July–December, 2025 January–October); with $T/N$ between
    # 2.6 and 5.2 these estimates are noisier than the full sample. The hub of an MST can change
    # with a few days of data, so the full sample and every year are resampled with a moving-block
    # bootstrap (blocks of 20 days, 200 resamples): the bootstrap table gives how often the
    # observed hub is the hub again (a tie between $m$ coins counts $1/m$ for each; where the
    # observed tree itself has tied hubs, all are listed and their shares are added) and the
    # bootstrap standard deviation of the tree length. Only MST hubs are resampled, not PMFG
    # hubs. Resampling adds estimation noise, and noisier correlations give shorter trees: the
    # bootstrap mean of $L$ lies below the estimate by 0.6 to 1.2 bootstrap standard deviations
    # (listed as the bias; the range is printed below the table). The plotted interval is
    # therefore the estimate $\pm 1.96$ bootstrap standard deviations, not a percentile interval.
    # The table also resamples the market-removed returns, and the line below it repeats the
    # full-sample hub share for blocks of 5 to 60 days.
    #
    # Agreement of each year's communities with the sectors is given as NMI, AMI and the
    # relabelling p-value for Pearson correlations, and as AMI and p-value for Spearman and
    # winsorised correlations. With so few observations per coin the yearly tests have little
    # power, and their outcome depends on the estimator.

    def sector_agreement(comms):
        nm, nul, p = cn.nmi_permutation_test(cn.membership(comms, nodes), sectors, n=N_PERM)
        return {"NMI_sectors": nm, "AMI_sectors": cn.chance_corrected(nm, nul), "NMI_p": p}

    rows, trees, cent_rows = [], {}, []
    for y in range(2021, 2026):
        label = str(y)
        Ry = R.loc[label]
        Cy = cn.correlation(Ry)
        Cy.round(4).to_csv(TAB / "yearly" / f"correlation_{label}.csv")
        Ty, Py = cn.mst(Cy), cn.pmfg(Cy)
        comms_y, Qy, _ = cn.louvain(Py, runs=LOUVAIN_RUNS)
        trees[label] = Ty
        cy = pd.concat({"MST": cn.centralities(Ty), "PMFG": cn.centralities(Py)}, axis=1)
        cy.columns = [f"{g}_{m}" for g, m in cy.columns]
        cent_rows.append(cy.rename_axis("coin").reset_index().assign(year=label))
        row = {"from": Ry.index[0].date(), "to": Ry.index[-1].date(), "days": len(Ry), "T/N": len(Ry) / N,
               "mean_rho": cn.mean_correlation(Cy), "lambda1_over_N": cn.market_mode_share(Cy),
               "tree_length": cn.tree_length(Ty), "mst_hub": cn.hub_label(Ty),
               "pmfg_hub": cn.hub_label(Py), "pmfg_clustering": cn.clustering(Py),
               "communities": len(comms_y), "Q": Qy, **sector_agreement(comms_y)}
        for lab, (est, n_coins) in ROBUST.items():       # the same test with the other two estimators
            if est != "pearson":
                Pe = P_2025[lab] if label == "2025" else cn.pmfg(cn.estimate_correlation(Ry, est))
                a = sector_agreement(cn.louvain(Pe, runs=LOUVAIN_RUNS)[0])
                row.update({f"AMI_sectors_{est}": a["AMI_sectors"], f"NMI_p_{est}": a["NMI_p"]})
        rows.append(row)
    yearly = pd.DataFrame(rows, index=list(trees))
    yearly.to_csv(TAB / "yearly_networks.csv")
    pd.concat(cent_rows).round(5).to_csv(TAB / "yearly_centrality.csv", index=False)
    show(yearly)

    rows = {}
    for label, Rx, Tx in [("full sample", R, T), ("market removed", E, T_res)] + [(y, R.loc[y], trees[y]) for y in trees]:
        b = cn.bootstrap_mst(Rx, n=N_BOOT, block=BLOCK)
        freq = cn.hub_shares(b["hubs"])          # a tie between m coins counts 1/m for each
        hs = cn.hubs(Tx)                         # more than one coin if the observed hubs tie
        L0, sd = cn.tree_length(Tx), b["tree_length"].std()
        rows[label] = {"observed hub": ", ".join(hs), "resamples with the same hub": sum(freq.get(h, 0.0) for h in hs),
                       "most frequent hubs": ", ".join(f"{k} {v:.0%}" for k, v in freq.head(3).items()),
                       "tree length L": L0, "bootstrap bias of L": b["tree_length"].mean() - L0,
                       "bootstrap sd of L": sd, "L - 1.96 sd": L0 - 1.96 * sd, "L + 1.96 sd": L0 + 1.96 * sd}
    boot = pd.DataFrame(rows).T
    boot.to_csv(TAB / "hub_bootstrap.csv")
    show(boot)
    bias_in_sd = (boot["bootstrap bias of L"] / boot["bootstrap sd of L"]).astype(float)
    print(f"bootstrap bias of L in bootstrap standard deviations: {bias_in_sd.max():.2f} to {bias_in_sd.min():.2f}")
    block_sens = pd.Series({blk: cn.hub_shares(cn.bootstrap_mst(R, n=N_BOOT, block=blk)["hubs"]).get(hub_T, 0.0)
                            for blk in (5, 10, 20, 40, 60)}, name=f"full sample: resamples with hub {hub_T}")
    print("block length (days) ->", ", ".join(f"{k}: {v:.0%}" for k, v in block_sens.items()))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6))
    for ax, (label, Ty) in zip(axes.flat, trees.items()):
        pos = nx.kamada_kawai_layout(Ty)
        big = [n for n, _ in sorted(Ty.degree(), key=lambda x: -x[1])[:4]]
        npl.draw_network(ax, Ty, pos, sectors, sizes=npl.degree_sizes(Ty, smax=200),
                         labels=list(dict.fromkeys(big + ["BTC", "ETH"])), label_size=7,
                         edge_color=npl.MUTED, edge_width=0.7)
        period = {"2021": "Jul–Dec 2021", "2025": "Jan–Oct 2025"}.get(label, label)
        ax.set_title(f"{period}: L = {yearly.loc[label, 'tree_length']:.3f}, hub {yearly.loc[label, 'mst_hub']} "
                     f"(same hub in {boot.loc[label, 'resamples with the same hub']:.0%} of resamples)", fontsize=9.5)
    fig.legend(handles=npl.sector_handles(), loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0))
    ax = axes.flat[5]
    yrs = list(trees)
    L, lo_, hi_ = (boot.loc[yrs, c].astype(float).to_numpy() for c in ["tree length L", "L - 1.96 sd", "L + 1.96 sd"])
    ax.errorbar(yrs, L, yerr=[L - lo_, hi_ - L], fmt="o-", ms=6, lw=2, capsize=4, color=npl.SECTOR_COLORS["L1"])
    for x, v in zip(yrs, L):
        ax.annotate(f"{v:.3f}", (x, v), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=8)
    ax.set_xlim(-0.3, 4.6)
    ax.grid(True, axis="y")
    ax.set_ylabel("normalised tree length L")
    ax.set_title("MST tree length by calendar year (± 1.96 block-bootstrap sd)", fontsize=9.5)
    fig.suptitle("MST by calendar year (labels: four largest hubs, plus BTC and ETH)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig9_yearly_mst.png")
    plt.close(fig)

    # --------------------------------------------------------------------------------------------
    # 9 · Key numbers
    # --------------------------------------------------------------------------------------------

    key = pd.Series({
        "assets / daily returns": f"{N} / {T_days}",
        "mean correlation": f"{rho.mean():.3f}",
        "lambda_1 / N": f"{cn.market_mode_share(C):.3f}",
        "MST tree length (N0 / N1 mean)": f"{cn.tree_length(T):.3f} ({tests.loc['MST normalised tree length', 'N0 mean']:.3f} / {tests.loc['MST normalised tree length', 'N1 mean']:.3f})",
        "eigenvalues above every simulated value: raw beyond the market mode (N1) / market removed (N0)": f"{n_above['raw']} / {n_above['market removed']}",
        "MST hub, degree (N0 / N1 mean largest degree)": f"{hub_T}, {k_T} ({tests.loc['MST largest degree', 'N0 mean']:.1f} / {tests.loc['MST largest degree', 'N1 mean']:.1f})",
        "MST hub: block-bootstrap resamples with the same hub": f"{boot.loc['full sample', 'resamples with the same hub']:.0%}",
        "PMFG hub, degree (N0 / N1 mean largest degree)": f"{hub_P}, {k_P} ({tests.loc['PMFG largest degree', 'N0 mean']:.1f} / {tests.loc['PMFG largest degree', 'N1 mean']:.1f})",
        "PMFG clustering (N0 / N1 mean)": f"{cn.clustering(P):.3f} ({tests.loc['PMFG average clustering', 'N0 mean']:.3f} / {tests.loc['PMFG average clustering', 'N1 mean']:.3f})",
        "Q raw (N0 / N1 mean)": f"{Q_raw:.3f} ({tests.loc['PMFG modularity Q', 'N0 mean']:.3f} / {tests.loc['PMFG modularity Q', 'N1 mean']:.3f})",
        "Q market removed (N0 mean)": f"{Q_res:.3f} ({comm_summary.loc['Q N0 mean', 'market mode removed']:.3f})",
        "NMI / AMI with sectors, raw": f"{comm_summary.loc['NMI with sectors', 'raw correlations']:.3f} / {ami_raw:.3f}",
        "NMI / AMI with sectors, market removed": f"{comm_summary.loc['NMI with sectors', 'market mode removed']:.3f} / {ami_res:.3f}",
        "within-sector links MST / PMFG / PMFG market removed (expected)": " / ".join(f"{o:.0%} ({e:.0%})" for o, e in zip(homo["within-sector links O"], homo["expected E"])),
        "sector assortativity r, MST / PMFG / PMFG market removed": " / ".join(f"{x:.3f}" for x in homo["sector assortativity r"]),
        "excess of r over relabelling, MST / PMFG (N1 mean)": f"{homo.loc['MST', 'excess of r over relabelling']:.3f} / {homo.loc['PMFG', 'excess of r over relabelling']:.3f} ({homo.loc['MST', 'excess under N1 (mean)']:.3f} / {homo.loc['PMFG', 'excess under N1 (mean)']:.3f})",
        "Spearman(PMFG eigenvector, mean rho)": f"{sp['PMFG_eigenvector']:.3f}",
    }, name="value")
    key.to_csv(TAB / "key_numbers.csv")
    show(key.to_frame())


if __name__ == "__main__":
    main()
