# Crypto correlation networks: final project code

Network Science HS26 (UZH). Correlation-filtered networks (MST, PMFG) of 70 Binance spot assets, daily log-returns 2021-07-01 to 2025-10-31.

| Path | Content |
|---|---|
| `scripts/fetch_binance_daily.py` | downloads and cleans the Binance data (step 1) |
| `data/` | raw and processed data and the sector labels; see `data/README.md` |
| `src/cryptonet.py` | shared network code: correlation (Pearson, Spearman, winsorised; partial given the market), distance, MST, PMFG, centrality, null models (N0 time shuffle, N1 one-factor), Louvain, NMI/AMI, homophily, block bootstrap |
| `src/netplot.py` | shared plotting: one colour and marker per sector in every figure |
| `scripts/rq1_static_structure.py` | RQ1 (steps 2 and 3): static structure, centrality, null models, communities, homophily, robustness; writes `results/rq1/`; the headline numbers are in `results/rq1/tables/key_numbers.csv` |
| `tests/test_cryptonet.py` | unit tests of `src/cryptonet.py`: small examples with known answers and checks against networkx |
| `results/rq1/` | RQ1 figures, tables, GraphML files and the cached null ensembles |

## Run

Use Python 3.10 to 3.13: the pinned versions of numpy and scipy have no wheels for Python 3.14. (On Python 3.14 with the newest releases of the libraries on 2026-11-28, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, networkx 3.7 and matplotlib 3.11.2, the tests pass and the script gives the same tables; that combination is not pinned.)

```
pip install -r requirements.txt
python tests/test_cryptonet.py                 # unit tests, a few seconds
python scripts/fetch_binance_daily.py all      # optional: the data is already in data/
python scripts/rq1_static_structure.py         # RQ1: writes results/rq1/
```

The RQ1 script runs in two to three minutes with `results/rq1/cache/` and can be started from any directory. Delete that folder to recompute the null ensembles (about an hour and a half on one core, or set `WORKERS` at the top of the script). A cached ensemble is reused only if its settings and a fingerprint of the data match (`<cache>.meta.json`); otherwise it is recomputed automatically.
