# Binance spot daily data

Step 1 of the project plan (data collection and cleaning), produced by `scripts/fetch_binance_daily.py`.

To rebuild, run from the `final_project` folder: `python scripts/fetch_binance_daily.py all` (needs only requests, pandas and numpy; the download resumes where it stopped and takes about a minute).
To change the number of assets: `python scripts/fetch_binance_daily.py build --top-n <N>` (default 70).

## Decisions

- $N = 70$ assets: all analyses use `processed/close_top70.csv` and `processed/logret_top70.csv`.
- Assets that moved to a new ticker (MATIC→POL, FTM→S, etc.) are dropped; old and new pairs are not stitched together.
- OM's crash on 2025-04-13 was a real market move and stays in the sample.
- Coins are selected by their full-sample (ex-post) turnover rank, not by an ex-ante rank (decided 2026-11-28); the resulting look-ahead bias is discussed in the last section.

## Definitions

- Source: the public Binance REST API (`/api/v3/klines`), USDT-quoted spot pairs; daily candles run from 00:00 to 24:00 UTC.
- Return window: 2021-07-01 to 2025-10-31, 1584 days. The price tables also keep 2021-06-30 as the base price of the first return.
- Daily log-return: $r_{i,t} = \ln P_{i,t} - \ln P_{i,t-1}$, where $P_{i,t}$ is the daily close (UTC).
- Rank: median daily turnover (in USDT) over the window, highest first. The columns of every panel follow this rank, so the top $N$ coins are the first $N$ columns.

## Filters (782 USDT pairs → 149 eligible)

| Rule | Excluded |
|---|---|
| Not yet trading on 2021-06-30 (listed later) | 315 |
| No data in the window: 146 listed after 2025-10-31 (e.g. tokenised stocks), 13 delisted before June 2021 | 159 |
| Stopped trading before 2025-10-31: delisted, or moved to a new ticker (MATIC→POL, FTM→S, EOS→A, MKR→SKY, etc.) | 75 |
| Leveraged tokens (BTCUP, ETHBULL, etc.) | 50 |
| Stablecoins and fiat (USDC, TUSD, FDUSD, EUR, etc.) | 24 |
| Pegged or wrapped tokens (WBTC, BETH, PAXG, etc.) | 6 |
| Halted for more than 3 consecutive days (FTT, CVC, STRAX) | 3 |
| LUNAUSDT dropped by hand (ticker reuse: after the May 2022 crash the old LUNA became LUNC, and LUNAUSDT now trades Terra 2.0) | 1 |

A pair counts as halted on a day without a candle or with zero trades. The reason for every excluded pair is in `processed/exclusions.csv`; for ticker moves the `detail` column names the successor pair. The script's `MIGRATIONS` lists 14 old pairs: BTT→BTTC, KEEP→T, NU→T, GXS→REI, EPS→EPX, MFT→HIFI, COCOS→COMBO, TOMO→VIC, OCEAN→FET, MATIC→POL, KLAY→KAIA, FTM→S, EOS→A, MKR→SKY.

### Price breaks

Pairs that pass the rules above are also checked for a continuous price. If $\lvert r\rvert > \ln 20$ on any day in the window (the price rises or falls twentyfold within a day), the series counts as broken (a redenomination or a different coin) and the whole pair is dropped. No pair triggered this rule, so the table has no row for it.

Pairs with a single-day $\lvert r\rvert > \ln 3$ are flagged in the `review_jump` column of `universe.csv` for a manual check. In the top 70 this is only OM (2025-04-13, a real crash).

Note that a tenfold redenomination ($\ln 10 \approx 2.3$) stays below the threshold: it is flagged, not dropped automatically.

### Re-skinned pairs

The project plan asks to drop pairs affected by splits, reverse splits or re-skinning (a ticker that comes to stand for a different coin, or a coin that moves to a new ticker). The script treats three cases as such:

- Redenomination: handled by the price-break rule.
- Move to a new ticker (e.g. MATIC→POL): the old pair stops trading before 2025-10-31 and is dropped by the third rule of the table; old and new pairs are not stitched together.
- Ticker reuse: dropped by hand; only LUNAUSDT.

Coins that were renamed, merged or repositioned but kept their ticker and a continuous price do not count as re-skinned and stay in the sample. Three of them are in the top 70: FET (ASI token merger in 2024), SXP (Swipe renamed Solar) and OM (MANTRA, repositioned as an RWA chain in 2024). This is what the script does now; the group has not formally confirmed it.

## Files

| File | Content |
|---|---|
| `processed/close_top70.csv` | Closing prices, 1585 days × 70 coins; the columns are tickers (BTC, ETH, …) |
| `processed/logret_top70.csv` | Daily log-returns, 1584 days × 70 coins |
| `processed/close_all_eligible.csv`, `processed/logret_all_eligible.csv` | All 149 eligible coins in the same rank order, kept for robustness checks |
| `processed/universe.csv` | The 149 eligible coins: rank, median and mean turnover, median turnover over the first 240 days, annualised volatility, largest daily return and its date, trading status at the snapshot |
| `processed/exclusions.csv` | The 633 excluded pairs and the reason for each |
| `processed/build_summary.json` | Parameters and counts |
| `sector_labels.csv` | Sector labels of the 70 coins (see the next section) |
| `raw/klines_1d/` | Raw daily candles of the 227 pairs that traded at the start of the window (OHLC, volume, turnover, number of trades, taker buy volume) |
| `raw/exchange_info_usdt.csv`, `raw/fetch_manifest.csv` | Snapshot of the pair list (2026-11-19) and the download log |

## Sector labels (`sector_labels.csv`)

Each of the 70 coins has one sector, set by the main use of the project before any network was built:

| Sector | Coins | Includes |
|---|---|---|
| L1 (smart-contract platforms) | 26 | Native tokens of general-purpose smart-contract chains, incl. BNB, STX, INJ |
| DeFi | 13 | DEXs, lending, derivatives, yield aggregators, stablecoin protocols |
| Infrastructure | 12 | Oracles, storage, indexing, node services, AI, IoT/DePIN, wallets |
| Payments (payments and store of value) | 10 | BTC, LTC, BCH, XRP, XLM and privacy coins |
| Consumer (gaming, metaverse, social) | 7 | SAND, MANA, AXS, ENJ, CHZ, SUPER, MASK |
| Meme | 2 | DOGE, SHIB |

Debatable assignments are noted in the `note` column (e.g. INJ could also count as DeFi; IOTA, IOTX and THETA run their own chains). The RQ1 results already use these labels; any later change should be limited to cases with a clear reason and stated in the report.

## Checks

- The top 70 have no missing values and no halted days, and the dates are continuous.
- The pair list was checked against Binance's public data repository (data.binance.vision): no USDT pair still trading in October 2025 is missing.
- Spot checks of prices: BTC closed at 67,526 on 2021-11-08, 15,923 on 2022-11-09 and 109,608 on 2025-10-31.
- The lowest equal-weight mean log-returns of the 70 coins fall on 2025-10-10 (−0.28), 2022-05-11 (−0.27, LUNA) and 2022-11-09 (−0.21, FTX), matching known market shocks.
- The largest daily moves are real market moves, e.g. OM fell 84% on 2025-04-13 (log-return −1.83); no price break comes from a redenomination.