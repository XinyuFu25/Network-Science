#!/usr/bin/env python3
"""
Binance spot daily data for the Network Science final project
(crypto correlation-filtered networks: periphery vs. centre portfolios).

Implements step 1 of the group proposal (data collection & cleaning):
  * Binance spot USDT pairs, daily candles (UTC), daily log-returns 2021-07-01 .. 2025-10-31
  * keep only pairs traded over the whole window: a candle on 2021-06-30 (base price of the
    first return) and a candle on 2025-10-31
  * drop stablecoins / fiat, pegged & wrapped tokens, leveraged tokens, and LUNAUSDT (ticker reuse)
  * drop pairs halted for more than 3 consecutive days (missing or zero-trade candles) and pairs
    whose price series breaks (redenomination / token swap under the same ticker); pairs migrated
    to a new ticker (e.g. MATIC -> POL) stop before the window ends and drop out automatically
  * rank the survivors by liquidity (median daily USDT turnover); panel columns are written in
    rank order, so a top-N panel is simply the first N columns

Stages
  download  exchangeInfo -> every USDT-quoted symbol -> daily klines, cached per symbol in
            data/raw/klines_1d/ (resumable: rerun and it continues where it stopped)
  build     apply the filters and write everything to data/processed/

Usage
  python fetch_binance_daily.py all                       # download + build
  python fetch_binance_daily.py download --max-seconds 150
  python fetch_binance_daily.py build --top-n 60

Needs only requests, pandas and numpy. api.binance.com is region-blocked in some countries
(e.g. the US); the client then falls back to data-api.binance.vision automatically.
"""
from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ----------------------------------------------------------------------------- settings
START = "2021-07-01"        # first daily log-return (UTC calendar day)
END = "2025-10-31"          # last daily log-return, inclusive
QUOTE = "USDT"
MAX_HALT_DAYS = 3           # longest tolerated run of missing / zero-trade days
TOP_N = 70
JUMP_EXCLUDE = np.log(20)   # |daily log-return| above this = broken price series
JUMP_REVIEW = np.log(3)     # |daily log-return| above this is flagged for a manual look
BASE_URLS = ["https://api.binance.com", "https://data-api.binance.vision"]
WORKERS = 6

# stablecoins and fiat currencies (as base asset against USDT)
STABLE_OR_FIAT = {
    "USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "UST", "USTC", "USDS", "USDSB",
    "USDSOLD", "SUSD", "USDE", "USD1", "PYUSD", "RLUSD", "XUSD", "BFUSD", "FRAX", "LUSD",
    "GUSD", "USDJ", "AEUR", "EURI", "EUR", "GBP", "AUD", "BRL", "TRY", "RUB", "UAH", "NGN",
    "ZAR", "BIDR", "IDRT", "BVND", "JPY", "PLN", "RON", "ARS", "MXN", "COP", "CZK",
}
# tokens that track another asset's price: wrapped, liquid-staking, gold-backed
PEGGED_WRAPPED = {
    "WBTC", "WETH", "BETH", "WBETH", "STETH", "WSTETH", "CBETH", "RETH", "BTCB", "BNSOL",
    "PAXG", "XAUT",
}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")   # Binance leveraged tokens: BTCUP, ETHBULL, ...
MANUAL_EXCLUDE = {
    "LUNAUSDT": "ticker reused after the May-2022 Terra collapse "
                "(old LUNA renamed LUNC, LUNAUSDT relisted for Terra 2.0)",
}
# ticker migrations / mergers confirmed in the data (old pair stops, successor trades within
# days); only used to annotate exclusions.csv
MIGRATIONS = {
    "BTTUSDT": "BTTCUSDT",     # BitTorrent redenomination, 2022-01
    "KEEPUSDT": "TUSDT",       # Keep + NuCypher -> Threshold, 2022-02
    "NUUSDT": "TUSDT",
    "GXSUSDT": "REIUSDT",      # GXChain -> REI Network, 2022-05
    "EPSUSDT": "EPXUSDT",      # Ellipsis token swap, 2022-05
    "MFTUSDT": "HIFIUSDT",     # Mainframe -> Hifi Finance, 2023-01
    "COCOSUSDT": "COMBOUSDT",  # Cocos-BCX -> COMBO, 2023-06
    "TOMOUSDT": "VICUSDT",     # TomoChain -> Viction, 2023-11
    "OCEANUSDT": "FETUSDT",    # ASI token merger, 2024-07
    "MATICUSDT": "POLUSDT",    # Polygon, 2024-09
    "KLAYUSDT": "KAIAUSDT",    # Klaytn -> Kaia, 2024-10
    "FTMUSDT": "SUSDT",        # Fantom -> Sonic, 2025-01
    "EOSUSDT": "AUSDT",        # EOS -> Vaulta, 2025-05
    "MKRUSDT": "SKYUSDT",      # Maker -> Sky, 2025-09
}

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
KLINES = RAW / "klines_1d"
PROC = ROOT / "data" / "processed"
EXINFO = RAW / "exchange_info_usdt.csv"
MANIFEST = RAW / "fetch_manifest.csv"

DAY_MS = 86_400_000
FETCH_START = (pd.Timestamp(START) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
KLINE_FIELDS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
KEEP_FIELDS = ["date", "open", "high", "low", "close", "volume", "quote_volume", "trades",
               "taker_buy_base", "taker_buy_quote"]


def utc_ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)


def ms_day(ms: int) -> str:
    return pd.Timestamp(ms, unit="ms", tz="UTC").strftime("%Y-%m-%d")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


# ----------------------------------------------------------------------------- HTTP client
class InvalidSymbol(Exception):
    pass


class Binance:
    """Minimal public REST client: retries, rate-limit back-off, region-block fallback."""

    def __init__(self, bases=BASE_URLS):
        self.bases = list(bases)
        self.lock = threading.Lock()
        self.local = threading.local()

    def _session(self) -> requests.Session:
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
        return self.local.s

    def get(self, path, params=None, retries=6):
        last = None
        for attempt in range(retries):
            for base in list(self.bases):
                try:
                    r = self._session().get(base + path, params=params, timeout=30)
                except requests.RequestException as exc:
                    last = repr(exc)
                    continue
                if r.status_code in (403, 451):            # host blocked in this region
                    last = f"{base} -> HTTP {r.status_code}"
                    with self.lock:
                        if base in self.bases and len(self.bases) > 1:
                            self.bases.remove(base)
                    continue
                if r.status_code in (418, 429):            # rate limited
                    last = f"HTTP {r.status_code}"
                    time.sleep(int(r.headers.get("Retry-After", 30)))
                    continue
                if r.status_code == 400:
                    raise InvalidSymbol(r.text[:200])
                if r.status_code != 200:
                    last = f"HTTP {r.status_code}"
                    continue
                if int(r.headers.get("X-MBX-USED-WEIGHT-1M", 0)) > 4000:
                    time.sleep(10)                         # stay well below 6000/min
                return r.json()
            time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"GET {path} {params} failed: {last}")


# ----------------------------------------------------------------------------- download
def fetch_usdt_symbols(api: Binance) -> pd.DataFrame:
    info = api.get("/api/v3/exchangeInfo")
    rows = [(s["symbol"], s["baseAsset"], s["status"])
            for s in info["symbols"] if s["quoteAsset"] == QUOTE]
    df = pd.DataFrame(rows, columns=["symbol", "base", "status"]).sort_values("symbol")
    df["snapshot_utc"] = now_utc()
    return df


def static_exclusion(symbol: str, base: str, all_bases: set) -> tuple:
    if symbol in MANUAL_EXCLUDE:
        return "manual", MANUAL_EXCLUDE[symbol]
    if base in STABLE_OR_FIAT:
        return "stablecoin_or_fiat", ""
    if base in PEGGED_WRAPPED:
        return "pegged_or_wrapped", ""
    if base in ("BULL", "BEAR") or any(
        base.endswith(suf) and len(base) - len(suf) >= 2 and base[: -len(suf)] in all_bases
        for suf in LEVERAGED_SUFFIXES
    ):
        return "leveraged_token", ""
    return None, ""


def download_symbol(api: Binance, symbol: str) -> tuple:
    """Daily candles FETCH_START..END. One request only if the pair did not trade on FETCH_START."""
    start, end = utc_ms(FETCH_START), utc_ms(END) + DAY_MS - 1
    params = {"symbol": symbol, "interval": "1d", "startTime": start, "endTime": end, "limit": 1000}
    try:
        batch = api.get("/api/v3/klines", params)
        if not batch:
            return symbol, "no_data_in_window", None, ""
        if batch[0][0] != start:
            return symbol, "not_trading_at_start", None, f"first candle {ms_day(batch[0][0])}"
        rows = list(batch)
        while len(batch) == 1000 and rows[-1][0] + DAY_MS <= end:
            batch = api.get("/api/v3/klines", {**params, "startTime": rows[-1][0] + DAY_MS})
            rows += batch
    except InvalidSymbol as exc:
        return symbol, "invalid_symbol", None, str(exc)
    except Exception as exc:                               # network trouble: retry next run
        return symbol, "error", None, repr(exc)[:200]
    df = pd.DataFrame(rows, columns=KLINE_FIELDS)
    df["date"] = df["open_time"].map(ms_day)
    return symbol, "ok", df[KEEP_FIELDS].drop_duplicates("date"), ""


def stage_download(max_seconds=None, workers=WORKERS, refresh=False) -> bool:
    KLINES.mkdir(parents=True, exist_ok=True)
    api = Binance()
    if refresh or not EXINFO.exists():
        fetch_usdt_symbols(api).to_csv(EXINFO, index=False)
    ex = pd.read_csv(EXINFO, keep_default_na=False)
    bases = set(ex["base"])
    todo = [s for s, b in zip(ex["symbol"], ex["base"]) if static_exclusion(s, b, bases)[0] is None]
    done = set(pd.read_csv(MANIFEST, keep_default_na=False)["symbol"]) if MANIFEST.exists() else set()
    todo = [s for s in todo if s not in done]
    print(f"{len(ex)} {QUOTE} pairs in exchangeInfo; {len(done)} already downloaded, {len(todo)} to go")

    t0, n_saved, n_err = time.time(), 0, 0
    queue = iter(todo)
    is_new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="", encoding="utf-8") as fh, ThreadPoolExecutor(workers) as pool:
        out = csv.writer(fh)
        if is_new:
            out.writerow(["symbol", "fetch_status", "first_date", "last_date", "n_rows", "detail", "fetched_utc"])
        running = set()

        def refill():
            while len(running) < 2 * workers:
                if max_seconds is not None and time.time() - t0 > max_seconds:
                    return
                sym = next(queue, None)
                if sym is None:
                    return
                running.add(pool.submit(download_symbol, api, sym))

        refill()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                running.discard(fut)
                sym, status, df, detail = fut.result()
                if status == "error":
                    n_err += 1
                    print(f"  {sym}: {detail}")
                    continue
                first = last = ""
                if df is not None:
                    df.to_csv(KLINES / f"{sym}.csv", index=False)
                    first, last = df["date"].iloc[0], df["date"].iloc[-1]
                out.writerow([sym, status, first, last, 0 if df is None else len(df), detail, now_utc()])
                fh.flush()
                n_saved += 1
            refill()

    left = len(todo) - n_saved
    msg = f"saved {n_saved} symbols in {time.time() - t0:.0f}s ({n_err} errors); {left} left"
    print(msg + (" -> rerun to continue" if left else " -> download complete"))
    return left == 0


# ----------------------------------------------------------------------------- build
def longest_run(flags: pd.Series) -> tuple:
    best, best_start, cur, cur_start = 0, None, 0, None
    for day, flag in flags.items():
        if flag:
            if cur == 0:
                cur_start = day
            cur += 1
            if cur > best:
                best, best_start = cur, cur_start
        else:
            cur = 0
    return best, best_start


def stage_build(top_n=TOP_N) -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    ex = pd.read_csv(EXINFO, keep_default_na=False)
    man = (pd.read_csv(MANIFEST, keep_default_na=False)
           .drop_duplicates("symbol", keep="last").set_index("symbol"))
    bases = set(ex["base"])
    days = pd.date_range(FETCH_START, END, freq="D")
    excluded, stats, closes = [], [], {}

    def drop(sym, base, reason, detail=""):
        excluded.append({"symbol": sym, "base": base, "reason": reason, "detail": detail})

    for sym, base, status in ex[["symbol", "base", "status"]].itertuples(index=False):
        reason, detail = static_exclusion(sym, base, bases)
        if reason:
            drop(sym, base, reason, detail)
            continue
        if sym not in man.index:
            raise SystemExit(f"{sym} has not been downloaded yet - run the download stage first")
        if man.at[sym, "fetch_status"] != "ok":
            drop(sym, base, man.at[sym, "fetch_status"], man.at[sym, "detail"])
            continue
        k = pd.read_csv(KLINES / f"{sym}.csv", parse_dates=["date"]).set_index("date")
        if k.index.max() < pd.Timestamp(END):
            note = f"last candle {k.index.max().date()}"
            if sym in MIGRATIONS:
                note += f"; successor {MIGRATIONS[sym]}"
            drop(sym, base, "stopped_before_end", note)
            continue
        k = k.reindex(days)
        halted = k["trades"].isna() | (k["trades"] == 0)
        run, run_start = longest_run(halted)
        if run > MAX_HALT_DAYS:
            drop(sym, base, f"halted_over_{MAX_HALT_DAYS}_days", f"{run} days from {run_start.date()}")
            continue
        close = k["close"].ffill(limit=MAX_HALT_DAYS)
        r = np.log(close).diff().loc[START:]
        jump_day = r.abs().idxmax()
        if abs(r[jump_day]) > JUMP_EXCLUDE:
            drop(sym, base, "price_discontinuity", f"log-return {r[jump_day]:+.2f} on {jump_day.date()}")
            continue
        qv = k["quote_volume"].loc[START:]
        stats.append({
            "symbol": sym, "base": base, "status_at_snapshot": status,
            "median_daily_turnover_usdt": qv.median(),
            "mean_daily_turnover_usdt": qv.mean(),
            "median_turnover_first_240d": qv.iloc[:240].median(),
            "halted_days": int(halted.sum()),
            "longest_halt": int(run),
            "ann_volatility": r.std() * np.sqrt(365),
            "max_abs_logret": abs(r[jump_day]),
            "max_abs_logret_date": jump_day.date(),
            "review_jump": bool(abs(r[jump_day]) > JUMP_REVIEW),
        })
        closes[base] = close

    uni = (pd.DataFrame(stats).sort_values("median_daily_turnover_usdt", ascending=False)
           .reset_index(drop=True))
    uni.insert(0, "rank", np.arange(1, len(uni) + 1))
    uni[f"in_top{top_n}"] = uni["rank"] <= top_n
    order = list(uni["base"])
    top = order[:top_n]
    close_all = pd.DataFrame(closes)[order].rename_axis("date")
    ret_all = np.log(close_all).diff().loc[START:]
    excl = pd.DataFrame(excluded).sort_values(["reason", "symbol"])

    fmt = "%.10g"
    uni.to_csv(PROC / "universe.csv", index=False)
    excl.to_csv(PROC / "exclusions.csv", index=False)
    close_all.to_csv(PROC / "close_all_eligible.csv", float_format=fmt)
    ret_all.to_csv(PROC / "logret_all_eligible.csv", float_format=fmt)
    close_all[top].to_csv(PROC / f"close_top{top_n}.csv", float_format=fmt)
    ret_all[top].to_csv(PROC / f"logret_top{top_n}.csv", float_format=fmt)

    summary = {
        "first_return": START, "last_return": END, "base_price_day": FETCH_START,
        "n_return_days": int(len(ret_all)), "quote": QUOTE, "max_halt_days": MAX_HALT_DAYS,
        "ranking": "median daily USDT turnover (quote volume) over the window",
        "top_n": top_n, "pairs_in_exchange_info": int(len(ex)), "eligible_pairs": int(len(uni)),
        "excluded_by_reason": {k: int(v) for k, v in excl["reason"].value_counts().items()},
        "exchange_info_snapshot_utc": ex["snapshot_utc"].iloc[0], "built_utc": now_utc(),
    }
    (PROC / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{len(ex)} pairs -> {len(uni)} eligible, {len(excl)} excluded")
    print(excl["reason"].value_counts().to_string())
    print(f"top {top_n} by median turnover: {', '.join(top)}")
    gone = uni.loc[uni["status_at_snapshot"] != "TRADING", "symbol"].tolist()
    if gone:
        print("eligible but delisted after the window:", ", ".join(gone))
    flag = uni[uni["review_jump"] & uni[f"in_top{top_n}"]]
    if len(flag):
        print("top-N assets with a |log-return| > ln 3 day (check these):")
        print(flag[["base", "max_abs_logret", "max_abs_logret_date"]].to_string(index=False))


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["download", "build", "all"])
    p.add_argument("--top-n", type=int, default=TOP_N)
    p.add_argument("--max-seconds", type=float, default=None,
                   help="stop downloading after this many seconds (rerun to resume)")
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--refresh-symbols", action="store_true", help="re-download exchangeInfo")
    a = p.parse_args()
    complete = True
    if a.stage in ("download", "all"):
        complete = stage_download(a.max_seconds, a.workers, a.refresh_symbols)
    if a.stage in ("build", "all"):
        if not complete:
            raise SystemExit("download incomplete - rerun the download stage before building")
        stage_build(a.top_n)


if __name__ == "__main__":
    main()
