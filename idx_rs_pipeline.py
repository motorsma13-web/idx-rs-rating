import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

BENCHMARK = "^JKSE"  # IHSG
PERCENTILES = [98, 89, 69, 49, 29, 9, 1]
BATCH_SIZE = 100


def fetch_all_idx_tickers() -> list[str]:
    """Mengambil seluruh daftar saham aktif di BEI (IDX) dari TradingView Scanner."""
    url = "https://scanner.tradingview.com/indonesia/scan"
    payload = {
        "filter": [
            {"left": "exchange", "operation": "equal", "right": "IDX"},
            {"left": "type", "operation": "equal", "right": "stock"},
        ],
        "options": {"lang": "en"},
        "markets": ["indonesia"],
        "columns": ["name"],
        "sort": {"sortBy": "name", "sortOrder": "asc"},
        "range": [0, 2000],
    }
    headers = {"User-Agent": "Mozilla/5.0"}

    resp = requests.post(url, json=payload, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    tickers = []
    for row in data.get("data", []):
        # Format asli "IDX:BBCA", kita ambil "BBCA" saja (4 huruf saham reguler)
        symbol = row["s"].split(":")[-1].strip()
        if len(symbol) == 4 and symbol.isalpha():
            tickers.append(f"{symbol}.JK")

    unique_tickers = sorted(set(tickers))
    print(f"Berhasil mengambil {len(unique_tickers)} saham aktif IDX.")
    return unique_tickers


def calc_weighted_perf(close_series: pd.Series) -> float:
    """Menghitung skor performa kuartalan tertimbang (63, 126, 189, 252 hari bursa)."""
    s = close_series.dropna()
    length = len(s)
    if length < 64:
        return np.nan

    n63 = min(63, length - 1)
    n126 = min(126, length - 1)
    n189 = min(189, length - 1)
    n252 = min(252, length - 1)

    p63 = s.iloc[-1] / s.iloc[-1 - n63]
    p126 = s.iloc[-1] / s.iloc[-1 - n126]
    p189 = s.iloc[-1] / s.iloc[-1 - n189]
    p252 = s.iloc[-1] / s.iloc[-1 - n252]

    return float(0.4 * p63 + 0.2 * p126 + 0.2 * p189 + 0.2 * p252)


def download_close_prices(tickers: list[str]) -> pd.DataFrame:
    """Mengunduh data penutupan harian secara bertahap agar stabil."""
    all_closes = []

    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i : i + BATCH_SIZE]
        print(f"Mengunduh batch {i // BATCH_SIZE + 1} ({len(batch)} saham)...")
        try:
            df = yf.download(
                tickers=batch,
                period="18mo",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if df.empty:
                continue

            if isinstance(df.columns, pd.MultiIndex):
                close_df = df["Close"]
            else:
                close_df = df[["Close"]].rename(columns={"Close": batch[0]})

            all_closes.append(close_df)
        except Exception as e:
            print(f"Peringatan pada batch {i // BATCH_SIZE + 1}: {e}")

        time.sleep(2)  # Jeda singkat agar tidak terkena limit Yahoo Finance

    if not all_closes:
        raise RuntimeError("Gagal mengunduh data saham dari Yahoo Finance.")

    combined = pd.concat(all_closes, axis=1)
    # Hapus kolom duplikat jika ada
    combined = combined.loc[:, ~combined.columns.duplicated()]
    return combined.dropna(how="all").ffill()


def run_idx_rs(out_path: str = "output/idx_rs_levels.json") -> dict:
    idx_tickers = fetch_all_idx_tickers()

    # Unduh data IHSG terlebih dahulu
    bench_df = yf.download(
        tickers=BENCHMARK,
        period="18mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if bench_df.empty:
        raise RuntimeError("Data benchmark IHSG (^JKSE) tidak ditemukan.")

    bench_close = bench_df["Close"]
    if isinstance(bench_close, pd.DataFrame):
        bench_close = bench_close.iloc[:, 0]

    bench_score = calc_weighted_perf(bench_close)
    if not np.isfinite(bench_score) or bench_score <= 0:
        raise RuntimeError("Skor benchmark IHSG tidak valid.")

    # Unduh seluruh saham IDX secara bertahap
    close_df = download_close_prices(idx_tickers)

    scores = {}
    for col in close_df.columns:
        s = close_df[col].dropna()
        # Minimal punya riwayat 126 hari bursa (~6 bulan) agar distribusi valid
        if len(s) < 126:
            continue

        stock_perf = calc_weighted_perf(s)
        if np.isfinite(stock_perf) and stock_perf > 0:
            rs_score = (stock_perf / bench_score) * 100.0
            if np.isfinite(rs_score) and rs_score > 0:
                scores[col.replace(".JK", "")] = round(rs_score, 4)

    if len(scores) < 10:
        raise RuntimeError("Jumlah saham valid terlalu sedikit untuk menghitung persentil.")

    values = np.array(list(scores.values()), dtype=float)
    thresholds = [round(float(np.percentile(values, p)), 2) for p in PERCENTILES]

    payload = {
        "benchmark": "IDX:COMPOSITE",
        "total_stocks_ranked": len(scores),
        "percentiles": PERCENTILES,
        "thresholds_98_to_1": thresholds,
        "scores": dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)),
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Selesai! Total saham terhitung: {len(scores)}")
    print("7 Thresholds (P98 -> P1):", thresholds)
    return payload


if __name__ == "__main__":
    run_idx_rs()
