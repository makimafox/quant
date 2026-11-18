"""Build the market-feature review report (index.html + summary.json).

Evidence uses ``quant.features.market.build_market_features`` on raw provider
files with Gold dates re-labelled to the session close (bar open + 6h, Mon-Fri),
because the current TradingView ingest labels Gold by the session open.
Coverage is also reported on ``cleaned_market_prices.csv`` as ingested.

Run from the repository root::

    PYTHONPATH=src uv run python reports/figures/2026-11-17_market_feature_review/build_report.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
from scipy import stats

from quant.features.market import build_market_features

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RAW = ROOT / "src/quant/data/raw"
CLEANED = ROOT / "src/quant/data/cleaned/cleaned_market_prices.csv"
START = "2008-01-01"
FEATURES = ["dxy_return_1d", "gold_dxy_return_spread", "vix_zscore_252d", "vix_ratio_20d"]


def raw_long() -> pd.DataFrame:
    frames = []
    for symbol, name in (("XAUUSD", "XAUUSD_raw.csv"), ("DX-Y.NYB", "DX-Y_NYB_raw.csv"),
                         ("^VIX", "VIX_raw.csv"), ("^GSPC", "GSPC_raw.csv")):
        d = pd.read_csv(RAW / name)
        if symbol == "XAUUSD":
            # OANDA daily bar opens 21:00/22:00 UTC the evening before its session.
            date = pd.to_datetime(d["timestamp_utc"], utc=True) + pd.Timedelta(hours=6)
            d["trade_date"] = date.dt.tz_localize(None).dt.normalize()
        else:
            d["trade_date"] = pd.to_datetime(d["date"])
        d = d.drop_duplicates("trade_date", keep="last")
        frames.append(pd.DataFrame({"trade_date": d["trade_date"], "symbol": symbol, "close": d["close"]}))
    return pd.concat(frames, ignore_index=True)


def ic_stats(f: pd.Series, y: pd.Series) -> dict:
    x = pd.DataFrame({"f": f, "y": y}).dropna()
    yearly = x.groupby(x.index.year).apply(lambda z: stats.spearmanr(z.f, z.y)[0]).dropna()
    n3 = len(x) // 3
    thirds = [stats.spearmanr(x.f.iloc[i * n3:(i + 1) * n3], x.y.iloc[i * n3:(i + 1) * n3])[0] for i in range(3)]
    return {
        "n": int(len(x)),
        "ic": round(float(stats.spearmanr(x.f, x.y)[0]), 4),
        "thirds": [round(float(v), 3) for v in thirds],
        "t_year": round(float(yearly.mean() / (yearly.std() / np.sqrt(len(yearly)))), 2),
        "same_sign_years": round(float((np.sign(yearly) == np.sign(yearly.mean())).mean()), 2),
        "by_year": {str(k): round(float(v), 3) for k, v in yearly.items()},
    }


def analyse() -> dict:
    long = raw_long()
    gold = long[long.symbol == "XAUUSD"].set_index("trade_date")["close"].sort_index()
    assert gold.index.dayofweek.max() <= 4, "Gold dates must be Mon-Fri after the fix"
    feats = build_market_features(long)
    feats.index = pd.to_datetime(feats.pop("trade_date"))
    y = np.log(gold.shift(-1) / gold).reindex(feats.index)  # next-day gold log return
    feats, y = feats[feats.index >= START], y[y.index >= START]
    res = {
        "sample": [str(feats.index.min().date()), str(feats.index.max().date()), int(len(feats))],
        "ic_return": {f: ic_stats(feats[f], y) for f in FEATURES},
        "ic_abs_return": {f: ic_stats(feats[f], y.abs()) for f in ("vix_zscore_252d", "vix_ratio_20d")},
        "corr_dxy_vs_spread": round(float(feats.dxy_return_1d.corr(feats.gold_dxy_return_spread)), 3),
    }
    q = pd.DataFrame({"z": feats.vix_zscore_252d, "a": y.abs()}).dropna()
    q["bin"] = pd.qcut(q.z, 5, labels=["Q1 ต่ำสุด", "Q2", "Q3", "Q4", "Q5 สูงสุด"])
    res["vix_z_quintile_abs_ret_pct"] = {str(k): round(float(v * 100), 3) for k, v in q.groupby("bin", observed=True).a.mean().items()}

    cleaned = pd.read_csv(CLEANED)
    cf = build_market_features(cleaned)
    gd = pd.to_datetime(cleaned.loc[cleaned.symbol == "XAUUSD", "trade_date"])
    res["cleaned_coverage"] = {
        "gold_rows": int(len(cf)),
        "non_null": {f: int(cf[f].notna().sum()) for f in FEATURES},
        "gold_dates_by_weekday": {str(k): int(v) for k, v in gd.dt.day_name().value_counts().items()},
        "range": [str(cf.trade_date.min()), str(cf.trade_date.max())],
    }
    return res


def bar_svg(labels, values, width=640, height=220, pct=False) -> str:
    """Simple zero-anchored bar chart; negative bars point down."""
    pad_l, pad_b, pad_t = 46, 34, 14
    vmax = max(abs(v) for v in values) or 1
    has_neg = min(values) < 0
    plot_h = height - pad_b - pad_t
    zero = pad_t + (plot_h / 2 if has_neg else plot_h)
    scale = (plot_h / 2 if has_neg else plot_h) / vmax
    bw = (width - pad_l - 10) / len(values)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">',
             f'<line x1="{pad_l}" x2="{width - 10}" y1="{zero}" y2="{zero}" stroke="#9aa8b4"/>']
    for i, (lab, v) in enumerate(zip(labels, values)):
        x = pad_l + i * bw + bw * 0.15
        h = abs(v) * scale
        top = zero - h if v >= 0 else zero
        color = "#1666a8" if v >= 0 else "#bd4e4e"
        txt = f"{v:.3f}" + ("%" if pct else "")
        parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw * 0.7:.1f}" height="{max(h, 1):.1f}" rx="2" fill="{color}"><title>{html.escape(str(lab))}: {txt}</title></rect>')
        parts.append(f'<text x="{x + bw * 0.35:.1f}" y="{height - 12}" font-size="11" text-anchor="middle" fill="#5d6b78">{html.escape(str(lab))}</text>')
    parts.append(f'<text x="4" y="{pad_t + 10}" font-size="11" fill="#5d6b78">{vmax:.3f}</text></svg>')
    return "".join(parts)


def render(r: dict) -> str:
    ic, ica, cov = r["ic_return"], r["ic_abs_return"], r["cleaned_coverage"]
    rows = "".join(
        f"<tr><td><code>{f}</code></td><td>{ic[f]['ic']:+.3f}</td><td>{' / '.join(f'{v:+.3f}' for v in ic[f]['thirds'])}</td>"
        f"<td>{ic[f]['t_year']:+.2f}</td><td>{ic[f]['same_sign_years']:.0%}</td><td>{ic[f]['n']:,}</td></tr>"
        for f in FEATURES)
    abs_rows = "".join(
        f"<tr><td><code>{f}</code></td><td>{ica[f]['ic']:+.3f}</td><td>{' / '.join(f'{v:+.3f}' for v in ica[f]['thirds'])}</td><td>{ica[f]['t_year']:+.2f}</td></tr>"
        for f in ica)
    years = list(ic["dxy_return_1d"]["by_year"])
    dxy_chart = bar_svg([y[2:] for y in years], list(ic["dxy_return_1d"]["by_year"].values()))
    spread_chart = bar_svg([y[2:] for y in years], [ic["gold_dxy_return_spread"]["by_year"][y] for y in years])
    q = r["vix_z_quintile_abs_ret_pct"]
    q_chart = bar_svg(list(q), list(q.values()), pct=True)
    wk = cov["gold_dates_by_weekday"]
    wk_text = ", ".join(f"{d} {n:,}" for d, n in wk.items())
    nn = cov["non_null"]
    return Template((OUT / "template.html").read_text(encoding="utf-8")).substitute(
        sample_from=r["sample"][0], sample_to=r["sample"][1], n=r["sample"][2],
        rows=rows, abs_rows=abs_rows, dxy_chart=dxy_chart, spread_chart=spread_chart, q_chart=q_chart,
        corr=r["corr_dxy_vs_spread"], gold_rows=cov["gold_rows"], wk=wk_text,
        nn_dxy=nn["dxy_return_1d"], nn_spread=nn["gold_dxy_return_spread"],
        nn_vz=nn["vix_zscore_252d"], nn_vr=nn["vix_ratio_20d"],
        c_from=cov["range"][0], c_to=cov["range"][1],
        ic_dxy=ic["dxy_return_1d"]["ic"], ic_sp=ic["gold_dxy_return_spread"]["ic"],
        ic_vz_abs=ica["vix_zscore_252d"]["ic"],
    )


if __name__ == "__main__":
    result = analyse()
    (OUT / "summary.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "index.html").write_text(render(result), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("sample", "corr_dxy_vs_spread", "cleaned_coverage")}, indent=1, ensure_ascii=False))
    for f, s in result["ic_return"].items():
        print(f, s["ic"], s["thirds"], s["t_year"], s["same_sign_years"])
