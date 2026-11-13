"""Software tests on synthetic fixtures; no tournament scores are produced."""
import numpy as np
import pandas as pd
import pytest

from research.quant.phase84.agents.cot_cross_asset.candidates import build_cot_candidates, build_cross_asset_candidates


def cot_frame(n=64):
    i = np.arange(n)
    return pd.DataFrame({
        "commodity": "GOLD", "market_name": "GOLD - TEST",
        "report_date": pd.date_range("2020-01-07", periods=n, freq="7D"),
        "open_interest": 1000 + i * 10,
        "comm_long": 300 + 2*i, "comm_short": 200 + i,
        "net_speculative_position": 100 + np.sin(i/4)*40,
        "noncomm_long": 500 + 2*i + 20*np.sin(i/3), "noncomm_short": 400 + i,
        "noncomm_spread": 20 + i, "nonreportable_long": 40 + i,
        "nonreportable_short": 30 + i, "source": "synthetic",
    })


def test_cot_four_report_change_and_acceleration_use_prior_reports():
    x = cot_frame(16)
    out = build_cot_candidates(x)
    assert out.cot_noncommercial_net_share_change_4reports.iloc[:4].isna().all()
    assert out.cot_noncommercial_share_acceleration_4reports.iloc[:8].isna().all()
    share = (x.noncomm_long-x.noncomm_short)/x.open_interest
    np.testing.assert_allclose(out.cot_noncommercial_net_share_change_4reports.iloc[4], share.iloc[4]-share.iloc[0])
    np.testing.assert_allclose(out.cot_noncommercial_share_acceleration_4reports.iloc[8], (share.iloc[8]-share.iloc[4])-(share.iloc[4]-share.iloc[0]))


def test_cot_robust_score_uses_prior_52_and_never_changes_past():
    x = cot_frame(58)
    out = build_cot_candidates(x)
    assert out.cot_noncommercial_share_robust_z_prior52.iloc[:52].isna().all()
    baseline=(x.noncomm_long-x.noncomm_short)/x.open_interest
    med=baseline.iloc[:52].median(); mad=np.median(np.abs(baseline.iloc[:52]-med))
    np.testing.assert_allclose(out.cot_noncommercial_share_robust_z_prior52.iloc[52],(baseline.iloc[52]-med)/(1.4826*mad))
    x.loc[52,"noncomm_long"] += 1000
    changed=build_cot_candidates(x)
    np.testing.assert_allclose(out.cot_noncommercial_share_robust_z_prior52.iloc[:52],changed.cot_noncommercial_share_robust_z_prior52.iloc[:52],equal_nan=True)


def test_cot_rejects_duplicate_keys():
    x=cot_frame(4); x.loc[3,"report_date"]=x.loc[2,"report_date"]
    with pytest.raises(ValueError,match="duplicate COT"):
        build_cot_candidates(x)


def test_cross_asset_exact_date_return_and_rolling_windows():
    n=70; dates=pd.date_range("2021-01-01",periods=n)
    gr=np.sin(np.arange(n)/4)/100; sr=gr*.7+np.cos(np.arange(n)/5)/500
    g=1800*np.exp(np.cumsum(gr)); s=24*np.exp(np.cumsum(sr)); rows=[]
    for i,d in enumerate(dates):
        rows.extend([{"symbol":"XAUUSD","trade_date":d,"close":g[i],"price_status":"observed"},{"symbol":"XAGUSD","trade_date":d,"close":s[i],"price_status":"observed"}])
    out=build_cross_asset_candidates(pd.DataFrame(rows))
    assert out.xau_xag_return_correlation_20.notna().sum()==n-20
    assert out.xau_xag_return_correlation_60.notna().sum()==n-60
    expected=np.log(g[1]/g[0])-np.log(s[1]/s[0])
    np.testing.assert_allclose(out.xau_minus_xag_log_return.iloc[1],expected)


def test_cross_asset_rejects_duplicate_and_nonpositive_observed_prices():
    x=pd.DataFrame([{"symbol":"XAUUSD","trade_date":"2022-01-01","close":1800,"price_status":"observed"},{"symbol":"XAUUSD","trade_date":"2022-01-01","close":1801,"price_status":"observed"},{"symbol":"XAGUSD","trade_date":"2022-01-01","close":20,"price_status":"observed"}])
    with pytest.raises(ValueError,match="duplicate symbol"):
        build_cross_asset_candidates(x)
    x=x.drop(index=1); x.loc[0,"close"]=-1
    with pytest.raises(ValueError,match="positive"):
        build_cross_asset_candidates(x)
