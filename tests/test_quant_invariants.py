"""
Permanent Quant Invariant Contract Tests for `ea-quant-core`.

Every push / PR to `main` MUST pass all 6 invariants:
  1. Zero Look-Ahead Bias (simulate_bar_signals & simulate_stop_reentry strictly read closed bar `b - 1`).
  2. Strict Session & Weekend Lock (0 opens AND 0 closes during 23:55-01:05 rollover or Sat/Sun).
  3. Cost & Swap Monotonicity (Commission & 3x Wednesday overnight swap deduct exact USD).
  4. MT5 StopLevel Enforcement (invalid BuyStop/SellStop/BuyLimit/SellLimit & tight SL rejected).
  5. MQ5 Strict Audit (all 4 mq5_gen presets + auto StopReentry pass `strict_audit=True`).
  6. Universal Cell Guards & Anomaly Sanity Alert (`[SUSPICIOUS_RF_ANOMALY]`, `--no-deps`, custom sim/ind block).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ea_core.exec_numba as ex
import ea_core.mq5_gen as mg
import ea_core.validator as val


def _ts_ms(iso_str: str) -> int:
    return int(pd.Timestamp(iso_str, tz="UTC").value // 10**6)


# ==============================================================================
# INVARIANT 1: ZERO LOOK-AHEAD BIAS (strict b - 1 closed bar = MT5 shift=1)
# ==============================================================================
def test_invariant_1_zero_lookahead_stop_reentry():
    t0 = _ts_ms("2025-01-08 10:00:00")
    t1 = _ts_ms("2025-01-08 10:05:00")
    t2 = _ts_ms("2025-01-08 10:10:00")

    times_ms = np.array([t0, t0 + 1000, t1, t1 + 1000, t2], dtype=np.int64)
    bids = np.array([2000.0, 1995.0, 2005.0, 2003.0, 2003.0], dtype=np.float64)
    asks = bids + 0.20

    bar_open_ms = np.array([t0, t1, t2], dtype=np.int64)
    bar_first_tick = np.array([0, 2, 4], dtype=np.int64)
    bar_sig = np.array([1, 0, 0], dtype=np.int8)
    bar_sl_orig = np.array([2.0, 2.0, 2.0], dtype=np.float64)

    res = ex.simulate_stop_reentry(
        times_ms=times_ms, bids=bids, asks=asks,
        bar_open_ms=bar_open_ms, bar_first_tick=bar_first_tick,
        bar_sig=bar_sig, bar_sl_orig=bar_sl_orig,
        tp_rr=3.5, sl_tight_usd=1.0, reentry_dist=1.0, reentry_delay_ms=1000,
        commission_usd=0.0, record_sl_trades=True, max_records=100,
    )
    open_ms_arr = res[9]
    assert len(open_ms_arr) == 1
    assert open_ms_arr[0] == t1, f"LOOK-AHEAD! Opened at {open_ms_arr[0]} instead of bar 1 open {t1}"


def test_invariant_1_zero_lookahead_bar_signals():
    # 35 warmup bars (Wed 2025-01-08 02:00..04:55), signal ONLY on bar 32 -> MUST open on bar 33!
    base = _ts_ms("2025-01-08 02:00:00")
    n_bars = 36
    bar_open_ms = np.array([base + i * 300_000 for i in range(n_bars)], dtype=np.int64)
    times_ms = bar_open_ms.copy()
    bids = np.full(n_bars, 2000.0, dtype=np.float64)
    asks = bids + 0.20
    bar_closes = bids.copy()
    bar_first_tick = np.arange(n_bars, dtype=np.int64)
    bar_sig = np.zeros(n_bars, dtype=np.int8)
    bar_sig[32] = 1
    bar_sl_raw = np.full(n_bars, 1995.0, dtype=np.float64)

    res = ex.simulate_bar_signals(
        times_ms, bids, asks, bar_open_ms, bar_closes, bar_first_tick,
        bar_sig, bar_sl_raw,
        tp_rr=2.0, be_trigger_r=0.0, be_offset_pips=0.0,
        use_fixed_lot=True, fixed_lot=0.01, risk_percent=1.0,
        min_sl_usd=1.0, max_sl_usd=20.0,
        session_start_min=65, session_end_min=1435, warmup_bars=30,
        record_trades=True, fast_idle_skip=False,
    )
    t_open_ms = res[7]
    assert len(t_open_ms) == 1
    assert t_open_ms[0] == bar_open_ms[33], f"LOOK-AHEAD! Expected bar 33 ({bar_open_ms[33]}), got {t_open_ms[0]}"


# ==============================================================================
# INVARIANT 2: STRICT SESSION & WEEKEND LOCK (01:05-23:55 OPEN & CLOSE)
# ==============================================================================
def test_invariant_2_strict_session_open_and_close_lock():
    t0 = _ts_ms("2025-01-08 23:20:00")  # Bar 0: signal forms
    t1 = _ts_ms("2025-01-08 23:25:00")  # Bar 1: opens SELL at 23:25
    t_roll = _ts_ms("2025-01-09 01:00:02")  # Off-session rollover tick -> MUST NOT CLOSE!
    t_open = _ts_ms("2025-01-09 01:05:01")  # In-session tick -> closes SL here!
    t_off_sig = _ts_ms("2025-01-09 23:56:00")  # Off-session bar -> MUST NOT OPEN!
    t_end = _ts_ms("2025-01-10 02:00:00")

    times_ms = np.array([t0, t1, t_roll, t_open, t_off_sig, t_end], dtype=np.int64)
    bids = np.array([2000.0, 2000.0, 2004.8, 2002.0, 2000.0, 2000.0], dtype=np.float64)
    asks = bids + 0.20

    bar_open_ms = np.array([t0, t1, t_off_sig, t_end], dtype=np.int64)
    bar_first_tick = np.array([0, 1, 4, 5], dtype=np.int64)
    bar_sig = np.array([-1, 1, 1, 0], dtype=np.int8)
    bar_sl_orig = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)

    res = ex.simulate_stop_reentry(
        times_ms=times_ms, bids=bids, asks=asks,
        bar_open_ms=bar_open_ms, bar_first_tick=bar_first_tick,
        bar_sig=bar_sig, bar_sl_orig=bar_sl_orig,
        tp_rr=3.5, sl_tight_usd=1.0, reentry_dist=1.0, reentry_delay_ms=1000,
        commission_usd=0.0, record_sl_trades=True, max_records=100,
    )
    open_ms, close_ms = res[9], res[10]
    assert len(close_ms) == 1
    assert close_ms[0] == t_open, f"Closed during rollover/closed market: {close_ms[0]}"

    df_check = pd.DataFrame({
        "Open_Time_UTC": pd.to_datetime(open_ms, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M:%S"),
    })
    ok_s, msg = val.verify_trades_session_compliance(df_check)
    assert ok_s, f"Session compliance failed: {msg}"


# ==============================================================================
# INVARIANT 3: COST & 3X WEDNESDAY SWAP MONOTONICITY
# ==============================================================================
def test_invariant_3_commission_and_3x_wednesday_swap():
    t_sig = _ts_ms("2025-01-08 09:55:00")  # Wed signal bar 0
    t_wed = _ts_ms("2025-01-08 10:00:00")  # Wed entry bar 1 (BUY_LIMIT)
    t_thu = _ts_ms("2025-01-09 10:00:00")  # Thu TP bar 2 (crossed Wed->Thu rollover = 3x swap)
    t_end = _ts_ms("2025-01-09 10:05:00")

    times_ms = np.array([t_sig, t_wed, t_wed + 1000, t_thu, t_end], dtype=np.int64)
    bids = np.array([2000.0, 2000.0, 1998.90, 2006.50, 2006.50], dtype=np.float64)
    asks = bids + 0.20

    bar_open_ms = np.array([t_sig, t_wed, t_thu, t_end], dtype=np.int64)
    bar_first_tick = np.array([0, 1, 3, 4], dtype=np.int64)
    bar_sig = np.array([1, 0, 0, 0], dtype=np.int8)
    bar_sl_orig = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)

    res = ex.simulate_stop_reentry(
        times_ms=times_ms, bids=bids, asks=asks,
        bar_open_ms=bar_open_ms, bar_first_tick=bar_first_tick,
        bar_sig=bar_sig, bar_sl_orig=bar_sl_orig,
        tp_rr=3.5, sl_tight_usd=1.0, reentry_dist=1.0, reentry_delay_ms=500,
        commission_usd=0.07, fixed_lot=0.01, contract_size=100.0, initial_balance=1000.0,
        entry_mode=ex.ORDER_MODE_LIMIT, entry_offset_usd=1.0,
        reentry_mode=ex.ORDER_MODE_STOP, stop_level_usd=0.50,
        swap_long_per_lot=-10.0, swap_short_per_lot=2.0, swap_triple_dow=2,
    )
    net, _, _, _, n_tr = res[:5]
    assert n_tr == 1
    assert abs(net - 6.63) < 1e-6, f"Expected Net=6.63 (7.00 - 0.07 comm - 0.30 3x swap), got {net}"


# ==============================================================================
# INVARIANT 4: MT5 STOP_LEVEL ENFORCEMENT
# ==============================================================================
def test_invariant_4_mt5_stop_level_rejection():
    t0 = _ts_ms("2025-01-08 09:55:00")
    t1 = _ts_ms("2025-01-08 10:00:00")
    t2 = _ts_ms("2025-01-08 10:05:00")

    times_ms = np.array([t0, t1, t1 + 1000, t2], dtype=np.int64)
    bids = np.array([2000.0, 2000.0, 2002.0, 2002.0], dtype=np.float64)
    asks = bids + 0.20

    bar_open_ms = np.array([t0, t1, t2], dtype=np.int64)
    bar_first_tick = np.array([0, 1, 3], dtype=np.int64)
    bar_sig = np.array([1, 0, 0], dtype=np.int8)
    bar_sl_orig = np.array([2.0, 2.0, 2.0], dtype=np.float64)

    res = ex.simulate_stop_reentry(
        times_ms=times_ms, bids=bids, asks=asks,
        bar_open_ms=bar_open_ms, bar_first_tick=bar_first_tick,
        bar_sig=bar_sig, bar_sl_orig=bar_sl_orig,
        tp_rr=3.5, sl_tight_usd=1.0, reentry_dist=1.0, reentry_delay_ms=500,
        commission_usd=0.0, entry_mode=ex.ORDER_MODE_STOP, entry_offset_usd=0.10,
        stop_level_usd=1.50,
    )
    assert res[4] == 0, "Trade must be rejected when sl_tight_usd < stop_level_usd"


# ==============================================================================
# INVARIANT 5: MQ5 STRICT AUDIT ACROSS ALL 4 PRESETS + AUTO STOP RE-ENTRY
# ==============================================================================
@pytest.mark.parametrize(
    "strat,params,expect_stop_re",
    [
        ("bbwidth_adx", {"InpBBPeriod": 20, "InpADXMin": 20.0, "InpSLTightUSD": 1.0}, True),
        ("bbwidth_adx", {"InpBBPeriod": 20, "InpADXMin": 20.0}, False),
        ("vwap_ema_retest", {"InpEMAPeriod": 50}, False),
        ("supertrend_vwap", {"InpSTPeriod": 10}, False),
        ("ema_trend_macd", {"InpEmaFast": 100, "InpEmaSlow": 200, "InpMacdFast": 12, "InpTpAtrMult": 6.0, "InpMinEmaGapAtr": 0.5}, False),
        ("ssl_hybrid", {"InpBaseLen": 60, "InpMulty": 0.2, "InpSLATRMult": 1.0, "InpMaxSLUSD": 12.0, "InpReverseOnSig": True, "InpFastExitNoSlope": True}, False),
        ("hybrid", {"InpCustomPeriod": 14}, False),
    ],
)
def test_invariant_5_mq5_strict_audit(strat, params, expect_stop_re):
    out = mg.generate_mq5(
        params, ea_name="CI_TestEA", variant="V1", symbol="XAUUSD", tf="M5",
        spec={"strategy": strat}, strict_audit=True, show_audit_html=False,
    )
    code = out["code"]
    assert "EAQ_ExecuteEntry" in code
    assert all(k in code for k in ("BuyStop", "SellStop", "BuyLimit", "SellLimit", "EAQ_GetStopLevelDist", "EAQ_CancelAllPending"))
    assert "#ifndef EAQ_RISKGUARD_V2_PENDING" in code

    # MQL5 declaration order invariant: all order-mode globals & helpers MUST appear BEFORE `int OnInit()`
    pos_oninit = code.index("int OnInit()")
    for sym in ("ENUM_EAQ_ORDER_MODE g_entryOrderMode", "ENUM_EAQ_ORDER_MODE g_reentryOrderMode", "EAQ_ParseOrderMode(", "EAQ_LogBrokerSpecs(", "ulong EAQ_NowMs()", "bool EAQ_IsOurDeal("):
        pos_sym = code.index(sym)
        assert pos_sym < pos_oninit, f"MQL5 declaration-order bug: `{sym}` at {pos_sym} is AFTER `int OnInit()` at {pos_oninit}!"
    assert code.count("ENUM_EAQ_ORDER_MODE g_entryOrderMode") == 1
    assert "GetTickCount64()" not in code, "Do NOT use GetTickCount64() in MT5 Tester; use EAQ_NowMs()!"
    assert "EAQ_IsOurDeal(" in code and "[EAQ_REENTRY] ARMED" in code and "[EAQ_REENTRY] PLACED" in code and "[EAQ_REENTRY] FAILED" in code
    import re as _re
    assert not _re.search(r'StringFormat\s*\(\s*"[^"]*"\s*\)', code), "MQL5 compile error: 1-arg StringFormat() detected!"
    if "g_dash.Update(" in code:
        assert "InpFixedLot, InpMagicNumber," in code, "g_dash.Update() must use exact 27-arg CEAQProDashboard::Update signature!"

    expected_flag = "InpUseStopReentry   = true;" if expect_stop_re else "InpUseStopReentry   = false;"
    assert expected_flag in code


# ==============================================================================
# INVARIANT 6: UNIVERSAL CELL GUARDS & SUSPICIOUS RF ANOMALY DETECTION
# ==============================================================================
def test_invariant_6_universal_guards_and_rf_anomaly():
    # 6a. Missing --no-deps caught
    iss_pip = val.scan_cell_antipatterns('!pip install -q "git+https://github.com/nguyentrict2021/ea-quant-core.git"', stage_num=1)
    assert any("STAGE1_PIP_MISSING_NO_DEPS" in x for x in iss_pip)

    # 6b. Custom local simulator caught regardless of title (even with indented %pip magic)
    iss_sim = val.scan_cell_antipatterns(
        "try:\n    import ea_core\nexcept ModuleNotFoundError:\n    %pip install -q --no-deps ea-quant-core\n"
        "def sim_local(bids, asks):\n    return 0\n",
        stage_num=None,
    )
    assert any("GITHUB_SIM_CUSTOM_DEF" in x for x in iss_sim)

    # 6c. Suspicious RF anomaly flagged (RF=67.82, Trades=12347)
    df_bad = pd.DataFrame([{"Variant": "G3_SL1", "RF": 67.82, "PF": 2.4, "Trades": 12347}])
    ok_a, msg_a = val.check_rf_anomaly(df_bad)
    assert not ok_a and "67.82" in msg_a

    # 6d. Realistic RF passes cleanly
    df_ok = pd.DataFrame([{"Variant": "G3_BASE", "RF": 3.45, "PF": 1.32, "Trades": 820}])
    ok_b, _ = val.check_rf_anomaly(df_ok)
    assert ok_b

    # 6e. Legacy bootstrap_stage1() auto-enables Validator guards by default
    import inspect
    import ea_core.colab_io as cio
    sig_bs = inspect.signature(cio.bootstrap_stage1)
    assert sig_bs.parameters["enable_guards"].default is True
    assert sig_bs.parameters["strict_guard"].default is True

    # 6f. Tier 1D Universal Set/MQ5 Guard catches Lab 4D / Stage 4 .set-only DataFrames
    df_lab4d = pd.DataFrame([{"Mode": "B3", "Setting": '<a download="B3.set" href="data:text/plain;base64,QQ==">.set</a>'}])
    ok_u1, det_u1 = val.verify_cell_df_has_mq5_with_set(df_lab4d, df_name="df_lab4d", rendered_mq5_in_cell=False, stage_label="Lab 4D")
    assert not ok_u1 and "THIẾU cột tải `.mq5`" in det_u1
    ok_u2, _ = val.verify_cell_df_has_mq5_with_set(df_lab4d, df_name="df_lab4d", rendered_mq5_in_cell=True, stage_label="Lab 4D")
    assert ok_u2


def test_invariant_7_stage6_unified_core_and_schema_guard(tmp_path):
    """
    INVARIANT 7 (Unified Stage 6 Core & Schema Sanity):
      - `sim_result_to_trades_df` unpacks 18-tuple canonically (no Lot->Open_Price shift, no CODE_xxxx).
      - `validate_stage6_trades_sanity` catches Open_Price=0.01 and Reason='CODE_3759'.
      - `_render_trade_qa_chart` renders clean PNG with EMA100/EMA200 + MACD Histogram + textwrap cards.
    """
    import os
    import ea_core.exec_numba as exn
    import ea_core.stage6 as s6

    # 7a. Canonical 18-tuple converter
    fake_res = (
        95.62, 20.0, 4.78, 2.5, 1, 100.0, np.array([1000.0, 1095.62]),
        np.array([1794996000000], dtype=np.int64),
        np.array([1795003200000], dtype=np.int64),
        np.array([-1], dtype=np.int8),
        np.array([0.01]),
        np.array([3855.04]),
        np.array([3875.04]),
        np.array([3759.42]),
        np.array([3759.42]),
        np.array([2], dtype=np.int8),
        np.array([95.62]),
        np.array([1095.62]),
    )
    df_clean = exn.sim_result_to_trades_df(fake_res)
    assert len(df_clean) == 1
    assert df_clean.loc[0, "Type"] == "sell"
    assert abs(float(df_clean.loc[0, "Open_Price"]) - 3855.04) < 1e-6
    assert df_clean.loc[0, "Reason"] == "TP"

    # 7b. Sanity guard catches shifted Lot=0.01 -> Open_Price & CODE_3759
    bh = np.full(120, 3890.0)
    bl = np.full(120, 3740.0)
    df_corrupt = df_clean.copy()
    df_corrupt["Open_Price"] = 0.01
    df_corrupt["Reason"] = "CODE_3759"
    ok_bad, errs_bad = s6.validate_stage6_trades_sanity(df_corrupt, bh, bl, strict=False)
    assert not ok_bad
    assert len(errs_bad) >= 2
    assert any("Open_Price" in e for e in errs_bad)
    assert any("CODE_3759" in e for e in errs_bad)

    ok_good, errs_good = s6.validate_stage6_trades_sanity(df_clean, bh, bl, strict=False)
    assert ok_good and len(errs_good) == 0

    # 7c. Unified QA chart renders cleanly with EMA100/EMA200 + MACD hist + long wrapped card text
    n_b = 120
    bt = 1794700000000 + np.arange(n_b, dtype=np.int64) * 3_600_000
    bc = 3860.0 - np.linspace(0, 100, n_b) + np.sin(np.arange(n_b) * 0.4) * 8.0
    bo = np.roll(bc, 1); bo[0] = bc[0]
    bh_s = np.maximum(bo, bc) + 6.0
    bl_s = np.minimum(bo, bc) - 6.0
    ema100 = bc + 30.0
    ema200 = bc + 55.0
    macd_l = np.linspace(-5.0, -22.0, n_b)
    macd_s = np.linspace(-4.0, -16.0, n_b)
    macd_h = macd_l - macd_s

    row = df_clean.iloc[0].copy()
    row["Open_Bar"] = 85
    row["Sig_Bar"] = 84
    row["Close_Bar"] = 92
    ctx = {
        "bo": bo, "bh": bh_s, "bl": bl_s, "bc": bc,
        "bt_dt": pd.to_datetime(bt, unit="ms"), "n_bars": n_b, "lots": 0.01,
        "chart_overlays": [
            {"name": "EMA100", "kind": "line", "panel": "main", "data": ema100, "color": "#00e5ff"},
            {"name": "EMA200", "kind": "line", "panel": "main", "data": ema200, "color": "#ff9800"},
            {"name": "MACD_Hist", "kind": "hist", "panel": "sub", "data": macd_h, "label": "MACD Hist"},
            {"name": "MACD", "kind": "line", "panel": "sub", "data": macd_l, "color": "#00e5ff"},
            {"name": "Signal", "kind": "line", "panel": "sub", "data": macd_s, "color": "#ff9800"},
            {"name": "Zero", "kind": "hline", "panel": "sub", "y": 0.0, "color": "#8b949e"},
        ],
    }
    out_png = str(tmp_path / "qa_ema_macd_test.png")
    s6._render_trade_qa_chart(
        ctx, row, out_png, "XAUUSD", "H1", 40, 15, 110,
        {"bt_max_streak": 7}, s6._default_overlays,
        lambda c, r, m: (
            ["SELL [2+0]: Close(3774.10) < EMA100(3886.07) | EMA200(3935.14) | MACD(-22.714) cat XUONG Signal(-15.944)",
             "Entry: 3855.04 | SL: 3875.04 | TP: 3759.42"],
            ["HardCap: $20 | BE: 1.5R | BarClose: True", "DayCap: $100 | Streak trc: 0/7"],
            ["Exit: TP @ 3759.42", "PnL: +95.62 USD (+4.78R)"],
        ),
    )
    assert os.path.isfile(out_png) and os.path.getsize(out_png) > 15_000


def test_invariant_8_bb_early_exit_stop_reentry():
    """
    INVARIANT 8 (BB Upper/Lower Intrabar Early Exit in simulate_stop_reentry):
      - Default bb_upper=None, bb_lower=None preserves 100% backward compatibility.
      - Mode 1 closes BUY intrabar when bid >= bb_upper[b-1] BEFORE TP is reached.
      - Uses closed bar b-1 (Zero Look-Ahead) and respects Session Lock.
    """
    import ea_core.exec_numba as exn
    import ea_core.indicators as ind

    # 10 bars on Wednesday 2026-01-07 10:00 UTC (inside 01:05-23:55 session), 3 ticks per bar
    base_ms = int(pd.Timestamp("2026-01-07 10:00:00").value // 1_000_000)
    n_bars = 10
    bar_open_ms = base_ms + np.arange(n_bars, dtype=np.int64) * 300_000
    times_list, bids_list, asks_list = [], [], []
    for b in range(n_bars):
        for k in range(3):
            times_list.append(bar_open_ms[b] + k * 60_000)
            px = 2000.0 + (4.0 if (b == 3 and k == 1) else 0.0)
            bids_list.append(px)
            asks_list.append(px + 0.10)
    times_ms = np.array(times_list, dtype=np.int64)
    bids = np.array(bids_list, dtype=np.float64)
    asks = np.array(asks_list, dtype=np.float64)
    bar_first = exn.compute_bar_first_ticks(times_ms, bar_open_ms)

    # Signal BUY on closed bar 1 -> opens on bar 2 @ ask=2000.10, SL=1999.10, TP=2030.10 (far away)
    bar_sig = np.zeros(n_bars, dtype=np.int8)
    bar_sl = np.full(n_bars, np.nan, dtype=np.float64)
    bar_sig[1] = 1
    bar_sl[1] = 10.0  # tp = 2000.10 + 10*3 = 2030.10

    # Without BB -> position never hits SL(1999.10) or TP(2030.10) -> 0 closed trades
    r_off = exn.simulate_stop_reentry(
        times_ms, bids, asks, bar_open_ms, bar_first, bar_sig, bar_sl,
        tp_rr=3.0, sl_tight_usd=1.0, reentry_dist=1.0, reentry_delay_ms=1000, commission_usd=0.0,
    )
    assert int(r_off[4]) == 0

    # With BB: closed bar 2 has bb_upper[2] = 2003.50 -> on bar 3 tick 1 (bid=2004.00 >= 2003.50), BUY closes early with profit!
    bb_up = np.full(n_bars, 2003.50, dtype=np.float64)
    bb_lo = np.full(n_bars, 1995.00, dtype=np.float64)
    r_bb = exn.simulate_stop_reentry(
        times_ms, bids, asks, bar_open_ms, bar_first, bar_sig, bar_sl,
        tp_rr=3.0, sl_tight_usd=1.0, reentry_dist=1.0, reentry_delay_ms=1000, commission_usd=0.0,
        bb_upper=bb_up, bb_lower=bb_lo, bb_exit_mode=1,
    )
    assert int(r_bb[4]) == 1
    assert abs(float(r_bb[0]) - (2004.00 - 2000.10) * 1.0) < 1e-6

    # Confirm ind.calc_bbands returns (mid, upper, lower)
    mid, up, lo = ind.calc_bbands(np.linspace(2000.0, 2020.0, 30), period=20, mult=2.0)
    assert len(mid) == 30 and np.isfinite(up[-1]) and up[-1] > mid[-1] > lo[-1]


def test_invariant_9_reverse_on_sig_and_stage2_audit_no_tp():
    """
    INVARIANT 9 (Reverse on Opposite Signal + Stage 2 Audit with No Fixed TP):
      - `reverse_on_sig=True` closes BUY (Reason='SIG_EXIT') and opens SELL on the same in-session tick.
      - `audit_stage2_trades` passes cleanly with tp_rr=0.0 and tp_rr=1000.0 (no false RR_MISMATCH or OVERLAP_TRADE).
    """
    import ea_core.exec_numba as exn
    import ea_core.validator as val

    base_ms = int(pd.Timestamp("2026-01-07 08:00:00").value // 1_000_000)
    n_bars = 45
    bar_open_ms = base_ms + np.arange(n_bars, dtype=np.int64) * 300_000
    bar_closes = np.full(n_bars, 2000.0, dtype=np.float64)
    bar_closes[36:] = 2005.0
    times_ms = bar_open_ms.copy()
    bids = bar_closes.copy()
    asks = bar_closes + 0.10
    bar_first = exn.compute_bar_first_ticks(times_ms, bar_open_ms)

    bar_sig = np.zeros(n_bars, dtype=np.int8)
    bar_sl = np.full(n_bars, np.nan, dtype=np.float64)
    # Closed bar 32 -> BUY opens on bar 33 @ 2000.10
    bar_sig[32] = 1
    bar_sl[32] = 1990.0
    # Closed bar 37 -> SELL closes BUY (SIG_EXIT @ 2005.00) and opens SELL on bar 38 @ 2005.00
    bar_sig[37] = -1
    bar_sl[37] = 2015.0

    res = exn.simulate_bar_signals(
        times_ms, bids, asks, bar_open_ms, bar_closes, bar_first, bar_sig, bar_sl,
        tp_rr=1000.0, min_sl_usd=0.0, max_sl_usd=0.0, be_trigger_r=0.0,
        session_start_min=65, session_end_min=1435, warmup_bars=30,
        sl_on_bar_close=True, hard_sl_cap_usd=20.0, fri_close_min=1320,
        record_trades=True, reverse_on_sig=True,
    )
    df_tr = exn.sim_result_to_trades_df(res)
    assert len(df_tr) == 2
    assert df_tr.loc[0, "Type"] == "buy" and df_tr.loc[0, "Reason"] == "SIG_EXIT"
    assert df_tr.loc[1, "Type"] == "sell"
    assert df_tr.loc[0, "Close_Time"] == df_tr.loc[1, "Open_Time"]

    # Stage 2 audit must PASS with tp_rr=1000.0 (signal-exit mode) and no false OVERLAP_TRADE
    aud = val.audit_stage2_trades(
        df_tr, bar_open_ms, bar_closes, bar_closes + 1.0, bar_closes - 1.0, bar_closes,
        tp_rr=1000.0, strict=True, show_html=False, max_sample_charts=0,
    )
    assert aud["passed"] is True and len(aud.get("violations", [])) == 0

    # Separate bar_exit_sig: closes BUY early at bar 35 (SIG_EXIT) WITHOUT opening SELL until filtered bar_sig fires at bar 38
    exit_sig = np.zeros(n_bars, dtype=np.int8)
    exit_sig[34] = -1  # fast bearish flip on bar 34 -> closes BUY on bar 35
    res2 = exn.simulate_bar_signals(
        times_ms, bids, asks, bar_open_ms, bar_closes, bar_first, bar_sig, bar_sl,
        tp_rr=1000.0, min_sl_usd=0.0, max_sl_usd=0.0, be_trigger_r=0.0,
        session_start_min=65, session_end_min=1435, warmup_bars=30,
        sl_on_bar_close=True, hard_sl_cap_usd=20.0, fri_close_min=1320,
        record_trades=True, reverse_on_sig=True, bar_exit_sig=exit_sig,
    )
    df_tr2 = exn.sim_result_to_trades_df(res2)
    assert len(df_tr2) == 2
    assert df_tr2.loc[0, "Reason"] == "SIG_EXIT"
    assert df_tr2.loc[0, "Close_Time"] < df_tr2.loc[1, "Open_Time"]


def test_invariant_10_preflight_multi_asset_forex():
    """
    INVARIANT 10 (Multi-Asset Preflight Check — Forex / JPY / Metals / Crypto):
      - `preflight_check` must pass for AUDCAD (0.84..1.00), EURUSD (1.02..1.18),
        USDJPY (135..160), XAUUSD (2000..4500), and BTCUSD (40000..100000).
      - Must still reject corrupted constant-price arrays.
    """
    import ea_core.colab_io as cio

    n = 2000
    t_ms = 1704067200000 + np.arange(n, dtype=np.int64) * 1000

    for sym, lo, hi, sp in [
        ("AUDCAD", 0.84, 1.00, 0.00018),
        ("EURUSD", 1.02, 1.18, 0.00012),
        ("USDJPY", 135.0, 160.0, 0.015),
        ("XAUUSD", 2000.0, 4500.0, 0.25),
        ("BTCUSD", 40000.0, 100000.0, 25.0),
    ]:
        b = np.linspace(lo, hi, n, dtype=np.float64)
        a = b + sp
        cio.preflight_check(t_ms, b, a, label=sym)

    # Constant price must still fail
    b_flat = np.full(n, 0.90, dtype=np.float64)
    with pytest.raises(AssertionError):
        cio.preflight_check(t_ms, b_flat, b_flat + 0.0001, label="FLAT_BAD")


def test_invariant_11_anti_bypass_synthetic_and_toplevel_sim():
    """
    INVARIANT 11 (Anti-Bypass Universal Guards — regardless of #@title):
      - Blocks cells overwriting `bids`/`asks` with `np.random.*` synthetic ticks.
      - Blocks top-level local tick simulation loops (`for i in range(1, len(bids)):`)
        even when the cell title avoids `Stage 2` (e.g., `#@title Strategy: Arithmetic Grid Hedge`).
    """
    bad_cell = '''#@title Strategy: Arithmetic Grid Hedge (Đối xứng 2 chiều) AUDCAD
import numpy as np
np.random.seed(42)
mid = 0.93 + np.cumsum(np.random.normal(0, 0.00008, 30000))
bids = np.round(mid - 0.0002, 5)
asks = np.round(mid + 0.0002, 5)
balance = 10000.0
max_dd = 0.0
for i in range(1, len(bids)):
    floating = bids[i] - asks[i]
    equity = balance + floating
    if equity - balance < max_dd:
        max_dd = equity - balance
'''
    issues = val.scan_cell_antipatterns(bad_cell, stage_num=None)
    assert any("SYNTHETIC_RANDOM_TICKS_FORBIDDEN" in x for x in issues), f"Expected synthetic guard, got: {issues}"
    assert any("LOCAL_TOPLEVEL_SIM_LOOP_FORBIDDEN" in x for x in issues), f"Expected top-level sim loop guard, got: {issues}"


def test_invariant_12_arithmetic_grid_hedge_and_mq5():
    """
    INVARIANT 12 (Arithmetic Grid Hedge Engine + 1:1 MQL5 Preset):
      - Verifies O(1)-per-tick `simulate_arithmetic_grid_hedge` respects Session Lock (01:05-23:55 Mon-Fri),
        adds arithmetic levels (`0.01 -> 0.02 -> 0.03`), closes cycles on `Equity - EquityA >= target`,
        and outputs real UTC timestamps via `grid_hedge_result_to_df`.
      - Verifies `mq5_gen.generate_mq5` auto-detects `grid_hedge` (not skeleton) and passes strict audit.
    """
    import pandas as pd
    import ea_core.mq5_gen as mq5_gen

    # Construct a Monday (2025-01-06) tick stream: rollover (00:30) + in-session oscillation (02:00..10:00)
    t0 = int(pd.Timestamp("2025-01-06 00:30:00").value // 10**6)
    n = 600
    times_ms = np.array([t0 + i * 60_000 for i in range(n)], dtype=np.int64)  # 1 tick per minute
    # Oscillate price +/- 0.00400 (40 pips) on AUDCAD around 0.90000
    wave = 0.00400 * np.sin(np.linspace(0.0, 10.0 * np.pi, n))
    bids = 0.90000 + wave
    asks = bids + 0.00015

    res = ex.simulate_arithmetic_grid_hedge(
        times_ms, bids, asks,
        step_price=0.00100,
        init_lot=0.01,
        lot_inc=0.01,
        target_profit_usd=1.0,
        contract_value_usd=100000.0 / 1.38,
        max_levels=0,
        initial_balance=10000.0,
    )
    df = ex.grid_hedge_result_to_df(res)
    assert len(df) >= 3, f"Expected multiple completed grid cycles, got {len(df)}"
    assert {"Open_Time_UTC", "Close_Time_UTC", "BuyLv", "SellLv", "PnL", "Balance"} <= set(df.columns)
    # Every open & close timestamp must be strictly inside 01:05-23:55 (never during 00:30 rollover)
    for col in ("Open_Time", "Close_Time"):
        mins = df[col].dt.hour * 60 + df[col].dt.minute
        assert bool(((mins >= 65) & (mins < 1435)).all()), f"Off-session timestamp detected in {col}"

    # Verify MQL5 auto-generation passes strict audit & is NOT skeleton
    out = mq5_gen.generate_mq5(
        params={
            "InpInitLot": 0.01,
            "InpLotInc": 0.01,
            "InpGridStep": 0.00100,
            "InpTargetProfitUSD": 1.0,
            "InpMaxLevels": 0,
        },
        ea_name="Simple_Hedge_StepDCA_Lock_EA",
        variant="AUDCAD_Step10p_TP1",
        symbol="AUDCAD",
        tf="M1",
        strict_audit=True,
    )
    assert out["preset"] == "grid_hedge", f"Expected grid_hedge preset, got {out['preset']}"
    assert out["is_skeleton"] is False, "grid_hedge preset must not be skeleton"
    assert "EAQ_StartNewCycle" in out["code"] and "CEAQTrade" in out["code"]

    # Verify 100-event individual order trace
    ev_df = ex.trace_arithmetic_grid_hedge_events(
        times_ms, bids, asks,
        step_price=0.00100,
        init_lot=0.01,
        lot_inc=0.01,
        target_profit_usd=1.0,
        contract_value_usd=100000.0 / 1.38,
        max_events=100,
    )
    assert len(ev_df) >= 10
    assert ev_df.iloc[0]["Action"] == "INIT_BUY"
    assert ev_df.iloc[1]["Action"] == "INIT_SELL"
    assert ev_df.iloc[0]["EquityA"] == 10000.0 and ev_df.iloc[1]["EquityA"] == 10000.0
    assert ev_df.iloc[0]["Equity"] < 10000.0
    assert ev_df.iloc[1]["Equity"] < ev_df.iloc[0]["Equity"]
    assert bool((df["PnL"] >= 1.0 - 1e-6).all()), f"Expected net cycle PnL >= $1.00, got min={df['PnL'].min()}"
    assert "CLOSE_ALL" in set(ev_df["Action"])

    # Negative test: verify MQ5_HEADER_API_CONTRACT catches broken Dashboard.mqh / RiskGuard.mqh calls
    broken_mq5 = out["code"].replace("g_dash.Destroy();", "g_dash.Deinit();").replace("g_dash.OnChartEvent(id, sparam);", "g_dash.OnChartEvent(id, lparam, dparam, sparam);")
    bad_audit = val.audit_mq5_source(broken_mq5, sl_on_bar_close=False, hard_sl_cap_usd=0.0, strict=False, show_html=False)
    assert not bad_audit["passed"], "Expected MQ5_HEADER_API_CONTRACT to fail on broken Dashboard calls"
    assert any("MQ5_HEADER_API_CONTRACT" in x for x in bad_audit["issues"])


def test_invariant_13_mq5_10_rule_audit_and_zero_skeleton_gate():
    """
    INVARIANT 13 (Per-Row MQ5 10-Rule Audit & Zero-Skeleton Hard Gate):
      - Verifies Rule 8 (MQ5_SYNTAX_SANITY) catches unbalanced braces & leaked Python True/False/None.
      - Verifies ui._auto_attach_mq5_column populates `_MQ5_SKELETONS_IN_CELL` when a row falls back to
        `.mq5 (skeleton)` (still displays the yellow badge, AND triggers Validator hard block).
    """
    import pandas as pd
    import ea_core.ui as eui
    import ea_core.mq5_gen as mq5_gen

    # 1. Rule 8: Syntax Sanity catches leaked Python True & unbalanced braces
    out = mq5_gen.generate_mq5(
        params={"InpInitLot": 0.01, "InpLotInc": 0.01, "InpGridStep": 0.001, "InpTargetProfitUSD": 1.0},
        ea_name="TestGrid", variant="Base", symbol="AUDCAD", tf="M1", strict_audit=True,
    )
    bad_syn = out["code"].replace("= true;", "= True;") + "\n{"
    res_syn = val.audit_mq5_source(bad_syn, sl_on_bar_close=False, hard_sl_cap_usd=0.0, strict=False, show_html=False)
    assert not res_syn["passed"]
    assert any("MQ5_SYNTAX_SANITY" in x for x in res_syn["issues"])

    # 2. Zero-Skeleton Tracker: unknown params -> skeleton displayed AND recorded in _MQ5_SKELETONS_IN_CELL
    eui._MQ5_AUDIT_FAILURES_IN_CELL.clear()
    eui._MQ5_SKELETONS_IN_CELL.clear()
    skel_link = eui.make_set_link("UnknownStrat_V1.set", "InpTimeframe=M5\nInpMagic=12345\nInpUnknownAlpha=7\n")
    df_skel = pd.DataFrame([{"Variant": "V1", "Net_Profit": 100.0, "Set_File": skel_link}])
    html_out = eui.render_table(df_skel, title="Skeleton Test", show_html=False)
    assert "skeleton" in html_out.lower(), "Expected .mq5 (skeleton) badge to still be displayed"
    assert len(eui._MQ5_SKELETONS_IN_CELL) == 1, f"Expected 1 skeleton recorded for hard block, got {eui._MQ5_SKELETONS_IN_CELL}"
    eui._MQ5_SKELETONS_IN_CELL.clear()


def test_invariant_14_crypto_usdt_24_7_bypass():
    """
    INVARIANT 14 (Crypto 24/7 *USDT Market-Closed Bypass):
      - Any symbol whose last 4 letters are 'USDT' (case-insensitive) bypasses
        weekend (Sat/Sun), rollover (23:55-01:05), and Friday cutoff locks in:
        risk.py, exec_numba.py, validator.py, and mq5_gen.py.
    """
    import pandas as pd
    import ea_core.risk as rsk
    import ea_core.mq5_gen as mq5_gen

    # 1. Detector & default bounds
    assert rsk.is_crypto_24_7_symbol("BTCUSDT") is True
    assert rsk.is_crypto_24_7_symbol("ethusdt") is True
    assert rsk.is_crypto_24_7_symbol("SOLUSDT") is True
    assert rsk.is_crypto_24_7_symbol("XAUUSD") is False
    assert rsk.is_crypto_24_7_symbol("AUDCAD") is False
    assert rsk.default_session_bounds("BTCUSDT") == (0, 1440)
    assert rsk.default_session_bounds("XAUUSD") == (65, 1435)

    # 2. Saturday 00:15 UTC tick stream -> trades ALLOWED for BTCUSDT (0, 1440)
    sat_t0 = int(pd.Timestamp("2025-01-04 00:15:00").value // 10**6)  # Saturday!
    assert rsk.is_in_session(sat_t0, 0, 1440) is True
    assert rsk.is_in_session(sat_t0, 65, 1435) is False

    n = 200
    t_ms = np.array([sat_t0 + i * 60_000 for i in range(n)], dtype=np.int64)
    bids = 95000.0 + 200.0 * np.sin(np.linspace(0, 6 * np.pi, n))
    asks = bids + 5.0
    s_min, e_min = rsk.default_session_bounds("BTCUSDT")
    res = ex.simulate_arithmetic_grid_hedge(
        t_ms, bids, asks,
        step_price=50.0, init_lot=0.01, lot_inc=0.01, target_profit_usd=1.0,
        contract_value_usd=1.0, max_levels=0, initial_balance=10000.0,
        start_min=s_min, end_min=e_min,
    )
    df_crypto = ex.grid_hedge_result_to_df(res)
    assert len(df_crypto) >= 2, f"Expected weekend trades for BTCUSDT 24/7, got {len(df_crypto)}"

    # 3. Validator: weekend trades PASS for BTCUSDT, FAIL for XAUUSD
    ok_btc, msg_btc = val.verify_trades_session_compliance(df_crypto, symbol="BTCUSDT")
    ok_xau, msg_xau = val.verify_trades_session_compliance(df_crypto, symbol="XAUUSD")
    assert ok_btc is True, f"Expected BTCUSDT weekend trades to PASS, got: {msg_btc}"
    assert ok_xau is False, f"Expected XAUUSD weekend trades to FAIL, got: {msg_xau}"

    # 4. mq5_gen: auto-defaults 0..1440 for *USDT
    out = mq5_gen.generate_mq5(
        params={"InpInitLot": 0.01, "InpLotInc": 0.01, "InpGridStep": 50.0, "InpTargetProfitUSD": 1.0},
        ea_name="CryptoGrid", variant="BTC_247", symbol="BTCUSDT", tf="M1", strict_audit=True,
    )
    assert "InpStartMin         = 0;" in out["code"]
    assert "InpEndMin           = 1440;" in out["code"]


def test_invariant_15_crypto_dca_netting_colab_web_parity():
    """
    INVARIANT 15 (Crypto Netting DCA — SHORT & LONG + 100% Colab Numba <-> Web Live Parity):
      - Verifies exact XRPUSDT SHORT example: 1 XRP @ 0.70, +3% (0.721) -> Short 1.3 XRP (total 2.3),
        -1% from weighted avg_price -> CLOSE_TP & reopen.
      - Verifies symmetric LONG (+1), dynamic fee_pct, qty_step, max_levels (0=unlimited).
      - Verifies `simulate_crypto_dca_netting` (Colab Numba) == `CryptoDCANettingEngine` (Web Live) 1:1.
    """
    import pandas as pd
    import ea_core.crypto_dca as cdca

    t0 = int(pd.Timestamp("2025-01-04 00:10:00").value // 10**6)  # Saturday 00:10 UTC (24/7 crypto)
    # Exact XRPUSDT SHORT scenario: 0.70 -> 0.721 (+3%) -> 0.7040 (<= avg*0.99)
    prices_short = np.array([0.7000, 0.7150, 0.7210, 0.7100, 0.7040, 0.7040], dtype=np.float64)
    ts_short = np.array([t0 + i * 60_000 for i in range(len(prices_short))], dtype=np.int64)

    res_s = cdca.simulate_crypto_dca_netting(
        ts_short, prices_short,
        side=-1, init_qty=1.0, step_pct=3.0, qty_mult=1.3, tp_pct=1.0,
        fee_pct=0.05, qty_step=0.1, max_levels=0, stop_loss_pct=0.0, initial_balance=1000.0,
    )
    df_s = cdca.crypto_dca_result_to_df(res_s, symbol="XRPUSDT")
    assert len(df_s) == 1
    assert int(df_s.iloc[0]["Levels"]) == 2
    assert abs(float(df_s.iloc[0]["Total_Qty"]) - 2.3) < 1e-6
    exp_avg = (1.0 * 0.7000 + 1.3 * 0.7210) / 2.3
    assert abs(float(df_s.iloc[0]["Avg_Price"]) - exp_avg) < 1e-6
    assert df_s.iloc[0]["Reason"] == "TP_AVG"

    # Verify 1:1 parity with Web Live CryptoDCANettingEngine for BOTH SHORT (-1) and LONG (+1)
    n = 400
    ts_wave = np.array([t0 + i * 60_000 for i in range(n)], dtype=np.int64)
    px_wave = 0.70 + 0.08 * np.sin(np.linspace(0.0, 10.0 * np.pi, n))

    for side in (-1, 1):
        res_nb = cdca.simulate_crypto_dca_netting(
            ts_wave, px_wave,
            side=side, init_qty=1.0, step_pct=3.0, qty_mult=1.3, tp_pct=1.0,
            fee_pct=0.05, qty_step=0.1, max_levels=0, stop_loss_pct=0.0, initial_balance=1000.0,
        )
        eng = cdca.CryptoDCANettingEngine(
            symbol="XRPUSDT", side=side, init_qty=1.0, step_pct=3.0, qty_mult=1.3, tp_pct=1.0,
            fee_pct=0.05, qty_step=0.1, max_levels=0, stop_loss_pct=0.0, initial_balance=1000.0,
        )
        close_cnt = 0
        for i in range(n):
            for ev in eng.on_tick(int(ts_wave[i]), float(px_wave[i])):
                if ev["action"] in ("CLOSE_TP", "CLOSE_SL"):
                    close_cnt += 1
        assert int(res_nb[6]) == close_cnt and close_cnt >= 3, f"Cycle count mismatch for side={side}: nb={res_nb[6]} vs web={close_cnt}"
        assert abs(float(res_nb[0]) - (eng.balance - 1000.0)) < 1e-6, f"Net realized mismatch for side={side}"
        assert abs(float(res_nb[11]) - eng.total_fees_paid) < 1e-6, f"Total fees mismatch for side={side}"

    # Verify max_levels cap & 100-event audit tracer
    ev_df = cdca.trace_crypto_dca_events(
        ts_wave, px_wave, symbol="XRPUSDT", side=-1,
        init_qty=1.0, step_pct=3.0, qty_mult=1.3, tp_pct=1.0, fee_pct=0.05, qty_step=0.1, max_levels=2, max_events=100,
    )
    assert len(ev_df) >= 5
    assert ev_df.iloc[0]["Action"] == "INIT_SHORT"
    assert int(ev_df["Level"].max()) <= 2

    # Verify longest-chain Numba tracer
    df_wave = cdca.crypto_dca_result_to_df(
        cdca.simulate_crypto_dca_netting(ts_wave, px_wave, side=-1, init_qty=1.0, step_pct=3.0, qty_mult=1.3, tp_pct=1.0, fee_pct=0.05, qty_step=0.1),
        symbol="XRPUSDT", side=-1,
    )
    chain_df, meta = cdca.trace_crypto_dca_longest_chain(
        ts_wave, px_wave, df_wave, side=-1, init_qty=1.0, step_pct=3.0, qty_mult=1.3, tp_pct=1.0, fee_pct=0.05, qty_step=0.1, rank=1,
    )
    assert len(chain_df) == meta["levels"] + 1
    assert chain_df.iloc[0]["Action"] == "INIT_SHORT"
    assert chain_df.iloc[-1]["Action"] == "CLOSE_TP"


def test_invariant_16_mt5t_aos_offset_i4_scale():
    """
    INVARIANT 16 (MT5T 32B AoS_Offset_i4 Price Scale Parity):
      - Ensures `(base_b + offset_i4) / (10**digits)` divides BOTH base_b and offset by scale
        (regression guard against XRPUSDT 2.1706 being mis-decoded as 21706.0).
    """
    import struct
    import ea_core.colab_io as cio

    digits = 4
    base_ms = 1751414400000
    base_b = 21706  # 2.1706
    base_a = 21707  # 2.1707
    cnt = 3
    hdr = struct.pack("<4sBBHqiiII", b"MT5T", 1, digits, 0, base_ms, base_b, base_a, cnt, 0)
    body = struct.pack("<iii", 0, 0, 0) + struct.pack("<iii", 1000, 10, 10) + struct.pack("<iii", 2000, -5, -5)
    t, b, a = cio._decode_32(hdr + body, "AoS_Offset_i4")
    assert abs(float(b[0]) - 2.1706) < 1e-9, f"Expected 2.1706, got {b[0]}"
    assert abs(float(b[1]) - 2.1716) < 1e-9, f"Expected 2.1716, got {b[1]}"
    assert abs(float(a[2]) - 2.1702) < 1e-9, f"Expected 2.1702, got {a[2]}"


def test_invariant_17_changelog_compact_v2_mq5_template_and_retention(tmp_path):
    """
    INVARIANT 17 (Compact Changelog v2 — Cách 2 JS MQ5 Template Dedup + Cách 4 Cleanup/Retention):
      - Proves byte-for-byte identical MQ5 reconstruction from template + overrides.
      - Proves 10 variants share 1 single MQ5 template in changelog HTML (> 80% size reduction).
      - Proves Same-Inputs overwrite dedup & max_entries_per_stage retention + auto-archive.
    """
    import json
    import pandas as pd
    import ea_core.ui as eui
    import ea_core.mq5_gen as mq5_gen

    # 1. Byte-for-byte reconstruction parity
    g1 = mq5_gen.generate_mq5(
        {"InpInitLot": 0.01, "InpLotInc": 0.01, "InpGridStep": 0.001, "InpTargetProfitUSD": 1.0},
        ea_name="DemoGrid", variant="V1", symbol="AUDCAD", tf="M1", strict_audit=True,
    )
    g2 = mq5_gen.generate_mq5(
        {"InpInitLot": 0.02, "InpLotInc": 0.02, "InpGridStep": 0.002, "InpTargetProfitUSD": 3.0},
        ea_name="DemoGrid", variant="V2", symbol="AUDCAD", tf="M1", strict_audit=True,
    )
    tid1, tpl1, ov1 = eui._extract_mq5_template_and_overrides(g1["code"])
    tid2, tpl2, ov2 = eui._extract_mq5_template_and_overrides(g2["code"])
    assert tid1 == tid2, "Two variants of the same preset must deduplicate to the SAME template ID!"
    assert eui._reconstruct_mq5_from_template(tpl1, ov1) == g1["code"].replace("\r\n", "\n")
    assert eui._reconstruct_mq5_from_template(tpl2, ov2) == g2["code"].replace("\r\n", "\n")

    # 2. Build 10-row table with .set + auto-attached .mq5 links
    rows = []
    for k in range(1, 11):
        sl = eui.make_set_link(
            f"DemoGrid_V{k}.set",
            f"InpTimeframe=M1\nInpInitLot={0.01*k:.2f}\nInpLotInc=0.01\nInpGridStep=0.00100\nInpTargetProfitUSD={k:.2f}\nInpMaxLevels=0\n",
        )
        rows.append({"Variant": f"V{k}", "Net_Profit": 100.0 * k, "Set_File": sl})
    raw_html = eui.render_table(pd.DataFrame(rows), title="10-Row Sweep", show_html=False)
    raw_len = len(raw_html.encode("utf-8"))

    # 3. Write 4 distinct runs + 1 duplicate Same-Inputs run with max_entries_per_stage=3
    drive_dir = str(tmp_path / "EA_Reports")
    for run_i in (1, 2, 3, 4, 4):  # run 4 repeated twice -> must overwrite!
        out_html_path = eui.append_stage_changelog(
            project_notebook="DemoGrid.ipynb",
            stage_num=3,
            stage_title="Grid Sweep",
            inputs_dict={"RUN": run_i, "SYMBOL": "AUDCAD"},
            result_table_html=raw_html,
            summary_metrics={"Net_Profit": float(run_i * 100)},
            drive_root=drive_dir,
            show_saved_msg=False,
            max_entries_per_stage=3,
        )

    assert out_html_path is not None
    with open(out_html_path, "r", encoding="utf-8") as f:
        final_html = f.read()
    with open(tmp_path / "EA_Reports" / "DemoGrid" / "DemoGrid_changelog_data.json", "r", encoding="utf-8") as f:
        state = json.load(f)

    assert state["version"] == 2
    assert len(state["entries"]) == 3, f"Expected 3 retained entries, got {len(state['entries'])}"
    assert len(state["mq5_templates"]) == 1, f"Expected 1 deduplicated MQ5 template, got {len(state['mq5_templates'])}"
    # 3 runs * 10 rows = 30 MQ5 buttons, yet final HTML must be MUCH smaller than 3 * raw_len!
    assert len(final_html.encode("utf-8")) < raw_len * 0.65, "Expected huge compression vs raw base64 HTML!"
    assert "eaDownloadMq5FromTpl" in final_html
    # Overflow run #1 must be archived cleanly
    arch_file = tmp_path / "EA_Reports" / "DemoGrid" / "archive" / "DemoGrid_archive_stage3.json"
    assert arch_file.exists(), "Expected overflow run to be archived in archive/"











