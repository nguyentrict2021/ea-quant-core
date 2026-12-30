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
