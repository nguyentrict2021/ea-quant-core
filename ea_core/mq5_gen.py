from __future__ import annotations

import base64
import html as _html
import os
import re
from typing import Any, Dict, List, Optional, Tuple


# ==============================================================================
# 1. PARSE .SET TEXT & HTML DOWNLOAD LINKS (FOR 1:1 PARAM SYNC)
# ==============================================================================
def _coerce_set_val(raw: str) -> Any:
    s = raw.strip()
    if "||" in s:
        s = s.split("||", 1)[0].strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if re.fullmatch(r"[-+]?\d+", s):
            return int(s)
        if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?", s):
            return float(s)
    except Exception:
        pass
    return s


def parse_set_text(set_text: str) -> Dict[str, Any]:
    """Parse MT5 .set file content into a clean dict of {InpKey: typed_value}."""
    out: Dict[str, Any] = {}
    if not set_text:
        return out
    for line in str(set_text).splitlines():
        ln = line.strip()
        if not ln or ln.startswith(";") or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        key = k.strip()
        if key:
            out[key] = _coerce_set_val(v)
    return out


def extract_set_from_html_link(cell_html: Any) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Extract (filename, params_dict) from a base64 `<a download="...set" href="data:...;base64,...">`
    cell rendered by `ea_core.ui.make_set_link`.
    """
    if not isinstance(cell_html, str) or "base64," not in cell_html:
        return None, {}
    m_fn = re.search(r'download=["\']([^"\']+)["\']', cell_html)
    m_b64 = re.search(r'base64,([A-Za-z0-9+/=\s]+)["\']', cell_html)
    if not m_b64:
        return (m_fn.group(1) if m_fn else None), {}
    try:
        b64_clean = re.sub(r"\s+", "", _html.unescape(m_b64.group(1)))
        raw_bytes = base64.b64decode(b64_clean)
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("utf-16", errors="ignore")
        return (m_fn.group(1) if m_fn else None), parse_set_text(text)
    except Exception:
        return (m_fn.group(1) if m_fn else None), {}


def _pget(params: Dict[str, Any], keys: Tuple[str, ...], default: Any) -> Any:
    """Case-insensitive lookup across candidate parameter names."""
    low_map = {k.lower(): v for k, v in params.items()}
    for k in keys:
        if k in params:
            return params[k]
        if k.lower() in low_map:
            return low_map[k.lower()]
    return default


def _mql_bool(v: Any) -> str:
    return "true" if bool(v) else "false"


def _mql_str(v: Any) -> str:
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def _mql_tf(tf_str: str) -> str:
    t = str(tf_str or "M5").strip().upper()
    if t.startswith("PERIOD_"):
        return t
    return f"PERIOD_{t}"


def _sanitize_ident(name: str, default: str = "EA_AutoGen") -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(name or "").strip()).strip("_")
    return s or default


# ==============================================================================
# 2. AUTO-DETECT STRATEGY PRESET FROM PARAMS / SPEC
# ==============================================================================
def detect_preset(params: Dict[str, Any], spec: Optional[Dict[str, Any]] = None) -> str:
    if spec and spec.get("preset"):
        return str(spec["preset"]).strip().lower()
    if spec and spec.get("strategy"):
        return str(spec["strategy"]).strip().lower()
    if spec and spec.get("custom_signal_mql5"):
        return "hybrid"
    if spec and (spec.get("buy_rules") or spec.get("sell_rules")):
        return "declarative"

    keys_l = {k.lower() for k in params.keys()}
    if (
        any("bbw" in k or "squeeze" in k for k in keys_l)
        and any("adx" in k for k in keys_l)
    ) or ({"inpbbperiod", "inpadxperiod"} <= keys_l):
        return "bbwidth_adx"
    if any("stperiod" in k or "supertrend" in k or "st_period" in k for k in keys_l):
        return "supertrend_vwap"
    if any("vwap" in k for k in keys_l) and any("ema" in k or "swing" in k for k in keys_l):
        return "vwap_ema_retest"
    if (
        any("macd" in k for k in keys_l)
        and any("ema" in k or "ctxmode" in k for k in keys_l)
    ) or ({"inpemafast", "inpemaslow", "inpmacdfast"} <= keys_l) or ({"inpctxmode", "inptrigmode"} <= keys_l):
        return "ema_trend_macd"
    if (
        any("bbmc" in k or "ssl" in k for k in keys_l)
        or any(k in keys_l for k in ("inpmaxdistbbmcatr", "inpfastexitnoslope", "inpreverseonsig", "inpbaselen", "inpmulty", "inpskipcandleviol"))
    ):
        return "ssl_hybrid"
    if (
        any(k in keys_l for k in ("inpgridstep", "step_price", "inplotinc", "lot_inc", "inptargetprofitusd", "target_profit_usd"))
        or (any("grid" in k or "hedge" in k for k in keys_l) and any("step" in k or "lot" in k for k in keys_l))
    ):
        return "grid_hedge"
    return "hybrid"


# ==============================================================================
# 3. SHARED MQL5 BLOCKS (100% VALIDATOR COMPLIANT)
# ==============================================================================
def _render_common_manage_block(tf_enum: str) -> str:
    return f"""//+------------------------------------------------------------------+
//| TradingView-Style Active Position Box (Red SL + Green TP + RR)   |
//+------------------------------------------------------------------+
void EAQ_ClearTVPositionBox()
{{
   if(ObjectFind(0, "EAQ_OV_TV_ENTRY") >= 0 || ObjectFind(0, "EAQ_OV_TV_SL_BOX") >= 0 || ObjectFind(0, "EAQ_OV_TV_TP_BOX") >= 0)
      ObjectsDeleteAll(0, "EAQ_OV_TV_");
}}

void EAQ_SetTVRect(const string name, const datetime t1, const double p1, const datetime t2, const double p2, const color clr)
{{
   if(ObjectFind(0, name) < 0)
      ObjectCreate(0, name, OBJ_RECTANGLE, 0, t1, p1, t2, p2);
   else
   {{
      ObjectMove(0, name, 0, t1, p1);
      ObjectMove(0, name, 1, t2, p2);
   }}
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_FILL, true);
   ObjectSetInteger(0, name, OBJPROP_BACK, true);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, 1);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
   ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
}}

void EAQ_SetTVLine(const string name, const datetime t1, const datetime t2, const double price, const color clr, const int width, const ENUM_LINE_STYLE style)
{{
   if(ObjectFind(0, name) < 0)
      ObjectCreate(0, name, OBJ_TREND, 0, t1, price, t2, price);
   else
   {{
      ObjectMove(0, name, 0, t1, price);
      ObjectMove(0, name, 1, t2, price);
   }}
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, width);
   ObjectSetInteger(0, name, OBJPROP_STYLE, style);
   ObjectSetInteger(0, name, OBJPROP_RAY_LEFT, false);
   ObjectSetInteger(0, name, OBJPROP_RAY_RIGHT, false);
   ObjectSetInteger(0, name, OBJPROP_BACK, false);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
   ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
}}

void EAQ_SetTVLabel(const string name, const datetime tLbl, const double price, const string text, const color clr)
{{
   if(ObjectFind(0, name) < 0)
      ObjectCreate(0, name, OBJ_TEXT, 0, tLbl, price);
   else
      ObjectMove(0, name, 0, tLbl, price);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
   ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
   ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 9);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_ANCHOR, ANCHOR_LEFT);
   ObjectSetInteger(0, name, OBJPROP_BACK, false);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
   ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
}}

void EAQ_DrawTVPositionBox(
   const ENUM_TIMEFRAMES tf,
   const bool isBuy,
   const datetime openTime,
   const double entryPrice,
   const double slPrice,
   const double tpPrice,
   const double riskDist,
   const bool isBarCloseSL,
   const bool isBEDone
)
{{
   if(!InpDrawIndicators || !EAQ_IsVisualChart() || entryPrice <= 0.0)
      return;

   int sec = PeriodSeconds(tf);
   if(sec < 60) sec = 60;
   datetime curBar = iTime(_Symbol, tf, 0);
   datetime t1 = (openTime > 0) ? openTime : curBar;
   datetime t2a = curBar + sec * 8;
   datetime t2b = t1 + sec * 14;
   datetime t2  = (t2a > t2b) ? t2a : t2b;
   datetime tLbl = t2 + sec;

   string tfName = EnumToString(tf);
   if(StringFind(tfName, "PERIOD_") == 0)
      tfName = StringSubstr(tfName, 7);

   // 1. Entry Dashed Line + Label (Cyan)
   color clrEntry = C'0,206,209';
   EAQ_SetTVLine("EAQ_OV_TV_ENTRY", t1, t2, entryPrice, clrEntry, 1, STYLE_DASH);
   EAQ_SetTVLabel("EAQ_OV_TV_ENTRY_LBL", tLbl, entryPrice,
                  StringFormat("ACT %s %s", isBuy ? "BUY" : "SELL", DoubleToString(entryPrice, _Digits)),
                  clrEntry);

   // 2. Red SL Risk Box + Solid Border + Label
   if(slPrice > 0.0)
   {{
      color clrSLFill = isBEDone ? C'25,65,85' : C'85,22,28';
      color clrSLLine = isBEDone ? C'77,208,225' : C'239,83,80';
      EAQ_SetTVRect("EAQ_OV_TV_SL_BOX", t1, entryPrice, t2, slPrice, clrSLFill);
      EAQ_SetTVLine("EAQ_OV_TV_SL_LINE", t1, t2, slPrice, clrSLLine, 2, STYLE_SOLID);
      string slTxt = isBEDone
                     ? StringFormat("BE SL %s", DoubleToString(slPrice, _Digits))
                     : (isBarCloseSL
                        ? StringFormat("%s-Close SL %s", tfName, DoubleToString(slPrice, _Digits))
                        : StringFormat("SL %s", DoubleToString(slPrice, _Digits)));
      EAQ_SetTVLabel("EAQ_OV_TV_SL_LBL", tLbl, slPrice, slTxt, clrSLLine);
   }}
   else
   {{
      ObjectDelete(0, "EAQ_OV_TV_SL_BOX");
      ObjectDelete(0, "EAQ_OV_TV_SL_LINE");
      ObjectDelete(0, "EAQ_OV_TV_SL_LBL");
   }}

   // 3. Green TP Reward Box + Solid Border + RR Label
   if(tpPrice > 0.0)
   {{
      color clrTPFill = C'16,74,56';
      color clrTPLine = C'38,166,154';
      EAQ_SetTVRect("EAQ_OV_TV_TP_BOX", t1, entryPrice, t2, tpPrice, clrTPFill);
      EAQ_SetTVLine("EAQ_OV_TV_TP_LINE", t1, t2, tpPrice, clrTPLine, 2, STYLE_SOLID);
      double rrVal = (riskDist > 0.0) ? (MathAbs(tpPrice - entryPrice) / riskDist) : 0.0;
      string tpTxt = (rrVal > 0.0)
                     ? StringFormat("TP %s (+%.1fR)", DoubleToString(tpPrice, _Digits), rrVal)
                     : StringFormat("TP %s", DoubleToString(tpPrice, _Digits));
      EAQ_SetTVLabel("EAQ_OV_TV_TP_LBL", tLbl, tpPrice, tpTxt, clrTPLine);
   }}
   else
   {{
      ObjectDelete(0, "EAQ_OV_TV_TP_BOX");
      ObjectDelete(0, "EAQ_OV_TV_TP_LINE");
      ObjectDelete(0, "EAQ_OV_TV_TP_LBL");
   }}
}}

//+------------------------------------------------------------------+
//| Manage Open Position: FriClose + BarClose VirtSL + BE + Trailing |
//| (Broker Hard Cap SL handles intrabar protection automatically)   |
//+------------------------------------------------------------------+
void ManageOpenPosition(bool isNewBar)
{{
   ulong ticket = 0;
   ENUM_POSITION_TYPE posType;
   double openPrice = 0, curSL = 0, curTP = 0;
   static ulong s_beTicket = 0;
   static bool  s_beDone   = false;
   static datetime s_lastTvDrawSec = 0;
   static double   s_lastTvSL      = -1.0;
   static double   s_lastTvTP      = -1.0;
   static ulong    s_lastTvTicket  = 0;

   if(!EAQ_HasOpenPosition(_Symbol, InpMagicNumber, ticket, posType, openPrice, curSL, curTP))
   {{
      g_virtSL       = 0.0;
      g_initRiskDist = 0.0;
      s_beTicket     = 0;
      s_beDone       = false;
      s_lastTvTicket = 0;
      s_lastTvSL     = -1.0;
      s_lastTvTP     = -1.0;
      EAQ_DrawVirtSLLine("EAQ_OV_", 0.0, false);
      EAQ_ClearTVPositionBox();

      // Process armed Stop/Limit Re-Entry after SL hit (1:1 Colab parity)
      if(InpUseStopReentry && g_reentryArmed)
      {{
         bool mktAllow = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
         bool friCut   = EAQ_IsFridayCutoff(InpFriCloseMin);
         if(!mktAllow || friCut)
         {{
            PrintFormat("[EAQ_REENTRY] SKIPPED: Market/Session blocked (mktAllow=%d friCut=%d)", (int)mktAllow, (int)friCut);
            g_reentryArmed = false;
            EAQ_CancelAllPending(_Symbol, InpMagicNumber);
            return;
         }}
         ulong pTk = 0; ENUM_ORDER_TYPE pType = ORDER_TYPE_BUY_STOP;
         if(EAQ_HasPendingOrder(_Symbol, InpMagicNumber, pTk, pType))
         {{
            PrintFormat("[EAQ_REENTRY] SKIPPED: Pending order #%I64u already exists (type=%d)", pTk, (int)pType);
            g_reentryArmed = false;
            return;
         }}
         ulong nowMs = EAQ_NowMs();
         if(nowMs >= g_reentryReadyMs)
         {{
            double todayPnL = EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber);
            if(InpMaxDailyLoss > 0.0 && todayPnL <= -InpMaxDailyLoss)
            {{
               PrintFormat("[EAQ_REENTRY] SKIPPED: Daily loss limit reached (todayPnL=%.2f <= -%.2f)", todayPnL, InpMaxDailyLoss);
               g_reentryArmed = false;
               return;
            }}
            double askNow   = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
            double bidNow   = SymbolInfoDouble(_Symbol, SYMBOL_BID);
            double stopDist = EAQ_GetStopLevelDist(_Symbol, InpMinStopLevelPts);
            double pPrc = NormalizeDouble(g_reentryPrice, _Digits);
            double pSL  = NormalizeDouble((g_reentryDir == 1) ? (pPrc - InpSLTightUSD) : (pPrc + InpSLTightUSD), _Digits);
            double pTP  = NormalizeDouble(g_reentryTP, _Digits);
            bool sent = false;
            if(g_reentryOrderMode == EAQ_ORDER_LIMIT)
            {{
               if(g_reentryDir == 1) sent = trade.BuyLimit(InpFixedLot, pPrc, _Symbol, pSL, pTP, ORDER_TIME_GTC, 0, "EAQ_ReEntry_LIMIT");
               else                  sent = trade.SellLimit(InpFixedLot, pPrc, _Symbol, pSL, pTP, ORDER_TIME_GTC, 0, "EAQ_ReEntry_LIMIT");
            }}
            else
            {{
               if(g_reentryDir == 1) sent = trade.BuyStop(InpFixedLot, pPrc, _Symbol, pSL, pTP, ORDER_TIME_GTC, 0, "EAQ_ReEntry_STOP");
               else                  sent = trade.SellStop(InpFixedLot, pPrc, _Symbol, pSL, pTP, ORDER_TIME_GTC, 0, "EAQ_ReEntry_STOP");
            }}
            if(sent)
               PrintFormat("[EAQ_REENTRY] PLACED %s_%s @ %.2f | SL=%.2f TP=%.2f | Bid=%.2f Ask=%.2f | ret=%u (%s)",
                           (g_reentryDir == 1 ? "BUY" : "SELL"),
                           (g_reentryOrderMode == EAQ_ORDER_LIMIT ? "LIMIT" : "STOP"),
                           pPrc, pSL, pTP, bidNow, askNow, trade.ResultRetcode(), trade.ResultRetcodeDescription());
            else
               PrintFormat("[EAQ_REENTRY] FAILED %s_%s @ %.2f | SL=%.2f TP=%.2f | Bid=%.2f Ask=%.2f | StopDist=%.3f | ret=%u (%s)",
                           (g_reentryDir == 1 ? "BUY" : "SELL"),
                           (g_reentryOrderMode == EAQ_ORDER_LIMIT ? "LIMIT" : "STOP"),
                           pPrc, pSL, pTP, bidNow, askNow, stopDist, trade.ResultRetcode(), trade.ResultRetcodeDescription());
            g_reentryArmed = false;
         }}
      }}
      return;
   }}

   if(ticket != s_beTicket)
   {{
      s_beTicket = ticket;
      s_beDone   = false;
   }}

   if(InpDrawIndicators && EAQ_IsVisualChart())
   {{
      bool isBarCloseSL = (InpSLOnBarClose && !InpUseStopReentry && !s_beDone && g_virtSL > 0.0);
      double dispSL     = isBarCloseSL ? g_virtSL : curSL;
      double dispRisk   = (g_initRiskDist > 0.0) ? g_initRiskDist : MathAbs(openPrice - dispSL);
      datetime nowDraw  = TimeCurrent();
      if(isNewBar || ticket != s_lastTvTicket || MathAbs(dispSL - s_lastTvSL) > _Point || MathAbs(curTP - s_lastTvTP) > _Point || nowDraw != s_lastTvDrawSec)
      {{
         datetime openTm = (datetime)PositionGetInteger(POSITION_TIME);
         EAQ_DrawTVPositionBox({tf_enum}, (posType == POSITION_TYPE_BUY), openTm, openPrice, dispSL, curTP, dispRisk, isBarCloseSL, s_beDone);
         s_lastTvTicket  = ticket;
         s_lastTvSL      = dispSL;
         s_lastTvTP      = curTP;
         s_lastTvDrawSec = nowDraw;
      }}
   }}

   if(!EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin))
      return;

   // 1. Friday Close Cutoff
   if(EAQ_IsFridayCutoff(InpFriCloseMin))
   {{
      trade.PositionClose(ticket);
      EAQ_CancelAllPending(_Symbol, InpMagicNumber);
      g_reentryArmed = false;
      s_beDone       = false;
      EAQ_ClearTVPositionBox();
      return;
   }}

   // 2. Soft Virtual SL on Bar Close (ONLY inside isNewBar, bypassed after BE/Trailing! 1:1 exec_numba.py)
   if(InpSLOnBarClose && !InpUseStopReentry && isNewBar && !s_beDone && g_virtSL > 0.0)
   {{
      if(EAQ_CheckBarCloseVirtSL(trade, _Symbol, {tf_enum}, InpMagicNumber, g_virtSL, InpSessionStartMin, InpSessionEndMin))
      {{
         g_virtSL       = 0.0;
         g_initRiskDist = 0.0;
         s_beDone       = false;
         EAQ_DrawVirtSLLine("EAQ_OV_", 0.0, false);
         EAQ_ClearTVPositionBox();
         return;
      }}
   }}

   double riskDist = (g_initRiskDist > 0.0) ? g_initRiskDist : MathAbs(openPrice - g_virtSL);
   double bid      = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask      = SymbolInfoDouble(_Symbol, SYMBOL_ASK);

   // 3. Optional Break-Even (moves virtual SL & broker SL when profit >= BETriggerR)
   if(InpBETriggerR > 0.0 && !s_beDone && riskDist > 0.0)
   {{
      double offset = InpBEOffsetPips * InpPipSize;
      if(posType == POSITION_TYPE_BUY && bid >= openPrice + riskDist * InpBETriggerR)
      {{
         double beSL = NormalizeDouble(openPrice + offset, _Digits);
         if(g_virtSL < beSL) g_virtSL = beSL;
         if(curSL < beSL)
         {{
            if(trade.PositionModify(ticket, beSL, curTP)) curSL = beSL;
         }}
         s_beDone = true;
      }}
      else if(posType == POSITION_TYPE_SELL && ask <= openPrice - riskDist * InpBETriggerR)
      {{
         double beSL = NormalizeDouble(openPrice - offset, _Digits);
         if(g_virtSL == 0.0 || g_virtSL > beSL) g_virtSL = beSL;
         if(curSL == 0.0 || curSL > beSL)
         {{
            if(trade.PositionModify(ticket, beSL, curTP)) curSL = beSL;
         }}
         s_beDone = true;
      }}
   }}

   // 4. Optional Positive Profit Trailing Stop (Default OFF: InpUseTrailing = false)
   if(InpUseTrailing && InpTrailStartR > 0.0 && InpTrailDistR > 0.0 && riskDist > 0.0)
   {{
      double tTrig = riskDist * InpTrailStartR;
      double tDist = riskDist * InpTrailDistR;
      double tStep = InpTrailStepPips * InpPipSize;
      if(posType == POSITION_TYPE_BUY && (bid - openPrice) >= tTrig)
      {{
         double candSL = NormalizeDouble(bid - tDist, _Digits);
         if(candSL >= openPrice && candSL >= curSL + tStep)
         {{
            if(g_virtSL < candSL) g_virtSL = candSL;
            if(trade.PositionModify(ticket, candSL, curTP)) s_beDone = true;
         }}
      }}
      else if(posType == POSITION_TYPE_SELL && (openPrice - ask) >= tTrig)
      {{
         double candSL = NormalizeDouble(ask + tDist, _Digits);
         if(candSL <= openPrice && (curSL == 0.0 || candSL <= curSL - tStep))
         {{
            if(g_virtSL == 0.0 || g_virtSL > candSL) g_virtSL = candSL;
            if(trade.PositionModify(ticket, candSL, curTP)) s_beDone = true;
         }}
      }}
   }}
}}"""


def _render_common_risk_inputs(params: Dict[str, Any], magic_default: int = 202601) -> str:
    fixed_lot     = float(_pget(params, ("InpFixedLot", "FIXED_LOT", "fixed_lot", "Lots"), 0.01))
    min_sl_usd    = float(_pget(params, ("InpMinSLUSD", "MIN_SL_USD", "min_sl_usd"), 1.0))
    max_sl_usd    = float(_pget(params, ("InpMaxSLUSD", "MAX_SL_USD", "HARD_SL_CAP", "hard_sl_cap_usd", "max_sl_usd"), 20.0))
    max_daily     = float(_pget(params, ("InpMaxDailyLoss", "MAX_DAILY_LOSS", "DAILY_LOSS_LIM", "daily_loss_limit"), 100.0))
    be_trig       = float(_pget(params, ("InpBETriggerR", "BE_TRIGGER_R", "be_trigger_r"), 0.0))
    be_off        = float(_pget(params, ("InpBEOffsetPips", "BE_OFFSET_PIPS", "be_offset_pips"), 0.0))
    use_trail     = bool(_pget(params, ("InpUseTrailing", "USE_TRAILING", "use_trailing"), False))
    trail_start_r = float(_pget(params, ("InpTrailStartR", "TRAIL_START_R", "trail_start_r"), 1.5))
    trail_dist_r  = float(_pget(params, ("InpTrailDistR", "TRAIL_DIST_R", "trail_dist_r"), 1.0))
    trail_step    = float(_pget(params, ("InpTrailStepPips", "TRAIL_STEP_PIPS", "trail_step_pips"), 1.0))
    sess_start    = int(_pget(params, ("InpSessionStartMin", "SESS_START_MIN", "session_start_min"), 65))
    sess_end      = int(_pget(params, ("InpSessionEndMin", "SESS_END_MIN", "session_end_min"), 1435))
    fri_close     = int(_pget(params, ("InpFriCloseMin", "FRI_CLOSE_MIN", "fri_close_min"), 1320))
    sl_bar_close  = bool(_pget(params, ("InpSLOnBarClose", "SL_ON_BAR_CLOSE", "sl_on_bar_close"), True))
    pip_size      = float(_pget(params, ("InpPipSize", "PIP_SIZE"), 0.1))
    magic         = int(_pget(params, ("InpMagicNumber", "MAGIC"), magic_default))
    slippage      = int(_pget(params, ("InpSlippagePoints", "SLIPPAGE"), 30))

    # Full MT5 Order Execution Modes, Stop Re-Entry, StopLevel, Commission & Swap
    sl_tight_raw  = _pget(params, ("InpSLTightUSD", "SL_TIGHT_USD", "sl_tight_usd"), None)
    use_stop_re   = bool(_pget(params, ("InpUseStopReentry", "USE_STOP_REENTRY", "use_stop_reentry"), False)) or (sl_tight_raw is not None and float(sl_tight_raw) > 0.0)
    sl_tight_usd  = float(sl_tight_raw) if sl_tight_raw is not None else 1.0
    reentry_dist  = float(_pget(params, ("InpReentryDist", "REENTRY_DIST", "reentry_dist"), 1.0))
    reentry_delay = int(_pget(params, ("InpReentryDelayMs", "REENTRY_DELAY_MS", "reentry_delay_ms"), 1000))
    entry_mode    = str(_pget(params, ("InpEntryOrderMode", "ENTRY_ORDER_MODE", "entry_mode"), "MARKET")).upper()
    entry_offset  = float(_pget(params, ("InpEntryOffsetUSD", "ENTRY_OFFSET_USD", "entry_offset_usd"), 0.0))
    reentry_mode  = str(_pget(params, ("InpReentryOrderMode", "REENTRY_ORDER_MODE", "reentry_mode"), "STOP")).upper()
    stop_lvl_pts  = float(_pget(params, ("InpMinStopLevelPts", "STOP_LEVEL_PTS", "stop_level_pts"), 0.0))
    comm_usd      = float(_pget(params, ("InpCommissionUSD", "COMMISSION_USD", "commission_usd"), 0.0))
    swap_long     = float(_pget(params, ("InpSwapLongPerLot", "SWAP_LONG", "swap_long_per_lot"), 0.0))
    swap_short    = float(_pget(params, ("InpSwapShortPerLot", "SWAP_SHORT", "swap_short_per_lot"), 0.0))

    return f"""//--- Break-Even, Trailing & Risk Management (1:1 Colab Parity)
input double        InpBETriggerR      = {be_trig:.2f};    // BE Trigger (R, 0=Off)
input double        InpBEOffsetPips    = {be_off:.2f};    // BE Offset (pips)
input bool          InpUseTrailing     = {_mql_bool(use_trail)};  // Positive Profit Trailing (Default OFF)
input double        InpTrailStartR     = {trail_start_r:.2f};    // Trailing Start Trigger (R)
input double        InpTrailDistR      = {trail_dist_r:.2f};    // Trailing Stop Distance (R)
input double        InpTrailStepPips   = {trail_step:.2f};    // Min Trailing Step (pips)
input double        InpFixedLot        = {fixed_lot:.2f};    // Fixed Lot Size
input double        InpMinSLUSD        = {min_sl_usd:.2f};    // Min Virtual SL Distance ($)
input double        InpMaxSLUSD        = {max_sl_usd:.2f};   // Broker Hard SL Cap ($)
input double        InpMaxDailyLoss    = {max_daily:.2f};  // Daily Loss Pause Limit ($)
input int           InpSessionStartMin = {sess_start};     // Session Start (min: 65 = 01:05)
input int           InpSessionEndMin   = {sess_end};   // Session End (min: 1435 = 23:55)
input int           InpFriCloseMin     = {fri_close};   // Friday Close (min: 1320 = 22:00)
input bool          InpSLOnBarClose    = {_mql_bool(sl_bar_close)};   // Soft Virtual SL on Bar Close
input double        InpPipSize         = {pip_size:.4g};    // Pip Size (XAUUSD = 0.1)
input long          InpMagicNumber     = {magic}; // Magic Number
input int           InpSlippagePoints  = {slippage};     // Max Deviation (points)

//--- MT5 Order Modes (MARKET/STOP/LIMIT), Stop Re-Entry, StopLevel & Cost Specs
input string        InpEntryOrderMode   = "{entry_mode}";  // Entry Mode: MARKET, STOP, LIMIT
input double        InpEntryOffsetUSD   = {entry_offset:.2f};    // Pending Entry Offset ($ price, STOP/LIMIT)
input bool          InpUseStopReentry   = {_mql_bool(use_stop_re)};  // Enable Tight SL + Pending Re-Entry
input string        InpReentryOrderMode = "{reentry_mode}";    // Re-Entry Mode: STOP (Buy/SellStop) or LIMIT
input double        InpSLTightUSD       = {sl_tight_usd:.2f};    // Tight Broker SL ($ price, StopReentry)
input double        InpReentryDist      = {reentry_dist:.2f};    // Re-Entry Price Distance ($ price)
input int           InpReentryDelayMs   = {reentry_delay};   // Re-Entry Delay after SL (ms)
input double        InpMinStopLevelPts  = {stop_lvl_pts:.1f};    // Extra StopLevel Buffer (points)
input double        InpCommissionUSD    = {comm_usd:.3f};   // Ref Commission/Trade ($, Parity Log)
input double        InpSwapLongPerLot   = {swap_long:.2f};    // Ref Swap Long/Lot/Day (Parity Log)
input double        InpSwapShortPerLot  = {swap_short:.2f};    // Ref Swap Short/Lot/Day (Parity Log)

//--- Visual Dashboard & On-Chart Indicators (Live / Visual Tester)
input bool          InpShowDashboard   = true;   // Show On-Chart Pro Dashboard
input bool          InpDrawIndicators  = true;   // Auto-Draw Strategy Indicators on Chart

//--- Telegram Alerts + Chart Screenshot (Auto-Disabled in Strategy Tester)
input bool          InpUseTelegram     = false;  // Enable Telegram Photo Alerts
input string        InpTgBotToken      = "";     // Telegram Bot Token
input string        InpTgChatID        = "";     // Telegram Chat ID
input bool          InpTgOnCondPass    = true;   // Send Photo when a Condition turns PASS
input bool          InpTgOnOpen        = true;   // Send Photo when Trade Opens
input bool          InpTgOnClose       = true;   // Send Photo when Trade Closes

//--- 1:1 Diagnostic Logger (Optional)
input string        InpDebugBarTime    = "";     // Debug Bar Time (e.g. "2026.11.02 01:15")
input int           InpDebugPadBars    = 1;      // Debug +/- Pad Bars"""


def _render_common_live_and_tg_block(ea_name: str, variant: str, tf_str: str) -> str:
    ea_lbl = f"{ea_name} {variant}"
    return f"""//+------------------------------------------------------------------+
//| Unified MT5 Entry Executor (Market / BuyStop / SellStop / Limit) |
//+------------------------------------------------------------------+
bool EAQ_ExecuteEntry(const bool isBuy, const double slDist, const double tpRR, const string cmt)
{{
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double stopDist = EAQ_GetStopLevelDist(_Symbol, InpMinStopLevelPts);
   double effSLDist = InpUseStopReentry ? InpSLTightUSD : slDist;
   if(effSLDist < stopDist)
   {{
      PrintFormat("[EAQ STOP_LEVEL] Entry skipped: SLDist=%.3f < StopLevel=%.3f", effSLDist, stopDist);
      return false;
   }}

   double tpDist = slDist * tpRR;
   bool ok = false;
   double entry = isBuy ? ask : bid;
   double virtSL = 0.0, hardSL = 0.0, tpPrc = 0.0;

   if(g_entryOrderMode == EAQ_ORDER_MARKET)
   {{
      virtSL = NormalizeDouble(isBuy ? (entry - effSLDist) : (entry + effSLDist), _Digits);
      hardSL = (InpSLOnBarClose && !InpUseStopReentry)
               ? EAQ_CalcHardCapSL(_Symbol, isBuy, entry, InpFixedLot, InpMaxSLUSD)
               : virtSL;
      tpPrc  = (tpDist > 0.0) ? NormalizeDouble(isBuy ? (entry + tpDist) : (entry - tpDist), _Digits) : 0.0;
      ok = isBuy
           ? trade.Buy(InpFixedLot, _Symbol, entry, hardSL, tpPrc, cmt)
           : trade.Sell(InpFixedLot, _Symbol, entry, hardSL, tpPrc, cmt);
   }}
   else
   {{
      double off = (InpEntryOffsetUSD > 0.0) ? InpEntryOffsetUSD : stopDist;
      if(g_entryOrderMode == EAQ_ORDER_STOP)
         entry = NormalizeDouble(isBuy ? (ask + off) : (bid - off), _Digits);
      else
         entry = NormalizeDouble(isBuy ? (ask - off) : (bid + off), _Digits);

      virtSL = NormalizeDouble(isBuy ? (entry - effSLDist) : (entry + effSLDist), _Digits);
      hardSL = (InpSLOnBarClose && !InpUseStopReentry)
               ? EAQ_CalcHardCapSL(_Symbol, isBuy, entry, InpFixedLot, InpMaxSLUSD)
               : virtSL;
      tpPrc  = (tpDist > 0.0) ? NormalizeDouble(isBuy ? (entry + tpDist) : (entry - tpDist), _Digits) : 0.0;

      if(g_entryOrderMode == EAQ_ORDER_STOP)
         ok = isBuy
              ? trade.BuyStop(InpFixedLot, entry, _Symbol, hardSL, tpPrc, ORDER_TIME_GTC, 0, cmt)
              : trade.SellStop(InpFixedLot, entry, _Symbol, hardSL, tpPrc, ORDER_TIME_GTC, 0, cmt);
      else
         ok = isBuy
              ? trade.BuyLimit(InpFixedLot, entry, _Symbol, hardSL, tpPrc, ORDER_TIME_GTC, 0, cmt)
              : trade.SellLimit(InpFixedLot, entry, _Symbol, hardSL, tpPrc, ORDER_TIME_GTC, 0, cmt);
   }}

   if(ok)
   {{
      g_virtSL         = virtSL;
      g_initRiskDist   = effSLDist;
      g_lastEntryDir   = isBuy ? 1 : -1;
      g_lastEntryPrice = entry;
      g_lastEntryTP    = tpPrc;
      if(InpTgOnOpen && g_tg.IsEnabled())
         g_tg.SendEventAlert(isBuy ? "OPEN_BUY" : "OPEN_SELL", "{ea_lbl}", _Symbol, "{tf_str}", "LIVE",
            StringFormat("%s (%s) %.2f lot @ %.2f | VirtSL: %.2f | HardSL: %.2f | TP: %.2f",
                         isBuy ? "BUY" : "SELL", InpEntryOrderMode, InpFixedLot, entry, virtSL, hardSL, tpPrc),
            EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber), InpMaxDailyLoss);
   }}
   return ok;
}}

//+------------------------------------------------------------------+
//| Live 1s Timer Refresh (Clock + Bid/Ask + Bal/Eq/Flt always live) |
//+------------------------------------------------------------------+
void OnTimer()
{{
   if(!InpShowDashboard || !EAQ_IsVisualChart()) return;
   ulong tk = 0; ENUM_POSITION_TYPE pt = POSITION_TYPE_BUY; double op = 0, sl = 0, tp = 0;
   bool hasPos = EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tk, pt, op, sl, tp);
   bool mktOK  = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
   bool friCut = EAQ_IsFridayCutoff(InpFriCloseMin);
   string stStr  = friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE");
   string posStr = hasPos ? ((pt == POSITION_TYPE_BUY) ? "BUY" : "SELL") : "FLAT";
   g_dash.RefreshLive(stStr, posStr);
}}

//+------------------------------------------------------------------+
//| Edge-Triggered Condition PASS -> Telegram + Chart Screenshot     |
//+------------------------------------------------------------------+
void EAQ_CheckAndNotifyCondPass(
   const string stStr,
   const string b1, const bool bOk1,
   const string b2, const bool bOk2,
   const string b3, const bool bOk3,
   const string s1, const bool sOk1,
   const string s2, const bool sOk2,
   const string s3, const bool sOk3,
   const double todayPnL
)
{{
   static bool s_inited = false;
   static bool pB1 = false, pB2 = false, pB3 = false;
   static bool pS1 = false, pS2 = false, pS3 = false;

   if(!s_inited)
   {{
      pB1 = bOk1; pB2 = bOk2; pB3 = bOk3;
      pS1 = sOk1; pS2 = sOk2; pS3 = sOk3;
      s_inited = true;
      return;
   }}

   if(InpTgOnCondPass && g_tg.IsEnabled())
   {{
      string newlyPassed = "";
      if(!pB1 && bOk1) newlyPassed += "BUY "  + b1 + "\\n";
      if(!pB2 && bOk2) newlyPassed += "BUY "  + b2 + "\\n";
      if(!pB3 && bOk3) newlyPassed += "BUY "  + b3 + "\\n";
      if(!pS1 && sOk1) newlyPassed += "SELL " + s1 + "\\n";
      if(!pS2 && sOk2) newlyPassed += "SELL " + s2 + "\\n";
      if(!pS3 && sOk3) newlyPassed += "SELL " + s3 + "\\n";

      if(StringLen(newlyPassed) > 0)
         g_tg.SendEventAlert("COND_PASS", "{ea_lbl}", _Symbol, "{tf_str}", stStr, newlyPassed, todayPnL, InpMaxDailyLoss);
   }}

   pB1 = bOk1; pB2 = bOk2; pB3 = bOk3;
   pS1 = sOk1; pS2 = sOk2; pS3 = sOk3;
}}

//+------------------------------------------------------------------+
//| Trade Close Auto-Detector -> Stop Re-Entry Arm + Telegram Alert  |
//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction &trans, const MqlTradeRequest &request, const MqlTradeResult &result)
{{
   if(trans.type != TRADE_TRANSACTION_DEAL_ADD || trans.deal == 0) return;
   if(!HistoryDealSelect(trans.deal)) return;
   if(HistoryDealGetString(trans.deal, DEAL_SYMBOL) != _Symbol) return;
   if(!EAQ_IsOurDeal(trans.deal, InpMagicNumber)) return;
   if(!HistoryDealSelect(trans.deal)) return; // re-select after HistorySelectByPosition

   ENUM_DEAL_ENTRY entry = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(trans.deal, DEAL_ENTRY);
   if(entry != DEAL_ENTRY_OUT && entry != DEAL_ENTRY_INOUT) return;

   double pnl    = HistoryDealGetDouble(trans.deal, DEAL_PROFIT)
                 + HistoryDealGetDouble(trans.deal, DEAL_SWAP)
                 + HistoryDealGetDouble(trans.deal, DEAL_COMMISSION);
   double price  = HistoryDealGetDouble(trans.deal, DEAL_PRICE);
   double vol    = HistoryDealGetDouble(trans.deal, DEAL_VOLUME);
   long   reason = HistoryDealGetInteger(trans.deal, DEAL_REASON);

   // Arm Pending Stop/Limit Re-Entry after SL hit (1:1 Colab parity)
   if(InpUseStopReentry)
   {{
      if(g_lastEntryDir == 0)
      {{
         PrintFormat("[EAQ_REENTRY] SKIP ARM: g_lastEntryDir==0 (deal #%I64u reason=%I64d)", trans.deal, reason);
      }}
      else if(reason == DEAL_REASON_SL)
      {{
         g_reentryArmed = true;
         g_reentryDir   = g_lastEntryDir;
         if(g_reentryOrderMode == EAQ_ORDER_LIMIT)
            g_reentryPrice = price - g_lastEntryDir * InpReentryDist;
         else
            g_reentryPrice = (MathAbs(InpReentryDist - InpSLTightUSD) < 1e-6)
                             ? g_lastEntryPrice
                             : (price + g_lastEntryDir * InpReentryDist);
         g_reentryTP      = g_lastEntryTP;
         g_reentryReadyMs = EAQ_NowMs() + (ulong)MathMax(0, InpReentryDelayMs);
         PrintFormat("[EAQ_REENTRY] ARMED %s_%s @ %.2f | TP=%.2f | SL_Exit=%.2f | Delay=%dms (nowMs=%I64u readyMs=%I64u)",
                     (g_reentryDir == 1 ? "BUY" : "SELL"),
                     (g_reentryOrderMode == EAQ_ORDER_LIMIT ? "LIMIT" : "STOP"),
                     g_reentryPrice, g_reentryTP, price, InpReentryDelayMs, EAQ_NowMs(), g_reentryReadyMs);
      }}
      else if(reason == DEAL_REASON_TP)
      {{
         g_reentryArmed = false;
         EAQ_CancelAllPending(_Symbol, InpMagicNumber);
         PrintFormat("[EAQ_REENTRY] DISARMED on TP (deal #%I64u @ %.2f)", trans.deal, price);
      }}
      else
      {{
         PrintFormat("[EAQ_REENTRY] NOT ARMED: close reason=%I64d (not DEAL_REASON_SL=%d)", reason, DEAL_REASON_SL);
      }}
   }}

   if(!InpTgOnClose || !g_tg.IsEnabled()) return;
   string rsnStr = (reason == DEAL_REASON_TP) ? "TP" : ((reason == DEAL_REASON_SL) ? "SL" : "CLOSE");
   bool mktOK  = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
   bool friCut = EAQ_IsFridayCutoff(InpFriCloseMin);
   string stStr = friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE");
   double todayPnL = EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber);
   string det = StringFormat("Closed %.2f lot @ %.2f | Reason: %s | Deal PnL: %+.2f USD (incl. Swap/Comm)", vol, price, rsnStr, pnl);
   g_tg.SendEventAlert("CLOSE_" + rsnStr, "{ea_lbl}", _Symbol, "{tf_str}", stStr, det, todayPnL, InpMaxDailyLoss);
}}"""


# ==============================================================================
# 4. PRESET GENERATORS
# ==============================================================================
def _gen_bbwidth_adx(ea_name: str, variant: str, symbol: str, tf_str: str, params: Dict[str, Any]) -> str:
    tf_enum = _mql_tf(tf_str)
    bb_buy  = str(_pget(params, ("InpBBBuyCond", "BB_BUY_COND", "bb_buy_cond"), "CROSS_UP"))
    bb_sell = str(_pget(params, ("InpBBSellCond", "BB_SELL_COND", "bb_sell_cond"), "CROSS_DOWN"))
    adx_c   = str(_pget(params, ("InpADXCond", "ADX_COND", "adx_cond"), "ABOVE"))

    bb_p    = int(_pget(params, ("InpBBPeriod", "BB_PERIOD", "bb_period"), 20))
    bb_std  = float(_pget(params, ("InpBBStd", "BB_STD", "bb_std"), 2.0))
    bbw_ma  = int(_pget(params, ("InpBBWMaPeriod", "BBW_MA_PERIOD", "bbw_ma_period"), 50))
    sq_mult = float(_pget(params, ("InpBBWSqueezeMult", "BBW_SQUEEZE_MULT", "sq_mult"), 2.0))
    sq_lb   = int(_pget(params, ("InpBBWSqueezeLB", "BBW_SQUEEZE_LB", "sq_lb"), 15))
    adx_p   = int(_pget(params, ("InpADXPeriod", "ADX_PERIOD", "adx_period"), 14))
    adx_min = float(_pget(params, ("InpADXMin", "ADX_MIN", "adx_min"), 20.0))
    atr_p   = int(_pget(params, ("InpATRPeriod", "ATR_PERIOD", "atr_period"), 14))
    sl_mult = float(_pget(params, ("InpSLATRMult", "SL_ATR_MULT", "sl_atr_mult"), 1.5))
    tp_rr   = float(_pget(params, ("InpTPRR", "TP_RR", "tp_rr"), 3.0))
    warmup  = int(_pget(params, ("InpWarmupBars", "WARMUP_BARS"), 100))

    risk_inputs = _render_common_risk_inputs(params, magic_default=202636)
    manage_fn   = _render_common_manage_block(tf_enum)
    live_tg_fn  = _render_common_live_and_tg_block(ea_name, variant, tf_str)

    return f"""//+------------------------------------------------------------------+
//|  {ea_name}_{variant}.mq5
//|  Auto-Generated by ea_core.mq5_gen (1:1 Colab Parity & Validator)|
//|  Symbol: {symbol} | TF: {tf_str} | Preset: bbwidth_adx
//+------------------------------------------------------------------+
#property copyright "nguyentrict2021 / ea-quant-core"
#property version   "1.00"
#property strict

#define EAQ_STRICT_WILDER_ADX
#include <EAQuant\\RiskGuard.mqh>
#include <EAQuant\\Indicators.mqh>
#include <EAQuant\\Dashboard.mqh>
#include <EAQuant\\TelegramNotifier.mqh>

//--- Modular Signal Conditions (MUST be input string + EAQ_ParseCond)
input string        InpBBBuyCond       = {_mql_str(bb_buy)};   // BB Buy Condition
input string        InpBBSellCond      = {_mql_str(bb_sell)}; // BB Sell Condition
input string        InpADXCond         = {_mql_str(adx_c)};      // ADX Condition

//--- Strategy Parameters ({variant})
input int           InpBBPeriod        = {bb_p};      // BB Period
input double        InpBBStd           = {bb_std:.4g};    // BB Deviation (Std)
input int           InpBBWMaPeriod     = {bbw_ma};      // BB Width MA Period
input double        InpBBWSqueezeMult  = {sq_mult:.4g};    // BBW Squeeze Multiplier
input int           InpBBWSqueezeLB    = {sq_lb};      // BBW Squeeze Lookback (bars)
input int           InpADXPeriod       = {adx_p};      // ADX Period (Wilder)
input double        InpADXMin          = {adx_min:.4g};   // ADX Minimum Level
input int           InpATRPeriod       = {atr_p};      // ATR Period
input double        InpSLATRMult       = {sl_mult:.4g};    // SL ATR Multiplier
input double        InpTPRR            = {tp_rr:.4g};    // TP Risk:Reward Ratio
input int           InpWarmupBars      = {warmup};     // Warmup Bars

{risk_inputs}

CEAQTrade        trade;
CEAQProDashboard  g_dash;
CTelegramNotifier g_tg;
int       hBB  = INVALID_HANDLE;
int       hADX = INVALID_HANDLE;
int       hATR = INVALID_HANDLE;
int       g_bbBuyMode  = EAQ_COND_OFF;
int       g_bbSellMode = EAQ_COND_OFF;
int       g_adxMode    = EAQ_COND_OFF;
datetime  g_lastBarTime = 0;
double    g_virtSL       = 0.0;
double    g_initRiskDist = 0.0;

//--- Backward-compatible MT5 Order Mode & StopLevel helpers (compiles on BOTH old & new RiskGuard.mqh)
#ifndef EAQ_RISKGUARD_V2_PENDING
enum ENUM_EAQ_ORDER_MODE
{{
   EAQ_ORDER_MARKET = 0,
   EAQ_ORDER_STOP   = 1,
   EAQ_ORDER_LIMIT  = 2
}};
ENUM_EAQ_ORDER_MODE EAQ_ParseOrderMode(const string raw)
{{
   string s = raw;
   int barPos = StringFind(s, "||");
   if(barPos >= 0) s = StringSubstr(s, 0, barPos);
   StringTrimLeft(s); StringTrimRight(s); StringToUpper(s);
   if(s == "STOP"  || s == "BUY_STOP"  || s == "SELL_STOP"  || s == "1") return EAQ_ORDER_STOP;
   if(s == "LIMIT" || s == "BUY_LIMIT" || s == "SELL_LIMIT" || s == "2") return EAQ_ORDER_LIMIT;
   return EAQ_ORDER_MARKET;
}}
bool EAQ_HasPendingOrder(const string sym, const long magic, ulong &outTicket, ENUM_ORDER_TYPE &outType)
{{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      outTicket = tk;
      outType   = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      return true;
   }}
   return false;
}}
void EAQ_LogBrokerSpecs(const string sym)
{{
   PrintFormat("[EAQ BROKER SPECS] %s | StopLevel=%d pts | FreezeLevel=%d pts | SwapLong=%.2f | SwapShort=%.2f | Swap3Day=%d | ContractSize=%.1f",
               sym,
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL),
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL),
               SymbolInfoDouble(sym, SYMBOL_SWAP_LONG),
               SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT),
               (int)SymbolInfoInteger(sym, SYMBOL_SWAP_ROLLOVER3DAYS),
               SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE));
}}
#endif

double EAQ_GetStopLevelDist(const string sym, const double extraStopPts = 0.0)
{{
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   if(pt <= 0.0) pt = _Point;
   double bStop   = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL);
   double bFreeze = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL);
   return MathMax(MathMax(bStop, bFreeze), extraStopPts) * pt;
}}

int EAQ_CancelAllPending(const string sym, const long magic)
{{
   if(!EAQ_IsMarketTradeAllowed(sym, InpSessionStartMin, InpSessionEndMin))
      return 0;
   int deleted = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      if(trade.OrderDelete(tk))
         deleted++;
   }}
   return deleted;
}}

//--- MT5 Order Mode & Stop Re-Entry State Globals (MUST be declared BEFORE OnInit)
ENUM_EAQ_ORDER_MODE g_entryOrderMode   = EAQ_ORDER_MARKET;
ENUM_EAQ_ORDER_MODE g_reentryOrderMode = EAQ_ORDER_STOP;
bool                g_reentryArmed     = false;
int                 g_reentryDir       = 0;
double              g_reentryPrice     = 0.0;
double              g_reentryTP        = 0.0;
ulong               g_reentryReadyMs   = 0;
int                 g_lastEntryDir     = 0;
double              g_lastEntryPrice   = 0.0;
double              g_lastEntryTP      = 0.0;

//+------------------------------------------------------------------+
//| Helper: Current tick timestamp in ms (works in Tester AND Live!) |
//+------------------------------------------------------------------+
ulong EAQ_NowMs()
{{
   MqlTick tk;
   if(SymbolInfoTick(_Symbol, tk) && tk.time_msc > 0)
      return (ulong)tk.time_msc;
   return (ulong)TimeCurrent() * 1000;
}}

//+------------------------------------------------------------------+
//| Helper: Check if closing deal belongs to this EA (SL/TP safe!)   |
//| MT5 server-side SL/TP deals often have DEAL_MAGIC == 0, so we    |
//| verify the opening DEAL_ENTRY_IN of the same DEAL_POSITION_ID.   |
//+------------------------------------------------------------------+
bool EAQ_IsOurDeal(const ulong dealTicket, const long magic)
{{
   if(HistoryDealGetInteger(dealTicket, DEAL_MAGIC) == magic)
      return true;
   long posId = HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);
   if(posId <= 0) return false;
   if(!HistorySelectByPosition(posId)) return false;
   int total = HistoryDealsTotal();
   for(int i = 0; i < total; i++)
   {{
      ulong tk = HistoryDealGetTicket(i);
      if(tk == 0) continue;
      ENUM_DEAL_ENTRY en = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(tk, DEAL_ENTRY);
      if((en == DEAL_ENTRY_IN || en == DEAL_ENTRY_INOUT) && HistoryDealGetInteger(tk, DEAL_MAGIC) == magic)
         return true;
   }}
   return false;
}}

//+------------------------------------------------------------------+
int OnInit()
{{
   g_bbBuyMode  = EAQ_ParseCond(InpBBBuyCond,  true);
   g_bbSellMode = EAQ_ParseCond(InpBBSellCond, true);
   g_adxMode    = EAQ_ParseCond(InpADXCond,    true);
   if(g_bbBuyMode < 0 || g_bbSellMode < 0 || g_adxMode < 0)
      return INIT_PARAMETERS_INCORRECT;

   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetDeviationInPoints(InpSlippagePoints);
   g_entryOrderMode   = EAQ_ParseOrderMode(InpEntryOrderMode);
   g_reentryOrderMode = EAQ_ParseOrderMode(InpReentryOrderMode);
   EAQ_LogBrokerSpecs(_Symbol);
   trade.ConfigureGuard(InpMaxSLUSD, (InpSLOnBarClose && !InpUseStopReentry), {tf_enum}, InpSessionStartMin, InpSessionEndMin, InpFriCloseMin, 10, true);

   hBB  = iBands(_Symbol, {tf_enum}, InpBBPeriod, 0, InpBBStd, PRICE_CLOSE);
   hADX = iADXWilder(_Symbol, {tf_enum}, InpADXPeriod);
   hATR = iATR(_Symbol, {tf_enum}, InpATRPeriod);

   if(hBB == INVALID_HANDLE || hADX == INVALID_HANDLE || hATR == INVALID_HANDLE)
   {{
      Print("[ERROR] Failed to create indicator handles.");
      return INIT_FAILED;
   }}
   if(InpDrawIndicators)
   {{
      EAQ_ChartAddIndicator(hBB,  0);
      EAQ_ChartAddIndicator(hADX, 1);
      EAQ_ChartAddIndicator(hATR, 2);
   }}
   g_dash.Init("EAQ_PRO_", StringFormat("{ea_name} {variant} | %s {tf_str} [Fixed %.2f]", _Symbol, InpFixedLot), InpShowDashboard);
   g_tg.Init(InpTgBotToken, InpTgChatID, InpUseTelegram);
   if(EAQ_IsVisualChart()) EventSetTimer(1);
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   EventKillTimer();
   g_dash.Destroy();
   ObjectsDeleteAll(0, "EAQ_OV_");
   if(hBB  != INVALID_HANDLE) IndicatorRelease(hBB);
   if(hADX != INVALID_HANDLE) IndicatorRelease(hADX);
   if(hATR != INVALID_HANDLE) IndicatorRelease(hATR);
}}

void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
{{
   g_dash.OnChartEvent(id, sparam);
}}

{live_tg_fn}

{manage_fn}

//+------------------------------------------------------------------+
void OnTick()
{{
   datetime barTime = iTime(_Symbol, {tf_enum}, 0);
   bool isNewBar = (barTime != g_lastBarTime);

   ManageOpenPosition(isNewBar);
   if(!isNewBar)
   {{
      if(InpShowDashboard && EAQ_IsVisualChart())
      {{
         static datetime s_lastUiTs = 0;
         datetime nowTs = TimeCurrent();
         if(nowTs != s_lastUiTs) {{ s_lastUiTs = nowTs; g_dash.RefreshLive(); }}
      }}
      return;
   }}
   if(iBars(_Symbol, {tf_enum}) < InpWarmupBars + InpBBWMaPeriod + InpBBWSqueezeLB + 5) return;

   ulong tk = 0; ENUM_POSITION_TYPE pt = POSITION_TYPE_BUY; double op = 0, sl = 0, tp = 0;
   bool hasPos = EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tk, pt, op, sl, tp);
   bool mktOK  = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
   bool friCut = EAQ_IsFridayCutoff(InpFriCloseMin);
   double todayPnL = EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber);

   double bbMid1 = 0, bbUp1 = 0, bbLo1 = 0, bbMid2 = 0, bbUp2 = 0, bbLo2 = 0, bbw1 = 0, bbw2 = 0;
   bool bbwExpanding = false, recentSqueeze = false;
   if(!EAQ_CalcBBWSqueeze(hBB, InpBBWMaPeriod, InpBBWSqueezeMult, InpBBWSqueezeLB,
                          bbMid1, bbUp1, bbLo1, bbMid2, bbUp2, bbLo2, bbw1, bbw2,
                          bbwExpanding, recentSqueeze))
      return;

   double adxBuf[], atrBuf[];
   ArraySetAsSeries(adxBuf, true);
   ArraySetAsSeries(atrBuf, true);
   if(CopyBuffer(hADX, 0, 1, 3, adxBuf) < 3) return;
   if(CopyBuffer(hATR, 0, 1, 2, atrBuf) < 2) return;
   g_lastBarTime = barTime;

   bool adxLevelOK = EAQ_EvalCond(adxBuf[0], InpADXMin, adxBuf[1], InpADXMin, g_adxMode);
   bool adxRising  = (adxBuf[0] > adxBuf[1]);
   bool adxAllOK   = (adxLevelOK && adxRising);

   double o1 = iOpen(_Symbol, {tf_enum}, 1);
   double c1 = iClose(_Symbol, {tf_enum}, 1);
   double c2 = iClose(_Symbol, {tf_enum}, 2);
   double l1 = iLow(_Symbol, {tf_enum}, 1),  l2 = iLow(_Symbol, {tf_enum}, 2);
   double h1 = iHigh(_Symbol, {tf_enum}, 1), h2 = iHigh(_Symbol, {tf_enum}, 2);

   bool bbBuyOK  = EAQ_EvalCond(c1, bbUp1, c2, bbUp2, g_bbBuyMode,  l1, l2, h1, h2);
   bool bbSellOK = EAQ_EvalCond(c1, bbLo1, c2, bbLo2, g_bbSellMode, l1, l2, h1, h2);
   bool sqzExpOK = (recentSqueeze && bbwExpanding);

   bool buySig  = sqzExpOK && adxAllOK && bbBuyOK  && (c1 > o1);
   bool sellSig = sqzExpOK && adxAllOK && bbSellOK && (c1 < o1);

   double slDist = atrBuf[0] * InpSLATRMult;
   double minPriceDist = EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMinSLUSD);
   double maxPriceDist = EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMaxSLUSD);
   if(minPriceDist > 0.0 && slDist < minPriceDist) slDist = minPriceDist;
   if(maxPriceDist > 0.0 && slDist > maxPriceDist) slDist = maxPriceDist;

   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);

   if(InpShowDashboard && EAQ_IsVisualChart())
   {{
      string stStr = friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE");
      string cfgStr = StringFormat("Config: FriCut %02d:%02d | Trail:%s", InpFriCloseMin/60, InpFriCloseMin%60, InpUseTrailing ? "ON" : "OFF");
      string posStr = hasPos ? ((pt == POSITION_TYPE_BUY) ? "BUY" : "SELL") : "FLAT";
      string lastStr = buySig ? "BUY_SIG" : (sellSig ? "SELL_SIG" : "SCANNING");
      g_dash.Update(
         InpFixedLot, InpMagicNumber, stStr, cfgStr,
         "BUY CONDITIONS (BBW + ADX + BB_UP)",
         StringFormat("[1]SQZ: %s | BBW:%.5f Exp:%s Sqz:%s", sqzExpOK ? "PASS" : "WAIT", bbw1, bbwExpanding ? "Y" : "N", recentSqueeze ? "Y" : "N"), sqzExpOK,
         StringFormat("[2]ADX: %s | ADX:%.2f->%.2f (Min:%.1f)", adxAllOK ? "PASS" : "WAIT", adxBuf[1], adxBuf[0], InpADXMin), adxAllOK,
         StringFormat("[3]BB : %s | C1:%.2f vs Up:%.2f (%s)", (bbBuyOK && c1 > o1) ? "PASS" : "WAIT", c1, bbUp1, InpBBBuyCond), (bbBuyOK && c1 > o1),
         StringFormat("Ent %.2f | VirtSL %.2f | TP %.2f", ask, ask - slDist, ask + slDist * InpTPRR),
         "SELL CONDITIONS (BBW + ADX + BB_LO)",
         StringFormat("[1]SQZ: %s | BBW:%.5f Exp:%s Sqz:%s", sqzExpOK ? "PASS" : "WAIT", bbw1, bbwExpanding ? "Y" : "N", recentSqueeze ? "Y" : "N"), sqzExpOK,
         StringFormat("[2]ADX: %s | ADX:%.2f->%.2f (Min:%.1f)", adxAllOK ? "PASS" : "WAIT", adxBuf[1], adxBuf[0], InpADXMin), adxAllOK,
         StringFormat("[3]BB : %s | C1:%.2f vs Lo:%.2f (%s)", (bbSellOK && c1 < o1) ? "PASS" : "WAIT", c1, bbLo1, InpBBSellCond), (bbSellOK && c1 < o1),
         StringFormat("Ent %.2f | VirtSL %.2f | TP %.2f", bid, bid + slDist, bid - slDist * InpTPRR),
         StringFormat("Close > BB_Up(%.2f) & ADX>%.0f Rising", bbUp1, InpADXMin),
         StringFormat("Close < BB_Lo(%.2f) & ADX>%.0f Rising", bbLo1, InpADXMin),
         todayPnL, InpMaxDailyLoss, posStr, lastStr, atrBuf[0]
      );
   }}
   EAQ_CheckAndNotifyCondPass(
      friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE"),
      StringFormat("[1]SQZ BBW=%.5f", bbw1), sqzExpOK,
      StringFormat("[2]ADX %.2f>%.1f", adxBuf[0], InpADXMin), adxAllOK,
      StringFormat("[3]BB_UP C1=%.2f>%.2f", c1, bbUp1), (bbBuyOK && c1 > o1),
      StringFormat("[1]SQZ BBW=%.5f", bbw1), sqzExpOK,
      StringFormat("[2]ADX %.2f>%.1f", adxBuf[0], InpADXMin), adxAllOK,
      StringFormat("[3]BB_LO C1=%.2f<%.2f", c1, bbLo1), (bbSellOK && c1 < o1),
      todayPnL
   );

   if(hasPos || !mktOK || friCut) return;
   if(InpMaxDailyLoss > 0.0 && todayPnL <= -InpMaxDailyLoss) return;

   if(EAQ_ShouldDebugBar(iTime(_Symbol, {tf_enum}, 1), InpDebugBarTime, InpDebugPadBars, {tf_enum}))
   {{
      PrintFormat("[EAQ_DBG] bar1=%s | c1=%.2f o1=%.2f | bbUp1=%.2f bbLo1=%.2f | bbw1=%.6f exp=%d sq=%d | adx1=%.2f adx2=%.2f ok=%d | buy=%d sell=%d",
                  TimeToString(iTime(_Symbol, {tf_enum}, 1), TIME_DATE|TIME_MINUTES),
                  c1, o1, bbUp1, bbLo1, bbw1, (int)bbwExpanding, (int)recentSqueeze,
                  adxBuf[0], adxBuf[1], (int)adxAllOK, (int)buySig, (int)sellSig);
   }}

   // Cancel stale pending order on new bar if signal turned off/flipped (1:1 Colab parity)
   int curSigDir = buySig ? 1 : (sellSig ? -1 : 0);
   if((InpUseStopReentry || g_entryOrderMode != EAQ_ORDER_MARKET) && (curSigDir != g_lastEntryDir))
   {{
      int _nCanc = EAQ_CancelAllPending(_Symbol, InpMagicNumber);
      if(_nCanc > 0 || g_reentryArmed)
         PrintFormat("[EAQ_REENTRY] CANCELED on new bar (curSig=%d != lastDir=%d | deletedPending=%d | wasArmed=%d)",
                     curSigDir, g_lastEntryDir, _nCanc, (int)g_reentryArmed);
      g_reentryArmed = false;
   }}
   ulong _pTk = 0; ENUM_ORDER_TYPE _pTp = ORDER_TYPE_BUY_STOP;
   if(EAQ_HasPendingOrder(_Symbol, InpMagicNumber, _pTk, _pTp)) return;

   if(!buySig && !sellSig) return;

   if(buySig)
      EAQ_ExecuteEntry(true, slDist, InpTPRR, {_mql_str(variant)});
   else if(sellSig)
      EAQ_ExecuteEntry(false, slDist, InpTPRR, {_mql_str(variant)});
}}
"""


def _gen_vwap_ema_retest(ea_name: str, variant: str, symbol: str, tf_str: str, params: Dict[str, Any]) -> str:
    tf_enum   = _mql_tf(tf_str)
    ema_p     = int(_pget(params, ("InpEMAPeriod", "EMA_PERIOD", "ema_period"), 50))
    atr_p     = int(_pget(params, ("InpATRPeriod", "ATR_PERIOD", "atr_period"), 14))
    vol_p     = int(_pget(params, ("InpVolSMAPeriod", "VOL_SMA_PERIOD"), 20))
    vol_mult  = float(_pget(params, ("InpVolMult", "VOL_MULT", "vol_mult"), 1.0))
    swing_lb  = int(_pget(params, ("InpSwingLB", "SWING_LB", "swing_lb"), 10))
    sl_buf    = float(_pget(params, ("InpSLATRBuf", "SL_ATR_BUF", "sl_atr_buf"), 0.25))
    tp_rr     = float(_pget(params, ("InpTPRR", "TP_RR", "tp_rr"), 2.0))
    trend_b   = str(_pget(params, ("InpTrendBuyCond", "TREND_BUY_COND"), "ABOVE"))
    trend_s   = str(_pget(params, ("InpTrendSellCond", "TREND_SELL_COND"), "BELOW"))
    vwap_b    = str(_pget(params, ("InpVWAPBuyCond", "VWAP_BUY_COND"), "TOUCH_UP"))
    vwap_s    = str(_pget(params, ("InpVWAPSellCond", "VWAP_SELL_COND"), "TOUCH_DOWN"))
    ema_b     = str(_pget(params, ("InpEMABuyCond", "EMA_BUY_COND"), "ABOVE"))
    ema_s     = str(_pget(params, ("InpEMASellCond", "EMA_SELL_COND"), "BELOW"))

    risk_inputs = _render_common_risk_inputs(params, magic_default=202650)
    manage_fn   = _render_common_manage_block(tf_enum)
    live_tg_fn  = _render_common_live_and_tg_block(ea_name, variant, tf_str)

    return f"""//+------------------------------------------------------------------+
//|  {ea_name}_{variant}.mq5
//|  Auto-Generated by ea_core.mq5_gen (1:1 Colab Parity & Validator)|
//|  Symbol: {symbol} | TF: {tf_str} | Preset: vwap_ema_retest
//+------------------------------------------------------------------+
#property copyright "nguyentrict2021 / ea-quant-core"
#property version   "1.00"
#property strict

#define EAQ_STRICT_WILDER_ADX
#include <EAQuant\\RiskGuard.mqh>
#include <EAQuant\\Indicators.mqh>
#include <EAQuant\\Dashboard.mqh>
#include <EAQuant\\TelegramNotifier.mqh>

//--- Modular Signal Conditions (input string + EAQ_ParseCond)
input string        InpTrendBuyCond    = {_mql_str(trend_b)};    // VWAP vs EMA Buy Cond
input string        InpTrendSellCond   = {_mql_str(trend_s)};    // VWAP vs EMA Sell Cond
input string        InpVWAPBuyCond     = {_mql_str(vwap_b)}; // Close vs VWAP Buy Cond
input string        InpVWAPSellCond    = {_mql_str(vwap_s)}; // Close vs VWAP Sell Cond
input string        InpEMABuyCond      = {_mql_str(ema_b)};    // Close vs EMA Buy Cond
input string        InpEMASellCond     = {_mql_str(ema_s)};    // Close vs EMA Sell Cond

//--- Strategy Parameters ({variant})
input int           InpEMAPeriod       = {ema_p};      // EMA Period
input int           InpATRPeriod       = {atr_p};      // ATR Period
input int           InpVolSMAPeriod    = {vol_p};      // Volume SMA Period
input double        InpVolMult         = {vol_mult:.4g};    // Volume Multiplier
input int           InpSwingLB         = {swing_lb};      // Swing Lookback (bars)
input double        InpSLATRBuf        = {sl_buf:.4g};   // SL ATR Buffer
input double        InpTPRR            = {tp_rr:.4g};    // TP Risk:Reward Ratio

{risk_inputs}

CEAQTrade        trade;
CEAQProDashboard  g_dash;
CTelegramNotifier g_tg;
int       hEMA = INVALID_HANDLE;
int       hATR = INVALID_HANDLE;
int       g_trBuy = 0, g_trSell = 0, g_vwBuy = 0, g_vwSell = 0, g_emBuy = 0, g_emSell = 0;
datetime  g_lastBarTime = 0;
double    g_virtSL       = 0.0;
double    g_initRiskDist = 0.0;

//--- Backward-compatible MT5 Order Mode & StopLevel helpers (compiles on BOTH old & new RiskGuard.mqh)
#ifndef EAQ_RISKGUARD_V2_PENDING
enum ENUM_EAQ_ORDER_MODE
{{
   EAQ_ORDER_MARKET = 0,
   EAQ_ORDER_STOP   = 1,
   EAQ_ORDER_LIMIT  = 2
}};
ENUM_EAQ_ORDER_MODE EAQ_ParseOrderMode(const string raw)
{{
   string s = raw;
   int barPos = StringFind(s, "||");
   if(barPos >= 0) s = StringSubstr(s, 0, barPos);
   StringTrimLeft(s); StringTrimRight(s); StringToUpper(s);
   if(s == "STOP"  || s == "BUY_STOP"  || s == "SELL_STOP"  || s == "1") return EAQ_ORDER_STOP;
   if(s == "LIMIT" || s == "BUY_LIMIT" || s == "SELL_LIMIT" || s == "2") return EAQ_ORDER_LIMIT;
   return EAQ_ORDER_MARKET;
}}
bool EAQ_HasPendingOrder(const string sym, const long magic, ulong &outTicket, ENUM_ORDER_TYPE &outType)
{{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      outTicket = tk;
      outType   = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      return true;
   }}
   return false;
}}
void EAQ_LogBrokerSpecs(const string sym)
{{
   PrintFormat("[EAQ BROKER SPECS] %s | StopLevel=%d pts | FreezeLevel=%d pts | SwapLong=%.2f | SwapShort=%.2f | Swap3Day=%d | ContractSize=%.1f",
               sym,
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL),
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL),
               SymbolInfoDouble(sym, SYMBOL_SWAP_LONG),
               SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT),
               (int)SymbolInfoInteger(sym, SYMBOL_SWAP_ROLLOVER3DAYS),
               SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE));
}}
#endif

double EAQ_GetStopLevelDist(const string sym, const double extraStopPts = 0.0)
{{
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   if(pt <= 0.0) pt = _Point;
   double bStop   = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL);
   double bFreeze = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL);
   return MathMax(MathMax(bStop, bFreeze), extraStopPts) * pt;
}}

int EAQ_CancelAllPending(const string sym, const long magic)
{{
   if(!EAQ_IsMarketTradeAllowed(sym, InpSessionStartMin, InpSessionEndMin))
      return 0;
   int deleted = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      if(trade.OrderDelete(tk))
         deleted++;
   }}
   return deleted;
}}

//--- MT5 Order Mode & Stop Re-Entry State Globals (MUST be declared BEFORE OnInit)
ENUM_EAQ_ORDER_MODE g_entryOrderMode   = EAQ_ORDER_MARKET;
ENUM_EAQ_ORDER_MODE g_reentryOrderMode = EAQ_ORDER_STOP;
bool                g_reentryArmed     = false;
int                 g_reentryDir       = 0;
double              g_reentryPrice     = 0.0;
double              g_reentryTP        = 0.0;
ulong               g_reentryReadyMs   = 0;
int                 g_lastEntryDir     = 0;
double              g_lastEntryPrice   = 0.0;
double              g_lastEntryTP      = 0.0;

//+------------------------------------------------------------------+
//| Helper: Current tick timestamp in ms (works in Tester AND Live!) |
//+------------------------------------------------------------------+
ulong EAQ_NowMs()
{{
   MqlTick tk;
   if(SymbolInfoTick(_Symbol, tk) && tk.time_msc > 0)
      return (ulong)tk.time_msc;
   return (ulong)TimeCurrent() * 1000;
}}

//+------------------------------------------------------------------+
//| Helper: Check if closing deal belongs to this EA (SL/TP safe!)   |
//| MT5 server-side SL/TP deals often have DEAL_MAGIC == 0, so we    |
//| verify the opening DEAL_ENTRY_IN of the same DEAL_POSITION_ID.   |
//+------------------------------------------------------------------+
bool EAQ_IsOurDeal(const ulong dealTicket, const long magic)
{{
   if(HistoryDealGetInteger(dealTicket, DEAL_MAGIC) == magic)
      return true;
   long posId = HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);
   if(posId <= 0) return false;
   if(!HistorySelectByPosition(posId)) return false;
   int total = HistoryDealsTotal();
   for(int i = 0; i < total; i++)
   {{
      ulong tk = HistoryDealGetTicket(i);
      if(tk == 0) continue;
      ENUM_DEAL_ENTRY en = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(tk, DEAL_ENTRY);
      if((en == DEAL_ENTRY_IN || en == DEAL_ENTRY_INOUT) && HistoryDealGetInteger(tk, DEAL_MAGIC) == magic)
         return true;
   }}
   return false;
}}

//+------------------------------------------------------------------+
int OnInit()
{{
   g_trBuy  = EAQ_ParseCond(InpTrendBuyCond,  true);
   g_trSell = EAQ_ParseCond(InpTrendSellCond, true);
   g_vwBuy  = EAQ_ParseCond(InpVWAPBuyCond,   true);
   g_vwSell = EAQ_ParseCond(InpVWAPSellCond,  true);
   g_emBuy  = EAQ_ParseCond(InpEMABuyCond,    true);
   g_emSell = EAQ_ParseCond(InpEMASellCond,   true);
   if(g_trBuy < 0 || g_trSell < 0 || g_vwBuy < 0 || g_vwSell < 0 || g_emBuy < 0 || g_emSell < 0)
      return INIT_PARAMETERS_INCORRECT;

   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetDeviationInPoints(InpSlippagePoints);
   g_entryOrderMode   = EAQ_ParseOrderMode(InpEntryOrderMode);
   g_reentryOrderMode = EAQ_ParseOrderMode(InpReentryOrderMode);
   EAQ_LogBrokerSpecs(_Symbol);
   trade.ConfigureGuard(InpMaxSLUSD, (InpSLOnBarClose && !InpUseStopReentry), {tf_enum}, InpSessionStartMin, InpSessionEndMin, InpFriCloseMin, 10, true);

   hEMA = iMA(_Symbol, {tf_enum}, InpEMAPeriod, 0, MODE_EMA, PRICE_CLOSE);
   hATR = iATR(_Symbol, {tf_enum}, InpATRPeriod);
   if(hEMA == INVALID_HANDLE || hATR == INVALID_HANDLE) return INIT_FAILED;
   if(InpDrawIndicators)
   {{
      EAQ_ChartAddIndicator(hEMA, 0);
      EAQ_ChartAddIndicator(hATR, 1);
   }}
   g_dash.Init("EAQ_PRO_", StringFormat("{ea_name} {variant} | %s {tf_str} [Fixed %.2f]", _Symbol, InpFixedLot), InpShowDashboard);
   g_tg.Init(InpTgBotToken, InpTgChatID, InpUseTelegram);
   if(EAQ_IsVisualChart()) EventSetTimer(1);
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   EventKillTimer();
   g_dash.Destroy();
   ObjectsDeleteAll(0, "EAQ_OV_");
   if(hEMA != INVALID_HANDLE) IndicatorRelease(hEMA);
   if(hATR != INVALID_HANDLE) IndicatorRelease(hATR);
}}

void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
{{
   g_dash.OnChartEvent(id, sparam);
}}

{live_tg_fn}

{manage_fn}

//+------------------------------------------------------------------+
void OnTick()
{{
   datetime barTime = iTime(_Symbol, {tf_enum}, 0);
   bool isNewBar = (barTime != g_lastBarTime);

   ManageOpenPosition(isNewBar);
   if(!isNewBar)
   {{
      if(InpShowDashboard && EAQ_IsVisualChart())
      {{
         static datetime s_lastUiTs = 0;
         datetime nowTs = TimeCurrent();
         if(nowTs != s_lastUiTs) {{ s_lastUiTs = nowTs; g_dash.RefreshLive(); }}
      }}
      return;
   }}
   if(iBars(_Symbol, {tf_enum}) < MathMax(InpEMAPeriod, InpSwingLB) + 25) return;

   ulong tk = 0; ENUM_POSITION_TYPE pt = POSITION_TYPE_BUY; double op = 0, sl = 0, tp = 0;
   bool hasPos = EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tk, pt, op, sl, tp);
   bool mktOK  = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
   bool friCut = EAQ_IsFridayCutoff(InpFriCloseMin);
   double todayPnL = EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber);

   double emaBuf[], atrBuf[];
   ArraySetAsSeries(emaBuf, true);
   ArraySetAsSeries(atrBuf, true);
   if(CopyBuffer(hEMA, 0, 1, 3, emaBuf) < 3) return;
   if(CopyBuffer(hATR, 0, 1, 2, atrBuf) < 2) return;
   g_lastBarTime = barTime;

   double vwap1 = EAQ_CalcDailyVWAP(_Symbol, {tf_enum}, 1);
   double vwap2 = EAQ_CalcDailyVWAP(_Symbol, {tf_enum}, 2);
   double vol1  = (double)iVolume(_Symbol, {tf_enum}, 1);
   double volMa = EAQ_CalcVolSMA(_Symbol, {tf_enum}, InpVolSMAPeriod, 1);
   bool   volOK = (volMa > 0.0 && vol1 > volMa * InpVolMult);

   double c1 = iClose(_Symbol, {tf_enum}, 1), c2 = iClose(_Symbol, {tf_enum}, 2);
   double l1 = iLow(_Symbol, {tf_enum}, 1),   l2 = iLow(_Symbol, {tf_enum}, 2);
   double h1 = iHigh(_Symbol, {tf_enum}, 1),  h2 = iHigh(_Symbol, {tf_enum}, 2);

   bool trBuyOK  = EAQ_EvalCond(vwap1, emaBuf[0], vwap2, emaBuf[1], g_trBuy);
   bool vwBuyOK  = EAQ_EvalCond(c1, vwap1, c2, vwap2, g_vwBuy, l1, l2, h1, h2);
   bool emBuyOK  = EAQ_EvalCond(c1, emaBuf[0], c2, emaBuf[1], g_emBuy, l1, l2, h1, h2);
   bool trSellOK = EAQ_EvalCond(vwap1, emaBuf[0], vwap2, emaBuf[1], g_trSell);
   bool vwSellOK = EAQ_EvalCond(c1, vwap1, c2, vwap2, g_vwSell, l1, l2, h1, h2);
   bool emSellOK = EAQ_EvalCond(c1, emaBuf[0], c2, emaBuf[1], g_emSell, l1, l2, h1, h2);

   bool buySig  = volOK && trBuyOK  && vwBuyOK  && emBuyOK;
   bool sellSig = volOK && trSellOK && vwSellOK && emSellOK;

   if(InpDrawIndicators && EAQ_IsVisualChart())
   {{
      double vwArr[60];
      for(int k = 0; k < 60; k++) vwArr[k] = EAQ_CalcDailyVWAP(_Symbol, {tf_enum}, k + 1);
      EAQ_DrawCustomLine("EAQ_OV_VWAP_", _Symbol, {tf_enum}, vwArr, 60, clrGold, 2);
   }}

   if(InpShowDashboard && EAQ_IsVisualChart())
   {{
      double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      double atr1 = atrBuf[0];
      string stStr = friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE");
      string cfgStr = StringFormat("Config: FriCut %02d:%02d | Trail:%s", InpFriCloseMin/60, InpFriCloseMin%60, InpUseTrailing ? "ON" : "OFF");
      string posStr = hasPos ? ((pt == POSITION_TYPE_BUY) ? "BUY" : "SELL") : "FLAT";
      string lastStr = buySig ? "BUY_SIG" : (sellSig ? "SELL_SIG" : "SCANNING");
      g_dash.Update(
         InpFixedLot, InpMagicNumber, stStr, cfgStr,
         "BUY CONDITIONS (VWAP > EMA + RETEST)",
         StringFormat("[1]TRD: %s | VWAP:%.2f vs EMA:%.2f", trBuyOK ? "PASS" : "WAIT", vwap1, emaBuf[0]), trBuyOK,
         StringFormat("[2]RET: %s | C1:%.2f vs VWAP:%.2f (%s)", (vwBuyOK && emBuyOK) ? "PASS" : "WAIT", c1, vwap1, InpVWAPBuyCond), (vwBuyOK && emBuyOK),
         StringFormat("[3]VOL: %s | Vol:%.0f > Avg:%.0f", volOK ? "PASS" : "WAIT", vol1, volMa * InpVolMult), volOK,
         StringFormat("Ent %.2f | ATR %.2f | RR %.1f", ask, atr1, InpTPRR),
         "SELL CONDITIONS (VWAP < EMA + RETEST)",
         StringFormat("[1]TRD: %s | VWAP:%.2f vs EMA:%.2f", trSellOK ? "PASS" : "WAIT", vwap1, emaBuf[0]), trSellOK,
         StringFormat("[2]RET: %s | C1:%.2f vs VWAP:%.2f (%s)", (vwSellOK && emSellOK) ? "PASS" : "WAIT", c1, vwap1, InpVWAPSellCond), (vwSellOK && emSellOK),
         StringFormat("[3]VOL: %s | Vol:%.0f > Avg:%.0f", volOK ? "PASS" : "WAIT", vol1, volMa * InpVolMult), volOK,
         StringFormat("Ent %.2f | ATR %.2f | RR %.1f", bid, atr1, InpTPRR),
         StringFormat("VWAP(%.2f) > EMA(%.2f) & Retest", vwap1, emaBuf[0]),
         StringFormat("VWAP(%.2f) < EMA(%.2f) & Retest", vwap1, emaBuf[0]),
         todayPnL, InpMaxDailyLoss, posStr, lastStr, atr1
      );
   }}
   EAQ_CheckAndNotifyCondPass(
      friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE"),
      StringFormat("[1]TRD VWAP=%.2f>EMA=%.2f", vwap1, emaBuf[0]), trBuyOK,
      StringFormat("[2]RET C1=%.2f VWAP=%.2f", c1, vwap1), (vwBuyOK && emBuyOK),
      StringFormat("[3]VOL %.0f>%.0f", vol1, volMa * InpVolMult), volOK,
      StringFormat("[1]TRD VWAP=%.2f<EMA=%.2f", vwap1, emaBuf[0]), trSellOK,
      StringFormat("[2]RET C1=%.2f VWAP=%.2f", c1, vwap1), (vwSellOK && emSellOK),
      StringFormat("[3]VOL %.0f>%.0f", vol1, volMa * InpVolMult), volOK,
      todayPnL
   );

   if(hasPos || !mktOK || friCut) return;
   if(InpMaxDailyLoss > 0.0 && todayPnL <= -InpMaxDailyLoss) return;

   if(EAQ_ShouldDebugBar(iTime(_Symbol, {tf_enum}, 1), InpDebugBarTime, InpDebugPadBars, {tf_enum}))
   {{
      PrintFormat("[EAQ_DBG] bar1=%s | c1=%.2f vwap1=%.2f ema1=%.2f | vol1=%.0f volMa=%.1f ok=%d | buy=%d sell=%d",
                  TimeToString(iTime(_Symbol, {tf_enum}, 1), TIME_DATE|TIME_MINUTES),
                  c1, vwap1, emaBuf[0], vol1, volMa, (int)volOK, (int)buySig, (int)sellSig);
   }}

   int curSigDir = buySig ? 1 : (sellSig ? -1 : 0);
   if((InpUseStopReentry || g_entryOrderMode != EAQ_ORDER_MARKET) && (curSigDir != g_lastEntryDir))
   {{
      int _nCanc = EAQ_CancelAllPending(_Symbol, InpMagicNumber);
      if(_nCanc > 0 || g_reentryArmed)
         PrintFormat("[EAQ_REENTRY] CANCELED on new bar (curSig=%d != lastDir=%d | deletedPending=%d | wasArmed=%d)",
                     curSigDir, g_lastEntryDir, _nCanc, (int)g_reentryArmed);
      g_reentryArmed = false;
   }}
   ulong _pTk = 0; ENUM_ORDER_TYPE _pTp = ORDER_TYPE_BUY_STOP;
   if(EAQ_HasPendingOrder(_Symbol, InpMagicNumber, _pTk, _pTp)) return;

   if(!buySig && !sellSig) return;

   double atr1 = atrBuf[0];
   double ext  = EAQ_CalcSwingExtreme(_Symbol, {tf_enum}, buySig, InpSwingLB, 1);
   double slDist = buySig ? (c1 - (ext - InpSLATRBuf * atr1)) : ((ext + InpSLATRBuf * atr1) - c1);
   if(slDist < 0.5 * atr1) slDist = 0.5 * atr1;
   if(slDist > 4.0 * atr1) slDist = 4.0 * atr1;

   if(buySig)
      EAQ_ExecuteEntry(true, slDist, InpTPRR, {_mql_str(variant)});
   else if(sellSig)
      EAQ_ExecuteEntry(false, slDist, InpTPRR, {_mql_str(variant)});
}}
"""


def _gen_supertrend_vwap(ea_name: str, variant: str, symbol: str, tf_str: str, params: Dict[str, Any]) -> str:
    tf_enum = _mql_tf(tf_str)
    st_p    = int(_pget(params, ("InpSTPeriod", "ST_PERIOD", "st_period"), 10))
    st_m    = float(_pget(params, ("InpSTMult", "ST_MULT", "st_mult"), 3.0))
    ema_p   = int(_pget(params, ("InpEMAPeriod", "EMA_PERIOD", "ema_period"), 150))
    tp_rr   = float(_pget(params, ("InpTPRR", "TP_RR", "tp_rr"), 4.0))
    ex_pips = float(_pget(params, ("InpExtraPips", "EXTRA_PIPS"), 3.0))
    st_b    = str(_pget(params, ("InpSTBuyCond", "ST_BUY_COND"), "ABOVE"))
    st_s    = str(_pget(params, ("InpSTSellCond", "ST_SELL_COND"), "BELOW"))
    vw_b    = str(_pget(params, ("InpVWAPBuyCond", "VWAP_BUY_COND"), "ABOVE"))
    vw_s    = str(_pget(params, ("InpVWAPSellCond", "VWAP_SELL_COND"), "BELOW"))
    em_b    = str(_pget(params, ("InpEMABuyCond", "EMA_BUY_COND"), "ABOVE"))
    em_s    = str(_pget(params, ("InpEMASellCond", "EMA_SELL_COND"), "BELOW"))

    risk_inputs = _render_common_risk_inputs(params, magic_default=202670)
    manage_fn   = _render_common_manage_block(tf_enum)
    live_tg_fn  = _render_common_live_and_tg_block(ea_name, variant, tf_str)

    return f"""//+------------------------------------------------------------------+
//|  {ea_name}_{variant}.mq5
//|  Auto-Generated by ea_core.mq5_gen (1:1 Colab Parity & Validator)|
//|  Symbol: {symbol} | TF: {tf_str} | Preset: supertrend_vwap
//+------------------------------------------------------------------+
#property copyright "nguyentrict2021 / ea-quant-core"
#property version   "1.00"
#property strict

#define EAQ_STRICT_WILDER_ADX
#include <EAQuant\\RiskGuard.mqh>
#include <EAQuant\\Indicators.mqh>
#include <EAQuant\\Dashboard.mqh>
#include <EAQuant\\TelegramNotifier.mqh>

input string        InpSTBuyCond       = {_mql_str(st_b)};
input string        InpSTSellCond      = {_mql_str(st_s)};
input string        InpVWAPBuyCond     = {_mql_str(vw_b)};
input string        InpVWAPSellCond    = {_mql_str(vw_s)};
input string        InpEMABuyCond      = {_mql_str(em_b)};
input string        InpEMASellCond     = {_mql_str(em_s)};

input int           InpSTPeriod        = {st_p};
input double        InpSTMult          = {st_m:.4g};
input int           InpEMAPeriod       = {ema_p};
input double        InpTPRR            = {tp_rr:.4g};
input double        InpExtraPips       = {ex_pips:.4g};

{risk_inputs}

CEAQTrade        trade;
CEAQProDashboard  g_dash;
CTelegramNotifier g_tg;
int       hEMA = INVALID_HANDLE;
int       g_stB = 0, g_stS = 0, g_vwB = 0, g_vwS = 0, g_emB = 0, g_emS = 0;
datetime  g_lastBarTime = 0;
double    g_virtSL       = 0.0;
double    g_initRiskDist = 0.0;

//--- Backward-compatible MT5 Order Mode & StopLevel helpers (compiles on BOTH old & new RiskGuard.mqh)
#ifndef EAQ_RISKGUARD_V2_PENDING
enum ENUM_EAQ_ORDER_MODE
{{
   EAQ_ORDER_MARKET = 0,
   EAQ_ORDER_STOP   = 1,
   EAQ_ORDER_LIMIT  = 2
}};
ENUM_EAQ_ORDER_MODE EAQ_ParseOrderMode(const string raw)
{{
   string s = raw;
   int barPos = StringFind(s, "||");
   if(barPos >= 0) s = StringSubstr(s, 0, barPos);
   StringTrimLeft(s); StringTrimRight(s); StringToUpper(s);
   if(s == "STOP"  || s == "BUY_STOP"  || s == "SELL_STOP"  || s == "1") return EAQ_ORDER_STOP;
   if(s == "LIMIT" || s == "BUY_LIMIT" || s == "SELL_LIMIT" || s == "2") return EAQ_ORDER_LIMIT;
   return EAQ_ORDER_MARKET;
}}
bool EAQ_HasPendingOrder(const string sym, const long magic, ulong &outTicket, ENUM_ORDER_TYPE &outType)
{{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      outTicket = tk;
      outType   = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      return true;
   }}
   return false;
}}
void EAQ_LogBrokerSpecs(const string sym)
{{
   PrintFormat("[EAQ BROKER SPECS] %s | StopLevel=%d pts | FreezeLevel=%d pts | SwapLong=%.2f | SwapShort=%.2f | Swap3Day=%d | ContractSize=%.1f",
               sym,
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL),
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL),
               SymbolInfoDouble(sym, SYMBOL_SWAP_LONG),
               SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT),
               (int)SymbolInfoInteger(sym, SYMBOL_SWAP_ROLLOVER3DAYS),
               SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE));
}}
#endif

double EAQ_GetStopLevelDist(const string sym, const double extraStopPts = 0.0)
{{
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   if(pt <= 0.0) pt = _Point;
   double bStop   = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL);
   double bFreeze = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL);
   return MathMax(MathMax(bStop, bFreeze), extraStopPts) * pt;
}}

int EAQ_CancelAllPending(const string sym, const long magic)
{{
   if(!EAQ_IsMarketTradeAllowed(sym, InpSessionStartMin, InpSessionEndMin))
      return 0;
   int deleted = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      if(trade.OrderDelete(tk))
         deleted++;
   }}
   return deleted;
}}

//--- MT5 Order Mode & Stop Re-Entry State Globals (MUST be declared BEFORE OnInit)
ENUM_EAQ_ORDER_MODE g_entryOrderMode   = EAQ_ORDER_MARKET;
ENUM_EAQ_ORDER_MODE g_reentryOrderMode = EAQ_ORDER_STOP;
bool                g_reentryArmed     = false;
int                 g_reentryDir       = 0;
double              g_reentryPrice     = 0.0;
double              g_reentryTP        = 0.0;
ulong               g_reentryReadyMs   = 0;
int                 g_lastEntryDir     = 0;
double              g_lastEntryPrice   = 0.0;
double              g_lastEntryTP      = 0.0;

//+------------------------------------------------------------------+
//| Helper: Current tick timestamp in ms (works in Tester AND Live!) |
//+------------------------------------------------------------------+
ulong EAQ_NowMs()
{{
   MqlTick tk;
   if(SymbolInfoTick(_Symbol, tk) && tk.time_msc > 0)
      return (ulong)tk.time_msc;
   return (ulong)TimeCurrent() * 1000;
}}

//+------------------------------------------------------------------+
//| Helper: Check if closing deal belongs to this EA (SL/TP safe!)   |
//| MT5 server-side SL/TP deals often have DEAL_MAGIC == 0, so we    |
//| verify the opening DEAL_ENTRY_IN of the same DEAL_POSITION_ID.   |
//+------------------------------------------------------------------+
bool EAQ_IsOurDeal(const ulong dealTicket, const long magic)
{{
   if(HistoryDealGetInteger(dealTicket, DEAL_MAGIC) == magic)
      return true;
   long posId = HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);
   if(posId <= 0) return false;
   if(!HistorySelectByPosition(posId)) return false;
   int total = HistoryDealsTotal();
   for(int i = 0; i < total; i++)
   {{
      ulong tk = HistoryDealGetTicket(i);
      if(tk == 0) continue;
      ENUM_DEAL_ENTRY en = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(tk, DEAL_ENTRY);
      if((en == DEAL_ENTRY_IN || en == DEAL_ENTRY_INOUT) && HistoryDealGetInteger(tk, DEAL_MAGIC) == magic)
         return true;
   }}
   return false;
}}

int OnInit()
{{
   g_stB = EAQ_ParseCond(InpSTBuyCond,    true);
   g_stS = EAQ_ParseCond(InpSTSellCond,   true);
   g_vwB = EAQ_ParseCond(InpVWAPBuyCond,  true);
   g_vwS = EAQ_ParseCond(InpVWAPSellCond, true);
   g_emB = EAQ_ParseCond(InpEMABuyCond,   true);
   g_emS = EAQ_ParseCond(InpEMASellCond,  true);
   if(g_stB < 0 || g_stS < 0 || g_vwB < 0 || g_vwS < 0 || g_emB < 0 || g_emS < 0)
      return INIT_PARAMETERS_INCORRECT;

   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetDeviationInPoints(InpSlippagePoints);
   g_entryOrderMode   = EAQ_ParseOrderMode(InpEntryOrderMode);
   g_reentryOrderMode = EAQ_ParseOrderMode(InpReentryOrderMode);
   EAQ_LogBrokerSpecs(_Symbol);
   trade.ConfigureGuard(InpMaxSLUSD, (InpSLOnBarClose && !InpUseStopReentry), {tf_enum}, InpSessionStartMin, InpSessionEndMin, InpFriCloseMin, 10, true);

   if(InpEMAPeriod > 0)
   {{
      hEMA = iMA(_Symbol, {tf_enum}, InpEMAPeriod, 0, MODE_EMA, PRICE_CLOSE);
      if(InpDrawIndicators) EAQ_ChartAddIndicator(hEMA, 0);
   }}
   g_dash.Init("EAQ_PRO_", StringFormat("{ea_name} {variant} | %s {tf_str} [Fixed %.2f]", _Symbol, InpFixedLot), InpShowDashboard);
   g_tg.Init(InpTgBotToken, InpTgChatID, InpUseTelegram);
   if(EAQ_IsVisualChart()) EventSetTimer(1);
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   EventKillTimer();
   g_dash.Destroy();
   ObjectsDeleteAll(0, "EAQ_OV_");
   if(hEMA != INVALID_HANDLE) IndicatorRelease(hEMA);
}}

void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
{{
   g_dash.OnChartEvent(id, sparam);
}}

{live_tg_fn}

{manage_fn}

void OnTick()
{{
   datetime barTime = iTime(_Symbol, {tf_enum}, 0);
   bool isNewBar = (barTime != g_lastBarTime);

   ManageOpenPosition(isNewBar);
   if(!isNewBar)
   {{
      if(InpShowDashboard && EAQ_IsVisualChart())
      {{
         static datetime s_lastUiTs = 0;
         datetime nowTs = TimeCurrent();
         if(nowTs != s_lastUiTs) {{ s_lastUiTs = nowTs; g_dash.RefreshLive(); }}
      }}
      return;
   }}
   if(iBars(_Symbol, {tf_enum}) < MathMax(InpEMAPeriod, InpSTPeriod) + 50) return;

   ulong tk = 0; ENUM_POSITION_TYPE pt = POSITION_TYPE_BUY; double op = 0, sl = 0, tp = 0;
   bool hasPos = EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tk, pt, op, sl, tp);
   bool mktOK  = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
   bool friCut = EAQ_IsFridayCutoff(InpFriCloseMin);
   double todayPnL = EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber);

   double st1 = 0, st2 = 0; int dir1 = 0, dir2 = 0;
   if(!EAQ_CalcSupertrend(_Symbol, {tf_enum}, InpSTPeriod, InpSTMult, false, 1, st1, dir1)) return;
   if(!EAQ_CalcSupertrend(_Symbol, {tf_enum}, InpSTPeriod, InpSTMult, false, 2, st2, dir2)) return;

   double vwap1 = EAQ_CalcDailyVWAP(_Symbol, {tf_enum}, 1);
   double vwap2 = EAQ_CalcDailyVWAP(_Symbol, {tf_enum}, 2);
   double ema1 = 0.0, ema2 = 0.0;
   if(hEMA != INVALID_HANDLE)
   {{
      double eb[]; ArraySetAsSeries(eb, true);
      if(CopyBuffer(hEMA, 0, 1, 2, eb) < 2) return;
      ema1 = eb[0]; ema2 = eb[1];
   }}
   g_lastBarTime = barTime;

   double c1 = iClose(_Symbol, {tf_enum}, 1), c2 = iClose(_Symbol, {tf_enum}, 2);
   bool stBuyOK  = (dir1 == 1)  && EAQ_EvalCond(c1, st1, c2, st2, g_stB);
   bool vwBuyOK  = EAQ_EvalCond(c1, vwap1, c2, vwap2, g_vwB);
   bool emBuyOK  = EAQ_EvalCond(c1, ema1, c2, ema2, g_emB);
   bool stSellOK = (dir1 == -1) && EAQ_EvalCond(c1, st1, c2, st2, g_stS);
   bool vwSellOK = EAQ_EvalCond(c1, vwap1, c2, vwap2, g_vwS);
   bool emSellOK = EAQ_EvalCond(c1, ema1, c2, ema2, g_emS);

   bool buySig  = stBuyOK  && vwBuyOK  && emBuyOK;
   bool sellSig = stSellOK && vwSellOK && emSellOK;

   if(InpDrawIndicators && EAQ_IsVisualChart())
   {{
      double stArr[50], vwArr[50];
      int    sdArr[50];
      for(int k = 0; k < 50; k++)
      {{
         EAQ_CalcSupertrend(_Symbol, {tf_enum}, InpSTPeriod, InpSTMult, false, k + 1, stArr[k], sdArr[k], 80);
         vwArr[k] = EAQ_CalcDailyVWAP(_Symbol, {tf_enum}, k + 1);
      }}
      EAQ_DrawSupertrendOverlay("EAQ_OV_ST_", _Symbol, {tf_enum}, stArr, sdArr, 50, clrLimeGreen, clrTomato, 2);
      EAQ_DrawCustomLine("EAQ_OV_VWAP_", _Symbol, {tf_enum}, vwArr, 50, clrGold, 2);
   }}

   if(InpShowDashboard && EAQ_IsVisualChart())
   {{
      double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      string stStr = friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE");
      string cfgStr = StringFormat("Config: FriCut %02d:%02d | Trail:%s", InpFriCloseMin/60, InpFriCloseMin%60, InpUseTrailing ? "ON" : "OFF");
      string posStr = hasPos ? ((pt == POSITION_TYPE_BUY) ? "BUY" : "SELL") : "FLAT";
      string lastStr = buySig ? "BUY_SIG" : (sellSig ? "SELL_SIG" : "SCANNING");
      g_dash.Update(
         InpFixedLot, InpMagicNumber, stStr, cfgStr,
         "BUY CONDITIONS (ST BULL + VWAP + EMA)",
         StringFormat("[1]ST  : %s | Now:%s(%.2f) C1:%.2f", stBuyOK ? "PASS" : "WAIT", (dir1 > 0) ? "BULL" : "BEAR", st1, c1), stBuyOK,
         StringFormat("[2]VWAP: %s | C1:%.2f vs VWAP:%.2f", vwBuyOK ? "PASS" : "WAIT", c1, vwap1), vwBuyOK,
         StringFormat("[3]EMA : %s | C1:%.2f vs EMA:%.2f", emBuyOK ? "PASS" : "WAIT", c1, ema1), emBuyOK,
         StringFormat("Ent %.2f | VirtSL %.2f | RR %.1f", ask, st1 - InpExtraPips * InpPipSize, InpTPRR),
         "SELL CONDITIONS (ST BEAR + VWAP + EMA)",
         StringFormat("[1]ST  : %s | Now:%s(%.2f) C1:%.2f", stSellOK ? "PASS" : "WAIT", (dir1 > 0) ? "BULL" : "BEAR", st1, c1), stSellOK,
         StringFormat("[2]VWAP: %s | C1:%.2f vs VWAP:%.2f", vwSellOK ? "PASS" : "WAIT", c1, vwap1), vwSellOK,
         StringFormat("[3]EMA : %s | C1:%.2f vs EMA:%.2f", emSellOK ? "PASS" : "WAIT", c1, ema1), emSellOK,
         StringFormat("Ent %.2f | VirtSL %.2f | RR %.1f", bid, st1 + InpExtraPips * InpPipSize, InpTPRR),
         StringFormat("Giu ST_BULL(%.2f) & C1 > VWAP(%.2f)", st1, vwap1),
         StringFormat("Chuyen ST_BEAR(%.2f) & C1 < VWAP(%.2f)", st1, vwap1),
         todayPnL, InpMaxDailyLoss, posStr, lastStr, MathAbs(c1 - st1)
      );
   }}
   EAQ_CheckAndNotifyCondPass(
      friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE"),
      StringFormat("[1]ST_BULL=%.2f", st1), stBuyOK,
      StringFormat("[2]VWAP C1=%.2f>%.2f", c1, vwap1), vwBuyOK,
      StringFormat("[3]EMA C1=%.2f>%.2f", c1, ema1), emBuyOK,
      StringFormat("[1]ST_BEAR=%.2f", st1), stSellOK,
      StringFormat("[2]VWAP C1=%.2f<%.2f", c1, vwap1), vwSellOK,
      StringFormat("[3]EMA C1=%.2f<%.2f", c1, ema1), emSellOK,
      todayPnL
   );

   if(hasPos || !mktOK || friCut) return;
   if(InpMaxDailyLoss > 0.0 && todayPnL <= -InpMaxDailyLoss) return;
   int curSigDir = buySig ? 1 : (sellSig ? -1 : 0);
   if((InpUseStopReentry || g_entryOrderMode != EAQ_ORDER_MARKET) && (curSigDir != g_lastEntryDir))
   {{
      int _nCanc = EAQ_CancelAllPending(_Symbol, InpMagicNumber);
      if(_nCanc > 0 || g_reentryArmed)
         PrintFormat("[EAQ_REENTRY] CANCELED on new bar (curSig=%d != lastDir=%d | deletedPending=%d | wasArmed=%d)",
                     curSigDir, g_lastEntryDir, _nCanc, (int)g_reentryArmed);
      g_reentryArmed = false;
   }}
   ulong _pTk = 0; ENUM_ORDER_TYPE _pTp = ORDER_TYPE_BUY_STOP;
   if(EAQ_HasPendingOrder(_Symbol, InpMagicNumber, _pTk, _pTp)) return;

   if(!buySig && !sellSig) return;

   double extra  = InpExtraPips * InpPipSize;
   double ask    = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid    = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double entry  = buySig ? ask : bid;
   double rawSL  = buySig ? (st1 - extra) : (st1 + extra);
   double slDist = MathAbs(entry - rawSL);
   double minD   = EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMinSLUSD);
   double maxD   = EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMaxSLUSD);
   if(minD > 0.0 && slDist < minD) slDist = minD;
   if(maxD > 0.0 && slDist > maxD) slDist = maxD;

   if(buySig)
      EAQ_ExecuteEntry(true, slDist, InpTPRR, {_mql_str(variant)});
   else
      EAQ_ExecuteEntry(false, slDist, InpTPRR, {_mql_str(variant)});
}}
"""


def _gen_hybrid(
    ea_name: str,
    variant: str,
    symbol: str,
    tf_str: str,
    params: Dict[str, Any],
    custom_signal_mql5: str = "",
) -> str:
    tf_enum = _mql_tf(tf_str)
    reserved = {
        "inpbetriggerr", "inpbeoffsetpips", "inpusetrailing", "inptrailstartr",
        "inptraildistr", "inptrailsteppips", "inpfixedlot", "inpminslusd",
        "inpmaxslusd", "inpmaxdailyloss", "inpsessionstartmin", "inpsessionendmin",
        "inpfriclosemin", "inpslonbarclose", "inppipsize", "inpmagicnumber",
        "inpslippagepoints", "inpshowdashboard", "inpdrawindicators",
        "inpusetelegram", "inptgbottoken", "inptgchatid",
        "inptgoncondpass", "inptgonopen", "inptgonclose",
        "inpdebugbartime", "inpdebugpadbars", "inptprr",
    }
    extra_inputs: List[str] = []
    cond_inits: List[str] = []
    for k, v in params.items():
        ident = _sanitize_ident(k)
        if ident.lower() in reserved:
            continue
        if not ident.startswith("Inp"):
            ident = "Inp" + ident
        if "cond" in ident.lower() or isinstance(v, str):
            extra_inputs.append(f"input string        {ident:<18} = {_mql_str(v)};")
            if "cond" in ident.lower():
                cond_inits.append(f"   if(EAQ_ParseCond({ident}, true) < 0) return INIT_PARAMETERS_INCORRECT;")
        elif isinstance(v, bool):
            extra_inputs.append(f"input bool          {ident:<18} = {_mql_bool(v)};")
        elif isinstance(v, int):
            extra_inputs.append(f"input int           {ident:<18} = {v};")
        elif isinstance(v, float):
            extra_inputs.append(f"input double        {ident:<18} = {v:.6g};")

    tp_rr = float(_pget(params, ("InpTPRR", "TP_RR", "tp_rr"), 2.0))
    risk_inputs = _render_common_risk_inputs(params, magic_default=202699)
    manage_fn   = _render_common_manage_block(tf_enum)
    live_tg_fn  = _render_common_live_and_tg_block(ea_name, variant, tf_str)

    signal_body = custom_signal_mql5.strip() or (
        "   // TODO: Insert strategy-specific closed-bar (shift=1) signal logic here.\n"
        "   // Always use shift >= 1 (closed bars), iADXWilder(), and EAQ_EvalCond().\n"
        "   outSignal = 0; // +1 = BUY, -1 = SELL, 0 = NONE\n"
        "   outSLDist = EAQ_CalcWilderATR(_Symbol, " + tf_enum + ", 14, 1) * 1.5;"
    )

    return f"""//+------------------------------------------------------------------+
//|  {ea_name}_{variant}.mq5
//|  Auto-Generated by ea_core.mq5_gen (Hybrid Validator-Compliant)  |
//|  Symbol: {symbol} | TF: {tf_str} | Preset: hybrid
//+------------------------------------------------------------------+
#property copyright "nguyentrict2021 / ea-quant-core"
#property version   "1.00"
#property strict

#define EAQ_STRICT_WILDER_ADX
#include <EAQuant\\RiskGuard.mqh>
#include <EAQuant\\Indicators.mqh>
#include <EAQuant\\Dashboard.mqh>
#include <EAQuant\\TelegramNotifier.mqh>

//--- Strategy Inputs (Synced from Colab .set / params)
{chr(10).join(extra_inputs) if extra_inputs else "// (No extra strategy inputs)"}
input double        InpTPRR            = {tp_rr:.4g};    // TP Risk:Reward Ratio

{risk_inputs}

CEAQTrade        trade;
CEAQProDashboard  g_dash;
CTelegramNotifier g_tg;
datetime  g_lastBarTime = 0;
double    g_virtSL       = 0.0;
double    g_initRiskDist = 0.0;

//--- Backward-compatible MT5 Order Mode & StopLevel helpers (compiles on BOTH old & new RiskGuard.mqh)
#ifndef EAQ_RISKGUARD_V2_PENDING
enum ENUM_EAQ_ORDER_MODE
{{
   EAQ_ORDER_MARKET = 0,
   EAQ_ORDER_STOP   = 1,
   EAQ_ORDER_LIMIT  = 2
}};
ENUM_EAQ_ORDER_MODE EAQ_ParseOrderMode(const string raw)
{{
   string s = raw;
   int barPos = StringFind(s, "||");
   if(barPos >= 0) s = StringSubstr(s, 0, barPos);
   StringTrimLeft(s); StringTrimRight(s); StringToUpper(s);
   if(s == "STOP"  || s == "BUY_STOP"  || s == "SELL_STOP"  || s == "1") return EAQ_ORDER_STOP;
   if(s == "LIMIT" || s == "BUY_LIMIT" || s == "SELL_LIMIT" || s == "2") return EAQ_ORDER_LIMIT;
   return EAQ_ORDER_MARKET;
}}
bool EAQ_HasPendingOrder(const string sym, const long magic, ulong &outTicket, ENUM_ORDER_TYPE &outType)
{{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      outTicket = tk;
      outType   = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      return true;
   }}
   return false;
}}
void EAQ_LogBrokerSpecs(const string sym)
{{
   PrintFormat("[EAQ BROKER SPECS] %s | StopLevel=%d pts | FreezeLevel=%d pts | SwapLong=%.2f | SwapShort=%.2f | Swap3Day=%d | ContractSize=%.1f",
               sym,
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL),
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL),
               SymbolInfoDouble(sym, SYMBOL_SWAP_LONG),
               SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT),
               (int)SymbolInfoInteger(sym, SYMBOL_SWAP_ROLLOVER3DAYS),
               SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE));
}}
#endif

double EAQ_GetStopLevelDist(const string sym, const double extraStopPts = 0.0)
{{
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   if(pt <= 0.0) pt = _Point;
   double bStop   = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL);
   double bFreeze = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL);
   return MathMax(MathMax(bStop, bFreeze), extraStopPts) * pt;
}}

int EAQ_CancelAllPending(const string sym, const long magic)
{{
   if(!EAQ_IsMarketTradeAllowed(sym, InpSessionStartMin, InpSessionEndMin))
      return 0;
   int deleted = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      if(trade.OrderDelete(tk))
         deleted++;
   }}
   return deleted;
}}

//--- MT5 Order Mode & Stop Re-Entry State Globals (MUST be declared BEFORE OnInit)
ENUM_EAQ_ORDER_MODE g_entryOrderMode   = EAQ_ORDER_MARKET;
ENUM_EAQ_ORDER_MODE g_reentryOrderMode = EAQ_ORDER_STOP;
bool                g_reentryArmed     = false;
int                 g_reentryDir       = 0;
double              g_reentryPrice     = 0.0;
double              g_reentryTP        = 0.0;
ulong               g_reentryReadyMs   = 0;
int                 g_lastEntryDir     = 0;
double              g_lastEntryPrice   = 0.0;
double              g_lastEntryTP      = 0.0;

//+------------------------------------------------------------------+
//| Helper: Current tick timestamp in ms (works in Tester AND Live!) |
//+------------------------------------------------------------------+
ulong EAQ_NowMs()
{{
   MqlTick tk;
   if(SymbolInfoTick(_Symbol, tk) && tk.time_msc > 0)
      return (ulong)tk.time_msc;
   return (ulong)TimeCurrent() * 1000;
}}

//+------------------------------------------------------------------+
//| Helper: Check if closing deal belongs to this EA (SL/TP safe!)   |
//| MT5 server-side SL/TP deals often have DEAL_MAGIC == 0, so we    |
//| verify the opening DEAL_ENTRY_IN of the same DEAL_POSITION_ID.   |
//+------------------------------------------------------------------+
bool EAQ_IsOurDeal(const ulong dealTicket, const long magic)
{{
   if(HistoryDealGetInteger(dealTicket, DEAL_MAGIC) == magic)
      return true;
   long posId = HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);
   if(posId <= 0) return false;
   if(!HistorySelectByPosition(posId)) return false;
   int total = HistoryDealsTotal();
   for(int i = 0; i < total; i++)
   {{
      ulong tk = HistoryDealGetTicket(i);
      if(tk == 0) continue;
      ENUM_DEAL_ENTRY en = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(tk, DEAL_ENTRY);
      if((en == DEAL_ENTRY_IN || en == DEAL_ENTRY_INOUT) && HistoryDealGetInteger(tk, DEAL_MAGIC) == magic)
         return true;
   }}
   return false;
}}

int OnInit()
{{
{chr(10).join(cond_inits) if cond_inits else "   // Condition string validation ready"}
   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetDeviationInPoints(InpSlippagePoints);
   g_entryOrderMode   = EAQ_ParseOrderMode(InpEntryOrderMode);
   g_reentryOrderMode = EAQ_ParseOrderMode(InpReentryOrderMode);
   EAQ_LogBrokerSpecs(_Symbol);
   trade.ConfigureGuard(InpMaxSLUSD, (InpSLOnBarClose && !InpUseStopReentry), {tf_enum}, InpSessionStartMin, InpSessionEndMin, InpFriCloseMin, 10, true);
   g_dash.Init("EAQ_PRO_", StringFormat("{ea_name} {variant} | %s {tf_str} [Fixed %.2f]", _Symbol, InpFixedLot), InpShowDashboard);
   g_tg.Init(InpTgBotToken, InpTgChatID, InpUseTelegram);
   if(EAQ_IsVisualChart()) EventSetTimer(1);
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   EventKillTimer();
   g_dash.Destroy();
   ObjectsDeleteAll(0, "EAQ_OV_");
}}

void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
{{
   g_dash.OnChartEvent(id, sparam);
}}

{live_tg_fn}

{manage_fn}

//+------------------------------------------------------------------+
//| Custom Closed-Bar Signal Hook (shift >= 1 ONLY!)                 |
//+------------------------------------------------------------------+
void EvaluateCustomSignal(int &outSignal, double &outSLDist)
{{
{signal_body}
}}

void OnTick()
{{
   datetime barTime = iTime(_Symbol, {tf_enum}, 0);
   bool isNewBar = (barTime != g_lastBarTime);
   if(isNewBar) g_lastBarTime = barTime;

   ManageOpenPosition(isNewBar);
   if(!isNewBar)
   {{
      if(InpShowDashboard && EAQ_IsVisualChart())
      {{
         static datetime s_lastUiTs = 0;
         datetime nowTs = TimeCurrent();
         if(nowTs != s_lastUiTs) {{ s_lastUiTs = nowTs; g_dash.RefreshLive(); }}
      }}
      return;
   }}

   ulong tk = 0; ENUM_POSITION_TYPE pt; double op = 0, sl = 0, tp = 0;
   if(EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tk, pt, op, sl, tp)) return;

   if(!EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin)) return;
   if(EAQ_IsFridayCutoff(InpFriCloseMin)) return;
   if(InpMaxDailyLoss > 0.0 && EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber) <= -InpMaxDailyLoss) return;

   int sigDir = 0;
   double slDist = 0.0;
   EvaluateCustomSignal(sigDir, slDist);

   if((InpUseStopReentry || g_entryOrderMode != EAQ_ORDER_MARKET) && (sigDir != g_lastEntryDir))
   {{
      int _nCanc = EAQ_CancelAllPending(_Symbol, InpMagicNumber);
      if(_nCanc > 0 || g_reentryArmed)
         PrintFormat("[EAQ_REENTRY] CANCELED on new bar (curSig=%d != lastDir=%d | deletedPending=%d | wasArmed=%d)",
                     sigDir, g_lastEntryDir, _nCanc, (int)g_reentryArmed);
      g_reentryArmed = false;
   }}
   ulong _pTk = 0; ENUM_ORDER_TYPE _pTp = ORDER_TYPE_BUY_STOP;
   if(EAQ_HasPendingOrder(_Symbol, InpMagicNumber, _pTk, _pTp)) return;

   if(sigDir == 0 || slDist <= 0.0) return;

   double minD = EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMinSLUSD);
   double maxD = EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMaxSLUSD);
   if(minD > 0.0 && slDist < minD) slDist = minD;
   if(maxD > 0.0 && slDist > maxD) slDist = maxD;

   if(sigDir > 0)
      EAQ_ExecuteEntry(true, slDist, InpTPRR, {_mql_str(variant)});
   else
      EAQ_ExecuteEntry(false, slDist, InpTPRR, {_mql_str(variant)});
}}
"""


def _gen_ema_trend_macd(ea_name: str, variant: str, symbol: str, tf_str: str, params: Dict[str, Any]) -> str:
    tf_enum   = _mql_tf(tf_str)
    ctx_mode  = int(_pget(params, ("InpCtxMode", "CTX_MODE", "ctx_mode", "b_ctx"), 2))
    trig_mode = int(_pget(params, ("InpTrigMode", "TRIG_MODE", "trig_mode", "b_trig"), 0))
    ema_fast  = int(_pget(params, ("InpEmaFast", "EMA_FAST", "ema_fast"), 100))
    ema_slow  = int(_pget(params, ("InpEmaSlow", "EMA_SLOW", "ema_slow"), 200))
    macd_fast = int(_pget(params, ("InpMacdFast", "MACD_FAST", "macd_fast"), 12))
    macd_slow = int(_pget(params, ("InpMacdSlow", "MACD_SLOW", "macd_slow"), 26))
    macd_sig  = int(_pget(params, ("InpMacdSignal", "MACD_SIGNAL", "macd_signal"), 9))
    atr_p     = int(_pget(params, ("InpAtrPeriod", "ATR_PERIOD", "atr_period"), 14))
    sl_mult   = float(_pget(params, ("InpSlAtrMult", "SL_ATR_MULT", "sl_atr_mult"), 2.0))
    tp_mult   = float(_pget(params, ("InpTpAtrMult", "TP_ATR_MULT", "tp_atr_mult"), 6.0))
    min_atr   = float(_pget(params, ("InpMinAtrUsd", "MIN_ATR_USD", "min_atr_usd"), 0.0))
    gap_atr   = float(_pget(params, ("InpMinEmaGapAtr", "MIN_EMA_GAP_ATR", "min_ema_gap_atr"), 0.5))
    warmup    = int(_pget(params, ("InpWarmupBars", "WARMUP_BARS", "warmup_bars"), 210))

    # Match exact Colab simulate_bar_signals defaults (HardCap=$20, BE=1.5R/+1pip, MinSL=$0 unless explicitly overridden)
    rp = dict(params)
    # Remove colliding legacy lowercase keys so _pget always reads canonical defaults
    for _k in list(rp.keys()):
        if _k.lower() in ("inpmaxslusd", "max_sl_usd") and float(rp[_k]) <= 0.0:
            rp.pop(_k, None)
    if "InpMinSLUSD" not in rp and "MIN_SL_USD" not in rp and "min_sl_usd" not in rp:
        rp["InpMinSLUSD"] = 0.0
    if "InpBETriggerR" not in rp and "BE_TRIGGER_R" not in rp and "be_trigger_r" not in rp:
        rp["InpBETriggerR"] = 1.5
    if "InpBEOffsetPips" not in rp and "BE_OFFSET_PIPS" not in rp and "be_offset_pips" not in rp:
        rp["InpBEOffsetPips"] = 1.0
    if float(_pget(rp, ("InpHardSLCapUSD", "HARD_SL_CAP", "hard_sl_cap_usd"), -1.0)) >= 0.0:
        rp["InpMaxSLUSD"] = float(_pget(rp, ("InpHardSLCapUSD", "HARD_SL_CAP", "hard_sl_cap_usd"), 20.0))
    elif float(_pget(rp, ("InpMaxSLUSD", "InpMaxSlUsd", "MAX_SL_USD"), 0.0)) <= 0.0:
        rp["InpMaxSLUSD"] = 20.0
    if "InpFixedLot" not in rp and "InpLotSize" in rp:
        rp["InpFixedLot"] = rp["InpLotSize"]
    if "InpMaxDailyLoss" not in rp and "InpMaxDailyLossUsd" in rp:
        rp["InpMaxDailyLoss"] = rp["InpMaxDailyLossUsd"]
    if "InpSessionStartMin" not in rp and "InpSessStartMin" in rp:
        rp["InpSessionStartMin"] = rp["InpSessStartMin"]
    if "InpSessionEndMin" not in rp and "InpSessEndMin" in rp:
        rp["InpSessionEndMin"] = rp["InpSessEndMin"]
    if "InpFriCloseMin" not in rp and "InpFriCutoffMin" in rp:
        rp["InpFriCloseMin"] = rp["InpFriCutoffMin"]

    risk_inputs = _render_common_risk_inputs(rp, magic_default=202644)
    manage_fn   = _render_common_manage_block(tf_enum)
    live_tg_blk = _render_common_live_and_tg_block(ea_name, variant, tf_str)

    return f"""//+------------------------------------------------------------------+
//| {ea_name}_{variant}.mq5 — Auto-Generated by ea_core.mq5_gen      |
//| Preset: EMA_TREND_MACD ({symbol} {tf_str}) | 1:1 Colab Parity    |
//| Exact TV/Colab Math: MACD Signal = EMA(9) | ATR = SMA(TR, 14)    |
//+------------------------------------------------------------------+
#property copyright "nguyentrict2021 / ea-quant-core (Auto-Generated)"
#property version   "1.00"
#property strict

#define EAQ_STRICT_WILDER_ADX
#include <EAQuant\\RiskGuard.mqh>
#include <EAQuant\\Indicators.mqh>
#include <EAQuant\\Dashboard.mqh>
#include <EAQuant\\TelegramNotifier.mqh>

//--- Strategy Parameters ({variant})
input int           InpCtxMode         = {ctx_mode};      // Context: 0=Close>EMA100, 1=Close>EMA200, 2=Close>EMA100>EMA200
input int           InpTrigMode        = {trig_mode};      // Trigger: 0=MACD x Signal Any, 1=Below/Above 0
input int           InpEmaFast         = {ema_fast};    // Fast Trend EMA Period
input int           InpEmaSlow         = {ema_slow};    // Slow Trend EMA Period
input int           InpMacdFast        = {macd_fast};     // MACD Fast EMA Period
input int           InpMacdSlow        = {macd_slow};     // MACD Slow EMA Period
input int           InpMacdSignal      = {macd_sig};      // MACD Signal EMA Period (TV/Colab EMA9)
input int           InpAtrPeriod       = {atr_p};     // SMA ATR Period (1:1 ind.calc_sma_atr)
input double        InpSlAtrMult       = {sl_mult:.2f};   // Virtual SL ATR Multiplier
input double        InpTpAtrMult       = {tp_mult:.2f};   // TP ATR Multiplier (RR = TpMult / SlMult)
input double        InpMinAtrUsd       = {min_atr:.2f};   // Min ATR Filter ($ price, 0=Off)
input double        InpMinEmaGapAtr    = {gap_atr:.2f};   // Min |EMA100-EMA200| / ATR Filter (0=Off)
input int           InpWarmupBars      = {warmup};    // Warmup Bars

{risk_inputs}

CEAQTrade         trade;
CEAQProDashboard  g_dash;
CTelegramNotifier g_tg;
int               hEmaFast  = INVALID_HANDLE;
int               hEmaSlow  = INVALID_HANDLE;
int               hMacdFast = INVALID_HANDLE;
int               hMacdSlow = INVALID_HANDLE;
int               hMacdVis  = INVALID_HANDLE;
datetime          g_lastBarTime    = 0;
bool              g_pendingBarEval = false;
double            g_virtSL         = 0.0;
double            g_initRiskDist   = 0.0;

//--- Backward-compatible MT5 Order Mode & StopLevel helpers (compiles on BOTH old & new RiskGuard.mqh)
#ifndef EAQ_RISKGUARD_V2_PENDING
enum ENUM_EAQ_ORDER_MODE
{{
   EAQ_ORDER_MARKET = 0,
   EAQ_ORDER_STOP   = 1,
   EAQ_ORDER_LIMIT  = 2
}};
ENUM_EAQ_ORDER_MODE EAQ_ParseOrderMode(const string raw)
{{
   string s = raw;
   int barPos = StringFind(s, "||");
   if(barPos >= 0) s = StringSubstr(s, 0, barPos);
   StringTrimLeft(s); StringTrimRight(s); StringToUpper(s);
   if(s == "STOP"  || s == "BUY_STOP"  || s == "SELL_STOP"  || s == "1") return EAQ_ORDER_STOP;
   if(s == "LIMIT" || s == "BUY_LIMIT" || s == "SELL_LIMIT" || s == "2") return EAQ_ORDER_LIMIT;
   return EAQ_ORDER_MARKET;
}}
bool EAQ_HasPendingOrder(const string sym, const long magic, ulong &outTicket, ENUM_ORDER_TYPE &outType)
{{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      outTicket = tk;
      outType   = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      return true;
   }}
   return false;
}}
void EAQ_LogBrokerSpecs(const string sym)
{{
   PrintFormat("[EAQ BROKER SPECS] %s | StopLevel=%d pts | FreezeLevel=%d pts | SwapLong=%.2f | SwapShort=%.2f | Swap3Day=%d | ContractSize=%.1f",
               sym,
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL),
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL),
               SymbolInfoDouble(sym, SYMBOL_SWAP_LONG),
               SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT),
               (int)SymbolInfoInteger(sym, SYMBOL_SWAP_ROLLOVER3DAYS),
               SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE));
}}
#endif

double EAQ_GetStopLevelDist(const string sym, const double extraStopPts = 0.0)
{{
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   if(pt <= 0.0) pt = _Point;
   double bStop   = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL);
   double bFreeze = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL);
   return MathMax(MathMax(bStop, bFreeze), extraStopPts) * pt;
}}

int EAQ_CancelAllPending(const string sym, const long magic)
{{
   if(!EAQ_IsMarketTradeAllowed(sym, InpSessionStartMin, InpSessionEndMin))
      return 0;
   int deleted = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      if(trade.OrderDelete(tk))
         deleted++;
   }}
   return deleted;
}}

//--- MT5 Order Mode & Stop Re-Entry State Globals (MUST be declared BEFORE OnInit)
ENUM_EAQ_ORDER_MODE g_entryOrderMode   = EAQ_ORDER_MARKET;
ENUM_EAQ_ORDER_MODE g_reentryOrderMode = EAQ_ORDER_STOP;
bool                g_reentryArmed     = false;
int                 g_reentryDir       = 0;
double              g_reentryPrice     = 0.0;
double              g_reentryTP        = 0.0;
ulong               g_reentryReadyMs   = 0;
int                 g_lastEntryDir     = 0;
double              g_lastEntryPrice   = 0.0;
double              g_lastEntryTP      = 0.0;

//+------------------------------------------------------------------+
//| Helper: Current tick timestamp in ms (works in Tester AND Live!) |
//+------------------------------------------------------------------+
ulong EAQ_NowMs()
{{
   MqlTick tk;
   if(SymbolInfoTick(_Symbol, tk) && tk.time_msc > 0)
      return (ulong)tk.time_msc;
   return (ulong)TimeCurrent() * 1000;
}}

//+------------------------------------------------------------------+
//| Helper: Check if closing deal belongs to this EA (SL/TP safe!)   |
//+------------------------------------------------------------------+
bool EAQ_IsOurDeal(const ulong dealTicket, const long magic)
{{
   if(HistoryDealGetInteger(dealTicket, DEAL_MAGIC) == magic)
      return true;
   long posId = HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);
   if(posId <= 0) return false;
   if(!HistorySelectByPosition(posId)) return false;
   int total = HistoryDealsTotal();
   for(int i = 0; i < total; i++)
   {{
      ulong tk = HistoryDealGetTicket(i);
      if(tk == 0) continue;
      ENUM_DEAL_ENTRY en = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(tk, DEAL_ENTRY);
      if((en == DEAL_ENTRY_IN || en == DEAL_ENTRY_INOUT) && HistoryDealGetInteger(tk, DEAL_MAGIC) == magic)
         return true;
   }}
   return false;
}}

//+------------------------------------------------------------------+
//| Exact 1:1 Colab `ind.calc_sma_atr` on closed bars (shift=1)      |
//+------------------------------------------------------------------+
double EAQ_CalcSmaAtrClosed(const string sym, const ENUM_TIMEFRAMES tf, const int period)
{{
   if(period <= 0) return 0.0;
   double highs[], lows[], closes[];
   ArraySetAsSeries(highs,  true);
   ArraySetAsSeries(lows,   true);
   ArraySetAsSeries(closes, true);
   int need = period + 1;
   if(CopyHigh(sym,  tf, 1, need, highs)  < need) return 0.0;
   if(CopyLow(sym,   tf, 1, need, lows)   < need) return 0.0;
   if(CopyClose(sym, tf, 1, need, closes) < need) return 0.0;

   double sumTR = 0.0;
   for(int i = 0; i < period; i++)
   {{
      double hl = highs[i] - lows[i];
      double hc = MathAbs(highs[i] - closes[i + 1]);
      double lc = MathAbs(lows[i]  - closes[i + 1]);
      sumTR += MathMax(hl, MathMax(hc, lc));
   }}
   return sumTR / (double)period;
}}

//+------------------------------------------------------------------+
//| Exact 1:1 Colab TradingView MACD (Signal = EMA9, NOT MT5 SMA9!)  |
//+------------------------------------------------------------------+
bool EAQ_CalcMacdEmaClosed(double &ml1, double &ms1, double &ml2, double &ms2)
{{
   const int N = 260;
   double mf[], ms[];
   ArraySetAsSeries(mf, false);
   ArraySetAsSeries(ms, false);
   if(CopyBuffer(hMacdFast, 0, 1, N, mf) < N) return false;
   if(CopyBuffer(hMacdSlow, 0, 1, N, ms) < N) return false;

   double alpha = 2.0 / ((double)InpMacdSignal + 1.0);
   double sig = mf[0] - ms[0];
   double prevLine = sig;
   double prevSig  = sig;
   double curLine  = sig;

   for(int i = 1; i < N; i++)
   {{
      prevLine = curLine;
      prevSig  = sig;
      curLine  = mf[i] - ms[i];
      sig      = alpha * curLine + (1.0 - alpha) * sig;
   }}
   ml1 = curLine;
   ms1 = sig;
   ml2 = prevLine;
   ms2 = prevSig;
   return true;
}}

//+------------------------------------------------------------------+
int OnInit()
{{
   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetDeviationInPoints(InpSlippagePoints);
   g_entryOrderMode   = EAQ_ParseOrderMode(InpEntryOrderMode);
   g_reentryOrderMode = EAQ_ParseOrderMode(InpReentryOrderMode);
   EAQ_LogBrokerSpecs(_Symbol);
   trade.ConfigureGuard(InpMaxSLUSD, (InpSLOnBarClose && !InpUseStopReentry), {tf_enum}, InpSessionStartMin, InpSessionEndMin, InpFriCloseMin, 10, true);

   hEmaFast  = iMA(_Symbol, {tf_enum}, InpEmaFast,  0, MODE_EMA, PRICE_CLOSE);
   hEmaSlow  = iMA(_Symbol, {tf_enum}, InpEmaSlow,  0, MODE_EMA, PRICE_CLOSE);
   hMacdFast = iMA(_Symbol, {tf_enum}, InpMacdFast, 0, MODE_EMA, PRICE_CLOSE);
   hMacdSlow = iMA(_Symbol, {tf_enum}, InpMacdSlow, 0, MODE_EMA, PRICE_CLOSE);
   hMacdVis  = iMACD(_Symbol, {tf_enum}, InpMacdFast, InpMacdSlow, InpMacdSignal, PRICE_CLOSE);

   if(hEmaFast == INVALID_HANDLE || hEmaSlow == INVALID_HANDLE || hMacdFast == INVALID_HANDLE || hMacdSlow == INVALID_HANDLE)
   {{
      Print("[ERROR] Failed to create EMA/MACD indicator handles.");
      return INIT_FAILED;
   }}
   if(InpDrawIndicators)
   {{
      EAQ_ChartAddIndicator(hEmaFast, 0);
      EAQ_ChartAddIndicator(hEmaSlow, 0);
      if(hMacdVis != INVALID_HANDLE)
         EAQ_ChartAddIndicator(hMacdVis, 1);
   }}
   g_dash.Init("EAQ_PRO_", StringFormat("{ea_name} {variant} | %s {tf_str} [Fixed %.2f]", _Symbol, InpFixedLot), InpShowDashboard);
   g_tg.Init(InpTgBotToken, InpTgChatID, InpUseTelegram);
   if(EAQ_IsVisualChart()) EventSetTimer(1);
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   EventKillTimer();
   g_dash.Destroy();
   ObjectsDeleteAll(0, "EAQ_OV_");
   if(hEmaFast  != INVALID_HANDLE) IndicatorRelease(hEmaFast);
   if(hEmaSlow  != INVALID_HANDLE) IndicatorRelease(hEmaSlow);
   if(hMacdFast != INVALID_HANDLE) IndicatorRelease(hMacdFast);
   if(hMacdSlow != INVALID_HANDLE) IndicatorRelease(hMacdSlow);
   if(hMacdVis  != INVALID_HANDLE) IndicatorRelease(hMacdVis);
}}

void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
{{
   g_dash.OnChartEvent(id, sparam);
}}

{live_tg_blk}

{manage_fn}

//+------------------------------------------------------------------+
void OnTick()
{{
   datetime barTime = iTime(_Symbol, {tf_enum}, 0);
   if(barTime != g_lastBarTime)
   {{
      g_lastBarTime    = barTime;
      g_pendingBarEval = true;
   }}
   bool mktOpenNow = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
   bool friCutNow  = EAQ_IsFridayCutoff(InpFriCloseMin);
   bool evalBarNow = (g_pendingBarEval && mktOpenNow && !friCutNow);

   ManageOpenPosition(evalBarNow);

   if(!evalBarNow)
   {{
      static datetime s_lastLiveSec = 0;
      datetime nowSec = TimeCurrent();
      if(InpShowDashboard && EAQ_IsVisualChart() && nowSec != s_lastLiveSec)
      {{
         s_lastLiveSec = nowSec;
         ulong tkL = 0; ENUM_POSITION_TYPE ptL = POSITION_TYPE_BUY; double opL = 0, slL = 0, tpL = 0;
         bool hasPosL = EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tkL, ptL, opL, slL, tpL);
         g_dash.RefreshLive(friCutNow ? "FRI_CUTOFF" : (mktOpenNow ? "LIVE" : "WKND_PAUSE"),
                            hasPosL ? ((ptL == POSITION_TYPE_BUY) ? "BUY" : "SELL") : "FLAT");
      }}
      return;
   }}
   if(iBars(_Symbol, {tf_enum}) < MathMax(InpWarmupBars, InpEmaSlow + 60))
   {{
      g_pendingBarEval = false;
      return;
   }}

   double eFastBuf[], eSlowBuf[];
   ArraySetAsSeries(eFastBuf, true);
   ArraySetAsSeries(eSlowBuf, true);
   if(CopyBuffer(hEmaFast, 0, 1, 2, eFastBuf) < 2) return;
   if(CopyBuffer(hEmaSlow, 0, 1, 2, eSlowBuf) < 2) return;

   double ml1 = 0.0, ms1 = 0.0, ml2 = 0.0, ms2 = 0.0;
   if(!EAQ_CalcMacdEmaClosed(ml1, ms1, ml2, ms2)) return;

   double atr1 = EAQ_CalcSmaAtrClosed(_Symbol, {tf_enum}, InpAtrPeriod);
   if(atr1 <= 0.0) return;

   // Clear pending_bar_eval only AFTER all indicator buffers succeed (1:1 exec_numba.py)
   g_pendingBarEval = false;

   double c1    = iClose(_Symbol, {tf_enum}, 1);
   double e100  = eFastBuf[0];
   double e200  = eSlowBuf[0];
   double emaGap = MathAbs(e100 - e200);

   bool minAtrOK = (InpMinAtrUsd <= 0.0)    || (atr1 >= InpMinAtrUsd);
   bool gapOK    = (InpMinEmaGapAtr <= 0.0) || (emaGap >= InpMinEmaGapAtr * atr1);

   bool tu = false, td = false;
   if(InpCtxMode == 0)      {{ tu = (c1 > e100); td = (c1 < e100); }}
   else if(InpCtxMode == 1) {{ tu = (c1 > e200); td = (c1 < e200); }}
   else                     {{ tu = (c1 > e100 && e100 > e200); td = (c1 < e100 && e100 < e200); }}

   bool mb = (ml2 <= ms2 && ml1 > ms1);
   bool ms = (ml2 >= ms2 && ml1 < ms1);
   if(InpTrigMode == 1)
   {{
      mb = mb && (ml1 < 0.0);
      ms = ms && (ml1 > 0.0);
   }}

   bool buySig  = minAtrOK && gapOK && tu && mb;
   bool sellSig = minAtrOK && gapOK && td && ms;

   ulong tk = 0; ENUM_POSITION_TYPE pt = POSITION_TYPE_BUY; double op = 0, sl = 0, tp = 0;
   bool hasPos   = EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tk, pt, op, sl, tp);
   bool mktOK    = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
   bool friCut   = EAQ_IsFridayCutoff(InpFriCloseMin);
   double todayPnL = EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber);

   if(InpShowDashboard && EAQ_IsVisualChart())
   {{
      double askD   = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      double bidD   = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      double slDistD = InpSlAtrMult * atr1;
      double tpRRD   = (InpSlAtrMult > 0.0) ? (InpTpAtrMult / InpSlAtrMult) : 3.0;
      string stStr   = friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE");
      string posStr  = hasPos ? ((pt == POSITION_TYPE_BUY) ? "BUY" : "SELL") : "FLAT";
      string lastStr = buySig ? "BUY_SIG" : (sellSig ? "SELL_SIG" : "SCANNING");
      string cfgStr  = StringFormat("EMA%d/%d MACD%d/%d/%d | RR=1:%.1f BE=%.1fR Cap=$%.0f",
                                    InpEmaFast, InpEmaSlow, InpMacdFast, InpMacdSlow, InpMacdSignal, tpRRD, InpBETriggerR, InpMaxSLUSD);
      g_dash.Update(
         InpFixedLot, InpMagicNumber, stStr, cfgStr,
         "BUY CONDITIONS (EMA TREND + GAP + MACD)",
         StringFormat("[1]TREND: %s | C1:%.2f E100:%.2f E200:%.2f", tu ? "PASS" : "WAIT", c1, e100, e200), tu,
         StringFormat("[2]GAP  : %s | Gap:%.2f >= %.2f (ATR:%.2f)", (gapOK && minAtrOK) ? "PASS" : "WAIT", emaGap, InpMinEmaGapAtr * atr1, atr1), (gapOK && minAtrOK),
         StringFormat("[3]MACD : %s | ML:%.3f > Sig:%.3f", mb ? "PASS" : "WAIT", ml1, ms1), mb,
         StringFormat("Ent %.2f | VirtSL %.2f | TP %.2f", askD, c1 - slDistD, askD + slDistD * tpRRD),
         "SELL CONDITIONS (EMA TREND + GAP + MACD)",
         StringFormat("[1]TREND: %s | C1:%.2f E100:%.2f E200:%.2f", td ? "PASS" : "WAIT", c1, e100, e200), td,
         StringFormat("[2]GAP  : %s | Gap:%.2f >= %.2f (ATR:%.2f)", (gapOK && minAtrOK) ? "PASS" : "WAIT", emaGap, InpMinEmaGapAtr * atr1, atr1), (gapOK && minAtrOK),
         StringFormat("[3]MACD : %s | ML:%.3f < Sig:%.3f", ms ? "PASS" : "WAIT", ml1, ms1), ms,
         StringFormat("Ent %.2f | VirtSL %.2f | TP %.2f", bidD, c1 + slDistD, bidD - slDistD * tpRRD),
         StringFormat("C1>EMA100>EMA200 & MACD xUp Sig(EMA%d)", InpMacdSignal),
         StringFormat("C1<EMA100<EMA200 & MACD xDn Sig(EMA%d)", InpMacdSignal),
         todayPnL, InpMaxDailyLoss, posStr, lastStr, atr1
      );
   }}

   EAQ_CheckAndNotifyCondPass(
      friCut ? "FRI_CUTOFF" : (mktOK ? "LIVE" : "WKND_PAUSE"),
      "[1]TREND UP", tu,
      StringFormat("[2]GAP %.2f", emaGap), (gapOK && minAtrOK),
      StringFormat("[3]MACD_UP %.3f", ml1), mb,
      "[1]TREND DN", td,
      StringFormat("[2]GAP %.2f", emaGap), (gapOK && minAtrOK),
      StringFormat("[3]MACD_DN %.3f", ml1), ms,
      todayPnL
   );

   if(hasPos || !mktOK || friCut) return;
   if(InpMaxDailyLoss > 0.0 && todayPnL <= -InpMaxDailyLoss) return;

   if(EAQ_ShouldDebugBar(iTime(_Symbol, {tf_enum}, 1), InpDebugBarTime, InpDebugPadBars, {tf_enum}))
   {{
      PrintFormat("[EAQ_DBG] bar1=%s | c1=%.2f e100=%.2f e200=%.2f | ml1=%.4f ms1=%.4f ml2=%.4f ms2=%.4f | atr1=%.3f gap=%.3f | buy=%d sell=%d",
                  TimeToString(iTime(_Symbol, {tf_enum}, 1), TIME_DATE|TIME_MINUTES),
                  c1, e100, e200, ml1, ms1, ml2, ms2, atr1, emaGap, (int)buySig, (int)sellSig);
   }}

   int curSigDir = buySig ? 1 : (sellSig ? -1 : 0);
   if((InpUseStopReentry || g_entryOrderMode != EAQ_ORDER_MARKET) && (curSigDir != g_lastEntryDir))
   {{
      int _nCanc = EAQ_CancelAllPending(_Symbol, InpMagicNumber);
      if(_nCanc > 0 || g_reentryArmed)
         PrintFormat("[EAQ_REENTRY] CANCELED on new bar (curSig=%d != lastDir=%d | deletedPending=%d | wasArmed=%d)",
                     curSigDir, g_lastEntryDir, _nCanc, (int)g_reentryArmed);
      g_reentryArmed = false;
   }}
   ulong _pTk = 0; ENUM_ORDER_TYPE _pTp = ORDER_TYPE_BUY_STOP;
   if(EAQ_HasPendingOrder(_Symbol, InpMagicNumber, _pTk, _pTp)) return;

   if(!buySig && !sellSig) return;

   double rawSlDist = InpSlAtrMult * atr1;
   if(rawSlDist <= 0.05) return;

   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double entryRef = buySig ? ask : bid;
   double rawSL = NormalizeDouble(buySig ? (c1 - rawSlDist) : (c1 + rawSlDist), _Digits);
   if(buySig && rawSL >= entryRef) return;
   if(sellSig && rawSL <= entryRef) return;

   double slDist = MathAbs(entryRef - rawSL);
   double tpRR   = (InpSlAtrMult > 0.0) ? (InpTpAtrMult / InpSlAtrMult) : 3.0;

   if(buySig)
      EAQ_ExecuteEntry(true, slDist, tpRR, {_mql_str(variant)});
   else if(sellSig)
      EAQ_ExecuteEntry(false, slDist, tpRR, {_mql_str(variant)});
}}
"""


def _gen_ssl_hybrid(ea_name: str, variant: str, symbol: str, tf_str: str, params: Dict[str, Any]) -> str:
    tf_enum     = _mql_tf(tf_str)
    ma_type     = str(_pget(params, ("InpMAType", "MA_TYPE", "ma_type"), "HMA")).strip().upper()
    base_len    = int(_pget(params, ("InpBaseLen", "BASE_LEN", "base_len"), 60))
    multy       = float(_pget(params, ("InpMulty", "MULTY", "multy"), 0.2))
    use_tr      = bool(_pget(params, ("InpUseTrueRange", "USE_TRUE_RANGE", "use_true_range"), True))
    atr_len     = int(_pget(params, ("InpAtrLen", "ATR_LEN", "atr_len"), 14))
    atr_mult    = float(_pget(params, ("InpAtrMult", "ATR_MULT", "atr_mult"), 1.0))
    atr_smooth  = str(_pget(params, ("InpAtrSmoothing", "ATR_SMOOTHING", "atr_smoothing"), "WMA")).strip().upper()
    sl_atr_mult = float(_pget(params, ("InpSLATRMult", "SL_ATR_MULT", "sl_atr_mult"), 1.5))
    tp_rr       = float(_pget(params, ("InpTPRR", "InpTP_RR", "TP_RR", "tp_rr"), 1000.0))
    rev_on_sig  = bool(_pget(params, ("InpReverseOnSig", "REVERSE_ON_SIG", "reverse_on_sig"), True))
    slope_filt  = bool(_pget(params, ("InpUseBBMCSlopeFilter", "USE_BBMC_SLOPE_FILTER", "use_bbmc_slope_filter"), True))
    fast_exit   = bool(_pget(params, ("InpFastExitNoSlope", "FAST_EXIT_NO_SLOPE", "fast_exit_no_slope"), True))
    confirm_b   = int(_pget(params, ("InpConfirmBars", "CONFIRM_BARS", "confirm_bars"), 1))
    max_dist    = float(_pget(params, ("InpMaxDistBBMCATR", "MAX_DIST_BBMC_ATR", "max_dist_bbmc_atr"), 0.0))
    skip_viol   = bool(_pget(params, ("InpSkipCandleViol", "SKIP_CANDLE_VIOL", "skip_candle_viol"), False))
    warmup      = int(_pget(params, ("InpWarmupBars", "WARMUP_BARS", "warmup_bars"), 120))

    rp = dict(params)
    if "InpMinSLUSD" not in rp and "MIN_SL_USD" not in rp and "min_sl_usd" not in rp:
        rp["InpMinSLUSD"] = 1.0
    if "InpMaxSLUSD" not in rp and "MAX_SL_USD" not in rp and "max_sl_usd" not in rp:
        rp["InpMaxSLUSD"] = 20.0

    risk_inputs = _render_common_risk_inputs(rp, magic_default=202655)
    manage_fn   = _render_common_manage_block(tf_enum)
    live_tg_blk = _render_common_live_and_tg_block(ea_name, variant, tf_str)

    return f"""//+------------------------------------------------------------------+
//| {ea_name}_{variant}.mq5 — Auto-Generated by ea_core.mq5_gen      |
//| Preset: SSL_HYBRID ({symbol} {tf_str}) | 1:1 Colab Parity        |
//| Exact Pine/Colab Math: HMA/EMA Baseline + ColorFlip + ReverseSig |
//+------------------------------------------------------------------+
#property copyright "nguyentrict2021 / ea-quant-core (Auto-Generated)"
#property version   "1.00"
#property strict

#define EAQ_STRICT_WILDER_ADX
#include <EAQuant\\RiskGuard.mqh>
#include <EAQuant\\Indicators.mqh>
#include <EAQuant\\Dashboard.mqh>
#include <EAQuant\\TelegramNotifier.mqh>

//--- SSL Hybrid Strategy Parameters ({variant})
input string        InpMAType             = "{ma_type}";   // Baseline MA Type: HMA, EMA, SMA, WMA
input int           InpBaseLen            = {base_len};      // Baseline Channel Period (BBMC)
input double        InpMulty              = {multy:.2f};    // Baseline Channel Width Multiplier
input bool          InpUseTrueRange       = {_mql_bool(use_tr)};   // Use True Range for Baseline Channel
input int           InpAtrLen             = {atr_len};      // ATR Period
input double        InpAtrMult            = {atr_mult:.2f};    // ATR Multiplier (Candle Violation)
input string        InpAtrSmoothing       = "{atr_smooth}";   // ATR Smoothing: WMA, RMA, SMA, EMA
input double        InpSLATRMult          = {sl_atr_mult:.2f};    // Virtual SL ATR Multiplier
input double        InpTPRR               = {tp_rr:.2f}; // TP Risk:Reward (0 or >=100 = No Fixed TP)
input bool          InpReverseOnSig       = {_mql_bool(rev_on_sig)};   // Close & Reverse on Opposite Signal
input bool          InpUseBBMCSlopeFilter = {_mql_bool(slope_filt)};   // Require BBMC Slope (trend_state) for Entry
input bool          InpFastExitNoSlope    = {_mql_bool(fast_exit)};   // Fast Exit on Color Flip (No Slope Needed)
input int           InpConfirmBars        = {confirm_b};       // Consecutive Confirm Bars for Color Flip
input double        InpMaxDistBBMCATR     = {max_dist:.2f};    // Max |Close-BBMC|/ATR Filter (0=Off)
input bool          InpSkipCandleViol     = {_mql_bool(skip_viol)};  // Skip CandleSize Violation Bars
input int           InpWarmupBars         = {warmup};     // Warmup Bars

{risk_inputs}

CEAQTrade         trade;
CEAQProDashboard  g_dash;
CTelegramNotifier g_tg;
datetime          g_lastBarTime    = 0;
bool              g_pendingBarEval = false;
double            g_virtSL         = 0.0;
double            g_initRiskDist   = 0.0;

//--- Backward-compatible MT5 Order Mode & StopLevel helpers
#ifndef EAQ_RISKGUARD_V2_PENDING
enum ENUM_EAQ_ORDER_MODE
{{
   EAQ_ORDER_MARKET = 0,
   EAQ_ORDER_STOP   = 1,
   EAQ_ORDER_LIMIT  = 2
}};
ENUM_EAQ_ORDER_MODE EAQ_ParseOrderMode(const string raw)
{{
   string s = raw;
   int barPos = StringFind(s, "||");
   if(barPos >= 0) s = StringSubstr(s, 0, barPos);
   StringTrimLeft(s); StringTrimRight(s); StringToUpper(s);
   if(s == "STOP"  || s == "BUY_STOP"  || s == "SELL_STOP"  || s == "1") return EAQ_ORDER_STOP;
   if(s == "LIMIT" || s == "BUY_LIMIT" || s == "SELL_LIMIT" || s == "2") return EAQ_ORDER_LIMIT;
   return EAQ_ORDER_MARKET;
}}
bool EAQ_HasPendingOrder(const string sym, const long magic, ulong &outTicket, ENUM_ORDER_TYPE &outType)
{{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      outTicket = tk;
      outType   = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      return true;
   }}
   return false;
}}
void EAQ_LogBrokerSpecs(const string sym)
{{
   PrintFormat("[EAQ BROKER SPECS] %s | StopLevel=%d pts | FreezeLevel=%d pts | SwapLong=%.2f | SwapShort=%.2f | Swap3Day=%d | ContractSize=%.1f",
               sym,
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL),
               (int)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL),
               SymbolInfoDouble(sym, SYMBOL_SWAP_LONG),
               SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT),
               (int)SymbolInfoInteger(sym, SYMBOL_SWAP_ROLLOVER3DAYS),
               SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE));
}}
#endif

double EAQ_GetStopLevelDist(const string sym, const double extraStopPts = 0.0)
{{
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   if(pt <= 0.0) pt = _Point;
   double bStop   = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL);
   double bFreeze = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL);
   return MathMax(MathMax(bStop, bFreeze), extraStopPts) * pt;
}}

int EAQ_CancelAllPending(const string sym, const long magic)
{{
   if(!EAQ_IsMarketTradeAllowed(sym, InpSessionStartMin, InpSessionEndMin))
      return 0;
   int deleted = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) != sym) continue;
      if(magic >= 0 && OrderGetInteger(ORDER_MAGIC) != magic) continue;
      if(trade.OrderDelete(tk))
         deleted++;
   }}
   return deleted;
}}

//--- MT5 Order Mode & Stop Re-Entry State Globals
ENUM_EAQ_ORDER_MODE g_entryOrderMode   = EAQ_ORDER_MARKET;
ENUM_EAQ_ORDER_MODE g_reentryOrderMode = EAQ_ORDER_STOP;
bool                g_reentryArmed     = false;
int                 g_reentryDir       = 0;
double              g_reentryPrice     = 0.0;
double              g_reentryTP        = 0.0;
ulong               g_reentryReadyMs   = 0;
int                 g_lastEntryDir     = 0;
double              g_lastEntryPrice   = 0.0;
double              g_lastEntryTP      = 0.0;

ulong EAQ_NowMs()
{{
   MqlTick tk;
   if(SymbolInfoTick(_Symbol, tk) && tk.time_msc > 0)
      return (ulong)tk.time_msc;
   return (ulong)TimeCurrent() * 1000;
}}

bool EAQ_IsOurDeal(const ulong dealTicket, const long magic)
{{
   if(HistoryDealGetInteger(dealTicket, DEAL_MAGIC) == magic)
      return true;
   long posId = HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);
   if(posId <= 0) return false;
   if(!HistorySelectByPosition(posId)) return false;
   int total = HistoryDealsTotal();
   for(int i = 0; i < total; i++)
   {{
      ulong tk = HistoryDealGetTicket(i);
      if(tk == 0) continue;
      ENUM_DEAL_ENTRY en = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(tk, DEAL_ENTRY);
      if((en == DEAL_ENTRY_IN || en == DEAL_ENTRY_INOUT) && HistoryDealGetInteger(tk, DEAL_MAGIC) == magic)
         return true;
   }}
   return false;
}}

//--- Exact 1:1 Pine / Colab Moving Averages (Chronological: 0 = oldest, n-1 = shift 1)
void EAQ_SslSMA(const double &src[], const int n, const int period, double &out[])
{{
   ArrayResize(out, n);
   ArrayInitialize(out, 0.0);
   int p = MathMax(1, period);
   double s = 0.0;
   for(int i = 0; i < n; i++)
   {{
      s += src[i];
      if(i >= p) s -= src[i - p];
      out[i] = (i >= p - 1) ? (s / (double)p) : (s / (double)(i + 1));
   }}
}}

void EAQ_SslEMA(const double &src[], const int n, const int period, double &out[])
{{
   ArrayResize(out, n);
   int p = MathMax(1, period);
   double alpha = 2.0 / ((double)p + 1.0);
   out[0] = src[0];
   for(int i = 1; i < n; i++)
      out[i] = alpha * src[i] + (1.0 - alpha) * out[i - 1];
}}

void EAQ_SslRMA(const double &src[], const int n, const int period, double &out[])
{{
   ArrayResize(out, n);
   int p = MathMax(1, period);
   double alpha = 1.0 / (double)p;
   out[0] = src[0];
   for(int i = 1; i < n; i++)
      out[i] = alpha * src[i] + (1.0 - alpha) * out[i - 1];
}}

void EAQ_SslWMA(const double &src[], const int n, const int period, double &out[])
{{
   ArrayResize(out, n);
   ArrayInitialize(out, 0.0);
   int p = MathMax(1, period);
   double denom = (double)p * (double)(p + 1) * 0.5;
   for(int i = 0; i < n; i++)
   {{
      if(i < p - 1)
      {{
         double num = 0.0, den = 0.0;
         for(int k = 0; k <= i; k++)
         {{
            double w = (double)(k + 1);
            num += src[k] * w;
            den += w;
         }}
         out[i] = (den > 0.0) ? (num / den) : src[i];
      }}
      else
      {{
         double num = 0.0;
         for(int k = 0; k < p; k++)
            num += src[i - p + 1 + k] * (double)(k + 1);
         out[i] = num / denom;
      }}
   }}
}}

void EAQ_SslHMA(const double &src[], const int n, const int period, double &out[])
{{
   int p = MathMax(2, period);
   int halfP = MathMax(1, p / 2);
   int sqrtP = MathMax(1, (int)MathRound(MathSqrt((double)p)));
   double wHalf[], wFull[], diff[];
   EAQ_SslWMA(src, n, halfP, wHalf);
   EAQ_SslWMA(src, n, p, wFull);
   ArrayResize(diff, n);
   for(int i = 0; i < n; i++)
      diff[i] = 2.0 * wHalf[i] - wFull[i];
   EAQ_SslWMA(diff, n, sqrtP, out);
}}

void EAQ_SslCalcMA(const string maType, const double &src[], const int n, const int period, double &out[])
{{
   string mt = maType;
   StringToUpper(mt);
   if(mt == "EMA")      EAQ_SslEMA(src, n, period, out);
   else if(mt == "SMA") EAQ_SslSMA(src, n, period, out);
   else if(mt == "WMA") EAQ_SslWMA(src, n, period, out);
   else if(mt == "RMA") EAQ_SslRMA(src, n, period, out);
   else                 EAQ_SslHMA(src, n, period, out);
}}

void EAQ_DrawSslBaseline(const datetime &bt[], const double &bbmc[], const int &bcol[], const int n, const int lookback = 80)
{{
   if(!InpDrawIndicators || !EAQ_IsVisualChart() || n < 3) return;
   int start = MathMax(1, n - lookback);
   for(int i = start; i < n; i++)
   {{
      string nm = StringFormat("EAQ_OV_SSL_%d", i - start);
      color col = (bcol[i] == 1) ? C'0,195,255' : ((bcol[i] == -1) ? C'255,0,98' : clrGray);
      if(ObjectFind(0, nm) < 0)
         ObjectCreate(0, nm, OBJ_TREND, 0, bt[i - 1], bbmc[i - 1], bt[i], bbmc[i]);
      else
      {{
         ObjectMove(0, nm, 0, bt[i - 1], bbmc[i - 1]);
         ObjectMove(0, nm, 1, bt[i], bbmc[i]);
      }}
      ObjectSetInteger(0, nm, OBJPROP_COLOR, col);
      ObjectSetInteger(0, nm, OBJPROP_WIDTH, 2);
      ObjectSetInteger(0, nm, OBJPROP_RAY_LEFT, false);
      ObjectSetInteger(0, nm, OBJPROP_RAY_RIGHT, false);
      ObjectSetInteger(0, nm, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, nm, OBJPROP_HIDDEN, true);
   }}
}}

//+------------------------------------------------------------------+
int OnInit()
{{
   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetDeviationInPoints(InpSlippagePoints);
   g_entryOrderMode   = EAQ_ParseOrderMode(InpEntryOrderMode);
   g_reentryOrderMode = EAQ_ParseOrderMode(InpReentryOrderMode);
   EAQ_LogBrokerSpecs(_Symbol);
   trade.ConfigureGuard(InpMaxSLUSD, (InpSLOnBarClose && !InpUseStopReentry), {tf_enum}, InpSessionStartMin, InpSessionEndMin, InpFriCloseMin, 10, true);

   g_dash.Init("EAQ_PRO_", StringFormat("{ea_name} {variant} | %s {tf_str} [Fixed %.2f]", _Symbol, InpFixedLot), InpShowDashboard);
   g_tg.Init(InpTgBotToken, InpTgChatID, InpUseTelegram);
   if(EAQ_IsVisualChart()) EventSetTimer(1);
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   EventKillTimer();
   g_dash.Destroy();
   ObjectsDeleteAll(0, "EAQ_OV_");
}}

void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
{{
   g_dash.OnChartEvent(id, sparam);
}}

{live_tg_blk}

{manage_fn}

//+------------------------------------------------------------------+
void OnTick()
{{
   datetime barTime = iTime(_Symbol, {tf_enum}, 0);
   if(barTime != g_lastBarTime)
   {{
      g_lastBarTime    = barTime;
      g_pendingBarEval = true;
   }}
   bool mktOpenNow = EAQ_IsMarketTradeAllowed(_Symbol, InpSessionStartMin, InpSessionEndMin);
   bool friCutNow  = EAQ_IsFridayCutoff(InpFriCloseMin);
   bool evalBarNow = (g_pendingBarEval && mktOpenNow && !friCutNow);

   ManageOpenPosition(evalBarNow);

   if(!evalBarNow)
   {{
      static datetime s_lastLiveSec = 0;
      datetime nowSec = TimeCurrent();
      if(InpShowDashboard && EAQ_IsVisualChart() && nowSec != s_lastLiveSec)
      {{
         s_lastLiveSec = nowSec;
         ulong tkL = 0; ENUM_POSITION_TYPE ptL = POSITION_TYPE_BUY; double opL = 0, slL = 0, tpL = 0;
         bool hasPosL = EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tkL, ptL, opL, slL, tpL);
         g_dash.RefreshLive(friCutNow ? "FRI_CUTOFF" : (mktOpenNow ? "LIVE" : "WKND_PAUSE"),
                            hasPosL ? ((ptL == POSITION_TYPE_BUY) ? "BUY" : "SELL") : "FLAT");
      }}
      return;
   }}

   int N = MathMax(InpBaseLen * 4 + 120, MathMax(InpWarmupBars + 40, 360));
   if(iBars(_Symbol, {tf_enum}) < N + 5)
   {{
      g_pendingBarEval = false;
      return;
   }}

   datetime bt[];
   double bo[], bh[], bl[], bc[];
   ArraySetAsSeries(bt, false);
   ArraySetAsSeries(bo, false);
   ArraySetAsSeries(bh, false);
   ArraySetAsSeries(bl, false);
   ArraySetAsSeries(bc, false);
   if(CopyTime(_Symbol,  {tf_enum}, 1, N, bt) < N) return;
   if(CopyOpen(_Symbol,  {tf_enum}, 1, N, bo) < N) return;
   if(CopyHigh(_Symbol,  {tf_enum}, 1, N, bh) < N) return;
   if(CopyLow(_Symbol,   {tf_enum}, 1, N, bl) < N) return;
   if(CopyClose(_Symbol, {tf_enum}, 1, N, bc) < N) return;

   // Clear pending_bar_eval only AFTER all OHLC buffers succeed (1:1 exec_numba.py)
   g_pendingBarEval = false;

   // 1. True Range & ATR (Exact Pine/Colab Smoothing: WMA/RMA/SMA/EMA)
   double tr[], rng[], atrArr[], bbmc[], rngMa[];
   ArrayResize(tr, N);
   ArrayResize(rng, N);
   tr[0] = bh[0] - bl[0];
   rng[0] = tr[0];
   for(int i = 1; i < N; i++)
   {{
      double hl = bh[i] - bl[i];
      double hc = MathAbs(bh[i] - bc[i - 1]);
      double lc = MathAbs(bl[i] - bc[i - 1]);
      tr[i]  = MathMax(hl, MathMax(hc, lc));
      rng[i] = InpUseTrueRange ? tr[i] : hl;
   }}
   EAQ_SslCalcMA(InpAtrSmoothing, tr, N, InpAtrLen, atrArr);
   EAQ_SslCalcMA(InpMAType, bc, N, InpBaseLen, bbmc);
   EAQ_SslEMA(rng, N, InpBaseLen, rngMa);

   // 2. Baseline Color & Trend State Machine (1:1 Colab SSL_Hybrid)
   int bcol[], tstate[];
   ArrayResize(bcol, N);
   ArrayResize(tstate, N);
   int cfN = MathMax(1, InpConfirmBars);

   for(int i = 0; i < N; i++)
   {{
      int prevC = (i > 0) ? bcol[i - 1] : 0;
      bool bullOK = true, bearOK = true;
      for(int k = 0; k < cfN; k++)
      {{
         int j = i - k;
         if(j < 0) {{ bullOK = false; bearOK = false; break; }}
         double uk = bbmc[j] + rngMa[j] * InpMulty;
         double lk = bbmc[j] - rngMa[j] * InpMulty;
         if(!(bc[j] > uk)) bullOK = false;
         if(!(bc[j] < lk)) bearOK = false;
      }}
      if(bullOK)      bcol[i] = 1;
      else if(bearOK) bcol[i] = -1;
      else            bcol[i] = prevC;

      int prevT = (i > 0) ? tstate[i - 1] : 0;
      bool sUp = (i > 0) && (bbmc[i] > bbmc[i - 1]);
      bool sDn = (i > 0) && (bbmc[i] < bbmc[i - 1]);
      if(InpUseBBMCSlopeFilter)
      {{
         if(bcol[i] == 1 && sUp)       tstate[i] = 1;
         else if(bcol[i] == -1 && sDn) tstate[i] = -1;
         else                          tstate[i] = prevT;
      }}
      else
      {{
         tstate[i] = bcol[i];
      }}
   }}

   int last = N - 1;
   double c1    = bc[last];
   double o1    = bo[last];
   double bbmc1 = bbmc[last];
   double uk1   = bbmc1 + rngMa[last] * InpMulty;
   double lk1   = bbmc1 - rngMa[last] * InpMulty;
   double atr1  = atrArr[last];
   if(atr1 <= 0.0) return;

   bool rawBuyFlip  = (bcol[last - 1] == -1 && bcol[last] == 1);
   bool rawSellFlip = (bcol[last - 1] == 1  && bcol[last] == -1);
   bool buySig      = (tstate[last - 1] == -1 && tstate[last] == 1);
   bool sellSig     = (tstate[last - 1] == 1  && tstate[last] == -1);

   bool candleViol = (MathAbs(c1 - o1) > atr1) && (c1 + atr1 * InpAtrMult > bbmc1) && (c1 - atr1 * InpAtrMult < bbmc1);
   double distAtr  = MathAbs(c1 - bbmc1) / atr1;
   bool violOK     = (!InpSkipCandleViol) || (!candleViol);
   bool distOK     = (InpMaxDistBBMCATR <= 0.0) || (distAtr <= InpMaxDistBBMCATR);

   buySig  = buySig  && violOK && distOK;
   sellSig = sellSig && violOK && distOK;

   int curSigDir = buySig ? 1 : (sellSig ? -1 : 0);
   int rawFlipDir = rawBuyFlip ? 1 : (rawSellFlip ? -1 : 0);
   int exitSigDir = (InpReverseOnSig && InpFastExitNoSlope) ? rawFlipDir : curSigDir;

   EAQ_DrawSslBaseline(bt, bbmc, bcol, N, 80);

   ulong tk = 0; ENUM_POSITION_TYPE pt = POSITION_TYPE_BUY; double op = 0, sl = 0, tp = 0;
   bool hasPos     = EAQ_HasOpenPosition(_Symbol, InpMagicNumber, tk, pt, op, sl, tp);
   double todayPnL = EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber);

   // 3. Reverse / Fast Exit on Opposite Signal (1:1 exec_numba.py reverse_on_sig + bar_exit_sig)
   if(hasPos && InpReverseOnSig && exitSigDir != 0)
   {{
      int posDir = (pt == POSITION_TYPE_BUY) ? 1 : -1;
      if(exitSigDir == -posDir)
      {{
         if(trade.PositionClose(tk))
         {{
            g_virtSL       = 0.0;
            g_initRiskDist = 0.0;
            EAQ_ClearTVPositionBox();
            hasPos = false;
            todayPnL = EAQ_GetTodayClosedPnL(_Symbol, InpMagicNumber);
         }}
      }}
   }}

   if(InpShowDashboard && EAQ_IsVisualChart())
   {{
      double askD   = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      double bidD   = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      double slD    = MathMax(EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMinSLUSD),
                              MathMin(atr1 * InpSLATRMult, EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMaxSLUSD)));
      string stStr  = friCutNow ? "FRI_CUTOFF" : (mktOpenNow ? "LIVE" : "WKND_PAUSE");
      string posStr = hasPos ? ((pt == POSITION_TYPE_BUY) ? "BUY" : "SELL") : "FLAT";
      string lstStr = buySig ? "BUY_SIG" : (sellSig ? "SELL_SIG" : "SCANNING");
      string cfgStr = StringFormat("SSL %s%d | SL=%.1fxATR Cap=$%.0f BE=%.1fR",
                                   InpMAType, InpBaseLen, InpSLATRMult, InpMaxSLUSD, InpBETriggerR);
      bool sUp1 = (bbmc[last] > bbmc[last - 1]);
      bool sDn1 = (bbmc[last] < bbmc[last - 1]);
      g_dash.Update(
         InpFixedLot, InpMagicNumber, stStr, cfgStr,
         "BUY CONDITIONS (SSL BASELINE + SLOPE)",
         StringFormat("[1]COLOR: %s | C1:%.2f > UK:%.2f", (bcol[last] == 1) ? "GREEN" : "RED", c1, uk1), (bcol[last] == 1),
         StringFormat("[2]SLOPE: %s | BBMC:%.2f (%s)", sUp1 ? "UP" : "DN", bbmc1, InpUseBBMCSlopeFilter ? "REQ" : "OPT"), (!InpUseBBMCSlopeFilter || sUp1),
         StringFormat("[3]FILT : %s | Dist:%.2fATR Viol:%d", (violOK && distOK) ? "PASS" : "WAIT", distAtr, (int)candleViol), (violOK && distOK),
         StringFormat("Ent %.2f | VirtSL %.2f | Rev:%d", askD, c1 - slD, (int)InpReverseOnSig),
         "SELL CONDITIONS (SSL BASELINE + SLOPE)",
         StringFormat("[1]COLOR: %s | C1:%.2f < LK:%.2f", (bcol[last] == -1) ? "RED" : "GREEN", c1, lk1), (bcol[last] == -1),
         StringFormat("[2]SLOPE: %s | BBMC:%.2f (%s)", sDn1 ? "DN" : "UP", bbmc1, InpUseBBMCSlopeFilter ? "REQ" : "OPT"), (!InpUseBBMCSlopeFilter || sDn1),
         StringFormat("[3]FILT : %s | Dist:%.2fATR Viol:%d", (violOK && distOK) ? "PASS" : "WAIT", distAtr, (int)candleViol), (violOK && distOK),
         StringFormat("Ent %.2f | VirtSL %.2f | FastEx:%d", bidD, c1 + slD, (int)InpFastExitNoSlope),
         StringFormat("SSL %s%d Red->Green + SlopeUp", InpMAType, InpBaseLen),
         StringFormat("SSL %s%d Green->Red + SlopeDn", InpMAType, InpBaseLen),
         todayPnL, InpMaxDailyLoss, posStr, lstStr, atr1
      );
   }}

   EAQ_CheckAndNotifyCondPass(
      friCutNow ? "FRI_CUTOFF" : (mktOpenNow ? "LIVE" : "WKND_PAUSE"),
      "[1]SSL GREEN", (bcol[last] == 1),
      "[2]BBMC UP", (!InpUseBBMCSlopeFilter || bbmc[last] > bbmc[last - 1]),
      "[3]BUY FLIP", buySig,
      "[1]SSL RED", (bcol[last] == -1),
      "[2]BBMC DN", (!InpUseBBMCSlopeFilter || bbmc[last] < bbmc[last - 1]),
      "[3]SELL FLIP", sellSig,
      todayPnL
   );

   if(hasPos || !mktOpenNow || friCutNow) return;
   if(InpMaxDailyLoss > 0.0 && todayPnL <= -InpMaxDailyLoss) return;

   if(!buySig && !sellSig) return;

   double minD = EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMinSLUSD);
   double maxD = EAQ_UsdToPriceDist(_Symbol, InpFixedLot, InpMaxSLUSD);
   double slDist = atr1 * InpSLATRMult;
   if(minD > 0.0 && slDist < minD) slDist = minD;
   if(maxD > 0.0 && slDist > maxD) slDist = maxD;
   if(slDist <= 0.05) return;

   double effTpRR = (InpTPRR > 0.0 && InpTPRR < 100.0) ? InpTPRR : 0.0;

   if(buySig)
      EAQ_ExecuteEntry(true, slDist, effTpRR, {_mql_str(variant)});
   else if(sellSig)
      EAQ_ExecuteEntry(false, slDist, effTpRR, {_mql_str(variant)});
}}
"""


def _gen_grid_hedge(ea_name: str, variant: str, symbol: str, tf_str: str, params: Dict[str, Any]) -> str:
    """Full 1:1 MQL5 generator for Symmetric Arithmetic Grid Hedge (Đối xứng 2 chiều)."""
    tf_enum   = _mql_tf(tf_str)
    magic     = int(_pget(params, ("InpMagic", "MAGIC"), 260880))
    init_lot  = float(_pget(params, ("InpInitLot", "INIT_LOT", "init_lot", "InpLotSize", "LOT_SIZE"), 0.01))
    lot_inc   = float(_pget(params, ("InpLotInc", "LOT_INC", "lot_inc"), 0.01))
    default_step = 0.00100 if str(symbol).upper() != "XAUUSD" else 1.00
    grid_step = float(_pget(params, ("InpGridStep", "STEP", "step_price"), default_step))
    target_usd = float(_pget(params, ("InpTargetProfitUSD", "TARGET_PROFIT", "target_profit_usd"), 1.0))
    max_levels = int(_pget(params, ("InpMaxLevels", "MAX_LEVELS", "max_levels"), 0))
    start_min  = int(_pget(params, ("InpStartMin", "START_MIN", "start_min"), 65))
    end_min    = int(_pget(params, ("InpEndMin", "END_MIN", "end_min"), 1435))
    max_sl_usd = float(_pget(params, ("InpMaxSLUSD", "MAX_SL_USD", "HARD_SL_CAP"), 0.0))

    return f"""//+------------------------------------------------------------------+
//| {ea_name}_{variant}.mq5 — Auto-generated by ea_core.mq5_gen      |
//| Preset: grid_hedge (Symmetric Arithmetic Grid Hedge 2-Way)       |
//| 1:1 Colab Parity (CEAQTrade + Session Lock + CEAQProDashboard)   |
//+------------------------------------------------------------------+
#property copyright "AutoEA Quant Core (ea_core.mq5_gen)"
#property version   "1.00"
#property strict

#define EAQ_STRICT_WILDER_ADX
#include <EAQuant\\RiskGuard.mqh>
#include <EAQuant\\Indicators.mqh>
#include <EAQuant\\Dashboard.mqh>

input string          InpEAName           = {_mql_str(ea_name)};
input string          InpVariant          = {_mql_str(variant)};
input ENUM_TIMEFRAMES InpTimeframe        = {tf_enum};
input long            InpMagic            = {magic};
input double          InpInitLot          = {init_lot:.2f};
input double          InpLotInc           = {lot_inc:.2f};
input double          InpGridStep         = {grid_step:.5f};
input double          InpTargetProfitUSD  = {target_usd:.2f};
input int             InpMaxLevels        = {max_levels};      // 0 = Unlimited
input int             InpStartMin         = {start_min};       // 01:05
input int             InpEndMin           = {end_min};         // 23:55
input double          InpMaxSLUSD         = {max_sl_usd:.2f};  // 0 = Basket Equity Exit Only
input bool            InpShowDashboard    = true;
input bool            InpShowChartLevels  = true;

CEAQTrade        g_trade;
CEAQProDashboard g_dash;

bool   g_cycleActive  = false;
int    g_cycleId      = 0;
double g_equityA      = 0.0;
int    g_buyLv        = 0;
int    g_sellLv       = 0;
double g_lastBuyOpen  = 0.0;
double g_lastSellOpen = 0.0;

//+------------------------------------------------------------------+
//| Helpers: Count & Close All Positions of this EA                  |
//+------------------------------------------------------------------+
void EAQ_ScanGridState(int &bLv, int &sLv, double &bLot, double &sLot, double &lastB, double &lastS)
{{
   bLv = 0; sLv = 0; bLot = 0.0; sLot = 0.0; lastB = 0.0; lastS = 0.0;
   datetime lastBt = 0, lastSt = 0;
   int total = PositionsTotal();
   for(int i = 0; i < total; i++)
   {{
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      long ptype = PositionGetInteger(POSITION_TYPE);
      double vol = PositionGetDouble(POSITION_VOLUME);
      double prc = PositionGetDouble(POSITION_PRICE_OPEN);
      datetime ot = (datetime)PositionGetInteger(POSITION_TIME);
      if(ptype == POSITION_TYPE_BUY)
      {{
         bLv++; bLot += vol;
         if(ot >= lastBt) {{ lastBt = ot; lastB = prc; }}
      }}
      else if(ptype == POSITION_TYPE_SELL)
      {{
         sLv++; sLot += vol;
         if(ot >= lastSt) {{ lastSt = ot; lastS = prc; }}
      }}
   }}
}}

bool EAQ_CloseAllCyclePositions()
{{
   bool allClosed = true;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {{
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      if(!g_trade.PositionClose(ticket))
         allClosed = false;
   }}
   return allClosed;
}}

double EAQ_NormalizeLot(double lot)
{{
   double vmin  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double vmax  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double vstep = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(vstep <= 0.0) vstep = 0.01;
   double out = MathFloor(lot / vstep + 1e-9) * vstep;
   if(out < vmin) out = vmin;
   if(out > vmax) out = vmax;
   return NormalizeDouble(out, 2);
}}

bool EAQ_StartNewCycle()
{{
   double eqBeforeOpen = AccountInfoDouble(ACCOUNT_EQUITY);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double lot = EAQ_NormalizeLot(InpInitLot);
   string cmt = StringFormat("GH_C%d_INIT", g_cycleId + 1);
   bool okB = g_trade.Buy(lot, _Symbol, ask, 0.0, 0.0, cmt);
   bool okS = g_trade.Sell(lot, _Symbol, bid, 0.0, 0.0, cmt);
   if(okB && okS)
   {{
      g_cycleId++;
      g_cycleActive  = true;
      g_buyLv        = 1;
      g_sellLv       = 1;
      g_lastBuyOpen  = ask;
      g_lastSellOpen = bid;
      g_equityA      = eqBeforeOpen;
      return true;
   }}
   return false;
}}

void EAQ_DrawGridLevels()
{{
   if(!InpShowChartLevels) return;
   if(g_lastBuyOpen > 0.0)
   {{
      string nB = "EAQ_OV_GRID_NEXT_BUY";
      if(ObjectFind(0, nB) < 0) ObjectCreate(0, nB, OBJ_HLINE, 0, 0, g_lastBuyOpen - InpGridStep);
      ObjectSetDouble(0, nB, OBJPROP_PRICE, g_lastBuyOpen - InpGridStep);
      ObjectSetInteger(0, nB, OBJPROP_COLOR, clrDodgerBlue);
      ObjectSetInteger(0, nB, OBJPROP_STYLE, STYLE_DOT);
   }}
   if(g_lastSellOpen > 0.0)
   {{
      string nS = "EAQ_OV_GRID_NEXT_SELL";
      if(ObjectFind(0, nS) < 0) ObjectCreate(0, nS, OBJ_HLINE, 0, 0, g_lastSellOpen + InpGridStep);
      ObjectSetDouble(0, nS, OBJPROP_PRICE, g_lastSellOpen + InpGridStep);
      ObjectSetInteger(0, nS, OBJPROP_COLOR, clrTomato);
      ObjectSetInteger(0, nS, OBJPROP_STYLE, STYLE_DOT);
   }}
}}

void EAQ_UpdateDashboard()
{{
   if(!InpShowDashboard) return;
   double eq   = AccountInfoDouble(ACCOUNT_EQUITY);
   double bal  = AccountInfoDouble(ACCOUNT_BALANCE);
   double diff = g_cycleActive ? (eq - g_equityA) : 0.0;
   bool inSess = EAQ_IsMarketTradeAllowed(_Symbol, InpStartMin, InpEndMin);
   string stateStr  = inSess ? StringFormat("ACTIVE | Cycle #%d", g_cycleId) : "SESSION LOCKED";
   string configStr = StringFormat("Step=%.5f | Lot=%.2f+%.2f | TP=$%.2f | MaxLv=%d",
                                   InpGridStep, InpInitLot, InpLotInc, InpTargetProfitUSD, InpMaxLevels);
   string posStr    = StringFormat("B:%d S:%d | dEq=%+.2f / $%.2f", g_buyLv, g_sellLv, diff, InpTargetProfitUSD);
   string lastStr   = StringFormat("EqA=$%.2f | Bal=$%.2f | Eq=$%.2f", g_equityA, bal, eq);
   g_dash.Update(
      InpInitLot, InpMagic,
      stateStr, configStr,
      "BUY GRID",
      StringFormat("Level: %d (Last=%.5f)", g_buyLv, g_lastBuyOpen), g_cycleActive,
      StringFormat("Next BUY <= %.5f", g_lastBuyOpen - InpGridStep), g_cycleActive,
      StringFormat("Next Lot: %.2f", EAQ_NormalizeLot(InpInitLot + g_buyLv * InpLotInc)), true,
      StringFormat("dEq: %+.2f$", diff),
      "SELL GRID",
      StringFormat("Level: %d (Last=%.5f)", g_sellLv, g_lastSellOpen), g_cycleActive,
      StringFormat("Next SELL >= %.5f", g_lastSellOpen + InpGridStep), g_cycleActive,
      StringFormat("Next Lot: %.2f", EAQ_NormalizeLot(InpInitLot + g_sellLv * InpLotInc)), true,
      StringFormat("Target: +$%.2f", InpTargetProfitUSD),
      StringFormat("Session: %s (%02d:%02d-%02d:%02d)", inSess ? "OPEN" : "LOCK", InpStartMin / 60, InpStartMin % 60, InpEndMin / 60, InpEndMin % 60),
      StringFormat("EqA: $%.2f | Float: %+.2f$", g_equityA, eq - bal),
      eq - bal,
      InpMaxSLUSD,
      posStr,
      lastStr,
      0.0
   );
}}

//+------------------------------------------------------------------+
//| Expert initialization / deinitialization / timer / tick          |
//+------------------------------------------------------------------+
int OnInit()
{{
   g_trade.SetExpertMagicNumber(InpMagic);
   g_trade.ConfigureGuard(
      InpMaxSLUSD,    // maxSlUsd (0 = basket equity exit only)
      false,          // slOnBarClose
      InpTimeframe,   // tf
      InpStartMin,    // sessStartMin (01:05)
      InpEndMin,      // sessEndMin   (23:55)
      1320,           // friCloseMin
      10,             // barCloseTolSec
      false           // strictStop (grid basket mode)
   );
   g_dash.Init(
      "EAQ_PRO_",
      StringFormat("%s %s | %s %s [Grid %.2f+%.2f]", InpEAName, InpVariant, _Symbol, EnumToString(InpTimeframe), InpInitLot, InpLotInc),
      InpShowDashboard
   );

   int bLv, sLv; double bLot, sLot, lastB, lastS;
   EAQ_ScanGridState(bLv, sLv, bLot, sLot, lastB, lastS);
   if(bLv > 0 || sLv > 0)
   {{
      g_cycleActive  = true;
      g_buyLv        = bLv;
      g_sellLv       = sLv;
      g_lastBuyOpen  = lastB;
      g_lastSellOpen = lastS;
      g_equityA      = AccountInfoDouble(ACCOUNT_EQUITY);
   }}
   EventSetTimer(1);
   EAQ_UpdateDashboard();
   return(INIT_SUCCEEDED);
}}

void OnDeinit(const int reason)
{{
   EventKillTimer();
   ObjectsDeleteAll(0, "EAQ_OV_GRID_");
   g_dash.Destroy();
}}

void OnTimer()
{{
   EAQ_UpdateDashboard();
}}

void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
{{
   g_dash.OnChartEvent(id, sparam);
}}

void OnTick()
{{
   if(!EAQ_IsMarketTradeAllowed(_Symbol, InpStartMin, InpEndMin))
      return;

   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   if(bid <= 0.0 || ask <= 0.0) return;

   if(!g_cycleActive)
   {{
      EAQ_StartNewCycle();
      EAQ_DrawGridLevels();
      EAQ_UpdateDashboard();
      return;
   }}

   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   // 1. Close All & immediately open new cycle when Equity - EquityA >= InpTargetProfitUSD
   if(equity - g_equityA >= InpTargetProfitUSD)
   {{
      if(EAQ_CloseAllCyclePositions())
      {{
         g_cycleActive = false;
         EAQ_StartNewCycle();
         EAQ_DrawGridLevels();
         EAQ_UpdateDashboard();
      }}
      return;
   }}

   // 2. Price Up -> Add Arithmetic SELL level
   if(bid >= g_lastSellOpen + InpGridStep && (InpMaxLevels == 0 || g_sellLv < InpMaxLevels))
   {{
      double lotS = EAQ_NormalizeLot(InpInitLot + g_sellLv * InpLotInc);
      if(g_trade.Sell(lotS, _Symbol, bid, 0.0, 0.0, StringFormat("GH_C%d_S%d", g_cycleId, g_sellLv + 1)))
      {{
         g_sellLv++;
         g_lastSellOpen = bid;
         EAQ_DrawGridLevels();
      }}
   }}

   // 3. Price Down -> Add Arithmetic BUY level
   if(ask <= g_lastBuyOpen - InpGridStep && (InpMaxLevels == 0 || g_buyLv < InpMaxLevels))
   {{
      double lotB = EAQ_NormalizeLot(InpInitLot + g_buyLv * InpLotInc);
      if(g_trade.Buy(lotB, _Symbol, ask, 0.0, 0.0, StringFormat("GH_C%d_B%d", g_cycleId, g_buyLv + 1)))
      {{
         g_buyLv++;
         g_lastBuyOpen = ask;
         EAQ_DrawGridLevels();
      }}
   }}
}}
"""


# ==============================================================================
# 5. PUBLIC API: generate_mq5() + MANDATORY VALIDATOR GATE
# ==============================================================================
def generate_mq5(
    params: Optional[Dict[str, Any]] = None,
    *,
    ea_name: str = "EA_AutoGen",
    variant: str = "Base",
    symbol: str = "XAUUSD",
    tf: str = "M5",
    spec: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
    strict_audit: bool = True,
    show_audit_html: bool = False,
) -> Dict[str, Any]:
    """
    Generate a 100% Validator-compliant `.mq5` file from Colab `params` / `spec`,
    automatically verifying it via `ea_core.validator.audit_mq5_source(..., strict=strict_audit)`.

    Returns dict:
        {"filename", "code", "preset", "audit", "output_path"}
    """
    from . import validator as _val
    from .risk import is_crypto_24_7_symbol as _is_crypto_24_7

    p = dict(params or {})
    if spec and isinstance(spec.get("default_params"), dict):
        merged = dict(spec["default_params"])
        merged.update(p)
        p = merged

    # Crypto 24/7 (*USDT): bypass market-closed session & Friday cutoff defaults
    if _is_crypto_24_7(symbol):
        if not any(k in p for k in ("InpSessionStartMin", "InpStartMin", "START_MIN", "start_min", "SESS_START_MIN")):
            p["InpSessionStartMin"] = 0
            p["InpStartMin"] = 0
        if not any(k in p for k in ("InpSessionEndMin", "InpEndMin", "END_MIN", "end_min", "SESS_END_MIN")):
            p["InpSessionEndMin"] = 1440
            p["InpEndMin"] = 1440
        if not any(k in p for k in ("InpFriCloseMin", "FRI_CLOSE_MIN", "fri_close_min")):
            p["InpFriCloseMin"] = 0

    ea_clean  = _sanitize_ident(ea_name, "EA_AutoGen")
    var_clean = _sanitize_ident(variant, "Base")
    preset    = detect_preset(p, spec=spec)

    is_skeleton = (preset == "hybrid") and (not str((spec or {}).get("custom_signal_mql5", "")).strip())
    if preset == "bbwidth_adx":
        code = _gen_bbwidth_adx(ea_clean, var_clean, symbol, tf, p)
    elif preset == "vwap_ema_retest":
        code = _gen_vwap_ema_retest(ea_clean, var_clean, symbol, tf, p)
    elif preset == "supertrend_vwap":
        code = _gen_supertrend_vwap(ea_clean, var_clean, symbol, tf, p)
    elif preset == "ema_trend_macd":
        code = _gen_ema_trend_macd(ea_clean, var_clean, symbol, tf, p)
    elif preset == "ssl_hybrid":
        code = _gen_ssl_hybrid(ea_clean, var_clean, symbol, tf, p)
    elif preset == "grid_hedge":
        code = _gen_grid_hedge(ea_clean, var_clean, symbol, tf, p)
    else:
        custom_mql = str((spec or {}).get("custom_signal_mql5", ""))
        code = _gen_hybrid(ea_clean, var_clean, symbol, tf, p, custom_signal_mql5=custom_mql)

    sl_bar_close = False if preset == "grid_hedge" else bool(_pget(p, ("InpSLOnBarClose", "SL_ON_BAR_CLOSE", "sl_on_bar_close"), True))
    max_sl_usd   = 0.0 if preset == "grid_hedge" else float(_pget(p, ("InpMaxSLUSD", "MAX_SL_USD", "HARD_SL_CAP", "hard_sl_cap_usd"), 20.0))
    expect_adx   = (preset == "bbwidth_adx") or ("iADXWilder" in code)

    audit_res = _val.audit_mq5_source(
        code,
        sl_on_bar_close=sl_bar_close,
        hard_sl_cap_usd=max_sl_usd,
        expect_wilder_adx=expect_adx,
        expected_set_params=p,
        strict=strict_audit,
        show_html=show_audit_html,
    )

    filename = f"{ea_clean}_{var_clean}.mq5"
    saved_path = None
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(code)
        saved_path = output_path

    return {
        "filename": filename,
        "code": code,
        "preset": preset,
        "is_skeleton": is_skeleton,
        "audit": audit_res,
        "output_path": saved_path,
    }


def generate_set_text(params: Dict[str, Any]) -> str:
    """Format a params dict into a clean MT5 .set string (strings without enum traps)."""
    lines = ["; Auto-generated by ea_core.mq5_gen (1:1 Colab Parity)"]
    for k, v in params.items():
        if isinstance(v, bool):
            lines.append(f"{k}={'true' if v else 'false'}")
        else:
            lines.append(f"{k}={v}")
    return "\n".join(lines) + "\n"
