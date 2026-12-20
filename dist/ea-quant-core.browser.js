var EAQuantCore = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // ts/index.ts
  var index_exports = {};
  __export(index_exports, {
    CORE_VERSION: () => CORE_VERSION,
    STANDARD_TIMEFRAMES: () => STANDARD_TIMEFRAMES,
    calcAdx: () => calcAdx,
    calcBbands: () => calcBbands,
    calcCci: () => calcCci,
    calcDailyVwap: () => calcDailyVwap,
    calcDonchian: () => calcDonchian,
    calcEma: () => calcEma,
    calcHma: () => calcHma,
    calcKeltner: () => calcKeltner,
    calcMacd: () => calcMacd,
    calcMfi: () => calcMfi,
    calcMomentum: () => calcMomentum,
    calcObv: () => calcObv,
    calcRci: () => calcRci,
    calcRollingMax: () => calcRollingMax,
    calcRollingMin: () => calcRollingMin,
    calcRollingStd: () => calcRollingStd,
    calcRsi: () => calcRsi,
    calcSma: () => calcSma,
    calcSmaAtr: () => calcSmaAtr,
    calcSmma: () => calcSmma,
    calcStochastic: () => calcStochastic,
    calcSupertrend: () => calcSupertrend,
    calcTrueRange: () => calcTrueRange,
    calcWilderAtr: () => calcWilderAtr,
    calcWma: () => calcWma,
    calcWpr: () => calcWpr
  });

  // ts/indicators.ts
  var CORE_VERSION = "2.4.1";
  var STANDARD_TIMEFRAMES = {
    M1: 1 * 6e4,
    M5: 5 * 6e4,
    M15: 15 * 6e4,
    M30: 30 * 6e4,
    H1: 60 * 6e4,
    H4: 240 * 6e4
  };
  function nanArray(n) {
    const out = new Float64Array(n);
    out.fill(Number.NaN);
    return out;
  }
  function calcSma(arr, period) {
    const n = arr.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    let s = 0;
    for (let i = 0; i < period; i++) s += arr[i];
    out[period - 1] = s / period;
    for (let i = period; i < n; i++) {
      s += arr[i] - arr[i - period];
      out[i] = s / period;
    }
    return out;
  }
  function calcEma(arr, period) {
    const n = arr.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    let s = 0;
    for (let i = 0; i < period; i++) s += arr[i];
    out[period - 1] = s / period;
    const alpha = 2 / (period + 1);
    for (let i = period; i < n; i++) {
      out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1];
    }
    return out;
  }
  function calcWma(arr, period) {
    const n = arr.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    const denom = period * (period + 1) * 0.5;
    for (let i = period - 1; i < n; i++) {
      let s = 0;
      for (let k = 0; k < period; k++) {
        s += arr[i - k] * (period - k);
      }
      out[i] = s / denom;
    }
    return out;
  }
  function calcSmma(arr, period) {
    const n = arr.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    let s = 0;
    for (let i = 0; i < period; i++) s += arr[i];
    out[period - 1] = s / period;
    for (let i = period; i < n; i++) {
      out[i] = (out[i - 1] * (period - 1) + arr[i]) / period;
    }
    return out;
  }
  function calcHma(arr, period = 14) {
    const n = arr.length;
    const out = nanArray(n);
    if (period <= 1 || n < period) return out;
    const halfP = Math.max(1, Math.floor(period / 2));
    const sqrtP = Math.max(1, Math.floor(Math.sqrt(period)));
    const wmaHalf = calcWma(arr, halfP);
    const wmaFull = calcWma(arr, period);
    const diff = nanArray(n);
    const start = period - 1;
    for (let i = start; i < n; i++) {
      diff[i] = 2 * wmaHalf[i] - wmaFull[i];
    }
    const denom = sqrtP * (sqrtP + 1) * 0.5;
    for (let i = start + sqrtP - 1; i < n; i++) {
      let s = 0;
      for (let k = 0; k < sqrtP; k++) {
        s += diff[i - k] * (sqrtP - k);
      }
      out[i] = s / denom;
    }
    return out;
  }
  function calcTrueRange(high, low, close) {
    const n = close.length;
    const tr = new Float64Array(n);
    if (n === 0) return tr;
    tr[0] = high[0] - low[0];
    for (let i = 1; i < n; i++) {
      const hl = high[i] - low[i];
      const hc = Math.abs(high[i] - close[i - 1]);
      const lc = Math.abs(low[i] - close[i - 1]);
      let m = hl;
      if (hc > m) m = hc;
      if (lc > m) m = lc;
      tr[i] = m;
    }
    return tr;
  }
  function calcSmaAtr(high, low, close, period = 14) {
    return calcSma(calcTrueRange(high, low, close), period);
  }
  function calcWilderAtr(high, low, close, period = 14) {
    return calcSmma(calcTrueRange(high, low, close), period);
  }
  function calcBbands(close, period = 20, mult = 2) {
    const n = close.length;
    const mid = calcSma(close, period);
    const upper = nanArray(n);
    const lower = nanArray(n);
    if (period <= 0 || n < period) return { mid, upper, lower };
    for (let i = period - 1; i < n; i++) {
      const m = mid[i];
      let s2 = 0;
      for (let k = 0; k < period; k++) {
        const d = close[i - k] - m;
        s2 += d * d;
      }
      const std = Math.sqrt(s2 / period);
      upper[i] = m + mult * std;
      lower[i] = m - mult * std;
    }
    return { mid, upper, lower };
  }
  function calcKeltner(high, low, close, emaPeriod = 20, atrPeriod = 10, mult = 2, useWilder = true) {
    const mid = calcEma(close, emaPeriod);
    const atr = useWilder ? calcWilderAtr(high, low, close, atrPeriod) : calcSmaAtr(high, low, close, atrPeriod);
    const n = close.length;
    const upper = nanArray(n);
    const lower = nanArray(n);
    for (let i = 0; i < n; i++) {
      if (!Number.isNaN(mid[i]) && !Number.isNaN(atr[i])) {
        upper[i] = mid[i] + mult * atr[i];
        lower[i] = mid[i] - mult * atr[i];
      }
    }
    return { mid, upper, lower };
  }
  function calcDonchian(high, low, period = 20) {
    const n = high.length;
    const mid = nanArray(n);
    const upper = nanArray(n);
    const lower = nanArray(n);
    if (period <= 0 || n < period) return { mid, upper, lower };
    for (let i = period - 1; i < n; i++) {
      let hh = high[i];
      let ll = low[i];
      for (let k = 1; k < period; k++) {
        if (high[i - k] > hh) hh = high[i - k];
        if (low[i - k] < ll) ll = low[i - k];
      }
      upper[i] = hh;
      lower[i] = ll;
      mid[i] = 0.5 * (hh + ll);
    }
    return { mid, upper, lower };
  }
  function calcRollingMax(src, period) {
    const n = src.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    for (let i = period - 1; i < n; i++) {
      let m = src[i];
      for (let k = 1; k < period; k++) {
        if (src[i - k] > m) m = src[i - k];
      }
      out[i] = m;
    }
    return out;
  }
  function calcRollingMin(src, period) {
    const n = src.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    for (let i = period - 1; i < n; i++) {
      let m = src[i];
      for (let k = 1; k < period; k++) {
        if (src[i - k] < m) m = src[i - k];
      }
      out[i] = m;
    }
    return out;
  }
  function calcRollingStd(src, period, mean) {
    const n = src.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    for (let i = period - 1; i < n; i++) {
      const mu = mean[i];
      let s2 = 0;
      for (let k = 0; k < period; k++) {
        const d = src[i - k] - mu;
        s2 += d * d;
      }
      out[i] = Math.sqrt(s2 / period);
    }
    return out;
  }
  function calcMacd(arr, fast = 12, slow = 26, signal = 9, signalEma = false) {
    const n = arr.length;
    const line = nanArray(n);
    const sig = nanArray(n);
    const hist = nanArray(n);
    if (fast <= 0 || slow <= 0 || signal <= 0 || n < slow) {
      return { line, signal: sig, hist };
    }
    const ef = calcEma(arr, fast);
    const es = calcEma(arr, slow);
    const start = slow - 1;
    for (let i = start; i < n; i++) {
      line[i] = ef[i] - es[i];
    }
    const sigStart = start + signal - 1;
    if (n <= sigStart) return { line, signal: sig, hist };
    let s = 0;
    for (let i = start; i < start + signal; i++) s += line[i];
    sig[sigStart] = s / signal;
    if (signalEma) {
      const alpha = 2 / (signal + 1);
      for (let i = sigStart + 1; i < n; i++) {
        sig[i] = alpha * line[i] + (1 - alpha) * sig[i - 1];
      }
    } else {
      for (let i = sigStart + 1; i < n; i++) {
        s += line[i] - line[i - signal];
        sig[i] = s / signal;
      }
    }
    for (let i = sigStart; i < n; i++) {
      hist[i] = line[i] - sig[i];
    }
    return { line, signal: sig, hist };
  }
  function calcAdx(high, low, close, period = 14) {
    const n = close.length;
    const adx = nanArray(n);
    const pdi = nanArray(n);
    const mdi = nanArray(n);
    if (period <= 0 || n < period * 2) return { adx, plusDi: pdi, minusDi: mdi };
    const tr = new Float64Array(n);
    const pdm = new Float64Array(n);
    const mdm = new Float64Array(n);
    for (let i = 1; i < n; i++) {
      const hl = high[i] - low[i];
      const hc = Math.abs(high[i] - close[i - 1]);
      const lc = Math.abs(low[i] - close[i - 1]);
      let m = hl;
      if (hc > m) m = hc;
      if (lc > m) m = lc;
      tr[i] = m;
      const up = high[i] - high[i - 1];
      const dn = low[i - 1] - low[i];
      if (up > dn && up > 0) pdm[i] = up;
      if (dn > up && dn > 0) mdm[i] = dn;
    }
    let smTr = 0;
    let smP = 0;
    let smM = 0;
    for (let i = 1; i <= period; i++) {
      smTr += tr[i];
      smP += pdm[i];
      smM += mdm[i];
    }
    const dx = nanArray(n);
    for (let i = period; i < n; i++) {
      if (i > period) {
        smTr = smTr - smTr / period + tr[i];
        smP = smP - smP / period + pdm[i];
        smM = smM - smM / period + mdm[i];
      }
      if (smTr > 0) {
        pdi[i] = 100 * smP / smTr;
        mdi[i] = 100 * smM / smTr;
      } else {
        pdi[i] = 0;
        mdi[i] = 0;
      }
      const denom = pdi[i] + mdi[i];
      dx[i] = denom > 0 ? 100 * Math.abs(pdi[i] - mdi[i]) / denom : 0;
    }
    let sDx = 0;
    for (let i = period; i < 2 * period; i++) sDx += dx[i];
    adx[2 * period - 1] = sDx / period;
    for (let i = 2 * period; i < n; i++) {
      adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period;
    }
    return { adx, plusDi: pdi, minusDi: mdi };
  }
  function calcSupertrend(high, low, close, period = 10, mult = 3, useWilder = true) {
    const n = close.length;
    const atr = useWilder ? calcWilderAtr(high, low, close, period) : calcSmaAtr(high, low, close, period);
    const line = nanArray(n);
    const dir = new Int8Array(n);
    const upper = nanArray(n);
    const lower = nanArray(n);
    const start = period - 1;
    if (n <= start) return { line, dir };
    const hl2Start = 0.5 * (high[start] + low[start]);
    upper[start] = hl2Start + mult * atr[start];
    lower[start] = hl2Start - mult * atr[start];
    dir[start] = 1;
    line[start] = lower[start];
    for (let i = start + 1; i < n; i++) {
      const hl2 = 0.5 * (high[i] + low[i]);
      const bUp = hl2 + mult * atr[i];
      const bLo = hl2 - mult * atr[i];
      upper[i] = bUp < upper[i - 1] || close[i - 1] > upper[i - 1] ? bUp : upper[i - 1];
      lower[i] = bLo > lower[i - 1] || close[i - 1] < lower[i - 1] ? bLo : lower[i - 1];
      const prevDir = dir[i - 1];
      if (prevDir === 1) {
        if (close[i] < lower[i]) {
          dir[i] = -1;
          line[i] = upper[i];
        } else {
          dir[i] = 1;
          line[i] = lower[i];
        }
      } else {
        if (close[i] > upper[i]) {
          dir[i] = 1;
          line[i] = lower[i];
        } else {
          dir[i] = -1;
          line[i] = upper[i];
        }
      }
    }
    return { line, dir };
  }
  function calcRsi(close, period = 14) {
    const n = close.length;
    const out = nanArray(n);
    if (period <= 0 || n <= period) return out;
    const gains = new Float64Array(n);
    const losses = new Float64Array(n);
    for (let i = 1; i < n; i++) {
      const diff = close[i] - close[i - 1];
      if (diff > 0) gains[i] = diff;
      else if (diff < 0) losses[i] = -diff;
    }
    let avgG = 0;
    let avgL = 0;
    for (let i = 1; i <= period; i++) {
      avgG += gains[i];
      avgL += losses[i];
    }
    avgG /= period;
    avgL /= period;
    out[period] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
    for (let i = period + 1; i < n; i++) {
      avgG = (avgG * (period - 1) + gains[i]) / period;
      avgL = (avgL * (period - 1) + losses[i]) / period;
      out[i] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
    }
    return out;
  }
  function calcStochastic(high, low, close, kPeriod = 5, dPeriod = 3, slowing = 3) {
    const n = close.length;
    const kLine = nanArray(n);
    const dLine = nanArray(n);
    if (kPeriod <= 0 || dPeriod <= 0 || slowing <= 0 || n < kPeriod + slowing - 1) {
      return { k: kLine, d: dLine };
    }
    const num = nanArray(n);
    const den = nanArray(n);
    for (let i = kPeriod - 1; i < n; i++) {
      let hh = high[i];
      let ll = low[i];
      for (let j = 1; j < kPeriod; j++) {
        if (high[i - j] > hh) hh = high[i - j];
        if (low[i - j] < ll) ll = low[i - j];
      }
      num[i] = close[i] - ll;
      den[i] = hh - ll;
    }
    const kStart = kPeriod - 1 + slowing - 1;
    for (let i = kStart; i < n; i++) {
      let sn = 0;
      let sd = 0;
      for (let j = 0; j < slowing; j++) {
        sn += num[i - j];
        sd += den[i - j];
      }
      kLine[i] = sd > 0 ? 100 * sn / sd : 50;
    }
    const dStart = kStart + dPeriod - 1;
    for (let i = dStart; i < n; i++) {
      let s = 0;
      for (let j = 0; j < dPeriod; j++) s += kLine[i - j];
      dLine[i] = s / dPeriod;
    }
    return { k: kLine, d: dLine };
  }
  function calcCci(high, low, close, period = 14) {
    const n = close.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    const tp = new Float64Array(n);
    for (let i = 0; i < n; i++) tp[i] = (high[i] + low[i] + close[i]) / 3;
    const smaTp = calcSma(tp, period);
    for (let i = period - 1; i < n; i++) {
      const m = smaTp[i];
      let md = 0;
      for (let k = 0; k < period; k++) md += Math.abs(tp[i - k] - m);
      md /= period;
      out[i] = md > 0 ? (tp[i] - m) / (0.015 * md) : 0;
    }
    return out;
  }
  function calcWpr(high, low, close, period = 14) {
    const n = close.length;
    const out = nanArray(n);
    if (period <= 0 || n < period) return out;
    for (let i = period - 1; i < n; i++) {
      let hh = high[i];
      let ll = low[i];
      for (let k = 1; k < period; k++) {
        if (high[i - k] > hh) hh = high[i - k];
        if (low[i - k] < ll) ll = low[i - k];
      }
      const rng = hh - ll;
      out[i] = rng > 0 ? -100 * (hh - close[i]) / rng : -50;
    }
    return out;
  }
  function calcMomentum(arr, period = 14) {
    const n = arr.length;
    const out = nanArray(n);
    if (period <= 0 || n <= period) return out;
    for (let i = period; i < n; i++) {
      const prev = arr[i - period];
      out[i] = prev !== 0 ? 100 * arr[i] / prev : 100;
    }
    return out;
  }
  function calcRci(close, period = 10) {
    const n = close.length;
    const out = nanArray(n);
    if (period < 3 || n < period) return out;
    const denom = period * (period * period - 1);
    for (let i = period - 1; i < n; i++) {
      const start = i - period + 1;
      let d2 = 0;
      for (let a = 0; a < period; a++) {
        const valA = close[start + a];
        let greater = 0;
        let equal = 0;
        for (let b = 0; b < period; b++) {
          const valB = close[start + b];
          if (valB > valA) greater++;
          else if (valB === valA) equal++;
        }
        const priceRank = greater + 1 + (equal - 1) * 0.5;
        const timeRank = period - a;
        const diff = timeRank - priceRank;
        d2 += diff * diff;
      }
      out[i] = (1 - 6 * d2 / denom) * 100;
    }
    return out;
  }
  function calcDailyVwap(barTMs, high, low, close, vol) {
    const n = close.length;
    const out = new Float64Array(n);
    let prevDay = -1;
    let cumPv = 0;
    let cumV = 0;
    for (let i = 0; i < n; i++) {
      const d = Math.floor(barTMs[i] / 864e5);
      if (d !== prevDay) {
        prevDay = d;
        cumPv = 0;
        cumV = 0;
      }
      const tp = (high[i] + low[i] + close[i]) / 3;
      const v = vol[i] > 0 ? vol[i] : 1;
      cumPv += tp * v;
      cumV += v;
      out[i] = cumPv / cumV;
    }
    return out;
  }
  function calcObv(close, vol) {
    const n = close.length;
    const out = new Float64Array(n);
    if (n === 0) return out;
    out[0] = vol[0];
    for (let i = 1; i < n; i++) {
      if (close[i] > close[i - 1]) out[i] = out[i - 1] + vol[i];
      else if (close[i] < close[i - 1]) out[i] = out[i - 1] - vol[i];
      else out[i] = out[i - 1];
    }
    return out;
  }
  function calcMfi(high, low, close, vol, period = 14) {
    const n = close.length;
    const out = nanArray(n);
    if (period <= 0 || n <= period) return out;
    const tp = new Float64Array(n);
    const posMf = new Float64Array(n);
    const negMf = new Float64Array(n);
    for (let i = 0; i < n; i++) tp[i] = (high[i] + low[i] + close[i]) / 3;
    for (let i = 1; i < n; i++) {
      const mf = tp[i] * vol[i];
      if (tp[i] > tp[i - 1]) posMf[i] = mf;
      else if (tp[i] < tp[i - 1]) negMf[i] = mf;
    }
    for (let i = period; i < n; i++) {
      let sp = 0;
      let sn = 0;
      for (let k = 0; k < period; k++) {
        sp += posMf[i - k];
        sn += negMf[i - k];
      }
      out[i] = sn === 0 ? 100 : 100 - 100 / (1 + sp / sn);
    }
    return out;
  }
  return __toCommonJS(index_exports);
})();
