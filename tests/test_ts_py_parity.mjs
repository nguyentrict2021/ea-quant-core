/**
 * Cross-language parity test: Python `ea_core/indicators.py` vs TypeScript `ts/indicators.ts`.
 * Asserts identical NaN masks and max abs diff < 1e-10 across all indicators.
 * Run with Node 22.6+/24+: node tests/test_ts_py_parity.mjs
 */
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import * as tsInd from '../ts/indicators.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

const pyExe =
  process.env.EA_PYTHON_EXE ||
  'C:\\Users\\Admin\\.gemini\\antigravity\\scratch\\Daily_Strategy_Factory\\.venv\\Scripts\\python.exe';

const pyScript = `
import json, os, sys
os.environ["EA_DISABLE_JIT"] = "1"
sys.path.insert(0, ${JSON.stringify(rootDir)})
import numpy as np
import ea_core as ec

rng = np.random.default_rng(12345)
n = 250
base = 2650.0 + np.cumsum(rng.normal(0.1, 2.5, size=n))
o = base
c = base + rng.normal(0.0, 1.2, size=n)
h = np.maximum(o, c) + rng.uniform(0.5, 3.5, size=n)
l = np.minimum(o, c) - rng.uniform(0.5, 3.5, size=n)
v = rng.integers(50, 500, size=n).astype(np.float64)
t = (1735689600 + np.arange(n, dtype=np.int64) * 900) * 1000

def clean(a):
    return [None if (x is None or (isinstance(x, float) and np.isnan(x))) else float(x) for x in a]

macd_l, macd_s, macd_h = ec.calc_macd(c, 12, 26, 9, True)
adx_v, pdi, mdi = ec.calc_adx(h, l, c, 14)
st_l, st_d = ec.calc_supertrend(h, l, c, 10, 3.0, False)
bb_m, bb_u, bb_l = ec.calc_bbands(c, 20, 2.0)
kc_m, kc_u, kc_l = ec.calc_keltner(h, l, c, 20, 14, 1.5, False)
dc_m, dc_u, dc_l = ec.calc_donchian(h, l, 20)
sk, sd = ec.calc_stochastic(h, l, c, 14, 3, 3)

out = {
    "t": [int(x) for x in t],
    "h": clean(h), "l": clean(l), "c": clean(c), "v": clean(v),
    "sma": clean(ec.calc_sma(c, 20)),
    "ema": clean(ec.calc_ema(c, 20)),
    "wma": clean(ec.calc_wma(c, 14)),
    "smma": clean(ec.calc_smma(c, 14)),
    "hma": clean(ec.calc_hma(c, 16)),
    "tr": clean(ec.calc_true_range(h, l, c)),
    "sma_atr": clean(ec.calc_sma_atr(h, l, c, 14)),
    "wilder_atr": clean(ec.calc_wilder_atr(h, l, c, 14)),
    "macd_l": clean(macd_l), "macd_s": clean(macd_s), "macd_h": clean(macd_h),
    "adx": clean(adx_v), "pdi": clean(pdi), "mdi": clean(mdi),
    "st_l": clean(st_l), "st_d": clean(st_d),
    "bb_m": clean(bb_m), "bb_u": clean(bb_u), "bb_l": clean(bb_l),
    "kc_m": clean(kc_m), "kc_u": clean(kc_u), "kc_l": clean(kc_l),
    "dc_m": clean(dc_m), "dc_u": clean(dc_u), "dc_l": clean(dc_l),
    "rsi": clean(ec.calc_rsi(c, 14)),
    "sk": clean(sk), "sd": clean(sd),
    "cci": clean(ec.calc_cci(h, l, c, 20)),
    "wpr": clean(ec.calc_wpr(h, l, c, 14)),
    "mom": clean(ec.calc_momentum(c, 14)),
    "rci": clean(ec.calc_rci(c, 10)),
    "vwap": clean(ec.calc_daily_vwap(t, h, l, c, v)),
    "obv": clean(ec.calc_obv(c, v)),
    "mfi": clean(ec.calc_mfi(h, l, c, v, 14)),
}
print(json.dumps(out))
`;

const raw = execFileSync(pyExe, ['-c', pyScript], {
  env: { ...process.env, OPENBLAS_NUM_THREADS: '1' },
  maxBuffer: 20 * 1024 * 1024,
}).toString('utf8');

const py = JSON.parse(raw);
const t = Float64Array.from(py.t);
const h = Float64Array.from(py.h);
const l = Float64Array.from(py.l);
const c = Float64Array.from(py.c);
const v = Float64Array.from(py.v);

const macd = tsInd.calcMacd(c, 12, 26, 9, true);
const adx = tsInd.calcAdx(h, l, c, 14);
const st = tsInd.calcSupertrend(h, l, c, 10, 3.0, false);
const bb = tsInd.calcBbands(c, 20, 2.0);
const kc = tsInd.calcKeltner(h, l, c, 20, 14, 1.5, false);
const dc = tsInd.calcDonchian(h, l, 20);
const stoch = tsInd.calcStochastic(h, l, c, 14, 3, 3);

const checks = [
  ['calc_sma', py.sma, tsInd.calcSma(c, 20)],
  ['calc_ema', py.ema, tsInd.calcEma(c, 20)],
  ['calc_wma', py.wma, tsInd.calcWma(c, 14)],
  ['calc_smma', py.smma, tsInd.calcSmma(c, 14)],
  ['calc_hma', py.hma, tsInd.calcHma(c, 16)],
  ['calc_true_range', py.tr, tsInd.calcTrueRange(h, l, c)],
  ['calc_sma_atr', py.sma_atr, tsInd.calcSmaAtr(h, l, c, 14)],
  ['calc_wilder_atr', py.wilder_atr, tsInd.calcWilderAtr(h, l, c, 14)],
  ['calc_macd.line', py.macd_l, macd.line],
  ['calc_macd.signal', py.macd_s, macd.signal],
  ['calc_macd.hist', py.macd_h, macd.hist],
  ['calc_adx.adx', py.adx, adx.adx],
  ['calc_adx.plusDi', py.pdi, adx.plusDi],
  ['calc_adx.minusDi', py.mdi, adx.minusDi],
  ['calc_supertrend.line', py.st_l, st.line],
  ['calc_supertrend.dir', py.st_d, st.dir],
  ['calc_bbands.mid', py.bb_m, bb.mid],
  ['calc_bbands.upper', py.bb_u, bb.upper],
  ['calc_bbands.lower', py.bb_l, bb.lower],
  ['calc_keltner.mid', py.kc_m, kc.mid],
  ['calc_keltner.upper', py.kc_u, kc.upper],
  ['calc_keltner.lower', py.kc_l, kc.lower],
  ['calc_donchian.mid', py.dc_m, dc.mid],
  ['calc_donchian.upper', py.dc_u, dc.upper],
  ['calc_donchian.lower', py.dc_l, dc.lower],
  ['calc_rsi', py.rsi, tsInd.calcRsi(c, 14)],
  ['calc_stochastic.k', py.sk, stoch.k],
  ['calc_stochastic.d', py.sd, stoch.d],
  ['calc_cci', py.cci, tsInd.calcCci(h, l, c, 20)],
  ['calc_wpr', py.wpr, tsInd.calcWpr(h, l, c, 14)],
  ['calc_momentum', py.mom, tsInd.calcMomentum(c, 14)],
  ['calc_rci', py.rci, tsInd.calcRci(c, 10)],
  ['calc_daily_vwap', py.vwap, tsInd.calcDailyVwap(t, h, l, c, v)],
  ['calc_obv', py.obv, tsInd.calcObv(c, v)],
  ['calc_mfi', py.mfi, tsInd.calcMfi(h, l, c, v, 14)],
];

let globalMaxDiff = 0;
for (const [name, pyArr, tsArr] of checks) {
  if (pyArr.length !== tsArr.length) {
    throw new Error(`${name}: length mismatch ${pyArr.length} vs ${tsArr.length}`);
  }
  let maxDiff = 0;
  for (let i = 0; i < pyArr.length; i++) {
    const pv = pyArr[i];
    const tv = tsArr[i];
    const pNan = pv === null || Number.isNaN(pv);
    const tNan = Number.isNaN(tv);
    if (pNan !== tNan) {
      throw new Error(`${name}[${i}]: NaN mismatch py=${pv} ts=${tv}`);
    }
    if (!pNan) {
      const diff = Math.abs(pv - tv);
      if (diff > maxDiff) maxDiff = diff;
    }
  }
  if (maxDiff > globalMaxDiff) globalMaxDiff = maxDiff;
  if (maxDiff > 1e-10) {
    throw new Error(`${name}: maxDiff=${maxDiff} > 1e-10`);
  }
}

console.log(
  `[PARITY PASS] ${checks.length}/${checks.length} series matched Python <-> TypeScript (globalMaxDiff=${globalMaxDiff.toExponential(3)} < 1e-10)`
);
