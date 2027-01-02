"""Colab-only I/O: 3-tier MT5T .bin.gz tick loader, R2 sync, Block MC, SQLite Registry, GitHub Update Check & bootstrap_stage1."""
import os
import sys
import gzip
import json
import time
import shutil
import struct
import hashlib
import sqlite3
import urllib.request
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from . import CORE_VERSION


def is_drive_mounted(mount_point="/content/drive"):
    """Return True only when Google Drive is genuinely mounted (not a fake local folder or stale FUSE)."""
    mydrive = os.path.join(mount_point, "MyDrive")
    if not os.path.ismount(mount_point) or not os.path.isdir(mydrive):
        return False
    try:
        return len(os.listdir(mydrive)) > 0
    except OSError:
        return False


def ensure_drive_mounted(mount_point="/content/drive", verbose=True):
    """Ensure Google Drive is genuinely mounted; cleans up any fake local /content/drive trap and force-remounts."""
    if is_drive_mounted(mount_point):
        return True
    try:
        from google.colab import drive
    except ImportError:
        return False

    # Remove fake local directory created by a previous failed mount so Colab won't refuse or skip mounting
    if os.path.exists(mount_point) and not os.path.ismount(mount_point):
        if verbose:
            print(f"[Drive Mount] Detected unmounted local folder at {mount_point} -> cleaning up before remount...", flush=True)
        shutil.rmtree(mount_point, ignore_errors=True)

    try:
        drive.mount(mount_point, force_remount=True)
    except Exception as exc:
        if verbose:
            print(f"[Drive Mount] Failed to mount Google Drive ({exc}).", flush=True)
        return False

    return is_drive_mounted(mount_point)


def check_github_core_update(
    repo: str = "nguyentrict2021/ea-quant-core",
    cache_file: str = None,
    per_page: int = 3,
):
    """Tự động kiểm tra và in commit mới nhất từ GitHub để xác nhận Stage 1 đã nhận bản cập nhật mới."""
    if cache_file is None:
        if is_drive_mounted("/content/drive"):
            cache_file = "/content/drive/MyDrive/EA_Reports/.last_core_sha.txt"
        else:
            cache_file = "/content/.last_core_sha.txt" if os.path.exists("/content") else ".last_core_sha.txt"

    url = f"https://api.github.com/repos/{repo}/commits?per_page={per_page}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ea-quant-core-colab"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            commits = json.loads(resp.read().decode("utf-8"))
        if not commits:
            return None

        latest = commits[0]
        sha7 = latest["sha"][:7]
        date_s = latest["commit"]["author"]["date"][:16].replace("T", " ")
        title = latest["commit"]["message"].splitlines()[0].strip()

        prev_sha = ""
        if os.path.isfile(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                prev_sha = f.read().strip()

        os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(sha7)

        if prev_sha and prev_sha != sha7:
            print(f"[GitHub Core] ✨ CẬP NHẬT MỚI ({prev_sha} -> {sha7}) | {date_s} UTC | {title}", flush=True)
        else:
            print(f"[GitHub Core] ✅ Đang ở bản mới nhất ({sha7}) | {date_s} UTC | {title}", flush=True)
        return {"sha": sha7, "date": date_s, "title": title, "updated": bool(prev_sha and prev_sha != sha7)}
    except Exception as exc:
        print(f"[GitHub Core] ⚠️ Không kiểm tra được commit mới: {exc}", flush=True)
        return None


def get_registry_db():
    if is_drive_mounted("/content/drive"):
        return "/content/drive/MyDrive/EA_Reports/EA_Quant_Registry.db"
    return "/content/EA_Quant_Registry.db" if os.path.exists("/content") else "EA_Quant_Registry.db"


REGISTRY_DB = get_registry_db()


def preflight_check(times_ms, bids, asks, label="Stage"):
    assert times_ms is not None and len(times_ms) > 1000, f"[{label}] Empty tick array!"
    assert len(times_ms) == len(bids) == len(asks), f"[{label}] Mismatched tick lengths!"
    neg_jumps = int(np.sum(times_ms[1:] < times_ms[:-1]))
    assert neg_jumps == 0, f"[{label}] CRITICAL: times_ms NOT monotonic ({neg_jumps:,} backward jumps)!"
    b_min, b_max = float(bids.min()), float(bids.max())
    b_mid = 0.5 * (b_min + b_max)
    sp = asks[::500] - bids[::500]
    med_sp = float(np.median(sp))
    ok_sp = float((sp >= -1e-6).mean() * 100.0)
    rel_rng = (b_max - b_min) / max(abs(b_mid), 1e-9)
    max_sp = max(0.05, abs(b_mid) * 0.02)
    prec = 5 if b_mid < 20.0 else (3 if b_mid < 500.0 else 2)
    assert b_min > 0.0 and (b_max - b_min) > 0.0 and rel_rng > 1e-4, (
        f"[{label}] CRITICAL: Bid range too small ({b_min:.{prec}f}..{b_max:.{prec}f}, rel={rel_rng*100:.4f}%)!"
    )
    assert 0.0 <= med_sp <= max_sp and ok_sp >= 98.0, (
        f"[{label}] CRITICAL: Invalid spread (med={med_sp:.{prec}f} > max={max_sp:.{prec}f}, ask>=bid={ok_sp:.1f}%)!"
    )
    t0 = pd.to_datetime(int(times_ms[0]), unit="ms")
    t1 = pd.to_datetime(int(times_ms[-1]), unit="ms")
    print(
        f"[PREFLIGHT OK | {label}] Core v{CORE_VERSION} | Ticks={len(times_ms):,} | Range={t0} -> {t1} | "
        f"Bid={b_min:.{prec}f}..{b_max:.{prec}f} | MedSpread={med_sp:.{prec}f} (ask>=bid {ok_sp:.2f}%) | "
        f"RAM={(times_ms.nbytes + bids.nbytes + asks.nbytes) / 1e9:.2f} GB",
        flush=True,
    )


def _get_secret(names):
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    try:
        from google.colab import userdata
        for n in names:
            try:
                v = userdata.get(n)
                if v:
                    return v
            except Exception:
                pass
    except Exception:
        pass
    return None


def _get_r2_credentials():
    ep = _get_secret(["R2_ENDPOINT", "R2_ENDPOINT_URL"])
    if not ep:
        acct = _get_secret(["R2_ACCOUNT_ID"])
        if acct:
            ep = f"https://{acct}.r2.cloudflarestorage.com"
    ak = _get_secret(["R2_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"])
    sk = _get_secret(["R2_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"])
    bk = _get_secret(["R2_BUCKET", "R2_BUCKET_NAME"])
    if all([ep, ak, sk, bk]):
        return ep, ak, sk, bk
    return None


def sync_r2_to_drive_if_needed(symbol="XAUUSD", r2_prefix="ticks/VantageMarkets-Demo/XAUUSD/", drive_dir=None, max_workers=12):
    r2_creds = _get_r2_credentials()

    if drive_dir is None:
        if ensure_drive_mounted("/content/drive"):
            drive_dir = f"/content/drive/MyDrive/OptimizeDCA_Cache/{symbol}"
        elif r2_creds is not None:
            drive_dir = f"/content/r2_cache/{symbol}" if os.path.exists("/content") else f".r2_cache/{symbol}"
            print(
                f"[Drive Mount] Google Drive unavailable -> falling back to R2 local SSD cache: {drive_dir}",
                flush=True,
            )
        else:
            raise RuntimeError(
                "Google Drive is NOT mounted and Colab R2 Secrets are not enabled for this notebook.\n"
                "Fix: Keep the Colab browser tab open and approve the Google Drive mount prompt "
                "(or toggle Notebook access ON for R2_ENDPOINT/R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET in Colab Secrets)."
            )
    elif str(drive_dir).startswith("/content/drive/MyDrive") and not is_drive_mounted("/content/drive"):
        if not ensure_drive_mounted("/content/drive"):
            raise RuntimeError(
                f"Refusing to create local folder under unmounted path '{drive_dir}'. "
                "Please re-run Stage 1 with the Colab browser tab open to mount Google Drive."
            )

    os.makedirs(drive_dir, exist_ok=True)
    stamp_file = os.path.join(drive_dir, ".last_sync_date.txt")
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if os.path.exists(stamp_file) and open(stamp_file).read().strip() == today_utc:
        print(f"[R2 Sync] Already synced today ({today_utc}) -> skip.", flush=True)
        return drive_dir

    if r2_creds is None:
        print("[R2 Sync] R2 Secrets not configured -> using Google Drive cache directly.", flush=True)
        return drive_dir

    ep, ak, sk, bk = r2_creds
    try:
        import boto3
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "boto3"])
        import boto3

    s3 = boto3.client("s3", endpoint_url=ep, aws_access_key_id=ak, aws_secret_access_key=sk, region_name="auto")
    paginator = s3.get_paginator("list_objects_v2")
    to_download = []
    for page in paginator.paginate(Bucket=bk, Prefix=r2_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".bin.gz"):
                continue
            fname = os.path.basename(key)
            dst = os.path.join(drive_dir, fname)
            if os.path.exists(dst) and os.path.getsize(dst) == obj["Size"]:
                continue
            to_download.append((key, dst))

    if to_download:
        def _dl(item):
            key, dst = item
            tmp = dst + ".tmp"
            s3.download_file(bk, key, tmp)
            os.replace(tmp, dst)
            return dst

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(_dl, to_download))

    with open(stamp_file, "w") as f:
        f.write(today_utc)
    print(f"[R2 Sync] Completed ({len(to_download)} new/updated files -> {drive_dir}).", flush=True)
    return drive_dir


def _decode_32(raw, layout):
    magic, ver, digits, _res, base_ms, base_b, base_a, cnt, _flags = struct.unpack_from("<4sBBHqiiII", raw, 0)
    scale = 10.0 ** digits
    if layout == "SoA_Delta":
        dt = np.frombuffer(raw, "<i4", count=cnt, offset=32)
        db = np.frombuffer(raw, "<i4", count=cnt, offset=32 + 4 * cnt)
        da = np.frombuffer(raw, "<i4", count=cnt, offset=32 + 8 * cnt)
        return (
            base_ms + np.cumsum(dt, dtype=np.int64),
            (base_b + np.cumsum(db, dtype=np.int64)).astype(np.float64) / scale,
            (base_a + np.cumsum(da, dtype=np.int64)).astype(np.float64) / scale,
        )
    if layout == "SoA_Offset":
        dt = np.frombuffer(raw, "<i4", count=cnt, offset=32)
        db = np.frombuffer(raw, "<i4", count=cnt, offset=32 + 4 * cnt)
        da = np.frombuffer(raw, "<i4", count=cnt, offset=32 + 8 * cnt)
        return (
            base_ms + dt.astype(np.int64),
            (base_b + db.astype(np.int64)).astype(np.float64) / scale,
            (base_a + da.astype(np.int64)).astype(np.float64) / scale,
        )
    mat = np.frombuffer(raw, "<i4", count=cnt * 3, offset=32).reshape(cnt, 3)
    if layout == "AoS_Delta_i4":
        return (
            base_ms + np.cumsum(mat[:, 0], dtype=np.int64),
            (base_b + np.cumsum(mat[:, 1], dtype=np.int64)).astype(np.float64) / scale,
            (base_a + np.cumsum(mat[:, 2], dtype=np.int64)).astype(np.float64) / scale,
        )
    if layout == "AoS_Offset_i4":
        return (
            base_ms + mat[:, 0].astype(np.int64),
            (base_b + mat[:, 1].astype(np.int64)).astype(np.float64) / scale,
            (base_a + mat[:, 2].astype(np.int64)).astype(np.float64) / scale,
        )
    if layout == "AoS_DeltaT_OffBA":
        return (
            base_ms + np.cumsum(mat[:, 0], dtype=np.int64),
            (base_b + mat[:, 1].astype(np.int64)).astype(np.float64) / scale,
            (base_a + mat[:, 2].astype(np.int64)).astype(np.float64) / scale,
        )
    if layout == "AoS_OffT_DeltaBA":
        return (
            base_ms + mat[:, 0].astype(np.int64),
            (base_b + np.cumsum(mat[:, 1], dtype=np.int64)).astype(np.float64) / scale,
            (base_a + np.cumsum(mat[:, 2], dtype=np.int64)).astype(np.float64) / scale,
        )
    return None


def _detect_mt5t_layout(sample_path):
    with gzip.open(sample_path, "rb") as f:
        raw = f.read()
    assert len(raw) >= 32 and raw[:4] == b"MT5T", f"Unsupported file magic: {raw[:8]}"
    magic, ver, digits, _res, base_ms, base_b, base_a, cnt32, _flags = struct.unpack_from("<4sBBHqiiII", raw, 0)
    if len(raw) == 32 + cnt32 * 12:
        candidates = ["SoA_Delta", "AoS_Delta_i4", "SoA_Offset", "AoS_Offset_i4", "AoS_DeltaT_OffBA", "AoS_OffT_DeltaBA"]
        best_layout, best_score = None, -1
        for lay in candidates:
            t, b, a = _decode_32(raw, lay)
            span_h = (int(t[-1]) - int(t[0])) / 3_600_000.0
            mono = float((t[1:] >= t[:-1]).mean())
            sp = a - b
            med_sp = float(np.median(sp))
            pos_sp = float((sp >= -1e-6).mean())
            b_rng = float(b.max() - b.min())
            b_mid = float(np.median(b)) if len(b) > 0 else 0.0
            max_sp_d = max(0.05, abs(b_mid) * 0.02)
            score = 0
            if 1.0 <= span_h <= 25.0:
                score += 40
            if mono >= 0.9999:
                score += 30
            if 0.0 <= med_sp <= max_sp_d and pos_sp >= 0.99:
                score += 20
            if b_mid > 0.0 and b_rng > 0.0 and (b_rng / b_mid) <= 0.50:
                score += 10
            if score > best_score:
                best_score, best_layout = score, lay
        t, b, a = _decode_32(raw, best_layout)
        _bm = float(np.median(b)) if len(b) > 0 else 100.0
        _pr = 5 if _bm < 20.0 else (3 if _bm < 500.0 else 2)
        print(
            f"[MT5T Auto-Detect] Sample={os.path.basename(sample_path)} | Header=32B | "
            f"Layout={best_layout} (score={best_score}/100) | Bid={b.min():.{_pr}f}..{b.max():.{_pr}f} | MedSpread={np.median(a-b):.{_pr}f}",
            flush=True,
        )
        assert best_score >= 80, f"Cannot verify MT5T 32B layout (best={best_layout}, score={best_score})!"
        return ("32B", best_layout)
    ver, digits, base_ms, cnt20 = struct.unpack_from("<HHqI", raw, 4)
    assert len(raw) == 20 + cnt20 * 12, f"Unknown MT5T size: len={len(raw)}"
    print(f"[MT5T Auto-Detect] Sample={os.path.basename(sample_path)} | Header=20B", flush=True)
    return ("20B", "AoS_20B")


def _peek_count(path):
    with gzip.open(path, "rb") as f:
        hdr = f.read(32)
    if len(hdr) >= 32 and hdr[:4] == b"MT5T":
        _, _, _, _, _, _, _, cnt32, _ = struct.unpack_from("<4sBBHqiiII", hdr, 0)
        if 0 < cnt32 < 20_000_000:
            return (path, int(cnt32))
    with gzip.open(path, "rb") as f:
        raw = f.read()
    _, _, _, cnt20 = struct.unpack_from("<HHqI", raw, 4)
    return (path, int(cnt20))


def load_mt5t_bin_gz_dir(drive_dir, start_date="2024-01-01", end_date="2026-12-31", max_workers=12):
    root = Path(drive_dir)
    selected, seen = [], set()
    for p in sorted(root.rglob("*.bin.gz"), key=lambda x: x.name):
        day = p.name.replace(".bin.gz", "")
        if len(day) >= 10 and day[4] == "-" and day[7] == "-":
            day10 = day[:10]
            if (start_date and day10 < start_date) or (end_date and day10 > end_date) or day10 in seen:
                continue
            seen.add(day10)
            selected.append(str(p))
    assert len(selected) > 0, f"No .bin.gz files found in {drive_dir} for {start_date}..{end_date}"

    hdr_type, layout = _detect_mt5t_layout(selected[len(selected) // 2])
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        counts = list(ex.map(_peek_count, selected))
    total = sum(c for _, c in counts)
    times_ms = np.empty(total, dtype=np.int64)
    bids = np.empty(total, dtype=np.float64)
    asks = np.empty(total, dtype=np.float64)

    offsets, pos = [], 0
    for p, c in counts:
        offsets.append((p, pos, c))
        pos += c

    def _fill(item):
        p, off, c = item
        if c == 0:
            return
        with gzip.open(p, "rb") as f:
            raw = f.read()
        if hdr_type == "32B":
            t, b, a = _decode_32(raw, layout)
        else:
            ver, digits, base_ms, cnt20 = struct.unpack_from("<HHqI", raw, 4)
            scale = 10.0 ** digits
            dt = np.dtype([("dt", "<u4"), ("b", "<i4"), ("a", "<i4")])
            arr = np.frombuffer(raw, dtype=dt, offset=20, count=cnt20)
            t = base_ms + arr["dt"].astype(np.int64)
            b = arr["b"].astype(np.float64) / scale
            a = arr["a"].astype(np.float64) / scale
        n = min(c, len(t))
        times_ms[off : off + n] = t[:n]
        bids[off : off + n] = b[:n]
        asks[off : off + n] = a[:n]

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_fill, offsets))

    if np.any(times_ms[1:] < times_ms[:-1]):
        order = np.argsort(times_ms, kind="mergesort")
        times_ms, bids, asks = times_ms[order], bids[order], asks[order]

    print(f"[Tier 3 Drive] Decoded {len(selected)} files ({layout}) -> {total:,} ticks in {time.time()-t0:.1f}s", flush=True)
    return times_ms, bids, asks


_RAM_CACHE = {}


def load_stage1_ticks(symbol="XAUUSD", start_date="2024-01-01", end_date="2026-12-31", r2_prefix=None, force_reload=False):
    cache_key = f"{symbol}_{start_date}_{end_date}"
    ssd_path = f"/content/cache_{cache_key}.npz"
    if not force_reload and cache_key in _RAM_CACHE:
        print(f"[Tier 1 RAM] Instant cache hit ({cache_key})", flush=True)
        return _RAM_CACHE[cache_key]

    if not force_reload and os.path.exists(ssd_path):
        t0 = time.time()
        try:
            with np.load(ssd_path) as z:
                res = (z["times_ms"], z["bids"], z["asks"])
            _bmin_c, _bmax_c = float(res[1].min()), float(res[1].max())
            _bmid_c = max(0.5 * (_bmin_c + _bmax_c), 1e-9)
            if not np.any(res[0][1:] < res[0][:-1]) and _bmin_c > 0.0 and ((_bmax_c - _bmin_c) / _bmid_c > 1e-4):
                _RAM_CACHE[cache_key] = res
                print(f"[Tier 2 SSD] Loaded {len(res[0]):,} ticks from {ssd_path} in {time.time()-t0:.2f}s", flush=True)
                return res
            print("[Tier 2 SSD] Invalid cache detected -> removing & rebuilding from Drive...", flush=True)
        except Exception as _exc:
            print(f"[Tier 2 SSD] Corrupted/truncated cache ({_exc}) -> deleting & rebuilding from Drive...", flush=True)
        try:
            os.remove(ssd_path)
        except OSError:
            pass

    if r2_prefix is None:
        r2_prefix = f"ticks/VantageMarkets-Demo/{symbol}/"
    drive_dir = sync_r2_to_drive_if_needed(symbol=symbol, r2_prefix=r2_prefix)
    res = load_mt5t_bin_gz_dir(drive_dir, start_date=start_date, end_date=end_date)
    try:
        tmp_path = ssd_path + ".tmp.npz"
        np.savez(tmp_path, times_ms=res[0], bids=res[1], asks=res[2])
        os.replace(tmp_path, ssd_path)
    except Exception as _save_exc:
        print(f"[Tier 2 SSD] Skip writing SSD cache ({_save_exc})", flush=True)
    _RAM_CACHE[cache_key] = res
    return res


def run_monthly_block_mc(trades_df, n_iterations=5000, init_cap=1000.0, seed=42):
    if trades_df is None or len(trades_df) == 0:
        return {
            "BlockMC_DD95": 0.0, "BlockMC_DD99": 0.0, "Prob_Profit_Pct": 0.0,
            "Safe_Capital_001_Lot": 0.0, "MC_Streak95": 0, "MC_Streak99": 0,
        }
    df = trades_df.copy()
    pnl_col = "PnL" if "PnL" in df.columns else "Profit"
    df["ym"] = pd.to_datetime(df["Close_Time_UTC"]).dt.to_period("M")
    blocks = [g[pnl_col].to_numpy(dtype=np.float64) for _, g in df.groupby("ym", sort=True)]
    n_blocks = len(blocks)
    rng = np.random.default_rng(seed)
    dds = np.empty(n_iterations, np.float64)
    finals = np.empty(n_iterations, np.float64)
    streaks = np.empty(n_iterations, np.int64)
    for it in range(n_iterations):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        seq = np.concatenate([blocks[j] for j in idx])
        eq = init_cap + np.cumsum(seq)
        peak = np.maximum.accumulate(np.insert(eq, 0, init_cap))[1:]
        dds[it] = np.max(peak - eq)
        finals[it] = seq.sum()
        cs = ms = 0
        for p in seq:
            if p < 0:
                cs += 1
                if cs > ms:
                    ms = cs
            else:
                cs = 0
        streaks[it] = ms
    dd95, dd99 = float(np.percentile(dds, 95)), float(np.percentile(dds, 99))
    return {
        "BlockMC_DD95": round(dd95, 2), "BlockMC_DD99": round(dd99, 2),
        "Prob_Profit_Pct": round(float((finals > 0).mean() * 100.0), 2),
        "Safe_Capital_001_Lot": round(dd99 * 1.5, 2),
        "MC_Streak95": int(np.percentile(streaks, 95)), "MC_Streak99": int(np.percentile(streaks, 99)),
    }


def init_registry(db_path=REGISTRY_DB):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS backtest_runs (
            config_hash TEXT PRIMARY KEY, ea_name TEXT, symbol TEXT, timeframe TEXT,
            mode TEXT, status TEXT, tags TEXT, trades INTEGER, net_profit REAL,
            max_dd REAL, rf REAL, pf REAL, winrate REAL, bt_max_streak INTEGER,
            mc_dd95 REAL, params_json TEXT, report_dir TEXT, updated_utc TEXT
        )""")
    return db_path


def make_config_hash(ea_name, symbol, timeframe, params_dict):
    raw = json.dumps({"ea": ea_name, "sym": symbol, "tf": timeframe, "p": params_dict}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def log_backtest_run(ea_name, symbol, timeframe, mode, metrics, params_dict, status="TEST", tags="", report_dir="", db_path=REGISTRY_DB):
    init_registry(db_path)
    ch = make_config_hash(ea_name, symbol, timeframe, params_dict)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    val_map = {
        "config_hash": ch, "ea_name": ea_name, "symbol": symbol,
        "timeframe": timeframe, "tf": timeframe, "mode": mode, "variant": mode,
        "status": status, "tags": tags,
        "trades": int(metrics.get("Trades", 0)), "n_trades": int(metrics.get("Trades", 0)),
        "net_profit": float(metrics.get("Net_Profit", 0.0)), "max_dd": float(metrics.get("Max_DD", 0.0)),
        "rf": float(metrics.get("RF", 0.0)), "recovery_factor": float(metrics.get("RF", 0.0)),
        "pf": float(metrics.get("PF", 0.0)), "profit_factor": float(metrics.get("PF", 0.0)),
        "winrate": float(metrics.get("Winrate", 0.0)),
        "bt_max_streak": int(metrics.get("BT_Max_Streak", 0)), "max_loss_streak": int(metrics.get("BT_Max_Streak", 0)),
        "bt_max_streak_usd": float(metrics.get("BT_Max_Streak_USD", 0.0)),
        "bt_largest_loss": float(metrics.get("Largest_Loss", 0.0)), "largest_loss": float(metrics.get("Largest_Loss", 0.0)),
        "mc_dd95": float(metrics.get("BlockMC_DD95", 0.0)), "mc_dd99": float(metrics.get("BlockMC_DD99", 0.0)),
        "safe_cap": float(metrics.get("Safe_Capital_001_Lot", 0.0)),
        "params_json": json.dumps(params_dict, sort_keys=True),
        "report_dir": report_dir, "created_utc": now_utc, "updated_utc": now_utc,
    }
    with sqlite3.connect(db_path) as con:
        cols_info = con.execute("PRAGMA table_info(backtest_runs)").fetchall()
        ins_cols, ins_vals, upd_cols, upd_vals = [], [], [], []
        has_hash = any(c[1] == "config_hash" for c in cols_info)
        for cid, cname, ctype, notnull, dflt, pk in cols_info:
            if pk == 1 and "INT" in (ctype or "").upper() and cname != "config_hash":
                continue
            if cname in val_map:
                v = val_map[cname]
            elif notnull == 1 and dflt is None:
                v = 0 if any(t in (ctype or "").upper() for t in ("INT", "REAL", "NUM", "FLOA")) else ""
            else:
                continue
            ins_cols.append(cname)
            ins_vals.append(v)
            if cname not in ("config_hash", "created_utc"):
                upd_cols.append(cname)
                upd_vals.append(v)
        exists = has_hash and (con.execute("SELECT 1 FROM backtest_runs WHERE config_hash = ?", (ch,)).fetchone() is not None)
        if exists and upd_cols:
            con.execute(f"UPDATE backtest_runs SET {', '.join(f'{c}=?' for c in upd_cols)} WHERE config_hash = ?", upd_vals + [ch])
        else:
            con.execute(f"INSERT INTO backtest_runs ({', '.join(ins_cols)}) VALUES ({', '.join('?' for _ in ins_cols)})", ins_vals)
    return ch


def query_registry(ea_name=None, top_n=20, db_path=REGISTRY_DB):
    init_registry(db_path)
    with sqlite3.connect(db_path) as con:
        cols = [r[1] for r in con.execute("PRAGMA table_info(backtest_runs)").fetchall()]
        want = [c for c in ["ea_name", "timeframe", "mode", "status", "trades", "net_profit", "max_dd", "rf", "pf", "winrate", "bt_max_streak", "mc_dd95", "updated_utc"] if c in cols]
        q = f"SELECT {', '.join(want)} FROM backtest_runs"
        args = []
        if ea_name and "ea_name" in cols:
            q += " WHERE ea_name = ?"
            args.append(ea_name)
        if "rf" in cols:
            q += " ORDER BY rf DESC"
        q += " LIMIT ?"
        args.append(top_n)
        return pd.read_sql_query(q, con, params=args)


def bootstrap_stage1(
    symbol="XAUUSD",
    start_date="2024-01-01",
    end_date="2026-12-31",
    force_reload=False,
    label="Stage 1 (GitHub)",
    check_github_updates=True,
    enable_guards=True,
    strict_guard=True,
):
    """All-in-one Stage 1 initializer: mounts Drive safely, checks GitHub commit log, enables Validator guards, loads ticks & initializes Registry."""
    global REGISTRY_DB
    ensure_drive_mounted("/content/drive")

    if check_github_updates:
        check_github_core_update()

    if enable_guards:
        try:
            from . import validator as _val
            _val.enable_changelog_guard(strict=strict_guard)
        except Exception as _ge:
            print(f"[WARN] Không bật được Validator Guard trong bootstrap_stage1: {_ge}", flush=True)

    if os.path.exists("/content"):
        with open("/content/_ea_data_core.py", "w", encoding="utf-8") as f:
            f.write("from ea_core import *\nfrom ea_core.colab_io import *\n")
        if "/content" not in sys.path:
            sys.path.insert(0, "/content")

    times_ms, bids, asks = load_stage1_ticks(
        symbol=symbol, start_date=start_date, end_date=end_date, force_reload=force_reload
    )
    preflight_check(times_ms, bids, asks, label=label)
    REGISTRY_DB = get_registry_db()
    db_path = init_registry(REGISTRY_DB)
    print(f"[Registry] Ready at: {db_path}", flush=True)
    return times_ms, bids, asks


DEFAULT_PROJECTS_ROOT = "/content/drive/MyDrive/Colab Notebooks/AutoEA"


def init_project_dirs(
    project_name: str,
    drive_root: str = DEFAULT_PROJECTS_ROOT,
    verbose: bool = True,
):
    """
    Tự động kiểm tra & tạo cấu trúc thư mục theo tên project trên Google Drive.
    Chưa có thì tạo mới, có rồi thì dùng lại.
    Nếu chưa mount Drive sẽ fallback tạm về /content/<project_name>.
    """
    safe_name = str(project_name).strip().replace(" ", "_")
    if is_drive_mounted("/content/drive"):
        base_root = drive_root
    else:
        base_root = "/content/EA_Quant_Projects" if os.path.exists("/content") else "EA_Quant_Projects"
        if verbose:
            print(f"[Project Dirs] Drive chưa mount -> lưu tạm tại {base_root}", flush=True)

    project_dir = os.path.join(base_root, safe_name)
    config_dir  = os.path.join(project_dir, "configs")
    log_dir     = os.path.join(project_dir, "logs")
    report_dir  = os.path.join(project_dir, "reports")
    set_dir     = os.path.join(project_dir, "sets")

    is_new = not os.path.exists(project_dir)
    for d in (project_dir, config_dir, log_dir, report_dir, set_dir):
        os.makedirs(d, exist_ok=True)

    if verbose:
        status = "ĐÃ TẠO MỚI" if is_new else "ĐÃ TỒN TẠI (dùng lại)"
        print(f"[Project Dirs] {safe_name}: {status} -> {project_dir}", flush=True)

    return {
        "PROJECT_NAME": safe_name,
        "PROJECT_DIR": project_dir,
        "CONFIG_DIR": config_dir,
        "CONFIGS_DIR": config_dir,
        "LOG_DIR": log_dir,
        "LOGS_DIR": log_dir,
        "REPORT_DIR": report_dir,
        "REPORTS_DIR": report_dir,
        "SET_DIR": set_dir,
        "SETS_DIR": set_dir,
    }


def init_stage1(
    ea_name: str,
    ea_version: str = "v1.00",
    symbol: str = "XAUUSD",
    target_tf: str = "M5",
    date_from: str = "2024-01-01",
    date_to: str = "2026-12-31",
    force_reload: bool = False,
    drive_root: str = DEFAULT_PROJECTS_ROOT,
    check_github_updates: bool = True,
    enable_guards: bool = True,
    strict_guard: bool = True,
    allow_no_overlays: bool = False,
    allow_hardcoded_stage2: bool = False,
):
    import importlib
    from . import CORE_VERSION
    from . import ui as _eui
    from . import validator as _val
    importlib.reload(_eui)
    importlib.reload(_val)

    if enable_guards:
        _val.enable_changelog_guard(
            strict=strict_guard,
            allow_no_overlays=allow_no_overlays,
            allow_hardcoded_stage2=allow_hardcoded_stage2,
        )

    times_ms, bids, asks = bootstrap_stage1(
        symbol=symbol,
        start_date=date_from,
        end_date=date_to,
        force_reload=force_reload,
        label=f"Stage 1 (GitHub ea_core v{CORE_VERSION})",
        check_github_updates=check_github_updates,
        enable_guards=False,
    )
    dirs = init_project_dirs(ea_name, drive_root=drive_root, verbose=True)
    print(
        f"[Stage 1 Ready] {ea_name} {ea_version} | ea_core v{CORE_VERSION} | {symbol} | Target={target_tf} | "
        f"{len(times_ms):,} ticks loaded.\n"
        f"[OK] Config: {dirs['CONFIG_DIR']} | Reports: {dirs['REPORTS_DIR']} | Sets: {dirs['SETS_DIR']}"
    )

    from . import ui as _eui
    proj_nb = _eui.get_colab_notebook_name(default=f"{dirs['PROJECT_NAME']}.ipynb")
    s1_df = pd.DataFrame([{
        "EA_Name": ea_name, "Version": ea_version, "Symbol": symbol,
        "TF": target_tf, "Date_Range": f"{date_from} → {date_to}",
        "Ticks": int(len(times_ms)), "Core_Ver": f"v{CORE_VERSION}",
    }])
    s1_tbl = _eui.render_table(s1_df, title=f"🗄️ Stage 1 [{ea_name}]: Core & Tick Data Ready", show_html=False)
    _eui.append_stage_changelog(
        project_notebook=proj_nb,
        stage_num=1,
        stage_title=f"Stage 1 [{ea_name}]: Nạp Core v{CORE_VERSION} & Tick Data ({symbol})",
        inputs_dict={
            "SYMBOL": symbol, "TARGET_TF": target_tf,
            "DATE_RANGE": f"{date_from} → {date_to}",
            "STRICT_GUARD": strict_guard,
            "ALLOW_NO_OVERLAYS": allow_no_overlays,
            "ALLOW_HARDCODED_STAGE2": allow_hardcoded_stage2,
        },
        result_table_html=s1_tbl,
        summary_metrics={"Ticks": int(len(times_ms))},
    )

    return {
        "PROJECT_NOTEBOOK": proj_nb,
        "EA_NAME": ea_name,
        "EA_VERSION": ea_version,
        "SYMBOL": symbol,
        "TARGET_TF": target_tf,
        "START_DATE": date_from,
        "END_DATE": date_to,
        "DATE_FROM": date_from,
        "DATE_TO": date_to,
        "times_ms": times_ms,
        "bids": bids,
        "asks": asks,
        **dirs,
    }


from .zscore_lab import calc_mt5_zscore, run_zscore_lab
