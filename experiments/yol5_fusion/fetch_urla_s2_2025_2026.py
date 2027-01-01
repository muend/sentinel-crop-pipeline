"""Fetch 2025-2026 Sentinel-2 L2A 15-day parcel time series via CDSE Statistical API.

Queries all 69 features in `blind_queue_neutral.geojson` (57 DEV + 12 HOLDOUT) over:
  2025-01-01T00:00:00Z -> 2026-12-31T23:59:59Z (P15D = 48 intervals)
Outputs:
- `data/s2_cache/urla_queue_s2_2025_2026.npz`
- `experiments/yol5_fusion/outputs/urla_queue_s2_phenology.csv`

STRICTLY READ-ONLY on Astra's folders; NEVER prints secrets; NEVER embeds into blind_workbench.html.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
NEUTRAL_GJ = REPO_ROOT / "experiments" / "yol1_blind_verify" / "outputs" / "blind_queue_neutral.geojson"
S2_CACHE_DIR = REPO_ROOT / "data" / "s2_cache"
OUT_DIR = SCRIPT_DIR / "outputs"

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
STATS_URL = "https://sh.dataspace.copernicus.eu/api/v1/statistics"
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]

EVALSCRIPT = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12","SCL","dataMask"], units: "DN" }],
    output: [
      { id: "bands", bands: 10, sampleType: "UINT16" },
      { id: "dataMask", bands: 1 }
    ]
  };
}
function evaluatePixel(s) {
  let ok = s.dataMask === 1 && s.SCL !== 0 && s.SCL !== 1 && s.SCL !== 3 && s.SCL !== 8 && s.SCL !== 9 && s.SCL !== 10 && s.SCL !== 11;
  return {
    bands: [s.B02, s.B03, s.B04, s.B05, s.B06, s.B07, s.B08, s.B8A, s.B11, s.B12],
    dataMask: [ok ? 1 : 0]
  };
}
"""


def load_env(env_path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_path.exists():
        return vals
    for ln in env_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


class TokenManager:
    def __init__(self, cid: str, csec: str):
        self._cid = cid
        self._csec = csec
        self._tok = ""
        self._ts = 0.0
        self._lock = threading.Lock()

    def get(self, force: bool = False) -> str:
        with self._lock:
            if not force and self._tok and (time.time() - self._ts) < 480.0:
                return self._tok
            payload = urllib.parse.urlencode(
                {"grant_type": "client_credentials", "client_id": self._cid, "client_secret": self._csec}
            ).encode("utf-8")
            req = urllib.request.Request(
                TOKEN_URL,
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                self._tok = json.loads(resp.read().decode("utf-8"))["access_token"]
                self._ts = time.time()
            return self._tok


def fetch_one(feat: dict, tm: TokenManager) -> tuple[str, str, list[dict]]:
    code = feat["properties"]["review_code"]
    split = feat["properties"]["split"]
    body = {
        "input": {
            "bounds": {
                "geometry": feat["geometry"],
                "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
            },
            "data": [{"type": "sentinel-2-l2a", "dataFilter": {"mosaickingOrder": "leastCC"}}],
        },
        "aggregation": {
            "timeRange": {"from": "2025-01-01T00:00:00Z", "to": "2026-12-31T23:59:59Z"},
            "aggregationInterval": {"of": "P15D"},
            "resx": 0.0001,
            "resy": 0.0001,
            "evalscript": EVALSCRIPT,
        },
        "calculations": {"bands": {"statistics": {"default": {"percentiles": {"k": [50]}}}}},
    }
    raw_body = json.dumps(body).encode("utf-8")

    last_err = None
    for attempt in range(4):
        try:
            tok = tm.get(force=(attempt > 0 and isinstance(last_err, urllib.error.HTTPError) and last_err.code == 401))
            req = urllib.request.Request(
                STATS_URL,
                data=raw_body,
                headers={
                    "Authorization": f"Bearer {tok}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                res = json.loads(r.read().decode("utf-8"))
            return code, split, res.get("data", [])
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) or exc.code == 401:
                time.sleep(3.0 * (2 ** attempt))
                continue
            body_txt = exc.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"{code}: HTTP {exc.code} {body_txt}") from exc
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"{code}: failed after retries ({last_err})")


def main() -> None:
    S2_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    env = load_env(REPO_ROOT / ".env")
    cid = os.environ.get("CDSE_CLIENT_ID") or env.get("CDSE_CLIENT_ID", "")
    csec = os.environ.get("CDSE_CLIENT_SECRET") or env.get("CDSE_CLIENT_SECRET", "")
    if not cid or not csec:
        raise RuntimeError("CDSE_CLIENT_ID / CDSE_CLIENT_SECRET missing in .env")
    tm = TokenManager(cid, csec)

    gj = json.loads(NEUTRAL_GJ.read_text(encoding="utf-8"))
    feats = sorted(gj["features"], key=lambda x: x["properties"]["review_code"])
    n = len(feats)

    # Smart geometry-keyed cache reuse from previous snapshot (avoids re-hitting CDSE for unchanged parcels)
    snap_path = S2_CACHE_DIR / "s2_by_geom_snapshot.npz"
    cached_by_gkey: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    snap_dates = snap_doy = snap_year = None
    if snap_path.exists():
        sn = np.load(snap_path, allow_pickle=False)
        snap_dates = [str(x) for x in sn["dates"]]
        snap_doy = sn["doy"]
        snap_year = sn["year"]
        for si, gk in enumerate(sn["geom_key"]):
            if sn["have"][si].sum() > 0:
                cached_by_gkey[str(gk)] = (sn["med"][si], sn["have"][si], sn["sample_count"][si])

    def geom_key(f: dict) -> str:
        p = f["properties"]
        return f"{float(p['lon']):.5f}_{float(p['lat']):.5f}_{float(p['area_ha']):.4f}"

    to_fetch = [f for f in feats if geom_key(f) not in cached_by_gkey]
    print(f"S2 2025-2026: total={n}, reused_from_cache={n - len(to_fetch)}, to_fetch_cdse={len(to_fetch)}", flush=True)

    t0 = time.time()
    raw_results: dict[str, tuple[str, list[dict]]] = {}
    failed: list[str] = []
    if to_fetch:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(fetch_one, f, tm) for f in to_fetch]
            done = 0
            for fut in as_completed(futs):
                done += 1
                try:
                    code, split, intervals = fut.result()
                    raw_results[code] = (split, intervals)
                except Exception as exc:
                    failed.append(str(exc))
                    print(f"  [warn] {exc}", flush=True)
                if done % 15 == 0 or done == len(to_fetch):
                    print(f"  [{done}/{len(to_fetch)}] done ({time.time()-t0:.1f}s, failed={len(failed)})", flush=True)

    if len(failed) > int(0.15 * max(len(to_fetch), 1)) and len(failed) > 0:
        raise RuntimeError(f"Too many failures ({len(failed)}/{len(to_fetch)}): {failed[:5]}")

    # Build aligned arrays using snapshot dates or first fetched response
    if snap_dates is not None:
        dates = snap_dates
        doy = snap_doy
        year = snap_year
    else:
        sample_intervals = next(iter(raw_results.values()))[1]
        dates = [iv["interval"]["from"][:10] for iv in sample_intervals]
        doy = np.array([datetime.strptime(d, "%Y-%m-%d").timetuple().tm_yday for d in dates], dtype=np.int16)
        year = np.array([int(d[:4]) for d in dates], dtype=np.int16)
    t_steps = len(dates)

    codes = np.array([f["properties"]["review_code"] for f in feats])
    splits = np.array([f["properties"]["split"] for f in feats])
    med = np.full((n, t_steps, 10), np.nan, dtype=np.float32)
    have = np.zeros((n, t_steps), dtype=bool)
    scount = np.zeros((n, t_steps), dtype=np.int32)

    for i, f in enumerate(feats):
        gk = geom_key(f)
        if gk in cached_by_gkey:
            med[i], have[i], scount[i] = cached_by_gkey[gk]
            continue
        code = f["properties"]["review_code"]
        if code not in raw_results:
            continue
        _sp, ivs = raw_results[code]
        for ti, iv in enumerate(ivs[:t_steps]):
            bdict = iv.get("outputs", {}).get("bands", {}).get("bands", {})
            b0_stats = bdict.get("B0", {}).get("stats", {})
            cnt = int(b0_stats.get("sampleCount", 0) or 0)
            nd_cnt = int(b0_stats.get("noDataCount", 0) or 0)
            valid_cnt = max(0, cnt - nd_cnt)
            scount[i, ti] = valid_cnt
            if valid_cnt <= 0:
                continue
            vals = []
            ok_step = True
            for bi in range(10):
                st = bdict.get(f"B{bi}", {}).get("stats", {})
                p50 = (st.get("percentiles") or {}).get("50.0")
                if p50 is None or not np.isfinite(p50):
                    p50 = st.get("mean")
                if p50 is None or not np.isfinite(p50):
                    ok_step = False
                    break
                vals.append(float(p50))
            if ok_step:
                med[i, ti, :] = np.clip(np.array(vals, dtype=np.float32) / 10000.0, 0.0, 1.5)
                have[i, ti] = True

    npz_path = S2_CACHE_DIR / "urla_queue_s2_2025_2026.npz"
    np.savez_compressed(
        npz_path,
        review_code=codes,
        split=splits,
        bands=np.array(BANDS),
        dates=np.array(dates),
        doy=doy,
        year=year,
        med=med,
        have=have,
        sample_count=scount,
    )

    # Compute phenology CSV (B04=2, B08=6)
    i_r, i_n = BANDS.index("B04"), BANDS.index("B08")
    i_b05, i_b11 = BANDS.index("B05"), BANDS.index("B11")
    ndvi = np.where(have, (med[..., i_n] - med[..., i_r]) / np.maximum(med[..., i_n] + med[..., i_r], 1e-6), np.nan)
    ndre = np.where(have, (med[..., i_n] - med[..., i_b05]) / np.maximum(med[..., i_n] + med[..., i_b05], 1e-6), np.nan)
    ndmi = np.where(have, (med[..., i_n] - med[..., i_b11]) / np.maximum(med[..., i_n] + med[..., i_b11], 1e-6), np.nan)

    def safe_med(arr: np.ndarray, mask: np.ndarray) -> float:
        vv = arr[mask]
        vv = vv[np.isfinite(vv)]
        return round(float(np.median(vv)), 4) if len(vv) else float("nan")

    def safe_p(arr: np.ndarray, mask: np.ndarray, q: float) -> float:
        vv = arr[mask]
        vv = vv[np.isfinite(vv)]
        return round(float(np.percentile(vv, q)), 4) if len(vv) else float("nan")

    rows = []
    m_win25 = (year == 2025) & ((doy <= 80) | (doy >= 320))
    m_sum25 = (year == 2025) & (doy >= 165) & (doy <= 255)
    m_win26 = (year == 2026) & ((doy <= 80) | (doy >= 320))
    m_sum26 = (year == 2026) & (doy >= 165) & (doy <= 255)
    m_win = (doy <= 80) | (doy >= 320)
    m_sum = (doy >= 165) & (doy <= 255)

    for i in range(n):
        w25, s25 = safe_med(ndvi[i], have[i] & m_win25), safe_med(ndvi[i], have[i] & m_sum25)
        w26, s26 = safe_med(ndvi[i], have[i] & m_win26), safe_med(ndvi[i], have[i] & m_sum26)
        w_all, s_all = safe_med(ndvi[i], have[i] & m_win), safe_med(ndvi[i], have[i] & m_sum)
        p10, p90 = safe_p(ndvi[i], have[i], 10), safe_p(ndvi[i], have[i], 90)
        amp = round(p90 - p10, 4) if np.isfinite(p10) and np.isfinite(p90) else float("nan")
        rows.append({
            "review_code": str(codes[i]),
            "split": str(splits[i]),
            "s2_valid_steps": int(have[i].sum()),
            "s2_total_steps": t_steps,
            "s2_ndvi_win25": w25,
            "s2_ndvi_sum25": s25,
            "s2_ndvi_win26": w26,
            "s2_ndvi_sum26": s26,
            "s2_ndvi_win_med": w_all,
            "s2_ndvi_sum_med": s_all,
            "s2_ndvi_p10": p10,
            "s2_ndvi_p90": p90,
            "s2_ndvi_amp": amp,
            "s2_ndre_med": safe_med(ndre[i], have[i]),
            "s2_ndmi_med": safe_med(ndmi[i], have[i]),
            "s2_ndmi_sum_med": safe_med(ndmi[i], have[i] & m_sum),
        })

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "urla_queue_s2_phenology.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    # Sanity checks
    refl_ok = med[have]
    ndvi_ok = ndvi[have & np.isfinite(ndvi)]
    print(f"[wrote] {npz_path} ({npz_path.stat().st_size/1024:.1f} KB)")
    print(f"[wrote] {csv_path} ({len(df)} rows)")
    print(
        f"Sanity: failed={len(failed)}, valid_steps median={df['s2_valid_steps'].median():.0f}/{t_steps}, "
        f"min={df['s2_valid_steps'].min()}, refl=[{refl_ok.min():.4f}, {refl_ok.max():.4f}], "
        f"ndvi=[{ndvi_ok.min():.3f}, {ndvi_ok.max():.3f}]"
    )
    assert float(refl_ok.min()) >= 0.0 and float(refl_ok.max()) <= 1.5, "Reflectance out of range!"
    assert float(ndvi_ok.min()) >= -1.0 and float(ndvi_ok.max()) <= 1.0, "NDVI out of range!"


if __name__ == "__main__":
    main()
