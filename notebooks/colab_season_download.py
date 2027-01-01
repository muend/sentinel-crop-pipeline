"""Season stack download for one fixed UTM window (Colab + Drive).

Fetches a list of dates through the CDSE Process API and writes two files per
date into a persistent folder:

  S2_<yyyymmdd>_10m.tif   B02 B03 B04 B08 SCL          (uint16, 10 m)
  S2_<yyyymmdd>_20m.tif   B05 B06 B07 B8A B11 B12      (uint16, native 20 m)

20 m bands are requested on their own grid, so no pixel is resampled. The run
is resumable: a date whose record and checksums verify is skipped. A request
ledger caps the number of Process API calls and transferred bytes.

Colab usage (credentials come from Colab Secrets, never from the notebook):

    %pip -q install rasterio requests
    %run colab_season_download.py --plan      # no network, prints the plan
    %run colab_season_download.py             # downloads

The Process API filters by UTC day, not by STAC item id; the scene id stored in
each record is the catalog candidate for that day.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOKEN_URL = ("https://identity.dataspace.copernicus.eu/auth/realms/CDSE"
             "/protocol/openid-connect/token")
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
MAX_PROCESS_DIM = 2500
RETRY_STATUS = (429, 500, 502, 503, 504)

EPSG = 32635
# District-level window, 10 m grid (same window as the 2026-05-16 full scene).
BBOX_10M = (464970.0, 4226890.0, 495640.0, 4253610.0)
S2_GRID_ORIGIN = (399960.0, 4300020.0)   # T35SMC upper-left; 20 m cells align here

BANDS_10M = ["B02", "B03", "B04", "B08", "SCL"]
BANDS_20M = ["B05", "B06", "B07", "B8A", "B11", "B12"]

# 2026 season, picked offline from the stored STAC catalog (metadata cloud %).
SEASON_2026 = [
    ("2026-01-11", "S2B_MSIL2A_20260111T090239_N0511_R007_T35SMC_20260111T114520", 29.9),
    ("2026-02-25", "S2C_MSIL2A_20260225T085941_N0512_R007_T35SMC_20260225T125416", 17.6),
    ("2026-03-09", "S2A_MSIL2A_20260309T085731_N0512_R007_T35SMC_20260309T150536", 0.8),
    ("2026-04-06", "S2C_MSIL2A_20260406T085551_N0512_R007_T35SMC_20260406T145909", 0.0),
    ("2026-04-26", "S2C_MSIL2A_20260426T085601_N0512_R007_T35SMC_20260426T143618", 0.0),
    ("2026-05-06", "S2C_MSIL2A_20260506T085601_N0512_R007_T35SMC_20260506T145214", 0.2),
    ("2026-05-16", "S2C_MSIL2A_20260516T085601_N0512_R007_T35SMC_20260516T122708", 0.5),
    ("2026-05-26", "S2C_MSIL2A_20260526T085551_N0512_R007_T35SMC_20260526T121554", 3.4),
    ("2026-06-10", "S2B_MSIL2A_20260610T085559_N0512_R007_T35SMC_20260610T111844", 0.0),
    ("2026-06-25", "S2C_MSIL2A_20260625T085551_N0512_R007_T35SMC_20260625T121709", 0.0),
    ("2026-07-05", "S2C_MSIL2A_20260705T085551_N0512_R007_T35SMC_20260705T121910", 0.0),
    ("2026-07-20", "S2B_MSIL2A_20260720T085559_N0512_R007_T35SMC_20260720T225308", 0.0),
    ("2026-08-04", "S2C_MSIL2A_20260804T085601_N0512_R007_T35SMC_20260804T122655", 0.0),
    ("2026-08-19", "S2B_MSIL2A_20260819T085549_N0512_R007_T35SMC_20260819T111848", 0.0),
    ("2026-09-03", "S2C_MSIL2A_20260903T085551_N0512_R007_T35SMC_20260903T122215", 0.0),
    ("2026-09-18", "S2B_MSIL2A_20260918T085559_N0512_R007_T35SMC_20260918T125815", 0.3),
    ("2026-10-05", "S2A_MSIL2A_20261005T090411_N0513_R007_T35SMC_20261005T140208", 0.0),
    ("2026-10-18", "S2B_MSIL2A_20261018T085949_N0513_R007_T35SMC_20261018T130301", 5.2),
    ("2026-11-07", "S2B_MSIL2A_20261107T090059_N0513_R007_T35SMC_20261107T130652", 16.3),
]

DEFAULT_OUT = "/content/drive/MyDrive/sentinel-crop-pipeline/urla_season_2026"
DEFAULT_MAX_REQUESTS = 110
DEFAULT_MAX_BYTES = 1_700_000_000


class DownloadError(RuntimeError):
    pass


# -- grid ------------------------------------------------------------------

def grid_for(resolution: int, bbox_10m=BBOX_10M, origin=S2_GRID_ORIGIN):
    """Snap the window outward to the native grid of ``resolution``.

    Returns (bbox, width, height). The 10 m window must already be aligned.
    """
    minx, miny, maxx, maxy = bbox_10m
    ox, oy = origin
    minx = ox + math.floor((minx - ox) / resolution) * resolution
    maxx = ox + math.ceil((maxx - ox) / resolution) * resolution
    maxy = oy - math.floor((oy - maxy) / resolution) * resolution
    miny = oy - math.ceil((oy - miny) / resolution) * resolution
    width = round((maxx - minx) / resolution)
    height = round((maxy - miny) / resolution)
    return (minx, miny, maxx, maxy), width, height


def tile_grid(width: int, height: int, max_dim: int = MAX_PROCESS_DIM):
    """Split raster dims into <= max_dim windows: (col_off, row_off, w, h)."""
    def splits(total):
        n = math.ceil(total / max_dim)
        step = math.ceil(total / n)
        return [(off, min(step, total - off)) for off in range(0, total, step)]
    return [(c, r, w, h) for r, h in splits(height) for c, w in splits(width)]


def evalscript(bands: list[str]) -> str:
    inputs = ", ".join(f'"{b}"' for b in bands)
    outputs = ", ".join(f"s.{b}" for b in bands)
    return (
        "//VERSION=3\n"
        "function setup() {\n"
        f'  return {{input: [{{bands: [{inputs}], units: "DN"}}],\n'
        f'          output: {{bands: {len(bands)}, sampleType: "UINT16"}}}};\n'
        "}\n"
        f"function evaluatePixel(s) {{ return [{outputs}]; }}\n"
    )


def process_payload(bbox, width, height, day, bands):
    return {
        "input": {
            "bounds": {
                "bbox": list(bbox),
                "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{EPSG}"},
            },
            "data": [{
                "type": "sentinel-2-l2a",
                "dataFilter": {"timeRange": {
                    "from": f"{day}T00:00:00Z", "to": f"{day}T23:59:59Z"}},
                # explicit: BOA offset removed server-side, no interpolation
                "processing": {"harmonizeValues": True,
                               "upsampling": "NEAREST", "downsampling": "NEAREST"},
            }],
        },
        "output": {
            "width": width, "height": height,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": evalscript(bands),
    }


# -- http ------------------------------------------------------------------

class CdseFetcher:
    """Callable payload -> GeoTIFF bytes, with token refresh and backoff."""

    def __init__(self, session=None):
        import requests
        self.session = session or requests.Session()
        self._token, self._expiry = None, 0.0
        self.harmonize_flag_rejected = False

    def _token_value(self) -> str:
        if self._token and time.time() < self._expiry - 60:
            return self._token
        cid = os.environ.get("CDSE_CLIENT_ID")
        secret = os.environ.get("CDSE_CLIENT_SECRET")
        if not cid or not secret:
            raise DownloadError("CDSE_CLIENT_ID / CDSE_CLIENT_SECRET are not set.")
        resp = self.session.post(TOKEN_URL, timeout=60, data={
            "grant_type": "client_credentials", "client_id": cid, "client_secret": secret})
        if resp.status_code != 200:
            raise DownloadError(f"token request failed: HTTP {resp.status_code}")
        data = resp.json()
        self._token = data["access_token"]
        self._expiry = time.time() + float(data.get("expires_in", 600))
        return self._token

    def __call__(self, payload: dict) -> bytes:
        for attempt in range(5):
            headers = {"Authorization": f"Bearer {self._token_value()}",
                       "Accept": "image/tiff"}
            resp = self.session.post(PROCESS_URL, json=payload, headers=headers, timeout=300)
            if resp.status_code == 200:
                return resp.content
            proc = payload["input"]["data"][0]["processing"]
            if resp.status_code == 400 and "harmonizeValues" in proc:
                # harmonisation is the server default; drop the explicit flag and retry
                payload = json.loads(json.dumps(payload))
                del payload["input"]["data"][0]["processing"]["harmonizeValues"]
                self.harmonize_flag_rejected = True
                continue
            if resp.status_code in RETRY_STATUS and attempt < 4:
                time.sleep(5 * 2 ** attempt)
                continue
            raise DownloadError(f"process request failed: HTTP {resp.status_code} "
                                f"{resp.text[:300]}")
        raise DownloadError("unreachable")


def load_colab_secrets() -> None:
    """Copy CDSE secrets into the environment when running inside Colab."""
    if os.environ.get("CDSE_CLIENT_ID") and os.environ.get("CDSE_CLIENT_SECRET"):
        return
    try:
        from google.colab import userdata
    except ImportError:
        return
    for name in ("CDSE_CLIENT_ID", "CDSE_CLIENT_SECRET"):
        value = userdata.get(name)
        if value:
            os.environ[name] = value.strip()


# -- ledger ----------------------------------------------------------------

class Ledger:
    def __init__(self, path: Path, max_requests: int, max_bytes: int):
        self.path, self.max_requests, self.max_bytes = path, max_requests, max_bytes
        self.data = {"requests": 0, "bytes": 0}
        if path.exists():
            self.data.update(json.loads(path.read_text(encoding="utf-8")))

    def reserve(self) -> None:
        if self.data["requests"] >= self.max_requests:
            raise DownloadError(f"request cap reached ({self.max_requests})")
        if self.data["bytes"] >= self.max_bytes:
            raise DownloadError(f"byte cap reached ({self.max_bytes})")
        # count the attempt before sending, so a crash cannot hide a request
        self.data["requests"] += 1
        self._save()

    def add_bytes(self, n: int) -> None:
        self.data["bytes"] += int(n)
        self._save()

    def _save(self) -> None:
        self.data["updated_utc"] = datetime.now(timezone.utc).isoformat()
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")


# -- raster ----------------------------------------------------------------

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_stack(fetch, ledger: Ledger, day: str, bands: list[str], resolution: int,
                out_path: Path) -> dict:
    """Fetch one date/band group tile by tile into a compressed GeoTIFF."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    bbox, width, height = grid_for(resolution)
    minx, _, _, maxy = bbox
    profile = dict(driver="GTiff", dtype="uint16", count=len(bands), width=width,
                   height=height, crs=f"EPSG:{EPSG}",
                   transform=from_origin(minx, maxy, resolution, resolution),
                   compress="deflate", predictor=2, tiled=True,
                   blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    response_bytes = 0
    tiles = tile_grid(width, height)
    with rasterio.open(out_path, "w", **profile) as dst:
        for col, row, w, h in tiles:
            tile_bbox = (minx + col * resolution, maxy - (row + h) * resolution,
                         minx + (col + w) * resolution, maxy - row * resolution)
            ledger.reserve()
            content = fetch(process_payload(tile_bbox, w, h, day, bands))
            ledger.add_bytes(len(content))
            response_bytes += len(content)
            with MemoryFile(content) as mem, mem.open() as src:
                if (src.count, src.width, src.height) != (len(bands), w, h):
                    raise DownloadError(
                        f"{day} {resolution} m tile {col},{row}: got "
                        f"{src.count}x{src.width}x{src.height}, expected "
                        f"{len(bands)}x{w}x{h}")
                if src.dtypes[0] != "uint16":
                    raise DownloadError(f"{day}: unexpected dtype {src.dtypes[0]}")
                dst.write(src.read(), window=Window(col, row, w, h))
        for i, name in enumerate(bands, start=1):
            dst.set_band_description(i, name)
    return {"bands": bands, "resolution_m": resolution, "bbox": list(bbox),
            "size_px": [width, height], "requests": len(tiles),
            "response_bytes": response_bytes}


def quality_10m(path: Path) -> dict:
    """Structural checks + SCL statistics for the 10 m file."""
    import rasterio
    with rasterio.open(path) as src:
        scl = src.read(BANDS_10M.index("SCL") + 1)
        optical_max = int(max(src.read(i).max() for i in range(1, 5)))
    codes, counts = np.unique(scl, return_counts=True)
    if codes.max() > 11:
        raise DownloadError(f"{path.name}: SCL code {int(codes.max())} out of range")
    if optical_max == 0:
        raise DownloadError(f"{path.name}: optical bands are empty")
    total = scl.size
    by_code = {int(c): int(n) for c, n in zip(codes, counts)}
    usable = sum(n for c, n in by_code.items() if c in (4, 5, 6, 7))
    return {"scl_counts": by_code,
            "nodata_fraction": round(by_code.get(0, 0) / total, 6),
            "usable_fraction": round(usable / total, 6),
            "vegetation_or_soil_fraction": round(
                (by_code.get(4, 0) + by_code.get(5, 0)) / total, 6)}


def record_is_valid(out_dir: Path, record_path: Path) -> bool:
    if not record_path.exists():
        return False
    try:
        rec = json.loads(record_path.read_text(encoding="utf-8"))
        for item in rec["files"].values():
            p = out_dir / item["name"]
            if not p.exists() or p.stat().st_size != item["bytes"]:
                return False
            if sha256_of(p) != item["sha256"]:
                return False
    except (KeyError, ValueError, OSError):
        return False
    return True


def download_date(fetch, ledger: Ledger, out_dir: Path, day: str, scene_id: str,
                  cloud_pct: float, work_dir: Path) -> dict:
    """Download one date to local scratch, verify, then persist to out_dir."""
    stamp = day.replace("-", "")
    record_path = out_dir / f"S2_{stamp}_record.json"
    files = {}
    for key, bands, res in (("10m", BANDS_10M, 10), ("20m", BANDS_20M, 20)):
        name = f"S2_{stamp}_{key}.tif"
        local = work_dir / name
        info = fetch_stack(fetch, ledger, day, bands, res, local)
        digest = sha256_of(local)
        target = out_dir / name
        tmp_target = out_dir / (name + ".part")
        shutil.copyfile(local, tmp_target)
        if sha256_of(tmp_target) != digest:
            tmp_target.unlink(missing_ok=True)
            raise DownloadError(f"{name}: checksum changed while copying to {out_dir}")
        os.replace(tmp_target, target)
        info.update(name=name, bytes=target.stat().st_size, sha256=digest)
        if key == "10m":
            info["quality"] = quality_10m(local)
        local.unlink()
        files[key] = info
    record = {
        "day": day, "catalog_candidate": scene_id, "catalog_cloud_pct": cloud_pct,
        "epsg": EPSG, "harmonize_values": True, "resampling": "NEAREST",
        "units": "DN (reflectance = DN / 10000)",
        "note": "Process API filters by UTC day, not by STAC item id",
        "files": files,
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def plan(dates=SEASON_2026) -> dict:
    per_date_requests, per_date_raw = 0, 0
    for bands, res in ((BANDS_10M, 10), (BANDS_20M, 20)):
        _, w, h = grid_for(res)
        per_date_requests += len(tile_grid(w, h))
        per_date_raw += w * h * len(bands) * 2
    return {"dates": len(dates), "requests_per_date": per_date_requests,
            "total_requests": per_date_requests * len(dates),
            "uncompressed_gb": round(per_date_raw * len(dates) / 1e9, 2),
            "grid_10m": grid_for(10), "grid_20m": grid_for(20)}


def run(out_dir, fetch=None, dates=SEASON_2026, max_requests=DEFAULT_MAX_REQUESTS,
        max_bytes=DEFAULT_MAX_BYTES, log=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(out_dir / "request_ledger.json", max_requests, max_bytes)
    if fetch is None:
        load_colab_secrets()
        fetch = CdseFetcher()
    done, skipped = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (day, scene_id, cloud) in enumerate(dates, start=1):
            stamp = day.replace("-", "")
            if record_is_valid(out_dir, out_dir / f"S2_{stamp}_record.json"):
                skipped.append(day)
                log(f"[{i}/{len(dates)}] {day} already verified, skipped")
                continue
            rec = download_date(fetch, ledger, out_dir, day, scene_id, cloud, Path(tmp))
            q = rec["files"]["10m"]["quality"]
            mb = sum(f["bytes"] for f in rec["files"].values()) / 1e6
            log(f"[{i}/{len(dates)}] {day} saved {mb:.0f} MB, "
                f"usable {q['usable_fraction']:.1%}, nodata {q['nodata_fraction']:.1%}")
            done.append(day)
    summary = {"downloaded": done, "skipped": skipped,
               "requests_used": ledger.data["requests"],
               "response_bytes": ledger.data["bytes"],
               "utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "SEASON_STATUS.json").write_text(json.dumps(summary, indent=2),
                                                encoding="utf-8")
    log(f"Done: {len(done)} downloaded, {len(skipped)} skipped, "
        f"{ledger.data['requests']} requests, {ledger.data['bytes'] / 1e9:.2f} GB responses")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--plan", action="store_true", help="print the plan, no network")
    ap.add_argument("--limit", type=int, default=None, help="only the first N dates")
    ap.add_argument("--max-requests", type=int, default=DEFAULT_MAX_REQUESTS)
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = ap.parse_args(argv)
    dates = SEASON_2026[: args.limit] if args.limit else SEASON_2026
    if args.plan:
        print(json.dumps(plan(dates), indent=2))
        return 0
    if not Path(args.out_dir).parent.exists():
        print(f"Parent of {args.out_dir} does not exist. Mount Drive first.")
        return 1
    run(args.out_dir, dates=dates, max_requests=args.max_requests,
        max_bytes=args.max_bytes)
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
