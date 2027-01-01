# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pandas",
#     "pyarrow",
#     "pyproj",
#     "rasterio",
#     "shapely",
# ]
# ///
"""Step 2: Stream & cache AlphaEarth Foundations 2025 for all 40 BG/ES 2025 windows.

Outputs under `c:\\Projeler\\sentinel-crop-pipeline\\data\\aef_cache`:
- `bges_2025/{window_id}.npz` (raw int8 64x512x512 cube per window, resumable)
- `bges_2025_parcels.npz` (L2-normalized 64-D parcel embeddings for all 19,627 parcels)
- `bges_2025_corine9_pixels.npz` (stratified pixel sample for 9-class CORINE v2 matching)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DRIVE_BASE = Path("G:/Drive'ım/sentinel-crop-pipeline")
CACHE_DIR = REPO_ROOT / "data/aef_cache"
WIN_CACHE = CACHE_DIR / "bges_2025"

sys.path.insert(0, str(SCRIPT_DIR))
import aef_cog  # noqa: E402

GROUP_3 = {
    "vineyard": 0,
    "olive": 1,
    "orchard": 1,
    "citrus": 1,
    **{
        g: 2
        for g in (
            "cereal",
            "legume",
            "melon_squash",
            "other_vegetable",
            "rapeseed",
            "summer_field_crop",
            "summer_vegetable",
        )
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--band-chunk", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 40 windows")
    ap.add_argument("--max-px-per-class-split", type=int, default=4000)
    args = ap.parse_args()

    WIN_CACHE.mkdir(parents=True, exist_ok=True)
    pilot_dir = DRIVE_BASE / "datasets/pilot_2025"
    print("Loading AlphaEarth index...", flush=True)
    idx_df = aef_cog.ensure_index(CACHE_DIR)
    print(f"Index loaded: {len(idx_df)} tiles (year {args.year}: {int((idx_df['year']==args.year).sum())} tiles)", flush=True)

    win_geo = json.loads((pilot_dir / "pilot_windows.geojson").read_text(encoding="utf-8"))
    win_meta = {
        f["properties"]["window_id"]: f["properties"]
        for f in win_geo["features"]
    }

    m1 = np.load(pilot_dir / "unet_masks_v1.npz", allow_pickle=False)
    m2 = np.load(pilot_dir / "unet_masks_v2.npz", allow_pickle=False)
    t1 = np.load(pilot_dir / "table_v1/parcel_series.npz", allow_pickle=False)

    windows_v1 = [str(w) for w in m1["windows"]]
    windows_v2 = [str(w) for w in m2["windows"]]
    assert windows_v1 == windows_v2, "Window ordering mismatch between v1 and v2 masks"
    index_all = m1["index"]       # (40, 512, 512) int32
    label_v2_all = m2["label"]    # (40, 512, 512) uint8
    split_win = [str(s) for s in m1["split"]]
    classes_v2 = [str(c) for c in m2["classes"]]
    n_parcels = len(t1["sample_id"])
    print(f"Loaded pilot masks: {len(windows_v1)} windows, {n_parcels} parcels, v2 classes={classes_v2}", flush=True)

    # Stream & cache each window
    n_run = args.limit if args.limit > 0 else len(windows_v1)
    t_start = time.time()
    for wi in range(n_run):
        wid = windows_v1[wi]
        out_path = WIN_CACHE / f"{wid}.npz"
        meta = win_meta[wid]
        epsg = int(meta["epsg"])
        bbox = tuple(float(v) for v in meta["bbox_utm"])
        if out_path.exists():
            if (wi + 1) % 10 == 0 or wi == 0 or wi + 1 == n_run:
                print(f"  [{wi+1}/{n_run}] {wid} cached", flush=True)
            continue

        tiles = aef_cog.find_utm_tiles(idx_df, args.year, epsg, bbox)
        if tiles.empty:
            raise RuntimeError(f"No AlphaEarth {args.year} tiles found for {wid} epsg={epsg} bbox={bbox}")
        tile_paths = tiles["path"].tolist()
        tw0 = time.time()
        raw, _tr = aef_cog.read_utm_window_int8(
            tile_paths,
            epsg=epsg,
            bbox_utm=bbox,
            res=10.0,
            max_workers=args.max_workers,
            prefer_gcs=True,
            band_chunk=args.band_chunk,
        )
        assert raw.shape == (64, 512, 512), f"Unexpected shape {raw.shape} for {wid}"
        valid = aef_cog.valid_pixel_mask_int8(raw)
        valid_pct = 100.0 * float(valid.mean())
        # Sanity check L2 norm on a random subset of valid pixels
        if valid.any():
            vr, vc = np.nonzero(valid)
            step = max(1, len(vr) // 500)
            samp = aef_cog.dequantize_int8(raw[:, vr[::step], vc[::step]])
            med_norm = float(np.median(np.linalg.norm(samp, axis=0)))
        else:
            med_norm = float("nan")
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, raw=raw)
        tmp.replace(out_path)
        print(
            f"  [{wi+1}/{n_run}] {wid} ({meta['split']}, EPSG:{epsg}, {len(tile_paths)} tile(s)) "
            f"valid={valid_pct:.1f}% med||v||={med_norm:.4f} in {time.time()-tw0:.1f}s",
            flush=True,
        )

    if n_run < len(windows_v1):
        print(f"Partial run ({n_run}/{len(windows_v1)}) finished in {time.time()-t_start:.1f}s", flush=True)
        return 0

    # Aggregate L2-normalized parcel embeddings across all 40 windows
    print("Aggregating parcel embeddings and 9-class CORINE pixel samples...", flush=True)
    emb_all = np.full((n_parcels, 64), np.nan, dtype=np.float32)
    valid_px_all = np.zeros(n_parcels, dtype=np.int32)
    rng = np.random.default_rng(42)

    # Collect per-(split, class) pixel samples
    px_buckets: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    per_win_cap = 600
    n_v2_classes = len(classes_v2)

    for wi, wid in enumerate(windows_v1):
        raw = np.load(WIN_CACHE / f"{wid}.npz", allow_pickle=False)["raw"]
        idx_w = index_all[wi]
        mask_w = idx_w >= 0
        if mask_w.any():
            local_ids = np.unique(idx_w[mask_w])
            emb_w, cnt_w = aef_cog.reduce_parcel_embeddings(raw, idx_w, n_parcels)
            emb_all[local_ids] = emb_w[local_ids]
            valid_px_all[local_ids] = cnt_w[local_ids]

        # Sample CORINE v2 pixels
        lbl_w = label_v2_all[wi]
        valid_w = aef_cog.valid_pixel_mask_int8(raw)
        sp = split_win[wi]
        for c in range(n_v2_classes):
            rr, cc = np.nonzero((lbl_w == c) & valid_w)
            if len(rr) == 0:
                continue
            k = min(per_win_cap, len(rr))
            sel = rng.choice(len(rr), size=k, replace=False)
            vecs = aef_cog.dequantize_int8(raw[:, rr[sel], cc[sel]]).T  # (k, 64)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            ok = (norms[:, 0] > 0) & np.isfinite(norms[:, 0])
            px_buckets[(sp, c)].append((vecs[ok] / norms[ok]).astype(np.float32))

    # Sanity checks
    have_cnt = t1["have"].sum(axis=1).astype(np.int16)
    group_arr = t1["group"]
    split_arr = t1["split"]
    ok_emb = np.isfinite(emb_all).all(axis=1)
    norms = np.linalg.norm(emb_all[ok_emb], axis=1)
    print(f"Parcels with valid AEF 2025 embedding: {int(ok_emb.sum())}/{n_parcels}", flush=True)
    print(f"  valid_px > 0: {int((valid_px_all > 0).sum())}, norm min/med/max: {norms.min():.6f}/{np.median(norms):.6f}/{norms.max():.6f}", flush=True)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Norm out of tolerance: {norms.min()}..{norms.max()}"

    in_g3 = np.array([str(g) in GROUP_3 for g in group_arr])
    test_g3 = (split_arr == "test") & (have_cnt >= 9) & in_g3
    print(f"  3-class test parcels (have>=9): {int(test_g3.sum())} (valid AEF: {int((test_g3 & ok_emb).sum())})", flush=True)
    test_16 = (split_arr == "test") & (have_cnt >= 9)
    print(f"  All-group test parcels (have>=9): {int(test_16.sum())} (valid AEF: {int((test_16 & ok_emb).sum())})", flush=True)
    test_olive = (split_arr == "test") & (have_cnt >= 9) & (group_arr == "olive")
    print(f"  Spanish olive test parcels (have>=9): {int(test_olive.sum())} (valid AEF: {int((test_olive & ok_emb).sum())})", flush=True)

    out_parcels = CACHE_DIR / "bges_2025_parcels.npz"
    np.savez_compressed(
        out_parcels,
        emb=emb_all,
        valid_px=valid_px_all,
        interior_px=t1["interior_px"].astype(np.int32),
        sample_id=t1["sample_id"],
        window=t1["window"],
        split=t1["split"],
        crop=t1["crop"],
        group=t1["group"],
        s2_have_count=have_cnt,
    )
    print(f"Saved {out_parcels}", flush=True)

    # Cap per-(split, class) CORINE v2 pixels and save
    px_X, px_y, px_split = [], [], []
    print("CORINE 9-class pixel sample counts:", flush=True)
    for sp in ("train", "val", "test"):
        row_counts = {}
        for c in range(n_v2_classes):
            parts = px_buckets.get((sp, c), [])
            if not parts:
                row_counts[classes_v2[c]] = 0
                continue
            arr = np.concatenate(parts, axis=0)
            if len(arr) > args.max_px_per_class_split:
                sel = rng.choice(len(arr), size=args.max_px_per_class_split, replace=False)
                arr = arr[sel]
            px_X.append(arr)
            px_y.append(np.full(len(arr), c, dtype=np.int16))
            px_split.append(np.full(len(arr), sp, dtype="<U5"))
            row_counts[classes_v2[c]] = len(arr)
        print(f"  {sp}: {row_counts}", flush=True)

    out_px = CACHE_DIR / "bges_2025_corine9_pixels.npz"
    np.savez_compressed(
        out_px,
        emb=np.concatenate(px_X, axis=0),
        y=np.concatenate(px_y, axis=0),
        split=np.concatenate(px_split, axis=0),
        classes=np.array(classes_v2),
    )
    print(f"Saved {out_px} | Total elapsed: {time.time()-t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
