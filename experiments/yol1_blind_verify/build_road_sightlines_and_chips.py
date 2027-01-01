# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pandas",
#     "pillow",
#     "pyproj",
#     "shapely",
# ]
# ///
"""Compute nearest OSM road viewpoint + parcel-aimed compass heading & generate DEV map chips.

Outputs (strictly zero Urla leakage / zero holdout mixing):
- `outputs/urla_osm_roads_cache.json` (cached Overpass road network)
- `outputs/road_sightlines.json` (keyed ONLY by neutral review_code)
- `verification_media/dev/<CODE>_<lat>_<lon>_hdg<deg>_map.jpg` (57 DEV chips, 448x448 Esri z=18)
- `verification_media/dev/manifest.csv`
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from shapely.geometry import LineString, shape
from shapely.ops import nearest_points, transform as shp_transform
from shapely.strtree import STRtree

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "outputs"
NEUTRAL_GJ = OUT_DIR / "blind_queue_neutral.geojson"
ROADS_CACHE = OUT_DIR / "urla_osm_roads_cache.json"
SIGHTLINES_OUT = OUT_DIR / "road_sightlines.json"
MEDIA_ROOT = SCRIPT_DIR / "verification_media"

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
OVERPASS_QUERY = (
    '[out:json][timeout:60];'
    'way[highway~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service|road|track)$"]'
    '(38.10,26.44,38.48,26.90);'
    'out geom;'
)
ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ZOOM = 18
CHIP_PX = 448

TO_UTM = Transformer.from_crs(4326, 32635, always_xy=True).transform
TO_WGS = Transformer.from_crs(32635, 4326, always_xy=True).transform


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for fp in cands:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def fetch_or_load_roads() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if ROADS_CACHE.exists() and ROADS_CACHE.stat().st_size > 10_000:
        data = json.loads(ROADS_CACHE.read_text(encoding="utf-8"))
        elems = data.get("elements", [])
        print(f"[cache hit] {ROADS_CACHE.name}: {len(elems):,} ways", flush=True)
        return elems

    last_err = None
    for url in OVERPASS_URLS:
        for attempt in range(2):
            try:
                print(f"[overpass] Fetching Urla roads from {url} (attempt {attempt+1})...", flush=True)
                req = urllib.request.Request(
                    url,
                    data=urllib.parse.urlencode({"data": OVERPASS_QUERY}).encode("utf-8"),
                    headers={"User-Agent": "urla-crop-research/1.0"},
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    raw = resp.read().decode("utf-8")
                data = json.loads(raw)
                elems = data.get("elements", [])
                if len(elems) < 100:
                    raise RuntimeError(f"Unexpectedly few road ways: {len(elems)}")
                ROADS_CACHE.write_text(raw, encoding="utf-8")
                print(f"[cached] {ROADS_CACHE.name}: {len(elems):,} ways ({ROADS_CACHE.stat().st_size/1e6:.2f} MB)", flush=True)
                return elems
            except Exception as exc:
                last_err = exc
                print(f"  [warn] {url} failed: {exc}", flush=True)
                time.sleep(1.5)
    raise RuntimeError(f"Failed to fetch Urla OSM roads from all Overpass endpoints: {last_err}")


def compute_bearing_utm(x0: float, y0: float, x1: float, y1: float) -> int:
    """Forward compass bearing (0=N, 90=E, 180=S, 270=W) in EPSG:32635 meters."""
    ang = math.degrees(math.atan2(x1 - x0, y1 - y0))
    return int(round((ang + 360.0) % 360.0)) % 360


def lonlat_to_world_px(lon: float, lat: float, z: int = ZOOM) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n * 256.0
    lat_rad = math.radians(max(min(lat, 85.0511), -85.0511))
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * 256.0
    return x, y


def fetch_tile(z: int, x: int, y: int) -> Image.Image | None:
    url = ESRI_URL.format(z=z, x=x, y=y)
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "urla-crop-research/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                return Image.open(io.BytesIO(r.read())).convert("RGB")
        except Exception:
            if attempt == 0:
                time.sleep(0.3)
    return None


def draw_arrow(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, color=(34, 211, 238, 255)) -> None:
    draw.line([(x0, y0), (x1, y1)], fill=(15, 23, 42, 220), width=6)
    draw.line([(x0, y0), (x1, y1)], fill=color, width=3)
    ang = math.atan2(y1 - y0, x1 - x0)
    head_len = 13.0
    for sgn in (-1, 1):
        ha = ang + math.pi + sgn * 0.45
        hx = x1 + head_len * math.cos(ha)
        hy = y1 + head_len * math.sin(ha)
        draw.line([(x1, y1), (hx, hy)], fill=(15, 23, 42, 220), width=6)
        draw.line([(x1, y1), (hx, hy)], fill=color, width=3)


def generate_chip(feat: dict, sight: dict | None, out_path: Path) -> bool:
    p = feat["properties"]
    lon, lat = float(p["lon"]), float(p["lat"])
    cx, cy = lonlat_to_world_px(lon, lat, ZOOM)
    half = CHIP_PX // 2
    px0, py0 = int(round(cx - half)), int(round(cy - half))
    px1, py1 = px0 + CHIP_PX, py0 + CHIP_PX
    tx0, tx1 = px0 // 256, (px1 - 1) // 256
    ty0, ty1 = py0 // 256, (py1 - 1) // 256

    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (30, 30, 30))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            im = fetch_tile(ZOOM, tx, ty)
            if im is None:
                return False
            canvas.paste(im, ((tx - tx0) * 256, (ty - ty0) * 256))

    chip = canvas.crop((px0 - tx0 * 256, py0 - ty0 * 256, px0 - tx0 * 256 + CHIP_PX, py0 - ty0 * 256 + CHIP_PX))
    if float(np.asarray(chip, dtype=np.float32).std()) < 8.0:
        return False

    d = ImageDraw.Draw(chip, "RGBA")
    # Draw yellow parcel polygon
    geom = shape(feat["geometry"])
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for pg in polys:
        pts = [
            (lonlat_to_world_px(lo, la, ZOOM)[0] - px0, lonlat_to_world_px(lo, la, ZOOM)[1] - py0)
            for lo, la in pg.exterior.coords
        ]
        if len(pts) >= 3:
            d.polygon(pts, fill=(250, 204, 21, 24))
            d.line(pts, fill=(15, 23, 42, 220), width=5)
            d.line(pts, fill=(250, 204, 21, 255), width=3)

    # Draw road camera marker + sightline arrow toward parcel center
    pcx, pcy = cx - px0, cy - py0
    if sight is not None:
        rx, ry = lonlat_to_world_px(sight["road_lon"], sight["road_lat"], ZOOM)
        rx_c, ry_c = rx - px0, ry - py0
        in_chip = (10 <= rx_c <= CHIP_PX - 10) and (10 <= ry_c <= CHIP_PX - 10)
        if in_chip:
            # Stop arrow slightly before center so polygon stays readable
            dx, dy = pcx - rx_c, pcy - ry_c
            dist = math.hypot(dx, dy)
            if dist > 20:
                tx_a = rx_c + dx * min(0.75, (dist - 14) / dist)
                ty_a = ry_c + dy * min(0.75, (dist - 14) / dist)
                draw_arrow(d, rx_c, ry_c, tx_a, ty_a)
            r = 7
            d.ellipse([rx_c - r - 2, ry_c - r - 2, rx_c + r + 2, ry_c + r + 2], fill=(15, 23, 42, 240))
            d.ellipse([rx_c - r, ry_c - r, rx_c + r, ry_c + r], fill=(34, 211, 238, 255))
        else:
            # Clip direction ray from border toward parcel center
            dx, dy = rx_c - pcx, ry_c - pcy
            dist = math.hypot(dx, dy)
            if dist > 1:
                ux, uy = dx / dist, dy / dist
                bx, by = pcx + ux * 185, pcy + uy * 185
                bx = max(18, min(CHIP_PX - 18, bx))
                by = max(40, min(CHIP_PX - 40, by))
                draw_arrow(d, bx, by, pcx + ux * 95, pcy + uy * 95)

    # Top-left info badge
    f_b = load_font(13, bold=True)
    badge = (
        f"{p['review_code']} | HDG {sight['road_heading']:03d}° · {sight['road_dist_m']:.0f} m"
        if sight is not None
        else f"{p['review_code']} | YOL >800 m"
    )
    tw = d.textlength(badge, font=f_b)
    d.rectangle([10, 10, 22 + tw, 34], fill=(15, 23, 42, 210), outline=(56, 189, 248, 220), width=1)
    d.text((16, 14), badge, fill=(241, 245, 249, 255), font=f_b)

    # Bottom-left 50 m scale bar
    mpp = 156543.03392 * math.cos(math.radians(lat)) / (2 ** ZOOM)
    bar_px = max(20, int(round(50.0 / mpp)))
    x0, y0 = 14, CHIP_PX - 22
    f_s = load_font(12, bold=True)
    d.rectangle([x0 - 4, y0 - 16, x0 + bar_px + 8, y0 + 10], fill=(15, 23, 42, 195))
    d.line([(x0, y0), (x0 + bar_px, y0)], fill=(255, 255, 255, 255), width=3)
    d.line([(x0, y0 - 4), (x0, y0 + 4)], fill=(255, 255, 255, 255), width=2)
    d.line([(x0 + bar_px, y0 - 4), (x0 + bar_px, y0 + 4)], fill=(255, 255, 255, 255), width=2)
    d.text((x0 + 2, y0 - 15), "50 m", fill=(255, 255, 255, 255), font=f_s)

    chip.save(out_path, format="JPEG", quality=90)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute OSM road sightlines and generate DEV map chips")
    ap.add_argument("--include-holdout", action="store_true", help="Also render holdout_locked/ chips (default: False)")
    args = ap.parse_args()

    gj = json.loads(NEUTRAL_GJ.read_text(encoding="utf-8"))
    feats = gj["features"]
    elems = fetch_or_load_roads()

    # Build Tier 1 (paved/rural != track) and Tier 2 (track) road indices in EPSG:32635
    t1_geoms, t1_types = [], []
    t2_geoms, t2_types = [], []
    for el in elems:
        if el.get("type") != "way":
            continue
        pts = el.get("geometry") or []
        if len(pts) < 2:
            continue
        hw = str((el.get("tags") or {}).get("highway") or "road")
        line = LineString([(pt["lon"], pt["lat"]) for pt in pts])
        line_utm = shp_transform(TO_UTM, line)
        if hw == "track":
            t2_geoms.append(line_utm)
            t2_types.append(hw)
        else:
            t1_geoms.append(line_utm)
            t1_types.append(hw)

    print(f"Indexed OSM roads: tier1(non-track)={len(t1_geoms):,}, tier2(track)={len(t2_geoms):,}", flush=True)
    tree1 = STRtree(t1_geoms) if t1_geoms else None
    tree2 = STRtree(t2_geoms) if t2_geoms else None

    def find_sightline(g_utm) -> dict | None:
        rep = g_utm.representative_point()
        for tree, geoms, types, max_d in (
            (tree1, t1_geoms, t1_types, 400.0),
            (tree2, t2_geoms, t2_types, 800.0),
        ):
            if tree is None:
                continue
            idx = int(tree.nearest(g_utm))
            rd = geoms[idx]
            pt_rd, _pt_pa = nearest_points(rd, g_utm)
            dist_m = float(pt_rd.distance(g_utm))
            if dist_m <= max_d:
                rlon, rlat = TO_WGS(pt_rd.x, pt_rd.y)
                hdg = compute_bearing_utm(pt_rd.x, pt_rd.y, rep.x, rep.y)
                return {
                    "road_lat": round(float(rlat), 6),
                    "road_lon": round(float(rlon), 6),
                    "road_heading": hdg,
                    "road_dist_m": round(dist_m, 1),
                    "road_type": types[idx],
                }
        return None

    sightlines: dict[str, dict] = {}
    for f in feats:
        code = f["properties"]["review_code"]
        g_utm = shp_transform(TO_UTM, shape(f["geometry"]))
        s = find_sightline(g_utm)
        if s is not None:
            sightlines[code] = s

    SIGHTLINES_OUT.write_text(json.dumps(sightlines, indent=2, ensure_ascii=False), encoding="utf-8")
    devs = [f for f in feats if f["properties"]["split"] == "dev"]
    tests = [f for f in feats if f["properties"]["split"] == "holdout_test"]
    dev_hits = sum(1 for f in devs if f["properties"]["review_code"] in sightlines)
    test_hits = sum(1 for f in tests if f["properties"]["review_code"] in sightlines)
    dev_t1 = sum(1 for f in devs if sightlines.get(f["properties"]["review_code"], {}).get("road_type", "track") != "track")
    print(f"[wrote] {SIGHTLINES_OUT} | DEV hit={dev_hits}/{len(devs)} (tier1={dev_t1}) | HOLDOUT hit={test_hits}/{len(tests)}", flush=True)

    # Render map chips for DEV (and optionally holdout_locked)
    targets = [("dev", devs)]
    if args.include_holdout:
        targets.append(("holdout_locked", tests))

    for folder_name, subset in targets:
        out_dir = MEDIA_ROOT / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)
        # Clean previous generated map chips in this folder so renamed headings don't duplicate
        for old in out_dir.glob("*_map.jpg"):
            old.unlink()

        def worker(f: dict) -> tuple[str, str, bool]:
            p = f["properties"]
            code = p["review_code"]
            s = sightlines.get(code)
            if s is not None:
                fname = f"{code}_{p['lat']:.5f}_{p['lon']:.5f}_hdg{s['road_heading']:03d}_map.jpg"
            else:
                fname = f"{code}_{p['lat']:.5f}_{p['lon']:.5f}_map.jpg"
            ok = generate_chip(f, s, out_dir / fname)
            return code, fname, ok

        map_files: dict[str, str] = {}
        ok_cnt = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(worker, f) for f in subset]
            for fut in as_completed(futs):
                code, fname, ok = fut.result()
                if ok:
                    map_files[code] = fname
                    ok_cnt += 1
        print(f"[chips] {folder_name}: {ok_cnt}/{len(subset)} saved in {out_dir}", flush=True)

        # Write manifest.csv
        manifest_path = out_dir / "manifest.csv"
        cols = [
            "review_code", "split", "mahalle", "area_ha", "lat", "lon",
            "road_lat", "road_lon", "road_heading", "road_dist_m", "road_type",
            "map_file", "mapillary_count", "mapillary_files",
            "street_view_url", "yandex_url", "mapillary_url",
        ]
        with open(manifest_path, "w", encoding="utf-8", newline="") as mf:
            w = csv.DictWriter(mf, fieldnames=cols)
            w.writeheader()
            for f in sorted(subset, key=lambda x: x["properties"]["review_code"]):
                p = f["properties"]
                code = p["review_code"]
                s = sightlines.get(code)
                if s is not None:
                    sv_url = f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={s['road_lat']},{s['road_lon']}&heading={s['road_heading']}&pitch=0&fov=80"
                    yx_url = f"https://yandex.com.tr/maps/?ll={s['road_lon']}%2C{s['road_lat']}&z=17&l=sat%2Csta"
                    mp_url = f"https://www.mapillary.com/app/?lat={s['road_lat']}&lng={s['road_lon']}&z=17"
                else:
                    sv_url = f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={p['lat']},{p['lon']}"
                    yx_url = f"https://yandex.com.tr/maps/?ll={p['lon']}%2C{p['lat']}&z=17&l=sat%2Csta"
                    mp_url = f"https://www.mapillary.com/app/?lat={p['lat']}&lng={p['lon']}&z=17"
                w.writerow({
                    "review_code": code,
                    "split": p["split"],
                    "mahalle": p["mahalle"],
                    "area_ha": p["area_ha"],
                    "lat": p["lat"],
                    "lon": p["lon"],
                    "road_lat": s["road_lat"] if s else "",
                    "road_lon": s["road_lon"] if s else "",
                    "road_heading": s["road_heading"] if s else "",
                    "road_dist_m": s["road_dist_m"] if s else "",
                    "road_type": s["road_type"] if s else "",
                    "map_file": map_files.get(code, ""),
                    "mapillary_count": 0,
                    "mapillary_files": "",
                    "street_view_url": sv_url,
                    "yandex_url": yx_url,
                    "mapillary_url": mp_url,
                })
        print(f"[wrote] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
