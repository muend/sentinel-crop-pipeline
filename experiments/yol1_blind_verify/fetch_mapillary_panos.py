"""Legal open-license street-level panorama collector (Mapillary v4 CC BY-SA 4.0 + Panoramax).

NEVER prints MAPILLARY_TOKEN or any .env secret value.
Saves location- and heading-tagged images into:
  verification_media/<split>/<CODE>_<lat>_<lon>_<YYYY-MM-DD>_hdg<deg>_<pano|photo>_<source>.jpg
and updates `outputs/mapillary_index.json` + `verification_media/<split>/manifest.csv`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
OUT_DIR = SCRIPT_DIR / "outputs"
NEUTRAL_GJ = OUT_DIR / "blind_queue_neutral.geojson"
SIGHTLINES_JSON = OUT_DIR / "road_sightlines.json"
INDEX_OUT = OUT_DIR / "mapillary_index.json"
MEDIA_ROOT = SCRIPT_DIR / "verification_media"

MAPILLARY_API = "https://graph.mapillary.com/images"
PANORAMAX_API = "https://api.panoramax.xyz/api/search"


def load_env_values(env_path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_path.exists():
        return vals
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def get_mapillary_token() -> str:
    env = load_env_values(REPO_ROOT / ".env")
    return os.environ.get("MAPILLARY_TOKEN") or env.get("MAPILLARY_TOKEN", "")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def angular_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def print_mapillary_setup_guide() -> None:
    print(
        "\n[Mapillary Token Gerekli — Ücretsiz, Kredi Kartı Yok, CC BY-SA 4.0]\n"
        "3 adımlı kurulum (~2 dakika):\n"
        "  1. https://www.mapillary.com/dashboard/developers adresine girip ücretsiz hesap açın.\n"
        "  2. 'Register Application' -> Uygulama adı yazın (örn. urla-crop-research),\n"
        "     'Client Token' (MLY|... ile başlayan değer) bilgisini kopyalayın.\n"
        "  3. c:\\Projeler\\sentinel-crop-pipeline\\.env dosyasına şu satırı ekleyin (paylaşmayın/commit etmeyin):\n"
        "     MAPILLARY_TOKEN=MLY|buraya_tokeniniz\n"
        "  4. Ardından tekrar çalıştırın:\n"
        "     uv run --isolated --no-project python c:\\Projeler\\sentinel-crop-pipeline\\experiments\\yol1_blind_verify\\fetch_mapillary_panos.py --mode fetch\n"
        "  5. HTML'yi yenileyin:\n"
        "     uv run --isolated --no-project python c:\\Projeler\\sentinel-crop-pipeline\\experiments\\yol1_blind_verify\\build_workbench_html.py\n"
    )


def print_status(split: str) -> None:
    tok = get_mapillary_token()
    folder = MEDIA_ROOT / ("dev" if split == "dev" else "holdout_locked")
    map_cnt = len(list(folder.glob("*_map.jpg"))) if folder.exists() else 0
    pano_cnt = (
        len(list(folder.glob("*_mapillary.jpg"))) + len(list(folder.glob("*_panoramax.jpg")))
        if folder.exists()
        else 0
    )
    print(f"=== Sokak Seviyesi Panorama Durumu (split={split}) ===")
    print(f"  MAPILLARY_TOKEN ayarlı mı: {'EVET (len=' + str(len(tok)) + ')' if tok else 'HAYIR'}")
    print(f"  Klasör: {folder}")
    print(f"  Harita çipleri (*_map.jpg): {map_cnt}")
    print(f"  İndirilmiş sokak fotoğrafları: {pano_cnt}")
    if not tok:
        print_mapillary_setup_guide()


def fetch_panoramax_hits(subset: list[dict], out_dir: Path, radius_m: float, max_per_parcel: int, max_angle_diff: float) -> dict[str, list[dict]]:
    """Pre-fetch zero-auth Panoramax items over Urla bbox and match locally."""
    hits_by_code: dict[str, list[dict]] = {}
    try:
        url = f"{PANORAMAX_API}?bbox=26.44,38.10,26.90,38.48&limit=200"
        req = urllib.request.Request(url, headers={"User-Agent": "urla-crop-research/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            feats = json.loads(r.read().decode("utf-8")).get("features", [])
        print(f"[Panoramax] Urla genelinde {len(feats)} açık fotoğraf bulundu.", flush=True)
    except Exception as exc:
        print(f"[Panoramax] Erişim hatası (atlanıyor): {exc}", flush=True)
        return hits_by_code

    for f in subset:
        p = f["properties"]
        code = p["review_code"]
        plat, plon = float(p["lat"]), float(p["lon"])
        cands = []
        for pf in feats:
            coords = (pf.get("geometry") or {}).get("coordinates") or []
            if len(coords) < 2:
                continue
            ilon, ilat = float(coords[0]), float(coords[1])
            d = haversine_m(ilat, ilon, plat, plon)
            if d > radius_m:
                continue
            props = pf.get("properties") or {}
            hdg = props.get("view:azimuth")
            is_pano = props.get("pers:interior_orientation", {}).get("field_of_view", 0) >= 300
            to_parcel = bearing_deg(ilat, ilon, plat, plon)
            if (not is_pano) and hdg is not None and angular_diff(float(hdg), to_parcel) > max_angle_diff:
                continue
            assets = pf.get("assets") or {}
            img_url = (assets.get("sd") or assets.get("hd") or {}).get("href")
            if not img_url:
                continue
            dt_raw = str(props.get("datetime") or "")[:10] or "unknown"
            cands.append((d, dt_raw, ilat, ilon, int(round(float(hdg))) % 360 if hdg is not None else int(round(to_parcel)) % 360, bool(is_pano), img_url, pf.get("id", "")))
        cands.sort(key=lambda x: x[0])
        for d, dt_raw, ilat, ilon, hdg_i, is_pano, img_url, pid in cands[:max_per_parcel]:
            kind = "pano" if is_pano else "photo"
            fname = f"{code}_{plat:.5f}_{plon:.5f}_{dt_raw}_hdg{hdg_i:03d}_{kind}_panoramax.jpg"
            dst = out_dir / fname
            if not dst.exists():
                try:
                    req = urllib.request.Request(img_url, headers={"User-Agent": "urla-crop-research/1.0"})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        dst.write_bytes(r.read())
                except Exception:
                    continue
            hits_by_code.setdefault(code, []).append({
                "source": "panoramax",
                "license": "CC BY-SA 4.0 / Etalab",
                "file": fname,
                "captured_at": dt_raw,
                "heading": hdg_i,
                "dist_m": round(d, 1),
                "is_pano": is_pano,
                "viewer_url": f"https://api.panoramax.xyz/#focus=pic&pic={pid}",
            })
    return hits_by_code


def query_mapillary_bbox(token: str, min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> tuple[list[dict], bool]:
    params = urllib.parse.urlencode({
        "access_token": token,
        "fields": "id,captured_at,compass_angle,computed_compass_angle,geometry,computed_geometry,is_pano,thumb_1024_url,thumb_2048_url",
        "bbox": f"{min_lon:.6f},{min_lat:.6f},{max_lon:.6f},{max_lat:.6f}",
        "limit": 50,
    })
    req = urllib.request.Request(f"{MAPILLARY_API}?{params}", headers={"User-Agent": "urla-crop-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8")).get("data", []), True
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        if exc.code in (401, 403) or "Invalid OAuth" in body:
            print(f"[Mapillary] Token geçersiz/reddedildi (HTTP {exc.code}).", flush=True)
            return [], False
        print(f"[Mapillary] HTTP {exc.code}: {body}", flush=True)
        return [], True
    except Exception as exc:
        print(f"[Mapillary] Ağ hatası: {exc}", flush=True)
        return [], True


def update_manifest(out_dir: Path, index_data: dict[str, list[dict]]) -> None:
    mp = out_dir / "manifest.csv"
    if not mp.exists():
        return
    with open(mp, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        cols = list(rows[0].keys()) if rows else []
    if not rows:
        return
    for r in rows:
        items = index_data.get(r["review_code"], [])
        r["mapillary_count"] = str(len(items))
        r["mapillary_files"] = ";".join(x["file"] for x in items)
    with open(mp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"[updated] {mp}", flush=True)


def run_fetch(split: str, radius_m: float, max_per_parcel: int, max_angle_diff: float) -> int:
    gj = json.loads(NEUTRAL_GJ.read_text(encoding="utf-8"))
    sightlines = json.loads(SIGHTLINES_JSON.read_text(encoding="utf-8")) if SIGHTLINES_JSON.exists() else {}
    subset = [f for f in gj["features"] if f["properties"]["split"] == split]
    out_dir = MEDIA_ROOT / ("dev" if split == "dev" else "holdout_locked")
    out_dir.mkdir(parents=True, exist_ok=True)

    index_data: dict[str, list[dict]] = json.loads(INDEX_OUT.read_text(encoding="utf-8")) if INDEX_OUT.exists() else {}
    # Always run zero-auth Panoramax check first
    pm_hits = fetch_panoramax_hits(subset, out_dir, radius_m, max_per_parcel, max_angle_diff)
    pm_total = sum(len(v) for v in pm_hits.values())
    print(f"[Panoramax] {split} eşleşen ve indirilen fotoğraf: {pm_total}", flush=True)
    for k, v in pm_hits.items():
        existing_files = {x["file"] for x in index_data.get(k, [])}
        index_data.setdefault(k, []).extend([x for x in v if x["file"] not in existing_files])

    tok = get_mapillary_token()
    if not tok:
        if pm_total > 0:
            INDEX_OUT.write_text(json.dumps(index_data, indent=2, ensure_ascii=False), encoding="utf-8")
            update_manifest(out_dir, index_data)
        print_mapillary_setup_guide()
        return 2

    # Probe token once on first parcel
    dl_total = 0
    parcels_with_hits = 0
    dlat = radius_m / 111320.0
    for i, f in enumerate(subset):
        p = f["properties"]
        code = p["review_code"]
        plat, plon = float(p["lat"]), float(p["lon"])
        s = sightlines.get(code)
        pts_lat = [plat]
        pts_lon = [plon]
        if s:
            pts_lat.append(float(s["road_lat"]))
            pts_lon.append(float(s["road_lon"]))
        min_lat_q = min(pts_lat) - dlat
        max_lat_q = max(pts_lat) + dlat
        ref_lat = sum(pts_lat) / len(pts_lat)
        dlon = radius_m / (111320.0 * max(math.cos(math.radians(ref_lat)), 0.1))
        min_lon_q = min(pts_lon) - dlon
        max_lon_q = max(pts_lon) + dlon
        data, tok_ok = query_mapillary_bbox(tok, min_lon_q, min_lat_q, max_lon_q, max_lat_q)
        if not tok_ok:
            print_mapillary_setup_guide()
            return 2

        cands = []
        for item in data:
            geom = item.get("computed_geometry") or item.get("geometry") or {}
            coords = geom.get("coordinates") or []
            if len(coords) < 2:
                continue
            ilon, ilat = float(coords[0]), float(coords[1])
            dist = haversine_m(ilat, ilon, plat, plon)
            is_pano = bool(item.get("is_pano"))
            raw_hdg = item.get("computed_compass_angle")
            if raw_hdg is None:
                raw_hdg = item.get("compass_angle")
            to_parcel = bearing_deg(ilat, ilon, plat, plon)
            if (not is_pano) and raw_hdg is not None and angular_diff(float(raw_hdg), to_parcel) > max_angle_diff:
                continue
            img_url = item.get("thumb_1024_url") or item.get("thumb_2048_url")
            if not img_url:
                continue
            cap_ms = item.get("captured_at")
            if isinstance(cap_ms, (int, float)):
                dt_str = datetime.fromtimestamp(cap_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            else:
                dt_str = "unknown"
            hdg_i = int(round(float(raw_hdg))) % 360 if raw_hdg is not None else int(round(to_parcel)) % 360
            cands.append((1 if is_pano else 0, -dist, dt_str, dist, ilat, ilon, hdg_i, is_pano, img_url, str(item["id"])))

        cands.sort(reverse=True)
        picked = []
        existing_map = {x["file"]: x for x in index_data.get(code, [])}
        for _ip, _nd, dt_str, dist, _ilat, _ilon, hdg_i, is_pano, img_url, iid in cands[:max_per_parcel]:
            kind = "pano" if is_pano else "photo"
            fname = f"{code}_{plat:.5f}_{plon:.5f}_{dt_str}_hdg{hdg_i:03d}_{kind}_mapillary.jpg"
            dst = out_dir / fname
            if not dst.exists():
                try:
                    req = urllib.request.Request(img_url, headers={"User-Agent": "urla-crop-research/1.0"})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        dst.write_bytes(r.read())
                    dl_total += 1
                except Exception:
                    continue
            picked.append({
                "source": "mapillary",
                "license": "CC BY-SA 4.0",
                "file": fname,
                "captured_at": dt_str,
                "heading": hdg_i,
                "dist_m": round(dist, 1),
                "is_pano": is_pano,
                "viewer_url": f"https://www.mapillary.com/app/?pKey={iid}&focus=photo",
            })
        if picked:
            parcels_with_hits += 1
            for it in picked:
                existing_map[it["file"]] = it
            index_data[code] = list(existing_map.values())
        if (i + 1) % 15 == 0 or i + 1 == len(subset):
            print(f"  [{i+1}/{len(subset)}] Mapillary işlenen... (kapsanan parsel={parcels_with_hits}, yeni görsel={dl_total})", flush=True)

    INDEX_OUT.write_text(json.dumps(index_data, indent=2, ensure_ascii=False), encoding="utf-8")
    update_manifest(out_dir, index_data)
    print(f"[done] Mapillary {split}: kapsanan={parcels_with_hits}/{len(subset)} parsel, yeni indirilen={dl_total} görsel.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch CC BY-SA street-level panos (Mapillary v4 + Panoramax)")
    ap.add_argument("--mode", choices=["status", "fetch"], default="status")
    ap.add_argument("--split", choices=["dev", "holdout_test"], default="dev")
    ap.add_argument("--radius-m", type=float, default=180.0)
    ap.add_argument("--max-per-parcel", type=int, default=3)
    ap.add_argument("--max-angle-diff", type=float, default=65.0)
    args = ap.parse_args()

    if args.mode == "status":
        print_status(args.split)
        return 0
    return run_fetch(args.split, args.radius_m, args.max_per_parcel, args.max_angle_diff)


if __name__ == "__main__":
    sys.exit(main())
