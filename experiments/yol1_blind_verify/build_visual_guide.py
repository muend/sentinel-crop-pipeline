# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pandas",
#     "pillow",
#     "pyproj",
#     "rasterio",
#     "shapely",
# ]
# ///
"""Build a 100% real-imagery, zero-Urla-leakage visual labeling guide (HTML + PNG cheat sheet).

Uses ONLY official EU LPIS / SIGPAC 2025 ground-truth parcels from Mediterranean Spain (ES01-ES20)
and Bulgaria (BG, for greenhouses) stored in G:/Drive'im/sentinel-crop-pipeline/datasets/pilot_2025/,
paired with the exact same VHR basemap shown in blind_workbench.html (Esri World Imagery, z=18).

Two-stage workflow:
  Stage 1: --stage candidates   (downloads candidate chips + renders 3 contact sheets for visual audit)
  Stage 2: --stage build --picks <picks.json>  (embeds curated chips into self-contained HTML + PNG)
"""
from __future__ import annotations

import argparse
import base64
import html as html_lib
import io
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import Affine
from scipy.ndimage import binary_erosion
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import transform as shp_transform, unary_union

SCRIPT_DIR = Path(__file__).resolve().parent
DRIVE_PILOT = Path(r"G:\Drive'ım\sentinel-crop-pipeline\datasets\pilot_2025")
ASSETS_DIR = SCRIPT_DIR / "guide_assets"
CHIPS_DIR = ASSETS_DIR / "chips"
SHEETS_DIR = ASSETS_DIR / "contact_sheets"
META_JSON = ASSETS_DIR / "candidates_meta.json"
HTML_OUT = SCRIPT_DIR / "visual_labeling_guide.html"
CHEAT_OUT = SCRIPT_DIR / "visual_cheat_sheet.png"

ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ZOOM = 18
CHIP_PX = 384  # ~180 m x 180 m at z=18 in Mediterranean latitudes

CATEGORY_SPECS = [
    ("olive", "OLV", 10, "ES"),
    ("citrus", "CIT", 6, "ES"),
    ("almond", "ALM", 6, "ES"),
    ("deciduous_orchard", "DEC", 6, "ES"),
    ("vineyard", "VIN", 8, "ES"),
    ("artichoke", "ART", 6, "ES"),
    ("cereal", "CER", 6, "ES"),
    ("summer_veg", "VEG", 6, "ES"),
    ("fallow", "FAL", 4, "ES"),
    ("greenhouse", "GRH", 6, "BG"),
    ("forest", "FOR", 8, "ES"),
    ("maquis", "MAQ", 8, "ES"),
]

# Turkish labels & workbench instructions per category
CAT_META_TR = {
    "olive": {
        "title": "Zeytinlik",
        "section": "sec-olive",
        "workbench_class": "zeytinlik_meyvelik",
        "crop_detail": "zeytin",
        "badge_color": "#84cc16",
        "cues": [
            "Düzenli sıra/ızgara düzeni ve ağaçlar arası belirgin boşluk (tipik 6–10 m).",
            "Gümüşî-gri-yeşil, mat, yumuşak/yuvarlak taç dokusu (koyu parlak yeşil değil).",
            "Ağaç altı çoğu zaman temiz, sürülmüş veya kuru otlu açık toprak; dairesel gölgeler seçilir.",
            "Kışın yaprak dökmez (yaz/kış NDVI her ikisi de orta-yüksek kalır).",
        ],
    },
    "citrus": {
        "title": "Narenciye (Mandalina / Portakal / Limon)",
        "section": "sec-orchard",
        "workbench_class": "zeytinlik_meyvelik",
        "crop_detail": "narenciye (mandalina/portakal/limon)",
        "badge_color": "#f97316",
        "cues": [
            "Zeytine göre çok daha koyu, parlak ve doygun yeşil taçlar.",
            "Ağaç araları dar (sık dikim, genellikle 4–6 m); sıralar şerit veya tam dolguya yakın görünür.",
            "Yaz ve kış NDVI çok yüksektir (sık sulama + yoğun herdemyeşil yaprak).",
        ],
    },
    "almond": {
        "title": "Bademlik",
        "section": "sec-orchard",
        "workbench_class": "zeytinlik_meyvelik",
        "crop_detail": "badem",
        "badge_color": "#eab308",
        "cues": [
            "Düzenli ızgara vardır ama taçlar zeytine göre daha küçük, seyrek ve ince/açık yeşildir.",
            "Toprak oranı çok yüksektir; kuru/kıraç yamaçlarda nokta nokta dizilmiş ince ağaçlar görülür.",
            "Kışın yaprak döktüğü için kış görüntülerinde dallar çıplak görünür (düşük kış NDVI).",
        ],
    },
    "deciduous_orchard": {
        "title": "Yaprak Döken Meyvelik (Şeftali / Kayısı)",
        "section": "sec-orchard",
        "workbench_class": "zeytinlik_meyvelik",
        "crop_detail": "meyve_bahcesi (seftali/kayisi)",
        "badge_color": "#fb7185",
        "cues": [
            "Sık ve cetvel gibi düzgün sıra/kare düzeni; canlı çimen/orta yeşil yaprak örtüsü.",
            "Sıra araları genellikle otlu şerit veya düzenli sürülmüş çizgiler halindedir.",
            "Kışın yaprak döker — çok yıllıklı görüntülerde kış NDVI belirgin düşer.",
        ],
    },
    "forest": {
        "title": "Orman (Çam / Doğal Ağaçlık)",
        "section": "sec-natural",
        "workbench_class": "tarim_disi",
        "crop_detail": "orman",
        "badge_color": "#15803d",
        "cues": [
            "Düzensiz, rastgele ağaç dağılımı — sıra veya ızgara KESİNLİKLE yoktur.",
            "Sivri/koni biçimli veya iç içe geçmiş kapalı kanopi; koyu zümrüt/kahve-yeşil ton.",
            "Arazi sürülmemiş, doğal kaya/eğim/dere çizgileri kesintisiz uzanır.",
        ],
    },
    "maquis": {
        "title": "Maki / Çalılık",
        "section": "sec-natural",
        "workbench_class": "tarim_disi",
        "crop_detail": "maki_calilik",
        "badge_color": "#65a30d",
        "cues": [
            "Farklı boyutlarda düzensiz çalı kümeleri ve çıplak kaya/toprak benekleri.",
            "Parsel sınırı, dikim sırası ve sürüm izi yoktur; doğal dokulu mozaik görünür.",
            "Urla'nın düşük eğimli yamaçlarında zeytinle en çok karışan doğal sınıftır.",
        ],
    },
    "vineyard": {
        "title": "Bağ (Üzüm)",
        "section": "sec-vine",
        "workbench_class": "bag",
        "crop_detail": "uzum",
        "badge_color": "#a855f7",
        "cues": [
            "Yuvarlak ağaç taçları yerine ince, sık ve paralel şeritler/çizgiler (omca sıraları).",
            "Sıra aralığı dar (genelde 1,5–3 m); yüksek yakınlaştırmada barkod gibi çizgili görünür.",
            "Kışın budanmış ince çizgiler / çıplak toprak; yazın ince yeşil şeritler.",
        ],
    },
    "artichoke": {
        "title": "Enginar (Urla Özel Kontrol)",
        "section": "sec-annual",
        "workbench_class": "yillik_tarla_sebze",
        "crop_detail": "enginar",
        "badge_color": "#14b8a6",
        "cues": [
            "Ağaç gölgesi yoktur; alçak boylu, sıraya dikilmiş iri rozet/şerit doku.",
            "Gri-yeşil/mavi-yeşil mat ton ve geniş paralel sürüm aralıkları seçilir.",
            "Ege'de kış-ilkbahar aktiftir; ağaç boyutu/gölgesi olmamasıyla genç zeytinden ayrılır.",
        ],
    },
    "cereal": {
        "title": "Tahıl (Buğday / Arpa)",
        "section": "sec-annual",
        "workbench_class": "yillik_tarla_sebze",
        "crop_detail": "tahil (bugday/arpa)",
        "badge_color": "#d97706",
        "cues": [
            "Pürüzsüz, kadife/halı gibi homojen yüzey; ağaç, çalı veya taç dokusu yoktur.",
            "İnce biçerdöver/traktör izleri veya paralel şerit gölgelenmesi görülebilir.",
            "Hasat sonrası yazın tamamen saman sarısı / açık kahverengi düz parseldir.",
        ],
    },
    "summer_veg": {
        "title": "Yazlık Sebze (Domates / Biber / Kavun / Karpuz)",
        "section": "sec-annual",
        "workbench_class": "yillik_tarla_sebze",
        "crop_detail": "sebze (domates/biber/kavun)",
        "badge_color": "#06b6d4",
        "cues": [
            "İnce karık/damla sulama çizgileri ve yer yer plastik malç/açık toprak kontrastı.",
            "Ağaç tacı veya belirgin dairesel gölge yoktur; doku yerden alçak ve düzenlidir.",
            "Parseller genellikle küçük-orta ölçekli dikdörtgen bölünmüştür.",
        ],
    },
    "fallow": {
        "title": "Nadas / Sürülmüş Boş Tarla",
        "section": "sec-annual",
        "workbench_class": "yillik_tarla_sebze",
        "crop_detail": "nadas",
        "badge_color": "#a8a29e",
        "cues": [
            "Açık toprak, bej/kahverengi düz yüzey ve net sürüm izleri.",
            "Dikili ağaç/omca sırası yoktur; tarihçe kontrolünde başka yıl ekili olabilir.",
        ],
    },
    "greenhouse": {
        "title": "Sera",
        "section": "sec-greenhouse",
        "workbench_class": "sera",
        "crop_detail": "sera",
        "badge_color": "#38bdf8",
        "cues": [
            "Çok parlak beyaz, yarı saydam gri veya mavi-beyaz uzun tünel/blok yapılar.",
            "Keskin geometrik kenarlar, çok sıralı tekrar eden çatılar ve yanlarında servis yolları.",
        ],
    },
}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def lonlat_to_world_px(lon: float, lat: float, z: int = ZOOM) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n * 256.0
    lat_rad = math.radians(max(min(lat, 85.0511), -85.0511))
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * 256.0
    return x, y


def fetch_tile(z: int, x: int, y: int, cache: dict) -> Image.Image | None:
    key = (z, x, y)
    if key in cache:
        return cache[key]
    url = ESRI_URL.format(z=z, x=x, y=y)
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "urla-crop-visual-guide/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = r.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            cache[key] = img
            return img
        except Exception:
            if attempt == 0:
                time.sleep(0.3)
    return None


def stitch_esri_chip(lon: float, lat: float, poly_wgs: dict, out_raw: Path, out_boxed: Path) -> bool:
    cx, cy = lonlat_to_world_px(lon, lat, ZOOM)
    half = CHIP_PX // 2
    px0, py0 = int(round(cx - half)), int(round(cy - half))
    px1, py1 = px0 + CHIP_PX, py0 + CHIP_PX
    tx0, tx1 = px0 // 256, (px1 - 1) // 256
    ty0, ty1 = py0 // 256, (py1 - 1) // 256

    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (40, 40, 40))
    ok_tiles = 0
    total_tiles = 0
    tile_cache: dict = {}
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            total_tiles += 1
            im = fetch_tile(ZOOM, tx, ty, tile_cache)
            if im is not None:
                canvas.paste(im, ((tx - tx0) * 256, (ty - ty0) * 256))
                ok_tiles += 1
    if ok_tiles < total_tiles:
        return False

    off_x, off_y = px0 - tx0 * 256, py0 - ty0 * 256
    chip = canvas.crop((off_x, off_y, off_x + CHIP_PX, off_y + CHIP_PX))
    arr = np.asarray(chip, dtype=np.float32)
    if float(arr.std()) < 12.0:
        return False

    mpp = 156543.03392 * math.cos(math.radians(lat)) / (2 ** ZOOM)
    bar_px = max(20, int(round(50.0 / mpp)))
    font_s = load_font(12, bold=True)

    def add_scale_bar(im: Image.Image) -> Image.Image:
        out = im.copy()
        d = ImageDraw.Draw(out, "RGBA")
        x0, y0 = 14, CHIP_PX - 22
        d.rectangle([x0 - 4, y0 - 16, x0 + bar_px + 6, y0 + 10], fill=(15, 23, 42, 185))
        d.line([(x0, y0), (x0 + bar_px, y0)], fill=(255, 255, 255, 255), width=3)
        d.line([(x0, y0 - 4), (x0, y0 + 4)], fill=(255, 255, 255, 255), width=2)
        d.line([(x0 + bar_px, y0 - 4), (x0 + bar_px, y0 + 4)], fill=(255, 255, 255, 255), width=2)
        d.text((x0 + 2, y0 - 15), "50 m", fill=(255, 255, 255, 255), font=font_s)
        return out

    raw_img = add_scale_bar(chip)
    raw_img.save(out_raw, format="JPEG", quality=90)

    # Boxed image with exact LPIS/SIGPAC polygon outline
    boxed = chip.copy()
    d = ImageDraw.Draw(boxed, "RGBA")
    geom = shape(poly_wgs)
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for pg in polys:
        pts = [
            (lonlat_to_world_px(lo, la, ZOOM)[0] - px0, lonlat_to_world_px(lo, la, ZOOM)[1] - py0)
            for lo, la in pg.exterior.coords
        ]
        if len(pts) >= 3:
            d.polygon(pts, fill=(250, 204, 21, 22))
            d.line(pts, fill=(15, 23, 42, 220), width=5)
            d.line(pts, fill=(250, 204, 21, 255), width=3)
    boxed = add_scale_bar(boxed)
    boxed.save(out_boxed, format="JPEG", quality=90)
    return True


def compute_seasonal_ndvi(t1: dict) -> tuple[np.ndarray, np.ndarray]:
    bands = [str(b) for b in t1["bands"]]
    i_r = bands.index("B04")
    i_n = bands.index("B08")
    med = t1["med"].astype(np.float32)
    have = t1["have"].astype(bool)
    doy = t1["doy"].astype(np.int16)
    ndvi = (med[..., i_n] - med[..., i_r]) / np.maximum(med[..., i_n] + med[..., i_r], 1e-6)
    n = len(ndvi)
    sum_ndvi = np.full(n, np.nan, dtype=np.float32)
    win_ndvi = np.full(n, np.nan, dtype=np.float32)
    m_sum = have & (doy >= 150) & (doy <= 240)
    m_win = have & (doy >= 1) & (doy <= 90)
    for i in range(n):
        if m_sum[i].any():
            sum_ndvi[i] = float(np.median(ndvi[i, m_sum[i]]))
        if m_win[i].any():
            win_ndvi[i] = float(np.median(ndvi[i, m_win[i]]))
    return sum_ndvi, win_ndvi


def polygon_from_mask(mask: np.ndarray, tr: Affine, epsg: int) -> tuple[object, dict, float, float] | None:
    parts = [shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=tr) if v == 1]
    if not parts:
        return None
    g_utm = unary_union(parts).buffer(0)
    if g_utm.is_empty:
        return None
    to_wgs = Transformer.from_crs(epsg, 4326, always_xy=True).transform
    g_wgs = shp_transform(to_wgs, g_utm)
    rp = g_utm.representative_point()
    lon, lat = to_wgs(rp.x, rp.y)
    return g_utm, mapping(g_wgs), float(lon), float(lat)


def render_contact_sheet(items: list[dict], title: str, out_path: Path, cols: int = 5) -> None:
    if not items:
        return
    tw, th = 260, 260
    pad = 12
    lbl_h = 46
    hdr_h = 44
    rows = math.ceil(len(items) / cols)
    W = pad + cols * (tw + pad)
    H = hdr_h + pad + rows * (th + lbl_h + pad)
    canvas = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    f_hdr = load_font(20, bold=True)
    f_lbl = load_font(12, bold=True)
    f_sub = load_font(11, bold=False)

    draw.text((pad, 10), title, fill=(241, 245, 249), font=f_hdr)
    for idx, it in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = hdr_h + pad + r * (th + lbl_h + pad)
        im = Image.open(it["boxed_path"]).resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y))
        draw.rectangle([x, y + th, x + tw, y + th + lbl_h], fill=(30, 41, 59))
        s_nd = f"{it['summer_ndvi']:.2f}" if it["summer_ndvi"] is not None else "n/a"
        w_nd = f"{it['winter_ndvi']:.2f}" if it["winter_ndvi"] is not None else "n/a"
        draw.text((x + 6, y + th + 4), f"{it['code']}  |  {it['crop']} ({it['window']})", fill=(250, 204, 21), font=f_lbl)
        draw.text((x + 6, y + th + 23), f"S:{s_nd}  W:{w_nd}  {it['area_ha']:.2f} ha", fill=(203, 213, 225), font=f_sub)
    canvas.save(out_path, format="PNG")
    print(f"[sheet] {out_path.name} ({len(items)} chips, {W}x{H})")


def run_candidates() -> None:
    CHIPS_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading BG/ES LPIS 2025 masks & seasonal NDVI...", flush=True)
    wgeo = json.loads((DRIVE_PILOT / "pilot_windows.geojson").read_text(encoding="utf-8"))
    win_meta = {f["properties"]["window_id"]: f["properties"] for f in wgeo["features"]}
    m1 = np.load(DRIVE_PILOT / "unet_masks_v1.npz", allow_pickle=False)
    m2 = np.load(DRIVE_PILOT / "unet_masks_v2.npz", allow_pickle=False)
    t1 = np.load(DRIVE_PILOT / "table_v1" / "parcel_series.npz", allow_pickle=False)

    windows = [str(w) for w in m1["windows"]]
    win_to_i = {w: i for i, w in enumerate(windows)}
    sum_ndvi, win_ndvi = compute_seasonal_ndvi(t1)

    df = pd.DataFrame({
        "p_idx": np.arange(len(t1["sample_id"])),
        "sample_id": [str(x) for x in t1["sample_id"]],
        "window": [str(x) for x in t1["window"]],
        "crop": [str(x) for x in t1["crop"]],
        "group": [str(x) for x in t1["group"]],
        "interior_px": t1["interior_px"].astype(int),
        "summer_ndvi": sum_ndvi,
        "winter_ndvi": win_ndvi,
    })
    df["country"] = df["window"].str[:2]

    def pick_diverse_rows(sub: pd.DataFrame, k: int, prefer_wins: list[str] | None = None) -> list[pd.Series]:
        sub = sub.copy()
        if sub.empty:
            return []
        picked: list[pd.Series] = []
        used_idx = set()
        # First pass: 1 best per preferred window
        if prefer_wins:
            for pw in prefer_wins:
                wsub = sub[(sub["window"] == pw) & (~sub["p_idx"].isin(used_idx))]
                if not wsub.empty:
                    row = wsub.iloc[0]
                    picked.append(row)
                    used_idx.add(int(row["p_idx"]))
                    if len(picked) >= k:
                        return picked
        # Second pass: round-robin across remaining windows
        by_w = {w: grp for w, grp in sub.groupby("window", sort=True)}
        win_keys = sorted(by_w.keys())
        round_i = 0
        while len(picked) < k and round_i < 20:
            added = False
            for wk in win_keys:
                wgrp = by_w[wk]
                cand = wgrp[~wgrp["p_idx"].isin(used_idx)]
                if not cand.empty:
                    row = cand.iloc[0]
                    picked.append(row)
                    used_idx.add(int(row["p_idx"]))
                    added = True
                    if len(picked) >= k:
                        break
            if not added:
                break
            round_i += 1
        return picked

    tasks: list[dict] = []

    def add_parcel_tasks(cat: str, prefix: str, sub: pd.DataFrame, n_need: int, prefer_wins: list[str] | None = None) -> None:
        # Over-sample slightly (up to +50%) to tolerate large-span or low-variance tiles
        rows = pick_diverse_rows(sub, int(math.ceil(n_need * 1.8)), prefer_wins=prefer_wins)
        cnt = 0
        for row in rows:
            wi = win_to_i[row["window"]]
            meta = win_meta[row["window"]]
            epsg = int(meta["epsg"])
            minx, miny, maxx, maxy = [float(v) for v in meta["bbox_utm"]]
            tr = Affine(10.0, 0.0, minx, 0.0, -10.0, maxy)
            mask = m1["index"][wi] == int(row["p_idx"])
            rr, cc = np.nonzero(mask)
            if len(rr) < 20:
                continue
            span_m = max((rr.max() - rr.min()) * 10.0, (cc.max() - cc.min()) * 10.0)
            if span_m > 280.0:
                continue
            poly_res = polygon_from_mask(mask, tr, epsg)
            if poly_res is None:
                continue
            g_utm, g_wgs, lon, lat = poly_res
            cnt += 1
            tasks.append({
                "code": f"{prefix}_{cnt:02d}",
                "category": cat,
                "source_id": row["sample_id"],
                "window": row["window"],
                "country": row["country"],
                "crop": row["crop"],
                "group": row["group"],
                "area_ha": round(float(g_utm.area) / 10000.0, 2),
                "summer_ndvi": round(float(row["summer_ndvi"]), 3) if np.isfinite(row["summer_ndvi"]) else None,
                "winter_ndvi": round(float(row["winter_ndvi"]), 3) if np.isfinite(row["winter_ndvi"]) else None,
                "lon": round(lon, 6),
                "lat": round(lat, 6),
                "poly_wgs": g_wgs,
                "n_target": n_need,
            })
            if cnt >= int(math.ceil(n_need * 1.4)):
                break

    es = df[df["country"] == "ES"]
    bg = df[df["country"] == "BG"]

    # Sort each pool to prefer unmistakable, well-vegetated, compact parcels
    olive_pool = es[(es["crop"] == "olive") & (es["interior_px"] >= 40) & (es["summer_ndvi"] >= 0.25) & (es["winter_ndvi"] >= 0.28)].copy()
    olive_pool = olive_pool.sort_values(["summer_ndvi", "interior_px"], ascending=[False, True])
    add_parcel_tasks("olive", "OLV", olive_pool, 10, prefer_wins=["ES02", "ES04", "ES06", "ES09", "ES12", "ES14", "ES16"])

    citrus_pool = es[(es["crop"].isin(["mandarin", "orange", "lemon"])) & (es["interior_px"] >= 40) & (es["summer_ndvi"] >= 0.45) & (es["winter_ndvi"] >= 0.50)].copy()
    citrus_pool = citrus_pool.sort_values("summer_ndvi", ascending=False)
    add_parcel_tasks("citrus", "CIT", citrus_pool, 6)

    almond_pool = es[(es["crop"] == "almond") & (es["interior_px"] >= 40) & (es["summer_ndvi"] >= 0.22)].copy()
    almond_pool = almond_pool.sort_values("summer_ndvi", ascending=False)
    add_parcel_tasks("almond", "ALM", almond_pool, 6)

    dec_pool = es[(es["crop"].isin(["peach_nectarine", "apricot"])) & (es["interior_px"] >= 40) & (es["summer_ndvi"] >= 0.40) & (es["winter_ndvi"] < 0.35)].copy()
    dec_pool = dec_pool.sort_values("summer_ndvi", ascending=False)
    add_parcel_tasks("deciduous_orchard", "DEC", dec_pool, 6)

    vin_pool = es[(es["crop"] == "vineyard") & (es["interior_px"] >= 40) & (es["summer_ndvi"] >= 0.28)].copy()
    vin_pool = vin_pool.sort_values("summer_ndvi", ascending=False)
    add_parcel_tasks("vineyard", "VIN", vin_pool, 8)

    art_pool = es[(es["crop"] == "artichoke") & (es["interior_px"] >= 40)].copy()
    art_pool = art_pool.sort_values("summer_ndvi", ascending=False)
    add_parcel_tasks("artichoke", "ART", art_pool, 6)

    cer_pool = es[(es["crop"].isin(["wheat_unspecified", "barley_unspecified"])) & (es["interior_px"] >= 45)].copy()
    cer_pool = cer_pool.sort_values("winter_ndvi", ascending=False)
    add_parcel_tasks("cereal", "CER", cer_pool, 6)

    veg_pool = es[(es["crop"].isin(["tomato", "pepper", "melon", "watermelon"])) & (es["interior_px"] >= 40) & (es["summer_ndvi"] >= 0.35)].copy()
    veg_pool = veg_pool.sort_values("summer_ndvi", ascending=False)
    add_parcel_tasks("summer_veg", "VEG", veg_pool, 6)

    fal_pool = es[(es["crop"] == "fallow") & (es["interior_px"] >= 45)].copy()
    fal_pool = fal_pool.sort_values("summer_ndvi", ascending=True)
    add_parcel_tasks("fallow", "FAL", fal_pool, 4)

    gh_pool = bg[(bg["crop"] == "greenhouse") & (bg["interior_px"] >= 25)].copy()
    gh_pool = gh_pool.sort_values("interior_px", ascending=False)
    add_parcel_tasks("greenhouse", "GRH", gh_pool, 6)

    # Pure-core 7x7 (70x70 m) patches for ES forest (4) and maquis (5)
    def add_corine_tasks(cat: str, prefix: str, cls_id: int, win_list: list[str], n_need: int) -> None:
        picked_cnt = 0
        for wname in win_list:
            if wname not in win_to_i:
                continue
            wi = win_to_i[wname]
            meta = win_meta[wname]
            epsg = int(meta["epsg"])
            minx, miny, maxx, maxy = [float(v) for v in meta["bbox_utm"]]
            tr = Affine(10.0, 0.0, minx, 0.0, -10.0, maxy)
            to_wgs = Transformer.from_crs(epsg, 4326, always_xy=True).transform
            core = binary_erosion(m2["label"][wi] == cls_id, structure=np.ones((7, 7), dtype=bool))
            rr, cc = np.nonzero(core)
            if len(rr) == 0:
                continue
            chosen_xy: list[tuple[float, float]] = []
            # Pick up to 3 well-spaced points per window
            rng = np.random.default_rng(42 + cls_id)
            perm = rng.permutation(len(rr))
            per_win = 0
            for idx in perm:
                r, c = int(rr[idx]), int(cc[idx])
                cx = minx + (c + 0.5) * 10.0
                cy = maxy - (r + 0.5) * 10.0
                if any(math.hypot(cx - px, cy - py) < 500.0 for px, py in chosen_xy):
                    continue
                chosen_xy.append((cx, cy))
                box_utm = Polygon([
                    (cx - 35.0, cy - 35.0),
                    (cx + 35.0, cy - 35.0),
                    (cx + 35.0, cy + 35.0),
                    (cx - 35.0, cy + 35.0),
                ])
                box_wgs = shp_transform(to_wgs, box_utm)
                lon, lat = to_wgs(cx, cy)
                picked_cnt += 1
                per_win += 1
                tasks.append({
                    "code": f"{prefix}_{picked_cnt:02d}",
                    "category": cat,
                    "source_id": f"CORINE2025_{wname}_{cat}_{r}_{c}",
                    "window": wname,
                    "country": "ES",
                    "crop": "orman" if cls_id == 4 else "maki_calilik",
                    "group": "natural",
                    "area_ha": 0.49,
                    "summer_ndvi": None,
                    "winter_ndvi": None,
                    "lon": round(float(lon), 6),
                    "lat": round(float(lat), 6),
                    "poly_wgs": mapping(box_wgs),
                    "n_target": n_need,
                })
                if per_win >= 2 or picked_cnt >= n_need + 2:
                    break

    add_corine_tasks("forest", "FOR", 4, ["ES04", "ES06", "ES12", "ES16"], 8)
    add_corine_tasks("maquis", "MAQ", 5, ["ES03", "ES10", "ES14", "ES16"], 8)

    print(f"Fetching Esri World Imagery z={ZOOM} chips for {len(tasks)} candidates...", flush=True)
    ok_items: list[dict] = []
    fail_cnt = 0

    def worker(t: dict) -> dict | None:
        raw_p = CHIPS_DIR / f"{t['code']}_raw.jpg"
        box_p = CHIPS_DIR / f"{t['code']}_boxed.jpg"
        ok = stitch_esri_chip(t["lon"], t["lat"], t["poly_wgs"], raw_p, box_p)
        if not ok:
            return None
        out = {k: v for k, v in t.items() if k != "poly_wgs"}
        out["raw_path"] = str(raw_p)
        out["boxed_path"] = str(box_p)
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(worker, t) for t in tasks]
        for f in as_completed(futs):
            res = f.result()
            if res is not None:
                ok_items.append(res)
            else:
                fail_cnt += 1

    # Cap per category to clean target counts and sort deterministically
    final_items: list[dict] = []
    target_map = {cat: n for cat, _p, n, _c in CATEGORY_SPECS}
    for cat, _p, _n, _c in CATEGORY_SPECS:
        cat_list = sorted([x for x in ok_items if x["category"] == cat], key=lambda x: x["code"])
        final_items.extend(cat_list[: target_map[cat]])

    print(f"Fetched OK: {len(ok_items)}/{len(tasks)} (failed/low-var={fail_cnt}) -> kept {len(final_items)} candidates")
    for cat, _p, n, _c in CATEGORY_SPECS:
        c_got = sum(1 for x in final_items if x["category"] == cat)
        print(f"  {cat:<18}: {c_got}/{n}")

    META_JSON.write_text(json.dumps(final_items, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render 3 contact sheets
    s1 = [x for x in final_items if x["category"] in ("olive", "citrus", "almond", "deciduous_orchard")]
    s2 = [x for x in final_items if x["category"] in ("forest", "maquis")]
    s3 = [x for x in final_items if x["category"] in ("vineyard", "artichoke", "cereal", "summer_veg", "fallow", "greenhouse")]
    render_contact_sheet(s1, "Sheet 1 — Zeytinlik & Diger Meyve Bahceleri (Esri z=18, EU LPIS/SIGPAC 2025)", SHEETS_DIR / "sheet_1_olive_orchards.png", cols=5)
    render_contact_sheet(s2, "Sheet 2 — Orman & Maki (Esri z=18, ES CORINE 2025 70x70 m)", SHEETS_DIR / "sheet_2_forest_maquis.png", cols=4)
    render_contact_sheet(s3, "Sheet 3 — Bag, Enginar, Tahil, Sebze, Nadas & Sera (Esri z=18)", SHEETS_DIR / "sheet_3_vine_annual_gh.png", cols=5)


def img_to_data_uri(path: Path) -> str:
    b = path.read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii")


def build_cheat_sheet(gallery_items: list[dict], by_code: dict[str, dict]) -> None:
    """Render high-res 3x4 summary poster of 12 key classes/subtypes."""
    # Pick first representative of each of the 12 core classes (3 olive subtypes if needed, here 1 per key type)
    ordered_cats = [
        ("olive", "1. Zeytinlik (Klasik)", "Gümüşî-yeşil taç, düzenli aralık"),
        ("citrus", "2. Narenciye", "Koyu parlak yeşil, sık dikim"),
        ("almond", "3. Bademlik", "Küçük seyrek taç, çok toprak"),
        ("deciduous_orchard", "4. Meyve Bahçesi", "Canlı yeşil, cetvel gibi sıra"),
        ("forest", "5. Orman (tarim_disi)", "Sırasız, sıkı koyu konik kanopi"),
        ("maquis", "6. Maki (tarim_disi)", "Düzensiz çalı + kaya/toprak"),
        ("vineyard", "7. Bağ (bag)", "İnce sık paralel omca şeritleri"),
        ("artichoke", "8. Enginar", "Alçak mat gri-yeşil, gölgesiz"),
        ("cereal", "9. Tahıl", "Pürüzsüz halı / saman dokusu"),
        ("summer_veg", "10. Yazlık Sebze", "Alçak karık / sulama çizgileri"),
        ("fallow", "11. Nadas / Boş Tarla", "Açık toprak, net sürüm izleri"),
        ("greenhouse", "12. Sera (sera)", "Parlak beyaz/gri tünel çatılar"),
    ]
    # Also try to use chosen gallery items first
    pick_by_cat: dict[str, dict] = {}
    for g in gallery_items:
        cat = by_code[g["code"]]["category"]
        if cat not in pick_by_cat:
            pick_by_cat[cat] = by_code[g["code"]]

    cols, rows = 4, 3
    tw, th = 360, 320
    pad = 18
    hdr_h = 84
    lbl_h = 74
    W = pad + cols * (tw + pad)
    H = hdr_h + pad + rows * (th + lbl_h + pad) + 28

    canvas = Image.new("RGB", (W, H), (15, 23, 42))
    d = ImageDraw.Draw(canvas)
    f_title = load_font(30, bold=True)
    f_sub = load_font(16, bold=False)
    f_card = load_font(17, bold=True)
    f_cue = load_font(14, bold=False)
    f_tag = load_font(12, bold=True)

    d.text((pad, 16), "Urla Uydu Foto-Yorumlama Hızlı Başvuru Kartı (Esri World Imagery z=18)", fill=(241, 245, 249), font=f_title)
    d.text((pad, 54), "Tüm örnekler doğrulanmış EU LPIS/SIGPAC 2025 (İspanya & Bulgaristan) gerçek görüntüleridir — Urla kör test seti (U001–U012) içermez.", fill=(148, 163, 184), font=f_sub)

    for idx, (cat, title_tr, cue_tr) in enumerate(ordered_cats):
        it = pick_by_cat.get(cat)
        if not it:
            continue
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = hdr_h + pad + r * (th + lbl_h + pad)
        im = Image.open(it["boxed_path"]).resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y))
        meta = CAT_META_TR[cat]
        d.rectangle([x, y, x + tw, y + th], outline=meta["badge_color"], width=3)
        d.rectangle([x, y + th, x + tw, y + th + lbl_h], fill=(30, 41, 59))
        d.text((x + 10, y + th + 8), title_tr, fill=(248, 250, 252), font=f_card)
        d.text((x + 10, y + th + 33), cue_tr, fill=(203, 213, 225), font=f_cue)
        s_nd = f"{it['summer_ndvi']:.2f}" if it["summer_ndvi"] is not None else "—"
        w_nd = f"{it['winter_ndvi']:.2f}" if it["winter_ndvi"] is not None else "—"
        d.text((x + 10, y + th + 52), f"class={meta['workbench_class']} | {it['crop']} | S:{s_nd} W:{w_nd}", fill=meta["badge_color"], font=f_tag)

    d.text((pad, H - 24), "Altın kural: Düzenli ızgara + gümüşî-gri-yeşil mat taç + temiz/sürülmüş ağaç altı + herdemyeşil kış = Zeytinlik. Emin değilsen 'belirsiz' işaretle.", fill=(250, 204, 21), font=load_font(13, bold=True))
    canvas.save(CHEAT_OUT, format="PNG")
    print(f"[wrote] {CHEAT_OUT} ({CHEAT_OUT.stat().st_size/1e6:.2f} MB, {W}x{H})")


def run_build(picks_path: Path) -> None:
    meta_list = json.loads(META_JSON.read_text(encoding="utf-8"))
    by_code = {x["code"]: x for x in meta_list}
    picks = json.loads(picks_path.read_text(encoding="utf-8"))

    gallery_cfg = picks["gallery"]
    quiz_cfg = picks["quiz"]

    # Ensure zero overlap between gallery and quiz
    g_codes = {g["code"] for g in gallery_cfg}
    q_codes = {q["code"] for q in quiz_cfg}
    overlap = g_codes & q_codes
    assert not overlap, f"Gallery and quiz must be disjoint! Overlap: {overlap}"

    # Verify zero Urla IDs leaked
    for code in g_codes | q_codes:
        it = by_code[code]
        assert it["country"] in ("ES", "BG"), f"Unexpected non-ES/BG source: {it}"

    build_cheat_sheet(gallery_cfg, by_code)

    def render_card(entry: dict) -> str:
        it = by_code[entry["code"]]
        cat = it["category"]
        cm = CAT_META_TR[cat]
        raw_uri = img_to_data_uri(Path(it["raw_path"]))
        box_uri = img_to_data_uri(Path(it["boxed_path"]))
        sub_label = html_lib.escape(entry.get("subtitle", cm["title"]))
        note_tr = html_lib.escape(entry.get("note", ""))
        s_nd = f"{it['summer_ndvi']:.2f}" if it["summer_ndvi"] is not None else "—"
        w_nd = f"{it['winter_ndvi']:.2f}" if it["winter_ndvi"] is not None else "—"
        g_sat = f"https://www.google.com/maps/@{it['lat']},{it['lon']},190m/data=!3m1!1e3"
        g_sv = f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={it['lat']},{it['lon']}"
        cues_html = "".join(f"<li>{html_lib.escape(c)}</li>" for c in cm["cues"])
        extra_html = f'<p class="card-note"><strong>Bu örnekte:</strong> {note_tr}</p>' if note_tr else ""
        return f"""
        <article class="card">
          <div class="img-wrap">
            <img class="chip-img" data-boxed="{box_uri}" data-raw="{raw_uri}" src="{box_uri}" alt="{sub_label}" />
            <span class="chip-badge" style="background:{cm['badge_color']}">{html_lib.escape(it['crop'])} ({it['window']})</span>
          </div>
          <div class="card-body">
            <h3>{sub_label}</h3>
            <div class="meta-row">
              <span>Alan: <b>{it['area_ha']:.2f} ha</b></span>
              <span>Yaz NDVI: <b>{s_nd}</b></span>
              <span>Kış NDVI: <b>{w_nd}</b></span>
            </div>
            {extra_html}
            <ul class="cues">{cues_html}</ul>
            <div class="rule-box">
              <code>class={cm['workbench_class']}</code> · <code>crop_detail={html_lib.escape(cm['crop_detail'])}</code>
            </div>
            <div class="ext-row">
              <a href="{g_sat}" target="_blank" rel="noopener">Google Satellite</a>
              <a href="{g_sv}" target="_blank" rel="noopener">Street View</a>
            </div>
          </div>
        </article>"""

    # Group gallery cards by section
    sections = [
        ("sec-olive", "1. Zeytinlik (Ana Hedef Sınıf)", "Gümüşî-gri-yeşil mat taç, düzenli aralık ve temiz/sürülmüş ağaç altı dokusu.", ["olive"]),
        ("sec-orchard", "2. Diğer Meyve Bahçeleri (Narenciye, Badem, Yaprak Döken)", "Hepsi çalışma masasında zeytinlik_meyvelik sınıfına girer; crop_detail ile ayrılır.", ["citrus", "almond", "deciduous_orchard"]),
        ("sec-natural", "3. Orman ve Maki (tarim_disi — En Büyük Tuzak)", "Düzenli sıra/ızgara yoksa ve sürüm izi bulunmuyorsa tarım dışı işaretleyin.", ["forest", "maquis"]),
        ("sec-vine", "4. Bağ (bag)", "Yuvarlak ağaç tacı yerine ince, paralel, barkod benzeri omca çizgileri.", ["vineyard"]),
        ("sec-annual", "5. Yıllık Tarla, Enginar, Sebze ve Nadas (yillik_tarla_sebze)", "Ağaç tacı ve belirgin gölge yoktur; doku yerden alçaktır.", ["artichoke", "cereal", "summer_veg", "fallow"]),
        ("sec-greenhouse", "6. Sera (sera)", "Keskin geometrik kenarlı, parlak beyaz/gri uzun örtü çatıları.", ["greenhouse"]),
    ]

    gallery_html = []
    for sec_id, sec_title, sec_desc, sec_cats in sections:
        cards = [render_card(g) for g in gallery_cfg if by_code[g["code"]]["category"] in sec_cats]
        gallery_html.append(f"""
        <section id="{sec_id}" class="gal-section">
          <h2>{sec_title}</h2>
          <p class="sec-desc">{sec_desc}</p>
          <div class="card-grid">{''.join(cards)}</div>
        </section>""")

    # Side-by-side trap comparison strip (1 chip per 6 confusable classes)
    trap_defs = [
        ("olive", "Zeytinlik", "Düzenli ızgara, gümüşî mat"),
        ("forest", "Çam Ormanı", "Sırasız, sıkı koyu konik"),
        ("maquis", "Maki", "Düzensiz çalı + kaya"),
        ("citrus", "Narenciye", "Koyu parlak, sık sıra"),
        ("almond", "Badem", "Küçük seyrek, çok toprak"),
        ("vineyard", "Bağ", "İnce paralel çizgi"),
    ]
    trap_strip = []
    for cat, lbl, hint in trap_defs:
        match = next((g for g in gallery_cfg if by_code[g["code"]]["category"] == cat), None)
        if not match:
            continue
        it = by_code[match["code"]]
        raw_uri = img_to_data_uri(Path(it["raw_path"]))
        box_uri = img_to_data_uri(Path(it["boxed_path"]))
        trap_strip.append(f"""
        <div class="trap-item">
          <img class="chip-img" data-boxed="{box_uri}" data-raw="{raw_uri}" src="{box_uri}" alt="{lbl}" />
          <strong>{lbl}</strong>
          <span>{hint}</span>
        </div>""")

    # Interactive quiz data (separate non-overlapping chips)
    quiz_payload = []
    for qi, q in enumerate(quiz_cfg, start=1):
        it = by_code[q["code"]]
        quiz_payload.append({
            "id": qi,
            "raw": img_to_data_uri(Path(it["raw_path"])),
            "boxed": img_to_data_uri(Path(it["boxed_path"])),
            "answer": q["answer"],
            "answer_label": q["answer_label"],
            "crop": it["crop"],
            "window": it["window"],
            "reason": q["reason"],
            "summer_ndvi": it["summer_ndvi"],
            "winter_ndvi": it["winter_ndvi"],
        })

    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Urla Uydu Etiketleme Görsel Rehberi (LPIS 2025 Gerçek Örnekler)</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #243247;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --gold: #facc15;
    --ok: #22c55e;
    --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  header {{
    position: sticky; top: 0; z-index: 100; background: rgba(15,23,42,.96);
    border-bottom: 1px solid var(--border); padding: 10px 20px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    backdrop-filter: blur(8px);
  }}
  header h1 {{ font-size: 16px; margin: 0; }}
  nav {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  nav a {{
    color: var(--muted); text-decoration: none; font-size: 12px; padding: 5px 9px;
    border-radius: 6px; border: 1px solid transparent;
  }}
  nav a:hover {{ color: var(--text); border-color: var(--border); background: var(--panel); }}
  .toggle-btn {{
    background: var(--gold); color: #1e1b04; border: none; border-radius: 6px;
    padding: 7px 12px; font-weight: 700; font-size: 12px; cursor: pointer;
  }}
  main {{ max-width: 1320px; margin: 0 auto; padding: 18px 20px 60px; }}
  .hero {{
    background: linear-gradient(135deg, #172554, #1e293b); border: 1px solid #3b82f6;
    border-radius: 12px; padding: 18px 20px; margin-bottom: 20px;
  }}
  .hero h2 {{ margin: 0 0 8px; font-size: 20px; color: #fde047; }}
  .hero p {{ margin: 0 0 12px; color: #cbd5e1; font-size: 14px; }}
  .golden-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }}
  .g-item {{ background: rgba(15,23,42,.65); border: 1px solid rgba(250,204,21,.35); border-radius: 8px; padding: 10px 12px; font-size: 13px; }}
  .g-item b {{ color: var(--gold); display: block; margin-bottom: 3px; }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 22px; }}
  .trap-strip {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin-bottom: 14px; }}
  .trap-item {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 6px; text-align: center; }}
  .trap-item img {{ width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 5px; display: block; }}
  .trap-item strong {{ display: block; font-size: 13px; margin-top: 5px; }}
  .trap-item span {{ display: block; font-size: 11px; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ color: var(--accent); background: #0f172a; }}
  .gal-section {{ margin: 28px 0; }}
  .gal-section h2 {{ margin: 0 0 4px; font-size: 20px; border-left: 4px solid var(--accent); padding-left: 10px; }}
  .sec-desc {{ margin: 0 0 12px; color: var(--muted); font-size: 13px; }}
  .card-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 14px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .img-wrap {{ position: relative; background: #0f172a; }}
  .img-wrap img {{ width: 100%; aspect-ratio: 1; object-fit: cover; display: block; }}
  .chip-badge {{
    position: absolute; top: 8px; right: 8px; color: #052e16; font-weight: 800;
    font-size: 11px; padding: 3px 8px; border-radius: 99px; box-shadow: 0 2px 6px rgba(0,0,0,.45);
  }}
  .card-body {{ padding: 11px 13px; display: flex; flex-direction: column; gap: 7px; flex: 1; }}
  .card-body h3 {{ margin: 0; font-size: 15px; }}
  .meta-row {{ display: flex; gap: 10px; font-size: 11.5px; color: var(--muted); flex-wrap: wrap; }}
  .meta-row b {{ color: var(--text); }}
  .card-note {{ margin: 0; font-size: 12.5px; background: rgba(56,189,248,.1); padding: 6px 8px; border-radius: 6px; border-left: 3px solid var(--accent); }}
  .cues {{ margin: 0; padding-left: 17px; font-size: 12.5px; color: #cbd5e1; }}
  .cues li {{ margin-bottom: 3px; }}
  .rule-box {{ font-size: 11.5px; background: #0f172a; padding: 6px 8px; border-radius: 6px; color: #fde68a; margin-top: auto; }}
  .ext-row {{ display: flex; gap: 8px; }}
  .ext-row a {{
    flex: 1; text-align: center; text-decoration: none; font-size: 12px; font-weight: 600;
    padding: 6px 8px; border-radius: 6px; background: #0c4a6e; color: #e0f2fe;
  }}
  .ext-row a:hover {{ background: #0284c7; }}
  .proto-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }}
  .proto-step {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 13px; }}
  .proto-step b {{ color: var(--accent); }}
  .quiz-wrap {{ display: grid; grid-template-columns: 380px 1fr; gap: 18px; align-items: start; }}
  .quiz-wrap img {{ width: 100%; border-radius: 8px; border: 2px solid var(--border); display: block; }}
  .quiz-opts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 12px 0; }}
  .qbtn {{
    padding: 10px 12px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--text); cursor: pointer; font-weight: 600; font-size: 13px;
  }}
  .qbtn:hover:not(:disabled) {{ border-color: var(--accent); }}
  .qbtn.correct {{ background: #14532d; border-color: var(--ok); color: #bbf7d0; }}
  .qbtn.wrong {{ background: #7f1d1d; border-color: var(--bad); color: #fecaca; }}
  .qfeedback {{ padding: 10px 12px; border-radius: 8px; font-size: 13px; display: none; }}
  .qfeedback.show {{ display: block; background: #0f172a; border: 1px solid var(--border); }}
  @media (max-width: 980px) {{
    .trap-strip {{ grid-template-columns: repeat(3, 1fr); }}
    .quiz-wrap {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<header>
  <h1>Urla Uydu Etiketleme Görsel Rehberi (LPIS/SIGPAC 2025)</h1>
  <nav>
    <a href="#sec-trap">Karşılaştırma</a>
    <a href="#sec-olive">Zeytinlik</a>
    <a href="#sec-orchard">Meyvelik</a>
    <a href="#sec-natural">Orman/Maki</a>
    <a href="#sec-vine">Bağ</a>
    <a href="#sec-annual">Tarla/Sebze</a>
    <a href="#sec-greenhouse">Sera</a>
    <a href="#sec-quiz">Mini Sınav</a>
  </nav>
  <button id="toggleBorderBtn" class="toggle-btn" onclick="toggleBorders()">Parsel Sınırını Gizle</button>
</header>

<main>
  <section class="hero">
    <h2>Zeytinlik Demek İçin 5 Altın Kontrol</h2>
    <p>Bu rehberdeki <strong>tüm görüntüler</strong> <code>blind_workbench.html</code> ile birebir aynı uydu altlığından (<strong>Esri World Imagery, z=18</strong>) alınmış, resmi <strong>EU LPIS/SIGPAC 2025</strong> etiketli Akdeniz parselleridir (İspanya &amp; Bulgaristan). Urla kör test seti (<code>U001–U012</code>) kesinlikle içermez.</p>
    <div class="golden-grid">
      <div class="g-item"><b>1. Sıra / Izgara Düzeni</b>Ağaçlar belirli aralıkla (genelde 6–10 m) dizilmiştir; rastgele kümelenme orman/makidir.</div>
      <div class="g-item"><b>2. Gümüşî-Gri-Yeşil Ton</b>Koyu parlak zümrüt yeşil (narenciye/çam) değil, mat ve hafif gümüşî-gri-yeşil renk arayın.</div>
      <div class="g-item"><b>3. Yumuşak Yuvarlak Taç</b>Sivri çam tepeleri değil; geniş, hafif dağınık, bulutlu/yumuşak yuvarlak taçlar görülür.</div>
      <div class="g-item"><b>4. Temiz / Sürülmüş Zemin</b>Ağaçlar arasında açık toprak/kuru ot ve net dairesel ağaç gölgeleri belirgindir.</div>
      <div class="g-item"><b>5. Herdemyeşil Kış Davranışı</b>Google Earth tarihçesinde kışın yapraklarını dökmez; badem ve şeftali çıplak kalır.</div>
    </div>
  </section>

  <section id="sec-trap" class="panel">
    <h2 style="margin:0 0 10px;">Yan Yana Tuzak Karşılaştırma Paneli</h2>
    <div class="trap-strip">{''.join(trap_strip)}</div>
    <table>
      <thead>
        <tr>
          <th>Kriter</th>
          <th>Zeytinlik</th>
          <th>Çam Ormanı</th>
          <th>Maki</th>
          <th>Narenciye</th>
          <th>Badem</th>
          <th>Bağ</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><b>Düzen / Geometri</b></td><td>Düzenli ızgara (6–10 m)</td><td>Rastgele, sırasız</td><td>Düzensiz kümeler</td><td>Çok düzenli sık (4–6 m)</td><td>Düzenli ızgara</td><td>İnce paralel şerit</td></tr>
        <tr><td><b>Renk / Parlaklık</b></td><td>Mat gümüşî-gri-yeşil</td><td>Koyu mat zümrüt</td><td>Zeytin-kahve benekli</td><td>Koyu parlak yeşil</td><td>Açık/soluk yeşil</td><td>Orta yeşil şerit</td></tr>
        <tr><td><b>Taç Şekli</b></td><td>Yumuşak yuvarlak</td><td>Sivri / kapalı kanopi</td><td>Basık dağınık çalı</td><td>Sık dolgun küre</td><td>Küçük seyrek daire</td><td>Ağaç yok (çizgi)</td></tr>
        <tr><td><b>Ağaç Altı / Toprak</b></td><td>Sürülmüş / açık toprak</td><td>Doğal eğim / örtülü</td><td>Kaya + doğal toprak</td><td>Dar gölgeli şerit</td><td>Çok yüksek toprak</td><td>Dar toprak koridor</td></tr>
        <tr><td><b>Kış Görünümü</b></td><td>Herdemyeşil</td><td>Herdemyeşil</td><td>Herdemyeşil</td><td>Herdemyeşil</td><td>Yaprak döker</td><td>Budanmış çizgi</td></tr>
        <tr><td><b>Çalışma Masası</b></td><td><code>zeytinlik_meyvelik</code></td><td><code>tarim_disi</code></td><td><code>tarim_disi</code></td><td><code>zeytinlik_meyvelik</code></td><td><code>zeytinlik_meyvelik</code></td><td><code>bag</code></td></tr>
      </tbody>
    </table>
  </section>

  {''.join(gallery_html)}

  <section class="panel">
    <h2 style="margin:0 0 10px;">Urla'da 3 Adımlı Hızlı Doğrulama Protokolü</h2>
    <div class="proto-grid">
      <div class="proto-step"><b>Adım 1 — Esri World Imagery:</b> Üstteki 5 altın kontrole bak. Sıra düzeni + ağaç gölgesi + temiz toprak netse sınıfı belirle.</div>
      <div class="proto-step"><b>Adım 2 — Google Satellite + Earth Geçmişi:</b> İkinci uydu açısını ve kış/yaz tarihini karşılaştır (yaprak döküyor mu, sürülmüş mü?).</div>
      <div class="proto-step"><b>Adım 3 — Street View / Yandex Panorama:</b> Yola yakınsa gövde ve yaprağı gözünle doğrula. Hâlâ emin değilsen tahmin yürütme: <code>belirsiz</code> bırak!</div>
    </div>
  </section>

  <section id="sec-quiz" class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <h2 style="margin:0;">Gözünü Kalibre Et: 8 Soruluk İnteraktif Mini Sınav</h2>
      <div id="quizScore" style="font-size:14px;font-weight:700;color:var(--gold);">Soru 1 / 8 · Skor: 0</div>
    </div>
    <p style="margin:0 0 12px;color:var(--muted);font-size:13px;">Bu 8 görüntü yukarıdaki galeride <strong>yer almayan</strong> ayrı doğrulanmış LPIS/SIGPAC 2025 parselleridir. Cevapladıktan sonra parsel sınırı ve gerekçe açılır.</p>
    <div id="quizBody" class="quiz-wrap">
      <div><img id="quizImg" src="" alt="Sınav görüntüsü" /></div>
      <div>
        <div id="quizPrompt" style="font-size:15px;font-weight:700;">Bu uydu görüntüsündeki parsel hangi sınıftır?</div>
        <div id="quizOpts" class="quiz-opts"></div>
        <div id="quizFeedback" class="qfeedback"></div>
        <div style="margin-top:12px;display:flex;gap:8px;">
          <button id="quizNextBtn" class="toggle-btn" onclick="nextQuiz()" style="display:none;">Sonraki Soru →</button>
          <button class="qbtn" onclick="resetQuiz()">Sınavı Sıfırla</button>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
let showBorders = true;
function toggleBorders() {{
  showBorders = !showBorders;
  document.querySelectorAll('img.chip-img').forEach(img => {{
    img.src = showBorders ? img.dataset.boxed : img.dataset.raw;
  }});
  document.getElementById('toggleBorderBtn').textContent = showBorders
    ? 'Parsel Sınırını Gizle' : 'Parsel Sınırını Göster';
}}

const QUIZ = {json.dumps(quiz_payload, ensure_ascii=False)};
const CHOICES = [
  ['olive', 'Zeytinlik'],
  ['citrus_almond', 'Narenciye / Badem'],
  ['forest', 'Orman (tarim_disi)'],
  ['maquis', 'Maki (tarim_disi)'],
  ['vineyard', 'Bağ (bag)'],
  ['annual', 'Enginar / Sebze / Tarla'],
  ['greenhouse', 'Sera (sera)'],
];

let qIdx = 0;
let qScore = 0;
let qAnswered = false;

function renderQuiz() {{
  const item = QUIZ[qIdx];
  qAnswered = false;
  document.getElementById('quizImg').src = item.raw;
  document.getElementById('quizScore').textContent = `Soru ${{qIdx + 1}} / ${{QUIZ.length}} · Skor: ${{qScore}}`;
  document.getElementById('quizFeedback').className = 'qfeedback';
  document.getElementById('quizFeedback').innerHTML = '';
  document.getElementById('quizNextBtn').style.display = 'none';
  const box = document.getElementById('quizOpts');
  box.innerHTML = '';
  CHOICES.forEach(([val, lbl]) => {{
    const b = document.createElement('button');
    b.className = 'qbtn';
    b.textContent = lbl;
    b.onclick = () => answerQuiz(val, b);
    box.appendChild(b);
  }});
}}

function answerQuiz(val, btn) {{
  if (qAnswered) return;
  qAnswered = true;
  const item = QUIZ[qIdx];
  const ok = (val === item.answer);
  if (ok) qScore += 1;
  document.getElementById('quizImg').src = item.boxed;
  document.querySelectorAll('#quizOpts .qbtn').forEach((b, i) => {{
    b.disabled = true;
    const cVal = CHOICES[i][0];
    if (cVal === item.answer) b.classList.add('correct');
    else if (b === btn && !ok) b.classList.add('wrong');
  }});
  const sNd = item.summer_ndvi != null ? item.summer_ndvi.toFixed(2) : '—';
  const wNd = item.winter_ndvi != null ? item.winter_ndvi.toFixed(2) : '—';
  const fb = document.getElementById('quizFeedback');
  fb.className = 'qfeedback show';
  fb.innerHTML = `<strong style="color:${{ok ? '#4ade80' : '#f87171'}}">${{ok ? 'Doğru!' : 'Yanlış.'}} Gerçek etiket: ${{item.answer_label}} (${{item.crop}}, ${{item.window}})</strong><br/>`
    + `Yaz NDVI: <b>${{sNd}}</b> · Kış NDVI: <b>${{wNd}}</b><br/>`
    + `<span style="color:#cbd5e1">${{item.reason}}</span>`;
  document.getElementById('quizScore').textContent = `Soru ${{qIdx + 1}} / ${{QUIZ.length}} · Skor: ${{qScore}}`;
  if (qIdx < QUIZ.length - 1) {{
    document.getElementById('quizNextBtn').style.display = 'inline-block';
  }}
}}

function nextQuiz() {{
  if (qIdx < QUIZ.length - 1) {{
    qIdx += 1;
    renderQuiz();
  }}
}}

function resetQuiz() {{
  qIdx = 0;
  qScore = 0;
  renderQuiz();
}}

renderQuiz();
</script>
</body>
</html>
"""
    HTML_OUT.write_text(html_doc, encoding="utf-8")
    print(f"[wrote] {HTML_OUT} ({HTML_OUT.stat().st_size / 1e6:.2f} MB, gallery={len(gallery_cfg)}, quiz={len(quiz_cfg)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build real-imagery visual labeling guide")
    ap.add_argument("--stage", choices=["candidates", "build"], required=True)
    ap.add_argument("--picks", help="Path to picks.json (required for --stage build)")
    args = ap.parse_args()
    if args.stage == "candidates":
        run_candidates()
    else:
        if not args.picks:
            raise ValueError("--picks is required for --stage build")
        run_build(Path(args.picks))


if __name__ == "__main__":
    main()
