"""Generate self-contained blind Urla verification HTML workbench (Yol 1).

Embeds:
- `outputs/blind_queue_neutral.geojson` (strict neutral whitelist)
- `outputs/road_sightlines.json` (optional; OSM nearest road viewpoint & heading)
- `outputs/mapillary_index.json` (optional; CC BY-SA street-level photo index)

Verifies zero forbidden strings exist inside ANY embedded JSON block before writing.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

ROOT = Path(r"c:\Projeler\sentinel-crop-pipeline")
OUT_DIR = ROOT / "experiments" / "yol1_blind_verify" / "outputs"
NEUTRAL_GJ = OUT_DIR / "blind_queue_neutral.geojson"
SIGHTLINES_JSON = OUT_DIR / "road_sightlines.json"
PANO_INDEX_JSON = OUT_DIR / "mapillary_index.json"
HTML_OUT = ROOT / "experiments" / "yol1_blind_verify" / "blind_workbench.html"

FORBIDDEN_SUBSTRINGS = [
    "rf4",
    "rf10",
    "aef_bin_olive",
    "aef_pred3",
    "URLA-BIRGI-OLIVE01",
    "BADEMLER-1",
    "zeytinlik_meyvelik",
    "s2_rank_index",
    "wc_tree",
]

ALLOWED_PROP_KEYS = {
    "review_code",
    "cohort",
    "mahalle",
    "area_ha",
    "lon",
    "lat",
    "split",
    "training_allowed",
}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Urla Kör Doğrulama Çalışma Masası (2026)</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #243247;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); gap: 12px;
    flex-wrap: wrap;
  }
  header h1 { font-size: 16px; margin: 0; font-weight: 700; letter-spacing: 0.2px; }
  .tabs { display: flex; gap: 6px; }
  .tab {
    padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border);
    background: transparent; color: var(--text); cursor: pointer; font-size: 13px; font-weight: 600;
  }
  .tab.active { background: var(--accent); color: #082f49; border-color: var(--accent); }
  .tab.holdout.active { background: var(--danger); color: #fff; border-color: var(--danger); }
  .toolbar { display: flex; gap: 6px; flex-wrap: wrap; }
  button, select, input, textarea { font-family: inherit; font-size: 13px; }
  .btn {
    padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); cursor: pointer; font-weight: 500;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.primary { background: var(--ok); color: #052e16; border-color: var(--ok); font-weight: 700; }
  .btn.warn { background: #451a03; color: #fde68a; border-color: #b45309; }
  #warningBanner {
    display: none; background: #7f1d1d; color: #fecaca; padding: 8px 16px;
    font-size: 13px; font-weight: 600; border-bottom: 1px solid #ef4444;
  }
  .main { display: grid; grid-template-columns: 270px 1fr 385px; flex: 1; min-height: 0; }
  .sidebar {
    background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0;
  }
  .sidebar-top { padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px; }
  .progress { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  .bar { height: 6px; background: #0f172a; border-radius: 3px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--ok); width: 0%; transition: width .2s; }
  .list { overflow-y: auto; flex: 1; }
  .item {
    padding: 8px 12px; border-bottom: 1px solid rgba(51,65,85,.5); cursor: pointer;
    display: flex; justify-content: space-between; align-items: center; font-size: 13px;
  }
  .item:hover { background: rgba(56,189,248,.08); }
  .item.active { background: rgba(56,189,248,.18); border-left: 3px solid var(--accent); }
  .item .sub { font-size: 11px; color: var(--muted); }
  .badge {
    font-size: 10px; padding: 2px 6px; border-radius: 99px; font-weight: 700; text-transform: uppercase;
    background: #334155; color: #cbd5e1;
  }
  .badge.done { background: #14532d; color: #86efac; }
  .badge.unc { background: #78350f; color: #fcd34d; }
  #mapWrap { position: relative; min-height: 0; }
  #map { width: 100%; height: 100%; }
  .map-links {
    position: absolute; bottom: 14px; left: 14px; z-index: 500;
    display: flex; gap: 6px; flex-wrap: wrap; background: rgba(15,23,42,.90);
    padding: 6px 8px; border-radius: 8px; border: 1px solid var(--border);
  }
  .map-links a {
    color: #e0f2fe; text-decoration: none; font-size: 12px; padding: 4px 8px;
    background: #0c4a6e; border-radius: 5px; font-weight: 600;
  }
  .map-links a.sv-lock { background: #0e7490; color: #ecfeff; border: 1px solid #22d3ee; }
  .map-links a:hover { background: #0284c7; }
  .form-pane {
    background: var(--panel); border-left: 1px solid var(--border); overflow-y: auto; padding: 12px 14px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .meta-card {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px;
    display: grid; grid-template-columns: 1fr 1fr; gap: 4px 8px;
  }
  .meta-card b { color: var(--accent); font-size: 14px; grid-column: 1 / -1; }
  .meta-card .road-line { grid-column: 1 / -1; color: #67e8f9; font-weight: 600; margin-top: 2px; }
  details.pano-box {
    background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 7px 9px; font-size: 12px;
  }
  details.pano-box summary { cursor: pointer; font-weight: 600; color: #cbd5e1; }
  .pano-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }
  .pano-card { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
  .pano-card img { width: 100%; height: 84px; object-fit: cover; display: block; }
  .pano-card .pmeta { padding: 4px 6px; font-size: 10.5px; color: var(--muted); }
  .pano-card a { color: var(--accent); text-decoration: none; font-weight: 600; }
  .field { display: flex; flex-direction: column; gap: 3px; }
  .field label { font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.3px; }
  .field select, .field input, .field textarea {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 8px; width: 100%;
  }
  .field textarea { resize: vertical; min-height: 52px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
  .status-msg { font-size: 12px; color: var(--ok); min-height: 16px; }
  .hint-box { font-size: 11px; color: var(--muted); background: rgba(15,23,42,.6); padding: 7px 9px; border-radius: 6px; }
  @media (max-width: 1100px) {
    .main { grid-template-columns: 220px 1fr 310px; }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Urla Kör Doğrulama Masası (2026)</h1>
  </div>
  <div class="tabs">
    <button id="tabDev" class="tab active" onclick="switchCohort('dev')">DEV Doğrulama (Aktif)</button>
    <button id="tabHoldout" class="tab holdout" onclick="switchCohort('holdout_test')">HOLDOUT U001–U012 (Kilitli Test)</button>
  </div>
  <div class="toolbar">
    <button class="btn" onclick="exportCSV('dev')">CSV: DEV</button>
    <button class="btn warn" onclick="exportCSV('holdout_test')">CSV: HOLDOUT</button>
    <button class="btn" onclick="exportJSON()">JSON Yedek</button>
    <label class="btn" style="display:inline-flex;align-items:center;">
      JSON Yükle <input type="file" accept=".json" style="display:none" onchange="importJSON(event)">
    </label>
  </div>
</header>
<div id="warningBanner">
  DİKKAT — KİLİTLİ TEST SETİ (HOLDOUT U001–U012): Bu 12 alan yalnız nihai bağımsız değerlendirme içindir. Eğitimde, eşik ayarında veya model seçiminde KESİNLİKLE kullanmayın!
</div>

<div class="main">
  <aside class="sidebar">
    <div class="sidebar-top">
      <div class="progress"><span id="progText">0 / 0</span><span id="progPct">0%</span></div>
      <div class="bar"><div id="progBar"></div></div>
      <div class="grid2">
        <select id="filterMode" onchange="renderList()">
          <option value="all">Tümü</option>
          <option value="pending">Bekleyen</option>
          <option value="done">Tamamlanan</option>
        </select>
        <input id="searchBox" placeholder="Kod / mahalle" oninput="renderList()" />
      </div>
    </div>
    <div id="itemList" class="list"></div>
  </aside>

  <section id="mapWrap">
    <div id="map"></div>
    <div id="extLinks" class="map-links"></div>
  </section>

  <section class="form-pane">
    <div id="metaCard" class="meta-card"><b>Alan seçin</b></div>

    <details id="panoDetails" class="pano-box">
      <summary>Yol Seviyesi Fotoğraflar (CC BY-SA)</summary>
      <div id="panoBody" style="margin-top:6px;color:#94a3b8;">Alan seçin.</div>
    </details>

    <div class="grid2">
      <div class="field">
        <label>Sınıf (class)</label>
        <select id="f_class">
          <option value="">-- Seçin --</option>
          <option value="bag">bag (Bağ)</option>
          <option value="zeytinlik_meyvelik">zeytinlik_meyvelik</option>
          <option value="yillik_tarla_sebze">yillik_tarla_sebze</option>
          <option value="sera">sera</option>
          <option value="tarim_disi">tarim_disi</option>
          <option value="belirsiz">belirsiz (Atla / İncele)</option>
        </select>
      </div>
      <div class="field">
        <label>Ürün Detayı (crop_detail)</label>
        <input id="f_crop_detail" placeholder="ör. zeytin, enginar, sultaniye" />
      </div>
    </div>

    <div class="grid3">
      <div class="field">
        <label>Sezon</label>
        <input id="f_season_year" type="number" value="2026" />
      </div>
      <div class="field">
        <label>Kanıt Türü</label>
        <select id="f_evidence_type">
          <option value="goruntu">goruntu</option>
          <option value="telefon">telefon</option>
          <option value="kaynak">kaynak</option>
          <option value="saha">saha</option>
        </select>
      </div>
      <div class="field">
        <label>Güven</label>
        <select id="f_confidence">
          <option value="yuksek">yuksek</option>
          <option value="orta">orta</option>
          <option value="dusuk">dusuk</option>
        </select>
      </div>
    </div>

    <div class="grid2">
      <div class="field">
        <label>Kanıt Tarihi</label>
        <input id="f_evidence_date" type="date" value="__TODAY__" />
      </div>
      <div class="field">
        <label>Doğrulayan (verified_by)</label>
        <input id="f_verified_by" placeholder="Ad / Baş harfler" />
      </div>
    </div>

    <div class="field">
      <label>Kanıt Referansı (evidence_ref)</label>
      <input id="f_evidence_ref" placeholder="URL, Street View tarihi, muhtar notu veya fotoğraf ID" />
    </div>

    <div class="grid3">
      <div class="field">
        <label>Sınır Durumu</label>
        <select id="f_boundary_status">
          <option value="tam_uygun">tam_uygun</option>
          <option value="kismi_kayma">kismi_kayma</option>
          <option value="yeniden_cizilmeli">yeniden_cizilmeli</option>
        </select>
      </div>
      <div class="field">
        <label>Araştırma İzni</label>
        <select id="f_perm_research">
          <option value="belirsiz">belirsiz</option>
          <option value="evet">evet</option>
          <option value="hayir">hayir</option>
        </select>
      </div>
      <div class="field">
        <label>Ticari İzin</label>
        <select id="f_perm_commercial">
          <option value="belirsiz">belirsiz</option>
          <option value="evet">evet</option>
          <option value="hayir">hayir</option>
        </select>
      </div>
    </div>

    <div class="field">
      <label>Notlar (notes)</label>
      <textarea id="f_notes" placeholder="Görünüm, ağaç sırası aralığı, muhtar görüşmesi vb."></textarea>
    </div>

    <div class="grid3">
      <button class="btn" onclick="stepItem(-1)">← Önceki (P)</button>
      <button class="btn primary" onclick="saveCurrent(true)">Kaydet & İleri</button>
      <button class="btn" onclick="stepItem(1)">Sonraki (N) →</button>
    </div>
    <div id="saveMsg" class="status-msg"></div>
    <div class="hint-box">
      Kör protokol aktif: Bu arayüzde hiçbir model skoru, eski etiket veya ipucu bulunmaz. Camgöbeği kesikli çizgi en yakın OSM yol noktasından parsele bakan açıyı gösterir.
    </div>
  </section>
</div>

<script id="queue-data" type="application/json">__GEOJSON_DATA__</script>
<script id="sightlines-data" type="application/json">__SIGHTLINES_DATA__</script>
<script id="pano-data" type="application/json">__PANO_DATA__</script>
<script>
const STORAGE_KEY = 'urla_blind_verify_2026_v1';
const TODAY = '__TODAY__';
const QUEUE = JSON.parse(document.getElementById('queue-data').textContent);
const SIGHTLINES = JSON.parse(document.getElementById('sightlines-data').textContent || '{}');
const PANOS = JSON.parse(document.getElementById('pano-data').textContent || '{}');
const FEATURES = QUEUE.features || [];

let state = {};
try {
  state = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}') || {};
} catch (e) { state = {}; }

let currentCohort = 'dev';
let currentCode = null;

const esriVhr = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  { maxZoom: 20, attribution: 'Esri World Imagery' }
);
const googleSat = L.tileLayer(
  'https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
  { maxZoom: 21, attribution: 'Google Satellite' }
);
const osmRef = L.tileLayer(
  'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  { maxZoom: 19, opacity: 0.7, attribution: 'OpenStreetMap (Reference)' }
);

const map = L.map('map', { center: [38.32, 26.76], zoom: 12, layers: [esriVhr] });
L.control.layers(
  { 'Esri World Imagery': esriVhr, 'Google Satellite': googleSat },
  { 'OSM Reference (Yalnız Yardımcı)': osmRef },
  { collapsed: false }
).addTo(map);

const layerGroup = L.layerGroup().addTo(map);
const sightGroup = L.layerGroup().addTo(map);
const layerByCode = {};

function styleFor(f, isSel) {
  const code = f.properties.review_code;
  const done = !!(state[code] && state[code].class);
  const isHoldout = f.properties.split === 'holdout_test';
  return {
    color: isSel ? '#38bdf8' : (isHoldout ? '#ef4444' : (done ? '#22c55e' : '#facc15')),
    weight: isSel ? 4 : 2,
    fillOpacity: isSel ? 0.12 : 0.06,
  };
}

function redrawMapLayers() {
  layerGroup.clearLayers();
  Object.keys(layerByCode).forEach(k => delete layerByCode[k]);
  FEATURES.filter(f => f.properties.split === currentCohort).forEach(f => {
    const code = f.properties.review_code;
    const lyr = L.geoJSON(f, { style: () => styleFor(f, code === currentCode) });
    lyr.on('click', () => selectItem(code));
    lyr.bindTooltip(code, { sticky: true });
    lyr.addTo(layerGroup);
    layerByCode[code] = lyr;
  });
}

function drawSightline(p) {
  sightGroup.clearLayers();
  const s = SIGHTLINES[p.review_code];
  if (!s) return;
  L.polyline([[s.road_lat, s.road_lon], [p.lat, p.lon]], {
    color: '#22d3ee', weight: 3, dashArray: '7,6', opacity: 0.95
  }).addTo(sightGroup);
  L.circleMarker([s.road_lat, s.road_lon], {
    radius: 7, color: '#0f172a', weight: 2, fillColor: '#22d3ee', fillOpacity: 1
  }).bindTooltip(`Yol bakış noktası (${s.road_heading}°, ${s.road_dist_m} m)`).addTo(sightGroup);
}

function cohortItems() {
  return FEATURES.filter(f => f.properties.split === currentCohort);
}

function filteredItems() {
  const mode = document.getElementById('filterMode').value;
  const q = (document.getElementById('searchBox').value || '').trim().toLowerCase();
  return cohortItems().filter(f => {
    const p = f.properties;
    const rec = state[p.review_code];
    const done = !!(rec && rec.class);
    if (mode === 'pending' && done) return false;
    if (mode === 'done' && !done) return false;
    if (q && !(p.review_code.toLowerCase().includes(q) || (p.mahalle || '').toLowerCase().includes(q))) return false;
    return true;
  });
}

function renderProgress() {
  const all = cohortItems();
  const done = all.filter(f => state[f.properties.review_code] && state[f.properties.review_code].class).length;
  const pct = all.length ? Math.round(100 * done / all.length) : 0;
  document.getElementById('progText').textContent = `${done} / ${all.length} tamamlandı`;
  document.getElementById('progPct').textContent = `${pct}%`;
  document.getElementById('progBar').style.width = `${pct}%`;
}

function renderList() {
  renderProgress();
  const box = document.getElementById('itemList');
  box.innerHTML = '';
  filteredItems().forEach(f => {
    const p = f.properties;
    const rec = state[p.review_code] || {};
    const div = document.createElement('div');
    div.className = 'item' + (p.review_code === currentCode ? ' active' : '');
    const badge = rec.class
      ? `<span class="badge ${rec.class === 'belirsiz' ? 'unc' : 'done'}">${rec.class}</span>`
      : `<span class="badge">bekliyor</span>`;
    div.innerHTML = `<div><strong>${p.review_code}</strong><div class="sub">${p.mahalle} · ${Number(p.area_ha).toFixed(2)} ha</div></div>${badge}`;
    div.onclick = () => selectItem(p.review_code);
    box.appendChild(div);
  });
}

function updateExtLinks(p) {
  const box = document.getElementById('extLinks');
  const s = SIGHTLINES[p.review_code];
  const gEarth = `https://earth.google.com/web/@${p.lat},${p.lon},60a,350d,35y,0h,0t,0r`;
  const gSv = s
    ? `https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${s.road_lat},${s.road_lon}&heading=${s.road_heading}&pitch=0&fov=80`
    : `https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${p.lat},${p.lon}`;
  const svLbl = s ? 'Street View (Tarlaya Bak)' : 'Street View';
  const yxLat = s ? s.road_lat : p.lat;
  const yxLon = s ? s.road_lon : p.lon;
  const hgm = `https://kure.harita.gov.tr/`;
  const yandex = `https://yandex.com.tr/maps/?ll=${yxLon}%2C${yxLat}&z=17&l=sat%2Csta`;
  const mapillary = `https://www.mapillary.com/app/?lat=${yxLat}&lng=${yxLon}&z=17`;
  box.innerHTML = [
    `<a href="${gEarth}" target="_blank" rel="noopener">Google Earth Web</a>`,
    `<a class="${s ? 'sv-lock' : ''}" href="${gSv}" target="_blank" rel="noopener">${svLbl}</a>`,
    `<a href="${hgm}" target="_blank" rel="noopener">HGM Küre</a>`,
    `<a href="${yandex}" target="_blank" rel="noopener">Yandex Panorama</a>`,
    `<a href="${mapillary}" target="_blank" rel="noopener">Mapillary</a>`,
  ].join('');
}

function renderPanos(p) {
  const body = document.getElementById('panoBody');
  const details = document.getElementById('panoDetails');
  const items = PANOS[p.review_code] || [];
  if (!items.length) {
    details.open = false;
    body.innerHTML = 'Bu parsel için indirilmiş açık lisanslı sokak fotoğrafı henüz yok. <code>fetch_mapillary_panos.py --mode fetch</code> ile ekleyebilirsiniz.';
    return;
  }
  const folder = p.split === 'dev' ? 'verification_media/dev' : 'verification_media/holdout_locked';
  details.open = true;
  body.innerHTML = '<div class="pano-grid">' + items.map(it =>
    `<div class="pano-card">` +
      `<a href="${it.viewer_url}" target="_blank" rel="noopener"><img src="${folder}/${it.file}" alt="${it.source}" /></a>` +
      `<div class="pmeta">${it.captured_at} · ${it.heading}° · ${it.dist_m} m<br/><a href="${it.viewer_url}" target="_blank" rel="noopener">${it.source}</a></div>` +
    `</div>`
  ).join('') + '</div>';
}

function fillForm(code) {
  const rec = state[code] || {};
  const lastBy = localStorage.getItem(STORAGE_KEY + '_by') || '';
  document.getElementById('f_class').value = rec.class || '';
  document.getElementById('f_crop_detail').value = rec.crop_detail || '';
  document.getElementById('f_season_year').value = rec.season_year || '2026';
  document.getElementById('f_evidence_type').value = rec.evidence_type || 'goruntu';
  document.getElementById('f_confidence').value = rec.confidence || 'yuksek';
  document.getElementById('f_evidence_date').value = rec.evidence_date || TODAY;
  document.getElementById('f_verified_by').value = rec.verified_by || lastBy;
  document.getElementById('f_evidence_ref').value = rec.evidence_ref || '';
  document.getElementById('f_boundary_status').value = rec.boundary_status || 'tam_uygun';
  document.getElementById('f_perm_research').value = rec.permission_research || 'belirsiz';
  document.getElementById('f_perm_commercial').value = rec.permission_commercial || 'belirsiz';
  document.getElementById('f_notes').value = rec.notes || '';
  document.getElementById('saveMsg').textContent = '';
}

function selectItem(code) {
  const f = FEATURES.find(x => x.properties.review_code === code);
  if (!f) return;
  currentCode = code;
  const p = f.properties;
  const s = SIGHTLINES[code];
  const roadLine = s
    ? `<div class="road-line">Yol: ${s.road_dist_m} m · Bakış: ${s.road_heading}° (${s.road_type})</div>`
    : `<div class="road-line" style="color:#94a3b8;">Yol: 800 m içinde OSM yolu yok</div>`;
  document.getElementById('metaCard').innerHTML =
    `<b>${p.review_code}</b>` +
    `<div>Mahalle: <strong>${p.mahalle}</strong></div>` +
    `<div>Alan: <strong>${Number(p.area_ha).toFixed(2)} ha</strong></div>` +
    `<div>Split: <strong>${p.split}</strong></div>` +
    `<div>Eğitim izni: <strong>${p.training_allowed ? 'evet' : 'HAYIR (TEST)'}</strong></div>` +
    `<div style="grid-column:1/-1;color:#94a3b8;">${p.lat}, ${p.lon}</div>` +
    roadLine;
  fillForm(code);
  updateExtLinks(p);
  renderPanos(p);
  renderList();
  redrawMapLayers();
  drawSightline(p);
  const lyr = layerByCode[code];
  if (lyr) {
    let b = lyr.getBounds();
    if (s && s.road_dist_m <= 250) {
      b = b.extend([s.road_lat, s.road_lon]);
    }
    map.fitBounds(b, { padding: [70, 70], maxZoom: 18 });
  }
}

function saveCurrent(goNext) {
  if (!currentCode) return;
  const by = document.getElementById('f_verified_by').value.trim();
  if (by) localStorage.setItem(STORAGE_KEY + '_by', by);
  const rec = {
    review_code: currentCode,
    class: document.getElementById('f_class').value,
    crop_detail: document.getElementById('f_crop_detail').value.trim(),
    season_year: document.getElementById('f_season_year').value.trim() || '2026',
    evidence_type: document.getElementById('f_evidence_type').value,
    evidence_date: document.getElementById('f_evidence_date').value,
    evidence_ref: document.getElementById('f_evidence_ref').value.trim(),
    confidence: document.getElementById('f_confidence').value,
    verified_by: by,
    notes: document.getElementById('f_notes').value.trim(),
    boundary_status: document.getElementById('f_boundary_status').value,
    permission_research: document.getElementById('f_perm_research').value,
    permission_commercial: document.getElementById('f_perm_commercial').value,
  };
  state[currentCode] = rec;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  document.getElementById('saveMsg').textContent = `Kaydedildi: ${currentCode}`;
  renderList();
  redrawMapLayers();
  if (goNext) stepItem(1);
}

function stepItem(delta) {
  const list = cohortItems();
  if (!list.length) return;
  const idx = list.findIndex(f => f.properties.review_code === currentCode);
  const nextIdx = (idx + delta + list.length) % list.length;
  selectItem(list[nextIdx].properties.review_code);
}

function switchCohort(c) {
  currentCohort = c;
  document.getElementById('tabDev').classList.toggle('active', c === 'dev');
  document.getElementById('tabHoldout').classList.toggle('active', c === 'holdout_test');
  document.getElementById('warningBanner').style.display = (c === 'holdout_test') ? 'block' : 'none';
  const items = cohortItems();
  currentCode = items.length ? items[0].properties.review_code : null;
  redrawMapLayers();
  if (currentCode) selectItem(currentCode);
  else renderList();
}

function csvEsc(v) {
  const s = String(v == null ? '' : v);
  return /[",\\n\\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function exportCSV(splitName) {
  const cols = [
    'field_id', 'class', 'crop_detail', 'season_year', 'evidence_type',
    'evidence_date', 'evidence_ref', 'confidence', 'verified_by', 'notes',
    'boundary_status', 'permission_research', 'permission_commercial'
  ];
  const rows = [cols.join(',')];
  FEATURES.filter(f => f.properties.split === splitName).forEach(f => {
    const code = f.properties.review_code;
    const r = state[code];
    if (!r || !r.class) return;
    const out = { ...r, field_id: code };
    rows.push(cols.map(c => csvEsc(out[c])).join(','));
  });
  const blob = new Blob([rows.join('\\n')], { type: 'text/csv;charset=utf-8;' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = splitName === 'dev' ? 'labels_2026_verified_dev.csv' : 'labels_2026_verified_holdout_test.csv';
  a.click();
}

function exportJSON() {
  const blob = new Blob([JSON.stringify(state, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'urla_blind_verify_backup_2026.json';
  a.click();
}

function importJSON(evt) {
  const file = evt.target.files[0];
  if (!file) return;
  const rd = new FileReader();
  rd.onload = () => {
    try {
      const parsed = JSON.parse(rd.result);
      state = { ...state, ...parsed };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
      renderList();
      redrawMapLayers();
      if (currentCode) fillForm(currentCode);
      document.getElementById('saveMsg').textContent = 'JSON yedeği yüklendi.';
    } catch (e) {
      alert('Geçersiz JSON dosyası: ' + e.message);
    }
  };
  rd.readAsText(file, 'utf-8');
}

document.addEventListener('keydown', e => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes((document.activeElement || {}).tagName)) return;
  if (e.key === 'n' || e.key === 'N') stepItem(1);
  if (e.key === 'p' || e.key === 'P') stepItem(-1);
});

switchCohort('dev');
</script>
</body>
</html>
"""


def _check_no_forbidden(raw_text: str, label: str) -> None:
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in raw_text:
            raise AssertionError(f"Forbidden substring '{bad}' found in {label}!")


def main() -> None:
    if not NEUTRAL_GJ.exists():
        raise FileNotFoundError(f"Run build_blind_queue.py first: {NEUTRAL_GJ}")
    gj_raw = NEUTRAL_GJ.read_text(encoding="utf-8")
    gj = json.loads(gj_raw)

    for feat in gj["features"]:
        keys = set(feat.get("properties", {}).keys())
        extra = keys - ALLOWED_PROP_KEYS
        if extra:
            raise AssertionError(f"Forbidden property keys found in neutral GeoJSON: {extra}")
    _check_no_forbidden(gj_raw, "blind_queue_neutral.geojson")

    sight_raw = SIGHTLINES_JSON.read_text(encoding="utf-8") if SIGHTLINES_JSON.exists() else "{}"
    pano_raw = PANO_INDEX_JSON.read_text(encoding="utf-8") if PANO_INDEX_JSON.exists() else "{}"
    _check_no_forbidden(sight_raw, "road_sightlines.json")
    _check_no_forbidden(pano_raw, "mapillary_index.json")

    html = (
        HTML_TEMPLATE
        .replace("__GEOJSON_DATA__", gj_raw)
        .replace("__SIGHTLINES_DATA__", sight_raw)
        .replace("__PANO_DATA__", pano_raw)
        .replace("__TODAY__", date.today().isoformat())
    )
    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"[wrote] {HTML_OUT} ({HTML_OUT.stat().st_size / 1024:.1f} KB, {len(gj['features'])} features, sightlines={len(json.loads(sight_raw))}, panos={len(json.loads(pano_raw))})")


if __name__ == "__main__":
    main()
