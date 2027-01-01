# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "lightgbm",
#     "numpy",
#     "pandas",
#     "pyproj",
#     "rasterio",
#     "scikit-learn",
#     "torch",
# ]
# ///
"""Yol 5: Sentinel-2 Temporal + AlphaEarth 64-D Fusion Benchmark + Urla Terrain Ablation.

Evaluates on exact BG/ES 2025 parcels (`parcel_series.npz` + `bges_2025_parcels.npz`):
  1. S2-only Parcel TempCNN ([N, 21, 16] calendar-interpolated bands + 6 indices)
  2. Fusion TempCNN + AEF 64-D (dual-branch PyTorch with modality dropout)
  3. Fusion LightGBM (compact S2 summary stats + AEF 64-D)
  4. AEF-only LogReg (parity check vs Yol 2)
  5. Late-Fusion Ensemble (val-weighted convex combo of Fusion TempCNN + AEF LogReg + Fusion LightGBM)

Tasks:
  - A1: BG/ES 3-class (n_test=2,931, BG/ES breakdown, 125 Spanish olives recall)
  - A2: BG/ES 16-group (n_test=3,669/3,676)
  - A3: BG fine vegetables (train count >= 10)
  - A4: Cross-country zero-shot transfer (BG -> ES and ES -> BG, 3-class)
  - C:  Urla 2025 5-fold grouped spatial CV terrain ablation (UNVERIFIED weak labels - rehearsal only):
        AEF 64-D vs AEF 64-D + Terrain (5 bands) + Stability (2024-2025)
        with StandardScaler strictly fit inside each fold.
"""
from __future__ import annotations

import copy
import io
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, jaccard_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DRIVE_BASE = Path("G:/Drive'ım/sentinel-crop-pipeline")
AEF_CACHE = REPO_ROOT / "data" / "aef_cache"
CLMS_CACHE = REPO_ROOT / "data" / "clms_cache"
YOL2_OUT = REPO_ROOT / "experiments" / "yol2_alphaearth" / "outputs"
OUT_DIR = SCRIPT_DIR / "outputs"

DOY = np.arange(20, 330, 15, dtype=np.float32)  # 21 calendar steps
MIN_DATES = 9
BAND_NAMES = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12"]
INDEX_NAMES = ["NDVI", "NDRE", "NDWI", "NDMI", "NBR", "BSI"]
EMB_COLS = [f"A{i:02d}" for i in range(64)]
TERRAIN_COLS = ["elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "tpi_150m"]

CLASSES_3 = ["bag", "zeytinlik_meyvelik", "yillik_tarla_sebze"]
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
GROUPS_16 = [
    "aromatic",
    "berry",
    "cereal",
    "citrus",
    "fallow",
    "forage",
    "grassland",
    "greenhouse",
    "legume",
    "melon_squash",
    "olive",
    "orchard",
    "other_vegetable",
    "summer_field_crop",
    "summer_vegetable",
    "vineyard",
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_calendar(x: np.ndarray, ok: np.ndarray, doy: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Linear interpolation of [N, T, C] on valid dates to DOY (21 steps); ends held constant."""
    out = np.empty((len(x), len(DOY), x.shape[2]), dtype=np.float32)
    t = DOY[None, :, None]
    for s in range(0, len(x), chunk):
        v = ok[s : s + chunk]
        d = doy[s : s + chunk].astype(np.float32)
        early = np.where(v, d, -1e6)[:, None, :]
        late = np.where(v, d, 1e6)[:, None, :]
        lo = np.where(early <= t, early, -1e6).argmax(axis=2)
        hi = np.where(late >= t, late, 1e6).argmin(axis=2)
        r = np.arange(len(v))[:, None]
        no_lo = ~(v[r, lo] & (d[r, lo] <= t[..., 0]))
        no_hi = ~(v[r, hi] & (d[r, hi] >= t[..., 0]))
        lo = np.where(no_lo, hi, lo)
        hi = np.where(no_hi, lo, hi)
        a, b = d[r, lo], d[r, hi]
        w = np.where(b > a, (t[..., 0] - a) / np.maximum(b - a, 1.0), 0.0)[..., None].astype(np.float32)
        c = x[s : s + chunk].astype(np.float32)
        out[s : s + chunk] = c[r, lo] * (1.0 - w) + c[r, hi] * w
    return out


def build_s2_tensor_and_stats(s2: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns S2 temporal tensor [N, 21, 16] and compact tabular stats [N, 82]."""
    bands = [str(b) for b in s2["bands"]]
    bi = {b: bands.index(b) for b in bands}
    med = s2["med"]
    have = s2["have"]
    doy = s2["doy"]
    cal = to_calendar(med, have, doy)
    refl = np.clip(cal / 10000.0, 0.0, 1.5).astype(np.float32)

    def nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return ((a - b) / np.maximum(a + b, 1e-6)).astype(np.float32)

    b02 = refl[..., bi["B02"]]
    b03 = refl[..., bi["B03"]]
    b04 = refl[..., bi["B04"]]
    b05 = refl[..., bi["B05"]]
    b08 = refl[..., bi["B08"]]
    b8a = refl[..., bi["B8A"]]
    b11 = refl[..., bi["B11"]]
    b12 = refl[..., bi["B12"]]

    ndvi = nd(b08, b04)
    ndre = nd(b8a, b05)
    ndwi = nd(b03, b08)
    ndmi = nd(b08, b11)
    nbr = nd(b08, b12)
    bsi = nd(b11 + b04, b08 + b02)

    idx_stack = np.stack([ndvi, ndre, ndwi, ndmi, nbr, bsi], axis=-1)
    ts16 = np.concatenate([refl, idx_stack], axis=-1).astype(np.float32)
    ts16 = np.nan_to_num(ts16, nan=0.0, posinf=1.5, neginf=-1.5)

    # Compact tabular summary stats:
    # 6 indices * 7 stats (min, p25, median, p75, max, amp, argmax_doy_norm) = 42
    # 10 bands * 4 stats (p25, median, p75, amp) = 40 -> total = 82
    feats = []
    for k in range(idx_stack.shape[2]):
        ch = idx_stack[..., k]
        mn = ch.min(axis=1)
        p25, p50, p75 = np.percentile(ch, [25, 50, 75], axis=1)
        mx = ch.max(axis=1)
        amp = mx - mn
        amax = (ch.argmax(axis=1).astype(np.float32) / max(len(DOY) - 1, 1))
        feats.extend([mn, p25, p50, p75, mx, amp, amax])
    for k in range(refl.shape[2]):
        ch = refl[..., k]
        p25, p50, p75 = np.percentile(ch, [25, 50, 75], axis=1)
        amp = ch.max(axis=1) - ch.min(axis=1)
        feats.extend([p25, p50, p75, amp])
    tab = np.stack(feats, axis=1).astype(np.float32)
    tab = np.nan_to_num(tab, nan=0.0, posinf=1.5, neginf=-1.5)
    return ts16, tab


class ParcelTempCNN(nn.Module):
    def __init__(self, in_ch: int = 16, n_classes: int = 3, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, n_classes),
        )

    def encode(self, x_ts: torch.Tensor) -> torch.Tensor:
        # x_ts: [B, T, C] -> [B, C, T]
        h = self.conv(x_ts.transpose(1, 2))
        return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)

    def forward(self, x_ts: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x_ts))


class DualBranchFusion(nn.Module):
    def __init__(
        self,
        in_ch: int = 16,
        aef_dim: int = 64,
        n_classes: int = 3,
        hidden: int = 64,
        dropout: float = 0.3,
        mod_drop: float = 0.10,
    ):
        super().__init__()
        self.mod_drop = mod_drop
        self.s2_enc = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.aef_enc = nn.Sequential(
            nn.LayerNorm(aef_dim),
            nn.Linear(aef_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2 + 64),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2 + 64, 96),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(96, n_classes),
        )

    def forward(self, x_ts: torch.Tensor, x_aef: torch.Tensor) -> torch.Tensor:
        hs = self.s2_enc(x_ts.transpose(1, 2))
        zs = torch.cat([hs.mean(dim=2), hs.amax(dim=2)], dim=1)
        za = self.aef_enc(x_aef)
        if self.training and self.mod_drop > 0.0:
            # Drop S2 branch on mod_drop/2 samples, AEF branch on mod_drop/2 samples
            u = torch.rand(x_ts.size(0), device=x_ts.device)
            keep_s2 = (u >= self.mod_drop * 0.5).float().unsqueeze(1)
            keep_aef = ((u < self.mod_drop * 0.5) | (u >= self.mod_drop)).float().unsqueeze(1)
            zs = zs * keep_s2
            za = za * keep_aef
        return self.head(torch.cat([zs, za], dim=1))


def augment_ts(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    s = int(torch.randint(-1, 2, (1,), generator=gen).item())
    if s != 0:
        x = torch.roll(x, s, dims=1)
        if s > 0:
            x[:, 0] = x[:, 1]
        else:
            x[:, -1] = x[:, -2]
    gain = 1.0 + 0.08 * torch.randn((x.size(0), 1, 1), generator=gen)
    noise = 0.04 * torch.randn(x.shape, generator=gen)
    return x * gain + noise


def class_weights_sqrt(y: np.ndarray, n_classes: int) -> torch.Tensor:
    cnt = np.bincount(y, minlength=n_classes).astype(np.float32)
    w = np.where(cnt > 0, (cnt.sum() / (n_classes * np.maximum(cnt, 1.0))) ** 0.5, 0.0)
    return torch.tensor(w, dtype=torch.float32)


def fit_tempcnn_model(
    X_ts_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ts_va: np.ndarray,
    y_va: np.ndarray,
    n_classes: int,
    X_aef_tr: np.ndarray | None = None,
    X_aef_va: np.ndarray | None = None,
    epochs: int = 55,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    seed: int = 42,
    tag: str = "",
) -> tuple[nn.Module, np.ndarray, np.ndarray, float, int]:
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    mean = X_ts_tr.mean(axis=(0, 1), keepdims=True)
    std = X_ts_tr.std(axis=(0, 1), keepdims=True) + 1e-6

    xt = torch.from_numpy(((X_ts_tr - mean) / std).astype(np.float32))
    xv = torch.from_numpy(((X_ts_va - mean) / std).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.int64))
    is_fusion = X_aef_tr is not None and X_aef_va is not None
    if is_fusion:
        at = torch.from_numpy(X_aef_tr.astype(np.float32))
        av = torch.from_numpy(X_aef_va.astype(np.float32))
        model: nn.Module = DualBranchFusion(in_ch=X_ts_tr.shape[2], aef_dim=X_aef_tr.shape[1], n_classes=n_classes)
    else:
        model = ParcelTempCNN(in_ch=X_ts_tr.shape[2], n_classes=n_classes)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights_sqrt(y_tr, n_classes), label_smoothing=0.05)

    val_labels = [int(c) for c in range(n_classes) if (y_va == c).any()]
    best_f1, best_ep, best_state = -1.0, 0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 4:
                continue
            bx = augment_ts(xt[idx], gen)
            opt.zero_grad()
            logits = model(bx, at[idx]) if is_fusion else model(bx)
            loss = loss_fn(logits, yt[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {tag} epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pv = F.softmax(model(xv, av) if is_fusion else model(xv), dim=1).numpy()
        f1 = float(f1_score(y_va, pv.argmax(axis=1), labels=val_labels, average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    print(f"    [{tag}] best_val_macroF1={best_f1:.4f} @ ep {best_ep}/{epochs} ({time.time()-t0:.1f}s)", flush=True)
    return model, mean, std, best_f1, best_ep


def predict_nn(
    model: nn.Module,
    X_ts: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    X_aef: np.ndarray | None = None,
    batch_size: int = 2048,
) -> np.ndarray:
    model.eval()
    xs = torch.from_numpy(((X_ts - mean) / std).astype(np.float32))
    out = []
    with torch.no_grad():
        for i in range(0, len(xs), batch_size):
            if X_aef is not None:
                xa = torch.from_numpy(X_aef[i : i + batch_size].astype(np.float32))
                logits = model(xs[i : i + batch_size], xa)
            else:
                logits = model(xs[i : i + batch_size])
            out.append(F.softmax(logits, dim=1).numpy())
    return np.concatenate(out, axis=0)


def fit_logreg_tuned(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> tuple[LogisticRegression, float]:
    val_labels = sorted(set(y_va.tolist()))
    best_s, best_m, best_c = -1.0, None, 1.0
    for c in (0.3, 1.0, 3.0, 10.0, 30.0):
        m = LogisticRegression(C=c, max_iter=1500, class_weight="balanced", random_state=42)
        m.fit(X_tr, y_tr)
        sc = float(f1_score(y_va, m.predict(X_va), labels=val_labels, average="macro", zero_division=0))
        if sc > best_s:
            best_s, best_m, best_c = sc, m, c
    return best_m, best_c


def fit_lgbm(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, n_classes: int, seed: int = 42) -> lgb.LGBMClassifier:
    kwargs = dict(
        n_estimators=700,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.75,
        subsample=0.8,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    mdl = lgb.LGBMClassifier(objective="binary", **kwargs) if n_classes == 2 else lgb.LGBMClassifier(objective="multiclass", num_class=n_classes, **kwargs)
    mdl.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    return mdl


def align_proba(probs: np.ndarray, classes_present: np.ndarray, n_classes: int) -> np.ndarray:
    full = np.zeros((len(probs), n_classes), dtype=np.float32)
    for j, c in enumerate(classes_present):
        full[:, int(c)] = probs[:, j]
    return full


def tune_ensemble_weights(
    p_va_list: list[np.ndarray],
    y_va: np.ndarray,
    n_classes: int,
) -> tuple[list[float], float]:
    val_labels = [int(c) for c in range(n_classes) if (y_va == c).any()]
    best_w = [1.0 / len(p_va_list)] * len(p_va_list)
    best_f1 = -1.0
    step = 0.1
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for w0 in grid:
        for w1 in grid:
            w2 = 1.0 - w0 - w1
            if w2 < -1e-9:
                continue
            w2 = max(0.0, w2)
            p = w0 * p_va_list[0] + w1 * p_va_list[1] + w2 * p_va_list[2]
            sc = float(f1_score(y_va, p.argmax(axis=1), labels=val_labels, average="macro", zero_division=0))
            if sc > best_f1:
                best_f1 = sc
                best_w = [round(float(w0), 2), round(float(w1), 2), round(float(w2), 2)]
    return best_w, round(best_f1, 4)


def window_bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, windows: np.ndarray, n_classes: int, n_boot: int = 1000, seed: int = 42) -> list[float]:
    uniq = np.unique(windows)
    idx_by_w = [np.flatnonzero(windows == w) for w in uniq]
    rng = np.random.default_rng(seed)
    labels = list(range(n_classes))
    scores = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        sel = np.concatenate([idx_by_w[d] for d in draw])
        present = [c for c in labels if (y_true[sel] == c).any()]
        scores.append(float(f1_score(y_true[sel], y_pred[sel], labels=present, average="macro", zero_division=0)))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], windows: np.ndarray | None = None) -> dict:
    n_c = len(class_names)
    labels = list(range(n_c))
    f1s = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    ious = jaccard_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    present = [c for c in labels if (y_true == c).any()]
    out = {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(np.mean([f1s[c] for c in present])) if present else float("nan"), 4),
        "macro_iou": round(float(np.mean([ious[c] for c in present])) if present else float("nan"), 4),
        "per_class_f1": {class_names[c]: (round(float(f1s[c]), 4) if (y_true == c).any() else None) for c in labels},
        "support": {class_names[c]: int((y_true == c).sum()) for c in labels},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if windows is not None:
        out["macro_f1_ci95_window"] = window_bootstrap_ci(y_true, y_pred, windows, n_c)
    return out


def sample_urla_terrain_for_masks() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach exact polygon-median 5-band terrain features to Urla v1 (171) & v2 (324) CSVs."""
    terrain_path = CLMS_CACHE / "urla_terrain_10m.tif"
    df_v1 = pd.read_csv(YOL2_OUT / "urla_v1_aef_2025.csv")
    df_v2 = pd.read_csv(YOL2_OUT / "urla_v2_aef_2025.csv")

    with rasterio.open(terrain_path) as t_ds:
        terr = t_ds.read()  # (5, H, W)
        tr = t_ds.transform
        res = abs(tr.a)
        th, tw = t_ds.height, t_ds.width

    def reduce_by_id_grid(id_grid_ov: np.ndarray, n_ids: int) -> np.ndarray:
        out = np.full((n_ids, 5), np.nan, dtype=np.float32)
        flat_id = id_grid_ov.ravel()
        valid_id = flat_id >= 0
        if not valid_id.any():
            return out
        f_ids = flat_id[valid_id]
        f_vals = [terr[b, dr0:dr1, dc0:dc1].ravel()[valid_id] for b in range(5)]
        for i in np.unique(f_ids):
            if i < 0 or i >= n_ids:
                continue
            m = f_ids == i
            for b in range(5):
                v = f_vals[b][m]
                v = v[np.isfinite(v)]
                if len(v):
                    out[i, b] = float(np.median(v))
        return out

    # v1 mask alignment
    alan_tif = DRIVE_BASE / "labels/urla_v1/alan_no_v1.tif"
    alan_json = json.loads((DRIVE_BASE / "labels/urla_v1/alan_no_v1.json").read_text(encoding="utf-8"))
    id_to_idx = {str(v): int(k) for k, v in alan_json.items()}
    with rasterio.open(alan_tif) as ds:
        col_off = int(round((ds.transform.c - tr.c) / res))
        row_off = int(round((tr.f - ds.transform.f) / res))
        mh, mw = ds.shape
        alan_arr = ds.read(1)
    sr0, sc0 = max(0, -row_off), max(0, -col_off)
    sr1, sc1 = min(mh, th - row_off), min(mw, tw - col_off)
    dr0, dc0 = max(0, row_off), max(0, col_off)
    dr1, dc1 = dr0 + (sr1 - sr0), dc0 + (sc1 - sc0)

    n_alan = max(id_to_idx.values()) + 1
    t_alan = reduce_by_id_grid(alan_arr[sr0:sr1, sc0:sc1], n_alan)
    v1_terr = np.full((len(df_v1), 5), np.nan, dtype=np.float32)
    for idx, fid in enumerate(df_v1["field_id"].astype(str)):
        aid = id_to_idx.get(fid, -1)
        if aid >= 0:
            v1_terr[idx] = t_alan[aid]
    for b, col in enumerate(TERRAIN_COLS):
        df_v1[col] = v1_terr[:, b]

    # v2 mask alignment
    v2_mask_tif = DRIVE_BASE / "labels/urla_v2/sinif_maskesi_v2.tif"
    with rasterio.open(v2_mask_tif) as ds:
        m2h, m2w = ds.shape
    with zipfile.ZipFile(DRIVE_BASE / "datasets/urla_v2/patches.npz") as zf:
        fp_arr = np.load(io.BytesIO(zf.read("field.npy")), allow_pickle=False)
        org_arr = np.load(io.BytesIO(zf.read("origin.npy")), allow_pickle=False)
        fids_v2 = [str(x) for x in np.load(io.BytesIO(zf.read("field_ids.npy")), allow_pickle=False)]
    v2_id_grid = np.full((m2h, m2w), -1, dtype=np.int32)
    for pi in range(len(org_arr)):
        pr, pc = int(org_arr[pi, 0]), int(org_arr[pi, 1])
        fp = fp_arr[pi]
        eh, ew = min(128, m2h - pr), min(128, m2w - pc)
        sub_sel = fp[:eh, :ew] >= 0
        sl = v2_id_grid[pr : pr + eh, pc : pc + ew]
        sl[sub_sel] = fp[:eh, :ew][sub_sel]
        v2_id_grid[pr : pr + eh, pc : pc + ew] = sl
    t_v2_arr = reduce_by_id_grid(v2_id_grid[sr0:sr1, sc0:sc1], len(fids_v2))
    v2_map = {fid: i for i, fid in enumerate(fids_v2)}
    v2_terr = np.full((len(df_v2), 5), np.nan, dtype=np.float32)
    for idx, fid in enumerate(df_v2["field_id"].astype(str)):
        vi = v2_map.get(fid, -1)
        if vi >= 0:
            v2_terr[idx] = t_v2_arr[vi]
    for b, col in enumerate(TERRAIN_COLS):
        df_v2[col] = v2_terr[:, b]

    return df_v1, df_v2


def run_urla_cv_ablation(df: pd.DataFrame, class_col: str, feature_sets: dict[str, list[str]], label: str) -> dict:
    """5-fold grouped spatial CV with StandardScaler strictly inside each fold."""
    df_ok = df[df["valid_px"] > 0].copy().reset_index(drop=True)
    classes = sorted(df_ok[class_col].unique().tolist())
    cmap = {c: i for i, c in enumerate(classes)}
    y = np.array([cmap[c] for c in df_ok[class_col]], dtype=np.int64)
    folds = df_ok["fold"].values.astype(int)
    uniq_folds = sorted(np.unique(folds).tolist())
    out = {"label": label, "status": "UNVERIFIED weak labels - rehearsal only", "n": int(len(df_ok)), "classes": classes, "results": {}}

    for fset_name, cols in feature_sets.items():
        X_raw = df_ok[cols].values.astype(np.float32)
        # Check NaN count
        res_f = {}
        for mname in ("logreg", "lgbm"):
            preds = np.full(len(df_ok), -1, dtype=np.int64)
            for fd in uniq_folds:
                tr = folds != fd
                te = folds == fd
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                Xtr, Xte = X_raw[tr].copy(), X_raw[te].copy()
                # Impute rare NaNs strictly from train median inside fold
                med = np.nanmedian(Xtr, axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                Xtr = np.where(np.isfinite(Xtr), Xtr, med)
                Xte = np.where(np.isfinite(Xte), Xte, med)
                if fset_name != "AEF_64":
                    scaler = StandardScaler()
                    Xtr = scaler.fit_transform(Xtr)
                    Xte = scaler.transform(Xte)
                if mname == "logreg":
                    mdl = LogisticRegression(C=3.0, max_iter=1500, class_weight="balanced", random_state=42)
                    mdl.fit(Xtr, y[tr])
                    preds[te] = mdl.predict(Xte)
                else:
                    mdl = lgb.LGBMClassifier(
                        objective="multiclass" if len(classes) > 2 else "binary",
                        num_class=len(classes) if len(classes) > 2 else None,
                        n_estimators=250,
                        learning_rate=0.05,
                        num_leaves=15,
                        min_child_samples=5,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                        verbose=-1,
                    )
                    mdl.fit(Xtr, y[tr])
                    preds[te] = mdl.predict(Xte)
            ok_p = preds >= 0
            md = metrics_dict(y[ok_p], preds[ok_p], classes)
            res_f[mname] = md
            zeyt_f1 = md["per_class_f1"].get("zeytinlik_meyvelik")
            print(f"  [{label}] {fset_name:24s} | {mname:6s}: macro_F1={md['macro_f1']:.4f} acc={md['accuracy']:.4f} zeyt={zeyt_f1}", flush=True)
        out["results"][fset_name] = res_f
    return out


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(42)

    print("Loading BG/ES 2025 S2 parcel_series.npz + bges_2025_parcels.npz...", flush=True)
    s2_npz = np.load(DRIVE_BASE / "datasets/pilot_2025/table_v1/parcel_series.npz", allow_pickle=True)
    aef_npz = np.load(AEF_CACHE / "bges_2025_parcels.npz", allow_pickle=True)
    assert np.array_equal(s2_npz["sample_id"], aef_npz["sample_id"]), "sample_id mismatch!"

    emb = aef_npz["emb"].astype(np.float32)
    split = np.array([str(x) for x in aef_npz["split"]])
    win = np.array([str(x) for x in aef_npz["window"]])
    group = np.array([str(x) for x in aef_npz["group"]])
    crop = np.array([str(x) for x in aef_npz["crop"]])
    country = np.array([w[:2] for w in win])
    have_cnt = s2_npz["have"].sum(axis=1)
    ok = np.isfinite(emb).all(axis=1) & (aef_npz["valid_px"] > 0) & (have_cnt >= MIN_DATES)
    print(f"Matched parcels: total={len(ok)}, valid(AEF & S2>=9)={int(ok.sum())}", flush=True)

    print("Building calendar-interpolated S2 [N, 21, 16] tensor & 82-D stats...", flush=True)
    t0 = time.time()
    ts16, s2_tab = build_s2_tensor_and_stats(s2_npz)
    fusion_tab = np.concatenate([emb, s2_tab], axis=1).astype(np.float32)
    print(f"  Built ts16={ts16.shape}, s2_tab={s2_tab.shape}, fusion_tab={fusion_tab.shape} in {time.time()-t0:.1f}s", flush=True)

    results: dict = {
        "data": {
            "n_matched": int(len(ok)),
            "n_valid": int(ok.sum()),
            "doy_steps": len(DOY),
            "s2_channels": BAND_NAMES + INDEX_NAMES,
            "s2_stat_dim": int(s2_tab.shape[1]),
            "aef_dim": int(emb.shape[1]),
        },
        "suite_a": {},
        "suite_c_urla_ablation": {},
    }

    # ============================================================
    # A1: BG/ES 3-class (exact n_test=2,931, 125 Spanish olives)
    # ============================================================
    y3 = np.array([GROUP_3.get(g, -1) for g in group], dtype=np.int64)
    m3 = ok & (y3 >= 0)
    tr3 = m3 & (split == "train")
    va3 = m3 & (split == "val")
    te3 = m3 & (split == "test")
    ol_in_te = (country[te3] == "ES") & (group[te3] == "olive")
    bg_in_te = country[te3] == "BG"
    es_in_te = country[te3] == "ES"
    print(f"\n=== A1: BG/ES 3-class (tr={tr3.sum()}, va={va3.sum()}, te={te3.sum()}, ES_olive={ol_in_te.sum()}) ===", flush=True)

    lr3, best_c3 = fit_logreg_tuned(emb[tr3], y3[tr3], emb[va3], y3[va3])
    p_va_lr3 = lr3.predict_proba(emb[va3])
    p_te_lr3 = lr3.predict_proba(emb[te3])

    lgb3 = fit_lgbm(fusion_tab[tr3], y3[tr3], fusion_tab[va3], y3[va3], n_classes=3)
    p_va_lgb3 = lgb3.predict_proba(fusion_tab[va3])
    p_te_lgb3 = lgb3.predict_proba(fusion_tab[te3])

    s2_mdl3, s2_mu3, s2_sd3, _, ep_s2_3 = fit_tempcnn_model(
        ts16[tr3], y3[tr3], ts16[va3], y3[va3], 3, epochs=55, batch_size=256, tag="3cls-S2-TempCNN"
    )
    p_va_s2_3 = predict_nn(s2_mdl3, ts16[va3], s2_mu3, s2_sd3)
    p_te_s2_3 = predict_nn(s2_mdl3, ts16[te3], s2_mu3, s2_sd3)

    fu_mdl3, fu_mu3, fu_sd3, _, ep_fu_3 = fit_tempcnn_model(
        ts16[tr3], y3[tr3], ts16[va3], y3[va3], 3,
        X_aef_tr=emb[tr3], X_aef_va=emb[va3], epochs=55, batch_size=256, tag="3cls-Fusion-TempCNN+AEF"
    )
    p_va_fu_3 = predict_nn(fu_mdl3, ts16[va3], fu_mu3, fu_sd3, X_aef=emb[va3])
    p_te_fu_3 = predict_nn(fu_mdl3, ts16[te3], fu_mu3, fu_sd3, X_aef=emb[te3])

    w3, w3_val_f1 = tune_ensemble_weights([p_va_fu_3, p_va_lr3, p_va_lgb3], y3[va3], 3)
    p_te_ens3 = w3[0] * p_te_fu_3 + w3[1] * p_te_lr3 + w3[2] * p_te_lgb3

    res_a1 = {}
    for name, proba in [
        ("aef_logreg", p_te_lr3),
        ("s2_tempcnn", p_te_s2_3),
        ("fusion_tempcnn_aef", p_te_fu_3),
        ("fusion_lgbm", p_te_lgb3),
        ("late_fusion_ens", p_te_ens3),
    ]:
        pred = proba.argmax(axis=1)
        md = metrics_dict(y3[te3], pred, CLASSES_3, windows=win[te3])
        md["bg_only_macro_f1"] = metrics_dict(y3[te3][bg_in_te], pred[bg_in_te], CLASSES_3)["macro_f1"]
        md["es_only_macro_f1"] = metrics_dict(y3[te3][es_in_te], pred[es_in_te], CLASSES_3)["macro_f1"]
        ol_pred = pred[ol_in_te]
        ol_counts = {CLASSES_3[c]: int((ol_pred == c).sum()) for c in range(3)}
        md["spanish_olive_125"] = {
            "n": int(ol_in_te.sum()),
            "recall": round(float(ol_counts["zeytinlik_meyvelik"] / max(int(ol_in_te.sum()), 1)), 4),
            "predicted_counts": ol_counts,
        }
        if name == "late_fusion_ens":
            md["val_weights_fu_lr_lgb"] = w3
            md["val_macro_f1"] = w3_val_f1
        elif name == "aef_logreg":
            md["best_C"] = best_c3
        elif name == "s2_tempcnn":
            md["best_epoch"] = ep_s2_3
        elif name == "fusion_tempcnn_aef":
            md["best_epoch"] = ep_fu_3
        res_a1[name] = md
        print(
            f"  [3-cls] {name:19s}: macro_F1={md['macro_f1']:.4f} CI={md['macro_f1_ci95_window']} "
            f"acc={md['accuracy']:.4f} BG={md['bg_only_macro_f1']:.3f} ES={md['es_only_macro_f1']:.3f} "
            f"bag={md['per_class_f1']['bag']:.3f} zm={md['per_class_f1']['zeytinlik_meyvelik']:.3f} "
            f"yl={md['per_class_f1']['yillik_tarla_sebze']:.3f} | ol={ol_counts['zeytinlik_meyvelik']}/{int(ol_in_te.sum())}",
            flush=True,
        )
    results["suite_a"]["bges_3class"] = res_a1

    # ============================================================
    # A2: BG/ES 16-group (exact match vs Yol 2 & TempCNN 0.558)
    # ============================================================
    g16_map = {g: i for i, g in enumerate(GROUPS_16)}
    y16 = np.array([g16_map.get(g, -1) for g in group], dtype=np.int64)
    m16 = ok & (y16 >= 0)
    tr16 = m16 & (split == "train")
    va16 = m16 & (split == "val")
    te16 = m16 & (split == "test")
    print(f"\n=== A2: BG/ES 16-group (tr={tr16.sum()}, va={va16.sum()}, te={te16.sum()}) ===", flush=True)

    lr16, _ = fit_logreg_tuned(emb[tr16], y16[tr16], emb[va16], y16[va16])
    p_va_lr16 = align_proba(lr16.predict_proba(emb[va16]), lr16.classes_, 16)
    p_te_lr16 = align_proba(lr16.predict_proba(emb[te16]), lr16.classes_, 16)

    lgb16 = fit_lgbm(fusion_tab[tr16], y16[tr16], fusion_tab[va16], y16[va16], n_classes=16)
    p_va_lgb16 = align_proba(lgb16.predict_proba(fusion_tab[va16]), lgb16.classes_, 16)
    p_te_lgb16 = align_proba(lgb16.predict_proba(fusion_tab[te16]), lgb16.classes_, 16)

    s2_mdl16, s2_mu16, s2_sd16, _, _ = fit_tempcnn_model(
        ts16[tr16], y16[tr16], ts16[va16], y16[va16], 16, epochs=60, batch_size=256, tag="16grp-S2-TempCNN"
    )
    p_va_s2_16 = predict_nn(s2_mdl16, ts16[va16], s2_mu16, s2_sd16)
    p_te_s2_16 = predict_nn(s2_mdl16, ts16[te16], s2_mu16, s2_sd16)

    fu_mdl16, fu_mu16, fu_sd16, _, _ = fit_tempcnn_model(
        ts16[tr16], y16[tr16], ts16[va16], y16[va16], 16,
        X_aef_tr=emb[tr16], X_aef_va=emb[va16], epochs=60, batch_size=256, tag="16grp-Fusion-TempCNN+AEF"
    )
    p_va_fu_16 = predict_nn(fu_mdl16, ts16[va16], fu_mu16, fu_sd16, X_aef=emb[va16])
    p_te_fu_16 = predict_nn(fu_mdl16, ts16[te16], fu_mu16, fu_sd16, X_aef=emb[te16])

    w16, w16_val_f1 = tune_ensemble_weights([p_va_fu_16, p_va_lr16, p_va_lgb16], y16[va16], 16)
    p_te_ens16 = w16[0] * p_te_fu_16 + w16[1] * p_te_lr16 + w16[2] * p_te_lgb16

    res_a2 = {}
    for name, proba in [
        ("aef_logreg", p_te_lr16),
        ("s2_tempcnn", p_te_s2_16),
        ("fusion_tempcnn_aef", p_te_fu_16),
        ("fusion_lgbm", p_te_lgb16),
        ("late_fusion_ens", p_te_ens16),
    ]:
        md = metrics_dict(y16[te16], proba.argmax(axis=1), GROUPS_16, windows=win[te16])
        if name == "late_fusion_ens":
            md["val_weights_fu_lr_lgb"] = w16
            md["val_macro_f1"] = w16_val_f1
        res_a2[name] = md
        pf = md["per_class_f1"]
        print(
            f"  [16grp] {name:19s}: macro_F1={md['macro_f1']:.4f} CI={md['macro_f1_ci95_window']} acc={md['accuracy']:.4f} "
            f"| ol={pf['olive']} vin={pf['vineyard']} orc={pf['orchard']} cit={pf['citrus']} gh={pf['greenhouse']} sv={pf['summer_vegetable']}",
            flush=True,
        )
    results["suite_a"]["bges_16group"] = res_a2

    # ============================================================
    # A3: BG fine vegetables / crops (train >= 10)
    # ============================================================
    bg_tr = ok & (country == "BG") & (split == "train")
    bg_va = ok & (country == "BG") & (split == "val")
    bg_te = ok & (country == "BG") & (split == "test")
    tr_crops, tr_cnt = np.unique(crop[bg_tr], return_counts=True)
    keep_crops = sorted([str(c) for c, n in zip(tr_crops, tr_cnt) if n >= 10])
    cmap = {c: i for i, c in enumerate(keep_crops)}
    yc = np.array([cmap.get(c, -1) for c in crop], dtype=np.int64)
    mtr, mva, mte = bg_tr & (yc >= 0), bg_va & (yc >= 0), bg_te & (yc >= 0)
    n_bg = len(keep_crops)
    print(f"\n=== A3: BG fine crops ({n_bg} cls, tr={mtr.sum()}, va={mva.sum()}, te={mte.sum()}) ===", flush=True)

    lr_bg, _ = fit_logreg_tuned(emb[mtr], yc[mtr], emb[mva], yc[mva])
    p_va_lr_bg = align_proba(lr_bg.predict_proba(emb[mva]), lr_bg.classes_, n_bg)
    p_te_lr_bg = align_proba(lr_bg.predict_proba(emb[mte]), lr_bg.classes_, n_bg)

    lgb_bg = fit_lgbm(fusion_tab[mtr], yc[mtr], fusion_tab[mva], yc[mva], n_classes=n_bg)
    p_va_lgb_bg = align_proba(lgb_bg.predict_proba(fusion_tab[mva]), lgb_bg.classes_, n_bg)
    p_te_lgb_bg = align_proba(lgb_bg.predict_proba(fusion_tab[mte]), lgb_bg.classes_, n_bg)

    fu_bg, fu_mu_bg, fu_sd_bg, _, _ = fit_tempcnn_model(
        ts16[mtr], yc[mtr], ts16[mva], yc[mva], n_bg,
        X_aef_tr=emb[mtr], X_aef_va=emb[mva], epochs=60, batch_size=256, tag="BGfine-Fusion-TempCNN+AEF"
    )
    p_va_fu_bg = predict_nn(fu_bg, ts16[mva], fu_mu_bg, fu_sd_bg, X_aef=emb[mva])
    p_te_fu_bg = predict_nn(fu_bg, ts16[mte], fu_mu_bg, fu_sd_bg, X_aef=emb[mte])

    w_bg, w_bg_vf1 = tune_ensemble_weights([p_va_fu_bg, p_va_lr_bg, p_va_lgb_bg], yc[mva], n_bg)
    p_te_ens_bg = w_bg[0] * p_te_fu_bg + w_bg[1] * p_te_lr_bg + w_bg[2] * p_te_lgb_bg

    focus_crops = [
        "tomato", "pepper", "watermelon", "melon", "eggplant",
        "potato", "sunflower", "winter_wheat", "wheat_unspecified", "vineyard", "peach_nectarine",
    ]
    res_a3 = {}
    for name, proba in [
        ("aef_logreg", p_te_lr_bg),
        ("fusion_tempcnn_aef", p_te_fu_bg),
        ("fusion_lgbm", p_te_lgb_bg),
        ("late_fusion_ens", p_te_ens_bg),
    ]:
        md = metrics_dict(yc[mte], proba.argmax(axis=1), keep_crops)
        res_a3[name] = {
            "n_classes": n_bg,
            "n_test": md["n"],
            "accuracy": md["accuracy"],
            "macro_f1": md["macro_f1"],
            "focus_crops": {c: {"f1": md["per_class_f1"].get(c), "support": md["support"].get(c, 0)} for c in focus_crops if c in md["support"]},
        }
        if name == "late_fusion_ens":
            res_a3[name]["val_weights_fu_lr_lgb"] = w_bg
            res_a3[name]["val_macro_f1"] = w_bg_vf1
        print(f"  [BGfine] {name:19s}: macro_F1={md['macro_f1']:.4f} acc={md['accuracy']:.4f} | tom={res_a3[name]['focus_crops'].get('tomato',{}).get('f1')} pep={res_a3[name]['focus_crops'].get('pepper',{}).get('f1')} wm={res_a3[name]['focus_crops'].get('watermelon',{}).get('f1')}", flush=True)
    results["suite_a"]["bg_fine"] = res_a3

    # ============================================================
    # A4: Cross-Country Zero-Shot Transfer (BG <-> ES, 3 classes)
    # ============================================================
    print("\n=== A4: Cross-Country Zero-Shot Transfer (3 classes) ===", flush=True)
    res_a4 = {}
    for src_c, dst_c in [("BG", "ES"), ("ES", "BG")]:
        m_src_tr = m3 & (country == src_c) & (split == "train")
        m_src_va = m3 & (country == src_c) & (split == "val")
        m_dst = m3 & (country == dst_c)
        key = f"{src_c}_to_{dst_c}"
        print(f"  Direction {key}: src_tr={m_src_tr.sum()}, src_va={m_src_va.sum()}, dst={m_dst.sum()}", flush=True)

        lr_x, _ = fit_logreg_tuned(emb[m_src_tr], y3[m_src_tr], emb[m_src_va], y3[m_src_va])
        p_va_lr_x = lr_x.predict_proba(emb[m_src_va])
        p_dst_lr_x = lr_x.predict_proba(emb[m_dst])

        lgb_x = fit_lgbm(fusion_tab[m_src_tr], y3[m_src_tr], fusion_tab[m_src_va], y3[m_src_va], n_classes=3)
        p_va_lgb_x = lgb_x.predict_proba(fusion_tab[m_src_va])
        p_dst_lgb_x = lgb_x.predict_proba(fusion_tab[m_dst])

        s2_x, s2_mu_x, s2_sd_x, _, _ = fit_tempcnn_model(
            ts16[m_src_tr], y3[m_src_tr], ts16[m_src_va], y3[m_src_va], 3,
            epochs=50, batch_size=256, tag=f"{key}-S2-TempCNN"
        )
        p_dst_s2_x = predict_nn(s2_x, ts16[m_dst], s2_mu_x, s2_sd_x)

        fu_x, fu_mu_x, fu_sd_x, _, _ = fit_tempcnn_model(
            ts16[m_src_tr], y3[m_src_tr], ts16[m_src_va], y3[m_src_va], 3,
            X_aef_tr=emb[m_src_tr], X_aef_va=emb[m_src_va], epochs=50, batch_size=256, tag=f"{key}-Fusion-TempCNN+AEF"
        )
        p_va_fu_x = predict_nn(fu_x, ts16[m_src_va], fu_mu_x, fu_sd_x, X_aef=emb[m_src_va])
        p_dst_fu_x = predict_nn(fu_x, ts16[m_dst], fu_mu_x, fu_sd_x, X_aef=emb[m_dst])

        wx, wx_vf1 = tune_ensemble_weights([p_va_fu_x, p_va_lr_x, p_va_lgb_x], y3[m_src_va], 3)
        p_dst_ens_x = wx[0] * p_dst_fu_x + wx[1] * p_dst_lr_x + wx[2] * p_dst_lgb_x

        res_a4[key] = {}
        for name, proba in [
            ("aef_logreg", p_dst_lr_x),
            ("s2_tempcnn", p_dst_s2_x),
            ("fusion_tempcnn_aef", p_dst_fu_x),
            ("fusion_lgbm", p_dst_lgb_x),
            ("late_fusion_ens", p_dst_ens_x),
        ]:
            md = metrics_dict(y3[m_dst], proba.argmax(axis=1), CLASSES_3, windows=win[m_dst])
            if name == "late_fusion_ens":
                md["val_weights_fu_lr_lgb"] = wx
                md["val_macro_f1"] = wx_vf1
            res_a4[key][name] = md
            print(
                f"    [{key}] {name:19s}: macro_F1={md['macro_f1']:.4f} acc={md['accuracy']:.4f} "
                f"bag={md['per_class_f1']['bag']:.3f} zm={md['per_class_f1']['zeytinlik_meyvelik']:.3f} yl={md['per_class_f1']['yillik_tarla_sebze']:.3f}",
                flush=True,
            )
    results["suite_a"]["cross_country_transfer"] = res_a4

    # ============================================================
    # C: Urla 2025 Terrain Ablation (UNVERIFIED weak labels - rehearsal only)
    # ============================================================
    print("\n=== C: Urla 2025 5-Fold Spatial CV Terrain Ablation (UNVERIFIED weak labels) ===", flush=True)
    df_v1, df_v2 = sample_urla_terrain_for_masks()
    print(f"  v1 terrain valid: {int(df_v1['elevation_m'].notna().sum())}/{len(df_v1)} | v2 terrain valid: {int(df_v2['elevation_m'].notna().sum())}/{len(df_v2)}", flush=True)
    fsets = {
        "AEF_64": EMB_COLS,
        "AEF_64_plus_terrain_stab": EMB_COLS + TERRAIN_COLS + ["stability_24_25"],
    }
    results["suite_c_urla_ablation"]["v1_all_171_4cls"] = run_urla_cv_ablation(df_v1, "sinif", fsets, "v1_171_4cls")
    results["suite_c_urla_ablation"]["v1_unet_subset_117_4cls"] = run_urla_cv_ablation(
        df_v1[df_v1["in_unet_eval"] == True].copy(), "sinif", fsets, "v1_117_4cls"
    )
    results["suite_c_urla_ablation"]["v2_all_324_9cls"] = run_urla_cv_ablation(df_v2, "sinif", fsets, "v2_324_9cls")
    results["suite_c_urla_ablation"]["v2_3crop_only"] = run_urla_cv_ablation(
        df_v2[df_v2["sinif"].isin(CLASSES_3)].copy(), "sinif", fsets, "v2_3crop"
    )

    elapsed = round(time.time() - t_start, 1)
    results["elapsed_sec"] = elapsed
    out_json = OUT_DIR / "fusion_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[wrote] {out_json} (elapsed={elapsed}s)", flush=True)

    # Write concise REPORT.md
    a1 = results["suite_a"]["bges_3class"]
    a2 = results["suite_a"]["bges_16group"]
    tr_bges = results["suite_a"]["cross_country_transfer"]["BG_to_ES"]
    tr_esbg = results["suite_a"]["cross_country_transfer"]["ES_to_BG"]
    lines = [
        "# Yol 5: Sentinel-2 Temporal + AlphaEarth 64-D Fusion Benchmark",
        "",
        f"Elapsed: `{elapsed}s` | Exact valid BG/ES parcels (`AEF valid & S2>=9`): `{int(ok.sum())}`",
        "",
        "## A1. BG/ES 3-Class (`n_test=2,931`, `125` Spanish olives)",
        "| Model | Macro F1 | 95% Win Boot CI | Acc | BG F1 | ES F1 | Bağ | Zeyt/Mey | Yıllık | ES Olive Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("aef_logreg", "s2_tempcnn", "fusion_tempcnn_aef", "fusion_lgbm", "late_fusion_ens"):
        m = a1[name]
        pf = m["per_class_f1"]
        ol = m["spanish_olive_125"]
        lines.append(
            f"| `{name}` | **{m['macro_f1']:.4f}** | {m['macro_f1_ci95_window']} | {m['accuracy']:.4f} | "
            f"{m['bg_only_macro_f1']:.3f} | {m['es_only_macro_f1']:.3f} | {pf['bag']:.3f} | "
            f"{pf['zeytinlik_meyvelik']:.3f} | {pf['yillik_tarla_sebze']:.3f} | {ol['predicted_counts']['zeytinlik_meyvelik']}/{ol['n']} ({ol['recall']:.3f}) |"
        )
    lines += [
        "",
        "## A2. BG/ES 16-Group",
        "| Model | Macro F1 | 95% Win Boot CI | Acc | Olive | Vineyard | Orchard | Citrus | Greenhouse |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("aef_logreg", "s2_tempcnn", "fusion_tempcnn_aef", "fusion_lgbm", "late_fusion_ens"):
        m = a2[name]
        pf = m["per_class_f1"]
        lines.append(
            f"| `{name}` | **{m['macro_f1']:.4f}** | {m['macro_f1_ci95_window']} | {m['accuracy']:.4f} | "
            f"{pf['olive']} | {pf['vineyard']} | {pf['orchard']} | {pf['citrus']} | {pf['greenhouse']} |"
        )
    lines += [
        "",
        "## A4. Cross-Country Zero-Shot Transfer (3-Class)",
        "| Direction | Model | Macro F1 | Acc | Bağ | Zeyt/Mey | Yıllık |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dname, ddict in [("BG→ES", tr_bges), ("ES→BG", tr_esbg)]:
        for name in ("aef_logreg", "s2_tempcnn", "fusion_tempcnn_aef", "fusion_lgbm", "late_fusion_ens"):
            m = ddict[name]
            pf = m["per_class_f1"]
            lines.append(
                f"| {dname} | `{name}` | **{m['macro_f1']:.4f}** | {m['accuracy']:.4f} | "
                f"{pf['bag']:.3f} | {pf['zeytinlik_meyvelik']:.3f} | {pf['yillik_tarla_sebze']:.3f} |"
            )
    lines += [
        "",
        "## C. Urla 2025 Terrain Ablation (`UNVERIFIED weak labels — rehearsal only`)",
        "| Subset | Features | Model | Macro F1 | Acc | Zeyt/Mey F1 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for sub_key, sub in results["suite_c_urla_ablation"].items():
        for fs_name, fs_res in sub["results"].items():
            for mname, md in fs_res.items():
                lines.append(
                    f"| `{sub_key}` | `{fs_name}` | `{mname}` | **{md['macro_f1']:.4f}** | {md['accuracy']:.4f} | {md['per_class_f1'].get('zeytinlik_meyvelik')} |"
                )
    report_path = SCRIPT_DIR / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[wrote] {report_path}", flush=True)


if __name__ == "__main__":
    main()
