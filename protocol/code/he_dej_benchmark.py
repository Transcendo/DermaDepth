#!/usr/bin/env python3
"""Pure Histological H&E Color-Deconvolved DEJ Polyline Extractor (Zero Transcriptomic Input).

Uses Ruifrok & Johnston (2001) Beer-Lambert optical density deconvolution (Hematoxylin vs Eosin)
on 10x Visium / Visium HD paired H&E histology images to locate the hematoxylin-dense epidermal
rim and its transition interface into eosinophilic dermal collagen (Gamma_HE), providing an
independent physical micron benchmark (DEJ MAE_um) for Task A depth-registration comparators.
"""
from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

RANDOM_SEED = 20261209
_DETERMINISTIC_RNG = np.random.default_rng(RANDOM_SEED)

# Ruifrok & Johnston (2001) normalized H&E stain matrix (rows: H, E, Residual)
_HE_STAIN_MATRIX = np.array(
    [
        [0.650, 0.704, 0.286],  # Hematoxylin (nuclear-dense epithelium)
        [0.072, 0.990, 0.105],  # Eosin (collagen-rich dermis)
        [0.268, 0.570, 0.776],  # Orthogonal residual
    ],
    dtype=np.float64,
)
_HE_STAIN_INV = np.linalg.inv(_HE_STAIN_MATRIX)


def load_rgb_image(path: Path) -> np.ndarray:
    """Load PNG/JPG or .png.gz image as float64 RGB array in [0, 255]."""
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.float64)


def extract_he_dej_contour_um(
    img_rgb: np.ndarray,
    fullres_xy_px: np.ndarray,
    coords_um: np.ndarray,
    img_scalef: float,
) -> Optional[np.ndarray]:
    """Extract pure histological H&E DEJ boundary points in the slice's micron coordinate frame.

    Parameters
    ----------
    img_rgb : (H, W, 3) float64 RGB image in [0, 255]
    fullres_xy_px : (N, 2) spot/bin pixel coordinates (px_col, px_row) in full-resolution space
    coords_um : (N, 2) spot/bin physical coordinates in microns matching fullres_xy_px
    img_scalef : scalefactor mapping fullres pixels -> img_rgb pixels (e.g. tissue_lowres_scalef)

    Returns
    -------
    dej_um : (M, 2) physical micron coordinates of histological DEJ boundary, or None if image
             is uninformative / low-contrast.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] < 3 or len(coords_um) < 20:
        return None

    h_px, w_px, _ = img_rgb.shape
    # Fit affine/isotropic px->um transform strictly from spot geometry (zero expression)
    scaled_px = fullres_xy_px * float(img_scalef)  # (col_x, row_y) in img_rgb coordinates
    px_span = np.ptp(scaled_px, axis=0)
    um_span = np.ptp(coords_um, axis=0)
    if np.any(px_span < 5.0) or np.any(um_span < 50.0):
        return None

    # Exact linear mapping from img_rgb (x_col, y_row) -> (x_um, y_um)
    design = np.column_stack([scaled_px, np.ones(len(scaled_px))])
    coef_x, _, _, _ = np.linalg.lstsq(design, coords_um[:, 0], rcond=None)
    coef_y, _, _, _ = np.linalg.lstsq(design, coords_um[:, 1], rcond=None)
    um_per_img_px = float(np.median(um_span / np.maximum(px_span, 1e-6)))

    # Beer-Lambert optical density deconvolution
    od = -np.log10(np.clip(img_rgb[:, :, :3] / 255.0, 1e-3, 1.0))
    od_flat = od.reshape(-1, 3)
    stains = (od_flat @ _HE_STAIN_INV).reshape(h_px, w_px, 3)
    h_chan = np.clip(stains[:, :, 0], 0.0, None)
    e_chan = np.clip(stains[:, :, 1], 0.0, None)
    od_sum = od.sum(axis=2)

    # Restrict strictly to convex/dilated tissue footprint around mapped spots
    spot_mask = np.zeros((h_px, w_px), dtype=bool)
    cols_i = np.clip(np.round(scaled_px[:, 0]).astype(int), 0, w_px - 1)
    rows_i = np.clip(np.round(scaled_px[:, 1]).astype(int), 0, h_px - 1)
    spot_mask[rows_i, cols_i] = True
    dil_r = max(2, int(round(120.0 / max(um_per_img_px, 1.0))))
    struct = np.ones((2 * dil_r + 1, 2 * dil_r + 1), dtype=bool)
    footprint = ndimage.binary_dilation(spot_mask, structure=struct)

    # Tissue foreground mask inside footprint (excluding bright white slide background)
    tissue_vals = od_sum[footprint]
    if tissue_vals.size < 100:
        return None
    bg_cut = max(0.08, float(np.percentile(tissue_vals, 15)))
    tissue_mask = footprint & (od_sum > bg_cut)
    tissue_mask = ndimage.binary_closing(tissue_mask, iterations=2)
    tissue_mask = ndimage.binary_fill_holes(tissue_mask)
    if np.sum(tissue_mask) < 100:
        return None

    # Distance from exterior tissue margin in microns
    dist_from_edge_um = ndimage.distance_transform_edt(tissue_mask) * um_per_img_px

    # Hematoxylin-dominant nuclear contrast smoothed slightly to suppress single-pixel noise
    h_s = ndimage.gaussian_filter(h_chan, sigma=1.0)
    e_s = ndimage.gaussian_filter(e_chan, sigma=1.0)
    t_h = h_s[tissue_mask]
    t_e = e_s[tissue_mask]
    he_contrast = (h_s - np.median(t_h)) / max(float(np.std(t_h)), 1e-4) - 0.75 * (
        (e_s - np.median(t_e)) / max(float(np.std(t_e)), 1e-4)
    )

    # Superficial hematoxylin-rich epidermal rim (within 400 um of outer tissue surface)
    rim_zone = tissue_mask & (dist_from_edge_um <= 400.0)
    if np.sum(rim_zone) < 50:
        rim_zone = tissue_mask
    he_cut = float(np.percentile(he_contrast[rim_zone], 78))
    epi_mask = rim_zone & (he_contrast >= he_cut)
    epi_mask = ndimage.binary_opening(epi_mask, iterations=1)
    if np.sum(epi_mask) < 15:
        epi_mask = rim_zone & (he_contrast >= float(np.percentile(he_contrast[rim_zone], 75)))
    if np.sum(epi_mask) < 10:
        return None

    # Keep primary epidermal rim components (>= 15% of largest component; handles multi-fragment biopsies)
    labeled, n_cc = ndimage.label(epi_mask)
    if n_cc > 0:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        keep = counts >= 0.15 * counts.max()
        epi_mask = keep[labeled]

    # Histological DEJ = inner interface where epidermal rim meets eosinophilic dermis
    dermis_mask = tissue_mask & (~epi_mask)
    dej_mask = ndimage.binary_dilation(epi_mask, iterations=1) & dermis_mask
    ys, xs = np.nonzero(dej_mask)
    if xs.size < 10:
        ys, xs = np.nonzero(epi_mask)
    if xs.size < 5:
        return None

    pts_design = np.column_stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(xs.size)])
    dej_x = pts_design @ coef_x
    dej_y = pts_design @ coef_y
    return np.column_stack([dej_x, dej_y])


def compute_dej_mae_um(
    coords_um: np.ndarray,
    z_score: np.ndarray,
    dej_contour_um: np.ndarray,
    zero_level: float = 0.0,
) -> float:
    """Compute physical MAE (um) between a model's predicted zero-plane contour and H&E DEJ."""
    if dej_contour_um is None or len(dej_contour_um) < 5:
        return float("nan")
    z = np.asarray(z_score, dtype=np.float64)
    z_band = np.abs(z - zero_level) <= max(0.06 * float(np.ptp(z)), 1e-4)
    if np.sum(z_band) < 5:
        order = np.argsort(np.abs(z - zero_level))
        z_band = np.zeros(len(z), dtype=bool)
        z_band[order[: max(10, int(0.05 * len(z)))]] = True
    pred_pts = coords_um[z_band]
    dists, _ = cKDTree(dej_contour_um).query(pred_pts, k=1)
    return float(np.mean(dists))
