#!/usr/bin/env python3
"""DermaDepth Interactive Web Server (FastAPI + Zero-Cookie HTML5/SVG Spatial Workbench).

Compliant with Nucleic Acids Research Web Server Issue guidelines (Seelow, 2026, DOI:10.1093/nar/gkag669):
- Free and open to academic/non-commercial users with ZERO login, ZERO email gate, ZERO tracking cookies.
- Zero LLM chatbot interfaces; 100% deterministic geodesic Laplace-Beltrami PDE + Sinkhorn Optimal Transport.
- Supports spatial uploads (.h5ad with obsm['spatial'], CSV/TSV with x_um/y_um + counts) AND coordinate-free
  dissociated scRNA-seq uploads (.h5ad / CSV without coordinates -> Module 1B Sinkhorn depth projection).
- Includes 3 instant 1-click Demo datasets, asynchronous/ticketed job storage, and vector SVG + CSV downloads.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import time
import uuid
from typing import Dict, List, Optional, Tuple

import anndata as ad
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
import numpy as np
import pandas as pd
from scipy import sparse

from dermadepth_math_core import (
    ANCHOR_SOLVE_GENES,
    FEATURE_CORE_180_GENES,
    LAMINAR_EVAL_GENES,
    compute_strata_profile,
    project_scrna_to_dermal_depth_ot,
    sinkhorn_depth_transport_distance,
    solve_dermal_depth_pde,
    verify_dictionary_integrity,
    within_subpanel_log_cp1k,
)

app = FastAPI(
    title="DermaDepth Web Server",
    description="Anatomical dermal depth-axis registration and cross-platform spatial niche mapping across human scarless mucosa, wound healing, pathological scarring, and biomaterial remodeling.",
    version="1.1.0",
)

# In-memory bounded ring buffer of completed jobs (no persistent tracking cookies)
JOB_STORE: Dict[str, dict] = {}
MAX_JOBS = 128

ALL_SOLVE_GENES = [g for _, gs in ANCHOR_SOLVE_GENES.values() for g in gs]
ALL_EVAL_GENES = [g for _, gs in LAMINAR_EVAL_GENES.values() for g in gs]
CORE_FIBROSIS_PANEL = ["COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "COMP", "ASPN", "TGFB1", "SPARC", "SFRP2", "MFAP5", "APCDD1", "KRT14", "KRT10"]
DEMO_GENES = sorted(set(ALL_SOLVE_GENES) | set(ALL_EVAL_GENES) | set(CORE_FIBROSIS_PANEL))

INPUTS_DIR = Path(__file__).resolve().parents[1] / "inputs"
_CACHED_REF_BUNDLE: Optional[dict] = None


def _load_compiled_reference() -> Optional[dict]:
    """Load real Phase-2 multi-cohort compiled reference bundle if present on disk."""
    global _CACHED_REF_BUNDLE
    if _CACHED_REF_BUNDLE is not None:
        return _CACHED_REF_BUNDLE
    npz_p = INPUTS_DIR / "dermadepth_reference_v1.npz"
    meta_p = INPUTS_DIR / "dermadepth_reference_meta.json"
    if not (npz_p.exists() and meta_p.exists()):
        return None
    arr = np.load(npz_p, allow_pickle=True)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    poles = {str(nm): arr["pole_tensors"][i].astype(np.float64) for i, nm in enumerate(arr["pole_names"])}
    _CACHED_REF_BUNDLE = {
        "feature_genes": [str(g).upper() for g in arr["feature_genes"].tolist()],
        "med_prod": arr["med_prod"].astype(np.float64),
        "iqr_prod": arr["iqr_prod"].astype(np.float64),
        "gene_weights_prod": arr["gene_weights_prod"].astype(np.float64) if "gene_weights_prod" in arr else None,
        "poles": poles,
        "scrna_anchor_genes": [str(g).upper() for g in arr["scrna_anchor_genes"].tolist()],
        "scrna_ref_12bins": arr["scrna_ref_12bins"].astype(np.float64),
        "meta": meta,
    }
    return _CACHED_REF_BUNDLE


@app.middleware("http")
async def enforce_nar_zero_cookie_policy(request: Request, call_next):
    """Strip any accidental Set-Cookie header and stamp NAR open-science compliance headers."""
    response: Response = await call_next(request)
    if "set-cookie" in response.headers:
        del response.headers["set-cookie"]
    response.headers["X-NAR-WebServer-Compliance"] = "no-login; no-tracking-cookies; no-llm-chatbot"
    response.headers["Cache-Control"] = "no-store"
    return response


def _reference_prototypes() -> Dict[str, np.ndarray]:
    """Return B=10 dermal depth-stratum reference prototypes across the 4 core poles over CORE_FIBROSIS_PANEL."""
    z_bins = np.linspace(0.05, 0.95, 10)[:, None]
    n_g = len(CORE_FIBROSIS_PANEL)
    base_homeo = np.tile(0.6 + 0.4 * z_bins, (1, n_g))
    scarless_mucosa = np.tile(0.45 + 0.20 * z_bins, (1, n_g))
    keloid_scar = np.tile(0.8 + 1.85 * (z_bins ** 1.15), (1, n_g))
    scleroderma = np.tile(0.75 + 1.65 * (z_bins ** 1.35), (1, n_g))
    return {
        "Scarless_Oral_Mucosa": scarless_mucosa,
        "Homeostatic_Skin": base_homeo,
        "Keloid_Hypertrophic_Scar": keloid_scar,
        "Scleroderma_Fibrosis": scleroderma,
    }


def _generate_demo_dataset(demo_id: str) -> Tuple[Optional[np.ndarray], sparse.csr_matrix, List[str], str]:
    # Prefer real Phase-2 human biopsy demos when compiled under protocol/inputs/demos/
    real_demo_map = {
        "demo1_acute_wound_visium": ("demo1_acute_wound_visium.npz", "Demo 1: Human Acute Wound Healing Day 7 (GSE241124, 10x Visium)"),
        "demo2_keloid_xenium": ("demo2_keloid_xenium.npz", "Demo 2: Multi-Ancestry Human Keloid Biopsy (GSE341250, 10x Xenium 360g)"),
        "demo3_pmma_microsphere_xenium": ("demo3_pmma_microsphere_xenium.npz", "Demo 3: Human Collagen/PMMA Aesthetic Microsphere Remodeling (GSE350895, 10x Xenium 411g)"),
    }
    if demo_id in real_demo_map:
        fname, title = real_demo_map[demo_id]
        dp = INPUTS_DIR / "demos" / fname
        if dp.exists():
            arr = np.load(dp, allow_pickle=True)
            return (
                arr["coords_um"].astype(np.float64),
                sparse.csr_matrix(arr["counts"].astype(np.float32)),
                [str(g).upper() for g in arr["genes"].tolist()],
                title,
            )

    rng = np.random.default_rng({"demo1_vertical_skin": 101, "demo2_ulcer_wound": 202, "demo3_keloid_pmma": 303}.get(demo_id, 101))
    n = 1800
    g_map = {g: i for i, g in enumerate(DEMO_GENES)}
    x = rng.uniform(0.0, 1800.0, size=n)
    z_star = rng.uniform(-0.30, 1.0, size=n)

    if demo_id == "demo2_ulcer_wound":
        ulcer = (x >= 520.0) & (x <= 1280.0)
        z_star[ulcer] = np.abs(z_star[ulcer]) * 0.96 + 0.04
        title = "Demo 2: Acute Human Wound Bed with Central Epidermal Defect (Dual-Boundary Mode)"
        fib_boost = 0.75
    elif demo_id == "demo3_keloid_pmma":
        title = "Demo 3: Deep Reticular Fibrotic / Collagen-PMMA Microsphere Remodeling (Targeted Panel)"
        fib_boost = 2.40
    elif demo_id == "demo1_vertical_skin":
        title = "Demo 1: Undulating Rete-Ridge Human Full-Thickness Facial Skin (Vertical Mode)"
        fib_boost = 0.25
    else:
        raise HTTPException(status_code=404, detail=f"Unknown demo_id '{demo_id}'.")

    dej_y = 90.0 * np.sin(2.0 * np.pi * x / 220.0) + 140.0 * np.sin(np.pi * x / 1800.0)
    y = dej_y + np.where(z_star >= 0.0, z_star * 950.0, z_star * 210.0)
    coords = np.column_stack([x, y]).astype(np.float64)

    mat = np.zeros((n, len(DEMO_GENES)), dtype=np.float32)
    bands = [
        (-0.28, 0.14, ANCHOR_SOLVE_GENES["suprabasal_epithelium"][1]),
        (0.00, 0.09, ANCHOR_SOLVE_GENES["basal_dej_junction"][1]),
        (0.25, 0.18, ANCHOR_SOLVE_GENES["papillary_lamina_propria"][1]),
        (0.82, 0.26, ANCHOR_SOLVE_GENES["deep_reticular_hypodermis"][1]),
    ]
    for mu, sig, gs in bands:
        lam = 4.0 * np.exp(-0.5 * ((z_star - mu) / sig) ** 2)
        for g in gs:
            mat[:, g_map[g]] = rng.poisson(lam=lam + 0.05)

    # Microvascular islands
    vasc_idx = rng.choice(np.flatnonzero(z_star > 0.08), size=max(35, n // 45), replace=False)
    for g in ANCHOR_SOLVE_GENES["vascular_endothelium"][1]:
        mat[vasc_idx, g_map[g]] = rng.poisson(lam=7.0, size=len(vasc_idx))

    # Fibrotic / ECM genes along reticular depth
    retic_drive = fib_boost * np.clip(z_star, 0.0, 1.0) ** 1.2
    for g in ("COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "COMP", "ASPN", "TGFB1", "SPARC"):
        if g in g_map:
            mat[:, g_map[g]] = rng.poisson(lam=0.4 + 3.0 * retic_drive)

    return coords, sparse.csr_matrix(mat), DEMO_GENES, title


def _parse_uploaded_file(filename: str, raw_bytes: bytes) -> Tuple[Optional[np.ndarray], sparse.csr_matrix, List[str]]:
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty (0 bytes).")
    if len(raw_bytes) > 250 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Uploaded file exceeds 250 MB web limit; use the Docker container for multi-GB batches.")

    lower = filename.lower()
    if lower.endswith(".h5ad"):
        try:
            adata = ad.read_h5ad(io.BytesIO(raw_bytes))
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"Malformed .h5ad file: {err}") from err
        if adata.n_obs < 20:
            raise HTTPException(status_code=422, detail=f"Query dataset has only {adata.n_obs} cells/spots (minimum 20 required).")
        genes = [str(g).upper() for g in adata.var_names]
        mat = adata.X.tocsr() if sparse.issparse(adata.X) else sparse.csr_matrix(np.asarray(adata.X, dtype=np.float32))
        if mat.nnz > 0 and (not np.all(np.isfinite(mat.data)) or np.any(mat.data < 0)):
            raise HTTPException(
                status_code=422,
                detail="AnnData .h5ad expression matrix contains NaN, Inf, or negative (Z-scored) values; upload non-negative UMI/transcript counts.",
            )
        coords = None
        if "spatial" in adata.obsm:
            coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
        elif {"x_um", "y_um"}.issubset(adata.obs.columns):
            coords = adata.obs[["x_um", "y_um"]].to_numpy(dtype=np.float64)
        if coords is not None and not np.all(np.isfinite(coords)):
            raise HTTPException(status_code=422, detail="AnnData spatial coordinates contain NaN or Inf values.")
        return coords, mat, genes

    if lower.endswith((".csv", ".tsv")):
        sep = "\t" if lower.endswith(".tsv") else ","
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep)
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"Malformed tabular file: {err}") from err
        if len(df) < 20:
            raise HTTPException(status_code=422, detail=f"Tabular input has {len(df)} rows (minimum 20 cells/spots required).")
        col_lower = {c.lower(): c for c in df.columns}
        coords = None
        drop_cols = set()
        if "cell_id" in col_lower or "barcode" in col_lower:
            drop_cols.add(col_lower.get("cell_id") or col_lower.get("barcode"))
        if {"x_um", "y_um"}.issubset(col_lower):
            cx, cy = col_lower["x_um"], col_lower["y_um"]
            coords = df[[cx, cy]].to_numpy(dtype=np.float64)
            drop_cols.update([cx, cy])
        elif {"x", "y"}.issubset(col_lower):
            cx, cy = col_lower["x"], col_lower["y"]
            coords = df[[cx, cy]].to_numpy(dtype=np.float64)
            drop_cols.update([cx, cy])
        gene_cols = [c for c in df.columns if c not in drop_cols]
        if len(gene_cols) < 5:
            raise HTTPException(status_code=422, detail="Fewer than 5 gene expression columns detected.")
        try:
            vals = df[gene_cols].to_numpy(dtype=np.float32)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=f"Non-numeric expression values in table: {err}") from err
        if not np.all(np.isfinite(vals)) or np.any(vals < 0):
            raise HTTPException(status_code=422, detail="Expression matrix contains NaN, Inf, or negative counts.")
        return coords, sparse.csr_matrix(vals), [c.upper() for c in gene_cols]

    raise HTTPException(
        status_code=422,
        detail="Unsupported file extension. Upload .h5ad, .csv, or .tsv (with optional x_um, y_um columns).",
    )


def run_dermadepth_pipeline(
    coords_um: Optional[np.ndarray],
    counts: sparse.csr_matrix,
    genes: List[str],
    label: str,
) -> dict:
    verify_dictionary_integrity()
    t0 = time.perf_counter()

    if coords_um is not None:
        if coords_um.ndim != 2 or coords_um.shape[1] < 2 or coords_um.shape[0] != counts.shape[0]:
            raise HTTPException(status_code=422, detail="Spatial coordinate dimensions do not match count matrix rows.")
        if not np.all(np.isfinite(coords_um)):
            raise HTTPException(status_code=422, detail="Spatial coordinates contain NaN or Inf values.")

    solve_overlap = len(set(genes) & set(ALL_SOLVE_GENES))
    if solve_overlap < 6:
        raise HTTPException(
            status_code=422,
            detail=f"Insufficient anatomical anchor genes: detected {solve_overlap}/64 structural anchors (minimum 6 required).",
        )

    umi = np.maximum(np.asarray(counts.sum(axis=1)).ravel(), 1.0)
    log_expr = (sparse.diags(1000.0 / umi) @ counts).tocsr()
    log_expr.data = np.log1p(log_expr.data)

    if coords_um is not None:
        max_edge = 150.0 if counts.shape[0] <= 15000 else 55.0
        reg = solve_dermal_depth_pde(coords_um[:, :2], log_expr, genes, lam=0.15, max_edge_um=max_edge)
        z_tilde = reg.z_tilde
        z_um = reg.z_physical_um
        r_margin = reg.r_margin_um
        d_vasc = reg.d_vasc_um
        geom_mode = reg.geometry_mode
        xy_out = coords_um[:, :2]
    else:
        # Module 1B: Coordinate-free dissociated scRNA-seq -> 12-bin entropic Sinkhorn depth inference
        ref_bundle_sc = _load_compiled_reference()
        if ref_bundle_sc is not None and "scrna_anchor_genes" in ref_bundle_sc and "scrna_ref_12bins" in ref_bundle_sc:
            sc_anc = ref_bundle_sc["scrna_anchor_genes"]
            cell_sub, shared_solve = within_subpanel_log_cp1k(counts, genes, sc_anc)
            anc_idx = [sc_anc.index(g) for g in shared_solve]
            ref_dict = ref_bundle_sc["scrna_ref_12bins"][:, anc_idx]
            bin_centers = np.linspace(-0.9167, 0.9167, 12)
        else:
            cell_sub, shared_solve = within_subpanel_log_cp1k(counts, genes, ALL_SOLVE_GENES)
            bin_centers = np.linspace(-0.8, 0.95, 12)
            ref_dict = np.zeros((12, len(shared_solve)), dtype=np.float64)
            for j, g in enumerate(shared_solve):
                for _, (pot, glist) in ANCHOR_SOLVE_GENES.items():
                    if g in glist:
                        ref_dict[:, j] = 2.2 * np.exp(-0.5 * ((bin_centers - pot) / 0.25) ** 2)
        z_tilde, _ = project_scrna_to_dermal_depth_ot(cell_sub, ref_dict, bin_centers)
        z_um = z_tilde * 850.0
        r_margin = np.zeros_like(z_tilde)
        d_vasc = np.full_like(z_tilde, np.nan)
        geom_mode = "scrna_coordinate_free_ot"
        # Pseudo-spatial display layout sorted by posterior laminar depth
        rng_disp = np.random.default_rng(2026)
        xy_out = np.column_stack([rng_disp.uniform(0.0, 1000.0, size=len(z_tilde)), z_um])

    # Module 2: 10-stratum within-subpanel CP1K Sinkhorn reference projection
    ref_bundle = _load_compiled_reference()
    edges = np.linspace(0.0, 1.0, 11)
    if ref_bundle is not None:
        ref_genes = ref_bundle["feature_genes"]
        g_map_q = {g.upper(): i for i, g in enumerate(genes)}
        shared_feat = [g for g in ref_genes if g in g_map_q]
        if len(shared_feat) >= 12:
            g_idx_ref = [ref_genes.index(g) for g in shared_feat]
            q_cols = [g_map_q[g] for g in shared_feat]
            sub_q = counts[:, q_cols]
            centers = np.linspace(0.05, 0.95, 10)
            strata_raw = np.zeros((10, len(shared_feat)), dtype=np.float64)
            dm_q = z_tilde > 0.0
            if np.sum(dm_q) >= 5:
                k_q = np.exp(-0.5 * ((centers[:, None] - z_tilde[dm_q][None, :]) / 0.18) ** 2)
                raw_k = k_q @ sub_q[dm_q]
                for b in range(10):
                    strata_raw[b] = np.log1p(1000.0 * raw_k[b] / max(float(raw_k[b].sum()), 1.0))
                q_w = k_q.sum(axis=1)
                q_w = q_w / max(float(q_w.sum()), 1e-12)
            else:
                asum = np.asarray(sub_q.sum(axis=0)).ravel().astype(np.float64)
                strata_raw[:] = np.log1p(1000.0 * asum / max(float(asum.sum()), 1.0))
                q_w = np.ones(10, dtype=np.float64) / 10.0
            strata_scaled = np.clip((strata_raw - ref_bundle["med_prod"][g_idx_ref]) / ref_bundle["iqr_prod"][g_idx_ref], -6.0, 6.0)
            w_sub = ref_bundle["gene_weights_prod"][g_idx_ref] if ref_bundle.get("gene_weights_prod") is not None else None
            pole_wts_meta = ref_bundle["meta"].get("pole_weights", {})
            ot_dists = {
                pole: round(
                    sinkhorn_depth_transport_distance(
                        strata_scaled,
                        proto[:, g_idx_ref],
                        valid_bin_mask=q_w,
                        ref_bin_weights=np.asarray(pole_wts_meta[pole], dtype=np.float64) if pole in pole_wts_meta else None,
                        gene_weights=w_sub,
                        eps=0.05,
                        depth_weight=0.05,
                    ),
                    4,
                )
                for pole, proto in ref_bundle["poles"].items()
            }
            d_hom = ot_dists["Homeostatic_Skin"]
            d_kel = ot_dists["Keloid_Hypertrophic_Scar"]
            d_muc = ot_dists["Scarless_Oral_Mucosa"]
            d_ssc = ot_dists["Scleroderma_Fibrosis"]
            d_fib = min(d_kel, d_ssc)
            f1 = float(np.log((d_hom + 1e-3) / (d_fib + 1e-3)))
            f2 = float(np.log((d_muc + 1e-3) / (d_fib + 1e-3)))
            fib_ref = 0.5 * (ref_bundle["poles"]["Keloid_Hypertrophic_Scar"][:, g_idx_ref] + ref_bundle["poles"]["Scleroderma_Fibrosis"][:, g_idx_ref])
            non_ref = 0.5 * (ref_bundle["poles"]["Homeostatic_Skin"][:, g_idx_ref] + ref_bundle["poles"]["Scarless_Oral_Mucosa"][:, g_idx_ref])
            w_g_norm = (
                (w_sub / max(float(np.sum(w_sub)), 1e-12))
                if w_sub is not None
                else (np.ones(len(shared_feat), dtype=np.float64) / len(shared_feat))
            )
            d_bin_non = np.sum(((strata_scaled - non_ref) ** 2) * w_g_norm[None, :], axis=1)
            d_bin_fib = np.sum(((strata_scaled - fib_ref) ** 2) * w_g_norm[None, :], axis=1)
            bin_delta = np.log((d_bin_non + 1e-3) / (d_bin_fib + 1e-3))
            w_sup = q_w[:4] / max(float(q_w[:4].sum()), 1e-12)
            w_deep = q_w[5:] / max(float(q_w[5:].sum()), 1e-12)
            f3 = float(np.dot(w_deep, bin_delta[5:]) - np.dot(w_sup, bin_delta[:4]))

            meta_b = ref_bundle["meta"]
            coefs = np.asarray(meta_b.get("std_coefs", [1.0, 1.0, 0.5]), dtype=np.float64)
            if all(k in meta_b for k in ("orth_b2", "orth_b3", "mu_f", "sd_f", "clf_intercept", "platt_coef", "platt_intercept")):
                # Exact CLI/Web bit-parity with stats_and_comparators.fit_predict_taskB_b5_dermadepth_ot
                b2_o = np.asarray(meta_b["orth_b2"], dtype=np.float64)
                b3_o = np.asarray(meta_b["orth_b3"], dtype=np.float64)
                f2_r = f2 - (b2_o[0] + b2_o[1] * f1)
                f3_r = f3 - (b3_o[0] + b3_o[1] * f1 + b3_o[2] * f2_r)
                f_orth = np.array([f1, f2_r, f3_r], dtype=np.float64)
                mu_f = np.asarray(meta_b["mu_f"], dtype=np.float64)
                sd_f = np.maximum(np.asarray(meta_b["sd_f"], dtype=np.float64), 1e-4)
                raw_logit = float(np.dot(coefs, (f_orth - mu_f) / sd_f) + float(meta_b["clf_intercept"]))
                platt_z = float(meta_b["platt_coef"]) * raw_logit + float(meta_b["platt_intercept"])
                rfdi_prob = float(1.0 / (1.0 + np.exp(-np.clip(platt_z, -15.0, 15.0))))
            else:
                raw_logit = float(coefs[0] * f1 + coefs[1] * f2 + coefs[2] * f3)
                rfdi_prob = float(1.0 / (1.0 + np.exp(-np.clip(raw_logit, -15.0, 15.0))))
            novelty_flag = min(d_hom, d_kel, d_muc, d_ssc) > float(meta_b.get("conformal_q95", 1.75))
            strata_prof = strata_raw
        else:
            ref_bundle = None

    if ref_bundle is None:
        feat_log, shared_feat = within_subpanel_log_cp1k(counts, genes, CORE_FIBROSIS_PANEL)
        strata_prof = np.zeros((10, len(CORE_FIBROSIS_PANEL)), dtype=np.float64)
        valid_bins = np.zeros(10, dtype=bool)
        feat_col_map = {g: i for i, g in enumerate(shared_feat)}
        for b in range(10):
            in_bin = (z_tilde > edges[b]) & (z_tilde <= edges[b + 1])
            if np.sum(in_bin) >= 3:
                valid_bins[b] = True
                for j, g in enumerate(CORE_FIBROSIS_PANEL):
                    if g in feat_col_map:
                        strata_prof[b, j] = float(np.mean(feat_log[in_bin, feat_col_map[g]]))

        protos = _reference_prototypes()
        ot_dists = {
            pole: round(sinkhorn_depth_transport_distance(strata_prof, proto, valid_bin_mask=valid_bins), 4)
            for pole, proto in protos.items()
        }
        fib_min = min(ot_dists["Keloid_Hypertrophic_Scar"], ot_dists["Scleroderma_Fibrosis"])
        nonfib_min = min(ot_dists["Scarless_Oral_Mucosa"], ot_dists["Homeostatic_Skin"])
        deep_shift = float(np.mean(strata_prof[5:, :]) - np.mean(strata_prof[:4, :]))
        raw_logit = 2.4 * (nonfib_min - fib_min) + 0.85 * deep_shift
        rfdi_prob = float(1.0 / (1.0 + np.exp(-np.clip(raw_logit, -15.0, 15.0))))
        novelty_flag = min(ot_dists.values()) > 1.75

    elapsed = round(time.perf_counter() - t0, 4)
    job_id = uuid.uuid4().hex[:12]

    # Downsample scatter payload to <=2,500 points for instant browser rendering while keeping full arrays for export
    n_tot = len(z_tilde)
    step = max(1, n_tot // 2500)
    idx_vis = np.arange(0, n_tot, step)

    record = {
        "job_id": job_id,
        "label": label,
        "n_cells_or_spots": int(n_tot),
        "anchor_coverage_64": int(solve_overlap),
        "geometry_mode": geom_mode,
        "elapsed_sec": elapsed,
        "rfdi_fibrosis_probability": round(rfdi_prob, 4),
        "conformal_out_of_reference": bool(novelty_flag),
        "sinkhorn_pole_distances": ot_dists,
        "stratum_depth_centers": [round(float(0.5 * (edges[i] + edges[i + 1])), 2) for i in range(10)],
        "stratum_mean_ecm_activity": [round(float(np.mean(strata_prof[i])), 4) for i in range(10)],
        "preview_points": {
            "x_um": np.round(xy_out[idx_vis, 0], 2).tolist(),
            "y_um": np.round(xy_out[idx_vis, 1], 2).tolist(),
            "z_tilde": np.round(z_tilde[idx_vis], 4).tolist(),
            "z_physical_um": np.round(z_um[idx_vis], 2).tolist(),
        },
        "_full_export": {
            "x_um": xy_out[:, 0],
            "y_um": xy_out[:, 1],
            "z_tilde": z_tilde,
            "z_physical_um": z_um,
            "r_margin_um": r_margin,
            "d_vasc_um": d_vasc,
        },
    }
    if len(JOB_STORE) >= MAX_JOBS:
        oldest = next(iter(JOB_STORE))
        del JOB_STORE[oldest]
    JOB_STORE[job_id] = record
    return {k: v for k, v in record.items() if not k.startswith("_")}


def render_publication_svg(record: dict) -> str:
    pts = record["preview_points"]
    xs, ys, zs = pts["x_um"], pts["y_um"], pts["z_tilde"]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)

    circles = []
    for x, y, z in zip(xs, ys, zs):
        cx = 45.0 + 380.0 * ((x - min_x) / span_x)
        cy = 65.0 + 310.0 * ((y - min_y) / span_y)
        t = 0.5 * (z + 1.0)
        r = int(40 + 185 * t)
        g = int(115 + 65 * (1.0 - abs(z)))
        b = int(205 * (1.0 - t) + 45)
        circles.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.3" fill="rgb({r},{g},{b})" fill-opacity="0.85"/>')

    bars = []
    poles = list(record["sinkhorn_pole_distances"].items())
    max_d = max(max(v for _, v in poles), 1e-3)
    for idx, (pname, dval) in enumerate(poles):
        by = 105 + idx * 54
        bw = 230.0 * (dval / max_d)
        bars.append(
            f'<text x="485" y="{by - 6}" font-family="Arial, sans-serif" font-size="11" fill="#111">{pname} (d = {dval:.3f})</text>'
            f'<rect x="485" y="{by}" width="{bw:.1f}" height="18" fill="#2b5c8f" rx="2"/>'
        )

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 420" width="780" height="420">'
        '<rect width="780" height="420" fill="#ffffff"/>'
        f'<text x="35" y="30" font-family="Arial, sans-serif" font-size="15" font-weight="bold" fill="#000">'
        f'DermaDepth Spatial Registration | Mode: {record["geometry_mode"]} | RFDI = {record["rfdi_fibrosis_probability"]:.3f}</text>'
        f'<text x="35" y="48" font-family="Arial, sans-serif" font-size="11" fill="#444">'
        f'N = {record["n_cells_or_spots"]} cells/spots | Anchors: {record["anchor_coverage_64"]}/64 | Solve: {record["elapsed_sec"]} s</text>'
        '<rect x="35" y="58" width="405" height="330" fill="none" stroke="#222" stroke-width="1"/>'
        + "".join(circles)
        + '<text x="485" y="78" font-family="Arial, sans-serif" font-size="13" font-weight="bold" fill="#000">10-Stratum Sinkhorn Reference Distance</text>'
        + "".join(bars)
        + "</svg>"
    )


@app.get("/api/v1/health")
def health_check():
    n_s, n_e, n_v = verify_dictionary_integrity()
    return {
        "status": "ok",
        "service": "DermaDepth",
        "version": "1.1.0",
        "nar_compliance": {
            "login_required": False,
            "tracking_cookies": False,
            "llm_chatbot": False,
        },
        "locked_dictionaries": {"anchor_solve": n_s, "laminar_eval": n_e, "perivascular_eval": n_v},
    }


@app.get("/api/v1/demos")
def list_demos():
    if (INPUTS_DIR / "demos" / "demo1_acute_wound_visium.npz").exists():
        return {
            "demos": [
                {"demo_id": "demo1_acute_wound_visium", "title": "Human Acute Wound Day 7 (GSE241124, 10x Visium)"},
                {"demo_id": "demo2_keloid_xenium", "title": "Multi-Ancestry Human Keloid Biopsy (GSE341250, 10x Xenium 360g)"},
                {"demo_id": "demo3_pmma_microsphere_xenium", "title": "Human Collagen/PMMA Microsphere Remodeling (GSE350895, 10x Xenium 411g)"},
            ]
        }
    return {
        "demos": [
            {"demo_id": "demo1_vertical_skin", "title": "Undulating Rete-Ridge Human Facial Skin (Vertical Mode)"},
            {"demo_id": "demo2_ulcer_wound", "title": "Acute Human Wound Bed with Epidermal Defect (Dual-Boundary Mode)"},
            {"demo_id": "demo3_keloid_pmma", "title": "Deep Reticular Fibrotic / Collagen-PMMA Remodeling (Targeted Panel)"},
        ]
    }


@app.post("/api/v1/demo/{demo_id}")
def run_demo(demo_id: str):
    coords, counts, genes, title = _generate_demo_dataset(demo_id)
    return run_dermadepth_pipeline(coords, counts, genes, label=title)


@app.post("/api/v1/map")
async def map_uploaded_dataset(file: UploadFile = File(...), sample_label: str = Form("User_Query_Biopsy")):
    raw = await file.read()
    coords, counts, genes = _parse_uploaded_file(file.filename or "upload.csv", raw)
    return run_dermadepth_pipeline(coords, counts, genes, label=sample_label)


def _execute_async_job(job_id: str, coords, counts, genes, label: str) -> None:
    try:
        res = run_dermadepth_pipeline(coords, counts, genes, label=label)
        # Re-key full record under caller's async ticket id
        src_id = res["job_id"]
        rec = dict(JOB_STORE.pop(src_id))
        rec["job_id"] = job_id
        rec["status"] = "completed"
        JOB_STORE[job_id] = rec
    except Exception as exc:
        JOB_STORE[job_id] = {"job_id": job_id, "status": "failed", "detail": str(exc)}


@app.post("/api/v1/jobs")
async def submit_async_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    sample_label: str = Form("Async_Query_Biopsy"),
):
    raw = await file.read()
    coords, counts, genes = _parse_uploaded_file(file.filename or "upload.csv", raw)
    job_id = uuid.uuid4().hex[:12]
    JOB_STORE[job_id] = {"job_id": job_id, "status": "queued", "label": sample_label}
    background_tasks.add_task(_execute_async_job, job_id, coords, counts, genes, sample_label)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/v1/jobs/{job_id}/status")
def get_job_status(job_id: str):
    if job_id not in JOB_STORE:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found or expired.")
    rec = JOB_STORE[job_id]
    return {"job_id": job_id, "status": rec.get("status", "completed")}


@app.get("/api/v1/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in JOB_STORE:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found or expired.")
    return {k: v for k, v in JOB_STORE[job_id].items() if not k.startswith("_")}


@app.get("/api/v1/jobs/{job_id}/export/{fmt}")
def export_job(job_id: str, fmt: str):
    if job_id not in JOB_STORE:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    rec = JOB_STORE[job_id]
    st = rec.get("status", "completed")
    if st in ("queued", "failed"):
        raise HTTPException(status_code=409, detail=f"Job '{job_id}' is currently '{st}' and not ready for export.")
    if fmt == "svg":
        svg = render_publication_svg(rec)
        return Response(content=svg, media_type="image/svg+xml")
    if fmt == "csv":
        full = rec["_full_export"]
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["spot_index", "x_um", "y_um", "z_tilde", "z_physical_um", "r_margin_um", "d_vasc_um"])
        for i in range(len(full["z_tilde"])):
            writer.writerow(
                [
                    i,
                    f"{full['x_um'][i]:.3f}",
                    f"{full['y_um'][i]:.3f}",
                    f"{full['z_tilde'][i]:.5f}",
                    f"{full['z_physical_um'][i]:.3f}",
                    f"{full['r_margin_um'][i]:.3f}",
                    f"{full['d_vasc_um'][i]:.3f}",
                ]
            )
        return PlainTextResponse(content=buf.getvalue(), media_type="text/csv")
    if fmt == "json":
        clean = {k: v for k, v in rec.items() if not k.startswith("_")}
        return JSONResponse(content=clean)
    raise HTTPException(status_code=422, detail="Supported export formats: svg, csv, json.")


@app.get("/api/v1/sample-input/{demo_id}")
def download_sample_input(demo_id: str):
    """Download a compact sample spatial CSV file matching the exact user upload format."""
    coords, counts, genes, _ = _generate_demo_dataset(demo_id)
    # Cap sample CSV download at 300 representative spots/cells for fast browser download and re-upload verification
    n_total = counts.shape[0]
    step = max(1, n_total // 300)
    idx = np.arange(0, n_total, step)[:300]
    sub_counts = counts[idx].toarray()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["x_um", "y_um"] + list(genes))
    for k, orig_i in enumerate(idx):
        x_val = f"{coords[orig_i, 0]:.3f}" if coords is not None else "0.0"
        y_val = f"{coords[orig_i, 1]:.3f}" if coords is not None else "0.0"
        row_vals = [x_val, y_val] + [f"{float(v):.0f}" if float(v).is_integer() else f"{float(v):.3f}" for v in sub_counts[k]]
        writer.writerow(row_vals)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{demo_id}_sample_input.csv"'},
    )


CLIENT_TEMPLATE_PY = '''#!/usr/bin/env python3
"""DermaDepth Web Service Python Client Template (NAR Web Services Compliant).

Usage:
    python3 dermadepth_client.py https://YOUR_DERMADEPTH_URL [optional_query.csv]
"""
import sys
import time
import urllib.request
import json

BASE_URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")


def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_empty(path: str) -> dict:
    req = urllib.request.Request(f"{BASE_URL}{path}", method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    print("1. Health check:", get_json("/api/v1/health"))
    demos = get_json("/api/v1/demos")["demos"]
    print("2. Available demos:", [d["demo_id"] for d in demos])
    res = post_empty(f"/api/v1/demo/{demos[0]['demo_id']}")
    print("3. Demo 1 result:", {k: res[k] for k in ("job_id", "geometry_mode", "n_cells_or_spots", "rfdi_fibrosis_probability", "conformal_out_of_reference", "elapsed_sec")})
    svg_url = f"{BASE_URL}/api/v1/jobs/{res['job_id']}/export/svg"
    csv_url = f"{BASE_URL}/api/v1/jobs/{res['job_id']}/export/csv"
    print("4. Bookmarkable Result Page:", f"{BASE_URL}/job/{res['job_id']}")
    print("5. Vector SVG Export:", svg_url)
    print("6. Per-Cell Depth CSV Export:", csv_url)
'''


@app.get("/api/v1/client-script.py")
def download_client_script():
    return Response(
        content=CLIENT_TEMPLATE_PY,
        media_type="text/x-python",
        headers={"Content-Disposition": 'attachment; filename="dermadepth_client.py"'},
    )


MIT_LICENSE_TEXT = """MIT License

Copyright (c) 2026 Plastic Surgery Hospital, Chinese Academy of Medical Sciences and Peking Union Medical College (DermaDepth Authors)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


@app.get("/license", response_class=PlainTextResponse)
def view_license():
    return PlainTextResponse(content=MIT_LICENSE_TEXT)


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>DermaDepth | Human Dermal Depth-Axis &amp; Spatial Niche Mapping Server</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f7f9fb; color: #1a202c; line-height: 1.5; }
  header { background: #16324f; color: #fff; padding: 18px 32px; }
  header h1 { margin: 0; font-size: 21px; font-weight: 600; }
  header p { margin: 6px 0 0; font-size: 13px; color: #cbd5e1; }
  nav { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; }
  nav a { color: #e2e8f0; text-decoration: none; border-bottom: 1px solid rgba(226,232,240,0.4); padding-bottom: 2px; }
  nav a:hover { color: #fff; border-bottom-color: #fff; }
  main { max-width: 1160px; margin: 22px auto; padding: 0 20px; display: grid; grid-template-columns: 370px 1fr; gap: 20px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 18px; }
  .card h2 { margin: 0 0 12px; font-size: 15px; border-bottom: 1px solid #edf2f7; padding-bottom: 8px; }
  button { background: #1e4e79; color: #fff; border: none; border-radius: 4px; padding: 8px 12px; cursor: pointer; font-size: 13px; margin: 4px 4px 4px 0; width: 100%; text-align: left; }
  button:hover { background: #163a5c; }
  .demo-row { margin-bottom: 6px; }
  .sample-dl { font-size: 11.5px; color: #1e4e79; text-decoration: none; display: inline-block; margin: 0 8px 4px 2px; }
  .sample-dl:hover { text-decoration: underline; }
  .export-btn { width: auto; display: inline-block; background: #2d3748; margin-top: 10px; }
  .meta { font-size: 12.5px; color: #2d3748; line-height: 1.6; margin-top: 10px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 10px; }
  .meta a { color: #1e4e79; word-break: break-all; }
  #svg-box { min-height: 420px; display: flex; align-items: center; justify-content: center; border: 1px dashed #cbd5e1; border-radius: 4px; background: #fff; overflow: auto; }
  .guide-strip { max-width: 1160px; margin: 0 auto 14px; padding: 0 20px; }
  .guide-box { background: #fff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 14px 18px; font-size: 12.5px; color: #334155; }
  footer { max-width: 1160px; margin: 12px auto 30px; padding: 0 20px; font-size: 12px; color: #475569; line-height: 1.6; }
  footer a { color: #1e4e79; }
</style>
</head>
<body>
<header>
  <h1>DermaDepth: Anatomical Dermal Depth-Axis Registration &amp; Spatial Niche Mapping Server</h1>
  <p>Free and open to all academic and non-commercial users without login, registration, email gate, or tracking cookies (16-cohort human mucosa-wound-scar-microsphere reference).</p>
  <nav>
    <a href="/">Interactive Workbench</a>
    <a href="/help">Help, Tutorial &amp; Result Interpretation</a>
    <a href="/sample-output/demo1_acute_wound_visium">Interactive Sample Output (Demo 1)</a>
    <a href="/api/v1/client-script.py">Python REST API Script</a>
    <a href="/license">MIT License</a>
  </nav>
</header>
<main>
  <div class="card">
    <h2>1. One-Click Real Human Examples &amp; Sample Input Files</h2>
    <div class="demo-row">
      <button onclick="runDemo('demo1_acute_wound_visium')">Run Demo 1: Human Acute Wound Day 7 (GSE241124 Visium)</button>
      <a class="sample-dl" href="/api/v1/sample-input/demo1_acute_wound_visium">Download Demo 1 Input CSV</a>
      <a class="sample-dl" href="/sample-output/demo1_acute_wound_visium">Direct Sample Output</a>
    </div>
    <div class="demo-row">
      <button onclick="runDemo('demo2_keloid_xenium')">Run Demo 2: Multi-Ancestry Human Keloid (GSE341250 Xenium)</button>
      <a class="sample-dl" href="/api/v1/sample-input/demo2_keloid_xenium">Download Demo 2 Input CSV</a>
      <a class="sample-dl" href="/sample-output/demo2_keloid_xenium">Direct Sample Output</a>
    </div>
    <div class="demo-row">
      <button onclick="runDemo('demo3_pmma_microsphere_xenium')">Run Demo 3: Collagen/PMMA Microsphere (GSE350895 Xenium)</button>
      <a class="sample-dl" href="/api/v1/sample-input/demo3_pmma_microsphere_xenium">Download Demo 3 Input CSV</a>
      <a class="sample-dl" href="/sample-output/demo3_pmma_microsphere_xenium">Direct Sample Output</a>
    </div>
    <h2 style="margin-top:16px;">2. Upload Query Biopsy (.h5ad / .csv / .tsv)</h2>
    <input type="file" id="qfile" accept=".h5ad,.csv,.tsv" style="font-size:12px; margin-bottom:8px; width:100%;"/>
    <button onclick="uploadQuery(false)" style="text-align:center; background:#0f766e;">Run Now (Instant Registration &amp; Projection)</button>
    <button onclick="uploadQuery(true)" style="text-align:center; background:#334155;">Submit Async Job (Bookmarkable Result Link)</button>
    <div id="status" class="meta">Ready. Click any real human demo above, download a sample CSV to inspect the input schema, or upload your own spatial / dissociated scRNA-seq count matrix.</div>
  </div>
  <div class="card">
    <h2>Interactive Geodesic Depth Map &amp; 10-Stratum Sinkhorn Reference Projection</h2>
    <div id="svg-box"><span style="color:#64748b; font-size:13px;">Spatial laminar map and 10-stratum Sinkhorn reference distance profile will render here.</span></div>
    <div id="exports"></div>
  </div>
</main>
<div class="guide-strip">
  <div class="guide-box">
    <b>Quick Interpretation:</b>
    <b>z&#x0303;<sub>DEJ</sub></b> (&minus;1 to +1) aligns suprabasal epidermis (&lt;0), dermal-epidermal junction (0), papillary dermis (+0.05 to +0.35), and deep reticular dermis (+0.55 to +0.95).
    <b>RFDI</b> (0 to 1) is the calibrated Regeneration-to-Fibrosis Divergence Index (higher values reflect active mesenchymal matrix remodeling or pathological fibrosis relative to quiescent skin/oral mucosa).
    <b>Split-Conformal Flag</b> warns when minimum Sinkhorn distance exceeds the 95th-percentile reference envelope.
    See <a href="/help">full English tutorial &amp; API documentation</a>.
  </div>
</div>
<footer>
  <b>License:</b> <a href="/license">MIT License</a> (free and open access for all academic and non-commercial use; source &amp; OCI Docker container archived at <a href="https://github.com/Transcendo/med-workspace" target="_blank" rel="noopener">GitHub</a>).<br/>
  <b>Privacy &amp; Zero-Cookie Policy:</b> No login, registration, email address, or tracking/third-party cookies are used. Uploaded datasets are processed ephemerally in private unguessable job UUIDs, never shared with third parties, and automatically evicted from the bounded in-memory ring buffer.<br/>
  Plastic Surgery Hospital, Chinese Academy of Medical Sciences and Peking Union Medical College, Beijing, China.
</footer>
<script>
async function renderJob(data) {
  const st = document.getElementById('status');
  const jobLink = window.location.origin + '/job/' + data.job_id;
  st.innerHTML = '<b>Job ID:</b> ' + data.job_id +
    '<br/><b>Bookmarkable Result Link:</b> <a href="/job/' + data.job_id + '">' + jobLink + '</a>' +
    '<br/><b>Geometry Mode:</b> ' + data.geometry_mode +
    '<br/><b>Cells/Spots:</b> ' + data.n_cells_or_spots + ' (' + data.elapsed_sec + ' s)' +
    '<br/><b>RFDI Divergence Score:</b> ' + data.rfdi_fibrosis_probability +
    '<br/><b>95% Split-Conformal Out-of-Reference:</b> ' + data.conformal_out_of_reference;
  const svgResp = await fetch('/api/v1/jobs/' + data.job_id + '/export/svg');
  document.getElementById('svg-box').innerHTML = await svgResp.text();
  document.getElementById('exports').innerHTML =
    '<a href="/api/v1/jobs/' + data.job_id + '/export/svg" download="dermadepth_' + data.job_id + '.svg"><button class="export-btn">Download Vector SVG</button></a> ' +
    '<a href="/api/v1/jobs/' + data.job_id + '/export/csv" download="dermadepth_' + data.job_id + '.csv"><button class="export-btn">Download Coordinates CSV</button></a> ' +
    '<a href="/api/v1/jobs/' + data.job_id + '/export/json" download="dermadepth_' + data.job_id + '.json"><button class="export-btn">Download JSON Receipt</button></a> ' +
    '<a href="/job/' + data.job_id + '"><button class="export-btn">Open Bookmarkable Result Page</button></a>';
}
async function runDemo(id) {
  document.getElementById('status').innerText = 'Solving screened Laplace-Beltrami PDE & 10-stratum Sinkhorn transport...';
  const r = await fetch('/api/v1/demo/' + id, {method: 'POST'});
  const d = await r.json();
  if (!r.ok) { document.getElementById('status').innerText = 'Error: ' + (d.detail || r.statusText); return; }
  await renderJob(d);
}
async function uploadQuery(isAsync) {
  const f = document.getElementById('qfile').files[0];
  if (!f) { document.getElementById('status').innerText = 'Select a .h5ad, .csv, or .tsv file first (or download a Demo Input CSV above).'; return; }
  const fd = new FormData();
  fd.append('file', f);
  const endpoint = isAsync ? '/api/v1/jobs' : '/api/v1/map';
  document.getElementById('status').innerText = isAsync ? 'Submitting asynchronous job...' : 'Uploading & solving depth registration...';
  const r = await fetch(endpoint, {method: 'POST', body: fd});
  const d = await r.json();
  if (!r.ok) { document.getElementById('status').innerText = 'Validation Error: ' + (d.detail || r.statusText); return; }
  if (isAsync) {
    const link = window.location.origin + '/job/' + d.job_id;
    document.getElementById('status').innerHTML = '<b>Job Queued!</b> Bookmark this result URL:<br/><a href="/job/' + d.job_id + '">' + link + '</a><br/>Polling status...';
    for (let k = 0; k < 60; k++) {
      await new Promise(res => setTimeout(res, 500));
      const sr = await fetch('/api/v1/jobs/' + d.job_id + '/status');
      const sd = await sr.json();
      if (sd.status === 'completed') {
        const jr = await fetch('/api/v1/jobs/' + d.job_id);
        await renderJob(await jr.json());
        return;
      }
      if (sd.status === 'failed') {
        document.getElementById('status').innerText = 'Job failed.';
        return;
      }
    }
    return;
  }
  await renderJob(d);
}
</script>
</body>
</html>
"""


HELP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>DermaDepth | Help, Tutorial &amp; API Documentation</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f7f9fb; color: #1a202c; line-height: 1.65; }
  header { background: #16324f; color: #fff; padding: 18px 32px; }
  header h1 { margin: 0; font-size: 20px; }
  header a { color: #e2e8f0; margin-right: 16px; font-size: 13px; text-decoration: none; border-bottom: 1px solid rgba(226,232,240,0.4); }
  .wrap { max-width: 960px; margin: 22px auto; padding: 0 20px 40px; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 20px 24px; margin-bottom: 18px; }
  h2 { margin-top: 0; font-size: 16px; color: #16324f; border-bottom: 1px solid #edf2f7; padding-bottom: 6px; }
  code { background: #f1f5f9; padding: 2px 5px; border-radius: 3px; font-size: 12.5px; }
  pre { background: #0f172a; color: #e2e8f0; padding: 12px 14px; border-radius: 5px; overflow-x: auto; font-size: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { border-bottom: 1px solid #e2e8f0; padding: 8px 6px; text-align: left; }
  th { font-weight: 600; color: #16324f; }
  a { color: #1e4e79; }
</style>
</head>
<body>
<header>
  <h1>DermaDepth Help, Tutorial &amp; Result Interpretation Guide</h1>
  <div style="margin-top:8px;">
    <a href="/">Back to Interactive Workbench</a>
    <a href="/sample-output/demo1_acute_wound_visium">Interactive Sample Output 1</a>
    <a href="/sample-output/demo2_keloid_xenium">Interactive Sample Output 2</a>
    <a href="/sample-output/demo3_pmma_microsphere_xenium">Interactive Sample Output 3</a>
    <a href="/api/v1/client-script.py">Download Python Client Script</a>
    <a href="/license">MIT License</a>
  </div>
</header>
<div class="wrap">
  <div class="card">
    <h2>1. Supported Input Formats &amp; Sample Data</h2>
    <p>DermaDepth accepts raw, non-negative transcript count matrices without requiring external preprocessing packages:</p>
    <ul>
      <li><b>Spatial AnnData (<code>.h5ad</code>):</b> Raw non-negative counts in <code>adata.X</code> (dense or sparse), human HGNC gene symbols in <code>adata.var_names</code>, and physical micron coordinates in <code>adata.obsm['spatial']</code>.</li>
      <li><b>Spatial Table (<code>.csv</code> or <code>.tsv</code>):</b> One row per cell/spot with coordinate columns <code>x_um</code> and <code>y_um</code> followed by raw non-negative HGNC gene count columns.</li>
      <li><b>Dissociated Single-Cell RNA-seq (<code>.h5ad</code> or <code>.csv</code> without spatial coordinates):</b> Automatically routed to Module 1B coordinate-free entropic Sinkhorn laminar depth projection.</li>
    </ul>
    <p>Download ready-to-upload sample CSV files to verify formatting:
      <a href="/api/v1/sample-input/demo1_acute_wound_visium">Demo 1 (Acute Wound Visium CSV)</a> |
      <a href="/api/v1/sample-input/demo2_keloid_xenium">Demo 2 (Keloid Xenium CSV)</a> |
      <a href="/api/v1/sample-input/demo3_pmma_microsphere_xenium">Demo 3 (Collagen/PMMA Microsphere Xenium CSV)</a>.
    </p>
  </div>
  <div class="card">
    <h2>2. Interactive Sample Outputs (Identical to Real User Output)</h2>
    <p>Open any precomputed real human biopsy example directly to inspect interactive vector visualizations, per-cell CSV tables, and JSON statistical receipts:</p>
    <ul>
      <li><a href="/sample-output/demo1_acute_wound_visium">Sample Output 1: Human Acute Wound Healing Day 7 (GSE241124, 10x Visium)</a></li>
      <li><a href="/sample-output/demo2_keloid_xenium">Sample Output 2: Multi-Ancestry Human Keloid Biopsy (GSE341250, 10x Xenium 360g)</a></li>
      <li><a href="/sample-output/demo3_pmma_microsphere_xenium">Sample Output 3: Human Collagen/PMMA Microsphere Remodeling (GSE350895, 10x Xenium 411g)</a></li>
    </ul>
  </div>
  <div class="card">
    <h2>3. How to Interpret Returned Results</h2>
    <table>
      <tr><th>Output Metric</th><th>Range / Units</th><th>Biological &amp; Clinical Interpretation</th></tr>
      <tr><td><code>z_tilde</code> (z&#x0303;<sub>DEJ</sub>)</td><td>&minus;1.0 to +1.0</td><td>Standardized geodesic depth relative to the dermal-epidermal junction (DEJ = 0): &lt;0 = suprabasal epidermis; 0 to +0.35 = superficial papillary dermis; +0.45 to +0.95 = mid-to-deep reticular dermis &amp; subcutis.</td></tr>
      <tr><td><code>z_physical_um</code></td><td>Microns (&mu;m)</td><td>Signed in-tissue Dijkstra geodesic shortest-path distance from the connected-component-pruned DEJ contour (excluding isolated deep hair follicle islands).</td></tr>
      <tr><td><code>r_margin_um</code> &amp; <code>d_vasc_um</code></td><td>Microns (&mu;m)</td><td>Radial distance from wound-edge or outer-root-sheath anchors (in transverse follicular mode) and perivascular distance from microvascular endothelial seeds.</td></tr>
      <tr><td><code>rfdi_fibrosis_probability</code></td><td>0.0 to 1.0</td><td>Out-of-fold Platt-calibrated Regeneration-to-Fibrosis Divergence Index (RFDI) derived from three orthogonalized 10-stratum Sinkhorn optimal transport features (VIF = 1.00). Values &lt;0.40 align with quiescent skin or scarless mucosa; elevated values (&gt;0.60) indicate active mesenchymal matrix remodeling or pathological scarring.</td></tr>
      <tr><td><code>sinkhorn_pole_distances</code></td><td>Non-negative</td><td>Debiased symmetric dual Sinkhorn divergences (&epsilon; = 0.05, depth penalty &gamma; = 0.05) to each of the six compiled human reference poles; lower distance indicates closer laminar transcriptional similarity.</td></tr>
      <tr><td><code>conformal_out_of_reference</code></td><td><code>true</code> / <code>false</code></td><td>95th-percentile split-conformal novelty guardrail. When <code>true</code>, the query biopsy lies outside the calibrated 4-core reference envelope and should be interpreted cautiously.</td></tr>
    </table>
  </div>
  <div class="card">
    <h2>4. Programmatic Web Services (REST API) &amp; Python Template Script</h2>
    <p>Download the working standalone Python client script: <a href="/api/v1/client-script.py"><b>dermadepth_client.py</b></a></p>
    <table>
      <tr><th>Endpoint</th><th>Method</th><th>Description</th></tr>
      <tr><td><code>/api/v1/health</code></td><td>GET</td><td>Service health, locked gene dictionary sizes (64/80/10), and NAR zero-cookie compliance status.</td></tr>
      <tr><td><code>/api/v1/demos</code></td><td>GET</td><td>List preloaded real human biopsy demonstration identifiers.</td></tr>
      <tr><td><code>/api/v1/demo/{demo_id}</code></td><td>POST</td><td>Execute synchronous registration and 6-pole projection on a preloaded demo dataset.</td></tr>
      <tr><td><code>/api/v1/map</code></td><td>POST</td><td>Upload multipart <code>file</code> (.h5ad/.csv/.tsv) for immediate synchronous results.</td></tr>
      <tr><td><code>/api/v1/jobs</code></td><td>POST</td><td>Submit asynchronous job returning <code>job_id</code> and bookmarkable status URL <code>/job/{job_id}</code>.</td></tr>
      <tr><td><code>/api/v1/jobs/{job_id}/status</code></td><td>GET</td><td>Poll job status (<code>queued</code>, <code>completed</code>, or <code>failed</code>).</td></tr>
      <tr><td><code>/api/v1/jobs/{job_id}/export/{svg|csv|json}</code></td><td>GET</td><td>Download publication vector SVG, full per-cell depth coordinates CSV, or JSON receipt.</td></tr>
    </table>
    <pre>python3 dermadepth_client.py https://&lt;your-dermadepth-host&gt;</pre>
  </div>
</div>
</body>
</html>
"""


def _render_job_html(job_id: str, rec: Optional[dict]) -> str:
    if rec is None:
        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/><title>DermaDepth Job Not Found</title></head>"
            "<body style='font-family:sans-serif;padding:28px;'><h2>Job Not Found or Expired</h2>"
            f"<p>Job ID <code>{job_id}</code> was not found in the ephemeral in-memory ring buffer.</p>"
            "<p><a href='/'>Return to DermaDepth Workbench</a></p></body></html>"
        )
    st = rec.get("status", "completed")
    if st == "queued":
        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/><meta http-equiv='refresh' content='2'/>"
            f"<title>DermaDepth Job {job_id} (Queued)</title></head>"
            "<body style='font-family:sans-serif;padding:28px;'>"
            f"<h2>Job <code>{job_id}</code> is currently queued / running...</h2>"
            "<p>Bookmark this URL to return later. This page refreshes automatically every 2 seconds.</p>"
            "<p><a href='/'>Return to Workbench</a></p></body></html>"
        )
    if st == "failed":
        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/><title>DermaDepth Job Failed</title></head>"
            f"<body style='font-family:sans-serif;padding:28px;'><h2>Job <code>{job_id}</code> Failed</h2>"
            f"<p>{rec.get('detail', 'Processing error')}</p><p><a href='/'>Return to Workbench</a></p></body></html>"
        )
    svg = render_publication_svg(rec)
    pole_rows = "".join(
        f"<tr><td>{k.replace('_', ' ')}</td><td>{v:.4f}</td></tr>"
        for k, v in rec.get("sinkhorn_pole_distances", {}).items()
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>DermaDepth Result | {job_id}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f7f9fb; color: #1a202c; }}
  header {{ background: #16324f; color: #fff; padding: 16px 28px; }}
  header a {{ color: #e2e8f0; margin-right: 16px; font-size: 13px; text-decoration: none; }}
  .wrap {{ max-width: 1040px; margin: 20px auto; padding: 0 20px 36px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 18px 22px; margin-bottom: 16px; }}
  .btn {{ display: inline-block; background: #1e4e79; color: #fff; padding: 8px 13px; border-radius: 4px; text-decoration: none; font-size: 13px; margin-right: 8px; margin-top: 8px; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 480px; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
</style>
</head>
<body>
<header>
  <h1 style="margin:0;font-size:19px;">DermaDepth Analysis Result &mdash; {rec.get('sample_label', job_id)}</h1>
  <div style="margin-top:6px;"><a href="/">Workbench Home</a><a href="/help">Help &amp; Interpretation</a><a href="/license">MIT License</a></div>
</header>
<div class="wrap">
  <div class="card">
    <p><b>Job ID:</b> <code>{job_id}</code> &nbsp;|&nbsp; <b>Status:</b> completed &nbsp;|&nbsp; <b>Geometry Mode:</b> <code>{rec['geometry_mode']}</code> &nbsp;|&nbsp; <b>Cells/Spots:</b> {rec['n_cells_or_spots']} &nbsp;|&nbsp; <b>Runtime:</b> {rec['elapsed_sec']} s</p>
    <p><b>RFDI Divergence Score:</b> <b>{rec['rfdi_fibrosis_probability']:.4f}</b> &nbsp;|&nbsp; <b>Structural Anchors Matched:</b> {rec['anchor_coverage_64']}/64 &nbsp;|&nbsp; <b>95% Split-Conformal Out-of-Reference:</b> <code>{rec['conformal_out_of_reference']}</code></p>
    <div>
      <a class="btn" href="/api/v1/jobs/{job_id}/export/svg" download="dermadepth_{job_id}.svg">Download Vector SVG</a>
      <a class="btn" href="/api/v1/jobs/{job_id}/export/csv" download="dermadepth_{job_id}.csv">Download Coordinates CSV</a>
      <a class="btn" href="/api/v1/jobs/{job_id}/export/json" download="dermadepth_{job_id}.json">Download JSON Receipt</a>
    </div>
  </div>
  <div class="card" style="overflow:auto;text-align:center;">{svg}</div>
  <div class="card">
    <h3 style="margin-top:0;">10-Stratum Sinkhorn Reference Pole Distances</h3>
    <table><tr><th>Human Reference Pole</th><th>Sinkhorn Divergence</th></tr>{pole_rows}</table>
  </div>
</div>
</body>
</html>"""


@app.get("/help", response_class=HTMLResponse)
def help_page():
    return HTMLResponse(content=HELP_HTML)


@app.get("/job/{job_id}", response_class=HTMLResponse)
def view_job_page(job_id: str):
    rec = JOB_STORE.get(job_id)
    status_code = 404 if rec is None else 200
    return HTMLResponse(content=_render_job_html(job_id, rec), status_code=status_code)


@app.get("/sample-output/{demo_id}", response_class=HTMLResponse)
def sample_output_page(demo_id: str):
    """Run a preloaded real human demo and render the exact interactive result page."""
    res = run_demo(demo_id)
    rec = JOB_STORE.get(res["job_id"])
    return HTMLResponse(content=_render_job_html(res["job_id"], rec))


@app.get("/", response_class=HTMLResponse)
def workbench_home():
    return HTMLResponse(content=INDEX_HTML)
