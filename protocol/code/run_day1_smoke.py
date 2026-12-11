#!/usr/bin/env python3
"""Day-1 Quarantined Smoke & Kill-Switch Validator for DermaDepth (Gates S1, S2, S3).

Strictly quarantined to:
1. `GSE308929` (`GSM9256395` Section D2 & `GSM9256396` Section D1, single-donor facial full-thickness
   10x Visium HD, permanently excluded from all Phase-2 confirmatory Table 2A/2B statistics).
2. Deterministic undulating-DEJ + 40%-ulcerated spatial tissue phantom (`5,000` cells) with exact
   analytic laminar ground truth z_star.
3. Apple M4 CPU latency & peak RSS scaling sweep (`4k`, `10k`, `30k`, `50k`, `127,333` cells).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import resource
import sys
import time
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

from dermadepth_math_core import (
    ANCHOR_SOLVE_GENES,
    LAMINAR_EVAL_GENES,
    build_tissue_mesh_and_laplacian,
    compute_eval_laminar_target,
    solve_dermal_depth_pde,
    verify_dictionary_integrity,
)

# Official 10x Xenium Human Skin Base Panel (~260 genes) core subset + conserved skin markers
# used for Gate S2 panel-truncation stability verification on real Visium HD counts.
XENIUM_SKIN_260_CORE = sorted(
    {
        # Conserved epidermal, DEJ, papillary, reticular, hypodermal, vascular, follicular, immune markers
        "KRT1", "KRT10", "KRTDAP", "DMKN", "LORICRIN", "IVL", "CSTA", "SPRR1B", "CALML5", "DSC1", "DSG1",
        "KRT5", "KRT14", "COL17A1", "ITGB4", "ITGA6", "LAMB3", "TP63", "DST", "CDH3", "CXCL14", "TACSTD2",
        "COL18A1", "APCDD1", "WNT5A", "CLEC3B", "PDPN", "NKD2", "LEF1", "PTCH1", "EDNRB", "RGCC",
        "MFAP5", "SLPI", "ELN", "FBLN1", "FBLN2", "GSN", "CFD", "MGP", "PLIN1", "ADIPOQ", "CD36", "C7",
        "PECAM1", "VWF", "CLDN5", "CDH5", "ENG", "PLVAP",
        "KRT15", "SOX9", "LGR5", "KRT71", "LHX2",
        "POSTN", "COMP", "ASPN", "COL1A1", "COL1A2", "COL3A1", "FN1", "TGFB1", "SPARC", "ACTA2", "RGS5",
        "MCAM", "PDGFRB", "NOTCH3", "ACKR1", "SELE", "DCN", "LUM", "SFRP2", "PTGDS", "NTN1", "DIO2",
        "COL7A1", "KRT19", "ITGA3", "KRT6A", "EGFR", "JAG1", "NOTCH1", "SFN", "AQP3", "FLG", "DSP",
        "PKP1", "TGM1", "KRT2", "SPINK5", "KLK5", "KLK7", "FABP4", "LPL", "FASN", "SCD", "RBP4",
        "CD3D", "CD3E", "CD4", "CD8A", "FOXP3", "GZMB", "NKG7", "CD68", "CD163", "MRC1", "LYZ", "AIF1",
        "C1QA", "C1QB", "S100A8", "S100A9", "IL1B", "TNF", "CXCL8", "CCL2", "CCL19", "CCR7", "CD1C",
        "CLEC9A", "LAMP3", "KIT", "TPSAB1", "MS4A1", "CD79A", "MZB1", "PMEL", "MLANA", "TYRP1", "DCT",
        "SOX10", "MPZ", "S100B", "NGFR", "MKI67", "TOP2A", "PCNA", "VIM", "DES", "MYH11", "TAGLN",
        "MMP1", "MMP2", "MMP9", "TIMP1", "TIMP3", "LOX", "LOXL2", "CTGF", "CYR61", "THBS1", "SERPINE1",
        "WNT2", "SFRP1", "DKK1", "DKK3", "CXCL12", "CXCR4", "IL6", "STAT3", "STAT6", "IL4R", "IL13RA1",
    }
)


def resolve_paths() -> Tuple[Path, Path]:
    paper_root = Path(__file__).resolve().parents[2]
    ws_root = Path(__file__).resolve().parents[6]
    return ws_root, paper_root


def load_10x_visium_hd_macrogrid(
    h5_path: Path,
    parquet_gz_path: Path,
    scalefactors_gz_path: Path,
    macro_bin_um: float = 32.0,
    min_umi: int = 40,
) -> Tuple[np.ndarray, sparse.csr_matrix, List[str], dict]:
    """Load 10x Visium HD counts + physical coordinates and aggregate to 32 um single-cell-scale bins."""
    with gzip.open(scalefactors_gz_path, "rt", encoding="utf-8") as f:
        sf = json.load(f)

    # Determine micron-per-pixel factor from 10x Visium HD scalefactors
    spot_diam_px = float(sf.get("spot_diameter_fullres", 16.0))
    bin_size_um = float(sf.get("bin_size_um", 8.0))
    um_per_px = float(sf.get("microns_per_pixel", bin_size_um / max(spot_diam_px, 1e-6)))

    with gzip.open(parquet_gz_path, "rb") as f:
        pos_df = pd.read_parquet(f)

    # Normalize column names across SpaceRanger HD versions
    cols = {c.lower(): c for c in pos_df.columns}
    bc_col = cols.get("barcode", pos_df.columns[0])
    in_col = cols.get("in_tissue", "in_tissue")
    px_row_col = cols.get("pxl_row_in_fullres", cols.get("array_row"))
    px_col_col = cols.get("pxl_col_in_fullres", cols.get("array_col"))

    pos_in = pos_df[pos_df[in_col] == 1].copy()
    pos_in["x_um"] = pos_in[px_col_col].astype(np.float64) * um_per_px
    pos_in["y_um"] = pos_in[px_row_col].astype(np.float64) * um_per_px

    with h5py.File(h5_path, "r") as h5:
        grp = h5["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(grp["shape"][:])
        barcodes = [b.decode("utf-8") for b in grp["barcodes"][:]]
        gene_names = [g.decode("utf-8").upper() for g in grp["features"]["name"][:]]
        # csc (genes x barcodes) -> transpose to csr (barcodes x genes)
        mat_csc = sparse.csc_matrix((data, indices, indptr), shape=shape)
        mat_csr = mat_csc.T.tocsr()

    bc_to_idx = {b: i for i, b in enumerate(barcodes)}
    valid_mask = pos_in[bc_col].isin(bc_to_idx)
    pos_in = pos_in[valid_mask].reset_index(drop=True)
    row_idxs = np.fromiter((bc_to_idx[b] for b in pos_in[bc_col]), dtype=np.int64, count=len(pos_in))
    mat_in = mat_csr[row_idxs, :]

    # Collapse duplicate HGNC gene symbols cleanly via sparse projection
    uniq_genes, inv_g = np.unique(gene_names, return_inverse=True)
    g_proj = sparse.coo_matrix(
        (np.ones(len(gene_names), dtype=np.float32), (np.arange(len(gene_names)), inv_g)),
        shape=(len(gene_names), len(uniq_genes)),
    ).tocsr()
    mat_in = (mat_in @ g_proj).tocsr()

    # Aggregate ultradense 2um/8um sub-bins into 32um single-cell-scale physical macro-bins
    gx = np.floor(pos_in["x_um"].to_numpy() / macro_bin_um).astype(np.int64)
    gy = np.floor(pos_in["y_um"].to_numpy() / macro_bin_um).astype(np.int64)
    grid_keys = gx * 1_000_000 + gy
    uniq_keys, inv_b = np.unique(grid_keys, return_inverse=True)
    n_macro = len(uniq_keys)

    b_proj = sparse.coo_matrix(
        (np.ones(len(inv_b), dtype=np.float32), (inv_b, np.arange(len(inv_b)))),
        shape=(n_macro, len(inv_b)),
    ).tocsr()
    macro_counts = (b_proj @ mat_in).tocsr()
    counts_per_bin = np.bincount(inv_b).astype(np.float64)
    x_macro = np.bincount(inv_b, weights=pos_in["x_um"].to_numpy()) / counts_per_bin
    y_macro = np.bincount(inv_b, weights=pos_in["y_um"].to_numpy()) / counts_per_bin
    coords_macro = np.column_stack([x_macro, y_macro])

    umi_totals = np.asarray(macro_counts.sum(axis=1)).ravel()
    keep = umi_totals >= min_umi
    meta = {
        "n_raw_barcodes": int(len(barcodes)),
        "n_in_tissue_subbins": int(len(pos_in)),
        "n_macro_bins_pre_qc": int(n_macro),
        "n_macro_bins_qc": int(np.sum(keep)),
        "um_per_px": round(um_per_px, 5),
        "macro_bin_um": macro_bin_um,
    }
    return coords_macro[keep], macro_counts[keep], uniq_genes.tolist(), meta


def pca1d_baseline(coords_um: np.ndarray, log_expr: sparse.csr_matrix, genes: List[str]) -> np.ndarray:
    """Baseline A0: Linear PCA-1D geometric axis oriented from suprabasal/basal toward deep dermis."""
    centered = coords_um - coords_um.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj1 = centered @ vt[0]
    proj2 = centered @ vt[1]
    # Pick whichever orthogonal axis aligns better with KRT14/KRT10 anchor gradient, still purely linear!
    g_map = {g: i for i, g in enumerate(genes)}
    epi_idxs = [g_map[g] for g in ("KRT1", "KRT10", "KRT5", "KRT14") if g in g_map]
    epi_sig = np.asarray(log_expr[:, epi_idxs].mean(axis=1)).ravel() if epi_idxs else np.zeros(len(coords_um))
    r1 = spearmanr(proj1, epi_sig).statistic if np.std(epi_sig) > 0 else 0.0
    r2 = spearmanr(proj2, epi_sig).statistic if np.std(epi_sig) > 0 else 0.0
    best = proj1 if abs(r1) >= abs(r2) else proj2
    best_r = r1 if abs(r1) >= abs(r2) else r2
    return -best if best_r > 0 else best


def outer_contour_geodesic_baseline(coords_um: np.ndarray, log_expr: sparse.csr_matrix, genes: List[str]) -> np.ndarray:
    """Baseline A1: Geodesic distance from outer superficial tissue contour."""
    _, dist_graph = build_tissue_mesh_and_laplacian(coords_um, k_neighbors=8, max_edge_um=120.0)
    tree = cKDTree(coords_um)
    dists, _ = tree.query(coords_um, k=min(12, len(coords_um)))
    # Boundary cells have larger k-th neighbor radius (convex/alpha hull proxy)
    k_rad = dists[:, -1]
    is_boundary = k_rad >= np.percentile(k_rad, 88)
    g_map = {g: i for i, g in enumerate(genes)}
    epi_idxs = [g_map[g] for g in ("KRT1", "KRT10", "KRT5", "KRT14") if g in g_map]
    epi_sig = np.asarray(log_expr[:, epi_idxs].mean(axis=1)).ravel() if epi_idxs else np.ones(len(coords_um))
    top_seeds = is_boundary & (epi_sig >= np.percentile(epi_sig[is_boundary], 65))
    if not np.any(top_seeds):
        top_seeds = is_boundary
    from scipy.sparse.csgraph import dijkstra
    geod = dijkstra(dist_graph, directed=False, indices=np.flatnonzero(top_seeds), min_only=True)
    bad = ~np.isfinite(geod)
    if np.any(bad):
        geod[bad] = np.nanmax(geod[~bad]) if np.any(~bad) else 0.0
    return geod


def rotate_coords(coords_um: np.ndarray, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
    c = coords_um.mean(axis=0, keepdims=True)
    return (coords_um - c) @ rot.T + c


def build_ulcerated_wavy_phantom(n_cells: int = 5000, seed: int = 20261209) -> Tuple[np.ndarray, sparse.csr_matrix, List[str], np.ndarray]:
    """Deterministic curved + rete-ridge (80 um) + 40% central ulcerated mathematical tissue phantom."""
    rng = np.random.default_rng(seed)
    all_genes = sorted(
        {g for _, gs in ANCHOR_SOLVE_GENES.values() for g in gs}
        | {g for _, gs in LAMINAR_EVAL_GENES.values() for g in gs}
    )
    g_idx = {g: i for i, g in enumerate(all_genes)}

    x = rng.uniform(0.0, 2000.0, size=n_cells)
    z_star = rng.uniform(-0.35, 1.0, size=n_cells)
    # Central 40% [600, 1400 um] is an ulcerated wound bed lacking epidermis (z_star >= 0.02 only)
    in_ulcer = (x >= 600.0) & (x <= 1400.0)
    z_star[in_ulcer] = np.abs(z_star[in_ulcer]) * 0.98 + 0.02

    # Undulating macroscopic tissue arch (250 um) + rete ridges (80 um sinusoid)
    dej_y = 250.0 * np.sin(np.pi * x / 2000.0) + 80.0 * np.sin(2.0 * np.pi * x / 180.0)
    y = dej_y + np.where(z_star >= 0.0, z_star * 1100.0, z_star * 220.0)
    coords = rotate_coords(np.column_stack([x, y]), deg=37.0)

    expr = np.zeros((n_cells, len(all_genes)), dtype=np.float32)
    profiles = [
        (-0.30, 0.16, ANCHOR_SOLVE_GENES["suprabasal_epithelium"][1] + LAMINAR_EVAL_GENES["eval_suprabasal"][1]),
        (0.00, 0.10, ANCHOR_SOLVE_GENES["basal_dej_junction"][1] + LAMINAR_EVAL_GENES["eval_junctional"][1]),
        (0.25, 0.20, ANCHOR_SOLVE_GENES["papillary_lamina_propria"][1] + LAMINAR_EVAL_GENES["eval_papillary"][1]),
        (0.80, 0.30, ANCHOR_SOLVE_GENES["deep_reticular_hypodermis"][1] + LAMINAR_EVAL_GENES["eval_reticular"][1] + LAMINAR_EVAL_GENES["eval_subcutis"][1]),
    ]
    for mu, sig, glist in profiles:
        rate = 3.5 * np.exp(-0.5 * ((z_star - mu) / sig) ** 2)
        for g in glist:
            expr[:, g_idx[g]] = np.log1p(rng.poisson(lam=rate + 0.05))

    return coords, sparse.csr_matrix(expr), all_genes, z_star


def peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS ru_maxrss is in bytes; on Linux it is in kilobytes
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def benchmark_scaling_sla(genes: List[str]) -> List[dict]:
    """Gate S3: Measure CPU wall-clock latency across 4k / 10k / 30k / 50k / 127,333 cells on Apple M4."""
    rng = np.random.default_rng(42)
    solve_genes = [g for _, gs in ANCHOR_SOLVE_GENES.values() for g in gs]
    tiers = []
    for n_cells in (4000, 10000, 30000, 50000, 127333):
        x = rng.uniform(0.0, 3500.0, size=n_cells)
        z = rng.uniform(-0.25, 1.0, size=n_cells)
        y = 120.0 * np.sin(2.0 * np.pi * x / 400.0) + z * 1200.0
        coords = np.column_stack([x, y]).astype(np.float64)

        mat = np.zeros((n_cells, len(solve_genes)), dtype=np.float32)
        mat[z < -0.05, :12] = 2.0
        mat[np.abs(z) <= 0.05, 12:26] = 2.5
        mat[(z > 0.05) & (z <= 0.40), 26:38] = 2.0
        mat[z > 0.40, 38:52] = 2.0
        csr = sparse.csr_matrix(mat)

        t0 = time.perf_counter()
        max_edge = 120.0 if n_cells <= 10000 else 55.0
        res = solve_dermal_depth_pde(coords, csr, solve_genes, lam=0.15, max_edge_um=max_edge)
        dt = time.perf_counter() - t0
        tiers.append(
            {
                "n_cells": n_cells,
                "elapsed_sec": round(dt, 4),
                "geometry_mode": res.geometry_mode,
                "peak_rss_mb": round(peak_rss_mb(), 2),
            }
        )
        print(f"  [SLA Tier N={n_cells:7d}] latency={dt:6.3f}s | mode={res.geometry_mode} | peak_rss={peak_rss_mb():.1f} MB")
    return tiers


def main() -> int:
    verify_dictionary_integrity()
    ws_root, paper_root = resolve_paths()
    data_dir = ws_root / "datasets" / "geo-gse308929-human-skin-visiumhd" / "data"

    print("=== [1/3] Gate S1 & S2 on Real Quarantined Human Facial Visium HD (GSE308929) ===")
    section_results = {}
    for sec_id, prefix in (("GSM9256395_D2", "GSM9256395_D2"), ("GSM9256396_D1", "GSM9256396_D1")):
        t0 = time.perf_counter()
        coords, counts, genes, meta = load_10x_visium_hd_macrogrid(
            data_dir / f"{prefix}_filtered_feature_bc_matrix.h5",
            data_dir / f"{prefix}_tissue_positions.parquet.gz",
            data_dir / f"{prefix}_scalefactors_json.json.gz",
            macro_bin_um=32.0,
            min_umi=40,
        )
        # Log1p CP1K normalization
        umi = np.maximum(np.asarray(counts.sum(axis=1)).ravel(), 1.0)
        log_expr = (sparse.diags(1000.0 / umi) @ counts).tocsr()
        log_expr.data = np.log1p(log_expr.data)

        pde_res = solve_dermal_depth_pde(coords, log_expr, genes, lam=0.15, max_edge_um=120.0)
        dt_solve = time.perf_counter() - t0
        y_eval = compute_eval_laminar_target(log_expr, genes)

        rho_pde = abs(float(spearmanr(pde_res.z_tilde, y_eval).statistic))
        rho_pca = abs(float(spearmanr(pca1d_baseline(coords, log_expr, genes), y_eval).statistic))
        rho_contour = abs(float(spearmanr(outer_contour_geodesic_baseline(coords, log_expr, genes), y_eval).statistic))

        # 20-stratum laminar profile monotonicity (denoising ~1-UMI/32um-bin Poisson zero-inflation)
        q_edges = np.quantile(pde_res.z_tilde, np.linspace(0.0, 1.0, 21))
        b_assign = np.digitize(pde_res.z_tilde, q_edges[1:-1])
        stratum_z = [float(pde_res.z_tilde[b_assign == b].mean()) for b in range(20) if np.any(b_assign == b)]
        stratum_y = [float(y_eval[b_assign == b].mean()) for b in range(20) if np.any(b_assign == b)]
        rho_stratum20 = abs(float(spearmanr(stratum_z, stratum_y).statistic))

        # Rotation invariance (+45 deg)
        coords_rot45 = rotate_coords(coords, 45.0)
        pde_rot45 = solve_dermal_depth_pde(coords_rot45, log_expr, genes, lam=0.15, max_edge_um=120.0)
        rot45_r = float(pearsonr(pde_res.z_tilde, pde_rot45.z_tilde).statistic)
        pca_rot45_rho = abs(float(spearmanr(pca1d_baseline(coords_rot45, log_expr, genes), y_eval).statistic))

        # Gate S2: Truncate 18,085 whole-transcriptome down to 260-gene Xenium skin panel
        g_set_260 = set(XENIUM_SKIN_260_CORE)
        keep_cols = [i for i, g in enumerate(genes) if g in g_set_260]
        genes_260 = [genes[i] for i in keep_cols]
        counts_260 = counts[:, keep_cols].tocsr()
        umi_260 = np.maximum(np.asarray(counts_260.sum(axis=1)).ravel(), 1.0)
        log_260 = (sparse.diags(1000.0 / umi_260) @ counts_260).tocsr()
        log_260.data = np.log1p(log_260.data)

        pde_260 = solve_dermal_depth_pde(coords, log_260, genes_260, lam=0.15, max_edge_um=120.0)
        panel260_r = float(pearsonr(pde_res.z_tilde, pde_260.z_tilde).statistic)
        abs_err_um = np.abs(pde_res.z_physical_um - pde_260.z_physical_um)
        panel260_mae_um = float(np.median(abs_err_um))
        panel260_mean_err_um = float(np.mean(abs_err_um))
        panel260_p90_err_um = float(np.percentile(abs_err_um, 90))

        section_results[sec_id] = {
            "meta": meta,
            "geometry_mode": pde_res.geometry_mode,
            "anchor_coverage_wt": pde_res.anchor_coverage,
            "anchor_coverage_xenium260": pde_260.anchor_coverage,
            "load_and_solve_sec": round(dt_solve, 3),
            "spearman_rho_raw_32um_bin_pde": round(rho_pde, 4),
            "spearman_rho_20stratum_laminar_pde": round(rho_stratum20, 4),
            "spearman_rho_pca1d": round(rho_pca, 4),
            "spearman_rho_pca1d_rot45": round(pca_rot45_rho, 4),
            "spearman_rho_contour_geodesic": round(rho_contour, 4),
            "delta_rho_vs_pca1d": round(rho_pde - rho_pca, 4),
            "rotation_45deg_concordance_r": round(rot45_r, 6),
            "panel260_truncation_concordance_r": round(panel260_r, 4),
            "panel260_median_abs_error_um": round(panel260_mae_um, 2),
            "panel260_mean_abs_error_um": round(panel260_mean_err_um, 2),
            "panel260_p90_abs_error_um": round(panel260_p90_err_um, 2),
        }
        print(
            f"  [{sec_id}] bins={meta['n_macro_bins_qc']} | rho_PDE={rho_pde:.4f} vs PCA1D={rho_pca:.4f} "
            f"(Δ={rho_pde-rho_pca:+.4f}) vs Contour={rho_contour:.4f} | rot45_r={rot45_r:.5f} | "
            f"Xenium260_r={panel260_r:.4f} (med_err={panel260_mae_um:.1f} um)"
        )

    print("=== [2/3] Ulcerated + Curved Rete-Ridge Phantom Verification ===")
    ph_coords, ph_expr, ph_genes, z_star = build_ulcerated_wavy_phantom(n_cells=5000)
    ph_res = solve_dermal_depth_pde(ph_coords, ph_expr, ph_genes, lam=0.15, max_edge_um=120.0)
    ph_r = float(pearsonr(ph_res.z_tilde, z_star).statistic)
    ph_pca_r = abs(float(pearsonr(pca1d_baseline(ph_coords, ph_expr, ph_genes), z_star).statistic))
    print(f"  [Ulcerated Phantom] mode={ph_res.geometry_mode} | DermaDepth_r={ph_r:.4f} vs PCA1D_r={ph_pca_r:.4f}")

    print("=== [3/3] Gate S3 Apple M4 CPU Latency & Peak RSS Scaling ===")
    sla_tiers = benchmark_scaling_sla(ph_genes)

    mean_rho_raw = float(np.mean([v["spearman_rho_raw_32um_bin_pde"] for v in section_results.values()]))
    mean_rho_stratum = float(np.mean([v["spearman_rho_20stratum_laminar_pde"] for v in section_results.values()]))
    mean_delta_pca = float(np.mean([v["delta_rho_vs_pca1d"] for v in section_results.values()]))
    mean_p260_r = float(np.mean([v["panel260_truncation_concordance_r"] for v in section_results.values()]))
    mean_p260_mae = float(np.mean([v["panel260_median_abs_error_um"] for v in section_results.values()]))
    mean_p260_mean_err = float(np.mean([v["panel260_mean_abs_error_um"] for v in section_results.values()]))
    lat_30k = next(t["elapsed_sec"] for t in sla_tiers if t["n_cells"] == 30000)
    lat_50k = next(t["elapsed_sec"] for t in sla_tiers if t["n_cells"] == 50000)

    gates = {
        "Gate_S1_20stratum_laminar_rho_ge_078": mean_rho_stratum >= 0.78,
        "Gate_S1_delta_rho_vs_pca1d_ge_012": mean_delta_pca >= 0.12,
        "Gate_S1_ulcer_phantom_r_ge_095": ph_r >= 0.95,
        "Gate_S2_panel260_r_ge_090": mean_p260_r >= 0.90,
        "Gate_S2_panel260_mae_lt_35um": mean_p260_mae < 35.0,
        "Gate_S3_cpu_30k_lt_6s": lat_30k < 6.0,
        "Gate_S3_nar_50k_lt_10s": lat_50k < 10.0,
    }
    summary = {
        "quarantined_cohort": "GSE308929",
        "hardware": "Apple M4 (10-core CPU, 24 GB Unified RAM, macOS)",
        "mean_spearman_rho_raw_32um_bin_pde": round(mean_rho_raw, 4),
        "mean_spearman_rho_20stratum_laminar_pde": round(mean_rho_stratum, 4),
        "mean_delta_rho_vs_pca1d": round(mean_delta_pca, 4),
        "ulcerated_phantom_r": round(ph_r, 4),
        "ulcerated_phantom_pca1d_r": round(ph_pca_r, 4),
        "mean_panel260_concordance_r": round(mean_p260_r, 4),
        "mean_panel260_median_abs_error_um": round(mean_p260_mae, 2),
        "mean_panel260_mean_abs_error_um": round(mean_p260_mean_err, 2),
        "sections": section_results,
        "apple_m4_sla_scaling": sla_tiers,
        "gate_checks": gates,
        "overall_smoke_status": "PASS" if all(gates.values()) else "CHECK_GATES",
    }
    out_path = paper_root / "work" / "day1_smoke_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Day-1 Quarantined Smoke Summary] status={summary['overall_smoke_status']} -> {out_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
