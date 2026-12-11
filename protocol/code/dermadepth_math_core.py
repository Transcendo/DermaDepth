#!/usr/bin/env python3
"""DermaDepth Core Mathematical Engine v1.1 (Geodesic PDE + Within-Subpanel Sinkhorn Projection).

Aligned 1:1 with study-protocol.md v1.1 (Post-Round-1 Clean-Room Audit):
1. Complete locked 64-gene Anchor-Solve (G_solve), 80-gene strictly vertical-monotonic Laminar-Eval
   (G_eval), and 10-gene Perivascular Mural Eval (G_vasc_eval) dictionaries with 0% overlap and
   0% fibrotic outcome marker leakage.
2. In-tissue graph-geodesic physical micron distance (`scipy.sparse.csgraph.dijkstra` inside Omega)
   preventing Euclidean short-circuiting across concave tissue clefts, follicles, or ulcer beds.
3. Coordinate-free dissociated `scRNA-seq -> Dermal Depth` posterior entropic Sinkhorn assignment
   (Module 1B).
4. Within-Subpanel CP1K normalization over G_active = G_train_core & G_query eliminating the 20-50x
   Visium-vs-Xenium UMI denominator shift under strict Train-Only Fit isolation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

RANDOM_SEED = 20261209
_DETERMINISTIC_RNG = np.random.default_rng(RANDOM_SEED)

# Exact 64 locked HGNC symbols for PDE & landmark geometry (G_solve)
ANCHOR_SOLVE_GENES: Dict[str, Tuple[float, Tuple[str, ...]]] = {
    "suprabasal_epithelium": (
        -1.0,
        (
            "KRT1", "KRT10", "KRTDAP", "DMKN", "LORICRIN", "IVL",
            "CSTA", "SPRR1B", "SPRR2A", "CALML5", "DSC1", "DSG1",
        ),
    ),
    "basal_dej_junction": (
        0.0,
        (
            "KRT5", "KRT14", "COL17A1", "ITGB4", "ITGA6", "LAMB3",
            "LAMA3", "TP63", "DST", "SYNE2", "CDH3", "CXCL14",
            "FXYD3", "TACSTD2",
        ),
    ),
    "papillary_lamina_propria": (
        0.25,
        (
            "COL18A1", "APCDD1", "WNT5A", "CLEC3B", "PDPN", "NKD2",
            "LEF1", "COL13A1", "ANGPTL7", "PTCH1", "EDNRB", "RGCC",
        ),
    ),
    "deep_reticular_hypodermis": (
        0.85,
        (
            "MFAP5", "SLPI", "ELN", "FBLN1", "FBLN2", "GSN",
            "CFD", "MGP", "PLIN1", "ADIPOQ", "CIDEC", "CD36",
            "G0S2", "C7",
        ),
    ),
    "vascular_endothelium": (
        0.0,
        ("PECAM1", "VWF", "CLDN5", "CDH5", "ENG", "PLVAP"),
    ),
    "follicular_sheath": (
        0.0,
        ("KRT15", "SOX9", "LGR5", "KRT71", "KRT75", "LHX2"),
    ),
}

# Exact 80 locked strictly vertical-monotonic validation symbols (G_eval)
LAMINAR_EVAL_GENES: Dict[str, Tuple[float, Tuple[str, ...]]] = {
    "eval_suprabasal": (
        -1.0,
        (
            "FLG", "FLG2", "SBSN", "DSP", "PKP1", "TGM1", "TGM3", "KRT2",
            "SPINK5", "CDSN", "KLK5", "KLK7", "ALOX12B", "ABCA12", "CASP14",
            "HAL", "SERPINB3", "AQP3", "GJB3", "OVOL1",
        ),
    ),
    "eval_junctional": (
        0.0,
        (
            "LAMC2", "LAMA5", "COL7A1", "KRT19", "PLEC", "ITGA3", "LAD1", "KRT6A",
            "GJB2", "EGFR", "MET", "JAG1", "NOTCH1", "PERP", "SFN", "TRIM29",
        ),
    ),
    "eval_papillary": (
        0.25,
        (
            "NTN1", "PTGDS", "COL6A5", "DIO2", "RSPO1", "CRABP1", "CA12", "THBD",
            "COL23A1", "FOXC2", "S100A4", "ISM1", "CXCL12", "DKK3", "SEMA3C", "TWIST2",
        ),
    ),
    "eval_reticular": (
        0.75,
        (
            "SFRP2", "MGST1", "DCN", "LUM", "PRELP", "DPT", "ABI3BP", "PODN",
            "OGN", "FMOD", "PCOLCE", "SERPINF1", "CCDC80", "AEBP1", "COL14A1", "MXRA8",
        ),
    ),
    "eval_subcutis": (
        1.0,
        (
            "FABP4", "LEP", "LPL", "PNPLA2", "LIPE", "AQP7",
            "GPAM", "DGAT2", "FASN", "SCD", "THRSP", "RBP4",
        ),
    ),
}

# Exact 10 locked perivascular mural validation symbols (G_vasc_eval, audited separately from 1D depth)
PERIVASCULAR_EVAL_GENES: Tuple[str, ...] = (
    "RGS5", "MCAM", "ACTA2", "PDGFRB", "NOTCH3",
    "ACKR1", "SELE", "CSPG4", "MYH11", "TAGLN",
)

FORBIDDEN_FIBROSIS_OUTCOME_GENES: Tuple[str, ...] = (
    "POSTN", "COMP", "ASPN", "COL1A1", "COL1A2", "COL3A1", "FN1", "TGFB1",
)

# Locked 16-gene clinical Pan-ECM / TGFB1 baseline signature (Task B1 comparator)
PAN_ECM_RULE_GENES: Tuple[str, ...] = (
    "POSTN", "COMP", "ASPN", "COL1A1", "COL1A2", "COL3A1", "FN1", "TGFB1",
    "ACTA2", "CTHRC1", "FAP", "SERPINE1", "TIMP1", "LOXL2", "COL5A1", "COL5A2",
)

# Locked 180-gene pan-platform cutaneous biology feature dictionary (G_feat_180; 0% overlap with G_solve)
FEATURE_CORE_180_GENES: Tuple[str, ...] = (
    # 1. Fibrotic ECM, Myofibroblast & Matricellular Axis (45 genes)
    "POSTN", "COMP", "ASPN", "COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL5A2",
    "COL6A1", "COL6A2", "COL6A3", "COL8A1", "COL11A1", "COL12A1", "FN1", "TNC",
    "THBS1", "THBS2", "THBS4", "SPARC", "LOX", "LOXL1", "LOXL2", "CTHRC1",
    "LRRC15", "SFRP4", "PRSS23", "ADAM12", "FAP", "INHBA", "TGFB1", "TGFB3",
    "TGFBI", "CCN2", "SERPINE1", "TIMP1", "TIMP3", "MMP2", "MMP9", "MMP11",
    "MMP14", "ACTA2", "TAGLN", "MYH11", "VCAN",
    # 2. Scarless Mucosa, Epithelial Remodeling & Homeostatic Dermis Axis (35 genes)
    "PITX1", "PITX2", "SOX2", "FGF2", "FGF7", "FGF10", "HGF", "VEGFA",
    "BMP4", "BMP7", "SFRP1", "SFRP2", "DKK1", "DKK3", "AXIN2", "ID1",
    "KLF4", "KLF5", "AREG", "EREG", "SPRR3", "KRT4", "KRT13", "KRT6A",
    "KRT6B", "KRT16", "KRT17", "KRT7", "KRT8", "KRT18", "PI3", "S100A7",
    "S100A8", "S100A9", "DCN",
    # 3. Myeloid, Macrophage & Foreign-Body Microsphere Axis (35 genes)
    "CD68", "CD163", "MRC1", "MSR1", "SPP1", "TREM2", "APOE", "C1QA",
    "C1QB", "C1QC", "LYZ", "CD14", "FCGR3A", "ITGAM", "ITGAX", "MARCO",
    "F13A1", "FOLR2", "RNASE1", "VSIG4", "CSF1R", "CCR2", "CCL2", "CCL3",
    "CCL4", "CCL18", "CXCL8", "IL1B", "IL6", "TNF", "PTGS2", "NFKBIA",
    "HMOX1", "GPNMB", "MMP12",
    # 4. Lymphoid, IFN-I, Cytotoxic & Plasma-Cell Autoimmunity Axis (35 genes)
    "CD3D", "CD3E", "CD4", "CD8A", "CD8B", "FOXP3", "IL2RA", "CTLA4",
    "PDCD1", "TIGIT", "GZMA", "GZMB", "PRF1", "NKG7", "GNLY", "IFNG",
    "STAT1", "ISG15", "MX1", "IFIT1", "IFIT3", "OAS1", "IFI27", "IFI6",
    "CXCL9", "CXCL10", "CXCL11", "CXCR3", "CXCR4", "MS4A1", "CD79A", "MZB1",
    "JCHAIN", "IGHG1", "CCL5",
    # 5. Vascular, Pericyte, Mast, Schwann & Proliferation Axis (30 genes)
    "ACKR1", "SELE", "SELP", "ICAM1", "VCAM1", "RGS5", "MCAM", "PDGFRB",
    "NOTCH3", "FLT1", "KDR", "PROX1", "LYVE1", "COL4A1", "COL4A2", "LAMA4",
    "HSPG2", "ANGPT2", "AQP1", "KIT", "TPSAB1", "CPA3", "S100B", "NGFR",
    "FABP4", "LEP", "LPL", "MKI67", "TOP2A", "LUM",
)


@dataclass
class DepthRegistrationResult:
    """Standardized output per spatial slice emitted by DermaDepth Module 1A."""

    geometry_mode: str
    z_tilde: np.ndarray          # normalized laminar depth in [-1, 1], DEJ = 0
    z_physical_um: np.ndarray    # signed in-tissue geodesic distance to DEJ contour (um)
    r_margin_um: np.ndarray      # in-tissue geodesic distance to wound margin / follicle ring (um)
    d_vasc_um: np.ndarray        # in-tissue geodesic distance to PECAM1+/CLDN5+ microvessels (um)
    anchor_coverage: int         # number of G_solve genes detected in query panel


def verify_dictionary_integrity() -> Tuple[int, int, int]:
    """Deterministic preflight asserting exact 64/80/10 counts and zero symbol overlap."""
    solve_list = [g for _, genes in ANCHOR_SOLVE_GENES.values() for g in genes]
    eval_list = [g for _, genes in LAMINAR_EVAL_GENES.values() for g in genes]
    vasc_list = list(PERIVASCULAR_EVAL_GENES)

    solve_set, eval_set, vasc_set = set(solve_list), set(eval_list), set(vasc_list)
    assert len(solve_list) == 64 and len(solve_set) == 64, f"Expected 64 unique solve genes, got {len(solve_set)}"
    assert len(eval_list) == 80 and len(eval_set) == 80, f"Expected 80 unique eval genes, got {len(eval_set)}"
    assert len(vasc_list) == 10 and len(vasc_set) == 10, f"Expected 10 unique vasc genes, got {len(vasc_set)}"
    assert not (solve_set & eval_set), f"Overlap G_solve & G_eval: {solve_set & eval_set}"
    assert not (solve_set & vasc_set), f"Overlap G_solve & G_vasc: {solve_set & vasc_set}"
    assert not (eval_set & vasc_set), f"Overlap G_eval & G_vasc: {eval_set & vasc_set}"
    assert not (solve_set & set(FORBIDDEN_FIBROSIS_OUTCOME_GENES)), "Fibrosis outcome leaked into G_solve!"
    feat_set = set(FEATURE_CORE_180_GENES)
    assert len(FEATURE_CORE_180_GENES) == 180 and len(feat_set) == 180, f"Expected 180 unique G_feat, got {len(feat_set)}"
    assert not (solve_set & feat_set), f"Overlap G_solve & G_feat_180: {solve_set & feat_set}"
    return len(solve_set), len(eval_set), len(vasc_set)


def within_subpanel_log_cp1k(
    counts: sparse.spmatrix | np.ndarray,
    gene_names: Sequence[str],
    active_genes: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Normalize counts strictly within G_active intersection (zero Xenium-vs-Visium UMI inflation)."""
    g_map = {g.upper(): i for i, g in enumerate(gene_names)}
    shared = [g.upper() for g in active_genes if g.upper() in g_map]
    idxs = [g_map[g] for g in shared]
    sub = counts[:, idxs]
    if sparse.issparse(sub):
        totals = np.asarray(sub.sum(axis=1)).ravel().astype(np.float64)
        inv = 1000.0 / np.maximum(totals, 1.0)
        scaled = sparse.diags(inv) @ sub
        dense_log = np.log1p(scaled.toarray().astype(np.float64))
    else:
        sub_arr = np.asarray(sub, dtype=np.float64)
        totals = np.maximum(sub_arr.sum(axis=1, keepdims=True), 1.0)
        dense_log = np.log1p(1000.0 * sub_arr / totals)
    return dense_log, shared


def compute_eval_laminar_target(
    log_expr: sparse.spmatrix | np.ndarray,
    gene_names: Sequence[str],
) -> np.ndarray:
    """Compute locked scalar 1D laminar validation score y_eval(x_i) over disjoint 80-gene G_eval."""
    verify_dictionary_integrity()
    n = log_expr.shape[0]
    g_map = {g.upper(): i for i, g in enumerate(gene_names)}
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    for _, (u_c, genes) in LAMINAR_EVAL_GENES.items():
        idxs = [g_map[g] for g in genes if g in g_map]
        if not idxs:
            continue
        vec = np.asarray(log_expr[:, idxs].mean(axis=1)).ravel().astype(np.float64)
        scale = max(float(np.percentile(vec, 95)), 1e-6)
        e_bar = vec / scale
        num += u_c * e_bar
        den += e_bar
    return num / (den + 1e-6)


def build_tissue_mesh_and_laplacian(
    coords_um: np.ndarray,
    k_neighbors: int = 8,
    max_edge_um: float = 150.0,
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Return (Laplacian L, Physical-edge-length graph G_dist_um) inside tissue domain Omega."""
    n = coords_um.shape[0]
    tree = cKDTree(coords_um)
    dists, nbrs = tree.query(coords_um, k=min(k_neighbors + 1, n))
    dists = dists[:, 1:]
    nbrs = nbrs[:, 1:]

    valid = dists <= max_edge_um
    if not np.any(valid):
        valid = np.ones_like(dists, dtype=bool)
    ell = max(float(np.median(dists[valid])), 1e-3)

    rows = np.repeat(np.arange(n, dtype=np.int32), nbrs.shape[1])[valid.ravel()]
    cols = nbrs.ravel()[valid.ravel()].astype(np.int32)
    edge_um = np.maximum(dists.ravel()[valid.ravel()].astype(np.float64), 1e-3)
    weights = np.exp(-(edge_um ** 2) / (2.0 * ell * ell))

    adj = sparse.coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
    adj = 0.5 * (adj + adj.T)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    lap = sparse.diags(deg) - adj

    dist_graph = sparse.coo_matrix((edge_um, (rows, cols)), shape=(n, n)).tocsr()
    dist_graph = dist_graph.minimum(dist_graph.T)
    return lap, dist_graph


def _in_tissue_geodesic_distance(
    dist_graph: sparse.csr_matrix,
    coords_um: np.ndarray,
    seed_mask: np.ndarray,
) -> np.ndarray:
    """Multi-source Dijkstra geodesic shortest-path distance (um) inside tissue mesh Omega."""
    seed_indices = np.flatnonzero(seed_mask)
    if seed_indices.size == 0:
        return np.full(coords_um.shape[0], np.nan, dtype=np.float64)
    geod = dijkstra(dist_graph, directed=False, indices=seed_indices, min_only=True)
    unreachable = ~np.isfinite(geod)
    if np.any(unreachable):
        euclid, _ = cKDTree(coords_um[seed_indices]).query(coords_um[unreachable], k=1)
        geod[unreachable] = euclid
    return geod


def solve_dermal_depth_pde(
    coords_um: np.ndarray,
    log_expr: sparse.spmatrix | np.ndarray,
    gene_names: Sequence[str],
    lam: float = 0.15,
    max_edge_um: float = 150.0,
    smooth_anchors_k: int = 0,
    no_pde_ablation: bool = False,
) -> DepthRegistrationResult:
    """Module 1A: Solve screened Laplace-Beltrami PDE + in-tissue geodesic distances on CPU."""
    verify_dictionary_integrity()
    n = coords_um.shape[0]
    g_map = {g.upper(): i for i, g in enumerate(gene_names)}

    lap, dist_graph = build_tissue_mesh_and_laplacian(coords_um, k_neighbors=8, max_edge_um=max_edge_um)
    if smooth_anchors_k > 0 and n > smooth_anchors_k:
        tree_s = cKDTree(coords_um)
        _, nbrs_s = tree_s.query(coords_um, k=min(smooth_anchors_k + 1, n))
        rows_s = np.repeat(np.arange(n, dtype=np.int32), nbrs_s.shape[1])
        cols_s = nbrs_s.ravel().astype(np.int32)
        w_s = np.full(rows_s.size, 1.0 / nbrs_s.shape[1], dtype=np.float64)
        knn_avg = sparse.coo_matrix((w_s, (rows_s, cols_s)), shape=(n, n)).tocsr()
    else:
        knn_avg = None

    comp_scores: Dict[str, np.ndarray] = {}
    detected = 0
    for comp_name, (_, genes) in ANCHOR_SOLVE_GENES.items():
        idxs = [g_map[g] for g in genes if g in g_map]
        detected += len(idxs)
        if not idxs:
            comp_scores[comp_name] = np.zeros(n, dtype=np.float64)
            continue
        vec = np.asarray(log_expr[:, idxs].mean(axis=1)).ravel().astype(np.float64)
        if knn_avg is not None:
            vec = np.asarray(knn_avg @ vec).ravel()
        q95 = max(float(np.percentile(vec, 95)), 1e-6)
        comp_scores[comp_name] = vec / q95

    depth_keys = (
        "suprabasal_epithelium",
        "basal_dej_junction",
        "papillary_lamina_propria",
        "deep_reticular_hypodermis",
    )
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    for k in depth_keys:
        pot = ANCHOR_SOLVE_GENES[k][0]
        w_c = np.clip(comp_scores[k], 0.0, 2.0) ** 2
        num += w_c * pot
        den += w_c

    u_anchor = np.divide(num, np.maximum(den, 1e-8))
    w_diag = np.clip(den, 1e-4, 10.0)

    basal_mask = comp_scores["basal_dej_junction"] > 0.45
    follicular_mask = comp_scores["follicular_sheath"] > 0.55
    if np.mean(basal_mask) < 0.02 and np.mean(follicular_mask) >= 0.03:
        geometry_mode = "transverse_follicular"
    elif np.mean(basal_mask) < 0.06:
        geometry_mode = "ulcerated_wound_bed"
    else:
        geometry_mode = "vertical_lamina"

    if no_pde_ablation:
        z_raw = u_anchor.copy()
    else:
        z_raw = spsolve((lap + sparse.diags(lam * w_diag)).tocsc(), lam * w_diag * u_anchor)

    dej_offset = float(np.median(z_raw[basal_mask])) if np.any(basal_mask) else 0.0
    z_centered = z_raw - dej_offset
    pos_scale = max(float(np.percentile(z_centered, 98)), 1e-4)
    neg_scale = max(float(-np.percentile(z_centered, 2)), 1e-4)
    z_tilde = np.clip(np.where(z_centered >= 0.0, z_centered / pos_scale, z_centered / neg_scale), -1.0, 1.0)

    # Extract primary connected superficial epidermal/DEJ zero-plane (z_tilde <= 0.05),
    # rejecting isolated <10% deep intradermal hair-follicle/sebaceous appendage pockets.
    epi_dej_cand = z_tilde <= 0.05
    if np.sum(epi_dej_cand) >= 5 and geometry_mode != "transverse_follicular":
        cand_idx = np.flatnonzero(epi_dej_cand)
        sub_g = dist_graph[cand_idx][:, cand_idx]
        _, cc_labels = connected_components(sub_g, directed=False)
        cc_sizes = np.bincount(cc_labels)
        keep_cc = np.isin(cc_labels, np.flatnonzero(cc_sizes >= 0.10 * cc_sizes.max()))
        dej_band = np.zeros(n, dtype=bool)
        dej_band[cand_idx[keep_cc]] = True
    else:
        dej_band = np.abs(z_tilde) <= 0.06
        if not np.any(dej_band):
            dej_band = basal_mask if np.any(basal_mask) else (np.abs(z_tilde - np.median(z_tilde)) <= 0.05)

    d_dej_geod = _in_tissue_geodesic_distance(dist_graph, coords_um, dej_band)
    z_physical_um = np.sign(z_tilde) * d_dej_geod

    margin_seeds = follicular_mask if (geometry_mode == "transverse_follicular" and np.any(follicular_mask)) else dej_band
    r_margin_um = _in_tissue_geodesic_distance(dist_graph, coords_um, margin_seeds)
    d_vasc_um = _in_tissue_geodesic_distance(dist_graph, coords_um, comp_scores["vascular_endothelium"] > 0.50)

    return DepthRegistrationResult(
        geometry_mode=geometry_mode,
        z_tilde=z_tilde.astype(np.float32),
        z_physical_um=z_physical_um.astype(np.float32),
        r_margin_um=r_margin_um.astype(np.float32),
        d_vasc_um=d_vasc_um.astype(np.float32),
        anchor_coverage=detected,
    )


def project_scrna_to_dermal_depth_ot(
    cell_anchor_expr: np.ndarray,
    ref_bin_anchor_dict: np.ndarray,
    bin_centers: np.ndarray,
    eps: float = 0.05,
    max_iter: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Module 1B: Coordinate-free dissociated scRNA-seq -> 12-bin laminar depth via Sinkhorn OT."""
    n_cells = cell_anchor_expr.shape[0]
    n_bins = ref_bin_anchor_dict.shape[0]
    diff = cell_anchor_expr[:, None, :] - ref_bin_anchor_dict[None, :, :]
    cost = np.mean(diff * diff, axis=-1)
    cost = cost / max(float(np.median(cost)), 1e-6)

    kernel = np.exp(-cost / eps)
    a = np.ones(n_cells, dtype=np.float64) / n_cells
    b = np.ones(n_bins, dtype=np.float64) / n_bins
    u = np.ones(n_cells, dtype=np.float64) / n_cells
    for _ in range(max_iter):
        v = b / np.maximum(kernel.T @ u, 1e-12)
        u = a / np.maximum(kernel @ v, 1e-12)
    plan = (u[:, None] * kernel) * v[None, :]
    row_post = plan / np.maximum(plan.sum(axis=1, keepdims=True), 1e-12)
    z_expected = row_post @ bin_centers
    return z_expected.astype(np.float32), row_post.astype(np.float32)


def compute_strata_profile(
    log_expr_active: np.ndarray,
    z_coord: np.ndarray,
    n_bins: int = 10,
    z_min: float = 0.0,
    z_max: float = 1.0,
    min_spots_per_bin: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate cell/spot expression into B=10 standardized dermal depth strata.

    Bins with fewer than `min_spots_per_bin` spots are masked (`valid_mask[b] = False`)
    rather than extrapolated, preserving shallow-shave biopsy robustness.
    """
    n_genes = log_expr_active.shape[1]
    edges = np.linspace(z_min, z_max, n_bins + 1)
    profile = np.zeros((n_bins, n_genes), dtype=np.float64)
    valid_mask = np.zeros(n_bins, dtype=bool)
    counts = np.zeros(n_bins, dtype=np.int32)

    for b in range(n_bins):
        if b == 0:
            mask = (z_coord > edges[b]) & (z_coord <= edges[b + 1]) if z_min == 0.0 else (z_coord >= edges[b]) & (z_coord <= edges[b + 1])
        else:
            mask = (z_coord > edges[b]) & (z_coord <= edges[b + 1])
        cnt = int(np.sum(mask))
        counts[b] = cnt
        if cnt >= min_spots_per_bin:
            profile[b] = log_expr_active[mask].mean(axis=0)
            valid_mask[b] = True

    if not np.any(valid_mask):
        # Fallback for severely ulcerated/epidermis-depleted slices: bin all spots by rank quantiles
        ranks = np.argsort(np.argsort(z_coord)) / max(len(z_coord) - 1, 1)
        for b in range(n_bins):
            mask = (ranks >= b / n_bins) & (ranks <= (b + 1) / n_bins)
            if np.any(mask):
                profile[b] = log_expr_active[mask].mean(axis=0)
                valid_mask[b] = True
                counts[b] = int(np.sum(mask))
    else:
        # Fill masked empty bins with nearest valid bin strictly for numerical matrix stability
        # while `valid_mask` assigns 0 transport mass to those bins in Sinkhorn OT.
        valid_idx = np.flatnonzero(valid_mask)
        for b in range(n_bins):
            if not valid_mask[b]:
                nearest = valid_idx[np.argmin(np.abs(valid_idx - b))]
                profile[b] = profile[nearest]

    return profile, valid_mask, counts


def _entropic_ot_cost(
    cost: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    eps_reg: float = 0.05,
    max_iter: int = 80,
) -> float:
    """Solve log-domain stabilized dual Sinkhorn OT returning exact Feydy (2019) objective <a,f> + <b,g>.

    Includes the exact entropic KL term <pi, C> + eps * KL(pi || a x b) required for symmetric,
    positive-definite debiased Sinkhorn divergence S_eps(P, Q) = OT_eps(P, Q) - 0.5*(OT_eps(P, P) + OT_eps(Q, Q)).
    """
    eps_use = max(float(eps_reg), 1e-3)
    log_a = np.log(np.maximum(a, 1e-30))
    log_b = np.log(np.maximum(b, 1e-30))
    f = np.zeros_like(a, dtype=np.float64)
    g = np.zeros_like(b, dtype=np.float64)
    for _ in range(max_iter):
        m_f = log_b[None, :] + (g[None, :] - cost) / eps_use
        mx_f = np.max(m_f, axis=1, keepdims=True)
        f = -eps_use * (mx_f[:, 0] + np.log(np.sum(np.exp(m_f - mx_f), axis=1)))
        m_g = log_a[:, None] + (f[:, None] - cost) / eps_use
        mx_g = np.max(m_g, axis=0, keepdims=True)
        g = -eps_use * (mx_g[0, :] + np.log(np.sum(np.exp(m_g - mx_g), axis=0)))
    return float(np.dot(a, f) + np.dot(b, g))


def sinkhorn_depth_transport_distance(
    query_strata_profile: np.ndarray,
    ref_prototype_profile: np.ndarray,
    valid_bin_mask: np.ndarray | None = None,
    ref_bin_weights: np.ndarray | None = None,
    gene_weights: np.ndarray | None = None,
    eps: float = 0.05,
    depth_weight: float = 0.05,
    max_iter: int = 80,
) -> float:
    """Module 2: Exact Feydy (2019) debiased Sinkhorn divergence S_eps(P, Q) across B=10 dermal depth strata.

    Uses physical tissue-mass stratum weights a_b (or valid_bin_mask) and elastic depth penalty
    so full-thickness biopsies with subcutis align elastically to shallow-shave biopsies.
    """
    b_bins = query_strata_profile.shape[0]
    depth_grid = np.linspace(0.0, 1.0, b_bins)
    depth_pen = float(depth_weight) * ((depth_grid[:, None] - depth_grid[None, :]) ** 2)

    if gene_weights is not None:
        w_g = np.asarray(gene_weights, dtype=np.float64)
        w_g = w_g / max(float(np.sum(w_g)), 1e-12)
        def _wsq(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
            d = a_arr[:, None, :] - b_arr[None, :, :]
            return np.sum((d * d) * w_g[None, None, :], axis=-1)
    else:
        def _wsq(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
            d = a_arr[:, None, :] - b_arr[None, :, :]
            return np.mean(d * d, axis=-1)

    cost_pq = _wsq(query_strata_profile, ref_prototype_profile) + depth_pen

    if valid_bin_mask is not None and np.any(valid_bin_mask):
        a = np.asarray(valid_bin_mask, dtype=np.float64)
        a = np.maximum(a, 0.0)
        a = a / max(float(a.sum()), 1e-12)
    else:
        a = np.ones(b_bins, dtype=np.float64) / b_bins
    if ref_bin_weights is not None and np.any(ref_bin_weights):
        b = np.asarray(ref_bin_weights, dtype=np.float64)
        b = np.maximum(b, 0.0)
        b = b / max(float(b.sum()), 1e-12)
    else:
        b = np.ones(b_bins, dtype=np.float64) / b_bins

    eps_reg = max(float(eps), 0.05)
    ot_pq = _entropic_ot_cost(cost_pq, a, b, eps_reg=eps_reg, max_iter=max_iter)
    cost_pp = _wsq(query_strata_profile, query_strata_profile) + depth_pen
    ot_pp = _entropic_ot_cost(cost_pp, a, a, eps_reg=eps_reg, max_iter=max_iter)
    cost_qq = _wsq(ref_prototype_profile, ref_prototype_profile) + depth_pen
    ot_qq = _entropic_ot_cost(cost_qq, b, b, eps_reg=eps_reg, max_iter=max_iter)

    return float(max(ot_pq - 0.5 * (ot_pp + ot_qq), 0.0))
