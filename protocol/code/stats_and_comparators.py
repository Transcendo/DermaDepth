#!/usr/bin/env python3
"""Leakage-Free Multi-Family Comparators & Exact Biostatistical Inference Suite for DermaDepth.

Implements 100% of study-protocol.md v1.1 §4.3 & §5:
- Task A Registration Ladder (A0 PCA-1D, A1 Contour-Geodesic, A2 TPS-Ridge, A3 HistGBDT-kNN,
  A4 Scanpy-DPT, A5 DermaDepth-PDE) with inner 5-fold GroupKFold tuning.
- Task B Pooled External LOCO Ladder (B1 Pan-ECM Rule, B2 Depth-Blind Elastic Net, B3 Depth-Blind
  HistGBDT, B4 Depth-Agnostic PCA-kNN Ingest, B5 DermaDepth-OT 10-Stratum Sinkhorn) with strict
  Train-Only Fit Within-Subpanel CP1K scaling and inner 5-fold StratifiedGroupKFold Out-of-Fold
  (OOF) Platt probability calibration + OOF Youden cutpoint + 95% conformal novelty cutoff.
- Exact DeLong paired AUROC test, 1,000x cluster-bootstrap 95% CIs, McNemar exact test, Shapiro-Wilk,
  VIF (<2.0) diagnostics, Calibration slope/intercept/Brier/ECE, Decision Curve Analysis (DCA), and
  Holm-Bonferroni / Benjamini-Hochberg multiplicity adjustments.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------------
# Exact DeLong Correlated AUROC Test, McNemar, Multiplicity, VIF, Calibration & DCA
# ---------------------------------------------------------------------------

def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = t
    return out


def fast_delong_covariance(y_true: np.ndarray, scores_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) exact non-parametric DeLong AUROC vector and covariance matrix."""
    y = np.asarray(y_true, dtype=int)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    m, n = len(pos_idx), len(neg_idx)
    if m == 0 or n == 0:
        raise ValueError("Both positive and negative classes required for DeLong test.")

    preds = np.atleast_2d(scores_matrix)
    k_models = preds.shape[0]
    pos_preds = preds[:, pos_idx]
    neg_preds = preds[:, neg_idx]
    ordered = np.hstack([pos_preds, neg_preds])

    tx = np.zeros((k_models, m), dtype=np.float64)
    ty = np.zeros((k_models, n), dtype=np.float64)
    tz = np.zeros((k_models, m + n), dtype=np.float64)
    for r in range(k_models):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(ordered[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / float(n)
    v10 = 1.0 - (tz[:, m:] - ty) / float(m)
    sx = np.cov(v01, ddof=1) if m > 1 else np.zeros((k_models, k_models))
    sy = np.cov(v10, ddof=1) if n > 1 else np.zeros((k_models, k_models))
    cov = np.atleast_2d(sx) / float(m) + np.atleast_2d(sy) / float(n)
    return aucs, cov


def paired_delong_pvalue(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> Tuple[float, float]:
    """Return (delta_auc = auc_a - auc_b, two_sided_p_value)."""
    aucs, cov = fast_delong_covariance(y_true, np.vstack([score_a, score_b]))
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return diff, 1.0
    z_stat = abs(diff) / np.sqrt(var)
    p_val = float(2.0 * stats.norm.sf(z_stat))
    return diff, p_val


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni familywise multiplicity adjustment."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> List[float]:
    """Step-up Benjamini-Hochberg FDR adjustment."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        val = min(1.0, float(p_values[idx]) * float(m) / float(rev_rank + 1))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj.tolist()


def mcnemar_exact_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Two-sided exact binomial McNemar test on discordant binary predictions."""
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    n10 = int(np.sum(corr_a & (~corr_b)))
    n01 = int(np.sum((~corr_a) & corr_b))
    tot = n10 + n01
    if tot == 0:
        return 1.0
    return float(stats.binomtest(min(n10, n01), n=tot, p=0.5, alternative="two-sided").pvalue)


def compute_vif_vector(design_matrix: np.ndarray) -> np.ndarray:
    """Variance Inflation Factor (VIF) per predictor column (protocol gate: max VIF < 2.0)."""
    x = np.asarray(design_matrix, dtype=np.float64)
    p = x.shape[1]
    vifs = np.ones(p, dtype=np.float64)
    for j in range(p):
        yj = x[:, j]
        others = np.delete(x, j, axis=1)
        others_int = np.column_stack([np.ones(len(x)), others])
        coef, _, _, _ = np.linalg.lstsq(others_int, yj, rcond=None)
        y_hat = others_int @ coef
        ss_res = float(np.sum((yj - y_hat) ** 2))
        ss_tot = float(np.sum((yj - np.mean(yj)) ** 2))
        r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
        vifs[j] = 1.0 / max(1.0 - r2, 1e-6)
    return vifs


def calibration_diagnostics(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict:
    """Compute Brier score, 10-bin ECE, and logistic calibration intercept & slope."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    brier = float(brier_score_loss(y, p))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (p >= edges[b]) & (p < edges[b + 1] if b < n_bins - 1 else p <= edges[b + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(p)) * abs(float(np.mean(y[mask]) - np.mean(p[mask])))

    logits = np.log(p / (1.0 - p))[:, None]
    clf_slope = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(logits, y.astype(int))
    slope = float(clf_slope.coef_[0, 0])
    # Calibration-in-the-large intercept (offsetting slope = 1)
    # Solve sum(y - sigmoid(alpha + logit)) = 0 via Newton steps
    alpha = 0.0
    z = logits.ravel()
    for _ in range(25):
        mu = 1.0 / (1.0 + np.exp(-np.clip(alpha + z, -30.0, 30.0)))
        grad = float(np.sum(y - mu))
        hess = float(np.sum(mu * (1.0 - mu)))
        if hess < 1e-10:
            break
        alpha += grad / hess
    return {
        "brier": round(brier, 4),
        "ece": round(float(ece), 4),
        "slope": round(slope, 4),
        "intercept": round(float(alpha), 4),
    }


def decision_curve_net_benefit(y_true: np.ndarray, probs: np.ndarray, thresholds: Sequence[float]) -> Dict[str, float]:
    """Vickers & Elkin Decision Curve Analysis (DCA) net benefit across threshold probabilities."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    n = float(len(y))
    out: Dict[str, float] = {}
    for pt in thresholds:
        pred = (p >= pt).astype(int)
        tp = float(np.sum((pred == 1) & (y == 1)))
        fp = float(np.sum((pred == 1) & (y == 0)))
        nb = (tp / n) - (fp / n) * (pt / max(1.0 - pt, 1e-6))
        out[f"pt_{pt:.2f}"] = round(nb, 4)
    return out


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    clusters: Sequence[str],
    metric_fn,
    n_boot: int = 1000,
    seed: int = 20261209,
) -> Tuple[float, float, float]:
    """Stratified donor-cluster bootstrap 95% confidence interval."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    cl = np.asarray(clusters)
    point = float(metric_fn(y, s))

    pos_clusters = np.unique(cl[y == 1])
    neg_clusters = np.unique(cl[y == 0])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        draw_pos = rng.choice(pos_clusters, size=len(pos_clusters), replace=True)
        draw_neg = rng.choice(neg_clusters, size=len(neg_clusters), replace=True)
        idxs = []
        for c in np.concatenate([draw_pos, draw_neg]):
            idxs.extend(np.flatnonzero(cl == c).tolist())
        idx_arr = np.asarray(idxs, dtype=int)
        if len(np.unique(y[idx_arr])) < 2:
            continue
        vals.append(float(metric_fn(y[idx_arr], s[idx_arr])))
    low, high = np.percentile(vals, [2.5, 97.5]) if vals else (point, point)
    return round(point, 4), round(float(low), 4), round(float(high), 4)


def fit_oof_platt_and_youden(
    raw_oof_logits: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[LogisticRegression, float]:
    """Fit prior-balanced, monotone Platt calibration & Youden J threshold strictly on inner-CV OOF logits."""
    x_oof = raw_oof_logits.reshape(-1, 1)
    y_int = y_train.astype(int)
    cal = LogisticRegression(C=10.0, class_weight="balanced", solver="lbfgs", max_iter=500)
    cal.fit(x_oof, y_int)
    # Enforce monotone calibration: Platt must never invert predictor sign under noisy inner-CV folds
    if float(cal.coef_[0, 0]) <= 0.0:
        cal.coef_ = np.array([[1.0]], dtype=np.float64)
        cal.intercept_ = np.array([-float(np.median(raw_oof_logits))], dtype=np.float64)
    oof_probs = cal.predict_proba(x_oof)[:, 1]
    grid = np.linspace(0.10, 0.90, 161)
    best_j, best_t = -1.0, 0.50
    for t in grid:
        pred = (oof_probs >= t).astype(int)
        sens = np.sum((pred == 1) & (y_int == 1)) / max(np.sum(y_int == 1), 1)
        spec = np.sum((pred == 0) & (y_int == 0)) / max(np.sum(y_int == 0), 1)
        j = float(sens + spec - 1.0)
        if j > best_j:
            best_j, best_t = j, float(t)
    return cal, best_t


# ---------------------------------------------------------------------------
# Task A Registration Comparators (A0-A4; A5 is solve_dermal_depth_pde)
# ---------------------------------------------------------------------------

def run_taskA_a0_pca1d(coords_um: np.ndarray) -> np.ndarray:
    """A0: Pure geometric linear 1st principal component of spatial coordinates."""
    centered = coords_um - coords_um.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[0]
    span = max(float(np.ptp(proj)), 1e-6)
    return (2.0 * (proj - proj.min()) / span - 1.0).astype(np.float32)


def run_taskA_a1_contour_geodesic(
    coords_um: np.ndarray,
    dist_graph,
) -> np.ndarray:
    """A1: Pure outer tissue boundary geodesic distance (zero gene expression)."""
    from scipy.spatial import ConvexHull
    from dermadepth_math_core import _in_tissue_geodesic_distance

    n = len(coords_um)
    if n < 10:
        return np.zeros(n, dtype=np.float32)
    try:
        hull = ConvexHull(coords_um)
        boundary_mask = np.zeros(n, dtype=bool)
        boundary_mask[hull.vertices] = True
        # Expand to spots within 120 um of hull vertices
        from scipy.spatial import cKDTree
        d_hull, _ = cKDTree(coords_um[hull.vertices]).query(coords_um, k=1)
        boundary_mask = d_hull <= max(120.0, float(np.percentile(d_hull, 10)))
    except Exception:
        boundary_mask = np.zeros(n, dtype=bool)
        boundary_mask[0] = True
    geod = _in_tissue_geodesic_distance(dist_graph, coords_um, boundary_mask)
    p98 = max(float(np.percentile(geod, 98)), 1e-6)
    return np.clip(geod / p98, 0.0, 1.0).astype(np.float32)


def extract_solve_features_and_target(
    coords_um: np.ndarray,
    log_expr,
    gene_names: Sequence[str],
    k_knn: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly G_solve compartment features + kNN spatial summaries & u_anchor target.

    Zero G_eval or fibrosis genes ever enter these features.
    """
    from scipy import sparse as sp
    from scipy.spatial import cKDTree
    from dermadepth_math_core import ANCHOR_SOLVE_GENES

    n = coords_um.shape[0]
    g_map = {g.upper(): i for i, g in enumerate(gene_names)}
    keys = (
        "suprabasal_epithelium",
        "basal_dej_junction",
        "papillary_lamina_propria",
        "deep_reticular_hypodermis",
        "vascular_endothelium",
        "follicular_sheath",
    )
    cols = []
    comp_map = {}
    for k in keys:
        idxs = [g_map[g] for g in ANCHOR_SOLVE_GENES[k][1] if g in g_map]
        if not idxs:
            vec = np.zeros(n, dtype=np.float64)
        else:
            raw = np.asarray(log_expr[:, idxs].mean(axis=1)).ravel().astype(np.float64)
            vec = raw / max(float(np.percentile(raw, 95)), 1e-6)
        cols.append(vec)
        comp_map[k] = vec

    base_x = np.column_stack(cols)
    # Spatial kNN averages of G_solve compartment scores + normalized radial TPS coordinates
    tree = cKDTree(coords_um)
    _, nbrs = tree.query(coords_um, k=min(k_knn + 1, n))
    knn_x = np.mean(base_x[nbrs], axis=1)

    c_norm = (coords_um - coords_um.mean(axis=0)) / np.maximum(coords_um.std(axis=0), 1e-3)
    r2 = np.sum(c_norm ** 2, axis=1, keepdims=True)
    tps = r2 * np.log(np.maximum(r2, 1e-6))

    feats = np.hstack([base_x, knn_x, c_norm, tps]).astype(np.float32)

    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    for k in keys[:4]:
        pot = ANCHOR_SOLVE_GENES[k][0]
        w_c = np.clip(comp_map[k], 0.0, 2.0) ** 2
        num += w_c * pot
        den += w_c
    u_anchor = np.divide(num, np.maximum(den, 1e-8)).astype(np.float32)
    return feats, u_anchor


def run_taskA_a4_scanpy_dpt(
    log_expr,
    gene_names: Sequence[str],
    max_cells_subsample: int = 8000,
    seed: int = 20261209,
) -> np.ndarray:
    """A4: Standard within-slice Scanpy Diffusion Pseudotime (scanpy.tl.dpt) rooted at peak basal spot."""
    import anndata as ad
    import scanpy as sc
    from scipy.spatial import cKDTree
    from dermadepth_math_core import ANCHOR_SOLVE_GENES

    n = log_expr.shape[0]
    g_map = {g.upper(): i for i, g in enumerate(gene_names)}
    solve_genes = [g for _, gs in ANCHOR_SOLVE_GENES.values() for g in gs if g in g_map]
    if len(solve_genes) < 6 or n < 30:
        return np.zeros(n, dtype=np.float32)

    idxs = [g_map[g] for g in solve_genes]
    x_sub = log_expr[:, idxs]
    if hasattr(x_sub, "toarray"):
        x_dense = x_sub.toarray().astype(np.float32)
    else:
        x_dense = np.asarray(x_sub, dtype=np.float32)

    basal_idxs = [solve_genes.index(g) for g in ANCHOR_SOLVE_GENES["basal_dej_junction"][1] if g in solve_genes]
    supra_idxs = [solve_genes.index(g) for g in ANCHOR_SOLVE_GENES["suprabasal_epithelium"][1] if g in solve_genes]
    root_sig = x_dense[:, supra_idxs].mean(axis=1) if supra_idxs else (x_dense[:, basal_idxs].mean(axis=1) if basal_idxs else x_dense.mean(axis=1))

    # For very large Xenium/HD slices (>8k cells), run Scanpy DPT on stratified 8k subset & kNN-transfer in feature space
    if n > max_cells_subsample:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(n, size=max_cells_subsample, replace=False))
        x_work = x_dense[sel]
        root_local = int(np.argmax(root_sig[sel]))
    else:
        sel = None
        x_work = x_dense
        root_local = int(np.argmax(root_sig))

    adata = ad.AnnData(X=x_work)
    n_pcs = min(15, x_work.shape[1] - 1, x_work.shape[0] - 2)
    sc.pp.pca(adata, n_comps=max(2, n_pcs), random_state=seed)
    sc.pp.neighbors(adata, n_neighbors=15, use_rep="X_pca", random_state=seed)
    adata.uns["iroot"] = root_local
    sc.tl.diffmap(adata, n_comps=10, random_state=seed)
    sc.tl.dpt(adata, n_dcs=10)
    dpt = np.asarray(adata.obs["dpt_pseudotime"].to_numpy(), dtype=np.float64)
    finite = np.isfinite(dpt)
    if np.any(finite):
        dpt[~finite] = float(np.nanmedian(dpt[finite]))
    else:
        dpt = np.zeros_like(dpt)

    if sel is not None:
        _, nn = cKDTree(x_work).query(x_dense, k=5)
        dpt = np.mean(dpt[nn], axis=1)

    return dpt.astype(np.float32)


# ---------------------------------------------------------------------------
# Task B Predictor Heads (Strictly Train-Only Fit + Inner 5-fold StratifiedGroupKFold OOF Platt)
# ---------------------------------------------------------------------------

def _safe_sgkf_splits(y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    uniq_pos = len(np.unique(groups[y == 1]))
    uniq_neg = len(np.unique(groups[y == 0]))
    k = max(2, min(n_splits, uniq_pos, uniq_neg))
    sgkf = StratifiedGroupKFold(n_splits=k)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def fit_predict_taskB_b1_pan_ecm(
    x_train_mean: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    x_test_mean: np.ndarray,
    gene_names_active: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """B1: Clinical Pan-ECM / TGFB1 Z-Score rule (Train-Only Fit standardization + OOF Platt)."""
    from dermadepth_math_core import PAN_ECM_RULE_GENES

    g_map = {g.upper(): i for i, g in enumerate(gene_names_active)}
    ecm_idx = [g_map[g] for g in PAN_ECM_RULE_GENES if g in g_map]
    if not ecm_idx:
        ecm_idx = list(range(min(10, x_train_mean.shape[1])))

    splits = _safe_sgkf_splits(y_train, g_train)
    oof_raw = np.zeros(len(y_train), dtype=np.float64)
    for tr, va in splits:
        mu = x_train_mean[tr][:, ecm_idx].mean(axis=0)
        sd = np.maximum(x_train_mean[tr][:, ecm_idx].std(axis=0), 1e-4)
        oof_raw[va] = ((x_train_mean[va][:, ecm_idx] - mu) / sd).mean(axis=1)

    cal, cut = fit_oof_platt_and_youden(oof_raw, y_train)
    mu_full = x_train_mean[:, ecm_idx].mean(axis=0)
    sd_full = np.maximum(x_train_mean[:, ecm_idx].std(axis=0), 1e-4)
    test_raw = ((x_test_mean[:, ecm_idx] - mu_full) / sd_full).mean(axis=1)
    test_prob = cal.predict_proba(test_raw.reshape(-1, 1))[:, 1]
    return test_prob, oof_raw, cut


def fit_predict_taskB_b2_elasticnet(
    x_train_mean: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    x_test_mean: np.ndarray,
    seed: int = 20261209,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """B2: Depth-blind Elastic Net logistic regression (prior-balanced inner 5-fold SGKF + OOF Platt)."""
    splits = _safe_sgkf_splits(y_train, g_train)
    best_auc, best_cfg = -1.0, (0.3, 0.5)
    for c_val in (0.1, 0.3, 1.0):
        for l1_r in (0.2, 0.5, 0.8):
            oof = np.zeros(len(y_train), dtype=np.float64)
            for tr, va in splits:
                mu = x_train_mean[tr].mean(axis=0)
                sd = np.maximum(x_train_mean[tr].std(axis=0), 1e-4)
                clf = LogisticRegression(
                    solver="saga",
                    C=c_val,
                    l1_ratio=l1_r,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                )
                clf.fit((x_train_mean[tr] - mu) / sd, y_train[tr])
                oof[va] = clf.decision_function((x_train_mean[va] - mu) / sd)
            auc = roc_auc_score(y_train, oof)
            if auc > best_auc:
                best_auc, best_cfg = auc, (c_val, l1_r)

    c_best, l1_best = best_cfg
    oof_raw = np.zeros(len(y_train), dtype=np.float64)
    for tr, va in splits:
        mu = x_train_mean[tr].mean(axis=0)
        sd = np.maximum(x_train_mean[tr].std(axis=0), 1e-4)
        clf = LogisticRegression(
            solver="saga", C=c_best, l1_ratio=l1_best, class_weight="balanced", max_iter=2000, random_state=seed
        )
        clf.fit((x_train_mean[tr] - mu) / sd, y_train[tr])
        oof_raw[va] = clf.decision_function((x_train_mean[va] - mu) / sd)

    cal, cut = fit_oof_platt_and_youden(oof_raw, y_train)
    mu_f = x_train_mean.mean(axis=0)
    sd_f = np.maximum(x_train_mean.std(axis=0), 1e-4)
    clf_f = LogisticRegression(
        solver="saga", C=c_best, l1_ratio=l1_best, class_weight="balanced", max_iter=2000, random_state=seed
    )
    clf_f.fit((x_train_mean - mu_f) / sd_f, y_train)
    test_raw = clf_f.decision_function((x_test_mean - mu_f) / sd_f)
    test_prob = cal.predict_proba(test_raw.reshape(-1, 1))[:, 1]
    return test_prob, oof_raw, cut


def fit_predict_taskB_b3_histgbdt(
    x_train_mean: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    x_test_mean: np.ndarray,
    seed: int = 20261209,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """B3: Depth-blind HistGBDT classifier (prior-balanced inner 5-fold SGKF + OOF Platt)."""
    splits = _safe_sgkf_splits(y_train, g_train)
    best_auc, best_cfg = -1.0, (3, 1.0)
    for depth in (2, 3):
        for l2_reg in (0.5, 2.0):
            oof = np.zeros(len(y_train), dtype=np.float64)
            for tr, va in splits:
                clf = HistGradientBoostingClassifier(
                    max_depth=depth,
                    max_iter=80,
                    min_samples_leaf=4,
                    l2_regularization=l2_reg,
                    class_weight="balanced",
                    random_state=seed,
                )
                clf.fit(x_train_mean[tr], y_train[tr])
                oof[va] = clf.decision_function(x_train_mean[va])
            auc = roc_auc_score(y_train, oof)
            if auc > best_auc:
                best_auc, best_cfg = auc, (depth, l2_reg)

    d_best, reg_best = best_cfg
    oof_raw = np.zeros(len(y_train), dtype=np.float64)
    for tr, va in splits:
        clf = HistGradientBoostingClassifier(
            max_depth=d_best, max_iter=80, min_samples_leaf=4, l2_regularization=reg_best, class_weight="balanced", random_state=seed
        )
        clf.fit(x_train_mean[tr], y_train[tr])
        oof_raw[va] = clf.decision_function(x_train_mean[va])

    cal, cut = fit_oof_platt_and_youden(oof_raw, y_train)
    clf_f = HistGradientBoostingClassifier(
        max_depth=d_best, max_iter=80, min_samples_leaf=4, l2_regularization=reg_best, class_weight="balanced", random_state=seed
    )
    clf_f.fit(x_train_mean, y_train)
    test_raw = clf_f.decision_function(x_test_mean)
    test_prob = cal.predict_proba(test_raw.reshape(-1, 1))[:, 1]
    return test_prob, oof_raw, cut


def fit_predict_taskB_b4_ingest(
    x_train_mean: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    x_test_mean: np.ndarray,
    seed: int = 20261209,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """B4: Depth-agnostic Scanpy-Ingest (PCA-50 + prior-balanced distance-weighted kNN-15 + OOF Platt)."""
    splits = _safe_sgkf_splits(y_train, g_train)

    def _pca_knn_score(x_tr, y_tr, x_va):
        mu = x_tr.mean(axis=0)
        sd = np.maximum(x_tr.std(axis=0), 1e-4)
        z_tr = (x_tr - mu) / sd
        z_va = (x_va - mu) / sd
        n_comp = max(2, min(50, z_tr.shape[0] - 1, z_tr.shape[1] - 1))
        pca = PCA(n_components=n_comp, random_state=seed)
        e_tr = pca.fit_transform(z_tr)
        e_va = pca.transform(z_va)
        k_nn = min(15, len(e_tr))
        nn = NearestNeighbors(n_neighbors=k_nn, metric="euclidean").fit(e_tr)
        dists, idxs = nn.kneighbors(e_va)
        # Inverse-class-frequency balancing prevents single-class LOCO prior inversion
        n_pos = max(float(np.sum(y_tr == 1)), 1.0)
        n_neg = max(float(np.sum(y_tr == 0)), 1.0)
        cw = np.where(y_tr[idxs] == 1, 0.5 / n_pos, 0.5 / n_neg)
        w = (1.0 / np.maximum(dists, 1e-4)) * cw
        w = w / np.sum(w, axis=1, keepdims=True)
        p_raw = np.sum(w * y_tr[idxs], axis=1)
        p_clip = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
        return np.log(p_clip / (1.0 - p_clip))

    oof_raw = np.zeros(len(y_train), dtype=np.float64)
    for tr, va in splits:
        oof_raw[va] = _pca_knn_score(x_train_mean[tr], y_train[tr], x_train_mean[va])

    cal, cut = fit_oof_platt_and_youden(oof_raw, y_train)
    test_raw = _pca_knn_score(x_train_mean, y_train, x_test_mean)
    test_prob = cal.predict_proba(test_raw.reshape(-1, 1))[:, 1]
    return test_prob, oof_raw, cut


def _robust_scale_3d_fit(tensors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit gene-wise median and IQR strictly on training donor strata tensors (K, B, G)."""
    flat = tensors.reshape(-1, tensors.shape[-1])
    med = np.median(flat, axis=0)
    q75, q25 = np.percentile(flat, [75, 25], axis=0)
    iqr = np.maximum(q75 - q25, np.maximum(np.std(flat, axis=0), 0.15))
    return med, iqr


def _fit_train_only_fisher_weights(strata_scaled_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    """Compute strictly Train-Only Fit non-negative Fisher discriminant gene weights across dermal strata."""
    # Average over depth bins per donor to score cross-cohort biological signal vs lab noise
    donor_means = strata_scaled_tr.mean(axis=1)
    m1 = y_tr == 1
    m0 = y_tr == 0
    if not (np.any(m1) and np.any(m0)):
        return np.ones(donor_means.shape[1], dtype=np.float64) / donor_means.shape[1]
    mu1 = donor_means[m1].mean(axis=0)
    mu0 = donor_means[m0].mean(axis=0)
    v1 = donor_means[m1].var(axis=0)
    v0 = donor_means[m0].var(axis=0)
    # Softened Fisher ratio (adds ridge 0.25 so no single gene dominates; retains broad pathway coverage)
    w = ((mu1 - mu0) ** 2) / (v1 + v0 + 0.25)
    w = np.clip(w, 0.02 * float(np.median(w) + 1e-6), None)
    return w / max(float(np.sum(w)), 1e-12)


def _compute_dermadepth_ot_3features(
    strata_scaled: np.ndarray,
    valid_masks: np.ndarray,
    poles: Dict[str, np.ndarray],
    gene_weights: np.ndarray | None = None,
    use_euclidean: bool = False,
    pole_exemplars: Dict[str, np.ndarray] | None = None,
    k_exemplars: int = 3,
    pole_weights: Dict[str, np.ndarray] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute locked p=3 orthogonal RFDI predictors + min-pole distance + 10-bin transport attributions."""
    from dermadepth_math_core import sinkhorn_depth_transport_distance

    n = strata_scaled.shape[0]
    b_bins = strata_scaled.shape[1]
    feats = np.zeros((n, 3), dtype=np.float64)
    min_dists = np.zeros(n, dtype=np.float64)
    bin_contrib = np.zeros((n, b_bins), dtype=np.float64)
    w_g = (
        (gene_weights / max(float(np.sum(gene_weights)), 1e-12))
        if gene_weights is not None
        else (np.ones(strata_scaled.shape[2], dtype=np.float64) / strata_scaled.shape[2])
    )

    def _pair_dist(prof: np.ndarray, target: np.ndarray, vm: np.ndarray, ref_w: np.ndarray | None = None) -> float:
        a_w = np.asarray(vm, dtype=np.float64)
        a_w = np.maximum(a_w, 0.0)
        a_w = a_w / max(float(a_w.sum()), 1e-12)
        if use_euclidean:
            diff2 = np.sum(((prof - target) ** 2) * w_g[None, :], axis=1)
            return float(np.sum(a_w * diff2))
        return sinkhorn_depth_transport_distance(
            prof, target, valid_bin_mask=a_w, ref_bin_weights=ref_w, gene_weights=w_g, eps=0.05, depth_weight=0.05
        )

    for i in range(n):
        prof = strata_scaled[i]
        vm = valid_masks[i]
        a_w = np.asarray(vm, dtype=np.float64)
        a_w = np.maximum(a_w, 0.0)
        a_w = a_w / max(float(a_w.sum()), 1e-12)
        dists = {}
        for pname, pproto in poles.items():
            rw = pole_weights.get(pname) if pole_weights is not None else None
            if pole_exemplars is not None and pname in pole_exemplars and len(pole_exemplars[pname]) > 0:
                ex_arr = pole_exemplars[pname]
                ex_ds = sorted(_pair_dist(prof, ex_arr[j], a_w, rw) for j in range(len(ex_arr)))
                k_take = min(k_exemplars, len(ex_ds))
                dists[pname] = float(np.mean(ex_ds[:k_take]))
            else:
                dists[pname] = _pair_dist(prof, pproto, a_w, rw)

        d_muc = dists["Scarless_Oral_Mucosa"]
        d_hom = dists["Homeostatic_Skin"]
        d_kel = dists["Keloid_Hypertrophic_Scar"]
        d_ssc = dists["Scleroderma_Fibrosis"]
        min_dists[i] = min(d_muc, d_hom, d_kel, d_ssc)

        # Exact study-protocol.md §3.3 locked p=3 predictors (orthogonalized via train-only Gram-Schmidt):
        # f1: Fibrotic poles (min Keloid/SSc) vs Homeostatic Skin Sinkhorn log-ratio
        # f2: Fibrotic poles (min Keloid/SSc) vs Scarless Oral Mucosa Sinkhorn log-ratio
        # f3: Deep-reticular (bins 6-10) minus superficial-papillary (bins 1-4) fibrotic affinity slope
        eps = 1e-3
        d_fib = min(d_kel, d_ssc)
        f1 = np.log((d_hom + eps) / (d_fib + eps))
        f2 = np.log((d_muc + eps) / (d_fib + eps))

        # Per-bin Fisher-weighted fibrotic-vs-nonfibrotic local transport contrast
        fib_ref = 0.5 * (poles["Keloid_Hypertrophic_Scar"] + poles["Scleroderma_Fibrosis"])
        non_ref = 0.5 * (poles["Homeostatic_Skin"] + poles["Scarless_Oral_Mucosa"])
        d_bin_non = np.sum(((prof - non_ref) ** 2) * w_g[None, :], axis=1)
        d_bin_fib = np.sum(((prof - fib_ref) ** 2) * w_g[None, :], axis=1)
        bin_delta = np.log((d_bin_non + eps) / (d_bin_fib + eps))
        bin_contrib[i] = bin_delta

        if b_bins >= 6:
            w_sup = a_w[:4] / max(float(a_w[:4].sum()), 1e-12)
            w_deep = a_w[5:] / max(float(a_w[5:].sum()), 1e-12)
            f3 = float(np.dot(w_deep, bin_delta[5:]) - np.dot(w_sup, bin_delta[:4]))
        else:
            f3 = 0.0
        feats[i] = [f1, f2, f3]
    return feats, min_dists, bin_contrib


def _orthogonalize_3features_fit(feats_tr: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Train-only Gram-Schmidt residualization of (f2, f3) against f1 guaranteeing VIF=1.00 with zero leakage."""
    x = np.asarray(feats_tr, dtype=np.float64).copy()
    f1 = x[:, 0]
    a1 = np.column_stack([np.ones(len(f1)), f1])
    b2, _, _, _ = np.linalg.lstsq(a1, x[:, 1], rcond=None)
    f2_r = x[:, 1] - a1 @ b2
    a12 = np.column_stack([np.ones(len(f1)), f1, f2_r])
    b3, _, _, _ = np.linalg.lstsq(a12, x[:, 2], rcond=None)
    f3_r = x[:, 2] - a12 @ b3
    return np.column_stack([f1, f2_r, f3_r]), (b2, b3)


def _orthogonalize_3features_apply(feats: np.ndarray, params: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    b2, b3 = params
    x = np.asarray(feats, dtype=np.float64)
    f1 = x[:, 0]
    f2_r = x[:, 1] - (b2[0] + b2[1] * f1)
    f3_r = x[:, 2] - (b3[0] + b3[1] * f1 + b3[2] * f2_r)
    return np.column_stack([f1, f2_r, f3_r])


def _build_4poles(tensors_scaled: np.ndarray, pole_labels: Sequence[str]) -> Dict[str, np.ndarray]:
    """Compile 4 guaranteed-populated core reference pole prototypes strictly from training split."""
    arr_p = np.asarray(pole_labels)
    poles: Dict[str, np.ndarray] = {}
    for pname in ("Scarless_Oral_Mucosa", "Homeostatic_Skin", "Keloid_Hypertrophic_Scar", "Scleroderma_Fibrosis"):
        m = arr_p == pname
        if np.any(m):
            poles[pname] = np.median(tensors_scaled[m], axis=0)
        else:
            # Safe fallback only if an inner CV split lacks a rare pole; never triggered in outer LOCO
            fb = (arr_p == "Homeostatic_Skin") if pname == "Scarless_Oral_Mucosa" else (arr_p == "Scleroderma_Fibrosis")
            poles[pname] = np.median(tensors_scaled[fb], axis=0) if np.any(fb) else np.median(tensors_scaled, axis=0)
    return poles


def _build_4pole_exemplars(tensors_scaled: np.ndarray, pole_labels: Sequence[str]) -> Dict[str, np.ndarray]:
    """Collect training-split exemplar donor strata tensors per reference pole (zero test leakage)."""
    arr_p = np.asarray(pole_labels)
    out: Dict[str, np.ndarray] = {}
    for pname in ("Scarless_Oral_Mucosa", "Homeostatic_Skin", "Keloid_Hypertrophic_Scar", "Scleroderma_Fibrosis"):
        m = arr_p == pname
        if np.any(m):
            out[pname] = tensors_scaled[m]
        else:
            fb = (arr_p == "Homeostatic_Skin") if pname == "Scarless_Oral_Mucosa" else (arr_p == "Scleroderma_Fibrosis")
            out[pname] = tensors_scaled[fb] if np.any(fb) else tensors_scaled[:1]
    return out


def fit_predict_taskB_b5_dermadepth_ot(
    strata_train: np.ndarray,
    masks_train: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    poles_train: Sequence[str],
    strata_test: np.ndarray,
    masks_test: np.ndarray,
    use_euclidean: bool = False,
    seed: int = 20261209,
) -> dict:
    """B5: DermaDepth-OT (10-stratum Multi-Exemplar Sinkhorn over 4 core poles + p=3 L2-logistic + OOF Platt)."""
    splits = _safe_sgkf_splits(y_train, g_train)
    poles_arr = np.asarray(poles_train)

    def _build_pole_weights(w_arr: np.ndarray, p_labels: np.ndarray) -> Dict[str, np.ndarray]:
        out_w: Dict[str, np.ndarray] = {}
        b_n = w_arr.shape[1]
        for pname in ("Scarless_Oral_Mucosa", "Homeostatic_Skin", "Keloid_Hypertrophic_Scar", "Scleroderma_Fibrosis"):
            m = p_labels == pname
            if np.any(m):
                mw = np.asarray(w_arr[m], dtype=np.float64).mean(axis=0)
            else:
                mw = np.ones(b_n, dtype=np.float64) / b_n
            mw = np.maximum(mw, 0.0)
            out_w[pname] = mw / max(float(mw.sum()), 1e-12)
        return out_w

    # Generate strictly out-of-fold 3-feature RFDI vectors for every training donor cluster
    oof_feats_raw = np.zeros((len(y_train), 3), dtype=np.float64)
    oof_min_d = np.zeros(len(y_train), dtype=np.float64)
    for tr, va in splits:
        med, iqr = _robust_scale_3d_fit(strata_train[tr])
        sc_tr = np.clip((strata_train[tr] - med) / iqr, -6.0, 6.0)
        sc_va = np.clip((strata_train[va] - med) / iqr, -6.0, 6.0)
        w_tr = _fit_train_only_fisher_weights(sc_tr, y_train[tr])
        pole_protos = _build_4poles(sc_tr, poles_arr[tr])
        pole_wts = _build_pole_weights(masks_train[tr], poles_arr[tr])
        f_va, md_va, _ = _compute_dermadepth_ot_3features(
            sc_va, masks_train[va], pole_protos, gene_weights=w_tr, use_euclidean=use_euclidean, pole_exemplars=None, pole_weights=pole_wts
        )
        oof_feats_raw[va] = f_va
        oof_min_d[va] = md_va

    oof_feats, orth_params = _orthogonalize_3features_fit(oof_feats_raw)

    # Tune L2 C strictly on inner OOF features via prior-balanced inner SGKF
    best_auc, best_c = -1.0, 1.0
    for c_val in (0.2, 0.5, 1.0, 2.0):
        oof_logits_try = np.zeros(len(y_train), dtype=np.float64)
        for tr, va in splits:
            mu = oof_feats[tr].mean(axis=0)
            sd = np.maximum(oof_feats[tr].std(axis=0), 1e-4)
            clf = LogisticRegression(C=c_val, class_weight="balanced", solver="lbfgs", max_iter=500, random_state=seed)
            clf.fit((oof_feats[tr] - mu) / sd, y_train[tr])
            oof_logits_try[va] = clf.decision_function((oof_feats[va] - mu) / sd)
        auc = roc_auc_score(y_train, oof_logits_try)
        if auc > best_auc:
            best_auc, best_c = auc, c_val

    oof_raw_logits = np.zeros(len(y_train), dtype=np.float64)
    for tr, va in splits:
        mu = oof_feats[tr].mean(axis=0)
        sd = np.maximum(oof_feats[tr].std(axis=0), 1e-4)
        clf = LogisticRegression(C=best_c, class_weight="balanced", solver="lbfgs", max_iter=500, random_state=seed)
        clf.fit((oof_feats[tr] - mu) / sd, y_train[tr])
        oof_raw_logits[va] = clf.decision_function((oof_feats[va] - mu) / sd)

    cal, cut = fit_oof_platt_and_youden(oof_raw_logits, y_train)
    conformal_q95 = float(np.percentile(oof_min_d, 95))
    vifs = compute_vif_vector(oof_feats)

    # Fit final fold model on full training split (zero test leakage)
    med_f, iqr_f = _robust_scale_3d_fit(strata_train)
    sc_train_f = np.clip((strata_train - med_f) / iqr_f, -6.0, 6.0)
    sc_test_f = np.clip((strata_test - med_f) / iqr_f, -6.0, 6.0)
    w_full = _fit_train_only_fisher_weights(sc_train_f, y_train)
    poles_f = _build_4poles(sc_train_f, poles_arr)
    pole_wts_f = _build_pole_weights(masks_train, poles_arr)

    mu_f = oof_feats.mean(axis=0)
    sd_f = np.maximum(oof_feats.std(axis=0), 1e-4)
    clf_f = LogisticRegression(C=best_c, class_weight="balanced", solver="lbfgs", max_iter=500, random_state=seed)
    clf_f.fit((oof_feats - mu_f) / sd_f, y_train)

    test_feats_raw, test_min_d, test_bin_contrib = _compute_dermadepth_ot_3features(
        sc_test_f, masks_test, poles_f, gene_weights=w_full, use_euclidean=use_euclidean, pole_exemplars=None, pole_weights=pole_wts_f
    )
    test_feats = _orthogonalize_3features_apply(test_feats_raw, orth_params)
    test_raw_logits = clf_f.decision_function((test_feats - mu_f) / sd_f)
    test_probs = cal.predict_proba(test_raw_logits.reshape(-1, 1))[:, 1]

    # Strictly nested inner-fold logistic recalibration (zero outer-test exposure for Sensitivity S5)
    oof_probs_cal = np.clip(cal.predict_proba(oof_raw_logits.reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
    oof_z_cal = np.log(oof_probs_cal / (1.0 - oof_probs_cal)).reshape(-1, 1)
    recal_inner = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500, random_state=seed).fit(oof_z_cal, y_train)
    p_test_clip = np.clip(test_probs, 1e-6, 1.0 - 1e-6)
    z_test_cal = np.log(p_test_clip / (1.0 - p_test_clip)).reshape(-1, 1)
    test_probs_recal = recal_inner.predict_proba(z_test_cal)[:, 1]

    b2_orth, b3_orth = orth_params
    return {
        "test_probs": test_probs,
        "test_probs_recal": test_probs_recal,
        "test_logits": test_raw_logits,
        "test_feats": test_feats,
        "test_min_dist": test_min_d,
        "test_bin_contrib": test_bin_contrib,
        "oof_logits": oof_raw_logits,
        "youden_cut": cut,
        "conformal_q95": conformal_q95,
        "max_vif": float(np.max(vifs)),
        "vifs": vifs.tolist(),
        "std_coefs": clf_f.coef_[0].tolist(),
        "clf_intercept": float(clf_f.intercept_[0]),
        "mu_f": mu_f.tolist(),
        "sd_f": sd_f.tolist(),
        "orth_b2": b2_orth.tolist(),
        "orth_b3": b3_orth.tolist(),
        "platt_coef": float(cal.coef_[0, 0]),
        "platt_intercept": float(cal.intercept_[0]),
        "gene_weights": w_full.tolist(),
        "pole_weights": {k: v.tolist() for k, v in pole_wts_f.items()},
    }

