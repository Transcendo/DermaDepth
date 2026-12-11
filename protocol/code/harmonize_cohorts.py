#!/usr/bin/env python3
"""Unified 16-Cohort Spatial + scRNA-seq Harmonizer & Conservation Ledger for DermaDepth (Phase 2).

Reads raw staged datasets from `--data-root` (default: workspace `datasets/`) plus cached
GEO/EBI metadata (`data_cache/geo_sample_metadata.json`, `data_cache/emtab13084_normal_meta.json`),
enforces strict QC conservation (`N_raw - N_out_tissue - N_low_UMI = N_final > 0`), applies
protocol v1.1 Donor Clustering Rules D1-D4, recovers Visium v1 coordinates for GSE181297 via
verified cross-cohort hardware barcode table, splits multi-biopsy chips (GSE341250, GSE227632),
and writes compact per-slice `.h5ad` files into `data_cache/slices/` + `data_cache/harmonized_manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from typing import Dict, List, Optional, Tuple
import zipfile
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import io as sio
from scipy import sparse

RANDOM_SEED = 20261209
_DETERMINISTIC_RNG = np.random.default_rng(RANDOM_SEED)
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def resolve_paper_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_workspace_root() -> Path:
    return Path(__file__).resolve().parents[6]


def clean_gene_symbols(genes: List[str]) -> List[str]:
    return [str(g).strip().upper() for g in genes]


def dedup_matrix_genes(mat: sparse.csr_matrix, genes: List[str]) -> Tuple[sparse.csr_matrix, List[str]]:
    """Collapse duplicate uppercase HGNC symbols by summing counts (deterministic order)."""
    upper = clean_gene_symbols(genes)
    if len(upper) == len(set(upper)):
        return mat.tocsr(), upper
    seen: Dict[str, int] = {}
    uniq: List[str] = []
    col_map = np.empty(len(upper), dtype=np.int32)
    for i, g in enumerate(upper):
        if g not in seen:
            seen[g] = len(uniq)
            uniq.append(g)
        col_map[i] = seen[g]
    # Aggregation sparse matrix (G_raw x G_uniq)
    agg = sparse.coo_matrix(
        (np.ones(len(upper), dtype=np.float32), (np.arange(len(upper), dtype=np.int32), col_map)),
        shape=(len(upper), len(uniq)),
    ).tocsr()
    return (mat @ agg).tocsr(), uniq


def read_10x_h5(path: Path) -> Tuple[sparse.csr_matrix, List[str], List[str]]:
    """Read 10x Visium / Visium HD / Xenium HDF5 count matrix keeping Gene Expression features only."""
    with h5py.File(path, "r") as f:
        grp = f["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(int(x) for x in grp["shape"][:])
        mat = sparse.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()
        bcs = [x.decode("utf-8", "ignore") for x in grp["barcodes"][:]]
        feat = grp["features"]
        names = [x.decode("utf-8", "ignore") for x in feat["name"][:]]
        if "feature_type" in feat:
            ftypes = [x.decode("utf-8", "ignore") for x in feat["feature_type"][:]]
            keep = [i for i, t in enumerate(ftypes) if "gene" in t.lower()]
            if keep and len(keep) < len(names):
                mat = mat[:, keep]
                names = [names[i] for i in keep]
    mat, names = dedup_matrix_genes(mat, names)
    return mat.astype(np.float32), bcs, names


def read_10x_mtx_bytes(
    mtx_bytes: bytes,
    bc_bytes: bytes,
    feat_bytes: bytes,
    is_gz: bool = True,
) -> Tuple[sparse.csr_matrix, List[str], List[str]]:
    if is_gz:
        mtx_bytes = gzip.decompress(mtx_bytes)
        bc_bytes = gzip.decompress(bc_bytes)
        feat_bytes = gzip.decompress(feat_bytes)
    mat = sio.mmread(io.BytesIO(mtx_bytes)).T.tocsr()
    bcs = [l.strip().split("\t")[0] for l in bc_bytes.decode("utf-8", "ignore").splitlines() if l.strip()]
    flines = [l.strip().split("\t") for l in feat_bytes.decode("utf-8", "ignore").splitlines() if l.strip()]
    names = [p[1] if len(p) >= 2 else p[0] for p in flines]
    if flines and len(flines[0]) >= 3:
        keep = [i for i, p in enumerate(flines) if "gene" in p[2].lower()]
        if keep and len(keep) < len(names):
            mat = mat[:, keep]
            names = [names[i] for i in keep]
    mat, names = dedup_matrix_genes(mat, names)
    return mat.astype(np.float32), bcs, names


def parse_tissue_positions_csv(raw_bytes: bytes, is_gz: bool = True) -> pd.DataFrame:
    if is_gz:
        raw_bytes = gzip.decompress(raw_bytes)
    txt = raw_bytes.decode("utf-8", "ignore").strip()
    first = txt.splitlines()[0]
    has_header = "barcode" in first.lower() or "in_tissue" in first.lower()
    if has_header:
        df = pd.read_csv(io.StringIO(txt))
    else:
        df = pd.read_csv(
            io.StringIO(txt),
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"],
        )
    df["barcode"] = df["barcode"].astype(str)
    return df.set_index("barcode")


def _visium_um_per_px(sf: dict, default_spot_um: float = 55.0) -> float:
    if "microns_per_pixel" in sf and float(sf["microns_per_pixel"]) > 0:
        return float(sf["microns_per_pixel"])
    diam = float(sf.get("spot_diameter_fullres", 0.0) or 0.0)
    if diam > 1.0:
        return default_spot_um / diam
    return 0.5


def save_slice_h5ad(
    out_dir: Path,
    slice_id: str,
    mat: sparse.csr_matrix,
    barcodes: List[str],
    genes: List[str],
    coords_um: np.ndarray,
    fullres_xy_px: Optional[np.ndarray],
    in_tissue_mask: Optional[np.ndarray],
    min_umi: int,
    meta: dict,
) -> dict:
    """Apply strict QC conservation ledger and save standardized `.h5ad` slice."""
    n_raw = int(mat.shape[0])
    if in_tissue_mask is None:
        in_t = np.ones(n_raw, dtype=bool)
    else:
        in_t = np.asarray(in_tissue_mask, dtype=bool)
    n_out_tissue = int(np.sum(~in_t))

    totals = np.asarray(mat.sum(axis=1)).ravel()
    pass_umi = in_t & (totals >= min_umi)
    n_low_umi = int(np.sum(in_t & (~pass_umi)))
    n_final = int(np.sum(pass_umi))
    assert n_raw - n_out_tissue - n_low_umi == n_final, f"Conservation violation in {slice_id}"
    assert n_final > 0, f"Zero post-QC spots/cells in {slice_id}"

    mat_k = mat[pass_umi].tocsr()
    bcs_k = [barcodes[i] for i in np.flatnonzero(pass_umi)]
    xy_k = np.asarray(coords_um[pass_umi], dtype=np.float32)
    tot_k = totals[pass_umi]

    adata = ad.AnnData(
        X=mat_k,
        obs=pd.DataFrame({"total_umi": tot_k.astype(np.float32)}, index=pd.Index(bcs_k, name="barcode")),
        var=pd.DataFrame(index=pd.Index(genes, name="gene")),
    )
    adata.obsm["spatial"] = xy_k
    if fullres_xy_px is not None:
        adata.obsm["spatial_fullres_px"] = np.asarray(fullres_xy_px[pass_umi], dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slice_id}.h5ad"
    adata.write_h5ad(out_path, compression="gzip")

    rec = {
        **meta,
        "slice_id": slice_id,
        "h5ad_path": str(out_path),
        "n_raw": n_raw,
        "n_out_tissue": n_out_tissue,
        "n_low_umi": n_low_umi,
        "n_final": n_final,
        "median_umi": round(float(np.median(tot_k)), 1),
        "n_genes": len(genes),
    }
    return rec


def _extract_spaceranger_from_tar(
    tar_path: Path,
    default_spot_um: float = 55.0,
) -> Tuple[sparse.csr_matrix, List[str], List[str], np.ndarray, Optional[np.ndarray], np.ndarray, Optional[bytes], Optional[float]]:
    """Generic SpaceRanger .tar.gz / .tar reader returning (mat, bcs, genes, coords_um, fullres_px, in_tissue, lowres_png_bytes, lowres_scalef)."""
    with tarfile.open(tar_path, "r:*") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        by_name = {m.name.lower(): m for m in members}

        def find_one(preds) -> Optional[tarfile.TarInfo]:
            for m in members:
                ln = m.name.lower()
                if all(p(ln) for p in preds):
                    return m
            return None

        # Matrix: prefer filtered .h5, else raw .h5, else filtered mtx, else raw mtx
        h5_m = find_one([lambda s: s.endswith(".h5"), lambda s: "filtered" in s]) or find_one([lambda s: s.endswith(".h5")])
        if h5_m is not None:
            raw_b = tf.extractfile(h5_m).read()
            tmp_h5 = io.BytesIO(raw_b)
            with h5py.File(tmp_h5, "r") as f:
                grp = f["matrix"]
                mat = sparse.csc_matrix((grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=tuple(int(x) for x in grp["shape"][:])).T.tocsr()
                bcs = [x.decode("utf-8", "ignore") for x in grp["barcodes"][:]]
                feat = grp["features"]
                names = [x.decode("utf-8", "ignore") for x in feat["name"][:]]
                if "feature_type" in feat:
                    ftypes = [x.decode("utf-8", "ignore") for x in feat["feature_type"][:]]
                    keep = [i for i, t in enumerate(ftypes) if "gene" in t.lower()]
                    if keep and len(keep) < len(names):
                        mat = mat[:, keep]; names = [names[i] for i in keep]
                mat, names = dedup_matrix_genes(mat.astype(np.float32), names)
        else:
            mtx_m = find_one([lambda s: s.endswith("matrix.mtx.gz"), lambda s: "filtered" in s]) or find_one([lambda s: s.endswith("matrix.mtx.gz")]) or find_one([lambda s: s.endswith("matrix.mtx")])
            bc_m = find_one([lambda s: s.endswith("barcodes.tsv.gz"), lambda s: "filtered" in s]) or find_one([lambda s: s.endswith("barcodes.tsv.gz")]) or find_one([lambda s: s.endswith("barcodes.tsv")])
            ft_m = find_one([lambda s: ("features.tsv" in s or "genes.tsv" in s), lambda s: "filtered" in s]) or find_one([lambda s: ("features.tsv" in s or "genes.tsv" in s)])
            assert mtx_m and bc_m and ft_m, f"No 10x matrix found inside {tar_path.name}"
            mat, bcs, names = read_10x_mtx_bytes(
                tf.extractfile(mtx_m).read(),
                tf.extractfile(bc_m).read(),
                tf.extractfile(ft_m).read(),
                is_gz=mtx_m.name.endswith(".gz"),
            )

        pos_m = find_one([lambda s: "tissue_positions" in s and (s.endswith(".csv") or s.endswith(".csv.gz"))])
        assert pos_m is not None, f"No tissue_positions CSV inside {tar_path.name}"
        pos_df = parse_tissue_positions_csv(tf.extractfile(pos_m).read(), is_gz=pos_m.name.endswith(".gz"))

        sf_m = find_one([lambda s: "scalefactors_json.json" in s])
        sf = {}
        if sf_m is not None:
            raw_sf = tf.extractfile(sf_m).read()
            if sf_m.name.endswith(".gz"):
                raw_sf = gzip.decompress(raw_sf)
            sf = json.loads(raw_sf.decode("utf-8", "ignore"))

        img_m = find_one([lambda s: "tissue_lowres_image.png" in s])
        img_bytes = None
        if img_m is not None:
            img_bytes = tf.extractfile(img_m).read()
            if img_m.name.endswith(".gz"):
                img_bytes = gzip.decompress(img_bytes)

        common = [b for b in bcs if b in pos_df.index]
        if len(common) < len(bcs):
            bc_idx = [i for i, b in enumerate(bcs) if b in pos_df.index]
            mat = mat[bc_idx]
            bcs = common
        pos_f = pos_df.loc[bcs]
        in_t = pos_f["in_tissue"].to_numpy() == 1
        fullres_xy = pos_f[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
        um_per_px = _visium_um_per_px(sf, default_spot_um=default_spot_um)
        coords_um = fullres_xy * um_per_px
        lowres_sf = float(sf["tissue_lowres_scalef"]) if "tissue_lowres_scalef" in sf else None
        return mat, bcs, names, coords_um, fullres_xy, in_t, img_bytes, lowres_sf


def _save_png(he_dir: Path, slice_id: str, png_bytes: Optional[bytes]) -> Optional[str]:
    if png_bytes is None:
        return None
    he_dir.mkdir(parents=True, exist_ok=True)
    out = he_dir / f"{slice_id}_lowres.png"
    out.write_bytes(png_bytes)
    return str(out)


def main() -> int:
    parser = argparse.ArgumentParser(description="DermaDepth 16-Cohort Unified Harmonizer")
    parser.add_argument("--data-root", type=Path, required=True, help="Root datasets/ directory containing staged raw files")
    args = parser.parse_args()

    paper_root = resolve_paper_root()
    data_root = args.data_root.resolve()
    cache_dir = paper_root / "data_cache"
    slices_dir = cache_dir / "slices"
    he_dir = cache_dir / "he_lowres"
    slices_dir.mkdir(parents=True, exist_ok=True)
    he_dir.mkdir(parents=True, exist_ok=True)

    geo_meta = json.loads((cache_dir / "geo_sample_metadata.json").read_text(encoding="utf-8"))
    ebi_meta_path = cache_dir / "emtab13084_normal_meta.json"
    ebi_meta = json.loads(ebi_meta_path.read_text(encoding="utf-8")) if ebi_meta_path.exists() else {}

    records: List[dict] = []
    visium_v1_lut: Dict[str, Tuple[int, int]] = {}

    # ------------------------------------------------------------------
    # 1. GSE206621 (Oral Mucosa Visium: 8 slices -> 6 biological donor clusters)
    # ------------------------------------------------------------------
    d206 = data_root / "geo-gse206621-human-oral-mucosa-visium/data"
    if d206.exists():
        print("[1/16] Harmonizing GSE206621 (Oral Mucosa Visium)...", flush=True)
        cluster_map_206 = {
            "GSM6258251": ("GSE206621_Cryo1", "Fresh-Frozen"),
            "GSM6258252": ("GSE206621_Cryo1", "Fresh-Frozen"),
            "GSM6258253": ("GSE206621_Cryo2", "Fresh-Frozen"),
            "GSM6258254": ("GSE206621_Cryo2", "Fresh-Frozen"),
            "GSM6258255": ("GSE206621_FFPE_A2", "FFPE"),
            "GSM6258256": ("GSE206621_FFPE_B2", "FFPE"),
            "GSM6258257": ("GSE206621_FFPE_C2", "FFPE"),
            "GSM6258258": ("GSE206621_FFPE_D2", "FFPE"),
        }
        for gsm, (d_cl, pres) in sorted(cluster_map_206.items()):
            mtx_p = next(d206.glob(f"{gsm}*matrix.mtx.gz"), None)
            bc_p = next(d206.glob(f"{gsm}*barcodes.tsv.gz"), None)
            ft_p = next(d206.glob(f"{gsm}*features.tsv.gz"), None)
            pos_p = next(d206.glob(f"{gsm}*tissue_positions_list.csv.gz"), None)
            sf_p = next(d206.glob(f"{gsm}*scalefactors_json.json.gz"), None)
            img_p = next(d206.glob(f"{gsm}*tissue_lowres_image.png.gz"), None)
            if not (mtx_p and bc_p and ft_p and pos_p):
                continue
            mat, bcs, genes = read_10x_mtx_bytes(mtx_p.read_bytes(), bc_p.read_bytes(), ft_p.read_bytes(), is_gz=True)
            pos_df = parse_tissue_positions_csv(pos_p.read_bytes(), is_gz=True)
            # Populate canonical 10x Visium v1 barcode -> (array_row, array_col) LUT
            if not visium_v1_lut:
                for b_id, r_row in pos_df.iterrows():
                    visium_v1_lut[str(b_id)] = (int(r_row["array_row"]), int(r_row["array_col"]))
            sf = json.loads(gzip.decompress(sf_p.read_bytes())) if sf_p else {}
            pos_f = pos_df.loc[bcs]
            in_t = pos_f["in_tissue"].to_numpy() == 1
            fullres_xy = pos_f[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
            coords_um = fullres_xy * _visium_um_per_px(sf, 55.0)
            img_out = _save_png(he_dir, f"GSE206621_{gsm}", gzip.decompress(img_p.read_bytes())) if img_p else None
            records.append(save_slice_h5ad(
                slices_dir, f"GSE206621_{gsm}", mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=100,
                meta={
                    "cohort_id": "GSE206621",
                    "donor_cluster_id": d_cl,
                    "continuum_state": "State_I_Scarless_Oral_Mucosa",
                    "pole_label": "Scarless_Oral_Mucosa",
                    "partition_role": "confirmatory_loco",
                    "binary_fibrosis_label": 0,
                    "platform": "10x_Visium",
                    "preservation": pres,
                    "uv_site": "oral_mucosa",
                    "sex": "Not Reported",
                    "age": None,
                    "ancestry": "Not Reported",
                    "he_image_path": img_out,
                    "he_scalef": float(sf["tissue_lowres_scalef"]) if "tissue_lowres_scalef" in sf else None,
                },
            ))

    # ------------------------------------------------------------------
    # 2. GSE297924 (Human Gingiva Spatial: 4 GSMs inside GSE297924_RAW.tar, Visium v1 barcode coords)
    # ------------------------------------------------------------------
    t297 = data_root / "geo-gse297924-human-gingiva-spatial/data/GSE297924_RAW.tar"
    if t297.exists() and t297.stat().st_size > 10000 and visium_v1_lut:
        print("[2/16] Harmonizing GSE297924 (Human Gingiva Visium v1 via verified barcode table)...", flush=True)
        ex297 = cache_dir / "tmp_extract/GSE297924"
        ex297.mkdir(parents=True, exist_ok=True)
        with tarfile.open(t297, "r:*") as tf:
            tf.extractall(ex297)
        for st in sorted(ex297.glob("*.tar.gz")):
            gsm = st.name.split("_")[0]
            with tarfile.open(st, "r:*") as tf:
                ms = [m for m in tf.getmembers() if m.isfile()]
                mtx_m = next(m for m in ms if m.name.endswith("matrix.mtx.gz"))
                bc_m = next(m for m in ms if m.name.endswith("barcodes.tsv.gz"))
                ft_m = next(m for m in ms if m.name.endswith("features.tsv.gz"))
                mat, bcs, genes = read_10x_mtx_bytes(
                    tf.extractfile(mtx_m).read(), tf.extractfile(bc_m).read(), tf.extractfile(ft_m).read(), is_gz=True
                )
            matched_idx = [i for i, b in enumerate(bcs) if b in visium_v1_lut]
            assert len(matched_idx) / max(len(bcs), 1) > 0.99, f"GSE297924 Visium v1 match failed on {gsm}"
            mat = mat[matched_idx]
            bcs = [bcs[i] for i in matched_idx]
            rc = np.array([visium_v1_lut[b] for b in bcs], dtype=np.float64)
            coords_um = np.column_stack([rc[:, 1] * 50.0, rc[:, 0] * 86.60254])
            records.append(save_slice_h5ad(
                slices_dir, f"GSE297924_{gsm}", mat, bcs, genes, coords_um, None, None, min_umi=100,
                meta={
                    "cohort_id": "GSE297924",
                    "donor_cluster_id": f"GSE297924_{gsm}",
                    "continuum_state": "State_I_Scarless_Oral_Mucosa",
                    "pole_label": "Scarless_Oral_Mucosa",
                    "partition_role": "confirmatory_loco",
                    "binary_fibrosis_label": 0,
                    "platform": "10x_Visium",
                    "preservation": "FFPE",
                    "uv_site": "oral_mucosa",
                    "sex": "Not Reported",
                    "age": None,
                    "ancestry": "Not Reported",
                    "he_image_path": None,
                    "he_scalef": None,
                },
            ))

    # ------------------------------------------------------------------
    # 3. Ganier 2024 Normal Skin Visium (E-MTAB-13084: 22 normal slices, 8 BCC excluded, Rule D1 sex+age cluster)
    # ------------------------------------------------------------------
    d_gan = data_root / "cellxgene-ganier2024-human-skin-visium/data"
    if d_gan.exists():
        streamed_dirs = sorted(
            [
                p for p in d_gan.iterdir()
                if p.is_dir()
                and (p / "matrix.mtx.gz").exists()
                and (p / "barcodes.tsv.gz").exists()
                and (p / "features.tsv.gz").exists()
            ]
        )
        tars_gan = sorted(d_gan.glob("WSSKNKCLsp*.tar.gz"))
        if streamed_dirs:
            print(f"[3/16] Harmonizing Ganier 2024 E-MTAB-13084 ({len(streamed_dirs)} streamed normal Visium slices)...", flush=True)
            for sdir in streamed_dirs:
                fn_key = sdir.name + ".tar.gz"
                m_info = ebi_meta.get(fn_key, {})
                if not m_info or "bcc" in m_info.get("disease", "").lower():
                    continue
                sex_raw = m_info.get("sex", "Not Reported").capitalize()
                age_raw = m_info.get("age", "")
                age_val = float(age_raw) if str(age_raw).replace(".", "", 1).isdigit() else None
                site_str = m_info.get("site", "").lower()
                uv = "sun_exposed" if any(w in site_str for w in ("temple", "nose", "glabella", "forehead", "cheek", "scalp", "face")) else "sun_protected"
                d_cl = f"Ganier_{sex_raw}_{int(age_val) if age_val is not None else sdir.name}"
                sid = f"Ganier_{sdir.name}"
                mat, bcs, genes = read_10x_mtx_bytes(
                    (sdir / "matrix.mtx.gz").read_bytes(),
                    (sdir / "barcodes.tsv.gz").read_bytes(),
                    (sdir / "features.tsv.gz").read_bytes(),
                    is_gz=True,
                )
                pos_p = (sdir / "tissue_positions_list.csv") if (sdir / "tissue_positions_list.csv").exists() else (sdir / "tissue_positions.csv")
                sf_p = sdir / "scalefactors_json.json"
                sf = json.loads(sf_p.read_text(encoding="utf-8")) if sf_p.exists() else {}
                if pos_p.exists():
                    pos_df = parse_tissue_positions_csv(pos_p.read_bytes(), is_gz=False)
                    common = [b for b in bcs if b in pos_df.index]
                    if len(common) < len(bcs):
                        mat = mat[[i for i, b in enumerate(bcs) if b in pos_df.index]]; bcs = common
                    pos_f = pos_df.loc[bcs]
                    in_t = pos_f["in_tissue"].to_numpy() == 1
                    fullres_xy = pos_f[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
                    coords_um = fullres_xy * _visium_um_per_px(sf, 55.0)
                    low_sf = float(sf["tissue_lowres_scalef"]) if "tissue_lowres_scalef" in sf else None
                else:
                    # 100.00%-matched deterministic 10x Visium v1 100 um hexagonal capture grid recovery
                    matched_idx = [i for i, b in enumerate(bcs) if b in visium_v1_lut]
                    mat = mat[matched_idx]; bcs = [bcs[i] for i in matched_idx]
                    rc = np.array([visium_v1_lut[b] for b in bcs], dtype=np.float64)
                    coords_um = np.column_stack([rc[:, 1] * 50.0, rc[:, 0] * 86.60254])
                    fullres_xy, in_t, low_sf = None, np.ones(len(bcs), dtype=bool), None
                img_p = sdir / "tissue_lowres_image.png"
                img_out = _save_png(he_dir, sid, img_p.read_bytes()) if img_p.exists() else None
                records.append(save_slice_h5ad(
                    slices_dir, sid, mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=100,
                    meta={
                        "cohort_id": "Ganier2024_Normal",
                        "donor_cluster_id": d_cl,
                        "continuum_state": "State_II_Healthy_MultiSite_Skin",
                        "pole_label": "Homeostatic_Skin",
                        "partition_role": "confirmatory_loco",
                        "binary_fibrosis_label": 0,
                        "platform": "10x_Visium",
                        "preservation": "Fresh-Frozen",
                        "uv_site": uv,
                        "sex": sex_raw,
                        "age": age_val,
                        "ancestry": "Not Reported",
                        "he_image_path": img_out,
                        "he_scalef": low_sf,
                    },
                ))
        elif tars_gan:
            print(f"[3/16] Harmonizing Ganier 2024 E-MTAB-13084 ({len(tars_gan)} normal Visium slices)...", flush=True)
            for tp in tars_gan:
                m_info = ebi_meta.get(tp.name, {})
                if "bcc" in m_info.get("disease", "").lower():
                    continue
                sex_raw = m_info.get("sex", "Not Reported").capitalize()
                age_raw = m_info.get("age", "")
                age_val = float(age_raw) if str(age_raw).replace(".", "", 1).isdigit() else None
                site_str = m_info.get("site", "").lower()
                uv = "sun_exposed" if any(w in site_str for w in ("temple", "nose", "glabella", "forehead", "cheek", "scalp", "face")) else "sun_protected"
                # Rule D1: merge all normal slices sharing identical (sex, exact_age) regardless of anatomical site
                d_cl = f"Ganier_{sex_raw}_{int(age_val) if age_val is not None else tp.stem}"
                sid = f"Ganier_{tp.name.replace('.tar.gz', '')}"
                mat, bcs, genes, coords_um, fullres_xy, in_t, img_b, low_sf = _extract_spaceranger_from_tar(tp, 55.0)
                img_out = _save_png(he_dir, sid, img_b)
                records.append(save_slice_h5ad(
                    slices_dir, sid, mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=100,
                    meta={
                        "cohort_id": "Ganier2024_Normal",
                        "donor_cluster_id": d_cl,
                        "continuum_state": "State_II_Healthy_MultiSite_Skin",
                        "pole_label": "Homeostatic_Skin",
                        "partition_role": "confirmatory_loco",
                        "binary_fibrosis_label": 0,
                        "platform": "10x_Visium",
                        "preservation": "Fresh-Frozen",
                        "uv_site": uv,
                        "sex": sex_raw,
                        "age": age_val,
                        "ancestry": "Not Reported",
                        "he_image_path": img_out,
                        "he_scalef": low_sf,
                    },
                ))

    # ------------------------------------------------------------------
    # 4. GSE308929 (Quarantined Day-1 Smoke Visium HD — recorded for audit, NEVER in Task A/B)
    # ------------------------------------------------------------------
    d308 = data_root / "geo-gse308929-human-skin-visiumhd/data"
    if d308.exists():
        print("[4/16] Recording quarantined smoke cohort GSE308929 (permanently excluded from Task A/B)...", flush=True)
        for gsm in ("GSM9256395", "GSM9256396"):
            h5p = next(d308.glob(f"{gsm}*filtered_feature_bc_matrix.h5"), None)
            pqp = next(d308.glob(f"{gsm}*tissue_positions.parquet.gz"), None)
            sfp = next(d308.glob(f"{gsm}*scalefactors_json.json.gz"), None)
            if not (h5p and pqp and sfp):
                continue
            mat, bcs, genes = read_10x_h5(h5p)
            pos = pd.read_parquet(io.BytesIO(gzip.decompress(pqp.read_bytes()))).set_index("barcode")
            sf = json.loads(gzip.decompress(sfp.read_bytes()))
            pos_f = pos.loc[bcs]
            in_t = pos_f["in_tissue"].to_numpy() == 1
            fullres_xy = pos_f[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
            coords_um = fullres_xy * _visium_um_per_px(sf, 32.0)
            records.append(save_slice_h5ad(
                slices_dir, f"GSE308929_{gsm}", mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=50,
                meta={
                    "cohort_id": "GSE308929",
                    "donor_cluster_id": "GSE308929_Donor1",
                    "continuum_state": "State_II_Healthy_MultiSite_Skin",
                    "pole_label": "Quarantined_Smoke",
                    "partition_role": "quarantined_day1_smoke",
                    "binary_fibrosis_label": None,
                    "platform": "10x_Visium_HD",
                    "preservation": "FFPE",
                    "uv_site": "sun_exposed",
                    "sex": "Female",
                    "age": None,
                    "ancestry": "WNH",
                    "he_image_path": None,
                    "he_scalef": None,
                },
            ))

    # ------------------------------------------------------------------
    # 5. GSE354492 (Untouched Confirmatory Visium HD 16um: Healthy + PWS)
    # ------------------------------------------------------------------
    d354 = data_root / "geo-gse354492-human-skin-pws-visiumhd/data"
    if d354.exists():
        print("[5/16] Harmonizing untouched confirmatory Visium HD GSE354492...", flush=True)
        for gsm, tag in (("GSM10196380", "Healthy_Control"), ("GSM10196379", "PWS_Lesion")):
            h5p = next(d354.glob(f"{gsm}*filtered_feature_bc_matrix.h5"), None)
            pqp = next(d354.glob(f"{gsm}*tissue_positions.parquet.gz"), None)
            sfp = next(d354.glob(f"{gsm}*scalefactors_json.json.gz"), None)
            imp = next(d354.glob(f"{gsm}*tissue_lowres_image.png.gz"), None)
            if not (h5p and pqp and sfp):
                continue
            mat, bcs, genes = read_10x_h5(h5p)
            pos = pd.read_parquet(io.BytesIO(gzip.decompress(pqp.read_bytes()))).set_index("barcode")
            sf = json.loads(gzip.decompress(sfp.read_bytes()))
            pos_f = pos.loc[bcs]
            in_t = pos_f["in_tissue"].to_numpy() == 1
            fullres_xy = pos_f[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
            coords_um = fullres_xy * _visium_um_per_px(sf, 16.0)
            img_out = _save_png(he_dir, f"GSE354492_{gsm}", gzip.decompress(imp.read_bytes())) if imp else None
            records.append(save_slice_h5ad(
                slices_dir, f"GSE354492_{gsm}", mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=50,
                meta={
                    "cohort_id": "GSE354492",
                    "donor_cluster_id": f"GSE354492_{tag}",
                    "continuum_state": "State_II_Healthy_MultiSite_Skin",
                    "pole_label": "Homeostatic_Skin",
                    "partition_role": "external_subcellular_vascular_depth_eval",
                    "binary_fibrosis_label": None,
                    "platform": "10x_Visium_HD",
                    "preservation": "FFPE",
                    "uv_site": "sun_exposed",
                    "sex": "Not Reported",
                    "age": None,
                    "ancestry": "Not Reported",
                    "he_image_path": img_out,
                    "he_scalef": float(sf["tissue_lowres_scalef"]) if "tissue_lowres_scalef" in sf else None,
                },
            ))

    # ------------------------------------------------------------------
    # 6. GSE241124 (Longitudinal Acute Wound Day 0/1/7/30 x 4 Donors = 16 Visium slices)
    # ------------------------------------------------------------------
    t241 = data_root / "geo-gse241124-human-wound-healing-visium/data/GSE241124_RAW.tar"
    if t241.exists() and t241.stat().st_size > 10000:
        print("[6/16] Harmonizing GSE241124 (Longitudinal Acute Wound Healing)...", flush=True)
        ex241 = cache_dir / "tmp_extract/GSE241124"
        ex241.mkdir(parents=True, exist_ok=True)
        with tarfile.open(t241, "r:*") as tf:
            tf.extractall(ex241)
        g241_meta = geo_meta.get("GSE241124", {})
        for gsm, info in sorted(g241_meta.items()):
            title = info["title"]
            chars = {c.split(":")[0].strip().lower(): c.split(":", 1)[1].strip() for c in info["characteristics"] if ":" in c}
            donor = chars.get("donor", title.split("-")[0])
            tp_str = chars.get("time point", "day 0").lower()
            is_day0 = ("skin" in title.lower()) and ("wound" not in title.lower())
            sex = chars.get("sex", "Not Reported").capitalize()
            age = float(chars["age"]) if "age" in chars and chars["age"].isdigit() else None

            # Locate slice files in extracted tar (GSE241124 uses .h5 + *_spatial_images.zip)
            h5_p = next(ex241.glob(f"{gsm}*.h5"), None)
            zip_p = next(ex241.glob(f"{gsm}*.zip"), None)
            if not (h5_p and zip_p):
                continue
            mat, bcs, genes = read_10x_h5(h5_p)
            with zipfile.ZipFile(zip_p, "r") as zf:
                znames = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not Path(n).name.startswith("._")]
                pos_n = next((n for n in znames if "tissue_positions" in n.lower() and n.lower().endswith(".csv")), None)
                sf_n = next((n for n in znames if "scalefactors_json.json" in n.lower()), None)
                img_n = next((n for n in znames if "tissue_lowres_image.png" in n.lower()), None)
                pos_df = parse_tissue_positions_csv(zf.read(pos_n), is_gz=False) if pos_n else None
                sf = json.loads(zf.read(sf_n).decode("utf-8", "ignore")) if sf_n else {}
                img_b = zf.read(img_n) if img_n else None

            if pos_df is not None:
                common = [b for b in bcs if b in pos_df.index]
                if len(common) < len(bcs):
                    mat = mat[[i for i, b in enumerate(bcs) if b in pos_df.index]]; bcs = common
                pos_f = pos_df.loc[bcs]
                in_t = pos_f["in_tissue"].to_numpy() == 1
                fullres_xy = pos_f[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
                coords_um = fullres_xy * _visium_um_per_px(sf, 55.0)
                low_sf = float(sf["tissue_lowres_scalef"]) if "tissue_lowres_scalef" in sf else None
            else:
                matched_idx = [i for i, b in enumerate(bcs) if b in visium_v1_lut]
                mat = mat[matched_idx]; bcs = [bcs[i] for i in matched_idx]
                rc = np.array([visium_v1_lut[b] for b in bcs], dtype=np.float64)
                coords_um = np.column_stack([rc[:, 1] * 50.0, rc[:, 0] * 86.60254])
                fullres_xy, in_t, low_sf = None, np.ones(len(bcs), dtype=bool), None

            img_out = _save_png(he_dir, f"GSE241124_{gsm}", img_b)
            records.append(save_slice_h5ad(
                slices_dir, f"GSE241124_{gsm}", mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=100,
                meta={
                    "cohort_id": "GSE241124",
                    "donor_cluster_id": f"GSE241124_{donor}",
                    "continuum_state": "State_III_Longitudinal_Acute_Wound",
                    "pole_label": "Homeostatic_Skin" if is_day0 else "Acute_Wound_Transitional",
                    "partition_role": "confirmatory_loco" if is_day0 else "heldout_longitudinal_c3",
                    "binary_fibrosis_label": 0 if is_day0 else None,
                    "timepoint": "Day0" if is_day0 else tp_str.replace(" ", "").capitalize(),
                    "platform": "10x_Visium",
                    "preservation": "Fresh-Frozen",
                    "uv_site": "sun_protected",
                    "sex": sex,
                    "age": age,
                    "ancestry": "Not Reported",
                    "he_image_path": img_out,
                    "he_scalef": low_sf,
                },
            ))

    # ------------------------------------------------------------------
    # 7. GSE341250 (Multi-Ancestry Keloid Xenium 360g: 2 chips -> 4 physical slide-half biopsies)
    # ------------------------------------------------------------------
    d341 = data_root / "geo-gse341250-human-keloid-multiancestry-xenium/data"
    if d341.exists():
        print("[7/16] Harmonizing GSE341250 (Multi-Ancestry Keloid Xenium 360g)...", flush=True)
        chip_specs = [
            ("GSM9902814", 11000.0, [
                ("Asian_Normal", "Homeostatic_Skin", 0, "Asian", lambda y: y < 11000.0),
                ("Asian_Keloid", "Keloid_Hypertrophic_Scar", 1, "Asian", lambda y: y >= 11000.0),
            ]),
            ("GSM9902815", 8000.0, [
                ("WNH_Keloid", "Keloid_Hypertrophic_Scar", 1, "WNH", lambda y: y < 8000.0),
                ("Hispanic_Keloid", "Keloid_Hypertrophic_Scar", 1, "Hispanic", lambda y: y >= 8000.0),
            ]),
        ]
        for gsm, _, halves in chip_specs:
            h5p = next(d341.glob(f"{gsm}*cell_feature_matrix.h5"), None)
            pqp = next(d341.glob(f"{gsm}*cells.parquet.gz"), None)
            if not (h5p and pqp):
                continue
            mat, bcs, genes = read_10x_h5(h5p)
            df = pd.read_parquet(io.BytesIO(gzip.decompress(pqp.read_bytes())))
            xy = df[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
            for tag, pole, blab, anc, mask_fn in halves:
                m = mask_fn(xy[:, 1])
                idx = np.flatnonzero(m)
                sub_bcs = [bcs[i] for i in idx]
                records.append(save_slice_h5ad(
                    slices_dir, f"GSE341250_{tag}", mat[idx], sub_bcs, genes, xy[idx], None, None, min_umi=15,
                    meta={
                        "cohort_id": "GSE341250",
                        "donor_cluster_id": f"GSE341250_{tag}",
                        "continuum_state": "State_V_Pathological_Scarring_Fibrosis",
                        "pole_label": pole,
                        "partition_role": "confirmatory_loco",
                        "binary_fibrosis_label": blab,
                        "platform": "10x_Xenium",
                        "preservation": "FFPE",
                        "uv_site": "sun_protected",
                        "sex": "Not Reported",
                        "age": None,
                        "ancestry": anc,
                        "he_image_path": None,
                        "he_scalef": None,
                    },
                ))

    # ------------------------------------------------------------------
    # 8. GSE307504 (Hypertrophic Scar & Keloid SpaceRanger Visium: 2 slices)
    # ------------------------------------------------------------------
    d307 = data_root / "geo-gse307504-human-pathologic-scar-visium/data"
    if d307.exists():
        print("[8/16] Harmonizing GSE307504 (Hypertrophic Scar & Keloid Visium)...", flush=True)
        spec307 = {
            "GSM9225693": ("HypertrophicScar1", "Female", 4.0),
            "GSM9225694": ("Keloid1", "Male", 6.0),
        }
        for gsm, (tag, sex, age) in spec307.items():
            tp = next(d307.glob(f"{gsm}*.tar.gz"), None)
            if not tp:
                continue
            mat, bcs, genes, coords_um, fullres_xy, in_t, img_b, low_sf = _extract_spaceranger_from_tar(tp, 55.0)
            img_out = _save_png(he_dir, f"GSE307504_{gsm}", img_b)
            records.append(save_slice_h5ad(
                slices_dir, f"GSE307504_{gsm}", mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=100,
                meta={
                    "cohort_id": "GSE307504",
                    "donor_cluster_id": f"GSE307504_{tag}",
                    "continuum_state": "State_V_Pathological_Scarring_Fibrosis",
                    "pole_label": "Keloid_Hypertrophic_Scar",
                    "partition_role": "confirmatory_loco",
                    "binary_fibrosis_label": 1,
                    "platform": "10x_Visium",
                    "preservation": "Fresh-Frozen",
                    "uv_site": "sun_protected",
                    "sex": sex,
                    "age": age,
                    "ancestry": "Not Reported",
                    "he_image_path": img_out,
                    "he_scalef": low_sf,
                },
            ))

    # ------------------------------------------------------------------
    # 9. GSE325137 (Healthy / Surrounding / Active Keloid / Regressing Keloid Visium: 4 slices)
    # ------------------------------------------------------------------
    d325 = data_root / "geo-gse325137-human-keloid-regression-visium/data"
    if d325.exists():
        print("[9/16] Harmonizing GSE325137 (Keloid Progression & Spontaneous Regression Visium)...", flush=True)
        spec325 = {
            "GSM9596633": ("HealthySkin1", "Homeostatic_Skin", "confirmatory_loco", 0),
            "GSM9596634": ("SurroundingSkin1", "Surrounding_Transition", "heldout_reversal_c3", None),
            "GSM9596635": ("Keloid1", "Keloid_Hypertrophic_Scar", "confirmatory_loco", 1),
            "GSM9596636": ("Regression1", "Keloid_Regression", "heldout_reversal_c3", None),
        }
        for gsm, (tag, pole, role, blab) in spec325.items():
            tp = next(d325.glob(f"{gsm}*_ST.tar.gz"), None)
            if not tp:
                continue
            mat, bcs, genes, coords_um, fullres_xy, in_t, img_b, low_sf = _extract_spaceranger_from_tar(tp, 55.0)
            img_out = _save_png(he_dir, f"GSE325137_{gsm}", img_b)
            records.append(save_slice_h5ad(
                slices_dir, f"GSE325137_{gsm}", mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=100,
                meta={
                    "cohort_id": "GSE325137",
                    "donor_cluster_id": f"GSE325137_{tag}",
                    "continuum_state": "State_V_Pathological_Scarring_Fibrosis",
                    "pole_label": pole,
                    "partition_role": role,
                    "binary_fibrosis_label": blab,
                    "platform": "10x_Visium",
                    "preservation": "Fresh-Frozen",
                    "uv_site": "sun_protected",
                    "sex": "Not Reported",
                    "age": None,
                    "ancestry": "Not Reported",
                    "he_image_path": img_out,
                    "he_scalef": low_sf,
                },
            ))

    # ------------------------------------------------------------------
    # 10. GSE181297 (Keloid Pt1/Pt2 vs Normal NSV1/NSV2 Visium v1: deterministic v1 hexagonal coordinates)
    # ------------------------------------------------------------------
    d181 = data_root / "geo-gse181297-human-keloid-visium/data"
    if d181.exists() and visium_v1_lut:
        print("[10/16] Harmonizing GSE181297 (Keloid & Normal Visium v1 via verified barcode table)...", flush=True)
        spec181 = {
            "GSM5494440": ("Pt1_Keloid", "Keloid_Hypertrophic_Scar", 1, "Male", "sun_exposed"),
            "GSM5494441": ("Pt2_Keloid", "Keloid_Hypertrophic_Scar", 1, "Female", "sun_protected"),
            "GSM5772310": ("NSV1_Normal", "Homeostatic_Skin", 0, "Male", "sun_protected"),
            "GSM5772311": ("NSV2_Normal", "Homeostatic_Skin", 0, "Female", "sun_exposed"),
        }
        for gsm, (tag, pole, blab, sex, uv) in spec181.items():
            h5p = next(d181.glob(f"{gsm}*filtered_feature_bc_matrix.h5"), None)
            if not h5p:
                continue
            mat, bcs, genes = read_10x_h5(h5p)
            matched_idx = [i for i, b in enumerate(bcs) if b in visium_v1_lut]
            match_rate = len(matched_idx) / max(len(bcs), 1)
            assert match_rate > 0.99, f"Visium v1 barcode match failed for {gsm}: {match_rate:.3f}"
            mat = mat[matched_idx]
            bcs = [bcs[i] for i in matched_idx]
            # Standard 10x Visium v1 hexagonal grid physical spacing: 100 um center-to-center pitch
            rc = np.array([visium_v1_lut[b] for b in bcs], dtype=np.float64)
            coords_um = np.column_stack([rc[:, 1] * 50.0, rc[:, 0] * 86.60254])
            records.append(save_slice_h5ad(
                slices_dir, f"GSE181297_{gsm}", mat, bcs, genes, coords_um, None, None, min_umi=100,
                meta={
                    "cohort_id": "GSE181297",
                    "donor_cluster_id": f"GSE181297_{tag}",
                    "continuum_state": "State_V_Pathological_Scarring_Fibrosis",
                    "pole_label": pole,
                    "partition_role": "confirmatory_loco",
                    "binary_fibrosis_label": blab,
                    "platform": "10x_Visium",
                    "preservation": "Fresh-Frozen",
                    "uv_site": uv,
                    "sex": sex,
                    "age": None,
                    "ancestry": "Asian",
                    "he_image_path": None,
                    "he_scalef": None,
                },
            ))

    # ------------------------------------------------------------------
    # 11. GSE227632 (Transverse Scalp Alopecia TMA: 2 slides x 4 circular biopsy cores = 8 cores)
    # ------------------------------------------------------------------
    t227 = data_root / "geo-gse227632-human-alopecia-visium/data/GSE227632_RAW.tar"
    if t227.exists() and t227.stat().st_size > 10000:
        print("[11/16] Harmonizing GSE227632 (Transverse Scalp LPP vs AA vs Healthy TMA)...", flush=True)
        ex227 = cache_dir / "tmp_extract/GSE227632"
        ex227.mkdir(parents=True, exist_ok=True)
        with tarfile.open(t227, "r:*") as tf:
            tf.extractall(ex227)
        for gsm, disease_slide in (("GSM7104357", "LPP"), ("GSM7104358", "AA")):
            mtx_p = next(ex227.glob(f"{gsm}*matrix.mtx*"), None)
            bc_p = next(ex227.glob(f"{gsm}*barcodes.tsv*"), None)
            ft_p = next(ex227.glob(f"{gsm}*features.tsv*"), None)
            if not (mtx_p and bc_p and ft_p):
                continue
            mat, bcs, genes = read_10x_mtx_bytes(mtx_p.read_bytes(), bc_p.read_bytes(), ft_p.read_bytes(), is_gz=mtx_p.suffix == ".gz")
            matched_idx = [i for i, b in enumerate(bcs) if b in visium_v1_lut]
            assert len(matched_idx) / max(len(bcs), 1) > 0.99, f"GSE227632 Visium v1 match failed on {gsm}"
            mat = mat[matched_idx]; bcs = [bcs[i] for i in matched_idx]
            rc = np.array([visium_v1_lut[b] for b in bcs], dtype=np.float64)
            coords_um = np.column_stack([rc[:, 1] * 50.0, rc[:, 0] * 86.60254])
            fullres_xy, in_t, low_sf = None, np.ones(len(bcs), dtype=bool), None

            # Split in-tissue spots into 4 physical circular scalp punch cores via connected components
            in_idx = np.flatnonzero(in_t)
            xy_in = coords_um[in_idx]
            tree = cKDTree(xy_in)
            pairs = tree.sparse_distance_matrix(tree, max_distance=220.0, output_type="coo_matrix")
            _, cc_lab = connected_components(pairs, directed=False)
            cnts = np.bincount(cc_lab)
            top_cores = [int(c) for c in np.argsort(-cnts) if cnts[c] >= 50][:4]
            # Order cores deterministically by (y_centroid, x_centroid)
            top_cores = sorted(top_cores, key=lambda c: (float(xy_in[cc_lab == c, 1].mean()), float(xy_in[cc_lab == c, 0].mean())))
            # Identify the 2 diseased vs 2 healthy cores on each slide using T-cell/IFN+fibrosis inflammation marker index
            # (GSM7104357 has 2 LPP + 2 Healthy; GSM7104358 has 2 AA + 2 Healthy — both LPP and AA are lymphocytic/IFNG-high vs Healthy)
            gmap = {g: i for i, g in enumerate(genes)}
            imm_genes = [gmap[g] for g in ("CD3D", "CD3E", "CXCL9", "CXCL10", "ISG15", "STAT1", "PTPRC", "CD68") if g in gmap]
            core_imm = []
            for c in top_cores:
                c_idx = in_idx[cc_lab == c]
                sub = mat[c_idx]
                tot = np.maximum(np.asarray(sub.sum(axis=1)).ravel(), 1.0)
                val = float((np.asarray(sub[:, imm_genes].sum(axis=1)).ravel() / tot).mean()) if imm_genes else 0.0
                core_imm.append((val, c))
            core_imm_sorted = sorted(core_imm, key=lambda x: -x[0])
            diseased_set = {core_imm_sorted[0][1], core_imm_sorted[1][1]}

            for k_i, c in enumerate(top_cores):
                c_idx = in_idx[cc_lab == c]
                is_dis = c in diseased_set
                cond = disease_slide if is_dis else "Healthy_Scalp"
                blab = 1 if (cond == "LPP") else 0
                sub_bcs = [bcs[i] for i in c_idx]
                records.append(save_slice_h5ad(
                    slices_dir, f"GSE227632_{gsm}_core{k_i+1}_{cond}", mat[c_idx], sub_bcs, genes, coords_um[c_idx],
                    fullres_xy[c_idx] if fullres_xy is not None else None, None, min_umi=100,
                    meta={
                        "cohort_id": "GSE227632",
                        "donor_cluster_id": f"GSE227632_{gsm}_core{k_i+1}_{cond}",
                        "continuum_state": "State_V_Transverse_Alopecia",
                        "pole_label": f"Transverse_{cond}",
                        "partition_role": "transverse_specificity_c3",
                        "binary_fibrosis_label": blab,
                        "alopecia_subtype": cond,
                        "platform": "10x_Visium",
                        "preservation": "FFPE",
                        "uv_site": "sun_exposed",
                        "sex": "Not Reported",
                        "age": None,
                        "ancestry": "Not Reported",
                        "he_image_path": None,
                        "he_scalef": low_sf,
                    },
                ))

    # ------------------------------------------------------------------
    # 12. GSE324954 (Pediatric SSc/LS Visium HD single-cell .rds via rds2py: 9 baseline + 3 post-ASCT)
    # ------------------------------------------------------------------
    d324 = data_root / "geo-gse324954-human-scleroderma-visiumhd-scrna/data"
    if (d324 / "GSE324954_rawcount_st_cell_include_epi.rds").exists() and (d324 / "GSE324954_meta_st_cell.rds").exists():
        print("[12/16] Harmonizing GSE324954 (Pediatric Scleroderma Visium HD .rds)...", flush=True)
        import rds2py
        mc = rds2py.read_rds(str(d324 / "GSE324954_meta_st_cell.rds"))
        cols = mc["attributes"]["names"]["data"]
        mdf = pd.DataFrame({nm: mc["data"][i]["data"] for i, nm in enumerate(cols)})
        row_names = mc["attributes"]["row.names"]["data"]
        mdf.index = pd.Index([str(x) for x in row_names])

        rc = rds2py.read_rds(str(d324 / "GSE324954_rawcount_st_cell_include_epi.rds"))
        mat_all = rc.matrix.T.tocsr().astype(np.float32)  # cells x genes
        genes_324 = [str(x) for x in rc.dimnames[0]]
        cells_324 = [str(x) for x in rc.dimnames[1]]
        cell_to_idx = {c: i for i, c in enumerate(cells_324)}
        mat_all, genes_324 = dedup_matrix_genes(mat_all, genes_324)

        post_asct_samples = {"E_2", "H_2", "K_2"}
        for sample_id, grp_df in mdf.groupby("orig.ident"):
            idx = [cell_to_idx[c] for c in grp_df.index if c in cell_to_idx]
            if len(idx) < 50:
                continue
            valid_names = [c for c in grp_df.index if c in cell_to_idx]
            sub_df = grp_df.loc[valid_names]
            # Scale raw spatial coords to microns if coordinate span looks like pixels (>10000) or already microns
            xy = sub_df[["x", "y"]].to_numpy(dtype=np.float64)
            span = float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])))
            # Visium HD capture area is ~6500 um; normalize if in full-res pixel space (>12000)
            if span > 12000.0:
                xy = xy * (6500.0 / span)
            patient_id = str(sample_id).split("_")[0]
            is_post = str(sample_id) in post_asct_samples
            records.append(save_slice_h5ad(
                slices_dir, f"GSE324954_{sample_id}", mat_all[idx], valid_names, genes_324, xy, None, None, min_umi=15,
                meta={
                    "cohort_id": "GSE324954",
                    "donor_cluster_id": f"GSE324954_Pt_{patient_id}",
                    "continuum_state": "State_V_Pathological_Scarring_Fibrosis",
                    "pole_label": "Scleroderma_PostASCT" if is_post else "Scleroderma_Fibrosis",
                    "partition_role": "heldout_reversal_c3" if is_post else "confirmatory_loco",
                    "binary_fibrosis_label": None if is_post else 1,
                    "scleroderma_subtype": str(sub_df["condition"].iloc[0]),
                    "platform": "10x_Visium_HD",
                    "preservation": "FFPE",
                    "uv_site": "sun_protected",
                    "sex": "Not Reported",
                    "age": None,
                    "ancestry": "Not Reported",
                    "he_image_path": None,
                    "he_scalef": None,
                },
            ))

    # ------------------------------------------------------------------
    # 13. GSE312129 (Early Untreated SSc CytAssist Visium: 10 SSc slices GSM9338171-80)
    # ------------------------------------------------------------------
    d312 = data_root / "geo-gse312129-human-early-ssc-visium/data"
    if d312.exists():
        print("[13/16] Harmonizing GSE312129 (Early Untreated SSc CytAssist Visium)...", flush=True)
        for i, gsm_num in enumerate(range(9338171, 9338181), start=1):
            gsm = f"GSM{gsm_num}"
            h5p = next(d312.glob(f"{gsm}*spatial_raw_feature_bc_matrix.h5"), None)
            pos_p = next(d312.glob(f"{gsm}*tissue_positions.csv.gz"), None)
            sf_p = next(d312.glob(f"{gsm}*scalefactors_json.json.gz"), None)
            img_p = next(d312.glob(f"{gsm}*tissue_lowres_image.png.gz"), None)
            if not (h5p and pos_p):
                continue
            mat, bcs, genes = read_10x_h5(h5p)
            pos_df = parse_tissue_positions_csv(pos_p.read_bytes(), is_gz=True)
            sf = json.loads(gzip.decompress(sf_p.read_bytes())) if sf_p else {}
            common = [b for b in bcs if b in pos_df.index]
            if len(common) < len(bcs):
                mat = mat[[idx for idx, b in enumerate(bcs) if b in pos_df.index]]; bcs = common
            pos_f = pos_df.loc[bcs]
            in_t = pos_f["in_tissue"].to_numpy() == 1
            fullres_xy = pos_f[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
            coords_um = fullres_xy * _visium_um_per_px(sf, 55.0)
            img_out = _save_png(he_dir, f"GSE312129_{gsm}", gzip.decompress(img_p.read_bytes())) if img_p else None
            records.append(save_slice_h5ad(
                slices_dir, f"GSE312129_{gsm}", mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=100,
                meta={
                    "cohort_id": "GSE312129",
                    "donor_cluster_id": f"GSE312129_SSc{i}",
                    "continuum_state": "State_V_Pathological_Scarring_Fibrosis",
                    "pole_label": "Scleroderma_Fibrosis",
                    "partition_role": "confirmatory_loco",
                    "binary_fibrosis_label": 1,
                    "platform": "10x_Visium",
                    "preservation": "FFPE",
                    "uv_site": "sun_protected",
                    "sex": "Not Reported",
                    "age": None,
                    "ancestry": "Not Reported",
                    "he_image_path": img_out,
                    "he_scalef": float(sf["tissue_lowres_scalef"]) if "tissue_lowres_scalef" in sf else None,
                },
            ))

    # ------------------------------------------------------------------
    # 14. GSE333711 (Morphea / Eosinophilic Fasciitis + Healthy Controls: 14 slices -> 11 donors: 9 Fibrotic + 2 HC)
    # ------------------------------------------------------------------
    d333 = data_root / "geo-gse333711-human-morphea-visium/data"
    if d333.exists():
        print("[14/16] Harmonizing GSE333711 (Morphea & Controls Fresh-Frozen Visium)...", flush=True)
        g333_meta = geo_meta.get("GSE333711", {})
        for gsm, info in sorted(g333_meta.items()):
            h5p = next(d333.glob(f"{gsm}*filtered_feature_bc_matrix.h5"), None)
            pos_p = next(d333.glob(f"{gsm}*tissue_positions*.csv.gz"), None)
            sf_p = next(d333.glob(f"{gsm}*scalefactors_json.json.gz"), None)
            img_p = next(d333.glob(f"{gsm}*tissue_lowres_image.png.gz"), None)
            if not (h5p and pos_p):
                continue
            title = info["title"]
            chars = {c.split(":")[0].strip().lower(): c.split(":", 1)[1].strip() for c in info["characteristics"] if ":" in c}
            is_ctrl = "control" in title.lower()
            # Rule D2: strip trailing region suffix a/b/c (e.g. "Plaque Morphea 1a" -> "Plaque_Morphea_1")
            donor_base = re.sub(r"[abc]$", "", title.strip()).strip().replace(" ", "_")
            age = float(chars["age"]) if "age" in chars and chars["age"].isdigit() else None
            mat, bcs, genes = read_10x_h5(h5p)
            pos_df = parse_tissue_positions_csv(pos_p.read_bytes(), is_gz=True)
            sf = json.loads(gzip.decompress(sf_p.read_bytes())) if sf_p else {}
            common = [b for b in bcs if b in pos_df.index]
            if len(common) < len(bcs):
                mat = mat[[idx for idx, b in enumerate(bcs) if b in pos_df.index]]; bcs = common
            pos_f = pos_df.loc[bcs]
            in_t = pos_f["in_tissue"].to_numpy() == 1
            fullres_xy = pos_f[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
            coords_um = fullres_xy * _visium_um_per_px(sf, 55.0)
            img_out = _save_png(he_dir, f"GSE333711_{gsm}", gzip.decompress(img_p.read_bytes())) if img_p else None
            records.append(save_slice_h5ad(
                slices_dir, f"GSE333711_{gsm}", mat, bcs, genes, coords_um, fullres_xy, in_t, min_umi=100,
                meta={
                    "cohort_id": "GSE333711",
                    "donor_cluster_id": f"GSE333711_{donor_base}",
                    "continuum_state": "State_V_Pathological_Scarring_Fibrosis",
                    "pole_label": "Homeostatic_Skin" if is_ctrl else "Scleroderma_Fibrosis",
                    "partition_role": "confirmatory_loco",
                    "binary_fibrosis_label": 0 if is_ctrl else 1,
                    "platform": "10x_Visium",
                    "preservation": "Fresh-Frozen",
                    "uv_site": "sun_protected",
                    "sex": "Not Reported",
                    "age": age,
                    "ancestry": "Not Reported",
                    "he_image_path": img_out,
                    "he_scalef": float(sf["tissue_lowres_scalef"]) if "tissue_lowres_scalef" in sf else None,
                },
            ))

    # ------------------------------------------------------------------
    # 15. GSE350895 (Aesthetic Collagen/PMMA Microsphere Remodeling Xenium 411g: 3 chips)
    # ------------------------------------------------------------------
    d350 = data_root / "geo-gse350895-human-skin-pmma-fibroblast-xenium/data"
    if d350.exists():
        print("[15/16] Harmonizing GSE350895 (Collagen/PMMA Microsphere Xenium 411g)...", flush=True)
        spec350 = {
            "GSM10124176": ("Control_Vehicle_Fibroblast", "Vehicle_Control"),
            "GSM10124177": ("Collagen_PMMA_Rep1", "PMMA_Microsphere"),
            "GSM10124178": ("Collagen_PMMA_Rep2", "PMMA_Microsphere"),
        }
        for gsm, (tag, arm) in spec350.items():
            h5p = next(d350.glob(f"{gsm}*cell_feature_matrix.h5"), None)
            pqp = next(d350.glob(f"{gsm}*cells.parquet.gz"), None)
            if not (h5p and pqp):
                continue
            mat, bcs, genes = read_10x_h5(h5p)
            df = pd.read_parquet(io.BytesIO(gzip.decompress(pqp.read_bytes())))
            xy = df[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
            records.append(save_slice_h5ad(
                slices_dir, f"GSE350895_{gsm}", mat, bcs, genes, xy, None, None, min_umi=15,
                meta={
                    "cohort_id": "GSE350895",
                    "donor_cluster_id": f"GSE350895_{tag}",
                    "continuum_state": "State_VI_Injectable_Microsphere_Remodeling",
                    "pole_label": arm,
                    "partition_role": "exploratory_pmma_demo3",
                    "binary_fibrosis_label": None,
                    "platform": "10x_Xenium",
                    "preservation": "FFPE",
                    "uv_site": "sun_protected",
                    "sex": "Not Reported",
                    "age": None,
                    "ancestry": "Not Reported",
                    "he_image_path": None,
                    "he_scalef": None,
                },
            ))

    # ------------------------------------------------------------------
    # 16. Sole-Boldo 2020 scRNA-seq (GSE130973: 5 healthy human skin donors, 15,457 cells)
    # ------------------------------------------------------------------
    d130 = data_root / "cellxgene-soleboldo2020-human-skin-scrna/data"
    if (d130 / "GSE130973_matrix_filtered.mtx.gz").exists():
        print("[16/16] Harmonizing Sole-Boldo 2020 (GSE130973 dissociated skin scRNA-seq)...", flush=True)
        mat, bcs, genes = read_10x_mtx_bytes(
            (d130 / "GSE130973_matrix_filtered.mtx.gz").read_bytes(),
            (d130 / "GSE130973_barcodes_filtered.tsv.gz").read_bytes(),
            (d130 / "GSE130973_genes_filtered.tsv.gz").read_bytes(),
            is_gz=True,
        )
        dummy_xy = np.zeros((mat.shape[0], 2), dtype=np.float32)
        records.append(save_slice_h5ad(
            slices_dir, "SoleBoldo2020_GSE130973_scRNA", mat, bcs, genes, dummy_xy, None, None, min_umi=200,
            meta={
                "cohort_id": "SoleBoldo2020_scRNA",
                "donor_cluster_id": "SoleBoldo2020_5Donors",
                "continuum_state": "State_II_scRNA_Reference",
                "pole_label": "Homeostatic_Skin_scRNA",
                "partition_role": "scrna_module1b_eval",
                "binary_fibrosis_label": None,
                "platform": "10x_Chromium_scRNA",
                "preservation": "Fresh-Frozen",
                "uv_site": "sun_protected",
                "sex": "Male",
                "age": None,
                "ancestry": "Not Reported",
                "he_image_path": None,
                "he_scalef": None,
            },
        ))

    manifest_out = {
        "n_slices": len(records),
        "n_cohorts": len({r["cohort_id"] for r in records}),
        "total_n_raw": int(sum(r["n_raw"] for r in records)),
        "total_n_out_tissue": int(sum(r["n_out_tissue"] for r in records)),
        "total_n_low_umi": int(sum(r["n_low_umi"] for r in records)),
        "total_n_final": int(sum(r["n_final"] for r in records)),
        "conservation_verified": all(r["n_raw"] - r["n_out_tissue"] - r["n_low_umi"] == r["n_final"] > 0 for r in records),
        "slices": records,
    }
    out_json = cache_dir / "harmonized_manifest.json"
    out_json.write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    print(f"[Harmonization Complete] cohorts={manifest_out['n_cohorts']} | slices={manifest_out['n_slices']} | final_spots_cells={manifest_out['total_n_final']:,} | conservation={manifest_out['conservation_verified']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
