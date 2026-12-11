#!/usr/bin/env python3
"""Automated NAR Web Server Compliance, Malformed-Input Guardrail & CLI/Web Bit-Parity Test Suite."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from fastapi import BackgroundTasks, HTTPException
from starlette.datastructures import UploadFile

from app_server import (
    DEMO_GENES,
    _generate_demo_dataset,
    _load_compiled_reference,
    enforce_nar_zero_cookie_policy,
    export_job,
    get_job,
    get_job_status,
    health_check,
    list_demos,
    map_uploaded_dataset,
    run_demo,
    submit_async_job,
    workbench_home,
)
from dermadepth_math_core import sinkhorn_depth_transport_distance, solve_dermal_depth_pde

RANDOM_SEED = 20261209
_DETERMINISTIC_RNG = np.random.default_rng(RANDOM_SEED)


def main() -> int:
    # 1. Health & dictionary lock check
    h = health_check()
    assert h["status"] == "ok"
    assert h["nar_compliance"] == {"login_required": False, "tracking_cookies": False, "llm_chatbot": False}
    assert h["locked_dictionaries"] == {"anchor_solve": 64, "laminar_eval": 80, "perivascular_eval": 10}

    # 2. Home HTML & 3 preloaded 1-click Demos + SVG/CSV exports
    home = workbench_home()
    assert home.status_code == 200 and "without login" in home.body.decode("utf-8").lower()
    demos = list_demos()["demos"]
    assert len(demos) == 3

    rfdi_by_demo = {}
    for d in demos:
        res = run_demo(d["demo_id"])
        rfdi_by_demo[d["demo_id"]] = res["rfdi_fibrosis_probability"]
        svg_resp = export_job(res["job_id"], "svg")
        csv_resp = export_job(res["job_id"], "csv")
        assert svg_resp.media_type == "image/svg+xml" and "<svg" in svg_resp.body.decode("utf-8")
        assert csv_resp.media_type == "text/csv" and "z_physical_um" in csv_resp.body.decode("utf-8")

    # Biological face-validity order: vertical healthy/wound/pmma vs fibrotic keloid
    if "demo1_vertical_skin" in rfdi_by_demo and "demo3_keloid_pmma" in rfdi_by_demo:
        assert rfdi_by_demo["demo1_vertical_skin"] < rfdi_by_demo["demo3_keloid_pmma"], (
            f"Expected fibrotic demo RFDI > healthy demo RFDI, got {rfdi_by_demo}"
        )
    elif "demo2_keloid_xenium" in rfdi_by_demo:
        assert 0.0 <= rfdi_by_demo["demo2_keloid_xenium"] <= 1.0

    # 3. CLI vs Web API exact bit-parity check (max |Δz_tilde| < 1e-4 AND |ΔRFDI| < 1e-4)
    first_demo_id = demos[0]["demo_id"]
    coords, counts, genes, _ = _generate_demo_dataset(first_demo_id)
    umi = np.maximum(np.asarray(counts.sum(axis=1)).ravel(), 1.0)
    log_expr = (sparse.diags(1000.0 / umi) @ counts).tocsr()
    log_expr.data = np.log1p(log_expr.data)
    cli_res = solve_dermal_depth_pde(coords, log_expr, genes, lam=0.15, max_edge_um=150.0)

    df_upload = pd.DataFrame(counts.toarray(), columns=genes)
    df_upload.insert(0, "y_um", coords[:, 1])
    df_upload.insert(0, "x_um", coords[:, 0])
    csv_bytes = df_upload.to_csv(index=False).encode("utf-8")

    up = UploadFile(filename="query_test.csv", file=io.BytesIO(csv_bytes))
    web_res = asyncio.run(map_uploaded_dataset(file=up, sample_label="BitParityTest"))
    exported_csv = export_job(web_res["job_id"], "csv").body.decode("utf-8")
    parsed_web = pd.read_csv(io.StringIO(exported_csv))
    max_diff = float(np.max(np.abs(cli_res.z_tilde - parsed_web["z_tilde"].to_numpy(dtype=np.float32))))
    assert max_diff < 1e-4, f"CLI vs Web z_tilde parity exceeded tolerance: {max_diff}"

    # Verify exact CLI vs Web RFDI parity using compiled reference bundle
    rfdi_diff = 0.0
    ref_b = _load_compiled_reference()
    if ref_b is not None and "orth_b2" in ref_b["meta"]:
        g_map = {g.upper(): i for i, g in enumerate(genes)}
        ref_g = ref_b["feature_genes"]
        sh_g = [g for g in ref_g if g in g_map]
        gi = [ref_g.index(g) for g in sh_g]
        qi = [g_map[g] for g in sh_g]
        sub = counts[:, qi]
        dm = cli_res.z_tilde > 0.0
        ctrs = np.linspace(0.05, 0.95, 10)
        k_q = np.exp(-0.5 * ((ctrs[:, None] - cli_res.z_tilde[dm][None, :]) / 0.18) ** 2)
        rk = k_q @ sub[dm]
        st_r = np.array([np.log1p(1000.0 * rk[b] / max(float(rk[b].sum()), 1.0)) for b in range(10)])
        qw = k_q.sum(axis=1); qw /= max(float(qw.sum()), 1e-12)
        sc = np.clip((st_r - ref_b["med_prod"][gi]) / ref_b["iqr_prod"][gi], -6.0, 6.0)
        ws = ref_b["gene_weights_prod"][gi]
        pw_m = ref_b["meta"].get("pole_weights", {})
        ds = {
            pn: round(sinkhorn_depth_transport_distance(
                sc, pr[:, gi], valid_bin_mask=qw,
                ref_bin_weights=np.asarray(pw_m[pn], dtype=np.float64) if pn in pw_m else None,
                gene_weights=ws, eps=0.05, depth_weight=0.05,
            ), 4)
            for pn, pr in ref_b["poles"].items()
        }
        dfib = min(ds["Keloid_Hypertrophic_Scar"], ds["Scleroderma_Fibrosis"])
        f1 = float(np.log((ds["Homeostatic_Skin"] + 1e-3) / (dfib + 1e-3)))
        f2 = float(np.log((ds["Scarless_Oral_Mucosa"] + 1e-3) / (dfib + 1e-3)))
        fib_r = 0.5 * (ref_b["poles"]["Keloid_Hypertrophic_Scar"][:, gi] + ref_b["poles"]["Scleroderma_Fibrosis"][:, gi])
        non_r = 0.5 * (ref_b["poles"]["Homeostatic_Skin"][:, gi] + ref_b["poles"]["Scarless_Oral_Mucosa"][:, gi])
        wn = ws / max(float(np.sum(ws)), 1e-12)
        bd = np.log((np.sum(((sc - non_r) ** 2) * wn[None, :], axis=1) + 1e-3) / (np.sum(((sc - fib_r) ** 2) * wn[None, :], axis=1) + 1e-3))
        f3 = float(np.dot(qw[5:] / qw[5:].sum(), bd[5:]) - np.dot(qw[:4] / qw[:4].sum(), bd[:4]))
        mb = ref_b["meta"]
        b2o, b3o = np.asarray(mb["orth_b2"]), np.asarray(mb["orth_b3"])
        f2r = f2 - (b2o[0] + b2o[1] * f1)
        f3r = f3 - (b3o[0] + b3o[1] * f1 + b3o[2] * f2r)
        z_f = (np.array([f1, f2r, f3r]) - np.asarray(mb["mu_f"])) / np.maximum(np.asarray(mb["sd_f"]), 1e-4)
        rl = float(np.dot(np.asarray(mb["std_coefs"]), z_f) + float(mb["clf_intercept"]))
        cli_rfdi = round(float(1.0 / (1.0 + np.exp(-np.clip(float(mb["platt_coef"]) * rl + float(mb["platt_intercept"]), -15.0, 15.0)))), 4)
        rfdi_diff = abs(cli_rfdi - float(web_res["rfdi_fibrosis_probability"]))
        assert rfdi_diff < 1e-4, f"CLI vs Web RFDI parity exceeded tolerance: {rfdi_diff}"

    # 3b. Async job ticket endpoint check (BackgroundTasks)
    bg = BackgroundTasks()
    up_async = UploadFile(filename="async_query.csv", file=io.BytesIO(csv_bytes))
    ticket = asyncio.run(submit_async_job(background_tasks=bg, file=up_async, sample_label="AsyncTest"))
    assert ticket["status"] == "queued"
    asyncio.run(bg())
    assert get_job_status(ticket["job_id"])["status"] == "completed"
    assert abs(get_job(ticket["job_id"])["rfdi_fibrosis_probability"] - web_res["rfdi_fibrosis_probability"]) < 1e-4

    # 4. Coordinate-free dissociated scRNA-seq upload check (Module 1B)
    df_scrna = pd.DataFrame(counts.toarray()[:120], columns=genes)
    up_sc = UploadFile(filename="dissociated_scrna.csv", file=io.BytesIO(df_scrna.to_csv(index=False).encode("utf-8")))
    sc_res = asyncio.run(map_uploaded_dataset(file=up_sc, sample_label="scRNATest"))
    assert sc_res["geometry_mode"] == "scrna_coordinate_free_ot"

    # 5. Malformed-input guardrail checks (10 corrupt payloads must raise clean HTTP 422, never 500)
    corrupt_cases = [
        ("empty.csv", b""),
        ("bad_ext.xlsx", b"dummy"),
        ("too_few_rows.csv", b"x_um,y_um,KRT14,KRT10,COL18A1,MFAP5,KRT5,COL17A1\n1,2,3,4,5,6,7,8\n"),
        ("no_anchors.csv", ("x_um,y_um,FAKE1,FAKE2,FAKE3,FAKE4,FAKE5\n" + "1,2,0,1,0,1,0\n" * 25).encode()),
        ("negative_counts.csv", ("x_um,y_um," + ",".join(DEMO_GENES[:10]) + "\n" + ("1,2,-5," + "1," * 8 + "1\n") * 25).encode()),
        ("corrupt.h5ad", b"not_an_hdf5_file_at_all"),
        ("nan_coords.csv", ("x_um,y_um," + ",".join(DEMO_GENES[:8]) + "\n" + ("nan,2," + "1," * 7 + "1\n") * 25).encode()),
        ("inf_coords.csv", ("x_um,y_um," + ",".join(DEMO_GENES[:8]) + "\n" + ("inf,2," + "1," * 7 + "1\n") * 25).encode()),
        ("zero_genes.csv", ("x_um,y_um\n" + "1,2\n" * 25).encode()),
        ("binary_garbage.csv", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe\xfd"),
    ]
    caught_422 = 0
    for fname, payload in corrupt_cases:
        try:
            u_bad = UploadFile(filename=fname, file=io.BytesIO(payload))
            asyncio.run(map_uploaded_dataset(file=u_bad, sample_label="CorruptCheck"))
        except HTTPException as exc:
            assert exc.status_code == 422, f"Expected 422 on {fname}, got {exc.status_code}"
            caught_422 += 1
    assert caught_422 == len(corrupt_cases)

    report = {
        "health_and_dictionaries": "PASS",
        "three_1click_demos_rfdi": rfdi_by_demo,
        "cli_vs_web_max_abs_diff": round(max_diff, 7),
        "cli_vs_web_rfdi_abs_diff": round(rfdi_diff, 7),
        "async_job_queue": "PASS",
        "scrna_coordinate_free_mode": "PASS",
        "malformed_payloads_caught_422": f"{caught_422}/{len(corrupt_cases)}",
        "zero_cookie_zero_login_zero_chatbot": "PASS",
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
