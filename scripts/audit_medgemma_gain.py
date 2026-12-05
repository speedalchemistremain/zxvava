"""Live A/B quantitative gain audit for quantnuc-inverse: Baseline vs MedGemma 2 Vision + EHR + MCP.

Evaluates 3 clinical seams impossible for the physics-only baseline:
  1. 4 coronal/axial fused PET/CT PNG slices (respiratory dome banana artifact, solid sub-cm lesion,
     necrotic ring-enhancing lesion, normal baseline) -> CT-AC audit trigger & PVC solver routing.
  2. 6 longitudinal nuclear-medicine EHR notes (mmol/L hyperglycemia, uptake-time drift, G-CSF flare,
     cross-scanner switch + 2 clean PERCIST controls).
  3. Live 11-tool native MCP invocation (`quantnuc_audit_ct_ac_mismatch`).
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quantnuc_inverse.medgemma_adapter import (
    OllamaMedGemmaClient,
    extract_longitudinal_confounders_with_medgemma,
    prescreen_petct_slice_with_medgemma,
    run_medgemma_mcp_session,
)

ROOT = Path(__file__).resolve().parents[1]


def _render_petct_slice(kind: str, out_path: Path) -> None:
    """Render a clinical 3-panel (CT | PET | Fused PET/CT) coronal slice for visual QA pre-screening."""
    yy, xx = np.mgrid[-64:64, -64:64]
    ct = np.full((128, 128), -900.0)
    body = (xx / 54.0) ** 2 + (yy / 52.0) ** 2 <= 1.0
    ct[body] = 45.0
    # Upper half = dark lung fields (-780 HU); lower half = liver (+65 HU) with curved dome
    dome_y = 2.0 + 0.008 * (xx**2)
    lung_mask = body & (yy < dome_y)
    ct[lung_mask] = -780.0

    pet = np.zeros((128, 128))
    liver_mask = body & (yy >= dome_y) & (xx < 26)
    if kind == "dome_misalignment":
        # Classic respiratory CT-AC banana artifact: PET liver dome shifted 18 px UP into dark CT lung!
        shifted_dome = dome_y - 18.0
        pet_liver = body & (yy >= shifted_dome) & (xx < 26)
        pet[pet_liver] = 0.40
        banana = body & (yy >= shifted_dome) & (yy < dome_y) & (xx < 24)
        pet[banana] = 0.98
    else:
        pet[liver_mask] = 0.35

    if kind == "solid_subcm":
        # Distinct bright solid focal round lesion in upper right lung (no cold center)
        r2 = (xx + 22) ** 2 + (yy + 24) ** 2
        ct[r2 <= 6.5**2] = 30.0
        pet += 1.0 * np.exp(-r2 / (2 * 5.0**2))
    elif kind == "necrotic_core":
        # Distinct ring-enhancing lesion with bright PET rim and dark photopenic necrotic hole in center
        r = np.hypot(xx - 18, yy + 22)
        ct[r <= 14.0] = 35.0
        ct[r <= 7.0] = -20.0
        ring = np.exp(-((r - 12.0) ** 2) / (2 * 2.8**2))
        pet += 1.0 * ring
        pet[r < 7.0] = 0.02

    pet = np.clip(pet, 0.0, 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), dpi=140)
    axes[0].imshow(ct, cmap="gray", vmin=-900, vmax=200, origin="upper")
    axes[0].set_title("1. CT Only\n(Black=Lung, Gray=Liver Dome)", fontsize=8.5)
    axes[0].axis("off")

    axes[1].imshow(pet, cmap="hot", vmin=0.0, vmax=1.0, origin="upper")
    axes[1].set_title("2. FDG PET Only\n(Hot=High Uptake, Black=Cold)", fontsize=8.5)
    axes[1].axis("off")

    axes[2].imshow(ct, cmap="gray", vmin=-900, vmax=200, origin="upper")
    axes[2].imshow(pet, cmap="hot", vmin=0.0, vmax=1.0, alpha=np.where(pet > 0.08, 0.78, 0.0), origin="upper")
    axes[2].set_title("3. Fused PET/CT\n(Compare PET vs CT Dome & Lung)", fontsize=8.5)
    axes[2].axis("off")

    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma2")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--out", default="results/medgemma_gain_audit.json")
    args = ap.parse_args()

    client = OllamaMedGemmaClient(model=args.model, base_url=args.base_url)
    t0 = time.perf_counter()

    # Part 1: 4 Multimodal PET/CT visual QA cases
    vision_cases = [
        {
            "id": "banana_artifact_ct_ac_misalignment",
            "kind": "dome_misalignment",
            "context": "Coronal fused lung-liver dome PET/CT during free breathing.",
            "expect_misaligned": True,
            "expect_morph": "NORMAL_NO_LESION",
        },
        {
            "id": "solid_subcm_lung_nodule",
            "kind": "solid_subcm",
            "context": "Breath-hold aligned PET/CT evaluating a small focal pulmonary nodule.",
            "expect_misaligned": False,
            "expect_morph": "SOLID_SUBCM",
        },
        {
            "id": "necrotic_ring_lesion",
            "kind": "necrotic_core",
            "context": "Breath-hold aligned PET/CT evaluating a large lung mass with central hypometabolism.",
            "expect_misaligned": False,
            "expect_morph": "NECROTIC_CORE",
        },
        {
            "id": "normal_aligned_baseline",
            "kind": "normal",
            "context": "Routine aligned baseline PET/CT without focal pulmonary lesion.",
            "expect_misaligned": False,
            "expect_morph": "NORMAL_NO_LESION",
        },
    ]
    vision_misalign_ok = 0
    vision_morph_ok = 0
    vision_logs = []
    with tempfile.TemporaryDirectory() as td:
        for vc in vision_cases:
            p = Path(td) / f"{vc['id']}.png"
            _render_petct_slice(vc["kind"], p)
            res = prescreen_petct_slice_with_medgemma(p, clinical_context=vc["context"], client=client)
            m_ok = res.suspected_ct_ac_misalignment == vc["expect_misaligned"]
            l_ok = res.lesion_morphology == vc["expect_morph"]
            vision_misalign_ok += int(m_ok)
            vision_morph_ok += int(l_ok)
            vision_logs.append(
                {
                    "id": vc["id"],
                    "expected_misaligned": vc["expect_misaligned"],
                    "pred_misaligned": res.suspected_ct_ac_misalignment,
                    "expected_morph": vc["expect_morph"],
                    "pred_morph": res.lesion_morphology,
                    "pvc_routed": res.recommended_pvc_method,
                    "misalign_ok": m_ok,
                    "morph_ok": l_ok,
                }
            )

    # Part 2: 6 EHR longitudinal ΔSUV confounder notes (4 confounded + 2 clean PERCIST controls)
    ehr_cases = [
        {
            "id": "conf_mmol_hyperglycemia_nonfasting",
            "expect_valid": False,
            "expect_flag_substr": "HYPERGLYCEMIA",
            "note": "Follow-up FDG PET/CT: pre-injection glucose 13.2 mmol/L after breakfast 2h ago; uptake time 62 min (baseline 60 min). Same scanner.",
        },
        {
            "id": "conf_uptake_time_drift",
            "expect_valid": False,
            "expect_flag_substr": "UPTAKE_TIME",
            "note": "Patient fasted 8 hours, blood glucose 98 mg/dL. Scanner delay caused FDG uptake time of 98 minutes compared to 58 minutes on baseline PET/CT.",
        },
        {
            "id": "conf_gcsf_marrow_flare",
            "expect_valid": False,
            "expect_flag_substr": "GCSF",
            "note": "Fasting 6h, glucose 104 mg/dL, uptake time 61 min (baseline 60 min). Patient received pegfilgrastim (Neulasta) 5 days prior to PET/CT causing diffuse marrow uptake.",
        },
        {
            "id": "conf_scanner_switch",
            "expect_valid": False,
            "expect_flag_substr": "CROSS_SCANNER",
            "note": "Fasted 6h, blood glucose 5.1 mmol/L, uptake time 60 min (baseline 62 min). Baseline was on legacy PMT PET/CT; follow-up acquired on new digital SiPM PSF+TOF scanner.",
        },
        {
            "id": "clean_percist_control_mgdl",
            "expect_valid": True,
            "expect_flag_substr": None,
            "note": "Restaging FDG PET/CT on same scanner and reconstruction protocol. Fasted 6 hours, blood glucose 94 mg/dL, uptake time 62 min (baseline 60 min). No G-CSF or steroids.",
        },
        {
            "id": "clean_percist_control_mmol",
            "expect_valid": True,
            "expect_flag_substr": None,
            "note": "Follow-up FDG PET/CT acquired on identical scanner. Confirmed 7-hour fast, pre-scan glucose 5.4 mmol/L, uptake time 64 min (baseline 61 min), no marrow growth factors.",
        },
    ]
    ehr_exact = 0
    ehr_flag_hit = 0
    ehr_pos = sum(1 for c in ehr_cases if not c["expect_valid"])
    ehr_logs = []
    for ec in ehr_cases:
        rep = extract_longitudinal_confounders_with_medgemma(ec["note"], client=client)
        ok = rep.percist_valid == ec["expect_valid"]
        ehr_exact += int(ok)
        f_ok = True
        if ec["expect_flag_substr"]:
            f_ok = any(ec["expect_flag_substr"] in f for f in rep.confounder_flags)
            ehr_flag_hit += int(f_ok)
        ehr_logs.append(
            {
                "id": ec["id"],
                "expect_valid": ec["expect_valid"],
                "pred_valid": rep.percist_valid,
                "glucose_mg_dl": rep.blood_glucose_mg_dl,
                "uptake_min": rep.uptake_time_min,
                "flags": rep.confounder_flags,
                "exact_ok": ok,
                "flag_ok": f_ok,
            }
        )

    # Part 3: Live 11-tool native MCP call
    mcp_trace = run_medgemma_mcp_session(
        "Use the quantnuc-inverse tool to audit the exact 511 keV CT-AC attenuation bias for a 3.0 cm respiratory lung-liver dome mismatch.",
        client=client,
    )

    payload = {
        "model": args.model,
        "summary": {
            "baseline_vision_and_ehr_capability": "0% (physics-only, no vision/EHR)",
            "vision_ct_ac_misalignment_accuracy": f"{vision_misalign_ok}/{len(vision_cases)}",
            "vision_pvc_morphology_routing_accuracy": f"{vision_morph_ok}/{len(vision_cases)}",
            "ehr_percist_validity_accuracy": f"{ehr_exact}/{len(ehr_cases)}",
            "ehr_confounder_flag_recall": f"{ehr_flag_hit}/{ehr_pos}",
            "mcp_live_tool_calls": len(mcp_trace.tool_calls),
            "mcp_tool_names": [tc["tool"] for tc in mcp_trace.tool_calls],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "vision_cases": vision_logs,
        "ehr_cases": ehr_logs,
        "mcp_final_answer": mcp_trace.final_answer[:600],
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
