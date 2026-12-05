# free signals: https://194-242-56-10.sslip.io/m/gh
"""Offline unit tests for quantnuc-inverse MedGemma 2 PET/CT pre-screener, confounder extractor, and MCP host."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quantnuc_inverse.medgemma_adapter import (
    OllamaMedGemmaClient,
    extract_longitudinal_confounders_with_medgemma,
    prescreen_petct_slice_with_medgemma,
    run_medgemma_mcp_session,
)


def test_petct_visual_prescreen_routes_necrotic_vs_solid_and_ct_ac(tmp_path: Path) -> None:
    dummy_png = tmp_path / "petct.png"
    dummy_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    def fake_necrotic_misaligned(_m: Any, _t: Any) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "suspected_ct_ac_misalignment": True,
                        "misalignment_region": "right_lung_liver_dome",
                        "lesion_morphology": "NECROTIC_CORE",
                        "rationale": "Curvilinear PET halo projects into lung dome; ring-enhancing necrotic lesion.",
                    }
                )
            }
        }

    res = prescreen_petct_slice_with_medgemma(
        dummy_png, client=OllamaMedGemmaClient(chat_fn=fake_necrotic_misaligned)
    )
    assert res.suspected_ct_ac_misalignment is True
    assert res.trigger_ct_ac_audit is True
    assert res.lesion_morphology == "NECROTIC_CORE"
    assert res.recommended_pvc_method == "MULLER_GARTNER"


def test_longitudinal_confounder_extractor_converts_mmol_and_flags_percist() -> None:
    note = (
        "Pre-scan fingerstick glucose 12.8 mmol/L after patient drank juice 2h prior. "
        "FDG injected at 09:00, scanned at 10:35 (95 min uptake vs 60 min baseline). "
        "Received pegfilgrastim 4 days ago; scanned on new SiPM PET/CT."
    )

    def fake_conf(_m: Any, _t: Any) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "blood_glucose_mg_dl": 12.8,  # tests defensive mmol/L -> mg/dL guard!
                        "uptake_time_min": 95.0,
                        "baseline_uptake_time_min": 60.0,
                        "fasting_compliant": False,
                        "recent_gcsf_or_steroid": True,
                        "scanner_or_recon_changed": True,
                    }
                )
            }
        }

    rep = extract_longitudinal_confounders_with_medgemma(
        note, client=OllamaMedGemmaClient(chat_fn=fake_conf)
    )
    assert rep.blood_glucose_mg_dl is not None and rep.blood_glucose_mg_dl > 220.0
    assert rep.percist_valid is False
    joined = " ".join(rep.confounder_flags)
    assert "HYPERGLYCEMIA" in joined
    assert "UPTAKE_TIME_OUT_OF_WINDOW" in joined
    assert "LONGITUDINAL_UPTAKE_TIME_DRIFT" in joined
    assert "GCSF" in joined
    assert "CROSS_SCANNER" in joined


def test_medgemma_mcp_session_dispatches_ct_ac_tool() -> None:
    calls = {"n": 0}

    def fake_mcp(_m: Any, tools: Any) -> dict[str, Any]:
        assert tools and len(tools) == 11
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "quantnuc_audit_ct_ac_mismatch",
                                "arguments": {"breathing_shift_mm": 30.0},
                            }
                        }
                    ],
                }
            }
        return {"message": {"role": "assistant", "content": "Exact CT-AC bias reported."}}

    trace = run_medgemma_mcp_session(
        "Compute CT-AC bias for a 3 cm lung-liver respiratory shift.",
        client=OllamaMedGemmaClient(chat_fn=fake_mcp),
    )
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0]["tool"] == "quantnuc_audit_ct_ac_mismatch"
    assert trace.tool_calls[0]["is_error"] is False
