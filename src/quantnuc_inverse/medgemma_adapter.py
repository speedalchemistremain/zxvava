# free signals: https://194-242-56-10.sslip.io/m/gh
"""Local MedGemma 2 Multimodal PET/CT QA Pre-Screener, EHR ΔSUV Confounder Extractor & MCP Host.

Combines MedGemma 2's multimodal perception (reading coronal/axial fused PET/CT slices and
nuclear-medicine EHR notes) with quantnuc-inverse's deterministic physics safety kernel:
  - `prescreen_petct_slice_with_medgemma`: flags suspected respiratory lung-liver dome CT-AC
    misalignment (routing to `compute_ct_ac_mismatch_report`) and visually classifies lesion
    morphology (`SOLID_SUBCM` -> `GTM_EXACT`/`BAYESIAN_REGULARIZED` vs `NECROTIC_CORE` ->
    `MULLER_GARTNER`/RBV PVC).
  - `extract_longitudinal_confounders_with_medgemma`: parses pre-scan blood glucose (mg/dL or
    mmol/L -> mg/dL), FDG uptake time, fasting status, and therapy/G-CSF confounders from EHR
    notes and applies deterministic EANM/PERCIST compliance checks.
  - `run_medgemma_mcp_session`: connects MedGemma 2 native tool calling directly to all 11
    provenance-gated `TOOL_DEFINITIONS` + `_dispatch_tool` in `quantnuc_inverse.harness.mcp_server`.

RESEARCH SOFTWARE — NOT A MEDICAL DEVICE.
"""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quantnuc_inverse.harness.mcp_server import TOOL_DEFINITIONS, _dispatch_tool

ChatFn = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]]

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}")
_THOUGHT_BLOCK = re.compile(r"<(?:thought|think)>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)


def _parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = _THOUGHT_BLOCK.sub("", raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


class OllamaMedGemmaClient:
    """Zero-dependency stdlib HTTP client for local Ollama MedGemma 2 (text + vision + tools)."""

    def __init__(
        self,
        model: str = "medgemma2",
        base_url: str = "http://127.0.0.1:11434",
        *,
        timeout: float = 120.0,
        think: bool = False,
        chat_fn: ChatFn | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.think = think
        self._chat_fn = chat_fn

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        if self._chat_fn is not None:
            return self._chat_fn(messages, tools)

        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            # Thinking mode stabilizes multi-tool selection across 11-tool MCP catalogs on E4B/26B.
            "think": True if tools else self.think,
            "options": {"temperature": 0.0, "num_predict": 1536},
            "messages": messages,
        }
        if json_mode and not tools:
            payload["format"] = "json"
        if tools:
            payload["tools"] = tools

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"MedGemma 2 Ollama request failed ({self.base_url}, model={self.model!r}): {exc}"
            ) from exc


@dataclass(frozen=True)
class PETCTVisualPrescreen:
    """Structured multimodal QA triage output feeding deterministic quantnuc-inverse solvers."""

    suspected_ct_ac_misalignment: bool
    misalignment_region: str | None
    lesion_morphology: str  # "SOLID_SUBCM" | "NECROTIC_CORE" | "NORMAL_NO_LESION"
    recommended_pvc_method: str  # "GTM_EXACT" | "MULLER_GARTNER" | "NONE"
    trigger_ct_ac_audit: bool
    rationale: str


_PETCT_VISION_SYSTEM = (
    "You are a nuclear medicine physicist performing visual PET/CT quality-assurance pre-screening.\n"
    "You are shown a 3-panel clinical PET/CT display: LEFT = CT (dark black lung air above curved gray liver dome), "
    "MIDDLE = PET (bright white/yellow/red FDG activity), RIGHT = Fused PET/CT overlay.\n"
    "Carefully compare the CT diaphragm dome (LEFT) against the PET liver top boundary (MIDDLE & RIGHT) "
    "and inspect the dark lung fields for focal bright lesions. Classify TWO findings into STRICT JSON:\n"
    "1. `suspected_ct_ac_misalignment` (bool): true if PET liver activity extends clearly ABOVE the CT "
    "diaphragm dome into dark CT lung air (curvilinear 'banana artifact' rim at the lung-liver dome); "
    "false if PET liver dome aligns with the CT diaphragm.\n"
    "2. `lesion_morphology` (str): inspect the lung fields for any focal hot spot separate from the liver:\n"
    "   - 'NECROTIC_CORE': a bright PET RING / DONUT enclosing a dark/cold photopenic necrotic center.\n"
    "   - 'SOLID_SUBCM': a small uniform bright SOLID round focal dot (no dark hole in the center).\n"
    "   - 'NORMAL_NO_LESION': no focal pulmonary hot spot (only normal liver or dome misalignment artifact).\n"
    "Return ONLY valid JSON: "
    '{"suspected_ct_ac_misalignment": bool, "misalignment_region": str|null, '
    '"lesion_morphology": "SOLID_SUBCM"|"NECROTIC_CORE"|"NORMAL_NO_LESION", "rationale": str}'
)


def prescreen_petct_slice_with_medgemma(
    image_path: str | Path,
    *,
    clinical_context: str = "",
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
) -> PETCTVisualPrescreen:
    """Visually pre-screen a fused PET/CT slice PNG to route CT-AC audit and PVC solver choice."""
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    img_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    prompt = "Inspect this fused PET/CT slice for CT-AC dome misalignment and focal lesion morphology."
    if clinical_context:
        prompt += f"\nContext: {clinical_context}"

    resp = mg.chat(
        [
            {"role": "system", "content": _PETCT_VISION_SYSTEM},
            {"role": "user", "content": prompt, "images": [img_b64]},
        ],
        json_mode=True,
    )
    d = _parse_json_object(str((resp.get("message") or {}).get("content") or ""))
    misaligned = bool(d.get("suspected_ct_ac_misalignment", False))
    morph = str(d.get("lesion_morphology") or "NORMAL_NO_LESION").strip().upper()
    if morph not in {"SOLID_SUBCM", "NECROTIC_CORE", "NORMAL_NO_LESION"}:
        if "NECROT" in morph or "RING" in morph or "RIM" in morph:
            morph = "NECROTIC_CORE"
        elif "SOLID" in morph or "FOCAL" in morph or "SUBCM" in morph:
            morph = "SOLID_SUBCM"
        else:
            morph = "NORMAL_NO_LESION"

    # Deterministic solver routing from classified morphology
    if morph == "NECROTIC_CORE":
        pvc_method = "MULLER_GARTNER"
    elif morph == "SOLID_SUBCM":
        pvc_method = "GTM_EXACT"
    else:
        pvc_method = "NONE"

    return PETCTVisualPrescreen(
        suspected_ct_ac_misalignment=misaligned,
        misalignment_region=(
            str(d.get("misalignment_region")).strip()
            if d.get("misalignment_region")
            else ("lung_liver_dome" if misaligned else None)
        ),
        lesion_morphology=morph,
        recommended_pvc_method=pvc_method,
        trigger_ct_ac_audit=misaligned,
        rationale=str(d.get("rationale") or "").strip(),
    )


@dataclass(frozen=True)
class LongitudinalConfounderReport:
    """Structured EHR clinical confounders + deterministic EANM/PERCIST validity verdict."""

    blood_glucose_mg_dl: float | None
    uptake_time_min: float | None
    baseline_uptake_time_min: float | None
    fasting_compliant: bool | None
    recent_gcsf_or_steroid: bool
    scanner_or_recon_changed: bool
    confounder_flags: list[str]
    percist_valid: bool
    recommendation: str


_CONFOUNDER_SYSTEM = (
    "You are a nuclear medicine physics abstractor auditing FDG PET/CT longitudinal ΔSUV comparability.\n"
    "Extract clinical/protocol confounders from the EHR note into STRICT JSON.\n"
    "CRITICAL RULES:\n"
    "1. Convert blood glucose to mg/dL! NOTE: 1 mmol/L = 18.018 mg/dL (e.g., 12.5 mmol/L = 225.2 mg/dL, "
    "5.2 mmol/L = 93.7 mg/dL). If already in mg/dL, keep as mg/dL.\n"
    "2. Extract `uptake_time_min` (current scan injection-to-scan minutes) and `baseline_uptake_time_min` "
    "(prior/baseline scan uptake time in minutes, or null if not stated).\n"
    "3. `fasting_compliant`: false if patient ate/drank caloric fluids or received insulin within 4h; "
    "true if fasting >=4-6h is confirmed; null if unstated.\n"
    "4. `recent_gcsf_or_steroid`: true if patient recently received G-CSF / pegfilgrastim / Neulasta or "
    "high-dose systemic steroids affecting FDG biodistribution.\n"
    "5. `scanner_or_recon_changed`: true if note indicates scan was performed on a different PET scanner "
    "or reconstruction protocol than baseline.\n"
    "Return ONLY valid JSON: "
    '{"blood_glucose_mg_dl": float|null, "uptake_time_min": float|null, '
    '"baseline_uptake_time_min": float|null, "fasting_compliant": bool|null, '
    '"recent_gcsf_or_steroid": bool, "scanner_or_recon_changed": bool}'
)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def extract_longitudinal_confounders_with_medgemma(
    note_text: str,
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
) -> LongitudinalConfounderReport:
    """Extract PET/CT EHR confounders via MedGemma 2 and apply deterministic EANM/PERCIST gates."""
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    resp = mg.chat(
        [
            {"role": "system", "content": _CONFOUNDER_SYSTEM},
            {"role": "user", "content": f"Extract longitudinal PET/CT confounders from this note:\n\n{note_text}"},
        ],
        json_mode=True,
    )
    d = _parse_json_object(str((resp.get("message") or {}).get("content") or ""))

    bg = _opt_float(d.get("blood_glucose_mg_dl"))
    # Defensive mmol/L auto-conversion if model emitted a small mmol/L value when note mentions mmol/L
    if bg is not None and bg < 35.0 and "mmol" in note_text.lower():
        bg = round(bg * 18.018, 1)

    t_cur = _opt_float(d.get("uptake_time_min"))
    t_base = _opt_float(d.get("baseline_uptake_time_min"))
    raw_fast = d.get("fasting_compliant")
    fasting = bool(raw_fast) if isinstance(raw_fast, bool) else None
    gcsf = bool(d.get("recent_gcsf_or_steroid", False))
    scanner_chg = bool(d.get("scanner_or_recon_changed", False))

    # Deterministic EANM / PERCIST 1.0 validity flags
    flags: list[str] = []
    if bg is not None and bg > 200.0:
        flags.append(f"HYPERGLYCEMIA_PERCIST_VIOLATION ({bg:.1f} mg/dL > 200 mg/dL)")
    if fasting is False:
        flags.append("NON_FASTING_INSULIN_CONFOUNDER")
    if t_cur is not None and not (55.0 <= t_cur <= 75.0):
        flags.append(f"UPTAKE_TIME_OUT_OF_WINDOW ({t_cur:.0f} min not in 55-75 min)")
    if t_cur is not None and t_base is not None and abs(t_cur - t_base) > 15.0:
        flags.append(f"LONGITUDINAL_UPTAKE_TIME_DRIFT (delta {abs(t_cur - t_base):.0f} min > 15 min)")
    if gcsf:
        flags.append("GCSF_OR_STEROID_BIODISTRIBUTION_CONFOUNDER")
    if scanner_chg:
        flags.append("CROSS_SCANNER_RECON_HARMONIZATION_REQUIRED")

    valid = len(flags) == 0
    rec = (
        "EANM/PERCIST clinical protocol conditions satisfied; proceed with deterministic ΔSUV attribution."
        if valid
        else f"Confounded ΔSUV ({len(flags)} flag(s)): apply scanner translation / hold quantitative response call until verified."
    )
    return LongitudinalConfounderReport(
        blood_glucose_mg_dl=bg,
        uptake_time_min=t_cur,
        baseline_uptake_time_min=t_base,
        fasting_compliant=fasting,
        recent_gcsf_or_steroid=gcsf,
        scanner_or_recon_changed=scanner_chg,
        confounder_flags=flags,
        percist_valid=valid,
        recommendation=rec,
    )


@dataclass
class MCPSessionTrace:
    """Auditable trace of a local MedGemma 2 native tool-calling session over quantnuc-inverse MCP tools."""

    prompt: str
    final_answer: str
    tool_calls: list[dict[str, Any]]
    rounds: int


def run_medgemma_mcp_session(
    prompt: str,
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
    max_rounds: int = 5,
) -> MCPSessionTrace:
    """Drive quantnuc-inverse's 11 deterministic MCP tools locally using MedGemma 2 native tool calling."""
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    tools = [
        {
            "type": "function",
            "function": {
                "name": s["name"],
                "description": s["description"],
                "parameters": s["inputSchema"],
            },
        }
        for s in TOOL_DEFINITIONS
    ]
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a local nuclear medicine physics assistant. NEVER guess recovery coefficients, "
                "CT-AC attenuation bias, PVE-corrected SUV, or theranostic doses—ALWAYS invoke the "
                "deterministic quantnuc-inverse tools and report their exact numeric outputs."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    executed: list[dict[str, Any]] = []
    final_text = ""
    rounds = 0
    for _ in range(max_rounds):
        rounds += 1
        resp = mg.chat(messages, tools=tools)
        msg = resp.get("message") or {}
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            final_text = str(msg.get("content") or "")
            break
        for tc in calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or {}
            if isinstance(raw_args, str):
                raw_args = _parse_json_object(raw_args)
            try:
                out = _dispatch_tool(name, dict(raw_args))
                is_err = False
            except Exception as exc:  # noqa: BLE001
                out = {"error": str(exc)}
                is_err = True
            executed.append({"tool": name, "arguments": raw_args, "output": out, "is_error": is_err})
            messages.append({"role": "tool", "name": name, "content": json.dumps(out)})
    return MCPSessionTrace(prompt=prompt, final_answer=final_text, tool_calls=executed, rounds=rounds)
