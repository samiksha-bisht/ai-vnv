"""
Gemini service for the AI V&V Dashboard.

Generates a fully dynamic executive summary and a precise remediation report
from the raw V&V pipeline results. All narrative content is produced by the
Gemini model — there is no rule-based / if-else scoring logic here. The model
decides what to surface, which data to highlight, and which charts (if any) are
worth rendering.
"""

import os
import json

DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
)


_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
    "changeme",
    "none",
}


def _get_api_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key.lower() in _PLACEHOLDER_KEYS:
        return ""
    return key


def is_configured():
    """True when a Gemini API key is available."""
    return bool(_get_api_key())


def _get_model_candidates(explicit_model: str = None) -> list[str]:
    """Return ordered, deduplicated free-tier Gemini models to try."""
    configured = (explicit_model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    candidates = [configured] if configured else []
    for fallback in FALLBACK_MODELS:
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates


def _client():
    from google import genai
    # Cap per-request time (ms) so a congested model fails over promptly.
    return genai.Client(
        api_key=_get_api_key(),
        http_options={"timeout": 45000},
    )


def _generate_with_fallback(contents: str, config, model: str = None) -> str:
    """Call Gemini with automatic failover across free-tier Flash-Lite models."""
    client = _client()
    last_err = None
    for candidate in _get_model_candidates(model):
        try:
            resp = client.models.generate_content(
                model=candidate,
                contents=contents,
                config=config,
            )
            text = (resp.text or "").strip()
            if not text:
                raise ValueError(f"Empty response from model '{candidate}'")
            return text
        except Exception as e:
            last_err = e
            print(f"[WARN] Gemini model '{candidate}' failed: {e}")
    raise last_err


def _compact_results(summary_json: dict) -> dict:
    """Trim the raw pipeline JSON to the signal Gemini needs (keeps tokens low)."""
    modules = {}
    for mid, r in (summary_json.get("module_results") or {}).items():
        modules[mid] = {
            "name": r.get("module_name"),
            "score": r.get("score"),
            "readiness": r.get("readiness"),
            "passed": r.get("passed"),
            "summary": r.get("summary"),
            "error": r.get("error"),
            "anomalies": r.get("anomalies", []),
            "recommendations": r.get("recommendations", []),
            "details": r.get("details", {}),
        }
    return {
        "system_name": summary_json.get("system_name"),
        "domain": summary_json.get("domain"),
        "overall_score": summary_json.get("overall_score"),
        "readiness": summary_json.get("readiness"),
        "modules_passed": summary_json.get("modules_passed"),
        "modules_failed": summary_json.get("modules_failed"),
        "modules_errored": summary_json.get("modules_errored"),
        "phase_scores": summary_json.get("phase_scores", {}),
        "critical_anomalies": summary_json.get("critical_anomalies"),
        "modules": modules,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Executive summary
# ─────────────────────────────────────────────────────────────────────────────

SUMMARY_SCHEMA_HINT = """
Return ONLY a single JSON object (no markdown fences, no formatting outside the JSON) with this exact schema:
{
  "headline": "one clear, concise sentence summarizing the deployment verdict and main takeaway",
  "verdict": "READY" | "READY_WITH_MONITORING" | "NEEDS_IMPROVEMENT" | "NOT_READY",
  "tone": "positive" | "warning" | "critical",
  "highlights": [
    { "label": "Overall V&V Score", "value": "e.g. 82.0%", "tone": "positive|warning|critical" },
    { "label": "Modules Passed", "value": "e.g. 15 / 17", "tone": "positive|warning" },
    { "label": "Critical Anomalies", "value": "e.g. 8 Flagged", "tone": "warning|critical" },
    { "label": "Criticality & Rigor", "value": "e.g. CL2 / AIVV_N", "tone": "neutral" }
  ],
  "narrative": "## Assessment Overview\\n2-3 sentence executive assessment summarizing the model's core fitness, domain context, and overall DRDO compliance readiness.\\n\\n## Risk Profile & Autonomy\\n2-3 sentence breakdown of the primary risk drivers, safety considerations, and oversight level.",
  "strengths": [
    "short bullet citing high-scoring module and verified capability",
    "short bullet citing high-scoring module and verified capability",
    "short bullet citing high-scoring module and verified capability"
  ],
  "concerns": [
    "short bullet citing failing or weak area and its operational impact",
    "short bullet citing failing or weak area and its operational impact"
  ],
  "areas_for_improvement": [
    {
      "module_name": "exact name of failing or lowest scoring module",
      "score": 34.0,
      "severity": "HIGH" | "CRITICAL" | "MEDIUM",
      "issue": "one sentence explaining the exact failure or anomaly detected (e.g. bias disparity or outlier rate)",
      "action": "one sentence providing the specific corrective action to fix it"
    }
  ],
  "next_steps": [
    "short actionable priority 1",
    "short actionable priority 2",
    "short actionable priority 3"
  ],
  "charts": []
}

Rules:
1. Determinism: Base EVERYTHING strictly on the provided JSON data. Never invent metrics or numbers.
2. Structure: Always populate exactly 4 items in 'highlights', 2-4 items in 'strengths', 2-4 items in 'concerns', and all failing/weak modules in 'areas_for_improvement' sorted ascending by score (lowest score first).
3. Horizontal Score Bars: Do NOT generate vertical bar charts in 'charts'. Keep 'charts' empty ([]) because weaknesses are displayed as structured horizontal score bars.
4. Natural Prose: Never output raw ENUM-style tokens like READY_WITH_MONITORING or NEEDS_IMPROVEMENT inside narrative or bullets — write 'ready with monitoring' or 'needs improvement'. The only field with the raw enum is 'verdict'.
5. Professional tone: Precise, objective, defense-grade V&V evaluation.
"""


def generate_executive_summary(summary_json: dict, model: str = None) -> dict:
    """Ask Gemini for a fully deterministic and structured executive summary object."""
    data = _compact_results(summary_json)
    prompt = (
        "You are a senior AI Verification & Validation (V&V) assessor. "
        "You are given the raw machine-readable results of a 17-module V&V pipeline "
        "that was run against an AI/ML model. Write a structured, consistent executive summary that "
        "an evaluator can act on.\n\n"
        f"RAW PIPELINE RESULTS (JSON):\n{json.dumps(data, default=str)}\n\n"
        f"{SUMMARY_SCHEMA_HINT}"
    )
    from google.genai import types
    raw_text = _generate_with_fallback(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
            max_output_tokens=4000,
        ),
        model=model,
    )
    # Clean potential markdown fences if present
    if raw_text.startswith("```json"):
        raw_text = raw_text[7:]
    if raw_text.startswith("```"):
        raw_text = raw_text[3:]
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3]
    parsed = json.loads(raw_text.strip())

    # Fallback normalization: Ensure areas_for_improvement is populated if empty
    if not parsed.get("areas_for_improvement"):
        weak_mods = []
        for mid, r in (summary_json.get("module_results") or {}).items():
            sc = r.get("score") or 0.0
            if not r.get("passed", True) or sc < 80.0:
                anoms = r.get("anomalies", [])
                recs = r.get("recommendations", [])
                issue_text = anoms[0].get("message", "Module scored below acceptable threshold") if anoms else r.get("summary", "Needs improvement")
                action_text = recs[0] if recs else (anoms[0].get("recommendation", "Review and remediate module findings") if anoms else "Review and remediate findings")
                sev = "HIGH" if not r.get("passed", True) or sc < 50.0 else "MEDIUM"
                weak_mods.append({
                    "module_name": r.get("module_name", mid),
                    "score": round(float(sc), 1),
                    "severity": sev,
                    "issue": issue_text,
                    "action": action_text
                })
        weak_mods.sort(key=lambda x: x["score"])
        parsed["areas_for_improvement"] = weak_mods

    return parsed


# ─────────────────────────────────────────────────────────────────────────────
# Remediation report (the downloadable "fix guide")
# ─────────────────────────────────────────────────────────────────────────────

def generate_remediation_markdown(summary_json: dict, model: str = None) -> str:
    """
    Ask Gemini for a precise, self-contained remediation guide in Markdown.

    The guide is written so that an external AI coding agent (or engineer) can
    read ONLY this document and fix the model so it passes every V&V module.
    """
    data = _compact_results(summary_json)
    prompt = (
        "You are a senior AI V&V remediation engineer. Below are the complete "
        "machine-readable results of a V&V pipeline run against an AI/ML model.\n\n"
        f"RAW PIPELINE RESULTS (JSON):\n{json.dumps(data, default=str)}\n\n"
        "Write a professional remediation report in GitHub-flavored Markdown. The reader "
        "is an autonomous AI coding agent that will use ONLY this document to fix the "
        "model, dataset and training pipeline so it passes EVERY module on re-submission. "
        "Use exactly this structure and these headings:\n\n"
        "# AI V&V Assessment & Remediation Report\n"
        "One-paragraph executive overview: overall score, readiness, and the single most "
        "important thing to fix.\n\n"
        "## 1. Strengths — What the Model Does Well\n"
        "A short bulleted list of the modules/areas that already pass well, each citing "
        "its score/metric. End with one line: 'Preserve these while fixing the issues below.'\n\n"
        "## 2. Weaknesses — What Needs Attention\n"
        "An ordered list (worst first) of the failing/weak areas, each ONE line citing the "
        "exact module + score/anomaly as evidence. Do NOT use a wide multi-column table.\n\n"
        "## 3. Remediation Plan — Step-by-Step\n"
        "A '### Step N — <module>' subsection for EACH weakness, in the same order. For each "
        "step give: **Problem** (root cause, one or two sentences), **Corrective actions** "
        "(specific bullet points across data / model / training / config / documentation), "
        "and a **Acceptance criterion** line stating the measurable bar that proves it is fixed.\n\n"
        "## 4. Definition of Done\n"
        "A checklist of '- [ ]' items the agent verifies before re-submitting.\n\n"
        "Rules: base every statement strictly on the provided data — never invent metrics. "
        "Write natural prose; never output raw ENUM tokens like READY_WITH_MONITORING (write "
        "'ready with monitoring'). Be specific, technical and concise; prefer short sentences "
        "and bullets. Output ONLY the Markdown, with no surrounding code fences."
    )
    from google.genai import types
    return _generate_with_fallback(
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=12000,
        ),
        model=model,
    )
