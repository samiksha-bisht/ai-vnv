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

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def _get_api_key():
    return os.getenv("GEMINI_API_KEY", "").strip()


def is_configured():
    """True when a Gemini API key is available."""
    return bool(_get_api_key())


def _client():
    from google import genai
    # Cap per-request time (ms) so a slow call surfaces an error instead of hanging.
    return genai.Client(
        api_key=_get_api_key(),
        http_options={"timeout": 75000},
    )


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
Return ONLY a single JSON object (no markdown fences) with this exact shape:
{
  "headline": "one short sentence verdict",
  "verdict": "READY" | "READY_WITH_MONITORING" | "NEEDS_IMPROVEMENT" | "NOT_READY",
  "tone": "positive" | "warning" | "critical",
  "narrative": "2-4 paragraph markdown analysis of the overall V&V outcome",
  "highlights": [
     { "label": "short metric name", "value": "short value", "tone": "positive|warning|critical|neutral" }
  ],
  "strengths": ["short bullet", ...],
  "concerns": ["short bullet", ...],
  "next_steps": ["short actionable bullet", ...],
  "charts": [
     {
       "type": "bar" | "radar",
       "title": "chart title",
       "data": [ { "name": "label", "value": number }, ... ]
     }
  ]
}
Rules:
- Base EVERYTHING strictly on the provided data. Never invent numbers.
- Write natural, human-readable prose. NEVER output raw ENUM-style tokens such as
  READY_WITH_MONITORING, NEEDS_IMPROVEMENT or NOT_READY inside headline, narrative,
  highlights, strengths, concerns or next_steps — write them as normal words
  (e.g. "ready with monitoring", "needs improvement"). The only field allowed to
  contain an enum token is "verdict".
- highlights: 3 to 6 items a reviewer must see first. Each "value" must be short
  (<= 16 characters) so it fits a small tile — e.g. "82.2 / 100", "11 / 17", "High".
  Put the descriptive words in "label", not "value".
- Include charts ONLY when they add insight (e.g. phase scores, weakest modules).
  Use at most 2 charts. Omit the "charts" array entirely if none help. Chart
  "name" fields must be short, human-readable labels.
- Keep every string tight and professional. This is a defense-grade V&V report.
"""


def generate_executive_summary(summary_json: dict, model: str = None) -> dict:
    """Ask Gemini for a fully dynamic executive summary object."""
    data = _compact_results(summary_json)
    prompt = (
        "You are a senior AI Verification & Validation (V&V) assessor. "
        "You are given the raw machine-readable results of a 17-module V&V pipeline "
        "that was run against an AI/ML model. Write a dynamic executive summary that "
        "an evaluator can act on.\n\n"
        f"RAW PIPELINE RESULTS (JSON):\n{json.dumps(data, default=str)}\n\n"
        f"{SUMMARY_SCHEMA_HINT}"
    )
    from google.genai import types
    client = _client()
    resp = client.models.generate_content(
        model=model or DEFAULT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
            max_output_tokens=4000,
            # Disable extended "thinking" for a fast, responsive summary.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return json.loads(resp.text)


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
    client = _client()
    resp = client.models.generate_content(
        model=model or DEFAULT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=12000,
            # Disable extended "thinking" so the download returns promptly.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return resp.text
