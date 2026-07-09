"""
Deterministic detailed-report builder for the AI V&V Dashboard.

Produces a complete, precise problem/remediation report from the raw pipeline
results in Markdown, plain-text, and PDF form. This is fully deterministic so a
report is always available; when a Gemini key is present, the API layer can
prepend an AI-authored remediation guide on top of this document.
"""

import io
import re
from datetime import datetime

SEVERITY_ORDER = {"CRITICAL": 0, "BLOCKER": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}


def _status(r):
    if r.get("error"):
        return "ERROR"
    if r.get("passed"):
        return "PASS" if (r.get("score") or 0) >= 85 else "PASS (with notes)"
    return "FAIL"


def _sev_rank(a):
    return SEVERITY_ORDER.get(str(a.get("severity", "MEDIUM")).upper(), 2)


def _humanize(s):
    """READY_WITH_MONITORING -> Ready with monitoring."""
    t = str(s or "")
    if re.fullmatch(r"[A-Z0-9]+(?:_[A-Z0-9]+)+", t.strip()):
        t = t.strip().lower().replace("_", " ")
        return t[:1].upper() + t[1:]
    return t


# A module counts as a strength when it passed comfortably with no serious findings.
STRENGTH_MIN_SCORE = 80


def build_markdown(summary_json: dict) -> str:
    """Build a complete deterministic remediation report in Markdown.

    Structure: overview -> strengths (the good) -> weaknesses (the bad) ->
    step-by-step remediation plan (how to fix) -> definition of done.
    """
    sysname = summary_json.get("system_name", "AI System")
    domain = summary_json.get("domain", "general")
    score = summary_json.get("overall_score", 0) or 0
    readiness = _humanize(summary_json.get("readiness", "UNKNOWN"))
    modules = summary_json.get("module_results", {}) or {}
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def has_serious(r):
        return any(str(a.get("severity", "")).upper() in ("CRITICAL", "BLOCKER", "HIGH")
                   for a in (r.get("anomalies") or []))

    strengths, weaknesses = [], []
    for mid, r in modules.items():
        sc = r.get("score") or 0
        if not r.get("error") and sc >= STRENGTH_MIN_SCORE and not has_serious(r):
            strengths.append((mid, r))
        else:
            weaknesses.append((mid, r))

    strengths.sort(key=lambda kv: -(kv[1].get("score") or 0))
    # Worst first: errors, then lowest score, then most-severe findings.
    weaknesses.sort(key=lambda kv: (
        0 if kv[1].get("error") else 1,
        kv[1].get("score") or 0,
        -sum(1 for a in (kv[1].get("anomalies") or [])
             if str(a.get("severity", "")).upper() in ("CRITICAL", "HIGH")),
    ))

    L = []
    L.append(f"# AI V&V Assessment & Remediation Report")
    L.append(f"## {sysname}")
    L.append("")
    L.append(f"| | |")
    L.append(f"|---|---|")
    L.append(f"| **Generated** | {generated} |")
    L.append(f"| **Domain** | {domain} |")
    L.append(f"| **Overall V&V score** | {score:.1f} / 100 |")
    L.append(f"| **Readiness** | {readiness} |")
    L.append(f"| **Modules passed / failed / errored** | "
             f"{summary_json.get('modules_passed', 0)} / "
             f"{summary_json.get('modules_failed', 0)} / "
             f"{summary_json.get('modules_errored', 0)} |")
    L.append(f"| **Strengths / Needs work** | {len(strengths)} / {len(weaknesses)} |")
    L.append("")
    L.append("> **How to use this report.** It is written so an engineer — or an "
             "autonomous AI coding agent — can read it top to bottom and repair the "
             "model, data and training pipeline so a re-submission passes every V&V "
             "module. Section 1 shows what already works, Section 2 what does not, and "
             "Section 3 gives ordered, verifiable steps to fix it.")
    L.append("")

    # ── 1. Strengths ───────────────────────────────────────────────────────────
    L.append("## 1. Strengths — What the Model Does Well")
    L.append("")
    if strengths:
        L.append("Preserve this behaviour; do not regress it while fixing the issues below.")
        L.append("")
        L.append("| Module | Score | Assessment |")
        L.append("|--------|:-----:|------------|")
        for mid, r in strengths:
            summ = _humanize(r.get("summary") or "Meets the module's acceptance criteria.")
            summ = summ.replace("|", "\\|")
            L.append(f"| {r.get('module_name', mid)} | {r.get('score', 0):.1f} | {summ} |")
    else:
        L.append("No module cleared the strong-pass bar yet. Focus on Section 3.")
    L.append("")

    # ── 2. Weaknesses ──────────────────────────────────────────────────────────
    L.append("## 2. Weaknesses — What Needs Attention")
    L.append("")
    if weaknesses:
        L.append("Ordered worst-first. Each item is expanded into a fix in Section 3.")
        L.append("")
        L.append("| Priority | Module | Score | Key issue |")
        L.append("|:--------:|--------|:-----:|-----------|")
        for i, (mid, r) in enumerate(weaknesses, 1):
            if r.get("error"):
                issue = f"Module errored: {r.get('error')}"
            else:
                anoms = sorted(r.get("anomalies") or [], key=_sev_rank)
                issue = anoms[0].get("message") if anoms else (
                    _humanize(r.get("summary")) or "Below the acceptance threshold.")
            issue = str(issue).replace("|", "\\|").replace("\n", " ")
            L.append(f"| {i} | {r.get('module_name', mid)} | {r.get('score', 0):.1f} | {issue} |")
    else:
        L.append("No weaknesses detected — the model passed every module cleanly. 🎉")
    L.append("")

    # ── 3. Remediation plan ────────────────────────────────────────────────────
    L.append("## 3. Remediation Plan — Step-by-Step")
    L.append("")
    if weaknesses:
        L.append("Work through the steps in order. Each step states the problem, the "
                 "concrete actions to take, and an **acceptance criterion** that tells "
                 "you when it is fixed.")
        L.append("")
        for i, (mid, r) in enumerate(weaknesses, 1):
            mname = r.get("module_name", mid)
            L.append(f"### Step {i} — {mname}  ·  current score {r.get('score', 0):.1f}/100")
            L.append("")

            # Problem
            if r.get("error"):
                L.append(f"**Problem.** The module failed to run: `{r.get('error')}`")
            elif r.get("summary"):
                L.append(f"**Problem.** {_humanize(r.get('summary'))}")
            else:
                L.append("**Problem.** Score is below the acceptance threshold.")
            L.append("")

            # Findings + actions
            anomalies = sorted(r.get("anomalies") or [], key=_sev_rank)
            actions = []
            for a in anomalies:
                sev = str(a.get("severity", "")).upper()
                msg = a.get("message", "")
                rec = a.get("recommendation", "")
                actions.append(f"**[{sev}]** {msg}" + (f" → *{rec}*" if rec else ""))
            for rec in (r.get("recommendations") or []):
                actions.append(str(rec))
            if r.get("error"):
                actions.append("Ensure the model loads via `joblib.load` and exposes the "
                               "expected `predict`/`predict_proba` interface on the test data.")
            if not actions:
                actions.append("Improve the model/data so this module's measured metric "
                               "meets its target (see the score above).")

            L.append("**Corrective actions.**")
            for a in actions:
                L.append(f"- {a}")
            L.append("")

            # Evidence / metrics
            details = r.get("details", {}) or {}
            clean = {k: v for k, v in details.items()
                     if v not in (None, "", []) and k != "raw_result_type"}
            if clean:
                metric_bits = ", ".join(
                    f"`{k}` = {round(v, 4) if isinstance(v, float) else v}" for k, v in clean.items())
                L.append(f"**Evidence.** {metric_bits}")
                L.append("")

            # Acceptance criterion
            L.append(f"**Acceptance criterion.** `{mid}` re-runs without error and scores "
                     f"≥ 85/100 with no CRITICAL or HIGH findings.")
            L.append("")
    else:
        L.append("Nothing to remediate. Keep the current configuration under change control.")
        L.append("")

    # ── 4. Definition of done ──────────────────────────────────────────────────
    L.append("## 4. Definition of Done")
    L.append("")
    L.append("The updated model is ready for re-submission when all of the following hold:")
    L.append("")
    for mid, r in sorted(modules.items(), key=lambda kv: (kv[1].get("score") or 0)):
        L.append(f"- [ ] **{r.get('module_name', mid)}** — no errors and score ≥ 85/100.")
    L.append("- [ ] No CRITICAL or HIGH severity findings remain in any module.")
    L.append("- [ ] Section 1 strengths are preserved (no regressions).")
    L.append("")
    L.append("---")
    L.append(f"*Generated by the AI V&V Dashboard on {generated}.*")
    return "\n".join(L)


def markdown_to_text(md: str) -> str:
    """Strip Markdown formatting into a readable plain-text report."""
    text = md
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)   # headings
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)                    # bold
    text = re.sub(r"\*(.+?)\*", r"\1", text)                        # italics
    text = re.sub(r"`([^`]*)`", r"\1", text)                        # inline code
    text = text.replace("\\|", "|")
    return text


def build_pdf(md: str, title: str = "AI V&V Remediation Report") -> bytes:
    """Render the Markdown report to a simple, readable PDF (via reportlab)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted
    )

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm, title=title)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=17, spaceAfter=8)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=6)
    h3 = ParagraphStyle("h3", parent=styles["Heading3"], fontSize=11, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2)

    def inline(s):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`([^`]*)`", r"<font face='Courier'>\1</font>", s)
        s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
        return s

    flow = []
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        # Markdown table block
        if ln.strip().startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            rows = []
            header = [c.strip() for c in ln.strip().strip("|").split("|")]
            rows.append(header)
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip().replace("\\|", "|") for c in lines[i].strip().strip("|").split("|")])
                i += 1
            wrapped = [[Paragraph(inline(c), body) for c in row] for row in rows]
            tbl = Table(wrapped, repeatRows=1, colWidths=None)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#22303f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8ccd4")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4f7")]),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            flow.append(tbl)
            flow.append(Spacer(1, 6))
            continue

        if ln.startswith("# "):
            flow.append(Paragraph(inline(ln[2:]), h1))
        elif ln.startswith("## "):
            flow.append(Paragraph(inline(ln[3:]), h2))
        elif ln.startswith("### "):
            flow.append(Paragraph(inline(ln[4:].replace("  ", " ")), h3))
        elif ln.strip().startswith(("- ", "* ")):
            indent = len(ln) - len(ln.lstrip())
            style = ParagraphStyle("b", parent=bullet, leftIndent=12 + indent * 2)
            flow.append(Paragraph("• " + inline(ln.strip()[2:]), style))
        elif ln.strip() == "---":
            flow.append(Spacer(1, 6))
        elif ln.strip().startswith(">"):
            flow.append(Paragraph("<i>" + inline(ln.strip().lstrip("> ")) + "</i>", body))
        elif ln.strip():
            flow.append(Paragraph(inline(ln), body))
        else:
            flow.append(Spacer(1, 4))
        i += 1

    doc.build(flow)
    return buf.getvalue()
