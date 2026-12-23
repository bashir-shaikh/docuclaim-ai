from __future__ import annotations

import html
import io
from typing import Any


def report_html(claim: dict[str, Any], audit: list[dict[str, Any]]) -> str:
    def esc(value: Any) -> str:
        return html.escape(str(value))

    docs = "".join(
        f"<tr><td>{esc(d['filename'])}</td><td>{esc(d['doc_type_label'])}</td>"
        f"<td>{d['classification_confidence']:.0%}</td><td>{esc(d['extraction_method'])}</td></tr>"
        for d in claim["documents"])
    fields = "".join(
        f"<tr><td>{esc(f['label'])}</td><td>{esc(f.get('corrected_value') or f['display_value'])}</td>"
        f"<td>{f['confidence']:.0%}</td><td>{esc(f['status'])}</td>"
        f"<td>{esc(f['evidence']['filename'])} p.{f['evidence']['page']}<br><small>{esc(f['evidence']['snippet'])}</small></td></tr>"
        for f in claim["fields"])
    checks = "".join(
        f"<tr><td>{esc(c['title'])}</td><td class='{esc(c['status'])}'>{esc(c['status'])}</td>"
        f"<td>{esc(c['severity'])}</td><td>{esc(c['reason'])}</td>"
        f"<td>{'resolved' if c.get('resolved') else 'open'}</td></tr>"
        for c in claim["checks"])
    audit_rows = "".join(
        f"<li>{esc(a['created_at'])} — <b>{esc(a['action'])}</b>: {esc(a['details'])}</li>" for a in audit)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>DocuClaim Verification Report</title>
<style>body{{font-family:Arial,sans-serif;margin:40px;color:#172033}}table{{width:100%;border-collapse:collapse;margin:14px 0 28px}}
th,td{{border:1px solid #ccd3df;padding:8px;text-align:left;vertical-align:top}}th{{background:#eef2ff}}
.pass{{color:#087f5b;font-weight:bold}}.fail{{color:#c92a2a;font-weight:bold}}.needs_review{{color:#e67700;font-weight:bold}}
.summary{{background:#f6f8ff;border:1px solid #dbe4ff;padding:16px;border-radius:12px}}@media print{{button{{display:none}}}}</style></head>
<body><button onclick="window.print()">Print / Save PDF</button>
<h1>DocuClaim AI Verification Report</h1><p><b>{esc(claim['title'])}</b> · Claim folder {esc(claim['id'])}</p>
<div class="summary"><p><b>Readiness score:</b> {claim['readiness_score']}/100 · <b>Risk:</b> {esc(claim['risk_level'])} ·
<b>Status:</b> {esc(claim['status'])}</p><p>{esc(claim['summary']['ai_decision'])}</p></div>
<h2>Documents</h2><table><tr><th>File</th><th>Type</th><th>Confidence</th><th>Extraction</th></tr>{docs}</table>
<h2>Extracted fields with evidence</h2><table><tr><th>Field</th><th>Value</th><th>Confidence</th><th>Review</th><th>Evidence</th></tr>{fields}</table>
<h2>Verification checklist</h2><table><tr><th>Check</th><th>Status</th><th>Severity</th><th>Reason</th><th>Review</th></tr>{checks}</table>
<h2>Audit log</h2><ul>{audit_rows}</ul>
<p><small>Synthetic/demo data only. Sensitive account and ID numbers are masked. Tamper items are risk signals, not proof of fraud.</small></p>
</body></html>"""


def report_pdf(claim: dict[str, Any], audit: list[dict[str, Any]]) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.lib import colors

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title="DocuClaim Verification Report")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("DocuClaim AI Verification Report", styles["Title"]),
        Paragraph(f"{claim['title']} | Folder {claim['id']}", styles["Normal"]),
        Spacer(1, 10),
        Paragraph(f"Readiness: {claim['readiness_score']}/100 | Risk: {claim['risk_level']} | Status: {claim['status']}", styles["Heading3"]),
        Paragraph(claim["summary"]["ai_decision"], styles["Normal"]),
        Spacer(1, 14), Paragraph("Documents", styles["Heading2"]),
    ]
    table_data = [["File", "Type", "Confidence", "Extraction"]] + [
        [d["filename"], d["doc_type_label"], f"{d['classification_confidence']:.0%}", d["extraction_method"]]
        for d in claim["documents"]]
    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2ff")),
                               ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    story += [table, Spacer(1, 14), Paragraph("Verification checklist", styles["Heading2"])]
    check_data = [["Check", "Status", "Reason"]] + [
        [Paragraph(c["title"], styles["Normal"]), c["status"], Paragraph(c["reason"], styles["Normal"])]
        for c in claim["checks"]]
    check_table = Table(check_data, repeatRows=1, colWidths=[170, 80, 250])
    check_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2ff")),
                                     ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    story += [check_table, Spacer(1, 14), Paragraph("Extracted fields", styles["Heading2"])]
    for f in claim["fields"]:
        story.append(Paragraph(
            f"{f['label']}: {f.get('corrected_value') or f['display_value']} "
            f"({f['confidence']:.0%}, {f['evidence']['filename']} p.{f['evidence']['page']})", styles["Normal"]))
    story += [Spacer(1, 14), Paragraph("Audit log", styles["Heading2"])]
    for item in audit:
        story.append(Paragraph(f"{item['created_at']} — {item['action']}: {item['details']}", styles["Normal"]))
    doc.build(story)
    return buffer.getvalue()
