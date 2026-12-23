from __future__ import annotations

import html
import io
import re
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
th,td{{border:1px solid #ccd3df;padding:8px;text-align:left;vertical-align:top;overflow-wrap:anywhere;word-break:break-word}}th{{background:#eef2ff}}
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



def _pdf_text(value: Any) -> str:
    """Escape ReportLab paragraph markup.

    Long unbroken filenames/identifiers are handled by splitLongWords=1 in
    the cell styles below, so they wrap inside their column instead of
    clipping or overlapping neighbouring columns.
    """
    return html.escape(str(value))

def report_pdf(claim: dict[str, Any], audit: list[dict[str, Any]]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    # Explicit margins: table widths below sum to the available text width.
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, title="DocuClaim Verification Report",
        leftMargin=14 * mm, rightMargin=14 * mm, topMargin=14 * mm, bottomMargin=16 * mm,
    )
    available = doc.width
    styles = getSampleStyleSheet()
    cell = ParagraphStyle("DocuClaimCell", parent=styles["Normal"], fontSize=8,
                          leading=10.5, alignment=TA_LEFT, spaceAfter=0,
                          splitLongWords=1, wordWrap="LTR")
    cell_small = ParagraphStyle("DocuClaimCellSmall", parent=cell, fontSize=7.5, leading=9.5)
    header = ParagraphStyle("DocuClaimHeader", parent=cell, fontName="Helvetica-Bold")
    body = ParagraphStyle("DocuClaimBody", parent=styles["Normal"], fontSize=9.5, leading=13,
                          splitLongWords=1, wordWrap="LTR")

    def para(value: Any, style: ParagraphStyle = cell) -> Paragraph:
        return Paragraph(_pdf_text(value), style)

    def make_table(rows: list[list[Any]], fractions: list[float]) -> Table:
        widths = [available * fraction for fraction in fractions]
        # Header cells and every data cell are Paragraphs so text wraps
        # within its column; raw strings do not wrap in ReportLab tables.
        wrapped = [[para(value, header) if row_index == 0 else para(value, cell_small)
                    for value in row] for row_index, row in enumerate(rows)]
        table = Table(wrapped, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2ff")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b8c2d4")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f8faff")]),
        ]))
        return table

    story: list[Any] = [
        Paragraph("DocuClaim AI Verification Report", styles["Title"]),
        para(f"{claim['title']} | Folder {claim['id']}", body),
        Spacer(1, 10),
        para(f"Readiness: {claim['readiness_score']}/100 | Risk: {claim['risk_level']} | "
             f"Status: {claim['status']}", styles["Heading3"]),
        para(claim["summary"]["ai_decision"], body),
        Spacer(1, 14), Paragraph("Documents", styles["Heading2"]),
    ]
    story.append(make_table(
        [["File", "Type", "Confidence", "Extraction"]] + [
            [d["filename"], d["doc_type_label"],
             f"{d['classification_confidence']:.0%}", d["extraction_method"]]
            for d in claim["documents"]],
        [0.34, 0.22, 0.14, 0.30],
    ))

    story += [Spacer(1, 14), Paragraph("Extracted fields with evidence", styles["Heading2"])]
    if claim["fields"]:
        story.append(make_table(
            [["Field", "Value", "Confidence", "Review", "Evidence"]] + [
                [f["label"], f.get("corrected_value") or f["display_value"],
                 f"{f['confidence']:.0%}", f["status"],
                 f"{f['evidence']['filename']} p.{f['evidence']['page']}: "
                 f"{f['evidence']['snippet']}"]
                for f in claim["fields"]],
            [0.20, 0.18, 0.11, 0.13, 0.38],
        ))
    else:
        story.append(para("No structured fields were extracted; human review is required.", body))

    story += [Spacer(1, 14), Paragraph("Verification checklist", styles["Heading2"])]
    story.append(make_table(
        [["Check", "Status", "Severity", "Reason", "Review"]] + [
            [c["title"], c["status"], c["severity"], c["reason"],
             "resolved" if c.get("resolved") else "open"]
            for c in claim["checks"]],
        [0.25, 0.13, 0.11, 0.40, 0.11],
    ))

    story += [Spacer(1, 14), Paragraph("Audit log", styles["Heading2"])]
    if audit:
        for item in audit:
            story.append(para(f"{item['created_at']} - {item['action']}: {item['details']}", body))
    else:
        story.append(para("No reviewer actions recorded yet.", body))
    story += [Spacer(1, 14), para(
        "Synthetic/demo data only. Sensitive account, ID and certificate numbers are masked. "
        "Tamper items are risk signals, not proof of fraud.", cell_small)]

    def footer(canvas: Any, document: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#5b6b82"))
        canvas.drawString(document.leftMargin, 10 * mm, "DocuClaim AI verification report")
        canvas.drawRightString(A4[0] - document.rightMargin, 10 * mm,
                               f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()

