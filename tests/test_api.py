from fastapi.testclient import TestClient

from app.main import app
from app.samples import build_sample

client = TestClient(app)


def test_health_and_frontend():
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ai_final_decision"] is False
    home = client.get("/")
    assert home.status_code == 200
    assert "DocuClaim AI" in home.text


def test_sample_review_report_delete_flow():
    created = client.post("/api/samples/clean/analyze")
    assert created.status_code == 201
    claim = created.json()
    claim_id = claim["id"]

    field_id = claim["fields"][0]["id"]
    reviewed = client.patch(f"/api/claims/{claim_id}/fields/{field_id}",
                            json={"action": "approve", "note": "checked"})
    assert reviewed.status_code == 200

    check_id = claim["checks"][0]["id"]
    resolved = client.post(f"/api/claims/{claim_id}/checks/{check_id}/resolve",
                           json={"note": "reviewed"})
    assert resolved.status_code == 200

    noted = client.post(f"/api/claims/{claim_id}/notes", json={"note": "Ready for human decision"})
    assert noted.status_code == 201

    assert client.get(f"/api/claims/{claim_id}/report.html").status_code == 200
    pdf = client.get(f"/api/claims/{claim_id}/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    exported = client.get(f"/api/claims/{claim_id}/report.json")
    assert exported.status_code == 200
    assert exported.json()["audit_log"]

    assert client.delete(f"/api/claims/{claim_id}").status_code == 204
    assert client.get(f"/api/claims/{claim_id}").status_code == 404


def test_upload_and_security_limits():
    files = [("files", (name, data, "application/pdf")) for name, data in build_sample("clean")]
    uploaded = client.post("/api/claims/analyze?title=Upload%20test", files=files)
    assert uploaded.status_code == 201
    assert uploaded.json()["summary"]["document_count"] == 6

    bad_type = client.post("/api/claims/analyze", files=[("files", ("evil.exe", b"MZ", "application/octet-stream"))])
    assert bad_type.status_code == 415

    bad_magic = client.post("/api/claims/analyze", files=[("files", ("fake.pdf", b"hello", "application/pdf"))])
    assert bad_magic.status_code == 415

    too_many = [("files", (f"doc{i}.pdf", build_sample("clean")[0][1], "application/pdf")) for i in range(11)]
    assert client.post("/api/claims/analyze", files=too_many).status_code == 413
