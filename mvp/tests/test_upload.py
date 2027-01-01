from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from fraudgraph import api

client = TestClient(api.app)
HEADER = b"transaction_id,source_account,destination_account,amount,timestamp\n"


def upload(data: bytes, name: str = "input.csv"):
    return client.post("/analyze", files={"file": (name, data, "text/csv")})


def test_health_and_sample():
    assert client.get("/health").json()["status"] == "ok"
    sample = Path(__file__).resolve().parents[1] / "data/sample/transactions.csv"
    response = upload(sample.read_bytes())
    assert response.status_code == 200
    result = response.json()
    assert result["total_transactions"] == len(result["alerts"]) == 20
    assert result["summary"]["accounts"] == 17
    assert result["summary"]["connected_groups"] == 3


def test_text_ids_and_missing_optional_field():
    response = upload(HEADER.rstrip() + b",note\n001,01,1,20,2026-01-01,\n")
    assert response.status_code == 200
    result = response.json()
    assert result["summary"]["accounts"] == 2
    assert result["alerts"][0]["transaction_id"] == "001"


@pytest.mark.parametrize("row", [
    b"", b"a, ,b,2,2026-01-01", b"a,b,c,inf,2026-01-01",
    b"a,b,c,3,invalid", b"a,b,c,-1,2026-01-01",
    b"a,b,c,2,2026-01-01\n a ,b,c,3,2026-01-02",
])
def test_invalid_csv(row):
    assert upload(HEADER + row).status_code == 400


def test_upload_limits(monkeypatch):
    assert upload(HEADER, "test.txt").status_code == 400
    monkeypatch.setattr(api, "MAX_BYTES", 5)
    assert upload(b"123456").status_code == 413
