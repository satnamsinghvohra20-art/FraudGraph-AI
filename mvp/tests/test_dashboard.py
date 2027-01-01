from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_sample_dashboard():
    dashboard = Path(__file__).resolve().parents[1] / "dashboard.py"
    app = AppTest.from_file(str(dashboard)).run(timeout=60)
    assert not app.exception
    assert not app.error
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Transactions"] == "20"
    assert metrics["Accounts"] == "17"
    assert metrics["Network groups"] == "3"
