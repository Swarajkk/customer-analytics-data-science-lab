from fastapi.testclient import TestClient

from churnlab.api import app

client = TestClient(app)


def test_api_health_is_graceful_when_models_are_not_built(monkeypatch, tmp_path):
    monkeypatch.setenv("CHURN_MODEL_DIR", str(tmp_path / "empty-model-dir"))
    # Reset the module-level lazy cache so this test is isolated.
    import churnlab.api as api_module
    api_module._predictor = None
    response = client.get("/health")
    assert response.status_code == 503
