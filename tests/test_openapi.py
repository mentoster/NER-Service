from fastapi.testclient import TestClient
from app.api.main import create_app
from app.core.settings import Settings


def test_openapi_contains_required_schemas():
    """
    Ensure OpenAPI JSON exposes key request/response schemas used by clients.
    """
    app = create_app()
    client = TestClient(app)
    r = client.get("/openapi.json")
    assert r.status_code == 200
    j = r.json()
    schemas = j.get("components", {}).get("schemas", {})
    required = ["PredictRequest", "Span", "ModelItem", "ActivateRequest", "TestPredictRequest"]
    for name in required:
        assert name in schemas, f"{name} missing from OpenAPI components.schemas"


def test_docs_disabled_by_default_and_enabled_via_setting():
    """
    By default docs (Swagger UI /docs) should be disabled. When ENABLE_OPENAPI_UI=True,
    docs should be mounted at /docs and OpenAPI JSON remains available.
    """
    # Disabled case: create a Settings copy with ENABLE_OPENAPI_UI=False
    s = Settings().model_copy(update={"ENABLE_OPENAPI_UI": False})
    app = create_app(s)
    client = TestClient(app)
    r = client.get("/docs")
    assert r.status_code == 404, "/docs must be disabled by default when ENABLE_OPENAPI_UI=False"
    # OpenAPI should still be available
    r2 = client.get("/openapi.json")
    assert r2.status_code == 200

    # Enabled case: create a Settings copy with ENABLE_OPENAPI_UI=True
    s2 = Settings().model_copy(update={"ENABLE_OPENAPI_UI": True})
    app2 = create_app(s2)
    client2 = TestClient(app2)
    r3 = client2.get("/docs")
    assert r3.status_code == 200, "Swagger UI should be available when ENABLE_OPENAPI_UI=True"
    # ReDoc also present when enabled
    r4 = client2.get("/redoc")
    assert r4.status_code == 200
