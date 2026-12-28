from fastapi.testclient import TestClient

from app.api import app, get_pipeline


def test_api_endpoints(indexed):
    app.dependency_overrides[get_pipeline] = lambda: indexed
    try:
        client = TestClient(app)
        assert client.get("/health").json() == {"status": "ok"}

        schemes = client.get("/schemes").json()
        assert {d["source"] for d in schemes["documents"]} == {
            "demo_farmer_support_scheme.txt",
            "demo_scholarship_hindi.txt",
        }

        res = client.post("/ask", json={"question": "Who is eligible for the Demo Farmer Support Scheme?"})
        assert res.status_code == 200
        body = res.json()
        assert body["grounded"] is True
        assert body["sources"][0]["source"] == "demo_farmer_support_scheme.txt"

        assert client.post("/ask", json={"question": "hi"}).status_code == 422
    finally:
        app.dependency_overrides.clear()
