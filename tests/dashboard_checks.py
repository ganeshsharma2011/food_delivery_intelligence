"""Verify the dashboard routes and their report and API contracts."""

from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score, roc_auc_score

from app.main import TITLE, app
from mlops.artifacts import RAW_INPUTS, cancel_probabilities, load_models, load_split


def run():
    eta, cancel, settings = load_models()
    _, test = load_split()
    row = test[RAW_INPUTS].dropna().head(1)
    payload = row.to_dict("records")[0]
    with TestClient(app) as client:
        assert client.get("/").json() == {"message": f"Welcome to the {TITLE}"}
        response = client.get("/dashboard")
        assert response.status_code == 200 and response.headers["content-type"].startswith("text/html")
        for name, mime in (("dashboard.css", "text/css"), ("dashboard.js", "javascript")):
            path = f"/dashboard/assets/{name}"
            assert path in response.text
            asset = client.get(path)
            assert asset.status_code == 200 and mime in asset.headers["content-type"]
        assert client.get("/docs").status_code == 200
        schema = client.get("/openapi.json").json()
        assert schema["info"]["title"] == TITLE
        assert set(schema["components"]["schemas"]["OrderInput"]["required"]) == set(RAW_INPUTS)
        assert client.get("/health").json() == {"status": "ok"}
        assert set(client.get("/info").json()) == {"eta", "cancel_risk"}

        data = client.get("/dashboard/data").json()
        assert all(value is not None for value in data["eta"].values())
        assert data["cancellation"]["threshold"] == settings["threshold"]
        probabilities = cancel_probabilities(cancel, test)
        assert abs(data["cancellation"]["ap"] - average_precision_score(test.cancelled, probabilities)) <= 1e-6
        assert data["cancellation"]["roc_auc"] == round(roc_auc_score(test.cancelled, probabilities), 4)
        assert len(data["customer"]["segments"]["rows"]) == 3
        assert len(data["customer"]["pca"]["rows"]) == 4
        assert len(data["customer"]["recommendations"]) == 3
        assert all(len(sample["rows"]) == 5 for sample in data["customer"]["recommendations"])
        assert len(data["operations"]["drift"]) == 3
        assert len(data["operations"]["fairness"][0]["rows"]) == 5
        assert len(data["operations"]["oversight"]["rows"]) == 3
        assert ["Total requests", "200"] in data["operations"]["simulation"]["rows"]

        delivery = client.post("/predict/eta", json=payload)
        risk = client.post("/predict/cancel-risk", json=payload)
        assert delivery.status_code == risk.status_code == 200
        assert abs(delivery.json()["eta_minutes"] - eta.predict(row)[0]) <= 1e-9
        assert abs(risk.json()["cancel_probability"] - cancel_probabilities(cancel, row)[0]) <= 1e-9
        assert risk.json()["flag"] == int(risk.json()["cancel_probability"] >= settings["threshold"])
        assert client.post("/support/ask", json={"question": " "}).status_code == 422
    print("Dashboard routes, offline report data, prediction parity and invalid support input passed.")


if __name__ == "__main__":
    run()
