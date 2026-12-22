import os
import time

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from service import db
from service.main import create_app
from service.seed import seed

SAMPLE = {
    "name": "Two outcomes",
    "model": "Tiny",
    "window_start": 30,
    "window_end": 60,
    "correct_answer": "x",
    "distribution_before": {"x": 8, "y": 2},
    "distribution_after": {"x": 1, "y": 9},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setattr(db, "engine", engine)
    command.upgrade(Config("alembic.ini"), "head")
    with TestClient(create_app()) as client:
        yield client
    engine.dispose()


@pytest.fixture
def headers(client):
    credentials = {"username": os.environ["APP_USER"], "password": os.environ["APP_PASSWORD"]}
    response = client.post("/auth/login", json=credentials)
    assert response.status_code == 200
    token = response.json()["access_token"]
    claims = jwt.decode(token, os.environ["JWT_SECRET"], algorithms=["HS256"])
    assert claims["sub"] == credentials["username"]
    assert claims["exp"] > time.time()
    return {"Authorization": f"Bearer {token}"}


def test_info_and_docs(client):
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["name"] == "Forking Tokens"
    assert response.json()["window_size"] == 30
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "cdn.jsdelivr.net" not in docs.text
    spec = client.get("/openapi.json").json()
    post = spec["paths"]["/experiments"]["post"]
    assert post["security"] and "201" in post["responses"]
    assert "ExperimentIn" in spec["components"]["schemas"]


def test_compare_and_save(client, headers):
    preview = client.post("/analysis/compare", json=SAMPLE)
    assert preview.status_code == 200
    metrics = preview.json()
    assert metrics["total_variation"] == 0.7
    assert metrics["accuracy_delta"] == -0.7
    assert metrics["dominant_answer_changed"] is True
    assert metrics["kl_nats"] > 0
    assert 0 < metrics["p_value"] <= 1
    assert client.get("/experiments").json() == []
    made = client.post("/experiments", json=SAMPLE, headers=headers)
    assert made.status_code == 201
    row = made.json()
    assert row["metrics"] == metrics
    assert client.get(f"/experiments/{row['id']}").json() == row


@pytest.mark.parametrize(
    "changes",
    [
        {"window_end": 90},
        {"window_start": -30},
        {"correct_answer": " "},
        {"distribution_after": {"x": -1, "y": 11}},
        {"distribution_before": {"x": 8}},
        {"distribution_before": {"x": True, "y": 9}},
        {"is_demo": True},
    ],
)
def test_invalid_input(client, headers, changes):
    assert client.post("/experiments", json=SAMPLE | changes, headers=headers).status_code == 422
    assert client.get("/experiments").json() == []


def test_login_rejects_bad_password(client):
    body = {"username": os.environ["APP_USER"], "password": "incorrect"}
    assert client.post("/auth/login", json=body).status_code == 401


def test_invalid_tokens_cannot_change_data(client, headers):
    jwt_key = os.environ["JWT_SECRET"]
    user = os.environ["APP_USER"]
    claims = {"sub": user, "exp": int(time.time()) + 600}
    tokens = [
        None,
        "malformed",
        jwt.encode(claims, "x" * 32, algorithm="HS256"),
        jwt.encode(claims | {"exp": 1}, jwt_key, algorithm="HS256"),
        jwt.encode({"sub": user}, jwt_key, algorithm="HS256"),
        jwt.encode(claims | {"sub": "unknown"}, jwt_key, algorithm="HS256"),
    ]
    made = client.post("/experiments", json=SAMPLE, headers=headers).json()
    url = f"/experiments/{made['id']}"
    for token in tokens:
        bad = {"Authorization": f"Bearer {token}"} if token else {}
        assert client.delete(url, headers=bad).status_code == 401
        assert client.post("/experiments", headers=bad, json=SAMPLE).status_code == 401
        assert client.get("/experiments").json() == [made]


def test_delete_persists_across_restarts(client, headers):
    made = client.post("/experiments", json=SAMPLE, headers=headers).json()
    url = f"/experiments/{made['id']}"
    db.engine.dispose()
    with TestClient(create_app()) as restarted:
        assert restarted.get(url).json() == made
        assert restarted.delete(url, headers=headers).status_code == 204
    db.engine.dispose()
    with TestClient(create_app()) as restarted:
        assert restarted.get(url).status_code == 404
        assert restarted.delete(url, headers=headers).status_code == 404
        assert restarted.get("/experiments").json() == []


def test_demo_is_seeded_once_and_read_only(client, headers):
    with Session(db.engine) as session:
        seed(session)
        seed(session)
    (demo,) = client.get("/experiments").json()
    assert demo["metrics"]["total_variation"] == 0.53
    assert client.delete(f"/experiments/{demo['id']}", headers=headers).status_code == 403
    assert client.get("/experiments").json() == [demo]


def test_filter_before_pagination(client, headers):
    ids = []
    for model in ["Tiny", "Other", "Tiny", "Tiny", "Other", "Tiny"]:
        row = client.post("/experiments", json=SAMPLE | {"model": model}, headers=headers).json()
        if model == "Tiny":
            ids.append(row["id"])
    url = "/experiments?model=Tiny&limit=2"
    first = client.get(url).json()
    second = client.get(url + "&offset=2").json()
    assert [r["id"] for r in first + second] == ids[::-1]
    assert len(first) == len(second) == 2
    assert client.get(url + "&offset=4").json() == []
    assert client.get("/experiments?model=absent").json() == []
    for query in ("limit=0", "limit=-1", "offset=-1"):
        assert client.get("/experiments?" + query).status_code == 422


def test_surprisal_and_ranking(client):
    windows = [{"start": i * 30, "probabilities": [p] * 30} for i, p in enumerate([1, 0.8, 0.8, 0])]
    score = client.post("/analysis/surprisal", json=windows[0]).json()
    assert score["surprisal"] == 0
    result = client.post("/analysis/ranking", json={"windows": windows[::-1]}).json()
    assert [row["start"] for row in result] == [90, 30, 60]
    assert result[0]["zero_probability"] and result[0]["surprisal"] == 1000
    assert client.post("/analysis/ranking", json={"windows": windows * 2}).status_code == 422
    assert (
        client.post(
            "/analysis/surprisal", json={"start": 0, "probabilities": [1.1] * 30}
        ).status_code
        == 422
    )


def test_published_results_and_one_outcome(client):
    sample = client.get("/analysis/example").json()
    measured = client.post("/analysis/compare", json=sample).json()
    assert measured["accuracy_delta"] == -0.51
    assert measured["total_variation"] == 0.53
    assert client.get("/benchmarks").json()["picks"] == 90
    one = SAMPLE | {"distribution_before": {"x": 4}, "distribution_after": {"x": 4}}
    same = client.post("/analysis/compare", json=one).json()
    assert same["kl_nats"] == 0 and same["p_value"] == 1
    assert not same["dominant_answer_changed"]
