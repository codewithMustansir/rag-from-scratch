#test to ensure that the API endpoints are working correctly
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_api_homepage():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "RAG API is running"


def test_ask_rejects_short_question():
    response = client.post(
        "/ask",
        json={"question": "Hi"}
    )
    assert response.status_code == 422


def test_ask_rejects_invalid_top_k():
    response = client.post(
        "/ask",
        json={
            "question": "What is WordPress?",
            "top_k": 0
        }
    )
    assert response.status_code == 422

def test_ask_returns_answer_and_citations(monkeypatch):
    import api

    class FakeEmbedder:
        def encode(self, questions):
            return [[0.1, 0.2, 0.3]]

    monkeypatch.setattr(
        api,
        "get_rag_components",
        lambda: (["fake chunk"], FakeEmbedder(), ["fake vectors"]),
    )

    monkeypatch.setattr(
        api,
        "retrieve",
        lambda *args: ["fake retrieved chunk"],
    )

    monkeypatch.setattr(
        api,
        "answer_question",
        lambda question, retrieved: {
            "answer": "Create a backup before major updates.",
            "citations": [
                {
                    "source": "wordpress_basics.md",
                    "chunk_id": "wordpress_basics_000",
                }
            ],
            "usage": {
                "total_tokens": 100,
            },
        },
    )

    response = client.post(
        "/ask",
        json={
            "question": "What should be done before major WordPress updates?",
            "top_k": 5,
            "min_score": 0.3,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "backup" in data["answer"].lower()
    assert data["citations"][0]["source"] == "wordpress_basics.md"
    assert data["usage"]["total_tokens"] == 100
