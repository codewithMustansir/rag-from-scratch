#test to ensure that the fallback mechanism works correctly when the primary answerer fails
from src import answerer

def test_gemini_failure_triggers_groq_fallback(monkeypatch):
    retrieved = [
        {
            "source": "wordpress_basics.md",
            "chunk_id": "chunk_001",
            "text": "Create a backup before major WordPress updates.",
        }
    ]

    fallback_result = {
        "answer": "Create a backup before major updates.",
        "citations": [
            {
                "source": "wordpress_basics.md",
                "chunk_id": "chunk_001",
            }
        ],
    }

    fallback_usage = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "provider": "Groq",
        "model": "openai/gpt-oss-120b",
    }

    def fake_gemini(question, retrieved):
        raise RuntimeError("Gemini unavailable")

    def fake_groq(question, retrieved):
        return fallback_result, fallback_usage

    monkeypatch.setenv("FALLBACK_API_KEY", "fake-test-key")
    monkeypatch.setattr(answerer, "_gemini_answer", fake_gemini)
    monkeypatch.setattr(answerer, "_fallback_answer", fake_groq)
    monkeypatch.setattr(
        answerer,
        "_record_cost",
        lambda usage: usage,
        raising=False,
    )

    result = answerer.answer_question(
        "What should be done before major WordPress updates?",
        retrieved,
    )

    assert result["answer"] == fallback_result["answer"]
    assert result["citations"] == fallback_result["citations"]
    assert result["usage"]["provider"] == "Groq"
    assert result["usage"]["total_tokens"] == 150