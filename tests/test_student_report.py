import json
import os
import sys

os.environ.setdefault("DEEPSEEK_API_KEY", "test")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import student_report


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = type("M", (), {"content": reply})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()]})()


def make_api(monkeypatch, replies):
    completions = FakeCompletions(replies)
    monkeypatch.setattr(student_report, "_client", type("C", (), {"chat": type("Chat", (), {"completions": completions})()})())
    app = FastAPI()
    app.include_router(student_report.router)
    return TestClient(app), completions


DATA = {
    "studentName": "Sara",
    "exams": {"items": [{"title": "Algebra", "percent": 40, "classAverage": 75}] * 100, "weakest": [], "strongest": []},
    "homework": {"items": []},
    "attendance": {"rate": 80, "absences": []},
    "courses": [],
}

GOOD = json.dumps({
    "summary": "Sara is weak in Algebra.",
    "strengths": ["Geometry 95%", "", 7],
    "weaknesses": ["Algebra 40%"] * 10,
    "recommendations": ["Revise Algebra"],
    "studentMessage": "Keep going",
    "guardianMessage": "Dear parent",
    "extra": "ignored",
})


def test_returns_normalized_analysis_in_the_requested_language(monkeypatch):
    api, completions = make_api(monkeypatch, [GOOD])

    response = api.post("/student-report", json={"language": "en", "from": "2026-11-01", "to": "2026-12-01", "data": DATA})

    assert response.status_code == 200
    body = response.json()
    assert body["summary"] == "Sara is weak in Algebra."
    assert body["strengths"] == ["Geometry 95%"]
    assert len(body["weaknesses"]) == student_report.MAX_ITEMS
    assert "extra" not in body
    prompt = completions.calls[0]["messages"][1]["content"]
    assert "WRITE IN: English" in prompt
    assert "2026-11-01 to 2026-12-01" in prompt
    sent = json.loads(prompt.split("STUDENT DATA (JSON):\n", 1)[1])
    assert len(sent["exams"]["items"]) == student_report.MAX_ROWS


def test_arabic_is_formal_by_default(monkeypatch):
    api, completions = make_api(monkeypatch, [GOOD])

    api.post("/student-report", json={"data": DATA})

    assert "فصحى" in completions.calls[0]["messages"][1]["content"]


def test_retries_once_then_reports_failure(monkeypatch):
    api, completions = make_api(monkeypatch, ["not json", json.dumps({"summary": ""})])

    response = api.post("/student-report", json={"data": DATA})

    assert response.status_code == 502
    assert len(completions.calls) == 2


def test_recovers_on_the_second_attempt(monkeypatch):
    api, _ = make_api(monkeypatch, [RuntimeError("boom"), GOOD])

    assert api.post("/student-report", json={"data": DATA}).status_code == 200


def test_empty_data_is_rejected(monkeypatch):
    api, completions = make_api(monkeypatch, [GOOD])

    assert api.post("/student-report", json={"data": {}}).status_code == 400
    assert completions.calls == []
